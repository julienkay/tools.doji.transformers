using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using UnityEditor;
using Unity.InferenceEngine;
using Doji.AI.Transformers.Chat;
using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Transformers.Editor {

    internal sealed class TextGenerationWindow : EditorWindow {

        private const string Stylesheet = "Packages/tools.doji.transformers/Editor/TextGenerationWindow.uss";
        private const string ChooseModelText = "Choose a model";
        private const float MemoryDockMinWidth = 780;
        private const bool YieldDuringGgufLoad = false;

        private readonly List<object> _messages = new();
        private PreTrainedModel _model;
        private PreTrainedTokenizerBase _tokenizer;
        private CancellationTokenSource _operation;
        private bool _closed, _keepAtEnd = true;

        private readonly HashSet<ComputeBuffer> _cacheBuffers = new();
        private long _weightBytes, _cacheBytes, _cachePeakBytes;
        private VisualElement _memory, _weightSegment, _cacheSegment, _memoryPeakRow;
        private Label _memoryTotal, _memoryWeights, _memoryCache, _memoryPeakTitle, _memoryPeak;

        private ScrollView _transcript;
        private VisualElement _empty;
        private Label _modelLabel, _modelFormat, _status;
        private TextField _prompt;
        private Button _chooseModel, _clear, _send;
        private VisualElement _workspace, _modelPicker;
        private HubModelFile _activeModelFile;

        [MenuItem("Window/AI/Text Generation")]
        private static void Open() {
            var window = GetWindow<TextGenerationWindow>();
            window.titleContent = new GUIContent("Text Generation");
            window.minSize = new Vector2(400, 360);
            window.Show();
        }

        public void CreateGUI() {
            _closed = false;
            var root = rootVisualElement;
            root.Clear();
            root.AddToClassList("tg");
            root.EnableInClassList("tg--light", !EditorGUIUtility.isProSkin);
            var styles = AssetDatabase.LoadAssetAtPath<StyleSheet>(Stylesheet);
            if (styles != null && !root.styleSheets.Contains(styles)) {
                root.styleSheets.Add(styles);
            }
            _modelPicker = null;
            _workspace = Group("tg-workspace");
            root.Add(_workspace);

            var header = Group("tg-header");
            var identity = Group("tg-identity");
            identity.Add(Text("✦", "tg-mark"));
            identity.Add(Text("Text Generation", "tg-title"));
            header.Add(identity);

            _clear = MakeButton("New chat", ClearChat, "tg-control");
            header.Add(_clear);
            _workspace.Add(header);

            var context = Group("tg-context");
            _chooseModel = MakeButton("", ChooseModel, "tg-model-trigger");
            _chooseModel.tooltip = "Choose a model from AI Model Hub.";
            _modelLabel = Text(ChooseModelText, "tg-model");
            _chooseModel.Add(_modelLabel);
            _modelFormat = Text("", "tg-model-format");
            _modelFormat.AddToClassList("tg-hidden");
            _chooseModel.Add(_modelFormat);
            _chooseModel.Add(Text("▾", "tg-model-chevron"));
            context.Add(_chooseModel);
            _workspace.Add(context);
            var body = Group("tg-body");
            body.RegisterCallback<GeometryChangedEvent>(evt =>
                body.EnableInClassList("tg-body--wide", evt.newRect.width >= MemoryDockMinWidth));
            _workspace.Add(body);
            var chat = Group("tg-chat");
            body.Add(chat);
            body.Add(CreateMemoryReadout());
            RefreshMemoryReadout();

            _transcript = new ScrollView(ScrollViewMode.Vertical) { horizontalScrollerVisibility = ScrollerVisibility.Hidden };
            _transcript.AddToClassList("tg-transcript");
            _transcript.verticalScroller.valueChanged += value =>
                _keepAtEnd = _transcript.verticalScroller.highValue - value < 32f;
            _transcript.contentContainer.RegisterCallback<GeometryChangedEvent>(_ => ScrollToEnd());
            var thread = Group("tg-thread");
            thread.Add(_transcript);
            _empty = Group("tg-empty");
            _empty.pickingMode = PickingMode.Ignore;
            _empty.Add(Text("Start a conversation", "tg-empty-title"));
            _empty.Add(Text("Choose a model from AI Model Hub.", "tg-muted"));
            thread.Add(_empty);
            chat.Add(thread);

            var footer = Group("tg-footer");
            var composer = Group("tg-composer");
            _prompt = new TextField { multiline = true };
            _prompt.AddToClassList("tg-prompt");
            _prompt.textEdition.placeholder = "Message the model";
            _prompt.RegisterValueChangedCallback(_ => UpdateControls());
            _prompt.RegisterCallback<KeyDownEvent>(evt => {
                if (!evt.shiftKey && evt.keyCode is (KeyCode.Return or KeyCode.KeypadEnter)) {
                    evt.StopImmediatePropagation();
                    OnSend();
                }
            }, TrickleDown.TrickleDown);
            _send = MakeButton("", OnSend, "tg-send");
            _send.name = "send";
            _send.generateVisualContent += DrawSendIcon;
            composer.Add(_prompt);
            composer.Add(_send);
            footer.Add(composer);

            _status = Text("", "tg-status");
            SetStatus("");
            footer.Add(_status);
            chat.Add(footer);
            UpdateControls();
        }

        private void ChooseModel() {
            if (_modelPicker != null || _operation != null) {
                return;
            }

            var files = Array.Empty<HubModelFile>();
            string emptyMessage = "This project has no compatible AI Model Hub entries.";
            try {
                files = Hub.GetModelFiles(null, IsGguf)
                    // These repositories contain the package's synthetic test checkpoints.
                    .Where(file => !file.RepoId.StartsWith("doji-tech/tiny-random-", StringComparison.OrdinalIgnoreCase))
                    .Where(file => IsGguf(file.RepoPath) || file.RepoPath is "model.onnx" or "model.sentis")
                    .GroupBy(file => (file.RepoId, path: IsGguf(file.RepoPath) ? file.RepoPath : null))
                    .Select(group => group.FirstOrDefault(file => file.RepoPath == "model.sentis") ?? group.First())
                    // Other packages list models here that are not text generators.
                    .Where(file => AutoModelForCausalLM.IsSupported(file.RepoId, IsGguf(file.RepoPath) ? file.RepoPath : null))
                    .OrderBy(ModelName, StringComparer.OrdinalIgnoreCase)
                    .ThenBy(file => file.RepoId, StringComparer.OrdinalIgnoreCase)
                    .ThenBy(file => file.RepoPath, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
            } catch (Exception exception) {
                UnityEngine.Debug.LogException(exception);
                emptyMessage = "The AI Model Hub catalog is unavailable.";
            }

            _modelPicker = Group("tg-model-scrim");
            var panel = Group("tg-model-panel");
            var header = Group("tg-model-header");
            header.Add(Text("Choose a model", "tg-model-heading"));
            var close = MakeButton("×", CloseModelPicker, "tg-model-close");
            close.tooltip = "Close model picker (Esc)";
            header.Add(close);
            panel.Add(header);

            panel.Add(Text("AI Model Hub", "tg-model-section"));
            var search = new TextField { name = "model-search" };
            search.AddToClassList("tg-model-search");
            search.textEdition.placeholder = "Search models";
            search.tooltip = "Filter by model name, repository, or format.";
            search.EnableInClassList("tg-hidden", files.Length == 0);
            panel.Add(search);

            var list = new ScrollView(ScrollViewMode.Vertical) {
                horizontalScrollerVisibility = ScrollerVisibility.Hidden,
                name = "model-results"
            };
            list.AddToClassList("tg-model-results");
            panel.Add(list);

            void ShowResults(string query) {
                list.Clear();
                list.scrollOffset = Vector2.zero;
                var terms = query.Split((char[])null, StringSplitOptions.RemoveEmptyEntries);
                foreach (var file in files) {
                    string name = ModelName(file);
                    string format = ModelFormat(file);
                    string source = ModelSource(file);
                    string keywords = $"{name} {source} {file.RepoId} {file.RepoPath} {format}";
                    if (terms.Any(term => !keywords.Contains(term, StringComparison.OrdinalIgnoreCase))) {
                        continue;
                    }
                    bool current = _activeModelFile != null && file.RepoId == _activeModelFile.RepoId
                        && file.RepoPath == _activeModelFile.RepoPath;
                    var row = MakeButton("", () => {
                        CloseModelPicker();
                        if (!current) {
                            _ = LoadModel(file);
                        }
                    }, "tg-model-row");
                    row.tooltip = $"{file.RepoId}/{file.RepoPath}";
                    row.EnableInClassList("tg-model-row--current", current);
                    var labels = Group("tg-model-row-labels");
                    labels.Add(Text(name, "tg-model-row-name"));
                    labels.Add(Text(source, "tg-model-row-source"));
                    row.Add(labels);
                    if (current) {
                        row.Add(Text("Loaded", "tg-model-current"));
                    }
                    var chip = Text("", "tg-model-format");
                    ApplyModelFormat(chip, format);
                    row.Add(chip);
                    row.RegisterCallback<FocusInEvent>(_ => list.ScrollTo(row));
                    row.RegisterCallback<KeyDownEvent>(evt => {
                        if (evt.keyCode is not (KeyCode.UpArrow or KeyCode.DownArrow)) {
                            return;
                        }
                        int next = list.contentContainer.IndexOf(row) + (evt.keyCode == KeyCode.UpArrow ? -1 : 1);
                        if (next < 0) {
                            search.Focus();
                        } else if (next < list.childCount) {
                            list.contentContainer[next].Focus();
                        }
                        evt.StopImmediatePropagation();
                    });
                    list.Add(row);
                }
                if (list.childCount == 0) {
                    list.Add(Text(files.Length == 0 ? emptyMessage : "No models match your search.", "tg-model-empty"));
                }
            }

            search.RegisterValueChangedCallback(change => ShowResults(change.newValue));
            search.RegisterCallback<KeyDownEvent>(evt => {
                if (evt.keyCode == KeyCode.DownArrow && list.contentContainer[0] is Button first) {
                    evt.StopImmediatePropagation();
                    first.Focus();
                }
            }, TrickleDown.TrickleDown);
            _modelPicker.RegisterCallback<KeyDownEvent>(evt => {
                if (evt.keyCode == KeyCode.Escape) {
                    evt.StopImmediatePropagation();
                    CloseModelPicker();
                }
            }, TrickleDown.TrickleDown);
            _modelPicker.RegisterCallback<PointerDownEvent>(evt => {
                if (evt.target == _modelPicker) {
                    CloseModelPicker();
                }
            });
            ShowResults("");
            _modelPicker.Add(panel);
            rootVisualElement.Add(_modelPicker);
            _workspace.SetEnabled(false);
            (files.Length > 0 ? (VisualElement)search : close).Focus();
        }

        private void CloseModelPicker() {
            _modelPicker?.RemoveFromHierarchy();
            _modelPicker = null;
            _workspace.SetEnabled(true);
            _chooseModel.Focus();
        }

        private static readonly (string Suffix, string Variant)[] ModelVariants = {
            ("-sentis-float16", "FP16"),
            ("-sentis-uint8", "UINT8"),
            ("-sentis", ""),
            ("-onnx", "")
        };

        private static string ModelName(HubModelFile file) {
            if (IsGguf(file.RepoPath) || file.Label != null) {
                return file.DisplayName;
            }
            string name = file.RepoId.Substring(file.RepoId.LastIndexOf('/') + 1);
            var (suffix, _) = ModelVariants.FirstOrDefault(pair => name.EndsWith(pair.Suffix, StringComparison.OrdinalIgnoreCase));
            return suffix == null ? name : name[..^suffix.Length];
        }

        private static string ModelSource(HubModelFile file) {
            if (IsGguf(file.RepoPath)) {
                return file.RepoId;
            }
            int slash = file.RepoId.LastIndexOf('/');
            string publisher = slash < 0 ? file.RepoId : file.RepoId[..slash];
            var (_, variant) = ModelVariants.FirstOrDefault(pair => file.RepoId.EndsWith(pair.Suffix, StringComparison.OrdinalIgnoreCase));
            return string.IsNullOrEmpty(variant) ? publisher : $"{publisher}  ·  {variant}";
        }

        private static string ModelFormat(HubModelFile file) => IsGguf(file.RepoPath) ? "GGUF"
            : file.RepoPath == "model.sentis" ? "Sentis" : "ONNX";

        private static void ApplyModelFormat(Label chip, string format) {
            chip.text = format;
            chip.EnableInClassList("tg-hidden", string.IsNullOrEmpty(format));
            chip.EnableInClassList("tg-model-format--gguf", format == "GGUF");
            chip.EnableInClassList("tg-model-format--sentis", format == "Sentis");
            chip.EnableInClassList("tg-model-format--onnx", format == "ONNX");
        }

        private async Task LoadModel(HubModelFile entry) {
            if (_operation != null || _closed) {
                return;
            }

            using var operation = new CancellationTokenSource();
            using var reloadGuard = new AssemblyReloadGuard();
            _operation = operation;
            var cancellationToken = operation.Token;
            ReleaseModel();
            ClearChat();
            _modelLabel.text = ModelName(entry);
            ApplyModelFormat(_modelFormat, ModelFormat(entry));
            SetStatus("Loading model…");
            UpdateControls();

            PreTrainedModel model = null;
            try {
                // Let the Editor paint the loading state before opening the local weights.
                await NextEditorUpdate(cancellationToken);
                string gguf = IsGguf(entry.RepoPath) ? entry.RepoPath : null;
                var tokenizer = await AutoTokenizer.FromPretrainedAsync(entry.RepoId, cancellationToken: cancellationToken, ggufFile: gguf);
                cancellationToken.ThrowIfCancellationRequested();
                model = await AutoModelForCausalLM.FromPretrainedAsync(entry.RepoId, BackendType.GPUCompute,
                    progress: null, cancellationToken, gguf, YieldDuringGgufLoad ? NextEditorUpdate : null);

                cancellationToken.ThrowIfCancellationRequested();
                model.GenerationFrame = NextEditorUpdate;
                model.Pacing.SpreadStepsOverFrames = true;
                model.Pacing.MaxStepsPerFrame = 1;
                _weightBytes = model.GpuWeightBufferBytes;
                _model = model;
                _tokenizer = tokenizer;
                _activeModelFile = entry;
                model = null;
                RefreshMemoryReadout();
                SetStatus("");
                _prompt.Focus();
            } catch (OperationCanceledException) {
                if (!_closed) {
                    SetStatus("");
                }
            } catch (Exception exception) {
                UnityEngine.Debug.LogException(exception);
                if (!_closed) {
                    SetStatus("Could not load the model. See the Console for details.");
                }
            } finally {
                try {
                    model?.Dispose();
                } finally {
                    _operation = null;
                }
                if (_closed) {
                    ReleaseModel();
                } else {
                    if (_model == null) {
                        _modelLabel.text = ChooseModelText;
                        ApplyModelFormat(_modelFormat, "");
                    }
                    UpdateControls();
                }
            }
        }

        private void OnSend() {
            if (_operation != null) {
                _operation.Cancel();
                UpdateControls();
            } else if (_model != null && !string.IsNullOrWhiteSpace(_prompt.value)) {
                _ = Generate(_prompt.value.Trim());
            }
        }

        private void DrawSendIcon(MeshGenerationContext context) {
            var painter = context.painter2D;
            var center = _send.contentRect.center;
            var color = _send.resolvedStyle.color;
            painter.BeginPath();
            if (_operation != null) {
                painter.fillColor = color;
                painter.MoveTo(center + new Vector2(-5, -5));
                painter.LineTo(center + new Vector2(5, -5));
                painter.LineTo(center + new Vector2(5, 5));
                painter.LineTo(center + new Vector2(-5, 5));
                painter.ClosePath();
                painter.Fill();
                return;
            }

            painter.strokeColor = color;
            painter.lineWidth = 2;
            painter.lineCap = LineCap.Round;
            painter.lineJoin = LineJoin.Round;
            painter.MoveTo(center + new Vector2(0, 7));
            painter.LineTo(center + new Vector2(0, -7));
            painter.MoveTo(center + new Vector2(-6, -1));
            painter.LineTo(center + new Vector2(0, -7));
            painter.LineTo(center + new Vector2(6, -1));
            painter.Stroke();
        }

        private async Task Generate(string text) {
            using var operation = new CancellationTokenSource();
            using var reloadGuard = new AssemblyReloadGuard();
            _operation = operation;
            _prompt.value = "";
            _empty.AddToClassList("tg-hidden");
            _keepAtEnd = true;
            _messages.Add(ChatMessage.User(text));
            AddMessage("You", Text(text, "tg-message-text"), "tg-user");

            var body = Group("tg-reply");
            var state = Text("Thinking…", "tg-muted");
            state.AddToClassList("tg-hidden");
            var reasoning = new Foldout { text = "Reasoning", value = false };
            reasoning.AddToClassList("tg-reasoning");
            reasoning.AddToClassList("tg-hidden");
            var trace = Text("", "tg-message-text");
            reasoning.Add(trace);
            var answer = Text("", "tg-message-text");
            body.Add(state);
            body.Add(reasoning);
            body.Add(answer);
            AddMessage("Assistant", body, "tg-assistant");
            SetStatus("");
            UpdateControls();

            string raw = "";
            bool opensReasoning = false;
            Cache cache = null;
            IVisualElementScheduledItem cacheSample = null;
            _cachePeakBytes = 0;
            RefreshMemoryReadout();
            void Render(bool streaming) {
                if (_closed) {
                    return;
                }
                var parts = ChatReplyStreamer.SplitReply(raw, opensReasoning, streaming);
                state.EnableInClassList("tg-hidden", !streaming || !parts.isThinking);
                trace.text = parts.reasoning;
                reasoning.EnableInClassList("tg-hidden", parts.reasoning.Length == 0);
                answer.text = parts.answer;
            }

            try {
                string prompt = _tokenizer.ApplyChatTemplate(_messages, addGenerationPrompt: true);
                opensReasoning = ChatReplyStreamer.OpensReasoning(prompt);
                Render(streaming: true);
                var input = _tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();
                var config = ChatTurnPolicy.CreateConfig(_model, input.Length);
                if (config.MaxNewTokens == 0) {
                    _messages.RemoveAt(_messages.Count - 1);
                    SetStatus(ChatTurnPolicy.ContextLimitNotice);
                    return;
                }
                cache = _model.CreateCache(config, checked(input.Length + config.MaxNewTokens.Value));
                cacheSample = rootVisualElement.schedule.Execute(() => ObserveCache(cache)).Every(200);
                var streamer = new ChatReplyStreamer(_tokenizer, piece => {
                    if (_cacheBytes == 0) {
                        ObserveCache(cache);
                    }
                    raw += piece;
                    Render(streaming: true);
                });
                var output = await _model.GenerateAsync(input, config, streamer, cancellationToken: operation.Token, cache: cache);
                if (!_closed) {
                    SetStatus(ChatTurnPolicy.GetStopNotice(_model, config, input.Length, output));
                }
            } catch (OperationCanceledException) {
            } catch (Exception exception) {
                UnityEngine.Debug.LogException(exception);
                if (!_closed) {
                    SetStatus("Generation failed. See the Console for details.");
                }
            } finally {
                cacheSample?.Pause();
                try {
                    if (!_closed && cache != null) {
                        ObserveCache(cache);
                    }
                } finally {
                    try {
                        cache?.Dispose();
                    } finally {
                        _cacheBytes = 0;
                        _operation = null;
                        if (_closed) {
                            ReleaseModel();
                        }
                    }
                }
                if (!_closed) {
                    RefreshMemoryReadout();
                    Render(streaming: false);
                    var parts = ChatReplyStreamer.SplitReply(raw, opensReasoning, streaming: false);
                    if (parts.reasoning.Length > 0) {
                        _messages.Add(new Dictionary<string, object> {
                            ["role"] = "assistant",
                            ["content"] = parts.answer,
                            ["reasoning_content"] = parts.reasoning,
                        });
                    } else if (parts.answer.Length > 0) {
                        _messages.Add(ChatMessage.Assistant(parts.answer));
                    } else {
                        body.parent.RemoveFromHierarchy();
                    }
                    UpdateControls();
                    _prompt.Focus();
                }
            }
        }

        private void AddMessage(string role, VisualElement body, string roleClass) {
            var row = Group("tg-message");
            row.AddToClassList(roleClass);
            row.Add(Text(role, "tg-role"));
            row.Add(body);
            _transcript.Add(row);
            ScrollToEnd();
        }

        private void ClearChat() {
            _cachePeakBytes = 0;
            RefreshMemoryReadout();
            _messages.Clear();
            _transcript.Clear();
            _empty.RemoveFromClassList("tg-hidden");
            _keepAtEnd = true;
            SetStatus("");
            UpdateControls();
        }

        private void SetStatus(string text) {
            _status.text = text;
            _status.EnableInClassList("tg-hidden", text.Length == 0);
        }

        private VisualElement CreateMemoryReadout() {
            _memory = Group("tg-memory");
            _memory.tooltip = "Allocated GPU buffer bytes for model weights and attention cache.";
            var header = Group("tg-memory-header");
            header.Add(Text("GPU memory", "tg-memory-title"));
            _memoryTotal = Text("", "tg-memory-total");
            header.Add(_memoryTotal);
            _memory.Add(header);

            var bar = Group("tg-memory-bar");
            bar.tooltip = "Share of the displayed GPU buffers used by weights and KV cache.";
            _weightSegment = Group("tg-memory-weights-segment");
            _cacheSegment = Group("tg-memory-cache-segment");
            bar.Add(_weightSegment);
            bar.Add(_cacheSegment);
            _memory.Add(bar);

            var legend = Group("tg-memory-legend");
            legend.Add(MemoryRow(Text("Weights", "tg-memory-label"), out _memoryWeights, "tg-memory-weights-segment"));
            var cacheRow = MemoryRow(Text("KV cache", "tg-memory-label"), out _memoryCache, "tg-memory-cache-segment");
            cacheRow.tooltip = "Live GPU buffers for keys, values and recurrent attention states.";
            legend.Add(cacheRow);
            _memory.Add(legend);

            _memoryPeakTitle = Text("Cache peak", "tg-memory-label");
            _memoryPeakRow = MemoryRow(_memoryPeakTitle, out _memoryPeak);
            _memoryPeakRow.AddToClassList("tg-memory-peak");
            _memoryPeakRow.tooltip = "Largest observed cache allocation for one reply.";
            _memory.Add(_memoryPeakRow);
            return _memory;
        }

        private static VisualElement MemoryRow(Label title, out Label value, string swatchClass = null) {
            var row = Group("tg-memory-row");
            if (swatchClass != null) {
                var swatch = Group("tg-memory-swatch");
                swatch.AddToClassList(swatchClass);
                row.Add(swatch);
            }
            row.Add(title);
            value = Text("", "tg-memory-value");
            row.Add(value);
            return row;
        }

        private void ObserveCache(Cache cache) {
            _cacheBuffers.Clear();
            long bytes = 0;
            try {
                for (int layer = 0; layer < cache.NumLayers; layer++) {
                    var (key, value) = cache[layer];
                    // During a split decode step the worker can temporarily own some cache tensors.
                    if (key == null || value == null) {
                        return;
                    }
                    bytes += CacheBufferBytes(key) + CacheBufferBytes(value);
                }
            } finally {
                _cacheBuffers.Clear();
            }
            if (_cacheBytes != bytes) {
                _cacheBytes = bytes;
                _cachePeakBytes = Math.Max(_cachePeakBytes, bytes);
                RefreshMemoryReadout();
            }
        }

        private long CacheBufferBytes(Tensor tensor) {
            return tensor.dataOnBackend is ComputeTensorData gpu && gpu.buffer is ComputeBuffer buffer && _cacheBuffers.Add(buffer)
                ? (long)buffer.count * buffer.stride : 0;
        }

        private void RefreshMemoryReadout() {
            if (_closed || _memory == null) {
                return;
            }
            _memory.EnableInClassList("tg-hidden", _model == null);
            if (_model == null) {
                return;
            }

            long live = _weightBytes + _cacheBytes;
            _memoryTotal.text = MemorySize(live);
            _memoryWeights.text = MemorySize(_weightBytes);
            _memoryCache.text = MemorySize(_cacheBytes);
            _memoryPeakRow.EnableInClassList("tg-hidden", _cachePeakBytes == 0);
            _memoryPeakTitle.text = _operation == null ? "Last cache peak" : "Cache peak";
            _memoryPeak.text = MemorySize(_cachePeakBytes);
            _weightSegment.style.flexGrow = live > 0 ? (float)_weightBytes / live : 0;
            _cacheSegment.style.flexGrow = live > 0 ? (float)_cacheBytes / live : 0;
            _cacheSegment.EnableInClassList("tg-hidden", _cacheBytes == 0);
            _cacheSegment.style.minWidth = _cacheBytes > 0 ? 2 : 0;
        }

        private static string MemorySize(long bytes) {
            const long kib = 1024, mib = kib * 1024, gib = mib * 1024;
            if (bytes >= gib) {
                return $"{(double)bytes / gib:0.00} GiB";
            }
            if (bytes >= mib) {
                return $"{(double)bytes / mib:0.0} MiB";
            }
            return bytes >= kib ? $"{(double)bytes / kib:0.0} KiB" : $"{bytes} B";
        }

        private void ScrollToEnd() {
            if (_keepAtEnd) {
                _transcript.schedule.Execute(() => {
                    if (_keepAtEnd) {
                        var bar = _transcript.verticalScroller;
                        bar.value = bar.highValue;
                    }
                });
            }
        }

        private void UpdateControls() {
            bool busy = _operation != null;
            _chooseModel.SetEnabled(!busy);
            _clear.SetEnabled(!busy && _messages.Count > 0);
            _prompt.SetEnabled(!busy && _model != null);
            bool stopping = _operation?.IsCancellationRequested == true;
            _send.SetEnabled(busy ? !stopping : _model != null && !string.IsNullOrWhiteSpace(_prompt.value));
            _send.EnableInClassList("tg-send--stop", busy);
            _send.tooltip = stopping ? "Stopping…" : !busy ? "Send message (Enter)" : _model == null ? "Cancel model load" : "Stop generating";
            _send.MarkDirtyRepaint();
        }

        private void ReleaseModel() {
            var model = _model;
            _model = null;
            _tokenizer = null;
            _activeModelFile = null;
            _weightBytes = _cacheBytes = _cachePeakBytes = 0;
            model?.Dispose();
            RefreshMemoryReadout();
        }

        private void OnDisable() {
            _closed = true;
            if (_operation != null) {
                _operation.Cancel();
            } else {
                ReleaseModel();
            }
        }

        private sealed class AssemblyReloadGuard : IDisposable {
            public AssemblyReloadGuard() {
                // Let the operation finish or cancel and dispose its native resources before OnDisable runs.
                EditorApplication.LockReloadAssemblies();
            }

            public void Dispose() => EditorApplication.UnlockReloadAssemblies();
        }

        internal static Task NextEditorUpdate(CancellationToken cancellationToken) {
            cancellationToken.ThrowIfCancellationRequested();
            var completion = new TaskCompletionSource<bool>();
            EditorApplication.update += Complete;
            return completion.Task;

            void Complete() {
                EditorApplication.update -= Complete;
                if (cancellationToken.IsCancellationRequested) {
                    completion.TrySetCanceled(cancellationToken);
                } else {
                    completion.TrySetResult(true);
                }
            }
        }

        private static bool IsGguf(string path) => path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

        private static VisualElement Group(string className) {
            var element = new VisualElement();
            element.AddToClassList(className);
            return element;
        }

        private static Label Text(string text, string className) {
            var label = new Label(text) { enableRichText = false };
            label.AddToClassList(className);
            if (className == "tg-message-text") {
                label.selection.isSelectable = true;
            }
            return label;
        }

        private static Button MakeButton(string text, Action onClick, string className) {
            var button = new Button(onClick) { text = text };
            button.AddToClassList(className);
            return button;
        }
    }
}
