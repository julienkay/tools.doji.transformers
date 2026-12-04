using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using UnityEditor;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Transformers.Editor {

    internal sealed class TextGenerationWindow : EditorWindow {

        private const string Stylesheet = "Packages/tools.doji.transformers/Editor/TextGenerationWindow.uss";

        private readonly List<object> _messages = new();
        private PreTrainedModel _model;
        private PreTrainedTokenizerBase _tokenizer;
        private CancellationTokenSource _operation;
        private bool _closed, _keepAtEnd = true;

        private readonly HashSet<ComputeBuffer> _cacheBuffers = new();
        private long _weightBytes, _cacheBytes, _cachePeakBytes;
        private VisualElement _memory, _weightSegment, _cacheSegment;
        private Label _memoryTotal, _memoryWeights, _memoryCache;

        private ScrollView _transcript;
        private VisualElement _empty;
        private Label _modelLabel, _status;
        private TextField _prompt;
        private IntegerField _maxTokens;
        private Button _chooseModel, _clear, _send;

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

            var header = Group("tg-header");
            var identity = Group("tg-identity");
            identity.Add(Text("✦", "tg-mark"));
            identity.Add(Text("Text Generation", "tg-title"));
            header.Add(identity);

            var actions = Group("tg-actions");
            _chooseModel = MakeButton("Choose model", ChooseModel, "tg-control");
            _chooseModel.tooltip = "Open a local GGUF file or select a model from AI Model Hub.";
            _clear = MakeButton("New chat", ClearChat, "tg-control");
            actions.Add(_chooseModel);
            actions.Add(_clear);
            header.Add(actions);
            root.Add(header);

            var context = Group("tg-context");
            _modelLabel = Text("No model loaded", "tg-model");
            _maxTokens = new IntegerField("Max new tokens") { value = 256, isDelayed = true };
            _maxTokens.AddToClassList("tg-limit");
            _maxTokens.RegisterValueChangedCallback(change => _maxTokens.SetValueWithoutNotify(Mathf.Max(1, change.newValue)));
            context.Add(_modelLabel);
            context.Add(_maxTokens);
            root.Add(context);
            root.Add(CreateMemoryReadout());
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
            _empty.Add(Text("Choose a local GGUF file or a model from AI Model Hub.", "tg-muted"));
            thread.Add(_empty);
            root.Add(thread);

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
            _send = MakeButton("Send", OnSend, "tg-send");
            composer.Add(_prompt);
            composer.Add(_send);
            footer.Add(composer);

            _status = Text("", "tg-status");
            footer.Add(_status);
            root.Add(footer);
            UpdateControls();
        }

        private void ChooseModel() {
            var menu = new GenericDropdownMenu();
            menu.AddItem("Open local GGUF…", false, () => {
                string path = EditorUtility.OpenFilePanel("Open GGUF model", "", "gguf");
                if (!string.IsNullOrEmpty(path)) {
                    _ = LoadModel(path, null);
                }
            });
            menu.AddSeparator("");
            try {
                var files = Hub.GetModelFiles(null)
                    .Where(file => IsGguf(file.RepoPath) || file.RepoPath is "model.onnx" or "model.sentis")
                    .GroupBy(file => (file.RepoId, path: IsGguf(file.RepoPath) ? file.RepoPath : null))
                    .Select(group => group.FirstOrDefault(file => file.RepoPath == "model.sentis") ?? group.First())
                    .OrderBy(file => file.RepoId, StringComparer.OrdinalIgnoreCase)
                    .ThenBy(file => file.RepoPath, StringComparer.OrdinalIgnoreCase)
                    .ToArray();
                foreach (var file in files) {
                    var model = file;
                    var label = IsGguf(model.RepoPath) ? $"{model.RepoId}  ·  {model.DisplayName}" : model.RepoId;
                    menu.AddItem(label, false, () => _ = LoadModel(null, model));
                }
                if (files.Length == 0) {
                    menu.AddDisabledItem("No compatible Model Hub models in this project", false);
                }
            } catch (Exception exception) {
                UnityEngine.Debug.LogException(exception);
                menu.AddDisabledItem("Model Hub catalog unavailable", false);
            }
            menu.DropDown(_chooseModel.worldBound, _chooseModel, true);
        }

        private async Task LoadModel(string localPath, HubModelFile entry) {
            if (_operation != null || _closed) {
                return;
            }

            using var operation = new CancellationTokenSource();
            _operation = operation;
            var cancellationToken = operation.Token;
            var name = localPath != null ? Path.GetFileNameWithoutExtension(localPath)
                : IsGguf(entry.RepoPath) ? entry.DisplayName : entry.RepoId;
            ReleaseModel();
            ClearChat();
            _modelLabel.text = name;
            _status.text = "Loading model…";
            UpdateControls();

            PreTrainedModel model = null;
            try {
                // Let the Editor paint the loading state before opening the local weights.
                await NextEditorUpdate(cancellationToken);
                PreTrainedTokenizerBase tokenizer;
                if (localPath != null) {
                    tokenizer = AutoTokenizer.FromGguf(localPath);
                    model = AutoModelForCausalLM.FromGguf(localPath);
                } else {
                    string gguf = IsGguf(entry.RepoPath) ? entry.RepoPath : null;
                    tokenizer = await AutoTokenizer.FromPretrainedAsync(entry.RepoId, cancellationToken: cancellationToken, ggufFile: gguf);
                    cancellationToken.ThrowIfCancellationRequested();
                    model = await AutoModelForCausalLM.FromPretrainedAsync(entry.RepoId, cancellationToken: cancellationToken, ggufFile: gguf);
                }

                cancellationToken.ThrowIfCancellationRequested();
                model.GenerationFrame = NextEditorUpdate;
                model.Pacing.SpreadStepsOverFrames = true;
                model.Pacing.MaxStepsPerFrame = 1;
                _weightBytes = model.GpuWeightBufferBytes;
                _model = model;
                _tokenizer = tokenizer;
                model = null;
                RefreshMemoryReadout();
                _status.text = "Ready";
                _prompt.Focus();
            } catch (OperationCanceledException) {
                if (!_closed) {
                    _status.text = "Loading canceled.";
                }
            } catch (Exception exception) {
                UnityEngine.Debug.LogException(exception);
                if (!_closed) {
                    _status.text = "Could not load the model. See the Console for details.";
                }
            } finally {
                model?.Dispose();
                _operation = null;
                if (!_closed) {
                    if (_model == null) {
                        _modelLabel.text = "No model loaded";
                    }
                    UpdateControls();
                }
            }
        }

        private void OnSend() {
            if (_operation != null) {
                _operation.Cancel();
            } else if (_model != null && !string.IsNullOrWhiteSpace(_prompt.value)) {
                _ = Generate(_prompt.value.Trim());
            }
        }

        private async Task Generate(string text) {
            using var operation = new CancellationTokenSource();
            _operation = operation;
            _prompt.value = "";
            _empty.AddToClassList("tg-hidden");
            _keepAtEnd = true;
            _messages.Add(ChatMessage.User(text));
            AddMessage("You", Text(text, "tg-message-text"), "tg-user");

            var body = Group("tg-reply");
            var state = Text("Generating…", "tg-muted");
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
            _status.text = "";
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
                state.text = parts.isThinking ? "Thinking…" : "Generating…";
                state.EnableInClassList("tg-hidden", !streaming || (!parts.isThinking && parts.answer.Length > 0));
                trace.text = parts.reasoning;
                reasoning.EnableInClassList("tg-hidden", parts.reasoning.Length == 0);
                answer.text = parts.answer;
            }

            try {
                string prompt = _tokenizer.ApplyChatTemplate(_messages, addGenerationPrompt: true);
                opensReasoning = ChatReplyStreamer.OpensReasoning(prompt);
                Render(streaming: true);
                var input = _tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();
                var config = _model.GenerationConfig.Clone();
                config.MaxNewTokens = Mathf.Max(1, _maxTokens.value);
                if (_model.SupportsStaticCache) {
                    config.CacheImplementation = "static";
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
                var elapsed = Stopwatch.StartNew();
                var output = await _model.GenerateAsync(input, config, streamer, cancellationToken: operation.Token, cache: cache);
                if (!_closed) {
                    _status.text = $"{output.Length - input.Length} tokens  ·  {elapsed.Elapsed.TotalSeconds:F1} s";
                }
            } catch (OperationCanceledException) {
                if (!_closed) {
                    _status.text = "Stopped.";
                }
            } catch (Exception exception) {
                UnityEngine.Debug.LogException(exception);
                if (!_closed) {
                    _status.text = "Generation failed. See the Console for details.";
                }
            } finally {
                cacheSample?.Pause();
                if (cache != null) {
                    ObserveCache(cache);
                    cache.Dispose();
                }
                _cacheBytes = 0;
                _operation = null;
                RefreshMemoryReadout();
                if (_closed) {
                    ReleaseModel();
                } else {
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
            _status.text = _model != null ? "Ready" : "";
            UpdateControls();
        }

        private VisualElement CreateMemoryReadout() {
            _memory = Group("tg-memory");
            _memory.tooltip = "Allocated GPU buffer bytes for model weights and attention cache.";
            var header = Group("tg-memory-row");
            header.Add(Text("GPU memory", "tg-memory-title"));
            _memoryTotal = Text("", "tg-memory-total");
            header.Add(_memoryTotal);
            _memory.Add(header);

            var bar = Group("tg-memory-bar");
            _weightSegment = Group("tg-memory-weights-segment");
            _cacheSegment = Group("tg-memory-cache-segment");
            bar.Add(_weightSegment);
            bar.Add(_cacheSegment);
            _memory.Add(bar);

            var legend = Group("tg-memory-row");
            _memoryWeights = Text("", "tg-memory-weights");
            _memoryCache = Text("", "tg-memory-cache");
            legend.Add(_memoryWeights);
            legend.Add(_memoryCache);
            _memory.Add(legend);
            return _memory;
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
            _memoryWeights.text = $"Weights  {MemorySize(_weightBytes)}";
            bool showPeak = _operation == null && _cachePeakBytes > 0;
            _memoryCache.text = showPeak
                ? $"Last cache peak  {MemorySize(_cachePeakBytes)}"
                : $"KV cache  {MemorySize(_cacheBytes)}";
            _memoryCache.tooltip = showPeak
                ? "Largest observed cache allocation in the last reply. The cache has been released."
                : "Live GPU buffers for keys, values and recurrent attention states.";
            _weightSegment.style.flexGrow = live > 0 ? (float)_weightBytes / live : 0;
            _cacheSegment.style.flexGrow = live > 0 ? (float)_cacheBytes / live : 0;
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
            _maxTokens.SetEnabled(!busy);
            _prompt.SetEnabled(!busy && _model != null);
            _send.SetEnabled(busy || (_model != null && !string.IsNullOrWhiteSpace(_prompt.value)));
            _send.text = !busy ? "Send" : _model == null ? "Cancel" : "Stop";
        }

        private void ReleaseModel() {
            _model?.Dispose();
            _model = null;
            _tokenizer = null;
            _weightBytes = _cacheBytes = _cachePeakBytes = 0;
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
