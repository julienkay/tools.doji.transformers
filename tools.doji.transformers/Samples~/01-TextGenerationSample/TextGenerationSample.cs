using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Transformers.Samples.TextGeneration {

    /// <summary>
    /// A chat with a language model selected from the scene's model list.
    /// The UI is a UI Toolkit document, <c>UI/TextGenerationSample.uxml</c>.
    /// </summary>
    [RequireComponent(typeof(UIDocument))]
    public class TextGenerationSample : MonoBehaviour {

        /// <summary>A model to choose from, and the size of its model file, which the model list shows.</summary>
        [Serializable]
        public class ModelOption {
            /// <summary>
            /// A repository of an AI Model Hub manifest. An id that ends with <c>.gguf</c> is a GGUF file of llama.cpp:
            /// <c>repository/file.gguf</c> for a file of a repository in the manifest, such as
            /// <c>ggml-org/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q8_0.gguf</c>, or the path of a file on disk: an absolute path,
            /// or a path in <c>Assets/StreamingAssets</c>. The model and the tokenizer load from the file.
            /// </summary>
            public string Id;

            /// <summary>The size of the model file in GB (10^9 bytes). 0 shows no size.</summary>
            public float SizeGB;

            public ModelOption() { }

            public ModelOption(string id, float sizeGB) {
                Id = id;
                SizeGB = sizeGB;
            }
        }

        /// <summary>
        /// The models to choose from. Use local GGUF files or entries from the project's AI Model Hub manifest.
        /// </summary>
        public ModelOption[] Models = Array.Empty<ModelOption>();
        public int MaxNewTokens = 256;

        /// <summary>
        /// Sampling settings, as the model card of SmolLM2 recommends. Greedy decoding (DoSample off) makes small
        /// models repeat earlier answers of the chat.
        /// </summary>
        public bool DoSample = true;
        public float Temperature = 0.2f;
        public float TopP = 0.9f;

        /// <summary>The prompts that the empty chat offers.</summary>
        public string[] Suggestions = {
            "What is the capital of France?",
            "Tell me a joke.",
            "Explain gravity in one sentence.",
            "Write a haiku about the sea.",
        };

        private PreTrainedModel _model;
        private PreTrainedTokenizerBase _tokenizer;
        private const string ThinkOpen = "<think>";
        private const string ThinkClose = "</think>";

        private readonly List<object> _messages = new();
        private CancellationTokenSource _cancel = new();
        private int _selected = -1;
        private bool _loading, _generating;

        /// <summary>Whether the chat follows new text. Scrolling up stops it, scrolling to the end starts it again.</summary>
        private bool _stickToEnd = true;

        /// <summary>Counts the cleared chats, so a generation that ends after a clear leaves the new chat alone.</summary>
        private int _chat;

        private Button _modelButton;
        private Label _modelName, _modelFormat, _modelSize;
        private VisualElement _modelMenu;
        private ScrollView _modelList;
        private ScrollView _messageList;
        private VisualElement _empty, _suggestions, _composer;
        private Label _emptyHint, _status;
        private TextField _input;
        private Button _send, _clear;
        private ChatIcon _sendIcon;

        private void OnEnable() {
            var root = GetComponent<UIDocument>().rootVisualElement;
            _modelButton = root.Q<Button>("model");
            _modelName = root.Q<Label>("modelName");
            _modelFormat = root.Q<Label>("modelFormat");
            _modelSize = root.Q<Label>("modelSize");
            _modelName.text = "Choose a model";
            _modelMenu = root.Q("modelMenu");
            _modelList = root.Q<ScrollView>("modelList");
            _messageList = root.Q<ScrollView>("messages");
            _empty = root.Q("empty");
            _emptyHint = root.Q<Label>("emptyHint");
            _suggestions = root.Q("suggestions");
            _status = root.Q<Label>("status");
            _input = root.Q<TextField>("input");
            _composer = _input.parent;
            _send = root.Q<Button>("send");
            _sendIcon = root.Q<ChatIcon>("sendIcon");
            _clear = root.Q<Button>("clear");

            _messageList.contentContainer.RegisterCallback<GeometryChangedEvent>(_ => {
                if (_stickToEnd) {
                    _messageList.scrollOffset = new Vector2(0, float.MaxValue);
                }
            });
            _messageList.verticalScroller.valueChanged += value =>
                _stickToEnd = _messageList.verticalScroller.highValue - value < 40f;

            _modelButton.clicked += () => ShowModelMenu(true);
            // The overlay covers the app: a click outside the panel closes the menu.
            _modelMenu.RegisterCallback<PointerDownEvent>(e => {
                if (e.target == _modelMenu) {
                    ShowModelMenu(false);
                }
            });
            root.RegisterCallback<KeyDownEvent>(e => {
                if (e.keyCode == KeyCode.Escape) {
                    ShowModelMenu(false);
                }
            }, TrickleDown.TrickleDown);
            BuildModelMenu();

            _input.textEdition.placeholder = "Message the model";
            _input.RegisterCallback<KeyDownEvent>(OnInputKey, TrickleDown.TrickleDown);
            _input.RegisterValueChangedCallback(_ => UpdateControls());
            _input.RegisterCallback<FocusInEvent>(_ => _composer.AddToClassList("composer--focused"));
            _input.RegisterCallback<FocusOutEvent>(_ => _composer.RemoveFromClassList("composer--focused"));
            _send.clicked += OnSendOrStop;
            _clear.clicked += Clear;

            _suggestions.Clear();
            foreach (string suggestion in Suggestions) {
                var chip = new Button(() => {
                    if (CanSendText(suggestion)) {
                        Send(suggestion);
                    }
                }) { text = suggestion };
                chip.AddToClassList("suggestion");
                _suggestions.Add(chip);
            }
            UpdateControls();
        }

        /// <summary>Loads the model at <paramref name="index"/> of <see cref="Models"/>, as a choice in the model list does.</summary>
        public void SelectModel(int index) {
            if (index == _selected && (_loading || _model != null)) {
                return;
            }
            var option = Models[index];
            _modelName.text = DisplayName(option.Id);
            SetFormatChip(_modelFormat, option.Id);
            _modelSize.text = SizeText(option);
            for (int i = 0; i < _modelList.childCount; i++) {
                _modelList[i].EnableInClassList("model-menu__item--selected", i == index);
            }
            Load(index);
        }

        /// <summary>One row per model: a check mark for the loaded one, the name, the file format and the size.</summary>
        private void BuildModelMenu() {
            _modelList.Clear();
            for (int i = 0; i < Models.Length; i++) {
                int index = i;
                var item = new Button(() => {
                    ShowModelMenu(false);
                    SelectModel(index);
                });
                item.AddToClassList("model-menu__item");
                var check = new ChatIcon(ChatIcon.Shape.Check);
                check.AddToClassList("model-menu__check");
                item.Add(check);
                var name = new Label(DisplayName(Models[i].Id));
                name.AddToClassList("model-menu__name");
                item.Add(name);
                var format = new Label();
                format.AddToClassList("format-chip");
                SetFormatChip(format, Models[i].Id);
                item.Add(format);
                var size = new Label(SizeText(Models[i]));
                size.AddToClassList("model-menu__size");
                item.Add(size);
                _modelList.Add(item);
            }
        }

        private void ShowModelMenu(bool show) {
            _modelMenu.EnableInClassList("hidden", !show);
        }

        private static string SizeText(ModelOption option) => option.SizeGB > 0 ? $"{option.SizeGB:0.0} GB" : "";

        /// <summary>The file format: GGUF for a GGUF file, Sentis for a repository of .sentis files, otherwise ONNX.</summary>
        private static string Format(string modelId) =>
            IsGguf(modelId) ? "GGUF" : modelId.Contains("-sentis", StringComparison.OrdinalIgnoreCase) ? "Sentis" : "ONNX";

        private static void SetFormatChip(Label chip, string modelId) {
            string format = Format(modelId);
            chip.text = format;
            foreach (string f in new[] { "GGUF", "Sentis", "ONNX" }) {
                chip.EnableInClassList("format-chip--" + f.ToLowerInvariant(), f == format);
            }
        }

        private static bool IsGguf(string modelId) => modelId.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

        /// <summary>
        /// The path of a GGUF file on disk, or null for a file of a repository in AI Model Hub.
        /// </summary>
        private static string GgufPath(string modelId) {
            if (Path.IsPathRooted(modelId)) {
                return modelId;
            }
            string path = Path.Combine(Application.streamingAssetsPath, modelId);
            return File.Exists(path) ? path : null;
        }

        /// <summary>
        /// Splits <c>owner/name/file.gguf</c> into the repository and the file in it.
        /// </summary>
        private static (string Repository, string File) GgufRepositoryFile(string modelId) {
            string[] parts = modelId.Split('/');
            return parts.Length < 3
                ? throw new ArgumentException($"'{modelId}' is not a GGUF file on disk or a file of a repository (owner/name/file.gguf).")
                : (parts[0] + "/" + parts[1], string.Join("/", parts.Skip(2)));
        }

        private static string DisplayName(string modelId) {
            if (IsGguf(modelId)) {
                return Path.GetFileNameWithoutExtension(modelId);
            }
            string name = modelId.Split('/').Last();
            foreach (string suffix in new[] { "-onnx", "-sentis-float16", "-sentis-uint8" }) {
                if (name.EndsWith(suffix)) {
                    return name[..^suffix.Length];
                }
            }
            return name;
        }

        private void OnInputKey(KeyDownEvent evt) {
            // Enter sends, Shift+Enter adds a line.
            bool enter = evt.keyCode is KeyCode.Return or KeyCode.KeypadEnter || evt.character == '\n';
            if (enter && !evt.shiftKey) {
                evt.StopImmediatePropagation();
                if (evt.keyCode != KeyCode.None && CanSend) {
                    Send(_input.value);
                }
            }
        }

        private bool CanSendText(string text) => _model != null && !_loading && !_generating && !string.IsNullOrWhiteSpace(text);
        private bool CanSend => CanSendText(_input.value);

        private void OnSendOrStop() {
            if (_generating) {
                Stop();
            } else if (CanSend) {
                Send(_input.value);
            }
        }

        private async void Load(int index) {
            Unload();
            _selected = index;
            string modelId = Models[index].Id;
            _loading = true;
            UpdateControls();
            SetStatus($"Loading {DisplayName(modelId)}...");
            var cancel = _cancel;
            try {
                PreTrainedTokenizerBase tokenizer;
                PreTrainedModel model;
                if (IsGguf(modelId) && GgufPath(modelId) is string path) {
                    // FromGguf reads the file on the main thread. Wait a frame so the status shows first.
                    await Awaitable.NextFrameAsync(cancel.Token);
                    tokenizer = AutoTokenizer.FromGguf(path);
                    model = AutoModelForCausalLM.FromGguf(path);
                } else if (IsGguf(modelId)) {
                    var (repository, file) = GgufRepositoryFile(modelId);
                    tokenizer = await AutoTokenizer.FromPretrainedAsync(repository, cancellationToken: cancel.Token, ggufFile: file);
                    model = await AutoModelForCausalLM.FromPretrainedAsync(repository, cancellationToken: cancel.Token, ggufFile: file);
                } else {
                    tokenizer = await AutoTokenizer.FromPretrainedAsync(modelId, cancellationToken: cancel.Token);
                    model = await AutoModelForCausalLM.FromPretrainedAsync(modelId, cancellationToken: cancel.Token);
                }
                if (cancel.IsCancellationRequested) {
                    model.Dispose();
                    return;
                }
                _tokenizer = tokenizer;
                _model = model;
                SetStatus(ReadyText);
            } catch (OperationCanceledException) {
                return;
            } catch (Exception e) {
                Debug.LogException(e);
                SetStatus(IsGguf(modelId) && GgufPath(modelId) is string path
                    ? $"Could not load {path}. See the Console."
                    : $"Could not load {DisplayName(modelId)}. Check its entry in your project’s AI Model Hub manifest and see the Console.");
            }
            _loading = false;
            UpdateControls();
            _input.Focus();
        }

        private string ReadyText => "Small language models make mistakes. Check important facts.";

        private void Unload() {
            Stop();
            _model?.Dispose();
            _model = null;
            _tokenizer = null;
            ClearMessages();
        }

        private async void Send(string text) {
            text = text.Trim();
            _input.value = "";
            // Resets the native caret state too. Without it, Up arrow in the cleared field can crash the Editor
            // (TextSelectionService::LineCharacterPosition, Unity 6000.6.4f1) after a multiline prompt.
            _input.SelectRange(0, 0);
            _messages.Add(ChatMessage.User(text));
            AddUserMessage(text);
            var (message, thinking, thinkingText, reply) = AddAssistantMessage();
            _generating = true;
            UpdateControls();

            var cancel = _cancel;
            int chat = _chat;
            string replyText = "";
            bool thinkingInPrompt = false;
            var (reasoning, answer) = ("", "");

            void RenderReply(bool streaming) {
                var parts = SplitReply(replyText, thinkingInPrompt, streaming);
                (reasoning, answer) = (parts.reasoning, parts.answer);
                message.EnableInClassList("message--thinking", parts.isThinking);
                thinking.EnableInClassList("hidden", reasoning.Length == 0);
                thinkingText.text = reasoning;
                reply.text = answer;
                reply.EnableInClassList("hidden", answer.Length == 0);
                if (reasoning.Length > 0 || answer.Length > 0) {
                    message.RemoveFromClassList("message--pending");
                }
            }

            try {
                string prompt = _tokenizer.ApplyChatTemplate(_messages, addGenerationPrompt: true);
                // Some templates open the block in the prompt. The model generates the closing tag.
                thinkingInPrompt = prompt.TrimEnd().EndsWith(ThinkOpen, StringComparison.Ordinal);
                RenderReply(streaming: true);
                int[] promptIds = _tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();
                var streamer = new ReplyStreamer(_tokenizer, piece => {
                    replyText += piece;
                    RenderReply(streaming: true);
                });
                var config = _model.GenerationConfig.Clone();
                config.MaxNewTokens = MaxNewTokens;
                config.DoSample = DoSample;
                config.Temperature = Temperature;
                config.TopP = TopP;
                if (_model.SupportsStaticCache) {
                    // Writes each step in place: faster steps when the conversation gets long.
                    config.CacheImplementation = "static";
                }
                float start = Time.realtimeSinceStartup;
                int[] sequence = await _model.GenerateAsync(promptIds, config, streamer, cancellationToken: cancel.Token);
                int newTokens = sequence.Length - promptIds.Length;
                SetStatus($"{newTokens} tokens at {newTokens / (Time.realtimeSinceStartup - start):F1} tokens/s");
            } catch (OperationCanceledException) {
                SetStatus("Stopped.");
            } catch (Exception e) {
                Debug.LogException(e);
                message.RemoveFromClassList("message--thinking");
                message.RemoveFromClassList("message--pending");
                message.AddToClassList("message--error");
                reply.RemoveFromClassList("hidden");
                reply.text = "Could not generate an answer. See the Console.";
                SetStatus("");
            }
            if (chat == _chat) {
                if (!message.ClassListContains("message--error")) {
                    RenderReply(streaming: false);
                }
                // Pass the reasoning separately so the next chat template can decide whether to reuse it.
                if (reasoning.Length > 0) {
                    _messages.Add(new Dictionary<string, object> {
                        ["role"] = "assistant",
                        ["reasoning_content"] = reasoning,
                        ["content"] = answer,
                    });
                } else if (answer.Length > 0) {
                    _messages.Add(ChatMessage.Assistant(answer));
                } else if (message.ClassListContains("message--pending")) {
                    message.RemoveFromHierarchy();
                }
            }
            _generating = false;
            UpdateControls();
            _input.Focus();
        }

        private static (string reasoning, string answer, bool isThinking) SplitReply(string reply, bool thinkingInPrompt, bool streaming) {
            var text = reply.TrimStart();
            if (streaming && text.Length < ThinkOpen.Length && ThinkOpen.StartsWith(text, StringComparison.Ordinal)) {
                return ("", "", thinkingInPrompt);
            }
            if (text.StartsWith(ThinkOpen, StringComparison.Ordinal)) {
                text = text[ThinkOpen.Length..];
            } else if (!thinkingInPrompt) {
                return ("", text.TrimEnd(), false);
            }

            int close = text.IndexOf(ThinkClose, StringComparison.Ordinal);
            if (close >= 0) {
                return (text[..close].Trim(), text[(close + ThinkClose.Length)..].Trim(), false);
            }

            // A closing marker can span several streamed pieces. Keep its partial text out of the foldout.
            int lastTag = text.LastIndexOf('<');
            if (streaming && lastTag >= 0 && ThinkClose.StartsWith(text[lastTag..], StringComparison.Ordinal)) {
                text = text[..lastTag];
            }
            return (text.Trim(), "", streaming);
        }

        // Keep thinking markers even when the tokenizer marks them special. TextStreamer still skips other special tokens.
        private sealed class ReplyStreamer : TextStreamer {
            private readonly Dictionary<int, string> _hiddenMarkers = new();
            private readonly Action<string> _onText;
            private bool _skipPrompt = true;

            public ReplyStreamer(PreTrainedTokenizerBase tokenizer, Action<string> onText) : base(tokenizer, onText) {
                _onText = onText;
                foreach (string marker in new[] { ThinkOpen, ThinkClose }) {
                    if (tokenizer.ConvertTokensToIds(marker) is int id &&
                        tokenizer.ConvertIdsToTokens(id) == marker &&
                        tokenizer.Decode(new[] { id }, skipSpecialTokens: true).Length == 0) {
                        _hiddenMarkers[id] = marker;
                    }
                }
            }

            public override void Put(IReadOnlyList<int> tokenIds) {
                if (_skipPrompt) {
                    _skipPrompt = false;
                    return;
                }
                if (_hiddenMarkers.Count == 0) {
                    base.Put(tokenIds);
                    return;
                }
                foreach (int id in tokenIds) {
                    if (_hiddenMarkers.TryGetValue(id, out string marker)) {
                        _onText(marker);
                    } else {
                        base.Put(new[] { id });
                    }
                }
            }
        }

        /// <summary>
        /// Stops the generation. It ends at the next token: until then, <see cref="_generating"/> stays true, so
        /// no other generation starts on the same model.
        /// </summary>
        private void Stop() {
            _cancel.Cancel();
            _cancel = new CancellationTokenSource();
        }

        private void Clear() {
            Stop();
            ClearMessages();
            SetStatus(_model != null ? ReadyText : "");
            UpdateControls();
            _input.Focus();
        }

        private void ClearMessages() {
            _chat++;
            _messages.Clear();
            _messageList?.Clear();
        }

        private void AddUserMessage(string text) {
            var message = NewMessage("message--user");
            var bubble = new VisualElement();
            bubble.AddToClassList("message__bubble");
            bubble.Add(NewText(text));
            message.Add(bubble);
            AddMessage(message);
        }

        /// <summary>Adds an answer with a generation status and a collapsed reasoning foldout.</summary>
        private (VisualElement message, Foldout thinking, Label thinkingText, Label reply) AddAssistantMessage() {
            var message = NewMessage("message--assistant", "message--pending");
            var avatar = new VisualElement();
            avatar.AddToClassList("message__avatar");
            var avatarIcon = new ChatIcon(ChatIcon.Shape.Sparkle);
            avatarIcon.AddToClassList("message__avatar-icon");
            avatar.Add(avatarIcon);
            message.Add(avatar);

            var body = new VisualElement();
            body.AddToClassList("message__body");
            var typing = new VisualElement();
            typing.AddToClassList("typing");
            for (int i = 0; i < 3; i++) {
                var dot = new VisualElement();
                dot.AddToClassList("typing__dot");
                typing.Add(dot);
            }
            int phase = 0;
            typing.schedule.Execute(() => {
                if (!message.ClassListContains("message--pending")) {
                    typing.RemoveFromHierarchy();
                    return;
                }
                for (int i = 0; i < typing.childCount; i++) {
                    typing[i].EnableInClassList("typing__dot--on", i == phase % 3);
                }
                phase++;
            }).Every(300);
            body.Add(typing);
            var thinkingStatus = new Label("Thinking…");
            thinkingStatus.AddToClassList("message__thinking-status");
            body.Add(thinkingStatus);
            var thinking = new Foldout { text = "Reasoning", value = false };
            thinking.AddToClassList("message__thinking");
            thinking.AddToClassList("hidden");
            var thinkingText = NewText("");
            thinking.Add(thinkingText);
            body.Add(thinking);
            var reply = NewText("");
            body.Add(reply);
            message.Add(body);
            AddMessage(message);
            return (message, thinking, thinkingText, reply);
        }

        private static VisualElement NewMessage(params string[] classes) {
            var message = new VisualElement();
            message.AddToClassList("message");
            message.AddToClassList("message--enter");
            foreach (string c in classes) {
                message.AddToClassList(c);
            }
            // Fades and slides in once it has a layout.
            message.RegisterCallbackOnce<GeometryChangedEvent>(_ => message.RemoveFromClassList("message--enter"));
            return message;
        }

        private static Label NewText(string text) {
            var label = new Label(text) { enableRichText = false };
            label.selection.isSelectable = true;
            label.AddToClassList("message__text");
            return label;
        }

        private void AddMessage(VisualElement message) {
            _messageList.Add(message);
            UpdateEmpty();
            // A new message always scrolls to it. The layout scrolls once it knows the new height.
            _stickToEnd = true;
        }

        private void SetStatus(string text) {
            if (_status != null) {
                _status.text = text;
            }
        }

        private void UpdateEmpty() {
            _empty?.EnableInClassList("hidden", _messageList.childCount > 0);
        }

        private void UpdateControls() {
            if (_send == null) {
                return;
            }
            UpdateEmpty();
            _emptyHint.text = _loading
                ? "Loading the model..."
                : _model != null ? $"{DisplayName(Models[_selected].Id)} runs on this device."
                : Models.Length > 0 ? "Choose a model to start chatting."
                : "Add a local GGUF path or an AI Model Hub repository to Models in the Inspector.";
            _modelButton.SetEnabled(Models.Length > 0 && !_generating);
            _input.SetEnabled(_model != null && !_loading);
            _sendIcon.IconShape = _generating ? ChatIcon.Shape.Stop : ChatIcon.Shape.Send;
            _send.EnableInClassList("send-button--stop", _generating);
            _send.SetEnabled(_generating || CanSend);
            _clear.SetEnabled(_model != null && !_loading);
            _suggestions.SetEnabled(_model != null && !_loading && !_generating);
        }

        private void OnDestroy() {
            Unload();
        }
    }
}
