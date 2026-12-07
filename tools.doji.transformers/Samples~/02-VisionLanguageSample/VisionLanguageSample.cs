using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using Doji.Downloads;
using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Transformers.Samples.VisionLanguage {

    [RequireComponent(typeof(UIDocument))]
    public sealed class VisionLanguageSample : MonoBehaviour {
        private const string Repository = "qvac/VisionPsy2-490M-GGUF";
        private const string DecoderFile = "VisionPsy2-490M-q4_k_m-imat.gguf";
        private const string ProjectorFile = "mmproj-VisionPsy2-490M-q8.gguf";
        private const string ColorQuestion = "What color is the circle? Answer with one word.";

        [SerializeField] private Texture2D _redCircle;
        [SerializeField] private Texture2D _blueCircle;
        [SerializeField, Tooltip("Optional folder containing the two GGUF files. Leave empty to use AI Model Hub.")]
        private string _localModelFolder;

        private VisionPsy2Session _model;
        private CancellationTokenSource _operation;
        private bool _generating, _stickToEnd = true;
        private VisualElement _boundRoot, _composer, _empty, _attachment, _filePanel, _modelDot;
        private readonly List<Texture2D> _sentImages = new();
        private Texture2D _image, _ownedImage;
        private TextField _prompt, _path;
        private Button _load, _ask, _attach, _open, _browse, _red, _blue, _clear, _newChat, _chooseImage;
        private Label _status, _imageName, _modelName;
        private Image _preview;
        private ScrollView _results;
        private VisionChatIcon _sendIcon;

        private void OnEnable() {
            var root = GetComponent<UIDocument>().rootVisualElement;
            if (root == _boundRoot) {
                ResetChat();
                return;
            }
            _boundRoot = root;
            _load = root.Q<Button>("load");
            _ask = root.Q<Button>("ask");
            _attach = root.Q<Button>("attach");
            _open = root.Q<Button>("open");
            _browse = root.Q<Button>("browse");
            _red = root.Q<Button>("red");
            _blue = root.Q<Button>("blue");
            _clear = root.Q<Button>("clear");
            _newChat = root.Q<Button>("new-chat");
            _prompt = root.Q<TextField>("prompt");
            _path = root.Q<TextField>("path");
            _preview = root.Q<Image>("preview");
            root.Q<Image>("red-preview").image = _redCircle;
            root.Q<Image>("blue-preview").image = _blueCircle;
            _status = root.Q<Label>("status");
            _imageName = root.Q<Label>("image-name");
            _modelName = root.Q<Label>("model-name");
            _results = root.Q<ScrollView>("results");
            _composer = root.Q("composer");
            _empty = root.Q("empty");
            _attachment = root.Q("attachment");
            _filePanel = root.Q("file-panel");
            _modelDot = root.Q("model-dot");
            _sendIcon = root.Q<VisionChatIcon>("send-icon");
            _status.enableRichText = false;
            _imageName.enableRichText = false;
            _prompt.textEdition.placeholder = "Ask about an image or send a message";
            _path.textEdition.placeholder = "Path to a PNG or JPEG";

            _load.clicked += LoadModel;
            _ask.clicked += SendOrStop;
            _attach.clicked += ToggleFileRow;
            _open.clicked += () => OpenImage(_path.value);
            _red.clicked += () => SelectExample(_redCircle, "Red circle");
            _blue.clicked += () => SelectExample(_blueCircle, "Blue circle");
            root.Q<Button>("attach-red").clicked += () => SelectExample(_redCircle, "Red circle");
            root.Q<Button>("attach-blue").clicked += () => SelectExample(_blueCircle, "Blue circle");
            _clear.clicked += () => SetImage(null, "", null);
            _newChat.clicked += ResetChat;
            _chooseImage = root.Q<Button>("choose-image");
#if UNITY_EDITOR
            _browse.clicked += Browse;
            _chooseImage.clicked += Browse;
#else
            _browse.style.display = DisplayStyle.None;
            _chooseImage.clicked += ToggleFileRow;
#endif
            _prompt.RegisterValueChangedCallback(_ => UpdateControls());
            _prompt.RegisterCallback<KeyDownEvent>(OnPromptKey, TrickleDown.TrickleDown);
            _prompt.RegisterCallback<FocusInEvent>(_ => _composer.AddToClassList("composer--focused"));
            _prompt.RegisterCallback<FocusOutEvent>(_ => _composer.RemoveFromClassList("composer--focused"));
            _path.RegisterCallback<KeyDownEvent>(evt => {
                if (evt.keyCode is KeyCode.Return or KeyCode.KeypadEnter) {
                    evt.StopImmediatePropagation();
                    OpenImage(_path.value);
                }
            }, TrickleDown.TrickleDown);
            root.RegisterCallback<GeometryChangedEvent>(evt => {
                root.Q("root").EnableInClassList("app--narrow", evt.newRect.width < 510);
            });
            _results.contentContainer.RegisterCallback<GeometryChangedEvent>(_ => ScrollToEnd());
            _results.verticalScroller.valueChanged += value =>
                _stickToEnd = _results.verticalScroller.highValue - value < 32f;
            ResetChat();
        }

        private void OnDisable() {
            var operation = _operation;
            _operation = null;
            operation?.Cancel();
            _generating = false;
            _model?.Dispose();
            _model = null;
            ReleaseImages();
        }

        private void OnPromptKey(KeyDownEvent evt) {
            if (evt.shiftKey || (evt.keyCode is not (KeyCode.Return or KeyCode.KeypadEnter) && evt.character != '\n')) return;
            evt.StopImmediatePropagation();
            if (!_generating) Ask();
        }

        private void SendOrStop() {
            if (_generating) _operation?.Cancel();
            else Ask();
        }

        private void ToggleFileRow() {
            bool open = _filePanel.ClassListContains("hidden");
            _filePanel.EnableInClassList("hidden", !open);
            if (open) _path.Focus();
            else _prompt.Focus();
        }


        private async void LoadModel() {
            if (_operation != null || _model != null) return;
            using var operation = new CancellationTokenSource();
            _operation = operation;
            var token = operation.Token;
            UpdateControls();
            try {
                string decoderPath, projectorPath;
                if (string.IsNullOrWhiteSpace(_localModelFolder)) {
                    SetStatus("Preparing AI Model Hub download…");
                    var progress = new Progress<DownloadProgress>(item => {
                        if (_operation == operation && item.TotalBytes is long total && total > 0) {
                            SetStatus($"Downloading model files… {item.DownloadedBytes / (double)total:P0}");
                        }
                    });
                    var repo = await ModelRepository.OpenAsync(Repository, progress, token);
                    decoderPath = await repo.GetFilePathAsync(DecoderFile);
                    projectorPath = await repo.GetFilePathAsync(ProjectorFile);
                } else {
                    decoderPath = Path.Combine(_localModelFolder, DecoderFile);
                    projectorPath = Path.Combine(_localModelFolder, ProjectorFile);
                }
                token.ThrowIfCancellationRequested();
                SetStatus("Loading VisionPsy2-490M…");
                await Awaitable.NextFrameAsync(token);
                _model = new VisionPsy2Session(decoderPath, projectorPath);
                SetStatus("");
            } catch (OperationCanceledException) {
                if (_operation == operation) SetStatus("Load stopped.");
            } catch (Exception e) {
                if (_operation == operation) SetStatus(e.GetBaseException().Message, error: true);
            } finally {
                Finish(operation);
            }
        }

        private async void Ask() {
            string prompt = _prompt.value.Trim();
            if (_operation != null || _model == null || prompt.Length == 0) return;
            using var operation = new CancellationTokenSource();
            _operation = operation;
            _generating = true;
            Texture2D image = _image;
            string imageName = _imageName.text;
            if (_ownedImage) {
                _sentImages.Add(_ownedImage);
                _ownedImage = null;
            }
            _prompt.value = "";
            _prompt.SelectRange(0, 0);
            SetImage(null, "", null);
            _filePanel.AddToClassList("hidden");
            _empty.AddToClassList("hidden");
            _stickToEnd = true;
            AddUserMessage(prompt, image, imageName);
            var (row, answer, typing) = AddReply();
            UpdateControls();
            try {
                using var generation = _model.Generate(image, prompt, maxNewTokens: 96).GetEnumerator();
                bool hasAnswer = false;
                while (true) {
                    await Awaitable.NextFrameAsync(operation.Token);
                    if (!generation.MoveNext()) break;
                    hasAnswer |= !string.IsNullOrWhiteSpace(generation.Current);
                    if (hasAnswer) {
                        typing.RemoveFromHierarchy();
                        answer.text = generation.Current;
                        ScrollToEnd();
                    }
                }
                if (!hasAnswer) answer.text = "The model returned an empty answer.";
            } catch (OperationCanceledException) {
                if (_operation == operation && string.IsNullOrWhiteSpace(answer.text)) answer.text = "Generation stopped.";
            } catch (Exception e) {
                if (_operation == operation) {
                    row.AddToClassList("message--error");
                    answer.text = e.GetBaseException().Message;
                }
            } finally {
                typing.RemoveFromHierarchy();
                Finish(operation);
                if (isActiveAndEnabled && _operation == null) _prompt.Focus();
            }
        }

        private void AddUserMessage(string text, Texture2D image, string imageName) {
            var row = new VisualElement();
            row.AddToClassList("message");
            row.AddToClassList("message--user");
            var content = new VisualElement();
            content.AddToClassList("message__user-content");
            if (image) {
                float scale = Mathf.Min(240f / image.width, 176f / image.height);
                var preview = new Image { image = image, scaleMode = UnityEngine.ScaleMode.ScaleToFit };
                var media = new VisualElement { tooltip = imageName };
                media.style.width = image.width * scale;
                media.style.height = image.height * scale;
                media.AddToClassList("message__image");
                media.Add(preview);
                content.Add(media);
            }
            var bubble = new VisualElement();
            bubble.AddToClassList("message__bubble");
            bubble.Add(MessageText(text));
            content.Add(bubble);
            row.Add(content);
            _results.Add(row);
        }

        private (VisualElement Row, Label Text, VisualElement Typing) AddReply() {
            var row = new VisualElement();
            row.AddToClassList("message");
            var avatar = new VisualElement();
            avatar.AddToClassList("message__avatar");
            var icon = new VisionChatIcon(VisionChatIcon.Shape.Sparkle);
            icon.AddToClassList("message__avatar-icon");
            avatar.Add(icon);
            row.Add(avatar);
            var body = new VisualElement();
            body.AddToClassList("message__body");
            var typing = new VisualElement { tooltip = "Generating a response" };
            typing.AddToClassList("typing");
            for (int i = 0; i < 3; i++) {
                var dot = new VisualElement();
                dot.AddToClassList("typing__dot");
                typing.Add(dot);
            }
            int phase = 0;
            typing.schedule.Execute(() => {
                for (int i = 0; i < typing.childCount; i++) {
                    typing[i].EnableInClassList("typing__dot--on", i == phase % 3);
                }
                phase++;
            }).Every(180);
            body.Add(typing);
            var label = MessageText("");
            body.Add(label);
            row.Add(body);
            _results.Add(row);
            ScrollToEnd();
            return (row, label, typing);
        }

        private static Label MessageText(string text) {
            var label = new Label(text) { enableRichText = false };
            label.AddToClassList("message__text");
            return label;
        }

        private void ScrollToEnd() {
            if (_stickToEnd) _results.scrollOffset = new Vector2(0, Mathf.Max(0f, _results.verticalScroller.highValue));
        }

        private void Finish(CancellationTokenSource operation) {
            if (_operation != operation) return;
            _operation = null;
            _generating = false;
            UpdateControls();
        }

        private void SelectExample(Texture2D texture, string label) {
            SetImage(texture, label, null);
            _filePanel.AddToClassList("hidden");
            _prompt.value = ColorQuestion;
            _prompt.Focus();
            _prompt.SelectRange(ColorQuestion.Length, ColorQuestion.Length);
        }

#if UNITY_EDITOR
        private void Browse() {
            string path = UnityEditor.EditorUtility.OpenFilePanelWithFilters("Choose an image", "", new[] {
                "PNG or JPEG", "png,jpg,jpeg"
            });
            if (!string.IsNullOrEmpty(path)) OpenImage(path);
        }
#endif

        private void OpenImage(string path) {
            if (string.IsNullOrWhiteSpace(path)) {
                SetStatus("Enter the path to a PNG or JPEG image.", error: true);
                return;
            }
            Texture2D texture = null;
            try {
                path = path.Trim().Trim('"');
                byte[] bytes = File.ReadAllBytes(path);
                texture = new Texture2D(2, 2, TextureFormat.RGBA32, false);
                if (!texture.LoadImage(bytes)) throw new InvalidDataException("Choose a valid PNG or JPEG image.");
                SetImage(texture, Path.GetFileName(path), texture);
                texture = null;
                _path.value = "";
                _filePanel.AddToClassList("hidden");
                _prompt.Focus();
            } catch (Exception e) {
                SetStatus(e.GetBaseException().Message, error: true);
            } finally {
                if (texture) Destroy(texture);
            }
        }

        private void SetImage(Texture2D texture, string label, Texture2D owned) {
            _preview.image = texture;
            if (_ownedImage) Destroy(_ownedImage);
            _ownedImage = owned;
            _image = texture;
            _imageName.text = label;
            _imageName.tooltip = label;
            _attachment.EnableInClassList("hidden", !texture);
            if (_operation == null) SetStatus("");
            UpdateControls();
        }

        private void ReleaseImages() {
            if (_ownedImage) Destroy(_ownedImage);
            foreach (var image in _sentImages) Destroy(image);
            _sentImages.Clear();
            _ownedImage = null;
            _image = null;
        }

        private void ResetChat() {
            _results.Clear();
            ReleaseImages();
            _empty.RemoveFromClassList("hidden");
            _filePanel.AddToClassList("hidden");
            _prompt.value = "";
            _path.value = "";
            _stickToEnd = true;
            _results.scrollOffset = Vector2.zero;
            SetImage(null, "", null);
        }

        private void SetStatus(string status, bool error = false) {
            _status.text = status;
            _status.EnableInClassList("hidden", string.IsNullOrEmpty(status));
            _status.EnableInClassList("status--error", error);
        }

        private void UpdateControls() {
            bool busy = _operation != null, loaded = _model != null;
            _load.SetEnabled(!busy && !loaded);
            _load.EnableInClassList("model-picker--ready", loaded);
            _modelDot.EnableInClassList("model-dot--ready", loaded);
            _modelName.text = loaded ? "VisionPsy2-490M" : busy ? "Loading model…" : "Load VisionPsy2-490M";
            _ask.SetEnabled(_generating || (!busy && loaded && !string.IsNullOrWhiteSpace(_prompt.value)));
            _ask.tooltip = _generating ? "Stop" : "Send";
            _ask.EnableInClassList("send-button--stop", _generating);
            _sendIcon.IconShape = _generating ? VisionChatIcon.Shape.Stop : VisionChatIcon.Shape.Send;
            _prompt.SetEnabled(!busy);
            _path.SetEnabled(!busy);
            _red.SetEnabled(!busy);
            _blue.SetEnabled(!busy);
            _clear.SetEnabled(!busy && _image);
            _open.SetEnabled(!busy);
            _browse.SetEnabled(!busy);
            _attach.SetEnabled(!busy);
            _chooseImage.SetEnabled(!busy);
            _filePanel.SetEnabled(!busy);
            _newChat.SetEnabled(!busy && (_results.contentContainer.childCount > 0 || _image || !string.IsNullOrEmpty(_prompt.value)));
        }
    }
}
