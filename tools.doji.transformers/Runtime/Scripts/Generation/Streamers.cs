using System;
using System.Collections.Generic;

namespace Doji.AI.Transformers {

    /// <summary>
    /// Gets the tokens of <see cref="PreTrainedModel.Generate"/> as they come: first the prompt, then each new token.
    /// </summary>
    public abstract class BaseStreamer {

        public abstract void Put(IReadOnlyList<int> tokenIds);

        /// <summary>
        /// Called when generation ends.
        /// </summary>
        public abstract void End();
    }

    /// <summary>
    /// Decodes the tokens as they come and passes on each new piece of text, as transformers' <c>TextStreamer</c> does.
    /// </summary>
    public class TextStreamer : BaseStreamer {

        private readonly PreTrainedTokenizerBase _tokenizer;
        private readonly Action<string> _onText;
        private readonly bool _skipSpecialTokens;
        private bool _skipPrompt;
        private readonly List<int> _tokens = new();
        private int _printed;

        /// <param name="onText">Gets each new piece of text.</param>
        /// <param name="skipPrompt">Whether to leave out the prompt.</param>
        /// <param name="skipSpecialTokens">Whether to leave out special tokens such as the end-of-sequence token.</param>
        public TextStreamer(PreTrainedTokenizerBase tokenizer, Action<string> onText, bool skipPrompt = false, bool skipSpecialTokens = true) {
            _tokenizer = tokenizer;
            _onText = onText;
            _skipPrompt = skipPrompt;
            _skipSpecialTokens = skipSpecialTokens;
        }

        public override void Put(IReadOnlyList<int> tokenIds) {
            if (_skipPrompt) {
                _skipPrompt = false;
                return;
            }
            _tokens.AddRange(tokenIds);
            string text = _tokenizer.Decode(_tokens, skipSpecialTokens: _skipSpecialTokens);
            // Wait for the rest of a character that spans several tokens.
            if (!text.EndsWith("�") && text.Length > _printed) {
                _onText(text[_printed..]);
                _printed = text.Length;
            }
        }

        public override void End() {
            string text = _tokenizer.Decode(_tokens, skipSpecialTokens: _skipSpecialTokens);
            if (text.Length > _printed) {
                _onText(text[_printed..]);
            }
            _tokens.Clear();
            _printed = 0;
        }
    }

    /// <summary>Decodes chat replies while preserving the reasoning delimiters.</summary>
    internal sealed class ChatReplyStreamer : TextStreamer {

        private const string ThinkOpen = "<think>";
        private const string ThinkClose = "</think>";

        internal static bool OpensReasoning(string prompt) => prompt.TrimEnd().EndsWith(ThinkOpen, StringComparison.Ordinal);

        internal static (string reasoning, string answer, bool isThinking) SplitReply(string reply, bool thinkingInPrompt, bool streaming) {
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

        // Keep thinking markers even when the tokenizer treats them as special tokens.
        private readonly Dictionary<int, string> _hiddenMarkers = new();
        private readonly Action<string> _onText;
        private bool _skipPrompt = true;

        internal ChatReplyStreamer(PreTrainedTokenizerBase tokenizer, Action<string> onText) : base(tokenizer, onText) {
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
}
