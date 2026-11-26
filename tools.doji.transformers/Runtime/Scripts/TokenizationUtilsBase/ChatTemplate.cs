using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using Newtonsoft.Json.Linq;

namespace Doji.AI.Transformers {

    /// <summary>
    /// One message of a chat, for <see cref="PreTrainedTokenizerBase.ApplyChatTemplate"/>.
    /// </summary>
    public readonly struct ChatMessage {

        /// <summary>"system", "user" or "assistant".</summary>
        public string Role { get; }

        public string Content { get; }

        public ChatMessage(string role, string content) {
            Role = role;
            Content = content;
        }

        public static ChatMessage System(string content) => new ChatMessage("system", content);
        public static ChatMessage User(string content) => new ChatMessage("user", content);
        public static ChatMessage Assistant(string content) => new ChatMessage("assistant", content);
    }

    public abstract partial class PreTrainedTokenizerBase {

        /// <summary>
        /// Formats a chat as the model's chat template does.
        /// </summary>
        /// <remarks>
        /// The templates are Jinja, which this package does not run. It recognizes three common forms instead:
        /// ChatML (<c>&lt;|im_start|&gt;role\ncontent&lt;|im_end|&gt;\n</c>, SmolLM2 and Qwen), with the default system
        /// prompt the template adds when the chat has none, Phi-3 (<c>&lt;|role|&gt;\ncontent&lt;|end|&gt;\n</c>), and
        /// Llama 3 (<c>&lt;|start_header_id|&gt;role&lt;|end_header_id|&gt;\n\ncontent&lt;|eot_id|&gt;</c>). The Llama 3.1,
        /// 3.2 and 3.3 templates always start with a system message with the knowledge cutoff and the date: today's
        /// date where the template calls <c>strftime_now</c>, as transformers passes it, and the template's default
        /// date otherwise. Tool calls are not supported.
        /// In the ChatML form of Qwen3.5, the generation prompt opens a thinking block, which is empty unless
        /// <paramref name="enableThinking"/> is true.
        /// </remarks>
        /// <param name="addGenerationPrompt">Whether to end with the start of an assistant message, for generation.</param>
        /// <param name="enableThinking">The <c>enable_thinking</c> argument of the template: whether the model may
        /// reason in a thinking block before it answers.</param>
        public string ApplyChatTemplate(IEnumerable<ChatMessage> messages, bool addGenerationPrompt = true, bool enableThinking = false) {
            string template = Config.ChatTemplate?.Type == JTokenType.String ? (string)Config.ChatTemplate : null;
            var list = messages.ToList();
            var text = new StringBuilder();
            if (template != null && template.Contains("<|im_start|>")) {
                if (list.Count > 0 && list[0].Role != "system") {
                    // The line breaks are real ones, or "\n" escapes in the template's string literal (Qwen2.5).
                    Match system = Regex.Match(template, @"'<\|im_start\|>system(?:\n|\\n)([^']*?)<\|im_end\|>(?:\n|\\n)'", RegexOptions.Singleline);
                    if (system.Success) {
                        text.Append($"<|im_start|>system\n{system.Groups[1].Value}<|im_end|>\n");
                    }
                }
                foreach (ChatMessage message in list) {
                    text.Append($"<|im_start|>{message.Role}\n{message.Content}<|im_end|>\n");
                }
                if (addGenerationPrompt) {
                    text.Append("<|im_start|>assistant\n");
                    if (template.Contains("enable_thinking is defined and enable_thinking is true")) {
                        text.Append(enableThinking ? "<think>\n" : "<think>\n\n</think>\n\n");
                    }
                }
            } else if (template != null && template.Contains("<|end|>")) {
                if (template.Contains("bos_token")) {
                    text.Append(BosToken);
                }
                foreach (ChatMessage message in list) {
                    text.Append($"<|{message.Role}|>\n{message.Content}<|end|>\n");
                }
                text.Append(addGenerationPrompt ? "<|assistant|>\n" : EosToken);
            } else if (template != null && template.Contains("<|start_header_id|>")) {
                if (template.Contains("bos_token")) {
                    text.Append(BosToken);
                }
                Match cutoff = Regex.Match(template, @"Cutting Knowledge Date: ([A-Za-z]+ \d{4})");
                if (cutoff.Success) {
                    // Llama 3.1 and later: the system message comes first, after the cutoff and the date.
                    string system = "";
                    if (list.Count > 0 && list[0].Role == "system") {
                        system = list[0].Content.Trim();
                        list.RemoveAt(0);
                    }
                    Match fallback = Regex.Match(template, @"set date_string = ""([^""]+)""");
                    string date = template.Contains("strftime_now") || !fallback.Success
                        ? DateTime.Now.ToString("dd MMM yyyy", System.Globalization.CultureInfo.InvariantCulture)
                        : fallback.Groups[1].Value;
                    text.Append($"<|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: {cutoff.Groups[1].Value}\n");
                    text.Append($"Today Date: {date}\n\n{system}<|eot_id|>");
                }
                foreach (ChatMessage message in list) {
                    text.Append($"<|start_header_id|>{message.Role}<|end_header_id|>\n\n{message.Content.Trim()}<|eot_id|>");
                }
                if (addGenerationPrompt) {
                    text.Append("<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            } else {
                throw new NotSupportedException("This chat template is not supported. Supported: ChatML, Phi-3 and Llama 3.");
            }
            return text.ToString();
        }
    }
}
