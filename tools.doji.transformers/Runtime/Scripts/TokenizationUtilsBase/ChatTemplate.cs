using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using Doji.AI.Transformers.Jinja;
using Newtonsoft.Json.Linq;

namespace Doji.AI.Transformers {

    /// <summary>
    /// One message of a chat, for <see cref="PreTrainedTokenizerBase.ApplyChatTemplate(IEnumerable{ChatMessage}, IEnumerable{object}, IEnumerable{object}, string, bool, bool, IDictionary{string, object})"/>.
    /// For other fields of a message, such as <c>reasoning_content</c> or <c>tool_calls</c>, pass dictionaries instead.
    /// </summary>
    public readonly struct ChatMessage {

        /// <summary>"system", "user", "assistant" or "tool".</summary>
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

        // The names of a message's reasoning, as transformers' _REASONING_FIELDS. The first is the one templates read.
        private static readonly string[] ReasoningFields = { "reasoning_content", "thinking", "reasoning" };
        private const string ContinueFinalMessageTag = "CONTINUE_FINAL_MESSAGE_TAG ";

        private string _compiledSource;
        private JinjaTemplate _compiledTemplate;

        /// <summary>The clock of the templates' <c>strftime_now</c>.</summary>
        internal Func<DateTime> ChatTemplateNow { get; set; } = () => DateTime.Now;

        /// <summary>
        /// Formats a chat with the model's chat template, a Jinja template, as transformers'
        /// <c>apply_chat_template(..., tokenize=False)</c> does.
        /// </summary>
        /// <param name="conversation">The messages.</param>
        /// <param name="tools">The tools the model may call, as JSON schemas (dictionaries or <see cref="JObject"/>s).
        /// The template gets them as <c>tools</c>.</param>
        /// <param name="documents">Documents for retrieval-augmented generation, as dictionaries with "title" and
        /// "text". The template gets them as <c>documents</c>.</param>
        /// <param name="chatTemplate">A Jinja template, or the name of one of the model's named templates. By default,
        /// the model's template: for a model with named templates, "tool_use" when there are tools, else "default".</param>
        /// <param name="addGenerationPrompt">Whether to end with the start of an assistant message, for generation.
        /// False by default, as in transformers.</param>
        /// <param name="continueFinalMessage">Whether to leave the final message open, so the model continues it
        /// instead of starting a new message.</param>
        /// <param name="kwargs">More variables for the template, for example <c>enable_thinking</c> of Qwen3. They
        /// take the place of the special tokens of the same name.</param>
        /// <exception cref="TemplateError">The template is not valid, or it raised an error, for example for a role
        /// it does not accept.</exception>
        public string ApplyChatTemplate(IEnumerable<ChatMessage> conversation, IEnumerable<object> tools = null,
            IEnumerable<object> documents = null, string chatTemplate = null, bool addGenerationPrompt = false,
            bool continueFinalMessage = false, IDictionary<string, object> kwargs = null) {
            if (conversation == null) {
                throw new ArgumentNullException(nameof(conversation));
            }
            return ApplyChatTemplate(conversation.Select(m => (object)m), tools, documents, chatTemplate, addGenerationPrompt, continueFinalMessage, kwargs);
        }

        /// <inheritdoc cref="ApplyChatTemplate(IEnumerable{ChatMessage}, IEnumerable{object}, IEnumerable{object}, string, bool, bool, IDictionary{string, object})"/>
        /// <param name="conversation">The messages: dictionaries (for example <c>Dictionary&lt;string, object&gt;</c>),
        /// <see cref="JObject"/>s or <see cref="ChatMessage"/>s. Dictionaries can hold any field the template reads,
        /// such as <c>reasoning_content</c>, <c>tool_calls</c> or a list of content blocks.</param>
        public string ApplyChatTemplate(IEnumerable<object> conversation, IEnumerable<object> tools = null,
            IEnumerable<object> documents = null, string chatTemplate = null, bool addGenerationPrompt = false,
            bool continueFinalMessage = false, IDictionary<string, object> kwargs = null) {
            if (conversation == null) {
                throw new ArgumentNullException(nameof(conversation));
            }
            string template = GetChatTemplate(chatTemplate, tools != null);
            var chat = (List<object>)JinjaTemplate.ToPython(conversation);
            if (chat.Count == 0) {
                throw new ArgumentException("Cannot apply chat template to an empty conversation. Provide at least one message.", nameof(conversation));
            }
            if (continueFinalMessage && addGenerationPrompt) {
                throw new ArgumentException("continueFinalMessage and addGenerationPrompt are not compatible. Use continueFinalMessage when you want the model to continue the final message, and addGenerationPrompt when you want to add a header that will prompt it to start a new assistant message instead.");
            }
            for (int i = 0; i < chat.Count; i++) {
                if (!(chat[i] is PyDict message)) {
                    throw new ArgumentException($"Chat messages should be dicts, but got {Py.Repr(chat[i])}.", nameof(conversation));
                }
                chat[i] = AliasReasoningFields(message);
            }
            if (documents != null) {
                foreach (object document in (List<object>)JinjaTemplate.ToPython(documents)) {
                    if (!(document is PyDict)) {
                        throw new ArgumentException("Documents should be a list of dicts with 'title' and 'text' keys!", nameof(documents));
                    }
                }
            }

            string finalMessage = null;
            if (continueFinalMessage) {
                finalMessage = TagFinalMessage((PyDict)chat[chat.Count - 1], template);
            }

            var variables = new Dictionary<string, object>();
            foreach (var pair in TemplateSpecialTokens()) {
                variables[pair.Key] = pair.Value;
            }
            if (kwargs != null) {
                foreach (var pair in kwargs) {
                    variables[pair.Key] = pair.Value;
                }
            }
            variables["messages"] = chat;
            variables["tools"] = tools;
            variables["documents"] = documents;
            variables["add_generation_prompt"] = addGenerationPrompt;

            if (_compiledSource != template) {
                _compiledTemplate = new JinjaTemplate(template);
                _compiledSource = template;
            }
            _compiledTemplate.Now = ChatTemplateNow;
            string rendered = _compiledTemplate.Render(variables);

            if (continueFinalMessage) {
                string tag = ContinueFinalMessageTag.Trim();
                if (!rendered.Contains(finalMessage.Trim()) || !rendered.Contains(tag)) {
                    throw new ArgumentException("continueFinalMessage is set but the final message does not appear in the chat after applying the chat template! This can happen if the chat template deletes portions of the final message. Please verify the chat template and final message in your chat to ensure they are compatible.");
                }
                int tagLocation = rendered.LastIndexOf(tag, StringComparison.Ordinal);
                bool spacingKept = string.CompareOrdinal(rendered, tagLocation, ContinueFinalMessageTag, 0, ContinueFinalMessageTag.Length) == 0;
                rendered = spacingKept ? rendered.Substring(0, tagLocation) : JinjaLexer.RStrip(rendered.Substring(0, tagLocation));
            }
            return rendered;
        }

        /// <summary>
        /// The chat template to use, as transformers' <c>get_chat_template</c>: a template given by
        /// <paramref name="chatTemplate"/>, else the model's template. For a model with named templates,
        /// <paramref name="chatTemplate"/> may name one, and the default is "tool_use" with tools, else "default".
        /// </summary>
        public string GetChatTemplate(string chatTemplate = null, bool hasTools = false) {
            Dictionary<string, string> named = NamedChatTemplates();
            if (named != null) {
                if (chatTemplate != null && named.TryGetValue(chatTemplate, out string byName)) {
                    return byName;
                }
                if (chatTemplate == null) {
                    if (hasTools && named.TryGetValue("tool_use", out string toolUse)) {
                        return toolUse;
                    }
                    if (named.TryGetValue("default", out string @default)) {
                        return @default;
                    }
                    throw new InvalidOperationException("This model has multiple chat templates with no default specified! Please either pass a chat template or the name of the template you wish to use to the `chatTemplate` argument. Available template names are " + string.Join(", ", named.Keys.OrderBy(k => k, StringComparer.Ordinal)) + ".");
                }
                return chatTemplate;
            }
            if (chatTemplate != null) {
                return chatTemplate;
            }
            if (Config.ChatTemplate != null && Config.ChatTemplate.Type == JTokenType.String) {
                return (string)Config.ChatTemplate;
            }
            throw new InvalidOperationException("Cannot use chat template functions because the tokenizer has no chat template and no template was passed!");
        }

        /// <summary>The named templates of tokenizer_config.json, a list of objects with "name" and "template" or an
        /// object, or null for a single template.</summary>
        private Dictionary<string, string> NamedChatTemplates() {
            JToken token = Config.ChatTemplate;
            if (token is JArray array) {
                return array.OfType<JObject>().ToDictionary(t => (string)t["name"], t => (string)t["template"]);
            }
            if (token is JObject obj) {
                return obj.Properties().ToDictionary(p => p.Name, p => (string)p.Value);
            }
            return null;
        }

        /// <summary>The named special tokens that are set, with the model-specific ones such as
        /// <c>image_token</c>, as transformers' <c>special_tokens_map</c>.</summary>
        private IEnumerable<KeyValuePair<string, object>> TemplateSpecialTokens() {
            foreach (var pair in SpecialTokensMap) {
                if (pair.Value?.Content != null) {
                    yield return new KeyValuePair<string, object>(pair.Key, pair.Value.Content);
                }
            }
        }

        /// <summary>Fills <c>reasoning_content</c> from older names of it, and <c>thinking</c> for templates that read
        /// that, as transformers' <c>_alias_reasoning_fields</c>.</summary>
        private static PyDict AliasReasoningFields(PyDict message) {
            object reasoning = null;
            foreach (string field in ReasoningFields) {
                if (message.TryGetValue(field, out object value) && value != null) {
                    reasoning = value;
                    break;
                }
            }
            if (reasoning == null) {
                return message;
            }
            var aliased = new PyDict();
            aliased.Set("thinking", reasoning);
            foreach (var pair in message) {
                aliased.Set(pair.Key, pair.Value);
            }
            aliased.Set("reasoning_content", reasoning);
            return aliased;
        }

        /// <summary>Appends the tag of continue_final_message to the content of the final message, and returns the
        /// content before the tag.</summary>
        private static string TagFinalMessage(PyDict message, string template) {
            const string field = "content";
            if (!message.TryGetValue(field, out object content) || content == null) {
                throw new ArgumentException($"continueFinalMessage is set but the final message has no \"{field}\" to continue!");
            }
            if (!template.Contains(field)) {
                throw new ArgumentException($"continueFinalMessage is set to \"{field}\" but this is not an accepted field in the chat_template");
            }
            if (content is List<object> blocks) {
                for (int i = blocks.Count - 1; i >= 0; i--) {
                    if (blocks[i] is PyDict block && block.TryGetValue("text", out object text)) {
                        block.Set("text", Py.Str(text) + ContinueFinalMessageTag);
                        return Py.Str(text);
                    }
                }
                throw new ArgumentException("continueFinalMessage is set but we could not find any text to continue in the final message!");
            }
            string final = Py.Str(content);
            message.Set(field, final + ContinueFinalMessageTag);
            return final;
        }
    }
}
