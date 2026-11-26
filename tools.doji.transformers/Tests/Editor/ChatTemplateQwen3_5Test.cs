using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// <see cref="PreTrainedTokenizerBase.ApplyChatTemplate(IEnumerable{object}, IEnumerable{object}, IEnumerable{object}, string, bool, bool, IDictionary{string, object})"/>
    /// with the template of Qwen3.5 against the chats that transformers renders (tools:
    /// tools/tokenizers/make_chat_template_references.py): trimmed content, thinking blocks kept only after the last
    /// user query, reasoning_content, tools and tool calls, content blocks, and the errors the template raises.
    /// </summary>
    public class ChatTemplateQwen3_5Test {

        private static readonly JObject Reference = JObject.Parse(TestUtils.LoadText("qwen3_5_chat_template"));

        private static PreTrainedTokenizerBase Tokenizer() {
            var config = new JObject { ["chat_template"] = Reference["template"] };
            return new TokenizersBackend(@"{""model"": {""type"": ""BPE"", ""vocab"": {""a"": 0}, ""merges"": []}}",
                TokenizerConfig.Deserialize(config.ToString()));
        }

        private static IEnumerable<TestCaseData> Chats() {
            var chats = (JArray)Reference["chats"];
            for (int i = 0; i < chats.Count; i++) {
                yield return new TestCaseData(i).SetName($"ApplyChatTemplate_Qwen3_5({i})");
            }
        }

        private static IEnumerable<TestCaseData> Errors() {
            var errors = (JArray)Reference["errors"];
            for (int i = 0; i < errors.Count; i++) {
                yield return new TestCaseData(i).SetName($"ApplyChatTemplate_Qwen3_5_Raises({i})");
            }
        }

        [TestCaseSource(nameof(Chats))]
        public void ApplyChatTemplate_MatchesTransformers(int index) {
            JToken chat = Reference["chats"][index];
            JToken tools = chat["tools"];
            string text = Tokenizer().ApplyChatTemplate((JArray)chat["messages"],
                tools: tools.Type == JTokenType.Null ? null : (JArray)tools,
                addGenerationPrompt: (bool)chat["add_generation_prompt"],
                kwargs: new Dictionary<string, object> { ["enable_thinking"] = (bool)chat["enable_thinking"] });
            Assert.That(text, Is.EqualTo((string)chat["text"]));
        }

        [TestCaseSource(nameof(Errors))]
        public void ApplyChatTemplate_RaisesAsTransformers(int index) {
            JToken error = Reference["errors"][index];
            Assert.That(() => Tokenizer().ApplyChatTemplate((JArray)error["messages"]),
                Throws.InstanceOf<TemplateError>().With.Message.EqualTo((string)error["error"]));
        }

        [Test]
        public void ApplyChatTemplate_ContinuesTheFinalMessage() {
            var messages = new[] { ChatMessage.User("Hi"), ChatMessage.Assistant("Hello, I") };
            string text = Tokenizer().ApplyChatTemplate(messages, continueFinalMessage: true);
            // As transformers renders it.
            Assert.That(text, Is.EqualTo("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello, I"));
        }

        [Test]
        public void ApplyChatTemplate_RejectsAnEmptyConversation() {
            Assert.That(() => Tokenizer().ApplyChatTemplate(new ChatMessage[0]), Throws.ArgumentException);
        }
    }
}
