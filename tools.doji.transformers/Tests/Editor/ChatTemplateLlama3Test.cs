using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// <see cref="PreTrainedTokenizerBase.ApplyChatTemplate(IEnumerable{ChatMessage}, IEnumerable{object}, IEnumerable{object}, string, bool, bool, IDictionary{string, object})"/>
    /// with the Llama 3 template against the chats that transformers
    /// renders with the template of Llama 3.2 (tools: Resources/llama3_chat_template.json). "strftime": the template
    /// as it is, which puts today's date into the system message. "default": the template without
    /// <c>strftime_now</c>, as the templates of Llama 3.1 and 3.3, which use their default date.
    /// </summary>
    public class ChatTemplateLlama3Test {

        private static readonly JObject Reference = JObject.Parse(TestUtils.LoadText("llama3_chat_template"));

        private static IEnumerable<TestCaseData> Chats() {
            var chats = (JArray)Reference["chats"];
            for (int i = 0; i < chats.Count; i++) {
                yield return new TestCaseData(i).SetName($"ApplyChatTemplate_Llama3({chats[i]["variant"]}, {i})");
            }
        }

        [TestCaseSource(nameof(Chats))]
        public void ApplyChatTemplate_MatchesTransformers(int index) {
            JToken chat = Reference["chats"][index];
            string template = (string)Reference["template"];
            bool strftime = (string)chat["variant"] == "strftime";
            if (!strftime) {
                template = template.Replace("strftime_now", "strftime_never");
            }
            var config = new JObject {
                ["bos_token"] = Reference["bos_token"],
                ["chat_template"] = template,
            };
            var tokenizer = new TokenizersBackend(
                @"{""model"": {""type"": ""BPE"", ""vocab"": {""a"": 0}, ""merges"": []}}",
                TokenizerConfig.Deserialize(config.ToString()));
            var messages = chat["messages"].Select(m => new ChatMessage((string)m["role"], (string)m["content"]));
            string text = tokenizer.ApplyChatTemplate(messages, addGenerationPrompt: (bool)chat["add_generation_prompt"]);
            string expected = ((string)chat["text"]).Replace("{DATE}", DateTime.Now.ToString("dd MMM yyyy", CultureInfo.InvariantCulture));
            Assert.That(text, Is.EqualTo(expected));
        }
    }
}
