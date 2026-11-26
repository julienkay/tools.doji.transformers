using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Doji.AI.Transformers.Jinja;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// The Jinja interpreter of the chat templates against templates that transformers renders (tools:
    /// tools/tokenizers/make_jinja_references.py): the test templates of huggingface.js, the chat templates of its
    /// end-to-end tests, and templates for Python semantics. For a template that raises in transformers, the
    /// interpreter must throw a <see cref="TemplateError"/>.
    /// </summary>
    public class JinjaTemplateTest {

        private static readonly Dictionary<string, JObject> Cases = Load();

        private static Dictionary<string, JObject> Load() {
            // Dates stay strings, as in Python.
            var reader = new JsonTextReader(new StringReader(TestUtils.LoadText("jinja_templates"))) { DateParseHandling = DateParseHandling.None };
            return JObject.Load(reader)["cases"].Cast<JObject>().ToDictionary(c => (string)c["name"]);
        }

        private static IEnumerable<string> Names() => Cases.Keys;

        [TestCaseSource(nameof(Names))]
        public void Render_MatchesTransformers(string name) {
            JObject c = Cases[name];
            string Render() {
                var template = new JinjaTemplate((string)c["template"]) { Now = () => new DateTime(2025, 7, 10, 12, 0, 0) };
                return template.Render(((JObject)c["variables"]).Properties().Select(p => new KeyValuePair<string, object>(p.Name, p.Value)));
            }
            if (c["error"] != null) {
                Assert.That(Render, Throws.InstanceOf<TemplateError>(), $"transformers raises {c["error"]}");
                return;
            }
            Assert.That(Render(), Is.EqualTo((string)c["output"]));
        }
    }
}
