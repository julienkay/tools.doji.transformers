using System;
using System.Collections.Generic;
using System.IO;
using Doji.Gguf;
using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// The rule that decides which models the Text Generation window lists.
    /// </summary>
    public class SupportedModelsTest {

        private string _path;

        [SetUp]
        public void SetUp() => _path = Path.GetTempFileName();

        [TearDown]
        public void TearDown() => File.Delete(_path);

        private void WriteGguf(string architecture, string tokenizer = "gpt2", string pre = "qwen2", ulong tensors = 1, bool architectureLast = false) {
            using var writer = new BinaryWriter(File.Create(_path));
            void String(string value) {
                byte[] bytes = System.Text.Encoding.UTF8.GetBytes(value);
                writer.Write((ulong)bytes.Length);
                writer.Write(bytes);
            }
            void Key(string name, GgufValueType type) {
                String(name);
                writer.Write((uint)type);
            }
            var keys = new List<Action>();
            void StringKey(string name, string value) {
                if (value != null) {
                    keys.Add(() => { Key(name, GgufValueType.String); String(value); });
                }
            }
            if (!architectureLast) {
                StringKey("general.architecture", architecture);
            }
            StringKey("general.name", "test");
            keys.Add(() => { Key("test.count", GgufValueType.UInt32); writer.Write(7u); });
            keys.Add(() => { Key("test.flag", GgufValueType.Bool); writer.Write(true); });
            keys.Add(() => { Key("test.size", GgufValueType.UInt64); writer.Write(7ul); });
            keys.Add(() => {
                Key("test.floats", GgufValueType.Array);
                writer.Write((uint)GgufValueType.Float32);
                writer.Write(2ul);
                writer.Write(1f);
                writer.Write(2f);
            });
            keys.Add(() => {
                Key("test.strings", GgufValueType.Array);
                writer.Write((uint)GgufValueType.String);
                writer.Write(2ul);
                String("a");
                String("bc");
            });
            StringKey("tokenizer.ggml.model", tokenizer);
            StringKey("tokenizer.ggml.pre", pre);
            if (architectureLast) {
                StringKey("general.architecture", architecture);
            }
            writer.Write(0x46554747u); // GGUF
            writer.Write(3u);
            writer.Write(tensors);
            writer.Write((ulong)keys.Count);
            keys.ForEach(write => write());
        }

        [TestCase("llama")]
        [TestCase("qwen2")]
        [TestCase("qwen3")]
        [TestCase("phi3")]
        [TestCase("qwen35")]
        [TestCase("minicpm5_moe")]
        public void Gguf_OfALoadableArchitecture_IsSupported(string architecture) {
            WriteGguf(architecture);
            Assert.That(GgufModels.IsSupported(_path), Is.True);
        }

        [TestCase("blip3d")]
        [TestCase("dinov3")]
        [TestCase("trellis2_shape_dec")]
        [TestCase("flux")]
        [TestCase("clip", Description = "A vision projector (mmproj).")]
        [TestCase("qwen3vl", Description = "Only LlamaGguf.HiddenStates reads it.")]
        [TestCase(null)]
        public void Gguf_OfAnotherArchitecture_IsNotSupported(string architecture) {
            WriteGguf(architecture);
            Assert.That(GgufModels.IsSupported(_path), Is.False);
        }

        [Test]
        public void Gguf_WithTheArchitectureAfterOtherKeys_IsSupported() {
            WriteGguf("llama", architectureLast: true);
            Assert.That(GgufModels.IsSupported(_path), Is.True);
        }

        [Test]
        public void Gguf_WithoutTensors_IsNotSupported() {
            WriteGguf("llama", tensors: 0);
            Assert.That(GgufModels.IsSupported(_path), Is.False);
        }

        [TestCase(null, null, false)]
        [TestCase("gpt2", "unknown", false)]
        [TestCase("gpt2", null, false)]
        [TestCase("bert", null, false)]
        [TestCase("llama", null, true)]
        public void Gguf_NeedsASupportedTokenizer(string tokenizer, string pre, bool supported) {
            WriteGguf("qwen3", tokenizer, pre);
            Assert.That(GgufModels.IsSupported(_path), Is.EqualTo(supported));
        }

        [Test]
        public void Gguf_ThatCannotBeRead_Throws() {
            Assert.That(() => GgufModels.IsSupported(_path), Throws.InstanceOf<IOException>(), "empty");
            File.WriteAllText(_path, "version https://git-lfs.github.com/spec/v1");
            Assert.That(() => GgufModels.IsSupported(_path), Throws.InstanceOf<InvalidDataException>(), "not a GGUF file");
            WriteGguf("llama");
            using (var stream = File.OpenWrite(_path)) {
                stream.SetLength(60);
            }
            Assert.That(() => GgufModels.IsSupported(_path), Throws.InstanceOf<IOException>(), "truncated");
            File.Delete(_path);
            Assert.That(() => GgufModels.IsSupported(_path), Throws.InstanceOf<IOException>(), "missing");
        }

        [TestCase("LlamaForCausalLM", true)]
        [TestCase("Qwen3_5ForConditionalGeneration", true)]
        [TestCase("BertModel", false)]
        [TestCase("CLIPTextModel", false)]
        [TestCase(null, false)]
        public void Config_NeedsALoadableClass(string architecture, bool supported) {
            var config = new PretrainedConfig { Architectures = new List<string> { architecture } };
            Assert.That(AutoModelForCausalLM.IsSupported(config), Is.EqualTo(supported));
        }

        [Test]
        public void Config_WithoutArchitectures_IsNotSupported() {
            Assert.That(AutoModelForCausalLM.IsSupported(new PretrainedConfig()), Is.False);
            Assert.That(AutoModelForCausalLM.IsSupported((PretrainedConfig)null), Is.False);
        }

        [Test]
        public void Repository_WithUnreadableFiles_IsNotSupported() {
            string folder = _path + "-model";
            Directory.CreateDirectory(folder);
            try {
                Assert.That(AutoModelForCausalLM.IsSupported(folder), Is.False, "no config.json");
                Assert.That(AutoModelForCausalLM.IsSupported(folder, "missing.gguf"), Is.False, "missing GGUF file");
                File.WriteAllText(Path.Combine(folder, "config.json"), "{");
                Assert.That(AutoModelForCausalLM.IsSupported(folder), Is.False, "damaged config.json");
                File.WriteAllText(Path.Combine(folder, "damaged.gguf"), "GGUF");
                Assert.That(AutoModelForCausalLM.IsSupported(folder, "damaged.gguf"), Is.False, "damaged GGUF file");

                File.WriteAllText(Path.Combine(folder, "config.json"), "{\"architectures\": [\"LlamaForCausalLM\"]}");
                Assert.That(AutoModelForCausalLM.IsSupported(folder), Is.True);
                WriteGguf("llama");
                File.Copy(_path, Path.Combine(folder, "model.gguf"));
                Assert.That(AutoModelForCausalLM.IsSupported(folder, "model.gguf"), Is.True);
            } finally {
                Directory.Delete(folder, true);
            }
        }

        [TestCase(TinyModels.Llama, null, true)]
        [TestCase(TinyModels.Qwen3_5, null, true)]
        [TestCase(TinyModels.LlamaGguf, "model-f32.gguf", true)]
        [TestCase(TinyModels.Phi3Gguf, "model-q8_0.gguf", true)]
        [TestCase(TinyModels.Qwen3_5Gguf, "model-q8_0.gguf", true)]
        [TestCase(TinyModels.LlamaBpeVocab, "ggml-vocab-llama-bpe.gguf", false)]
        public void HubModel_IsSupported(string repository, string ggufFile, bool supported) {
            Assert.That(AutoModelForCausalLM.IsSupported(repository, ggufFile), Is.EqualTo(supported));
        }
    }
}
