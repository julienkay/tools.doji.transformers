using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// Loads the tiny Llama with hidden size 256 from GGUF files whose matrices hold random blocks of one weight type
    /// each, and compares it with transformers, which loads the same files and dequantizes them with gguf-py.
    /// tools/causal_lm/make_models.py gguf-random makes the files from the F32 file of the model, and
    /// make_models.py gguf-file-references writes the reference data.
    /// </summary>
    [TestFixture("iq4_nl", BackendType.GPUCompute)]
    [TestFixture("iq4_nl", BackendType.CPU)]
    [TestFixture("iq4_xs", BackendType.GPUCompute)]
    [TestFixture("iq4_xs", BackendType.CPU)]
    [TestFixture("iq2_xxs", BackendType.GPUCompute)]
    [TestFixture("iq2_xxs", BackendType.CPU)]
    [TestFixture("iq2_xs", BackendType.GPUCompute)]
    [TestFixture("iq2_xs", BackendType.CPU)]
    [TestFixture("iq2_s", BackendType.GPUCompute)]
    [TestFixture("iq2_s", BackendType.CPU)]
    [TestFixture("iq3_xxs", BackendType.GPUCompute)]
    [TestFixture("iq3_xxs", BackendType.CPU)]
    [TestFixture("iq3_s", BackendType.GPUCompute)]
    [TestFixture("iq3_s", BackendType.CPU)]
    [TestFixture("iq1_s", BackendType.GPUCompute)]
    [TestFixture("iq1_s", BackendType.CPU)]
    [TestFixture("iq1_m", BackendType.GPUCompute)]
    [TestFixture("iq1_m", BackendType.CPU)]
    [TestFixture("mxfp4", BackendType.GPUCompute)]
    [TestFixture("mxfp4", BackendType.CPU)]
    [TestFixture("tq1_0", BackendType.GPUCompute)]
    [TestFixture("tq1_0", BackendType.CPU)]
    [TestFixture("tq2_0", BackendType.GPUCompute)]
    [TestFixture("tq2_0", BackendType.CPU)]
    public class GgufWeightTypesTest {

        private const string Prefix = "tiny_llama_wide";
        private readonly string _type;
        private readonly BackendType _backend;
        private PreTrainedModel _model;
        private int[] _prompt, _greedy;

        public GgufWeightTypesTest(string type, BackendType backend) {
            _type = type;
            _backend = backend;
        }

        private bool _integerDotProducts;

        // transformers computes with the dequantized weights in float. The integer kernels of sentis-utils quantize the
        // input to int8, as llama.cpp does, and their logits differ by more than the tolerance.
        [OneTimeSetUp]
        public void Load() {
            _integerDotProducts = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = false;
            _model = AutoModelForCausalLM.FromPretrained(TinyModels.LlamaWideGguf, _backend, ggufFile: $"model-{_type}.gguf");
            _prompt = TestUtils.LoadInts(Prefix + "_prompt_ids");
            _greedy = TestUtils.LoadInts($"{Prefix}_gguf_{_type}_greedy");
        }

        [OneTimeTearDown]
        public void TearDown() {
            _model?.Dispose();
            BlockQuant.IntegerDotProducts = _integerDotProducts;
        }

        [Test]
        public void Config_IsTheConfigOfTheTinyModel() {
            Assert.That(_model, Is.TypeOf<LlamaForCausalLM>());
            Assert.That(_model.Config.HiddenSize, Is.EqualTo(256));
            Assert.That(_model.Config.HeadDim, Is.EqualTo(64));
            Assert.That(_model.Config.VocabSize, Is.EqualTo(49152));
        }

        [Test]
        public void Logits_MatchTransformers() {
            using var cache = _model.CreateCache();
            float[] logits = _model.Forward(_prompt, cache);
            float[] expected = TestUtils.LoadFloats($"{Prefix}_gguf_{_type}_last_logits");
            TestUtils.AssertClose(expected, logits[..expected.Length], 1e-3f, "last logits");
        }

        [Test]
        public void GreedyGeneration_MatchesTransformers() {
            int[] sequence = _model.Generate(_prompt, new GenerationConfig { MaxNewTokens = _greedy.Length });
            Assert.That(sequence[_prompt.Length..], Is.EqualTo(_greedy));
        }
    }
}
