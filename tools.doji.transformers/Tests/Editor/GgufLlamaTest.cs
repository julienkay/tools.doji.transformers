using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// Loads the tiny Llama, Phi-3, Qwen2 and Qwen3 models from GGUF files of llama.cpp (architectures <c>llama</c>,
    /// <c>phi3</c>, <c>qwen2</c> and <c>qwen3</c>) and compares them with transformers. The Phi-3 model with LongRoPE
    /// covers the switch from the short to the long factors in greedy generation. The tiny Llama with linear rope
    /// scaling and the tiny Qwen2 with YaRN cover <c>rope.scaling.type</c>. convert_hf_to_gguf.py of llama.cpp makes the
    /// files from the torch folder of each tiny model (--outtype f32, bf16 or q8_0), and
    /// tools/causal_lm/make_models.py gguf-references --f32 writes the reference data: transformers with the weights
    /// rounded as the file and Unity do.
    /// </summary>
    [TestFixture(TinyModels.LlamaGguf, "tiny_llama", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.LlamaGguf, "tiny_llama", "q8_0", BackendType.GPUCompute)]
    [TestFixture(TinyModels.LlamaGguf, "tiny_llama", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.LlamaGguf, "tiny_llama", "bf16", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Phi3Gguf, "tiny_phi3", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Phi3Gguf, "tiny_phi3", "q8_0", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Phi3Gguf, "tiny_phi3", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.Phi3Gguf, "tiny_phi3", "bf16", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen3Gguf, "tiny_qwen3", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen3Gguf, "tiny_qwen3", "q8_0", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen3Gguf, "tiny_qwen3", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.Qwen3Gguf, "tiny_qwen3", "bf16", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen2Gguf, "tiny_qwen2", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen2Gguf, "tiny_qwen2", "q8_0", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen2Gguf, "tiny_qwen2", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.Qwen2Gguf, "tiny_qwen2", "bf16", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Phi3LongRopeGguf, "tiny_phi3_longrope", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Phi3LongRopeGguf, "tiny_phi3_longrope", "q8_0", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Phi3LongRopeGguf, "tiny_phi3_longrope", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.Phi3LongRopeGguf, "tiny_phi3_longrope", "bf16", BackendType.GPUCompute)]
    [TestFixture(TinyModels.LlamaLinearRopeGguf, "tiny_llama_linear", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.LlamaLinearRopeGguf, "tiny_llama_linear", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.LlamaLinearRopeGguf, "tiny_llama_linear", "bf16", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen2YarnGguf, "tiny_qwen2_yarn", "f32", BackendType.GPUCompute)]
    [TestFixture(TinyModels.Qwen2YarnGguf, "tiny_qwen2_yarn", "q8_0", BackendType.CPU)]
    [TestFixture(TinyModels.Qwen2YarnGguf, "tiny_qwen2_yarn", "bf16", BackendType.GPUCompute)]
    public class GgufLlamaTest {

        private readonly string _repository, _prefix, _outType;
        private readonly BackendType _backend;
        private PreTrainedModel _model;
        private int[] _prompt, _greedy;
        private bool _integerDotProducts;

        public GgufLlamaTest(string repository, string prefix, string outType, BackendType backend) {
            _repository = repository;
            _prefix = prefix;
            _outType = outType;
            _backend = backend;
        }

        [OneTimeSetUp]
        public void Load() {
            // From 17 rows of input, the integer kernels of BlockQuant.MatMul quantize the input to int8, as llama.cpp
            // does: the logits then differ from transformers by more than the tolerance of these tests, and a prefill
            // (many rows) differs from a cache step (one row). These tests check the float product.
            _integerDotProducts = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = false;
            _model = AutoModelForCausalLM.FromPretrained(_repository, _backend, ggufFile: $"model-{_outType}.gguf");
            _prompt = TestUtils.LoadInts(_prefix + "_prompt_ids");
            _greedy = TestUtils.LoadInts($"{_prefix}_gguf_{_outType}_greedy");
        }

        [OneTimeTearDown]
        public void TearDown() {
            _model?.Dispose();
            BlockQuant.IntegerDotProducts = _integerDotProducts;
        }

        /// <summary>
        /// A BF16 file keeps its matrices in float16 on the GPU, so its KV cache is float16, as the cache of a float16
        /// model in transformers. F32 and Q8_0 files have a float32 cache.
        /// </summary>
        [Test]
        public void CacheDataType_IsFloat16ForABf16FileOnTheGpu() {
            bool half = _outType == "bf16" && _backend == BackendType.GPUCompute;
            Assert.That(_model.CacheDataType, Is.EqualTo(half ? DataType.Short : DataType.Float));
        }

        /// <summary>The config from the metadata of the file is the config of the tiny model.</summary>
        [Test]
        public void Config_IsTheConfigOfTheTinyModel() {
            var config = _model.Config;
            Assert.That(config.HiddenSize, Is.EqualTo(32));
            Assert.That(config.NumHiddenLayers, Is.EqualTo(2));
            Assert.That(config.NumAttentionHeads, Is.EqualTo(4));
            switch (_prefix) {
                case "tiny_llama":
                    Assert.That(_model, Is.TypeOf<LlamaForCausalLM>());
                    Assert.That(config.VocabSize, Is.EqualTo(49152));
                    Assert.That(config.NumKeyValueHeads, Is.EqualTo(2));
                    Assert.That(config.HeadDim, Is.EqualTo(8));
                    break;
                case "tiny_phi3":
                    Assert.That(_model, Is.TypeOf<Phi3ForCausalLM>());
                    Assert.That(config.VocabSize, Is.EqualTo(32064));
                    Assert.That(config.NumKeyValueHeads, Is.EqualTo(4));
                    Assert.That(config.HeadDim, Is.EqualTo(8));
                    break;
                case "tiny_phi3_longrope":
                    Assert.That(_model, Is.TypeOf<Phi3ForCausalLM>());
                    Assert.That(config.MaxPositionEmbeddings, Is.EqualTo(48));
                    Assert.That(config.OriginalMaxPositionEmbeddings, Is.EqualTo(12));
                    break;
                case "tiny_llama_linear":
                    Assert.That(_model, Is.TypeOf<LlamaForCausalLM>());
                    Assert.That(config.HeadDim, Is.EqualTo(8));
                    break;
                case "tiny_qwen2_yarn":
                    Assert.That(_model, Is.TypeOf<Qwen2ForCausalLM>());
                    Assert.That(config.MaxPositionEmbeddings, Is.EqualTo(256));
                    Assert.That(config.OriginalMaxPositionEmbeddings, Is.EqualTo(64));
                    break;
                case "tiny_qwen2":
                    Assert.That(_model, Is.TypeOf<Qwen2ForCausalLM>());
                    Assert.That(config.VocabSize, Is.EqualTo(151936));
                    Assert.That(config.NumKeyValueHeads, Is.EqualTo(2));
                    Assert.That(config.HeadDim, Is.EqualTo(8));
                    break;
                default:
                    Assert.That(_model, Is.TypeOf<Qwen3ForCausalLM>());
                    Assert.That(config.VocabSize, Is.EqualTo(248320));
                    Assert.That(config.NumKeyValueHeads, Is.EqualTo(2));
                    Assert.That(config.HeadDim, Is.EqualTo(16));
                    break;
            }
        }

        [Test]
        public void Logits_MatchTransformers() {
            using var cache = _model.CreateCache();
            float[] logits = _model.Forward(_prompt, cache);
            float[] expected = TestUtils.LoadFloats($"{_prefix}_gguf_{_outType}_last_logits");
            // A float16 cache holds the keys and values rounded to float16, as a float16 model of transformers
            // does, and the attention reads them from it. The reference is float32. The large weights of the tiny
            // models spread the logits.
            float tolerance = _model.CacheDataType == DataType.Short ? 3e-2f : 1e-3f;
            TestUtils.AssertClose(expected, logits[..expected.Length], tolerance, "last logits");
        }

        [Test]
        public void Logits_WithCache_MatchWithoutCache() {
            using var cache = _model.CreateCache();
            _model.Forward(_prompt[..5], cache);
            float[] cached = _model.Forward(_prompt[5..], cache);
            using var fresh = _model.CreateCache();
            float[] full = _model.Forward(_prompt, fresh);
            // In a float16 cache, the keys and values of the same run are rounded to float16 as the cached ones are.
            TestUtils.AssertClose(full, cached, 1e-3f, "logits");
        }

        /// <summary>
        /// A prompt read in chunks gives the logits of one run on the whole prompt. With LongRoPE, the prompt is
        /// longer than the original context, so every chunk uses the long factors, as the run on the whole prompt
        /// does in transformers.
        /// </summary>
        [Test]
        public void Logits_OfChunkedPrefill_MatchOneRun() {
            int[] ids = Enumerable.Range(0, 30).Select(i => _prompt[i % _prompt.Length]).ToArray();
            using var whole = _model.CreateCache();
            float[] expected = _model.Forward(ids, whole);
            using var chunked = _model.CreateCache();
            float[] logits = _model.Forward(ids, chunked, 4);
            Assert.That(chunked.GetSeqLength(), Is.EqualTo(ids.Length));
            TestUtils.AssertClose(expected, logits, 1e-3f, "logits");
        }

        [Test]
        public void GreedyGeneration_MatchesTransformers() {
            int[] sequence = _model.Generate(_prompt, new GenerationConfig { MaxNewTokens = _greedy.Length });
            Assert.That(sequence[_prompt.Length..], Is.EqualTo(_greedy));
        }

        /// <summary>
        /// Greedy generation gives the tokens of transformers with the prompt in chunks of 4 tokens
        /// (<see cref="GenerationConfig.PrefillChunkSize"/>) and with the prompt in one run (null).
        /// </summary>
        /// <summary>
        /// With the default settings, BlockQuant.MatMul quantizes 17 or more rows of input to int8 on the GPU, as
        /// llama.cpp does. The logits then differ from transformers by more than the tolerance of the logit tests, but
        /// greedy decoding picks the same tokens.
        /// </summary>
        [Test]
        public void GreedyGeneration_WithIntegerDotProducts_MatchesTransformers() {
            BlockQuant.IntegerDotProducts = true;
            try {
                int[] sequence = _model.Generate(_prompt, new GenerationConfig { MaxNewTokens = _greedy.Length });
                Assert.That(sequence[_prompt.Length..], Is.EqualTo(_greedy));
            } finally {
                BlockQuant.IntegerDotProducts = false;
            }
        }

        [Test]
        public void GreedyGeneration_WithPrefillChunkSize_MatchesTransformers([Values(4, null)] int? chunkSize) {
            var config = new GenerationConfig { MaxNewTokens = _greedy.Length, PrefillChunkSize = chunkSize };
            int[] sequence = _model.Generate(_prompt, config);
            Assert.That(sequence[_prompt.Length..], Is.EqualTo(_greedy));
        }

        /// <summary>
        /// A static cache, with free positions after the tokens, gives the logits of a dynamic cache, in one run, in
        /// chunks and in a step after the prompt.
        /// </summary>
        [Test]
        public void Logits_WithStaticCache_MatchDynamicCache([Values(256, 4)] int chunkSize) {
            Assert.That(_model.SupportsStaticCache, Is.True);
            using var dynamic = _model.CreateCache();
            using var cache = _model.CreateStaticCache(_prompt.Length + 8);
            float tolerance = 1e-4f;
            TestUtils.AssertClose(_model.Forward(_prompt[..^1], dynamic, chunkSize), _model.Forward(_prompt[..^1], cache, chunkSize), tolerance, "prompt logits");
            Assert.That(cache.GetSeqLength(), Is.EqualTo(_prompt.Length - 1));
            TestUtils.AssertClose(_model.Forward(_prompt[^1..], dynamic), _model.Forward(_prompt[^1..], cache), tolerance, "step logits");
            Assert.That(cache.GetSeqLength(), Is.EqualTo(_prompt.Length));
        }

        /// <summary>
        /// Greedy generation with <c>cache_implementation="static"</c> gives the tokens of transformers. The LongRoPE
        /// model computes its cache again past the original context, in the same static cache.
        /// </summary>
        [Test]
        public void GreedyGeneration_WithStaticCache_MatchesTransformers() {
            var config = new GenerationConfig { MaxNewTokens = _greedy.Length, CacheImplementation = "static" };
            int[] sequence = _model.Generate(_prompt, config);
            Assert.That(sequence[_prompt.Length..], Is.EqualTo(_greedy));
        }

        [Test]
        public void Forward_PastTheEndOfAStaticCache_Throws() {
            using var cache = _model.CreateStaticCache(_prompt.Length - 1);
            Assert.That(() => _model.Forward(_prompt, cache), Throws.InvalidOperationException);
        }

        /// <summary>
        /// Prompt lookup decoding gives the tokens of greedy decoding. The prompt is repeated, so the draft has tokens
        /// to look up, and the LongRoPE model crosses its original context during the generation.
        /// </summary>
        [Test]
        public void GreedyGeneration_WithPromptLookup_MatchesGreedyDecoding([Values(1, 2)] int ngram, [Values(1f, 1.1f)] float penalty) {
            int[] prompt = _prompt.Concat(_prompt).ToArray();
            var greedy = new GenerationConfig { MaxNewTokens = 24, CacheImplementation = "static", RepetitionPenalty = penalty };
            var lookup = new GenerationConfig { MaxNewTokens = 24, PromptLookupNumTokens = 5, MaxMatchingNgramSize = ngram, RepetitionPenalty = penalty };
            Assert.That(_model.Generate(prompt, lookup), Is.EqualTo(_model.Generate(prompt, greedy)));
        }

        /// <summary>
        /// Prompt lookup decoding with the transformers reference of the tiny model.
        /// </summary>
        [Test]
        public void GreedyGeneration_WithPromptLookup_MatchesTransformers() {
            var config = new GenerationConfig { MaxNewTokens = _greedy.Length, PromptLookupNumTokens = 3 };
            int[] sequence = _model.Generate(_prompt, config);
            Assert.That(sequence[_prompt.Length..], Is.EqualTo(_greedy));
        }

        [Test]
        public void GenerationWithPromptLookup_WithSampling_Throws() {
            var config = new GenerationConfig { MaxNewTokens = 4, PromptLookupNumTokens = 3, DoSample = true };
            Assert.That(() => _model.Generate(_prompt, config), Throws.TypeOf<System.NotSupportedException>());
        }
    }
}
