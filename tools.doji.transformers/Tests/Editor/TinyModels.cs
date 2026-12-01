namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// Tiny models with random weights, for regression tests against the transformers library.
    /// The companion project's model-hub manifest pins their revisions.
    /// tools/causal_lm/make_models.py makes them and writes the reference data in Resources.
    /// </summary>
    public static class TinyModels {

        /// <summary>
        /// A 2-layer random-weight LlamaForCausalLM with grouped-query attention and the tokenizer of
        /// HuggingFaceTB/SmolLM2-135M-Instruct, exported to plain ONNX.
        /// </summary>
        public const string Llama = "doji-tech/tiny-random-LlamaForCausalLM-onnx";

        /// <summary>
        /// A 2-layer random-weight Phi3ForCausalLM with the tokenizer of microsoft/Phi-3-mini-4k-instruct,
        /// exported to plain ONNX.
        /// </summary>
        public const string Phi3 = "doji-tech/tiny-random-Phi3ForCausalLM-onnx";

        /// <summary>
        /// A 4-layer random-weight Qwen3_5ForCausalLM (three linear attention layers, then one full attention
        /// layer) with the tokenizer of Qwen/Qwen3.5-0.8B, exported to ONNX with the GatedDeltaRule node of ai.doji.
        /// </summary>
        public const string Qwen3_5 = "doji-tech/tiny-random-Qwen3_5ForCausalLM-onnx";

        /// <summary>
        /// The tiny Qwen3.5 model (<see cref="Qwen3_5"/>) as GGUF files of llama.cpp: model-f32.gguf, model-bf16.gguf
        /// and model-q8_0.gguf.
        /// </summary>
        public const string Qwen3_5Gguf = "doji-tech/tiny-random-Qwen3_5ForCausalLM-GGUF";

        /// <summary>
        /// The tiny Llama model (<see cref="Llama"/>) as GGUF files of llama.cpp, from convert_hf_to_gguf.py: model-f32.gguf,
        /// model-bf16.gguf and model-q8_0.gguf.
        /// </summary>
        public const string LlamaGguf = "doji-tech/tiny-random-LlamaForCausalLM-GGUF";

        /// <summary>
        /// The tiny Phi-3 model (<see cref="Phi3"/>) as GGUF files of llama.cpp.
        /// </summary>
        public const string Phi3Gguf = "doji-tech/tiny-random-Phi3ForCausalLM-GGUF";

        /// <summary>
        /// A 2-layer random-weight Qwen3ForCausalLM with the tokenizer of Qwen/Qwen3.5-0.8B, as GGUF files of
        /// llama.cpp (tools/causal_lm/make_models.py tiny --arch qwen3). It has no ONNX export.
        /// </summary>
        public const string Qwen3Gguf = "doji-tech/tiny-random-Qwen3ForCausalLM-GGUF";

        /// <summary>
        /// A 2-layer random-weight Qwen2ForCausalLM with the tokenizer of Qwen/Qwen2.5-0.5B-Instruct, as GGUF files of
        /// llama.cpp (tools/causal_lm/make_models.py tiny --arch qwen2). It has no ONNX export.
        /// </summary>
        public const string Qwen2Gguf = "doji-tech/tiny-random-Qwen2ForCausalLM-GGUF";

        /// <summary>
        /// A 2-layer random-weight Phi3ForCausalLM with LongRoPE (original context 12, context 48) and the tokenizer of
        /// microsoft/Phi-3-mini-4k-instruct, as GGUF files of llama.cpp (make_models.py tiny --arch phi3_longrope).
        /// </summary>
        public const string Phi3LongRopeGguf = "doji-tech/tiny-random-Phi3ForCausalLM-LongRoPE-GGUF";

        /// <summary>
        /// A 2-layer random-weight LlamaForCausalLM with linear rope scaling (factor 4) and the tokenizer of
        /// HuggingFaceTB/SmolLM2-135M-Instruct, as GGUF files of llama.cpp (make_models.py tiny --arch llama_linear).
        /// </summary>
        public const string LlamaLinearRopeGguf = "doji-tech/tiny-random-LlamaForCausalLM-LinearRoPE-GGUF";

        /// <summary>
        /// A 2-layer random-weight Qwen2ForCausalLM with YaRN (factor 4, original context 64, context 256) and the
        /// tokenizer of Qwen/Qwen2.5-0.5B-Instruct, as GGUF files of llama.cpp (make_models.py tiny --arch qwen2_yarn).
        /// </summary>
        public const string Qwen2YarnGguf = "doji-tech/tiny-random-Qwen2ForCausalLM-YaRN-GGUF";

        /// <summary>
        /// A 2-layer random-weight LlamaForCausalLM with hidden size 256 and the tokenizer of
        /// HuggingFaceTB/SmolLM2-135M-Instruct (make_models.py tiny --arch llama_wide), as GGUF files whose matrices
        /// hold random blocks of one weight type each (make_models.py gguf-random): model-iq4_nl.gguf, model-iq4_xs.gguf, model-iq2_xxs.gguf and so on.
        /// </summary>
        public const string LlamaWideGguf = "doji-tech/tiny-random-LlamaForCausalLM-Wide-GGUF";

        /// <summary>
        /// The vocabulary-only GGUF file of the tokenizer of Llama 3 (pre-tokenizer llama-bpe) from llama.cpp, with its
        /// test texts and encodings.
        /// </summary>
        public const string LlamaBpeVocab = "julienkay/ggml-vocab-llama-bpe";
    }
}
