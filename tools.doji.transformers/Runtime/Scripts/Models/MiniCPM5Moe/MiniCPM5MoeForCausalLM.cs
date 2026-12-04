using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>A MiniCPM5 mixture-of-experts model with a causal language modeling head.</summary>
    public sealed class MiniCPM5MoeForCausalLM : PreTrainedModel {

        internal MiniCPM5MoeForCausalLM(ModelFile file, PretrainedConfig config, GenerationConfig generationConfig, BackendType backend, bool deferWorker)
            : base(file, config, generationConfig, backend, deferWorker) { }

        /// <summary>Loads MiniCPM5 MoE from a local GGUF file.</summary>
        public static MiniCPM5MoeForCausalLM FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            return (MiniCPM5MoeForCausalLM)GgufModels.Load(path, backend, MiniCPM5MoeGguf.Architecture);
        }
    }
}
