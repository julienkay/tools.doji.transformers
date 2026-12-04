using Doji.Downloads;
using System;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// A Qwen3.5 language model with a language modeling head, for text generation. Its layers mix full attention
    /// with the linear attention of Gated DeltaNet, which needs tools.doji.sentis-utils (<c>GatedDeltaRule</c>).
    /// It also loads the text model of a Qwen3.5 checkpoint with a vision tower (Qwen3_5ForConditionalGeneration).
    /// </summary>
    public class Qwen3_5ForCausalLM : PreTrainedModel {

        /// <inheritdoc cref="PreTrainedModel(Model, PretrainedConfig, GenerationConfig, BackendType)"/>
        public Qwen3_5ForCausalLM(Model model, PretrainedConfig config, GenerationConfig generationConfig = null, BackendType backend = BackendType.GPUCompute)
            : base(model, config, generationConfig, backend) { }

        /// <inheritdoc cref="PreTrainedModel(ModelFile, PretrainedConfig, GenerationConfig, BackendType)"/>
        public Qwen3_5ForCausalLM(ModelFile file, PretrainedConfig config, GenerationConfig generationConfig = null, BackendType backend = BackendType.GPUCompute)
            : this(file, config, generationConfig, backend, deferWorker: false) { }

        internal Qwen3_5ForCausalLM(ModelFile file, PretrainedConfig config, GenerationConfig generationConfig,
            BackendType backend, bool deferWorker) : base(file, config, generationConfig, backend, deferWorker) { }

        /// <summary>
        /// Loads a pretrained model through AI Model Hub. Works on every platform.
        /// </summary>
        /// <param name="ggufFile">A GGUF file of llama.cpp in the repository, as transformers' <c>gguf_file</c>. The
        /// model then loads from that file, as <see cref="FromGguf"/> does, and not from <c>config.json</c>.</param>
        public static async Task<Qwen3_5ForCausalLM> FromPretrainedAsync(string modelId, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default, string ggufFile = null) {
            return await FromPretrainedAsync(await ModelRepository.OpenAsync(modelId, progress, cancellationToken), backend, ggufFile);
        }

        /// <summary>
        /// Loads a pretrained model through AI Model Hub without waiting. Works in the Editor and for bundled
        /// or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="ggufFile">A GGUF file of llama.cpp in the repository, as transformers' <c>gguf_file</c>. The
        /// model then loads from that file, as <see cref="FromGguf"/> does, and not from <c>config.json</c>.</param>
        public static Qwen3_5ForCausalLM FromPretrained(string modelId, BackendType backend = BackendType.GPUCompute, string ggufFile = null) {
            return SyncTask.Run(FromPretrainedAsync(ModelRepository.Open(modelId), backend, ggufFile));
        }

        private static async Task<Qwen3_5ForCausalLM> FromPretrainedAsync(ModelRepository files, BackendType backend, string ggufFile) {
            return ggufFile != null
                ? (Qwen3_5ForCausalLM)GgufModels.Load(await files.GetFilePathAsync(ggufFile), backend, Qwen3_5Gguf.Architecture)
                : await FromPretrainedAsync(files, backend, Create);
        }

        /// <summary>
        /// Loads a model from a GGUF file of llama.cpp (architecture <c>qwen35</c>). The tensors stay in the file
        /// until the worker needs them. Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, K-quant (Q2_K to Q6_K), IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, TQ1_0 and TQ2_0 weights stay quantized on the device, F32 tensors
        /// stay float32, and other types become float16.
        /// </summary>
        public static Qwen3_5ForCausalLM FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            return (Qwen3_5ForCausalLM)GgufModels.Load(path, backend, Qwen3_5Gguf.Architecture);
        }

        internal static Qwen3_5ForCausalLM Create(ModelFile file, PretrainedConfig config, GenerationConfig generationConfig, BackendType backend) {
            return new Qwen3_5ForCausalLM(file, config, generationConfig, backend);
        }
    }
}
