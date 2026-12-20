using Doji.Downloads;
using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// Loads a pretrained model with a causal language modeling head, choosing the class from the
    /// <c>architectures</c> of its <c>config.json</c>.
    /// </summary>
    public static class AutoModelForCausalLM {

        /// <summary>The model classes by the first of the <c>architectures</c> in <c>config.json</c>.</summary>
        private static readonly Dictionary<string, Func<ModelFile, PretrainedConfig, GenerationConfig, BackendType, PreTrainedModel>> Classes = new() {
            ["LlamaForCausalLM"] = LlamaForCausalLM.Create,
            ["Phi3ForCausalLM"] = Phi3ForCausalLM.Create,
            ["Qwen2ForCausalLM"] = Qwen2ForCausalLM.Create,
            ["Qwen3ForCausalLM"] = Qwen3ForCausalLM.Create,
            // As transformers' AutoModelForCausalLM, the text model of a Qwen3.5 checkpoint with a vision tower.
            ["Qwen3_5ForCausalLM"] = Qwen3_5ForCausalLM.Create,
            ["Qwen3_5ForConditionalGeneration"] = Qwen3_5ForCausalLM.Create,
        };

        /// <summary>
        /// Whether <see cref="FromPretrained"/> can load a model of the project as a text generator. A model list uses
        /// this to leave out the models of other packages, such as image encoders. It reads the start of the GGUF file,
        /// or <c>config.json</c>, and never downloads. A file that is missing or cannot be read is not supported.
        /// </summary>
        internal static bool IsSupported(string modelId, string ggufFile = null) {
            try {
                var files = ModelRepository.Open(modelId);
                return ggufFile != null
                    ? GgufModels.IsSupported(SyncTask.Run(files.GetFilePathAsync(ggufFile)))
                    : IsSupported(SyncTask.Run(files.ReadJsonAsync<PretrainedConfig>(PreTrainedModel.CONFIG_NAME)));
            } catch (Exception) {
                // Any failure here would also fail the load. One damaged file must not hide the rest of a list.
                return false;
            }
        }

        internal static bool IsSupported(PretrainedConfig config) =>
            config?.Architectures?.Count > 0 && config.Architectures[0] is { } architecture && Classes.ContainsKey(architecture);

        /// <summary>
        /// Loads a model through AI Model Hub. Works on every platform.
        /// </summary>
        /// <param name="ggufFile">A GGUF file of llama.cpp in the repository, as transformers' <c>gguf_file</c>. The
        /// model then loads from that file, as <see cref="FromGguf"/> does, and not from <c>config.json</c>.</param>
        public static Task<PreTrainedModel> FromPretrainedAsync(string modelId, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default, string ggufFile = null) {
            return FromPretrainedAsync(modelId, backend, progress, cancellationToken, ggufFile, NextUpdate);
        }

        internal static async Task<PreTrainedModel> FromPretrainedAsync(string modelId, BackendType backend,
            IProgress<DownloadProgress> progress, CancellationToken cancellationToken, string ggufFile,
            Func<CancellationToken, Task> nextUpdate) {
            var files = await ModelRepository.OpenAsync(modelId, progress, cancellationToken);
            if (ggufFile == null) {
                return await FromPretrainedAsync(files, backend, null);
            }
            var path = await files.GetFilePathAsync(ggufFile);
            cancellationToken.ThrowIfCancellationRequested();
            return nextUpdate == null
                ? GgufModels.Load(path, backend)
                : await GgufModels.LoadAsync(path, backend, nextUpdate, cancellationToken);
        }

        private static async Task NextUpdate(CancellationToken cancellationToken) {
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
        }

        /// <summary>
        /// Loads a model through AI Model Hub without waiting. Works in the Editor and for bundled
        /// or already downloaded models on Windows, macOS, Linux, and iOS.
        /// </summary>
        /// <param name="ggufFile">A GGUF file of llama.cpp in the repository, as transformers' <c>gguf_file</c>. The
        /// model then loads from that file, as <see cref="FromGguf"/> does, and not from <c>config.json</c>.</param>
        public static PreTrainedModel FromPretrained(string modelId, BackendType backend = BackendType.GPUCompute, string ggufFile = null) {
            return SyncTask.Run(FromPretrainedAsync(ModelRepository.Open(modelId), backend, ggufFile));
        }

        /// <summary>
        /// Loads a model from a GGUF file of llama.cpp, choosing the class from <c>general.architecture</c>. The
        /// tensors stay in the file until the worker needs them. Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, K-quant (Q2_K to Q6_K), IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, TQ1_0 and TQ2_0 weights stay quantized on
        /// the device, F32 tensors stay float32, and other types become float16. Supported architectures:
        /// <c>llama</c> (<see cref="LlamaForCausalLM"/>), <c>qwen2</c> (<see cref="Qwen2ForCausalLM"/>), <c>qwen3</c> (<see cref="Qwen3ForCausalLM"/>), <c>phi3</c>
        /// (<see cref="Phi3ForCausalLM"/>), <c>qwen35</c> (<see cref="Qwen3_5ForCausalLM"/>) and <c>minicpm5_moe</c> (<see cref="MiniCPM5MoeForCausalLM"/>).
        /// <see cref="AutoTokenizer.FromGguf"/> loads its tokenizer.
        /// </summary>
        public static PreTrainedModel FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            return GgufModels.Load(path, backend);
        }

        private static async Task<PreTrainedModel> FromPretrainedAsync(ModelRepository files, BackendType backend, string ggufFile) {
            if (ggufFile != null) {
                return GgufModels.Load(await files.GetFilePathAsync(ggufFile), backend);
            }
            var config = await files.ReadJsonAsync<PretrainedConfig>(PreTrainedModel.CONFIG_NAME);
            string architecture = config.Architectures?.Count > 0 ? config.Architectures[0]
                : throw new ArgumentException($"The config of '{files.ModelId}' names no architecture.");
            return Classes.TryGetValue(architecture, out var create)
                ? await PreTrainedModel.FromPretrainedAsync(files, backend, create)
                : throw new NotSupportedException($"The architecture '{architecture}' is not supported.");
        }
    }
}
