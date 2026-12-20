using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// Creates models from GGUF files of llama.cpp.
    /// </summary>
    internal static class GgufModels {

        /// <summary>The architectures that load as text generators.</summary>
        internal static readonly string[] Architectures = LlamaGguf.Architectures.Append(Qwen3_5Gguf.Architecture).ToArray();

        /// <summary>
        /// Whether the GGUF file at <paramref name="path"/> is a text generator that this package can load: a supported
        /// architecture, with weights and with a supported tokenizer. Reads only the start of the file.
        /// </summary>
        /// <exception cref="System.IO.IOException">The file is missing, or ends inside the header.</exception>
        /// <exception cref="System.IO.InvalidDataException">The file is not a GGUF file.</exception>
        public static bool IsSupported(string path) {
            var header = GgufHeader.Read(path);
            return Architectures.Contains(header.Architecture) && header.TensorCount > 0
                && GgufTokenizer.IsSupported(header.TokenizerModel, header.PreTokenizer);
        }

        /// <summary>
        /// Opens the GGUF file at <paramref name="path"/>, builds the model of its architecture, and creates the
        /// model class. The weights go from the file to the worker one by one.
        /// </summary>
        public static PreTrainedModel Load(string path, BackendType backend, string expectedArchitecture = null) {
            var file = GgufFile.Open(path);
            using var model = Build(file, out var config, expectedArchitecture);
            return Create(file, model, config, backend, deferWorker: false);
        }

        internal static async Task<PreTrainedModel> LoadAsync(string path, BackendType backend,
            Func<CancellationToken, Task> nextFrame, CancellationToken cancellationToken) {
            var file = await Task.Run(() => GgufFile.Open(path), cancellationToken);
            await UnityEngine.Awaitable.MainThreadAsync();
            cancellationToken.ThrowIfCancellationRequested();
            using var model = Build(file, out var config);
            var result = Create(file, model, config, backend, deferWorker: true);
            try {
                await result.CreateWorkerAsync(model, backend, nextFrame, cancellationToken);
                return result;
            } catch {
                result.Dispose();
                throw;
            }
        }

        private static ModelFile Build(GgufFile file, out PretrainedConfig config, string expectedArchitecture = null) {
            string architecture = file.Architecture;
            if (expectedArchitecture != null && architecture != expectedArchitecture) {
                throw new ArgumentException($"{file.Path} holds a model of architecture '{architecture}', not '{expectedArchitecture}'.");
            }
            if (!Architectures.Contains(architecture)) {
                throw new NotSupportedException($"GGUF files of architecture '{architecture}' are not supported. " +
                    $"Supported: {string.Join(", ", Architectures)}.");
            }
            if (architecture == Qwen3_5Gguf.Architecture) {
                config = Qwen3_5Gguf.Config(file);
                return Qwen3_5Gguf.Build(file, config);
            }
            config = LlamaGguf.Config(file);
            return LlamaGguf.Build(file, config);
        }

        private static PreTrainedModel Create(GgufFile file, ModelFile model, PretrainedConfig config, BackendType backend,
            bool deferWorker) {
            var generation = GenerationConfig(file);
            return file.Architecture == Qwen3_5Gguf.Architecture
                ? new Qwen3_5ForCausalLM(model, config, generation, backend, deferWorker)
                : LlamaGguf.Create(file, model, config, generation, backend, deferWorker);
        }

        /// <summary>
        /// The special tokens of the tokenizer metadata, as transformers takes them from a GGUF file.
        /// </summary>
        public static GenerationConfig GenerationConfig(GgufFile file) {
            var config = new GenerationConfig();
            if (file.TryGetValue("tokenizer.ggml.bos_token_id", out int bos)) {
                config.BosTokenId = bos;
            }
            if (file.TryGetValue("tokenizer.ggml.eos_token_id", out int eos)) {
                config.EosTokenId = new[] { eos };
                // OpenBMB's generation config also stops on the end of a chat turn. The GGUF stores </s> as EOS.
                if (file.Architecture == MiniCPM5MoeGguf.Architecture &&
                    file.TryGetValue("tokenizer.ggml.tokens", out string[] tokens)) {
                    int endOfTurn = Array.IndexOf(tokens, "<|im_end|>");
                    if (endOfTurn >= 0 && endOfTurn != eos) {
                        config.EosTokenId = new[] { eos, endOfTurn };
                    }
                }
            }
            if (file.TryGetValue("tokenizer.ggml.padding_token_id", out int pad)) {
                config.PadTokenId = pad;
            }
            return config;
        }
    }
}
