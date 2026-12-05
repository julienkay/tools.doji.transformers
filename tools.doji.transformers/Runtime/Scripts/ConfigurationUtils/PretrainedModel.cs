using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Transformers {

    /// <summary>
    /// The base class of the models: a decoder-only language model in one ONNX file, run with Unity Inference Engine.
    /// </summary>
    /// <remarks>
    /// The ONNX model runs both the prompt and each new token, with the inputs and outputs of optimum exports:
    /// <c>input_ids</c>, <c>attention_mask</c>, <c>position_ids</c> and <c>past_key_values.{i}.key/value</c> in,
    /// <c>logits</c> and <c>present.{i}.key/value</c> out. tools/causal_lm/make_models.py exports models in this form.
    /// A linear attention layer i (Qwen3.5) has <c>past_conv.{i}</c> and <c>past_recurrent.{i}</c> in, and
    /// <c>present_conv.{i}</c> and <c>present_recurrent.{i}</c> out, instead of a KV cache.
    /// </remarks>
    public abstract partial class PreTrainedModel : IDisposable {

        public const string MODEL_NAME = "model.onnx";

        /// <summary>
        /// The model converted to Inference Engine's format. Repositories with this file load it without conversion.
        /// </summary>
        public const string SENTIS_MODEL_NAME = "model.sentis";
        public const string CONFIG_NAME = "config.json";
        public const string GENERATION_CONFIG_NAME = "generation_config.json";

        /// <summary>
        /// The Hugging Face repository id the model was loaded from.
        /// </summary>
        public string ModelId { get; internal set; }

        public PretrainedConfig Config { get; }

        /// <summary>
        /// The default settings of <see cref="Generate"/>, from <c>generation_config.json</c>.
        /// </summary>
        public GenerationConfig GenerationConfig { get; set; }

        private Worker _worker;
        private bool _disposed;

        /// <summary>
        /// On <see cref="BackendType.GPUCompute"/>, the command buffer the worker records into. <see cref="Run(Tensor{int}, Cache, int, bool)"/>
        /// executes it after each run, and <see cref="RunInParts"/> after each part. Null on the CPU backend.
        /// </summary>
        private CommandBuffer _commandBuffer;

        // The layers of the worker per GPU submission of a run (see Run).
        internal static int LayersPerSubmission = 64;
        private readonly int _inputIds, _attentionMask, _positionIds, _logits;
        /// <summary>The index of the <see cref="SequenceLengthInput"/> input, or -1 if the model has none.</summary>
        private readonly int _sequenceLength;
        /// <summary>The index of the <see cref="CachePositionInput"/> input, or -1 if the model has none.</summary>
        private readonly int _cachePosition;
        /// <summary>The index of the <see cref="LogitsIndicesInput"/> input, or -1 if the model has none.</summary>
        private readonly int _logitsIndices;

        /// <summary>
        /// The name of an optional input of shape (n): the positions of a run, from 0, whose logits the model
        /// outputs, as transformers' <c>logits_to_keep</c> given as indices. A run sets the last position, and a
        /// run that verifies draft tokens (prompt lookup decoding) sets all positions.
        /// </summary>
        internal const string LogitsIndicesInput = "logits_indices";

        /// <summary>
        /// Whether the model can output the logits of all positions of a run (<see cref="LogitsIndicesInput"/>), as
        /// prompt lookup decoding (<see cref="GenerationConfig.PromptLookupNumTokens"/>) needs. The models of
        /// <c>FromGguf</c> without linear attention layers do.
        /// </summary>
        internal bool SupportsLogitsIndices => _logitsIndices >= 0;

        /// <summary>
        /// The name of an optional input, as transformers' <c>cache_position</c>:the positions of the input tokens in
        /// the cache, shape (tokens). A model with it writes the keys and values at these positions, so it can run
        /// with a <see cref="StaticCache"/>.
        /// </summary>
        internal const string CachePositionInput = "cache_position";

        /// <summary>
        /// Whether the model runs with a <see cref="StaticCache"/>. The models of <c>FromGguf</c> do. An ONNX export or a
        /// <c>.sentis</c> file does too when its graph has the causal mask that <see cref="ExportedAttention"/>
        /// recognizes, as the export in the EditMode tests does. Otherwise it appends the keys and values to the
        /// cache in its graph and needs a <see cref="DynamicCache"/>.
        /// </summary>
        public bool SupportsStaticCache => _cachePosition >= 0;

        /// <summary>
        /// The name of an optional input of shape (1): the length of the sequence that a run is part of, past tokens
        /// included. A chunk of a prompt gets the length of the whole prompt. A model with LongRoPE reads it to pick
        /// its factors, where transformers reads the largest position id + 1 of a run that has the whole prompt.
        /// </summary>
        internal const string SequenceLengthInput = "sequence_length";
        private readonly int[] _pastInputs, _presentOutputs;

        /// <summary>
        /// Creates the model from a model in memory. On <see cref="BackendType.GPUCompute"/> its weights move to the
        /// GPU, so <paramref name="model"/> cannot create another worker afterwards.
        /// </summary>
        protected PreTrainedModel(Model model, PretrainedConfig config, GenerationConfig generationConfig, BackendType backend)
            : this(model?.inputs, model?.outputs, config, generationConfig) {
            // A uint8 embedding table otherwise dequantizes as a whole on every step.
            QuantizedGather.Fuse(model);
            // A small CPU value read back from the GPU otherwise waits for the GPU work before it.
            Readbacks.Avoid(model);
            SetWorker(WorkerUtils.CreateWorkerWithWeightsOnGpu(model, backend), backend);
        }

        /// <summary>
        /// Creates the model from an open .sentis file. The weights go from the file to the worker, so they are
        /// never in managed memory. The file can be disposed afterwards.
        /// </summary>
        protected PreTrainedModel(ModelFile file, PretrainedConfig config, GenerationConfig generationConfig, BackendType backend)
            : this(file, config, generationConfig, backend, deferWorker: false) { }

        private protected PreTrainedModel(ModelFile file, PretrainedConfig config, GenerationConfig generationConfig,
            BackendType backend, bool deferWorker)
            : this(ExportedAttention.Use(file, config)?.Inputs, file?.Outputs, config, generationConfig) {
            // Like transformers and vLLM, a float16 model keeps its KV cache in float16, which halves its memory.
            // The states of linear attention layers stay float32, as transformers keeps them.
            if (backend == BackendType.GPUCompute && file.HasHalfPrecisionWeights) {
                var text = config.GetTextConfig();
                var past = new List<string>();
                var present = new List<string>();
                for (int i = 0; i < text.NumHiddenLayers; i++) {
                    if (text.IsLinearAttention(i)) {
                        continue;
                    }
                    past.Add($"past_key_values.{i}.key");
                    past.Add($"past_key_values.{i}.value");
                    present.Add($"present.{i}.key");
                    present.Add($"present.{i}.value");
                }
                if (file.UseHalfPrecision(past, present) != 2 * past.Count) {
                    throw new InvalidOperationException("The KV cache inputs and outputs of the model are not all float32.");
                }
                CacheDataType = DataType.Short;
            }
            if (!deferWorker) {
                SetWorker(file.CreateWorker(backend), backend);
            }
        }

        internal async Task CreateWorkerAsync(ModelFile file, BackendType backend, Func<CancellationToken, Task> nextFrame,
            CancellationToken cancellationToken) {
            SetWorker(await file.CreateWorkerAsync(backend, nextFrame, cancellationToken), backend);
        }

        private void SetWorker(Worker worker, BackendType backend) {
            try {
                _commandBuffer = CreateCommandBuffer(backend);
                _worker = worker;
            } catch {
                worker.Dispose();
                throw;
            }
        }

        private static CommandBuffer CreateCommandBuffer(BackendType backend) {
            return backend == BackendType.GPUCompute ? new CommandBuffer { name = "Doji.Transformers" } : null;
        }

        /// <summary>
        /// The data type of the KV cache: <see cref="DataType.Short"/> (float16) for a model with float16 weights on
        /// <see cref="BackendType.GPUCompute"/>, otherwise <see cref="DataType.Float"/>.
        /// </summary>
        public DataType CacheDataType { get; } = DataType.Float;

        internal long GpuWeightBufferBytes => _worker.GetGpuWeightBufferBytes();

        private PreTrainedModel(IReadOnlyList<Model.Input> modelInputs, IReadOnlyList<Model.Output> modelOutputs,
            PretrainedConfig config, GenerationConfig generationConfig) {
            if (modelInputs == null) {
                throw new ArgumentNullException("model");
            }
            Config = config;
            GenerationConfig = generationConfig ?? new GenerationConfig();
            var text = config.GetTextConfig();

            // Inputs and outputs by index, not by name: setting inputs by name fails on quantized models.
            var inputs = modelInputs.Select(i => i.name).ToList();
            var outputs = modelOutputs.Select(o => o.name).ToList();
            int Input(string name) => IndexOf(inputs, name, "input");
            int Output(string name) => IndexOf(outputs, name, "output");
            _inputIds = Input("input_ids");
            _attentionMask = Input("attention_mask");
            _positionIds = Input("position_ids");
            _logits = Output("logits");
            _sequenceLength = inputs.IndexOf(SequenceLengthInput);
            _cachePosition = inputs.IndexOf(CachePositionInput);
            _logitsIndices = inputs.IndexOf(LogitsIndicesInput);
            int layers = text.NumHiddenLayers;
            _pastInputs = new int[2 * layers];
            _presentOutputs = new int[2 * layers];
            for (int i = 0; i < layers; i++) {
                bool linear = text.IsLinearAttention(i);
                _pastInputs[2 * i] = Input(linear ? $"past_conv.{i}" : $"past_key_values.{i}.key");
                _pastInputs[2 * i + 1] = Input(linear ? $"past_recurrent.{i}" : $"past_key_values.{i}.value");
                _presentOutputs[2 * i] = Output(linear ? $"present_conv.{i}" : $"present.{i}.key");
                _presentOutputs[2 * i + 1] = Output(linear ? $"present_recurrent.{i}" : $"present.{i}.value");
            }
        }

        private static int IndexOf(List<string> names, string name, string kind) {
            int index = names.IndexOf(name);
            return index >= 0 ? index : throw new ArgumentException(
                $"The model has no {kind} '{name}'. Export it with tools/causal_lm/make_models.py.");
        }

        /// <summary>
        /// Reads the configs and the model of a repository and creates the model class.
        /// </summary>
        internal static async Task<T> FromPretrainedAsync<T>(ModelRepository files, BackendType backend,
            Func<ModelFile, PretrainedConfig, GenerationConfig, BackendType, T> create) where T : PreTrainedModel {
            var config = await files.ReadJsonAsync<PretrainedConfig>(CONFIG_NAME);
            // Like transformers' GenerationConfig.from_model_config: config.json has the special token ids too, in the
            // text config of a model with a vision tower.
            var generationConfig = files.Has(GENERATION_CONFIG_NAME)
                ? GenerationConfig.Deserialize(await files.ReadTextAsync(GENERATION_CONFIG_NAME))
                : GenerationConfig.FromModelConfig(await files.ReadTextAsync(CONFIG_NAME));
            using var file = await files.OpenModelAsync(files.Has(SENTIS_MODEL_NAME) ? SENTIS_MODEL_NAME : MODEL_NAME);
            T result = create(file, config, generationConfig, backend);
            result.ModelId = files.ModelId;
            return result;
        }

        /// <summary>
        /// Creates an empty cache for this model: a KV cache, and the states of the linear attention layers of a
        /// model that has them.
        /// </summary>
        public DynamicCache CreateCache() {
            return new DynamicCache(Config, dataType: CacheDataType);
        }

        /// <summary>
        /// Creates an empty <see cref="StaticCache"/> of <paramref name="maxCacheLen"/> positions for this model.
        /// </summary>
        /// <exception cref="NotSupportedException">The model does not support a static cache
        /// (<see cref="SupportsStaticCache"/>).</exception>
        public StaticCache CreateStaticCache(int maxCacheLen) {
            if (!SupportsStaticCache) {
                throw new NotSupportedException($"This model has no {CachePositionInput} input, so it runs with a DynamicCache only. The models of FromGguf support a StaticCache.");
            }
            return new StaticCache(Config, maxCacheLen, dataType: CacheDataType);
        }

        /// <summary>
        /// Runs <paramref name="inputIds"/> after the tokens in <paramref name="cache"/>, and adds them to the cache.
        /// </summary>
        /// <param name="prefillChunkSize">The most tokens that one run of the model reads. Null, the default, runs
        /// all tokens at once, as a forward pass of transformers. A number runs more tokens in chunks of that size, as
        /// <see cref="GenerationConfig.PrefillChunkSize"/> does in <see cref="Generate(IReadOnlyList{int}, GenerationConfig, BaseStreamer, Random)"/>.</param>
        /// <returns>The logits of the last token, which score the next token.</returns>
        public Task<float[]> ForwardAsync(IReadOnlyList<int> inputIds, Cache cache, int? prefillChunkSize = null) {
            return ForwardAsync(inputIds, cache, prefillChunkSize, false);
        }

        /// <inheritdoc cref="ForwardAsync(IReadOnlyList{int}, Cache, int?)"/>
        public float[] Forward(IReadOnlyList<int> inputIds, Cache cache, int? prefillChunkSize = null) {
            return SyncTask.Run(ForwardAsync(inputIds, cache, prefillChunkSize, true));
        }

        internal async Task<float[]> ForwardAsync(IReadOnlyList<int> ids, Cache cache, int? prefillChunkSize, bool sync,
            CancellationToken cancellationToken = default) {
            var logits = await PrefillAsync(ids, cache, prefillChunkSize, sync, cancellationToken);
            int vocab = logits.shape[-1];
            using Tensor<float> cpu = sync ? logits.ReadbackAndClone() : await logits.ReadbackAndCloneAsync();
            return cpu.AsReadOnlySpan()[^vocab..].ToArray();
        }

        /// <summary>
        /// Runs <paramref name="ids"/> after the tokens in <paramref name="cache"/> in one run, and returns the logits
        /// of each of them, as a run of transformers with <c>logits_to_keep=0</c>. Needs
        /// <see cref="SupportsLogitsIndices"/>.
        /// </summary>
        /// <returns>The logits, one row of the vocabulary size per token.</returns>
        internal async Task<float[][]> ForwardAllAsync(int[] ids, Cache cache, bool sync) {
            Run(ids, cache, allLogits: true);
            var logits = (Tensor<float>)_worker.PeekOutput(_logits);
            int vocab = logits.shape[-1];
            using Tensor<float> cpu = sync ? logits.ReadbackAndClone() : await logits.ReadbackAndCloneAsync();
            return SplitRows(cpu, ids.Length, vocab);
        }

        private Worker _argMax;

        /// <summary>
        /// Runs <paramref name="ids"/> as <see cref="ForwardAllAsync"/> does, and returns the token with the highest
        /// logit at each position, as greedy decoding without logits processors picks it. The argmax runs on the
        /// device of the model, so only the token ids are read back.
        /// </summary>
        internal async Task<int[]> ForwardArgMaxAsync(int[] ids, Cache cache, bool sync) {
            Run(ids, cache, allLogits: true);
            var logits = (Tensor<float>)_worker.PeekOutput(_logits);
            if (_argMax == null) {
                var graph = new FunctionalGraph();
                var input = graph.AddInput<float>(new DynamicTensorShape(1, -1, logits.shape[-1]));
                _argMax = new Worker(graph.Compile(Functional.ArgMax(input, -1)), _worker.backendType);
            }
            _argMax.Schedule(logits);
            var tokens = (Tensor<int>)_argMax.PeekOutput();
            using Tensor<int> cpu = sync ? tokens.ReadbackAndClone() : await tokens.ReadbackAndCloneAsync();
            return cpu.DownloadToArray();
        }

        private static float[][] SplitRows(Tensor<float> logits, int count, int vocab) {
            var all = logits.AsReadOnlySpan();
            var rows = new float[count][];
            for (int i = 0; i < count; i++) {
                rows[i] = all.Slice(i * vocab, vocab).ToArray();
            }
            return rows;
        }

        /// <summary>
        /// Schedules the runs of the model on <paramref name="ids"/>, in chunks of
        /// <paramref name="prefillChunkSize"/> tokens, or in one run if it is null. Before it schedules the next chunk, it waits until the GPU has run the chunk before: the buffers that a
        /// run frees stay in GPU memory until the GPU has run the work that uses them, and the attention of each
        /// chunk needs larger ones. From the second chunk on, the cache outputs of a <see cref="DynamicCache"/> have
        /// buffers of the whole length (<see cref="ReserveCache"/>). A <see cref="StaticCache"/> has them already.
        /// </summary>
        /// <param name="sequenceLength">The length of the sequence that the prompt is part of, if it is longer than the
        /// cache and <paramref name="ids"/> (see <see cref="SequenceLengthInput"/>).</param>
        /// <returns>The logits of the last chunk, on the device of the worker.</returns>
        private async Task<Tensor<float>> PrefillAsync(IReadOnlyList<int> ids, Cache cache, int? prefillChunkSize, bool sync,
            CancellationToken cancellationToken, int sequenceLength = 0) {
            if (prefillChunkSize <= 0) {
                throw new ArgumentOutOfRangeException(nameof(prefillChunkSize), prefillChunkSize, "The chunk size must be positive.");
            }
            int total = cache.GetSeqLength() + ids.Count;
            int length = Math.Max(total, sequenceLength);
            int chunk = prefillChunkSize ?? Math.Max(ids.Count, 1);
            bool reserved = false;
            try {
                for (int start = 0; start + chunk < ids.Count; start += chunk) {
                    cancellationToken.ThrowIfCancellationRequested();
                    Run(ids.Skip(start).Take(chunk).ToArray(), cache, length);
                    reserved = reserved || cache is DynamicCache dynamic && ReserveCache(dynamic, total);
                    await WaitForGpuAsync(_worker.PeekOutput(_logits), sync);
                }
                cancellationToken.ThrowIfCancellationRequested();
                int last = (ids.Count - 1) / chunk * chunk;
                Run(last == 0 && ids is int[] all ? all : ids.Skip(last).ToArray(), cache, length);
            } finally {
                if (reserved) {
                    for (int i = 0; i < _presentOutputs.Length; i++) {
                        _worker.ClearOutputReservation(_presentOutputs[i]);
                    }
                }
            }
            return (Tensor<float>)_worker.PeekOutput(_logits);
        }

        /// <summary>
        /// Waits until the GPU has computed <paramref name="tensor"/>, with a readback of its first value. Does
        /// nothing for a tensor on the CPU.
        /// </summary>
        private async Task WaitForGpuAsync(Tensor tensor, bool sync) {
            if (tensor?.dataOnBackend is not ComputeTensorData gpu) {
                return;
            }
            var request = AsyncGPUReadback.Request(gpu.buffer, sizeof(int), 0);
            if (sync) {
                request.WaitForCompletion();
                return;
            }
            while (!request.done) {
                if (GenerationFrame == null) {
                    await Awaitable.NextFrameAsync();
                } else {
                    await GenerationFrame(default);
                }
            }
        }

        /// <summary>
        /// Reserves the GPU memory of the keys and values of <paramref name="length"/> tokens for the attention
        /// layers' outputs, so that chunked prefill does not hold the cache twice during a run
        /// (<see cref="WorkerUtils.TryReserveOutput"/>). The keys and values of the sequence are axis 2.
        /// </summary>
        /// <returns>True if the worker reserved them.</returns>
        private bool ReserveCache(DynamicCache cache, int length) {
            bool reserved = false;
            for (int i = 0; i < cache.NumLayers; i++) {
                var (key, value) = cache[i];
                if (cache.IsLinearAttention(i) || key == null || value == null) {
                    continue;
                }
                var keyShape = key.shape;
                keyShape[2] = length;
                var valueShape = value.shape;
                valueShape[2] = length;
                reserved |= _worker.TryReserveOutput(_presentOutputs[2 * i], keyShape, key.dataType);
                reserved |= _worker.TryReserveOutput(_presentOutputs[2 * i + 1], valueShape, value.dataType);
            }
            return reserved;
        }

        /// <summary>
        /// Schedules one run of the model on <paramref name="ids"/> after the tokens in <paramref name="cache"/>.
        /// The worker takes the keys and values of the cache and frees each after the layer that reads it, and the
        /// cache takes the new ones from the worker, so the cache is not in memory twice.
        /// </summary>
        /// <param name="sequenceLength">The length of the sequence that this run is part of, if it is longer than
        /// the cache and <paramref name="ids"/>: the length of the whole prompt for a chunk of it.</param>
        /// <param name="allLogits">Whether the model outputs the logits of all tokens of the run, not only of the last
        /// one. Needs <see cref="SupportsLogitsIndices"/>.</param>
        private void Run(int[] ids, Cache cache, int sequenceLength = 0, bool allLogits = false) {
            using var inputIds = new Tensor<int>(new TensorShape(1, ids.Length), ids);
            Run(inputIds, cache, sequenceLength, allLogits);
        }

        /// <inheritdoc cref="Run(int[], Cache, int, bool)"/>
        /// <param name="inputIds">The token ids, shape (1, tokens). They can be on the GPU, for example the token
        /// that <see cref="GpuSampler"/> picked.</param>
        private void Run(Tensor<int> inputIds, Cache cache, int sequenceLength = 0, bool allLogits = false) {
            var inputs = SetInputs(inputIds, cache, sequenceLength, allLogits);
            try {
                if (_commandBuffer != null) {
                    // In parts of LayersPerSubmission layers, each its own GPU submission: Windows resets the GPU when
                    // one submission runs longer than 2 s, as the prefill of a model of 27B or more parameters can.
                    int layers = 0;
                    var schedule = _commandBuffer.ScheduleInParts(_worker, () => ++layers % LayersPerSubmission == 0);
                    while (schedule.MoveNext()) { }
                } else {
                    _worker.Schedule();
                }
            } catch {
                cache.Clear();
                throw;
            } finally {
                DisposeAll(inputs);
            }
            TakePresent(cache, inputIds.shape[1]);
        }

        /// <summary>
        /// Schedules one run of the model as <see cref="Run(Tensor{int}, Cache, int, bool)"/> does, in parts: each
        /// <c>MoveNext</c> schedules layers until <paramref name="endPart"/> returns true. The run is done, and the
        /// cache has the new keys and values, when <c>MoveNext</c> returns false.
        /// </summary>
        private System.Collections.IEnumerator RunInParts(Tensor<int> inputIds, Cache cache, Func<bool> endPart) {
            var inputs = SetInputs(inputIds, cache, 0);
            System.Collections.IEnumerator schedule = null;
            try {
                schedule = _commandBuffer.ScheduleInParts(_worker, endPart);
                while (true) {
                    bool more;
                    try {
                        more = schedule.MoveNext();
                    } catch {
                        cache.Clear();
                        throw;
                    }
                    if (!more) {
                        break;
                    }
                    yield return null;
                }
            } finally {
                (schedule as IDisposable)?.Dispose();
                DisposeAll(inputs);
            }
            TakePresent(cache, inputIds.shape[1]);
        }

        /// <summary>
        /// Sets the inputs of one run, and gives the keys and values of the cache to the worker.
        /// </summary>
        /// <remarks>
        /// As in transformers, the attention mask covers all keys: the cache and the new tokens, or all positions of
        /// a <see cref="StaticCache"/>, with 0 for the free ones.
        /// </remarks>
        /// <returns>The input tensors that this method made, to dispose after the run is scheduled.</returns>
        private List<Tensor> SetInputs(Tensor<int> inputIds, Cache cache, int sequenceLength, bool allLogits = false) {
            int count = inputIds.shape[1];
            int past = cache.GetSeqLength();
            int total = past + count;
            if (cache.FixedLength != null && _cachePosition < 0) {
                throw new NotSupportedException($"This model has no {CachePositionInput} input, so it runs with a DynamicCache only.");
            }
            if (allLogits && _logitsIndices < 0) {
                throw new NotSupportedException($"This model has no {LogitsIndicesInput} input, so it outputs the logits of the last token only.");
            }
            cache.Prepare(count, _worker.backendType);
            var made = new List<Tensor>();
            Tensor<int> Input(int index, int[] values) {
                var tensor = new Tensor<int>(new TensorShape(values.Length), values);
                made.Add(tensor);
                _worker.SetInput(index, tensor);
                return tensor;
            }
            if (_sequenceLength >= 0) {
                Input(_sequenceLength, new[] { Math.Max(total, sequenceLength) });
            }
            if (_cachePosition >= 0) {
                Input(_cachePosition, Enumerable.Range(past, count).ToArray());
            }
            if (_logitsIndices >= 0) {
                Input(_logitsIndices, allLogits ? Enumerable.Range(0, count).ToArray() : new[] { count - 1 });
            }
            int keys = cache.FixedLength ?? total;
            var mask = new int[keys];
            Array.Fill(mask, 1, 0, total);
            var attentionMask = new Tensor<int>(new TensorShape(1, keys), mask);
            var positionIds = new Tensor<int>(new TensorShape(1, count), Enumerable.Range(past, count).ToArray());
            made.Add(attentionMask);
            made.Add(positionIds);
            _worker.SetInput(_inputIds, inputIds);
            _worker.SetInput(_attentionMask, attentionMask);
            _worker.SetInput(_positionIds, positionIds);
            for (int i = 0; i < cache.NumLayers; i++) {
                var (key, value) = cache[i];
                bool given = _worker.TryGiveInput(_pastInputs[2 * i], key);
                given &= _worker.TryGiveInput(_pastInputs[2 * i + 1], value);
                if (given) {
                    cache.Forget(i);
                }
            }
            return made;
        }

        private static void DisposeAll(List<Tensor> tensors) {
            foreach (var tensor in tensors) {
                tensor.Dispose();
            }
        }

        /// <summary>
        /// Takes the new keys and values of a run on <paramref name="newTokens"/> tokens from the worker into the
        /// cache.
        /// </summary>
        private void TakePresent(Cache cache, int newTokens) {
            for (int i = 0; i < cache.NumLayers; i++) {
                cache.Take(i, _worker.TakeOutput(_presentOutputs[2 * i]), _worker.TakeOutput(_presentOutputs[2 * i + 1]));
            }
            cache.Advance(newTokens);
        }

        public virtual void Dispose() {
            if (_disposed) {
                return;
            }
            _disposed = true;
            try {
                _sampler?.Dispose();
                _argMax?.Dispose();
            } finally {
                _sampler = null;
                _argMax = null;
                try {
                    _worker?.Dispose();
                } finally {
                    _worker = null;
                    _commandBuffer?.Release();
                    _commandBuffer = null;
                }
            }
        }
    }
}
