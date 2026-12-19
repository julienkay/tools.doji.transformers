using System;
using System.Collections.Generic;
using System.Linq;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Transformers {

    /// <summary>
    /// Decoder-only models with the layers of Llama from a GGUF file of llama.cpp: the architectures <c>llama</c>
    /// (<see cref="LlamaForCausalLM"/>, for example SmolLM2), <c>qwen2</c> (<see cref="Qwen2ForCausalLM"/>),
    /// <c>qwen3</c> (<see cref="Qwen3ForCausalLM"/>) and <c>phi3</c> (<see cref="Phi3ForCausalLM"/>). Builds their config, and their graph with the inputs and outputs of
    /// the ONNX export (<see cref="PreTrainedModel"/>).
    /// </summary>
    /// <remarks>
    /// convert_hf_to_gguf.py of llama.cpp changes the tensors of transformers, and the graph undoes that:
    /// <list type="bullet">
    /// <item>For <c>llama</c>, the rows of the query and key weights of each head are permuted: row 2j holds row j
    /// and row 2j + 1 holds row j + head_dim / 2. llama.cpp then rotates the pairs of neighbor values. The graph does
    /// the same: the rotary embedding of neighbor pairs on the permuted heads gives the dot products of the rotary
    /// embedding of transformers on the original heads, because the query and the key are permuted alike. The keys
    /// in the cache are in the permuted order, which the cache does not see.</item>
    /// <item>For <c>phi3</c>, <c>attn_qkv</c> holds the rows of the query, key and value weights, and <c>ffn_up</c>
    /// the rows of the gate and up weights, as in transformers. A long-context Phi-3 model has the LongRoPE factors
    /// <c>rope_factors_short</c> and <c>rope_factors_long</c>.</item>
    /// </list>
    /// <see cref="HiddenStates"/> builds the layers into a graph of another package, for example the text encoder of
    /// a diffusion model. It also reads <c>qwen3vl</c> files, the language model of Qwen3-VL. For text without images,
    /// all three axes of its multimodal rotary embedding have the position of the token, which is the rotary
    /// embedding of Qwen3. For images, pass <see cref="VisionInputs"/>. <see cref="Config"/> reads these files too, but
    /// they do not generate text here.
    /// </remarks>
    public static class LlamaGguf {

        internal const string Llama = "llama", Qwen2 = "qwen2", Qwen3 = "qwen3", Phi3 = "phi3", Qwen3VL = "qwen3vl", MiniCPM5Moe = MiniCPM5MoeGguf.Architecture;

        internal static readonly string[] Architectures = { Llama, Qwen2, Qwen3, Phi3, MiniCPM5Moe };

        /// <summary>
        /// The config of the model class of transformers for the architecture of <paramref name="file"/>.
        /// </summary>
        public static PretrainedConfig Config(GgufFile file) {
            string arch = file.Architecture;
            int M(string key) => file.GetValue<int>($"{arch}.{key}");
            int hidden = M("embedding_length"), heads = M("attention.head_count");
            int window = file.GetValue($"{arch}.attention.sliding_window", 0);
            return new PretrainedConfig {
                Architectures = new List<string> { ClassName(arch) },
                ModelType = arch,
                VocabSize = checked((int)file.GetTensor("token_embd.weight").Shape[0]),
                HiddenSize = hidden,
                NumHiddenLayers = M("block_count"),
                NumAttentionHeads = heads,
                NumKeyValueHeads = file.GetValue($"{arch}.attention.head_count_kv", heads),
                HeadDim = file.GetValue($"{arch}.attention.key_length", hidden / heads),
                MaxPositionEmbeddings = M("context_length"),
                SlidingWindow = window > 0 ? window : null,
                OriginalMaxPositionEmbeddings = file.TryGetValue($"{arch}.rope.scaling.original_context_length", out int original) ? original : null,
            };
        }

        private static string ClassName(string arch) => arch switch {
            Llama => "LlamaForCausalLM",
            Qwen2 => "Qwen2ForCausalLM",
            Qwen3 => "Qwen3ForCausalLM",
            Phi3 => "Phi3ForCausalLM",
            MiniCPM5Moe => nameof(MiniCPM5MoeForCausalLM),
            Qwen3VL => "Qwen3VLForConditionalGeneration",
            _ => throw new NotSupportedException($"GGUF files of architecture '{arch}' are not supported here."),
        };

        /// <summary>Creates the model class of transformers for the architecture of <paramref name="file"/>.</summary>
        internal static PreTrainedModel Create(GgufFile file, ModelFile model, PretrainedConfig config, GenerationConfig generationConfig, BackendType backend, bool deferWorker) {
            return file.Architecture switch {
                Llama => new LlamaForCausalLM(model, config, generationConfig, backend, deferWorker),
                Qwen2 => new Qwen2ForCausalLM(model, config, generationConfig, backend, deferWorker),
                Qwen3 => new Qwen3ForCausalLM(model, config, generationConfig, backend, deferWorker),
                Phi3 => new Phi3ForCausalLM(model, config, generationConfig, backend, deferWorker),
                MiniCPM5Moe => new MiniCPM5MoeForCausalLM(model, config, generationConfig, backend, deferWorker),
                _ => throw new NotSupportedException(file.Architecture),
            };
        }

        /// <summary>
        /// Builds the graph, and returns a <see cref="ModelFile"/> that reads the weights from
        /// <paramref name="file"/> when it creates a worker.
        /// </summary>
        internal static ModelFile Build(GgufFile file, PretrainedConfig config) {
            int kvHeads = config.NumKeyValueHeads.Value, headDim = config.HeadDim.Value, layers = config.NumHiddenLayers;
            bool longRope = file.ContainsTensor("rope_factors_long.weight");

            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);

            var inputIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "input_ids");
            var attentionMask = graph.AddInput<int>(new DynamicTensorShape(1, -1), "attention_mask");
            var positionIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "position_ids");
            var past = new List<FunctionalTensor>();
            for (int i = 0; i < layers; i++) {
                past.Add(graph.AddInput<float>(new DynamicTensorShape(1, kvHeads, -1, headDim), $"past_key_values.{i}.key"));
                past.Add(graph.AddInput<float>(new DynamicTensorShape(1, kvHeads, -1, headDim), $"past_key_values.{i}.value"));
            }

            // Before the weights: GgufWeights adds each weight as an input of the graph, after the inputs of the model.
            var cachePosition = graph.AddInput<int>(new DynamicTensorShape(-1), PreTrainedModel.CachePositionInput);
            var sequenceLength = longRope ? graph.AddInput<int>(new DynamicTensorShape(1), PreTrainedModel.SequenceLengthInput) : null;
            var logitsIndices = graph.AddInput<int>(new DynamicTensorShape(-1), PreTrainedModel.LogitsIndicesInput);

            var outputs = new List<(FunctionalTensor, string)>();
            var hiddenStates = Decoder(w, config, inputIds, attentionMask, positionIds, layers, true, past, cachePosition, sequenceLength, outputs, null);
            // Only the positions of logits_indices: the last one, as transformers' generate asks for it
            // (logits_to_keep=1), or all of a run that verifies draft tokens. The head of a large vocabulary is most of
            // the work of a prompt otherwise. Tied embeddings: a file without output.weight uses the embedding table
            // as the head.
            hiddenStates = F.IndexSelect(hiddenStates, 1, logitsIndices);
            graph.AddOutput(w.MatMul(hiddenStates, w.Has("output.weight") ? "output.weight" : "token_embd.weight"), "logits");
            foreach (var (tensor, name) in outputs) {
                graph.AddOutput(tensor, name);
            }
            return w.Compile();
        }

        /// <summary>
        /// Adds the first <paramref name="layers"/> layers of the model in <paramref name="weights"/> to its graph,
        /// without a KV cache, and returns the hidden states of transformers' <c>output_hidden_states</c>: element k
        /// is the input of layer k, and element <paramref name="layers"/> the output of the last layer. When
        /// <paramref name="layers"/> is all the layers of the model, the last element is after the final norm, as in
        /// transformers.
        /// </summary>
        /// <param name="weights">The weights of a GGUF file of the architecture <c>llama</c>, <c>qwen2</c>,
        /// <c>qwen3</c>, <c>phi3</c> or <c>qwen3vl</c>. Add the inputs of the graph before you call this: the weights
        /// become inputs of the graph after them.</param>
        /// <param name="config">The config of <see cref="Config"/>.</param>
        /// <param name="inputIds">(1, tokens) int.</param>
        /// <param name="attentionMask">(1, tokens) int, 0 for padding.</param>
        /// <param name="layers">The number of layers to run, at most <see cref="PretrainedConfig.NumHiddenLayers"/>.</param>
        /// <param name="positionIds">(1, tokens) int, the positions of the rotary embedding, as transformers'
        /// <c>position_ids</c>. Without them, 0, 1, 2, .... The attention mask does not use them: a token sees the
        /// tokens before it in the sequence, as in transformers.</param>
        /// <param name="vision">For <c>qwen3vl</c> files: the features and positions of the images in the sequence.
        /// They replace <paramref name="positionIds"/>.</param>
        public static FunctionalTensor[] HiddenStates(GgufWeights weights, PretrainedConfig config, FunctionalTensor inputIds,
            FunctionalTensor attentionMask, int layers, FunctionalTensor positionIds = null, VisionInputs vision = null) {
            if (vision != null && weights.File.Architecture != Qwen3VL) {
                throw new NotSupportedException($"{weights.File.Path} is a model of architecture '{weights.File.Architecture}', which takes no images.");
            }
            if (layers < 0 || layers > config.NumHiddenLayers) {
                throw new ArgumentOutOfRangeException(nameof(layers), $"The model has {config.NumHiddenLayers} layers, not {layers}.");
            }
            var index = F.CumSum(F.OnesLike(inputIds), 1) - 1;
            var hiddenStates = new List<FunctionalTensor>();
            hiddenStates.Add(Decoder(weights, config, inputIds, attentionMask, positionIds ?? index, layers, layers == config.NumHiddenLayers,
                null, null, null, null, hiddenStates, index, vision));
            return hiddenStates.ToArray();
        }

        /// <summary>
        /// The images in the sequence of a Qwen3-VL language model, as the features that its vision tower gives.
        /// </summary>
        public sealed class VisionInputs {

            /// <summary>(tokens, 3) float: the temporal, height and width position of each token, as transformers'
            /// <c>get_rope_index</c>.</summary>
            public FunctionalTensor Positions { get; set; }

            /// <summary>(1, tokens, 1) float: 1 for text tokens, 0 for image tokens.</summary>
            public FunctionalTensor TextWeight { get; set; }

            /// <summary>(1, tokens, hidden size): the embedding of each image token, 0 for text tokens.</summary>
            public FunctionalTensor Embeddings { get; set; }

            /// <summary>The DeepStack features: element i is added to the output of layer i. Each is
            /// (1, tokens, hidden size), 0 for text tokens.</summary>
            public FunctionalTensor[] DeepStack { get; set; }
        }

        private static float Epsilon(GgufFile file) => file.GetValue<float>($"{file.Architecture}.attention.layer_norm_rms_epsilon");

        /// <summary>
        /// The first <paramref name="layers"/> layers, and the final norm of the model with <paramref name="finalNorm"/>.
        /// With <paramref name="past"/>, each layer reads and writes its
        /// KV cache at <paramref name="cachePosition"/> and adds the new cache to <paramref name="presents"/>.
        /// <paramref name="inputs"/>, when set, gets the input of each layer. <paramref name="queryIndex"/> is the
        /// place of each query for the attention mask, <paramref name="positionIds"/> when it is null.
        /// </summary>
        private static FunctionalTensor Decoder(GgufWeights w, PretrainedConfig config, FunctionalTensor inputIds,
            FunctionalTensor attentionMask, FunctionalTensor positionIds, int layers, bool finalNorm, List<FunctionalTensor> past,
            FunctionalTensor cachePosition, FunctionalTensor sequenceLength, List<(FunctionalTensor, string)> presents,
            List<FunctionalTensor> inputs, FunctionalTensor queryIndex = null, VisionInputs vision = null) {
            var file = w.File;
            string arch = file.Architecture;
            float eps = Epsilon(file);
            float theta = file.GetValue($"{arch}.rope.freq_base", 10000f);
            int hidden = config.HiddenSize, heads = config.NumAttentionHeads, kvHeads = config.NumKeyValueHeads.Value;
            int headDim = config.HeadDim.Value;
            int ropeDim = file.GetValue($"{arch}.rope.dimension_count", headDim);
            bool pairs = arch == Llama;
            var miniCPM = arch == MiniCPM5Moe ? new MiniCPM5MoeGguf(w) : null;
            bool longRope = file.ContainsTensor("rope_factors_long.weight");
            if (longRope && !file.ContainsTensor("rope_factors_short.weight")) {
                throw new NotSupportedException($"{file.Path} has rope_factors_long but no rope_factors_short.");
            }
            if (longRope && sequenceLength == null) {
                throw new NotSupportedException($"{file.Path} has LongRoPE, which needs the sequence length of the generation.");
            }
            if (arch == Qwen3VL && file.TryGetValue($"{arch}.rope.dimension_sections", out int[] sections) && 2 * sections.Sum() != ropeDim) {
                throw new NotSupportedException($"{file.Path} has rope sections that do not cover the head ({string.Join(", ", sections)}).");
            }
            string ropeScaling = file.GetValue($"{arch}.rope.scaling.type", "none");
            if (ropeScaling is not ("none" or "" or "linear" or "yarn") && !(ropeScaling == "longrope" && longRope)) {
                throw new NotSupportedException($"{file.Path} has the rope scaling '{ropeScaling}', which is not supported.");
            }

            var hiddenStates = w.Embedding("token_embd.weight", inputIds.Reshape(new[] { -1 })).Reshape(new[] { 1, -1, hidden });
            if (vision != null) {
                hiddenStates = hiddenStates * vision.TextWeight + vision.Embeddings;
            }

            // Rotary embedding of the first ropeDim values of each head. The llama3 rope scaling of Llama 3.1 and
            // later is in rope_freqs: each frequency is divided by its factor.
            var (frequencies, ropeScale) = RopeFrequencies(file, ropeScaling, theta, ropeDim);
            var invFreq = F.Constant(new Tensor<float>(new TensorShape(ropeDim / 2), frequencies));
            if (w.Has("rope_freqs.weight")) {
                invFreq /= w.Weight("rope_freqs.weight", ropeDim / 2);
            }
            if (longRope) {
                // LongRoPE of the long-context Phi-3 models, as transformers' dynamic longrope update: each frequency
                // is divided by its long factor when the sequence is longer than the original context, and by its
                // short factor otherwise. cos and sin are scaled by the attention factor. transformers takes the
                // length from the largest position of the run + 1. The input sequence_length gives it here, because a
                // chunk of a long prompt is a run of its own and must use the factors of the whole prompt.
                int original = file.GetValue<int>($"{arch}.rope.scaling.original_context_length");
                var longSequence = F.Greater(sequenceLength, F.Constant(original));
                invFreq /= F.Where(longSequence, w.Weight("rope_factors_long.weight", ropeDim / 2), w.Weight("rope_factors_short.weight", ropeDim / 2));
                float scale = (float)config.MaxPositionEmbeddings / original;
                ropeScale = file.GetValue($"{arch}.rope.scaling.attn_factor",
                    scale > 1f ? MathF.Sqrt(1f + MathF.Log(scale) / MathF.Log(original)) : 1f);
            }
            var freqs = vision != null
                ? F.MatMul(vision.Positions, F.Constant(new Tensor<float>(new TensorShape(3, ropeDim / 2), AxisFrequencies(file, frequencies)))).Unsqueeze(0)
                : positionIds.Float().Unsqueeze(-1) * invFreq;
            FunctionalTensor cos, sin;
            if (pairs) {
                // Each frequency for a pair of neighbor values.
                var emb = F.Concat(new[] { freqs.Unsqueeze(-1), freqs.Unsqueeze(-1) }, -1).Reshape(new[] { 1, -1, ropeDim }).Unsqueeze(1);
                (cos, sin) = (F.Cos(emb), F.Sin(emb));
            } else {
                var emb = F.Concat(new[] { freqs, freqs }, -1).Unsqueeze(1);
                (cos, sin) = (F.Cos(emb), F.Sin(emb));
            }
            if (ropeScale != 1f) {
                (cos, sin) = (cos * ropeScale, sin * ropeScale);
            }
            // The transpose to (1, heads, tokens, headDim) and apply_rotary_pos_emb of transformers in one layer, as
            // the rotary kernel of the Hugging Face kernels hub. With pairs, (x0, x1) of each pair becomes (-x1, x0).
            FunctionalTensor Rope(FunctionalTensor x) => Attention.ApplyRotaryPosEmb(x, cos, sin, pairs);

            // A key is visible to a query at the same or a later position, and with a sliding window, to a query less
            // than the window after it. As the padding mask of transformers, a key with attention_mask 0 is not
            // visible, for example a free position of a static cache. The mask is (1, 1, queries, keys).
            var keyPositions = (F.CumSum(attentionMask, 1) - 1).Unsqueeze(1).Unsqueeze(1);
            var queryPositions = (queryIndex ?? positionIds).Unsqueeze(-1).Unsqueeze(1);
            var visible = F.LogicalAnd(F.LessEqual(keyPositions, queryPositions), F.Greater(attentionMask, F.Constant(0)).Unsqueeze(1).Unsqueeze(1));
            if (config.SlidingWindow is int window) {
                visible = F.LogicalAnd(visible, F.Greater(keyPositions, queryPositions - window));
            }
            var mask = F.Where(visible, F.Constant(0f), F.Constant(-1e9f));

            FunctionalTensor Linear(FunctionalTensor x, string name) {
                var y = w.MatMul(x, name + ".weight");
                return w.Has(name + ".bias") ? y + w.Weight(name + ".bias") : y;
            }

            // The residual stream is hiddenStates + pending. The output of a sublayer waits in pending, and the RMSNorm
            // after it adds it in the same layer, as fused_add_rms_norm of vLLM.
            FunctionalTensor pending = null;
            FunctionalTensor Norm(string name) {
                var weight = w.Weight(name);
                if (pending == null) {
                    return F.RMSNorm(hiddenStates, weight, eps);
                }
                var (sum, normed) = Fused.AddRMSNorm(pending, hiddenStates, weight, eps);
                (hiddenStates, pending) = (sum, null);
                return normed;
            }

            int qSize = heads * headDim, kvSize = kvHeads * headDim;
            for (int i = 0; i < layers; i++) {
                string p = $"blk.{i}.";
                var x = Norm(p + "attn_norm.weight");
                inputs?.Add(hiddenStates);
                FunctionalTensor q, k, v;
                if (w.Has(p + "attn_qkv.weight")) {
                    var qkv = Linear(x, p + "attn_qkv");
                    (q, k, v) = (qkv[.., .., ..qSize], qkv[.., .., qSize..(qSize + kvSize)], qkv[.., .., (qSize + kvSize)..]);
                } else {
                    (q, k, v) = (Linear(x, p + "attn_q"), Linear(x, p + "attn_k"), Linear(x, p + "attn_v"));
                }
                q = q.Reshape(new[] { 1, -1, heads, headDim });
                k = k.Reshape(new[] { 1, -1, kvHeads, headDim });
                if (w.Has(p + "attn_q_norm.weight")) {
                    // Qwen3: an RMSNorm over each head of the query and the key.
                    q = F.RMSNorm(q, w.Weight(p + "attn_q_norm.weight"), eps);
                    k = F.RMSNorm(k, w.Weight(p + "attn_k_norm.weight"), eps);
                }
                q = Rope(q);
                k = Rope(k);
                FunctionalTensor keys, values;
                if (past != null) {
                    // As cache.update in transformers: after the cache, or at the positions of a static cache. The
                    // value goes in as the projection gives it, (1, tokens, kvHeads * headDim): the cache update
                    // writes each head to its row, without the view and transpose(1, 2) layers.
                    keys = Attention.UpdateCache(past[2 * i], k, cachePosition);
                    values = Attention.UpdateCache(past[2 * i + 1], v, cachePosition);
                    presents.Add((keys, $"present.{i}.key"));
                    presents.Add((values, $"present.{i}.value"));
                } else {
                    (keys, values) = (k, v.Reshape(new[] { 1, -1, kvHeads, headDim }).Transpose(1, 2));
                }
                // Grouped-query attention: query head h reads key/value head h / (heads / kvHeads). The output is
                // (1, tokens, qSize), as transformers' attention output after transpose(1, 2) and the reshape.
                var attention = Attention.ScaledDotProductAttention(q, keys, values, mask, 1f / MathF.Sqrt(headDim), mergeHeads: true);
                if (miniCPM != null) {
                    attention *= F.Sigmoid(Linear(x, p + "attn_gate"));
                }
                pending = Linear(attention, p + "attn_output");

                x = Norm(p + "ffn_norm.weight");
                if (miniCPM != null && miniCPM.HasRoutedExperts(i)) {
                    pending = miniCPM.FeedForward(w, x, p, hidden);
                    continue;
                }
                FunctionalTensor gate, up;
                if (w.Has(p + "ffn_gate.weight")) {
                    (gate, up) = (w.MatMul(x, p + "ffn_gate.weight"), w.MatMul(x, p + "ffn_up.weight"));
                } else {
                    // Phi-3: the rows of the gate weight, then of the up weight.
                    var gateUp = w.MatMul(x, p + "ffn_up.weight");
                    int ff = file.GetValue<int>($"{arch}.feed_forward_length");
                    (gate, up) = (gateUp[.., .., ..ff], gateUp[.., .., ff..]);
                }
                pending = w.MatMul(Fused.SiluAndMul(gate, up), p + "ffn_down.weight");
                if (vision != null && i < vision.DeepStack.Length) {
                    hiddenStates += vision.DeepStack[i];
                }
            }
            if (finalNorm) {
                return Norm("output_norm.weight");
            }
            return pending == null ? hiddenStates : hiddenStates + pending;
        }

        /// <summary>
        /// The interleaved multimodal rotary embedding of Qwen3-VL as a (3, frequencies) table, which holds each
        /// frequency in the row of the axis (temporal, height, width) that it rotates by. The axes take turns, and the
        /// frequencies after the height and width sections rotate by the temporal position.
        /// </summary>
        private static float[] AxisFrequencies(GgufFile file, float[] frequencies) {
            int[] sections = file.GetValue<int[]>($"{file.Architecture}.rope.dimension_sections");
            var table = new float[3 * frequencies.Length];
            for (int i = 0; i < frequencies.Length; i++) {
                int axis = i % 3;
                if (i >= 3 * sections[axis]) {
                    axis = 0;
                }
                table[axis * frequencies.Length + i] = frequencies[i];
            }
            return table;
        }

        /// <summary>
        /// The inverse frequencies of the rotary embedding, and the factor of cos and sin, as the <c>rope_init_fn</c>
        /// of transformers computes them for the rope scaling of the file (<c>rope.scaling.type</c>):
        /// <list type="bullet">
        /// <item><c>linear</c>: <c>_compute_linear_scaling_rope_parameters</c>, each frequency divided by
        /// <c>rope.scaling.factor</c>.</item>
        /// <item><c>yarn</c>: <c>_compute_yarn_parameters</c>. convert_hf_to_gguf.py writes <c>factor</c>,
        /// <c>original_max_position_embeddings</c> and, if the config has them, <c>truncate</c>,
        /// <c>attention_factor</c>, <c>beta_fast</c> and <c>beta_slow</c> as the <c>rope.scaling.*</c> keys.</item>
        /// </list>
        /// Without rope scaling, the frequencies of the default rotary embedding and the factor 1.
        /// </summary>
        private static (float[] frequencies, float scale) RopeFrequencies(GgufFile file, string type, float theta, int ropeDim) {
            string key = $"{file.Architecture}.rope.scaling.";
            int count = ropeDim / 2;
            float[] Default(float divisor) => Enumerable.Range(0, count).Select(i => 1f / (divisor * MathF.Pow(theta, 2f * i / ropeDim))).ToArray();
            if (type == "linear") {
                return (Default(file.GetValue<float>(key + "factor")), 1f);
            }
            if (type != "yarn") {
                return (Default(1f), 1f);
            }
            float factor = file.GetValue<float>(key + "factor");
            int original = file.GetValue<int>(key + "original_context_length");
            static float MScale(float scale) => scale <= 1f ? 1f : 0.1f * MathF.Log(scale) + 1f;
            float attentionFactor = file.TryGetValue(key + "yarn_attn_factor", out float attn) ? attn : MScale(factor);
            // transformers takes 32 and 1 for missing or zero values (get("beta_fast") or 32).
            float betaFast = file.TryGetValue(key + "yarn_beta_fast", out float fast) && fast != 0f ? fast : 32f;
            float betaSlow = file.TryGetValue(key + "yarn_beta_slow", out float slow) && slow != 0f ? slow : 1f;
            bool truncate = !file.TryGetValue(key + "yarn_truncate", out bool t) || t;
            // The dimension at which a frequency makes numRotations turns over the original context.
            double CorrectionDim(float numRotations) =>
                ropeDim * Math.Log(original / (numRotations * 2 * Math.PI)) / (2 * Math.Log(theta));
            double low = CorrectionDim(betaFast), high = CorrectionDim(betaSlow);
            if (truncate) {
                (low, high) = (Math.Floor(low), Math.Ceiling(high));
            }
            (low, high) = (Math.Max(low, 0), Math.Min(high, ropeDim - 1));
            if (low == high) {
                high += 0.001; // as transformers, against a division by zero
            }
            var frequencies = new float[count];
            for (int i = 0; i < count; i++) {
                float posFreq = MathF.Pow(theta, 2f * i / ropeDim);
                float extrapolation = 1f / posFreq, interpolation = 1f / (factor * posFreq);
                // 1 for the high frequencies, which keep their value, 0 for the low ones, which are interpolated.
                float extrapolationFactor = 1f - (float)Math.Clamp((i - low) / (high - low), 0, 1);
                frequencies[i] = interpolation * (1f - extrapolationFactor) + extrapolation * extrapolationFactor;
            }
            return (frequencies, attentionFactor);
        }
    }
}
