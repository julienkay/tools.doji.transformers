using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// Makes the attention of a model exported from transformers to ONNX (eager attention, optimum's input names)
    /// run as transformers runs it with <c>attn_implementation="sdpa"</c> and a <c>cache_position</c>.
    /// </summary>
    internal static class ExportedAttention {

        /// <summary>
        /// Replaces the eager attention of <paramref name="file"/> with <c>ScaledDotProductAttention</c>
        /// (<see cref="ModelFile.UseScaledDotProductAttention"/>), and, when the graph has the causal mask of
        /// transformers, adds the input <see cref="PreTrainedModel.CachePositionInput"/>:
        /// <list type="bullet">
        /// <item>Each cache input goes through <c>UpdateCache</c> at the positions of <c>cache_position</c>
        /// (<see cref="ModelFile.UseUpdateCache"/>) instead of a Concat, as transformers' cache layers do.</item>
        /// <item>The causal mask takes the positions of the queries from <c>cache_position</c>, as
        /// <c>create_causal_mask</c> of transformers does. The export computes them from the length of
        /// <c>attention_mask</c> instead, which is the number of positions of a static cache, not the number of
        /// tokens in it.</item>
        /// </list>
        /// With both, the model supports a <see cref="StaticCache"/>. A graph without that mask keeps its Concats.
        /// On <see cref="BackendType.GPUCompute"/>, a model with float16 weights also gets a float16 KV cache
        /// (<see cref="ModelFile.UseHalfPrecision"/>). All edits go through <see cref="ModelFile.Optimize"/>, which
        /// applies them in the order that lets each one find its pattern.
        /// </summary>
        /// <param name="halfCache">Whether the KV cache inputs and outputs are float16.</param>
        /// <returns><paramref name="file"/>.</returns>
        public static ModelFile Use(ModelFile file, PretrainedConfig config, BackendType backend, out bool halfCache) {
            halfCache = false;
            if (file == null || config == null) {
                return file;
            }
            var text = config.GetTextConfig();
            var past = new List<string>();
            var present = new List<string>();
            for (int i = 0; i < text.NumHiddenLayers; i++) {
                if (!text.IsLinearAttention(i)) {
                    past.Add($"past_key_values.{i}.key");
                    past.Add($"past_key_values.{i}.value");
                    present.Add($"present.{i}.key");
                    present.Add($"present.{i}.value");
                }
            }
            // A graph that has cache_position already (built in code, as from a GGUF file) gets no attention edits.
            bool exported = !file.Inputs.Any(i => i.name == PreTrainedModel.CachePositionInput);
            Layer reader = null;
            bool updateCache = false;
            if (exported) {
                file.EditModel(model => updateCache = FindQueryPositions(model, out reader) && AllAppend(model, past));
            }
            // Like transformers and vLLM, a float16 model keeps its KV cache in float16, which halves its memory.
            // The states of linear attention layers stay float32, as transformers keeps them. UpdateCache and
            // ScaledDotProductAttention read and write float16, so the cache needs no casts.
            bool alreadyHalf = past.Count > 0 && file.Inputs.Any(i => i.name == past[0] && i.dataType == DataType.Short);
            halfCache = alreadyHalf || backend == BackendType.GPUCompute && file.HasHalfPrecisionWeights;
            bool makeHalf = halfCache && !alreadyHalf;
            var result = file.Optimize(new ModelOptimizations {
                Attention = exported ? AttentionMode.ScaledDotProduct : AttentionMode.Keep,
                CachePastInputs = updateCache ? past : null,
                CachePositionInput = PreTrainedModel.CachePositionInput,
                HalfInputs = makeHalf ? past : null,
                HalfOutputs = makeHalf ? present : null,
            });
            if (updateCache) {
                file.EditModel(model => reader.inputs[0] = model.inputs.First(i => i.name == PreTrainedModel.CachePositionInput).index);
            }
            if (makeHalf && result.HalfPrecision != 2 * past.Count) {
                throw new System.InvalidOperationException("The KV cache inputs and outputs of the model are not all float32.");
            }
            return file;
        }

        /// <summary>
        /// Finds the causal mask of transformers' export, <c>key positions &lt;= query positions</c>, written as
        /// LessOrEqual(Unsqueeze(Range(...)), Unsqueeze(Add(Range(...), ...))): the key positions are a Range over
        /// the attention mask, the query positions a Range over the tokens plus the length of the past.
        /// </summary>
        /// <param name="reader">The Unsqueeze that reads the query positions.</param>
        /// <returns>True if the graph has exactly one such mask.</returns>
        private static bool FindQueryPositions(Model model, out Layer reader) {
            reader = null;
            var producer = new Dictionary<int, Layer>();
            foreach (var layer in model.layers) {
                foreach (int output in layer.outputs) {
                    producer[output] = layer;
                }
            }
            Layer Producer(int tensor) => producer.GetValueOrDefault(tensor);
            bool Is(Layer layer, string op) => layer != null && layer.opName == op;
            int found = 0;
            foreach (var layer in model.layers) {
                if (!Is(layer, "LessOrEqual")) {
                    continue;
                }
                var keys = Producer(layer.inputs[0]);
                var queries = Producer(layer.inputs[1]);
                if (!Is(keys, "Unsqueeze") || !Is(Producer(keys.inputs[0]), "Range") || !Is(queries, "Unsqueeze")) {
                    continue;
                }
                var positions = Producer(queries.inputs[0]);
                if (!Is(positions, "Add") || !positions.inputs.Any(i => Is(Producer(i), "Range"))) {
                    continue;
                }
                reader = queries;
                found++;
            }
            return found == 1;
        }

        /// <summary>Whether each of the cache inputs is read once, by a Concat with the new states.</summary>
        private static bool AllAppend(Model model, List<string> past) {
            foreach (string name in past) {
                int index = model.inputs.FindIndex(i => i.name == name);
                if (index < 0) {
                    return false;
                }
                int tensor = model.inputs[index].index;
                var readers = model.layers.Where(l => l.inputs.Contains(tensor)).ToList();
                if (readers.Count != 1 || readers[0].opName != "Concat" || readers[0].inputs.Length != 2 || readers[0].inputs[0] != tensor) {
                    return false;
                }
            }
            return true;
        }
    }
}
