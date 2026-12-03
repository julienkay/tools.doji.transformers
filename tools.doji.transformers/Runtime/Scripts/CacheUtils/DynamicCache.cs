using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// A cache that grows with each token, as transformers' <c>DynamicCache</c>: each run gives the keys and values of
    /// all tokens so far. It owns its tensors, which stay on the model's device.
    /// </summary>
    public class DynamicCache : Cache {

        private readonly TensorShape _empty;

        /// <summary>
        /// Creates an empty cache, with zero tokens per layer.
        /// </summary>
        public DynamicCache(int numLayers, int numKeyValueHeads, int headDim, int batchSize = 1, DataType dataType = DataType.Float)
            : base(numLayers, dataType, new bool[numLayers], default, default) {
            _empty = new TensorShape(batchSize, numKeyValueHeads, 0, headDim);
            Fill();
        }

        /// <summary>
        /// Creates an empty cache for a model, as transformers' <c>DynamicCache(config=config)</c>: with the states of
        /// linear attention layers where <see cref="PretrainedConfig.LayerTypes"/> has them.
        /// </summary>
        public DynamicCache(PretrainedConfig config, int batchSize = 1, DataType dataType = DataType.Float)
            : base(config.GetTextConfig(), dataType, batchSize) {
            var text = config.GetTextConfig();
            _empty = new TensorShape(batchSize, KeyValueHeads(text), 0, HeadDim(text));
            Fill();
        }

        private void Fill() {
            for (int i = 0; i < NumLayers; i++) {
                (_keys[i], _values[i]) = Empty(i);
            }
        }

        private (Tensor, Tensor) Empty(int layerIdx) {
            if (_linear[layerIdx]) {
                return EmptyStates(layerIdx);
            }
            return DataType == DataType.Short
                ? (new Tensor<short>(_empty), new Tensor<short>(_empty))
                : (new Tensor<float>(_empty), new Tensor<float>(_empty));
        }

        /// <summary>
        /// The number of cached tokens. A linear attention layer does not count tokens: as in transformers, the
        /// first full attention layer gives the count.
        /// </summary>
        public override int GetSeqLength(int layerIdx = 0) {
            if (_linear[layerIdx]) {
                if (layerIdx != 0 || _firstAttentionLayer < 0) {
                    throw new System.ArgumentException($"Layer {layerIdx} is a linear attention layer, which does not count tokens.", nameof(layerIdx));
                }
                layerIdx = _firstAttentionLayer;
            }
            return _keys[layerIdx].shape[2];
        }

        /// <summary>
        /// Replaces the keys and values of a layer with ones that include the new tokens, or the states of a linear
        /// attention layer with the next ones, and disposes the old ones.
        /// </summary>
        public void Update(Tensor keyStates, Tensor valueStates, int layerIdx) => Take(layerIdx, keyStates, valueStates);

        /// <summary>
        /// Disposes all keys, values and states, and empties the cache.
        /// </summary>
        public override void Clear() {
            Dispose();
            Fill();
            Tokens.Clear();
        }
    }
}
