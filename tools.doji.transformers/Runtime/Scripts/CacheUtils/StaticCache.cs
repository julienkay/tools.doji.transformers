using System;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// A cache of fixed length, as transformers' <c>StaticCache</c>: the keys and values of each layer have
    /// <see cref="MaxCacheLen"/> positions from the first run on, and each run writes the new tokens at their
    /// positions in place, so a step does not copy the cache. The attention reads all positions, and the attention
    /// mask hides the free ones.
    /// </summary>
    /// <remarks>
    /// Generation uses it with <see cref="GenerationConfig.CacheImplementation"/> <c>"static"</c>. As in transformers,
    /// the tensors are zeros of the model's device, made on the first run (<c>lazy_initialization</c>). It needs a
    /// model with a <c>cache_position</c> input, as the models of <c>FromGguf</c> have. The states of linear
    /// attention layers are replaced in each run, as in <see cref="DynamicCache"/>.
    /// </remarks>
    public class StaticCache : Cache {

        private readonly TensorShape _shape;
        private int _length;

        /// <summary>
        /// The number of positions of each layer.
        /// </summary>
        public int MaxCacheLen { get; }

        internal override int? FixedLength => MaxCacheLen;

        /// <summary>
        /// Creates an empty cache of <paramref name="maxCacheLen"/> positions for a model, as transformers'
        /// <c>StaticCache(config=config, max_cache_len=max_cache_len)</c>.
        /// </summary>
        public StaticCache(PretrainedConfig config, int maxCacheLen, int batchSize = 1, DataType dataType = DataType.Float)
            : base(config.GetTextConfig(), dataType, batchSize) {
            if (maxCacheLen <= 0) {
                throw new ArgumentOutOfRangeException(nameof(maxCacheLen), maxCacheLen, "The cache needs at least one position.");
            }
            var text = config.GetTextConfig();
            MaxCacheLen = maxCacheLen;
            _shape = new TensorShape(batchSize, KeyValueHeads(text), maxCacheLen, HeadDim(text));
            FillStates();
        }

        private void FillStates() {
            for (int i = 0; i < NumLayers; i++) {
                if (_linear[i]) {
                    (_keys[i], _values[i]) = EmptyStates(i);
                }
            }
        }

        /// <summary>
        /// The number of tokens written so far, as <c>get_seq_length</c> of transformers' <c>StaticCache</c>.
        /// </summary>
        public override int GetSeqLength(int layerIdx = 0) => _length;

        internal override void Prepare(int newTokens, BackendType backend) {
            if (_length + newTokens > MaxCacheLen) {
                throw new InvalidOperationException(
                    $"The static cache has {MaxCacheLen} positions and holds {_length} tokens, so {newTokens} more do not fit. " +
                    "Set GenerationConfig.MaxCacheLen, or create a larger StaticCache.");
            }
            for (int i = 0; i < NumLayers; i++) {
                if (!_linear[i] && _keys[i] == null) {
                    _keys[i] = Tensors.Zeros(_shape, DataType, backend);
                    _values[i] = Tensors.Zeros(_shape, DataType, backend);
                }
            }
        }

        internal override void Advance(int newTokens) => _length += newTokens;

        /// <summary>
        /// Moves the length back, so the positions after it are written again. Only a cache without linear attention
        /// states can do it: their states hold all earlier tokens.
        /// </summary>
        internal override bool CanCrop => Array.IndexOf(_linear, true) < 0;

        internal override bool TryCrop(int length) {
            if (length == _length) {
                return true;
            }
            if (length < 0 || length > _length || Array.IndexOf(_linear, true) >= 0) {
                return false;
            }
            _length = length;
            return true;
        }

        /// <summary>
        /// Empties the cache, as <c>reset</c> in transformers. The next run makes the tensors again.
        /// </summary>
        public override void Clear() {
            Dispose();
            FillStates();
            _length = 0;
            Tokens.Clear();
        }
    }
}
