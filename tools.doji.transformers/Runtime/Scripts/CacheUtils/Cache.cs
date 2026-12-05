using System;
using System.Collections.Generic;
using Unity.InferenceEngine;

namespace Doji.AI.Transformers {

    /// <summary>
    /// The keys and values of the attention layers for the tokens seen so far, so that each step of generation only
    /// runs the new tokens.
    /// </summary>
    /// <remarks>
    /// In a model with linear attention layers (Qwen3.5), the cache of such a layer is two states that each step
    /// replaces instead of grows, as transformers' <c>LinearAttentionLayer</c>: the last inputs of the causal
    /// convolution, [batch, channels, kernel - 1], and the state of the gated delta rule, [batch, value heads,
    /// key size, value size]. Both are float32 and start as zeros.
    /// </remarks>
    public abstract class Cache : IDisposable {

        private protected readonly Tensor[] _keys;
        private protected readonly Tensor[] _values;
        private protected readonly bool[] _linear;
        private readonly TensorShape _convShape, _recurrentShape;
        private protected readonly int _firstAttentionLayer;

        /// <summary>
        /// The data type of the keys and values: <see cref="DataType.Float"/>, or <see cref="DataType.Short"/> for
        /// float16.
        /// </summary>
        public DataType DataType { get; }

        /// <summary>
        /// The tokens whose keys and values the cache holds, in order. Generation reuses the cache for a prompt that
        /// starts with them. When they are not known, the list is shorter than <see cref="GetSeqLength"/> and the
        /// cache is not reused.
        /// </summary>
        internal List<int> Tokens { get; } = new List<int>();

        /// <summary>
        /// Drops the cached tokens after <paramref name="length"/>, if the cache can do it. A cache that cannot (a
        /// <see cref="DynamicCache"/>, or one with linear attention states) returns false unless <paramref name="length"/>
        /// is the current length.
        /// </summary>
        internal virtual bool TryCrop(int length) => length == GetSeqLength();

        /// <summary>
        /// Whether <see cref="TryCrop"/> can drop tokens: a <see cref="StaticCache"/> without linear attention states.
        /// </summary>
        internal virtual bool CanCrop => false;

        private protected Cache(PretrainedConfig text, DataType dataType, int batchSize)
            : this(text.NumHiddenLayers, dataType, LinearLayers(text), ConvShape(text, batchSize), RecurrentShape(text, batchSize)) { }

        private protected Cache(int numLayers, DataType dataType, bool[] linear, TensorShape convShape, TensorShape recurrentShape) {
            if (dataType != DataType.Float && dataType != DataType.Short) {
                throw new ArgumentException("The cache holds Float or Short (float16) tensors.", nameof(dataType));
            }
            DataType = dataType;
            _keys = new Tensor[numLayers];
            _values = new Tensor[numLayers];
            _linear = linear;
            _convShape = convShape;
            _recurrentShape = recurrentShape;
            _firstAttentionLayer = Array.IndexOf(linear, false);
        }

        internal static int KeyValueHeads(PretrainedConfig text) => text.NumKeyValueHeads ?? text.NumAttentionHeads;

        internal static int HeadDim(PretrainedConfig text) => text.HeadDim ?? text.HiddenSize / text.NumAttentionHeads;

        private static bool[] LinearLayers(PretrainedConfig text) {
            var linear = new bool[text.NumHiddenLayers];
            for (int i = 0; i < linear.Length; i++) {
                linear[i] = text.IsLinearAttention(i);
            }
            return linear;
        }

        private static TensorShape ConvShape(PretrainedConfig text, int batchSize) {
            if (text.LayerTypes == null || !text.LayerTypes.Contains("linear_attention")) {
                return default;
            }
            int keyDim = text.LinearNumKeyHeads.Value * text.LinearKeyHeadDim.Value;
            int valueDim = text.LinearNumValueHeads.Value * text.LinearValueHeadDim.Value;
            return new TensorShape(batchSize, 2 * keyDim + valueDim, text.LinearConvKernelDim.Value - 1);
        }

        private static TensorShape RecurrentShape(PretrainedConfig text, int batchSize) {
            if (text.LayerTypes == null || !text.LayerTypes.Contains("linear_attention")) {
                return default;
            }
            return new TensorShape(batchSize, text.LinearNumValueHeads.Value, text.LinearKeyHeadDim.Value, text.LinearValueHeadDim.Value);
        }

        /// <summary>The zero states of linear attention layer <paramref name="layerIdx"/>.</summary>
        private protected (Tensor, Tensor) EmptyStates(int layerIdx) {
            return (new Tensor<float>(_convShape), new Tensor<float>(_recurrentShape));
        }

        public int NumLayers => _keys.Length;

        /// <summary>
        /// Whether layer <paramref name="layerIdx"/> is a linear attention layer, whose cache is two states.
        /// </summary>
        public bool IsLinearAttention(int layerIdx) => _linear[layerIdx];

        /// <summary>
        /// The number of cached tokens.
        /// </summary>
        public abstract int GetSeqLength(int layerIdx = 0);

        /// <summary>
        /// The cached keys and values of a layer, shaped [batch, kv_heads, tokens, head_dim], or the conv and
        /// recurrent states of a linear attention layer. The keys and values are float32 (<see cref="Tensor{T}"/> of
        /// float), or float16 (of short) in a float16 cache.
        /// </summary>
        public (Tensor Key, Tensor Value) this[int layerIdx] => (_keys[layerIdx], _values[layerIdx]);

        /// <summary>
        /// The number of positions of a cache of fixed length, which the keys and values of the model input have,
        /// or null for a cache that grows.
        /// </summary>
        internal virtual int? FixedLength => null;

        /// <summary>
        /// Before a run on <paramref name="newTokens"/> tokens: checks that they fit, and creates the tensors of a
        /// cache of fixed length on <paramref name="backend"/> if it has none.
        /// </summary>
        internal virtual void Prepare(int newTokens, BackendType backend) { }

        /// <summary>
        /// Takes the keys and values (or states) of layer <paramref name="layerIdx"/> that a run wrote, and disposes
        /// the old ones unless they are the same tensors.
        /// </summary>
        internal void Take(int layerIdx, Tensor key, Tensor value) {
            if (_keys[layerIdx] != key) {
                _keys[layerIdx]?.Dispose();
            }
            if (_values[layerIdx] != value) {
                _values[layerIdx]?.Dispose();
            }
            _keys[layerIdx] = key;
            _values[layerIdx] = value;
        }

        /// <summary>
        /// After a run on <paramref name="newTokens"/> tokens took its keys and values.
        /// </summary>
        internal virtual void Advance(int newTokens) { }

        /// <summary>
        /// Drops the keys and values of a layer without disposing them, after the model took them.
        /// </summary>
        internal void Forget(int layerIdx) {
            _keys[layerIdx] = null;
            _values[layerIdx] = null;
        }

        /// <summary>
        /// Empties the cache, as <c>reset</c> in transformers.
        /// </summary>
        public abstract void Clear();

        public virtual void Dispose() {
            for (int i = 0; i < _keys.Length; i++) {
                _keys[i]?.Dispose();
                _values[i]?.Dispose();
                _keys[i] = null;
                _values[i] = null;
            }
        }
    }
}
