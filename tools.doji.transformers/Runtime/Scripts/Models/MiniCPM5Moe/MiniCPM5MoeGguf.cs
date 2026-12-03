using System;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Transformers {

    internal sealed class MiniCPM5MoeGguf {

        internal const string Architecture = "minicpm5_moe";

        private readonly int _denseLayers, _experts, _routes, _sharedExperts;
        private readonly float _scale;
        private readonly bool _normalize;

        internal MiniCPM5MoeGguf(GgufWeights weights) {
            var file = weights.File;
            _denseLayers = file.GetValue<int>(Architecture + ".leading_dense_block_count");
            _experts = file.GetValue<int>(Architecture + ".expert_count");
            _routes = file.GetValue<int>(Architecture + ".expert_used_count");
            _sharedExperts = file.GetValue<int>(Architecture + ".expert_shared_count");
            _scale = file.GetValue<float>(Architecture + ".expert_weights_scale");
            _normalize = file.GetValue<bool>(Architecture + ".expert_weights_norm");
            // llama.cpp uses sigmoid when expert_gating_func is absent (0) or explicitly sigmoid (2).
            int gating = file.GetValue(Architecture + ".expert_gating_func", 0);
            if (gating is not (0 or 2) || _routes < 1 || _routes > _experts) {
                throw new NotSupportedException($"Invalid or unsupported expert routing in {file.Path}.");
            }
        }

        internal bool HasRoutedExperts(int layer) => layer >= _denseLayers;

        internal FunctionalTensor FeedForward(GgufWeights w, FunctionalTensor input, string prefix, int hidden) {
            var x = input.Reshape(new[] { -1, hidden });
            var scores = F.Sigmoid(w.MatMul(x, prefix + "ffn_gate_inp.weight"));
            // The correction bias ranks candidates. The mixture weights come from the original scores.
            var indices = F.TopK(scores + w.Weight(prefix + "exp_probs_b.bias"), _routes, sorted: false)[1];
            var mixture = scores.Gather(-1, indices);
            if (_normalize) {
                mixture /= F.ReduceSum(mixture, -1, keepdim: true) + 1e-20f;
            }
            mixture *= _scale;

            var tokens = x.Unsqueeze(1);
            var gate = w.ExpertMatMul(tokens, indices, prefix + "ffn_gate_exps.weight", _experts, _routes);
            var up = w.ExpertMatMul(tokens, indices, prefix + "ffn_up_exps.weight", _experts, _routes);
            var down = w.ExpertMatMul(gate * F.Sigmoid(gate) * up, indices, prefix + "ffn_down_exps.weight", _experts, _routes);
            var result = F.ReduceSum(down * mixture.Unsqueeze(-1), 1).Reshape(new[] { 1, -1, hidden });

            if (_sharedExperts > 0) {
                var sharedGate = w.MatMul(input, prefix + "ffn_gate_shexp.weight");
                var sharedUp = w.MatMul(input, prefix + "ffn_up_shexp.weight");
                result += w.MatMul(sharedGate * F.Sigmoid(sharedGate) * sharedUp, prefix + "ffn_down_shexp.weight");
            }
            return result;
        }
    }
}
