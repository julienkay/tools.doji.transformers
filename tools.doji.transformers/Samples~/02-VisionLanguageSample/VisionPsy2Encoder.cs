using System;
using Doji.AI;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Transformers.Samples.VisionLanguage {

    /// <summary>The Qwen3-VL image encoder and projector for a single 256 by 256 still image.</summary>
    internal static class VisionPsy2Encoder {
        internal const int ImageSize = 256;
        private const int PatchSize = 16;
        private const int Grid = ImageSize / PatchSize;
        private const int Patches = Grid * Grid;
        internal const int MergedGrid = Grid / 2;
        internal const int ImageTokens = MergedGrid * MergedGrid;
        internal static ModelFile Build(GgufFile file) {
            int hidden = file.GetValue<int>("clip.vision.embedding_length");
            int heads = file.GetValue<int>("clip.vision.attention.head_count");
            int headSize = hidden / heads;
            int layers = file.GetValue<int>("clip.vision.block_count");
            int tableSize = (int)Math.Sqrt(file.GetTensor("v.position_embd.weight").Shape[0]);
            float eps = file.GetValue<float>("clip.vision.attention.layer_norm_epsilon");
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var pixels = graph.AddInput<float>(new TensorShape(1, 3, ImageSize, ImageSize));
            var order = new int[Patches];
            int n = 0;
            for (int y = 0; y < Grid; y += 2)
                for (int x = 0; x < Grid; x += 2)
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                            order[n++] = (y + dy) * Grid + x + dx;
            // A still image fills both temporal slots of the Conv3D kernel.
            var kernel = w.Weight("v.patch_embd.weight") + w.Weight("v.patch_embd.weight.1");
            var x0 = F.Conv2D(pixels, kernel, w.Weight("v.patch_embd.bias"), stride: PatchSize)
                .Reshape(new[] { hidden, Patches }).Transpose(0, 1)
                .IndexSelect(0, F.Constant(order));
            var pos = w.Weight("v.position_embd.weight");
            for (int corner = 0; corner < 4; corner++) {
                int[] ids = new int[Patches];
                float[] weights = new float[Patches];
                for (int i = 0; i < Patches; i++) {
                    float y = (float)(order[i] / Grid) * (tableSize - 1) / (Grid - 1);
                    float x = (float)(order[i] % Grid) * (tableSize - 1) / (Grid - 1);
                    int y0 = (int)y, x0Index = (int)x;
                    bool bottom = corner >= 2, right = corner % 2 == 1;
                    ids[i] = Math.Min(y0 + (bottom ? 1 : 0), tableSize - 1) * tableSize
                        + Math.Min(x0Index + (right ? 1 : 0), tableSize - 1);
                    weights[i] = (bottom ? y - y0 : 1 - (y - y0)) * (right ? x - x0Index : 1 - (x - x0Index));
                }
                x0 += pos.IndexSelect(0, F.Constant(ids))
                    * F.Constant(new TensorShape(Patches, 1), weights);
            }
            int half = headSize / 2;
            float[] phases = new float[Patches * half];
            for (int i = 0; i < Patches; i++) {
                for (int j = 0; j < half; j++) {
                    int position = j < half / 2 ? order[i] / Grid : order[i] % Grid;
                    phases[i * half + j] = position / MathF.Pow(10000f, 4f * (j % (half / 2)) / headSize);
                }
            }
            var angles = F.Constant(new TensorShape(1, Patches, half), phases);
            var duplicated = F.Concat(new[] { angles, angles }, -1);
            var cos = F.Cos(duplicated);
            var sin = F.Sin(duplicated);
            FunctionalTensor Rope(FunctionalTensor x) =>
                x * cos + F.Concat(new[] { -x[.., .., half..], x[.., .., ..half] }, -1) * sin;
            FunctionalTensor Norm(FunctionalTensor x, string name) =>
                F.LayerNorm(x, w.Weight(name + ".weight"), w.Weight(name + ".bias"), eps);
            FunctionalTensor Linear(FunctionalTensor x, string name) =>
                w.MatMul(x, name + ".weight") + w.Weight(name + ".bias");
            FunctionalTensor Gelu(FunctionalTensor x) => x * 0.5f * (1f + F.Tanh(0.79788456f * (x + 0.044715f * x * x * x)));
            FunctionalTensor Heads(FunctionalTensor x) => x.Reshape(new[] { Patches, heads, headSize }).Transpose(0, 1);
            for (int i = 0; i < layers; i++) {
                string prefix = $"v.blk.{i}.";
                var qkv = Linear(Norm(x0, prefix + "ln1"), prefix + "attn_qkv");
                var q = Rope(Heads(qkv[.., ..hidden]));
                var k = Rope(Heads(qkv[.., hidden..(2 * hidden)]));
                var v = Heads(qkv[.., (2 * hidden)..]);
                var attended = F.MatMul(F.Softmax(F.MatMul(q, k.Transpose(1, 2)) / MathF.Sqrt(headSize)), v)
                    .Transpose(0, 1).Reshape(new[] { Patches, hidden });
                x0 += Linear(attended, prefix + "attn_out");
                x0 += Linear(Gelu(Linear(Norm(x0, prefix + "ln2"), prefix + "ffn_up")), prefix + "ffn_down");
            }
            var merged = Norm(x0, "v.post_ln").Reshape(new[] { ImageTokens, hidden * 4 });
            graph.AddOutput(Linear(Gelu(Linear(merged, "mm.0")), "mm.2"), "image_embeddings");
            return w.Compile();
        }
    }
}

