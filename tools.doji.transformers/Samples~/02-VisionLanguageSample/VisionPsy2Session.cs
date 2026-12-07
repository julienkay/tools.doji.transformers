using System;
using System.Collections.Generic;
using System.Linq;
using Doji.AI;
using Doji.Gguf;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Transformers.Samples.VisionLanguage {

    /// <summary>Single-turn greedy image-to-text generation for the sample's VisionPsy2-490M GGUF pair.</summary>
    internal sealed class VisionPsy2Session : IDisposable {
        private const string ImagePad = "<|image_pad|>";
        private const string ImagePrompt = "<|vision_start|>" + ImagePad + "<|vision_end|>";
        private const int ImageTokens = VisionPsy2Encoder.ImageTokens;
        private const int Grid = VisionPsy2Encoder.MergedGrid;

        private readonly PreTrainedTokenizerBase _tokenizer;
        private readonly PretrainedConfig _config;
        private readonly Worker _decoder, _encoder;
        private readonly int _imageToken, _endOfTurn, _frequencies;
        private readonly int _eos;

        internal VisionPsy2Session(string modelPath, string projectorPath) {
            var decoderFile = GgufFile.Open(modelPath);
            var encoderFile = GgufFile.Open(projectorPath);
            _config = Qwen3_5Gguf.Config(decoderFile);
            _frequencies = decoderFile.GetValue<int>("qwen35.rope.dimension_count") / 2;
            _tokenizer = AutoTokenizer.FromGguf(modelPath);
            _imageToken = Encode(ImagePad).Single();
            _endOfTurn = Encode("<|im_end|>").Single();
            _eos = decoderFile.GetValue("tokenizer.ggml.eos_token_id", _endOfTurn);
            using var decoder = Qwen3_5Gguf.Build(decoderFile, _config, useImageInputs: true);
            using var encoder = VisionPsy2Encoder.Build(encoderFile);
            _decoder = decoder.CreateWorker(BackendType.GPUCompute);
            try {
                _encoder = encoder.CreateWorker(BackendType.GPUCompute);
            } catch {
                _decoder.Dispose();
                throw;
            }
        }

        // Each iteration schedules one decoder step. The caller yields a frame between iterations.
        internal IEnumerable<string> Generate(Texture2D image, string prompt, int maxNewTokens) {
            string chat = _tokenizer.ApplyChatTemplate(
                new[] { ChatMessage.User((image ? ImagePrompt : "") + prompt) }, addGenerationPrompt: true);
            int[] ids = Encode(chat);
            int imageStart = Array.IndexOf(ids, _imageToken);
            if ((image && (imageStart < 0 || Array.LastIndexOf(ids, _imageToken) != imageStart)) ||
                (!image && imageStart >= 0)) {
                throw new ArgumentException("The prompt contains an image placeholder token. Remove it and use the image picker.");
            }

            float[] imageRows = null;
            if (image) {
                using var pixels = Preprocess(image);
                _encoder.Schedule(pixels);
                using var projected = ((Tensor<float>)_encoder.PeekOutput()).ReadbackAndClone();
                imageRows = projected.DownloadToArray();
                ids = ids.Take(imageStart).Concat(Enumerable.Repeat(0, ImageTokens)).Concat(ids.Skip(imageStart + 1)).ToArray();
            }

            int rotaryOffset = image ? Grid - ImageTokens : 0;
            using var cache = new DynamicCache(_config);
            var generated = new List<int>();
            for (int step = 0; step < maxNewTokens; step++) {
                int next = Decode(ids, cache, imageRows, imageStart, rotaryOffset);
                if (next == _eos || next == _endOfTurn) {
                    break;
                }
                generated.Add(next);
                yield return _tokenizer.Decode(generated, skipSpecialTokens: true);
                ids = new[] { next };
                imageRows = null;
                imageStart = -1;
            }
        }

        private int[] Encode(string text) => _tokenizer.Encode(text, addSpecialTokens: false).InputIds.ToArray();

        private int Decode(int[] ids, DynamicCache cache, float[] imageRows, int imageStart, int rotaryOffset) {
            int length = ids.Length, past = cache.GetSeqLength();
            int hidden = _config.HiddenSize;
            var positions = Enumerable.Range(past, length).ToArray();
            var tokenWeights = new float[length];
            var rope = new float[length * _frequencies];
            var inputRows = new float[length * hidden];
            if (imageRows != null) {
                Array.Copy(imageRows, 0, inputRows, imageStart * hidden, imageRows.Length);
            }
            for (int i = 0; i < length; i++) {
                int offset = i - imageStart;
                bool visual = imageRows != null && offset >= 0 && offset < ImageTokens;
                tokenWeights[i] = visual ? 0f : 1f;
                int t = past + i;
                if (visual) {
                    t = imageStart;
                } else if (past > 0 || (imageRows != null && offset >= ImageTokens)) {
                    t += rotaryOffset;
                }
                int h = visual ? imageStart + offset / Grid : t;
                int w = visual ? imageStart + offset % Grid : t;
                // This checkpoint uses interleaved MRoPE sections [11, 11, 10].
                for (int j = 0; j < _frequencies; j++) {
                    rope[i * _frequencies + j] = j % 3 == 1 ? h : j % 3 == 2 ? w : t;
                }
            }

            using var tokens = new Tensor<int>(new TensorShape(1, length), ids);
            using var attention = new Tensor<int>(new TensorShape(1, past + length), Enumerable.Repeat(1, past + length).ToArray());
            using var positionIds = new Tensor<int>(new TensorShape(1, length), positions);
            using var cachePosition = new Tensor<int>(new TensorShape(length), positions);
            using var rotary = new Tensor<float>(new TensorShape(1, length, _frequencies), rope);
            using var mask = new Tensor<float>(new TensorShape(1, length, 1), tokenWeights);
            using var embeddings = new Tensor<float>(new TensorShape(1, length, hidden), inputRows);
            _decoder.SetInput("input_ids", tokens);
            _decoder.SetInput("attention_mask", attention);
            _decoder.SetInput("position_ids", positionIds);
            _decoder.SetInput("cache_position", cachePosition);
            _decoder.SetInput("rotary_positions", rotary);
            _decoder.SetInput("token_mask", mask);
            _decoder.SetInput("image_embeddings", embeddings);
            for (int i = 0; i < cache.NumLayers; i++) {
                var (key, value) = cache[i];
                _decoder.SetInput(cache.IsLinearAttention(i) ? $"past_conv.{i}" : $"past_key_values.{i}.key", key);
                _decoder.SetInput(cache.IsLinearAttention(i) ? $"past_recurrent.{i}" : $"past_key_values.{i}.value", value);
            }
            _decoder.Schedule();
            for (int i = 0; i < cache.NumLayers; i++) {
                cache.Take(i, _decoder.TakeOutput(1 + 2 * i), _decoder.TakeOutput(2 + 2 * i));
            }
            using var logits = ((Tensor<float>)_decoder.PeekOutput("logits")).ReadbackAndClone();
            float[] scores = logits.DownloadToArray();
            int best = 0;
            for (int i = 1; i < scores.Length; i++) {
                if (scores[i] > scores[best]) best = i;
            }
            return best;
        }

        private static Tensor<float> Preprocess(Texture2D image) {
            const int size = VisionPsy2Encoder.ImageSize;
            int width = image.width, height = image.height;
            float scale = (float)size / Math.Max(width, height);
            float left = (size - width * scale) * 0.5f;
            float top = (size - height * scale) * 0.5f;
            Color32[] pixels = image.GetPixels32();
            var values = new float[size * size * 3];
            for (int y = 0; y < size; y++) {
                for (int x = 0; x < size; x++) {
                    float sx = (x + 0.5f - left) / scale - 0.5f;
                    float sy = (y + 0.5f - top) / scale - 0.5f;
                    Color c = Color.white;
                    if (sx >= -0.5f && sx < width - 0.5f && sy >= -0.5f && sy < height - 0.5f) {
                        sx = Mathf.Clamp(sx, 0, width - 1);
                        sy = Mathf.Clamp(sy, 0, height - 1);
                        int x0 = (int)sx, x1 = Math.Min(x0 + 1, width - 1);
                        int y0 = (height - 1 - (int)sy) * width, y1 = Math.Max(0, y0 - width);
                        var a = Color.Lerp(pixels[y0 + x0], pixels[y0 + x1], sx - x0);
                        var b = Color.Lerp(pixels[y1 + x0], pixels[y1 + x1], sx - x0);
                        c = Color.Lerp(a, b, sy - (int)sy);
                        c = Color.Lerp(Color.white, c, c.a);
                    }
                    int i = y * size + x;
                    values[i] = 2 * c.r - 1;
                    values[size * size + i] = 2 * c.g - 1;
                    values[2 * size * size + i] = 2 * c.b - 1;
                }
            }
            return new Tensor<float>(new TensorShape(1, 3, size, size), values);
        }

        public void Dispose() {
            _encoder.Dispose();
            _decoder.Dispose();
        }
    }
}
