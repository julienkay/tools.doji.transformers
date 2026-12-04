using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;

[assembly: InternalsVisibleTo("Doji.Transformers.Editor")]
[assembly: InternalsVisibleTo("Doji.Transformers.Samples.TextGeneration")]

namespace Doji.AI.Transformers.Chat {

    /// <summary>Chooses a reply limit and interprets completion for the local chat surfaces.</summary>
    internal static class ChatTurnPolicy {
        private const int DefaultMaxNewTokens = 1024;

        internal static GenerationConfig CreateConfig(PreTrainedModel model, int promptLength, int preferredMaxNewTokens = 0) {
            var config = model.GenerationConfig.Clone();
            int? contextLength = GetContextLength(model);
            int remaining = contextLength.HasValue ? Math.Max(0, contextLength.Value - promptLength) : int.MaxValue;
            bool useContext = model is MiniCPM5MoeForCausalLM && contextLength.HasValue;
            int budget = preferredMaxNewTokens > 0
                ? preferredMaxNewTokens : Math.Max(1, config.MaxNewTokens.GetValueOrDefault(DefaultMaxNewTokens));
            config.MaxNewTokens = useContext ? remaining : Math.Min(budget, remaining);
            // Grow MiniCPM's cache only as it needs space, instead of reserving its whole context.
            config.CacheImplementation = useContext || !model.SupportsStaticCache ? "dynamic" : "static";
            return config;
        }

        internal const string ContextLimitNotice = "Context limit reached. Start a new chat for more room.";

        internal static string GetStopNotice(PreTrainedModel model, GenerationConfig config, int promptLength,
            IReadOnlyList<int> output) {
            if (output.Count > promptLength && config.EosTokenId?.Contains(output[^1]) == true) {
                return "";
            }
            if (output.Count >= GetContextLength(model).GetValueOrDefault(int.MaxValue)) {
                return ContextLimitNotice;
            }
            if (output.Count - promptLength >= config.MaxNewTokens.GetValueOrDefault(int.MaxValue)) {
                return "Reply reached its output limit.";
            }
            return config.MaxTime.HasValue ? "Reply reached its time limit." : "";
        }

        private static int? GetContextLength(PreTrainedModel model) {
            int? length = model.Config.GetTextConfig().MaxPositionEmbeddings;
            return length > 0 ? length : null;
        }
    }
}
