using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System;
using System.Linq;
using System.Reflection;

namespace Doji.AI.Transformers {

    /// <summary>
    /// The settings of <see cref="PreTrainedModel.Generate"/>, read from a model's <c>generation_config.json</c>.
    /// Has the fields of transformers' <c>GenerationConfig</c> that this package supports, with the same defaults.
    /// </summary>
    public class GenerationConfig {

        /// <summary>The maximum length of the sequence, prompt included. <see cref="MaxNewTokens"/> overrides it.</summary>
        [JsonProperty("max_length")]
        public int MaxLength { get; set; } = 20;

        /// <summary>The maximum number of tokens to generate, not counting the prompt.</summary>
        [JsonProperty("max_new_tokens")]
        public int? MaxNewTokens { get; set; }

        /// <summary>The minimum number of tokens to generate before an end-of-sequence token may end generation.</summary>
        [JsonProperty("min_new_tokens")]
        public int? MinNewTokens { get; set; }

        /// <summary>The maximum time to generate for, in seconds.</summary>
        [JsonProperty("max_time")]
        public float? MaxTime { get; set; }

        /// <summary>Whether to sample the next token. False picks the most likely one (greedy decoding).</summary>
        [JsonProperty("do_sample")]
        public bool DoSample { get; set; }

        /// <summary>Only 1 is supported: beam search is not.</summary>
        [JsonProperty("num_beams")]
        public int NumBeams { get; set; } = 1;

        [JsonProperty("use_cache")]
        public bool UseCache { get; set; } = true;

        /// <summary>
        /// The cache of generation: null or <c>"dynamic"</c> for a <see cref="DynamicCache"/>, <c>"static"</c> for a
        /// <see cref="StaticCache"/>, which writes each step in place instead of copying the cache. A static cache
        /// needs a model with <see cref="PreTrainedModel.SupportsStaticCache"/>.
        /// </summary>
        [JsonProperty("cache_implementation")]
        public string CacheImplementation { get; set; }

        /// <summary>
        /// The number of positions of a static cache, if more than <c>max_length - 1</c>, the length of one
        /// generation. Each step of a static cache reads all its positions.
        /// </summary>
        [JsonProperty("max_cache_len")]
        public int? MaxCacheLen { get; set; }

        /// <summary>The default of <see cref="PrefillChunkSize"/>.</summary>
        public const int DefaultPrefillChunkSize = 256;

        /// <summary>
        /// The most tokens of the prompt that one run of the model reads, 256 by default. A longer prompt runs in
        /// chunks, as transformers' chunked prefill, so the activations of one run stay small. Larger chunks can be
        /// faster and take more memory. Null runs the whole prompt at once. The default of transformers is null.
        /// </summary>
        [JsonProperty("prefill_chunk_size")]
        public int? PrefillChunkSize { get; set; } = DefaultPrefillChunkSize;

        /// <summary>
        /// The number of draft tokens of prompt lookup decoding, as in transformers: each step looks up the last
        /// tokens earlier in the sequence, takes the tokens that followed them as a draft, and checks the draft in one
        /// run of the model. Null turns it off. Greedy decoding only, with a <see cref="StaticCache"/> of a model
        /// that can output the logits of all positions of a run (the models of <c>FromGguf</c> without linear
        /// attention layers). The tokens are those of greedy decoding without it.
        /// </summary>
        [JsonProperty("prompt_lookup_num_tokens")]
        public int? PromptLookupNumTokens { get; set; }

        /// <summary>
        /// The longest n-gram that prompt lookup decoding looks up (<see cref="PromptLookupNumTokens"/>). Null uses 2,
        /// the default of transformers.
        /// </summary>
        [JsonProperty("max_matching_ngram_size")]
        public int? MaxMatchingNgramSize { get; set; }

        [JsonProperty("temperature")]
        public float Temperature { get; set; } = 1f;

        [JsonProperty("top_k")]
        public int TopK { get; set; } = 50;

        [JsonProperty("top_p")]
        public float TopP { get; set; } = 1f;

        [JsonProperty("min_p")]
        public float? MinP { get; set; }

        [JsonProperty("repetition_penalty")]
        public float RepetitionPenalty { get; set; } = 1f;

        [JsonProperty("bos_token_id")]
        public int? BosTokenId { get; set; }

        /// <summary>The tokens that end generation. The json may have one id or a list.</summary>
        [JsonProperty("eos_token_id")]
        [JsonConverter(typeof(IdsConverter))]
        public int[] EosTokenId { get; set; }

        [JsonProperty("pad_token_id")]
        public int? PadTokenId { get; set; }

        public static GenerationConfig Deserialize(string json) {
            return JsonConvert.DeserializeObject<GenerationConfig>(json);
        }

        /// <summary>
        /// The generation config of a model without <c>generation_config.json</c>, from its <c>config.json</c>, as
        /// transformers' <c>GenerationConfig.from_model_config</c>: the fields of the config, and the fields that are
        /// still at their default from the text config of a model with a vision tower (for example the end-of-sequence
        /// token of Qwen3.5).
        /// </summary>
        public static GenerationConfig FromModelConfig(string configJson) {
            var config = JObject.Parse(configJson);
            var generationConfig = config.ToObject<GenerationConfig>();
            if (config["text_config"] is not JObject text) {
                return generationConfig;
            }
            var fromText = text.ToObject<GenerationConfig>();
            foreach (var (property, name) in Properties) {
                if (text.ContainsKey(name) && IsDefault(property, generationConfig)) {
                    property.SetValue(generationConfig, property.GetValue(fromText));
                }
            }
            return generationConfig;
        }

        /// <summary>
        /// A copy of this config in which each field that still has its default value takes the value of
        /// <paramref name="modelConfig"/>, as transformers' <c>generate</c> does with a <c>generation_config</c>
        /// argument. For example, a config that sets only <see cref="MaxNewTokens"/> gets the end-of-sequence token
        /// and the sampling settings of the model. A field set to its default value explicitly also takes the value
        /// of the model, because the two cannot be told apart.
        /// </summary>
        public GenerationConfig WithDefaultsFrom(GenerationConfig modelConfig) {
            var result = Clone();
            if (modelConfig == null || ReferenceEquals(modelConfig, this)) {
                return result;
            }
            foreach (var (property, _) in Properties) {
                if (IsDefault(property, result) && !IsDefault(property, modelConfig)) {
                    property.SetValue(result, Copy(property.GetValue(modelConfig)));
                }
            }
            return result;
        }

        private static readonly GenerationConfig Defaults = new();

        private static readonly (PropertyInfo property, string name)[] Properties = typeof(GenerationConfig).GetProperties()
            .Select(p => (p, p.GetCustomAttribute<JsonPropertyAttribute>()?.PropertyName))
            .Where(p => p.Item2 != null)
            .ToArray();

        private static bool IsDefault(PropertyInfo property, GenerationConfig config) {
            return JToken.DeepEquals(ToToken(property.GetValue(config)), ToToken(property.GetValue(Defaults)));
        }

        private static JToken ToToken(object value) => value == null ? JValue.CreateNull() : JToken.FromObject(value);

        private static object Copy(object value) => value is int[] ids ? ids.Clone() : value;

        public GenerationConfig Clone() {
            var clone = (GenerationConfig)MemberwiseClone();
            clone.EosTokenId = (int[])EosTokenId?.Clone();
            return clone;
        }

        /// <summary>
        /// Reads one id or a list of ids.
        /// </summary>
        private class IdsConverter : JsonConverter<int[]> {
            public override int[] ReadJson(JsonReader reader, Type objectType, int[] existingValue, bool hasExistingValue, JsonSerializer serializer) {
                JToken token = JToken.Load(reader);
                return token.Type switch {
                    JTokenType.Null => null,
                    JTokenType.Array => token.Select(t => (int)t).ToArray(),
                    _ => new[] { (int)token },
                };
            }

            public override void WriteJson(JsonWriter writer, int[] value, JsonSerializer serializer) {
                serializer.Serialize(writer, value);
            }
        }
    }
}
