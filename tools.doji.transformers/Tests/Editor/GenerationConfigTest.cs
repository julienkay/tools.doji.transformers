using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// <see cref="GenerationConfig.WithDefaultsFrom"/>: the fallback of transformers' <c>generate</c> from a passed
    /// <c>generation_config</c> to the model's.
    /// </summary>
    public class GenerationConfigTest {

        private static GenerationConfig Model() => new() {
            EosTokenId = new[] { 2, 7 },
            BosTokenId = 1,
            DoSample = true,
            Temperature = 0.6f,
            TopP = 0.95f,
            RepetitionPenalty = 1.1f,
        };

        [Test]
        public void WithDefaultsFrom_FillsTheFieldsAtTheirDefault() {
            var config = new GenerationConfig { MaxNewTokens = 5 }.WithDefaultsFrom(Model());
            Assert.That(config.MaxNewTokens, Is.EqualTo(5));
            Assert.That(config.EosTokenId, Is.EqualTo(new[] { 2, 7 }));
            Assert.That(config.BosTokenId, Is.EqualTo(1));
            Assert.That(config.DoSample, Is.True);
            Assert.That(config.Temperature, Is.EqualTo(0.6f));
            Assert.That(config.TopP, Is.EqualTo(0.95f));
            Assert.That(config.RepetitionPenalty, Is.EqualTo(1.1f));
            Assert.That(config.TopK, Is.EqualTo(50));
        }

        [Test]
        public void WithDefaultsFrom_KeepsTheFieldsThatAreSet() {
            var passed = new GenerationConfig { EosTokenId = new[] { 9 }, Temperature = 0.2f, RepetitionPenalty = 1.3f };
            var config = passed.WithDefaultsFrom(Model());
            Assert.That(config.EosTokenId, Is.EqualTo(new[] { 9 }));
            Assert.That(config.Temperature, Is.EqualTo(0.2f));
            Assert.That(config.RepetitionPenalty, Is.EqualTo(1.3f));
            Assert.That(passed.DoSample, Is.False, "the passed config is not changed");
        }

        [Test]
        public void WithDefaultsFrom_CopiesTheIds() {
            var model = Model();
            var config = new GenerationConfig().WithDefaultsFrom(model);
            config.EosTokenId[0] = 3;
            Assert.That(model.EosTokenId, Is.EqualTo(new[] { 2, 7 }));
        }

        [Test]
        public void PrefillChunkSize_ReadsTheJson_AndNullRunsThePromptAtOnce() {
            Assert.That(new GenerationConfig().PrefillChunkSize, Is.EqualTo(GenerationConfig.DefaultPrefillChunkSize));
            Assert.That(GenerationConfig.Deserialize("{\"prefill_chunk_size\": 64}").PrefillChunkSize, Is.EqualTo(64));
            var whole = new GenerationConfig { PrefillChunkSize = null }.WithDefaultsFrom(Model());
            Assert.That(whole.PrefillChunkSize, Is.Null);
        }

        [Test]
        public void WithDefaultsFrom_Null_IsACopy() {
            var passed = new GenerationConfig { MaxNewTokens = 5 };
            var config = passed.WithDefaultsFrom(null);
            Assert.That(config, Is.Not.SameAs(passed));
            Assert.That(config.MaxNewTokens, Is.EqualTo(5));
            Assert.That(config.EosTokenId, Is.Null);
        }
    }
}
