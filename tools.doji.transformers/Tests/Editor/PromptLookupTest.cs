using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// The draft of prompt lookup decoding (<see cref="PreTrainedModel.PromptLookupCandidates"/>), as transformers'
    /// <c>PromptLookupCandidateGenerator.get_candidates</c> computes it.
    /// </summary>
    public class PromptLookupTest {

        [Test]
        public void Candidates_FollowTheFirstEarlierMatchOfTheLastNgram() {
            int[] ids = { 5, 6, 7, 8, 9, 5, 6 };
            Assert.That(PreTrainedModel.PromptLookupCandidates(ids, 2, 3), Is.EqualTo(new[] { 7, 8, 9 }));
        }

        [Test]
        public void Candidates_StopAtTheEndOfTheSequence() {
            int[] ids = { 5, 6, 7, 5, 6 };
            Assert.That(PreTrainedModel.PromptLookupCandidates(ids, 2, 10), Is.EqualTo(new[] { 7, 5, 6 }));
        }

        [Test]
        public void Candidates_FallBackToShorterNgrams() {
            int[] ids = { 1, 6, 7, 8, 2, 6 };
            Assert.That(PreTrainedModel.PromptLookupCandidates(ids, 2, 2), Is.EqualTo(new[] { 7, 8 }));
        }

        [Test]
        public void Candidates_AreEmptyWithoutAMatch() {
            int[] ids = { 1, 2, 3, 4 };
            Assert.That(PreTrainedModel.PromptLookupCandidates(ids, 2, 5), Is.Empty);
            Assert.That(PreTrainedModel.PromptLookupCandidates(new[] { 1 }, 2, 5), Is.Empty);
        }

        [Test]
        public void Candidates_AreEmptyForNoTokens() {
            int[] ids = { 5, 6, 5, 6 };
            Assert.That(PreTrainedModel.PromptLookupCandidates(ids, 2, 0), Is.Empty);
        }
    }
}
