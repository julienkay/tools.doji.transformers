using System;
using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    /// <summary>
    /// The tokenizer of a vocabulary-only GGUF file of llama.cpp (<c>models/ggml-vocab-*.gguf</c>) against the encodings
    /// of its test texts, which llama.cpp checks against transformers (<c>convert_hf_to_gguf_update.py</c>). The file, the
    /// texts (<c>.inp</c>) and the token ids (<c>.out</c>) come through AI Model Hub.
    /// </summary>
    [TestFixture(TinyModels.LlamaBpeVocab, "ggml-vocab-llama-bpe.gguf")]
    public class GgufVocabTest {

        private const string Separator = "\n__ggml_vocab_test__\n";

        private readonly string _repository, _file;
        private PreTrainedTokenizerBase _tokenizer;
        private string[] _texts;
        private int[][] _expected;

        public GgufVocabTest(string repository, string file) {
            _repository = repository;
            _file = file;
        }

        [OneTimeSetUp]
        public void Load() {
            _tokenizer = AutoTokenizer.FromPretrained(_repository, ggufFile: _file);
            var files = ModelRepository.Open(_repository);
            // As test-tokenizer-0 of llama.cpp: the texts end with a separator, and the encodings with a newline.
            string texts = SyncTask.Run(files.ReadTextAsync(_file + ".inp"));
            string encodings = SyncTask.Run(files.ReadTextAsync(_file + ".out"));
            _texts = texts.Split(new[] { Separator }, StringSplitOptions.None).SkipLast(1).ToArray();
            _expected = encodings.Split('\n').SkipLast(1)
                .Select(line => line.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray())
                .ToArray();
        }

        [Test]
        public void Files_HaveOneEncodingPerText() {
            Assert.That(_texts.Length, Is.GreaterThan(0));
            Assert.That(_expected.Length, Is.EqualTo(_texts.Length));
        }

        [Test]
        public void Encode_IsTheEncodingOfLlamaCpp() {
            var failures = new List<string>();
            for (int i = 0; i < _texts.Length; i++) {
                int[] ids = _tokenizer.Encode(_texts[i], addSpecialTokens: false).InputIds.ToArray();
                if (!ids.SequenceEqual(_expected[i])) {
                    failures.Add($"{i} '{_texts[i]}': [{string.Join(" ", ids)}], expected [{string.Join(" ", _expected[i])}]");
                }
            }
            Assert.That(failures, Is.Empty, string.Join("\n", failures));
        }

        [Test]
        public void Decode_IsTheText() {
            for (int i = 0; i < _texts.Length; i++) {
                Assert.That(_tokenizer.Decode(_expected[i]), Is.EqualTo(_texts[i]), $"text {i}");
            }
        }
    }
}
