using System.IO;
using Doji.Gguf;

namespace Doji.AI.Transformers {

    /// <summary>
    /// The metadata of a GGUF file that says whether this package can generate text with it.
    /// </summary>
    /// <remarks>
    /// <see cref="GgufFile.Open"/> reads the whole vocabulary and the tensor table, which is too slow for each file of a
    /// model list. This reads only up to the last key it needs. llama.cpp writes these keys before the vocabulary, so
    /// that is a few kilobytes.
    /// </remarks>
    internal readonly struct GgufHeader {

        private const uint Magic = 0x46554747; // "GGUF"

        /// <summary><c>general.architecture</c>, or null.</summary>
        public readonly string Architecture;

        /// <summary><c>tokenizer.ggml.model</c>, or null.</summary>
        public readonly string TokenizerModel;

        /// <summary><c>tokenizer.ggml.pre</c>, or null.</summary>
        public readonly string PreTokenizer;

        /// <summary>The number of tensors. 0 for a file that holds only a vocabulary.</summary>
        public readonly ulong TensorCount;

        private GgufHeader(string architecture, string tokenizerModel, string preTokenizer, ulong tensorCount) {
            Architecture = architecture;
            TokenizerModel = tokenizerModel;
            PreTokenizer = preTokenizer;
            TensorCount = tensorCount;
        }

        /// <exception cref="IOException">The file is missing, or ends inside the header.</exception>
        /// <exception cref="InvalidDataException">The file is not a GGUF file of version 2 or 3.</exception>
        public static GgufHeader Read(string path) {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            using var reader = new BinaryReader(stream);
            if (reader.ReadUInt32() != Magic || reader.ReadUInt32() is < 2 or > 3) {
                throw new InvalidDataException($"{path} is not a GGUF file of version 2 or 3.");
            }
            ulong tensorCount = reader.ReadUInt64(), keyCount = reader.ReadUInt64();
            string architecture = null, model = null, pre = null;
            for (ulong i = 0; i < keyCount && (architecture == null || model == null || pre == null); i++) {
                string key = ReadString(reader);
                var type = (GgufValueType)reader.ReadUInt32();
                switch (key) {
                    case "general.architecture" when type == GgufValueType.String: architecture = ReadString(reader); break;
                    case "tokenizer.ggml.model" when type == GgufValueType.String: model = ReadString(reader); break;
                    case "tokenizer.ggml.pre" when type == GgufValueType.String: pre = ReadString(reader); break;
                    default: Skip(reader, type); break;
                }
            }
            return new GgufHeader(architecture, model, pre, tensorCount);
        }

        private static string ReadString(BinaryReader reader) {
            return System.Text.Encoding.UTF8.GetString(reader.ReadBytes((int)CheckLength(reader, reader.ReadUInt64(), 1)));
        }

        private static void Skip(BinaryReader reader, GgufValueType type) {
            if (type == GgufValueType.String) {
                Advance(reader, reader.ReadUInt64(), 1);
            } else if (type == GgufValueType.Array) {
                var itemType = (GgufValueType)reader.ReadUInt32();
                ulong count = reader.ReadUInt64();
                if (itemType is GgufValueType.String or GgufValueType.Array) {
                    for (ulong i = 0; i < count; i++) {
                        Skip(reader, itemType);
                    }
                } else {
                    Advance(reader, count, Size(itemType));
                }
            } else {
                Advance(reader, 1, Size(type));
            }
        }

        private static void Advance(BinaryReader reader, ulong count, uint size) {
            reader.BaseStream.Seek(CheckLength(reader, count, size), SeekOrigin.Current);
        }

        /// <summary>The size of <paramref name="count"/> values, which the rest of the file must hold.</summary>
        private static long CheckLength(BinaryReader reader, ulong count, uint size) {
            ulong remaining = (ulong)(reader.BaseStream.Length - reader.BaseStream.Position);
            return count <= remaining / size ? (long)(count * size) : throw new EndOfStreamException("The GGUF header ends after the end of the file.");
        }

        private static uint Size(GgufValueType type) => type switch {
            GgufValueType.UInt8 or GgufValueType.Int8 or GgufValueType.Bool => 1,
            GgufValueType.UInt16 or GgufValueType.Int16 => 2,
            GgufValueType.UInt32 or GgufValueType.Int32 or GgufValueType.Float32 => 4,
            GgufValueType.UInt64 or GgufValueType.Int64 or GgufValueType.Float64 => 8,
            _ => throw new InvalidDataException($"Unknown GGUF value type {(uint)type}."),
        };
    }
}
