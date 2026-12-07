using System.IO;
using Doji.Gguf;
using NUnit.Framework;

namespace Doji.AI.Transformers.Editor.Tests {

    public class Qwen3_5GgufConfigTest {

        [TestCase(true)]
        [TestCase(false)]
        public void Config_UsesExplicitAttentionLayoutWhenPresent(bool explicitLayout) {
            string path = Path.GetTempFileName();
            try {
                using (var stream = File.OpenWrite(path))
                using (var writer = new BinaryWriter(stream)) {
                    void WriteString(string value) {
                        byte[] bytes = System.Text.Encoding.UTF8.GetBytes(value);
                        writer.Write((ulong)bytes.Length);
                        writer.Write(bytes);
                    }
                    void WriteInt(string name, uint value) {
                        WriteString("qwen35." + name);
                        writer.Write((uint)GgufValueType.UInt32);
                        writer.Write(value);
                    }

                    writer.Write(0x46554747u); // GGUF
                    writer.Write(3u);
                    writer.Write(1ul); // tensor count
                    writer.Write(explicitLayout ? 14ul : 13ul);
                    WriteInt("block_count", 5);
                    WriteInt("nextn_predict_layers", 1);
                    WriteInt("full_attention_interval", 4);
                    WriteInt("embedding_length", 32);
                    WriteInt("attention.head_count", 4);
                    WriteInt("attention.head_count_kv", 2);
                    WriteInt("attention.key_length", 8);
                    WriteInt("context_length", 64);
                    WriteInt("ssm.conv_kernel", 4);
                    WriteInt("ssm.state_size", 8);
                    WriteInt("ssm.group_count", 2);
                    WriteInt("ssm.time_step_rank", 4);
                    WriteInt("ssm.inner_size", 32);
                    if (explicitLayout) {
                        WriteString("qwen35.attention.recurrent_layers");
                        writer.Write((uint)GgufValueType.Array);
                        writer.Write((uint)GgufValueType.Bool);
                        writer.Write(5ul);
                        foreach (bool recurrent in new[] { true, false, true, true, false }) {
                            writer.Write(recurrent);
                        }
                    }
                    // This test loads only the config. A single float stands in for the embedding matrix.
                    WriteString("token_embd.weight");
                    writer.Write(2u);
                    writer.Write(1ul);
                    writer.Write(1ul);
                    writer.Write((uint)GgufType.F32);
                    writer.Write(0ul);
                    stream.SetLength((stream.Position + 31) / 32 * 32 + sizeof(float));
                }

                var config = Qwen3_5Gguf.Config(GgufFile.Open(path));
                Assert.That(config.LayerTypes, Is.EqualTo(explicitLayout
                    ? new[] { "linear_attention", "full_attention", "linear_attention", "linear_attention" }
                    : new[] { "linear_attention", "linear_attention", "linear_attention", "full_attention" }));
            } finally {
                File.Delete(path);
            }
        }
    }
}
