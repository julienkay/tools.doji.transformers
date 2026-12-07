# Transformers

A Unity port of Hugging Face [Transformers](https://github.com/huggingface/transformers) for on-device text generation. Load a pretrained language model, format messages with its chat template, and stream replies into a Unity app using Unity Inference Engine.

[OpenUPM](https://openupm.com/packages/tools.doji.transformers/) · [Documentation](https://docs.doji-tech.com/tools.doji.transformers/) · [Changelog](tools.doji.transformers/CHANGELOG.md) · [Discussion](https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701) · [More packages](https://www.doji-tech.com/)

## Supported models

Run SmolLM2, Llama, Phi-3, Qwen2, Qwen3, and Qwen3.5 with support for Sentis, ONNX, and GGUF model files. See [Loading models](docs/manual/loading-models.md) for compatible files and how to open them from Hugging Face or disk.

## Get started

Requires **Unity 6.3 (6000.3) or newer**. The package uses Unity Inference Engine 2.6.1.

1. In **Edit > Project Settings > Package Manager**, add OpenUPM as a scoped registry.
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Management > Package Manager**, select **My Registries** and install **Transformers** (`tools.doji.transformers`). With the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html), run `openupm add tools.doji.transformers`.
3. From the package's **Samples** tab, import **Text Generation Sample**. Open the `TextGenerationSample` scene, enter Play Mode, and select **SmolLM2-135M-Instruct** for a first chat.

[AI Model Hub](https://docs.doji-tech.com/tools.doji.model-hub/) downloads the model files from Hugging Face on first use in the Editor. See [how models are included in player builds](docs/manual/loading-models.md#include-a-model-in-a-build).

To try image prompts, import **Vision Language Sample** from the same **Samples** tab. Open `VisionLanguageSample`, enter Play Mode, and select **Load VisionPsy2-490M**. Approve the AI Model Hub download if prompted. Try an example or attach a PNG or JPEG, then send a prompt with the arrow button. Each message can carry one image, which the sample fits into a 256 × 256 input without cropping. The chat displays previous exchanges, and each prompt runs independently.

## Generate text from C#

Save this as `GenerateReply.cs`, attach it to a GameObject, and enter Play Mode. The reply streams into the Unity Console.

```csharp
using System.Linq;
using Doji.AI.Transformers;
using UnityEngine;

public sealed class GenerateReply : MonoBehaviour
{
    private async void Start()
    {
        const string repo = "julienkay/SmolLM2-135M-Instruct-sentis-float16";
        var tokenizer = await AutoTokenizer.FromPretrainedAsync(repo);
        using var model = await AutoModelForCausalLM.FromPretrainedAsync(repo);

        var messages = new[] { ChatMessage.User("What is the capital of France?") };
        string prompt = tokenizer.ApplyChatTemplate(messages, addGenerationPrompt: true);
        int[] inputIds = tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();
        var streamer = new TextStreamer(tokenizer, text => Debug.Log(text), skipPrompt: true);
        await model.GenerateAsync(inputIds, new GenerationConfig { MaxNewTokens = 64 }, streamer);
    }
}
```

See [Generating text](docs/manual/generating-text.md) for chat history, generation settings, and reusing a cache across chat turns. The [scripting API](https://docs.doji-tech.com/tools.doji.transformers/api/) documents the C# classes and methods.

## Performance

Generation uses GPU compute by default. These measurements show greedy decoding of GGUF files on an RTX 3060 12 GB after a short chat prompt.

| Model | Tokens/s | GPU memory |
|---|--:|--:|
| Llama 3.2 1B Q8_0 | 149 | 1.2 GB |
| Qwen3 8B Q8_0 | 35.8 | 8.8 GB |
| Qwen3 14B IQ4_XS | 33.1 | 8.1 GB |
| Qwen3 32B IQ2_XXS | 14.4 | 9.3 GB |

<sub>Unity 6000.6.4f1, Direct3D 12, `BackendType.GPUCompute`. Tokens/s: December 7, 2026, `GenerateAsync`, 64 tokens after the first, the middle of four runs (Llama: 143–155 tokens/s, the others within 2 %). GPU memory: November 2026 (Llama: December 2026), the peak above idle. See the [performance guide](docs/manual/performance.md) for loading, prompt processing, and GPU memory.</sub>

## Development

- [`tools.doji.transformers/`](tools.doji.transformers) contains the UPM package, including runtime code, Editor tooling, samples, and tests.
- [`tools/`](tools) contains Python scripts for exporting models and generating reference data.
- [`docs/`](docs) contains the public manual. [`internal-docs/`](internal-docs) contains maintainer design notes.

Run the companion project's **EditMode** tests from **Window > General > Test Runner**. They compare tiny models and tokenizers with Hugging Face Transformers and ONNX Runtime. The model fixtures come from AI Model Hub.

[Diffusers](https://github.com/julienkay/tools.doji.diffusers) uses this package's tokenizers and text encoders.

## Acknowledgements

- [Hugging Face Transformers](https://github.com/huggingface/transformers), whose API and models this package follows, and [@huggingface/jinja](https://github.com/huggingface/huggingface.js) and [Jinja](https://github.com/pallets/jinja) for the chat templates.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF format.
- The model authors: [Hugging Face](https://huggingface.co/HuggingFaceTB) for SmolLM2, the [Qwen team](https://huggingface.co/Qwen), [Microsoft](https://huggingface.co/microsoft) for Phi-3 and [Meta](https://huggingface.co/meta-llama) for Llama.

See the [MIT license](LICENSE) and [Third Party Notices](tools.doji.transformers/Third%20Party%20Notices.md).

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
