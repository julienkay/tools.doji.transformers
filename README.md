# Transformers

A Unity port of Hugging Face [transformers](https://github.com/huggingface/transformers). Run language models on-device with Unity Inference Engine, from ONNX exports or the GGUF files of llama.cpp.

[OpenUPM](https://openupm.com/packages/tools.doji.transformers/) · [Documentation](https://docs.doji-tech.com/tools.doji.transformers/) · [Changelog](tools.doji.transformers/CHANGELOG.md) · [Discussion](https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701) · [More packages](https://www.doji-tech.com/)

## Installation

<details>
<summary>Install from OpenUPM</summary>

1. In **Edit > Project Settings > Package Manager**, add a scoped registry:
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Manager**, open **My Registries** and install **Transformers**.

Or, with the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html): `openupm add tools.doji.transformers`

</details>

## Usage

```csharp
using Doji.AI.Transformers;
using UnityEngine;

const string repo = "julienkay/SmolLM2-135M-Instruct-sentis-float16";
var tokenizer = await AutoTokenizer.FromPretrainedAsync(repo);
var model = await AutoModelForCausalLM.FromPretrainedAsync(repo);

string prompt = tokenizer.ApplyChatTemplate(new[] { ChatMessage.User("What is the capital of France?") }, addGenerationPrompt: true);
int[] inputIds = tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();
var streamer = new TextStreamer(tokenizer, text => Debug.Log(text), skipPrompt: true);
await model.GenerateAsync(inputIds, new GenerationConfig { MaxNewTokens = 64 }, streamer);
```

[AI Model Hub](https://github.com/julienkay/tools.doji.model-hub) downloads the model from the Hugging Face Hub the first time. To try it in a scene, import the **Text Generation Sample** from the Package Manager. Importing the sample adds its model list to the project’s AI Model Hub dependencies. You can dismiss Model Hub’s setup prompt and choose a model in Play Mode to set up just that model. To add your own model, put a local GGUF path or a repository from your project’s AI Model Hub manifest in the scene’s **Models** list.

Open **Window > AI > Text Generation** to chat in the Editor. Choose a local GGUF file or a model declared in your project’s AI Model Hub manifest.

## GGUF files

```csharp
const string repo = "ggml-org/Qwen3.5-0.8B-GGUF", file = "Qwen3.5-0.8B-Q8_0.gguf";
var model = await AutoModelForCausalLM.FromPretrainedAsync(repo, ggufFile: file);
var tokenizer = await AutoTokenizer.FromPretrainedAsync(repo, ggufFile: file);
```

GGUF files of Llama, Qwen2, Qwen3, Qwen3.5, Phi-3 and MiniCPM5 MoE load as they are. Quantized weights stay quantized on the GPU, and the tokenizer and chat template come from the same file. `CacheImplementation = "static"` keeps decoding fast in long contexts, as `cache_implementation` does in transformers.

[Diffusers](https://github.com/julienkay/tools.doji.diffusers) encodes its prompts with the text encoders and tokenizers of this package.

## Performance

For example, greedy decoding of GGUF files on an RTX 3060 12 GB, after a short chat prompt:

| Model | Tokens/s | GPU memory |
|---|--:|--:|
| Qwen3 8B Q8_0 | 27.0 | 8.8 GB |
| Qwen3 14B IQ4_XS | 13.9 | 8.1 GB |
| Qwen3 32B IQ2_XXS | 6.4 | 9.3 GB |

<sub>Unity 6000.6.4f1, Direct3D 12, `BackendType.GPUCompute`, November 2026. GPU memory is the peak above idle. [More measurements](docs/manual/performance.md) cover smaller models, long prompts and frame pacing.</sub>

## Development

Open `projects/Transformers` in Unity. Its EditMode tests compare the models and tokenizers with transformers on tiny models. The scripts in `tools/` export models and make the reference data.

## Acknowledgements

- [Hugging Face transformers](https://github.com/huggingface/transformers), whose API and models this package follows, and [@huggingface/jinja](https://github.com/huggingface/huggingface.js) and [Jinja](https://github.com/pallets/jinja) for the chat templates. See [Third Party Notices](tools.doji.transformers/Third%20Party%20Notices.md).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF format.
- The model authors: [Hugging Face](https://huggingface.co/HuggingFaceTB) for SmolLM2, the [Qwen team](https://huggingface.co/Qwen), [Microsoft](https://huggingface.co/microsoft) for Phi-3 and [Meta](https://huggingface.co/meta-llama) for Llama.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
