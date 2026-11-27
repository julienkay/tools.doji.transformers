<a href="https://www.doji-tech.com/">
  <img src="https://www.doji-tech.com/assets/favicon.ico" alt="doji logo" title="Doji" align="right" height="70" />
</a>

# Transformers
A Unity package to run pretrained transformer models with Unity Inference Engine

[OpenUPM] · [Documentation (coming soon)] · [Feedback/Questions]

## About

This is essentially a C# port of Hugging Face’s [transformers] library.

There are two use cases for this package right now:
- It's used by the [tools.doji.diffusers] package to run Stable Diffusion models in Unity (most SD models use a CLIPTokenizer for prompting, newer pipelines require additional ones like T5Tokenizer)
- To run small LLMs like [SmolLM2](https://huggingface.co/julienkay/SmolLM2-135M-Instruct-sentis-float16) in Unity

### Installation

<details>
  <summary> via OpenUPM </summary>
  
 1. In `Edit -> Project Settings -> Package Manager`, add a new scoped registry:

        Name: Doji
        URL: https://package.openupm.com
        Scope(s): com.doji
 
  4. In the Package Manager install `tools.doji.transformers` either by name or select it in the list under `Package Manager -> My Registries`

</details>

### Usage

Models come through [AI Model Hub] (`tools.doji.model-hub`). List them in the project's AI Model Hub manifest (`Project Settings > Doji > AI > AI Model Hub`).

```csharp
using Doji.AI.Transformers;

var tokenizer = await AutoTokenizer.FromPretrainedAsync("julienkay/SmolLM2-135M-Instruct-sentis-float16");
var model = await AutoModelForCausalLM.FromPretrainedAsync("julienkay/SmolLM2-135M-Instruct-sentis-float16");

string prompt = tokenizer.ApplyChatTemplate(new[] { ChatMessage.User("What is the capital of France?") }, addGenerationPrompt: true);
int[] inputIds = tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();
var streamer = new TextStreamer(tokenizer, text => Debug.Log(text), skipPrompt: true);
int[] outputIds = await model.GenerateAsync(inputIds, new GenerationConfig { MaxNewTokens = 64 }, streamer);
```

To try it, import the **Text Generation Sample** from the Package Manager and open its scene. The sample lists its model in a Model Hub manifest asset, so Model Hub downloads the model after the import.

`FromPretrained` and `Generate` (without `Async`) run without waiting. They work in the Editor and for bundled or already downloaded models on Windows, macOS, Linux and iOS.

The models are plain ONNX exports with the input and output names of optimum (`input_ids`, `attention_mask`, `position_ids`, `past_key_values.*`). `tools/causal_lm/make_models.py` exports a transformers model this way.

#### GGUF files

`AutoModelForCausalLM.FromGguf` loads a model from a GGUF file of llama.cpp, for example one of [ggml-org/Qwen3.5-0.8B-GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF). Supported architectures: `llama` (for example SmolLM2), `qwen2` (Qwen2 and Qwen2.5), `qwen3`, `phi3` (Phi-3, also the long-context models with LongRoPE) and `qwen35` (Qwen3.5). Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, K-quant (Q2_K to Q6_K), IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, TQ1_0 and TQ2_0 weights stay quantized on the GPU, which covers the Q8_0, Q4_0, Q4_K_M, Q2_K to Q6_K, IQ1_S to IQ4_XS, MXFP4, TQ1_0 and TQ2_0 files. F32 tensors stay float32, other types become float16, which the layers read without a cast to float32. `AutoTokenizer.FromGguf` loads the tokenizer and the chat template from the metadata of the same file: byte-level BPE tokenizers with the pre-tokenizers `qwen35`, `qwen2`, `smollm` and `llama-bpe` (Llama 3), and sentencepiece BPE tokenizers.

```csharp
var model = AutoModelForCausalLM.FromGguf("Models/Qwen3.5-0.8B-Q8_0.gguf");
var tokenizer = AutoTokenizer.FromGguf("Models/Qwen3.5-0.8B-Q8_0.gguf");
```

AI Model Hub delivers GGUF files too. List the repository and the file in the manifest, and pass the file as `ggufFile`, as `gguf_file` in transformers:

```csharp
var model = await AutoModelForCausalLM.FromPretrainedAsync("ggml-org/Qwen3.5-0.8B-GGUF", ggufFile: "Qwen3.5-0.8B-Q8_0.gguf");
var tokenizer = await AutoTokenizer.FromPretrainedAsync("ggml-org/Qwen3.5-0.8B-GGUF", ggufFile: "Qwen3.5-0.8B-Q8_0.gguf");
```

The text generation sample lists GGUF files of Qwen3.5, Qwen3, Qwen2.5, Llama 3.2 and Phi-3.5 as optional models.

#### KV cache and long prompts

As in transformers, `cache_implementation` picks the KV cache of generation. The default `DynamicCache` grows with each token, so each step copies the keys and values. A `StaticCache` has a fixed length and writes each step in place, so steps stay fast in a long context. The models of `FromGguf`, and the ONNX and `.sentis` exports of this package, support it (`PreTrainedModel.SupportsStaticCache`):

```csharp
var config = new GenerationConfig { MaxNewTokens = 256, CacheImplementation = "static" };
int[] outputIds = await model.GenerateAsync(inputIds, config, streamer);
```

The static cache of `Generate` holds `max_length - 1` positions (prompt and new tokens), or `MaxCacheLen` if that is more. Each step attends over all positions, so a cache much longer than the text makes steps slower. For your own loop, create one with `model.CreateStaticCache(maxCacheLen)` and pass it to `Forward`.

Generation reads a long prompt in chunks of `GenerationConfig.PrefillChunkSize` tokens (256 by default), so the activations of the prompt do not all need GPU memory at once. Set it to null to read the prompt in one run, as transformers does by default. `Forward` reads its tokens in one run, unless you pass a `prefillChunkSize`.

### Performance

Rough numbers for greedy generation in Play mode with one frame after each token, as the sample runs. Each model generates 64 tokens after a short chat prompt.

| Model | Tokens/s<br>D3D12 / D3D11 | Peak VRAM<br>D3D12 / D3D11 | Peak RAM<br>D3D12 / D3D11 |
|---|---|---|---|
| [SmolLM2-135M-Instruct-sentis-float16](https://huggingface.co/julienkay/SmolLM2-135M-Instruct-sentis-float16) | 13.2 / 21.8 | 0.5 / 0.5 GB | +0.3 / +0.3 GB |
| [SmolLM2-360M-Instruct-sentis-float16](https://huggingface.co/julienkay/SmolLM2-360M-Instruct-sentis-float16) | 11.2 / 19.0 | 1.1 / 1.0 GB | +0.4 / +0.3 GB |
| [SmolLM2-1.7B-Instruct-sentis-float16](https://huggingface.co/julienkay/SmolLM2-1.7B-Instruct-sentis-float16) | 10.2 / 11.0 | 4.0 / 4.0 GB | +0.5 / +0.6 GB |
| [Phi-3-mini-4k-instruct-sentis-uint8](https://huggingface.co/julienkay/Phi-3-mini-4k-instruct-sentis-uint8) | 6.7 / 7.4 | 4.4 / 4.5 GB | +0.3 / +0.4 GB |
| [Phi-3-mini-4k-instruct-sentis-float16](https://huggingface.co/julienkay/Phi-3-mini-4k-instruct-sentis-float16) | 6.0 / 6.5 | 7.8 / 7.7 GB | +0.5 / +0.6 GB |

In a release Player (vSync on), `GenerateAsync` picks the tokens on the GPU and takes about one frame per token. 64 tokens after a short prompt, the second of two runs:

| Model | Greedy, tokens/s<br>D3D12 / D3D11 | Sampling, tokens/s<br>D3D12 / D3D11 |
|---|---|---|
| SmolLM2-135M-Instruct-sentis-float16 | 46.6 / 49.7 | 37.7 / 37.9 |
| SmolLM2-1.7B-Instruct-sentis-float16 | 16.0 / 12.1 | 14.5 / 11.3 |

Sampling uses temperature 0.7, top-k 50, top-p 0.9 and repetition penalty 1.1. The Play mode table above was measured before the sampling moved to the GPU, when each token took about 3 frames.

A small model runs several steps per frame. `PreTrainedModel.Pacing` caps the main-thread time that `GenerateAsync` spends on scheduling steps per frame (`MaxMillisecondsPerFrame`, 4 ms by default). julienkay/tiny-random-LlamaForCausalLM-onnx (2 layers), 512 greedy tokens in a release Player with vSync on:

| `MaxMillisecondsPerFrame` | D3D12 | D3D11 |
|---|---|---|
| 1 | 60 tokens/s, 16.7 ms/frame | 60 tokens/s, 16.7 ms/frame |
| 4 | 110 tokens/s, 16.7 ms/frame | 79 tokens/s, 16.7 ms/frame |
| 8 | 153 tokens/s, 16.7 ms/frame | 170 tokens/s, 16.7 ms/frame |
| 16 | 181 tokens/s, 18.2 ms/frame | 353 tokens/s, 17.5 ms/frame |

With `SpreadStepsOverFrames`, a step that takes longer than a frame goes on in the next frames. 64 greedy tokens, vSync on, mean frame time:

| Model | Default pacing<br>D3D12 / D3D11 | Spread, 4 ms<br>D3D12 / D3D11 | Spread, 8 ms<br>D3D12 / D3D11 |
|---|---|---|---|
| SmolLM2-135M-Instruct-sentis-float16 | 48 / 49 tokens/s, 21 / 20 ms/frame | 11.1 / 10.8 tokens/s, 17.0 / 16.8 ms/frame | 23.9 / 22.7 tokens/s, 17.1 / 16.9 ms/frame |
| SmolLM2-1.7B-Instruct-sentis-float16 | 15.9 / 12.0 tokens/s, 63 / 83 ms/frame | 14.6 / 11.8 tokens/s, 20.1 / 21.7 ms/frame | 15.5 / 12.1 tokens/s, 32.4 / 39.4 ms/frame |

The budget is main-thread time. SmolLM2-1.7B does much more GPU work per step than CPU work, so its parts of 8 ms carry more GPU work than a frame. Single frames take longer than the mean: with SmolLM2-1.7B, the longest frame of a run was 83 / 129 ms at 4 ms and 136 / 162 ms at 8 ms. With SmolLM2-135M, it was 106 / 42 ms at 4 ms and 68 / 34 ms at 8 ms.

Long prompts with Phi-3-mini-4k-instruct-sentis-float16, 4 new tokens after the prompt:

| Prompt | D3D12 | D3D11 |
|---|---|---|
| 1024 tokens | 3.6 tokens/s, 10.3 GB VRAM | 4.2 tokens/s, 9.4 GB VRAM |
| 2048 tokens | 2.1 tokens/s, 11.6 GB VRAM (at the limit of the GPU) | 3.0 tokens/s, 9.7 GB VRAM |
| 3072 tokens | not run: 2048 tokens already fill the GPU | 2.2 tokens/s, 10.3 GB VRAM (11.5 GB peak) |

Loading Qwen3.5-0.8B with `BackendType.GPUCompute` in a headless Editor (PlayMode test), D3D12, warm file cache, 3 runs each. Load is the time to a model ready to generate. 32 greedy tokens after a short chat prompt, the second of two runs, compared with the tokens of transformers (float32):

| Source | Load | RAM after load | VRAM after load | 32 tokens | Same tokens as transformers |
|---|---|---|---|---|---|
| `model.sentis`, float16 (`ModelFile`) | 1.9–2.0 s | +1.5 GB | 1.9 GB | 2.1 s | 32 of 32 |
| [Qwen3.5-0.8B-BF16.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) (`FromGguf`, float16 on the GPU, F16 kernels of BlockQuant) | 2.7–3.1 s | +1.1 GB | 1.4 GB | 0.8–0.9 s | 32 of 32 |
| Qwen3.5-0.8B-BF16.gguf before the F16 kernels (float16 weights cast to float32 on each step) | 3.3 s (7.0 s first run) | +1.5 GB | 1.9 GB | 1.7–1.8 s | 32 of 32 |
| [Qwen3.5-0.8B-Q8_0.gguf](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF) (`FromGguf`, Q8_0 on the GPU) | 1.6–1.7 s | +0.6 GB | 0.8 GB | 0.8 s | 32 of 32 |
| [Qwen3.5-0.8B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) (`FromGguf`, Q4_K, Q5_K, Q6_K and Q8_0 on the GPU) | 1.5–1.9 s | +0.5 GB | 0.5 GB | 0.7–0.8 s | first 25 of 32 |

Other GGUF files (Q8_0, `FromGguf`, `BackendType.GPUCompute`, D3D12), measured in a headless Editor (PlayMode test), 2 to 4 runs each. Decode is greedy after a short chat prompt. Prefill is the time to the first token of a longer prompt. The logits of the last prompt token are within 1e-4 of transformers with the same dequantized weights:

| File | Load | Decode | Prefill, about 200 tokens | Prefill, about 1070 tokens |
|---|---|---|---|---|
| [qwen2.5-0.5b-instruct-q8_0.gguf](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) | 2.8–3.0 s | 31–45 tokens/s | 1140–1180 tokens/s | 930–1000 tokens/s |
| [Llama-3.2-1B-Instruct-Q8_0.gguf](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) | 3.6–3.8 s | 47–49 tokens/s | 560 tokens/s | 600 tokens/s |
| [Phi-3.5-mini-instruct-Q8_0.gguf](https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF) | 4.6–9.1 s | 18–22 tokens/s | not measured | not measured |

Larger GGUF files with quantized types (`FromGguf`, `BackendType.GPUCompute`, headless Editor, PlayMode test), one run each. Decode is greedy, about 150 tokens after a short chat prompt. Peak VRAM is above idle, from `nvidia-smi`. The earlier decode is the version before the one-row kernels of BlockQuant (sentis-utils), measured the same day:

| File | Graphics API | Load | Decode | Decode, earlier version | Peak VRAM |
|---|---|---|---|---|---|
| [Qwen_Qwen3-8B-Q8_0.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF) | D3D12 | 28 s | 27.0 tokens/s | 15.3 tokens/s | +8.8 GB |
| [Qwen_Qwen3-14B-IQ4_XS.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-14B-GGUF) | D3D12 | 26 s | 13.9 tokens/s | 4.4 tokens/s | +8.1 GB |
| [Qwen_Qwen3-32B-IQ2_XXS.gguf](https://huggingface.co/bartowski/Qwen_Qwen3-32B-GGUF) | D3D12 | 30 s | 6.4 tokens/s | 2.8 tokens/s | +9.3 GB |
| [Qwen3.5-27B-UD-IQ3_XXS.gguf](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | Vulkan | 42 s | 4.5 tokens/s | 2.7 tokens/s | +11.1 GB |
| Qwen3.5-27B-UD-IQ3_XXS.gguf | D3D12 | 38 s | 1.4 tokens/s | 1.2 tokens/s | +11.1 GB |

- The 27B file is near the 12 GB of the GPU. On D3D12, its decode is much slower than on Vulkan.

Prefill of a prompt of 2021 tokens with the same files (D3D12, same setup, one run each, chunks of 256 tokens). The earlier version is the one before the float4 tiles and the prefetch of the tiled BlockQuant kernels (sentis-utils), measured the same day:

| File | Prefill | Prefill, earlier version |
|---|---|---|
| Qwen_Qwen3-8B-Q8_0.gguf | 7.1 s (284 tokens/s) | 15.2 s (133 tokens/s) |
| Qwen_Qwen3-14B-IQ4_XS.gguf | 11.2 s (180 tokens/s) | 25.0 s (81 tokens/s) |

Phi-3.5-mini-instruct-Q8_0.gguf with a prompt of 4200 tokens, longer than its original context of 4096 tokens (same setup, two to three runs each). With `StaticCache`, the cache has 4248 positions. Peak VRAM is above idle, from `nvidia-smi`. Private bytes include the D3D12 reservation of GPU memory:

| Graphics API | Cache | Prefill | Peak VRAM | Peak private bytes | Decode after it |
|---|---|---|---|---|---|
| D3D12 | `DynamicCache` | 211–229 tokens/s | +7.4 GB | 10.2 GB | 11.6–12.1 tokens/s |
| D3D12 | `StaticCache` | 201–202 tokens/s | +7.0 GB | 9.5 GB | 16.4 tokens/s |
| D3D11 | `DynamicCache` | 242–247 tokens/s | +7.4 GB | 9.9 GB | 13.2–13.7 tokens/s |
| D3D11 | `StaticCache` | 231–232 tokens/s | +7.0 GB | 9.4 GB | 18.8–18.9 tokens/s |

- Before the reserved cache buffers and the wait between prefill chunks, GPU memory grew by 1.1 to 1.8 GB per chunk of 256 tokens, the run paged GPU memory to RAM after about 1800 tokens, and a prompt of 4200 tokens reset the GPU (D3D12 device removed).
- A decode step with `DynamicCache` copies the keys and values of all layers. `StaticCache` writes the new token in place. Its prefill chunks attend over all 4248 positions, so prefill is a little slower.
- Before `ScaledDotProductAttention` of sentis-utils, decode at this length ran at 2.2 tokens/s (D3D12 and D3D11), and prefill peaked at +8.3 to +8.9 GB VRAM: each step transposed all cached keys and ran MatMul and Softmax over all keys for one query.
- Before the tiled prefill kernels of BlockQuant, prefill of about 200 tokens ran at 565 tokens/s (Qwen2.5) and 262 tokens/s (Llama 3.2), and prompts of about 1000 tokens reset the GPU (D3D12 device removed).

SmolLM2-1.7B-Instruct-sentis-float16 with a prompt of 4200 tokens (same setup, D3D12, two runs each, one run of the earlier version). With `StaticCache`, the cache has 4248 positions:

| Version | Cache | Prefill | Peak VRAM | Peak private bytes | Decode after it |
|---|---|---|---|---|---|
| Eager attention of the export (before `ExportedAttention`) | `DynamicCache` | 536 tokens/s | +6.1 GB | 9.2 GB | 6.3–6.8 tokens/s |
| `ScaledDotProductAttention`, `UpdateCache` | `DynamicCache` | 621–646 tokens/s | +5.0 GB | 7.7 GB | 9.0–9.9 tokens/s |
| `ScaledDotProductAttention`, `UpdateCache` | `StaticCache` | 571–577 tokens/s | +4.9 GB | 7.5 GB | 9.4–10.5 tokens/s |

- The eager attention of the export transposed and copied the keys of each layer in each step, and cast the float16 cache to float32 and back. With the earlier version, the model had no `cache_position` input, so it ran with `DynamicCache` only.

- Peak VRAM is the GPU memory that the model adds, from `nvidia-smi`. In the long-prompt table, VRAM is the memory of the whole GPU while the model holds its cache.
- Peak RAM is the resident memory (working set) that the Editor process adds while it loads and runs the model.
- D3D12 is the default graphics API of Unity 6 on Windows. On D3D12, GPU memory that a model frees during a long prompt can't be reused in the same frame, so long prompts need more VRAM. To use D3D11, turn off *Auto Graphics API for Windows* in the Player settings and put Direct3D11 first, or start the Editor with `-force-d3d11`.
- Measured on 2026-11-24 (the release Player tables of SmolLM2 and the Qwen3.5 load table on 2026-11-25, its BF16 rows, the tables of other GGUF files and the long-prompt table of SmolLM2-1.7B on 2026-11-26, the tables of larger GGUF files on 2026-11-27) with `BackendType.GPUCompute`, Unity 6000.6.4f1, an NVIDIA GeForce RTX 3060 (12 GB) and an Intel Core i7-4790K. The D3D11 numbers come from one run per model.

## Roadmap:

Tokenizers
- [x] TokenizersBackend (any `tokenizer.json`, as in transformers v5)
- [x] CLIPTokenizer
- [x] LlamaTokenizer
- [x] GPT2Tokenizer
- [x] Qwen2Tokenizer

LLMs
- [x] Llama (SmolLM2)
- [x] Phi-3
- [x] Qwen2 / Qwen2.5 (from GGUF files)
- [x] Qwen3 (from GGUF files)
- [x] Qwen3.5 (text)
- [x] GGUF files of llama.cpp (`llama`, `qwen2`, `qwen3`, `phi3`, `qwen35`)

### Dependencies
- [AI Model Hub] (`tools.doji.model-hub`)
- GGUF Format (`tools.doji.formats.gguf`)
- [Tokenizers] (`tools.doji.tokenizers`)

[OpenUPM]: https://openupm.com/packages/tools.doji.transformers
[Documentation (coming soon)]: https://github.com/julienkay/tools.doji.transformers
[Feedback/Questions]: https://discussions.unity.com/t/stable-diffusion-diffusers-transformers-package/332701?u=julienkay
[transformers]: https://github.com/huggingface/transformers
[tools.doji.diffusers]: https://github.com/julienkay/tools.doji.diffusers
[AI Model Hub]: https://docs.doji-tech.com/tools.doji.model-hub
[Tokenizers]: https://github.com/julienkay/tools.doji.tokenizers
