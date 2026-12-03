# Loading and generating

How to load a model, build a prompt, generate text, and which settings matter for speed. The examples follow the text generation sample (`Samples~/01-TextGenerationSample`).

## Load a model and its tokenizer

```csharp
using Doji.AI.Transformers;

PreTrainedTokenizerBase tokenizer = AutoTokenizer.FromPretrained("julienkay/SmolLM2-135M-Instruct-sentis-float16");
PreTrainedModel model = AutoModelForCausalLM.FromPretrained("julienkay/SmolLM2-135M-Instruct-sentis-float16");
```

- `FromPretrainedAsync` loads the same way without blocking the main thread.
- `backend` defaults to `BackendType.GPUCompute`. Use `BackendType.CPU` for the CPU.
- `ggufFile` loads one GGUF file from a repository that has several: `AutoModelForCausalLM.FromPretrained(repo, ggufFile: "<file>.gguf")`. `FromGguf(path)` loads a local file. Use the same `ggufFile` for `AutoTokenizer.FromPretrained`.

## Build the prompt and generate

```csharp
var messages = new List<ChatMessage> {
    new ChatMessage("system", "You are a helpful assistant."),
    new ChatMessage("user", "Name three rivers."),
};
string prompt = tokenizer.ApplyChatTemplate(messages, addGenerationPrompt: true);
int[] promptIds = tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();

var config = model.GenerationConfig.Clone();
config.MaxNewTokens = 128;
if (model.SupportsStaticCache) {
    config.CacheImplementation = "static";
}

var streamer = new TextStreamer(tokenizer, piece => Debug.Log(piece), skipPrompt: true);
int[] sequence = await model.GenerateAsync(promptIds, config, streamer, cancellationToken: token);
string reply = tokenizer.Decode(sequence.Skip(promptIds.Length), skipSpecialTokens: true);
```

- `prompt` already contains the special tokens of the chat template, so encode it with `addSpecialTokens: false`.
- `GenerateAsync` returns the prompt followed by the new tokens. `Generate` is the blocking version.
- `Generate` with `random` set to a seeded `System.Random` gives repeatable sampled text.
- Some templates take extra variables. For example, Qwen3 reads `enable_thinking`: `ApplyChatTemplate(messages, addGenerationPrompt: true, kwargs: new Dictionary<string, object> { { "enable_thinking", false } })`.

## What comes with the model

A model repository has two files that set its defaults:

- `config.json`: the architecture (layers, heads, `max_position_embeddings`, rope scaling, and the text config of multimodal models). Set by the model's design and training, not changed at inference.
- `generation_config.json`: the settings of `generate` that the model's authors chose. Read into `model.GenerationConfig`.

What the repositories set, as of this writing (checked on Hugging Face):

| Model | `do_sample` | Sampling | End tokens (`eos_token_id`) |
|---|---|---|---|
| SmolLM2-135M-Instruct | not set (greedy) | not set | 2 |
| Phi-3-mini-4k-instruct | not set (greedy) | not set | 32000, 32001, 32007 |
| Qwen3-0.6B | true | temperature 0.6, top_k 20, top_p 0.95 | 151645, 151643 |

So a Qwen3 model samples by default and a SmolLM2 model is greedy, without any code. The values come from the model's `generation_config.json`, which the model's authors tuned for it. Check the repository for values that differ from these.

## What you set at inference

`GenerationConfig` holds the settings of one call. Each field maps to the transformers field of the same name.

| Field | Default | Effect |
|---|---|---|
| `MaxNewTokens` | null | Tokens to generate, not counting the prompt. Takes precedence over `MaxLength`. |
| `MaxLength` | 20 | Prompt plus new tokens, when `MaxNewTokens` is null. |
| `MinNewTokens` | null | No end token before this many new tokens. |
| `MaxTime` | null | Seconds before generation stops. |
| `DoSample` | false | False is greedy decoding. True samples with the settings below. |
| `Temperature` | 1 | Sampling only. |
| `TopK` | 50 | Sampling only. 0 turns it off. |
| `TopP` | 1 | Sampling only. |
| `MinP` | null | Sampling only. |
| `RepetitionPenalty` | 1 | Applies in greedy and sampling. |
| `EosTokenId` | from the model | Tokens that end generation. |
| `CacheImplementation` | null (dynamic) | `"static"` for a static cache. See below. |
| `MaxCacheLen` | null | Positions of a static cache, if more than `MaxLength - 1`. |
| `PrefillChunkSize` | 256 | Prompt tokens per run. Null runs the whole prompt at once. |
| `UseCache` | true | False recomputes all tokens on each step. Slow; for checks only. |
| `NumBeams` | 1 | Only 1 is supported. Beam search throws. |

Rules that matter:

- A passed config takes the model's value for each field it leaves at its default (`WithDefaultsFrom`). `new GenerationConfig { MaxNewTokens = 64 }` therefore still gets the model's end tokens and, for Qwen3, `do_sample` true. A field set to its default value explicitly also takes the model's value, because the two cannot be told apart.
- To change a setting the model sets, set it to a value other than the default, or clone `model.GenerationConfig` and change it there (as the sample does).
- `Pacing` (`GenerationPacing`) limits the main-thread time per frame for GPU generation: `MaxMillisecondsPerFrame` (4 by default) and `SpreadStepsOverFrames`. Only `GenerateAsync` reads it, and only on the GPU backend.

## Reuse the cache between turns

Pass a cache to `Generate` or `GenerateAsync` to keep it between calls. The cache holds the keys and values of the tokens it has seen. If the next prompt starts with them, only the new tokens are run:

```csharp
using Cache cache = model.CreateStaticCache(4096);
int[] first = model.Generate(promptIds, config, cache: cache);

// The next prompt: the whole first sequence, then the new user turn.
int[] next = first.Concat(newTurnIds).ToArray();
int[] second = model.Generate(next, config, cache: cache);
```

- The cache keeps its memory until you dispose it. Create it for the longest conversation you run.
- A `StaticCache` can drop the tokens after the common start, so a prompt that changes an earlier turn reuses the start. A `DynamicCache` and a cache of a model with linear attention layers (Qwen3.5) reuse only a prompt that extends all of its tokens. Otherwise they are cleared and the prompt runs in full.
- The start has to match token for token. A chat template that rewrites earlier turns (for example, removing the thinking of earlier replies) makes the match stop early, so re-check which tokens the template keeps.
- A `StaticCache` must have at least `max_length - 1` positions for the generation, or `Generate` throws `ArgumentException`.

## Speed settings

These are the settings with an effect on speed and memory. The rest of the path is fixed.

| Part | Setting | Who chooses |
|---|---|---|
| Scaled dot-product attention | none | Always on. `ExportedAttention` replaces the eager attention of the export on load. |
| KV cache update | none | Always on for models whose graph has the causal mask (see below). |
| KV cache type | `CacheImplementation` | You: `"dynamic"` (default) or `"static"`. |
| KV cache data type | none | The model: float16 when the weights are float16, float32 otherwise. |
| Prefill chunks | `PrefillChunkSize` | You. |
| Sampling on the GPU | none | Always on for GPU generation. |
| Weight format | the file you load | You: `.sentis` float16 or uint8, ONNX, or GGUF (Q8_0, Q4_K, ...). |
| Kernels, compile, autotune | none | Not available. There is no equivalent of transformers' `kernels` or `torch.compile` here. |

### Static cache

With `CacheImplementation = "static"`, each step writes its new keys and values in place and attends over all `MaxCacheLen` positions, instead of copying the cache each step. It is faster for long conversations, and it lowers the memory spikes of long prompts on D3D12. Two points:

- Check `model.SupportsStaticCache` first. Without it, `Generate` throws `NotSupportedException`.
- Each step reads all positions, so a cache much longer than the text slows steps down. `MaxCacheLen` defaults to `MaxLength - 1`, which is the length of one generation. Set it only when you reuse a cache.

### Prefill

`PrefillChunkSize` runs a long prompt in chunks of that many tokens. The result is the same as one run; only the peak memory changes. Larger chunks can be faster and need more memory (see [performance](performance.md) for the D3D12 limits).

## Limits

- Beam search is not supported (`NumBeams` must be 1).
- Phi-3 with LongRoPE recomputes its cache when the sequence passes `OriginalMaxPositionEmbeddings + 1` tokens, so a longer conversation runs its prompt again at that point.
