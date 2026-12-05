# Prompt lookup decoding (internal notes)

## What it does

`GenerationConfig.PromptLookupNumTokens` turns on prompt lookup decoding for greedy generation. Each step looks up the last n tokens (up to `MaxMatchingNgramSize`, 2 by default) earlier in the sequence, and takes the tokens that followed them as a draft. One run of the model reads the last token and the draft. Generation keeps the draft tokens that greedy decoding picks too, adds the token that greedy decoding picks after them, and drops the keys and values of the rest from the cache. The tokens are those of greedy decoding without it.

## Similar approach

transformers' **assisted generation** with `prompt_lookup_num_tokens` (`PromptLookupCandidateGenerator`). `PreTrainedModel.PromptLookupCandidates` is a port of its `get_candidates`. vLLM calls it n-gram speculative decoding.

## How it works

- **Logits of all positions.** The GGUF graphs of the Llama family take an input `logits_indices`: the positions of the run whose logits the head computes. A normal run sets the last position, as `logits_to_keep=1` in transformers. A run that checks a draft sets all positions (`ForwardAllAsync`, `ForwardArgMaxAsync`).
- **Dropping rejected tokens.** Only a `StaticCache` can drop tokens (`Cache.TryCrop`): it moves its length back, and the next run writes over the positions. A `DynamicCache` and the states of linear attention layers (Qwen3.5) cannot, so prompt lookup needs a `StaticCache` of a model without linear attention layers.
- **ArgMax on the device.** Without logits processors, an ArgMax worker picks the token of each position on the device, so a check reads back only the token ids. With processors (repetition penalty, `min_new_tokens`), the logits of all positions are read back and processed on the CPU.
- **LongRoPE.** The factors depend on the length of the run. The draft is cut so that a run stays below the original context while the sequence is below it, and the tokens before the last one are read with the length of the whole sequence (`PrefillAsync(sequenceLength)`).

Not supported: sampling, ONNX and `.sentis` models (their graphs have no `logits_indices`), Qwen3.5.

## Result: no speedup yet

Measured on 2026-12-06 with sync `Generate` in a headless Editor (PlayMode test), Unity 6000.6.4f1, D3D12, RTX 3060 (12 GB), 128 greedy tokens, draft of up to 10 tokens. Tokens per second after the prompt:

| Model | Prompt | Greedy | Prompt lookup |
|---|---|---|---|
| Llama-3.2-1B-Instruct Q8_0 | chat question | 98 | 42–46 |
| Llama-3.2-1B-Instruct Q8_0 | rewrite a code snippet | 96–99 | 96–97 |
| Phi-3.5-mini-instruct Q8_0 | chat question | 39–43 | 18–19 |
| Phi-3.5-mini-instruct Q8_0 | rewrite a code snippet | 43–46 | 44–46 |

- The tokens were the same as greedy decoding in every run.
- Before the ArgMax on the device, reading back the logits of all draft positions cut the code-rewrite case of Llama-3.2-1B to 76 tokens/s.
- A run that checks a draft costs about as much as decoding its tokens one by one, so accepted tokens save nothing, and a rejected draft costs extra. Decoding is limited by reading the weights, so a check of k tokens should cost close to one step. The likely cause is the matrix products of BlockQuant for a few rows (sentis-utils), which do not read each weight block once for all rows. That is where to look next, before any change to the draft here.
- Not measured: `GenerateAsync` in Play mode, where each check also waits for a readback of the tokens before the next draft, and larger models.
