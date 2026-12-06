# Prompt lookup decoding (internal notes)

## The idea

![Prompt lookup decoding: the last 2 tokens are found in the prompt, the 10 tokens after them are the guess, and one run keeps 6 of them plus the model's own token](images/prompt-lookup/1-idea.webp)

A language model writes one token per run, and each run reads all the weights. Prompt lookup decoding guesses several next tokens for free and lets one run check them all. A run of a few tokens costs about as much as a run of one, so each correct guess saves a run.

The guess comes from the text so far. Take the last 1 or 2 tokens, find the same tokens earlier in the prompt or the answer, and copy the tokens that came after them. This works well when the answer repeats the prompt: a code edit, a quote, a summary with names. It works badly for a free chat answer.

The output does not change. Generation keeps a guessed token only if greedy decoding picks the same token, so the tokens are those of greedy decoding without the guess.

## Where the concepts come from

| Here | Origin |
|---|---|
| Prompt lookup decoding | Apoorv Saxena, *prompt-lookup-decoding* (2023). In transformers: `prompt_lookup_num_tokens` in `generate`, implemented by `PromptLookupCandidateGenerator`. vLLM calls it n-gram speculative decoding. |
| Check a draft in one run, keep the matching tokens | Speculative decoding (Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, 2023). transformers calls it assisted generation. |
| `GenerationConfig.PromptLookupNumTokens`, `MaxMatchingNgramSize` | transformers `prompt_lookup_num_tokens` and `max_matching_ngram_size` (default 2). |
| `PreTrainedModel.PromptLookupCandidates` | A port of `PromptLookupCandidateGenerator.get_candidates`. |
| `logits_indices` input of the GGUF graphs | transformers `logits_to_keep`: compute the head only for the positions you need. |
| `Cache.TryCrop` | transformers `DynamicCache.crop`, which assisted generation calls to drop rejected tokens. |
| Few-row BlockQuant kernels (sentis-utils) | llama.cpp `mul_mat_vec_q` ("MMVQ"), which multiplies a quantized matrix with up to 8 vectors at once. |

## How it works here

- **Draft.** Each step looks up the last n tokens (n from `MaxMatchingNgramSize` down to 1) earlier in the sequence and takes up to `PromptLookupNumTokens` tokens that followed them.
- **Check.** One run reads the last token and the draft. The graph returns the logits of every position of the run, not only the last one (`logits_indices` set to all positions, `ForwardAllAsync` and `ForwardArgMaxAsync`). Generation keeps the draft tokens up to the first one that greedy decoding would not pick, and adds the token that greedy decoding picks after them.
- **Undo the rejected tokens.** The cache holds the keys and values of the rejected tokens too. Only a `StaticCache` can drop them: it moves its length back, and the next run writes over those positions. Difference from transformers: there, `DynamicCache.crop` works too. Here a `DynamicCache` cannot crop, and neither can the states of linear attention layers (Qwen3.5), so prompt lookup needs a `StaticCache` and a model without linear attention.
- **Pick the tokens on the GPU.** Without logits processors, an ArgMax runs on the GPU, so a check reads back only the token ids, not the logits of all positions. With processors (repetition penalty, `min_new_tokens`), the logits are read back and processed on the CPU.
- **LongRoPE (Phi-3).** The rotary factors depend on the length of the sequence. The draft is cut so that a run stays below the original context length while the sequence is below it, and the tokens before the last one are read with the length of the whole sequence (`PrefillAsync(sequenceLength)`).

Not supported: sampling, ONNX and `.sentis` models (their graphs have no `logits_indices`), Qwen3.5.

## Why the first version was not faster

The idea needs a run of a few tokens to cost about the same as a run of one. At first it did not: the quantized matrix products of sentis-utils (`BlockQuant.MatMul`) for 2 to 16 rows were 2.5 to 9 times slower than for one row. The kernel for 2 to 7 rows read the input inefficiently, and the kernel for 8 or more rows was built for long prompts and kept most of the GPU idle on a few rows. So checking 10 guessed tokens cost about as much as writing them one by one, and prompt lookup only lost time.

sentis-utils now has kernels for 2 to 16 rows that read each weight block once for all rows (see `internal-docs/block-quant.md` there).

![Time of one run of Llama-3.2-1B Q8_0 against the tokens in the run: the old kernels cost 47 ms from 8 tokens on, the new ones 18 to 26 ms, far below the same tokens one by one](images/prompt-lookup/2-run-cost.webp)

One run of the model with a static cache, median of 30 runs, in ms:

| Model | 1 token | 2 | 4 | 8 | 11 | 16 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0, before | 12.6 | 20.0 | 20.3 | 47.1 | 47.4 | 47.4 |
| Llama-3.2-1B Q8_0, after | 9.3 | 10.0 | 11.6 | 17.7 | 22.6 | 25.5 |
| Phi-3.5-mini Q8_0, before | 23.1 | 49.2 | 52.3 | 106.9 | 103.3 | 106.4 |
| Phi-3.5-mini Q8_0, after | 26.8 | 29.0 | 29.8 | 45.1 | 59.7 | 68.9 |

The one-token kernel did not change; its differences are noise. A check of 11 tokens still costs about 2.4 times one token: the output head (128256 rows for Llama) and attention grow with the number of tokens.

## Result

![Tokens per second: prompt lookup with the few-row kernels is 1.8 to 1.9 times normal decoding on a code edit, and 0.7 to 0.8 times on chat](images/prompt-lookup/3-result.webp)

The figures are made from `images/prompt-lookup/figures.html` with `render.py` next to it (headless Edge, WebP).

Measured on 2026-12-06 with sync `Generate` in a headless Editor (PlayMode test), Unity 6000.6.4f1, D3D12, RTX 3060 (12 GB), 128 greedy tokens, draft of up to 10 tokens. Tokens per second after the prompt, before and after the few-row kernels:

| Model | Prompt | Greedy | Prompt lookup, before | Prompt lookup, after |
|---|---|---|---|---|
| Llama-3.2-1B-Instruct Q8_0 | chat question | 86–98 | 42–46 | 75–76 |
| Llama-3.2-1B-Instruct Q8_0 | rewrite a code snippet | 90–99 | 96–97 | 174–179 |
| Phi-3.5-mini-instruct Q8_0 | chat question | 39–47 | 18–19 | 29 |
| Phi-3.5-mini-instruct Q8_0 | rewrite a code snippet | 43–47 | 44–46 | 80–81 |

- The tokens were the same as greedy decoding in every run.
- When the answer copies the prompt, prompt lookup is about twice as fast as greedy decoding.
- On a chat answer, most guesses are wrong, and each wrong guess costs more than one plain step. Prompt lookup is then slower than greedy decoding. A draft length that grows after accepted tokens and shrinks after rejected ones could cut this loss (transformers does this for assistant models with `num_assistant_tokens_schedule="heuristic"`); not done.
- Before the ArgMax on the GPU, reading back the logits of all draft positions cut the code-rewrite case of Llama-3.2-1B to 76 tokens/s.
- Not measured: `GenerateAsync` in Play mode, where each check also waits for a readback of the tokens before the next draft, and larger models.
