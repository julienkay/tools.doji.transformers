# KV cache and chunked prefill (internal notes)

How text generation keeps memory low on long prompts. Built on the sentis-utils features described in `internal-docs/` of tools.doji.sentis-utils.

## KV cache

### What it does

To generate a token, every attention layer needs the keys and values of all earlier tokens. The KV cache keeps them, so each new token only runs the model on itself instead of on the whole text again. `DynamicCache` holds one key tensor and one value tensor per layer, on the GPU, and they grow by the new tokens on every run.

### Similar approach

transformers' **`DynamicCache`** is the same idea and the default in transformers: the cache grows with `torch.cat` on every step. transformers also has **`StaticCache`** (`cache_implementation="static"`, `max_cache_len`), which reserves the full length once and writes new tokens into it.

### How it works with Inference Engine

The ONNX export (optimum) gives the model `past_key_values.*` inputs and `present.*` outputs. Inside, the model concatenates past and new keys and values. So each run:

1. **Give the cache in.** `WorkerUtils.TryGiveInput` gives each past key and value to the worker. The worker's storage then owns them and frees each one right after the layer that reads it.
2. **Take the new cache out.** `WorkerUtils.TakeOutput` takes each `present.*` output out of the worker without a copy, and `DynamicCache.Update` stores it.

So the cache exists once in GPU memory, not once in the cache and once more in the worker. This needs the worker from `ModelFile.CreateWorker` ([FittedModelStorage](../../tools.doji.sentis-utils/internal-docs/fitted-model-storage.md)).

### StaticCache

`StaticCache` is transformers' `StaticCache`. Generation uses it with `GenerationConfig.CacheImplementation = "static"`. As in transformers:

- It has `max_cache_len` positions per layer: `max_length - 1`, or `GenerationConfig.MaxCacheLen` if that is more (`_prepare_cache_for_generation`). Its tensors are zeros, made on the device of the first run (`lazy_initialization`). `Clear` disposes them, and the next run makes them again.
- Each run writes the new tokens at `cache_position` (`index_copy_`), and the attention reads all positions. The attention mask has `max_cache_len` entries: 1 for the cached and the new tokens, 0 for the free positions. The GGUF graphs hide keys whose mask is 0, as transformers' padding mask does.
- `get_seq_length` is the number of tokens written so far.

In the graph, `Attention.UpdateCache` of sentis-utils is `cache.update`: with a `DynamicCache` the past has the cached tokens only, and the layer appends; with a `StaticCache` it has all positions, and the layer writes in place. So one graph runs with both caches, as one model of transformers does. The graphs of `FromGguf` have the `cache_position` input.

An ONNX export (and a `.sentis` file made from one) has no `cache_position`: it appends the cache with a Concat, and computes the positions of the queries in the causal mask from the length of `attention_mask` (`Range(0, tokens) + mask length - tokens`). With a static cache, the mask has `max_cache_len` entries, so those positions would be wrong. When a model loads from a `ModelFile`, `ExportedAttention` changes the graph as transformers runs the model:

- `ModelFile.UseScaledDotProductAttention` replaces the eager attention with `ScaledDotProductAttention`, as `attn_implementation="sdpa"`, without the Transpose and `repeat_kv` of the key and value.
- `ModelFile.UseUpdateCache` replaces each Concat of a `past_key_values.*` input with `UpdateCache`, and adds the input `cache_position`.
- The causal mask takes the query positions from `cache_position`, as `create_causal_mask` does. The graph is found by its layers: LessOrEqual of the key positions (a Range over the mask) and the query positions (an Add of a Range).

A graph without exactly one such mask, or with a cache input that something else reads, keeps its Concats and needs a `DynamicCache` (`PreTrainedModel.SupportsStaticCache`).

A static cache makes a step faster when the context is long: a `DynamicCache` copies all keys and values of each layer in each step. Each step attends over all `max_cache_len` positions, so a static cache much longer than the text makes steps slower, and prefill chunks attend over all positions too.

### float16 cache

A model with float16 weights on the GPU keeps its cache in float16 (`PreTrainedModel.CacheDataType`), as transformers and vLLM do for float16 models. `ModelFile.UseHalfPrecision` makes the `past_key_values.*` inputs and `present.*` outputs float16, with casts next to the layers that use them ([HalfPrecision](../../tools.doji.sentis-utils/internal-docs/half-precision.md)). The cache then takes half the memory. The `Cache` indexer returns `Tensor`: a `Tensor<short>` in a float16 cache.

In the GGUF graphs, the cache goes only through `Attention.UpdateCache` and into `Attention.ScaledDotProductAttention`, which read and write float16, so `HalfPrecision` adds no casts there: a step does not convert the cache to float32 and back, and a `StaticCache` is written in place. The new keys and values go into the float16 cache before the attention reads them, so the keys and values of the same run are rounded to float16 too, as in a float16 model of transformers. The models from ONNX and `.sentis` files get the same graph from `ExportedAttention`, so they have no casts either.

## Chunked prefill

### What it does

The first run reads the whole prompt. For a long prompt, the activations and the logits of all its tokens at once can be bigger than the cache. `Generate` runs a long prompt in chunks of `GenerationConfig.PrefillChunkSize` tokens, each after the cache of the ones before. `Forward` and `ForwardAsync` do the same when their `prefillChunkSize` argument is set. The result is the same as one run; only the peak memory is lower.

### Similar approach

transformers has the same setting: `generation_config.prefill_chunk_size`, which only `generate` reads. A forward pass of the model runs all its tokens at once. **vLLM's chunked prefill** and **llama.cpp's batch size** (`n_batch` / `n_ubatch`) split a long prompt the same way.

### How it works

It's a loop over `Run(chunk, cache)` with the cache passed along. Positions and the attention mask cover past plus new tokens. If a run throws, the cache is cleared, because the worker may already have freed the keys and values it was given. Three more things keep a long prompt correct and its memory down. Phi-3.5-mini Q8_0 at 4200 tokens on a 12 GB GPU needed both of the first two: without either one, D3D12 removed the device.

- **Reserved cache buffers.** After the first chunk, `ReserveCache` reserves the key and value outputs at the length of the whole prompt (`WorkerUtils.TryReserveOutput` of sentis-utils). Each layer's old cache is freed after the layer, and the next layer's new cache takes its buffer. Without it, every chunk allocated a new cache for all layers while the old one was still in the pool, so the GPU held the cache twice.
- **A wait between chunks.** Before it schedules the next chunk, `PrefillAsync` waits until the GPU has run the last one (a readback of 4 bytes of the logits). The buffers a run frees stay allocated until the GPU has run the work that uses them, and the attention scores of each chunk are larger than those of the chunk before. Without the wait, all chunks were queued at once and their freed buffers added up: D3D12 removed the device.
- **The sequence length.** LongRoPE picks its factors from the length of the sequence. transformers runs the whole prompt at once and takes the largest position + 1. A chunk only has its own positions, so the GGUF graphs with LongRoPE have an input `sequence_length`, which `PrefillAsync` sets to the length of the whole prompt, and a decode step to the cache length + 1. Before, the chunks of a prompt longer than the original context used the short factors until the last chunk, and Phi-3.5 answered with newlines.

`GenerationConfig.PrefillChunkSize` is 256 by default (`GenerationConfig.DefaultPrefillChunkSize`). In transformers, the default is `None`, which runs the whole prompt at once. Here a long prompt in one run can take more GPU memory than the model and its cache, so generation chunks by default. Null runs the whole prompt at once, as in transformers. `Forward` follows a forward pass of transformers: its `prefillChunkSize` is null by default.

## Known limit on D3D12: fragmentation

On D3D12, Unity places every GPU buffer under 32 MiB in 64 MiB heaps and does not give the heaps back after the buffers are released. During chunked prefill, the KV-sized tensors (the cache itself, its float32 copies inside the layers) get a new, bigger size every chunk. They leave holes in those heaps that the next, bigger tensors can't use. VRAM then grows with the prompt length beyond the live tensors: on a 12 GB GPU, Phi-3 float16 reached the limit at about 2048 tokens.

- **D3D11** doesn't show this. On D3D11 the held VRAM grows only by the cache, and the same GPU ran 3072 tokens. D3D11 was also faster for every model tested.
- A **static (preallocated) cache**, like transformers' `StaticCache`, would stop the cache from growing. It needs a layer that writes new tokens into place and an attention kernel that reads a cache with a row stride. Not built yet.
- A repro for the Unity heap behavior is in `G:\Unity\BugRepros\`.
