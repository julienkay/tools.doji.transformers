# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-20

### Added

- `LlamaGguf.HiddenStates` takes the images of a Qwen3-VL prompt (`LlamaGguf.VisionInputs`): the features of the vision tower, its DeepStack features, and the positions of the multimodal rotary embedding.
- `GenerationConfig.PromptLookupNumTokens` turns on prompt lookup decoding for greedy generation, as transformers' `prompt_lookup_num_tokens`. The model guesses the next tokens from earlier text and checks them in one run. The reply does not change. This makes replies that repeat the prompt (code edits, quotes) faster, and other replies slower. It needs a GGUF model of the architecture `llama`, `qwen2`, `qwen3` or `phi3`. `MaxMatchingNgramSize` sets how many of the last tokens it looks up.
- `Generate` and `GenerateAsync` take a `cache` argument. With the cache of the last turn, generation reuses the part of the new prompt that the cache already holds. A `StaticCache` also drops the tokens after the part that matches.
- The Vision Language sample runs VisionPsy2-490M in Play Mode. Try a sample image, open a PNG or JPEG, or enter a text prompt.
- `AutoModelForCausalLM.FromGguf` and `AutoTokenizer.FromGguf` load MiniCPM5 MoE GGUF files. Routed expert weights stay packed during inference.
- The Text Generation sample shows a Thinking… status during reasoning and keeps the trace in a collapsed Reasoning foldout.
- Open **Window > AI > Text Generation** to chat in the Editor with a model from AI Model Hub.
- The Text Generation Editor window displays the allocated GPU buffers for weights and the attention cache.

### Changed

- `GgufWeights` moved to `tools.doji.sentis-utils`: the namespace is now `Doji.AI`, not `Doji.AI.Transformers`. Code that uses it needs a reference to the assembly `Doji.SentisUtils.Gguf`, and `using Doji.AI;` when its own namespace is not inside `Doji.AI`.
- GGUF models of the architectures `llama`, `qwen2`, `qwen3`, `phi3`, `qwen3vl` and `minicpm5_moe` apply the rotary embedding of each query and key in one layer (`Attention.ApplyRotaryPosEmb` of sentis-utils), not about ten. The value goes into the KV cache and the attention output goes to the output projection without transpose layers. A decode step on the GPU schedules fewer layers on the CPU, so it is faster for small models. Qwen3.5 GGUF models also skip these transposes in their full-attention layers.
- GGUF models add the residual and apply the next RMSNorm in one layer, and compute the SiLU of the gate times the up projection in one layer (`Fused.AddRMSNorm` and `Fused.SiluAndMul` of sentis-utils). A decode step has fewer layers to schedule on the CPU.
- The Text Generation sample declares its models when imported and loads a model after the user selects it.
- The Text Generation Editor window uses a searchable model picker with publisher names and format labels. Choose a GGUF, ONNX, or Sentis model from AI Model Hub.
- The Text Generation Editor picker hides the tiny-random checkpoints used by the package tests.
- The Text Generation Editor picker lists only models that it can load as text generators. Before, it also listed GGUF, ONNX and Sentis files of other packages, such as image models and vision projectors, and choosing one failed.
- The Text Generation Editor window shows GPU memory beside the chat in wide layouts and above it in compact layouts. The cache peak stays visible alongside current usage.
- The chat UIs give MiniCPM the remaining context to finish a reply and grow its cache on demand. They show a notice when a limit interrupts the reply.

### Fixed

- `AutoModelForCausalLM.FromGguf` reads the explicit attention layout in Qwen3.5 GGUF files such as VisionPsy2-490M. The previous loader assumed regularly spaced full-attention layers.
- The Editor composer switches from a send arrow to a stop square during generation. Canceling generation also stops between prompt chunks.
- The Text Generation Editor window loads GGUF weights synchronously by default. Set `YieldDuringGgufLoad` to `true` to yield between weight uploads.
- Closing the Text Generation Editor window cancels active work and releases the model, worker, and cache when that work finishes.
- The Text Generation Editor window defers assembly reloads until ongoing loads and generation have finished or canceled and cleaned up.

## [0.2.0] - 2026-12-02

### Added

- Text generation with decoder-only language models exported to plain ONNX (the input and output names of optimum): `AutoModelForCausalLM`, `LlamaForCausalLM` (for example SmolLM2) and `Phi3ForCausalLM`.
- `FromPretrained` loads `model.sentis` when the repository has it, and `model.onnx` otherwise.
- `PreTrainedModel.GenerateAsync` and `Generate`, like transformers' `generate` with greedy decoding or sampling: a KV cache on the GPU (`DynamicCache`), the logits processors for repetition penalty, minimum new tokens, temperature, top-k, top-p and min-p, and stopping at the maximum length, the maximum time or an end-of-sequence token. As in transformers, the fields that a passed `GenerationConfig` leaves at their default value come from the model's `GenerationConfig` (`GenerationConfig.WithDefaultsFrom`), so a config that sets only `MaxNewTokens` still stops at the model's end-of-sequence token.
- On the GPU backend, `GenerateAsync` and `Generate` run the logits processors and the sampling on the GPU. Each step reads the token that the step before picked, still on the GPU, so it does not wait for a readback of the logits. `GenerateAsync` reads the tokens back asynchronously for the streamer and the stopping criteria, and schedules steps ahead of them: a small model runs several steps per frame. On the CPU backend, and with `use_cache` off, the logits come back to the CPU on each step.
- `PreTrainedModel.Pacing` (`GenerationPacing`) limits the work of `GenerateAsync` per frame on the GPU backend: `MaxStepsPerFrame` and `MaxMillisecondsPerFrame`, the main-thread time for scheduling steps. Lower them to leave more of each frame to the rest of the app. With `SpreadStepsOverFrames`, one step can take several frames, so a model whose step takes longer than a frame keeps the frames short.
- Generation reads a prompt longer than `GenerationConfig.PrefillChunkSize` (`prefill_chunk_size`, 256 tokens by default, `GenerationConfig.DefaultPrefillChunkSize`) in chunks, as transformers' chunked prefill, so one run of the model holds the activations and logits of one chunk only. The default of transformers is `None`: set `PrefillChunkSize` to null to read the whole prompt in one run. `PreTrainedModel.Forward` and `ForwardAsync` read in chunks when their `prefillChunkSize` argument is set, and in one run by default, as a forward pass of transformers. It waits for the GPU between chunks, and from the second chunk on the key and value outputs have GPU buffers of the whole prompt, so each layer reuses the buffer of the layer before and the cache is not in GPU memory twice. `DynamicCache.Clear` empties a cache.
- On a model loaded from a `.sentis` file, the worker frees each key and value of the cache after the layer that reads it, and the cache takes the new ones from the worker without a copy, so the KV cache is in GPU memory only once.
- A model with float16 weights on the GPU backend keeps its KV cache in float16, like transformers and vLLM do for a float16 model, so the cache takes half the memory. `PreTrainedModel.CacheDataType` and `DynamicCache.DataType` give the data type of the cache. The indexer of `Cache` returns `Tensor`, which is a `Tensor<short>` in a float16 cache.
- `Qwen3_5ForCausalLM`, for Qwen3.5. Its layers mix full attention with the linear attention of Gated DeltaNet, which needs `LinearAttention.GatedDeltaRule` of tools.doji.sentis-utils. `AutoModelForCausalLM` loads the text model of a `Qwen3_5ForConditionalGeneration` checkpoint with it, as transformers does.
- `AutoModelForCausalLM.FromGguf` and `Qwen3_5ForCausalLM.FromGguf` load a Qwen3.5 model from a GGUF file of llama.cpp (architecture `qwen35`), with no ONNX export and no `.sentis` file. The config comes from the metadata of the file and the special tokens from its tokenizer metadata. The tensors stay in the file until the worker needs them, and go to the GPU one at a time. Linear and embedding weights of type Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4, TQ1_0 or TQ2_0 stay quantized on the device (`BlockQuant` of sentis-utils), so they take the memory of their blocks only. F32 tensors stay float32. F16, BF16 and other tensors of the supported types become float16; quantized tensors that do log a warning. It reads the files of older and newer llama.cpp converters. Depends on `tools.doji.formats.gguf`.
- `AutoTokenizer.FromGguf` loads the tokenizer of a GGUF file from its metadata: the vocabulary, the merges, the added and special tokens, and the chat template. It supports byte-level BPE tokenizers with the pre-tokenizers `qwen35`, `qwen2`, `smollm`, `llama-bpe` and `olmo`, and sentencepiece BPE tokenizers such as the tokenizer of Phi-3.
- `FromGguf` loads GGUF files of the architectures `llama` (for example SmolLM2), `qwen3` and `phi3`, with `LlamaForCausalLM`, `Qwen3ForCausalLM` and `Phi3ForCausalLM`. `AutoModelForCausalLM.FromGguf` picks the class from the architecture of the file.
- `Qwen3ForCausalLM`, for Qwen3. `AutoModelForCausalLM` loads it for a `Qwen3ForCausalLM` checkpoint.
- `Qwen2ForCausalLM`, for Qwen2 and Qwen2.5. `AutoModelForCausalLM` loads it for a `Qwen2ForCausalLM` checkpoint, and `FromGguf` for a GGUF file of the architecture `qwen2`.
- `FromGguf` loads the long-context Phi-3 models with LongRoPE (`rope_factors_short` and `rope_factors_long`). As in transformers, the rotary embedding uses the long factors when the sequence is longer than the original context. A prompt that is longer than the original context uses the long factors in all its chunks, as one run of transformers on the whole prompt does. Generation computes the cache again when the sequence first goes past the original context, as transformers' `Phi3ForCausalLM` does. `PretrainedConfig.OriginalMaxPositionEmbeddings` gives the original context.
- `AutoTokenizer.FromGguf` supports the pre-tokenizer `llama-bpe` of Llama 3, 3.1, 3.2 and 3.3.
- `FromGguf` supports the rope scaling types `linear` and `yarn` of `rope.scaling.type`, as transformers' `rope_type` computes them, for example for the GGUF files of Qwen2.5 and Qwen3 with YaRN for a long context. Before, these files threw `NotSupportedException`.
- Models from `FromGguf` run the head on the last position only, as transformers' `generate` does (`logits_to_keep=1`), so a prompt does not compute the logits of all its tokens.
- Models from `FromGguf` compute attention with `Attention.ScaledDotProductAttention` of sentis-utils, which reads the KV cache as it is. A decode step no longer transposes all cached keys and no longer runs MatMul and Softmax over all keys for one query, so decode at a long context is faster.
- `StaticCache`, as transformers' `StaticCache`: the keys and values of each layer have `MaxCacheLen` positions from the first run on, and each run writes the new tokens at their positions in place, so a decode step does not copy the cache. `GenerationConfig.CacheImplementation` `"static"` makes generation use it, with `max_length - 1` positions, or `GenerationConfig.MaxCacheLen` if that is more, as in transformers. `PreTrainedModel.CreateStaticCache` creates one. Each step reads all positions of the cache, so a static cache much longer than the text makes steps slower. Models from `FromGguf` support it, and models from ONNX and `.sentis` files whose graph has the causal mask of a transformers export (`PreTrainedModel.SupportsStaticCache`). Other models throw `NotSupportedException`.
- `Cache` is the base class of `DynamicCache` and `StaticCache`, with `NumLayers`, `IsLinearAttention`, `DataType` and `Clear`. `PreTrainedModel.Forward` and `ForwardAsync` take a `Cache`.
- The graphs of `FromGguf` take the input `cache_position`, as transformers' models do, and hide keys whose `attention_mask` is 0, as the padding mask of transformers.
- Models from ONNX and `.sentis` files compute attention as transformers' `attn_implementation="sdpa"` does: one `ScaledDotProductAttention` layer of sentis-utils replaces the eager attention of the export, so a decode step does not transpose and repeat the keys and values of each layer. The cache goes through `UpdateCache` at the new input `cache_position`, and the causal mask takes the positions of the queries from it, as in transformers. So these models support a `StaticCache`, and keep a float16 cache in float16.
- The float16 KV cache of `FromGguf` models is not converted to float32 and back in each step: the graphs write and read it in float16. The keys and values of the tokens of a run are rounded to float16 before the attention reads them, as in a float16 model of transformers. Before, the attention read them in float32 in the run that computed them, and in float16 in later runs.
- `FromGguf` keeps the linear and embedding weights of type F16, BF16 and the other converted types in float16 on the device, in the F16 format of `BlockQuant`. The layers read the float16 values directly, so a step no longer casts these weights to float32 as a whole. A tied head of such a table shares the table with the embedding.
- `FromPretrained` and `FromPretrainedAsync` of `AutoModelForCausalLM`, `LlamaForCausalLM`, `Qwen3ForCausalLM`, `Phi3ForCausalLM`, `Qwen3_5ForCausalLM` and `AutoTokenizer` take a `ggufFile`, as transformers' `gguf_file`: the model or the tokenizer loads from that GGUF file of the repository, which AI Model Hub delivers.
- The text generation sample loads GGUF files: a model id (`TextGenerationSample.Models`) that ends with `.gguf` is a file of a repository in AI Model Hub (`owner/name/file.gguf`), an absolute path, or a path in `Assets/StreamingAssets`. The model and the tokenizer load from the file. Optional models of the sample: Qwen3.5-0.8B (Q8_0 and Q4_K_M), Qwen3-0.6B, Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct and Phi-3.5-mini-instruct, as Q8_0 GGUF files where no other type is named.
- The model list of the text generation sample shows the file format of each model (GGUF, Sentis or ONNX) and the size of its model file. `TextGenerationSample.ModelIds` is now `Models`, with an id and a size in GB for each model.
- The text generation sample generates with `cache_implementation` "static" when the model supports a `StaticCache`, so the steps of a long conversation stay fast.
- `DynamicCache(config)`, like transformers' `DynamicCache(config=...)`: for each linear attention layer, it holds the state of the causal convolution and the state of the gated delta rule, which each step replaces. `DynamicCache.IsLinearAttention` tells which layers these are.
- `PretrainedConfig.GetTextConfig`, `TextConfig`, `ModelType`, `LayerTypes` and the `Linear*` sizes of linear attention layers.
- `GenerationConfig.FromModelConfig`, like transformers' `GenerationConfig.from_model_config`. A model without `generation_config.json` takes its special tokens from `config.json`, and from its `text_config` where the top level has none.
- `TextStreamer`, which passes on the text as it is generated.
- `TokenizersBackend`, the tokenizer of transformers v5: it runs the `Tokenizer` of `tools.doji.tokenizers`, a C# port of the Hugging Face tokenizers library, and loads any `tokenizer.json` (BPE, Unigram, WordPiece and WordLevel models).
- `Qwen2Tokenizer`, and truncation, padding, pairs and batches as transformers v5 does them.
- `ApplyChatTemplate`, like transformers' `apply_chat_template(..., tokenize=False)`. It runs the Jinja chat template of the model with an interpreter in C#, which follows the environment of transformers: Python semantics, `trim_blocks` and `lstrip_blocks`, the immutable sandbox, the `tojson` filter of `json.dumps`, and the globals `raise_exception`, `strftime_now` and `namespace`. It takes `tools`, `documents`, `addGenerationPrompt`, `continueFinalMessage`, a template or the name of a named template, and more template variables in `kwargs`, for example `enable_thinking`. Messages are `ChatMessage`s, or dictionaries and `JObject`s with any field, for example `reasoning_content` or `tool_calls`. As in transformers, `addGenerationPrompt` is false by default. Errors of the template, including `raise_exception`, throw `TemplateError`. `GetChatTemplate` returns the template it uses.
- Tokenizers load the chat template from `chat_template.jinja` when the repository has it, as transformers does.
- `TokenizerConfig.ModelSpecificSpecialTokens`: the named special tokens of a model beyond the standard ones, from the object form of `extra_special_tokens`, for example `image_token`. Chat templates read them by name, as in transformers.
- `AutoTokenizer.FromPretrainedAsync`, which picks the tokenizer class from the model type and the tokenizer config as transformers v5 does.
- A text generation sample: a chat with SmolLM2-360M-Instruct or SmolLM2-135M-Instruct, which replaces the Phi-3 sample. SmolLM2-1.7B-Instruct and Phi-3-mini are optional models of the sample: turn them on in AI Model Hub to download them. The SmolLM2 models come as float16 `.sentis` files (julienkay/SmolLM2-*-Instruct-sentis-float16), which give the answers of float32 at half the memory and load without conversion. Phi-3-mini comes as a uint8 `.sentis` file (3.8 GB, julienkay/Phi-3-mini-4k-instruct-sentis-uint8) and as a float16 `.sentis` file (7.6 GB, julienkay/Phi-3-mini-4k-instruct-sentis-float16). The sample ships a Model Hub manifest asset, so Model Hub downloads the models after the import. Its UI is a UI Toolkit document: chat bubbles that stream the reply, a Stop button, and the sampling settings of the model card. It works with any render pipeline.
- Tests that compare a tiny random Llama model with onnxruntime and transformers, and the tokenizers with the official ones on many edge cases.
- `GgufWeights` and `LlamaGguf` are public, so other packages can build graphs from GGUF files. `LlamaGguf.HiddenStates` adds the layers of a `llama`, `qwen2`, `qwen3` or `phi3` GGUF model to a graph without a KV cache, and returns the hidden states of transformers' `output_hidden_states`. It runs only the layers you ask for. tools.doji.diffusers uses it for the Qwen3 text encoder of FLUX.2 [klein].
- `GgufWeights` implements `IWeights` of `tools.doji.sentis-utils`, so builders written against `IWeights` load from GGUF files. `GgufWeights.Shape` gives the row-major shape of a tensor.
- `LlamaGguf.HiddenStates` reads the language model of a Qwen3-VL GGUF file (architecture `qwen3vl`), for text only: with the same position on all axes, its multimodal rotary embedding is the rotary embedding of Qwen3. A `positionIds` argument sets the positions of the rotary embedding, for example 1 for the padding of the prompt of FLUX.3 [klein]. The attention mask still uses the index of each token. `GgufTokenizer` is public.

### Changed

- The package is now `tools.doji.transformers` (was `com.doji.transformers`). Remove `com.doji.transformers` from your project and install `tools.doji.transformers`. The scoped registry needs the `tools.doji` scope.
- Models and tokenizers are delivered by AI Model Hub (`tools.doji.model-hub`). List the models in the project's AI Model Hub manifest.
- Depends on `com.unity.ai.inference` 2.6.1 and Unity 6000.3.
- All tokenizers work as in transformers v5: `GPT2Tokenizer`, `CLIPTokenizer` (renamed from `ClipTokenizer`), `LlamaTokenizer` and `Qwen2Tokenizer` build their pipeline on `TokenizersBackend` from `tokenizer.json`, `vocab.json` and `merges.txt`, or `tokenizer.model`. As in v5, `CLIPTokenizer` no longer runs ftfy and `LlamaTokenizer` is not legacy by default.
- The special tokens of `PreTrainedTokenizerBase` are strings, and `TokenizerConfig` reads them as the `AddedToken` of `tools.doji.tokenizers`.
- Depends on `tools.doji.tokenizers` instead of `tools.doji.sentencepiece` and its DLLs.

### Fixed

- On the GPU backend, the main thread stopped at the start of each step of `GenerateAsync` until the GPU had done the work of the step before, because the model read the sequence length back from the GPU. Models loaded from a file and models created from a `Model` in memory now keep it on the CPU.
- In the text generation sample, Up arrow in the message field after sending a multiline prompt crashed the Unity Editor. The sample now resets the caret when it clears the field.
- On Direct3D 12, a run of a large model on the GPU backend, for example the prefill of a 27B or 32B GGUF model, could stop with "Device removal" (887a0006): Unity sent the whole run as one GPU submission, and Windows resets the GPU when one submission runs longer than 2 seconds. A run now goes to the GPU in parts of a few layers each.

### Removed

- Loading models from `Resources` and `StreamingAssets`.
- The slow tokenizers (`PreTrainedTokenizer`, `BasicTokenizer`, `Trie`, ftfy's `FixText`) and `PreTrainedTokenizerFast`, as transformers v5 removed them.
- The unfinished beam search, the cache classes other than `DynamicCache`, `Kwargs` and `ModelOutput`.

## [0.1.6] - 2026-02-17

### Changed

- Updated Sentis dependency to v2.5.0

## [0.1.5] - 2025-04-10

### Fixed

- Improved protocol buffer based tokenizer.model handling, which fixes issues preventing package to be used at runtime

## [0.1.4] - 2025-04-04

## [0.1.3] - 2025-04-04

### Changed

- Changed the dependency version of tools.doji.sentencepiece from 0.0.0 to 0.1.0

## [0.1.2] - 2025-04-01

## [0.1.1] - 2024-08-16

### Fixed

- Fixed mising dependency in package manifest

## [0.1.0] - 2024-08-16

### Added

- LlamaTokenizer
- GPT2Tokenizer
- A (preliminary) implementation for running Phi-3 Mini models

## [0.0.2] - 2024-04-10

### Fixed

- Fixed issue where ClipTokenizer initialization fails with ArgumentOutOfRangeException

## [0.0.1] - 2024-03-24

### Added

- Custom JsonConverter for tokenizer inputs
- Custom JsonConverter for vocab files

## [0.0.0] - 2024-01-29

- Initial Release
- Supports CLIP tokenization
