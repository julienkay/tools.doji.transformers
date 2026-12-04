# Performance

Performance shows up at three points in a chat. You load the model, wait for the first part of the reply, then watch the rest appear. GPU memory affects which models and prompt lengths your app can handle.

## Loading the model

**Load time** is how long it takes to read the model files and get the model ready to answer. It depends on how much data the app needs to read, how fast the drive can supply it, and how long it takes to prepare the model for the GPU. Keep the model loaded if your app will answer more than one prompt.

A **cold read** has to fetch the model data from storage. On a **warm read**, the operating system may still have some or all of the file in memory from a previous load. A quick reload can therefore give a very different result from a cold start on the same machine. When measuring startup, record the drive type and whether the file was already cached. Measure any first-time download or conversion separately.

## Waiting for the first part of the reply

**Prefill** is when the model reads the prompt. A prompt may include chat history, instructions, or pasted text as well as the latest message. More text usually means a longer wait before the reply starts.

The model reads text in **tokens**. A token can be a whole word, part of a word, or punctuation. For prefill, the examples below report seconds to the first token so you can see how long the initial wait was.

## Streaming the reply

**Decode** is when the model generates the reply, one token at a time. Decode speed is measured in **tokens per second**. Higher numbers mean the reply appears faster.

## Fitting the model in GPU memory

**VRAM** is the memory on the graphics card. The model uses it for the model data, temporary work, and a cache for the text it has already processed.

**Peak VRAM** is the most GPU memory used during a run. Leave room for the rest of your Unity app, which shares the same GPU. Start with a small model and check memory use in the scene where it will run, using prompts close to what players will send.

On Windows, Direct3D 11 and Direct3D 12 can differ in speed and peak GPU memory, especially for long prompts. If your app is close to the GPU's memory limit, compare both with the same model and prompt in your own build.

## How the cache affects speed and memory

The **KV cache** saves work the model has already done on earlier tokens. As the model adds to its reply, it can reuse that work. If your app keeps the cache between chat turns, the model can also reuse the part of the prompt that matches what it already processed.

- A **dynamic cache** starts small and grows as the model processes more text. Copying data into a larger buffer takes time and can briefly use extra memory.
- A **static cache** reserves room for a set number of tokens and writes each new entry into that space. That can speed up long replies. Reserving much more room than you need uses extra VRAM and can slow generation.

The two caches can have similar peak VRAM when the static capacity is close to the number of tokens the dynamic cache actually holds. Peak VRAM also includes the model and its temporary GPU buffers.

See [how to reuse a cache between turns](generating-text.md#reuse-the-cache-between-turns).

## Example measurements

| Model file | Wait for first token | Decode speed | Peak extra VRAM |
|---|---:|---:|---:|
| Qwen3 8B Q8_0 (GGUF) | 7.1 s | 27 tokens/s | 8.8 GB |
| Qwen3 14B IQ4_XS (GGUF) | 11.2 s | 13.9 tokens/s | 8.1 GB |

Decode speed and peak extra VRAM were measured after a short prompt. Peak extra VRAM is the increase above idle. The wait for the first token was measured separately with a prompt of about 2,000 tokens. The 14B file stores model data at lower precision, which helps explain its lower memory use.

Measured on November 27, 2026, in Unity 6000.6.4f1 on an NVIDIA GeForce RTX 3060 (12 GB) with an Intel Core i7-4790K, using Direct3D 12 and the GPU Compute backend.
