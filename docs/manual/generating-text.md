# Generating text

[Load a model and its tokenizer](loading-models.md) once, then use them for each request. The model generates new text from the prompt you send. Running an already trained model this way is called **inference**.

## Send a message and read the reply

Pass messages in order. A **user** message is a request. An **assistant** message is a previous reply. A **system** message can give instructions to a model whose chat template supports that role.

```csharp
var messages = new List<ChatMessage> {
    ChatMessage.System("You name places in a cozy fantasy game."),
    ChatMessage.User("Give me three names for a mountain village."),
};

string prompt = tokenizer.ApplyChatTemplate(messages, addGenerationPrompt: true);
int[] promptIds = tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();

var config = new GenerationConfig { MaxNewTokens = 64 };
var streamer = new TextStreamer(tokenizer, piece => Debug.Log(piece), skipPrompt: true);
int[] sequence = await model.GenerateAsync(promptIds, config, streamer);

string reply = tokenizer.Decode(sequence.Skip(promptIds.Length), skipSpecialTokens: true);
messages.Add(ChatMessage.Assistant(reply));
```

- `ApplyChatTemplate` adds the markers the model expects for message roles. `addGenerationPrompt: true` asks the template to mark where the reply begins. Use `addSpecialTokens: false` when encoding so the tokenizer leaves those markers as formatted.
- `TextStreamer` delivers pieces of the reply as text. Use a fresh streamer for each reply and append each piece to the same UI element.
- The returned sequence contains the prompt followed by the new tokens. Skip the prompt tokens when you want the complete reply as a string. If you only need that string, you can omit the streamer.

In Unity, use `GenerateAsync` to let the app continue updating during generation. Give it a `cancellationToken` so users can stop a reply or leave the scene. The synchronous `Generate` call waits for the entire reply. Finish or cancel the current generation before starting another on the same model.

## Continue a conversation

Keep the messages in your app. For the next turn, add the user's next message to the list and apply the chat template to the updated list again.

The **context window** is how much text the model can handle at once, measured in tokens. The input and the reply share this space. For a long chat, keep enough room for the reply by removing older turns or carrying forward a shorter summary. Use the model's published context limit and test the prompt lengths your target hardware can handle.

## Control reply length and variety

Start with `MaxNewTokens` to cap the reply length. The model can finish earlier when it generates a token that marks the end of the reply.

Model publishers can supply their own generation defaults in `generation_config.json`. Read `model.GenerationConfig` to see the loaded settings. A per-call `GenerationConfig` inherits model settings for properties at their library defaults. This also applies if you explicitly assign a library default to a property on that per-call object.

| Setting | What it changes |
|---|---|
| `MaxNewTokens` | Caps the reply. `MaxLength` caps the prompt and reply combined when `MaxNewTokens` is unset. |
| `DoSample` | Sampling lets the model choose among likely next tokens. Greedy decoding chooses the most likely token each time. |
| `Temperature` | With sampling enabled, lower values make likely choices more dominant. Higher values allow more variety. |
| `TopK` and `TopP` | Limit the choices when sampling. Start with the settings the model's publisher provides. |
| `PromptLookupNumTokens` | Speeds up greedy replies that repeat the prompt, such as code edits. The reply does not change. See [faster replies that repeat the prompt](performance.md#faster-replies-that-repeat-the-prompt). |

Some chat templates also accept model-specific options. For example, Qwen3 templates can read `enable_thinking` from the `kwargs` argument of `ApplyChatTemplate`. See the model's documentation for the options its template supports.

## Reuse the cache between turns

Generation uses a cache to save work on earlier tokens. If you pass a cache to each call, the next turn can reuse work on the part of its prompt that starts with exactly the same tokens. Your app still keeps and formats the conversation messages.

Create one cache per conversation with `model.CreateCache()` or, for models that report `SupportsStaticCache`, `model.CreateStaticCache(capacity)`. Pass it as the `cache` argument to `GenerateAsync`. Size a static cache for the longest prompt plus reply you expect to run, and dispose of the cache when the conversation ends.

If the prompt changes earlier in the conversation, a static cache that supports trimming can keep the matching start and drop the rest. A dynamic cache or a cache for a model with linear attention, such as Qwen3.5, needs the new prompt to extend what is cached to reuse it. When a chat template changes earlier messages, reuse may be reduced. See [how the cache affects speed and memory](performance.md#how-the-cache-affects-speed-and-memory).

## Tune frame time and long prompts

If text generation competes with rendering, `model.Pacing` lets you limit how much scheduling work `GenerateAsync` does per frame on the GPU backend. `SpreadStepsOverFrames` can spread a long step across frames. Measure frame times in the scene where the model will run.

`PrefillChunkSize` controls how many input tokens the model reads at a time. Smaller chunks can lower peak GPU memory for long prompts. See [Performance](performance.md) for what to measure on your hardware.
