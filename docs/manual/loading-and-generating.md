# Get started

Transformers runs text generation models inside Unity. You can try a model in the sample scene, then use the same C# API in your own game or app.

## Install Transformers

You need Unity 6.3 (6000.3) or newer. Unity Package Manager installs Unity Inference Engine and AI Model Hub as dependencies.

1. In **Edit > Project Settings > Package Manager**, add a scoped registry named `OpenUPM`. Set the URL to `https://package.openupm.com` and the scope to `tools.doji`.
2. Open **Window > Package Management > Package Manager**, select **My Registries**, and install **Transformers** (`tools.doji.transformers`).

If you use the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html), run `openupm add tools.doji.transformers` from your Unity project folder.

## Try the sample

1. Select **Transformers** in Package Manager and import **Text Generation Sample** from the **Samples** tab.
2. Open the `TextGenerationSample` scene and enter Play Mode.
3. Choose **SmolLM2-135M-Instruct**, send a message, and watch the reply appear.

The sample lists its models in AI Model Hub. In the 0.2.0 release, accept the setup prompt to download the default models. You can enable more in AI Model Hub. You can also dismiss the prompt and choose one model in Play Mode to download just that model.

## Choose a model

A **language model** takes text and predicts what should come next. Use an instruction-tuned model for chat or commands. These models are trained to follow requests and often have names ending in **Instruct** or **Chat**.

SmolLM2-135M-Instruct is a small model you can use to try the workflow. Different model files vary in reply quality, speed, and GPU memory use. See [Loading models](loading-models.md) for supported formats and [Performance](performance.md) for examples.

## Generate a reply from C#

Save the following script as `GenerateReply.cs`, attach it to a GameObject, and enter Play Mode. Approve the model download if AI Model Hub prompts you. The reply appears in pieces in the Unity Console.

```csharp
using System.Linq;
using Doji.AI.Transformers;
using UnityEngine;

public sealed class GenerateReply : MonoBehaviour
{
    private async void Start()
    {
        const string modelId = "julienkay/SmolLM2-135M-Instruct-sentis-float16";
        var tokenizer = await AutoTokenizer.FromPretrainedAsync(modelId);
        using var model = await AutoModelForCausalLM.FromPretrainedAsync(modelId);

        var messages = new[] { ChatMessage.User("Give me three names for a mountain village.") };
        string prompt = tokenizer.ApplyChatTemplate(messages, addGenerationPrompt: true);
        int[] inputIds = tokenizer.Encode(prompt, addSpecialTokens: false).InputIds.ToArray();

        var streamer = new TextStreamer(tokenizer, piece => Debug.Log(piece), skipPrompt: true);
        await model.GenerateAsync(inputIds, new GenerationConfig { MaxNewTokens = 64 }, streamer);
    }
}
```

The **chat template** formats the messages the way this model expects. The **tokenizer** turns the formatted prompt into the numbers the model reads. As the model generates more numbers, the **streamer** turns them back into text for your app.

In a chat UI, append each streamed piece to the same reply. To run more than one prompt, keep the model loaded and dispose of it when the chat closes. See [Generating text](generating-text.md) for chat history, cancellation, and reply length.
