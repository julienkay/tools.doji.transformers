# Loading models

Use the same model source for `AutoTokenizer` and `AutoModelForCausalLM`. The tokenizer defines how the model reads and writes text. Its token numbers must match what the model learned during training.

## Load from Hugging Face

Pass the repository ID to both loaders. [AI Model Hub](https://docs.doji-tech.com/tools.doji.model-hub/) downloads the files the model needs and keeps them on your machine for later use.

```csharp
using Doji.AI.Transformers;

const string modelId = "julienkay/SmolLM2-135M-Instruct-sentis-float16";
var tokenizer = await AutoTokenizer.FromPretrainedAsync(modelId);
using var model = await AutoModelForCausalLM.FromPretrainedAsync(modelId);
```

When the repository contains GGUF files, pass the filename you want as `ggufFile` to both calls. For example, use the repository `ggml-org/Qwen3.5-0.8B-GGUF` with `ggufFile: "Qwen3.5-0.8B-Q8_0.gguf"`. This selects a particular copy of the model from the files offered by the publisher.

## Load from disk

- **Model folder.** Pass the folder path to both `FromPretrainedAsync` calls. For a Sentis model, the folder needs `model.sentis` and the matching configuration and tokenizer files. For a GGUF file in a folder, pass its filename as `ggufFile` to both calls.
- **GGUF file.** If you have the full path, pass it to both `AutoTokenizer.FromGguf(path)` and `AutoModelForCausalLM.FromGguf(path)`.

The model uses GPU Compute by default. The model loader also takes a `backend` argument. Check performance with your target hardware and model.

## Check model compatibility

| Format | What to look for |
|---|---|
| Sentis | A Unity-ready `model.sentis` file with matching model and tokenizer files. Transformers prefers `model.sentis` when a repository contains both a Sentis model and an ONNX export. |
| ONNX | A compatible `model.onnx` exported with the inputs and outputs of an Optimum causal language model. AI Model Hub prepares ONNX models from Hugging Face for Unity. Use a converted Sentis file for a local model folder. |
| GGUF | A checkpoint for a supported model family. The package reads its model settings and tokenizer from the same file. |

Supported families include Llama (including SmolLM2), Phi-3, Qwen2 (including Qwen2.5), Qwen3, and the text model of Qwen3.5. The current source also supports MiniCPM5 MoE in GGUF.

Model files come in different sizes. **Quantization** stores the model's learned numbers at lower precision, which can reduce download size and GPU memory use. Try the file you plan to ship and check both its replies and its [performance](performance.md).

## Do not save loaded models

Do not save a model from `AutoModelForCausalLM.FromGguf` or `FromPretrained` with `ModelWriter.Save`. To run faster, these models use custom operators of tools.doji.sentis-utils (for example `Rotary`, `CacheUpdate`, `ScaledDotProductAttention`). The saved file is a valid `.sentis` file, but it loads only in projects that have tools.doji.sentis-utils installed, in the same version: the custom operators can change between versions. Keep the original Sentis, ONNX or GGUF file instead, and load it again.

## Use your own model in the sample

Add a Hugging Face repository to AI Model Hub, then add its ID to the scene's **Models** list. For a hosted GGUF file, use `owner/repo/file.gguf`. For a local GGUF file, use an absolute path or a path relative to `StreamingAssets`.

The current source also includes **Window > AI > Text Generation**. Choose a model there from the models that AI Model Hub has downloaded for the project. The list shows only models that this package can load as text generators. It leaves out the models of other packages, such as image models.

## Include a model in a build

Use the **In builds** setting in AI Model Hub to bundle a Hugging Face model with your player or download it on first use. Both options run the model on the player's device. See the [AI Model Hub build guide](https://docs.doji-tech.com/tools.doji.model-hub/manual/getting-started-project-users.html#builds).
