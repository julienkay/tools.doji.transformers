"""
Exports Llama-style causal language models to plain ONNX for Unity Inference Engine, builds the tiny test
model of the Unity transformers package, and writes its reference data.

The official ONNX exports on the Hugging Face Hub (for example onnx/model.onnx of SmolLM2) use com.microsoft
contrib ops (GroupQueryAttention, RotaryEmbedding, SkipSimplifiedLayerNormalization) that Unity Inference
Engine cannot import. This script exports with torch.onnx (TorchScript, opset 17), which writes standard ops only.

One model runs every step, the prompt and each new token, with the inputs and outputs of optimum exports:

  inputs   input_ids [batch, seq] int64, attention_mask [batch, past + seq] int64, position_ids [batch, seq] int64,
           past_key_values.{i}.key / past_key_values.{i}.value [batch, kv_heads, past, head_dim] float32
  outputs  logits [batch, seq, vocab], present.{i}.key / present.{i}.value [batch, kv_heads, past + seq, head_dim]

The tiny test models have random weights in the architecture of a real model (Llama, Phi-3, Qwen3.5) and its
tokenizer, so the tests run the tokenizer files of a real model.

Qwen3.5 mixes full attention with linear attention layers, whose inputs and outputs hybrid.py describes.

Usage:
  python make_models.py export <model id or folder> <out folder> [--dtype float16]
  python make_models.py tiny <out folder> [--arch llama|phi3|qwen3_5|qwen3|qwen2|phi3_longrope|llama_linear|qwen2_yarn|llama_wide] [--no-onnx]
  python make_models.py references <tiny onnx folder> [--arch llama|phi3|qwen3_5|qwen3]
  python make_models.py gguf-references <tiny torch folder> <folder of model-{f32,bf16,q8_0}.gguf> [--arch qwen3_5] [--f32]
  python make_models.py gguf-random <f32 gguf> <out gguf> --type IQ4_NL|IQ4_XS|IQ2_XXS|IQ2_XS|IQ2_S|IQ3_XXS|IQ3_S|IQ1_S|IQ1_M|MXFP4|TQ1_0|TQ2_0 [--seed 0]
  python make_models.py gguf-file-references <tiny torch folder> <gguf file> <name> [--arch llama_wide]
  python make_models.py upload <folder> <repo id>
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

import hybrid

HERE = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.normpath(os.path.join(HERE, "..", "..", "tools.doji.transformers", "Tests", "Editor", "Resources"))

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"]
# Other tokenizer files that some models have, for example the sentencepiece model of Phi-3.
EXTRA_TOKENIZER_FILES = ["tokenizer.model", "added_tokens.json", "chat_template.jinja"]

# The tiny test models: random weights in the architecture of a real model, with its tokenizer. "prefix" names
# the reference files of the tests.
TINY = {
    "llama": dict(prefix="tiny_llama", tokenizer=("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac")),
    "phi3": dict(prefix="tiny_phi3", tokenizer=("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e")),
    "qwen3_5": dict(prefix="tiny_qwen3_5", tokenizer=("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")),
    # Only for the GGUF tests of the qwen3 architecture. The tokenizer of Qwen3.5 has the tokens of Qwen3 and more.
    "qwen3": dict(prefix="tiny_qwen3", tokenizer=("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17")),
    # Only for the GGUF tests of the qwen2 architecture: the biases of the query, key and value projections.
    "qwen2": dict(prefix="tiny_qwen2", tokenizer=("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")),
    # Only for the GGUF tests of LongRoPE: Phi-3 with the short and long factors of the long-context models.
    "phi3_longrope": dict(prefix="tiny_phi3_longrope", tokenizer=("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e")),
    # Only for the GGUF tests of rope scaling: the tiny Llama with linear scaling, the tiny Qwen2 with YaRN.
    "llama_linear": dict(prefix="tiny_llama_linear", tokenizer=("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac")),
    "qwen2_yarn": dict(prefix="tiny_qwen2_yarn", tokenizer=("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")),
    # Only for the GGUF tests of the weight types with blocks of 256 values: every row holds whole blocks.
    "llama_wide": dict(prefix="tiny_llama_wide", tokenizer=("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac")),
}


def tiny_config(arch):
    # Large weights spread the logits, so greedy decoding has clear winners and does not flip on rounding.
    if arch == "llama_linear":
        from transformers import LlamaConfig
        return LlamaConfig(
            vocab_size=49152, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=8192, rms_norm_eps=1e-5,
            tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=2, initializer_range=0.5,
            rope_parameters={"rope_type": "linear", "rope_theta": 100000.0, "factor": 4.0})
    if arch == "qwen2_yarn":
        # Head size 8, theta 10000 and an original context of 64 positions: the ramp of YaRN goes from frequency 0
        # (kept) over frequency 1 (half interpolated) to frequency 2 and up (interpolated). Attention factor 0.1 ln 4 + 1.
        from transformers import Qwen2Config
        return Qwen2Config(
            vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-6,
            tie_word_embeddings=True, bos_token_id=None, eos_token_id=151645, pad_token_id=151643, initializer_range=0.5,
            rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "original_max_position_embeddings": 64})
    if arch == "llama_wide":
        from transformers import LlamaConfig
        return LlamaConfig(
            vocab_size=49152, hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=8192, rope_theta=100000, rms_norm_eps=1e-5,
            tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=2, initializer_range=0.1)
    if arch == "llama":
        from transformers import LlamaConfig
        return LlamaConfig(
            vocab_size=49152, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=8192, rope_theta=100000, rms_norm_eps=1e-5,
            tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=2, initializer_range=0.5)
    if arch == "qwen3_5":
        # 3 linear attention layers and 1 full attention layer, with twice as many value heads as key heads in the
        # linear attention. The rotary embedding covers a quarter of each head, as in Qwen3.5.
        from transformers import Qwen3_5TextConfig
        return Qwen3_5TextConfig(
            vocab_size=248320, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
            linear_value_head_dim=8, linear_conv_kernel_dim=4, max_position_embeddings=8192, rms_norm_eps=1e-6,
            tie_word_embeddings=True, eos_token_id=248044, pad_token_id=248044, initializer_range=0.5,
            rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                             "mrope_section": [1, 1, 0], "mrope_interleaved": True})
    if arch == "qwen3":
        # The query and key norms of Qwen3, with a head size that is not hidden_size / num_attention_heads.
        from transformers import Qwen3Config
        return Qwen3Config(
            vocab_size=248320, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, max_position_embeddings=8192, rope_theta=1000000, rms_norm_eps=1e-6,
            tie_word_embeddings=True, eos_token_id=248044, pad_token_id=248044, initializer_range=0.5)
    if arch == "qwen2":
        from transformers import Qwen2Config
        return Qwen2Config(
            vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=8192, rope_theta=1000000, rms_norm_eps=1e-6,
            tie_word_embeddings=True, bos_token_id=None, eos_token_id=151645, pad_token_id=151643, initializer_range=0.5)
    from transformers import Phi3Config
    if arch == "phi3_longrope":
        # The prompt of 9 tokens is shorter than the original context of 12 positions, so it uses the short factors.
        # Greedy generation goes past it and uses the long factors. Context 48: attention factor sqrt(1 + ln 4 / ln 12).
        return Phi3Config(
            vocab_size=32064, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=4, max_position_embeddings=48, original_max_position_embeddings=12, rms_norm_eps=1e-5, tie_word_embeddings=False,
            bos_token_id=1, eos_token_id=32000, pad_token_id=32000, initializer_range=0.5,
            rope_parameters={"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 12,
                             "short_factor": [1.0, 1.5, 2.0, 3.0], "long_factor": [1.2, 4.0, 8.0, 16.0]})
    return Phi3Config(
        vocab_size=32064, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=4096, original_max_position_embeddings=4096, rope_theta=10000,
        rms_norm_eps=1e-5, tie_word_embeddings=False, bos_token_id=1, eos_token_id=32000, pad_token_id=32000,
        initializer_range=0.5)

# Texts for the tokenizer tests: digits, contractions, whitespace runs, unicode, emoji and special tokens.
TEXTS = [
    "Hello world!",
    "The year 2024 had 365 days, didn't it?",
    "  leading spaces,\ttabs\nand new lines\n\n",
    "Größe, naïve café, 東京, 😀",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n",
]
MESSAGES = [{"role": "user", "content": "What is the capital of France?"}]
NEW_TOKENS = 8


def load_model(model_id, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="eager").eval()


class Step(torch.nn.Module):
    """One step of a causal LM: new tokens in, logits and the grown KV cache out."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.layers = model.config.num_hidden_layers

    def forward(self, input_ids, attention_mask, position_ids, *past):
        from transformers import DynamicCache
        cache = DynamicCache()
        for i in range(self.layers):
            cache.update(past[2 * i], past[2 * i + 1], i)
        # The causal mask of transformers uses torch.vmap, which TorchScript cannot trace: pass a 4D additive mask.
        seq, total = input_ids.shape[1], attention_mask.shape[1]
        query = torch.arange(seq) + (total - seq)
        allowed = (torch.arange(total)[None, :] <= query[:, None])[None, None] & attention_mask[:, None, None, :].bool()
        dtype = self.model.dtype
        mask = torch.zeros(allowed.shape, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min)
        out = self.model(input_ids=input_ids, attention_mask=mask, position_ids=position_ids,
                         past_key_values=cache, use_cache=True)
        present = []
        for i in range(self.layers):
            layer = out.past_key_values.layers[i]
            present += [layer.keys, layer.values]
        return (out.logits, *present)


def kv_shape(config):
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return config.num_key_value_heads, head_dim


def export_onnx(model, path):
    config = model.config
    layers = config.num_hidden_layers
    heads, head_dim = kv_shape(config)
    past, seq = 2, 3
    past_kv = [torch.randn(1, heads, past, head_dim, dtype=model.dtype) for _ in range(2 * layers)]
    args = (torch.tensor([[11, 12, 13]]), torch.ones(1, past + seq, dtype=torch.int64),
            torch.arange(past, past + seq).unsqueeze(0), *past_kv)
    past_names = [f"past_key_values.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]
    present_names = [f"present.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]
    axes = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "total"},
            "position_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch", 1: "seq"}}
    axes.update({name: {0: "batch", 2: "past"} for name in past_names})
    axes.update({name: {0: "batch", 2: "total"} for name in present_names})
    with torch.no_grad():
        torch.onnx.export(Step(model), args, path, input_names=["input_ids", "attention_mask", "position_ids"] + past_names,
                          output_names=["logits"] + present_names, dynamic_axes=axes, opset_version=17, dynamo=False)


def pack_weights(path, weights):
    """Above 2 GB, torch writes each weight to a file of its own. Packs these files into one model.onnx_data, which
    AI Model Hub takes along with model.onnx."""
    folder = os.path.dirname(os.path.abspath(path))
    if not weights:
        return
    import onnx
    # Copies the files one by one and rewrites only the locations, so the weights are never all in memory.
    model = onnx.load(path, load_external_data=False)
    location = os.path.basename(path) + "_data"
    with open(os.path.join(folder, location), "wb") as data:
        for tensor in model.graph.initializer:
            if tensor.data_location != onnx.TensorProto.EXTERNAL:
                continue
            info = {entry.key: entry.value for entry in tensor.external_data}
            offset = data.tell()
            # Aligns each tensor to 4 KB, as onnx does for external data.
            if offset % 4096:
                data.write(b"\0" * (4096 - offset % 4096))
                offset = data.tell()
            with open(os.path.join(folder, info["location"]), "rb") as src:
                src.seek(int(info.get("offset", 0)))
                length = int(info["length"]) if "length" in info else None
                copied = 0
                while length is None or copied < length:
                    chunk = src.read(1 << 24 if length is None else min(1 << 24, length - copied))
                    if not chunk:
                        break
                    data.write(chunk)
                    copied += len(chunk)
            del tensor.external_data[:]
            for key, value in (("location", location), ("offset", str(offset)), ("length", str(copied))):
                entry = tensor.external_data.add()
                entry.key, entry.value = key, value
    onnx.save_model(model, path)
    for name in weights:
        os.remove(os.path.join(folder, name))


class OnnxLM:
    """Runs an exported model in onnxruntime, one step at a time, like the Unity package."""

    def __init__(self, path, config):
        import onnxruntime
        self.session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.layers = config.num_hidden_layers
        self.heads, self.head_dim = kv_shape(config)

    def run(self, input_ids, past=None):
        past = past or [np.zeros((1, self.heads, 0, self.head_dim), np.float32)] * (2 * self.layers)
        p, s = past[0].shape[2], len(input_ids)
        feed = {"input_ids": np.array([input_ids], np.int64), "attention_mask": np.ones((1, p + s), np.int64),
                "position_ids": np.arange(p, p + s, dtype=np.int64)[None]}
        feed.update({f"past_key_values.{i}.{kind}": past[2 * i + j] for i in range(self.layers)
                     for j, kind in enumerate(("key", "value"))})
        out = self.session.run(None, feed)
        return out[0], out[1:]

    def greedy(self, input_ids, new_tokens):
        logits, past = self.run(input_ids)
        tokens = []
        for _ in range(new_tokens):
            tokens.append(int(logits[0, -1].argmax()))
            logits, past = self.run(tokens[-1:], past)
        return tokens


def check_export(model, path):
    """Checks that the ONNX model computes what the torch model computes, for prompt and decode steps."""
    lm = OnnxLM(path, model.config)
    prompt = list(range(20, 27))
    with torch.no_grad():
        expected = model(torch.tensor([prompt])).logits[0].numpy()
    logits, past = lm.run(prompt[:4])
    logits2, _ = lm.run(prompt[4:], past)
    actual = np.concatenate([logits[0], logits2[0]])
    error = np.abs(actual - expected).max()
    print(f"max logits error vs torch: {error:.2e}")
    assert error < 1e-3 * max(1.0, np.abs(expected).max()), error
    with torch.no_grad():
        generated = model.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False)[0, len(prompt):].tolist()
    assert lm.greedy(prompt, NEW_TOKENS) == generated, "greedy generation differs from torch"


def copy_files(model_id, out, files):
    from huggingface_hub import hf_hub_download
    for name in files:
        if os.path.isdir(model_id):
            src = os.path.join(model_id, name)
            if not os.path.exists(src):
                continue
        else:
            try:
                src = hf_hub_download(model_id, name)
            except Exception:
                continue
        shutil.copy(src, os.path.join(out, name))


def export(args):
    os.makedirs(args.out, exist_ok=True)
    # float16 halves the memory of the export, for models of a few billion parameters. The weights, the KV cache
    # and the logits are then float16 too. onnxruntime on the CPU does not run every float16 op: check those in Unity.
    float16 = getattr(args, "dtype", "float32") == "float16"
    model = load_model(args.model, torch.float16 if float16 else torch.float32)
    path = os.path.join(args.out, "model.onnx")
    folder = os.path.dirname(os.path.abspath(path))
    before = set(os.listdir(folder))
    if hybrid.is_hybrid(model.config):
        hybrid.export_onnx(model, path)
    else:
        export_onnx(model, path)
    pack_weights(path, set(os.listdir(folder)) - before - {os.path.basename(path)})
    copy_files(args.model, args.out, ["config.json", "generation_config.json"] + TOKENIZER_FILES + EXTRA_TOKENIZER_FILES)
    if hybrid.is_hybrid(model.config):
        hybrid.check_export(model, NEW_TOKENS)
    elif not float16:
        check_export(model, path)
    print("exported", path)


def tiny(args):
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, GenerationConfig
    torch.manual_seed(0)
    config = tiny_config(args.arch)
    model = AutoModelForCausalLM.from_config(config).eval()
    torch_dir = os.path.join(args.out, "torch")
    model.save_pretrained(torch_dir)
    GenerationConfig(bos_token_id=getattr(config, "bos_token_id", None), eos_token_id=config.eos_token_id,
                     pad_token_id=config.pad_token_id).save_pretrained(torch_dir)
    repo, revision = TINY[args.arch]["tokenizer"]
    for name in TOKENIZER_FILES + EXTRA_TOKENIZER_FILES:
        try:
            src = hf_hub_download(repo, name, revision=revision)
        except Exception:
            continue
        shutil.copy(src, os.path.join(torch_dir, name))
    if not args.no_onnx:
        export(argparse.Namespace(model=torch_dir, out=os.path.join(args.out, "onnx")))
    margins(load_model(torch_dir))


def margins(model):
    """Prints the smallest gap between the best and second-best logit while generating, to see that greedy is stable."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model.name_or_path)
    ids = tokenizer.encode(tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False))
    with torch.no_grad():
        out = model.generate(torch.tensor([ids]), max_new_tokens=NEW_TOKENS, do_sample=False,
                             output_scores=True, return_dict_in_generate=True)
    gaps = [float(s[0].topk(2).values.diff().abs()) for s in out.scores]
    print("smallest top-2 logit gap:", min(gaps))


def write(name, values):
    os.makedirs(RESOURCES, exist_ok=True)
    with open(os.path.join(RESOURCES, name + ".txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(repr(float(v)) if isinstance(v, float) else str(v) for v in values))


def references(args):
    """Reference data of the tests: the tokenizer of transformers, and onnxruntime on the exact ONNX file Unity loads."""
    from transformers import AutoTokenizer
    root = args.tiny
    prefix = TINY[args.arch]["prefix"]
    tokenizer = AutoTokenizer.from_pretrained(root)
    cases = []
    for text in TEXTS:
        ids = tokenizer.encode(text)
        cases.append({"text": text, "ids": ids, "decoded": tokenizer.decode(ids), "decoded_skip_special": tokenizer.decode(ids, skip_special_tokens=True)})
    chat = tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False)
    with open(os.path.join(RESOURCES, prefix + "_tokenizer.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cases": cases, "messages": MESSAGES, "chat": chat}, f, ensure_ascii=False, indent=1)

    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(root)
    if hybrid.is_hybrid(config):
        # onnxruntime cannot run the GatedDeltaRule node: the export module runs in torch instead.
        lm = hybrid.TorchLM(load_model(os.path.join(root, "..", "torch")))
    else:
        lm = OnnxLM(os.path.join(root, "model.onnx"), config)
    prompt = tokenizer.encode(chat)
    logits, _ = lm.run(prompt)
    write(prefix + "_prompt_ids", prompt)
    write(prefix + "_last_logits", [float(x) for x in logits[0, -1, :64]])
    generated = lm.greedy(prompt, NEW_TOKENS)
    write(prefix + "_greedy", generated)
    if os.path.exists(os.path.join(root, "..", "torch")):
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(os.path.join(root, "..", "torch"))
        with torch.no_grad():
            expected = model.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False)[0, len(prompt):].tolist()
        assert generated == expected, (generated, expected)
    print("wrote references to", RESOURCES, "greedy:", generated)


def gguf_references(args):
    """Reference data of the GGUF tests: transformers with the weights rounded as the GGUF file and Unity round them.

    The GGUF files come from convert_hf_to_gguf.py of llama.cpp on the torch folder of the tiny model (with --no-mtp
    and --outtype f32, bf16 or q8_0). A file that is not F32 holds its matrices (the embedding and the linear
    weights) as BF16 or Q8_0, which gguf-py rounds as the converter does. Unity converts BF16 to float16 and keeps
    Q8_0 in its blocks (BlockQuant of sentis-utils), which compute with the dequantized values. The other tensors stay
    float32. The F32 file holds the weights of the tiny model; its data is written for the models whose tests have no
    other reference data (--f32).
    """
    import gguf
    from gguf import quants
    from transformers import AutoTokenizer
    prefix = TINY[args.arch]["prefix"]
    tokenizer = AutoTokenizer.from_pretrained(args.torch)
    prompt = tokenizer.encode(tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False))
    write(prefix + "_prompt_ids", prompt)
    outtypes = [("bf16", gguf.GGMLQuantizationType.BF16), ("q8_0", gguf.GGMLQuantizationType.Q8_0)]
    if args.f32:
        outtypes.insert(0, ("f32", gguf.GGMLQuantizationType.F32))
    for outtype, qtype in outtypes:
        reader = gguf.GGUFReader(os.path.join(args.gguf, f"model-{outtype}.gguf"))
        types = {t.name: t.tensor_type for t in reader.tensors}
        assert types["token_embd.weight"] == qtype and types["blk.0.attn_norm.weight"] == gguf.GGMLQuantizationType.F32, types
        model = load_model(args.torch)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.ndim == 2 and outtype != "f32":
                    rounded = torch.from_numpy(quants.dequantize(quants.quantize(param.numpy(), qtype), qtype))
                    param.copy_(rounded.half().float() if outtype == "bf16" else rounded)
            # Check the rounding against the file for tensors that the converter does not reorder.
            table = model.model.embed_tokens.weight.numpy()
            tensor = next(t for t in reader.tensors if t.name == "token_embd.weight")
            from_file = np.array(quants.dequantize(tensor.data, qtype)).reshape(table.shape)
            from_file = torch.from_numpy(from_file)
            from_file = from_file.half().float() if outtype == "bf16" else from_file
            assert np.array_equal(from_file.numpy(), table), "the embedding differs from the file"
        if hybrid.is_hybrid(model.config):
            lm = hybrid.TorchLM(model)
            logits, _ = lm.run(prompt)
            generated = lm.greedy(prompt, NEW_TOKENS)
        else:
            with torch.no_grad():
                logits = model(torch.tensor([prompt])).logits.numpy()
                generated = model.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False)[0, len(prompt):].tolist()
        name = f"{prefix}_gguf_{outtype}"
        write(name + "_last_logits", [float(x) for x in logits[0, -1, :64]])
        write(name + "_greedy", generated)
        print("wrote", name, "greedy:", generated)


# Offsets of the float16 scales d in a block of each type that gguf-random writes. IQ1_M holds d in the top 4 bits
# of its 4 uint16 scales instead (set_scale).
RANDOM_SCALES = {"IQ4_NL": [0], "IQ4_XS": [0], "IQ2_XXS": [0], "IQ2_XS": [0], "IQ2_S": [0], "IQ3_XXS": [0], "IQ3_S": [0], "IQ1_S": [0], "IQ1_M": [], "MXFP4": [], "TQ1_0": [52], "TQ2_0": [64]}


def gguf_random(args):
    """Writes a copy of a GGUF file whose matrices (the embedding and the linear weights) hold random blocks of a type.

    gguf-py has no quantizer for most weight types. Random bytes are valid blocks of these types, and the float16
    scale d of each block is set so that the values of a tensor have the standard deviation of the source tensor.
    Each row holds whole blocks. The other tensors and the metadata stay as they are. The reference data comes from
    transformers, which loads the file with the dequantization of gguf-py (gguf-file-references).
    """
    import gguf
    qtype = gguf.GGMLQuantizationType[args.type]
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    reader = gguf.GGUFReader(args.source)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    writer = gguf.GGUFWriter(args.out, arch=arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        sub_type = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), field.types[0], sub_type=sub_type)
    rng = np.random.default_rng(args.seed)

    def set_scale(raw, d):
        for o in RANDOM_SCALES[args.type]:
            raw[:, o:o + 2] = np.frombuffer(d.tobytes(), dtype=np.uint8)
        if args.type == "MXFP4":
            # An E8M0 exponent in byte 0: the power of two nearest to d (the values of MXFP4 are doubled).
            raw[:, 0] = np.uint8(128 + round(np.log2(float(d))))
        if args.type == "IQ1_M":
            bits = int(d.view(np.uint16))
            for i in range(4):
                raw[:, 49 + 2 * i] = (raw[:, 49 + 2 * i] & 0x0F) | (((bits >> (4 * i)) & 0xF) << 4)

    for tensor in reader.tensors:
        assert tensor.tensor_type == gguf.GGMLQuantizationType.F32, (tensor.name, tensor.tensor_type)
        data = np.array(tensor.data, dtype=np.float32)
        if data.ndim != 2:
            writer.add_tensor(tensor.name, data)
            continue
        rows, cols = data.shape
        assert cols % block == 0, (tensor.name, data.shape)
        raw = rng.integers(0, 256, size=(rows * cols // block, size), dtype=np.uint8)
        if args.type == "TQ2_0":
            # Only the crumbs 0, 1 and 2 are ternary values; random bytes would also hold 3 (the value 2).
            crumbs = rng.integers(0, 3, size=(raw.shape[0], 64, 4), dtype=np.uint8)
            raw[:, :64] = (crumbs << np.array([0, 2, 4, 6], dtype=np.uint8)).sum(axis=-1, dtype=np.uint8)
        set_scale(raw, np.float16(1))
        unit = gguf.quants.dequantize(raw.reshape(-1), qtype)
        set_scale(raw, np.float16(data.std() / unit.std()))
        writer.add_tensor(tensor.name, raw.reshape(rows, cols // block * size), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print("wrote", args.out)


def gguf_file_references(args):
    """Reference data of a GGUF file from transformers, which dequantizes its tensors with gguf-py.

    Unity keeps the blocks of the file on the device (BlockQuant of sentis-utils) and computes with the same
    dequantized values.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    prefix = TINY[args.arch]["prefix"]
    tokenizer = AutoTokenizer.from_pretrained(args.torch)
    prompt = tokenizer.encode(tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, tokenize=False))
    write(prefix + "_prompt_ids", prompt)
    folder, file = os.path.split(os.path.abspath(args.gguf))
    model = AutoModelForCausalLM.from_pretrained(folder, gguf_file=file, dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        out = model.generate(torch.tensor([prompt]), max_new_tokens=NEW_TOKENS, do_sample=False,
                             output_scores=True, return_dict_in_generate=True)
        logits = model(torch.tensor([prompt])).logits.numpy()
    generated = out.sequences[0, len(prompt):].tolist()
    name = f"{prefix}_gguf_{args.name}"
    write(name + "_last_logits", [float(x) for x in logits[0, -1, :64]])
    write(name + "_greedy", generated)
    gap = min(float(s[0].topk(2).values.diff().abs()) for s in out.scores)
    print("wrote", name, "greedy:", generated, "smallest top-2 logit gap:", gap)


def upload(args):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(args.repo, exist_ok=True)
    info = api.upload_folder(repo_id=args.repo, folder_path=args.folder, commit_message="Upload plain ONNX export for Unity")
    print("commit", info.oid)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export"); p.add_argument("model"); p.add_argument("out")
    p.add_argument("--dtype", choices=["float32", "float16"], default="float32"); p.set_defaults(run=export)
    p = sub.add_parser("tiny"); p.add_argument("out"); p.add_argument("--arch", choices=list(TINY), default="llama")
    p.add_argument("--no-onnx", action="store_true", help="only the torch folder, for models with GGUF tests only")
    p.set_defaults(run=tiny)
    p = sub.add_parser("references"); p.add_argument("tiny"); p.add_argument("--arch", choices=list(TINY), default="llama")
    p.set_defaults(run=references)
    p = sub.add_parser("gguf-references"); p.add_argument("torch"); p.add_argument("gguf")
    p.add_argument("--arch", choices=list(TINY), default="qwen3_5"); p.add_argument("--f32", action="store_true")
    p.set_defaults(run=gguf_references)
    p = sub.add_parser("gguf-random"); p.add_argument("source"); p.add_argument("out")
    p.add_argument("--type", choices=list(RANDOM_SCALES), required=True); p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=gguf_random)
    p = sub.add_parser("gguf-file-references"); p.add_argument("torch"); p.add_argument("gguf"); p.add_argument("name")
    p.add_argument("--arch", choices=list(TINY), default="llama_wide"); p.set_defaults(run=gguf_file_references)
    p = sub.add_parser("upload"); p.add_argument("folder"); p.add_argument("repo"); p.set_defaults(run=upload)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
