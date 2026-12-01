"""Reference data of the chat template tests: chats rendered by transformers' apply_chat_template.

  python make_chat_template_references.py qwen3_5

qwen3_5: the template of Qwen/Qwen3.5-0.8B (from the tiny test model doji-tech/tiny-random-Qwen3_5ForCausalLM-onnx,
which has the template of the model). It trims the content of each message, moves the thinking block of an assistant
message out of its content, keeps it only for the assistant messages after the last user query, and renders tool
messages as tool responses in a user message. Also: reasoning_content, tool calls with tools, and content blocks.
The tokenizer comes from the Hugging Face cache (set HF_HOME to the cache folder). Writes
Tests/Editor/Resources/qwen3_5_chat_template.json.
"""
import argparse
import json
import os

RESOURCES = os.path.join(os.path.dirname(__file__), "..", "..", "tools.doji.transformers", "Tests", "Editor", "Resources")

THOUGHT = "<think>\nThe user asks about France.\n</think>\n\nParis."

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Gets the weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city."}}, "required": ["city"]}}}

QWEN3_5_CHATS = [
    # (messages, add_generation_prompt, enable_thinking[, tools])
    ([{"role": "user", "content": "What is the capital of France?"}], True, False),
    ([{"role": "user", "content": "What is the capital of France?"}], True, True),
    ([{"role": "system", "content": "  You are helpful.\n"}, {"role": "user", "content": "\n Hi there  "}], True, False),
    # Earlier turns: the thinking block of an assistant message before the last user query is dropped.
    ([{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": THOUGHT},
      {"role": "user", "content": "And of Spain?"}], True, False),
    ([{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": THOUGHT},
      {"role": "user", "content": "And of Spain?"}], True, True),
    # After the last user query, the thinking block stays, and an assistant message without one gets an empty one.
    ([{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": THOUGHT}], False, False),
    ([{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "  Paris.  "}], False, False),
    # Whitespace inside and around the thinking block, and text before <think>.
    ([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Note<think>\n\n  step one\n\n</think>\n\n\nHello!\n"}], False, False),
    # An opening <think> without </think> stays in the content.
    ([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "<think>\nunfinished"}, {"role": "user", "content": "Go on"}], True, False),
    # Tool messages: consecutive ones share one user message. A user message that is only a tool response is not the
    # last query, so the assistant message after the real query keeps its thinking block.
    ([{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "<think>\nCall the tool.\n</think>\n\nLet me check."},
      {"role": "tool", "content": "{\"temp\": 20}"}, {"role": "tool", "content": " {\"rain\": false} "}], True, False),
    ([{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "<think>\nCall the tool.\n</think>\n\nLet me check."},
      {"role": "user", "content": "<tool_response>\n{\"temp\": 20}\n</tool_response>"}, {"role": "assistant", "content": "It is 20 degrees."}], False, False),
    ([{"role": "user", "content": "Weather?"}, {"role": "tool", "content": "sunny"}, {"role": "assistant", "content": "Sunny."}], True, False),
    # The reasoning in its own field instead of a thinking block in the content.
    ([{"role": "user", "content": "What is the capital of France?"},
      {"role": "assistant", "content": "Paris.", "reasoning_content": "The user asks about France."}], False, False),
    # Tools, and an assistant message with a tool call.
    ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}], True, False, [WEATHER_TOOL]),
    ([{"role": "user", "content": "Weather in Paris?"},
      {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
      {"role": "tool", "content": "{\"temp\": 20}"}], True, False, [WEATHER_TOOL]),
    # Content as a list of blocks.
    ([{"role": "user", "content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]}], True, False),
]


def qwen3_5(_):
    import glob
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer
    # The test pins a revision of the repository, so the cache has that snapshot and no "main" ref.
    folder = glob.glob(os.path.join(HF_HUB_CACHE, "models--doji-tech--tiny-random-Qwen3_5ForCausalLM-onnx", "snapshots", "*"))[0]
    tokenizer = AutoTokenizer.from_pretrained(folder)
    chats = []
    for messages, add_generation_prompt, enable_thinking, *tools in QWEN3_5_CHATS:
        tools = tools[0] if tools else None
        text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                             enable_thinking=enable_thinking, tokenize=False)
        chats.append({"messages": messages, "tools": tools, "add_generation_prompt": add_generation_prompt,
                      "enable_thinking": enable_thinking, "text": text})
    errors = []
    for messages in ([{"role": "system", "content": "Only a system message."}],
                     [{"role": "user", "content": "Hi"}, {"role": "system", "content": "Late system message."}]):
        try:
            tokenizer.apply_chat_template(messages, tokenize=False)
            raise AssertionError("the template accepted " + json.dumps(messages))
        except Exception as e:
            if isinstance(e, AssertionError):
                raise
            errors.append({"messages": messages, "error": str(e)})
    path = os.path.join(RESOURCES, "qwen3_5_chat_template.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"template": tokenizer.chat_template, "chats": chats, "errors": errors}, f, ensure_ascii=False, indent=1)
    print("wrote", len(chats), "chats and", len(errors), "errors to", path)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("qwen3_5").set_defaults(run=qwen3_5)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
