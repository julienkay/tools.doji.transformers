# Jinja chat templates

`ApplyChatTemplate` renders the model's chat template with a Jinja interpreter in C#. The goal is the same text as transformers' `apply_chat_template(..., tokenize=False)`, which renders with Python Jinja. The interpreter is in `Runtime/Scripts/TokenizationUtilsBase/Jinja/`, namespace `Doji.AI.Transformers.Jinja`. It is internal: the public surface is `ApplyChatTemplate`, `GetChatTemplate` and the `TemplateError` classes.

## Why a port, and why inside this package

Chat templates of current models use loops, macros, namespaces, string methods, `tojson` and `raise_exception`. A recognizer of known template forms could not follow them (Qwen3.5 trims content, keeps thinking blocks only after the last user query, and formats tool calls). The structure follows huggingface.js (`packages/jinja`, MIT): lexer, parser to an AST, tree-walking interpreter. The semantics follow Python Jinja (BSD-3), because transformers renders with Python Jinja and huggingface.js differs from it in many places (repr of lists and dicts, float formatting, scoping, errors).

The port covers what chat templates use, not all of Jinja: no template loading, inheritance or autoescape. So it stays in this package, not in a separate one.

## Files

| File | Does |
|---|---|
| `JinjaLexer.cs` | Tokens, whitespace control (`-`, `trim_blocks`, `lstrip_blocks`), `raw` blocks, Python string escapes, newline normalization. The trailing newline is dropped, as Jinja's default. |
| `JinjaAst.cs`, `JinjaParser.cs` | AST and Jinja's grammar and operator precedence. Tags: `for` (with `else`, filters, `recursive`), `if`, `set` (also block set and namespace attributes), `macro`, `call`, `filter`, `with`, `break`, `continue`, `generation`. |
| `JinjaValues.cs` | Python values: `None` as null, `bool`, `int` (`long`), `float` (`double`), `str`, list, `PyTuple`, `PyDict` (ordered, Python key equality), `Namespace`, `PyRange`, `Undefined`. Class `Py`: truthiness, equality, hashing, ordering, `str`/`repr`, arithmetic, iteration. |
| `PyFormat.cs` | `json.dumps`, `%` formatting, `str.format`, `strftime`. |
| `PyMethods.cs` | Methods of `str`, `list`, `dict` and others that templates call (`strip`, `split`, `startswith`, `items`, `get`, ...). |
| `JinjaInterpreter.cs` | Scopes, loops and `loop`, macros and `caller`, attribute and item lookup. |
| `JinjaFilters.cs` | Filters and tests. |
| `JinjaTemplate.cs` | Entry point: compile, globals, render. Converts C# values and `JToken`s to Python values. |
| `TemplateError.cs` | `TemplateError` and its subclasses (public, namespace `Doji.AI.Transformers`). |

## The environment of transformers

`JinjaTemplate` copies `_compile_jinja_template` of `transformers/utils/chat_template_utils.py`:

- `trim_blocks` and `lstrip_blocks` on, the `loopcontrols` extension, and the `generation` tag (rendered as its body).
- Sandbox: a call of a method that changes a list or dict (`append`, `update`, ...) raises `SecurityError`. `namespace` rejects names that start with an underscore. `range` raises above `MAX_RANGE` (100000).
- Globals: `raise_exception`, `strftime_now`, `range`, `dict`, `namespace`, `joiner`.
- `tojson` is `json.dumps` with the signature of transformers (`ensure_ascii=False`, `indent`, `separators`, `sort_keys`).

`ApplyChatTemplate` copies `apply_chat_template` and `render_jinja_template`:

- Variables: the named special tokens (`special_tokens_map`, with model-specific ones such as `image_token`), then `kwargs`, then `messages`, `tools`, `documents`, `add_generation_prompt`.
- Reasoning fields: `reasoning_content`, `thinking` or `reasoning` fill both `thinking` and `reasoning_content` (`_alias_reasoning_fields`).
- `continue_final_message` with the tag `CONTINUE_FINAL_MESSAGE_TAG `.
- Named templates (`chat_template` as a list or object): `chatTemplate` names one; the default is `tool_use` with tools, else `default` (`get_chat_template`).
- `AutoTokenizer` reads `chat_template.jinja` of the repository when it has one.

## Python semantics that matter

These are places where a straightforward port (or huggingface.js) gives a different text or no error:

- `str()` and `repr()` as Python: `True`, `None`, `['a', 1]`, `{'a': 1}`, shortest float repr (`1.0`, `1e-05`).
- An attribute or item that is missing gives `Undefined`, which prints as nothing. Attribute access on `Undefined` raises `UndefinedError`.
- Slices do not go through the sandbox's `getitem`, so Python's errors come through.
- Sort keys are lists (`make_multi_attrgetter`), so `None` and `Undefined` keys compare equal.
- Strings order by code point, not by UTF-16 unit.
- A `set` inside a loop body does not change the variable outside the loop, and does not carry to the next iteration.
- A macro takes extra positional arguments, extra keyword arguments or `caller` only when its body reads `varargs`, `kwargs` or `caller`. Otherwise it raises `TypeError`, as Jinja.
- A keyword argument for a parameter that was already given positionally goes into `kwargs`.
- `**` is left-associative, as in Jinja's grammar.
- `range(3)` prints as `range(0, 3)`. It is not equal to a list.

## Differences

Not supported. A template that uses an unknown tag raises `TemplateSyntaxError`, and one that uses an unknown filter raises `TemplateRuntimeError`:

- Tags `include`, `import`, `from`, `extends`, `block`, `autoescape`.
- Globals `cycler`, `lipsum`. Filters `random`, `groupby`, `wordwrap`, `urlize`, `filesizeformat`, `xmlattr`, `urlencode`, `slice`.
- `return_assistant_tokens_mask` (the `generation` tag only renders its body), `continue_final_message` given as a field name, tools given as functions (transformers makes a JSON schema from a Python function's docstring), and the `chat_templates/` folder of a repository.

Behaves differently:

- `int` is 64-bit. Python ints are unbounded. Larger JSON integers become `float`.
- The `round` filter uses .NET `Math.Round` with half-to-even. Python `round` rounds the exact binary value, so a few values such as `2.675` can round differently.
- `strftime_now` uses the C locale (English names) and the clock of `ChatTemplateNow`.

## Tests

- `JinjaTemplateTest` renders the templates of huggingface.js's tests (`templates.test.js`, `e2e.test.js`) and extra Python cases, and compares with transformers' output. `tools/tokenizers/make_jinja_references.py` writes `Resources/jinja_templates.json`. A template that raises in transformers must raise `TemplateError`.
- `ChatTemplateQwen3_5Test` compares the Qwen3.5 template with transformers for chats with thinking, tools, tool calls and content blocks, and checks the errors it raises. `tools/tokenizers/make_chat_template_references.py` writes `Resources/qwen3_5_chat_template.json`.
