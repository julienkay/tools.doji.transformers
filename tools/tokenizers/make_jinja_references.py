"""Reference data of the Jinja tests: the test templates of huggingface.js, rendered by transformers.

  python make_jinja_references.py <huggingface.js checkout>

The templates and their variables come from packages/jinja/test/templates.test.js (TEST_STRINGS and TEST_CONTEXT)
and packages/jinja/test/e2e.test.js (TEST_DEFAULT_TEMPLATES and TEST_CUSTOM_TEMPLATES, chat templates of real
models) of huggingface.js (MIT license). Node.js reads their object literals. The expected output is not the one of
huggingface.js: each template is rendered by the Jinja environment of transformers' apply_chat_template
(_compile_jinja_template), so the tests check the C# port against transformers. A template that raises in transformers
is written with its error. strftime_now gives 10 July 2025, 12:00, as the end-to-end tests of huggingface.js.
Templates whose variables hold JavaScript functions are left out. EXTRA_CASES adds templates for the parts where Python
Jinja and huggingface.js differ: the repr of lists and dicts, Python's str methods and number formatting, whitespace
control, loops, macros, and the errors that transformers raises.

Writes Tests/Editor/Resources/jinja_templates.json.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import tempfile

RESOURCES = os.path.join(os.path.dirname(__file__), "..", "..", "tools.doji.transformers", "Tests", "Editor", "Resources")

# Lists the keys of an object whose values hold a function anywhere inside.
FUNCTION_KEYS = """const __functions = (o) => Object.entries(o).filter(([, v]) => {
  const walk = (x) => typeof x === "function" || (x !== null && typeof x === "object" && Object.values(x).some(walk));
  return walk(v);
}).map(([k]) => k);
"""


USERS = [{"name": "Ann", "age": 35, "active": True}, {"name": "Bob", "age": 25, "active": False},
         {"name": "Cid", "age": 30, "active": True}]
TREE = [{"name": "a", "children": [{"name": "b", "children": []}, {"name": "c", "children": [{"name": "d"}]}]}]

EXTRA_CASES = {
    "PY_REPR_LIST": ("{{ [1, 'a', none, true, 1.5, [2], {'k': 'v'}] }}", {}),
    "PY_REPR_QUOTES": ("{{ [\"it's\", 'say \"hi\"', 'both \\' \"', 'tab\\tnl\\n', '\\u00e9\\u00a0x', '\\x01'] }}", {}),
    "PY_REPR_TUPLE": ("{{ (1,) }}{{ (1, 2) }}{{ () }}", {}),
    "PY_FLOATS": ("{{ 0.1 + 0.2 }}|{{ 1e16 }}|{{ 1e-5 }}|{{ 0.0001 }}|{{ 10 / 4 }}|{{ 7 // 2 }}|{{ -7 // 2 }}|{{ -7 % 3 }}"
                  "|{{ 7.5 % 2 }}|{{ 2 ** 10 }}|{{ 2 ** -1 }}|{{ 100000000000000000.0 }}|{{ 123456789.125 }}|{{ 1 / 3 }}", {}),
    "PY_POWER_ORDER": ("{{ -2 ** 2 }}|{{ 2 ** 3 ** 2 }}", {}),
    "PY_STR_METHODS": ("{{ '  a b  '.strip() }}|{{ 'xxhixx'.strip('x') }}|{{ 'a\\n\\n'.rstrip('\\n') }}|{{ 'a,b,,c'.split(',') }}"
                       "|{{ ' a  b '.split() }}|{{ 'Hello wORLD'.title() }}|{{ \"they're bill's\".title() }}"
                       "|{{ 'abc'.startswith(('x', 'a')) }}|{{ 'a\\r\\nb\\nc'.splitlines() }}|{{ 'abcabc'.replace('b', 'X', 1) }}"
                       "|{{ 'abc'.find('c') }}|{{ 'ab'.center(7, '*') }}|{{ 'a-b-c'.rsplit('-', 1) }}|{{ 'hELLO'.capitalize() }}"
                       "|{{ 'x'.join(['1', '2']) }}|{{ '{} and {name}'.format(1, name='n') }}|{{ 'a b'.partition(' ') }}"
                       "|{{ 'ABC'.lower() }}|{{ 'abc'.endswith('bc') }}|{{ '12'.isdigit() }}", {}),
    "PY_PERCENT_FORMAT": ("{{ '%s-%d-%05.2f-%r' % ('a', 3, 3.14159, 'b') }}|{{ '%(x)s' % {'x': 1} }}|{{ '%s' % [1] }}", {}),
    "PY_WHITESPACE": ("  {% if true %}\n    x\n  {% endif %}\n  {{- ' y ' -}}  \n{# c #}\nz\n  {%+ if true %}k{% endif %}\n"
                      "{%- if true -%}\n  m\n{%- endif +%}\n  n\n", {}),
    "PY_CRLF": ("a\r\n{% if true %}\r\nb\r\n{% endif %}\r\nc\r\n", {}),
    "PY_LOOP_VARIABLES": ("{% for x in ['a', 'b', 'c'] %}{{ loop.index }}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }}"
                          "{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ loop.previtem }}{{ loop.nextitem }}"
                          "{{ loop.cycle('o', 'e') }}{{ loop.depth }};{% endfor %}", {}),
    "PY_LOOP_FILTER_ELSE": ("{% for x in [1, 2, 3, 4] if x is even %}{{ x }}{{ loop.length }}{% else %}none{% endfor %}"
                            "{% for x in [] %}x{% else %}empty{% endfor %}", {}),
    "PY_LOOP_SCOPE": ("{% set x = 1 %}{% for i in [1, 2] %}{% set x = x + i %}{{ x }}{% endfor %}{{ x }}", {}),
    "PY_LOOP_CHANGED": ("{% for x in [1, 1, 2, 2, 3] %}{% if loop.changed(x) %}{{ x }}{% endif %}{% endfor %}", {}),
    "PY_LOOP_RECURSIVE": ("{% for item in tree recursive %}{{ item.name }}{{ loop.depth }}{% if item.children %}[{{ loop(item.children) }}]"
                          "{% endif %}{% endfor %}", {"tree": TREE}),
    "PY_LOOP_UNPACK": ("{% for k, v in {'a': 1, 'b': 2}.items() %}{{ k }}={{ v }};{% endfor %}{% for a, b in [[1, 2], 'xy'] %}{{ a }}{{ b }}{% endfor %}", {}),
    "PY_NAMESPACE": ("{% set ns = namespace(a=1, b=[]) %}{% for i in range(3) %}{% set ns.a = ns.a + i %}{% endfor %}{{ ns.a }}|{{ ns.b }}"
                     "|{{ ns.missing is defined }}", {}),
    "PY_CALL_BLOCK": ("{% macro wrap(t) %}<{{ t }}>{{ caller(1) }}</{{ t }}>{% endmacro %}{% call(n) wrap('b') %}inner{{ n }}{% endcall %}", {}),
    "PY_MACRO_ARGUMENTS": ("{% macro m(a, b=2) %}{{ a }}{{ b }}{{ varargs }}{{ kwargs }}{% endmacro %}{{ m(1) }}|{{ m(1, 3, 4, z=5) }}"
                           "|{{ m(b=7, a=6) }}|{{ m() }}", {}),
    "PY_FILTER_BLOCK": ("{% filter upper | replace('B', 'x') %}abc{{ 'd' }}{% endfilter %}", {}),
    "PY_SET_BLOCK": ("{% set x | trim %}  hi  {% endset %}[{{ x }}]{% set a, b = 1, 2 %}{{ a }}{{ b }}", {}),
    "PY_WITH": ("{% with a = 1, b = 2 %}{{ a + b }}{% endwith %}{{ a is defined }}", {}),
    "PY_TOJSON": ("{{ {'k': 'é\"\\n\\u2028\\x01', 'n': [1, 2.0, none, true, 1e20, 0.5]} | tojson }}|{{ 'é' | tojson(ensure_ascii=true) }}"
                  "|{{ {'b': 1, 'a': {'c': []}} | tojson(indent=2, sort_keys=true) }}|{{ [1, (2, 3)] | tojson(indent='\\t') }}"
                  "|{{ {1: 'a', none: 'b', true: 'c'} | tojson }}", {}),
    "PY_DICT_ACCESS": ("{% set d = {'items': 1, 'get': 2, 'x': 3} %}{{ d.x }}|{{ d['items'] }}|{{ d.get('x') }}|{{ d.get('y', 0) }}"
                       "|{{ d.missing is defined }}|{{ d.keys() | list }}|{{ d.values() | list }}|{{ d.items() | list }}|{{ d['get'] }}"
                       "|{{ {1: 'one'}[1.0] }}", {}),
    "PY_SEQUENCES": ("{{ [1, 2] + [3] }}|{{ [1] * 3 }}|{{ 'ab' * 2 }}|{{ [3, 1, 2] | sort(reverse=true) }}|{{ [1, 2, 3][::-1] }}"
                     "|{{ 'hello'[1:4] }}|{{ [1, 2, 3][-1] }}|{{ [1, 2, 3][5] is defined }}|{{ (1, 2) + (3,) }}|{{ 'abc'[-1] }}"
                     "|{{ [1, 2, 3, 4][1::2] }}|{{ [1, 2].index(2) }}|{{ [1, 1].count(1) }}", {}),
    "PY_COMPARISONS": ("{{ 1 < 2 < 3 }}{{ 3 > 2 > 2 }}{{ 'a' < 'b' }}{{ [1, 2] < [1, 3] }}{{ 1 == 1.0 }}{{ true == 1 }}{{ 2 in [1, 2] }}"
                       "{{ 'b' not in 'abc' }}{{ 'a' in {'a': 1} }}{{ none == none }}{{ x == y }}", {}),
    "PY_TESTS": ("{{ 1 is integer }}{{ true is integer }}{{ true is number }}{{ 1.0 is float }}{{ none is none }}{{ 'a' is string }}"
                 "{{ {} is mapping }}{{ [] is sequence }}{{ 'a' is iterable }}{{ 3 is odd }}{{ 9 is divisibleby 3 }}{{ 'abc' is lower }}"
                 "{{ x is undefined }}{{ 1 is eq 1 }}{{ 2 is gt 1 }}{{ 1 is in [1] }}{{ true is boolean }}{{ 0 is false }}"
                 "{{ false is false }}{{ range is callable }}{{ 'upper' is filter }}{{ 'odd' is test }}{{ x is sequence }}", {}),
    "PY_FILTERS": ("{{ [1, 2, 3] | sum }}|{{ [1, 2, 3] | max }}|{{ ['b', 'A', 'c'] | min }}|{{ [1, 1, 2] | unique | list }}"
                   "|{{ 'a b c' | wordcount }}|{{ 'x' | center(5) }}|{{ -3 | abs }}|{{ 2.567 | round(2) }}|{{ 2.5 | round }}"
                   "|{{ 3 | round }}|{{ 2.1 | round(0, 'ceil') }}|{{ '42' | int }}|{{ '4.7' | int }}|{{ 'x' | int(7) }}"
                   "|{{ '0x1A' | int(0, 16) }}|{{ '3.5' | float }}|{{ [1, 2, 3, 4, 5] | batch(2) | list }}|{{ 'a<b>&\"' | e }}"
                   "|{{ 'hello world foo' | truncate(9, leeway=0) }}|{{ 'abc' | reverse }}|{{ [1, 2] | reverse | list }}"
                   "|{{ 'a\\n\\nb' | indent(2, first=true) }}|{{ 'a\\n\\nb' | indent(2, blank=true) }}"
                   "|{{ users | map(attribute='name') | join(', ') }}|{{ users | selectattr('active') | map(attribute='name') | list }}"
                   "|{{ users | rejectattr('active') | list | length }}|{{ [1, 2, 3] | map('string') | join }}"
                   "|{{ users | sort(attribute='age') | map(attribute='name') | list }}|{{ {'b': 1, 'a': 2} | dictsort }}"
                   "|{{ [1, 2] | first }}|{{ [1, 2] | last }}|{{ none | default('d') }}|{{ '' | default('d', true) }}"
                   "|{{ x | default('u') }}|{{ 'abc' | list }}|{{ {'a': 1} | items | list }}|{{ users | map(attribute='x', default=0) | list }}"
                   "|{{ [3, 1] | sort | join('-') }}|{{ users | max(attribute='age') }}|{{ 'Ab' | lower }}{{ 'Ab' | upper }}"
                   "|{{ '  x ' | trim }}|{{ 'xxyxx' | trim('x') }}|{{ [1, 2] | join(attribute=none) }}|{{ 1 | string }}{{ none | string }}"
                   "|{{ 'a%sc' | format('b') }}|{{ [1, [2]] | pprint }}|{{ users | map(attribute='age') | select('gt', 26) | list }}"
                   "|{{ '<p>a</p>  b' | striptags }}|{{ 'hello-world foo(bar)' | title }}|{{ [0, 1, none, 2] | select | list }}"
                   "|{{ [0, 1, none, 2] | reject | list }}|{{ 'ab' | attr('upper') is callable }}", {"users": USERS}),
    "PY_STRFTIME": ("{{ strftime_now('%Y-%m-%d %H:%M:%S %b %B %a %A %d %j %p %I %y') }}", {}),
    "PY_RAW": ("{% raw %}{{ not rendered }}{% endraw %}|{%- raw -%}  x  {%- endraw -%}  |", {}),
    "PY_GENERATION_TAG": ("{% for m in messages %}{% generation %}{{ m }}{% endgeneration %}{% endfor %}", {"messages": ["a", "b"]}),
    "PY_INLINE_IF": ("{{ 'y' if false }}|{{ 'a' if 0 else 'b' }}|{{ 'a' if 1 }}", {}),
    "PY_STRING_ESCAPES": ("{{ 'a\\tb\\x41\\u00e9\\\\\\'' }}|{{ \"a\" 'b' }}|{{ '\\d' }}", {}),
    "PY_CONCAT": ("{{ 1 ~ none ~ true ~ x ~ [1] ~ 1.0 }}", {}),
    "PY_GLOBALS": ("{{ dict(a=1, b=2) }}|{{ dict([('x', 1)], y=2) }}|{{ range(5) | list }}|{{ range(1, 10, 3) | list }}|{{ range(3, 0, -1) | list }}", {}),
    "PY_JOINER": ("{% set j = joiner('|') %}{% for x in [1, 2, 3] %}{{ j() }}{{ x }}{% endfor %}", {}),
    "PY_UNDEFINED": ("[{{ x }}][{{ d.y }}][{{ x | length }}][{{ x is none }}][{% for i in x %}{{ i }}{% endfor %}][{{ x | string }}][{{ not x }}]", {"d": {}}),
    "PY_NONE_ATTRIBUTE": ("[{{ n.x }}][{{ n.x is defined }}]", {"n": None}),
    "PY_ERROR_RAISE": ("{{ raise_exception('boom') }}", {}),
    "PY_ERROR_UNDEFINED_ATTRIBUTE": ("{{ x.y.z }}", {}),
    "PY_ERROR_STR_PLUS_INT": ("{{ 'a' + 1 }}", {}),
    "PY_ERROR_APPEND": ("{% set l = [] %}{{ l.append(1) }}", {}),
    "PY_ERROR_NAMESPACE_UNDERSCORE": ("{% set ns = namespace() %}{% set ns._x = 1 %}", {}),
    "PY_ERROR_NAMESPACE_UNDERSCORE_INIT": ("{% set ns = namespace(_x=1) %}", {}),
    "PY_ERROR_SYNTAX": ("{% if %}", {}),
    "PY_ERROR_UNCLOSED": ("{% if true %}x", {}),
    "PY_ERROR_UNKNOWN_FILTER": ("{{ 1 | nofilter }}", {}),
    "PY_ERROR_UNKNOWN_TAG": ("{% include 'x' %}", {}),
    "PY_ERROR_COMPARE": ("{{ 1 < 'a' }}", {}),
    "PY_ERROR_LENGTH_OF_INT": ("{{ 1 | length }}", {}),
    "PY_ERROR_TOJSON_NAMESPACE": ("{{ namespace(a=1) | tojson }}", {}),
    "PY_ERROR_DIVISION_BY_ZERO": ("{{ 1 / 0 }}", {}),
    "PY_ERROR_MACRO_EXTRA_ARGUMENT": ("{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, 2) }}", {}),
    "PY_ERROR_MACRO_KEYWORD": ("{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, b=2) }}", {}),
    "PY_ERROR_MACRO_CALLER": ("{% macro m() %}x{% endmacro %}{% call m() %}y{% endcall %}", {}),
    "PY_MACRO_CATCH_ALL": ("{% macro m(a) %}{{ a }}{{ varargs }}{{ kwargs }}{% endmacro %}{{ m(1, 2, b=3) }}", {}),
    "PY_LOOP_SCOPE": ("{% set x = 0 %}{% for i in range(3) %}{{ x }}{% set x = i + 5 %}{% endfor %}{{ x }}|{% for i in range(3) %}{{ y is defined }}{% set y = i %}{% endfor %}", {}),
    "PY_RANGE": ("{{ range(3) }}|{{ range(1, 9, 2) }}|{{ range(3) | length }}|{{ range(3)[1] }}|{{ range(3) == [0, 1, 2] }}|{{ 2 in range(3) }}", {}),
    "PY_STRING_ORDER": ("{{ 'b' < '😀' }}{{ '￿' < '😀' }}{{ ['😀', '￿', 'a'] | sort }}", {}),
}


def read_literals(path, cut, dump):
    """Runs the part of a test file before `cut` with Node.js and returns the JSON that `dump` writes."""
    source = open(path, encoding="utf-8").read()
    source = re.sub(r"^import .*$", "", source, flags=re.M)
    source = source[:source.index(cut)] + FUNCTION_KEYS + f"require('fs').writeFileSync(process.argv[2], JSON.stringify({dump}));\n"
    with tempfile.TemporaryDirectory() as folder:
        script, output = os.path.join(folder, "dump.cjs"), os.path.join(folder, "dump.json")
        with open(script, "w", encoding="utf-8") as f:
            f.write(source)
        subprocess.run(["node", script, output], check=True, cwd=folder)
        return json.load(open(output, encoding="utf-8"))


def environment():
    from transformers.utils import chat_template_utils

    def compile_template(template):
        compiled = chat_template_utils._compile_jinja_template(template)
        compiled.globals["strftime_now"] = lambda fmt: datetime.datetime(2025, 7, 10, 12, 0).strftime(fmt)
        return compiled
    return compile_template


def render(compile_template, name, template, variables):
    case = {"name": name, "template": template, "variables": variables}
    try:
        case["output"] = compile_template(template).render(**variables)
    except Exception as e:  # the template raises in transformers too
        case["error"] = f"{type(e).__name__}: {e}"
    return case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("huggingface_js")
    args = parser.parse_args()
    tests = os.path.join(args.huggingface_js, "packages", "jinja", "test")
    templates = read_literals(os.path.join(tests, "templates.test.js"), 'describe("Templates"',
                              "{strings: TEST_STRINGS, context: TEST_CONTEXT, functions: __functions(TEST_CONTEXT)}")
    e2e = read_literals(os.path.join(tests, "e2e.test.js"), "function render(",
                        "{defaults: TEST_DEFAULT_TEMPLATES, custom: TEST_CUSTOM_TEMPLATES,"
                        " functions: __functions({...TEST_DEFAULT_TEMPLATES, ...TEST_CUSTOM_TEMPLATES})}")
    compile_template = environment()
    cases = []
    for name, template in templates["strings"].items():
        if name not in templates["functions"]:
            cases.append(render(compile_template, name, template, templates["context"].get(name, {})))
    for group in ("defaults", "custom"):
        for name, data in e2e[group].items():
            if name not in e2e["functions"]:
                cases.append(render(compile_template, name, data["chat_template"], data["data"]))
    for name, (template, variables) in EXTRA_CASES.items():
        cases.append(render(compile_template, name, template, variables))
    path = os.path.join(RESOURCES, "jinja_templates.json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cases": cases}, f, ensure_ascii=False, indent=1)
    print("wrote", len(cases), "cases,", sum("error" in c for c in cases), "with errors, to", path)


if __name__ == "__main__":
    main()
