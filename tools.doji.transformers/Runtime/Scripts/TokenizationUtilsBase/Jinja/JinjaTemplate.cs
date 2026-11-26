using System;
using System.Collections;
using System.Collections.Generic;
using Newtonsoft.Json.Linq;

namespace Doji.AI.Transformers.Jinja {

    /// <summary>
    /// A compiled Jinja template in the environment of transformers' chat templates
    /// (<c>_cached_compile_jinja_template</c> in transformers/utils/chat_template_utils.py): an
    /// ImmutableSandboxedEnvironment with <c>trim_blocks</c>, <c>lstrip_blocks</c>, the loop controls, the
    /// <c>generation</c> tag, the globals <c>raise_exception</c>, <c>strftime_now</c>, <c>dict</c> and
    /// <c>namespace</c>, and the tojson filter of json.dumps.
    /// </summary>
    internal sealed class JinjaTemplate {

        private const int MaxRange = 100000;

        private readonly List<Stmt> _body;

        /// <summary>The clock of <c>strftime_now</c>.</summary>
        public Func<DateTime> Now { get; set; } = () => DateTime.Now;

        public JinjaTemplate(string source) {
            _body = JinjaParser.Parse(source, JinjaLexer.Tokenize(source, trimBlocks: true, lstripBlocks: true));
        }

        /// <summary>Renders the template with the given variables. The values are converted to the types of Python
        /// (see <see cref="ToPython"/>).</summary>
        public string Render(IEnumerable<KeyValuePair<string, object>> variables) {
            var interpreter = new Interpreter { Now = Now };
            var globals = new Frame(null);
            AddGlobals(globals, interpreter);
            var frame = new Frame(globals);
            if (variables != null) {
                foreach (var pair in variables) {
                    frame.Set(pair.Key, ToPython(pair.Value));
                }
            }
            return interpreter.Render(_body, new Frame(frame));
        }

        private static void AddGlobals(Frame globals, Interpreter interpreter) {
            globals.Set("range", new PyFunction("range", (args, kwargs) => Range(args)));
            globals.Set("dict", new PyFunction("dict", (args, kwargs) => Dict("dict", args, kwargs)));
            globals.Set("namespace", new PyFunction("namespace", (args, kwargs) => {
                PyDict attrs = Dict("namespace", args, kwargs);
                foreach (object key in attrs.Keys) {
                    if (key is string name && name.StartsWith("_")) {
                        throw new SecurityError($"Chat templates cannot store underscore-prefixed attributes on a namespace, but got {Py.Repr(name)}. Please rename the attribute.");
                    }
                }
                return new Namespace(attrs);
            }));
            globals.Set("joiner", new PyFunction("joiner", (args, kwargs) => {
                string separator = Py.Str(new Args("joiner", args, kwargs).Get(0, "sep", ", "));
                bool used = false;
                return new PyFunction("joiner", (a, k) => {
                    if (!used) {
                        used = true;
                        return "";
                    }
                    return separator;
                });
            }));
            globals.Set("raise_exception", new PyFunction("raise_exception", (args, kwargs) =>
                throw new TemplateError(Py.Str(new Args("raise_exception", args, kwargs).Get(0, "message", Args.Required)))));
            globals.Set("strftime_now", new PyFunction("strftime_now", (args, kwargs) =>
                PyFormat.Strftime(interpreter.Now(), Py.Str(new Args("strftime_now", args, kwargs).Get(0, "format", Args.Required)))));
        }

        private static object Range(List<object> args) {
            foreach (object arg in args) {
                if (!Py.IsInt(arg)) {
                    throw Py.TypeError($"'{Py.TypeName(arg)}' object cannot be interpreted as an integer");
                }
            }
            long start = 0, stop, step = 1;
            if (args.Count == 1) {
                stop = Py.ToLong(args[0]);
            } else if (args.Count == 2 || args.Count == 3) {
                start = Py.ToLong(args[0]);
                stop = Py.ToLong(args[1]);
                if (args.Count == 3) {
                    step = Py.ToLong(args[2]);
                }
            } else {
                throw Py.TypeError($"range expected at most 3 arguments, got {args.Count}");
            }
            if (step == 0) {
                throw Py.ValueError("range() arg 3 must not be zero");
            }
            var items = new PyRange(start, stop, step);
            for (long i = start; step > 0 ? i < stop : i > stop; i += step) {
                if (items.Count >= MaxRange) {
                    throw new TemplateRuntimeError($"OverflowError: Range too big. The sandbox blocks ranges larger than MAX_RANGE ({MaxRange}).");
                }
                items.Add(i);
            }
            return items;
        }

        /// <summary>Python's dict(*args, **kwargs).</summary>
        private static PyDict Dict(string function, List<object> args, Dictionary<string, object> kwargs) {
            if (args.Count > 1) {
                throw Py.TypeError($"{function} expected at most 1 argument, got {args.Count}");
            }
            var dict = new PyDict();
            if (args.Count == 1) {
                if (args[0] is PyDict source) {
                    foreach (var pair in source) {
                        dict.Set(pair.Key, pair.Value);
                    }
                } else {
                    foreach (object item in Py.Iterate(args[0])) {
                        List<object> pair = Py.ToList(item);
                        if (pair.Count != 2) {
                            throw Py.ValueError($"dictionary update sequence element has length {pair.Count}; 2 is required");
                        }
                        dict.Set(pair[0], pair[1]);
                    }
                }
            }
            foreach (var pair in kwargs) {
                dict.Set(pair.Key, pair.Value);
            }
            return dict;
        }

        /// <summary>
        /// Converts a value of C# to the type of Python a template sees, as transformers' <c>_plain_template_data</c>
        /// rebuilds the inputs of a template from plain JSON types: null is None, numbers are int or float,
        /// dictionaries and <see cref="JObject"/>s are dict, other enumerables and <see cref="JArray"/>s are list, and a
        /// <see cref="ChatMessage"/> is a dict with "role" and "content". Any other object becomes a placeholder
        /// string with its type name, such as <c>"&lt;Texture2D&gt;"</c>.
        /// </summary>
        public static object ToPython(object value) {
            switch (value) {
                case null: return null;
                case string s: return s;
                case bool b: return b;
                case int i: return (long)i;
                case long l: return l;
                case short sh: return (long)sh;
                case byte by: return (long)by;
                case sbyte sb: return (long)sb;
                case ushort us: return (long)us;
                case uint ui: return (long)ui;
                case ulong ul: return (long)ul;
                case float f: return (double)f;
                case double d: return d;
                case decimal m: return (double)m;
                case char c: return c.ToString();
                case Enum e: return e.ToString();
                case ChatMessage message: {
                    var dict = new PyDict();
                    dict.Set("role", message.Role);
                    dict.Set("content", message.Content);
                    return dict;
                }
                case JValue jv: return FromJValue(jv);
                case JObject jo: {
                    var dict = new PyDict();
                    foreach (var property in jo.Properties()) {
                        dict.Set(property.Name, ToPython(property.Value));
                    }
                    return dict;
                }
                case JArray ja: {
                    var list = new List<object>(ja.Count);
                    foreach (JToken item in ja) {
                        list.Add(ToPython(item));
                    }
                    return list;
                }
                case PyDict _:
                case PyTuple _:
                case Namespace _:
                case Undefined _:
                    return value;
                case IDictionary dictionary: {
                    var dict = new PyDict();
                    foreach (DictionaryEntry entry in dictionary) {
                        dict.Set(ToPython(entry.Key), ToPython(entry.Value));
                    }
                    return dict;
                }
                case IEnumerable<KeyValuePair<string, object>> pairs: {
                    var dict = new PyDict();
                    foreach (var pair in pairs) {
                        dict.Set(pair.Key, ToPython(pair.Value));
                    }
                    return dict;
                }
                case IEnumerable enumerable: {
                    var list = new List<object>();
                    foreach (object item in enumerable) {
                        list.Add(ToPython(item));
                    }
                    return list;
                }
                default:
                    return $"<{value.GetType().Name}>";
            }
        }

        private static object FromJValue(JValue value) {
            switch (value.Type) {
                case JTokenType.Null:
                case JTokenType.Undefined:
                    return null;
                case JTokenType.Boolean: return (bool)value;
                case JTokenType.Integer: return value.Value is System.Numerics.BigInteger big ? (object)(double)big : Convert.ToInt64(value.Value);
                case JTokenType.Float: return Convert.ToDouble(value.Value);
                case JTokenType.Date:
                    return value.Value is DateTime date ? date.ToString("yyyy-MM-ddTHH:mm:ss", System.Globalization.CultureInfo.InvariantCulture) : value.ToString();
                default: return value.Value?.ToString() ?? value.ToString();
            }
        }
    }
}
