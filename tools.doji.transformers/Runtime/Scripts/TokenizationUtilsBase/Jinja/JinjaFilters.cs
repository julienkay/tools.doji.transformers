using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;

namespace Doji.AI.Transformers.Jinja {

    /// <summary>
    /// The built-in filters of Jinja (jinja2/filters.py) with the tojson filter of transformers, which is json.dumps.
    /// Filters that return a generator in Jinja (map, select, reject, selectattr, rejectattr, unique, items) return a
    /// <see cref="PyIterator"/>, which has no length.
    /// </summary>
    internal static class JinjaFilters {

        private static readonly Regex WordBeginning = new Regex(@"([-\s({\[<]+)");
        private static readonly Regex Word = new Regex(@"\w+");
        private static readonly Regex Tags = new Regex(@"<!--.*?-->|<[^>]*>", RegexOptions.Singleline);

        public static readonly HashSet<string> Names = new HashSet<string> {
            "abs", "attr", "batch", "capitalize", "center", "count", "d", "default", "dictsort", "e", "escape", "first",
            "float", "forceescape", "format", "indent", "int", "items", "join", "last", "length", "list", "lower", "map",
            "max", "min", "pprint", "reject", "rejectattr", "replace", "reverse", "round", "safe", "select", "selectattr",
            "sort", "string", "striptags", "sum", "title", "tojson", "trim", "truncate", "unique", "upper", "wordcount",
        };

        public static object Call(Interpreter it, string name, object value, List<object> args, Dictionary<string, object> kwargs) {
            var a = new Args(name, args, kwargs);
            switch (name) {
                case "abs":
                    if (value is Undefined u0) {
                        throw u0.Error();
                    }
                    if (Py.IsInt(value)) {
                        return Math.Abs(Py.ToLong(value));
                    }
                    if (value is double d0) {
                        return Math.Abs(d0);
                    }
                    throw Py.TypeError($"bad operand type for abs(): '{Py.TypeName(value)}'");
                case "attr": {
                    string attribute = Py.Str(a.Get(0, "name", Args.Required));
                    if (value is Undefined u1) {
                        throw u1.Error();
                    }
                    return PyMethods.TryGetAttribute(value, attribute, out object result) ? result : Undefined.Member(value, attribute);
                }
                case "batch": return Batch(value, a);
                case "capitalize": return PyMethods.Capitalize(Py.Str(value));
                case "center": {
                    string s = Py.Str(value);
                    int width = (int)Py.ToLong(a.Get(0, "width", 80L));
                    return CallMethod(s, "center", new List<object> { (long)width });
                }
                case "count":
                case "length":
                    return Py.Len(value);
                case "d":
                case "default": {
                    object @default = a.Get(0, "default_value", "");
                    bool boolean = Py.Truthy(a.Get(1, "boolean", false));
                    return value is Undefined || (boolean && !Py.Truthy(value)) ? @default : value;
                }
                case "dictsort": return DictSort(value, a);
                case "e":
                case "escape":
                case "forceescape":
                    return Escape(Py.Str(value));
                case "first":
                    foreach (object item in Py.Iterate(value)) {
                        return item;
                    }
                    return Undefined.WithHint("No first item, sequence was empty.");
                case "last": {
                    if (value is PyIterator) {
                        throw Py.TypeError($"'{Py.TypeName(value)}' object is not reversible");
                    }
                    List<object> items = Py.ToList(value);
                    return items.Count > 0 ? items[items.Count - 1] : Undefined.WithHint("No last item, sequence was empty.");
                }
                case "float": return ToFloat(value, a.Get(0, "default", 0.0));
                case "format": {
                    object values = kwargs.Count > 0 ? ToDict(kwargs) : (object)new PyTuple(args.ToArray());
                    return PyFormat.Percent(Py.Str(value), values);
                }
                case "indent": return Indent(Py.Str(value), a);
                case "int": return ToInt(value, a.Get(0, "default", 0L), Py.ToLong(a.Get(1, "base", 10L)));
                case "items":
                    if (value is Undefined) {
                        return new PyIterator(Array.Empty<object>(), "dict_itemiterator");
                    }
                    if (!(value is PyDict mapping)) {
                        throw new TemplateRuntimeError("Can only get item pairs from a mapping.");
                    }
                    return new PyIterator(mapping.Select(p => (object)new PyTuple(new[] { p.Key, p.Value })).ToList(), "dict_itemiterator");
                case "join": {
                    string separator = Py.Str(a.Get(0, "d", ""));
                    object attribute = a.Get(1, "attribute", null);
                    var sb = new StringBuilder();
                    bool first = true;
                    foreach (object item in Py.Iterate(value)) {
                        if (!first) {
                            sb.Append(separator);
                        }
                        first = false;
                        sb.Append(Py.Str(attribute != null ? it.GetAttributePath(item, attribute) : item));
                    }
                    return sb.ToString();
                }
                case "list": return Py.ToList(value);
                case "lower": return Py.Str(value).ToLowerInvariant();
                case "upper": return Py.Str(value).ToUpperInvariant();
                case "map": return Map(it, value, args, kwargs);
                case "max":
                case "min": return MinMax(it, value, a, name == "max");
                case "pprint": return Py.Repr(value);
                case "select":
                case "reject":
                    return SelectOrReject(it, value, args, kwargs, name == "select", false);
                case "selectattr":
                case "rejectattr":
                    return SelectOrReject(it, value, args, kwargs, name == "selectattr", true);
                case "replace": {
                    object count = a.Get(2, "count", null);
                    return PyMethods.Replace(Py.Str(value), Py.Str(a.Get(0, "old", Args.Required)), Py.Str(a.Get(1, "new", Args.Required)), count == null ? -1 : Py.ToLong(count));
                }
                case "reverse":
                    if (value is string text) {
                        var chars = Py.CodePoints(text);
                        chars.Reverse();
                        return string.Concat(chars);
                    }
                    if (value is List<object> || value is PyTuple || value is PyDict) {
                        List<object> items = Py.ToList(value);
                        items.Reverse();
                        return new PyIterator(items, value is PyDict ? "dict_reversekeyiterator" : "list_reverseiterator");
                    } else {
                        List<object> items = Py.ToList(value);
                        items.Reverse();
                        return items;
                    }
                case "round": return Round(value, a);
                case "safe": return value is Undefined ? value : Py.Str(value);
                case "sort": return Sort(it, value, a);
                case "string": return Py.Str(value);
                case "striptags": {
                    string stripped = Tags.Replace(Py.Str(value), "");
                    stripped = System.Net.WebUtility.HtmlDecode(stripped);
                    return string.Join(" ", stripped.Split(new[] { ' ', '\t', '\n', '\r', '\f', '\v' }, StringSplitOptions.RemoveEmptyEntries));
                }
                case "sum": {
                    object attribute = a.Get(0, "attribute", null);
                    object total = a.Get(1, "start", 0L);
                    foreach (object item in Py.Iterate(value)) {
                        total = Py.Add(total, attribute != null ? it.GetAttributePath(item, attribute) : item);
                    }
                    return total;
                }
                case "title": {
                    var sb = new StringBuilder();
                    foreach (string part in WordBeginning.Split(Py.Str(value))) {
                        if (part.Length > 0) {
                            sb.Append(char.ToUpperInvariant(part[0])).Append(part.Substring(1).ToLowerInvariant());
                        }
                    }
                    return sb.ToString();
                }
                case "tojson": {
                    object separators = a.Get(2, "separators", null);
                    if (separators is List<object> list) {
                        separators = new PyTuple(list.ToArray());
                    }
                    return PyFormat.JsonDumps(value, Py.Truthy(a.Get(0, "ensure_ascii", false)), a.Get(1, "indent", null),
                        (PyTuple)separators, Py.Truthy(a.Get(3, "sort_keys", false)));
                }
                case "trim": return PyMethods.Strip(Py.Str(value), a.Get(0, "chars", null) as string, true, true);
                case "truncate": return Truncate(Py.Str(value), a);
                case "unique": return Unique(it, value, a);
                case "wordcount": return (long)Word.Matches(Py.Str(value)).Count;
                default:
                    throw new TemplateRuntimeError($"No filter named '{name}'.");
            }
        }

        private static object CallMethod(object obj, string name, List<object> args) {
            PyMethods.TryGetAttribute(obj, name, out object method);
            return Interpreter.Call(method, args, null);
        }

        private static PyDict ToDict(Dictionary<string, object> kwargs) {
            var dict = new PyDict();
            foreach (var pair in kwargs) {
                dict.Set(pair.Key, pair.Value);
            }
            return dict;
        }

        private static string Escape(string s) =>
            s.Replace("&", "&amp;").Replace("<", "&lt;").Replace(">", "&gt;").Replace("\"", "&#34;").Replace("'", "&#39;");

        private static object Batch(object value, Args a) {
            long count = Py.ToLong(a.Get(0, "linecount", Args.Required));
            object fill = a.Get(1, "fill_with", null);
            bool hasFill = fill != null;
            var batches = new List<object>();
            var current = new List<object>();
            foreach (object item in Py.Iterate(value)) {
                if (current.Count == count) {
                    batches.Add(current);
                    current = new List<object>();
                }
                current.Add(item);
            }
            if (current.Count > 0) {
                if (hasFill) {
                    while (current.Count < count) {
                        current.Add(fill);
                    }
                }
                batches.Add(current);
            }
            return new PyIterator(batches);
        }

        /// <summary>A key for sorting: lowercase strings unless the sort is case-sensitive (Jinja's ignore_case).</summary>
        private static object SortKey(object value, bool caseSensitive) =>
            !caseSensitive && value is string s ? s.ToLowerInvariant() : value;

        private static List<object> StableSort(List<object> items, Func<object, object> key, bool reverse) {
            var keyed = items.Select((item, index) => (item, key: key(item), index)).ToList();
            try {
                keyed.Sort((x, y) => {
                    int c = Py.Compare(x.key, y.key, "<");
                    if (reverse) {
                        c = -c;
                    }
                    return c != 0 ? c : x.index.CompareTo(y.index);
                });
            } catch (InvalidOperationException e) when (e.InnerException is TemplateError error) {
                throw error;
            }
            return keyed.Select(k => k.item).ToList();
        }

        private static object DictSort(object value, Args a) {
            if (!(value is PyDict dict)) {
                throw Py.TypeError($"'{Py.TypeName(value)}' object has no attribute 'items'");
            }
            bool caseSensitive = Py.Truthy(a.Get(0, "case_sensitive", false));
            string by = Py.Str(a.Get(1, "by", "key"));
            bool reverse = Py.Truthy(a.Get(2, "reverse", false));
            int position;
            if (by == "key") {
                position = 0;
            } else if (by == "value") {
                position = 1;
            } else {
                throw new TemplateRuntimeError("You can only sort by either \"key\" or \"value\"");
            }
            var items = dict.Select(p => (object)new PyTuple(new[] { p.Key, p.Value })).ToList();
            return StableSort(items, item => SortKey(((PyTuple)item)[position], caseSensitive), reverse);
        }

        private static object Sort(Interpreter it, object value, Args a) {
            bool reverse = Py.Truthy(a.Get(0, "reverse", false));
            bool caseSensitive = Py.Truthy(a.Get(1, "case_sensitive", false));
            object attribute = a.Get(2, "attribute", null);
            List<object> items = Py.ToList(value);
            // As Jinja's make_multi_attrgetter, the key is a list with one value per attribute, so that equal values
            // compare without an order of their own (None, undefined).
            object[] parts = attribute is string path ? path.Split(',') : new[] { attribute };
            Func<object, object> key = item => new List<object>(parts.Select(p => SortKey(p == null ? item : it.GetAttributePath(item, p), caseSensitive)));
            return StableSort(items, key, reverse);
        }

        private static object Unique(Interpreter it, object value, Args a) {
            bool caseSensitive = Py.Truthy(a.Get(0, "case_sensitive", false));
            object attribute = a.Get(1, "attribute", null);
            var seen = new List<object>();
            var result = new List<object>();
            foreach (object item in Py.Iterate(value)) {
                object key = SortKey(attribute != null ? it.GetAttributePath(item, attribute) : item, caseSensitive);
                if (!seen.Any(s => Py.Eq(s, key))) {
                    seen.Add(key);
                    result.Add(item);
                }
            }
            return new PyIterator(result);
        }

        private static object MinMax(Interpreter it, object value, Args a, bool max) {
            bool caseSensitive = Py.Truthy(a.Get(0, "case_sensitive", false));
            object attribute = a.Get(1, "attribute", null);
            object best = null, bestKey = null;
            bool any = false;
            foreach (object item in Py.Iterate(value)) {
                object key = SortKey(attribute != null ? it.GetAttributePath(item, attribute) : item, caseSensitive);
                if (!any || (max ? Py.Compare(key, bestKey, ">") > 0 : Py.Compare(key, bestKey, "<") < 0)) {
                    best = item;
                    bestKey = key;
                    any = true;
                }
            }
            return any ? best : Undefined.WithHint("No aggregated item, sequence was empty.");
        }

        private static object Map(Interpreter it, object value, List<object> args, Dictionary<string, object> kwargs) {
            Func<object, object> function;
            if (args.Count == 0 && kwargs.ContainsKey("attribute")) {
                object attribute = kwargs["attribute"];
                bool hasDefault = kwargs.TryGetValue("default", out object @default);
                foreach (string key in kwargs.Keys) {
                    if (key != "attribute" && key != "default") {
                        throw new TemplateRuntimeError($"Unexpected keyword argument '{key}'");
                    }
                }
                function = item => {
                    object result = it.GetAttributePath(item, attribute);
                    return hasDefault && result is Undefined ? @default : result;
                };
            } else {
                if (args.Count == 0) {
                    throw new TemplateRuntimeError("map requires a filter argument");
                }
                string filter = Py.Str(args[0]);
                var rest = args.GetRange(1, args.Count - 1);
                function = item => Call(it, filter, item, rest, kwargs);
            }
            if (!Py.Truthy(value)) {
                return new PyIterator(Array.Empty<object>());
            }
            return new PyIterator(Lazy(Py.Iterate(value), function));
        }

        private static IEnumerable<object> Lazy(IEnumerable<object> items, Func<object, object> function) {
            foreach (object item in items) {
                yield return function(item);
            }
        }

        private static object SelectOrReject(Interpreter it, object value, List<object> args, Dictionary<string, object> kwargs, bool select, bool lookupAttribute) {
            int offset = 0;
            object attribute = null;
            if (lookupAttribute) {
                if (args.Count == 0) {
                    throw new TemplateRuntimeError("Missing parameter for attribute name");
                }
                attribute = args[0];
                offset = 1;
            }
            Func<object, bool> test;
            if (args.Count > offset) {
                string name = Py.Str(args[offset]);
                var rest = args.GetRange(offset + 1, args.Count - offset - 1);
                test = x => JinjaTests.Call(it, name, x, rest, kwargs);
            } else {
                test = Py.Truthy;
            }
            if (!Py.Truthy(value)) {
                return new PyIterator(Array.Empty<object>());
            }
            return new PyIterator(Filter(Py.Iterate(value), item => test(lookupAttribute ? it.GetAttributePath(item, attribute) : item) == select));
        }

        private static IEnumerable<object> Filter(IEnumerable<object> items, Func<object, bool> keep) {
            foreach (object item in items) {
                if (keep(item)) {
                    yield return item;
                }
            }
        }

        private static object ToFloat(object value, object @default) {
            switch (value) {
                case Undefined u: throw u.Error();
                case bool b: return b ? 1.0 : 0.0;
                case long l: return (double)l;
                case double d: return d;
                case string s: return ParseFloat(s, out double parsed) ? parsed : @default;
                default: return @default;
            }
        }

        private static bool ParseFloat(string s, out double value) {
            string t = PyMethods.Strip(s, null, true, true).Replace("_", "");
            switch (t.ToLowerInvariant()) {
                case "nan": case "+nan": case "-nan": value = double.NaN; return true;
                case "inf": case "+inf": case "infinity": case "+infinity": value = double.PositiveInfinity; return true;
                case "-inf": case "-infinity": value = double.NegativeInfinity; return true;
            }
            return double.TryParse(t, NumberStyles.Float, CultureInfo.InvariantCulture, out value);
        }

        private static object ToInt(object value, object @default, long numberBase) {
            switch (value) {
                case Undefined u: throw u.Error();
                case bool b: return b ? 1L : 0L;
                case long l: return l;
                case double d:
                    if (double.IsNaN(d) || double.IsInfinity(d)) {
                        throw new TemplateRuntimeError("OverflowError: cannot convert float infinity to integer");
                    }
                    return (long)Math.Truncate(d);
                case string s: {
                    if (TryParseInt(s, numberBase, out long result)) {
                        return result;
                    }
                    // As Jinja: "42.23"|int gives 42.
                    if (ParseFloat(s, out double parsed) && !double.IsNaN(parsed) && !double.IsInfinity(parsed)) {
                        return (long)Math.Truncate(parsed);
                    }
                    return @default;
                }
                default:
                    return @default;
            }
        }

        /// <summary>Python's int(s, base).</summary>
        private static bool TryParseInt(string s, long numberBase, out long result) {
            result = 0;
            string t = PyMethods.Strip(s, null, true, true).Replace("_", "");
            bool negative = t.StartsWith("-");
            if (negative || t.StartsWith("+")) {
                t = t.Substring(1);
            }
            string lower = t.ToLowerInvariant();
            long b = numberBase;
            if ((b == 16 || b == 0) && lower.StartsWith("0x")) {
                t = t.Substring(2);
                b = 16;
            } else if ((b == 8 || b == 0) && lower.StartsWith("0o")) {
                t = t.Substring(2);
                b = 8;
            } else if ((b == 2 || b == 0) && lower.StartsWith("0b")) {
                t = t.Substring(2);
                b = 2;
            } else if (b == 0) {
                b = 10;
            }
            if (t.Length == 0 || b < 2 || b > 36) {
                return false;
            }
            foreach (char c in t.ToLowerInvariant()) {
                int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'z' ? c - 'a' + 10 : 99;
                if (digit >= b) {
                    return false;
                }
                result = unchecked(result * b + digit);
            }
            if (negative) {
                result = -result;
            }
            return true;
        }

        private static string Indent(string s, Args a) {
            object width = a.Get(0, "width", 4L);
            bool first = Py.Truthy(a.Get(1, "first", false));
            bool blank = Py.Truthy(a.Get(2, "blank", false));
            string indentation = width is string w ? w : new string(' ', (int)Math.Max(0, Py.ToLong(width)));
            s += "\n"; // as Jinja, for splitlines
            List<object> lines = PyMethods.SplitLines(s, false);
            string rv;
            if (blank) {
                rv = string.Join("\n" + indentation, lines);
            } else {
                rv = (string)lines[0];
                if (lines.Count > 1) {
                    rv += "\n" + string.Join("\n", lines.Skip(1).Select(line => (string)line).Select(line => line.Length > 0 ? indentation + line : line));
                }
            }
            return first ? indentation + rv : rv;
        }

        private static object Round(object value, Args a) {
            long precision = Py.ToLong(a.Get(0, "precision", 0L));
            string method = Py.Str(a.Get(1, "method", "common"));
            if (value is Undefined u) {
                throw u.Error();
            }
            if (!Py.IsNumber(value)) {
                throw Py.TypeError($"type {Py.TypeName(value)} doesn't define __round__ method");
            }
            if (method == "common") {
                if (Py.IsInt(value)) {
                    return Py.ToLong(value);
                }
                return Math.Round(Py.ToDouble(value), (int)Math.Max(0, Math.Min(15, precision)), MidpointRounding.ToEven);
            }
            double factor = Math.Pow(10, precision);
            if (method == "ceil") {
                return Math.Ceiling(Py.ToDouble(value) * factor) / factor;
            }
            if (method == "floor") {
                return Math.Floor(Py.ToDouble(value) * factor) / factor;
            }
            throw new TemplateRuntimeError("method must be common, ceil or floor");
        }

        private static string Truncate(string s, Args a) {
            long length = Py.ToLong(a.Get(0, "length", 255L));
            bool killWords = Py.Truthy(a.Get(1, "killwords", false));
            string end = Py.Str(a.Get(2, "end", "..."));
            long leeway = Py.ToLong(a.Get(3, "leeway", 5L) ?? 5L);
            if (s.Length <= length + leeway) {
                return s;
            }
            string head = s.Substring(0, (int)Math.Max(0, length - end.Length));
            if (killWords) {
                return head + end;
            }
            int space = head.LastIndexOf(' ');
            return (space >= 0 ? head.Substring(0, space) : head) + end;
        }
    }

    /// <summary>The built-in tests of Jinja (jinja2/tests.py).</summary>
    internal static class JinjaTests {

        public static readonly HashSet<string> Names = new HashSet<string> {
            "boolean", "callable", "defined", "divisibleby", "eq", "equalto", "==", "escaped", "even", "false", "filter",
            "float", "ge", ">=", "gt", "greaterthan", ">", "in", "integer", "iterable", "le", "<=", "lower", "lt",
            "lessthan", "<", "mapping", "ne", "!=", "none", "number", "odd", "sameas", "sequence", "string", "test",
            "true", "undefined", "upper",
        };

        public static bool Call(Interpreter it, string name, object value, List<object> args, Dictionary<string, object> kwargs) {
            object Other() => new Args(name, args, kwargs).Get(0, null, Args.Required);
            switch (name) {
                case "boolean": return value is bool;
                case "callable": return value is ICallableValue;
                case "defined": return !(value is Undefined);
                case "undefined": return value is Undefined;
                case "divisibleby": return Py.Eq(Py.Mod(value, Other()), 0L);
                case "eq":
                case "equalto":
                case "==": return Py.Eq(value, Other());
                case "ne":
                case "!=": return !Py.Eq(value, Other());
                case "lt":
                case "lessthan":
                case "<": return Py.Compare(value, Other(), "<") < 0;
                case "le":
                case "<=": return Py.Compare(value, Other(), "<=") <= 0;
                case "gt":
                case "greaterthan":
                case ">": return Py.Compare(value, Other(), ">") > 0;
                case "ge":
                case ">=": return Py.Compare(value, Other(), ">=") >= 0;
                case "escaped": return false;
                case "even": return Py.Eq(Py.Mod(value, 2L), 0L);
                case "odd": return Py.Eq(Py.Mod(value, 2L), 1L);
                case "false": return value is bool b1 && !b1;
                case "true": return value is bool b2 && b2;
                case "filter": return value is string f && JinjaFilters.Names.Contains(f);
                case "test": return value is string t && Names.Contains(t);
                case "float": return value is double;
                case "integer": return value is long;
                case "in": return Py.Contains(Other(), value);
                case "iterable": return value is string || value is List<object> || value is PyTuple || value is PyDict || value is PyIterator || value is Undefined;
                case "lower":
                case "upper":
                    PyMethods.TryGetAttribute(Py.Str(value), name == "lower" ? "islower" : "isupper", out object method);
                    return Interpreter.Call(method, new List<object>(), null) is true;
                case "mapping": return value is PyDict;
                case "none": return value == null;
                case "number": return Py.IsNumber(value);
                case "sameas": {
                    object other = Other();
                    if (value == null || other == null || value is bool || other is bool) {
                        return Equals(value, other);
                    }
                    return ReferenceEquals(value, other) || (value is long && Equals(value, other));
                }
                case "sequence": return value is string || value is List<object> || value is PyTuple || value is PyDict || value is Undefined;
                case "string": return value is string;
                default:
                    throw new TemplateRuntimeError($"No test named '{name}'.");
            }
        }
    }
}
