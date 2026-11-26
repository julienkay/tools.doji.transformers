using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text;

namespace Doji.AI.Transformers.Jinja {

    // The values of the interpreter, as Python objects: null is None, bool, long is int, double is float, string is
    // str, List<object> is list, PyTuple is tuple and PyDict is dict.

    /// <summary>The undefined value of Jinja: an unknown variable, attribute or item.</summary>
    internal sealed class Undefined {

        public readonly object Key;
        public readonly object Obj;
        public readonly bool HasObj;
        public readonly string Hint;
        public readonly bool Unsafe;

        private Undefined(object key, object obj, bool hasObj, string hint, bool @unsafe) {
            Key = key;
            Obj = obj;
            HasObj = hasObj;
            Hint = hint;
            Unsafe = @unsafe;
        }

        public static Undefined Variable(string name) => new Undefined(name, null, false, null, false);
        public static Undefined Member(object obj, object key) => new Undefined(key, obj, true, null, false);
        public static Undefined WithHint(string hint) => new Undefined(null, null, false, hint, false);
        public static Undefined UnsafeMember(object obj, string name) =>
            new Undefined(name, obj, true, $"access to attribute '{name}' of '{Py.TypeName(obj)}' object is unsafe.", true);

        public TemplateError Error() {
            if (Hint != null) {
                return Unsafe ? new SecurityError(Hint) : (TemplateError)new UndefinedError(Hint);
            }
            if (!HasObj) {
                return new UndefinedError($"{Py.Repr(Key)} is undefined");
            }
            if (!(Key is string)) {
                return new UndefinedError($"{Py.TypeName(Obj)} object has no element {Py.Repr(Key)}");
            }
            return new UndefinedError($"'{Py.TypeName(Obj)} object' has no attribute {Py.Repr(Key)}");
        }
    }

    internal sealed class PyTuple : IReadOnlyList<object> {

        public static readonly PyTuple Empty = new PyTuple(Array.Empty<object>());

        public readonly object[] Items;

        public PyTuple(object[] items) { Items = items; }
        public PyTuple(IEnumerable<object> items) { Items = new List<object>(items).ToArray(); }

        public int Count => Items.Length;
        public object this[int index] => Items[index];
        public IEnumerator<object> GetEnumerator() => ((IEnumerable<object>)Items).GetEnumerator();
        IEnumerator IEnumerable.GetEnumerator() => Items.GetEnumerator();
    }

    /// <summary>A dict, which keeps the order of insertion, with the key equality of Python (1 == 1.0 == True).</summary>
    internal sealed class PyDict : IEnumerable<KeyValuePair<object, object>> {

        private static readonly object NoneKey = new object();

        private readonly Dictionary<object, int> _index = new Dictionary<object, int>(KeyComparer.Instance);
        private readonly List<object> _keys = new List<object>();
        private readonly List<object> _values = new List<object>();

        public int Count => _keys.Count;
        public IReadOnlyList<object> Keys => _keys;
        public IReadOnlyList<object> Values => _values;

        public bool TryGetValue(object key, out object value) {
            if (_index.TryGetValue(key ?? NoneKey, out int i)) {
                value = _values[i];
                return true;
            }
            value = null;
            return false;
        }

        public bool ContainsKey(object key) => _index.ContainsKey(key ?? NoneKey);

        public void Set(object key, object value) {
            if (_index.TryGetValue(key ?? NoneKey, out int i)) {
                _values[i] = value;
            } else {
                _index[key ?? NoneKey] = _keys.Count;
                _keys.Add(key);
                _values.Add(value);
            }
        }

        public PyDict Copy() {
            var copy = new PyDict();
            for (int i = 0; i < _keys.Count; i++) {
                copy.Set(_keys[i], _values[i]);
            }
            return copy;
        }

        public IEnumerator<KeyValuePair<object, object>> GetEnumerator() {
            for (int i = 0; i < _keys.Count; i++) {
                yield return new KeyValuePair<object, object>(_keys[i], _values[i]);
            }
        }

        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();

        private sealed class KeyComparer : IEqualityComparer<object> {

            public static readonly KeyComparer Instance = new KeyComparer();

            public new bool Equals(object a, object b) => Py.Eq(a == NoneKey ? null : a, b == NoneKey ? null : b);

            public int GetHashCode(object o) => Py.Hash(o == NoneKey ? null : o);
        }
    }

    /// <summary>The object of Jinja's <c>namespace()</c>, whose attributes a set statement can change.</summary>
    internal sealed class Namespace {
        public readonly PyDict Attrs;
        public Namespace(PyDict attrs) { Attrs = attrs; }
    }

    /// <summary>An iterator or generator, which can be iterated once and has no length. The select, reject, map, unique
    /// and items filters return one, as in Jinja.</summary>
    internal sealed class PyIterator {

        public readonly string TypeName;
        private IEnumerable<object> _items;

        public PyIterator(IEnumerable<object> items, string typeName = "generator") {
            _items = items;
            TypeName = typeName;
        }

        public IEnumerable<object> Consume() {
            IEnumerable<object> items = _items ?? Array.Empty<object>();
            _items = null;
            return items;
        }
    }

    /// <summary>A Python slice, the argument of <c>obj[start:stop:step]</c>.</summary>
    /// <summary>Python's range. It holds its items, so it iterates, indexes and counts as a list.</summary>
    internal sealed class PyRange : List<object> {

        public readonly long Start, Stop, Step;

        public PyRange(long start, long stop, long step) {
            Start = start;
            Stop = stop;
            Step = step;
        }
    }

    internal sealed class PySlice {

        public readonly long? Start, Stop, Step;

        public PySlice(long? start, long? stop, long? step) {
            Start = start;
            Stop = stop;
            Step = step;
        }

        /// <summary>The indices of the slice in a sequence of the given length, as Python's slice.indices.</summary>
        public IEnumerable<int> Indices(int length) {
            long step = Step ?? 1;
            if (step == 0) {
                throw new TemplateRuntimeError("slice step cannot be zero");
            }
            long start, stop;
            if (step > 0) {
                start = Start == null ? 0 : Clamp(Start.Value, length, 0, length);
                stop = Stop == null ? length : Clamp(Stop.Value, length, 0, length);
                for (long i = start; i < stop; i += step) {
                    yield return (int)i;
                }
            } else {
                start = Start == null ? length - 1 : Clamp(Start.Value, length, -1, length - 1);
                stop = Stop == null ? -1 : Clamp(Stop.Value, length, -1, length - 1);
                for (long i = start; i > stop; i += step) {
                    yield return (int)i;
                }
            }
        }

        private static long Clamp(long index, int length, long low, long high) {
            if (index < 0) {
                index += length;
            }
            return Math.Max(low, Math.Min(high, index));
        }
    }

    internal interface ICallableValue {
        string Name { get; }
        object Call(List<object> args, Dictionary<string, object> kwargs);
    }

    internal delegate object PyFunctionBody(List<object> args, Dictionary<string, object> kwargs);

    /// <summary>A built-in function or a bound method.</summary>
    internal sealed class PyFunction : ICallableValue {

        public string Name { get; }
        private readonly PyFunctionBody _body;

        public PyFunction(string name, PyFunctionBody body) {
            Name = name;
            _body = body;
        }

        public object Call(List<object> args, Dictionary<string, object> kwargs) => _body(args, kwargs);
    }

    /// <summary>The arguments of a function, filter or method, read by position or by name as Python binds them.</summary>
    internal readonly struct Args {

        public static readonly object Required = new object();

        private readonly string _function;
        private readonly List<object> _args;
        private readonly Dictionary<string, object> _kwargs;

        public Args(string function, List<object> args, Dictionary<string, object> kwargs) {
            _function = function;
            _args = args ?? new List<object>();
            _kwargs = kwargs;
        }

        public int Count => _args.Count;
        public List<object> Positional => _args;
        public Dictionary<string, object> Keywords => _kwargs;

        public object Get(int index, string name, object @default) {
            if (index < _args.Count) {
                return _args[index];
            }
            if (name != null && _kwargs != null && _kwargs.TryGetValue(name, out object value)) {
                return value;
            }
            if (@default == Required) {
                throw new TemplateRuntimeError($"{_function}() missing required argument '{name}' (pos {index + 1})");
            }
            return @default;
        }

        public bool Has(int index, string name) => index < _args.Count || (_kwargs != null && _kwargs.ContainsKey(name));
    }

    /// <summary>The semantics of Python's built-in types, as the templates see them.</summary>
    internal static class Py {

        public static bool IsNumber(object o) => o is long || o is double || o is bool;
        public static bool IsInt(object o) => o is long || o is bool;

        public static long ToLong(object o) => o is bool b ? (b ? 1 : 0) : (long)o;
        public static double ToDouble(object o) => o is double d ? d : ToLong(o);

        public static string TypeName(object o) {
            switch (o) {
                case null: return "NoneType";
                case bool _: return "bool";
                case long _: return "int";
                case double _: return "float";
                case string _: return "str";
                case PyRange _: return "range";
                case List<object> _: return "list";
                case PyTuple _: return "tuple";
                case PyDict _: return "dict";
                case Namespace _: return "Namespace";
                case Undefined _: return "Undefined";
                case PyIterator it: return it.TypeName;
                case PySlice _: return "slice";
                case Macro _: return "Macro";
                case LoopContext _: return "LoopContext";
                case ICallableValue _: return "builtin_function_or_method";
                default: return o.GetType().Name;
            }
        }

        public static TemplateRuntimeError TypeError(string message) => new TemplateRuntimeError("TypeError: " + message);
        public static TemplateRuntimeError ValueError(string message) => new TemplateRuntimeError("ValueError: " + message);

        public static bool Truthy(object o) {
            switch (o) {
                case null: return false;
                case Undefined _: return false;
                case bool b: return b;
                case long l: return l != 0;
                case double d: return d != 0;
                case string s: return s.Length > 0;
                case List<object> list: return list.Count > 0;
                case PyTuple t: return t.Count > 0;
                case PyDict dict: return dict.Count > 0;
                default: return true;
            }
        }

        // Equality, hashing and ordering

        public static bool Eq(object a, object b) {
            if (a is Undefined || b is Undefined) {
                return a is Undefined && b is Undefined;
            }
            if (a == null || b == null) {
                return a == null && b == null;
            }
            if (IsNumber(a) && IsNumber(b)) {
                if (IsInt(a) && IsInt(b)) {
                    return ToLong(a) == ToLong(b);
                }
                return ToDouble(a) == ToDouble(b);
            }
            switch (a) {
                case string sa: return b is string sb && string.Equals(sa, sb, StringComparison.Ordinal);
                case PyRange ra: return b is PyRange rb && SequenceEq(ra, rb);
                case List<object> la: return b is List<object> lb && !(b is PyRange) && SequenceEq(la, lb);
                case PyTuple ta: return b is PyTuple tb && SequenceEq(ta, tb);
                case PyDict da:
                    if (!(b is PyDict db) || da.Count != db.Count) {
                        return false;
                    }
                    foreach (var pair in da) {
                        if (!db.TryGetValue(pair.Key, out object v) || !Eq(pair.Value, v)) {
                            return false;
                        }
                    }
                    return true;
                case Namespace na: return ReferenceEquals(na, b);
            }
            return ReferenceEquals(a, b) || a.Equals(b);
        }

        private static bool SequenceEq(IReadOnlyList<object> a, IReadOnlyList<object> b) {
            if (a.Count != b.Count) {
                return false;
            }
            for (int i = 0; i < a.Count; i++) {
                if (!Eq(a[i], b[i])) {
                    return false;
                }
            }
            return true;
        }

        public static int Hash(object o) {
            switch (o) {
                case null: return 0;
                case bool b: return (b ? 1L : 0L).GetHashCode();
                case long l: return l.GetHashCode();
                case double d:
                    if (Math.Floor(d) == d && d >= long.MinValue && d <= long.MaxValue) {
                        return ((long)d).GetHashCode();
                    }
                    return d.GetHashCode();
                case string s: return StringComparer.Ordinal.GetHashCode(s);
                case PyTuple t: {
                    int h = 17;
                    foreach (object item in t.Items) {
                        h = h * 31 + Hash(item);
                    }
                    return h;
                }
                case List<object> _:
                case PyDict _:
                    throw TypeError($"unhashable type: '{TypeName(o)}'");
                default: return RuntimeHelpers.GetHashCode(o);
            }
        }

        /// <summary>Compares two values for &lt;, &lt;=, &gt; and &gt;=; raises as Python for values without an order.</summary>
        public static int Compare(object a, object b, string op) {
            if (a is Undefined ua) {
                throw ua.Error();
            }
            if (b is Undefined ub) {
                throw ub.Error();
            }
            if (IsNumber(a) && IsNumber(b)) {
                if (IsInt(a) && IsInt(b)) {
                    return ToLong(a).CompareTo(ToLong(b));
                }
                double x = ToDouble(a), y = ToDouble(b);
                return x < y ? -1 : x > y ? 1 : 0;
            }
            if (a is string sa && b is string sb) {
                return CompareCodePoints(sa, sb);
            }
            if ((a is List<object> && b is List<object>) || (a is PyTuple && b is PyTuple)) {
                var la = (IReadOnlyList<object>)a;
                var lb = (IReadOnlyList<object>)b;
                for (int i = 0; i < la.Count && i < lb.Count; i++) {
                    if (!Eq(la[i], lb[i])) {
                        return Compare(la[i], lb[i], op);
                    }
                }
                return la.Count.CompareTo(lb.Count);
            }
            throw TypeError($"'{op}' not supported between instances of '{TypeName(a)}' and '{TypeName(b)}'");
        }

        // Strings

        public static string Str(object o) {
            switch (o) {
                case null: return "None";
                case Undefined _: return "";
                case bool b: return b ? "True" : "False";
                case long l: return l.ToString(CultureInfo.InvariantCulture);
                case double d: return FloatRepr(d);
                case string s: return s;
                default: return Repr(o);
            }
        }

        /// <summary>Compares strings by code point, as Python. UTF-16 order differs for characters above U+FFFF.</summary>
        private static int CompareCodePoints(string a, string b) {
            int i = 0, j = 0;
            while (i < a.Length && j < b.Length) {
                int ca = CodePointAt(a, i), cb = CodePointAt(b, j);
                if (ca != cb) {
                    return ca < cb ? -1 : 1;
                }
                i += ca > 0xFFFF ? 2 : 1;
                j += cb > 0xFFFF ? 2 : 1;
            }
            return Math.Sign((a.Length - i).CompareTo(b.Length - j));
        }

        private static int CodePointAt(string s, int index) {
            return char.IsHighSurrogate(s[index]) && index + 1 < s.Length && char.IsLowSurrogate(s[index + 1])
                ? char.ConvertToUtf32(s[index], s[index + 1])
                : s[index];
        }

        public static string Repr(object o) {
            switch (o) {
                case string s: return StrRepr(s);
                case PyRange r: return r.Step == 1 ? $"range({r.Start}, {r.Stop})" : $"range({r.Start}, {r.Stop}, {r.Step})";
                case List<object> list: return "[" + JoinRepr(list) + "]";
                case PyTuple t: return t.Count == 1 ? "(" + Repr(t[0]) + ",)" : "(" + JoinRepr(t) + ")";
                case PyDict dict: {
                    var sb = new StringBuilder("{");
                    bool first = true;
                    foreach (var pair in dict) {
                        if (!first) {
                            sb.Append(", ");
                        }
                        first = false;
                        sb.Append(Repr(pair.Key)).Append(": ").Append(Repr(pair.Value));
                    }
                    return sb.Append('}').ToString();
                }
                case Namespace ns: return "<Namespace " + Repr(ns.Attrs) + ">";
                case Undefined _: return "Undefined";
                case PyIterator it: return $"<{it.TypeName} object>";
                case PySlice s: return $"slice({Str(s.Start)}, {Str(s.Stop)}, {Str(s.Step)})";
                case Macro m: return $"<Macro '{m.Name}'>";
                case LoopContext loop: return $"<LoopContext {loop.Index}/{loop.Length}>";
                case ICallableValue f: return $"<built-in function {f.Name}>";
                default: return Str(o);
            }
        }

        private static string JoinRepr(IEnumerable<object> items) {
            var sb = new StringBuilder();
            foreach (object item in items) {
                if (sb.Length > 0) {
                    sb.Append(", ");
                }
                sb.Append(Repr(item));
            }
            return sb.ToString();
        }

        /// <summary>Python's repr of a str.</summary>
        public static string StrRepr(string s) {
            char quote = s.IndexOf('\'') >= 0 && s.IndexOf('"') < 0 ? '"' : '\'';
            var sb = new StringBuilder(s.Length + 2);
            sb.Append(quote);
            for (int i = 0; i < s.Length; i++) {
                char c = s[i];
                if (c == quote || c == '\\') {
                    sb.Append('\\').Append(c);
                } else if (c == '\t') {
                    sb.Append("\\t");
                } else if (c == '\n') {
                    sb.Append("\\n");
                } else if (c == '\r') {
                    sb.Append("\\r");
                } else if (char.IsHighSurrogate(c) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) {
                    int code = char.ConvertToUtf32(c, s[i + 1]);
                    if (IsPrintable(CharUnicodeInfo.GetUnicodeCategory(s, i), code)) {
                        sb.Append(c).Append(s[i + 1]);
                    } else {
                        sb.Append("\\U").Append(code.ToString("x8"));
                    }
                    i++;
                } else if (!IsPrintable(char.GetUnicodeCategory(c), c)) {
                    sb.Append(c < 0x100 ? "\\x" + ((int)c).ToString("x2") : "\\u" + ((int)c).ToString("x4"));
                } else {
                    sb.Append(c);
                }
            }
            return sb.Append(quote).ToString();
        }

        private static bool IsPrintable(UnicodeCategory category, int code) {
            if (code == ' ') {
                return true;
            }
            switch (category) {
                case UnicodeCategory.Control:
                case UnicodeCategory.Format:
                case UnicodeCategory.Surrogate:
                case UnicodeCategory.PrivateUse:
                case UnicodeCategory.OtherNotAssigned:
                case UnicodeCategory.LineSeparator:
                case UnicodeCategory.ParagraphSeparator:
                case UnicodeCategory.SpaceSeparator:
                    return false;
                default:
                    return true;
            }
        }

        /// <summary>Python's repr of a float: the shortest digits that give the same value back.</summary>
        public static string FloatRepr(double d) {
            if (double.IsNaN(d)) {
                return "nan";
            }
            if (double.IsInfinity(d)) {
                return d > 0 ? "inf" : "-inf";
            }
            if (d == 0) {
                return 1 / d < 0 ? "-0.0" : "0.0";
            }
            string r = null;
            for (int p = 1; p <= 17; p++) {
                r = d.ToString("E" + (p - 1), CultureInfo.InvariantCulture);
                if (double.Parse(r, CultureInfo.InvariantCulture) == d) {
                    break;
                }
            }
            bool negative = r[0] == '-';
            if (negative) {
                r = r.Substring(1);
            }
            int e = r.IndexOf('E');
            string digits = r.Substring(0, e).Replace(".", "").TrimEnd('0');
            if (digits.Length == 0) {
                digits = "0";
            }
            int exp = int.Parse(r.Substring(e + 1), CultureInfo.InvariantCulture);
            string text;
            if (exp >= -4 && exp < 16) {
                if (exp >= 0) {
                    string intPart = digits.Length > exp + 1 ? digits.Substring(0, exp + 1) : digits.PadRight(exp + 1, '0');
                    string frac = digits.Length > exp + 1 ? digits.Substring(exp + 1) : "0";
                    text = intPart + "." + frac;
                } else {
                    text = "0." + new string('0', -exp - 1) + digits;
                }
            } else {
                text = digits.Substring(0, 1) + (digits.Length > 1 ? "." + digits.Substring(1) : "")
                    + "e" + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00", CultureInfo.InvariantCulture);
            }
            return negative ? "-" + text : text;
        }

        public static bool HasSurrogates(string s) {
            foreach (char c in s) {
                if (char.IsSurrogate(c)) {
                    return true;
                }
            }
            return false;
        }

        /// <summary>The characters of a str as Python counts them: one per code point.</summary>
        public static List<string> CodePoints(string s) {
            var chars = new List<string>(s.Length);
            for (int i = 0; i < s.Length; i++) {
                if (char.IsHighSurrogate(s[i]) && i + 1 < s.Length && char.IsLowSurrogate(s[i + 1])) {
                    chars.Add(s.Substring(i, 2));
                    i++;
                } else {
                    chars.Add(s[i].ToString());
                }
            }
            return chars;
        }

        // Containers

        public static IEnumerable<object> Iterate(object o) {
            switch (o) {
                case Undefined _: return Array.Empty<object>();
                case string s: return CodePoints(s);
                case List<object> list: return list.ToArray();
                case PyTuple t: return t.Items;
                case PyDict d: return new List<object>(d.Keys);
                case PyIterator it: return it.Consume();
                default: throw TypeError($"'{TypeName(o)}' object is not iterable");
            }
        }

        public static List<object> ToList(object o) => new List<object>(Iterate(o));

        public static long Len(object o) {
            switch (o) {
                case Undefined _: return 0;
                case string s: return HasSurrogates(s) ? CodePoints(s).Count : s.Length;
                case List<object> list: return list.Count;
                case PyTuple t: return t.Count;
                case PyDict d: return d.Count;
                default: throw TypeError($"object of type '{TypeName(o)}' has no len()");
            }
        }

        public static bool Contains(object container, object item) {
            switch (container) {
                case string s:
                    if (!(item is string sub)) {
                        throw TypeError($"'in <string>' requires string as left operand, not {TypeName(item)}");
                    }
                    return s.IndexOf(sub, StringComparison.Ordinal) >= 0;
                case PyDict d: return d.ContainsKey(item);
                case Undefined _: return false;
                case List<object> _:
                case PyTuple _:
                case PyIterator _:
                    foreach (object x in Iterate(container)) {
                        if (Eq(x, item)) {
                            return true;
                        }
                    }
                    return false;
                default: throw TypeError($"argument of type '{TypeName(container)}' is not iterable");
            }
        }

        /// <summary><c>obj[key]</c> in Python. False where Python raises a TypeError or LookupError.</summary>
        public static bool TryGetItem(object obj, object key, out object value) {
            value = null;
            switch (obj) {
                case PyDict d:
                    if (key is List<object> || key is PyDict) {
                        return false;
                    }
                    return d.TryGetValue(key, out value);
                case List<object> _:
                case PyTuple _: {
                    var list = (IReadOnlyList<object>)obj;
                    if (key is PySlice slice) {
                        var items = new List<object>();
                        foreach (int i in slice.Indices(list.Count)) {
                            items.Add(list[i]);
                        }
                        value = obj is PyTuple ? new PyTuple(items.ToArray()) : (object)items;
                        return true;
                    }
                    if (!IsInt(key)) {
                        return false;
                    }
                    long index = ToLong(key);
                    if (index < 0) {
                        index += list.Count;
                    }
                    if (index < 0 || index >= list.Count) {
                        return false;
                    }
                    value = list[(int)index];
                    return true;
                }
                case string s: {
                    if (key is PySlice slice) {
                        var sb = new StringBuilder();
                        if (HasSurrogates(s)) {
                            List<string> chars = CodePoints(s);
                            foreach (int i in slice.Indices(chars.Count)) {
                                sb.Append(chars[i]);
                            }
                        } else {
                            foreach (int i in slice.Indices(s.Length)) {
                                sb.Append(s[i]);
                            }
                        }
                        value = sb.ToString();
                        return true;
                    }
                    if (!IsInt(key)) {
                        return false;
                    }
                    List<string> cps = HasSurrogates(s) ? CodePoints(s) : null;
                    int length = cps?.Count ?? s.Length;
                    long index = ToLong(key);
                    if (index < 0) {
                        index += length;
                    }
                    if (index < 0 || index >= length) {
                        return false;
                    }
                    value = cps != null ? cps[(int)index] : s[(int)index].ToString();
                    return true;
                }
                default:
                    return false;
            }
        }

        // Arithmetic

        private static void CheckDefined(object a, object b) {
            if (a is Undefined ua) {
                throw ua.Error();
            }
            if (b is Undefined ub) {
                throw ub.Error();
            }
        }

        private static TemplateRuntimeError Unsupported(string op, object a, object b) =>
            TypeError($"unsupported operand type(s) for {op}: '{TypeName(a)}' and '{TypeName(b)}'");

        public static object Add(object a, object b) {
            CheckDefined(a, b);
            if (IsNumber(a) && IsNumber(b)) {
                return IsInt(a) && IsInt(b) ? (object)unchecked(ToLong(a) + ToLong(b)) : ToDouble(a) + ToDouble(b);
            }
            if (a is string sa) {
                if (b is string sb) {
                    return sa + sb;
                }
                throw TypeError($"can only concatenate str (not \"{TypeName(b)}\") to str");
            }
            if (a is List<object> la) {
                if (b is List<object> lb) {
                    var list = new List<object>(la);
                    list.AddRange(lb);
                    return list;
                }
                throw TypeError($"can only concatenate list (not \"{TypeName(b)}\") to list");
            }
            if (a is PyTuple ta && b is PyTuple tb) {
                var items = new List<object>(ta.Items);
                items.AddRange(tb.Items);
                return new PyTuple(items.ToArray());
            }
            throw Unsupported("+", a, b);
        }

        public static object Sub(object a, object b) {
            CheckDefined(a, b);
            if (IsNumber(a) && IsNumber(b)) {
                return IsInt(a) && IsInt(b) ? (object)unchecked(ToLong(a) - ToLong(b)) : ToDouble(a) - ToDouble(b);
            }
            throw Unsupported("-", a, b);
        }

        public static object Mul(object a, object b) {
            CheckDefined(a, b);
            if (IsNumber(a) && IsNumber(b)) {
                return IsInt(a) && IsInt(b) ? (object)unchecked(ToLong(a) * ToLong(b)) : ToDouble(a) * ToDouble(b);
            }
            if (IsInt(b) && (a is string || a is List<object> || a is PyTuple)) {
                return Repeat(a, ToLong(b));
            }
            if (IsInt(a) && (b is string || b is List<object> || b is PyTuple)) {
                return Repeat(b, ToLong(a));
            }
            throw TypeError($"can't multiply sequence by non-int of type '{TypeName(b)}'");
        }

        private static object Repeat(object seq, long count) {
            if (seq is string s) {
                var sb = new StringBuilder();
                for (long i = 0; i < count; i++) {
                    sb.Append(s);
                }
                return sb.ToString();
            }
            var items = new List<object>();
            var source = (IReadOnlyList<object>)seq;
            for (long i = 0; i < count; i++) {
                items.AddRange(source);
            }
            return seq is PyTuple ? new PyTuple(items.ToArray()) : (object)items;
        }

        public static object Div(object a, object b) {
            CheckDefined(a, b);
            if (IsNumber(a) && IsNumber(b)) {
                double y = ToDouble(b);
                if (y == 0) {
                    throw new TemplateRuntimeError("ZeroDivisionError: division by zero");
                }
                return ToDouble(a) / y;
            }
            throw Unsupported("/", a, b);
        }

        public static object FloorDiv(object a, object b) {
            CheckDefined(a, b);
            if (IsNumber(a) && IsNumber(b)) {
                if (IsInt(a) && IsInt(b)) {
                    long x = ToLong(a), y = ToLong(b);
                    if (y == 0) {
                        throw new TemplateRuntimeError("ZeroDivisionError: integer division or modulo by zero");
                    }
                    long q = x / y;
                    if (x % y != 0 && (x < 0) != (y < 0)) {
                        q--;
                    }
                    return q;
                }
                double dy = ToDouble(b);
                if (dy == 0) {
                    throw new TemplateRuntimeError("ZeroDivisionError: float floor division by zero");
                }
                return Math.Floor(ToDouble(a) / dy);
            }
            throw Unsupported("//", a, b);
        }

        public static object Mod(object a, object b) {
            CheckDefined(a, b);
            if (a is string format) {
                return PyFormat.Percent(format, b);
            }
            if (IsNumber(a) && IsNumber(b)) {
                if (IsInt(a) && IsInt(b)) {
                    long x = ToLong(a), y = ToLong(b);
                    if (y == 0) {
                        throw new TemplateRuntimeError("ZeroDivisionError: integer division or modulo by zero");
                    }
                    long r = x % y;
                    if (r != 0 && (r < 0) != (y < 0)) {
                        r += y;
                    }
                    return r;
                }
                double dx = ToDouble(a), dy = ToDouble(b);
                if (dy == 0) {
                    throw new TemplateRuntimeError("ZeroDivisionError: float modulo");
                }
                double m = dx % dy;
                if (m != 0 && (m < 0) != (dy < 0)) {
                    m += dy;
                }
                return m;
            }
            throw Unsupported("%", a, b);
        }

        public static object Pow(object a, object b) {
            CheckDefined(a, b);
            if (IsNumber(a) && IsNumber(b)) {
                if (IsInt(a) && IsInt(b) && ToLong(b) >= 0) {
                    long x = ToLong(a), e = ToLong(b), r = 1;
                    unchecked {
                        while (e > 0) {
                            if ((e & 1) != 0) {
                                r *= x;
                            }
                            x *= x;
                            e >>= 1;
                        }
                    }
                    return r;
                }
                return Math.Pow(ToDouble(a), ToDouble(b));
            }
            throw Unsupported("** or pow()", a, b);
        }

        public static object Neg(object a) {
            if (a is Undefined u) {
                throw u.Error();
            }
            if (IsInt(a)) {
                return -ToLong(a);
            }
            if (a is double d) {
                return -d;
            }
            throw TypeError($"bad operand type for unary -: '{TypeName(a)}'");
        }

        public static object Pos(object a) {
            if (a is Undefined u) {
                throw u.Error();
            }
            if (IsInt(a)) {
                return ToLong(a);
            }
            if (a is double) {
                return a;
            }
            throw TypeError($"bad operand type for unary +: '{TypeName(a)}'");
        }
    }
}
