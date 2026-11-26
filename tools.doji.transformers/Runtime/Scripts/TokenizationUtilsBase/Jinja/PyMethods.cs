using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Doji.AI.Transformers.Jinja {

    /// <summary>
    /// The methods of str, list, tuple and dict, as the immutable sandbox of transformers allows them: methods that
    /// change a list or dict (append, pop, update, ...) give an unsafe undefined value, which raises when it is called.
    /// </summary>
    internal static class PyMethods {

        private static readonly HashSet<string> ListMutators = new HashSet<string> { "append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort" };
        private static readonly HashSet<string> DictMutators = new HashSet<string> { "clear", "pop", "popitem", "setdefault", "update" };

        /// <summary>Python's getattr(obj, name), with the safety check of the sandbox. False where Python raises an
        /// AttributeError.</summary>
        public static bool TryGetAttribute(object obj, string name, out object value) {
            value = null;
            if (name.StartsWith("__") && name.EndsWith("__")) {
                // Python finds dunder attributes on every object, and the sandbox makes them unsafe.
                value = Undefined.UnsafeMember(obj, name);
                return true;
            }
            switch (obj) {
                case string s:
                    value = StringMethod(s, name);
                    break;
                case List<object> list:
                    if (ListMutators.Contains(name)) {
                        value = Undefined.UnsafeMember(obj, name);
                        return true;
                    }
                    value = SequenceMethod(list, name, () => new List<object>(list));
                    break;
                case PyTuple tuple:
                    value = name == "copy" ? null : SequenceMethod(tuple, name, null);
                    break;
                case PyDict dict:
                    if (DictMutators.Contains(name)) {
                        value = Undefined.UnsafeMember(obj, name);
                        return true;
                    }
                    value = DictMethod(dict, name);
                    break;
                case Namespace ns:
                    return ns.Attrs.TryGetValue(name, out value);
                case LoopContext loop:
                    return loop.TryGetAttribute(name, out value);
                case Macro macro:
                    return macro.TryGetAttribute(name, out value);
                case double d:
                    if (name == "real") {
                        value = d;
                    } else if (name == "imag") {
                        value = 0.0;
                    } else if (name == "is_integer") {
                        value = new PyFunction(name, (a, k) => Math.Floor(d) == d && !double.IsInfinity(d));
                    }
                    break;
                case long l:
                    if (name == "real" || name == "numerator") {
                        value = l;
                    } else if (name == "imag") {
                        value = 0L;
                    } else if (name == "denominator") {
                        value = 1L;
                    }
                    break;
            }
            return value != null;
        }

        private static PyFunction Method(string name, PyFunctionBody body) => new PyFunction(name, body);

        private static PyFunction SequenceMethod(IReadOnlyList<object> items, string name, Func<object> copy) {
            switch (name) {
                case "index":
                    return Method(name, (args, kwargs) => {
                        object x = new Args(name, args, kwargs).Get(0, null, Args.Required);
                        for (int i = 0; i < items.Count; i++) {
                            if (Py.Eq(items[i], x)) {
                                return (long)i;
                            }
                        }
                        throw Py.ValueError($"{Py.Repr(x)} is not in list");
                    });
                case "count":
                    return Method(name, (args, kwargs) => {
                        object x = new Args(name, args, kwargs).Get(0, null, Args.Required);
                        long n = 0;
                        foreach (object item in items) {
                            if (Py.Eq(item, x)) {
                                n++;
                            }
                        }
                        return n;
                    });
                case "copy":
                    return copy != null ? Method(name, (args, kwargs) => copy()) : null;
                default:
                    return null;
            }
        }

        private static PyFunction DictMethod(PyDict dict, string name) {
            switch (name) {
                case "get":
                    return Method(name, (args, kwargs) => {
                        var a = new Args(name, args, kwargs);
                        object key = a.Get(0, null, Args.Required);
                        object @default = a.Get(1, null, null);
                        if (key is List<object> || key is PyDict) {
                            throw Py.TypeError($"unhashable type: '{Py.TypeName(key)}'");
                        }
                        return dict.TryGetValue(key, out object value) ? value : @default;
                    });
                case "items":
                    return Method(name, (args, kwargs) => {
                        var items = new List<object>();
                        foreach (var pair in dict) {
                            items.Add(new PyTuple(new[] { pair.Key, pair.Value }));
                        }
                        return items;
                    });
                case "keys": return Method(name, (args, kwargs) => new List<object>(dict.Keys));
                case "values": return Method(name, (args, kwargs) => new List<object>(dict.Values));
                case "copy": return Method(name, (args, kwargs) => dict.Copy());
                default: return null;
            }
        }

        // str

        public static bool IsSpace(char c) => char.IsWhiteSpace(c) || (c >= '\x1c' && c <= '\x1f');

        private static PyFunction StringMethod(string s, string name) {
            switch (name) {
                case "upper": return Method(name, (a, k) => s.ToUpperInvariant());
                case "lower": return Method(name, (a, k) => s.ToLowerInvariant());
                case "casefold": return Method(name, (a, k) => s.ToLowerInvariant());
                case "title": return Method(name, (a, k) => Title(s));
                case "capitalize": return Method(name, (a, k) => Capitalize(s));
                case "swapcase": return Method(name, (a, k) => SwapCase(s));
                case "strip": return Method(name, (a, k) => Strip(s, new Args(name, a, k).Get(0, "chars", null) as string, true, true));
                case "lstrip": return Method(name, (a, k) => Strip(s, new Args(name, a, k).Get(0, "chars", null) as string, true, false));
                case "rstrip": return Method(name, (a, k) => Strip(s, new Args(name, a, k).Get(0, "chars", null) as string, false, true));
                case "split": return Method(name, (a, k) => Split(s, new Args(name, a, k), false));
                case "rsplit": return Method(name, (a, k) => Split(s, new Args(name, a, k), true));
                case "splitlines": return Method(name, (a, k) => SplitLines(s, Py.Truthy(new Args(name, a, k).Get(0, "keepends", false))));
                case "startswith": return Method(name, (a, k) => StartsOrEndsWith(s, new Args(name, a, k), true));
                case "endswith": return Method(name, (a, k) => StartsOrEndsWith(s, new Args(name, a, k), false));
                case "replace": return Method(name, (a, k) => {
                    var args = new Args(name, a, k);
                    return Replace(s, Str(args.Get(0, "old", Args.Required)), Str(args.Get(1, "new", Args.Required)), Py.ToLong(args.Get(2, "count", -1L)));
                });
                case "find": return Method(name, (a, k) => (long)Find(s, new Args(name, a, k), false, false));
                case "rfind": return Method(name, (a, k) => (long)Find(s, new Args(name, a, k), true, false));
                case "index": return Method(name, (a, k) => (long)Find(s, new Args(name, a, k), false, true));
                case "rindex": return Method(name, (a, k) => (long)Find(s, new Args(name, a, k), true, true));
                case "count": return Method(name, (a, k) => Count(s, Str(new Args(name, a, k).Get(0, null, Args.Required))));
                case "join": return Method(name, (a, k) => {
                    var sb = new StringBuilder();
                    bool first = true;
                    foreach (object item in Py.Iterate(new Args(name, a, k).Get(0, null, Args.Required))) {
                        if (!(item is string text)) {
                            throw Py.TypeError($"sequence item: expected str instance, {Py.TypeName(item)} found");
                        }
                        if (!first) {
                            sb.Append(s);
                        }
                        first = false;
                        sb.Append(text);
                    }
                    return sb.ToString();
                });
                case "isdigit":
                case "isdecimal":
                case "isnumeric": return Method(name, (a, k) => s.Length > 0 && All(s, char.IsDigit));
                case "isalpha": return Method(name, (a, k) => s.Length > 0 && All(s, char.IsLetter));
                case "isalnum": return Method(name, (a, k) => s.Length > 0 && All(s, char.IsLetterOrDigit));
                case "isspace": return Method(name, (a, k) => s.Length > 0 && All(s, IsSpace));
                case "isupper": return Method(name, (a, k) => IsCase(s, true));
                case "islower": return Method(name, (a, k) => IsCase(s, false));
                case "istitle": return Method(name, (a, k) => s.Length > 0 && Title(s) == s && (IsCase(s, true) || IsCase(s, false) || HasCased(s)));
                case "center": return Method(name, (a, k) => Justify(s, new Args(name, a, k), 0));
                case "ljust": return Method(name, (a, k) => Justify(s, new Args(name, a, k), -1));
                case "rjust": return Method(name, (a, k) => Justify(s, new Args(name, a, k), 1));
                case "zfill": return Method(name, (a, k) => {
                    int width = (int)Py.ToLong(new Args(name, a, k).Get(0, null, Args.Required));
                    if (s.Length >= width) {
                        return s;
                    }
                    bool signed = s.Length > 0 && (s[0] == '-' || s[0] == '+');
                    return signed ? s[0] + s.Substring(1).PadLeft(width - 1, '0') : s.PadLeft(width, '0');
                });
                case "partition": return Method(name, (a, k) => Partition(s, Str(new Args(name, a, k).Get(0, null, Args.Required)), false));
                case "rpartition": return Method(name, (a, k) => Partition(s, Str(new Args(name, a, k).Get(0, null, Args.Required)), true));
                case "removeprefix": return Method(name, (a, k) => {
                    string prefix = Str(new Args(name, a, k).Get(0, null, Args.Required));
                    return prefix.Length > 0 && s.StartsWith(prefix, StringComparison.Ordinal) ? s.Substring(prefix.Length) : s;
                });
                case "removesuffix": return Method(name, (a, k) => {
                    string suffix = Str(new Args(name, a, k).Get(0, null, Args.Required));
                    return suffix.Length > 0 && s.EndsWith(suffix, StringComparison.Ordinal) ? s.Substring(0, s.Length - suffix.Length) : s;
                });
                case "format": return Method(name, (a, k) => PyFormat.Format(s, a, k));
                default: return null;
            }
        }

        private static string Str(object o) {
            if (o is string s) {
                return s;
            }
            throw Py.TypeError($"must be str, not {Py.TypeName(o)}");
        }

        private static bool All(string s, Func<char, bool> predicate) {
            foreach (char c in s) {
                if (!predicate(c)) {
                    return false;
                }
            }
            return true;
        }

        private static bool IsCased(char c) => char.IsUpper(c) || char.IsLower(c) || char.GetUnicodeCategory(c) == UnicodeCategory.TitlecaseLetter;

        private static bool HasCased(string s) {
            foreach (char c in s) {
                if (IsCased(c)) {
                    return true;
                }
            }
            return false;
        }

        private static bool IsCase(string s, bool upper) {
            bool cased = false;
            foreach (char c in s) {
                if (upper ? char.IsLower(c) : char.IsUpper(c)) {
                    return false;
                }
                cased |= IsCased(c);
            }
            return cased;
        }

        /// <summary>Python's str.title: a cased character after an uncased one starts a word.</summary>
        public static string Title(string s) {
            var sb = new StringBuilder(s.Length);
            bool previousCased = false;
            foreach (char c in s) {
                sb.Append(previousCased ? char.ToLowerInvariant(c) : char.ToUpperInvariant(c));
                previousCased = IsCased(c);
            }
            return sb.ToString();
        }

        public static string Capitalize(string s) {
            if (s.Length == 0) {
                return s;
            }
            return char.ToUpperInvariant(s[0]) + s.Substring(1).ToLowerInvariant();
        }

        private static string SwapCase(string s) {
            var sb = new StringBuilder(s.Length);
            foreach (char c in s) {
                sb.Append(char.IsUpper(c) ? char.ToLowerInvariant(c) : char.IsLower(c) ? char.ToUpperInvariant(c) : c);
            }
            return sb.ToString();
        }

        /// <summary>Python's str.strip, lstrip and rstrip: whitespace, or any of <paramref name="chars"/>.</summary>
        public static string Strip(string s, string chars, bool left, bool right) {
            Func<char, bool> strip = chars == null ? (Func<char, bool>)IsSpace : c => chars.IndexOf(c) >= 0;
            int start = 0, end = s.Length;
            if (left) {
                while (start < end && strip(s[start])) {
                    start++;
                }
            }
            if (right) {
                while (end > start && strip(s[end - 1])) {
                    end--;
                }
            }
            return s.Substring(start, end - start);
        }

        private static List<object> Split(string s, Args a, bool fromRight) {
            object sepValue = a.Get(0, "sep", null);
            long maxSplit = Py.ToLong(a.Get(1, "maxsplit", -1L));
            var parts = new List<object>();
            if (sepValue == null) {
                // Runs of whitespace separate, and the result has no empty strings.
                var words = new List<string>();
                if (!fromRight) {
                    int i = 0;
                    while (i < s.Length) {
                        while (i < s.Length && IsSpace(s[i])) {
                            i++;
                        }
                        if (i >= s.Length) {
                            break;
                        }
                        if (maxSplit >= 0 && words.Count >= maxSplit) {
                            words.Add(s.Substring(i));
                            break;
                        }
                        int start = i;
                        while (i < s.Length && !IsSpace(s[i])) {
                            i++;
                        }
                        words.Add(s.Substring(start, i - start));
                    }
                } else {
                    int i = s.Length;
                    while (i > 0) {
                        while (i > 0 && IsSpace(s[i - 1])) {
                            i--;
                        }
                        if (i <= 0) {
                            break;
                        }
                        if (maxSplit >= 0 && words.Count >= maxSplit) {
                            words.Insert(0, s.Substring(0, i));
                            break;
                        }
                        int end = i;
                        while (i > 0 && !IsSpace(s[i - 1])) {
                            i--;
                        }
                        words.Insert(0, s.Substring(i, end - i));
                    }
                }
                parts.AddRange(words);
                return parts;
            }
            string sep = Str(sepValue);
            if (sep.Length == 0) {
                throw Py.ValueError("empty separator");
            }
            if (!fromRight) {
                int start = 0;
                while (maxSplit < 0 || parts.Count < maxSplit) {
                    int i = s.IndexOf(sep, start, StringComparison.Ordinal);
                    if (i < 0) {
                        break;
                    }
                    parts.Add(s.Substring(start, i - start));
                    start = i + sep.Length;
                }
                parts.Add(s.Substring(start));
            } else {
                int end = s.Length;
                var reversed = new List<object>();
                while (maxSplit < 0 || reversed.Count < maxSplit) {
                    int i = end - sep.Length < 0 ? -1 : s.LastIndexOf(sep, end - 1, end, StringComparison.Ordinal);
                    if (i < 0 || i + sep.Length > end) {
                        break;
                    }
                    reversed.Add(s.Substring(i + sep.Length, end - i - sep.Length));
                    end = i;
                }
                reversed.Add(s.Substring(0, end));
                reversed.Reverse();
                parts.AddRange(reversed);
            }
            return parts;
        }

        private static bool IsLineBreak(char c) =>
            c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == '\x1c' || c == '\x1d' || c == '\x1e' || c == '\x85' || c == '\u2028' || c == '\u2029';

        /// <summary>Python's str.splitlines.</summary>
        public static List<object> SplitLines(string s, bool keepEnds) {
            var lines = new List<object>();
            int start = 0, i = 0;
            while (i < s.Length) {
                if (!IsLineBreak(s[i])) {
                    i++;
                    continue;
                }
                int end = i;
                i += s[i] == '\r' && i + 1 < s.Length && s[i + 1] == '\n' ? 2 : 1;
                lines.Add(s.Substring(start, (keepEnds ? i : end) - start));
                start = i;
            }
            if (start < s.Length) {
                lines.Add(s.Substring(start));
            }
            return lines;
        }

        private static (int start, int end) Range(string s, Args a, int startIndex) {
            int start = 0, end = s.Length;
            object startValue = a.Get(startIndex, null, null);
            object endValue = a.Get(startIndex + 1, null, null);
            if (startValue != null) {
                start = (int)Py.ToLong(startValue);
                if (start < 0) {
                    start = Math.Max(0, start + s.Length);
                }
                start = Math.Min(start, s.Length);
            }
            if (endValue != null) {
                end = (int)Py.ToLong(endValue);
                if (end < 0) {
                    end = Math.Max(0, end + s.Length);
                }
                end = Math.Min(end, s.Length);
            }
            return (start, Math.Max(start, end));
        }

        private static bool StartsOrEndsWith(string s, Args a, bool starts) {
            object affix = a.Get(0, null, Args.Required);
            var (start, end) = Range(s, a, 1);
            string part = s.Substring(start, end - start);
            if (affix is PyTuple tuple) {
                foreach (object item in tuple.Items) {
                    if (starts ? part.StartsWith(Str(item), StringComparison.Ordinal) : part.EndsWith(Str(item), StringComparison.Ordinal)) {
                        return true;
                    }
                }
                return false;
            }
            if (!(affix is string text)) {
                throw Py.TypeError($"{(starts ? "startswith" : "endswith")} first arg must be str or a tuple of str, not {Py.TypeName(affix)}");
            }
            return starts ? part.StartsWith(text, StringComparison.Ordinal) : part.EndsWith(text, StringComparison.Ordinal);
        }

        /// <summary>Python's str.replace. An empty <paramref name="old"/> inserts <paramref name="new"/> between all
        /// characters.</summary>
        public static string Replace(string s, string old, string @new, long count) {
            if (count == 0) {
                return s;
            }
            var sb = new StringBuilder();
            long remaining = count < 0 ? long.MaxValue : count;
            if (old.Length == 0) {
                List<string> chars = Py.CodePoints(s);
                for (int i = 0; i < chars.Count; i++) {
                    if (remaining > 0) {
                        sb.Append(@new);
                        remaining--;
                    }
                    sb.Append(chars[i]);
                }
                if (remaining > 0) {
                    sb.Append(@new);
                }
                return sb.ToString();
            }
            int start = 0;
            while (remaining > 0) {
                int i = s.IndexOf(old, start, StringComparison.Ordinal);
                if (i < 0) {
                    break;
                }
                sb.Append(s, start, i - start).Append(@new);
                start = i + old.Length;
                remaining--;
            }
            return sb.Append(s, start, s.Length - start).ToString();
        }

        private static int Find(string s, Args a, bool fromRight, bool raise) {
            string sub = Str(a.Get(0, null, Args.Required));
            var (start, end) = Range(s, a, 1);
            string part = s.Substring(start, end - start);
            int i = fromRight ? part.LastIndexOf(sub, StringComparison.Ordinal) : part.IndexOf(sub, StringComparison.Ordinal);
            if (i < 0) {
                if (raise) {
                    throw Py.ValueError("substring not found");
                }
                return -1;
            }
            return i + start;
        }

        private static long Count(string s, string sub) {
            if (sub.Length == 0) {
                return Py.Len(s) + 1;
            }
            long n = 0;
            int i = 0;
            while ((i = s.IndexOf(sub, i, StringComparison.Ordinal)) >= 0) {
                n++;
                i += sub.Length;
            }
            return n;
        }

        private static string Justify(string s, Args a, int direction) {
            int width = (int)Py.ToLong(a.Get(0, null, Args.Required));
            string fill = a.Get(1, null, " ") as string ?? " ";
            if (fill.Length != 1) {
                throw Py.TypeError("The fill character must be exactly one character long");
            }
            if (s.Length >= width) {
                return s;
            }
            int padding = width - s.Length;
            if (direction < 0) {
                return s + new string(fill[0], padding);
            }
            if (direction > 0) {
                return new string(fill[0], padding) + s;
            }
            // CPython puts the odd padding character on the left when the width is odd.
            int left = padding / 2 + (padding & width & 1);
            return new string(fill[0], left) + s + new string(fill[0], padding - left);
        }

        private static PyTuple Partition(string s, string sep, bool fromRight) {
            if (sep.Length == 0) {
                throw Py.ValueError("empty separator");
            }
            int i = fromRight ? s.LastIndexOf(sep, StringComparison.Ordinal) : s.IndexOf(sep, StringComparison.Ordinal);
            if (i < 0) {
                return fromRight ? new PyTuple(new object[] { "", "", s }) : new PyTuple(new object[] { s, "", "" });
            }
            return new PyTuple(new object[] { s.Substring(0, i), sep, s.Substring(i + sep.Length) });
        }
    }
}
