using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;

namespace Doji.AI.Transformers.Jinja {

    /// <summary>Python's json.dumps, printf-style <c>%</c> formatting, str.format and strftime.</summary>
    internal static class PyFormat {

        // json.dumps

        /// <summary>
        /// <c>json.dumps(value, ensure_ascii, indent, separators, sort_keys)</c>, which the tojson filter of
        /// transformers calls.
        /// </summary>
        public static string JsonDumps(object value, bool ensureAscii = false, object indent = null, PyTuple separators = null, bool sortKeys = false) {
            string indentText = null;
            if (indent is string s) {
                indentText = s;
            } else if (indent != null && Py.IsInt(indent)) {
                indentText = new string(' ', (int)Math.Max(0, Py.ToLong(indent)));
            } else if (indent != null) {
                throw Py.TypeError($"can't multiply sequence by non-int of type '{Py.TypeName(indent)}'");
            }
            string itemSeparator = indentText != null ? "," : ", ";
            string keySeparator = ": ";
            if (separators != null) {
                if (separators.Count != 2) {
                    throw Py.ValueError("too many values to unpack (expected 2)");
                }
                itemSeparator = (string)separators[0];
                keySeparator = (string)separators[1];
            }
            var sb = new StringBuilder();
            var writer = new JsonWriter(sb, ensureAscii, indentText, itemSeparator, keySeparator, sortKeys);
            writer.Write(value, 0);
            return sb.ToString();
        }

        private sealed class JsonWriter {

            private readonly StringBuilder _sb;
            private readonly bool _ensureAscii;
            private readonly string _indent;
            private readonly string _itemSeparator, _keySeparator;
            private readonly bool _sortKeys;

            public JsonWriter(StringBuilder sb, bool ensureAscii, string indent, string itemSeparator, string keySeparator, bool sortKeys) {
                _sb = sb;
                _ensureAscii = ensureAscii;
                _indent = indent;
                _itemSeparator = itemSeparator;
                _keySeparator = keySeparator;
                _sortKeys = sortKeys;
            }

            public void Write(object value, int level) {
                switch (value) {
                    case null: _sb.Append("null"); break;
                    case bool b: _sb.Append(b ? "true" : "false"); break;
                    case long l: _sb.Append(l.ToString(CultureInfo.InvariantCulture)); break;
                    case double d: _sb.Append(Float(d)); break;
                    case string s: WriteString(s); break;
                    case List<object> list: WriteArray(list, level); break;
                    case PyTuple t: WriteArray(t, level); break;
                    case PyDict dict: WriteObject(dict, level); break;
                    default: throw Py.TypeError($"Object of type {Py.TypeName(value)} is not JSON serializable");
                }
            }

            private static string Float(double d) {
                if (double.IsNaN(d)) {
                    return "NaN";
                }
                if (double.IsInfinity(d)) {
                    return d > 0 ? "Infinity" : "-Infinity";
                }
                return Py.FloatRepr(d);
            }

            private void NewLine(int level) {
                _sb.Append('\n');
                for (int i = 0; i < level; i++) {
                    _sb.Append(_indent);
                }
            }

            private void WriteArray(IReadOnlyList<object> items, int level) {
                if (items.Count == 0) {
                    _sb.Append("[]");
                    return;
                }
                _sb.Append('[');
                for (int i = 0; i < items.Count; i++) {
                    if (i > 0) {
                        _sb.Append(_itemSeparator);
                    }
                    if (_indent != null) {
                        NewLine(level + 1);
                    }
                    Write(items[i], level + 1);
                }
                if (_indent != null) {
                    NewLine(level);
                }
                _sb.Append(']');
            }

            private void WriteObject(PyDict dict, int level) {
                if (dict.Count == 0) {
                    _sb.Append("{}");
                    return;
                }
                IEnumerable<KeyValuePair<object, object>> pairs = dict;
                if (_sortKeys) {
                    var list = dict.ToList();
                    list.Sort((x, y) => Py.Compare(x.Key, y.Key, "<"));
                    pairs = list;
                }
                _sb.Append('{');
                bool first = true;
                foreach (var pair in pairs) {
                    if (!first) {
                        _sb.Append(_itemSeparator);
                    }
                    first = false;
                    if (_indent != null) {
                        NewLine(level + 1);
                    }
                    WriteString(Key(pair.Key));
                    _sb.Append(_keySeparator);
                    Write(pair.Value, level + 1);
                }
                if (_indent != null) {
                    NewLine(level);
                }
                _sb.Append('}');
            }

            private static string Key(object key) {
                switch (key) {
                    case string s: return s;
                    case double d: return Float(d);
                    case bool b: return b ? "true" : "false";
                    case long l: return l.ToString(CultureInfo.InvariantCulture);
                    case null: return "null";
                    default: throw Py.TypeError($"keys must be str, int, float, bool or None, not {Py.TypeName(key)}");
                }
            }

            private void WriteString(string s) {
                _sb.Append('"');
                foreach (char c in s) {
                    switch (c) {
                        case '"': _sb.Append("\\\""); break;
                        case '\\': _sb.Append("\\\\"); break;
                        case '\n': _sb.Append("\\n"); break;
                        case '\r': _sb.Append("\\r"); break;
                        case '\t': _sb.Append("\\t"); break;
                        case '\b': _sb.Append("\\b"); break;
                        case '\f': _sb.Append("\\f"); break;
                        default:
                            if (c < 0x20 || (_ensureAscii && c > 0x7e)) {
                                _sb.Append("\\u").Append(((int)c).ToString("x4"));
                            } else {
                                _sb.Append(c);
                            }
                            break;
                    }
                }
                _sb.Append('"');
            }
        }

        // printf-style formatting: str % values

        public static string Percent(string format, object values) {
            List<object> args = values is PyTuple t ? new List<object>(t.Items) : new List<object> { values };
            PyDict mapping = values as PyDict;
            int next = 0;
            var sb = new StringBuilder();
            for (int i = 0; i < format.Length; i++) {
                char c = format[i];
                if (c != '%') {
                    sb.Append(c);
                    continue;
                }
                if (++i >= format.Length) {
                    throw Py.ValueError("incomplete format");
                }
                object arg = null;
                bool hasArg = false;
                if (format[i] == '(') {
                    int end = format.IndexOf(')', i);
                    if (end < 0 || mapping == null) {
                        throw Py.TypeError("format requires a mapping");
                    }
                    string key = format.Substring(i + 1, end - i - 1);
                    if (!mapping.TryGetValue(key, out arg)) {
                        throw new TemplateRuntimeError($"KeyError: {Py.Repr(key)}");
                    }
                    hasArg = true;
                    i = end + 1;
                }
                string flags = "";
                while (i < format.Length && "-+ #0".IndexOf(format[i]) >= 0) {
                    flags += format[i++];
                }
                int width = ReadNumber(format, ref i, args, ref next);
                int precision = -1;
                if (i < format.Length && format[i] == '.') {
                    i++;
                    precision = Math.Max(0, ReadNumber(format, ref i, args, ref next));
                }
                if (i >= format.Length) {
                    throw Py.ValueError("incomplete format");
                }
                char type = format[i];
                if (type == '%') {
                    sb.Append('%');
                    continue;
                }
                if (!hasArg) {
                    if (mapping != null && !(values is PyTuple)) {
                        arg = values;
                    } else {
                        if (next >= args.Count) {
                            throw Py.TypeError("not enough arguments for format string");
                        }
                        arg = args[next++];
                    }
                }
                sb.Append(Pad(FormatOne(type, arg, flags, precision), width, flags.Contains("-"), flags.Contains("0") && type != 's' && type != 'r'));
            }
            if (mapping == null && next < args.Count) {
                throw Py.TypeError("not all arguments converted during string formatting");
            }
            return sb.ToString();
        }

        private static int ReadNumber(string format, ref int i, List<object> args, ref int next) {
            if (i < format.Length && format[i] == '*') {
                i++;
                return (int)Py.ToLong(args[next++]);
            }
            int start = i;
            while (i < format.Length && char.IsDigit(format[i])) {
                i++;
            }
            return i > start ? int.Parse(format.Substring(start, i - start), CultureInfo.InvariantCulture) : -1;
        }

        private static string FormatOne(char type, object arg, string flags, int precision) {
            string sign = flags.Contains("+") ? "+" : flags.Contains(" ") ? " " : "";
            switch (type) {
                case 's': {
                    string s = Py.Str(arg);
                    return precision >= 0 && precision < s.Length ? s.Substring(0, precision) : s;
                }
                case 'r': return Py.Repr(arg);
                case 'd':
                case 'i':
                case 'u': {
                    if (!Py.IsNumber(arg)) {
                        throw Py.TypeError($"%{type} format: a real number is required, not {Py.TypeName(arg)}");
                    }
                    long l = Py.IsInt(arg) ? Py.ToLong(arg) : (long)Math.Truncate((double)arg);
                    return (l >= 0 ? sign : "") + l.ToString(CultureInfo.InvariantCulture);
                }
                case 'f':
                case 'F':
                case 'e':
                case 'E':
                case 'g':
                case 'G': {
                    if (!Py.IsNumber(arg)) {
                        throw Py.TypeError($"must be real number, not {Py.TypeName(arg)}");
                    }
                    double d = Py.ToDouble(arg);
                    return (d >= 0 ? sign : "") + FormatFloat(d, type, precision < 0 ? 6 : precision);
                }
                case 'x':
                case 'X':
                case 'o': {
                    long l = Py.ToLong(arg);
                    string digits = type == 'o' ? Convert.ToString(Math.Abs(l), 8) : Math.Abs(l).ToString(type == 'x' ? "x" : "X");
                    return (l < 0 ? "-" : sign) + digits;
                }
                case 'c': return arg is string s1 ? s1 : char.ConvertFromUtf32((int)Py.ToLong(arg));
                default: throw Py.ValueError($"unsupported format character '{type}'");
            }
        }

        private static string FormatFloat(double d, char type, int precision) {
            switch (char.ToLowerInvariant(type)) {
                case 'f': return d.ToString("F" + precision, CultureInfo.InvariantCulture);
                case 'e': {
                    string s = d.ToString((type == 'e' ? "e" : "E") + precision, CultureInfo.InvariantCulture);
                    // .NET writes three exponent digits, Python at least two.
                    int e = s.IndexOfAny(new[] { 'e', 'E' });
                    int exp = int.Parse(s.Substring(e + 1), CultureInfo.InvariantCulture);
                    return s.Substring(0, e + 1) + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00", CultureInfo.InvariantCulture);
                }
                default: {
                    if (precision == 0) {
                        precision = 1;
                    }
                    if (d == 0) {
                        return "0";
                    }
                    int exp = (int)Math.Floor(Math.Log10(Math.Abs(d)));
                    if (exp < -4 || exp >= precision) {
                        string s = FormatFloat(d, type == 'g' ? 'e' : 'E', precision - 1);
                        int e = s.IndexOfAny(new[] { 'e', 'E' });
                        string mantissa = s.Substring(0, e);
                        if (mantissa.Contains(".")) {
                            mantissa = mantissa.TrimEnd('0').TrimEnd('.');
                        }
                        return mantissa + s.Substring(e);
                    }
                    string f = d.ToString("F" + Math.Max(0, precision - 1 - exp), CultureInfo.InvariantCulture);
                    return f.Contains(".") ? f.TrimEnd('0').TrimEnd('.') : f;
                }
            }
        }

        private static string Pad(string s, int width, bool left, bool zero) {
            if (width <= s.Length) {
                return s;
            }
            if (left) {
                return s.PadRight(width);
            }
            if (zero) {
                bool signed = s.Length > 0 && (s[0] == '-' || s[0] == '+' || s[0] == ' ');
                return signed ? s[0] + s.Substring(1).PadLeft(width - 1, '0') : s.PadLeft(width, '0');
            }
            return s.PadLeft(width);
        }

        // str.format

        public static string Format(string format, List<object> args, Dictionary<string, object> kwargs) {
            var sb = new StringBuilder();
            int auto = 0;
            for (int i = 0; i < format.Length; i++) {
                char c = format[i];
                if (c == '{') {
                    if (i + 1 < format.Length && format[i + 1] == '{') {
                        sb.Append('{');
                        i++;
                        continue;
                    }
                    int end = format.IndexOf('}', i);
                    if (end < 0) {
                        throw Py.ValueError("Single '{' encountered in format string");
                    }
                    string field = format.Substring(i + 1, end - i - 1);
                    string spec = "";
                    char conversion = '\0';
                    int colon = field.IndexOf(':');
                    if (colon >= 0) {
                        spec = field.Substring(colon + 1);
                        field = field.Substring(0, colon);
                    }
                    int bang = field.IndexOf('!');
                    if (bang >= 0) {
                        conversion = field[bang + 1];
                        field = field.Substring(0, bang);
                    }
                    object value;
                    if (field.Length == 0) {
                        value = args[auto++];
                    } else if (int.TryParse(field, NumberStyles.None, CultureInfo.InvariantCulture, out int index)) {
                        value = args[index];
                    } else if (kwargs == null || !kwargs.TryGetValue(field, out value)) {
                        throw new TemplateRuntimeError($"KeyError: {Py.Repr(field)}");
                    }
                    if (conversion == 'r') {
                        value = Py.Repr(value);
                    } else if (conversion == 's') {
                        value = Py.Str(value);
                    }
                    sb.Append(FormatSpec(value, spec));
                    i = end;
                } else if (c == '}') {
                    if (i + 1 < format.Length && format[i + 1] == '}') {
                        i++;
                    }
                    sb.Append('}');
                } else {
                    sb.Append(c);
                }
            }
            return sb.ToString();
        }

        /// <summary>Python's format(value, spec) for the common specs: [[fill]align][sign][0][width][.precision][type].</summary>
        private static string FormatSpec(object value, string spec) {
            if (spec.Length == 0) {
                return Py.Str(value);
            }
            int i = 0;
            char fill = ' ', align = '\0';
            if (spec.Length >= 2 && "<>^=".IndexOf(spec[1]) >= 0) {
                fill = spec[0];
                align = spec[1];
                i = 2;
            } else if ("<>^=".IndexOf(spec[0]) >= 0) {
                align = spec[0];
                i = 1;
            }
            string sign = "";
            if (i < spec.Length && "+- ".IndexOf(spec[i]) >= 0) {
                sign = spec[i++].ToString();
            }
            if (i < spec.Length && spec[i] == '0') {
                fill = '0';
                if (align == '\0') {
                    align = '=';
                }
                i++;
            }
            int width = 0;
            while (i < spec.Length && char.IsDigit(spec[i])) {
                width = width * 10 + (spec[i++] - '0');
            }
            int precision = -1;
            if (i < spec.Length && spec[i] == '.') {
                i++;
                precision = 0;
                while (i < spec.Length && char.IsDigit(spec[i])) {
                    precision = precision * 10 + (spec[i++] - '0');
                }
            }
            char type = i < spec.Length ? spec[i] : '\0';
            string text;
            if (value is string s) {
                text = precision >= 0 && precision < s.Length ? s.Substring(0, precision) : s;
                if (align == '\0') {
                    align = '<';
                }
            } else if (Py.IsNumber(value)) {
                string flags = sign == "-" ? "" : sign;
                if (type == '\0') {
                    text = precision >= 0 ? FormatOne('g', value, flags, precision) : (Py.ToDouble(value) >= 0 ? flags : "") + Py.Str(value);
                } else if (type == '%') {
                    text = FormatOne('f', Py.ToDouble(value) * 100, flags, precision < 0 ? 6 : precision) + "%";
                } else if (type == 'd' || type == 'n') {
                    text = FormatOne('d', value, flags, precision);
                } else {
                    text = FormatOne(type, value, flags, precision);
                }
                if (align == '\0') {
                    align = '>';
                }
            } else {
                text = Py.Str(value);
                if (align == '\0') {
                    align = '<';
                }
            }
            if (text.Length >= width) {
                return text;
            }
            int padding = width - text.Length;
            switch (align) {
                case '<': return text + new string(fill, padding);
                case '^': return new string(fill, padding / 2) + text + new string(fill, padding - padding / 2);
                case '=':
                    if (text.Length > 0 && (text[0] == '-' || text[0] == '+' || text[0] == ' ')) {
                        return text[0] + new string(fill, padding) + text.Substring(1);
                    }
                    return new string(fill, padding) + text;
                default: return new string(fill, padding) + text;
            }
        }

        // strftime

        private static readonly string[] Days = { "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday" };
        private static readonly string[] Months = { "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December" };

        /// <summary>Python's datetime.strftime in the C locale, with the glibc <c>%-d</c> form without padding.</summary>
        public static string Strftime(DateTime t, string format) {
            var sb = new StringBuilder();
            for (int i = 0; i < format.Length; i++) {
                char c = format[i];
                if (c != '%' || i + 1 >= format.Length) {
                    sb.Append(c);
                    continue;
                }
                char code = format[++i];
                bool noPad = false;
                if (code == '-' && i + 1 < format.Length) {
                    noPad = true;
                    code = format[++i];
                }
                string two(int v) => noPad ? v.ToString(CultureInfo.InvariantCulture) : v.ToString("00", CultureInfo.InvariantCulture);
                switch (code) {
                    case 'a': sb.Append(Days[(int)t.DayOfWeek].Substring(0, 3)); break;
                    case 'A': sb.Append(Days[(int)t.DayOfWeek]); break;
                    case 'w': sb.Append((int)t.DayOfWeek); break;
                    case 'd': sb.Append(two(t.Day)); break;
                    case 'e': sb.Append(t.Day.ToString(CultureInfo.InvariantCulture).PadLeft(2)); break;
                    case 'b':
                    case 'h': sb.Append(Months[t.Month - 1].Substring(0, 3)); break;
                    case 'B': sb.Append(Months[t.Month - 1]); break;
                    case 'm': sb.Append(two(t.Month)); break;
                    case 'y': sb.Append(two(t.Year % 100)); break;
                    case 'Y': sb.Append(t.Year.ToString(CultureInfo.InvariantCulture)); break;
                    case 'H': sb.Append(two(t.Hour)); break;
                    case 'I': sb.Append(two(t.Hour % 12 == 0 ? 12 : t.Hour % 12)); break;
                    case 'p': sb.Append(t.Hour < 12 ? "AM" : "PM"); break;
                    case 'M': sb.Append(two(t.Minute)); break;
                    case 'S': sb.Append(two(t.Second)); break;
                    case 'f': sb.Append((t.Ticks % TimeSpan.TicksPerSecond / 10).ToString("000000", CultureInfo.InvariantCulture)); break;
                    case 'j': sb.Append(noPad ? t.DayOfYear.ToString(CultureInfo.InvariantCulture) : t.DayOfYear.ToString("000", CultureInfo.InvariantCulture)); break;
                    case 'z':
                    case 'Z': break;
                    case 'c': sb.Append(Strftime(t, "%a %b %e %H:%M:%S %Y")); break;
                    case 'x': sb.Append(Strftime(t, "%m/%d/%y")); break;
                    case 'X': sb.Append(Strftime(t, "%H:%M:%S")); break;
                    case 'D': sb.Append(Strftime(t, "%m/%d/%y")); break;
                    case 'F': sb.Append(Strftime(t, "%Y-%m-%d")); break;
                    case 'T': sb.Append(Strftime(t, "%H:%M:%S")); break;
                    case 'R': sb.Append(Strftime(t, "%H:%M")); break;
                    case 'n': sb.Append('\n'); break;
                    case 't': sb.Append('\t'); break;
                    case '%': sb.Append('%'); break;
                    default: sb.Append('%').Append(noPad ? "-" : "").Append(code); break;
                }
            }
            return sb.ToString();
        }
    }
}
