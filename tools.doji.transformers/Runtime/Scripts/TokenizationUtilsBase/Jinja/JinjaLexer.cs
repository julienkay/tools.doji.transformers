using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Doji.AI.Transformers.Jinja {

    internal enum TokenType { Data, Name, String, Integer, Float, Operator, BlockBegin, BlockEnd, VariableBegin, VariableEnd, Eof }

    internal readonly struct Token {

        public readonly TokenType Type;
        public readonly string Value;
        public readonly int Position;

        public Token(TokenType type, string value, int position) {
            Type = type;
            Value = value;
            Position = position;
        }

        public bool Is(TokenType type, string value) => Type == type && Value == value;
        public bool IsName(string value) => Type == TokenType.Name && Value == value;
        public bool IsOperator(string value) => Type == TokenType.Operator && Value == value;

        public override string ToString() => Type == TokenType.Eof ? "end of template" : $"'{Value}'";
    }

    /// <summary>
    /// Splits a template into tokens, as the lexer of Jinja does (jinja2/lexer.py), with the whitespace control of
    /// <c>trim_blocks</c>, <c>lstrip_blocks</c>, <c>{%-</c>, <c>-%}</c>, <c>{%+</c> and <c>+%}</c>.
    /// </summary>
    internal static class JinjaLexer {

        private static readonly Regex Whitespace = new Regex(@"\G\s+");
        private static readonly Regex FloatLiteral = new Regex(@"\G(?<!\.)(\d+_)*\d+((\.(\d+_)*\d+)?[eE][+\-]?(\d+_)*\d+|\.(\d+_)*\d+)");
        private static readonly Regex IntegerLiteral = new Regex(@"\G(\d+_)*\d+");
        private static readonly Regex Name = new Regex(@"\G[\p{L}\p{Nl}_][\p{L}\p{Nl}\p{Mn}\p{Mc}\p{Nd}\p{Pc}]*");
        private static readonly Regex StringLiteral = new Regex(@"\G(?:'([^'\\]*(?:\\.[^'\\]*)*)'|""([^""\\]*(?:\\.[^""\\]*)*)"")", RegexOptions.Singleline);
        private static readonly Regex RawBegin = new Regex(@"\G\s*raw\s*(-%}\s*|%})");
        private static readonly Regex RawEnd = new Regex(@"{%([-+]?)\s*endraw\s*(\+%}|-%}\s*|%}\n?)");
        private static readonly Regex Newline = new Regex(@"\r\n|\r|\n");

        private static readonly string[] Operators = {
            "//", "**", "==", "!=", ">=", "<=",
            "+", "-", "/", "*", "%", "~", "[", "]", "(", ")", "{", "}", ">", "<", "=", ".", ":", "|", ",", ";",
        };

        public static List<Token> Tokenize(string source, bool trimBlocks, bool lstripBlocks, bool keepTrailingNewline = false) {
            // As Jinja: all line breaks become "\n", and one line break at the end is dropped.
            string src = Newline.Replace(source, "\n");
            if (!keepTrailingNewline && src.EndsWith("\n")) {
                src = src.Substring(0, src.Length - 1);
            }
            var tokens = new List<Token>();
            int pos = 0;
            int n = src.Length;

            while (pos < n) {
                int tag = FindTag(src, pos);
                string text = src.Substring(pos, (tag < 0 ? n : tag) - pos);
                if (tag < 0) {
                    AddData(tokens, text, pos);
                    break;
                }
                char kind = src[tag + 1];
                int p = tag + 2;
                char sign = p < n && (src[p] == '-' || src[p] == '+') ? src[p] : '\0';
                text = StripBeforeTag(src, pos, text, sign, kind != '{' && lstripBlocks);
                AddData(tokens, text, pos);
                if (sign != '\0') {
                    p++;
                }
                pos = p;

                if (kind == '#') {
                    pos = SkipComment(src, pos, trimBlocks);
                    continue;
                }
                if (kind == '%') {
                    Match raw = RawBegin.Match(src, pos);
                    if (raw.Success) {
                        pos = LexRaw(src, raw, tokens, trimBlocks, lstripBlocks);
                        continue;
                    }
                }
                bool block = kind == '%';
                tokens.Add(new Token(block ? TokenType.BlockBegin : TokenType.VariableBegin, block ? "{%" : "{{", tag));
                pos = LexTag(src, pos, block, trimBlocks, tokens);
            }
            tokens.Add(new Token(TokenType.Eof, "", n));
            return tokens;
        }

        /// <summary>The index of the next <c>{{</c>, <c>{%</c> or <c>{#</c>, or -1.</summary>
        private static int FindTag(string src, int start) {
            int i = start;
            while (true) {
                i = src.IndexOf('{', i);
                if (i < 0 || i + 1 >= src.Length) {
                    return -1;
                }
                char next = src[i + 1];
                if (next == '{' || next == '%' || next == '#') {
                    return i;
                }
                i++;
            }
        }

        private static void AddData(List<Token> tokens, string text, int position) {
            if (text.Length > 0) {
                tokens.Add(new Token(TokenType.Data, text, position));
            }
        }

        /// <summary>The whitespace control at the start of a tag: <c>-</c> strips all whitespace before it, and
        /// <c>lstrip_blocks</c> strips the spaces and tabs between the start of the line and a block or comment.</summary>
        private static string StripBeforeTag(string src, int textStart, string text, char sign, bool lstrip) {
            if (sign == '-') {
                return RStrip(text);
            }
            if (sign != '+' && lstrip) {
                int lineStart = text.LastIndexOf('\n') + 1;
                bool lineStarting = textStart == 0 || src[textStart - 1] == '\n';
                if ((lineStart > 0 || lineStarting) && lineStart < text.Length && IsAllWhitespace(text, lineStart)) {
                    return text.Substring(0, lineStart);
                }
            }
            return text;
        }

        private static int SkipComment(string src, int pos, bool trimBlocks) {
            int end = src.IndexOf("#}", pos, System.StringComparison.Ordinal);
            if (end < 0) {
                throw Error(src, pos, "Missing end of comment tag");
            }
            char sign = end - 1 >= pos ? src[end - 1] : '\0';
            pos = end + 2;
            if (sign == '-') {
                return SkipWhitespace(src, pos);
            }
            if (sign != '+' && trimBlocks && pos < src.Length && src[pos] == '\n') {
                pos++;
            }
            return pos;
        }

        private static int LexRaw(string src, Match begin, List<Token> tokens, bool trimBlocks, bool lstripBlocks) {
            int pos = begin.Index + begin.Length;
            if (begin.Groups[1].Value.StartsWith("-")) {
                pos = SkipWhitespace(src, pos);
            }
            Match end = RawEnd.Match(src, pos);
            if (!end.Success) {
                throw Error(src, pos, "Missing end of raw directive");
            }
            string text = src.Substring(pos, end.Index - pos);
            char sign = end.Groups[1].Value.Length > 0 ? end.Groups[1].Value[0] : '\0';
            AddData(tokens, StripBeforeTag(src, pos, text, sign, lstripBlocks), pos);
            string close = end.Groups[2].Value;
            int next = end.Index + end.Length;
            if (close.StartsWith("%}") && close.EndsWith("\n") && !trimBlocks) {
                next--; // "%}\n?" took the line break, which only trim_blocks drops
            }
            return next;
        }

        private static int LexTag(string src, int pos, bool block, bool trimBlocks, List<Token> tokens) {
            int n = src.Length;
            int depth = 0;
            while (true) {
                pos = SkipWhitespace(src, pos);
                if (pos >= n) {
                    throw Error(src, pos, $"Unexpected end of template. Jinja was looking for the end of the {(block ? "block" : "print")} statement.");
                }
                if (depth == 0) {
                    if (block) {
                        if (At(src, pos, "-%}")) {
                            tokens.Add(new Token(TokenType.BlockEnd, "%}", pos));
                            return SkipWhitespace(src, pos + 3);
                        }
                        if (At(src, pos, "+%}")) {
                            tokens.Add(new Token(TokenType.BlockEnd, "%}", pos));
                            return pos + 3;
                        }
                        if (At(src, pos, "%}")) {
                            tokens.Add(new Token(TokenType.BlockEnd, "%}", pos));
                            pos += 2;
                            return trimBlocks && pos < n && src[pos] == '\n' ? pos + 1 : pos;
                        }
                    } else {
                        if (At(src, pos, "-}}")) {
                            tokens.Add(new Token(TokenType.VariableEnd, "}}", pos));
                            return SkipWhitespace(src, pos + 3);
                        }
                        if (At(src, pos, "}}")) {
                            tokens.Add(new Token(TokenType.VariableEnd, "}}", pos));
                            return pos + 2;
                        }
                    }
                }

                Match m;
                if ((m = FloatLiteral.Match(src, pos)).Success) {
                    tokens.Add(new Token(TokenType.Float, m.Value.Replace("_", ""), pos));
                } else if ((m = IntegerLiteral.Match(src, pos)).Success) {
                    tokens.Add(new Token(TokenType.Integer, m.Value.Replace("_", ""), pos));
                } else if ((m = Name.Match(src, pos)).Success) {
                    tokens.Add(new Token(TokenType.Name, m.Value, pos));
                } else if ((m = StringLiteral.Match(src, pos)).Success) {
                    string body = m.Groups[1].Success ? m.Groups[1].Value : m.Groups[2].Value;
                    tokens.Add(new Token(TokenType.String, Unescape(body), pos));
                } else {
                    string op = null;
                    foreach (string o in Operators) {
                        if (At(src, pos, o)) {
                            op = o;
                            break;
                        }
                    }
                    if (op == null) {
                        throw Error(src, pos, $"unexpected char '{src[pos]}'");
                    }
                    if (op == "(" || op == "[" || op == "{") {
                        depth++;
                    } else if (op == ")" || op == "]" || op == "}") {
                        if (depth == 0) {
                            throw Error(src, pos, $"unexpected '{op}'");
                        }
                        depth--;
                    }
                    tokens.Add(new Token(TokenType.Operator, op, pos));
                    pos += op.Length;
                    continue;
                }
                pos += m.Length;
            }
        }

        /// <summary>The escapes of a Python string literal, as Jinja decodes them ("unicode-escape").</summary>
        private static string Unescape(string s) {
            if (s.IndexOf('\\') < 0) {
                return s;
            }
            var sb = new StringBuilder(s.Length);
            for (int i = 0; i < s.Length; i++) {
                char c = s[i];
                if (c != '\\' || i + 1 >= s.Length) {
                    sb.Append(c);
                    continue;
                }
                char e = s[++i];
                switch (e) {
                    case '\n': break;
                    case '\\': sb.Append('\\'); break;
                    case '\'': sb.Append('\''); break;
                    case '"': sb.Append('"'); break;
                    case 'a': sb.Append('\a'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'v': sb.Append('\v'); break;
                    case 'x': i = AppendHex(sb, s, i, 2); break;
                    case 'u': i = AppendHex(sb, s, i, 4); break;
                    case 'U': i = AppendHex(sb, s, i, 8); break;
                    default:
                        if (e >= '0' && e <= '7') {
                            int value = 0, digits = 0;
                            while (digits < 3 && i < s.Length && s[i] >= '0' && s[i] <= '7') {
                                value = value * 8 + (s[i++] - '0');
                                digits++;
                            }
                            i--;
                            sb.Append((char)value);
                        } else {
                            sb.Append('\\').Append(e);
                        }
                        break;
                }
            }
            return sb.ToString();
        }

        private static int AppendHex(StringBuilder sb, string s, int i, int length) {
            if (i + length >= s.Length) {
                throw new TemplateSyntaxError($"truncated \\{s[i]} escape");
            }
            string hex = s.Substring(i + 1, length);
            if (!int.TryParse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int code)) {
                throw new TemplateSyntaxError($"truncated \\{s[i]} escape");
            }
            sb.Append(char.ConvertFromUtf32(code));
            return i + length;
        }

        private static bool At(string src, int pos, string value) => string.CompareOrdinal(src, pos, value, 0, value.Length) == 0;

        private static int SkipWhitespace(string src, int pos) {
            Match m = Whitespace.Match(src, pos);
            return m.Success ? pos + m.Length : pos;
        }

        private static bool IsAllWhitespace(string s, int start) {
            for (int i = start; i < s.Length; i++) {
                if (!char.IsWhiteSpace(s[i])) {
                    return false;
                }
            }
            return true;
        }

        internal static string RStrip(string s) {
            int end = s.Length;
            while (end > 0 && char.IsWhiteSpace(s[end - 1])) {
                end--;
            }
            return s.Substring(0, end);
        }

        internal static TemplateSyntaxError Error(string src, int pos, string message) {
            int line = 1;
            for (int i = 0; i < pos && i < src.Length; i++) {
                if (src[i] == '\n') {
                    line++;
                }
            }
            return new TemplateSyntaxError($"{message} (line {line})");
        }
    }
}
