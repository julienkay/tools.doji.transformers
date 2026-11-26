using System.Collections.Generic;
using System.Globalization;

namespace Doji.AI.Transformers.Jinja {

    /// <summary>
    /// Builds the nodes of a template from its tokens, with the grammar and the operator precedence of the parser of
    /// Jinja (jinja2/parser.py).
    /// </summary>
    internal sealed class JinjaParser {

        private static readonly HashSet<string> CompareOperators = new HashSet<string> { "==", "!=", "<", "<=", ">", ">=" };

        private readonly string _source;
        private readonly List<Token> _tokens;
        private int _pos;

        private JinjaParser(string source, List<Token> tokens) {
            _source = source;
            _tokens = tokens;
        }

        public static List<Stmt> Parse(string source, List<Token> tokens) {
            var parser = new JinjaParser(source, tokens);
            List<Stmt> body = parser.Subparse(null);
            if (parser.Current.Type != TokenType.Eof) {
                throw parser.Fail($"Unexpected {parser.Current}");
            }
            return body;
        }

        private Token Current => _tokens[_pos];
        private Token Look => _tokens[_pos + 1 < _tokens.Count ? _pos + 1 : _pos];

        private Token Next() {
            Token token = _tokens[_pos];
            if (_pos < _tokens.Count - 1) {
                _pos++;
            }
            return token;
        }

        private TemplateSyntaxError Fail(string message) => JinjaLexer.Error(_source, Current.Position, message);

        private Token Expect(TokenType type, string value = null) {
            Token token = Current;
            if (token.Type != type || (value != null && token.Value != value)) {
                string expected = value != null ? $"'{value}'" : type.ToString().ToLowerInvariant();
                throw Fail($"expected token {expected}, got {token}");
            }
            return Next();
        }

        private bool SkipName(string name) {
            if (Current.IsName(name)) {
                Next();
                return true;
            }
            return false;
        }

        private bool SkipOperator(string op) {
            if (Current.IsOperator(op)) {
                Next();
                return true;
            }
            return false;
        }

        // Statements

        private List<Stmt> Subparse(HashSet<string> endTokens) {
            var body = new List<Stmt>();
            while (Current.Type != TokenType.Eof) {
                Token token = Current;
                if (token.Type == TokenType.Data) {
                    Next();
                    body.Add(new TextStmt(token.Value));
                } else if (token.Type == TokenType.VariableBegin) {
                    Next();
                    body.Add(new OutputStmt(ParseTuple(withCondExpr: true)));
                    Expect(TokenType.VariableEnd);
                } else if (token.Type == TokenType.BlockBegin) {
                    Next();
                    if (endTokens != null && Current.Type == TokenType.Name && endTokens.Contains(Current.Value)) {
                        return body;
                    }
                    Stmt statement = ParseStatement();
                    if (statement != null) {
                        body.Add(statement);
                    }
                    Expect(TokenType.BlockEnd);
                } else {
                    throw Fail($"Unexpected {token}");
                }
            }
            if (endTokens != null) {
                throw Fail($"Unexpected end of template. Jinja was looking for one of the tags: {string.Join(", ", endTokens)}.");
            }
            return body;
        }

        /// <summary>The body of a block statement, after its <c>%}</c>, up to one of the end tags.</summary>
        private List<Stmt> ParseStatements(HashSet<string> endTokens, bool dropNeedle = false) {
            SkipOperator(":");
            Expect(TokenType.BlockEnd);
            List<Stmt> body = Subparse(endTokens);
            if (dropNeedle) {
                Next();
            }
            return body;
        }

        private static HashSet<string> Tags(params string[] names) => new HashSet<string>(names);

        private Stmt ParseStatement() {
            Token token = Current;
            if (token.Type != TokenType.Name) {
                throw Fail("tag name expected");
            }
            switch (token.Value) {
                case "for": return ParseFor();
                case "if": return ParseIf();
                case "set": return ParseSet();
                case "macro": return ParseMacro();
                case "call": return ParseCallBlock();
                case "filter": return ParseFilterBlock();
                case "with": return ParseWith();
                case "break":
                    Next();
                    return new BreakStmt();
                case "continue":
                    Next();
                    return new ContinueStmt();
                case "generation":
                    // The generation tag of transformers' AssistantTracker extension renders its body as it is.
                    Next();
                    return new BlockStmt(ParseStatements(Tags("endgeneration"), dropNeedle: true));
                default:
                    throw Fail($"Encountered unknown tag '{token.Value}'.");
            }
        }

        private Stmt ParseFor() {
            Expect(TokenType.Name, "for");
            var node = new ForStmt {
                Target = ParseAssignTarget(extraEndName: "in"),
            };
            Expect(TokenType.Name, "in");
            node.Iter = ParseTuple(withCondExpr: false, extraEndName: "recursive");
            if (SkipName("if")) {
                node.Filter = ParseExpression();
            }
            node.Recursive = SkipName("recursive");
            node.Body = ParseStatements(Tags("endfor", "else"));
            node.Else = Next().Value == "endfor" ? new List<Stmt>() : ParseStatements(Tags("endfor"), dropNeedle: true);
            return node;
        }

        private Stmt ParseIf() {
            Expect(TokenType.Name, "if");
            var result = new IfStmt(ParseTuple(withCondExpr: false), new List<Stmt>());
            IfStmt node = result;
            while (true) {
                List<Stmt> body = ParseStatements(Tags("elif", "else", "endif"));
                node.Body.AddRange(body);
                Token token = Next();
                if (token.Value == "elif") {
                    var elif = new IfStmt(ParseTuple(withCondExpr: false), new List<Stmt>());
                    node.Else.Add(elif);
                    node = elif;
                    continue;
                }
                if (token.Value == "else") {
                    node.Else.AddRange(ParseStatements(Tags("endif"), dropNeedle: true));
                }
                break;
            }
            return result;
        }

        private Stmt ParseSet() {
            Expect(TokenType.Name, "set");
            Expr target = ParseAssignTarget(withNamespace: true);
            if (SkipOperator("=")) {
                return new SetStmt(target, ParseTuple());
            }
            FilterExpr filter = ParseFilter(null) as FilterExpr;
            List<Stmt> body = ParseStatements(Tags("endset"), dropNeedle: true);
            return new SetBlockStmt(target, filter, body);
        }

        private Stmt ParseMacro() {
            Expect(TokenType.Name, "macro");
            var node = new MacroStmt { Name = Expect(TokenType.Name).Value };
            ParseSignature(node.Args, node.Defaults);
            node.Body = ParseStatements(Tags("endmacro"), dropNeedle: true);
            return node;
        }

        private void ParseSignature(List<string> args, List<Expr> defaults) {
            Expect(TokenType.Operator, "(");
            while (!Current.IsOperator(")")) {
                if (args.Count > 0) {
                    Expect(TokenType.Operator, ",");
                }
                string name = Expect(TokenType.Name).Value;
                args.Add(name);
                if (SkipOperator("=")) {
                    defaults.Add(ParseExpression());
                } else if (defaults.Count > 0) {
                    throw Fail("non-default argument follows default argument");
                }
            }
            Expect(TokenType.Operator, ")");
        }

        private Stmt ParseCallBlock() {
            Expect(TokenType.Name, "call");
            var node = new CallBlockStmt();
            if (Current.IsOperator("(")) {
                ParseSignature(node.Args, node.Defaults);
            }
            node.Call = ParseExpression() as CallExpr;
            if (node.Call == null) {
                throw Fail("expected call");
            }
            node.Body = ParseStatements(Tags("endcall"), dropNeedle: true);
            return node;
        }

        private Stmt ParseFilterBlock() {
            Expect(TokenType.Name, "filter");
            var filter = (FilterExpr)ParseFilter(null, startInline: true);
            return new FilterBlockStmt(filter, ParseStatements(Tags("endfilter"), dropNeedle: true));
        }

        private Stmt ParseWith() {
            Expect(TokenType.Name, "with");
            var node = new WithStmt();
            while (Current.Type != TokenType.BlockEnd) {
                if (node.Targets.Count > 0) {
                    Expect(TokenType.Operator, ",");
                }
                node.Targets.Add(ParseAssignTarget());
                Expect(TokenType.Operator, "=");
                node.Values.Add(ParseExpression());
            }
            node.Body = ParseStatements(Tags("endwith"), dropNeedle: true);
            return node;
        }

        private Expr ParseAssignTarget(bool withTuple = true, bool nameOnly = false, string extraEndName = null, bool withNamespace = false) {
            Expr target;
            if (withNamespace && Look.IsOperator(".")) {
                string name = Expect(TokenType.Name).Value;
                Next();
                target = new NamespaceRefExpr(name, Expect(TokenType.Name).Value);
            } else if (nameOnly) {
                target = new NameExpr(Expect(TokenType.Name).Value);
            } else {
                target = withTuple ? ParseTuple(simplified: true, extraEndName: extraEndName) : ParsePrimary();
            }
            if (!IsAssignable(target)) {
                throw Fail($"can't assign to {target.GetType().Name}");
            }
            return target;
        }

        private static bool IsAssignable(Expr e) {
            if (e is NameExpr name) {
                return name.Name != "true" && name.Name != "false" && name.Name != "none" && name.Name != "True" && name.Name != "False" && name.Name != "None";
            }
            if (e is TupleExpr tuple) {
                return tuple.Items.TrueForAll(IsAssignable);
            }
            return e is NamespaceRefExpr;
        }

        // Expressions

        private Expr ParseExpression(bool withCondExpr = true) => withCondExpr ? ParseCondExpr() : ParseOr();

        private Expr ParseCondExpr() {
            Expr expr1 = ParseOr();
            while (SkipName("if")) {
                Expr expr2 = ParseOr();
                Expr expr3 = SkipName("else") ? ParseCondExpr() : null;
                expr1 = new CondExpr(expr2, expr1, expr3);
            }
            return expr1;
        }

        private Expr ParseOr() {
            Expr left = ParseAnd();
            while (SkipName("or")) {
                left = new BinaryExpr("or", left, ParseAnd());
            }
            return left;
        }

        private Expr ParseAnd() {
            Expr left = ParseNot();
            while (SkipName("and")) {
                left = new BinaryExpr("and", left, ParseNot());
            }
            return left;
        }

        private Expr ParseNot() {
            if (SkipName("not")) {
                return new UnaryExpr("not", ParseNot());
            }
            return ParseCompare();
        }

        private Expr ParseCompare() {
            Expr expr = ParseMath1();
            CompareExpr compare = null;
            while (true) {
                string op;
                if (Current.Type == TokenType.Operator && CompareOperators.Contains(Current.Value)) {
                    op = Next().Value;
                } else if (SkipName("in")) {
                    op = "in";
                } else if (Current.IsName("not") && Look.IsName("in")) {
                    Next();
                    Next();
                    op = "notin";
                } else {
                    break;
                }
                compare ??= new CompareExpr(expr);
                compare.Ops.Add(op);
                compare.Operands.Add(ParseMath1());
            }
            return compare ?? expr;
        }

        private Expr ParseMath1() {
            Expr left = ParseConcat();
            while (Current.IsOperator("+") || Current.IsOperator("-")) {
                string op = Next().Value;
                left = new BinaryExpr(op, left, ParseConcat());
            }
            return left;
        }

        private Expr ParseConcat() {
            Expr left = ParseMath2();
            while (SkipOperator("~")) {
                left = new BinaryExpr("~", left, ParseMath2());
            }
            return left;
        }

        private Expr ParseMath2() {
            Expr left = ParsePow();
            while (Current.IsOperator("*") || Current.IsOperator("/") || Current.IsOperator("//") || Current.IsOperator("%")) {
                string op = Next().Value;
                left = new BinaryExpr(op, left, ParsePow());
            }
            return left;
        }

        private Expr ParsePow() {
            Expr left = ParseUnary();
            while (SkipOperator("**")) {
                left = new BinaryExpr("**", left, ParseUnary());
            }
            return left;
        }

        private Expr ParseUnary(bool withFilter = true) {
            Expr node;
            if (SkipOperator("-")) {
                node = new UnaryExpr("-", ParseUnary(false));
            } else if (SkipOperator("+")) {
                node = new UnaryExpr("+", ParseUnary(false));
            } else {
                node = ParsePrimary();
            }
            node = ParsePostfix(node);
            if (withFilter) {
                node = ParseFilterExpr(node);
            }
            return node;
        }

        private Expr ParsePrimary() {
            Token token = Current;
            switch (token.Type) {
                case TokenType.Name:
                    Next();
                    switch (token.Value) {
                        case "true": case "True": return new ConstExpr(true);
                        case "false": case "False": return new ConstExpr(false);
                        case "none": case "None": return new ConstExpr(null);
                        default: return new NameExpr(token.Value);
                    }
                case TokenType.String: {
                    Next();
                    string value = token.Value;
                    while (Current.Type == TokenType.String) {
                        value += Next().Value;
                    }
                    return new ConstExpr(value);
                }
                case TokenType.Integer:
                    Next();
                    return new ConstExpr(long.TryParse(token.Value, NumberStyles.None, CultureInfo.InvariantCulture, out long l)
                        ? l : (object)double.Parse(token.Value, CultureInfo.InvariantCulture));
                case TokenType.Float:
                    Next();
                    return new ConstExpr(double.Parse(token.Value, NumberStyles.Float, CultureInfo.InvariantCulture));
                case TokenType.Operator:
                    if (token.Value == "(") {
                        Next();
                        Expr node = ParseTuple(explicitParentheses: true);
                        Expect(TokenType.Operator, ")");
                        return node;
                    }
                    if (token.Value == "[") {
                        return ParseList();
                    }
                    if (token.Value == "{") {
                        return ParseDict();
                    }
                    break;
            }
            throw Fail($"unexpected {token}");
        }

        private Expr ParseTuple(bool simplified = false, bool withCondExpr = true, string extraEndName = null, bool explicitParentheses = false) {
            var items = new List<Expr>();
            bool isTuple = false;
            while (true) {
                if (items.Count > 0) {
                    Expect(TokenType.Operator, ",");
                }
                if (IsTupleEnd(extraEndName)) {
                    break;
                }
                items.Add(simplified ? ParsePrimary() : ParseExpression(withCondExpr));
                if (Current.IsOperator(",")) {
                    isTuple = true;
                } else {
                    break;
                }
            }
            if (!isTuple) {
                if (items.Count > 0) {
                    return items[0];
                }
                if (!explicitParentheses) {
                    throw Fail($"Expected an expression, got {Current}");
                }
            }
            return new TupleExpr(items);
        }

        private bool IsTupleEnd(string extraEndName) {
            Token token = Current;
            if (token.Type == TokenType.VariableEnd || token.Type == TokenType.BlockEnd || token.IsOperator(")")) {
                return true;
            }
            return extraEndName != null && token.IsName(extraEndName);
        }

        private Expr ParseList() {
            Expect(TokenType.Operator, "[");
            var items = new List<Expr>();
            while (!Current.IsOperator("]")) {
                if (items.Count > 0) {
                    Expect(TokenType.Operator, ",");
                }
                if (Current.IsOperator("]")) {
                    break;
                }
                items.Add(ParseExpression());
            }
            Expect(TokenType.Operator, "]");
            return new ListExpr(items);
        }

        private Expr ParseDict() {
            Expect(TokenType.Operator, "{");
            var keys = new List<Expr>();
            var values = new List<Expr>();
            while (!Current.IsOperator("}")) {
                if (keys.Count > 0) {
                    Expect(TokenType.Operator, ",");
                }
                if (Current.IsOperator("}")) {
                    break;
                }
                keys.Add(ParseExpression());
                Expect(TokenType.Operator, ":");
                values.Add(ParseExpression());
            }
            Expect(TokenType.Operator, "}");
            return new DictExpr(keys, values);
        }

        private Expr ParsePostfix(Expr node) {
            while (true) {
                if (Current.IsOperator(".") || Current.IsOperator("[")) {
                    node = ParseSubscript(node);
                } else if (Current.IsOperator("(")) {
                    node = new CallExpr(node, ParseCallArgs());
                } else {
                    return node;
                }
            }
        }

        private Expr ParseFilterExpr(Expr node) {
            while (true) {
                if (Current.IsOperator("|")) {
                    node = ParseFilter(node);
                } else if (Current.IsName("is")) {
                    node = ParseTest(node);
                } else if (Current.IsOperator("(")) {
                    node = new CallExpr(node, ParseCallArgs());
                } else {
                    return node;
                }
            }
        }

        private Expr ParseSubscript(Expr node) {
            Token token = Next();
            if (token.IsOperator(".")) {
                Token attr = Next();
                if (attr.Type == TokenType.Name) {
                    return new GetAttrExpr(node, attr.Value);
                }
                if (attr.Type != TokenType.Integer) {
                    throw Fail("expected name or number");
                }
                return new GetItemExpr(node, new ConstExpr(long.Parse(attr.Value, CultureInfo.InvariantCulture)));
            }
            var args = new List<Expr>();
            while (!Current.IsOperator("]")) {
                if (args.Count > 0) {
                    Expect(TokenType.Operator, ",");
                }
                args.Add(ParseSubscribed());
            }
            Expect(TokenType.Operator, "]");
            return new GetItemExpr(node, args.Count == 1 ? args[0] : new TupleExpr(args));
        }

        private Expr ParseSubscribed() {
            Expr start;
            if (Current.IsOperator(":")) {
                Next();
                start = null;
            } else {
                Expr node = ParseExpression();
                if (!Current.IsOperator(":")) {
                    return node;
                }
                Next();
                start = node;
            }
            Expr stop = null, step = null;
            if (!Current.IsOperator(":") && !Current.IsOperator("]") && !Current.IsOperator(",")) {
                stop = ParseExpression();
            }
            if (SkipOperator(":")) {
                if (!Current.IsOperator("]") && !Current.IsOperator(",")) {
                    step = ParseExpression();
                }
            }
            return new SliceExpr(start, stop, step);
        }

        private Arguments ParseCallArgs() {
            Expect(TokenType.Operator, "(");
            var a = new Arguments();
            bool requireComma = false;
            while (!Current.IsOperator(")")) {
                if (requireComma) {
                    Expect(TokenType.Operator, ",");
                    if (Current.IsOperator(")")) {
                        break;
                    }
                }
                if (Current.IsOperator("*")) {
                    if (a.DynArgs != null || a.DynKwargs != null) {
                        throw Fail("invalid syntax for function call expression");
                    }
                    Next();
                    a.DynArgs = ParseExpression();
                } else if (Current.IsOperator("**")) {
                    if (a.DynKwargs != null) {
                        throw Fail("invalid syntax for function call expression");
                    }
                    Next();
                    a.DynKwargs = ParseExpression();
                } else if (Current.Type == TokenType.Name && Look.IsOperator("=")) {
                    if (a.DynKwargs != null) {
                        throw Fail("invalid syntax for function call expression");
                    }
                    a.KwargNames.Add(Next().Value);
                    Next();
                    a.KwargValues.Add(ParseExpression());
                } else {
                    if (a.DynArgs != null || a.DynKwargs != null || a.KwargNames.Count > 0) {
                        throw Fail("invalid syntax for function call expression");
                    }
                    a.Args.Add(ParseExpression());
                }
                requireComma = true;
            }
            Expect(TokenType.Operator, ")");
            return a;
        }

        private Expr ParseFilter(Expr node, bool startInline = false) {
            while (Current.IsOperator("|") || startInline) {
                if (!startInline) {
                    Next();
                }
                string name = Expect(TokenType.Name).Value;
                while (SkipOperator(".")) {
                    name += "." + Expect(TokenType.Name).Value;
                }
                Arguments args = Current.IsOperator("(") ? ParseCallArgs() : new Arguments();
                node = new FilterExpr(node, name, args);
                startInline = false;
            }
            return node;
        }

        private Expr ParseTest(Expr node) {
            Expect(TokenType.Name, "is");
            bool negated = SkipName("not");
            string name = Expect(TokenType.Name).Value;
            while (SkipOperator(".")) {
                name += "." + Expect(TokenType.Name).Value;
            }
            var args = new Arguments();
            Token token = Current;
            if (token.IsOperator("(")) {
                args = ParseCallArgs();
            } else if ((token.Type == TokenType.Name || token.Type == TokenType.String || token.Type == TokenType.Integer
                    || token.Type == TokenType.Float || token.IsOperator("(") || token.IsOperator("[") || token.IsOperator("{"))
                    && !token.IsName("else") && !token.IsName("or") && !token.IsName("and")) {
                if (token.IsName("is")) {
                    throw Fail("You cannot chain multiple tests with is");
                }
                args.Args.Add(ParsePostfix(ParsePrimary()));
            }
            Expr test = new TestExpr(node, name, args);
            return negated ? new UnaryExpr("not", test) : test;
        }
    }
}
