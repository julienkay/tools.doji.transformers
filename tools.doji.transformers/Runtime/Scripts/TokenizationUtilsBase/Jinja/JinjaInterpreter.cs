using System;
using System.Collections;
using System.Collections.Generic;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;

namespace Doji.AI.Transformers.Jinja {

    /// <summary>A scope of variables. A for loop, a macro call and a with block each have their own, so a set
    /// statement in them does not change the variables outside, as in Jinja.</summary>
    internal sealed class Frame {

        public readonly Frame Parent;
        private readonly Dictionary<string, object> _vars = new Dictionary<string, object>();

        public Frame(Frame parent) { Parent = parent; }

        public bool TryGet(string name, out object value) {
            for (Frame f = this; f != null; f = f.Parent) {
                if (f._vars.TryGetValue(name, out value)) {
                    return true;
                }
            }
            value = null;
            return false;
        }

        public void Set(string name, object value) => _vars[name] = value;
    }

    internal enum Flow { Normal, Break, Continue }

    /// <summary>The <c>loop</c> variable of a for loop.</summary>
    internal sealed class LoopContext : ICallableValue {

        private static readonly object NoValue = new object();

        public readonly List<object> Items;
        public readonly int Depth0;
        public int Index0;
        private readonly Func<object, int, string> _recurse;
        private object _lastChanged = NoValue;

        public LoopContext(List<object> items, int depth0, Func<object, int, string> recurse) {
            Items = items;
            Depth0 = depth0;
            _recurse = recurse;
        }

        public string Name => "loop";
        public int Index => Index0 + 1;
        public int Length => Items.Count;

        public bool TryGetAttribute(string name, out object value) {
            switch (name) {
                case "index": value = (long)(Index0 + 1); return true;
                case "index0": value = (long)Index0; return true;
                case "revindex": value = (long)(Length - Index0); return true;
                case "revindex0": value = (long)(Length - Index0 - 1); return true;
                case "first": value = Index0 == 0; return true;
                case "last": value = Index0 == Length - 1; return true;
                case "length": value = (long)Length; return true;
                case "depth": value = (long)(Depth0 + 1); return true;
                case "depth0": value = (long)Depth0; return true;
                case "previtem":
                    value = Index0 > 0 ? Items[Index0 - 1] : Undefined.WithHint("there is no previous item");
                    return true;
                case "nextitem":
                    value = Index0 + 1 < Length ? Items[Index0 + 1] : Undefined.WithHint("there is no next item");
                    return true;
                case "cycle":
                    value = new PyFunction(name, (args, kwargs) => {
                        if (args.Count == 0) {
                            throw Py.TypeError("no items for cycling given");
                        }
                        return args[Index0 % args.Count];
                    });
                    return true;
                case "changed":
                    value = new PyFunction(name, (args, kwargs) => {
                        var current = new List<object>(args);
                        if (_lastChanged != NoValue && Py.Eq(_lastChanged, current)) {
                            return false;
                        }
                        _lastChanged = current;
                        return true;
                    });
                    return true;
                default:
                    value = null;
                    return false;
            }
        }

        public object Call(List<object> args, Dictionary<string, object> kwargs) {
            if (_recurse == null) {
                throw Py.TypeError("Tried to call non recursive loop. Maybe you forgot the 'recursive' modifier.");
            }
            if (args.Count != 1) {
                throw Py.TypeError("loop() takes exactly one argument");
            }
            return _recurse(args[0], Depth0 + 1);
        }
    }

    /// <summary>A macro, or the <c>caller</c> of a call block.</summary>
    internal sealed class Macro : ICallableValue {

        private static readonly ConditionalWeakTable<List<Stmt>, HashSet<string>> NamesOfBody = new ConditionalWeakTable<List<Stmt>, HashSet<string>>();

        private readonly Interpreter _interpreter;
        private readonly List<string> _args;
        private readonly List<Expr> _defaults;
        private readonly List<Stmt> _body;
        private readonly Frame _closure;
        private readonly bool _catchVarargs, _catchKwargs, _caller;

        public Macro(Interpreter interpreter, string name, List<string> args, List<Expr> defaults, List<Stmt> body, Frame closure) {
            _interpreter = interpreter;
            Name = name;
            _args = args;
            _defaults = defaults;
            _body = body;
            _closure = closure;
            // As Jinja, a macro takes extra positional arguments, extra keyword arguments and a caller only when its
            // body reads varargs, kwargs or caller.
            HashSet<string> names = NamesOfBody.GetValue(body, b => {
                var found = new HashSet<string>();
                CollectNames(b, found);
                return found;
            });
            _catchVarargs = names.Contains("varargs");
            _catchKwargs = names.Contains("kwargs");
            _caller = names.Contains("caller");
        }

        /// <summary>The names that the nodes read.</summary>
        private static void CollectNames(object node, HashSet<string> names) {
            switch (node) {
                case null:
                case string _:
                    return;
                case NameExpr name:
                    names.Add(name.Name);
                    return;
                case IEnumerable items:
                    foreach (object item in items) {
                        CollectNames(item, names);
                    }
                    return;
                case Node _:
                case Arguments _:
                    foreach (FieldInfo field in node.GetType().GetFields(BindingFlags.Public | BindingFlags.Instance)) {
                        if (typeof(Node).IsAssignableFrom(field.FieldType) || typeof(IEnumerable).IsAssignableFrom(field.FieldType) || field.FieldType == typeof(Arguments)) {
                            CollectNames(field.GetValue(node), names);
                        }
                    }
                    return;
            }
        }

        public string Name { get; }

        public bool TryGetAttribute(string name, out object value) {
            switch (name) {
                case "name": value = Name; return true;
                case "arguments": value = new PyTuple(_args.ConvertAll(a => (object)a).ToArray()); return true;
                default: value = null; return false;
            }
        }

        public object Call(List<object> args, Dictionary<string, object> kwargs) {
            var frame = new Frame(_closure);
            var remaining = kwargs != null ? new Dictionary<string, object>(kwargs) : new Dictionary<string, object>();
            if (!_catchVarargs && args.Count > _args.Count) {
                throw Py.TypeError($"macro '{Name}' takes not more than {_args.Count} argument(s)");
            }
            int firstDefault = _args.Count - _defaults.Count;
            for (int i = 0; i < _args.Count; i++) {
                string name = _args[i];
                object value;
                if (i < args.Count) {
                    // As Jinja: a keyword argument for a parameter given by position goes to kwargs.
                    value = args[i];
                } else if (remaining.TryGetValue(name, out value)) {
                    remaining.Remove(name);
                } else if (i >= firstDefault) {
                    value = _interpreter.Eval(_defaults[i - firstDefault], frame);
                } else {
                    value = Undefined.WithHint($"parameter '{name}' was not provided");
                }
                frame.Set(name, value);
            }
            if (_caller) {
                if (remaining.TryGetValue("caller", out object caller)) {
                    remaining.Remove("caller");
                } else {
                    caller = Undefined.WithHint("No caller defined");
                }
                frame.Set("caller", caller);
            }
            if (_catchKwargs) {
                var extra = new PyDict();
                foreach (var pair in remaining) {
                    extra.Set(pair.Key, pair.Value);
                }
                frame.Set("kwargs", extra);
            } else if (remaining.Count > 0) {
                if (remaining.ContainsKey("caller")) {
                    throw Py.TypeError($"macro '{Name}' was invoked with two values for the special caller argument. This is most likely a bug.");
                }
                foreach (string key in remaining.Keys) {
                    throw Py.TypeError($"macro '{Name}' takes no keyword argument '{key}'");
                }
            }
            if (_catchVarargs) {
                var varargs = new List<object>();
                for (int i = _args.Count; i < args.Count; i++) {
                    varargs.Add(args[i]);
                }
                frame.Set("varargs", new PyTuple(varargs.ToArray()));
            }
            var output = new StringBuilder();
            _interpreter.Exec(_body, frame, output);
            return output.ToString();
        }
    }

    /// <summary>
    /// Runs the nodes of a template with the semantics of Python Jinja in the ImmutableSandboxedEnvironment of
    /// transformers. The structure follows the interpreter of huggingface.js (@huggingface/jinja).
    /// </summary>
    internal sealed class Interpreter {

        public Func<DateTime> Now = () => DateTime.Now;

        public string Render(List<Stmt> body, Frame frame) {
            var output = new StringBuilder();
            Exec(body, frame, output);
            return output.ToString();
        }

        // Statements

        public Flow Exec(List<Stmt> body, Frame f, StringBuilder o) {
            foreach (Stmt statement in body) {
                Flow flow = Exec(statement, f, o);
                if (flow != Flow.Normal) {
                    return flow;
                }
            }
            return Flow.Normal;
        }

        private Flow Exec(Stmt statement, Frame f, StringBuilder o) {
            switch (statement) {
                case TextStmt text:
                    o.Append(text.Text);
                    return Flow.Normal;
                case OutputStmt output:
                    o.Append(Py.Str(Eval(output.Value, f)));
                    return Flow.Normal;
                case IfStmt node:
                    return Exec(Py.Truthy(Eval(node.Test, f)) ? node.Body : node.Else, f, o);
                case ForStmt node:
                    RunLoop(node, Py.ToList(Eval(node.Iter, f)), f, o, 0);
                    return Flow.Normal;
                case SetStmt node:
                    Assign(node.Target, Eval(node.Value, f), f);
                    return Flow.Normal;
                case SetBlockStmt node: {
                    var body = new StringBuilder();
                    Exec(node.Body, f, body);
                    object value = body.ToString();
                    if (node.Filter != null) {
                        value = ApplyFilterChain(node.Filter, value, f);
                    }
                    Assign(node.Target, value, f);
                    return Flow.Normal;
                }
                case MacroStmt node:
                    f.Set(node.Name, new Macro(this, node.Name, node.Args, node.Defaults, node.Body, f));
                    return Flow.Normal;
                case CallBlockStmt node: {
                    var caller = new Macro(this, "caller", node.Args, node.Defaults, node.Body, f);
                    object callee = Eval(node.Call.Callee, f);
                    var (args, kwargs) = EvalArguments(node.Call.Arguments, f);
                    kwargs["caller"] = caller;
                    o.Append(Py.Str(Call(callee, args, kwargs)));
                    return Flow.Normal;
                }
                case FilterBlockStmt node: {
                    var body = new StringBuilder();
                    Exec(node.Body, f, body);
                    o.Append(Py.Str(ApplyFilterChain(node.Filter, body.ToString(), f)));
                    return Flow.Normal;
                }
                case WithStmt node: {
                    var values = node.Values.ConvertAll(v => Eval(v, f));
                    var frame = new Frame(f);
                    for (int i = 0; i < values.Count; i++) {
                        Assign(node.Targets[i], values[i], frame);
                    }
                    return Exec(node.Body, frame, o);
                }
                case BlockStmt node:
                    return Exec(node.Body, f, o);
                case BreakStmt _:
                    return Flow.Break;
                case ContinueStmt _:
                    return Flow.Continue;
                default:
                    throw new TemplateRuntimeError($"Unknown statement {statement.GetType().Name}");
            }
        }

        private void RunLoop(ForStmt node, List<object> items, Frame f, StringBuilder o, int depth0) {
            if (node.Filter != null) {
                var filtered = new List<object>();
                foreach (object item in items) {
                    var test = new Frame(f);
                    Assign(node.Target, item, test);
                    if (Py.Truthy(Eval(node.Filter, test))) {
                        filtered.Add(item);
                    }
                }
                items = filtered;
            }
            Func<object, int, string> recurse = null;
            if (node.Recursive) {
                recurse = (children, depth) => {
                    var sb = new StringBuilder();
                    RunLoop(node, Py.ToList(children), f, sb, depth);
                    return sb.ToString();
                };
            }
            var loop = new LoopContext(items, depth0, recurse);
            for (int i = 0; i < items.Count; i++) {
                var frame = new Frame(f);
                Assign(node.Target, items[i], frame);
                loop.Index0 = i;
                frame.Set("loop", loop);
                if (Exec(node.Body, frame, o) == Flow.Break) {
                    break;
                }
            }
            if (items.Count == 0) {
                Exec(node.Else, f, o);
            }
        }

        private void Assign(Expr target, object value, Frame f) {
            switch (target) {
                case NameExpr name:
                    f.Set(name.Name, value);
                    break;
                case TupleExpr tuple: {
                    List<object> items = Py.ToList(value);
                    if (items.Count > tuple.Items.Count) {
                        throw Py.ValueError($"too many values to unpack (expected {tuple.Items.Count})");
                    }
                    if (items.Count < tuple.Items.Count) {
                        throw Py.ValueError($"not enough values to unpack (expected {tuple.Items.Count}, got {items.Count})");
                    }
                    for (int i = 0; i < items.Count; i++) {
                        Assign(tuple.Items[i], items[i], f);
                    }
                    break;
                }
                case NamespaceRefExpr reference:
                    if (!f.TryGet(reference.Name, out object ns) || !(ns is Namespace @namespace)) {
                        throw new TemplateRuntimeError("cannot assign attribute on non-namespace object");
                    }
                    if (reference.Attr.StartsWith("_")) {
                        throw new SecurityError($"Chat templates cannot store underscore-prefixed attributes on a namespace, but got {Py.Repr(reference.Attr)}. Please rename the attribute.");
                    }
                    @namespace.Attrs.Set(reference.Attr, value);
                    break;
                default:
                    throw new TemplateRuntimeError($"can't assign to {target.GetType().Name}");
            }
        }

        // Expressions

        public object Eval(Expr expression, Frame f) {
            switch (expression) {
                case ConstExpr c:
                    return c.Value;
                case NameExpr name:
                    return f.TryGet(name.Name, out object variable) ? variable : Undefined.Variable(name.Name);
                case GetAttrExpr node:
                    return GetAttr(Eval(node.Obj, f), node.Attr);
                case GetItemExpr node: {
                    object obj = Eval(node.Obj, f);
                    object key = Eval(node.Arg, f);
                    if (key is PySlice) {
                        // As Jinja: a slice bypasses environment.getitem, so its errors are those of Python.
                        if (obj is Undefined u) {
                            throw u.Error();
                        }
                        if (!Py.TryGetItem(obj, key, out object slice)) {
                            throw Py.TypeError(obj is PyDict ? $"unhashable type: 'slice'" : $"'{Py.TypeName(obj)}' object is not subscriptable");
                        }
                        return slice;
                    }
                    return GetItem(obj, key);
                }
                case SliceExpr node:
                    return new PySlice(SliceIndex(node.Start, f), SliceIndex(node.Stop, f), SliceIndex(node.Step, f));
                case CallExpr node: {
                    object callee = Eval(node.Callee, f);
                    var (args, kwargs) = EvalArguments(node.Arguments, f);
                    return Call(callee, args, kwargs);
                }
                case FilterExpr node:
                    return ApplyFilterChain(node, null, f);
                case TestExpr node: {
                    object value = Eval(node.Node, f);
                    var (args, kwargs) = EvalArguments(node.Arguments, f);
                    return JinjaTests.Call(this, node.Name, value, args, kwargs);
                }
                case BinaryExpr node:
                    return EvalBinary(node, f);
                case UnaryExpr node: {
                    object operand = Eval(node.Operand, f);
                    switch (node.Op) {
                        case "not": return !Py.Truthy(operand);
                        case "-": return Py.Neg(operand);
                        default: return Py.Pos(operand);
                    }
                }
                case CompareExpr node: {
                    object left = Eval(node.First, f);
                    for (int i = 0; i < node.Ops.Count; i++) {
                        object right = Eval(node.Operands[i], f);
                        if (!Compare(node.Ops[i], left, right)) {
                            return false;
                        }
                        left = right;
                    }
                    return true;
                }
                case CondExpr node:
                    if (Py.Truthy(Eval(node.Test, f))) {
                        return Eval(node.Then, f);
                    }
                    return node.Else != null ? Eval(node.Else, f) : Undefined.WithHint("the inline if-expression on line evaluated to false and no else section was defined.");
                case TupleExpr node:
                    return new PyTuple(node.Items.ConvertAll(e => Eval(e, f)).ToArray());
                case ListExpr node:
                    return node.Items.ConvertAll(e => Eval(e, f));
                case DictExpr node: {
                    var dict = new PyDict();
                    for (int i = 0; i < node.Keys.Count; i++) {
                        object key = Eval(node.Keys[i], f);
                        Py.Hash(key);
                        dict.Set(key, Eval(node.Values[i], f));
                    }
                    return dict;
                }
                default:
                    throw new TemplateRuntimeError($"Unknown expression {expression.GetType().Name}");
            }
        }

        private long? SliceIndex(Expr e, Frame f) {
            if (e == null) {
                return null;
            }
            object value = Eval(e, f);
            if (value == null) {
                return null;
            }
            if (value is Undefined u) {
                throw u.Error();
            }
            if (!Py.IsInt(value)) {
                throw Py.TypeError("slice indices must be integers or None or have an __index__ method");
            }
            return Py.ToLong(value);
        }

        private object EvalBinary(BinaryExpr node, Frame f) {
            object left = Eval(node.Left, f);
            switch (node.Op) {
                case "and": return Py.Truthy(left) ? Eval(node.Right, f) : left;
                case "or": return Py.Truthy(left) ? left : Eval(node.Right, f);
            }
            object right = Eval(node.Right, f);
            switch (node.Op) {
                case "+": return Py.Add(left, right);
                case "-": return Py.Sub(left, right);
                case "*": return Py.Mul(left, right);
                case "/": return Py.Div(left, right);
                case "//": return Py.FloorDiv(left, right);
                case "%": return Py.Mod(left, right);
                case "**": return Py.Pow(left, right);
                case "~": return Py.Str(left) + Py.Str(right);
                default: throw new TemplateRuntimeError($"Unknown operator {node.Op}");
            }
        }

        private static bool Compare(string op, object left, object right) {
            switch (op) {
                case "==": return Py.Eq(left, right);
                case "!=": return !Py.Eq(left, right);
                case "<": return Py.Compare(left, right, op) < 0;
                case "<=": return Py.Compare(left, right, op) <= 0;
                case ">": return Py.Compare(left, right, op) > 0;
                case ">=": return Py.Compare(left, right, op) >= 0;
                case "in": return Py.Contains(right, left);
                case "notin": return !Py.Contains(right, left);
                default: throw new TemplateRuntimeError($"Unknown operator {op}");
            }
        }

        private (List<object>, Dictionary<string, object>) EvalArguments(Arguments a, Frame f) {
            var args = a.Args.ConvertAll(e => Eval(e, f));
            if (a.DynArgs != null) {
                args.AddRange(Py.Iterate(Eval(a.DynArgs, f)));
            }
            var kwargs = new Dictionary<string, object>();
            for (int i = 0; i < a.KwargNames.Count; i++) {
                kwargs[a.KwargNames[i]] = Eval(a.KwargValues[i], f);
            }
            if (a.DynKwargs != null) {
                object value = Eval(a.DynKwargs, f);
                if (!(value is PyDict dict)) {
                    throw Py.TypeError($"argument after ** must be a mapping, not {Py.TypeName(value)}");
                }
                foreach (var pair in dict) {
                    if (!(pair.Key is string key)) {
                        throw Py.TypeError("keywords must be strings");
                    }
                    kwargs[key] = pair.Value;
                }
            }
            return (args, kwargs);
        }

        /// <summary>Applies a filter and the filters it is applied to. The innermost filter of a filter block or a
        /// set block has no node and gets <paramref name="input"/>.</summary>
        private object ApplyFilterChain(FilterExpr node, object input, Frame f) {
            object value;
            if (node.Node is FilterExpr inner) {
                value = ApplyFilterChain(inner, input, f);
            } else if (node.Node == null) {
                value = input;
            } else {
                value = Eval(node.Node, f);
            }
            var (args, kwargs) = EvalArguments(node.Arguments, f);
            return JinjaFilters.Call(this, node.Name, value, args, kwargs);
        }

        public static object Call(object callee, List<object> args, Dictionary<string, object> kwargs) {
            switch (callee) {
                case ICallableValue function:
                    return function.Call(args, kwargs ?? new Dictionary<string, object>());
                case Undefined u:
                    throw u.Error();
                default:
                    throw Py.TypeError($"'{Py.TypeName(callee)}' object is not callable");
            }
        }

        /// <summary><c>obj.name</c>: the attribute, else the item, else undefined (Jinja's environment.getattr).</summary>
        public object GetAttr(object obj, string name) {
            if (obj is Undefined u) {
                throw u.Error();
            }
            if (PyMethods.TryGetAttribute(obj, name, out object value)) {
                return value;
            }
            if (Py.TryGetItem(obj, name, out value)) {
                return value;
            }
            return Undefined.Member(obj, name);
        }

        /// <summary><c>obj[key]</c>: the item, else the attribute of a str key, else undefined (Jinja's
        /// environment.getitem).</summary>
        public object GetItem(object obj, object key) {
            if (obj is Undefined u) {
                throw u.Error();
            }
            if (Py.TryGetItem(obj, key, out object value)) {
                return value;
            }
            if (key is string name && PyMethods.TryGetAttribute(obj, name, out value)) {
                return value;
            }
            return Undefined.Member(obj, key);
        }

        /// <summary>An attribute path, for filters with an <c>attribute</c> argument: dot-separated parts, where a
        /// part of digits is an index (Jinja's make_attrgetter).</summary>
        public object GetAttributePath(object item, object attribute) {
            if (!(attribute is string path)) {
                return GetItem(item, attribute);
            }
            foreach (string part in path.Split('.')) {
                item = long.TryParse(part, out long index) ? GetItem(item, index) : GetItem(item, part);
            }
            return item;
        }
    }
}
