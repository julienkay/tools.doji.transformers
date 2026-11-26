using System.Collections.Generic;

namespace Doji.AI.Transformers.Jinja {

    // The nodes of a parsed template, after jinja2/nodes.py.

    internal abstract class Node { }

    internal abstract class Stmt : Node { }

    internal abstract class Expr : Node { }

    internal sealed class TextStmt : Stmt {
        public readonly string Text;
        public TextStmt(string text) { Text = text; }
    }

    /// <summary><c>{{ expression }}</c></summary>
    internal sealed class OutputStmt : Stmt {
        public readonly Expr Value;
        public OutputStmt(Expr value) { Value = value; }
    }

    internal sealed class IfStmt : Stmt {
        public readonly Expr Test;
        public readonly List<Stmt> Body;
        public List<Stmt> Else = new List<Stmt>();
        public IfStmt(Expr test, List<Stmt> body) { Test = test; Body = body; }
    }

    internal sealed class ForStmt : Stmt {
        public Expr Target, Iter, Filter;
        public List<Stmt> Body, Else;
        public bool Recursive;
    }

    /// <summary><c>{% set target = value %}</c></summary>
    internal sealed class SetStmt : Stmt {
        public readonly Expr Target, Value;
        public SetStmt(Expr target, Expr value) { Target = target; Value = value; }
    }

    /// <summary><c>{% set target | filters %}body{% endset %}</c></summary>
    internal sealed class SetBlockStmt : Stmt {
        public readonly Expr Target;
        public readonly FilterExpr Filter;
        public readonly List<Stmt> Body;
        public SetBlockStmt(Expr target, FilterExpr filter, List<Stmt> body) { Target = target; Filter = filter; Body = body; }
    }

    internal sealed class MacroStmt : Stmt {
        public string Name;
        public List<string> Args = new List<string>();
        public List<Expr> Defaults = new List<Expr>();
        public List<Stmt> Body;
    }

    /// <summary><c>{% call(args) macro(...) %}body{% endcall %}</c></summary>
    internal sealed class CallBlockStmt : Stmt {
        public CallExpr Call;
        public List<string> Args = new List<string>();
        public List<Expr> Defaults = new List<Expr>();
        public List<Stmt> Body;
    }

    /// <summary><c>{% filter name %}body{% endfilter %}</c>. The innermost filter of <see cref="Filter"/> has no node:
    /// the rendered body takes its place.</summary>
    internal sealed class FilterBlockStmt : Stmt {
        public readonly FilterExpr Filter;
        public readonly List<Stmt> Body;
        public FilterBlockStmt(FilterExpr filter, List<Stmt> body) { Filter = filter; Body = body; }
    }

    internal sealed class WithStmt : Stmt {
        public List<Expr> Targets = new List<Expr>();
        public List<Expr> Values = new List<Expr>();
        public List<Stmt> Body;
    }

    /// <summary>A list of statements without a scope of its own, such as the body of
    /// <c>{% generation %}</c>.</summary>
    internal sealed class BlockStmt : Stmt {
        public readonly List<Stmt> Body;
        public BlockStmt(List<Stmt> body) { Body = body; }
    }

    internal sealed class BreakStmt : Stmt { }

    internal sealed class ContinueStmt : Stmt { }

    internal sealed class ConstExpr : Expr {
        public readonly object Value;
        public ConstExpr(object value) { Value = value; }
    }

    internal sealed class NameExpr : Expr {
        public readonly string Name;
        public NameExpr(string name) { Name = name; }
    }

    /// <summary>The target <c>ns.attr</c> of a set statement.</summary>
    internal sealed class NamespaceRefExpr : Expr {
        public readonly string Name, Attr;
        public NamespaceRefExpr(string name, string attr) { Name = name; Attr = attr; }
    }

    internal sealed class TupleExpr : Expr {
        public readonly List<Expr> Items;
        public TupleExpr(List<Expr> items) { Items = items; }
    }

    internal sealed class ListExpr : Expr {
        public readonly List<Expr> Items;
        public ListExpr(List<Expr> items) { Items = items; }
    }

    internal sealed class DictExpr : Expr {
        public readonly List<Expr> Keys, Values;
        public DictExpr(List<Expr> keys, List<Expr> values) { Keys = keys; Values = values; }
    }

    /// <summary><c>obj.attr</c></summary>
    internal sealed class GetAttrExpr : Expr {
        public readonly Expr Obj;
        public readonly string Attr;
        public GetAttrExpr(Expr obj, string attr) { Obj = obj; Attr = attr; }
    }

    /// <summary><c>obj[arg]</c></summary>
    internal sealed class GetItemExpr : Expr {
        public readonly Expr Obj, Arg;
        public GetItemExpr(Expr obj, Expr arg) { Obj = obj; Arg = arg; }
    }

    internal sealed class SliceExpr : Expr {
        public readonly Expr Start, Stop, Step;
        public SliceExpr(Expr start, Expr stop, Expr step) { Start = start; Stop = stop; Step = step; }
    }

    /// <summary>The arguments of a call, a filter or a test.</summary>
    internal sealed class Arguments {
        public List<Expr> Args = new List<Expr>();
        public List<string> KwargNames = new List<string>();
        public List<Expr> KwargValues = new List<Expr>();
        public Expr DynArgs, DynKwargs;
    }

    internal sealed class CallExpr : Expr {
        public readonly Expr Callee;
        public readonly Arguments Arguments;
        public CallExpr(Expr callee, Arguments arguments) { Callee = callee; Arguments = arguments; }
    }

    /// <summary><c>node | name(args)</c>. <see cref="Node"/> is null in a filter block.</summary>
    internal sealed class FilterExpr : Expr {
        public readonly Expr Node;
        public readonly string Name;
        public readonly Arguments Arguments;
        public FilterExpr(Expr node, string name, Arguments arguments) { Node = node; Name = name; Arguments = arguments; }
    }

    /// <summary><c>node is name(args)</c></summary>
    internal sealed class TestExpr : Expr {
        public readonly Expr Node;
        public readonly string Name;
        public readonly Arguments Arguments;
        public TestExpr(Expr node, string name, Arguments arguments) { Node = node; Name = name; Arguments = arguments; }
    }

    /// <summary>A binary operator: <c>+ - * / // % ** ~ and or</c>.</summary>
    internal sealed class BinaryExpr : Expr {
        public readonly string Op;
        public readonly Expr Left, Right;
        public BinaryExpr(string op, Expr left, Expr right) { Op = op; Left = left; Right = right; }
    }

    /// <summary>A unary operator: <c>not</c>, <c>-</c> or <c>+</c>.</summary>
    internal sealed class UnaryExpr : Expr {
        public readonly string Op;
        public readonly Expr Operand;
        public UnaryExpr(string op, Expr operand) { Op = op; Operand = operand; }
    }

    /// <summary>A chain of comparisons, <c>a &lt; b &lt;= c</c>, with the operators
    /// <c>== != &lt; &lt;= &gt; &gt;= in notin</c>.</summary>
    internal sealed class CompareExpr : Expr {
        public readonly Expr First;
        public readonly List<string> Ops = new List<string>();
        public readonly List<Expr> Operands = new List<Expr>();
        public CompareExpr(Expr first) { First = first; }
    }

    /// <summary><c>a if test else b</c>. <see cref="Else"/> is null without an else part.</summary>
    internal sealed class CondExpr : Expr {
        public readonly Expr Test, Then, Else;
        public CondExpr(Expr test, Expr then, Expr @else) { Test = test; Then = then; Else = @else; }
    }
}
