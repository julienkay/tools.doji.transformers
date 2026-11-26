using System;

namespace Doji.AI.Transformers {

    /// <summary>
    /// An error of a chat template: a syntax error, an undefined value used in a way that needs a value, a type error,
    /// or a <c>raise_exception</c> call of the template itself (for example a template that accepts no system message).
    /// </summary>
    public class TemplateError : Exception {
        public TemplateError(string message) : base(message) { }
    }

    /// <summary>The template is not valid Jinja.</summary>
    public class TemplateSyntaxError : TemplateError {
        public TemplateSyntaxError(string message) : base(message) { }
    }

    /// <summary>The template used an undefined value in a way that needs a value, for example an attribute of it.</summary>
    public class UndefinedError : TemplateError {
        public UndefinedError(string message) : base(message) { }
    }

    /// <summary>An error while the template runs, where Python raises a TypeError, ValueError or similar.</summary>
    public class TemplateRuntimeError : TemplateError {
        public TemplateRuntimeError(string message) : base(message) { }
    }

    /// <summary>The template called a method that the immutable sandbox of transformers blocks, for example
    /// <c>list.append</c>.</summary>
    public class SecurityError : TemplateError {
        public SecurityError(string message) : base(message) { }
    }
}
