(comment) @comment
(number) @number
(ellipsis) @operator
(contraction) @operator
(reduction_sub) @function.builtin

; Keywords
[
  "type"
  "to"
  "for"
  "scan"
  "of"
  "with"
  "if"
  "else"
  "assert"
  "and"
  "or"
  "not"
] @keyword

(log_keyword) @keyword

; Operators
[
  "+" "-" "*" "/" "//" "^" "%"
  "<" ">" "=" "==" "<=" ">=" "!=" "->" ":="
  "≤" "≥" "≠" "→" "∧" "∨" "¬" "|"
] @operator

; Definitions
(type_definition name: (identifier) @type)
(function_definition name: (identifier) @function)
(alias_definition name: (identifier) @type)

; Calls: `gelu(x)`, `softmax{t}(x)`, `grad{p}(loss)`
(call_expression callee: (identifier) @function.call)
(call_expression callee: (dim_bind target: (identifier) @function.call))

; Prefix reductions: `sum{i} ex`, `mean{(b tok)} x`, `min{p ∈ s} x`
(reduce_expression operator: (dim_bind target: (identifier) @function.builtin))

; Grouped declarations have the same syntax as record fields.
(source_file (type_declaration (identifier) @variable.parameter))
(block (type_declaration (identifier) @variable.parameter))

; Record fields and member accesses
(type_body (type_declaration (identifier) @variable.other.member))
(member_expression name: (identifier) @variable.other.member)
(keyword_argument name: (identifier) @variable.other.member)

; Capitalized identifiers are domains or struct types.
((identifier) @type (#match? @type "^[A-Z]"))

; Primitive scalar types.
((identifier) @type.builtin
  (#match? @type.builtin "^(float|int|bool)$"))

; Bounded-index element type `&a`.
(ix_type "&" @type.builtin axis: (identifier) @variable.parameter)

; Builtin math, reductions, and autodiff operators.
((identifier) @function.builtin
  (#match? @function.builtin "^(sum|prod|mean|max|min|any|all|argmin|argmax|lse|var|Σ|Π|exp|log|sqrt|sin|cos|tan|tanh|abs|erf|floor|ceil|round|sign|grad|value_and_grad|stopgrad|ravel|unravel)$"))

; Axis names inside declarations, shapes, indices, loops, and brace bindings.
(size_expression expr: (identifier) @variable.parameter)
(axis_item name: (identifier) @variable.parameter)
(brace_group (identifier) @variable.parameter)
(dim_tuple (identifier) @variable.parameter)
(axis_binding target: (identifier) @variable.parameter)
(axis_binding source: (identifier) @variable.parameter)
(pack_binding axis: (identifier) @variable.parameter)
(pack_binding pack: (identifier) @variable.parameter)
(loop_expression axis: (identifier) @variable.parameter)
(loop_expression pack: (identifier) @variable.parameter)
; y[i j] = ... binds coordinates. In x[i=pick], only i names an axis.
(assignment
  left: (index_expression
    indices: (index_list (index_item value: (identifier) @variable.parameter))))
(index_item target: (identifier) @variable.parameter)
(axis_fn_call callee: (identifier) @function.builtin)
(call_expression
  callee: ((identifier) @function.builtin (#eq? @function.builtin "ravel"))
  arguments: (argument_list (identifier) @variable.parameter))

["(" ")" "[" "]" "{" "}"] @punctuation.bracket
[":" ";" "," "."] @punctuation.delimiter
(type_definition base: (identifier) @type.builtin)
(comprehension axis: (identifier) @variable.parameter)
(comprehension "in" @keyword)
(loop_expression ["in" "reverse" "exclusive"] @keyword)
(comprehension source: (identifier) @variable.parameter)
