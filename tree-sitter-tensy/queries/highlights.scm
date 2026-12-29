(comment) @comment
(number) @number
(ellipsis) @operator
(contract_operator) @operator

["type" "index" "for" "fold" "scan" "with" "if" "else" "assert" "and" "or" "not"] @keyword

[
  "+" "-" "*" "/" "//" "^" "%"
  "<" ">" "=" "==" "<=" ">=" "!=" "->"
  "≤" "≥" "≠" "→"
] @operator

["(" ")" "[" "]" "{" "}"] @punctuation.bracket
[":" "," "."] @punctuation.delimiter

; An index looks the same wherever it appears.
(index) @variable.parameter

(type_definition name: (identifier) @type)
(type element: (identifier) @type)
(index_declaration tag: (identifier) @type)
((identifier) @type.builtin (#any-of? @type.builtin "float" "int" "bool"))
(type element: (qualified name: (identifier) @type))
(position_type "&" @type.builtin index: (identifier) @variable.parameter)
(position_type array: (identifier) @variable)

(field_declaration name: (identifier) @variable.other.member)
(member name: (identifier) @variable.other.member)
(named_argument name: (identifier) @variable.other.member)

(function_definition name: (identifier) @function)
(call function: (identifier) @function.call)
(gradient function: (identifier) @function.call)
(call function: (qualified name: (identifier) @function.call))
(gradient function: (qualified name: (identifier) @function.call))
(qualified module: (identifier) @namespace)
(reduction operator: _ @function.builtin)
(gradient operator: _ @function.builtin)
((call function: (identifier) @function.builtin)
  (#any-of? @function.builtin "exp" "log" "sqrt" "sin" "cos" "tan" "tanh" "abs" "erf" "floor" "ceil" "round" "sign" "stopgrad"))
((identifier) @constant.builtin (#any-of? @constant.builtin "inf" "pi" "true" "false"))

; Records are built with a call.
((call function: (identifier) @type) (#match? @type "^[A-Z]"))
((call function: (qualified name: (identifier) @type)) (#match? @type "^[A-Z]"))
