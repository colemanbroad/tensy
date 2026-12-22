; Helix textobjects for Tensy (maf/mif, mac/mic, maa/mia, etc.)

(function_definition
  body: (_) @function.inside) @function.outer

(type_definition
  body: (_) @class.inside) @class.outer

(parameter) @parameter.inside @parameter.outer
(loop_bind) @parameter.inside @parameter.outer
(index_item) @parameter.inside @parameter.outer
(argument_list
  [(keyword_argument) @parameter.inside @parameter.outer
   (if_expression) @parameter.inside @parameter.outer
   (binary_expression) @parameter.inside @parameter.outer
   (contraction_expression) @parameter.inside @parameter.outer
   (reduce_expression) @parameter.inside @parameter.outer
   (unary_expression) @parameter.inside @parameter.outer
   (power_expression) @parameter.inside @parameter.outer
   (call_expression) @parameter.inside @parameter.outer
   (index_expression) @parameter.inside @parameter.outer
   (member_expression) @parameter.inside @parameter.outer
   (dim_bind) @parameter.inside @parameter.outer
   (size_expression) @parameter.inside @parameter.outer
   (parenthesized_expression) @parameter.inside @parameter.outer
   (tuple_expression) @parameter.inside @parameter.outer
   (identifier) @parameter.inside @parameter.outer
   (number) @parameter.inside @parameter.outer])

(comment) @comment.inside @comment.outer
