; Helix text objects: maf and mif for functions, mac and mic for types, maa and mia for arguments.

(function_definition body: (_) @function.inside) @function.outer
(function_definition value: (_) @function.inside) @function.outer
(type_definition body: (_) @class.inside) @class.outer
(index_definition body: (_) @class.inside) @class.outer

(parameter) @parameter.inside @parameter.outer
(loop_variable) @parameter.inside @parameter.outer
(select) @parameter.inside @parameter.outer
(index_list (_) @parameter.inside @parameter.outer)
(arguments (_) @parameter.inside @parameter.outer)

(comment) @comment.inside @comment.outer
