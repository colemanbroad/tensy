# Tensy Grammar Specification

Formal syntax for the Tensy language exercised in [examples/](../examples/).

## 1. Core Design Principles

1. **Context-free bracket separation:**
   - `(...)` — value argument lists, grouping, and index tuples `(a b)`
   - `[...]` — numeric vectors in typed initializers, shapes in type annotations (`[n t]float`), parameter patterns (`x[i ...]`, `x[pos : Seq]`), and tensor indexing / slicing / gathering (`x[a=3]`, `x[a=id]`)
   - `grad{w}(f)` and `value_and_grad{w}(f)` bind the parameter named `w` of a scalar loss function `f`. Both accept the same arguments as `f`. The first returns the gradient with the structure of `w`. The second returns `(loss, gradient)` from one forward pass. Extra indices follow the rules for calling `f`, and each one maps the whole gradient. So `for b. grad{w}(f)(w, x, y)` gives one gradient per `b`, and `sum{b}` adds them up.
   - `{...}` — index-level operations:
     - on a function: bind fn-local indices positionally or by name (`softmax{t}(x)`, `dconv{p=p'}(x, k)`, `concat{tok reg -> tok'}(h0, rg)`, `sincos{-> dim}(gz, gy, gx)`)
     - on a tensor: rename, ravel, unravel, or group nickname (`x{new=old}`, `y{e=ravel(f g)}`, `y{(h i)=j}`, `y{q=(f g)}`)
2. **Numeric extents and lexical coordinates**
   - `i = 32` provides a length. A pattern such as `x[i]` obtains that length from the argument. Outside a coordinate binder, `x + i` adds the length to every entry.
   - `for i j. expr` binds zero-based coordinates in the body. `y[i j] = expr` means `y = for i j. expr`. The named axes lead the result. Unmentioned body axes follow. Missing axes broadcast, including empty axes. A record body maps or repeats every field, so `for b. grad{p}(loss)(p, x)` returns one record per `b`. A tuple body does the same for each item, so `for b. (x, y)` equals `(for b. x, for b. y)`. A dependent axis brings its parents.
   - [Local reads](index-semantics.md#local-reads) select the coordinates supplied by the enclosing iteration. Given `i : [b]int`, inside `for b i.` both `i` and `|i|` are scalar integers with `0 ≤ i < |i|`.
   - `for k in i. k / i` binds the coordinate as `k`, leaving `i` available for the length. Use `|i|` only where a coordinate named `i` shadows the length. The formatter removes redundant bars. A reduction binds coordinates in its operand and removes the reduced axes. Write `(sum{i} x) / i` to divide by the length.
   - Axis positions keep their meaning. In `x *d y` the name `d` selects the contraction axis. In `x[i=14]` the name `i` selects the gather axis. The selector is an ordinary value expression.
   - An integer tensor can supply lengths when its values are nonnegative. Coordinates and differences use signed arithmetic. `type Time int` gives those integers a nominal type. `t : [b]Time` declares one length per `b`. Parent names must be distinct and include all ancestors. See [numeric lengths and references](dependent-indices.md#numeric-lengths-and-references).
   - Shapes carrying `t` or elements of type `&t` must also carry the parents of `t`. Reducing `b` alone from `[b t]` would violate this rule. Reducing both together is valid.
   - Extent dependencies must be acyclic. This includes parent coordinates and explicit reads of other extents. After selecting a parent, `{t'=t}` can name the selected child in a shape or in `&t`. Reusing `t'` requires the same source and parent selections.
   - In a function body, `q = t[b=pick]` binds a selected index when `b` is the sole parent of `t`. Its length is the selected value of `t`. Subsequent matching gathers use `q` in shapes and coordinate targets. A match requires the same source and the same selector binding or integer literal. Use `for q. q` to enumerate the selected coordinates.
   - Each index binding has one immutable extent within a lexical scope. Ordinary assignments share that scope. A function result or the result of an unrolled tuple step can introduce a new binding under the same name. For example, `maxpool{p → p}(x)` can be the final result of a step, while a local assignment uses `y = maxpool{p → p'}(x)`.
   - Sharing a nominal type never proves equal extents. With `type Spatial int`, the declarations `i : Spatial = 3` and `j : Spatial = 5` give independent lengths. Write `j = i` to copy a length.
   - Bounds checks use chained comparisons (`0 ≤ p + k - r < |p|`), desugared to `(0 ≤ p + k - r) and (p + k - r < |p|)`.
   - The [precision policy](precision.md) selects storage, computation and accumulation formats for `float`.
   - Element types can be primitive (`float`, `int`, `bool`), a nominal numeric type (`tk : [b pos]Vocab`), a bounded index `&a` (`ac : [m ...]&a`, asserting `0 ≤ val < a` and inheriting `a`'s domain), or a record type (`GptW`).
3. **Opt-in broadcasting at definition site (`...`):**
   - Functions without `...` reject extra free caller indices. Coordinates supplied by the current iteration are already selected.
   - [Generic reductions](dependent-indices.md#generic-reductions) constrain the caller's extent dependencies. Each retained input or broadcast index must be independent of the indices removed by that reduction. This applies to intermediate results and contractions as well.
   - Multiple `...` parameters unify shared extra indices by name (requiring matching domains) and outer-broadcast disjoint extra indices (result carries their union).
   - Within one tensor, index transformations and call bindings must preserve distinct index names. An output rename may not capture an index carried by `...`. The same name can still align across different arguments. Field projection appends the field indices to the outer record indices and rejects overlap.
   - Record constructors require the declared field indices. Their remaining indices form the outer union, with shared fields broadcast over missing outer indices. Arithmetic, gathers, and named reductions on those outer indices distribute over fields. See [record algebra](index-semantics.md#projection-is-the-test-for-record-algebra).
   - See [Index semantics](index-semantics.md) for examples and proposed extensions.
   - Binary operators (`+`, `-`, `*`, `/`, `<`, `<=`, etc.) follow the exact same rule.
4. **Explicit separation of relations & order:**
   - `:` — value has type (`fg : [z h w]bool`, `y : Vocab`, `ac : [m]&a`)
   - `of` — element of an ordered index tuple (`for p of s with x = lp`, `min{p of (h w)} ...`)
   - `for` / `scan` — ordered fold (returns final state) and ordered scan (returns every step stacked along the loop index):
     - index-based: `for l with x = x0`, `for i to 10 with x = x0`, `scan l with x = e`
     - `(before, final) = scan l exclusive with state = seed` stores the state entering each step and returns the final carry separately. It accepts one carry. With zero steps, the history is empty and the final value is the seed. Ordinary `scan l with` returns the states leaving each step.
     - A single-carry scan can infer fresh per-step axes from the ordered seed, step parameter and result when all three have declared fixed rank. Shared names must keep their positions. Explicit seed renames and final `→` bindings can also supply the mapping. See [scanning a pyramid](dependent-indices.md#scanning-a-pyramid).
     - `for l in reverse with state = seed` visits the coordinates of `l` from largest to smallest. Captured tensors select that same coordinate. The seed sees the outer length and is the result for an empty index. The words `in reverse` are contextual here.
     - `for p of s with x = lb` unrolls in tuple order at compile time. Each step may change the extent of the current index, as in `maxpool{p → p}(x)`. A returned tuple of indices can be renamed component by component, as in `maxpool_nd{(h w) → (h' w')}(a)`. Runtime loops keep fixed carry shapes.
   - `[(s) ...]` — marks `s` as an ordered index-tuple parameter (callers know index order may matter; `ravel(s)` linearizes explicitly)
5. **Ragged / dependent indices (`;`):**
   - `[l alpha ; a b c]` separates outer indices from inner indices whose bounds may depend on the outer indices.

---

## 2. Lexical Structure

```ebnf
COMMENT     ::= '#' [^\n]*
NEWLINE     ::= '\r'? '\n'
INDENT      ::= <increase in leading spaces>
DEDENT      ::= <decrease in leading spaces>

IDENT       ::= [A-Za-z_\p{L}] [A-Za-z0-9_\p{L}]* ("'" | '"')*
NUMBER      ::= [0-9]+ ('.' [0-9]+)? ([eE] [+-]? [0-9]+)?

# Contraction operator: '*' immediately followed by an index name or '{index ...}' (no space)
CONTRACT    ::= '*' ( IDENT | '{' index_item+ '}' )

# Operators & punctuation (ASCII and Unicode equivalents)
OP_LE       ::= '<=' | '≤'
OP_GE       ::= '>=' | '≥'
OP_NE       ::= '!=' | '≠'
OP_ARROW    ::= '->' | '→'
OP_SUM      ::= 'sum' | 'Σ'
OP_PROD     ::= 'prod' | 'Π'
OP_ELLIPSIS ::= '...'
OP_ALIAS    ::= ':='
OP_FLOORDIV ::= '//'
```

Keywords: `if`, `else`, `assert`, `type`, `to`, `for`, `scan`, `of`, `with`, `inj`, `sur`, `bij`, `and`, `or`, `not`.

---

## 3. Top-Level & Statements

```ebnf
program     ::= (stmt NEWLINE)*

stmt        ::= type_def
              | func_def
              | type_decl
              | initializer
              | alias_def
              | assert_stmt
              | log_stmt
              | assign_stmt
              | expr                        # final return expression in a block

# Record and nominal numeric types
type_def    ::= 'type' IDENT NEWLINE INDENT (type_decl NEWLINE)+ DEDENT
              | 'type' IDENT numeric_base NEWLINE
numeric_base ::= 'int' | 'float'

# Typed variable / field declaration: `x : [n t]float`, `ga sa : [m]float`
type_decl   ::= IDENT+ ':' type_expr
initializer ::= IDENT ':' type_expr '=' (expr | vector)
vector      ::= '[' (signed_num (','? signed_num)* ','?)? ']'
signed_num  ::= '-'? NUMBER

# Alias definition: `A := float`, `vox := (gz gy gx)`
alias_def   ::= IDENT OP_ALIAS (type_expr | index_tuple)

# Assert statement
assert_stmt ::= 'assert' expr

# Log statement (contextual keyword; `log(x)` remains natural logarithm)
log_stmt    ::= 'log' IDENT ('=' expr)? ('if' expr)?

# Value / tensor assignment: `y = expr`, `xl[l] = expr`
assign_stmt ::= lhs '=' expr

lhs         ::= IDENT
              | IDENT '[' index_spec ']'

# Function definition (inline `= expr`, or indented block without `=`)
func_def    ::= IDENT '(' param_list? ')' (OP_ARROW return_type)?
                ( '=' expr | NEWLINE INDENT (stmt NEWLINE)+ DEDENT )

param_list  ::= param (',' param)* ','?
param       ::= IDENT '[' index_spec ']'             # untyped tensor pattern: `x[i ...]`
              | IDENT (':' type_expr)?               # typed or scalar param: `p : [...]BlockW`, `eps`

return_type ::= type_expr                            # `[dim ...]float`, `[b gz gy gx](Gz, Gy, Gx)`
              | '[' index_spec ']'                   # `[i j ...]`, `[r ...]`
```

---

## 4. Types & Index Specs

```ebnf
type_expr   ::= ('[' index_spec ']')? elem_type

elem_type   ::= '&' IDENT                            # bounded coordinate of the named index
              | IDENT                                # float, int, bool, Vocab, BlockW
              | '(' elem_type (',' elem_type)+ ')'   # tuple index type: (Gz, Gy, Gx)

index_spec  ::= index_group (';' index_group)*       # `;` separates dependent/ragged levels
index_group ::= index_item+
index_item  ::= OP_ELLIPSIS                          # `...` opt-in broadcast pack
              | '(' IDENT ')'                        # `(s)` ordered index-tuple parameter
              | index_tuple                          # `(gz gy gx)` product index
              | IDENT (':' domain_expr)?  # `i`, `pos : Seq`, `t:Seq`
              | NUMBER                               # `32` shorthand for `{0..32}`

index_tuple ::= '(' index_item+ ')'

domain_expr ::= IDENT ('[' expr ']')?                # `Seq`, `Len[g]`
              | NUMBER                               # `5`
```

---

## 5. Expressions

A comprehension starts an expression, just like an ordered loop.
Its body extends to the end of the expression. Parenthesize a nested
comprehension to delimit its scope.

```ebnf
comprehension ::= 'for' (IDENT+ | IDENT 'in' IDENT) '.' expr
```

Precedence from lowest to highest:

0. **Ordered fold & scan:** `('for' | 'scan') IDENT ('of' index_arg | 'to' expr | 'in' 'reverse' | 'exclusive')? 'with' IDENT '=' expr (',' IDENT '=' expr)* NEWLINE INDENT (stmt NEWLINE)+ DEDENT` (`exclusive` applies to `scan`, `of` and `in reverse` apply to `for`)
1. **Conditional:** `expr 'if' expr 'else' expr`
2. **Boolean or:** `or`, `∨`
3. **Boolean and:** `and`, `∧`
4. **Comparison (chainable):** `==`, `!=`, `<`, `<=`, `>`, `>=` — chained comparisons like `0 ≤ p + k - r < |p|` desugar to `(0 ≤ p + k - r) and (p + k - r < |p|)`
5. **Prefix reduction:** `(sum | prod | mean | max | min | lse | var) ( '{' index_arg+ '}' | '_' IDENT ) expr` (including `min{p of s} expr` across an index tuple)
6. **Additive:** `+`, `-`
7. **Multiplicative & contraction:** `*`, `/`, `//`, `%`, `CONTRACT` (`*d`, `*{h c}`)
8. **Unary prefix:** `-`, `+`, `not`, `¬`
9. **Power (right-associative):** `^`
10. **Postfix (left-associative):**
    - Function call: `callee '(' arg_list? ')'`
    - Struct constructor: `IDENT '(' (IDENT '=' expr) (',' IDENT '=' expr)* ')'`
    - Function index binding: `callee '{' index_bind '}'` (when followed by `(...)` or another postfix op)
    - Tensor index op (rename / ravel / unravel): `expr '{' index_op+ (':' expr)? '}'`
    - Indexing / slicing / gathering: `expr '[' slice_item+ ']'`
    - Positional indexing: `expr '@[' slice_item+ ']'`
    - Member / field projection: `expr '.' IDENT`
11. **Primary:**
    - `NUMBER`, `IDENT`, `|IDENT|` (local length of a bound coordinate). Use `abs(x)` for absolute value
    - Tuple / grouping: `'(' expr (',' expr)* ')'`
    - Positional call prefix: `'@' IDENT '(' arg_list? ')'`

### Index-op & Index-bind details inside `{...}`

```ebnf
# On a function call or index-bound alias:
#   positional: `softmax{t}(x)`, `concat{tok reg -> tok'}(h0, rg)`
#   named:      `dconv{p=p'}(x, k)`, `upd = up{c=d e=d}`, `upconv{-> p'}(x, w, bs)`
index_bind   ::= index_entry* (OP_ARROW index_arg+)?
index_entry  ::= IDENT '=' index_arg | index_arg
index_arg    ::= IDENT 'of' index_arg | IDENT | index_tuple | '*'

# On a tensor value:
#   rename:  `x{new=old}`
#   ravel:   `y{e=ravel(f g)}`   (explicit row-major flatten into one plain index)
#   group:   `y{q=(f g)}`        (unordered group nickname)
#   unravel: `y{(h i)=unravel(j)}`
index_op     ::= index_target '=' index_source
index_target ::= IDENT | index_tuple
index_source ::= IDENT | index_tuple | ('ravel' | 'unravel') index_tuple
```

### Indexing details inside `[...]`

```ebnf
slice_item  ::= index_target '=' expr                # scalar fix `a=3`, gather `a=id`, tuple gather `(gz gy gx)=ti`,
                                                     # recurrence `l = l - 1`, or multi-index mask `l = (a + b) % 2 == 0`
              | expr                                 # predicate `a % 3 == 0`, `b < 10`, mask tensor `evens`, or scalar index
```
