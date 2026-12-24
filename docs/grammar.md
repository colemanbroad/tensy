# Tensy Grammar Specification

Formal syntax for the Tensy language exercised in [examples/](../examples/).

## 1. Core Design Principles

1. **Context-free bracket separation:**
   - `(...)` — value argument lists, grouping, and index tuples `(a b)`
   - `[...]` — numeric vectors in typed initializers, shapes in type annotations (`[n t]float`), parameter patterns (`x[i ...]`, `x[pos : Seq]`), and tensor indexing / slicing / gathering (`x[a=3]`, `x[a=id]`)
   - `grad{w}(f)` and `value_and_grad{w}(f)` bind the parameter named `w` of a scalar loss function `f`. Both accept the same arguments as `f`. The first returns the gradient with the structure of `w`. The second returns `(loss, gradient)` from one forward pass. Extra indices follow the rules for calling `f`, and each one maps the whole gradient. So `for b. grad{w}(f)(w, x, y)` gives one gradient per `b`, and `sum{b}` adds them up.
   - `{...}` — index-level operations:
     - on a function: bind fn-local indices positionally or by name (`softmax{t}(x)`, `dconv{p=p'}(x, k)`, `concat{tok reg -> tok'}(h0, rg)`, `sincos{-> dim}(gz, gy, gx)`)
     - on a tensor: rename, ravel or unravel (`x{new=old}`, `y{e=ravel(f g)}`, `y{(h i)=j}`)
2. **Numeric extents and lexical coordinates**
   - `i = 32` provides a length. A pattern such as `x[i]` obtains that length from the argument. Outside a coordinate binder, `x + i` adds the length to every entry.
   - A local tensor binding also brings its outer indices into scope. If `y = trim(x)` returns `[p' d]float`, then `p', d` reads its two lengths. The original `p` stays in scope. The same rule applies to each part of a tuple assignment and to bindings inside a loop. A dependent index still gives one length per parent position.
   - `for i j. expr` binds zero-based coordinates in the body. `y[i j] = expr` means `y = for i j. expr`. The named axes lead the result. Unmentioned body axes follow. Missing axes broadcast, including empty axes. A record body maps or repeats every field, so `for b. grad{p}(loss)(p, x)` returns one record per `b`. A tuple body does the same for each item, so `for b. (x, y)` equals `(for b. x, for b. y)`. A dependent axis carries its parents into the result without binding them. With `t : [b]int`, `for t. b` is an error. Write `for b t.` to read `b` or `|b|`.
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
   - Element types can be primitive (`float`, `int`, `bool`), a nominal numeric type (`tk : [b pos]Vocab`), a bounded index `&a` (`ac : [m ...]&a`, asserting `0 ≤ val < a` and inheriting `a`'s domain; it can only select from `a`, and arithmetic on it gives a plain `int`), or a record type (`GptW`).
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
   - In [connected components](../examples/components.tensy), `min{p of s} spread_ids{p}(labels)` evaluates every direction using the same `labels` and takes the minimum at each site. The spatial indices survive. For `s = (h w)`, one step reaches the four face neighbors. A sequential fold can also turn a corner in one step.
   - `[i ...]` — accepts a group such as `(h w)` unless an operation requires one index
   - `[(s) ...]` — makes the individual indices of `s` available in order
5. **Ragged / dependent indices (`;`):**
   - `[l alpha ; a b c]` can set outer indices apart from inner ones for the reader. The `;` has no effect. A declaration such as `a : [l]int` states the dependency.

---

## 2. Lexical Structure

```ebnf
COMMENT     ::= '#' [^\n]*
NEWLINE     ::= '\r'? '\n'
INDENT      ::= <increase in leading spaces>
DEDENT      ::= <decrease in leading spaces>

IDENT       ::= [A-Za-z_\p{L}] [A-Za-z0-9_\p{L}]* ("'" | '"')*
NUMBER      ::= [0-9]+ ('.' [0-9]+)? ([eE] [+-]? [0-9]+)?

# Contraction operator: a space, then '*' immediately followed by an index name or '{index ...}'.
# `x *i y` contracts over i. `x*y`, `x* y` and `x * y` multiply.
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

Keywords: `if`, `else`, `assert`, `type`, `to`, `for`, `scan`, `of`, `with`, `and`, `or`, `not`.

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
              | expr_list                   # final return expression in a block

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

# Value / tensor assignment: `y = expr`, `xl[l] = expr`, `a, b = pair(x)`
assign_stmt ::= lhs '=' expr_list
expr_list   ::= expr (',' expr)*

lhs         ::= IDENT
              | IDENT '[' index_spec ']'
              | IDENT (',' IDENT)+
              | '(' IDENT (',' IDENT)+ ','? ')'

# Function definition (inline `= expr`, or indented block without `=`)
func_def    ::= IDENT '(' param_list? ')' (OP_ARROW return_type)?
                ( '=' expr_list | NEWLINE INDENT (stmt NEWLINE)+ DEDENT )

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

index_spec  ::= index_group (';' index_group)*       # `;` is a visual separator with no effect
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

At statement level a comma forms a tuple. This applies to assignments,
inline function bodies and the final expression in a function or loop.

```tensy
pair(x, y) = x, y
swap(x, y)
    a, b = pair(x, y)
    b, a
```

A comma separates complete expressions, including conditionals. Write
`(a, b) if flag else (c, d)` to choose between two tuples. In a call,
`f(a, b)` passes two arguments and `f((a, b))` passes one tuple.

A comprehension starts an expression, just like an ordered loop.
Its body extends to the end of the expression. Parenthesize a nested
comprehension to delimit its scope.

```ebnf
comprehension ::= 'for' (coordinate+ | IDENT 'in' IDENT) '.' (expr | body)
coordinate    ::= IDENT | '(' IDENT ')'
body          ::= NEWLINE INDENT (IDENT '=' expr NEWLINE)* expr NEWLINE DEDENT
```

For an intermediate value, end the header at the dot and indent the body.
Each name is visible to later lines in that body. The last expression
supplies the result for the current coordinates.

```tensy
windows(x : [p ...]int, k : int, fill : int) → [p k ...]int
    for p k.
        q = p + k - |k| // 2
        x[p=q] if 0 ≤ q < |p| else fill
```

Here `q` is a scalar `int` at each `(p, k)`. The bars in `|p|` and `|k|`
refer to the corresponding lengths. The result keeps any trailing axes of
`x`. A binding cannot replace an active coordinate.

### Passing several indices to one parameter

`softmax{i}(x)` uses `i` for reductions and broadcasting. Given
`x[h w]`, `softmax{w}(x)` normalizes each row and `softmax{(h w)}(x)`
normalizes the whole image. Both results keep `h` and `w` separate.
Contractions such as `x *i y` also work over a group. A result rename
needs one name per index, as in `softmax{(h w) → (u v)}(x)`.

In `windows` above, `p` is a scalar coordinate in the loop and the
target of a gather. It must be one index. The checker carries this
requirement through functions that call `windows`. Hover over a parameter
to see which operation requires a single index.

For an integer image with rows `[1 2 3]` and `[4 5 6]`, the last window
in the first row illustrates the difference.

| Call | Window centered on 3 |
|---|---|
| `windows{w}(x, 3, -1)` | `[2 3 -1]` |
| `windows{p}(x{p=ravel(h w)}, 3, -1)` | `[2 3 4]` |

The checker rejects `windows{(h w)}(x, 3, -1)`. Use `[(s)]` in a
signature when the function itself needs the individual axes in order,
as in `for p of s`, `ravel(s)` or the paired coordinates below.

### Tuple coordinates

The [patches example](../examples/patches.tensy) separates reading a
neighborhood from deciding how to combine its values.

```tensy
patch(x[(s)], fill : float) → [(s) (k)]
    for (s) (k).
        q = s + k - |k| // 2
        x[(s)=q] if all(0 ≤ q < |s|) else fill

correlate_nd(x[(s)], kern[(k)]) → [(s)]
    samples = patch{k=k}(x, 0)
    samples *k kern

local_max2d(x[h w], u : int, v : int)
    max{u v} patch{(h w) (u v)}(x, -inf)
```

Where does `patch` get the window size? The tensor `x` supplies `(s)`.
The function leaves the lengths of `(k)` unspecified, so the caller must
bind it explicitly. In `patch{k=k}(x, 0)`, the left `k` names the slot in `patch`
and the right `k` comes from `kern[(k)]` in `correlate_nd`. Only the
contraction reads the weights. Writing `patch(x, 0)` is an error even
when an index named `k` is in scope.

The positional form `patch{s k}(x, 0)` supplies both tuples. In
`local_max2d`, `(u v)` supplies the window lengths from two integers.
Negative infinity keeps padding from winning over negative pixels.

In `for (s) (k).`, the two tuples describe a Cartesian product. With
`s = (h w)` and `k = (u v)`, the result has indices `[h w u v]`.
Arithmetic pairs coordinates in order, so `q` has components
`h + u - |u| // 2` and `w + v - |v| // 2`. These operations require
the same number of indices in each tuple. Their lengths can differ.
`all` tests both bounds at the current position and `x[(s)=q]` gathers
one sample. For an even window length, the extra position is on the low side.

Two kernels can work on the same image without sharing a shape. In
`bandpass`, the first call uses the default names `s` and `k`. The second
binds the kernel to `k'`. Both calls return the image indices `s`,
so their results align even for a 3×3 and a 5×9 kernel.

```tensy
bandpass(x[(s)], narrow[(k)], wide[(k')]) → [(s)]
    fine   = correlate_nd(x, narrow)
    coarse = correlate_nd{s k'}(x, wide)
    fine - coarse
```

Both dense backends can evaluate these examples one offset at a time.
For a contraction, use the patch directly on the left or name it on
the preceding line, and contract all its offset indices with a named
kernel. A direct `sum`, `min` or `max` over all offsets can stream too.
The named patch must have a single reader. Returning all the samples
requires the full product shape. JAX can recompute each offset during
differentiation of a sum or contraction. See the
[measurements](../bench/STENCILS.md).

### Computing the grid of windows

Outside a coordinate loop, an ordered index tuple supplies its lengths
in order. Arithmetic and conditionals operate on corresponding components.
An integer such as `step` applies to every component.

```tensy
strided(x[(s)], step : int) → [(s') (k)]
    assert step > 0
    s' = (s - k) // step + 1 if s ≥ k else 0
    for (s') (k). x[(s)=s' * step + k]

correlate_strided(x[(s)], kern[(k)], step : int)
    samples = strided{k=k}(x, step)
    samples *k kern
```

The caller supplies `k` and the body computes `s'`. Each index in `s'`
gets its own length, and `s` keeps its original lengths. Inside the loop
`s'` and `k` are coordinates. The first window starts at zero. Partial
windows at the far edge are dropped. An axis shorter than the window
has zero positions.

For a tensor `x[h w]` of size 8 × 11 and a kernel `kern[u v]` of size
3 × 4, `strided{(h w) (u v) → (h' w')}(x, 2)` returns samples of size
3 × 4 × 3 × 4. The first two indices enumerate windows starting at
rows 0, 2, 4 and columns 0, 2, 4, 6. Contracting `u v` leaves just
the 3 × 4 grid. The step must be known when compiling the shapes.

### Expression precedence

Precedence from lowest to highest:

0. **Ordered fold & scan:** `('for' | 'scan') IDENT ('of' index_arg | 'to' expr | 'in' 'reverse' | 'exclusive')? 'with' IDENT '=' expr (',' IDENT '=' expr)* NEWLINE INDENT (stmt NEWLINE)+ DEDENT` (`exclusive` applies to `scan`, `of` and `in reverse` apply to `for`)
1. **Conditional:** `expr 'if' expr 'else' expr`
2. **Boolean or:** `or`, `∨`
3. **Boolean and:** `and`, `∧`
4. **Comparison (chainable):** `==`, `!=`, `<`, `<=`, `>`, `>=` — chained comparisons like `0 ≤ p + k - r < |p|` desugar to `(0 ≤ p + k - r) and (p + k - r < |p|)`
5. **Additive:** `+`, `-`
6. **Multiplicative & contraction:** `*`, `/`, `//`, `%`, `CONTRACT` (`*d`, `*{h c}`)
7. **Unary prefix:** `-`, `+`, `not`, `¬`
8. **Prefix reduction:** `(sum | prod | mean | max | min | any | all | argmin | argmax | lse | var) ( '{' index_arg+ '}' | '_' IDENT ) product` (including `min{p of s} product` across an index tuple). The operand is a whole product, so `sum{i} x * y + z` means `(sum{i} (x * y)) + z`. A space must separate `}` from `(`, because `sum{i}(x) * y` would look like a call
9. **Power (right-associative):** `^`
10. **Postfix (left-associative):**
    - Function call: `callee '(' arg_list? ')'`
    - Struct constructor: `IDENT '(' (IDENT '=' expr) (',' IDENT '=' expr)* ')'`
    - Function index binding: `callee '{' index_bind '}'` (when followed by `(...)` or another postfix op)
    - Tensor index op (rename / ravel / unravel): `expr '{' index_op+ (':' expr)? '}'`
    - Indexing / slicing / gathering: `expr '[' slice_item+ ']'`
    - Member / field projection: `expr '.' IDENT`
11. **Primary:**
    - `NUMBER`, `IDENT`, `|IDENT|` (local length of a bound coordinate). Use `abs(x)` for absolute value
    - Tuple / grouping: `'(' expr (',' expr)* ')'`

### Declared results

A declared result names exactly the indices of the body, in any order. The
returned array has its axes in the declared order. Without a declaration
the Go compiler chooses the order and lists it with the compiled module.

The declared element type must hold every value of the body's type. An
integer can be declared as `float`, or as `&i` when you know it is a valid
position.

### Names of results

`pool{a}(x)` returns the callee's own name, such as `p'`. If a second call
derives `p'` from an unrelated length, name its result: `pool{b → b'}(y)`.
Writing `pool{b → p'}(y)` instead states that both lengths agree. That is
checked when the program runs.

### Booleans in arithmetic

`+ - * / // % ^`, contractions and numeric reductions read a boolean as 0
or 1. `(x > 1) + (x > 2)` and `sum{i} (x > 0)` are counts of type `int`.
`and`, `or` and `not` accept only booleans. A condition in `a if c else b`
can also be a number, and any nonzero value selects `a`.

### Values outside the range

- A gather clamps, so `x[i=n]` reads the first entry for a negative `n`
  and the last entry for `n ≥ |i|`. Mask with a conditional to get another
  value. An index that is always outside the range is an error.
- `%` takes the sign of the divisor and `//` rounds down, as in Python.
- `max` of an empty slice is `-inf` and `min` is `inf`. Integers use the
  smallest and largest value of their type. `argmax` and `argmin` need at
  least one entry.

### Boolean and index reductions

For `x : [b i]float`, the following expressions each produce one result per row.

| Expression | Type | Result |
| --- | --- | --- |
| `any{i} (x > 0)` | `[b]bool` | At least one entry is positive |
| `all{i} (x > 0)` | `[b]bool` | Every entry is positive |
| `argmin{i} x` | `[b]&i` | First position of the smallest entry |
| `argmax{i} x` | `[b]&i` | First position of the largest entry |

`any` and `all` take booleans and can reduce several indices together.
For example, `all{b i} (x > 0)` returns one boolean. On an empty slice,
`any` returns `false` and `all` returns `true`.

`argmin` and `argmax` take numeric values and reduce a single index.
Each slice must be nonempty. Positions start at zero within each slice,
including ragged rows. The result can be used directly in a gather.

```tensy
winner(x[b i], values[b i d])
    pick = argmax{i} x
    values[i=pick]
```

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
#   unravel: `y{(h i)=unravel(j)}`
index_op     ::= index_target '=' index_source
index_target ::= IDENT | index_tuple
index_source ::= IDENT | index_tuple | ('ravel' | 'unravel') index_tuple
```

### Indexing details inside `[...]`

```ebnf
slice_item  ::= index_target '=' expr                # scalar fix `a=3`, gather `a=id`, tuple gather `(gz gy gx)=ti`,
                                                     # recurrence `l = l - 1`
```

Every item names the index it selects. `x[0]`, `x[i < 2]` and `x[mask]`
are errors. A mask changes values and keeps the shape, so write
`x if mask else 0`. Only the left side of an assignment lists bare
indices, as in `y[i j] = i - j`.
