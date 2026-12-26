# Dependent indices

> **This describes features that Tensy no longer has.** Ragged indices, index
> groups as coordinates and packed execution were removed in favor of one
> smaller language. See [the language](../grammar.md). The text is kept as a
> starting point for studying ragged data through examples. Its programs run
> at commit [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c).

The Python and Go checkers implement a first subset of this design.
[Try the examples](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy) with
`python3 -B -m tensy shapes examples/dependent.tensy`. Both checkers use
explicit extent types and bounds to establish dependencies. Semicolons
still group axes syntactically. The [working U-Net](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet.tensy)
uses separate records for its levels.

## Numeric lengths and references

[This example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/numeric.tensy) uses one vector in three ways.

```tensy
type Batch int
type Time int

b : Batch = 3
t : [b]Time = [1 14 9]
u : [b]&t = [0, 2, 1]

time_lengths() = t
time_coordinates() = for t. t
time_pick(x[b t]) = x[t=u]
```

Reading `t` returns the three lengths. Using `t` in a shape describes
24 positions, grouped into rows of length 1, 14 and 9. Inside `for t.`
the coordinate starts at zero in every row. Use `|t|` for the current
row length, the exclusive upper bound on `t`. The JAX compiler can build this packed layout once from the literal.

A value of type `&t` is an integer referring to a position in the
corresponding row. A literal must satisfy the bound in every row. For example, 1 is invalid in row zero and valid in both other
rows. A row of length zero has no valid coordinate. On the packed input
`0, 1, …, 23`, the row starts are 0, 1 and 15. Adding `u` selects 0, 3 and 16.

The checker also accepts `u : [3]&t` here. The target `t` identifies a
single parent `b`, and its length is statically known to be 3. A separate
named axis `c = 3` cannot replace `b`. The same rule applies with the
primitive spelling `b = 3` and `t : [b]int`.

Initializers support numeric scalars and flat vectors with whitespace or
commas between elements. Both frontends check integer literal ranges,
rank, known lengths and reference bounds. A reference literal requires
statically available bounds. Runtime inputs such as `pos : [b]&t` carry
a validity contract. Packed execution is available on the Python/JAX path.
The Go backend emits dense StableHLO and rejects packed data.

### Integer types, bounds and storage

`int` is the only primitive integer type. A declaration such as
`type Time int` adds a nominal distinction. Neither spelling requests
a storage width. An ordinary integer may be negative. Using an integer
as a length requires a nonnegative value. A reference `&t` has the
stronger bound `0 ≤ value < t` in the current row.

The backend must preserve values when choosing a representation.
For example, two coordinates in the range 0 through 255 fit in a byte
each, but their difference ranges from −255 through 255. Widen before
subtracting. A gather can use narrower indices after clipping to a
known range. The packed layout similarly checks that its offsets fit
before storing them as signed 32-bit integers.

The current backends use signed 64-bit integers for general integer
arithmetic. Keep inputs and intermediate results within that range.
Overflow is unchecked. Host inputs must reach the compiled function
without loss. For JAX inputs outside the signed 32-bit range, enable
64-bit mode before constructing arrays and calling `jit`.

## Declaring an index and its parents

```tensy
b d : int
t : [b]int
x : [b t d]float
```

A declaration leaves the lengths open. The input layout supplies them.
Each batch item has a length and every feature of that item shares it.
With lengths [2, 3] and four features, the tensor has 20 scalar entries.
Writing `[d b t]` describes the same coordinates. Physical layout and the
order chosen for `ravel` are separate concerns.

In [the encoder](https://github.com/colemanbroad/tensy/blob/4855703c/examples/encoder.tensy), `p c : [l]int` gives both
length vectors the same parent. They can differ at every level.
The same holds when they share a nominal numeric type. Dependencies
must be acyclic and each child lists every ancestor.

### Index declarations and coordinate values

In [the sequence example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy), four operations share
the same declarations. The gather uses one valid coordinate per batch item.

```tensy
sequence_pick(x[b t d], pos : [b]&t)
    x[t=pos]
```

| Expression | Type | Meaning |
|---|---|---|
| `t` | `[b]int` | Length of each row |
| `for t. t` | `[b t]int` | All coordinates in each row |
| `pos` | `[b]&t` | One coordinate referring to `t` in each row |

`&t` is a type. A value of this type is a bounded integer coordinate in
the current row. It carries no address or ownership information.
`x[t=pos]` uses that coordinate to select a value.

## Which sets of indices are valid?

Every index in a tensor needs all the coordinates required to evaluate its
extent. Include those coordinates explicitly in the shape. For example,
`[b t d]` and `[t b]` are valid, while `[t d]` is missing `b`. The same
rule applies to the shapes of extents.

```tensy
b : [a]int
c : [a b]int
x : [a b c]float
```

Here `c` is itself ragged. If `b` is [2, 3] and `c` is
[[3, 1], [2, 4, 1]], there are 11 values. Selecting outer rows [1, 0, 1]
gives 18 values, including a repeated copy of the second row.

Separate branches work too.

```tensy
i : [a]int
j : [b]int
x : [a b i j]float
```

A split like `[a b ; i j]` cannot convey which parent controls which
child. I would keep explicit dependencies authoritative. If we retain
semicolons as shorthand, reserve them for the full-prefix case or use
them as a visual grouping checked against existing declarations.

## Extent dependencies must be acyclic

Follow an arrow from an index to each index needed to determine its
extent. In `t : [b]int`, the arrow goes from `t` to `b`. In
`w = t + 1`, it goes from `w` to `t`. The first dependency supplies a
coordinate and the second supplies a value. Both require a starting point.

```tensy
a : [b]int
b : [c]int
c : [a]int
# cyclic extent dependency a → b → c → a
```

Even `a = b` together with `b = a` is circular. Give one index an
independent bound and copy it to the other. The checkers follow explicit
size reads through earlier simple assignments and check parent edges
again after substitution. A fold step that returns a new binding under
the same spelling can still read the previous step's extent.

## Arithmetic, reductions and functions

Arithmetic still aligns shared indices. The union of two valid shapes
already contains all required parents. For the sequence example:

| Expression | Result |
|---|---|
| `x + bias` with `bias : [d]float` | `[b t d]` |
| `sum{t} x` | `[b d]` |
| `sum{d} x` | `[b t]` |
| `sum{b} x` | Error. The result would retain `t` without `b`. |
| `sum{(b t)} x` | `[d]` |
| `x *t y` with `y : [b t]float` | `[b d]` |

A contraction still means multiplication followed by reduction. Check the
remaining shape after removing all contracted indices together.

The [sequence example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy) uses the existing
[standard library](https://github.com/colemanbroad/tensy/blob/4855703c/examples/stdlib.tensy) definition of `mean` unchanged.

```tensy
mean(x[i ...])
    assert i > 0
    (sum{i} x) / i

t : [b]int
sequence_mean(x[b t d]) = mean{t} x
```

Compile both files together. With the library loaded, the packed JAX
backend inlines this function for `mean{t} x`.
The sum becomes a segmented sum. The division broadcasts the row
lengths over `d`. The assertion checks all lengths, so `[2, 0, 3]`
fails at row 1 and an empty batch succeeds. Under JIT a failed check
reports the assertion through a JAX callback. Run `bench/packed_rows.py`
to compare values, gradients and timings with handwritten JAX.

In `mean{t} x`, the extra indices `b` and `d` are fixed for each call.
The callee sees one vector with a scalar length. The precondition must
hold for every such vector. For a mean over all tokens, the denominator
is `sum{b} t`. Averaging the per-sequence means gives each sequence
equal weight instead. For [1, 3] and [10], the two answers are 14/3 and 6.

## Generic reductions

A function need not declare which input extents vary when the body only
needs to know which reductions are legal. Consider two functions with the
same input and output shapes.

```tensy
rows_first(x[i j]) = sum{i} sum{j} x
cols_first(x[i j]) = sum{j} sum{i} x
```

For a dense matrix both calls work. With `t : [b]int` and `x[b t]`,
`rows_first{b t}(x)` still works. The inner reduction in
`cols_first{b t}(x)` removes `b` while retaining `t`. The caller gets a
diagnostic even though the final result would be scalar. A simultaneous
`sum{(i j)} x` puts no ordering constraint on `i` and `j`.

Both checkers record pairs of removed and retained input indices for
reductions and contractions. The retained set can include `...`. A call
substitutes its actual indices and broadcast axes into these pairs.
Requirements propagate through wrappers until no new pairs appear.
For each pair the caller checks that the removed index is absent from
the retained index's parents. Extent types already include all ancestors.

A result can also depend on an index it doesn't list, through a length.

```tensy
width(x[i j]) = sum{j} 1
share(x[i j]) = x / j
```

`width` promises one number. With `t : [b]int`, `width{b t}(x)` would be
one number per row, so the call is an error. `share{b t}(x)` is valid
because its result keeps `b`, and `(sum{i} j)` in a body is valid because
the sum over `i` covers every row. The checkers infer the function again
with the caller's dependencies and reject the call when a result, or that
of a function it calls, gains an index. To get one count per row, let the
helper take a single row, as in `mean{t} x`.

[Graph attention](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy) uses the reduction rule twice, inside
`softmax{e}` and in the final sum. It accepts a regular neighborhood or
one whose width varies by vertex. Hover on `e` shows what must survive
its reduction. Go-to-definition leads to the input shape. In contrast,
`gcn_rows` uses `dg[v=sr]` and explicitly declares a degree per vertex.

This first implementation doesn't give a call the extra indices of a
ragged result, track every local rename through calls, or infer that a
gather is valid under every caller
dependency graph. Graph attention runs on both dense arrays and
[packed rows](#packed-rows-in-jax) in the Python JAX backend.

## Index-valued tensors

A coordinate in a dependent index needs its parent context too.

```tensy
last : [b]&t
out = x[t=last]
```

For every `b`, the selected value must be less than that row's length.
The result has shape `[b d]`. An empty row has no valid `&t` value.
A single unqualified scalar `&t` outside the scope of a particular
`b` lacks the information needed to check its bound.

For a graph the direction of dependency is different.

```tensy
e : [v]int
neighbor : [v e]&v
features : [v d]float
out = sum{e} features[v=neighbor]
```

The row vertex determines how many neighbors to visit. The neighbor
values select vertices in the shared vertex set. With adjacency lists
[[1, 2], [], [0]] and scalar features [10, 20, 30], the sums are
[50, 0, 10]. The empty row contributes zero.

## Selecting a parent rewrites its descendants

```tensy
p c : [l]int
pyramid : [b l p c]float
pick : [s]&l
skips = pyramid[l=pick]{p'=p c'=c}
```

The new tensor has shape `[b s p' c']`. Its two fresh bindings satisfy

```tensy
p' = p[l=pick]
c' = c[l=pick]
```

Neither depends on the batch. The original `p` and `c` remain
available. A compiler can keep the substituted bindings anonymous within
an expression. A vector selection like this one needs explicit fresh names
when assigned to a local. Scalar selections can keep anonymous axes.
A direct reduction like `sum{(p c)} pyramid[l=pick]` consumes them before
they escape.

For two batch items, widths [32, 16, 8, 4, 2] and channels [4, 6, 8, 8, 10],
the pyramid contains 680 values. Picking [3, 2, 1, 0] gives widths
[4, 8, 16, 32] and channels [8, 8, 6, 4].

The coordinate substitution must also reach element types. Gathering
`last` and `x` with the same batch selection produces indices valid for
the selected rows. A different selection with the same number of rows
provides no such guarantee.

## Selecting records

In [graph_rows](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy), a vertex carries features
`x : [d]float` and incoming `edges : [e]Edge`. The field declaration
leaves the length of `e` open. A scalar `e = 3` gives every vertex three
edges. A vector `e : [v]int` gives each vertex its own edge count, which
the caller supplies through the packed layout.

When we only need the weighted sums, we can reduce before selecting.
Both functions work with either kind of length.

```tensy
neighbors(g : [v]Vertex) → [v d] = g.edges.weight *e g.x[v=g.edges.src]

reduce_then_pick(g : [v]Vertex, pick : [s]&v) → [s d] = neighbors(g)[v=pick]
```

The [JAX loader](#specializing-a-generic-function) accepts packed inputs
to `reduce_then_pick`. It can change `pick` without rebuilding the layout because the gather
reads one feature vector per vertex. It computes sums for every vertex.

We can instead select entire vertices first and reduce only their edges.
In this packed example, the new edge counts depend on the pick.

```tensy
pick_then_reduce(g : [v]Vertex, pick : [s]&v) → [s d]
    e : [v]int
    h = g[v=pick]
    h.edges.weight *e' g.x[v=h.edges.src]
```

The gather infers `e' = e[v=pick]` for the edge fields of `h`. Hover on
`h`, `h.edges` or `e'` to see the binding. Go to definition on `e'` leads
to the gather. Outside a coordinate binder, `e'` gives the selected row
lengths. The field declaration and the original graph keep `e`.

Repeating the same selection reuses the binding. If `e'` is taken, give
the selection a name before gathering, for example `e2 = e[v=other]`
followed by `k = g[v=other]`. Equal row counts alone never make the
selections interchangeable. The default applies to single-parent field
indices in whole-record gathers.

For lengths `[1, 0, 2]` and picks `[2, 1, 2]`,
the new lengths are `[2, 0, 2]`. Both copies of vertex 2 carry its two edges.
The JAX layout builder computes one gather map for the vertices and
another shared by the edge fields. Prepare it once per selection with
`pack_pick_vertices(dict(v=3, e=[1, 0, 2], s=3), pick=[2, 1, 2])`.
The returned layout exposes `lengths["e'"]`.

| Expression | Type |
|---|---|
| `h.x` | `[s d]float` |
| `h.edges` | `[s e']Edge` |
| `h.edges.src` | `[s e']&v` |
| `g.x[v=h.edges.src]` | `[s e' d]float` |

A source can be absent from the selection or appear twice. Its reference
still addresses the original graph, so `h.x[s=h.edges.src]` is invalid.
A field holding a local edge coordinate `&e` becomes `&e'` because its
target depends on the selected parent. Both kinds of reference keep their
stored integer values.

## When can we skip substitution?

Think of `x[b t d]` as a family of matrices, one for each `b`. Fix a
batch item and its matrix has `t[b]` rows and `d` columns. This view
comes from the extent dependencies. It needs no nested tensor syntax
or storage convention. The same view works for `x[d b t]`.

A useful question is **which indices does the result still need?** If
the answer excludes `t`, try consuming it while its parent is available.

```tensy
selected_last_direct(x[b t d], last : [b]&t, pick : [s]&b)
    x[t=last][b=pick]
```

| Expression | Shape | What remains |
|---|---|---|
| `x` | `[b t d]` | A matrix per batch item, with a varying row count |
| `x[t=last]` | `[b d]` | One feature vector per batch item |
| `x[t=last][b=pick]` | `[s d]` | One feature vector per pick |

For each output coordinate `s`, let `i` be the row chosen by `pick`.
The output reads `x` at batch item `i` and position `last[i]`. Selecting
rows first gives the same answer provided that the same picks also
select the coordinates. This works because the operation on each row
depends only on that row. It requires a valid `last` for **every** input
row. A position computed only for the selected rows may require the
opposite order.

The same reasoning applies to a diamond. If `b` and `c` depend on `a`
and `d` depends on all three, consuming `d` leaves `[a b c]`. Either
`b` or `c` can then be reduced first. The dependency graph determines
which intermediate shapes are legal. The operation determines whether
two legal orders give the same values.

When the result itself contains whole rows, as in `selected_rows`, it
still needs their lengths. When several operations share the same
selected rows, naming the new index once can also be useful.

## Matching data and coordinates

```tensy
t : [b]Time

selected_last(x[b t d], last : [b]&t, pick : [s]&b)
    t' = t[b=pick]
    rows = x[b=pick]
    ends = last[b=pick]
    rows[t'=ends]
```

The first line of the body binds a selected index of type `[s]Time`. Its
extent is `t' = t[b=pick]`. Later gathers with this selector use the
binding wherever they encounter `t`, including inside `&t`. Thus
`rows` has shape `[s t' d]`, `ends` has type `[s]&t'`, and the result
has type `[s d]float`. Both gathers can be inlined.

```tensy
    t' = t[b=pick]
    x[b=pick][t'=last[b=pick]]
```

A scalar pick removes the parent entirely.

```tensy
first_sum(x[b t])
    t' = t[b=0]
    sum{t'} x[b=0]
```

Here `t'` is a scalar and `for t'. t'` computes the coordinates in the
first row. The original `t` still has shape `[b]`. This experiment
recognizes direct assignments in a function body for an index with
one parent. The binding must precede the gathers that use it. Give a
selection one name per scope. A standalone selector expression in
arithmetic still operates on coordinates. General index arguments and
returns remain open design questions.

Suppose the lengths are [2, 5] and the last coordinates are [1, 4].
Selecting rows [0, 1] and coordinates [1, 0] would use coordinate 4 in
a row of length 2. The checker rejects `last[b=other]{t'=t}` even when
`other` has the same type as `pick`. Giving those coordinates their own
index `t"` works, but `&t"` cannot index `t'`.

The checkers compare the source index and the substitutions for its
parents. A named selector can be reused until reassigned. Equal integer
literals also match. Bind a computed selector once and reuse the name.

## What works today

The checkers track the axes of each extent for file and function scopes.
They check parent closure, including nested dependencies and coordinate targets,
and support direct named gathers followed by a rename or reduction.
Even if `pick : [b]&b`, using `x[b=pick]` can permute the lengths.
Use `x[b=pick]{t'=t}` to keep the original `t` available. The result has
`t' : [b]int`. Equality of the two types says nothing about equality of
the length values.

JAX and StableHLO can use explicit length tensors in functions.

```tensy
selected_lengths(lengths : [b]int, pick : [s]&b)
    t = lengths
    t[b=pick]
```

Lengths [2, 0, 3] and picks [2, 0, 2, 1] produce [3, 2, 3, 0].
Selection identity is local to the scope of a direct named gather.
The checkers do not prove equality of arbitrary selector expressions or
track dependencies through arbitrary function bodies.

## Packed rows in JAX

The first execution model supports one dependent index with one parent.
The [sequence examples](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy) use `t : [b]int`.
A logical `[b t d]` array is stored as `[sum(lengths), d]`. All tensors
with that pair share the same row layout. Build it once outside JIT.

```python
import jax
import jax.numpy as jnp
from tensy.tojax import translate_files

module = {}
exec(translate_files(["examples/dependent.tensy"]), module)
rows = module["pack_rows"]([2, 0, 3])
x = jnp.arange(10.0).reshape(5, 2)
print(jax.jit(module["sequence_sum"])(x, _rows=rows))
# [[ 2.  4.]
#  [ 0.  0.]
#  [18. 21.]]
```

The layout contains the lengths and one owner per entry, here
`[0, 0, 2, 2, 2]`. Both are int32 arrays. Changing the lengths with the
same row count and total entry count preserves the JIT input shapes.
Changing either count can trigger recompilation.

* A per-row value broadcasts by gathering it at the owners.
* Reducing the child uses a segmented reduction. Reducing parent and
  child together uses a single reduction over the flat entries.
* `sequence_pick` adds the row start to one valid `&t` per row.
  The caller must supply in-range coordinates. This excludes empty rows.
* A result retaining the child stays flat and uses the same layout.

### Specializing a generic function

In [graph_rows](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy), `neighbors` works with a fixed
number of incoming edges or one count per vertex. When those counts vary,
attach them to the input. The same layout covers both edge fields.

```python
from tensy.tojax import load_files, PackedTensor
import jax.numpy as jnp

ns = load_files(["examples/stdlib.tensy", "examples/graph_rows.tensy"])
vertices = jnp.array([[1.], [2.], [4.]])
sources = PackedTensor(jnp.array([1, 2, 0]), dict(v=3, e=[2, 0, 1]), dict(e="v"))
graph = ns["make_graph"](vertices, sources, jnp.ones(3))
ns["neighbors"](graph)  # [[6.], [0.], [1.]]
```

The source coordinates and weights share `[v e]` in the signature. One
packed argument supplies the layout for both. The resulting graph carries
the lengths through the record. Reducing `e` leaves dense vertex features.

For a single dependent index the loader also accepts the shortcut
`rows = {"e": ns["pack_rows"]([2, 0, 1])}` with
`ns["neighbors"](graph.values, _rows=rows)`. Every input leaf carrying
`e` must also carry its parent. Both edge fields have indices `[v e]`, so
the only candidate is `v`. An input `x[v e d]` alone leaves both `v` and
`d` possible, even if the row count happens to match only one dimension.
Use a packed tensor to identify the parent in that case.

Use the same named rows with `gat_rows(x, sr, w, a1, a2, _rows=rows)`.
The compiler inlines softmax into a segmented maximum and sum. An empty
vertex contributes zero. The explicitly packed `gcn_rows` takes the bare
pair `rows["e"]` and retains its self-loop.

## Packing a dependency DAG

In the [diamond](https://github.com/colemanbroad/tensy/blob/4855703c/examples/diamond.tensy), `b` and `c` both depend on
`a`. The length of `d` varies over `[a b c]`. Both `abcd` and `acbd`
are legal loop orders. At each `a`, both branches cover the full product
of the local `b` and `c` ranges.

```tensy
diamond_left(x[a b c d]) = sum{(c d)} x
diamond_right(x[a b c d]) = sum{(b d)} x
```

The same call accepts a dense array or a packed tensor. For packed
data, specify direct parents once on the input. The loader adds ancestors,
checks each reduction and caches kernels by dependency graph. Here `d`
inherits `a` through both `b` and `c`.

Supply scalar root sizes and a flat length vector for each other index.
To determine the order of any vector, restrict the traversal order to
that vector's axes. For `d` lengths under `abcd`, the first six entries
below describe one 2 × 3 grid, the next six a 3 × 2 grid.

```python
import jax.numpy as jnp
from tensy.tojax import load_files, PackedTensor

ns = load_files(["examples/diamond.tensy"])
parents = dict(b="a", c="a", d=("b", "c"))
lengths = dict(a=2, b=[2, 3], c=[3, 2],
               d=[3, 1, 2, 1, 4, 2, 2, 4, 1, 3, 2, 1])
x = PackedTensor(jnp.arange(26.0), lengths, parents, order="abcd")
left = ns["diamond_left"](x)
right = ns["diamond_right"](x)
print(left.values)   # [15, 63, 93, 82, 72]
print(right.values)  # [9, 37, 32, 93, 154]
print(left.order)    # ('a', 'b')
selected = ns["diamond_pick"](x, [1, 0, 1])
print(selected.lengths["b'"])  # [3, 2, 3]
```

Results retain the surviving dependencies and traversal order. Inputs can
also carry different parts of the graph. For example, each branch below
has its own lengths and shares just `a` with the other branch.

```tensy
diamond_pairs(left[a b], right[a c]) = left * right
```

```python
u = PackedTensor(jnp.array([2., 3., 4.]), dict(a=3, b=[2, 0, 1]), dict(b="a"))
v = PackedTensor(jnp.array([5., 7., 11., 13.]), dict(a=3, c=[1, 1, 2]), dict(c="a"))
pairs = ns["diamond_pairs"](u, v)
print(pairs.values)   # [10, 15, 44, 52]
print(pairs.parents)  # {'b': ('a',), 'c': ('a',)}
```

At the first `a`, both left values multiply 5. At the second, the left
row is empty. At the third, 4 multiplies both 11 and 13. Each row has
`b * c` products, even when the two lengths happen to match.

Shared names must have the same ancestors and lengths. The loader finds
one traversal whose restriction to every input preserves that input's
order. Here `abc` works. Storing `b` before `c` leaves them independent.
If no such order exists, the call reports the conflicting order constraints.
Ordinary array arguments follow the combined traversal on the axes they
share. Repeated calls with the same packings reuse the combined layout.

The loader prepares layouts on the host and JITs the numerical kernel.
`x.with_values(new_values)` reuses the lengths and cached layouts. Supply
a new tensor when lengths change. Selections rebuild layouts for each
call because pick values may change. For autodiff, differentiate the
values.

```python
import jax

def loss(v):
    return ns["diamond_left"](x.with_values(v)).values.sum()

gradient = jax.grad(loss)(x.values)
```

Selectors that determine output sizes must be concrete on the host.

For explicit control of JIT and layout preparation, use
`fn = ns["diamond_left"].specialize(parents)` and
`fn(x.values, _layout=fn.pack(lengths, x.order))`. Standalone source
from `translate_files` uses the layouts declared in Tensy.

The same input buffer works for both reductions. Changing the order to
`acbd` requires reordering the `d` lengths and the corresponding blocks
of `x` together. With no order specified, `PackedTensor` sorts by ancestor
count, breaking ties by name. Use explicit
order for stored data. Index names with multiple characters need a
sequence such as `("batch", "row", "column")`.

Each closed set of graph indices occupies one flat array dimension.
Dense dimensions outside the graph stay separate. A projection maps each
flat position in a larger space to its position in a smaller one.
Reduction uses these positions as segment IDs. Broadcasting uses the same
IDs as gather indices. In `diamond_mix`, the two maps from cells to rows
and columns are each reused in both directions. Empty groups contribute
zero to sums.

Layout preparation builds prefix offsets and owners on the host. Only the
requested projection arrays, coordinate or length reads, and static shape
information go to JAX. Rebuild the layout when lengths change. Reusing a
layout across different data with identical lengths avoids this cost.

The experimental JAX path handles straight-line computations, including
nested reductions, broadcasting and contractions. The Go StableHLO emitter
still rejects ragged data. See [measurements](https://github.com/colemanbroad/tensy/blob/4855703c/bench/DEPENDENT_INDICES.md#diamond-traversals).

## Packed substitution

A pick can determine how much storage a result needs. In the JAX prototype
the caller supplies such a selector once, to the layout builder. The
kernel takes the remaining parameters and the prepared layout.

```python
ns = load_files(["examples/dependent.tensy"])
layout = ns["pack_selected_rows"](dict(b=3, t=[2, 0, 3], s=4), pick=[2, 0, 2, 1])
x = jnp.arange(5.0)[:, None]
y = jax.jit(ns["selected_rows"])(x, _layout=layout)
print(layout["lengths"]["t'"])  # [3 2 3 0]
print(y[:, 0])                  # [2. 3. 4. 0. 1. 2. 3. 4.]
```

For `selected_last_direct`, pass `pick` as a regular argument and supply
`_rows=pack_rows(lengths)`. New pick values of the same shape reuse both
the layout and the compiled function. See the [gather order measurements](https://github.com/colemanbroad/tensy/blob/4855703c/bench/DEPENDENT_INDICES.md#gather-order).

The same substitution acts on lengths, data and index-valued elements.
In `selected_last`, `last[b=pick]` copies local coordinates unchanged.
The subsequent `rows[t'=ends]` adds the selected row starts inside JIT,
so `last` can change without rebuilding the layout. Host picks are checked
against local bounds. Device lookups require valid coordinates from the caller.

```tensy
diamond_pick(x[a b c d], pick : [s]&a)
    x[a=pick]{b'=b c'=c d'=d}

diamond_branch(x[a b c d], pick : [a]&b)
    x[b=pick]{d'=d}
```

For the first function, supply lengths for `a b c d s`. The builder
selects `b'` and `c'` over `s`, then `d'` over `s b' c'`. For the second,
supply `a b c d`. The original `c` survives and `d'` has axes `a c`.
The optional order covers only supplied axes. Derived axes follow in
selection order, parents first, breaking ties by rename order. Both
`abcds` and `acbds` therefore produce the same `s b' c' d'` traversal.

For each output tuple the builder substitutes the pick, restores source
axis names and computes a flat source position. Matching inner axes let
it shift a whole block by one displacement. JAX receives one int32 gather
map per distinct selection and space pair. Rebuild it when picks or
lengths change. Different packed sizes may trigger recompilation.

Each layout-changing gather selects one axis in the entry point. Device
gathers support one local coordinate per complete parent tuple on a leaf
with no extra packed axes.

## Computed selectors

The [pyramid example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/pyramid.tensy) represents the spatial and
channel extents of encoder skips as ordinary tensors. Each level stores
`p * c` values. We can visit those levels in decoder order.

```tensy
p c : [l]int

decoder_skips(x[l p c])
    pick = for l. |l| - 1 - l
    x[l=pick]{p'=p c'=c}
```

When selecting a single level, we can give the new axes names in the
result type. Each anonymous position must get a fresh name. Named axes
keep their positions and identities.

```tensy
bottleneck(x[l p c]) → [p' c']
    x[l=l - 1]
```

A local can also carry anonymous axes into a fixed-rank call. For example,
these two rows may have different lengths. Each call binds its own `a`.

```tensy
total(x[a]) = sum{a} x
diff(x[b t])
    t : [b]int
    first = x[b=0]
    total(first) - total(x[b=1])
```

Anonymous inference covers a single scalar `int` selector and axes
whose only parent is the selected index. Index-valued elements require
a named selection such as `t' = t[b=pick]` or an explicit rename.

For `decoder_skips`, the compiler follows the assignments used by the selector and emits
them as a separate JAX function. Here it reads only the level count and
coordinates. The caller can prepare the gather once per pyramid layout
and reuse it across batches. The same approach works for picks computed
from length vectors. The original spatial and channel extents stay in
scope alongside the reversed ones.

```python
ns = {}
exec(translate_files(["examples/pyramid.tensy"]), ns)
sizes = dict(l=3, p=[4, 2, 1], c=[1, 2, 3])
layout = ns["pack_decoder_skips"](sizes)
x = jnp.arange(11.0)
y = jax.jit(ns["decoder_skips"])(x, _layout=layout)
# y contains levels 2, 1, 0 with 3, 4, 4 values respectively.
```

If the pick depends on activations, preparation becomes part of every
forward pass. This experiment routes each nonpositive level to level zero.

```tensy
route_levels(x[l p c])
    score = sum{(p c)} x
    pick = l if score > 0 else 0
    x[l=pick]{p'=p c'=c}
```

```python
y, extents = ns["run_route_levels"](x - 7, _lengths=sizes)
# Picks [0, 0, 2] give p' = [4, 4, 1] and c' = [1, 1, 3].
```

The wrapper runs the compiled selector, synchronizes its coordinates to
the host, checks local bounds, builds the layout and calls the compiled
gather. Both stages share prefix tables during preparation. The wrapper
itself runs outside JIT. To differentiate the gather at fixed discrete
choices, prepare with `pack_route_levels(sizes, x=x)` and differentiate
`route_levels(x, _layout=layout)`. Refresh the layout when the input changes.

The prototype handles straight-line integer selectors over input axes.
Successive picks can select previous results, but computing a new pick
from a previously selected layout requires additional staging. Simultaneous
substitutions, general renames and general ragged loops remain open.
The next examples construct the pyramid and consume it in a reverse fold.

## Scanning a pyramid

The [encoder](https://github.com/colemanbroad/tensy/blob/4855703c/examples/encoder.tensy) constructs a pyramid of post-step
states. The seed is available separately as `x`. Each step pools adjacent
pairs, drops any unpaired position, and projects the channels.

```tensy
pool_project(x[b p c], w[c c']) → [b p' c']
    maxpool{p → p'}(x) *c w

encoder(x[b p0 c0], w[l cin cout]) → [l b p c]
    cin cout : [l]int
    scan l with state = x
        pool_project(state, w{c=cin c'=cout})
```

Read the three declarations in order.

| Seed | Step input | Step output | History |
| --- | --- | --- | --- |
| `b` | `b` | `b` | shared batch |
| `p0` | `p` | `p'` | `p : [l]int` |
| `c0` | `c` | `c'` | `c : [l]int` |

Each step takes the previous output as its input. Hover over `state`
inside the call to see `[b p c]float` with scalar lengths. The matrix
at this level must accept `c` input channels. The result signature uses
`p` and `c` for the vectors of post-step lengths. Go to definition
on either name to find the seed at `state = x`.

The checker infers this correspondence for a single carry passed once
as a direct argument to a single step call. The seed must be a parameter
or a named result of a call with a declared return type. The seed, carry
parameter and declared result must have the same fixed rank. A shared
name must stay in its position. Each changing position needs a fresh
input name distinct from both the seed and output names. Primes have
no special meaning here. Ordinary calls still match axes by name.

For other cases, write the mapping explicitly. For example,
`state = x{p=p0 c=c0}` with `pool_project{→ b p c}(...)` gives the same
result here. A seed rename alone can also initialize a dense scan.
The step must preserve the carry's element type.

```python
ns = {}
exec(translate_files(["examples/stdlib.tensy", "examples/encoder.tensy",
                      "examples/pyramid.tensy"]), ns)
x = jnp.ones((2, 17, 2))
weights = tuple(jnp.ones((n, 2*n)) for n in (2, 4, 8))
flat, sizes = jax.jit(ns["encoder"])(x, weights)
# p = [8, 4, 2], c = [4, 8, 16], flat.shape = (96, 2)
layout = ns["pack_decoder_skips"](sizes)
skips = jax.vmap(lambda col: ns["decoder_skips"](col, _layout=layout),
                 in_axes=1, out_axes=1)(flat)
```

At the Python boundary a tuple of dense weight slices exposes the shapes
to JAX tracing. The compiler unrolls one dense step per slice and packs
the results in level order, flattening the varying axes in return order.
The batch stays dense. The lengths and flat data feed the earlier decoder
traversal without padding. Changing the weights' shapes or the number of
levels can trigger recompilation.

The prototype handles a terminal scan driven by input slices and a
single tensor carry. It does not handle a data-dependent step count,
general nested scans, or record-valued scan outputs. The Go checker
understands the step scope. Execution is currently limited to the JAX backend.

## Paired weights at each level

[The convolutional U-Net](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet_levels.tensy) uses the same blocks as
[the unrolled model](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet.tensy). Compile both with `stdlib.tensy`.

```tensy
type StageW
    down : DConvW
    up   : UnetUpW

type PyramidW
    inc    : DConvW
    stages : [l]StageW
    wo     : [c' k]float
    bo     : [k]float
```

One stage pairs a pooling block with the upsampling block that returns
to its input grid. An exclusive scan saves the state **entering** each
stage. The final carry is the bottleneck. The reverse fold reads both
the skip and the weights at the current coordinate.

```tensy
unet_pool(x[b p c], w : DConvW) → [b p' c"]
    pooled = maxpool{p → p'}(x)
    dconv{b p' c}(pooled, w)

unet_expand(x[b p1 c1], skip[b p c], w : UnetUpW) → [b p c"]
    assert 2 * p1 == p
    fine = upconv{p1 c1 r c' → p c'}(x, w.wt{c1=c}, w.bt)
    both = concat{c c' → c0}(skip, fine)
    dconv{b p c0}(both, w.k)

unet_head(x[b p c], w[c' k], bias[k]) → [b p k] = x{c'=c} *c' w + bias

unet_levels(x[b p0 c0], w : PyramidW) → [b p' k]float
    assert l > 0
    assert p0 > 0
    assert p0 % (2^l) == 0
    first = dconv{b p0 c0}(x, w.inc)
    skips, bottom = scan l exclusive with state = first
        unet_pool(state, w.stages.down)
    out = for l in reverse with state = bottom
        unet_expand(state, skips, w.stages.up)
    unet_head(out, w.wo, w.bo)
```

For two steps from `x0` through `x1` to `x2`, a regular scan returns
`[x1, x2]`. An exclusive scan returns `([x0, x1], x2)`. With zero steps it
returns an empty history and the seed. Both forms execute the same step
function. This U-Net requires at least one stage.

Hovering on the assignment shows `skips : [l b p c]float` with
`p : [l]int` and `c : [l]int`. At the call to `unet_expand` the skip is
`[b p c]float` with scalar lengths. The coarse state has its own spatial
and channel lengths, named `p1` and `c1` by the first parameter of
`unet_expand`. The assertion checks that doubling the coarse width
reaches the skip grid before concatenation.

The head gives the final carry local names and explicitly aligns its
channels with the output weights. The result uses a fresh `p'` because
the checker does not prove equality with `p0` across the loops. The JAX
backend differentiates through both loops. Source-to-source AD does not
yet support exclusive scans or reverse folds.

Pass `stages` as a tuple of dictionaries ordered from fine to coarse.
Each block has its own field indices. For example, `down.ga` must match
the output width of `down.wa` in that block, even when the next stage
uses a different width. JAX checks these shapes while tracing. The
intermediate pyramid stays in slices, so no padded stack is needed.

The model requires at least one stage and a positive input width divisible
by `2^l` so every upsampled grid matches its skip. Run
`python bench/unet_levels.py` with JAX installed to compare forward values,
input gradients and every weight gradient against the four-stage model.

## Consuming a pyramid in a reverse fold

[The minimal U-Net](https://github.com/colemanbroad/tensy/blob/4855703c/examples/decoder.tensy) uses tensors directly.
The scan and the fold traverse the same level axis. At each step
`skips` and `up` select their local slices, including at level zero.

```tensy
# Double the coarse grid. At an odd right edge only the skip contributes.
decoder_step(x[b p1 c1], skip[b p c], w[join proj]) → [b p proj]
    assert p1 > 0
    assert p1 == p // 2
    up[p] = x[p1=p // 2] if p < 2 * p1 else 0
    both = concat{c c1 → join}(skip, up)
    both *join w

# Both weight sequences run from fine to coarse. Consume up in reverse.
mini_unet(x[b p0 c0], down[l cin cout], up[l join proj]) → [b p' out]
    cin cout join proj : [l]int
    assert l > 0
    skips, bottom = scan l exclusive with state = x
        pool_project(state, down{c=cin c'=cout})
    for l in reverse with state = bottom
        decoder_step(state, skips, up)
```

The history has shape `[l b p c]`. The final carry has no level axis,
so its varying dimensions receive fresh identities. The batch index
`b` stays shared. The fixed-rank parameter of `decoder_step` supplies
the local names `p1` and `c1` for the two anonymous dimensions. The
current skip supplies `p` and the current weight matrix supplies `proj`.
These per-level dimensions become the next carry's anonymous dimensions.

The output grid has the input width because the finest skip is the
seed. The checker does not prove this equality across the two loops,
so the return type gives the spatial dimension a fresh name `p'`.

The skip supplies the output grid. Each coarse position contributes to
two adjacent positions on that grid. If pooling dropped an odd rightmost
position, its coarse contribution is zero and its skip channels still
participate in the projection. A competing convention would repeat the
last coarse position there. The example makes the choice explicit.

```python
import jax
import jax.numpy as jnp
from tensy.tojax import translate_files

ns = {}
exec(translate_files(["examples/stdlib.tensy", "examples/encoder.tensy",
                      "examples/decoder.tensy"]), ns)
x = jnp.ones((2, 17, 2))
down = (jnp.ones((2, 4)), jnp.ones((4, 8)))
up = (jnp.ones((6, 2)), jnp.ones((12, 4)))
y = jax.jit(ns["mini_unet"])(x, down, up)
assert y.shape == (2, 17, 2)
```

Widths go from 17 to 8 to 4, then back through 8 to 17. The first
decoder step joins four skip channels to eight coarse channels. The
last joins two input channels to four coarse channels. A different
number of columns in `up[0]` changes the output channel count.

The generated JAX code keeps the intermediate scan as a tuple of dense
slices during tracing. The fold chooses individual slices using Python
integers derived from the level count. JAX compiles the whole function
in one trace, including the final input skip. A standalone encoder call
still returns the packed buffer and lengths.

This lowering supports a single level axis, one carry and a depth
known at trace time. The depth must be positive and the bottleneck nonempty.
The checkers validate the logical axes. JAX checks the concrete spatial
relation and channel sizes at trace time. The example uses nearest-neighbor
expansion and linear projections. The [record version](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet_levels.tensy)
also includes learned transposed convolutions and double convolution blocks.
