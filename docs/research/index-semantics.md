# Index semantics

> **This describes features that Tensy no longer has.** Ragged indices, index
> groups as coordinates and packed execution were removed in favor of one
> smaller language. See [the language](../grammar.md). The text is kept as a
> starting point for studying ragged data through examples. Its programs run
> at commit [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c).

## What an index tells you

In `p : Spatial = 32`, the name `p` controls alignment. The integer
value 32 gives the length. The nominal type `Spatial` tells the checker
which operations and arguments are compatible.

```tensy
type Spatial int
p : Spatial = 32
q : Spatial = 16
```

An expression combining `x[p]` and `y[q]` ranges over 512 pairs. A gather
`for q. x[p=q]` uses 16 coordinates. The reverse gather `for p. y[q=p]` needs a bounds
guard for the last 16 coordinates. A domain match alone proves neither
gather safe. Likewise, a value of type `&p` carries a bound for `p`.

A named index must occur at most once in any one tensor. Given `x[i j]`,
`x{i=j}` is an error. Use `for i. x[j=i]` for a diagonal when the bounds permit it.
For a function like `keep(x[i ...]) = x`, calling `keep{t → b}(a)` on
`a[b t]` is also an error. The caller's `b` survives the call.

## Local reads

An integer parameter can supply an index length directly. For example,
`ramp(k : int) = for k. k` returns `[k]int`. Calling `ramp(3)` gives
`[0 1 2]`. Inside the loop, `k` is the coordinate and `|k|` is 3.
In [the window example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/patches.tensy), `for p k.` binds both
coordinates and `q = p + k - |k| // 2` computes one source position.
A length that determines a dense shape must be known when compiling that shape.

A value read selects every coordinate supplied by its enclosing iteration.
This applies equally to a tensor of data and a tensor of lengths.

```tensy
i : [b]int
adjust(x : float, k : int, n : int) = x + n - k
step(x[b i]) = for i. adjust(x, i, |i|)
```

The scalar function receives one element, its zero-based position and its
row length. With lengths `[2 0 3]`, the last row visits `i = 0, 1, 2` with
`|i| = 3` throughout. The empty row has no visits. The result has axes
`[b i]` because `x` and `i` both need a row. Reading a tensor in the loop
selects its row `b` for us.

The name `b` is a separate matter. Only `i` is bound here, so a bare `b`
could mean the row number or the number of rows. Both checkers reject it.
Bind `b` as well, then read `b` for the row and `|b|` for the length.

```tensy
i : [b]int
row_ids(x[b i]) = for b i. b
row_count(x[b i]) = for b i. |b|
```

For lengths `[2 0 3]` these give `[[0 0] [] [2 2 2]]` and
`[[3 3] [] [3 3 3]]`. The same rule covers the operand of a reduction,
so write `for b. sum{i} (x * b)` to weight each row by its number.

| Scope | Shape of a read of `x` | Shape of the length expression |
| --- | --- | --- |
| Outside | `[b i]float` | `[b]int` |
| `for b.` | `[i]float` | `int` |
| `for b i.` or `for i.` | `float` | `int` |

The last row holds for `x` and `i`. A bare `b` still needs `for b i.`.

Only the selected axes disappear locally. For example, given `i : [a b]int`,
bare `i` inside `for a.` is the current row of type `[b]int`. Inside
`for a b.`, it is the scalar length for that pair. In both scopes
`|i|` is an error. Only when a coordinate named `i` shadows the length,
as in `for i.`, do we write `|i|` to recover that local length.
The dependency graph still governs which axes can survive a reduction.

Explicit axis operations can address the original tensor. For example,
`x[i=0]` selects the first element of the current row. In
`sum{e} softmax{e}(sc) * z`, the callee consumes the named `e` axis before
the reduction sums its output. Remaining free axes still require `...`.

In an ordered `for l with` or `scan l with` step, reading `p.bl` with an
outer `l` axis selects `p.bl[l=l]`. The initial carry is evaluated before
the step binds `l`. An explicit selector can still read another layer.
`for l in reverse with` changes the visit order. The same local read
selects the last layer first, then each earlier layer through zero.

The checkers expose local shapes to the editor. Parallel lowering retains
the full shapes for vectorized execution. Ordered steps use the same
gather operations as explicit indexing. Packed row and DAG execution
remain specific to the JAX backend.

## Naming successive extents

When an operation changes the size of the same logical dimension, use
`p`, `p'`, then `p"`. For longer sequences use `p0`, `p1`, `p2` and so on.
This is a convention for readers. Each spelling names a distinct index.
A prime alone implies no relationship between extents.

## One length per binding

Tensors in the same scope that share a visible index must align on it.
For a dependent index, they must agree on its length at every parent
coordinate. For example, two tensors with `[v e]` can both have row
lengths `[2 0 1]`. A second tensor with lengths `[1 0 2]` cannot share
that `e`, even though both contain three elements.

Only a missing index broadcasts. If `x[p]` has three elements and `y[q]`
has one, `x + y` has shape `[p q]`. Both `x + y{p=q}` and `x *p y{p=q}`
are errors. Naming the renamed tensor first makes no difference.

Ordinary assignments bind values in the same scope. For example, both size
expressions in this function remain meaningful after pooling.

```tensy
sizes(x[p])
    y = maxpool{p → p'}(x)
    (p, p')
```

For seven input elements, the result is `(7, 3)`. Writing
`y = maxpool{p → p}(x)` here would give `p` two extents. The same conflict
arises inside a larger expression such as `x + maxpool{p → p}(x)`.
An extent-preserving call like `softmax{p → p}(x)` is valid.

A function result or the result of one unrolled tuple step crosses a
scope boundary. Only the final expression can transfer a new binding
under the old name. The inputs are evaluated in the enclosing scope.

```tensy
down(x[p ...]) = maxpool{p → p}(x)

two_scales(x[p])
    y = down{p → p'}(x)
    x + y
```

Here the two occurrences of `p` in `down` refer to the input and output
respectively. The caller chooses `p'` for the output, so the last line
ranges over all pairs of coordinates. Inside a tuple fold each step
receives the previous step's result. Captured inputs retain their original
shapes. See [U-Net](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet.tensy) for a way to keep several
resolutions in scope by giving each level a record of its own.

The checkers track dependencies from size arithmetic through function
results and ordered tuples. They do not prove arbitrary arithmetic
equalities. For example, use `o = i` to express an exact copy.
When concrete sizes are available, generated JAX code checks tensor
bindings during tracing and StableHLO checks them during specialization.

## Broadcasting across a function boundary

1. Bind each parameter's explicit indices. The remaining indices are
   permitted on parameters marked with `...`.
2. Take the union of the remaining indices across arguments. Shared names
   align and require compatible domains and equal extents. Distinct names
   vary independently.
3. Evaluate the body once per coordinate of that union, reusing arguments
   that lack a particular index. This describes the result, independent of
   how the compiler schedules the computation.
4. Attach those indices to each returned value. Apply output renames to
   the body's explicit indices only. Check each result for collisions.

For example, `log_normal{d}(data, mu, variance)` in
[the GMM example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/gmm.tensy) takes `[n d]`, `[k d]`, and `[k d]`.
Its result has one value per `[n k]`. Both parameter tensors use the same
component. Binary arithmetic follows this rule with two `[...]` operands.

### Renaming an axis that is also a reference target

In `[a b]&a`, the first `a` indexes rows. The second names the index
that each entry points into. An output rename changes only the row axis.

```tensy
identity(x : [i j]&i) = x
rename_rows(x : [a b]&a) = identity{a b → c b}(x)
```

At the call, `i` binds to `a`, so `&i` becomes `&a`. The result is
`[c b]&a`, just as for `x{c=a}`. For example, renaming the rows of an
adjacency list leaves its entries pointing into the original vertex table.
If `b : [a]int`, renaming only `a` is invalid because `b` still needs
its parent `a`. The reference `&a` doesn't supply that parent.

Both `[a]` and `&a` bind the index `a` in a function parameter. In
`[a b]&a` they share one binding. In `[c b]&a` the function has three
index parameters, `c b a`. A local `a = 7` would redefine an input index
in either case and is an error.

```tensy
keep(x : [c b]&t) = x
forward(x : [a b]&a) = keep(x{c=a})
```

Here `keep` infers `t` from the argument's `&a`, so `forward` returns
`[c b]&a`. All arguments referring to `t` must agree on its target.
If the body reads the length `t`, the caller must supply it, for example
through an input with an `[a]` axis. The references themselves can skip
any number of rows, including the last one.

**Open question.** Do we also need an explicit way to rename a binding
throughout a type, including reference targets and dependencies? In the
dense example this would give `[c b]&c`.

## Proposal for records

Treat a record as one value at each outer coordinate. The field declarations
describe the contents of one value. This keeps heterogeneous parameters
usable as a single argument to an optimizer.

```tensy
type Linear
    weight : [i o]float
    bias   : [o]float

apply(x[i ...], p : [...]Linear) = x *i p.weight + p.bias
```

| Input | Parameters | Output | Interpretation |
|---|---|---|---|
| `[b i]` | `Linear` | `[b o]` | One model shared across examples |
| `[b i]` | `[b]Linear` | `[b o]` | One model per example |
| `[b i]` | `[e]Linear` | `[b e o]` | Every model evaluated on every example |

Projection already exposes the outer indices. For `p : [e]Linear`,
`p.weight` has indices `[e i o]` and `p.bias` has `[e o]`. Both checkers
reject overlapping names recursively, including unprojected fields
of nested records such as those in [GPT-2](https://github.com/colemanbroad/tensy/blob/4855703c/examples/gpt2.tensy).

### Projection is the test for record algebra

A numeric record is a fixed product of tensors. The outer indices are
exactly the ones a caller can act on without opening the record. A field
name selects a component statically. It never participates in broadcasting.

For a field `f`, doing an outer operation and then projecting agrees
with projecting first and doing the same operation on ordinary tensors.
These equalities hold for `p : [e]Linear`, `a[e]`, and
`ids : [s]&e`.

| Record expression | Numeric tensor expression |
|---|---|
| `p[e=ids].f` | `p.f[e=ids]` |
| `(a * p).f` | `a * p.f` |
| `(sum{e} p).f` | `sum{e} p.f` |
| `(a *e p).f` | `a *e p.f` |
| `(for e. p).f` | `for e. p.f` |

Two `Linear` values can have different internal widths. Adding them
requires corresponding fields to align, just as adding their projections
would. A bias of length one cannot silently expand to match a bias of
length three.

Each record made inside a function has its own hidden lengths. In the
[U-Net](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet.tensy), `x1` and `x2` both have type `[b]UnetLevel`,
and `x1.data + x2.data` is an error because `p` would have two lengths.
Rename one to range over all pairs, as in `x1.data + x2.data{q=p}`.
Both checkers follow lengths through calls. These count as equal.

- A length passed through unchanged. If `up(x2, x1)` returns the
  resolution of `x1`, the result aligns with `x1`.
- The results of two calls to one function with matching input lengths.
- A gradient and the parameter it belongs to.

Fields of different parameters still align by name, so
`add(x : [b]Lev, y : [b]Lev)` can use `x.data + y.data`. The caller must
then supply equal lengths, and `add(x1, x2)` is an error. The checkers
can't compare unrelated inputs, such as the channels of a level and those
of the next weights. JAX compares those sizes when it traces the function.

For example, a weighted sum of models has one weight matrix and
one bias vector. A coefficient indexed by `e` scales the entire model at
that coordinate. An operation on `i` requires opening `p.weight`. An
ordinary reduction keeps the field structure. Combining all fields into
one scalar, as in `gradnorm`, is a separate, explicit operation.

Every projected operation must be valid. If the width of a field varies
with `e`, summing models along `e` would keep that width without its
parent. Reject the whole sum. The caller can still project and sum a
different field with a fixed width. Applying a function that uses several
fields, like `apply`, consumes one whole record at each mapped coordinate.

### A descriptor at every voxel

[The shape descriptor example](https://github.com/colemanbroad/tensy/blob/4855703c/examples/lsd.tensy) returns
`[z y x]Descriptor`. The component index `d` belongs to two fields.

```tensy
type Descriptor
    off va : [d]float
    zy zx yx cnt : float
```

One mask `m[z y x]` scales all six fields with `m * Descriptor(...)`.
For a volume `v`, `v[z=0]` selects a plane and `mean{(z y x)} v`
returns one descriptor. Projecting `v.off` gives `[z y x d]float`.
This changes the previous component-first layout of the two vector fields.

### An executable specification

[The JAX experiment](https://github.com/colemanbroad/tensy/blob/4855703c/bench/record_algebra.py) compares direct operations
with calls lifted over the extra model index.

```tensy
linear(w[i o ...], b[o ...]) = Linear(weight=w, bias=b)
scale(a[...], p : [...]Linear) = a * p

reference(a[e], w[e i o], b[o]) = sum{e} scale(a, linear(w, b))
ensemble(w[e i o], b[o]) = Linear(weight=w, bias=b)
mix(a[e], p : [e]Linear) = a *e p
```

Run `python -B bench/record_algebra.py` with JAX installed. Both model
counts exercise the shared-bias gradient. When `e = o = 2`, coefficients
[1, 2] and bias [1, 2] give [3, 6]. Aligning the coefficients to the
trailing output axis would silently give [2, 8].

### Scope

The dense JAX and StableHLO backends operate on numeric leaves. The
checkers validate parent dependencies through fields. Ordered JAX scans and
folds can consume [one weight record per level](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet_levels.tensy)
with varying field widths. Comparisons require projecting a field
because their boolean results change the element type.

Packed JAX accepts and constructs records with dependent indices on the record or its fields.
In [graph_rows](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy), `a *e msg` sums weighted messages
over each vertex’s incoming edges. An empty row gives a zero score and a
zero vector. The same `aggregate` works for dense rows.

In `incoming`, the gather in `Message(score=1.0, value=x[v=sr])` supplies
the outer indices `[v e]`. The scalar broadcasts to every edge, so the
result holds both the sum of weights and the weighted sum of features.
A score indexed by `[v]` would repeat only within its own row.

In `neighbors(g : [v]Vertex)`, the field `edges : [e]Edge` adds an index.
Thus `g.x` has indices `[v d]`, while `g.edges.src` has type `[v e]&v`.
The [JAX loader](dependent-indices.md#specializing-a-generic-function) infers
`e : [v]int` from the named row input. The feature buffer has one row per
vertex, and each edge buffer has one entry per incoming edge. The two edge
fields share the same row lengths, including zeros. For a
[whole vertex gather](dependent-indices.md#selecting-records), `g[v=pick]`
infers `e' = e[v=pick]` when `e'` is fresh. Project a field before
using a map that requires a single shared layout.

Run `bench/record_algebra.py` to compare values, gradients and timings
with handwritten JAX and to compare nested and flat graph inputs.

- Require every declared field index. Infer the outer indices from the
  union of each field's extras. Reject an outer index that collides with
  any field index. Check this at construction, even for unused fields.
- With `w[e i o]` and `b[o]`, `Linear(weight=w, bias=b)` produces
  `[e]Linear`. Reading its bias returns `[e o]`, with the same bias for
  every model. Storage may stay shared. In reverse mode, sum contributions
  over `e` when computing the gradient of the original bias.
- Fieldwise arithmetic, contractions and numeric reductions must preserve
  every numeric leaf type. Check nested fields in declaration order. A
  boolean mask contributes zero or one when added to a float. Thus
  `x + y.flag` produces a float when `x` is a float and `flag` is a bool.
  Reject `x + y` because that float cannot occupy the boolean field.
  Likewise, `mean` cannot preserve an integer field. Project a field to
  change its type or operate on its internal indices. Construction,
  broadcasting and selection still allow heterogeneous records.
- A function taking `p : Linear` consumes one record. A function taking
  `p : [...]Linear` maps over extra indices. A function taking `p : [e]Linear`
  can explicitly reduce or mix models along `e`.

## U-Net as a family of feature maps

[The executable U-Net](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet.tensy) uses a record for one level.
The outer index `b` is shared. The field indices have meaning inside the
level. The encoder can therefore keep all five skip candidates in scope
with the same outer type, `[b]UnetLevel`.

```tensy
type UnetLevel
    data : [p c]float
```

The decoder upsamples from `p` to `p'`. Rename the skip's spatial axis
to match. Its channels `c"` remain independent of the upsampled channels
`c'` until concatenation produces `c0`.

```tensy
t = upconv(x.data, k.wt, k.bt)
both = concat{c" c' → c0}(skip.data{p'=p c"=c}, t)
```

The field rename at the point of use is important. Projecting two fields
and writing `x.data *p skip.data` still requests alignment along `p`.
Having the same record type does not establish that the levels align.

### Proposed ragged representation

In a pyramid, resolution and channel count depend on the level and
are shared across the batch. [Dependent indices](dependent-indices.md)
explores declaring exactly those dependencies and using an index-valued
skip schedule. It also explains how selecting a level changes the
inner bounds while preserving the original index bindings.

## Shape-changing folds over ordered tuples

The [standard library](https://github.com/colemanbroad/tensy/blob/4855703c/examples/stdlib.tensy) defines pooling once for any
number of spatial indices.

```tensy
maxpool_nd(a[(s) ...])
    for p of s with grid = a
        maxpool{p → p}(grid)

maxpool2d(a[h w ...]) → [h' w' ...] = maxpool_nd{(h w) → (h' w')}(a)
maxpool3d(a[d h w ...]) → [d' h' w' ...] = maxpool_nd{(d h w) → (d' h' w')}(a)
```

The parentheses in `[(s) ...]` let `s` stand for a group. They also let
the body visit its members in order. Each step binds `p` to the next index. In
`maxpool{p → p}`, the input and output use the same name in two successive
values of `grid`. The output carries the new extent into the next step.
The original argument keeps its shape.

For `a[b d h w]` of size `[2 3 5 7]`, the 3D call proceeds as follows.

| Step | Spatial extents | Batch size |
|---|---|---|
| Initial grid | 3 × 5 × 7 | 2 |
| Pool along d | 1 × 5 × 7 | 2 |
| Pool along h | 1 × 2 × 7 | 2 |
| Pool along w | 1 × 2 × 3 | 2 |

Each pass drops its own incomplete window. The output names `(d' h' w')`
correspond positionally to `(d h w)`. When an output tuple is supplied,
it must have the same number of names as the input tuple. Use fresh names
when working with the original and pooled grids in the same expression.

The compiler unrolls the fold at a Tensy call site where the tuple is
known. For a host entry point, use a wrapper with explicit spatial indices,
such as `maxpool3d`. Extra indices like `b` pass through independently.
The checker checks a representative step. The backends use the concrete
shape after each step. Runtime `for` and `scan` lowered to a single JAX loop require
fixed carry shapes. The experimental [level scan](dependent-indices.md#scanning-a-pyramid)
unrolls a statically known sequence of differently sized slices. A tuple fold cannot use `scan`, since differently sized intermediate
grids would not stack into a rectangular tensor.

To pool a linear sequence of pixels instead, explicitly ravel the spatial
indices and use the 1D operation. On a 5 × 7 grid that produces 17 values,
while `maxpool2d` produces a 2 × 3 grid.
