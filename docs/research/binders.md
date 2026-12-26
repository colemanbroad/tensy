# When does an extent become a coordinate?

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../grammar.md) for the current rules.

See [the grammar](../grammar.md) for the binding rules.

## A small change with a large effect

```tensy
grid()
    i = 32
    j = 20
    for i j. i^2 - 2 * j + 3

shift(x : [i]int, k : int) = x + k
add_size(x[i]) = x + i
add_ramp(x[i]) = for i. x + i
average(x[i]) = (sum{i} x) / i
moment(x[i]) = sum{i} (x * i)
unit(x[i]) = for i. i / |i|
```

The grid has shape [32, 20]. Its value at (0, 19) is −35. Although
lengths are nonnegative, coordinate subtraction needs signed arithmetic.
In Tensy `2 * j` multiplies and `*j` contracts.

A parameter pattern introduces an extent binding for each index name.
In a value expression, `i` reads its extent. A comprehension or reduction
binds the coordinate for the duration of its body. `|i|` always reads the
extent. A comprehension keeps the bound axes and a reduction removes
them. Other named axes broadcast as usual. Parentheses in `average`
put the division outside the reduction. With today's precedence,
`sum{i} x / i` means `sum{i} (x / i)` and divides by zero at coordinate
zero. This is an argument for writing `(sum{i} x) / |i|` even where the
bars are optional.

The two additions have identical result types. For a length-three
input of zeros they produce [3, 3, 3] and [0, 1, 2]. An old program
using `x + i` would silently change meaning. This is the migration risk
I'd test for first.

## A comprehension determines shape

```tensy
zeros(x[i j]) = for i. 0
count(x[i j]) = sum{i} 1
stripes(x[i j]) = for i j. i
nested(x[i j]) = for i. (for j. j)
transposed(x[i j]) = for j i. i + j
fraction(x[i]) = for k in i. k / i
```

The written axes lead the result. Any additional axes in the body
follow in their usual order. A missing axis repeats a value, even when
there are zero repetitions. The body can already carry a bound axis.
In that case, alignment uses its identity and the output has one copy
of the axis. Two independent bindings of the same length stay distinct.

For a [2, 3] input, `stripes` produces [[0, 0, 0], [1, 1, 1]].
The nested example produces [[0, 1, 2], [0, 1, 2]]. The result of
`transposed` has shape [3, 2]. In `fraction`, `k` is a local coordinate
of `i` and the output axis is still `i`.

## Binding coordinates on the left

```tensy
grid_named()
    i = 32
    j = 20
    y[i j] = i^2 - 2 * j + 3
    y

causal_named(x[pos])
    pos' = pos
    mask[pos pos'] = pos' ≤ pos
    mask

spread_named(x[b t d], bias[b])
    t : [b]int
    y[t] = bias
    y
```

Read `y[i j] = body` as `y = for i j. body`. The coordinate scope
ends at the end of the right-hand side. The next statement sees the
lengths again. In `spread_named`, binding `t` brings along its parent
`b`, so the result has shape `[b t]`. The unused feature axis `d`
doesn't enter the result.

The brackets specify which coordinates to bind. The body can contribute
more axes. For example, when `z[d]` is a vector, `y[i] = z` produces
`[i d]`. Use a return type when the full set of axes is part of the
contract. Only bare names can bind coordinates. A left-hand side such
as `y[i=14]` would suggest a partial update and is rejected.

The existing [Mandelbrot sketch](../../examples/mandel.tensy) uses indexed
definitions with forward reads of previous steps. Those require ordered
evaluation. The compiler rejects those reads and leaves ordered
computation to `scan`. Gathering a previous position of an existing
input, as in `shift[i] = x[i=i-1] if i > 0 else 0`, is parallel.

## Attention

Compare [GPT-2](../../examples/gpt2.tensy) and [attention](../../examples/stdlib.tensy).
The equality of the two lengths is explicit. The names still identify
independent axes. A contraction names an axis, without introducing a
scope over the expression that follows it.

```tensy
causal(x[pos])
    pos' = pos
    for pos pos'. pos' ≤ pos

attention(q[t d], k[s d], v[s e])
    z = q *d k / sqrt(d)
    ex = exp(z - max{s} z)
    a = ex / sum{s} ex
    a *s v
```

The mask was simply `pos' ≤ pos`. In the new model that expression alone
compares two lengths. The comprehension makes the result's two axes
visible. Binder order fixes the query axis first even though the
comparison mentions the key axis first. The return annotation is
unnecessary. The scale factor gets shorter.

## Spatial kernels

```tensy
pool(y[p ...]) → [p' ...]
    p' = p // 2
    r = 2
    for p'. max{r} y[p=2 * p' + r]

cat(x[p ...], y[p' ...]) → [p" ...]
    p" = p + p'
    for p". x[p=p"] if p" < p else y[p'=p" - p]

conv1(x[p c], w[u c c'])
    r = (u - 1) // 2
    for p. sum{(u c)} (0 ≤ p + u - r < |p|) * w * x[p=p + u - r]
```

In `pool`, only the output coordinate needs a comprehension. The maximum
already binds the window coordinate. In `cat`, the threshold and offset
are both the input length. In `conv1`, the guard needs a coordinate and
its extent together. Keep the bars for that case.

There is an important constraint on the implementation. In `for p.`
the gather `x[p=...]` still has access to the entire input. Eagerly
slicing every occurrence of `x` on entry would destroy the neighborhood.
Align the result of the gather with the surrounding axes.

## A minimal U-Net

Compare the [encoder](https://github.com/colemanbroad/tensy/blob/4855703c/examples/encoder.tensy) and
[decoder](https://github.com/colemanbroad/tensy/blob/4855703c/examples/decoder.tensy). The inputs supply the per-level
lengths. The scan computes the lengths of the skips. Here `int`
expresses the type of each length.

```tensy
pool_project(x[b p c], w[c c']) → [b p' c']
    pool{p → p'}(x) *c w

encoder(x[b p0 c0], w[l cin cout]) → [l b p c]
    cin cout : [l]int
    scan l with state = x
        pool_project(state, w{c=cin c'=cout})

# Double the coarse grid. At an odd right edge only the skip contributes.
decoder_step(x[b p1 c1], skip[b p c], w[join proj]) → [b p proj]
    assert p1 > 0
    assert p1 == p // 2
    up[p] = x[p1=p // 2] if p < 2 * p1 else 0
    both = cat{c c1 → join}(skip, up)
    both *join w

# Both weight sequences run from fine to coarse. Consume up in reverse.
mini_unet(x[b p0 c0], down[l cin cout], up[l join proj]) → [b p' out]
    cin cout join proj : [l]int
    assert l > 0
    (skips, bottom) = scan l exclusive with state = x
        pool_project(state, down{c=cin c'=cout})
    for l in reverse with state = bottom
        decoder_step(state, skips, up)
```

The exclusive scan and reverse fold share `l`. The left side of `up[p]`
marks where `p` changes from length to coordinate. Its result has axes
`[p b c1]`. Writing `up[b p c1]` instead puts batch first and also binds
`b` and `c1` as coordinates in the body. The named concatenation accepts
either order.

## Dependent extents and graph aggregation

```tensy
ragged_zeros(x[b t d])
    t : [b]int
    for t. 0

row_count(x[b t d])
    t : [b]int
    sum{t} 1

row_bias(x[b t d], bias[b])
    t : [b]int
    for t. bias

row_ids(x[b t d])
    t : [b]int
    for b t. b

coordinates(x[b t d])
    t : [b]int
    for b t. b + t

row_sum(x[b t d])
    t : [b]int
    sum{t} x

row_mean(x[b t d])
    t : [b]int
    (sum{t} x) / t

row_pick(x[b t d], pos : [b]&t)
    t : [b]int
    x[t=pos]

decoder_skips(x[l p c])
    p c : [l]int
    pick[l] = |l| - 1 - l
    x[l=pick]{p'=p c'=c}

aggregate(x[v], sr : [e]&v, ds : [e]&v)
    for v. sum{e} x[v=sr] * (ds == v)
```

The [row gather](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy) keeps the same reference
type. The shape of the length tensor gives the parents of `t`. A row of
length zero admits no `&t`. The mean also assumes nonempty rows.
For lengths [2, 0, 3], the coordinate example produces [[0, 1], [], [2, 3, 4]].
The reverse traversal of a [pyramid](https://github.com/colemanbroad/tensy/blob/4855703c/examples/pyramid.tensy) needs the
extent and coordinate of the same axis in one expression.

In the [edge-list form](../../examples/graph.tensy),
`v` on the right of `==` needs a binder. In the [row form](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy),
`sum{e} x[v=sr]` already gets its output vertex axis from `sr[v e]`.
That expression needs no change.

### Broadcasting and summation are transposes

A dependent coordinate needs its parents. Binding `t` alone with
`t : [b]int` includes `b` in the result. For lengths [2, 0, 3] and bias
[10, 20, 30], `row_bias` gives [[10, 10], [], [30, 30, 30]].
The middle row has no positions. No padding is needed.

Backpropagating through this broadcast sums the incoming gradients along
`t`. With a unit gradient at every position the result is [2, 0, 3],
exactly `sum{t} 1`. The same rule handles a nonuniform gradient. This
is a property of broadcasting a value independent of the new axis.
A general comprehension can also perform arithmetic and gathers, whose
derivatives still have to be taken.

### Beyond rows

```tensy
cell_counts(x[a b c d])
    b c : [a]int
    d : [a b c]int
    sum{d} 1

cell_fill(x[a b c d])
    b c : [a]int
    d : [a b c]int
    for d. 1
```

In the [diamond](https://github.com/colemanbroad/tensy/blob/4855703c/examples/diamond.tensy), `b` and `c` both depend on
`a`. Binding `d` includes the required parents `a b c`. Summing over
`d` keeps those parents. Both physical traversal orders, `abcd` and
`acbd`, give the same count for each named cell.

## What I would keep

Keep the comprehension for construction. Its most useful property is that
a reader can see which names vary without tracing their declarations.
Keep ordinary assignments for computed lengths, especially `p' = p // 2`.
Keep the identity of an axis tied to its binding. Two lengths of 32
still describe independent axes, and a value of type `&i` still names
one particular target.

For a named intermediate I prefer `mask[i j] = i >= j`. For a direct
return I prefer `for i j. i >= j`. For normalization I find
`for k in i. k / i` easier to read than `for i. i / |i|`. The alias
form costs another name. Both spellings are available.

## What the checks cover

[Python](https://github.com/colemanbroad/tensy/blob/4855703c/tensy/bindings.py) and [Go](https://github.com/colemanbroad/tensy/blob/4855703c/go/syntax/bindings.go)
resolve lexical coordinate bindings. A comprehension lowers to a named
broadcast. A reduction can omit this step when its operand already carries
all the reduced axes. Ordered folds and scans keep their loop syntax.

[The binder tests](https://github.com/colemanbroad/tensy/blob/4855703c/tests/test_binders.py) exercise coordinate scopes,
reductions, folds and scans. See [numeric lengths and references](https://github.com/colemanbroad/tensy/blob/4855703c/docs/dependent-indices.md#numeric-lengths-and-references)
for literal checks and backend support.
