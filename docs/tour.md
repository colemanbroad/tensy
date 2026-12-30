# A short tour of Tensy

A table of distances and a table of attention scores pose the same
question. Which entries should we compare in pairs, and which should we
match? Start with the distances between three points.

To run this example, [install Tensy](../README.md#try-it), start
`tensy repl`, open [localhost:8787](http://localhost:8787) and choose
**Pairwise Distances**.

```tensy
triangle() = [i d: [0, 0], [3, 0], [0, 4]]

distances(x[i d])
    y = x{i → j}
    sqrt(for i j: sum{d} (x - y)^2)
```

```text
      C (0,4)              A  B  C
      |\                A  0  3  4
    4 | \ 5             B  3  0  5
      |  \              C  4  5  0
(0,0) A---B (3,0)
        3
```

In `[i d: …]`, `i` identifies a point and `d` identifies a coordinate.
Here `x.i` is 3 and `x.d` is 2. Renaming `i` to `j` in `y = x{i → j}`
lets us choose the two points independently while matching their
coordinates along `d`.

| Expression | Axes | Meaning |
| --- | --- | --- |
| `x` | `[i d]` | Coordinates of the first point |
| `y` | `[j d]` | Coordinates of the second point |
| `for i j: (x - y)^2` | `[i j d]` | Squared differences for each pair and coordinate |
| `for i j: sum{d} (x - y)^2` | `[i j]` | Squared Euclidean distances |

For the pair B and C, the difference is `(3, 0) - (0, 4) = (3, -4)`.
The sum of squares is 25, so the distance is 5. The shared axis `d`
ensures we subtract horizontal coordinates from horizontal coordinates
and vertical coordinates from vertical coordinates.

## Matching and pairing

Remove `for i j:` from `distances`. The subtraction now has an axis
unique to each operand. Tensy reports the two axes involved.

```text
this combines [i] with [j], so neither side has every index. To pair all positions, write `for i j:` in front
```

For an elementwise operation, one operand must contain all the axes of
the other. Replacing `y = x{i → j}` with `y = x` satisfies this rule.
With the `for` still removed, the calculation now pairs each point with
itself. The result is a vector of three zeros.

Restore the original program and substitute `for i j: sum{d} abs(x - y)`
for the last line. This changes the distance metric while preserving
the pairs. The Manhattan distance from B to C is 7, and the other two
side lengths remain 3 and 4.

## Selecting pairs by position

A graph specifies which pairs matter. If there are a million points,
a dense table contains a trillion entries. An edge list lets us compute
one distance per edge. For the triangle, keep just AB and AC.

```tensy
edge_lengths(x[i d], a : [e]&i, b : [e]&i) = sqrt(sum{d} (x[i=a] - x[i=b])^2)

sides() = edge_lengths(triangle(), [e: 0, 0], [e: 1, 2])
```

Each entry of `a` and `b` has type `&i`, a position along `i`.
The lookup `x[i=a]` replaces the point axis with the edge axis, giving
coordinates `[e d]`. The second lookup has the same axes, so subtraction
pairs the endpoints of each edge. The reduction removes `d`.

Choose `sides` as the entry function in the REPL. Its two entries are
3 and 4. [Graph networks](../examples/graph.tensy) use the same lookup
to gather features from the source vertex of each edge.

## From distances to attention

[Scaled dot-product attention](../examples/stdlib.tensy) also compares every
pair. This time we want a similarity score between each query and each key `s`.

```tensy
attn(q[d ...], k[(s) d ...], v[(s) e ...]) = softmax{s}(q *d k / sqrt(q.d)) *s v
```

Read `q *d k` as **multiply and sum over `d`**. A product like this pairs up
the indices that are left, so it needs no `for`. Dividing by the square root of
the length `q.d` gives a scaled score for each pair. Softmax turns the scores of
each query into weights over `s`, and the last product uses those weights to
average the value vectors.

The `...` lets other indices pass through, such as the positions of the queries,
the batch and the heads. The parentheses in `(s)` let a caller fill in several
indices at once. `attn{d (h' w') d}` attends over all pixels of an image.

In [GPT-2](../examples/gpt2.tensy), the rename `{pos → pos'}` plays the
same role as `{i → j}` in the triangle. Each token can serve as a
query at `pos` or a key at `pos'`. The mask `pos' ≤ pos` lets a query
attend to the current and preceding tokens.

## Gradients

`grad{w}(f)(args)` is the gradient of `f` for its parameter `w`. The function
must return a single number.

```tensy
fit(w[d], x[i d], y[i]) = mean{i} (x *d w - y)^2

descend(w[d], x[i d], y[i])
    fold step < 100 with w = w: w - 0.1 * grad{w}(fit)(w, x, y)
```

In `fit`, summing over features leaves one prediction per example.
The mean over examples gives a scalar. Its gradient with respect to
`w[d]` has axis `d`, so each update has the same shape as the weights.

`fold` carries the updated weights from one step to the next and returns
the final weights. Replacing `fold` with `scan` retains all 100 updates
along a new axis `step`. The [spiral classifier](../examples/spiral.tensy)
uses that history to show how a decision boundary changes during training.

## Inspecting a model

The language server displays a tensor’s axes and their descriptions from
the file’s `index` block. In [GPT-2](../examples/gpt2.tensy), hover over
`z` in `mha` to see which axes the projection introduced. Setup instructions
are available for [VS Code](../vscode/README.md) and
[Helix](../tree-sitter-tensy/README.md). The command line can also show
the inferred signatures and check every example.

```sh
tensy shapes examples/*.tensy
tensy check examples/*.tensy
```

In [U-Net](../examples/unet.tensy), compare `x1` and `x2`. Both have
axes `[b p c]`, but pooling halves the length of `p` and the next block
changes the channel count. Look for the assertion in `up` that connects
two resolutions. The [checking guide](../README.md#shape-checking-and-assertions)
explains how these local requirements become constraints on the input.
