# A short tour of Tensy

[Install Tensy](../README.md#try-it), start `tensy repl`, open
[localhost:8787](http://localhost:8787) and pick **Pairwise Distances**. Each
row of the input is a point on a 3–4–5 triangle.
Let's work out where the nine numbers in the output come from.

```tensy
triangle() → [i d]
    |i| = 3
    |d| = 2
    for i d. 3 * (i == 1 and d == 0) + 4 * (i == 2 and d == 1)

distances(x[i d])
    y = x{i → j}
    sqrt(for i j. sum{d} (x - y)^2)
```

```text
      C (0,4)              A  B  C
      |\                A  0  3  4
    4 | \ 5             B  3  0  5
      |  \              C  4  5  0
(0,0) A---B (3,0)
        3
```

`triangle` builds the points. `|i| = 3` sets the length of `i`. Inside
`for i d.`, the names `i` and `d` are positions, and a condition counts as
1 or 0.

In `x[i d]`, `i` picks a point and `d` picks a coordinate. **`x{i → j}`** is the
same tensor with `i` called `j`. Now `i` and `j` vary independently, while the
shared `d` keeps the coordinates lined up.

Take row B, column C. Subtracting `(0, 4)` from `(3, 0)` gives
`(3, -4)`. Square those differences, sum over `d`, and take the square
root to get **5**. `for i j.` does this for every pair.

## Predict the shape

In `distances`, **delete `for i j.`** Before you look at the message, make a
prediction. NumPy would stretch both sides. What will Tensy do?

<details>
<summary>Check your prediction</summary>

It refuses.

```text
this combines [i] with [j], so neither side has every index. To pair all positions, write `for i j.` in front
```

Inside `sum{d}`, `x` still has `i` and `y` still has `j`. When one side has
every index of the other, the smaller one repeats. When neither does, you have
to say that you want all pairs.

Now **change `y = x{i → j}` to `y = x`** as well, and leave `for i j.` out. Both
sides have `i`, so each point is paired only with itself, and you get three
zeros.

For a third experiment, restore the program and change the last line to
`for i j. sum{d} abs(x - y)`. If you can only walk horizontally and vertically,
the trip from B to C takes 7 units. The other two sides stay the same.

</details>

## What if you only care about neighbors?

Imagine a million points. Computing a trillion distances is a lot of
work if you already know which pairs are connected. Let's try a smaller
version and keep just the two short sides of our triangle.

```tensy
edge_lengths(x[i d], a : [e]&i, b : [e]&i)
    sqrt(sum{d} (x[i=a] - x[i=b])^2)

sides()
    |e| = 2
    edge_lengths(triangle(), for e. 0, for e. e + 1)
```

Every edge `e` joins two points. Each entry of `a` and `b` has type `&i`, a
position along `i`. Notice the brackets. The braces in `x{i → j}` renamed an
index. The square brackets in **`x[i=a]`** look up the coordinates of just the
listed points.

Paste both functions into the REPL and choose `sides` as the entry function.
The edges join A to B and A to C, so the result is `3 4`. No `for` was needed,
because both sides have the same index `e`.

[Graph networks](../examples/graph.tensy) use the same idea in both directions.
`x[v=sr]` reads along the edges, and `sum{e} m * (ds == v)` adds up what arrives.

## From distances to attention

[Scaled dot-product attention](../examples/stdlib.tensy) also compares every
pair. This time we want a similarity score between each query and each key `s`.

```tensy
attn(q[d ...], k[(s) d ...], v[(s) e ...]) = softmax{s}(q *d k / sqrt(|d|)) *s v
```

Read `q *d k` as **multiply and sum over `d`**. A product like this pairs up
the indices that are left, so it needs no `for`. Dividing by the square root of
the length `|d|` gives a scaled score for each pair. Softmax turns the scores of
each query into weights over `s`, and the last product uses those weights to
average the value vectors.

The `...` lets other indices pass through, such as the positions of the queries,
the batch and the heads. The parentheses in `(s)` let a caller fill in several
indices at once. `attn{d (h' w') d}` attends over all pixels of an image.

Look for `{pos → pos'}` in [GPT-2](../examples/gpt2.tensy). It's the triangle
trick again. Each token can compare itself to every token, and the mask
`pos' ≤ pos` hides the ones in the future.

## Gradients

`grad{w}(f)(args)` is the gradient of `f` for its parameter `w`. The function
must return a single number.

```tensy
fit(w[d], x[i d], y[i]) = mean{i} (x *d w - y)^2

descend(w[d], x[i d], y[i])
    |step| = 100
    fold step with w = w
        w - 0.1 * grad{w}(fit)(w, x, y)
```

`fold step with w = w` carries `w` from one step to the next and returns the last
one. `w` can also be a record with every weight of a model. `w - 0.1 * g` then
updates all of them, as in the [GPT-2 example](../examples/gpt2.tensy).

## Explore

**See the shapes as you edit.** With the
[language server](../tree-sitter-tensy/README.md), hover over any name to see
its type and what its indices mean. Try `z` in `gptattn` in
[GPT-2](../examples/gpt2.tensy). The meanings come from the `index` block at the
top of the file. You can also print the type of every function.

```sh
tensy shapes examples/*.tensy
tensy check examples/*.tensy
```

**Make waves in the browser.** Pick **2D Wave Interference** in the REPL. Change
`18` to `32` in the line defining `k` and run it again to see the waves get
closer together.

**Read a bigger example.** [U-Net](../examples/unet.tensy) changes its
resolution and channels at every level. A record hides both, so one function
serves all the steps down and another all the steps up.

For reference, see [the language](grammar.md) and
[floating-point precision](precision.md). [Four models as a language
test](research/example-review.md) has earlier design sketches.
