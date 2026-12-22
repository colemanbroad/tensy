# Tensy

Tensy is an experimental language for tensor math. You give indices names,
and those names tell the compiler which coordinates to line up, which to
vary independently, and which to sum over.

Here are the distances between every pair of points in a single array.

```tensy
distances(x[i d])
    delta = x - x{j=i}
    sqrt(sum{d} delta^2)
```

Each row of `x` is a point. The two copies of `x` share the coordinate
index `d`. Renaming `i` to `j` on the right lets the two point indices
vary independently. Summing over `d` leaves a matrix indexed by `[i j]`.

## Try it

Clone the repo and run the example with [uv](https://docs.astral.sh/uv/).
The first run downloads JAX and, if needed, Python. A CPU is enough.

```sh
git clone git@github.com:colemanbroad/tensy.git
cd tensy
uv run play.py
```

The three points form a right triangle. You should see the side lengths
twice, with zeros down the diagonal.

```text
distances(x) =
[[0. 3. 4.]
 [3. 0. 5.]
 [4. 5. 0.]]
```

Edit [play.tensy](play.tensy) and rerun `uv run play.py`. Try these one at a time.

1. Replace `x{j=i}` with `x`. Predict the **shape** before you run it.
2. Restore the rename and replace the last line with `sum{d} abs(delta)`.
   Which side of the triangle changes length?
3. Replace the whole body with `x *d x{j=i}`. The attached `d` means
   multiply and sum over `d`. What does the diagonal measure now?

[play.py](play.py) supplies the points and calls the compiled function.
Change the points there or use it as a starting point for your own program.

### Just inspect shapes

With Python 3.10 or newer, these commands work without installing any packages.
Run them from the repository root.

```sh
python3 -m tensy shapes play.tensy
python3 -m tensy check examples/*.tensy
```

The original `delta` has shape `[i d j]float`. The result has shape
`[i j]float`. A successful check prints nothing.

### Play in the browser

With Go 1.27 and a C toolchain, run the local visual REPL from the repo root.

```sh
go -C go run ./cmd/tensy repl
```

Open [localhost:8787](http://127.0.0.1:8787). Try **2D Wave Interference**,
change the frequency in the line defining `k`, and press **Run**.
The first launch may download the OpenXLA CPU plugin. The Go backend
supports a subset of the language. Use Python/JAX for packed ragged tensors.

## Read and experiment

- [Editor setup](tree-sitter-tensy/README.md) covers highlighting and the language
  server. Hover over `delta` to see its shape. The server checks sibling
  `.tensy` files together.
- [Attention](examples/stdlib.tensy) and [GPT-2](examples/gpt2.tensy) show
  named contractions, masks and broadcasting.
- [Graph attention](examples/graph_rows.tensy) shows how a node can have a
  different number of neighbors from the next node. See the
  [packed JAX examples](docs/dependent-indices.md#packed-rows-in-jax).
- [U-Net](examples/unet_levels.tensy) saves a pyramid of skip tensors and
  walks it in reverse. The [scan guide](docs/dependent-indices.md#scanning-a-pyramid)
  explains how the sizes change.
- The [grammar](docs/grammar.md), [index semantics](docs/index-semantics.md)
  and [precision policies](docs/precision.md) cover the details.
  [Design sketches](docs/research/example-review.md) explore possible changes.

## What felt surprising?

[Open a feedback issue](https://github.com/colemanbroad/tensy/issues/new?template=feedback.md)
with a line you had to read twice, a shape you expected to be different,
or a calculation you wanted to write. A small unfinished example is welcome.
The syntax is still changing.
