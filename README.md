# Tensy

**What if the axis names in `einsum` worked everywhere?**

Tensy is a small, experimental language for tensor math. You name the axes.
The compiler lines them up, checks them before anything runs, writes the
gradients and hands the result to XLA, the engine behind JAX.

The examples below are things you've probably written the long way. To skip
ahead and run something, [try it](#try-it).

## The bug you've already written

```python
# pred has shape [batch, 1], y has shape [batch]
loss = ((pred - y) ** 2).mean()
```

Take `y = [0, 1, 2, 3]` and a model that gets every answer right. PyTorch
and JAX both return **2.5**. Shapes line up from the right, so the
subtraction compares every prediction with every target. Nothing
crashes. The model just trains badly.

```tensy
loss(pred[b o], y[b]) = mean{b o} (pred - y)^2
```

Tensy returns **0**. Both arguments have an axis called `b`, so that's
where they line up. And if two tensors each had an axis the other lacks, you
would get an error instead of a table of all pairs.

## Four norms, one function

Batch, layer, instance and group norm do the same arithmetic over different
axes. In Tensy the axes are the only thing that changes.

```tensy
batch_norm(x[b c h w])    = znorm{(b h w)}(x, 1e-5)
layer_norm(x[b c h w])    = znorm{(c h w)}(x, 1e-5)
instance_norm(x[b c h w]) = znorm{(h w)}(x, 1e-5)

group_norm(x[b c h w])
    |g| = 32
    y   = znorm{(k h w)}(x{c → (g k)}, 1e-5)
    y{(g k) → c}
```

`znorm` is an ordinary function from the [standard library](examples/stdlib.tensy).
It subtracts the mean and divides by the standard deviation along one axis
`i`. The braces say what `i` stands for, and it can be several axes at once.
Group norm splits `c` into `|g| = 32` groups of `k` channels, then puts them back.

## CLIP's loss, without the `.T`

Every image should pick out its own caption, and every caption its own image.

```python
logits = scale * img @ txt.T
labels = torch.arange(len(img))
loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
```

Forget that second `.T` and it still runs. You just train one direction twice.

```tensy
clip_loss(img[i d], txt[i d], scale)
    z    = scale * img *d txt{i → j}
    logp = logsoftmax{j}(z) + logsoftmax{i}(z)
    -(mean{i} for i. logp[j=i]) / 2
```

`txt{i → j}` renames the captions' axis to `j`, so every image meets every
caption. `*d` means multiply and sum over `d`. Then `logsoftmax{j}` compares
captions, `logsoftmax{i}` compares images, and `logp[j=i]` keeps the matching
pairs. Both directions are right there on one line.

## Attention without the reshaping

You may know this one by heart.

```python
B, T, C = x.shape
q, k, v = self.qkv(x).split(C, dim=2)
q = q.view(B, T, H, C // H).transpose(1, 2)
k = k.view(B, T, H, C // H).transpose(1, 2)
v = v.view(B, T, H, C // H).transpose(1, 2)
a = (q @ k.transpose(-2, -1)) / math.sqrt(C // H)
a = a.masked_fill(mask[:T, :T] == 0, float("-inf"))
y = F.softmax(a, dim=-1) @ v
y = self.out(y.transpose(1, 2).contiguous().view(B, T, C))
```

Here it is in Tensy, weights included.

```tensy
attention(x[b t dim], qkv[j dim h d], out[h d dim]) → [b t dim]
    z    = x *dim qkv
    q    = z[j=0]
    k    = z[j=1]{t → s}
    v    = z[j=2]{t → s}
    mask = for t s. s ≤ t
    a    = softmax{s}(q *d k / sqrt(|d|) if mask else -inf)
    a *s v *{h d} out
```

Each query `t` scores every key `s`, and the mask hides the future. `|d|` is
the length of `d`. Nothing gets transposed, because no axis has a position to be in. The batch `b`
appears only in the signature. The heads `h` come along on their own until
the last line sums them away.

## Attend along any axis

Video models often attend over time, then over space. In PyTorch that means
folding the other axes into the batch, attending, unfolding, and doing it all
again for the next axis. Here is the standard library's attention,

```tensy
attn(q[d ...], k[(s) d ...], v[(s) e ...]) = softmax{s}(q *d k / sqrt(|d|)) *s v
```

and here it is applied to time, then to every pixel in the frame.

```tensy
video_block(x[b t h w d]) → [b t h w d]
    y = x + attn{d s d}(x, x{t → s}, x{t → s})
    y + attn{d (h' w') d}(y, y{h w → h' w'}, y{h w → h' w'})
```

The braces fill in `d s e` from the definition, in order. Everything else
passes through the `...`, so `attn` never has to know it was given a video.

## Parameters are values

This is the AdamW loop from the [GPT-2 example](examples/gpt2.tensy).
`p` is every weight in the model.

```
p, m, v = for s with p = p, m = 0, v = 0
    g  = grad{p}(gptloss)(p, tk, y)
    m' = d1 * m + (1 - d1) * g
    v' = d2 * v + (1 - d2) * g^2
    mh = m' / (1 - d1^(s + 1))
    vh = v' / (1 - d2^(s + 1))
    p - lr * (mh / (sqrt(vh) + 1e-8) + wd * p), m', v'
```

It reads like the paper, and there's no `tree_map` in sight.

Now stack a few checkpoints along a new axis `m`. You can blend their weights
into one model, or run them all and average the predictions.

```tensy
blend(w[m], models : [m]GptW) = w *m models

ensemble(tk : [b pos]&vo, models : [m]GptW) = mean{m} for m. softmax{vo}(gpt2(tk, models))
```

`gpt2` was written for one model. Put `for m.` in front and it runs for every
model in the stack, with no `vmap` and no `in_axes`.

## A gradient for every example

Private training clips each example's gradient before averaging, so no single
example can pull too hard. PyTorch and JAX usually hand you the average, with
the individual gradients already gone. Getting them back takes something like
`vmap(grad(sq_err), in_axes=(None, 0, 0))`.

```tensy
sq_err(w[d], x[d], y) = (x *d w - y)^2

clipped_grad(w[d], x[b d], y[b]) → [d]
    g    = for b. grad{w}(sq_err)(w, x, y)
    size = sqrt(sum{d} g^2)
    mean{b} g / (size if size > 1 else 1)
```

`sq_err` is written for one example. `for b.` asks for its gradient at every
`b`, so `g` has shape `[b d]`. The next two lines measure each gradient, shrink
the ones longer than 1, and average. Write `mean{b}` in place of `for b.` and
you get the ordinary batch gradient. The `for b.` line works just as well when
`w` is a whole struct of parameters, like GPT-2's.

## Graphs without a graph library

In a graph, each node has its own number of neighbors. List the edges, and
that stops being a problem.

```tensy
neighbor_mean(x[v d], src : [e]&v, dst : [e]&v) → [v d]
    total = for v. sum{e} x[v=src] * (dst == v)
    count = for v. sum{e} (dst == v)
    total / (count if count > 0 else 1)
```

Edge `e` goes from node `src` to node `dst`. The type `&v` says that these
numbers point at nodes, so `x[v=src]` looks up a feature vector for every edge.
Each sum adds up the edges that arrive at `v`. It reads like a loop over all
nodes and edges, but compiles to a single scatter over the edges.

[GCN, GAT and EGNN](examples/graph.tensy) are written the same way, and
[padded sequences](examples/sequences.tensy) use a mask like the one above.

## Mistakes show up before you run

Sum over the features, then take a softmax over the last axis. In PyTorch
the last axis is now the rows, so you quietly normalize the wrong thing.

```
scores(x[i d])
    total = sum{d} x
    softmax{d}(total)
```

```text
scores.tensy:3:16: 'x' of softmax needs index 'd', but this is [i]float
```

You get the same messages [in your editor](tree-sitter-tensy/README.md),
along with the shape of any variable you hover over.

## What you already know, by name

| PyTorch / JAX | Tensy |
|---|---|
| `x.sum(-1)` | `sum{d} x` |
| `softmax(z, -1)` | `softmax{s}(z)` |
| `einsum("btd,bsd->bts", q, k)` | `q *d k` |
| `x - mu[None, :, None, None]` | `x - mu` |
| `x[:, None] - x[None, :]` | `for i j. x - y`, where `y = x{i → j}` |
| `emb[tokens]` | `emb[vocab=tokens]` |
| `x.view(B, T, H, C // H)` | `x{c → (h d)}` |
| `F.one_hot(y, n)` | `for c. y == c` |
| `lax.scan(step, x0, layers)` | `for l with x = x0` |
| `tree_map(lambda p, g: p - lr * g, params, grads)` | `params - lr * grads` |
| `jax.grad(loss)(params, x)` | `grad{params}(loss)(params, x)` |
| `vmap(grad(loss), (None, 0))(params, x)` | `for b. grad{params}(loss)(params, x)` |

## Try it

You need [Go](https://go.dev/dl/) 1.27 and a C compiler. A CPU is enough.

```sh
git clone https://github.com/colemanbroad/tensy.git
cd tensy/go
go run ./cmd/tensy repl
```

Open [localhost:8787](http://localhost:8787) and pick **Pairwise Distances**
from the presets. The first run may download XLA for your CPU.

```tensy
distances(x[i d])
    y = x{i → j}
    sqrt(for i j. sum{d} (x - y)^2)
```

`x{i → j}` is `x` with its rows called `j`. `for i j.` asks for every pair of
rows, like `x[:, None] - x[None, :]`, while `d` keeps the coordinates aligned.
The corners of a 3–4–5 triangle give

```text
0  3  4
3  0  5
4  5  0
```

The map shows them as colors. **Table** shows the numbers.

**Change it.** Replace the last line of `distances` with `x *d y` and press
**Run**. You get every dot product, just like `einsum("id,jd->ij", x, x)`.

## Use it from your own code

Keep your data loading and training scripts. Tensy turns a function into
[StableHLO](https://openxla.org/stablehlo), which JAX can run. A
[small helper](bench/compiled.py) does both steps for the files in `examples/`.
Save this in the root of the repository as `try.py`,

```python
import jax.numpy as jnp
from bench.compiled import Function

files = "stdlib gpt2 readme"
clipped_grad = Function(files, "clipped_grad")

w = jnp.zeros(2)
x = jnp.array([[3., 4.], [0., 1.]])
y = jnp.array([1., 1.])
print(clipped_grad(dict(w=w, x=x, y=y))["out"])  # [-0.3 -0.9]
```

and run it with `uv run --with jax try.py`. Add `"--grad", "w"` to `Function` to
get the gradient of a loss along with its value.

For a program without Python, `tensy bind` writes a typed Go package that calls
your function.

```sh
go run ./cmd/tensy bind --fn sq_err --grad w --dims d=2 ../examples/{stdlib,gpt2,readme}.tensy
```

**Coming from PyTorch?** DLPack moves tensors to JAX and back. PyTorch's
autograd won't follow them, so take gradients on the Tensy side.

## Is it fast?

XLA does the heavy lifting. Here is the loss with all its gradients, next to the
fastest JAX version we wrote by hand.

| Milliseconds, lower is better | Run, JAX | Run, Tensy | Compile, JAX | Compile, Tensy |
|---|---:|---:|---:|---:|
| GPT-2, 4 layers | **1.87** | 1.91 | 157 | **124** |
| 1D U-Net | **1.63** | 1.73 | 216 | **185** |
| 1D UNETR | **1.69** | 1.72 | 373 | **326** |

These are small models in `float32` on an Apple M5 Max CPU. We haven't
measured GPUs yet. `just compare` repeats the measurements, and checks every
gradient against JAX in `float64`. The largest relative difference is 4e-14.

## Where to next

Tensy is a research project. The syntax still changes, and there's no
package to `pip install` yet. It's ready for you to play with and argue about.

- **[Take the short tour](docs/tour.md)** to go from triangles to attention.
- **[Read the whole language](docs/grammar.md)**. It fits on a few screens.
- **Read a model you know**, like [GPT-2](examples/gpt2.tensy),
  [U-Net](examples/unet.tensy), [mixture of experts](examples/moe.tensy),
  [diffusion](examples/diffusion.tensy), [a VAE](examples/vae.tensy) or
  [DQN](examples/dqn.tensy).
- **[Tell us what confused you](https://github.com/colemanbroad/tensy/issues/new?template=feedback.md)**,
  or what you wanted to write and couldn't.
