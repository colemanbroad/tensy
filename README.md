# Tensy

**What if the axis names in `einsum` worked everywhere?**

Tensy is a small, experimental language for tensor math. You name the axes.
The compiler lines them up, checks them before anything runs, and hands you
a JAX function that works with `jit` and `grad`.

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
loss(pred[b o], y[b]) = mean{(b o)} (pred - y)^2
```

Tensy returns **0**. Both arguments have an axis called `b`, so that's
where they line up.

## Four norms, one function

Batch, layer, instance and group norm do the same arithmetic over different
axes. In Tensy the axes are the only thing that changes.

```tensy
batch_norm(x[b c h w])    = znorm{(b h w)}(x, 1e-5)
layer_norm(x[b c h w])    = znorm{(c h w)}(x, 1e-5)
instance_norm(x[b c h w]) = znorm{(h w)}(x, 1e-5)

group_norm(x[b c h w])
    g = 32
    y = znorm{(k h w)}(x{(g k)=c}, 1e-5)
    y{c=ravel(g k)}
```

`znorm` is an ordinary function from the [standard library](examples/stdlib.tensy).
It subtracts the mean and divides by the standard deviation along one axis
`i`. The braces say what `i` stands for, and it can be several axes at once.
Group norm splits `c` into `g` groups of `k` channels, then puts them back.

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
    z    = scale * img *d txt{j=i}
    logp = logsoftmax{j}(z) + logsoftmax{i}(z)
    -(mean{i} logp[j=i]) / 2
```

`txt{j=i}` renames the captions' axis to `j`, so every image meets every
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
    k    = z[j=1]{s=t}
    v    = z[j=2]{s=t}
    mask = for t s. s ≤ t
    a    = softmax{s}(q *d k / sqrt(d) if mask else -inf)
    (a *s v) *{h d} out
```

Each query `t` scores every key `s`, and the mask hides the future. Nothing
gets transposed, because no axis has a position to be in. The batch `b`
appears only in the signature. The heads `h` come along on their own until
the last line sums them away.

## Attend along any axis

Video models often attend over time, then over space. In PyTorch that means
folding the other axes into the batch, attending, unfolding, and doing it all
again for the next axis. Here is the standard library's attention,

```tensy
attn(q[t d ...], k[s d ...], v[s e ...])
    z = q *d k / sqrt(d)
    a = softmax{s}(z)
    a *s v
```

and here it is applied to time, then to every pixel in the frame.

```tensy
video_block(x[b t h w d]) → [b t h w d]
    y = x + attn{t d s d}(x, x{s=t}, x{s=t})
    y + attn{(h w) d (h' w') d}(y, y{h'=h w'=w}, y{h'=h w'=w})
```

The braces fill in `t d s e` from the definition, in order. Everything else
passes through the `...`, so `attn` never has to know it was given a video.

## Parameters are values

This is the AdamW loop from the [GPT-2 example](examples/gpt2.tensy).
`p` is every weight in the model.

```tensy
p, m, v = for s with p = p0, m = 0, v = 0
    g  = grad{p}(gptloss)(p, tk, y)
    m' = d1 * m + (1 - d1) * g
    v' = d2 * v + (1 - d2) * g^2
    mh = m' / (1 - d1^(s + 1))
    vh = v' / (1 - d2^(s + 1))
    p' = p - lr * (mh / (sqrt(vh) + 1e-8) + wd * p)
    p', m', v'
```

It reads like the paper, and there's no `tree_map` in sight.

Now stack a few checkpoints along a new axis `m`. You can blend their weights
into one model, or run them all and average the predictions.

```tensy
blend(w[m], models : [m]GptW) = w *m models

ensemble(tk : [b pos]&vo, models : [m]GptW) = mean{m} softmax{vo}(gpt2(tk, models))
```

`gpt2` was written for one model. Hand it a stack and `m` rides along, with no
`vmap` and no `in_axes`.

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

## Uneven lists without padding

In a graph, each node has its own number of neighbors.

```tensy
neighbor_attn(x[v d], src : [v e]&v, score[v e])
    softmax{e}(score) *e x[v=src]
```

`src` lists neighbor IDs. Its type `&v` says they point at nodes, so
`x[v=src]` looks up their features. `softmax{e}` normalizes over just those
neighbors. The same code runs on a rectangular table or on
[packed rows of different lengths](docs/tour.md#what-if-you-only-care-about-neighbors).

## Mistakes show up before you run

Sum over the features, then take a softmax over the last axis. In PyTorch
the last axis is now the rows, so you quietly normalize the wrong thing.

```tensy
scores(x[i d])
    total = sum{d} x
    softmax{d}(total)
```

```text
scores.tensy:3:4: error: call to 'softmax': argument for 'x' ([i]) lacks expected index 'd'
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
| `x[:, None] - x[None, :]` | `x - x{j=i}` |
| `emb[tokens]` | `emb[vocab=tokens]` |
| `x.view(B, T, H, C // H)` | `x{(h d)=c}` |
| `lax.scan(step, x0, layers)` | `for l with x = x0` |
| `tree_map(lambda p, g: p - lr * g, params, grads)` | `params - lr * grads` |
| `jax.grad(loss)(params, x)` | `grad{params}(loss)(params, x)` |
| `vmap(grad(loss), (None, 0))(params, x)` | `for b. grad{params}(loss)(params, x)` |

## Try it

[uv](https://docs.astral.sh/uv/) handles Python and JAX. A CPU is enough.

```sh
git clone https://github.com/colemanbroad/tensy.git
cd tensy
uv run play.py
```

This runs [play.tensy](play.tensy), which finds the distance between every
pair of points.

```tensy
distances(x[i d])
    delta = x - x{j=i}
    sqrt(sum{d} delta^2)
```

`x{j=i}` renames the row axis. Now `i` and `j` vary independently, like
`x[:, None] - x[None, :]`, while `d` keeps the coordinates aligned. The
corners of a 3–4–5 triangle give

```text
[[0. 3. 4.]
 [3. 0. 5.]
 [4. 5. 0.]]
```

**Change it.** Replace the two indented lines with `x *d x{j=i}` and run it
again. You get every dot product, just like `einsum("id,jd->ij", x, x)`.

## Use it from your own code

Keep your data loading and training scripts. Load a Tensy file and call its
functions with JAX arrays.

```python
import jax
from tensy.tojax import load_files

attn = jax.jit(load_files(["examples/stdlib.tensy"])["attn"])
```

Arrays go in by position, in the order of the signature. Tensy picks the axis
order of a result unless you declare it: `batch_norm` above returns `[c b h w]`.
Write the result shape, like `→ [b t dim]` on `attention`, when your Python code
depends on it.

**Coming from PyTorch?** Tensy runs on JAX. DLPack moves tensors between the
two, but PyTorch's autograd won't follow them, so take gradients on the
Tensy side.

## Is it fast?

It compiles to ordinary JAX, so XLA does the heavy lifting. Here it is next
to the fastest JAX version we wrote by hand.

| Milliseconds, lower is better | Handwritten JAX | Tensy |
|---|---:|---:|
| GPT-2 loss | 0.59 | **0.57** |
| GPT-2, five training steps | **5.62** | 5.94 |
| 1D U-Net | **0.85** | 0.91 |
| 1D UNETR | **1.03** | 1.35 |

These are small models in `float32` on an Apple M5 Max CPU. We haven't
measured GPUs yet, and convolutions in `float64` have more catching up to do.
[See all the numbers](bench/RESULTS.md).

## Where to next

Tensy is a research project. The syntax still changes, and there's no
package to `pip install` yet. It's ready for you to play with and argue about.

- **[Take the short tour](docs/tour.md)** to go from triangles to attention.
- **Read a model you know**, like [GPT-2](examples/gpt2.tensy),
  [U-Net](examples/unet.tensy), [mixture of experts](examples/moe.tensy),
  [diffusion](examples/diffusion.tensy), [a VAE](examples/vae.tensy) or
  [DQN](examples/dqn.tensy).
- **[Tell us what confused you](https://github.com/colemanbroad/tensy/issues/new?template=feedback.md)**,
  or what you wanted to write and couldn't.
