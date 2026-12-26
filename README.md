# Tensy

**What if the axis names in `einsum` worked everywhere?**

Tensy is a small, experimental language for tensor math. You name the axes.
The compiler lines them up, checks them before anything runs, writes the
gradients and runs the result with XLA, the engine behind JAX.

It's a single command that doesn't need Python. To skip ahead and run
something, [try it](#try-it).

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
mean_square(pred[b o], y[b]) = mean{b o} (pred - y)^2
```

Tensy returns **0**. Both arguments have an axis called `b`, so that's
where they line up. And if two tensors each had an axis the other lacks, you
would get an error instead of a table of all pairs.

## A neural network, trained by one command

Here is a network with two hidden layers, its loss, and Adam.

```tensy
net(x[d ...], p : Net) = tanh(tanh(x *d p.wa + p.ba) *h p.wb + p.bb) *h' p.wc

loss(p : Net, x[c n d]) = mean{c n} for c. log(1 + exp((1 - 2 * c) * net(x, p)))

train(p : Net, x[c n d]) → Net
    |step| = 1000
    trained, m, v = fold step with p = p, m = 0, v = 0
        g  = grad{p}(loss)(p, x)
        m' = 0.9 * m + 0.1 * g
        v' = 0.99 * v + 0.01 * g^2
        p - 0.01 * m' / (sqrt(v') + 1e-8), m', v'
    trained
```

`*d` means multiply and sum over `d`. In the loss, `for c.` lets you use `c` as a
number, 0 for points of the first class and 1 for the second. `fold` repeats the
update and passes `p`, `m` and `v` on to the next step. `p` holds every weight of
the network, and `g`, `m` and `v` have the same fields. You write the update once,
with no `tree_map` in sight.

The rest of [the file](examples/spiral.tensy) makes two spirals of points and
asks the network which one each spot belongs to.

```text
$ tensy run examples/spiral.tensy
accuracy 1
map [row=18 col=36]
····································
····································
····································
··············███████···············
··········█████████████·············
·······███████████████████··········
·····██████████····████████·········
·····████████·······████████········
····███████··········███████········
█████████······████··███████········
████████········██████████·······███
████████·········████████·······████
█████████··········████·········████
███████████···················██████
█████████████··············█████████
██████████████████·····█████████████
████████████████████████████████████
████████████████████████████████████
```

Compiling, 1,000 training steps and the picture take **0.12 seconds** on an
Apple M5 Max.

**To watch the loss, ask for it by name.** `g/loss` is what `loss` returns in the
line that computes `g`. The program has no logging code, and any variable of any
function can be read this way.

```text
$ tensy run --probe g/loss examples/spiral.tensy
…
main/p/train/trained/g/loss [step=1000]
0.68698  0.67512  0.65602  0.66332  0.65568  …  1.7769e-05  1.7666e-05  1.7564e-05  1.7464e-05  1.7364e-05
```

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
attention(x[b t dim], qkv[j dim head d], out[head d dim]) → [b t dim]
    z    = x *dim qkv
    q    = z[j=0]
    k    = z[j=1]{t → s}
    v    = z[j=2]{t → s}
    mask = for t s. s ≤ t
    a    = softmax{s}(q *d k / sqrt(|d|) if mask else -inf)
    a *s v *{head d} out
```

Each query `t` scores every key `s`, and the mask hides the future. `|d|` is
the length of `d`. Nothing gets transposed, because no axis has a position to be
in. The batch `b` appears only in the signature. The heads come along on
their own until the last line sums them away.

The [standard library](examples/stdlib.tensy) has a version that works along any
axis. Here a video model attends over time, then over every pixel of a frame.

```tensy
index
    b     : Batch     # clip
    t h w : Position  # frame, row and column
    d     : Channel   # feature

video_block(x[b t h w d]) → [b t h w d]
    y = x + attn(x, x{t → s}, x{t → s})
    y + attn(y, y{h w → h' w'}, y{h w → h' w'})
```

In PyTorch you'd reshape the other axes into the batch, attend, reshape back, and
do it again for the next axis. Here the braces say which axes to attend over, and
the rest pass through.

The `index` block says what the letters mean. Your editor shows it when you hover
over a letter, or over a function or array that uses it. The compiler uses it too.
`attn` attends over a `Position` and compares `Channel`s, which rules out most
mix-ups.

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

`znorm` is an ordinary function from the standard library. It subtracts the mean
and divides by the standard deviation along one axis `i`. The braces say what
`i` stands for, and it can be several axes at once. Group norm splits `c` into
`|g| = 32` groups of `k` channels, then puts them back.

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
the ones longer than 1, and average. Put `mean{b}` in front of `for b.` and you
get the ordinary batch gradient. The `for b.` line works just as well when `w` is
a whole struct of parameters, like GPT-2's.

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
along with the shape of any variable and the meaning of any index you hover over.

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
| `lax.scan(step, x0, layers)` | `fold l with x = x0` |
| `tree_map(lambda p, g: p - lr * g, params, grads)` | `params - lr * grads` |
| `jax.grad(loss)(params, x)` | `grad{params}(loss)(params, x)` |
| `vmap(grad(loss), (None, 0))(params, x)` | `for b. grad{params}(loss)(params, x)` |

## Try it

You need [Go](https://go.dev/dl/) 1.27 and a C compiler to build the command. A
CPU is enough.

```sh
git clone https://github.com/colemanbroad/tensy.git
cd tensy/go && go install ./cmd/tensy && cd ..
tensy run examples/spiral.tensy
```

If your shell can't find `tensy`, add `$(go env GOPATH)/bin` to your `PATH`. The
first run downloads XLA, about 41 MB. After that, `tensy` works offline and from
any folder.

**Now write your own.** Save this as `distances.tensy`.

```tensy
main(x[i d])
    y = x{i → j}
    sqrt(for i j. sum{d} (x - y)^2)
```

`x{i → j}` is `x` with its rows called `j`. `for i j.` asks for every pair of
rows, like `x[:, None] - x[None, :]`, while `d` keeps the coordinates aligned.
Give it the corners of a 3–4–5 triangle.

```text
$ tensy run distances.tensy x='[[0, 0], [3, 0], [0, 4]]'
0  3  4
3  0  5
4  5  0
```

**Change it.** Replace the last line with `x *d y` and run it again. You get
every dot product, just like `einsum("id,jd->ij", x, x)`.

**See it.** Start `tensy repl` and open [localhost:8787](http://localhost:8787)
for an editor that plots the results.

## Bring your own data

Inputs can be `.csv`, `.npy` or `.npz` files. Their shapes set the lengths of
the axes, so there is nothing to configure. This `fit.tensy` is a linear
regression.

```tensy
misfit(w[d], x[i d], y[i]) = mean{i} (x *d w - y)^2

main(x[i d], y[i])
    |step| = 500
    w = fold step with w = for d. 0.0
        w - 0.1 * grad{w}(misfit)(w, x, y)
    w
```

Run it on two CSV files with `tensy run fit.tensy x=x.csv y=y.csv`, or go back
and forth with NumPy.

```python
np.savez("data.npz", x=x, y=y)
subprocess.run("tensy run -o fit.npz fit.tensy data.npz".split(), check=True)
w = np.load("fit.npz")["w"]
```

To call a function many times without starting a process, `tensy hlo` writes
[StableHLO](https://openxla.org/stablehlo) that JAX can load, as in
[this helper](bench/compiled.py). `tensy bind` writes a typed Go package.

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
