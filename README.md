# Tensy

**Tensor equations with named axes**

Tensy is a language for tensor math with named axes, compile-time shape
checking, and automatic differentiation. It compiles to
[StableHLO](https://openxla.org/stablehlo) and runs on
[XLA](https://openxla.org/xla) (CPU and GPU), standalone or from
[JAX and PyTorch](#call-it-from-jax-and-pytorch). To install and run a
program right away, jump to [Try it](#try-it).

```tensy
sum_i(x[i j]) = sum{i} x       # [j]
sum_j(x[i j]) = sum{j} x       # [i]
total(x[i j]) = sum{i j} x     # scalar
```

`x[i j]` is a tensor with axes `i` and `j`; their lengths are `x.i` and `x.j`.
`sum{i} x` adds entries along `i` for each fixed position on `j`, leaving a
tensor with axis `j` of length `x.j`. Summing over both axes leaves a scalar.

| `x` (`x.i = 2`, `x.j = 3`) | `j = 0` | `j = 1` | `j = 2` |
| --- | --- | --- | --- |
| `i = 0` | 1 | 2 | 3 |
| `i = 1` | 4 | 5 | 6 |
| `sum{i} x` | **5** | **7** | **9** |

The table is one way to display the six entries; axis order does not determine
memory layout.

## Broadcasting by name

Suppose `i` identifies a sample and `j` identifies a feature. To center
each feature, compute its mean across samples and subtract that mean
from each sample.

```tensy
center(x[i j])
    m = mean{i} x
    x - m
```

Like `sum{i}`, `mean{i}` removes `i`, leaving a tensor `m` with axis `j`.
Subtraction aligns `j` on both sides and repeats each mean along `i`
(**broadcasting**). For elementwise operations, one operand must contain
every axis of the other and shared axes must have equal lengths. Even when
`x.i == x.j`, the name `j` determines which entries align.

The last line of an indented body is its return value; single-expression
functions use `=` as in `sum_i` above.

## Matching examples and forming pairs

Consider a batch of four predictions shaped `[4, 1]` and four targets shaped
`[4]`. Both contain the values 0, 1, 2, 3 in order.

```python
# PyTorch or JAX
loss = ((pred - y) ** 2).mean()
```

Positional broadcasting aligns dimensions from the right. The difference
has shape `[4, 4]`, so the loss averages 16 comparisons and returns **2.5**.

```tensy
mean_square(pred[b o], y[b]) = mean{b o} (pred - y)^2
```

Here `b` identifies the example in both inputs. The difference has shape
`[b o]`, with four entries in all. The loss is **0**.

Sometimes the table of all pairs is exactly what you want. To compare
every prediction with every target, give the target its own axis `j` and
write `for b j:` to vary the two independently.

```tensy
pair_errors(pred[b o], y[b]) → [b j o]
    target = y{b → j}
    for b j: (pred - target)^2
```

The braces in `y{b → j}` rename an axis. The arrow after the function
signature lists the axes of the result. For the four examples above,
`pair_errors` has shape `[4, 4, 1]`. Its mean is 2.5.

## Products and gradients

A weighted sum multiplies each entry by a weight before adding. The
operator `*j` combines multiplication and summation over `j`. These
two functions compute the same result.

```tensy
weighted(x[i j], w[j]) = sum{j} x * w
contract(x[i j], w[j]) = x *j w
```

Both functions sum over features `j`, leaving one value per sample `i`.
In the linear regression example below, `b` identifies a sample in the
batch and `d` identifies a feature.

```tensy
linear_loss(w[d], x[b d], y[b])
    pred = x *d w
    mean{b} (pred - y)^2

update(w[d], x[b d], y[b], rate)
    w - rate * grad{w}(linear_loss)(w, x, y)
```

The product `x *d w` sums over features, leaving one prediction per
example. The mean squared error over `b` is a scalar.

`grad{w}(linear_loss)` differentiates the loss with respect to `w`.
Calling this function with `(w, x, y)` gives one derivative per feature.
The update subtracts a multiple of that gradient from the weights,
preserving their single axis `d`.

## Axis names and lengths

An axis name describes a role. Its length belongs to a particular tensor.
In a signal, `p` can mean position at every resolution of a network.

```tensy
pool(x[p ...]) → [p ...]
    max{r} for p < x.p // 2, r < 2: x[p=2 * p + r]
```

The integer `x.p` counts input positions. Inside the loop, `p` is an output
position. Output 0 takes the larger of inputs 0 and 1, output 1 uses
inputs 2 and 3, and so on. The `...` carries other axes, such as batch
and channel, through the function.

For a signal of length 64, two calls produce lengths 32 and 16. All three
tensors can use the same name `p`. Adding two of them requires equal
lengths. [U-Net](examples/unet.tensy) upsamples a signal before combining
it with a skip connection at the same resolution.

The language server for [VS Code](vscode/README.md) and [Helix](tree-sitter-tensy/README.md) shows the inferred rule
`out.p = x.p // 2` on hover. [Shape checking](#shape-checking-and-assertions)
explains how the compiler infers these rules and checks a particular call.

## Programs and execution plans

A `.tensy` file defines functions on tensors and records of tensors.
A [training loop](#training-a-spiral-classifier) can differentiate a loss
with respect to a whole record of weights and update every field with one
expression. A host program can also call individual functions from
[JAX and PyTorch](#call-it-from-jax-and-pytorch).

An optional [`.plan` file](#logging-memory-and-precision) selects values to log
or plot, intermediates to recompute and floating-point formats.
For example, you can measure the loss every ten steps, render a tensor as a
chart or compare two precision settings while keeping the same model source.

The compiler specializes a function to its input shapes, generates its
derivatives where requested and emits [StableHLO](https://openxla.org/stablehlo).
[XLA](https://openxla.org/xla) compiles those operations for the CPU or GPU.
The [command-line tools](#try-it) run standalone programs without Python.

## Normalization over groups of axes

The choice of axes determines which entries share a mean and variance.
For images, batch normalization computes one pair of statistics per
channel. Instance normalization computes a separate pair for each
channel of each image. These examples show the normalization step,
omitting learned scales, biases and running statistics.

```tensy
batch_norm(x[b c h w])    = znorm{(b h w)}(x, 1e-5)
layer_norm(x[b c h w])    = znorm{(c h w)}(x, 1e-5)
instance_norm(x[b c h w]) = znorm{(h w)}(x, 1e-5)
group_norm(x[b c h w])    = znorm{(k h w)}(x{c → (g<32 k)}, 1e-5){(g k) → c}
```

The [standard library](examples/stdlib.tensy) defines `znorm` by subtracting
the mean and dividing by the square root of the variance plus `1e-5`.
The braces select the axes for both reductions. Group normalization
splits `c` into 32 groups of `k` channels, normalizes each group over
`k h w`, then merges the group and channel axes.

## Attention over time and space

Causal self-attention uses the sequence axis twice. Each query position
compares its features with those of every earlier key and its own key.
In this PyTorch implementation, the reshapes expose the heads and the
transposes put the axes in the order expected by matrix multiplication.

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

In Tensy the projection weights already have axes for the head and its
features. The index `j` selects the query, key or value projection.

```tensy
attention(x[b t dim], qkv[j dim head d], out[head d dim]) → [b t dim]
    [j: q, k, v] = x *dim qkv
    mask = for t, t' < x.t: t' ≤ t
    a    = softmax{t'}(q *d k{t → t'} / sqrt(q.d) if mask else -inf)
    a *t' v{t → t'} *{head d} out
```

Renaming the key and value positions to `t'` makes them independent of
query position `t`. The product `q *d k` sums over the features within a
head. It retains one score for each batch, head, query and key. The mask
excludes future keys before softmax normalizes the scores for each query over `t'`.

The first product on the last line takes a weighted average over keys. The second
projects the combined heads back into the model dimension.

### Temporal and spatial attention

The [standard library](examples/stdlib.tensy) generalizes the same operation
to several axes. In a video, the choice of which axes to rename determines
which positions can exchange information.

```tensy
index
    b     : Batch     # clip
    t h w : Position  # time and spatial coordinates
    d     : Channel   # feature

video_block(x[b t h w d]) → [b t h w d]
    # Every frame t looks at all frames t', one pixel at a time.
    frames = x{t → t'}
    y      = x + attn(x, frames, frames)
    # Every pixel h w looks at all pixels h' w', one frame at a time.
    pixels = y{h w → h' w'}
    y + attn(y, pixels, pixels)
```

In the first call, the shared axes `b h w` fix a pixel in a clip. Each
frame attends to that pixel in every frame. In the second, `b t` fix a
frame and each pixel attends to all pixels in it. Renaming all three
axes with `x{t h w → t' h' w'}` would allow attention across the entire clip.

The `index` block documents the axes for the editor. Tags such as
`Position` and `Channel` also guide the compiler when it matches the
arguments to the axes of `attn`.

## Per-example gradients

Clipping bounds the contribution of each example to a parameter update.
The order of operations matters. Two large, opposite gradients can
cancel in the batch mean, so its size tells us little about either
individual gradient.

```tensy
sq_err(w[d], x[d], y) = (x *d w - y)^2

clipped_grad(w[d], x[b d], y[b]) → [d]
    g    = for b: grad{w}(sq_err)(w, x, y)
    size = sqrt(sum{d} g^2)
    mean{b} g / (size if size > 1 else 1)
```

The gradient of `sq_err` has axis `d`. Applying it at each `b` gives
`g[b d]`. Reducing over `d` gives a vector of norms `size[b]`. Each
gradient is divided by the larger of its norm and 1 before the mean
over `b` removes the batch axis.

## Aggregation along graph edges

A graph with variable node degree can be represented by two vectors of
equal length. Entry `e` gives the source and destination of a directed
edge. Each node receives the mean of its incoming feature vectors.

```tensy
neighbor_mean(x[v d], src[e]&v, dst[e]&v) → [v d]
    total = for v: sum{e} x[v=src] * (dst == v)
    count = for v: sum{e} (dst == v)
    total / (count if count > 0 else 1)
```

The type `[e]&v` gives one vertex position per edge. Looking up
`x[v=src]` produces features with axes `[e d]`. The mask `dst == v`
selects the edges arriving at vertex `v`. A vertex with no incoming
edges gets a zero vector. The compiler recognizes the masked sum as
a scatter that accumulates contributions at their destinations.

[GCN, GAT and EGNN](examples/graph.tensy) use this representation with
different functions for computing messages.

## Convolution as a sum over offsets

A kernel covers a rectangular patch of the input. With unit stride
and no padding, the number of valid starting positions along `h`
is `x.h - kernel.kh + 1`. The same calculation applies along `w`.

```tensy
conv2d(x[h w c], kernel[kh kw c c']) → [h' w' c']
    height = x.h - kernel.kh + 1
    width  = x.w - kernel.kw + 1
    for h' < height, w' < width: sum{kh kw c} for kh kw: x[h=h' + kh w=w' + kw] * kernel
```

At each output position `h' w'`, the indices `kh kw` give offsets
into the patch. Summing over the offsets and input channels `c`
leaves one value per output channel `c'`. Tensy recognizes this
pattern and emits a convolution for XLA.

For dilation two, use offsets `2 * kh` and `2 * kw`. The kernel now
spans `2 * (kernel.kh - 1) + 1` positions along `h`. The output length
along `h'` is therefore `x.h - 2 * (kernel.kh - 1)`. Apply the same
change along `w`.

## Shortest paths by repeated squaring

Let `road[i j]` be the cost of a direct trip from `i` to `j`, with zero
on the diagonal and infinity for missing roads. A route through `mid`
costs the sum of its two legs. Minimizing over `mid` picks the cheapest
route. This is matrix multiplication over the min-plus semiring.

```tensy
shortest(road[i j]) → [i j]
    fold hop < 3 with best = road:
        first = best{j → mid}
        rest  = best{i → mid}
        min{mid} for i j mid: first + rest
```

After one round, each entry covers paths of at most two edges.
The zero diagonal allows either leg to have length zero. The second
round covers four edges and the third covers eight. For a unique shortest
path between distinct vertices, increasing the cost of an edge on that
path by a small amount increases the total by the same amount.

## LoRA, rotary embeddings, CLIP and MAML

**LoRA** adds a trainable low-rank update to frozen weights. The
[attention function](#attention-over-time-and-space) doesn't change.

```tensy
lora(x[b t dim], qkv[j dim head d], out[head d dim], down[j dim rank], up[rank head d]) → [b t dim]
    attention(x, qkv + down *rank up, out)
```

**Rotary embeddings** split features into pairs. Each pair `k` rotates
by an angle proportional to position `t`, with a frequency that depends
on `k`. In the rotation matrix `[p p': …]`, `p` identifies the input
component of a pair and `p'` identifies the output component.

```tensy
rope(x[t d ...]) → [t d ...]
    pairs = x{d → (k p<2)}
    angle = for t k: t / 10000^(k / pairs.k)
    turn  = [p p': [cos(angle), sin(angle)], [-sin(angle), cos(angle)]]
    (pairs *p turn){(k p') → d}
```

There is one such matrix for every `t` and `k`, because `angle` has both. Batch and
heads pass through the `...`.

**CLIP** compares every image with every text. Renaming the text axis
to `b'` creates the matrix of similarities. Its diagonal contains the
matched pairs. The two log softmax terms normalize over texts for each
image and over images for each text.

```tensy
clip_loss(image[b d], text[b d], scale)
    z    = scale * image *d text{b → b'}
    pair = for b < z.b, b': b == b'
    -mean{b} sum{b'} pair * (logsoftmax{b'}(z) + logsoftmax{b}(z)) / 2
```

**Model-agnostic meta-learning (MAML)** optimizes an initialization.
Five gradient steps adapt the initial weights to a task. Differentiating
the loss after adaptation requires differentiating through those five
updates, including the gradient calculation in each one.

```tensy
error(w[d], x[i d], y[i]) = mean{i} (x *d w - y)^2

adapt(w[d], x[i d], y[i]) → [d]
    fold step < 5 with w = w: w - 0.1 * grad{w}(error)(w, x, y)

after_adapting(w[d], x[task i d], y[task i], x_new[task i d], y_new[task i])
    mean{task} for task: error(adapt(w, x, y), x_new, y_new)
```

## Shape checking and assertions

A function can have a shape error for every possible input, or only for
particular lengths. The distinction determines when Tensy can diagnose it.

### An axis that no longer exists

Save this example as `scores.tensy`. The reduction removes `d`, leaving
one total for each position along `i`. The softmax then asks for a feature axis that is gone.

```
scores(x[i d])
    total = sum{d} x
    softmax{d}(total)
```

```text
$ tensy check scores.tensy
scores.tensy:3:16: 'x' of softmax needs index 'd', but this is [i]float
```

The language server reports the same error in your editor.
Hovering over `total` shows its type, `[i]float`.

### A condition on the caller

```tensy
pooled(guess[b p], y[b p]) = mse(maxpool(guess), y)
```

The two inputs both use `p` for position. The subtraction inside `mse`
compares the **pooled** prediction with the target. For a prediction
of length 64 the target must have length 32. The compiler can describe
that requirement before either length is known.

```text
$ tensy shapes pooled.tensy
pooled(guess[b p], y[b p]) → float where y.p = guess.p // 2
```

`tensy check` evaluates functions with several sets of sample lengths.
The compiler tracks expressions such as `guess.p // 2` and simplifies
them to produce the `where` clauses shown by `tensy shapes` and the editor.
These summaries can omit constraints. Passing the check does not establish
that every possible input shape works.

### Explicit requirements

A function can state a restriction that the computation alone would
leave implicit or would never impose. This version of pooling requires
complete pairs, so it rejects an odd length instead of dropping the last entry.

```tensy
pool_pairs(x[p ...]) → [p ...]
    assert x.p % 2 == 0
    assert out.p == x.p // 2
    max{r} for p < x.p // 2, r < 2: x[p=2 * p + r]
```

The first assertion checks an input. The second checks the result, called
`out` here. When you run a program, Tensy compiles it for the actual input
shapes. With 17 entries the first assertion fails during compilation.
With 18 the result has 9 entries. Neither assertion runs on the device.
A condition such as `min{p} x > 0` depends on tensor data and cannot be
used in a compile-time assertion.

The same reasoning applies across calls. [U-Net](examples/unet.tensy)
halves its spatial resolution four times and doubles it on the way back.
Each skip connection requires matching positions, so the initial length
must be divisible by 16.

## From PyTorch and JAX

Each pair of expressions operates on the same inputs. In Tensy, names such as `d` and `t` identify the axes that the Python
expression selects by position. The array literal stacks along a new
axis or concatenates along an existing one.

| PyTorch / JAX | Tensy |
|---|---|
| `jnp.array([[1, 2], [3, 4]])` | `[i j: [1, 2], [3, 4]]` |
| `torch.stack([x, y])` | `[i: x, y]` |
| `torch.cat([x, y], -1)` | `[c: x, y]` |
| `F.pad(x, (1, 1))` | `[p: 0, x, 0]` |
| `x.sum(-1)` | `sum{d} x` |
| `softmax(z, -1)` | `softmax{s}(z)` |
| `einsum("btd,bsd->bts", q, k)` | `q *d k` |
| `x - mu[None, :, None, None]` | `x - mu` |
| `x[:, None] - x[None, :]` | `for i j: x - y`, where `y = x{i → j}` |
| `emb[tokens]` | `emb[vocab=tokens]` |
| `x[:, 5:10]` | `x{t[5:10]}` |
| `cross_entropy(z[:, :-1].mT, y[:, 1:])` | `mean{b t} xent(z{t[:z.t - 1]}, y{t[1:]})` |
| `x.view(B, T, H, C // H)` | `x{c → (h<8 d)}` |
| `F.one_hot(y, n)` | `for c < n: y == c` |
| `lax.scan(step, x0, layers)` | `fold l with x = x0:` |
| `tree_map(lambda p, g: p - lr * g, params, grads)` | `params - lr * grads` |
| `jax.grad(loss)(params, x)` | `grad{params}(loss)(params, x)` |
| `vmap(grad(loss), (None, 0))(params, x)` | `for b: grad{params}(loss)(params, x)` |

## Training a spiral classifier

The [spiral example](examples/spiral.tensy) assigns points in the plane to
one of two classes. The input `x[c n d]` holds coordinate `d` of point `n`
on spiral `c`. A record `Net` groups the network’s weights and biases.

```tensy
type Net
    wa : [d h]float
    ba : [h]float
    wb : [h h']float
    bb : [h']float
    wc : [h']float

net(x[d ...], p : Net) = tanh(tanh(x *d p.wa + p.ba) *h p.wb + p.bb) *h' p.wc

loss(p : Net, x[c n d]) = mean{c n} for c: log(1 + exp((1 - 2 * c) * net(x, p)))

train(p : Net, x[c n d]) → [step]Net
    trained, m, v = scan step < 1000 with p = p, m = 0, v = 0:
        g  = grad{p}(loss)(p, x)
        m' = 0.9 * m + 0.1 * g
        v' = 0.99 * v + 0.01 * g^2
        p - 0.01 * m' / (sqrt(v') + 1e-8), m', v'
    trained
```

The first product contracts the two coordinates `d` against the first
weight matrix. The next two products contract the hidden layers `h` and
`h'`. The result is a single score for each point. In the loss, `for c:`
makes the class number available, so `1 - 2 * c` gives the two classes
opposite signs.

`grad{p}(loss)` returns a record with the same fields as `p`. Arithmetic
on records applies to corresponding fields. Each step of `scan` updates
the parameters and two running estimates, `m` and `v`, of the first and
second moments of the gradient.

`scan` retains each step along a new axis. The example samples 100 of the
1,000 parameter sets and evaluates the classifier on a grid. Color shows
the predicted class and the bright dots mark the training points.

![A film in a terminal. Two regions of color wind around each other until each covers one of two spirals of points](docs/pictures/spiral.svg)

Run `tensy run examples/spiral.tensy` to display the sequence in a terminal.

## Flow matching on two spirals

In this example a network learns a velocity field that transports a cloud
of random points onto two spirals. Training starts with a point `x` on a
spiral and a noise sample. At time `t`, their interpolation `z` lies a
fraction `t` of the way from the noise to the point.

```tensy
# Where to move from z, if the clean point is x and the time left is 1 - t.
velocity(x, z, t)
    left = 1 - t
    (x - z) / (left if left > 0.05 else 0.05)

loss(p : Net, x[c n d], noise[c n d], t[n])
    z = t * x + (1 - t) * noise
    mean{c n d} (velocity(x, z, t) - velocity(clean(z, t, p), z, t))^2
```

The network `clean` predicts the endpoint from the current position, time
and class. The loss compares the velocity toward that estimate with the
velocity toward the known endpoint. The denominator has a lower bound
of 0.05 to limit amplification near the end of the trajectory.

```tensy
fit(p : Net) → [step]Net
    points, steps = 128, 4000
    trained, m, v = scan step < steps with p = p, m = 0, v = 0:
        x         = spiral(for c < 2, n < points: rand())
        noise     = for c n: cloud()
        t         = for n: rand()
        g         = grad{p}(loss)(p, x, noise, t)
        a, m', v' = muon.adam(g, m, v)
        p - 0.003 * (1 - step / steps) * a, m', v'
    trained
```

`rand()` draws a new number for every index and step around it, so each of
the 4,000 steps sees new points, times and noise. The run depends only on
the seed that you give it. [Random numbers](docs/grammar.md#random-numbers)
need no generator to pass around or keys to split.

During training, `t[n]` supplies a time per point. It broadcasts over class
`c` and coordinate `d`. During sampling, all points advance at the same
time, so `t` is a scalar.

```tensy
flow(z[c n d], p : Net) → [s c n d]
    steps = 100
    dt    = 1 / steps
    scan s < steps with z = z:
        t  = s * dt
        v  = velocity(clean(z, t, p), z, t)
        z' = z + dt * v
        v' = velocity(clean(z', t + dt, p), z', t + dt)
        z' if s == steps - 1 else z + dt * (v + v') / 2
```

Each step estimates a destination `z'` using the initial velocity. Heun’s
method then averages the velocities at the start and the estimated
destination. The final step uses the initial estimate directly. The
`scan` returns all 100 positions along `s`.

![A film in a terminal. A cloud of orange and blue points shrinks, starts to turn and becomes two thin spirals](docs/pictures/flow.svg)

[Run the full example](examples/flow.tensy) with `tensy run examples/flow.tensy seed=0`.
It trains for 4,000 steps and then generates 1,000 points.

## Forces from potential energy

For three bodies of equal mass, the gravitational potential energy is
a sum over pairs. The condition `i < j` counts each pair once. The force
on a body is the negative gradient of that energy with respect to its
position.

```tensy
potential(x[i d])
    y   = x{i → j}
    gap = for i j: sqrt(sum{d} (x - y)^2 if i ≠ j else 1)
    -sum{i j} for i j: 1 / gap if i < j else 0

simulate(x[i d], v[i d], dt) → [t i d]
    path, speed = scan t < 640 with x = x, v = v:
        v' = v - dt * grad{x}(potential)(x)
        x + dt * v', v'
    path
```

Each step updates velocity first, then uses the new velocity to update
position. The initial conditions in [the orbit example](examples/motion.tensy)
put all three bodies on the same figure-eight trajectory.

![A film in a terminal. Three comets, red, green and blue, follow each other around a figure eight](docs/pictures/motion.svg)

The second calculation differentiates through a simulation. The function
`throw` integrates a projectile’s motion with drag for 100 steps over two
seconds. To find an initial velocity `v` that reaches a target, `aim`
minimizes the squared distance between the final position and the target.

```tensy
miss(v[d], target[d]) = sum{d} (throw(v) - target)^2

aim(target[d]) → [d]
    fold step < 200 with v = (for d < 2: 5.0): v - 0.1 * grad{v}(miss)(v, target)
```

For a target on the ground 10 meters away, `aim` finds `[10.76, 14.39]`. That
throw lands within a tenth of a millimeter of the target.

## Elastic forces on a triangular mesh

A triangular mesh stores positions by vertex, but the elastic energy
is a sum over triangles. A vertex shared by several triangles receives
a force contribution from each one. Differentiating the sum assembles
these contributions at the vertices.

```tensy
neo_hookean(y[v d'<2], node[e a<3]&v, basis_grad[e a<3 d<2], mu, lam) → [e]
    f     = y[v=node] *a basis_grad
    det   = f[d'=0 d=0] * f[d'=1 d=1] - f[d'=0 d=1] * f[d'=1 d=0]
    norm2 = sum{d' d} f^2
    mu / 2 * (norm2 - 2) - mu * log(det) + lam / 2 * log(det)^2

stored(y[v d'<2], node[e a<3]&v, basis_grad[e a<3 d<2], area[e], mu, lam)
    area *e neo_hookean(y, node, basis_grad, mu, lam)

elasticity(x[v d<2], y[v d'<2], node[e a<3]&v, mu, lam)
    assert x.v == y.v
    area, basis_grad = poisson.triangle_geometry(x, node)
    energy, g        = value_and_grad{y}(stored)(y, node, basis_grad, area, mu, lam)
    energy, -g
```

`node[e a]` lists the three vertices of each triangle. The lookup
`y[v=node]` gathers their deformed positions. Contracting over `a`
with the reference basis gradients gives a deformation gradient `f`
for each triangle. Its determinant measures the change in area.

`stored` weights the energy density by reference area and sums over
triangles. The negative gradient with respect to `y` gives the elastic
force at every vertex. In the [beam simulation](examples/elasticity.tensy),
one end is fixed while the rest moves under gravity. Color shows strain.

![A film in a terminal. A beam falls, swings back and comes to rest, with the largest strain where it is clamped](docs/pictures/beam.svg)

The [Poisson example](examples/poisson.tensy) uses the same mesh geometry
in a conjugate gradient solver. Differentiating through the solve gives
the sensitivity of a temperature measurement to the heat source.

## The Mandelbrot set

For each complex number `c`, start with `z = 0` and iterate `z = z² + c`.
If the magnitude of `z` exceeds two, the sequence escapes. This program
counts iterations within that radius, stopping the count at 300.
The pairs `cr, ci` and `zr, zi` hold the real and imaginary parts.

```tensy
mandelbrot(cr, ci) → int
    zr, zi, steps = fold t < 300 with zr = 0, zi = 0, steps = 0:
        near = zr^2 + zi^2 ≤ 4
        zr^2 - zi^2 + cr if near else zr, 2 * zr * zi + ci if near else zi, steps + near
    steps
```

Put `for y x:` in front to get a picture. Give the coordinates one more index, and
the same function makes a film that zooms in.

```tensy
picture(cr[x], ci[y])          = for y x: mandelbrot(cr, ci)
zoom(cr[frame x], ci[frame y]) = for frame y x: mandelbrot(cr, ci)
```

![A film in a terminal that zooms into the edge of the Mandelbrot set, down to a spiral](docs/pictures/mandel.svg)

The result of `picture` has one count per pixel. The extra axis in
`zoom` selects a different coordinate grid for each frame. Run
`tensy run examples/mandel.tensy` to see the sequence in a color terminal.

## A sweep over learning rates

`descend` trains the [spiral network](#training-a-spiral-classifier) with
plain gradient descent. Put `for r:` in front, and it trains one network for each learning
rate, side by side.

```tensy
descend(p : spiral.Net, x[c n d], lr) → spiral.Net
    fold step < 300 with p = p: p - lr * grad{p}(spiral.loss)(p, x)

sweep(p : spiral.Net, x[c n d], lr[r]) → [r] = for r: spiral.loss(descend(p, x, lr), x)
```

```text
$ tensy run examples/sweep.tensy
lr [r=8]
0.001  0.0031623  0.01  0.031623  0.1  0.31623  1  3.1623
after [r=8]
0.71611  0.68897  0.66751  0.65318  0.6088  0.4424  0.055156  0.0056445
```

Every run starts from the same parameters and sees the same points.
The output keeps the axis `r`, so entry `r` is the final loss for
`lr[r]`. The prefix `spiral.` refers to definitions in the adjacent
file [spiral.tensy](examples/spiral.tensy).

[`sweep.plan`](examples/sweep.plan) draws these losses against the learning
rates, instead of the positions 0 to 7:

```text
out_1: plot x=lr
```

![The loss after training as a falling curve over learning rates from 0.001 to 3.162](docs/pictures/sweep.svg)

## Logging, memory and precision

A `.plan` file is a list of rules of the form `<path>: <settings>`. Each
path points to a value in the program and attaches logging, plotting,
scheduling or precision rules to it without changing the `.tensy` source.

For example, a loss often appears inside a gradient calculation several
calls deep in a training loop. Returning it for inspection would change
the signatures of the intervening functions. [`spiral.plan`](examples/spiral.plan)
refers to it by path, records gradient statistics and sets the precision
of the [spiral classifier](#training-a-spiral-classifier).

```text
g/loss[step=::10]:  log
g[step=::100]:      log rms
net:                storage bf16; compute bf16; accumulate f32
```

Run it with `tensy run examples/spiral.tensy examples/spiral.plan`.

| Concern | You decide | Settings | Changes the result? |
|---|---|---|---|
| **Logging** | which values to record | `log`, `log f` | no |
| **Plotting** | how axes map to a chart or image | `plot role=axis ...` | no |
| **Scheduling** | what to store, what to compute again and what has to run as one GPU call | `recompute`, `save`, `fused` | no |
| **Checking** | where to stop at the first NaN or overflow | `check` | no |
| **Precision** | how many bits each value gets | `storage`, `compute`, `accumulate` | yes, by rounding |

**Paths** list the chain of function calls and variable bindings from
`main` down to a value. In [`spiral.tensy`](examples/spiral.tensy),
`main` binds `nets = train(...)`, `train` binds `trained, m, v = scan ...`,
and inside the scan `g = grad{p}(loss)(p, x)` calls `loss`. The full path
to that loss is `main/nets/train/trained/g/loss`. Any trailing suffix is
enough to match it: `g/loss` means the `loss` computed inside `g = ...`,
and `g` means the gradient record itself. The slice `[step=::10]` selects
every tenth step of the enclosing loop. For a single run you can also pass
`--probe 'g/loss[step=::10]'` on the command line.

![The loss of 100 steps as a falling curve in a terminal](docs/pictures/loss.svg)

`log rms` applies the standard library’s root mean square function to
each field of the gradient record. It returns one number per field.
A user-defined function works here too.

**Return values and plotting.** A program’s top-level return value is not
always bound to a variable, so plans refer to it as `out` (or `out_0`,
`out_1`, … for multiple returns, and `out.field` for a record field).
Because a return value is already produced, plotting it needs only `plot`,
not `log`. [`band.plan`](examples/band.plan) plots the `[lr step spread]`
tensor returned by [`band.tensy`](examples/band.tensy) with one colored
curve per `lr` and a shaded `[low, mid, high]` band along `spread`:

```text
out: plot x=step hue=lr band=spread
```

Run it in the terminal or write a self-contained HTML page with `-o`:

```sh
tensy run examples/band.tensy examples/band.plan
tensy run -o band.html examples/band.tensy examples/band.plan
```

Without a `plot` rule, `tensy run` falls back to printing numbers (or its
default rendering for 1D arrays and `[frame row col rgb]` films). To plot
an intermediate value instead of a return value, combine `log` and `plot`,
for example `g/loss[step=::10]: log; plot x=step`.

The rule for `net` uses BF16 for storage and computation and FP32 for
accumulation. Rounding changes the final loss in this example from
1.7e-5 to 1.8e-5.

The backward pass through [GPT-2](examples/gpt2.tensy) needs intermediate
values from the forward pass. This rule trades additional computation for
lower peak memory by recomputing them.

```text
gpt2/x: recompute
```

With 8 layers, the loss and its gradients then need 22 MiB of working memory instead
of 102, and take 28% longer. The gradients are the same to the last bit.

The compiler reports a plan path that matches nothing. The [plan reference](docs/plan.md)
covers path matching, logging functions and the formats available for each operation.

## Call it from JAX and PyTorch

### JAX

The JAX bridge compiles Tensy functions via the `tensy` CLI and runs them
through XLA on CPU or GPU, inside `jax.jit`, `jax.grad`, and `jax.lax.scan`.
[Install the compiler](#try-it) and run `pip install './python[jax]'` from
the repository root.

```python
import jax, tensy

unet = tensy.load("examples/unet.tensy")
loss, grads = jax.jit(jax.value_and_grad(unet.loss))(params, x, y)
```

`params` and `grads` are dictionaries with one entry per field of the
weights record. Tensy supplies the backward computation used by
`jax.value_and_grad`. For batching, express the batch axis in Tensy,
for example with `for b:`. `unet.loss.inputs` lists the indices of every
input, and `unet.Weights.shapes(...)` the shape of every weight.
Pass a [plan](docs/plan.md) to `tensy.load`,
and pass `log=callback` or `log="run.jsonl"` to receive logged values
without changing return types. Tested with JAX 0.12.2.

### PyTorch

[`python/tensy_torch.py`](python/tensy_torch.py) compiles and executes
Tensy functions in-process via OpenXLA PJRT (`libtensy`) with autograd
support and no JAX dependency. Build the shared library with
`just install-lib` and install with `pip install -e './python[torch]'`.

```python
import torch, tensy_torch as tensy

unet = tensy.load("examples/unet.tensy")
loss = unet.loss(params, x, y)
loss.backward()
```

Records are nested dicts of `torch.Tensor` or `nn.Parameter`, and plans
with `log=` work the same way. Programs currently run on the CPU (GPU
tensors are copied there and back), and higher-order gradients are not
supported yet.

`tensy hlo` writes a program as [StableHLO](https://openxla.org/stablehlo), and
`tensy bind` writes a typed Go package.

`tensy profile` measures a program and says which paths take its time and memory,
forward and backward. `tensy.profile(step, params, x, y)` does the same for a whole
training step in JAX, on one or [several devices](docs/plan.md#profiling):

```text
  share    forward   backward     memory  path
  97.1%    8.04 ms      12 ms    106 MiB  loss/gpt2
  95.4%     7.9 ms    11.8 ms    106 MiB    x
  92.4%    7.64 ms    11.4 ms   98.1 MiB      block
  45.6%    3.94 ms    5.48 ms   34.0 MiB        r
  42.0%    3.58 ms    5.09 ms   27.0 MiB          mha
```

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

Save this as `distances.tensy`.

```tensy
main(x[i d])
    y = x{i → j}
    sqrt(for i j: sum{d} (x - y)^2)
```

`x{i → j}` renames the point axis of `x`. `for i j:` asks for every pair of
points, like `x[:, None] - x[None, :]`, while `d` keeps the coordinates aligned.
Give it the corners of a 3–4–5 triangle.

```text
$ tensy run distances.tensy x='[[0, 0], [3, 0], [0, 4]]'
0  3  4
3  0  5
4  5  0
```

Replace the last line with `x *d y` and run it again. You get
every dot product, just like `einsum("id,jd->ij", x, x)`.

Start `tensy repl` and open [localhost:8787](http://localhost:8787)
for an editor that plots the results.

## Bring your own data

Inputs can be `.csv`, `.npy` or `.npz` files. Their shapes set the lengths of
the axes, so there is nothing to configure. This `fit.tensy` is a linear
regression.

```tensy
misfit(w[d], x[i d], y[i]) = mean{i} (x *d w - y)^2

main(x[i d], y[i])
    start = for d: 0.0
    w     = fold step < 500 with w = start: w - 0.1 * grad{w}(misfit)(w, x, y)
    w
```

Run it on two CSV files with `tensy run fit.tensy x=x.csv y=y.csv`, or go back
and forth with NumPy.

```python
np.savez("data.npz", x=x, y=y)
subprocess.run("tensy run -o fit.npz fit.tensy data.npz".split(), check=True)
w = np.load("fit.npz")["w"]
```

## CPU and GPU benchmarks

Each benchmark evaluates a loss and all its parameter gradients.
The tables report execution and compilation time separately where
available. The JAX implementations use the framework’s convolution
operators.

| Milliseconds, lower is better | Run, JAX | Run, Tensy | Compile, JAX | Compile, Tensy |
|---|---:|---:|---:|---:|
| GPT-2, 4 layers | 1.82 | **1.74** | 160 | **136** |
| 1D U-Net | 1.62 | **1.03** | **221** | 230 |
| 1D UNETR | 1.68 | **1.51** | 398 | **343** |

For U-Net, Tensy expresses convolution gradients as matrix products.
On this CPU, the change reduces execution time and increases working
memory from 2.2 to 2.5 MiB. A JAX implementation using the same approach
takes 1.02 ms for U-Net and 1.47 ms for UNETR.

These are small models in `float32` on an Apple M5 Max CPU. Each time is the median of
three runs of `just compare`, which also checks every gradient against JAX in `float64`.
The largest relative difference is 4e-14.

On a GPU, an NVIDIA L4, we timed much larger models with `python -m bench.gpu`.

| Milliseconds, lower is better | Run, JAX | Run, Tensy | Memory, JAX | Memory, Tensy |
|---|---:|---:|---:|---:|
| GPT-2, 12 layers | 396 | 396 | 6.3 GiB | **4.0 GiB** |
| 1D U-Net | 38 | **32** | **628 MiB** | 633 MiB |
| 1D UNETR | 101 | **96** | 2.3 GiB | **2.0 GiB** |

One of three GPT-2 runs took 6% longer in Tensy than in JAX. For UNETR,
compilation took 75 seconds in Tensy and 25 in JAX. Both implementations
used full FP32 inputs for matrix products in these measurements.
[Plan settings](docs/plan.md#f32-on-a-gpu) can enable TF32 for selected products.

## Further reading

Tensy is an experimental language distributed under the [MIT license](LICENSE).
The syntax and compiler are still evolving. The examples in this repository
use the same version of the language as the compiler.

- [Install Tensy](#try-it) and run a distance calculation on three points.
- [Follow the tour](docs/tour.md) from pairwise distances to attention and gradient descent.
- Consult the [language reference](docs/grammar.md) and [plan reference](docs/plan.md).
- Read complete models such as [GPT-2](examples/gpt2.tensy), [U-Net](examples/unet.tensy),
  [mixture of experts](examples/moe.tensy), [diffusion](examples/diffusion.tensy)
  and [LeJEPA](examples/lejepa.tensy).
- [Report a problem or describe a use case](https://github.com/colemanbroad/tensy/issues/new?template=feedback.md).
