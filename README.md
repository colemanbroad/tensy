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

loss(p : Net, x[c n d]) = mean{c n} for c: log(1 + exp((1 - 2 * c) * net(x, p)))

train(p : Net, x[c n d]) → [step]Net
    trained, m, v = scan step < 1000 with p = p, m = 0, v = 0:
        g  = grad{p}(loss)(p, x)
        m' = 0.9 * m + 0.1 * g
        v' = 0.99 * v + 0.01 * g^2
        p - 0.01 * m' / (sqrt(v') + 1e-8), m', v'
    trained
```

`*d` means multiply and sum over `d`. In the loss, `for c:` lets you use `c` as a
number, 0 for points of the first class and 1 for the second. `scan` repeats the
update and passes `p`, `m` and `v` on to the next step. `p` holds every weight of
the network, and `g`, `m` and `v` have the same fields. You write the update once,
with no `tree_map` in sight.

`train` returns the network after every step, not just the last one. So you can
watch it learn.

The rest of [the file](examples/spiral.tensy) makes two spirals of points and
asks 100 of these networks which one each spot belongs to. The bright dots are the
points they learn from.

![A film in a terminal. Two regions of color wind around each other until each covers one of two spirals of points](docs/pictures/spiral.svg)

Compiling, 1,000 training steps and all 100 pictures take **0.17 seconds** on an
Apple M5 Max. Then `tensy run` plays them in your terminal.

## Math, logging, scheduling and quantization are separate concerns

A training script often does four jobs at once. The model fills up with `.item()`
calls, `checkpoint(...)` wrappers and `autocast` blocks, so changing how it runs means
editing what it computes. A Tensy program is only the math. The rest goes into a plan, a
short file that points into the program by name. This is
[`spiral.plan`](examples/spiral.plan), for the
[spiral network](#a-neural-network-trained-by-one-command):

```text
g/loss[step=::10]:  log
g[step=::100]:      log rms
net:                storage bf16; compute bf16; accumulate f32
```

Run it with `tensy run examples/spiral.tensy examples/spiral.plan`.

| Concern | You decide | Settings | Changes the result? |
|---|---|---|---|
| **Logging** | which values to look at | `log` | no |
| **Scheduling** | what to store and what to compute again | `recompute`, `save`, `layout` | no |
| **Quantization** | how many bits each value gets | `storage`, `compute`, `accumulate` | yes, by rounding |

Each line starts with the path of a value, the functions and variables that lead to it.
The loss of this network is `main/nets/train/trained/g/loss`, and the end of a path is
enough, so `g/loss` will do. The names in your math are the names in your logs.

**Logging.** `g/loss` is what `loss` returns in the line that computes `g`, and
`[step=::10]` keeps every tenth step, like a slice in Python. You can read any
variable of any function this way. For a quick look without a file, use
`--probe 'g/loss[step=::10]'`.

![The loss of 100 steps as a falling curve in a terminal](docs/pictures/loss.svg)

`g` holds the gradients of all weights, which would fill pages. `log rms` passes each of
them through `rms` first, a function of one line in the standard library, and returns one
number per weight. You can name your own functions there too.

**Quantization.** The last line rounds everything in the network to 16 bits, but still
adds up in 32. The network still gets every point right, and its loss ends at 1.8e-5
instead of 1.7e-5. You can choose `bf16`, `f32` or `f64` for each path. Integer formats
such as `int8` aren't there yet.

**Scheduling.** Training [GPT-2](examples/gpt2.tensy) stores what every layer computed
for the backward pass. With this line, it computes the layers again instead.

```text
gpt2/x: recompute
```

With 8 layers, the loss and its gradients then need 22 MiB of working memory instead
of 102, and take 28% longer. The gradients are the same to the last bit.

None of this touches the model, so you can keep several plans and compare them. And a
line for a path that doesn't exist is an error, so renaming a function can't silently
switch off its settings. Your editor shows that while you type. The details are in
[plans](docs/plan.md).

## Turn noise into data

Image generators like Stable Diffusion 3 start with pure noise and move it, step by
step, until it is a picture. That is called flow matching. To learn it, mix each data
point `x` with noise, and train a network to guess `x` from the mix.

```tensy
# Where to move from z, if the clean point is x and the time left is 1 - t.
velocity(x, z, t)
    left = 1 - t
    (x - z) / (left if left > 0.05 else 0.05)

loss(p : Net, x[c n d], noise[c n d], t[n])
    z = t * x + (1 - t) * noise
    mean{c n d} (velocity(x, z, t) - velocity(clean(z, t, p), z, t))^2
```

`clean` is the network. It knows which of two spirals `c` a point should end on. Every
point `n` gets its own time, from 0 for noise to 1 for data. `t` has the axis `n`, so it
lines up with the points. In PyTorch you'd write `t[None, :, None]`.

Now start with fresh noise and follow the velocity.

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

Here `t` is one number for all points, and `clean` and `velocity` take that just as
well. Each step averages the velocities at its two ends, which is Heun's method. `scan`
keeps the points after every step, so you can watch them find their places.

![A film in a terminal. A cloud of orange and blue points shrinks, starts to turn and becomes two thin spirals](docs/pictures/flow.svg)

[The whole file](examples/flow.tensy) takes 1.9 seconds, compiling included. It trains
for 4,000 steps, moves 1,000 points and draws the film. On average, the points end within
0.015 of their spiral, which has a radius of 1.

## Write the energy, get the motion

Three equal masses pull on each other. You write their energy, `grad` turns it
into forces, and `scan` takes one time step after another.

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

From just the right start, all three chase each other around a figure eight. Each
leaves a trail that fades.

![A film in a terminal. Three comets, red, green and blue, follow each other around a figure eight](docs/pictures/motion.svg)

**Now run it backwards.** `throw` is another small simulation. It says where a
ball is after two seconds of flight with air drag. How do you throw it to hit a
target? Ask for the gradient of the miss, through all 100 steps of the flight.

```tensy
miss(v[d], target[d]) = sum{d} (throw(v) - target)^2

aim(target[d]) → [d]
    fold step < 200 with v = (for d < 2: 5.0): v - 0.1 * grad{v}(miss)(v, target)
```

For a target on the ground 10 meters away, `aim` finds `[10.76, 14.39]`. That
throw lands within a tenth of a millimeter. Compiling, the orbit and the aiming
take 0.09 seconds together.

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
    k    = z[j=1]{t → t'}
    v    = z[j=2]{t → t'}
    mask = for t < x.t, t' < x.t: t' ≤ t
    a    = softmax{t'}(q *d k / sqrt(q.d) if mask else -inf)
    a *t' v *{head d} out
```

`{t → t'}` gives the times of the keys and values a second name. So each time `t`
can score every time `t'`, and the mask hides the future. `q.d` is the length of
`q` along `d`. Nothing gets transposed, because no axis has a position to be in. The batch
`b` appears only in the signature. The heads come along on their own until the last
line sums them away.

**You choose what to attend over by renaming it.** The
[standard library](examples/stdlib.tensy) has a general `attn(q, k, v)`, which
compares queries with keys along their features `d`. Any other name that both share
stays lined up. Where the keys have a name that the queries don't, each query looks
at all of it. This video model uses that twice.

```tensy
index
    b     : Batch     # clip
    t h w : Position  # frame, row and column
    d     : Channel   # feature

video_block(x[b t h w d]) → [b t h w d]
    # Every frame t looks at all frames t', one pixel at a time.
    frames = x{t → t'}
    y      = x + attn(x, frames, frames)
    # Every pixel h w looks at all pixels h' w', one frame at a time.
    pixels = y{h w → h' w'}
    y + attn(y, pixels, pixels)
```

`frames` is the same video, except that its time axis is called `t'`. That is the
only name `x` doesn't have, so the first `attn` runs over time and `b`, `h` and `w`
stay lined up. In `pixels` the new names are `h'` and `w'`, so the second one runs
over the whole picture and `t` stays lined up.

In PyTorch you'd reshape the other axes into the batch, attend, reshape back, and
do it again for the next axis. And if you can afford to let every pixel look at
every pixel of every frame, that's one step with `x{t h w → t' h' w'}`.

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
group_norm(x[b c h w])    = znorm{(k h w)}(x{c → (g<32 k)}, 1e-5){(g k) → c}
```

`znorm` is an ordinary function from the standard library. It subtracts the mean
and divides by the standard deviation along one axis `i`. The braces say what
`i` stands for, and it can be several axes at once. Group norm splits `c` into
32 groups `g` of `k` channels, then puts them back.

## A gradient for every example

Private training clips each example's gradient before averaging, so no single
example can pull too hard. PyTorch and JAX usually hand you the average, with
the individual gradients already gone. Getting them back takes something like
`vmap(grad(sq_err), in_axes=(None, 0, 0))`.

```tensy
sq_err(w[d], x[d], y) = (x *d w - y)^2

clipped_grad(w[d], x[b d], y[b]) → [d]
    g    = for b: grad{w}(sq_err)(w, x, y)
    size = sqrt(sum{d} g^2)
    mean{b} g / (size if size > 1 else 1)
```

`sq_err` is written for one example. `for b:` asks for its gradient at every
`b`, so `g` has shape `[b d]`. The next two lines measure each gradient, shrink
the ones longer than 1, and average. Put `mean{b}` in front of `for b:` and you
get the ordinary batch gradient. The `for b:` line works just as well when `w` is
a whole struct of parameters, like GPT-2's.

## Graphs without a graph library

In a graph, each node has its own number of neighbors. List the edges, and
that stops being a problem.

```tensy
neighbor_mean(x[v d], src : [e]&v, dst : [e]&v) → [v d]
    total = for v < x.v: sum{e} x[v=src] * (dst == v)
    count = for v < x.v: sum{e} (dst == v)
    total / (count if count > 0 else 1)
```

Edge `e` goes from node `src` to node `dst`. The type `&v` says that these
numbers point at nodes, so `x[v=src]` looks up a feature vector for every edge.
Each sum adds up the edges that arrive at `v`. It reads like a loop over all
nodes and edges, but compiles to a single scatter over the edges.

[GCN, GAT and EGNN](examples/graph.tensy) are written the same way, and
[padded sequences](examples/sequences.tensy) use a mask like the one above.

## Finite elements without the assembly

The fiddly part of a finite element code is assembly, which adds the
contribution of every triangle to one big sparse matrix. Here you write the
energy of the triangles, and that's all.

```tensy
neo_hookean(y[v d'<2], node : [e a<3]&v, basis_grad[e a<3 d<2], mu, lam) → [e]
    f     = y[v=node] *a basis_grad
    det   = f[d'=0 d=0] * f[d'=1 d=1] - f[d'=0 d=1] * f[d'=1 d=0]
    norm2 = sum{d' d} f^2
    mu / 2 * (norm2 - 2) - mu * log(det) + lam / 2 * log(det)^2

stored(y[v d'<2], node : [e a<3]&v, basis_grad[e a<3 d<2], area[e], mu, lam)
    area *e neo_hookean(y, node, basis_grad, mu, lam)

elasticity(x[v d<2], y[v d'<2], node : [e a<3]&v, mu, lam)
    assert x.v == y.v
    area, basis_grad = poisson.triangle_geometry(x, node)
    energy, g        = value_and_grad{y}(stored)(y, node, basis_grad, area, mu, lam)
    energy, -g
```

A mesh is a graph too. `node` lists the three corners `a` of every triangle `e`,
and `y[v=node]` looks up where they are. `f` says how each triangle is
stretched, `neo_hookean` turns that into the energy of rubber, and `stored` adds
it up. The gradient goes back through the lookup and adds up the forces wherever
triangles share a corner. That was the assembly.

Clamp one end of a rubber beam and let go. The forces move the other vertices, and
the beam swings under its own weight until friction brings it to rest. The colors
show the strain.

![A film in a terminal. A beam falls, swings back and comes to rest, with the largest strain where it is clamped](docs/pictures/beam.svg)

Those are 256 triangles and 8,000 steps in 0.27 seconds, compiling included. The
[Poisson solver](examples/poisson.tensy) works the same way with conjugate
gradients. You can differentiate through the whole solve, say to find the heat
source behind the temperatures you measured.

## Try eight learning rates at once

`descend` trains the [spiral network](#a-neural-network-trained-by-one-command) with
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
0.67754  0.6674  0.65491  0.63881  0.5728  0.41325  0.088655  0.010078
```

Eight networks take 0.17 seconds, compiling included. One takes 0.09. The network
itself is in another file, `spiral.tensy`. Put the name of that file in front of its
functions and types. There is nothing to import.

## Write the definition, get the fast version

This is what a convolution means, spelled out with positions. Slide a kernel
over an image, multiply, and sum.

```tensy
conv2d(x[h w c], kernel[kh kw c c']) → [h' w' c']
    rows = x.h - kernel.kh + 1
    cols = x.w - kernel.kw + 1
    for h' < rows, w' < cols: sum{kh kw c} for kh kw: x[h=h' + kh, w=w' + kw] * kernel
```

The compiler recognizes the pattern and hands XLA a single convolution. So you
can change the definition without looking for the right argument. Read `x` at
`h' + 2 * kh` and `w' + 2 * kw`, adjust `rows` and `cols`, and the convolution is
dilated.

## Write it for one point

The Mandelbrot set asks how long a point of the plane stays near zero when you
square it and add it again and again. So write that loop for one point.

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

All of these pictures are plain text. `tensy run` draws any large enough result
this way, in every terminal with colors and even over `ssh`. If there are more than
ten pictures, they play as a film.

## Shortest paths, which `einsum` can't do

Multiply two matrices, but add where you would multiply and take the smallest
where you would sum. That finds the best way from `i` to `j` through any town
`mid`.

```tensy
shortest(road[i j]) → [i j]
    fold hop < 3 with best = road:
        first = best{j → mid}
        rest  = best{i → mid}
        min{mid} for i j mid: first + rest
```

Every round doubles how many roads a path can take, so three rounds cover eight.
And the gradient of a distance tells you the route. It is 1 for every road on
the way and 0 for the others.

## Small ideas stay small

**LoRA** adds a trainable low-rank update to frozen weights. The
[attention function](#attention-without-the-reshaping) doesn't change.

```tensy
lora(x[b t dim], qkv[j dim head d], out[head d dim], down[j dim rank], up[rank head d]) → [b t dim]
    attention(x, qkv + down *rank up, out)
```

**Rotary embeddings** tell attention where each token is. They split the features
into pairs and turn each pair by an angle that grows with the position `t`. So write
the rotation matrix the way you would on paper. `[p p': …]` says that `p` counts its
rows and `p'` its columns.

```tensy
rope(x[t d ...]) → [t d ...]
    pairs = x{d → (k p<2)}
    angle = for t < x.t, k < pairs.k: t / 10000^(k / pairs.k)
    turn  = [p p': [cos(angle), sin(angle)], [-sin(angle), cos(angle)]]
    (pairs *p turn){(k p') → d}
```

There is one such matrix for every `t` and `k`, because `angle` has both. Batch and
heads pass through the `...`.

**CLIP** matches images with texts. It needs a softmax over the texts and one
over the images, so you name them.

```tensy
clip_loss(image[b d], text[b d], scale)
    z    = scale * image *d text{b → b'}
    pair = for b < z.b, b' < z.b': b == b'
    -mean{b} sum{b'} pair * (logsoftmax{b'}(z) + logsoftmax{b}(z)) / 2
```

**Learning to learn** looks for weights that adapt to a new task in five steps.
The gradient of `after_adapting` goes through all five, and each of them already
contains a `grad`.

```tensy
error(w[d], x[i d], y[i]) = mean{i} (x *d w - y)^2

adapt(w[d], x[i d], y[i]) → [d]
    fold step < 5 with w = w: w - 0.1 * grad{w}(error)(w, x, y)

after_adapting(w[d], x[task i d], y[task i], x_new[task i d], y_new[task i])
    mean{task} for task: error(adapt(w, x, y), x_new, y_new)
```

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
It also says what an index is for. Hover over `b` in the signature of
[`unet`](examples/unet.tensy), and you see that only batch norm needs it: `mean{i}`
in `znorm`, through `level` → `dconv` → `bnrelu`.

Lengths are part of this too. Here the prediction has half as many places as the target:

```
loss(guess[b p], y[b p]) = mse(maxpool(guess), y)
```

```text
loss.tensy:1:18: 'p' has two lengths here: y.p is guess.p // 2. If you mean that, write: assert y.p == guess.p // 2
```

The checker also works out which sizes a function takes and returns. Here are
two of the lines it prints for U-Net and the standard library.

```text
$ tensy shapes examples/stdlib.tensy examples/unet.tensy
maxpool(x[p ...]) → [p ...]float where out.p = x.p // 2
unet(x[b p c], w : Weights) → [b p k]float where x.p % 16 = 0 and …
```

The first rule is an assertion in the source, since a reader would expect both `p` to be
equally long. Nobody wrote the last one down. This U-Net halves its signal four times and
joins every level with a skip connection on the way back up. That only works if
the length is a multiple of 16.

## What you already know, by name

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
    sqrt(for i j: sum{d} (x - y)^2)
```

`x{i → j}` is `x` with its rows called `j`. `for i j:` asks for every pair of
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
    start = for d < x.d: 0.0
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

## Call it from JAX

Keep your training loop, and write only the model in Tensy. After `pip install './python[jax]'`,
the functions of a file work inside `jax.jit` and `jax.grad`.

```python
import jax, tensy

unet = tensy.load("examples/unet.tensy")
loss, grads = jax.jit(jax.value_and_grad(unet.loss))(params, x, y)
```

`params` is a dict with one entry per field of the record, and so is `grads`. Tensy
writes the gradient, so JAX never looks inside. Instead of `jax.vmap`, put `for b:` in
the program. A [plan](docs/plan.md) goes behind the file, as in
`tensy.load("gpt2.tensy", "gpt2.plan")`. This is new and only tested with JAX 0.12.2.

`tensy hlo` writes the program as [StableHLO](https://openxla.org/stablehlo), and
`tensy bind` writes a typed Go package.

## Is it fast?

XLA does the heavy lifting. Here is the loss with all its gradients, next to JAX with
its own convolutions.

| Milliseconds, lower is better | Run, JAX | Run, Tensy | Compile, JAX | Compile, Tensy |
|---|---:|---:|---:|---:|
| GPT-2, 4 layers | 1.82 | **1.74** | 160 | **136** |
| 1D U-Net | 1.62 | **1.03** | **221** | 230 |
| 1D UNETR | 1.68 | **1.51** | 398 | **343** |

The U-Net gains the most, because its gradients are products of matrices here. A CPU
does those faster than the convolutions that JAX asks for, although they need more
working memory, 2.5 MiB instead of 2.2. If you tune JAX by hand in the same way, it
catches up, with 1.02 ms for the U-Net and 1.47 ms for UNETR. In Tensy you write what
a convolution means and leave that choice to the compiler.

These are small models in `float32` on an Apple M5 Max CPU. Each time is the median of
three runs of `just compare`, which also checks every gradient against JAX in `float64`.
The largest relative difference is 4e-14.

On a GPU, an NVIDIA L4, we timed much larger models with `python -m bench.gpu`.

| Milliseconds, lower is better | Run, JAX | Run, Tensy | Memory, JAX | Memory, Tensy |
|---|---:|---:|---:|---:|
| GPT-2, 12 layers | 396 | 396 | 6.3 GiB | **4.0 GiB** |
| 1D U-Net | 38 | **32** | **628 MiB** | 633 MiB |
| 1D UNETR | 101 | **96** | 2.3 GiB | **2.0 GiB** |

Times still vary there. One of the three GPT-2 runs was 6% slower than JAX. Compiling
takes longer than in JAX, for UNETR 75 seconds instead of 25. Both use all 32 bits here.
By default, JAX rounds the inputs of products to fewer bits on this GPU, which is faster
and less accurate. In Tensy you [turn that on by path](docs/plan.md#f32-on-a-gpu).

## Where to next

Tensy is a research project. The syntax still changes, and there are no
prebuilt downloads yet. It's ready for you to play with and argue about, under the
[MIT license](LICENSE).

- **[Take the short tour](docs/tour.md)** to go from triangles to attention.
- **[Read the whole language](docs/grammar.md)**. It fits on a few screens.
- **Read a model you know**, like [GPT-2](examples/gpt2.tensy),
  [U-Net](examples/unet.tensy), [mixture of experts](examples/moe.tensy),
  [diffusion](examples/diffusion.tensy), [a VAE](examples/vae.tensy) or
  [DQN](examples/dqn.tensy).
- **Read something newer**, like [Muon](examples/muon.tensy), which trains the spiral
  network in half of Adam's steps, [DeepSeek's sparse attention](examples/csa.tensy),
  [linear attention, Mamba and Gated DeltaNet-2](examples/attention.tensy) in one file, or
  [LeJEPA](examples/lejepa.tensy).
- **[Tell us what confused you](https://github.com/colemanbroad/tensy/issues/new?template=feedback.md)**,
  or what you wanted to write and couldn't.
