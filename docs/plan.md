# Plans

A program defines a computation. A plan refers to values in that program
by name and specifies what to record or plot, which intermediates to retain for
the backward pass, how to arrange axes in memory and which numeric formats
to use. The same program can run with several plans.

Precision settings introduce rounding, so record the plan alongside the
program and inputs when reproducing a numerical result.

## A first plan

Save this as `project.tensy`.

```tensy
project(x[b i], w[i o])
    h = x *i w
    sum{o} h

main() = project(for b < 2, i < 3: b + i / 3, for i < 3, o < 5: sin(i + 3 * o))
```

Save this as `project.plan`.

```text
*:          f32                                             # 32 bits, unless a line below says otherwise
project/h:  storage bf16; compute bf16; accumulate f32      # one product in 16 bits
project/h:  log; log rms                                    # look at it, and at its typical size
```

`tensy run project.tensy project.plan` prints the result and the logged values. The
product takes BF16 operands and adds up in FP32. Binding it to `h` rounds it to BF16,
and widening it later can't recover the discarded bits.

## Lines

A line is a path, a colon, and settings separated by `;`. A `#` starts a comment.
There are two kinds of paths:

- **Inner paths** ([Paths](grammar.md#paths)) list the chain of function calls and
  variable bindings from the entry function down to a value, separated by `/`.
  The end of a path is enough to match it: `mlp` matches every call to `mlp` or
  binding of that name, while `g/loss` means the `loss` computed inside `g = ...`
  (the tail of `main/nets/train/trained/g/loss`). `*` matches one name, `**` any
  number and `(a|b)` either name.
- **Return paths** refer to what the entry function returns, even when the last
  line is an unnamed expression: `out` for a single return value, `out_0`, `out_1`,
  … for multiple return values, and `out.field` (or `out_0.field`) for a record field.

| Setting | What it does | Changes the result? |
| --- | --- | --- |
| `log` | Also returns the value | no |
| `log f` | Returns `f` of the value | no |
| `plot role=axis ...` | Maps tensor axes to visual roles for rendering | no |
| `recompute`, `save` | Computes loop steps again in the backward pass, or stores them | no |
| `fused` | Fails if an attention can't run [as one call on a GPU](#fused-attention-on-a-gpu) | no |
| `check` | Stops at the first [NaN, overflow or wrong position](#finding-nan-and-overflow) and names its path | no |
| `storage`, `compute`, `accumulate` | [Rounds](#choosing-formats) to a format | yes |

A line that fits nothing in the program is an error, and so is a line with a setting
that has no use there, such as `recompute` for a value without a loop.

`tensy run`, `tensy hlo` and `tensy bind` take any number of plans behind the program.
If two lines disagree, the later one wins. `tensy check project.tensy project.plan`
finds the lines that fit no function, without running anything.

There are no variables, conditions or expressions in a plan. Anything that needs them
is math, and belongs in a function. Lengths, learning rates and data are arguments of
`main`.

## Logging

`g/loss[step=::10]: log` returns the loss of every tenth step of a loop. The brackets
pick entries of any index, either one as in `[layer=-1]` or a slice as in Python.
Steps that you leave out take no memory.

`log f` passes the value through a function with one argument, and only keeps what it
returns. The standard library has `rms(x[(i)]) = sqrt(mean{i} x^2)`, the typical size of
the entries. A function of your own works too, with its file in front if it isn't in the
program itself. For a record, such as the gradients of all weights, the function gets one
field at a time. Inside `for b:`, it gets the value for one `b`, as if you had called it
there. It computes in the format of the inputs, so a value in 16 bits is measured in 32.

`--probe 'g/loss[step=::10]'` is the same as a line with `log`, for a quick look.

From Python, say where the values go with `tensy.load(file, plan, log=...)`. It takes a
function that gets a dict for each call, or a path such as `"run.jsonl"` that gets a line
for each call, after what is already in the file. What your functions return stays the
same. To keep whole arrays, pass a function that saves them.

An entry has no step number of its own, and with JAX the order of the entries isn't
guaranteed. If a training step counts its steps, as in `t = s.t + 1`, then `step/t: log`
puts the number in each entry.

## Plotting

`plot` maps a tensor's named axes to visual roles while keeping the original
axis names for labels, legends and sliders. It only describes how to draw a
value and never changes the computation.

- **On a return value (`out`, `out_0`, `out_1`, …):** write `plot` on its own.
  The value is already returned, so `log` is not needed. Without a `plot` rule,
  `tensy run` falls back to printing numbers (or its default terminal view for
  1D arrays and `[frame row col rgb]` films).
- **On an intermediate value (`g/loss[step=::10]`):** combine `log` and `plot`.
  `plot` never implies `log`, so an inner `plot` requires a matching `log` rule.

```text
out:               plot x=step hue=lr band=spread
out_1:             plot frame=frame y=row x=col rgb=rgb
out_2:             plot x=rate
g/loss[step=::10]: log; plot x=step
```

| Role | Meaning |
| --- | --- |
| `x` | Horizontal axis (curve when alone, image/heatmap with `y`) |
| `y` | Vertical axis of a 2D heatmap or image |
| `rgb` | Color channels of an image (must have length 3) |
| `hue` | Separate colored curves or scatter groups |
| `band` | Shaded envelope around a curve (must have length 3: low, middle, high) |
| `xy`, `point` | 2D scatter coordinates (`xy` must have length 2) along `point` |
| `row`, `col` | Small-multiple facet grid (`col` wraps automatically when `row` is omitted) |
| `frame` | Animation axis (terminal playback or HTML play/scrubber controls) |

**Values instead of positions.** In the third line above, the result has an index `r`
but none called `rate`, so `rate` is a value of the program: the one learning rate for
each `r`. The axis then shows those numbers instead of the positions 0, 1, 2, …. This works
for `x`, `y`, `hue`, `row`, `col` and `frame`, with any value or input of `main` that has
numbers along just one index of what is drawn. `out: plot y=height x=across` names the rows and columns
of an image this way, and `x=time` can take a number that every step of a loop computes.

- The plan only points to the value, and Tensy computes it. It needs no `log`, because
  `tensy run` reads it for the plot alone and neither prints nor saves it.
- If two values fit, write more of the path, as in `x=main/rate`. An index and a value
  with the same name are an error too, so that a new name can't change a plot unnoticed.
- A curve has its points where the numbers say, from left to right in any case, on a
  logarithmic axis if they are spaced like 1, 10, 100. Numbers in a file keep their order. An image keeps its rows and columns where they are, evenly spread.

Plots perform no math: just as `rgb` expects a length-3 axis built in Tensy,
`band` expects a length-3 `[low, mid, high]` axis computed in your program
(for example `[spread: m - s, m, m + s]` in `examples/band.tensy`). Every axis
of a plotted tensor must be assigned a role or reduced to one entry with a slice
such as `[batch=0]`; unmapped axes and wrong lengths (`rgb`, `band`, `xy`) are
compile-time errors.

`tensy run` renders plots in the terminal, and `tensy run -o report.html` writes
a self-contained interactive HTML page with hover readouts, switches for logarithmic
axes and frame controls. All frames share their limits. Curves with few entries show
a dot at each of them: up to about 50 on the page, 27 if it has several panels, and
about 24 in a terminal with 80 columns.

## Finding NaN and overflow

```text
gpt2: check
```

This stops the program at the first value at or below `gpt2` that becomes NaN or
infinite, also in the backward pass, and says where that was:

```text
the backward pass of loss/gpt2/x/block/mlp is NaN at step 3 of loss/gpt2/x
```

`*: check` looks at everything, including the inputs, whose positions also have to lie
inside their index: `the input tk has a position outside 0 to 50256`. It works with `tensy run` and from
JAX and PyTorch, inside `jax.jit` as well. A loop stops at the step that went wrong, and no
results come back. "First" follows the order in which the program computes its values.

Some numbers are bad on purpose, and don't count:

- entries that an `if` leaves out, as `log(x)` in `log(x) if x > 0 else 0`,
- infinity that comes from an `inf` in the program, as attention uses to hide pairs. NaN
  counts there too,
- whole numbers that wrap around inside `hash` and `mix`. Everywhere else, one that needs
  more than 64 bits stops the program, or more than 32 where JAX takes a result as `int32`.
  So does dividing one by 0, as `randint(n)` does for `n = 0`.

Only values that leave their path are looked at, so `size = sqrt(x) / n` is one place, not
two. The check reads each of them once more. On a CPU, small models took 1.6 to 2 times as
long with it, so leave it out once all is well.

## Profiling

`tensy profile` runs a function with random inputs and says which paths take its time and
memory. It is a command and not a setting, since it doesn't change the program. It takes the
options of `tensy hlo` and any plans:

```sh
tensy profile --fn loss --grad p --dims b=8,pos=128,dim=256,h=4,c=64,f=1024,vo=128,l=4 examples/gpt2.tensy
```

```text
20.7 ms per call: products 53%, communication 0%, other operations 45%, between operations 2%
memory: arguments 12.3 MiB, results 12.3 MiB, in between 106 MiB

  share    forward   backward     memory  path
  97.1%    8.04 ms      12 ms    106 MiB  loss/gpt2
  95.4%     7.9 ms    11.8 ms    106 MiB    x
  92.4%    7.64 ms    11.4 ms   98.1 MiB      block
  45.6%    3.94 ms    5.48 ms   34.0 MiB        r
  42.0%    3.58 ms    5.09 ms   27.0 MiB          mha
  19.6%     1.6 ms    2.45 ms   13.0 MiB            q
  15.7%    1.55 ms    1.68 ms   14.0 MiB            attn_masked
  …
```

Each line includes those below it, and paths under 1% are left out. To profile your own
training step from JAX, with its data, optimizer and all of its devices:

```python
print(tensy.profile(step, params, tokens, targets))
```

What several devices send each other is then listed too, with the values that cause it:

```text
between devices:
   4.6%   0.932 ms   3.01 MiB  all-reduce for the backward pass of loss/gpt2/x/block/mlp, …
```

- XLA merges operations. The time of merged ones counts for the path of the last.
- Operations that run at the same time share it, so the times add up to those of a call.
- Memory is what the program needs besides its arguments and results. XLA stores several
  values in the same place, one after the other. The place counts for the largest of them.
- Your own JAX code appears under `JAX`, by the names that `jax.named_scope` gives.

The command uses JAX from the current Python, or fetches it with `uv`. XProf shows the same
paths, with `grad/` before the backward ones.

## Recomputing

`recompute` repeats the steps of a loop in the backward pass instead of storing
their values. It covers every loop at or below its path, and the innermost line
decides. For the GPT-2 example with 8 layers, `gpt2/x: recompute` lowers the
workspace from 102 to 22 MiB and takes 28% longer. `save` is the default, and is there to
exclude a part of a larger scope.

`tensy hlo --dump-plan` prints for each loop which of the two it gets, as a plan.
`tensy hlo --summary` prints how many operations of each kind it has, how much each
loop saves for the gradient, and the largest values.

## Choosing formats

| Setting | What it controls |
| --- | --- |
| `storage` | Rounding at bindings, function parameters and returns, including floating fields of records |
| `compute` | Floating arithmetic and rounding of contraction operands |
| `accumulate` | Reduction and contraction result types, including sums, means and dots |

Each accepts `bf16`, `f32` or `f64`. A format by itself sets all three.
The default is FP32. The flag `--f64` of `tensy hlo` and `tensy bind` sets the host
interface and default precision to FP64. A plan changes internal precision while inputs,
outputs and logged values retain the host format. Integer values, bounded indices
and masks keep their types.

`compute` also accepts `tf32`, for [faster products on a GPU](#f32-on-a-gpu).

Everything below a path inherits its formats. At each path, the last matching line for
each setting wins. A line for a variable governs its whole expression, including calls
inside it, while its siblings keep the formats around them. A parameter or one name of an
unpacked tuple only controls storage, because it has no expression of its own. In
`[j: q, k, v] = z *dim w`, the line for `q` also governs the product. A `*`
alone sets what the program starts with.

A named value that becomes part of a convolution or of fused attention is never stored,
so its `storage` does not round it. Elsewhere, a name in 16 bits is also a place to round.

The backward pass uses the formats of the values that it differentiates.

The compiler emits StableHLO conversions. Products of matrices and convolutions can
multiply in BF16 and add up in FP32. For other pairs of formats, it converts compute
operands to the accumulation format before the operation. Choosing a narrower
accumulator can therefore round operands again. A GPU rounds the sums of a BF16
convolution to BF16 by itself, so the compiler asks for that if only the rounded sums
are needed, as with `storage bf16`. On a CPU, it widens the operands from BF16 to
FP32 first, which doesn't change what they return. The backend controls physical buffers,
fusion and instruction selection. Measure memory and speed on the intended device.

## f32 on a GPU

`f32` means all 32 bits on every device. Recent NVIDIA GPUs multiply matrices
faster if they first round the operands to about three digits, a format called
TF32. XLA does that by default. Tensy asks it for all bits, in products of
matrices and convolutions, forward and backward. This line allows the rounding:

```
*: compute tf32
```

Use a path to allow it only for some values, such as `mlp: compute tf32`. The
sums still have the format of `accumulate`, and the line has no effect if that
is `bf16` or `f64`. On a CPU, it can only change the last bits.

On an NVIDIA L4, it made large GPT-2, U-Net and UNETR losses with their
gradients 20 to 32% faster. Without it, all examples were as accurate as on a
CPU. With it, the error of several gradients grew from below 1e-6 to about 1e-3.
`python -m bench.gpu` measures this again.

## Fused attention on a GPU

NVIDIA's cuDNN computes a whole `softmax{s}(scale * (q *c k) + bias) *s v` at once,
without storing the weights of all pairs. A mask can hide pairs, by giving them a score
of `-inf` as `attn_masked` does. The JAX bridge uses it on GPUs since Ampere, forward and
backward, wherever a plan asks for 16 bits:

```text
attn: storage bf16; compute bf16; accumulate f32
attn: fused
```

The second line doesn't change what runs. It makes compiling fail if some attention at or
below the path can't become one call, and says why:

```text
model.plan:2:1: 'loss/y/attn' is not one call of cuDNN: its values have 128 channels, and its queries and keys 64
```

It does so on any computer, so you find out before a job starts. `tensy hlo --summary`
lists every attention of a program with the same answers.

| cuDNN takes | |
| --- | --- |
| Formats | Queries, keys, weights, values, bias and result in BF16 |
| Channels | The same number for queries, keys and values: a multiple of 8, and at most 120 |
| Scores | A product, times a number, plus a bias, with or without a mask |
| With a mask or bias | An even number of queries and an even number of keys |

A mask or bias stays as small as it is: one `[t s]` mask serves all batches and heads.
Heads that share their keys count as more queries. Everything else, such as
attention in FP32, runs as written. Weights that you log are computed besides, and don't
change the result. cuDNN keeps more bits between the two products than the plan asks for,
so the results differ a little from those of a CPU. Where a mask hides every key of a
query, cuDNN returns meaningless numbers instead of NaN.

cuDNN's gradient of the queries can be far off by itself. It rounds the gradient of the
scores to BF16, which then no longer adds up to 0 over the keys, so the mean key leaks
in ([arXiv 2609.34272](https://arxiv.org/abs/2609.34272)). In a trained 3D vision
transformer, that gradient was off by up to 3.4 times its size in the deeper blocks, with
cuDNN 9.24 and 9.29, and with PyTorch's other fused kernels too. Tensy repairs it: it
centers the keys, measures the leak in an extra channel and takes it out with the mean key.
That brought the error to 0.3 %, below the 1 to 6 % of attention written out in BF16. The
extra channel is why heads can have at most 120 channels.

cuDNN looks at all pairs that it gets, also hidden ones. To save work with attention to near
neighbors, cut the array into blocks, let each block read itself and a margin, and hide
what is too far away.

`tensy hlo --cudnn` shows what is fused, as calls of functions named `tensy.attention`.
These have plain operations inside, so the program also runs without cuDNN.

## In the editor

The [language server](../tree-sitter-tensy/README.md) checks a plan against the programs
in its folder. It completes paths and settings, shows what a path leads to, and jumps
there. When you rename a variable, the lines of an open plan that no longer fit turn into
errors.

To see what the compiler made of a plan, add `--inspect` to `tensy hlo`. It prints JSON
instead of StableHLO. Save the result beside the source as `.tensy-inspect.json`.

```sh
tensy hlo --inspect --fn project --dims b=2,i=3,o=5 project.tensy project.plan > .tensy-inspect.json
```

Hovering over `h` then adds this line below its type.

```text
project  [b=2 o=5] bf16, computed in bf16, summed in f32
```

A function that is called several times has one line per call, up to four.
Parameters and the parts of an unpacked tuple show only their format, since
nothing is computed there. The device can still change how it stores and
combines operations.

The editor never compiles anything itself. It ignores the file once a source or
the plan has changed, including unsaved edits. It does not notice other lengths, so make
a new file after those, or delete it. The file contains absolute paths and is meant for
local use.

## Four plans for JEM2

We compared [four plans](research/jem/precision/) on the same seeded
training step, after checking its loss, gradients and next state against
PyTorch. The storage plan rounds bindings in
`mlp` and the queries, keys and values of `mha` to BF16. The mixed plan also uses BF16 compute there
and keeps FP32 accumulation. All runs use FP32 host values, including the
FP64 internal reference.

| Plan | CPU median ms | Temporary MiB | Absolute loss error | Relative gradient L2 error | Max absolute weight error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 9.007 | 48.92 | 0 | 0 | 0 |
| FP32 | 5.749 | 24.42 | 5.96e-8 | 5.25e-7 | 1.49e-8 |
| BF16 storage | 6.255 | 24.22 | 5.12e-5 | 2.72e-3 | 3.70e-6 |
| Mixed | 6.943 | 23.80 | 4.22e-5 | 4.12e-3 | 1.06e-5 |

These are results from one PJRT CPU run. Each timing covers the same step
with unchanged inputs, repeated ten times after three warmups. Compilation
is excluded. Temporary memory is the executable's workspace estimate.
Total peak memory and long-run convergence remain unmeasured.

FP32 was fastest in this run. The two BF16 plans increased gradient
error and barely reduced workspace. The loss alone obscures the difference
between them.

The attention weights of all layers are the largest saved values. The line
`*: recompute` computes each layer again in the backward pass instead, which
lowers the FP32 workspace to 15.25 MiB.
