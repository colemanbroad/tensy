# Floating-point precision

Use `float` for the mathematics. A separate `.prec` file tells the Go
compiler where to round floating-point values. Keep the policy with the
run configuration because it can change results.

## A projection

Save this as `project.tensy`.

```tensy
project(x[b i], w[i o])
    h = x *i w
    sum{o} h
```

Save this as `project.prec`.

```
*: f32
project/h: storage bf16; compute bf16; accumulate f32
```

Inspect the result with
`tensy hlo --fn project --dims b=2,i=3,o=5 --precision project.prec project.tensy`.
The dot takes BF16 operands and produces an FP32 result. Binding that result
to `h` rounds it to BF16. The final sum reads those rounded values into
FP32. Widening them cannot recover the discarded bits.

`tensy run` and `tensy bind` accept the same flag. In the REPL, paste the rules into
**Policies → Precision**.

## Inspecting a compiled run in the editor

Add `--inspect` to `tensy hlo` to print JSON instead of StableHLO. Save the
result beside the source as `.tensy-inspect.json`, and hovers show what the
compiler chose.

```sh
tensy hlo --inspect --fn project --dims b=2,i=3,o=5 --precision project.prec project.tensy > .tensy-inspect.json
```

Hovering over `h` then adds this line below its type.

```text
project  [b=2 o=5] bf16, computed in bf16, summed in f32
```

A function that is called several times has one line per call, up to four.
Parameters and the parts of an unpacked tuple show only their format, since
nothing is computed there. The device can still change how it stores and
combines operations.

The editor never compiles anything itself. It ignores the file once a source
has changed, including unsaved edits. It does not notice changes to the policy
or the lengths, so make a new file after those, or delete it. The file contains
absolute paths and is meant for local use.

## Choosing formats

| Setting | What it controls |
| --- | --- |
| `storage` | Rounding at bindings, function parameters and returns, including floating fields of records |
| `compute` | Floating arithmetic and rounding of contraction operands |
| `accumulate` | Reduction and contraction result types, including sums, means and dots |

Each accepts `bf16`, `f32` or `f64`. A format by itself sets all three.
The default is FP32. The CLI flag `--f64` sets the host interface and
default precision to FP64. A policy changes internal precision while inputs,
outputs and probes retain the host format. Integer values, bounded indices
and masks keep their types.

`compute` also accepts `tf32`, for [faster products on a GPU](#f32-on-a-gpu).

The compiler emits StableHLO conversions. For native convolutions and dots
other than BF16 to FP32, it converts compute operands to the accumulation
format before the operation. Choosing a narrower accumulator can therefore
round operands again. The backend controls physical buffers, fusion and
instruction selection. Measure memory and speed on the intended device.

## f32 on a GPU

`f32` means all 32 bits on every device. Recent NVIDIA GPUs multiply matrices
faster if they first round the operands to about three digits, a format called
TF32. XLA does that by default. Tensy asks it for all bits, in products of
matrices and convolutions, forward and backward. This rule allows the rounding:

```
*: compute tf32
```

Use a path to allow it only for some values, such as `mlp: compute tf32`. The
sums still have the format of `accumulate`, and the rule has no effect if that
is `bf16` or `f64`. On a CPU, it can only change the last bits.

On an NVIDIA L4, the rule made large GPT-2, U-Net and UNETR losses with their
gradients 20 to 32% faster. Without it, all examples were as accurate as on a
CPU. With it, the error of several gradients grew from below 1e-6 to about 1e-3.
`python -m bench.gpu` measures this again.

## Scopes

Rules use the same [paths](grammar.md#paths) as probes, which list the
functions and variables that lead to a value. The end of a path is enough, so
`mlp` matches every call to that function or binding of that name. Use `mha/z`
or `r/mha` to narrow the match. Within a path, `*` matches one segment, `**` matches
zero or more and `(a|b)` matches either name. A standalone `*` sets the
entry defaults once. Lines can include `#` comments.

Scopes inherit their parent's settings. At each path the last matching
rule for each setting wins. A local assignment governs its expression,
including calls inside it. Its siblings keep the enclosing settings.
An individual parameter or destructured tuple member only controls storage
because it has no expression of its own.

The backward pass uses the formats of the values that it differentiates. Invalid directives and targets that match
nothing in the compiled entry point are errors.

## JEM2 example

We compared the [four policies](research/jem/precision/) on the same seeded
training step, after checking its loss, gradients and next state against
PyTorch. The storage policy rounds bindings in
`mlp` and `mha/z` to BF16. The mixed policy also uses BF16 compute there
and keeps FP32 accumulation. All runs use FP32 host values, including the
FP64 internal reference.

| Policy | CPU median ms | Temporary MiB | Absolute loss error | Relative gradient L2 error | Max absolute weight error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 9.024 | 50.02 | 0 | 0 | 0 |
| FP32 | 5.719 | 24.98 | 0 | 5.66e-7 | 1.49e-8 |
| BF16 storage | 6.321 | 24.77 | 5.13e-5 | 2.72e-3 | 3.70e-6 |
| Mixed | 7.116 | 24.35 | 1.03e-5 | 3.89e-3 | 9.84e-6 |

These are results from one PJRT CPU run. Each timing covers the same step
with unchanged inputs, repeated ten times after three warmups. Compilation
is excluded. Temporary memory is the executable's workspace estimate.
Total peak memory and long-run convergence remain unmeasured.

FP32 was fastest in this run. The two BF16 policies increased gradient
error and barely reduced workspace. The loss alone obscures the difference
between them.

The attention weights of all layers are the largest saved values. Compile
with `--remat` to recompute each layer in the backward pass instead, which
lowers the FP32 workspace to 15.25 MiB.
