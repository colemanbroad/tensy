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

`tensy bind` accepts the same flag. In the Go REPL, paste the rules into
**Policies → Precision**. The Python/JAX backend uses its own configuration.

## Inspecting a compiled run in the editor

Add `--inspect` to a Go `tensy hlo` command to print JSON instead of MLIR.
Save the result beside the source as `.tensy-inspect.json` to enable compiled
hovers in the Python language server. For the example above, run

```sh
tensy hlo --inspect --fn project --dims b=2,i=3,o=5 --precision project.prec project.tensy > .tensy-inspect.json
```

Hovering over `h` adds the following information to the static type.

```text
project
[b=2 o=5] bf16
Storage      bf16  project.prec:2
Compute      bf16  project.prec:2
Accumulate   f32   project.prec:2
```

Each setting points to its winning rule, including inherited settings.
The shape and element format describe the lowered tensor. The settings
describe the scope. An expression can inherit an accumulation policy even
when it performs no reduction. Parameters and individual tuple members
show storage only. Integer tensors show their concrete type and shape.

Hover over a function call for that call's decisions. Hover over the
definition to compare up to four contexts. In `pair → double@3:9`, the call
to `double` starts on line 3, column 9 of the caller. The entry function
also shows the output layouts, separable setting, requested bounds policy
and, with `--expand`, the AD checkpoint choice. The JSON includes compiler
notes and all contexts. These settings cannot predict physical allocation
or optimizations by the device backend.

The server never builds code on hover. It checks the snapshot against the
analyzed sources, including unsaved edits, and local `.prec` and `.sched`
files on disk. Keep compiled sources in one folder for editor inspection.
Policies outside that folder are identified by their saved origins and
are not re-read. Generate a new snapshot after changing a policy, dimensions,
host format or entry point. Delete the JSON to return to static hovers.
The file contains absolute paths and is intended for local use.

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

The compiler emits StableHLO conversions. For native convolutions and dots
other than BF16 to FP32, it converts compute operands to the accumulation
format before the operation. Choosing a narrower accumulator can therefore
round operands again. The backend controls physical buffers, fusion and
instruction selection. Measure memory and speed on the intended device.

## Scopes

Rules use the same slash-separated paths as probes. A suffix like `mlp`
matches every call to that function or binding of that name. Use `mha/qkv`
to narrow the match. Within a path, `*` matches one segment, `**` matches
zero or more and `(a|b)` matches either name. A standalone `*` sets the
entry defaults once. Lines can include `#` comments.

Scopes inherit their parent's settings. At each path the last matching
rule for each setting wins. A local assignment governs its expression,
including calls inside it. Its siblings keep the enclosing settings.
An individual parameter or destructured tuple member only controls storage
because it has no expression of its own.

Rules match paths after autodiff expansion. Inspect generated names when
targeting backward computations. Invalid directives and targets that match
nothing in the compiled entry point are errors.

## JEM2 example

We compared the [four policies](research/jem/precision/)
on the same seeded training step. The storage policy rounds bindings in
`mlp` and `mha/qkv` to BF16. The mixed policy also uses BF16 compute there
and keeps FP32 accumulation. All runs use FP32 host values, including the
FP64 internal reference.

| Policy | CPU median ms | Temporary MiB | Absolute loss error | Relative gradient L2 error | Max absolute weight error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 15.380 | 24.22 | 0 | 0 | 0 |
| FP32 | 10.548 | 12.08 | 0 | 5.47e-7 | 2.00e-8 |
| BF16 storage | 10.675 | 12.08 | 5.13e-5 | 2.69e-3 | 3.73e-6 |
| Mixed | 10.914 | 12.08 | 4.24e-5 | 3.99e-3 | 1.03e-5 |

These are results from one PJRT CPU run. Each timing covers the same step
with unchanged inputs, repeated ten times after three warmups. Compilation
is excluded. Temporary memory is the executable's workspace estimate.
Total peak memory and long-run convergence remain unmeasured.

FP32 was fastest in this run. The two BF16 policies increased gradient
error without reducing workspace. The loss alone obscures the difference
between them.
