# Neighborhoods and sliding windows

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../docs/grammar.md) for the current rules.

Run `just bench-stencils` to check the examples and measure JAX on your
device. The first two tables compare the compiler at `12f8a155` with the
original streaming implementation on the same CPU using JAX 0.12.2. Timings are medians of warmed,
synchronized executions with device inputs. They exclude compilation.

## Connected components

[Both versions](../examples/components.tensy) read neighbors from the
previous step, so a label can travel only one edge per step. The benchmark
compares every label against NumPy after 0, 1, 2 and the final number of
steps. Both 2D versions use the same mask.

| Implementation | Mask | Steps | Before | After |
| --- | --- | ---: | ---: | ---: |
| Explicit 2D | 256×256 | 16 | 1.47 ms | 1.35 ms |
| Generic 2D | 256×256 | 16 | 1.61 ms | 1.06 ms |
| Generic 3D | 16×16×16 | 48 | 0.76 ms | 0.28 ms |

The gather now clips integer neighbor reads directly. The guard in Tensy
still decides what to return at the boundary. Floating-point gathers with
wide indices retain a separate clipping step so JAX can safely narrow the
indices for the backward pass.

## Sliding windows

The original `correlate_nd` multiplied each sample by a kernel weight
inside `patch` and summed the offsets. For a 512×512 image and a 15×15
kernel, returning every weighted sample would take 225 MiB. The sum used
one 1 MiB output image and 5.25 KiB of forward temporaries.

The expensive part was differentiation. JAX saved reads and indices for
every offset. The compiler now uses `jax.checkpoint` on the sum's loop
body so the backward pass can recompute each offset as needed.

| Input | Kernel | Forward | Gradient time, before → after | Gradient temporaries, MiB, before → after |
| --- | --- | ---: | ---: | ---: |
| 262144 | 9 | 0.39 ms | 2.62 → 1.87 ms | 25.25 → 7.00 |
| 262144 | 63 | 2.49 ms | 17.45 → 12.47 ms | 146.75 → 7.00 |
| 512×512 | 3×3 | 0.39 ms | 2.99 → 2.48 ms | 35.25 → 7.00 |
| 512×512 | 4×8 | 1.28 ms | 11.56 → 7.20 ms | 110.00 → 8.00 |
| 512×512 | 5×9 | 1.78 ms | 14.78 → 12.26 ms | 152.25 → 7.00 |
| 512×512 | 15×15 | 8.86 ms | 98.23 → 61.38 ms | 737.25 → 7.01 |
| 16×128×128 | 1×3×5 | 0.65 ms | 8.65 → 5.49 ms | 70.75 → 9.00 |
| 16×128×128 | 3×3×3 | 1.12 ms | 15.43 → 7.82 ms | 121.75 → 10.00 |

Gradient time covers the full computation of both derivatives of the
sum of squared outputs. The benchmark checks the forward result against
JAX convolution on the full input and both derivatives on small asymmetric
crops. Inputs are float32 with values drawn from −1, 0 and 1 so the
comparisons can be exact.

Temporary sizes come from XLA's compiled buffer plan
(`memory_analysis().temp_size_in_bytes`). They exclude inputs, outputs
and runtime overhead. Process peak memory can be higher.

## Does naming the patch cost anything?

The table above used the inline sum. We also measured a named
version. On the same 512×512 image with a 15×15 kernel, both forms
produced identical Go StableHLO. JAX gave bitwise equal results and
gradients, with the same 5,380 temporary bytes forward and 7,345,288
temporary bytes for gradients.

This applies to [single-use reductions](../docs/grammar.md#tuple-coordinates).
Extra readers and partial reductions can materialize the patch. Shape
tracing in JAX and probes, inspection or precision policies in Go can
also keep the named value. Min and max can need old accumulators during
differentiation.

## Separating samples from weights

The [current benchmark](https://github.com/colemanbroad/tensy/blob/4855703c/bench/stencils.py) uses `samples = patch{k=k}(x, 0)` followed
by `samples *k kern`. The same [patch function](../examples/patches.tensy)
serves a local maximum with `-inf` padding and no kernel tensor.

We reran both versions with JAX 0.12.1 on CPU, float32, 512×512 input and
a 15×15 kernel. The baseline here is `dacfe8d4`. Compare timings within
this table because the JAX version and run conditions changed.

| Form | Forward | Both gradients | Forward temporaries | Gradient temporaries |
| --- | ---: | ---: | ---: | ---: |
| Weighted samples and sum | 17.90 ms | 65.39 ms | 5.32 KiB | 7.01 MiB |
| Separate samples and contraction | 17.87 ms | 65.36 ms | 5.32 KiB | 7.01 MiB |

The change preserves the memory savings within timing noise. A prototype
that used an ordinary dense contraction after constructing all samples
needed 226 MiB forward and 1,125 MiB for gradients in XLA's buffer plan.
The streamed loop reads one weight per offset. If a statement intervenes
between a named patch and its contraction, the compiler keeps the ordinary
evaluation order so a later binding of the weights remains visible.

## Strided windows

`strided` starts at zero and keeps complete windows. Run
`just bench-stencils` to check the rows marked step 2 against a convolution
with `VALID` padding. The benchmark also checks both gradients on a crop.

On a 512×512 float32 image, a 15×15 kernel with step 2 gives a 249×249
grid. We compared the original lowering at `7407c0c9` with streaming on
CPU using JAX 0.12.1. Each time is the median of 12 synchronized runs
after compilation and one warmup, with inputs already on the device.

| Evaluation | Forward | Both gradients | Forward temporaries | Gradient temporaries |
| --- | ---: | ---: | ---: | ---: |
| Materialize then contract | 1.82 ms | 23.87 ms | 53.45 MiB | 266.08 MiB |
| Stream one offset at a time | 3.58 ms | 27.99 ms | 3.32 KiB | 1.42 MiB |

Streaming keeps memory proportional to the grid and the input during
differentiation. On this CPU the dense contraction was faster. Returning
the individual windows still materializes the full tensor.
