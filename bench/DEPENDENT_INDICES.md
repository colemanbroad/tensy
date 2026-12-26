# Dependent indices in an editor

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../docs/grammar.md) for the current rules.

Keep the feature experimental. The best case so far is graph attention.
It replaces a hand-written grouped normalization with a call to the
existing softmax. The Python JAX backend now runs this function on dense
and packed rows. The Go backend supports dense execution.

## Trace a U-Net in the editor

From the repository root, save a shape trace for eight positions and two
levels. This replaces any previous inspection file in `examples/`.

```sh
uv run --python 3.12 --with jax python bench/unet_levels.py --inspect > examples/.tensy-inspect.json
```

In [unet_levels.tensy](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet_levels.tensy), hover on `skips`
at the assignment and again inside `unet_expand`. The trace follows each
loop's visit order.

| Site | First step | Second step |
|---|---|---|
| Saved `skips` | `l=0  [b=2 p=8 c=4]` | `l=1  [b=2 p=4 c=6]` |
| Decoder `skips` | `l=1  [b=2 p=4 c=6]` | `l=0  [b=2 p=8 c=4]` |
| Decoder `state` | `l=1  [b=2 p1=2 c1=8]` | `l=0  [b=2 p1=4 c1=6]` |

For your own inputs, call `tensy.inspection.inspect_shapes(paths, entry, *args)`
and save its result as JSON beside the source files. JAX traces the entry
function using the supplied shapes. The snapshot records names, locations,
shapes and dtypes, with no tensor contents. It covers dense tensor bindings
and level loops. It omits record contents and packed graph layouts.

Keep the snapshot local because it contains absolute paths. The editor
hides it when a source changes, including unsaved edits. Regenerate it
after changing inputs, or delete it to see only static types.

## Reading the examples

Compare [edge lists](../examples/graph.tensy) with
[incoming neighbor rows](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy). The counts below
use revision 55b07f09, including both signatures and the then-shared
extent declaration.
Exclude blank lines, comments and whitespace.

| GCN and GAT together | Code lines | Characters |
|---|---:|---:|
| Edge lists | 9 | 323 |
| Incoming rows | 9 | 247 |

In the current `gat_rows`, hover over `e` in `softmax{e}`. The inferred
rule allows the edge count to depend on the vertex. Go-to-definition
lands on the input shape. In `gcn_rows` the same index has a local
declaration `e : [v]int`. The reader still needs to
know that rows are grouped by destination. That work has moved to the
input representation. If the input is an unsorted edge list, the cost of
grouping must be included in an end-to-end comparison.

On 20 seeded graphs (8 vertices, 40 edges, at least one incoming edge
per vertex), a NumPy implementation of the row equations agreed with
the original generated JAX functions within 4e-15 in float64. Dense `gat_rows` now runs under
JAX and compiles to StableHLO. The original GAT subtracts a global
maximum. The row version subtracts a maximum per destination, which
changes rounding and can avoid underflow. Empty packed rows contribute zero to the final
sum. The comparison below uses nonempty rows because the original
edge-list implementation divides by zero at an isolated vertex.

For a counterexample, compare the first two functions in
[dependent.tensy](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy) with the same functions
returning `sum{b} lengths` and `lengths[b=pick]` directly. The direct
versions take four lines and 101 characters together. Introducing `t`
takes six lines and 114 characters. The generated JAX source is identical.
Use the length tensor directly when no other value depends on the index.

## Compiler and editor costs

Local medians on arm64 macOS, Python 3.9.6 and Go 1.27.4. The workload
was the same 16 example files from 9b6c2c8 throughout. Analysis measured
parsing and checking in memory. Runs alternated revision order over eight
rounds with two warmups per round, 40 Python and 80 single-threaded Go
samples per revision.

| Operation | Before (9b6c2c8) | Dependent indices (8e8ae12) | Editor changes (bd61bafe) |
|---|---:|---:|---:|
| Go analysis | 11.2 ms | 12.2 ms | unchanged Go source |
| Python analysis | 75.6 ms | 85.0 ms | unmeasured |
| Warm edit through diagnostics | 78.0 ms | 88.7 ms | 58.3 ms |
| Cached hover on U-Net x5 | 6.3 µs | 6.4 µs | 8.1 µs |
| Cached definition on U-Net x5 | 5.1 µs | 5.3 µs | 6.2 µs |

For each revision, append a changing comment to the in-memory U-Net
document, run `publish_diagnostics` with an in-memory output stream,
then call hover and definition 100 times each on the cached analysis.
Use the last 22 of 25 edits. These are server-side timings and exclude
editor rendering and transport. The speedup on edits comes from caching
parses by path and content. Sibling files are still read and all types
are rechecked. Cold opens still pay the parsing cost.

The implementation added 677 net production lines across Python (250)
and Go (427) from 9b6c2c8 to 8e8ae12, excluding tests and Tree-sitter.
Editor support added another 82 net lines. The two checkers separately
track parent axes, size reads and selection identity. A useful next test
is whether a single representation of an extent binding can replace
those parallel bookkeeping structures while preserving navigation.

## Gather order

Run `python -B bench/gather_order.py` with JAX and NumPy installed.
The two [sequence examples](https://github.com/colemanbroad/tensy/blob/4855703c/examples/dependent.tensy) return the same
feature vectors from selected rows. Consuming `t` first takes one line
and 17 non-whitespace characters. Selecting rows first with a named index
takes four lines and 56 characters, or two lines and 38 characters when
inlined. Both forms use existing compiler rules.

Local JAX 0.12.1 CPU medians in microseconds. Input has 2,048 rows
of lengths 1–64 and 32 float32 features. The test samples with replacement
and checks each output and the gradient of the output sum against flat positions and their counts.
Forward times exclude compilation and layout construction and use 100
synchronized calls after five warmups. Layout times measure 30 host
calls separately and exclude device transfer.

| Picks | Consume t first | Select b first | Prepare layout for selected b |
|---:|---:|---:|---:|
| 1 | 34.0 | 24.3 | 63.6 |
| 32 | 19.0 | 24.6 | 67.0 |
| 512 | 16.6 | 28.1 | 88.5 |
| 2,048 | 36.4 | 35.1 | 176.8 |
| 8,192 | 51.7 | 55.5 | 514.1 |

Preparing `pack_rows` once took 70.2 µs. It depends only on the input
lengths. The last column is paid each time the selection changes in
the row-first version. For a single fixed pick that version had the
faster kernel here. Small differences vary by run. The simpler expression
has a clearer advantage when picks change often. It also accepts picks
computed on device, subject to the usual `&b` bounds.

## Packed attention

Run `python -B bench/packed_rows.py` from the repository root with JAX
and NumPy installed. This compares the generated `gat` and packed `gat_rows`
on identical inputs. The benchmark checks outputs and gradients of the
sum of squared outputs with respect to vertex features, projection
weights and both attention vectors. It uses relative and absolute
tolerances of 1e-10 for outputs and 1e-9 for gradients.

Local JAX 0.12.1 CPU results in milliseconds, float64, 512 vertices,
4,096 edges, 16 input and output features. Each timing is the median
of 30 synchronized forward passes after five warmups, excluding JIT
compilation. The last column includes stable sorting, grouping and
passing host arrays to the kernel. It is timed independently.

| Distribution | Max degree | Edge list | Already packed | Group only | Group + packed |
|---|---:|---:|---:|---:|---:|
| Uniform | 8 | 0.482 | 0.115 | 0.118 | 0.245 |
| Uneven | 17 | 0.515 | 0.118 | 0.117 | 0.252 |
| One hub | 2,051 | 0.502 | 0.115 | 0.098 | 0.227 |

The packed layout stores a source and an owner for each edge plus one
length per vertex. For this workload those int32 arrays total 34 KiB
versus 32 KiB for edge-list sources and destinations. Neither needs
padding. This counts input indices only, excluding sorting workspace
and intermediate buffers. No peak memory measurement was taken.

This comparison includes differences in generated code as well as data
layout. It does not establish an advantage over every scatter kernel
or predict GPU performance. The cost of grouping matters when the
neighborhood changes at every step.

## Diamond traversals

Run `python -B bench/diamond.py` with JAX and NumPy installed.
The benchmark specializes the generic [diamond functions](https://github.com/colemanbroad/tensy/blob/4855703c/examples/diamond.tensy)
for `a → (b, c) → d` before timing. It compares both legal traversal
orders against explicit per-cell sums. For both the explicit kernel and
the ordinary packed tensor call, it checks the gradient of a weighted
sum against the corresponding weight at every input position.

Local JAX 0.12.1 CPU, float32, 256 roots, 14,916 cells and 60,043 values.
Times are medians after five warmups. Layout construction runs 20 times
on the host. Each JIT reduction runs 100 times with resident inputs and
a synchronization after every call. Timings exclude compilation, data
reordering and device transfer. The input arrays already follow the
order indicated. Reduction times use the prepared JIT kernel. Call times
include Python dispatch and wrapping the result of `fn(tensor)`, with
the layout already cached on the input.

| Retained axes | Order | Groups contiguous | Layout (ms) | Reduction (ms) | Call (ms) |
|---|---|---|---:|---:|---:|
| a b | a b c d | yes | 0.179 | 0.193 | 0.196 |
| a b | a c b d | no | 0.311 | 0.140 | 0.144 |
| a c | a b c d | no | 0.317 | 0.141 | 0.144 |
| a c | a c b d | yes | 0.152 | 0.193 | 0.197 |

Prefix projections are cheaper to build here. The noncontiguous groups
were faster to reduce on this CPU. Both orders use the same general
segment operation with unsorted IDs permitted. This experiment does
not measure a specialized contiguous reduction. It gives no universal
ordering rule. The number of times a layout is reused matters.

Each direct branch reduction stores one int32 projection per input,
240,172 bytes here, as much as the float32 input itself. Host construction
also needs temporary prefix tables. Reducing to cells once and sharing
the intermediate, as in `diamond_mix`, uses one projection per input
plus two per cell, instead of two per input.

### Joining independent branches

`diamond_pairs` multiplies two separately packed inputs over `[a b]` and
`[a c]`. The benchmark checks all 14,916 products and gradients for both
inputs against explicit NumPy indices. On the same CPU backend, the
median of 100 warm calls was 0.046 ms with the combined layout cached,
compared with 0.044 ms for the JIT kernel with an explicit layout.
These timings exclude the first traversal merge and layout preparation.

### Selecting diamond roots

The same script samples 256 roots with replacement and checks the flat
output against concatenated source blocks. Each input derivative equals
the number of occurrences of its root. The 55,450 selected values used
a 221,800-byte int32 gather map. Median CPU times were 0.332 ms to build
the layout and 0.043 ms for the warm JIT gather. The initial implementation
ranked every coordinate separately and took 1.244 ms to build the layout.
Reusing block displacements reduced preparation time, which still dominates
a one-off gather. These numbers exclude transfer and recompilation when
the selected total changes.

## Computed pyramid selectors

Run `python -B bench/pyramid.py` with JAX. Five levels have spatial
lengths [1024, 512, 256, 128, 64] and channel counts [16, 32, 64, 128, 128].
The benchmark checks every output and the gradient of its sum with
routing held fixed. Median warm CPU times below exclude compilation.

| Selection | Output values | Prepare (ms) | Gather (ms) | End to end (ms) |
|---|---:|---:|---:|---:|
| Reverse levels | 73,728 | 0.188 | 0.036 | — |
| Coarsest level | 8,192 | 0.087 | 0.015 | — |
| Positive sums, keep all | 73,728 | 0.438 | 0.039 | 0.486 |
| Negative sums, repeat level zero | 81,920 | 0.460 | 0.038 | 0.487 |

The first two layouts can be reused. For the last two rows, preparation
includes the segmented reduction and a host read of the picks. End-to-end
timing includes passing the new layout to JAX and waiting for the gather.
Each output size was warmed separately. A new size may incur compilation
costs. This measures packed level selection only, excluding convolutions.

## Encoder scan

Run `python -B bench/encoder.py` with JAX. Four projection matrices double
channels from 8 to 128. The input has four batches of 513 positions.
The first pooling step drops the last position. The skips have shapes
256 × 16, 128 × 32, 64 × 64 and 32 × 128 per batch. Each contributes
4,096 values to the packed output.

The script checks the packed values, reverse skip traversal and gradients
for the input and every projection matrix against a handwritten JAX
loop using reshape, max and matrix multiplication. Two CPU runs gave
median warm forward times of 0.072 and 0.078 ms for Tensy, compared with
0.052 ms in both runs for handwritten JAX. Both timed functions return
only the flat values. The timings cover 100 synchronized calls after
five warmups, excluding compilation, layout transfer and decoder traversal.

## End-to-end encoder and decoder

Run `python -B bench/decoder.py` with JAX. The benchmark uses batch size
four, float32, and four levels with channel counts 8, 16, 32, 64 and 128.
Width 527 gives 263, 131, 65 and 32 after pooling, so every skip has
an odd width. Each row reports a median over 100 synchronized forward
calls after compilation and five warmups.

| Input width | Tensy CPU (ms) | Handwritten JAX CPU (ms) |
|---|---:|---:|
| 512 | 0.186 | 0.161 |
| 527 | 0.188 | 0.167 |

The reference uses reshape and max for pooling, then repeat and optional
right padding for expansion. Outputs and gradients of a randomly weighted
sum agree for the input and all eight matrices. The lowered Tensy program
has four concatenations, each along the channel axis. The encoder produces
no extra concatenation to pack the intermediate pyramid. This check does
not measure peak memory or compilation cost.

## Convolutional U-Net with tensor skips

Run `python -B bench/unet_levels.py`. The stage-indexed model carries a
tensor through both loops. The unrolled reference stores activations
in level records. On a float32 input of shape (4, 512, 4), both produced
matching outputs, input gradients and 64 weight gradients at tolerances
of 1e-5 absolute and relative. JAX CPU medians after compilation and
five warmups were as follows.

| Model | Forward, 50 calls (ms) | Gradient, 30 calls (ms) |
|---|---:|---:|
| Unrolled | 1.394 | 4.814 |
| Stage-indexed | 1.383 | 4.565 |

The gradient differentiates a weighted output sum with respect to both
the input and weights. These are per-call timings from one run.
