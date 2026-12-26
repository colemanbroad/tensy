# Numeric lengths and coordinate binders on CPU

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../docs/grammar.md) for the current rules.

Measured on an Apple M5 Max, darwin/arm64, with JAX 0.12.1, NumPy 2.5.5 and Go 1.27.4.
The compiler sources match `a4e08d8e`. Each suite ran separately. These comparisons use the
hand-written implementations in this checkout. They do not measure a change from an earlier commit.

## Main results

Median execution times in milliseconds, f32. Each GPT-2 training invocation runs five steps.
The JAX reference for U-Net and UNETR uses einsum. The separate LAX reference uses native convolution.

| Model | Hand-written JAX | JAX LAX | Tensy via JAX | Tensy via Go/PJRT |
|---|---:|---:|---:|---:|
| GPT-2 loss | 0.58 | — | 0.57 | 0.55 |
| GPT-2 training with jax.grad | 5.65 | — | 5.83 | — |
| GPT-2 training with source AD | 5.68 | — | 9.22 | 7.01 |
| U-Net | 1.34 | 0.83 | 0.87 | 0.69 |
| UNETR | 1.51 | 1.01 | 1.34 | — |

The largest f32 gap against the main JAX reference is source AD for GPT-2, at 1.62× the
reference time. Both training rows use the same hand-written reference with JAX autodiff.
U-Net and UNETR beat the einsum reference in f32. Both trail it in f64.

## JAX and NumPy

Run `just bench`. Times use median ± half the interquartile range. Ratios divide Tensy
runtime by the hand-written JAX runtime. JIT columns include compilation and can reflect cache reuse.

~~~text
JAX 0.12.1 on [CpuDevice(id=0)]  |  NumPy 2.5.5  (median ± half-IQR ms; ratio = Tensy/Native)
-----------------------------------------------------------------------------------------------------------------------------------------------------------
Benchmark                  |       NP f32 |      Nat f32 |      Tsy f32 (vs Nat) |      LAX f32 | JIT Nat/Tsy | f64 Nat / Tsy (ratio)
-----------------------------------------------------------------------------------------------------------------------------------------------------------
GPT-2 loss (L=4 M=64 B=4)  | 16.79 ± 0.08 |  0.58 ± 0.01 |  0.57 ± 0.01 (0.98x) |            - |    63/   84ms |  1.53 ± 0.03 /  1.48 ± 0.02 (0.97x)
  p10-p90 (ms, N=30)       | [16.53,16.95] | [ 0.56, 0.60] | [ 0.55, 0.59]          |              |             | [ 1.49, 1.57] / [ 1.45, 1.52]
GPT-2 train 5st (jax.grad) | 49.38 ± 0.08 |  5.65 ± 0.11 |  5.83 ± 0.05 (1.03x) |            - |   243/  322ms | 13.33 ± 0.10 / 13.82 ± 0.05 (1.04x)
  p10-p90 (ms, N=20)       | [49.26,49.65] | [ 5.47, 5.78] | [ 5.68, 5.95]          |              |             | [13.16,13.46] / [13.66,13.92]
GPT-2 train 5st (src AD)   | 49.55 ± 0.07 |  5.68 ± 0.09 |  9.22 ± 0.10 (1.62x) |            - |     6/  353ms | 13.31 ± 0.08 / 19.70 ± 0.11 (1.48x)
  p10-p90 (ms, N=20)       | [49.44,49.77] | [ 5.49, 5.77] | [ 9.05, 9.33]          |              |             | [13.08,13.42] / [19.41,20.02]
U-Net 1D (B=4 P=256)       | 17.83 ± 0.08 |  1.34 ± 0.03 |  0.87 ± 0.03 (0.65x) |  0.83 ± 0.02 |   182/  105ms |  2.03 ± 0.04 /  3.37 ± 0.04 (1.66x)
  p10-p90 (ms, N=30)       | [17.68,18.01] | [ 1.29, 1.39] | [ 0.83, 1.03]          |  [0.78,0.90] |             | [ 1.99, 2.11] / [ 3.32, 3.44]
UNETR 1D (B=4 P=256 L=12)  | 16.01 ± 0.06 |  1.51 ± 0.02 |  1.34 ± 0.03 (0.88x) |  1.01 ± 0.03 |   173/  197ms |  3.04 ± 0.02 /  4.74 ± 0.03 (1.56x)
  p10-p90 (ms, N=30)       | [15.93,16.20] | [ 1.49, 1.55] | [ 1.29, 1.38]          |  [0.97,1.05] |             | [ 3.01, 3.15] / [ 4.62, 4.79]
~~~

## Dependent indices

Run each script from the repository root with JAX installed. On the three graph inputs,
packed aggregation took 0.098–0.114 ms with precomputed groups. Including grouping took
0.217–0.253 ms, compared with 0.498–0.513 ms for the edge list. For the diamond, the
layout with the cheaper reduction had the higher layout construction cost in both directions.

### `python bench/packed_rows.py`

~~~text
0.12.1 cpu:0 float64
uniform  max degree    8  edges 0.498 ms  packed 0.114 ms  group 0.125 ms  group + packed 0.247 ms
uneven   max degree   17  edges 0.513 ms  packed 0.111 ms  group 0.125 ms  group + packed 0.253 ms
hub      max degree 2051  edges 0.499 ms  packed 0.098 ms  group 0.105 ms  group + packed 0.217 ms
~~~

### `python bench/diamond.py`

~~~text
cpu:0 256 roots, 14916 cells, 60043 values
left  abcd  layout 0.183 ms  reduction 0.187 ms
left  acbd  layout 0.316 ms  reduction 0.137 ms
right abcd  layout 0.313 ms  reduction 0.136 ms
right acbd  layout 0.146 ms  reduction 0.187 ms
pick 55450 values  layout 0.358 ms  gather 0.042 ms
~~~

### `python bench/decoder.py`

~~~text
cpu:0
512  Tensy         0.184 ms
512  handwritten   0.159 ms
527  Tensy         0.181 ms
527  handwritten   0.168 ms
~~~

## Go and PJRT

Run `just go-bench` and `just go-bench-suite`. The latter measured 37 configurations.
Runtime columns show median ± half the interquartile range and [p10, p90], in milliseconds.

~~~text
Benchmark                    | Go HLO ms |   XLA ms |   f32 med±½IQR [p10,p90]     |   f64 med±½IQR [p10,p90]
GPT-2 loss (L=4 M=64 B=4)    |      1.13 |     53.5 |   0.55 ± 0.01 [ 0.53, 0.57] |   1.47 ± 0.02 [ 1.45, 1.52]
GPT-2 train 5st (Go src AD)  |     12.51 |    184.5 |   7.01 ± 0.06 [ 6.93, 7.17] |  14.50 ± 0.12 [14.27,14.65]
U-Net 1D (B=4 P=256)         |      0.48 |     72.7 |   0.69 ± 0.02 [ 0.67, 0.73] |   2.62 ± 0.03 [ 2.58, 2.69]
~~~

~~~text
Model                    | Params                       | Go+AD ms |   XLA ms |   f32 med±½IQR [p10,p90]
gpt2 (fwd)               | S: L=2 M=32 B=2 N=16 V=128   |     6.04 |     70.4 |   0.06 ± 0.00 [ 0.05, 0.07]
gpt2 (fwd)               | M: L=4 M=64 B=4 N=32 V=256   |     3.50 |     39.2 |   0.55 ± 0.02 [ 0.53, 0.57]
gpt2 (fwd)               | L: L=6 M=128 B=4 N=64 V=512  |     3.20 |     42.5 |   2.28 ± 0.03 [ 2.21, 2.35]
gpt2 (grad p)            | S: L=2 M=32 B=2 N=16 V=128   |    17.10 |    137.3 |   0.18 ± 0.01 [ 0.17, 0.20]
gpt2 (grad p)            | M: L=3 M=64 B=4 N=24 V=128   |    17.35 |    142.9 |   1.40 ± 0.02 [ 1.37, 1.46]
gpt2 (grad p)            | L: L=4 M=128 B=4 N=32 V=256  |    16.63 |    128.3 |   3.91 ± 0.04 [ 3.83, 3.97]
gpt2 (train 5st)         | S: L=2 M=32 B=2 N=16 V=128   |    12.52 |    171.6 |   0.84 ± 0.01 [ 0.82, 0.85]
gpt2 (train 5st)         | M: L=3 M=64 B=4 N=24 V=128   |    13.35 |    169.5 |   6.99 ± 0.06 [ 6.89, 7.06]
unet (fwd)               | S: B=2 P=128 C=16..128       |     2.82 |    125.7 |   0.31 ± 0.01 [ 0.30, 0.33]
unet (fwd)               | M: B=4 P=256 C=16..128       |     2.87 |     71.9 |   0.69 ± 0.02 [ 0.66, 0.72]
unet (fwd)               | L: B=4 P=512 C=16..128       |     2.73 |     71.2 |   1.14 ± 0.05 [ 1.06, 1.29]
vit3d (trunk fwd)        | S: L=4 Tok=64 M=64           |     2.88 |     30.3 |   0.26 ± 0.01 [ 0.25, 0.27]
vit3d (trunk fwd)        | L: L=6 Tok=128 M=128         |     2.82 |     34.9 |   1.20 ± 0.02 [ 1.17, 1.23]
vit3d (trunk vjp)        | S: L=4 Tok=64 M=64           |    11.96 |     99.5 |   1.37 ± 0.02 [ 1.34, 1.42]
moe_capacity (fwd)       | S: N=32 M=32 F=64 E=4 K=2    |     2.00 |     36.8 |   0.07 ± 0.01 [ 0.06, 0.09]
moe_capacity (fwd)       | M: N=64 M=64 F=128 E=8 K=2   |     2.27 |     28.5 |   0.20 ± 0.00 [ 0.19, 0.21]
moe_capacity (fwd)       | L: N=128 M=64 F=256 E=8 K=2  |     2.20 |     36.8 |   0.74 ± 0.01 [ 0.72, 0.76]
vae (fwd)                | S: B=16 P=64 K=64 Q=16       |     1.72 |     47.6 |   0.02 ± 0.00 [ 0.02, 0.03]
vae (grad w)             | S: B=16 P=64 K=64 Q=16       |     7.31 |     44.9 |   0.05 ± 0.00 [ 0.05, 0.05]
vae (fwd)                | L: B=64 P=784 K=256 Q=32     |     2.26 |     16.3 |   0.16 ± 0.00 [ 0.16, 0.16]
vae (grad w)             | L: B=64 P=784 K=256 Q=32     |     6.97 |     40.3 |   0.42 ± 0.01 [ 0.41, 0.45]
diffusion (dloss)        | S: B=16 D=32 K=64 F=16 T=20  |     2.41 |     18.8 |   0.01 ± 0.00 [ 0.01, 0.02]
diffusion (grad w)       | S: B=16 D=32 K=64 F=16 T=20  |     7.69 |     46.0 |   0.04 ± 0.00 [ 0.03, 0.05]
diffusion (grad w)       | L: B=64 D=64 K=256 F=32 T=50 |     7.41 |     46.4 |   0.17 ± 0.00 [ 0.16, 0.17]
diffusion (sample)       | L: B=64 D=64 K=256 F=32 T=50 |     2.57 |     23.8 |   1.26 ± 0.01 [ 1.25, 1.27]
gmm (em 10it)            | S: N=128 K=4 D=8 I=10        |     2.11 |     20.4 |   0.07 ± 0.00 [ 0.06, 0.07]
gmm (em 10it)            | L: N=512 K=8 D=16 I=10       |     2.42 |     24.1 |   0.58 ± 0.01 [ 0.56, 0.58]
gmm (em_full 10it)       | S: N=128 K=4 D=8 I=10        |     2.54 |     51.7 |   0.24 ± 0.00 [ 0.23, 0.25]
gmm (em_full 10it)       | L: N=512 K=8 D=16 I=10       |     2.60 |     61.2 |   4.59 ± 0.08 [ 4.47, 4.73]
graph/gcn (fwd)          | S: V=64 E=256 M=32           |     2.40 |     16.9 |   0.01 ± 0.00 [ 0.01, 0.02]
graph/gcn (fwd)          | L: V=256 E=1024 M=64         |     2.52 |     12.9 |   0.04 ± 0.00 [ 0.03, 0.04]
graph/gat (fwd)          | L: V=256 E=1024 M=64         |     2.40 |     20.3 |   0.13 ± 0.00 [ 0.13, 0.14]
graph/egnn (fwd)         | L: V=256 E=1024 M=64 J=64    |     2.39 |     20.1 |   0.16 ± 0.00 [ 0.15, 0.16]
components (3D)          | S: 8x8x8 I=24                |     2.18 |     98.0 |   0.05 ± 0.00 [ 0.04, 0.06]
components (3D)          | L: 16x16x16 I=48             |     2.37 |    137.1 |   0.55 ± 0.02 [ 0.54, 0.60]
dqn (train+AD)           | S: F=16 A=4 M=8 S=16 C=32    |     5.56 |     26.4 |   0.05 ± 0.00 [ 0.04, 0.05]
dqn (train+AD)           | L: F=64 A=8 M=32 S=32 C=128  |     5.26 |     69.0 |   0.26 ± 0.00 [ 0.25, 0.26]
~~~
