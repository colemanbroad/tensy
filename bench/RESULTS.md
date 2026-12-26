# Tensy Benchmark Suite Results

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../docs/grammar.md) for the current rules.

See the [numeric lengths benchmark run](NUMERIC_LENGTHS.md) for the current binder model and packed graph timings.

Complete **Lines-of-Code (AST breakdown + Gradient LoC)** and **Performance (Compile Time + Runtime with error bars across parameter scales)** reference for Tensy.

## Environment & Methodology
- **Machine:** Apple M5 Max (`darwin/arm64`)
- **Python stack:** JAX `0.12.1` (`CpuDevice(id=0)`), NumPy `2.5.5` (`just bench`)
- **Go stack:** `go1.27.4 darwin/arm64`, OpenXLA PJRT CPU plugin `v0.117.2` via `github.com/gomlx/go-xla v0.4.44` (`just go-bench`, `just go-bench-suite`)
- **Timing stats:** `median ± half-IQR` where `half-IQR = (p75 - p25) / 2`, plus `[p10, p90]` in ms.
  - Warmup: 5 runs (2 for NumPy); Repeats: `N = 30` (inference) / `N = 20` (training / large configs).
- **Numerical verification:** All JAX benchmarks assert `< 1e-10` max abs diff (f64) vs NumPy mirrors (`cholesky`, `tril_solve`, `e_step_full`, `log_likelihood_full` `< 1e-12` vs `np.linalg`); Go+PJRT tests verify `4.72e-10` (`gpt2`), `6.44e-10` (`vae`), `5.75e-11` (`diffusion`) max `|AD - FD|`, `5.55e-17` (`moe_capacity`), `3.51e-14` (`lsd3d`), and exact 2D/3D connected component labels.

---

## 1. Lines of Code Breakdown (`just loc`)

AST-classified non-blank, non-comment code lines across all 14 benchmark models in `examples/` (single-line `f(x) = expr` definitions count in `FnBody`; `Idx + Dom + Types + Const + FnHdr + FnBody == Total`):

| Model | Total | Idx | Dom | Types | Const/Alias | FnHdr | FnBody | Chars | NumPy (`tot/wrk`) | PyTorch (`tot/wrk`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **gpt2** | 75 | 10 | 0 | 30 | 4 | 6 | 25 | 1,248 | 125 / 102 | 55 / 42 |
| **unet** | 47 | 3 | 0 | 19 | 0 | 6 | 19 | 1,043 | 37 / 26 | 48 / 19 |
| **unetr** | 94 | 10 | 0 | 47 | 2 | 9 | 26 | 1,953 | 66 / 46 | 94 / 35 |
| **vit3d** | 91 | 19 | 0 | 33 | 0 | 9 | 30 | 1,620 | — | — |
| **moe** | 31 | 0 | 0 | 3 | 0 | 4 | 24 | 661 | — | — |
| **jem** | 172 | 18 | 0 | 50 | 12 | 17 | 75 | 3,789 | — | — |
| **jem2**\* | 26 | 0 | 0 | 0\* | 0 | 2 | 24 | 1,156 | — | — |
| **vae** | 24 | 0 | 0 | 11 | 0 | 4 | 9 | 512 | 16 / 12 | — |
| **diffusion** | 32 | 2 | 0 | 8 | 2 | 4 | 16 | 651 | 28 / 21 | — |
| **gmm** (diag + full) | 45 | 4 | 0 | 4 | 0 | 9 | 28 | 1,437 | 24 / 17 | — |
| **graph** | 28 | 0 | 0 | 9 | 0 | 5 | 14 | 830 | 28 / 22 | — |
| **components** (N-D) | 19 | 0 | 0 | 0 | 0 | 4 | 15 | 644 | 8 / 6† | — |
| **dqn** | 26 | 0 | 0 | 0 | 3 | 2 | 21 | 626 | 27 / 21 | — |
| **lsd** (3D) | 54 | 4 | 0 | 6 | 0 | 4 | 40 | 1,659 | — | — |
| **All 14 models** | **764** | **70** | **0** | **220** | **23** | **85** | **366** | **17,827** | | |
| *stdlib (shared)* | *99* | *0* | *0* | *0* | *0* | *23* | *76* | *2,301* | | |

\*`jem2.tensy` shares `jem.tensy`'s index and `type` definitions (`68` lines) and needs `24` body lines vs `75`.  
†`components_numpy.py` calls `scipy.ndimage.label` rather than implementing N-D label propagation.

### Gradients w.r.t. Parameters LoC (`just loc`)

User code to differentiate any function w.r.t. its parameter struct is **1 line** (`grad{p}(fn)(...)`). The table below also shows the exact pure-Tensy LoC emitted by our Go source-to-source AD (`go/ad`) and hand-written `*_bwd` LoC in NumPy mirrors:

| Model | Target `fn (wrt)` | User Grad LoC | Generated Go AD Total | AD FnHdr | AD FnBody | AD Fns | NumPy `*_bwd` (`tot/wrk`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **gpt2** | `gptloss (p)` | 1 | 194 | 3 | 191 | 3 | 49 / 42 |
| **unet** | `unet (w)` | 1 | not supported‡ | — | — | — | — |
| **unetr** | `unetr (w)` | 1 | 1,054 | 3 | 1,051 | 3 | — |
| **vit3d** | `trunk (p)` | 1 | 131 | 2 | 129 | 2 | — |
| **moe** | `moe_capacity (p)` | 1 | 68 | 1 | 67 | 1 | — |
| **jem** | `jem (w)` | 1 | 1,631 | 6 | 1,625 | 6 | — |
| **jem2** | `jem2 (w)` | 1 | 804 | 6 | 798 | 6 | — |
| **vae** | `vaeloss (w)` | 1 | 83 | 1 | 82 | 1 | — |
| **diffusion** | `dloss (w)` | 1 | 50 | 1 | 49 | 1 | — |
| **graph/gcn** | `gcn (w)` | 1 | 21 | 1 | 20 | 1 | — |
| **graph/egnn** | `egnnh (w)` | 1 | 59 | 1 | 58 | 1 | — |
| **dqn** | `tdloss (w)` | 1 | 17 | 1 | 16 | 1 | 7 / 6 |

*(11 of the 12 parameterized models differentiate via Go source-to-source AD; `jem2`'s structural sharing cuts the generated backward pass in half compared to modular `jem`: `804` vs `1,631` lines.)*

‡`unet` builds records inside its body, which source-to-source AD doesn't support yet. `jax.grad` differentiates it on the JAX backend.

---

## 2. Backend Comparison: Compile Time & Runtime (`f32` & `f64`)

### `f32` Compile Time & Runtime (`just bench` + `just go-bench`)

| Benchmark | NumPy f32 | Native JAX f32 (JIT) | Native `lax` f32 | Tensy → JAX f32 (JIT) | **Go → StableHLO → PJRT f32** (Go+XLA compile) |
|---|---:|---:|---:|---:|---:|
| **GPT-2 loss** (`L=4 M=64 B=4 N=32 V=256`) | `16.62 ± 0.09` | `0.59 ± 0.01` (`64 ms`) | — | `0.57 ± 0.01` (`87 ms`) | **`0.56 ± 0.01`** (`0.5 + 56.7 ms`) |
| **GPT-2 train 5st** (`jax.grad`, `L=3 M=64 B=4 N=24 V=128`) | `51.35 ± 0.96` | `5.62 ± 0.09` (`251 ms`) | — | `5.94 ± 0.07` (`330 ms`) | — |
| **GPT-2 train 5st** (`pure src→src AD`, same dims) | `49.69 ± 0.26` | `5.65 ± 0.05` | — | `8.20 ± 0.08` (`262 ms`) | **`7.73 ± 0.06`** (`9.1 + 173.2 ms`) |
| **U-Net 1D** (`B=4 P=256`, `16/32/64/64/128`) | `17.20 ± 0.13` | `1.33 ± 0.01` (`152 ms`) | `0.85 ± 0.03` | `0.91 ± 0.03` (`128 ms`) | **`0.69 ± 0.01`** (`0.9 + 67.1 ms`) |
| **UNETR 1D** (`B=4 P=256 L=12`) | `15.61 ± 0.09` | `1.52 ± 0.01` (`175 ms`) | `1.03 ± 0.02` | `1.35 ± 0.03` (`186 ms`) | — |

### `f64` Runtime (`median ± half-IQR ms`, `[p10, p90]`)

| Benchmark | Native JAX f64 | Tensy → JAX f64 | **Go → StableHLO → PJRT f64** |
|---|---:|---:|---:|
| **GPT-2 loss** (`L=4 M=64 B=4`) | `1.55 ± 0.03` `[1.49,1.60]` | `1.48 ± 0.02` `[1.45,1.54]` | **`1.46 ± 0.02`** `[1.42,1.53]` |
| **GPT-2 train 5st** (`jax.grad`) | `13.44 ± 0.08` `[13.26,13.57]` | `14.28 ± 0.24` `[13.93,14.56]` | — |
| **GPT-2 train 5st** (`src→src AD`) | `13.31 ± 0.13` `[13.19,13.52]` | `16.06 ± 0.14` `[15.83,16.37]` | **`14.28 ± 0.13`** `[14.12,14.55]` |
| **U-Net 1D** (`B=4 P=256`) | `2.01 ± 0.03` `[1.97,2.06]` | `3.40 ± 0.02` `[3.36,3.49]` | **`2.63 ± 0.03`** `[2.57,2.69]` |
| **UNETR 1D** (`B=4 P=256 L=12`) | `3.11 ± 0.06` `[3.03,3.23]` | `4.73 ± 0.07` `[4.64,4.84]` | — |

---

## 3. Multi-Scale Compile & Runtime Sweep: Go → StableHLO → PJRT CPU (`just go-bench-suite`)

37 configurations across 11 model families (`f32`, zero Python, total suite compile + run = `3.31 s`):

| Model | Parameter Scale | Go Parse+AD+HLO | XLA Compile | **f32 Runtime (`med ± IQR`)** | `[p10, p90]` |
|---|---|---:|---:|---:|---:|
| **gpt2 (fwd)** | `S: L=2 M=32 B=2 N=16 V=128` | `3.98 ms` | `67.7 ms` | `0.06 ± 0.00 ms` | `[0.05, 0.07]` |
| **gpt2 (fwd)** | `M: L=4 M=64 B=4 N=32 V=256` | `2.42 ms` | `39.6 ms` | `0.56 ± 0.02 ms` | `[0.54, 0.62]` |
| **gpt2 (fwd)** | `L: L=6 M=128 B=4 N=64 V=512` | `2.52 ms` | `44.6 ms` | `2.32 ± 0.03 ms` | `[2.27, 2.37]` |
| **gpt2 (grad p)** | `S: L=2 M=32 B=2 N=16 V=128` | `10.37 ms` | `141.9 ms` | `0.19 ± 0.00 ms` | `[0.18, 0.20]` |
| **gpt2 (grad p)** | `M: L=3 M=64 B=4 N=24 V=128` | `10.56 ms` | `116.0 ms` | `1.52 ± 0.02 ms` | `[1.50, 1.56]` |
| **gpt2 (grad p)** | `L: L=4 M=128 B=4 N=32 V=256` | `10.68 ms` | `120.5 ms` | `4.37 ± 0.05 ms` | `[4.31, 4.46]` |
| **gpt2 (train 5st)** | `S: L=2 M=32 B=2 N=16 V=128` | `8.22 ms` | `169.2 ms` | `0.87 ± 0.01 ms` | `[0.84, 0.89]` |
| **gpt2 (train 5st)** | `M: L=3 M=64 B=4 N=24 V=128` | `8.72 ms` | `167.1 ms` | `7.73 ± 0.05 ms` | `[7.65, 7.82]` |
| **unet (fwd)** | `S: B=2 P=128 C=16..128` | `1.98 ms` | `122.2 ms` | `0.31 ± 0.01 ms` | `[0.29, 0.32]` |
| **unet (fwd)** | `M: B=4 P=256 C=16..128` | `2.13 ms` | `64.2 ms` | `0.70 ± 0.01 ms` | `[0.67, 0.72]` |
| **unet (fwd)** | `L: B=4 P=512 C=16..128` | `2.17 ms` | `64.0 ms` | `1.09 ± 0.02 ms` | `[1.06, 1.13]` |
| **vit3d (trunk fwd)** | `S: L=4 Tok=64 M=64` | `2.18 ms` | `30.1 ms` | `0.26 ± 0.00 ms` | `[0.25, 0.27]` |
| **vit3d (trunk fwd)** | `L: L=6 Tok=128 M=128` | `2.16 ms` | `34.7 ms` | `1.24 ± 0.02 ms` | `[1.22, 1.26]` |
| **vit3d (trunk vjp)** | `S: L=4 Tok=64 M=64` | `9.16 ms` | `73.7 ms` | `1.39 ± 0.02 ms` | `[1.35, 1.41]` |
| **moe_capacity (fwd)** | `S: N=32 M=32 F=64 E=4 K=2` | `2.15 ms` | `27.0 ms` | `0.06 ± 0.00 ms` | `[0.06, 0.07]` |
| **moe_capacity (fwd)** | `M: N=64 M=64 F=128 E=8 K=2` | `1.78 ms` | `22.6 ms` | `0.21 ± 0.01 ms` | `[0.19, 0.22]` |
| **moe_capacity (fwd)** | `L: N=128 M=64 F=256 E=8 K=2` | `1.53 ms` | `21.8 ms` | `0.63 ± 0.01 ms` | `[0.62, 0.66]` |
| **vae (fwd)** | `S: B=16 P=64 K=64 Q=16` | `1.66 ms` | `46.7 ms` | `0.02 ± 0.00 ms` | `[0.02, 0.03]` |
| **vae (grad w)** | `S: B=16 P=64 K=64 Q=16` | `5.83 ms` | `43.5 ms` | `0.05 ± 0.00 ms` | `[0.04, 0.05]` |
| **vae (fwd)** | `L: B=64 P=784 K=256 Q=32` | `1.79 ms` | `15.2 ms` | `0.16 ± 0.01 ms` | `[0.16, 0.17]` |
| **vae (grad w)** | `L: B=64 P=784 K=256 Q=32` | `5.46 ms` | `38.6 ms` | `0.42 ± 0.01 ms` | `[0.41, 0.45]` |
| **diffusion (dloss)** | `S: B=16 D=32 K=64 F=16 T=20` | `2.03 ms` | `39.5 ms` | `0.02 ± 0.00 ms` | `[0.02, 0.03]` |
| **diffusion (grad w)** | `S: B=16 D=32 K=64 F=16 T=20` | `6.24 ms` | `45.1 ms` | `0.04 ± 0.00 ms` | `[0.04, 0.04]` |
| **diffusion (grad w)** | `L: B=64 D=64 K=256 F=32 T=50` | `6.42 ms` | `45.5 ms` | `0.17 ± 0.00 ms` | `[0.16, 0.18]` |
| **diffusion (sample)** | `L: B=64 D=64 K=256 F=32 T=50` | `1.72 ms` | `23.2 ms` | `1.31 ± 0.01 ms` | `[1.30, 1.34]` |
| **gmm (em 10it, diag)** | `S: N=128 K=4 D=8 I=10` | `1.84 ms` | `19.6 ms` | `0.07 ± 0.01 ms` | `[0.06, 0.08]` |
| **gmm (em 10it, diag)** | `L: N=512 K=8 D=16 I=10` | `2.08 ms` | `24.6 ms` | `0.55 ± 0.01 ms` | `[0.54, 0.58]` |
| **gmm (em_full 10it)** | `S: N=128 K=4 D=8 I=10` | `2.13 ms` | `54.9 ms` | `0.24 ± 0.01 ms` | `[0.22, 0.25]` |
| **gmm (em_full 10it)** | `L: N=512 K=8 D=16 I=10` | `1.82 ms` | `60.2 ms` | `4.55 ± 0.10 ms` | `[4.48, 4.85]` |
| **graph/gcn (fwd)** | `S: V=64 E=256 M=32` | `2.16 ms` | `16.4 ms` | `0.01 ± 0.00 ms` | `[0.01, 0.03]` |
| **graph/gcn (fwd)** | `L: V=256 E=1024 M=64` | `2.26 ms` | `13.5 ms` | `0.03 ± 0.00 ms` | `[0.03, 0.03]` |
| **graph/gat (fwd)** | `L: V=256 E=1024 M=64` | `2.38 ms` | `19.3 ms` | `0.14 ± 0.01 ms` | `[0.13, 0.15]` |
| **graph/egnn (fwd)** | `L: V=256 E=1024 M=64 J=64` | `1.91 ms` | `20.8 ms` | `0.16 ± 0.01 ms` | `[0.14, 0.17]` |
| **components (3D, N-D)** | `S: 8x8x8 I=24` | `1.96 ms` | `87.8 ms` | `0.04 ± 0.01 ms` | `[0.04, 0.06]` |
| **components (3D, N-D)** | `L: 16x16x16 I=48` | `1.92 ms` | `127.1 ms` | `0.53 ± 0.01 ms` | `[0.51, 0.55]` |
| **dqn (train+AD)** | `S: F=16 A=4 M=8 S=16 C=32` | `4.13 ms` | `25.1 ms` | `0.05 ± 0.00 ms` | `[0.05, 0.06]` |
| **dqn (train+AD)** | `L: F=64 A=8 M=32 S=32 C=128` | `4.66 ms` | `63.9 ms` | `0.28 ± 0.01 ms` | `[0.27, 0.29]` |

### Real-World Bioimage Benchmark: 3D Local Shape Descriptors (`examples/lsd.tensy` vs `lsd_neuron_segmentation/src/lsd/compute.py`)

Verified across all 10 channels (`off_z/y/x`, `var_zz/yy/xx`, `corr_zy/zx/yx`, `count`, 48,000 f64 voxels, anisotropic `voxel_size=(40, 8, 8)`) to **`3.514e-14`** max abs diff against JAX `compute_LSD`. Native 1D `blur1` (`stablehlo.convolution`) + scalar `"stablehlo.if"` short-circuiting (`-1` padded labels skipped with zero runtime penalty):

| 3D LSD Config (`f32`, Apple M5 Max) | JAX `compute_LSD` JIT | **Go+PJRT Compile** | JAX `compute_LSD` Runtime | **Go → PJRT Runtime** | Speedup |
|---|---:|---:|---:|---:|---:|
| `32×64×64` (5 objs, `max_labels=16`) | `567.4 ms` | **`78.8 ms`** (`7.2×` faster) | `31.60 ± 0.08 ms` | **`26.06 ± 0.18 ms`** | **1.21×** |
| `32×64×64` (5 objs, `max_labels=64`) | `557.4 ms` | **`67.4 ms`** (`8.3×` faster) | `31.78 ± 0.06 ms` | **`26.22 ± 0.22 ms`** | **1.21×** |
| `64×64×64` (8 objs, `max_labels=32`) | `800.8 ms` | **`72.3 ms`** (`11.1×` faster) | `111.62 ± 0.24 ms` | **`83.58 ± 0.65 ms`** | **1.34×** |

---

## 4. Historical Progression (`f32` median ms)

| Milestone | GPT-2 loss | GPT-2 train 5st (`jax.grad`) | GPT-2 train 5st (`src→src AD`) | U-Net 1D | UNETR 1D |
|---|---:|---:|---:|---:|---:|
| **2026-12-15:** Initial Tensy → JAX (gather spatial ops) | `0.58 ms` | `6.74 ms` | — | `3.88 ms` | `1.88 ms` |
| **2026-12-16:** Initial source-to-source AD (2× fwd scan, separate VJPs, dense embed grad) | `0.55 ms` | `6.51 ms` | `14.12 ms` | `1.13 ms` | `1.31 ms` |
| **2026-12-16:** After 4 perf wins (CSE + combined VJP + single-fwd AD, scatter-add, native `lax`, fused `tree_map`) | `0.56 ms` | `6.50 ms` | `8.88 ms` | `0.94 ms` | `1.06 ms` |
| **2026-12-16:** Zero-Python **Go → StableHLO → PJRT CPU** (Go AD `--remat` + native spatial/scatter) | **`0.56 ± 0.02 ms`** | — | **`9.31 ± 0.04 ms`** | **`0.70 ± 0.03 ms`** | — |
| **2026-12-17:** Min-cut residual-saving Go AD (default) + zero-transpose layout + `^2/^3` strength reduction + `stopgrad(max)` softmax | **`0.55 ± 0.01 ms`** | — | **`7.73 ± 0.05 ms`** (`14.23 ms` f64) | **`0.69 ± 0.02 ms`** | — |
| **2026-12-21:** Index-first refactor (`to`/`over`, `Ix(a)`, chained comparisons, `for`/`scan`, pure-Tensy `cholesky`/`tril_solve`) | **`0.56 ± 0.01 ms`** | **`5.94 ± 0.07 ms`** | **`7.73 ± 0.06 ms`** (Go) / `8.20 ms` (JAX) | **`0.69 ± 0.01 ms`** | `1.35 ± 0.03 ms` |

---

## Reproducing
```sh
just loc             # AST LoC & Grad-LoC tables for all 14 models
just bench           # NumPy, Native JAX, Native lax, Tensy -> JAX (compile + f32/f64 runtime)
just go-bench        # Go -> StableHLO -> PJRT CPU core f32/f64 comparison
just go-bench-suite  # 37-config multi-scale compile + runtime sweep on Go -> StableHLO -> PJRT
```
