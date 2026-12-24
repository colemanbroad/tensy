package pjrt

import (
	"math"
	"os"
	"strings"
	"testing"

	xla "github.com/gomlx/go-xla/pjrt"
	"tensy/check"
	"tensy/schedule"
	"tensy/stablehlo"
)

func TestPJRTAxisPackFoldAndCompileTimeFnArgs(t *testing.T) {
	src := `z : int
h : int
w : int
p : int
k : int
kz : int

bg = 1e9
lmin(a[...], b[...]) = a if a < b else b

# ---- 2. N-D Jacobi parallel axis reduction (` + "`min{p of (h w)}`" + `) ----
nbr1(lb[p ...])
    lm[p] = lb[p = p - 1] if p > 0 else bg
    lp[p] = lb[p = p + 1] if p < |p| - 1 else bg
    lmin(lb, lmin(lm, lp))

jacobi_step2d(lb[h w], fg : [h w]bool)
    min{p of (h w)} nbr1{p}(lb)

# ---- 3. N-D isotropic separable blur via ordered axis-tuple fold ----
blur1(a[p ...], g[k])
    r = (k - 1) // 2
    for p. sum{k} (a[p = p + k - r] if 0 <= p + k - r < |p| else 0) * g

blur_nd(a[(s) ...], g[k])
    for d of s with x = a
        blur1{p = d}(x, g)
blur2d_nd(a[h w], g[k]) = blur_nd{s = (h w)}(a, g)

# ---- 4. Compile-time function arguments (` + "`blocked(f(x[p], w), ...)`" + `) ----
blocked(f(x[p], w), w[...], blk : int, halo : int, x[p]) -> [p]float
    g = (p + blk - 1) // blk
    v = blk + 2 * halo
    xb[g v] = x[p = blk * g + v - halo] if 0 <= blk * g + v - halo < p else 0.0
    yb = f{p = v}(xb, w)
    for p. yb[g = p // blk, v = p % blk + halo]

run_blocked_direct(x[p], w[k]) -> [p]float
    blocked(blur1, w, 4, 2, x)

run_blocked_bound(x[p], w[kz]) -> [p]float
    blocked(blur1{k = kz}, w, 4, 2, x)

run_whole(x[p], w[k]) -> [p]float
    blur1(x, w)
`
	components, err := os.ReadFile("../../examples/components.tensy")
	if err != nil {
		t.Fatal(err)
	}
	an := check.Analyze([]check.SourceFile{{Path: "exp.tensy", Src: src}, {Path: "components.tensy", Src: string(components)}})
	if len(an.Diags) > 0 {
		t.Fatalf("check errors: %v", an.Diags)
	}

	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("pjrt client: %v", err)
	}
	defer client.Destroy()

	// 2D connected components from the example.
	{
		sc, _ := schedule.Parse("out: layout h w\n")
		mod, err := stablehlo.Compile(an, "components2d", stablehlo.Options{
			FloatDType: "f64", Dims: map[string]int64{"h": 4, "w": 4}, StaticArgs: map[string]int64{"steps": 10}, Schedule: sc,
		})
		if err != nil {
			t.Fatalf("compile components2d: %v", err)
		}
		ex, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatalf("pjrt components2d: %v", err)
		}
		defer ex.Destroy()
		// The two regions touch only at a corner.
		fg := make([]bool, 16)
		fg[0], fg[1], fg[5] = true, true, true
		fg[10], fg[11] = true, true
		bFg, _ := xla.ArrayToBuffer(client, fg, 4, 4)
		defer bFg.Destroy()
		outs, err := ex.Execute(bFg).Done()
		if err != nil {
			t.Fatalf("exec components2d: %v", err)
		}
		vals, _, err := BufferToArrayI64(outs[0])
		_ = outs[0].Destroy()
		if err != nil {
			t.Fatal(err)
		}
		if vals[0] != 1 || vals[1] != 1 || vals[5] != 1 || vals[10] != 11 || vals[11] != 11 || vals[6] != 0 {
			t.Fatalf("components2d unexpected labels: %v", vals)
		}
		t.Logf("components2d on PJRT: exact labels verified!")
	}

	// Test 2 & 3: Jacobi `min{p in (h w)}` and N-D `blur_nd{(h w)}` (emits 2 native 1D convs!)
	{
		modJ, err := stablehlo.Compile(an, "jacobi_step2d", stablehlo.Options{
			FloatDType: "f64", Dims: map[string]int64{"h": 4, "w": 4},
		})
		if err != nil {
			t.Fatalf("compile jacobi_step2d: %v", err)
		}
		if !strings.Contains(modJ.MLIR, "stablehlo.minimum") {
			t.Fatalf("expected stablehlo.minimum for min{p of (h w)}")
		}

		modB, err := stablehlo.Compile(an, "blur2d_nd", stablehlo.Options{
			FloatDType: "f64", Dims: map[string]int64{"h": 6, "w": 6, "k": 3},
		})
		if err != nil {
			t.Fatalf("compile blur2d_nd: %v", err)
		}
		if n := strings.Count(modB.MLIR, "stablehlo.convolution"); n != 2 {
			t.Fatalf("expected 2 native 1D convs for blur_nd{(h w)}, got %d", n)
		}
		t.Logf("blur_nd{(h w)} via for d of s lowered to 2 native 1D convolutions!")
	}

	// Test 4: Compile-time function arguments `blocked(blur1, ...)` AND `blocked(blur1{k=kz}, ...)` vs whole `blur1`!
	{
		dims := map[string]int64{"p": 12, "k": 5, "kz": 5}
		modWhole, err := stablehlo.Compile(an, "run_whole", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("compile run_whole: %v", err)
		}
		modBlk, err := stablehlo.Compile(an, "run_blocked_direct", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("compile run_blocked_direct: %v", err)
		}
		modBound, err := stablehlo.Compile(an, "run_blocked_bound", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("compile run_blocked_bound: %v", err)
		}
		exW, _ := CompileStableHLO(client, modWhole.MLIR)
		exB, _ := CompileStableHLO(client, modBlk.MLIR)
		exK, _ := CompileStableHLO(client, modBound.MLIR)
		defer exW.Destroy()
		defer exB.Destroy()
		defer exK.Destroy()

		x := make([]float64, 12)
		for i := range x {
			x[i] = math.Sin(float64(i)*0.7) + 0.5
		}
		w := []float64{0.1, 0.2, 0.4, 0.2, 0.1}
		bx, _ := ArrayToBufferF64(client, x, 12)
		bw, _ := ArrayToBufferF64(client, w, 5)
		defer bx.Destroy()
		defer bw.Destroy()

		oW, _ := exW.Execute(bx, bw).Done()
		oB, _ := exB.Execute(bx, bw).Done()
		oK, _ := exK.Execute(bx, bw).Done()
		rW, _, _ := BufferToArrayF64(oW[0])
		rB, _, _ := BufferToArrayF64(oB[0])
		rK, _, _ := BufferToArrayF64(oK[0])
		_ = oW[0].Destroy()
		_ = oB[0].Destroy()
		_ = oK[0].Destroy()

		maxD1, maxD2 := 0.0, 0.0
		for i := range rW {
			if d := math.Abs(rW[i] - rB[i]); d > maxD1 {
				maxD1 = d
			}
			if d := math.Abs(rW[i] - rK[i]); d > maxD2 {
				maxD2 = d
			}
		}
		if maxD1 > 1e-13 || maxD2 > 1e-13 {
			t.Fatalf("blocked fn-arg mismatch vs whole: direct=%.3e bound=%.3e\nwhole=%v\nblk  =%v", maxD1, maxD2, rW, rB)
		}
		t.Logf("blocked(blur1) and blocked(blur1{k=kz}) vs whole blur1 on PJRT: max diff = %.2e / %.2e", maxD1, maxD2)
	}
}

func TestReduceWeightedPatches(t *testing.T) {
	src, err := os.ReadFile("../../examples/patches.tensy")
	if err != nil {
		t.Fatal(err)
	}
	const entry = `
detail(x[h w], a[u v], b[i j]) = bandpass{(h w) (u v) (i j)}(x, a, b)
`
	an := check.Analyze([]check.SourceFile{{Path: "patches.tensy", Src: string(src) + entry}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	mod, err := stablehlo.Compile(an, "detail", stablehlo.Options{
		FloatDType: "f64",
		Dims:       map[string]int64{"h": 2, "w": 3, "u": 1, "v": 1, "i": 2, "j": 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(mod.MLIR, "stablehlo.while") != 2 || strings.Contains(mod.MLIR, "tensor<2x3x2x3x") {
		t.Fatal("expected one kernel position per iteration")
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	exec, err := CompileStableHLO(client, mod.MLIR)
	if err != nil {
		t.Fatal(err)
	}
	defer exec.Destroy()
	input, err := ArrayToBufferF64(client, []float64{1, 2, 3, 4, 5, 6}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Destroy()
	identity, err := ArrayToBufferF64(client, []float64{1}, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer identity.Destroy()
	out, err := exec.Execute(input, identity, input).Done()
	if err != nil {
		t.Fatal(err)
	}
	defer out[0].Destroy()
	got, _, err := BufferToArrayF64(out[0])
	if err != nil {
		t.Fatal(err)
	}
	for i, wide := range []float64{17, 32, 23, 58, 91, 58} {
		if got[i] != float64(i+1)-wide {
			t.Fatalf("bandpass: %v", got)
		}
	}
}
