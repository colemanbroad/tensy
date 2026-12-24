package pjrt

import (
	"math"
	"slices"
	"testing"

	"tensy/check"
	"tensy/stablehlo"
)

func TestPJRTSizeLinesAndRecordWildcardReductions(t *testing.T) {
	src := `i = 4
m = 4
u = 3
p : int

type ToyW
    w : [i m]float
    b : [m]float
    s : [u]float

grad_norm(g : ToyW) -> float
    sqrt(sum{k ; *} g.k ^ 2)

tree_dot(a : ToyW, b : ToyW) -> float
    sum{k ; *} a.k * b.k

tree_mean(g : ToyW) -> float
    mean{k ; *} g.k

all_sum(x[p i]) -> float
    sum{*} x

pool_local(x[p]) -> [o]float
    o = p // 2
    for o. x[p = 2 * o] + x[p = 2 * o + 1]
`
	an := check.Analyze([]check.SourceFile{{Path: "rec_dom.tensy", Src: src}})
	if len(an.Diags) > 0 {
		t.Fatalf("check errors: %v", an.Diags)
	}
	sizes := an.DomainSizesByFile["rec_dom.tensy"]
	if sizes["i"] != 4 || sizes["m"] != 4 || sizes["u"] != 3 {
		t.Fatalf("unexpected domain sizes: %+v", sizes)
	}

	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("pjrt client: %v", err)
	}
	defer client.Destroy()

	// 1. grad_norm(g : ToyW) on real PJRT f64!
	modGN, err := stablehlo.Compile(an, "grad_norm", stablehlo.Options{FloatDType: "f64"})
	if err != nil {
		t.Fatalf("compile grad_norm: %v", err)
	}
	exGN, err := CompileStableHLO(client, modGN.MLIR)
	if err != nil {
		t.Fatalf("pjrt compile grad_norm: %v", err)
	}
	defer exGN.Destroy()

	w := make([]float64, 16)
	for k := range w {
		w[k] = float64(k+1) * 0.25
	}
	b := []float64{-1.0, 2.0, -3.0, 4.0}
	s := []float64{0.5, -0.5, 1.5}
	bw, _ := ArrayToBufferF64(client, w, 4, 4)
	bb, _ := ArrayToBufferF64(client, b, 4)
	bs, _ := ArrayToBufferF64(client, s, 3)
	defer bw.Destroy()
	defer bb.Destroy()
	defer bs.Destroy()

	outs, err := exGN.Execute(bw, bb, bs).Done()
	if err != nil {
		t.Fatalf("exec grad_norm: %v", err)
	}
	gotGN, _, _ := BufferToArrayF64(outs[0])
	_ = outs[0].Destroy()

	var sq float64
	for _, v := range w {
		sq += v * v
	}
	for _, v := range b {
		sq += v * v
	}
	for _, v := range s {
		sq += v * v
	}
	wantGN := math.Sqrt(sq)
	if math.Abs(gotGN[0]-wantGN) > 1e-12 {
		t.Fatalf("grad_norm mismatch: got %.12f want %.12f", gotGN[0], wantGN)
	}
	t.Logf("grad_norm(g : ToyW) via sum{k ; *} g.k^2 on PJRT: %.12f (diff %.2e)", gotGN[0], math.Abs(gotGN[0]-wantGN))

	// 2. tree_dot(a, b) + tree_mean(g) on PJRT
	modMean, err := stablehlo.Compile(an, "tree_mean", stablehlo.Options{FloatDType: "f64"})
	if err != nil {
		t.Fatalf("compile tree_mean: %v", err)
	}
	exMean, err := CompileStableHLO(client, modMean.MLIR)
	if err != nil {
		t.Fatalf("pjrt tree_mean: %v", err)
	}
	defer exMean.Destroy()
	outsM, err := exMean.Execute(bw, bb, bs).Done()
	if err != nil {
		t.Fatalf("exec tree_mean: %v", err)
	}
	gotMean, _, _ := BufferToArrayF64(outsM[0])
	_ = outsM[0].Destroy()
	var sumAll float64
	for _, v := range w {
		sumAll += v
	}
	for _, v := range b {
		sumAll += v
	}
	for _, v := range s {
		sumAll += v
	}
	wantMean := sumAll / float64(len(w)+len(b)+len(s))
	if math.Abs(gotMean[0]-wantMean) > 1e-12 {
		t.Fatalf("tree_mean mismatch: got %.12f want %.12f", gotMean[0], wantMean)
	}

	// 3. Local domain def `o in Pool = p // 2` on PJRT
	modPool, err := stablehlo.Compile(an, "pool_local", stablehlo.Options{
		FloatDType: "f64",
		Dims:       map[string]int64{"p": 6},
	})
	if err != nil {
		t.Fatalf("compile pool_local: %v", err)
	}
	exPool, err := CompileStableHLO(client, modPool.MLIR)
	if err != nil {
		t.Fatalf("pjrt pool_local: %v", err)
	}
	defer exPool.Destroy()
	bx, _ := ArrayToBufferF64(client, []float64{1, 2, 3, 4, 5, 6}, 6)
	defer bx.Destroy()
	outsP, err := exPool.Execute(bx).Done()
	if err != nil {
		t.Fatalf("exec pool_local: %v", err)
	}
	gotPool, dimsPool, _ := BufferToArrayF64(outsP[0])
	_ = outsP[0].Destroy()
	if len(dimsPool) != 1 || dimsPool[0] != 3 || gotPool[0] != 3 || gotPool[1] != 7 || gotPool[2] != 11 {
		t.Fatalf("pool_local unexpected: dims=%v vals=%v", dimsPool, gotPool)
	}
}

func TestRecordProjection(t *testing.T) {
	src := `type Linear
    weight : [i o]float
    bias : [o]float
mix(a[s], w[e i o], b[o], ids : [s]&e)
    p = Linear(weight=w, bias=b)
    q = p[e=ids]
    (a *s q) + (mean{e} p)

# The same result, with loops that map and repeat whole records.
mix_loops(a[s], w[e i o], b[o], ids : [s]&e)
    p = for e. Linear(weight=w, bias=b)
    q = for s. p[e=ids]
    m = mean{e} p
    ms = for s. m
    (a *s q) + (mean{s} ms)

# The same result, with a loop that maps and repeats the items of a tuple.
mix_tuple(a[s], w[e i o], b[o], ids : [s]&e)
    (q, m, c) = for s. (w[e=ids], mean{e} w, b)
    Linear(weight=(a *s q) + (mean{s} m), bias=(a *s c) + b)
`
	for _, fn := range []string{"mix", "mix_loops", "mix_tuple"} {
		t.Run(fn, func(t *testing.T) { checkMix(t, src, fn) })
	}
}

func checkMix(t *testing.T, src, fn string) {
	an := check.Analyze([]check.SourceFile{{Path: "mix.tensy", Src: src}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	mod, err := stablehlo.Compile(an, fn, stablehlo.Options{FloatDType: "f64", Dims: map[string]int64{"s": 3, "e": 2, "i": 1, "o": 2}})
	if err != nil {
		t.Fatal(err)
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
	a, err := ArrayToBufferF64(client, []float64{1, 2, 3}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer a.Destroy()
	w, err := ArrayToBufferF64(client, []float64{1, 2, 3, 4}, 2, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Destroy()
	b, err := ArrayToBufferF64(client, []float64{1, 2}, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Destroy()
	ids, err := ArrayToBufferI64(client, []int64{1, 0, 1}, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer ids.Destroy()
	outs, err := exec.Execute(a, w, b, ids).Done()
	if err != nil {
		t.Fatal(err)
	}
	if len(outs) != 2 {
		t.Fatalf("got %d fields", len(outs))
	}
	// Weighted rows [14,20] plus mean [2,3]. Shared bias gains a factor of seven.
	for i, want := range [][]float64{{16, 23}, {7, 14}} {
		defer outs[i].Destroy()
		got, _, err := BufferToArrayF64(outs[i])
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
			t.Errorf("field %d got %v want %v", i, got, want)
		}
	}
}

func TestIndexAndPredicateReductions(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "reduce.tensy", Src: `stats(x[b i])
    lo = argmin{i} x
    hi = argmax{i} x
    some = any{i} (x > 0)
    every = all{i} (x > 0)
    lo, hi, x[i=hi], 2 if every else (1 if some else 0)
`}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	mod, err := stablehlo.Compile(an, "stats", stablehlo.Options{Dims: map[string]int64{"b": 3, "i": 3}, FloatDType: "f64"})
	if err != nil {
		t.Fatal(err)
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	exe, err := CompileStableHLO(client, mod.MLIR)
	if err != nil {
		t.Fatalf("%v\n%s", err, mod.MLIR)
	}
	defer exe.Destroy()
	input, err := ArrayToBufferF64(client, []float64{-1, 3, 3, 4, 2, 2, -2, -4, 0}, 3, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer input.Destroy()
	out, err := exe.Execute(input).Done()
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range out {
		defer b.Destroy()
	}
	for i, want := range map[int][]int64{0: {0, 1, 1}, 1: {1, 0, 2}, 3: {1, 2, 0}} {
		got, _, err := BufferToArrayI64(out[i])
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("output %d: %v %v, want %v", i, got, err, want)
		}
	}
	got, _, err := BufferToArrayF64(out[2])
	if err != nil || !slices.Equal(got, []float64{3, 4, 0}) {
		t.Fatalf("gather: %v %v", got, err)
	}
}
