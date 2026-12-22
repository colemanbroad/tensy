package pjrt

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"testing"
	"time"

	xla "github.com/gomlx/go-xla/pjrt"
	"tensy/ad"
	"tensy/check"
	"tensy/stablehlo"
)

type benchStat struct {
	med     float64
	halfIQR float64
	p10     float64
	p90     float64
	n       int
}

func percentileMs(sorted []time.Duration, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return float64(sorted[0].Nanoseconds()) / 1e6
	}
	pos := (p / 100.0) * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	frac := pos - float64(lo)
	vLo := float64(sorted[lo].Nanoseconds()) / 1e6
	vHi := float64(sorted[hi].Nanoseconds()) / 1e6
	return vLo + frac*(vHi-vLo)
}

func summarizeDurs(durs []time.Duration) benchStat {
	cp := append([]time.Duration(nil), durs...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	med := percentileMs(cp, 50)
	q25 := percentileMs(cp, 25)
	q75 := percentileMs(cp, 75)
	p10 := percentileMs(cp, 10)
	p90 := percentileMs(cp, 90)
	return benchStat{
		med:     med,
		halfIQR: (q75 - q25) / 2.0,
		p10:     p10,
		p90:     p90,
		n:       len(cp),
	}
}

func (s benchStat) fmtMedIQR() string {
	return fmt.Sprintf("%5.2f ± %.2f", s.med, s.halfIQR)
}

func (s benchStat) fmtP10P90() string {
	return fmt.Sprintf("[%5.2f,%5.2f]", s.p10, s.p90)
}

func timeExec(t *testing.T, client *xla.Client, mod *stablehlo.CompiledModule, warmup, repeats int) (compileMs float64, st benchStat) {
	t.Helper()
	t0 := time.Now()
	exec, err := CompileStableHLO(client, mod.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile: %v", err)
	}
	defer exec.Destroy()
	compileMs = float64(time.Since(t0).Nanoseconds()) / 1e6

	rng := rand.New(rand.NewSource(7))
	bufs := make([]*xla.Buffer, len(mod.Inputs))
	for i, spec := range mod.Inputs {
		sh := make([]int, len(spec.Dims))
		total := 1
		for k, d := range spec.Dims {
			sh[k] = int(d)
			total *= int(d)
		}
		switch spec.DType {
		case "i1":
			arr := make([]bool, total)
			for k := range arr {
				arr[k] = rng.Intn(2) == 1
			}
			bufs[i], err = xla.ArrayToBuffer(client, arr, sh...)
		case "i64":
			arr := make([]int64, total)
			for k := range arr {
				arr[k] = int64(rng.Intn(64))
			}
			bufs[i], err = ArrayToBufferI64(client, arr, sh...)
		case "f64":
			arr := make([]float64, total)
			for k := range arr {
				arr[k] = rng.NormFloat64() * 0.1
			}
			bufs[i], err = ArrayToBufferF64(client, arr, sh...)
		default:
			arr := make([]float32, total)
			for k := range arr {
				arr[k] = float32(rng.NormFloat64() * 0.1)
			}
			bufs[i], err = ArrayToBufferF32(client, arr, sh...)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer bufs[i].Destroy()
	}

	runOnce := func() {
		outs, err := exec.Execute(bufs...).Done()
		if err != nil {
			t.Fatalf("execute: %v", err)
		}
		for _, o := range outs {
			_ = o.Destroy()
		}
	}
	for i := 0; i < warmup; i++ {
		runOnce()
	}
	durs := make([]time.Duration, repeats)
	for i := 0; i < repeats; i++ {
		ts := time.Now()
		runOnce()
		durs[i] = time.Since(ts)
	}
	return compileMs, summarizeDurs(durs)
}

func TestBenchGoPJRT(t *testing.T) {
	if os.Getenv("TENSY_BENCH") == "" {
		t.Skip("set TENSY_BENCH=1 to run Go+PJRT benchmarks")
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()

	stdBytes, _ := os.ReadFile("../../examples/stdlib.tensy")
	gptBytes, _ := os.ReadFile("../../examples/gpt2.tensy")
	unetBytes, _ := os.ReadFile("../../examples/unet.tensy")

	fmt.Println("\nGo -> StableHLO -> OpenXLA PJRT CPU (ZERO Python!)  |  median ± half-IQR ms [p10, p90]")
	fmt.Println("------------------------------------------------------------------------------------------------------------")
	fmt.Printf("%-28s | %9s | %8s | %13s %-13s | %13s %-13s\n",
		"Benchmark", "Go HLO ms", "XLA ms", "f32 med±IQR", "[p10,p90]", "f64 med±IQR", "[p10,p90]")
	fmt.Println("------------------------------------------------------------------------------------------------------------")

	// 1. GPT-2 loss (L=4 M=64 B=4 N=32 V=256)
	anGpt := check.Analyze([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(stdBytes)},
		{Path: "gpt2.tensy", Src: string(gptBytes)},
	})
	gptDims := map[string]int64{"b": 4, "pos": 32, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 4, "vo": 256, "j": 3}
	t0 := time.Now()
	modGpt32, err := stablehlo.Compile(anGpt, "gptloss", stablehlo.Options{FloatDType: "f32", Dims: gptDims})
	if err != nil {
		t.Fatal(err)
	}
	goHloMs := float64(time.Since(t0).Nanoseconds()) / 1e6
	xlaMs, f32St := timeExec(t, client, modGpt32, 5, 30)
	modGpt64, err := stablehlo.Compile(anGpt, "gptloss", stablehlo.Options{FloatDType: "f64", Dims: gptDims})
	if err != nil {
		t.Fatal(err)
	}
	_, f64St := timeExec(t, client, modGpt64, 5, 30)
	fmt.Printf("%-28s | %9.2f | %8.1f | %13s %-13s | %13s %-13s\n",
		"GPT-2 loss (L=4 M=64 B=4)", goHloMs, xlaMs, f32St.fmtMedIQR(), f32St.fmtP10P90(), f64St.fmtMedIQR(), f64St.fmtP10P90())

	// 2. GPT-2 5-step AdamW training (Go src->src AD, L=3 M=64 B=4 N=24 V=128)
	t0 = time.Now()
	expFiles, err := ad.ExpandGrads([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(stdBytes)},
		{Path: "gpt2.tensy", Src: string(gptBytes)},
	})
	if err != nil {
		t.Fatal(err)
	}
	anExp := check.Analyze(expFiles)
	trDims := map[string]int64{"b": 4, "pos": 24, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 3, "vo": 128, "j": 3, "s": 5}
	modTr32, err := stablehlo.Compile(anExp, "gpttrain", stablehlo.Options{FloatDType: "f32", Dims: trDims})
	if err != nil {
		t.Fatal(err)
	}
	goHloMs = float64(time.Since(t0).Nanoseconds()) / 1e6
	xlaMs, f32St = timeExec(t, client, modTr32, 5, 20)
	modTr64, err := stablehlo.Compile(anExp, "gpttrain", stablehlo.Options{FloatDType: "f64", Dims: trDims})
	if err != nil {
		t.Fatal(err)
	}
	_, f64St = timeExec(t, client, modTr64, 5, 20)
	fmt.Printf("%-28s | %9.2f | %8.1f | %13s %-13s | %13s %-13s\n",
		"GPT-2 train 5st (Go src AD)", goHloMs, xlaMs, f32St.fmtMedIQR(), f32St.fmtP10P90(), f64St.fmtMedIQR(), f64St.fmtP10P90())

	// 3. U-Net 1D (B=4 P=256, widths 16/32/64/64/128, U=4)
	anUnet := check.Analyze([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(stdBytes)},
		{Path: "unet.tensy", Src: string(unetBytes)},
	})
	dconvLeafs := func(pfx string, cin, cout int64) map[string][]int64 {
		return map[string][]int64{
			pfx + ".wa": {3, cin, cout}, pfx + ".wb": {3, cout, cout},
			pfx + ".ga": {cout}, pfx + ".sa": {cout}, pfx + ".gb": {cout}, pfx + ".sb": {cout},
		}
	}
	unetLeafs := map[string][]int64{"x": {4, 256, 4}, "w.wo": {16, 4}, "w.bo": {4}}
	merge := func(m map[string][]int64) {
		for k, v := range m {
			unetLeafs[k] = v
		}
	}
	merge(dconvLeafs("w.inc", 4, 16))
	merge(dconvLeafs("w.d1", 16, 32))
	merge(dconvLeafs("w.d2", 32, 64))
	merge(dconvLeafs("w.d3", 64, 64))
	merge(dconvLeafs("w.d4", 64, 128))
	up := func(pfx string, cin, skip, cout int64) {
		unetLeafs[pfx+".wt"] = []int64{2, cin, cout}
		unetLeafs[pfx+".bt"] = []int64{cout}
		merge(dconvLeafs(pfx+".k", skip+cout, cout))
	}
	up("w.u1", 128, 64, 64)
	up("w.u2", 64, 64, 32)
	up("w.u3", 32, 32, 16)
	up("w.u4", 16, 16, 16)
	uDims := map[string]int64{"b": 4, "p": 256, "c": 4, "u": 4, "r": 2, "k": 3, "m": 16, "d": 16}

	t0 = time.Now()
	modU32, err := stablehlo.Compile(anUnet, "unet", stablehlo.Options{FloatDType: "f32", Dims: uDims, LeafDims: unetLeafs})
	if err != nil {
		t.Fatal(err)
	}
	goHloMs = float64(time.Since(t0).Nanoseconds()) / 1e6
	xlaMs, f32St = timeExec(t, client, modU32, 5, 30)
	modU64, err := stablehlo.Compile(anUnet, "unet", stablehlo.Options{FloatDType: "f64", Dims: uDims, LeafDims: unetLeafs})
	if err != nil {
		t.Fatal(err)
	}
	_, f64St = timeExec(t, client, modU64, 5, 30)
	fmt.Printf("%-28s | %9.2f | %8.1f | %13s %-13s | %13s %-13s\n",
		"U-Net 1D (B=4 P=256)", goHloMs, xlaMs, f32St.fmtMedIQR(), f32St.fmtP10P90(), f64St.fmtMedIQR(), f64St.fmtP10P90())
	fmt.Println("------------------------------------------------------------------------------------------------------------")
}

// Compare the generated input gradient with an explicit dense mask.
// timeExec samples coordinates in [0,64), matching the image side here.
func TestBenchGoPJRTBatchedScatter(t *testing.T) {
	if os.Getenv("TENSY_BENCH") == "" {
		t.Skip("set TENSY_BENCH=1 to run benchmarks")
	}
	files := []check.SourceFile{{Path: "scatter.tensy", Src: `loss(x[b h w], pick : [b s](&h, &w), dy[b s]) = sum{(b s)} dy * x[(h w)=pick]
dense(x[b h w], pick : [b s](&h, &w), dy[b s]) -> [b h w]float
    (i, j) = pick
    p = h * w
    mask = (i * w + j) == (for p. p)
    (sum{s} dy * mask){(h w)=p}
`}}
	grad, err := ad.Differentiate(files, "loss", "x", "grad")
	if err != nil {
		t.Fatal(err)
	}
	an := check.Analyze(append(files, check.SourceFile{Path: "grad.tensy", Src: grad}))
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	opts := stablehlo.Options{FloatDType: "f32", Dims: map[string]int64{"b": 4, "s": 1024, "h": 64, "w": 64}}
	for _, name := range []string{"dense", "loss_grad_x"} {
		mod, err := stablehlo.Compile(an, name, opts)
		if err != nil {
			t.Fatal(err)
		}
		_, stats := timeExec(t, client, mod, 5, 30)
		t.Logf("%s median %.1f us", name, 1000*stats.med)
	}
}
