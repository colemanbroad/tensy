package pjrt

import (
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	xla "github.com/gomlx/go-xla/pjrt"
	"tensy/ad"
	"tensy/check"
	"tensy/stablehlo"
)

func loadExamples(t *testing.T, names ...string) *check.Analysis {
	t.Helper()
	var files []check.SourceFile
	for _, n := range names {
		p := "../../examples/" + n
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, check.SourceFile{Path: p, Src: string(b)})
	}
	an := check.Analyze(files)
	if len(an.Diags) > 0 {
		t.Fatalf("check errors: %v", an.Diags)
	}
	return an
}

func TestPJRTSoftmaxAndMoEAndGPT2Loss(t *testing.T) {
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()

	// 1. Softmax numerical verification
	anStd := loadExamples(t, "stdlib.tensy")
	modSoft, err := stablehlo.Compile(anStd, "softmax", stablehlo.Options{
		FloatDType: "f64",
		Dims:       map[string]int64{"i": 4},
	})
	if err != nil {
		t.Fatalf("compile softmax: %v", err)
	}
	execSoft, err := CompileStableHLO(client, modSoft.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile softmax: %v\nMLIR:\n%s", err, modSoft.MLIR)
	}
	defer execSoft.Destroy()

	xIn := []float64{1.0, 2.0, 3.0, 4.0}
	bufIn, err := ArrayToBufferF64(client, xIn, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer bufIn.Destroy()
	outs, err := execSoft.Execute(bufIn).Done()
	if err != nil {
		t.Fatal(err)
	}
	gotSoft, dims, err := BufferToArrayF64(outs[0])
	if err != nil {
		t.Fatal(err)
	}
	if len(dims) != 1 || dims[0] != 4 {
		t.Fatalf("unexpected softmax dims: %v", dims)
	}
	var sumE float64
	for _, v := range xIn {
		sumE += math.Exp(v - 4.0)
	}
	for i, v := range xIn {
		want := math.Exp(v-4.0) / sumE
		if math.Abs(gotSoft[i]-want) > 1e-12 {
			t.Fatalf("softmax[%d] = %g, want %g", i, gotSoft[i], want)
		}
	}

	// 2. MoE: verify topk + moe_capacity (full cap) == moe_gather on OpenXLA PJRT (< 1e-12 f64!)
	anMoe := loadExamples(t, "stdlib.tensy", "moe.tensy")
	N, M, F, E, K := 6, 4, 8, 4, 2
	modCap, err := stablehlo.Compile(anMoe, "moe_capacity", stablehlo.Options{
		FloatDType: "f64",
		Dims:       map[string]int64{"n": int64(N), "m": int64(M), "f": int64(F), "e": int64(E)},
		StaticArgs: map[string]int64{"k": int64(K), "cap": int64(N * K)},
	})
	if err != nil {
		t.Fatalf("compile moe_capacity: %v", err)
	}
	execCap, err := CompileStableHLO(client, modCap.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile moe_capacity: %v\nMLIR:\n%s", err, modCap.MLIR)
	}
	defer execCap.Destroy()

	rng := rand.New(rand.NewSource(42))
	randF64 := func(n int) []float64 {
		s := make([]float64, n)
		for i := range s {
			s[i] = rng.NormFloat64() * 0.5
		}
		return s
	}
	xData := randF64(N * M)
	wrData := randF64(E * M)
	wgData := randF64(E * M * F)
	wuData := randF64(E * M * F)
	wdData := randF64(E * M * F)
	bX, _ := ArrayToBufferF64(client, xData, N, M)
	bWr, _ := ArrayToBufferF64(client, wrData, E, M)
	bWg, _ := ArrayToBufferF64(client, wgData, E, M, F)
	bWu, _ := ArrayToBufferF64(client, wuData, E, M, F)
	bWd, _ := ArrayToBufferF64(client, wdData, E, M, F)
	defer bX.Destroy()
	defer bWr.Destroy()
	defer bWg.Destroy()
	defer bWu.Destroy()
	defer bWd.Destroy()

	capOuts, err := execCap.Execute(bX, bWr, bWg, bWu, bWd).Done()
	if err != nil {
		t.Fatalf("execute moe_capacity: %v", err)
	}
	gotCap, _, err := BufferToArrayF64(capOuts[0])
	if err != nil {
		t.Fatal(err)
	}

	// Reference SwiGLU MoE in pure Go
	silu := func(v float64) float64 { return v / (1 + math.Exp(-v)) }
	wantCap := make([]float64, N*M)
	for n := 0; n < N; n++ {
		logits := make([]float64, E)
		for e := 0; e < E; e++ {
			for m := 0; m < M; m++ {
				logits[e] += xData[n*M+m] * wrData[e*M+m]
			}
		}
		// top-K descending, ties by lower index
		picked := make([]int, K)
		used := make([]bool, E)
		for r := 0; r < K; r++ {
			best := -1
			for e := 0; e < E; e++ {
				if !used[e] && (best < 0 || logits[e] > logits[best]) {
					best = e
				}
			}
			picked[r] = best
			used[best] = true
		}
		mx := logits[picked[0]]
		var denom float64
		gates := make([]float64, K)
		for r := 0; r < K; r++ {
			gates[r] = math.Exp(logits[picked[r]] - mx)
			denom += gates[r]
		}
		for r := 0; r < K; r++ {
			gates[r] /= denom
			e := picked[r]
			h := make([]float64, F)
			for f := 0; f < F; f++ {
				var gsum, usum float64
				for m := 0; m < M; m++ {
					gsum += xData[n*M+m] * wgData[(e*M+m)*F+f]
					usum += xData[n*M+m] * wuData[(e*M+m)*F+f]
				}
				h[f] = silu(gsum) * usum
			}
			for m := 0; m < M; m++ {
				var y float64
				for f := 0; f < F; f++ {
					y += h[f] * wdData[(e*M+m)*F+f]
				}
				wantCap[n*M+m] += gates[r] * y
			}
		}
	}
	var maxDiff float64
	for i := range wantCap {
		if d := math.Abs(gotCap[i] - wantCap[i]); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-12 {
		t.Fatalf("moe_capacity max diff = %g > 1e-12", maxDiff)
	}
	t.Logf("moe_capacity on OpenXLA PJRT CPU: max diff vs reference = %.3e", maxDiff)

	// 3. GPT-2 loss (`stablehlo.while` + `layernorm` + `attn_masked` + `gelutanh` + `xent`) compiles & executes on PJRT!
	anGpt := loadExamples(t, "stdlib.tensy", "gpt2.tensy")
	modGpt, err := stablehlo.Compile(anGpt, "gptloss", stablehlo.Options{
		FloatDType: "f32",
		Dims: map[string]int64{
			"b": 2, "pos": 8, "dim": 16, "h": 2, "c": 8, "f": 32, "l": 2, "vo": 32, "j": 3,
		},
	})
	if err != nil {
		t.Fatalf("compile gptloss: %v", err)
	}
	execGpt, err := CompileStableHLO(client, modGpt.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile gptloss: %v", err)
	}
	defer execGpt.Destroy()

	gptBufs := make([]*xla.Buffer, len(modGpt.Inputs))
	for i, spec := range modGpt.Inputs {
		intDims := make([]int, len(spec.Dims))
		total := 1
		for k, d := range spec.Dims {
			intDims[k] = int(d)
			total *= int(d)
		}
		if spec.DType == "i64" {
			arr := make([]int64, total)
			for k := range arr {
				arr[k] = int64(k % 32)
			}
			gptBufs[i], err = ArrayToBufferI64(client, arr, intDims...)
		} else {
			arr := make([]float32, total)
			for k := range arr {
				arr[k] = float32(rng.NormFloat64() * 0.1)
			}
			gptBufs[i], err = ArrayToBufferF32(client, arr, intDims...)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer gptBufs[i].Destroy()
	}
	gptOuts, err := execGpt.Execute(gptBufs...).Done()
	if err != nil {
		t.Fatalf("execute gptloss: %v", err)
	}
	lossVal, _, err := BufferToArrayF32(gptOuts[0])
	if err != nil {
		t.Fatal(err)
	}
	if len(lossVal) != 1 || math.IsNaN(float64(lossVal[0])) || lossVal[0] <= 0 {
		t.Fatalf("unexpected gptloss output: %v", lossVal)
	}
	t.Logf("gptloss on OpenXLA PJRT CPU (ZERO Python!): loss = %.6f", lossVal[0])

	// 4. Test topk (`stablehlo.scatter`) on PJRT!
	modTopk, err := stablehlo.Compile(anMoe, "topk", stablehlo.Options{
		FloatDType: "f64",
		Dims:       map[string]int64{"e": 5},
		StaticArgs: map[string]int64{"k": 3},
	})
	if err != nil {
		t.Fatalf("compile topk: %v", err)
	}
	execTopk, err := CompileStableHLO(client, modTopk.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile topk (scatter): %v\nMLIR:\n%s", err, modTopk.MLIR)
	}
	defer execTopk.Destroy()
	bZ, _ := ArrayToBufferF64(client, []float64{1.0, 4.0, 4.0, 2.0, 5.0}, 5)
	defer bZ.Destroy()
	tkOuts, err := execTopk.Execute(bZ).Done()
	if err != nil {
		t.Fatalf("execute topk: %v", err)
	}
	gotTk, _, err := BufferToArrayI64(tkOuts[0])
	if err != nil {
		t.Fatal(err)
	}
	wantTk := []int64{4, 1, 2}
	for i := range wantTk {
		if gotTk[i] != wantTk[i] {
			t.Fatalf("topk = %v, want %v", gotTk, wantTk)
		}
	}

	// 5. Test 1D U-Net (`stablehlo.convolution` + `stablehlo.reduce_window` + `stablehlo.concatenate`) on PJRT!
	anUnet := loadExamples(t, "stdlib.tensy", "unet.tensy")
	dconvLeafs := func(pfx string, cin, cout int64) map[string][]int64 {
		return map[string][]int64{
			pfx + ".wa": {3, cin, cout}, pfx + ".wb": {3, cout, cout},
			pfx + ".ga": {cout}, pfx + ".sa": {cout}, pfx + ".gb": {cout}, pfx + ".sb": {cout},
		}
	}
	unetLeafs := map[string][]int64{
		"x": {2, 64, 4}, "w.wo": {16, 3}, "w.bo": {3},
	}
	mergeLeafs := func(m map[string][]int64) {
		for k, v := range m {
			unetLeafs[k] = v
		}
	}
	mergeLeafs(dconvLeafs("w.inc", 4, 16))
	mergeLeafs(dconvLeafs("w.d1", 16, 32))
	mergeLeafs(dconvLeafs("w.d2", 32, 64))
	mergeLeafs(dconvLeafs("w.d3", 64, 64))
	mergeLeafs(dconvLeafs("w.d4", 64, 128))
	upLeafs := func(pfx string, cin, skip, cout int64) {
		unetLeafs[pfx+".wt"] = []int64{2, cin, cout}
		unetLeafs[pfx+".bt"] = []int64{cout}
		mergeLeafs(dconvLeafs(pfx+".k", skip+cout, cout))
	}
	upLeafs("w.u1", 128, 64, 64)
	upLeafs("w.u2", 64, 64, 32)
	upLeafs("w.u3", 32, 32, 16)
	upLeafs("w.u4", 16, 16, 16)

	modUnet, err := stablehlo.Compile(anUnet, "unet", stablehlo.Options{
		FloatDType: "f32",
		Dims:       map[string]int64{"b": 2, "p": 64, "c": 4, "u": 3, "r": 2, "k": 3, "m": 16, "d": 16},
		LeafDims:   unetLeafs,
	})
	if err != nil {
		t.Fatalf("compile unet: %v", err)
	}
	execUnet, err := CompileStableHLO(client, modUnet.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile unet: %v", err)
	}
	defer execUnet.Destroy()
	uBufs := make([]*xla.Buffer, len(modUnet.Inputs))
	for i, spec := range modUnet.Inputs {
		intDims := make([]int, len(spec.Dims))
		total := 1
		for k, d := range spec.Dims {
			intDims[k] = int(d)
			total *= int(d)
		}
		arr := make([]float32, total)
		for k := range arr {
			arr[k] = float32(rng.NormFloat64() * 0.1)
		}
		uBufs[i], err = ArrayToBufferF32(client, arr, intDims...)
		if err != nil {
			t.Fatal(err)
		}
		defer uBufs[i].Destroy()
	}
	uOuts, err := execUnet.Execute(uBufs...).Done()
	if err != nil {
		t.Fatalf("execute unet: %v", err)
	}
	uOut, uDims, err := BufferToArrayF32(uOuts[0])
	if err != nil {
		t.Fatal(err)
	}
	if len(uDims) != 3 || uDims[0] != 2 || uDims[1] != 64 || uDims[2] != 3 {
		t.Fatalf("unexpected unet output dims: %v", uDims)
	}
	for _, v := range uOut {
		if math.IsNaN(float64(v)) {
			t.Fatalf("unet produced NaN")
		}
	}
	t.Logf("unet on OpenXLA PJRT CPU (ZERO Python!): output shape = %v, first = %.6f", uDims, uOut[0])
}

func TestPJRTGPT2Train5Steps(t *testing.T) {
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()

	stdBytes, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	gptBytes, err := os.ReadFile("../../examples/gpt2.tensy")
	if err != nil {
		t.Fatal(err)
	}
	expanded, err := ad.ExpandGrads([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(stdBytes)},
		{Path: "gpt2.tensy", Src: string(gptBytes)},
	})
	if err != nil {
		t.Fatalf("ExpandGrads: %v", err)
	}
	anExp := check.Analyze(expanded)
	if len(anExp.Diags) > 0 {
		t.Fatalf("expanded check errors: %v", anExp.Diags)
	}

	dims := map[string]int64{
		"b": 2, "pos": 6, "dim": 8, "h": 2, "c": 4, "f": 16, "l": 2, "vo": 12, "j": 3, "s": 5,
	}

	// 1. Compile gptloss (f64) and gptloss_grad_p (f64) and verify finite-difference gradients on PJRT!
	modLoss, err := stablehlo.Compile(anExp, "gptloss", stablehlo.Options{FloatDType: "f64", Dims: dims})
	if err != nil {
		t.Fatalf("compile gptloss: %v", err)
	}
	execLoss, err := CompileStableHLO(client, modLoss.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile gptloss: %v", err)
	}
	defer execLoss.Destroy()

	modGrad, err := stablehlo.Compile(anExp, "gptloss_grad_p", stablehlo.Options{FloatDType: "f64", Dims: dims})
	if err != nil {
		t.Fatalf("compile gptloss_grad_p: %v", err)
	}
	execGrad, err := CompileStableHLO(client, modGrad.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile gptloss_grad_p: %v\n", err)
	}
	defer execGrad.Destroy()

	// 2. Compile full 5-step AdamW gpttrain (f64)!
	modTrain, err := stablehlo.Compile(anExp, "gpttrain", stablehlo.Options{FloatDType: "f64", Dims: dims})
	if err != nil {
		t.Fatalf("compile gpttrain: %v", err)
	}
	execTrain, err := CompileStableHLO(client, modTrain.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile gpttrain: %v", err)
	}
	defer execTrain.Destroy()

	// Deterministic initialization for all gptloss inputs (16 param leaves + tk + y)
	rng := rand.New(rand.NewSource(1234))
	f64Inputs := make([][]float64, len(modLoss.Inputs))
	i64Inputs := make([][]int64, len(modLoss.Inputs))
	intShapes := make([][]int, len(modLoss.Inputs))
	for i, spec := range modLoss.Inputs {
		sh := make([]int, len(spec.Dims))
		total := 1
		for k, d := range spec.Dims {
			sh[k] = int(d)
			total *= int(d)
		}
		intShapes[i] = sh
		if spec.DType == "i64" {
			arr := make([]int64, total)
			for k := range arr {
				arr[k] = int64(rng.Intn(int(dims["vo"])))
			}
			i64Inputs[i] = arr
		} else {
			arr := make([]float64, total)
			for k := range arr {
				arr[k] = rng.NormFloat64() * 0.2
			}
			f64Inputs[i] = arr
		}
	}

	runLoss := func(overrideIdx int, overrideData []float64) float64 {
		bufs := make([]*xla.Buffer, len(modLoss.Inputs))
		for i, spec := range modLoss.Inputs {
			var b *xla.Buffer
			if spec.DType == "i64" {
				b, err = ArrayToBufferI64(client, i64Inputs[i], intShapes[i]...)
			} else {
				data := f64Inputs[i]
				if i == overrideIdx {
					data = overrideData
				}
				b, err = ArrayToBufferF64(client, data, intShapes[i]...)
			}
			if err != nil {
				t.Fatal(err)
			}
			bufs[i] = b
			defer b.Destroy()
		}
		outs, err := execLoss.Execute(bufs...).Done()
		if err != nil {
			t.Fatal(err)
		}
		vals, _, err := BufferToArrayF64(outs[0])
		if err != nil {
			t.Fatal(err)
		}
		return vals[0]
	}

	// Run analytic AD gradient on PJRT
	gradBufs := make([]*xla.Buffer, len(modGrad.Inputs))
	for i, spec := range modGrad.Inputs {
		if spec.DType == "i64" {
			gradBufs[i], err = ArrayToBufferI64(client, i64Inputs[i], intShapes[i]...)
		} else {
			gradBufs[i], err = ArrayToBufferF64(client, f64Inputs[i], intShapes[i]...)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer gradBufs[i].Destroy()
	}
	gradOuts, err := execGrad.Execute(gradBufs...).Done()
	if err != nil {
		t.Fatalf("execute gptloss_grad_p: %v", err)
	}

	// Finite-difference spot-check across EVERY SINGLE ONE of the 16 parameter tensors (including p.we scatter-add & p.bl multi-layer scan!)
	eps := 1e-6
	var maxGradErr float64
	for leaf := 0; leaf < 16; leaf++ {
		analytic, _, err := BufferToArrayF64(gradOuts[leaf])
		if err != nil {
			t.Fatal(err)
		}
		// Spot check up to 3 elements per leaf
		step := len(analytic) / 3
		if step < 1 {
			step = 1
		}
		for idx := 0; idx < len(analytic); idx += step {
			plus := append([]float64(nil), f64Inputs[leaf]...)
			minus := append([]float64(nil), f64Inputs[leaf]...)
			plus[idx] += eps
			minus[idx] -= eps
			fd := (runLoss(leaf, plus) - runLoss(leaf, minus)) / (2 * eps)
			diff := math.Abs(analytic[idx] - fd)
			if diff > maxGradErr {
				maxGradErr = diff
			}
			if diff > 1e-6 {
				t.Fatalf("grad mismatch leaf %d (%s)[%d]: analytic=%.10f fd=%.10f diff=%.3e",
					leaf, modLoss.Inputs[leaf].Path, idx, analytic[idx], fd, diff)
			}
		}
	}
	loss0 := runLoss(-1, nil)
	t.Logf("gptloss_grad_p on OpenXLA PJRT CPU (f64, all 16 param tensors): max |AD - FD| = %.3e", maxGradErr)

	// Run full 5-step AdamW gpttrain on PJRT! (tk and y have leading step axis s=5)
	trainBufs := make([]*xla.Buffer, len(modTrain.Inputs))
	for i, spec := range modTrain.Inputs {
		if spec.DType == "i64" {
			// Tile the batch across s steps so step loss on the same batch decreases cleanly
			S := int(dims["s"])
			base := i64Inputs[i]
			tiled := make([]int64, 0, S*len(base))
			for s := 0; s < S; s++ {
				tiled = append(tiled, base...)
			}
			sh := make([]int, len(spec.Dims))
			for k, d := range spec.Dims {
				sh[k] = int(d)
			}
			trainBufs[i], err = ArrayToBufferI64(client, tiled, sh...)
		} else {
			trainBufs[i], err = ArrayToBufferF64(client, f64Inputs[i], intShapes[i]...)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer trainBufs[i].Destroy()
	}
	trainOuts, err := execTrain.Execute(trainBufs...).Done()
	if err != nil {
		t.Fatalf("execute gpttrain: %v", err)
	}
	if len(trainOuts) != 16 {
		t.Fatalf("expected 16 updated param leaves, got %d", len(trainOuts))
	}
	// Evaluate loss after 5 AdamW steps!
	for i := 0; i < 16; i++ {
		updated, _, err := BufferToArrayF64(trainOuts[i])
		if err != nil {
			t.Fatal(err)
		}
		f64Inputs[i] = updated
	}
	loss5 := runLoss(-1, nil)
	if !(loss5 < loss0) {
		t.Fatalf("5-step AdamW did not decrease loss: loss0=%.6f -> loss5=%.6f", loss0, loss5)
	}
	t.Logf("FULL 5-step AdamW gpttrain (residual-saving) on OpenXLA PJRT CPU: loss %.6f -> %.6f", loss0, loss5)

	// Cross-check --remat mode against residual-saving mode on PJRT (must agree to < 1e-12 f64!)
	expRemat, err := ad.ExpandGradsWithOptions([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(stdBytes)},
		{Path: "gpt2.tensy", Src: string(gptBytes)},
	}, ad.Options{Remat: true})
	if err != nil {
		t.Fatalf("ExpandGradsWithOptions(Remat): %v", err)
	}
	anRemat := check.Analyze(expRemat)
	modGradRemat, err := stablehlo.Compile(anRemat, "gptloss_grad_p", stablehlo.Options{FloatDType: "f64", Dims: dims})
	if err != nil {
		t.Fatalf("compile remat grad: %v", err)
	}
	execGradRemat, err := CompileStableHLO(client, modGradRemat.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile remat grad: %v", err)
	}
	defer execGradRemat.Destroy()
	rematOuts, err := execGradRemat.Execute(gradBufs...).Done()
	if err != nil {
		t.Fatalf("execute remat grad: %v", err)
	}
	var maxModeDiff float64
	for leaf := 0; leaf < 16; leaf++ {
		a, _, _ := BufferToArrayF64(gradOuts[leaf])
		b, _, _ := BufferToArrayF64(rematOuts[leaf])
		for j := range a {
			if d := math.Abs(a[j] - b[j]); d > maxModeDiff {
				maxModeDiff = d
			}
		}
	}
	if maxModeDiff > 1e-12 {
		t.Fatalf("residual-saving vs --remat max diff = %.3e > 1e-12", maxModeDiff)
	}
	t.Logf("residual-saving vs --remat max diff across all 16 param tensors: %.3e", maxModeDiff)
}

func TestNumericBindings(t *testing.T) {
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	an := check.Analyze([]check.SourceFile{{Path: "numeric.tensy", Src: `type Time int
b = 3
t : [b]Time = [1,14,9]
u : [3]&t = [0,2,1]
refs() = u
trim(x : [p]int) → [p']int
    p' = p - 1
    for p'. x[p=p']
widths()
    x = for b. b
    y = trim{b}(x)
    for i to 2 with acc = p'
        z = trim{b → q}(x)
        acc + q
total()
    for b with acc = 0
        acc + u * t
prefix()
    (before, final) = scan b exclusive with acc = 4
        acc + b + 1
    before + final
digits()
    for b in reverse with acc = 0
        10 * acc + u
grid()
    i = 3
    j = 2
    for i j.
        offset = 2 * j
        i^2 - offset + 3
`}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	for _, name := range []string{"refs", "grid", "total", "digits", "prefix", "widths"} {
		mod, err := stablehlo.Compile(an, name, stablehlo.Options{})
		if err != nil {
			t.Fatal(err)
		}
		exec, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatalf("%v\n%s", err, mod.MLIR)
		}
		defer exec.Destroy()
		out, err := exec.Execute().Done()
		if err != nil {
			t.Fatal(err)
		}
		defer out[0].Destroy()
		if name == "widths" {
			got, dims, err := BufferToArrayI64(out[0])
			if err != nil || len(dims) != 0 || !slices.Equal(got, []int64{6}) {
				t.Fatalf("local lengths %v %v %v", dims, got, err)
			}
			continue
		}
		if name == "prefix" {
			got, _, err := BufferToArrayI64(out[0])
			if err != nil || !slices.Equal(got, []int64{14, 15, 17}) {
				t.Fatalf("exclusive scan %v %v", got, err)
			}
			continue
		}
		if name == "digits" {
			got, _, err := BufferToArrayI64(out[0])
			if err != nil || !slices.Equal(got, []int64{120}) {
				t.Fatalf("reverse digits %v %v", got, err)
			}
			continue
		}
		if name == "total" {
			got, dims, err := BufferToArrayI64(out[0])
			if err != nil || len(dims) != 0 || !slices.Equal(got, []int64{37}) {
				t.Fatalf("total %v %v %v", dims, got, err)
			}
		} else if name == "refs" {
			got, _, err := BufferToArrayI64(out[0])
			if err != nil || !slices.Equal(got, []int64{0, 2, 1}) {
				t.Fatalf("refs %v %v", got, err)
			}
		} else {
			got, dims, err := BufferToArrayI64(out[0])
			if err != nil || !slices.Equal(dims, []int{3, 2}) || !slices.Equal(got, []int64{3, 1, 4, 2, 7, 5}) {
				t.Fatalf("grid %v %v %v", dims, got, err)
			}
		}
	}
}
