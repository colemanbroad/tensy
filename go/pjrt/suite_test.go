package pjrt

import (
	"math"
	"math/rand"
	"os"
	"slices"
	"strings"
	"testing"

	xla "github.com/gomlx/go-xla/pjrt"
	"tensy/ad"
	"tensy/check"
	"tensy/stablehlo"
)

func TestPJRTSuiteModelsAndGrads(t *testing.T) {
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()

	stdBytes, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	loadWithStd := func(name string) []check.SourceFile {
		b, err := os.ReadFile("../../examples/" + name)
		if err != nil {
			t.Fatal(err)
		}
		return []check.SourceFile{
			{Path: "stdlib.tensy", Src: string(stdBytes)},
			{Path: name, Src: string(b)},
		}
	}

	rng := rand.New(rand.NewSource(99))
	fillInputs := func(mod *stablehlo.CompiledModule, intMax int) ([]*xla.Buffer, [][]float64, [][]int64, [][]int) {
		bufs := make([]*xla.Buffer, len(mod.Inputs))
		f64s := make([][]float64, len(mod.Inputs))
		i64s := make([][]int64, len(mod.Inputs))
		shapes := make([][]int, len(mod.Inputs))
		for i, spec := range mod.Inputs {
			sh := make([]int, len(spec.Dims))
			total := 1
			for k, d := range spec.Dims {
				sh[k] = int(d)
				total *= int(d)
			}
			shapes[i] = sh
			switch spec.DType {
			case "i64":
				arr := make([]int64, total)
				for k := range arr {
					arr[k] = int64(rng.Intn(intMax))
				}
				i64s[i] = arr
				bufs[i], err = ArrayToBufferI64(client, arr, sh...)
			case "i1":
				arr := make([]bool, total)
				for k := range arr {
					arr[k] = rng.Intn(2) == 1
				}
				bufs[i], err = xla.ArrayToBuffer(client, arr, sh...)
			default:
				arr := make([]float64, total)
				for k := range arr {
					arr[k] = rng.NormFloat64() * 0.25
				}
				f64s[i] = arr
				bufs[i], err = ArrayToBufferF64(client, arr, sh...)
			}
			if err != nil {
				t.Fatalf("input %d (%s): %v", i, spec.Path, err)
			}
		}
		return bufs, f64s, i64s, shapes
	}

	// ---- 1. VAE (`vaeloss` + `vaeloss_grad_w` finite-diff verified on PJRT!) ----
	{
		files := loadWithStd("vae.tensy")
		gradSrc, err := ad.Differentiate(files, "vaeloss", "w", "grad")
		if err != nil {
			t.Fatalf("vae AD: %v", err)
		}
		files[1].Src = files[1].Src + "\n" + gradSrc
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			t.Fatalf("vae_ad check errors: %v", an.Diags)
		}
		dims := map[string]int64{"b": 4, "p": 8, "k": 6, "q": 3}
		modFwd, err := stablehlo.Compile(an, "vaeloss", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("vae fwd compile: %v", err)
		}
		modGrad, err := stablehlo.Compile(an, "vaeloss_grad_w", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("vae grad compile: %v", err)
		}
		execFwd, err := CompileStableHLO(client, modFwd.MLIR)
		if err != nil {
			t.Fatalf("vae fwd PJRT: %v", err)
		}
		defer execFwd.Destroy()
		execGrad, err := CompileStableHLO(client, modGrad.MLIR)
		if err != nil {
			t.Fatalf("vae grad PJRT: %v", err)
		}
		defer execGrad.Destroy()

		bufs, f64s, _, shapes := fillInputs(modFwd, 4)
		for _, b := range bufs {
			defer b.Destroy()
		}
		// Make x in [0, 1] for Bernoulli ELBO
		for k := range f64s[0] {
			f64s[0][k] = 1.0 / (1.0 + math.Exp(-f64s[0][k]))
		}
		bufs[0].Destroy()
		bufs[0], _ = ArrayToBufferF64(client, f64s[0], shapes[0]...)
		gOuts, err := execGrad.Execute(bufs...).Done()
		if err != nil {
			t.Fatalf("vae grad exec: %v", err)
		}
		// Finite-diff check on first 3 weight leaves (indices 2..4 in modFwd.Inputs, 0..2 in gOuts)
		eps := 1e-6
		var maxErr float64
		for li := 0; li < len(gOuts); li++ {
			inIdx := li + 2
			got, _, err := BufferToArrayF64(gOuts[li])
			if err != nil {
				t.Fatal(err)
			}
			for j := 0; j < len(got); j += max(1, len(got)/2) {
				pArr := append([]float64(nil), f64s[inIdx]...)
				mArr := append([]float64(nil), f64s[inIdx]...)
				pArr[j] += eps
				mArr[j] -= eps
				bp, _ := ArrayToBufferF64(client, pArr, shapes[inIdx]...)
				bm, _ := ArrayToBufferF64(client, mArr, shapes[inIdx]...)
				orig := bufs[inIdx]
				bufs[inIdx] = bp
				op, _ := execFwd.Execute(bufs...).Done()
				vp, _, _ := BufferToArrayF64(op[0])
				bufs[inIdx] = bm
				om, _ := execFwd.Execute(bufs...).Done()
				vm, _, _ := BufferToArrayF64(om[0])
				bufs[inIdx] = orig
				bp.Destroy()
				bm.Destroy()
				fd := (vp[0] - vm[0]) / (2 * eps)
				if d := math.Abs(got[j] - fd); d > maxErr {
					maxErr = d
				}
			}
		}
		if maxErr > 1e-6 {
			t.Fatalf("vae grad max |AD - FD| = %g > 1e-6", maxErr)
		}
		t.Logf("vae (`vaeloss` + `vaeloss_grad_w` on PJRT): max |AD - FD| = %.3e", maxErr)
	}

	// ---- 2. Diffusion DDPM (`dloss` + `dloss_grad_w` + `ddpm_sample` on PJRT!) ----
	{
		files := loadWithStd("diffusion.tensy")
		gradSrc, err := ad.Differentiate(files, "dloss", "w", "grad")
		if err != nil {
			t.Fatalf("diffusion AD: %v", err)
		}
		files[1].Src = files[1].Src + "\n" + gradSrc
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			t.Fatalf("diff_ad check errors: %v", an.Diags)
		}
		dims := map[string]int64{"b": 4, "d": 8, "k": 16, "f": 4, "j": 2, "t": 10, "s": 10}
		modFwd, err := stablehlo.Compile(an, "dloss", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("dloss compile: %v", err)
		}
		modGrad, err := stablehlo.Compile(an, "dloss_grad_w", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("dloss_grad_w compile: %v", err)
		}
		modSamp, err := stablehlo.Compile(an, "ddpm_sample", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("ddpm_sample compile: %v", err)
		}
		execFwd, err := CompileStableHLO(client, modFwd.MLIR)
		if err != nil {
			t.Fatalf("dloss PJRT: %v", err)
		}
		defer execFwd.Destroy()
		execGrad, err := CompileStableHLO(client, modGrad.MLIR)
		if err != nil {
			t.Fatalf("dloss_grad_w PJRT: %v", err)
		}
		defer execGrad.Destroy()
		execSamp, err := CompileStableHLO(client, modSamp.MLIR)
		if err != nil {
			t.Fatalf("ddpm_sample PJRT: %v", err)
		}
		defer execSamp.Destroy()

		bufs, f64s, _, shapes := fillInputs(modFwd, 10)
		// ab must be in (0, 1)
		for k := range f64s[3] {
			f64s[3][k] = 0.9 - 0.05*float64(k)
		}
		bufs[3].Destroy()
		bufs[3], _ = ArrayToBufferF64(client, f64s[3], shapes[3]...)
		for _, b := range bufs {
			defer b.Destroy()
		}
		gOuts, err := execGrad.Execute(bufs...).Done()
		if err != nil {
			t.Fatalf("dloss_grad_w exec: %v", err)
		}
		eps := 1e-6
		var maxErr float64
		for li := 0; li < len(gOuts); li++ {
			inIdx := li + 4
			got, _, _ := BufferToArrayF64(gOuts[li])
			for j := 0; j < len(got); j += max(1, len(got)/2) {
				pArr := append([]float64(nil), f64s[inIdx]...)
				mArr := append([]float64(nil), f64s[inIdx]...)
				pArr[j] += eps
				mArr[j] -= eps
				bp, _ := ArrayToBufferF64(client, pArr, shapes[inIdx]...)
				bm, _ := ArrayToBufferF64(client, mArr, shapes[inIdx]...)
				orig := bufs[inIdx]
				bufs[inIdx] = bp
				op, _ := execFwd.Execute(bufs...).Done()
				vp, _, _ := BufferToArrayF64(op[0])
				bufs[inIdx] = bm
				om, _ := execFwd.Execute(bufs...).Done()
				vm, _, _ := BufferToArrayF64(om[0])
				bufs[inIdx] = orig
				bp.Destroy()
				bm.Destroy()
				fd := (vp[0] - vm[0]) / (2 * eps)
				if d := math.Abs(got[j] - fd); d > maxErr {
					maxErr = d
				}
			}
		}
		if maxErr > 1e-6 {
			t.Fatalf("diffusion grad max |AD - FD| = %g > 1e-6", maxErr)
		}
		// Execute ddpm_sample too
		sBufs, sF64s, _, sShapes := fillInputs(modSamp, 10)
		for k := range sF64s[2] {
			sF64s[2][k] = 1e-4 + (0.02-1e-4)*float64(k)/9.0
		}
		sBufs[2].Destroy()
		sBufs[2], _ = ArrayToBufferF64(client, sF64s[2], sShapes[2]...)
		for _, b := range sBufs {
			defer b.Destroy()
		}
		sOuts, err := execSamp.Execute(sBufs...).Done()
		if err != nil {
			t.Fatalf("ddpm_sample exec: %v", err)
		}
		sVals, _, _ := BufferToArrayF64(sOuts[0])
		for _, v := range sVals {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("ddpm_sample produced NaN/Inf")
			}
		}
		t.Logf("diffusion (`dloss_grad_w` + `ddpm_sample` on PJRT): max |AD - FD| = %.3e", maxErr)
	}

	// ---- 3. GMM EM (`em` on PJRT!) ----
	{
		an := check.Analyze(loadWithStd("gmm.tensy"))
		dims := map[string]int64{"n": 32, "k": 3, "d": 4, "i": 10}
		mod, err := stablehlo.Compile(an, "em", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("gmm compile: %v", err)
		}
		exec, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatalf("gmm PJRT: %v", err)
		}
		defer exec.Destroy()
		bufs, f64s, _, shapes := fillInputs(mod, 4)
		// v0 > 0, p0 positive & normalized
		for k := range f64s[2] {
			f64s[2][k] = 1.0
		}
		for k := range f64s[3] {
			f64s[3][k] = 1.0 / 3.0
		}
		bufs[2].Destroy()
		bufs[2], _ = ArrayToBufferF64(client, f64s[2], shapes[2]...)
		bufs[3].Destroy()
		bufs[3], _ = ArrayToBufferF64(client, f64s[3], shapes[3]...)
		for _, b := range bufs {
			defer b.Destroy()
		}
		outs, err := exec.Execute(bufs...).Done()
		if err != nil {
			t.Fatalf("gmm exec: %v", err)
		}
		vals, _, _ := BufferToArrayF64(outs[0])
		for _, v := range vals {
			if math.IsNaN(v) {
				t.Fatalf("gmm produced NaN")
			}
		}
		t.Logf("gmm (`em` 10 iters on PJRT): ok, first centroid = %.4f", vals[0])

		// Full-covariance GMM EM (`em_full` using pure-Tensy cholesky + tril_solve on PJRT!)
		dimsFull := map[string]int64{"n": 32, "k": 3, "d": 4, "d'": 4, "i": 10}
		modFull, err := stablehlo.Compile(an, "em_full", stablehlo.Options{FloatDType: "f64", Dims: dimsFull})
		if err != nil {
			t.Fatalf("gmm em_full compile: %v", err)
		}
		execFull, err := CompileStableHLO(client, modFull.MLIR)
		if err != nil {
			t.Fatalf("gmm em_full PJRT: %v", err)
		}
		defer execFull.Destroy()
		bufsF, f64sF, _, shapesF := fillInputs(modFull, 4)
		// Set cov0 = I_d for each component, weight0 = 1/3
		for idx := range f64sF[2] {
			f64sF[2][idx] = 0.0
		}
		for c := 0; c < 3; c++ {
			for d := 0; d < 4; d++ {
				f64sF[2][c*16+d*4+d] = 1.0
			}
		}
		for idx := range f64sF[3] {
			f64sF[3][idx] = 1.0 / 3.0
		}
		bufsF[2].Destroy()
		bufsF[2], _ = ArrayToBufferF64(client, f64sF[2], shapesF[2]...)
		bufsF[3].Destroy()
		bufsF[3], _ = ArrayToBufferF64(client, f64sF[3], shapesF[3]...)
		for _, b := range bufsF {
			defer b.Destroy()
		}
		outsF, err := execFull.Execute(bufsF...).Done()
		if err != nil {
			t.Fatalf("gmm em_full exec: %v", err)
		}
		valsF, _, _ := BufferToArrayF64(outsF[0])
		for _, v := range valsF {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("gmm em_full produced non-finite value: %v", valsF)
			}
		}
		t.Logf("gmm (`em_full` 10 iters on PJRT): ok, first centroid = %.4f", valsF[0])
	}

	// ---- 4. Graph (`gcn`, `gat`, `egnnp`, `egnnh` on PJRT!) ----
	{
		an := check.Analyze(loadWithStd("graph.tensy"))
		dims := map[string]int64{"v": 16, "e": 48, "m": 8, "m'": 8, "k": 3, "j": 12}
		for _, fn := range []string{"gcn", "gat", "egnnp", "egnnh"} {
			mod, err := stablehlo.Compile(an, fn, stablehlo.Options{FloatDType: "f64", Dims: dims})
			if err != nil {
				t.Fatalf("graph.%s compile: %v", fn, err)
			}
			exec, err := CompileStableHLO(client, mod.MLIR)
			if err != nil {
				t.Fatalf("graph.%s PJRT: %v", fn, err)
			}
			bufs, _, i64sG, shapesG := fillInputs(mod, 16)
			// Ensure every node has >= 1 incoming edge (self-loops) so GAT softmax denom > 0.
			for idx, spec := range mod.Inputs {
				if spec.Path == "ds" {
					for node := 0; node < 16 && node < len(i64sG[idx]); node++ {
						i64sG[idx][node] = int64(node)
					}
					bufs[idx].Destroy()
					bufs[idx], _ = ArrayToBufferI64(client, i64sG[idx], shapesG[idx]...)
				}
			}
			outs, err := exec.Execute(bufs...).Done()
			for _, b := range bufs {
				b.Destroy()
			}
			exec.Destroy()
			if err != nil {
				t.Fatalf("graph.%s exec: %v", fn, err)
			}
			vals, _, _ := BufferToArrayF64(outs[0])
			for _, v := range vals {
				if math.IsNaN(v) {
					t.Fatalf("graph.%s produced NaN", fn)
				}
			}
		}
		t.Logf("graph (`gcn`, `gat`, `egnnp`, `egnnh` with O(|E|) scatter on PJRT): all ok")
	}

	// ---- 5. 3D Connected Components (`components` on PJRT!) ----
	{
		an := check.Analyze(loadWithStd("components.tensy"))
		dims := map[string]int64{"z": 4, "h": 4, "w": 4, "i": 16}
		mod, err := stablehlo.Compile(an, "components", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("components compile: %v", err)
		}
		exec, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatalf("components PJRT: %v", err)
		}
		defer exec.Destroy()
		// Two disjoint 2-voxel components: (0,0,0)-(0,0,1) and (3,3,2)-(3,3,3)
		fg := make([]bool, 64)
		fg[0], fg[1] = true, true
		fg[62], fg[63] = true, true
		bFg, err := xla.ArrayToBuffer(client, fg, 4, 4, 4)
		if err != nil {
			t.Fatal(err)
		}
		defer bFg.Destroy()
		outs, err := exec.Execute(bFg).Done()
		if err != nil {
			t.Fatalf("components exec: %v", err)
		}
		vals, _, _ := BufferToArrayF64(outs[0])
		if vals[0] != 0 || vals[1] != 0 || vals[62] != 62 || vals[63] != 62 || vals[10] != 1e9 {
			t.Fatalf("components unexpected labels: [0]=%g [1]=%g [62]=%g [63]=%g [10]=%g",
				vals[0], vals[1], vals[62], vals[63], vals[10])
		}
		t.Logf("components (3D label propagation on PJRT): exact labels verified!")
	}

	// ---- 6. DQN (`dqn` with `grad{w}(tdloss)` expanded by Go AD on PJRT!) ----
	{
		files := loadWithStd("dqn.tensy")
		exp, err := ad.ExpandGrads(files)
		if err != nil {
			t.Fatalf("dqn ExpandGrads: %v", err)
		}
		an := check.Analyze(exp)
		if len(an.Diags) > 0 {
			t.Fatalf("dqn expanded check errors: %v", an.Diags)
		}
		dims := map[string]int64{"f": 8, "a": 4, "m": 4, "s": 8, "c": 6}
		mod, err := stablehlo.Compile(an, "dqn", stablehlo.Options{FloatDType: "f64", Dims: dims})
		if err != nil {
			t.Fatalf("dqn compile: %v", err)
		}
		exec, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatalf("dqn PJRT: %v", err)
		}
		defer exec.Destroy()
		bufs, _, _, _ := fillInputs(mod, 4)
		for _, b := range bufs {
			defer b.Destroy()
		}
		outs, err := exec.Execute(bufs...).Done()
		if err != nil {
			t.Fatalf("dqn exec: %v", err)
		}
		vals, _, _ := BufferToArrayF64(outs[0])
		for _, v := range vals {
			if math.IsNaN(v) {
				t.Fatalf("dqn produced NaN")
			}
		}
		t.Logf("dqn (ring replay buffer + target net + Go AD `grad{w}(tdloss)` on PJRT): ok, w[0]=%.4f", vals[0])
	}
	t.Run("jem2", func(t *testing.T) {
		files := loadWithStd("vit3d.tensy")
		for _, name := range []string{"jem.tensy", "jem2.tensy"} {
			files = append(files, loadWithStd(name)[1])
		}
		grad, err := ad.Differentiate(files, "jem2", "w", "grad")
		if err != nil {
			t.Fatal(err)
		}
		teacherGrad, err := ad.Differentiate(files, "jem2", "tw", "grad")
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, check.SourceFile{Path: "teacher_grad.tensy", Src: teacherGrad})
		files = append(files, check.SourceFile{Path: "backward.tensy", Src: grad})
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			t.Fatal(an.Diags)
		}
		opts := stablehlo.Options{FloatDType: "f64", Dims: map[string]int64{
			"b": 2, "ch": 1, "vz": 12, "vy": 12, "vx": 16, "pz": 2, "py": 2, "px": 2, "gz": 6, "gy": 6, "gx": 8,
			"dim": 12, "h": 2, "c": 6, "f": 16, "l": 2, "reg": 1, "proto": 8, "tgt": 2, "str": 2, "sdim": 4, "hid": 12, "hid'": 12, "bot": 6,
		}, StaticArgs: map[string]int64{"st": 1000}}
		compile := func(fn string) (*stablehlo.CompiledModule, *xla.LoadedExecutable) {
			t.Helper()
			mod, err := stablehlo.Compile(an, fn, opts)
			if err != nil {
				t.Fatal(fn, err)
			}
			exe, err := CompileStableHLO(client, mod.MLIR)
			if err != nil {
				t.Fatal(fn, err)
			}
			return mod, exe
		}
		mod, fwd := compile("jem2")
		defer fwd.Destroy()
		_, bwd := compile("jem2_grad_w")
		defer bwd.Destroy()
		bufs, values, ints, shapes := fillInputs(mod, 1)
		defer func() {
			for _, b := range bufs {
				b.Destroy()
			}
		}()
		for i, spec := range mod.Inputs {
			switch spec.Path {
			case "d.lt":
				ints[i] = []int64{1, 2}
			case "d.ls":
				ints[i] = []int64{0, 1}
			case "d.so.x":
				// 288 and 252 overlapping tokens exercise both sides of the cap.
				ints[i] = []int64{0, -1}
			default:
				continue
			}
			bufs[i].Destroy()
			bufs[i], err = ArrayToBufferI64(client, ints[i], shapes[i]...)
			if err != nil {
				t.Fatal(err)
			}
		}
		_, frozen := compile("jem2_grad_tw")
		defer frozen.Destroy()
		zeros, err := frozen.Execute(bufs...).Done()
		if err != nil {
			t.Fatal(err)
		}
		for _, leaf := range zeros {
			defer leaf.Destroy()
			data, _, err := BufferToArrayF64(leaf)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range data {
				if v != 0 {
					t.Fatalf("teacher gradient = %g, want zero", v)
				}
			}
		}
		outputs, err := bwd.Execute(bufs...).Done()
		if err != nil {
			t.Fatal(err)
		}
		// A directional derivative exercises every student weight, including
		// both encoder layers, the mask token and the two projection heads.
		direction := make([][]float64, len(outputs))
		var predicted float64
		for i, buf := range outputs {
			g, _, err := BufferToArrayF64(buf)
			buf.Destroy()
			if err != nil {
				t.Fatal(err)
			}
			if len(g) != len(values[i]) {
				t.Fatal(mod.Inputs[i].Path, len(g), len(values[i]))
			}
			direction[i] = make([]float64, len(g))
			for j, v := range g {
				delta := rng.NormFloat64() * .01
				direction[i][j] = delta
				predicted += delta * v
			}
		}
		loss := func(step float64) float64 {
			inputs := append([]*xla.Buffer{}, bufs...)
			for i, dir := range direction {
				data := append([]float64{}, values[i]...)
				for j, d := range dir {
					data[j] += step * d
				}
				b, err := ArrayToBufferF64(client, data, shapes[i]...)
				if err != nil {
					t.Fatal(err)
				}
				defer b.Destroy()
				inputs[i] = b
			}
			out, err := fwd.Execute(inputs...).Done()
			if err != nil {
				t.Fatal(err)
			}
			defer out[0].Destroy()
			v, _, err := BufferToArrayF64(out[0])
			if err != nil {
				t.Fatal(err)
			}
			return v[0]
		}
		const eps = 1e-5
		fd := (loss(eps) - loss(-eps)) / (2 * eps)
		if !(math.Abs(fd-predicted) < 1e-7) {
			t.Fatalf("jem2 AD %.12g, finite difference %.12g", predicted, fd)
		}
		t.Logf("jem2 AD %.12g, finite difference %.12g", predicted, fd)
	})
}

func TestBatchedTupleGatherRepeatedCoordinates(t *testing.T) {
	files := []check.SourceFile{{Path: "coords.tensy", Src: `take(x[b h w], pick : [b s](&h, &w)) = x[(h w)=pick]
cost(x[b h w], pick : [b s](&h, &w)) = sum{(b s)} take(x, pick)
`}}
	grad, err := ad.Differentiate(files, "cost", "x", "grad")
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
	x, err := ArrayToBufferF64(client, []float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 2, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Destroy()
	row, err := ArrayToBufferI64(client, []int64{0, 1, 0, 1, 1, 1}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer row.Destroy()
	col, err := ArrayToBufferI64(client, []int64{2, 0, 2, 1, 1, 2}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer col.Destroy()
	opts := stablehlo.Options{FloatDType: "f64", Dims: map[string]int64{"b": 2, "h": 2, "w": 3, "s": 3}}
	for fn, want := range map[string][]float64{"cost": {38}, "cost_grad_x": {0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 2, 1}} {
		mod, err := stablehlo.Compile(an, fn, opts)
		if err != nil {
			t.Fatal(err)
		}
		if fn == "cost_grad_x" && !strings.Contains(mod.MLIR, "stablehlo.scatter") {
			t.Fatal("expected scatter for batched tuple gather gradient")
		}
		exe, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatal(err)
		}
		defer exe.Destroy()
		out, err := exe.Execute(x, row, col).Done()
		if err != nil {
			t.Fatal(err)
		}
		defer out[0].Destroy()
		got, _, err := BufferToArrayF64(out[0])
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("%s: got %v, want %v, err %v", fn, got, want, err)
		}
	}
}

func TestScatterInterleavedBatches(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "bins.tensy", Src: `v = 3
bins(val[c s], idx : [b s t]int) -> [b t v c]
    sum{s} val * (idx == (for v. v))
`}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	mod, err := stablehlo.Compile(an, "bins", stablehlo.Options{FloatDType: "f64", Dims: map[string]int64{"b": 2, "t": 2, "s": 3, "c": 2}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(mod.MLIR, "stablehlo.scatter") {
		t.Fatal("expected batched scatter")
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	exe, err := CompileStableHLO(client, mod.MLIR)
	if err != nil {
		t.Fatal(err)
	}
	defer exe.Destroy()
	val, err := ArrayToBufferF64(client, []float64{1, 2, 4, 10, 20, 40}, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer val.Destroy()
	idx, err := ArrayToBufferI64(client, []int64{0, -1, 0, 2, 1, 2, 3, 1, 1, 0, 2, 0}, 2, 3, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer idx.Destroy()
	out, err := exe.Execute(val, idx).Done()
	if err != nil {
		t.Fatal(err)
	}
	defer out[0].Destroy()
	got, dims, err := BufferToArrayF64(out[0])
	want := []float64{
		3, 30, 4, 40, 0, 0,
		0, 0, 0, 0, 6, 60,
		0, 0, 2, 20, 4, 40,
		6, 60, 1, 10, 0, 0,
	}
	if err != nil || !slices.Equal(dims, []int{2, 2, 3, 2}) || !slices.Equal(got, want) {
		t.Fatalf("got %v %v, want %v, err %v", dims, got, want, err)
	}
}

func TestSmallest(t *testing.T) {
	an := loadExamples(t, "stdlib.tensy")
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	x, err := ArrayToBufferF64(client, []float64{.8, .3, .3, .1}, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Destroy()
	for k, want := range map[int64][]int64{2: {3, 1}, 256: {3, 1, 2, 0}} {
		mod, err := stablehlo.Compile(an, "smallest", stablehlo.Options{FloatDType: "f64", Dims: map[string]int64{"i": 4}, StaticArgs: map[string]int64{"k": k}})
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(mod.MLIR, "stablehlo.sort") {
			t.Fatal("expected native sort instead of pairwise ranks")
		}
		exe, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatal(err)
		}
		defer exe.Destroy()
		out, err := exe.Execute(x).Done()
		if err != nil {
			t.Fatal(err)
		}
		defer out[0].Destroy()
		got, _, err := BufferToArrayI64(out[0])
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("k=%d: got %v, want %v, err %v", k, got, want, err)
		}
	}
}
