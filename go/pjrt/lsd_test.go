package pjrt

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"tensy/stablehlo"
)

func TestPJRTLSD3D(t *testing.T) {
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()

	an := loadExamples(t, "stdlib.tensy", "lsd.tensy")

	// 1. Self-contained 3D synthetic volume test (always runs in `go test ./pjrt`)
	Z, Y, X := 12, 20, 20
	kz, ky, kx, LB := 11, 17, 17, 16
	seg := make([]int64, Z*Y*X)
	fillBox := func(z0, z1, y0, y1, x0, x1 int, id int64) {
		for z := z0; z < z1; z++ {
			for y := y0; y < y1; y++ {
				for x := x0; x < x1; x++ {
					seg[(z*Y+y)*X+x] = id
				}
			}
		}
	}
	fillBox(1, 6, 2, 10, 3, 12, 1)
	fillBox(4, 11, 8, 18, 9, 17, 2)
	fillBox(2, 9, 12, 19, 1, 7, 3)
	fillBox(7, 11, 1, 6, 13, 19, 4)

	lbs := make([]int64, LB)
	lbs[0], lbs[1], lbs[2], lbs[3], lbs[4] = 0, 1, 2, 3, 4
	for i := 5; i < LB; i++ {
		lbs[i] = -1
	}
	sv := []float64{1.5, 2.5, 2.5}
	vs := []float64{40.0, 8.0, 8.0}

	mod, err := stablehlo.Compile(an, "lsd3d", stablehlo.Options{
		FloatDType: "f64",
		Dims: map[string]int64{
			"z": int64(Z), "y": int64(Y), "x": int64(X), "d": 3, "d'": 3,
			"kz": int64(kz), "ky": int64(ky), "kx": int64(kx), "lb": int64(LB),
		},
	})
	if err != nil {
		t.Fatalf("compile lsd3d: %v", err)
	}
	exec, err := CompileStableHLO(client, mod.MLIR)
	if err != nil {
		t.Fatalf("PJRT compile lsd3d: %v", err)
	}
	defer exec.Destroy()

	bSeg, err := ArrayToBufferI64(client, seg, Z, Y, X)
	if err != nil {
		t.Fatal(err)
	}
	defer bSeg.Destroy()
	bLbs, err := ArrayToBufferI64(client, lbs, LB)
	if err != nil {
		t.Fatal(err)
	}
	defer bLbs.Destroy()
	bSv, err := ArrayToBufferF64(client, sv, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer bSv.Destroy()
	bVs, err := ArrayToBufferF64(client, vs, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer bVs.Destroy()

	outs, err := exec.Execute(bSeg, bLbs, bSv, bVs).Done()
	if err != nil {
		t.Fatalf("execute lsd3d: %v", err)
	}
	if len(outs) != 6 {
		t.Fatalf("expected 6 Descriptor struct leaves, got %d", len(outs))
	}

	// Reassemble the 10 channels in (ch, z, y, x) order:
	// off [z y x d] (3), va [z y x d] (3), zy, zx, yx, cnt [z y x] (4)
	nVox := Z * Y * X
	got10 := make([]float64, 10*nVox)
	// off (leaf 0)
	offArr, offDims, err := BufferToArrayF64(outs[0])
	if err != nil {
		t.Fatal(err)
	}
	vaArr, vaDims, err := BufferToArrayF64(outs[1])
	if err != nil {
		t.Fatal(err)
	}
	zyArr, _, err := BufferToArrayF64(outs[2])
	if err != nil {
		t.Fatal(err)
	}
	zxArr, _, err := BufferToArrayF64(outs[3])
	if err != nil {
		t.Fatal(err)
	}
	yxArr, _, err := BufferToArrayF64(outs[4])
	if err != nil {
		t.Fatal(err)
	}
	cntArr, _, err := BufferToArrayF64(outs[5])
	if err != nil {
		t.Fatal(err)
	}

	// Copy off and va respecting their exact emitted axis order (mod.Outputs[0].Axes, mod.Outputs[1].Axes)
	unpackAxis3 := func(dstOffset int, arr []float64, axes []string, dims []int) {
		posD, posZ, posY, posX := -1, -1, -1, -1
		for i, a := range axes {
			switch a {
			case "d":
				posD = i
			case "z":
				posZ = i
			case "y":
				posY = i
			case "x":
				posX = i
			}
		}
		strides := make([]int, 4)
		strides[3] = 1
		for i := 2; i >= 0; i-- {
			strides[i] = strides[i+1] * dims[i+1]
		}
		for d := 0; d < 3; d++ {
			for z := 0; z < Z; z++ {
				for y := 0; y < Y; y++ {
					for x := 0; x < X; x++ {
						idx := d*strides[posD] + z*strides[posZ] + y*strides[posY] + x*strides[posX]
						got10[((dstOffset+d)*Z+z)*Y*X+y*X+x] = arr[idx]
					}
				}
			}
		}
	}
	unpackScalar := func(ch int, arr []float64, axes []string) {
		posZ, posY, posX := -1, -1, -1
		dims := make([]int, 3)
		for i, a := range axes {
			switch a {
			case "z":
				posZ, dims[i] = i, Z
			case "y":
				posY, dims[i] = i, Y
			case "x":
				posX, dims[i] = i, X
			}
		}
		strides := []int{dims[1] * dims[2], dims[2], 1}
		for z := 0; z < Z; z++ {
			for y := 0; y < Y; y++ {
				for x := 0; x < X; x++ {
					idx := z*strides[posZ] + y*strides[posY] + x*strides[posX]
					got10[(ch*Z+z)*Y*X+y*X+x] = arr[idx]
				}
			}
		}
	}

	unpackAxis3(0, offArr, mod.Outputs[0].Axes, offDims)
	unpackAxis3(3, vaArr, mod.Outputs[1].Axes, vaDims)
	unpackScalar(6, zyArr, mod.Outputs[2].Axes)
	unpackScalar(7, zxArr, mod.Outputs[3].Axes)
	unpackScalar(8, yxArr, mod.Outputs[4].Axes)
	unpackScalar(9, cntArr, mod.Outputs[5].Axes)

	// Sanity checks: all values in [0, 1], background voxels == 0
	for c := 0; c < 10; c++ {
		for i := 0; i < nVox; i++ {
			v := got10[c*nVox+i]
			if math.IsNaN(v) || v < -1e-12 || v > 1.0+1e-12 {
				t.Fatalf("ch %d voxel %d out of [0,1]: %g", c, i, v)
			}
			if seg[i] == 0 && v != 0 {
				t.Fatalf("background voxel %d ch %d = %g, want 0", i, c, v)
			}
		}
	}

	// Optionally compare against a local JAX compute_LSD reference.
	if path := os.Getenv("TENSY_LSD_GOLDEN"); path != "" {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var golden struct {
			Out64 []float64 `json:"out64"`
		}
		if err := json.Unmarshal(raw, &golden); err != nil {
			t.Fatal(err)
		}
		chNames := []string{"off_z", "off_y", "off_x", "var_zz", "var_yy", "var_xx", "corr_zy", "corr_zx", "corr_yx", "count"}
		var maxAll float64
		for c := 0; c < 10; c++ {
			var maxCh float64
			for i := 0; i < nVox; i++ {
				d := math.Abs(got10[c*nVox+i] - golden.Out64[c*nVox+i])
				if d > maxCh {
					maxCh = d
				}
			}
			if maxCh > maxAll {
				maxAll = maxCh
			}
			if maxCh > 1e-12 {
				t.Fatalf("LSD channel %d (%s) max diff vs JAX compute_LSD = %.3e > 1e-12", c, chNames[c], maxCh)
			}
		}
		t.Logf("lsd3d on OpenXLA PJRT CPU vs JAX compute_LSD (all 10 channels, 48,000 values, f64): max diff = %.3e", maxAll)
	}
}

func TestBenchGoPJRTLSD(t *testing.T) {
	if os.Getenv("TENSY_BENCH_LSD") == "" {
		t.Skip("set TENSY_BENCH_LSD=1 to benchmark LSD on PJRT")
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()
	an := loadExamples(t, "stdlib.tensy", "lsd.tensy")

	type cfg struct {
		label            string
		Z, Y, X          int
		sv               [3]float32
		maxLabels, nReal int
		repeats          int
	}
	cfgs := []cfg{
		{"32x64x64  (5 objs, max=16)", 32, 64, 64, [3]float32{2.0, 4.0, 4.0}, 16, 5, 15},
		{"32x64x64  (5 objs, max=64)", 32, 64, 64, [3]float32{2.0, 4.0, 4.0}, 64, 5, 15},
		{"64x64x64  (8 objs, max=32)", 64, 64, 64, [3]float32{2.0, 4.0, 4.0}, 32, 8, 10},
	}

	fmt.Println("\nLSD 3D: Go -> StableHLO (native blur1 + stablehlo.if) -> OpenXLA PJRT CPU (f32)")
	fmt.Println("----------------------------------------------------------------------------------------")
	fmt.Printf("%-28s | %8s | %8s | %13s %-13s\n", "Config", "Go HLO", "XLA ms", "f32 med±IQR", "[p10,p90]")
	fmt.Println("----------------------------------------------------------------------------------------")
	for _, c := range cfgs {
		kz := 2*int(3.0*float64(c.sv[0])+0.5) + 1
		ky := 2*int(3.0*float64(c.sv[1])+0.5) + 1
		kx := 2*int(3.0*float64(c.sv[2])+0.5) + 1
		t0 := time.Now()
		mod, err := stablehlo.Compile(an, "lsd3d", stablehlo.Options{
			FloatDType: "f32",
			Dims: map[string]int64{
				"z": int64(c.Z), "y": int64(c.Y), "x": int64(c.X), "d": 3, "d'": 3,
				"kz": int64(kz), "ky": int64(ky), "kx": int64(kx), "lb": int64(c.maxLabels),
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		goMs := float64(time.Since(t0).Nanoseconds()) / 1e6
		tc := time.Now()
		exec, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatal(err)
		}
		xlaMs := float64(time.Since(tc).Nanoseconds()) / 1e6

		seg := make([]int64, c.Z*c.Y*c.X)
		for i := range seg {
			seg[i] = int64((i / 997) % (c.nReal + 1))
		}
		lbs := make([]int64, c.maxLabels)
		for i := 0; i <= c.nReal && i < c.maxLabels; i++ {
			lbs[i] = int64(i)
		}
		for i := c.nReal + 1; i < c.maxLabels; i++ {
			lbs[i] = -1
		}
		bSeg, _ := ArrayToBufferI64(client, seg, c.Z, c.Y, c.X)
		bLbs, _ := ArrayToBufferI64(client, lbs, c.maxLabels)
		bSv, _ := ArrayToBufferF32(client, c.sv[:], 3)
		bVs, _ := ArrayToBufferF32(client, []float32{40.0, 8.0, 8.0}, 3)

		runOnce := func() {
			outs, err := exec.Execute(bSeg, bLbs, bSv, bVs).Done()
			if err != nil {
				t.Fatal(err)
			}
			for _, o := range outs {
				_ = o.Destroy()
			}
		}
		for i := 0; i < 3; i++ {
			runOnce()
		}
		durs := make([]time.Duration, c.repeats)
		for i := 0; i < c.repeats; i++ {
			ts := time.Now()
			runOnce()
			durs[i] = time.Since(ts)
		}
		st := summarizeDurs(durs)
		fmt.Printf("%-28s | %6.2fms | %6.1fms | %13s %-13s\n", c.label, goMs, xlaMs, st.fmtMedIQR(), st.fmtP10P90())
		bSeg.Destroy()
		bLbs.Destroy()
		bSv.Destroy()
		bVs.Destroy()
		exec.Destroy()
	}
	fmt.Println("----------------------------------------------------------------------------------------")
}
