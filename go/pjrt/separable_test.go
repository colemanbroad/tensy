package pjrt

import (
	"math"
	"strings"
	"testing"

	"tensy/check"
	"tensy/schedule"
	"tensy/stablehlo"
)

func TestPJRTSeparableFilterAutoSplit(t *testing.T) {
	src := `z : int
y : int
x : int
kz : int
ky : int
kx : int

blur2d_decl(a[y x], gy[ky], gx[kx]) -> [y x]float
    ry = (ky - 1) // 2
    rx = (kx - 1) // 2
    for y x. sum{(ky kx)} (a[y = y + ky - ry, x = x + kx - rx] if (0 <= y + ky - ry < |y|) and (0 <= x + kx - rx < |x|) else 0) * gy * gx

blur3d_decl(a[z y x], gz[kz], gy[ky], gx[kx]) -> [z y x]float
    rz = (kz - 1) // 2
    ry = (ky - 1) // 2
    rx = (kx - 1) // 2
    for z y x. sum{(kz ky kx)} (0 <= z + kz - rz < |z|) * (0 <= y + ky - ry < |y|) * (0 <= x + kx - rx < |x|) * a[z = z + kz - rz, y = y + ky - ry, x = x + kx - rx] * gz * gy * gx
`
	an := check.Analyze([]check.SourceFile{{Path: "sep.tensy", Src: src}})
	if len(an.Diags) > 0 {
		t.Fatalf("check errors: %v", an.Diags)
	}

	schedAuto2, _ := schedule.Parse("out: layout y x\n")
	schedOff2, _ := schedule.Parse("*: separable off\nout: layout y x\n")
	dims2 := map[string]int64{"y": 8, "x": 10, "ky": 5, "kx": 3}

	modAuto, err := stablehlo.Compile(an, "blur2d_decl", stablehlo.Options{FloatDType: "f64", Dims: dims2, Schedule: schedAuto2})
	if err != nil {
		t.Fatalf("compile 2d auto: %v", err)
	}
	if n := strings.Count(modAuto.MLIR, "stablehlo.convolution"); n != 2 {
		t.Fatalf("expected 2 native 1D convolutions for separable auto, got %d:\n%s", n, modAuto.MLIR)
	}
	if len(modAuto.Notes) == 0 || !strings.Contains(modAuto.Notes[0], "separable-split") {
		t.Fatalf("expected separable-split compiler note, got %v", modAuto.Notes)
	}

	modDense, err := stablehlo.Compile(an, "blur2d_decl", stablehlo.Options{FloatDType: "f64", Dims: dims2, Schedule: schedOff2})
	if err != nil {
		t.Fatalf("compile 2d dense: %v", err)
	}
	if n := strings.Count(modDense.MLIR, "stablehlo.convolution"); n != 0 {
		t.Fatalf("expected 0 convolutions with separable off, got %d", n)
	}

	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("pjrt client: %v", err)
	}
	defer client.Destroy()

	// Run both on real PJRT CPU and verify exact numerical match!
	exAuto, err := CompileStableHLO(client, modAuto.MLIR)
	if err != nil {
		t.Fatalf("pjrt auto: %v", err)
	}
	defer exAuto.Destroy()
	exDense, err := CompileStableHLO(client, modDense.MLIR)
	if err != nil {
		t.Fatalf("pjrt dense: %v", err)
	}
	defer exDense.Destroy()

	a := make([]float64, 80)
	for i := range a {
		a[i] = math.Sin(float64(i)*0.37) + 0.2*float64(i%7)
	}
	gy := []float64{0.1, 0.2, 0.4, 0.2, 0.1}
	gx := []float64{0.25, 0.5, 0.25}
	ba, _ := ArrayToBufferF64(client, a, 8, 10)
	bgy, _ := ArrayToBufferF64(client, gy, 5)
	bgx, _ := ArrayToBufferF64(client, gx, 3)
	defer ba.Destroy()
	defer bgy.Destroy()
	defer bgx.Destroy()

	oAuto, err := exAuto.Execute(ba, bgy, bgx).Done()
	if err != nil {
		t.Fatalf("exec auto: %v", err)
	}
	oDense, err := exDense.Execute(ba, bgy, bgx).Done()
	if err != nil {
		t.Fatalf("exec dense: %v", err)
	}
	vAuto, _, _ := BufferToArrayF64(oAuto[0])
	vDense, _, _ := BufferToArrayF64(oDense[0])
	_ = oAuto[0].Destroy()
	_ = oDense[0].Destroy()

	maxDiff := 0.0
	for i := range vAuto {
		if d := math.Abs(vAuto[i] - vDense[i]); d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 1e-13 {
		t.Fatalf("2D separable auto (%v) vs dense (%v) mismatch: maxDiff = %.3e (auto[0..3]=%v dense[0..3]=%v)",
			modAuto.Outputs[0].Axes, modDense.Outputs[0].Axes, maxDiff, vAuto[:4], vDense[:4])
	}
	t.Logf("2D separable auto-split (2x 1D conv) vs dense: max diff = %.3e | note: %s", maxDiff, modAuto.Notes[0])

	// Also verify 3D separable split emits 3 native 1D convolutions and matches dense!
	schedAuto3, _ := schedule.Parse("out: layout z y x\n")
	schedOff3, _ := schedule.Parse("*: separable off\nout: layout z y x\n")
	dims3 := map[string]int64{"z": 4, "y": 5, "x": 6, "kz": 3, "ky": 3, "kx": 3}
	mod3Auto, err := stablehlo.Compile(an, "blur3d_decl", stablehlo.Options{FloatDType: "f64", Dims: dims3, Schedule: schedAuto3})
	if err != nil {
		t.Fatalf("compile 3d auto: %v", err)
	}
	if n := strings.Count(mod3Auto.MLIR, "stablehlo.convolution"); n != 3 {
		t.Fatalf("expected 3 native 1D convolutions for 3D separable auto, got %d", n)
	}
	mod3Dense, err := stablehlo.Compile(an, "blur3d_decl", stablehlo.Options{FloatDType: "f64", Dims: dims3, Schedule: schedOff3})
	if err != nil {
		t.Fatalf("compile 3d dense: %v", err)
	}
	ex3A, err := CompileStableHLO(client, mod3Auto.MLIR)
	if err != nil {
		t.Fatal(err)
	}
	defer ex3A.Destroy()
	ex3D, err := CompileStableHLO(client, mod3Dense.MLIR)
	if err != nil {
		t.Fatal(err)
	}
	defer ex3D.Destroy()

	v3 := make([]float64, 120)
	for i := range v3 {
		v3[i] = math.Cos(float64(i) * 0.29)
	}
	k3 := []float64{0.2, 0.6, 0.2}
	bv3, _ := ArrayToBufferF64(client, v3, 4, 5, 6)
	bkz, _ := ArrayToBufferF64(client, k3, 3)
	bky, _ := ArrayToBufferF64(client, k3, 3)
	bkx, _ := ArrayToBufferF64(client, k3, 3)
	defer bv3.Destroy()
	defer bkz.Destroy()
	defer bky.Destroy()
	defer bkx.Destroy()

	o3A, _ := ex3A.Execute(bv3, bkz, bky, bkx).Done()
	o3D, _ := ex3D.Execute(bv3, bkz, bky, bkx).Done()
	r3A, _, _ := BufferToArrayF64(o3A[0])
	r3D, _, _ := BufferToArrayF64(o3D[0])
	_ = o3A[0].Destroy()
	_ = o3D[0].Destroy()

	maxDiff3 := 0.0
	for i := range r3A {
		if d := math.Abs(r3A[i] - r3D[i]); d > maxDiff3 {
			maxDiff3 = d
		}
	}
	if maxDiff3 > 1e-13 {
		t.Fatalf("3D separable auto vs dense mismatch: maxDiff = %.3e", maxDiff3)
	}
	t.Logf("3D separable auto-split (3x 1D conv) vs dense: max diff = %.3e | note: %s", maxDiff3, mod3Auto.Notes[0])
}
