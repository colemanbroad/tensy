package pjrt

import (
	"slices"
	"testing"

	"tensy/check"
	"tensy/stablehlo"
)

// Each expression reads x = [1 2 3 0]. The factor 1.0 gives every result one dtype.
func TestArithmeticMatchesPython(t *testing.T) {
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()
	for expr, want := range map[string][]float64{
		"(x > 0) * (x > 0) + (x > 1) * (x > 1)": {1, 2, 2, 0},
		"-(x > 1)":                              {0, -1, -1, 0},
		"max{i} (x > 1)":                        {1},
		"2 ^ (for i. i)":                        {1, 2, 4, 8},
		"(0 - x) % 2":                           {1, 0, 1, 0},
		"x % (0 - 2)":                           {-1, 0, -1, 0},
		"(for i. i - 2) % (0 - 3)":              {-2, -1, 0, -2},
		"(for i. i - 2) // (0 - 2)":             {1, 0, 0, -1},
		"(0.5 - x) // 1":                        {-1, -2, -3, 0},
		"x // 0.75":                             {1, 2, 4, 0},
	} {
		an := check.Analyze([]check.SourceFile{{Path: "a.tensy", Src: "f(x[i]) = 1.0 * (" + expr + ")\n"}})
		if len(an.Diags) > 0 {
			t.Fatal(expr, an.Diags)
		}
		mod, err := stablehlo.Compile(an, "f", stablehlo.Options{Dims: map[string]int64{"i": 4}, FloatDType: "f64"})
		if err != nil {
			t.Fatal(expr, err)
		}
		exe, err := CompileStableHLO(client, mod.MLIR)
		if err != nil {
			t.Fatalf("%s: %v\n%s", expr, err, mod.MLIR)
		}
		defer exe.Destroy()
		x, err := ArrayToBufferF64(client, []float64{1, 2, 3, 0}, 4)
		if err != nil {
			t.Fatal(err)
		}
		defer x.Destroy()
		out, err := exe.Execute(x).Done()
		if err != nil {
			t.Fatal(expr, err)
		}
		defer out[0].Destroy()
		if got, _, err := BufferToArrayF64(out[0]); err != nil || !slices.Equal(got, want) {
			t.Errorf("%s = %v %v, want %v", expr, got, err, want)
		}
	}
}

func TestDeclaredResultOrder(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "a.tensy", Src: "f(x[i j]) -> [j i](float, float) = x, x * 2\n"}})
	mod, err := stablehlo.Compile(an, "f", stablehlo.Options{Dims: map[string]int64{"i": 2, "j": 3}, FloatDType: "f64"})
	if err != nil {
		t.Fatal(err)
	}
	for _, out := range mod.Outputs {
		if !slices.Equal(out.Axes, []string{"j", "i"}) {
			t.Errorf("%s has axes %v", out.Path, out.Axes)
		}
	}
}
