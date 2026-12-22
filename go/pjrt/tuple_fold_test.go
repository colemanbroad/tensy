package pjrt

import (
	"os"
	"slices"
	"testing"

	"tensy/check"
	"tensy/stablehlo"
)

func TestShapeChangingFold(t *testing.T) {
	std, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	an := check.Analyze([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(std)},
		{Path: "fold.tensy", Src: `pool3(a[b z h w]) = maxpool_nd{(z h w) → (d y x)}(a)
grow(a[i ...]) → [o ...]
    o = 2 * i
    for o. a[i = o // 2]
grow_nd(a[(s) ...])
    for p of s with grid = a
        grow{p → p}(grid)
grow2(a[h w]) → [h w] = grow_nd{(w h)}(a)
`},
	})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatal(err)
	}
	defer client.Destroy()

	for _, tc := range []struct {
		fn      string
		axes    []string
		dims    []int
		outAxes []string
		outDims []int
		want    []float64
	}{
		{"pool3", []string{"b", "z", "h", "w"}, []int{2, 3, 5, 7}, []string{"b", "d", "y", "x"}, []int{2, 1, 2, 3},
			[]float64{43, 45, 47, 57, 59, 61, 148, 150, 152, 162, 164, 166}},
		{"grow2", []string{"h", "w"}, []int{2, 3}, []string{"h", "w"}, []int{4, 6},
			[]float64{0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5}},
	} {
		t.Run(tc.fn, func(t *testing.T) {
			dims := map[string]int64{}
			n := 1
			for i, a := range tc.axes {
				dims[a] = int64(tc.dims[i])
				n *= tc.dims[i]
			}
			mod, err := stablehlo.Compile(an, tc.fn, stablehlo.Options{FloatDType: "f64", Dims: dims})
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(mod.Outputs[0].Axes, tc.outAxes) {
				t.Fatal(mod.Outputs)
			}
			exe, err := CompileStableHLO(client, mod.MLIR)
			if err != nil {
				t.Fatal(err)
			}
			defer exe.Destroy()
			values := make([]float64, n)
			for i := range values {
				values[i] = float64(i)
			}
			input, err := ArrayToBufferF64(client, values, tc.dims...)
			if err != nil {
				t.Fatal(err)
			}
			defer input.Destroy()
			outputs, err := exe.Execute(input).Done()
			if err != nil {
				t.Fatal(err)
			}
			defer outputs[0].Destroy()
			got, shape, err := BufferToArrayF64(outputs[0])
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(shape, tc.outDims) || !slices.Equal(got, tc.want) {
				t.Fatalf("got %v %v, want %v %v", shape, got, tc.outDims, tc.want)
			}
		})
	}
}
