package data

import (
	"path/filepath"
	"reflect"
	"testing"
)

// Arrays survive a trip through a file.
func TestFiles(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a.npz")
	names := []string{"w.k", "n", "on", "x"}
	in := []Array{{[]int64{2, 3}, []float64{1, 2, 3, 4, 5, 0.1}, "f64"}, {nil, []float64{-7}, "i64"}, {[]int64{3}, []float64{0, 1, 1}, "i1"}, {[]int64{1, 2}, []float64{0.5, 2}, "f32"}}
	if err := Write(path, names, in); err != nil {
		t.Fatal(err)
	}
	out, err := Read(path)
	if err != nil {
		t.Fatal(err)
	}
	for i, name := range names {
		if got := out[name]; !reflect.DeepEqual(got.Dims, in[i].Dims) || !reflect.DeepEqual(got.Data, in[i].Data) {
			t.Errorf("%s was %v and is %v", name, in[i], got)
		}
	}
}
