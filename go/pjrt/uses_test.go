package pjrt

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/syntax"
)

// If no operation uses an index, changing the inputs at one position changes the results only there,
// and reversing the inputs along the index reverses the results.
func TestPassedAlong(t *testing.T) {
	paths, _ := filepath.Glob("../../examples/*.tensy")
	var files []*syntax.File
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, syntax.Parse(p, string(src)))
	}
	report := compile.Check(files)
	// first says whether entry i of an array is at the first position of an axis.
	first := func(l compile.Leaf, axis, i int) bool {
		for _, d := range l.Dims[axis+1:] {
			i /= int(d)
		}
		return axis >= 0 && i%int(l.Dims[axis]) == 0
	}
	reverse := func(l compile.Leaf, axis int, xs []float64) []float64 {
		out := slices.Clone(xs)
		if axis < 0 {
			return out
		}
		after := 1
		for _, d := range l.Dims[axis+1:] {
			after *= int(d)
		}
		n := int(l.Dims[axis])
		for i := range xs {
			at := i / after % n
			out[i+(n-1-2*at)*after] = xs[i]
		}
		return out
	}
	checked := 0
	for _, f := range files {
		for _, fn := range f.Funcs {
			uses := report.Uses[report.Homes.Key(fn.Name)]
			own := map[string]int{} // how many indices each parameter has besides those of its fields
			o := compile.Options{Float: "f64", Dims: map[string]int64{}, Static: map[string]int64{}}
			for _, tok := range f.Tokens {
				o.Dims[tok.Text] = 4
			}
			for _, p := range fn.Params {
				if p.Type != nil {
					own[p.ID] = len(p.Type.Slots)
					if p.Type.Elem == "int" && !p.Type.Shaped {
						o.Static[p.ID] = 2
					}
				}
			}
			free := slices.DeleteFunc(fn.Slots(), func(s syntax.Slot) bool { return s.Many || len(uses[s.Name]) > 0 })
			if _, err := compile.Compile(files, fn.ID, o); err != nil || len(free) == 0 || uses == nil {
				continue // Some functions need lengths that differ.
			}
			p := compiled(t, files, fn.ID, o)
			in := random(p, o.Dims, nil)
			for _, l := range p.Inputs {
				for i := range in[l.Path] {
					in[l.Path][i] = math.Abs(in[l.Path][i])
				}
			}
			before := run(t, p, in)
			for _, s := range free {
				other, back := map[string][]float64{}, map[string][]float64{}
				for _, l := range p.Inputs {
					param, _, _ := strings.Cut(l.Path, ".")
					axis := slices.Index(l.Axes[:min(own[param], len(l.Axes))], s.Name)
					other[l.Path], back[l.Path] = slices.Clone(in[l.Path]), reverse(l, axis, in[l.Path])
					for i := range other[l.Path] {
						if axis >= 0 && first(l, axis, i) && l.DType == "f64" {
							other[l.Path][i] = 0.5*other[l.Path][i] + 0.1
						}
					}
				}
				reacts := false
				for k, xs := range run(t, p, other) {
					l := p.Outputs[k]
					axis := slices.Index(l.Axes, s.Name)
					for i, x := range xs {
						if same := x == before[k][i]; axis >= 0 && first(l, axis, i) {
							reacts = reacts || !same && !math.IsNaN(x)
						} else if !same && !(math.IsNaN(x) && math.IsNaN(before[k][i])) {
							t.Fatalf("%s: one position of '%s' changes another, although nothing seems to use it", fn.ID, s.Name)
						}
					}
				}
				for k, xs := range run(t, p, back) {
					l := p.Outputs[k]
					for i, want := range reverse(l, slices.Index(l.Axes, s.Name), before[k]) {
						if math.Abs(xs[i]-want) > 1e-9*math.Max(1, math.Abs(want)) {
							t.Fatalf("%s: the positions of '%s' are not treated alike, although nothing seems to use it", fn.ID, s.Name)
						}
					}
				}
				if reacts {
					checked++
				} else {
					t.Logf("%s: nothing reacts to '%s'", fn.ID, s.Name)
				}
			}
		}
	}
	if checked < 30 {
		t.Errorf("checked only %d indices", checked)
	}
	t.Logf("checked %d indices", checked)
}
