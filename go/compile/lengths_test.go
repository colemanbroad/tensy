package compile

import (
	"strings"
	"testing"

	"tensy/syntax"
)

// with checks a function f and compiles it with some lengths. It gives the first error.
func with(text string, dims map[string]int64) string {
	files := []*syntax.File{syntax.Parse("a", text+"\n")}
	if errs := Check(files).Errors; len(errs) > 0 {
		return errs[0].Msg
	}
	if _, err := Compile(files, "f", Options{Float: "f32", Dims: dims}); err != nil {
		return err.(*syntax.Error).Msg
	}
	return ""
}

// Reading a length does not read the array along the loops around it.
func TestLengthsInLoops(t *testing.T) {
	rec := "type W\n    k : [p q]float\n    j : [q]float\n"
	for _, c := range []struct {
		text string
		dims map[string]int64
	}{
		{"f(x[p q], y[p]) = for p: x.q + y", map[string]int64{"x.p": 3, "q": 2, "y.p": 9}},
		{"f(x[p q], y[p]) = for p < y.p: x.q + y", map[string]int64{"x.p": 3, "q": 2, "y.p": 9}},
		{"f(x[p q], y[p]) = for p: x.p + y", map[string]int64{"x.p": 3, "q": 2, "y.p": 9}},
		{rec + "f(w : W, y[p]) = for p: w.k.q + y", map[string]int64{"w.k.p": 3, "q": 2, "y.p": 9}},
		{rec + "f(w : [l]W, y[l]) = for l: w.j.q + w.k.p + y", map[string]int64{"w.l": 3, "p": 4, "q": 2, "y.l": 9}},
		{"type V\n    k : [l q]float\nf(w : [l]V, y[l]) = for l: w.k.q + y", map[string]int64{"w.l": 3, "w.k.l": 3, "q": 2, "y.l": 3}},
	} {
		if got := with(c.text, c.dims); got != "" {
			t.Errorf("%s\n  gives %s", c.text, got)
		}
	}
	// Reading an entry still needs lengths that agree.
	if got := with("f(x[p q], y[p]) = for p: x + y", map[string]int64{"x.p": 3, "q": 2, "y.p": 9}); !strings.Contains(got, "'p'") {
		t.Errorf("gives %q", got)
	}
}

// A length in a type is the only one that an input can have there.
func TestLengthsOfTypes(t *testing.T) {
	const text = "type W\n    k : [p j<2]float\nf(x[p j<3], y[j], w : W) = (sum{p j} x) + (sum{j} y) + sum{p j} w.k"
	for _, c := range []struct {
		dims map[string]int64
		want string
	}{
		{map[string]int64{"p": 4, "y.j": 5}, ""},
		{map[string]int64{"p": 4, "x.j": 3, "y.j": 5, "w.k.j": 2}, ""},
		{map[string]int64{"p": 4, "x.j": 5, "y.j": 5}, "index 'j' of x has length 5, but its type says 3"},
		{map[string]int64{"p": 4, "j": 5}, "index 'j' of x has length 5, but its type says 3"},
		{map[string]int64{"p": 4, "x.j": 3, "j": 5}, "index 'j' of w.k has length 5, but its type says 2"},
	} {
		if got := with(text, c.dims); got != c.want {
			t.Errorf("%v gives %q, want %q", c.dims, got, c.want)
		}
	}
}
