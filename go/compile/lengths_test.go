package compile

import (
	"os"
	"slices"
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

// A loop that reads nothing along its index is as long as the variables that have it. Limits that say the same are spare.
func TestLimits(t *testing.T) {
	for _, c := range []struct {
		text  string
		dims  map[string]int64
		spare []string // the limits that can go
		want  string
	}{
		{"f(x[p]) = for p: x[p=p + 1]", map[string]int64{"p": 3}, nil, ""},
		{"f(x[p]) = for p < x.p: x[p=p + 1]", map[string]int64{"p": 3}, []string{"< x.p"}, ""},
		{"f(x[p q], n : int)\n    a = for r < n: r\n    for r < n, q < x.q: r * q + n", map[string]int64{"p": 3, "q": 2}, []string{"< n", "< x.q"}, ""},
		{"f(x[p q]) = fold q < x.q with s = 0: s + q", map[string]int64{"p": 3, "q": 2}, []string{"< x.q"}, ""},
		// These say more.
		{"f(x[p]) = for p < 3: x", map[string]int64{"p": 3}, nil, ""},
		{"f(x[p]) = for p < x.p // 2: x[p=2 * p]", map[string]int64{"p": 4}, nil, ""},
		{"f(x[p], y[p]) = for p < y.p: p + mean{p} x", map[string]int64{"x.p": 4, "y.p": 2}, nil, ""},
		{"f(x[p]) = for p' < x.p: p' + mean{p} x", map[string]int64{"p": 4}, nil, ""},
		{"f(x[p], most : int)\n    a = smallest(x, most){i' → q}\n    for q < most: a", map[string]int64{"p": 9}, nil, ""}, // at most x.p
		{"f(x[p], y[p]) = for p: p", nil, nil, "'p' could be as long as in x or in y. Write which, as in `for p < x.p`"},
		{"f(x[p]) = fold q with s = 0: s + q", nil, nil, "no array here has an index 'q', so its length is unknown. Write it, as in `fold q < 3`"},
	} {
		own := syntax.Parse("a", c.text+"\n")
		files := syntax.Complete([]*syntax.File{own}, os.ReadFile)
		r := Check(files)
		if len(r.Errors) > 0 {
			if r.Errors[0].Msg != c.want {
				t.Errorf("%s\n  gives %q", c.text, r.Errors[0].Msg)
			}
			continue
		} else if c.want != "" {
			t.Errorf("accepted: %s", c.text)
			continue
		}
		var spare []string
		for _, x := range slices.Concat(syntax.Headers(own.Tokens)...) {
			for _, l := range x.Limit {
				if r.Spare[l.Pos] {
					spare = append(spare, "< "+strings.Split(c.text, "\n")[l.Line-1][x.Limit[1].Col:x.Limit[len(x.Limit)-1].End])
				}
			}
		}
		if !slices.Equal(spare, c.spare) {
			t.Errorf("%s\n  has the spare limits %q, want %q", c.text, spare, c.spare)
		}
		if _, err := Compile(files, "f", Options{Float: "f32", Dims: c.dims, Static: map[string]int64{"n": 5, "most": 4}}); err != nil {
			t.Errorf("%s\n  %v", c.text, err)
		}
	}
	// Looking for the length of h does not read x along the t outside.
	for _, body := range []string{"sum{t} x", "x[t=0]", "x *t k", "x{t → s}"} {
		text := "f(x[t h], k[t]) = for t < 3: (for h: " + body + ")"
		if got := with(text, map[string]int64{"t": 5, "h": 4}); got != "" {
			t.Errorf("%s\n  gives %s", text, got)
		}
	}
}
