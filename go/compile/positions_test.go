package compile

import (
	"testing"

	"tensy/syntax"
)

const shorter = "these positions are for another length of 'p'. Assert that the two are equal, or add the start of a slice such as x{p[1:]}"

// Positions along an index only fit arrays where it is as long.
func TestPositions(t *testing.T) {
	const lib = `at_first(x[p], first : [...]&p) = x[p=first]
type Found
    best : &p
`
	for src, want := range map[string]string{
		"f(x[p]) = x[p=argmax{p} x]":                                                   "",
		"f(x[p], y[p]) = x[p=argmax{p} y]":                                             "", // which needs x.p == y.p, like x + y
		"f(x[p]) = x[p=argmax{p} x{p[1:]}]":                                            shorter,
		"f(x[p]) = x[p=1 + argmax{p} x{p[1:]}]":                                        "",
		"f(x[p]) = x{p[1:]}[p=argmax{p} x{p[1:]}]":                                     "",
		"f(x[p]) = x[p=argmax{p} for p < x.p // 2: x[p=2 * p]]":                        shorter,
		"f(x[p]) = x[p=argsort{p} x{p[:3]}]":                                           "", // which needs x.p == 3
		"f(x[p]) = at_first(x, argmax{p} x{p[1:]})":                                    shorter,
		"f(x[p]) = at_first(x{p[1:]}, argmax{p} x{p[1:]})":                             "",
		"f(x[p])\n    g = Found(best=argmax{p} x{p[1:]})\n    x[p=g.best]":             shorter,
		"f(x[p], late : bool) = x[p=(argmax{p} x{p[1:]}) if late else argmax{p} x]":    shorter,
		"f(x[p], late : bool) = x[p=(argmax{p} x) if late else 0]":                     "",
		"f(x[p]) = x[p=fold t < 3 with best = 0: argmax{p} x{p[1:]}]":                  shorter,
		"f(x[p]) → &p = argmax{p} x{p[1:]}":                                            shorter,
		"f(x[p], text : [t]&p) = sum{t} x[p=text{t[1:]}]":                              "",
		"f(x[p q]) = x{(p q) → e}[e=argmax{e} x{(p q) → e}]":                           "",
		"f(x[p], y[p], at : [e]&p) = x[p=at] + sum{p} y":                               "&p could be a position along x.p or y.p, which can differ. Write &x.p, or assert x.p == y.p",
		"f(x[p], y[p], at : [e]&p)\n    assert x.p == 2 * y.p\n    x[p=at] + sum{p} y": "&p could be a position along x.p or y.p, which can differ. Write &x.p, or assert x.p == y.p",
		"f(x[p], y[p], at : [e]&p) = x[p=at] + sum{p} x * y":                           "",
		"f(x[p], y[p], at : [e]&p)\n    assert x.p == y.p\n    x[p=at] + sum{p} y":     "",
		"f(x[p], y[p], at : [e]&x.p) = x[p=at] + sum{p} y":                             "",
		"f(x[p], y[p], at : [e]&y.p) = x{p[1:]}[p=at] + sum{p} (x - y)":                shorter,
		"f(x[p], y[p]) → [i]&y.p = for i < 2: argmax{p} y":                             "",
		"f(x[p], at : [e]&y.p) = x[p=at]":                                              "f has no parameter 'y'",
		"f(x[p], y[q], at : [e]&y.p) = x[p=at] * sum{q} y":                             "the type of 'y' does not list index 'p'",
		"f(x[p]) = 1\ntype V\n    at : [e]&x.p":                                        "a field cannot name an array for its positions. Write &p",
	} {
		got := ""
		if errs := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", src+"\n")}).Errors; len(errs) > 0 {
			got = errs[0].Msg
		}
		if got != want {
			t.Errorf("%s\n  gives %s\n  want  %s", src, got, want)
		}
	}
}

// The same with real lengths.
func TestPositionLengths(t *testing.T) {
	const src = `best(x[p], y[p]) = x[p=argmax{p} y]
named(x[p], y[p], at : [e]&y.p) = x[p=at] + sum{p} y
free(x[p], y[p], at : [e]&y.p) = y[p=at] + sum{p} x
fifth(x[p], y[p]) = free(x, y, [e: 4])
plain(x[p], y[p], at : [e]&p) = x[p=at] * y[p=at]
`
	const far = "these positions are for 9 entries along 'p', but there are 3 here. Add the start of a slice such as x{p[1:]}"
	for _, c := range []struct {
		fn   string
		x, y int64
		want string
	}{
		{"best", 9, 9, ""}, {"best", 3, 9, far},
		{"named", 9, 9, ""}, {"named", 3, 9, far},
		{"free", 3, 9, ""}, {"fifth", 3, 9, ""}, {"fifth", 9, 4, "position 4 is outside index 'p' of length 4"},
		{"plain", 9, 9, ""}, {"plain", 3, 9, "&p could be a position along x.p or y.p, which can differ. Write &x.p, or assert x.p == y.p"},
	} {
		_, err := Compile([]*syntax.File{syntax.Parse("a", src)}, c.fn, Options{Float: "f32", Dims: map[string]int64{"x.p": c.x, "y.p": c.y, "e": 2}})
		got := ""
		if err != nil {
			got = err.(*syntax.Error).Msg
		}
		if got != c.want {
			t.Errorf("%s with %d and %d gives %q, want %q", c.fn, c.x, c.y, got, c.want)
		}
	}
}
