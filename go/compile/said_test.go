package compile

import (
	"testing"

	"tensy/syntax"
)

// Lengths in a signature that have the same name are equal, unrelated, or in an assertion.
func TestSaid(t *testing.T) {
	const lib = `half(x[p ...]) → [p ...]
    assert out.p == x.p // 2
    for p < x.p // 2: x[p=2 * p]
type W
    k : [r p]float
`
	const wrong = "'p' has two lengths here: "
	for src, want := range map[string]string{
		// equal or unrelated
		"f(x[p], y[p]) = mean{p} (x - y)^2":                 "",
		"f(x[p], y[p]) = mean{p} x - mean{p} y":             "",
		"f(x[p], y[p]) = [q: x{p → q}, y{p → q}]":           "",
		"f(x[p], y[p], z[r]) = [r: x{p → r}, y{p → r}] + z": "",
		"f(x[p]) = sum{p} half(x)":                          "",
		"f(x[p]) → [p'] = half(x){p → p'}":                  "",
		"f(x[p]) → [p] = for p < 3: x[p=p]":                 "",
		"f(x[p], w : W) = (sum{p} x) + sum{r p} w.k":        "",
		"f(x[p], w : W) = half(x) *p w.k":                   "", // the signature does not show w.k.p
		"f(x[p], wx[p]) = x + wx":                           "",
		"f(x[p]) = x + half([p: x, x])":                     "",
		// related
		"f(x[p]) = half(x)":                                                           wrong + "out.p is x.p // 2. If you mean that, write: assert out.p == x.p // 2",
		"f(x[p]) → [p] = half(x)":                                                     wrong + "out.p is x.p // 2. If you mean that, write: assert out.p == x.p // 2",
		"f(x[p], y[p]) = mean{p} (half(x) - y)^2":                                     wrong + "y.p is x.p // 2. If you mean that, write: assert y.p == x.p // 2",
		"f(x[p], y[p])\n    h = half(x)\n    mean{p} (half(h) - y)^2":                 wrong + "y.p is x.p // 4. If you mean that, write: assert y.p == x.p // 4",
		"f(x[p], y[p]) = sum{p} (x{p[1:]} - y)^2":                                     wrong + "y.p is x.p - 1. If you mean that, write: assert y.p == x.p - 1",
		"f(x[p], y[p]) = x{p[:y.p]} * y":                                              wrong + "x.p ≥ y.p. If you mean that, write: assert x.p ≥ y.p",
		"f(x[p], w[r p]) = sum{q r} x{p → (q r<w.p)} + sum{p r} w":                    wrong + "x.p % w.p = 0. If you mean that, write: assert x.p % w.p == 0",
		"f(x[p], y[p], w[r]) = (x *p for p < 2 * w.r: 1) + (y *p for p < 3 * w.r: 1)": wrong + "x.p is 2 * w.r and y.p is 3 * w.r. If you mean that, write: assert x.p == 2 * w.r and y.p == 3 * w.r",
		"f(x[p], k : int) → [p] = for p < (k if k < x.p else x.p): x[p=p]":            wrong + "out.p is min(k, x.p). If you mean that, write: assert out.p == (k if k < x.p else x.p)",
		"f(x[p q]) = half{q}(half{p}(x))":                                             "'p' and 'q' have two lengths here: out.p is x.p // 2 and out.q is x.q // 2. If you mean that, write: assert out.p == x.p // 2 and out.q == x.q // 2",
		// said
		"f(x[p])\n    assert out.p == x.p // 2\n    half(x)":                              "",
		"f(x[p])\n    assert x.p % 2 == 0 and x.p == 2 * out.p\n    half(x)":              "",
		"f(x[p]) → [p]\n    n = x.p // 2\n    assert out.p == n\n    for p < n: x[p=p]":   "",
		"f(x[p], y[p])\n    assert x.p == 2 * y.p\n    mean{p} (half(x) - y)^2":           "",
		"f(x[p], y[p], z[p])\n    assert x.p == 2 * y.p\n    mean{p} (half(x) - y - z)^2": "",
		"f(x[p], out[p])\n    assert x.p == 2 * out.p\n    half(x) * out":                 "",
		"f(x[p])\n    assert out.a.p == x.p\n    G(a=x)\ntype G\n    a : [p]float":        "",
		// said wrongly
		"f(x[p])\n    assert out.p == x.p // 3\n    half(x)":                    "this is wrong: out.p is x.p // 2",
		"f(x[p], y[p])\n    assert x.p == 3 * y.p\n    mean{p} (half(x) - y)^2": "this contradicts what the function does with these lengths",
		"f(x[p])\n    assert out.q == x.p\n    half(x)":                         "this has no index 'q'. It is [p]float",
		// positions
		"f(x[p], y[p], at : [e]&p) = x[p=at] * y[p=at]":                                "&p could be a position along x.p or y.p, which can differ. Write &x.p, or assert x.p == y.p",
		"f(x[p], y[p], at : [e]&p)\n    assert x.p == 2 * y.p\n    x[p=at] + sum{p} y": "&p could be a position along x.p or y.p, which can differ. Write &x.p",
		"f(x[p], y[p], at : [e]&x.p) = x[p=at] + sum{p} y":                             "",
		"f(x[p], y[p], at : [e]&p)\n    assert x.p == y.p\n    x[p=at] * y[p=at]":      "",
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

// The compiler checks what a function says about its result, and that positions are inside their array.
func TestSaidLengths(t *testing.T) {
	const src = `half(x[p]) → [p]
    assert out.p == x.p // 2 and x.p > 3
    for p < x.p // 2: x[p=2 * p]
f(x[p], y[p], at : [e]&y.p) = x[p=at] + sum{p} y
g(x[p], y[p]) = f(x, y, [e: 4])
`
	for _, c := range []struct {
		fn   string
		dims map[string]int64
		want string
	}{
		{"half", map[string]int64{"p": 4}, ""},
		{"half", map[string]int64{"p": 2}, "this assertion fails"},
		{"g", map[string]int64{"x.p": 9, "y.p": 5}, ""},
		{"g", map[string]int64{"x.p": 9, "y.p": 4}, "position 4 is outside index 'p' of length 4"},
	} {
		files := []*syntax.File{syntax.Parse("a", src)}
		_, err := Compile(files, c.fn, Options{Float: "f32", Dims: c.dims})
		got := ""
		if err != nil {
			got = err.(*syntax.Error).Msg
		}
		if got != c.want {
			t.Errorf("%s %v gives %q, want %q", c.fn, c.dims, got, c.want)
		}
	}
}
