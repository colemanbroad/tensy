package compile

import (
	"fmt"
	"testing"

	"tensy/syntax"
)

// The compiler shows how lengths depend on each other, and checks what assertions say about them.
func TestClaims(t *testing.T) {
	const lib = `half(x[p ...]) → [p ...] = for p < x.p // 2: x[p=2 * p]
type G
    a : [p]float
`
	chain := "f(x[p])\n    a0 = x.p\n"
	for i := range 40 {
		chain += fmt.Sprintf("    a%d = a%d + a%d\n", i+1, i, max(i-1, 0))
	}
	for src, want := range map[string]string{
		// what the signature shows
		"f(x[p]) = half(x)":                                             "f(x[p]) → [p]float where out.p = x.p // 2",
		"f(x[p]) = x{p[1:]}":                                            "f(x[p]) → [p]float where out.p = x.p - 1",
		"f(x[p]) → [p] = for p < 3: x[p=p]":                             "f(x[p]) → [p]float where out.p = 3",
		"f(x[p], y[p]) = mean{p} (half(x) - y)^2":                       "f(x[p], y[p]) → float where y.p = x.p // 2",
		"f(x[p], y[p]) = mean{p} (x - y)^2":                             "f(x[p], y[p]) → float",
		"f(x[p], y[p]) = x{p[:y.p]} * y":                                "f(x[p], y[p]) → [p]float where x.p ≥ y.p",
		"f(x[p], w[r p]) = sum{q r} x{p → (q r<w.p)} + sum{p r} w":      "f(x[p], w[r p]) → float where x.p % w.p = 0",
		"f(x[p q]) = half{q}(half{p}(x))":                               "f(x[p q]) → [p q]float where out.p = x.p // 2 and out.q = x.q // 2",
		"f(x[h w], y[h w]) = sum{e} x{(h w) → e} * y{(h w) → e}":        "f(x[h w], y[h w]) → float where x.h * x.w = y.h * y.w",
		chain + "    assert a17 > 0\n    x":                             "f(x[p]) → [p]float",
		"f(x[p])\n    n = x.p // 2\n    assert out.p == n\n    half(x)": "f(x[p]) → [p]float where out.p = x.p // 2",
		// true claims
		"f(x[p])\n    assert out.p == x.p // 2\n    half(x)":                              "f(x[p]) → [p]float where out.p = x.p // 2",
		"f(x[p], out[p])\n    assert x.p == 2 * out.p\n    half(x) * out":                 "f(x[p], out[p]) → [p]float where x.p = 2 * out.p",
		"f(x[p])\n    out = x\n    assert out.p == x.p\n    x{p[1:]}":                     "f(x[p]) → [p]float where out.p = x.p - 1", // here out is a local name
		"f(x[p], y[p], z[p])\n    assert x.p == 2 * y.p\n    mean{p} (half(x) - y - z)^2": "f(x[p], y[p], z[p]) → float where x.p = 2 * y.p",
		"f(x[p])\n    assert out.a.p == x.p\n    G(a=x)":                                  "f(x[p]) → G",
		// false claims
		"f(x[p])\n    assert out.p == x.p // 3\n    half(x)":                    "this is wrong: out.p is x.p // 2",
		"f(x[p], y[p])\n    assert x.p == 3 * y.p\n    mean{p} (half(x) - y)^2": "this contradicts what the function does with these lengths",
		"f(x[p])\n    assert out.q == x.p\n    half(x)":                         "this has no index 'q'. It is [p]float",
	} {
		r := Check([]*syntax.File{syntax.Parse("a", src+"\n"+lib)})
		got := r.Shown["f"]
		if len(r.Errors) > 0 {
			got = r.Errors[0].Msg
		}
		if got != want {
			t.Errorf("%s\n  gives %s\n  want  %s", src, got, want)
		}
	}
}

// With real lengths, what an assertion needs is checked before the body, and what it says about the result after it.
func TestClaimsWithLengths(t *testing.T) {
	const src = `half(x[p]) → [p]
    assert out.p == x.p // 2 and x.p > 3
    for p < x.p // 2: x[p=2 * p]
rest(x[p]) → [p]
    assert out.p == x.p - 3 and x.p > 3
    x{p[:x.p - 3]}
`
	for _, c := range []struct {
		fn   string
		p    int64
		want string
	}{
		{"half", 4, ""},
		{"half", 2, "this assertion fails"},
		{"rest", 4, ""},
		{"rest", 2, "this assertion fails"}, // not the slice, which would end at -1
	} {
		_, err := Compile([]*syntax.File{syntax.Parse("a", src)}, c.fn, Options{Float: "f32", Dims: map[string]int64{"p": c.p}})
		got := ""
		if err != nil {
			got = err.(*syntax.Error).Msg
		}
		if got != c.want {
			t.Errorf("%s with %d gives %q, want %q", c.fn, c.p, got, c.want)
		}
	}
}
