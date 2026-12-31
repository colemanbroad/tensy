package compile

import (
	"strings"
	"testing"

	"tensy/syntax"
)

// The checker says which operations use an index of f, also inside the functions it calls.
func TestUses(t *testing.T) {
	const lib = `type Lev
    data : [n]float
type W
    shift : [b]float
norm(x[(i) ...]) = x - mean{i} x
turn(x[a ...]) → [z ...] = x{a → z}
pass(x[a ...]) → [a ...]
    y = x{a → c}
    y{c → a}
turn2(x[a ...]) → [n ...] = x{a → (n r<2)}[r=0]
half(x[a ...]) → [b ...] = x{a → (b r<2)}[r=0]
inner(x[a ...]) = sum{c} x{a → c}
plus(x[a ...]) → [a ...] = x + [c: 1, 2]{c → a}
early(x[a ...]) → [a ...]
    y = for b < x.a: 2 * b
    y{b → a} * x
total(x : Lev) = sum{n} x.data
mix(x[a c ...], w[c d]) = x *c w
`
	for src, want := range map[string]string{
		"f(x[b p])\n    [b: y, z] = x\n    y - z":             "[b: …] =",
		"f(x[b p]) = 2 * x":                                   "",
		"f(x[b p]) = x{p[1:] → q}":                            "",
		"f(x[b p]) = sum{b} x{b[1:]}":                         "sum{b}, {b[…]}",
		"f(x[b p]) = for b: norm{p}(x)":                       "",
		"f(x[b p]) = norm{p}(x)":                              "",
		"f(x[b p]) = norm{(b p)}(x)":                          "mean{i} in norm",
		"f(x[b p]) = sum{b p} x":                              "sum{b p}",
		"f(x[b p]) = x *b x":                                  "*b",
		"f(x[b p], w[b q]) = mix{p b q}(x, w)":                "*c in mix",
		"f(x[b p], w[p q]) = mix{b p q}(x, w)":                "",
		"f(x[b p]) = for b: x * b":                            "b as a number",
		"f(x[b p]) = x / x.b":                                 "x.b",
		"f(x[b p]) = x[b=0]":                                  "[b=…]",
		"f(x[b p]) = x{(b p) → q}":                            "{(b p) → q}",
		"f(x[b p])\n    fold b with s = 0:\n        s + x":    "fold b",
		"f(x[b p]) = turn{b}(x)":                              "→ z",
		"f(x[b p]) = pass{b}(x)":                              "",
		"f(x[b p]) = inner{b}(x)":                             "sum{c} in inner",
		"f(x[b p]) = early{b}(x)":                             "x.a in early, b as a number in early",
		"f(x[b p]) = x * [b: 1, 2]":                           "[b: …]",
		"f(x[b p]) = x * k\nk = [b: 1, 2]":                    "k",
		"f(x[b p]) = plus{b}(x)":                              "[c: …] in plus",
		"f(x[b p])\n    y = [c: 1, 2]\n    x * y{c → b}":      "← c",
		"f(x[b p], w : W) = x + w.shift":                      "with w.shift",
		"f(x[a p]) = half{a}(x)":                              "by half",
		"f(x[a p]) = turn2{a}(x){n → b}":                      "← n",
		"f(x[a p]) = x{a → (b q<2)}":                          "{a → (b q)}",
		"f(x[b n]) = for b: total(Lev(data=x))":               "",
		"f(x[b]) = total(Lev(data=x{b → n}))":                 "→ n",
		"f(x[b p]) = grad{x}(sq)(x)\nsq(x[(i)]) = sum{i} x^2": "sum{i} in sq",
	} {
		r := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", src+"\n")})
		var got []string
		for _, u := range r.Uses["f"]["b"] {
			text := u.Text
			for _, c := range u.Calls {
				text += " in " + c.ID
			}
			got = append(got, text)
		}
		if len(r.Errors) > 0 || strings.Join(got, ", ") != want {
			t.Errorf("%s\n  gives %q %v\n  want  %q", src, got, r.Errors, want)
		}
	}
	// A record hides its index n, but total sums over it.
	r := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", "f(x[n]) = total(Lev(data=x))\n")})
	if u := r.Uses["f"]["n"]; len(u) != 2 || u[0].Text != "sum{n}" && u[1].Text != "sum{n}" {
		t.Errorf("the index of a record has the uses %v", u)
	}
}
