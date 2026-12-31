package format

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tensy/syntax"
)

func TestSource(t *testing.T) {
	in := `

index
    b: Batch # example
    c c0 : Channel # feature
    k # class
    i

type W
    k: [i j]float # weight
    bias : [j]float   # one per output


f(x[i], p : W, at : [j]int) -> [j <3]
    y = x *i p.k   # apply
    long = y + p.bias # shift
    # why
    z = 1 if x.i >= 2 and x.i != 3 else g(a=1,
        bb=2)
    x == y
g(x) = x
h(x) = x{i → (j k <  2 )}
loops(x) = for  i<r :x + sum{j} (for j< x.i  , k <3 : [d:x, 1])
    y = fold s <  6 with x = (for i :0), y=1 :
        x if s < 3 else y
turn(a)
    r = [i j:
        [cos(a), -sin(a)], # first
        [sin(a), cos(a)],
    ]
    r + [i j: [1,  0],
              [10, x[i=0]]]
parts(x[r c])
    y = x
    [ r c :[a, b],[ c', d ] ]= y  # four
    det = a * d - b * c'
    z = 1

`
	want := `index
    b    : Batch    # example
    c c0 : Channel  # feature
    k               # class
    i

type W
    k    : [i j]float  # weight
    bias : [j]float    # one per output

f(x[i], p : W, at[j]int) → [j<3]
    y    = x *i p.k    # apply
    long = y + p.bias  # shift
    # why
    z = 1 if x.i ≥ 2 and x.i ≠ 3 else g(a=1,
        bb=2)
    x == y
g(x) = x
h(x) = x{i → (j k<2)}
loops(x) = for  i < r: x + sum{j} (for j < x.i  , k < 3: [d:x, 1])
    y = fold s < 6 with x = (for i: 0), y=1:
        x if s < 3 else y
turn(a)
    r = [i j:
        [cos(a), -sin(a)],  # first
        [sin(a),  cos(a)],
    ]
    r + [i j: [1,  0],
              [10, x[i=0]]]
parts(x[r c])
    y = x
    [ r c :[a, b],[ c', d ] ]= y  # four
    det = a * d - b * c'
    z   = 1
`
	if got := Source(in, false); got != want {
		t.Errorf("got:\n%s", got)
	}
	if got := Source(Source(want, true), false); got != want {
		t.Errorf("the ASCII form does not convert back:\n%s", got)
	}
	if broken := "f(x) = $\n\n\n"; Source(broken, false) != broken {
		t.Error("source with an error was changed")
	}
}

// Formatting keeps every token, and formatting twice changes nothing more.
func TestExamples(t *testing.T) {
	paths, _ := filepath.Glob("../../examples/*.tensy")
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		out := Source(string(src), false)
		if Source(out, false) != out {
			t.Errorf("%s changes when formatted again", p)
		}
		a, _, _ := syntax.Lex(p, string(src))
		b, _, _ := syntax.Lex(p, out)
		same := len(a) == len(b)
		for i := 0; same && i < len(a); i++ {
			same = a[i].Kind == b[i].Kind && a[i].Text == b[i].Text
		}
		if !same {
			t.Errorf("%s changed its tokens", p)
		}
	}
}

func TestLint(t *testing.T) {
	bad := Lint(syntax.Parse("a", "index\n    C : channel\ntype small\n    W : [I]float\nBad(P[i])\n    Y = P\n    Y\n"), nil)
	if len(bad) != 8 {
		t.Errorf("%d warnings: %v", len(bad), bad)
	}
	if good := Lint(syntax.Parse("a", "type Big\n    w : [i]float\nf(p[i])\n    y = p\n    y\n"), nil); len(good) > 0 {
		t.Error(good)
	}
}

func TestShorten(t *testing.T) {
	for _, c := range [][3]string{ // the source, which limits are spare, and the result
		{"f(x) = for h < x.h, w < x.w: h", "hw", "f(x) = for h w: h"},
		{"f(x) = for i, h < high, w < x.w, ray: h", "w", "f(x) = for i, h < high, w ray: h"},
		{"f(x) = for h < 2 * (x.h + 1), w < 3: h", "w", "f(x) = for h < 2 * (x.h + 1), w: h"},
		{"f(x) = for h < x.h, w < 3: h", "h", "f(x) = for h, w < 3: h"},
		{"f(x) = fold j < f(x, 3) with a = (for h < x.h: 0), b = 1: a, b", "jh", "f(x) = fold j with a = (for h: 0), b = 1: a, b"},
		{"f(x) = (for t < n: 1), for t' < n: t' < 3", "", "f(x) = (for t < n: 1), for t' < n: t' < 3"},
	} {
		file, spare := syntax.Parse("a", c[0]+"\n"), map[syntax.Pos]bool{}
		for _, x := range slices.Concat(syntax.Headers(file.Tokens)...) {
			if len(x.Limit) > 0 && strings.Contains(c[1], x.Name.Text) {
				spare[x.Limit[1].Pos] = true
			}
		}
		if got := Shorten(file, c[0]+"\n", spare); got != c[2]+"\n" {
			t.Errorf("%s\n  gives %s", c[0], got)
		}
		if n := len(Lint(file, spare)); n != len(c[1]) {
			t.Errorf("%s has %d warnings", c[0], n)
		}
	}
}

// The indices of a parameter go right after its name. Other colons stay.
func TestParameters(t *testing.T) {
	for in, want := range map[string]string{
		"f(x : [i]int, y  :  [i j]&k, k : a.W, n : int) = x":          "f(x[i]int, y[i j]&k, k : a.W, n : int) = x",
		"f(ws : [l<n]a.W, u : [(i) ...]float) → [l]a.W = ws":          "f(ws[l<n]a.W, u[(i) ...]float) → [l]a.W = ws",
		"f(x[i],\n  y : [i]int,  # the class\n  z :\n    [i]int) = x": "f(x[i],\n  y[i]int,  # the class\n  z\n    [i]int) = x",
		"type W\n    k : [i]float":                                    "type W\n    k : [i]float",
		"f(x) = for i: [d: x, i]":                                     "f(x) = for i: [d: x, i]",
		"a = g(for i: [d: 1, i])":                                     "a = g(for i: [d: 1, i])",
		"f(x : [i]) = x":                                              "f(x : [i]) = x", // an error, which it leaves alone
		"f(x : [i":                                                    "f(x : [i",
		"f(x :":                                                       "f(x :",
	} {
		if got := Source(in, false); got != want+"\n" {
			t.Errorf("%s\n  gives %s", in, got)
		}
		if file := syntax.Parse("a", want+"\n"); strings.Contains(in, "]) = x") == (len(file.Errors) == 0) && strings.Contains(want, "=") {
			t.Errorf("%s has errors: %v", want, file.Errors)
		}
	}
}
