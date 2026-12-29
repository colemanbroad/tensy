package format

import (
	"os"
	"path/filepath"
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


f(x[i], p : W) -> [j <3]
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

`
	want := `index
    b    : Batch    # example
    c c0 : Channel  # feature
    k               # class
    i

type W
    k    : [i j]float  # weight
    bias : [j]float    # one per output

f(x[i], p : W) → [j<3]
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
	bad := Lint(syntax.Parse("a", "index\n    C : channel\ntype small\n    W : [I]float\nBad(P[i])\n    Y = P\n    Y\n"))
	if len(bad) != 8 {
		t.Errorf("%d warnings: %v", len(bad), bad)
	}
	if good := Lint(syntax.Parse("a", "type Big\n    w : [i]float\nf(p[i])\n    y = p\n    y\n")); len(good) > 0 {
		t.Error(good)
	}
}
