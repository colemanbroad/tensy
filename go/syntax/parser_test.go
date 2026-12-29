package syntax

import (
	"fmt"
	"strings"
	"testing"
)

// show writes an expression with every grouping made explicit.
func show(e Expr) string {
	list := func(xs []Expr) string {
		var out []string
		for _, x := range xs {
			out = append(out, show(x))
		}
		return strings.Join(out, ", ")
	}
	groups := func(xs [][]string) string { return strings.ReplaceAll(strings.Trim(fmt.Sprint(xs), "[]"), "] [", "; ") }
	switch e := e.(type) {
	case *Num:
		return e.Text
	case *Name:
		return e.ID
	case *Unary:
		return "(" + e.Op + " " + show(e.X) + ")"
	case *Binary:
		return "(" + show(e.L) + " " + e.Op + " " + show(e.R) + ")"
	case *Contract:
		return "(" + show(e.L) + " *{" + strings.Join(e.Over, " ") + "} " + show(e.R) + ")"
	case *If:
		return "(" + show(e.Then) + " if " + show(e.Cond) + " else " + show(e.Else) + ")"
	case *Tuple:
		return "(" + list(e.Items) + ")"
	case *Array:
		over := map[bool]string{false: strings.Join(e.Over, " ") + ": "}[e.Row]
		return "[" + over + list(e.Items) + "]"
	case *Call:
		out := e.Fn.ID
		if e.Grad != "" {
			out = e.Grad + "{" + e.Wrt.ID + "}(" + out + ")"
		}
		if e.In != nil || e.Out != nil {
			out += "{" + groups(e.In) + " → " + groups(e.Out) + "}"
		}
		return out + "(" + list(e.Args) + ")"
	case *Reduce:
		return e.Op + "{" + strings.Join(e.Over, " ") + "}" + show(e.X)
	case *For:
		return "for " + strings.Join(e.Over, " ") + ": " + show(e.Body.Result)
	case *Loop:
		var from []string
		for i, v := range e.Vars {
			from = append(from, v.ID+" = "+show(e.Init[i]))
		}
		return map[bool]string{false: "fold ", true: "scan "}[e.Scan] + e.Over + " with " + strings.Join(from, ", ") + ": " + show(e.Body.Result)
	case *Gather:
		out := show(e.X) + "["
		for _, it := range e.Items {
			out += it.Index + "=" + show(it.X) + " "
		}
		return strings.TrimRight(out, " ") + "]"
	case *Rename:
		out := show(e.X) + "{"
		for _, it := range e.Items {
			out += fmt.Sprint(it.Old, "→", it.New, " ")
		}
		return strings.TrimRight(out, " ") + "}"
	case *Field:
		return show(e.X) + "." + e.Name
	}
	return fmt.Sprintf("%T", e)
}

func TestExpressions(t *testing.T) {
	for src, want := range map[string]string{
		"a + b * c - d":                    "((a + (b * c)) - d)",
		"-x^2":                             "(- (x ^ 2))",
		"x^-1":                             "(x ^ (- 1))",
		"x^y^z":                            "(x ^ (y ^ z))",
		"a *i b *{j k} c":                  "((a *{i} b) *{j k} c)",
		"a * i":                            "(a * i)",
		"sum{i} a * b + c":                 "(sum{i}(a * b) + c)",
		"sum{i j} (a + b)":                 "sum{i j}(a + b)",
		"2 * sum{i} a / n":                 "(2 * sum{i}(a / n))",
		"for i j: a + b":                   "for i j: (a + b)",
		"p + for i: a + b":                 "(p + for i: (a + b))",
		"for i: for j: x, y":               "(for i: for j: x, y)",
		"fold i with a = 0: a + x":         "fold i with a = 0: (a + x)",
		"scan i with a = 0, b = c: (b, a)": "scan i with a = 0, b = c: (b, a)",
		"[d: for i: x, y]":                 "[d: for i: x, y]",
		"a if b else c if d else e":        "(a if b else (c if d else e))",
		"not a and b or c":                 "(((not a) and b) or c)",
		"0 ≤ i < n":                        "((0 <= i) and (i < n))",
		"x[i=a + 1 j=b]":                   "x[i=(a + 1) j=b]",
		"x{i[1:]}":                         "x{[i]→[i]}",
		"x{j → i}":                         "x{[j]→[i]}",
		"x{(f g) → e}{e → (f g)}":          "x{[f g]→[e]}{[e]→[f g]}",
		"f{a (h w) → c}(x, y)":             "f{a; h w → c}(x, y)",
		"f{→ t}()":                         "f{ → t}()",
		"grad{w}(f)(w, x)":                 "grad{w}(f)(w, x)",
		"value_and_grad{w}(f)(w)":          "value_and_grad{w}(f)(w)",
		"p.a.b[i=0]":                       "p.a.b[i=0]",
		"x.i - 1":                          "(x.i - 1)",
		"a // b % c":                       "((a // b) % c)",
		"[d: 1, -x] * 2":                   "([d: 1, (- x)] * 2)",
		"[i d: [1, 2], [3, 4],]":           "[i d: [1, 2], [3, 4]]",
		"[i: [d: 1, 2], y][i=0]":           "[i: [d: 1, 2], y][i=0]",
		"x' + x\"":                         "(x' + x\")",
	} {
		f := Parse("a", "f() = "+src+"\n")
		if len(f.Errors) > 0 {
			t.Errorf("%s: %s", src, f.Errors[0])
		} else if got := show(f.Funcs[0].Body.Result); got != want {
			t.Errorf("%s parses as %s, want %s", src, got, want)
		}
	}
}

// Only the last name of an item in a loop header can have a bound, and sizes stand behind indices in types and splits.
func TestSizes(t *testing.T) {
	for src, want := range map[string]string{
		"f(x) = for p, q < x.p // 2, r < 2: x\n":         "p - q (x.p//2) r 2",
		"f(x) = for p q, r < (1 if x.p < 3 else 2): x\n": "p - q - r (1 if (x.p < 3) else 2)",
		"f(x[j<3 h c]) = x\n":                            "j 3 h - c -",
		"f(x) → [j<x.p h] = x\n":                         "j x.p h -",
		"f(x) = x{p → (q r<w.r)}\n":                      "q - r w.r",
	} {
		f := Parse("a", src)
		if len(f.Errors) > 0 {
			t.Errorf("%s: %s", src, f.Errors[0])
			continue
		}
		var got []string
		add := func(name string, size Expr) {
			if got = append(got, name, "-"); size != nil {
				got[len(got)-1] = show(size)
			}
		}
		fn := f.Funcs[0]
		slots := fn.Result
		if len(fn.Params) > 0 && fn.Params[0].Type != nil {
			slots = fn.Params[0].Type
		}
		switch e := fn.Body.Result.(type) {
		case *For:
			for i, n := range e.Over {
				add(n, e.Sizes[i])
			}
		case *Rename:
			for i, n := range e.Items[0].New {
				add(n, e.Items[0].Sizes[i])
			}
		default:
			for _, s := range slots.Slots {
				add(s.Name, s.Size)
			}
		}
		if text := strings.ReplaceAll(strings.Join(got, " "), " // ", "//"); text != want {
			t.Errorf("%s gives %s, want %s", src, text, want)
		}
	}
}

// A letter speaks for its primes, and one tag can cover several letters.
func TestIndices(t *testing.T) {
	f := Parse("a", "index\n    c c0 : Channel  # feature\n    k\n\nf(x[c]) = x\n")
	if len(f.Errors) > 0 || len(f.Funcs) != 1 {
		t.Fatal(f.Errors)
	}
	for name, want := range map[string]string{"c": "Channel", "c'": "Channel", "c0\"": "Channel", "k'": "", "b": "missing"} {
		x, ok := f.Index(name)
		if got := x.Tag.ID; ok != (want != "missing") || ok && got != want {
			t.Errorf("%s is %q, want %q", name, got, want)
		}
	}
}

// An error in one definition leaves the others usable, so an editor can still show them.
func TestRecovery(t *testing.T) {
	f := Parse("a", "# Adds.\nf(x) = x + 1\ng(x) = x +\nh(x)\n    y = )\n    y\ntype T\n    a : [i\ntype U\n    a b : [i]float\nk(x)\n    x\n")
	var names []string
	for _, fn := range f.Funcs {
		names = append(names, fn.ID)
	}
	if got := strings.Join(names, " "); !strings.HasPrefix(got, "f") || !strings.HasSuffix(got, "k") || len(f.Errors) != 3 {
		t.Errorf("functions %s, errors %v", got, f.Errors)
	}
	if f.Funcs[0].Doc != "Adds." || f.Funcs[len(f.Funcs)-1].Last != 12 {
		t.Errorf("doc %q, last line %d", f.Funcs[0].Doc, f.Funcs[len(f.Funcs)-1].Last)
	}
	if n := len(f.Records); n == 0 || len(f.Records[n-1].Fields) != 2 {
		t.Errorf("records %+v", f.Records)
	}
}
