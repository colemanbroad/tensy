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
	case *Len:
		return "|" + e.Index + "|"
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
		return "[" + strings.Join(e.Over, " ") + strings.ReplaceAll(fmt.Sprint(e.Dims), " ", "×") + ": " + list(e.Items) + "]"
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
		"[d: for i: x, y]":                 "[d[2]: for i: x, y]",
		"a if b else c if d else e":        "(a if b else (c if d else e))",
		"not a and b or c":                 "(((not a) and b) or c)",
		"0 ≤ i < n":                        "((0 <= i) and (i < n))",
		"x[i=a + 1 j=b]":                   "x[i=(a + 1) j=b]",
		"x{j → i}":                         "x{[j]→[i]}",
		"x{(f g) → e}{e → (f g)}":          "x{[f g]→[e]}{[e]→[f g]}",
		"f{a (h w) → c}(x, y)":             "f{a; h w → c}(x, y)",
		"f{→ t}()":                         "f{ → t}()",
		"grad{w}(f)(w, x)":                 "grad{w}(f)(w, x)",
		"value_and_grad{w}(f)(w)":          "value_and_grad{w}(f)(w)",
		"p.a.b[i=0]":                       "p.a.b[i=0]",
		"|i| - 1":                          "(|i| - 1)",
		"a // b % c":                       "((a // b) % c)",
		"[d: 1, -x] * 2":                   "([d[2]: 1, (- x)] * 2)",
		"[i d: [1, 2], [3, 4],]":           "[i d[2×2]: 1, 2, 3, 4]",
		"[i: [d: 1, 2], y][i=0]":           "[i[2]: [d[2]: 1, 2], y][i=0]",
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

// A bound sets a length in front of the statement, as a line |i| = n would.
func TestBounds(t *testing.T) {
	for short, long := range map[string]string{
		"f(x[p]) = max{r} for q < |p| // 2, r < 2: x[p=2 * q + r]\n":  "f(x[p])\n    |q| = |p| // 2\n    |r| = 2\n    max{r} for q r: x[p=2 * q + r]\n",
		"f(x[p])\n    y = for p k < 3: x\n    y\n":                    "f(x[p])\n    |k| = 3\n    y = for p k: x\n    y\n",
		"f(a) = fold s < 6 with x = 1: (x + a / x) / 2\n":             "f(a)\n    |s| = 6\n    fold s with x = 1:\n        (x + a / x) / 2\n",
		"f(a)\n    for i < 2:\n        y = for j < 3: i\n        y\n": "f(a)\n    |i| = 2\n    for i:\n        |j| = 3\n        y = for j: i\n        y\n",
		"k = for i < 3: i\n": "|i| = 3\nk = for i: i\n",
	} {
		var texts [2]string
		for i, src := range []string{short, long} {
			f := Parse("a", src)
			if len(f.Errors) > 0 {
				t.Fatalf("%s: %s", src, f.Errors[0])
			}
			texts[i] = statements(f.Consts)
			for _, fn := range f.Funcs {
				texts[i] += body(fn.Body)
			}
			for _, tok := range f.Tokens {
				if at, ok := f.Lengths[tok.Pos]; ok {
					texts[i] += fmt.Sprintf(" %s has %q", tok.Text, string([]rune(strings.Split(src, "\n")[at.Line-1])[at.Col:at.End]))
				}
			}
		}
		if texts[0] != texts[1] {
			t.Errorf("%s\n  gives %s\n  want  %s", short, texts[0], texts[1])
		}
	}
}

func statements(all []Stmt) string {
	out := ""
	for _, st := range all {
		switch st := st.(type) {
		case *SetLen:
			out += "|" + st.Index.ID + "| = " + show(st.Value) + "; "
		case *Assign:
			out += st.Targets[0].ID + " = "
			if loop, ok := st.Value.(*For); ok {
				out += fmt.Sprint(loop.Over) + body(loop.Body)
			}
			out += "; "
		}
	}
	return out
}

func body(b *Block) string {
	if loop, ok := b.Result.(*For); ok {
		return statements(b.Stmts) + fmt.Sprint(loop.Over) + body(loop.Body)
	}
	return statements(b.Stmts) + show(b.Result)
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
