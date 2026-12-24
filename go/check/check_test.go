package check

import (
	"os"
	"path/filepath"
	"sort"
	"testing"

	"tensy/syntax"
)

func TestCheckAllExamples(t *testing.T) {
	paths, err := filepath.Glob("../../examples/*.tensy")
	if err != nil {
		t.Fatal(err)
	}
	sort.Strings(paths)
	var files []SourceFile
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, SourceFile{Path: p, Src: string(b)})
	}
	an := Analyze(files)
	if len(an.Diags) > 0 {
		t.Fatalf("unexpected diagnostics: %v", an.Diags)
	}
	want := map[string]string{
		"selected_last":    "[s d]float",
		"selected_rows":    "[s t' d]float",
		"selected_lengths": "[s]int",
		"sequence_sum":     "[b d]float",
		"token_count":      "int",
		"gpt2":             "[pos vo ...]float",
		"gpttrain":         "GptW",
		"patchembed":       "[gz gy gx dim ...]float",
		"residreg":         "[l grid dim ...]float",
		"jem":              "float",
		"jem2":             "float",
		"unet":             "[b p k]float",
		"unetr":            "[b p k]float",
		"topk":             "[r ...]int",
		"moe_gather":       "[m ...]float",
		"moe_capacity":     "[n m ...]float",
		"moe_aux_loss":     "[...]float",
		"mean":             "[...]float",
	}
	for fn, exp := range want {
		fi := an.Funcs[fn]
		if fi == nil {
			t.Errorf("missing func %s", fn)
			continue
		}
		if got := fi.ReturnShape.Format(); got != exp {
			t.Errorf("%s: return shape = %s, want %s", fn, got, exp)
		}
	}
}

func TestSymbolicSizesAndNamedBinds(t *testing.T) {
	src := `up(x[o c ...], w[r c d]) -> [q d ...]
    q = o * 2
    for q. sum{c} x[o = q // 2] * w[r = q % 2]

upd = up{c=e d=m}
x : [b p1 e]float
w : [r e m]float
y = upd{o=p1 -> p0}(x, w)
`
	an := Analyze([]SourceFile{{Path: "t.tensy", Src: src}})
	if len(an.Diags) > 0 {
		t.Fatalf("unexpected diags: %v", an.Diags)
	}
	if got := an.Globals["y"].Format(); got != "[b p0 m]float" {
		t.Fatalf("y shape = %s, want [b p0 m]float", got)
	}
	if poly := an.Funcs["up"].SizeFacts["q"]; ShowPoly(poly) != "2 * |o|" {
		t.Fatalf("size fact for q = %q, want '2 * |o|'", ShowPoly(poly))
	}
}

func TestAffineIntervalBoundsProof(t *testing.T) {
	// 1. Reverse index `tv[s] = |s| - 1 - s` and modulo `s % c` are statically proven in-bounds!
	srcOK := `s = 8
t = 8
c : int

rev_idx(be[t], buf[c])
    tv[s] = |s| - 1 - s
    bt = be[t = tv] if 0 <= tv < t else 0
    sl[s] = buf[c = s % c]
    bt + sl
`
	anOK := Analyze([]SourceFile{{Path: "ok.tensy", Src: srcOK}})
	if len(anOK.Diags) > 0 {
		t.Fatalf("unexpected diags: %v", anOK.Diags)
	}
	if len(anOK.ProvenInBounds) < 2 {
		t.Fatalf("expected >= 2 proven-in-bounds facts (be[t=tv], buf[c=s%%c]), got %d", len(anOK.ProvenInBounds))
	}

	// 2. Statically out-of-bounds index `x[t = -1]` and `x[t = t + 1]` caught at compile time!
	srcBad := `t : int
bad(x[t])
    x[t = -1] + x[t = t + 1]
`
	anBad := Analyze([]SourceFile{{Path: "bad.tensy", Src: srcBad}})
	if len(anBad.Diags) < 2 {
		t.Fatalf("expected 2 static out-of-bounds errors, got: %v", anBad.Diags)
	}
}

func TestOrderedAxisTupleDiscipline(t *testing.T) {
	// 1. Valid: `[(s) ...]` allows `ravel(s)`, `for p of s with x = ...`, and `min{p of s}`.
	okSrc := `z : int
h : int
w : int
step1(a[p ...]) = a + 1.0
ok_nd(x[(s) ...])
    init = ravel(s) + x
    for p of s with acc = init
        step1{p}(acc)
ok_red(x[(s) ...]) = min{p of s} step1{p}(x)
`
	anOK := Analyze([]SourceFile{{Path: "ok_pack.tensy", Src: okSrc}})
	for _, d := range anOK.Diags {
		if d.Severity == "error" {
			t.Fatalf("unexpected error in valid axis-tuple program: %s", d.String())
		}
	}

	// 2. Invalid: using `for p of s`, `min{p of s}`, or `ravel(s)` on unmarked `[s ...]`
	badUnmarked := `step1(a[p ...]) = a + 1.0
bad_for(x[s ...])
    for p of s with acc = x
        step1{p}(acc)
bad_red(x[s ...]) = min{p of s} step1{p}(x)
bad_ravel(x[s ...]) = ravel(s) + x
`
	anBad1 := Analyze([]SourceFile{{Path: "bad1.tensy", Src: badUnmarked}})
	if len(anBad1.Diags) < 3 {
		t.Fatalf("expected >= 3 errors for unmarked axis tuple uses, got: %v", anBad1.Diags)
	}

	// 3. Invalid: bare `s` as coordinate without explicit `ravel(s)`
	badImplicitRavel := `bad_bare(x[(s) ...]) = s + x
`
	anBad2 := Analyze([]SourceFile{{Path: "bad2.tensy", Src: badImplicitRavel}})
	if len(anBad2.Diags) == 0 {
		t.Fatalf("expected error for bare axis-tuple coordinate without ravel(s)")
	}
}

func TestIndexFirstModelAndDomainSafety(t *testing.T) {
	// 1. Numeric lengths, fn-scoped domains, inline `x[pos : Seq]`,
	//    `&a` bounded index (statically proven in-bounds), chained comparisons, and `for`/`scan` over index.
	okSrc := `j = 3
l = 4
a : int
m : int

gather_act(q[m a], ac : [m]&a) -> [m]float
    q[a = ac]

fn_scoped(x[pos : Seq], k[u]) -> [pos]float
    r = (u - 1) // 2
    o = pos
    for pos. sum{u} (x[pos = pos + u - r] if 0 <= pos + u - r < |pos| else 0) * k

loop_ok(x0[j]) -> [j]float
    for l with x = x0
        x * 0.9
`
	anOK := Analyze([]SourceFile{{Path: "ok_ix.tensy", Src: okSrc}})
	if len(anOK.Diags) > 0 {
		t.Fatalf("unexpected diags: %v", anOK.Diags)
	}
	sizes := anOK.DomainSizesByFile["ok_ix.tensy"]
	if sizes["j"] != 3 || sizes["l"] != 4 {
		t.Fatalf("unexpected sizes: %+v", sizes)
	}
	if len(anOK.ProvenInBounds) == 0 {
		t.Fatalf("expected &a gather q[a = ac] to be statically proven in-bounds")
	}

	// A float tensor cannot supply lengths.
	badTo := `i : int
f(x[i])
    i' = x
    for i'. x[i = i']
`
	anBadTo := Analyze([]SourceFile{{Path: "bad_to.tensy", Src: badTo}})
	if len(anBadTo.Diags) == 0 {
		t.Fatalf("expected error for float lengths")
	}

	// 3. Domain equality check: indexing a Height axis with a Width index is rejected!
	badDom := `type Height int
type Width int
h : Height
w : Width
bad_idx(x[h]) = for w. x[h = w]
`
	anBadDom := Analyze([]SourceFile{{Path: "bad_dom.tensy", Src: badDom}})
	if len(anBadDom.Diags) == 0 {
		t.Fatalf("expected domain mismatch error for x[h = w]")
	}

	// 4. Domain equality check on function call with `&a` parameter!
	badCall := `type Height int
type Width int
h : Height
w : Width
pick(x[h], idx : &h) = x[h = idx]
caller(x[h], bad_i : &w) = pick(x, bad_i)
`
	anBadCall := Analyze([]SourceFile{{Path: "bad_call.tensy", Src: badCall}})
	if len(anBadCall.Diags) == 0 {
		t.Fatalf("expected domain mismatch error passing &w to &h")
	}
}

func TestDomainDoesNotProveBounds(t *testing.T) {
	an := Analyze([]SourceFile{{Path: "extent.tensy", Src: `type Step int
s t : Step
g(x[t]) = for s. x[t=s]
`}})
	if len(an.Diags) != 0 || len(an.ProvenInBounds) != 0 {
		t.Fatalf("unrelated extents: diagnostics %v, proofs %v", an.Diags, an.ProvenInBounds)
	}
}

func TestNestedExtentSubstitution(t *testing.T) {
	an := Analyze([]SourceFile{{Path: "nested.tensy", Src: `b : [a]int
c : [a b]int
select(x[a b c], pick : [s]&a)
    y = x[a=pick]{j=b k=c}
    original = c
    k
`}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	fn := an.Funcs["select"]
	if got := fn.LocalShapes["original"].Format(); got != "[a b]int" {
		t.Errorf("original extent changed to %s", got)
	}
	if got := fn.ReturnShape.Format(); got != "[s j]int" {
		t.Errorf("substituted extent has type %s", got)
	}
}

func TestLocalReads(t *testing.T) {
	an := Analyze([]SourceFile{{Path: "rows.tensy", Src: `i : [b]int
adjust(x : float, k : int, n : int) = x + n - k
step(x[b i]) = for i. adjust(x, i, |i|)
`}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	for expr, local := range an.ExprShapes {
		if expr.GetSpan().Line != 3 {
			continue
		}
		if _, ok := expr.(*syntax.SizeExpr); ok {
			if local.Format() != "int" || an.VectorShape(expr).Format() != "[b]int" || an.Funcs["step"].ReturnShape.Format() != "[b i]float" {
				t.Fatalf("unexpected local, vector or result shape: %v %v %v", local, an.VectorShape(expr), an.Funcs["step"].ReturnShape)
			}
			return
		}
	}
	t.Fatal("missing length expression")
}
