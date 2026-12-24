package format

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"tensy/check"
	"tensy/syntax"
)

func TestFormatCanonicalAndIdempotent(t *testing.T) {
	in := "b : int\n" +
		"n n' : int\n\n\n" +
		"type DemoW\n" +
		"    w: [n]float # weight\n" +
		"    bias: [n]float # bias\n\n" +
		"f(x[b n]) -> [b n]float\n" +
		"    a = sin(x) + 1 # first (keep sin/min intact!)\n" +
		"    longname = a * 2 # second\n" +
		"    longname if 0 <= n <= 4 and n >= 0 and n != 2 else 0\n"

	got := Source(in)
	// Must autoconvert ASCII operators to Unicode by default (keeping `over` intact)
	for _, want := range []string{"b : int", "n n' : int", "→ [b n]float", "n ≤ 4", "n ≥ 0", "n ≠ 2"} {
		if !strings.Contains(got, want) {
			t.Fatalf("expected %q in formatted output:\n%s", want, got)
		}
	}
	// Must NOT corrupt `sin(` into `s∈(`
	if !strings.Contains(got, "sin(x)") {
		t.Fatalf("corrupted identifier containing 'in':\n%s", got)
	}
	// Must align '=' and ':'
	if !strings.Contains(got, "    w    : [n]float") || !strings.Contains(got, "    bias : [n]float") {
		t.Fatalf("expected aligned struct fields:\n%s", got)
	}
	if !strings.Contains(got, "    a        = sin(x) + 1") || !strings.Contains(got, "    longname = a * 2") {
		t.Fatalf("expected aligned bindings:\n%s", got)
	}
	// Must be strictly idempotent
	if got2 := Source(got); got2 != got {
		t.Fatalf("formatter is not idempotent!\n--- pass 1 ---\n%s\n--- pass 2 ---\n%s", got, got2)
	}
	// Formatted code must still parse cleanly
	if _, errs := syntax.Parse(got, "test.tensy"); len(errs) > 0 {
		t.Fatalf("formatted code failed to parse: %v\n%s", errs, got)
	}
	// ASCII opt-out mode must also round-trip cleanly
	ascii := SourceASCII(got)
	if !strings.Contains(ascii, "b : int") || !strings.Contains(ascii, "-> [b n]float") || !strings.Contains(ascii, "n <= 4") {
		t.Fatalf("SourceASCII failed:\n%s", ascii)
	}
}

func TestFormatAllExamplesIdempotentAndCleanCheck(t *testing.T) {
	paths, err := filepath.Glob("../../examples/*.tensy")
	if err != nil || len(paths) == 0 {
		t.Fatalf("glob examples: %v", err)
	}
	var allFiles []check.SourceFile
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		fmt1 := Source(string(b))
		fmt2 := Source(fmt1)
		if fmt1 != fmt2 {
			t.Fatalf("%s: Source() is not idempotent", p)
		}
		if _, errs := syntax.Parse(fmt1, p); len(errs) > 0 {
			t.Fatalf("%s: formatted output has parse errors: %v", p, errs)
		}
		allFiles = append(allFiles, check.SourceFile{Path: filepath.Base(p), Src: fmt1})
	}
	an := check.Analyze(allFiles)
	for _, d := range an.Diags {
		if d.Severity == "error" {
			t.Fatalf("formatted examples workspace has check error: %s", d.String())
		}
	}
}

func TestLintNaming(t *testing.T) {
	bad := "X over batch\ntype smallW\n    W : [X]float\nBadFn(P[X])\n    Y = P\n    Y\n"
	ws := Lint("bad.tensy", bad)
	if len(ws) < 5 {
		t.Fatalf("expected >= 5 naming lint warnings, got %d: %v", len(ws), ws)
	}
	good := "x : int\ntype GoodW\n    w : [x]float\ngood_fn(p[x])\n    y = p\n    y\n"
	if ws2 := Lint("good.tensy", good); len(ws2) != 0 {
		t.Fatalf("expected 0 warnings on clean code, got %v", ws2)
	}
}

func TestStatementTuples(t *testing.T) {
	in := `pair(x, y) = (x, y)
f(x[i], y)
    (a, b) = pair(x, y)
    (a, b) = (b, a)
    (|i|, g((a, b)), (a, b) if y else (b, a),)  # result
`
	want := `pair(x, y) = x, y
f(x[i], y)
    a, b = pair(x, y)
    a, b = b, a
    i, g((a, b)), (a, b) if y else (b, a)  # result
`
	if got := Source(in); got != want || Source(got) != got {
		t.Fatalf("unexpected tuple formatting:\n%s", got)
	}
}

func TestLexicalSizeBars(t *testing.T) {
	in := `f(x[i j], k)
    assert |i| ≥ 0  # |i|
    a = for i. sum{j} (|i| + |j| + i + j)
    b = for q in i. q / |i|
    c = (sum{i} x) / |i|
    d = |j| if |j| < k else k
    y[i] = i / |i| + |j|
    x *|j|

g(x) = x / |n|
`
	want := `f(x[i j], k)
    assert i ≥ 0  # |i|
    a    = for i. sum{j} (|i| + |j| + i + j)
    b    = for q in i. q / i
    c    = (sum{i} x) / i
    d    = j if j < k else k
    y[i] = i / |i| + j
    x * j

g(x) = x / n
`
	if got := Source(in); got != want || Source(got) != got {
		t.Fatalf("unexpected output:\n%s", got)
	}
}
