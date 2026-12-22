package syntax

import (
	"os"
	"path/filepath"
	"testing"
)

func TestParseAllExamples(t *testing.T) {
	paths, err := filepath.Glob("../../examples/*.tensy")
	if err != nil {
		t.Fatal(err)
	}
	if len(paths) < 7 {
		t.Fatalf("expected >= 7 example files, got %d", len(paths))
	}
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		prog, errs := Parse(string(data), p)
		if len(errs) > 0 {
			t.Errorf("%s: parse errors: %v", p, errs)
		}
		if len(prog.Stmts) == 0 {
			t.Errorf("%s: empty program", p)
		}
	}
}

func TestParseUnifiedConstructs(t *testing.T) {
	src := `y1 = dconv{p=o}(x, k)
y2 = concat{p=e q=d -> r}(s, t)
f1 = x{tok=ravel(gz gy gx)}
log ls = log(x) if s % 100 == 0
f(x[i ...]) -> [i ...]float
    x + 1
`
	prog, errs := Parse(src, "test.tensy")
	if len(errs) > 0 {
		t.Fatalf("unexpected parse errors: %v", errs)
	}
	if len(prog.Stmts) != 5 {
		t.Fatalf("expected 5 stmts, got %d", len(prog.Stmts))
	}
	if _, ok := prog.Stmts[3].(*LogStmt); !ok {
		t.Fatalf("expected LogStmt, got %T", prog.Stmts[3])
	}
	if _, ok := prog.Stmts[4].(*FuncDef); !ok {
		t.Fatalf("expected FuncDef, got %T", prog.Stmts[4])
	}
}
