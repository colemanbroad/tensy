package diagram

import (
	"os"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/syntax"
)

func TestDiagram(t *testing.T) {
	var files []*syntax.File
	for _, n := range []string{"stdlib", "gpt2", "gmm", "components"} {
		src, err := os.ReadFile("../../examples/" + n + ".tensy")
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, syntax.Parse(n, string(src)))
	}
	report := compile.Check(files)
	g, err := Build(files, report, "gptattn")
	if err != nil {
		t.Fatal(err)
	}
	for text, want := range map[string]string{g.ASCII(): "══ [*h pos *c ...]", g.Mermaid(): `==>|"pos *dim ..."|`, g.DOT(): `digraph "gptattn"`} {
		if !strings.Contains(text, want) {
			t.Errorf("no %s in:\n%s", want, text)
		}
	}
	for _, f := range files {
		for _, fn := range f.Funcs {
			g, err := Build(files, report, fn.ID)
			if err != nil || strings.Contains(g.ASCII(), "?") {
				t.Errorf("%s: %v\n%s", fn.ID, err, g.ASCII())
			}
		}
	}
}
