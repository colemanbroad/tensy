package diagram

import (
	"os"
	"strings"
	"testing"

	"tensy/check"
)

func TestBuildAndRenderDiagrams(t *testing.T) {
	stdBytes, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	gptBytes, err := os.ReadFile("../../examples/gpt2.tensy")
	if err != nil {
		t.Fatal(err)
	}
	an := check.Analyze([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(stdBytes)},
		{Path: "gpt2.tensy", Src: string(gptBytes)},
	})
	if len(an.Diags) > 0 {
		t.Fatalf("check errors: %v", an.Diags)
	}
	g, err := Build(an, "gptattn")
	if err != nil {
		t.Fatal(err)
	}
	mm := g.RenderMermaid()
	if !strings.Contains(mm, "flowchart LR") || !strings.Contains(mm, "*dim") || !strings.Contains(mm, "*{h c}") {
		t.Fatalf("unexpected mermaid output:\n%s", mm)
	}
	dot := g.RenderDOT()
	if !strings.Contains(dot, "digraph gptattn") {
		t.Fatalf("unexpected dot output:\n%s", dot)
	}
	asc := g.RenderASCII()
	if !strings.Contains(asc, "Penrose tensor graph: gptattn") {
		t.Fatalf("unexpected ascii output:\n%s", asc)
	}
}
