package schedule

import (
	"strings"
	"testing"
)

func TestParseAndQuerySchedule(t *testing.T) {
	src := `# Example Tensy schedule
*:             separable auto
gpttrain/xl:   recompute
out:           layout z h w
Batch:         shard gpu; tile 128
`
	sc, err := Parse(src)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if remat, ok := sc.RematFor("gpttrain/xl"); !ok || !remat {
		t.Fatalf("expected recompute=true for gpttrain/xl, got %v %v", remat, ok)
	}
	if lay := sc.OutputLayout("out"); strings.Join(lay, " ") != "z h w" {
		t.Fatalf("expected layout z h w, got %v", lay)
	}
	if !sc.SeparableEnabled() {
		t.Fatalf("expected separable enabled")
	}
	// Format must round-trip cleanly!
	dump := sc.Format()
	sc2, err := Parse(dump)
	if err != nil || sc2.Format() != dump {
		t.Fatalf("Format did not round-trip cleanly:\n%s\nerr=%v", dump, err)
	}
}

func TestParseRejectsUnknownDirective(t *testing.T) {
	if _, err := Parse("out: bogus_knob 123\n"); err == nil {
		t.Fatalf("expected error for unknown directive")
	}
}
