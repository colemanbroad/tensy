package schedule

import "testing"

func TestSchedule(t *testing.T) {
	s, err := Parse("# comment\ngpttrain/xl: recompute\nout: layout z h w; save\n**: layout a\n")
	if err != nil {
		t.Fatal(err)
	}
	if !s.Recompute("gpttrain/xl") || s.Recompute("out") {
		t.Error("recompute applies to gpttrain/xl only")
	}
	if got := s.Layout("out"); got != (Decision{"a", 4}) {
		t.Errorf("the last rule should win, not %v", got)
	}
	again, err := Parse(s.Format())
	if err != nil || again.Format() != s.Format() {
		t.Errorf("%v\n%s", err, s.Format())
	}
	if _, err := Parse("out: tile 128\n"); err == nil {
		t.Error("an unknown directive was accepted")
	}
}
