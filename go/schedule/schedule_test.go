package schedule

import (
	"strings"
	"testing"
)

func TestSchedule(t *testing.T) {
	s, err := Parse("# comment\ngpttrain/xl: recompute\nout: layout z h w; save\n**: layout a\n")
	if err != nil {
		t.Fatal(err)
	}
	r := s.Resolver()
	for indices, want := range map[string]Decision{"h w z": {"z h w", 3}, "a": {"a", 4}, "h w": {}} {
		if got := r.Layout("out", strings.Fields(indices)); got != want {
			t.Errorf("the layout of [%s] is %v, not %v", indices, got, want)
		}
	}
	hint := func(path string) string { return ". Not " + path }
	if err := r.Check(hint); err == nil || !strings.Contains(err.Error(), `line 2: "gpttrain/xl" matched no loop, or no output with these indices. Not gpttrain/xl`) {
		t.Errorf("an unused rule gives %v", err)
	}
	again, err := Parse(s.Format())
	if err != nil || again.Format() != s.Format() {
		t.Errorf("%v\n%s", err, s.Format())
	}
	if _, err := Parse("out: tile 128\n"); err == nil {
		t.Error("an unknown directive was accepted")
	}
}

// A loop follows the innermost scope around it that has a rule.
func TestBackward(t *testing.T) {
	s, err := Parse("*: recompute\ngpt2: save\ngpt2/x: recompute\nnet/(a|b): save\n")
	if err != nil {
		t.Fatal(err)
	}
	r := s.Resolver()
	for path, want := range map[string]Decision{
		"train":              {"recompute", 1},
		"train/g/loss/x":     {"recompute", 1},
		"train/gpt2/y/f":     {"save", 2},
		"train/gpt2/x/block": {"recompute", 3},
		"net/b/x":            {"save", 4},
	} {
		if got := r.Backward(strings.Split(path, "/")); got != want {
			t.Errorf("%s gives %v, want %v", path, got, want)
		}
	}
	if err := r.Check(nil); err != nil {
		t.Error(err)
	}
	if got := (*Schedule)(nil).Resolver().Backward([]string{"f"}); got != (Decision{}) {
		t.Errorf("no schedule gives %v", got)
	}
}
