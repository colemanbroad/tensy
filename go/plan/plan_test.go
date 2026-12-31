package plan

import (
	"strings"
	"testing"
)

func parse(t *testing.T, text string) Plan {
	p, errs := Parse("a.plan", text)
	if len(errs) > 0 {
		t.Fatal(errs[0])
	}
	return p
}

// Every wrong line is reported at its place, and the others still count.
func TestParse(t *testing.T) {
	p, errs := Parse("a.plan", "# comment\nα/x:  bf16 ; tile 8; log  # more\n\nx\n  y[s=::2]: log; f32\ny[s=1: log\ny[s=::0]: log\nz: log a b;\nz: f32 log\nz:\na b: log\n*: storage tf32\n*: compute f16\nout: layout\r\n")
	want := `a.plan:2:14: there is no setting 'tile'
a.plan:4:1: a line needs a path and a setting
a.plan:5:18: only log and plot can pick entries of an index, not f32
a.plan:6:1: a line needs a path and a setting
a.plan:7:1: write a position as i=0 or a slice as i=::10, not "s=::0"
a.plan:8:4: log takes at most one function
a.plan:9:4: f32 stands alone. Put ; before the next setting
a.plan:10:1: 'z' has no setting, such as log
a.plan:11:1: 'a b' is not a path such as f/x
a.plan:12:4: storage needs one of bf16, f32, f64
a.plan:13:4: compute needs one of bf16, f32, f64, tf32
a.plan:14:6: layout needs the indices in order`
	lines := strings.Split(want, "\n")
	if len(errs) != len(lines) {
		t.Fatalf("%d errors, not %d: %v", len(errs), len(lines), errs)
	}
	for i, err := range errs {
		if !strings.HasPrefix(err.Error(), lines[i]) {
			t.Errorf("%s\nand not\n%s", err, lines[i])
		}
	}
	if got := p.String(); got != "α/x: bf16\nα/x: log\ny:   log\n" {
		t.Errorf("the good lines are\n%s", got)
	}
	if _, err := Log("f/x[s=]"); err == nil || !strings.HasPrefix(err.Error(), "probe f/x[s=]: write a position") {
		t.Errorf("a path from a flag gives %v", err)
	}
}

func TestLayout(t *testing.T) {
	r := parse(t, "out: layout z h w; layout h w z\n**: layout a\n").Resolver()
	for indices, want := range map[string]string{"h w z": "h w z", "a": "a", "h w": ""} {
		if got := strings.Join(r.Layout("out", strings.Fields(indices)), " "); got != want {
			t.Errorf("the layout of [%s] is %q, not %q", indices, got, want)
		}
	}
}

// A loop follows the innermost scope around it that has a rule.
func TestLoop(t *testing.T) {
	r := parse(t, "*: recompute\ngpt2: save\ngpt2/x: recompute\nnet/(a|b): save\nnet: bf16\ntypo: save\n").Resolver()
	for path, want := range map[string]string{
		"train":              "recompute",
		"train/g/loss/x":     "recompute",
		"train/gpt2/y/f":     "save",
		"train/gpt2/x/block": "recompute",
		"net/b/x":            "save",
	} {
		if got := r.Loop(strings.Split(path, "/")); got != want {
			t.Errorf("%s gives %q, want %q", path, got, want)
		}
	}
	// A rule counts as used only if its own setting was.
	errs := r.Unused(func(path string) string { return ". Not " + path })
	if len(errs) != 2 || errs[0].Error() != "a.plan:5:1: 'net' matches no function or variable. Not net" || errs[1].Error() != "a.plan:6:1: 'typo' matches no loop. Not typo" {
		t.Errorf("unused: %v", errs)
	}
	if got := Plan(nil).Resolver().Loop([]string{"f"}); got != "" {
		t.Errorf("no plan gives %q", got)
	}
}

// Scopes inherit formats, and the last rule that matches decides each of them.
func TestMode(t *testing.T) {
	r := parse(t, "*: f64; compute tf32\nf: storage bf16\nf/x: compute f64\nf/**/z: accumulate bf16").Resolver()
	outer := r.Mode([]string{"main"}, Uniform("f32"))
	if want := (Mode{"f64", "f32", "f64", "tf32"}); outer != want {
		t.Errorf("* gives %v, want %v", outer, want)
	}
	for path, want := range map[string]Mode{
		"main/g":     outer,
		"main/f":     {"bf16", "f32", "f64", "tf32"},
		"main/f/x":   {"f64", "f64", "f64", ""},
		"main/f/z":   {"f64", "f32", "bf16", "tf32"},
		"main/f/y/z": {"f64", "f32", "bf16", "tf32"},
	} {
		if got := r.Mode(strings.Split(path, "/"), outer); got != want {
			t.Errorf("%s has %v, want %v", path, got, want)
		}
	}
}

func TestPlotRules(t *testing.T) {
	p := parse(t, "out: plot col=h y=q x=k\nmha/a[b=0]: log; plot col=h y=q x=k\ng/loss[step=::10]: log; plot x=step")
	if len(p) != 5 || p[0].View["col"] != "h" || p[0].View["y"] != "q" || p[0].View["x"] != "k" {
		t.Fatalf("unexpected parsed plot rules: %+v", p)
	}
	if !p[0].IsResult() || p[2].IsResult() {
		t.Fatalf("IsResult wrong: p[0]=%v p[2]=%v", p[0].IsResult(), p[2].IsResult())
	}
	r := parse(t, "out: plot x=main/lr hue=c").Resolver()
	for path, want := range map[string]bool{"main/lr": true, "main/net/main/lr": true, "net/lr": false, "main/c": true, "main/d": false} {
		if r.Reads(strings.Split(path, "/")) != want {
			t.Errorf("a plot reads coordinates from %s: %v", path, !want)
		}
	}
	for line, want := range map[string]string{
		"out: plot":                "plot needs role=index pairs",
		"out: plot x":              "write plot roles as role=index",
		"out: plot panel=h x=t":    "unknown plot role 'panel'",
		"out: plot x=a x=b":        "plot role 'x' is given twice",
		"out: plot x=a y=a":        "index 'a' cannot be both 'x' and 'y'",
		"out: plot hue=c":          "plot needs either x=... or xy=...",
		"out: plot xy=d x=t":       "plot cannot combine xy with x or y",
		"out: plot rgb=c x=t":      "plot role 'rgb' needs both x and y",
		"out: plot x=t y=q band=s": "plot role 'band' is for 1D curves",
		"out: plot x=t y=q hue=s":  "plot role 'hue' is for curves and points, not for images",
		"out: plot x=t point=s":    "plot role 'point' needs xy",
		"out[t=::2]: plot x=t":     "the plot of a result shows all of it",
	} {
		_, errs := Parse("a.plan", line)
		if len(errs) == 0 || !strings.Contains(errs[0].Msg, want) {
			t.Errorf("%q gives %v, want %q", line, errs, want)
		}
	}
}
