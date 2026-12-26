package pjrt

import (
	"strings"
	"testing"

	"tensy/compile"
)

// Reductions over windows of x, reading positions T. They must compile without
// writing the windows out, and agree with the same program after adding zeros
// from an input to T, which hides that it is a window.
func TestWindows(t *testing.T) {
	for _, c := range []struct {
		body    string
		gathers int // reads of the padded signal, which are not windows
	}{
		{body: "max{k} for p k. x[p=T] if 0 ≤ T < |p| else -inf"},
		{body: "max{k} for p k. x[p=T] if 0 ≤ T < |p| else 0.5"},
		{body: "min{k} for p k. x[p=T] if |p| > T and not T < 0 else inf"},
		{body: "max{k} for p k. x[p=T]", gathers: 1}, // repeats the edges
		{body: "mean{k} for p k. x[p=T] if 0 ≤ T < |p| else 0"},
		{body: "sum{k} for p k. x[p=T] if 2 ≤ T < 5 else 0"},
		{body: "sum{k} for p k. x[p=T] * (0 ≤ T < |p|)", gathers: 1},
		{body: "sum{k} (for p k. x[p=T] if 0 ≤ T < |p| else 0)^2"},
		{body: "max{k} (2 * exp(-(for p k. x[p=T] if 0 ≤ T < |p| else inf)) + 1)"},
		{body: "x if any{k} ((for p k. x[p=T] if 0 ≤ T < |p| else 0) > 0.3) else 0"},
		{body: "x * max{p k} for p k. x[p=T] if 0 ≤ T < |p| else -inf"},
		{body: "max{k l} for p b k l. x[p=T b=b + l - 1] if 0 ≤ T < |p| and 0 ≤ b + l - 1 < |b| else -inf"},
		{body: "max{k l} for b l. (for p k. x[p=T] if 0 ≤ T < |p| else -inf)[b=b + l - 1] if 0 ≤ b + l - 1 < |b| else -inf"},
	} {
		for _, at := range []string{"p + k - 1", "p + 2 * k - 3", "p - k + 1", "|p| - p + k - 2"} {
			program := func(at string) *Program {
				src := "|k| = 3\n|l| = 3\nf(x[p b], w[p b], z : [k]int)\n    y = " + strings.ReplaceAll(c.body, "T", "("+at+")") + "\n    sum{p b} w * y\n"
				return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: "x", Dims: map[string]int64{"p": 9, "b": 4}})
			}
			p, hidden := program(at), program(at+" + z")
			in := random(p, nil, map[string][]float64{"z": {0, 0, 0}})
			got, want := run(t, p, in), run(t, hidden, in)
			if !near(got[0], want[0]) || !near(got[1], want[1]) {
				t.Errorf("%s with T = %s\n  gives %v\n  want  %v", c.body, at, got, want)
			}
			if n := strings.Count(p.MLIR, `stablehlo.gather"`); n > c.gathers || !strings.Contains(p.MLIR, "reduce_window") {
				t.Errorf("%s with T = %s writes out its windows (%d gathers)\n%s", c.body, at, n, p.MLIR)
			}
			if !strings.Contains(hidden.MLIR, `stablehlo.gather"`) {
				t.Errorf("%s: the reference is a window too", c.body)
			}
		}
	}
}
