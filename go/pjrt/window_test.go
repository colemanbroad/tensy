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
		{body: "max{k} for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else -inf"},
		{body: "max{k} for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else 0.5"},
		{body: "min{k} for p < x.p, k < 3: x[p=T] if x.p > T and not T < 0 else inf"},
		{body: "max{k} for p < x.p, k < 3: x[p=T]", gathers: 1}, // repeats the edges
		{body: "mean{k} for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else 0"},
		{body: "sum{k} for p < x.p, k < 3: x[p=T] if 2 ≤ T < 5 else 0"},
		{body: "sum{k} for p < x.p, k < 3: x[p=T] * (0 ≤ T < x.p)", gathers: 1},
		{body: "sum{k} (for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else 0)^2"},
		{body: "max{k} (2 * exp(-(for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else inf)) + 1)"},
		{body: "x if any{k} ((for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else 0) > 0.3) else 0"},
		{body: "x * max{p k} for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else -inf"},
		{body: "max{k l} for p < x.p, b < x.b, k < 3, l < 3: x[p=T b=b + l - 1] if 0 ≤ T < x.p and 0 ≤ b + l - 1 < x.b else -inf"},
		{body: "max{k l} for b < x.b, l < 3: (for p < x.p, k < 3: x[p=T] if 0 ≤ T < x.p else -inf)[b=b + l - 1] if 0 ≤ b + l - 1 < x.b else -inf"},
	} {
		for _, at := range []string{"p + k - 1", "p + 2 * k - 3", "p - k + 1", "x.p - p + k - 2"} {
			program := func(at string) *Program {
				src := "f(x[p b], w[p b], z : [k]int)\n    y = " + strings.ReplaceAll(c.body, "T", "("+at+")") + "\n    sum{p b} w * y\n"
				return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: "x", Dims: map[string]int64{"p": 9, "b": 4, "k": 3}})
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

// Convolutions written in different ways. They must compile to one, and agree
// with the same program after adding zeros from an input to T, which hides it.
func TestConvolutions(t *testing.T) {
	for _, body := range []string{
		"(for p < x.p, u < 3: x[p=T] if 0 ≤ T < x.p else 0) *{u c} w",
		"(for u < 3, p < x.p: x[p=T] if x.p > T and not T < 0 else 0) *{u c} w",
		"for p < x.p, b d: sum{u c} for u: (x[p=T] * w if 0 ≤ T < x.p else 0)",
		"for p < x.p, b d: sum{u c} for u: x[p=T] * w * (0 ≤ T < x.p)",
		"for p < x.p, b d: sum{u c} for u: x[p=T] * w * (0 ≤ T < x.p) * (u ≠ 1) * m",
		"(for p < x.p, u < 3: x[p=T] if 0 ≤ T < x.p else 1) *{u c} w",
		"(for p < x.p, u < 3: x[p=T] if 2 ≤ T < x.p - 1 else 0) *{u c} w",
		"(for p < x.p, u < 3: x[p=T]) *{u c} w",
		"exp(for p < x.p, u < 3: x[p=T] if 0 ≤ T < x.p else -inf) *{u c} w",
		"for p < x.p, b d: sum{u c} for u: (x[p=T] if 0 ≤ T < x.p else 0) * w[c=0]",
		"for p < x.p, b < x.b, d: sum{u c} for u: (x[p=T b=1 - b] if 0 ≤ T < x.p else 0) * w",
		"for p < x.p, b d: sum{u c} for u: (x[p=T c=1] if 0 ≤ T < x.p else 0) * w",
		"for p < x.p, b d: sum{u c} for u: (x[p=T] * m[p=T] * w if 0 ≤ T < x.p else 0)",
		"for p < x.p: ((for q < 5, u < 3: x[p=2 * q + T] if 0 ≤ 2 * q + T < x.p else 0) *{u c} w)[q=p // 2]",
	} {
		for _, at := range []string{"p + u - 1", "p + 2 * u - 3", "p - u + 1", "x.p - p + u - 2"} {
			if strings.Contains(body, "for q") {
				at = strings.ReplaceAll(strings.ReplaceAll(at, "x.p", "5"), "p", "q") // with a step of 3
			}
			program := func(at, grad string) *Program {
				src := "f(x[p c b], w[u c d], m[MASK], y[p d b], z : [u]int)\n    y' = " + strings.ReplaceAll(body, "T", "("+at+")") + "\n    sum{p d b} y * y'\n"
				mask := "p b"
				if !strings.Contains(body, "m[") {
					mask = "u c"
				}
				return compiled(t, load(t, "", strings.Replace(src, "MASK", mask, 1)), "f", compile.Options{Float: "f64", Grad: grad, Dims: map[string]int64{"p": 9, "u": 3, "c": 2, "d": 3, "b": 2}})
			}
			for _, grad := range []string{"", "x", "w"} {
				p, hidden := program(at, grad), program(at+" + z", grad)
				in := random(p, nil, map[string][]float64{"z": {0, 0, 0}})
				got, want := run(t, p, in), run(t, hidden, in)
				for i := range got {
					if !near(got[i], want[i]) {
						t.Errorf("%s with T = %s: output %d of the gradient for %q\n  gives %v\n  want  %v", body, at, i, grad, got[i], want[i])
					}
				}
				if n := strings.Count(p.MLIR, "stablehlo.convolution"); grad == "" && n != 1 {
					t.Errorf("%s with T = %s is %d convolutions\n%s", body, at, n, p.MLIR)
				}
				if strings.Contains(hidden.MLIR, "stablehlo.convolution") {
					t.Errorf("%s: the reference is a convolution too", body)
				}
			}
		}
	}
}

// Convolutions with short kernels and many channels, which a CPU does faster as
// products of matrices, at least in the backward pass. They must agree with the
// same program after adding zeros from an input to T, which hides them.
func TestProducts(t *testing.T) {
	const line = "(for p < x.p, u < 3: x[p=T] if 0 ≤ T < x.p else 0) *{u c} w[v=0]"
	const image = "(for p < x.p, q < x.q, u < 3, v < 3: x[p=T q=q + v - 1] if 0 ≤ T < x.p and 0 ≤ q + v - 1 < x.q else 0) *{u v c} w"
	for _, c := range []struct {
		body        string
		c, d, convs int64 // convs counts those in the loss and one gradient
	}{
		{line, 48, 16, 0},
		{line, 16, 16, 1},
		{line, 16, 3, 2},
		{image, 48, 16, 1},
		{image, 3, 16, 2},
	} {
		for _, at := range []string{"p + u - 1", "p + 2 * u - 3", "p - u + 1", "p + u", "p + u - 2"} {
			for _, grad := range []string{"x", "w"} {
				program := func(at string) *Program {
					src := "f(x[p q c], w[u v c d], y[p q d], z : [u]int)\n    r = " + strings.ReplaceAll(c.body, "T", "("+at+")") + "\n    sum{p q d} y * r^2\n"
					return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: grad, Dims: map[string]int64{"p": 6, "q": 4, "u": 3, "v": 3, "c": c.c, "d": c.d}})
				}
				p, hidden := program(at), program(at+" + z")
				in := random(p, nil, map[string][]float64{"z": {0, 0, 0}})
				got, want := run(t, p, in), run(t, hidden, in)
				for i := range got {
					if !near(got[i], want[i]) {
						t.Errorf("%s with T = %s, %d → %d channels: output %d of the gradient for %s is wrong", c.body, at, c.c, c.d, i, grad)
					}
				}
				if n := strings.Count(p.MLIR, "stablehlo.convolution"); int64(n) != c.convs {
					t.Errorf("%s with T = %s, %d → %d channels has %d convolutions, not %d", c.body, at, c.c, c.d, n, c.convs)
				}
			}
		}
	}
}

// Blocks of x and y put end to end. They must compile to one concatenation, and
// agree with the program that adds an input 0 to P, which hides it.
func TestJoins(t *testing.T) {
	for _, c := range []struct {
		body    string
		gathers int
	}{
		{body: "x[i=P] if P < x.i else y[j=P - x.i]"},
		{body: "x[i=P] if not x.i ≤ P else y[j=P - x.i]"},
		{body: "y[j=P - x.i] if P ≥ x.i else x[i=P]"},
		{body: "y[j=P] if P < y.j else x[i=P - y.j]"},
		{body: "x[i=x.i - 1 - P] if P < x.i else y[j=P - x.i]"},
		{body: "x[i=tok][i=P] if P < x.i else y[j=P - x.i]", gathers: 1},
		{body: "x[i=P] if P < x.i + 1 else y[j=P - x.i]", gathers: 2},       // repeats the end of x
		{body: "x[i=P] if P < x.i else y[j=P - x.i + 1]", gathers: 2},       // repeats the end of y
		{body: "x[i=P] if 1 ≤ P < x.i else y[j=P - x.i]", gathers: 2},       // starts with y
		{body: "x[i=P] if P < x.i or b == 0 else y[j=P - x.i]", gathers: 2}, // depends on b
	} {
		for _, n := range []int64{1, 3} {
			program := func(at, grad string) *Program {
				src := "f(x[i b], y[j b], w[p b], tok : [i]int, z : int)\n    r = for p < w.p, b: " + strings.ReplaceAll(c.body, "P", at) + "\n    sum{p b} w * r^2\n"
				return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: grad, Dims: map[string]int64{"i": n, "j": 4 - n, "p": 4, "b": 2}})
			}
			if p := program("p", ""); strings.Count(p.MLIR, `stablehlo.gather"`) != c.gathers || strings.Contains(p.MLIR, "stablehlo.concatenate") != (c.gathers < 2) {
				t.Errorf("%s with x.i = %d is not joined as it should be\n%s", c.body, n, p.MLIR)
			}
			for _, grad := range []string{"x", "y"} {
				p, hidden := program("p", grad), program("(p + z)", grad)
				in := random(p, nil, map[string][]float64{"tok": []float64{0, 2, 0}[:n], "z": {0}})
				got, want := run(t, p, in), run(t, hidden, in)
				if !near(got[0], want[0]) || !near(got[1], want[1]) {
					t.Errorf("%s with x.i = %d, gradient for %s\n  gives %v\n  want  %v", c.body, n, grad, got, want)
				}
				if strings.Contains(hidden.MLIR, "stablehlo.concatenate") {
					t.Errorf("%s: the reference is joined too", c.body)
				}
			}
		}
	}
}

// Sums and maxima per node v of edges e, whose node is on one side of V. They
// must compile to one scatter, and agree with the program that multiplies v by
// an input 1, which hides it. Some edges point outside the nodes.
func TestScatters(t *testing.T) {
	for _, body := range []string{
		"for v < y.v: sum{e} x * (to == V)",
		"for v < y.v: sum{e} (V == to) * x",
		"for v < y.v: sum{e} (x if to == V else 0)",
		"for v < y.v: sum{e} (x if not to ≠ V and on else 0)",
		"for v < y.v: sum{e} x * (to == V and on)",
		"for v < y.v: sum{e} x * (on and x > 0 and to == V)",
		"for v < y.v: sum{e} x * (to - V == 0)",
		"for v < y.v: sum{e} x * (to == V + 1)",
		"for v < y.v: sum{e} x * (y.v - 1 - V == to)",
		"for v < y.v: sum{e} for e: x * (e // 3 - V == 1 - e % 2)",
		"for v < y.v: sum{e} exp(x if to == V and on else -inf)",
		"for v < y.v: x[e=0] * sum{e} (to == V)",
		"for v < y.v: max{e} (x if to == V else -inf)",
		"for v < y.v: max{e} (x if on and to == V - 1 else -inf)",
		"for v < y.v: min{e} (x if to == V and on and x > 0 else inf)",
		"for v < y.v: 1.0 + x[e=1] if any{e} (to == V and on) else x[e=0]",
	} {
		program := func(v, grad string) *Program {
			src := "f(x[e m], to : [e]int, on : [e]bool, y[v m], one : int)\n    r = " + strings.ReplaceAll(body, "V", v) + "\n    sum{v m} y * (r if -inf < r < inf else 0)\n"
			return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: grad, Dims: map[string]int64{"e": 12, "m": 2, "v": 5}})
		}
		given := map[string][]float64{"to": {0, 1, 4, 3, -1, 7, 1, 1, 5, 0, 3, 4}, "on": {1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1}, "one": {1}}
		p, hidden := program("v", ""), program("(v * one)", "")
		if n := strings.Count(p.MLIR, `stablehlo.scatter"`); n != 1 || strings.Contains(p.MLIR, "tensor<12x5") || strings.Contains(p.MLIR, "tensor<5x12") {
			t.Errorf("%s has %d scatters\n%s", body, n, p.MLIR)
		}
		if strings.Contains(hidden.MLIR, `stablehlo.scatter"`) {
			t.Errorf("%s: the reference is a scatter too", body)
		}
		p, hidden = program("v", "x"), program("(v * one)", "x")
		in := random(p, nil, given)
		got, want := run(t, p, in), run(t, hidden, in)
		if !near(got[0], want[0]) || !near(got[1], want[1]) {
			t.Errorf("%s\n  gives %v\n  want  %v", body, got, want)
		}
	}
}
