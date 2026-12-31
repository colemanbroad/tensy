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
			program := func(at, grad string) *Program {
				src := "f(x[p b], w[p b], z : [k]int)\n    y = " + strings.ReplaceAll(c.body, "T", "("+at+")") + "\n    sum{p b} w * y\n"
				return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: grad, Dims: map[string]int64{"p": 9, "b": 4, "k": 3}})
			}
			p, hidden := program(at, "x"), program(at+" + z", "x")
			in := random(p, nil, map[string][]float64{"z": {0, 0, 0}})
			got, want := run(t, p, in), run(t, hidden, in)
			if !near(got[0], want[0]) || !near(got[1], want[1]) {
				t.Errorf("%s with T = %s\n  gives %v\n  want  %v", c.body, at, got, want)
			}
			if n := strings.Count(program(at, "").MLIR, `stablehlo.gather"`); n > c.gathers || !strings.Contains(p.MLIR, "reduce_window") {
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

// The gradient of a copy reads what each entry went to, along one axis after the other, if the positions are known.
func TestCopies(t *testing.T) {
	for _, c := range []struct {
		body     string // ONE hides a position from the compiler
		scatters int
	}{
		{"for g < 4, w < 6: x[e=ONE * clamp(3 * g + w - 2, 0, x.e - 1)] * (1 + g + 2 * w)", 0},
		{"for m, w < 6, g < 4: x[e=ONE * clamp(3 * g + w - 2, 0, x.e - 1)] * (1 + g + 2 * w)", 0},
		{"for g < 6, w < 4, k < 3, l < 2: x[e=ONE * clamp(2 * g + w - 1, 0, 11) m=clamp(k + l - 1, 0, 1)] * (1 + g + 2 * w + 5 * k)", 0},
		{"for g < 24, k < 4: x[m=ONE * (k // 2) e=g // 2] * (1 + g + 2 * k)", 0},
		{"for g < 12: x[e=ONE * ((g + 5) % x.e)] * (1 + g)", 0},
		{"for g < 12: x[e=ONE * ((g - 5) % x.e)] * (1 + g)", 0},
		{"for g < 12, k < 3: x[e=ONE * ((7 * g) % 12)] * (1 + g + k)", 0},
		{"for g < 12: x[e=ONE * (g if g % 3 > 0 and not g == 4 else 11 - g)] * (1 + g)", 0},
		{"for g < 12: x[e=ONE * g m=g % 2] * (1 + g)", 1},            // both positions depend on g
		{"for g < 12: x[e=ONE * clamp(g - 20, 0, 11)] * (1 + g)", 1}, // all read the same entry
		{"for g < 2: x[e=ONE * (5 * g + g^2)] * (1 + g)", 1},         // most entries are not read
		{"for m, q: x[e=ONE * to] * (1 + q)", 1},
	} {
		program := func(one string) *Program {
			src := "f(x[e m], to[q]&e, one : int)\n    r = " + strings.ReplaceAll(c.body, "ONE", one) + "\n    s = r^2\n    total(s)\ntotal(s[(i)]) = sum{i} s\n"
			return compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Grad: "x", Dims: map[string]int64{"e": 12, "m": 2, "q": 9}})
		}
		known, hidden := program("1"), program("one")
		in := random(known, map[string]int64{"e": 12, "m": 2}, map[string][]float64{"one": {1}})
		if n := strings.Count(known.MLIR, `stablehlo.scatter"`); n != c.scatters || strings.Count(hidden.MLIR, `stablehlo.scatter"`) != 1 {
			t.Errorf("%s has %d scatters, not %d\n%s", c.body, n, c.scatters, known.MLIR)
		}
		if got, want := run(t, known, in), run(t, hidden, in); !near(got[0], want[0]) || !near(got[1], want[1]) {
			t.Errorf("%s\n  gives %v\n  want  %v", c.body, got, want)
		}
	}
	// Sums in 32 bits, though the values have 16.
	for _, to := range []string{"g // 200", "one * (g // 200)"} {
		p := compiled(t, load(t, "", "f(x[e], one : int) = sum{g} for g < 800: x[e="+to+"]\n"), "f", compile.Options{Float: "f32", Grad: "x", Dims: map[string]int64{"e": 4}, Plan: planned(t, "*: storage bf16; compute bf16; accumulate f32")})
		if got := run(t, p, map[string][]float64{"x": {1, 2, 3, 4}, "one": {1}})[1]; !near(got, []float64{200, 200, 200, 200}) {
			t.Errorf("the gradient of x[e=%s] is %v, want 200", to, got)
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
