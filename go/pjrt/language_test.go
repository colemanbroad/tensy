package pjrt

import (
	"math"
	"slices"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/precision"
	"tensy/schedule"
	"tensy/syntax"
)

func near(a, b []float64) bool {
	return slices.EqualFunc(a, b, func(x, y float64) bool { return x == y || math.Abs(x-y) <= 1e-12*math.Max(1, math.Abs(y)) })
}

// Expressions over x = [1 2 3 0], with answers worked out by hand.
func TestExpressions(t *testing.T) {
	inf := math.Inf(1)
	for body, want := range map[string][]float64{
		"-(1.0 if x > 1 else 0)":                 {0, -1, -1, 0},
		"for i: 2 ^ i":                           {1, 2, 4, 8},
		"(0 - x) % 2":                            {1, 0, 1, 0},
		"x % (0 - 2)":                            {-1, 0, -1, 0},
		"for i: (i - 2) % (0 - 3)":               {-2, -1, 0, -2},
		"for i: (i - 2) // (0 - 2)":              {1, 0, 0, -1},
		"(0.5 - x) // 1":                         {-1, -2, -3, 0},
		"x // 0.75":                              {1, 2, 4, 0},
		"for i: x[i=|i| - 1 - i]":                {0, 3, 2, 1},
		"for i: x[i=i + 2]":                      {3, 0, 0, 0}, // positions are clamped
		"for i: x[i=i - 2]":                      {1, 1, 1, 2},
		"for i: x[i=floor(x / 2)]":               {1, 2, 2, 1},
		"x[i=round(x * 0.9)]":                    {2, 3, 0, 1}, // 0.9 1.8 2.7 0
		"|i|":                                    {4},
		"sum{i} for i: x * i":                    {8},
		"max{i} x":                               {3},
		"min{i} for i: x + i":                    {1},
		"prod{i} (x + 1)":                        {24},
		"argmax{i} x":                            {2},
		"|q| = 0\n    1.0 * max{q} (for q: q)":   {math.MinInt64},
		"|q| = 0\n    max{q} (for q i: x + q)":   {math.Inf(-1), math.Inf(-1), math.Inf(-1), math.Inf(-1)},
		"1.0 * sum{i} (x > 1)":                   {2},
		"argmin{i} x":                            {3},
		"argsort{i} x":                           {3, 0, 1, 2},
		"1.0 if any{i} (x > 2) else 0":           {1},
		"1.0 if all{i} (x > 0) else 0":           {0},
		"x - mean{i} x":                          {-0.5, 0.5, 1.5, -1.5},
		"fold i with a = 0:\n        10 * a + x": {1230},
		"scan i with a = 1:\n        a + x":      {2, 4, 7, 7},
		"fold i' with a = x:\n        a[i=(for i: (i + 1) % |i|)]":    {3, 0, 1, 2},
		"|p| = 2\n    |q| = 2\n    y = x{i → (p q)}\n    sum{q} y":    {3, 3},
		"|p| = 2\n    |q| = 2\n    x{i → (p q)}{(q p) → i}":           {1, 3, 2, 0},
		"|r| = 2\n    sum{i r} (for i r: x * r)":                      {6},
		"m = x if x > 0 else -inf\n    m":                             {1, 2, 3, -inf},
		"x{i[1:3] → i'}":                                              {2, 3},
		"x{i[1:] → j} - x{i[:|i| - 1] → j}":                           {1, 1, -3},
		"(for i j < 3: 10 * i + j){i[2:] j[:2] → a b}":                {20, 21, 30, 31},
		"(for i: i){i[2:] → j}":                                       {2, 3},
		"at = argsort{i} x\n    x[i=at{i[2:] → j}]":                   {2, 3},
		"sum{j} x{i[|i|:] → j}":                                       {0},
		"[j: 1, 2.5, 3 > 2]":                                          {1, 2.5, 1},
		"[j k: [1, 2, 3], [4, 5, 6]][k=1]":                            {2, 5},
		"[j: x, 0, -x][i=1]":                                          {2, 0, -2},
		"[j k: [x, 0], [1, 2 * x]][i=2]":                              {3, 0, 1, 6},
		"for i: [i: 5, 6, 7, 8] + i":                                  {5, 7, 9, 11},
		"sum{i} (x if x > 0 else 1 / 0.0) if any{i} (x < 0) else 5.0": {5},
	} {
		src := "|i'| = 2\nf(x[i])\n    " + body + "\n"
		p := compiled(t, load(t, "", src), "f", compile.Options{Float: "f64", Dims: map[string]int64{"i": 4}})
		if got := run(t, p, map[string][]float64{"x": {1, 2, 3, 0}})[0]; !near(got, want) {
			t.Errorf("%s = %v, want %v", body, got, want)
		}
	}
}

func count(from, to int) []float64 {
	var out []float64
	for i := from; i < to; i++ {
		out = append(out, float64(i))
	}
	return out
}

// Whole functions with answers worked out by hand. ops counts operations that must appear.
func TestPrograms(t *testing.T) {
	type in = map[string][]float64
	for _, c := range []struct {
		name, src, dims, static, grad string
		in                            in
		want                          [][]float64
		ops                           map[string]int
	}{
		{name: "two results keep the declared order", src: "f(x[i j]) → [j i] = x, x * 2\n", dims: "i=2 j=3", in: in{"x": count(0, 6)},
			want: [][]float64{{0, 3, 1, 4, 2, 5}, {0, 6, 2, 8, 4, 10}}},
		{name: "undeclared results follow the parameters", src: "f(x[b i], w[i o]) = w *i x\n", dims: "b=2 i=2 o=3", in: in{"x": {1, 0, 0, 1}, "w": count(0, 6)}, want: [][]float64{count(0, 6)}},
		{name: "reads that repeat positions add up in the gradient", src: "f(x[b h w], row : [b s]&h, col : [b s]&w) = sum{b s} x[h=row w=col]\n", dims: "b=2 h=2 w=3 s=3", grad: "x",
			in:   in{"x": count(0, 12), "row": {0, 1, 0, 1, 1, 1}, "col": {2, 0, 2, 1, 1, 2}},
			want: [][]float64{{38}, {0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 2, 1}}, ops: map[string]int{"scatter": 1}},
		{name: "clamped reads send their gradient to the edge", src: "f(x[i], at : [k]int) = sum{k} for k: (k + 1) * x[i=at]\n", dims: "i=3 k=4", grad: "x",
			in: in{"x": {1, 2, 3}, "at": {-7, 1, 2, 9}}, want: [][]float64{{1 + 4 + 9 + 12}, {1, 2, 7}}},
		{name: "a comparison with an index is a scatter", src: "|v| = 3\nf(val[c s], idx : [b s t]int) → [b t v c] = for b t v c: sum{s} (val if idx == v else 0)\n", dims: "b=2 t=2 s=3 c=2",
			in:   in{"val": {1, 2, 4, 10, 20, 40}, "idx": {0, -1, 0, 2, 1, 2, 3, 1, 1, 0, 2, 0}},
			want: [][]float64{{3, 30, 4, 40, 0, 0, 0, 0, 0, 0, 6, 60, 0, 0, 2, 20, 4, 40, 6, 60, 1, 10, 0, 0}}, ops: map[string]int{"scatter": 1}},
		{name: "ties go to the first position", src: "f(x[b i]) = argmin{i} x, argmax{i} x, x[i=argmax{i} x]\n", dims: "b=3 i=3", in: in{"x": {-1, 3, 3, 4, 2, 2, -2, -4, 0}},
			want: [][]float64{{0, 1, 1}, {1, 0, 2}, {3, 4, 0}}},
		{name: "smallest", src: "f(x[i]) = smallest{i → r}(x, 2)\n", dims: "i=4", in: in{"x": {0.8, 0.3, 0.3, 0.1}}, want: [][]float64{{3, 1}}, ops: map[string]int{"sort": 1}},
		{name: "at most every entry", src: "f(x[i]) = smallest{i → r}(x, 256)\n", dims: "i=4", in: in{"x": {0.8, 0.3, 0.3, 0.1}}, want: [][]float64{{3, 1, 2, 0}}},
		{name: "odd lengths lose their last entries when pooled", src: "f(a[b z h w]) → [b z' h' w'] = maxpool3d{z h w → z' h' w'}(a)\n", dims: "b=2 z=3 h=5 w=7", in: in{"a": count(0, 210)},
			want: [][]float64{{43, 45, 47, 57, 59, 61, 148, 150, 152, 162, 164, 166}}},
		{name: "a helper changes a length", src: "grow(a[i ...]) → [o ...]\n    |o| = 2 * |i|\n    for o: a[i=o // 2]\nf(a[h w]) → [h' w'] = grow{w → w'}(grow{h → h'}(a))\n", dims: "h=2 w=3", in: in{"a": count(0, 6)},
			want: [][]float64{{0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5}}},
		{name: "per-example gradients", src: "loss(w[i], x[i]) = (x *i w)^2\nrow_grad(w[i], x[i]) = grad{w}(loss)(w, x)\nf(w[i], x[b i]) → [b i] = for b: row_grad(w, x)\n", dims: "b=2 i=2", in: in{"w": {1, 2}, "x": {1, 1, 0, 3}},
			want: [][]float64{{6, 6, 0, 36}}},
		{name: "loops over records", src: "type P\n    x v : float\nf(p : P, dt)\n    |s| = 3\n    fold s with q = p:\n        P(x=q.x + dt * q.v, v=q.v - dt * q.x)\n", in: in{"p.x": {1}, "p.v": {0}, "dt": {1}},
			want: [][]float64{{-2}, {-2}}},
		{name: "an array of records", src: "type P\n    x : [i]float\n    v : float\nf(p : P) → [k]P = [k: p, P(x=2 * p.x, v=0)]\n", dims: "i=2", in: in{"p.x": {1, 2}, "p.v": {3}},
			want: [][]float64{{1, 2, 2, 4}, {3, 0}}},
		{name: "the gradient of an array", src: "f(a[i])\n    m = [r c: [a[i=0], 7], [a[i=0] * a[i=1], a[i=1]]]\n    sum{r c} for r c: (r + 2 * c + 1) * m\n", dims: "i=2", grad: "a", in: in{"a": {3, 5}},
			want: [][]float64{{3 + 21 + 30 + 20}, {1 + 10, 6 + 4}}},
		{name: "sums keep the indices along which their input repeats", dims: "m=3 e=4", in: in{"x": {1, 2, 4}, "to": {0, 1, 0, 1}},
			src:  "f(x[m], to : [e]int)\n    |t| = 2\n    |v| = 3\n    y = for t m: 1.0\n    y *m x, sum{m} y, mean{m} y, (sum{e} for t v e: e if to == v else 0), any{e} for t v e: to == v\n",
			want: [][]float64{{7, 7}, {3, 3}, {1, 1}, {2, 4, 0, 2, 4, 0}, {1, 1, 0, 1, 1, 0}}},
		{name: "masked values get no gradient, even where the derivative is infinite", dims: "i=2", grad: "x", in: in{"x": {0, 4}},
			src:  "f(x[i]) = sum{i} (sqrt(x) + x * log(x) + 1 / x + x^0.5 if x > 0 else 0)\n",
			want: [][]float64{{4 + 4*math.Log(4) + 0.25}, {0, 0.5 + math.Log(4) + 1 - 0.0625}}},
		{name: "a masked distance of a point to itself", dims: "i=2 d=2", grad: "x", in: in{"x": {0, 0, 3, 4}},
			src:  "f(x[i d])\n    y = x{i → j}\n    sum{i j} for i j: sqrt(sum{d} (x - y)^2) if i ≠ j else 0\n",
			want: [][]float64{{10}, {-1.2, -1.6, 1.2, 1.6}}},
		{name: "values that nothing reads get no gradient", dims: "i=2 j=1", grad: "x", in: in{"x": {0, 4}, "k": {1}},
			src:  "f(x[i], k : [j]&i)\n    y = sqrt(x)\n    y[i=1] + max{i} y + (sum{j} for j: y[i=j + 1]) + sum{j} y[i=k]\n",
			want: [][]float64{{8}, {0, 1}}},
		{name: "steps that nothing reads get no gradient", dims: "i=2", grad: "x", in: in{"x": {0, 4}},
			src:  "f(x[i])\n    |t| = 3\n    path = scan t with y = x:\n        sqrt(y)\n    sum{i} for i: path[t=0] if i > 0 else 0\n",
			want: [][]float64{{2}, {0, 0.25}}},
		{name: "integers set lengths", src: "f(n : int)\n    |i| = n\n    |j| = 2\n    for i j: i^2 - 2 * j + 3\n", static: "n=3", want: [][]float64{{3, 1, 4, 2, 7, 5}}},
		{name: "a masked window is a convolution", src: "f(x[p], g[k]) = for p: sum{k} for k: (x[p=p + k - 1] if 0 ≤ p + k - 1 < |p| else 0) * g\n", dims: "p=4 k=3", in: in{"x": {1, 2, 3, 4}, "g": {1, 10, 100}},
			want: [][]float64{{210, 321, 432, 43}}, ops: map[string]int{"convolution": 1}},
		{name: "the gradient of a remainder", src: "f(x[i], y[i]) = sum{i} x % y\n", dims: "i=3", grad: "y", in: in{"x": {7, -7, 7.5}, "y": {3, 3, -2}}, want: [][]float64{{1 + 2 - 0.5}, {-2, 3, 4}}},
		{name: "ties in a window share its gradient one axis at a time", dims: "h=3 w=3", grad: "x", in: in{"x": {1, 1, 0, 1, 0, 0, 0, 0, 0}}, ops: map[string]int{"gather": 0},
			src:  "|u| = 2\n|v| = 2\nf(x[h w])\n    |h'| = 2\n    |w'| = 2\n    sum{h' w'} max{u v} for h' w' u v: x[h=h' + u w=w' + v]\n",
			want: [][]float64{{3}, {0.25, 1.5, 0, 1.25, 0.25, 0.25, 0, 0.25, 0.25}}},
		{name: "a branch that is not taken costs nothing", dims: "k=3 m=2 n=2", ops: map[string]int{"if": 1}, in: in{"x": {1, 2, 3, 4}, "on": {1, 0, 1}},
			src:  "type P\n    a b : [n]float\npair(x[m n], k)\n    y = sum{m} (x + k)^2\n    P(a=y, b=y * y)\nf(x[m n], on : [k]int) = total(run(x, on))\ntotal(p : P) = sum{n} (p.a + p.b)\nrun(x[m n], on : [k]int)\n    |m| = 2\n    fold k with p = 0:\n        p + pair(x, k + 1) if on > 0 else p\n",
			want: [][]float64{{9916}}},
		{name: "its gradient", dims: "k=3 m=2 n=2", in: in{"x": {1, 2, 3, 4}, "on": {1, 0, 1}}, grad: "x",
			src:  "type P\n    a b : [n]float\npair(x[m n], k)\n    y = sum{m} (x + k)^2\n    P(a=y, b=y * y)\nf(x[m n], on : [k]int) = total(run(x, on))\ntotal(p : P) = sum{n} (p.a + p.b)\nrun(x[m n], on : [k]int)\n    |m| = 2\n    fold k with p = 0:\n        p + pair(x, k + 1) if on > 0 else p\n",
			want: [][]float64{{9916}, {1004, 1904, 1588, 2776}}},
		{name: "several kernels filter one dimension at a time", dims: "y=2 x=3 u=3 v=3", grad: "a", in: in{"a": count(1, 7), "g": {1, 2, 1}, "h": {1, 0, -1}},
			src:  "f(a[y x], g[u], h[v]) = sum{y x} blur(a, g, h) * a\nblur(a[y x], g[u], h[v]) = for y x: sum{u v} for u v: (a[y=y + u - 1 x=x + v - 1] if 0 ≤ y + u - 1 < |y| and 0 ≤ x + v - 1 < |x| else 0) * g * h\n",
			want: [][]float64{{0}, {0, 0, 0, 0, 0, 0}}, ops: map[string]int{"convolution": 4}},
	} {
		files := load(t, "", c.src)
		p := compiled(t, files, "f", compile.Options{Float: "f64", Grad: c.grad, Dims: parseDims(t, c.dims), Static: parseDims(t, c.static)})
		got := run(t, p, c.in)
		if len(got) != len(c.want) {
			t.Errorf("%s: %d results", c.name, len(got))
			continue
		}
		for i := range got {
			if !near(got[i], c.want[i]) {
				t.Errorf("%s: %s = %v, want %v", c.name, p.Outputs[i].Path, got[i], c.want[i])
			}
		}
		for op, n := range c.ops {
			if found := strings.Count(p.MLIR, `stablehlo.`+op+`"`) + strings.Count(p.MLIR, `stablehlo.`+op+`(`); found != n {
				t.Errorf("%s: %d × %s, want %d\n%s", c.name, found, op, n, p.MLIR)
			}
		}
	}
}

// The weights come second in a product, so that the result keeps the order of the data.
func TestProductOrder(t *testing.T) {
	src := "f(x[a b c], w[c d], k) → [a b d] = (k * x * (1 + x)) *c w\n"
	p := compiled(t, load(t, "", src), "f", compile.Options{Float: "f32", Dims: map[string]int64{"a": 2, "b": 3, "c": 4, "d": 5}})
	if strings.Contains(p.MLIR, "stablehlo.transpose") {
		t.Errorf("the result is transposed\n%s", p.MLIR)
	}
}

// A pullback takes a gradient for each floating result and returns one for each floating parameter.
func TestPullback(t *testing.T) {
	files := load(t, "", "type P\n    w b : [k]float\nf(p : P, x[n k], at : [n]&k) = (x * p.w)[k=at], at + 1, P(w=2 * p.w, b=x[n=0])\n")
	o := compile.Options{VJP: true, Dims: map[string]int64{"n": 2, "k": 2}}
	p := compiled(t, files, "f", o)
	got := run(t, p, map[string][]float64{"p.w": {1, 2}, "p.b": {5, 5}, "x": {3, 4, 5, 6}, "at": {1, 0}, "ct.out_0": {1, 10}, "ct.out_2.w": {100, 200}, "ct.out_2.b": {7, 8}})
	want := [][]float64{{8, 5}, {2, 1}, {2, 4}, {3, 4}, {250, 404}, {0, 0}, {7, 10, 10, 0}}
	if !slices.EqualFunc(got, want, near) {
		t.Errorf("got %v, want %v", got, want)
	}
	o.Short = true
	if m, err := compile.Compile(files, "f", o); err != nil || m.Results != 4 || m.Inputs[3].DType != "i32" || m.Outputs[1].DType != "i32" || m.Outputs[6].Path != "grad.x" {
		t.Errorf("%v: %d results, inputs %v, outputs %v", err, m.Results, m.Inputs, m.Outputs)
	}
}

// A GPU keeps the convolutions that a CPU runs faster as products of matrices.
func TestTargets(t *testing.T) {
	files := load(t, "", "loss(x[p c], w[u c c']) = sum{p c'} conv(x, w)^2\n")
	in := map[string][]float64{"x": count(0, 8*16), "w": count(0, 3*16*32)}
	o := compile.Options{Float: "f64", Grad: "w", Dims: map[string]int64{"p": 8, "c": 16, "u": 3, "c'": 32}}
	cpu := compiled(t, files, "loss", o)
	o.GPU = true
	gpu := compiled(t, files, "loss", o)
	if a, b := strings.Count(cpu.MLIR, "stablehlo.convolution"), strings.Count(gpu.MLIR, "stablehlo.convolution"); a != 1 || b != 2 {
		t.Errorf("%d convolutions for a CPU and %d for a GPU", a, b)
	}
	if !slices.EqualFunc(run(t, cpu, in), run(t, gpu, in), near) {
		t.Error("the results differ")
	}
}

// Products and convolutions of f32 ask for all of its bits, forward and backward, unless a rule allows tf32.
func TestExactProducts(t *testing.T) {
	files := load(t, "", "f(x[p c], w[c d], k[u c c'])\n    h = x *c w\n    y = conv(x, k)\n    (sum{p d} sin(h)) + sum{p c'} sin(y)\n")
	in := map[string][]float64{"x": count(0, 10), "w": count(1, 7), "k": count(2, 14)}
	var want [][]float64
	for _, c := range []struct {
		float, rule string
		dots, convs int // of two each, how many ask for all bits
	}{
		{"f32", "", 2, 2},
		{"f32", "*: compute tf32", 0, 0},
		{"f32", "f/h: compute tf32", 0, 2},
		{"f32", "*: compute tf32\nf/y: f32", 0, 2},
		{"f64", "", 0, 0},
	} {
		o := compile.Options{Float: c.float, Grad: "x", Dims: map[string]int64{"p": 5, "c": 2, "d": 3, "u": 3, "c'": 2}}
		var err error
		if c.rule != "" {
			if o.Precision, err = precision.Parse(c.rule); err != nil {
				t.Fatal(err)
			}
		}
		p := compiled(t, files, "f", o)
		got := []int{strings.Count(p.MLIR, "precision = [HIGHEST, HIGHEST]"), strings.Count(p.MLIR, "precision_config = ["), strings.Count(p.MLIR, "dot_general"), strings.Count(p.MLIR, "stablehlo.convolution")}
		if !slices.Equal(got, []int{c.dots, c.convs, 2, 2}) {
			t.Errorf("%s %q: %d exact products and %d exact convolutions, of %d and %d", c.float, c.rule, got[0], got[1], got[2], got[3])
		}
		outs := run(t, p, in)
		if want == nil {
			want = outs
		}
		if c.float == "f32" && !slices.EqualFunc(outs, want, near) {
			t.Errorf("%s %q changes the results on a CPU", c.float, c.rule)
		}
	}
	for _, rule := range []string{"*: tf32", "*: storage tf32", "*: accumulate tf32", "*: compute f16"} {
		if _, err := precision.Parse(rule); err == nil {
			t.Errorf("%s is accepted", rule)
		}
	}
}

// Probes, precision and layouts leave the results alone.
func TestOptions(t *testing.T) {
	files := load(t, "", "f(x[b i], w[i o])\n    h = x *i w\n    y = act(h)\n    fold i with s = 0:\n        s + sum{b o} y^2\nact(h[...])\n    z = tanh(h)\n    z + 1\ng(x[b i]) = x * 2\n")
	in := map[string][]float64{"x": {1, 2, 3, -1, -2, -3}, "w": {1, 0, 0, 1, 1, 1}}
	o := compile.Options{Float: "f64", Grad: "w", Dims: map[string]int64{"b": 2, "i": 3, "o": 2}}
	want := run(t, compiled(t, files, "f", o), in)

	o.Probes = []string{"f/h", "**/z[b=1]", "f/missing", "f/s"}
	p := compiled(t, files, "f", o)
	got := run(t, p, in)
	if !slices.Equal(p.UnmatchedProbes, []string{"f/missing"}) || p.Results != 2 || len(got) != 5 {
		t.Fatalf("%v unmatched, %d results, %d outputs", p.UnmatchedProbes, p.Results, len(got))
	}
	if !near(got[2], []float64{4, 5, -4, -5}) || !near(got[3], []float64{math.Tanh(-4), math.Tanh(-5)}) || p.Outputs[3].Path != "probe:f/y/act/z[b=1]" {
		t.Errorf("probes %v %v at %s", got[2], got[3], p.Outputs[3].Path)
	}
	o.Remat = true
	for name, got := range map[string][][]float64{"probed": got, "recomputed": run(t, compiled(t, files, "f", o), in)} {
		if !near(got[0], want[0]) || !near(got[1], want[1]) {
			t.Errorf("%s: %v, want %v", name, got[:2], want)
		}
	}
	o.Probes, o.Remat = nil, false

	var err error
	if o.Precision, err = precision.Parse("*: f32\nf/h: storage bf16\n**/act: compute f64\n"); err != nil {
		t.Fatal(err)
	}
	p = compiled(t, files, "f", o)
	got = run(t, p, in)
	if d := math.Abs(got[0][0] - want[0][0]); d == 0 || d > 1e-2*want[0][0] || !strings.Contains(p.MLIR, "bf16") || p.Outputs[0].DType != "f64" {
		t.Errorf("lower precision changes the loss by %v", d)
	}
	if o.Precision, err = precision.Parse("f/nothing: f32\n"); err != nil {
		t.Fatal(err)
	}
	if _, err := compile.Compile(files, "f", o); err == nil || !strings.Contains(err.Error(), "matched no scope") {
		t.Errorf("an unused precision rule gave %v", err)
	}

	s, err := schedule.Parse("out: layout i b\n")
	if err != nil {
		t.Fatal(err)
	}
	o = compile.Options{Dims: o.Dims, Schedule: s, Inspection: &compile.Inspection{}}
	p = compiled(t, files, "g", o)
	if got := run(t, p, in)[0]; !near(got, []float64{2, -2, 4, -4, 6, -6}) || p.Schedule != "out: layout i b\n" {
		t.Errorf("transposed output %v, schedule %q", got, p.Schedule)
	}
	if d := o.Inspection.Schedule["out layout"]; d.Line != 1 || len(o.Inspection.Bindings) == 0 {
		t.Errorf("inspection %+v", o.Inspection)
	}
}

// A probe inside a loop returns the value at every step, or at those it asks for.
func TestLoopProbes(t *testing.T) {
	src := "f(x[i])\n    |s| = 3\n    y = fold s with a = x:\n        b = a * 2\n        b + s\n    sum{i} y\n" +
		"g(x[i])\n    |r| = 2\n    |t| = 2\n    p, q = fold r with p = x, q = 0:\n        d = grad{x}(f)(p)\n        c = scan t with u = p:\n            v = u + 10 * t\n            v\n        c[t=1], q + d\n    (sum{i} p) + sum{i} q\n" +
		"h(x[i])\n    |s| = 3\n    fold s with a = 0:\n        b = for i: a + x * s\n        b\n" +
		"twin(x[i])\n    d = x * 2\n    d\nk(x[i])\n    twin = for i:\n        d = x * 3\n        d\n    twin + twin(x)\n" +
		"long(x[i])\n    |s| = 10\n    y = fold s with a = x:\n        b = a + 1\n        b\n    sum{i} y\n"
	files := load(t, "", src)
	in := map[string][]float64{"x": {1, -1}}
	for _, c := range []struct {
		fn, probe, path string
		axes            []string
		want            []float64
	}{
		{"f", "f/y/b", "f/y/b", []string{"s", "i"}, []float64{2, -2, 4, -4, 10, -6}},
		{"f", "f/y/a", "f/y/a", []string{"s", "i"}, []float64{1, -1, 2, -2, 5, -3}},
		{"f", "f/y/b[s=1]", "f/y/b[s=1]", []string{"i"}, []float64{4, -4}},
		{"f", "f/y/b[s=-1,i=0]", "f/y/b[i=0,s=-1]", nil, []float64{10}},
		{"f", "f/y/b[s=::2]", "f/y/b[s=::2]", []string{"s", "i"}, []float64{2, -2, 10, -6}},
		{"f", "f/y/b[s=1:]", "f/y/b[s=1:]", []string{"s", "i"}, []float64{4, -4, 10, -6}},
		{"f", "f/y/b[s=:-1,i=1:]", "f/y/b[i=1:,s=:-1]", []string{"s", "i"}, []float64{-2, -4}},
		{"f", "f/y", "f/y", []string{"i"}, []float64{12, -4}},
		{"long", "long/y/b[s=2::3]", "long/y/b[s=2::3]", []string{"s", "i"}, []float64{4, 2, 7, 5, 10, 8}},
		{"long", "long/y/b[s=::4]", "long/y/b[s=::4]", []string{"s", "i"}, []float64{2, 0, 6, 4, 10, 8}},
		{"long", "long/y/b[s=-2::5]", "long/y/b[s=-2::5]", []string{"s", "i"}, []float64{10, 8}},
		{"g", "g/p/c/v[r=-1,t=1:]", "g/p/c/v[r=-1,t=1:]", []string{"t", "i"}, []float64{21, 19}},
		{"g", "g/p/d/f/y/b[s=::2]", "g/p/d/f/y/b[s=::2]", []string{"r", "s", "i"}, []float64{2, -2, 10, -6, 22, 18, 90, 74}},
		{"g", "g/p/d", "g/p/d", []string{"r", "i"}, []float64{8, 8, 8, 8}},
		{"g", "g/p/d/f/y/b[s=0]", "g/p/d/f/y/b[s=0]", []string{"r", "i"}, []float64{2, -2, 22, 18}},
		{"g", "g/p/c/v", "g/p/c/v", []string{"r", "t", "i"}, []float64{1, -1, 11, 9, 11, 9, 21, 19}},
		{"g", "g/p/c/v[t=1]", "g/p/c/v[t=1]", []string{"r", "i"}, []float64{11, 9, 21, 19}},
		{"g", "g/p/q", "g/p/q", []string{"r", "i"}, []float64{0, 0, 8, 8}},
		{"g", "g/q", "g/q", []string{"i"}, []float64{16, 16}},
		{"g", "g/p/c", "g/p/c", []string{"r", "t", "i"}, []float64{1, -1, 11, 9, 11, 9, 21, 19}},
		{"h", "h/b", "h/b", []string{"s", "i"}, []float64{0, 0, 1, -1, 3, -3}}, // the state widens first
	} {
		for _, grad := range []string{"", "x"} {
			o := compile.Options{Float: "f64", Dims: map[string]int64{"i": 2}}
			if c.fn != "h" {
				o.Grad = grad
			}
			plain := run(t, compiled(t, files, c.fn, o), in)
			o.Probes = []string{c.probe}
			p := compiled(t, files, c.fn, o)
			got := run(t, p, in)
			leaf := p.Outputs[len(p.Outputs)-1]
			if leaf.Path != "probe:"+c.path || !slices.Equal(leaf.Axes, c.axes) || !near(got[len(got)-1], c.want) {
				t.Errorf("%s gives %s %v %v, want %v %v", c.probe, leaf.Path, leaf.Axes, got[len(got)-1], c.axes, c.want)
			}
			for i, x := range plain {
				if !near(got[i], x) {
					t.Errorf("%s changes result %d of %s from %v to %v", c.probe, i, c.fn, x, got[i])
				}
			}
		}
	}
	for probe, want := range map[string]string{
		"f/y/b[s=3]":   "s=3 is outside 0 to 2",
		"f/y/b[s=7:]":  "s=7: is outside 0 to 2",
		"f/y/b[s=::0]": `write a position as i=0 or a slice as i=::10, not "s=::0"`,
		"f/y/b[z=0]":   "there is no index 'z'",
		"k/twin/d":     "'k/twin/d' stands for two values, here and at line 27. Rename one",
	} {
		_, err := compile.Compile(files, probe[:1], compile.Options{Dims: map[string]int64{"i": 2}, Probes: []string{probe}})
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s gives %v, want %q", probe, err, want)
		}
	}
}

// A schedule chooses for each loop whether its backward pass stores or repeats the steps.
func TestSchedulePaths(t *testing.T) {
	files := load(t, "", "f(x[i])\n    |s| = 4\n    a = turn(x)\n    b = fold s with b = a:\n        sin(b) * a\n    sum{i} b\nturn(x[i])\n    |s| = 5\n    fold s with y = x:\n        tanh(y) * exp(y)\n")
	in := map[string][]float64{"x": {0.3, -0.2}}
	o := compile.Options{Float: "f64", Grad: "x", Dims: map[string]int64{"i": 2}}
	want := run(t, compiled(t, files, "f", o), in)
	programs := map[string]bool{}
	for rules, choices := range map[string]string{
		"":                         "f/a/turn: save\nf/b:      save\n",
		"f: recompute":             "f/a/turn: recompute\nf/b:      recompute\n",
		"*: recompute\nturn: save": "f/a/turn: save\nf/b:      recompute\n",
		"f/a: recompute":           "f/a/turn: recompute\nf/b:      save\n",
	} {
		s, err := schedule.Parse(rules)
		if err != nil {
			t.Fatal(err)
		}
		o.Schedule = s
		p := compiled(t, files, "f", o)
		if !strings.HasSuffix(p.Schedule, choices) {
			t.Errorf("%q gives\n%s", rules, p.Schedule)
		}
		if got := run(t, p, in); !near(got[0], want[0]) || !near(got[1], want[1]) {
			t.Errorf("%q changes the result from %v to %v", rules, want, got)
		}
		programs[p.MLIR] = true
	}
	if len(programs) != 4 {
		t.Errorf("four schedules give %d programs", len(programs))
	}
	o.Schedule, _ = schedule.Parse("f/c: recompute")
	if _, err := compile.Compile(files, "f", o); err == nil || !strings.Contains(err.Error(), "matched no loop") {
		t.Errorf("an unused rule gives %v", err)
	}
	files = load(t, "", "type L\n    w : [i j]float\ng(p : L) = 2 * p\n")
	o = compile.Options{Float: "f64", Dims: map[string]int64{"i": 2, "j": 3}}
	o.Schedule, _ = schedule.Parse("out.w: layout j i")
	if got := run(t, compiled(t, files, "g", o), map[string][]float64{"p.w": {1, 2, 3, 4, 5, 6}})[0]; !near(got, []float64{2, 8, 4, 10, 6, 12}) {
		t.Errorf("the transposed field is %v", got)
	}
}

// Shapes give lengths to single inputs, and must agree within a record.
func TestShapes(t *testing.T) {
	files := []*syntax.File{syntax.Parse("a.tensy", "type L\n    w : [i j]float\n    b : [j]float\nf(p : L, q : L) = (sum{i j} p.w) + (sum{i j} q.w) + sum{j} (p.b * q.b)\n")}
	shapes := map[string][]int64{"p.w": {2, 3}, "p.b": {3}, "q.w": {4, 3}, "q.b": {3}}
	if _, err := compile.Compile(files, "f", compile.Options{Shapes: shapes}); err != nil {
		t.Error(err)
	}
	for path, bad := range map[string][]int64{"p.b": {5}, "p.w": {6}, "p.z": {1}} {
		wrong := map[string][]int64{}
		for k, v := range shapes {
			wrong[k] = v
		}
		wrong[path] = bad
		if _, err := compile.Compile(files, "f", compile.Options{Shapes: wrong}); err == nil {
			t.Errorf("%s %v was accepted", path, bad)
		}
	}
}

// Split VJP emits forward (with minimal residuals) and backward as separate modules.
func TestSplitVJP(t *testing.T) {
	src := "f(x[b i], w[i o], at : [b]&o)\n    |s| = 3\n    h = x *i w\n    y = fold s with y = h:\n        tanh(y) * exp(y)\n    y[o=at], at + 1, sum{b o} y^2\n"
	files := load(t, "", src)
	dims := map[string]int64{"b": 2, "i": 3, "o": 2}
	in := map[string][]float64{"x": {0.3, -0.2, 0.5, -0.1, 0.4, 0.2}, "w": {0.5, -0.3, 0.2, 0.4, -0.6, 0.1}, "at": {1, 0}}
	seeds := map[string][]float64{"ct.out_0": {0.7, -0.4}, "ct.out_2": {1.5}}

	for _, tc := range []struct {
		name  string
		opts  compile.Options
		rules string
		prec  string
		bf16  bool
	}{
		{"f64", compile.Options{Float: "f64", Dims: dims, Split: true}, "", "", false},
		{"f32_i32_recompute", compile.Options{Float: "f32", Short: true, Dims: dims, Split: true}, "f/y: recompute", "", false},
		{"f32_probe", compile.Options{Float: "f32", Short: true, Dims: dims, Split: true, Probes: []string{"f/h", "f/y/y[s=::2]"}}, "", "", false},
		{"f32_bf16_compile", compile.Options{Float: "f32", Short: true, Dims: dims, Split: true}, "", "*: f32\nf/h: storage bf16", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			o := tc.opts
			var err error
			if tc.rules != "" {
				if o.Schedule, err = schedule.Parse(tc.rules); err != nil {
					t.Fatal(err)
				}
			}
			if tc.prec != "" {
				if o.Precision, err = precision.Parse(tc.prec); err != nil {
					t.Fatal(err)
				}
			}
			splitMod, err := compile.Compile(files, "f", o)
			if err != nil {
				t.Fatal(err)
			}
			if splitMod.Backward == nil {
				t.Fatal("Split compiled without Backward module")
			}
			// Forward has the single forward loop; backward has only the backward loop (never re-runs forward).
			if got := strings.Count(splitMod.MLIR, `"stablehlo.while"`); got != 1 {
				t.Errorf("forward has %d while loops, want 1", got)
			}
			if got := strings.Count(splitMod.Backward.MLIR, `"stablehlo.while"`); got != 1 {
				t.Errorf("backward has %d while loops, want 1", got)
			}
			if tc.bf16 && !strings.Contains(splitMod.Backward.MLIR, "bf16") {
				t.Errorf("expected bf16 residual in backward MLIR")
			}

			c, err := client()
			if err != nil {
				t.Fatal(err)
			}
			fwdProg, err := Load(c, splitMod)
			if err != nil {
				t.Fatal(err, "\n", splitMod.MLIR)
			}
			t.Cleanup(fwdProg.Destroy)
			bwdProg, err := Load(c, splitMod.Backward)
			if err != nil {
				t.Fatal(err, "\n", splitMod.Backward.MLIR)
			}
			t.Cleanup(bwdProg.Destroy)
			if tc.bf16 {
				return // Go host runner has no bf16 buffer type; JAX bridge tests bf16 values end-to-end.
			}

			// Compare split (fwd -> bwd) against monolithic --vjp.
			monoOpts := o
			monoOpts.Split, monoOpts.VJP = false, true
			monoMod, err := compile.Compile(files, "f", monoOpts)
			if err != nil {
				t.Fatal(err)
			}
			monoProg, err := Load(c, monoMod)
			if err != nil {
				t.Fatal(err, "\n", monoMod.MLIR)
			}
			t.Cleanup(monoProg.Destroy)

			fwdOut := run(t, fwdProg, in)
			bwdIn := map[string][]float64{}
			for k, v := range in {
				bwdIn[k] = v
			}
			for i, l := range splitMod.Outputs {
				bwdIn[l.Path] = fwdOut[i]
			}
			for k, v := range seeds {
				bwdIn[k] = v
			}
			bwdOut := run(t, bwdProg, bwdIn)

			monoIn := map[string][]float64{}
			for k, v := range in {
				monoIn[k] = v
			}
			for k, v := range seeds {
				monoIn[k] = v
			}
			monoOut := run(t, monoProg, monoIn)
			monoByPath := map[string][]float64{}
			for i, l := range monoMod.Outputs {
				monoByPath[l.Path] = monoOut[i]
			}
			for i, l := range splitMod.Outputs {
				if strings.HasPrefix(l.Path, "res.") {
					continue
				}
				if !near(fwdOut[i], monoByPath[l.Path]) {
					t.Errorf("%s: split %v != mono %v", l.Path, fwdOut[i], monoByPath[l.Path])
				}
			}
			for i, l := range splitMod.Backward.Outputs {
				if !near(bwdOut[i], monoByPath[l.Path]) {
					t.Errorf("%s: split %v != mono %v", l.Path, bwdOut[i], monoByPath[l.Path])
				}
			}
		})
	}
}

func TestSummary(t *testing.T) {
	files := load(t, "gpt2", "")
	dims := parseDims(t, "b=2 pos=8 dim=16 h=2 c=8 f=32 vo=32 l=2")
	saveMod, err := compile.Compile(files, "loss", compile.Options{Float: "f32", Grad: "p", Dims: dims})
	if err != nil {
		t.Fatal(err)
	}
	rematMod, err := compile.Compile(files, "loss", compile.Options{Float: "f32", Grad: "p", Remat: true, Dims: dims})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(saveMod.Summary, "ops:") || !strings.Contains(saveMod.Summary, "save") {
		t.Errorf("unexpected save summary:\n%s", saveMod.Summary)
	}
	if !strings.Contains(rematMod.Summary, "recompute") {
		t.Errorf("unexpected remat summary:\n%s", rematMod.Summary)
	}
	// An un-lowered dense mask over a large broadcast should emit an anti-cliff warning.
	cliff := load(t, "", "f(x[v], ds : [e]&v) = for v: sum{e} (x[v=ds] if ds == v else 0)\n")
	if m, err := compile.Compile(cliff, "f", compile.Options{Float: "f32", Dims: map[string]int64{"v": 512, "e": 512}}); err != nil {
		t.Fatal(err)
	} else if !strings.Contains(m.Summary, "scatter=1") || strings.Contains(m.Summary, "warnings:") {
		t.Errorf("expected clean scatter lowering, got:\n%s", m.Summary)
	}
	dense := load(t, "", "f(a[m], b[n]) = for m n: (a + b) if a > b else 0\n")
	if m, err := compile.Compile(dense, "f", compile.Options{Float: "f32", Dims: map[string]int64{"m": 600, "n": 600}}); err != nil {
		t.Fatal(err)
	} else if !strings.Contains(m.Summary, "warnings:") {
		t.Errorf("expected dense broadcast warning, got:\n%s", m.Summary)
	}
}
