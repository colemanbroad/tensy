package pjrt

import (
	"maps"
	"math"
	"math/rand"
	"regexp"
	"slices"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/plan"
	"tensy/syntax"
)

func near(a, b []float64) bool {
	return slices.EqualFunc(a, b, func(x, y float64) bool { return x == y || math.Abs(x-y) <= 1e-12*math.Max(1, math.Abs(y)) })
}

// Counting pairs of conditions gives integers, though a matrix product of floats does the work.
func TestPairsOfConditions(t *testing.T) {
	files := load(t, "", "pairs(a : [i p]bool, b : [j p]bool) = a *p b\n")
	p := compiled(t, files, "pairs", compile.Options{Float: "f32", Dims: map[string]int64{"i": 2, "j": 2, "p": 3}})
	if got, want := run(t, p, map[string][]float64{"a": {1, 1, 0, 1, 1, 1}, "b": {0, 1, 1, 1, 1, 1}})[0], []float64{1, 2, 2, 3}; !near(got, want) || p.Outputs[0].DType != "i64" {
		t.Errorf("gives %v as %s, want %v", got, p.Outputs[0].DType, want)
	}
	for n, fast := range map[int64]bool{1 << 24: true, 1<<24 + 1: false} {
		m, err := compile.Compile(files, "pairs", compile.Options{Float: "f32", Dims: map[string]int64{"i": 2, "j": 2, "p": n}})
		if err != nil {
			t.Fatal(err)
		}
		if dot := regexp.MustCompile(`dot_general.*`).FindString(m.MLIR); strings.Contains(dot, "xf32>") != fast {
			t.Errorf("with %d entries: %s", n, dot)
		}
	}
}

// Seeds give the numbers of an independent copy in NumPy, evenly and without repeats.
func TestRandom(t *testing.T) {
	files := load(t, "", `
known(a : int, b : int) = [part: hash(a, b) // 2^32, hash(a, b) % 2^32]
nested(a : int) = max{i j} abs(for i < 9, j < 9: hash(a, i, j, 5) - hash(hash(hash(a, i), j), 5))
again() = sum{i j} (for i < 2000, j < 2000: 1 if hash(3, i) == hash(3, j) else 0)
even() = sum{n} for p < 8, q < 8, n < 100000: 1 if floor(8 * rand(n)) == p and floor(8 * rand(n + 1)) == q else 0
dice() = sum{n} for p < 6, q < 6, n < 100000: 1 if randint(n, 6) == p and randint(n + 1, 6) == q else 0
top()
    [part: max{n} (for n < 65536: randint(n, 3)), min{n} (for n < 65536: randint(n, 3)), max{n} (for n < 65536: floor(3 * rand(n)))]
moments()
    z    = for n < 200000: normal(hash(5, n))
    next = for n < 200000: normal(hash(5, n + 1))
    [part: mean{n} z, mean{n} z^2, mean{n} z^4, mean{n} (z * next)]
`)
	o := compile.Options{Float: "f32"}
	p := compiled(t, files, "known", o)
	for in, want := range map[[2]float64]int64{{3, 4}: 985938860646527576, {-1, 0}: -3175930389838338261, {1 << 62, 1 << 40}: -6854050750454676095} {
		if got := run(t, p, map[string][]float64{"a": {in[0]}, "b": {in[1]}})[0]; int64(got[0])<<32+int64(got[1]) != want {
			t.Errorf("hash%v gives %v, want %d", in, got, want)
		}
	}
	if n := strings.Count(p.MLIR, "optimization_barrier"); n != 1 {
		t.Errorf("hash has %d barriers against computing it again, want 1", n)
	}
	if got := run(t, compiled(t, files, "nested", o), map[string][]float64{"a": {7}})[0][0]; got != 0 {
		t.Errorf("hash of four numbers is not nested: %v", got)
	}
	if got := run(t, compiled(t, files, "again", o), nil)[0][0]; got != 2000 {
		t.Errorf("%v pairs of 2000 seeds are equal", got)
	}
	for name, want := range map[string]float64{"even": 100000.0 / 64, "dice": 100000.0 / 36} {
		off, pairs := 0.0, 100000/want
		for _, n := range run(t, compiled(t, files, name, o), nil)[0] {
			off += (n - want) * (n - want) / want
		}
		if off < pairs/2 || off > pairs*1.8 { // the number of pairs - 1 on average, and √2 times its root of standard deviation
			t.Errorf("chi-square of the pairs of %s is %v for %v pairs", name, off, pairs)
		}
	}
	for i, want := range []float64{0, 1, 3, 0} {
		if got := run(t, compiled(t, files, "moments", o), nil)[0][i]; math.Abs(got-want) > 0.05 {
			t.Errorf("moment %d of normal is %v, want %v", i, got, want)
		}
	}
	// A plan with 16 bits must not turn a number into infinity, or an integer into one that is too large.
	low := compile.Options{Float: "f32", Plan: planned(t, "*: storage bf16; compute bf16")}
	if got := run(t, compiled(t, files, "top", low), nil)[0]; !slices.Equal(got, []float64{2, 0, 3}) {
		t.Errorf("the largest and smallest randint(n, 3), and the largest floor(3 * rand(n)) in 16 bits are %v", got)
	}
	for _, x := range run(t, compiled(t, files, "moments", low), nil)[0] {
		if math.IsInf(x, 0) || math.IsNaN(x) {
			t.Errorf("normal in 16 bits gives %v", x)
		}
	}
	// Other functions of this name keep their own number of arguments.
	own := load(t, "", "hash(a, b, c) = a + b * c\nf(x) = hash(x, x, x)\n")
	if got := run(t, compiled(t, own, "f", o), map[string][]float64{"x": {3}})[0][0]; got != 12 {
		t.Errorf("a function called hash gives %v, want 12", got)
	}
}

// Expressions over x = [1 2 3 0], with answers worked out by hand.
// Draws without a seed depend on the seed of the program, their path and the coordinates around them, and on nothing else.
func TestDraws(t *testing.T) {
	draw := func(seed int, src string) [][]float64 {
		files := load(t, "", "noisy(x[...]) = x + normal()\nup(n[...]int) → [...]int = randint(n)\n"+src+"\n")
		return run(t, compiled(t, files, "f", compile.Options{Dims: map[string]int64{"b": 3, "d": 4}, Float: "f64"}), map[string][]float64{"x": make([]float64, 12), "seed": {float64(seed)}})
	}
	all := map[float64]bool{}
	add := func(zs []float64) {
		for _, z := range zs {
			all[z] = true
		}
	}
	for seed := range 3 {
		want := draw(seed, "f(x[b d])\n    y = noisy(x)\n    y")[0]
		add(want)
		for _, same := range []string{"for b, d: noisy(x)", "for d, b: noisy(x)", "for d: noisy(x)", "for b: noisy(x)"} {
			if got := draw(seed, "f(x[b d]) → [b d]\n    u = for d < 9: rand()\n    y = "+same+"\n    y + 0 * sum{d} u")[0]; !slices.Equal(got, want) {
				t.Errorf("%s gives %v instead of %v", same, got, want)
			}
		}
	}
	add(draw(0, "f(x[b d])\n    z = noisy(x)\n    z")[0])
	add(draw(0, "f(x[b d]) = scan s < 3 with z = x: noisy(x)")[0])
	add(draw(0, "f(x[b d]) = for s < 3: normal()")[0])
	if want := 3*12 + 12 + 3*12 + 3; len(all) != want {
		t.Errorf("%d numbers differ instead of %d", len(all), want)
	}
	// The limit of an integer can depend on the same indices as the draw.
	for _, near := range draw(0, "f(x[b d])\n    n = for b: 10^(b + 1)\n    a = for b, i < 200: randint(n)\n    c = for i < 200: up(n)\n    e = up(for b, i < 200: 10^(b + 1))\n    (max{i} a) / n, (max{i} c) / n, (max{i} e) / n, (min{i} a) / n") {
		if low, high := slices.Min(near), slices.Max(near); high >= 1 || low < 0 || high < 0.9 && high > 0.1 {
			t.Errorf("the largest or smallest integers up to 10, 100 and 1000 are %v of these", near)
		}
	}
	// A gradient belongs to the numbers of its value: a function that is linear in w has w times its gradient as value.
	news := map[float64]bool{}
	for _, body := range []string{
		"for b < 2, d < 3: value_and_grad{w}(scaled)(2.0)",
		"for b < 2, d < 3: inner(2.0)",
		"for b < 2, d < 3: value_and_grad{w}(walk)(2.0)",
		"for b < 2, d < 3: value_and_grad{w}(scaled)(2.0 + 0 * b)",
	} {
		got := draw(0, "scaled(w) = w * rand()\ninner(w) = value_and_grad{w}(scaled)(w)\nwalk(w) = fold s < 3 with w = w: w * rand()\nf(x[b d])\n    v, g = "+body+"\n    v, g")
		for i, v := range got[0] {
			if news[v] = true; math.Abs(v-2*got[1][i]) > 1e-12 {
				t.Errorf("%s has the value %v and the gradient %v", body, v, got[1][i])
			}
		}
	}
	if len(news) < 3*6 {
		t.Errorf("only %d values of these functions differ", len(news))
	}
	// Mean and variance, and what neighbors along each index and another draw have in common.
	for i, x := range draw(0, `f(x[b d])
    u = for k < 400, n < 500: rand()
    z = for k < 400, n < 500: normal()
    a = [i: 2 * (mean{k n} u) - 1, 12 * (mean{k n} (u - 0.5)^2) - 1, mean{k n} z, (mean{k n} z^2) - 1, mean{k n} 3 * z * (u - 0.5)]
    [i: a, [i: mean{k n} for k, n < 499: z[n=n] * z[n=n + 1], mean{k n} for k < 399, n: z[k=k] * z[k=k + 1]]]`)[0] {
		if math.Abs(x) > 0.012 { // five standard deviations of the mean of 200,000 numbers with a variance of 1
			t.Errorf("number %d is %v instead of about 0", i, x)
		}
	}
}

func TestExpressions(t *testing.T) {
	inf := math.Inf(1)
	for body, want := range map[string][]float64{
		"-(1.0 if x > 1 else 0)":                 {0, -1, -1, 0},
		"for i < x.i: 2 ^ i":                     {1, 2, 4, 8},
		"(0 - x) % 2":                            {1, 0, 1, 0},
		"x % (0 - 2)":                            {-1, 0, -1, 0},
		"for i < 4: (i - 2) % (0 - 3)":           {-2, -1, 0, -2},
		"for i < 4: (i - 2) // (0 - 2)":          {1, 0, 0, -1},
		"(0.5 - x) // 1":                         {-1, -2, -3, 0},
		"x // 0.75":                              {1, 2, 4, 0},
		"for i < x.i: x[i=x.i - 1 - i]":          {0, 3, 2, 1},
		"for i < x.i: x[i=i + 2]":                {3, 0, 0, 0}, // positions are clamped
		"for i < x.i: x[i=i - 2]":                {1, 1, 1, 2},
		"for i: x[i=floor(x / 2)]":               {1, 2, 2, 1},
		"x[i=round(x * 0.9)]":                    {2, 3, 0, 1}, // 0.9 1.8 2.7 0
		"x.i":                                    {4},
		"sum{i} for i: x * i":                    {8},
		"max{i} x":                               {3},
		"min{i} for i: x + i":                    {1},
		"prod{i} (x + 1)":                        {24},
		"argmax{i} x":                            {2},
		"1.0 * max{q} (for q < 0: q)":            {math.MinInt64},
		"max{q} (for q < 0, i: x + q)":           {math.Inf(-1), math.Inf(-1), math.Inf(-1), math.Inf(-1)},
		"1.0 * sum{i} (x > 1)":                   {2},
		"argmin{i} x":                            {3},
		"argsort{i} x":                           {3, 0, 1, 2},
		"1.0 if any{i} (x > 2) else 0":           {1},
		"1.0 if all{i} (x > 0) else 0":           {0},
		"x - mean{i} x":                          {-0.5, 0.5, 1.5, -1.5},
		"fold i with a = 0:\n        10 * a + x": {1230},
		"scan i with a = 1:\n        a + x":      {2, 4, 7, 7},
		"fold i' < 2 with a = x:\n        a[i=(for i < x.i: (i + 1) % x.i)]": {3, 0, 1, 2},
		"y = x{i → (p q<2)}\n    sum{q} y":                                   {3, 3},
		"x{i → (p<2 q)}{(q p) → i}":                                          {1, 3, 2, 0},
		"sum{i r} (for i, r < 2: x * r)":                                     {6},
		"m = x if x > 0 else -inf\n    m":                                    {1, 2, 3, -inf},
		"x{i[1:3] → i'}":                                                     {2, 3},
		"x{i[1:] → j} - x{i[:x.i - 1] → j}":                                  {1, 1, -3},
		"(for i < 4, j < 3: 10 * i + j){i[2:] j[:2] → a b}":                  {20, 21, 30, 31},
		"(x{i[1:]} - x{i[:3]}){i → j}":                                       {1, 1, -3},
		"(for i < 4: i){i[2:] → j}":                                          {2, 3},
		"at = argsort{i} x\n    x[i=at{i[2:] → j}]":                          {2, 3},
		"sum{j} x{i[x.i:] → j}":                                              {0},
		"[j: 1, 2.5, 3 > 2]":                                                 {1, 2.5, 1},
		"[j k: [1, 2, 3], [4, 5, 6]][k=1]":                                   {2, 5},
		"[j: x, 0, -x][i=1]":                                                 {2, 0, -2},
		"[j k: [x, 0], [1, 2 * x]][i=2]":                                     {3, 0, 1, 6},
		"[i: 9, x, x{i[2:] → i}, 7]{i → j}":                                  {9, 1, 2, 3, 0, 3, 0, 7},
		"[i: x, 1 > 0]{i → j}":                                               {1, 2, 3, 0, 1},
		"(for i < 5: [i: 9, x]){i → j}":                                      {9, 1, 2, 3, 0},
		"[r i: [x, 5], [6, -x]][i=1]":                                        {2, -1},
		"[r c: [x{i → (r c<2)}, 0], [[c: 7, 8], 9]]":                         {1, 2, 0, 3, 0, 0, 7, 8, 9},
		"for i: [i: 5, 6, 7, 8] + i":                                         {5, 7, 9, 11},
		"sum{i} (x if x > 0 else 1 / 0.0) if any{i} (x < 0) else 5.0":        {5},
	} {
		src := "f(x[i])\n    " + body + "\n"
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
		shapes                        map[string][]int64
		in                            in
		want                          [][]float64
		ops                           map[string]int
	}{
		{name: "each result keeps its declared order", src: "f(x[i j]) → [j i], [i j], float = x, x * 2, x[i=0 j=1]\n", dims: "i=2 j=3", in: in{"x": count(0, 6)},
			want: [][]float64{{0, 3, 1, 4, 2, 5}, {0, 2, 4, 6, 8, 10}, {1}}},
		{name: "a call renames the indices of all results", src: "f(x[i j])\n    a, b = g{i j → p q}(x)\n    a - b\ng(x[i j]) → [j i], [i] = x, x[j=0]\n", dims: "i=2 j=3", in: in{"x": count(0, 6)},
			want: [][]float64{{0, 0, 1, 1, 2, 2}}},
		{name: "a tensor comes apart into its entries", src: "f(x[b r c]) = sum{b} det(x)\ndet(m[r c ...])\n    [r c: [a, b], [c', d]] = m\n    a * d - 2 * b * c'\n", dims: "b=2 r=2 c=2", grad: "x",
			in: in{"x": count(1, 9)}, want: [][]float64{{4 - 12 + 40 - 84}, {4, -6, -4, 1, 8, -14, -12, 5}}, ops: map[string]int{"gather": 0, "scatter": 0}},
		{name: "a record comes apart inside a loop", src: "type P\n    w : [n]float\n    b : float\nf(x[l n], z[l])\n    y = P(w=x, b=z)\n    for n:\n        [l: first, last] = y\n        first.w * last.b + last.w\n", dims: "l=2 n=3",
			in: in{"x": count(1, 7), "z": {10, 100}}, want: [][]float64{{104, 205, 306}}},
		{name: "undeclared results follow the parameters", src: "f(x[b i], w[i o]) = w *i x\n", dims: "b=2 i=2 o=3", in: in{"x": {1, 0, 0, 1}, "w": count(0, 6)}, want: [][]float64{count(0, 6)}},
		{name: "reads that repeat positions add up in the gradient", src: "f(x[b h w], row : [b s]&h, col : [b s]&w) = sum{b s} x[h=row w=col]\n", dims: "b=2 h=2 w=3 s=3", grad: "x",
			in:   in{"x": count(0, 12), "row": {0, 1, 0, 1, 1, 1}, "col": {2, 0, 2, 1, 1, 2}},
			want: [][]float64{{38}, {0, 0, 2, 1, 0, 0, 0, 0, 0, 0, 2, 1}}, ops: map[string]int{"scatter": 1}},
		{name: "clamped reads send their gradient to the edge", src: "f(x[i], at : [k]int) = sum{k} for k: (k + 1) * x[i=at]\n", dims: "i=3 k=4", grad: "x",
			in: in{"x": {1, 2, 3}, "at": {-7, 1, 2, 9}}, want: [][]float64{{1 + 4 + 9 + 12}, {1, 2, 7}}},
		{name: "a comparison with an index is a scatter", src: "f(val[c s], idx : [b s t]int) → [b t v c] = for b t, v < 3, c: sum{s} (val if idx == v else 0)\n", dims: "b=2 t=2 s=3 c=2",
			in:   in{"val": {1, 2, 4, 10, 20, 40}, "idx": {0, -1, 0, 2, 1, 2, 3, 1, 1, 0, 2, 0}},
			want: [][]float64{{3, 30, 4, 40, 0, 0, 0, 0, 0, 0, 6, 60, 0, 0, 2, 20, 4, 40, 6, 60, 1, 10, 0, 0}}, ops: map[string]int{"scatter": 1}},
		{name: "ties go to the first position", src: "f(x[b i]) = argmin{i} x, argmax{i} x, x[i=argmax{i} x]\n", dims: "b=3 i=3", in: in{"x": {-1, 3, 3, 4, 2, 2, -2, -4, 0}},
			want: [][]float64{{0, 1, 1}, {1, 0, 2}, {3, 4, 0}}},
		{name: "smallest", src: "f(x[i]) = smallest{i → r}(x, 2)\n", dims: "i=4", in: in{"x": {0.8, 0.3, 0.3, 0.1}}, want: [][]float64{{3, 1}}, ops: map[string]int{"sort": 1}},
		{name: "at most every entry", src: "f(x[i]) = smallest{i → r}(x, 256)\n", dims: "i=4", in: in{"x": {0.8, 0.3, 0.3, 0.1}}, want: [][]float64{{3, 1, 2, 0}}},
		{name: "odd lengths lose their last entries when pooled", src: "f(a[b z h w]) → [b z' h' w'] = maxpool3d{z h w → z' h' w'}(a)\n", dims: "b=2 z=3 h=5 w=7", in: in{"a": count(0, 210)},
			want: [][]float64{{43, 45, 47, 57, 59, 61, 148, 150, 152, 162, 164, 166}}},
		{name: "a helper changes a length", src: "grow(a[i ...]) → [o ...] = for o < 2 * a.i: a[i=o // 2]\nf(a[h w]) → [h' w'] = grow{w → w'}(grow{h → h'}(a))\n", dims: "h=2 w=3", in: in{"a": count(0, 6)},
			want: [][]float64{{0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5}}},
		{name: "per-example gradients", src: "loss(w[i], x[i]) = (x *i w)^2\nrow_grad(w[i], x[i]) = grad{w}(loss)(w, x)\nf(w[i], x[b i]) → [b i] = for b: row_grad(w, x)\n", dims: "b=2 i=2", in: in{"w": {1, 2}, "x": {1, 1, 0, 3}},
			want: [][]float64{{6, 6, 0, 36}}},
		{name: "loops over records", src: "type P\n    x v : float\nf(p : P, dt)\n    fold s < 3 with q = p:\n        P(x=q.x + dt * q.v, v=q.v - dt * q.x)\n", in: in{"p.x": {1}, "p.v": {0}, "dt": {1}},
			want: [][]float64{{-2}, {-2}}},
		{name: "an array of records", src: "type P\n    x : [i]float\n    v : float\nf(p : P) → [k]P = [k: p, P(x=2 * p.x, v=0)]\n", dims: "i=2", in: in{"p.x": {1, 2}, "p.v": {3}},
			want: [][]float64{{1, 2, 2, 4}, {3, 0}}},
		{name: "items with the index join in the order of the first", src: "f(x[b c p], y[p c b])\n    assert out.c == x.c + y.c + 1\n    [c: x, 0, y]\n", dims: "b=2 p=2", shapes: map[string][]int64{"x": {2, 1, 2}, "y": {2, 2, 2}}, in: in{"x": count(1, 5), "y": count(10, 18)},
			want: [][]float64{{1, 2, 0, 0, 10, 14, 12, 16, 3, 4, 0, 0, 11, 15, 13, 17}}, ops: map[string]int{"gather": 0}},
		{name: "arrays of records join", src: "type P\n    x : [i]float\n    v : float\nf(p : [k]P, q : P) → [k]P\n    assert out.k == p.k + 2\n    [k: q, p, q]\n", dims: "i=2 k=2", in: in{"p.x": {1, 2, 3, 4}, "p.v": {5, 6}, "q.x": {7, 8}, "q.v": {9}},
			want: [][]float64{{7, 8, 1, 2, 3, 4, 7, 8}, {9, 5, 6, 9}}},
		{name: "the gradient of joined arrays", src: "f(x[c], y[c'])\n    z = [c: x, y{c' → c}, x]\n    sum{c} for c: (c + 1) * z^2\n", dims: "c=2 c'=1", grad: "x", in: in{"x": {3, 5}, "y": {2}},
			want: [][]float64{{9 + 50 + 12 + 36 + 125}, {6 + 24, 20 + 50}}},
		{name: "the gradient of an array", src: "f(a[i])\n    m = [r c: [a[i=0], 7], [a[i=0] * a[i=1], a[i=1]]]\n    sum{r c} for r c: (r + 2 * c + 1) * m\n", dims: "i=2", grad: "a", in: in{"a": {3, 5}},
			want: [][]float64{{3 + 21 + 30 + 20}, {1 + 10, 6 + 4}}},
		{name: "sums keep the indices along which their input repeats", dims: "m=3 e=4", in: in{"x": {1, 2, 4}, "to": {0, 1, 0, 1}},
			src:  "f(x[m], to : [e]int)\n    y = for t < 2, m < x.m: 1.0\n    y *m x, sum{m} y, mean{m} y, (sum{e} for t < 2, v < 3, e: e if to == v else 0), any{e} for t < 2, v < 3, e: to == v\n",
			want: [][]float64{{7, 7}, {3, 3}, {1, 1}, {2, 4, 0, 2, 4, 0}, {1, 1, 0, 1, 1, 0}}},
		{name: "masked values get no gradient, even where the derivative is infinite", dims: "i=2", grad: "x", in: in{"x": {0, 4}},
			src:  "f(x[i]) = sum{i} (sqrt(x) + x * log(x) + 1 / x + x^0.5 if x > 0 else 0)\n",
			want: [][]float64{{4 + 4*math.Log(4) + 0.25}, {0, 0.5 + math.Log(4) + 1 - 0.0625}}},
		{name: "a masked distance of a point to itself", dims: "i=2 d=2", grad: "x", in: in{"x": {0, 0, 3, 4}},
			src:  "f(x[i d])\n    y = x{i → j}\n    sum{i j} for i j: sqrt(sum{d} (x - y)^2) if i ≠ j else 0\n",
			want: [][]float64{{10}, {-1.2, -1.6, 1.2, 1.6}}},
		{name: "values that nothing reads get no gradient", dims: "i=2 j=1", grad: "x", in: in{"x": {0, 4}, "k": {1}},
			src:  "f(x[i], k : [j]&i)\n    y = sqrt(x)\n    y[i=1] + max{i} y + (sum{j} for j < k.j: y[i=j + 1]) + sum{j} y[i=k]\n",
			want: [][]float64{{8}, {0, 1}}},
		{name: "steps that nothing reads get no gradient", dims: "i=2", grad: "x", in: in{"x": {0, 4}},
			src:  "f(x[i])\n    path = scan t < 3 with y = x:\n        sqrt(y)\n    sum{i} for i: path[t=0] if i > 0 else 0\n",
			want: [][]float64{{2}, {0, 0.25}}},
		{name: "integers set lengths", src: "f(n : int) = for i < n, j < 2: i^2 - 2 * j + 3\n", static: "n=3", want: [][]float64{{3, 1, 4, 2, 7, 5}}},
		{name: "a masked window is a convolution", src: "f(x[p], g[k]) = for p < x.p: sum{k} for k: (x[p=p + k - 1] if 0 ≤ p + k - 1 < x.p else 0) * g\n", dims: "p=4 k=3", in: in{"x": {1, 2, 3, 4}, "g": {1, 10, 100}},
			want: [][]float64{{210, 321, 432, 43}}, ops: map[string]int{"convolution": 1}},
		{name: "the gradient of a remainder", src: "f(x[i], y[i]) = sum{i} x % y\n", dims: "i=3", grad: "y", in: in{"x": {7, -7, 7.5}, "y": {3, 3, -2}}, want: [][]float64{{1 + 2 - 0.5}, {-2, 3, 4}}},
		{name: "ties in a window share its gradient one axis at a time", dims: "h=3 w=3", grad: "x", in: in{"x": {1, 1, 0, 1, 0, 0, 0, 0, 0}}, ops: map[string]int{"gather": 0},
			src:  "f(x[h w]) = sum{h' w'} max{u v} for h' < 2, w' < 2, u < 2, v < 2: x[h=h' + u w=w' + v]\n",
			want: [][]float64{{3}, {0.25, 1.5, 0, 1.25, 0.25, 0.25, 0, 0.25, 0.25}}},
		{name: "a branch that is not taken costs nothing", dims: "k=3 m=2 n=2", ops: map[string]int{"if": 1}, in: in{"x": {1, 2, 3, 4}, "on": {1, 0, 1}},
			src:  "type P\n    a b : [n]float\npair(x[m n], k)\n    y = sum{m} (x + k)^2\n    P(a=y, b=y * y)\nf(x[m n], on : [k]int) = total(run(x, on))\ntotal(p : P) = sum{n} (p.a + p.b)\nrun(x[m n], on : [k]int)\n    fold k with p = 0:\n        p + pair(x, k + 1) if on > 0 else p\n",
			want: [][]float64{{9916}}},
		{name: "a branch picks the result of an earlier one", dims: "i=2 j=2", ops: map[string]int{"if": 2}, in: in{"x": {0, 0}, "y": {1, 2, 3, 4}, "s": {-1}},
			src:  "f(x[i], y[i j], s)\n    a = 1 if s > 0 else sum{i j} y * exp(x)\n    a if a > 0.5 else sum{i j} y^2 + a\n",
			want: [][]float64{{10}}},
		{name: "its gradient", dims: "k=3 m=2 n=2", in: in{"x": {1, 2, 3, 4}, "on": {1, 0, 1}}, grad: "x",
			src:  "type P\n    a b : [n]float\npair(x[m n], k)\n    y = sum{m} (x + k)^2\n    P(a=y, b=y * y)\nf(x[m n], on : [k]int) = total(run(x, on))\ntotal(p : P) = sum{n} (p.a + p.b)\nrun(x[m n], on : [k]int)\n    fold k with p = 0:\n        p + pair(x, k + 1) if on > 0 else p\n",
			want: [][]float64{{9916}, {1004, 1904, 1588, 2776}}},
		{name: "a gradient takes one argument, even if others or the function compute the same", in: in{"z": {3}},
			src:  "g(y, z) = y * (2 * z)\nh(y, z) = y * 5.0 * z\nf(z) = grad{y}(g)(2 * z, z), grad{y}(g)(z, 2 * z), grad{y}(g)(z, z), grad{y}(h)(5.0, z)\n",
			want: [][]float64{{6}, {12}, {6}, {15}}},
		{name: "a loop written twice runs once, and so does its gradient", in: in{"x": {2}}, grad: "x", ops: map[string]int{"while": 2},
			src: "pow(x) = fold t < 3 with y = x: y * x\nf(x) = pow(x)^2 + pow(x)\n", want: [][]float64{{256 + 16}, {8*128 + 32}}},
		{name: "a function and its gradient share a loop", in: in{"x": {2}}, ops: map[string]int{"while": 2},
			src: "pow(x) = fold t < 3 with y = x: y * x\nf(x) = pow(x), grad{x}(pow)(x)\n", want: [][]float64{{16}, {32}}},
		{name: "loops that differ stay apart", in: in{"x": {2}}, ops: map[string]int{"while": 5},
			src: "f(x)\n    a = fold t < 3 with y = x: y * x\n    b = fold t < 3 with y = x: y + x\n    c = fold t < 2 with y = x: y * x\n    d = fold t < 3 with y = x: fold s < 2 with z = y: z * (t + 1) + s\n    a, b, c, d\n", want: [][]float64{{16}, {8}, {8}, {118}}},
		{name: "several kernels filter one dimension at a time", dims: "y=2 x=3 u=3 v=3", grad: "a", in: in{"a": count(1, 7), "g": {1, 2, 1}, "h": {1, 0, -1}},
			src:  "f(a[y x], g[u], h[v]) = sum{y x} blur(a, g, h) * a\nblur(a[y x], g[u], h[v]) = for y < a.y, x < a.x: sum{u v} for u v: (a[y=y + u - 1 x=x + v - 1] if 0 ≤ y + u - 1 < a.y and 0 ≤ x + v - 1 < a.x else 0) * g * h\n",
			want: [][]float64{{0}, {0, 0, 0, 0, 0, 0}}, ops: map[string]int{"convolution": 4}},
	} {
		files := load(t, "", c.src)
		p := compiled(t, files, "f", compile.Options{Float: "f64", Grad: c.grad, Dims: parseDims(t, c.dims), Shapes: c.shapes, Static: parseDims(t, c.static)})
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

// pullback runs the two programs that Split makes, on inputs and a gradient ("ct.…") for each floating result.
func pullback(t *testing.T, files []*syntax.File, fn string, o compile.Options, in map[string][]float64) (*compile.Module, map[string][]float64) {
	t.Helper()
	o.Split = true
	forward := compiled(t, files, fn, o)
	c, _ := client()
	backward, err := Load(c, forward.Backward)
	if err != nil {
		t.Fatal(err, "\n", forward.Backward.MLIR)
	}
	t.Cleanup(backward.Destroy)
	all := maps.Clone(in)
	for i, x := range run(t, forward, in) {
		all[forward.Outputs[i].Path] = x
	}
	for i, x := range run(t, backward, all) {
		all[backward.Outputs[i].Path] = x
	}
	return forward.Module, all
}

// A backward pass that repeats steps draws the numbers of the forward pass, though JAX has no integers of 64 bits to hand it the seed.
func TestSeedsSurvive(t *testing.T) {
	for _, src := range []string{
		"noisy(x[i], seed : int)\n    key = hash(seed, 7)\n    y = fold s < 3 with y = x:\n        noise = for i < x.i: normal(hash(key, s, i))\n        tanh(y * noise)\n    sum{i} y\n",
		"noisy(x[i])\n    y = fold s < 3 with y = x:\n        noise = for i < x.i: normal()\n        tanh(y * noise)\n    sum{i} y\n",
	} {
		files := load(t, "", src)
		in := map[string][]float64{"x": {0.3, -0.5, 0.8, 1.1}, "seed": {5}, "ct.out": {1}}
		o := compile.Options{Dims: map[string]int64{"i": 4}, Float: "f64", Grad: "x"}
		want := run(t, compiled(t, files, "noisy", o), in)[1]
		o.Grad, o.Short = "", true
		for _, text := range []string{"noisy/y: save", "noisy/y: recompute"} {
			o.Plan = planned(t, text)
			if _, got := pullback(t, files, "noisy", o, in); !near(got["grad.x"], want) {
				t.Errorf("with %s, the gradient is %v, want %v", text, got["grad.x"], want)
			}
		}
	}
}

// A pullback takes a gradient for each floating result and returns one for each floating parameter.
func TestPullback(t *testing.T) {
	files := load(t, "", "type P\n    w b : [k]float\nf(p : P, x[n k], at : [n]&k) = (x * p.w)[k=at], at + 1, P(w=2 * p.w, b=x[n=0])\ncount(at : [n]int) = sum{n} at\n")
	o := compile.Options{Dims: map[string]int64{"n": 2, "k": 2}}
	in := map[string][]float64{"p.w": {1, 2}, "p.b": {5, 5}, "x": {3, 4, 5, 6}, "at": {1, 0}, "ct.out_0": {1, 10}, "ct.out_2.w": {100, 200}, "ct.out_2.b": {7, 8}}
	want := map[string][]float64{"out_0": {8, 5}, "out_1": {2, 1}, "out_2.w": {2, 4}, "out_2.b": {3, 4}, "grad.p.w": {250, 404}, "grad.p.b": {0, 0}, "grad.x": {7, 10, 10, 0}}
	for _, o.Short = range []bool{false, true} {
		m, got := pullback(t, files, "f", o, in)
		for path, x := range want {
			if !near(got[path], x) {
				t.Errorf("%s is %v, want %v", path, got[path], x)
			}
		}
		if wide := m.Inputs[3].DType == "i64" && m.Outputs[1].DType == "i64"; wide == o.Short || m.Results != 4 {
			t.Errorf("%d results, inputs %v, outputs %v", m.Results, m.Inputs, m.Outputs)
		}
	}
	// Without a floating parameter, there is nothing to return.
	if m, _ := pullback(t, files, "count", o, map[string][]float64{"at": {1, 0}}); len(m.Backward.Outputs) != 0 {
		t.Errorf("count has gradients %v", m.Backward.Outputs)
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
		o.Plan = planned(t, c.rule)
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
}

// The gradient of a product multiplies in the same formats as the product. A CPU gets wider operands, with the same results.
func TestGradientFormats(t *testing.T) {
	files := load(t, "", "f(x[b i], w[i o]) = sum{b o} (x *i w)^2\n")
	in := map[string][]float64{"x": {1, 2, 3, -1, -2, -3}, "w": {1, 0, 0, 1, 1, 1}}
	types := regexp.MustCompile(`dot_general.*: \(tensor<[0-9x]*x(\w+)>, tensor<[0-9x]*x(\w+)>\) -> tensor<[0-9x]*x(\w+)>`)
	for rule, want := range map[string]string{
		"*: compute bf16; accumulate f32":  "bf16 bf16 f32",
		"*: compute bf16; accumulate bf16": "bf16 bf16 bf16",
		"*: compute bf16; accumulate f64":  "f64 f64 f64",
		"*: f32":                           "f32 f32 f32",
	} {
		for arg, grad := range map[string][]float64{"x": {8, 10, 18, -8, -10, -18}, "w": {16, 20, 32, 40, 48, 60}} {
			o := compile.Options{Float: "f32", Grad: arg, Dims: map[string]int64{"b": 2, "i": 3, "o": 2}, Plan: planned(t, rule), GPU: true}
			products := types.FindAllStringSubmatch(compiled(t, files, "f", o).MLIR, -1)
			if len(products) != 2 {
				t.Errorf("%s: %d products", rule, len(products))
			}
			for _, m := range products {
				if got := strings.Join(m[1:], " "); got != want {
					t.Errorf("%s: a product for %s in %s, want %s", rule, arg, got, want)
				}
			}
			o.GPU = false
			if got := run(t, compiled(t, files, "f", o), in); !near(got[1], grad) {
				t.Errorf("%s: the gradient of %s is %v, want %v", rule, arg, got[1], grad)
			}
		}
	}
}

// The gradient of a repeated value adds up in 32 bits, also when the value has 16.
func TestGradientSums(t *testing.T) {
	files := load(t, "", "f(x[b i], w[i]) = sum{b i} (x + w)^2\n")
	o := compile.Options{Float: "f32", Grad: "w", Dims: map[string]int64{"b": 300, "i": 1}, Plan: planned(t, "*: storage bf16; compute bf16; accumulate f32")}
	p := compiled(t, files, "f", o)
	if m := regexp.MustCompile(`stablehlo.reduce.*xbf16>`).FindString(p.MLIR); m != "" {
		t.Errorf("a sum in 16 bits: %s", m)
	}
	x := make([]float64, 300)
	for i := range x {
		x[i] = 1
	}
	if got := run(t, p, map[string][]float64{"x": x, "w": {0}}); !near(got[1], []float64{600}) {
		t.Errorf("the gradient is %v, want 600", got[1])
	}
}

// Attention in 16 bits becomes calls of functions, forward and backward, with the results of the 32-bit program up to rounding.
func TestFusedAttention(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	half := "f/y: storage bf16; compute bf16; accumulate f32\n"
	for _, c := range []struct {
		name, body, plan string
		q, k, v, b       []int64 // b is a bias, if there is one
		calls            int     // forward and backward together
	}{
		{"heads", "f(q[b t h d], k[b s h d], v[b s h d])\n    y = attn(q, k, v)\n    sum{b t h d} (y + 1)^2", half, []int64{2, 5, 3, 8}, []int64{2, 7, 3, 8}, []int64{2, 7, 3, 8}, nil, 2},
		{"no batch", "f(q[t d], k[s d], v[d s])\n    y = attn(q, k, v)\n    sum{t d} (y + 1)^2", half, []int64{5, 8}, []int64{7, 8}, []int64{8, 7}, nil, 2},
		{"space", "f(q[y d b x], k[r c d b], v[b d c r])\n    y = attn(q, k, v)\n    sum{y x b d} (y + 1)^2", half, []int64{4, 8, 2, 3}, []int64{2, 5, 8, 2}, []int64{2, 8, 5, 2}, nil, 2},
		{"turned", "f(q[t d b], k[s d b], v[s b d])\n    y = softmax{s}(0.5 * (k *d q)) *s v\n    sum{t b d} (y + 1)^2", half, []int64{5, 8, 2}, []int64{7, 8, 2}, []int64{7, 2, 8}, nil, 2},
		{"loop", "f(q[t d], k[s d], v[s d])\n    y = fold n < 3 with x = q:\n        x + attn(x, k, v)\n    sum{t d} (y + 1)^2", half, []int64{5, 8}, []int64{7, 8}, []int64{7, 8}, nil, 2},
		{"loop, recomputed", "f(q[t d], k[s d], v[s d])\n    y = fold n < 3 with x = q:\n        x + attn(x, k, v)\n    sum{t d} (y + 1)^2", half + "f/y: recompute\n", []int64{5, 8}, []int64{7, 8}, []int64{7, 8}, nil, 3},
		{"second gradient", "h(q[t d], k[s d], v[s d])\n    y = attn(q, k, v)\n    sum{t d} (y + 1)^2\nf(q[t d], k[s d], v[s d]) = sum{t d} (1 + grad{q}(h)(q, k, v))^2", "h/y: storage bf16; compute bf16; accumulate f32\n", []int64{5, 8}, []int64{7, 8}, []int64{7, 8}, nil, 3},
		{"kept in 32 bits", "f(q[t d], k[s d], v[s d])\n    y = attn(q, k, v)\n    sum{t d} (y + 1)^2", "f/y: compute bf16; accumulate f32\n", []int64{5, 8}, []int64{7, 8}, []int64{7, 8}, nil, 0},
		{"narrow", "f(q[t d], k[s d], v[s d])\n    y = attn(q, k, v)\n    sum{t d} (y + 1)^2", half, []int64{5, 6}, []int64{7, 6}, []int64{7, 6}, nil, 0},
		{"another sum", "f(q[t d], k[s d], v[s d])\n    y = exp(q *d k) *s v / sum{s} exp(q *d k)^2\n    sum{t d} (y + 1)^2", half, []int64{5, 8}, []int64{7, 8}, []int64{7, 8}, nil, 0},
		{"causal", "f(q[b t h d], k[b s h d], v[b s h d])\n    y = attn_masked(q, k, v, for t < q.t, s < k.s: s ≤ t)\n    sum{b t h d} (y + 1)^2", half, []int64{2, 6, 3, 8}, []int64{2, 6, 3, 8}, []int64{2, 6, 3, 8}, nil, 2},
		{"hidden in the first branch", "f(q[t d], k[s d], v[s d])\n    y = softmax{s}(for t s: -inf if s > t + 1 else q *d k) *s v\n    sum{t d} (y + 1)^2", half, []int64{4, 8}, []int64{6, 8}, []int64{6, 8}, nil, 2},
		{"causal with shared keys", "f(q[b t h d g], k[b s h d], v[b s h d])\n    y = attn_masked(q, k, v, for t < q.t, s < k.s: s ≤ t)\n    sum{b t h d g} (y + 1)^2", half, []int64{2, 4, 3, 8, 2}, []int64{2, 4, 3, 8}, []int64{2, 4, 3, 8}, nil, 2},
		{"trained bias", "f(q[b t h d], k[b s h d], v[b s h d], z[s h t])\n    y = softmax{s}(q *d k / 2 + z) *s v\n    sum{b t h d} (y + 1)^2", half, []int64{2, 6, 3, 8}, []int64{2, 4, 3, 8}, []int64{2, 4, 3, 8}, []int64{4, 3, 6}, 2},
		{"bias inside a factor, and a mask", "f(q[t d], k[s d], v[s d], z[t s])\n    y = softmax{s}(for t s: 0.5 * (z - q *d k) if s ≠ t else -inf) *s v\n    sum{t d} (y + 1)^2", half, []int64{4, 8}, []int64{4, 8}, []int64{4, 8}, []int64{4, 4}, 2},
		{"bias of positions, in a loop", "f(q[t d], k[s d], v[s d])\n    y = fold n < 3 with x = q:\n        x + softmax{s}(for t s: x *d k - 0.5 * abs(t - s)) *s v\n    sum{t d} (y + 1)^2", half, []int64{4, 8}, []int64{6, 8}, []int64{6, 8}, nil, 2},
		{"tiny scores", "f(q[t d], k[s d], v[s d])\n    y = softmax{s}(-1e-5 * (q *d k)) *s v\n    sum{t d} (y + 1)^2", half, []int64{5, 8}, []int64{7, 8}, []int64{7, 8}, nil, 2},
		{"a product as bias", "f(q[t d], k[s d], v[s d], z[d])\n    y = softmax{s}(k *d z + q *d k) *s v\n    sum{t d} (y + 1)^2", half, []int64{4, 8}, []int64{6, 8}, []int64{6, 8}, []int64{8}, 2},
		{"second gradient of a bias", "h(q[t d], k[s d], v[s d], z[t s])\n    y = softmax{s}(q *d k + z) *s v\n    sum{t d} (y + 1)^2\nf(q[t d], k[s d], v[s d], z[t s]) = sum{t s} (1 + grad{z}(h)(q, k, v, z))^2", "h/y: storage bf16; compute bf16; accumulate f32\n", []int64{4, 8}, []int64{6, 8}, []int64{6, 8}, []int64{4, 6}, 3},
		{"own block and a margin", "f(q[t d], k[t d], v[t d])\n    far = for p < 2, s < 8: 4 * p + s - 2\n    at  = clamp(far, 0, 7)\n    ask = for p < 2, t < 4: q[t=4 * p + t]\n    y = softmax{s}(for p t s: ask *d k[t=at] if 0 ≤ far < 8 and abs(t + 2 - s) ≤ 2 else -inf) *s v[t=at]\n    sum{p t d} (y + 1)^2", half, []int64{8, 8}, []int64{8, 8}, []int64{8, 8}, nil, 2},
	} {
		files := load(t, "", "index\n    r c : Position\n    d   : Channel\n\n"+c.body+"\n")
		in, shapes := map[string][]float64{}, map[string][]int64{"q": c.q, "k": c.k, "v": c.v}
		if c.b != nil {
			shapes["z"] = c.b
		}
		for _, name := range slices.Sorted(maps.Keys(shapes)) {
			n := int64(1)
			for _, d := range shapes[name] {
				n *= d
			}
			for range n {
				in[name] = append(in[name], rng.NormFloat64())
			}
		}
		for arg := range shapes {
			o := compile.Options{Float: "f32", Grad: arg, Shapes: shapes, CuDNN: true}
			want := run(t, compiled(t, files, "f", o), in)
			o.Plan = planned(t, c.plan)
			p := compiled(t, files, "f", o)
			if n := strings.Count(p.MLIR, "func.call @tensy.attention"); n != c.calls {
				t.Errorf("%s: %d calls for the gradient of %s, want %d", c.name, n, arg, c.calls)
			}
			for _, call := range regexp.MustCompile(`func\.call @tensy\.attention.*loc\((#loc\d+)\)`).FindAllStringSubmatch(p.MLIR, -1) {
				if path := regexp.MustCompile(call[1] + ` = loc\("(.*)"\)`).FindStringSubmatch(p.MLIR); !strings.Contains(path[1]+"/", "/y/") {
					t.Errorf("%s: a call for the gradient of %s has the path %s", c.name, arg, path[1])
				}
			}
			got := run(t, p, in)
			for i := range want {
				off, size := 0.0, 0.0
				for j, w := range want[i] {
					off, size = off+(got[i][j]-w)*(got[i][j]-w), size+w*w
				}
				if off = math.Sqrt(off / size); off > 0.02 {
					t.Errorf("%s: result %d for %s is off by %.3f", c.name, i, arg, off)
				}
			}
		}
	}
}

// A plan can require one call, and then says what is in the way, also for a CPU.
func TestRequiredFusion(t *testing.T) {
	files := load(t, "", "index\n    d e : Channel\n\nf(q[t d], k[s d], v[s e])\n    y = attn(q, k, v)\n    sum{t e} y^2\ng(q[t d], k[s d], v[s d]) = sum{t d} tanh(softmax{s}(3 * tanh(q *d k)) *s v)\nmain(x[t d]) = f(x, x{t → s}, x{t d → s e}) + mean{t d} x\nh(q[t d], k[s d], v[s d]) = sum{t d} (softmax{s}(for t s: q *d k if s ≤ t else -1e9) *s v)\n")
	for _, c := range []struct {
		name, plan string
		dims       map[string]int64
		want       string
	}{
		{"f", "f: bf16; accumulate f32; fused", map[string]int64{"t": 5, "s": 7, "d": 8, "e": 8}, ""},
		{"main", "attn: bf16; accumulate f32; fused", map[string]int64{"t": 5, "d": 8}, ""},
		{"f", "attn: fused", map[string]int64{"t": 5, "s": 7, "d": 8, "e": 8}, "a.plan:1:1: 'f/y/attn' is not one call of cuDNN: its queries, keys, weights and values have to be stored and computed in bf16"},
		{"f", "*: storage bf16; compute bf16; accumulate f32\nf/y: storage f32\n**: fused", map[string]int64{"t": 5, "s": 7, "d": 8, "e": 8}, "a.plan:3:1: 'f/y/attn' is not one call of cuDNN: its queries, keys, weights and values have to be stored and computed in bf16"},
		{"f", "attn: compute bf16; accumulate f32; fused", map[string]int64{"t": 5, "s": 7, "d": 8, "e": 8}, "a.plan:1:1: 'f/y/attn' is not one call of cuDNN: its queries, keys, weights and values have to be stored and computed in bf16"},
		{"f", "f: bf16; accumulate f32; fused", map[string]int64{"t": 5, "s": 7, "d": 8, "e": 16}, "a.plan:1:1: 'f/y/attn' is not one call of cuDNN: its values have 16 channels, and its queries and keys 8"},
		{"f", "f: bf16; accumulate f32; fused", map[string]int64{"t": 5, "s": 7, "d": 12, "e": 12}, "a.plan:1:1: 'f/y/attn' is not one call of cuDNN: its queries and keys have 12 channels, and cuDNN takes a multiple of 8 up to 120"},
		{"g", "g: bf16; accumulate f32; fused", map[string]int64{"t": 5, "s": 7, "d": 8}, "a.plan:1:1: 'g' is not one call of cuDNN: its scores go through 'tanh', and may only be a product times a number, plus a bias, with a mask"},
		{"h", "h: bf16; accumulate f32; fused", map[string]int64{"t": 5, "s": 7, "d": 8}, "a.plan:1:1: 'h' is not one call of cuDNN: its mask has to give hidden pairs a score of -inf"},
		{"main", "main: bf16\nmean: fused", map[string]int64{"t": 5, "d": 8}, "a.plan:2:1: 'mean' matches no attention"},
	} {
		for _, gpu := range []bool{false, true} {
			got := ""
			m, err := compile.Compile(files, c.name, compile.Options{Dims: c.dims, Plan: planned(t, c.plan), CuDNN: gpu})
			if err != nil {
				got = err.Error()
			} else if !m.Fused || !strings.Contains(m.Summary, "/y/attn") || !strings.Contains(m.Summary, "one call of cuDNN") {
				t.Errorf("%s: the summary does not tell that attention is fused:\n%s", c.name, m.Summary)
			}
			if got != c.want {
				t.Errorf("%q for %s gives\n%s\nnot\n%s", c.plan, c.name, got, c.want)
			}
		}
	}
}

// The first name of an unpacking stands for its whole expression, and each name has a storage format of its own.
func TestUnpackedFormats(t *testing.T) {
	files := load(t, "", "f(x[i j], w[j k])\n    [i: a, b] = x *j w\n    a - b\n")
	o := compile.Options{Dims: map[string]int64{"i": 2, "j": 3, "k": 5}, Plan: planned(t, "f/a: storage bf16; compute bf16; accumulate bf16")}
	m, err := compile.Compile(files, "f", o)
	if err != nil {
		t.Fatal(err)
	}
	if dot := regexp.MustCompile(`dot_general.*`).FindString(m.MLIR); !strings.Contains(dot, "-> tensor<2x5xbf16>") {
		t.Errorf("the product ignores the plan: %s", dot)
	}
	o.Plan = planned(t, "f/b: storage bf16; compute bf16; accumulate bf16")
	if m, err = compile.Compile(files, "f", o); err != nil {
		t.Fatal(err)
	}
	if dot := regexp.MustCompile(`dot_general.*`).FindString(m.MLIR); strings.Contains(dot, "bf16") || !strings.Contains(m.MLIR, "tensor<5xbf16>") {
		t.Errorf("the plan for the second name covers more or less than its storage:\n%s", m.MLIR)
	}
}

// GPUs share out the first axis of fused attention, so it holds the examples and not the blocks that a gather cuts.
func TestExamplesApart(t *testing.T) {
	files := load(t, "", "f(q[b t c], k[b t c])\n    q' = for p < 2, u < 4: q[t=4 * p + u]\n    k' = for p < 2, s < 8: k[t=clamp(4 * p + s - 2, 0, 7)]\n    softmax{s}(3 * (q' *c k')) *s k'\n")
	m, err := compile.Compile(files, "f", compile.Options{Dims: map[string]int64{"b": 6, "t": 8, "c": 8}, Plan: planned(t, "f: bf16; accumulate f32; fused"), CuDNN: true})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(m.MLIR, "@tensy.attention_6x2x4x8x8_") {
		t.Errorf("the axis with the 6 examples does not come first:\n%s", m.MLIR)
	}
}

func planned(t *testing.T, text string) plan.Plan {
	p, errs := plan.Parse("a.plan", text)
	if len(errs) > 0 {
		t.Fatal(errs[0])
	}
	return p
}

// A check names the first value that goes wrong and its step, and is silent about what the program leaves out or means.
func TestChecks(t *testing.T) {
	src := `index
    d e : Channel

size(x[i]) = sqrt(sum{i} x^2)
loss(x[i]) = size(x) + sum{i} x
steps(x[i])
    y = fold s < 3 with y = x:
        z = fold r < 4 with z = y: z / (4 * s + r - 6)
        z + 1
    sum{i} y
grow(x[i]) = sum{i} fold s < 9 with y = x: exp(y)
count(n : int) = fold s < 60 with k = n: 3 * k
total(k[i]int) = sum{i} k
wide(k[i]int) = k * 65536 * 65536
draw(n : int) = sum{i} for i < 4: rand(hash(n, i))
hidden(x[i]) = sum{i} (log(x) + 1 / x if x > 0 else 0)
branch(x[i], n) = sum{i} (inner(x, n) if n > 0 else x)
inner(x[i], n) = sum{i} (x / n) + x
masked(q[t d], k[s d], v[s d]) = sum{t d} attn_masked(q, k, v, for t < q.t, s < k.s: s ≤ t)
best(x[i])
    fold i with m = -inf: x[i=i] if x[i=i] > m else m
largest(x[i]) = max{i} (x if x > 0 else -inf)
pick(x[i], k[j]&i) = sum{j} x[i=k]
parts(k[i]int) = sum{i} (7 // k + 7 % k)
rest(k[i]int) = sum{i} 7 % k
some(k[i]int) = sum{i} (7 % k if k > 0 else 0)
`
	files := load(t, "", src)
	for _, c := range []struct {
		fn, plan, grad string
		x              []float64
		want           string
	}{
		{"loss", "*: check", "", []float64{3, 4}, ""},
		{"loss", "*: check", "", []float64{3, math.NaN()}, "the input x is NaN"},
		{"loss", "size: check", "", []float64{3, math.NaN()}, "loss/size is NaN"},
		{"loss", "*: check", "", []float64{1e30, 1}, "loss/size is infinite"},
		{"loss", "*: check", "x", []float64{3, 4}, ""},
		{"loss", "*: check", "x", []float64{0, 0}, "the backward pass of loss/size is NaN"},
		{"steps", "*: check", "", []float64{1, 1}, "steps/y/z is infinite at step 1 of steps/y and at step 2 of steps/y/z"},
		{"steps", "steps: check; recompute", "x", []float64{1, 1}, "steps/y/z is infinite at step 1 of steps/y and at step 2 of steps/y/z"},
		{"grow", "*: check", "", []float64{1, 1}, "grow is infinite at step 3 of grow"},
		{"grow", "*: check", "x", []float64{-90, -90}, "grow is infinite at step 5 of grow"},
		{"count", "*: check", "", []float64{1}, "count needs more than 64 bits at step 39 of count"},
		{"total", "*: check", "", []float64{1 << 30, 1 << 30}, ""},
		{"total", "*: check", "", []float64{1 << 62, 1 << 62}, "total needs more than 64 bits"},
		{"wide", "*: check", "", []float64{1 << 20, 1}, ""},
		{"wide", "*: check", "", []float64{1 << 40, 1}, "wide needs more than 64 bits"},
		{"draw", "*: check", "", []float64{1 << 40}, ""},
		{"parts", "*: check", "", []float64{-2, 3}, ""},
		{"parts", "*: check", "", []float64{2, 0}, "parts divides by 0"},
		{"rest", "*: check", "", []float64{0, 2}, "rest divides by 0"},
		{"some", "*: check", "", []float64{0, 2}, ""},
		{"hidden", "*: check", "", []float64{0, 2}, ""},
		{"hidden", "*: check", "x", []float64{-1, 2}, ""},
		{"branch", "*: check", "", []float64{0, 2}, ""},
		{"masked", "*: check", "", []float64{0.5, 2}, ""},
		{"masked", "*: check", "v", []float64{0.5, 2}, ""},
		{"best", "*: check", "", []float64{0.5, 2}, ""},
		{"largest", "*: check", "", []float64{-0.5, 2}, ""},
		{"pick", "*: check", "", []float64{0, 1}, ""},
		{"pick", "*: check", "x", []float64{0, 2}, "the input k has a position outside 0 to 1"},
		{"pick", "pick/k: check", "", []float64{-1, 0}, "the input k has a position outside 0 to 1"},
		{"pick", "pick/x: check", "", []float64{-1, 0}, ""},
	} {
		dims := map[string]int64{"i": 2, "j": 2, "t": 3, "s": 3, "d": 2}
		if c.plan = c.plan + "\n"; c.fn == "count" || c.fn == "draw" {
			dims = map[string]int64{}
		}
		p := compiled(t, files, c.fn, compile.Options{Dims: dims, Grad: c.grad, Plan: planned(t, c.plan)})
		in := map[string][]float64{}
		for i, l := range p.Inputs {
			p.Inputs[i].Count = 0 // as if the numbers were on a device already, where only the program can look at them
			n := int64(1)
			for _, d := range l.Dims {
				n *= d
			}
			for i := range int(n) {
				in[l.Path] = append(in[l.Path], c.x[i%len(c.x)])
			}
		}
		_, err := p.Run(in)
		got := ""
		if err != nil {
			got = err.Error()
		}
		if got != c.want {
			t.Errorf("%s with %q and gradient %q says %q, want %q", c.fn, c.plan, c.grad, got, c.want)
		}
	}
	// The JAX bridge asks for integers of 32 bits and for the backward pass as a program of its own.
	short := compiled(t, files, "total", compile.Options{Dims: map[string]int64{"i": 2}, Short: true, Plan: planned(t, "*: check")})
	if _, err := short.Run(map[string][]float64{"k": {1 << 30, 1 << 30}}); err == nil || err.Error() != "total needs more than 32 bits" {
		t.Errorf("a result outside 32 bits says %v", err)
	}
	split := compiled(t, files, "loss", compile.Options{Dims: map[string]int64{"i": 2}, Split: true, Short: true, Plan: planned(t, "*: check")})
	out, err := split.Run(map[string][]float64{"x": {0, 0}})
	if err != nil {
		t.Fatal(err)
	}
	back := &Program{Module: split.Backward, client: split.client}
	if back.exec, err = CompileStableHLO(back.client, back.MLIR); err != nil {
		t.Fatal(err)
	}
	defer back.Destroy()
	for seed, want := range map[float64]string{1: "the backward pass of loss/size is NaN", math.Inf(1): "the gradient given for out is infinite"} {
		in := map[string][]float64{"x": {0, 0}, "ct.out": {seed}}
		for i, l := range split.Outputs {
			in[l.Path] = out[i]
		}
		if _, err := back.Run(in); err == nil || err.Error() != want {
			t.Errorf("the backward program says %v, want %q", err, want)
		}
	}
}

// A convolution multiplies in 16 bits where a plan asks for that. On a GPU it also rounds its sums, if only the rounded ones are needed.
func TestConvolutionFormats(t *testing.T) {
	files := load(t, "", "f(x[p c], w[u c c']) = sum{p c'} conv(x, w)^2\n")
	in := map[string][]float64{"x": {1, 2, 0, -1, 1, 1, 2, 0}, "w": {1, 0, 0, 1, 1, 1, -1, 0, 2, 0, 0, 1}}
	types := regexp.MustCompile(`stablehlo.convolution.*: \(tensor<[0-9x]*x(\w+)>, tensor<[0-9x]*x(\w+)>\) -> tensor<[0-9x]*x(\w+)>`)
	half, full, double := "bf16 bf16 bf16", "f32 f32 f32", "f64 f64 f64"
	for _, c := range []struct {
		rule        string
		there, back string // the formats on a GPU, forward and backward
		cpu         string
		exact       bool // whether they ask for all bits of f32
	}{
		{"*: storage bf16; compute bf16; accumulate f32", half, half, full, false},
		{"*: compute bf16; accumulate f32", full, half, full, false}, // the result of conv keeps its bits
		{"*: bf16", half, half, half, false},
		{"*: bf16; accumulate f64", double, double, double, false},
		{"*: storage bf16", full, full, full, true},
	} {
		for _, arg := range []string{"x", "w"} {
			o := compile.Options{Float: "f64", Grad: arg, Dims: map[string]int64{"p": 4, "c": 2, "u": 3, "c'": 2}}
			want := run(t, compiled(t, files, "f", o), in)
			o.Float, o.Plan = "f32", planned(t, c.rule)
			for _, o.GPU = range []bool{false, true} {
				p := compiled(t, files, "f", o)
				var got []string
				for _, m := range types.FindAllStringSubmatch(p.MLIR, -1) {
					got = append(got, strings.Join(m[1:], " "))
				}
				formats := []string{c.cpu, c.cpu}
				if o.GPU {
					formats = []string{c.there, c.back}
				}
				if !slices.Equal(got, formats) || strings.Contains(p.MLIR, "HIGHEST") != c.exact {
					t.Errorf("%s, gradient of %s, GPU %v: convolutions in %q, want %q", c.rule, arg, o.GPU, got, formats)
				}
				if outs := run(t, p, in); !slices.EqualFunc(outs, want, near) {
					t.Errorf("%s, gradient of %s, GPU %v: %v, want %v", c.rule, arg, o.GPU, outs, want)
				}
			}
		}
	}
}

// Logs and loops leave the results alone, and formats only round them.
func TestOptions(t *testing.T) {
	files := load(t, "", "f(x[b i], w[i o])\n    h = x *i w\n    y = act(h)\n    fold i < x.i with s = 0:\n        s + sum{b o} y^2\nact(h[...])\n    z = tanh(h)\n    z + 1\ng(x[b i]) = x * 2\nfirst(x[i]) = x[i=0]\n")
	in := map[string][]float64{"x": {1, 2, 3, -1, -2, -3}, "w": {1, 0, 0, 1, 1, 1}}
	o := compile.Options{Float: "f64", Grad: "w", Dims: map[string]int64{"b": 2, "i": 3, "o": 2}}
	want := run(t, compiled(t, files, "f", o), in)

	o.Plan = planned(t, "f/h: log\n**/z[b=1]: log\nf/s: log\nf/h: log rms")
	p := compiled(t, files, "f", o)
	got := run(t, p, in)
	if p.Results != 2 || len(got) != 6 {
		t.Fatalf("%d results, %d outputs", p.Results, len(got))
	}
	if !near(got[2], []float64{4, 5, -4, -5}) || !near(got[3], []float64{math.Sqrt(20.5)}) || !near(got[4], []float64{math.Tanh(-4), math.Tanh(-5)}) || p.Outputs[3].Path != "probe:f/h/rms" || p.Outputs[4].Path != "probe:f/y/act/z[b=1]" {
		t.Errorf("probes %v at %v", got[2:], p.Outputs[2:])
	}
	o.Plan = planned(t, "*: recompute")
	for name, got := range map[string][][]float64{"probed": got, "recomputed": run(t, compiled(t, files, "f", o), in)} {
		if !near(got[0], want[0]) || !near(got[1], want[1]) {
			t.Errorf("%s: %v, want %v", name, got[:2], want)
		}
	}

	o.Plan = planned(t, "*: f32\nf/h: storage bf16; log rms\n**/act: compute f64\n")
	p = compiled(t, files, "f", o)
	got = run(t, p, in)
	if d := math.Abs(got[0][0] - want[0][0]); d == 0 || d > 1e-2*want[0][0] || !strings.Contains(p.MLIR, "bf16") || p.Outputs[0].DType != "f64" {
		t.Errorf("lower precision changes the loss by %v", d)
	}
	if want := math.Sqrt(20.5); got[2][0] != want {
		t.Errorf("the size of f/h is measured as %v and not in the format of the inputs, which gives %v", got[2][0], want)
	}
	for line, want := range map[string]string{
		"f/nothing: f32":      "a.plan:1:1: 'f/nothing' matches no function or variable",
		"f/h: f32; recompute": "a.plan:1:1: 'f/h' matches no loop",
		"f/h: log act2":       "a.plan:1:1: there is no function 'act2'",
		"f/h: log first":      "a.plan:1:1: first cannot measure 'f/h': 'x' of first needs index 'i'",
		"\nf/s[i=3]: log rms": "a.plan:2:1: i=3 is outside 0 to 2",
	} {
		o.Plan = planned(t, line)
		if _, err := compile.Compile(files, "f", o); err == nil || !strings.HasPrefix(err.Error(), want) {
			t.Errorf("%q gives %v, want %s", line, err, want)
		}
	}

	o = compile.Options{Dims: o.Dims, Inspection: &compile.Inspection{}}
	if compiled(t, files, "g", o); len(o.Inspection.Bindings) == 0 {
		t.Error("nothing for the editor")
	}
}

// A probe inside a loop returns the value at every step, or at those it asks for.
func TestLoopProbes(t *testing.T) {
	src := "f(x[i])\n    y = fold s < 3 with a = x:\n        b = a * 2\n        b + s\n    sum{i} y\n" +
		"g(x[i])\n    p, q = fold r < 2 with p = x, q = 0:\n        d = grad{x}(f)(p)\n        c = scan t < 2 with u = p:\n            v = u + 10 * t\n            v\n        c[t=1], q + d\n    (sum{i} p) + sum{i} q\n" +
		"h(x[i])\n    fold s < 3 with a = 0:\n        b = for i: a + x * s\n        b\n" +
		"twin(x[i])\n    d = x * 2\n    d\nk(x[i])\n    twin = for i:\n        d = x * 3\n        d\n    twin + twin(x)\n" +
		"long(x[i])\n    y = fold s < 10 with a = x:\n        b = a + 1\n        b\n    sum{i} y\n"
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
			o.Plan = planned(t, c.probe+": log")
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
		"f/y/b[s=3]":  "s=3 is outside 0 to 2",
		"f/y/b[s=7:]": "s=7: is outside 0 to 2",
		"f/y/b[z=0]":  "there is no index 'z'",
		"k/twin/d":    "'k/twin/d' stands for two values, here and at line 23. Rename one",
	} {
		_, err := compile.Compile(files, probe[:1], compile.Options{Dims: map[string]int64{"i": 2}, Plan: planned(t, probe+": log")})
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s gives %v, want %q", probe, err, want)
		}
	}
}

// A plan chooses for each loop whether its backward pass stores or repeats the steps.
func TestLoopPlans(t *testing.T) {
	files := load(t, "", "f(x[i])\n    a = turn(x)\n    b = fold s < 4 with b = a:\n        sin(b) * a\n    sum{i} b\nturn(x[i])\n    fold s < 5 with y = x:\n        tanh(y) * exp(y)\n")
	in := map[string][]float64{"x": {0.3, -0.2}}
	o := compile.Options{Float: "f64", Grad: "x", Dims: map[string]int64{"i": 2}}
	want := run(t, compiled(t, files, "f", o), in)
	programs := map[string]bool{}
	for text, choices := range map[string]string{
		"":                         "f/a/turn: save\nf/b:      save\n",
		"f: recompute":             "f/a/turn: recompute\nf/b:      recompute\n",
		"*: recompute\nturn: save": "f/a/turn: save\nf/b:      recompute\n",
		"f/a: recompute":           "f/a/turn: recompute\nf/b:      save\n",
	} {
		o.Plan = planned(t, text)
		p := compiled(t, files, "f", o)
		if !strings.HasSuffix(p.Plan.String(), choices) {
			t.Errorf("%q gives\n%s", text, p.Plan)
		}
		if got := run(t, p, in); !near(got[0], want[0]) || !near(got[1], want[1]) {
			t.Errorf("%q changes the result from %v to %v", text, want, got)
		}
		programs[p.MLIR] = true
	}
	if len(programs) != 4 {
		t.Errorf("four plans give %d programs", len(programs))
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

// The backward program reads what the forward one saved and never runs its loop again.
func TestSplit(t *testing.T) {
	src := `f(x[b i], w[i o], at : [b]&o)
    h = x *i w
    y = fold s < 3 with y = h:
        tanh(y) * exp(y)
    y[o=at], at + 1, sum{b o} y^2
g(x[b i], w[i o], at : [b]&o, seed[b], scale)
    y, n, z = f(x, w, at)
    (sum{b} seed * y) + scale * z
`
	files := load(t, "", src)
	dims := map[string]int64{"b": 2, "i": 3, "o": 2}
	in := map[string][]float64{"x": {0.3, -0.2, 0.5, -0.1, 0.4, 0.2}, "w": {0.5, -0.3, 0.2, 0.4, -0.6, 0.1}, "at": {1, 0}, "seed": {0.7, -0.4}, "scale": {1.5},
		"ct.out_0": {0.7, -0.4}, "ct.out_2": {1.5}}
	want := map[string][]float64{}
	for _, wrt := range []string{"x", "w"} {
		want["grad."+wrt] = run(t, compiled(t, files, "g", compile.Options{Float: "f64", Grad: wrt, Dims: dims}), in)[1]
	}
	for _, tc := range []struct {
		name, plan string
		opts       compile.Options
		close      float64
	}{
		{"f64", "", compile.Options{Float: "f64"}, 1e-12},
		{"recompute", "f/y: recompute", compile.Options{Float: "f32", Short: true}, 1e-5},
		{"probes", "f/h: log rms\nf/y/y[s=::2]: log", compile.Options{Float: "f32", Short: true}, 1e-5},
		{"bf16", "*: f32\nf/h: storage bf16", compile.Options{Float: "f32", Short: true}, 0}, // Run cannot pass bf16, which the Python bridges check
	} {
		t.Run(tc.name, func(t *testing.T) {
			o := tc.opts
			o.Dims, o.Split, o.Plan = dims, true, planned(t, tc.plan)
			m := compiled(t, files, "f", o).Module
			for name, text := range map[string]string{"forward": m.MLIR, "backward": m.Backward.MLIR} {
				if n := strings.Count(text, `"stablehlo.while"`); n != 1 {
					t.Errorf("the %s program has %d loops, want 1", name, n)
				}
			}
			if tc.name == "bf16" {
				if !strings.Contains(m.Backward.MLIR, "bf16") {
					t.Error("the backward program reads nothing in bf16")
				}
				return
			}
			_, got := pullback(t, files, "f", o, in)
			for path, xs := range want {
				if !slices.EqualFunc(got[path], xs, func(x, y float64) bool { return math.Abs(x-y) <= tc.close*math.Max(1, math.Abs(y)) }) {
					t.Errorf("%s is %v, want %v", path, got[path], xs)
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
	rematMod, err := compile.Compile(files, "loss", compile.Options{Float: "f32", Grad: "p", Plan: planned(t, "*: recompute"), Dims: dims})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(saveMod.Summary, "ops:") || !strings.Contains(saveMod.Summary, "save") {
		t.Errorf("unexpected save summary:\n%s", saveMod.Summary)
	}
	if !strings.Contains(rematMod.Summary, "recompute") {
		t.Errorf("unexpected remat summary:\n%s", rematMod.Summary)
	}
	scatter := load(t, "", "f(x[v], ds : [e]&v) = for v < x.v: sum{e} (x[v=ds] if ds == v else 0)\n")
	if m, err := compile.Compile(scatter, "f", compile.Options{Float: "f32", Dims: map[string]int64{"v": 512, "e": 512}}); err != nil || !strings.Contains(m.Summary, "scatter=1") {
		t.Errorf("%v: expected one scatter, got:\n%s", err, m.Summary)
	}
}

func TestLocations(t *testing.T) {
	files := load(t, "gpt2", "")
	dims := parseDims(t, "b=2 pos=4 dim=8 h=2 c=4 f=16 vo=16 l=2")
	for _, tc := range []struct {
		name string
		opts compile.Options
	}{
		{"grad", compile.Options{Float: "f32", Grad: "p", Dims: dims}},
		{"split_save", compile.Options{Float: "f32", Split: true, Dims: dims}},
		{"split_recompute", compile.Options{Float: "f32", Split: true, Plan: planned(t, "*: recompute"), Dims: dims}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := compiled(t, files, "loss", tc.opts).Module
			for _, want := range []string{`loc("loss/gpt2/x/block/r/mha/q")`, `loc("loss/gpt2/x/block/mlp")`, `loc("loss/gpt2/x")`} {
				if !strings.Contains(m.MLIR, want) {
					t.Errorf("forward MLIR missing %s", want)
				}
			}
			bwd := m.MLIR
			if m.Backward != nil {
				bwd = m.Backward.MLIR
			}
			for _, want := range []string{`loc("grad/loss/gpt2/x/block/r/mha/q")`, `loc("grad/loss/gpt2/x/block/mlp")`, `loc("grad/loss/gpt2/x")`} {
				if !strings.Contains(bwd, want) {
					t.Errorf("backward MLIR missing %s", want)
				}
			}
		})
	}
}
