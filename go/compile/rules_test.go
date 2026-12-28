package compile

import (
	"maps"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tensy/syntax"
)

// A signature says how long the result is and what has to hold for the lengths of the arguments.
func TestRules(t *testing.T) {
	const lib = `index
    p : Position
pool(x[p ...]) → [q ...]
    |q| = |p| // 2
    |r| = 2
    max{r} for q r: x[p=2 * q + r]
double(x[p ...]) → [q ...]
    |r| = 2
    (for p r: x){(p r) → q}
pairs(x[p ...]) → [q j ...]
    |j| = 2
    x{p → (q j)}
`
	for src, want := range map[string]string{
		"f(x[p], y[q]) = x + for p: y[q=p]":                                            "f(x[p], y[q]) → [p]float",
		"f(x[p], y[q])\n    assert |p| == |q|\n    x":                                  "f(x[p], y[q]) → [p]float where |p| = |q|",
		"f(x[p])\n    |q| = 3\n    for q: 1.0 + x[p=q]":                                "f(x[p]) → [q]float where |q| = 3",
		"f(x[p])\n    assert |p| == 3\n    x":                                          "f(x[p]) → [p]float where |p| = 3",
		"f(x[p]) = x - [p: 0, 9.8]":                                                    "f(x[p]) → [p]float where |p| = 2",
		"f(x[p]) = [i j: [x, 0], [1, x]]":                                              "f(x[p]) → [p i j]float where |i| = 2 and |j| = 2",
		"f(x[n])\n    |a| = 2\n    |b| = |n| // 2\n    assert |a| * |b| == |n|\n    x": "f(x[n]) → [n]float where |n| % 2 = 0",
		// lengths of the result
		"f(x[p]) = pool(x)": "f(x[p]) → [q]float where |q| = |p| // 2",
		"f(x[p], k : int)\n    |s| = (|p| - k) // 2 + 1\n    for s: x[p=s]":    "f(x[p], k : int) → [s]float where |s| = (|p| - k) // 2 + 1",
		"f(x[p], k : int)\n    |s| = k if k < |p| else |p|\n    for s: x[p=s]": "f(x[p], k : int) → [s]float where |s| = min(k, |p|)",
		"f(x[a b]) = x{(a b) → c}":                                             "f(x[a b]) → [c]float where |c| = |a| * |b|",
		"f(x[p]) = double{q → s}(double(x))":                                   "f(x[p]) → [s]float where |s| = 4 * |p|",
		"f(x[p]) = pool{q → s}(double(x))":                                     "f(x[p]) → [s]float where |s| = |p|",
		"f(x[p]) = pairs(x)":                                                   "f(x[p]) → [q j]float where |p| = 2 * |q| and |j| = 2",
		"f(x[p]) = x{p[2:5] → q}":                                              "f(x[p]) → [q]float where |q| = 3 and |p| ≥ 5",
		"f(x[p]) = x{p[1:] → q} - x{p[:|p| - 1] → q}":                          "f(x[p]) → [q]float where |q| = |p| - 1",
		"f(x[p], y[q]) = x{p[:|q|] → q} + y":                                   "f(x[p], y[q]) → [q]float where |p| ≥ |q|",
		"f(x[t], y[s], z[m]) = x{t[|s|:] → m} * z + sum{s} y":                  "f(x[t], y[s], z[m]) → [m]float where |m| = |t| - |s|",
		"f(x[t], n : int) = pool(x{t[n:] → p})":                                "f(x[t], n : int) → [q]float where |q| = (|t| - n) // 2",
		"f(x[p], w[r]) = x{p → (q r)}":                                         "f(x[p], w[r]) → [r q]float where |p| = |q| * |r|",
		"f(x[p])\n    |j| = 3\n    x{p → (q j)}":                               "f(x[p]) → [q j]float where |p| = 3 * |q| and |j| = 3",
		// lengths that must divide, although no index of the result shows it
		"f(x[p]) = sum{q j} pairs(x)":                                                        "f(x[p]) → float where |p| % 2 = 0",
		"f(x[p]) = x + double{p → p}(pool{p → p}(x))":                                        "f(x[p]) → [p]float where |p| % 2 = 0",
		"f(x[p]) = x + double{p → p}(double{p → p}(pool{p → p}(pool{p → p}(x))))":            "f(x[p]) → [p]float where |p| % 4 = 0",
		"f(x[p])\n    y = pool(x)\n    x + double{q → p}(y + double{s → q}(pool{q → s}(y)))": "f(x[p]) → [p]float where |p| % 4 = 0",
		// what assertions state
		"f(x[p], w[k])\n    assert |k| % 2 == 1\n    x * sum{k} w":       "f(x[p], w[k]) → [p]float where |k| % 2 = 1",
		"f(x[p], y[q], z[r])\n    assert |p| + |q| == |r|\n    sum{p} x": "f(x[p], y[q], z[r]) → float where |r| = |p| + |q|",
		"f(x[p], k : int)\n    assert 0 < k ≤ |p|\n    x":                "f(x[p], k : int) → [p]float where 0 < k and k ≤ |p|",
	} {
		r := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", src+"\n")})
		if len(r.Errors) > 0 || r.Shown["f"] != want {
			t.Errorf("%s\n  gives %s %v\n  want  %s", src, r.Shown["f"], r.Errors, want)
		}
	}
}

// The compiler accepts real lengths exactly if they follow the rules, for every function in the examples.
// Positions outside an index and negative lengths are other mistakes.
func TestRulesHold(t *testing.T) {
	paths, _ := filepath.Glob("../../examples/*.tensy")
	var files []*syntax.File
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, syntax.Parse(p, string(src)))
	}
	rnd := rand.New(rand.NewSource(1))
	accepted, rejected := 0, 0
	for _, file := range files {
		for _, fn := range file.Funcs {
			a := newSampler(nil)
			newReport(files).fitted(files, fn, a)
			b := newSampler(a)
			newReport(files).fitted(files, fn, b)
			if _, err := trace(files, fn, b); err != nil {
				t.Errorf("%s: %v", fn.ID, err)
			}
			rules, own := rules(files, fn, a, b)
			random := func() int64 { return int64(1+rnd.Intn(40)) * []int64{1, 2, 16, 48}[rnd.Intn(4)] }
			for range 3 {
				s := newSampler(nil)
				keys := slices.DeleteFunc(slices.Sorted(maps.Keys(a.value)), func(k string) bool { return k[0] == '-' })
				for _, k := range keys {
					for n := random(); s.value[k] == 0; n = random() {
						if !slices.Contains(slices.Collect(maps.Values(s.value)), n) {
							s.value[k] = n
						}
					}
				}
				if len(keys) == 0 || newReport(files).fitted(files, fn, s) != nil {
					continue
				}
				for change := range 4 {
					lengths := maps.Clone(s.value)
					if change > 0 {
						// Give one index another length, also in the records where it has the same letter and length.
						letter := func(k string) string { return k[strings.LastIndex(k, "/")+1:] }
						k, n := keys[rnd.Intn(len(keys))], random()
						for q := range lengths {
							if letter(q) == letter(k) && lengths[q] == s.value[k] {
								lengths[q] = n
							}
						}
					}
					at := maps.Clone(s.given)
					for k, n := range newCompiler(files).file(file.Path).sizes {
						at["|"+k+"|"] = n
					}
					for k, n := range lengths {
						if name, ok := visible(k); ok {
							at[name] = n
						} else if group, ok := strings.CutSuffix(k, "|0"); ok {
							lengths[group] = n
						}
					}
					c := newCompiler(files)
					c.opts, c.lengths = Options{Float: "f32", Static: s.given}, lengths
					v, err := c.attempt(fn)
					if err == nil {
						m := newSampler(nil)
						m.measure(v)
						for k, n := range m.result {
							at["|"+k+"|"] = n
						}
					}
					broken := ""
					for i, f := range rules {
						if n, ok := f.value(at); (err == nil || i >= own) && (!ok || n == 0) {
							broken = f.String()
						} else if err != nil && i < own && f.parts[1].op == "*" {
							// Without a result, |p| = 2 * |q| still says that |p| is even.
							for _, by := range f.parts[1].parts {
								if n, ok := build("%", f.parts[0], by).value(at); ok && n != 0 {
									broken = f.String()
								}
							}
						}
					}
					other := err != nil && (strings.Contains(err.Msg, "outside index") || strings.Contains(err.Msg, "would be -"))
					if err == nil && broken != "" {
						t.Errorf("%s accepts lengths that break the rule %s: %v", fn.ID, broken, at)
					} else if err != nil && broken == "" && !other {
						t.Errorf("%s follows its rules, but the compiler says: %s", fn.ID, err.Msg)
					}
					if err == nil {
						accepted++
					} else {
						rejected++
					}
				}
			}
		}
	}
	if accepted < 1000 || rejected < 100 {
		t.Errorf("only %d accepted and %d rejected", accepted, rejected)
	}
	t.Logf("%d accepted, %d rejected", accepted, rejected)
}
