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
    max{r} for q < x.p // 2, r < 2: x[p=2 * q + r]
double(x[p ...]) → [q ...] = (for p, r < 2: x){(p r) → q}
pairs(x[p ...]) → [q j ...] = x{p → (q j<2)}
`
	for src, want := range map[string]string{
		"f(x[p], y[q]) = x + for p < x.p: y[q=p]":                                                       "f(x[p], y[q]) → [p]float",
		"f(x[p], y[q])\n    assert x.p == y.q\n    x":                                                   "f(x[p], y[q]) → [p]float where x.p = y.q",
		"f(x[p]) = for q < 3: 1.0 + x[p=q]":                                                             "f(x[p]) → [q]float where out.q = 3",
		"f(x[p])\n    assert x.p == 3\n    x":                                                           "f(x[p]) → [p]float where x.p = 3",
		"f(x[p q])\n    [p: a, b, c] = 2 * x\n    a - b * c":                                            "f(x[p q]) → [q]float where x.p = 3",
		"f(x[p q])\n    [p q: [a, b], [c, d]] = x\n    a * d - b * c":                                   "f(x[p q]) → float where x.p = 2 and x.q = 2",
		"f(x[p]) = x - [p: 0, 9.8]":                                                                     "f(x[p]) → [p]float where x.p = 2",
		"f(x[p], y[p], k : int)\n    assert out.p == x.p + y.p - k + 2\n    [p: x, 0, y{p[k:] → p}, 0]": "f(x[p], y[p], k : int) → [p]float where out.p = x.p + y.p - k + 2",
		"f(x[p], y[q])\n    assert out.p == x.p + 1\n    [p: x, 1] + [p: 1, y{q → p}]":                  "f(x[p], y[q]) → [p]float where out.p = y.q + 1 and x.p = y.q",
		"f(x[c p], y[c' p]) = [c: x, y{c' → c}]{c → d}":                                                 "f(x[c p], y[c' p]) → [p d]float where out.d = x.c + y.c'",
		"f(x[p]) = [i j: [x, 0], [1, x]]":                                                               "f(x[p]) → [p i j]float where out.i = 2 and out.j = 2",
		"f(x[n])\n    a = 2\n    b = x.n // 2\n    assert a * b == x.n\n    x":                          "f(x[n]) → [n]float where x.n % 2 = 0",
		// lengths of the result
		"f(x[p]) = pool(x)": "f(x[p]) → [q]float where out.q = x.p // 2",
		"f(x[p], k : int) = for s < (x.p - k) // 2 + 1: x[p=s]":      "f(x[p], k : int) → [s]float where out.s = (x.p - k) // 2 + 1",
		"f(x[p], k : int) = for s < (k if k < x.p else x.p): x[p=s]": "f(x[p], k : int) → [s]float where out.s = min(k, x.p)",
		"f(x[a b]) = x{(a b) → c}":                                   "f(x[a b]) → [c]float where out.c = x.a * x.b",
		"f(x[p]) = double{q → s}(double(x))":                         "f(x[p]) → [s]float where out.s = 4 * x.p",
		"f(x[p]) = pool{q → s}(double(x))":                           "f(x[p]) → [s]float where out.s = x.p",
		"f(x[p]) = pairs(x)":                                         "f(x[p]) → [q j]float where x.p = 2 * out.q and out.j = 2",
		"f(x[p])\n    assert out.p == x.p - 2\n    x{p[2:]}":         "f(x[p]) → [p]float where out.p = x.p - 2",
		"f(x[p], y[p]) = [q: x{p → q}, y{p → q}]":                    "f(x[p], y[p]) → [q]float where out.q = x.p + y.p",
		"f(x[p]) = x{p[2:5] → q}":                                    "f(x[p]) → [q]float where out.q = 3 and x.p ≥ 5",
		"f(x[p]) = x{p[1:] → q} - x{p[:x.p - 1] → q}":                "f(x[p]) → [q]float where out.q = x.p - 1",
		"f(x[p], y[q]) = x{p[:y.q] → q} + y":                         "f(x[p], y[q]) → [q]float where x.p ≥ y.q",
		"f(x[t], y[s], z[m]) = x{t[y.s:] → m} * z + sum{s} y":        "f(x[t], y[s], z[m]) → [m]float where z.m = x.t - y.s",
		"f(x[t], n : int) = pool(x{t[n:] → p})":                      "f(x[t], n : int) → [q]float where out.q = (x.t - n) // 2",
		"f(x[p], w[r]) = x{p → (q r<w.r)}":                           "f(x[p], w[r]) → [r q]float where x.p = out.q * w.r",
		"f(x[p]) = x{p → (q j<3)}":                                   "f(x[p]) → [q j]float where x.p = 3 * out.q and out.j = 3",
		// lengths that must divide, although no index of the result shows it
		"f(x[p]) = sum{q j} pairs(x)":                                                        "f(x[p]) → float where x.p % 2 = 0",
		"f(x[p]) = x + double{p → p}(pool{p → p}(x))":                                        "f(x[p]) → [p]float where x.p % 2 = 0",
		"f(x[p]) = x + double{p → p}(double{p → p}(pool{p → p}(pool{p → p}(x))))":            "f(x[p]) → [p]float where x.p % 4 = 0",
		"f(x[p])\n    y = pool(x)\n    x + double{q → p}(y + double{s → q}(pool{q → s}(y)))": "f(x[p]) → [p]float where x.p % 4 = 0",
		// what assertions state
		"f(x[p], w[k])\n    assert w.k % 2 == 1\n    x * sum{k} w":       "f(x[p], w[k]) → [p]float where w.k % 2 = 1",
		"f(x[p], y[q], z[r])\n    assert x.p + y.q == z.r\n    sum{p} x": "f(x[p], y[q], z[r]) → float where z.r = x.p + y.q",
		"f(x[p], k : int)\n    assert 0 < k ≤ x.p\n    x":                "f(x[p], k : int) → [p]float where 0 < k and k ≤ x.p",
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
			if _, err := newReport(files).trace(fn, b); err != nil {
				t.Errorf("%s: %v", fn.ID, err)
			}
			rules, own := newReport(files).rules(fn, a, b)
			// Every axis of every array gets another length, so there have to be more lengths than axes.
			random := func() int64 { return int64(1+rnd.Intn(40+len(a.value))) * []int64{1, 2, 16, 48}[rnd.Intn(4)] }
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
						letter := func(k string) string { return k[strings.LastIndex(k, ".")+1:] }
						k, n := keys[rnd.Intn(len(keys))], random()
						for q := range lengths {
							if letter(q) == letter(k) && lengths[q] == s.value[k] {
								lengths[q] = n
							}
						}
					}
					at := maps.Clone(s.given)
					for k, n := range lengths {
						if visible(k) {
							at[k] = n
						} else if group, ok := strings.CutSuffix(k, "|0"); ok {
							lengths[group] = n
						}
					}
					c := newCompiler(files)
					c.opts = Options{Float: "f32", Static: s.given, Dims: lengths}
					v, err := c.attempt(fn)
					if err == nil {
						m := newSampler(nil)
						m.measure(v)
						for k, n := range m.result {
							at["out."+k] = n
						}
					}
					broken := ""
					for i, f := range rules {
						if n, ok := f.value(at); (err == nil || i >= own) && (!ok || n == 0) {
							broken = f.String()
						} else if err != nil && i < own && f.parts[1].op == "*" {
							// Without a result, x.p = 2 * out.q still says that x.p is even.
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
