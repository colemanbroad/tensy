package compile

import (
	"cmp"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"tensy/plan"
	"tensy/syntax"
)

const helpers = `type Lev
    data : [p c]float
    bias : [c]float
lev(x[b p c]) → [b]Lev = Lev(data=x, bias=x[b=0 p=0])
half(x[p ...]) → [p' ...] = for p' < x.p // 2: x[p=2 * p']
down(x : [b]Lev) → [b]Lev = Lev(data=half(x.data){p' → p}, bias=x.bias)
soft(x[(i) ...]) = exp(x) / sum{i} exp(x)
sq(x[n]) = x^2
`

// Each program breaks one rule. The message must name the problem and its line.
func TestRejects(t *testing.T) {
	for _, c := range []struct{ src, line, want string }{
		{"f(x[b c], y[b d]) = x * y", "1", "for b c d:"},
		{"f(x[b c]) = x[c=c]", "1", "is an index"},
		{"f(n : int) = n // 0", "1", "divides a whole number by 0"},
		{"f(x[b c]) = b", "1", "is an index"},
		{"f(x[b]) = y", "1", "unknown name 'y'"},
		{"f(x[b]) = g(x)", "1", "unknown"},
		{"f(x[b]) → [c] = x", "1", "needs index 'c'"},
		{"f(x[b c]) → [c] = x", "1", "has index 'b'"},
		{"f(x[b c]) = for c: soft{c}(x)", "1", "c"},
		{"f(x[b], y[c]) = x *b y", "1", "b"},
		{"f(x[b], y[b]) = (x, 2) *b y", "1", "'*b' cannot take a tuple"},
		{"f(x[b]) = sum{c} x", "1", "c"},
		{"f(x[b], x[c]) = x", "1", "appears twice"},
		{"f(x[b b]) = x", "1", "appears twice"},
		{"f(x[r]) = sum{r} r * x", "1", "'r' is an index"},
		{"f(x[r]) = for r < x.r: sum{r} r * x", "1", "'r' is an index"},
		{"f(x[r]) = for r with s = 0. s", "1", "Use fold or scan"},
		{"f(x[r])\n    y[r] = x\n    y", "2", "expected '='"},
		{"index\n    b\n    c b : Batch\nf(x[b]) = x", "3", "'b' is already declared"},
		{"index\n    b' : Batch\nf(x[b]) = x", "2", "declare it without primes"},
		{"f(x[b]) = 1\nf(y) = 2", "2", "already defined"},
		{"f(x[b c])\n    [b: y, 2 * z] = x\n    y", "2", "only names can stand on the left of ="},
		{"f(x[b c])\n    [b c: [y, z], [w]] = x\n    y", "2", "each row needs 2 names, like the first one"},
		{"f(x[b c])\n    [b c: y, z] = x\n    y", "2", "needs a row in brackets"},
		{"f(x[b c])\n    [d: y, z] = x\n    y", "2", "this has no index 'd' to unpack. It is [b c]float"},
		{"f(x[b<3 c])\n    [b: y, z] = x\n    y", "2", "unpacking needs 2 entries along 'b', but this has 3"},
		{"f(x[b c])\n    [b b: [y, z], [v, w]] = x\n    y", "2", "index 'b' appears twice"},
		{"f(x[(b) c])\n    [b: y, z] = x\n    y", "2", "'b' can stand for several indices"},
		{"f(x[b c])\n    [b: y, y] = x\n    y", "2", "'y' already has a value"},
		{"f(x[b c])\n    y, z = x\n    y", "2", "Say along which index, as in [c: y, z] = x"},
		{"sum(x) = x", "1", "built in"},
		{"exp(x) = x", "1", "built in"},
		{"grad(x) = x", "1", "built in"},
		{"f(x : Foo) = x", "1", "unknown type 'Foo'"},
		{"type A\n    b : B\ntype B\n    a : A\nf(x) = x", "1", "contains itself"},
		{"f(x[b]) = 1 if x else 2", "1", "bool"},
		{"f(x[b]) = x and true", "1", "bool"},
		{"f(x[b]) = sum{b} x[b=0.5]", "1", "integer"},
		{"f(x[b c]) = grad{x}(sq{b → n})(x[c=0])", "1", ""},
		{"f(x[n]) = grad{x}(sq)(x)", "1", "single number"},
		{"f(x : [b]Lev) = x.dat", "1", "dat"},
		{"f(x : [b]Lev)\n    y = down(x)\n    x.data + y.data", "3", "Rename one"},
		{"f(x[p c]) = Lev(data=x)", "1", "bias"},
		{"f(x[p]) = sq{p q}(x)", "1", ""},
		{"f(x[p q]) = sq{(p q)}(x)", "1", "(n)"},
		{"f(x[p]) = x{r → q}", "1", "r"},
		{"f(x[p]) = fold p with s = 0\n        s + x", "1", "expected ':'"},
		{"f(x[p]) = for p. x", "1", "expected ':' but found '.'"},
		{"f(x[p]) = for p q < 3: x", "1", "this bound is only for 'q'. Put a comma in front, as in `for p, q < 3`"},
		{"f(x[p]) = for q < 3 r < 4: x[p=q + r]", "1", "expected ':'"},
		{"f(x[p]) = (for q < 3: x[p=q]) + for q < 4: x[p=q]", "1", "two different lengths"},
		{"f(x[p]) = for q < x[p=0]: x[p=q]", "1", "integer known when compiling"},
		{"f(x[p]) = for q < r: x[p=q]", "1", "unknown name 'r'"},
		{"f(x[p]) = for p q: x", "1", "no array here has an index 'q', so its length is unknown. Write it, as in `for q < 3`"},
		{"f(x[p]) = for q: x[p=0]", "1", "no array here has an index 'q'"},
		{"f(x[p], y[p]) = for p: p", "1", "'p' could be as long as in x or in y. Write which, as in `for p < x.p`"},
		{"f(x[p]) = |p|", "1", "unexpected character '|'"},
		{"f(x[p]) = x.q", "1", "no index 'q'"},
		{"f(x) = x.p", "1", "no index 'p'"},
		{"f(x : [b]Lev) = x.p", "1", "p"},
		{"f(x[p]) = x.p[p=0]", "1", "p"},
		{"f(x) = fold q with y = x: y / 2", "1", "Write it, as in `fold q < 3`"},
		{"f(x[p]) = sq(x, x)", "1", "sq"},
		{"f(k : &p, x[p q]) = x[q=k]", "1", "not 'q'"},
		{"f(x[p], y[q]) = y[q=argmax{p} x]", "1", "not 'q'"},
		{"f(x[p], y[q])\n    at = argsort{p} x\n    y[q=at]", "3", "not 'q'"},
		{"best(x[p ...]) = argmax{p} x\nf(x[p], y[q]) = y[q=best(x)]", "2", "not 'q'"},
		{"f(x[p]) = x[p=-1]", "1", "always outside index 'p'"},
		{"f(x[p]) = x[p=x.p]", "1", "always outside index 'p'"},
		{"f(x[p]) = for p < x.p: x[p=p + x.p]", "1", "always outside index 'p'"},
		{"f(x[p])\n    y = for q < 3: x[p=q]\n    y[q=5]", "3", "always outside index 'q'"},
		{"f(x[p]) → &p = x.p + 3", "1", "always outside index 'p'"},
		{"f(a : int, c : int, d : int)\n    x = for p < a * c: 1.0\n    y = for q < d: 2.0\n    x + y{q → p}", "4", "two different lengths"},
		{"scale(x[p], a) = x * a\nf(x[p], a[p]) = scale(x, a)", "2", "List it in the signature"},
		{"f(x[p])\n    y = x + 1\n    y = y * 2\n    y", "3", "'y' already has a value from line 2"},
		{"f(x[p])\n    x = x + 1\n    x", "2", "'x' already has a value from line 1"},
		{"f(x[p])\n    y = x + 1\n    for p:\n        y = x\n        y", "4", "'y' already has a value from line 2"},
		{"f(x[p])\n    y, y = x, x\n    y", "2", "'y' already has a value"},
		{"f(x[p])\n    fold i < 3 with x = x:\n        x = x + 1\n        x", "3", "'x' already has a value from line 2"},
		{"eps = 1\neps = 2\nf(x[p]) = x + eps", "2", "'eps' already has a value from line 1"},
		{"f(x[p]) = x{q=p}", "1", "a rename looks like x{old → new}"},
		{"f(x[p]) = x{q}", "1", "a rename looks like x{old → new}"},
		{"f(x[p q]) = x{p q → r}", "1", "renames 2 indices to 1"},
		{"f(x[p]) = x{p → q r}", "1", "renames 1 indices to 2"},
		{"f(x[p]) = x{→ q}", "1", "renames 0 indices to 1"},
		{"f(x[p]) = x{q → r}", "1", "no index 'q' to rename"},
		{"f(x[p q]) = x{p p → a b}", "1", "takes index 'p' twice"},
		{"f(x[p]) = x{p[:3] p[3:] → a b}", "1", "takes index 'p' twice"},
		{"f(x[p]) = x{p[5:2] → q}", "1", "ends 3 before it starts"},
		{"f(x[p]) = x{p[-3:] → q}", "1", "starts at -3. Count from the end with x.p - 3"},
		{"f(x[p]) = x{p[:-1] → q}", "1", "ends at -1. Count from the end with x.p - 1"},
		{"f(x[p]) = x{p[:x.p + 2] → q}", "1", "ends 2 past the end of 'p'"},
		{"g(x[p]) = x{p[:10] → q}\nf(x) = g(for r < 5: x)", "2", "in g, this slice ends 5 past the end of 'p'"},
		{"f(x[p]) = x{p[1.5:] → q}", "1", "must be integers known when compiling"},
		{"f(x[p], at : &p) = x{p[at:] → q}", "1", "must be integers known when compiling"},
		{"f(x[p]) = x{p[3] → q}", "1", "one entry like x[p=5]"},
		{"f(x[p q]) = x{p[1:2] q}", "1", "a rename looks like x{old → new}"},
		{"f(x[p]) = x{}", "1", "a rename looks like x{old → new}"},
		{"f(x[p]) = x + x{p[1:]}", "1", "'p' can have two different lengths"},
		{"f(x[p]) = x{p[1:] p[2:]}", "1", "takes index 'p' twice"},
		{"f(x[p]) = x{p[1:2] → (a b)}", "1", "a slice gets one name"},
		{"f(x[(i)]) = x{i[1:2] → a}", "1", "'i' stands for a group"},
		{"f(x[p]) = x + x{p[1:] → p}", "1", "'p' can have two different lengths"},
		{"f(x[p]) = x{p[1:] → q} + x{p[2:] → q}", "1", "'q' can have two different lengths"},
		{"f(x[p])\n    assert 1 == 2\n    x", "2", "always fails"},
		{"f(x[p])\n    assert x.p > x.p + 1\n    x", "2", "always fails"},
		{"f(x[p])\n    assert false\n    x", "2", "always fails"},
		{"f(x[p]) = for q < -5: 1.0", "1", "always negative"},
		{"f(x[p]) = for q < x.p - x.p - 1: 1.0", "1", "always negative"},
		{"f(at : [p]&n, y[q]) = y[q=max{p} at]", "1", "not 'q'"},
		{"f(a : [p]&n, b : [p]&m) = a if a > b else b", "1", "mixes positions along 'n' and 'm'"},
		{"same(a : [p]&i, b : [p]&i) = sum{p} (a == b)\nf(a : [p]&n, b : [p]&m) = same(a, b)", "2", "'b' should hold positions along 'n', but this is [p]&m"},
		{"f(a : [p]&n, b[m])\n    best = fold p with best = 0:\n        a if a > best else best\n    b[m=best]", "4", "not 'm'"},
		{"f(x[p], a[...]) = x * a", "1", "write `for p:` in front"},
		{"f(x[p])\n    assert x > 0\n    x", "2", "depends on data"},
		{"f(x[p])\n    assert x.p > 1 and x == 0\n    x", "2", "depends on data"},
		{"f(x[b c]) = soft(x)", "1", "this could mean soft{b} or soft{c}"},
		{"wide(x[a b c d e g h i j k]) = x\nf(x[z y w v u t s r q p]) = wide(x)", "2", "this could mean wide{z y w v u t s r q p} or wide{z y"},
		{"f(x[b c]) = half{→ d}(x)", "1", "this could mean half{b} or half{c}"},
		{"mix(x[p c ...], w[c c']) = x *c w\nf(x[b q c'], w[c' c]) = mix(x, w)", "2", "this could mean mix{b c' c} or mix{q c' c}"},
		{"f(x[i j]) → [j i] = x, x", "1", "the body of f returns 2, but its signature has 1 after →. Write one type for each result, as in → [i j], [i]"},
		{"f(x[i j]) → [j i], [i] = x", "1", "the body of f returns 1, but its signature has 2 after →."},
		{"f(x[i j]) → [j i], [i] = x, x", "1", "result 2 has index 'j', which its type does not list. This is [i j]float"},
		{"f(x[i j]) → [j i], [i] =\n    x, x", "1", "expected an expression"},
		{"f(x[i j]) → [j i], [i]int = x, x[j=0]", "1", "result 2 should be int, but this is [i]float"},
		{"f(x[i j]) → [j i], = x, x", "1", "expected the type of a result, such as [i j] or float"},
		{"f(x[i j]) → [j i], [i] = x, x[j=0]\ng(x[i j])\n    y, z = f{i j → k}(x)\n    y", "3", "the result of f declares 2 indices, but this names 1"},
		{"scale(x[b p c], g[c]) = x * g\nf(x[b p d], g[d]) = scale(x, g)", "2", "this could mean scale{b p d} or scale{p b d}. List the indices to choose one"},
		{"f(x[...]) = soft(x)", "1", "needs index 'i'"},
		{"f(x) = sq(x)", "1", "needs index 'n'"},
		{"f(x[(i)]) = sq(x)", "1", "needs index 'n'"},
		{"flat(x[(i)]) → [n] = x{(i) → n}\nf(x[b c]) = flat(x)", "2", "the order of the indices in 'i' matters"},
		{"flat(x[(i)]) → [n] = x{(i) → n}\nmid(x[(j)]) → [n] = flat{j}(x)\nf(x[b c]) = mid(x)", "3", "the order of the indices in 'i' matters"},
		{"f(x) = [1, 2]", "1", "name the indices of an array"},
		{"f(x) = [i:]", "1", "at least one item"},
		{"f(x) = [i j: 1, 2]", "1", "name only the new index, as in [i: a, b]"},
		{"f(x) = [i: [1, 2]]", "1", "name the indices of an array"},
		{"f(x) = [i j: [1, 2], [3]]", "1", "a:1:22: this row has another length along 'j' than the first one"},
		{"f(x[p], y[p]) = [r p: [x, x], [x, x{p[1:] → p}]]", "1", "this row has another length along 'p' than the first one"},
		{"f(x) = [i i: [1, 2], [3, 4]]", "1", "appears twice"},
		{"f(x[i], y[i]) = [i: x, y] + x", "1", "'i' can have two different lengths"},
		{"f(x[c p], y[c q]) = [c: x, y]", "1", "for p q:"},
		{"f(x[c p])\n    z = x{p[1:] → p}\n    [c: x, z]", "3", "'p' can have two different lengths"},
		{"f(x[p]) = x + for p: [p: 0, x]", "1", "'p' can have two different lengths"},
		{"f(x[i], y[j]) = [k: x, y]", "1", "for i j:"},
		{"f(x) = [i: (x, x), 1]", "1", "cannot hold a tuple"},
		{"f(x : [b]Lev) = [i: x, 1]", "1", "but the first item is"},
		{"f(x) = (for i < 3: x) * [i: 1, 2]", "1", "'i' can have two different lengths"},
		{"f(x)\n    y = [i: 1, 2]\n    y + [i: 1, 2, 3]", "3", "'i' can have two different lengths"},
		{"f(x[(i) ...]) = [i: x, x]", "1", "'i'"},
		{"f(x[d])\n    a, b = x\n    a", "2", "as in [d: a, b] = x"},
		{"f(x) = (x", "", ""},
		{"f(x) = x $ 2", "1", "unexpected character"},
		{"f(x)\n    y = x\ng(x) = x", "3", "last line"},
		{"f(x)\n        x\n  x\n", "3", "indentation"},
	} {
		files := []*syntax.File{syntax.Parse(syntax.Library, helpers), syntax.Parse("a", c.src+"\n")}
		errs := Check(files).Errors
		if len(errs) == 0 {
			t.Errorf("accepted:\n%s", c.src)
			continue
		}
		if at := errs[0].Error(); !strings.Contains(at, "a:"+c.line) || !strings.Contains(at, c.want) {
			t.Errorf("%s\n  gives %s\n  instead of %q", c.src, at, c.want)
		}
		if testing.Verbose() {
			t.Logf("%s\n  %s", c.src, errs[0])
		}
	}
}

// Random numbers that are the same by accident are errors, and the seed is an input of the functions that draw them.
func TestDraws(t *testing.T) {
	check := func(src string) *Report {
		return Check(syntax.Complete([]*syntax.File{syntax.Parse("a.tensy", src+"\n")}, func(string) ([]byte, error) { return nil, os.ErrNotExist }))
	}
	for _, c := range []struct{ src, line, want string }{
		{"f(x[b]) = x * rand()", "1", "this draws one random number for all of [b]. Write `for b:` for one each, or give it a name first"},
		{"f(x[b c]) = for c: x + normal()", "1", "all of [b]"},
		{"f(x[b]) = x if rand() > 0.5 else 0", "1", "all of [b]"},
		{"coin()\n    u = rand()\n    u > 0.5\nf(x[b]) = x if coin() else 0", "4", "all of [b]"},
		{"f(n[b]int) = randint(n)", "1", "all of [b]"},
		{"f() = for i < 3: randint(0)", "1", "in randint, this divides a whole number by 0"},
		{"f() = rand() + rand()", "1", "the same random numbers as another call on this line, since both have the path f/rand"},
		{"f() = [d: rand(), rand()]", "1", "both have the path f/rand"},
		{"f()\n    a, b = rand(), rand()\n    a - b", "2", "both have the path f/a/rand"},
		{"g(x) = x + normal()\nf()\n    y = [d: g(1),\n        g(2)]\n    y", "4", "the same random numbers as line 3, since both have the path f/y/g/normal"},
		{"g(x[...]) = x + normal()\nf(x[b]) = g(g(x))", "2", "another call on this line, since both have the path f/g/normal"},
		{"c = rand()\nf() = c", "1", "a constant cannot be random"},
		{"f(seed : int) = seed * rand()", "1", "it takes a seed besides its parameters"},
	} {
		if errs := check(c.src).Errors; len(errs) == 0 || !strings.Contains(errs[0].Error(), c.want) || !strings.Contains(errs[0].Error(), "a.tensy:"+c.line+":") {
			t.Errorf("%s\n  gives %v\n  instead of %q on line %s", c.src, errs, c.want, c.line)
		}
	}
	r := check("noisy(x[...]) = x + normal()\nshared(x[b])\n    u = rand()\n    x * u\nfit(w[d], steps : int) = fold s < steps with w = w: noisy(w)\nmain() = for i < 3: randint(6)\nplain(x[b]) = x + rand(1)\ngiven(seed : int) = rand(seed)")
	for _, e := range r.Errors {
		t.Error(e)
	}
	for _, f := range r.files {
		for i, want := range []string{"noisy(x[...], seed : random) → [...]float", "shared(x[b], seed : random) → [b]float", "fit(w[d], steps : int, seed : random) → [d]float", "main(seed : random) → [i]int where out.i = 3", "plain(x[b]) → [b]float", "given(seed : int) → float"} {
			if f.Path == "a.tensy" && r.Called(f.Funcs[i]) != want {
				t.Errorf("a host sees %s, not %s", r.Called(f.Funcs[i]), want)
			}
		}
	}
}

func TestAccepts(t *testing.T) {
	for _, src := range []string{
		"f(x : [b]Lev, y : [b]Lev) = x.data + y.data",
		"f(x : [b]Lev, y : [b]Lev)\n    z = y.data{p → q}\n    for p q: x.data + z",
		"f(x[b c]) = soft{b}(x) + soft{(b c)}(x) + soft{(c b)}(x)",
		"f(x[b c]) = sum{b} soft{c}(x)",
		"f(x[p]) = x + half(x){p' → p'}[p'=0]",
		"f(x[p q])\n    assert x.p == x.q and x.p > 1\n    x",
		"f(x[b c], n : int) = for k < n: sum{c} x[b=k]",
		"f(x[p], y[q]) = x[p=y.q] + x[p=2 * y.q] + sum{q} y",
		"f(x[p], y[q], z[r]) = x[p=y.q * z.r] + x[p=y.q - z.r] + (sum{q} y) + sum{r} z",
		"f(x[p], n : int) = x[p=n - 20]",
		"f(x[p])\n    assert x.p % 2 == 1 and x.p > 100000 and x.p % 5 ≠ 0\n    x",
		"f(x[p], y[q]) = x[p=x.p % 2 - 1] + (sum{q} y) + sum{r s} for r < x.p - y.q, s < x.p % 2 - 1: 1.0",
		"f(at : [p]&n, x[n]) = x[n=at if at > 3 else 0] + x[n=max{p} at]",
		"loss(x[p]) = sum{p} x % 3\nf(x[p]) = grad{x}(loss)(x)",
		"f(x[p q]) = for p: x[q=p]",
		"f(x[p], y[q]) = y[q=argmax{p} x + 1]",
		"f(x[p], a[...]) = for p: x * a",
		"f(x[p]) = [i j: [x, 0], [1, 2 * x],]",
		"f(x[p], y[p]) = [p: 0, x, y, 0]{p[1:x.p + 1] → p} + x",
		"f(a[r c], b[r c])\n    assert out.r == a.r + b.r\n    [r c: [a, 0], [0, b]] *c [c: b[r=0], 0]",
		"f(x : [b]Lev, y : [b]Lev) = [b: x, x[b=0], y[b=1]].data[b=0]",
		"f(x[p]) = sum{p} [p: x, x] + sum{p} x",
		"f(x[p]) = x{p[1:] → q} - x{p[:x.p - 1] → q}",
		"f(x[p], y[q], z[r]) = x{p[:y.q] → q} * y + (sum{r} x{p[y.q:] → r} * z)",
		"f(x[p], from : int, to : int) = x{p[from:to] → q}",
		"f(x[p], y[q]) = x{p[1:]} + [p: 1, 2, 3] + y{q[2:] → p}",
		"f(x[p q])\n    assert out.p == x.p - 1\n    x{p[1:] q[:2]} - x{p[:x.p - 1] q[1:3]}",
		"f(x : [b]Lev) = [i: x, 2 * x].data[i=0]",
		"best(x[p ...]) = argmax{p} x\nf(x[p], y[q]) = y[q=best{q}(y)]",
		"count(x : [p]&i, n : int) → [i] = for i < n: sum{p} (x == i)\nf(at : [q]&k, y[k]) = count(at, y.k) * y",
		"last(x : [...]&i, y[i]) = y.i - 1 - x\nf(at : [q]&k, y[k]) = y[k=last(at, y)]",
		"pairs(a : [p]&i, b : [p]&j, n : int) → [i j] = for i < n, j < n: sum{p} (a == i) * (b == j)\nf(at : [q]&k, n : int) → [k k'] = pairs{→ k k'}(at, at, n)",
		"f(x[p]) = sum{q} (for q < 3: x[p=q]) + sum{q} for q < 4: x[p=q]",
		"f(x[p], y[p]) = x.p + y.p",
		"f(x[p q]) = for p: x[q=x.q - 1] / x.p",
		"f(x[(i)]) = (sum{i} x) / x.i",
		"f(x : [b]Lev) = x.data.p + x.bias.c + x.data.b",
	} {
		if errs := Check([]*syntax.File{syntax.Parse(syntax.Library, helpers), syntax.Parse("a", src+"\n")}).Errors; len(errs) > 0 {
			t.Errorf("%s\n  %s", src, errs[0])
		}
	}
}

// A call without a list gets the only indices that can work.
// A name means the function of the same file, else the standard library's. Those of other files need the file in front.
func TestNames(t *testing.T) {
	lib := "half(x[i]) = x / 2\nquarter(x[i]) = half(half(x))\n"
	for _, c := range []struct{ a, b, shown, want string }{
		{"half(x[i]) = sum{i} x\nf(x[i]) = half(x)", "g(x[i]) = half(x)", "f", "f(x[i]) → float"},
		{"half(x[i]) = sum{i} x\nf(x[i]) = half(x)", "g(x[i]) = half(x)", "g", "g(x[i]) → [i]float"},
		{"half(x[i]) = sum{i} x", "g(x[i]) = 1", "quarter", "quarter(x[i]) → [i]float"},
		{"f(x[i]) = sum{i} x\ng(x[i]) = f(x)", "f(x[i]) = x\nh(x[i]) = f(x)", "h", "h(x[i]) → [i]float"},
		{"f(x) = x", "f(x) = x\nf(y) = y", "", "b:2:1: 'f' is already defined at b:1:1"},
		{"type half\n    a : float\nf(x) = half(a=x)", "f(x) = x", "a f", "f(x) → half"},
		{"f(x) = x\ntype f\n    a : float", "", "", "a:1:1: 'f' is already defined at a:2:6"},
		{"f(x[i]) = sum{i} x", "f(x[i]) = x\ng(x[i]) = a.f(x)", "g", "g(x[i]) → float"},
		{"f(x[i]) = sum{i} x", "f(x[i]) = x\ng(x[i]) = b.f(x) + f{i}(x)", "g", "g(x[i]) → [i]float"},
		{"half(x[i]) = sum{i} x", "g(x[i]) = stdlib.half(x) + a.half{i}(x)", "g", "g(x[i]) → [i]float"},
		{"f(x[i]) = sum{i} x", "g(x[i]) = f(x)", "", "b:1:11: unknown function 'f'. Did you mean a.f?"},
		{"f(x[i]) = sum{i} x", "g(x[i]) = a.g(x)", "", "b:1:13: unknown function 'a.g'"},
		{"f(x[i]) = sum{i} x", "g(x[i]) = c.f(x)", "", "b:1:13: unknown function 'c.f'. There is no file c.tensy next to this one"},
		{"f(x[i]) = sum{i} x^2", "g(x[i]) = grad{x}(a.f)(x)", "g", "g(x[i]) → [i]float"},
		{"type W\n    k : [i]float", "type W\n    b : [j]float\nf(v : a.W, w : W) = (sum{i} v.k) + sum{j} w.b", "f", "f(v : a.W, w : W) → float"},
		{"type W\n    k : [i]float", "type W\n    k : [i]float\nf(w : W) = a.W(k=w.k)", "f", "f(w : W) → a.W"},
		{"type W\n    k : [i]float\nf(w : W) = w", "g(x[i]) = a.f(a.W(k=x))", "f", "f(w : W) → W"},
		{"type W\n    k : [i]float\nf(w : W) = sum{i} w.k", "type W\n    k : [i]float\ng(w : W) = a.f(w)", "", "b:3:16: 'w' should be a.W, but this is W"},
		{"type W\n    k : [i]float", "f(w : W) = w", "", "b:1:7: unknown type 'W'. Did you mean a.W?"},
		{"type W\n    k : [i]float", "f(w : [l]a.V) = w", "", "b:1:7: unknown type 'a.V'"},
		{"half = 0.5\nf(x) = half * x", "g(x) = a.half * x", "", "b:1:8: unknown name 'a'. Other files can only use the functions and types of a.tensy"},
		{"f(x) = x", "g(x) = c.half * x", "", "b:1:8: unknown name 'c'"},
	} {
		r := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", c.a+"\n"), syntax.Parse("b", c.b+"\n")})
		got := r.Shown[c.shown]
		if len(r.Errors) > 0 {
			got = r.Errors[0].Error()
		}
		if got != c.want {
			t.Errorf("%s\nand\n%s\ngave %s, not %s", c.a, c.b, got, c.want)
		}
	}
	// A file only sees its folder.
	files := []*syntax.File{syntax.Parse("p/a", "f(x[i]) = x\n"), syntax.Parse("q/a", "f(x[i]) = sum{i} x\n"), syntax.Parse("q/c", "g(x[i]) = a.f(x)\n"), syntax.Parse("p/c", "g(x[i]) = a.f(x)\n")}
	r := Check(files)
	if got := r.Shown["q/c g"] + ", " + r.Shown["p/c g"]; len(r.Errors) > 0 || got != "g(x[i]) → float, g(x[i]) → [i]float" {
		t.Error(got, r.Errors)
	}
	if errs := Check(files[1:]).Errors; len(errs) != 1 || errs[0].Error() != "p/c:1:13: unknown function 'a.f'. There is no file a.tensy next to this one" {
		t.Error(errs)
	}
}

func TestInfer(t *testing.T) {
	const lib = `sq(x[n]) = sum{n} x^2
dense(x[i ...], w[i o], b[o]) = x *i w + b
conv(x[p c ...], w[u c c']) = sum{u} x *c w
scale(x[b p c], g[c]) = x * g
norm(x[(i) ...], g[(i)]) = g * x / sum{i} x
dist(a[(i)], b[(i)]) = mean{i} (a - b)^2
join(x[p ...], y[p' ...]) = x[p=0] + y[p'=0]
take(x[n ...], at : [...]&n) = x[n=at]
`
	for src, want := range map[string]string{
		"f(x[b d], w[d h], c[h]) = dense(x, w, c)":                "dense{d h}",
		"f(x[b p d], g[d]) = scale{b p d}(x, g)":                  "",
		"f(x[b p c], g[c]) = scale(x, g)":                         "",
		"f(x[b p c], g[p c]) = norm(x, g)":                        "norm{(p c)}",
		"f(x[b c], y[c b]) = dist(x, y)":                          "dist{(b c)}",
		"f(x[b p' c], y[b p' d]) = join(x, y)":                    "join{c d}",
		"f(x[b p], at : [b]&p) = take(x, at)":                     "take{p}",
		"f(x[b p]) = for b: sq(x)":                                "sq{p}",
		"f(x[p]) = grad{x}(sq)(x)":                                "sq{p}",
		"f(x[(k) ...], g[(k)]) = norm(x, g)\nh(x[a b]) = f(x, x)": "norm{k} f{(a b)}",
		"f(x[b n]) = for b: sq(x)":                                "",
		"f(x[b p]) = for b: sq{p}(x)":                             "",
	} {
		r := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", src+"\n")})
		if len(r.Errors) > 0 {
			t.Errorf("%s\n  %s", src, r.Errors[0])
			continue
		}
		calls := slices.SortedFunc(maps.Keys(r.Calls), func(a, b syntax.Expr) int { return cmp.Compare(a.At().Line, b.At().Line) })
		var got []string
		for _, e := range calls {
			got = append(got, r.Calls[e].List)
		}
		if strings.Join(got, " ") != want {
			t.Errorf("%s\n  gives %v\n  want  %s", src, got, want)
		}
	}
}

// A tagged index of a function takes the same tag, or the same letter without a tag, unless the call lists its indices.
func TestTags(t *testing.T) {
	const lib = `index
    p s : Position
    c d : Channel
    n   # any index

conv(x[p c ...], w[u c c']) = sum{u} x *c w
attn(q[d ...], k[(s) d ...]) = sum{s} q *d k
sq(x[n]) = sum{n} x^2
`
	const tags = "index\n    t : Position\n    b : Batch\n    f : Channel\n"
	for _, c := range []struct{ src, want string }{
		{"f(x[b c], w[u c h]) = conv(x, w)", "this could mean conv{b c u h}, but 'p' of conv is tagged Position and 'b' has no tag. Tag it, or"},
		{tags + "f(x[b f], w[u f h]) = conv(x, w)", "this could mean conv{b f u h}, but 'p' of conv is tagged Position and 'b' is tagged Batch. Change a tag, or"},
		{"f(x[b t c], w[u c h]) = conv(x, w)", "this could mean conv{b c u h}, but 'p' of conv is tagged Position and 'b' has no tag."},
		{"f(x[b p' c], w[u c c']) = conv(x, w)", "conv{p' c u c'}"},
		{"index\n    p : Batch\n    t : Position\n" + "f(x[p t c], w[u c c']) = conv(x, w)", "conv{t c u c'}"},
		{"index\n    p : Batch\n" + "f(x[p c], w[u c c']) = conv(x, w)", "this could mean conv{p c u c'}, but 'p' of conv is tagged Position and 'p' is tagged Batch. Change a tag, or"},
		{tags + "f(x[b t f], w[u f f']) = conv(x, w)", "conv{t f u f'}"},
		{tags + "f(x[b t f], y[b t' f]) = attn(x, y)", "attn{f t'}"},
		{tags + "f(x[b t g f], y[b t' g' f]) = attn(x, y)", "this could mean attn{f (t' g')}, but 's' of attn is tagged Position and 'g'' has no tag."},
		{"index\n    t : Position\n    c d : Channel\n" + "f(q[t d c], k[t' d c]) = attn(q, k)", "this could mean attn{d t'} or attn{c t'}. List the indices to choose one"},
		{"f(x[b c], w[u c c']) = conv{b c u c'}(x, w)", ""},
		{tags + "f(x[t]) = sq(x)", "sq{t}"},
		{"f(x[t]) = sq(x)", "sq{t}"},
	} {
		r := Check([]*syntax.File{syntax.Parse(syntax.Library, lib), syntax.Parse("a", c.src+"\n")})
		got := ""
		for _, call := range r.Calls {
			got = call.List
		}
		if len(r.Errors) > 0 {
			got = r.Errors[0].Msg
		}
		if !strings.HasPrefix(got, c.want) || c.want == "" && got != "" {
			t.Errorf("%s\n  gives %s\n  want  %s", c.src, got, c.want)
		}
	}
}

// All examples check together, since functions share one namespace.
func TestExamplesCheck(t *testing.T) {
	paths, _ := filepath.Glob("../../examples/*.tensy")
	var files []*syntax.File
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, syntax.Parse(p, string(src)))
	}
	if len(files) < 20 {
		t.Fatalf("only %d examples", len(files))
	}
	r := Check(files)
	for _, e := range r.Errors {
		t.Error(e)
	}
	for name, want := range map[string]string{
		"softmax":  "softmax(x[(i) ...]) → [i ...]float",
		"smallest": "smallest(x[i ...], k : int) → [i' ...]&i where out.i' = min(k, x.i)",
		"gpt2":     "gpt2(tk[pos ...]&vo, p : Weights) → [pos vo ...]float",
	} {
		if r.Shown[name] != want {
			t.Errorf("%s, want %s", r.Shown[name], want)
		}
	}
}

// Every record made inside a function has lengths of its own.
const levels = `type Lev
    data : [p c]float
type W
    k : [c c']float
type Pair
    r s : [p c]float
half(x[p ...]) → [p' ...] = for p' < x.p // 2: x[p=2 * p']
lev(x[b p c]) → [b]Lev = Lev(data=x)
same(x : [b]Lev) = x
down(x : [b]Lev) → [b]Lev = lev{b p' c}(half(x.data))
proj(x : [b]Lev, w : W) → [b]Lev = lev{b p c'}(x.data *c w.k)
cut(x[b p c], n : int) → [b]Lev = lev{b p' c}(for p' < x.p - n: x[p=p'])
up(x : [b]Lev, skip : [b]Lev) → [b]Lev
    s = skip.data{p → q}
    lev{b q c}(s + for q < s.q: x.data[p=q // 2])
add(x : [b]Lev, y : [b]Lev) → [b]Lev = Lev(data=x.data + y.data)
both(x : [b]Lev) = down(x), x
loss(w : W) = sum{c c'} w.k
step(x : [b]Lev, w : W, v : W) → W = W(k=w.k * (sum{b p c} x.data) + sum{c c'} v.k)
average(a : W, b : W) → W = W(k=0.5 * a.k + 0.5 * b.k)
`

// The printed signature of a function has the order of indices that its compiled program returns.
func TestResultOrder(t *testing.T) {
	files := []*syntax.File{syntax.Parse("a.tensy", "f(a[x y], b[z y], c[w])\n    (a - 1) *y b, for w z: b[y=0] * c\n")}
	m, err := Compile(files, "f", Options{Float: "f32", Dims: map[string]int64{"x": 2, "y": 3, "z": 4, "w": 5}})
	if err != nil {
		t.Fatal(err)
	}
	shown := Check(files).Shown["f"]
	for _, x := range m.Outputs {
		if want := "[" + strings.Join(x.Axes, " ") + "]"; !strings.Contains(shown, want) {
			t.Errorf("%s has the order %s, but the signature is %s", x.Path, want, shown)
		}
	}
	if want := "f(a[x y], b[z y], c[w]) → [x z]float, [z w]float"; shown != want {
		t.Errorf("got %s, want %s", shown, want)
	}
}

// Real lengths can put a position outside its index, or leave nothing to select.
func TestRejectsLengths(t *testing.T) {
	for _, c := range []struct {
		src  string
		dims map[string]int64
		want string
	}{
		{"f(x[p]) = x[p=5]", map[string]int64{"p": 5}, "position 5 is outside index 'p' of length 5"},
		{"f(x[p], y[q]) = x[p=y.q] + sum{q} y", map[string]int64{"p": 2, "q": 3}, "position 3 is outside index 'p' of length 2"},
		{"f(x[p]) = x[p=0]", map[string]int64{"p": 0}, "index 'p' is empty"},
		{"f(x[p], at : &p) = x[p=at]", map[string]int64{"p": 0}, "index 'p' is empty"},
		{"half(x[q])\n    assert x.q % 2 == 0\n    x / 2\nf(x[p]) = half(x)", map[string]int64{"p": 5}, "in half, this assertion fails: 1 is not 0"},
	} {
		files := []*syntax.File{syntax.Parse("a", c.src+"\n")}
		if errs := Check(files).Errors; len(errs) > 0 {
			t.Errorf("%s\n  %s", c.src, errs[0])
		}
		if _, err := Compile(files, "f", Options{Float: "f32", Dims: c.dims}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s\n  gives %v\n  instead of %q", c.src, err, c.want)
		}
	}
}

func TestRecordLengths(t *testing.T) {
	const tensor = "f(x[b p c], w : W, v : W)\n    x1 = lev(x)\n    x2 = down(x1)\n    "
	const record = "f(x1 : [b]Lev, w : W, v : W)\n    x2 = down(x1)\n    "
	for src, ok := range map[string]bool{
		tensor + "x1.data + x2.data":                                                 false,
		tensor + "x + x2.data":                                                       false,
		tensor + "x1.data *p x2.data":                                                false,
		tensor + "y = x1 + x2\n    y.data":                                           false,
		tensor + "y = add(x1, x2)\n    y.data":                                       false,
		tensor + "a, d = both(x1)\n    a.data + d.data":                              false,
		tensor + "y = Pair(r=x1.data, s=x2.data)\n    y.r + y.s":                     false,
		tensor + "y = Pair(r=x1.data, s=x2.data)\n    y.r":                           true, // a type states names only
		record + "y = cut(x1.data, 1)\n    z = cut(x1.data, 2)\n    y.data + z.data": false,
		record + "y = proj(x1, w)\n    y.data + x1.data":                             true, // w could be square
		record + "x1.data + x2.data":                                                 false,
		tensor + "y = both(x1)\n    y.data":                                          false,
		tensor + "z = x2.data{p → q}\n    for p q: x1.data + z":                      true,
		tensor + "(sum{p} x1.data) + (sum{p} x2.data)":                               true,
		tensor + "x1.data + x":                                                       true,
		tensor + "y = up(x2, x1)\n    y.data + x":                                    true,
		record + "y = same(x2)\n    y.data + x2.data":                                true,
		record + "y = down(x1)\n    y.data + x2.data":                                true,
		record + "y = cut(x1.data, 1)\n    z = cut(x1.data, 1)\n    y.data + z.data": true,
		record + "y = proj(x1, w)\n    z = proj(x1, v)\n    y.data + z.data":         true,
		record + "y = proj(proj(x1, w), w - 0.1 * step(x1, w, v))\n    a = average(v, step(x1, w, v))\n    y.data, a.k": true,
		record + "y = proj(proj(x1, w), 0.5 * v)\n    y.data":                                                           true,
		"f(w : W)\n    g = grad{w}(loss)(w)\n    v = w - 0.1 * g\n    v.k * w.k":                                        true,
	} {
		errs := Check([]*syntax.File{syntax.Parse(syntax.Library, levels), syntax.Parse("a", src+"\n")}).Errors
		if (len(errs) == 0) != ok {
			t.Errorf("%s\n  %v", src, errs)
		}
	}
}

// The programs in the documents must be valid. Each document can use the examples.
// A path names the functions and variables on the way to a value.
func TestPaths(t *testing.T) {
	src := "norm(x[i])\n    d = x - mean{i} x\n    d / sqrt(sum{i} d^2)\n" +
		"f(x[i])\n    a = norm(x)\n    b = fold s < 2 with a = norm(x^2):\n        c = norm(a)\n        c + s\n    y = norm(a) + x\n    y + b + norm(norm(x^3))\n" +
		"same(x[i]) = norm(x) + norm(x)\n"
	files := []*syntax.File{syntax.Parse("a.tensy", src)}
	for _, c := range []struct{ fn, probe, want string }{
		{"f", "f/a/norm/d", "probe:f/a/norm/d"},
		{"f", "a/norm/d", "probe:f/a/norm/d probe:f/b/a/norm/d"},
		{"f", "f/(a|y)/norm/d[i=1]", "probe:f/a/norm/d[i=1] probe:f/y/norm/d[i=1]"},
		{"f", "f/b/a/norm/d", "probe:f/b/a/norm/d"},
		{"f", "f/a", "probe:f/a"},
		{"f", "f/norm/d", "a.tensy:10:13: 'f/norm/d' stands for two values, since norm is also called at line 10"},
		{"f", "**/d", "stands for two values"},
		{"same", "same/norm/d", "probe:same/norm/d"}, // one value, computed once
	} {
		m, err := Compile(files, c.fn, Options{Dims: map[string]int64{"i": 4}, Plan: planned(t, c.probe+": log")})
		got := fmt.Sprint(err)
		if err == nil {
			var paths []string
			for _, l := range m.Outputs[m.Results:] {
				paths = append(paths, l.Path)
			}
			got = strings.Join(paths, " ")
		}
		if err == nil && got != c.want || err != nil && !strings.Contains(got, c.want) {
			t.Errorf("%s gives %s, want %s", c.probe, got, c.want)
		}
	}
	for rule, want := range map[string]string{"f/a/norm": "", "norm/d": "", "f/b/c/norm": "", "f/norm/d": "", "f/c": "a.plan:1:1: 'f/c' matches no function or variable"} {
		m, err := Compile(files, "f", Options{Dims: map[string]int64{"i": 4}, Plan: planned(t, rule+": compute f64")})
		if want == "" && (err != nil || !strings.Contains(m.MLIR, "f64")) || want != "" && !strings.Contains(fmt.Sprint(err), want) {
			t.Errorf("a rule for %s gives %v, want %q", rule, err, want)
		}
	}
}

func planned(t *testing.T, text string) plan.Plan {
	p, errs := plan.Parse("a.plan", text)
	if len(errs) > 0 {
		t.Fatal(errs[0])
	}
	return p
}

// The checker finds the lines of a plan that fit no function, without compiling any.
func TestPlans(t *testing.T) {
	src := "type W\n    k : [i o]float\nf(x[b i], w : W)\n    h = g(x, w)\n    y = fold i < x.i with s = 0:\n        s + sum{b o} h^2\n    y, h\ng(x[i ...], w : W) = x *i w.k\nsize(x[(i)]) = sum{i} x^2\n"
	r := Check([]*syntax.File{syntax.Parse("a.tensy", src)})
	if len(r.Errors) > 0 {
		t.Fatal(r.Errors[0])
	}
	for line, want := range map[string]string{
		"f/h: log; log size; bf16": "",
		"h/g: log":                 "",
		"(g|f)/w: storage bf16":    "", // a parameter
		"f/w: log":                 "'f/w' matches nothing to log",
		"g/h: f64":                 "'g/h' matches no function or variable",
		"f/a.g: f64":               "'f/a.g' matches no function or variable. Paths leave out the file, as in f/g",
		"f/y: recompute; save":     "",
		"f: recompute":             "",
		"f/h: recompute":           "'f/h' matches no loop",
		"g: fused":                 "",
		"f/z: fused":               "'f/z' matches no attention",
		"f/h: log g":               "log needs a function of one argument, and g has 2",
		"f/h: log sise":            "there is no function 'sise'",
	} {
		got := ""
		for _, err := range r.Plan(planned(t, line)) {
			got += err.Msg
		}
		if got != want {
			t.Errorf("%s gives %q, want %q", line, got, want)
		}
	}
}

// quoted finds the example that shares the most top-level definition lines with a block of the README, or "".
func quoted(block string, examples map[string]string) string {
	best, bestCount := "", 0
	for _, path := range slices.Sorted(maps.Keys(examples)) {
		n := 0
		for _, l := range strings.Split(block, "\n") {
			if l == "" || l == "index" || strings.ContainsAny(l[:1], " #)") {
				continue
			}
			if strings.Contains("\n"+examples[path], "\n"+l+"\n") {
				n++
			}
		}
		if n > bestCount {
			best, bestCount = path, n
		}
	}
	return best
}

// The README shows whole plans.
func TestReadmePlans(t *testing.T) {
	readme, err := os.ReadFile("../../README.md")
	if err != nil {
		t.Fatal(err)
	}
	paths, _ := filepath.Glob("../../examples/*.plan")
	checked := 0
	for _, p := range paths {
		rel := "examples/" + filepath.Base(p)
		if !strings.Contains(string(readme), "("+rel+")") {
			continue
		}
		checked++
		if src, err := os.ReadFile(p); err != nil || !strings.Contains(string(readme), "```text\n"+string(src)+"```") {
			t.Errorf("the README does not show %s: %v", p, err)
		}
	}
	if checked == 0 {
		t.Error("there is no plan in the README")
	}
}

func TestDocuments(t *testing.T) {
	paths, err := filepath.Glob("../../examples/*.tensy")
	if err != nil {
		t.Fatal(err)
	}
	examples, all := map[string]string{}, ""
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		examples[p], all = string(src), all+string(src)+"\n"
	}
	checked := 0
	for _, name := range []string{"docs/grammar.md", "docs/plan.md", "docs/tour.md", "README.md"} {
		doc, err := os.ReadFile("../../" + name)
		if err != nil {
			continue
		}
		checked++
		// Every block of the README belongs to the example that it quotes, or that its section quoted before.
		// Other documents are one program.
		programs, home, lines := map[string]string{}, "", strings.Split(string(doc), "\n")
		for i := 0; i < len(lines); i++ {
			if strings.HasPrefix(lines[i], "## ") {
				home = ""
			}
			if lines[i] != "```tensy" {
				continue
			}
			from := i + 1
			for i = from; lines[i] != "```"; i++ {
			}
			block := strings.Join(lines[from:i], "\n") + "\n"
			if found := quoted(block, examples); found != "" && name == "README.md" {
				home = found
			}
			block = strings.Replace(block, "main(", fmt.Sprintf("main%d(", from), 1)                 // each program has its own
			programs[home] += strings.Repeat("\n", from-strings.Count(programs[home], "\n")) + block // keeps the line numbers
		}
		if len(programs) == 0 {
			t.Errorf("%s has no programs", name)
		}
		for home, code := range programs {
			at := filepath.Join("../../examples", filepath.Base(name)) // beside the files that it uses
			if !strings.Contains(code, "\nindex\n") {
				code += regexp.MustCompile(`(?m)^index\n( .*\n)+`).FindString(examples[home])
			}
			for again := true; again; {
				again = false
				files := syntax.Complete([]*syntax.File{syntax.Parse(at, code)}, os.ReadFile)
				for _, e := range Check(files).Errors {
					if e.Pos.File != at {
						continue
					}
					// The README quotes examples without everything that they use.
					if name == "README.md" && e.Missing != nil {
						if found := regexp.MustCompile(`(?m)^(type )?` + regexp.QuoteMeta(e.Missing.ID) + `(\(.*)?\n([ )].*\n)*`).FindString(examples[home] + "\n" + all); found != "" {
							code += found
							again = true
							break
						}
					}
					t.Errorf("%s, with the rest of %s: %v", name, home, e)
				}
			}
		}
	}
	if checked < 2 {
		t.Errorf("found only %d documents", checked)
	}
}

// A record's fields are reported where the type declares them, so hovering any mention shows their lengths.
func TestInspectFields(t *testing.T) {
	src := "type W\n    k : [i o]float\n    b : [o]float\nf(x[i], w : W) = x *i w.k + w.b\n"
	o := Options{Dims: map[string]int64{"i": 3, "o": 5}, Inspection: &Inspection{}}
	if _, err := Compile([]*syntax.File{syntax.Parse("t.tensy", src)}, "f", o); err != nil {
		t.Fatal(err)
	}
	got := map[string]string{}
	for _, b := range o.Inspection.Bindings {
		got[fmt.Sprintf("%s %d:%d", b.Name, b.Line, b.Col)] = fmt.Sprint(b.Context, b.Axes, b.Dims)
	}
	for at, want := range map[string]string{"k 2:4": "f/w.k[i o] [3 5]", "b 3:4": "f/w.b[o] [5]"} {
		if got[at] != want {
			t.Errorf("%s: got %q, want %q (all %v)", at, got[at], want, got)
		}
	}
}

func TestPlotPlan(t *testing.T) {
	src := `f(a[b h q k]) → [b h q k]
    z = a + 1
    z
g(x[c s t]) → [c s t] = x + 1
`
	files := []*syntax.File{syntax.Parse("a.tensy", src)}
	dims := map[string]int64{"b": 2, "h": 3, "q": 4, "k": 5}

	// Valid result plot + inner log; plot (and separate-line plot matching a logged slice).
	p := planned(t, "out: plot row=b col=h y=q x=k\nf/z[b=0,k=::2]: log\nf/z: plot col=h y=q x=k\n")
	m, err := Compile(files, "f", Options{Dims: dims, Plan: p})
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Outputs) != 2 {
		t.Fatalf("got %d outputs, want 2", len(m.Outputs))
	}
	if got := m.Outputs[0].View; got["row"] != "b" || got["col"] != "h" || got["y"] != "q" || got["x"] != "k" {
		t.Errorf("result View = %v", got)
	}
	if got := m.Outputs[1].View; got["col"] != "h" || got["y"] != "q" || got["x"] != "k" {
		t.Errorf("probe View = %v", got)
	}
	if got := m.Outputs[1].Ticks["k"]; got != [2]int64{0, 2} {
		t.Errorf("probe Ticks[k] = %v, want [0 2]", got)
	}

	// Validation errors caught at compile time.
	for rule, want := range map[string]string{
		"out: plot col=h y=q x=k":           "index 'b' of 'out' has no role in plot",
		"out: plot row=b col=h y=q x=nope":  "'out' has no index 'nope' to plot",
		"out: plot row=b y=q x=k rgb=h":     "", // h has length 3 -> valid rgb!
		"out: plot row=h y=q x=k rgb=b":     "plot role 'rgb' needs length 3, but 'b' has 2",
		"f/z[b=0]: plot col=h y=q x=k":      "matches nothing to plot", // plot does not imply log
		"f/z[b=0]: log; plot col=h y=q x=k": "",                        // log; plot attaches without duplicating
	} {
		m, err := Compile(files, "f", Options{Dims: dims, Plan: planned(t, rule)})
		if want == "" && err != nil {
			t.Errorf("%q failed unexpectedly: %v", rule, err)
		} else if want != "" && (err == nil || !strings.Contains(err.Error(), want)) {
			t.Errorf("%q gives %v, want %q", rule, err, want)
		}
		if rule == "f/z[b=0]: log; plot col=h y=q x=k" && err == nil && len(m.Outputs) != 2 {
			t.Errorf("log; plot duplicated outputs: got %d, want 2", len(m.Outputs))
		}
	}

	// band role requires length 3 (low, middle, high).
	if _, err := Compile(files, "g", Options{Dims: map[string]int64{"c": 2, "s": 3, "t": 10}, Plan: planned(t, "out: plot hue=c band=s x=t")}); err != nil {
		t.Errorf("valid band=3 failed: %v", err)
	}
	if _, err := Compile(files, "g", Options{Dims: map[string]int64{"c": 2, "s": 4, "t": 10}, Plan: planned(t, "out: plot hue=c band=s x=t")}); err == nil || !strings.Contains(err.Error(), "plot role 'band' needs length 3") {
		t.Errorf("band=4 gave %v, want length-3 error", err)
	}
}

func TestCheckPlotPlan(t *testing.T) {
	src := `step_fn(x) = x * 0.9
main()
    after = for r < 4: r * 1.0
    seq = scan step < 10 with s = 1.0:
        v = step_fn(s)
        v
    after, seq
`
	files := []*syntax.File{syntax.Parse("a.tensy", src)}
	r := Check(files)
	if len(r.Errors) > 0 {
		t.Fatalf("check failed: %v", r.Errors)
	}
	for rule, want := range map[string]string{
		"out_0: plot x=r":               "",
		"out_1: plot x=step":            "",
		"after: log; plot x=r":          "",
		"v[step=::2]: log; plot x=step": "",
		"after: log; plot x=nope":       "'after' has no index 'nope' to plot (it has r)",
		"out_1: plot x=nope":            "'out_1' has no index 'nope' to plot (it has step)",
		"out_9: plot x=r":               "'out_9' matches no result",
		"after: plot x=r":               "'after' is not logged; add log to plot an inner value",
		"v[step=0]: log; plot x=step":   "'v' is a scalar and has no index 'step' to plot",
		"bogus: plot x=r":               "'bogus' matches no function or variable",
	} {
		errs := r.Plan(planned(t, rule))
		if want == "" {
			if len(errs) > 0 {
				t.Errorf("%q failed unexpectedly: %v", rule, errs)
			}
			continue
		}
		if len(errs) == 0 || !strings.Contains(errs[0].Error(), want) {
			t.Errorf("%q gave %v, want %q", rule, errs, want)
		}
		if strings.HasPrefix(rule, "out_") && len(errs) > 0 && strings.Contains(errs[0].Error(), "add log") {
			t.Errorf("%q wrongly advised adding log: %v", rule, errs[0])
		}
	}
}

// A name in a plot is an index, or else a value with numbers along just one index of what is drawn.
func TestPlotCoordinates(t *testing.T) {
	files := []*syntax.File{syntax.Parse("a.tensy", `half(x[r]) → [r]
    scale = for r: x + 1
    scale / 2
other(x[c]) → [c]
    mix = for c: x + 1
    mix / 2
main()
    rate  = for r < 4: 0.1 * r
    mix   = rate + 1
    wide  = for r < 4, c < 3: r + c
    good  = rate > 0.1
    lr    = for lr < 4: 10.0^(-lr)
    short = for r < 3: 2 * r
    a     = half(rate)
    b     = half(a)
    both  = for lr < 4: 2.0 * lr
    walk  = scan step < 9 with s = 0.0:
        time = 0.5 * step
        s + time
    a, both, walk
`)}
	report := Check(files)
	if len(report.Errors) > 0 {
		t.Fatal(report.Errors)
	}
	none := "to plot (it has r), and no value '%' has numbers along just one of them"
	for _, c := range []struct {
		rule, checked, run string
		coord              map[string]string // of the output that the rule draws
	}{
		{"out_0: plot x=r", "", "", nil},
		{"out_0: plot x=rate", "", "", map[string]string{"r": "coord:main/rate"}},
		{"out_0: plot x=b/half/scale", "", "", map[string]string{"r": "coord:main/b/half/scale"}},
		{"out_1: plot x=main/lr", "", "", map[string]string{"lr": "coord:main/lr"}},
		{"out_2: plot x=time", "", "", map[string]string{"step": "coord:main/walk/time"}},
		{"time[step=1::4]: log; plot x=walk", "", "", map[string]string{"step": "coord:main/walk"}},
		{"wide: log; plot y=c x=rate", "", "", map[string]string{"r": "coord:main/rate"}},
		{"wide: log; plot x=mix hue=c", "", "", map[string]string{"r": "coord:main/mix"}}, // not the one in other
		{"wide[c=0]: log; plot x=rate", "", "", map[string]string{"r": "coord:main/rate"}},
		{"wide[r=1:3]: log; plot x=rate hue=c", "", "", map[string]string{"r": "coord:main/rate"}},
		{"out_0: plot x=nope", none, none, nil},
		{"out_0: plot x=wide", none, none, nil},
		{"out_0: plot x=time", none, none, nil},
		{"wide[r=1]: log; plot x=rate", "(it has c)", "(it has c)", nil},
		{"wide: log; plot x=rate hue=r", "cannot be both 'x' and 'hue'", "cannot be both 'x' and 'hue'", nil},
		{"wide: log; plot x=rate y=short", "cannot be both 'x' and 'y'", "cannot be both 'x' and 'y'", nil},
		{"out_0: plot x=good", none, none, nil}, // true or false
		// These need lengths, or to know which function runs.
		{"out_0: plot x=short", "", "'main/short' has 3 entries along 'r', but 'out_0' has 4", nil},
		{"wide[r=:2]: log; plot x=short hue=c", "", "'main/short' has 3 entries along 'r', but 'main/wide[r=:2]' has 4", nil},
		{"out_0: plot x=scale", "", "'scale' can be main/a/half/scale or main/b/half/scale here. Write more of its path", nil},
		{"out_1: plot x=lr", "", "'lr' is an index of 'out_1' and also the value main/lr. Write x=main/lr for the value, or rename one of them", nil},
	} {
		name, _, _ := strings.Cut(c.rule[strings.LastIndex(c.rule, "x=")+2:], " ")
		p := planned(t, c.rule)
		m, err := Compile(files, "main", Options{Plan: p, Plot: true})
		var checked error
		if errs := report.Plan(p); len(errs) > 0 {
			checked = errs[0]
		}
		for _, x := range []struct {
			err  error
			want string
		}{{err, c.run}, {checked, c.checked}} {
			want := strings.ReplaceAll(x.want, "%", name)
			if (want == "") != (x.err == nil) || x.err != nil && !strings.Contains(x.err.Error(), want) {
				t.Errorf("%q gives %v, not %q", c.rule, x.err, want)
			}
		}
		if err != nil {
			continue
		}
		var coord map[string]string
		outputs := map[string][]int64{}
		for _, l := range m.Outputs {
			outputs[l.Path] = l.Dims
			if l.Coord != nil {
				coord = l.Coord
			}
		}
		if !maps.Equal(coord, c.coord) {
			t.Errorf("%q reads %v, not %v", c.rule, coord, c.coord)
		}
		for _, path := range coord {
			if len(outputs[path]) != 1 {
				t.Errorf("%q does not return %s, only %v", c.rule, path, outputs)
			}
		}
		// Without drawing, a plot leaves no trace in the program.
		quiet, err := Compile(files, "main", Options{Plan: p})
		if err != nil {
			t.Errorf("%q fails without drawing: %v", c.rule, err)
			continue
		}
		plain, err := Compile(files, "main", Options{Plan: slices.DeleteFunc(slices.Clone(p), func(r plan.Rule) bool { return r.Key == "plot" })})
		if err != nil || quiet.MLIR != plain.MLIR || len(quiet.Outputs) != len(m.Outputs)-len(coord) {
			t.Errorf("%q changes a program that draws nothing (%v)", c.rule, err)
		}
	}

	// An input can say where measurements lie. The standard library, whose functions return anything, must not hide a wrong name.
	files = []*syntax.File{syntax.Parse("b.tensy", "main(time[t], x[t]) = 2 * x\n")}
	for rule, want := range map[string]string{"out: plot x=time": "", "out: plot x=tine": "no index 'tine' to plot"} {
		m, err := Compile(files, "main", Options{Dims: map[string]int64{"t": 3}, Plan: planned(t, rule), Plot: true})
		errs := Check(files).Plan(planned(t, rule))
		if want == "" && (err != nil || len(errs) > 0 || m.Outputs[0].Coord["t"] != "coord:main/time") {
			t.Errorf("%q gives %v and %v", rule, err, errs)
		} else if want != "" && (err == nil || len(errs) == 0 || !strings.Contains(err.Error(), want) || !strings.Contains(errs[0].Error(), want)) {
			t.Errorf("%q gives %v and %v, not %q", rule, err, errs, want)
		}
	}
}
