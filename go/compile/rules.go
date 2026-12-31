package compile

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"tensy/syntax"
)

// formula says how a length follows from those of a function's parameters, as in x.p // 2.
type formula struct {
	op    string // an operator, min, max, or "" for a name or number. The parts of "if" are then, condition and else
	parts []*formula
	name  string
	n     int64
	size  int // how many parts it has, and they have
}

// Nobody reads a longer formula, and a + a for a = b + b and so on would be endless.
const longest = 60

func number(n int64) *formula     { return &formula{n: n} }
func named(name string) *formula  { return &formula{name: name} }
func (f *formula) isNumber() bool { return f.op == "" && f.name == "" }
func (f *formula) isLength() bool { return strings.Contains(f.name, ".") }

// branches says whether the value is one of several.
func (f *formula) branches() bool {
	return f.op == "if" || f.op == "min" || f.op == "max" || slices.ContainsFunc(f.parts, (*formula).branches)
}

// short is the letter of a length, which is c for w.wa.c.
func (f *formula) short() string { return f.name[strings.LastIndex(f.name, ".")+1:] }

// mentions says whether a part of the formula is as wanted.
func (f *formula) mentions(want func(*formula) bool) bool {
	return want(f) || slices.ContainsFunc(f.parts, func(p *formula) bool { return p.mentions(want) })
}

// depth is 1 for a formula about arrays, and 2 for one about arrays in records.
func (f *formula) depth() int {
	n := min(2, strings.Count(f.name, "."))
	for _, p := range f.parts {
		n = max(n, p.depth())
	}
	return n
}

var precedence = map[string]int{"if": 1, "or": 2, "and": 3, "=": 4, "≠": 4, "<": 4, "≤": 4, ">": 4, "≥": 4, "+": 5, "-": 5, "*": 6, "//": 6, "%": 6, "^": 7, "min": 8, "max": 8}

func (f *formula) String() string {
	switch {
	case f.name != "":
		return f.name
	case f.op == "":
		return fmt.Sprint(f.n)
	case f.op == "min", f.op == "max":
		return fmt.Sprintf("%s(%s, %s)", f.op, f.parts[0], f.parts[1])
	}
	in := make([]string, len(f.parts))
	for i, p := range f.parts {
		in[i] = p.String()
		b1 := precedence[p.op] < precedence[f.op]
		b2 := precedence[p.op] == precedence[f.op]
		b3 := i > 0 && !(p.op == f.op && (f.op == "+" || f.op == "*"))
		b4 := p.op != f.op && precedence[f.op] == precedence["*"] // (a // b) * c is easier to read
		if p.op != "" && (b1 || b2 && (b3 || b4)) {
			in[i] = "(" + in[i] + ")"
		}
	}
	switch f.op {
	case "if":
		return in[0] + " if " + in[1] + " else " + in[2]
	case "^":
		return in[0] + "^" + in[1]
	}
	return in[0] + " " + f.op + " " + in[1]
}

// value computes a formula from the values of its names. A condition gives 0 or 1.
func (f *formula) value(at map[string]int64) (int64, bool) {
	if f.op == "" {
		n, ok := at[f.name]
		if f.name == "" {
			n, ok = f.n, true
		}
		return n, ok
	}
	var v []int64
	for _, p := range f.parts {
		n, ok := p.value(at)
		if !ok {
			return 0, false
		}
		v = append(v, n)
	}
	yes := func(b bool) (int64, bool) {
		if b {
			return 1, true
		}
		return 0, true
	}
	switch a, b := v[0], v[1]; f.op {
	case "+":
		return a + b, true
	case "-":
		return a - b, true
	case "*":
		return a * b, true
	case "//", "%":
		if b == 0 {
			return 0, false
		}
		q := a / b
		if a%b != 0 && (a < 0) != (b < 0) {
			q--
		}
		if f.op == "%" {
			return a - q*b, true
		}
		return q, true
	case "^":
		n := int64(1)
		for range b {
			n *= a
		}
		return n, b >= 0 && b < 63
	case "=":
		return yes(a == b)
	case "≠":
		return yes(a != b)
	case "<":
		return yes(a < b)
	case "≤":
		return yes(a <= b)
	case ">":
		return yes(a > b)
	case "≥":
		return yes(a >= b)
	case "and", "min":
		return min(a, b), true
	case "or", "max":
		return max(a, b), true
	case "if":
		if b != 0 {
			return a, true
		}
		return v[2], true
	}
	return 0, false
}

// build joins formulas and simplifies the result. It gives nil if a part is unknown or the result is too long.
func build(op string, parts ...*formula) *formula {
	if slices.Contains(parts, nil) {
		return nil
	}
	f := &formula{op: op, parts: parts, size: 1}
	for _, p := range parts {
		f.size += max(p.size, 1)
	}
	if f.size > longest {
		return nil
	}
	if !slices.ContainsFunc(parts, func(p *formula) bool { return !p.isNumber() }) {
		if n, ok := f.value(nil); ok {
			return number(n)
		}
	}
	l, r := parts[0], parts[1]
	is := func(f *formula, n int64) bool { return f.isNumber() && f.n == n }
	switch op {
	case "if": // k if k < x.i else x.i
		if c := r; len(c.parts) == 2 && c.parts[0].String() == l.String() && c.parts[1].String() == parts[2].String() {
			if to := map[string]string{"<": "min", "≤": "min", ">": "max", "≥": "max"}[c.op]; to != "" {
				return build(to, l, parts[2])
			}
		}
	case "+", "-":
		if is(r, 0) {
			return l
		} else if is(l, 0) && op == "+" {
			return r
		} else if op == "+" && (r.op == "+" || r.op == "-") {
			return build(r.op, build("+", l, r.parts[0]), r.parts[1])
		} else if op == "+" && r.isNumber() && l.op == "+" && l.parts[1].isNumber() {
			return build("+", l.parts[0], number(l.parts[1].n+r.n))
		}
	case "*": // The number goes first, as in 4 * x.p.
		if r.isNumber() {
			l, r = r, l
		}
		if r.op == "*" && r.parts[0].isNumber() {
			return build("*", build("*", l, r.parts[0]), r.parts[1])
		} else if l.op == "*" && l.parts[0].isNumber() {
			return build("*", l.parts[0], build("*", l.parts[1], r))
		} else if is(l, 1) {
			return r
		}
		f.parts = []*formula{l, r}
	case "//":
		if q := quotient(l, r); q != nil {
			return q
		} else if l.op == "//" && l.parts[1].isNumber() && r.isNumber() {
			return build("//", l.parts[0], number(l.parts[1].n*r.n))
		}
	case "%":
		if quotient(l, r) != nil {
			return number(0)
		}
	}
	return f
}

// quotient divides a by b if that never leaves a rest.
func quotient(a, b *formula) *formula {
	switch {
	case b.isNumber() && b.n == 0:
		return nil
	case a.String() == b.String():
		return number(1)
	case b.isNumber() && b.n == 1:
		return a
	case a.isNumber() && b.isNumber() && a.n%b.n == 0:
		return number(a.n / b.n)
	case b.op == "*":
		if q := quotient(a, b.parts[0]); q != nil {
			return quotient(q, b.parts[1])
		}
	case a.op == "*":
		for i, p := range a.parts {
			if q := quotient(p, b); q != nil {
				return build("*", q, a.parts[1-i])
			}
		}
	}
	return nil
}

// exact says that the division q leaves no rest.
func exact(q *formula) *formula { return build("=", build("%", q.parts...), number(0)) }

func contains(all []*formula, f *formula) bool {
	return slices.ContainsFunc(all, func(old *formula) bool { return old.String() == f.String() })
}

// ---- what the last evaluation remembers ----

// tracer remembers how lengths came about, and what has to hold for them. Its
// evaluation follows two that found no error, so lengths that differ now have to be equal.
type tracer struct {
	how    map[int64][]*formula
	laws   []*formula
	stated map[string]bool // laws that an assertion states
}

// visible tells whether the key of a made-up length, such as x.p, is a name for the reader.
func visible(key string) bool {
	return !strings.HasPrefix(key, "…") && !strings.HasPrefix(key, "-") && !strings.Contains(key, "|")
}

// numbers are the values of all names in formulas.
func (t *sampler) numbers() map[string]int64 {
	out := maps.Clone(t.given)
	for key, n := range t.value {
		if visible(key) {
			out[key] = n
		}
	}
	return out
}

// formulas are the ways to write a length, best first.
func (t *sampler) formulas(n int64) []*formula {
	var out []*formula
	for _, key := range slices.Sorted(maps.Keys(t.value)) {
		if visible(key) && t.value[key] == n {
			out = append(out, named(key))
		}
	}
	out = append(out, t.how[n]...)
	slices.SortStableFunc(out, func(a, b *formula) int {
		rank := func(f *formula) int {
			if f.isNumber() {
				return -1
			}
			return len(f.parts)*2 + strings.Count(f.name, ".")
		}
		return cmp.Compare(rank(a), rank(b))
	})
	return out
}

func (t *sampler) formula(n int64) *formula {
	if t != nil && t.tracer != nil {
		if all := t.formulas(n); len(all) > 0 {
			return all[0]
		}
	}
	return nil
}

func (t *sampler) product(dims ...int64) *formula {
	f := number(1)
	for _, n := range dims {
		f = build("*", f, t.formula(n))
	}
	return f
}

// learn notes how a length came about.
func (t *sampler) learn(n int64, f *formula) {
	if t == nil || t.tracer == nil || f == nil {
		return
	}
	if !contains(t.how[n], f) {
		t.how[n] = append(t.how[n], f)
	}
}

// follow is a length that follows from others.
func (t *sampler) follow(n int64, f *formula) int64 {
	n = t.stand(n, f)
	t.learn(n, f)
	return n
}

// stand is the length that an index gets where the source asks for n. Made-up lengths can come in the wrong order,
// which would make it negative.
func (t *sampler) stand(n int64, f *formula) int64 {
	if t != nil && n < 0 {
		n = t.length(fmt.Sprint(n))
	}
	if t != nil && t.tracer != nil && f != nil && f.branches() {
		n = t.length("-" + f.String()) // otherwise it looks like one of the branches
	}
	return n
}

// add counts the terms of a sum. The number has the name "".
func (f *formula) add(times int64, to map[string]int64) {
	switch f.op {
	case "+", "-":
		f.parts[0].add(times, to)
		if f.op == "-" {
			times = -times
		}
		f.parts[1].add(times, to)
	case "":
		if f.name == "" {
			times *= f.n
		}
		to[f.name] += times
	default:
		to[f.String()] += times
	}
}

// always tells whether a ≥ b holds since b is a part of a, as in x.p + 2 ≥ x.p + 1.
func (f *formula) always() bool {
	if f.op != "≥" {
		return false
	}
	rest := map[string]int64{}
	f.parts[0].add(1, rest)
	f.parts[1].add(-1, rest)
	for name, n := range rest {
		if n < 0 || n > 0 && name != "" && !named(name).isLength() {
			return false
		}
	}
	return true
}

// law notes what has to hold.
func (t *sampler) law(f *formula, stated bool) {
	if t == nil || t.tracer == nil || f == nil || f.isNumber() || f.always() {
		return
	}
	text := f.String()
	if t.stated[text] = t.stated[text] || stated; !contains(t.laws, f) {
		t.laws = append(t.laws, f)
	}
}

// equal notes that two lengths have to be equal, unless they have the same letter.
func (t *sampler) equal(a, b *formula, stated bool) {
	if a == nil || b == nil || a.String() == b.String() || a.isLength() && b.isLength() && a.short() == b.short() {
		return
	}
	if a.op == "+" && b.op == "+" && a.parts[1].String() == b.parts[1].String() {
		t.equal(a.parts[0], b.parts[0], stated)
		return
	}
	b1 := a.isNumber()
	b2 := b.isLength() && !a.isLength() && !b1
	b3 := a.isLength() && b.isLength() && b.name < a.name
	if b1 || b2 || b3 {
		a, b = b, a
	}
	for _, x := range [][]*formula{{a, b}, {b, a}} {
		for i, by := range x[1].parts {
			if x[1].op != "*" {
				break
			}
			other := x[1].parts[1-i]
			if build("//", x[0], by).String() == other.String() {
				// Halving and doubling p gives p again only if p is even.
				t.law(build("=", build("%", x[0], by), number(0)), stated)
				return
			} else if other.op == "//" && other.parts[0].String() == x[0].String() && contains(t.laws, exact(other)) {
				t.equal(by, other.parts[1], stated)
				return
			}
		}
	}
	t.law(build("=", a, b), stated)
}

// split divides an axis of length n into parts, one of which has an unknown length.
func (t *sampler) split(n int64, known ...int64) (size int64, ok bool) {
	if t == nil || t.tracer == nil {
		return 0, false
	}
	whole, part := t.formula(n), t.product(known...)
	q, rest := build("//", whole, part), build("%", whole, part)
	if q == nil {
		return 0, false
	}
	size = n
	for _, k := range known {
		size /= k
	}
	if !rest.isNumber() || size == 0 {
		t.law(build("=", rest, number(0)), false)
		size = t.length("-" + q.String())
	}
	t.learn(size, q)
	return size, true
}

// ---- what a signature says ----

// trace evaluates f a third time and remembers how its lengths follow from each other.
func (r *Report) trace(f *syntax.Func, earlier *sampler) (*sampler, *syntax.Error) {
	t := newSampler(earlier)
	t.tracer = &tracer{how: map[int64][]*formula{}, stated: map[string]bool{}}
	quiet := newReport(r.files)
	quiet.Spare = r.Spare // this round tells min(k, x.p) from k
	return t, quiet.fitted(r.files, f, t)
}

// rules lists what callers cannot see from the indices: how long those are that only the
// result has, and what has to hold for the others.
// The first `own` of them are about the result.
func (r *Report) rules(f *syntax.Func, rounds ...*sampler) (out []*formula, own int) {
	t, err := r.trace(f, rounds[1])
	if err != nil {
		return nil, 0
	}
	actual := func(t *sampler, n int64) int64 {
		for key, fake := range t.value {
			if below, err := strconv.ParseInt(key, 10, 64); err == nil && fake == n {
				return below // This made-up length stands for a negative one.
			}
		}
		return n
	}
	// agree tells whether a formula has the wanted value in both earlier rounds.
	agree := func(f *formula, want func(*sampler) (int64, bool)) bool {
		return !slices.ContainsFunc(rounds, func(t *sampler) bool {
			a, ok1 := f.value(t.numbers())
			b, ok2 := want(t)
			return !ok1 || !ok2 || actual(t, a) != actual(t, b)
		})
	}
	holds := func(f *formula) bool {
		if f.op == "=" {
			return agree(f.parts[0], func(t *sampler) (int64, bool) { return f.parts[1].value(t.numbers()) })
		}
		return agree(f, func(*sampler) (int64, bool) { return 1, true })
	}
	for _, axis := range t.order {
		name, want := named("out."+axis), func(t *sampler) (int64, bool) { return t.result[axis], true }
		all := t.formulas(t.result[axis])
		// An index of a parameter can have the same name and length, at least once the other rules hold.
		if slices.ContainsFunc(slices.Collect(maps.Keys(t.value)), func(key string) bool {
			f := named(key)
			return visible(key) && f.isLength() && f.short() == axis && agree(f, want)
		}) {
			continue
		}
		if at := slices.IndexFunc(all, func(f *formula) bool { return agree(f, want) }); at >= 0 {
			out = append(out, build("=", name, all[at]))
		}
	}
	own = len(out)
	for _, f := range divisors(t.laws) {
		b1 := t.stated[f.String()] || holds(f)
		b2 := !t.stated[f.String()] && f.op == "=" && f.parts[0].isLength() && f.parts[1].mentions(func(x *formula) bool {
			return x.isLength() && x.short() == f.parts[0].short() && holds(build("=", f.parts[0], x)) // as in y.p = 16 * (x.p // 16)
		})
		if b1 && !b2 && !contains(out, f) {
			out = append(out, f)
		}
	}
	// Without a rest, x.p = 2 * y.q says y.q = x.p // 2 and x.p % 2 = 0.
	for i := 0; i < len(out); i++ {
		if out[i].op == "=" && out[i].parts[0].isLength() && out[i].parts[1].op == "//" {
			q := out[i].parts[1]
			whole := exact(q).String()
			if j := slices.IndexFunc(out, func(f *formula) bool { return f.String() == whole }); j >= 0 {
				out[i] = build("=", q.parts[0], build("*", out[i].parts[0], q.parts[1]))
				if out = slices.Delete(out, j, j+1); j < i {
					i--
				}
			}
		}
	}
	// What the source says comes first, and lengths inside records last.
	rank := func(f *formula) int {
		if t.stated[f.String()] {
			return 0
		}
		return f.depth()
	}
	slices.SortStableFunc(out[own:], func(a, b *formula) int { return cmp.Compare(rank(a), rank(b)) })
	return out, own
}

// where writes the rules behind a signature.
func where(rules []*formula, own int) string {
	var out []string
	for i, f := range rules {
		if i == own+3 {
			out = append(out, fmt.Sprintf("%d more", len(rules)-i))
			break
		}
		out = append(out, f.String())
	}
	if len(out) == 0 {
		return ""
	}
	return " where " + strings.Join(out, " and ")
}

// divisors merges x.p % 2 = 0 and (x.p // 2) % 2 = 0 into x.p % 4 = 0.
func divisors(laws []*formula) []*formula {
	// parts reads x % n = 0.
	parts := func(f *formula) (x *formula, n int64) {
		if f.op == "=" && f.parts[0].op == "%" && f.parts[0].parts[1].isNumber() && f.parts[1].isNumber() && f.parts[1].n == 0 {
			return f.parts[0].parts[0], f.parts[0].parts[1].n
		}
		return nil, 0
	}
	laws = slices.Clone(laws)
	for i := 0; i < len(laws); i++ {
		x, n := parts(laws[i])
		for j := 0; x != nil && j < len(laws); j++ {
			y, m := parts(laws[j])
			if i == j || y == nil {
				continue
			}
			b1 := y.String() == x.String()
			b2 := y.op == "//" && y.parts[1].isNumber() && y.parts[0].String() == x.String() && n%y.parts[1].n == 0
			if b2 {
				m *= y.parts[1].n
			}
			if b1 || b2 {
				a, b := n, m
				for b != 0 {
					a, b = b, a%b
				}
				laws[i] = build("=", build("%", x, number(n/a*m)), number(0))
				laws = slices.Delete(laws, j, j+1)
				i = -1 // start again, since this can allow another merge
				break
			}
		}
	}
	return laws
}
