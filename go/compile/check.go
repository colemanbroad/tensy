package compile

import (
	"cmp"
	"fmt"
	"slices"

	"tensy/graph"
	"tensy/syntax"
)

// Report is what checking finds.
type Report struct {
	Errors []*syntax.Error
	Types  map[syntax.Pos]string // of each name where it is bound
	Exprs  map[syntax.Expr]string
	Shown  map[string]string // the signature of each function
}

// Check evaluates every function with made-up lengths, so that an error does not depend on real ones.
func Check(files []*syntax.File) *Report {
	r := &Report{Types: map[syntax.Pos]string{}, Exprs: map[syntax.Expr]string{}, Shown: map[string]string{}}
	for _, f := range files {
		r.Errors = append(r.Errors, f.Errors...)
	}
	r.Errors = append(r.Errors, newCompiler(files).declare(files)...)
	broken := map[string]bool{} // files with errors in what other checks need
	for _, e := range r.Errors {
		broken[e.File] = true
	}
	if len(broken) > 0 {
		return r.sorted()
	}
	failed := map[*syntax.Func]*syntax.Error{}
	for _, f := range files {
		if err := r.constants(files, f); err != nil {
			r.Errors = append(r.Errors, err)
			broken[f.Path] = true
		}
	}
	for _, f := range files {
		for _, fn := range f.Funcs {
			if !broken[f.Path] {
				if err := r.function(files, fn); err != nil {
					failed[fn] = err
				}
			}
		}
	}
	// A function that uses a broken one repeats its error. Report only the source.
	for _, err := range failed {
		copied := err.From != nil && slices.ContainsFunc(slices.Collect(values(failed)), func(e *syntax.Error) bool { return e.From == nil && e.Pos == *err.From })
		if !copied && !(err.From != nil && broken[err.From.File]) {
			r.Errors = append(r.Errors, err)
		}
	}
	return r.sorted()
}

func values(m map[*syntax.Func]*syntax.Error) func(func(*syntax.Error) bool) {
	return func(yield func(*syntax.Error) bool) {
		for _, v := range m {
			if !yield(v) {
				return
			}
		}
	}
}

func (r *Report) sorted() *Report {
	slices.SortFunc(r.Errors, func(a, b *syntax.Error) int {
		return cmp.Or(cmp.Compare(a.File, b.File), cmp.Compare(a.Line, b.Line), cmp.Compare(a.Col, b.Col))
	})
	return r
}

func (r *Report) constants(files []*syntax.File, f *syntax.File) (err *syntax.Error) {
	c := newCompiler(files)
	c.sample, c.report = newSampler(nil), r
	defer func() {
		if e, ok := recover().(*syntax.Error); ok {
			err = e
		}
	}()
	c.file(f.Path)
	return nil
}

// function evaluates f with two sets of lengths, since one set could fit by accident.
func (r *Report) function(files []*syntax.File, f *syntax.Func) *syntax.Error {
	first := newSampler(nil)
	if err := r.fitted(files, f, first); err != nil {
		return err
	}
	return r.fitted(files, f, newSampler(first))
}

// fitted repeats the evaluation until the made-up lengths fit all requirements.
func (r *Report) fitted(files []*syntax.File, f *syntax.Func, t *sampler) *syntax.Error {
	for range 100 {
		c := newCompiler(files)
		c.sample, c.report = t, r
		t.changed, t.integers = false, 0
		clear(t.same)
		clear(t.misses)
		v, err := c.attempt(f)
		if !t.changed {
			if err == nil {
				r.Shown[f.ID] = signature(f, v.each(func(x *Val) *Val { return c.like(x, declared(f)) }))
			}
			return err
		}
	}
	return &syntax.Error{Pos: f.Pos, Msg: "the lengths of the indices contradict each other"}
}

func (c *Compiler) attempt(f *syntax.Func) (v *Val, err *syntax.Error) {
	defer func() {
		switch r := recover().(type) {
		case nil:
		case *syntax.Error:
			err = r
		default:
			panic(r)
		}
	}()
	return c.enter(f), nil
}

func signature(f *syntax.Func, v *Val) string {
	out := f.ID + "("
	for i, p := range f.Params {
		if i > 0 {
			out += ", "
		}
		out += p.ID
		switch t := p.Type; {
		case t == nil:
		case t.Elem == "":
			out += t.String()
		default:
			out += " : " + t.String()
		}
	}
	return out + ") → " + v.String()
}

// ---- made-up lengths ----

// sampler gives each index of a parameter its own length. Two lengths that
// must agree become one if an index can still move.
type sampler struct {
	value    map[string]int64
	moves    map[string]int
	same     map[int64]int64 // made equal during this evaluation
	changed  bool
	integers int
	misses   map[string]bool // positions outside their index, and by how much
	first    *sampler        // the lengths used before these
}

func newSampler(first *sampler) *sampler {
	return &sampler{value: map[string]int64{}, moves: map[string]int{}, same: map[int64]int64{}, misses: map[string]bool{}, first: first}
}

// missed notes a position outside its index. It reports whether that also happened with the first lengths.
func (t *sampler) missed(where string) bool {
	t.misses[where] = true
	return t.first != nil && t.first.misses[where]
}

// Every sample is 192 times its own prime, so it can be halved and split.
func (t *sampler) length(key string) int64 {
	if n, ok := t.value[key]; ok {
		return n
	}
	p, n := int64(5), len(t.value)
	if t.first != nil {
		n = 2*n + 3
	}
	for ; n >= 0; n-- {
		for p += 2; !prime(p); p += 2 {
		}
	}
	t.value[key] = 192 * p
	return 192 * p
}

func prime(p int64) bool {
	for d := int64(3); d*d <= p; d += 2 {
		if p%d == 0 {
			return false
		}
	}
	return true
}

// integer is the value of an int parameter that sets lengths.
func (t *sampler) integer() int64 {
	t.integers++
	values := []int64{2, 4, 3, 6, 8, 12}
	if t.first != nil {
		values = []int64{12, 3, 6, 2, 4, 8}
	}
	return values[(t.integers-1)%6]
}

func (t *sampler) find(n int64) int64 {
	for t.same[n] != 0 {
		n = t.same[n]
	}
	return n
}

const stuck = 9

// least counts how often the index behind a length has moved. Computed lengths are stuck.
func (t *sampler) least(n int64) int {
	moves := stuck
	for k, v := range t.value {
		if v == n {
			moves = min(moves, t.moves[k])
		}
	}
	return moves
}

// fit makes an index of length n split into parts whose product is known times rest.
func (c *Compiler) fit(n int64, parts []int64, known, rest int64) bool {
	t := c.sample
	if t == nil {
		return false
	}
	if n = t.find(n); t.least(n) > 0 && n != t.find(known*rest) {
		for _, p := range parts {
			if other := known / max(p, 1) * rest; p > 0 && n%other == 0 && t.least(p) < stuck {
				return c.unify(p, n/other)
			}
		}
	}
	return c.unify(n, known*rest)
}

// unify makes two lengths equal if one of them belongs to an index that can still move.
// An index that keeps moving has contradictory requirements, such as p and p // 2.
func (c *Compiler) unify(a, b int64) bool {
	t := c.sample
	if a == b {
		return true
	}
	if t == nil {
		return false
	}
	if a, b = t.find(a), t.find(b); a == b {
		return true
	}
	if t.least(b) < t.least(a) {
		a, b = b, a
	}
	if t.least(a) >= stuck {
		return false
	}
	for k, v := range t.value {
		if v == a {
			t.value[k] = b
			t.moves[k]++
		}
	}
	t.same[a], t.changed = b, true
	return true
}

// resize changes a made-up length. The result only has the right shape.
func (c *Compiler) resize(n *graph.Node, axis int, size int64) *graph.Node {
	if axis < 0 || n.Dims[axis] == size {
		return n
	}
	dims := slices.Clone(n.Dims)
	dims[axis] = size
	c.binders++
	return c.g.Arg(1000+c.binders, dims, n.DT)
}

// ---- declarations ----

// declare checks names and types that do not depend on evaluation.
func (c *Compiler) declare(files []*syntax.File) []*syntax.Error {
	var errs []*syntax.Error
	fail := func(at syntax.Pos, format string, args ...any) {
		errs = append(errs, &syntax.Error{Pos: at, Msg: fmt.Sprintf(format, args...)})
	}
	first := map[string]syntax.Pos{}
	global := func(n syntax.Name) {
		if old, ok := first[n.ID]; ok {
			fail(n.Pos, "'%s' is already defined at %s", n.ID, old)
		} else if builtins[n.ID] != "" || slices.Contains(syntax.Reductions, n.ID) || n.ID == "grad" || n.ID == "value_and_grad" {
			fail(n.Pos, "'%s' is built in", n.ID)
		}
		first[n.ID] = n.Pos
	}
	typ := func(t *syntax.Type, field bool) {
		if t == nil {
			return
		}
		seen := map[string]bool{}
		for _, s := range t.Slots {
			if seen[s.Name] {
				fail(t.Pos, "index '%s' appears twice", s.Name)
			}
			if field && s.Many {
				fail(t.Pos, "a field's index cannot stand for several. Write %s without parentheses", s.Name)
			}
			seen[s.Name] = true
		}
		if field && t.Rest {
			fail(t.Pos, "a field needs all its indices, so ... cannot appear here")
		}
		switch {
		case t.Elem == "", t.Elem == "float", t.Elem == "int", t.Elem == "bool", t.Elem[0] == '&', c.records[t.Elem] != nil:
		default:
			fail(t.Pos, "unknown type '%s'", t.Elem)
		}
	}
	for _, f := range files {
		for _, r := range f.Records {
			global(r.Name)
			seen := map[string]bool{}
			for _, p := range r.Fields {
				if seen[p.ID] {
					fail(p.Pos, "field '%s' appears twice", p.ID)
				}
				seen[p.ID] = true
				typ(p.Type, true)
			}
			if c.contains(r, r, map[*syntax.Record]bool{}) {
				fail(r.Pos, "%s contains itself", r.ID)
			}
		}
		for _, fn := range f.Funcs {
			global(fn.Name)
			seen := map[string]bool{}
			for _, p := range fn.Params {
				if seen[p.ID] {
					fail(p.Pos, "parameter '%s' appears twice", p.ID)
				}
				seen[p.ID] = true
				typ(p.Type, false)
			}
			typ(fn.Result, false)
		}
	}
	return errs
}

func (c *Compiler) contains(r, target *syntax.Record, seen map[*syntax.Record]bool) bool {
	if r == nil || seen[r] {
		return false
	}
	seen[r] = true
	return slices.ContainsFunc(r.Fields, func(f syntax.Param) bool {
		inner := c.records[f.Type.Elem]
		return inner != nil && (inner == target || c.contains(inner, target, seen))
	})
}
