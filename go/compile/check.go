package compile

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"tensy/graph"
	"tensy/plan"
	"tensy/syntax"
)

// Report is what checking finds.
type Report struct {
	Errors []*syntax.Error
	Types  map[syntax.Pos]string // of each name where it is bound
	Exprs  map[syntax.Expr]string
	Shown  map[string]string // the signature of each function by its Key
	Calls  map[syntax.Expr]Inferred
	Homes  syntax.Homes
	Uses   map[string]map[string][]Use // of each index of a function, by the function's Key
	Places map[string]Place            // where each path leads, from every function
	Spare  map[syntax.Pos]bool         // for the limit of each loop, whether its length is clear without it
	Draws  map[syntax.Pos][]string     // of each random number without a seed, the coordinates that have their own
	Seeded map[string]bool             // whether a function draws random numbers, by its Key
	files  []*syntax.File

	signatures map[string]*Signature // for a host, by the function's Key
}

// Called is the signature that a host sees, with the seed of the random numbers.
func (r *Report) Called(f *syntax.Func) string {
	shown := r.Shown[r.Homes.Key(f.Name)]
	params, result, ok := strings.Cut(shown, ") → ")
	if !ok || !r.Seeded[r.Homes.Key(f.Name)] {
		return shown
	}
	if len(f.Params) > 0 {
		params += ", "
	}
	return params + "seed : random) → " + result
}

// Place is what a path such as gpt2/x leads to.
type Place struct {
	Path   []string
	Kind   string // function, variable, parameter or result
	Def    syntax.Pos
	Loop   bool       // it has a loop
	Axes   []string   // of a result
	Leaves [][]string // axis names of each leaf tensor, including enclosing loops
	Truth  bool       // it is true or false
}

func newReport(files []*syntax.File) *Report {
	return &Report{Types: map[syntax.Pos]string{}, Exprs: map[syntax.Expr]string{}, Shown: map[string]string{}, Calls: map[syntax.Expr]Inferred{}, Uses: map[string]map[string][]Use{}, Homes: syntax.FindHomes(files), Places: map[string]Place{}, Spare: map[syntax.Pos]bool{}, Draws: map[syntax.Pos][]string{}, Seeded: map[string]bool{}, files: files, signatures: map[string]*Signature{}}
}

// Inferred holds the indices of a call that leaves them out.
type Inferred struct {
	List string   // the call with its indices, as in affine{dim f}
	Kept []string // the names that caller and function share
}

// Check evaluates every function with made-up lengths, so that an error does not depend on real ones.
func Check(files []*syntax.File) *Report {
	r := newReport(files)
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

// function evaluates f with two sets of lengths, since one set could fit by
// accident. A third set finds the rules that lengths follow, and another one
// tells mistakes from bad luck.
func (r *Report) function(files []*syntax.File, f *syntax.Func) *syntax.Error {
	first := newSampler(nil)
	if err := r.fitted(files, f, first); err != nil {
		return err
	}
	second := newSampler(first)
	if err := r.fitted(files, f, second); err != nil {
		return err
	}
	laws, own := r.rules(f, first, second)
	r.Shown[r.Homes.Key(f.Name)] += where(laws, own)
	r.signatures[r.Homes.Key(f.Name)].settle(laws[:own])
	if err := untrue(f, laws, first, second); err != nil {
		return err
	}
	if len(second.misses) == 0 {
		return nil
	}
	third := newSampler(second)
	if err := newReport(files).fitted(files, f, third); third.certain {
		return err
	}
	return nil
}

// untrue finds a claim about the result that made-up lengths do not fulfil.
func untrue(f *syntax.Func, laws []*formula, rounds ...*sampler) *syntax.Error {
	for _, c := range f.Claims {
		if slices.ContainsFunc(rounds, func(t *sampler) bool { return !t.broken[c.At()] }) {
			continue
		}
		for _, l := range laws {
			if l.op == "=" && strings.HasPrefix(l.parts[0].name, "out.") && slices.Contains(chains(c), l.parts[0].name) {
				return &syntax.Error{Pos: c.At(), Msg: fmt.Sprintf("this is wrong: %s is %s", l.parts[0], l.parts[1])}
			}
		}
		return &syntax.Error{Pos: c.At(), Msg: "this does not follow from the function"}
	}
	return nil
}

// chains lists the names and lengths that an expression reads, such as k and x.p.
func chains(e syntax.Expr) (out []string) {
	switch e.(type) {
	case *syntax.Name, *syntax.Field:
		return []string{syntax.Source(e)}
	}
	for _, x := range syntax.Parts(e) {
		out = append(out, chains(x)...)
	}
	return out
}

// fitted repeats the evaluation until the made-up lengths fit all requirements.
func (r *Report) fitted(files []*syntax.File, f *syntax.Func, t *sampler) *syntax.Error {
	for range 100 {
		c := newCompiler(files)
		c.sample, c.report = t, r
		t.changed, t.integers, t.certain, t.doubt = false, 0, false, nil
		clear(t.same)
		clear(t.misses)
		clear(t.broken)
		if t.tracer != nil {
			clear(t.how)
		}
		r.Seeded[r.Homes.Key(f.Name)] = c.draws(f)
		v, err := c.attempt(f)
		if !t.changed {
			if err == nil {
				v = c.returned(f, v, func(x *Val, want []string) *Val { return x.each(func(x *Val) *Val { return c.like(x, want) }) })
				t.measure(v)
				r.Shown[r.Homes.Key(f.Name)] = signature(f, v)
				r.note(c, f, v)
				v.paths("out", func(path string, x *Val) {
					at := f.ID + " " + path + " " + strings.Join(names(x.Axes), " ") // results of different functions have the same paths
					r.Places[at] = Place{Path: []string{path}, Kind: "result", Def: f.Pos, Axes: names(x.Axes)}
				})
			}
			if err == nil && t.tracer == nil {
				return t.doubt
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

// visit remembers where a path leads, for the editor and for checking plans.
func (s *scope) visit(path []string, kind string, def syntax.Pos) {
	s.visitVal(path, kind, def, nil)
}

func (s *scope) visitVal(path []string, kind string, def syntax.Pos, v *Val) {
	if s.report == nil || len(path) == 0 {
		return
	}
	var leaves [][]string
	if v != nil {
		v.paths("", func(_ string, x *Val) {
			axes := slices.Clone(s.enclosing)
			for _, a := range x.Axes {
				if strings.HasPrefix(a, "…") {
					if !slices.Contains(axes, "...") {
						axes = append(axes, "...")
					}
					continue
				}
				p := plain(a)
				if !slices.Contains(axes, p) {
					axes = append(axes, p)
				}
			}
			leaves = append(leaves, axes)
		})
	}
	key := strings.Join(path, "/")
	switch old, seen := s.report.Places[key]; {
	case kind == "loop" && seen:
		old.Loop = true
		s.report.Places[key] = old
	case kind == "loop":
		s.report.Places[key] = Place{Path: slices.Clone(path), Def: def, Loop: true}
	default:
		if len(leaves) == 0 {
			leaves = old.Leaves
		}
		s.report.Places[key] = Place{Path: slices.Clone(path), Kind: kind, Def: def, Loop: old.Loop, Leaves: leaves, Truth: v != nil && v.Node != nil && v.Node.DT == "i1"}
	}
}

// Plan reports the lines of a plan that fit nothing, whichever function runs.
func (r *Report) Plan(p plan.Plan) (errs []*syntax.Error) {
	fit := p.Resolver()
	matchedPath := make([]bool, len(p))
	matchedLogged := make([]bool, len(p))
	mismatch := make([]*syntax.Error, len(p))
	mismatchCount := make([]int, len(p))

	var sources []source
	for _, x := range r.Places {
		b1 := x.Kind == "parameter" && len(x.Path) == 2 // an input of the program, if this function runs
		b2 := (x.Kind == "variable" || x.Kind == "function") && len(x.Path) > 1
		b3 := len(x.Leaves) == 1 && len(x.Leaves[0]) == 1 && !x.Truth
		if (b1 || b2) && b3 {
			sources = append(sources, source{path: x.Path, axis: x.Leaves[0][0]})
		}
	}
	checkView := func(rule plan.Rule, label string, axes []string) *syntax.Error {
		if slices.Contains(axes, "...") {
			return nil
		}
		_, _, err := viewed(rule, label, axes, nil, sources)
		return err
	}

	for _, x := range r.Places {
		if x.Kind == "result" {
			for i, rule := range p {
				if rule.Key != "plot" || !rule.IsResult() || !plan.Match(rule.Path, x.Path) || x.Def.File == syntax.Library {
					continue
				}
				matchedPath[i] = true
				if err := checkView(rule, x.Path[0], x.Axes); err == nil {
					fit.Use(i)
				} else {
					if mismatch[i] == nil {
						mismatch[i] = err
					}
					mismatchCount[i]++
				}
			}
			continue
		}
		fit.Mode(x.Path, plan.Mode{})
		fit.Fused(x.Path)
		if x.Kind != "parameter" && len(x.Path) > 1 {
			logIdx := fit.Logs(x.Path)
			for _, i := range fit.Plots(x.Path) {
				matchedPath[i] = true
				if len(logIdx) == 0 {
					continue
				}
				matchedLogged[i] = true
				rule := p[i]
				pk := pickKey(rule.Pick)
				var firstErr *syntax.Error
				ok := false
				for _, li := range logIdx {
					lr := p[li]
					if pk != "" && pickKey(lr.Pick) != pk {
						continue
					}
					if len(lr.Args) > 0 || len(x.Leaves) == 0 {
						ok = true
						break
					}
					leafOK := true
					for _, leaf := range x.Leaves {
						var have []string
						for _, a := range leaf {
							if pick, picked := lr.Pick[a]; picked && pick.One {
								continue
							}
							have = append(have, a)
						}
						if err := checkView(rule, strings.Join(rule.Path, "/"), have); err != nil {
							leafOK = false
							if firstErr == nil {
								firstErr = err
							}
							break
						}
					}
					if leafOK {
						ok = true
						break
					}
				}
				if ok {
					fit.Use(i)
				} else if firstErr != nil {
					if mismatch[i] == nil {
						mismatch[i] = firstErr
					}
					mismatchCount[i]++
				}
			}
		}
		if x.Loop {
			fit.Loop(x.Path)
		}
	}
	for i, rule := range p {
		if rule.Key != "plot" || fit.Used(i) {
			continue
		}
		path := strings.Join(rule.Path, "/")
		switch {
		case mismatch[i] != nil:
			fit.Use(i)
			if mismatchCount[i] == 1 {
				errs = append(errs, mismatch[i])
			} else if rule.IsResult() {
				errs = append(errs, rule.Fail("'%s' matches no result with those plotted indices", path))
			} else {
				errs = append(errs, rule.Fail("'%s' matches no logged value with those plotted indices", path))
			}
		case !rule.IsResult() && matchedPath[i] && !matchedLogged[i]:
			fit.Use(i)
			errs = append(errs, rule.Fail("'%s' is not logged; add log to plot an inner value", path))
		case !rule.IsResult() && !matchedPath[i]:
			fit.Use(i)
			errs = append(errs, rule.Fail("'%s' matches no function or variable%s", path, r.Homes.PathHint(path)))
		}
	}
	errs = append(errs, fit.Unused(r.Homes.PathHint)...)
	for _, rule := range p {
		// An editor has all programs of a folder here, so the same name in several of them is no error.
		known := rule.Key != "log" || slices.ContainsFunc(r.files, func(f *syntax.File) bool {
			return slices.ContainsFunc(f.Funcs, func(fn *syntax.Func) bool {
				return len(rule.Args) == 1 && fn.ID == rule.Args[0] && len(fn.Params) == 1
			})
		})
		if !known {
			if _, err := measure(r.files, rule); err != nil {
				errs = append(errs, err)
			}
		}
	}
	return errs
}

func signature(f *syntax.Func, v *Val) string {
	out := f.ID + "("
	for i, p := range f.Params {
		if i > 0 {
			out += ", "
		}
		if p.Type == nil {
			out += p.ID
		} else {
			out += syntax.Typed(p.ID, p.Type.String())
		}
	}
	return out + ") → " + returns(v, f.File)
}

// returns writes the types of what a function returns as its signature would, such as [m]float, int.
func returns(v *Val, file string) string {
	if v.Node != nil || v.Rec != nil {
		return v.in(file)
	}
	var out []string
	for _, x := range v.Items {
		out = append(out, x.in(file))
	}
	return strings.Join(out, ", ")
}

// ---- made-up lengths ----

// sampler gives each index of a parameter its own length. Two lengths that
// must agree become one if an index can still move.
type sampler struct {
	value    map[string]int64
	moves    map[string]int
	same     map[int64]int64   // made equal during this evaluation
	sums     map[int64][]int64 // lengths that differ by a fixed number from the length of an array that joins them, or of their slice
	joins    map[int64][]int64 // the lengths behind that of an index that joins several
	changed  bool
	integers int
	misses   map[string]bool // what went wrong, and by how much, with these lengths and all earlier ones
	earlier  *sampler
	round    int
	certain  bool                // an error that every round has
	given    map[string]int64    // the integers passed to the function
	result   map[string]int64    // the length of each index in what it returns
	order    []string            // those indices
	doubt    *syntax.Error       // it isn't clear what a position belongs to
	broken   map[syntax.Pos]bool // assertions about the result that are false
	*tracer
}

func newSampler(earlier *sampler) *sampler {
	t := &sampler{value: map[string]int64{}, moves: map[string]int{}, same: map[int64]int64{}, sums: map[int64][]int64{}, joins: map[int64][]int64{}, misses: map[string]bool{}, earlier: earlier, given: map[string]int64{}, result: map[string]int64{}, broken: map[syntax.Pos]bool{}}
	if earlier != nil {
		t.round = earlier.round + 1
	}
	return t
}

// missed notes that something is wrong with these lengths. It reports whether three rounds agree.
func (t *sampler) missed(what string) bool {
	if t.earlier == nil || t.earlier.misses[what] {
		t.misses[what] = true
		t.certain = t.certain || t.round == 2
		return t.round == 2
	}
	return false
}

// measure notes the lengths of what a function returns.
func (t *sampler) measure(v *Val) {
	for _, x := range v.leaves() {
		for i, a := range x.Axes {
			if b1 := hidden(a) || bound(a) || strings.HasPrefix(a, "…"); !b1 && !slices.Contains(t.order, plain(a)) {
				t.order, t.result[plain(a)] = append(t.order, plain(a)), x.Node.Dims[i]
			}
		}
	}
}

// Every sample is 192 times its own prime, so it can be halved and split. The
// second round starts with the larger ones. In the third round it is just a prime, so that not every length is even. To find
// rules, it is one less than a multiple of 192. Halves of it are odd too, and no
// half or third of one sample is another sample.
func (t *sampler) length(key string) int64 {
	if n, ok := t.value[key]; ok {
		return n
	}
	p, n, scale := int64(5), len(t.value), int64(192)
	switch t.round {
	case 1:
		if n = 2*n + 3; n < 43 {
			n = 44 - n // so that x.t // w.u isn't always 0 or 1 when w comes after x
		}
	case 2:
		p, scale = 199, 1
	}
	step := int64(2)
	if t.tracer != nil {
		p, n, scale, step = -1, len(t.value), 1, 192
	}
	for ; n >= 0; n-- {
		for p += step; !prime(p) || step == 192 && ((p+1)/192%2 == 0 || (p+1)/192%3 == 0); p += step {
		}
	}
	t.value[key] = scale * p
	return scale * p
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
func (t *sampler) integer(name string) int64 {
	t.integers++
	from := [][]int64{{2, 4, 3, 6, 8, 12}, {12, 3, 6, 2, 4, 8}, {5, 7, 11, 13, 17, 19}}[t.round]
	if t.tracer != nil {
		from = []int64{29, 31, 37, 41, 43, 47} // rarely in a program
	}
	t.given[name] = from[(t.integers-1)%6]
	return t.given[name]
}

func (t *sampler) find(n int64) int64 {
	if t == nil {
		return n
	}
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

// torn tells whether an index of length n moved until it was stuck.
func (t *sampler) torn(n int64) bool {
	for k, v := range t.value {
		if v == n && t.moves[k] >= stuck {
			return true
		}
	}
	return false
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
	if t.tracer != nil {
		// The lengths of the first two rounds were fine here, so this is a rule for them.
		x, y := t.formula(a), t.formula(b)
		t.equal(x, y, false)
		if t.least(a) >= stuck || x != nil && y != nil && y.mentions(func(f *formula) bool { return f.String() == x.String() }) {
			return true
		}
	} else if t.least(a) >= stuck {
		// Two joined indices agree if their parts do.
		x, y, fit := t.joins[a], t.joins[b], true
		for i := 0; i < len(x) && len(x) == len(y); i++ {
			fit = c.unify(x[i], y[i]) && fit
		}
		if fit && len(x) > 0 && len(x) == len(y) {
			t.same[a] = b
			return true
		}
		// Arrays that join or slice others agree if one of those gets another length.
		for _, x := range [][2]int64{{a, b}, {b, a}} {
			for _, n := range t.sums[x[0]] {
				if want := n + x[1] - x[0]; want > 0 && t.least(n) < stuck && c.unify(n, want) {
					t.same[x[0]] = x[1]
					return true
				}
			}
		}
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

// settled gives a value the lengths that this evaluation has moved to since it made the value.
func (c *Compiler) settled(v *Val) *Val {
	if c.sample == nil || len(c.sample.same) == 0 {
		return v
	}
	return v.each(func(x *Val) *Val {
		out := *x
		out.Index.n = c.sample.find(x.Index.n)
		for i, n := range x.Node.Dims {
			out.Node = c.resize(out.Node, i, c.sample.find(n))
		}
		return &out
	})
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
		// Each file has its own names.
		if old, ok := first[n.ID]; ok && old.File == n.File {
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
		if field && t.Of.ID != "" {
			fail(t.Of.Pos, "a field cannot name an array for its positions. Write %s", t.Elem)
		}
		if field && t.Rest {
			fail(t.Pos, "a field needs all its indices, so ... cannot appear here")
		}
		switch {
		case t.Elem == "", t.Elem == "float", t.Elem == "int", t.Elem == "bool", t.Elem[0] == '&', c.typeOf(t) != nil:
		default:
			n := syntax.Name{Pos: t.Pos, ID: t.Elem}
			errs = append(errs, &syntax.Error{Pos: t.Pos, Msg: fmt.Sprintf("unknown type '%s'%s", t.Elem, c.homes.Hint(n)), Missing: &n})
		}
	}
	for _, f := range files {
		for i, x := range f.Indices {
			if old, _ := f.Index(x.ID); old.Pos != f.Indices[i].Pos {
				fail(x.Pos, "index '%s' is already declared at %s", x.ID, old.Pos)
			}
		}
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
			for _, t := range fn.Results {
				typ(t, false)
			}
			for _, t := range fn.Types() {
				at := slices.IndexFunc(fn.Params, func(p syntax.Param) bool { return p.ID == t.Of.ID })
				if t.Of.ID == "" {
					continue
				} else if at < 0 {
					fail(t.Of.Pos, "%s has no parameter '%s'", fn.ID, t.Of.ID)
				} else if of := fn.Params[at].Type; of == nil || !slices.ContainsFunc(of.Slots, func(s syntax.Slot) bool { return s.Name == t.Elem[1:] }) {
					fail(t.Of.Pos, "the type of '%s' does not list index '%s'", t.Of.ID, t.Elem[1:])
				}
			}
		}
	}
	return errs
}

// typeOf finds the record that a type names.
func (c *Compiler) typeOf(t *syntax.Type) *syntax.Record {
	return c.records[c.homes.Key(syntax.Name{Pos: t.Pos, ID: t.Elem})]
}

func (c *Compiler) contains(r, target *syntax.Record, seen map[*syntax.Record]bool) bool {
	if r == nil || seen[r] {
		return false
	}
	seen[r] = true
	return slices.ContainsFunc(r.Fields, func(f syntax.Param) bool {
		inner := c.typeOf(f.Type)
		return inner != nil && (inner == target || c.contains(inner, target, seen))
	})
}
