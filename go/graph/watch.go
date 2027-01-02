package graph

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

// watcher adds checks for numbers that go wrong to a finished graph.
type watcher struct {
	g        *Graph
	inputs   map[*Node]string       // what to call each of them, or "" to trust it
	counts   map[*Node]int64        // how many entries the positions in an input can choose from, or 0
	want     func(path string) bool // whether to check the values of a path
	size     int64                  // of the vectors that tell what went wrong
	loops    []string               // around the current block
	infinite map[*Node]bool         // values that an infinite constant reaches
	spans    map[*Node][2]float64
	texts    []string
}

// Watch finds the first value that becomes NaN or infinite, an integer that needs more than its bits or is divided by 0, or a position in an input outside its index.
// It returns a vector: the place of a message in the list, counted from 1, and the steps that its %d stand for.
// The vector starts with 0 if all is well, and is nil if nothing can go wrong.
//
// Only values that leave their path are checked, not what an `if` leaves out, nor infinity where the
// program itself writes it, as attention does to hide a pair. Integers can wrap where want says no.
func (g *Graph) Watch(inputs map[*Node]string, counts map[*Node]int64, outs []*Node, want func(path string) bool) (*Node, []string) {
	w := &watcher{g: g, inputs: inputs, counts: counts, want: want, spans: map[*Node][2]float64{}}
	saved := g.Loc
	g.Loc = "check"
	defer func() { g.Loc = saved }()
	w.survey(outs)
	return w.block(g.top, outs), w.texts
}

// survey finds how deep loops lie in each other, and what infinite constants reach.
func (w *watcher) survey(outs []*Node) {
	var all []*Node
	w.size = 1
	seen, starts := map[*Node]bool{}, map[*Node][2]*Node{} // what a variable of a loop holds before and after a step
	var visit func(n *Node)
	visit = func(n *Node) {
		if seen[n] {
			return
		}
		seen[n], all = true, append(all, n)
		if _, given := w.inputs[n]; given {
			return
		}
		for _, x := range n.In {
			visit(x)
		}
		if b := n.Body; b != nil {
			w.size = max(w.size, 1+int64(b.depth))
			for i, p := range b.Params {
				starts[p] = [2]*Node{n.In[i], b.Results[i]}
			}
			for _, r := range b.Results {
				visit(r)
			}
		}
	}
	for _, n := range outs {
		visit(n)
	}
	w.infinite = map[*Node]bool{}
	for more := true; more; {
		more = false
		for _, n := range all {
			inf := false
			switch _, given := w.inputs[n]; {
			case w.infinite[n] || given || !Float(n.DT):
				continue
			case n.Op == "const":
				inf = math.IsInf(n.F, 0)
			case n.Op == "param":
				at := starts[n]
				inf = w.infinite[at[0]] || w.infinite[at[1]]
			case n.Op == "get" && n.In[0].Op == "while":
				inf = w.infinite[n.In[0].In[n.I]] || w.infinite[n.In[0].Body.Results[n.I]]
			case !bounded[n.Op]:
				inf = slices.ContainsFunc(n.In, func(x *Node) bool { return w.infinite[x] })
			}
			w.infinite[n], more = inf, more || inf
		}
	}
}

// bounded operations turn infinity into finite numbers.
var bounded = map[string]bool{"exponential": true, "tanh": true, "erf": true, "sign": true, "attention": true, "attention_back": true}

// moves only put the same numbers elsewhere.
var moves = map[string]bool{"id": true, "stop": true, "reshape": true, "transpose": true, "broadcast": true, "reverse": true, "optimization_barrier": true}

// block says what goes wrong first in one run of a block, or nil if nothing can.
func (w *watcher) block(b *Block, results []*Node) *Node {
	g := w.g
	users, all := map[*Node][]*Node{}, []*Node{}
	var visit func(n, user *Node)
	visit = func(n, user *Node) {
		if n.Blk != b {
			return
		}
		users[n] = append(users[n], user)
		if len(users[n]) > 1 {
			return
		}
		all = append(all, n)
		if _, given := w.inputs[n]; given {
			return
		}
		for _, x := range n.In {
			visit(x, n)
		}
		if n.Body != nil {
			for _, c := range n.Body.captures() {
				visit(c, n)
			}
		}
	}
	for _, n := range results {
		visit(n, nil)
	}
	slices.SortFunc(all, func(a, b *Node) int { return cmp.Compare(a.id, b.id) })

	// Does the program use a value, and when?
	masked, when := map[*Node]bool{}, map[*Node]*Node{}
	for _, n := range slices.Backward(all) {
		cond, unused := g.Bool(false), true
		for _, u := range users[n] {
			yes := g.Bool(true)
			if u != nil && when[u] != nil {
				yes = when[u]
			}
			if u != nil && u.Op == "select" && u.In[0] != n && u.In[1] != u.In[2] && !signs(u) {
				c := u.when()
				if c == nil {
					continue // one side of an `if` for every entry
				}
				if u.In[2] == n {
					c = g.Un("not", c)
				}
				yes = g.Bin("and", yes, c)
			}
			if u != nil && (u.Op == "compare" || masked[u] && slices.Equal(u.Dims, n.Dims) && u.Op != "while") {
				continue
			}
			cond, unused = g.Bin("or", cond, yes), false
		}
		masked[n], when[n] = unused, cond
	}

	var picks []*Node
	for _, n := range all {
		if masked[n] {
			continue
		}
		_, given := w.inputs[n]
		switch {
		case given && (Float(n.DT) || w.counts[n] > 0), n.Op == "while":
			picks = append(picks, n)
		case given:
		case !Float(n.DT):
			if n.Op != "const" && w.want(n.Loc) && w.wraps(n) != nil {
				picks = append(picks, n)
			}
		case slices.ContainsFunc(users[n], func(u *Node) bool { return u == nil || u.Loc != n.Loc || u.Op == "put" || u.Op == "while" }):
			for _, given := w.inputs[n]; moves[n.Op] && !given; _, given = w.inputs[n] {
				n = n.In[0]
			}
			b1 := n.Blk == b && !masked[n] && n.Op != "const" && n.Op != "param" && n.Op != "put"
			b2 := n.Op == "get" && n.In[0].Op == "while" // its loop has checked it
			if _, given := w.inputs[n]; b1 && !b2 && !given && w.want(n.Loc) {
				picks = append(picks, n)
			}
		}
	}
	slices.SortFunc(picks, func(a, b *Node) int { return cmp.Compare(a.id, b.id) })

	var code *Node
	var run [][2]*Node // whether each value since the last loop is bad, and whether it is NaN
	first := func(next *Node) {
		if code != nil {
			fine := g.Convert(g.Cmp("EQ", g.At(code, 0, g.Int(0)), g.Int(0)), "i64")
			next = g.Bin("add", code, g.Bin("multiply", next, g.Broadcast(fine, code.Dims, nil))) // a select would become a branch
		}
		code = next
	}
	flush := func() {
		if len(run) > 0 {
			first(w.worst(run))
			run = nil
		}
	}
	for _, n := range slices.Compact(picks) {
		if n.Op == "while" {
			flush()
			if c := w.loop(n); c != nil {
				first(c)
			}
			continue
		}
		path, bad := cmp.Or(w.inputs[n], n.Loc), []string{"is infinite", "is NaN"}
		// XLA's largest number of an array can leave out NaN on a CPU, so this looks at each entry.
		entries, nan := w.wraps(n), g.Bool(false)
		if count := w.counts[n]; count > 0 {
			fill := func(v int64) *Node { return g.Broadcast(g.Int(v), n.Dims, nil) }
			at := g.Convert(n, "i64")
			entries = g.Bin("or", g.Cmp("LT", at, fill(0)), g.Cmp("GE", at, fill(count)))
			bad[0] = fmt.Sprintf("has a position outside 0 to %d", count-1)
		} else if Float(n.DT) {
			if given, ok := w.inputs[n]; ok && given == "" {
				continue
			}
			entries = g.Cmp("NE", n, n)
			nan = g.Reduce("or", entries, seq(0, len(n.Dims)))
			if !w.infinite[n] {
				entries = g.Un("not", g.Cmp("LE", g.Un("abs", n), g.Fill(largest[n.DT], n.Dims, n.DT)))
			}
		} else {
			bad[0] = map[string]string{"i64": "needs more than 64 bits", "i32": "needs more than 32 bits"}[n.DT]
			if byZero(n) {
				bad[0] = "divides by 0"
			}
		}
		run = append(run, [2]*Node{g.Bin("and", when[n], g.Reduce("or", entries, seq(0, len(n.Dims)))), nan})
		if back, ok := strings.CutPrefix(path, "grad/"); ok {
			path = "the backward pass of " + back
		}
		for _, what := range bad {
			w.texts = append(w.texts, path+" "+what+strings.Join(w.loops, " and"))
		}
	}
	flush()
	return code
}

// largest finite numbers
var largest = map[string]float64{"f64": math.MaxFloat64, "f32": math.MaxFloat32, "bf16": 0x1.FEp127}

// worst finds the first of some values that is bad. Their messages are the last ones in the list.
func (w *watcher) worst(run [][2]*Node) *Node {
	g, n := w.g, int64(len(run))
	row := func(k int) *Node {
		xs := make([]*Node, n)
		for i, x := range run {
			xs[i] = g.Reshape(x[k], []int64{1})
		}
		return g.Concat(xs, 0)
	}
	fill := func(v int64) *Node { return g.Broadcast(g.Int(v), []int64{n}, nil) }
	place := g.Bin("add", g.Bin("multiply", g.Iota(n), fill(2)), g.Select(row(1), fill(1), fill(0)))
	at := g.Reduce("minimum", g.Select(row(0), place, fill(2*n)), []int{0})
	start := int64(len(w.texts)) - 2*n + 1
	at = g.Bin("multiply", g.Bin("add", at, g.Int(start)), g.Convert(g.Cmp("LT", at, g.Int(2*n)), "i64"))
	return g.Put(g.Fill(0, []int64{w.size}, "i64"), at, 0, g.Int(0))
}

// loop keeps what went wrong first in the steps of a loop, which then stops.
func (w *watcher) loop(n *Node) *Node {
	g, b := w.g, n.Body
	w.loops = append(w.loops, " at step %d of "+strings.TrimPrefix(cmp.Or(n.Loc, "a loop"), "grad/"))
	defer func() { w.loops = w.loops[:len(w.loops)-1] }()
	code := w.block(b, b.Results)
	if code == nil {
		return nil
	}
	step := b.Count
	if b.Down {
		step = g.Bin("subtract", g.Int(b.N-1), step)
	}
	bad := g.Convert(g.Cmp("NE", g.At(code, 0, g.Int(0)), g.Int(0)), "i64")
	b.failed = g.param(b, code.Dims, "i64")
	b.Params = append(b.Params, b.failed)
	b.Results = append(b.Results, g.Put(code, g.Bin("multiply", step, bad), 0, g.Int(int64(len(w.loops)))))
	n.In = append(n.In, g.Fill(0, code.Dims, "i64"))
	return g.result(n, len(n.In)-1)
}

// ---- integers ----

// byZero tells whether an operation on integers means nothing for a divisor of 0.
func byZero(n *Node) bool { return !Float(n.DT) && (n.Op == "divide" || n.Op == "remainder") }

// signs tells whether a select only gives a remainder the sign of its divisor, as % does.
func signs(n *Node) bool {
	return byZero(n.In[2]) && n.In[1].Op == "add" && slices.Contains(n.In[1].In, n.In[2])
}

// wraps tells which entries of some integers have lost bits or were divided by 0, or is nil if none can.
func (w *watcher) wraps(n *Node) *Node {
	g := w.g
	switch {
	case byZero(n):
		if lo, hi := w.span(n.In[1]); lo > 0 || hi < 0 {
			return nil
		}
		return g.Cmp("EQ", n.In[1], g.Fill(0, n.Dims, n.DT))
	case n.DT == "i32" && n.Op == "convert" && n.In[0].DT == "i64":
		if lo, hi := w.span(n.In[0]); lo >= math.MinInt32 && hi <= math.MaxInt32 {
			return nil
		}
		return g.Cmp("NE", g.Convert(n, "i64"), n.In[0])
	case n.DT != "i64":
		return nil
	case n.Op == "convert" && !Float(n.In[0].DT):
		return nil
	case n.Op == "reduce" && n.S != "add":
		return nil
	case !slices.Contains([]string{"add", "subtract", "multiply", "power", "dot", "reduce", "convert"}, n.Op):
		return nil
	}
	if lo, hi := w.span(n); lo > -1<<63 && hi < 1<<63 {
		return nil
	}
	// Losing bits changes a result by at least 2^64, and rounding by far less.
	in := make([]*Node, len(n.In))
	for i, x := range n.In {
		in[i] = g.Convert(x, "f64")
	}
	exact := in[0]
	if n.Op != "convert" {
		m := *n
		m.DT, m.Loc, m.In, m.Blk, m.id = "f64", "", in, nil, 0
		exact = g.again(&m, in)
	}
	off := g.Un("abs", g.Bin("subtract", g.Convert(n, "f64"), exact))
	return g.Cmp("GT", off, g.Fill(1<<40, off.Dims, "f64"))
}

// span bounds some integers, as far as their operations tell.
func (w *watcher) span(n *Node) (lo, hi float64) {
	if at, ok := w.spans[n]; ok {
		return at[0], at[1]
	}
	lo, hi = -1<<63, 1<<63
	in := func(i int) (lo, hi float64) { return w.span(n.In[i]) }
	switch _, given := w.inputs[n]; {
	case given && n.DT == "i32":
		lo, hi = math.MinInt32, math.MaxInt32
	case given:
	case n.DT == "i1":
		lo, hi = 0, 1
	case n.Op == "const":
		lo, hi = float64(n.I), float64(n.I)
	case n.Op == "iota":
		lo, hi = 0, float64(n.Dims[0]-1)
	case n.Op == "table":
		lo, hi = float64(slices.Min(n.N)), float64(slices.Max(n.N))
	case n.Op == "param" && n.Blk.Count == n:
		lo, hi = 0, float64(n.Blk.N-1)
	case n.Op == "convert" && !Float(n.In[0].DT), moves[n.Op], n.Op == "slice", n.Op == "gather", n.Op == "at":
		lo, hi = in(0)
	case n.Op == "add":
		a, b := in(0)
		c, d := in(1)
		lo, hi = a+c, b+d
	case n.Op == "subtract":
		a, b := in(0)
		c, d := in(1)
		lo, hi = a-d, b-c
	case n.Op == "multiply":
		a, b := in(0)
		c, d := in(1)
		lo, hi = min(a*c, a*d, b*c, b*d), max(a*c, a*d, b*c, b*d)
	case n.Op == "minimum", n.Op == "maximum", n.Op == "select":
		a, b := in(len(n.In) - 2)
		c, d := in(len(n.In) - 1)
		lo, hi = min(a, c), max(b, d)
	case n.Op == "remainder":
		a, b := in(1)
		hi = max(math.Abs(a), math.Abs(b))
		lo = -hi
	case n.Op == "divide":
		a, b := in(0)
		hi = max(math.Abs(a), math.Abs(b))
		lo = -hi
	case n.Op == "reduce":
		a, b := in(0)
		if n.S == "add" {
			count := float64(size(n.In[0].Dims) / max(1, size(n.Dims)))
			a, b = a*count, b*count
		}
		lo, hi = a, b
	}
	w.spans[n] = [2]float64{lo, hi}
	return lo, hi
}
