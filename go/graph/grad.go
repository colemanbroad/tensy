package graph

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

// VJP returns the gradient of sum(outs * seeds) for each node in wrt.
// A nil result means zero.
func (g *Graph) VJP(outs, seeds, wrt []*Node) []*Node {
	return g.vjp(outs, seeds, wrt, false)
}

// vjp also takes whether some values of outs may go unused.
func (g *Graph) vjp(outs, seeds, wrt []*Node, partial bool) []*Node {
	t := &tape{g: g, active: map[*Node]bool{}, grad: map[*Node]*Node{}, parts: map[*Node][]*Node{}, partial: map[*Node]bool{}}
	for _, n := range wrt {
		t.active[n] = Float(n.DT)
	}
	for _, n := range outs {
		t.visit(n)
	}
	for i, n := range outs {
		t.give(n, seeds[i])
		t.partial[n] = partial
	}
	stop := map[*Node]bool{}
	for _, n := range wrt {
		stop[n] = true
	}
	for _, n := range slices.Backward(t.order) {
		if stop[n] {
			continue
		}
		if picks(n) || t.partial[n] && n.Op != "dot" && n.Op != "conv" {
			for _, x := range n.In {
				t.partial[x] = true
			}
		}
		if n.Op == "while" {
			if t.parts[n] != nil {
				t.while(n, t.parts[n])
			}
		} else if n.Op == "attention" || n.Op == "attention_back" {
			if t.parts[n] != nil {
				t.attention(n, t.parts[n])
			}
		} else if d := t.grad[n]; d != nil {
			t.rule(n, d)
		}
	}
	out := make([]*Node, len(wrt))
	for i, n := range wrt {
		out[i] = t.grad[n]
	}
	return out
}

type tape struct {
	g      *Graph
	active map[*Node]bool // depends on wrt through floating values
	order  []*Node        // active nodes, inputs first
	grad   map[*Node]*Node
	parts  map[*Node][]*Node // gradients of each result of a loop
	// Some values may go unused. Their gradient is 0, even where the derivative is infinite.
	partial map[*Node]bool
}

// picks tells whether n ignores some values of its inputs.
func picks(n *Node) bool {
	switch n.Op {
	case "select", "at", "gather", "slice":
		return true
	case "reduce", "window", "scatter":
		return n.S != "add"
	}
	return false
}

func (t *tape) visit(n *Node) bool {
	if on, seen := t.active[n]; seen {
		return on
	}
	on := false
	if n.Op != "stop" {
		for _, x := range n.In {
			on = t.visit(x) || on
		}
	}
	if n.Op == "while" {
		for _, c := range n.Body.captures() {
			on = t.visit(c) || on
		}
	} else {
		on = on && Float(n.DT)
	}
	t.active[n] = on
	if on {
		t.order = append(t.order, n)
	}
	return on
}

func (t *tape) give(n, d *Node) {
	if !t.active[n] || d == nil {
		return
	}
	if old := t.grad[n]; old != nil {
		d = t.g.Bin("add", old, d)
	}
	t.grad[n] = d
}

func seq(from, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = from + i
	}
	return out
}

// within gives new nodes a path, if there is one, until the function it returns is called.
func (g *Graph) within(loc string) func() {
	before := g.Loc
	if loc != "" {
		g.Loc = loc
	}
	return func() { g.Loc = before }
}

func gradLoc(loc string) string {
	if loc == "" || strings.HasPrefix(loc, "grad/") {
		return loc
	}
	return "grad/" + loc
}

func (t *tape) rule(n, d *Node) {
	g := t.g
	defer g.within(gradLoc(n.Loc))()
	in := func(i int) *Node { return n.In[i] }
	mul := func(a, b *Node) *Node { return g.Bin("multiply", a, b) }
	div := func(a, b *Node) *Node { return g.Bin("divide", a, b) }
	neg := func(a *Node) *Node { return g.Un("negate", a) }
	fill := func(v float64, x *Node) *Node { return g.Fill(v, x.Dims, x.DT) }
	if t.partial[n] {
		// 0 times infinity is 0 here.
		zero := func(op string) func(a, b *Node) *Node {
			return func(a, b *Node) *Node {
				if _, constant := b.Value(); constant {
					return g.Bin(op, a, b)
				}
				return g.Select(g.Cmp("EQ", a, fill(0, a)), fill(0, a), g.Bin(op, a, b))
			}
		}
		mul, div = zero("multiply"), zero("divide")
	}
	switch n.Op {
	case "id":
		t.give(in(0), d)
	case "get":
		w := in(0)
		if t.parts[w] == nil {
			t.parts[w] = make([]*Node, len(w.In))
		}
		t.parts[w][n.I] = d
	case "convert":
		t.give(in(0), g.Convert(d, in(0).DT))
	case "negate":
		t.give(in(0), neg(d))
	case "add":
		t.give(in(0), d)
		t.give(in(1), d)
	case "subtract":
		t.give(in(0), d)
		t.give(in(1), neg(d))
	case "multiply":
		t.give(in(0), mul(d, in(1)))
		t.give(in(1), mul(d, in(0)))
	case "divide":
		t.give(in(0), div(d, in(1)))
		if t.active[in(1)] {
			t.give(in(1), neg(div(mul(d, n), in(1))))
		}
	case "remainder": // a - b * trunc(a / b)
		t.give(in(0), d)
		if t.active[in(1)] {
			t.give(in(1), neg(mul(d, div(g.Bin("subtract", in(0), n), in(1)))))
		}
	case "power":
		if t.active[in(0)] {
			t.give(in(0), mul(d, mul(in(1), g.Bin("power", in(0), g.Bin("subtract", in(1), fill(1, n))))))
		}
		if t.active[in(1)] {
			t.give(in(1), mul(d, mul(n, g.Un("log", in(0)))))
		}
	case "exponential":
		t.give(in(0), mul(d, n))
	case "log":
		t.give(in(0), div(d, in(0)))
	case "sqrt":
		t.give(in(0), div(mul(d, fill(0.5, n)), n))
	case "sine":
		t.give(in(0), mul(d, g.Un("cosine", in(0))))
	case "cosine":
		t.give(in(0), neg(mul(d, g.Un("sine", in(0)))))
	case "tan":
		t.give(in(0), mul(d, g.Bin("add", fill(1, n), mul(n, n))))
	case "tanh":
		t.give(in(0), mul(d, g.Bin("subtract", fill(1, n), mul(n, n))))
	case "erf":
		t.give(in(0), mul(d, mul(fill(2/math.Sqrt(math.Pi), n), g.Un("exponential", neg(mul(in(0), in(0)))))))
	case "abs":
		t.give(in(0), mul(d, g.Un("sign", in(0))))
	case "sign", "floor", "ceil", "round_nearest_even":
	case "select":
		t.give(in(1), g.Select(in(0), d, fill(0, n)))
		t.give(in(2), g.Select(in(0), fill(0, n), d))
	case "broadcast":
		var extra []int
		for i := range n.Dims {
			if !slices.Contains(n.Ax, i) {
				extra = append(extra, i)
			}
		}
		sum := d
		if d.DT == "bf16" && len(extra) > 0 {
			sum = g.Convert(d, "f32") // or several GPUs would add their parts in 16 bits
		}
		t.give(in(0), g.Convert(g.Reduce("add", sum, extra), d.DT))
	case "transpose":
		t.give(in(0), g.Transpose(d, inverse(n.Ax)))
	case "reshape":
		t.give(in(0), g.Reshape(d, in(0).Dims))
	case "reverse":
		t.give(in(0), g.Reverse(d, n.Ax))
	case "slice":
		k := len(n.Dims)
		lo, hi, gap := make([]int64, k), make([]int64, k), make([]int64, k)
		for i := range k {
			lo[i], gap[i] = n.N[3*i], n.N[3*i+2]-1
			hi[i] = in(0).Dims[i] - lo[i] - spread(n.Dims[i], gap[i]+1)
		}
		t.give(in(0), g.Pad(d, 0, lo, hi, gap))
	case "pad":
		k := len(n.Dims)
		lo, hi, step := make([]int64, k), make([]int64, k), make([]int64, k)
		for i := range k {
			lo[i], step[i] = n.N[3*i], n.N[3*i+2]+1
			hi[i] = n.Dims[i] - n.N[3*i+1]
		}
		if slices.Min(n.N) < 0 && slices.Max(step) == 1 {
			for i := range k {
				lo[i], hi[i] = -lo[i], hi[i]-n.Dims[i]
			}
			t.give(in(0), g.Pad(d, 0, lo, hi, make([]int64, k)))
			return
		}
		t.give(in(0), g.Slice(d, lo, hi, step))
	case "concatenate":
		at := int64(0)
		for _, x := range n.In {
			t.give(x, g.SliceAxis(d, n.Ax[0], at, at+x.Dims[n.Ax[0]]))
			at += x.Dims[n.Ax[0]]
		}
	case "reduce":
		x := in(0)
		back := func(y *Node) *Node {
			var kept []int
			for i := range x.Dims {
				if !slices.Contains(n.Ax, i) {
					kept = append(kept, i)
				}
			}
			return g.Broadcast(y, x.Dims, kept)
		}
		if n.S == "add" {
			t.give(x, back(d))
			return
		}
		// Tied entries share the gradient.
		won := g.Convert(g.Cmp("EQ", x, back(n)), n.DT)
		t.give(x, mul(won, back(div(d, g.Reduce("add", won, n.Ax)))))
	case "window":
		t.window(n, d)
	case "dot":
		t.dot(n, d)
	case "conv":
		t.conv(n, d)
	case "gather":
		order, batch := n.Ax[2:], n.Ax[0]
		x := g.Transpose(in(0), order)
		idx := make([]*Node, n.Ax[1])
		for i := range idx {
			idx[i] = n.In[i+1]
			if last := x.Dims[batch+i] - 1; !idx[i].within(last + 1) {
				lim := func(v int64) *Node { return g.Fill(float64(v), idx[i].Dims, "i64") }
				idx[i] = g.Bin("minimum", g.Bin("maximum", idx[i], lim(0)), lim(last))
			}
		}
		dt := x.DT
		if dt == "bf16" {
			dt = "f32" // as for a broadcast, since many places can read one entry
		}
		var sum *Node
		if d = g.Convert(d, dt); batch == 0 {
			sum = g.addUp(d, idx, x.Dims)
		}
		if sum == nil {
			sum = g.Scatter("add", g.Fill(0, x.Dims, dt), idx, d, batch)
		}
		t.give(in(0), g.Transpose(g.Convert(sum, x.DT), inverse(order)))
	case "scatter":
		t.scatter(n, d)
	case "at":
		t.give(in(0), g.Put(g.Fill(0, in(0).Dims, n.DT), d, n.Ax[0], in(1)))
	case "put":
		if t.active[in(0)] {
			t.give(in(0), g.Put(d, g.Fill(0, in(1).Dims, n.DT), n.Ax[0], in(2)))
		}
		t.give(in(1), g.At(d, n.Ax[0], in(2)))
	default:
		panic(fmt.Sprintf("no gradient rule for %s", n.Op))
	}
}

func (t *tape) dot(n, d *Node) {
	g := t.g
	batchA, batchB, overA, overB := n.dotAxes()
	a, b := n.In[0], n.In[1]
	freeA := without(seq(0, len(a.Dims)), slices.Concat(batchA, overA))
	freeB := without(seq(0, len(b.Dims)), slices.Concat(batchB, overB))
	k := len(batchA)
	// d has axes [batch, free a, free b]. Contracting the free axes of the
	// other operand leaves [batch, free of this one, its contracted axes].
	side := func(x, y *Node, batchX, batchY, freeX, freeY, overX, overY []int, other int) {
		if !t.active[x] {
			return
		}
		// In the formats of n, or XLA would widen both operands for a d that is wider than y.
		p := g.Dot(g.Convert(d, y.DT), y, seq(0, k), batchY, seq(other, len(freeY)), freeY, n.DT, n.S)
		sorted := slices.Sorted(slices.Values(overY)) // the axes of y left over, in y's order
		order := slices.Concat(batchX, freeX)
		for _, a := range sorted {
			order = append(order, overX[slices.Index(overY, a)])
		}
		t.give(x, g.Convert(g.Transpose(p, inverse(order)), x.DT))
	}
	side(a, b, batchA, batchB, freeA, freeB, overA, overB, k+len(freeA))
	side(b, a, batchB, batchA, freeB, freeA, overB, overA, k)
}

func (t *tape) conv(n, d *Node) {
	g, c := t.g, n.Conv
	a, b, k := n.In[0], n.In[1], len(n.Conv.Stride)
	if !g.GPU && c.short(b) && min(b.Dims[k], b.Dims[k+1]) >= many {
		x, w := g.Alias(a), g.Alias(b)
		for i, p := range g.VJP([]*Node{g.product(x, w, *c, n.DT, n.S)}, []*Node{d}, []*Node{x, w}) {
			t.give(n.In[i], p)
		}
		return
	}
	space := seq(0, k)
	pads := func(i int) (wideA, wideB, wideOut int64) {
		return spread(a.Dims[i+1], c.DilA[i]), spread(b.Dims[i], c.DilB[i]), spread(n.Dims[i+1], c.Stride[i])
	}
	lo, hi := make([]int64, k), make([]int64, k)
	if t.active[a] {
		for i := range k {
			wideA, wideB, wideOut := pads(i)
			lo[i] = wideB - c.Lo[i] - 1
			hi[i] = wideA + wideB - 1 - wideOut - lo[i]
		}
		flipped := g.Transpose(g.Reverse(b, space), append(seq(0, k), k+1, k))
		p := g.Convolve(g.Convert(d, b.DT), flipped, Conv{c.DilA, slices.Clone(lo), slices.Clone(hi), c.Stride, c.DilB}, n.DT, n.S)
		t.give(a, g.Store(p, a.DT))
	}
	if t.active[b] {
		for i := range k {
			wideA, wideB, wideOut := pads(i)
			lo[i] = c.Lo[i]
			hi[i] = wideOut - wideA + wideB - lo[i] - 1
		}
		swap := slices.Concat([]int{k + 1}, seq(1, k), []int{0})
		kernel := g.Transpose(g.Convert(d, a.DT), slices.Concat(seq(1, k), []int{0, k + 1}))
		p := g.Convolve(g.Transpose(a, swap), kernel, Conv{c.DilB, slices.Clone(lo), slices.Clone(hi), c.DilA, c.Stride}, n.DT, n.S)
		t.give(b, g.Store(g.Transpose(p, slices.Concat(seq(1, k), []int{0, k + 1})), b.DT))
	}
}

func (t *tape) scatter(n, d *Node) {
	g, batch := t.g, n.Ax[0]
	x, y, idx := n.In[0], n.In[1], n.In[2:]
	// An update outside x was dropped, so it gets no gradient.
	inside := g.Fill(1, y.Dims, "i1")
	for i, p := range idx {
		if !p.within(x.Dims[batch+i]) {
			lim := func(v int64) *Node { return g.Fill(float64(v), p.Dims, "i64") }
			ok := g.Bin("and", g.Cmp("GE", p, lim(0)), g.Cmp("LT", p, lim(x.Dims[batch+i])))
			inside = g.Bin("and", inside, g.Broadcast(ok, y.Dims, seq(0, len(p.Dims))))
		}
	}
	zero := g.Fill(0, y.Dims, n.DT)
	if n.S == "add" {
		t.give(x, d)
		t.give(y, g.Select(inside, g.Gather(d, idx, batch), zero))
		return
	}
	won := g.Bin("and", inside, g.Cmp("EQ", y, g.Gather(n, idx, batch)))
	share := g.Convert(won, n.DT)
	ties := g.Scatter("add", g.Fill(0, n.Dims, n.DT), idx, share, batch)
	safe := g.Select(g.Cmp("GT", ties, g.Fill(0, n.Dims, n.DT)), ties, g.Fill(1, n.Dims, n.DT))
	t.give(y, g.Bin("multiply", share, g.Gather(g.Bin("divide", d, safe), idx, batch)))
	t.give(x, g.Select(g.Bin("and", g.Cmp("EQ", x, n), g.Cmp("EQ", ties, g.Fill(0, n.Dims, n.DT))), d, g.Fill(0, n.Dims, n.DT)))
}

// ---- loops ----

// reach reports which of the wanted nodes the given results depend on.
func reach(results []*Node) map[*Node]bool {
	seen := map[*Node]bool{}
	var visit func(n *Node)
	visit = func(n *Node) {
		if seen[n] {
			return
		}
		seen[n] = true
		if n.Op == "stop" {
			return
		}
		for _, x := range n.In {
			visit(x)
		}
		if n.Body != nil {
			for _, r := range n.Body.Results {
				visit(r)
			}
		}
	}
	for _, r := range results {
		visit(r)
	}
	return seen
}

// while runs the loop backwards. The forward loop also stores the values
// that the backward body reads.
func (t *tape) while(w *Node, d []*Node) {
	g, b := t.g, w.Body
	n := len(w.In)
	var outer []*Node
	for _, c := range b.captures() {
		if t.active[c] && Float(c.DT) {
			outer = append(outer, c)
		}
	}
	params, results := slices.Clone(b.Params[:n]), slices.Clone(b.Results[:n])

	// Which parts of the state carry a gradient into the loop body?
	active := make([]bool, n)
	for i, x := range w.In {
		active[i] = Float(x.DT) && t.active[x]
	}
	for again := true; again; {
		again = false
		inner := &tape{g: g, active: map[*Node]bool{}}
		for _, c := range outer {
			inner.active[c] = true
		}
		for i, p := range params {
			inner.active[p] = active[i]
		}
		for i, r := range results {
			if !active[i] && inner.visit(r) && Float(r.DT) {
				active[i], again = true, true
			}
		}
	}

	// A buffer written once per step hands each step its own gradient.
	uses := map[*Node]int{}
	for x := range reach(results) {
		for _, y := range x.In {
			uses[y]++
		}
		if x.Body != nil {
			for _, y := range x.Body.Results {
				uses[y]++
			}
		}
	}
	for _, r := range results {
		uses[r]++
	}
	stacked := make([]bool, n)
	for i, r := range results {
		stacked[i] = r.Op == "put" && r.In[0] == params[i] && r.In[2] == b.Count && uses[params[i]] == 1
	}
	need := make([]bool, n)
	for i := range need {
		need[i] = active[i] && d[i] != nil
	}
	var from []*Node
	for again := true; again; {
		again = false
		from = from[:0]
		for i, r := range results {
			if need[i] {
				if stacked[i] {
					r = r.In[1]
				}
				from = append(from, r)
			}
		}
		used := reach(from)
		for i, p := range params {
			if active[i] && !need[i] && used[p] {
				need[i], again = true, true
			}
		}
	}

	back := &Block{depth: b.depth + 1, up: b, N: b.N}
	carry := make([]*Node, n) // the incoming gradient of each state value
	parts := make([]*Node, n) // stands for one step of the gradient of a buffer, which may depend on w
	var outs, seeds, wrt []*Node
	for i, r := range results {
		switch {
		case !need[i]:
		case stacked[i]:
			seed := g.At(d[i], r.Ax[0], b.Count)
			if _, constant := seed.Value(); !constant {
				seed = g.param(back, seed.Dims, seed.DT)
				parts[i] = seed
			}
			outs = append(outs, r.In[1])
			seeds = append(seeds, seed)
		default:
			carry[i] = g.param(back, r.Dims, r.DT)
			outs = append(outs, r)
			seeds = append(seeds, carry[i])
			wrt = append(wrt, params[i])
		}
	}
	split := len(wrt)
	grads := g.vjp(outs, seeds, append(wrt, outer...), t.partial[w])

	// Copy the backward body into a loop that counts down.
	depth, up := w.Blk.depth, w.Blk
	for _, x := range d {
		if x != nil && x.Blk.depth > depth {
			depth, up = x.Blk.depth, x.Blk
		}
	}
	loop := g.open(up, b.N)
	loop.Remat, loop.Down, b.Back = b.Remat, !b.Down, true
	c := &copier{g: g, w: w, to: loop, memo: map[*Node]*Node{}, within: map[*Node]bool{}}
	c.memo[b.Count] = g.Bin("subtract", g.Int(b.N-1), loop.Count)
	for i, seed := range parts {
		if seed != nil {
			c.memo[seed] = g.At(d[i], results[i].Ax[0], c.memo[b.Count])
		}
	}
	var init []*Node
	at := 0
	for i := range params {
		if carry[i] == nil {
			continue
		}
		x := d[i]
		if x == nil {
			x = g.Fill(0, params[i].Dims, params[i].DT)
		}
		init = append(init, x)
		p := g.param(loop, x.Dims, x.DT)
		loop.Params = append(loop.Params, p)
		c.memo[carry[i]] = p
	}
	for i := range params {
		if carry[i] == nil {
			continue
		}
		next := g.Fill(0, params[i].Dims, params[i].DT)
		if grads[at] != nil {
			next = c.copy(grads[at])
		}
		loop.Results = append(loop.Results, next)
		at++
	}
	var sums []*Node
	for i, x := range outer {
		if grads[split+i] == nil {
			continue
		}
		sums = append(sums, x)
		init = append(init, g.Fill(0, x.Dims, x.DT))
		p := g.param(loop, x.Dims, x.DT)
		loop.Params = append(loop.Params, p)
		y := c.copy(grads[split+i])
		if y.Op == "put" && y.In[0].is(0) && y.In[2] == c.memo[b.Count] {
			// Each step fills its own slice.
			y = g.Put(p, y.In[1], y.Ax[0], y.In[2])
		} else {
			y = g.Bin("add", p, y)
		}
		loop.Results = append(loop.Results, y)
	}
	if len(init) == 0 {
		return
	}
	done := g.within(gradLoc(w.Loc))
	out := g.loop(loop, init)
	done()
	at = 0
	for i, x := range w.In[:n] {
		if carry[i] != nil {
			t.give(x, out[at])
			at++
		}
	}
	for i, x := range sums {
		t.give(x, out[at+i])
	}
}

// copier moves backward operations out of the forward loop's scope.
type copier struct {
	g      *Graph
	w      *Node  // the forward loop
	to     *Block // the loop body being written
	memo   map[*Node]*Node
	within map[*Node]bool
}

// inside tells whether a value depends on the step of the forward loop. A gradient that comes
// from a loop around it can be as deep as the forward body without being part of it.
func (c *copier) inside(n *Node) bool {
	b := c.w.Body
	if n.Blk.depth < b.depth {
		return false
	}
	if in, ok := c.within[n]; ok {
		return in
	}
	in := false
	for x := n.Blk; x != nil && !in; x = x.up {
		in = x == b
	}
	in = in || slices.ContainsFunc(n.In, c.inside) || n.Body != nil && slices.ContainsFunc(n.Body.captures(), c.inside)
	c.within[n] = in
	return in
}

func (c *copier) copy(n *Node) *Node {
	if m := c.memo[n]; m != nil {
		return m
	}
	b := c.w.Body
	if !c.inside(n) {
		return n
	}
	var m *Node
	defer c.g.within(gradLoc(n.Loc))()
	if n.Blk == b && !c.cheap(n) {
		m = c.g.At(c.g.save(c.w, n), 0, c.memo[b.Count])
	} else {
		in := make([]*Node, len(n.In))
		for i, x := range n.In {
			in[i] = c.copy(x)
		}
		if n.Op == "while" {
			m = c.g.add(&Node{Op: "while", In: in, Body: c.body(n.Body)})
			for _, x := range m.Body.captures() {
				if x.Blk.depth > m.Blk.depth {
					m.Blk = x.Blk
				}
			}
		} else {
			m = c.g.again(n, in)
		}
	}
	c.memo[n] = m
	return m
}

func (c *copier) body(b *Block) *Block {
	outside := c.to
	out := c.g.open(outside, b.N)
	out.Remat, out.Down = b.Remat, b.Down
	c.to = out
	defer func() { c.to = outside }()
	c.memo[b.Count] = out.Count
	for _, p := range b.Params {
		q := c.g.param(out, p.Dims, p.DT)
		out.Params = append(out.Params, q)
		c.memo[p] = q
	}
	for _, r := range b.Results {
		out.Results = append(out.Results, c.copy(r))
	}
	return out
}

// cheap tells whether the backward body recomputes a value instead of storing it.
func (c *copier) cheap(n *Node) bool {
	b := c.w.Body
	if n.Op == "param" || n.Op == "get" && !b.Remat {
		return false
	}
	if b.Remat {
		return true
	}
	switch n.Op {
	case "broadcast", "reshape", "transpose", "convert", "id", "stop", "reverse":
		return true
	}
	// Values that ignore the state, such as one layer's weights, are read again.
	inner, large := 0, 0
	for i, x := range n.In {
		if x.Blk == b && x != b.Count && !slices.Contains(n.In[:i], x) && !c.fixed(x) {
			inner++
			if x.Op == "broadcast" {
				x = x.In[0]
			}
			if 4*size(x.Dims) > size(n.Dims) {
				large++
			}
		}
	}
	if inner == 0 {
		return n.Op == "at" || size(n.Dims) == 1 || c.fixed(n)
	}
	// Light operations on one value follow from it, and so do those with a few
	// numbers more, such as the sums in a softmax.
	switch n.Op {
	case "add", "subtract", "multiply", "divide", "negate", "compare", "select", "not", "and", "or", "maximum", "minimum":
		return inner == 1 || large <= 1
	}
	return false
}

// fixed reports light operations on outside values and the counter.
func (c *copier) fixed(n *Node) bool {
	if n.Blk != c.w.Body || n == c.w.Body.Count {
		return true
	}
	switch n.Op {
	case "at", "broadcast", "reshape", "transpose", "convert", "compare", "select", "add", "subtract", "multiply", "and", "or", "not", "negate":
		return !slices.ContainsFunc(n.In, func(x *Node) bool { return !c.fixed(x) })
	}
	return false
}

// save stacks one value per step of a loop.
func (g *Graph) save(w, n *Node) *Node {
	b := w.Body
	i, ok := b.saved[n]
	if !ok {
		defer g.within(n.Loc)()
		i = len(w.In)
		dims := append([]int64{b.N}, n.Dims...)
		w.In = append(w.In, g.Fill(0, dims, n.DT))
		p := g.param(b, dims, n.DT)
		b.Params = append(b.Params, p)
		b.Results = append(b.Results, g.Put(p, n, 0, b.Count))
		b.saved[n] = i
	}
	return g.result(w, i)
}

// again repeats an operation on other inputs.
func (g *Graph) again(n *Node, in []*Node) *Node {
	switch n.Op {
	case "add", "subtract", "multiply", "divide", "power", "maximum", "minimum", "remainder", "and", "or", "xor":
		return g.Bin(n.Op, in[0], in[1])
	case "compare":
		return g.Cmp(n.S, in[0], in[1])
	case "select":
		return g.Select(in[0], in[1], in[2])
	case "broadcast":
		return g.Broadcast(in[0], n.Dims, n.Ax)
	case "transpose":
		return g.Transpose(in[0], n.Ax)
	case "reshape":
		return g.Reshape(in[0], n.Dims)
	case "at":
		return g.At(in[0], n.Ax[0], in[1])
	case "put":
		return g.Put(in[0], in[1], n.Ax[0], in[2])
	}
	m := *n
	m.In, m.Blk, m.id = in, nil, 0
	return g.intern(&m)
}
