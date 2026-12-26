package graph

import (
	"fmt"
	"slices"
)

// Reductions over sliding windows, such as max{k} x[p=2 * p' + k].
//
// A window reads positions t = 2*p' + k of a signal x. An expression of such
// reads, constants and bounds checks on t depends only on t. So it is a signal
// too, computed once per t. Reducing that signal with stablehlo.reduce_window
// never writes the windows out, however the program spells them.

// reads gives each position t in the gathers of an expression as coefficients
// of its first axes, or nil. Every axis belongs to one position, and a position has one or two.
func reads(x *Node, seen map[*Node]bool) [][]int64 {
	if seen[x] {
		return nil
	}
	seen[x] = true
	if x.Op == "gather" && x.Ax[0] == 0 {
		var out [][]int64
		used := make([]int, len(x.In[1].Dims))
		for _, at := range x.In[1:] {
			k, _, ok := at.Affine()
			n := 0
			for i, v := range k {
				if v != 0 {
					used[i]++
					n++
				}
			}
			if !ok || n < 1 || n > 2 {
				return nil
			}
			out = append(out, k)
		}
		if slices.ContainsFunc(used, func(n int) bool { return n != 1 }) {
			return nil
		}
		return out
	}
	if x.Op == "broadcast" {
		if k := reads(x.In[0], seen); k != nil && slices.Equal(x.Ax[:len(k[0])], seq(0, len(k[0]))) {
			return k
		}
		return nil
	}
	if x.Op == "pad" || x.Op == "slice" || elementwise(x) {
		for _, y := range x.In {
			if k := reads(y, seen); k != nil {
				return k
			}
		}
	}
	return nil
}

func elementwise(x *Node) bool {
	return unary[x.Op] != nil || slices.Contains([]string{"select", "convert", "compare", "and", "or", "xor", "add", "subtract",
		"multiply", "divide", "power", "remainder", "maximum", "minimum"}, x.Op)
}

// dense reports whether a position takes every value in its range. One axis must
// move it by 1, far enough to reach the next step of the other.
func dense(k, dims []int64) bool {
	for i, one := range k {
		short := func(v int64) bool { return max(v, -v) > dims[i] }
		if max(one, -one) == 1 && !slices.ContainsFunc(k, short) {
			return true
		}
	}
	return false
}

// signals computes window expressions whose positions have coefficients k.
type signals struct {
	*Graph
	k    [][]int64
	done map[string]*Node
}

// signal computes x for each position from lo to hi, or returns nil if x depends on more than the positions.
func (g *signals) signal(x *Node, lo, hi []int64) *Node {
	key := fmt.Sprint(x.id, lo, hi)
	y, ok := g.done[key]
	if !ok {
		y = g.compute(x, lo, hi)
		g.done[key] = y
	}
	return y
}

func (g *signals) compute(x *Node, lo, hi []int64) *Node {
	k := g.k
	n, free := len(k), len(k[0])
	box := func(lo, hi []int64) []int64 {
		out := make([]int64, n, n+len(x.Dims)-free)
		for i := range out {
			out[i] = hi[i] - lo[i] + 1
		}
		return append(out, x.Dims[free:]...)
	}
	around := func(y *Node, v float64, from, to []int64) *Node {
		low, high := make([]int64, len(y.Dims)), make([]int64, len(y.Dims))
		for i := range n {
			low[i], high[i] = from[i]-lo[i], hi[i]-to[i]
		}
		return g.Pad(y, v, low, high, make([]int64, len(y.Dims)))
	}
	if v, ok := x.Value(); ok {
		return g.Fill(v, box(lo, hi), x.DT)
	}
	mask := x
	if x.Op == "select" {
		mask = x.In[0]
	}
	if from, to, ok := mask.bounds(k, seq(0, len(x.Dims))); ok {
		empty := false
		for i := range n {
			from[i], to[i] = max(from[i], lo[i]), min(to[i], hi[i])
			empty = empty || from[i] > to[i]
		}
		if mask == x && empty {
			return g.Fill(0, box(lo, hi), x.DT)
		} else if mask == x {
			return around(g.Fill(1, box(from, to), x.DT), 0, from, to)
		}
		if fill, ok := x.In[2].Value(); ok && empty {
			return g.Fill(fill, box(lo, hi), x.DT)
		} else if ok {
			if y := g.signal(x.In[1], from, to); y != nil {
				return around(y, fill, from, to)
			}
			return nil
		}
	}
	switch {
	case x.Op == "broadcast":
		// Repeats a window expression, or a value without the window's axes.
		y, ax, rest := x.In[0], []int{}, x.Ax
		if len(x.Ax) >= free && slices.Equal(x.Ax[:free], seq(0, free)) {
			if y = g.signal(y, lo, hi); y == nil {
				return nil
			}
			ax, rest = seq(0, n), x.Ax[free:]
		}
		for _, a := range rest {
			if a < free {
				return nil
			}
			ax = append(ax, a-free+n)
		}
		return g.Broadcast(y, box(lo, hi), ax)
	case x.Op == "gather" && slices.EqualFunc(reads(x, map[*Node]bool{}), k, slices.Equal[[]int64]):
		y := g.Transpose(x.In[0], x.Ax[2:])
		for i, at := range x.In[1:] {
			_, c, _ := at.Affine()
			y = g.stretch(y, i, lo[i]+c, hi[i]+c)
		}
		return y
	case x.Op == "pad" || x.Op == "slice":
		y := g.signal(x.In[0], lo, hi)
		if y == nil || !slices.Equal(x.Dims[:free], x.In[0].Dims[:free]) {
			return nil
		}
		var by [3][]int64
		for i := range by {
			for a := range y.Dims {
				switch {
				case a >= n:
					by[i] = append(by[i], x.N[3*(a-n+free)+i])
				case x.Op == "slice":
					by[i] = append(by[i], []int64{0, y.Dims[a], 1}[i])
				default:
					by[i] = append(by[i], 0)
				}
			}
		}
		if x.Op == "slice" {
			return g.Slice(y, by[0], by[1], by[2])
		}
		v, _ := x.In[1].Value()
		return g.Pad(y, v, by[0], by[1], by[2])
	case elementwise(x):
		// A skipped position could have an infinite derivative.
		if slices.ContainsFunc(k, func(k []int64) bool { return !dense(k, x.Dims) }) {
			return nil
		}
		in := make([]*Node, len(x.In))
		for i, y := range x.In {
			if in[i] = g.signal(y, lo, hi); in[i] == nil {
				return nil
			}
		}
		switch {
		case x.Op == "convert":
			return g.Convert(in[0], x.DT)
		case x.Op == "compare":
			return g.Cmp(x.S, in[0], in[1])
		case x.Op == "select":
			return g.Select(in[0], in[1], in[2])
		case len(in) == 1:
			return g.Un(x.Op, in[0])
		}
		return g.Bin(x.Op, in[0], in[1])
	}
	return nil
}

// stretch reads the positions from..to of an axis. Those outside read the nearest entry.
func (g *Graph) stretch(x *Node, axis int, from, to int64) *Node {
	last := x.Dims[axis] - 1
	if from >= 0 && to <= last {
		return g.SliceAxis(x, axis, from, to+1)
	}
	lim := func(v int64) *Node { return g.Fill(float64(v), []int64{to - from + 1}, "i64") }
	at := g.Bin("minimum", g.Bin("maximum", g.Bin("add", g.Iota(to-from+1), lim(from)), lim(0)), lim(last))
	front := slices.Insert(without(seq(0, len(x.Dims)), []int{axis}), 0, axis)
	return g.Transpose(g.Gather(g.Transpose(x, front), []*Node{at}, 0), inverse(front))
}

// bounds reads a mask as from ≤ t ≤ to for each position, however its
// comparisons are written. ax tells which axes of the window the mask has.
func (x *Node) bounds(k [][]int64, ax []int) (from, to []int64, ok bool) {
	const far = 1 << 40
	from, to = slices.Repeat([]int64{-far}, len(k)), slices.Repeat([]int64{far}, len(k))
	switch {
	case x.Op == "broadcast":
		return x.In[0].bounds(k, permute(ax, x.Ax))
	case x.Op == "transpose":
		return x.In[0].bounds(k, permute(ax, inverse(x.Ax)))
	case x.Op == "and":
		a, b, okA := x.In[0].bounds(k, ax)
		c, d, okB := x.In[1].bounds(k, ax)
		for i := range k {
			from[i], to[i] = max(a[i], c[i]), min(b[i], d[i])
		}
		return from, to, okA && okB
	case x.Op != "compare" || x.In[0].DT != "i64":
		return from, to, false
	}
	a, ca, okA := x.In[0].Affine()
	b, cb, okB := x.In[1].Affine()
	if !okA || !okB {
		return from, to, false
	}
	for i, k := range k {
		for _, sign := range []int64{1, -1} {
			// Is a - b equal to sign * t plus a constant?
			left := append(slices.Clone(k), make([]int64, slices.Max(append(ax, 0))+1)...)
			for j := range a {
				left[ax[j]] -= sign * (a[j] - b[j])
			}
			if slices.ContainsFunc(left, func(v int64) bool { return v != 0 }) {
				continue
			}
			c, dir := sign*(cb-ca), x.S
			if sign < 0 {
				dir = map[string]string{"LT": "GT", "LE": "GE", "GT": "LT", "GE": "LE"}[dir]
			}
			switch dir {
			case "GE":
				from[i] = c
			case "GT":
				from[i] = c + 1
			case "LE":
				to[i] = c
			case "LT":
				to[i] = c - 1
			default:
				return from, to, false
			}
			return from, to, true
		}
	}
	return from, to, false
}

// slide reduces windows one axis at a time. It returns nil if x has none.
func (g *Graph) slide(op string, x *Node, axes []int) *Node {
	if x.Op == "transpose" {
		y := g.slide(op, x.In[0], permute(x.Ax, axes))
		if y == nil {
			return nil
		}
		return g.Transpose(y, ranks(without(x.Ax, axes)))
	}
	k := reads(x, map[*Node]bool{})
	if k == nil {
		return nil
	}
	n, free := len(k), len(k[0])
	place, steps, windows := make([]int, n), make([][5]int64, n), false
	lo, hi, all := make([]int64, n), make([]int64, n), int64(1)
	for i, k := range k {
		place[i] = -1
		steps[i] = [5]int64{1, 1, 1}
		window := -1
		for a, v := range k {
			if v != 0 {
				if window < 0 && slices.Contains(axes, a) {
					window = a
				} else {
					place[i] = a
				}
				lo[i], hi[i] = lo[i]+min(0, v*(x.Dims[a]-1)), hi[i]+max(0, v*(x.Dims[a]-1))
			}
		}
		if place[i] < 0 {
			place[i], window = window, -1
		}
		steps[i][1] = max(k[place[i]], -k[place[i]])
		if window >= 0 {
			windows = true
			steps[i][0], steps[i][2] = x.Dims[window], max(k[window], -k[window])
		} else if v := slices.IndexFunc(k, func(v int64) bool { return v != 0 }); v != place[i] {
			return nil // reduces neither axis of this position
		}
		all *= hi[i] - lo[i] + 1
	}
	if !windows || all > size(x.Dims[:free]) || size(x.Dims[:free]) == 0 {
		return nil
	}
	y := (&signals{g, k, map[string]*Node{}}).signal(x, lo, hi)
	if y == nil {
		return nil
	}
	var rest, whole, order []int
	for _, a := range axes {
		if a >= free {
			rest = append(rest, a-free+n)
		}
	}
	y = g.Reduce(op, y, rest)
	for i, a := range place {
		if y = g.Window(op, y, i, steps[i]); k[i][a] < 0 {
			y = g.Reverse(y, []int{i})
		}
		if slices.Contains(axes, a) {
			whole = append(whole, i)
		} else {
			order = append(order, a)
		}
	}
	for a := free; a < len(x.Dims); a++ {
		if !slices.Contains(axes, a) {
			order = append(order, a)
		}
	}
	return g.Transpose(g.Reduce(op, y, whole), inverse(ranks(order)))
}

// slideDot reduces windows in a product summed over some axes, where b has no axes of its own.
func (g *Graph) slideDot(a, b *Node, batchA, batchB, overA, overB []int) *Node {
	pairs := slices.Concat(batchA, overA)
	if len(pairs) != len(b.Dims) {
		return nil
	}
	order := inverse(ranks(pairs))
	b = g.Transpose(b, permute(slices.Concat(batchB, overB), order))
	out := g.slide("add", g.Bin("multiply", a, g.Broadcast(b, a.Dims, permute(pairs, order))), overA)
	if out == nil {
		return nil
	}
	return g.Transpose(out, ranks(slices.Concat(batchA, without(seq(0, len(a.Dims)), pairs))))
}

// ranks gives the place of each entry in ascending order.
func ranks(xs []int) []int {
	sorted, out := slices.Sorted(slices.Values(xs)), make([]int, len(xs))
	for i, x := range xs {
		out[i] = slices.Index(sorted, x)
	}
	return out
}

// Window reduces some entries at a time along an axis. w holds how many, the
// steps between windows and between their entries, and the padding on each side.
func (g *Graph) Window(op string, x *Node, axis int, w [5]int64) *Node {
	if w == [5]int64{1, 1, 1} {
		return x
	}
	if x.Op == "transpose" {
		return g.Transpose(g.Window(op, x.In[0], x.Ax[axis], w), x.Ax)
	}
	if x.Op == "pad" && w[3] == 0 && w[4] == 0 && (op != "add" || x.In[1].is(0)) && x.N[3*axis+2] == 0 {
		// Other axes are padded afterwards, and this one by the operation if it can.
		var own, other [3][]int64
		for i := range own {
			for a := range x.Dims {
				own[i], other[i] = append(own[i], 0), append(other[i], x.N[3*a+i])
			}
			own[i][axis], other[i][axis] = x.N[3*axis+i], 0
		}
		v, _ := x.In[1].Value()
		y := x.In[0]
		if v == Start(op, x.DT) {
			w[3], w[4] = own[0][axis], own[1][axis]
		} else {
			y = g.Pad(y, v, own[0], own[1], own[2])
		}
		if y != x {
			return g.Pad(g.Window(op, y, axis, w), v, other[0], other[1], other[2])
		}
	}
	dims := slices.Clone(x.Dims)
	dims[axis] = (dims[axis]+w[3]+w[4]-spread(w[0], w[2]))/w[1] + 1
	return g.intern(&Node{Op: "window", S: op, In: []*Node{x}, Dims: dims, DT: x.DT, Ax: []int{axis}, N: w[:]})
}

// window gives each entry a share of the windows it is in. For maxima and
// minima those are the windows it wins, and tied entries share the gradient.
func (t *tape) window(n, d *Node) {
	g, a := t.g, n.Ax[0]
	size, step, gap := n.N[0], n.N[1], n.N[2]
	pad := func(x *Node, v float64, lo, hi, between int64) *Node {
		var by [3][]int64
		for i, v := range []int64{lo, hi, between} {
			by[i] = make([]int64, len(x.Dims))
			by[i][a] = v
		}
		return g.Pad(x, v, by[0], by[1], by[2])
	}
	x := pad(n.In[0], Start(n.S, n.DT), n.N[3], n.N[4], 0)
	// around spaces out one value per window, so that the entry at offset k of
	// a window finds the window's value reach - k*gap places further on.
	reach := gap * (size - 1)
	around := func(y *Node) *Node { return pad(y, 0, reach, x.Dims[a]-spread(y.Dims[a], step), step-1) }
	if n.S == "add" {
		out := g.Window("add", around(d), a, [5]int64{size, 1, gap})
		t.give(n.In[0], g.SliceAxis(out, a, n.N[3], n.N[3]+n.In[0].Dims[a]))
		return
	}
	ties := g.Fill(0, n.Dims, n.DT)
	for k := range size {
		lo, hi, by := make([]int64, len(x.Dims)), slices.Clone(x.Dims), slices.Repeat([]int64{1}, len(x.Dims))
		lo[a], hi[a], by[a] = k*gap, k*gap+spread(n.Dims[a], step), step
		ties = g.Bin("add", ties, g.Convert(g.Cmp("EQ", g.Slice(x, lo, hi, by), n), n.DT))
	}
	best, share := around(n), around(g.Bin("divide", d, ties))
	out := g.Fill(0, x.Dims, x.DT)
	for k := range size {
		from := reach - k*gap
		won := g.Cmp("EQ", x, g.SliceAxis(best, a, from, from+x.Dims[a]))
		out = g.Bin("add", out, g.Select(won, g.SliceAxis(share, a, from, from+x.Dims[a]), g.Fill(0, x.Dims, x.DT)))
	}
	t.give(n.In[0], g.SliceAxis(out, a, n.N[3], n.N[3]+n.In[0].Dims[a]))
}
