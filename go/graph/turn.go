package graph

import (
	"cmp"
	"math"
	"slices"
)

// turn is a table of positions along one axis, turned around: from[k][t] is the k-th place that read entry t, or -1.
type turn struct {
	target int   // the axis that was read
	along  []int // the axes of the places
	from   [][]int64
}

// addUp is the gradient of a gather without a batch. Each entry of the result, which has the axes dims, adds up d at the
// places that read it. If the places are known, it looks them up, along one axis after the other. That adds whole blocks,
// where a scatter adds one position at a time. Otherwise it returns nil.
func (g *Graph) addUp(d *Node, idx []*Node, dims []int64) *Node {
	lead := idx[0].Dims
	axes, free := seq(0, len(d.Dims)), seq(0, len(lead)) // what d has, and what no position depends on
	var turns []turn
	for i, at := range idx {
		t := turn{target: i}
		varies, ok := at.varies(map[*Node][]bool{})
		if !ok {
			return nil
		}
		for a := range lead {
			if varies[a] {
				if !slices.Contains(free, a) {
					return nil // two positions depend on it
				}
				t.along, free = append(t.along, a), without(free, []int{slices.Index(free, a)})
			}
		}
		if t.from = at.turned(t.along, dims[i]); t.from == nil {
			return nil
		}
		turns = append(turns, t)
	}
	slices.SortStableFunc(turns, func(a, b turn) int { // the one that shrinks d most comes first
		shrinks := func(t turn) float64 { return float64(dims[t.target]) / float64(size(permute(lead, t.along))) }
		return cmp.Compare(shrinks(a), shrinks(b))
	})
	if len(free) > 0 {
		d, axes = g.Reduce("add", d, free), without(axes, free)
	}
	for _, t := range turns {
		var front []int
		for _, a := range t.along {
			front = append(front, slices.Index(axes, a))
		}
		d, axes = g.Transpose(d, slices.Concat(front, without(seq(0, len(axes)), front))), without(axes, front)
		k := len(front)
		d = g.Reshape(d, slices.Concat([]int64{size(d.Dims[:k])}, d.Dims[k:]))
		var sum *Node
		for _, from := range t.from {
			at := g.intern(&Node{Op: "table", Dims: []int64{int64(len(from))}, N: from, DT: "i64"})
			zero := g.Fill(0, at.Dims, "i64")
			y := g.Gather(d, []*Node{g.Bin("maximum", at, zero)}, 0)
			if slices.Contains(from, -1) {
				y = g.Select(g.Broadcast(g.Cmp("GE", at, zero), y.Dims, []int{0}), y, g.Fill(0, y.Dims, y.DT))
			}
			if sum == nil {
				sum = y
			} else {
				sum = g.Bin("add", sum, y)
			}
		}
		d, axes = sum, append([]int{-1 - t.target}, axes...)
	}
	order := seq(0, len(axes))
	for i := range turns {
		order[i] = slices.Index(axes, -1-i)
	}
	return g.Transpose(d, order)
}

// turned lists the places along some axes that hold each position below entries. It is nil if they are not known when
// compiling, or if so many hold the same position that looking them up costs more than a scatter.
func (n *Node) turned(along []int, entries int64) (from [][]int64) {
	places := size(permute(n.Dims, along))
	at, readers := make([]int64, len(n.Dims)), make([]int, entries)
	for p := range places {
		left := p
		for _, a := range slices.Backward(along) {
			at[a], left = left%n.Dims[a], left/n.Dims[a]
		}
		v, ok := n.entry(at)
		if !ok {
			return nil
		}
		t := int64(v)
		if k := readers[t]; k == len(from) {
			if int64(k+1)*entries > 4*places {
				return nil
			}
			from = append(from, slices.Repeat([]int64{-1}, int(entries)))
		}
		from[readers[t]][t] = p
		readers[t]++
	}
	return from
}

// whole are the operations of which entry knows the integers.
var whole = []string{"const", "iota", "table", "broadcast", "transpose", "add", "subtract", "multiply", "divide", "remainder", "minimum", "maximum", "negate", "abs", "sign", "compare", "select", "and", "or", "xor", "not", "convert"}

// varies tells along which axes integers change. They are known when compiling if they come from constants and coordinates.
func (n *Node) varies(seen map[*Node][]bool) (axes []bool, ok bool) {
	if axes, done := seen[n]; done {
		return axes, axes != nil
	}
	seen[n] = nil
	if Float(n.DT) || !slices.Contains(whole, n.Op) {
		return nil, false
	}
	axes = make([]bool, len(n.Dims))
	if n.Op == "iota" || n.Op == "table" {
		axes[0] = n.Dims[0] > 1
	}
	for _, x := range n.In {
		in, ok := x.varies(seen)
		if !ok {
			return nil, false
		}
		for i := range in {
			switch n.Op {
			case "broadcast":
				axes[n.Ax[i]] = in[i]
			case "transpose":
				axes[i] = in[n.Ax[i]]
			default:
				axes[i] = axes[i] || in[i]
			}
		}
	}
	seen[n] = axes
	return axes, true
}

// entry works out the integer at one place of an array that has varies.
func (n *Node) entry(at []int64) (v float64, ok bool) {
	switch n.Op {
	case "const":
		return float64(n.I), true
	case "iota":
		return float64(at[0]), true
	case "table":
		return float64(n.N[at[0]]), true
	case "broadcast":
		return n.In[0].entry(permute(at, n.Ax))
	case "transpose":
		return n.In[0].entry(permute(at, inverse(n.Ax)))
	}
	var in [3]float64
	for i, x := range n.In {
		if in[i], ok = x.entry(at); !ok {
			return 0, false
		}
	}
	switch op := unary[n.Op]; {
	case n.Op == "select" && in[0] != 0:
		v = in[1]
	case n.Op == "select":
		v = in[2]
	case n.Op == "compare":
		v = fold(n.S, in[0], in[1])
	case op != nil:
		v = op(in[0])
	default:
		v = math.Trunc(fold(n.Op, in[0], in[1]))
	}
	return v, math.Abs(v) < 1<<53 // or a float cannot hold it
}
