package graph

import (
	"fmt"
	"slices"
)

// cuDNN computes softmax(scale * q·k) · v on NVIDIA GPUs without storing the weights of all pairs. The operation
// "attention" does that for [b n t h] queries and [b n s h] keys and values. Its results are the [b n t h] output and
// a number per query that "attention_back" reads, which turns the gradient of the output into those of q, k and v.
// Both are written as calls of functions with plain operations inside, which the caller may replace by cuDNN's.

// through follows x back over rounding and transposes. Axis i of x is axis ax[i] of the result.
func through(x *Node) (*Node, []int) {
	ax := seq(0, len(x.Dims))
	for {
		switch {
		case x.Op == "transpose":
			ax = permute(x.Ax, ax)
		case x.Op != "convert" || !Float(x.In[0].DT):
			return x, ax
		}
		x = x.In[0]
	}
}

// same tells whether two lists have the same entries in any order.
func same(a, b []int) bool {
	return slices.Equal(slices.Sorted(slices.Values(a)), slices.Sorted(slices.Values(b)))
}

// fuse returns the attention that x computes, or nil. That takes 16-bit q, k and v, and an x that is about to be rounded
// to 16 bits, so it rounds nothing that the plan keeps. Tensy divides by the sum of the softmax after the last product.
func (g *Graph) fuse(x *Node) *Node {
	if !g.CuDNN || x.Op != "divide" || x.In[0].Op != "dot" || x.In[1].Op != "broadcast" {
		return nil
	}
	last, sum := x.In[0], x.In[1]
	v := last.In[1]
	e, toE := through(last.In[0])
	if e.Op != "exponential" || e.In[0].Op != "subtract" || v.DT != "bf16" {
		return nil
	}
	batchE, batchV, overE, overV := last.dotAxes()
	freeE := without(seq(0, len(toE)), slices.Concat(batchE, overE))
	freeV := without(seq(0, len(v.Dims)), slices.Concat(batchV, overV))
	over := permute(toE, overE)

	// The sum is over the same axes, and stands beside its own row.
	total, toTotal := through(sum.In[0])
	if total.Op != "reduce" || total.S != "add" {
		return nil
	}
	summed, toSummed := through(total.In[0])
	if summed != e || !same(permute(toSummed, total.Ax), over) {
		return nil
	}
	kept := permute(toSummed, without(seq(0, len(toSummed)), total.Ax))
	rows := permute(toE, slices.Concat(batchE, freeE))
	for i, a := range sum.Ax {
		if a >= len(rows) || rows[a] != kept[toTotal[i]] {
			return nil
		}
	}

	// Whatever is subtracted from a whole row, such as its maximum, cancels.
	z, shift := e.In[0].In[0], e.In[0].In[1]
	if shift.Op != "broadcast" || slices.ContainsFunc(shift.Ax, func(a int) bool { return slices.Contains(over, a) }) {
		return nil
	}
	dot, toDot := through(z)
	scale := 1.0
	for dot.Op == "multiply" || dot.Op == "divide" {
		x, by := dot.In[0], dot.In[1]
		if _, ok := x.Value(); ok && dot.Op == "multiply" {
			x, by = by, x
		}
		c, ok := by.Value()
		if !ok {
			return nil
		}
		if dot.Op == "divide" {
			c = 1 / c
		}
		scale *= c
		next, ax := through(x)
		dot, toDot = next, permute(ax, toDot)
	}
	if dot.Op != "dot" || dot.In[0].DT != "bf16" || dot.In[1].DT != "bf16" {
		return nil
	}

	// at gives the axis of q·k behind an axis of the weights. Those of q·k are [batch, free q, free k].
	at := func(axes []int) []int { return permute(toDot, permute(toE, axes)) }
	q, k := dot.In[0], dot.In[1]
	batchQ, batchK, overQ, overK := dot.dotAxes()
	freeQ := without(seq(0, len(q.Dims)), slices.Concat(batchQ, overQ))
	freeK := without(seq(0, len(k.Dims)), slices.Concat(batchK, overK))
	b, t := len(batchQ), len(freeQ)
	batch, queries, keys := at(batchE), at(freeE), at(overE)
	if same(keys, seq(b, t)) { // the softmax is over what the first factor has alone
		q, k, batchQ, batchK, overQ, overK, freeQ, freeK = k, q, batchK, batchQ, overK, overQ, freeK, freeQ
		for _, axes := range [][]int{queries, keys} {
			for i, a := range axes {
				if a >= b+t {
					axes[i] = a - t
				} else if a >= b {
					axes[i] = a + len(freeQ)
				}
			}
		}
		t = len(freeQ)
	}
	if !same(batch, seq(0, b)) || !same(queries, seq(b, t)) || !same(keys, seq(b+t, len(freeK))) {
		return nil
	}

	first := min(b, 1) // GPUs share out the first batch axis, so it stays apart
	pack := func(x *Node, batch, row, col []int) *Node {
		in := func(axes []int) int64 { return size(permute(x.Dims, axes)) }
		return g.Reshape(g.Transpose(x, slices.Concat(batch, row, col)), []int64{in(batch[:first]), in(batch[first:]), in(row), in(col)})
	}
	q4, k4 := pack(q, batchQ, freeQ, overQ), pack(k, batchK, freeK, overK)
	v4 := pack(v, permute(batchV, inverse(batch)), permute(overV, ranksInverse(keys)), freeV)
	if h := q4.Dims[3]; h%8 != 0 || h > 128 || h != v4.Dims[3] {
		return nil
	}
	out := g.Reshape(g.part(g.intern(&Node{Op: "attention", In: []*Node{q4, k4, v4}, Dims: q4.Dims, DT: "bf16", F: scale}), 0),
		slices.Concat(permute(q.Dims, batchQ), permute(q.Dims, freeQ), permute(v.Dims, freeV)))
	return g.Transpose(out, slices.Concat(batch, queries, seq(b+t, len(freeV))))
}

// ranksInverse gives the place of the smallest entry, of the next one, and so on.
func ranksInverse(xs []int) []int { return inverse(ranks(xs)) }

// part is result i of an attention or of its gradient.
func (g *Graph) part(n *Node, i int) *Node {
	like := &Node{Dims: n.Dims, DT: n.DT}
	if n.Op == "attention_back" {
		like = n.In[i]
	} else if i == 1 {
		like = &Node{Dims: n.Dims[:3], DT: "f32"}
	}
	return g.intern(&Node{Op: "get", In: []*Node{n}, I: int64(i), Dims: like.Dims, DT: like.DT})
}

func (g *Graph) attentionBack(n, d *Node) *Node {
	return g.intern(&Node{Op: "attention_back", In: slices.Concat(n.In, []*Node{g.part(n, 1), g.part(n, 0), d}), Dims: n.Dims, DT: n.DT, F: n.F})
}

// plain computes the output of an attention with ordinary operations.
func (g *Graph) plain(q, k, v *Node, scale float64) *Node {
	z := g.Dot(q, k, []int{0, 1}, []int{0, 1}, []int{3}, []int{3}, "f32", "")
	z = g.Bin("multiply", z, g.Fill(scale, z.Dims, z.DT))
	row := func(op string, x *Node) *Node { return g.Broadcast(g.Reduce(op, x, []int{3}), x.Dims, []int{0, 1, 2}) }
	e := g.Un("exponential", g.Bin("subtract", z, g.Stop(row("maximum", z))))
	p := g.Bin("divide", e, row("add", e))
	return g.Convert(g.Dot(p, g.Convert(v, p.DT), []int{0, 1}, []int{0, 1}, []int{3}, []int{2}, p.DT, ""), v.DT)
}

func (g *Graph) plainBack(q, k, v, d *Node, scale float64) []*Node {
	x := []*Node{g.Alias(q), g.Alias(k), g.Alias(v)}
	return g.VJP([]*Node{g.plain(x[0], x[1], x[2], scale)}, []*Node{d}, x)
}

// attention gives gradients back through an attention, and through its gradient.
func (t *tape) attention(n *Node, d []*Node) {
	g := t.g
	if n.Op == "attention" {
		if d[0] == nil {
			return
		}
		back := g.attentionBack(n, d[0])
		for i, x := range n.In {
			t.give(x, g.part(back, i))
		}
		return
	}
	x := []*Node{g.Alias(n.In[0]), g.Alias(n.In[1]), g.Alias(n.In[2]), g.Alias(n.In[5])}
	var from, seeds []*Node
	for i, y := range g.plainBack(x[0], x[1], x[2], x[3], n.F) {
		if d[i] != nil {
			from, seeds = append(from, y), append(seeds, d[i])
		}
	}
	for i, y := range g.VJP(from, seeds, x) {
		t.give(n.In[[]int{0, 1, 2, 5}[i]], y)
	}
}

// function names the function that computes n, and writes it with plain operations.
func (n *Node) function() (name string, write func() string) {
	q, k := n.In[0].Dims, n.In[1].Dims
	name = fmt.Sprintf("tensy.%s_%dx%dx%dx%dx%d_%g", n.Op, q[0], q[1], q[2], k[2], q[3], n.F)
	return name, func() string {
		g := New()
		var x []*Node
		for i, a := range n.In {
			x = append(x, g.Arg(i, a.Dims, a.DT))
		}
		if n.Op == "attention" {
			return g.printer().function("private @"+name, x, []*Node{g.plain(x[0], x[1], x[2], n.F), g.Fill(0, q[:3], "f32")}, nil)
		}
		return g.printer().function("private @"+name, x, g.plainBack(x[0], x[1], x[2], x[5], n.F), nil)
	}
}
