package graph

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// cuDNN computes softmax(scale * q·k + bias) · v on NVIDIA GPUs without storing the weights of all pairs, and leaves
// out the pairs that a mask hides. The operation "attention" does that for [b n t h] queries and [b n s h] keys and
// values. A mask or bias follows them as [b n t s], where b and n are 1 if it is the same for all. Its result is the
// [b n t h] output. "attention_back" turns the gradient of the output into those of q, k and v, and of the bias if S says
// so. Both are written as calls of functions with plain operations inside, which the caller may replace by cuDNN's. The
// caller repairs cuDNN's gradient of the queries with an extra channel, which leaves room for 120.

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

// number gives the value of x if all its entries are the same number, also if that was rounded.
func number(x *Node) (float64, bool) {
	for x.Op == "convert" || x.Op == "broadcast" || x.Op == "transpose" {
		x = x.In[0]
	}
	return x.Value()
}

// picked tells whether axis a of x numbers parts of a longer axis or positions that a gather reads, such as the blocks
// cut from an image.
func picked(x *Node, a int) bool {
	for {
		from, to := 0, -1 // the axis is axis to of this input
		switch x.Op {
		case "gather":
			batch, k, order := x.Ax[0], x.Ax[1], x.Ax[2:]
			free := len(x.In[1].Dims) - batch
			switch {
			case a < batch:
				to = order[a]
			case a < batch+free:
				return true
			default:
				to = order[a-free+k]
			}
		case "transpose":
			to = x.Ax[a]
		case "reshape":
			before, have := size(x.Dims[:a]), x.In[0].Dims
			for to = 0; to < len(have) && (size(have[:to]) < before || have[to] == 1 && x.Dims[a] != 1); to++ {
			}
			whole := to < len(have) && size(have[:to]) == before // the axis starts where one of the input does
			if !whole || have[to] != x.Dims[a] {
				return !whole || have[to] > x.Dims[a]
			}
		case "dot":
			batchA, batchB, overA, overB := x.DotAxes()
			freeA := without(seq(0, len(x.In[0].Dims)), slices.Concat(batchA, overA))
			freeB := without(seq(0, len(x.In[1].Dims)), slices.Concat(batchB, overB))
			if of := slices.Concat(batchA, freeA); a < len(of) {
				to = of[a]
			} else {
				from, to = 1, freeB[a-len(of)]
			}
		default:
			from = slices.IndexFunc(x.In, func(y *Node) bool { return y.Op != "broadcast" && slices.Equal(y.Dims, x.Dims) })
			to = a
		}
		if from < 0 {
			return false
		}
		x, a = x.In[from], to
	}
}

// same tells whether two lists have the same entries in any order.
func same(a, b []int) bool {
	return slices.Equal(slices.Sorted(slices.Values(a)), slices.Sorted(slices.Values(b)))
}

// scores reads a matrix z as factor * dot + bias where the mask holds, and as -inf elsewhere.
type scores struct {
	dot        *Node
	ax         []int // axis i of z is axis ax[i] of dot
	factor     float64
	mask, bias *Node // with the axes of z, or nil
	wide       bool  // the bias has more than 16 bits
}

// readings lists the ways to read s.dot further, down to a product. If there is none, why tells what is in the way.
func (g *Graph) readings(s scores) (found []scores, why string) {
	x, ax := through(s.dot)
	s.dot, s.ax = x, permute(ax, s.ax)
	// add gives the readings of operand i, after the other one went into the bias.
	add := func(i int, sign, by float64) {
		t, b := s, g.narrow(x.In[1-i])
		t.dot, t.factor = x.In[i], sign*s.factor
		if c, ok := b.Value(); !ok || math.IsNaN(c-c) { // a finite number for all pairs cancels
			t.wide = t.wide || b.DT != "bf16"
			if b = g.Transpose(b, s.ax); by*s.factor != 1 {
				b = g.Convert(b, "f32")
				b = g.Bin("multiply", b, g.Fill(by*s.factor, b.Dims, b.DT))
			}
			if t.bias != nil {
				b = g.Bin("add", g.Convert(t.bias, "f32"), g.Convert(b, "f32"))
			}
			t.bias = b
		}
		more, no := g.readings(t)
		found = append(found, more...)
		why = cmp.Or(why, no)
	}
	switch x.Op {
	case "dot":
		return []scores{s}, ""
	case "negate":
		s.dot, s.factor = x.In[0], -s.factor
		return g.readings(s)
	case "multiply", "divide":
		for i := range x.In {
			c, ok := number(x.In[1-i])
			if !ok || x.Op == "divide" && i == 1 {
				continue
			}
			if x.Op == "divide" {
				c = 1 / c
			}
			s.dot, s.factor = x.In[i], c*s.factor
			return g.readings(s)
		}
	case "add":
		add(0, 1, 1)
		add(1, 1, 1)
		return found, why
	case "subtract":
		add(0, 1, -1)
		add(1, -1, 1)
		return found, why
	case "select":
		mask := g.Transpose(x.In[0], s.ax)
		for i, y := range x.In[1:] {
			if other := x.In[2-i]; s.factor > 0 && other.is(math.Inf(-1)) {
				if i == 1 {
					mask = g.Un("not", mask)
				}
				if s.mask != nil {
					mask = g.Bin("and", s.mask, mask)
				}
				s.dot, s.mask = y, mask
				return g.readings(s)
			}
		}
		if product(x) {
			why = "its mask has to give hidden pairs a score of -inf"
		}
		return nil, why
	}
	if product(x) {
		why = fmt.Sprintf("its scores go through '%s', and may only be a product times a number, plus a bias, with a mask", x.Op)
	}
	return nil, why
}

// product tells whether x is computed from a product, entry by entry.
func product(x *Node) bool {
	seen := map[*Node]bool{}
	var visit func(n *Node) bool
	visit = func(n *Node) bool {
		if seen[n] {
			return false
		}
		seen[n] = true
		switch n.Op {
		case "dot":
			return true
		case "arg", "param", "get", "id", "stop", "broadcast":
			return false
		}
		return len(n.In) > 0 && slices.Equal(slices.Sorted(slices.Values(n.In[0].Dims)), slices.Sorted(slices.Values(n.Dims))) && slices.ContainsFunc(n.In, visit)
	}
	return visit(x)
}

const wide = "its queries, keys, weights and values have to be stored and computed in bf16"

// weighs tells whether x is a product with weights that a softmax of other products has divided already.
func weighs(x *Node) bool {
	if x.Op != "dot" {
		return false
	}
	_, _, overA, overB := x.DotAxes()
	for i, over := range [][]int{overA, overB} {
		p, toP := through(x.In[i])
		if p.Op != "divide" || p.In[1].Op != "broadcast" {
			continue
		}
		e, toE := through(p.In[0])
		total, _ := through(p.In[1].In[0])
		if e.Op != "exponential" || total.Op != "reduce" || total.S != "add" {
			continue
		}
		summed, toSummed := through(total.In[0])
		if summed == e && same(permute(toSummed, total.Ax), permute(toE, permute(toP, over))) && product(e) {
			return true
		}
	}
	return false
}

// attention tells whether x is softmax(q·k) · v with any scores. If cuDNN can compute it from 16-bit inputs and a result that
// is rounded to 16 bits, build does so, and why is empty. Tensy divides by the sum of the softmax after the last product.
func (g *Graph) attention(x *Node) (is bool, why string, build func() *Node) {
	if weighs(x) {
		return true, wide, nil // these weights are rounded before the product, as if they were kept
	}
	if x.Op != "divide" || x.In[0].Op != "dot" || x.In[1].Op != "broadcast" {
		return false, "", nil
	}
	last, sum := x.In[0], x.In[1]
	v := last.In[1]
	e, toE := through(last.In[0])
	if other, _ := through(v); e.Op != "exponential" && other.Op == "exponential" {
		// The values come first in this product. Turn it around.
		batchA, batchB, overA, overB := last.DotAxes()
		b, t := len(batchA), len(last.In[0].Dims)-len(batchA)-len(overA)
		turn := slices.Concat(seq(0, b), seq(b+t, len(x.Dims)-b-t), seq(b, t))
		turned := g.Bin("divide", g.Dot(v, last.In[0], batchB, batchA, overB, overA, last.DT, last.S), g.Transpose(sum, turn))
		is, why, back := g.attention(turned)
		if back == nil {
			return is, why, nil
		}
		return is, why, func() *Node { return g.Transpose(back(), inverse(turn)) }
	}
	if e.Op != "exponential" || e.In[0].Op != "subtract" {
		return false, "", nil
	}
	batchE, batchV, overE, overV := last.DotAxes()
	freeE := without(seq(0, len(toE)), slices.Concat(batchE, overE))
	freeV := without(seq(0, len(v.Dims)), slices.Concat(batchV, overV))
	batchE, freeE, overE = permute(toE, batchE), permute(toE, freeE), permute(toE, overE) // as axes of e

	// The sum is over the same axes, and stands beside its own row.
	total, toTotal := through(sum.In[0])
	if total.Op != "reduce" || total.S != "add" {
		return false, "", nil
	}
	summed, toSummed := through(total.In[0])
	if summed != e || !same(permute(toSummed, total.Ax), overE) {
		return false, "", nil
	}
	kept := permute(toSummed, without(seq(0, len(toSummed)), total.Ax))
	rows := slices.Concat(batchE, freeE)
	for i, a := range sum.Ax {
		if a >= len(rows) || rows[a] != kept[toTotal[i]] {
			return false, "", nil
		}
	}

	// Whatever is subtracted from a whole row, such as its maximum, cancels.
	z, shift := e.In[0].In[0], e.In[0].In[1]
	if shift.Op != "broadcast" || slices.ContainsFunc(shift.Ax, func(a int) bool { return slices.Contains(overE, a) }) {
		return false, "", nil
	}
	found, why := g.readings(scores{dot: z, ax: seq(0, len(z.Dims)), factor: 1})
	for _, s := range found {
		no := ""
		if no, build = g.fit(s, v, batchE, freeE, overE, batchV, overV, freeV); no == "" {
			return true, "", build
		}
		why = cmp.Or(why, no)
	}
	return why != "", why, nil
}

// fit builds an attention with these scores, or tells why cuDNN cannot compute it. The other axes are those of the scores and of v.
func (g *Graph) fit(s scores, v *Node, batch, queries, keys, batchV, overV, freeV []int) (why string, build func() *Node) {
	q, k := s.dot.In[0], s.dot.In[1]
	if q.DT != "bf16" || k.DT != "bf16" || v.DT != "bf16" {
		return wide, nil
	}
	// Axes of q·k are [batch, free q, free k].
	at := func(axes []int) []int { return permute(s.ax, axes) }
	batchQ, batchK, overQ, overK := s.dot.DotAxes()
	freeQ := without(seq(0, len(q.Dims)), slices.Concat(batchQ, overQ))
	freeK := without(seq(0, len(k.Dims)), slices.Concat(batchK, overK))
	b, t := len(batchQ), len(freeQ)
	ofQ, ofK := seq(b, t), seq(b+t, len(freeK))
	if same(at(keys), ofQ) { // the softmax is over what the first factor has alone
		q, k, batchQ, batchK, overQ, overK, freeQ, freeK, ofQ, ofK = k, q, batchK, batchQ, overK, overQ, freeK, freeQ, ofK, ofQ
	}
	if !same(at(batch), seq(0, b)) || !same(at(queries), ofQ) || !same(at(keys), ofK) {
		return "an index that its queries and keys share has to be in its values too, and the other way around", nil
	}
	// The order of the entries of an axis list follows q and k. in gives the axes of v or z behind some axes of q·k.
	in := func(axes, of, have []int) []int {
		out := make([]int, len(axes))
		for i, a := range axes {
			out[i] = have[slices.Index(at(of), a)]
		}
		return out
	}
	// GPUs share out the examples, so their axis stays apart. It is the first one that holds more than positions to read.
	lead := slices.IndexFunc(batchQ, func(a int) bool { return !picked(q, a) })
	turn := slices.Concat(seq(max(lead, 0), min(b, 1)), without(seq(0, b), []int{max(lead, 0)}))
	four := func(batch, row, col []int) [][]int {
		batch = permute(batch, turn)
		return [][]int{batch[:min(b, 1)], batch[min(b, 1):], row, col}
	}
	forQ, forK := four(batchQ, freeQ, overQ), four(batchK, freeK, overK)
	forV := four(in(seq(0, b), batch, batchV), in(ofK, keys, overV), freeV)
	forZ := four(in(seq(0, b), batch, batch), in(ofQ, queries, queries), in(ofK, keys, keys))
	length := func(x *Node, axes []int) int64 { return size(permute(x.Dims, axes)) }
	rows, cols, h := length(q, freeQ), length(k, freeK), length(q, overQ)
	switch {
	case h%8 != 0 || h > 120:
		return fmt.Sprintf("its queries and keys have %d channels, and cuDNN takes a multiple of 8 up to 120", h), nil
	case h != length(v, freeV):
		return fmt.Sprintf("its values have %d channels, and its queries and keys %d", length(v, freeV), h), nil
	case (s.mask != nil || s.bias != nil) && (rows%2 != 0 || cols%2 != 0):
		return fmt.Sprintf("it compares %d x %d queries and keys at a time, and with a mask or bias cuDNN takes even numbers of both", rows, cols), nil
	case s.wide:
		return "its bias has to be stored and computed in bf16", nil
	}
	return "", func() *Node {
		if s.factor < 0 {
			q, s.factor = g.Un("negate", q), -s.factor
		}
		n := &Node{Op: "attention", In: []*Node{g.pack(q, forQ, false), g.pack(k, forK, false), g.pack(v, forV, false)}, DT: "bf16", F: s.factor}
		if s.mask != nil {
			n.In = append(n.In, g.pack(s.mask, forZ, true))
		}
		if s.bias != nil {
			n.In = append(n.In, g.Convert(g.pack(s.bias, forZ, true), "bf16"))
		}
		n.Dims = n.In[0].Dims
		out := g.Reshape(g.part(g.intern(n), 0), slices.Concat(permute(permute(q.Dims, batchQ), turn), permute(q.Dims, freeQ), permute(v.Dims, freeV)))
		// Axis i of the result is one of x: the batch, the queries and what v has alone.
		order := slices.Concat(permute(inverse(turn), at(batch)), make([]int, len(queries)), seq(b+len(freeQ), len(freeV)))
		for i, a := range at(queries) {
			order[b+i] = b + slices.Index(ofQ, a)
		}
		return g.Transpose(out, order)
	}
}

// pack gives x four axes, each made of some axes of x. With once, the first two have length 1 if x is the same along them.
func (g *Graph) pack(x *Node, axes [][]int, once bool) *Node {
	base, at := x, seq(0, len(x.Dims)) // axis i of base is axis at[i] of x
	for once && (base.Op == "transpose" || base.Op == "broadcast") {
		from := make([]int, len(base.In[0].Dims))
		for i, a := range base.Ax {
			if base.Op == "transpose" {
				from[a] = at[i]
			} else {
				from[i] = at[a]
			}
		}
		base, at = base.In[0], from
	}
	var dims []int64
	var kept []int
	for i, group := range axes {
		n := int64(1)
		if !once || i > 1 || slices.ContainsFunc(group, func(a int) bool { return slices.Contains(at, a) }) {
			n, kept = size(permute(x.Dims, group)), append(kept, group...)
		}
		dims = append(dims, n)
	}
	place := make([]int, len(at))
	for i, a := range at {
		place[i] = slices.Index(kept, a)
	}
	order := inverse(ranks(place))
	return g.Reshape(g.Broadcast(g.Transpose(base, order), permute(x.Dims, kept), permute(place, order)), dims)
}

// narrow undoes the widening of numbers with 16 bits.
func (g *Graph) narrow(x *Node) *Node {
	switch {
	case x.Op == "convert" && x.In[0].DT == "bf16":
		return x.In[0]
	case x.Op == "broadcast" || x.Op == "transpose":
		if y := g.narrow(x.In[0]); y != x.In[0] && x.Op == "broadcast" {
			return g.Broadcast(y, x.Dims, x.Ax)
		} else if y != x.In[0] {
			return g.Transpose(y, x.Ax)
		}
	}
	return x
}

// fuse returns the attention that x computes for a result in 16 bits, or nil.
func (g *Graph) fuse(x *Node) *Node {
	if !g.CuDNN {
		return nil
	}
	if x.Op == "transpose" {
		if y := g.fuse(x.In[0]); y != nil {
			return g.Transpose(y, x.Ax)
		}
		return nil
	}
	_, _, build := g.attention(x)
	if build == nil {
		return nil
	}
	defer g.within(x.Loc)()
	return build()
}

// extras are the mask and the bias of an attention or of its gradient, or nil.
func (n *Node) extras() (mask, bias *Node) {
	end := len(n.In)
	if n.Op == "attention_back" {
		end -= 2
	}
	for _, x := range n.In[3:end] {
		if x.DT == "i1" {
			mask = x
		} else {
			bias = x
		}
	}
	return mask, bias
}

// part is result i of an attention or of its gradient.
func (g *Graph) part(n *Node, i int) *Node {
	like := &Node{Dims: n.Dims, DT: n.DT}
	if n.Op == "attention_back" && i == 3 {
		_, like = n.extras()
	} else if n.Op == "attention_back" {
		like = n.In[i]
	}
	return g.intern(&Node{Op: "get", In: []*Node{n}, I: int64(i), Dims: like.Dims, DT: like.DT})
}

// attentionBack turns the gradient d of the output into those of the inputs. S names the bias if it needs one too.
func (g *Graph) attentionBack(n, d *Node, bias bool) *Node {
	back := &Node{Op: "attention_back", In: slices.Concat(n.In, []*Node{g.part(n, 0), d}), Dims: n.Dims, DT: n.DT, F: n.F}
	if bias {
		back.S = "bias"
	}
	return g.intern(back)
}

// plain computes the output of an attention with ordinary operations.
func (g *Graph) plain(q, k, v, mask, bias *Node, scale float64) *Node {
	z := g.Dot(q, k, []int{0, 1}, []int{0, 1}, []int{3}, []int{3}, "f32", "")
	z = g.Bin("multiply", z, g.Fill(scale, z.Dims, z.DT))
	// all repeats x along the axes where z is longer.
	all := func(x *Node) *Node {
		same := slices.DeleteFunc(seq(0, 4), func(i int) bool { return x.Dims[i] != z.Dims[i] })
		return g.Broadcast(g.Reshape(x, permute(z.Dims, same)), z.Dims, same)
	}
	if bias != nil {
		z = g.Bin("add", z, all(g.Convert(bias, z.DT)))
	}
	if mask != nil {
		z = g.Select(all(mask), z, g.Fill(math.Inf(-1), z.Dims, z.DT))
	}
	row := func(op string, x *Node) *Node { return g.Broadcast(g.Reduce(op, x, []int{3}), x.Dims, []int{0, 1, 2}) }
	e := g.Un("exponential", g.Bin("subtract", z, g.Stop(row("maximum", z))))
	p := g.Bin("divide", e, row("add", e))
	return g.Convert(g.Dot(p, g.Convert(v, p.DT), []int{0, 1}, []int{0, 1}, []int{3}, []int{2}, p.DT, ""), v.DT)
}

// plainBack does what n does, the gradient of an attention, to other inputs than its own.
func (g *Graph) plainBack(n *Node, in []*Node) []*Node {
	like := &Node{Op: n.Op, In: in}
	mask, bias := like.extras()
	x := []*Node{g.Alias(in[0]), g.Alias(in[1]), g.Alias(in[2])}
	if n.S == "bias" {
		bias = g.Alias(bias)
		x = append(x, bias)
	}
	return g.VJP([]*Node{g.plain(x[0], x[1], x[2], mask, bias, n.F)}, in[len(in)-1:], x)
}

// attention gives gradients back through an attention, and through its gradient.
func (t *tape) attention(n *Node, d []*Node) {
	g := t.g
	defer g.within(gradLoc(n.Loc))()
	if n.Op == "attention" {
		if d[0] == nil {
			return
		}
		_, bias := n.extras()
		back := g.attentionBack(n, d[0], bias != nil && t.active[bias])
		for i, x := range n.In[:3] {
			t.give(x, g.part(back, i))
		}
		if back.S == "bias" {
			t.give(bias, g.part(back, 3))
		}
		return
	}
	in, wrt := slices.Clone(n.In), []int{}
	for i, x := range in {
		if Float(x.DT) && i != len(in)-2 { // the gradient is computed from the inputs here, and not from the output
			in[i], wrt = g.Alias(x), append(wrt, i)
		}
	}
	var from, seeds []*Node
	for i, y := range g.plainBack(n, in) {
		if d[i] != nil {
			from, seeds = append(from, y), append(seeds, d[i])
		}
	}
	for i, y := range g.VJP(from, seeds, permute(in, wrt)) {
		t.give(n.In[wrt[i]], y)
	}
}

// function names the function that computes n, and writes it with plain operations.
func (n *Node) function() (name string, write func() string) {
	q, k := n.In[0].Dims, n.In[1].Dims
	name = fmt.Sprintf("tensy.%s_%dx%dx%dx%dx%d_%s", n.Op, q[0], q[1], q[2], k[2], q[3], strconv.FormatFloat(n.F, 'f', -1, 64)) // names cannot hold 1e-05
	mask, bias := n.extras()
	for i, x := range []*Node{mask, bias} {
		if x != nil {
			name += fmt.Sprintf("_%s%dx%d", []string{"mask", "bias"}[i], x.Dims[0], x.Dims[1])
		}
	}
	if n.S != "" {
		name += "_to_" + n.S
	}
	return name, func() string {
		g := New()
		var x []*Node
		for i, a := range n.In {
			x = append(x, g.Arg(i, a.Dims, a.DT))
		}
		if n.Op == "attention" {
			mask, bias := (&Node{Op: n.Op, In: x}).extras()
			return g.printer().function("private @"+name, x, []*Node{g.plain(x[0], x[1], x[2], mask, bias, n.F)}, nil)
		}
		return g.printer().function("private @"+name, x, g.plainBack(n, x), nil)
	}
}

// Attention is a place where a program computes softmax(q·k) · v. If cuDNN cannot do it in one call, Why tells the reason.
type Attention struct{ Path, Why string }

// Attentions lists those that outs need, except in gradients.
func (g *Graph) Attentions(outs []*Node) (found []Attention) {
	seen, rounded := map[*Node]bool{}, map[*Node]bool{}
	var order []*Node
	var visit func(n *Node)
	visit = func(n *Node) {
		if seen[n] {
			return
		}
		seen[n] = true
		for _, x := range n.In {
			visit(x)
		}
		if n.Body != nil {
			for _, x := range n.Body.Results {
				visit(x)
			}
		}
		if n.Op == "convert" && n.DT == "bf16" {
			x, _ := through(n.In[0])
			rounded[x] = true
		}
		order = append(order, n)
	}
	for _, n := range outs {
		visit(n)
	}
	for _, n := range order {
		is, why, _ := g.attention(n)
		switch {
		case strings.HasPrefix(n.Loc, "grad/"):
			continue
		case is && why == "" && !rounded[n]:
			why = "its result has to be stored in bf16"
		}
		if is || n.Op == "attention" {
			found = append(found, Attention{n.Loc, why})
		}
	}
	return found
}
