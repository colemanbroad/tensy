package compile

import (
	"fmt"
	"math"
	"slices"

	"tensy/graph"
	"tensy/syntax"
)

// strip looks through transposes and broadcasts.
func (c *Compiler) strip(v *Val) *Val {
	for {
		n := v.Node
		if n.Op != "transpose" && n.Op != "broadcast" {
			return v
		}
		axes := make([]string, len(n.In[0].Dims))
		for i, a := range n.Ax {
			if n.Op == "transpose" {
				axes[a] = v.Axes[i]
			} else {
				axes[i] = v.Axes[a]
			}
		}
		v = &Val{Node: n.In[0], Axes: axes}
	}
}

// factors splits a product into parts that are cheaper to combine separately.
// With guards, `x if m else 0` gives x and a guard m. Multiplying by m is wrong
// if x can be infinite where m is false, so only scatters and convolutions,
// which never use those entries, may split it.
func (c *Compiler) factors(v *Val, over []string, guards bool) (up, down []*Val) {
	v = c.strip(v)
	n := v.Node
	part := func(i int) *Val { return &Val{Node: n.In[i], Axes: v.Axes} }
	both := func(a, b *Val) ([]*Val, []*Val) {
		upA, downA := c.factors(a, over, guards)
		upB, downB := c.factors(b, over, guards)
		return append(upA, upB...), append(downA, downB...)
	}
	switch {
	case n.Op == "multiply":
		return both(part(0), part(1))
	case n.Op == "negate":
		return both(&Val{Node: c.g.Const(-1, n.DT)}, part(0))
	case n.Op == "select" && guards:
		if z, ok := n.In[2].Value(); ok && z == 0 {
			up, down = c.factors(part(1), over, guards)
			return append(c.guards(part(0)), up...), down
		}
	case n.Op == "and" && guards:
		return both(part(0), part(1))
	case n.Op == "exponential" && guards && n.In[0].Op == "select":
		// exp(x if m else -inf) is 0 where m is false.
		if z, ok := n.In[0].In[2].Value(); ok && math.IsInf(z, -1) {
			return append(c.guards(&Val{Node: n.In[0].In[0], Axes: v.Axes}), c.strip(&Val{Node: c.g.Un(n.Op, n.In[0].In[1]), Axes: v.Axes})), nil
		}
	case n.Op == "convert" && !graph.Float(n.In[0].DT):
		return c.factors(part(0), over, guards)
	case n.Op == "divide":
		if d := c.strip(part(1)); !slices.ContainsFunc(d.Axes, func(a string) bool { return slices.Contains(over, a) }) {
			up, down = c.factors(part(0), over, guards)
			return up, append(down, d)
		}
	}
	return []*Val{v}, nil
}

func (c *Compiler) guards(v *Val) []*Val {
	v = c.strip(v)
	if n := v.Node; n.Op == "and" {
		return append(c.guards(&Val{Node: n.In[0], Axes: v.Axes}), c.guards(&Val{Node: n.In[1], Axes: v.Axes})...)
	}
	return []*Val{{Node: v.Node, Axes: v.Axes, guard: true}}
}

// times multiplies tensors of one type.
func (s *scope) times(at syntax.Pos, dt string, vs ...*Val) *Val {
	out := vs[0]
	out = &Val{Node: s.g.Convert(out.Node, dt), Axes: out.Axes}
	for _, v := range vs[1:] {
		if v.guard {
			out = s.where(at, v, out, 0)
		} else {
			out = s.both(at, "multiply", out, &Val{Node: s.g.Convert(v.Node, dt), Axes: v.Axes})
		}
	}
	return out
}

func (s *scope) both(at syntax.Pos, op string, a, b *Val) *Val {
	axes, dims := s.join(at, a, b)
	return &Val{Node: s.g.Bin(op, s.arrange(a, axes, dims), s.arrange(b, axes, dims)), Axes: axes}
}

// where is x if m else fill.
func (s *scope) where(at syntax.Pos, m, x *Val, fill float64) *Val {
	axes, dims := s.join(at, x, m)
	return &Val{Node: s.g.Select(s.arrange(m, axes, dims), s.arrange(x, axes, dims), s.g.Fill(fill, dims, x.Node.DT)), Axes: axes}
}

// sum adds up a product of tensors over some axes. sizes gives their lengths.
func (s *scope) sum(at syntax.Pos, vs []*Val, over []string, sizes []int64) *Val {
	dt := "i64"
	for _, v := range vs {
		if graph.Float(v.Node.DT) {
			dt = s.mode.Compute
		}
	}
	var in, out, down []*Val
	split := func(vs []*Val, over []string, guards bool) {
		in, out, down = nil, nil, nil
		for _, v := range vs {
			up, d := s.factors(v, over, guards)
			down = append(down, d...)
			for _, f := range up {
				if slices.ContainsFunc(f.Axes, func(a string) bool { return slices.Contains(over, a) }) {
					in = append(in, f)
				} else {
					out = append(out, f)
				}
			}
		}
	}
	split(vs, over, true)
	r := s.special(at, in, over, dt)
	if inner, all := s.opened(vs, over); r == nil && len(all) > len(over) {
		split(inner, all, true)
		r = s.special(at, in, all, dt)
	}
	if r == nil {
		split(vs, over, false)
	}
	// An axis that no factor has repeats the same term.
	count := int64(1)
	for i, a := range over {
		if !slices.ContainsFunc(in, func(f *Val) bool { return slices.Contains(f.Axes, a) }) {
			count *= sizes[i]
		}
	}
	if len(in) == 0 {
		out = append(out, &Val{Node: s.g.Int(count)})
	} else {
		if r == nil {
			r = s.contract(at, in, over, dt)
		}
		if count != 1 {
			out = append(out, &Val{Node: s.g.Int(count)})
		}
		out = append([]*Val{r}, out...)
	}
	if dt != "i64" {
		dt = s.mode.Accumulate
	}
	slices.SortStableFunc(out, byGuard)
	r = s.times(at, dt, out...)
	for _, d := range down {
		r = s.both(at, "divide", r, &Val{Node: s.g.Convert(d.Node, dt), Axes: d.Axes})
	}
	return s.restore(r, over, vs...)
}

// opened writes sum{u} (a *c b) as the sum over u and c of a * b, if a and b share u. It returns the factors and what to sum over.
func (s *scope) opened(vs []*Val, over []string) (out []*Val, all []string) {
	all = slices.Clone(over)
	for _, v := range vs {
		v = s.strip(v)
		if x := v.Node; x.Op == "convert" && graph.Float(x.In[0].DT) {
			v = s.strip(&Val{Node: x.In[0], Axes: v.Axes}) // a part of a larger operation is not kept, so nothing rounds it
		}
		if v.Node.Op != "dot" || disjoint(v.Axes[:v.Node.Ax[0]], over) {
			out = append(out, v)
			continue
		}
		batchA, batchB, overA, overB := v.Node.DotAxes()
		shared, free := slices.Clone(v.Axes[:len(batchA)]), v.Axes[len(batchA):]
		for range overA {
			all = append(all, fmt.Sprintf("product#%d", len(all)))
			shared = append(shared, all[len(all)-1])
		}
		for i, at := range [][]int{slices.Concat(batchA, overA), slices.Concat(batchB, overB)} {
			x := &Val{Node: v.Node.In[i]}
			for j := range x.Node.Dims {
				if k := slices.Index(at, j); k >= 0 {
					x.Axes = append(x.Axes, shared[k])
				} else {
					x.Axes, free = append(x.Axes, free[0]), free[1:]
				}
			}
			out = append(out, x)
		}
	}
	return out, all
}

// restore repeats r along the axes that only broadcasts in vs had, since strip drops them.
func (s *scope) restore(r *Val, over []string, vs ...*Val) *Val {
	axes, dims := slices.Clone(r.Axes), slices.Clone(r.Node.Dims)
	for _, v := range vs {
		for i, a := range v.Axes {
			if !slices.Contains(over, a) && !slices.Contains(axes, a) {
				axes, dims = append(axes, a), append(dims, v.Node.Dims[i])
			}
		}
	}
	return &Val{Node: s.arrange(r, axes, dims), Axes: axes}
}

func guarded(v *Val) int {
	if v.guard {
		return 1
	}
	return 0
}

// special finds sums that are a scatter or a convolution.
func (s *scope) special(at syntax.Pos, fs []*Val, over []string, dt string) *Val {
	if r := s.scatter(at, "add", fs, over, dt); r != nil {
		return r
	}
	return s.convolve(at, fs, over, dt)
}

func (s *scope) contract(at syntax.Pos, fs []*Val, over []string, dt string) *Val {
	// Multiply small factors, such as masks, into larger ones first.
	fs = slices.Clone(fs)
	for len(fs) > 2 {
		slices.SortStableFunc(fs, func(a, b *Val) int { return len(a.Axes) - len(b.Axes) })
		merged := false
		for i, f := range fs {
			if j := slices.IndexFunc(fs[i+1:], func(o *Val) bool { return subset(f.Axes, o.Axes) }); j >= 0 {
				j += i + 1
				fs[j] = s.times(at, dt, fs[j], f)
				fs = slices.Delete(fs, i, i+1)
				merged = true
				break
			}
		}
		if !merged {
			var rest []string
			for _, a := range over {
				if !slices.ContainsFunc(fs[2:], func(f *Val) bool { return slices.Contains(f.Axes, a) }) {
					rest = append(rest, a)
				}
			}
			fs = append([]*Val{s.dot(at, fs[0], fs[1], rest, dt)}, fs[2:]...)
		}
	}
	if len(fs) == 2 {
		// The axes of the first factor lead the result. If they are those of the weights, the data has to be transposed.
		if len(fs[0].Axes) < len(fs[1].Axes) && !subset(fs[0].Axes, fs[1].Axes) {
			slices.Reverse(fs)
		}
		return s.dot(at, fs[0], fs[1], over, dt)
	}
	return s.reduce("add", fs[0], over, dt)
}

func (s *scope) reduce(op string, v *Val, over []string, dt string) *Val {
	if graph.Float(dt) && op == "add" {
		dt = s.mode.Accumulate
	}
	var ax []int
	var axes []string
	for i, a := range v.Axes {
		if slices.Contains(over, a) {
			ax = append(ax, i)
		} else {
			axes = append(axes, a)
		}
	}
	x := v.Node
	if graph.Float(x.DT) {
		x = s.g.Convert(x, s.mode.Compute)
	}
	return &Val{Node: s.g.Reduce(op, s.g.Convert(x, dt), ax), Axes: axes}
}

// alone adds up x over the axes that nothing else has.
func (s *scope) alone(x *Val, others, over []string, dt string) *Val {
	var own []string
	for _, a := range over {
		if slices.Contains(x.Axes, a) && !slices.Contains(others, a) {
			own = append(own, a)
		}
	}
	if len(own) == 0 {
		return x
	}
	return s.reduce("add", x, own, dt)
}

func (s *scope) dot(at syntax.Pos, a, b *Val, over []string, dt string) *Val {
	s.join(at, a, b)
	a, b = s.alone(a, b.Axes, over, dt), s.alone(b, a.Axes, over, dt)
	var batchA, batchB, overA, overB []int
	var axes []string
	for i, n := range a.Axes {
		if j := slices.Index(b.Axes, n); j >= 0 && slices.Contains(over, n) {
			overA, overB = append(overA, i), append(overB, j)
		} else if j >= 0 {
			batchA, batchB = append(batchA, i), append(batchB, j)
			axes = append(axes, n)
		}
	}
	if len(overA) == 0 {
		return s.times(at, dt, a, b)
	}
	for _, v := range [][]string{a.Axes, b.Axes} {
		for _, n := range v {
			if !slices.Contains(a.Axes, n) || !slices.Contains(b.Axes, n) {
				axes = append(axes, n)
			}
		}
	}
	most := int64(1)
	for _, i := range overA {
		most *= a.Node.Dims[i]
	}
	if a.Node.DT == "i1" && b.Node.DT == "i1" && dt == "i64" && most <= 1<<24 {
		// XLA is slow at integer matrix products, and f32 counts up to here exactly.
		n := s.g.Dot(s.g.Convert(a.Node, "f32"), s.g.Convert(b.Node, "f32"), batchA, batchB, overA, overB, "f32", "")
		return &Val{Node: s.g.Convert(n, dt), Axes: axes}
	}
	x, y := s.g.Convert(a.Node, dt), s.g.Convert(b.Node, dt)
	if dt != "i64" {
		// StableHLO adds up products of bf16 in f32. Other mixtures widen first.
		if to := s.mode.Accumulate; !(dt == "bf16" && to == "f32") {
			x, y = s.g.Convert(x, to), s.g.Convert(y, to)
		}
		dt = s.mode.Accumulate
	}
	return &Val{Node: s.g.Dot(x, y, batchA, batchB, overA, overB, dt, s.mode.Coarse), Axes: axes}
}

// terms splits an integer into what it adds and what it subtracts.
func (c *Compiler) terms(v *Val, minus bool) (more, less []*Val) {
	v = c.strip(v)
	n := v.Node
	if n.Op == "add" || n.Op == "subtract" {
		a, b := c.terms(&Val{Node: n.In[0], Axes: v.Axes}, minus)
		d, e := c.terms(&Val{Node: n.In[1], Axes: v.Axes}, minus != (n.Op == "subtract"))
		return append(a, d...), append(b, e...)
	}
	if minus {
		return nil, []*Val{v}
	}
	return []*Val{v}, nil
}

// solve turns a condition such as at - 1 == v into the position along v where
// it holds. v is an index that is not summed over.
func (s *scope) solve(at syntax.Pos, m *Val, over []string) (line, pos *Val) {
	if m.Node.Op != "compare" || m.Node.S != "EQ" || m.Node.In[0].DT != "i64" {
		return nil, nil
	}
	more, less := s.terms(&Val{Node: m.Node.In[0], Axes: m.Axes}, false)
	a, b := s.terms(&Val{Node: m.Node.In[1], Axes: m.Axes}, true)
	more, less = append(more, a...), append(less, b...)
	for range 2 {
		for i, line := range more {
			rest := slices.Delete(slices.Clone(more), i, i+1)
			if line.Node.Op != "iota" || !disjoint(line.Axes, over) ||
				slices.ContainsFunc(slices.Concat(rest, less), func(o *Val) bool { return !disjoint(line.Axes, o.Axes) }) {
				continue
			}
			pos := &Val{Node: s.g.Int(0)}
			for _, x := range less {
				pos = s.both(at, "add", pos, x)
			}
			for _, x := range rest {
				pos = s.both(at, "subtract", pos, x)
			}
			return line, s.strip(pos)
		}
		more, less = less, more
	}
	return nil, nil
}

// best is the largest or smallest x among the entries where m holds, one per
// v if m has a part such as at == v. Otherwise it returns nil.
func (s *scope) best(at syntax.Pos, op string, m, x *Val, over []string, dt string) *Val {
	parts := s.guards(m)
	for i, p := range parts {
		if line, _ := s.solve(at, p, over); line == nil {
			continue
		}
		y := s.strip(x)
		for j, o := range parts {
			if i != j {
				y = s.where(at, o, y, graph.Start(op, y.Node.DT))
			}
		}
		if r := s.scatter(at, op, []*Val{p, y}, over, dt); r != nil {
			return s.restore(r, over, m, x)
		}
	}
	return nil
}

// scatter turns a sum of x * (at == v) into updates of position `at` along v.
func (s *scope) scatter(at syntax.Pos, op string, fs []*Val, over []string, dt string) *Val {
	for i, f := range fs {
		line, idx := s.solve(at, f, over)
		if line == nil {
			continue
		}
		target := line.Axes[0]
		others := slices.Delete(slices.Clone(fs), i, i+1)
		if slices.ContainsFunc(others, func(o *Val) bool { return slices.Contains(o.Axes, target) }) {
			continue
		}
		var batch, free, rest []string
		for _, a := range idx.Axes {
			if slices.Contains(over, a) {
				free = append(free, a)
			} else {
				batch = append(batch, a)
			}
		}
		for _, a := range over {
			if !slices.Contains(free, a) {
				rest = append(rest, a)
			}
		}
		val := &Val{Node: s.g.Const(1, dt)}
		slices.SortStableFunc(others, byGuard)
		if len(others) > 0 && others[0].guard {
			others = slices.Insert(others, 0, val)
		}
		if len(others) > 0 {
			if g := slices.IndexFunc(others, func(o *Val) bool { return o.guard }); g > 0 && len(rest) > 0 && op == "add" {
				others = []*Val{s.times(at, dt, others...)}
			}
			if len(rest) > 0 && op == "add" && slices.ContainsFunc(others, func(o *Val) bool {
				return slices.ContainsFunc(rest, func(a string) bool { return slices.Contains(o.Axes, a) })
			}) {
				val = s.contract(at, others, rest, dt)
			} else {
				val = s.times(at, dt, others...)
			}
		}
		if graph.Float(dt) && op == "add" {
			dt = s.mode.Accumulate
			val = &Val{Node: s.g.Convert(val.Node, dt), Axes: val.Axes}
		}
		lead := slices.Concat(batch, free)
		var dims []int64
		for _, a := range lead {
			dims = append(dims, idx.dim(a))
		}
		ids := s.arrange(idx, lead, dims)
		val = s.order(val, lead, dims)
		window := val.Axes[len(lead):]
		shape := slices.Concat(dims[:len(batch)], line.Node.Dims, val.Node.Dims[len(lead):])
		zero := s.g.Fill(graph.Start(op, dt), shape, dt)
		return &Val{Node: s.g.Scatter(op, zero, []*graph.Node{ids}, val.Node, len(batch)), Axes: slices.Concat(batch, []string{target}, window)}
	}
	return nil
}

// convolve finds a weighted sum over sliding windows, such as
// sum{u c} (0 ≤ p + u - r < x.p) * w * x[p = p + u - r]. The factors that
// depend on p form a signal, however they are written, and the others a kernel.
func (s *scope) convolve(at syntax.Pos, fs []*Val, over []string, dt string) *Val {
	if !graph.Float(dt) {
		return nil
	}
	fs = slices.Clone(fs)
	for i, f := range fs {
		fs[i] = &Val{Node: f.Node, Axes: f.Axes, guard: f.Node.DT == "i1"}
	}
	slices.SortStableFunc(fs, byGuard)
	var places, windows []string
	for _, f := range fs {
		if places, windows = sliding(f, over); places != nil {
			break
		}
	}
	if places == nil {
		return nil
	}
	var signal, kernels []*Val
	for _, f := range fs {
		if disjoint(f.Axes, places) {
			kernels = append(kernels, f)
		} else {
			signal = append(signal, f)
		}
	}
	// A kernel may be a product of several. Each filters on its own if they share no axes.
	slices.SortStableFunc(kernels, func(a, b *Val) int { return len(b.Axes) - len(a.Axes) })
	for i := len(kernels) - 1; i > 0; i-- {
		if j := slices.IndexFunc(kernels[:i], func(o *Val) bool { return subset(kernels[i].Axes, o.Axes) }); j >= 0 {
			pair := []*Val{kernels[j], kernels[i]}
			slices.SortStableFunc(pair, byGuard)
			kernels[j] = s.times(at, dt, pair...)
			kernels = slices.Delete(kernels, i, i+1)
		}
	}
	if len(kernels) == 0 {
		return nil
	}
	x := s.strip(s.times(at, dt, signal...))
	if places, windows = sliding(x, over); places == nil {
		return nil
	}
	steps := graph.Reads(x.Node)
	k, free := len(steps), x.Axes[:len(steps[0])]
	if len(kernels) > 1 {
		var all []string
		for _, f := range kernels {
			all = append(all, f.Axes...)
		}
		if slices.Sort(all); !slices.Equal(all, slices.Sorted(slices.Values(moving(windows)))) {
			return nil
		}
	} else if !subset(moving(windows), kernels[0].Axes) {
		return nil
	}
	kernels[0] = s.alone(kernels[0], x.Axes, over, dt)
	w := kernels[0]
	sig := s.g.Signal(x.Node, steps)
	if sig == nil {
		return nil
	}
	space, ax := make([]string, k), make([]int, k)
	for t := range space {
		space[t], ax[t] = "space#"+string(rune('0'+t)), t
	}
	sig, lo, hi := s.g.Unpad(sig, ax)
	y := s.alone(&Val{Node: sig, Axes: slices.Concat(space, x.Axes[len(free):])}, w.Axes, over, dt)
	// Axes only in the signal are batches, and those only in the kernel are results.
	var batch, in, out []string
	for _, a := range y.Axes[k:] {
		switch shared := slices.Contains(w.Axes, a); {
		case !shared:
			batch = append(batch, a)
		case slices.Contains(over, a):
			in = append(in, a)
		default:
			return nil
		}
	}
	for _, a := range w.Axes {
		if !slices.Contains(windows, a) && !slices.Contains(in, a) {
			out = append(out, a)
		}
	}
	lens := func(v *Val, axes []string) (dims []int64, all int64) {
		all = 1
		for _, a := range axes {
			dims = append(dims, v.dim(a))
			all *= v.dim(a)
		}
		return
	}
	batchDims, batchAll := lens(x, batch)
	inDims, inAll := lens(x, in)
	outDims, outAll := lens(w, out)
	sum := s.mode.Accumulate
	operand := func(n *graph.Node) *graph.Node {
		if n = s.g.Convert(n, dt); dt == "bf16" && sum == "f32" {
			return n // as for products
		}
		return s.g.Convert(n, sum)
	}
	size := y.Node.Dims[:k]
	n := s.arrange(y, slices.Concat(batch, space, in), slices.Concat(batchDims, size, inDims))
	n = s.g.Reshape(n, slices.Concat([]int64{batchAll}, size, []int64{inAll}))
	step := func(t int, a string) int64 { return steps[t][slices.Index(free, a)] }
	for i, w := range kernels {
		one := graph.Conv{DilA: slices.Repeat([]int64{1}, k), Stride: slices.Repeat([]int64{1}, k), DilB: slices.Repeat([]int64{1}, k), Lo: make([]int64, k), Hi: make([]int64, k)}
		shape := slices.Repeat([]int64{1}, k)
		var own []string
		var turned []int
		for t, a := range windows {
			slides := slices.Contains(w.Axes, a)
			if slides || a == "" && i == 0 {
				one.Stride[t], one.Lo[t], one.Hi[t] = abs(step(t, places[t])), lo[t], hi[t]
			}
			if slides {
				own, shape[t], one.DilB[t] = append(own, a), w.dim(a), abs(step(t, a))
				if step(t, a) < 0 {
					turned = append(turned, t)
				}
			}
		}
		ownDims, _ := lens(w, own)
		kernel := s.arrange(w, slices.Concat(own, in, out), slices.Concat(ownDims, inDims, outDims))
		kernel = s.g.Reshape(operand(kernel), slices.Concat(shape, []int64{inAll, outAll}))
		n = s.g.Convolve(operand(n), s.g.Reverse(kernel, turned), one, sum, s.mode.Coarse)
	}
	var turned []int
	for t, a := range places {
		if step(t, a) < 0 {
			turned = append(turned, t+1)
		}
	}
	n = s.g.Reverse(n, turned)
	n = s.g.Reshape(n, slices.Concat(batchDims, n.Dims[1:k+1], outDims))
	return &Val{Node: n, Axes: slices.Concat(batch, places, out)}
}

// sliding names the place that moves each position read by x, and the window
// that moves it too or "". It returns nil if this is not a sliding window.
func sliding(x *Val, over []string) (places, windows []string) {
	for t, k := range graph.Reads(x.Node) {
		places, windows = append(places, ""), append(windows, "")
		for i, v := range k {
			kind := &places[t]
			if slices.Contains(over, x.Axes[i]) {
				kind = &windows[t]
			}
			if v != 0 && *kind != "" {
				return nil, nil
			} else if v != 0 {
				*kind = x.Axes[i]
			}
		}
	}
	if slices.Contains(places, "") || len(moving(windows)) == 0 {
		return nil, nil
	}
	return places, windows
}

func moving(windows []string) []string {
	return slices.DeleteFunc(slices.Clone(windows), func(a string) bool { return a == "" })
}

func byGuard(a, b *Val) int { return guarded(a) - guarded(b) }

func abs(x int64) int64 { return max(x, -x) }

func disjoint(a, b []string) bool {
	return !slices.ContainsFunc(a, func(x string) bool { return slices.Contains(b, x) })
}
