package compile

import (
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
		axes, dims := s.join(at, out, v)
		a, b := s.arrange(out, axes, dims), s.arrange(v, axes, dims)
		if v.guard {
			out = &Val{Node: s.g.Select(b, a, s.g.Fill(0, dims, dt)), Axes: axes}
		} else {
			out = &Val{Node: s.g.Bin("multiply", a, s.g.Convert(b, dt)), Axes: axes}
		}
	}
	return out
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
	split := func(guards bool) {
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
	split(true)
	r := s.special(at, in, over, dt)
	if r == nil {
		split(false)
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
	slices.SortStableFunc(out, func(a, b *Val) int { return guarded(a) - guarded(b) })
	r = s.times(at, dt, out...)
	for _, d := range down {
		axes, dims := s.join(at, r, d)
		r = &Val{Node: s.g.Bin("divide", s.arrange(r, axes, dims), s.g.Convert(s.arrange(d, axes, dims), dt)), Axes: axes}
	}
	return r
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
	return s.convolve(fs, over, dt)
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

func (s *scope) dot(at syntax.Pos, a, b *Val, over []string, dt string) *Val {
	s.join(at, a, b)
	only := func(x, y *Val) *Val {
		var own []string
		for _, o := range over {
			if slices.Contains(x.Axes, o) && !slices.Contains(y.Axes, o) {
				own = append(own, o)
			}
		}
		if len(own) == 0 {
			return x
		}
		return s.reduce("add", x, own, dt)
	}
	a, b = only(a, b), only(b, a)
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
	x, y := s.g.Convert(a.Node, dt), s.g.Convert(b.Node, dt)
	if dt != "i64" {
		// StableHLO adds up products of bf16 in f32. Other mixtures widen first.
		if to := s.mode.Accumulate; !(dt == "bf16" && to == "f32") {
			x, y = s.g.Convert(x, to), s.g.Convert(y, to)
		}
		dt = s.mode.Accumulate
	}
	return &Val{Node: s.g.Dot(x, y, batchA, batchB, overA, overB, dt), Axes: axes}
}

// scatter turns a sum of x * (at == v) into updates of position `at` along v.
func (s *scope) scatter(at syntax.Pos, op string, fs []*Val, over []string, dt string) *Val {
	for i, f := range fs {
		if f.Node.Op != "compare" || f.Node.S != "EQ" || f.Node.In[0].DT != "i64" {
			continue
		}
		for side := range 2 {
			line := s.strip(&Val{Node: f.Node.In[side], Axes: f.Axes})
			idx := s.strip(&Val{Node: f.Node.In[1-side], Axes: f.Axes})
			if line.Node.Op != "iota" || slices.Contains(over, line.Axes[0]) || slices.Contains(idx.Axes, line.Axes[0]) {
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
			slices.SortStableFunc(others, func(a, b *Val) int { return guarded(a) - guarded(b) })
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
	}
	return nil
}

// convolve recognizes a weighted sum over sliding windows, such as
// sum{u c} (0 ≤ p + u - r < |p|) * w * x[p = p + u - r].
func (s *scope) convolve(fs []*Val, over []string, dt string) *Val {
	at := slices.IndexFunc(fs, func(f *Val) bool { return f.Node.Op == "gather" && f.Node.Ax[0] == 0 })
	if at < 0 || !graph.Float(dt) {
		return nil
	}
	x := fs[at]
	k := x.Node.Ax[1]
	free := x.Axes[:len(x.Node.In[1].Dims)]
	rest := x.Axes[len(free):]
	src := s.g.Transpose(x.Node.In[0], x.Node.Ax[2:])
	conv := graph.Conv{}
	var places, windows []string
	var sizes []int64
	idx := make([]*Val, k)
	for t := range k {
		n := x.Node.In[1+t]
		coef, c, ok := n.Affine()
		if !ok {
			return nil
		}
		place, window := -1, -1
		for i, v := range coef {
			switch {
			case v == 0:
			case v > 0 && slices.Contains(over, free[i]) && window < 0:
				window = i
			case v > 0 && !slices.Contains(over, free[i]) && place < 0:
				place = i
			default:
				return nil
			}
		}
		if place < 0 || window < 0 {
			return nil
		}
		places, windows = append(places, free[place]), append(windows, free[window])
		sizes = append(sizes, n.Dims[window])
		stride, gap := coef[place], coef[window]
		conv.Stride, conv.DilA, conv.DilB = append(conv.Stride, stride), append(conv.DilA, 1), append(conv.DilB, gap)
		conv.Lo = append(conv.Lo, -c)
		conv.Hi = append(conv.Hi, stride*(n.Dims[place]-1)+gap*(n.Dims[window]-1)+1-src.Dims[t]+c)
		idx[t] = s.strip(&Val{Node: n, Axes: free})
	}
	if len(slices.Compact(slices.Sorted(slices.Values(slices.Concat(places, windows))))) != len(free) || len(free) != 2*k {
		return nil
	}
	// Positions outside x must be masked to zero.
	low, high := make([]bool, k), make([]bool, k)
	for t := range k {
		lo, hi, _ := idx[t].Node.Range()
		low[t], high[t] = lo >= 0, hi < src.Dims[t]
	}
	var kernels []*Val
	for i, f := range fs {
		switch {
		case i == at:
		case f.Node.DT == "i1" && subset(f.Axes, free):
			if !s.inside(f, idx, src.Dims, low, high) {
				return nil
			}
		default:
			kernels = append(kernels, f)
		}
	}
	if len(kernels) == 0 || slices.Contains(low, false) || slices.Contains(high, false) {
		return nil
	}
	w := kernels[0]
	if len(kernels) > 1 {
		// A product of kernels, each over its own windows, filters one after the other.
		var all []string
		for _, f := range kernels {
			all = append(all, f.Axes...)
		}
		if slices.Sort(all); !slices.Equal(all, slices.Sorted(slices.Values(windows))) || !disjoint(over, rest) {
			return nil
		}
	} else if !subset(windows, w.Axes) {
		return nil
	}
	var batch, in, out []string
	for _, a := range rest {
		switch {
		case slices.Contains(over, a) && slices.Contains(w.Axes, a):
			in = append(in, a)
		case slices.Contains(over, a) || slices.Contains(w.Axes, a):
			return nil
		default:
			batch = append(batch, a)
		}
	}
	for _, a := range w.Axes {
		switch {
		case slices.Contains(windows, a) || slices.Contains(in, a):
		case slices.Contains(over, a) || slices.Contains(places, a):
			return nil
		default:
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
	space := make([]string, k)
	for t := range space {
		space[t] = "space#" + string(rune('0'+t))
	}
	a := &Val{Node: src, Axes: slices.Concat(space, rest)}
	batchDims, batchAll := lens(x, batch)
	inDims, inAll := lens(x, in)
	outDims, outAll := lens(w, out)
	wide := func(n *graph.Node) *graph.Node {
		return s.g.Convert(s.g.Convert(n, dt), s.mode.Accumulate)
	}
	y := s.arrange(a, slices.Concat(batch, space, in), slices.Concat(batchDims, src.Dims[:k], inDims))
	y = s.g.Reshape(wide(y), slices.Concat([]int64{batchAll}, src.Dims[:k], []int64{inAll}))
	for _, w := range kernels {
		one, shape := conv, slices.Clone(sizes)
		one.Stride, one.DilB, one.Lo, one.Hi = slices.Clone(conv.Stride), slices.Clone(conv.DilB), slices.Clone(conv.Lo), slices.Clone(conv.Hi)
		var own []string
		for t, a := range windows {
			if slices.Contains(w.Axes, a) {
				own = append(own, a)
			} else {
				shape[t], one.Stride[t], one.DilB[t], one.Lo[t], one.Hi[t] = 1, 1, 1, 0, 0
			}
		}
		ownDims, _ := lens(w, own)
		kernel := s.arrange(w, slices.Concat(own, in, out), slices.Concat(ownDims, inDims, outDims))
		y = s.g.Convolve(y, s.g.Reshape(wide(kernel), slices.Concat(shape, []int64{inAll, outAll})), one)
	}
	y = s.g.Reshape(y, slices.Concat(batchDims, y.Dims[1:k+1], outDims))
	return &Val{Node: y, Axes: slices.Concat(batch, places, out)}
}

func disjoint(a, b []string) bool {
	return !slices.ContainsFunc(a, func(x string) bool { return slices.Contains(b, x) })
}

// inside accepts a mask made only of bounds checks on the window positions.
func (s *scope) inside(mask *Val, idx []*Val, dims []int64, low, high []bool) bool {
	mask = s.strip(mask)
	n := mask.Node
	if n.Op == "and" {
		return s.inside(&Val{Node: n.In[0], Axes: mask.Axes}, idx, dims, low, high) &&
			s.inside(&Val{Node: n.In[1], Axes: mask.Axes}, idx, dims, low, high)
	}
	if n.Op != "compare" {
		return false
	}
	a, b, dir := n.In[0], n.In[1], n.S
	if _, ok := a.Value(); ok {
		a, b, dir = b, a, map[string]string{"LT": "GT", "LE": "GE", "GT": "LT", "GE": "LE"}[dir]
	}
	v, ok := b.Value()
	if !ok {
		return false
	}
	p := s.strip(&Val{Node: a, Axes: mask.Axes})
	for t := range idx {
		if p.Node != idx[t].Node || !slices.Equal(p.Axes, idx[t].Axes) {
			continue
		}
		switch {
		case dir == "GE" && v == 0 || dir == "GT" && v == -1:
			low[t] = true
			return true
		case dir == "LT" && int64(v) == dims[t] || dir == "LE" && int64(v) == dims[t]-1:
			high[t] = true
			return true
		}
	}
	return false
}
