package graph

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
)

// Type spells a tensor type such as tensor<2x3xf32>.
func Type(dims []int64, dt string) string {
	var b strings.Builder
	b.WriteString("tensor<")
	for _, d := range dims {
		fmt.Fprintf(&b, "%dx", d)
	}
	return b.String() + dt + ">"
}

func (n *Node) typ() string { return Type(n.Dims, n.DT) }

func list[T any](xs []T) string {
	out := make([]string, len(xs))
	for i, x := range xs {
		out[i] = fmt.Sprint(x)
	}
	return strings.Join(out, ", ")
}

func literal(v float64, dt string) string {
	if math.IsInf(v, 0) || math.IsNaN(v) {
		switch dt {
		case "f64":
			return fmt.Sprintf("0x%016X", math.Float64bits(v))
		case "f32":
			return fmt.Sprintf("0x%08X", math.Float32bits(float32(v)))
		}
		return fmt.Sprintf("0x%04X", math.Float32bits(float32(v))>>16)
	}
	bits := 32
	if dt == "f64" {
		bits = 64
	} else {
		v = float64(float32(v))
	}
	text := strconv.FormatFloat(v, 'e', -1, bits)
	if !strings.Contains(text, ".") {
		text = strings.Replace(text, "e", ".0e", 1) // MLIR needs a decimal point
	}
	return text
}

type printer struct {
	b     strings.Builder
	names map[*Node]string
	isArg map[*Node]bool
	next  int
	pad   string
	users map[*Node][]*Node // nil stands for a result
	picks map[*Node][]*Node // selects by their single condition
	arm   map[*Node]bool    // what the branch being written computes
	gpu   bool
	top   *Block
	funcs map[string]func() string // what writes the functions that are called

	isFixed map[*Node]bool
	locs    map[string]int
	locList []string
}

// Module writes a function @main that returns outs.
func (g *Graph) Module(args, outs []*Node) string {
	return g.ModuleFromHalves(args, outs, nil)
}

func (g *Graph) printer() *printer {
	return &printer{names: map[*Node]string{}, isArg: map[*Node]bool{}, pad: "    ", users: map[*Node][]*Node{}, picks: map[*Node][]*Node{}, isFixed: map[*Node]bool{}, locs: map[string]int{}, gpu: g.GPU, top: g.top, funcs: map[string]func() string{}}
}

// Halves turns integers of 64 bits into twice as many of 32, along a new last axis.
func (g *Graph) Halves(x *Node) *Node {
	return g.intern(&Node{Op: "bitcast_convert", In: []*Node{x}, Dims: append(slices.Clone(x.Dims), 2), DT: "i32"})
}

// ModuleFromHalves writes @main, where some of the arguments arrive as Halves makes them.
func (g *Graph) ModuleFromHalves(args, outs []*Node, halves map[*Node]bool) string {
	p := g.printer()
	text := p.function("@main", args, outs, halves)
	for _, name := range slices.Sorted(maps.Keys(p.funcs)) {
		text += p.funcs[name]()
	}
	var tail strings.Builder
	for i, loc := range p.locList {
		fmt.Fprintf(&tail, "#loc%d = loc(%q)\n", i+1, loc)
	}
	return fmt.Sprintf("module @tensy {\n%s}\n%s", text, tail.String())
}

// function writes a function that returns outs.
func (p *printer) function(name string, args, outs []*Node, halves map[*Node]bool) string {
	var decls, types, names []string
	for i, a := range args {
		argName := fmt.Sprintf("%%arg%d", i)
		p.isArg[a] = true
		if halves[a] {
			two := Type(append(slices.Clone(a.Dims), 2), "i32")
			decls = append(decls, argName+": "+two)
			wide := p.fresh()
			p.line("%s = stablehlo.bitcast_convert %s : (%s) -> %s", wide, argName, two, a.typ())
			p.names[a] = wide
		} else {
			decls = append(decls, argName+": "+a.typ())
			p.names[a] = argName
		}
	}
	p.uses(p.top, outs)
	for _, n := range outs {
		p.need(n, p.top)
		types = append(types, n.typ())
		names = append(names, p.names[n])
	}
	if len(outs) > 0 {
		p.line("return %s : %s", strings.Join(names, ", "), strings.Join(types, ", "))
	} else {
		p.line("return")
	}
	return fmt.Sprintf("  func.func %s(%s) -> (%s) {\n%s  }\n", name, strings.Join(decls, ", "), strings.Join(types, ", "), p.b.String())
}

func (p *printer) loc(n *Node) string {
	if n == nil || n.Loc == "" {
		return ""
	}
	id, ok := p.locs[n.Loc]
	if !ok {
		p.locList = append(p.locList, n.Loc)
		id = len(p.locList)
		p.locs[n.Loc] = id
	}
	return fmt.Sprintf(" loc(#loc%d)", id)
}

func (p *printer) line(format string, args ...any) {
	p.b.WriteString(p.pad)
	fmt.Fprintf(&p.b, format, args...)
	p.b.WriteByte('\n')
}

func (p *printer) fresh() string {
	p.next++
	return "%" + strconv.Itoa(p.next)
}

// need writes n and everything it reads. Values of outer loops come first.
func (p *printer) need(n *Node, b *Block) {
	if p.names[n] != "" || n.when() != nil && p.branch(n, b) {
		return
	}
	for _, x := range n.In {
		p.need(x, b)
	}
	if n.Body != nil {
		for _, c := range n.Body.captures() {
			p.capture(c, b)
		}
	}
	p.write(n)
}

func (p *printer) capture(n *Node, b *Block) {
	if !p.cheap(n) {
		p.need(n, b)
		return
	}
	for _, x := range n.In {
		p.capture(x, b)
	}
}

var simple = map[string]bool{"const": true, "iota": true, "table": true, "broadcast": true, "add": true, "subtract": true, "multiply": true, "minimum": true,
	"maximum": true, "compare": true, "and": true, "or": true, "not": true, "reshape": true, "transpose": true}

// cheap values are repeats of a smaller value and integer arithmetic on
// positions. A loop would have to store them as arrays and could not see that
// its reads are consecutive. So each loop body and branch computes its own.
func (p *printer) cheap(n *Node) bool {
	if p.isArg[n] {
		return false
	}
	return n.Op == "broadcast" && size(n.In[0].Dims) < size(n.Dims) || p.fixed(n)
}

// fixed values are integers and conditions that depend on no input.
func (p *printer) fixed(n *Node) bool {
	known, ok := p.isFixed[n]
	if !ok {
		known = simple[n.Op] && !Float(n.DT) && !slices.ContainsFunc(n.In, func(x *Node) bool { return !p.fixed(x) })
		p.isFixed[n] = known
	}
	return known
}

// region writes the body of a loop or branch. Cheap values do not enter or leave it.
func (p *printer) region(write func()) {
	saved := map[*Node]string{}
	for n, name := range p.names {
		if p.cheap(n) {
			saved[n] = name
		}
	}
	maps.DeleteFunc(p.names, func(n *Node, _ string) bool { return p.cheap(n) })
	write()
	maps.DeleteFunc(p.names, func(n *Node, _ string) bool { return p.cheap(n) })
	maps.Copy(p.names, saved)
}

// uses finds the users of every node in a block and in the loops it runs.
func (p *printer) uses(b *Block, results []*Node) {
	var visit func(n, user *Node)
	visit = func(n, user *Node) {
		if n.Blk != b {
			return // the loop around this block uses it
		}
		first := p.users[n] == nil
		p.users[n] = append(p.users[n], user)
		if !first || p.isArg[n] {
			return
		}
		for _, x := range n.In {
			visit(x, n)
		}
		if c := n.when(); c != nil {
			p.picks[c] = append(p.picks[c], n)
		}
		if n.Body != nil {
			for _, c := range n.Body.captures() {
				visit(c, n)
			}
			p.uses(n.Body, n.Body.Results)
		}
	}
	for _, n := range results {
		visit(n, nil)
	}
}

// when is the condition of a select that takes one side as a whole.
func (n *Node) when() *Node {
	if n.Op != "select" {
		return nil
	}
	c := n.In[0]
	if c.Op == "broadcast" {
		c = c.In[0]
	}
	if len(c.Dims) > 0 {
		return nil
	}
	return c
}

// only lists what is computed for one side of some selects and nothing else.
func (p *printer) only(picks []*Node, side int) map[*Node]bool {
	reached := map[*Node]bool{}
	var visit func(n *Node)
	visit = func(n *Node) {
		if n.Blk != picks[0].Blk || reached[n] || p.names[n] != "" {
			return
		}
		reached[n] = true
		for _, x := range n.In {
			visit(x)
		}
		if n.Body != nil {
			for _, c := range n.Body.captures() {
				visit(c)
			}
		}
	}
	for _, n := range picks {
		visit(n.In[side])
	}
	out := map[*Node]bool{}
	for _, n := range slices.SortedFunc(maps.Keys(reached), func(a, b *Node) int { return b.id - a.id }) {
		out[n] = !slices.ContainsFunc(p.users[n], func(u *Node) bool {
			return u == nil || !out[u] && !(slices.Contains(picks, u) && u.In[side] == n && u.In[0] != n && u.In[3-side] != n)
		})
	}
	return out
}

var costly = map[string]bool{"dot": true, "attention": true, "attention_back": true, "conv": true, "while": true, "scatter": true, "reduce": true, "window": true, "sort": true}

// apart keeps the selects that read no other of these selects.
func apart(picks []*Node) []*Node {
	blk, reads := picks[0].Blk, map[*Node]bool{}
	var visit func(n *Node) bool
	visit = func(n *Node) bool {
		if v, ok := reads[n]; ok || n.Blk != blk {
			return v
		}
		from := n.In
		if n.Body != nil {
			from = slices.Concat(from, n.Body.captures())
		}
		found := false
		for _, x := range from {
			found = visit(x) || slices.Contains(picks, x) || found
		}
		reads[n] = found
		return found
	}
	return slices.DeleteFunc(slices.Clone(picks), visit)
}

// branch writes the selects that share n's condition as one stablehlo.if when
// that skips real work. It reports whether it did.
func (p *printer) branch(n *Node, b *Block) bool {
	picks := slices.DeleteFunc(slices.Clone(p.picks[n.when()]), func(m *Node) bool {
		return m.Blk != n.Blk || p.names[m] != "" || p.arm[m] != p.arm[n]
	})
	if picks = apart(picks); !slices.Contains(picks, n) {
		if p.branch(picks[0], b) {
			return p.branch(n, b)
		}
		picks = []*Node{n}
	}
	p.need(n.when(), b) // first, since it can write other branches, and with them what their sides need
	arms := []map[*Node]bool{p.only(picks, 1), p.only(picks, 2)}
	work := false
	for _, arm := range arms {
		for m, own := range arm {
			work = work || own && costly[m.Op]
		}
	}
	if !work {
		return false
	}
	for side, arm := range arms {
		for _, m := range picks {
			if !arm[m.In[side+1]] {
				p.need(m.In[side+1], b)
			}
		}
		for _, m := range slices.SortedFunc(maps.Keys(arm), func(a, b *Node) int { return a.id - b.id }) {
			if !arm[m] {
				p.need(m, b)
			}
		}
	}
	out, types, saved, outer := p.fresh(), []string{}, p.pad, p.arm
	head := fmt.Sprintf(`%s:%d = "stablehlo.if"(%s) ({`, out, len(picks), p.names[n.when()])
	for side, arm := range arms {
		p.line("%s", head)
		p.pad, p.arm = saved+"  ", arm
		var results []string
		types = nil
		p.region(func() {
			for _, m := range picks {
				p.need(m.In[side+1], b)
				results, types = append(results, p.names[m.In[side+1]]), append(types, m.typ())
			}
		})
		p.line("stablehlo.return %s : %s", strings.Join(results, ", "), strings.Join(types, ", "))
		p.pad, p.arm, head = saved, outer, "}, {"
	}
	p.line("}) : (tensor<i1>) -> (%s)%s", strings.Join(types, ", "), p.loc(picks[0]))
	for i, m := range picks {
		p.names[m] = fmt.Sprintf("%s#%d", out, i)
	}
	return true
}

func (p *printer) write(n *Node) {
	in := func(i int) string { return p.names[n.In[i]] }
	if n.Op == "id" || n.Op == "stop" {
		p.names[n] = in(0)
		return
	}
	if n.Op == "get" {
		i := n.I
		if n.In[0].Op == "while" {
			i++ // behind the counter
		}
		p.names[n] = fmt.Sprintf("%s#%d", in(0), i)
		return
	}
	out := p.fresh()
	p.names[n] = out
	put := func(format string, args ...any) {
		p.line("%s = "+format+"%s", append(append([]any{out}, args...), p.loc(n))...)
	}
	switch n.Op {
	case "const":
		text := strconv.FormatInt(n.I, 10)
		if n.DT == "i1" {
			text = strconv.FormatBool(n.I != 0)
		} else if Float(n.DT) {
			text = literal(n.F, n.DT)
		}
		put("stablehlo.constant dense<%s> : %s", text, n.typ())
	case "iota":
		put("stablehlo.iota dim = 0 : %s", n.typ())
	case "table":
		put("stablehlo.constant dense<[%s]> : %s", list(n.N), n.typ())
	case "convert", "reshape", "bitcast_convert":
		put("stablehlo.%s %s : (%s) -> %s", n.Op, in(0), n.In[0].typ(), n.typ())
	case "erf":
		put("chlo.erf %s : %s -> %s", in(0), n.typ(), n.typ())
	case "compare":
		kind := "FLOAT"
		if x := n.In[0].DT; x == "i64" {
			kind = "SIGNED"
		} else if x == "i1" {
			kind = "UNSIGNED"
		}
		t := n.In[0].typ()
		put("stablehlo.compare %s, %s, %s, %s : (%s, %s) -> %s", n.S, in(0), in(1), kind, t, t, n.typ())
	case "select":
		put("stablehlo.select %s, %s, %s : %s, %s", in(0), in(1), in(2), n.In[0].typ(), n.typ())
	case "broadcast":
		put("stablehlo.broadcast_in_dim %s, dims = [%s] : (%s) -> %s", in(0), list(n.Ax), n.In[0].typ(), n.typ())
	case "transpose":
		put("stablehlo.transpose %s, dims = [%s] : (%s) -> %s", in(0), list(n.Ax), n.In[0].typ(), n.typ())
	case "optimization_barrier":
		put("stablehlo.optimization_barrier %s : %s", in(0), n.typ())
	case "reverse":
		put("stablehlo.reverse %s, dims = [%s] : %s", in(0), list(n.Ax), n.typ())
	case "slice":
		parts := make([]string, len(n.Dims))
		for i := range parts {
			parts[i] = fmt.Sprintf("%d:%d:%d", n.N[3*i], n.N[3*i+1], n.N[3*i+2])
		}
		put("stablehlo.slice %s [%s] : (%s) -> %s", in(0), strings.Join(parts, ", "), n.In[0].typ(), n.typ())
	case "pad":
		var lo, hi, gap []int64
		for i := range n.Dims {
			lo, hi, gap = append(lo, n.N[3*i]), append(hi, n.N[3*i+1]), append(gap, n.N[3*i+2])
		}
		put("stablehlo.pad %s, %s, low = [%s], high = [%s], interior = [%s] : (%s, %s) -> %s",
			in(0), in(1), list(lo), list(hi), list(gap), n.In[0].typ(), n.In[1].typ(), n.typ())
	case "concatenate":
		names, types := make([]string, len(n.In)), make([]string, len(n.In))
		for i, x := range n.In {
			names[i], types[i] = in(i), x.typ()
		}
		put("stablehlo.concatenate %s, dim = %d : (%s) -> %s", strings.Join(names, ", "), n.Ax[0], strings.Join(types, ", "), n.typ())
	case "reduce":
		init := p.constant(Start(n.S, n.DT), n.DT)
		put("stablehlo.reduce(%s init: %s) applies stablehlo.%s across dimensions = [%s] : (%s, %s) -> %s",
			in(0), init, n.S, list(n.Ax), n.In[0].typ(), Type(nil, n.DT), n.typ())
	case "window":
		k, a, s := len(n.Dims), n.Ax[0], Type(nil, n.DT)
		along := func(v int64) string {
			out := slices.Repeat([]int64{1}, k)
			out[a] = v
			return list(out)
		}
		pads := slices.Repeat([]string{"[0, 0]"}, k)
		pads[a] = fmt.Sprintf("[%d, %d]", n.N[3], n.N[4])
		p.line(`%s = "stablehlo.reduce_window"(%s, %s) ({`, out, in(0), p.constant(Start(n.S, n.DT), n.DT))
		p.line("^bb0(%%a: %s, %%b: %s):", s, s)
		p.line("  %%c = stablehlo.%s %%a, %%b : %s", n.S, s)
		p.line("  stablehlo.return %%c : %s", s)
		p.line("}) {window_dimensions = array<i64: %s>, window_strides = array<i64: %s>, window_dilations = array<i64: %s>, padding = dense<[%s]> : tensor<%dx2xi64>} : (%s, %s) -> %s%s",
			along(n.N[0]), along(n.N[1]), along(n.N[2]), strings.Join(pads, ", "), k, n.In[0].typ(), s, n.typ(), p.loc(n))
	case "dot":
		batchA, batchB, overA, overB := n.dotAxes()
		batch := ""
		if len(batchA) > 0 {
			batch = fmt.Sprintf("batching_dims = [%s] x [%s], ", list(batchA), list(batchB))
		}
		exact := ""
		if n.exact() {
			exact = ", precision = [HIGHEST, HIGHEST]"
		}
		a, b, typA, typB := in(0), in(1), n.In[0].typ(), n.In[1].typ()
		if !p.gpu { // XLA's CPU backend cannot add up products of bf16 in f32
			a, typA = p.wide(n, 0)
			b, typB = p.wide(n, 1)
		}
		put("stablehlo.dot_general %s, %s, %scontracting_dims = [%s] x [%s]%s : (%s, %s) -> %s",
			a, b, batch, list(overA), list(overB), exact, typA, typB, n.typ())
	case "conv":
		c, k := n.Conv, len(n.Conv.Stride)
		space := list(seq(0, k))
		pads := make([]string, k)
		for i := range pads {
			pads[i] = fmt.Sprintf("[%d, %d]", c.Lo[i], c.Hi[i])
		}
		exact := ""
		if n.exact() {
			exact = ", precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
		}
		a, typA := p.wide(n, 0) // StableHLO has no convolution of bf16 that adds up in f32
		b, typB := p.wide(n, 1)
		put("stablehlo.convolution(%s, %s) dim_numbers = [b, %s, f]x[%s, i, o]->[b, %s, f], window = {stride = [%s], pad = [%s], lhs_dilate = [%s], rhs_dilate = [%s]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64%s} : (%s, %s) -> %s",
			a, b, space, space, space, list(c.Stride), strings.Join(pads, ", "), list(c.DilA), list(c.DilB), exact, typA, typB, n.typ())
	case "attention", "attention_back":
		p.call(n, out)
	case "at", "put":
		p.slice(n, out)
	case "gather":
		p.gather(n, out)
	case "scatter":
		p.scatter(n, out)
	case "argsort":
		x := n.In[0]
		ids := p.fresh()
		p.line("%s = stablehlo.iota dim = %d : %s%s", ids, n.Ax[0], n.typ(), p.loc(n))
		s, kind := Type(nil, x.DT), "FLOAT"
		if x.DT == "i64" {
			kind = "SIGNED"
		}
		p.line(`%s:2 = "stablehlo.sort"(%s, %s) ({`, out, in(0), ids)
		p.line("^bb0(%%a: %s, %%b: %s, %%i: tensor<i64>, %%j: tensor<i64>):", s, s)
		p.line("  %%less = stablehlo.compare LT, %%a, %%b, %s : (%s, %s) -> tensor<i1>", kind, s, s)
		p.line("  stablehlo.return %%less : tensor<i1>")
		p.line("}) {dimension = %d : i64, is_stable = true} : (%s, %s) -> (%s, %s)%s", n.Ax[0], x.typ(), n.typ(), x.typ(), n.typ(), p.loc(n))
		p.names[n] = out + "#1"
	case "winner":
		p.winner(n, out)
	case "while":
		p.while(n, out)
	default:
		names := make([]string, len(n.In))
		for i := range names {
			names[i] = in(i)
		}
		put("stablehlo.%s %s : %s", n.Op, strings.Join(names, ", "), n.typ())
	}
}

// wide gives operand i of n the format of its result, and returns its name and type.
func (p *printer) wide(n *Node, i int) (name, typ string) {
	x := n.In[i]
	if x.DT == n.DT {
		return p.names[x], x.typ()
	}
	name, typ = p.fresh(), Type(x.Dims, n.DT)
	p.line("%s = stablehlo.convert %s : (%s) -> %s%s", name, p.names[x], x.typ(), typ, p.loc(n))
	return name, typ
}

func (p *printer) call(n *Node, out string) {
	var in, from []string
	for _, x := range n.In {
		in, from = append(in, p.names[x]), append(from, x.typ())
	}
	to := []string{n.typ(), Type(n.Dims[:3], "f32")}
	if n.Op == "attention_back" {
		to = from[:3:3]
		if _, bias := n.extras(); n.S == "bias" {
			to = append(to, bias.typ())
		}
	}
	name, write := n.function()
	p.funcs[name] = write
	p.line("%s:%d = func.call @%s(%s) : (%s) -> (%s)%s", out, len(to), name, strings.Join(in, ", "), strings.Join(from, ", "), strings.Join(to, ", "), p.loc(n))
}

func (p *printer) constant(v float64, dt string) string {
	name := p.fresh()
	text := literal(v, dt)
	switch dt {
	case "i64":
		text = strconv.FormatInt(int64(v), 10)
		if v == math.MaxInt64 {
			text = strconv.FormatInt(math.MaxInt64, 10)
		}
	case "i1":
		text = strconv.FormatBool(v != 0)
	}
	p.line("%s = stablehlo.constant dense<%s> : %s", name, text, Type(nil, dt))
	return name
}

// slice writes the one-position read and write of an axis.
func (p *printer) slice(n *Node, out string) {
	x := n.In[0]
	at := p.names[n.In[len(n.In)-1]]
	zero := ""
	starts, types := make([]string, len(x.Dims)), make([]string, len(x.Dims))
	one := slices.Clone(x.Dims)
	one[n.Ax[0]] = 1
	for i := range starts {
		types[i] = "tensor<i64>"
		if i == n.Ax[0] {
			starts[i] = at
			continue
		}
		if zero == "" {
			zero = p.constant(0, "i64")
		}
		starts[i] = zero
	}
	part := p.fresh()
	if n.Op == "at" {
		p.line("%s = stablehlo.dynamic_slice %s, %s, sizes = [%s] : (%s, %s) -> %s%s", part, p.names[x], strings.Join(starts, ", "),
			list(one), x.typ(), strings.Join(types, ", "), Type(one, x.DT), p.loc(n))
		p.line("%s = stablehlo.reshape %s : (%s) -> %s%s", out, part, Type(one, x.DT), n.typ(), p.loc(n))
		return
	}
	p.line("%s = stablehlo.reshape %s : (%s) -> %s%s", part, p.names[n.In[1]], n.In[1].typ(), Type(one, x.DT), p.loc(n))
	p.line("%s = stablehlo.dynamic_update_slice %s, %s, %s : (%s, %s, %s) -> %s%s", out, p.names[x], part, strings.Join(starts, ", "),
		x.typ(), Type(one, x.DT), strings.Join(types, ", "), n.typ(), p.loc(n))
}

// positions stacks the indices of a gather or scatter along a last axis.
func (p *printer) positions(idx []*Node) (name, typ string) {
	dims := append(slices.Clone(idx[0].Dims), 1)
	names, types := make([]string, len(idx)), make([]string, len(idx))
	for i, x := range idx {
		names[i], types[i] = p.fresh(), Type(dims, "i64")
		p.line("%s = stablehlo.reshape %s : (%s) -> %s", names[i], p.names[x], x.typ(), types[i])
	}
	if len(idx) == 1 {
		return names[0], types[0]
	}
	all := p.fresh()
	k := len(dims) - 1
	dims[k] = int64(len(idx))
	p.line("%s = stablehlo.concatenate %s, dim = %d : (%s) -> %s", all, strings.Join(names, ", "), k, strings.Join(types, ", "), Type(dims, "i64"))
	return all, Type(dims, "i64")
}

func (p *printer) gather(n *Node, out string) {
	x, batch, k := n.In[0], n.Ax[0], n.Ax[1]
	targets := n.Ax[2+batch : 2+batch+k]
	at, typ := p.positions(n.In[1:])
	lead := len(n.In[1].Dims)
	sizes := slices.Clone(x.Dims)
	for _, i := range n.Ax[2 : 2+batch+k] {
		sizes[i] = 1
	}
	p.line(`%s = "stablehlo.gather"(%s, %s) {dimension_numbers = #stablehlo.gather<offset_dims = [%s], collapsed_slice_dims = [%s], operand_batching_dims = [%s], start_indices_batching_dims = [%s], start_index_map = [%s], index_vector_dim = %d>, indices_are_sorted = false, slice_sizes = array<i64: %s>} : (%s, %s) -> %s%s`,
		out, p.names[x], at, list(seq(lead, len(n.Dims)-lead)), list(slices.Sorted(slices.Values(targets))), list(seq(0, batch)), list(seq(0, batch)), list(targets), lead, list(sizes), x.typ(), typ, n.typ(), p.loc(n))
}

func (p *printer) scatter(n *Node, out string) {
	x, y, batch, k := n.In[0], n.In[1], n.Ax[0], n.Ax[1]
	at, typ := p.positions(n.In[2:])
	lead := len(n.In[2].Dims)
	s := Type(nil, n.DT)
	p.line(`%s = "stablehlo.scatter"(%s, %s, %s) ({`, out, p.names[x], at, p.names[y])
	p.line("^bb0(%%a: %s, %%b: %s):", s, s)
	p.line("  %%c = stablehlo.%s %%a, %%b : %s", n.S, s)
	p.line("  stablehlo.return %%c : %s", s)
	p.line("}) {indices_are_sorted = false, unique_indices = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [%s], inserted_window_dims = [%s], input_batching_dims = [%s], scatter_indices_batching_dims = [%s], scatter_dims_to_operand_dims = [%s], index_vector_dim = %d>} : (%s, %s, %s) -> %s%s",
		list(seq(lead, len(y.Dims)-lead)), list(seq(batch, k)), list(seq(0, batch)), list(seq(0, batch)), list(seq(batch, k)), lead, x.typ(), typ, y.typ(), n.typ(), p.loc(n))
}

// winner reduces (value, position) pairs. The lower position wins a tie, and NaN wins over numbers.
func (p *printer) winner(n *Node, out string) {
	x := n.In[0]
	dir, s, kind := "GT", Type(nil, x.DT), "SIGNED"
	if n.S == "minimum" {
		dir = "LT"
	}
	ids, idType := p.fresh(), Type(x.Dims, "i64")
	p.line("%s = stablehlo.iota dim = %d : %s%s", ids, n.Ax[0], idType, p.loc(n))
	first, zero := p.constant(Start(n.S, x.DT), x.DT), p.constant(0, "i64")
	p.line("%s:2 = stablehlo.reduce(%s init: %s), (%s init: %s) across dimensions = [%d] : (%s, %s, %s, tensor<i64>) -> (%s, %s)",
		out, p.names[x], first, ids, zero, n.Ax[0], x.typ(), idType, s, Type(n.Dims, x.DT), n.typ())
	p.line(" reducer(%%a: %s, %%b: %s) (%%i: tensor<i64>, %%j: tensor<i64>) {", s, s)
	compare := func(name, dir, a, b string) {
		p.line("  %%%s = stablehlo.compare %s, %%%s, %%%s, %s : (%s, %s) -> tensor<i1>", name, dir, a, b, kind, s, s)
	}
	logic := func(name, op, a, b string) { p.line("  %%%s = stablehlo.%s %%%s, %%%s : tensor<i1>", name, op, a, b) }
	better, equal := "better", "equal"
	if Float(x.DT) {
		kind = "FLOAT"
		compare("nanA", "NE", "a", "a")
		compare("okB", "EQ", "b", "b")
		compare("nanB", "NE", "b", "b")
		logic("onlyA", "and", "nanA", "okB")
		logic("both", "and", "nanA", "nanB")
	}
	compare("better", dir, "a", "b")
	compare("equal", "EQ", "a", "b")
	if Float(x.DT) {
		logic("wins", "or", "better", "onlyA")
		logic("ties", "or", "equal", "both")
		better, equal = "wins", "ties"
	}
	p.line("  %%first = stablehlo.compare LT, %%i, %%j, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>")
	logic("early", "and", equal, "first")
	logic("pick", "or", better, "early")
	p.line("  %%value = stablehlo.select %%pick, %%a, %%b : tensor<i1>, %s", s)
	p.line("  %%index = stablehlo.select %%pick, %%i, %%j : tensor<i1>, tensor<i64>")
	p.line("  stablehlo.return %%value, %%index : %s, tensor<i64>", s)
	p.line("}%s", p.loc(n))
	p.names[n] = out + "#1"
}

func (p *printer) while(n *Node, out string) {
	b := n.Body
	zero, last := p.constant(0, "i64"), p.constant(float64(b.N), "i64")
	one := p.constant(1, "i64")
	names, types := []string{zero}, []string{"tensor<i64>"}
	head := func() string {
		args := []string{p.fresh() + ": tensor<i64>"}
		for _, x := range b.Params {
			args = append(args, p.fresh()+": "+x.typ())
		}
		return strings.Join(args, ", ")
	}
	name := func(arg string) string { return strings.SplitN(arg, ":", 2)[0] }
	for _, x := range n.In {
		names, types = append(names, p.names[x]), append(types, x.typ())
	}
	all := strings.Join(types, ", ")
	p.line(`%s:%d = "stablehlo.while"(%s) ({`, out, len(names), strings.Join(names, ", "))
	args := head()
	more := p.fresh()
	p.line("^bb0(%s):", args)
	p.line("  %s = stablehlo.compare LT, %s, %s, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>", more, name(args), last)
	if i := slices.Index(b.Params, b.failed); i >= 0 {
		vec, first, code, fine, both := name(strings.Split(args, ", ")[i+1]), p.fresh(), p.fresh(), p.fresh(), p.fresh()
		p.line("  %s = stablehlo.slice %s [0:1] : (%s) -> tensor<1xi64>", first, vec, b.failed.typ())
		p.line("  %s = stablehlo.reshape %s : (tensor<1xi64>) -> tensor<i64>", code, first)
		p.line("  %s = stablehlo.compare EQ, %s, %s, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>", fine, code, zero)
		p.line("  %s = stablehlo.and %s, %s : tensor<i1>", both, more, fine)
		more = both
	}
	p.line("  stablehlo.return %s : tensor<i1>", more)
	p.line("}, {")
	args = head()
	p.line("^bb0(%s):", args)
	list := strings.Split(args, ", ")
	p.names[b.Count] = name(list[0])
	for i, x := range b.Params {
		p.names[x] = name(list[i+1])
	}
	saved := p.pad
	p.pad += "  "
	next := p.fresh()
	p.line("%s = stablehlo.add %s, %s : tensor<i64>", next, name(list[0]), one)
	results := []string{next}
	p.region(func() {
		for _, r := range b.Results {
			p.need(r, b)
			results = append(results, p.names[r])
		}
	})
	p.line("stablehlo.return %s : %s", strings.Join(results, ", "), all)
	p.pad = saved
	p.line("}) : (%s) -> (%s)%s", all, all, p.loc(n))
}
