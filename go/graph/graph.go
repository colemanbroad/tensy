// Package graph holds tensor operations with concrete sizes, their gradients
// and their StableHLO text. Equal operations are shared, and an operation
// always sits in the outermost loop that can compute it.
package graph

import (
	"fmt"
	"math"
	"slices"
	"strconv"
)

// Node is one operation. The meaning of Ax, N, S and I depends on Op.
type Node struct {
	Op   string
	In   []*Node
	Dims []int64
	DT   string // bf16, f32, f64, i64 or i1
	Ax   []int
	N    []int64
	S    string
	I    int64
	F    float64
	Conv *Conv
	Body *Block // for "while"
	Blk  *Block
	Loc  string
	id   int
}

// Block is a loop body. Its counter runs from 0 to N-1.
type Block struct {
	depth   int
	up      *Block
	N       int64
	Count   *Node
	Params  []*Node
	Results []*Node
	Remat   bool // the backward pass repeats this body instead of storing its values
	Back    bool // it has a backward pass
	Down    bool // the counter stands for steps from the last to the first
	saved   map[*Node]int
	kept    []*Node // the next values of the state that Keep adds
	failed  *Node   // a vector in the state that stops the loop unless it starts with 0
}

type Graph struct {
	seen  map[string]*Node
	loops map[string][]*Node // the results of each loop, by its text
	top   *Block
	cur   *Block
	next  int
	GPU   bool // keep convolutions, which only CPUs run faster as products of matrices
	Loc   string

	CuDNN bool // write attention in 16 bits as calls of functions
}

func New() *Graph {
	b := &Block{}
	return &Graph{seen: map[string]*Node{}, loops: map[string][]*Node{}, top: b, cur: b}
}

func Float(dt string) bool { return dt == "f32" || dt == "f64" || dt == "bf16" }

func size(dims []int64) int64 {
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	return n
}

func (g *Graph) add(n *Node) *Node {
	n.Blk = g.top
	for _, x := range n.In {
		if x.Blk.depth > n.Blk.depth {
			n.Blk = x.Blk
		}
	}
	g.next++
	n.id = g.next
	n.Loc = g.Loc
	return n
}

// intern returns the existing equal node if there is one.
func (g *Graph) intern(n *Node) *Node {
	k := string(n.text(make([]byte, 0, 128), func(x *Node) int { return x.id }))
	if old := g.seen[k]; old != nil {
		return old
	}
	g.seen[k] = n
	return g.add(n)
}

// text appends all that tells an operation from others, with a number for each input.
func (n *Node) text(k []byte, number func(*Node) int) []byte {
	in := make([]int, len(n.In))
	for i, x := range n.In {
		in[i] = number(x)
	}
	k = fmt.Appendf(k, "%s %s %s", n.Op, n.DT, n.S)
	list := func(xs []int64) {
		k = append(k, '|')
		for _, x := range xs {
			k = append(strconv.AppendInt(k, x, 10), ' ')
		}
	}
	list(n.Dims)
	list(n.N)
	list([]int64{n.I, int64(math.Float64bits(n.F))})
	for _, x := range n.Ax {
		k = append(strconv.AppendInt(k, int64(x), 10), ' ')
	}
	if c := n.Conv; c != nil {
		for _, xs := range [][]int64{c.Stride, c.Lo, c.Hi, c.DilA, c.DilB} {
			list(xs)
		}
	}
	k = append(k, '<')
	for _, x := range in {
		k = append(strconv.AppendInt(k, int64(x), 10), ' ')
	}
	return k
}

// ---- leaves ----

func (g *Graph) Arg(i int, dims []int64, dt string) *Node {
	return g.intern(&Node{Op: "arg", I: int64(i), Dims: dims, DT: dt})
}

func (g *Graph) Int(v int64) *Node { return g.intern(&Node{Op: "const", DT: "i64", I: v}) }

func (g *Graph) Bool(v bool) *Node {
	n := &Node{Op: "const", DT: "i1"}
	if v {
		n.I = 1
	}
	return g.intern(n)
}

// Const makes a number of any type.
func (g *Graph) Const(v float64, dt string) *Node {
	if !Float(dt) {
		return g.intern(&Node{Op: "const", DT: dt, I: int64(v)})
	}
	return g.intern(&Node{Op: "const", DT: dt, F: v})
}

func (g *Graph) Fill(v float64, dims []int64, dt string) *Node {
	return g.Broadcast(g.Const(v, dt), dims, nil)
}

// Iota is 0, 1, … n-1.
func (g *Graph) Iota(n int64) *Node { return g.intern(&Node{Op: "iota", Dims: []int64{n}, DT: "i64"}) }

// Alias is a distinct node with the value of x, so a gradient can single it out.
func (g *Graph) Alias(x *Node) *Node {
	return g.add(&Node{Op: "id", In: []*Node{x}, Dims: x.Dims, DT: x.DT})
}

// Own stands for x in a call of f with these arguments, so that a gradient can single it out. It is x itself if that is an
// input which the other arguments don't depend on, so that a function and its gradient share what they compute. Otherwise
// it is an alias, and equal calls have the same one.
func (g *Graph) Own(x *Node, f string, args []*Node) *Node {
	at := slices.Index(args, x)
	if (x.Op == "arg" || x.Op == "param") && !reach(slices.Concat(args[:max(at, 0)], args[at+1:]))[x] {
		return x
	}
	for _, a := range args {
		f = fmt.Sprint(f, " ", a.id)
	}
	return g.intern(&Node{Op: "id", S: f, In: []*Node{x}, Dims: x.Dims, DT: x.DT})
}

// Stop blocks gradients.
func (g *Graph) Stop(x *Node) *Node {
	return g.intern(&Node{Op: "stop", In: []*Node{x}, Dims: x.Dims, DT: x.DT})
}

// Once is x, but XLA computes it only once. It takes integer arithmetic for cheap, and would
// repeat a few random numbers for every pixel of an image that uses them.
func (g *Graph) Once(x *Node) *Node {
	return g.intern(&Node{Op: "optimization_barrier", In: []*Node{x}, Dims: x.Dims, DT: x.DT})
}

// Value returns the number of a constant, seen through broadcasts.
func (n *Node) Value() (float64, bool) {
	for n.Op == "broadcast" {
		n = n.In[0]
	}
	if n.Op != "const" {
		return 0, false
	}
	if Float(n.DT) {
		return n.F, true
	}
	return float64(n.I), true
}

func (n *Node) is(v float64) bool {
	c, ok := n.Value()
	return ok && c == v
}

// ---- elementwise ----

var unary = map[string]func(float64) float64{
	"negate": func(x float64) float64 { return -x }, "abs": math.Abs, "exponential": math.Exp, "log": math.Log,
	"sqrt": math.Sqrt, "sine": math.Sin, "cosine": math.Cos, "tan": math.Tan, "tanh": math.Tanh, "erf": math.Erf,
	"floor": math.Floor, "ceil": math.Ceil, "round_nearest_even": math.RoundToEven,
	"sign": func(x float64) float64 {
		if x > 0 {
			return 1
		} else if x < 0 {
			return -1
		}
		return x
	},
	"not": func(x float64) float64 { return 1 - x },
}

func fold(op string, a, b float64) float64 {
	truth := func(v bool) float64 {
		if v {
			return 1
		}
		return 0
	}
	switch op {
	case "add":
		return a + b
	case "subtract":
		return a - b
	case "multiply":
		return a * b
	case "divide":
		return a / b
	case "power":
		return math.Pow(a, b)
	case "maximum":
		return math.Max(a, b)
	case "minimum":
		return math.Min(a, b)
	case "remainder":
		return math.Mod(a, b)
	case "and":
		return truth(a != 0 && b != 0)
	case "or":
		return truth(a != 0 || b != 0)
	case "xor":
		return truth((a != 0) != (b != 0))
	case "EQ":
		return truth(a == b)
	case "NE":
		return truth(a != b)
	case "LT":
		return truth(a < b)
	case "LE":
		return truth(a <= b)
	case "GT":
		return truth(a > b)
	}
	return truth(a >= b)
}

// lift applies an elementwise operation before a transpose or broadcast that all operands share.
func (g *Graph) lift(xs []*Node, op func([]*Node) *Node) *Node {
	if in, perm := g.untranspose(xs); in != nil {
		return g.Transpose(op(in), perm)
	}
	var like *Node
	for _, x := range xs {
		if _, ok := x.Value(); ok {
			continue
		}
		if x.Op != "broadcast" || like != nil && (!slices.Equal(like.Ax, x.Ax) || !slices.Equal(like.In[0].Dims, x.In[0].Dims)) {
			return nil
		}
		like = x
	}
	dims, inner, ax := xs[0].Dims, []int64(nil), []int(nil)
	if like != nil {
		inner, ax = like.In[0].Dims, like.Ax
	} else if len(dims) == 0 {
		return nil
	}
	in := make([]*Node, len(xs))
	for i, x := range xs {
		if v, ok := x.Value(); ok {
			in[i] = g.Fill(v, inner, x.DT)
		} else {
			in[i] = x.In[0]
		}
	}
	return g.Broadcast(op(in), dims, ax)
}

// untranspose undoes the transpose that some operands share, if the others are broadcasts that allow it.
func (g *Graph) untranspose(xs []*Node) (in []*Node, perm []int) {
	for _, x := range xs {
		if x.Op == "transpose" {
			perm = x.Ax
		}
	}
	if perm == nil {
		return nil, nil
	}
	for _, x := range xs {
		if x.Op == "transpose" && slices.Equal(x.Ax, perm) {
			in = append(in, x.In[0])
		} else if x = g.Transpose(x, inverse(perm)); x.Op == "broadcast" {
			in = append(in, x)
		} else {
			return nil, nil
		}
	}
	return in, perm
}

func (g *Graph) Un(op string, x *Node) *Node {
	if out := g.lift([]*Node{x}, func(in []*Node) *Node { return g.Un(op, in[0]) }); out != nil {
		return out
	}
	if v, ok := x.Value(); ok {
		if x.DT == "i64" && op == "negate" {
			return g.Int(-x.I)
		}
		return g.Const(unary[op](v), x.DT)
	}
	if op == "negate" && x.Op == "negate" {
		return x.In[0]
	}
	if op == "not" && x.Op == "compare" && x.In[0].DT == "i64" {
		opposite := map[string]string{"EQ": "NE", "NE": "EQ", "LT": "GE", "GE": "LT", "GT": "LE", "LE": "GT"}
		return g.Cmp(opposite[x.S], x.In[0], x.In[1])
	}
	return g.intern(&Node{Op: op, In: []*Node{x}, Dims: x.Dims, DT: x.DT})
}

func (g *Graph) Bin(op string, a, b *Node) *Node {
	if out := g.lift([]*Node{a, b}, func(in []*Node) *Node { return g.Bin(op, in[0], in[1]) }); out != nil {
		return out
	}
	if a.Op == "const" && b.Op == "const" {
		if a.DT == "i64" {
			switch {
			case op == "add":
				return g.Int(a.I + b.I)
			case op == "subtract":
				return g.Int(a.I - b.I)
			case op == "multiply":
				return g.Int(a.I * b.I)
			case op == "divide" && b.I != 0:
				return g.Int(a.I / b.I)
			case op == "remainder" && b.I != 0:
				return g.Int(a.I % b.I)
			}
		}
		if a.DT != "i64" || op != "divide" && op != "remainder" {
			return g.Const(fold(op, a.F+float64(a.I), b.F+float64(b.I)), a.DT)
		}
	}
	switch op {
	case "add":
		if a.is(0) {
			return b
		}
		if b.is(0) {
			return a
		}
		if out := g.addPut(a, b); out != nil {
			return out
		}
		if out := g.addPut(b, a); out != nil {
			return out
		}
	case "subtract":
		if b.is(0) {
			return a
		}
	case "multiply":
		if a.is(1) {
			return b
		}
		if b.is(1) {
			return a
		}
	case "divide":
		if b.is(1) {
			return a
		}
	case "power":
		if v, ok := b.Value(); ok {
			switch v {
			case 1:
				return a
			case 2:
				return g.Bin("multiply", a, a)
			case 3:
				return g.Bin("multiply", g.Bin("multiply", a, a), a)
			case 0.5:
				return g.Un("sqrt", a)
			}
		}
	case "and":
		if a.is(1) {
			return b
		}
		if b.is(1) {
			return a
		}
	case "or":
		if a.is(0) {
			return b
		}
		if b.is(0) {
			return a
		}
	}
	return g.intern(&Node{Op: op, In: []*Node{a, b}, Dims: a.Dims, DT: a.DT})
}

// addPut turns x + put(0, y, i) into an update of x at i.
func (g *Graph) addPut(x, p *Node) *Node {
	if p.Op != "put" || !p.In[0].is(0) {
		return nil
	}
	return g.Put(x, g.Bin("add", g.At(x, p.Ax[0], p.In[2]), p.In[1]), p.Ax[0], p.In[2])
}

// Cmp compares with EQ, NE, LT, LE, GT or GE.
func (g *Graph) Cmp(dir string, a, b *Node) *Node {
	if out := g.lift([]*Node{a, b}, func(in []*Node) *Node { return g.Cmp(dir, in[0], in[1]) }); out != nil {
		return out
	}
	if a.Op == "const" && b.Op == "const" {
		return g.Bool(fold(dir, a.F+float64(a.I), b.F+float64(b.I)) != 0)
	}
	return g.intern(&Node{Op: "compare", S: dir, In: []*Node{a, b}, Dims: a.Dims, DT: "i1"})
}

func (g *Graph) Select(c, a, b *Node) *Node {
	if v, ok := c.Value(); ok {
		if v != 0 {
			return a
		}
		return b
	}
	if a == b {
		return a
	}
	if out := g.lift([]*Node{c, a, b}, func(in []*Node) *Node { return g.Select(in[0], in[1], in[2]) }); out != nil {
		return out
	}
	// For integers, `a if a < b else b` is the smaller one. Floats differ when one is NaN.
	if c.Op == "compare" && a.DT == "i64" && (c.In[0] == a && c.In[1] == b || c.In[0] == b && c.In[1] == a) {
		if op := map[string]string{"LT": "minimum", "LE": "minimum", "GT": "maximum", "GE": "maximum"}[c.S]; op != "" {
			if c.In[0] == b {
				op = map[string]string{"minimum": "maximum", "maximum": "minimum"}[op]
			}
			return g.Bin(op, a, b)
		}
	}
	return g.intern(&Node{Op: "select", In: []*Node{c, a, b}, Dims: a.Dims, DT: a.DT})
}

func (g *Graph) Convert(x *Node, dt string) *Node {
	if x.DT == dt {
		return x
	}
	if x.Op == "broadcast" {
		return g.Broadcast(g.Convert(x.In[0], dt), x.Dims, x.Ax)
	}
	if v, ok := x.Value(); ok && (!Float(x.DT) || dt == "bf16" || x.DT == "f64") {
		if dt == "i1" && v != 0 {
			v = 1
		}
		return g.Const(v, dt)
	}
	if dt == "i1" {
		return g.Cmp("NE", x, g.Fill(0, x.Dims, x.DT))
	}
	if dt == "bf16" {
		if y := g.fuse(x); y != nil {
			return y
		}
	}
	return g.intern(&Node{Op: "convert", In: []*Node{x}, Dims: x.Dims, DT: dt})
}

// ---- layout ----

// Broadcast places axis i of x at ax[i] of the result.
func (g *Graph) Broadcast(x *Node, dims []int64, ax []int) *Node {
	if len(dims) == len(x.Dims) {
		return x
	}
	if x.Op == "broadcast" {
		inner := make([]int, len(x.Ax))
		for i, a := range x.Ax {
			inner[i] = ax[a]
		}
		return g.Broadcast(x.In[0], dims, inner)
	}
	return g.intern(&Node{Op: "broadcast", In: []*Node{x}, Dims: dims, DT: x.DT, Ax: ax})
}

func identity(perm []int) bool {
	for i, p := range perm {
		if i != p {
			return false
		}
	}
	return true
}

// Transpose puts axis perm[i] of x at position i.
func permute[T any](xs []T, perm []int) []T {
	out := make([]T, len(perm))
	for i, p := range perm {
		out[i] = xs[p]
	}
	return out
}

func (g *Graph) Transpose(x *Node, perm []int) *Node {
	if identity(perm) {
		return x
	}
	dims := permute(x.Dims, perm)
	switch x.Op {
	case "transpose":
		return g.Transpose(x.In[0], permute(x.Ax, perm))
	case "broadcast":
		ax := make([]int, len(x.Ax))
		for i, a := range x.Ax {
			ax[i] = slices.Index(perm, a)
		}
		if slices.IsSorted(ax) {
			return g.Broadcast(x.In[0], dims, ax)
		}
	}
	return g.intern(&Node{Op: "transpose", In: []*Node{x}, Dims: dims, DT: x.DT, Ax: perm})
}

func inverse(perm []int) []int {
	out := make([]int, len(perm))
	for i, p := range perm {
		out[p] = i
	}
	return out
}

func (g *Graph) Reshape(x *Node, dims []int64) *Node {
	if x.Op == "reshape" {
		x = x.In[0]
	}
	if slices.Equal(x.Dims, dims) {
		return x
	}
	if v, ok := x.Value(); ok {
		return g.Fill(v, dims, x.DT)
	}
	return g.intern(&Node{Op: "reshape", In: []*Node{x}, Dims: dims, DT: x.DT})
}

// Slice keeps lo, lo+step, … below hi. N holds the three numbers per axis.
func (g *Graph) Slice(x *Node, lo, hi, step []int64) *Node {
	if x.Op == "transpose" {
		back := inverse(x.Ax)
		return g.Transpose(g.Slice(x.In[0], permute(lo, back), permute(hi, back), permute(step, back)), x.Ax)
	}
	dims := make([]int64, len(x.Dims))
	n := make([]int64, 0, 3*len(dims))
	for i := range dims {
		dims[i] = max(0, (hi[i]-lo[i]+step[i]-1)/step[i])
		n = append(n, lo[i], hi[i], step[i])
	}
	if slices.Equal(dims, x.Dims) {
		return x
	}
	if v, ok := x.Value(); ok {
		return g.Fill(v, dims, x.DT)
	}
	return g.intern(&Node{Op: "slice", In: []*Node{x}, Dims: dims, DT: x.DT, N: n})
}

func (g *Graph) SliceAxis(x *Node, axis int, lo, hi int64) *Node {
	if x.DT == "i64" {
		// Positions stay recognizable as an offset plus a coordinate.
		if x.Op == "iota" {
			return g.Bin("add", g.Iota(hi-lo), g.Fill(float64(lo), []int64{hi - lo}, "i64"))
		}
		if x.Op == "broadcast" {
			dims := slices.Clone(x.Dims)
			dims[axis] = hi - lo
			if at := slices.Index(x.Ax, axis); at >= 0 {
				return g.Broadcast(g.SliceAxis(x.In[0], at, lo, hi), dims, x.Ax)
			}
			return g.Broadcast(x.In[0], dims, x.Ax)
		}
		if x.Op == "add" || x.Op == "subtract" || x.Op == "multiply" {
			return g.Bin(x.Op, g.SliceAxis(x.In[0], axis, lo, hi), g.SliceAxis(x.In[1], axis, lo, hi))
		}
	}
	from, step := make([]int64, len(x.Dims)), slices.Repeat([]int64{1}, len(x.Dims))
	to := slices.Clone(x.Dims)
	from[axis], to[axis] = lo, hi
	return g.Slice(x, from, to, step)
}

// Pad adds lo and hi entries around each axis and gap entries between items. Negative numbers take entries away.
func (g *Graph) Pad(x *Node, v float64, lo, hi, gap []int64) *Node {
	if x.Op == "transpose" {
		back := inverse(x.Ax)
		return g.Transpose(g.Pad(x.In[0], v, permute(lo, back), permute(hi, back), permute(gap, back)), x.Ax)
	}
	if x.Op == "pad" && slices.Max(append(gap, 0)) == 0 {
		_, by := x.padding(nil)
		cut := false // entries that x lacks do not come back
		for i := range lo {
			cut = cut || by[0][i] < 0 && lo[i] > 0 || by[1][i] < 0 && hi[i] > 0
		}
		if w, _ := x.In[1].Value(); w == v && !cut {
			for i := range lo {
				by[0][i] += lo[i]
				by[1][i] += hi[i]
			}
			return g.Pad(x.In[0], v, by[0], by[1], by[2])
		}
	}
	dims := make([]int64, len(x.Dims))
	n := make([]int64, 0, 3*len(dims))
	for i, d := range x.Dims {
		dims[i] = lo[i] + hi[i] + d + max(0, d-1)*gap[i]
		n = append(n, lo[i], hi[i], gap[i])
	}
	if slices.Equal(n, make([]int64, len(n))) { // lo = -1 and hi = 1 keep the length but move the entries
		return x
	}
	return g.intern(&Node{Op: "pad", In: []*Node{x, g.Const(v, x.DT)}, Dims: dims, DT: x.DT, N: n})
}

func (g *Graph) Concat(xs []*Node, axis int) *Node {
	dims := slices.Clone(xs[0].Dims)
	dims[axis] = 0
	var in []*Node
	for _, x := range xs {
		dims[axis] += x.Dims[axis]
		if x.Dims[axis] > 0 {
			in = append(in, x)
		}
	}
	if len(in) == 1 {
		return in[0]
	}
	if len(in) == 0 {
		return xs[0]
	}
	if inner, perm := g.untranspose(in); inner != nil {
		return g.Transpose(g.Concat(inner, perm[axis]), perm)
	}
	return g.intern(&Node{Op: "concatenate", In: in, Dims: dims, DT: xs[0].DT, Ax: []int{axis}})
}

func (g *Graph) Reverse(x *Node, axes []int) *Node {
	axes = slices.DeleteFunc(slices.Clone(axes), func(a int) bool { return x.Dims[a] <= 1 })
	if len(axes) == 0 {
		return x
	}
	return g.intern(&Node{Op: "reverse", In: []*Node{x}, Dims: x.Dims, DT: x.DT, Ax: axes})
}

// ---- reductions ----

func without[T any](xs []T, drop []int) []T {
	out := make([]T, 0, len(xs))
	for i, x := range xs {
		if !slices.Contains(drop, i) {
			out = append(out, x)
		}
	}
	return out
}

// Start is the value of an empty reduction.
func Start(op, dt string) float64 {
	switch op {
	case "maximum":
		if dt == "i64" {
			return math.MinInt64
		}
		return math.Inf(-1)
	case "minimum":
		if dt == "i64" {
			return math.MaxInt64
		}
		return math.Inf(1)
	case "and":
		return 1
	}
	return 0
}

// Reduce applies add, maximum, minimum, and, or over some axes.
func (g *Graph) Reduce(op string, x *Node, axes []int) *Node {
	if len(axes) == 0 {
		return x
	}
	axes = slices.Sorted(slices.Values(axes))
	dims := without(x.Dims, axes)
	if out := g.slide(op, x, axes); out != nil {
		return out
	}
	if x.Op == "broadcast" {
		// Reduce a repeated axis without repeating it.
		var rest, inner []int
		count, dropped := int64(1), 0
		for _, a := range axes {
			if at := slices.Index(x.Ax, a); at >= 0 {
				inner = append(inner, at)
			} else {
				rest = append(rest, a)
				count *= x.Dims[a]
				dropped++
			}
		}
		if dropped > 0 && count > 0 {
			var ax []int
			for i, a := range x.Ax {
				if !slices.Contains(inner, i) {
					less := 0
					for _, r := range axes {
						if r < a {
							less++
						}
					}
					ax = append(ax, a-less)
				}
			}
			in := g.Reduce(op, x.In[0], inner)
			if op == "add" {
				in = g.Bin("multiply", in, g.Fill(float64(count), in.Dims, in.DT))
			}
			return g.Broadcast(in, dims, ax)
		}
	}
	return g.intern(&Node{Op: "reduce", S: op, In: []*Node{x}, Dims: dims, DT: x.DT, Ax: axes})
}

// Arg gives the position of the largest or smallest entry, the first when tied.
func (g *Graph) Winner(op string, x *Node, axis int) *Node {
	return g.intern(&Node{Op: "winner", S: op, In: []*Node{x}, Dims: without(x.Dims, []int{axis}), DT: "i64", Ax: []int{axis}})
}

// Argsort orders positions by ascending value. Ties keep their order.
func (g *Graph) Argsort(x *Node, axis int) *Node {
	return g.intern(&Node{Op: "argsort", In: []*Node{x}, Dims: x.Dims, DT: "i64", Ax: []int{axis}})
}

// ---- products ----

// Dot contracts and batches axis pairs. The result has the batch axes, then
// the remaining axes of a, then those of b. With coarse set to tf32, a GPU may
// round f32 operands to that format.
func (g *Graph) Dot(a, b *Node, batchA, batchB, overA, overB []int, dt, coarse string) *Node {
	var dims []int64
	for _, i := range batchA {
		dims = append(dims, a.Dims[i])
	}
	dims = append(dims, without(a.Dims, slices.Concat(batchA, overA))...)
	dims = append(dims, without(b.Dims, slices.Concat(batchB, overB))...)
	if a.DT == dt && b.DT == dt {
		if out := g.slideDot(a, b, batchA, batchB, overA, overB); out != nil {
			return out
		}
		if out := g.slideDot(b, a, batchB, batchA, overB, overA); out != nil {
			return out
		}
	}
	ax := slices.Concat([]int{len(batchA), len(overA)}, batchA, batchB, overA, overB)
	return g.intern(&Node{Op: "dot", S: coarse, In: []*Node{a, b}, Dims: dims, DT: dt, Ax: ax})
}

// DotAxes lists the axes of both factors that a product has in common, and those that it adds up.
func (n *Node) DotAxes() (batchA, batchB, overA, overB []int) {
	b, k, ax := n.Ax[0], n.Ax[1], n.Ax[2:]
	return ax[:b], ax[b : 2*b], ax[2*b : 2*b+k], ax[2*b+k:]
}

// exact reports whether a product or convolution has to ask for all bits of f32. XLA rounds the operands on some GPUs otherwise.
func (n *Node) exact() bool { return n.S == "" && (n.In[0].DT == "f32" || n.In[1].DT == "f32") }

// Conv slides b[space… in out] over a[batch space… in].
type Conv struct{ Stride, Lo, Hi, DilA, DilB []int64 }

func spread(n, gap int64) int64 { return max(0, (n-1)*gap+1) }

// Convolve adds up in the format dt, which can be wider than that of a and b, as in Dot.
func (g *Graph) Convolve(a, b *Node, c Conv, dt, coarse string) *Node {
	k := len(c.Stride)
	dims := []int64{a.Dims[0]}
	for i := range k {
		n := spread(a.Dims[i+1], c.DilA[i]) + c.Lo[i] + c.Hi[i] - spread(b.Dims[i], c.DilB[i])
		dims = append(dims, n/c.Stride[i]+1)
	}
	dims = append(dims, b.Dims[k+1])
	if !g.GPU && k == 1 && c.short(b) && b.Dims[1] >= many*b.Dims[0] {
		return g.product(a, b, c, dt, coarse)
	}
	return g.intern(&Node{Op: "conv", S: coarse, In: []*Node{a, b}, Dims: dims, DT: dt, Conv: &c})
}

// Store rounds x to a format, and nothing may use x otherwise. Convolutions of bf16 on a GPU then round their sums themselves, which is faster.
func (g *Graph) Store(x *Node, dt string) *Node {
	if g.GPU && dt == "bf16" {
		if y := g.rounded(x); y != nil {
			return y
		}
	}
	return g.Convert(x, dt)
}

// rounded returns x in bf16 if it is a convolution of bf16 that adds up in f32, perhaps in another layout, or nil.
func (g *Graph) rounded(x *Node) *Node {
	switch x.Op {
	case "conv":
		if x.DT == "f32" && x.In[0].DT == "bf16" {
			defer g.within(x.Loc)()
			return g.Convolve(x.In[0], x.In[1], *x.Conv, "bf16", x.S)
		}
	case "reshape", "transpose", "reverse":
		if y := g.rounded(x.In[0]); y != nil {
			defer g.within(x.Loc)()
			return g.intern(&Node{Op: x.Op, In: []*Node{y}, Dims: x.Dims, DT: y.DT, Ax: x.Ax})
		}
	}
	return nil
}

// many channels make a product of matrices faster than a convolution on a CPU.
const many = 16

// short reports whether product can replace a convolution. It copies a once per entry of the kernel.
func (c Conv) short(b *Node) bool {
	k := len(c.Stride)
	return size(b.Dims[:k]) <= 9 && slices.Max(slices.Concat(c.Stride, c.DilA)) == 1 && slices.Min(slices.Concat(c.Lo, c.Hi)) >= 0
}

// product is a convolution as one product of matrices, with the entries under the kernel side by side.
func (g *Graph) product(a, b *Node, c Conv, dt, coarse string) *Node {
	k := len(c.Stride)
	var under []*Node
	for entry := range size(b.Dims[:k]) {
		lo, hi := make([]int64, k+2), make([]int64, k+2)
		for i := k - 1; i >= 0; i-- {
			at := entry % b.Dims[i] * c.DilB[i]
			lo[i+1], hi[i+1] = c.Lo[i]-at, c.Hi[i]+at+1-spread(b.Dims[i], c.DilB[i])
			entry /= b.Dims[i]
		}
		under = append(under, g.Pad(a, 0, lo, hi, make([]int64, k+2)))
	}
	w := g.Reshape(b, []int64{size(b.Dims[:k+1]), b.Dims[k+1]})
	return g.Dot(g.Concat(under, k+1), w, nil, nil, []int{k + 1}, []int{0}, dt, coarse)
}

// ---- indexing ----

// Affine writes integer positions as c plus k[d] times each coordinate.
func (n *Node) Affine() (k []int64, c int64, ok bool) {
	k = make([]int64, len(n.Dims))
	switch n.Op {
	case "const":
		return k, n.I, n.DT == "i64"
	case "iota":
		k[0] = 1
		return k, 0, true
	case "broadcast", "transpose":
		in, c, ok := n.In[0].Affine()
		if !ok {
			return nil, 0, false
		}
		for i, a := range n.Ax {
			if n.Op == "broadcast" {
				k[a] = in[i]
			} else {
				k[i] = in[a]
			}
		}
		return k, c, true
	case "add", "subtract", "multiply":
		a, ca, okA := n.In[0].Affine()
		b, cb, okB := n.In[1].Affine()
		if !okA || !okB {
			return nil, 0, false
		}
		flat := func(k []int64) bool { return !slices.ContainsFunc(k, func(v int64) bool { return v != 0 }) }
		if n.Op == "multiply" {
			if flat(a) {
				a, ca, b, cb = b, cb, a, ca
			}
			if !flat(b) {
				return nil, 0, false
			}
			for i := range k {
				k[i] = a[i] * cb
			}
			return k, ca * cb, true
		}
		sign := int64(1)
		if n.Op == "subtract" {
			sign = -1
		}
		for i := range k {
			k[i] = a[i] + sign*b[i]
		}
		return k, ca + sign*cb, true
	}
	return nil, 0, false
}

// Range bounds the values of affine positions.
func (n *Node) Range() (lo, hi int64, ok bool) {
	k, c, ok := n.Affine()
	lo, hi = c, c
	for i, v := range k {
		if v > 0 {
			hi += v * max(0, n.Dims[i]-1)
		} else {
			lo += v * max(0, n.Dims[i]-1)
		}
	}
	return lo, hi, ok
}

func (n *Node) within(size int64) bool {
	lo, hi, ok := n.Range()
	return ok && lo >= 0 && hi < size
}

// At selects one position along an axis and drops it.
func (g *Graph) At(x *Node, axis int, i *Node) *Node {
	dims := without(x.Dims, []int{axis})
	if v, ok := x.Value(); ok {
		return g.Fill(v, dims, x.DT)
	}
	if c, ok := i.Value(); ok {
		p := max(0, min(int64(c), x.Dims[axis]-1))
		return g.Reshape(g.SliceAxis(x, axis, p, p+1), dims)
	}
	if x.Op == "put" && x.Ax[0] == axis && x.In[2] == i {
		return x.In[1]
	}
	return g.intern(&Node{Op: "at", In: []*Node{x, i}, Dims: dims, DT: x.DT, Ax: []int{axis}})
}

// Put replaces one position along an axis.
func (g *Graph) Put(x, y *Node, axis int, i *Node) *Node {
	return g.intern(&Node{Op: "put", In: []*Node{x, y, i}, Dims: x.Dims, DT: x.DT, Ax: []int{axis}})
}

// Gather reads x[batch… target… rest…] at positions idx[batch… free…], one
// per target. The result has axes [batch… free… rest…]. Positions are clamped.
// Ax holds the numbers of batch and target axes, then where x has all these axes.
func (g *Graph) Gather(x *Node, idx []*Node, batch int) *Node {
	k := len(idx)
	free := idx[0].Dims[batch:]
	rest := x.Dims[batch+k:]
	dims := slices.Concat(x.Dims[:batch], free, rest)
	if v, ok := x.Value(); ok {
		return g.Fill(v, dims, x.DT)
	}
	if k == 1 && batch == 0 {
		if len(free) == 0 {
			return g.At(x, 0, idx[0])
		}
		if out := g.block(x, idx[0], dims); out != nil {
			return out
		}
	}
	for i, at := range idx {
		if _, ok := at.Value(); ok && k > 1 && batch == 0 {
			return g.Gather(g.At(x, i, at), slices.Delete(slices.Clone(idx), i, i+1), 0)
		}
	}
	order := seq(0, len(x.Dims))
	if x.Op == "transpose" && batch == 0 && slices.IsSorted(x.Ax[k:]) {
		x, order = x.In[0], x.Ax // read along other axes of the original
	}
	return g.intern(&Node{Op: "gather", In: append([]*Node{x}, idx...), Dims: dims, DT: x.DT, Ax: slices.Concat([]int{batch, k}, order)})
}

// block reads consecutive positions along axis 0 as a slice, possibly
// reversed or folded into several axes. It returns nil for other positions.
func (g *Graph) block(x, idx *Node, dims []int64) *Node {
	k, c, ok := idx.Affine()
	if !ok || !idx.within(x.Dims[0]) || size(idx.Dims) == 0 {
		return nil
	}
	order := make([]int, len(k))
	for i := range order {
		order[i] = i
	}
	if len(k) == 1 && k[0] < 0 {
		n := idx.Dims[0]
		s := g.stride(x, c+k[0]*(n-1), n, -k[0])
		return g.Reverse(s, []int{0})
	}
	slices.SortFunc(order, func(a, b int) int { return int(k[b] - k[a]) })
	step := k[order[len(order)-1]]
	if len(k) > 1 && step != 1 || step < 1 {
		return nil
	}
	run := int64(1)
	folded := make([]int64, len(k))
	for i := len(order) - 1; i >= 0; i-- {
		if k[order[i]] != run*step {
			return nil
		}
		run *= idx.Dims[order[i]]
		folded[i] = idx.Dims[order[i]]
	}
	s := g.stride(x, c, run, step)
	s = g.Reshape(s, slices.Concat(folded, x.Dims[1:]))
	perm := inverse(order)
	for i := len(perm); i < len(dims); i++ {
		perm = append(perm, i)
	}
	return g.Transpose(s, perm)
}

func (g *Graph) stride(x *Node, lo, n, step int64) *Node {
	from, by := make([]int64, len(x.Dims)), slices.Repeat([]int64{1}, len(x.Dims))
	to := slices.Clone(x.Dims)
	from[0], to[0], by[0] = lo, lo+(n-1)*step+1, step
	return g.Slice(x, from, to, by)
}

// Scatter combines updates[batch… free… rest…] into x[batch… target… rest…]
// at positions idx. Updates outside x are dropped.
func (g *Graph) Scatter(op string, x *Node, idx []*Node, updates *Node, batch int) *Node {
	in := append([]*Node{x, updates}, idx...)
	return g.intern(&Node{Op: "scatter", S: op, In: in, Dims: x.Dims, DT: x.DT, Ax: []int{batch, len(idx)}})
}

// ---- loops ----

func (g *Graph) param(b *Block, dims []int64, dt string) *Node {
	n := g.add(&Node{Op: "param", Dims: dims, DT: dt})
	n.Blk = b
	return n
}

func (g *Graph) open(up *Block, n int64) *Block {
	b := &Block{depth: up.depth + 1, up: up, N: n, saved: map[*Node]int{}}
	b.Count = g.param(b, nil, "i64")
	return b
}

// Loop runs body n times. The body maps the counter and the state to the next state.
// What the body keeps follows the state in the result. With remat, a backward pass repeats the steps.
func (g *Graph) Loop(n int64, init []*Node, remat bool, body func(i *Node, state []*Node) []*Node) []*Node {
	if n == 0 {
		return init
	}
	saved := g.cur
	b := g.open(g.cur, n)
	b.Remat = remat
	for _, x := range init {
		b.Params = append(b.Params, g.param(b, x.Dims, x.DT))
	}
	g.cur = b
	b.Results = append(body(b.Count, slices.Clone(b.Params[:len(init)])), b.kept...)
	g.cur = saved
	for _, p := range b.Params[len(init):] {
		init = append(init, g.Fill(0, p.Dims, p.DT))
	}
	return g.loop(b, init)
}

// Keep makes the loop around it return x as well, for count of its steps: from, from+by, and so on.
// Every step writes to the entry of the next one that counts, which is the last to write there.
// Steps after the last one that counts write to an entry behind all others, which the caller cuts off.
func (g *Graph) Keep(x *Node, from, by, count int64) {
	b, n := g.cur, count
	if from+(count-1)*by < b.N-1 {
		n++
	}
	p := g.param(b, append([]int64{n}, x.Dims...), x.DT)
	b.Params = append(b.Params, p)
	b.kept = append(b.kept, g.Put(p, x, 0, g.Bin("divide", g.Bin("add", b.Count, g.Int(by-1-from)), g.Int(by))))
}

// loop returns the results of a loop, which an equal one shares.
func (g *Graph) loop(b *Block, init []*Node) []*Node {
	key := b.text(init)
	if out := g.loops[key]; out != nil {
		return slices.Clone(out)
	}
	w := g.add(&Node{Op: "while", In: slices.Clone(init), Body: b})
	for _, c := range b.captures() {
		if c.Blk.depth > w.Blk.depth {
			w.Blk = c.Blk
		}
	}
	out := make([]*Node, len(init))
	for i := range out {
		out[i] = g.result(w, i)
	}
	g.loops[key] = slices.Clone(out)
	return out
}

// text tells a loop from all that do something else. Values of the body count from 0 in the order of their use.
func (b *Block) text(init []*Node) string {
	var out []byte
	numbers := map[*Node]int{}
	var number func(n *Node) int
	enter := func(b *Block) {
		for _, p := range append([]*Node{b.Count}, b.Params...) {
			numbers[p] = -len(numbers) - 1
		}
		for _, r := range b.Results {
			at := number(r)
			out = append(strconv.AppendInt(out, int64(at), 10), ' ')
		}
		out = fmt.Appendf(out, "%d %v %v\n", b.N, b.Remat, b.Down)
	}
	number = func(n *Node) int {
		if n.Blk.depth < b.depth {
			return n.id
		}
		if at, ok := numbers[n]; ok {
			return at
		}
		line := n.text(nil, number)
		if n.Body != nil {
			enter(n.Body)
		}
		out = append(append(out, line...), '\n')
		numbers[n] = -len(numbers) - 1
		return numbers[n]
	}
	for _, x := range init {
		out = append(strconv.AppendInt(out, int64(x.id), 10), ' ')
	}
	enter(b)
	return string(out)
}

func (g *Graph) result(w *Node, i int) *Node {
	return g.intern(&Node{Op: "get", In: []*Node{w}, I: int64(i), Dims: w.In[i].Dims, DT: w.In[i].DT})
}

// Mark returns a snapshot of the graph's size so later backward nodes can be separated from forward ones.
func (g *Graph) Mark() int { return g.next }

// Residuals splits the inputs of bwdOuts into forward values (from origArgs, fwdOuts, or extra intermediates)
// and cotangent seeds. Every returned slice contains unique nodes in deterministic order.
func (g *Graph) Residuals(cut int, origArgs, fwdOuts, seeds, bwdOuts []*Node) (usedOrig, usedOuts, extra, usedSeeds []*Node) {
	inOrig, inOut, inSeed := map[*Node]bool{}, map[*Node]bool{}, map[*Node]bool{}
	for _, n := range origArgs {
		inOrig[n] = true
	}
	for _, n := range fwdOuts {
		inOut[n] = true
	}
	for _, n := range seeds {
		inSeed[n] = true
	}
	isForward := func(n *Node) bool {
		return n.id <= cut || n.Op == "get" && n.In[0].id <= cut
	}
	seen := map[*Node]bool{}
	var visit func(n *Node)
	visit = func(n *Node) {
		if n == nil || seen[n] {
			return
		}
		seen[n] = true
		switch {
		case inSeed[n]:
			usedSeeds = append(usedSeeds, n)
			return
		case inOrig[n]:
			usedOrig = append(usedOrig, n)
			return
		case inOut[n]:
			usedOuts = append(usedOuts, n)
			return
		case isForward(n):
			switch {
			case n.Op == "const" || n.Op == "iota" || n.Op == "table":
				return
			case n.Op == "id" || n.Op == "stop":
				visit(n.In[0])
				return
			case n.Op == "broadcast" && size(n.In[0].Dims) < size(n.Dims):
				visit(n.In[0])
				return
			case n.Op == "convert" && inOrig[n.In[0]]:
				visit(n.In[0])
				return
			}
			extra = append(extra, n)
			return
		}
		for _, x := range n.In {
			visit(x)
		}
		if n.Body != nil {
			for _, c := range n.Body.captures() {
				visit(c)
			}
		}
	}
	for _, n := range bwdOuts {
		visit(n)
	}
	return usedOrig, usedOuts, extra, usedSeeds
}

// captures lists the outside values that a loop body reads.
func (b *Block) captures() []*Node {
	var out []*Node
	seen := map[*Node]bool{}
	var visit func(n *Node)
	visit = func(n *Node) {
		if seen[n] {
			return
		}
		seen[n] = true
		if n.Blk.depth < b.depth {
			out = append(out, n)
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
	for _, r := range b.Results {
		visit(r)
	}
	return out
}
