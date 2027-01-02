package compile

import (
	"cmp"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"tensy/graph"
	"tensy/plan"
	"tensy/syntax"
)

// scope is the evaluation of one function body or an inner block of it.
type scope struct {
	*Compiler
	fn      *syntax.Func
	vars    map[string]*Val
	given   map[string]syntax.Pos // names that already have a value in this function
	groups  map[string][]string   // axes passed for a parameter index (i)
	coords  map[string]*coord
	reduced []string      // indices of enclosing reductions, which may pair up freely
	path    []string      // the functions and variables that led here, as in f/y/g
	calls   []syntax.Name // the functions among them, each where it was called
	trail   *trail
	mode    plan.Mode
	within  []under // from the outside in
	chosen  bool    // whether an `if` can leave out what this computes
}

// coord is an index bound by `for` or a loop.
type coord struct {
	axis string      // one entry per position
	at   *graph.Node // or the current step of a loop
	n    int64       // how many there are
}

func (s *scope) child() *scope {
	c := *s
	c.vars, c.given, c.coords = maps.Clone(s.vars), maps.Clone(s.given), maps.Clone(s.coords)
	return &c
}

// fail reports an error. It writes types as the file with the error does.
func (s *scope) fail(at syntax.Pos, format string, args ...any) {
	for i, a := range args {
		switch a := a.(type) {
		case *Val:
			args[i] = a.in(at.File)
		case *syntax.Record:
			args[i] = a.In(at.File)
		}
	}
	panic(&syntax.Error{Pos: at, Msg: fmt.Sprintf(format, args...)})
}

// clash reports an index with two lengths. Lengths made up for checking are left out.
func (s *scope) clash(at syntax.Pos, axis string, a, b int64) {
	if s.sample != nil {
		s.fail(at, "index '%s' can have two different lengths here. Rename one, as in y{%s → new}", plain(axis), plain(axis))
	}
	s.fail(at, "index '%s' has length %d in one place and %d in another", plain(axis), a, b)
}

// expand replaces a parameter index (i) by the axes passed for it.
func (s *scope) expand(over []string) []string {
	var out []string
	for _, n := range over {
		if g := s.groups[n]; g != nil {
			out = append(out, g...)
		} else {
			out = append(out, n)
		}
	}
	return out
}

// join lists the axes of an elementwise result, starting with the widest operand.
func (s *scope) join(at syntax.Pos, vs ...*Val) (axes []string, dims []int64) {
	order := slices.Clone(vs)
	slices.SortStableFunc(order, func(a, b *Val) int { return len(b.Axes) - len(a.Axes) })
	for _, v := range order {
		for i, a := range v.Axes {
			n := v.Node.Dims[i]
			j := slices.Index(axes, a)
			if j < 0 {
				axes, dims = append(axes, a), append(dims, n)
			} else if dims[j] != n {
				if !s.unify(dims[j], n) {
					s.clash(at, a, dims[j], n)
				}
				dims[j] = s.sample.find(n)
				for _, w := range vs {
					w.Node = s.resize(w.Node, slices.Index(w.Axes, a), dims[j])
				}
			}
		}
	}
	return axes, dims
}

// spread wants one operand to have every index. Others may lack some.
func (s *scope) spread(at syntax.Pos, vs ...*Val) {
	free := func(v *Val) []string {
		return slices.DeleteFunc(v.free(), func(a string) bool { return slices.Contains(s.reduced, a) })
	}
	var most []string
	for _, v := range vs {
		if f := free(v); len(f) > len(most) {
			most = f
		}
	}
	for _, v := range vs {
		if f := free(v); !subset(f, most) {
			var all []string
			for _, a := range slices.Concat(most, f) {
				if !slices.Contains(all, a) {
					all = append(all, a)
				}
			}
			named := slices.DeleteFunc(names(all), func(a string) bool { return a == "..." })
			advice := fmt.Sprintf("To pair all positions, write `for %s:` in front", strings.Join(named, " "))
			for _, a := range all {
				if strings.HasPrefix(a, "…") && slices.Contains(named, plain(a)) {
					advice = fmt.Sprintf("The ... includes an index '%s' of the caller. List it in the signature to match it", plain(a))
				}
			}
			s.fail(at, "this combines [%s] with [%s], so neither side has every index. %s", strings.Join(names(most), " "), strings.Join(names(f), " "), advice)
		}
	}
}

// ---- expressions ----

func (s *scope) eval(e syntax.Expr) *Val { return s.note(e, s.value(e)) }

// note keeps the type of an expression for the editor.
func (s *scope) note(e syntax.Expr, v *Val) *Val {
	if s.report != nil && len(s.calls) <= 1 {
		s.report.Exprs[e] = v.in(e.At().File)
	}
	return v
}

func (s *scope) value(e syntax.Expr) *Val {
	switch e := e.(type) {
	case *syntax.Num:
		if v, err := strconv.ParseInt(e.Text, 10, 64); err == nil {
			return &Val{Node: s.g.Int(v), from: number(v)}
		}
		v, _ := strconv.ParseFloat(e.Text, 64)
		return &Val{Node: s.g.Const(v, s.mode.Compute)}
	case *syntax.Name:
		return s.name(e)
	case *syntax.Unary:
		return s.unary(e.Pos, e.Op, s.eval(e.X))
	case *syntax.Binary:
		l, r := s.eval(e.L), s.eval(e.R)
		s.beside([]syntax.Expr{e.L, e.R}, []*Val{l, r})
		return s.binary(e.Pos, e.Op, l, r)
	case *syntax.Contract:
		return s.product(e)
	case *syntax.If:
		in := s.child()
		in.chosen = true
		c, a, b := s.eval(e.Cond), in.eval(e.Then), in.eval(e.Else)
		s.beside([]syntax.Expr{e.Cond, e.Then, e.Else}, []*Val{c, a, b})
		return s.choose(e.Pos, c, a, b)
	case *syntax.Tuple:
		out := &Val{}
		for _, x := range e.Items {
			out.Items = append(out.Items, s.eval(x))
		}
		return out
	case *syntax.Array:
		return s.array(e)
	case *syntax.Field:
		return s.field(e)
	case *syntax.Gather:
		return s.gather(e)
	case *syntax.Rename:
		return s.swap(e)
	case *syntax.Reduce:
		return s.reduction(e)
	case *syntax.For:
		return s.each(e)
	case *syntax.Loop:
		return s.loop(e)
	case *syntax.Call:
		return s.call(e)
	}
	panic(fmt.Sprintf("unknown expression %T", e))
}

func (s *scope) name(e *syntax.Name) *Val {
	if c := s.coords[e.ID]; c != nil && s.vars[e.ID] == nil {
		s.used(e.Pos, e.ID+" as a number", e.ID)
		if c.at != nil {
			return &Val{Node: c.at}
		}
		return &Val{Node: s.g.Iota(c.n), Axes: []string{c.axis}}
	}
	if v := s.vars[e.ID]; v != nil {
		if s.trail != nil && s.file(s.fn.File).vars[e.ID] == v {
			s.used(e.Pos, e.ID, v.outer()...) // a constant can differ from position to position
		}
		return s.select_(e.Pos, s.settled(v))
	}
	switch e.ID {
	case "inf":
		return &Val{Node: s.g.Const(math.Inf(1), s.mode.Compute)}
	case "pi":
		return &Val{Node: s.g.Const(math.Pi, s.mode.Compute)}
	case "true", "false":
		return &Val{Node: s.g.Bool(e.ID == "true")}
	}
	for _, name := range slices.Sorted(maps.Keys(s.vars)) {
		if slices.Contains(names(s.vars[name].outer()), e.ID) {
			s.fail(e.Pos, "'%s' is an index. Write %s.%s for its length, or use it inside `for %s:`", e.ID, name, e.ID, e.ID)
		}
	}
	if s.funcs[s.homes.Key(*e)] != nil {
		s.fail(e.Pos, "'%s' is a function. Call it as %s(…)", e.ID, e.ID)
	}
	file := syntax.Name{Pos: e.Pos, ID: e.ID + "."}
	panic(&syntax.Error{Pos: e.Pos, Msg: fmt.Sprintf("unknown name '%s'%s", e.ID, s.homes.Hint(file)), Missing: &file})
}

// select_ reads a value at the coordinates that enclosing binders supply.
func (s *scope) select_(at syntax.Pos, v *Val) *Val {
	return v.each(func(x *Val) *Val {
		for i := 0; i < len(x.Axes); i++ {
			c := s.coords[x.Axes[i]]
			if c == nil {
				continue
			}
			if n := x.Node.Dims[i]; n != c.n {
				if !s.unify(n, c.n) {
					s.clash(at, x.Axes[i], n, c.n)
				}
				x = &Val{Node: s.resize(x.Node, i, c.n), Axes: x.Axes, Index: x.Index}
			}
			out := &Val{Index: x.Index}
			if c.at != nil {
				out.Node = s.g.At(x.Node, i, c.at)
				out.Axes = slices.Delete(slices.Clone(x.Axes), i, i+1)
				i--
			} else if j := slices.Index(x.Axes, c.axis); j >= 0 {
				out = s.take(x, []string{x.Axes[i]}, []*Val{{Node: s.g.Iota(x.Node.Dims[i]), Axes: []string{c.axis}}})
				i = -1
			} else {
				out.Node, out.Axes = x.Node, slices.Clone(x.Axes)
				out.Axes[i] = c.axis
			}
			x = out
		}
		return x
	})
}

// without reads an expression with some indices left unselected.
func (s *scope) without(over []string) *scope {
	c := *s
	c.coords = maps.Clone(s.coords)
	for _, n := range over {
		if old := c.coords[n]; old != nil {
			delete(c.coords, n)
			if s.vars[n] == nil {
				c.vars = maps.Clone(c.vars)
				c.vars[n] = s.name(&syntax.Name{ID: n})
			}
		}
	}
	return &c
}

// field reads w.k, or the length x.i of an index.
func (s *scope) field(e *syntax.Field) *Val {
	over := s.expand([]string{e.Name})
	v := s.entire(e.X)
	if v == nil || slices.Contains(v.Keys, e.Name) || !subset(over, v.outer()) || twice(v, over) {
		v = s.without(over).eval(e.X)
	}
	i, long := slices.Index(v.Keys, e.Name), subset(over, v.outer())
	switch {
	case v.Node == nil && v.Rec == nil:
		s.fail(e.Pos, "cannot read '.%s' from a tuple. Unpack it first, as in a, b = t", e.Name)
	case i >= 0 && long:
		s.fail(e.Pos, "'%s' is a field here and also an index. Rename one of them", e.Name)
	case i < 0 && !long && v.Rec != nil:
		s.fail(e.Pos, "%s has no field '%s'. It has %s", v.Rec, e.Name, strings.Join(v.Keys, ", "))
	case i < 0 && !long:
		s.fail(e.Pos, "this has no index '%s'. It is %s", e.Name, v)
	case long:
		s.used(e.Pos, syntax.Source(e), over...)
		n, from := int64(1), number(1)
		for _, a := range over {
			n, from = n*v.dim(a), build("*", from, s.sample.formula(v.dim(a)))
		}
		return &Val{Node: s.g.Int(n), from: from}
	}
	for _, x := range v.Items[i].leaves() {
		for _, a := range x.Axes {
			if hidden(a) && !hidden(a[1:]) {
				s.used(e.Pos, "with "+syntax.Source(e), a[1:])
			}
		}
	}
	return s.select_(e.Pos, s.reveal(e.Pos, v.Items[i]))
}

// entire is a variable or a field of one, with every index that it has, or nil for other expressions. A length is
// the same at all coordinates, so `for p: x.q` does not read x along p.
func (s *scope) entire(e syntax.Expr) *Val {
	switch e := e.(type) {
	case *syntax.Name:
		if v := s.vars[e.ID]; v != nil {
			return s.note(e, s.settled(v))
		}
	case *syntax.Field:
		if v := s.entire(e.X); v != nil {
			if i := slices.Index(v.Keys, e.Name); i >= 0 {
				return s.note(e, unveil(v.Items[i]))
			}
		}
	}
	return nil
}

// reveal makes the indices of a field visible.
func (s *scope) reveal(at syntax.Pos, v *Val) *Val {
	v = unveil(v)
	for _, a := range v.outer() {
		if twice(v, []string{a}) {
			s.fail(at, "this field has its own index '%s' and so does the record around it", plain(a))
		}
	}
	return v
}

func unveil(v *Val) *Val {
	return v.each(func(x *Val) *Val {
		out := *x
		out.Axes = make([]string, len(x.Axes))
		for i, a := range x.Axes {
			out.Axes[i] = strings.TrimPrefix(a, ".")
		}
		out.Index.name = strings.TrimPrefix(x.Index.name, ".")
		return &out
	})
}

// twice tells whether a tensor has one of these indices two times: from a record and from its field.
func twice(v *Val, over []string) bool {
	return slices.ContainsFunc(v.leaves(), func(x *Val) bool {
		return slices.ContainsFunc(over, func(a string) bool {
			i := slices.Index(x.Axes, a)
			return i >= 0 && slices.Contains(x.Axes[i+1:], a)
		})
	})
}

func hide(v *Val, keep []string) *Val {
	return v.each(func(x *Val) *Val {
		out := *x
		out.Axes = slices.Clone(x.Axes)
		for i, a := range out.Axes {
			if !slices.Contains(keep, a) {
				out.Axes[i] = "." + a
			}
		}
		if out.Index.name != "" && !slices.Contains(keep, out.Index.name) {
			out.Index.name = "." + out.Index.name
		}
		return &out
	})
}

// ---- arithmetic ----

// pair applies f to matching parts of two values. A tensor goes with every part of a record.
func (s *scope) pair(at syntax.Pos, a, b *Val, f func(a, b *Val) *Val) *Val {
	if a.Node != nil && b.Node != nil {
		return f(a, b)
	}
	if a.Node != nil {
		return b.each(func(x *Val) *Val { return f(a, x) })
	}
	if b.Node != nil {
		return a.each(func(x *Val) *Val { return f(x, b) })
	}
	if a.Rec != b.Rec || len(a.Items) != len(b.Items) {
		s.fail(at, "cannot combine %s with %s", a, b)
	}
	out := *a
	out.Items = make([]*Val, len(a.Items))
	for i := range out.Items {
		out.Items[i] = s.pair(at, a.Items[i], b.Items[i], f)
	}
	return &out
}

func (s *scope) unary(at syntax.Pos, op string, v *Val) *Val {
	return v.each(func(x *Val) *Val {
		n := x.Node
		if op == "not" {
			if n.DT != "i1" {
				s.fail(at, "'not' needs a condition, not %s", x)
			}
			return &Val{Node: s.g.Un("not", n), Axes: x.Axes}
		}
		return &Val{Node: s.g.Un("negate", s.number(n)), Axes: x.Axes}
	})
}

// number reads a condition as 0 or 1.
func (s *scope) number(n *graph.Node) *graph.Node {
	if n.DT == "i1" {
		return s.g.Convert(n, "i64")
	}
	return n
}

// match converts two tensors to a common type.
func (s *scope) match(a, b *graph.Node) (*graph.Node, *graph.Node) {
	if graph.Float(a.DT) || graph.Float(b.DT) {
		return s.g.Convert(a, s.mode.Compute), s.g.Convert(b, s.mode.Compute)
	}
	if a.DT != b.DT {
		return s.number(a), s.number(b)
	}
	return a, b
}

var compares = map[string]string{"==": "EQ", "!=": "NE", "<": "LT", "<=": "LE", ">": "GT", ">=": "GE"}

// signs are how a rule writes a comparison.
var signs = map[string]string{"==": "=", "!=": "≠", "<=": "≤", ">=": "≥"}

var arithmetic = map[string]string{"+": "add", "-": "subtract", "*": "multiply", "/": "divide", "^": "power"}

func (s *scope) binary(at syntax.Pos, op string, a, b *Val) *Val {
	if a.Node == nil && a.Rec == nil || b.Node == nil && b.Rec == nil {
		s.fail(at, "'%s' cannot take a tuple. Unpack it first, as in a, b = t", op)
	}
	s.spread(at, a, b)
	return s.pair(at, a, b, func(a, b *Val) *Val {
		axes, dims := s.join(at, a, b)
		x, y := s.arrange(a, axes, dims), s.arrange(b, axes, dims)
		out := func(n *graph.Node) *Val {
			v := &Val{Node: n, Axes: axes}
			if n.Op == "const" && !graph.Float(n.DT) {
				v.from = build(cmp.Or(signs[op], op), a.from, b.from)
			}
			return v
		}
		if op == "and" || op == "or" {
			if x.DT != "i1" || y.DT != "i1" {
				s.fail(at, "'%s' needs two conditions, not %s and %s", op, a, b)
			}
			return out(s.g.Bin(op, x, y))
		}
		x, y = s.match(x, y)
		if dir := compares[op]; dir != "" {
			return out(s.g.Cmp(dir, x, y))
		}
		x, y = s.number(x), s.number(y)
		if v, known := y.Value(); (op == "//" || op == "%") && known && v == 0 && !graph.Float(y.DT) && !s.chosen && (s.sample == nil || b.from != nil && b.from.isNumber()) {
			s.fail(at, "this divides a whole number by 0")
		}
		switch op {
		case "//":
			return out(s.floor(x, y))
		case "%":
			return out(s.modulo(x, y))
		case "/":
			x, y = s.g.Convert(x, s.mode.Compute), s.g.Convert(y, s.mode.Compute)
		}
		return out(s.g.Bin(arithmetic[op], x, y))
	})
}

// modulo takes the sign of the divisor.
func (s *scope) modulo(x, y *graph.Node) *graph.Node {
	m := s.g.Bin("remainder", x, y)
	lo, _, ok := x.Range()
	if v, isConst := y.Value(); ok && lo >= 0 && isConst && v > 0 {
		return m
	}
	zero := s.g.Fill(0, x.Dims, x.DT)
	wrong := s.g.Bin("and", s.g.Cmp("NE", m, zero), s.g.Bin("xor", s.g.Cmp("LT", m, zero), s.g.Cmp("LT", y, zero)))
	return s.g.Select(wrong, s.g.Bin("add", m, y), m)
}

func (s *scope) floor(x, y *graph.Node) *graph.Node {
	lo, _, ok := x.Range()
	if v, isConst := y.Value(); ok && lo >= 0 && isConst && v > 0 {
		return s.g.Bin("divide", x, y)
	}
	q := s.g.Bin("divide", s.g.Bin("subtract", x, s.modulo(x, y)), y)
	if graph.Float(q.DT) {
		q = s.g.Un("round_nearest_even", q)
	}
	return q
}

func (s *scope) choose(at syntax.Pos, c, a, b *Val) *Val {
	if c.Node == nil || c.Node.DT != "i1" {
		s.fail(at, "the condition is %s, not bool", c)
	}
	if a.Node == nil && a.Rec == nil && b.Node == nil && b.Rec == nil && len(a.Items) == len(b.Items) {
		out := &Val{}
		for i := range a.Items {
			out.Items = append(out.Items, s.choose(at, c, a.Items[i], b.Items[i]))
		}
		return out
	}
	s.spread(at, c, a, b)
	return s.pair(at, a, b, func(a, b *Val) *Val {
		// The branches come first so that the result keeps their layout.
		axes, dims := s.join(at, a, b, c)
		x, y := s.match(s.arrange(a, axes, dims), s.arrange(b, axes, dims))
		out := &Val{Node: s.g.Select(s.arrange(c, axes, dims), x, y), Axes: axes}
		if out.Node.DT == "i64" {
			out.Index = s.mixed(at, a, b)
		}
		if out.Node.Op == "const" {
			out.from = build("if", a.from, c.from, b.from)
		}
		return out
	})
}

// mixed is the index that positions from either of two values belong to. A plain integer can join them.
func (s *scope) mixed(at syntax.Pos, a, b *Val) position {
	p, q := a.Index, b.Index
	if p.name == "" || q.name == "" {
		return cmp.Or(p, q)
	}
	if plain(p.name) != plain(q.name) {
		s.fail(at, "this mixes positions along '%s' and '%s'", plain(p.name), plain(q.name))
	}
	s.agree(at, p, q.n)
	return position{p.name, cmp.Or(p.n, q.n)}
}

// agree wants positions to belong to an index of length n.
func (s *scope) agree(at syntax.Pos, p position, n int64) {
	if p.n == 0 || n == 0 || s.unify(p.n, n) {
		return
	}
	if s.sample != nil {
		s.fail(at, "these positions are for another length of '%[1]s'. Assert that the two are equal, or add the start of a slice such as x{%[1]s[1:]}", plain(p.name))
	}
	s.fail(at, "these positions are for %[2]d entries along '%[1]s', but there are %[3]d here. Add the start of a slice such as x{%[1]s[1:]}", plain(p.name), p.n, n)
}

var builtins = map[string]string{
	"exp": "exponential", "log": "log", "sqrt": "sqrt", "sin": "sine", "cos": "cosine", "tan": "tan", "tanh": "tanh",
	"abs": "abs", "erf": "erf", "floor": "floor", "ceil": "ceil", "round": "round_nearest_even", "sign": "sign", "stopgrad": "stop",
}

// Builtins are the names of the elementwise functions.
var Builtins = slices.Sorted(maps.Keys(builtins))

func (s *scope) builtin(fn string, v *Val) *Val {
	return v.each(func(x *Val) *Val {
		op, n := builtins[fn], s.number(x.Node)
		switch op {
		case "stop":
			return &Val{Node: s.g.Stop(x.Node), Axes: x.Axes, Index: x.Index}
		case "floor", "ceil", "round_nearest_even":
			if graph.Float(n.DT) {
				n = s.g.Convert(s.g.Un(op, n), "i64")
			}
			return &Val{Node: n, Axes: x.Axes}
		}
		if graph.Float(n.DT) || op != "abs" && op != "sign" {
			n = s.g.Convert(n, s.mode.Compute)
		}
		return &Val{Node: s.g.Un(op, n), Axes: x.Axes}
	})
}

// array is [i d: [a, b], [c, e]]. The items combine like operands, and the new indices lead.
func (s *scope) array(e *syntax.Array) *Val {
	over := e.Over[0]
	if !e.Row {
		s.used(e.Pos, "["+strings.Join(e.Over, " ")+": …]", e.Over...)
	}
	if s.groups[over] != nil {
		s.fail(e.Pos, "'%s' can stand for several indices, so it cannot list items. Declare it without parentheses to use it", over)
	}
	if slices.Contains(e.Over[1:], over) {
		s.fail(e.Pos, "index '%s' appears twice", over)
	}
	in := s.without([]string{over})
	in.reduced = append(slices.Clone(s.reduced), over) // items can have different entries along it
	var items []*Val
	sizes, total, single := []int64{}, number(0), int64(0)
	for i, x := range e.Items {
		v := in.eval(x)
		if v.Node == nil && v.Rec == nil {
			s.fail(x.At(), "an array cannot hold a tuple")
		}
		if i > 0 && v.Rec != items[0].Rec {
			s.fail(x.At(), "this is %s, but the first item is %s", v, items[0])
		}
		if row, ok := x.(*syntax.Array); ok && row.Row && i > 0 {
			if d := row.Over[0]; !s.unify(v.dim(d), items[0].dim(d)) {
				s.fail(x.At(), "this row has another length along '%s' than the first one", d)
			}
		}
		items = append(items, v)
		if v.has(over) {
			sizes = append(sizes, v.dim(over))
			total = build("+", total, s.sample.formula(v.dim(over)))
		} else {
			sizes, single = append(sizes, 1), single+1
		}
	}
	in.spread(e.Pos, items...)
	out := s.stack(e, items, sizes)
	if n := out.dim(over); s.sample != nil && single < int64(len(items)) {
		s.sample.sums[n] = append(s.sample.sums[n], sizes...)
	}
	s.sample.learn(out.dim(over), build("+", total, number(single)))
	return s.select_(e.Pos, out)
}

// stack puts the items of an array one after the other, or each field of them. Each has as many entries as `sizes` says.
func (s *scope) stack(e *syntax.Array, items []*Val, sizes []int64) *Val {
	if items[0].Rec != nil {
		out := *items[0]
		out.Items = make([]*Val, len(out.Items))
		for i := range out.Items {
			var field []*Val
			for _, v := range items {
				field = append(field, v.Items[i])
			}
			out.Items[i] = s.stack(e, field, sizes)
		}
		return &out
	}
	// Give the index another name in every item, since only the others have to agree.
	over, parts := e.Over[0], make([]*Val, len(items))
	own := func(i int) string { return fmt.Sprintf("%s|[%d", over, i) }
	out, dt := &Val{}, "i1"
	for i, v := range items {
		x := *v
		if x.Axes = slices.Clone(v.Axes); slices.Contains(x.Axes, over) {
			x.Axes[slices.Index(x.Axes, over)] = own(i)
		}
		if graph.Float(v.Node.DT) {
			dt = s.mode.Compute
		} else if v.Node.DT == "i64" && dt == "i1" {
			dt = "i64"
		}
		parts[i], out.Index = &x, s.mixed(e.Pos, out, v)
	}
	// The new index stays where the widest item has it, and otherwise comes first.
	axes, dims := s.join(e.Pos, parts...)
	at := -1
	for i := 0; i < len(axes); i++ {
		if strings.HasPrefix(axes[i], over+"|[") {
			if at < 0 {
				at = i
			}
			axes, dims = slices.Delete(axes, i, i+1), slices.Delete(dims, i, i+1)
			i--
		}
	}
	at = max(at, 0)
	var nodes []*graph.Node
	for i, x := range parts {
		nodes = append(nodes, s.g.Convert(s.arrange(x, slices.Insert(slices.Clone(axes), at, own(i)), slices.Insert(slices.Clone(dims), at, sizes[i])), dt))
	}
	out.Node, out.Axes = s.g.Concat(nodes, at), slices.Insert(axes, at, over)
	return out
}

// product is x *d y.
func (s *scope) product(e *syntax.Contract) *Val {
	over := s.expand(e.Over)
	text := "*" + e.Over[0]
	if len(e.Over) > 1 {
		text = "*{" + strings.Join(e.Over, " ") + "}"
	}
	s.used(e.Pos, text, over...)
	in := s.without(over)
	a, b := in.eval(e.L), in.eval(e.R)
	if a.Node == nil && a.Rec == nil || b.Node == nil && b.Rec == nil {
		s.fail(e.Pos, "'*%s' cannot take a tuple. Unpack it first, as in a, b = t", strings.Join(e.Over, " "))
	}
	for _, o := range over {
		for _, v := range []*Val{a, b} {
			if !v.has(o) {
				s.fail(e.Pos, "*%s needs index '%s' on both sides, but one is %s", strings.Join(e.Over, " "), plain(o), v)
			}
		}
	}
	return s.pair(e.Pos, a, b, func(a, b *Val) *Val {
		s.join(e.Pos, a, b)
		sizes := make([]int64, len(over))
		for i, o := range over {
			sizes[i] = a.dim(o)
		}
		return s.sum(e.Pos, []*Val{a, b}, over, sizes)
	})
}

// ---- binders ----

// whole reads a length from the source.
func (s *scope) whole(e syntax.Expr, index string) int64 {
	v := s.eval(e)
	if v.Node == nil || v.Node.Op != "const" || v.Node.DT != "i64" {
		s.fail(e.At(), "the length of '%s' must be an integer known when compiling. Pass integer arguments with --static", index)
	}
	n := v.Node.I
	if n < 0 && s.sample != nil {
		s.never(e.At(), n, "the length of '%s' is always negative", index)
	} else if n < 0 {
		s.fail(e.At(), "the length of '%s' would be %d", index, n)
	}
	return s.sample.follow(n, v.from)
}

// size is how long the index of a `for` or loop is: as the source says, or as the arrays that the body reads along it.
// If it reads none, all arrays here that have the index have to agree.
func (s *scope) size(at syntax.Pos, word, index string, given syntax.Expr, body *syntax.Block) int64 {
	if s.groups[index] != nil {
		s.fail(at, "'%s' can stand for several indices, so it has no coordinate. Declare it without parentheses to use one", index)
	}
	if given != nil {
		n := s.whole(given, index)
		s.spare(given.At(), index, n, body)
		return n
	}
	if n := s.read(index, -1, body); n >= 0 {
		return n
	}
	n, from := s.around(index)
	switch len(from) {
	case 0:
		s.fail(at, "no array here has an index '%s', so its length is unknown. Write it, as in `%s %[1]s < 3`", index, word)
	case 2:
		s.fail(at, "'%s' could be as long as in %s or in %s. Write which, as in `%s %[1]s < %[2]s.%[1]s`", index, from[0], from[1], word)
	}
	s.used(at, word+" "+index, index)
	return n
}

// read is how long an index is in the arrays that a body reads along it, or -1. If several do, it prefers a length.
func (s *scope) read(index string, prefer int64, body *syntax.Block) int64 {
	quiet := *s.Compiler
	quiet.report, quiet.probes, quiet.drawn = nil, nil, nil
	in := s.child()
	in.Compiler, in.trail = &quiet, nil
	delete(in.coords, index)
	r := &reader{index, prefer, -1}
	r.block(in, body)
	return r.size
}

// around is how long an index is in the variables that have it, with the name of one. If two differ, it names both.
func (s *scope) around(index string) (n int64, from []string) {
	for _, name := range slices.Sorted(maps.Keys(s.vars)) {
		for _, x := range s.settled(s.vars[name]).leaves() {
			if i := slices.Index(x.Axes, index); i >= 0 && from == nil {
				n, from = x.Node.Dims[i], []string{name}
			} else if i >= 0 && x.Node.Dims[i] != n {
				return -1, append(from, name)
			}
		}
	}
	return n, from
}

// spare notes whether a loop would be as long without its limit. That has to hold each time it is checked.
func (s *scope) spare(limit syntax.Pos, index string, n int64, body *syntax.Block) {
	if s.report == nil || len(s.calls) > 1 {
		return
	}
	found := s.read(index, n, body)
	if found < 0 {
		if m, from := s.around(index); len(from) == 1 {
			found = m
		}
	}
	old, seen := s.report.Spare[limit]
	s.report.Spare[limit] = found == n && (old || !seen)
}

// each is `for i j: body`. The named axes lead the result.
func (s *scope) each(e *syntax.For) *Val {
	in, back := s.child(), map[string]string{}
	dims := make([]int64, len(e.Over))
	for i, n := range e.Over {
		if slices.Contains(e.Over[:i], n) {
			s.fail(e.Pos, "index '%s' appears twice", n)
		}
		dims[i] = s.size(e.Pos, "for", n, e.Sizes[i], e.Body)
		s.binders++
		axis := fmt.Sprintf("%s#%d", n, s.binders)
		in.coords[n] = &coord{axis: axis, n: dims[i]}
		in.within = append(slices.Clone(in.within), under{name: n, level: len(s.calls), axis: axis, n: dims[i]})
		delete(in.vars, n)
		back[axis] = n
	}
	v := in.block(e.Body).each(func(x *Val) *Val {
		for _, a := range x.Axes {
			if slices.Contains(e.Over, a) {
				s.fail(e.Pos, "the body has its own index '%s' besides the coordinate `for %s` binds", a, a)
			}
		}
		return s.order(x.rename(back), e.Over, dims)
	})
	return s.select_(e.Pos, v)
}

func (s *scope) block(b *syntax.Block) *Val {
	for _, st := range b.Stmts {
		s.statement(st)
	}
	return s.eval(b.Result)
}

func (s *scope) statement(st syntax.Stmt) {
	switch st := st.(type) {
	case *syntax.Assert:
		s.assert(st.Cond)
	case *syntax.Assign:
		s.assign(st)
	}
}

// assert checks a condition on lengths. It tells whether that holds.
func (s *scope) assert(e syntax.Expr) bool {
	if b, ok := e.(*syntax.Binary); ok && b.Op == "and" {
		l, r := s.assert(b.L), s.assert(b.R)
		return l && r
	} else if ok && b.Op == "==" {
		l, r := s.eval(b.L), s.eval(b.R)
		if l.Node != nil && r.Node != nil && l.Node.Op == "const" && r.Node.Op == "const" && l.Node.DT == "i64" && r.Node.DT == "i64" {
			s.sample.equal(l.from, r.from, true)
			if s.sample.stand(l.Node.I, l.from) == s.sample.stand(r.Node.I, r.from) || s.unify(l.Node.I, r.Node.I) {
				return true
			}
			if s.sample == nil {
				s.fail(b.Pos, "this assertion fails: %d is not %d", l.Node.I, r.Node.I)
			} else if s.sample.torn(l.Node.I) || s.sample.torn(r.Node.I) {
				s.fail(b.Pos, "this contradicts what the function does with these lengths")
			}
			s.never(b.Pos, l.Node.I-r.Node.I, "this assertion always fails")
			return false
		}
	}
	v := s.eval(e)
	if v.Node == nil || v.Node.DT != "i1" {
		s.fail(e.At(), "assert needs a condition, not %s", v)
	}
	s.sample.law(v.from, true)
	c, ok := v.Node.Value()
	if !ok {
		s.fail(e.At(), "this depends on data. An assertion can only check lengths and other integers known when compiling")
	} else if c != 0 {
		return true
	} else if s.sample == nil {
		s.fail(e.At(), "this assertion fails")
	}
	if b, ok := e.(*syntax.Binary); ok {
		// A comparison always fails if both sides are always as far apart.
		if l, r := s.eval(b.L), s.eval(b.R); l.Node != nil && r.Node != nil && l.Node.Op == "const" && r.Node.Op == "const" && l.Node.DT == "i64" && r.Node.DT == "i64" {
			s.never(b.Pos, l.Node.I-r.Node.I, "this assertion always fails")
		}
	} else if n, ok := e.(*syntax.Name); ok && n.ID == "false" {
		s.fail(e.At(), "this assertion always fails")
	}
	return false
}

// claim checks an assertion about the result. The checker expects it to hold for all lengths that fulfil what the
// function needs, and can only tell if its made-up ones do.
func (s *scope) claim(e syntax.Expr) {
	b1 := s.sample != nil && len(s.sample.misses) == 0
	if held := s.assert(e); b1 {
		s.sample.broken[e.At()] = !held
	}
}

// never reports something that is wrong with every set of made-up lengths, by the same amount.
func (s *scope) never(at syntax.Pos, amount int64, format string, args ...any) {
	if s.sample.missed(fmt.Sprint(s.path, at, amount)) {
		s.fail(at, format, args...)
	}
}

// named is the same scope for the value of one name, which joins the path.
func (s *scope) named(n string) *scope {
	in := *s
	in.path = append(slices.Clone(s.path), n)
	in.mode = s.plan.Mode(in.path, s.mode)
	return &in
}

func (s *scope) assign(st *syntax.Assign) {
	saved, prevLoc := s.mode, s.g.Loc
	defer func() { s.mode, s.g.Loc = saved, prevLoc }()
	if first := st.Targets[0]; len(st.Targets) == 1 && st.Over == nil {
		in := s.named(first.ID)
		s.g.Loc = strings.Join(in.path, "/")
		v := in.eval(st.Value)
		s.mode = in.mode
		s.set(first, v, false)
		return
	}
	in := s.named(st.Targets[0].ID) // the path takes the first name
	if st.Over == nil {
		in.mode = saved // but a precision rule for a part of a tuple covers only its storage
	}
	s.g.Loc = strings.Join(in.path, "/")
	var v *Val
	if st.Over != nil {
		v = in.unpack(st)
	} else {
		v = in.eval(st.Value)
	}
	if v.Node != nil || v.Rec != nil || len(v.Items) != len(st.Targets) {
		hint := ""
		if axes := names(v.outer()); v.Node != nil && len(axes) > 0 {
			var left []string
			for _, t := range st.Targets {
				left = append(left, t.ID)
			}
			hint = fmt.Sprintf(". Say along which index, as in [%s: %s] = x", axes[len(axes)-1], strings.Join(left, ", "))
		}
		s.fail(st.Pos, "%d names cannot unpack %s%s", len(st.Targets), v, hint)
	}
	for i, t := range st.Targets {
		s.g.Loc = strings.Join(append(slices.Clone(s.path), t.ID), "/")
		s.mode = s.plan.Mode(append(s.path, t.ID), saved)
		s.set(t, v.Items[i], st.Over == nil || i > 0)
	}
}

// unpack gives the entries of a tensor along st.Over as a tuple, the last index moving fastest.
func (s *scope) unpack(st *syntax.Assign) *Val {
	s.used(st.Pos, "["+strings.Join(st.Over, " ")+": …] =", st.Over...)
	x := s.without(st.Over).eval(st.Value)
	for i, a := range st.Over {
		switch {
		case s.groups[a] != nil:
			s.fail(st.Pos, "'%s' can stand for several indices, so it cannot be unpacked", a)
		case slices.Contains(st.Over[:i], a):
			s.fail(st.Pos, "index '%s' appears twice", a)
		case !x.has(a):
			s.fail(st.Pos, "this has no index '%s' to unpack. It is %s", a, x)
		}
		n := int64(st.Sizes[i])
		s.sample.learn(n, number(n))
		x = s.long(st.Pos, "unpacking", x, a, a, n)
	}
	out := &Val{}
	for n := range st.Targets {
		at := make([]*Val, len(st.Over))
		for i := len(at) - 1; i >= 0; i-- {
			at[i] = &Val{Node: s.g.Int(int64(n % st.Sizes[i]))}
			n /= st.Sizes[i]
		}
		out.Items = append(out.Items, x.each(func(x *Val) *Val { return s.take(x, st.Over, at) }))
	}
	return out
}

// set names a value and records what the editor and the probes want to know.
func (s *scope) set(n syntax.Name, v *Val, storage bool) {
	if s.coords[n.ID] != nil {
		s.fail(n.Pos, "'%s' is a coordinate here", n.ID)
	}
	if old, ok := s.given[n.ID]; ok {
		s.fail(n.Pos, "'%s' already has a value from line %d. Use another name", n.ID, old.Line)
	}
	s.given[n.ID] = n.Pos
	v = s.store(v)
	s.vars[n.ID] = v
	s.record(n, v, storage)
	path := append(slices.Clone(s.path), n.ID)
	s.visitVal(path, "variable", n.Pos, v)
	s.probe(path, n.Pos, v)
}

// store rounds the floating parts of a value to the storage format.
func (s *scope) store(v *Val) *Val {
	if !s.plan.Rounds {
		return v
	}
	return v.each(func(x *Val) *Val {
		out := *x
		if graph.Float(x.Node.DT) {
			out.Node = s.g.Store(x.Node, s.mode.Storage)
		}
		return &out
	})
}

// reduction is sum{i} x and the other builtin reductions. Unlike `for`, a reduction
// leaves index i on the values in its body, so sum{i} f(x) can pass all of x.
func (s *scope) reduction(e *syntax.Reduce) *Val {
	axes := s.expand(e.Over)
	s.used(e.Pos, e.Op+"{"+strings.Join(e.Over, " ")+"}", axes...)
	in := s.child()
	in.reduced = append(slices.Clone(s.reduced), axes...)
	for i, a := range axes {
		if slices.Contains(axes[:i], a) {
			s.fail(e.Pos, "index '%s' appears twice", plain(a))
		}
		delete(in.coords, a)
	}
	single := e.Op == "argmax" || e.Op == "argmin" || e.Op == "argsort"
	if single && len(axes) != 1 {
		s.fail(e.Pos, "%s works on one index", e.Op)
	}
	body := in.eval(e.X)
	if body.Node == nil && body.Rec == nil {
		s.fail(e.Pos, "%s cannot reduce a tuple", e.Op)
	}
	sizes := make([]int64, len(axes))
	for i, a := range axes {
		if !body.has(a) {
			s.fail(e.Pos, "this has no index '%s' for %s. It is %s", plain(a), e.Op, body)
		}
		sizes[i] = body.dim(a)
	}
	return body.each(func(x *Val) *Val {
		switch e.Op {
		case "any":
			if x.Node.DT == "i1" {
				if r := s.best(e.Pos, "maximum", x, &Val{Node: s.g.Int(1)}, axes, "i64"); r != nil {
					return &Val{Node: s.g.Cmp("EQ", r.Node, s.g.Fill(1, r.Node.Dims, "i64")), Axes: r.Axes}
				}
			}
		case "sum":
			return s.sum(e.Pos, []*Val{x}, axes, sizes)
		case "mean":
			n := int64(1)
			for _, d := range sizes {
				n *= d
			}
			f := &Val{Node: s.g.Convert(x.Node, s.mode.Compute), Axes: x.Axes}
			r := s.sum(e.Pos, []*Val{f}, axes, sizes)
			return &Val{Node: s.g.Bin("divide", r.Node, s.g.Fill(float64(n), r.Node.Dims, r.Node.DT)), Axes: r.Axes}
		case "prod":
			return s.prod(x, axes, sizes)
		}
		x = s.order(x, axes, sizes)
		drop := make([]int, len(axes))
		for i := range drop {
			drop[i] = i
		}
		rest := x.Axes[len(axes):]
		switch e.Op {
		case "argmax", "argmin":
			if sizes[0] == 0 {
				s.fail(e.Pos, "%s needs at least one entry", e.Op)
			}
			op := map[string]string{"argmax": "maximum", "argmin": "minimum"}[e.Op]
			return &Val{Node: s.g.Winner(op, s.number(x.Node), 0), Axes: rest, Index: position{axes[0], sizes[0]}}
		case "argsort":
			return s.select_(e.Pos, &Val{Node: s.g.Argsort(s.number(x.Node), 0), Axes: x.Axes, Index: position{axes[0], sizes[0]}})
		case "any", "all":
			if x.Node.DT != "i1" {
				s.fail(e.Pos, "%s needs conditions, not %s", e.Op, body)
			}
			return &Val{Node: s.g.Reduce(map[string]string{"any": "or", "all": "and"}[e.Op], x.Node, drop), Axes: rest}
		}
		op, dt := map[string]string{"max": "maximum", "min": "minimum"}[e.Op], x.Node.DT
		if dt == "i1" {
			dt = "i64"
		} else if graph.Float(dt) {
			dt = s.mode.Accumulate
		}
		// max{e} (x if at == v else -inf) keeps one maximum per v.
		if n := s.strip(x); n.Node.Op == "select" {
			if v, ok := n.Node.In[2].Value(); ok && v == graph.Start(op, n.Node.DT) {
				if r := s.best(e.Pos, op, &Val{Node: n.Node.In[0], Axes: n.Axes}, &Val{Node: n.Node.In[1], Axes: n.Axes}, axes, dt); r != nil {
					r.Index = x.Index
					return r
				}
			}
		}
		r := s.reduce(op, x, axes, dt)
		r.Index = x.Index // the last of some positions is a position
		return r
	})
}

// prod multiplies halves together, which keeps gradients exact when an entry is zero.
func (s *scope) prod(x *Val, over []string, sizes []int64) *Val {
	x = s.order(x, over, sizes)
	n := s.number(x.Node)
	if graph.Float(n.DT) {
		n = s.g.Convert(n, s.mode.Compute)
	}
	all := int64(1)
	for _, d := range sizes {
		all *= d
	}
	rest := n.Dims[len(over):]
	n = s.g.Reshape(n, slices.Concat([]int64{all}, rest))
	if all == 0 {
		return &Val{Node: s.g.Fill(1, rest, n.DT), Axes: x.Axes[len(over):]}
	}
	for all > 1 {
		half := all / 2
		p := s.g.Bin("multiply", s.g.SliceAxis(n, 0, 0, half), s.g.SliceAxis(n, 0, half, 2*half))
		if all%2 == 1 {
			p = s.g.Concat([]*graph.Node{p, s.g.SliceAxis(n, 0, all-1, all)}, 0)
		}
		n, all = p, half+all%2
	}
	n = s.g.Reshape(n, rest)
	if graph.Float(n.DT) {
		n = s.g.Convert(n, s.mode.Accumulate)
	}
	return &Val{Node: n, Axes: x.Axes[len(over):]}
}

// ---- indexing ----

func (s *scope) gather(e *syntax.Gather) *Val {
	targets := make([]string, len(e.Items))
	at := make([]*Val, len(e.Items))
	for i, it := range e.Items {
		if s.groups[it.Index] != nil {
			s.fail(it.Pos, "'%s' can stand for several indices, so it cannot select one position", it.Index)
		}
		if slices.Contains(targets[:i], it.Index) {
			s.fail(it.Pos, "index '%s' is selected twice", it.Index)
		}
		s.used(it.Pos, "["+it.Index+"=…]", it.Index)
		targets[i], at[i] = it.Index, s.eval(it.X)
		v := at[i]
		if v.Node == nil || v.Node.DT != "i64" {
			s.fail(it.Pos, "a position must be an integer, not %s", v)
		}
		if i := v.Index.name; i != "" && plain(i) != it.Index && len(names([]string{i})) > 0 {
			s.fail(it.Pos, "these positions are for index '%s', not '%s'", plain(i), it.Index)
		}
	}
	x := s.without(targets).eval(e.X)
	for i, t := range targets {
		if !x.has(t) {
			s.fail(e.Items[i].Pos, "this has no index '%s' to select. It is %s", t, x)
		}
	}
	return s.select_(e.Pos, x.each(func(x *Val) *Val {
		for i, t := range targets {
			s.agree(e.Items[i].Pos, at[i].Index, x.dim(t))
			s.reach(e.Items[i].Pos, at[i].Node, t, x.dim(t))
		}
		return s.take(x, targets, at)
	}))
}

// limit notes that positions, if they are an input or a part of it, have to lie below n.
func (c *Compiler) limit(p *graph.Node, n int64) {
	for p.Op == "convert" || p.Op == "slice" || p.Op == "at" || p.Op == "reshape" || p.Op == "transpose" || p.Op == "broadcast" {
		p = p.In[0]
	}
	i := slices.Index(c.args, p)
	if i < 0 || i >= len(c.inputs) || c.inputs[i].Index == "" {
		return
	}
	if l := &c.inputs[i]; l.Count == 0 || n < l.Count {
		l.Count = n
	}
}

// reach rejects positions that are all outside index t of length n.
func (s *scope) reach(at syntax.Pos, p *graph.Node, t string, n int64) {
	s.limit(p, n)
	if slices.Contains(p.Dims, 0) {
		return
	}
	if n == 0 && s.sample == nil {
		s.fail(at, "index '%s' is empty, so it has no position to select", plain(t))
	}
	lo, hi, ok := p.Range()
	if !ok || lo < n && hi >= 0 {
		return
	}
	if s.sample == nil {
		s.fail(at, "position %d is outside index '%s' of length %d", lo, plain(t), n)
	}
	miss := lo - n
	if hi < 0 {
		miss = hi
	}
	s.never(at, miss, "this position is always outside index '%s'", plain(t))
}

// take reads a tensor at one position per target axis, all at once.
func (s *scope) take(x *Val, targets []string, at []*Val) *Val {
	if len(targets) > 1 {
		// Selections that amount to slices need no joint lookup.
		out, seen := x, []string{}
		for i, t := range targets {
			clash := slices.ContainsFunc(at[i].Axes, func(a string) bool {
				return slices.Contains(targets, a) || slices.Contains(seen, a) || slices.Contains(x.Axes, a)
			})
			if clash {
				out = nil
				break
			}
			seen = append(seen, at[i].Axes...)
			out = s.take(out, []string{t}, at[i:i+1])
			if s.strip(out).Node.Op == "gather" {
				out = nil
				break
			}
		}
		if out != nil {
			return out
		}
	}
	axes, dims := s.join(syntax.Pos{}, at...)
	var batch, free, rest []string
	var batchDims, freeDims []int64
	for i, a := range axes {
		if slices.Contains(x.Axes, a) && !slices.Contains(targets, a) {
			batch, batchDims = append(batch, a), append(batchDims, dims[i])
		} else {
			free, freeDims = append(free, a), append(freeDims, dims[i])
		}
	}
	first := slices.Concat(batch, targets)
	src := s.order(x, first, slices.Concat(batchDims, func() (d []int64) {
		for _, t := range targets {
			d = append(d, x.dim(t))
		}
		return
	}()))
	rest = src.Axes[len(first):]
	idx := make([]*graph.Node, len(at))
	for i, v := range at {
		idx[i] = s.arrange(v, slices.Concat(batch, free), slices.Concat(batchDims, freeDims))
	}
	return &Val{Node: s.g.Gather(src.Node, idx, len(batch)), Axes: slices.Concat(batch, free, rest), Index: x.Index}
}

// swap is x{old → new}, including joined x{(f g) → e} and split x{e → (f g)} indices and slices x{p[5:10]}.
func (s *scope) swap(e *syntax.Rename) *Val {
	var from, to [][]string
	var ends [][2]*Val
	var gone []string
	for _, it := range e.Items {
		from, to = append(from, s.expand(it.Old)), append(to, s.expand(it.New))
		s.ordered(it.Pos, from[len(from)-1])
		s.ordered(it.Pos, to[len(to)-1])
		for _, a := range from[len(from)-1] {
			if slices.Contains(gone, a) {
				s.fail(it.Pos, "this takes index '%s' twice. Use x{%[1]s → a} and x{%[1]s → b} for two arrays", plain(a))
			}
			gone = append(gone, a)
		}
		ends = append(ends, [2]*Val{s.end(it.From), s.end(it.To)})
		if it.Slice {
			text := it.Old[0] + "[…]"
			if it.New[0] != it.Old[0] {
				text += " → " + it.New[0]
			}
			s.used(it.Pos, "{"+text+"}", slices.Concat(from[len(from)-1], to[len(to)-1])...)
			for _, x := range [][]string{it.Old, it.New} {
				if len(s.expand(x)) != 1 {
					s.fail(it.Pos, "a slice needs one index, but '%s' stands for a group", x[0])
				}
			}
		} else if len(it.Old) == 1 && len(it.New) == 1 {
			for i, a := range from[len(from)-1] {
				if new := to[len(to)-1]; i < len(new) {
					s.rename(it.Pos, a, new[i])
				}
			}
		} else {
			group := func(over []string) string {
				if len(over) == 1 {
					return over[0]
				}
				return "(" + strings.Join(over, " ") + ")"
			}
			s.used(it.Pos, "{"+group(it.Old)+" → "+group(it.New)+"}", slices.Concat(from[len(from)-1], to[len(to)-1])...)
		}
	}
	v := s.without(gone).eval(e.X)
	sizes := make([][]int64, len(e.Items))
	for i, it := range e.Items {
		sizes[i] = s.parts(it)
		for _, a := range from[i] {
			if !v.has(a) {
				s.fail(it.Pos, "this has no index '%s' to rename. It is %s", plain(a), v)
			}
		}
		if len(from[i]) > 1 && len(to[i]) > 1 {
			s.fail(it.Pos, "join or split indices one group at a time, as in x{(f g) → e} or x{e → (f g)}")
		}
	}
	return s.select_(e.Pos, v.each(func(x *Val) *Val {
		out := &Val{Node: x.Node, Axes: slices.Clone(x.Axes), Index: x.Index}
		for i := range from {
			// Positions along p stay positions along p in a slice.
			if len(from[i]) == 1 && from[i][0] == x.Index.name && len(to[i]) == 1 && !e.Items[i].Slice {
				out.Index.name = to[i][0]
			}
		}
		for i := range from {
			if e.Items[i].Slice {
				s.slice(e.Items[i].Pos, out, from[i][0], ends[i][0], ends[i][1])
			}
			s.regroup(e.Items[i].Pos, out, from[i], to[i], sizes[i])
		}
		for i, a := range out.Axes {
			out.Axes[i] = strings.TrimPrefix(a, "\x00")
		}
		for i, a := range out.Axes {
			if slices.Contains(out.Axes[:i], a) {
				s.fail(e.Pos, "this would have index '%s' twice", plain(a))
			}
		}
		return out
	}))
}

// end reads one end of a slice, or nil if it is left out.
func (s *scope) end(e syntax.Expr) *Val {
	if e == nil {
		return nil
	}
	v := s.eval(e)
	if v.Node == nil || v.Node.Op != "const" || v.Node.DT != "i64" {
		s.fail(e.At(), "the ends of a slice must be integers known when compiling. Its start can depend on data in `for q < 3: x[p=start + q]`")
	}
	return v
}

// slice keeps the entries of an index from one position up to another.
func (s *scope) slice(at syntax.Pos, x *Val, axis string, lo, hi *Val) {
	i := slices.Index(x.Axes, axis)
	if i < 0 {
		return
	}
	n := x.Node.Dims[i]
	all := s.sample.formula(n)
	if lo == nil {
		lo = &Val{Node: s.g.Int(0), from: number(0)}
	}
	if hi == nil {
		hi = &Val{Node: s.g.Int(n), from: all}
	} else if hi.from != nil && all != nil && !strings.Contains(hi.from.String(), all.String()) && !(all.op == "+" && contains(all.parts, hi.from)) {
		s.sample.law(build("≥", all, hi.from), true)
	}
	from, to, p := lo.Node.I, hi.Node.I, plain(axis)
	for _, c := range []struct {
		by   int64
		text string
	}{
		{-from, "this slice starts at -%d. Count from the end with x." + p + " - %[1]d"},
		{-to, "this slice ends at -%d. Count from the end with x." + p + " - %[1]d"},
		{from - to, "this slice ends %d before it starts"},
		{to - n, "this slice ends %d past the end of '" + p + "'"},
	} {
		if c.by > 0 && s.sample == nil {
			s.fail(at, c.text, c.by)
		} else if c.by > 0 {
			s.never(at, c.by, c.text, c.by)
		}
	}
	size := s.sample.follow(to-from, build("-", hi.from, lo.from))
	if s.sample != nil && to == n {
		s.sample.sums[size] = append(s.sample.sums[size], n)
	}
	if from < 0 || to > n || size != to-from { // made-up lengths
		x.Node = s.resize(x.Node, i, size)
	} else {
		x.Node = s.g.SliceAxis(x.Node, i, from, to)
	}
}

// parts are the lengths of the new indices in x{e → (f g<4)}, or -1 where the source gives none.
// A group (i) has several, so it takes them from an array that has these indices, as in (i<y.i).
func (s *scope) parts(it syntax.Swap) (out []int64) {
	for i, n := range it.New {
		over := s.expand([]string{n})
		switch size, isField := it.Sizes[i].(*syntax.Field); {
		case it.Sizes[i] == nil:
			out = append(out, slices.Repeat([]int64{-1}, len(over))...)
		case s.groups[n] == nil:
			out = append(out, s.whole(it.Sizes[i], n))
		case !isField || size.Name != n:
			s.fail(it.Sizes[i].At(), "'%s' can stand for several indices. Take their lengths from an array, as in (%[1]s<x.%[1]s)", n)
		default:
			s.eval(size)
			v := s.without(over).eval(size.X)
			for _, a := range over {
				out = append(out, v.dim(a))
			}
		}
	}
	return out
}

// regroup replaces the axes `from` by `to`, marked with \x00 so that swaps do not chain.
func (s *scope) regroup(at syntax.Pos, x *Val, from, to []string, dims []int64) {
	first := slices.Index(x.Axes, from[0])
	n := int64(1)
	if len(from) > 1 {
		var axes []string
		var dims []int64
		for i, a := range x.Axes {
			if i == first {
				for _, f := range from {
					axes, dims = append(axes, f), append(dims, x.dim(f))
					n *= x.dim(f)
				}
			} else if !slices.Contains(from, a) {
				axes, dims = append(axes, a), append(dims, x.Node.Dims[i])
			}
		}
		var lengths []int64
		for _, f := range from {
			lengths = append(lengths, x.dim(f))
		}
		if s.sample != nil {
			s.sample.joins[n] = lengths
			s.sample.learn(n, s.sample.product(lengths...))
		}
		first = slices.Index(axes, from[0])
		node := s.arrange(x, axes, dims)
		x.Node = s.g.Reshape(node, slices.Concat(dims[:first], []int64{n}, dims[first+len(from):]))
		x.Axes = slices.Concat(axes[:first], []string{"\x00" + to[0]}, axes[first+len(from):])
		return
	}
	if len(to) == 1 {
		x.Axes[first] = "\x00" + to[0]
		return
	}
	// Split an index. One of the new lengths may follow from the others.
	n, dims = x.Node.Dims[first], slices.Clone(dims)
	known, missing := int64(1), -1
	for i, t := range to {
		if dims[i] >= 0 {
			known *= dims[i]
		} else if missing < 0 {
			missing = i
		} else {
			s.fail(at, "the lengths of '%s' and '%s' are unknown. Give one, as in x{%s → (%s %s<4)}", plain(to[missing]), plain(t), plain(from[0]), plain(to[missing]), plain(t))
		}
	}
	if missing >= 0 {
		if size, ok := s.sample.split(n, slices.Delete(slices.Clone(dims), missing, missing+1)...); ok {
			n = known * size
		} else if known == 0 || n%known != 0 {
			if !s.fit(n, dims, known, 192) {
				s.fail(at, "an index of length %d cannot be split into parts of length %d", n, known)
			}
			n = known * 192
		}
		dims[missing] = n / known
	} else if known != n {
		if s.sample != nil && s.sample.tracer != nil {
			whole := s.sample.product(dims...)
			s.sample.learn(known, whole)
			s.sample.equal(s.sample.formula(n), whole, false)
		}
		if !s.fit(n, dims, known, 1) {
			s.fail(at, "index '%s' has length %d, but %s has %d positions", plain(from[0]), n, strings.Join(names(to), " × "), known)
		}
		n = known
	}
	x.Node = s.resize(x.Node, first, n)
	x.Node = s.g.Reshape(x.Node, slices.Concat(x.Node.Dims[:first], dims, x.Node.Dims[first+1:]))
	mark := make([]string, len(to))
	for i, t := range to {
		mark[i] = "\x00" + t
	}
	x.Axes = slices.Concat(x.Axes[:first], mark, x.Axes[first+1:])
}
