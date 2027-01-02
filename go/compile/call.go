package compile

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strings"

	"tensy/graph"
	"tensy/plan"
	"tensy/syntax"
)

func (s *scope) call(e *syntax.Call) *Val {
	f := s.funcs[s.homes.Key(e.Fn)]
	hash := f != nil && f.ID == "hash" && syntax.IsLibrary(f.File)
	if hash && len(e.Args) > 2 && len(e.Fields) == 0 { // hash(a, b, c) is hash(hash(a, b), c)
		first, last := *e, *e
		first.Args = e.Args[:len(e.Args)-1]
		last.Args = []syntax.Expr{&first, e.Args[len(e.Args)-1]}
		return s.call(&last)
	}
	args := make([]*Val, len(e.Args))
	for i, a := range e.Args {
		in := s
		if len(e.Fields) > 0 {
			in = s.named(e.Fields[i].ID)
		}
		args[i] = in.eval(a)
	}
	id := e.Fn.ID
	if r := s.records[s.homes.Key(e.Fn)]; r != nil {
		return s.build(e, r, args)
	}
	if f == nil && builtins[id] == "" {
		what := map[bool]string{false: "function", true: "type"}[len(e.Fields) > 0]
		panic(&syntax.Error{Pos: e.Fn.Pos, Msg: fmt.Sprintf("unknown %s '%s'%s", what, id, s.homes.Hint(e.Fn)), Missing: &e.Fn})
	}
	if len(e.Fields) > 0 {
		s.fail(e.Fields[0].Pos, "'%s' is not a record type, so arguments go by position", id)
	}
	if f == nil {
		if len(args) != 1 || len(e.In) > 0 || e.Out != nil || e.Grad != "" {
			s.fail(e.Pos, "%s takes one value, as in %s(x)", id, id)
		}
		if args[0].Node == nil && args[0].Rec == nil {
			s.fail(e.Pos, "%s cannot take a tuple", id)
		}
		return s.builtin(id, args[0])
	}
	if seedless(e, f) && e.Grad == "" {
		return s.select_(e.Pos, s.draw(e, f, args))
	}
	if len(args) != len(f.Params) {
		s.fail(e.Pos, "%s takes %d arguments, not %d", id, len(f.Params), len(args))
	}
	if e.Grad != "" {
		return s.select_(e.Pos, s.grad(e, f, args))
	}
	out := s.apply(e, f, args)
	if hash {
		out = out.each(func(x *Val) *Val { return &Val{Node: s.g.Once(x.Node), Axes: x.Axes} })
	}
	return s.select_(e.Pos, out)
}

func (s *scope) build(e *syntax.Call, r *syntax.Record, args []*Val) *Val {
	if len(e.In) > 0 || e.Out != nil || e.Grad != "" {
		s.fail(e.Pos, "%s is a record type, not a function", r.ID)
	}
	if len(e.Fields) == 0 && len(args) > 0 {
		s.fail(e.Pos, "name the fields, as in %s(%s=…)", r.ID, r.Fields[0].ID)
	}
	out := &Val{Rec: r, Items: make([]*Val, len(r.Fields))}
	for i, f := range r.Fields {
		out.Keys = append(out.Keys, f.ID)
		at := slices.IndexFunc(e.Fields, func(n syntax.Name) bool { return n.ID == f.ID })
		if at < 0 {
			s.fail(e.Pos, "%s needs a value for its field '%s'", r.ID, f.ID)
		}
		v, own := s.convert(e.Fields[at].Pos, "field '"+f.ID+"'", args[at], f.Type, "", 0), []string{}
		for _, slot := range f.Type.Slots {
			if !v.has(slot.Name) {
				s.fail(e.Fields[at].Pos, "field '%s' needs index '%s', but this is %s", f.ID, slot.Name, v)
			}
			own = append(own, slot.Name)
		}
		v = s.fixed(e.Fields[at].Pos, "'"+f.ID+"'", v, f.Type, map[string][]string{})
		out.Items[i] = v.each(func(x *Val) *Val {
			y := *x
			y.Axes = slices.Clone(x.Axes)
			for j, a := range y.Axes {
				if hidden(a) || slices.Contains(own, a) {
					y.Axes[j] = "." + a
				}
			}
			if slices.Contains(own, y.Index.name) || hidden(y.Index.name) {
				y.Index.name = "." + y.Index.name
			}
			return &y
		})
	}
	for _, n := range e.Fields {
		if !slices.Contains(out.Keys, n.ID) {
			s.fail(n.Pos, "%s has no field '%s'. It has %s", r.ID, n.ID, strings.Join(out.Keys, ", "))
		}
	}
	// Indices that a field does not declare make this an array of records.
	most := out.outer()
	return out.each(func(x *Val) *Val {
		var axes []string
		var dims []int64
		for _, a := range most {
			axes, dims = append(axes, a), append(dims, 0)
			for _, y := range out.leaves() {
				if j := slices.Index(y.Axes, a); j >= 0 {
					if d := dims[len(dims)-1]; d != 0 && d != y.Node.Dims[j] && !s.unify(d, y.Node.Dims[j]) {
						s.clash(e.Pos, a, d, y.Node.Dims[j])
					}
					dims[len(dims)-1] = y.Node.Dims[j]
				}
			}
		}
		return s.order(x, axes, dims)
	})
}

// convert checks an element type. An int also works where a float is expected.
// index is the one that &i means here, if it is not i, and n is how long that is, or 0.
func (s *scope) convert(at syntax.Pos, what string, v *Val, t *syntax.Type, index string, n int64) *Val {
	if t == nil || t.Elem == "" {
		return v
	}
	wrong := func(want string) { s.fail(at, "%s should be %s, but this is %s", what, want, v) }
	if r := s.typeOf(t); r != nil || v.Node == nil {
		if r == nil {
			wrong(t.Elem)
		} else if v.Rec != r {
			wrong(r.In(at.File))
		}
		return v
	}
	out := *v
	switch t.Elem {
	case "float":
		if v.Node.DT == "i1" {
			wrong("float")
		}
		if !graph.Float(v.Node.DT) {
			out = Val{Node: s.g.Convert(v.Node, s.mode.Compute), Axes: v.Axes}
		}
	case "bool":
		if v.Node.DT != "i1" {
			wrong("bool")
		}
	default:
		if v.Node.DT != "i64" {
			wrong(strings.Replace(t.Elem, "&", "a position along ", 1))
		}
		if i, ok := strings.CutPrefix(t.Elem, "&"); ok {
			index = cmp.Or(index, i)
			if v.Index.name != "" && plain(v.Index.name) != plain(index) {
				s.fail(at, "%s should hold positions along '%s', but this is %s", what, plain(index), v)
			}
			s.agree(at, v.Index, n)
			out.Index = position{index, cmp.Or(n, v.Index.n)}
			if n > 0 {
				s.reach(at, v.Node, index, n)
			}
		}
	}
	return &out
}

// along is how many positions a type such as &i or &x.i allows, where index is the i of the arguments vs, or 0 if none has it.
func (s *scope) along(t *syntax.Type, index string, f *syntax.Func, vs []*Val) (n int64) {
	first := ""
	for i, v := range vs {
		if t == nil || t.Of.ID != "" && t.Of.ID != f.Params[i].ID || !v.has(index) {
			continue
		}
		if d := v.dim(index); first == "" {
			first, n = f.Params[i].ID, d
		} else if d != n {
			err := &syntax.Error{Pos: t.Pos, Msg: fmt.Sprintf("&%[1]s could be a position along %[2]s.%[1]s or %[3]s.%[1]s, which can differ. Write &%[2]s.%[1]s, or assert %[2]s.%[1]s == %[3]s.%[1]s", t.Elem[1:], first, f.Params[i].ID)}
			if s.sample == nil {
				panic(err)
			} else if s.fn == f && len(s.calls) == 1 {
				s.sample.doubt = err // unless they agree in the end
			}
			return 0
		}
	}
	return n
}

// fixed checks the lengths that a type gives, as in [j<3 d]. parts are the names that v has for its indices.
func (s *scope) fixed(at syntax.Pos, what string, v *Val, t *syntax.Type, parts map[string][]string) *Val {
	if t == nil {
		return v
	}
	for _, slot := range t.Slots {
		if slot.Size == nil {
			continue
		}
		a := slot.Name
		if to := parts[a]; len(to) == 1 {
			a = to[0]
		}
		v = s.long(at, what, v, a, slot.Name, s.file(t.File).whole(slot.Size, slot.Name))
	}
	return v
}

// long gives v the wanted length along an axis, or fails. Messages call the axis by name.
func (s *scope) long(at syntax.Pos, what string, v *Val, axis, name string, want int64) *Val {
	return v.each(func(x *Val) *Val {
		i := slices.Index(x.Axes, axis)
		if i < 0 || x.Node.Dims[i] == want {
			return x
		}
		if !s.unify(x.Node.Dims[i], want) {
			s.fail(at, "%s needs %d entries along '%s', but this has %d", what, want, name, x.Node.Dims[i])
		}
		return &Val{Node: s.resize(x.Node, i, want), Axes: x.Axes, Index: x.Index}
	})
}

// apply evaluates a function body with its own names for the caller's indices.
func (s *scope) apply(e *syntax.Call, f *syntax.Func, args []*Val) *Val {
	if len(s.calls) > 60 {
		s.fail(e.Pos, "%s calls itself without end", f.ID)
	}
	file := s.file(f.File)
	in := &scope{Compiler: s.Compiler, fn: f, vars: maps.Clone(file.vars), given: map[string]syntax.Pos{},
		groups: map[string][]string{}, coords: map[string]*coord{}, chosen: s.chosen,
		path: append(slices.Clone(s.path), f.ID), calls: append(slices.Clone(s.calls), syntax.Name{Pos: e.Pos, ID: e.Fn.ID})}
	in.mode = s.plan.Mode(in.path, s.mode)
	if s.trail != nil {
		in.trail = s.follow()
	}

	// Match the caller's indices with the parameter's.
	slots := f.Slots()
	given := e.In
	if len(given) == 0 {
		given = s.infer(e, f, slots, args)
	} else if len(given) != len(slots) {
		var want []string
		for _, slot := range slots {
			want = append(want, slot.Name)
		}
		s.fail(e.Pos, "%s has the indices {%s}, but this lists %d", f.ID, strings.Join(want, " "), len(given))
	}
	listed, back := map[string]string{}, map[string]string{}
	parts := map[string][]string{} // caller axes for each parameter index
	for i, slot := range slots {
		axes := s.expand(given[i])
		parts[slot.Name] = axes
		if !slot.Many && len(axes) != 1 {
			s.fail(e.Pos, "'%s' of %s takes one index. Declare it as (%s) to accept several", slot.Name, f.ID, slot.Name)
		}
		if slot.Many && len(axes) != 1 {
			in.groups[slot.Name] = []string{}
		}
		for j, a := range axes {
			name := slot.Name
			if len(axes) != 1 {
				mark := ""
				if len(e.In) == 0 && len(given[i]) > 1 || strings.Contains(a, "|?") {
					mark = "?"
				}
				name = fmt.Sprintf("%s|%s%d", slot.Name, mark, j)
				in.groups[slot.Name] = append(in.groups[slot.Name], name)
			}
			listed[a], back[name] = slot.Name, a
		}
	}
	// If no parameter has index i itself, &i takes the index that the caller's positions belong to.
	for i, p := range f.Params {
		if to, ok := strings.CutPrefix(typeElem(p.Type), "&"); ok && args[i].Index.name != "" && parts[to] == nil {
			parts[to], back[to] = []string{args[i].Index.name}, args[i].Index.name
		}
	}
	var extras [][]string
	for i, p := range f.Params {
		at := e.Args[i].At()
		index := ""
		if to, ok := strings.CutPrefix(typeElem(p.Type), "&"); ok && len(parts[to]) == 1 {
			index = parts[to][0]
		}
		v := s.convert(at, "'"+p.ID+"'", args[i], p.Type, index, s.along(p.Type, index, f, args))
		var extra []string
		to := map[string]string{}
		if p.Type != nil {
			for _, slot := range p.Type.Slots {
				for j, a := range parts[slot.Name] {
					if !v.has(a) {
						s.fail(at, "'%s' of %s needs index '%s', but this is %s", p.ID, f.ID, plain(a), v)
					}
					if to[a] != "" {
						s.fail(e.Pos, "'%s' of %s would use index '%s' twice", p.ID, f.ID, plain(a))
					}
					if to[a] = slot.Name; len(parts[slot.Name]) != 1 {
						to[a] = in.groups[slot.Name][j]
					}
				}
			}
		}
		for _, a := range v.outer() {
			switch {
			case bound(a), to[a] != "":
			case p.Type != nil && !p.Type.Rest:
				s.fail(at, "'%s' of %s has no index '%s', but this is %s. Add ... to its type to allow more indices", p.ID, f.ID, plain(a), v)
			default:
				if slot := listed[a]; slot != "" && p.Type != nil {
					s.fail(at, "'%s' of %s has no index '%s', but this is %s", p.ID, f.ID, slot, v)
				}
				to[a] = "…" + a
				extra = append(extra, a)
			}
		}
		if s.trail != nil {
			for a, local := range to {
				include(in.trail.outside, local, a)
			}
			// A record hides indices that the function sees once it reads a field.
			for _, x := range v.leaves() {
				for _, a := range x.Axes {
					if hidden(a) {
						include(in.trail.outside, plain(a), plain(a))
					}
				}
			}
		}
		v = s.fixed(at, "'"+p.ID+"' of "+f.ID, v, p.Type, parts)
		extras = append(extras, extra)
		in.mode = s.plan.Mode(append(in.path, p.ID), in.mode)
		v = v.rename(to)
		if v.Node != nil && v.Index.name != "" {
			own := args[i].Index.name
			v.Index.name = "…" + own
			if t := strings.TrimPrefix(typeElem(p.Type), "&"); index != "" || t == own {
				v.Index.name = t
			} else if t := listed[own]; t != "" {
				v.Index.name = t
			}
		}
		in.bindParam(p, v)
		in.mode = s.plan.Mode(in.path, s.mode)
	}
	slices.SortStableFunc(extras, func(a, b []string) int { return len(b) - len(a) })
	for _, x := range extras {
		if !subset(x, extras[0]) {
			s.fail(e.Pos, "the arguments of %s have the extra indices [%s] and [%s], so neither has every index. To pair all positions, use `for` around the call",
				f.ID, strings.Join(names(extras[0]), " "), strings.Join(names(x), " "))
		}
	}
	in.within = s.inside(args, extras, back)
	if e.Out != nil {
		results := f.Returned()
		if len(e.Out) != len(results) {
			s.fail(e.Pos, "the result of %s declares %d indices, but this names %d", f.ID, len(results), len(e.Out))
		}
		for i, r := range results {
			old, new := in.expand([]string{r}), e.Out[i]
			if parts[r] == nil {
				old = []string{r}
			}
			if len(old) != len(new) {
				s.fail(e.Pos, "index '%s' stands for %d indices, but this names %d for the result", r, len(old), len(new))
			}
			s.ordered(e.Pos, old)
			for j := range old {
				back[old[j]] = new[j]
			}
		}
	}

	v := s.body(e, in)
	s.leave(in.trail)
	seen := map[string]string{}
	v = v.each(func(x *Val) *Val {
		clear(seen)
		out := *x
		out.Axes = make([]string, len(x.Axes))
		for i, a := range x.Axes {
			b, ok := back[a]
			if !ok {
				b = strings.TrimPrefix(a, "…")
			}
			if first, twice := seen[b]; twice {
				s.fail(e.Pos, "the result of %s would have index '%s' twice, from its '%s' and '%s'. Rename one with →", f.ID, plain(b), plain(first), plain(a))
			}
			seen[b] = a
			out.Axes[i] = b
			if s.trail != nil && !hidden(a) && !bound(a) {
				outside := in.trail.callers(a)
				for _, outer := range outside {
					s.rename(e.Pos, outer, b)
				}
				if len(outside) == 0 {
					s.used(e.Pos, "by "+f.ID, b)
				}
			}
		}
		if b, ok := back[x.Index.name]; ok {
			out.Index.name = b
		} else {
			out.Index.name = strings.TrimPrefix(x.Index.name, "…")
		}
		return &out
	})
	in.visitVal(in.path, "function", f.Pos, v)
	if len(in.path) > 1 {
		in.probe(in.path, e.Pos, v)
	}
	return v
}

// body evaluates the called function. Its errors are reported at the outermost call.
func (s *scope) body(e *syntax.Call, in *scope) *Val {
	prevLoc := s.g.Loc
	s.g.Loc = strings.Join(in.path, "/")
	if syntax.IsLibrary(in.fn.File) && (in.fn.ID == "hash" || in.fn.ID == "mix") {
		s.wraps[s.g.Loc] = true
	}
	defer func() {
		s.g.Loc = prevLoc
		if r := recover(); r != nil {
			if err, ok := r.(*syntax.Error); ok && len(s.calls) == 1 {
				r = &syntax.Error{Pos: e.Pos, Msg: "in " + e.Fn.ID + ", " + err.Msg, From: cmp.Or(err.From, &err.Pos)}
			}
			panic(r)
		}
	}()
	return in.finish()
}

// finish evaluates the function's body, and then what the function claims about the result.
func (s *scope) finish() *Val {
	v := s.result(s.fn, s.block(s.fn.Body))
	if len(s.fn.Claims) > 0 {
		in := s.child()
		in.vars["out"] = v
		for _, c := range s.fn.Claims {
			in.claim(c)
		}
	}
	return v
}

func typeElem(t *syntax.Type) string {
	if t == nil {
		return ""
	}
	return t.Elem
}

func (s *scope) bindParam(p syntax.Param, v *Val) {
	v = s.store(v)
	s.vars[p.ID], s.given[p.ID] = v, p.Pos
	s.record(p.Name, v, true)
	path := append(slices.Clone(s.path), p.ID)
	s.visitVal(path, "parameter", p.Pos, v)
	if len(s.path) == 1 && s.probes != nil {
		s.offer(path, p.Pos, v) // an input of the program
	}
}

// params are the values of f's parameters inside it.
func (s *scope) params(f *syntax.Func) (out []*Val) {
	for _, p := range f.Params {
		out = append(out, s.vars[p.ID])
	}
	return out
}

// result checks a function's values against what it declares.
func (s *scope) result(f *syntax.Func, v *Val) *Val {
	at := f.Body.Result.At()
	if v = s.store(v); len(f.Results) == 0 {
		return v
	}
	values := []*Val{v}
	if v.Node == nil && v.Rec == nil {
		values = v.Items
	}
	if n := len(f.Results); n != len(values) {
		s.fail(at, "the body of %s returns %d, but its signature has %d after →. Write one type for each result, as in → [i j], [i]", f.ID, len(values), n)
	}
	if len(values) == 1 {
		return s.one(f, at, "the result", v, f.Results[0])
	}
	out := *v
	out.Items = nil
	for i, x := range values {
		where := at
		if t, ok := f.Body.Result.(*syntax.Tuple); ok {
			where = t.Items[i].At()
		}
		out.Items = append(out.Items, s.one(f, where, fmt.Sprintf("result %d", i+1), x, f.Results[i]))
	}
	return &out
}

// one checks one of them. Messages call it by what.
func (s *scope) one(f *syntax.Func, at syntax.Pos, what string, v *Val, t *syntax.Type) *Val {
	v = s.convert(at, what, v, t, "", s.along(t, strings.TrimPrefix(t.Elem, "&"), f, s.params(f)))
	if !t.Shaped && t.Elem != "" && len(v.free()) == 0 {
		return v
	}
	var want []string
	for _, slot := range t.Slots {
		want = append(want, slot.Name)
	}
	want = s.expand(want)
	for _, a := range want {
		if !v.has(a) {
			s.fail(at, "%s needs index '%s', but this is %s", what, plain(a), v)
		}
	}
	for _, a := range v.free() {
		if !slices.Contains(want, a) && !(t.Rest && strings.HasPrefix(a, "…")) {
			s.fail(at, "%s has index '%s', which its type does not list. This is %s", what, plain(a), v)
		}
	}
	return s.fixed(at, what, v, t, map[string][]string{})
}

// ---- loops ----

func (s *scope) loop(e *syntax.Loop) *Val {
	n := s.size(e.Pos, map[bool]string{true: "scan", false: "fold"}[e.Scan], e.Over, e.Size, e.Body)
	s.used(e.Pos, map[bool]string{true: "scan ", false: "fold "}[e.Scan]+e.Over, e.Over)
	state := make([]*Val, len(e.Vars))
	modes := make([]plan.Mode, len(e.Vars))
	for i, x := range e.Init {
		in := s.named(e.Vars[i].ID)
		modes[i] = in.mode
		state[i] = in.store(in.eval(x))
	}
	for range 12 {
		out, next := s.run(e, n, state, modes)
		if out != nil {
			if len(out) == 1 {
				return s.select_(e.Pos, out[0])
			}
			return s.select_(e.Pos, &Val{Items: out})
		}
		state = next
	}
	s.fail(e.Pos, "the value of this loop has a different type after every step")
	return nil
}

// run evaluates a loop, or returns a wider starting state if a step needs one.
func (s *scope) run(e *syntax.Loop, n int64, state []*Val, modes []plan.Mode) (out, wider []*Val) {
	all := &Val{Items: state}
	init := all.nodes()
	count, before, seen, shown := len(init), len(s.found), maps.Clone(s.first), 0
	if s.opts.Inspection != nil {
		shown = len(s.opts.Inspection.Bindings)
	}
	done := s.g.Loop(max(n, 1), init, s.plan.Loop(s.path) == "recompute", func(i *graph.Node, now []*graph.Node) []*graph.Node {
		s.enclosing = append(s.enclosing, e.Over)
		defer func() { s.enclosing = s.enclosing[:len(s.enclosing)-1] }()
		in := s.child()
		in.coords[e.Over] = &coord{at: i, n: n}
		in.within = append(slices.Clone(s.within), under{name: e.Over, level: len(s.calls), at: i, n: n})
		delete(in.vars, e.Over)
		cur := all.with(now)
		for _, v := range e.Vars {
			delete(in.given, v.ID) // a loop variable can hide a name from outside
		}
		for j, v := range e.Vars {
			in.set(v, cur.Items[j], true)
		}
		v := in.block(e.Body)
		next := []*Val{v}
		if len(e.Vars) > 1 {
			next = v.Items
			if v.Node != nil || v.Rec != nil || len(next) != len(e.Vars) {
				s.fail(e.Body.Result.At(), "each step needs %d values, but this is %s", len(e.Vars), v)
			}
		}
		same := true
		for j := range next {
			saved := in.mode
			in.mode = modes[j]
			next[j] = in.store(next[j])
			in.mode = saved
			w, ok := s.widen(e.Body.Result.At(), e.Vars[j].ID, state[j], next[j])
			wider = append(wider, w)
			same = same && ok
		}
		if !same {
			return now
		}
		wider = nil
		var after []*graph.Node
		for j := range next {
			after = append(after, s.like(next[j], state[j]).nodes()...)
		}
		if e.Scan {
			for _, x := range after {
				s.g.Keep(x, 0, 1, max(n, 1))
			}
		}
		for _, p := range s.found[before:] {
			p.steps = plan.Pick{By: 1, Count: n}
			if _, ok := p.rest[e.Over]; ok {
				p.steps = s.entries(p, e.Over, n)
				p.noteTick(e.Over, p.steps)
			}
			for _, x := range p.v.nodes() {
				s.g.Keep(x, p.steps.From, p.steps.By, max(p.steps.Count, 1))
			}
		}
		return after
	})
	if wider != nil {
		s.found, s.first = s.found[:before], seen
		if s.opts.Inspection != nil {
			s.opts.Inspection.Bindings = s.opts.Inspection.Bindings[:shown]
		}
		return nil, wider
	}
	body := done[0].In[0].Body
	s.visit(s.path, "loop", e.Pos)
	s.loops = append(s.loops, looped{strings.Join(s.path, "/"), body})
	extra := done[count:] // what the steps kept
	stack := func(v *Val, steps int64) *Val {
		return v.each(func(x *Val) *Val {
			buf := s.g.SliceAxis(extra[0], 0, 0, steps)
			extra = extra[1:]
			return &Val{Node: buf, Axes: slices.Concat([]string{e.Over}, x.Axes), Index: x.Index}
		})
	}
	var stacked []*Val
	if e.Scan {
		for _, v := range state {
			stacked = append(stacked, stack(v, n))
		}
	}
	for _, p := range s.found[before:] {
		p.v = stack(p.v, p.steps.Count)
		if p.steps.One {
			p.v = p.v.each(func(x *Val) *Val { return &Val{Node: s.g.At(x.Node, 0, s.g.Int(0)), Axes: x.Axes[1:], Index: x.Index} })
		}
	}
	switch {
	case e.Scan:
		return stacked, nil
	case n == 0:
		return state, nil
	}
	return all.with(done[:count]).Items, nil
}

// widen finds a starting value with every index and the element type of the next one.
func (s *scope) widen(at syntax.Pos, name string, old, new *Val) (*Val, bool) {
	if old.Node != nil && new.Node == nil && new.Rec != nil && len(old.Axes) == 0 {
		out := new.each(func(x *Val) *Val {
			return &Val{Node: s.g.Broadcast(s.g.Convert(old.Node, x.Node.DT), x.Node.Dims, nil), Axes: x.Axes}
		})
		return out, false
	}
	if (old.Node == nil) != (new.Node == nil) || old.Rec != new.Rec || len(old.Items) != len(new.Items) {
		s.fail(at, "'%s' starts as %s, but a step gives %s", name, old, new)
	}
	if old.Node == nil {
		out, same := *old, true
		out.Items = make([]*Val, len(old.Items))
		for i := range old.Items {
			w, ok := s.widen(at, name, old.Items[i], new.Items[i])
			out.Items[i], same = w, same && ok
		}
		return &out, same
	}
	a, b := *old, *new
	axes, dims := s.join(at, &a, &b)
	dt := a.Node.DT
	if !graph.Float(dt) && graph.Float(b.Node.DT) {
		dt = b.Node.DT
	} else if graph.Float(dt) != graph.Float(b.Node.DT) && b.Node.DT == "i1" || (dt == "i1") != (b.Node.DT == "i1") {
		s.fail(at, "'%s' starts as %s, but a step gives %s", name, old, new)
	}
	index := position{}
	if dt == "i64" {
		index = s.mixed(at, &a, &b)
	}
	if dt == old.Node.DT && len(axes) == len(old.Axes) && index == a.Index {
		return &a, a.Node == old.Node
	}
	return &Val{Node: s.g.Convert(s.arrange(&a, axes, dims), dt), Axes: axes, Index: index}, false
}

// like gives a value the axes and types of another.
func (s *scope) like(v, as *Val) *Val {
	if v.Node != nil {
		return &Val{Node: s.g.Convert(s.arrange(v, as.Axes, as.Node.Dims), as.Node.DT), Axes: as.Axes}
	}
	out := *v
	out.Items = make([]*Val, len(v.Items))
	for i := range v.Items {
		out.Items[i] = s.like(v.Items[i], as.Items[i])
	}
	return &out
}

// ---- gradients ----

func (s *scope) grad(e *syntax.Call, f *syntax.Func, args []*Val) *Val {
	at := slices.IndexFunc(f.Params, func(p syntax.Param) bool { return p.ID == e.Wrt.ID })
	if at < 0 {
		s.fail(e.Wrt.Pos, "%s has no parameter '%s'", f.ID, e.Wrt.ID)
	}
	args = slices.Clone(args)
	// Inside `for b:` every b has its own loss, so each needs its own copy of the parameter. The loss depends on b
	// through an argument or through random numbers.
	var axes []string
	var dims []int64
	if s.draws(f) {
		for _, u := range s.within {
			if u.at == nil && bound(u.axis) {
				axes, dims = append(axes, u.axis), append(dims, s.sample.find(u.n))
			}
		}
	}
	for _, a := range args {
		for _, x := range a.leaves() {
			for i, n := range x.Axes {
				if bound(n) && !slices.Contains(axes, n) {
					axes, dims = append(axes, n), append(dims, x.Node.Dims[i])
				}
			}
		}
	}
	var wrt, all []*graph.Node
	for _, a := range args {
		all = append(all, a.nodes()...)
	}
	args[at] = args[at].each(func(x *Val) *Val {
		if !graph.Float(x.Node.DT) {
			return x
		}
		x = s.order(x, axes, dims)
		x.Node = s.g.Own(x.Node, s.homes.Key(f.Name), all)
		wrt = append(wrt, x.Node)
		return x
	})
	if len(wrt) == 0 {
		s.fail(e.Wrt.Pos, "'%s' is %s, which has no gradient", e.Wrt.ID, args[at])
	}
	loss := s.apply(e, f, args)
	if loss.Node == nil || !graph.Float(loss.Node.DT) {
		s.fail(e.Pos, "grad needs one float, but %s returns %s", f.ID, loss)
	}
	if free := names(loss.free()); len(free) > 0 {
		s.fail(e.Pos, "%s returns %s, not a single number. Write `for %s:` around the gradient of one loss, or sum the losses", f.ID, loss, strings.Join(free, " "))
	}
	loss = s.order(loss, axes, dims)
	var ds []*graph.Node
	if s.sample != nil && (s.sample.changed || s.sample.tracer != nil) {
		ds = wrt // the lengths do not fit yet, or not exactly
	} else {
		ds = s.g.VJP([]*graph.Node{loss.Node}, []*graph.Node{s.g.Fill(1, loss.Node.Dims, loss.Node.DT)}, wrt)
	}
	k := 0
	grad := args[at].each(func(x *Val) *Val {
		if !graph.Float(x.Node.DT) {
			return &Val{Node: s.g.Fill(0, x.Node.Dims, x.Node.DT), Axes: x.Axes}
		}
		d := ds[k]
		k++
		if d == nil {
			d = s.g.Fill(0, x.Node.Dims, x.Node.DT)
		}
		return &Val{Node: d, Axes: x.Axes}
	})
	if grad = s.store(grad); e.Grad == "value_and_grad" {
		return &Val{Items: []*Val{loss, grad}}
	}
	return grad
}
