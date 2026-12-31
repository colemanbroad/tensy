package compile

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"slices"
	"strings"

	"tensy/graph"
	"tensy/syntax"
)

// under is a coordinate that code is evaluated for: of a `for` or loop around it, or of an index that a call is
// repeated over. Each has its own random numbers.
type under struct {
	name  string
	level int         // how many calls lead to where it comes from
	axis  string      // one entry per position
	at    *graph.Node // or the current step of a loop
	n     int64
}

// Drawers are the functions of the library that can be called without their seed.
var Drawers = []string{"rand", "randint", "normal"}

// seedless tells whether a call leaves out the seed, as in rand(), normal() and randint(n).
func seedless(e *syntax.Call, f *syntax.Func) bool {
	return f != nil && syntax.IsLibrary(f.File) && slices.Contains(Drawers, f.ID) && len(e.Args) == len(f.Params)-1
}

// draws tells whether a function draws random numbers without a seed, on its own or in one that it calls.
func (c *Compiler) draws(f *syntax.Func) bool {
	known, seen := c.random[f]
	if !seen {
		c.random[f] = false // while looking, for functions that call themselves
		known = c.blockDraws(f.Body)
		c.random[f] = known
	}
	return known
}

func (c *Compiler) blockDraws(b *syntax.Block) bool {
	return c.exprDraws(b.Result, true) || slices.ContainsFunc(b.Stmts, func(st syntax.Stmt) bool {
		a, ok := st.(*syntax.Assign)
		return ok && c.exprDraws(a.Value, true)
	})
}

// exprDraws looks into the bodies of `for` and loops only if they count as inside.
func (c *Compiler) exprDraws(e syntax.Expr, inside bool) bool {
	switch e := e.(type) {
	case *syntax.Call:
		if f := c.funcs[c.homes.Key(e.Fn)]; f != nil && (seedless(e, f) || c.draws(f)) {
			return true
		}
	case *syntax.For:
		if inside && c.blockDraws(e.Body) {
			return true
		}
	case *syntax.Loop:
		if inside && c.blockDraws(e.Body) {
			return true
		}
	}
	return slices.ContainsFunc(syntax.Parts(e), func(x syntax.Expr) bool { return c.exprDraws(x, inside) })
}

// draw is a random number for every coordinate around it. It depends on the seed of the program, the path that leads
// here and the coordinates, and on nothing else.
func (s *scope) draw(e *syntax.Call, f *syntax.Func, args []*Val) *Val {
	if s.seed == nil {
		s.fail(e.Pos, "a constant cannot be random")
	}
	for i, a := range args {
		s.shared(e.Args[i].At(), a)
	}
	in := s.named(f.ID)
	s.once(e.Pos, strings.Join(in.path, "/"))
	id := fnv.New64a()
	id.Write([]byte(strings.Join(in.path, "/")))
	hash := s.funcs[s.homes.Key(syntax.Name{Pos: syntax.Pos{File: f.File}, ID: "hash"})]
	seed, own, back := &Val{Node: s.seed}, map[string]string{}, map[string]string{}
	mix := func(part *Val) {
		at := &syntax.Name{Pos: e.Pos}
		seed = in.apply(&syntax.Call{Pos: e.Pos, Fn: hash.Name, Args: []syntax.Expr{at, at}}, hash, []*Val{seed, part})
		seed = &Val{Node: s.g.Once(seed.Node), Axes: seed.Axes}
	}
	mix(&Val{Node: s.g.Int(int64(id.Sum64()))})
	// Loops come first, since their numbers are single. The rest is in an order that does not depend on whether a `for`
	// or a call repeats this.
	around := slices.Clone(s.within)
	slices.SortStableFunc(around, func(a, b under) int {
		if a.at != nil || b.at != nil {
			return cmp.Compare(btoi(a.at == nil), btoi(b.at == nil))
		}
		return cmp.Or(cmp.Compare(a.level, b.level), cmp.Compare(a.name, b.name))
	})
	var over []string
	for _, u := range around {
		name := u.name
		if strings.HasPrefix(u.axis, "…") {
			name = "..."
		}
		if !slices.Contains(over, name) {
			over = append(over, name)
		}
		if u.at != nil {
			mix(&Val{Node: u.at})
			continue
		}
		s.binders++
		axis := fmt.Sprintf("%s#%d", u.name, s.binders) // indices from ... could not pair up
		own[u.axis], back[axis] = axis, u.axis
		mix(&Val{Node: s.g.Iota(s.sample.find(u.n)), Axes: []string{axis}})
	}
	if s.report != nil && len(s.calls) <= 1 {
		s.report.Draws[e.Pos] = over
	}
	full := *e
	full.Args = append([]syntax.Expr{&syntax.Name{Pos: e.Pos}}, e.Args...)
	all := []*Val{seed}
	for _, a := range args {
		all = append(all, a.rename(own))
	}
	return s.apply(&full, f, all).rename(back)
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// once wants every path to belong to one place in the source, since equal paths give equal numbers.
func (s *scope) once(at syntax.Pos, path string) {
	if s.drawn == nil {
		return
	}
	var chain []syntax.Pos
	for _, c := range s.calls {
		chain = append(chain, c.Pos)
	}
	chain = append(chain, at)
	old, seen := s.drawn[path]
	if !seen {
		s.drawn[path] = chain
		return
	}
	for i, p := range chain {
		if i >= len(old) || old[i] != p {
			other := fmt.Sprintf("line %d", old[min(i, len(old)-1)].Line)
			if old[min(i, len(old)-1)].Line == p.Line {
				other = "another call on this line"
			}
			s.fail(p, "this draws the same random numbers as %s, since both have the path %s. Give each a name of its own, as in a = …", other, path)
		}
	}
}

// beside rejects a single random number next to a tensor, as in x * rand(), where one for each entry could be meant.
func (s *scope) beside(es []syntax.Expr, vs []*Val) {
	for i, e := range es {
		if len(vs[i].free()) > 0 || !s.exprDraws(e, false) {
			continue
		}
		for _, v := range vs {
			s.shared(e.At(), v)
		}
	}
}

// shared fails if one random number would go with every entry of v.
func (s *scope) shared(at syntax.Pos, v *Val) {
	free := slices.DeleteFunc(names(v.free()), func(a string) bool { return a == "..." })
	if len(free) > 0 {
		s.fail(at, "this draws one random number for all of [%s]. Write `for %s:` for one each, or give it a name first to share it", strings.Join(free, " "), strings.Join(free, ", "))
	}
}

// inside gives the coordinates around a call the names that they have in the function. The call is repeated over the
// indices that a parameter takes with `...`. back has the caller's name for each index of the function.
func (s *scope) inside(args []*Val, extras [][]string, back map[string]string) (out []under) {
	seen := map[string]bool{}
	for _, u := range s.within {
		seen[u.axis] = true
		if u.at == nil && !bound(u.axis) {
			own := "…" + u.axis
			for name, a := range back {
				if a == u.axis {
					own = name
				}
			}
			u.axis = own
		}
		out = append(out, u)
	}
	if len(extras) == 0 {
		return out
	}
	for _, a := range extras[0] {
		for _, v := range args {
			if v.has(a) && !seen[a] {
				seen[a] = true
				out = append(out, under{name: plain(a), level: len(s.calls), axis: "…" + a, n: v.dim(a)})
			}
		}
	}
	return out
}
