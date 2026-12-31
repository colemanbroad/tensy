package compile

import (
	"slices"

	"tensy/syntax"
)

// reader looks for an array that the body of a `for` or loop reads along its index, which says how long the index is.
type reader struct {
	index string
	want  int64 // a length to look for, or -1 for any
	size  int64 // the length found, or -1
}

func (r *reader) block(s *scope, b *syntax.Block) {
	for _, st := range b.Stmts {
		switch st := st.(type) {
		case *syntax.Assign:
			if !slices.Contains(st.Over, r.index) { // it takes all entries along the index
				r.expr(s.without(st.Over), st.Value)
			}
			for _, n := range st.Targets {
				delete(s.vars, n.ID) // its value depends on the body
			}
		case *syntax.Assert:
			r.expr(s, st.Cond)
		}
	}
	r.expr(s, b.Result)
}

func (r *reader) expr(s *scope, e syntax.Expr) {
	if r.size >= 0 && (r.want < 0 || r.size == r.want) {
		return
	}
	free := func(over ...string) bool { return !slices.Contains(over, r.index) } // an operation along the index reads all of it
	switch e := e.(type) {
	case *syntax.Name:
		r.see(s, e)
		return
	case *syntax.Field:
		if syntax.Source(e.X) != "…" {
			r.see(s, e)
			return
		}
	case *syntax.Array:
		if !free(e.Over...) {
			if still(e) {
				r.see(s, e)
			}
			return
		}
		s = s.without(e.Over)
	case *syntax.For:
		if free(e.Over...) {
			in := s.without(e.Over).child()
			for _, n := range e.Over {
				delete(in.vars, n)
			}
			r.block(in, e.Body)
		}
		return
	case *syntax.Loop:
		for _, x := range e.Init {
			r.expr(s, x)
		}
		if free(e.Over) {
			in := s.without([]string{e.Over}).child()
			for _, n := range e.Vars {
				delete(in.vars, n.ID)
			}
			delete(in.vars, e.Over)
			r.block(in, e.Body)
		}
		return
	case *syntax.Contract:
		if !free(e.Over...) {
			return
		}
		s = s.without(e.Over)
	case *syntax.Reduce:
		if !free(e.Over...) {
			return
		}
		s = s.without(e.Over)
	case *syntax.Gather:
		all, over := true, []string{}
		for _, it := range e.Items {
			n, same := it.X.(*syntax.Name) // x[l=l] is what x means in `for l`
			all = all && (free(it.Index) || same && n.ID == r.index)
			over = append(over, it.Index)
			r.expr(s, it.X)
		}
		if all {
			r.expr(s.without(over), e.X)
		}
		return
	case *syntax.Rename:
		all, over := true, []string{}
		for _, it := range e.Items {
			all = all && free(it.Old...)
			over = append(over, it.Old...)
			if !free(it.New...) && still(e.X) {
				r.see(s, e)
			}
		}
		if all {
			r.expr(s.without(over), e.X)
		}
		return
	}
	for _, x := range syntax.Parts(e) {
		r.expr(s, x)
	}
}

// see evaluates something on its own. That fails if it depends on what the body defines.
func (r *reader) see(s *scope, e syntax.Expr) {
	defer func() {
		if x := recover(); x != nil {
			if _, ok := x.(*syntax.Error); !ok {
				panic(x)
			}
		}
	}()
	if v := s.value(e); v.has(r.index) {
		if n := v.dim(r.index); r.size < 0 || n == r.want {
			r.size = n
		}
	}
}

// still tells whether an expression is quick to evaluate a second time.
func still(e syntax.Expr) bool {
	switch e.(type) {
	case *syntax.Call, *syntax.For, *syntax.Loop, *syntax.Contract, *syntax.Reduce:
		return false
	}
	return !slices.ContainsFunc(syntax.Parts(e), func(x syntax.Expr) bool { return !still(x) })
}
