package compile

import (
	"slices"

	"tensy/syntax"
)

// reader looks for an array that the body of a `for` or loop reads along its index, which says how long the index is.
type reader struct {
	index string
	size  int64 // or -1
}

func (r *reader) block(s *scope, b *syntax.Block) {
	for _, st := range b.Stmts {
		switch st := st.(type) {
		case *syntax.Assign:
			r.expr(s, st.Value)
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
	if r.size >= 0 {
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
	case *syntax.For:
		if free(e.Over...) {
			in := s.child()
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
			in := s.child()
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
	case *syntax.Reduce:
		if !free(e.Over...) {
			return
		}
	case *syntax.Gather:
		all := true
		for _, it := range e.Items {
			n, same := it.X.(*syntax.Name) // x[l=l] is what x means in `for l`
			all = all && (free(it.Index) || same && n.ID == r.index)
			r.expr(s, it.X)
		}
		if all {
			r.expr(s, e.X)
		}
		return
	case *syntax.Rename:
		all := true
		for _, it := range e.Items {
			all = all && free(it.Old...)
			if !free(it.New...) && still(e.X) {
				r.see(s, e)
			}
		}
		if all {
			r.expr(s, e.X)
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
	if v := s.value(e); r.size < 0 && v.has(r.index) {
		r.size = v.dim(r.index)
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
