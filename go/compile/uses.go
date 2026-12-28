package compile

import (
	"maps"
	"slices"

	"tensy/syntax"
)

// Use is an operation that does more than pass an index along, in a function or in one that it calls.
// Without one, each entry of the index is computed on its own and in the same way.
type Use struct {
	syntax.Pos        // where the operation is
	Text       string // such as mean{i}
	Calls      []syntax.Name
}

// trail collects what one call of a function does with its indices.
type trail struct {
	uses    map[string][]Use
	renamed map[string][]string // the names before and after renaming an index
	outside map[string][]string // the caller's names
}

// follow starts the trail of a function when checking. The first round is enough.
func (c *Compiler) follow() *trail {
	if c.report == nil || c.sample == nil || c.sample.round > 0 {
		return nil
	}
	return &trail{map[string][]Use{}, map[string][]string{}, map[string][]string{}}
}

func include(m map[string][]string, key, value string) {
	if !slices.Contains(m[key], value) {
		m[key] = append(m[key], value)
	}
}

func (t *trail) add(axis string, u Use) {
	if !slices.ContainsFunc(t.uses[axis], func(old Use) bool { return old.Pos == u.Pos && old.Text == u.Text }) {
		t.uses[axis] = append(t.uses[axis], u)
	}
}

// used notes an operation on some indices.
func (s *scope) used(at syntax.Pos, text string, axes ...string) {
	if s.trail != nil {
		for _, a := range axes {
			s.trail.add(a, Use{at, text, s.calls[min(1, len(s.calls)):]})
		}
	}
}

// source writes a field as in w.d1.wa. Before the first name, there can be any expression.
func source(e syntax.Expr) string {
	switch e := e.(type) {
	case *syntax.Name:
		return e.ID
	case *syntax.Field:
		return source(e.X) + "." + e.Name
	}
	return "…"
}

// rename follows an index to its new name. In the checked function, a reader sees both names.
func (s *scope) rename(at syntax.Pos, old, new string) {
	if s.trail == nil || plain(old) == plain(new) {
		return
	}
	include(s.trail.renamed, new, old)
	include(s.trail.renamed, old, new)
	if len(s.calls) == 1 {
		s.used(at, "→ "+plain(new), old)
		s.used(at, "← "+plain(old), new)
	}
}

// callers lists the caller's names for an index, whatever this function calls it.
func (t *trail) callers(axis string) (out []string) {
	names := []string{axis}
	for i := 0; i < len(names); i++ {
		for _, other := range t.renamed[names[i]] {
			if !slices.Contains(names, other) {
				names = append(names, other)
			}
		}
		for _, o := range t.outside[names[i]] {
			if !slices.Contains(out, o) {
				out = append(out, o)
			}
		}
	}
	return out
}

// leave tells the caller what a function did with the caller's indices.
func (s *scope) leave(in *trail) {
	if s.trail == nil {
		return
	}
	for _, axis := range slices.Sorted(maps.Keys(in.uses)) {
		for _, outer := range in.callers(axis) {
			for _, u := range in.uses[axis] {
				s.trail.add(outer, u)
			}
		}
	}
}
