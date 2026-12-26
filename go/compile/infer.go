package compile

import (
	"slices"
	"strings"

	"tensy/syntax"
)

// infer finds the indices for a call that does not list them. The signature allows some
// mappings, and tags rule some out. If there are several, a name that can stay matched
// does. One must be left.
// Only names in the source count, so every caller of a function gets the same mapping.
func (s *scope) infer(e *syntax.Call, f *syntax.Func, slots []syntax.Slot, args []*Val) [][]string {
	has := make([][]string, len(args))
	for i, v := range args {
		// Indices from `...` stay out. The source has no name for them.
		has[i] = names(slices.DeleteFunc(v.outer(), func(a string) bool { return strings.HasPrefix(a, "…") }))
	}
	same, options, matched := make([][]string, len(slots)), make([][][]string, len(slots)), true
	for i, slot := range slots {
		same[i] = []string{slot.Name}
		shared := slices.Concat(has...)
		for j, p := range f.Params {
			if p.Type != nil && slices.ContainsFunc(p.Type.Slots, func(x syntax.Slot) bool { return x.Name == slot.Name }) {
				shared = slices.DeleteFunc(shared, func(a string) bool { return !slices.Contains(has[j], a) })
			}
		}
		matched = matched && slices.Contains(shared, slot.Name)
		for _, a := range names(shared) {
			if slot.Many {
				for _, o := range options[i] {
					options[i] = append(options[i], append(slices.Clone(o), a))
				}
			}
			if slot.Many || !s.several(a) {
				options[i] = append(options[i], []string{a})
			}
		}
		slices.SortStableFunc(options[i], func(a, b []string) int { return len(a) - len(b) })
	}
	if matched {
		return same
	}
	var found [][][]string
	pick := make([][]string, len(slots))
	var search func(i int)
	search = func(i int) {
		if i == len(slots) {
			if fits(f, slots, pick, args, has) {
				found = append(found, slices.Clone(pick))
			}
			return
		}
		for _, pick[i] = range options[i] {
			search(i + 1)
		}
	}
	search(0)
	if len(found) == 0 {
		return same // which reports the index that is missing
	}
	wrong := func(pick [][]string) [][2]string { return s.unlike(e, f, slots, pick) }
	closest := slices.MinFunc(found, func(a, b [][]string) int { return len(wrong(a)) - len(wrong(b)) })
	if bad := wrong(closest); len(bad) > 0 {
		slot, a := bad[0][0], bad[0][1]
		has := "has no tag. Tag it"
		if tag := s.tag(e.File, a); tag != "" {
			has = "is tagged " + tag + ". Change a tag"
		}
		s.fail(e.Pos, "this could mean %s, but '%s' of %s is tagged %s and '%s' %s, or list the indices", listing(f, closest), slot, f.ID, s.tag(f.File, slot), a, has)
	}
	found = slices.DeleteFunc(found, func(pick [][]string) bool { return len(wrong(pick)) > 0 })
	// better tells whether a keeps every name that b keeps, and more.
	better := func(a, b [][]string) bool {
		more := false
		for i := range slots {
			inA, inB := slices.Equal(a[i], same[i]), slices.Equal(b[i], same[i])
			if inB && !inA {
				return false
			}
			more = more || inA && !inB
		}
		return more
	}
	var best [][][]string
	for _, a := range found {
		if !slices.ContainsFunc(found, func(b [][]string) bool { return better(b, a) }) {
			best = append(best, a)
		}
	}
	if len(best) > 1 {
		s.fail(e.Pos, "this could mean %s or %s. List the indices to choose one", listing(f, best[0]), listing(f, best[1]))
	}
	if s.report != nil && len(s.calls) <= 1 {
		call := Inferred{List: listing(f, best[0])}
		for i, pick := range best[0] {
			if slices.Equal(pick, same[i]) {
				call.Kept = append(call.Kept, pick[0])
			}
		}
		s.report.Calls[e] = call
	}
	return best[0]
}

// unlike lists each index of f with one for it that its tag rules out. A tagged index
// takes the same tag or the same letter.
func (s *scope) unlike(e *syntax.Call, f *syntax.Func, slots []syntax.Slot, pick [][]string) (out [][2]string) {
	for i, slot := range slots {
		tag := s.tag(f.File, slot.Name)
		for _, a := range pick[i] {
			if a = plain(a); tag != "" && tag != s.tag(e.File, a) && syntax.Letter(a) != syntax.Letter(slot.Name) {
				out = append(out, [2]string{slot.Name, a})
			}
		}
	}
	return out
}

// tag is what a file calls an index, or "".
func (s *scope) tag(file, index string) string {
	x, _ := s.files[file].Index(index)
	return x.Tag.ID
}

// fits tells whether a call may pass the indices pick[i] for slots[i].
func fits(f *syntax.Func, slots []syntax.Slot, pick [][]string, args []*Val, has [][]string) bool {
	to := map[string][]string{}
	for i, slot := range slots {
		to[slot.Name] = pick[i]
	}
	listed := slices.Concat(pick...)
	extras := make([][]string, len(args))
	for i, p := range f.Params {
		var used []string
		if p.Type != nil {
			for _, slot := range p.Type.Slots {
				used = append(used, to[slot.Name]...)
			}
		}
		for k, a := range used {
			if slices.Contains(used[:k], a) {
				return false
			}
		}
		extras[i] = slices.DeleteFunc(slices.Clone(has[i]), func(a string) bool { return slices.Contains(used, a) })
		if p.Type == nil {
			continue
		}
		b1 := len(extras[i]) > 0 && !p.Type.Rest
		b2 := slices.ContainsFunc(extras[i], func(a string) bool { return slices.Contains(listed, a) })
		along, positions := strings.CutPrefix(p.Type.Elem, "&")
		b3 := positions && args[i].Index != "" && to[along] != nil && !slices.Equal(to[along], []string{plain(args[i].Index)})
		if b1 || b2 || b3 {
			return false
		}
	}
	most := slices.MaxFunc(extras, func(a, b []string) int { return len(a) - len(b) })
	return !slices.ContainsFunc(extras, func(x []string) bool { return !subset(x, most) })
}

// several tells whether the current function declares an index as (i).
func (s *scope) several(index string) bool {
	return s.fn != nil && slices.Contains(s.fn.Slots(), syntax.Slot{Name: index, Many: true})
}

// ordered rejects a use of the order of several indices if the caller did not list them.
func (s *scope) ordered(at syntax.Pos, axes []string) {
	for _, a := range axes {
		if len(axes) > 1 && strings.Contains(a, "|?") {
			s.fail(at, "the order of the indices in '%s' matters here, so the call has to list them", plain(a))
		}
	}
}

// listing writes a call with its indices, such as affine{dim f}.
func listing(f *syntax.Func, pick [][]string) string {
	var out []string
	for _, p := range pick {
		if len(p) == 1 {
			out = append(out, p[0])
		} else {
			out = append(out, "("+strings.Join(p, " ")+")")
		}
	}
	return f.ID + "{" + strings.Join(out, " ") + "}"
}
