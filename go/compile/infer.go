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
	if matched && len(s.unlike(e, f, slots, same)) == 0 {
		return same
	}
	// Try options that agree with the tags first, and among them the name that stays.
	good := make([][][]string, len(slots))
	for i, slot := range slots {
		cost := func(o []string) (n int) {
			if !slices.Equal(o, same[i]) {
				n = 1
			}
			return n + 2*len(s.unlike(e, f, []syntax.Slot{slot}, [][]string{o}))
		}
		slices.SortStableFunc(options[i], func(a, b []string) int { return cost(a) - cost(b) })
		good[i] = slices.DeleteFunc(slices.Clone(options[i]), func(o []string) bool { return cost(o) > 1 })
	}
	try := func(options [][][]string, n int) [][][]string { return matches(f, slots, options, args, has, n) }
	found := try(good, 1)
	if len(found) == 0 {
		found = try(options, 1)
		if len(found) == 0 {
			return same // which reports the index that is missing
		}
		bad := s.unlike(e, f, slots, found[0])[0]
		slot, a := bad[0], bad[1]
		has := "has no tag. Tag it"
		if tag := s.tag(e.File, a); tag != "" {
			has = "is tagged " + tag + ". Change a tag"
		}
		s.fail(e.Pos, "this could mean %s, but '%s' of %s is tagged %s and '%s' %s, or list the indices", listing(f, found[0]), slot, f.ID, s.tag(f.File, slot), a, has)
	}
	// Keep each name that can stay beside those kept before it.
	keep := func(options [][][]string, i int) [][][]string {
		only := slices.Clone(options)
		only[i] = [][]string{same[i]}
		return only
	}
	kept, stays := good, make([]bool, len(slots))
	for i := range slots {
		stays[i] = slices.Equal(good[i][0], same[i]) && len(try(keep(kept, i), 1)) > 0
		if stays[i] {
			kept = keep(kept, i)
		}
	}
	// Another mapping is as good if it keeps the same names, or one that these rule out.
	found = try(kept, 2)
	for i := range slots {
		if !stays[i] && slices.Equal(good[i][0], same[i]) {
			found = append(found, try(keep(good, i), 1)...)
		}
	}
	best := found[0]
	if len(found) > 1 {
		s.fail(e.Pos, "this could mean %s or %s. List the indices to choose one", listing(f, best), listing(f, found[1]))
	}
	if s.report != nil && len(s.calls) <= 1 {
		call := Inferred{List: listing(f, best)}
		for i, slot := range slots {
			if stays[i] {
				call.Kept = append(call.Kept, slot.Name)
			}
		}
		s.report.Calls[e] = call
	}
	return best
}

// matches returns up to n mappings that fit. It tries the options of each slot in order.
func matches(f *syntax.Func, slots []syntax.Slot, options [][][]string, args []*Val, has [][]string, n int) (found [][][]string) {
	var search func(pick [][]string)
	search = func(pick [][]string) {
		if !fits(f, slots, pick, args, has) {
			return
		}
		if len(pick) == len(slots) {
			found = append(found, slices.Clone(pick))
			return
		}
		for _, o := range options[len(pick)] {
			if len(found) < n {
				search(append(pick, o))
			}
		}
	}
	search(nil)
	return found
}

// unlike lists each index of f with one for it that its tag rules out. A tagged index
// takes the same tag, or the same letter if the caller gives that no tag.
func (s *scope) unlike(e *syntax.Call, f *syntax.Func, slots []syntax.Slot, pick [][]string) (out [][2]string) {
	for i, slot := range slots {
		tag := s.tag(f.File, slot.Name)
		for _, a := range pick[i] {
			a = plain(a)
			own := s.tag(e.File, a)
			b1 := own == "" && syntax.Letter(a) == syntax.Letter(slot.Name)
			if tag != "" && tag != own && !b1 {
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

// fits tells whether a call may pass the indices pick[i] for slots[i]. Slots after the
// last pick are open, and it rejects what no choice for them could mend.
func fits(f *syntax.Func, slots []syntax.Slot, pick [][]string, args []*Val, has [][]string) bool {
	to := map[string][]string{}
	for i, p := range pick {
		to[slots[i].Name] = p
	}
	listed := slices.Concat(pick...)
	extras := make([][]string, len(args))
	for i, p := range f.Params {
		var used []string
		open, many := 0, false
		if p.Type != nil {
			for _, slot := range p.Type.Slots {
				used = append(used, to[slot.Name]...)
				if to[slot.Name] == nil {
					open, many = open+1, many || slot.Many
				}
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
		// Open slots have to take the indices that may not pass through.
		must := len(extras[i])
		if p.Type.Rest {
			must = 0
			for _, a := range extras[i] {
				if slices.Contains(listed, a) {
					must++
				}
			}
		}
		b1 := len(extras[i]) < open
		b2 := must > open && !many
		along, positions := strings.CutPrefix(p.Type.Elem, "&")
		b3 := positions && args[i].Index.name != "" && to[along] != nil && !slices.Equal(to[along], []string{plain(args[i].Index.name)})
		if b1 || b2 || b3 {
			return false
		}
	}
	if len(pick) < len(slots) {
		return true
	}
	most := slices.MaxFunc(extras, func(a, b []string) int { return len(a) - len(b) })
	return !slices.ContainsFunc(extras, func(x []string) bool { return !subset(x, most) })
}

// several tells whether the current function declares an index as (i).
func (s *scope) several(index string) bool {
	return s.fn != nil && slices.ContainsFunc(s.fn.Slots(), func(x syntax.Slot) bool { return x.Name == index && x.Many })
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
