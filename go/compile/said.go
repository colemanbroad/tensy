package compile

import (
	"fmt"
	"slices"
	"strings"

	"tensy/syntax"
)

// A reader takes two axes with the same name for equally long. Where a function relates them in another way,
// as in out.p = x.p // 2, one of its assertions has to say so.

// sets joins names into groups.
type sets map[string]string

func (s sets) find(a string) string {
	for s[a] != "" {
		a = s[a]
	}
	return a
}

func (s sets) join(a, b string) {
	if a, b = s.find(a), s.find(b); a != b {
		s[a] = b
	}
}

// written is a length in a signature, such as x.p or out.p.
type written struct {
	name, letter string
	at           syntax.Pos
}

// lengths lists those of f's signature. A result without a type has the indices that it has.
func (t *sampler) lengths(f *syntax.Func) (out []written) {
	add := func(array, letter string, at syntax.Pos) {
		if w := (written{array + "." + letter, letter, at}); t.at(w.name) > 0 {
			out = append(out, w)
		}
	}
	for _, p := range f.Params {
		for i := 0; p.Type != nil && i < len(p.Type.Slots); i++ {
			add(p.ID, p.Type.Slots[i].Name, p.Pos)
		}
	}
	switch {
	case slices.ContainsFunc(f.Params, func(p syntax.Param) bool { return p.ID == "out" }):
	case f.Result == nil && !t.several:
		for _, a := range t.order {
			add("out", a, f.Pos)
		}
	case f.Result != nil:
		for _, s := range f.Result.Slots {
			add("out", s.Name, f.Result.Pos)
		}
	}
	return out
}

// at is how long an index is, or 0 if it has no made-up length.
func (t *sampler) at(name string) int64 {
	if n, ok := t.value[name]; ok {
		return n
	}
	return t.result[strings.TrimPrefix(name, "out.")]
}

// names lists the lengths and integers that a formula reads.
func (f *formula) names() (out []string) {
	if f.name != "" {
		return []string{f.name}
	}
	for _, p := range f.parts {
		out = append(out, p.names()...)
	}
	return out
}

// source writes a formula as Tensy does.
func (f *formula) source() string {
	return strings.ReplaceAll(f.plain().String(), " = ", " == ")
}

// plain writes min and max with if.
func (f *formula) plain() *formula {
	out := *f
	out.parts = make([]*formula, len(f.parts))
	for i, p := range f.parts {
		out.parts[i] = p.plain()
	}
	if op := map[string]string{"min": "<", "max": ">"}[f.op]; op != "" {
		l, r := out.parts[0], out.parts[1]
		return &formula{op: "if", parts: []*formula{l, {op: op, parts: []*formula{l, r}}, r}}
	}
	return &out
}

// conditions splits an assertion at `and`.
func conditions(e syntax.Expr) []syntax.Expr {
	if b, ok := e.(*syntax.Binary); ok && b.Op == "and" {
		return append(conditions(b.L), conditions(b.R)...)
	}
	return []syntax.Expr{e}
}

// chains lists the names and lengths that an expression reads, such as k and x.p.
func chains(e syntax.Expr) (out []string) {
	switch e.(type) {
	case *syntax.Name, *syntax.Field:
		return []string{syntax.Source(e)}
	}
	for _, x := range syntax.Parts(e) {
		out = append(out, chains(x)...)
	}
	return out
}

// unsaid finds two lengths in f's signature that have the same letter and depend on each other without being
// equal, although no assertion mentions both. It also finds positions along a letter with several lengths.
func unsaid(f *syntax.Func, laws []*formula, rounds ...*sampler) *syntax.Error {
	all := rounds[0].lengths(f)
	equal, related, said := sets{}, sets{}, sets{}
	keys := []string{}
	for _, w := range all {
		keys = append(keys, w.name)
	}
	for key := range rounds[0].value {
		if visible(key) {
			keys = append(keys, key)
		}
	}
	for i, a := range keys {
		for _, b := range keys[i+1:] {
			if !slices.ContainsFunc(rounds, func(t *sampler) bool { return t.at(a) != t.at(b) }) {
				equal.join(a, b)
				related.join(a, b)
				said.join(a, b)
			}
		}
	}
	// A law about two lengths sets one by the other. One about three leaves some freedom.
	groups := make([][]string, len(laws))
	for i, l := range laws {
		for _, n := range l.names() {
			if n = equal.find(n); !slices.Contains(groups[i], n) {
				groups[i] = append(groups[i], n)
			}
		}
		if len(groups[i]) == 2 && l.op == "=" && l.parts[0].op != "%" {
			related.join(groups[i][0], groups[i][1])
		}
	}
	asserts := slices.Clone(f.Claims)
	locals := map[string]syntax.Expr{}
	for _, st := range f.Body.Stmts {
		switch st := st.(type) {
		case *syntax.Assert:
			asserts = append(asserts, st)
		case *syntax.Assign:
			if len(st.Targets) == 1 {
				locals[st.Targets[0].ID] = st.Value
			}
		}
	}
	for _, a := range asserts {
		for _, c := range conditions(a.Cond) {
			names := chains(c)
			for i := 0; i < len(names); i++ {
				said.join(names[i], names[0])
				if value := locals[names[i]]; value != nil { // as in n = x.p // 2 and then assert out.p == n
					names = append(names, chains(value)...)
				}
			}
		}
	}
	var letters, is, say []string
	var at syntax.Pos
	for i, b := range all {
		for _, a := range all[:i] {
			if a.letter != b.letter || said.find(a.name) == said.find(b.name) {
				continue
			}
			var why []*formula
			x, y := equal.find(a.name), equal.find(b.name)
			for j, l := range laws {
				has := func(n string) bool { return slices.Contains(groups[j], n) }
				left := equal.find(l.parts[0].name) // z = x + y ties z to both, but x and y are free
				if has(x) && has(y) && (l.op != "=" || left == "" || left == x || left == y) {
					why = []*formula{l}
					break
				} else if related.find(x) == related.find(y) && (has(x) || has(y)) {
					why = append(why, l)
				}
			}
			if len(why) == 0 {
				continue
			}
			if len(letters) == 0 {
				at = b.at
			}
			if name := "'" + a.letter + "'"; !slices.Contains(letters, name) {
				letters = append(letters, name)
			}
			for _, l := range why {
				text := l.String()
				if l.op == "=" && l.parts[0].name != "" {
					text = l.parts[0].name + " is " + l.parts[1].String()
				}
				if !slices.Contains(is, text) {
					is, say = append(is, text), append(say, l.source())
				}
			}
			said.join(a.name, b.name)
		}
	}
	if len(letters) > 0 {
		verb := map[bool]string{true: "has", false: "have"}[len(letters) == 1]
		return &syntax.Error{Pos: at, Msg: fmt.Sprintf("%s %s two lengths here: %s. If you mean that, write: assert %s", strings.Join(letters, " and "), verb, strings.Join(is, " and "), strings.Join(say, " and "))}
	}
	for _, t := range f.Types() {
		i, ok := strings.CutPrefix(t.Elem, "&")
		if !ok || t.Of.ID != "" {
			continue
		}
		along := slices.DeleteFunc(slices.Clone(all), func(w written) bool { return w.letter != i })
		for _, w := range along {
			if equal.find(w.name) != equal.find(along[0].name) {
				or := ""
				if !strings.HasPrefix(w.name, "out.") && related.find(equal.find(w.name)) != related.find(equal.find(along[0].name)) {
					or = fmt.Sprintf(", or assert %s == %s", along[0].name, w.name)
				}
				return &syntax.Error{Pos: t.Pos, Msg: fmt.Sprintf("&%s could be a position along %s or %s, which can differ. Write &%[2]s%[4]s", i, along[0].name, w.name, or)}
			}
		}
	}
	return nil
}

// untrue finds a claim about the result that made-up lengths do not fulfil.
func untrue(f *syntax.Func, laws []*formula, rounds ...*sampler) *syntax.Error {
	for _, a := range f.Claims {
		for _, c := range conditions(a.Cond) {
			if slices.ContainsFunc(rounds, func(t *sampler) bool { return !t.broken[c.At()] }) {
				continue
			}
			names := chains(c)
			for _, l := range laws {
				if l.op == "=" && strings.HasPrefix(l.parts[0].name, "out.") && slices.Contains(names, l.parts[0].name) {
					return &syntax.Error{Pos: c.At(), Msg: fmt.Sprintf("this is wrong: %s is %s", l.parts[0], l.parts[1])}
				}
			}
			return &syntax.Error{Pos: c.At(), Msg: "this does not follow from the function"}
		}
	}
	return nil
}
