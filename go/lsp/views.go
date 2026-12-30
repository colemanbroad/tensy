package lsp

import (
	"cmp"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"tensy/compile"
	"tensy/format"
	"tensy/syntax"
)

// ---- hints ----

// hints show after each signature how its lengths depend on each other, as in `where out.p = x.p // 2`.
func (f *folder) hints(path string) []object {
	out := []object{}
	for _, file := range f.files {
		for _, fn := range file.Funcs {
			_, rules, ok := strings.Cut(f.report.Shown[f.report.Homes.Key(fn.Name)], " where ")
			if file.Path != path || !ok {
				continue
			}
			depth, end := 0, fn.Pos
			for _, t := range file.Tokens[slices.IndexFunc(file.Tokens, func(t syntax.Token) bool { return t.Pos == fn.Pos }):] {
				if depth == 0 && (t.Text == "=" || t.Kind == "line") {
					break
				} else if end = t.Pos; t.Kind == "op" && strings.Contains("([{", t.Text) {
					depth++
				} else if t.Kind == "op" && strings.Contains(")]}", t.Text) {
					depth--
				}
			}
			out = append(out, object{"position": object{"line": end.Line - 1, "character": end.End}, "label": "where " + rules, "paddingLeft": true})
		}
	}
	return out
}

// ---- hover ----

var (
	brackets = regexp.MustCompile(`\[[^\]]*\]|\{[^}]*\}|&[\pL\pN_]+`)
	word     = regexp.MustCompile(`\pL[\pL\pN_]*`)
)

// legend explains the indices that a type or signature mentions, as an index block would.
// The first file that says something about an index decides.
func (f *folder) legend(text string, source func(string) string, files ...string) string {
	out, seen := "", map[string]bool{}
	for _, name := range word.FindAllString(strings.Join(brackets.FindAllString(bare(text), -1), " "), -1) {
		for _, file := range files {
			if tag, meaning := f.explain(file, name, source); !seen[name] && tag+meaning != "" {
				seen[name] = true
				out += "    " + name
				if tag != "" {
					out += " : " + tag
				}
				if meaning != "" {
					out += "  # " + meaning
				}
				out += "\n"
			}
		}
	}
	if out == "" {
		return ""
	}
	return "\n" + strings.TrimSpace(format.Source("index\n"+out, false))
}

// explain finds the tag and the comment of an index in the index block.
func (f *folder) explain(file, index string, source func(string) string) (tag, meaning string) {
	x := f.letters[file][syntax.Letter(index)]
	if x == nil {
		return "", ""
	}
	_, comment, _ := strings.Cut(strings.Split(source(file), "\n")[x.Def.Line-1], "#")
	return f.sites[x.Def].Type, strings.TrimSpace(comment)
}

// bound is the n of `for i < n:` in a function, or "" if there is none or there are several.
func (f *folder) bound(fn *syntax.Func, index string, source func(string) string) string {
	found := map[string]bool{}
	for _, file := range f.files {
		header, depth, from := -1, 0, syntax.Token{} // the depth of an open header, and the < of its item
		for i, t := range file.Tokens {
			if file.Path != fn.File || t.Line < fn.Line || t.Line > fn.Last {
				continue
			}
			b1 := header == depth && (t.Text == "," || t.Text == ":" || t.Text == "with")
			switch {
			case t.Text == "for" || t.Text == "fold" || t.Text == "scan":
				header, from = depth, syntax.Token{}
			case b1 && from.Text != "":
				line := []rune(strings.Split(source(fn.File), "\n")[from.Line-1])
				if t.Line == from.Line {
					found[strings.TrimSpace(string(line[from.End:t.Col]))] = true
				}
				from = syntax.Token{}
			case t.Text == "<" && header == depth && from.Text == "" && file.Tokens[i-1].Text == index:
				from = t
			case strings.Contains("([{", t.Text) && t.Kind == "op":
				depth++
			case strings.Contains(")]}", t.Text) && t.Kind == "op":
				depth--
			}
			if b1 && t.Text != "," {
				header = -1
			}
		}
	}
	if len(found) != 1 {
		return ""
	}
	return slices.Collect(maps.Keys(found))[0]
}

// hover describes a mention: its type here, where it comes from, what its indices mean and its comments.
func (f *folder) hover(at syntax.Pos, s site, source func(string) string) string {
	code, comment, _ := strings.Cut(strings.Split(source(s.Def.File)+"\n", "\n")[s.Def.Line-1], "#")
	code, comment = strings.TrimSpace(code), strings.TrimSpace(strings.TrimLeft(comment, "#"))
	typ := s.Type
	if e, ok := lookup(f.known[s.Owner], s.Name); ok && typ == "" {
		typ = e.typ
	}
	meaning, note := "", ""
	switch s.Kind {
	case "function":
		code, comment = strings.Replace(f.shown[f.key(s.Symbol)], " where ", "\n    where ", 1), f.function(f.key(s.Symbol)).Doc
		switch here := "\n# here: " + s.Type; {
		case at == s.Def || s.Type == "":
			code += f.legend(code, source, s.Def.File)
		case at.File == s.Def.File:
			code += here + f.legend(code+here, source, at.File)
		default:
			code += f.legend(code, source, s.Def.File) + here + f.legend(here, source, at.File, s.Def.File)
		}
	case "type":
		code = "type " + s.Name
		for _, file := range f.files {
			for _, r := range file.Records {
				if r.ID == s.Name && file.Path == s.Def.File {
					comment = r.Doc
					for _, p := range r.Fields {
						code += "\n    " + p.ID + " : " + p.Type.String()
					}
					code += f.legend(code, source, file.Path)
				}
			}
		}
	case "file":
		code, comment = "# "+s.Name+".tensy", introduction(source(s.Def.File))
	case "constant":
		if typ != "" {
			note = "`" + s.Name + " : " + typ + "`"
			code += f.legend(typ, source, at.File)
		}
	case "tag":
		code, comment = "tag "+s.Name, ""
		var tagged []string
		for _, file := range f.files {
			for _, x := range file.Indices {
				if x.Tag.ID == s.Name && file.Path == at.File {
					tagged = append(tagged, "`"+x.ID+"`")
				}
			}
		}
		note = "Tag of " + strings.Join(tagged, ", ") + "."
	case "index":
		if code, comment = "index "+s.Name, ""; typ != "" {
			code += " : " + typ
		}
		note = fmt.Sprintf("First used on line %d.", s.Def.Line)
		if f.letters[at.File][syntax.Letter(s.Name)] != nil {
			_, meaning = f.explain(at.File, s.Name, source)
			note = ""
		}
		if fn := f.function(s.Owner); fn != nil {
			for _, p := range fn.Params {
				if p.Type != nil && slices.ContainsFunc(p.Type.Slots, func(x syntax.Slot) bool { return x.Name == s.Name }) {
					note = "Index of `" + p.ID + " : " + p.Type.String() + "`."
					break
				}
			}
			if bound := f.bound(fn, s.Name, source); bound != "" {
				code += "\n" + s.Name + " < " + bound
			}
		}
	default:
		code, note = s.Name+" : "+typ+f.legend(typ, source, at.File, s.Def.File), fmt.Sprintf("%s of `%s`", s.Kind, s.Owner[strings.LastIndex(s.Owner, " ")+1:])
	}
	parts := []string{"```tensy\n" + code + "\n```", meaning, note, comment, f.usage(s), f.compiled(s, at, source)}
	return strings.Join(slices.DeleteFunc(parts, func(p string) bool { return p == "" }), "\n\n")
}

// usage says which operations need an index, in a function or, for a letter of an index block, in each function of the file.
func (f *folder) usage(s site) string {
	if s.Kind != "index" {
		return ""
	}
	uses, homes := f.report.Uses, f.report.Homes
	if own, known := uses[s.Owner]; known {
		if len(own[s.Name]) == 0 {
			if !slices.ContainsFunc(f.function(s.Owner).Slots(), func(x syntax.Slot) bool { return x.Name == s.Name }) {
				return ""
			}
			return fmt.Sprintf("Only passed along. Every `%s` is computed on its own, in the same way.", s.Name)
		}
		out := origins(own[s.Name])
		if list := summary(own[s.Name], ""); list != "" {
			out = "Used by\n" + list + "\n" + out
		}
		return strings.TrimSpace(out)
	}
	out, passed := "", false
	for _, file := range f.files {
		for _, fn := range file.Funcs {
			if key := homes.Key(fn.Name); file.Path == s.Owner && uses[key] != nil {
				passed = passed || slices.ContainsFunc(fn.Slots(), func(x syntax.Slot) bool { return syntax.Letter(x.Name) == s.Name })
				here := slices.DeleteFunc(letter(uses[key], s.Name), func(u compile.Use) bool {
					return slices.ContainsFunc(u.Calls, func(call syntax.Name) bool {
						// A function of the same file lists its own uses.
						return f.function(homes.Key(call)).File == s.Owner && len(letter(uses[homes.Key(call)], s.Name)) > 0
					})
				})
				out += summary(here, "`"+fn.ID+"`: ")
			}
		}
	}
	switch {
	case out != "":
		return strings.TrimSpace("Used in\n" + out)
	case passed:
		return "Only passed along in this file."
	}
	return ""
}

// Uses that only say where an index comes from or goes to, or what it lines up with.
var weak = []struct{ sign, text string }{{"by ", "Comes from "}, {"with ", "Lines up with "}, {"← ", "Renamed from "}, {"→ ", "Renamed to "}}

func isWeak(u compile.Use) bool {
	return slices.ContainsFunc(weak, func(w struct{ sign, text string }) bool { return strings.HasPrefix(u.Text, w.sign) })
}

// origins writes them as sentences. Next to operations, only the other names of an index are worth showing.
func origins(uses []compile.Use) string {
	busy := slices.ContainsFunc(uses, func(u compile.Use) bool { return !isWeak(u) })
	var out []string
	for i, w := range weak {
		var names []string
		for _, u := range uses {
			if name, ok := strings.CutPrefix(u.Text, w.sign); ok && !slices.Contains(names, "`"+name+"`") {
				names = append(names, "`"+name+"`")
			}
		}
		if len(names) > 0 && (i > 1 || !busy) {
			out = append(out, w.text+strings.Join(names, ", ")+".")
		}
	}
	return strings.Join(out, " ")
}

// letter collects the uses of an index with and without primes, unless they only follow it.
func letter(uses map[string][]compile.Use, name string) (out []compile.Use) {
	for _, x := range slices.Sorted(maps.Keys(uses)) {
		for _, u := range uses[x] {
			if syntax.Letter(x) == name && !isWeak(u) {
				out = append(out, u)
			}
		}
	}
	return out
}

// summary lists the operations by the function they are in, those closest first.
func summary(uses []compile.Use, prefix string) string {
	uses = slices.Clone(uses)
	slices.SortStableFunc(uses, func(a, b compile.Use) int {
		return cmp.Or(cmp.Compare(len(a.Calls), len(b.Calls)), cmp.Compare(a.File, b.File), cmp.Compare(a.Line, b.Line), cmp.Compare(a.Col, b.Col))
	})
	var where []string
	texts, through := map[string][]string{}, map[string]string{}
	for _, u := range uses {
		if isWeak(u) {
			continue
		}
		in, by := "", []string{}
		for _, c := range u.Calls {
			by = append(by, "`"+c.ID+"`")
		}
		if n := len(by); n > 0 {
			in = " in " + by[n-1]
			if texts[in] == nil && n > 1 {
				through[in] = ", through " + strings.Join(by[:n-1], " → ")
			}
		}
		text := "`" + u.Text + "`"
		if name, ok := strings.CutSuffix(u.Text, " as a number"); ok {
			text = "`" + name + "` as a number"
		}
		if texts[in] == nil {
			where = append(where, in)
		}
		if !slices.Contains(texts[in], text) {
			texts[in] = append(texts[in], text)
		}
	}
	out := ""
	for i, in := range where {
		if i == 5 {
			out += fmt.Sprintf("- %s%d more functions\n", prefix, len(where)-i)
			break
		}
		out += "- " + prefix + strings.Join(texts[in], ", ") + in + through[in] + "\n"
	}
	return out
}

func (t *table) function(key string) *syntax.Func {
	for _, f := range t.files {
		for _, fn := range f.Funcs {
			if t.report.Homes.Key(fn.Name) == key {
				return fn
			}
		}
	}
	return nil
}

// compiled reads what `tensy hlo --inspect` saved beside the source, unless a file has changed since.
func (f *folder) compiled(s site, at syntax.Pos, source func(string) string) string {
	var saved struct {
		Inputs   map[string]string
		Bindings []compile.Binding
	}
	text, err := os.ReadFile(filepath.Join(filepath.Dir(at.File), ".tensy-inspect.json"))
	if err != nil || json.Unmarshal(text, &saved) != nil {
		return ""
	}
	for path, hash := range saved.Inputs {
		if fmt.Sprintf("%x", sha256.Sum256([]byte(source(path)))) != hash {
			return ""
		}
	}
	var out []string
	for _, b := range saved.Bindings {
		if b.Source != s.Def.File || b.Line != s.Def.Line || b.Col != s.Def.Col || b.Name != s.Name || b.DType == "" {
			continue
		}
		row := b.Context + "  ["
		for i, a := range b.Axes {
			row += fmt.Sprintf("%s=%d ", a, b.Dims[i])
		}
		row = strings.TrimSuffix(row, " ") + "] " + b.DType
		if b.DType[0] != 'i' && !b.StorageOnly {
			row += fmt.Sprintf(", computed in %s, summed in %s", cmp.Or(b.Mode.Coarse, b.Mode.Compute), b.Mode.Accumulate)
		}
		if !slices.Contains(out, row) {
			out = append(out, row)
		}
	}
	if len(out) == 0 {
		return ""
	}
	if n := len(out); n > 4 {
		out = append(out[:4], fmt.Sprintf("and %d more", n-4))
	}
	return "Compiled as\n\n```text\n" + strings.Join(out, "\n") + "\n```"
}

// introduction is the comment at the top of a file.
func introduction(text string) string {
	var out []string
	for _, l := range strings.Split(text, "\n") {
		if !strings.HasPrefix(l, "#") {
			break
		}
		out = append(out, strings.TrimSpace(strings.TrimLeft(l, "#")))
	}
	return strings.Join(out, " ")
}

// ---- outline and formatting ----

func (f *folder) outline(path string) []object {
	out := []object{}
	add := func(n syntax.Name, kind, last int, detail string, children []object) {
		if children == nil {
			children = []object{}
		}
		whole := object{"start": object{"line": n.Line - 1, "character": 0}, "end": object{"line": last, "character": 0}}
		out = append(out, object{"name": n.ID, "detail": detail, "kind": kind, "range": whole, "selectionRange": span(n.Pos), "children": children})
	}
	for _, file := range f.files {
		if file.Path != path {
			continue
		}
		for _, st := range file.Consts {
			if a, ok := st.(*syntax.Assign); ok {
				add(a.Targets[0], 14, a.Line, "", nil)
			}
		}
		for _, r := range file.Records {
			var fields []object
			last := r.Line
			for _, p := range r.Fields {
				fields = append(fields, object{"name": p.ID, "detail": p.Type.String(), "kind": 8, "range": span(p.Pos), "selectionRange": span(p.Pos)})
				last = p.Line
			}
			add(r.Name, 23, last, "", fields)
		}
		for _, fn := range file.Funcs {
			_, result, _ := strings.Cut(f.shown[f.report.Homes.Key(fn.Name)], ") → ")
			add(fn.Name, 12, fn.Last, result, nil)
		}
	}
	return out
}

func reformat(text string) []object {
	out := format.Source(text, false)
	if out == text {
		return []object{}
	}
	all := object{"start": object{"line": 0, "character": 0}, "end": object{"line": strings.Count(text, "\n") + 1, "character": 0}}
	return []object{{"range": all, "newText": out}}
}

// ---- completion ----

var (
	partial  = regexp.MustCompile(`[\pL\pN_]*['"]*$`)
	chain    = regexp.MustCompile(`(\pL[\pL\pN_'"]*(?:\.\pL[\pL\pN_'"]*)*)$`)
	typeNext = regexp.MustCompile(`(:|->|→)\s*(\[[^\]]*\])?\s*$`)
	kinds    = map[string]int{"function": 3, "field": 5, "local": 6, "parameter": 6, "variable": 6, "file": 9, "keyword": 14, "constant": 21, "type": 23, "index": 25, "tag": 20}
)

// complete works from the text before the cursor and the last definitions that parsed.
func (f *folder) complete(path string, lines []string, line, col int) []object {
	out := []object{}
	if line >= len(lines) {
		return out
	}
	row := []rune(lines[line])
	before := string(row[:min(col, len(row))])
	if strings.Contains(before, "#") {
		return out
	}
	before = partial.ReplaceAllString(before, "")
	var homes syntax.Homes
	if f.table != nil {
		homes = f.report.Homes
	}
	owner := ""
	for i := line; i >= 0 && owner == ""; i-- {
		if name := partial.FindString(strings.SplitN(strings.TrimPrefix(lines[i], "type ")+" ", "(", 2)[0]); name != "" && lines[i][0] != ' ' {
			// A definition with an error is missing, so look for what it was.
			owner = homes.Key(syntax.Name{Pos: syntax.Pos{File: path}, ID: name})
			if owner == "" {
				owner = path + " " + name
			}
			if f.known[owner] == nil {
				owner = name
			}
		}
	}
	add := func(rank int, e entry, detail string) {
		if !slices.ContainsFunc(out, func(x object) bool { return x["label"] == e.name }) {
			out = append(out, object{"label": e.name, "kind": kinds[e.kind], "detail": detail, "sortText": fmt.Sprintf("%d%s", rank, e.name)})
		}
	}
	names := func(rank int, owner string, want ...string) {
		for _, e := range slices.Backward(f.known[owner]) {
			if slices.Contains(want, e.kind) {
				add(rank, e, strings.TrimSpace(e.typ+" "+e.kind))
			}
		}
	}
	if strings.HasSuffix(before, ".") {
		if m := chain.FindString(strings.TrimSuffix(before, ".")); m != "" {
			parts := strings.Split(m, ".")
			e, ok := lookup(f.known[owner], parts[0])
			if !ok {
				e, _ = lookup(f.known[path], parts[0])
			}
			from := path // the file that the type of e is written in
			of := func(typ string) string {
				n := syntax.Name{Pos: syntax.Pos{File: from}, ID: record(typ)}
				if home := homes.Home(n); home != nil {
					from = home.Path
				}
				return homes.Key(n)
			}
			for _, p := range parts[1:] {
				e, _ = lookup(f.known[of(e.typ)], p)
			}
			names(0, of(e.typ), "field")
			for _, n := range indexNames(strings.TrimSuffix(e.typ, record(e.typ))) {
				add(1, entry{n, "index", ""}, "length")
			}
			if file := homes.File(path, m); !ok && e.name == "" && file != nil {
				for key, s := range f.globals {
					if s.Def.File == file.Path && s.Name != "main" {
						add(0, entry{s.Name, s.Kind, ""}, cmp.Or(f.shown[key], s.Kind))
					}
				}
			}
		}
		return out
	}
	// The innermost open bracket.
	var open []int
	for i, c := range before {
		if strings.ContainsRune("([{", c) {
			open = append(open, i)
		} else if strings.ContainsRune(")]}", c) && len(open) > 0 {
			open = open[:len(open)-1]
		}
	}
	index := strings.HasSuffix(before, " *") || strings.HasSuffix(before, "&")
	if n := len(open); n > 0 && !index {
		inside := before[open[n-1]:]
		index = inside[0] == '{' || inside[0] == '[' && !strings.HasSuffix(strings.TrimRight(inside, " "), "=")
	}
	if index {
		names(0, owner, "index")
		names(1, path, "index")
		if strings.HasSuffix(before, "grad{") {
			names(0, owner, "parameter")
		}
		return out
	}
	// Names of this file and the standard library need no file in front.
	near := func(rank int, kind string) {
		if f.table == nil {
			return
		}
		for key, s := range f.globals {
			if s.Kind == kind && s.Name != "main" && homes.Key(syntax.Name{Pos: syntax.Pos{File: path}, ID: s.Name}) == key {
				add(rank, entry{s.Name, kind, ""}, cmp.Or(f.shown[key], kind))
			}
		}
	}
	files := func(rank int) {
		if f.table != nil {
			for file, s := range f.modules {
				if file != path && !syntax.IsLibrary(file) {
					add(rank, entry{s.Name, "file", ""}, s.Name+".tensy")
				}
			}
		}
	}
	top := line
	for top > 0 && strings.HasPrefix(lines[top]+" ", " ") {
		top--
	}
	if strings.HasPrefix(lines[top], "index") {
		if typeNext.MatchString(before) {
			names(0, "", "tag")
		}
		return out
	}
	if typeNext.MatchString(before) {
		for _, t := range []string{"float", "int", "bool"} {
			add(0, entry{t, "keyword", ""}, "")
		}
		near(1, "type")
		files(2)
		return out
	}
	names(0, owner, "local", "parameter", "index")
	names(1, path, "constant")
	near(2, "function")
	near(3, "type")
	files(3)
	for _, name := range slices.Concat(syntax.Reductions, compile.Builtins, []string{"grad", "value_and_grad"}) {
		add(4, entry{name, "function", ""}, "built in")
	}
	for _, name := range syntax.Keywords {
		add(5, entry{name, "keyword", ""}, "")
	}
	return out
}
