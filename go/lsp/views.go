package lsp

import (
	"cmp"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"tensy/compile"
	"tensy/format"
	"tensy/syntax"
)

// ---- hover ----

var (
	brackets = regexp.MustCompile(`\[[^\]]*\]|\{[^}]*\}|&[\pL\pN_]+`)
	word     = regexp.MustCompile(`\pL[\pL\pN_]*`)
)

// legend explains the indices that a type or signature mentions, as an index block would.
// The first file that says something about an index decides.
func (f *folder) legend(text string, source func(string) string, files ...string) string {
	out, seen := "", map[string]bool{}
	for _, name := range word.FindAllString(strings.Join(brackets.FindAllString(text, -1), " "), -1) {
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

// explain finds the tag and the comment of an index, which are in the index block or where the file sets its length.
func (f *folder) explain(file, index string, source func(string) string) (tag, meaning string) {
	x := f.letters[file][syntax.Letter(index)]
	if x == nil {
		x = f.own[file][index]
	}
	if x == nil {
		return "", ""
	}
	code, comment, _ := strings.Cut(strings.Split(source(file), "\n")[x.Def.Line-1], "#")
	if x == f.own[file][index] && !strings.HasPrefix(code, "|"+index+"|") {
		return "", ""
	}
	return f.sites[x.Def].Type, strings.TrimSpace(comment)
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
				if r.ID == s.Name {
					comment = r.Doc
					for _, p := range r.Fields {
						code += "\n    " + p.ID + " : " + p.Type.String()
					}
					code += f.legend(code, source, file.Path)
				}
			}
		}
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
		index := "index " + s.Name
		if typ != "" {
			index += " : " + typ
		}
		if strings.HasPrefix(code, "|"+s.Name+"|") {
			code = index + "\n" + code
		} else {
			code, comment = index, ""
			note = fmt.Sprintf("First used on line %d.", s.Def.Line)
		}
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
		}
	default:
		code, note = s.Name+" : "+typ+f.legend(typ, source, at.File, s.Def.File), fmt.Sprintf("%s of `%s`", s.Kind, s.Owner[strings.LastIndex(s.Owner, " ")+1:])
	}
	parts := []string{"```tensy\n" + code + "\n```", meaning, note, comment, f.compiled(s, at, source)}
	return strings.Join(slices.DeleteFunc(parts, func(p string) bool { return p == "" }), "\n\n")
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
	kinds    = map[string]int{"function": 3, "field": 5, "local": 6, "parameter": 6, "keyword": 14, "constant": 21, "type": 23, "index": 25, "tag": 20}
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
			owner = homes.Key(syntax.Name{Pos: syntax.Pos{File: path}, ID: name})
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
			for _, p := range parts[1:] {
				e, _ = lookup(f.known[record(e.typ)], p)
			}
			names(0, record(e.typ), "field")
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
	index := strings.HasSuffix(before, " *") || strings.HasSuffix(before, "|") || strings.HasSuffix(before, "&")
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
	types := func(rank int) {
		for name, s := range f.symbols() {
			if s.Kind == "type" {
				add(rank, entry{name, "type", ""}, "type")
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
		types(1)
		return out
	}
	names(0, owner, "local", "parameter", "index")
	names(1, path, "constant")
	for key, text := range f.shown {
		name := key[strings.LastIndex(key, " ")+1:]
		if name != "main" && homes.Key(syntax.Name{Pos: syntax.Pos{File: path}, ID: name}) == key {
			add(2, entry{name, "function", ""}, text)
		}
	}
	types(3)
	for _, name := range slices.Concat(syntax.Reductions, compile.Builtins, []string{"grad", "value_and_grad"}) {
		add(4, entry{name, "function", ""}, "built in")
	}
	for _, name := range syntax.Keywords {
		add(5, entry{name, "keyword", ""}, "")
	}
	return out
}

func (f *folder) symbols() map[string]*Symbol {
	if f.table == nil {
		return nil
	}
	return f.globals
}
