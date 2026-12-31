// Package lsp answers an editor's questions about Tensy files.
package lsp

import (
	"maps"
	"regexp"
	"slices"
	"strings"

	"tensy/compile"
	"tensy/syntax"
)

// Symbol is one named thing and every place that mentions it.
type Symbol struct {
	Name, Kind string // function, type, field, parameter, local, constant, index, tag or file
	Owner      string // the Key of the function or type around it, else the file
	Def        syntax.Pos
	Refs       []syntax.Pos // includes Def
}

// near tells whether a file uses a symbol of the standard library, which needs no file in front.
func (s *Symbol) near(file string) bool {
	return syntax.IsLibrary(s.Def.File) && slices.ContainsFunc(s.Refs, func(p syntax.Pos) bool { return p.File == file })
}

// fixed tells whether the compiler knows a symbol by its name.
func (s *Symbol) fixed() bool {
	return s.Kind == "function" && (s.Name == "hash" || slices.Contains(compile.Drawers, s.Name)) && syntax.IsLibrary(s.Def.File)
}

// key is the Key of a function or type.
func (t *table) key(s *Symbol) string { return t.report.Homes.Key(syntax.Name{Pos: s.Def, ID: s.Name}) }

// site is one mention of a symbol.
type site struct {
	*Symbol
	Type string // here
}

// table holds the symbols of all files in a folder.
type table struct {
	files   []*syntax.File
	report  *compile.Report
	sites   map[syntax.Pos]site
	globals map[string]*Symbol            // functions and types
	members map[string]*Symbol            // f.x for parameters and fields
	own     map[string]map[string]*Symbol // the indices of each function, type and file
	reads   []use
	links   map[*Symbol][]*Symbol         // indices that match by name
	letters map[string]map[string]*Symbol // what the index blocks of each file declare
	modules map[string]*Symbol            // the files
	lengths map[syntax.Pos]bool           // the i of every x.i
}

// use says that a function uses something of this type from another function, type or file.
type use struct{ owner, from, typ string }

func newTable(files []*syntax.File) *table {
	t := &table{files, compile.Check(files), map[syntax.Pos]site{}, map[string]*Symbol{}, map[string]*Symbol{},
		map[string]map[string]*Symbol{}, nil, map[*Symbol][]*Symbol{}, map[string]map[string]*Symbol{}, map[string]*Symbol{}, map[syntax.Pos]bool{}}
	key := t.report.Homes.Key
	declare := func(kind, member string, n syntax.Name, params []syntax.Param) {
		t.globals[key(n)] = t.define(n, kind, n.File, "")
		for _, p := range params {
			typ := t.report.Types[p.Pos]
			if typ == "" && p.Type != nil {
				typ = p.Type.String()
			}
			t.members[key(n)+"."+p.ID] = t.define(p.Name, member, key(n), typ)
		}
	}
	tags := map[string]*Symbol{}
	for _, f := range files {
		t.modules[f.Path] = &Symbol{Name: syntax.Module(f.Path), Kind: "file", Def: syntax.Pos{File: f.Path, Line: 1}}
		t.letters[f.Path] = map[string]*Symbol{}
		for _, x := range f.Indices {
			t.letters[f.Path][x.ID] = t.define(x.Name, "index", f.Path, x.Tag.ID)
			if _, seen := t.sites[x.Tag.Pos]; x.Tag.ID == "" || seen {
				continue
			}
			if s := tags[x.Tag.ID]; s != nil {
				t.mention(x.Tag.Pos, site{Symbol: s})
			} else {
				tags[x.Tag.ID] = t.define(x.Tag, "tag", "", "")
			}
		}
		for _, fn := range f.Funcs {
			declare("function", "parameter", fn.Name, fn.Params)
		}
		for _, r := range f.Records {
			declare("type", "field", r.Name, r.Fields)
		}
	}
	for _, f := range files {
		top := walker{t, f.Path, map[string]site{}}
		for _, st := range f.Consts {
			top.statement(st)
		}
		types := []*syntax.Type{}
		for _, r := range f.Records {
			for _, p := range r.Fields {
				types = append(types, p.Type)
			}
		}
		for _, fn := range f.Funcs {
			types = append(types, fn.Types()...)
		}
		for _, typ := range types {
			for i := 0; typ != nil && i < len(typ.Slots); i++ {
				if size := typ.Slots[i].Size; size != nil {
					top.expr(size)
				}
			}
		}
		for _, fn := range f.Funcs {
			w := walker{t, key(fn.Name), maps.Clone(top.vars)}
			for _, p := range fn.Params {
				w.vars[p.ID] = t.sites[p.Pos]
			}
			for _, typ := range fn.Types() {
				w.mention(typ.Of.Pos, w.vars[typ.Of.ID])
			}
			w.block(fn.Body)
			for _, c := range fn.Claims {
				w.expr(c)
			}
		}
		t.indices(f)
	}
	t.link()
	// A declaration leads to every use of its letter in the file, but not back.
	for path, declared := range t.letters {
		for _, s := range t.sites {
			if x := declared[syntax.Letter(s.Name)]; x != nil && s.Kind == "index" && s.Def.File == path && s.Symbol != x && !slices.Contains(t.links[x], s.Symbol) {
				t.links[x] = append(t.links[x], s.Symbol)
			}
		}
	}
	return t
}

// link connects the indices that match by name. An index can pass through a
// function that never writes it, so each link can lead to more.
func (t *table) link() {
	for changed := true; changed; {
		changed = false
		for _, r := range t.reads {
			for _, name := range indexNames(r.typ) {
				a, b := t.own[r.owner][name], t.own[r.from][name]
				if b == nil || a == b || slices.Contains(t.links[a], b) {
					continue
				}
				if a == nil {
					a = &Symbol{Name: name, Kind: "index", Owner: r.owner}
					t.own[r.owner][name] = a
				}
				t.links[a], t.links[b] = append(t.links[a], b), append(t.links[b], a)
				changed = true
			}
		}
	}
}

// indexNames lists the words of a type or signature.
func indexNames(typ string) []string {
	return strings.FieldsFunc(bare(typ), func(c rune) bool { return strings.ContainsRune("[]() ,:&.→", c) })
}

var aside = regexp.MustCompile(`<[^ \]]+|&[^ .,)&]+\.`)

// bare drops the lengths in [j<3 d] and the array in &x.i from a type.
func bare(typ string) string {
	return aside.ReplaceAllStringFunc(typ, func(s string) string { return strings.Trim(s[:1], "<") })
}

// same lists the symbols that must share a name with s. Reading w.k needs the
// index names of the type of w, and a call without an index list those of the function.
func (t *table) same(s *Symbol) []*Symbol {
	out := []*Symbol{s}
	for i := 0; i < len(out); i++ {
		for _, x := range t.links[out[i]] {
			if !slices.Contains(out, x) {
				out = append(out, x)
			}
		}
	}
	return out
}

func (t *table) define(n syntax.Name, kind, owner, typ string) *Symbol {
	s := &Symbol{Name: n.ID, Kind: kind, Owner: owner, Def: n.Pos}
	t.mention(n.Pos, site{s, typ})
	return s
}

func (t *table) mention(at syntax.Pos, s site) {
	if s.Symbol != nil {
		t.sites[at] = s
		s.Refs = append(s.Refs, at)
	}
}

// find returns the mention at or just before a zero-based position.
func (t *table) find(path string, line, col int) (syntax.Pos, site, bool) {
	var best syntax.Pos
	for p := range t.sites {
		if p.File == path && p.Line == line+1 && p.Col <= col && col <= p.End && p.Col >= best.Col {
			best = p
		}
	}
	s, ok := t.sites[best]
	return best, s, ok
}

// walker follows the variables of one function.
type walker struct {
	*table
	owner string
	vars  map[string]site
}

func (w walker) block(b *syntax.Block) {
	for _, st := range b.Stmts {
		w.statement(st)
	}
	w.expr(b.Result)
}

func (w walker) statement(st syntax.Stmt) {
	switch st := st.(type) {
	case *syntax.Assign:
		w.expr(st.Value)
		for _, x := range st.Targets {
			w.bind(x)
		}
	case *syntax.Assert:
		w.expr(st.Cond)
	}
}

func (w walker) bind(n syntax.Name) {
	kind := "local"
	if w.owner == n.File {
		kind = "constant"
	}
	w.define(n, kind, w.owner, w.report.Types[n.Pos])
	w.vars[n.ID] = w.sites[n.Pos]
}

func (w walker) inner() walker {
	return walker{w.table, w.owner, maps.Clone(w.vars)}
}

func (w walker) expr(e syntax.Expr) {
	switch e := e.(type) {
	case *syntax.Name:
		// Other names are coordinates, which indices finds.
		s := w.vars[e.ID]
		if s.Symbol != nil && s.Kind == "constant" {
			w.reads = append(w.reads, use{w.owner, s.Owner, w.sites[s.Def].Type})
		}
		w.mention(e.Pos, site{s.Symbol, w.report.Exprs[e]})
	case *syntax.For:
		w.parts(e)
		w.inner().block(e.Body)
	case *syntax.Loop:
		w.parts(e)
		in := w.inner()
		for _, n := range e.Vars {
			in.bind(n)
		}
		in.block(e.Body)
	case *syntax.Field:
		w.parts(e)
		typ := w.report.Exprs[e.X]
		if n, ok := e.X.(*syntax.Name); ok && typ == "" { // after an error
			typ = w.vars[n.ID].Type
		}
		if s := w.field(e.File, typ, e.Name); s != nil {
			w.mention(e.Pos, site{s, w.report.Exprs[e]})
			w.reads = append(w.reads, use{w.owner, s.Owner, w.sites[s.Def].Type})
		} else {
			w.lengths[e.Pos] = slices.Contains(indexNames(typ), e.Name)
		}
	case *syntax.Call:
		// A list names the indices of the parameters, and → those of the result. Other names have to match.
		fn := w.report.Homes.Key(e.Fn)
		shown, _, _ := strings.Cut(w.report.Shown[fn], " where ")
		params, result, _ := strings.Cut(shown, ") → ")
		listed := indexNames(params)
		var shared []string
		call, inferred := w.report.Calls[e]
		if inferred {
			shared = call.Kept
		} else if e.In == nil {
			shared = slices.Clone(listed)
		}
		if e.Out == nil {
			shared = append(shared, slices.DeleteFunc(indexNames(result), func(n string) bool { return slices.Contains(listed, n) })...)
		}
		w.reads = append(w.reads, use{w.owner, fn, strings.Join(shared, " ")})
		if s := w.globals[fn]; s != nil {
			typ := w.report.Exprs[e]
			if inferred {
				typ = call.List + " → " + typ
			}
			w.mention(e.Fn.Pos, site{s, typ})
		}
		if s := w.members[fn+"."+e.Wrt.ID]; s != nil {
			w.mention(e.Wrt.Pos, site{s, ""})
		}
		for _, n := range e.Fields {
			if s := w.members[fn+"."+n.ID]; s != nil {
				w.mention(n.Pos, site{s, ""})
				w.reads = append(w.reads, use{w.owner, s.Owner, w.sites[s.Def].Type})
			}
		}
		w.parts(e)
	default:
		w.parts(e)
	}
}

func (w walker) parts(e syntax.Expr) {
	for _, x := range syntax.Parts(e) {
		w.expr(x)
	}
}

// record is the element type of [b p]Weights.
func record(typ string) string { return typ[strings.LastIndex(typ, "]")+1:] }

// field finds a field from the type of its record in a file. Without one, the name must be unique.
func (t *table) field(file, typ, name string) *Symbol {
	if typ != "" {
		return t.members[t.report.Homes.Key(syntax.Name{Pos: syntax.Pos{File: file}, ID: record(typ)})+"."+name]
	}
	var found *Symbol
	for _, s := range t.members {
		if s.Kind == "field" && s.Name == name {
			if found != nil {
				return nil
			}
			found = s
		}
	}
	return found
}

// reserved names mean the same everywhere.
var reserved = slices.Concat(syntax.Keywords, syntax.Reductions, compile.Builtins, []string{"float", "int", "bool", "inf", "pi", "true", "false", "grad", "value_and_grad"})

// indices takes the names that are left over. In a definition, a name always means the same index.
func (t *table) indices(f *syntax.File) {
	toks := f.Tokens
	shared := map[string]*Symbol{}
	t.own[f.Path] = shared
	parsed := map[int]bool{} // the lines where definitions start
	for _, st := range f.Consts {
		parsed[st.At().Line] = true
	}
	for _, r := range f.Records {
		parsed[r.Line] = true
	}
	for _, fn := range f.Funcs {
		parsed[fn.Line] = true
	}
	var own map[string]*Symbol
	owner, skip := f.Path, false
	for i, tok := range toks {
		if tok.Col == 0 && tok.Kind == "name" {
			skip = !parsed[tok.Line]
			own, owner = shared, f.Path
			at := tok
			if tok.Text == "type" {
				at = toks[i+1]
			}
			if s := t.sites[at.Pos]; s.Symbol != nil && s.Kind != "constant" {
				owner, own = t.key(s.Symbol), maps.Clone(shared)
				t.own[owner] = own
			}
		}
		of := i > 2 && toks[i-3].Text == "&"                                                                  // &x.i
		if skip || i > 0 && toks[i-1].Text == "." && toks[i-1].End == tok.Col && !t.lengths[tok.Pos] && !of { // an unknown field
			continue
		}
		// muon.adam or spiral.Net, unless muon is a variable here
		if _, taken := t.sites[tok.Pos]; !taken && tok.Kind == "name" && toks[i+1].Text == "." && toks[i+2].Kind == "name" {
			last := syntax.Name{Pos: toks[i+2].Pos, ID: tok.Text + "." + toks[i+2].Text}
			if s := t.globals[t.report.Homes.Key(last)]; s != nil {
				t.mention(tok.Pos, site{t.modules[s.Def.File], ""})
				if s.Kind == "type" { // the walker found the functions
					t.sites[last.Pos] = site{s, ""}
					s.Refs = append(s.Refs, last.Pos)
				}
			}
			continue
		}
		for _, n := range spread(tok) {
			if _, taken := t.sites[n.Pos]; taken || slices.Contains(reserved, n.ID) {
				continue
			}
			if s := t.globals[t.report.Homes.Key(n)]; s != nil && s.Kind == "type" { // the walker found the functions
				t.mention(n.Pos, site{s, ""})
				continue
			}
			s := own[n.ID]
			if s == nil {
				s = &Symbol{Name: n.ID, Kind: "index", Owner: owner, Def: n.Pos}
				own[n.ID] = s
			}
			x, _ := f.Index(n.ID)
			t.mention(n.Pos, site{s, x.Tag.ID})
		}
	}
}

// spread lists the names in a token. The token *{h c} has two.
func spread(tok syntax.Token) []syntax.Name {
	switch tok.Kind {
	case "name":
		return []syntax.Name{{Pos: tok.Pos, ID: tok.Text}}
	case "contract":
		var out []syntax.Name
		col := tok.End - len([]rune(tok.Text))
		if tok.End-tok.Col > len([]rune(tok.Text))+1 {
			col-- // the closing brace
		}
		for _, id := range strings.SplitAfter(tok.Text, " ") {
			n := len([]rune(id))
			if name := strings.TrimSpace(id); name != "" {
				out = append(out, syntax.Name{Pos: syntax.Pos{File: tok.File, Line: tok.Line, Col: col, End: col + len([]rune(name))}, ID: name})
			}
			col += n
		}
		return out
	}
	return nil
}
