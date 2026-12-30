package lsp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"tensy/compile"
	"tensy/examples"
	"tensy/syntax"
)

type object = map[string]any

type message struct {
	ID     *json.RawMessage
	Method string
	Params struct {
		TextDocument   struct{ URI, Text string }
		ContentChanges []struct{ Text string }
		Position       struct{ Line, Character int }
		Context        struct {
			IncludeDeclaration bool
			TriggerCharacter   string
		}
		NewName string
	}
}

// folder is a set of files that are checked together. known keeps what
// completion needs while the text is broken.
type folder struct {
	*table
	stale bool
	known map[string][]entry // by function, type or file
	shown map[string]string  // signatures
}

type entry struct{ name, kind, typ string }

type server struct {
	out     io.Writer
	texts   map[string]string // open files by path
	folders map[string]*folder
}

// Serve speaks the Language Server Protocol until the editor leaves.
// Its columns count UTF-16 units and ours count runes, which agree for the letters that names use.
func Serve(in io.Reader, out io.Writer) error {
	s := &server{out, map[string]string{}, map[string]*folder{}}
	inbox := make(chan message, 64)
	var failed error
	go func() {
		defer close(inbox)
		for r := bufio.NewReader(in); ; {
			m, err := read(r)
			if err != nil {
				if err != io.EOF {
					failed = err
				}
				return
			}
			inbox <- m
		}
	}()
	for {
		var m message
		open := true
		select {
		case m, open = <-inbox:
		case <-time.After(50 * time.Millisecond): // Check when typing pauses.
			for dir, f := range s.folders {
				if f.stale {
					s.refresh(dir)
				}
			}
			m, open = <-inbox
		}
		if !open || m.Method == "exit" {
			return failed
		}
		s.handle(m)
	}
}

func read(r *bufio.Reader) (m message, err error) {
	size := 0
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			return m, err
		}
		if line = strings.TrimSpace(line); line == "" {
			break
		}
		if k, v, _ := strings.Cut(line, ":"); strings.EqualFold(k, "Content-Length") {
			if size, err = strconv.Atoi(strings.TrimSpace(v)); err != nil {
				return m, err
			}
		}
	}
	body := make([]byte, size)
	if _, err = io.ReadFull(r, body); err != nil {
		return m, err
	}
	return m, json.Unmarshal(body, &m)
}

func (s *server) send(m object) {
	m["jsonrpc"] = "2.0"
	body, err := json.Marshal(m)
	if err != nil {
		panic(err)
	}
	fmt.Fprintf(s.out, "Content-Length: %d\r\n\r\n%s", len(body), body)
}

func pathOf(uri string) string {
	if u, err := url.Parse(uri); err == nil && u.Scheme == "file" {
		return u.Path
	}
	return uri
}

func uriOf(path string) string {
	if filepath.IsAbs(path) {
		return (&url.URL{Scheme: "file", Path: path}).String()
	}
	return path
}

func span(p syntax.Pos) object {
	return object{"start": object{"line": p.Line - 1, "character": p.Col}, "end": object{"line": p.Line - 1, "character": max(p.End, p.Col+1)}}
}

func location(p syntax.Pos) object { return object{"uri": uriOf(p.File), "range": span(p)} }

func (s *server) handle(m message) {
	path := pathOf(m.Params.TextDocument.URI)
	dir := filepath.Dir(path)
	edit := func() {
		if s.folders[dir] == nil {
			s.folders[dir] = &folder{known: map[string][]entry{}, shown: map[string]string{}}
		}
		s.folders[dir].stale = true
	}
	switch m.Method {
	case "textDocument/didOpen":
		s.texts[path] = m.Params.TextDocument.Text
		edit()
	case "textDocument/didChange":
		if n := len(m.Params.ContentChanges); n > 0 {
			s.texts[path] = m.Params.ContentChanges[n-1].Text
			edit()
		}
	case "textDocument/didSave":
		edit()
	case "textDocument/didClose":
		delete(s.texts, path)
		s.send(object{"method": "textDocument/publishDiagnostics", "params": object{"uri": m.Params.TextDocument.URI, "diagnostics": []object{}}})
		edit()
	}
	if m.ID == nil {
		return
	}
	reply := object{"id": m.ID}
	if result, err := s.answer(m, path, dir); err != nil {
		reply["error"] = object{"code": -32602, "message": err.Error()}
	} else {
		reply["result"] = result
	}
	s.send(reply)
}

// refresh checks a folder and reports the errors of its open files.
func (s *server) refresh(dir string) {
	f := s.folders[dir]
	f.stale = false
	defer func() {
		if r := recover(); r != nil {
			fmt.Fprintln(os.Stderr, "tensy lsp: the checker failed:", r)
		}
	}()
	texts := map[string]string{}
	if filepath.IsAbs(dir) {
		paths, _ := filepath.Glob(filepath.Join(dir, "*.tensy"))
		for _, p := range paths {
			if src, err := os.ReadFile(p); err == nil {
				texts[p] = string(src)
			}
		}
	}
	for p, text := range s.texts {
		if filepath.Dir(p) == dir && !isPlan(p) {
			texts[p] = text
		}
	}
	var files []*syntax.File
	for p, text := range texts {
		files = append(files, syntax.Parse(p, text))
	}
	slices.SortFunc(files, func(a, b *syntax.File) int { return strings.Compare(a.Path, b.Path) })
	f.table = newTable(syntax.Complete(files, os.ReadFile))
	f.remember()
	for p, text := range s.texts {
		if filepath.Dir(p) != dir {
			continue
		}
		errs := f.report.Errors
		if isPlan(p) {
			errs = f.wrong(p, text)
		}
		found := []object{}
		for _, e := range errs {
			if e.File == p {
				msg := e.Msg
				if e.From != nil {
					msg += fmt.Sprintf(" (%s:%d)", filepath.Base(e.From.File), e.From.Line)
				}
				found = append(found, object{"range": span(e.Pos), "severity": 1, "source": "tensy", "message": msg})
			}
		}
		s.send(object{"method": "textDocument/publishDiagnostics", "params": object{"uri": uriOf(p), "diagnostics": found}})
	}
}

// remember updates the names in each definition, keeping older types where new ones are missing.
func (f *folder) remember() {
	now := map[string][]entry{}
	var defs []syntax.Pos
	for at, s := range f.sites {
		if at == s.Def {
			defs = append(defs, at)
		}
	}
	slices.SortFunc(defs, func(a, b syntax.Pos) int { return (a.Line-b.Line)*1000 + a.Col - b.Col })
	for _, at := range defs {
		s := f.sites[at]
		e := entry{s.Name, s.Kind, s.Type}
		if old, ok := lookup(f.known[s.Owner], s.Name); ok && e.typ == "" {
			e.typ = old.typ
		}
		now[s.Owner] = append(now[s.Owner], e)
	}
	for owner, entries := range now {
		f.known[owner] = entries
	}
	for fn, text := range f.report.Shown {
		f.shown[fn] = text
	}
}

// lookup finds the last binding of a name.
func lookup(entries []entry, name string) (entry, bool) {
	for _, e := range slices.Backward(entries) {
		if e.name == name {
			return e, true
		}
	}
	return entry{}, false
}

func (s *server) answer(m message, path, dir string) (any, error) {
	switch m.Method {
	case "initialize":
		return object{"capabilities": object{
			"textDocumentSync":   object{"openClose": true, "change": 1, "save": true},
			"hoverProvider":      true,
			"definitionProvider": true, "referencesProvider": true, "documentHighlightProvider": true, "documentSymbolProvider": true,
			"documentFormattingProvider": true, "inlayHintProvider": true,
			"renameProvider":     object{"prepareProvider": true},
			"completionProvider": object{"triggerCharacters": []string{".", "{", "[", ":", "*", "/"}},
		}}, nil
	}
	f, line, col := s.folders[dir], m.Params.Position.Line, m.Params.Position.Character
	if _, open := s.texts[path]; !open || f == nil {
		return nil, nil
	}
	if m.Method == "textDocument/completion" {
		if isPlan(path) {
			return f.completePlan(s.texts[path], line, col), nil
		}
		if m.Params.Context.TriggerCharacter == "/" {
			return []object{}, nil // a division, and only a path in a plan
		}
		return f.complete(path, strings.Split(s.texts[path], "\n"), line, col), nil
	}
	if f.stale {
		s.refresh(dir)
	}
	if f.table == nil {
		return nil, nil
	}
	if isPlan(path) {
		return f.inPlan(m.Method, path, s.texts[path], line, col, s.source), nil
	}
	switch m.Method {
	case "textDocument/documentSymbol":
		return f.outline(path), nil
	case "textDocument/inlayHint":
		return f.hints(path), nil
	case "textDocument/formatting":
		return reformat(s.texts[path]), nil
	}
	at, sym, ok := f.find(path, line, col)
	if !ok {
		return nil, nil
	}
	switch m.Method {
	case "textDocument/hover":
		return object{"contents": object{"kind": "markdown", "value": f.hover(at, sym, s.source)}, "range": span(at)}, nil
	case "textDocument/definition":
		if sym.Def.File == syntax.Library {
			return nil, nil // it has no file to open
		}
		if x := f.letters[at.File][syntax.Letter(sym.Name)]; x != nil && sym.Kind == "index" {
			return location(x.Def), nil
		}
		return location(sym.Def), nil
	case "textDocument/references", "textDocument/documentHighlight":
		out := []object{}
		refs := sym.Refs
		if sym.Symbol == f.letters[at.File][sym.Name] {
			for _, x := range f.links[sym.Symbol] {
				refs = append(slices.Clone(refs), x.Refs...)
			}
		}
		for _, p := range refs {
			if p.File == syntax.Library {
				continue
			}
			if m.Method == "textDocument/references" && (p != sym.Def || m.Params.Context.IncludeDeclaration) {
				out = append(out, location(p))
			} else if m.Method == "textDocument/documentHighlight" && p.File == path {
				out = append(out, object{"range": span(p), "kind": 1})
			}
		}
		return out, nil
	case "textDocument/prepareRename":
		return object{"range": span(at), "placeholder": sym.Name}, nil
	case "textDocument/rename":
		return f.rename(sym.Symbol, m.Params.NewName, s.source)
	}
	return nil, nil
}

// source is the text of a file as the editor sees it.
func (s *server) source(path string) string {
	if text, ok := s.texts[path]; ok {
		return text
	}
	if path == syntax.Library {
		src, _ := examples.Files.ReadFile(path)
		return string(src)
	}
	src, _ := os.ReadFile(path)
	return string(src)
}

var identifier = regexp.MustCompile(`^\pL[\pL\pN_]*['"]*$`)

// rename changes every mention of a symbol. From an index block, it changes the letter in the whole file.
func (f *folder) rename(s *Symbol, to string, source func(string) string) (any, error) {
	if s.Kind == "file" {
		return nil, fmt.Errorf("rename the file %s itself", filepath.Base(s.Def.File))
	}
	if s.fixed() {
		return nil, fmt.Errorf("'%s' is part of the language", s.Name)
	}
	letter := s == f.letters[s.Def.File][s.Name]
	if !identifier.MatchString(to) || slices.Contains(reserved, to) || letter && to != syntax.Letter(to) {
		return nil, fmt.Errorf("'%s' cannot be a name", to)
	}
	if len(f.report.Errors) > 0 {
		return nil, fmt.Errorf("fix the errors first, or some uses may be missed: %s", f.report.Errors[0])
	}
	shared := func(x *Symbol) bool { return x.Owner == x.Def.File }
	changes := map[string][]object{}
	rows := map[string][]string{}
	for _, file := range f.files {
		rows[file.Path] = strings.Split(strings.ReplaceAll(source(file.Path), "\t", "    "), "\n") // as the lexer does
	}
	var edits []edit
	for _, x := range f.same(s) {
		name := to + strings.TrimPrefix(x.Name, s.Name) // p' follows p
		declared := func(y *Symbol) bool { return y == f.letters[y.Def.File][y.Name] }
		for _, y := range f.sites {
			// Another file can have the same name, unless both are used without a file in front.
			b1 := y.Def.File == x.Def.File || y.near(x.Def.File) || x.near(y.Def.File)
			b2 := y.Owner == x.Owner || b1 && !declared(x) && (shared(y.Symbol) || shared(x))
			if y.Name == name && declared(y.Symbol) == declared(x) && b2 {
				return nil, fmt.Errorf("'%s' is already used at %s", name, y.Def)
			}
		}
		if old := f.tag(x.Def.File, x.Name); x.Kind == "index" && !(letter && x.Def.File == s.Def.File) && old != f.tag(x.Def.File, name) {
			return nil, fmt.Errorf("'%s' and '%s' need the same tag in the index block of %s", x.Name, name, filepath.Base(x.Def.File))
		}
		for _, p := range x.Refs {
			if p.File == syntax.Library {
				return nil, fmt.Errorf("the standard library needs the name '%s'. List the indices of its calls, as in f{%s}(x), to use other names", x.Name, name)
			}
			changes[uriOf(p.File)] = append(changes[uriOf(p.File)], object{"range": span(p), "newText": name})
			edits = append(edits, edit{p, name})
		}
	}
	// Some calls depend on names, so check the result.
	slices.SortFunc(edits, func(a, b edit) int { return b.at.Col - a.at.Col })
	for _, e := range edits {
		row := []rune(rows[e.at.File][e.at.Line-1])
		rows[e.at.File][e.at.Line-1] = string(row[:e.at.Col]) + e.text + string(row[e.at.End:])
	}
	var files []*syntax.File
	for _, file := range f.files {
		files = append(files, syntax.Parse(file.Path, strings.Join(rows[file.Path], "\n")))
	}
	if found := compile.Check(files).Errors; len(found) > 0 {
		return nil, fmt.Errorf("the name '%s' would cause an error: %s", to, found[0])
	}
	return object{"changes": changes}, nil
}

type edit struct {
	at   syntax.Pos
	text string
}

// tag is what a file calls an index, or "".
func (t *table) tag(file, index string) string {
	x := t.letters[file][syntax.Letter(index)]
	if x == nil {
		return ""
	}
	return t.sites[x.Def].Type
}
