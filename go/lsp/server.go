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
		Context        struct{ IncludeDeclaration bool }
		NewName        string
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
		if filepath.Dir(p) == dir {
			texts[p] = text
		}
	}
	var files []*syntax.File
	for p, text := range texts {
		files = append(files, syntax.Parse(p, text))
	}
	slices.SortFunc(files, func(a, b *syntax.File) int { return strings.Compare(a.Path, b.Path) })
	f.table = newTable(syntax.WithLibrary(files))
	f.remember()
	for p := range s.texts {
		if filepath.Dir(p) != dir {
			continue
		}
		found := []object{}
		for _, e := range f.report.Errors {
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
		if at == s.def || at == s.Def {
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
			"documentFormattingProvider": true,
			"renameProvider":             object{"prepareProvider": true},
			"completionProvider":         object{"triggerCharacters": []string{".", "{", "[", ":", "*", "|"}},
		}}, nil
	}
	f, line, col := s.folders[dir], m.Params.Position.Line, m.Params.Position.Character
	if _, open := s.texts[path]; !open || f == nil {
		return nil, nil
	}
	if m.Method == "textDocument/completion" {
		return f.complete(path, strings.Split(s.texts[path], "\n"), line, col), nil
	}
	if f.stale {
		s.refresh(dir)
	}
	if f.table == nil {
		return nil, nil
	}
	switch m.Method {
	case "textDocument/documentSymbol":
		return f.outline(path), nil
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
		if sym.def.Line == 0 {
			sym.def = sym.Def
		}
		if sym.def.File == syntax.Library {
			return nil, nil // it has no file to open
		}
		return location(sym.def), nil
	case "textDocument/references", "textDocument/documentHighlight":
		out := []object{}
		for _, p := range sym.Refs {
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
		return f.rename(sym.Symbol, m.Params.NewName)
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

func (f *folder) rename(s *Symbol, to string) (any, error) {
	if !identifier.MatchString(to) || slices.Contains(reserved, to) {
		return nil, fmt.Errorf("'%s' cannot be a name", to)
	}
	if len(f.report.Errors) > 0 {
		return nil, fmt.Errorf("fix the errors first, or some uses may be missed: %s", f.report.Errors[0])
	}
	shared := func(x *Symbol) bool { return x.Owner == x.Def.File }
	changes := map[string][]object{}
	for _, s := range f.same(s) {
		for _, x := range f.sites {
			if x.Name == to && (x.Owner == s.Owner || shared(x.Symbol) || shared(s)) {
				return nil, fmt.Errorf("'%s' is already used at %s", to, x.Def)
			}
		}
		for _, p := range s.Refs {
			if p.File == syntax.Library {
				return nil, fmt.Errorf("the standard library needs the name '%s'. List the indices of its calls, as in f{%s}(x), to use other names", s.Name, to)
			}
			changes[uriOf(p.File)] = append(changes[uriOf(p.File)], object{"range": span(p), "newText": to})
		}
	}
	return object{"changes": changes}, nil
}
