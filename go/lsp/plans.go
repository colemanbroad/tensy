package lsp

import (
	"cmp"
	"maps"
	"path/filepath"
	"slices"
	"strings"

	"tensy/compile"
	"tensy/plan"
	"tensy/syntax"
)

// A plan belongs to the programs in its folder. Its paths can start at any of their functions.

func isPlan(path string) bool { return filepath.Ext(path) == ".plan" }

// wrong lists the errors of a plan. The paths of a program are known once it has no errors itself.
func (f *folder) wrong(path, text string) []*syntax.Error {
	p, errs := plan.Parse(path, text)
	programs := slices.ContainsFunc(f.files, func(x *syntax.File) bool { return !syntax.IsLibrary(x.Path) })
	if programs && len(f.report.Errors) == 0 {
		errs = append(errs, f.report.Plan(p)...)
	}
	return errs
}

// leads finds the places that a path leads to, in order.
func (f *folder) leads(path []string) (found []compile.Place) {
	for _, key := range slices.Sorted(maps.Keys(f.report.Places)) {
		if x := f.report.Places[key]; x.Kind != "result" && plan.Match(path, x.Path) {
			found = append(found, x)
		}
	}
	return found
}

// piece is the part of a line at a column that ends at spaces or one of the marks.
func piece(line []rune, col int, marks string) (from, to int) {
	stop := func(c rune) bool { return strings.ContainsRune(marks+" \t", c) }
	for from = min(col, len(line)); from > 0 && !stop(line[from-1]); from-- {
	}
	for to = from; to < len(line) && !stop(line[to]); to++ {
	}
	return from, to
}

// inPlan answers a question about a place in a plan: what it means or where that is defined.
func (f *folder) inPlan(method, path, text string, line, col int, source func(string) string) any {
	rows := strings.Split(text, "\n")
	if line >= len(rows) {
		return nil
	}
	code, _, _ := strings.Cut(rows[line], "#")
	row, colon := []rune(code), plan.Colon(code)
	if colon >= 0 {
		colon = len([]rune(code[:colon]))
	}
	var defs []syntax.Pos
	note := ""
	from, to := piece(row, col, "/[:")
	if colon >= 0 && col > colon {
		from, to = piece(row, col, ":;")
		word := string(row[from:to])
		for _, s := range plan.Settings {
			if s.Key == word {
				note = "`" + strings.TrimSpace(s.Key+" "+s.Args) + "`\n\n" + s.Text
			}
		}
		before := strings.Fields(string(row[colon+1 : from]))
		if fn, err := syntax.Find(f.files, word); err == nil && len(before) > 0 && before[len(before)-1] == "log" {
			defs = append(defs, fn.Pos)
		}
	} else {
		steps := strings.Split(strings.TrimSpace(string(row[:to])), "/")
		var whole []string
		for _, x := range f.leads(steps) {
			if !slices.Contains(defs, x.Def) {
				defs = append(defs, x.Def)
			}
			// A path from main stands for the shorter ones that start inside it.
			key := strings.Join(x.Path, "/")
			whole = slices.DeleteFunc(whole, func(short string) bool { return strings.HasSuffix(key, "/"+short) })
			if !slices.ContainsFunc(whole, func(long string) bool { return strings.HasSuffix(long, "/"+key) }) {
				whole = append(whole, key)
			}
		}
		if n := len(whole); n > 4 {
			whole = append(whole[:4], "…")
		}
		if len(whole) > 0 {
			note = "Leads to\n\n```text\n" + strings.Join(whole, "\n") + "\n```"
		}
	}
	switch method {
	case "textDocument/definition":
		out := []object{}
		for _, at := range defs {
			if at.File != syntax.Library { // it has no file to open
				out = append(out, location(at))
			}
		}
		return out
	case "textDocument/hover":
		var parts []string
		for _, at := range defs[:min(len(defs), 3)] {
			parts = append(parts, f.hover(at, f.sites[at], source))
		}
		if note != "" {
			parts = append(parts, note)
		}
		if len(parts) == 0 {
			return nil
		}
		at := syntax.Pos{File: path, Line: line + 1, Col: from, End: to}
		return object{"contents": object{"kind": "markdown", "value": strings.Join(parts, "\n\n---\n\n")}, "range": span(at)}
	}
	return nil
}

// completePlan offers the next step of a path, or settings after the colon.
func (f *folder) completePlan(text string, line, col int) []object {
	out := []object{}
	rows := strings.Split(text, "\n")
	if line >= len(rows) || f.table == nil {
		return out
	}
	row := []rune(rows[line])
	before := string(row[:min(col, len(row))])
	add := func(name, kind, detail string) {
		if !slices.ContainsFunc(out, func(x object) bool { return x["label"] == name }) {
			out = append(out, object{"label": name, "kind": kinds[kind], "detail": detail, "sortText": map[bool]string{true: "0", false: "1"}[kind == "function"] + name})
		}
	}
	colon := plan.Colon(before)
	switch {
	case strings.Contains(before, "#"):
	case colon < 0 && !strings.Contains(before, "["):
		steps := strings.Split(strings.TrimSpace(before), "/")
		steps = steps[:len(steps)-1]
		for _, key := range slices.Sorted(maps.Keys(f.report.Places)) {
			x := f.report.Places[key]
			switch n := len(x.Path) - 1; {
			case x.Kind == "result":
				if len(steps) == 0 {
					add(x.Path[0], "variable", "result for layout")
				}
			case len(steps) == 0 || n > 0 && plan.Match(steps, x.Path[:n]):
				add(x.Path[n], x.Kind, cmp.Or(f.sites[x.Def].Type, x.Kind))
			}
		}
	case colon >= 0:
		setting := before[colon+1:]
		setting = setting[strings.LastIndex(setting, ";")+1:]
		words := strings.Fields(setting)
		if len(words) > 0 && !strings.HasSuffix(setting, " ") {
			words = words[:len(words)-1] // still being written
		}
		switch strings.Join(words, " ") {
		case "":
			for _, s := range plan.Settings {
				add(s.Key, "keyword", s.Text)
			}
		case "log":
			for _, file := range f.files {
				for _, fn := range file.Funcs {
					if name := fn.In(""); len(fn.Params) == 1 {
						add(name, "function", f.shown[f.report.Homes.Key(fn.Name)])
					}
				}
			}
		case "storage", "accumulate", "compute":
			for _, format := range plan.Formats {
				add(format, "keyword", "")
			}
			if words[0] == "compute" {
				add("tf32", "keyword", "faster products on a GPU, with about three digits")
			}
		}
	}
	return out
}
