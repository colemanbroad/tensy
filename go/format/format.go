// Package format lays out Tensy source and checks naming conventions.
// It only changes spelling and spacing, so the tokens stay the same.
package format

import (
	"fmt"
	"slices"
	"strings"
	"unicode"

	"tensy/syntax"
)

var symbols = map[string]string{"->": "→", "<=": "≤", ">=": "≥", "!=": "≠"}

// row is one source line split into code and comment.
type row struct {
	code    string
	comment string
	indent  int
	split   int    // where = or : splits the code, or -1
	op      string // = in bodies and : in types
	bare    bool   // an index without a tag, which has no :
}

func width(s string) int { return len([]rune(s)) }

// Source formats a file. Source that cannot be split into tokens is returned as it is.
func Source(src string, ascii bool) string {
	lines := strings.Split(strings.ReplaceAll(strings.ReplaceAll(src, "\r\n", "\n"), "\t", "    "), "\n")
	tokens, comments, err := syntax.Lex("", strings.Join(lines, "\n"))
	if err != nil {
		return src
	}
	byLine := map[int][]syntax.Token{}
	for _, t := range append(tokens, comments...) {
		byLine[t.Line] = append(byLine[t.Line], t)
	}
	var rows []*row
	fields := false
	for i, text := range lines {
		r := parse([]rune(strings.TrimRight(text, " ")), byLine[i+1], ascii, &fields)
		if blank := r.code == "" && r.comment == ""; !blank || len(rows) > 0 && *rows[len(rows)-1] != *r {
			rows = append(rows, r)
		}
	}
	for i := 0; i < len(rows); {
		j := i + 1
		for rows[i].split >= 0 && j < len(rows) && rows[j].split >= 0 && rows[j].indent == rows[i].indent && rows[j].op == rows[i].op {
			j++
		}
		align(rows[i:j])
		i = j
	}
	var out strings.Builder
	for _, r := range rows {
		out.WriteString(r.code + r.comment + "\n")
	}
	return strings.TrimLeft(strings.TrimRight(out.String(), "\n")+"\n", "\n")
}

func parse(text []rune, tokens []syntax.Token, ascii bool, fields *bool) *row {
	r := &row{split: -1, op: "="}
	depth, first, found, call, end := 0, "", 0, false, 0
	for _, t := range tokens {
		if t.Kind == "comment" {
			r.comment = string(text[t.Col:])
			if first == "" {
				r.code = string(text[:t.Col])
			} else {
				r.comment = "  " + r.comment
			}
		}
		if t.Kind != "name" && t.Kind != "num" && t.Kind != "op" && t.Kind != "contract" {
			continue
		}
		if first == "" {
			first, r.indent = t.Text, t.Col
			if r.indent == 0 {
				*fields = first == "type" || first == "index"
			}
			if *fields {
				r.op = ":"
			}
		}
		r.code += string(text[end:t.Col])
		end = t.End
		spelled := string(text[t.Col:t.End])
		if t.Kind == "op" {
			switch t.Text {
			case "(", "[", "{":
				call = call || t.Text == "(" && depth == 0 && found == 0
				depth++
			case ")", "]", "}":
				depth--
			case r.op:
				if depth == 0 {
					found++
					r.split = width(r.code)
				}
			}
			if s := symbols[t.Text]; s != "" {
				if spelled = s; ascii {
					spelled = t.Text
				}
			}
		}
		r.code += spelled
	}
	if *fields && found == 0 && r.indent > 0 && first != "" {
		r.split, r.bare = width(r.code), true
	}
	if found != 1 && !r.bare || call || slices.Contains([]string{"assert", "type", "index", "for", "fold", "scan"}, first) {
		r.split = -1
	}
	return r
}

// align puts the = or : of neighbouring lines, and their comments, in one column.
func align(rows []*row) {
	if len(rows) < 2 {
		return
	}
	left, long, comments := 0, 0, 0
	for _, r := range rows {
		left = max(left, width(strings.TrimRight(string([]rune(r.code)[:r.split]), " ")))
	}
	for _, r := range rows {
		if code := []rune(r.code); r.bare {
			r.code = strings.TrimRight(r.code, " ")
		} else {
			name, value := strings.TrimRight(string(code[:r.split]), " "), strings.TrimSpace(string(code[r.split+1:]))
			r.code = strings.TrimRight(name+strings.Repeat(" ", left-width(name))+" "+r.op+" "+value, " ")
		}
		if r.comment != "" {
			comments++
			long = max(long, width(r.code))
		}
	}
	for _, r := range rows {
		if comments > 1 && r.comment != "" {
			r.code += strings.Repeat(" ", long-width(r.code))
		}
	}
}

// Lint reports names that break the convention: types start with a capital, all others do not.
func Lint(f *syntax.File) []string {
	var out []string
	check := func(kind string, n syntax.Name, upper bool) {
		if first := []rune(n.ID)[0]; unicode.IsUpper(first) != upper {
			style := "a lowercase"
			if upper {
				style = "an uppercase"
			}
			out = append(out, fmt.Sprintf("%s: %s '%s' should start with %s letter", n.Pos, kind, n.ID, style))
		}
	}
	params := func(kind string, ps []syntax.Param) {
		for _, p := range ps {
			check(kind, p.Name, false)
			if p.Type != nil {
				for _, s := range p.Type.Slots {
					check("index", syntax.Name{Pos: p.Type.Pos, ID: s.Name}, false)
				}
			}
		}
	}
	assigned := func(body []syntax.Stmt) {
		for _, st := range body {
			if a, ok := st.(*syntax.Assign); ok {
				for _, t := range a.Targets {
					check("local", t, false)
				}
			}
		}
	}
	assigned(f.Consts)
	for _, x := range f.Indices {
		check("index", x.Name, false)
		if x.Tag.ID != "" {
			check("tag", x.Tag, true)
		}
	}
	for _, r := range f.Records {
		check("type", r.Name, true)
		params("field", r.Fields)
	}
	for _, fn := range f.Funcs {
		check("function", fn.Name, false)
		params("parameter", fn.Params)
		assigned(fn.Body.Stmts)
	}
	return out
}
