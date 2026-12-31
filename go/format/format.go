// Package format lays out Tensy source and checks its style.
// It only changes spelling and spacing, except that it writes f(x[i]int) for f(x : [i]int), and that Shorten drops limits.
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
	split   int      // where = or : splits the code, or -1
	op      string   // = in bodies and : in types
	bare    bool     // an index without a tag, which has no :
	cells   []string // the items if the line is a row of an array, such as [1, 2],
	after   string   // what follows such a row
}

func width(s string) int { return len([]rune(s)) }

// Source formats a file. Source that cannot be split into tokens is returned as it is.
func Source(src string, ascii bool) string {
	lines := strings.Split(strings.ReplaceAll(strings.ReplaceAll(src, "\r\n", "\n"), "\t", "    "), "\n")
	tokens, comments, err := syntax.Lex("", strings.Join(lines, "\n"))
	if err != nil {
		return src
	}
	if found := colons(tokens); len(found) > 0 {
		for _, t := range slices.Backward(found) {
			line := []rune(lines[t.Line-1])
			lines[t.Line-1] = strings.TrimRight(string(line[:t.Col]), " ") + strings.TrimLeft(string(line[t.End:]), " ")
		}
		return Source(strings.Join(lines, "\n"), ascii)
	}
	byLine := map[int][]syntax.Token{}
	for _, t := range append(tokens, comments...) {
		byLine[t.Line] = append(byLine[t.Line], t)
	}
	var rows []*row
	fields := false
	inner, sizes := inArrays(tokens), sizes(tokens)
	for i, text := range lines {
		r := parse([]rune(strings.TrimRight(text, " ")), byLine[i+1], ascii, &fields, sizes)
		if inner[i+1] {
			r.cells, r.after = cells(r.code)
		}
		blank := func(r *row) bool { return r.code == "" && r.comment == "" }
		if !blank(r) || len(rows) > 0 && !blank(rows[len(rows)-1]) {
			rows = append(rows, r)
		}
	}
	for i := 0; i < len(rows); {
		j := i + 1
		for rows[i].split >= 0 && j < len(rows) && rows[j].split >= 0 && rows[j].indent == rows[i].indent && rows[j].op == rows[i].op {
			j++
		}
		align(rows[i:j])
		for len(rows[i].cells) > 0 && j < len(rows) && len(rows[j].cells) == len(rows[i].cells) && rows[j].indent == rows[i].indent {
			j++
		}
		columns(rows[i:j])
		i = j
	}
	var out strings.Builder
	for _, r := range rows {
		out.WriteString(r.code + r.comment + "\n")
	}
	return strings.TrimLeft(strings.TrimRight(out.String(), "\n")+"\n", "\n")
}

func parse(text []rune, tokens []syntax.Token, ascii bool, fields *bool, sizes map[syntax.Pos]bool) *row {
	r := &row{split: -1, op: "="}
	depth, first, found, call, end := 0, "", 0, false, 0
	var loops []int // the depth of each loop header that is still open
	tight := false  // one space comes next
	for i, t := range tokens {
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
		inside := len(loops) > 0 && loops[len(loops)-1] == depth && t.Kind == "op"
		if inside && t.Text == ":" {
			r.code = strings.TrimRight(r.code, " ")
			loops = loops[:len(loops)-1]
		} else if inside && t.Text == "<" || tight {
			r.code = strings.TrimRight(r.code, " ") + " "
		} else if sizes[t.Pos] || i > 0 && sizes[tokens[i-1].Pos] || i > 1 && sizes[tokens[i-2].Pos] && (t.Text == ")" || t.Text == "]") {
			r.code = strings.TrimRight(r.code, " ")
		}
		tight = inside && (t.Text == ":" || t.Text == "<")
		if t.Kind == "name" && slices.Contains([]string{"for", "fold", "scan"}, t.Text) {
			loops = append(loops, depth)
		}
		end = t.End
		spelled := string(text[t.Col:t.End])
		if t.Kind == "op" {
			switch t.Text {
			case "(", "[", "{":
				call = call || t.Text == "(" && depth == 0 && found == 0
				depth++
			case ")", "]", "}":
				depth--
				for len(loops) > 0 && loops[len(loops)-1] > depth {
					loops = loops[:len(loops)-1]
				}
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
	if found != 1 && !r.bare || call || slices.Contains([]string{"assert", "type", "index", "for", "fold", "scan", "["}, first) {
		r.split = -1
	}
	return r
}

// colons finds each : in a signature that the indices of a parameter can do without, as in f(x : [i j]int).
func colons(tokens []syntax.Token) (out []syntax.Token) {
	depth, inside := 0, false // whether the open parentheses belong to a signature
	for i, t := range tokens[:max(0, len(tokens)-1)] {
		next := tokens[i+1].Text
		if depth == 0 && t.Col == 0 {
			inside = t.Kind == "name" && next == "("
		}
		if inside && depth == 1 && t.Text == ":" && next == "[" {
			end := i + 1 + slices.IndexFunc(tokens[i+1:], func(t syntax.Token) bool { return t.Text == "]" })
			if end > i && end+1 < len(tokens) && (tokens[end+1].Kind == "name" || tokens[end+1].Text == "&") {
				out = append(out, t)
			}
		}
		switch {
		case t.Kind != "op":
		case strings.Contains("([{", t.Text):
			depth++
		case strings.Contains(")]}", t.Text):
			depth--
		}
	}
	return out
}

// sizes finds the < of lengths as in [j<3 d] and x{e → (h<4 w)}, which have no spaces around them.
func sizes(tokens []syntax.Token) map[syntax.Pos]bool {
	out := map[syntax.Pos]bool{}
	plain := func(t syntax.Token) bool {
		return t.Kind == "name" || t.Kind == "num" || slices.Contains([]string{"<", ".", "..."}, t.Text)
	}
	for i, t := range tokens {
		if t.Text != "<" {
			continue
		}
		from, to := i, i
		for from > 0 && (plain(tokens[from]) || tokens[from].Text == ")") {
			if from--; tokens[from+1].Text == ")" {
				from = max(0, from-2) // a group such as (i)
			}
		}
		for plain(tokens[to]) {
			to++
		}
		b1 := tokens[from].Text == "["
		b2 := tokens[from].Text == "(" && from > 0 && tokens[from-1].Text == "->" && tokens[to].Text == ")"
		out[t.Pos] = (b1 && tokens[to].Text == "]") || b2
	}
	return out
}

// inArrays finds the lines that start inside an array such as [i d: …].
func inArrays(tokens []syntax.Token) map[int]bool {
	out := map[int]bool{}
	var open []bool // for each bracket, whether it belongs to an array
	line := 0
	for i, t := range tokens {
		if t.Line != line && len(open) > 0 && open[len(open)-1] {
			out[t.Line] = true
		}
		line = t.Line
		if t.Kind != "op" {
			continue
		}
		switch t.Text {
		case "(", "{":
			open = append(open, false)
		case "[":
			j := i + 1
			for tokens[j].Kind == "name" {
				j++
			}
			row := len(open) > 0 && open[len(open)-1] && (tokens[i-1].Text == ":" || tokens[i-1].Text == "," || tokens[i-1].Text == "[")
			open = append(open, row || j > i+1 && tokens[j].Text == ":")
		case ")", "]", "}":
			open = open[:max(0, len(open)-1)]
		}
	}
	return out
}

// cells splits a line such as [1, f(x, y)], into its items and what follows the row.
func cells(code string) (items []string, after string) {
	text := strings.TrimSpace(code)
	depth, from := 0, 1
	for i, c := range text {
		switch {
		case strings.ContainsRune("([{", c):
			depth++
		case strings.ContainsRune(")]}", c):
			depth--
		}
		if c == ',' && depth == 1 || depth == 0 {
			if item := strings.TrimSpace(text[min(from, i):i]); item != "" {
				items = append(items, item)
			}
			from = i + 1
		}
		if depth == 0 {
			break
		}
	}
	nested := slices.ContainsFunc(items, func(s string) bool { return s[0] == '[' })
	if nested || !strings.HasPrefix(text, "[") || strings.Trim(text[from:], "], ") != "" {
		return nil, ""
	}
	return items, strings.ReplaceAll(text[from:], " ", "")
}

// columns lines up the items of neighbouring rows of an array.
func columns(rows []*row) {
	if len(rows) < 2 || len(rows[0].cells) == 0 {
		return
	}
	for k := range rows[0].cells {
		wide := 0
		for _, r := range rows {
			wide = max(wide, width(r.cells[k]))
		}
		for _, r := range rows {
			r.cells[k] = strings.Repeat(" ", wide-width(r.cells[k])) + r.cells[k]
		}
	}
	for _, r := range rows {
		r.code = strings.Repeat(" ", r.indent) + "[" + strings.Join(r.cells, ", ") + "]" + r.after
	}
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

// Shorten leaves out the limits of loops that are spare, so `for h < x.h, w < x.w:` becomes `for h w:`.
// It skips headers that go over several lines.
func Shorten(f *syntax.File, src string, spare map[syntax.Pos]bool) string {
	lines := strings.Split(src, "\n")
	headers := syntax.Headers(f.Tokens)
	slices.Reverse(headers) // from the end, so that the columns before stay right
	for _, items := range headers {
		line := []rune(lines[items[0].Name.Line-1])
		text, end, before, changed := "", 0, false, false // whether the index before has a limit
		for i, x := range items {
			limit := ""
			end = x.Name.End
			if n := len(x.Limit); n > 0 {
				end = x.Limit[n-1].End
				if x.Limit[n-1].Line != items[0].Name.Line {
					changed = false
					break
				}
				if limit = string(line[x.Name.End:end]); idle(x, spare) {
					limit, changed = "", true
				}
			}
			if i > 0 && (before || limit != "") {
				text += ","
			}
			if i > 0 {
				text += " "
			}
			text, before = text+x.Name.Text+limit, limit != ""
		}
		if changed {
			lines[items[0].Name.Line-1] = string(line[:items[0].Name.Col]) + text + string(line[end:])
		}
	}
	return strings.Join(lines, "\n")
}

// idle tells whether the limit of an index is spare.
func idle(x syntax.Bound, spare map[syntax.Pos]bool) bool {
	return slices.ContainsFunc(x.Limit, func(t syntax.Token) bool { return spare[t.Pos] })
}

// Lint reports limits that are spare, and names that break the convention: types start with a capital, all others do not.
func Lint(f *syntax.File, spare map[syntax.Pos]bool) []string {
	var out []string
	for _, x := range slices.Concat(syntax.Headers(f.Tokens)...) {
		if idle(x, spare) {
			out = append(out, fmt.Sprintf("%s: the length of '%s' is clear without this limit. Leave it out, as `tensy fmt --fix` does", x.Limit[0].Pos, x.Name.Text))
		}
	}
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
