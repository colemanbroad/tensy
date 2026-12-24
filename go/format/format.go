// Package format implements Tensy's canonical formatter and naming linter:
//   - Autoconverts ASCII operators (->, <=, >=, !=) to Unicode (→, ≤, ≥, ≠) by default
//   - Strips trailing whitespace and collapses consecutive blank lines
//   - Aligns '=' on consecutive sibling bindings/assignments at the same indent (rune-accurate)
//   - Aligns ':' on consecutive struct type fields at the same indent (rune-accurate)
//   - Preserves and tidily aligns trailing '#' comments on aligned blocks
//   - Lints naming conventions (lowercase axes/tensors/functions; uppercase Domains/Types)
package format

import (
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"tensy/check"
	"tensy/syntax"
)

// LintWarning reports a style or naming convention issue.
type LintWarning struct {
	Path    string
	Line    int
	Col     int
	Message string
}

func (w LintWarning) String() string {
	return fmt.Sprintf("%s:%d:%d: lint: %s", w.Path, w.Line, w.Col, w.Message)
}

func rlen(s string) int { return utf8.RuneCountInString(s) }

func splitComment(line string) (code, comment string) {
	inStr := false
	for i := 0; i < len(line); i++ {
		if line[i] == '"' && (i == 0 || line[i-1] != '\\') {
			inStr = !inStr
		}
		if !inStr && line[i] == '#' {
			return line[:i], line[i:]
		}
	}
	return line, ""
}

// canonicalizeUnicode rewrites ASCII operators (`->`, `<=`, `>=`, `!=`)
// to their Unicode equivalents (`→`, `≤`, `≥`, `≠`) without touching
// identifiers or string literals.
func canonicalizeUnicode(code string) string {
	rs := []rune(code)
	n := len(rs)
	var b strings.Builder
	b.Grow(len(code))
	inStr := false
	for i := 0; i < n; {
		ch := rs[i]
		if ch == '"' && (i == 0 || rs[i-1] != '\\') {
			inStr = !inStr
			b.WriteRune(ch)
			i++
			continue
		}
		if inStr {
			b.WriteRune(ch)
			i++
			continue
		}
		if i+1 < n {
			two := string(rs[i : i+2])
			switch two {
			case "->":
				b.WriteRune('→')
				i += 2
				continue
			case "<=":
				b.WriteRune('≤')
				i += 2
				continue
			case ">=":
				b.WriteRune('≥')
				i += 2
				continue
			case "!=":
				b.WriteRune('≠')
				i += 2
				continue
			}
		}
		b.WriteRune(ch)
		i++
	}
	return b.String()
}

// canonicalizeASCII rewrites Unicode math operators back to ASCII (`--ascii` mode).
func canonicalizeASCII(code string) string {
	repls := []struct{ old, repl string }{
		{"≤", "<="},
		{"≥", ">="},
		{"≠", "!="},
		{"→", "->"},
		{"∧", "and"},
		{"∨", "or"},
		{"¬", "not"},
		{"Σ", "sum"},
	}
	for _, r := range repls {
		if strings.Contains(code, r.old) {
			code = strings.ReplaceAll(code, r.old, r.repl)
		}
	}
	return code
}

func leadingSpaces(s string) int {
	n := 0
	for i := 0; i < len(s); i++ {
		if s[i] == ' ' {
			n++
		} else if s[i] == '\t' {
			n += 4
		} else {
			break
		}
	}
	return n
}

func expandLeadingTabs(s string) string {
	i := 0
	var b strings.Builder
	for i < len(s) && (s[i] == ' ' || s[i] == '\t') {
		if s[i] == '\t' {
			b.WriteString("    ")
		} else {
			b.WriteByte(' ')
		}
		i++
	}
	b.WriteString(s[i:])
	return b.String()
}

// topLevelOp finds the byte offset of a single top-level operator (`=` or `:`)
// outside parentheses/brackets/braces, returning -1 if absent or multiple.
func topLevelOp(code string, op byte) int {
	trimmed := strings.TrimSpace(code)
	if trimmed == "" || strings.HasPrefix(trimmed, "assert ") || strings.HasPrefix(trimmed, "type ") || strings.HasPrefix(trimmed, "for ") || strings.HasPrefix(trimmed, "scan ") {
		return -1
	}
	depth := 0
	found := -1
	for i := 0; i < len(code); i++ {
		ch := code[i]
		switch ch {
		case '(', '[', '{':
			depth++
		case ')', ']', '}':
			if depth > 0 {
				depth--
			}
		default:
			if depth != 0 || ch != op {
				continue
			}
			// Skip ==, !=, <=, >=, :=, ..= for '='
			if op == '=' {
				prev := byte(0)
				if i > 0 {
					prev = code[i-1]
				}
				next := byte(0)
				if i+1 < len(code) {
					next = code[i+1]
				}
				if prev == '=' || prev == '!' || prev == '<' || prev == '>' || prev == ':' || prev == '.' || next == '=' {
					continue
				}
			}
			// Skip := for ':'
			if op == ':' {
				next := byte(0)
				if i+1 < len(code) {
					next = code[i+1]
				}
				if next == '=' {
					continue
				}
			}
			if found >= 0 {
				return -1
			}
			found = i
		}
	}
	return found
}

func isInsideTypeBlock(lines []string, idx int) bool {
	ind := leadingSpaces(lines[idx])
	if ind == 0 {
		return false
	}
	for k := idx - 1; k >= 0; k-- {
		tr := strings.TrimSpace(lines[k])
		if tr == "" || strings.HasPrefix(tr, "#") {
			continue
		}
		ki := leadingSpaces(lines[k])
		if ki < ind {
			return strings.HasPrefix(tr, "type ")
		}
	}
	return false
}

func alignGroup(lines []string, indices []int, op byte) {
	if len(indices) < 2 {
		return
	}
	type part struct {
		idx     int
		lhs     string
		rhs     string
		comment string
	}
	parts := make([]part, 0, len(indices))
	maxLHS := 0
	for _, idx := range indices {
		code, com := splitComment(lines[idx])
		pos := topLevelOp(code, op)
		if pos < 0 {
			return
		}
		lhs := strings.TrimRight(code[:pos], " ")
		rhs := strings.TrimSpace(code[pos+1:])
		if w := rlen(lhs); w > maxLHS {
			maxLHS = w
		}
		parts = append(parts, part{idx: idx, lhs: lhs, rhs: rhs, comment: com})
	}
	// Align op column using visual rune width; align trailing comments if multiple lines have comments.
	comCount := 0
	maxCodeLen := 0
	rebuilt := make([]string, len(parts))
	for i, p := range parts {
		pad := strings.Repeat(" ", maxLHS-rlen(p.lhs))
		c := p.lhs + pad + " " + string(op) + " " + p.rhs
		rebuilt[i] = c
		if p.comment != "" {
			comCount++
			if w := rlen(c); w > maxCodeLen {
				maxCodeLen = w
			}
		}
	}
	for i, p := range parts {
		if p.comment == "" {
			lines[p.idx] = strings.TrimRight(rebuilt[i], " ")
			continue
		}
		if comCount >= 2 {
			gap := maxCodeLen - rlen(rebuilt[i]) + 2
			if gap < 2 {
				gap = 2
			}
			lines[p.idx] = rebuilt[i] + strings.Repeat(" ", gap) + p.comment
		} else {
			lines[p.idx] = rebuilt[i] + "  " + p.comment
		}
	}
}

func simplifySyntax(lines []string) {
	src := strings.Join(lines, "\n")
	if !strings.ContainsAny(src, "|,") {
		return
	}
	edits := syntax.FormatEdits(src)
	// Edit in reverse source order to keep the original rune offsets valid.
	for _, sp := range slices.SortedFunc(maps.Keys(edits), func(a, b syntax.Span) int {
		if a.Line != b.Line {
			return b.Line - a.Line
		}
		return b.Col - a.Col
	}) {
		i := sp.Line - 1
		row := []rune(lines[i])
		name := edits[sp]
		// Keep adjacent tokens separate, especially multiplication (* i)
		// and contraction (*i).
		if name != "" && sp.Col > 0 && (row[sp.Col-1] == '*' || unicode.IsLetter(row[sp.Col-1])) {
			name = " " + name
		}
		if name != "" && sp.EndCol < len(row) && unicode.IsLetter(row[sp.EndCol]) {
			name += " "
		}
		lines[i] = string(row[:sp.Col]) + name + string(row[sp.EndCol:])
	}
}

func formatSource(src string, asciiOnly bool) string {
	raw := strings.ReplaceAll(src, "\r\n", "\n")
	rawLines := strings.Split(raw, "\n")

	// 1. Canonicalize operators, expand leading tabs, strip trailing space, collapse blank runs.
	var lines []string
	for _, ln := range rawLines {
		ln = expandLeadingTabs(strings.TrimRight(ln, " \t"))
		code, com := splitComment(ln)
		if asciiOnly {
			code = canonicalizeASCII(code)
		} else {
			code = canonicalizeUnicode(code)
		}
		if com == "" {
			ln = strings.TrimRight(code, " \t")
		} else if strings.TrimSpace(code) == "" {
			ln = code + com
		} else {
			ln = strings.TrimRight(code, " \t") + "  " + com
		}
		if strings.TrimSpace(ln) == "" && len(lines) > 0 && strings.TrimSpace(lines[len(lines)-1]) == "" {
			continue
		}
		lines = append(lines, ln)
	}
	simplifySyntax(lines)
	for len(lines) > 0 && strings.TrimSpace(lines[0]) == "" {
		lines = lines[1:]
	}
	for len(lines) > 0 && strings.TrimSpace(lines[len(lines)-1]) == "" {
		lines = lines[:len(lines)-1]
	}

	// 2. Align consecutive sibling '=' bindings and consecutive struct ':' fields.
	for i := 0; i < len(lines); {
		code, _ := splitComment(lines[i])
		if strings.TrimSpace(code) == "" {
			i++
			continue
		}
		ind := leadingSpaces(lines[i])
		inType := isInsideTypeBlock(lines, i)
		op := byte('=')
		if inType {
			op = ':'
		}
		if topLevelOp(code, op) < 0 {
			i++
			continue
		}
		// Skip single-line function definitions like `relu(x) = ...` when aligning plain bindings.
		if op == '=' {
			pos := topLevelOp(code, '=')
			lhs := strings.TrimSpace(code[:pos])
			if strings.Contains(lhs, "(") && !strings.HasPrefix(lhs, "|") {
				i++
				continue
			}
		}
		group := []int{i}
		j := i + 1
		for j < len(lines) {
			cj, _ := splitComment(lines[j])
			if strings.TrimSpace(cj) == "" {
				break
			}
			if leadingSpaces(lines[j]) != ind || isInsideTypeBlock(lines, j) != inType {
				break
			}
			pj := topLevelOp(cj, op)
			if pj < 0 {
				break
			}
			if op == '=' {
				lhs := strings.TrimSpace(cj[:pj])
				if strings.Contains(lhs, "(") && !strings.HasPrefix(lhs, "|") {
					break
				}
			}
			group = append(group, j)
			j++
		}
		alignGroup(lines, group, op)
		i = j
	}

	if len(lines) == 0 {
		return ""
	}
	return strings.Join(lines, "\n") + "\n"
}

// Source formats Tensy source canonically with Unicode operators (→, ≤, ≥, ≠) by default.
func Source(src string) string { return formatSource(src, false) }

// SourceASCII formats Tensy source using ASCII operators (->, <=, >=, !=).
func SourceASCII(src string) string { return formatSource(src, true) }

// Lint checks naming conventions on a Tensy source file:
//   - Domains and record types should start with an uppercase letter.
//   - Axes, functions, parameters, and locals should start with a lowercase letter.
func Lint(path, src string) []LintWarning {
	prog, _ := syntax.Parse(src, path)
	var out []LintWarning
	checkLower := func(kind, name string, sp syntax.Span) {
		if name == "" {
			return
		}
		r := []rune(name)[0]
		if unicode.IsUpper(r) {
			out = append(out, LintWarning{
				Path:    path,
				Line:    sp.Line,
				Col:     sp.Col + 1,
				Message: fmt.Sprintf("%s '%s' should start with a lowercase letter", kind, name),
			})
		}
	}
	checkUpper := func(kind, name string, sp syntax.Span) {
		if name == "" {
			return
		}
		r := []rune(name)[0]
		if unicode.IsLower(r) {
			out = append(out, LintWarning{
				Path:    path,
				Line:    sp.Line,
				Col:     sp.Col + 1,
				Message: fmt.Sprintf("%s '%s' should start with an uppercase letter", kind, name),
			})
		}
	}
	for _, st := range prog.Stmts {
		switch s := st.(type) {
		case *syntax.DomainDecl:
			for _, ax := range s.Names {
				checkLower("index", ax, s.Span)
			}
			if id, ok := s.Domain.(*syntax.Name); ok {
				checkUpper("domain", id.ID, s.Span)
			}
		case *syntax.TypeDef:
			checkUpper("type", s.Name, s.Span)
			for _, f := range s.Fields {
				for _, fn := range f.Names {
					checkLower("field", fn, f.Span)
				}
			}
		case *syntax.FuncDef:
			checkLower("function", s.Name, s.Span)
			for _, p := range s.Params {
				checkLower("parameter", p.Name, p.Span)
			}
			for _, bs := range s.Body {
				if as, ok := bs.(*syntax.AssignStmt); ok {
					if id, ok := as.Target.(*syntax.Name); ok {
						checkLower("local", id.ID, as.Span)
					} else if ix, ok := as.Target.(*syntax.IndexExpr); ok {
						if id, ok := ix.Tensor.(*syntax.Name); ok {
							checkLower("local", id.ID, as.Span)
						}
					}
				}
			}
		case *syntax.AliasDef:
			if s.TargetExpr != nil {
				checkLower("alias", s.Name, s.Span)
			}
		}
	}
	_ = check.Analyze
	return out
}
