package syntax

import (
	"fmt"
	"slices"
	"strings"
	"unicode"
)

// Token kinds are name, num, op, contract, line, indent, dedent, comment and end.
type Token struct {
	Pos
	Kind, Text string
	Space      bool // whitespace before it
}

var Keywords = []string{"if", "else", "assert", "type", "index", "for", "fold", "scan", "with", "and", "or", "not"}

var spellings = map[string]string{"≤": "<=", "≥": ">=", "≠": "!=", "→": "->"}

var pairs = []string{"==", "!=", "<=", ">=", "->", "//"}

// Lex splits source into tokens. Comments are kept apart from the rest.
func Lex(path, src string) (tokens, comments []Token, err *Error) {
	indents := []int{0}
	depth := 0
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	for n, text := range lines {
		row := []rune(strings.ReplaceAll(text, "\t", "    "))
		at := func(from, to int) Pos { return Pos{path, n + 1, from, to} }
		i := 0
		for i < len(row) && row[i] == ' ' {
			i++
		}
		if i == len(row) {
			continue
		}
		if row[i] == '#' {
			comments = append(comments, Token{at(i, len(row)), "comment", string(row[i:]), false})
			continue
		}
		if depth > 0 && i == 0 && unicode.IsLetter(row[0]) {
			// A definition starts here, so an earlier bracket was never closed.
			tokens = append(tokens, Token{at(0, 0), "line", "", false})
			depth = 0
		}
		if depth == 0 {
			if i > indents[len(indents)-1] {
				indents = append(indents, i)
				tokens = append(tokens, Token{at(0, i), "indent", "", false})
			}
			for i < indents[len(indents)-1] {
				indents = indents[:len(indents)-1]
				tokens = append(tokens, Token{at(0, i), "dedent", "", false})
			}
			if i != indents[len(indents)-1] {
				return tokens, comments, &Error{Pos: at(0, i), Msg: "this line's indentation matches no enclosing block"}
			}
		}
		for start := i; i < len(row); start = i {
			for i < len(row) && row[i] == ' ' {
				i++
			}
			space := i > start
			start = i
			if i == len(row) {
				break
			}
			add := func(kind string, end int, text string) {
				tokens = append(tokens, Token{at(start, end), kind, text, space})
				i = end
			}
			word := func(j int) int {
				for j < len(row) && (unicode.IsLetter(row[j]) || unicode.IsDigit(row[j]) || row[j] == '_') {
					j++
				}
				for j < len(row) && (row[j] == '\'' || row[j] == '"') {
					j++
				}
				return j
			}
			c := row[i]
			switch {
			case c == '#':
				comments = append(comments, Token{at(i, len(row)), "comment", string(row[i:]), true})
				i = len(row)
			case unicode.IsLetter(c):
				end := word(i)
				add("name", end, string(row[start:end]))
			case unicode.IsDigit(c):
				end := i
				digits := func() {
					for end < len(row) && unicode.IsDigit(row[end]) {
						end++
					}
				}
				digits()
				if end+1 < len(row) && row[end] == '.' && unicode.IsDigit(row[end+1]) {
					end++
					digits()
				}
				if end < len(row) && (row[end] == 'e' || row[end] == 'E') {
					k := end + 1
					if k < len(row) && (row[k] == '+' || row[k] == '-') {
						k++
					}
					if k < len(row) && unicode.IsDigit(row[k]) {
						end = k
						digits()
					}
				}
				add("num", end, string(row[start:end]))
			case c == '*' && space && i+1 < len(row) && unicode.IsLetter(row[i+1]):
				// `x *i y` contracts over i. `x * i` multiplies.
				end := word(i + 1)
				add("contract", end, string(row[start+1:end]))
			case c == '*' && space && i+1 < len(row) && row[i+1] == '{' && slices.Contains(row[i:], '}'):
				end := i + slices.Index(row[i:], '}') + 1
				add("contract", end, string(row[start+2:end-1]))
			case strings.HasPrefix(string(row[i:min(i+3, len(row))]), "..."):
				add("op", i+3, "...")
			case spellings[string(c)] != "":
				add("op", i+1, spellings[string(c)])
			case i+1 < len(row) && slices.Contains(pairs, string(row[i:i+2])):
				add("op", i+2, string(row[i:i+2]))
			case strings.ContainsRune("()[]{},:.|&+-*/^%<>=", c):
				if strings.ContainsRune("([{", c) {
					depth++
				} else if strings.ContainsRune(")]}", c) {
					depth = max(0, depth-1)
				}
				add("op", i+1, string(c))
			default:
				return tokens, comments, &Error{Pos: at(i, i+1), Msg: fmt.Sprintf("unexpected character %q", c)}
			}
		}
		if depth == 0 {
			tokens = append(tokens, Token{at(len(row), len(row)), "line", "", false})
		}
	}
	end := Pos{path, len(lines), 0, 0}
	for range indents[1:] {
		tokens = append(tokens, Token{end, "dedent", "", false})
	}
	return append(tokens, Token{end, "end", "", false}), comments, nil
}
