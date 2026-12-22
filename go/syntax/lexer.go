package syntax

import (
	"fmt"
	"strings"
	"unicode"
)

type Token struct {
	Kind        string
	Value       string
	Line        int // 1-based
	Col         int // 0-based (rune index)
	EndCol      int
	SpaceBefore bool
}

var Keywords = map[string]string{
	"if":     "IF",
	"else":   "ELSE",
	"assert": "ASSERT",
	"type":   "TYPE",
	"to":     "TO",
	"for":    "FOR",
	"scan":   "SCAN",
	"of":     "OF",
	"with":   "WITH",
	"inj":    "INJ",
	"sur":    "SUR",
	"bij":    "BIJ",
	"and":    "AND",
	"or":     "OR",
	"not":    "NOT",
}

var unicodeOps = map[rune][2]string{
	'≤': {"LE", "<="},
	'≥': {"GE", ">="},
	'≠': {"NE", "!="},
	'→': {"ARROW", "->"},
	'∧': {"AND", "and"},
	'∨': {"OR", "or"},
	'¬': {"NOT", "not"},
}

var twoCharOps = map[string]string{
	"==": "EQEQ",
	"!=": "NE",
	"<=": "LE",
	">=": "GE",
	"->": "ARROW",
	":=": "COLONEQ",
	"//": "FLOORDIV",
}

var oneCharOps = map[rune]string{
	'(': "LPAREN",
	')': "RPAREN",
	'[': "LBRACK",
	']': "RBRACK",
	'{': "LBRACE",
	'}': "RBRACE",
	',': "COMMA",
	':': "COLON",
	';': "SEMI",
	'.': "DOT",
	'|': "BAR",
	'&': "AMP",
	'@': "AT",
	'+': "PLUS",
	'-': "MINUS",
	'*': "STAR",
	'/': "SLASH",
	'^': "CARET",
	'%': "PERCENT",
	'<': "LT",
	'>': "GT",
	'=': "EQ",
	'_': "UNDERSCORE",
}

func isIdentStart(r rune) bool { return unicode.IsLetter(r) }
func isIdentCont(r rune) bool  { return unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_' }

// Tokenize lexes Tensy source into an indentation-aware token stream.
func Tokenize(source string) ([]Token, []ParseError) {
	var tokens []Token
	var errs []ParseError
	rawLines := strings.Split(source, "\n")
	indentStack := []int{0}
	bracketDepth := 0

	for lineIdx, raw := range rawLines {
		lineno := lineIdx + 1
		line := strings.TrimRight(raw, "\r")
		runes := []rune(line)
		n := len(runes)

		// Skip blank or comment-only lines.
		i := 0
		for i < n && (runes[i] == ' ' || runes[i] == '\t') {
			i++
		}
		if i == n || runes[i] == '#' {
			continue
		}

		// Handle indentation changes at depth 0.
		if bracketDepth == 0 {
			indent := 0
			for j := 0; j < i; j++ {
				if runes[j] == '\t' {
					indent += 4
				} else {
					indent++
				}
			}
			top := indentStack[len(indentStack)-1]
			if indent > top {
				indentStack = append(indentStack, indent)
				tokens = append(tokens, Token{Kind: "INDENT", Line: lineno, Col: 0, EndCol: indent})
			} else if indent < top {
				for len(indentStack) > 1 && indentStack[len(indentStack)-1] > indent {
					indentStack = indentStack[:len(indentStack)-1]
					tokens = append(tokens, Token{Kind: "DEDENT", Line: lineno, Col: 0, EndCol: indent})
				}
				if indentStack[len(indentStack)-1] != indent {
					errs = append(errs, ParseError{Line: lineno, Col: 0, Msg: fmt.Sprintf("inconsistent indentation (%d spaces)", indent)})
				}
			}
		}

		hadSpace := false
		for i < n {
			ch := runes[i]
			if ch == ' ' || ch == '\t' {
				hadSpace = true
				i++
				continue
			}
			if ch == '#' {
				break
			}

			start := i

			// Ellipsis `...`
			if ch == '.' && i+2 < n && runes[i+1] == '.' && runes[i+2] == '.' {
				tokens = append(tokens, Token{"ELLIPSIS", "...", lineno, start, start + 3, hadSpace})
				i += 3
				hadSpace = false
				continue
			}

			// Contraction: `*d` or `*{h c}` (space before `*`, no space after `*`)
			if ch == '*' && hadSpace && i+1 < n {
				nxt := runes[i+1]
				if isIdentStart(nxt) {
					j := i + 1
					for j < n && isIdentCont(runes[j]) {
						j++
					}
					for j < n && (runes[j] == '\'' || runes[j] == '"') {
						j++
					}
					tokens = append(tokens, Token{"CONTRACT", string(runes[i+1 : j]), lineno, start, j, hadSpace})
					i = j
					hadSpace = false
					continue
				}
				if nxt == '{' {
					j := i + 2
					for j < n && runes[j] != '}' {
						j++
					}
					if j < n && runes[j] == '}' {
						axes := strings.TrimSpace(string(runes[i+2 : j]))
						tokens = append(tokens, Token{"CONTRACT", axes, lineno, start, j + 1, hadSpace})
						i = j + 1
						hadSpace = false
						continue
					}
					errs = append(errs, ParseError{lineno, start, "unterminated '*{...}' contraction"})
					break
				}
			}

			// Number literal
			if unicode.IsDigit(ch) {
				j := i + 1
				for j < n && unicode.IsDigit(runes[j]) {
					j++
				}
				if j+1 < n && runes[j] == '.' && unicode.IsDigit(runes[j+1]) {
					j += 2
					for j < n && unicode.IsDigit(runes[j]) {
						j++
					}
				}
				if j < n && (runes[j] == 'e' || runes[j] == 'E') {
					k := j + 1
					if k < n && (runes[k] == '+' || runes[k] == '-') {
						k++
					}
					if k < n && unicode.IsDigit(runes[k]) {
						j = k + 1
						for j < n && unicode.IsDigit(runes[j]) {
							j++
						}
					}
				}
				tokens = append(tokens, Token{"NUMBER", string(runes[start:j]), lineno, start, j, hadSpace})
				i = j
				hadSpace = false
				continue
			}

			// Unicode single-char operators
			if op, ok := unicodeOps[ch]; ok {
				tokens = append(tokens, Token{op[0], op[1], lineno, start, start + 1, hadSpace})
				i++
				hadSpace = false
				continue
			}

			// Unicode reduction words `Σ`, `Π`
			if ch == 'Σ' {
				tokens = append(tokens, Token{"IDENT", "sum", lineno, start, start + 1, hadSpace})
				i++
				hadSpace = false
				continue
			}
			if ch == 'Π' {
				tokens = append(tokens, Token{"IDENT", "prod", lineno, start, start + 1, hadSpace})
				i++
				hadSpace = false
				continue
			}

			// Identifiers & keywords
			if isIdentStart(ch) {
				j := i + 1
				for j < n && isIdentCont(runes[j]) {
					j++
				}
				for j < n && (runes[j] == '\'' || runes[j] == '"') {
					j++
				}
				word := string(runes[start:j])
				if kw, ok := Keywords[word]; ok {
					tokens = append(tokens, Token{kw, word, lineno, start, j, hadSpace})
				} else {
					tokens = append(tokens, Token{"IDENT", word, lineno, start, j, hadSpace})
				}
				i = j
				hadSpace = false
				continue
			}

			// Two-char ASCII operators
			if i+1 < n {
				pair := string(runes[i : i+2])
				if kind, ok := twoCharOps[pair]; ok {
					tokens = append(tokens, Token{kind, pair, lineno, start, start + 2, hadSpace})
					i += 2
					hadSpace = false
					continue
				}
			}

			// One-char ASCII operators
			if kind, ok := oneCharOps[ch]; ok {
				if kind == "SEMI" && bracketDepth == 0 {
					kind = "NEWLINE"
				}
				if ch == '(' || ch == '[' || ch == '{' {
					bracketDepth++
				} else if ch == ')' || ch == ']' || ch == '}' {
					if bracketDepth > 0 {
						bracketDepth--
					}
				}
				tokens = append(tokens, Token{kind, string(ch), lineno, start, start + 1, hadSpace})
				i++
				hadSpace = false
				continue
			}

			errs = append(errs, ParseError{lineno, start, fmt.Sprintf("unexpected character %q", ch)})
			i++
			hadSpace = false
		}

		if bracketDepth == 0 {
			tokens = append(tokens, Token{"NEWLINE", "\n", lineno, n, n, false})
		}
	}

	lastLine := len(rawLines)
	if lastLine == 0 {
		lastLine = 1
	}
	for len(indentStack) > 1 {
		indentStack = indentStack[:len(indentStack)-1]
		tokens = append(tokens, Token{"DEDENT", "", lastLine, 0, 0, false})
	}
	tokens = append(tokens, Token{"EOF", "", lastLine, 0, 0, false})
	return tokens, errs
}
