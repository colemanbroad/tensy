package syntax

import (
	"fmt"
	"strings"
)

func IsPredicateReduction(op string) bool { return op == "any" || op == "all" }
func IsIndexReduction(op string) bool     { return op == "argmin" || op == "argmax" }

func IsPrimitiveReduction(op string) bool {
	switch op {
	case "sum", "prod", "mean", "max", "min":
		return true
	}
	return IsPredicateReduction(op) || IsIndexReduction(op)
}

func IsReduction(op string) bool {
	return IsPrimitiveReduction(op) || op == "lse" || op == "var"
}

const reductionSpace = "put a space before '('. A reduction covers the whole product after it, as in sum{i} (x + y) * z"

type syntaxAbort struct{}

type parser struct {
	tokens      []Token
	lines       []string
	path        string
	pos         int
	errors      []ParseError
	formatEdits map[Span]string
}

// Parse lexes and parses a Tensy source file.
func Parse(source, path string) (*Program, []ParseError) {
	p := newParser(source, path)
	prog := p.parseProgram()
	if len(p.errors) == 0 {
		p.resolve(prog)
	}
	return prog, p.errors
}

func newParser(source, path string) *parser {
	toks, lexErrs := Tokenize(source)
	return &parser{
		tokens: toks,
		lines:  strings.Split(source, "\n"),
		path:   path,
		errors: append([]ParseError{}, lexErrs...),
	}
}

func (p *parser) cur() Token {
	if p.pos < len(p.tokens) {
		return p.tokens[p.pos]
	}
	return p.tokens[len(p.tokens)-1]
}

func (p *parser) peek(offset int) Token {
	i := p.pos + offset
	if i < 0 {
		i = 0
	}
	if i < len(p.tokens) {
		return p.tokens[i]
	}
	return p.tokens[len(p.tokens)-1]
}

func (p *parser) at(kinds ...string) bool {
	k := p.cur().Kind
	for _, want := range kinds {
		if k == want {
			return true
		}
	}
	return false
}

func (p *parser) match(kinds ...string) (Token, bool) {
	if p.at(kinds...) {
		tok := p.cur()
		p.pos++
		return tok, true
	}
	return Token{}, false
}

func (p *parser) eat(kind string, msg string) Token {
	if p.cur().Kind == kind {
		tok := p.cur()
		p.pos++
		return tok
	}
	if msg == "" {
		msg = fmt.Sprintf("expected %s, got %s (%q)", kind, p.cur().Kind, p.cur().Value)
	}
	p.addErr(p.cur(), msg)
	panic(syntaxAbort{})
}

func (p *parser) addErr(tok Token, msg string) {
	p.errors = append(p.errors, ParseError{Line: tok.Line, Col: tok.Col, Msg: msg})
}

func (p *parser) spanFrom(start Token) Span {
	idx := p.pos - 1
	if idx < 0 {
		idx = 0
	}
	e := p.tokens[idx]
	return Span{Line: start.Line, Col: start.Col, EndLine: e.Line, EndCol: e.EndCol}
}

func (p *parser) skipNewlines() {
	for p.at("NEWLINE") {
		p.pos++
	}
}

func (p *parser) syncLine() {
	for !p.at("NEWLINE", "DEDENT", "EOF") {
		p.pos++
	}
	p.match("NEWLINE")
}

func (p *parser) safeStmt() (stmt Stmt) {
	defer func() {
		if r := recover(); r != nil {
			if _, ok := r.(syntaxAbort); ok {
				p.syncLine()
				stmt = nil
				return
			}
			panic(r)
		}
	}()
	return p.parseStmt()
}

func (p *parser) parseProgram() *Program {
	var stmts []Stmt
	p.skipNewlines()
	for !p.at("EOF") {
		if _, ok := p.match("DEDENT"); ok {
			continue
		}
		stmt := p.safeStmt()
		if stmt != nil {
			stmts = append(stmts, stmt)
		}
		if !p.at("EOF", "DEDENT") {
			prev := p.tokens[maxInt(p.pos-1, 0)]
			if prev.Kind == "DEDENT" {
				// block statements already closed
			} else if p.at("NEWLINE") {
				p.skipNewlines()
			} else {
				p.addErr(p.cur(), fmt.Sprintf("unexpected token %q at end of statement", p.cur().Value))
				p.syncLine()
			}
		}
		p.skipNewlines()
	}
	return &Program{Path: p.path, Stmts: stmts, Lines: p.lines}
}

// ---- Statements ----

func (p *parser) parseStmt() Stmt {
	tok := p.cur()
	switch tok.Kind {
	case "TYPE":
		return p.parseTypeDef()
	case "ASSERT":
		return p.parseAssert()
	case "IDENT":
		if tok.Value == "log" && p.peek(1).Kind == "IDENT" && p.peek(1).SpaceBefore {
			return p.parseLogStmt()
		}
		if p.looksLikeFuncDef() {
			return p.parseFuncDef()
		}
		if p.peek(1).Kind == "COLONEQ" {
			return p.parseAliasDef()
		}
		if p.looksLikeTypeDecl() {
			decl := p.parseTypeDecl()
			ty := decl.TypeExpr
			if p.at("EQ") {
				p.pos++
				if len(decl.Names) != 1 || ty.Elem == "" {
					p.addErr(tok, "expected a single typed binding")
				}
				v := &Typed{Type: ty}
				if _, ok := p.match("LBRACK"); ok {
					v.Values = []string{}
					for !p.at("RBRACK", "EOF") {
						sign := ""
						if _, ok := p.match("MINUS"); ok {
							sign = "-"
						}
						v.Values = append(v.Values, sign+p.eat("NUMBER", "expected numeric literal").Value)
						if _, ok := p.match("COMMA"); !ok && !p.at("RBRACK") && !p.cur().SpaceBefore {
							p.addErr(p.cur(), "expected space or comma")
						}
					}
					p.eat("RBRACK", "")
				} else {
					v.Value = p.parseExpr()
				}
				v.Span = p.spanFrom(tok)
				return &AssignStmt{Span: v.Span, Target: &Name{Span: decl.Span, ID: tok.Value}, Value: v}
			}
			return decl
		}
	}
	start := p.cur()
	lhs := p.parseExprList(false)
	if _, ok := p.match("EQ"); ok {
		if _, ok := lhs.(*SizeExpr); ok {
			p.addErr(start, "assign to the length name directly")
		}
		val := p.parseExprList(false)
		return &AssignStmt{Span: p.spanFrom(start), Target: lhs, Value: val}
	}
	return &ExprStmt{Span: lhs.GetSpan(), Expr: lhs}
}

func (p *parser) looksLikeTypeDecl() bool {
	k := 0
	for p.peek(k).Kind == "IDENT" {
		k++
	}
	return k >= 1 && p.peek(k).Kind == "COLON"
}

func (p *parser) looksLikeFuncDef() bool {
	if p.peek(0).Kind != "IDENT" || p.peek(1).Kind != "LPAREN" {
		return false
	}
	depth := 0
	k := 1
	for {
		t := p.peek(k)
		if t.Kind == "EOF" || t.Kind == "NEWLINE" {
			return false
		}
		if t.Kind == "LPAREN" {
			depth++
		} else if t.Kind == "RPAREN" {
			depth--
			if depth == 0 {
				k++
				break
			}
		}
		k++
	}
	if p.peek(k).Kind == "ARROW" {
		k++
		bdepth := 0
		for {
			t := p.peek(k)
			if t.Kind == "EOF" {
				return false
			}
			if t.Kind == "LBRACK" || t.Kind == "LPAREN" || t.Kind == "LBRACE" {
				bdepth++
			} else if t.Kind == "RBRACK" || t.Kind == "RPAREN" || t.Kind == "RBRACE" {
				bdepth--
			} else if bdepth == 0 && t.Kind == "EQ" {
				return true
			} else if bdepth == 0 && t.Kind == "NEWLINE" {
				j := k + 1
				for p.peek(j).Kind == "NEWLINE" {
					j++
				}
				return p.peek(j).Kind == "INDENT"
			}
			k++
		}
	}
	if p.peek(k).Kind == "EQ" {
		return true
	}
	if p.peek(k).Kind == "NEWLINE" {
		j := k + 1
		for p.peek(j).Kind == "NEWLINE" {
			j++
		}
		return p.peek(j).Kind == "INDENT"
	}
	return false
}

func (p *parser) parseTypeDef() *TypeDef {
	start := p.eat("TYPE", "")
	nameTok := p.eat("IDENT", "expected type name after 'type'")
	if p.at("IDENT") {
		base := p.eat("IDENT", "")
		return &TypeDef{Span: p.spanFrom(start), Name: nameTok.Value, Base: base.Value}
	}
	p.eat("NEWLINE", "expected newline after type header")
	p.skipNewlines()
	p.eat("INDENT", "expected indented block for type fields")
	var fields []*TypeDecl
	for !p.at("DEDENT", "EOF") {
		func() {
			defer func() {
				if r := recover(); r != nil {
					if _, ok := r.(syntaxAbort); ok {
						p.syncLine()
						return
					}
					panic(r)
				}
			}()
			fields = append(fields, p.parseTypeDecl())
			if !p.at("DEDENT", "EOF") {
				p.eat("NEWLINE", "")
			}
		}()
		p.skipNewlines()
	}
	p.match("DEDENT")
	sp := p.spanFrom(start)
	if len(fields) > 0 {
		end := fields[len(fields)-1].Span
		sp = Span{start.Line, start.Col, end.EndLine, end.EndCol}
	}
	return &TypeDef{Span: sp, Name: nameTok.Value, Fields: fields}
}

func (p *parser) parseTypeDecl() *TypeDecl {
	start := p.cur()
	var names []string
	for p.at("IDENT") {
		names = append(names, p.eat("IDENT", "").Value)
	}
	p.eat("COLON", "")
	ty := p.parseTypeExpr()
	return &TypeDecl{Span: p.spanFrom(start), Names: names, TypeExpr: ty}
}

func (p *parser) parseAliasDef() *AliasDef {
	start := p.eat("IDENT", "")
	p.eat("COLONEQ", "")
	if p.at("LBRACK") {
		ty := p.parseTypeExpr()
		return &AliasDef{Span: p.spanFrom(start), Name: start.Value, TargetType: ty}
	}
	e := p.parseExpr()
	return &AliasDef{Span: p.spanFrom(start), Name: start.Value, TargetExpr: e}
}

func (p *parser) parseAssert() *AssertStmt {
	start := p.eat("ASSERT", "")
	e := p.parseExpr()
	return &AssertStmt{Span: p.spanFrom(start), Expr: e}
}

func (p *parser) hasElseAfterIf() bool {
	depth := 0
	k := 1
	for {
		t := p.peek(k)
		if t.Kind == "EOF" || t.Kind == "NEWLINE" || t.Kind == "DEDENT" {
			return false
		}
		if t.Kind == "LPAREN" || t.Kind == "LBRACK" || t.Kind == "LBRACE" {
			depth++
		} else if t.Kind == "RPAREN" || t.Kind == "RBRACK" || t.Kind == "RBRACE" {
			if depth > 0 {
				depth--
			}
		} else if depth == 0 && t.Kind == "ELSE" {
			return true
		}
		k++
	}
}

func (p *parser) parseLogStmt() *LogStmt {
	start := p.eat("IDENT", "")
	nameTok := p.eat("IDENT", "expected log name after 'log'")
	var val Expr
	if _, ok := p.match("EQ"); ok {
		val = p.parseOr()
		if p.at("IF") && p.hasElseAfterIf() {
			p.eat("IF", "")
			condE := p.parseOr()
			p.eat("ELSE", "expected 'else' in conditional expression")
			elseE := p.parseOr()
			val = &IfExpr{
				Span:     Span{val.GetSpan().Line, val.GetSpan().Col, elseE.GetSpan().EndLine, elseE.GetSpan().EndCol},
				ThenExpr: val, Cond: condE, ElseExpr: elseE,
			}
		}
	}
	var cond Expr
	if _, ok := p.match("IF"); ok {
		cond = p.parseExpr()
	}
	return &LogStmt{Span: p.spanFrom(start), Name: nameTok.Value, Value: val, Cond: cond}
}

func (p *parser) parseFuncDef() *FuncDef {
	start := p.eat("IDENT", "")
	p.eat("LPAREN", "")
	var params []*Param
	if !p.at("RPAREN") {
		params = append(params, p.parseParam())
		for {
			if _, ok := p.match("COMMA"); !ok {
				break
			}
			if p.at("RPAREN") {
				break
			}
			params = append(params, p.parseParam())
		}
	}
	p.eat("RPAREN", "")

	var retType *TypeExpr
	if _, ok := p.match("ARROW"); ok {
		retType = p.parseReturnType()
	}

	var body []Stmt
	eqTok, hasEq := p.match("EQ")
	if hasEq && !p.at("NEWLINE") {
		e := p.parseExprList(false)
		body = append(body, &ExprStmt{Span: e.GetSpan(), Expr: e})
	} else {
		if hasEq {
			p.addErr(eqTok, "multi-line function headers do not take '='")
		}
		body = p.parseBlock("expected indented function body")
	}
	sp := p.spanFrom(start)
	if len(body) > 0 {
		end := body[len(body)-1].GetSpan()
		sp = Span{start.Line, start.Col, end.EndLine, end.EndCol}
	}
	return &FuncDef{Span: sp, Name: start.Value, Params: params, ReturnType: retType, Body: body}
}

func (p *parser) parseBlock(indentErr string) []Stmt {
	if _, ok := p.match("NEWLINE"); !ok {
		p.addErr(p.cur(), indentErr)
		panic(syntaxAbort{})
	}
	p.skipNewlines()
	p.eat("INDENT", indentErr)
	var body []Stmt
	for !p.at("DEDENT", "EOF") {
		s := p.safeStmt()
		if s != nil {
			body = append(body, s)
		}
		if !p.at("DEDENT", "EOF") {
			prev := p.tokens[maxInt(p.pos-1, 0)]
			if prev.Kind == "DEDENT" {
				// Nested block statement (e.g. `for ...`) already closed on DEDENT.
			} else if _, ok := p.match("NEWLINE"); !ok {
				p.addErr(p.cur(), "expected newline after statement")
				p.syncLine()
			}
		}
		p.skipNewlines()
	}
	p.match("DEDENT")
	return body
}

func (p *parser) parseParam() *Param {
	start := p.eat("IDENT", "expected parameter name")
	if p.at("LPAREN") {
		p.eat("LPAREN", "")
		var fnParams []*Param
		for !p.at("RPAREN", "EOF") {
			fnParams = append(fnParams, p.parseParam())
			p.match("COMMA")
		}
		p.eat("RPAREN", "")
		return &Param{Span: p.spanFrom(start), Name: start.Value, IsFnParam: true, FnParams: fnParams}
	}
	if p.at("LBRACK") {
		sh := p.parseBracketAxisSpec()
		return &Param{Span: p.spanFrom(start), Name: start.Value, Shape: sh}
	}
	if _, ok := p.match("COLON"); ok {
		ty := p.parseTypeExpr()
		return &Param{Span: p.spanFrom(start), Name: start.Value, Shape: ty.Shape, TypeExpr: ty}
	}
	return &Param{Span: p.spanFrom(start), Name: start.Value}
}

func (p *parser) parseReturnType() *TypeExpr {
	start := p.cur()
	if p.at("LBRACK") {
		sh := p.parseBracketAxisSpec()
		if p.at("IDENT", "LPAREN", "AMP") {
			elem, tup := p.parseElemType()
			return &TypeExpr{Span: p.spanFrom(start), Shape: sh, Elem: elem, Tuple: tup}
		}
		return &TypeExpr{Span: p.spanFrom(start), Shape: sh, Elem: "float"}
	}
	return p.parseTypeExpr()
}

// ---- Types & Axis Specs ----

func (p *parser) parseTypeExpr() *TypeExpr {
	start := p.cur()
	var sh *AxisSpec
	if p.at("LBRACK") {
		sh = p.parseBracketAxisSpec()
	}
	elem, tup := p.parseElemType()
	return &TypeExpr{Span: p.spanFrom(start), Shape: sh, Elem: elem, Tuple: tup}
}

func (p *parser) parseElemType() (string, []*TypeExpr) {
	if _, ok := p.match("AMP"); ok {
		return "&" + p.eat("IDENT", "expected index name after '&'").Value, nil
	}
	if _, ok := p.match("LPAREN"); ok {
		elems := []*TypeExpr{p.parseTypeExpr()}
		for {
			if _, ok := p.match("COMMA"); !ok {
				break
			}
			elems = append(elems, p.parseTypeExpr())
		}
		p.eat("RPAREN", "")
		return "", elems
	}
	tok := p.eat("IDENT", "expected element or record type name")
	return tok.Value, nil
}

func (p *parser) parseBracketAxisSpec() *AxisSpec {
	start := p.eat("LBRACK", "")
	var groups [][]AxisItem
	var cur []AxisItem
	for !p.at("RBRACK", "EOF") {
		if _, ok := p.match("SEMI"); ok {
			groups = append(groups, cur)
			cur = nil
			continue
		}
		cur = append(cur, p.parseAxisItem())
	}
	groups = append(groups, cur)
	p.eat("RBRACK", "")
	return &AxisSpec{Span: p.spanFrom(start), Groups: groups}
}

func (p *parser) parseAxisItem() AxisItem {
	tok := p.cur()
	if tok.Kind == "ELLIPSIS" {
		p.pos++
		return AxisItem{Span: Span{tok.Line, tok.Col, tok.Line, tok.EndCol}, Kind: "ellipsis", Name: "..."}
	}
	if tok.Kind == "LPAREN" {
		p.pos++
		var items []AxisItem
		for !p.at("RPAREN", "EOF") {
			items = append(items, p.parseAxisItem())
		}
		p.eat("RPAREN", "")
		return AxisItem{Span: p.spanFrom(tok), Kind: "tuple", Items: items}
	}
	if tok.Kind == "NUMBER" {
		p.pos++
		return AxisItem{Span: Span{tok.Line, tok.Col, tok.Line, tok.EndCol}, Kind: "number", Name: tok.Value}
	}
	ident := p.eat("IDENT", "expected axis name, '...', or '(...)'")
	var dom Expr
	if _, ok := p.match("COLON"); ok {
		dom = p.parsePostfix()
	}
	return AxisItem{Span: p.spanFrom(ident), Kind: "ident", Name: ident.Value, Domain: dom}
}

// ---- Expressions ----

// Commas form tuples at statement boundaries and inside grouping
// parentheses. Calls, indices and loop bindings own their separators.
func (p *parser) parseExprList(grouped bool) Expr {
	begin := p.pos
	start := p.cur()
	if grouped {
		p.eat("LPAREN", "")
	}
	first := p.parseExpr()
	if !p.at("COMMA") {
		if grouped {
			p.eat("RPAREN", "")
		} else if p.formatEdits != nil {
			p.simplifyTuple(begin, first)
		}
		return first
	}
	items := []Expr{first}
	for p.at("COMMA") {
		p.pos++
		if grouped && p.at("RPAREN") {
			break
		}
		items = append(items, p.parseExpr())
	}
	if grouped {
		p.eat("RPAREN", "")
	}
	return &TupleExpr{Span: p.spanFrom(start), Items: items}
}

func (p *parser) parseExpr() Expr {
	if p.at("FOR") {
		end := 1
		var axes, packs []string
		for {
			if p.peek(end).Kind == "IDENT" {
				axes = append(axes, p.peek(end).Value)
				end++
			} else if p.peek(end).Kind == "LPAREN" && p.peek(end+1).Kind == "IDENT" && p.peek(end+2).Kind == "RPAREN" {
				id := p.peek(end + 1).Value
				axes = append(axes, id)
				packs = append(packs, id)
				end += 3
			} else {
				break
			}
		}
		if len(axes) > 0 && p.peek(end).Kind == "DOT" {
			start := p.cur()
			p.pos += end + 1
			names := axes
			if len(packs) == 0 && len(axes) == 3 && axes[1] == "in" {
				names, axes = axes[:1], axes[2:]
			}
			var body Expr
			if p.at("NEWLINE") {
				body = p.comprehensionBlock()
			} else {
				body = p.parseExpr()
			}
			end := body.GetSpan()
			return &Broadcast{Span: Span{start.Line, start.Col, end.EndLine, end.EndCol}, Names: names, Axes: axes, Body: body, Packs: packs}
		}
	}
	if p.at("FOR", "SCAN") {
		return p.parseLoopExpr()
	}
	return p.parseConditional()
}

func (p *parser) comprehensionBlock() Expr {
	stmts := p.parseBlock("expected indented comprehension body")
	if len(stmts) == 0 {
		p.addErr(p.cur(), "comprehension must end with an expression")
		panic(syntaxAbort{})
	}
	last := stmts[len(stmts)-1]
	result, ok := last.(*ExprStmt)
	if !ok {
		p.problem(last.GetSpan(), "comprehension must end with an expression")
		panic(syntaxAbort{})
	}
	var bindings []Binding
	for _, st := range stmts[:len(stmts)-1] {
		if a, ok := st.(*AssignStmt); ok {
			name, simple := a.Target.(*Name)
			_, typed := a.Value.(*Typed)
			if simple && !typed {
				bindings = append(bindings, Binding{Span: name.Span, Name: name.ID, Init: a.Value})
				continue
			}
		}
		p.problem(st.GetSpan(), "expected 'name = expression' before the comprehension result")
	}
	if len(bindings) == 0 {
		return result.Expr
	}
	start, end := bindings[0].Span, result.Expr.GetSpan()
	return &Block{Span: Span{start.Line, start.Col, end.EndLine, end.EndCol}, Bindings: bindings, Result: result.Expr}
}

func (p *parser) parseLoopExpr() *LoopExpr {
	start := p.cur()
	kind := start.Value // "for" or "scan"
	p.pos++
	axTok := p.eat("IDENT", fmt.Sprintf("expected loop variable after '%s'", kind))
	var mode string
	var pack DimArg
	var bound Expr
	reverse := kind == "for" && p.cur().Value == "in" && p.peek(1).Value == "reverse"
	exclusive := kind == "scan" && p.cur().Value == "exclusive"
	if exclusive {
		p.pos++
		mode = "index"
	} else if reverse {
		p.pos += 2
		mode = "index"
	} else if ofTok, ok := p.match("OF"); ok {
		if kind == "scan" {
			p.addErr(ofTok, "'scan' iterates over an index ('scan l with ...'), not an axis tuple")
		}
		mode = "of"
		pack = p.parseDimArg()
	} else {
		mode = "index"
		if _, ok := p.match("TO"); ok {
			bound = p.parseConditional()
		}

	}
	p.eat("WITH", fmt.Sprintf("expected 'with' in '%s' header", kind))
	var binds []Binding
	for {
		accTok := p.eat("IDENT", "expected state variable after 'with'")
		p.eat("EQ", "expected '=' after state variable in 'with'")
		initExpr := p.parseConditional()
		binds = append(binds, Binding{
			Span: Span{accTok.Line, accTok.Col, initExpr.GetSpan().EndLine, initExpr.GetSpan().EndCol},
			Name: accTok.Value,
			Init: initExpr,
		})
		if _, ok := p.match("COMMA"); !ok {
			break
		}
	}
	body := p.parseBlock(fmt.Sprintf("expected indented body for '%s'", kind))
	sp := p.spanFrom(start)
	if len(body) > 0 {
		end := body[len(body)-1].GetSpan()
		sp = Span{start.Line, start.Col, end.EndLine, end.EndCol}
	}
	return &LoopExpr{
		Span:      sp,
		Kind:      kind,
		Mode:      mode,
		AxisVar:   axTok.Value,
		Reverse:   reverse,
		Exclusive: exclusive,
		Pack:      pack,
		Bound:     bound,
		Binds:     binds,
		Body:      body,
	}
}

func (p *parser) parseConditional() Expr {
	e := p.parseOr()
	if _, ok := p.match("IF"); ok {
		cond := p.parseOr()
		p.eat("ELSE", "expected 'else' in conditional expression")
		elseE := p.parseConditional()
		return &IfExpr{
			Span:     Span{e.GetSpan().Line, e.GetSpan().Col, elseE.GetSpan().EndLine, elseE.GetSpan().EndCol},
			ThenExpr: e, Cond: cond, ElseExpr: elseE,
		}
	}
	return e
}

func (p *parser) parseOr() Expr {
	left := p.parseAnd()
	for {
		if _, ok := p.match("OR"); !ok {
			break
		}
		right := p.parseAnd()
		left = &Binary{Span: spanJoin(left.GetSpan(), right.GetSpan()), Op: "or", Left: left, Right: right}
	}
	return left
}

func (p *parser) parseAnd() Expr {
	left := p.parseCompare()
	for {
		if _, ok := p.match("AND"); !ok {
			break
		}
		right := p.parseCompare()
		left = &Binary{Span: spanJoin(left.GetSpan(), right.GetSpan()), Op: "and", Left: left, Right: right}
	}
	return left
}

func (p *parser) parseCompare() Expr {
	left := p.parseAdd()
	if !p.at("EQEQ", "NE", "LT", "LE", "GT", "GE") {
		return left
	}
	var parts []Expr
	cur := left
	for p.at("EQEQ", "NE", "LT", "LE", "GT", "GE") {
		op := p.cur()
		p.pos++
		right := p.parseAdd()
		parts = append(parts, &Binary{Span: spanJoin(cur.GetSpan(), right.GetSpan()), Op: op.Value, Left: cur, Right: right})
		cur = right
	}
	res := parts[0]
	for i := 1; i < len(parts); i++ {
		res = &Binary{Span: spanJoin(res.GetSpan(), parts[i].GetSpan()), Op: "and", Left: res, Right: parts[i]}
	}
	return res
}

func (p *parser) parseAdd() Expr {
	left := p.parseMul()
	for p.at("PLUS", "MINUS") {
		op := p.cur()
		p.pos++
		right := p.parseMul()
		left = &Binary{Span: spanJoin(left.GetSpan(), right.GetSpan()), Op: op.Value, Left: left, Right: right}
	}
	return left
}

func (p *parser) parseMul() Expr {
	left := p.parseUnary()
	for p.at("STAR", "SLASH", "FLOORDIV", "PERCENT", "CONTRACT") {
		op := p.cur()
		p.pos++
		right := p.parseUnary()
		sp := spanJoin(left.GetSpan(), right.GetSpan())
		if op.Kind == "CONTRACT" {
			axes := strings.Fields(op.Value)
			left = &Contract{Span: sp, Axes: axes, Left: left, Right: right}
		} else {
			left = &Binary{Span: sp, Op: op.Value, Left: left, Right: right}
		}
	}
	return left
}

func (p *parser) parseUnary() Expr {
	if p.at("MINUS", "PLUS", "NOT") {
		op := p.cur()
		p.pos++
		operand := p.parseUnary()
		return &Unary{Span: Span{op.Line, op.Col, operand.GetSpan().EndLine, operand.GetSpan().EndCol}, Op: op.Value, Operand: operand}
	}
	if p.looksLikePrefixReduce() {
		return p.parsePrefixReduce()
	}
	return p.parsePower()
}

func (p *parser) looksLikePrefixReduce() bool {
	if !p.at("IDENT") || !IsReduction(p.cur().Value) {
		return false
	}
	if p.peek(1).Kind == "UNDERSCORE" && !p.peek(1).SpaceBefore {
		return true
	}
	if p.peek(1).Kind == "LBRACE" && !p.peek(1).SpaceBefore {
		depth := 0
		k := 1
		for {
			t := p.peek(k)
			if t.Kind == "EOF" {
				return false
			}
			if t.Kind == "LBRACE" {
				depth++
			} else if t.Kind == "RBRACE" {
				depth--
				if depth == 0 {
					if nxt := p.peek(k + 1); nxt.Kind == "LPAREN" && !nxt.SpaceBefore {
						p.addErr(nxt, reductionSpace)
						panic(syntaxAbort{})
					}
					return true
				}
			}
			k++
		}
	}
	return false
}

func (p *parser) parsePrefixReduce() *ReduceExpr {
	opTok := p.eat("IDENT", "")
	var dims []DimArg
	if _, ok := p.match("UNDERSCORE"); ok {
		if p.at("LBRACE") {
			p.eat("LBRACE", "")
			for !p.at("RBRACE", "EOF") {
				if _, ok := p.match("SEMI"); ok {
					continue
				}
				dims = append(dims, p.parseDimArg())
			}
			p.eat("RBRACE", "")
		} else {
			dims = append(dims, p.parseDimArg())
		}
	} else {
		p.eat("LBRACE", "")
		for !p.at("RBRACE", "EOF") {
			if _, ok := p.match("SEMI"); ok {
				continue
			}
			dims = append(dims, p.parseDimArg())
		}
		p.eat("RBRACE", "")
	}
	body := p.parseMul()
	return &ReduceExpr{
		Span: Span{opTok.Line, opTok.Col, body.GetSpan().EndLine, body.GetSpan().EndCol},
		Op:   opTok.Value, Dims: dims, Body: body,
	}
}

func (p *parser) parsePower() Expr {
	base := p.parsePostfix()
	if _, ok := p.match("CARET"); ok {
		exp := p.parseUnary()
		return &Binary{Span: spanJoin(base.GetSpan(), exp.GetSpan()), Op: "^", Left: base, Right: exp}
	}
	return base
}

func (p *parser) parsePostfix() Expr {
	expr := p.parsePrimary()
	for {
		// Call or struct literal: `callee(...)`
		if p.at("LPAREN") && !p.cur().SpaceBefore {
			p.eat("LPAREN", "")
			if nm, ok := expr.(*Name); ok && len(nm.ID) > 0 && nm.ID[0] >= 'A' && nm.ID[0] <= 'Z' && p.at("IDENT") && p.peek(1).Kind == "EQ" {
				var fields []StructField
				for !p.at("RPAREN", "EOF") {
					fname := p.eat("IDENT", "expected field name in struct constructor").Value
					p.eat("EQ", "expected '=' after field name")
					fval := p.parseExpr()
					fields = append(fields, StructField{Name: fname, Value: fval})
					if _, ok := p.match("COMMA"); !ok {
						break
					}
				}
				endTok := p.eat("RPAREN", "")
				expr = &StructLit{Span: Span{expr.GetSpan().Line, expr.GetSpan().Col, endTok.Line, endTok.EndCol}, TypeName: nm.ID, Fields: fields}
				continue
			}
			var args []Expr
			if !p.at("RPAREN") {
				args = append(args, p.parseExpr())
				for {
					if _, ok := p.match("COMMA"); !ok {
						break
					}
					if p.at("RPAREN") {
						break
					}
					args = append(args, p.parseExpr())
				}
			}
			endTok := p.eat("RPAREN", "")
			expr = &CallExpr{Span: Span{expr.GetSpan().Line, expr.GetSpan().Col, endTok.Line, endTok.EndCol}, Callee: expr, Args: args}
			continue
		}

		// Indexing: `x[...]`
		if p.at("LBRACK") && !p.cur().SpaceBefore {
			items, endTok := p.parseIndexBrackets()
			expr = &IndexExpr{Span: Span{expr.GetSpan().Line, expr.GetSpan().Col, endTok.Line, endTok.EndCol}, Tensor: expr, Items: items}
			continue
		}

		// Postfix `{...}`: AxisOp or DimBind
		if p.at("LBRACE") && !p.cur().SpaceBefore {
			if p.braceIsAxisOp() {
				ops, constraint, endTok := p.parseAxisOps()
				expr = &AxisOp{Span: Span{expr.GetSpan().Line, expr.GetSpan().Col, endTok.Line, endTok.EndCol}, Tensor: expr, Ops: ops, Constraint: constraint}
			} else {
				inDims, namedDims, outDims, hasArrow, endTok := p.parseDimBind()
				expr = &DimBind{Span: Span{expr.GetSpan().Line, expr.GetSpan().Col, endTok.Line, endTok.EndCol}, Callee: expr, InDims: inDims, NamedDims: namedDims, OutDims: outDims, HasArrow: hasArrow}
			}
			continue
		}

		// Member / field access: `expr.attr`
		if p.at("DOT") && !p.cur().SpaceBefore {
			p.eat("DOT", "")
			attr := p.eat("IDENT", "expected field or member name after '.'")
			expr = &MemberExpr{Span: Span{expr.GetSpan().Line, expr.GetSpan().Col, attr.Line, attr.EndCol}, Obj: expr, Attr: attr.Value}
			continue
		}
		break
	}
	return expr
}

func (p *parser) braceIsAxisOp() bool {
	depth := 0
	hasEq := false
	hasArrow := false
	k := 0
	for {
		t := p.peek(k)
		if t.Kind == "EOF" {
			return false
		}
		if t.Kind == "LBRACE" || t.Kind == "LPAREN" || t.Kind == "LBRACK" {
			depth++
		} else if t.Kind == "RBRACE" || t.Kind == "RPAREN" || t.Kind == "RBRACK" {
			depth--
			if depth == 0 {
				if hasArrow || !hasEq {
					return false
				}
				nxt := p.peek(k + 1)
				if nxt.Kind == "LPAREN" && !nxt.SpaceBefore {
					return false
				}
				return true
			}
		} else if depth == 1 && t.Kind == "EQ" {
			hasEq = true
		} else if depth == 1 && t.Kind == "ARROW" {
			hasArrow = true
		}
		k++
	}
}

func (p *parser) parseAxisOps() ([]AxisOpItem, Expr, Token) {
	p.eat("LBRACE", "")
	var ops []AxisOpItem
	var constraint Expr
	for !p.at("RBRACE", "COLON", "EOF") {
		tStart := p.cur()
		target := p.parseDimArg()
		p.eat("EQ", "expected '=' in axis rename/ravel/unravel")
		mode := "rename"
		var source DimArg
		if p.at("IDENT") && p.cur().Value == "ravel" && p.peek(1).Kind == "LPAREN" {
			p.eat("IDENT", "")
			source = p.parseDimArg()
			mode = "ravel"
		} else if p.at("IDENT") && p.cur().Value == "unravel" && p.peek(1).Kind == "LPAREN" {
			p.eat("IDENT", "")
			source = p.parseDimArg()
			mode = "unravel"
		} else {
			source = p.parseDimArg()
			if target.Kind == "tuple" && source.Kind == "ident" {
				mode = "unravel"
			} else if target.Kind == "ident" && source.Kind == "tuple" {
				mode = "group"
			}
		}
		ops = append(ops, AxisOpItem{Span: p.spanFrom(tStart), Target: target, Source: source, Mode: mode})
	}
	if _, ok := p.match("COLON"); ok {
		constraint = p.parseExpr()
	}
	endTok := p.eat("RBRACE", "")
	return ops, constraint, endTok
}

func (p *parser) parseDimBind() ([]DimArg, []NamedDim, []DimArg, bool, Token) {
	p.eat("LBRACE", "")
	var inDims []DimArg
	var namedDims []NamedDim
	var outDims []DimArg
	hasArrow := false
	for !p.at("RBRACE", "ARROW", "EOF") {
		if p.at("IDENT") && p.peek(1).Kind == "EQ" {
			slot := p.eat("IDENT", "").Value
			p.eat("EQ", "")
			arg := p.parseDimArg()
			namedDims = append(namedDims, NamedDim{Slot: slot, Arg: arg})
		} else {
			inDims = append(inDims, p.parseDimArg())
		}
	}
	if _, ok := p.match("ARROW"); ok {
		hasArrow = true
		for !p.at("RBRACE", "EOF") {
			outDims = append(outDims, p.parseDimArg())
		}
	}
	endTok := p.eat("RBRACE", "")
	return inDims, namedDims, outDims, hasArrow, endTok
}

func (p *parser) parseDimArg() DimArg {
	tok := p.cur()
	if tok.Kind == "LPAREN" {
		p.pos++
		var items []DimArg
		for !p.at("RPAREN", "EOF") {
			items = append(items, p.parseDimArg())
		}
		p.eat("RPAREN", "")
		return DimArg{Span: p.spanFrom(tok), Kind: "tuple", Items: items}
	}
	if tok.Kind == "STAR" {
		p.pos++
		return DimArg{Span: Span{tok.Line, tok.Col, tok.Line, tok.EndCol}, Kind: "star", Name: "*"}
	}
	ident := p.eat("IDENT", "expected axis name")
	if _, ok := p.match("OF"); ok {
		pack := p.parseDimArg()
		return DimArg{Span: p.spanFrom(tok), Kind: "pack_of", Name: ident.Value, Items: []DimArg{pack}}
	}
	return DimArg{Span: Span{ident.Line, ident.Col, ident.Line, ident.EndCol}, Kind: "ident", Name: ident.Value}
}

func (p *parser) parseIndexBrackets() ([]IndexItem, Token) {
	p.eat("LBRACK", "")
	var items []IndexItem
	for !p.at("RBRACK", "EOF") {
		items = append(items, p.parseIndexItem())
		p.match("COMMA")
	}
	endTok := p.eat("RBRACK", "")
	return items, endTok
}

func (p *parser) looksLikeIndexBind() bool {
	if p.at("IDENT") && p.peek(1).Kind == "EQ" {
		return true
	}
	if p.at("LPAREN") {
		depth := 0
		k := 0
		for {
			t := p.peek(k)
			if t.Kind == "EOF" {
				return false
			}
			if t.Kind == "LPAREN" {
				depth++
			} else if t.Kind == "RPAREN" {
				depth--
				if depth == 0 {
					return p.peek(k+1).Kind == "EQ"
				}
			} else if t.Kind != "IDENT" {
				return false
			}
			k++
		}
	}
	return false
}

func (p *parser) parseIndexItem() IndexItem {
	start := p.cur()
	if p.looksLikeIndexBind() {
		tgt := p.parseDimArg()
		p.eat("EQ", "")
		e := p.parseExpr()
		return IndexItem{Span: p.spanFrom(start), Target: &tgt, Expr: e}
	}
	e := p.parseExpr()
	return IndexItem{Span: e.GetSpan(), Target: nil, Expr: e}
}

func (p *parser) parsePrimary() Expr {
	tok := p.cur()
	switch tok.Kind {
	case "NUMBER":
		p.pos++
		return &Num{Span: Span{tok.Line, tok.Col, tok.Line, tok.EndCol}, Text: tok.Value}
	case "IDENT":
		p.pos++
		return &Name{Span: Span{tok.Line, tok.Col, tok.Line, tok.EndCol}, ID: tok.Value}
	case "BAR":
		p.pos++
		id := p.eat("IDENT", "expected a coordinate name, use abs(x) for absolute value")
		inner := &Name{Span: p.spanFrom(id), ID: id.Value}
		endTok := p.eat("BAR", "expected closing '|' after coordinate name, use abs(x) for absolute value")
		return &SizeExpr{Span: Span{tok.Line, tok.Col, endTok.Line, endTok.EndCol}, Expr: inner}
	case "LPAREN":
		return p.parseExprList(true)
	}
	p.addErr(tok, fmt.Sprintf("unexpected token %s (%q) in expression", tok.Kind, tok.Value))
	panic(syntaxAbort{})
}

func spanJoin(a, b Span) Span { return Span{a.Line, a.Col, b.EndLine, b.EndCol} }
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
