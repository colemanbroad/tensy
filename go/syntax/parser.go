package syntax

import (
	"fmt"
	"slices"
	"strings"
)

// Reductions are the builtin operators written op{i} x.
var Reductions = []string{"sum", "prod", "mean", "max", "min", "any", "all", "argmax", "argmin", "argsort"}

type parser struct {
	file *File
	toks []Token
	at   int
}

// Parse reads one file. After an error it continues at the next top-level line.
func Parse(path, src string) *File {
	toks, comments, err := Lex(path, src)
	f := &File{Path: path, Tokens: toks}
	if err != nil {
		f.Errors = append(f.Errors, err)
		return f
	}
	docs, notes := map[int]string{}, map[int]string{} // comments in front of a definition, and behind code
	for _, c := range comments {
		at := map[bool]map[int]string{true: docs, false: notes}[c.Col == 0]
		at[c.Line] = strings.TrimSpace(strings.TrimLeft(c.Text, "#"))
	}
	doc := func(line int) string {
		var out []string
		for line--; docs[line] != ""; line-- {
			out = append(out, docs[line])
		}
		slices.Reverse(out)
		return strings.Join(out, " ")
	}
	p := &parser{file: f, toks: toks}
	for p.peek().Kind != "end" {
		p.top(doc)
	}
	for i, x := range f.Indices {
		f.Indices[i].Doc = notes[x.Line]
	}
	return f
}

func (p *parser) top(doc func(int) string) {
	defer func() {
		if r := recover(); r != nil {
			e, ok := r.(*Error)
			if !ok {
				panic(r)
			}
			p.file.Errors = append(p.file.Errors, e)
			// Go on at the next line that starts a definition.
			for p.next(); p.peek().Kind != "end" && (p.peek().Kind != "name" || p.peek().Col > 0); {
				p.next()
			}
		}
	}()
	t := p.peek()
	switch {
	case t.Text == "type":
		r := p.record()
		r.Doc = doc(t.Line)
		p.file.Records = append(p.file.Records, r)
	case t.Text == "index":
		p.indices()
	case t.Kind == "name" && p.toks[p.at+1].Text == "(":
		fn := p.function()
		fn.Doc = doc(t.Line)
		p.file.Funcs = append(p.file.Funcs, fn)
	default:
		s := p.statement()
		if _, ok := s.(*Assert); ok || s == nil {
			p.fail(t, "expected a function, a type, a constant or an index block")
		}
		p.file.Consts = append(p.file.Consts, s)
	}
}

func (p *parser) peek() Token { return p.toks[p.at] }

func (p *parser) next() Token {
	t := p.toks[p.at]
	if t.Kind != "end" {
		p.at++
	}
	return t
}

func (p *parser) fail(t Token, format string, args ...any) {
	panic(&Error{Pos: t.Pos, Msg: fmt.Sprintf(format, args...)})
}

func (t Token) describe() string {
	switch t.Kind {
	case "line":
		return "end of line"
	case "indent", "dedent":
		return "change of indentation"
	case "end":
		return "end of file"
	case "contract":
		return "'*" + t.Text + "'"
	}
	return "'" + t.Text + "'"
}

func (p *parser) is(text string) bool {
	t := p.peek()
	return t.Text == text && (t.Kind == "op" || t.Kind == "name")
}

func (p *parser) accept(text string) bool {
	if p.is(text) {
		p.at++
		return true
	}
	return false
}

func (p *parser) expect(text string) Token {
	if !p.is(text) {
		p.fail(p.peek(), "expected '%s' but found %s", text, p.peek().describe())
	}
	return p.next()
}

func (p *parser) kind(kind, what string) Token {
	if p.peek().Kind != kind {
		p.fail(p.peek(), "expected %s but found %s", what, p.peek().describe())
	}
	return p.next()
}

func (p *parser) name(what string) Name {
	t := p.kind("name", what)
	if slices.Contains(Keywords, t.Text) {
		p.fail(t, "'%s' is a keyword", t.Text)
	}
	return Name{t.Pos, t.Text}
}

// ---- declarations ----

func (p *parser) record() *Record {
	p.expect("type")
	r := &Record{Name: p.name("a type name")}
	p.kind("line", "a new line and indented fields")
	p.kind("indent", "indented fields")
	for p.peek().Kind != "dedent" {
		names := []Name{p.name("a field name")}
		for !p.is(":") {
			names = append(names, p.name("a field name or ':'"))
		}
		p.expect(":")
		t := p.typ()
		if t.Elem == "" {
			p.fail(p.peek(), "a field needs an element type, as in [i]float")
		}
		for _, n := range names {
			r.Fields = append(r.Fields, Param{n, t})
		}
		p.kind("line", "end of line")
	}
	p.next()
	return r
}

// indices reads what each letter means, as in `c c0 : Channel`.
func (p *parser) indices() {
	p.expect("index")
	p.kind("line", "a new line and indented names")
	p.kind("indent", "indented names")
	for p.peek().Kind != "dedent" {
		first := len(p.file.Indices)
		for first == len(p.file.Indices) || p.peek().Kind == "name" {
			t := p.peek()
			n := p.name("the name of an index")
			if n.ID != Letter(n.ID) {
				p.fail(t, "%s means the same as %s, so declare it without primes", n.ID, Letter(n.ID))
			}
			p.file.Indices = append(p.file.Indices, Index{Name: n})
		}
		if p.accept(":") {
			tag := p.name("a tag such as Channel")
			for i := first; i < len(p.file.Indices); i++ {
				p.file.Indices[i].Tag = tag
			}
		}
		p.kind("line", "end of line")
	}
	p.next()
}

func (p *parser) typ() *Type {
	t := &Type{Pos: p.peek().Pos}
	if p.accept("[") {
		t.Shaped = true
		for !p.accept("]") {
			switch {
			case p.accept("..."):
				t.Rest = true
			case p.accept("("):
				t.Slots = append(t.Slots, Slot{Name: p.name("an index").ID, Many: true})
				p.expect(")")
			default:
				t.Slots = append(t.Slots, Slot{Name: p.name("an index").ID, Size: p.size()})
			}
		}
	}
	if p.accept("&") {
		n := p.name("an index")
		if p.accept(".") {
			t.Of, n = n, p.name("an index")
		}
		t.Elem = "&" + n.ID
	} else if p.peek().Kind == "name" {
		t.Elem = p.outside("a type").ID
	}
	return t
}

// size reads the length in [j<3 d] or x{e → (h<4 w)}, or gives nil. Other indices can follow, so it is a number or a name.
func (p *parser) size() Expr {
	if !p.accept("<") {
		return nil
	}
	if t := p.peek(); t.Kind == "num" {
		p.next()
		return &Num{t.Pos, t.Text}
	}
	n := p.name("a number, or a name such as n or x.p")
	x := Expr(&n)
	for p.accept(".") {
		n := p.name("a field or an index")
		x = &Field{n.Pos, x, n.ID}
	}
	return x
}

func (p *parser) function() *Func {
	fn := &Func{Name: p.name("a function name")}
	p.expect("(")
	for !p.accept(")") {
		q := Param{Name: p.name("a parameter")}
		if p.is("[") {
			q.Type = p.typ()
		} else if p.accept(":") {
			q.Type = p.typ()
			if q.Type.Elem == "" {
				p.fail(p.peek(), "expected an element type such as float")
			}
		}
		fn.Params = append(fn.Params, q)
		if !p.is(")") {
			p.expect(",")
		}
	}
	for more := p.accept("->"); more; more = p.accept(",") {
		t := p.typ()
		if fn.Results = append(fn.Results, t); !t.Shaped && t.Elem == "" {
			p.fail(p.peek(), "expected the type of a result, such as [i j] or float")
		}
	}
	if p.accept("=") {
		fn.Body = &Block{Result: p.exprs()}
		p.endLine()
	} else {
		fn.Body = p.block()
		fn.claims()
	}
	last := p.at - 1
	for p.toks[last].Kind == "dedent" {
		last--
	}
	fn.Last = p.toks[last].Line
	return fn
}

// claims moves what assertions say about the result out of the body, unless `out` is a parameter or another name there.
func (f *Func) claims() {
	own := slices.ContainsFunc(f.Params, func(p Param) bool { return p.ID == "out" })
	for _, st := range f.Body.Stmts {
		a, ok := st.(*Assign)
		own = own || ok && slices.ContainsFunc(a.Targets, func(n Name) bool { return n.ID == "out" })
	}
	var rest []Stmt
	for _, st := range f.Body.Stmts {
		a, ok := st.(*Assert)
		if !ok || own || !Mentions(a.Cond, "out") {
			rest = append(rest, st)
			continue
		}
		for _, c := range Conditions(a.Cond) {
			if Mentions(c, "out") {
				f.Claims = append(f.Claims, c)
			} else {
				rest = append(rest, &Assert{a.Pos, c})
			}
		}
	}
	f.Body.Stmts = rest
}

// ---- statements ----

func (p *parser) block() *Block {
	p.kind("line", "a new line and an indented body")
	p.kind("indent", "an indented body")
	b := &Block{}
	for p.peek().Kind != "dedent" {
		if b.Result != nil {
			p.fail(p.peek(), "the result must be the last line of the body")
		}
		start := p.at
		if s := p.statement(); s != nil {
			b.Stmts = append(b.Stmts, s)
			continue
		}
		p.at = start
		b.Result = p.exprs()
		p.endLine()
	}
	if b.Result == nil {
		p.fail(p.peek(), "the last line of a body must be an expression")
	}
	p.next()
	return b
}

// An expression can end with an indented block, which already consumed the line.
func (p *parser) endLine() {
	if p.toks[p.at-1].Kind != "dedent" {
		p.kind("line", "end of line")
	}
}

// statement returns nil when the line is an expression.
func (p *parser) statement() Stmt {
	t := p.peek()
	if p.accept("assert") {
		s := &Assert{t.Pos, p.expr()}
		p.endLine()
		return s
	}
	if t.Text == "for" || t.Text == "fold" || t.Text == "scan" || !p.assigns() {
		return nil
	}
	s := &Assign{Pos: t.Pos}
	for {
		if p.is("[") && len(s.Targets) == 0 {
			a := p.array().(*Array)
			s.Over = a.Over
			p.unpack(s, a, 0)
			break
		}
		s.Targets = append(s.Targets, p.name("a name"))
		if !p.accept(",") {
			break
		}
	}
	p.expect("=")
	s.Value = p.exprs()
	p.endLine()
	return s
}

// unpack takes the names from the left side of `[d: x, y] = a` or `[r c: [x, y], [z, w]] = a`.
func (p *parser) unpack(s *Assign, a *Array, depth int) {
	if depth == len(s.Sizes) {
		s.Sizes = append(s.Sizes, len(a.Items))
	}
	if len(a.Items) != s.Sizes[depth] {
		p.fail(Token{Pos: a.Pos}, "each row needs %d names, like the first one", s.Sizes[depth])
	}
	for _, x := range a.Items {
		if row, ok := x.(*Array); ok && row.Row {
			p.unpack(s, row, depth+1)
		} else if n, ok := x.(*Name); ok {
			s.Targets = append(s.Targets, *n)
		} else {
			p.fail(Token{Pos: x.At()}, "only names can stand on the left of =, as in [d: x, y] = a")
		}
	}
}

// assigns looks for `=` outside brackets on this line.
func (p *parser) assigns() bool {
	depth := 0
	for _, t := range p.toks[p.at:] {
		switch {
		case t.Kind == "line" || t.Kind == "end":
			return false
		case t.Kind != "op":
		case strings.Contains("([{", t.Text):
			depth++
		case strings.Contains(")]}", t.Text):
			depth--
		case t.Text == "=" && depth == 0:
			return true
		}
	}
	return false
}

// ---- expressions ----

// exprs reads `a, b` as a tuple.
func (p *parser) exprs() Expr {
	first := p.expr()
	if !p.is(",") {
		return first
	}
	t := &Tuple{first.At(), []Expr{first}}
	for p.accept(",") {
		t.Items = append(t.Items, p.expr())
	}
	return t
}

func (p *parser) expr() Expr {
	t := p.peek()
	x := p.binary(0)
	if p.accept("if") {
		c := p.binary(0)
		p.expect("else")
		return &If{t.Pos, c, x, p.expr()}
	}
	return x
}

// loop reads `for i: x`, `fold i with x = a: y` or `scan i with x = a: y`. The body extends as far
// as possible. A bound says how long an index is, as in `for b, i < 3, j < x.j: y`.
func (p *parser) loop() Expr {
	t := p.next()
	var over []string
	var sizes []Expr
	for first := 0; ; first = len(over) {
		for p.peek().Kind == "name" && !p.is("with") || first == len(over) {
			over, sizes = append(over, p.name("an index").ID), append(sizes, nil)
		}
		if at := p.peek(); p.accept("<") {
			if last := len(over) - 1; first < last {
				p.fail(at, "this bound is only for '%s'. Put a comma in front, as in `%s %s, %s < 3`", over[last], t.Text, strings.Join(over[first:last], " "), over[last])
			}
			sizes[first] = p.binary(4)
		}
		if !p.accept(",") {
			break
		}
	}
	if t.Text == "for" {
		if p.is("with") {
			p.fail(p.peek(), "`for` carries no values from step to step. Use fold or scan")
		}
		return &For{t.Pos, over, sizes, p.body()}
	}
	p.expect("with")
	if len(over) != 1 {
		p.fail(t, "a %s runs over one index", t.Text)
	}
	l := &Loop{Pos: t.Pos, Scan: t.Text == "scan", Over: over[0], Size: sizes[0]}
	for {
		l.Vars = append(l.Vars, p.name("a loop variable"))
		p.expect("=")
		l.Init = append(l.Init, p.expr())
		if !p.accept(",") {
			break
		}
	}
	l.Body = p.body()
	return l
}

// body reads what follows the header of a loop: one expression, or indented lines.
func (p *parser) body() *Block {
	p.expect(":")
	if p.peek().Kind == "line" {
		return p.block()
	}
	return &Block{Result: p.expr()}
}

var levels = [][]string{{"or"}, {"and"}, {"not"}, {"==", "!=", "<", "<=", ">", ">="}, {"+", "-"}, {"*", "/", "//", "%"}}

func (p *parser) binary(level int) Expr {
	if level == len(levels) {
		return p.unary()
	}
	t := p.peek()
	if level == 2 {
		if p.accept("not") {
			return &Unary{t.Pos, "not", p.binary(2)}
		}
		return p.binary(3)
	}
	x := p.binary(level + 1)
	var chain Expr
	for {
		op := p.peek()
		if op.Kind == "contract" && level == 5 {
			p.next()
			over := strings.Fields(op.Text)
			if len(over) == 0 {
				p.fail(op, "name the indices to contract, as in *{h c}")
			}
			x = &Contract{op.Pos, over, x, p.binary(level + 1)}
			continue
		}
		// A '-' after an indented block starts the next line's expression.
		done := p.toks[p.at-1].Kind == "dedent"
		if done || op.Kind != "op" && op.Kind != "name" || !slices.Contains(levels[level], op.Text) {
			if chain != nil {
				return chain
			}
			return x
		}
		p.next()
		y := p.binary(level + 1)
		if level != 3 {
			x = &Binary{op.Pos, op.Text, x, y}
			continue
		}
		// a < b < c means (a < b) and (b < c).
		link := Expr(&Binary{op.Pos, op.Text, x, y})
		if chain != nil {
			link = &Binary{op.Pos, "and", chain, link}
		}
		chain, x = link, y
	}
}

func (p *parser) unary() Expr {
	t := p.peek()
	if p.accept("-") {
		return &Unary{t.Pos, "-", p.unary()}
	}
	if t.Kind == "name" && slices.Contains(Reductions, t.Text) {
		p.next()
		if !p.accept("{") {
			p.fail(t, "name the indices to reduce, as in %s{i} x", t.Text)
		}
		r := &Reduce{Pos: t.Pos, Op: t.Text}
		for !p.accept("}") {
			r.Over = append(r.Over, p.name("an index").ID)
		}
		if len(r.Over) == 0 {
			p.fail(t, "name the indices to reduce, as in %s{i} x", t.Text)
		}
		if p.is("(") && !p.peek().Space {
			p.fail(p.peek(), "put a space after '}'. %s{…} applies to the whole product that follows", t.Text)
		}
		r.X = p.binary(5)
		return r
	}
	x := p.postfix()
	if op := p.peek(); p.accept("^") {
		return &Binary{op.Pos, "^", x, p.unary()}
	}
	return x
}

func (p *parser) postfix() Expr {
	x := p.primary()
	for {
		t := p.peek()
		switch {
		case p.accept("."):
			n := p.name("a field")
			x = &Field{n.Pos, x, n.ID}
		case p.accept("["):
			g := &Gather{Pos: t.Pos, X: x}
			for !p.accept("]") {
				n := p.name("an index, as in x[i=0]")
				p.expect("=")
				g.Items = append(g.Items, Item{n.Pos, n.ID, p.expr()})
				p.accept(",")
			}
			if len(g.Items) == 0 {
				p.fail(t, "name the index to select, as in x[i=0]")
			}
			x = g
		case p.is("{"):
			p.next()
			r := &Rename{Pos: t.Pos, X: x}
			slices := true // x{p[5:10]} keeps the name
			for !p.is("->") && !(slices && len(r.Items) > 0 && p.is("}")) {
				if n := p.peek(); n.Text == "}" || n.Text == "=" {
					p.fail(n, "a rename looks like x{old → new}, and a call like f{i}(x)")
				}
				it := Swap{Pos: p.peek().Pos}
				it.Old, _ = p.group(false)
				if it.Slice = p.accept("["); it.Slice {
					p.slice(&it)
				}
				it.New, it.Sizes, slices = it.Old, make([]Expr, len(it.Old)), slices && it.Slice
				r.Items = append(r.Items, it)
			}
			if x = r; p.accept("}") {
				continue
			}
			p.next()
			n := 0
			for ; !p.accept("}"); n++ {
				at := p.peek()
				if to, sizes := p.group(true); n < len(r.Items) {
					if r.Items[n].New, r.Items[n].Sizes = to, sizes; r.Items[n].Slice && len(to) > 1 {
						p.fail(at, "a slice gets one name, as in x{p[5:10] → q}")
					}
				}
			}
			if n != len(r.Items) || n == 0 {
				p.fail(t, "this renames %d indices to %d. Pair them up, as in x{i j → j i}, or join them, as in x{(h w) → e}", len(r.Items), n)
			}
		default:
			return x
		}
	}
}

// slice reads the ends of p[5:10], p[5:] or p[:10].
func (p *parser) slice(it *Swap) {
	if !p.is(":") {
		it.From = p.expr()
	}
	if !p.accept(":") || len(it.Old) > 1 {
		p.fail(p.peek(), "a slice looks like x{p[5:10]}, and one entry like x[p=5]")
	}
	if !p.is("]") {
		it.To = p.expr()
	}
	p.expect("]")
}

// group reads i or (h w). The new indices of a split can have lengths, as in (h<4 w).
func (p *parser) group(sized bool) (out []string, sizes []Expr) {
	if !p.accept("(") {
		return []string{p.name("an index").ID}, []Expr{nil}
	}
	for !p.accept(")") {
		out, sizes = append(out, p.name("an index").ID), append(sizes, nil)
		if sized {
			sizes[len(sizes)-1] = p.size()
		}
	}
	return out, sizes
}

func (p *parser) primary() Expr {
	t := p.peek()
	switch {
	case p.is("for") || p.is("fold") || p.is("scan"):
		return p.loop()
	case t.Kind == "num":
		p.next()
		return &Num{t.Pos, t.Text}
	case p.accept("("):
		x := p.exprs()
		p.expect(")")
		return x
	case p.is("["):
		return p.array()
	case t.Kind == "name":
		// A field cannot be called, so muon.adam(x) is a function of another file.
		if p.toks[p.at+1].Text == "." && p.toks[p.at+2].Kind == "name" && p.binds(p.at+3) {
			c := &Call{Pos: t.Pos, Fn: p.outside("a function")}
			p.lists(c)
			return c
		}
		n := p.name("a value")
		if (n.ID == "grad" || n.ID == "value_and_grad") && p.accept("{") {
			c := &Call{Pos: t.Pos, Grad: n.ID, Wrt: p.name("a parameter")}
			p.expect("}")
			p.expect("(")
			c.Fn = p.outside("a function")
			p.expect(")")
			p.arguments(c)
			return c
		}
		if p.binds(p.at) {
			c := &Call{Pos: t.Pos, Fn: n}
			p.lists(c)
			return c
		}
		return &n
	}
	p.fail(t, "expected an expression but found %s", t.describe())
	return nil
}

// array reads [d: 1, 2] or [i d: [1, 2], [3, 4]]. The names say how deep the brackets go.
func (p *parser) array() Expr {
	t := p.peek()
	p.expect("[")
	var over []string
	for p.peek().Kind == "name" {
		over = append(over, p.name("an index").ID)
	}
	if len(over) == 0 || !p.accept(":") {
		p.fail(t, "name the indices of an array, as in [d: 1, 2] or [i d: [1, 2], [3, 4]]")
	}
	return p.items(t, over)
}

// items reads the rest of [d: a, b], or of a row in an array over several indices.
func (p *parser) items(from Token, over []string) *Array {
	a := &Array{Pos: from.Pos, Over: over}
	for !p.accept("]") {
		if t := p.peek(); len(over) == 1 {
			a.Items = append(a.Items, p.expr())
		} else if p.accept("[") {
			row := p.items(t, over[1:])
			row.Row = true
			a.Items = append(a.Items, row)
		} else {
			p.fail(t, "an array over %s needs a row in brackets here. If the items are tensors themselves, name only the new index, as in [%s: a, b]", strings.Join(over, " "), over[0])
		}
		if !p.is("]") {
			p.expect(",")
		}
	}
	if len(a.Items) == 0 {
		p.fail(from, "an array needs at least one item")
	}
	return a
}

// outside reads the name of a function or type, with its file in front if that is another one.
func (p *parser) outside(what string) Name {
	n := p.name(what)
	if !p.accept(".") {
		return n
	}
	last := p.name(what)
	last.ID = n.ID + "." + last.ID
	p.file.Outside = append(p.file.Outside, last)
	return last
}

// binds tells whether the arguments of a call start at a token, as in f(x) and f{i → j}(x), but not in x{i → j}.
func (p *parser) binds(at int) bool {
	if p.toks[at].Text == "{" {
		at += 1 + slices.IndexFunc(p.toks[at:], func(t Token) bool { return t.Text == "}" || t.Kind == "line" || t.Kind == "end" })
		if p.toks[at-1].Text != "}" {
			return false
		}
	}
	return p.toks[at].Text == "("
}

// lists reads the indices of a call, if it lists some, and its arguments.
func (p *parser) lists(c *Call) {
	if p.accept("{") {
		for !p.accept("}") {
			if p.accept("->") {
				c.Out = [][]string{}
				continue
			}
			if over, _ := p.group(false); c.Out != nil {
				c.Out = append(c.Out, over)
			} else {
				c.In = append(c.In, over)
			}
		}
	}
	p.arguments(c)
}

func (p *parser) arguments(c *Call) {
	p.expect("(")
	for !p.accept(")") {
		if p.peek().Kind == "name" && p.toks[p.at+1].Text == "=" {
			c.Fields = append(c.Fields, p.name("a field"))
			p.next()
		}
		c.Args = append(c.Args, p.expr())
		if !p.is(")") {
			p.expect(",")
		}
	}
	if len(c.Fields) > 0 && len(c.Fields) != len(c.Args) {
		p.fail(p.toks[p.at-1], "name every field of the record")
	}
}
