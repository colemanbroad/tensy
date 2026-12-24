package syntax

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
)

type fact struct {
	size bool
	elem string
	axes []string
	data []string
}

func numeric(t string) bool {
	return slices.Contains([]string{"int", "float"}, t)
}
func Literal(e Expr) string {
	switch v := e.(type) {
	case *Num:
		return v.Text
	case *Unary:
		if n, ok := v.Operand.(*Num); ok && v.Op == "-" {
			return "-" + n.Text
		}
	}
	return ""
}
func (p *parser) problem(s Span, msg string) {
	p.errors = append(p.errors, ParseError{s.Line, s.Col, msg})
}

func (p *parser) resolve(prog *Program) {
	bases := map[string]string{}
	used := map[string]bool{}
	var fn *FuncDef
	var collect func(Expr) Expr
	collect = func(e Expr) Expr {
		if call, ok := e.(*CallExpr); ok && fn != nil {
			target := call.Callee
			switch callee := target.(type) {
			case *DimBind:
				target = callee.Callee
			case *CallExpr: // grad{p}(loss)(...) depends on the loss function.
				if len(callee.Args) > 0 {
					target = callee.Args[0]
				}
			}
			if name, ok := target.(*Name); ok {
				fn.Callees = append(fn.Callees, name.ID)
			}
		}
		if l, ok := e.(*LoopExpr); ok && l.Bound == nil {
			used[l.AxisVar] = true
		}
		if b, ok := e.(*Broadcast); ok {
			for _, a := range b.Axes {
				used[a] = true
			}
		}
		if r, ok := e.(*ReduceExpr); ok {
			for _, d := range r.Dims {
				for _, a := range d.Expand() {
					used[a] = true
				}
			}
		}
		children(e, collect)
		return e
	}
	var scan func([]Stmt)
	scan = func(stmts []Stmt) {
		for _, st := range stmts {
			rewriteStmt(st, collect)
			switch s := st.(type) {
			case *AssignStmt:
				if lhs, ok := s.Target.(*IndexExpr); ok {
					for _, item := range lhs.Items {
						if id, ok := item.Expr.(*Name); ok {
							used[id.ID] = true
						}
					}
				}
			case *FuncDef:
				for _, p := range s.Params {
					shape := p.Shape
					if p.TypeExpr != nil {
						shape = p.TypeExpr.Shape
						if target, ok := strings.CutPrefix(p.TypeExpr.Elem, "&"); ok {
							used[target] = true
						}
					}
					for _, a := range shape.FlatItems() {
						used[a.Name] = true
					}
				}
				fn = s
				scan(s.Body)
				fn = nil
			case *TypeDef:
				if s.Base != "" {
					if !numeric(s.Base) || numeric(s.Name) || bases[s.Name] != "" {
						p.problem(s.Span, "expected a fresh nominal type with a numeric base")
					}
					bases[s.Name] = s.Base
				}

			}
		}
	}
	scan(prog.Stmts)
	global := map[string]fact{}
	prog.Stmts = p.scope(prog.Stmts, nil, global, bases, used)
	for _, st := range prog.Stmts {
		if fn, ok := st.(*FuncDef); ok {
			fn.Body = p.scope(fn.Body, fn, maps.Clone(global), bases, nil)
		}
	}
}
func storage(t string, bases map[string]string) string {
	if b := bases[t]; b != "" {
		return b
	}
	return t
}
func (p *parser) typed(v *Typed, facts map[string]fact, bases map[string]string) fact {
	ty := v.Type
	dims := ty.Shape.FlatItems()
	ref := strings.HasPrefix(ty.Elem, "&")
	elem := ty.Elem
	var target fact
	if ref {
		target = facts[elem[1:]]
		elem = target.elem
		if storage(elem, bases) != "int" {
			p.problem(v.Span, "expected an integer reference target")
		}
		if len(target.axes) == 1 && len(dims) == 1 && dims[0].Kind == "number" {
			parent := target.axes[0]
			if size := facts[parent].data; len(size) == 1 && size[0] == dims[0].Name {
				dims[0].Kind, dims[0].Name = "ident", parent
				ty.Shape.Groups = [][]AxisItem{dims}
			}
		}
	}
	v.Storage = storage(elem, bases)
	f := fact{elem: ty.Elem, data: v.Values}
	for _, d := range dims {
		f.axes = append(f.axes, d.Name)
	}
	for _, a := range target.axes {
		if !slices.Contains(f.axes, a) {
			p.problem(v.Span, "reference requires parent "+a)
		}
	}
	if !numeric(v.Storage) {
		p.problem(v.Span, "expected numeric type")
		return f
	}
	if v.Values != nil {
		if len(dims) != 1 {
			p.problem(v.Span, "literal rank disagrees with declared shape")
		} else {
			size := ""
			if dims[0].Kind == "number" {
				size = dims[0].Name
			} else if data := facts[dims[0].Name].data; len(data) == 1 {
				size = data[0]
			}
			if size != "" && size != strconv.Itoa(len(v.Values)) {
				p.problem(v.Span, "expected "+size+" elements")
			}
		}
	} else if x := Literal(v.Value); x != "" {
		f.data = []string{x}
		if len(dims) != 0 {
			p.problem(v.Span, "literal rank disagrees with declared shape")
		}
	} else {
		return f
	}
	for i, x := range f.data {
		if v.Storage[0] == 'f' {
			continue
		}
		n, err := strconv.ParseInt(x, 10, 64)
		if err != nil {
			p.problem(v.Span, x+" out of range for "+v.Storage)
		} else if ref {
			j := i
			if len(target.axes) == 0 {
				j = 0
			}
			var bound int64
			if j < len(target.data) {
				bound, _ = strconv.ParseInt(target.data[j], 10, 64)
			}
			if n < 0 || n >= bound {
				p.problem(v.Span, fmt.Sprintf("invalid %s coordinate %s at row %d", ty.Elem, x, i))
			}
		}
	}
	return f
}

func (p *parser) scope(stmts []Stmt, fn *FuncDef, facts map[string]fact, bases map[string]string, used map[string]bool) []Stmt {
	axes := map[string]bool{}
	defs := map[string]int{}
	initialized := map[string]bool{}
	shape := func(spec *AxisSpec) {
		for _, a := range spec.FlatItems() {
			if a.Kind == "ident" {
				axes[a.Name] = true
			} else if a.Kind == "tuple" && len(a.Items) == 1 {
				axes[a.Items[0].Name] = true
			}
		}
	}
	var params []*Param
	if fn != nil {
		params = fn.Params
		if fn.ReturnType != nil {
			shape(fn.ReturnType.Shape)
		}
	}
	for _, arg := range params {
		defs[arg.Name] = 0
		shape(arg.Shape)
		if arg.TypeExpr != nil {
			shape(arg.TypeExpr.Shape)
			if target, ok := strings.CutPrefix(arg.TypeExpr.Elem, "&"); ok {
				axes[target] = true
			}
		}
	}
	for _, st := range stmts {
		switch s := st.(type) {
		case *TypeDef:
			for _, d := range s.Fields {
				shape(d.TypeExpr.Shape)
			}
		case *TypeDecl:
			shape(s.TypeExpr.Shape)
		case *AssignStmt:
			if lhs, ok := s.Target.(*IndexExpr); ok {
				nm, ok := lhs.Tensor.(*Name)
				if !ok || len(lhs.Items) == 0 {
					p.problem(lhs.Span, "expected a tensor name and bare indices on the left")
					continue
				}
				var dims []string
				for _, it := range lhs.Items {
					id, ok := it.Expr.(*Name)
					if !ok || it.Target != nil {
						p.problem(lhs.Span, "expected bare indices")
						continue
					}
					dims = append(dims, id.ID)
				}
				s.Target = nm
				s.Value = &Broadcast{Span: s.Span, Axes: dims, Names: dims, Body: s.Value}
			}
			if n, ok := s.Target.(*Name); ok {
				defs[n.ID] = n.Span.Line
				if used[n.ID] {
					axes[n.ID] = true
				}
			} else if tuple, ok := s.Target.(*TupleExpr); ok {
				for _, item := range tuple.Items {
					if n, ok := item.(*Name); ok {
						defs[n.ID] = n.Span.Line
					}
				}
			}
			if v, ok := s.Value.(*Typed); ok {
				shape(v.Type.Shape)
				if strings.HasPrefix(v.Type.Elem, "&") {
					axes[v.Type.Elem[1:]] = true
				}
			}
		}
		var collect func(Expr) Expr
		collect = func(e Expr) Expr {
			if call, ok := e.(*CallExpr); ok {
				if target, ok := call.Callee.(*DimBind); ok {
					if name, ok := target.Callee.(*Name); ok && name.ID != "grad" && name.ID != "value_and_grad" {
						mark := func(d DimArg) {
							for _, a := range d.Expand() {
								axes[a] = true
							}
						}
						for _, arg := range target.InDims {
							mark(arg)
						}
						for _, named := range target.NamedDims {
							mark(named.Arg)
						}
					}
				}
				if name, ok := call.Callee.(*Name); ok && name.ID == "ravel" {
					for _, arg := range call.Args {
						if id, ok := arg.(*Name); ok {
							axes[id.ID] = true
						}
					}
				}
			}
			if op, ok := e.(*Contract); ok {
				for _, a := range op.Axes {
					axes[a] = true
				}
			}
			if ix, ok := e.(*IndexExpr); ok {
				for _, item := range ix.Items {
					if item.Target == nil {
						p.problem(item.Span, "name the index to select, as in x[i=0]. Use a conditional to mask entries")
						continue
					}
					for _, a := range item.Target.Expand() {
						axes[a] = true
					}
				}
			}
			if op, ok := e.(*AxisOp); ok {
				for _, item := range op.Ops {
					for _, a := range item.Target.Expand() {
						axes[a] = true
					}
				}
			}
			if l, ok := e.(*LoopExpr); ok && l.Bound == nil {
				axes[l.AxisVar] = true
			}
			if red, ok := e.(*ReduceExpr); ok {
				for _, d := range red.Dims {
					if d.Kind == "ident" || d.Kind == "tuple" {
						for _, a := range d.Expand() {
							axes[a] = true
						}
					}
				}
			}
			if b, ok := e.(*Broadcast); ok {
				for _, a := range b.Axes {
					axes[a] = true
				}
			}
			children(e, collect)
			return e
		}
		rewriteStmt(st, collect)
	}
	// A scalar argument supplies its own length when used as an index.
	lengths := map[string]bool{}
	for _, arg := range params {
		ty := arg.TypeExpr
		if axes[arg.Name] && ty != nil && ty.Shape == nil && storage(ty.Elem, bases) == "int" {
			arg.IsLength = true
			lengths[arg.Name] = true
		}
	}
	selections := map[string]bool{}
	var result []Stmt
	domain := func(t *TypeExpr) Expr {
		if bases[t.Elem] != "" {
			return &Name{Span: t.Span, ID: t.Elem}
		}
		return nil
	}
	for _, st := range stmts {
		switch s := st.(type) {
		case *TypeDecl:
			ty := s.TypeExpr
			if storage(ty.Elem, bases) == "int" {
				f := fact{elem: ty.Elem, size: true}
				for _, a := range ty.Shape.FlatItems() {
					if a.Kind != "ident" || a.Domain != nil || slices.Contains(f.axes, a.Name) {
						p.problem(a.Span, "expected distinct parent names")
					}
					f.axes = append(f.axes, a.Name)
				}
				for _, n := range s.Names {
					axes[n] = true
					facts[n] = f
				}
				st = &DomainDecl{Span: s.Span, Names: s.Names, Domain: domain(ty), ExtentType: &TypeExpr{Span: ty.Span, Shape: ty.Shape, Elem: "int"}}
			}
		case *AssignStmt:
			n, ok := s.Target.(*Name)
			if !ok {
				break
			}
			if lengths[n.ID] {
				p.problem(s.Span, "cannot rebind input index '"+n.ID+"'")
			}
			if v, ok := s.Value.(*Typed); ok {
				f := p.typed(v, facts, bases)
				facts[n.ID] = f
				initialized[n.ID] = true
				if axes[n.ID] {
					if v.Storage != "int" || strings.HasPrefix(f.elem, "&") {
						p.problem(s.Span, "expected integer lengths")
					}
					for _, x := range f.data {
						if strings.HasPrefix(x, "-") && x != "-0" {
							p.problem(s.Span, "length must be nonnegative")
							break
						}
					}
					d := &DomainDecl{Span: s.Span, Names: []string{n.ID}, Domain: domain(v.Type)}
					if len(f.axes) == 0 {
						d.SizeExpr = v.Value
					} else {
						d.ExtentType = &TypeExpr{Span: v.Type.Span, Shape: v.Type.Shape, Elem: "int"}
					}
					result = append(result, d)
				}
			} else {
				if ix, ok := s.Value.(*IndexExpr); ok && len(ix.Items) == 1 {
					if src, ok := ix.Tensor.(*Name); ok && ix.Items[0].Target != nil {
						parent := facts[src.ID]
						if parent.data == nil && slices.Contains(parent.axes, ix.Items[0].Target.Name) {
							selections[n.ID] = true
							axes[n.ID] = true
						}
					}
				}
				if _, exists := facts[n.ID]; exists && used != nil && axes[n.ID] {
					p.problem(s.Span, "cannot rebind an extent")
				}
				if axes[n.ID] && strings.HasPrefix(Literal(s.Value), "-") {
					p.problem(s.Span, "length must be nonnegative")
				}
				f := fact{elem: "int", size: axes[n.ID]}
				if x := Literal(s.Value); x != "" {
					f.data = []string{x}
				}
				facts[n.ID] = f
				if axes[n.ID] && !selections[n.ID] {
					st = &DomainDecl{Span: s.Span, Names: []string{n.ID}, SizeExpr: s.Value}
				}
			}
		}
		result = append(result, st)
	}
	bound := map[string]string{}
	loopVars := map[string]bool{}
	visible := map[string]bool{}
	var visit func(Expr) Expr
	visit = func(e Expr) Expr {
		switch v := e.(type) {
		case *SizeExpr:
			n := v.Expr.(*Name)
			if bound[n.ID] != n.ID {
				replacement := n.ID
				if a := bound[n.ID]; a != "" {
					replacement = a
				}
				if p.formatEdits != nil && v.Span.Line == v.Span.EndLine {
					p.formatEdits[v.Span] = replacement
				} else {
					p.problem(v.Span, "|"+n.ID+"| needs a coordinate named "+n.ID+". Read "+replacement+" for the length outside its binder")
				}
			}
			return v
		case *Name:
			if a := bound[v.ID]; a != "" {
				if loopVars[a] {
					return &Name{Span: v.Span, ID: a}
				}
				return &Coordinate{Span: v.Span, ID: a}
			}
			if visible[v.ID] {
				return v
			}
			line, defined := defs[v.ID]
			if fn != nil && line >= v.Span.Line {
				fn.ForwardReads = true
			}
			if len(bound) > 0 && line >= v.Span.Line && !axes[v.ID] {
				p.problem(v.Span, "not yet defined. Use scan for a recurrence")
			}
			if (axes[v.ID] || facts[v.ID].size) && !initialized[v.ID] && (!defined || line != 0) {
				return &SizeExpr{Span: v.Span, Expr: v}
			}
		case *Block:
			old := visible
			visible = maps.Clone(old)
			for i := range v.Bindings {
				b := &v.Bindings[i]
				if bound[b.Name] != "" {
					p.problem(b.Span, "cannot rebind coordinate '"+b.Name+"'")
				}
				b.Init = visit(b.Init)
				visible[b.Name] = true
			}
			v.Result = visit(v.Result)
			visible = old
			return v
		case *Broadcast:
			old := bound
			bound = maps.Clone(old)
			for i, a := range v.Axes {
				name := v.Names[i]
				if old[name] != "" || slices.Contains(slices.Collect(maps.Values(old)), a) {
					p.problem(v.Span, "coordinate already bound")
				}
				if _, ok := defs[name]; name != a && (ok || axes[name]) {
					p.problem(v.Span, "coordinate alias hides an existing name")
				}
				bound[name] = a
			}
			v.Body = visit(v.Body)
			bound = old
			return v
		case *ReduceExpr:
			old := bound
			bound = maps.Clone(old)
			var dims []string
			for _, d := range v.Dims {
				if d.Kind == "tuple" || d.Kind == "ident" {
					for _, a := range d.Expand() {
						if old[a] != "" {
							p.problem(v.Span, "coordinate already bound")
						}
						dims = append(dims, a)
						bound[a] = a
					}
				}
			}
			v.Body = visit(v.Body)
			bound = old
			if _, ok := v.Body.(*Num); ok && len(dims) > 0 {
				v.Body = &Broadcast{Span: v.Span, Axes: dims, Names: dims, Body: v.Body}
			}
			return v
		case *CallExpr:
			if name, ok := v.Callee.(*Name); ok && name.ID == "ravel" {
				return v // ravel takes index names, not their lengths.
			}
		case *LoopExpr:
			v.Bound = visit(v.Bound)
			for i := range v.Binds {
				v.Binds[i].Init = visit(v.Binds[i].Init)
			}
			old := bound
			bound = maps.Clone(old)
			bound[v.AxisVar] = v.AxisVar
			// Ordered loops supply their coordinate through the loop variable.
			wasLoop := loopVars[v.AxisVar]
			loopVars[v.AxisVar] = true
			for i, st := range v.Body {
				if a, ok := st.(*AssignStmt); ok {
					if nm, ok := a.Target.(*Name); ok && axes[nm.ID] {
						st = &DomainDecl{Span: a.Span, Names: []string{nm.ID}, SizeExpr: a.Value}
						v.Body[i] = st
					}
				}
				rewriteStmt(st, visit)
			}
			loopVars[v.AxisVar] = wasLoop
			bound = old
			return v
		}
		children(e, visit)
		return e
	}
	for _, s := range result {
		if as, ok := s.(*AssignStmt); ok {
			if nm, ok := as.Target.(*Name); ok && selections[nm.ID] {
				if ix, ok := as.Value.(*IndexExpr); ok {
					for i := range ix.Items {
						ix.Items[i].Expr = visit(ix.Items[i].Expr)
					}
					continue
				}
			}
		}
		rewriteStmt(s, visit)
	}
	return result
}
func rewriteStmt(s Stmt, f func(Expr) Expr) {
	switch v := s.(type) {
	case *DomainDecl:
		v.SizeExpr = f(v.SizeExpr)
	case *ExprStmt:
		v.Expr = f(v.Expr)
	case *AssertStmt:
		v.Expr = f(v.Expr)
	case *LogStmt:
		v.Value = f(v.Value)
		v.Cond = f(v.Cond)
	case *AssignStmt:
		v.Value = f(v.Value)
	}
}
func children(e Expr, f func(Expr) Expr) {
	switch v := e.(type) {
	case *Block:
		for i := range v.Bindings {
			v.Bindings[i].Init = f(v.Bindings[i].Init)
		}
		v.Result = f(v.Result)
	case *Broadcast:
		v.Body = f(v.Body)
	case *ReduceExpr:
		v.Body = f(v.Body)
	case *LoopExpr:
		v.Bound = f(v.Bound)
		for i := range v.Binds {
			v.Binds[i].Init = f(v.Binds[i].Init)
		}
		for _, st := range v.Body {
			rewriteStmt(st, f)
		}
	case *Typed:
		v.Value = f(v.Value)
	case *Unary:
		v.Operand = f(v.Operand)
	case *Binary:
		v.Left = f(v.Left)
		v.Right = f(v.Right)
	case *Contract:
		v.Left = f(v.Left)
		v.Right = f(v.Right)
	case *IfExpr:
		v.Cond = f(v.Cond)
		v.ThenExpr = f(v.ThenExpr)
		v.ElseExpr = f(v.ElseExpr)
	case *IndexExpr:
		v.Tensor = f(v.Tensor)
		for i := range v.Items {
			v.Items[i].Expr = f(v.Items[i].Expr)
		}
	case *MemberExpr:
		v.Obj = f(v.Obj)
	case *TupleExpr:
		for i := range v.Items {
			v.Items[i] = f(v.Items[i])
		}
	case *CallExpr:
		for i := range v.Args {
			v.Args[i] = f(v.Args[i])
		}
	case *StructLit:
		for i := range v.Fields {
			v.Fields[i].Value = f(v.Fields[i].Value)
		}
	case *AxisOp:
		v.Tensor = f(v.Tensor)
		v.Constraint = f(v.Constraint)
	}
}

// Remove only delimiters enclosing a complete statement value. Keeping
// the two edits separate lets size simplifications inside the tuple compose.
func (p *parser) simplifyTuple(begin int, expr Expr) {
	start := p.tokens[begin]
	t, ok := expr.(*TupleExpr)
	if !ok || len(t.Items) < 2 || t.Span != p.spanFrom(start) || t.Span.Line != t.Span.EndLine {
		return
	}
	last := p.pos - 2
	if p.tokens[last].Kind == "COMMA" {
		last--
	}
	p.formatEdits[Span{start.Line, start.Col, start.Line, p.tokens[begin+1].Col}] = ""
	p.formatEdits[Span{start.Line, p.tokens[last].EndCol, start.Line, t.Span.EndCol}] = ""
}

// FormatEdits identifies redundant tuple parentheses and size bars in context.
func FormatEdits(source string) map[Span]string {
	p := newParser(source, "")
	p.formatEdits = map[Span]string{}
	prog := p.parseProgram()
	if len(p.errors) != 0 {
		return nil
	}
	if strings.Contains(source, "|") {
		p.resolve(prog)
	}
	return p.formatEdits
}
