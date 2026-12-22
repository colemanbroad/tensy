package check

import (
	"fmt"
	"slices"

	"tensy/syntax"
)

// Each derived index records which input extents contributed to it. Only
// the final expression can transfer a changed binding to the next scope.
type extentScope struct {
	indexValues    map[indexSelection]string
	references     map[string][]string
	reportedCycles map[string]bool
	bounds         map[string]bool
	selections     map[string]selection
	versions       map[string]int
	derived        map[string][]string
	result         syntax.Expr
}

func (c *checker) newExtentScope(body []syntax.Stmt, path string, report bool) *extentScope {
	scope := &extentScope{
		indexValues: map[indexSelection]string{},
		references:  map[string][]string{}, reportedCycles: map[string]bool{}, bounds: map[string]bool{},
		derived: map[string][]string{}, selections: map[string]selection{}, versions: map[string]int{},
	}
	if len(body) > 0 {
		if last, ok := body[len(body)-1].(*syntax.ExprStmt); ok {
			scope.result = last.Expr
		}
	}
	values := map[string][]string{}
	bind := func(name string, expr syntax.Expr) {
		if expr == nil {
			return
		}
		refs := sizeRefs(expr, values)
		scope.references[name] = refs
		if _, copySize := expr.(*syntax.SizeExpr); !copySize {
			for _, source := range refs {
				scope.record(name, source)
			}
		}
		if report && scope.bounds[name] {
			c.addErr(path, expr.GetSpan(), fmt.Sprintf("cannot rebind the extent of '%s' in this scope", name))
		}
		scope.bounds[name] = true
	}
	for _, st := range body {
		switch s := st.(type) {
		case *syntax.DomainDecl:
			for _, name := range s.Names {
				bind(name, s.SizeExpr)
			}
		case *syntax.AssignStmt:
			if n, ok := s.Target.(*syntax.Name); ok {
				values[n.ID] = sizeRefs(s.Value, values)
			}
		}
	}
	return scope
}

// Follow explicit size reads through expressions and earlier value bindings.
func sizeRefs(expr syntax.Expr, values map[string][]string) []string {
	var refs []string
	var visit func(syntax.Expr)
	visit = func(expr syntax.Expr) {
		switch x := expr.(type) {
		case *syntax.SizeExpr:
			if n, ok := x.Expr.(*syntax.Name); ok {
				refs = append(refs, n.ID)
			}
		case *syntax.Name:
			refs = append(refs, values[x.ID]...)
		case *syntax.Binary:
			visit(x.Left)
			visit(x.Right)
		case *syntax.Contract:
			visit(x.Left)
			visit(x.Right)
		case *syntax.Unary:
			visit(x.Operand)
		case *syntax.ReduceExpr:
			visit(x.Body)
		case *syntax.AxisOp:
			visit(x.Tensor)
		case *syntax.MemberExpr:
			visit(x.Obj)
		case *syntax.IndexExpr:
			visit(x.Tensor)
			for _, item := range x.Items {
				visit(item.Expr)
			}
		case *syntax.IfExpr:
			visit(x.Cond)
			visit(x.ThenExpr)
			visit(x.ElseExpr)
		case *syntax.CallExpr:
			for _, arg := range x.Args {
				visit(arg)
			}
		}
	}
	visit(expr)
	return dedup(refs)
}

func (s *extentScope) record(name, source string) {
	// Returning to a skip tensor's existing resolution is a constraint.
	origins := append(s.derived[name], source)
	for _, ancestor := range s.derived[source] {
		if ancestor != name {
			origins = append(origins, ancestor)
		}
	}
	s.derived[name] = dedup(origins)
}

func (c *checker) recordExtent(expr syntax.Expr, name, source, path string, report bool) {
	c.extents.record(name, source)
	if report && name == source && expr != c.extents.result {
		c.addErr(path, expr.GetSpan(), fmt.Sprintf("cannot change the extent of '%s' in this scope; use a fresh output index", name))
	}
}

// Only a direct call with a declared, fixed-rank result can supply carry names.
func (c *checker) stepSignature(loop *syntax.LoopExpr) (*FuncInfo, []string) {
	if loop.Mode != "index" || len(loop.Binds) != 1 || len(loop.Body) != 1 {
		return nil, nil
	}
	stmt, ok := loop.Body[0].(*syntax.ExprStmt)
	if !ok {
		return nil, nil
	}
	call, ok := stmt.Expr.(*syntax.CallExpr)
	if !ok {
		return nil, nil
	}
	name, ok := call.Callee.(*syntax.Name)
	if !ok {
		return nil, nil
	}
	fn := c.an.Funcs[name.ID]
	if fn == nil || len(fn.PackDims) > 0 || fn.Node.ReturnType == nil || fn.ReturnShape == nil || fn.ReturnShape.HasEllipsis || len(fn.ReturnShape.SubShapes) > 0 || len(fn.ParamShapes) != len(call.Args) {
		return nil, nil
	}
	var slots []string
	for i, arg := range call.Args {
		n, ok := arg.(*syntax.Name)
		if !ok || n.ID != loop.Binds[0].Name {
			continue
		}
		p := fn.ParamShapes[i]
		if slots != nil || p.HasEllipsis || len(p.Axes) == 0 || len(p.Axes) != len(fn.ReturnShape.Axes) {
			return nil, nil
		}
		slots = p.Axes
	}
	if slots == nil {
		return nil, nil
	}
	return fn, slots
}

// The order of operands in a computed seed must not decide carry order.
func (c *checker) declaredSeed(name string, rank int) bool {
	line, local := c.extents.versions[name]
	if !local {
		for _, p := range c.currentFunc.Node.Params {
			if p.Name == name {
				return true
			}
		}
		return false
	}
	for _, stmt := range c.currentFunc.Node.Body {
		s, ok := stmt.(*syntax.AssignStmt)
		if !ok || s.Span.Line != line {
			continue
		}
		target, ok := s.Target.(*syntax.Name)
		if !ok || target.ID != name {
			continue
		}
		call, ok := s.Value.(*syntax.CallExpr)
		if !ok {
			return false
		}
		callee := call.Callee
		if b, ok := callee.(*syntax.DimBind); ok {
			callee = b.Callee
		}
		n, ok := callee.(*syntax.Name)
		if !ok {
			return false
		}
		fn := c.an.Funcs[n.ID]
		return fn != nil && fn.Node.ReturnType != nil && fn.ReturnShape != nil && len(fn.PackDims) == 0 &&
			!fn.ReturnShape.HasEllipsis && len(fn.ReturnShape.Axes) == rank
	}
	return false
}

// Shared names must stay in one position across all three patterns.
func scanSlots(seed *Shape, slots, result []string, fresh func(string) bool) bool {
	if seed == nil || seed.HasEllipsis || hasAnonymous(seed) || len(seed.SubShapes) > 0 || len(seed.Axes) != len(slots) || slices.Equal(seed.Axes, slots) {
		return false
	}
	positions := map[string]int{}
	for i, slot := range slots {
		source, target := seed.Axes[i], result[i]
		for _, axis := range []string{source, slot, target} {
			if j, ok := positions[axis]; ok && j != i {
				return false
			}
			positions[axis] = i
		}
		if source == slot && slot == target {
			continue
		}
		if source == slot || target == slot || !fresh(slot) {
			return false
		}
	}
	return true
}

// A seed rename alone can initialize a fixed-shape scan. A step that
// explicitly rebinds the fresh name supplies a length at each iteration.
func scanOutputs(loop *syntax.LoopExpr) map[string]bool {
	if len(loop.Body) == 0 {
		return nil
	}
	last, ok := loop.Body[len(loop.Body)-1].(*syntax.ExprStmt)
	if !ok {
		return nil
	}
	call, ok := last.Expr.(*syntax.CallExpr)
	if !ok {
		return nil
	}
	bind, ok := call.Callee.(*syntax.DimBind)
	if !ok {
		return nil
	}
	var axes []string
	for _, d := range bind.OutDims {
		axes = append(axes, d.Expand()...)
	}
	return strSet(axes)
}
