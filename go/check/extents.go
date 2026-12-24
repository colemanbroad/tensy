package check

import (
	"fmt"
	"maps"
	"slices"
	"strings"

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
	assignments    map[string]*syntax.AssignStmt
	earlyReads     map[string]*Shape // Shape seen before assignment in this scope.
	derived        map[string][]string
	result         syntax.Expr
}

func (c *checker) newExtentScope(body []syntax.Stmt, path string, report bool) *extentScope {
	scope := &extentScope{
		indexValues: map[indexSelection]string{},
		earlyReads:  map[string]*Shape{},
		references:  map[string][]string{}, reportedCycles: map[string]bool{}, bounds: map[string]bool{},
		derived: map[string][]string{}, selections: map[string]selection{}, assignments: map[string]*syntax.AssignStmt{},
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
		case *syntax.Broadcast:
			visit(x.Body)
		case *syntax.Block:
			local := maps.Clone(values)
			for _, b := range x.Bindings {
				local[b.Name] = sizeRefs(b.Init, local)
			}
			refs = append(refs, sizeRefs(x.Result, local)...)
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

// unrelated lists the origins of an earlier length called name if it shares
// none with these sources.
func (s *extentScope) unrelated(name string, sources []string) string {
	related := slices.Clone(sources)
	for _, source := range sources {
		related = append(related, s.derived[source]...)
	}
	var old []string
	for _, origin := range s.derived[name] {
		if slices.Contains(related, origin) || slices.Contains(related, name) {
			return ""
		}
		if origin != name {
			old = append(old, origin)
		}
	}
	if len(sources) == 0 {
		return ""
	}
	slices.Sort(old)
	return strings.Join(old, " and ")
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
