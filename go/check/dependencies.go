package check

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"tensy/syntax"
)

// Collect extent types before checking the values that use them. Each
// function gets a private copy, including any fresh indices from gathers.
func (c *checker) declareExtents(body []syntax.Stmt, env map[string]*Shape, path string, report bool) {
	declared := map[string][]string{}
	type bound struct {
		names []string
		expr  syntax.Expr
	}
	var bounds []bound
	sites := map[string]syntax.Span{}
	declare := func(name string, ty *syntax.TypeExpr, site syntax.Span) {
		sh, _ := typeToShape(ty)
		_, exists := declared[name]
		if report && (sh.Elem != "int" || sh.HasEllipsis || exists) {
			c.addErr(path, site, fmt.Sprintf("expected one concrete int extent type for '%s'", name))
		}
		declared[name] = sh.Axes
		c.parents[name] = sh.Axes
		sites[name] = site
	}
	for _, st := range body {
		switch s := st.(type) {
		case *syntax.DomainDecl:
			if s.ExtentType != nil {
				for _, name := range s.Names {
					declare(name, s.ExtentType, s.Span)
				}
			}
			if s.SizeExpr != nil {
				bounds = append(bounds, bound{s.Names, s.SizeExpr})
			}
		}
	}
	for _, b := range bounds {
		sh := c.inferExpr(b.expr, env, path, report)
		for _, name := range b.names {
			if len(c.extents.references[name]) > 0 {
				sites[name] = b.expr.GetSpan()
			}
		}
		if sh == nil {
			continue
		}
		nm, isName := b.expr.(*syntax.Name)
		coord := isName && env[nm.ID] == nil && c.an.GlobalsByFile[path][nm.ID] == nil
		if sh.Elem != "int" || (coord && len(sh.Axes) > 0) {
			if report {
				c.addErr(path, b.expr.GetSpan(), "extent must be an int scalar or tensor of lengths, not a coordinate")
			}
			continue
		}
		for _, name := range b.names {
			if want, ok := c.parents[name]; report && ok && !sameParents(want, sh.Axes) {
				c.addErr(path, b.expr.GetSpan(), fmt.Sprintf("bound for '%s' disagrees with its declared extent shape", name))
			}
			if len(sh.Axes) > 0 {
				c.parents[name] = sh.Axes
				sites[name] = b.expr.GetSpan()
			}
		}
	}
	if len(c.parents) == 0 && len(sites) == 0 {
		return
	}
	for _, st := range body {
		if decl, ok := st.(*syntax.TypeDecl); ok {
			sh, _ := typeToShape(decl.TypeExpr)
			c.checkParents(sh, path, decl.Span, report)
		}
	}
	if !report {
		return
	}
	for _, name := range slices.Sorted(maps.Keys(sites)) {
		if !c.checkCycle(name, path, sites[name]) {
			c.checkParents(&Shape{Axes: c.parents[name], Elem: "int"}, path, sites[name], true)
		}
	}
}

// Parent axes and explicit size reads both have to be available first.
func (c *checker) checkCycle(root, path string, span syntax.Span) bool {
	seen := map[string]bool{}
	var chain []string
	var visit func(string) bool
	visit = func(axis string) bool {
		if axis == root && len(chain) > 0 {
			chain = append(chain, axis)
			return true
		}
		if seen[axis] {
			return false
		}
		seen[axis] = true
		chain = append(chain, axis)
		if slices.ContainsFunc(c.parents[axis], visit) || slices.ContainsFunc(c.extents.references[axis], visit) {
			return true
		}
		chain = chain[:len(chain)-1]
		return false
	}
	if !visit(root) {
		return false
	}
	if c.extents.reportedCycles[root] {
		return true
	}
	for _, axis := range chain {
		c.extents.reportedCycles[axis] = true
	}
	c.addErr(path, span, "cyclic extent dependency "+strings.Join(chain, " → "))
	return true
}

func sameParents(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for _, x := range a {
		if !containsStr(b, x) {
			return false
		}
	}
	return true
}

func (c *checker) checkParents(sh *Shape, path string, sp syntax.Span, report bool) {
	c.checkLeaves(sh, path, sp, report, nil)
}

func (c *checker) checkLeaves(sh *Shape, path string, sp syntax.Span, report bool, seen []string) {
	if sh == nil {
		return
	}
	if len(sh.SubShapes) > 0 {
		for _, sub := range sh.SubShapes {
			c.checkParents(sub, path, sp, report)
		}
		return
	}
	if ti := c.an.Types[sh.Elem]; ti != nil {
		if slices.Contains(seen, sh.Elem) {
			return
		}
		for _, name := range ti.FieldOrder {
			field := c.resolveField(sh, ti.Fields[name])
			for _, axis := range field.Axes {
				if report && slices.Contains(sh.Axes, axis) {
					c.addErr(path, sp, fmt.Sprintf("outer index '%s' overlaps field '%s.%s'", axis, sh.Elem, name))
				}
			}
			c.checkLeaves(&Shape{Axes: append(slices.Clone(sh.Axes), field.Axes...), Elem: field.Elem, FieldRenames: field.FieldRenames}, path, sp, report, append(seen, sh.Elem))
		}
		return
	}
	if len(c.parents) == 0 {
		return
	}
	axes := sh.Axes
	if target, ok := IxTarget(sh.Elem); ok {
		axes = append(slices.Clone(axes), target)
	}
	for _, axis := range axes {
		for _, p := range c.parents[axis] {
			if containsStr(sh.Axes, axis) {
				c.dependentData = true
			}
			if report && !containsStr(sh.Axes, p) && !containsStr(c.steps, p) {
				c.addErr(path, sp, fmt.Sprintf("index '%s' requires parent '%s' in %s", axis, p, sh.Format()))
			}
		}
	}
}

type selector struct {
	axis, binding, literal string
	version                int
	expr                   syntax.Expr
}

type selection struct {
	source  string
	parents []selector
}

func (s *extentScope) selector(expr syntax.Expr) selector {
	switch x := expr.(type) {
	case *syntax.Name:
		return selector{binding: x.ID, version: s.versions[x.ID]}
	case *syntax.Num:
		return selector{literal: x.Text}
	default:
		return selector{expr: expr}
	}
}

func selectedParents(expr syntax.Expr) map[string]syntax.Expr {
	selected := map[string]syntax.Expr{}
	if ix, ok := expr.(*syntax.IndexExpr); ok {
		for _, item := range ix.Items {
			if item.Target != nil && item.Target.Kind == "ident" {
				selected[item.Target.Name] = item.Expr
			}
		}
	}
	return selected
}

func (c *checker) checkIx(axis, elem, path string, sp syntax.Span) {
	target, ok := IxTarget(elem)
	if !ok || target == axis {
		return
	}
	for child, ps := range c.parents {
		if child == target || child == axis || slices.Contains(ps, target) || slices.Contains(ps, axis) {
			c.addErr(path, sp, fmt.Sprintf("expected &%s, got %s with a different extent binding", axis, elem))
			return
		}
	}
}

// Compose the gather with all output renames before publishing the result.
func (c *checker) renameDependencies(e *syntax.AxisOp, path string, report bool) {
	selected := selectedParents(e.Tensor)
	renamed := map[string]string{}
	for _, op := range e.Ops {
		if op.Source.Kind == "ident" && op.Target.Kind == "ident" {
			renamed[op.Source.Name] = op.Target.Name
		}
	}
	for _, source := range slices.Sorted(maps.Keys(renamed)) {
		dest := renamed[source]
		original, ok := c.parents[source]
		if !ok {
			continue
		}
		var parents []string
		var keys []selector
		substituted := false
		for _, p := range original {
			if expr := selected[p]; expr != nil && c.an.ExprShapes[expr] != nil {
				parents = append(parents, c.an.ExprShapes[expr].Axes...)
				keys = append(keys, c.extents.selector(expr))
				substituted = true
			} else {
				if target, ok := renamed[p]; ok {
					p = target
				}
				parents = append(parents, p)
				keys = append(keys, selector{axis: p})
			}
		}
		parents = dedup(parents)
		selections := c.extents.selections
		origin := selections[source]
		if substituted {
			origin = selection{source, keys}
		}
		old := selections[dest]
		if _, declared := c.parents[dest]; !declared && origin.source != "" && c.extents.bounds[dest] {
			if report {
				c.addErr(path, e.Span, fmt.Sprintf("cannot replace the extent of '%s' with a selection", dest))
			}
			continue
		}
		if prev, ok := c.parents[dest]; ok && (origin.source != old.source || !slices.Equal(origin.parents, old.parents) || !sameParents(prev, parents)) {
			if report {
				c.addErr(path, e.Span, fmt.Sprintf("cannot replace the extent of '%s' with a different selection", dest))
			}
			continue
		}
		if origin.source != "" {
			selections[dest] = origin
		}
		c.parents[dest] = parents
		if report {
			c.checkCycle(dest, path, e.Span)
		}
	}
}

// A permutation can change row lengths even when its input and output axes match.
func (c *checker) checkSelection(ix *syntax.IndexExpr, sh *Shape, consumed []string, renaming bool, path string) {
	selected := selectedParents(ix)
	axes := sh.Axes
	target, ok := IxTarget(sh.Elem)
	if ok && sh.Elem == c.an.ExprShapes[ix.Tensor].Elem {
		axes = append(slices.Clone(axes), target)
	}
	for _, axis := range axes {
		if axis != target && !containsStr(c.an.ExprShapes[ix.Tensor].Axes, axis) {
			continue
		}
		if (axis != target || renaming) && (containsStr(consumed, axis) || containsStr(consumed, "*")) {
			continue
		}
		for _, p := range c.parents[axis] {
			if selected[p] != nil {
				c.addErr(path, ix.Span, fmt.Sprintf("selecting a parent of '%s' requires a fresh index or reduction", axis))
				break
			}
		}
	}
}

// A reduction forbids every surviving axis from depending on a removed
// axis. "..." denotes the broadcast axes supplied at a particular call.
type reductionPair struct{ removed, kept string }
type reductionCall struct {
	caller, callee   *FuncInfo
	mapping, parents map[string][]string
	path             string
	expr             *syntax.CallExpr
}

func (call reductionCall) mapped(yield func(string, string) bool) {
	for pair := range call.callee.reductions {
		for _, parent := range call.mapping[pair.removed] {
			for _, child := range call.mapping[pair.kept] {
				if !yield(parent, child) {
					return
				}
			}
		}
	}
}

func (f *FuncInfo) requireReduction(removed, kept string) {
	if containsStr(f.InDims, removed) && (kept == "..." || containsStr(f.InDims, kept)) {
		if f.reductions == nil {
			f.reductions = map[reductionPair]bool{}
		}
		f.reductions[reductionPair{removed, kept}] = true
	}
}

func (c *checker) reduction(removed []string, result *Shape, report bool) *Shape {
	if report && c.currentFunc != nil {
		for _, p := range removed {
			for _, child := range result.Axes {
				c.currentFunc.requireReduction(p, child)
			}
			if result.HasEllipsis {
				c.currentFunc.requireReduction(p, "...")
			}
		}
	}
	return result
}

// Compose through wrappers to a fixed point before checking concrete calls.
// Each iteration can only add pairs of input axes.
func (c *checker) checkReductionCalls() {
	for changed := true; changed; {
		changed = false
		for _, call := range c.reductionCalls {
			if call.caller == nil {
				continue
			}
			before := len(call.caller.reductions)
			for p, child := range call.mapped {
				call.caller.requireReduction(p, child)
			}
			changed = changed || before != len(call.caller.reductions)
		}
	}
	for _, call := range c.reductionCalls {
		if len(call.parents) == 0 {
			continue
		}
		var errors []string
		result := c.an.ExprShapes[call.expr]
		for p, child := range call.mapped {
			// A missing parent on the visible result was already diagnosed.
			if result != nil && containsStr(result.Axes, child) && !containsStr(result.Axes, p) {
				continue
			}
			if containsStr(call.parents[child], p) {
				errors = append(errors, fmt.Sprintf("call to '%s' reduces '%s' while retaining '%s', which requires parent '%s'", call.callee.Node.Name, p, child, p))
			}
		}
		slices.Sort(errors)
		for _, msg := range slices.Compact(errors) {
			c.addErr(call.path, call.expr.Span, msg)
		}
	}
}
