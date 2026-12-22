package check

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"tensy/syntax"
)

func anonymous(axis string) bool { return strings.HasPrefix(axis, "$") }

func hasAnonymous(sh *Shape) bool {
	return sh != nil && (slices.ContainsFunc(sh.Axes, anonymous) || slices.ContainsFunc(sh.SubShapes, hasAnonymous))
}

// An explicit q = t[b=pick] can name both selected data and selected &t.
// Include the selector version so rebinding pick cannot reuse the old extent.
type indexSelection struct {
	source string
	pick   selector
}

func (s *extentScope) isIndexValue(name string) bool {
	for _, dst := range s.indexValues {
		if name == dst {
			return true
		}
	}
	return false
}

func (c *checker) bindIndexValue(stmt *syntax.AssignStmt, env map[string]*Shape, info *FuncInfo, report bool) bool {
	dst, ok := stmt.Target.(*syntax.Name)
	if !ok {
		return false
	}
	if c.extents.isIndexValue(dst.ID) {
		if report {
			c.addErr(info.Path, dst.Span, fmt.Sprintf("cannot rebind selected index '%s'", dst.ID))
		}
		return true
	}
	ix, ok := stmt.Value.(*syntax.IndexExpr)
	if !ok || len(ix.Items) != 1 {
		return false
	}
	src, ok := ix.Tensor.(*syntax.Name)
	item := ix.Items[0]
	if !ok || env[src.ID] != nil || c.an.GlobalsByFile[info.Path][src.ID] != nil ||
		item.Target == nil || item.Target.Kind != "ident" || !containsStr(c.parents[src.ID], item.Target.Name) {
		return false
	}
	lengths := *ix
	lengths.Tensor = &syntax.SizeExpr{Span: src.Span, Expr: src}
	c.inferExprInner(&lengths, env, info.Path, report)
	pos := c.an.ExprShapes[item.Expr]
	key := indexSelection{src.ID, c.extents.selector(item.Expr)}
	if !c.registerSelection(key, dst.ID, pos, ix, dst, nil, env, info.Path, report) {
		return true
	}
	elem := c.curLocalDomains[dst.ID]
	if elem == "" {
		elem = "int"
	}
	c.an.ExprShapes[ix] = &Shape{Axes: pos.Axes, Elem: elem}
	return true
}

func (c *checker) registerSelection(key indexSelection, dst string, pos *Shape, ix *syntax.IndexExpr, target *syntax.Name, indices []string, env map[string]*Shape, path string, report bool) bool {
	parent := ix.Items[0].Target.Name
	if len(c.parents[key.source]) != 1 || pos == nil || pos.HasEllipsis || (pos.Elem != "int" && pos.Elem != "&"+parent) {
		if report {
			c.addErr(path, ix.Span, "index selection requires one parent and integer coordinates")
		}
		return false
	}
	site := ix.Span
	if target != nil {
		site = target.Span
	}
	_, declared := c.parents[dst]
	_, global := c.an.DomainsByFile[path][dst]
	if env[dst] != nil || c.an.GlobalsByFile[path][dst] != nil || declared ||
		slices.Contains(c.currentFunc.InDims, dst) || c.extents.bounds[dst] || slices.Contains(pos.Axes, dst) ||
		c.extents.indexValues[key] != "" || slices.Contains(indices, dst) || target == nil && (c.curLocalVars[dst] || global) {
		if report {
			msg := "index selection requires a fresh name and a unique binding"
			if target == nil {
				msg = fmt.Sprintf("index %s is already bound. Name the selection of %s explicitly", dst, key.source)
			}
			c.addErr(path, site, msg)
		}
		return false
	}
	c.extents.indexValues[key] = dst
	c.extents.selections[dst] = selection{key.source, []selector{key.pick}}
	c.parents[dst] = pos.Axes
	c.curLocalDomains[dst] = c.domainOf(key.source, path)
	if report {
		c.checkCycle(dst, path, site)
		c.checkParents(&Shape{Axes: pos.Axes, Elem: "int"}, path, site, true)
	}
	return true
}

func (c *checker) resolveField(sh, declared *Shape) *Shape {
	if len(sh.FieldRenames) == 0 {
		return declared
	}
	field := *declared
	if c.an.Types[field.Elem] != nil {
		field.FieldRenames = sh.FieldRenames
	}
	field.Axes = slices.Clone(declared.Axes)
	for i, a := range field.Axes {
		if dst := sh.FieldRenames[a]; dst != "" {
			field.Axes[i] = dst
		}
	}
	if target, ok := IxTarget(field.Elem); ok && sh.FieldRenames[target] != "" {
		field.Elem = "&" + sh.FieldRenames[target]
	}
	return &field
}

func (c *checker) fieldIndices(sh *Shape, seen []string) []string {
	ti := c.an.Types[sh.Elem]
	if ti == nil || slices.Contains(seen, sh.Elem) {
		return nil
	}
	var axes []string
	for _, name := range ti.FieldOrder {
		field := ti.Fields[name]
		axes = append(axes, field.Axes...)
		if target, ok := IxTarget(field.Elem); ok {
			axes = append(axes, target)
		}
		axes = append(axes, c.fieldIndices(field, append(seen, sh.Elem))...)
	}
	return dedup(axes)
}

func (c *checker) selectSlice(ix *syntax.IndexExpr, sh *Shape, env map[string]*Shape, consumed []string, path string, report bool) *Shape {
	if len(ix.Items) != 1 {
		return sh
	}
	item := ix.Items[0]
	pos := c.an.ExprShapes[item.Expr]
	if item.Target == nil || item.Target.Kind != "ident" || pos == nil {
		return sh
	}
	pick := c.extents.selector(item.Expr)
	target, isIx := IxTarget(sh.Elem)
	result := *sh
	result.Axes = slices.Clone(sh.Axes)
	result.FieldRenames = maps.Clone(sh.FieldRenames)
	indices := c.fieldIndices(sh, nil)
	for _, declared := range indices {
		axis := declared
		if prev := sh.FieldRenames[declared]; prev != "" {
			axis = prev
		}
		if !slices.Contains(c.parents[axis], item.Target.Name) {
			continue
		}
		key := indexSelection{axis, pick}
		dst := c.extents.indexValues[key]
		if dst == "" {
			dst = axis + "'"
			if strings.HasSuffix(axis, "'") {
				dst = strings.TrimSuffix(axis, "'") + `"`
			}
			if c.currentFunc == nil || !c.registerSelection(key, dst, pos, ix, nil, indices, env, path, report) {
				continue
			}
		}
		if result.FieldRenames == nil {
			result.FieldRenames = map[string]string{}
		}
		result.FieldRenames[declared] = dst
	}
	for i, a := range sh.Axes {
		if !containsStr(c.an.ExprShapes[ix.Tensor].Axes, a) || !slices.Equal(c.parents[a], []string{item.Target.Name}) {
			continue
		}
		if dst := c.extents.indexValues[indexSelection{a, pick}]; dst != "" && !containsStr(consumed, a) {
			result.Axes[i] = dst
		} else if !isIx && len(consumed) == 0 && len(pos.Axes) == 0 && pos.Elem == "int" {
			result.Axes[i] = fmt.Sprintf("$%s@%d.%d", a, ix.Span.Line, ix.Span.Col)
			c.parents[result.Axes[i]] = nil
		}
	}
	if isIx && slices.Equal(c.parents[target], []string{item.Target.Name}) {
		if dst := c.extents.indexValues[indexSelection{target, pick}]; dst != "" {
			result.Elem = "&" + dst
		}
	}
	if report {
		c.checkDistinct(result.Axes, path, ix.Span, "index selection")
	}
	return &result
}

// Match the named axes first, then the ordered remainder of each fixed-rank
// argument. Distinct sites cannot silently bind a shared formal slot.
func (c *checker) bindSlices(call *syntax.CallExpr, fn *FuncInfo, args []*Shape, mapping map[string][]string, explicit map[string]bool, path string, report bool) bool {
	inferred := map[string]string{}
	for i, arg := range args {
		if !hasAnonymous(arg) {
			continue
		}
		param := fn.ParamShapes[i]
		var fresh, slots []string
		for _, a := range arg.Axes {
			if anonymous(a) {
				fresh = append(fresh, a)
			}
		}
		for _, slot := range param.Axes {
			if !explicit[slot] && !containsStr(arg.Axes, slot) {
				slots = append(slots, slot)
			}
		}
		if param.HasEllipsis || len(fn.PackDims) > 0 || len(slots) != len(fresh) || len(param.Axes) != len(arg.Axes) {
			if report {
				c.addErr(path, call.Args[i].GetSpan(), "ambiguous slice binding; rename selected axes explicitly")
			}
			return false
		}
		for j, slot := range slots {
			if old, ok := inferred[slot]; ok && old != fresh[j] {
				if report {
					c.addErr(path, call.Args[i].GetSpan(), fmt.Sprintf("independent slices cannot share index '%s'", slot))
				}
				return false
			}
			inferred[slot] = fresh[j]
			mapping[slot] = []string{fresh[j]}
		}
	}
	return true
}

// A declared result can name anonymous positions without changing any named axis.
func (c *checker) validSliceResult(info *FuncInfo, actual *Shape, env map[string]*Shape) bool {
	target := info.ReturnShape
	if info.Node.ReturnType == nil || len(actual.SubShapes) > 0 || len(target.SubShapes) > 0 ||
		target.HasEllipsis || len(target.Axes) != len(actual.Axes) || len(strSet(target.Axes)) != len(target.Axes) {
		return false
	}
	for i, axis := range actual.Axes {
		name := target.Axes[i]
		if anonymous(axis) {
			for _, local := range env {
				if local != nil && containsStr(local.Axes, name) {
					return false
				}
			}
			if _, known := c.parents[name]; known || c.extents.bounds[name] || containsStr(info.InDims, name) {
				return false
			}
		} else if axis != name {
			return false
		}
	}
	return true
}
