package check

import (
	"fmt"
	"maps"
	"slices"

	"tensy/syntax"
)

func (c *checker) fixedResult(callee syntax.Expr) *FuncInfo {
	name, ok := callee.(*syntax.Name)
	if !ok {
		return nil
	}
	fn := c.an.Funcs[name.ID]
	if fn == nil || len(fn.PackDims) > 0 || fn.Node.ReturnType == nil || fn.ReturnShape == nil ||
		fn.ReturnShape.HasEllipsis || len(fn.ReturnShape.SubShapes) > 0 {
		return nil
	}
	return fn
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
	fn := c.fixedResult(call.Callee)
	if fn == nil || len(fn.ParamShapes) != len(call.Args) {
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
	s, local := c.extents.assignments[name]
	if !local {
		for _, p := range c.currentFunc.Node.Params {
			if p.Name == name {
				return true
			}
		}
		return false
	}
	if _, ok := s.Target.(*syntax.Name); !ok {
		return false
	}
	call, ok := s.Value.(*syntax.CallExpr)
	if !ok {
		return false
	}
	callee := call.Callee
	if b, ok := callee.(*syntax.DimBind); ok {
		callee = b.Callee
	}
	fn := c.fixedResult(callee)
	return fn != nil && len(fn.ReturnShape.Axes) == rank
}

// Shared names must stay in one position across all three patterns.
func scanSlots(seed *Shape, slots, result []string, fresh func(string) bool) bool {
	if seed == nil || seed.HasEllipsis || hasAnonymous(seed) || len(seed.SubShapes) > 0 ||
		len(seed.Axes) != len(slots) || slices.Equal(seed.Axes, slots) {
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

// bindScan publishes history lengths in the outer scope and identifies scalar step axes.
func (c *checker) bindScan(e *syntax.LoopExpr, env map[string]*Shape, stepFn *FuncInfo, pattern []string, path string, emitErrors bool) (slots, stepAxes []string) {
	if e.Kind != "scan" || c.currentFunc == nil || len(e.Binds) != 1 {
		return nil, nil
	}
	available := func(axis string) bool {
		_, fixed := c.an.DomainSizesByFile[path][axis]
		_, selected := c.extents.selections[axis]
		return axis != e.AxisVar && !containsStr(c.currentFunc.InDims, axis) && !fixed && !selected && !c.extents.bounds[axis]
	}
	fresh := func(axis string) bool {
		if _, declared := c.parents[axis]; declared || !available(axis) {
			return false
		}
		// Later assignments can still be in env from the preceding pass.
		for name := range c.extents.assignments {
			if sh := env[name]; sh != nil && containsStr(sh.Axes, axis) {
				return false
			}
		}
		return true
	}
	bind := func(axis string, site syntax.Span, declare bool) {
		if declare {
			c.parents[axis] = []string{e.AxisVar}
			if emitErrors && !c.checkCycle(axis, path, site) {
				c.checkParents(&Shape{Axes: c.parents[axis], Elem: "int"}, path, site, true)
			}
		}
		if slices.Equal(c.parents[axis], []string{e.AxisVar}) {
			stepAxes = append(stepAxes, axis)
		}
	}
	switch init := e.Binds[0].Init.(type) {
	case *syntax.Name:
		if stepFn != nil && scanSlots(env[init.ID], pattern, stepFn.ReturnShape.Axes, fresh) &&
			!slices.Contains(env[init.ID].Axes, e.AxisVar) && c.declaredSeed(init.ID, len(pattern)) {
			slots = pattern
			for i, axis := range slots {
				if axis != env[init.ID].Axes[i] {
					bind(axis, init.Span, true)
				}
			}
		}
	case *syntax.AxisOp:
		rebound := scanOutputs(e)
		for _, op := range init.Ops {
			if op.Mode == "rename" && op.Source.Kind == "ident" && op.Target.Kind == "ident" &&
				op.Source.Name != op.Target.Name && available(op.Target.Name) {
				bind(op.Target.Name, op.Target.Span, rebound[op.Target.Name] && fresh(op.Target.Name))
			}
		}
	}
	return slots, stepAxes
}

// Bind the value both for subsequent expressions and for local shape inspection.
func (c *checker) bindLocal(env map[string]*Shape, name string, shape *Shape) {
	c.curIntervals[name] = nil // forget the range of an older value
	if name != "" && shape != nil {
		env[name] = shape
		for _, a := range shape.Axes {
			c.curLocalDims[a] = true
		}
		if c.curNestedLocals != nil {
			c.curNestedLocals[name] = shape
		}
	}
}

func (c *checker) loopBody(e *syntax.LoopExpr, env map[string]*Shape, path string, report bool) *Shape {
	c.extents = c.newExtentScope(e.Body, path, report)
	c.declareExtents(e.Body, env, path, report)
	var result *Shape
	for _, stmt := range e.Body {
		switch st := stmt.(type) {
		case *syntax.AssignStmt:
			shape := c.inferAssignment(st, env, path, report)
			if tup, ok := st.Target.(*syntax.TupleExpr); ok && shape != nil && len(shape.SubShapes) > 0 {
				for i, target := range tup.Items[:min(len(tup.Items), len(shape.SubShapes))] {
					c.bindLocal(env, lhsName(target), shape.SubShapes[i])
				}
			} else if name := lhsName(st.Target); name != "" {
				iv := c.inferInterval(st.Value, c.curIntervals, path)
				c.bindLocal(env, name, shape)
				c.curIntervals[name] = iv
			}
		case *syntax.ExprStmt:
			result = c.inferExpr(st.Expr, env, path, report)
		case *syntax.DomainDecl:
			for _, name := range st.Names {
				c.curLocalDims[name] = true
				if n, ok := st.Domain.(*syntax.Name); ok {
					c.curLocalDomains[name] = n.ID
				}
			}
		case *syntax.AssertStmt:
			c.inferExpr(st.Expr, env, path, report)
		case *syntax.LogStmt:
			if st.Value != nil {
				c.inferExpr(st.Value, env, path, report)
			}
			if st.Cond != nil {
				c.inferExpr(st.Cond, env, path, report)
			}
		}
	}
	return result
}

func (c *checker) tupleFold(e *syntax.LoopExpr, subEnv map[string]*Shape, initShapes []*Shape, path string, emitErrors bool) *Shape {
	if e.Pack.Kind == "ident" && !c.curPackDims[e.Pack.Name] && emitErrors {
		c.addErr(path, e.Pack.Span, fmt.Sprintf("'%s' is not an ordered index tuple; declare it as '[(%s) ...]' in the signature", e.Pack.Name, e.Pack.Name))
	}
	// Expose the current component while the pack represents the rest.
	components := e.Pack.Expand()
	for name, value := range subEnv {
		if value == nil || len(components) == 0 {
			continue
		}
		hasPack := true
		for _, a := range components {
			if !containsStr(value.Axes, a) {
				hasPack = false
				break
			}
		}
		if hasPack && !containsStr(value.Axes, e.AxisVar) {
			step := *value
			step.Axes = append(append([]string{}, value.Axes...), e.AxisVar)
			subEnv[name] = &step
		}
	}
	subEnv[e.AxisVar] = &Shape{Axes: []string{e.AxisVar}, Elem: "int"}
	outer, parents := c.extents, c.parents
	c.parents = maps.Clone(parents)
	bodySh := c.loopBody(e, subEnv, path, emitErrors)
	changed := containsStr(c.extents.derived[e.AxisVar], e.AxisVar)
	c.extents, c.parents = outer, parents
	if changed {
		for _, a := range components {
			c.recordExtent(e, a, a, path, emitErrors)
		}
	}
	if emitErrors && len(e.Binds) > 1 && (bodySh == nil || len(bodySh.SubShapes) != len(e.Binds)) {
		c.addErr(path, e.Span, "tuple fold must return one value per carry")
	}
	if bodySh == nil {
		return initialCarry(initShapes)
	}
	return mapLoopAxes(bodySh, func(axes []string) []string {
		return dedup(removeStr(axes, e.AxisVar))
	})
}

func initialCarry(shapes []*Shape) *Shape {
	if len(shapes) == 1 {
		return shapes[0]
	}
	return tupleShapeOf(shapes)
}

// Apply the loop's axis transformation to each result without dropping field bindings.
func mapLoopAxes(shape *Shape, transform func([]string) []string) *Shape {
	if len(shape.SubShapes) == 0 {
		result := *shape
		result.Axes = transform(shape.Axes)
		return &result
	}
	parts := make([]*Shape, len(shape.SubShapes))
	for i, s := range shape.SubShapes {
		parts[i] = mapLoopAxes(s, transform)
	}
	return tupleShapeOf(parts)
}

// Only anonymous positions can take a different length at the next step.
func (c *checker) matchesFold(seed, result *Shape, axis string, stepFn *FuncInfo) bool {
	return seed.Elem == result.Elem && slices.EqualFunc(seed.Axes, result.Axes, func(before, after string) bool {
		if before == after {
			return true
		}
		if !anonymous(before) {
			return false
		}
		if anonymous(after) || slices.Equal(c.parents[after], []string{axis}) {
			return true
		}
		return stepFn != nil && slices.Contains(stepFn.ReturnShape.Axes, after) && !slices.Contains(stepFn.InDims, after)
	})
}

func (c *checker) inferLoop(e *syntax.LoopExpr, env map[string]*Shape, path string, emitErrors bool) *Shape {
	if e.Mode == "index" {
		c.currentFunc.requireSingle(e.AxisVar, "an ordered loop")
	}
	outerParents := c.parents
	stepFn, pattern := c.stepSignature(e)
	slots, stepAxes := c.bindScan(e, env, stepFn, pattern, path, emitErrors)
	if len(stepAxes) > 0 {
		c.dependentData = true
		c.parents = maps.Clone(outerParents)
		defer func() { c.parents = outerParents }()
		for _, axis := range stepAxes {
			delete(c.parents, axis)
		}
	}
	initShapes := make([]*Shape, len(e.Binds))
	for i, b := range e.Binds {
		initShapes[i] = c.inferExpr(b.Init, env, path, emitErrors)
	}
	if slots != nil {
		seed := *initShapes[0]
		seed.Axes = slots
		initShapes[0] = &seed
	}
	implicit := e.Kind == "for" && e.Mode == "index" && len(initShapes) == 1 && hasAnonymous(initShapes[0])
	if implicit {
		// A saved seed is distinct from the evolving carry.
		seed := *initShapes[0]
		seed.Axes = slices.Clone(seed.Axes)
		for i, a := range seed.Axes {
			if anonymous(a) {
				seed.Axes[i] = fmt.Sprintf("%s@%d.%d", a, e.Span.Line, e.Span.Col)
			}
		}
		initShapes[0] = &seed
	}

	dims, domains, intervals := c.curLocalDims, c.curLocalDomains, c.curIntervals
	c.curLocalDims, c.curLocalDomains, c.curIntervals = maps.Clone(dims), maps.Clone(domains), maps.Clone(intervals)
	defer func() { c.curLocalDims, c.curLocalDomains, c.curIntervals = dims, domains, intervals }()
	subEnv := maps.Clone(env)
	for i, b := range e.Binds {
		c.bindLocal(subEnv, b.Name, initShapes[i])
	}
	if e.Mode == "of" {
		return c.tupleFold(e, subEnv, initShapes, path, emitErrors)
	}
	// Mode == "index": runtime ordered fold (`for`) or scan (`scan`) over an index.
	if e.Bound != nil {
		bSh := c.inferExpr(e.Bound, env, path, emitErrors)
		if emitErrors && bSh != nil && len(bSh.Axes) > 0 {
			c.addErr(path, e.Bound.GetSpan(), fmt.Sprintf("'to' bound for '%s' must be a scalar int, got %s", e.AxisVar, bSh.Format()))
		}
	}
	subEnv[e.AxisVar] = &Shape{Elem: "int"}
	outerSteps := c.steps
	c.steps = append(c.steps, e.AxisVar)
	defer func() { c.steps = outerSteps }()

	c.curLocalDims[e.AxisVar] = true
	var hiPoly *Poly
	if e.Bound != nil {
		if p := EvalSize(e.Bound, func(s string) *Poly { return c.curSizeFacts[s] }); p != nil {
			hiPoly = p.Sub(ConstInt(1))
		}
	}
	if hiPoly == nil {
		hiPoly = c.extentPoly(e.AxisVar, path).Sub(ConstInt(1))
	}
	c.curIntervals[e.AxisVar] = &Interval{Lo: ConstInt(0), Hi: hiPoly}
	var bodySh *Shape
	outer, parents := c.extents, c.parents
	defer func() { c.extents, c.parents = outer, parents }()
	stepDims := c.curLocalDims
	// A matched scan signature or anonymous fold already fixes the carry.
	passes := 2
	if implicit && stepFn != nil || slots != nil && initShapes[0].Elem == stepFn.ReturnShape.Elem {
		passes = 1
	}
	for pass := 1; pass <= passes; pass++ {
		c.curLocalDims = maps.Clone(stepDims)
		rep := emitErrors && pass == passes
		c.parents = maps.Clone(parents)
		bodySh = c.loopBody(e, subEnv, path, rep)
		// Refine carry shapes from body output (e.g. `m = 0` promoted to `GptW` on pass 0).
		if bodySh == nil {
			continue
		}
		if slots != nil && !slices.Equal(bodySh.Axes, stepFn.ReturnShape.Axes) {
			if rep {
				c.addErr(path, e.Span, "scan step must return its declared axes without broadcasting")
			}
		} else if slots != nil {
			result := *bodySh
			result.Axes = slots
			bodySh = &result
		}
		if implicit {
			seed := initShapes[0]
			if rep && !c.matchesFold(seed, bodySh, e.AxisVar, stepFn) {
				c.addErr(path, e.Span, "fold result must match the named and anonymous carry axes")
			}
			bodySh = seed
		}
		carries := bodySh.SubShapes
		if len(e.Binds) == 1 {
			carries = []*Shape{bodySh}
		}
		// Only a changed carry needs another discovery step. The reporting
		// pass still checks the body once with its refined inputs.
		if !emitErrors && slices.EqualFunc(carries, initShapes, (*Shape).Equal) {
			break
		}
		if len(carries) == len(e.Binds) {
			for i, b := range e.Binds {
				c.bindLocal(subEnv, b.Name, carries[i])
			}
		}
	}

	res := bodySh
	if res == nil {
		res = initialCarry(initShapes)
	}
	if res == nil {
		return nil
	}
	if e.Kind != "scan" {
		return res
	}
	return c.scanResult(e, initShapes, res, outerParents, len(stepAxes) > 0, path, emitErrors)
}

func (c *checker) scanResult(e *syntax.LoopExpr, initShapes []*Shape, res *Shape, outerParents map[string][]string, varying bool, path string, emitErrors bool) *Shape {
	if e.Exclusive {
		if len(initShapes) != 1 || len(res.SubShapes) > 0 || initShapes[0] == nil {
			if emitErrors {
				c.addErr(path, e.Span, "exclusive scan requires one carry")
			}
			return nil
		}
		seed := initShapes[0]
		if emitErrors && (!sameParents(seed.Axes, res.Axes) || seed.Elem != res.Elem || containsStr(seed.Axes, e.AxisVar)) {
			c.addErr(path, e.Span, "exclusive scan must preserve a carry independent of its loop axis")
		}
		history := *seed
		history.Axes = append([]string{e.AxisVar}, seed.Axes...)
		final := *seed
		final.Axes = slices.Clone(seed.Axes)
		for i, a := range final.Axes {
			if slices.Equal(outerParents[a], []string{e.AxisVar}) {
				final.Axes[i] = fmt.Sprintf("$%s@%d.%d", a, e.Span.Line, e.Span.Col)
			}
		}
		return tupleShapeOf([]*Shape{&history, &final})
	}
	if varying && emitErrors && initShapes[0] != nil {
		seed := initShapes[0]
		if !sameParents(seed.Axes, res.Axes) || seed.Elem != res.Elem {
			c.addErr(path, e.Span, "scan step must preserve carry axes and element type")
		}
	}
	return mapLoopAxes(res, func(axes []string) []string {
		return dedup(append([]string{e.AxisVar}, axes...))
	})
}
