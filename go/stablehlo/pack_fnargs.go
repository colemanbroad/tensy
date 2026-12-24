package stablehlo

import (
	"fmt"
	"strings"

	"tensy/syntax"
)

// resolvePack resolves a DimArg (pack variable like `s` or literal tuple `(z h w)`)
// into its concrete list of constituent axes.
func (e *emitter) resolvePack(d syntax.DimArg) []string {
	if d.Kind == "star" {
		return d.Expand()
	}
	if d.Kind == "ident" {
		if axes, ok := e.packMap[d.Name]; ok && len(axes) > 0 {
			return axes
		}
		if al, ok := e.axisAlias[d.Name]; ok {
			return []string{al}
		}
		return []string{d.Name}
	}
	var out []string
	for _, it := range d.Items {
		out = append(out, e.resolvePack(it)...)
	}
	return out
}

func (e *emitter) resolveAxes(names []string) []string {
	var axes []string
	for _, name := range names {
		axes = append(axes, e.resolvePack(syntax.DimArg{Kind: "ident", Name: name})...)
	}
	return axes
}

// Reshape a flat sequence in the declared order, last index varying fastest.
func (e *emitter) emitRaveledPackCoord(axes []string) (*Val, error) {
	dims := make([]int64, len(axes))
	for i, axis := range axes {
		size, err := e.sizeOf(axis)
		if err != nil {
			return nil, err
		}
		dims[i] = size
	}
	return e.reshape(e.iota("_flat", prodInt64(dims)), axes, dims), nil
}

// emitLoop dispatches ordered folds (`for`) and scans (`scan`).
func (e *emitter) emitLoop(ex *syntax.LoopExpr, env map[string]*Val) (*Val, error) {
	if ex.Mode == "of" {
		return e.emitForPack(ex, env)
	}
	return e.emitDomainLoop(ex, env)
}

func (e *emitter) emitLoopBodyStmts(stmts []syntax.Stmt, stepEnv map[string]*Val) (*Val, error) {
	var stepOut *Val
	bind := func(name string, v *Val) {
		stepEnv[name] = v
		for i, axis := range v.Axes {
			e.localSizes[axis] = v.Dims[i]
		}
	}
	for _, st := range stmts {
		switch s := st.(type) {
		case *syntax.AssertStmt, *syntax.LogStmt:
			continue
		case *syntax.DomainDecl:
			if s.SizeExpr != nil {
				szVal, err := e.evalStaticInt(s.SizeExpr, stepEnv)
				if err != nil {
					return nil, err
				}
				for _, nm := range s.Names {
					e.localSizes[nm] = szVal
				}
			}
		case *syntax.AssignStmt:
			val, err := e.assignment(s, stepEnv)
			if err != nil {
				return nil, err
			}
			if tup, ok := s.Target.(*syntax.TupleExpr); ok && val.Kind == "tuple" {
				for i := 0; i < len(tup.Items) && i < len(val.TupleVals); i++ {
					if nm := exprLHSName(tup.Items[i]); nm != "" {
						bind(nm, val.TupleVals[i])
					}
				}
				stepOut = val
			} else if nm, ok := s.Target.(*syntax.Name); ok {
				bind(nm.ID, val)
				stepOut = val
			} else {
				return nil, fmt.Errorf("unsupported assignment target in loop body")
			}
		case *syntax.ExprStmt:
			val, err := e.emitExpr(s.Expr, stepEnv)
			if err != nil {
				return nil, err
			}
			stepOut = val
		}
	}
	return stepOut, nil
}

func unpackLoopStepResult(stepOut *Val, n int) ([]*Val, error) {
	if stepOut == nil {
		return nil, fmt.Errorf("loop body produced no value")
	}
	if n == 1 {
		return []*Val{stepOut}, nil
	}
	if stepOut.Kind != "tuple" || len(stepOut.TupleVals) != n {
		return nil, fmt.Errorf("loop has %d 'with' variable(s), but body returned %s", n, stepOut.Kind)
	}
	return stepOut.TupleVals, nil
}

// alignValToTemplate ensures `v` has the exact same leaf axis orders and dtypes as `tmpl`
// so `stablehlo.while` carry types match strictly.
func (e *emitter) alignValToTemplate(v, tmpl *Val) (*Val, error) {
	if tmpl.Kind == "struct" {
		if v.Kind != "struct" || v.TypeName != tmpl.TypeName {
			return nil, fmt.Errorf("loop carry type mismatch: expected struct %s, got %s %s", tmpl.TypeName, v.Kind, v.TypeName)
		}
		out := &Val{
			Kind: "struct", Axes: append([]string{}, tmpl.Axes...), Dims: append([]int64{}, tmpl.Dims...),
			TypeName: tmpl.TypeName, FieldOrd: append([]string{}, tmpl.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range tmpl.FieldOrd {
			sub, err := e.alignValToTemplate(v.Fields[fn], tmpl.Fields[fn])
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}
	cur := e.convert(v, tmpl.DType)
	if len(cur.Axes) != len(tmpl.Axes) || !sameAxisOrder(cur.Axes, tmpl.Axes) {
		cur = e.broadcastTo(cur, tmpl.Axes, tmpl.Dims)
	}
	return cur, nil
}

func sameAxisOrder(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// emitForPack unrolls `for p of s with x = init\n    body...` left-to-right
// across every axis in tuple `s`, threading carried state through each step at compile time.
func (e *emitter) emitForPack(ex *syntax.LoopExpr, env map[string]*Val) (*Val, error) {
	accs := make([]*Val, len(ex.Binds))
	for i, b := range ex.Binds {
		v, err := e.emitExpr(b.Init, env)
		if err != nil {
			return nil, err
		}
		accs[i] = e.bind(b.Name, b.Span, v)
	}
	packAxes := e.resolvePack(ex.Pack)
	if len(packAxes) == 0 {
		if len(accs) == 1 {
			return accs[0], nil
		}
		return &Val{Kind: "tuple", TupleVals: accs}, nil
	}

	savedAlias := map[string]string{}
	for k, v := range e.axisAlias {
		savedAlias[k] = v
	}
	defer func() { e.axisAlias = savedAlias }()

	savedSizes := e.localSizes
	defer func() { e.localSizes = savedSizes }()
	for _, ax := range packAxes {
		e.localSizes = make(map[string]int64, len(savedSizes))
		for name, size := range savedSizes {
			e.localSizes[name] = size
		}
		for _, acc := range accs {
			e.registerSizesFromVal(acc)
		}
		if e.axisAlias == nil {
			e.axisAlias = map[string]string{}
		}
		e.axisAlias[ex.AxisVar] = ax

		stepEnv := map[string]*Val{}
		for k, v := range env {
			stepEnv[k] = v
		}
		for i, b := range ex.Binds {
			stepEnv[b.Name] = accs[i]
		}
		stepOut, err := e.emitLoopBodyStmts(ex.Body, stepEnv)
		if err != nil {
			return nil, err
		}
		accs, err = unpackLoopStepResult(stepOut, len(ex.Binds))
		if err != nil {
			return nil, err
		}
	}
	if len(accs) == 1 {
		return accs[0], nil
	}
	return &Val{Kind: "tuple", TupleVals: accs}, nil
}

// emitDomainLoop emits a runtime `stablehlo.while` loop for:
//   - `for l [to N] with a = a0, ...`  (returns final carried state)
//   - `scan l [to N] with a = a0, ...` (returns all step outputs stacked along `l`)
func (e *emitter) emitDomainLoop(ex *syntax.LoopExpr, env map[string]*Val) (*Val, error) {
	// Resolve concrete loop trip count from explicit `to <bound>`, AxisVar, or optional Domain.
	var loopLen int64
	var err error
	if ex.Bound != nil {
		loopLen, err = e.evalStaticInt(ex.Bound, env)
	} else {
		loopLen, err = e.sizeOf(ex.AxisVar)
	}
	if err != nil {
		return nil, fmt.Errorf("%s %s: %w", ex.Kind, ex.AxisVar, err)
	}

	// Evaluate initial carry expressions; detect any scalar zero/literal inits that need promotion
	// to match the body's carry shape/dtype (e.g. `m = 0, v = 0` for Adam moments of `GptW`).
	nBinds := len(ex.Binds)
	initVals := make([]*Val, nBinds)
	needPromote := false
	for i, b := range ex.Binds {
		v, err := e.emitExpr(b.Init, env)
		if err != nil {
			return nil, err
		}
		initVals[i] = e.bind(b.Name, b.Span, v)
		if v.Kind == "tensor" && len(v.Axes) == 0 {
			needPromote = true
		}
	}

	if needPromote {
		dry := &emitter{
			an: e.an, mode: e.mode, precision: e.precision, callStack: e.callStack, dims: e.dims, staticArgs: e.staticArgs,
			consts: e.consts, curPath: e.curPath, localSizes: map[string]int64{},
			packMap: e.packMap, axisAlias: e.axisAlias, nextSSA: 100000,
		}
		for k, v := range e.localSizes {
			dry.localSizes[k] = v
		}
		dryEnv := map[string]*Val{}
		for k, v := range env {
			dryEnv[k] = v
		}
		dryEnv[ex.AxisVar] = dry.constInt(0)
		for i, b := range ex.Binds {
			dryEnv[b.Name] = initVals[i]
			dry.registerSizesFromVal(initVals[i])
		}
		if dryOut, derr := dry.emitLoopBodyStmts(ex.Body, dryEnv); derr == nil {
			if dryNext, uerr := unpackLoopStepResult(dryOut, nBinds); uerr == nil {
				for i := range initVals {
					iv, nv := initVals[i], dryNext[i]
					if iv.Kind == "tensor" && len(iv.Axes) == 0 {
						if nv.Kind == "struct" && isNum(ex.Binds[i].Init, "0") {
							initVals[i] = e.zerosLikeVal(nv)
						} else if nv.Kind == "tensor" && (len(nv.Axes) > 0 || nv.DType != iv.DType) {
							initVals[i] = e.broadcastTo(e.convert(iv, nv.DType), nv.Axes, nv.Dims)
						}
					}
				}
			}
		}
	}

	// A zero-trip fold never needs to slice its (possibly empty) inputs.
	if loopLen == 0 && ex.Kind == "for" {
		if nBinds == 1 {
			return initVals[0], nil
		}
		return &Val{Kind: "tuple", TupleVals: initVals}, nil
	}

	// Build flat while-state: [idx, carry_leaves..., (optional scan_buf_leaves...)].
	var stateInitLeaves []*Val
	stateInitLeaves = append(stateInitLeaves, e.constInt(0))

	carryLeafStarts := make([]int, nBinds)
	carryLeafCounts := make([]int, nBinds)
	for i, iv := range initVals {
		carryLeafStarts[i] = len(stateInitLeaves)
		leaves, _ := iv.FlattenLeaves("")
		carryLeafCounts[i] = len(leaves)
		stateInitLeaves = append(stateInitLeaves, leaves...)
	}

	var scanInitVals []*Val
	var scanLeafStarts []int
	var scanLeafCounts []int
	if ex.Kind == "scan" {
		scanInitVals = make([]*Val, nBinds)
		scanLeafStarts = make([]int, nBinds)
		scanLeafCounts = make([]int, nBinds)
		for i, iv := range initVals {
			tmpl := prependAxisTemplate(iv, ex.AxisVar, loopLen)
			zbuf := e.zerosLikeVal(tmpl)
			scanInitVals[i] = zbuf
			scanLeafStarts[i] = len(stateInitLeaves)
			leaves, _ := zbuf.FlattenLeaves("")
			scanLeafCounts[i] = len(leaves)
			stateInitLeaves = append(stateInitLeaves, leaves...)
		}
	}

	if ex.Exclusive && loopLen == 0 {
		return &Val{Kind: "tuple", TupleVals: []*Val{scanInitVals[0], initVals[0]}}, nil
	}
	nState := len(stateInitLeaves)
	stateTypes := make([]string, nState)
	resSSAs := make([]string, nState)
	condArgs := make([]string, nState)
	bodyArgs := make([]string, nState)
	loopID := e.nextSSA
	e.nextSSA++
	for i, lv := range stateInitLeaves {
		stateTypes[i] = lv.MLIRType()
		resSSAs[i] = e.fresh()
		condArgs[i] = fmt.Sprintf("%%w%d_c%d: %s", loopID, i, stateTypes[i])
		bodyArgs[i] = fmt.Sprintf("%%w%d_b%d", loopID, i)
	}

	// Condition region: idx < loopLen
	condEmitter := &emitter{
		an: e.an, mode: e.mode, precision: e.precision, callStack: e.callStack, dims: e.dims, staticArgs: e.staticArgs,
		consts: e.consts, indent: e.indent + "    ", nextSSA: e.nextSSA, curPath: e.curPath, localSizes: e.localSizes,
	}
	condIdxSSA := strings.SplitN(condArgs[0], ":", 2)[0]
	condRes, _ := condEmitter.emitBinaryOp("<", &Val{Kind: "tensor", SSA: condIdxSSA, DType: "i64"}, condEmitter.constInt(loopLen))
	e.nextSSA = condEmitter.nextSSA

	// Body region
	bodyEmitter := &emitter{
		inspection: e.inspection, context: e.context,
		an: e.an, mode: e.mode, precision: e.precision, callStack: e.callStack, dims: e.dims, staticArgs: e.staticArgs,
		consts: e.consts, indent: e.indent + "    ", nextSSA: e.nextSSA, curPath: e.curPath,
		localSizes: map[string]int64{}, packMap: e.packMap, axisAlias: e.axisAlias,
	}
	for k, v := range e.localSizes {
		bodyEmitter.localSizes[k] = v
	}
	bodyEnv := map[string]*Val{}
	for k, v := range env {
		bodyEnv[k] = v
	}
	stepVal := &Val{Kind: "tensor", SSA: bodyArgs[0], DType: "i64"}
	bodyEnv[ex.AxisVar] = stepVal
	if ex.Reverse {
		// Keep the while counter increasing. Captured tensors use the logical coordinate.
		coordinate, err := bodyEmitter.emitBinaryOp("-", bodyEmitter.constInt(loopLen-1), stepVal)
		if err != nil {
			return nil, err
		}
		bodyEnv[ex.AxisVar] = coordinate
	}
	for i, b := range ex.Binds {
		v, _ := initVals[i].CloneWithSSAs(bodyArgs[carryLeafStarts[i] : carryLeafStarts[i]+carryLeafCounts[i]])
		bodyEnv[b.Name] = v
		bodyEmitter.registerSizesFromVal(v)
	}
	var before *Val
	if ex.Exclusive {
		before = bodyEnv[ex.Binds[0].Name]
	}
	var curScans []*Val
	if ex.Kind == "scan" {
		curScans = make([]*Val, nBinds)
		for i := range ex.Binds {
			v, _ := scanInitVals[i].CloneWithSSAs(bodyArgs[scanLeafStarts[i] : scanLeafStarts[i]+scanLeafCounts[i]])
			curScans[i] = v
		}
	}

	stepOut, err := bodyEmitter.emitLoopBodyStmts(ex.Body, bodyEnv)
	if err != nil {
		return nil, err
	}
	nextVals, err := unpackLoopStepResult(stepOut, nBinds)
	if err != nil {
		return nil, err
	}

	alignedNext := make([]*Val, nBinds)
	for i := range nextVals {
		alignedNext[i], err = bodyEmitter.alignValToTemplate(nextVals[i], initVals[i])
		if err != nil {
			return nil, err
		}
	}

	nextStep, _ := bodyEmitter.emitBinaryOp("+", stepVal, bodyEmitter.constInt(1))
	var retLeaves []*Val
	retLeaves = append(retLeaves, nextStep)
	for _, nv := range alignedNext {
		leaves, _ := nv.FlattenLeaves("")
		retLeaves = append(retLeaves, leaves...)
	}
	if ex.Kind == "scan" {
		for i, nv := range alignedNext {
			if ex.Exclusive {
				nv = before
			}
			updated, err := bodyEmitter.dynamicUpdateSliceAtAxis0(curScans[i], nv, stepVal)
			if err != nil {
				return nil, err
			}
			leaves, _ := updated.FlattenLeaves("")
			retLeaves = append(retLeaves, leaves...)
		}
	}
	e.nextSSA = bodyEmitter.nextSSA

	retSSAsBody := make([]string, len(retLeaves))
	for i, lv := range retLeaves {
		retSSAsBody[i] = lv.SSA
	}
	bodyArgDecls := make([]string, len(bodyArgs))
	for i := range bodyArgs {
		bodyArgDecls[i] = fmt.Sprintf("%s: %s", bodyArgs[i], stateTypes[i])
	}
	initSSAs := make([]string, len(stateInitLeaves))
	for i, lv := range stateInitLeaves {
		initSSAs[i] = lv.SSA
	}

	e.emit(fmt.Sprintf("%s = \"stablehlo.while\"(%s) ({", strings.Join(resSSAs, ", "), strings.Join(initSSAs, ", ")))
	e.emit(fmt.Sprintf("  ^bb0(%s):", strings.Join(condArgs, ", ")))
	e.lines = append(e.lines, condEmitter.lines...)
	e.emit(fmt.Sprintf("    stablehlo.return %s : tensor<i1>", condRes.SSA))
	e.emit("}, {")
	e.emit(fmt.Sprintf("  ^bb0(%s):", strings.Join(bodyArgDecls, ", ")))
	e.lines = append(e.lines, bodyEmitter.lines...)
	e.emit(fmt.Sprintf("    stablehlo.return %s : %s", strings.Join(retSSAsBody, ", "), strings.Join(stateTypes, ", ")))
	e.emit(fmt.Sprintf("}) : (%s) -> (%s)", strings.Join(stateTypes, ", "), strings.Join(stateTypes, ", ")))

	outVals := make([]*Val, nBinds)
	if ex.Kind == "scan" {
		for i := range ex.Binds {
			v, _ := scanInitVals[i].CloneWithSSAs(resSSAs[scanLeafStarts[i] : scanLeafStarts[i]+scanLeafCounts[i]])
			outVals[i] = v
		}
	} else {
		for i := range ex.Binds {
			v, _ := initVals[i].CloneWithSSAs(resSSAs[carryLeafStarts[i] : carryLeafStarts[i]+carryLeafCounts[i]])
			outVals[i] = v
		}
	}
	if ex.Exclusive {
		final, _ := initVals[0].CloneWithSSAs(resSSAs[carryLeafStarts[0] : carryLeafStarts[0]+carryLeafCounts[0]])
		return &Val{Kind: "tuple", TupleVals: []*Val{outVals[0], final}}, nil
	}
	if nBinds == 1 {
		return outVals[0], nil
	}
	return &Val{Kind: "tuple", TupleVals: outVals}, nil
}

// emitPackReduce unrolls `min{p of s} expr`, `max{p of s} expr`, `sum{p of s} expr`,
// or `prod{p of s} expr` across every axis in tuple `s` and combines elementwise.
func (e *emitter) emitPackReduce(ex *syntax.ReduceExpr, env map[string]*Val) (*Val, error) {
	pVar := ex.Dims[0].Name
	packAxes := e.resolvePack(ex.Dims[0].Items[0])
	if len(packAxes) == 0 {
		return nil, fmt.Errorf("empty axis tuple in '%s{%s}'", ex.Op, ex.Dims[0].Display())
	}
	savedAlias := map[string]string{}
	for k, v := range e.axisAlias {
		savedAlias[k] = v
	}
	defer func() { e.axisAlias = savedAlias }()

	var acc *Val
	for _, ax := range packAxes {
		if e.axisAlias == nil {
			e.axisAlias = map[string]string{}
		}
		e.axisAlias[pVar] = ax
		v, err := e.emitExpr(ex.Body, env)
		if err != nil {
			return nil, err
		}
		if acc == nil {
			acc = v
		} else {
			acc, err = e.combineElementwise(ex.Op, acc, v)
			if err != nil {
				return nil, err
			}
		}
	}
	if ex.Op == "mean" {
		acc, err := e.emitBinaryOp("/", acc, e.constFloat(float64(len(packAxes)), acc.DType))
		return acc, err
	}
	return acc, nil
}

func (e *emitter) combineElementwise(op string, a, b *Val) (*Val, error) {
	switch op {
	case "sum", "mean":
		return e.emitBinaryOp("+", a, b)
	case "any":
		return e.emitBinaryOp("or", a, b)
	case "all":
		return e.emitBinaryOp("and", a, b)
	case "prod":
		return e.emitBinaryOp("*", a, b)
	case "min", "max":
		la, lb, axes, dims := e.alignPair(a, b, op)
		hloOp := "stablehlo.minimum"
		if op == "max" {
			hloOp = "stablehlo.maximum"
		}
		out := e.fresh()
		e.emit(fmt.Sprintf("%s = %s %s, %s : %s", out, hloOp, la.SSA, lb.SSA, la.MLIRType()))
		return &Val{Kind: "tensor", SSA: out, Axes: axes, Dims: dims, DType: la.DType}, nil
	default:
		return nil, fmt.Errorf("unsupported axis-tuple reduction op %q", op)
	}
}
