package stablehlo

import (
	"fmt"
	"slices"

	"tensy/check"
	"tensy/syntax"
)

// Only forward a call to its sole reader in the same straight-line scope.
// Keep materialized bindings when a policy, inspection or probe can see them.
func (e *emitter) productConsumers(fn *check.FuncInfo) map[*syntax.AssignStmt]syntax.Expr {
	if e.precision != nil || e.inspection != nil || len(e.probes) != 0 {
		return nil
	}
	pairs := map[*syntax.AssignStmt]syntax.Expr{}
	for i, stmt := range fn.Node.Body {
		var rhs syntax.Expr
		switch s := stmt.(type) {
		case *syntax.AssignStmt:
			rhs = s.Value
		case *syntax.ExprStmt:
			rhs = s.Expr
		}
		var operand syntax.Expr
		switch r := rhs.(type) {
		case *syntax.ReduceExpr:
			operand = r.Body
		case *syntax.Contract:
			operand = r.Left
		}
		if n, ok := operand.(*syntax.Name); ok {
			if source := fn.SingleUseDefs[n.ID]; source != nil {
				// The weights must still have the same binding at both sites.
				if _, contract := rhs.(*syntax.Contract); contract && (i == 0 || fn.Node.Body[i-1] != source) {
					continue
				}
				pairs[source] = rhs
			}
		}
	}
	return pairs
}

// A kernel position can be evaluated independently if every kernel read
// is pointwise. Image gathers can use the current position as a coordinate.
func (e *emitter) pointwiseKernel(expr syntax.Expr, image string) bool {
	safe := func(v syntax.Expr) bool { return e.pointwiseKernel(v, image) }
	switch v := expr.(type) {
	case *syntax.Num, *syntax.Name, *syntax.SizeExpr, *syntax.Coordinate:
		return true
	case *syntax.Unary:
		return safe(v.Operand)
	case *syntax.Binary:
		return safe(v.Left) && safe(v.Right)
	case *syntax.IfExpr:
		return safe(v.Cond) && safe(v.ThenExpr) && safe(v.ElseExpr)
	case *syntax.Block:
		for _, b := range v.Bindings {
			if b.Name == image || !safe(b.Init) {
				return false
			}
		}
		return safe(v.Result)
	case *syntax.CallExpr:
		n, ok := v.Callee.(*syntax.Name)
		if !ok || !syntax.IsPredicateReduction(n.ID) || len(v.Args) != 1 {
			return false
		}
		shape := e.an.VectorShape(v.Args[0])
		return shape != nil && shape.Pack != "" && safe(v.Args[0])
	case *syntax.IndexExpr:
		n, ok := v.Tensor.(*syntax.Name)
		if !ok || n.ID != image {
			return false
		}
		for _, item := range v.Items {
			if !safe(item.Expr) {
				return false
			}
		}
		return true
	}
	return false
}

// Fuse a reduction of the second tuple into a two-tuple comprehension.
// Carry one spatial result and a flat offset, never a tensor of patches.
func (e *emitter) reduceProduct(consumer syntax.Expr, call *syntax.CallExpr, env map[string]*Val, bind func(*Val) error) (*Val, error) {
	op := "sum"
	var red []string
	var k *Val
	switch r := consumer.(type) {
	case *syntax.Contract:
		n, ok := r.Right.(*syntax.Name)
		if !ok || env[n.ID] == nil {
			return nil, nil
		}
		k, red = env[n.ID], e.resolveAxes(r.Axes)
	case *syntax.ReduceExpr:
		op = r.Op
		if op != "sum" && op != "min" && op != "max" {
			return nil, nil
		}
		for _, d := range r.Dims {
			if d.Kind != "ident" && d.Kind != "tuple" {
				return nil, nil
			}
			red = append(red, e.resolvePack(d)...)
		}
	default:
		return nil, nil
	}
	target := call.Callee
	var actual, outputs []syntax.DimArg
	var named []syntax.NamedDim
	if bind, ok := target.(*syntax.DimBind); ok {
		if len(bind.OutDims) > 1 {
			return nil, nil
		}
		outputs = bind.OutDims
		target, actual, named = bind.Callee, bind.InDims, bind.NamedDims
	}
	name, ok := target.(*syntax.Name)
	if !ok {
		return nil, nil
	}
	fn := e.an.Funcs[name.ID]
	if fn == nil || len(fn.InDims) != 2 || !fn.PackDims[fn.InDims[0]] || !fn.PackDims[fn.InDims[1]] ||
		len(fn.ParamShapes) != len(call.Args) || len(fn.Node.Body) == 0 || len(call.Args) == 0 ||
		fn.ReturnShape == nil || fn.ReturnShape.Elem != "float" {
		return nil, nil
	}
	setup := fn.Node.Body[:len(fn.Node.Body)-1]
	for _, st := range setup {
		switch st.(type) {
		case *syntax.DomainDecl, *syntax.AssertStmt:
		default:
			return nil, nil
		}
	}
	stmt, ok := fn.Node.Body[len(setup)].(*syntax.ExprStmt)
	if !ok {
		return nil, nil
	}
	comp, ok := stmt.Expr.(*syntax.Broadcast)
	if !ok || len(comp.Axes) != 2 || comp.Axes[1] != fn.InDims[1] || !slices.Equal(comp.Axes, fn.ReturnShape.Axes) {
		return nil, nil
	}
	grid := comp.Axes[0]
	if grid != fn.InDims[0] && fn.PackSources[grid] != fn.InDims[0] {
		return nil, nil
	}
	image := fn.Node.Params[0].Name
	if !e.pointwiseKernel(comp.Body, image) {
		return nil, nil
	}
	shapeOnly := slices.Equal(fn.ShapeInputs, fn.InDims[1:])
	if !shapeOnly && (k != nil || len(call.Args) != 2) {
		return nil, nil
	}
	for i, ps := range fn.ParamShapes {
		var want []string
		if i == 0 || !shapeOnly {
			want = fn.InDims[i : i+1]
		}
		if ps.HasEllipsis || !slices.Equal(ps.Axes, want) {
			return nil, nil
		}
	}
	packs := e.callAxes(fn.InDims, actual, named)
	spatial, offsets := packs[fn.InDims[0]], packs[fn.InDims[1]]
	resultAxes := spatial
	if grid != fn.InDims[0] {
		resultAxes = e.resolveAxes([]string{grid})
		if len(outputs) > 0 {
			resultAxes = e.resolvePack(outputs[0])
		}
		if len(resultAxes) != len(spatial) {
			return nil, nil
		}
	} else if len(outputs) > 0 {
		return nil, nil
	}
	if !sameAxisSet(red, offsets) || len(offsets) == 0 || len(spatial) == 0 ||
		slices.ContainsFunc(spatial, func(a string) bool { return slices.Contains(offsets, a) }) {
		return nil, nil
	}
	x, err := e.emitExpr(call.Args[0], env)
	if err != nil {
		return nil, err
	}
	args := map[string]*Val{}
	static := map[string]int64{}
	for i, arg := range call.Args[1:] {
		v, err := e.emitExpr(arg, env)
		if err != nil {
			return nil, err
		}
		if !shapeOnly {
			k = v
		} else if len(v.Axes) != 0 || v.Kind != "tensor" {
			return nil, nil
		} else {
			name := fn.Node.Params[i+1].Name
			args[name] = v
			if n, err := e.evalStaticInt(arg, env); err == nil {
				static[name] = n
			}
		}
	}
	if !sameAxisSet(x.Axes, spatial) || k != nil && (k.Kind != "tensor" || !sameAxisSet(k.Axes, offsets)) {
		return nil, nil
	}
	// The local still binds both sets of axes, even without its buffer.
	if bind != nil {
		if err := bind(x); err != nil {
			return nil, err
		}
		if k != nil {
			if err := bind(k); err != nil {
				return nil, err
			}
		}
	}
	x = e.transpose(x, spatial)
	dims := make([]int64, len(offsets))
	if k != nil {
		k = e.transpose(k, offsets)
		dims = k.Dims
	} else {
		for i, a := range offsets {
			dims[i], err = e.sizeOf(a)
			if err != nil {
				return nil, err
			}
		}
	}
	// Evaluate the same length bindings as a materialized call before the
	// loop. Only the output grid determines the accumulator's dimensions.
	sub := *e
	sub.lines = nil
	sub.indent += "    "
	sub.curPath, sub.packMap, sub.axisAlias = fn.Path, packs, nil
	sub.staticArgs, sub.staticScalars = static, nil
	sub.localSizes = map[string]int64{}
	for slot, origin := range fn.PackSources {
		packs[slot] = packs[origin]
	}
	for slot, axes := range packs {
		tags := make([]string, len(axes))
		for j := range tags {
			tags[j] = fmt.Sprintf("$%s_%d", slot, j)
		}
		packs[slot] = tags
	}
	imageArg := *x
	imageArg.Axes = packs[fn.InDims[0]]
	args[image] = &imageArg
	sub.registerSizesFromVal(&imageArg)
	for j, a := range packs[fn.InDims[1]] {
		sub.localSizes[a] = dims[j]
	}
	if len(setup) > 0 {
		if _, err := sub.emitStmts(fn, setup, args); err != nil {
			return nil, err
		}
	}
	gridDims := make([]int64, len(resultAxes))
	for j, axis := range packs[grid] {
		gridDims[j], err = sub.sizeOf(axis)
		if err != nil {
			return nil, err
		}
	}
	count := prodInt64(dims)
	init, combine, err := e.reductionInit(op, e.mode.Accumulate)
	if err != nil {
		return nil, err
	}
	acc := e.broadcastTo(init, resultAxes, gridDims)
	if bind != nil && grid != fn.InDims[0] {
		if err := bind(acc); err != nil {
			return nil, err
		}
	}
	if count == 0 || slices.Contains(gridDims, 0) {
		return acc, nil
	}
	var flat *Val
	if k != nil {
		flat = e.reshape(k, []string{"$offset"}, []int64{count})
	}
	zero, limit := e.constInt(0), e.constInt(count)
	idx, result := e.fresh(), e.fresh()
	typ := acc.MLIRType()
	state := "tensor<i64>, " + typ
	e.emit(fmt.Sprintf(`%s, %s = "stablehlo.while"(%s, %s) ({`, idx, result, zero.SSA, acc.SSA))
	cond, unused, cmp := e.fresh(), e.fresh(), e.fresh()
	e.emit(fmt.Sprintf("  ^bb0(%s: tensor<i64>, %s: %s):", cond, unused, typ))
	e.emit(fmt.Sprintf("    %s = stablehlo.compare LT, %s, %s, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>", cmp, cond, limit.SSA))
	e.emit(fmt.Sprintf("    stablehlo.return %s : tensor<i1>", cmp))
	e.emit("}, {")
	i, carry := e.fresh(), e.fresh()
	e.emit(fmt.Sprintf("  ^bb0(%s: tensor<i64>, %s: %s):", i, carry, typ))
	sub.nextSSA = e.nextSSA
	pos := &Val{Kind: "tensor", SSA: i, DType: "i64"}
	var weight *Val
	if flat != nil {
		weight, err = sub.dynamicSliceDropAxis(flat, "$offset", pos)
		if err != nil {
			return nil, err
		}
		if !shapeOnly {
			args[fn.Node.Params[1].Name] = weight
		}
	}
	// Unravel the nonnegative offset in tuple order.
	coords := &Val{Kind: "components", TupleVals: make([]*Val, len(offsets))}
	rest := i
	for j := len(offsets) - 1; j >= 0; j-- {
		digit := rest
		if j > 0 {
			size := sub.constInt(dims[j])
			digit = sub.fresh()
			sub.emit(fmt.Sprintf("%s = stablehlo.remainder %s, %s : tensor<i64>", digit, rest, size.SSA))
			next := sub.fresh()
			sub.emit(fmt.Sprintf("%s = stablehlo.divide %s, %s : tensor<i64>", next, rest, size.SSA))
			rest = next
		}
		coords.TupleVals[j] = &Val{Kind: "tensor", SSA: digit, DType: "i64"}
	}
	args["$"+fn.InDims[1]] = coords
	value, err := sub.emitExpr(comp.Body, args)
	if err != nil {
		return nil, err
	}
	if shapeOnly && weight != nil {
		value, err = sub.emitBinaryOp("*", value, weight)
		if err != nil {
			return nil, err
		}
	}
	value = sub.broadcastTo(sub.convert(value, acc.DType), packs[grid], gridDims)
	updated := sub.fresh()
	sub.emit(fmt.Sprintf("%s = %s %s, %s : %s", updated, combine, carry, value.SSA, typ))
	next, err := sub.emitBinaryOp("+", pos, sub.constInt(1))
	if err != nil {
		return nil, err
	}
	sub.emit(fmt.Sprintf("stablehlo.return %s, %s : %s", next.SSA, updated, state))
	e.lines = append(e.lines, sub.lines...)
	e.nextSSA = sub.nextSSA
	e.emit(fmt.Sprintf("}) : (%s) -> (%s)", state, state))
	out := *acc
	out.SSA = result
	return &out, nil
}
