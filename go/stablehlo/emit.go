package stablehlo

import (
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"tensy/check"
	"tensy/precision"
	"tensy/schedule"
	"tensy/syntax"
)

// Options controls StableHLO compilation.
type Options struct {
	Inspection *Inspection        // optional collection of decisions for the editor
	FloatDType string             // "f32" (default) or "f64"
	Dims       map[string]int64   // concrete dimension sizes (by axis or domain name)
	LeafDims   map[string][]int64 // optional per-leaf concrete shapes (e.g. "w.d1.wa": {3, 16, 32})
	StaticArgs map[string]int64   // static integer parameter values (e.g. k=2, cap=8)
	Probes     []string           // external probe path patterns (e.g. "gpt2/xl", "**/softmax/ex[b=0]")
	Precision  *precision.Policy  // optional .prec policy for internal floating values
	Schedule   *schedule.Schedule // optional external path-addressed schedule
}

// Compile compiles `entryFn` from a checked Analysis directly to StableHLO MLIR text.
func Compile(an *check.Analysis, entryFn string, opts Options) (*CompiledModule, error) {
	if opts.FloatDType == "" {
		opts.FloatDType = "f32"
	}
	if opts.FloatDType != "f32" && opts.FloatDType != "f64" {
		return nil, fmt.Errorf("unsupported host float format %q", opts.FloatDType)
	}
	finfo, ok := an.Funcs[entryFn]
	if !ok {
		return nil, fmt.Errorf("unknown entry function %q", entryFn)
	}
	e := &emitter{
		an:            an,
		inspection:    opts.Inspection,
		mode:          precision.Uniform(opts.FloatDType),
		precision:     opts.Precision.Resolver(),
		dims:          map[string]int64{},
		leafDims:      opts.LeafDims,
		staticArgs:    map[string]int64{},
		consts:        map[string]float64{},
		indent:        "    ",
		probeSeen:     map[string]bool{},
		sched:         opts.Schedule,
		staticScalars: map[string]int64{},
	}
	for _, rawP := range opts.Probes {
		if strings.TrimSpace(rawP) == "" {
			continue
		}
		ps, err := parseProbeSpec(rawP)
		if err != nil {
			return nil, err
		}
		e.probes = append(e.probes, ps)
	}
	for k, v := range opts.Dims {
		e.dims[k] = v
	}
	for k, v := range opts.StaticArgs {
		e.staticArgs[k] = v
	}
	// Collect top-level numeric constants.
	for _, prog := range an.Programs {
		for _, stmt := range prog.Stmts {
			if as, ok := stmt.(*syntax.AssignStmt); ok {
				if nm, ok := as.Target.(*syntax.Name); ok {
					if num, ok := as.Value.(*syntax.Num); ok {
						if fv, err := strconv.ParseFloat(num.Text, 64); err == nil {
							e.consts[nm.ID] = fv
						}
					}
				}
			}
		}
	}

	// Build entry parameters as flat `@main` arguments.
	env := map[string]*Val{}
	var mainArgDecls []string
	var inputSpecs []LeafSpec
	argIdx := 0
	for i, p := range finfo.Node.Params {
		ps := finfo.ParamShapes[i]
		// Check if this is a static int parameter (like `k : int`, `cap : int`).
		if len(ps.Axes) == 0 && (p.IsLength || ps.Elem == "int" || (p.TypeExpr == nil && p.Shape == nil)) {
			if sv, ok := e.staticArgs[p.Name]; ok {
				env[p.Name] = e.constInt(sv)
				continue
			}
		}
		val, err := e.buildParamVal(finfo.Path, p.Name, ps.Axes, ps.Elem, &argIdx, &mainArgDecls, &inputSpecs)
		if err != nil {
			return nil, fmt.Errorf("param %s: %w", p.Name, err)
		}
		env[p.Name] = val
	}

	// Emit body of entry function.
	leave := e.enter(entryFn, syntax.Span{})
	for _, param := range finfo.Node.Params {
		env[param.Name] = e.bind(param.Name, param.Span, env[param.Name])
	}
	outVal, err := e.emitFuncBody(finfo, env, nil)
	outVal = e.store(outVal, e.mode.Storage)
	e.record("", finfo.Node.Span, e.mode, outVal, false)
	leave()
	if err != nil {
		return nil, err
	}

	if err := e.precision.Check(); err != nil {
		return nil, err
	}
	outVal = e.store(outVal, opts.FloatDType)
	outLeaves, outSpecs := outVal.FlattenLeaves("out")
	if len(outLeaves) == 0 {
		return nil, fmt.Errorf("entry function %q produced no outputs", entryFn)
	}
	// A declared result fixes the order of its axes. The schedule can still override it.
	if finfo.Node.ReturnType != nil {
		for i, lv := range outLeaves {
			var want []string
			for _, a := range append(slices.Clone(finfo.ReturnShape.Axes), lv.Axes...) {
				if slices.Contains(lv.Axes, a) && !slices.Contains(want, a) {
					want = append(want, a)
				}
			}
			outLeaves[i] = e.transpose(lv, want)
			outSpecs[i].Axes, outSpecs[i].Dims = outLeaves[i].Axes, outLeaves[i].Dims
		}
	}
	// Apply any explicit output layout directives from the external schedule.
	if opts.Schedule != nil {
		for i, lv := range outLeaves {
			if want := opts.Schedule.OutputLayout(outSpecs[i].Path); len(want) == len(lv.Axes) && sameAxisSet(lv.Axes, want) {
				if strings.Join(lv.Axes, " ") != strings.Join(want, " ") {
					lv = e.transpose(lv, want)
					outLeaves[i] = lv
					outSpecs[i].Axes = append([]string{}, lv.Axes...)
					outSpecs[i].Dims = append([]int64{}, lv.Dims...)
					e.notes = append(e.notes, fmt.Sprintf("schedule: reordered %s layout to [%s]", outSpecs[i].Path, strings.Join(want, " ")))
				}
			}
		}
	}
	mainOutCount := len(outLeaves)
	for i, leaf := range e.probeLeaves {
		e.probeLeaves[i] = e.store(leaf, opts.FloatDType)
		e.probeSpecs[i].DType = e.probeLeaves[i].DType
	}
	allLeaves := append(append([]*Val{}, outLeaves...), e.probeLeaves...)
	allSpecs := append(append([]LeafSpec{}, outSpecs...), e.probeSpecs...)

	// Build editable default schedule lockfile reflecting all compiler decisions.
	defSched := &schedule.Schedule{}
	sepMode := "auto"
	if opts.Schedule != nil && !opts.Schedule.SeparableEnabled() {
		sepMode = "off"
	}
	boundsMode := "check_bounds"
	if opts.Schedule != nil && opts.Schedule.TrustBounds() {
		boundsMode = "trust_bounds"
	}
	defSched.Rules = append(defSched.Rules, schedule.Rule{
		Target: "*",
		Directives: []schedule.Directive{
			{Key: "separable", Args: []string{sepMode}},
			{Key: boundsMode},
		},
	})
	for _, sp := range outSpecs {
		if len(sp.Axes) >= 2 {
			defSched.Rules = append(defSched.Rules, schedule.Rule{
				Target:     sp.Path,
				Directives: []schedule.Directive{{Key: "layout", Args: append([]string{}, sp.Axes...)}},
			})
		}
	}

	if opts.Inspection != nil {
		opts.Inspection.schedule(opts.Schedule, sepMode, boundsMode, outSpecs)
	}
	var unmatched []string
	for _, ps := range e.probes {
		if !ps.Matched {
			unmatched = append(unmatched, ps.Raw)
		}
	}

	// Assemble MLIR module.
	retTypes := make([]string, len(allLeaves))
	retSSAs := make([]string, len(allLeaves))
	for i, lv := range allLeaves {
		retTypes[i] = lv.MLIRType()
		retSSAs[i] = lv.SSA
	}
	retSig := retTypes[0]
	if len(retTypes) > 1 {
		retSig = "(" + strings.Join(retTypes, ", ") + ")"
	}

	var b strings.Builder
	b.WriteString("module @tensy {\n")
	b.WriteString(fmt.Sprintf("  func.func @main(%s) -> %s {\n", strings.Join(mainArgDecls, ", "), retSig))
	for _, ln := range e.lines {
		b.WriteString(ln)
		b.WriteByte('\n')
	}
	b.WriteString(fmt.Sprintf("    return %s : %s\n", strings.Join(retSSAs, ", "), strings.Join(retTypes, ", ")))
	b.WriteString("  }\n")
	b.WriteString("}\n")

	return &CompiledModule{
		MLIR:            b.String(),
		Inputs:          inputSpecs,
		Outputs:         allSpecs,
		MainOutputCount: mainOutCount,
		Probes:          e.probeSpecs,
		UnmatchedProbes: unmatched,
		DefaultSchedule: defSched.Format(),
		Notes:           e.notes,
	}, nil
}

type emitter struct {
	inspection    *Inspection
	context       string
	an            *check.Analysis
	mode          precision.Mode
	precision     *precision.Resolver
	dims          map[string]int64
	leafDims      map[string][]int64
	staticArgs    map[string]int64
	consts        map[string]float64
	lines         []string
	indent        string
	nextSSA       int
	curPath       string
	localSizes    map[string]int64
	refInputs     map[string]int
	callStack     []string
	probes        []*probeSpec
	probeSeen     map[string]bool
	probeLeaves   []*Val
	probeSpecs    []LeafSpec
	sched         *schedule.Schedule
	notes         []string
	wildMember    string
	wildLeaves    map[*Val]*Val
	staticScalars map[string]int64
	packMap       map[string][]string // axis-pack slot -> constituent caller axes (e.g. "s" -> ["z","h","w"])
	axisAlias     map[string]string   // loop axis binder -> current concrete axis (e.g. "p" -> "z")
}

func sameAxisSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	m := map[string]int{}
	for _, x := range a {
		m[x]++
	}
	for _, x := range b {
		m[x]--
		if m[x] < 0 {
			return false
		}
	}
	return true
}

func (e *emitter) fresh() string {
	s := fmt.Sprintf("%%%d", e.nextSSA)
	e.nextSSA++
	return s
}

func (e *emitter) emit(line string) {
	e.lines = append(e.lines, e.indent+line)
}

func (e *emitter) dtypeOf(elem string) string {
	if base := e.an.Numeric[elem]; base != "" {
		elem = base
	}
	switch elem {
	case "bool":
		return "i1"
	case "int":
		return "i64"
	case "float":
		return e.mode.Compute
	default:
		if _, ok := check.IxTarget(elem); ok {
			return "i64"
		}
		// Domain element types (e.g. `Vocab`) are integer indices.
		if len(elem) > 0 && elem[0] >= 'A' && elem[0] <= 'Z' {
			if _, isStruct := e.an.Types[elem]; !isStruct {
				return "i64"
			}
		}
		return e.mode.Compute
	}
}

func (e *emitter) sizeOf(ax string) (int64, error) {
	if al, ok := e.axisAlias[ax]; ok {
		ax = al
	}
	if packAxes, ok := e.packMap[ax]; ok && len(packAxes) > 0 {
		var prod int64 = 1
		for _, pa := range packAxes {
			sz, err := e.sizeOf(pa)
			if err != nil {
				return 0, err
			}
			prod *= sz
		}
		return prod, nil
	}
	if e.localSizes != nil {
		if v, ok := e.localSizes[ax]; ok {
			return v, nil
		}
	}
	// An unbound reference target in a callee cannot borrow an unrelated
	// entry dimension with the same spelling, or a primed name's base.
	_, refOnly := e.refInputs[ax]
	if v, ok := e.dims[ax]; ok && !refOnly {
		return v, nil
	}
	if fsizes := e.an.DomainSizesByFile[e.curPath]; fsizes != nil {
		if v, ok := fsizes[ax]; ok {
			return int64(v), nil
		}
	}
	// Try base name without trailing quotes (`pos'` -> `pos`).
	base := strings.TrimRight(ax, "'\"")
	if base != ax && !refOnly {
		if e.localSizes != nil {
			if v, ok := e.localSizes[base]; ok {
				return v, nil
			}
		}
		if v, ok := e.dims[base]; ok {
			return v, nil
		}
	}
	return 0, fmt.Errorf("unknown concrete size for axis %q", ax)
}

func (e *emitter) buildParamVal(path, prefix string, outerAxes []string, elem string, argIdx *int, decls *[]string, specs *[]LeafSpec) (*Val, error) {
	e.curPath = path
	if strings.HasPrefix(elem, "(") {
		out := &Val{Kind: "tuple", Axes: outerAxes}
		for i, part := range strings.Split(elem[1:len(elem)-1], ", ") {
			item, err := e.buildParamVal(path, fmt.Sprintf("%s_%d", prefix, i), outerAxes, part, argIdx, decls, specs)
			if err != nil {
				return nil, err
			}
			out.TupleVals = append(out.TupleVals, item)
			out.Dims = item.Dims
		}
		return out, nil
	}
	if ti, isStruct := e.an.Types[elem]; isStruct {
		outerDims := make([]int64, len(outerAxes))
		for i, ax := range outerAxes {
			sz, err := e.sizeOf(ax)
			if err != nil {
				return nil, err
			}
			outerDims[i] = sz
		}
		sv := &Val{
			Kind: "struct", Axes: append([]string{}, outerAxes...), Dims: outerDims,
			TypeName: elem, FieldOrd: append([]string{}, ti.FieldOrder...), Fields: map[string]*Val{},
		}
		for _, fn := range ti.FieldOrder {
			fsh := ti.Fields[fn]
			fullAxes := dedupStr(append(append([]string{}, outerAxes...), fsh.Axes...))
			sub, err := e.buildParamVal(ti.Path, prefix+"."+fn, fullAxes, fsh.Elem, argIdx, decls, specs)
			if err != nil {
				return nil, err
			}
			sv.Fields[fn] = sub
		}
		return sv, nil
	}
	dims := make([]int64, len(outerAxes))
	if ov, ok := e.leafDims[prefix]; ok && len(ov) == len(outerAxes) {
		copy(dims, ov)
	} else {
		for i, ax := range outerAxes {
			sz, err := e.sizeOf(ax)
			if err != nil {
				return nil, err
			}
			dims[i] = sz
		}
	}
	dt := e.dtypeOf(elem)
	ssa := fmt.Sprintf("%%arg%d", *argIdx)
	*argIdx++
	*decls = append(*decls, fmt.Sprintf("%s: %s", ssa, mlirType(dims, dt)))
	*specs = append(*specs, LeafSpec{Path: prefix, Axes: append([]string{}, outerAxes...), Dims: dims, DType: dt})
	return &Val{Kind: "tensor", SSA: ssa, Axes: append([]string{}, outerAxes...), Dims: dims, DType: dt}, nil
}

// ---- Low-level StableHLO builders ----

func (e *emitter) constFloat(v float64, dt string) *Val {
	if dt == "" {
		dt = e.mode.Compute
	}
	if dt == "bf16" {
		return e.convert(e.constFloat(v, "f32"), dt)
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.constant dense<%s> : tensor<%s>", ssa, formatFloatLit(v, dt), dt))
	return &Val{Kind: "tensor", SSA: ssa, DType: dt}
}

func (e *emitter) constInt(v int64) *Val {
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.constant dense<%d> : tensor<i64>", ssa, v))
	return &Val{Kind: "tensor", SSA: ssa, DType: "i64"}
}

func (e *emitter) constBool(v bool) *Val {
	ssa := e.fresh()
	s := "false"
	if v {
		s = "true"
	}
	e.emit(fmt.Sprintf("%s = stablehlo.constant dense<%s> : tensor<i1>", ssa, s))
	return &Val{Kind: "tensor", SSA: ssa, DType: "i1"}
}

func (e *emitter) zerosLike(axes []string, dims []int64, dt string) *Val {
	var sc *Val
	switch dt {
	case "i1":
		sc = e.constBool(false)
	case "i64":
		sc = e.constInt(0)
	default:
		sc = e.constFloat(0, dt)
	}
	if len(dims) == 0 {
		return sc
	}
	return e.broadcastTo(sc, axes, dims)
}

func (e *emitter) zerosLikeVal(v *Val) *Val {
	if v.Kind == "struct" {
		out := &Val{
			Kind: "struct", Axes: append([]string{}, v.Axes...), Dims: append([]int64{}, v.Dims...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range v.FieldOrd {
			out.Fields[fn] = e.zerosLikeVal(v.Fields[fn])
		}
		return out
	}
	return e.zerosLike(v.Axes, v.Dims, v.DType)
}

func (e *emitter) iota(ax string, sz int64) *Val {
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.iota dim = 0 : tensor<%dxi64>", ssa, sz))
	return &Val{Kind: "tensor", SSA: ssa, Axes: []string{ax}, Dims: []int64{sz}, DType: "i64"}
}

func (e *emitter) convert(v *Val, dt string) *Val {
	if v.DType == dt {
		return v
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.convert %s : (%s) -> %s", ssa, v.SSA, v.MLIRType(), mlirType(v.Dims, dt)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: append([]string{}, v.Axes...), Dims: append([]int64{}, v.Dims...), DType: dt}
}

func (e *emitter) transpose(v *Val, targetAxes []string) *Val {
	if v.Kind == "struct" {
		// Transpose outer axes on every leaf.
		out := &Val{
			Kind: "struct", Axes: append([]string{}, targetAxes...), Dims: make([]int64, len(targetAxes)),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for i, a := range targetAxes {
			out.Dims[i] = v.Dims[idxStr(v.Axes, a)]
		}
		for _, fn := range v.FieldOrd {
			fv := v.Fields[fn]
			var fTarget []string
			fTarget = append(fTarget, targetAxes...)
			for _, fa := range fv.Axes {
				if idxStr(fTarget, fa) < 0 {
					fTarget = append(fTarget, fa)
				}
			}
			out.Fields[fn] = e.transpose(fv, fTarget)
		}
		return out
	}
	if equalStrSlice(v.Axes, targetAxes) {
		return v
	}
	perm := make([]int, len(targetAxes))
	newDims := make([]int64, len(targetAxes))
	for i, a := range targetAxes {
		p := idxStr(v.Axes, a)
		perm[i] = p
		newDims[i] = v.Dims[p]
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.transpose %s, dims = [%s] : (%s) -> %s",
		ssa, v.SSA, formatIntSlice(perm), v.MLIRType(), mlirType(newDims, v.DType)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: append([]string{}, targetAxes...), Dims: newDims, DType: v.DType}
}

func (e *emitter) broadcastTo(v *Val, targetAxes []string, targetDims []int64) *Val {
	if equalStrSlice(v.Axes, targetAxes) {
		return v
	}
	if v.Kind == "struct" {
		out := *v
		out.Axes, out.Dims, out.Fields = targetAxes, targetDims, map[string]*Val{}
		for _, name := range v.FieldOrd {
			field := v.Fields[name]
			axes := append([]string{}, targetAxes...)
			dims := append([]int64{}, targetDims...)
			for i, a := range field.Axes {
				if idxStr(v.Axes, a) < 0 {
					axes = append(axes, a)
					dims = append(dims, field.Dims[i])
				}
			}
			out.Fields[name] = e.broadcastTo(field, axes, dims)
		}
		return &out
	}
	// broadcast_in_dim maps each axis of v to its position in targetAxes (also handles transpose!).
	bdims := make([]int, len(v.Axes))
	for i, a := range v.Axes {
		bdims[i] = idxStr(targetAxes, a)
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.broadcast_in_dim %s, dims = [%s] : (%s) -> %s",
		ssa, v.SSA, formatIntSlice(bdims), v.MLIRType(), mlirType(targetDims, v.DType)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: append([]string{}, targetAxes...), Dims: append([]int64{}, targetDims...), DType: v.DType}
}

func (e *emitter) reshape(v *Val, newAxes []string, newDims []int64) *Val {
	if equalInt64Slice(v.Dims, newDims) {
		return &Val{Kind: "tensor", SSA: v.SSA, Axes: append([]string{}, newAxes...), Dims: append([]int64{}, newDims...), DType: v.DType}
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.reshape %s : (%s) -> %s",
		ssa, v.SSA, v.MLIRType(), mlirType(newDims, v.DType)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: append([]string{}, newAxes...), Dims: append([]int64{}, newDims...), DType: v.DType}
}

func promoteDType(a, b, floatDT string) string {
	if floating(a) || floating(b) {
		return floatDT
	}
	if a == "i64" || b == "i64" {
		return "i64"
	}
	return a
}

// mergeAxesPreserveLayout unions the axes of `vals`, starting from the highest-rank
// (and largest-element) operand's axis order so high-rank activations are never
// transposed merely to match a 1D/2D bias or mask.
func mergeAxesPreserveLayout(vals ...*Val) ([]string, []int64) {
	dom := vals[0]
	domElems := prodInt64(dom.Dims)
	for _, v := range vals[1:] {
		el := prodInt64(v.Dims)
		if len(v.Axes) > len(dom.Axes) || (len(v.Axes) == len(dom.Axes) && el > domElems) {
			dom = v
			domElems = el
		}
	}
	axes := append([]string{}, dom.Axes...)
	dims := append([]int64{}, dom.Dims...)
	seen := toSet(axes)
	for _, v := range vals {
		for i, ax := range v.Axes {
			if !seen[ax] {
				seen[ax] = true
				axes = append(axes, ax)
				dims = append(dims, v.Dims[i])
			}
		}
	}
	return axes, dims
}

func (e *emitter) alignPair(a, b *Val, op string) (*Val, *Val, []string, []int64) {
	axes, dims := mergeAxesPreserveLayout(a, b)
	dt := promoteDType(a.DType, b.DType, e.mode.Compute)
	if op == "/" {
		dt = e.mode.Compute
	} else if dt == "i1" && slices.Contains([]string{"+", "-", "*", "//", "%", "^"}, op) {
		dt = "i64" // arithmetic counts booleans
	}
	ab := e.broadcastTo(e.convert(a, dt), axes, dims)
	bb := e.broadcastTo(e.convert(b, dt), axes, dims)
	return ab, bb, axes, dims
}

func (e *emitter) emitUnaryOp(op string, v *Val) (*Val, error) {
	if v.Kind == "components" {
		return mapComponents(len(v.TupleVals), func(i int) (*Val, error) { return e.emitUnaryOp(op, v.TupleVals[i]) })
	}
	if v.Kind == "struct" {
		out := &Val{
			Kind: "struct", Axes: append([]string{}, v.Axes...), Dims: append([]int64{}, v.Dims...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range v.FieldOrd {
			sub, err := e.emitUnaryOp(op, v.Fields[fn])
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}
	if floating(v.DType) {
		v = e.convert(v, e.mode.Compute)
	}
	if op != "not" && v.DType == "i1" {
		v = e.convert(v, "i64")
	}
	if op == "+" {
		return v, nil
	}
	if op == "-" {
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.negate %s : %s", ssa, v.SSA, v.MLIRType()))
		return &Val{Kind: "tensor", SSA: ssa, Axes: v.Axes, Dims: v.Dims, DType: v.DType}, nil
	}
	if op == "not" {
		v = e.convert(v, "i1")
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.not %s : %s", ssa, v.SSA, v.MLIRType()))
		return &Val{Kind: "tensor", SSA: ssa, Axes: v.Axes, Dims: v.Dims, DType: "i1"}, nil
	}
	return nil, fmt.Errorf("unsupported unary op %q", op)
}

// projectPair distributes a tensor operation over the fields of a record.
// A non-record operand is shared by all projections.
func (e *emitter) projectPair(l, r *Val, axes []string, dims []int64, apply func(*Val, *Val) (*Val, error)) (*Val, error) {
	tmpl := l
	if l.Kind != "struct" {
		tmpl = r
	}
	out := &Val{Kind: "struct", Axes: axes, Dims: dims, TypeName: tmpl.TypeName, FieldOrd: tmpl.FieldOrd, Fields: map[string]*Val{}}
	for _, name := range tmpl.FieldOrd {
		lf, rf := l, r
		if l.Kind == "struct" {
			lf = l.Fields[name]
		}
		if r.Kind == "struct" {
			rf = r.Fields[name]
		}
		sub, err := apply(lf, rf)
		if err != nil {
			return nil, err
		}
		out.Fields[name] = sub
	}
	return e.transpose(out, axes), nil
}

func mapComponents(n int, f func(int) (*Val, error)) (*Val, error) {
	out := &Val{Kind: "components", TupleVals: make([]*Val, n)}
	for i := range n {
		v, err := f(i)
		if err != nil {
			return nil, err
		}
		out.TupleVals[i] = v
	}
	return out, nil
}

// Only absent axes broadcast. Inline renames and projections can introduce
// shared names without passing through a local assignment.
func checkShared(vals ...*Val) error {
	for i, v := range vals {
		for _, prev := range vals[:i] {
			for j, axis := range v.Axes {
				if k := idxStr(prev.Axes, axis); k >= 0 && prev.Dims[k] != v.Dims[j] {
					return fmt.Errorf("conflicting extents for index '%s': %d and %d", axis, prev.Dims[k], v.Dims[j])
				}
			}
		}
	}
	return nil
}

// pointwise applies an op whose operands and result share one type.
func (e *emitter) pointwise(op string, args ...*Val) *Val {
	names := make([]string, len(args))
	for i, a := range args {
		names[i] = a.SSA
	}
	out := *args[0]
	out.SSA = e.fresh()
	e.emit(fmt.Sprintf("%s = %s %s : %s", out.SSA, op, strings.Join(names, ", "), out.MLIRType()))
	return &out
}

func (e *emitter) floorMod(l, r *Val) *Val {
	kind := "SIGNED"
	if floating(l.DType) {
		kind = "FLOAT"
	}
	zero := e.broadcastTo(e.convert(e.constInt(0), l.DType), l.Axes, l.Dims)
	compare := func(dir string, a *Val) *Val {
		out := &Val{Kind: "tensor", SSA: e.fresh(), Axes: l.Axes, Dims: l.Dims, DType: "i1"}
		e.emit(fmt.Sprintf("%s = stablehlo.compare %s, %s, %s, %s : (%s, %s) -> %s",
			out.SSA, dir, a.SSA, zero.SSA, kind, l.MLIRType(), l.MLIRType(), out.MLIRType()))
		return out
	}
	m := e.pointwise("stablehlo.remainder", l, r)
	wrong := e.pointwise("stablehlo.and", compare("NE", m), e.pointwise("stablehlo.xor", compare("LT", m), compare("LT", r)))
	fixed := e.pointwise("stablehlo.add", m, r)
	out := *m
	out.SSA = e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.select %s, %s, %s : %s, %s", out.SSA, wrong.SSA, fixed.SSA, m.SSA, wrong.MLIRType(), m.MLIRType()))
	return &out
}

func (e *emitter) emitBinaryOp(op string, l, r *Val) (*Val, error) {
	if err := checkShared(l, r); err != nil {
		return nil, err
	}
	if l.Kind == "components" || r.Kind == "components" {
		if l.Kind == r.Kind && len(l.TupleVals) != len(r.TupleVals) {
			return nil, fmt.Errorf("index tuples require equal arity")
		}
		return mapComponents(max(len(l.TupleVals), len(r.TupleVals)), func(i int) (*Val, error) {
			a, b := l, r
			if l.Kind == "components" {
				a = l.TupleVals[i]
			}
			if r.Kind == "components" {
				b = r.TupleVals[i]
			}
			return e.emitBinaryOp(op, a, b)
		})
	}
	if l.Kind == "struct" || r.Kind == "struct" {
		axes, dims := mergeAxesPreserveLayout(l, r)
		return e.projectPair(l, r, axes, dims, func(a, b *Val) (*Val, error) { return e.emitBinaryOp(op, a, b) })
	}

	if op == "and" || op == "or" {
		axes, dims := mergeAxesPreserveLayout(l, r)
		lb := e.broadcastTo(e.convert(l, "i1"), axes, dims)
		rb := e.broadcastTo(e.convert(r, "i1"), axes, dims)
		ssa := e.fresh()
		sop := "stablehlo.and"
		if op == "or" {
			sop = "stablehlo.or"
		}
		e.emit(fmt.Sprintf("%s = %s %s, %s : %s", ssa, sop, lb.SSA, rb.SSA, lb.MLIRType()))
		return &Val{Kind: "tensor", SSA: ssa, Axes: axes, Dims: dims, DType: "i1"}, nil
	}

	// Comparisons
	cmpDir := map[string]string{"==": "EQ", "!=": "NE", "<": "LT", "<=": "LE", ">": "GT", ">=": "GE"}
	if dir, isCmp := cmpDir[op]; isCmp {
		lb, rb, axes, dims := e.alignPair(l, r, op)
		cmpType := "FLOAT"
		if lb.DType == "i64" {
			cmpType = "SIGNED"
		} else if lb.DType == "i1" {
			cmpType = "UNSIGNED"
		}
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.compare %s, %s, %s, %s : (%s, %s) -> %s",
			ssa, dir, lb.SSA, rb.SSA, cmpType, lb.MLIRType(), rb.MLIRType(), mlirType(dims, "i1")))
		return &Val{Kind: "tensor", SSA: ssa, Axes: axes, Dims: dims, DType: "i1"}, nil
	}

	lb, rb, axes, dims := e.alignPair(l, r, op)
	if op == "//" || op == "%" {
		// l = q * r + m, where m is zero or has the sign of r.
		m := e.floorMod(lb, rb)
		if op == "%" {
			return m, nil
		}
		q := e.pointwise("stablehlo.divide", e.pointwise("stablehlo.subtract", lb, m), rb)
		if floating(q.DType) {
			q = e.pointwise("stablehlo.round_nearest_even", q)
		}
		return q, nil
	}

	opMap := map[string]string{
		"+": "stablehlo.add",
		"-": "stablehlo.subtract",
		"*": "stablehlo.multiply",
		"/": "stablehlo.divide",
		"^": "stablehlo.power",
	}
	sop, ok := opMap[op]
	if !ok {
		return nil, fmt.Errorf("unsupported binary op %q", op)
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = %s %s, %s : %s", ssa, sop, lb.SSA, rb.SSA, lb.MLIRType()))
	return &Val{Kind: "tensor", SSA: ssa, Axes: axes, Dims: dims, DType: lb.DType}, nil
}

func (e *emitter) emitSelect(cond, tv, ev *Val) (*Val, error) {
	for _, v := range []*Val{cond, tv, ev} {
		if v.Kind == "components" {
			n := len(v.TupleVals)
			part := func(x *Val, i int) *Val {
				if x.Kind == "components" {
					return x.TupleVals[i]
				}
				return x
			}
			return mapComponents(n, func(i int) (*Val, error) {
				return e.emitSelect(part(cond, i), part(tv, i), part(ev, i))
			})
		}
	}
	if err := checkShared(cond, tv, ev); err != nil {
		return nil, err
	}
	if tv.Kind == "tuple" || ev.Kind == "tuple" {
		if len(tv.TupleVals) != len(ev.TupleVals) {
			return nil, fmt.Errorf("conditional tuple arity mismatch")
		}
		out := &Val{Kind: "tuple"}
		for i, t := range tv.TupleVals {
			v, err := e.emitSelect(cond, t, ev.TupleVals[i])
			if err != nil {
				return nil, err
			}
			out.TupleVals = append(out.TupleVals, v)
		}
		return out, nil
	}
	if tv.Kind == "struct" || ev.Kind == "struct" {
		axes, dims := mergeAxesPreserveLayout(tv, ev, cond)
		return e.projectPair(tv, ev, axes, dims, func(a, b *Val) (*Val, error) { return e.emitSelect(cond, a, b) })
	}
	axes, dims := mergeAxesPreserveLayout(tv, ev, cond)
	dt := promoteDType(tv.DType, ev.DType, e.mode.Compute)
	cb := e.broadcastTo(e.convert(cond, "i1"), axes, dims)
	tb := e.broadcastTo(e.convert(tv, dt), axes, dims)
	eb := e.broadcastTo(e.convert(ev, dt), axes, dims)
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.select %s, %s, %s : %s, %s",
		ssa, cb.SSA, tb.SSA, eb.SSA, cb.MLIRType(), tb.MLIRType()))
	return &Val{Kind: "tensor", SSA: ssa, Axes: axes, Dims: dims, DType: dt}, nil
}

func (e *emitter) reductionInit(op, dt string) (*Val, string, error) {
	var initVal *Val
	var redOp string
	switch op {
	case "sum", "mean":
		redOp = "stablehlo.add"
		if dt == "i64" {
			initVal = e.constInt(0)
		} else {
			initVal = e.constFloat(0, dt)
		}
	case "prod":
		redOp = "stablehlo.multiply"
		if dt == "i64" {
			initVal = e.constInt(1)
		} else {
			initVal = e.constFloat(1, dt)
		}
	case "max", "argmax":
		redOp = "stablehlo.maximum"
		if dt == "i64" {
			initVal = e.constInt(math.MinInt64)
		} else {
			initVal = e.constFloat(math.Inf(-1), dt)
		}
	case "min", "argmin":
		redOp = "stablehlo.minimum"
		if dt == "i64" {
			initVal = e.constInt(math.MaxInt64)
		} else {
			initVal = e.constFloat(math.Inf(1), dt)
		}
	case "any":
		redOp, initVal = "stablehlo.or", e.constBool(false)
	case "all":
		redOp, initVal = "stablehlo.and", e.constBool(true)
	default:
		return nil, "", fmt.Errorf("unsupported reduce op %q", op)
	}
	return initVal, redOp, nil
}

func (e *emitter) emitReduce(op string, v *Val, redAxes []string) (*Val, error) {
	if v.Kind == "struct" {
		out := &Val{
			Kind: "struct", TypeName: v.TypeName,
			FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		rset := toSet(redAxes)
		for i, a := range v.Axes {
			if !rset[a] {
				out.Axes = append(out.Axes, a)
				out.Dims = append(out.Dims, v.Dims[i])
			}
		}
		for _, fn := range v.FieldOrd {
			sub, err := e.emitReduce(op, v.Fields[fn], redAxes)
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}

	rset := toSet(redAxes)
	var redDims []int
	var outAxes []string
	var outDims []int64
	var redCount int64 = 1
	for i, a := range v.Axes {
		if rset[a] {
			redDims = append(redDims, i)
			redCount *= v.Dims[i]
		} else {
			outAxes = append(outAxes, a)
			outDims = append(outDims, v.Dims[i])
		}
	}
	if syntax.IsIndexReduction(op) {
		if len(redDims) != 1 || len(redAxes) != 1 || redCount == 0 {
			return nil, fmt.Errorf("%s requires one nonempty index", op)
		}
	}
	if len(redDims) == 0 {
		return v, nil
	}

	dt := v.DType
	if op == "mean" {
		dt = e.mode.Compute
	} else if dt == "i1" && !syntax.IsPredicateReduction(op) {
		dt = "i64"
	}
	if floating(dt) {
		v = e.convert(v, e.mode.Compute)
		dt = e.mode.Accumulate
	}
	v = e.convert(v, dt)

	initVal, redOp, err := e.reductionInit(op, dt)
	if err != nil {
		return nil, err
	}

	if syntax.IsIndexReduction(op) {
		return e.emitArgReduce(op, v, initVal, redDims[0], outAxes, outDims), nil
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.reduce(%s init: %s) applies %s across dimensions = [%s] : (%s, %s) -> %s",
		ssa, v.SSA, initVal.SSA, redOp, formatIntSlice(redDims),
		v.MLIRType(), initVal.MLIRType(), mlirType(outDims, dt)))
	res := &Val{Kind: "tensor", SSA: ssa, Axes: outAxes, Dims: outDims, DType: dt}
	if op == "mean" {
		div := e.constFloat(float64(redCount), dt)
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.divide %s, %s : %s", ssa, res.SSA, e.broadcastTo(div, outAxes, outDims).SSA, res.MLIRType()))
		res.SSA = ssa
	}
	return res, nil
}

// Reduce (value, coordinate) in one pass. Equal values, including two NaNs,
// choose the lower coordinate independently of the reduction tree.
func (e *emitter) emitArgReduce(op string, v, init *Val, dim int, axes []string, dims []int64) *Val {
	dir, kind := "GT", "SIGNED"
	if op == "argmin" {
		dir = "LT"
	}
	if floating(v.DType) {
		kind = "FLOAT"
	}
	t := init.MLIRType()
	ix := e.fresh()
	ixType := mlirType(v.Dims, "i64")
	e.emit(fmt.Sprintf("%s = stablehlo.iota dim = %d : %s", ix, dim, ixType))
	zero := e.constInt(0)
	pair := e.fresh()
	e.emit(fmt.Sprintf("%s:2 = stablehlo.reduce(%s init: %s), (%s init: %s) across dimensions = [%d] : (%s, %s, %s, tensor<i64>) -> (%s, %s)",
		pair, v.SSA, init.SSA, ix, zero.SSA, dim, v.MLIRType(), ixType, t, mlirType(dims, v.DType), mlirType(dims, "i64")))
	e.emit(fmt.Sprintf(" reducer(%%a: %s, %%b: %s) (%%i: tensor<i64>, %%j: tensor<i64>) {", t, t))
	compare := func(name, dir, x, y string) {
		e.emit(fmt.Sprintf("  %s = stablehlo.compare %s, %s, %s, %s : (%s, %s) -> tensor<i1>", name, dir, x, y, kind, t, t))
	}
	compare("%better", dir, "%a", "%b")
	compare("%equal", "EQ", "%a", "%b")
	better, equal := "%better", "%equal"
	if kind == "FLOAT" {
		compare("%nanA", "NE", "%a", "%a")
		compare("%nanB", "NE", "%b", "%b")
		e.emit("  %finiteB = stablehlo.not %nanB : tensor<i1>")
		e.emit("  %onlyA = stablehlo.and %nanA, %finiteB : tensor<i1>")
		e.emit("  %both = stablehlo.and %nanA, %nanB : tensor<i1>")
		e.emit("  %wins = stablehlo.or %better, %onlyA : tensor<i1>")
		e.emit("  %ties = stablehlo.or %equal, %both : tensor<i1>")
		better, equal = "%wins", "%ties"
	}
	e.emit("  %first = stablehlo.compare LT, %i, %j, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>")
	e.emit("  %tieBreak = stablehlo.and " + equal + ", %first : tensor<i1>")
	e.emit("  %pick = stablehlo.or " + better + ", %tieBreak : tensor<i1>")
	e.emit("  %value = stablehlo.select %pick, %a, %b : tensor<i1>, " + t)
	e.emit("  %index = stablehlo.select %pick, %i, %j : tensor<i1>, tensor<i64>")
	e.emit("  stablehlo.return %value, %index : " + t + ", tensor<i64>")
	e.emit("}")
	return &Val{Kind: "tensor", SSA: pair + "#1", Axes: axes, Dims: dims, DType: "i64"}
}

func (e *emitter) emitDotGeneral(l, r *Val, contractAxes []string) (*Val, error) {
	if err := checkShared(l, r); err != nil {
		return nil, err
	}
	if l.Kind == "struct" || r.Kind == "struct" {
		axes, dims := mergeAxesPreserveLayout(l, r)
		var keep []string
		var sizes []int64
		for i, a := range axes {
			if idxStr(contractAxes, a) < 0 {
				keep = append(keep, a)
				sizes = append(sizes, dims[i])
			}
		}
		return e.projectPair(l, r, keep, sizes, func(a, b *Val) (*Val, error) { return e.emitDotGeneral(a, b, contractAxes) })
	}
	dt := promoteDType(l.DType, r.DType, e.mode.Compute)
	if dt == "i1" {
		dt = "i64"
	}
	l = e.convert(l, dt)
	r = e.convert(r, dt)

	cset := toSet(contractAxes)
	// Reduce any contracted axis that only appears on one side first.
	var lOnlyRed, rOnlyRed []string
	for _, a := range contractAxes {
		inL := idxStr(l.Axes, a) >= 0
		inR := idxStr(r.Axes, a) >= 0
		if inL && !inR {
			lOnlyRed = append(lOnlyRed, a)
		} else if inR && !inL {
			rOnlyRed = append(rOnlyRed, a)
		}
	}
	var err error
	if len(lOnlyRed) > 0 {
		l, err = e.emitReduce("sum", l, lOnlyRed)
		if err != nil {
			return nil, err
		}
	}
	if len(rOnlyRed) > 0 {
		r, err = e.emitReduce("sum", r, rOnlyRed)
		if err != nil {
			return nil, err
		}
	}

	var batchL, batchR, contL, contR []int
	var outAxes []string
	var outDims []int64
	// Shared axes: either contracted or batched.
	for i, a := range l.Axes {
		j := idxStr(r.Axes, a)
		if j >= 0 {
			if cset[a] {
				contL = append(contL, i)
				contR = append(contR, j)
			} else {
				batchL = append(batchL, i)
				batchR = append(batchR, j)
				outAxes = append(outAxes, a)
				outDims = append(outDims, l.Dims[i])
			}
		}
	}
	// Remaining lhs non-batch, non-contracting axes.
	for i, a := range l.Axes {
		if idxStr(r.Axes, a) < 0 {
			outAxes = append(outAxes, a)
			outDims = append(outDims, l.Dims[i])
		}
	}
	// Remaining rhs non-batch, non-contracting axes.
	for j, a := range r.Axes {
		if idxStr(l.Axes, a) < 0 {
			outAxes = append(outAxes, a)
			outDims = append(outDims, r.Dims[j])
		}
	}

	// If no contracting dims exist, fall back to aligned multiply.
	if len(contL) == 0 {
		return e.emitBinaryOp("*", l, r)
	}

	// StableHLO supports BF16 dot inputs with an F32 result. For other
	// mixed formats round the operands first, then dot in the accumulator type.
	if floating(dt) {
		dt = e.mode.Accumulate
		if !(l.DType == "bf16" && dt == "f32") {
			l = e.convert(l, dt)
			r = e.convert(r, dt)
		}
	}
	var attrParts []string
	if len(batchL) > 0 {
		attrParts = append(attrParts, fmt.Sprintf("batching_dims = [%s] x [%s]", formatIntSlice(batchL), formatIntSlice(batchR)))
	}
	attrParts = append(attrParts, fmt.Sprintf("contracting_dims = [%s] x [%s]", formatIntSlice(contL), formatIntSlice(contR)))
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.dot_general %s, %s, %s : (%s, %s) -> %s",
		ssa, l.SSA, r.SSA, strings.Join(attrParts, ", "), l.MLIRType(), r.MLIRType(), mlirType(outDims, dt)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: outAxes, Dims: outDims, DType: dt}, nil
}

// emitGather handles both unshared gather (`p.we[vo=tk]`) and shared-axis gather (`z[e=tp]`, `v1[vo=y]`).
func (e *emitter) emitGather(op *Val, ax string, idx *Val) (*Val, error) {
	if op.Kind == "struct" {
		if len(idx.Axes) == 0 {
			return e.dynamicSliceDropAxis(op, ax, e.convert(idx, "i64"))
		}
		axes := append([]string{}, idx.Axes...)
		dims := append([]int64{}, idx.Dims...)
		for i, a := range op.Axes {
			if a != ax && idxStr(axes, a) < 0 {
				axes = append(axes, a)
				dims = append(dims, op.Dims[i])
			}
		}
		return e.projectPair(op, idx, axes, dims, func(a, b *Val) (*Val, error) { return e.emitGather(a, ax, b) })
	}
	return e.gatherCoordinates(op, []string{ax}, []*Val{idx})
}

// Build one index vector per output position. A shared, unselected axis
// contributes its own coordinate, so batch dimensions never cross.
func (e *emitter) gatherCoordinates(op *Val, targets []string, coords []*Val) (*Val, error) {
	if len(coords) != len(targets) || len(coords) == 0 {
		return nil, fmt.Errorf("expected %d coordinates for %v, got %d", len(targets), targets, len(coords))
	}
	if op.Kind != "tensor" {
		return nil, fmt.Errorf("expected tensor for coordinate gather")
	}
	axes, dims := mergeAxesPreserveLayout(coords...)
	selected := toSet(targets)
	if len(selected) != len(targets) {
		return nil, fmt.Errorf("duplicate gather axis in %v", targets)
	}
	var startMap []int
	var pieces []string
	pieceDims := append(append([]int64{}, dims...), 1)
	pieceAxes := append(append([]string{}, axes...), "_k")
	add := func(pos int, v *Val) {
		startMap = append(startMap, pos)
		b := e.broadcastTo(v, axes, dims)
		pieces = append(pieces, e.reshape(b, pieceAxes, pieceDims).SSA)
	}
	for i, a := range op.Axes {
		if !selected[a] && idxStr(axes, a) >= 0 {
			add(i, e.iota(a, op.Dims[i]))
		}
	}
	for j, ax := range targets {
		pos := idxStr(op.Axes, ax)
		if pos < 0 {
			return nil, fmt.Errorf("gather: tensor %v lacks axis %q", op.Axes, ax)
		}
		// StableHLO clips out-of-bounds slice starts on each axis.
		add(pos, e.convert(coords[j], "i64"))
	}
	startDims := append(append([]int64{}, dims...), int64(len(pieces)))
	startIdxSSA := pieces[0]
	if len(pieces) > 1 {
		types := make([]string, len(pieces))
		for i := range types {
			types[i] = mlirType(pieceDims, "i64")
		}
		startIdxSSA = e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.concatenate %s, dim = %d : (%s) -> %s",
			startIdxSSA, strings.Join(pieces, ", "), len(dims), strings.Join(types, ", "), mlirType(startDims, "i64")))
	}

	// Compute slice_sizes, collapsed_slice_dims, offset_dims, and output shape.
	collapsedSet := map[int]bool{}
	for _, d := range startMap {
		collapsedSet[d] = true
	}
	var collapsed []int
	sliceSizes := make([]int64, len(op.Dims))
	var keptAxes []string
	var keptDims []int64
	for i, d := range op.Dims {
		if collapsedSet[i] {
			collapsed = append(collapsed, i)
			sliceSizes[i] = 1
		} else {
			sliceSizes[i] = d
			keptAxes = append(keptAxes, op.Axes[i])
			keptDims = append(keptDims, d)
		}
	}
	offsetDims := make([]int, len(keptDims))
	for i := range keptDims {
		offsetDims[i] = len(dims) + i
	}
	outAxes := append(append([]string{}, axes...), keptAxes...)
	outDims := append(append([]int64{}, dims...), keptDims...)
	// An empty grid reads no elements. Even a gather with zero starts
	// cannot request a unit slice along an empty input axis in StableHLO.
	if slices.Contains(outDims, 0) {
		return e.broadcastTo(e.convert(e.constInt(0), op.DType), outAxes, outDims), nil
	}

	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = \"stablehlo.gather\"(%s, %s) {dimension_numbers = #stablehlo.gather<offset_dims = [%s], collapsed_slice_dims = [%s], start_index_map = [%s], index_vector_dim = %d>, indices_are_sorted = false, slice_sizes = array<i64: %s>} : (%s, %s) -> %s",
		ssa, op.SSA, startIdxSSA,
		formatIntSlice(offsetDims), formatIntSlice(collapsed), formatIntSlice(startMap), len(dims),
		formatIntList(sliceSizes),
		op.MLIRType(), mlirType(startDims, "i64"), mlirType(outDims, op.DType)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: outAxes, Dims: outDims, DType: op.DType}, nil
}

// Unreduced index axes select independent batches. The remaining index
// axes enumerate updates, each adding a whole slice of value-only axes.
func (e *emitter) emitScatterAdd(targetAx string, targetSize int64, idx, val *Val, red map[string]bool) *Val {
	var inputBatch, indexBatch, window []int
	var outAxes []string
	var outDims []int64
	for i, a := range idx.Axes {
		if !red[a] {
			inputBatch = append(inputBatch, len(outAxes))
			indexBatch = append(indexBatch, i)
			outAxes = append(outAxes, a)
			outDims = append(outDims, idx.Dims[i])
		}
	}
	target := len(outAxes)
	outAxes = append(outAxes, targetAx)
	outDims = append(outDims, targetSize)
	updateAxes := append([]string{}, idx.Axes...)
	updateDims := append([]int64{}, idx.Dims...)
	for i, a := range val.Axes {
		if idxStr(idx.Axes, a) < 0 {
			window = append(window, len(updateAxes))
			updateAxes = append(updateAxes, a)
			updateDims = append(updateDims, val.Dims[i])
			outAxes = append(outAxes, a)
			outDims = append(outDims, val.Dims[i])
		}
	}
	val = e.broadcastTo(val, updateAxes, updateDims)
	if val.DType == "i1" {
		val = e.convert(val, "i64")
	}
	// StableHLO drops out-of-bounds updates. With index_vector_dim equal
	// to the index rank each element is an implicit one-component index.
	initOut := e.zerosLike(outAxes, outDims, val.DType)
	ssa := e.fresh()
	aArg := e.fresh()
	bArg := e.fresh()
	sumSSA := e.fresh()
	scType := mlirType(nil, val.DType)
	e.emit(fmt.Sprintf("%s = \"stablehlo.scatter\"(%s, %s, %s) ({", ssa, initOut.SSA, idx.SSA, val.SSA))
	e.emit(fmt.Sprintf("  ^bb0(%s: %s, %s: %s):", aArg, scType, bArg, scType))
	e.emit(fmt.Sprintf("    %s = stablehlo.add %s, %s : %s", sumSSA, aArg, bArg, scType))
	e.emit(fmt.Sprintf("    stablehlo.return %s : %s", sumSSA, scType))
	e.emit(fmt.Sprintf("}) {indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [%s], inserted_window_dims = [%d], input_batching_dims = [%s], scatter_indices_batching_dims = [%s], scatter_dims_to_operand_dims = [%d], index_vector_dim = %d>, unique_indices = false} : (%s, %s, %s) -> %s",
		formatIntSlice(window), target, formatIntSlice(inputBatch), formatIntSlice(indexBatch), target, len(idx.Axes), initOut.MLIRType(), idx.MLIRType(), val.MLIRType(), initOut.MLIRType()))
	return &Val{Kind: "tensor", SSA: ssa, Axes: outAxes, Dims: outDims, DType: val.DType}
}

// ---- AST lowering ----

func (e *emitter) emitFuncBody(finfo *check.FuncInfo, env map[string]*Val, outputSizes map[string]int64) (*Val, error) {
	if finfo.DependentData {
		return nil, fmt.Errorf("ragged tensor storage is unsupported in %s", finfo.Node.Name)
	}
	savedPath := e.curPath
	savedSizes := e.localSizes
	savedRefs := e.refInputs
	savedScalars := e.staticScalars
	e.staticScalars = map[string]int64{}
	defer func() { e.staticScalars = savedScalars }()
	e.curPath = finfo.Path
	e.refInputs = finfo.RefInputs
	e.localSizes = outputSizes
	if outputSizes == nil {
		e.localSizes = map[string]int64{}
	}
	if len(e.callStack) == 1 {
		for target := range finfo.RefInputs {
			if n, ok := e.dims[target]; ok {
				e.localSizes[target] = n
			}
		}
	}

	defer func() {
		e.curPath = savedPath
		e.localSizes = savedSizes
		e.refInputs = savedRefs
	}()

	// Register axis sizes from bound parameter values.
	for _, v := range env {
		e.registerSizesFromVal(v)
	}
	if finfo.Node.Name == "smallest" && len(finfo.ParamShapes) == 2 && len(finfo.InDims) == 1 &&
		len(finfo.ParamShapes[0].Axes) == 1 && len(finfo.ParamShapes[1].Axes) == 0 &&
		finfo.ReturnShape != nil && len(finfo.ReturnShape.Axes) == 1 && finfo.ReturnShape.Elem == "&"+finfo.InDims[0] {
		k, ok := e.staticArgs[finfo.Node.Params[1].Name]
		if !ok || k < 0 {
			return nil, fmt.Errorf("smallest requires a nonnegative static count")
		}
		return e.emitSmallest(env[finfo.Node.Params[0].Name], finfo.InDims[0], finfo.ReturnShape.Axes[0], k), nil
	}
	return e.emitStmts(finfo, finfo.Node.Body, env)
}

// The inverse rank in smallest is a stable sort of the original coordinates.
// Slice only the sorted dimension, independently for every broadcast batch.
func (e *emitter) emitSmallest(x *Val, axis, result string, k int64) *Val {
	pos := idxStr(x.Axes, axis)
	n := x.Dims[pos]
	ids := e.broadcastTo(e.iota(axis, n), x.Axes, x.Dims)
	sorted, a, b, ia, ib, less := e.fresh(), e.fresh(), e.fresh(), e.fresh(), e.fresh(), e.fresh()
	scalar := mlirType(nil, x.DType)
	cmp := "FLOAT"
	if strings.HasPrefix(x.DType, "ui") || x.DType == "i1" {
		cmp = "UNSIGNED"
	} else if strings.HasPrefix(x.DType, "i") {
		cmp = "SIGNED"
	}
	e.emit(fmt.Sprintf(`%s:2 = "stablehlo.sort"(%s, %s) ({`, sorted, x.SSA, ids.SSA))
	e.emit(fmt.Sprintf("  ^bb0(%s: %s, %s: %s, %s: tensor<i64>, %s: tensor<i64>):", a, scalar, b, scalar, ia, ib))
	e.emit(fmt.Sprintf("    %s = stablehlo.compare LT, %s, %s, %s : (%s, %s) -> tensor<i1>", less, a, b, cmp, scalar, scalar))
	e.emit(fmt.Sprintf("    stablehlo.return %s : tensor<i1>", less))
	e.emit(fmt.Sprintf("}) {dimension = %d : i64, is_stable = true} : (%s, %s) -> (%s, %s)", pos, x.MLIRType(), ids.MLIRType(), x.MLIRType(), ids.MLIRType()))
	ids.SSA = sorted + "#1"
	out := e.sliceRange(ids, pos, 0, min(n, k))
	out.Axes[pos] = result
	return out
}

func (e *emitter) registerSizesFromVal(v *Val) {
	if v == nil {
		return
	}
	switch v.Kind {
	case "tensor":
		for i, a := range v.Axes {
			e.localSizes[a] = v.Dims[i]
		}
	case "struct":
		for i, a := range v.Axes {
			e.localSizes[a] = v.Dims[i]
		}
		for _, fn := range v.FieldOrd {
			e.registerSizesFromVal(v.Fields[fn])
		}
	case "tuple":
		for _, it := range v.TupleVals {
			e.registerSizesFromVal(it)
		}
	}
}

func (e *emitter) emitStmts(finfo *check.FuncInfo, stmts []syntax.Stmt, env map[string]*Val) (*Val, error) {
	// Record fields have private indices. Only outer tensor bindings
	// participate in the lexical scope's extent constraints.
	bound := map[string]int64{}
	bindSize := func(axis string, size int64) error {
		if prev, ok := bound[axis]; ok && prev != size {
			return fmt.Errorf("conflicting extents for index '%s' in %s: %d and %d", axis, finfo.Node.Name, prev, size)
		}
		bound[axis] = size
		e.localSizes[axis] = size
		return nil
	}
	bind := func(v *Val) error {
		for i, a := range v.Axes {
			if err := bindSize(a, v.Dims[i]); err != nil {
				return err
			}
		}
		return nil
	}
	for _, param := range finfo.Node.Params {
		if param.IsLength {
			size, ok := e.staticArgs[param.Name]
			if !ok || size < 0 {
				return nil, fmt.Errorf("%s requires a nonnegative static length for '%s'", finfo.Node.Name, param.Name)
			}
			if err := bindSize(param.Name, size); err != nil {
				return nil, err
			}
		}
		if v := env[param.Name]; v != nil {
			if err := bind(v); err != nil {
				return nil, err
			}
		}
	}
	var last *Val
	bindExtent := func(axis string, expr syntax.Expr) error {
		if finfo.PackSources[axis] != "" {
			for i, a := range e.resolveAxes([]string{axis}) {
				n, err := e.evalStaticComponent(expr, env, i)
				if err != nil {
					return fmt.Errorf("length of %s: %w", axis, err)
				}
				if n < 0 {
					return fmt.Errorf("negative length for %s component %d", axis, i)
				}
				if err := bindSize(a, n); err != nil {
					return err
				}
			}
			return nil
		}
		if len(finfo.ExtentAxes[axis]) > 0 {
			v, err := e.emitExpr(expr, env)
			if err != nil {
				return err
			}
			env["|"+axis+"|"] = v
			return nil
		}
		iv, err := e.evalStaticInt(expr, env)
		if err != nil {
			return fmt.Errorf("size |%s|: %w", axis, err)
		}
		return bindSize(axis, iv)
	}
	consumers := e.productConsumers(finfo)
	reduced := map[syntax.Expr]*Val{}
	for _, st := range stmts {
		switch s := st.(type) {
		case *syntax.AssertStmt:
			if n, err := e.evalStaticInt(s.Expr, env); err == nil && n == 0 {
				return nil, fmt.Errorf("shape assertion failed in %s at line %d", finfo.Node.Name, s.Span.Line)
			}
			continue
		case *syntax.LogStmt:
			continue
		case *syntax.DomainDecl:
			if s.SizeExpr != nil {
				for _, ax := range s.Names {
					if err := bindExtent(ax, s.SizeExpr); err != nil {
						return nil, err
					}
				}
			}
			continue
		case *syntax.AssignStmt:
			// Capture operands here, before any intervening rebinding.
			if call, ok := s.Value.(*syntax.CallExpr); ok && consumers[s] != nil {
				r := consumers[s]
				v, err := e.reduceProduct(r, call, env, bind)
				if err != nil {
					return nil, err
				}
				if v != nil {
					reduced[r] = v
					continue
				}
			}
			v := reduced[s.Value]
			if v == nil {
				var err error
				v, err = e.assignment(s, env)
				if err != nil {
					return nil, err
				}
			}
			if tup, ok := s.Target.(*syntax.TupleExpr); ok && v.Kind == "tuple" {
				for k := 0; k < len(tup.Items) && k < len(v.TupleVals); k++ {
					if nm := exprLHSName(tup.Items[k]); nm != "" {
						env[nm] = v.TupleVals[k]
						if err := bind(v.TupleVals[k]); err != nil {
							return nil, err
						}
						e.maybeRecordProbe(nm, v.TupleVals[k])
					}
				}
				continue
			}
			if nm := exprLHSName(s.Target); nm != "" {
				env[nm] = v
				if err := bind(v); err != nil {
					return nil, err
				}
				e.bindStaticInt(nm, s.Value, env)
				e.maybeRecordProbe(nm, v)
			}
		case *syntax.ExprStmt:
			last = reduced[s.Expr]
			if last == nil {
				var err error
				last, err = e.emitExpr(s.Expr, env)
				if err != nil {
					return nil, err
				}
			}
		}
	}
	return last, nil
}

func evalConstFloat(expr syntax.Expr) (float64, bool) {
	switch v := expr.(type) {
	case *syntax.Num:
		f, err := strconv.ParseFloat(v.Text, 64)
		return f, err == nil
	case *syntax.Unary:
		f, ok := evalConstFloat(v.Operand)
		if !ok {
			return 0, false
		}
		if v.Op == "-" {
			return -f, true
		}
		if v.Op == "+" {
			return f, true
		}
	case *syntax.Binary:
		l, lok := evalConstFloat(v.Left)
		r, rok := evalConstFloat(v.Right)
		if !lok || !rok {
			return 0, false
		}
		switch v.Op {
		case "+":
			return l + r, true
		case "-":
			return l - r, true
		case "*":
			return l * r, true
		case "/":
			if r != 0 {
				return l / r, true
			}
		}
	}
	return 0, false
}

func (e *emitter) bindStaticInt(name string, expr syntax.Expr, env map[string]*Val) {
	if n, err := e.evalStaticInt(expr, env); err == nil {
		if e.staticScalars == nil {
			e.staticScalars = map[string]int64{}
		}
		e.staticScalars[name] = n
	} else {
		delete(e.staticScalars, name)
	}
}

func (e *emitter) evalStaticInt(expr syntax.Expr, env map[string]*Val) (int64, error) {
	return e.evalStaticComponent(expr, env, -1)
}

// Evaluate one tuple position using the same integer rules as scalar lengths.
func (e *emitter) evalStaticComponent(expr syntax.Expr, env map[string]*Val, index int) (int64, error) {
	eval := func(x syntax.Expr) (int64, error) { return e.evalStaticComponent(x, env, index) }
	switch v := expr.(type) {
	case *syntax.Num:
		return strconv.ParseInt(v.Text, 10, 64)
	case *syntax.SizeExpr:
		if nm, ok := v.Expr.(*syntax.Name); ok {
			if axes := e.packMap[nm.ID]; len(axes) > 0 {
				if index < 0 || index >= len(axes) {
					return 0, fmt.Errorf("expected a component of (%s)", nm.ID)
				}
				return e.sizeOf(axes[index])
			}
			return e.sizeOf(nm.ID)
		}
	case *syntax.IfExpr:
		c, err := eval(v.Cond)
		if err != nil {
			return 0, err
		}
		if c != 0 {
			return eval(v.ThenExpr)
		}
		return eval(v.ElseExpr)
	case *syntax.Name:
		if n, ok := e.staticScalars[v.ID]; ok {
			return n, nil
		}
		if sv, ok := e.staticArgs[v.ID]; ok {
			return sv, nil
		}
		if env[v.ID] == nil {
			if n, ok := e.an.Initializers[e.curPath][v.ID].(*syntax.Num); ok {
				return strconv.ParseInt(n.Text, 10, 64)
			}
			if n, ok := e.localSizes[v.ID]; ok {
				return n, nil
			}
		}
	case *syntax.Unary:
		x, err := eval(v.Operand)
		if err != nil {
			return 0, err
		}
		if v.Op == "-" {
			return -x, nil
		}
		return x, nil
	case *syntax.Binary:
		l, err := eval(v.Left)
		if err != nil {
			return 0, err
		}
		r, err := eval(v.Right)
		if err != nil {
			return 0, err
		}
		switch v.Op {
		case "+":
			return l + r, nil
		case "-":
			return l - r, nil
		case "*":
			return l * r, nil
		case "//", "/":
			if r == 0 {
				return 0, fmt.Errorf("division by zero")
			}
			q := l / r
			if v.Op == "//" && l%r != 0 && (l < 0) != (r < 0) {
				q--
			}
			return q, nil
		case "<", "<=", ">", ">=", "==", "!=":
			if v.Op == "<" && l < r || v.Op == "<=" && l <= r || v.Op == ">" && l > r ||
				v.Op == ">=" && l >= r || v.Op == "==" && l == r || v.Op == "!=" && l != r {
				return 1, nil
			}
			return 0, nil
		case "..":
			return r - l, nil
		case "..=":
			return r - l + 1, nil
		}
	}
	return 0, fmt.Errorf("cannot evaluate static int expression %T", expr)
}

// lead repeats a value over the axes it lacks and puts them first. Tuples do so per item.
func (e *emitter) lead(v *Val, lead []string) (*Val, error) {
	if v.Kind == "tuple" {
		items := make([]*Val, len(v.TupleVals))
		for i, item := range v.TupleVals {
			var err error
			if items[i], err = e.lead(item, lead); err != nil {
				return nil, err
			}
		}
		return &Val{Kind: "tuple", TupleVals: items}, nil
	}
	axes := append([]string{}, lead...)
	for _, a := range v.Axes {
		if idxStr(axes, a) < 0 {
			axes = append(axes, a)
		}
	}
	dims := make([]int64, len(axes))
	for i, a := range axes {
		if j := idxStr(v.Axes, a); j >= 0 {
			dims[i] = v.Dims[j]
			continue
		}
		var err error
		if dims[i], err = e.sizeOf(a); err != nil {
			return nil, err
		}
	}
	return e.broadcastTo(v, axes, dims), nil
}

func (e *emitter) emitExpr(expr syntax.Expr, env map[string]*Val) (*Val, error) {
	v, err := e.emitValue(expr, env)
	if err != nil {
		return nil, err
	}
	for _, axis := range e.an.StepAxes[expr] {
		v, err = e.emitGather(v, axis, env[axis])
		if err != nil {
			return nil, err
		}
	}
	return v, nil
}

func (e *emitter) emitValue(expr syntax.Expr, env map[string]*Val) (*Val, error) {
	switch ex := expr.(type) {
	case *syntax.Coordinate:
		if sh := e.an.VectorShape(ex); sh != nil && sh.Pack != "" {
			if fixed := env["$"+ex.ID]; fixed != nil {
				return fixed, nil
			}
			axes := e.resolvePack(syntax.DimArg{Kind: "ident", Name: ex.ID})
			return mapComponents(len(axes), func(i int) (*Val, error) {
				sz, err := e.sizeOf(axes[i])
				if err != nil {
					return nil, err
				}
				return e.iota(axes[i], sz), nil
			})
		}
		sz, err := e.sizeOf(ex.ID)
		if err != nil {
			return nil, err
		}
		return e.iota(ex.ID, sz), nil
	case *syntax.Typed:
		data := syntax.Literal(ex.Value)
		var axes []string
		var dims []int64
		if ex.Values != nil {
			for _, d := range ex.Type.Shape.FlatItems() {
				axes = append(axes, d.Name)
			}
			dims = []int64{int64(len(ex.Values))}
			data = "[" + strings.Join(ex.Values, ", ") + "]"
		} else if data == "" {
			return e.emitExpr(ex.Value, env)
		}
		dt := e.dtypeOf(ex.Storage)
		v := &Val{Kind: "tensor", SSA: e.fresh(), Axes: axes, Dims: dims, DType: dt}
		if dt == "bf16" {
			v.DType = "f32"
		}
		e.emit(fmt.Sprintf("%s = stablehlo.constant dense<%s> : %s", v.SSA, data, v.MLIRType()))
		return e.convert(v, dt), nil
	case *syntax.Block:
		local := maps.Clone(env)
		scalars, args := e.staticScalars, e.staticArgs
		e.staticScalars, e.staticArgs = maps.Clone(scalars), maps.Clone(args)
		defer func() { e.staticScalars, e.staticArgs = scalars, args }()
		for _, b := range ex.Bindings {
			v, err := e.emitExpr(b.Init, local)
			if err != nil {
				return nil, err
			}
			e.bindStaticInt(b.Name, b.Init, local)
			delete(e.staticArgs, b.Name)
			local[b.Name] = v
		}
		return e.emitExpr(ex.Result, local)
	case *syntax.Broadcast:
		v, err := e.emitExpr(ex.Body, env)
		if err != nil {
			return nil, err
		}
		return e.lead(v, e.resolveAxes(ex.Axes))
	case *syntax.Num:
		if iv, err := strconv.ParseInt(ex.Text, 10, 64); err == nil {
			return e.constInt(iv), nil
		}
		fv, err := strconv.ParseFloat(ex.Text, 64)
		if err != nil {
			return nil, err
		}
		return e.constFloat(fv, e.mode.Compute), nil
	case *syntax.Name:
		if v, ok := env[ex.ID]; ok {
			return v, nil
		}
		if typed := e.an.Initializers[e.curPath][ex.ID]; typed != nil {
			return e.emitExpr(typed, env)
		}
		// Compile-time function passed as argument (design/function-arguments.md)
		if fi, ok := e.an.Funcs[ex.ID]; ok {
			return &Val{Kind: "func", FnInfo: fi}, nil
		}
		// Axis-tuple loop alias (`p` inside `for p of s` or `min{p of s}`)
		axName := ex.ID
		if al, ok := e.axisAlias[axName]; ok {
			axName = al
		}
		switch axName {
		case "inf":
			return e.constFloat(math.Inf(1), e.mode.Compute), nil
		case "pi":
			return e.constFloat(math.Pi, e.mode.Compute), nil
		case "true":
			return e.constBool(true), nil
		case "false":
			return e.constBool(false), nil
		}
		if c, ok := e.consts[axName]; ok {
			return e.constFloat(c, e.mode.Compute), nil
		}
		sz, err := e.sizeOf(axName)
		if err != nil {
			return nil, fmt.Errorf("unresolved name %q: %w", axName, err)
		}
		if _, alias := e.axisAlias[ex.ID]; alias {
			return e.iota(axName, sz), nil
		}
		return e.constInt(sz), nil
	case *syntax.SizeExpr:
		if nm, ok := ex.Expr.(*syntax.Name); ok {
			if sh := e.an.VectorShape(ex); sh != nil && sh.Pack != "" {
				axes := e.resolvePack(syntax.DimArg{Kind: "ident", Name: nm.ID})
				return mapComponents(len(axes), func(i int) (*Val, error) {
					sz, err := e.sizeOf(axes[i])
					if err != nil {
						return nil, err
					}
					return e.constInt(sz), nil
				})
			}
			if sh := e.an.VectorShape(ex); sh != nil && (len(sh.Axes) > 0 || len(e.an.StepAxes[ex]) > 0) {
				v := env["|"+nm.ID+"|"]
				if v == nil && (env[nm.ID] != nil || e.an.Initializers[e.curPath][nm.ID] != nil) {
					return e.emitExpr(nm, env)
				}
				if v == nil {
					return nil, fmt.Errorf("missing lengths for |%s|", nm.ID)
				}
				return v, nil
			}
			sz, err := e.sizeOf(nm.ID)
			if err != nil {
				return nil, err
			}
			return e.constInt(sz), nil
		}
		inner, err := e.emitExpr(ex.Expr, env)
		if err != nil {
			return nil, err
		}
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = stablehlo.abs %s : %s", ssa, inner.SSA, inner.MLIRType()))
		return &Val{Kind: "tensor", SSA: ssa, Axes: inner.Axes, Dims: inner.Dims, DType: inner.DType}, nil
	case *syntax.TupleExpr:
		items := make([]*Val, len(ex.Items))
		for i, it := range ex.Items {
			v, err := e.emitExpr(it, env)
			if err != nil {
				return nil, err
			}
			items[i] = v
		}
		return &Val{Kind: "tuple", TupleVals: items}, nil
	case *syntax.Unary:
		v, err := e.emitExpr(ex.Operand, env)
		if err != nil {
			return nil, err
		}
		return e.emitUnaryOp(ex.Op, v)
	case *syntax.Binary:
		lv, err := e.emitExpr(ex.Left, env)
		if err != nil {
			return nil, err
		}
		// Strength-reduce small constant exponents (`x^1`, `x^2`, `x^3`, `x^0.5`) to multiply/sqrt!
		if ex.Op == "^" {
			if pVal, ok := evalConstFloat(ex.Right); ok {
				switch pVal {
				case 1:
					return e.emitUnaryOp("+", lv)
				case 2:
					return e.emitBinaryOp("*", lv, lv)
				case 3:
					sq, err := e.emitBinaryOp("*", lv, lv)
					if err != nil {
						return nil, err
					}
					return e.emitBinaryOp("*", sq, lv)
				case 0.5:
					return e.emitScalarBuiltin("sqrt", []*Val{lv})
				}
			}
		}
		rv, err := e.emitExpr(ex.Right, env)
		if err != nil {
			return nil, err
		}
		return e.emitBinaryOp(ex.Op, lv, rv)
	case *syntax.IfExpr:
		if e.an.ProvenInBounds[ex.Cond] {
			return e.emitExpr(ex.ThenExpr, env)
		}
		cv, err := e.emitExpr(ex.Cond, env)
		if err != nil {
			return nil, err
		}
		// True short-circuiting control flow (`stablehlo.if`) for scalar conditions guarding
		// function calls or struct expressions (e.g. skipping padded `-1` labels in LSD scans!).
		if cv.Kind == "tensor" && len(cv.Dims) == 0 && (exprHasCall(ex.ThenExpr) || exprHasCall(ex.ElseExpr)) {
			return e.emitScalarIf(cv, ex.ThenExpr, ex.ElseExpr, env)
		}
		tv, err := e.emitExpr(ex.ThenExpr, env)
		if err != nil {
			return nil, err
		}
		ev, err := e.emitExpr(ex.ElseExpr, env)
		if err != nil {
			return nil, err
		}
		return e.emitSelect(cv, tv, ev)
	case *syntax.Contract:
		if call, ok := ex.Left.(*syntax.CallExpr); ok {
			if v, err := e.reduceProduct(ex, call, env, nil); v != nil || err != nil {
				return v, err
			}
		}
		lv, err := e.emitExpr(ex.Left, env)
		if err != nil {
			return nil, err
		}
		rv, err := e.emitExpr(ex.Right, env)
		if err != nil {
			return nil, err
		}
		return e.emitDotGeneral(lv, rv, e.resolveAxes(ex.Axes))
	case *syntax.LoopExpr:
		return e.emitLoop(ex, env)
	case *syntax.ReduceExpr:
		// Parallel axis-tuple reduction: `min{p of s} expr` / `sum{p of (h w)} expr`
		if len(ex.Dims) == 1 && ex.Dims[0].Kind == "pack_of" {
			return e.emitPackReduce(ex, env)
		}
		if call, ok := ex.Body.(*syntax.CallExpr); ok {
			if v, err := e.reduceProduct(ex, call, env, nil); v != nil || err != nil {
				return v, err
			}
		}
		var redAxes []string
		for _, d := range ex.Dims {
			redAxes = append(redAxes, e.resolvePack(d)...)
		}
		if slices.Contains(redAxes, "*") {
			return e.emitWildcardReduce(ex, redAxes, env)
		}
		// Pattern 0: Automatic separable-filter contraction splitting (design/separable-filters.md Option B)!
		if ex.Op == "sum" && len(redAxes) >= 2 {
			if sv, ok, err := e.trySeparableConv(ex.Body, redAxes, env); err != nil {
				return nil, err
			} else if ok {
				return sv, nil
			}
		}
		// Pattern 1: O(N*D) scatter-add for `sum{red} val * (idx == ax)`!
		if ex.Op == "sum" {
			factors := flattenMul(ex.Body)
			if len(factors) == 2 {
				if sc, ok, err := e.tryScatterAdd(factors, redAxes, env); err != nil {
					return nil, err
				} else if ok {
					return sc, nil
				}
				// Pattern 2: Fuse 2-factor sum{red} (a * b) into dot_general!
				av, err := e.emitExpr(factors[0], env)
				if err != nil {
					return nil, err
				}
				bv, err := e.emitExpr(factors[1], env)
				if err != nil {
					return nil, err
				}
				if av.Kind == "tensor" && bv.Kind == "tensor" {
					return e.emitDotGeneral(av, bv, redAxes)
				}
			}
		}
		bv, err := e.emitExpr(ex.Body, env)
		if err != nil {
			return nil, err
		}
		if syntax.IsPrimitiveReduction(ex.Op) {
			return e.emitReduce(ex.Op, bv, redAxes)
		}
		if fn, ok := e.an.Funcs[ex.Op]; ok {
			return e.emitUserCall(ex.Span, fn, ex.Dims, nil, nil, false, []*Val{bv})
		}
		return nil, fmt.Errorf("unsupported reduction %q", ex.Op)
	case *syntax.AxisOp:
		// Bound function value passed as argument (e.g. `blur1{k=kz}` in `blocked(blur1{k=kz}, ...)`)
		if nm, ok := ex.Tensor.(*syntax.Name); ok && env[nm.ID] == nil {
			if fi, isFn := e.an.Funcs[nm.ID]; isFn {
				var named []syntax.NamedDim
				for _, op := range ex.Ops {
					if op.Target.Kind == "ident" {
						named = append(named, syntax.NamedDim{Slot: op.Target.Name, Arg: op.Source})
					}
				}
				return &Val{Kind: "func", FnInfo: fi, FnNamedDims: named}, nil
			}
		}
		cur, err := e.emitExpr(ex.Tensor, env)
		if err != nil {
			return nil, err
		}
		for _, op := range ex.Ops {
			src := e.resolvePack(op.Source)
			dst := e.resolvePack(op.Target)
			if len(src) == 1 && len(dst) == 1 {
				// Pure rename (zero-copy!)
				ax := append([]string{}, cur.Axes...)
				p := idxStr(ax, src[0])
				if p >= 0 {
					ax[p] = dst[0]
				}
				cp := *cur
				cp.Axes = ax
				cur = &cp
			} else if len(src) > 1 && len(dst) == 1 {
				// Ravel `x{tok=ravel(gz gy gx)}`
				firstPos := len(cur.Axes)
				for _, a := range src {
					if p := idxStr(cur.Axes, a); p >= 0 && p < firstPos {
						firstPos = p
					}
				}
				sset := toSet(src)
				var rem []string
				for _, a := range cur.Axes {
					if !sset[a] {
						rem = append(rem, a)
					}
				}
				if firstPos > len(rem) {
					firstPos = len(rem)
				}
				ordered := append(append(append([]string{}, rem[:firstPos]...), src...), rem[firstPos:]...)
				cur = e.transpose(cur, ordered)
				var flatSz int64 = 1
				for i := firstPos; i < firstPos+len(src); i++ {
					flatSz *= cur.Dims[i]
				}
				newAxes := append(append(append([]string{}, rem[:firstPos]...), dst[0]), rem[firstPos:]...)
				newDims := make([]int64, 0, len(newAxes))
				newDims = append(newDims, cur.Dims[:firstPos]...)
				newDims = append(newDims, flatSz)
				newDims = append(newDims, cur.Dims[firstPos+len(src):]...)
				cur = e.reshape(cur, newAxes, newDims)
			} else if len(src) == 1 && len(dst) > 1 {
				// Unravel `x{(gz pz)=vz}`
				p := idxStr(cur.Axes, src[0])
				if p < 0 {
					return nil, fmt.Errorf("unravel: axis %q not in [%s]", src[0], strings.Join(cur.Axes, " "))
				}
				total := cur.Dims[p]
				dstDims := make([]int64, len(dst))
				unknownIdx := -1
				var knownProd int64 = 1
				for i, a := range dst {
					if sz, err := e.sizeOf(a); err == nil {
						dstDims[i] = sz
						knownProd *= sz
					} else {
						unknownIdx = i
					}
				}
				if unknownIdx >= 0 {
					dstDims[unknownIdx] = total / knownProd
					e.localSizes[dst[unknownIdx]] = dstDims[unknownIdx]
				}
				newAxes := append(append(append([]string{}, cur.Axes[:p]...), dst...), cur.Axes[p+1:]...)
				newDims := append(append(append([]int64{}, cur.Dims[:p]...), dstDims...), cur.Dims[p+1:]...)
				cur = e.reshape(cur, newAxes, newDims)
			}
		}
		return cur, nil
	case *syntax.IndexExpr:
		cur, err := e.emitExpr(ex.Tensor, env)
		if err != nil {
			return nil, err
		}
		for _, item := range ex.Items {
			tgtAxes := e.resolvePack(*item.Target)
			sh := e.an.VectorShape(item.Expr)
			if len(tgtAxes) != 1 || (sh != nil && sh.Pack != "") {
				iv, err := e.emitExpr(item.Expr, env)
				if err != nil {
					return nil, err
				}
				cur, err = e.gatherCoordinates(cur, tgtAxes, iv.TupleVals)
				if err != nil {
					return nil, err
				}
				continue
			}
			ax := tgtAxes[0]
			// Fast path: static integer index (`xl[l = |l| - 1]`, `x[a = 0]`).
			if stIdx, err := e.evalStaticInt(item.Expr, env); err == nil {
				cur, err = e.sliceDropAxis(cur, ax, stIdx)
				if err != nil {
					return nil, err
				}
				continue
			}
			// Fast zero-copy slice+rename for `xl[a = tok]` where `tok` is a fresh index `0..|tok|` (|tok| <= |a|).
			if rnm, ok := item.Expr.(*syntax.Coordinate); ok {
				if idxStr(cur.Axes, rnm.ID) < 0 {
					if pos := idxStr(cur.Axes, ax); pos >= 0 {
						if rsz, err := e.sizeOf(rnm.ID); err == nil && rsz <= cur.Dims[pos] {
							cur = e.sliceRange(cur, pos, 0, rsz)
							newAxes := append([]string{}, cur.Axes...)
							newAxes[pos] = rnm.ID
							cur = &Val{Kind: cur.Kind, SSA: cur.SSA, Axes: newAxes, Dims: cur.Dims, DType: cur.DType}
							continue
						}
					}
				}
			}
			iv, err := e.emitExpr(item.Expr, env)
			if err != nil {
				return nil, err
			}
			cur, err = e.emitGather(cur, ax, iv)
			if err != nil {
				return nil, err
			}
		}
		return cur, nil
	case *syntax.MemberExpr:
		ov, err := e.emitExpr(ex.Obj, env)
		if err != nil {
			return nil, err
		}
		if ov.Kind == "struct" {
			if e.wildMember != "" && ex.Attr == e.wildMember {
				if lv, ok := e.wildLeaves[ov]; ok {
					return lv, nil
				}
			}
			f, ok := ov.Fields[ex.Attr]
			if !ok {
				return nil, fmt.Errorf("struct %s has no field %q", ov.TypeName, ex.Attr)
			}
			return f, nil
		}
		return nil, fmt.Errorf("cannot resolve member .%s", ex.Attr)
	case *syntax.StructLit:
		ti, ok := e.an.Types[ex.TypeName]
		if !ok {
			return nil, fmt.Errorf("unknown struct %q", ex.TypeName)
		}
		fields := map[string]*Val{}
		var extraAxes []string
		var extraDims []int64
		for _, f := range ex.Fields {
			fv, err := e.emitExpr(f.Value, env)
			if err != nil {
				return nil, err
			}
			fields[f.Name] = fv
			exp := ti.Fields[f.Name]
			eset := toSet(exp.Axes)
			for i, a := range fv.Axes {
				if !eset[a] && idxStr(extraAxes, a) < 0 {
					extraAxes = append(extraAxes, a)
					extraDims = append(extraDims, fv.Dims[i])
				}
			}
		}
		// Normalize leaf axis order to extraAxes + field.Axes.
		for _, fn := range ti.FieldOrder {
			fv := fields[fn]
			target := append(append([]string{}, extraAxes...), ti.Fields[fn].Axes...)
			dims := append([]int64{}, extraDims...)
			for _, a := range ti.Fields[fn].Axes {
				pos := idxStr(fv.Axes, a)
				if pos < 0 {
					return nil, fmt.Errorf("field %s requires index %s", fn, a)
				}
				dims = append(dims, fv.Dims[pos])
			}
			fields[fn] = e.broadcastTo(fv, target, dims)
		}
		return &Val{
			Kind: "struct", Axes: extraAxes, Dims: extraDims,
			TypeName: ex.TypeName, FieldOrd: append([]string{}, ti.FieldOrder...), Fields: fields,
		}, nil
	case *syntax.DimBind:
		// Standalone DimBind over a function name passed as argument (e.g. `blur1{p kz}`)
		if nm, ok := ex.Callee.(*syntax.Name); ok {
			if fi, isFn := e.an.Funcs[nm.ID]; isFn {
				return &Val{Kind: "func", FnInfo: fi, FnInDims: ex.InDims, FnNamedDims: ex.NamedDims}, nil
			}
		}
		return nil, fmt.Errorf("unsupported standalone DimBind %T", ex)
	case *syntax.CallExpr:
		return e.emitCall(ex, env)
	}
	return nil, fmt.Errorf("unsupported expr %T in StableHLO emitter", expr)
}

func (e *emitter) sliceRange(v *Val, pos int, start, end int64) *Val {
	slices := make([]string, len(v.Dims))
	newDims := append([]int64{}, v.Dims...)
	for i, d := range v.Dims {
		if i == pos {
			slices[i] = fmt.Sprintf("%d:%d", start, end)
			newDims[i] = end - start
		} else {
			slices[i] = fmt.Sprintf("0:%d", d)
		}
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.slice %s [%s] : (%s) -> %s",
		ssa, v.SSA, strings.Join(slices, ", "), v.MLIRType(), mlirType(newDims, v.DType)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: append([]string{}, v.Axes...), Dims: newDims, DType: v.DType}
}

func (e *emitter) sliceDropAxis(v *Val, ax string, index int64) (*Val, error) {
	if v.Kind == "struct" {
		pos := idxStr(v.Axes, ax)
		if pos < 0 {
			return nil, fmt.Errorf("struct %s lacks axis %q", v.TypeName, ax)
		}
		out := &Val{
			Kind:     "struct",
			Axes:     append(append([]string{}, v.Axes[:pos]...), v.Axes[pos+1:]...),
			Dims:     append(append([]int64{}, v.Dims[:pos]...), v.Dims[pos+1:]...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range v.FieldOrd {
			sub, err := e.sliceDropAxis(v.Fields[fn], ax, index)
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}
	pos := idxStr(v.Axes, ax)
	if pos < 0 {
		return nil, fmt.Errorf("slice: tensor [%s] lacks axis %q", strings.Join(v.Axes, " "), ax)
	}
	if index < 0 {
		index = 0
	}
	if index >= v.Dims[pos] {
		index = v.Dims[pos] - 1
	}
	sl := e.sliceRange(v, pos, index, index+1)
	newAxes := append(append([]string{}, v.Axes[:pos]...), v.Axes[pos+1:]...)
	newDims := append(append([]int64{}, v.Dims[:pos]...), v.Dims[pos+1:]...)
	return e.reshape(sl, newAxes, newDims), nil
}

func (e *emitter) tryScatterAdd(factors []syntax.Expr, redAxes []string, env map[string]*Val) (*Val, bool, error) {
	rset := toSet(redAxes)
	for _, pair := range [][2]int{{1, 0}, {0, 1}} {
		eqE, valE := factors[pair[0]], factors[pair[1]]
		bin, ok := eqE.(*syntax.Binary)
		if !ok || bin.Op != "==" {
			continue
		}
		targetAx := ""
		var idxE syntax.Expr
		coordinate := func(expr syntax.Expr) string {
			axis := ""
			body := expr
			if b, ok := expr.(*syntax.Broadcast); ok {
				if len(b.Axes) != 1 {
					return ""
				}
				axis, body = b.Axes[0], b.Body
			}
			n, ok := body.(*syntax.Coordinate)
			if !ok {
				return ""
			}
			name := n.ID
			// A numeric extent alone is a scalar, not the coordinate it bounds.
			sh := e.an.VectorShape(expr)
			if (axis != "" && axis != name) || sh == nil || !equalStrSlice(sh.Axes, []string{name}) || rset[name] {
				return ""
			}
			return name
		}
		if ax := coordinate(bin.Right); ax != "" {
			targetAx, idxE = ax, bin.Left
		} else if ax := coordinate(bin.Left); ax != "" {
			targetAx, idxE = ax, bin.Right
		} else {
			continue
		}
		iv, err := e.emitExpr(idxE, env)
		if err != nil {
			return nil, false, err
		}
		vv, err := e.emitExpr(valE, env)
		if err != nil {
			return nil, false, err
		}
		if iv.Kind != "tensor" || vv.Kind != "tensor" {
			continue
		}
		if strings.HasPrefix(iv.DType, "f") || iv.DType == "i1" || !containsAxes(iv.Axes, redAxes) {
			continue
		}
		if idxStr(iv.Axes, targetAx) >= 0 || idxStr(vv.Axes, targetAx) >= 0 {
			continue
		}
		sz, err := e.sizeOf(targetAx)
		if err != nil {
			return nil, false, err
		}
		return e.emitScatterAdd(targetAx, sz, e.convert(iv, "i64"), vv, rset), true, nil
	}
	return nil, false, nil
}

func (e *emitter) emitCall(ex *syntax.CallExpr, env map[string]*Val) (*Val, error) {
	var inDims []syntax.DimArg
	var namedDims []syntax.NamedDim
	var outDims []syntax.DimArg
	hasArrow := false
	callee := ex.Callee
	if db, ok := callee.(*syntax.DimBind); ok {
		inDims = db.InDims
		namedDims = append([]syntax.NamedDim{}, db.NamedDims...)
		outDims = db.OutDims
		hasArrow = db.HasArrow
		callee = db.Callee
	}
	cn, ok := callee.(*syntax.Name)
	if !ok {
		return nil, fmt.Errorf("unsupported dynamic callee (run source-to-source AD to expand grad before StableHLO)")
	}
	fname := cn.ID

	// Explicit axis-tuple linearization: `ravel(s)` or `ravel(z, h, w)`.
	if fname == "ravel" {
		var axes []string
		for _, a := range ex.Args {
			nm, ok := a.(*syntax.Name)
			if !ok {
				return nil, fmt.Errorf("ravel(...) arguments must be axis names")
			}
			if packAxes, ok := e.packMap[nm.ID]; ok && len(packAxes) > 0 {
				axes = append(axes, packAxes...)
			} else if al, ok := e.axisAlias[nm.ID]; ok {
				axes = append(axes, al)
			} else {
				axes = append(axes, nm.ID)
			}
		}
		return e.emitRaveledPackCoord(axes)
	}

	argVals := make([]*Val, len(ex.Args))
	for i, a := range ex.Args {
		v, err := e.emitExpr(a, env)
		if err != nil {
			return nil, err
		}
		argVals[i] = v
	}

	// Builtin scalar math ops
	if check.BuiltinScalarFns[fname] {
		return e.emitScalarBuiltin(fname, argVals)
	}
	if syntax.IsReduction(fname) && e.an.Funcs[fname] == nil {
		if argVals[0].Kind == "components" && syntax.IsPredicateReduction(fname) {
			op := "and"
			if fname == "any" {
				op = "or"
			}
			parts := argVals[0].TupleVals
			result := parts[0]
			for _, v := range parts[1:] {
				var err error
				result, err = e.emitBinaryOp(op, result, v)
				if err != nil {
					return nil, err
				}
			}
			return result, nil
		}
		if len(inDims) > 0 {
			var red []string
			for _, d := range inDims {
				red = append(red, e.resolvePack(d)...)
			}
			if len(red) == 1 && red[0] == "*" {
				if argVals[0].Kind == "struct" {
					return e.reduceStructLeaves(fname, argVals[0])
				}
				red = argVals[0].Axes
			}
			return e.emitReduce(fname, argVals[0], red)
		}
		return e.emitReduce(fname, argVals[0], argVals[0].Axes)
	}

	// Resolve compile-time function parameter from local env (design/function-arguments.md)
	var finfo *check.FuncInfo
	if fv, ok := env[fname]; ok && fv != nil && fv.Kind == "func" {
		finfo = fv.FnInfo
		if len(fv.FnInDims) > 0 && len(inDims) == 0 {
			inDims = fv.FnInDims
		}
		namedDims = append(append([]syntax.NamedDim{}, fv.FnNamedDims...), namedDims...)
	} else if _, isAl := e.an.FuncAliases[fname]; isAl {
		cur := fname
		var chain []*check.FuncAlias
		for {
			al, ok := e.an.FuncAliases[cur]
			if !ok {
				break
			}
			chain = append(chain, al)
			cur = al.TargetFn
		}
		finfo = e.an.Funcs[cur]
		var alIn []syntax.DimArg
		var alNamed []syntax.NamedDim
		var alOut []syntax.DimArg
		alArrow := false
		for i := len(chain) - 1; i >= 0; i-- {
			al := chain[i]
			if len(al.InDims) > 0 {
				alIn = al.InDims
			}
			alNamed = append(alNamed, al.NamedDims...)
			if al.HasArrow {
				alOut = al.OutDims
				alArrow = true
			}
		}
		if len(inDims) == 0 && len(namedDims) == 0 {
			inDims = alIn
		}
		namedDims = append(alNamed, namedDims...)
		if !hasArrow && alArrow {
			outDims = alOut
			hasArrow = true
		}
	} else {
		finfo = e.an.Funcs[fname]
	}
	if finfo == nil {
		return nil, fmt.Errorf("unknown function %q", fname)
	}

	// A reference-only parameter takes its target identity from the argument.
	if len(finfo.RefInputs) != 0 {
		namedDims = slices.Clone(namedDims)
		for slot, i := range finfo.RefInputs {
			if sh := e.an.VectorShape(ex.Args[i]); sh != nil {
				if target, ok := check.IxTarget(sh.Elem); ok {
					namedDims = append(namedDims, syntax.NamedDim{Slot: slot, Arg: syntax.DimArg{Kind: "ident", Name: target}})
				}
			}
		}
	}

	// Evaluate every argument in the caller's scope before installing the
	// callee's bindings. A dynamic argument must not inherit a caller's size.
	calleeStatic := map[string]int64{}
	for i, p := range finfo.Node.Params {
		if stv, err := e.evalStaticInt(ex.Args[i], env); err == nil {
			calleeStatic[p.Name] = stv
		}
	}
	savedStatic := e.staticArgs
	e.staticArgs = calleeStatic
	defer func() { e.staticArgs = savedStatic }()

	return e.emitUserCall(ex.Span, finfo, inDims, namedDims, outDims, hasArrow, argVals)
}

func (e *emitter) emitScalarBuiltin(fname string, args []*Val) (*Val, error) {
	if fname == "stopgrad" {
		return args[0], nil
	}
	v := args[0]
	if v.Kind == "struct" {
		out := &Val{
			Kind: "struct", Axes: append([]string{}, v.Axes...), Dims: append([]int64{}, v.Dims...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range v.FieldOrd {
			sub, err := e.emitScalarBuiltin(fname, []*Val{v.Fields[fn]})
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}
	v = e.convert(v, e.mode.Compute)
	unaryMap := map[string]string{
		"exp":   "stablehlo.exponential",
		"log":   "stablehlo.log",
		"sqrt":  "stablehlo.sqrt",
		"sin":   "stablehlo.sine",
		"cos":   "stablehlo.cosine",
		"tan":   "stablehlo.tan",
		"tanh":  "stablehlo.tanh",
		"abs":   "stablehlo.abs",
		"floor": "stablehlo.floor",
		"ceil":  "stablehlo.ceil",
		"round": "stablehlo.round_nearest_even",
		"sign":  "stablehlo.sign",
	}
	if sop, ok := unaryMap[fname]; ok {
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = %s %s : %s", ssa, sop, v.SSA, v.MLIRType()))
		return &Val{Kind: "tensor", SSA: ssa, Axes: v.Axes, Dims: v.Dims, DType: v.DType}, nil
	}
	if fname == "erf" {
		ssa := e.fresh()
		e.emit(fmt.Sprintf("%s = chlo.erf %s : %s -> %s", ssa, v.SSA, v.MLIRType(), v.MLIRType()))
		return &Val{Kind: "tensor", SSA: ssa, Axes: v.Axes, Dims: v.Dims, DType: v.DType}, nil
	}
	return nil, fmt.Errorf("unsupported scalar builtin %q", fname)
}

func (e *emitter) emitUserCall(
	site syntax.Span,
	finfo *check.FuncInfo,
	inDims []syntax.DimArg,
	namedDims []syntax.NamedDim,
	outDims []syntax.DimArg,
	hasArrow bool,
	argVals []*Val,
) (*Val, error) {
	if err := checkShared(argVals...); err != nil {
		return nil, err
	}
	defer e.enter(finfo.Node.Name, site)()
	if e.precision != nil || e.inspection != nil {
		argVals = append([]*Val(nil), argVals...)
		for i, param := range finfo.Node.Params {
			if i < len(argVals) {
				argVals[i] = e.bind(param.Name, param.Span, argVals[i])
			}
		}
	}
	result, err := e.lowerCall(finfo, inDims, namedDims, outDims, hasArrow, argVals)
	result = e.store(result, e.mode.Storage)
	if decision := e.record("", finfo.Node.Span, e.mode, result, false); decision != nil {
		decision.Caller = e.an.Funcs[e.callStack[len(e.callStack)-2]].Path
		decision.CallLine, decision.CallCol = site.Line, site.Col
	}
	return result, err
}

// Resolve implicit and explicit bindings in the same caller scope.
// A default name may itself denote a tuple, as in f(x[(s)]) calling g(x).
func (e *emitter) callAxes(slots []string, inDims []syntax.DimArg, namedDims []syntax.NamedDim) map[string][]string {
	dimMap := map[string][]string{}
	for i, slot := range slots {
		d := syntax.DimArg{Kind: "ident", Name: slot}
		if i < len(inDims) {
			d = inDims[i]
		}
		dimMap[slot] = e.resolvePack(d)
	}
	for _, nd := range namedDims {
		dimMap[nd.Slot] = e.resolvePack(nd.Arg)
	}
	return dimMap
}

func (e *emitter) lowerCall(finfo *check.FuncInfo, inDims []syntax.DimArg, namedDims []syntax.NamedDim, outputs []syntax.DimArg, hasArrow bool, argVals []*Val) (*Val, error) {
	fname := finfo.Node.Name
	dimMap := e.callAxes(finfo.InDims, inDims, namedDims)
	outDims := make([][]string, len(outputs))
	for i, d := range outputs {
		outDims[i] = e.resolvePack(d)
	}

	// The native kernels have fixed ranks. Other ranks use the Tensy body.
	packSlots := map[string][]string{}
	for slot, axes := range dimMap {
		if len(axes) > 1 || finfo.PackDims[slot] {
			packSlots[slot] = axes
		}
	}
	// Spatial kernels use the signature's axis order. Formal names may
	// change without affecting the kernel or its default result axes.
	axes := func(i int) []string { return dimMap[finfo.InDims[i]] }
	hasOutput := finfo.ReturnShape != nil && len(finfo.ReturnShape.Axes) > 0
	if len(packSlots) == 0 {
		if fname == "conv" && len(finfo.InDims) == 4 && len(argVals) == 2 {
			return e.emitNativeConv(argVals[0], argVals[1], axes(0)[0], axes(1)[0], axes(2)[0], axes(3)[0], outDims, hasArrow)
		}
		if fname == "blur1" && len(argVals) == 2 {
			return e.emitNativeBlur1(argVals[0], argVals[1], dimMap)
		}
		if fname == "maxpool" && hasOutput && len(finfo.InDims) == 1 && len(argVals) == 1 {
			return e.emitNativeMaxpool(argVals[0], axes(0)[0], finfo.ReturnShape.Axes[0], outDims, hasArrow)
		}
		if fname == "concat" && hasOutput && len(finfo.InDims) == 2 && len(argVals) == 2 {
			return e.emitNativeConcat(argVals[0], argVals[1], axes(0)[0], axes(1)[0], finfo.ReturnShape.Axes[0], outDims, hasArrow)
		}
		if (fname == "upconv" && len(argVals) == 3) || (fname == "upconv_nb" && len(argVals) == 2) {
			var bias *Val
			if len(argVals) == 3 {
				bias = argVals[2]
			}
			if res, ok, err := e.emitNativeUpconv(argVals[0], argVals[1], bias, axes(0), axes(1), axes(2), axes(3), finfo.ReturnShape.Axes[0], outDims, hasArrow); err != nil {
				return nil, err
			} else if ok {
				return res, nil
			}
		}

	}
	// Resolve shape-only arguments while the caller's axes are still in scope.
	outputSizes := map[string]int64{}
	for _, slot := range finfo.ShapeInputs {
		for i, axis := range dimMap[slot] {
			n, err := e.sizeOf(axis)
			if err != nil {
				return nil, err
			}
			outputSizes[fmt.Sprintf("$%s_%d", slot, i)] = n
		}
	}
	savedAxisAlias := e.axisAlias
	if len(e.axisAlias) > 0 {
		e.axisAlias = nil
		defer func() { e.axisAlias = savedAxisAlias }()
	}
	savedPackMap := e.packMap
	e.packMap = map[string][]string{}
	defer func() { e.packMap = savedPackMap }()

	// Map caller axes -> callee local names (avoiding collisions with extra caller axes!).
	// Any extra caller axis `a` gets a unique temp tag `__ext_a` inside the callee if it collides with a local dim!
	var extraAxes []string
	for i, ps := range finfo.ParamShapes {
		av := argVals[i]
		if av.Kind == "func" {
			continue
		}
		expSet := map[string]bool{}
		for _, pa := range ps.Axes {
			for _, ca := range dimMap[pa] {
				expSet[ca] = true
			}
		}
		for _, a := range av.Axes {
			if !expSet[a] && !slices.Contains(extraAxes, a) {
				extraAxes = append(extraAxes, a)
			}
		}
	}

	localDimSet := toSet(finfo.InDims)
	if finfo.ReturnShape != nil {
		for _, a := range finfo.ReturnShape.Axes {
			localDimSet[a] = true
		}
	}
	extToInternal := map[string]string{}
	internalToExt := map[string]string{}
	for _, ex := range extraAxes {
		if localDimSet[ex] {
			tag := "__ext_" + ex
			extToInternal[ex] = tag
			internalToExt[tag] = ex
		} else {
			extToInternal[ex] = ex
			internalToExt[ex] = ex
		}
	}

	// Keep tuple components distinct from local index names, including the
	// tuple slot itself. Their sizes come from the actual carried tensors.
	for slot, axes := range packSlots {
		for i, a := range axes {
			tag := fmt.Sprintf("$%s_%d", slot, i)
			e.packMap[slot] = append(e.packMap[slot], tag)
			extToInternal[a] = tag
			internalToExt[tag] = a
		}
	}
	for slot, source := range finfo.PackSources {
		for i := range dimMap[source] {
			e.packMap[slot] = append(e.packMap[slot], fmt.Sprintf("$%s_%d", slot, i))
		}
		if !slices.Contains(finfo.ReturnShape.Axes, slot) {
			continue
		}
		dimMap[slot] = savedPackMap[slot]
		if dimMap[slot] == nil {
			dimMap[slot] = []string{slot}
		}
	}

	// Bind component names without transposing or reshaping the data.
	subEnv := map[string]*Val{}
	for i, p := range finfo.Node.Params {
		av := argVals[i]
		if p.IsFnParam || av.Kind == "func" {
			subEnv[p.Name] = av
			continue
		}
		names := maps.Clone(extToInternal)
		for _, local := range finfo.ParamShapes[i].Axes {
			if packSlots[local] == nil {
				names[dimMap[local][0]] = local
			}
		}
		subEnv[p.Name] = renameOuterAxes(av, names)
	}

	// Capture lengths supplied by the caller, never by reference values.
	for slot := range finfo.RefInputs {
		if n, err := e.sizeOf(dimMap[slot][0]); err == nil {
			outputSizes[slot] = n
		}
	}
	if hasArrow && finfo.ReturnShape != nil {
		for i, axis := range finfo.ReturnShape.Axes {
			if i >= len(outDims) || dimMap[axis] != nil {
				continue
			}
			size := int64(1)
			for _, a := range outDims[i] {
				n, err := e.sizeOf(a)
				if err != nil {
					size = -1
					break
				}
				size *= n
			}
			if size >= 0 {
				outputSizes[axis] = size
			}
		}
	}
	outVal, err := e.emitFuncBody(finfo, subEnv, outputSizes)
	if err != nil {
		return nil, err
	}

	// Translate results back to the caller’s names, component by component.
	if hasArrow && finfo.ReturnShape != nil {
		for i, slot := range finfo.ReturnShape.Axes {
			if i < len(outDims) {
				dimMap[slot] = outDims[i]
			}
		}
	}
	for slot, targets := range dimMap {
		axes := e.packMap[slot]
		if axes == nil {
			axes = []string{slot}
		}
		if len(targets) != len(axes) {
			return nil, fmt.Errorf("index '%s' needs %d output names", slot, len(axes))
		}
		for i, a := range axes {
			internalToExt[a] = targets[i]
		}
	}
	return renameOuterAxes(outVal, internalToExt), nil
}

// Only outer axes cross the call boundary. Record fields may have private
// indices with the same spelling as a function parameter.
func renameOuterAxes(v *Val, names map[string]string) *Val {
	if v.Kind == "tuple" {
		out := *v
		out.TupleVals = make([]*Val, len(v.TupleVals))
		for i, part := range v.TupleVals {
			out.TupleVals[i] = renameOuterAxes(part, names)
		}
		return &out
	}
	if v.Kind == "struct" {
		outer := map[string]string{}
		for _, a := range v.Axes {
			if target, ok := names[a]; ok && a != target {
				outer[a] = target
			}
		}
		names = outer
	}
	return renameRecordAxes(v, names)
}

// Record indices form the outer part of every field's shape. Only those
// bindings cross a call boundary. A field's own indices keep their names.
func renameRecordAxes(v *Val, names map[string]string) *Val {
	if len(names) == 0 {
		return v
	}
	out := *v
	out.Axes = append([]string{}, v.Axes...)
	for i, a := range v.Axes {
		if target, ok := names[a]; ok {
			out.Axes[i] = target
		}
	}
	if v.Kind == "struct" {
		out.Fields = make(map[string]*Val, len(v.Fields))
		for name, field := range v.Fields {
			out.Fields[name] = renameRecordAxes(field, names)
		}
	}
	return &out
}

// ---- Native spatial kernels ----

func (e *emitter) emitNativeConv(x, w *Val, pAx, cAx, uAx, dAx string, outDims [][]string, hasArrow bool) (*Val, error) {
	outP, outD := pAx, dAx
	if hasArrow {
		if len(outDims) >= 1 {
			outP = outDims[0][0]
		}
		if len(outDims) >= 2 {
			outD = outDims[1][0]
		}
	}
	var batchAxes []string
	var batchDims []int64
	for i, a := range x.Axes {
		if a != pAx && a != cAx {
			batchAxes = append(batchAxes, a)
			batchDims = append(batchDims, x.Dims[i])
		}
	}
	xOrd := append(append([]string{}, batchAxes...), pAx, cAx)
	x = e.transpose(e.convOperand(x), xOrd)
	w = e.transpose(e.convOperand(w), []string{uAx, cAx, dAx})

	bFlat := prodInt64(batchDims)
	pSz := x.Dims[len(batchAxes)]
	cSz := x.Dims[len(batchAxes)+1]
	uSz, dSz := w.Dims[0], w.Dims[2]
	x3 := e.reshape(x, []string{"_b", pAx, cAx}, []int64{bFlat, pSz, cSz})

	padL := (uSz - 1) / 2
	padR := uSz - 1 - padL
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.convolution(%s, %s) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[%d, %d]], lhs_dilate = [1], rhs_dilate = [1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (%s, %s) -> %s",
		ssa, x3.SSA, w.SSA, padL, padR, x3.MLIRType(), w.MLIRType(), mlirType([]int64{bFlat, pSz, dSz}, e.mode.Accumulate)))
	conv3 := &Val{Kind: "tensor", SSA: ssa, Axes: []string{"_b", outP, outD}, Dims: []int64{bFlat, pSz, dSz}, DType: e.mode.Accumulate}
	return e.reshape(conv3, append(append([]string{}, batchAxes...), outP, outD), append(append([]int64{}, batchDims...), pSz, dSz)), nil
}

// emitNativeBlur1 lowers `blur1(a[p ...], g[k])` to a native 1D `stablehlo.convolution`
// along axis `p` (zero channel bloat, O(N * K) without materializing [p, k]).
func (e *emitter) emitNativeBlur1(x, g *Val, dimMap map[string][]string) (*Val, error) {
	pAx := dimMap["p"][0]
	var batchAxes []string
	var batchDims []int64
	for i, a := range x.Axes {
		if a != pAx {
			batchAxes = append(batchAxes, a)
			batchDims = append(batchDims, x.Dims[i])
		}
	}
	xOrd := append(append([]string{}, batchAxes...), pAx)
	x = e.transpose(e.convOperand(x), xOrd)
	g = e.convOperand(g)

	bFlat := prodInt64(batchDims)
	pSz := x.Dims[len(batchAxes)]
	kSz := g.Dims[0]
	x3 := e.reshape(x, []string{"_b", pAx, "_c"}, []int64{bFlat, pSz, 1})
	g3 := e.reshape(g, []string{"_k", "_i", "_o"}, []int64{kSz, 1, 1})

	padL := (kSz - 1) / 2
	padR := kSz - 1 - padL
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.convolution(%s, %s) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[%d, %d]], lhs_dilate = [1], rhs_dilate = [1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (%s, %s) -> %s",
		ssa, x3.SSA, g3.SSA, padL, padR, x3.MLIRType(), g3.MLIRType(), mlirType([]int64{bFlat, pSz, 1}, e.mode.Accumulate)))
	conv3 := &Val{Kind: "tensor", SSA: ssa, Axes: []string{"_b", pAx, "_c"}, Dims: []int64{bFlat, pSz, 1}, DType: e.mode.Accumulate}
	return e.reshape(conv3, append(append([]string{}, batchAxes...), pAx), append(append([]int64{}, batchDims...), pSz)), nil
}

func exprHasCall(ex syntax.Expr) bool {
	if ex == nil {
		return false
	}
	switch v := ex.(type) {
	case *syntax.CallExpr:
		return true
	case *syntax.Binary:
		return exprHasCall(v.Left) || exprHasCall(v.Right)
	case *syntax.Unary:
		return exprHasCall(v.Operand)
	case *syntax.IfExpr:
		return exprHasCall(v.Cond) || exprHasCall(v.ThenExpr) || exprHasCall(v.ElseExpr)
	case *syntax.ReduceExpr:
		return exprHasCall(v.Body)
	case *syntax.LoopExpr:
		for _, b := range v.Binds {
			if exprHasCall(b.Init) {
				return true
			}
		}
		for _, st := range v.Body {
			switch s := st.(type) {
			case *syntax.AssignStmt:
				if exprHasCall(s.Value) {
					return true
				}
			case *syntax.ExprStmt:
				if exprHasCall(s.Expr) {
					return true
				}
			}
		}
	case *syntax.Contract:
		return exprHasCall(v.Left) || exprHasCall(v.Right)
	}
	return false
}

// emitScalarIf lowers a scalar-conditioned IfExpr to real short-circuiting `"stablehlo.if"`.
func (e *emitter) emitScalarIf(cond *Val, thenExpr, elseExpr syntax.Expr, env map[string]*Val) (*Val, error) {
	cond = e.convert(cond, "i1")
	savedLines := e.lines
	savedIndent := e.indent

	// Emit THEN branch into its own region buffer.
	e.lines = nil
	e.indent = savedIndent + "  "
	tv, err := e.emitExpr(thenExpr, env)
	if err != nil {
		e.lines, e.indent = savedLines, savedIndent
		return nil, err
	}
	tLeaves, _ := tv.FlattenLeaves("t")
	thenLines := e.lines

	// Emit ELSE branch into its own region buffer, aligned to THEN leaf axis order & dtype!
	e.lines = nil
	e.indent = savedIndent + "  "
	ev, err := e.emitExpr(elseExpr, env)
	if err != nil {
		e.lines, e.indent = savedLines, savedIndent
		return nil, err
	}
	eLeavesRaw, _ := ev.FlattenLeaves("e")
	if len(eLeavesRaw) != len(tLeaves) {
		e.lines, e.indent = savedLines, savedIndent
		return nil, fmt.Errorf("stablehlo.if branch leaf count mismatch: %d vs %d", len(tLeaves), len(eLeavesRaw))
	}
	targetAxes := make([][]string, len(tLeaves))
	targetDims := make([][]int64, len(tLeaves))
	targetDTypes := make([]string, len(tLeaves))
	for i := range tLeaves {
		targetAxes[i], targetDims[i] = mergeAxesPreserveLayout(tLeaves[i], eLeavesRaw[i])
		targetDTypes[i] = promoteDType(tLeaves[i].DType, eLeavesRaw[i].DType, e.mode.Compute)
	}
	eLeaves := make([]*Val, len(eLeavesRaw))
	for i := range eLeavesRaw {
		eLeaves[i] = e.broadcastTo(e.convert(eLeavesRaw[i], targetDTypes[i]), targetAxes[i], targetDims[i])
	}
	elseLines := e.lines

	// Align THEN leaves too in case THEN was a smaller-rank constant (e.g. `0 if cond else call(...)`).
	e.lines = thenLines
	e.indent = savedIndent + "  "
	tLeavesAligned := make([]*Val, len(tLeaves))
	for i := range tLeaves {
		tLeavesAligned[i] = e.broadcastTo(e.convert(tLeaves[i], targetDTypes[i]), targetAxes[i], targetDims[i])
	}
	thenLines = e.lines
	tLeaves = tLeavesAligned

	e.lines = savedLines
	e.indent = savedIndent

	tSSAs := make([]string, len(tLeaves))
	eSSAs := make([]string, len(eLeaves))
	retTypes := make([]string, len(tLeaves))
	for i, tl := range tLeaves {
		tSSAs[i] = tl.SSA
		eSSAs[i] = eLeaves[i].SSA
		retTypes[i] = tl.MLIRType()
	}

	resBase := e.fresh()
	lhs := resBase
	retSig := retTypes[0]
	if len(tLeaves) > 1 {
		lhs = fmt.Sprintf("%s:%d", resBase, len(tLeaves))
		retSig = "(" + strings.Join(retTypes, ", ") + ")"
	}
	e.emit(fmt.Sprintf("%s = \"stablehlo.if\"(%s) ({", lhs, cond.SSA))
	e.lines = append(e.lines, thenLines...)
	e.indent = savedIndent + "  "
	e.emit(fmt.Sprintf("stablehlo.return %s : %s", strings.Join(tSSAs, ", "), strings.Join(retTypes, ", ")))
	e.indent = savedIndent
	e.emit("}, {")
	e.lines = append(e.lines, elseLines...)
	e.indent = savedIndent + "  "
	e.emit(fmt.Sprintf("stablehlo.return %s : %s", strings.Join(eSSAs, ", "), strings.Join(retTypes, ", ")))
	e.indent = savedIndent
	e.emit(fmt.Sprintf("}) : (%s) -> %s", cond.MLIRType(), retSig))

	outLeaves := make([]*Val, len(tLeaves))
	for i, tl := range tLeaves {
		cp := *tl
		if len(tLeaves) == 1 {
			cp.SSA = resBase
		} else {
			cp.SSA = fmt.Sprintf("%s#%d", resBase, i)
		}
		outLeaves[i] = &cp
	}
	if tv.Kind == "tensor" {
		return outLeaves[0], nil
	}
	var rebuild func(tmpl *Val, idx *int) *Val
	rebuild = func(tmpl *Val, idx *int) *Val {
		switch tmpl.Kind {
		case "tensor":
			v := outLeaves[*idx]
			*idx++
			return v
		case "struct":
			out := &Val{
				Kind: "struct", Axes: append([]string{}, tmpl.Axes...), Dims: append([]int64{}, tmpl.Dims...),
				TypeName: tmpl.TypeName, FieldOrd: append([]string{}, tmpl.FieldOrd...), Fields: map[string]*Val{},
			}
			for _, fn := range tmpl.FieldOrd {
				out.Fields[fn] = rebuild(tmpl.Fields[fn], idx)
			}
			return out
		case "tuple":
			out := &Val{Kind: "tuple", TupleVals: make([]*Val, len(tmpl.TupleVals))}
			for i, it := range tmpl.TupleVals {
				out.TupleVals[i] = rebuild(it, idx)
			}
			return out
		}
		return tmpl
	}
	cur := 0
	return rebuild(tv, &cur), nil
}

func (e *emitter) emitNativeMaxpool(y *Val, iAx, oAx string, outDims [][]string, hasArrow bool) (*Val, error) {
	if hasArrow && len(outDims) >= 1 {
		oAx = outDims[0][0]
	}
	var batchAxes []string
	var batchDims []int64
	for k, a := range y.Axes {
		if a != iAx {
			batchAxes = append(batchAxes, a)
			batchDims = append(batchDims, y.Dims[k])
		}
	}
	yOrd := append(append([]string{}, batchAxes...), iAx)
	y = e.transpose(e.convert(y, e.mode.Compute), yOrd)
	bFlat := prodInt64(batchDims)
	iSz := y.Dims[len(batchAxes)]
	oSz := iSz / 2
	y2 := e.reshape(y, []string{"_b", iAx}, []int64{bFlat, iSz})

	initVal := e.constFloat(math.Inf(-1), e.mode.Compute)
	ssa := e.fresh()
	aArg, bArg, mSSA := e.fresh(), e.fresh(), e.fresh()
	scType := mlirType(nil, e.mode.Compute)
	e.emit(fmt.Sprintf("%s = \"stablehlo.reduce_window\"(%s, %s) ({", ssa, y2.SSA, initVal.SSA))
	e.emit(fmt.Sprintf("  ^bb0(%s: %s, %s: %s):", aArg, scType, bArg, scType))
	e.emit(fmt.Sprintf("    %s = stablehlo.maximum %s, %s : %s", mSSA, aArg, bArg, scType))
	e.emit(fmt.Sprintf("    stablehlo.return %s : %s", mSSA, scType))
	e.emit(fmt.Sprintf("}) {window_dimensions = array<i64: 1, 2>, window_strides = array<i64: 1, 2>} : (%s, %s) -> %s",
		y2.MLIRType(), initVal.MLIRType(), mlirType([]int64{bFlat, oSz}, e.mode.Compute)))
	out2 := &Val{Kind: "tensor", SSA: ssa, Axes: []string{"_b", oAx}, Dims: []int64{bFlat, oSz}, DType: e.mode.Compute}
	return e.reshape(out2, append(append([]string{}, batchAxes...), oAx), append(append([]int64{}, batchDims...), oSz)), nil
}

func (e *emitter) emitNativeConcat(x, y *Val, pAx, qAx, rAx string, outDims [][]string, hasArrow bool) (*Val, error) {
	if hasArrow && len(outDims) >= 1 {
		rAx = outDims[0][0]
	}
	var otherAxes []string
	var otherDims []int64
	for i, a := range x.Axes {
		if a != pAx {
			otherAxes = append(otherAxes, a)
			otherDims = append(otherDims, x.Dims[i])
		}
	}
	for i, a := range y.Axes {
		if a != qAx && idxStr(otherAxes, a) < 0 {
			otherAxes = append(otherAxes, a)
			otherDims = append(otherDims, y.Dims[i])
		}
	}
	dt := promoteDType(x.DType, y.DType, e.mode.Compute)
	xTargetAxes := append(append([]string{}, otherAxes...), pAx)
	xTargetDims := append(append([]int64{}, otherDims...), x.Dims[idxStr(x.Axes, pAx)])
	yTargetAxes := append(append([]string{}, otherAxes...), qAx)
	yTargetDims := append(append([]int64{}, otherDims...), y.Dims[idxStr(y.Axes, qAx)])
	xb := e.broadcastTo(e.convert(x, dt), xTargetAxes, xTargetDims)
	yb := e.broadcastTo(e.convert(y, dt), yTargetAxes, yTargetDims)
	outAxes := append(append([]string{}, otherAxes...), rAx)
	outDimsV := append(append([]int64{}, otherDims...), xTargetDims[len(otherDims)]+yTargetDims[len(otherDims)])
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.concatenate %s, %s, dim = %d : (%s, %s) -> %s",
		ssa, xb.SSA, yb.SSA, len(otherDims), xb.MLIRType(), yb.MLIRType(), mlirType(outDimsV, dt)))
	return &Val{Kind: "tensor", SSA: ssa, Axes: outAxes, Dims: outDimsV, DType: dt}, nil
}

// emitNativeUpconv lowers `upconv(x[p c ...], w[r c c'], b[c']) -> [p' c' ...]` and `upconv_nb`
// to a single `dot_general` contracting `c` followed by a zero-copy `reshape` fusing `(o, r) -> q`.
func (e *emitter) emitNativeUpconv(x, w, b *Val, oAxes, cAxes, rAxes, dAxes []string, qAx string, outDims [][]string, hasArrow bool) (*Val, bool, error) {
	if len(oAxes) != 1 || len(cAxes) != 1 || len(rAxes) != 1 || len(dAxes) != 1 {
		return nil, false, nil
	}
	oAx, cAx, rAx, dAx := oAxes[0], cAxes[0], rAxes[0], dAxes[0]
	if idxStr(x.Axes, oAx) < 0 || idxStr(x.Axes, cAx) < 0 || idxStr(w.Axes, rAx) < 0 || idxStr(w.Axes, cAx) < 0 || idxStr(w.Axes, dAx) < 0 {
		return nil, false, nil
	}
	if hasArrow && len(outDims) >= 1 {
		exp := outDims[0]
		if len(exp) != 1 {
			return nil, false, nil
		}
		qAx = exp[0]
	}
	if hasArrow && len(outDims) >= 2 {
		exp := outDims[1]
		if len(exp) == 1 {
			dAx = exp[0]
		}
	}
	// Rename w's d axis if output renamed it (rare, normally identical)
	wD := dAxes[0]
	if idxStr(x.Axes, rAx) >= 0 || idxStr(x.Axes, wD) >= 0 {
		return nil, false, nil
	}
	// Contract c: x[batch..., o, c] * w[r, c, d] -> y[batch..., o, r, d]
	y, err := e.emitDotGeneral(x, w, []string{cAx})
	if err != nil {
		return nil, false, err
	}
	// Arrange axes as [batch..., o, r, d] so reshaping (o, r) -> q is exact.
	var batchAxes []string
	var batchDims []int64
	var oSz, rSz, dSz int64
	for i, a := range y.Axes {
		switch a {
		case oAx:
			oSz = y.Dims[i]
		case rAx:
			rSz = y.Dims[i]
		case wD:
			dSz = y.Dims[i]
		default:
			batchAxes = append(batchAxes, a)
			batchDims = append(batchDims, y.Dims[i])
		}
	}
	ordAxes := append(append([]string{}, batchAxes...), oAx, rAx, wD)
	ordDims := append(append([]int64{}, batchDims...), oSz, rSz, dSz)
	y = e.broadcastTo(y, ordAxes, ordDims)
	outAxes := append(append([]string{}, batchAxes...), qAx, dAx)
	outDimsV := append(append([]int64{}, batchDims...), oSz*rSz, dSz)
	res := e.reshape(y, outAxes, outDimsV)
	if b != nil {
		bFixed := b
		if wD != dAx {
			bAxes := make([]string, len(b.Axes))
			for i, a := range b.Axes {
				if a == wD {
					bAxes[i] = dAx
				} else {
					bAxes[i] = a
				}
			}
			bFixed = &Val{Kind: "tensor", SSA: b.SSA, Axes: bAxes, Dims: b.Dims, DType: b.DType}
		}
		res, err = e.emitBinaryOp("+", res, bFixed)
		if err != nil {
			return nil, false, err
		}
	}
	return res, true, nil
}

func (e *emitter) dynamicSliceDropAxis(v *Val, ax string, idxScalar *Val) (*Val, error) {
	if v.Kind == "struct" {
		pos := idxStr(v.Axes, ax)
		if pos < 0 {
			return nil, fmt.Errorf("dynamic slice: struct %s lacks axis %q", v.TypeName, ax)
		}
		out := &Val{
			Kind:     "struct",
			Axes:     append(append([]string{}, v.Axes[:pos]...), v.Axes[pos+1:]...),
			Dims:     append(append([]int64{}, v.Dims[:pos]...), v.Dims[pos+1:]...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range v.FieldOrd {
			sub, err := e.dynamicSliceDropAxis(v.Fields[fn], ax, idxScalar)
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}
	pos := idxStr(v.Axes, ax)
	if pos < 0 {
		return nil, fmt.Errorf("dynamic slice: tensor [%s] lacks axis %q", strings.Join(v.Axes, " "), ax)
	}
	zero := e.constInt(0)
	starts := make([]string, len(v.Dims))
	sizes := make([]int64, len(v.Dims))
	for i, d := range v.Dims {
		if i == pos {
			starts[i] = idxScalar.SSA
			sizes[i] = 1
		} else {
			starts[i] = zero.SSA
			sizes[i] = d
		}
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.dynamic_slice %s, %s, sizes = [%s] : (%s, %s) -> %s",
		ssa, v.SSA, strings.Join(starts, ", "), formatIntList(sizes),
		v.MLIRType(), repeatStr("tensor<i64>", len(v.Dims)), mlirType(sizes, v.DType)))
	sl := &Val{Kind: "tensor", SSA: ssa, Axes: v.Axes, Dims: sizes, DType: v.DType}
	newAxes := append(append([]string{}, v.Axes[:pos]...), v.Axes[pos+1:]...)
	newDims := append(append([]int64{}, v.Dims[:pos]...), v.Dims[pos+1:]...)
	return e.reshape(sl, newAxes, newDims), nil
}

func (e *emitter) dynamicUpdateSliceAtAxis0(buf, slice, idxScalar *Val) (*Val, error) {
	if buf.Kind == "struct" {
		out := &Val{
			Kind: "struct", Axes: append([]string{}, buf.Axes...), Dims: append([]int64{}, buf.Dims...),
			TypeName: buf.TypeName, FieldOrd: append([]string{}, buf.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range buf.FieldOrd {
			sub, err := e.dynamicUpdateSliceAtAxis0(buf.Fields[fn], slice.Fields[fn], idxScalar)
			if err != nil {
				return nil, err
			}
			out.Fields[fn] = sub
		}
		return out, nil
	}
	// Align slice to buf.Axes[1:] and prepend a size-1 dim at axis 0.
	slice = e.transpose(e.convert(slice, buf.DType), buf.Axes[1:])
	upd := e.reshape(slice, append([]string{"_1"}, slice.Axes...), append([]int64{1}, slice.Dims...))
	zero := e.constInt(0)
	starts := make([]string, len(buf.Dims))
	starts[0] = idxScalar.SSA
	for i := 1; i < len(buf.Dims); i++ {
		starts[i] = zero.SSA
	}
	ssa := e.fresh()
	e.emit(fmt.Sprintf("%s = stablehlo.dynamic_update_slice %s, %s, %s : (%s, %s, %s) -> %s",
		ssa, buf.SSA, upd.SSA, strings.Join(starts, ", "),
		buf.MLIRType(), upd.MLIRType(), repeatStr("tensor<i64>", len(buf.Dims)), buf.MLIRType()))
	return &Val{Kind: "tensor", SSA: ssa, Axes: buf.Axes, Dims: buf.Dims, DType: buf.DType}, nil
}

func prependAxisTemplate(v *Val, ax string, sz int64) *Val {
	if v.Kind == "struct" {
		out := &Val{
			Kind: "struct", Axes: append([]string{ax}, v.Axes...), Dims: append([]int64{sz}, v.Dims...),
			TypeName: v.TypeName, FieldOrd: append([]string{}, v.FieldOrd...), Fields: map[string]*Val{},
		}
		for _, fn := range v.FieldOrd {
			out.Fields[fn] = prependAxisTemplate(v.Fields[fn], ax, sz)
		}
		return out
	}
	return &Val{
		Kind: "tensor", Axes: append([]string{ax}, v.Axes...), Dims: append([]int64{sz}, v.Dims...), DType: v.DType,
	}
}

// ---- AST pattern helpers ----

func flattenMul(e syntax.Expr) []syntax.Expr {
	if b, ok := e.(*syntax.Binary); ok && b.Op == "*" {
		return append(flattenMul(b.Left), flattenMul(b.Right)...)
	}
	return []syntax.Expr{e}
}

func isNum(e syntax.Expr, want string) bool {
	n, ok := e.(*syntax.Num)
	return ok && n.Text == want
}

func exprLHSName(e syntax.Expr) string {
	switch v := e.(type) {
	case *syntax.Name:
		return v.ID
	case *syntax.IndexExpr:
		if nm, ok := v.Tensor.(*syntax.Name); ok {
			return nm.ID
		}
	}
	return ""
}

func idxStr(xs []string, want string) int {
	for i, x := range xs {
		if x == want {
			return i
		}
	}
	return -1
}

func toSet(xs []string) map[string]bool {
	m := make(map[string]bool, len(xs))
	for _, x := range xs {
		m[x] = true
	}
	return m
}

func dedupStr(xs []string) []string {
	seen := map[string]bool{}
	var out []string
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

func equalStrSlice(a, b []string) bool {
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

func equalInt64Slice(a, b []int64) bool {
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

func containsAxes(a, b []string) bool {
	sa := toSet(a)
	for _, x := range b {
		if !sa[x] {
			return false
		}
	}
	return true
}

func repeatStr(s string, n int) string {
	parts := make([]string, n)
	for i := range parts {
		parts[i] = s
	}
	return strings.Join(parts, ", ")
}
