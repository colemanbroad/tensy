package check

import (
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"tensy/syntax"
)

var BuiltinScalarFns = map[string]bool{
	"exp": true, "log": true, "sqrt": true, "sin": true, "cos": true,
	"tan": true, "tanh": true, "abs": true, "erf": true, "floor": true,
	"ceil": true, "round": true, "sign": true, "stopgrad": true,
}

var BuiltinReduceFns = map[string]bool{
	"sum": true, "prod": true, "mean": true,
	"max": true, "min": true, "lse": true, "var": true,
}

var PrimitiveTypes = map[string]bool{
	"float": true,
	"int":   true, "bool": true,
}

type Shape struct {
	FieldRenames map[string]string // Value-local substitution of indices inside fields.
	Axes         []string
	Elem         string
	SubShapes    []*Shape
	HasEllipsis  bool
}

func (s *Shape) tupleParts() []*Shape {
	if s == nil {
		return nil
	}
	if s.SubShapes != nil || !strings.HasPrefix(s.Elem, "(") {
		return s.SubShapes
	}
	var parts []*Shape
	for _, elem := range strings.Split(s.Elem[1:len(s.Elem)-1], ", ") {
		parts = append(parts, &Shape{Axes: s.Axes, Elem: elem})
	}
	return parts
}

// lead puts axes first in a tensor or record, or in each item of a tuple.
func (s *Shape) lead(axes []string) *Shape {
	if s == nil {
		return nil
	}
	if len(s.SubShapes) > 0 {
		parts := make([]*Shape, len(s.SubShapes))
		for i, p := range s.SubShapes {
			parts[i] = p.lead(axes)
		}
		return tupleShapeOf(parts)
	}
	sh := *s
	sh.Axes = dedup(append(append([]string{}, axes...), s.Axes...))
	return &sh
}

func (s *Shape) Format() string {
	if s == nil {
		return "?"
	}
	if len(s.SubShapes) > 0 {
		parts := make([]string, len(s.SubShapes))
		for i, sub := range s.SubShapes {
			parts[i] = sub.Format()
		}
		return "(" + strings.Join(parts, ", ") + ")"
	}
	ax := make([]string, 0, len(s.Axes)+1)
	for _, axis := range s.Axes {
		if anonymous(axis) {
			axis = "_"
		}
		ax = append(ax, axis)
	}
	if s.HasEllipsis {
		ax = append(ax, "...")
	}
	if len(ax) == 0 {
		return s.Elem
	}
	return "[" + strings.Join(ax, " ") + "]" + s.Elem
}

func (s *Shape) Equal(o *Shape) bool {
	if s == nil || o == nil {
		return s == o
	}
	if !maps.Equal(s.FieldRenames, o.FieldRenames) || s.Elem != o.Elem || s.HasEllipsis != o.HasEllipsis || len(s.Axes) != len(o.Axes) || len(s.SubShapes) != len(o.SubShapes) {
		return false
	}
	for i := range s.Axes {
		if s.Axes[i] != o.Axes[i] {
			return false
		}
	}
	for i := range s.SubShapes {
		if !s.SubShapes[i].Equal(o.SubShapes[i]) {
			return false
		}
	}
	return true
}

type Diag struct {
	Path     string
	Line     int
	Col      int
	EndCol   int
	Severity string // "error", "warning"
	Message  string
}

func (d Diag) String() string {
	return fmt.Sprintf("%s:%d:%d: %s: %s", d.Path, d.Line, d.Col+1, d.Severity, d.Message)
}

type ParamShape struct {
	Axes        []string
	HasEllipsis bool
	Elem        string
}

type FuncInfo struct {
	reductions    map[reductionPair]bool
	ExtentAxes    map[string][]string
	DependentData bool
	Path          string
	Node          *syntax.FuncDef
	InDims        []string
	PackDims      map[string]bool   // axes declared as ordered tuples `[(s) ...]`
	ParamDomains  map[string]string // inline domains declared on params `x[pos : Seq]`
	ParamShapes   []ParamShape
	ReturnShape   *Shape
	LocalShapes   map[string]*Shape
	resizedFrom   map[string][]string
	SizeFacts     map[string]*Poly // symbolic size facts inside function
}

type TypeInfo struct {
	Path       string
	Node       *syntax.TypeDef
	FieldOrder []string
	Fields     map[string]*Shape
}

type FuncAlias struct {
	Path      string
	Node      *syntax.AssignStmt
	Name      string
	TargetFn  string
	InDims    []syntax.DimArg
	NamedDims []syntax.NamedDim
	OutDims   []syntax.DimArg
	HasArrow  bool
}

type Analysis struct {
	Numeric           map[string]string
	Initializers      map[string]map[string]syntax.Expr
	Programs          []*syntax.Program
	Diags             []Diag
	Funcs             map[string]*FuncInfo
	FuncOrder         []string
	FuncAliases       map[string]*FuncAlias
	Types             map[string]*TypeInfo
	Domains           map[string]string
	DomainsByFile     map[string]map[string]string
	DomainSizesByFile map[string]map[string]int
	Globals           map[string]*Shape
	GlobalsByFile     map[string]map[string]*Shape
	ExprShapes        map[syntax.Expr]*Shape
	vectorShapes      map[syntax.Expr]*Shape
	StepAxes          map[syntax.Expr][]string
	ProvenInBounds    map[syntax.Expr]bool
}

type SourceFile struct {
	Path string
	Src  string
}

// Analyze parses and type/shape-checks one or more Tensy source files together.
func Analyze(files []SourceFile) *Analysis {
	c := &checker{
		local: map[syntax.Expr]*Shape{},
		an: &Analysis{
			Numeric:           map[string]string{},
			Initializers:      map[string]map[string]syntax.Expr{},
			Funcs:             map[string]*FuncInfo{},
			FuncAliases:       map[string]*FuncAlias{},
			Types:             map[string]*TypeInfo{},
			Domains:           map[string]string{},
			DomainsByFile:     map[string]map[string]string{},
			DomainSizesByFile: map[string]map[string]int{},
			Globals:           map[string]*Shape{},
			GlobalsByFile:     map[string]map[string]*Shape{},
			ExprShapes:        map[syntax.Expr]*Shape{},
			StepAxes:          map[syntax.Expr][]string{},
			ProvenInBounds:    map[syntax.Expr]bool{},
		},
		curLocalDims:    map[string]bool{},
		curLocalDomains: map[string]string{},
		curPackDims:     map[string]bool{},
		curLocalSizes:   map[string]int{},
		curLocalVars:    map[string]bool{},
		curIntervals:    map[string]*Interval{},
		curSizeFacts:    map[string]*Poly{},
	}
	for _, f := range files {
		prog, errs := syntax.Parse(f.Src, f.Path)
		c.an.Programs = append(c.an.Programs, prog)
		for _, e := range errs {
			c.an.Diags = append(c.an.Diags, Diag{f.Path, e.Line, e.Col, e.Col + 1, "error", e.Msg})
		}
	}
	c.run()
	// Keep all axes through dependency checking. Publish the local view,
	// retaining only the differences for vectorized lowering.
	c.an.vectorShapes = c.local
	for expr, local := range c.local {
		c.an.vectorShapes[expr], c.an.ExprShapes[expr] = c.an.ExprShapes[expr], local
	}
	return c.an
}

// VectorShape includes the axes supplied by surrounding parallel iterations.
func (an *Analysis) VectorShape(expr syntax.Expr) *Shape {
	if sh := an.vectorShapes[expr]; sh != nil {
		return sh
	}
	return an.ExprShapes[expr]
}

type checker struct {
	steps           []string
	bound           map[string]bool
	local           map[syntax.Expr]*Shape
	currentFunc     *FuncInfo
	reductionCalls  []reductionCall
	parents         map[string][]string
	fileParents     map[string]map[string][]string
	dependentData   bool
	an              *Analysis
	curLocalDims    map[string]bool
	curLocalDomains map[string]string // fn-scoped axis -> nominal domain
	curPackDims     map[string]bool
	curLocalSizes   map[string]int
	curLocalVars    map[string]bool
	curNestedLocals map[string]*Shape
	curIntervals    map[string]*Interval
	extents         *extentScope
	curSizeFacts    map[string]*Poly
}

func (c *checker) addErr(path string, sp syntax.Span, msg string) {
	c.an.Diags = append(c.an.Diags, Diag{path, sp.Line, sp.Col, sp.EndCol, "error", msg})
}

func (c *checker) addWarn(path string, sp syntax.Span, msg string) {
	c.an.Diags = append(c.an.Diags, Diag{path, sp.Line, sp.Col, sp.EndCol, "warning", msg})
}

func (c *checker) run() {
	for _, prog := range c.an.Programs {
		c.an.DomainsByFile[prog.Path] = map[string]string{}
		c.an.DomainSizesByFile[prog.Path] = map[string]int{}
		c.an.GlobalsByFile[prog.Path] = map[string]*Shape{}
		c.collectTop(prog)
	}
	for _, prog := range c.an.Programs {
		c.validateTypes(prog.Path, prog.Stmts)
		c.registerNamedAliases(prog)
	}
	for _, prog := range c.an.Programs {
		c.collectTopConstants(prog)
	}
	c.fileParents = map[string]map[string][]string{}
	for _, prog := range c.an.Programs {
		c.parents = map[string][]string{}
		c.extents = c.newExtentScope(prog.Stmts, prog.Path, false)
		c.declareExtents(prog.Stmts, c.an.GlobalsByFile[prog.Path], prog.Path, true)
		c.fileParents[prog.Path] = c.parents
	}
	for pass := 0; pass < 2; pass++ {
		for _, fname := range c.an.FuncOrder {
			c.checkFunc(c.an.Funcs[fname], false)
		}
	}
	for _, alias := range c.an.FuncAliases {
		c.validateAlias(alias)
	}
	for _, fname := range c.an.FuncOrder {
		c.checkFunc(c.an.Funcs[fname], true)
	}
	for _, prog := range c.an.Programs {
		c.checkTopStmts(prog)
	}
	c.checkReductionCalls()
}

func (c *checker) validateTypes(path string, stmts []syntax.Stmt) {
	var check func(*syntax.TypeExpr)
	check = func(ty *syntax.TypeExpr) {
		if ty == nil {
			return
		}
		for _, item := range ty.Tuple {
			check(item)
		}
		elem := ty.Elem
		if elem != "" && !strings.HasPrefix(elem, "&") && !PrimitiveTypes[elem] && c.an.Types[elem] == nil && c.an.Numeric[elem] == "" {
			c.addErr(path, ty.Span, fmt.Sprintf("unknown type '%s'", elem))
		}
	}
	for _, st := range stmts {
		switch s := st.(type) {
		case *syntax.TypeDef:
			for _, f := range s.Fields {
				check(f.TypeExpr)
			}
		case *syntax.TypeDecl:
			check(s.TypeExpr)
		case *syntax.FuncDef:
			for _, p := range s.Params {
				check(p.TypeExpr)
			}
			check(s.ReturnType)
			c.validateTypes(path, s.Body)
		}
	}
}

func (c *checker) collectTop(prog *syntax.Program) {
	c.an.Initializers[prog.Path] = map[string]syntax.Expr{}
	fdoms := c.an.DomainsByFile[prog.Path]
	fglobals := c.an.GlobalsByFile[prog.Path]
	for _, stmt := range prog.Stmts {
		switch s := stmt.(type) {
		case *syntax.DomainDecl:
			domName := ""
			if s.Domain != nil {
				if nm, ok := s.Domain.(*syntax.Name); ok {
					domName = nm.ID
				}
			}
			for _, n := range s.Names {
				if _, seen := fdoms[n]; domName != "" || !seen {
					fdoms[n] = domName
				}
				if domName != "" {
					c.an.Domains[n] = domName
				}
				if s.SizeExpr != nil {
					if sz, ok := evalConstDomainSize(s.SizeExpr); ok && sz >= 0 {
						c.an.DomainSizesByFile[prog.Path][n] = sz
					}
				}
			}
		case *syntax.TypeDef:
			if s.Base != "" {
				c.an.Numeric[s.Name] = s.Base
				continue
			}
			ti := &TypeInfo{Path: prog.Path, Node: s, Fields: map[string]*Shape{}}
			for _, decl := range s.Fields {
				sh, _ := typeToShape(decl.TypeExpr)
				for _, fn := range decl.Names {
					ti.FieldOrder = append(ti.FieldOrder, fn)
					ti.Fields[fn] = sh
				}
			}
			c.an.Types[s.Name] = ti
		case *syntax.TypeDecl:
			sh, _ := typeToShape(s.TypeExpr)
			for _, nm := range s.Names {
				fglobals[nm] = sh
				c.an.Globals[nm] = sh
			}
		case *syntax.AssignStmt:
			switch s.Value.(type) {
			case *syntax.Typed, *syntax.Broadcast, *syntax.Num:
				c.an.Initializers[prog.Path][lhsName(s.Target)] = s.Value
			}
			nm := lhsName(s.Target)
			if nm == "" {
				continue
			}
			if _, isName := s.Target.(*syntax.Name); isName {
				if db, ok := s.Value.(*syntax.DimBind); ok {
					if cn, ok := db.Callee.(*syntax.Name); ok {
						c.an.FuncAliases[nm] = &FuncAlias{
							Path: prog.Path, Node: s, Name: nm, TargetFn: cn.ID,
							InDims: db.InDims, NamedDims: db.NamedDims,
							OutDims: db.OutDims, HasArrow: db.HasArrow,
						}
					}
				}
			}
		case *syntax.FuncDef:
			c.registerFunc(prog.Path, s)
		}
	}
}

func (c *checker) registerNamedAliases(prog *syntax.Program) {
	changed := true
	for changed {
		changed = false
		for _, stmt := range prog.Stmts {
			as, ok := stmt.(*syntax.AssignStmt)
			if !ok {
				continue
			}
			tn, ok := as.Target.(*syntax.Name)
			if !ok {
				continue
			}
			if _, exists := c.an.FuncAliases[tn.ID]; exists {
				continue
			}
			ao, ok := as.Value.(*syntax.AxisOp)
			if !ok || ao.Constraint != nil {
				continue
			}
			cn, ok := ao.Tensor.(*syntax.Name)
			if !ok {
				continue
			}
			_, isFn := c.an.Funcs[cn.ID]
			_, isAl := c.an.FuncAliases[cn.ID]
			if !isFn && !isAl {
				continue
			}
			allNamed := true
			var nds []syntax.NamedDim
			for _, op := range ao.Ops {
				if op.Target.Kind != "ident" || (op.Mode != "rename" && op.Mode != "group") {
					allNamed = false
					break
				}
				nds = append(nds, syntax.NamedDim{Slot: op.Target.Name, Arg: op.Source})
			}
			if allNamed {
				c.an.FuncAliases[tn.ID] = &FuncAlias{
					Path: prog.Path, Node: as, Name: tn.ID, TargetFn: cn.ID, NamedDims: nds,
				}
				changed = true
			}
		}
	}
}

func (c *checker) collectTopConstants(prog *syntax.Program) {
	fglobals := c.an.GlobalsByFile[prog.Path]
	for _, stmt := range prog.Stmts {
		as, ok := stmt.(*syntax.AssignStmt)
		if !ok {
			continue
		}
		if _, isDB := as.Value.(*syntax.DimBind); isDB {
			continue
		}
		nm := lhsName(as.Target)
		if nm == "" {
			continue
		}
		if _, isAl := c.an.FuncAliases[nm]; isAl {
			continue
		}
		if _, exists := fglobals[nm]; exists {
			continue
		}
		if sh := c.inferExpr(as.Value, fglobals, prog.Path, false); sh != nil {
			ax := sh.Axes
			if lax := lhsAxes(as.Target); len(lax) > 0 {
				ax = dedup(append(append([]string{}, lax...), sh.Axes...))
			}
			res := &Shape{Axes: ax, Elem: sh.Elem, HasEllipsis: sh.HasEllipsis}
			fglobals[nm] = res
			c.an.Globals[nm] = res
		}
	}
}

func (c *checker) registerFunc(path string, fn *syntax.FuncDef) {
	var inDims []string
	seen := map[string]bool{}
	packDims := map[string]bool{}
	paramDomains := map[string]string{}
	var pshapes []ParamShape
	for _, p := range fn.Params {
		var axes []string
		var hasEll bool
		elem := "float"
		var spec *syntax.AxisSpec
		if p.TypeExpr != nil {
			sh, ell := typeToShape(p.TypeExpr)
			axes, hasEll, elem = sh.Axes, ell, sh.Elem
			spec = p.TypeExpr.Shape
		} else if p.Shape != nil {
			axes, hasEll = expandAxisItems(p.Shape)
			spec = p.Shape
		}
		for _, pd := range collectPackDims(spec) {
			packDims[pd] = true
		}
		for k, v := range collectInlineDomains(spec) {
			paramDomains[k] = v
		}
		pshapes = append(pshapes, ParamShape{Axes: axes, HasEllipsis: hasEll, Elem: elem})
		for _, ax := range axes {
			if !seen[ax] {
				seen[ax] = true
				inDims = append(inDims, ax)
			}
		}
	}
	var retSh *Shape
	if fn.ReturnType != nil {
		retSh, _ = typeToShape(fn.ReturnType)
	}
	if _, exists := c.an.Funcs[fn.Name]; !exists {
		c.an.FuncOrder = append(c.an.FuncOrder, fn.Name)
	}
	c.an.Funcs[fn.Name] = &FuncInfo{
		Path: path, Node: fn, InDims: inDims, PackDims: packDims, ParamDomains: paramDomains, ParamShapes: pshapes,
		ReturnShape: retSh, LocalShapes: map[string]*Shape{}, SizeFacts: map[string]*Poly{},
	}
}

func (c *checker) resolveAlias(name string) (*FuncInfo, []syntax.DimArg, []syntax.NamedDim, []syntax.DimArg, bool) {
	seen := map[string]bool{}
	cur := name
	var chain []*FuncAlias
	for {
		al, ok := c.an.FuncAliases[cur]
		if !ok || seen[cur] {
			break
		}
		seen[cur] = true
		chain = append(chain, al)
		cur = al.TargetFn
	}
	fn, ok := c.an.Funcs[cur]
	if len(chain) == 0 || !ok {
		return nil, nil, nil, nil, false
	}
	var inDims []syntax.DimArg
	var named []syntax.NamedDim
	var outDims []syntax.DimArg
	hasArrow := false
	for i := len(chain) - 1; i >= 0; i-- {
		al := chain[i]
		if len(al.InDims) > 0 {
			inDims = append([]syntax.DimArg{}, al.InDims...)
		}
		named = append(named, al.NamedDims...)
		if al.HasArrow {
			outDims = al.OutDims
			hasArrow = true
		}
	}
	return fn, inDims, named, outDims, hasArrow
}

func (c *checker) validateAlias(al *FuncAlias) {
	fn, inDims, named, outDims, hasArrow := c.resolveAlias(al.Name)
	if fn == nil {
		c.addErr(al.Path, al.Node.Span, fmt.Sprintf("alias '%s' targets unknown function '%s'", al.Name, al.TargetFn))
		return
	}
	if len(inDims) > 0 && len(inDims) != len(fn.InDims) && len(named) == 0 {
		c.addErr(al.Path, al.Node.Span, fmt.Sprintf("alias '%s': '%s' expects %d index arg(s) (%s), got %d",
			al.Name, fn.Node.Name, len(fn.InDims), strings.Join(fn.InDims, " "), len(inDims)))
	}
	for _, nd := range named {
		if !containsStr(fn.InDims, nd.Slot) {
			c.addErr(al.Path, al.Node.Span, fmt.Sprintf("alias '%s': '%s' has no index slot '%s' (available: %s)",
				al.Name, fn.Node.Name, nd.Slot, strings.Join(fn.InDims, " ")))
		}
	}
	if hasArrow && fn.ReturnShape != nil && len(outDims) > len(fn.ReturnShape.Axes) {
		c.addErr(al.Path, al.Node.Span, fmt.Sprintf("alias '%s': '%s' returns %d index/indices (%s), got %d after '->'",
			al.Name, fn.Node.Name, len(fn.ReturnShape.Axes), strings.Join(fn.ReturnShape.Axes, " "), len(outDims)))
	}
}

func (c *checker) checkFunc(info *FuncInfo, emitErrors bool) {
	c.currentFunc = info
	defer func() { c.currentFunc = nil }()
	env := map[string]*Shape{}
	for i, p := range info.Node.Params {
		ps := info.ParamShapes[i]
		if p.IsFnParam {
			env[p.Name] = &Shape{Elem: "__fn_param"}
		} else {
			env[p.Name] = &Shape{Axes: ps.Axes, Elem: ps.Elem, HasEllipsis: ps.HasEllipsis}
		}
	}
	localDims := map[string]bool{}
	localDomains := map[string]string{}
	for k, v := range info.ParamDomains {
		localDomains[k] = v
	}
	for _, d := range info.InDims {
		localDims[d] = true
	}
	for _, ps := range info.ParamShapes {
		if ixAx, ok := IxTarget(ps.Elem); ok {
			localDims[ixAx] = true
		}
	}
	localSizes := map[string]int{}
	if info.Node.ReturnType != nil {
		rsh, _ := typeToShape(info.Node.ReturnType)
		for _, a := range rsh.Axes {
			localDims[a] = true
		}
	}
	info.SizeFacts = map[string]*Poly{}
	for _, stmt := range info.Node.Body {
		if dd, ok := stmt.(*syntax.DomainDecl); ok {
			domName := ""
			if dd.Domain != nil {
				if nm, ok := dd.Domain.(*syntax.Name); ok {
					domName = nm.ID
				}
			}
			for _, nm := range dd.Names {
				localDims[nm] = true
				if domName != "" {
					localDomains[nm] = domName
				}
				if dd.SizeExpr != nil {
					if lit, ok := evalConstDomainSize(dd.SizeExpr); ok {
						localSizes[nm] = lit
					}
					if poly := EvalSize(dd.SizeExpr, func(s string) *Poly { return info.SizeFacts[s] }); poly != nil {
						info.SizeFacts[nm] = poly
					}
				}
			}
		}
	}
	localVars := map[string]bool{}
	for _, stmt := range info.Node.Body {
		if as, ok := stmt.(*syntax.AssignStmt); ok {
			for _, n := range lhsNames(as.Target) {
				localVars[n] = true
			}
		}
	}
	c.curLocalDims = localDims
	c.curLocalDomains = localDomains
	c.curPackDims = info.PackDims
	if c.curPackDims == nil {
		c.curPackDims = map[string]bool{}
	}
	c.curLocalSizes = localSizes
	c.curLocalVars = localVars
	c.curNestedLocals = map[string]*Shape{}

	c.curSizeFacts = info.SizeFacts
	if c.curSizeFacts == nil {
		c.curSizeFacts = map[string]*Poly{}
	}
	c.curIntervals = map[string]*Interval{}
	// Any parameter with bounded-index element type `&a` is statically proven in `[0, |a|-1]`.
	for i, p := range info.Node.Params {
		if ixAx, ok := IxTarget(info.ParamShapes[i].Elem); ok {
			c.curIntervals[p.Name] = &Interval{Lo: ConstInt(0), Hi: c.extentPoly(ixAx, info.Path).Sub(ConstInt(1))}
		}
	}
	var lastShape *Shape
	for passIdx := 0; passIdx < 3; passIdx++ {
		report := emitErrors && passIdx == 2
		c.extents = c.newExtentScope(info.Node.Body, info.Path, report)
		c.parents = maps.Clone(c.fileParents[info.Path])
		c.dependentData = false
		c.declareExtents(info.Node.Body, env, info.Path, report)
		for _, p := range info.Node.Params {
			c.checkParents(env[p.Name], info.Path, p.Span, report)
		}
		lastShape = nil
		for _, stmt := range info.Node.Body {
			switch s := stmt.(type) {
			case *syntax.AssignStmt:
				if c.bindIndexValue(s, env, info, report) {
					continue
				}
				valSh := c.inferExpr(s.Value, env, info.Path, report)
				for _, binding := range lhsNames(s.Target) {
					c.extents.versions[binding] = s.Span.Line
				}
				if tup, ok := s.Target.(*syntax.TupleExpr); ok {
					parts := valSh.tupleParts()
					if parts != nil {
						if report && len(parts) != len(tup.Items) {
							c.addErr(info.Path, s.Span, "tuple assignment arity mismatch")
						}
						for i := 0; i < len(tup.Items) && i < len(parts); i++ {
							if nm := lhsName(tup.Items[i]); nm != "" {
								env[nm] = parts[i]
							}
						}
						continue
					}
				}
				nm := lhsName(s.Target)
				lax := lhsAxes(s.Target)
				if nm != "" && len(lax) == 0 {
					if iv := c.inferInterval(s.Value, c.curIntervals, info.Path); iv != nil {
						c.curIntervals[nm] = iv
					}
				}
				if nm != "" && valSh != nil {
					ax := valSh.Axes
					if len(lax) > 0 {
						ax = dedup(append(append([]string{}, lax...), valSh.Axes...))
					}
					bound := *valSh
					bound.Axes = ax
					env[nm] = &bound
					for _, a := range ax {
						c.curLocalDims[a] = true
					}
				} else if nm != "" && len(lax) > 0 {
					if _, exists := env[nm]; !exists {
						env[nm] = &Shape{Axes: lax, Elem: "float"}
					}
				}
			case *syntax.TypeDecl:
				sh, _ := typeToShape(s.TypeExpr)
				for _, nm := range s.Names {
					env[nm] = sh
				}
			case *syntax.AssertStmt:
				c.inferExpr(s.Expr, env, info.Path, report)
			case *syntax.LogStmt:
				if s.Value != nil {
					lsh := c.inferExpr(s.Value, env, info.Path, report)
					if lsh != nil {
						if _, exists := env[s.Name]; !exists {
							env[s.Name] = lsh
						}
					}
				} else {
					c.inferExpr(&syntax.Name{Span: s.Span, ID: s.Name}, env, info.Path, report)
				}
				if s.Cond != nil {
					c.inferExpr(s.Cond, env, info.Path, report)
				}
			case *syntax.ExprStmt:
				lastShape = c.inferExpr(s.Expr, env, info.Path, report)
			}
		}
	}

	nested := c.curNestedLocals
	c.curLocalDims = map[string]bool{}
	c.curLocalDomains = map[string]string{}
	c.curPackDims = map[string]bool{}
	c.curLocalSizes = map[string]int{}
	c.curLocalVars = map[string]bool{}
	c.curNestedLocals = map[string]*Shape{}
	merged := map[string]*Shape{}
	for k, v := range nested {
		merged[k] = v
	}
	for k, v := range env {
		merged[k] = v
	}
	info.LocalShapes = merged
	if info.Node.ReturnType != nil {
		rsh, _ := typeToShape(info.Node.ReturnType)
		if lastShape != nil && lastShape.HasEllipsis && !rsh.HasEllipsis && len(rsh.SubShapes) == 0 {
			rsh = &Shape{Axes: rsh.Axes, Elem: rsh.Elem, HasEllipsis: true}
		}
		if emitErrors && lastShape != nil && c.an.Numeric[rsh.Elem] != "" && lastShape.Elem != rsh.Elem {
			c.addErr(info.Path, info.Node.Span, fmt.Sprintf("expected %s, got %s", rsh.Elem, lastShape.Elem))
		}
		if lastShape != nil && lastShape.Elem == rsh.Elem {
			rsh.FieldRenames = lastShape.FieldRenames
		}
		info.ReturnShape = rsh
	} else if lastShape != nil {
		info.ReturnShape = lastShape
	}
	if emitErrors && hasAnonymous(lastShape) && !c.validSliceResult(info, lastShape, env) {
		c.addErr(info.Path, info.Node.Span, "anonymous slice axes need fresh names in the return type or an explicit rename")
	}
	c.checkParents(info.ReturnShape, info.Path, info.Node.Span, emitErrors)
	info.ExtentAxes = c.parents
	info.DependentData = c.dependentData
	info.resizedFrom = map[string][]string{}
	if info.ReturnShape != nil {
		for _, axis := range info.ReturnShape.Axes {
			for _, source := range c.extents.derived[axis] {
				if containsStr(info.InDims, source) {
					info.resizedFrom[axis] = append(info.resizedFrom[axis], source)
				}
			}
		}
	}
}

func (c *checker) checkTopStmts(prog *syntax.Program) {
	c.extents = c.newExtentScope(prog.Stmts, prog.Path, true)
	c.extents.result = nil
	c.parents = maps.Clone(c.fileParents[prog.Path])
	env := map[string]*Shape{}
	for k, v := range c.an.GlobalsByFile[prog.Path] {
		env[k] = v
	}
	for _, stmt := range prog.Stmts {
		switch s := stmt.(type) {
		case *syntax.AssignStmt:
			if _, isDB := s.Value.(*syntax.DimBind); isDB {
				continue
			}
			nm := lhsName(s.Target)
			if _, isAl := c.an.FuncAliases[nm]; isAl {
				continue
			}
			sh := c.inferExpr(s.Value, env, prog.Path, true)
			c.extents.versions[nm] = s.Span.Line
			if nm != "" && sh != nil {
				ax := sh.Axes
				if lax := lhsAxes(s.Target); len(lax) > 0 {
					ax = dedup(append(append([]string{}, lax...), sh.Axes...))
				}
				res := &Shape{Axes: ax, Elem: sh.Elem, HasEllipsis: sh.HasEllipsis}
				env[nm] = res
				c.an.GlobalsByFile[prog.Path][nm] = res
				c.an.Globals[nm] = res
			}
		case *syntax.AssertStmt:
			c.inferExpr(s.Expr, env, prog.Path, true)
		case *syntax.LogStmt:
			if s.Value != nil {
				c.inferExpr(s.Value, env, prog.Path, true)
			} else {
				c.inferExpr(&syntax.Name{Span: s.Span, ID: s.Name}, env, prog.Path, true)
			}
			if s.Cond != nil {
				c.inferExpr(s.Cond, env, prog.Path, true)
			}
		case *syntax.ExprStmt:
			c.inferExpr(s.Expr, env, prog.Path, true)
		}
	}
}

// ---- Expression inference ----

func (c *checker) bodyShape(axes []string, body syntax.Expr, env map[string]*Shape, path string, report bool, consumed []string) *Shape {
	outer := c.bound
	c.bound = strSet(axes)
	maps.Copy(c.bound, outer)
	for _, a := range axes {
		for _, p := range c.parents[a] {
			c.bound[p] = true
		}
	}
	sh := c.inferConsumed(body, env, path, report, consumed, valueRead)
	c.bound = outer
	return sh
}

func (c *checker) localShape(sh *Shape) *Shape {
	if sh == nil {
		return nil
	}
	if len(sh.SubShapes) == 0 && !slices.ContainsFunc(sh.Axes, func(a string) bool { return c.bound[a] }) {
		return sh
	}
	local := *sh
	local.Axes = slices.DeleteFunc(slices.Clone(sh.Axes), func(a string) bool { return c.bound[a] })
	local.SubShapes = slices.Clone(sh.SubShapes)
	for i, sub := range local.SubShapes {
		local.SubShapes[i] = c.localShape(sub)
	}
	return &local
}

func (c *checker) inferExpr(expr syntax.Expr, env map[string]*Shape, path string, emitErrors bool) *Shape {
	return c.inferConsumed(expr, env, path, emitErrors, nil, valueRead)
}

// Explicit indexing, renaming and field access select the receiver before
// any remaining loop coordinates are applied to the result.
type readMode int

const (
	valueRead readMode = iota
	receiverRead
	renameRead
)

func (c *checker) inferConsumed(expr syntax.Expr, env map[string]*Shape, path string, emitErrors bool, consumed []string, mode readMode) *Shape {
	renaming := mode == renameRead
	sh := c.inferExprInner(expr, env, path, emitErrors)
	if sh != nil {
		if ix, ok := expr.(*syntax.IndexExpr); ok && len(c.parents) > 0 && !renaming {
			sh = c.selectSlice(ix, sh, env, consumed, path, emitErrors)
		}
		if mode == valueRead && len(c.steps) > 0 {
			switch expr.(type) {
			case *syntax.Name, *syntax.SizeExpr, *syntax.MemberExpr, *syntax.IndexExpr, *syntax.AxisOp:
				var selected []string
				for _, a := range c.steps {
					if slices.Contains(sh.Axes, a) {
						selected = append(selected, a)
						local := *sh
						local.Axes = removeStr(sh.Axes, a)
						sh = &local
					}
				}
				if emitErrors && len(selected) > 0 {
					c.an.StepAxes[expr] = selected
				}
			}
		}
		c.an.ExprShapes[expr] = sh
		if mode == valueRead && emitErrors && len(c.bound) > 0 {
			if local := c.localShape(sh); local != sh {
				c.local[expr] = local
			}
		}
		if len(c.parents) > 0 {
			if ix, ok := expr.(*syntax.IndexExpr); ok && emitErrors {
				c.checkSelection(ix, sh, consumed, renaming, path)
			}
			if op, ok := expr.(*syntax.AxisOp); ok {
				c.renameDependencies(op, path, emitErrors)
			}
		}
		switch expr.(type) {
		case *syntax.ReduceExpr, *syntax.Contract, *syntax.AxisOp, *syntax.CallExpr:
			c.checkParents(sh, path, expr.GetSpan(), emitErrors)
		case *syntax.StructLit, *syntax.Binary, *syntax.IfExpr, *syntax.IndexExpr:
			if c.an.Types[sh.Elem] != nil {
				c.checkParents(sh, path, expr.GetSpan(), emitErrors)
			}
		}
	}
	return sh
}

func (c *checker) inferExprInner(expr syntax.Expr, env map[string]*Shape, path string, emitErrors bool) *Shape {
	switch e := expr.(type) {
	case *syntax.Coordinate:
		parents := c.parents[e.ID]
		if len(parents) > 0 {
			c.dependentData = true
		}
		return &Shape{Axes: append(slices.Clone(parents), e.ID), Elem: "int"}
	case *syntax.Typed:
		sh, _ := typeToShape(e.Type)
		c.checkParents(sh, path, e.Span, emitErrors)
		if e.Values == nil && syntax.Literal(e.Value) == "" {
			got := c.inferExpr(e.Value, env, path, emitErrors)
			if emitErrors && (got == nil || got.Elem != sh.Elem || strings.Join(got.Axes, " ") != strings.Join(sh.Axes, " ")) {
				c.addErr(path, e.Span, "initializer disagrees with declared type")
			}
		}
		return sh
	case *syntax.Broadcast:
		body := c.bodyShape(e.Axes, e.Body, env, path, emitErrors, nil)
		if body == nil {
			return nil
		}
		var axes []string
		for _, a := range e.Axes {
			_, global := c.an.DomainsByFile[path][a]
			parents, declared := c.parents[a]
			if emitErrors && !global && !declared && !c.curLocalDims[a] {
				c.addErr(path, e.Span, "unknown extent '"+a+"'")
			}
			for _, p := range parents {
				if !slices.Contains(e.Axes, p) {
					axes = append(axes, p)
				}
			}
		}
		if emitErrors {
			c.checkDistinct(e.Axes, path, e.Span, "broadcast")
		}
		sh := body.lead(append(axes, e.Axes...))
		for _, part := range append([]*Shape{sh}, sh.SubShapes...) {
			c.checkParents(part, path, e.Span, emitErrors)
		}
		return sh
	case *syntax.Num:
		if isDigits(e.Text) {
			return &Shape{Elem: "int"}
		}
		return &Shape{Elem: "float"}
	case *syntax.Name:
		if sh, ok := env[e.ID]; ok {
			return sh
		}
		if c.curLocalVars[e.ID] && !c.extents.isIndexValue(e.ID) {
			return nil
		}
		if fg := c.an.GlobalsByFile[path]; fg != nil {
			if sh, ok := fg[e.ID]; ok {
				return sh
			}
		}
		if parents, ok := c.parents[e.ID]; ok {
			if !c.bound[e.ID] && c.extents.isIndexValue(e.ID) {
				return &Shape{Axes: parents, Elem: "int"}
			}
			if len(parents) > 0 {
				c.dependentData = true
			}
			return &Shape{Axes: dedup(append(append([]string{}, parents...), e.ID)), Elem: "int"}
		}
		if fd := c.an.DomainsByFile[path]; fd != nil {
			if _, ok := fd[e.ID]; ok {
				return &Shape{Axes: []string{e.ID}, Elem: "int"}
			}
		}
		base := strings.TrimRight(e.ID, "'\"")
		if c.curPackDims[e.ID] {
			if emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("index tuple '%s' cannot be used directly as a coordinate; use 'ravel(%s)' for explicit linear order", e.ID, e.ID))
			}
			return &Shape{Axes: []string{e.ID}, Elem: "int"}
		}
		if c.curLocalDims[e.ID] || c.curLocalDims[base] {
			return &Shape{Axes: []string{e.ID}, Elem: "int"}
		}
		if e.ID == "inf" || e.ID == "pi" || e.ID == "e" {
			return &Shape{Elem: "float"}
		}
		if e.ID == "true" || e.ID == "false" {
			return &Shape{Elem: "bool"}
		}
		return nil
	case *syntax.SizeExpr:
		if nm, ok := e.Expr.(*syntax.Name); ok {
			return &Shape{Axes: c.parents[nm.ID], Elem: "int"}
		}
		return &Shape{Elem: "int"}
	case *syntax.TupleExpr:
		var axes []string
		var elems []string
		var subs []*Shape
		hasEll := false
		for _, it := range e.Items {
			sh := c.inferExpr(it, env, path, emitErrors)
			if sh != nil {
				axes = append(axes, sh.Axes...)
				elems = append(elems, sh.Elem)
				subs = append(subs, sh)
				hasEll = hasEll || sh.HasEllipsis
			}
		}
		var subOut []*Shape
		if len(subs) == len(e.Items) {
			subOut = subs
		}
		return &Shape{Axes: dedup(axes), Elem: "(" + strings.Join(elems, ", ") + ")", SubShapes: subOut, HasEllipsis: hasEll}
	case *syntax.Unary:
		sh := c.inferExpr(e.Operand, env, path, emitErrors)
		if sh == nil {
			return nil
		}
		if emitErrors {
			c.checkRecordOp(e.Op, sh.Elem, "", path, e.Span)
		}
		if e.Op == "not" {
			return &Shape{Axes: sh.Axes, Elem: "bool", HasEllipsis: sh.HasEllipsis}
		}
		return sh
	case *syntax.Binary:
		ls := c.inferExpr(e.Left, env, path, emitErrors)
		rs := c.inferExpr(e.Right, env, path, emitErrors)
		if ls == nil {
			return rs
		}
		if rs == nil {
			return ls
		}
		axes := dedup(append(append([]string{}, ls.Axes...), rs.Axes...))
		hasEll := ls.HasEllipsis || rs.HasEllipsis
		if emitErrors && ls.Elem != rs.Elem && c.an.Numeric[ls.Elem] != "" && c.an.Numeric[rs.Elem] != "" {
			c.addErr(path, e.Span, fmt.Sprintf("incompatible numeric types '%s' and '%s'", ls.Elem, rs.Elem))
		}
		switch e.Op {
		case "==", "!=", "<", "<=", ">", ">=", "and", "or":
			if emitErrors && (c.an.Types[ls.Elem] != nil || c.an.Types[rs.Elem] != nil) {
				c.addErr(path, e.Span, "project a field before comparing records")
			}
			return &Shape{Axes: axes, Elem: "bool", HasEllipsis: hasEll}
		}
		elem := c.operatorElem(e.Op, ls, rs, path, e.Span, emitErrors)
		if e.Op == "/" && (elem == "int" || c.an.Numeric[elem] == "int" || strings.HasPrefix(elem, "&")) {
			elem = "float"
		}
		return &Shape{Axes: axes, Elem: elem, HasEllipsis: hasEll}
	case *syntax.Contract:
		ls := c.inferExpr(e.Left, env, path, emitErrors)
		rs := c.inferExpr(e.Right, env, path, emitErrors)
		if ls == nil || rs == nil {
			return nil
		}
		for _, ax := range e.Axes {
			if !containsStr(ls.Axes, ax) && emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("contraction '*%s': left operand [%s] lacks index '%s'", ax, strings.Join(ls.Axes, " "), ax))
			}
			if !containsStr(rs.Axes, ax) && emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("contraction '*%s': right operand [%s] lacks index '%s'", ax, strings.Join(rs.Axes, " "), ax))
			}
		}
		cset := strSet(e.Axes)
		var out []string
		for _, a := range append(append([]string{}, ls.Axes...), rs.Axes...) {
			if !cset[a] {
				out = append(out, a)
			}
		}
		return c.reduction(e.Axes, &Shape{Axes: dedup(out), Elem: c.operatorElem("*", ls, rs, path, e.Span, emitErrors), HasEllipsis: ls.HasEllipsis || rs.HasEllipsis}, emitErrors)
	case *syntax.IfExpr:
		ts := c.inferExpr(e.ThenExpr, env, path, emitErrors)
		cs := c.inferExpr(e.Cond, env, path, emitErrors)
		es := c.inferExpr(e.ElseExpr, env, path, emitErrors)
		var axes []string
		hasEll := false
		for _, s := range []*Shape{cs, ts, es} {
			if s != nil {
				axes = append(axes, s.Axes...)
				hasEll = hasEll || s.HasEllipsis
			}
		}
		elem := "float"
		if ts != nil && es != nil {
			elem = c.operatorElem("", ts, es, path, e.Span, emitErrors)
		} else if ts != nil {
			elem = ts.Elem
		} else if es != nil {
			elem = es.Elem
		}
		return &Shape{Axes: dedup(axes), Elem: elem, HasEllipsis: hasEll}
	case *syntax.LoopExpr:
		// Fresh seed renames are scalar in a step. The scan collects their
		// extents over its index, restoring the outer bindings on exit.
		outerParents := c.parents
		var stepAxes []string
		stepFn, pattern := c.stepSignature(e)
		var slots []string
		if e.Kind == "scan" && c.currentFunc != nil && len(e.Binds) == 1 {
			available := func(axis string) bool {
				_, fixed := c.an.DomainSizesByFile[path][axis]
				_, selected := c.extents.selections[axis]
				return axis != e.AxisVar && !containsStr(c.currentFunc.InDims, axis) && !fixed && !selected && !c.extents.bounds[axis]
			}
			fresh := func(axis string) bool {
				if _, declared := outerParents[axis]; declared || !available(axis) {
					return false
				}
				// Later assignments can still be in env from the preceding pass.
				for name := range c.extents.versions {
					if sh := env[name]; sh != nil && containsStr(sh.Axes, axis) {
						return false
					}
				}
				return true
			}
			bind := func(axis string, site syntax.Span, rebound bool) {
				if rebound && fresh(axis) {
					outerParents[axis] = []string{e.AxisVar}
					if emitErrors && !c.checkCycle(axis, path, site) {
						c.checkParents(&Shape{Axes: outerParents[axis], Elem: "int"}, path, site, true)
					}
				}
				if available(axis) && slices.Equal(outerParents[axis], []string{e.AxisVar}) {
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
					if op.Mode == "rename" && op.Source.Kind == "ident" && op.Target.Kind == "ident" && op.Source.Name != op.Target.Name {
						bind(op.Target.Name, op.Target.Span, rebound[op.Target.Name])
					}
				}
			}
		}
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
		if e.Mode == "of" {
			if e.Pack.Kind == "ident" && !c.curPackDims[e.Pack.Name] && emitErrors {
				c.addErr(path, e.Pack.Span, fmt.Sprintf("'%s' is not an ordered index tuple; declare it as '[(%s) ...]' in the signature", e.Pack.Name, e.Pack.Name))
			}
			subEnv := map[string]*Shape{}
			for k, v := range env {
				subEnv[k] = v
			}
			for i, b := range e.Binds {
				subEnv[b.Name] = initShapes[i]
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
			c.extents = c.newExtentScope(e.Body, path, emitErrors)
			c.declareExtents(e.Body, subEnv, path, emitErrors)
			var bodySh *Shape
			for _, st := range e.Body {
				switch bs := st.(type) {
				case *syntax.AssignStmt:
					vsh := c.inferExpr(bs.Value, subEnv, path, emitErrors)
					for _, binding := range lhsNames(bs.Target) {
						c.extents.versions[binding] = bs.Span.Line
					}
					if tup, ok := bs.Target.(*syntax.TupleExpr); ok && vsh != nil && len(vsh.SubShapes) > 0 {
						for i := 0; i < len(tup.Items) && i < len(vsh.SubShapes); i++ {
							if nm := lhsName(tup.Items[i]); nm != "" {
								subEnv[nm] = vsh.SubShapes[i]
							}
						}
					} else if nm := lhsName(bs.Target); nm != "" && vsh != nil {
						subEnv[nm] = vsh
					}
				case *syntax.ExprStmt:
					bodySh = c.inferExpr(bs.Expr, subEnv, path, emitErrors)
				}
			}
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
			stripAx := func(s *Shape) *Shape {
				if s == nil {
					return nil
				}
				if len(s.SubShapes) > 0 {
					subs := make([]*Shape, len(s.SubShapes))
					parts := make([]string, len(s.SubShapes))
					for i, ss := range s.SubShapes {
						subs[i] = &Shape{Axes: removeStr(ss.Axes, e.AxisVar), Elem: ss.Elem, HasEllipsis: ss.HasEllipsis}
						parts[i] = subs[i].Format()
					}
					return &Shape{Elem: "(" + strings.Join(parts, ", ") + ")", SubShapes: subs, HasEllipsis: s.HasEllipsis}
				}
				return &Shape{Axes: dedup(removeStr(s.Axes, e.AxisVar)), Elem: s.Elem, HasEllipsis: s.HasEllipsis}
			}
			if bodySh != nil {
				return stripAx(bodySh)
			}
			if len(initShapes) == 1 {
				return initShapes[0]
			}
			return tupleShapeOf(initShapes)
		}

		// Mode == "index": runtime ordered fold (`for`) or scan (`scan`) over an index.
		if e.Bound != nil {
			bSh := c.inferExpr(e.Bound, env, path, emitErrors)
			if emitErrors && bSh != nil && len(bSh.Axes) > 0 {
				c.addErr(path, e.Bound.GetSpan(), fmt.Sprintf("'to' bound for '%s' must be a scalar int, got %s", e.AxisVar, bSh.Format()))
			}
		}
		subEnv := map[string]*Shape{}
		for k, v := range env {
			subEnv[k] = v
		}
		for i, b := range e.Binds {
			subEnv[b.Name] = initShapes[i]
			if c.curNestedLocals != nil && initShapes[i] != nil {
				c.curNestedLocals[b.Name] = initShapes[i]
			}
		}
		subEnv[e.AxisVar] = &Shape{Elem: "int"}
		outerSteps := c.steps
		c.steps = append(c.steps, e.AxisVar)
		defer func() { c.steps = outerSteps }()

		hadLocalDim := c.curLocalDims[e.AxisVar]
		c.curLocalDims[e.AxisVar] = true
		savedLocDom, hadLocDom := c.curLocalDomains[e.AxisVar]
		savedIv, hadIv := c.curIntervals[e.AxisVar]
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
		defer func() {
			if !hadLocalDim {
				delete(c.curLocalDims, e.AxisVar)
			}
			if hadLocDom {
				c.curLocalDomains[e.AxisVar] = savedLocDom
			} else {
				delete(c.curLocalDomains, e.AxisVar)
			}
			if hadIv {
				c.curIntervals[e.AxisVar] = savedIv
			} else {
				delete(c.curIntervals, e.AxisVar)
			}
		}()

		var bodySh *Shape
		outer, parents := c.extents, c.parents
		defer func() { c.extents, c.parents = outer, parents }()
		for pass := 0; pass < 2; pass++ {
			rep := emitErrors && pass == 1
			c.parents = maps.Clone(parents)
			c.extents = c.newExtentScope(e.Body, path, rep)
			c.declareExtents(e.Body, subEnv, path, rep)
			bodySh = nil
			for _, st := range e.Body {
				switch bs := st.(type) {
				case *syntax.DomainDecl:
					for _, n := range bs.Names {
						c.curLocalDims[n] = true
						if nm, ok := bs.Domain.(*syntax.Name); ok {
							c.curLocalDomains[n] = nm.ID
						}
					}
				case *syntax.AssignStmt:
					vsh := c.inferExpr(bs.Value, subEnv, path, rep)
					for _, binding := range lhsNames(bs.Target) {
						c.extents.versions[binding] = bs.Span.Line
					}
					if tup, ok := bs.Target.(*syntax.TupleExpr); ok && vsh != nil && len(vsh.SubShapes) > 0 {
						for i := 0; i < len(tup.Items) && i < len(vsh.SubShapes); i++ {
							if nm := lhsName(tup.Items[i]); nm != "" {
								subEnv[nm] = vsh.SubShapes[i]
								if c.curNestedLocals != nil && vsh.SubShapes[i] != nil {
									c.curNestedLocals[nm] = vsh.SubShapes[i]
								}
							}
						}
					} else if nm := lhsName(bs.Target); nm != "" {
						if iv := c.inferInterval(bs.Value, c.curIntervals, path); iv != nil {
							c.curIntervals[nm] = iv
						}
						if vsh != nil {
							subEnv[nm] = vsh
							if c.curNestedLocals != nil {
								c.curNestedLocals[nm] = vsh
							}
						}
					}
				case *syntax.AssertStmt:
					c.inferExpr(bs.Expr, subEnv, path, rep)
				case *syntax.LogStmt:
					if bs.Value != nil {
						c.inferExpr(bs.Value, subEnv, path, rep)
					}
					if bs.Cond != nil {
						c.inferExpr(bs.Cond, subEnv, path, rep)
					}
				case *syntax.ExprStmt:
					bodySh = c.inferExpr(bs.Expr, subEnv, path, rep)
				}
			}
			// Refine carry shapes from body output (e.g. `m = 0` promoted to `GptW` on pass 0).
			if bodySh != nil {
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
					matches := func(a, b string) bool {
						return a == b || anonymous(a) && (anonymous(b) || slices.Equal(c.parents[b], []string{e.AxisVar}) ||
							stepFn != nil && slices.Contains(stepFn.ReturnShape.Axes, b) && !slices.Contains(stepFn.InDims, b))
					}
					if rep && (bodySh.Elem != seed.Elem || !slices.EqualFunc(seed.Axes, bodySh.Axes, matches)) {
						c.addErr(path, e.Span, "fold result must match the named and anonymous carry axes")
					}
					bodySh = seed
				}
				if len(e.Binds) == 1 {
					subEnv[e.Binds[0].Name] = bodySh
					if c.curNestedLocals != nil {
						c.curNestedLocals[e.Binds[0].Name] = bodySh
					}
				} else if len(bodySh.SubShapes) == len(e.Binds) {
					for i, b := range e.Binds {
						subEnv[b.Name] = bodySh.SubShapes[i]
						if c.curNestedLocals != nil && bodySh.SubShapes[i] != nil {
							c.curNestedLocals[b.Name] = bodySh.SubShapes[i]
						}
					}
				}
			}
		}

		res := bodySh
		if res == nil {
			if len(initShapes) == 1 {
				res = initShapes[0]
			} else {
				res = tupleShapeOf(initShapes)
			}
		}
		if res == nil {
			return nil
		}
		if e.Kind == "scan" {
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
			if len(stepAxes) > 0 && emitErrors && initShapes[0] != nil {
				seed := initShapes[0]
				if !sameParents(seed.Axes, res.Axes) || seed.Elem != res.Elem {
					c.addErr(path, e.Span, "scan step must preserve carry axes and element type")
				}
			}
			if len(res.SubShapes) > 0 {
				subs := make([]*Shape, len(res.SubShapes))
				parts := make([]string, len(res.SubShapes))
				for i, ss := range res.SubShapes {
					ax := dedup(append([]string{e.AxisVar}, ss.Axes...))
					subs[i] = &Shape{Axes: ax, Elem: ss.Elem, HasEllipsis: ss.HasEllipsis}
					parts[i] = subs[i].Format()
				}
				return &Shape{Elem: "(" + strings.Join(parts, ", ") + ")", SubShapes: subs, HasEllipsis: res.HasEllipsis}
			}
			ax := dedup(append([]string{e.AxisVar}, res.Axes...))
			return &Shape{Axes: ax, Elem: res.Elem, HasEllipsis: res.HasEllipsis}
		}
		return res
	case *syntax.ReduceExpr:
		// Parallel axis-pack reduction: `min{p of s} expr` / `sum{p of (h w)} expr`
		if len(e.Dims) == 1 && e.Dims[0].Kind == "pack_of" {
			pVar := e.Dims[0].Name
			packArg := e.Dims[0].Items[0]
			if packArg.Kind == "ident" && !c.curPackDims[packArg.Name] && emitErrors {
				c.addErr(path, packArg.Span, fmt.Sprintf("'%s' is not an ordered index tuple; declare it as '[(%s) ...]' in the signature", packArg.Name, packArg.Name))
			}
			subEnv := map[string]*Shape{}
			for k, v := range env {
				subEnv[k] = v
			}
			subEnv[pVar] = &Shape{Axes: []string{pVar}, Elem: "int"}
			// Check body without spurious missing-axis errors on the abstract pack loop var `pVar`.
			bs := c.inferExpr(e.Body, subEnv, path, false)
			if bs == nil {
				return nil
			}
			var out []string
			for _, a := range bs.Axes {
				if a != pVar {
					out = append(out, a)
				}
			}
			return &Shape{Axes: out, Elem: bs.Elem, HasEllipsis: bs.HasEllipsis}
		}
		var redAxes []string
		hasStar := false
		for _, d := range e.Dims {
			for _, ax := range d.Expand() {
				if ax == "*" {
					hasStar = true
				}
				redAxes = append(redAxes, ax)
			}
		}
		subEnv := env
		if hasStar {
			subEnv = map[string]*Shape{}
			for k, v := range env {
				subEnv[k] = v
			}
			for _, ax := range redAxes {
				if ax != "*" {
					subEnv["__member_wild_"+ax] = &Shape{Elem: "__member_wild"}
				}
			}
		}
		bs := c.bodyShape(redAxes, e.Body, subEnv, path, emitErrors, redAxes)
		if bs == nil {
			return nil
		}
		if !hasStar && c.an.Types[bs.Elem] == nil {
			var missing []string
			for _, a := range redAxes {
				_, global := c.an.DomainsByFile[path][a]
				_, declared := c.parents[a]
				if !containsStr(bs.Axes, a) && (c.curLocalDims[a] || global || declared) {
					missing = append(missing, a)
				}
			}
			if len(missing) > 0 {
				e.Body = &syntax.Broadcast{Span: e.Body.GetSpan(), Axes: missing, Names: missing, Body: e.Body}
				bs = c.bodyShape(redAxes, e.Body, subEnv, path, emitErrors, nil)
				if bs == nil {
					return nil
				}
			}
		}
		if emitErrors && BuiltinReduceFns[e.Op] && c.an.Funcs[e.Op] == nil {
			c.checkRecordOp(e.Op, bs.Elem, "", path, e.Span)
		}
		if hasStar {
			elem := bs.Elem
			if e.Op == "mean" || e.Op == "lse" || e.Op == "var" {
				elem = "float"
			}
			return &Shape{Axes: nil, Elem: elem, HasEllipsis: false}
		}
		if emitErrors {
			for _, ax := range redAxes {
				if !containsStr(bs.Axes, ax) {
					if c.an.Types[bs.Elem] != nil {
						c.addErr(path, e.Span, fmt.Sprintf("record '%s' has no outer index '%s'", bs.Elem, ax))
						continue
					}
					c.addWarn(path, e.Span, fmt.Sprintf("reduction '%s{%s}' does not use index '%s' (body has indices [%s])",
						e.Op, ax, ax, strings.Join(bs.Axes, " ")))
				}
			}
		}
		rset := strSet(redAxes)
		var out []string
		for _, a := range bs.Axes {
			if !rset[a] {
				out = append(out, a)
			}
		}
		elem := bs.Elem
		if c.an.Types[elem] == nil && (e.Op == "mean" || e.Op == "lse" || e.Op == "var") {
			elem = "float"
		}
		return c.reduction(redAxes, &Shape{Axes: out, Elem: elem, HasEllipsis: bs.HasEllipsis}, emitErrors)
	case *syntax.AxisOp:
		if nm, ok := e.Tensor.(*syntax.Name); ok {
			if _, isFn := c.an.Funcs[nm.ID]; isFn {
				return &Shape{Elem: "__fn_val"}
			}
		}
		var renamed []string
		for _, op := range e.Ops {
			if op.Source.Kind == "ident" && op.Target.Kind == "ident" && op.Source.Name != op.Target.Name {
				renamed = append(renamed, op.Source.Name)
			}
		}
		ts := c.inferConsumed(e.Tensor, env, path, emitErrors, renamed, renameRead)
		if ts == nil {
			return nil
		}
		elem := ts.Elem
		target, bounded := IxTarget(elem)
		selected := selectedParents(e.Tensor)
		axes := append([]string{}, ts.Axes...)
		for _, op := range e.Ops {
			src := op.Source.Expand()
			dst := op.Target.Expand()
			if bounded && len(src) == 1 && src[0] == target && len(dst) == 1 && slices.ContainsFunc(c.parents[target], func(p string) bool { return selected[p] != nil }) {
				elem = "&" + dst[0]
				if !containsStr(axes, target) {
					continue
				}
			}
			firstPos := len(axes)
			missing := ""
			for _, a := range src {
				idx := indexStr(axes, a)
				if idx < 0 {
					missing = a
					break
				}
				if idx < firstPos {
					firstPos = idx
				}
			}
			if missing != "" {
				if emitErrors {
					c.addErr(path, op.Span, fmt.Sprintf("index op: tensor [%s] lacks index '%s'", strings.Join(ts.Axes, " "), missing))
				}
				continue
			}
			if len(src) == 1 && len(dst) == 1 && src[0] != dst[0] {
				for _, origin := range c.extents.derived[src[0]] {
					c.recordExtent(e, dst[0], origin, path, emitErrors)
				}
			}
			sset := strSet(src)
			var rem []string
			for _, a := range axes {
				if !sset[a] {
					rem = append(rem, a)
				}
			}
			if firstPos > len(rem) {
				firstPos = len(rem)
			}
			next := make([]string, 0, len(rem)+len(dst))
			next = append(next, rem[:firstPos]...)
			next = append(next, dst...)
			next = append(next, rem[firstPos:]...)
			axes = next
			if emitErrors {
				c.checkDistinct(axes, path, op.Span, "index transformation")
			}
		}
		return &Shape{Axes: dedup(axes), Elem: elem, HasEllipsis: ts.HasEllipsis}
	case *syntax.IndexExpr:
		ts := c.inferConsumed(e.Tensor, env, path, emitErrors, nil, receiverRead)
		if ts == nil {
			return nil
		}
		axes := append([]string{}, ts.Axes...)
		hasEll := ts.HasEllipsis
		for _, item := range e.Items {
			if item.Target != nil {
				tgtAxes := item.Target.Expand()
				valSh := c.inferExpr(item.Expr, env, path, emitErrors)
				if valSh != nil {
					hasEll = hasEll || valSh.HasEllipsis
				}
				firstPos := len(axes)
				missing := ""
				for _, a := range tgtAxes {
					idx := indexStr(axes, a)
					if idx < 0 {
						missing = a
						break
					}
					if idx < firstPos {
						firstPos = idx
					}
				}
				if missing != "" {
					if emitErrors {
						c.addErr(path, item.Span, fmt.Sprintf("index '%s' not in tensor indices [%s]", missing, strings.Join(ts.Axes, " ")))
					}
					continue
				}
				if len(tgtAxes) > 1 && emitErrors && valSh != nil {
					parts := valSh.tupleParts()
					if len(parts) != len(tgtAxes) || len(strSet(tgtAxes)) != len(tgtAxes) {
						c.addErr(path, item.Span, "expected one coordinate per distinct gather axis")
					} else {
						for i, axis := range tgtAxes {
							c.checkIx(axis, parts[i].Elem, path, item.Span)
						}
					}
				}
				if len(tgtAxes) == 1 {
					// Domain equality check: if both target index and index expression carry domains, they must match!
					if emitErrors {
						if valSh != nil {
							c.checkIx(tgtAxes[0], valSh.Elem, path, item.Span)
						}
						axDom := c.domainOf(tgtAxes[0], path)
						idxDom := ""
						if valSh != nil {
							idxDom = c.elemDomain(valSh.Elem, path)
						}
						if idxDom == "" {
							if nm, ok := item.Expr.(*syntax.Name); ok {
								if _, isVar := env[nm.ID]; !isVar {
									idxDom = c.domainOf(nm.ID, path)
								}
							}
						}
						if axDom != "" && idxDom != "" && axDom != idxDom {
							c.addErr(path, item.Span, fmt.Sprintf("domain mismatch indexing '%s' (domain '%s') with domain '%s'", tgtAxes[0], axDom, idxDom))
						}
					}
					proof := c.proveInDomain(item.Expr, tgtAxes[0], c.curIntervals, path)
					if proof == BoundsProvenIn {
						c.an.ProvenInBounds[item.Expr] = true
					} else if proof == BoundsProvenOut && emitErrors {
						c.addErr(path, item.Span, fmt.Sprintf("index for '%s' is statically out of bounds", tgtAxes[0]))
					} else if emitErrors {
						if lit, ok := evalIntLit(item.Expr); ok {
							if bnd, ok := c.sizeOfAxis(tgtAxes[0], path); ok && (lit < 0 || lit >= bnd) {
								c.addErr(path, item.Span, fmt.Sprintf("index %d is out of bounds for '%s' (size %d)", lit, tgtAxes[0], bnd))
							}
						}
					}
				}
				tset := strSet(tgtAxes)
				var rem []string
				for _, a := range axes {
					if !tset[a] {
						rem = append(rem, a)
					}
				}
				rset := strSet(rem)
				var ins []string
				if valSh != nil {
					for _, a := range valSh.Axes {
						if !rset[a] {
							ins = append(ins, a)
						}
					}
				}
				if firstPos > len(rem) {
					firstPos = len(rem)
				}
				next := make([]string, 0, len(rem)+len(ins))
				next = append(next, rem[:firstPos]...)
				next = append(next, ins...)
				next = append(next, rem[firstPos:]...)
				axes = next
			} else if _, ok := item.Expr.(*syntax.Num); ok && e.Positional && len(axes) > 0 {
				axes = axes[1:]
			}
		}
		return &Shape{Axes: dedup(axes), Elem: ts.Elem, HasEllipsis: hasEll, FieldRenames: ts.FieldRenames}
	case *syntax.MemberExpr:
		os := c.inferConsumed(e.Obj, env, path, emitErrors, nil, receiverRead)
		if os == nil {
			return nil
		}
		if env["__member_wild_"+e.Attr] != nil {
			return &Shape{Axes: nil, Elem: "float", HasEllipsis: true}
		}
		if ti, ok := c.an.Types[os.Elem]; ok {
			if declared, ok := ti.Fields[e.Attr]; ok {
				fsh := c.resolveField(os, declared)
				if emitErrors {
					c.checkDistinct(append(append([]string{}, os.Axes...), fsh.Axes...), path, e.Span, "field '"+e.Attr+"'")
				}
				return &Shape{
					Axes:         dedup(append(append([]string{}, os.Axes...), fsh.Axes...)),
					Elem:         fsh.Elem,
					FieldRenames: fsh.FieldRenames,
					HasEllipsis:  os.HasEllipsis || fsh.HasEllipsis,
				}
			}
			if emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("type '%s' has no field '%s'", os.Elem, e.Attr))
			}
			return nil
		}
		if emitErrors {
			switch os.Elem {
			case "float", "int", "bool":
				c.addErr(path, e.Span, fmt.Sprintf("unknown member '.%s' on %s", e.Attr, os.Format()))
			}
		}
		return os
	case *syntax.StructLit:
		ti, ok := c.an.Types[e.TypeName]
		if !ok {
			if emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("unknown struct type '%s'", e.TypeName))
			}
			return nil
		}
		var extra []string
		hasEll := false
		provided := map[string]bool{}
		for _, f := range e.Fields {
			if emitErrors && provided[f.Name] {
				c.addErr(path, f.Value.GetSpan(), fmt.Sprintf("duplicate field '%s'", f.Name))
			}
			provided[f.Name] = true
			fv := c.inferExpr(f.Value, env, path, emitErrors)
			exp, exists := ti.Fields[f.Name]
			if !exists {
				if emitErrors {
					c.addErr(path, f.Value.GetSpan(), fmt.Sprintf("type '%s' has no field '%s'", e.TypeName, f.Name))
				}
				continue
			}
			if fv != nil {
				hasEll = hasEll || fv.HasEllipsis
				if emitErrors {
					for _, axis := range exp.Axes {
						if !containsStr(fv.Axes, axis) {
							c.addErr(path, f.Value.GetSpan(), fmt.Sprintf("field '%s' requires index '%s'", f.Name, axis))
						}
					}
					if (c.an.Types[exp.Elem] != nil || c.an.Numeric[exp.Elem] != "" || c.an.Types[fv.Elem] != nil) && fv.Elem != exp.Elem {
						c.addErr(path, f.Value.GetSpan(), fmt.Sprintf("field '%s' of '%s' expects '%s', got '%s'", f.Name, e.TypeName, exp.Elem, fv.Elem))
					}
				}
				eset := strSet(exp.Axes)
				for _, ax := range fv.Axes {
					if !eset[ax] {
						extra = append(extra, ax)
					}
				}
			}
		}
		if emitErrors {
			var missing []string
			for _, fn := range ti.FieldOrder {
				if !provided[fn] {
					missing = append(missing, fn)
				}
			}
			if len(missing) > 0 {
				c.addErr(path, e.Span, fmt.Sprintf("struct '%s' missing field(s): %s", e.TypeName, strings.Join(missing, ", ")))
			}
		}
		return &Shape{Axes: dedup(extra), Elem: e.TypeName, HasEllipsis: hasEll}
	case *syntax.CallExpr:
		return c.inferCall(e, env, path, emitErrors)
	}
	return nil
}

func (c *checker) inferCall(e *syntax.CallExpr, env map[string]*Shape, path string, emitErrors bool) *Shape {
	if gc, ok := e.Callee.(*syntax.CallExpr); ok && isGradCall(gc) {
		return c.inferGradApply(e, gc, env, path, emitErrors)
	}

	var inDims []syntax.DimArg
	var namedDims []syntax.NamedDim
	var outDims []syntax.DimArg
	hasArrow := false
	callee := e.Callee
	if db, ok := callee.(*syntax.DimBind); ok {
		if e.Positional && emitErrors {
			c.addErr(path, e.Span, "cannot combine positional '@' call with named index binding '{...}'")
		}
		inDims = db.InDims
		namedDims = append([]syntax.NamedDim{}, db.NamedDims...)
		outDims = db.OutDims
		hasArrow = db.HasArrow
		callee = db.Callee
	}
	cn, ok := callee.(*syntax.Name)
	if !ok {
		return nil
	}
	fname := cn.ID
	if fname == "grad" || fname == "value_and_grad" {
		return nil
	}

	// Explicit linearization of an ordered axis tuple: `ravel(s)` or `ravel(z, h, w)`.
	if fname == "ravel" {
		if len(e.Args) == 1 {
			if nm, ok := e.Args[0].(*syntax.Name); ok {
				if !c.curPackDims[nm.ID] && emitErrors {
					c.addErr(path, e.Span, fmt.Sprintf("'ravel(%s)' expects an ordered index tuple (declared '[(%s) ...]') or multiple indices", nm.ID, nm.ID))
				}
				return &Shape{Axes: []string{nm.ID}, Elem: "int"}
			}
		}
		if len(e.Args) > 1 {
			var axes []string
			for _, a := range e.Args {
				if nm, ok := a.(*syntax.Name); ok {
					axes = append(axes, nm.ID)
				} else if emitErrors {
					c.addErr(path, a.GetSpan(), "ravel(...) arguments must be index names")
				}
			}
			return &Shape{Axes: dedup(axes), Elem: "int"}
		}
		if emitErrors {
			c.addErr(path, e.Span, "ravel(...) expects an index tuple or index names")
		}
		return &Shape{Elem: "int"}
	}

	argShapes := make([]*Shape, len(e.Args))
	for i, a := range e.Args {
		argShapes[i] = c.inferExpr(a, env, path, emitErrors)
	}

	// Compile-time function parameter call (`f{p=v}(xb, w)` inside `blocked(f(x[p], w), ...)`).
	if fsh, ok := env[fname]; ok && fsh != nil && fsh.Elem == "__fn_param" {
		if len(argShapes) > 0 && argShapes[0] != nil {
			return &Shape{Axes: append([]string{}, argShapes[0].Axes...), Elem: argShapes[0].Elem, HasEllipsis: argShapes[0].HasEllipsis}
		}
		return &Shape{Elem: "float", HasEllipsis: true}
	}

	if BuiltinScalarFns[fname] {
		var axes []string
		elem := "float"
		hasEll := false
		for _, sh := range argShapes {
			if sh != nil {
				axes = append(axes, sh.Axes...)
				hasEll = hasEll || sh.HasEllipsis
				if fname == "stopgrad" {
					elem = sh.Elem
				}
			}
		}
		return &Shape{Axes: dedup(axes), Elem: elem, HasEllipsis: hasEll}
	}

	if BuiltinReduceFns[fname] && c.an.Funcs[fname] == nil {
		if len(argShapes) == 0 || argShapes[0] == nil {
			return &Shape{Elem: "float"}
		}
		base := argShapes[0]
		if emitErrors {
			c.checkRecordOp(fname, base.Elem, "", path, e.Span)
		}
		if len(inDims) > 0 {
			var red []string
			for _, d := range inDims {
				red = append(red, d.Expand()...)
			}
			rset := strSet(red)
			var rem []string
			for _, a := range base.Axes {
				if !rset[a] {
					rem = append(rem, a)
				}
			}
			return c.reduction(red, &Shape{Axes: rem, Elem: base.Elem, HasEllipsis: base.HasEllipsis}, emitErrors)
		}
		return &Shape{Elem: base.Elem, HasEllipsis: base.HasEllipsis}
	}

	var finfo *FuncInfo
	if _, isAl := c.an.FuncAliases[fname]; isAl {
		fn, alIn, alNamed, alOut, alArrow := c.resolveAlias(fname)
		if fn != nil {
			finfo = fn
			if len(inDims) == 0 && len(namedDims) == 0 {
				inDims = alIn
			}
			namedDims = append(append([]syntax.NamedDim{}, alNamed...), namedDims...)
			if !hasArrow && alArrow {
				outDims = alOut
				hasArrow = true
			}
		}
	}
	if finfo == nil {
		finfo = c.an.Funcs[fname]
	}
	if finfo == nil {
		if emitErrors {
			c.addErr(path, cn.Span, fmt.Sprintf("unknown function '%s'", fname))
		}
		return nil
	}

	if len(e.Args) != len(finfo.Node.Params) {
		if emitErrors {
			c.addErr(path, e.Span, fmt.Sprintf("'%s' expects %d arg(s), got %d", fname, len(finfo.Node.Params), len(e.Args)))
		}
		return finfo.ReturnShape
	}

	dimMap := map[string][]string{}
	for _, local := range finfo.InDims {
		dimMap[local] = []string{local}
	}
	if len(inDims) > 0 {
		if len(inDims) != len(finfo.InDims) && len(namedDims) == 0 && emitErrors {
			c.addErr(path, e.Span, fmt.Sprintf("'%s' expects %d index arg(s) (%s), got %d",
				fname, len(finfo.InDims), strings.Join(finfo.InDims, " "), len(inDims)))
		}
		for i := 0; i < len(finfo.InDims) && i < len(inDims); i++ {
			dimMap[finfo.InDims[i]] = inDims[i].Expand()
		}
	}
	for _, nd := range namedDims {
		if !containsStr(finfo.InDims, nd.Slot) {
			if emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("'%s' has no index slot '%s' (available: %s)", fname, nd.Slot, strings.Join(finfo.InDims, " ")))
			}
			continue
		}
		dimMap[nd.Slot] = nd.Arg.Expand()
	}

	if slices.ContainsFunc(argShapes, hasAnonymous) {
		explicit := map[string]bool{}
		for i, slot := range finfo.InDims {
			if i < len(inDims) {
				explicit[slot] = true
			}
		}
		for _, nd := range namedDims {
			explicit[nd.Slot] = true
		}
		if !c.bindSlices(e, finfo, argShapes, dimMap, explicit, path, emitErrors) {
			return nil
		}
	}

	if emitErrors {
		for local, wantDom := range finfo.ParamDomains {
			if mapped := dimMap[local]; len(mapped) == 1 {
				gotDom := c.domainOf(mapped[0], path)
				if gotDom != "" && gotDom != wantDom {
					c.addErr(path, e.Span, fmt.Sprintf("call to '%s': index '%s' has domain '%s', expected '%s'", fname, mapped[0], gotDom, wantDom))
				}
			}
		}
	}

	var extraAxes []string
	for i, param := range finfo.Node.Params {
		ps := finfo.ParamShapes[i]
		ash := argShapes[i]
		if ash == nil {
			continue
		}
		if emitErrors {
			if (c.an.Types[ps.Elem] != nil || c.an.Numeric[ps.Elem] != "") && ash.Elem != ps.Elem {
				c.addErr(path, e.Span, fmt.Sprintf("call to '%s': argument for '%s' has type '%s', expected '%s'", fname, param.Name, ash.Elem, ps.Elem))
			} else if _, argRec := c.an.Types[ash.Elem]; argRec && PrimitiveTypes[ps.Elem] && (param.TypeExpr != nil || param.Shape != nil) {
				c.addErr(path, e.Span, fmt.Sprintf("call to '%s': argument for '%s' has type '%s', expected '%s'", fname, param.Name, ash.Elem, ps.Elem))
			} else if ixAx, ok := IxTarget(ps.Elem); ok {
				if mapped := dimMap[ixAx]; len(mapped) == 1 {
					c.checkIx(mapped[0], ash.Elem, path, e.Span)
					wantDom := c.domainOf(mapped[0], path)
					gotDom := c.elemDomain(ash.Elem, path)
					if wantDom != "" && gotDom != "" && wantDom != gotDom {
						c.addErr(path, e.Span, fmt.Sprintf("call to '%s': argument for '%s' has domain '%s', expected '%s'", fname, param.Name, gotDom, wantDom))
					}
				}
			} else if wantDom := c.elemDomain(ps.Elem, path); wantDom != "" {
				gotDom := c.elemDomain(ash.Elem, path)
				if gotDom != "" && gotDom != wantDom {
					c.addErr(path, e.Span, fmt.Sprintf("call to '%s': argument for '%s' has domain '%s', expected '%s'", fname, param.Name, gotDom, wantDom))
				}
			}
		}
		var expected []string
		for _, a := range ps.Axes {
			if mapped, ok := dimMap[a]; ok {
				expected = append(expected, mapped...)
			} else {
				expected = append(expected, a)
			}
		}
		if emitErrors {
			c.checkDistinct(expected, path, e.Span, "argument '"+param.Name+"'")
		}
		eset := strSet(expected)
		for _, a := range expected {
			if !containsStr(ash.Axes, a) && emitErrors {
				c.addErr(path, e.Span, fmt.Sprintf("call to '%s': argument for '%s' ([%s]) lacks expected index '%s'",
					fname, param.Name, strings.Join(ash.Axes, " "), a))
				break
			}
		}
		var extras []string
		for _, a := range ash.Axes {
			if !eset[a] {
				extras = append(extras, a)
			}
		}
		extraAxes = append(extraAxes, extras...)
		free := slices.DeleteFunc(extras, func(a string) bool { return c.bound[a] })
		if len(free) > 0 && !ps.HasEllipsis && emitErrors {
			c.addErr(path, e.Span, fmt.Sprintf("call to '%s': argument for '%s' has extra index/indices [%s], but '%s' does not opt in to broadcasting with '...'",
				fname, param.Name, strings.Join(free, " "), param.Name))
		}
	}

	callHasEll := false
	for _, ash := range argShapes {
		if ash != nil && ash.HasEllipsis {
			callHasEll = true
		}
	}
	if emitErrors {
		dimMap["..."] = dedup(extraAxes)
		if callHasEll {
			dimMap["..."] = append(dimMap["..."], "...")
		}
		c.reductionCalls = append(c.reductionCalls, reductionCall{c.currentFunc, finfo, dimMap, c.parents, path, e})
	}
	ret := finfo.ReturnShape
	if ret == nil {
		return &Shape{Axes: dedup(extraAxes), Elem: "float", HasEllipsis: callHasEll}
	}
	if len(ret.SubShapes) > 0 {
		subs := make([]*Shape, len(ret.SubShapes))
		parts := make([]string, len(ret.SubShapes))
		for i, sub := range ret.SubShapes {
			var subOut []string
			for _, a := range sub.Axes {
				if mapped, ok := dimMap[a]; ok {
					subOut = append(subOut, mapped...)
				} else {
					subOut = append(subOut, a)
				}
			}
			if emitErrors {
				c.checkDistinct(append(dedup(extraAxes), subOut...), path, e.Span, "result of '"+fname+"'")
			}
			subs[i] = &Shape{Axes: dedup(append(append([]string{}, extraAxes...), subOut...)), Elem: sub.Elem, HasEllipsis: callHasEll}
			parts[i] = subs[i].Format()
		}
		return &Shape{Axes: dedup(extraAxes), Elem: "(" + strings.Join(parts, ", ") + ")", SubShapes: subs, HasEllipsis: callHasEll}
	}

	var outAxes []string
	if hasArrow {
		if len(outDims) > len(ret.Axes) && emitErrors {
			c.addErr(path, e.Span, fmt.Sprintf("'%s' returns %d index/indices (%s), got %d after '->'",
				fname, len(ret.Axes), strings.Join(ret.Axes, " "), len(outDims)))
		}
		for i, a := range ret.Axes {
			if i < len(outDims) {
				names := outDims[i].Expand()
				if emitErrors && finfo.PackDims[a] && len(names) != len(dimMap[a]) {
					c.addErr(path, e.Span, fmt.Sprintf("ordered tuple '%s' needs %d output names", a, len(dimMap[a])))
				}
				outAxes = append(outAxes, names...)
			} else if mapped, ok := dimMap[a]; ok {
				outAxes = append(outAxes, mapped...)
			} else {
				outAxes = append(outAxes, a)
			}
		}
	} else {
		for _, a := range ret.Axes {
			if mapped, ok := dimMap[a]; ok {
				outAxes = append(outAxes, mapped...)
			} else {
				outAxes = append(outAxes, a)
			}
		}
	}

	for i, axis := range ret.Axes {
		targets, ok := dimMap[axis]
		if !ok {
			targets = []string{axis}
		}
		if hasArrow && i < len(outDims) {
			targets = outDims[i].Expand()
		}
		if len(finfo.resizedFrom[axis]) == 0 {
			for j, source := range dimMap[axis] {
				if j < len(targets) && source != targets[j] {
					for _, origin := range c.extents.derived[source] {
						c.recordExtent(e, targets[j], origin, path, emitErrors)
					}
				}
			}
		}
		for _, origin := range finfo.resizedFrom[axis] {
			sources := dimMap[origin]
			for j, target := range targets {
				if len(sources) == len(targets) {
					c.recordExtent(e, target, sources[j], path, emitErrors)
				} else {
					for _, source := range sources {
						c.recordExtent(e, target, source, path, emitErrors)
					}
				}
			}
		}
	}

	retElem := ret.Elem
	// The element references an input extent, independently of the result axes.
	if target, ok := IxTarget(retElem); ok && len(dimMap[target]) == 1 {
		retElem = "&" + dimMap[target][0]
	}
	if retElem == "float" && finfo.Node.ReturnType == nil && len(finfo.Node.Params) > 0 &&
		finfo.Node.Params[0].TypeExpr == nil && finfo.Node.Params[0].Shape == nil &&
		len(argShapes) > 0 && argShapes[0] != nil {
		if _, isRec := c.an.Types[argShapes[0].Elem]; isRec {
			retElem = argShapes[0].Elem
		}
	}

	if emitErrors {
		c.checkDistinct(append(dedup(extraAxes), outAxes...), path, e.Span, "result of '"+fname+"'")
	}
	return &Shape{Axes: dedup(append(append([]string{}, extraAxes...), outAxes...)), Elem: retElem, HasEllipsis: callHasEll}
}

func isGradCall(gc *syntax.CallExpr) bool {
	c := gc.Callee
	if db, ok := c.(*syntax.DimBind); ok {
		c = db.Callee
	}
	nm, ok := c.(*syntax.Name)
	return ok && (nm.ID == "grad" || nm.ID == "value_and_grad")
}

func (c *checker) inferGradApply(e, gc *syntax.CallExpr, env map[string]*Shape, path string, emitErrors bool) *Shape {
	if len(gc.Args) == 0 {
		return nil
	}
	tn, ok := gc.Args[0].(*syntax.Name)
	if !ok {
		return nil
	}
	tinfo := c.an.Funcs[tn.ID]
	if tinfo == nil {
		if emitErrors {
			c.addErr(path, tn.Span, fmt.Sprintf("grad target '%s' is not a known function", tn.ID))
		}
		return nil
	}
	op, wrt := gc.Callee, 0
	if db, ok := op.(*syntax.DimBind); ok {
		op = db.Callee
		if len(db.InDims) > 0 {
			wrt = slices.IndexFunc(tinfo.Node.Params, func(p *syntax.Param) bool { return p.Name == db.InDims[0].Name })
			if wrt < 0 {
				if emitErrors {
					c.addErr(path, db.Span, fmt.Sprintf("'%s' has no parameter '%s'", tn.ID, db.InDims[0].Name))
				}
				return nil
			}
		}
	}
	mode := op.(*syntax.Name).ID
	if ret := tinfo.ReturnShape; emitErrors && ret != nil && (len(ret.Axes) > 0 || len(ret.SubShapes) > 0 || c.an.Types[ret.Elem] != nil) {
		c.addErr(path, e.Span, mode+" requires a scalar loss")
	}
	// The arguments follow the rules for calling the loss. Extra indices map the whole gradient.
	call := *e
	call.Callee = tn
	loss := c.inferCall(&call, env, path, emitErrors)
	if loss == nil || wrt >= len(e.Args) {
		return nil
	}
	arg := c.inferExpr(e.Args[wrt], env, path, false)
	if arg == nil {
		return nil
	}
	grad := *arg
	grad.Axes = dedup(append(append([]string{}, loss.Axes...), arg.Axes...))
	grad.HasEllipsis = loss.HasEllipsis || arg.HasEllipsis
	if mode == "grad" {
		return &grad
	}
	pair := tupleShapeOf([]*Shape{loss, &grad})
	pair.Axes = loss.Axes
	return pair
}

// ---- Helpers ----

// A fieldwise operation must preserve every declared leaf type.
func (c *checker) checkRecordOp(op, left, right, path string, sp syntax.Span) {
	record, scalar := left, right
	if c.an.Types[record] == nil {
		record, scalar = right, left
	}
	if c.an.Types[record] == nil {
		return
	}
	seen := map[string]bool{}
	var check func(string, string) bool
	check = func(elem, field string) bool {
		if ti := c.an.Types[elem]; ti != nil {
			if seen[elem] {
				return true
			}
			seen[elem] = true
			for _, name := range ti.FieldOrder {
				if !check(ti.Fields[name].Elem, field+"."+name) {
					return false
				}
			}
			return true
		}
		other := scalar
		if other == "" || other == record {
			other = elem
		}
		base, arg := c.an.Numeric[elem], c.an.Numeric[other]
		mismatch := elem != other && base != "" && arg != ""
		if base == "" {
			base = elem
		}
		if arg == "" {
			arg = other
		}
		widen := base == "int" && (arg == "float" || op == "/" || op == "mean" || op == "lse" || op == "var")
		mask := arg == "bool" && (op == "+" || op == "-" || op == "*")
		numeric := (base == "float" || base == "int") && (arg == "float" || arg == "int" || mask)
		if numeric && op != "not" && !mismatch && !widen {
			return true
		}
		a, b := elem, other
		if left != record {
			a, b = b, a
		}
		operands := a + " " + op + " " + b
		if right == "" {
			operands = op + " " + elem
		}
		c.addErr(path, sp, fmt.Sprintf("cannot apply '%s' to %s: field %s requires %s to return %s", op, record, field, operands, elem))
		return false
	}
	check(record, record)
}

func (c *checker) operatorElem(op string, left, right *Shape, path string, sp syntax.Span, report bool) string {
	if report && c.an.Types[left.Elem] != nil && c.an.Types[right.Elem] != nil && left.Elem != right.Elem {
		c.addErr(path, sp, fmt.Sprintf("incompatible record types '%s' and '%s'", left.Elem, right.Elem))
	} else if report && op != "" {
		c.checkRecordOp(op, left.Elem, right.Elem, path, sp)
	}
	return c.combineElem(left.Elem, right.Elem)
}

func (c *checker) combineElem(a, b string) string {
	if _, ok := c.an.Types[a]; ok {
		return a
	}
	if _, ok := c.an.Types[b]; ok {
		return b
	}
	if a == "float" || b == "float" {
		return "float"
	}
	if a == "int" || b == "int" {
		return "int"
	}
	return a
}

func (c *checker) sizeOfAxis(ax, path string) (int, bool) {
	if v, ok := c.curLocalSizes[ax]; ok {
		return v, true
	}
	if fsizes := c.an.DomainSizesByFile[path]; fsizes != nil {
		if v, ok := fsizes[ax]; ok {
			return v, true
		}
	}
	return 0, false
}

// IxTarget parses a bounded-index element type `&a` and returns `"a", true`.
func IxTarget(elem string) (string, bool) {
	if strings.HasPrefix(elem, "&") && len(elem) > 1 {
		return elem[1:], true
	}
	return "", false
}

func (c *checker) domainOf(ax, path string) string {
	if anonymous(ax) {
		ax, _, _ = strings.Cut(ax[1:], "@")
	}
	if d, ok := c.curLocalDomains[ax]; ok && d != "" {
		return d
	}
	if fdoms := c.an.DomainsByFile[path]; fdoms != nil {
		if d, ok := fdoms[ax]; ok && d != "" {
			return d
		}
	}
	return ""
}

func (c *checker) elemDomain(elem, path string) string {
	if ixAx, ok := IxTarget(elem); ok {
		return c.domainOf(ixAx, path)
	}
	if len(elem) > 0 && elem[0] >= 'A' && elem[0] <= 'Z' && !PrimitiveTypes[elem] {
		if _, isStruct := c.an.Types[elem]; !isStruct {
			return elem
		}
	}
	return ""
}

func collectInlineDomains(spec *syntax.AxisSpec) map[string]string {
	if spec == nil {
		return nil
	}
	out := map[string]string{}
	for _, it := range spec.FlatItems() {
		if it.Kind == "ident" && it.Name != "" && it.Domain != nil {
			if nm, ok := it.Domain.(*syntax.Name); ok {
				out[it.Name] = nm.ID
			}
		}
	}
	return out
}

func collectPackDims(spec *syntax.AxisSpec) []string {
	if spec == nil {
		return nil
	}
	var out []string
	for _, it := range spec.FlatItems() {
		if it.Kind == "tuple" && len(it.Items) == 1 && it.Items[0].Kind == "ident" && it.Items[0].Name != "" {
			out = append(out, it.Items[0].Name)
		}
	}
	return out
}

func expandAxisItems(spec *syntax.AxisSpec) ([]string, bool) {
	if spec == nil {
		return nil, false
	}
	var axes []string
	hasEll := false
	for _, it := range spec.FlatItems() {
		switch it.Kind {
		case "ellipsis":
			hasEll = true
		case "ident", "number":
			if it.Name != "" {
				axes = append(axes, it.Name)
			}
		case "tuple":
			for _, sub := range it.Items {
				if sub.Name != "" {
					axes = append(axes, sub.Name)
				}
			}
		}
	}
	return dedup(axes), hasEll
}

func elemStr(ty *syntax.TypeExpr) string {
	if len(ty.Tuple) == 0 {
		return ty.Elem
	}
	parts := make([]string, len(ty.Tuple))
	for i, sub := range ty.Tuple {
		parts[i] = elemStr(sub)
	}
	return "(" + strings.Join(parts, ", ") + ")"
}

func typeToShape(ty *syntax.TypeExpr) (*Shape, bool) {
	if ty.Shape == nil && len(ty.Tuple) > 0 {
		subs := make([]*Shape, len(ty.Tuple))
		parts := make([]string, len(ty.Tuple))
		anyEll := false
		for i, sub := range ty.Tuple {
			sh, ell := typeToShape(sub)
			subs[i] = sh
			parts[i] = sh.Format()
			anyEll = anyEll || ell
		}
		return &Shape{Elem: "(" + strings.Join(parts, ", ") + ")", SubShapes: subs, HasEllipsis: anyEll}, anyEll
	}
	axes, hasEll := expandAxisItems(ty.Shape)
	return &Shape{Axes: axes, Elem: elemStr(ty), HasEllipsis: hasEll}, hasEll
}

func lhsName(e syntax.Expr) string {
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

func lhsNames(e syntax.Expr) []string {
	if tup, ok := e.(*syntax.TupleExpr); ok {
		var out []string
		for _, it := range tup.Items {
			out = append(out, lhsNames(it)...)
		}
		return out
	}
	if n := lhsName(e); n != "" {
		return []string{n}
	}
	return nil
}

func lhsAxes(e syntax.Expr) []string {
	ix, ok := e.(*syntax.IndexExpr)
	if !ok {
		return nil
	}
	var out []string
	for _, it := range ix.Items {
		if it.Target != nil {
			out = append(out, it.Target.Expand()...)
		} else if nm, ok := it.Expr.(*syntax.Name); ok {
			out = append(out, nm.ID)
		}
	}
	return dedup(out)
}

func evalIntLit(e syntax.Expr) (int, bool) {
	switch v := e.(type) {
	case *syntax.Num:
		if isDigits(v.Text) {
			n, err := strconv.Atoi(v.Text)
			return n, err == nil
		}
	case *syntax.Unary:
		if v.Op == "-" {
			if n, ok := evalIntLit(v.Operand); ok {
				return -n, true
			}
		}
	}
	return 0, false
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func (c *checker) checkDistinct(axes []string, path string, span syntax.Span, context string) {
	seen := map[string]bool{}
	for _, axis := range axes {
		if seen[axis] {
			c.addErr(path, span, fmt.Sprintf("%s would merge independent indices named '%s'", context, axis))
			return
		}
		seen[axis] = true
	}
}

func dedup(xs []string) []string {
	seen := make(map[string]bool, len(xs))
	out := make([]string, 0, len(xs))
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

func containsStr(xs []string, want string) bool {
	for _, x := range xs {
		if x == want {
			return true
		}
	}
	return false
}

func indexStr(xs []string, want string) int {
	for i, x := range xs {
		if x == want {
			return i
		}
	}
	return -1
}

func evalConstDomainSize(expr syntax.Expr) (int, bool) {
	if v, ok := expr.(*syntax.Num); ok {
		if iv, err := strconv.Atoi(v.Text); err == nil {
			return iv, true
		}
	}
	return 0, false
}

func removeStr(xs []string, skip string) []string {
	out := make([]string, 0, len(xs))
	for _, x := range xs {
		if x != skip {
			out = append(out, x)
		}
	}
	return out
}

func tupleShapeOf(subs []*Shape) *Shape {
	parts := make([]string, len(subs))
	anyEll := false
	for i, s := range subs {
		if s != nil {
			parts[i] = s.Format()
			anyEll = anyEll || s.HasEllipsis
		} else {
			parts[i] = "?"
		}
	}
	return &Shape{Elem: "(" + strings.Join(parts, ", ") + ")", SubShapes: subs, HasEllipsis: anyEll}
}

func strSet(xs []string) map[string]bool {
	m := make(map[string]bool, len(xs))
	for _, x := range xs {
		m[x] = true
	}
	return m
}
