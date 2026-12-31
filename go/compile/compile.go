package compile

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"tensy/graph"
	"tensy/plan"
	"tensy/syntax"
)

// Compiler holds what all functions of one compilation share.
type Compiler struct {
	g         *graph.Graph
	homes     syntax.Homes
	funcs     map[string]*syntax.Func
	records   map[string]*syntax.Record // by Key, as funcs
	files     map[string]*syntax.File
	constants map[string]*scope
	plan      *plan.Resolver
	entry     string // the function being compiled
	module    *Module
	host      plan.Mode
	opts      Options
	inputs    []Leaf
	args      []*graph.Node
	lengths   map[string]int64 // of the indices around the records of a parameter
	binders   int
	probes    map[int]*probe    // the log settings by their place in the plan
	found     []*found          // for the probes
	first     map[string]*found // under each name
	loops     []looped
	wraps     map[string]bool // paths of calls whose integers lose bits on purpose
	enclosing []string        // active fold/scan loop axes when checking
	unlogged  *syntax.Error   // the first value that cannot be logged as asked
	sample    *sampler        // set when checking
	report    *Report
	seed      *graph.Node             // of the random numbers drawn without one, or nil
	random    map[*syntax.Func]bool   // which functions draw such numbers
	drawn     map[string][]syntax.Pos // the calls that lead to each draw, by its path
}

type Options struct {
	Grad       string             // also return the gradient for this parameter
	Float      string             // format of floating inputs and outputs, f32 unless f64
	Dims       map[string]int64   // length of an index in all inputs, or in one as in x.p
	Shapes     map[string][]int64 // shapes of single inputs, such as "w.inc.wa"
	Static     map[string]int64   // integer arguments fixed when compiling
	Plan       plan.Plan
	Inspection *Inspection
	Split      bool // also make a module that turns a gradient for each result into one for each parameter
	Short      bool // integers have 32 bits outside, as in JAX
	Plot       bool // also return the values that plots take as coordinates
	GPU        bool
	CuDNN      bool // write attention in 16 bits as calls of functions, which cuDNN has a faster version of
}

// Leaf describes one array going in or out of a compiled function.
type Leaf struct {
	Path  string
	Axes  []string
	Dims  []int64
	DType string
	Index string              `json:",omitempty"` // i for positions of type &i
	View  map[string]string   `json:",omitempty"` // visual role -> original index name, from plan plot
	Ticks map[string][2]int64 `json:",omitempty"` // axis -> [start, step] when sliced by a plan pick
	Coord map[string]string   `json:",omitempty"` // axis -> path of the output that says where its entries lie, before slicing
}

type Module struct {
	MLIR     string
	Inputs   []Leaf
	Outputs  []Leaf    // results, then probes, then coordinates for plots, then what the backward module needs
	Results  int       // how many outputs are results
	Plan     plan.Plan // the layouts and loops that the compiler chose
	Summary  string    // counts of operations, loops and the largest values
	Backward *Module   // set when Split is true
	Fused    bool      // the plan wants attention to run as one call of cuDNN
	Check    *Failures // of what an output behind all others says
}

// Failures explains a vector that tells which value went wrong first: the place of a message, counted from 1,
// and the steps that its %d stand for. It starts with 0 if all is well.
type Failures struct {
	Leaf
	Messages []string
}

// Failure is what such a vector says, or nil if all is well.
func (c *Failures) Failure(code []float64) error {
	if code[0] == 0 {
		return nil
	}
	text := c.Messages[int(code[0])-1]
	var steps []any
	for _, x := range code[1:][:strings.Count(text, "%d")] {
		steps = append(steps, int(x))
	}
	return fmt.Errorf(text, steps...)
}

// Inspection records numerical choices for the editor.
type Inspection struct{ Bindings []Binding }

type Binding struct {
	Source, Name, Context string
	Line, Col             int // one-based line, zero-based column
	Mode                  plan.Mode
	StorageOnly           bool
	DType                 string
	Axes                  []string
	Dims                  []int64
}

func newCompiler(files []*syntax.File) *Compiler {
	c := &Compiler{g: graph.New(), homes: syntax.FindHomes(files), funcs: map[string]*syntax.Func{}, records: map[string]*syntax.Record{}, files: map[string]*syntax.File{},
		constants: map[string]*scope{}, lengths: map[string]int64{}, first: map[string]*found{}, wraps: map[string]bool{}, random: map[*syntax.Func]bool{}, drawn: map[string][]syntax.Pos{}, plan: plan.Plan(nil).Resolver(), host: plan.Uniform("f32")}
	for _, f := range files {
		c.files[f.Path] = f
		for _, fn := range f.Funcs {
			c.funcs[c.homes.Key(fn.Name)] = fn
		}
		for _, r := range f.Records {
			c.records[c.homes.Key(r.Name)] = r
		}
	}
	return c
}

// file evaluates the constants of a source file once.
func (c *Compiler) file(path string) *scope {
	if s := c.constants[path]; s != nil {
		return s
	}
	s := &scope{Compiler: c, vars: map[string]*Val{}, given: map[string]syntax.Pos{}, coords: map[string]*coord{}, mode: c.host}
	c.constants[path] = s
	for _, st := range c.files[path].Consts {
		s.statement(st)
	}
	return s
}

// caught turns a panic with a source error into a plain error.
func caught(err *error) {
	switch r := recover().(type) {
	case nil:
	case *syntax.Error:
		*err = r
	default:
		panic(r)
	}
}

// Compile lowers one function to a StableHLO module.
func Compile(files []*syntax.File, name string, opts Options) (m *Module, err error) {
	defer caught(&err)
	c := newCompiler(files)
	for _, f := range files {
		if len(f.Errors) > 0 {
			return nil, f.Errors[0]
		}
	}
	if err := c.declare(files); len(err) > 0 {
		return nil, err[0]
	}
	f, err := syntax.Find(files, name)
	if err != nil {
		return nil, err
	}
	c.entry = f.ID
	if opts.Grad != "" {
		f = differentiated(f, opts.Grad)
	}
	if opts.Float == "" {
		opts.Float = "f32"
	}
	if opts.Float != "f32" && opts.Float != "f64" {
		return nil, fmt.Errorf("inputs can be f32 or f64, not %q", opts.Float)
	}
	c.g.GPU, c.g.CuDNN = opts.GPU, opts.CuDNN
	c.opts, c.host, c.plan, c.probes = opts, plan.Uniform(opts.Float), opts.Plan.Resolver(), map[int]*probe{}
	for i, rule := range opts.Plan {
		if rule.Key == "log" {
			by, err := measure(files, rule)
			if err != nil {
				return nil, err
			}
			c.probes[i] = &probe{rule, by, map[string]bool{}}
		}
	}
	v := c.enter(f)
	c.g.Loc = c.entry // of what brings the results into their formats
	if c.unlogged != nil {
		return nil, c.unlogged
	}
	for path := range opts.Shapes {
		if !slices.ContainsFunc(c.inputs, func(l Leaf) bool { return l.Path == path }) {
			return nil, fmt.Errorf("%s has no input '%s'", name, path)
		}
	}
	m = &Module{}
	c.module = m
	var outs []*graph.Node
	output := func(path string, x *Val) {
		if graph.Float(x.Node.DT) {
			x = &Val{Node: c.g.Convert(x.Node, opts.Float), Axes: x.Axes}
		} else if opts.Short && x.Node.DT == "i64" {
			x = &Val{Node: c.g.Convert(x.Node, "i32"), Axes: x.Axes}
		}
		leaf := Leaf{Path: path, Dims: x.Node.Dims, DType: x.Node.DT}
		for _, a := range x.Axes {
			leaf.Axes = append(leaf.Axes, plain(a))
		}
		outs = append(outs, x.Node)
		m.Outputs = append(m.Outputs, leaf)
	}
	var plotErr *syntax.Error
	var sources []source
	for _, f := range c.found {
		if f.probe == nil {
			sources = append(sources, source{strings.Split(strings.TrimPrefix(f.name, "coord:"), "/"), f.axis, f})
		}
	}
	read := map[string]*Val{} // the coordinates that plots need
	attachView := func(leaf *Leaf, rule plan.Rule, label string, whole map[string]int64) {
		view, from, err := viewed(rule, label, leaf.Axes, leaf.Dims, sources)
		if opts.Plot && len(from) > 0 {
			leaf.Coord = map[string]string{}
		}
		for axis, x := range from {
			n, picked := whole[axis]
			if !picked {
				n = leaf.Dims[slices.Index(leaf.Axes, axis)]
			}
			if y := x.f.v.Node; err == nil && y != nil && y.Dims[0] != n {
				err = rule.Fail("'%s' has %d entries along '%s', but '%s' has %d", strings.Join(x.path, "/"), y.Dims[0], axis, label, n)
			}
			if opts.Plot {
				leaf.Coord[axis], read[x.f.name] = x.f.name, x.f.v
			}
		}
		if leaf.View = view; plotErr == nil {
			plotErr = err
		}
	}
	var usual []string
	if opts.Grad == "" {
		usual = c.declared(f)
	}
	c.tidy(v, usual, 0).paths("out", func(path string, x *Val) {
		var have, want []string
		var dims []int64
		for _, a := range x.Axes {
			have = append(have, plain(a))
		}
		for _, a := range c.plan.Layout(path, have) {
			i := slices.Index(have, a)
			want, dims = append(want, x.Axes[i]), append(dims, x.Node.Dims[i])
		}
		output(path, c.order(x, want, dims))
		if rule, ok := c.plan.Plot(path); ok {
			attachView(&m.Outputs[len(m.Outputs)-1], rule, path, nil)
		}
	})
	m.Results = len(outs)
	for _, f := range c.found {
		if f.probe == nil {
			continue
		}
		start := len(m.Outputs)
		f.v.paths(f.name, output)
		for i := start; i < len(m.Outputs); i++ {
			if len(f.ticks) > 0 {
				m.Outputs[i].Ticks = maps.Clone(f.ticks)
			}
			if f.viewRule.View != nil {
				attachView(&m.Outputs[i], f.viewRule, strings.TrimPrefix(m.Outputs[i].Path, "probe:"), f.sizes)
			}
		}
	}
	if plotErr != nil {
		return nil, plotErr
	}
	for _, name := range slices.Sorted(maps.Keys(read)) {
		output(name, read[name])
	}
	for _, a := range c.g.Attentions(outs) {
		rule, ok := c.plan.Fused(strings.Split(a.Path, "/"))
		if ok && a.Why != "" {
			return nil, rule.Fail("'%s' is not one call of cuDNN: %s", a.Path, a.Why)
		}
		m.Fused = m.Fused || ok
	}
	if unused := c.plan.Unused(c.homes.PathHint); len(unused) > 0 {
		return nil, unused[0]
	}
	for _, p := range c.probes {
		for axis := range p.Pick {
			if !p.picked[axis] {
				return nil, p.Fail("there is no index '%s' to pick from", axis)
			}
		}
	}
	if opts.Split {
		outs = c.splitPull(m, outs)
	}
	m.Inputs = c.inputs
	m.Plan = c.choices(m.Outputs[:m.Results])
	var loopInfos []graph.LoopInfo
	for _, l := range c.loops {
		loopInfos = append(loopInfos, graph.LoopInfo{Path: l.path, Body: l.body})
	}
	m.Summary = c.g.Summarize(outs, loopInfos).Format()
	outs = c.watch(m, c.args, outs)
	m.MLIR = c.g.Module(c.args, outs)
	return m, nil
}

// watch adds an output that tells which value goes wrong first, where the plan wants to know.
func (c *Compiler) watch(m *Module, args, outs []*graph.Node) []*graph.Node {
	if !c.plan.Checks {
		return outs
	}
	inputs := map[*graph.Node]string{} // the forward pass has checked what it hands to the backward one
	for i, a := range args {
		path := m.Inputs[i].Path
		param, _, _ := strings.Cut(path, ".")
		if result, ok := strings.CutPrefix(path, "ct."); ok && c.plan.Check([]string{c.entry}) {
			inputs[a] = "the gradient given for " + result
		} else if inputs[a] = ""; m == c.module && c.plan.Check([]string{c.entry, param}) {
			inputs[a] = "the input " + path
		}
	}
	code, messages := c.g.Watch(inputs, outs, func(path string) bool {
		steps := strings.Split(strings.TrimPrefix(path, "grad/"), "/")
		for i := range steps {
			if c.wraps[strings.Join(steps[:i+1], "/")] {
				return false
			}
		}
		return c.plan.Check(steps)
	})
	if code == nil {
		return outs
	}
	if c.opts.Short {
		code = c.g.Convert(code, "i32")
	}
	m.Check = &Failures{Leaf{Path: "check", Dims: code.Dims, DType: code.DT}, messages}
	return append(outs, code)
}

// splitPull builds the backward pass as a separate module and appends any saved
// forward intermediates ("res.0", …) to the forward outputs.
func (c *Compiler) splitPull(m *Module, fwdOuts []*graph.Node) []*graph.Node {
	cut := c.g.Mark()
	c.g.Loc = "grad/" + c.entry
	origInputs, origArgs := slices.Clone(c.inputs), slices.Clone(c.args)
	results, resLeaves := fwdOuts[:m.Results], m.Outputs[:m.Results]
	var from, seeds, wrt []*graph.Node
	seedLeaves := map[*graph.Node]Leaf{}
	for i, n := range results {
		if graph.Float(n.DT) {
			seed := c.g.Arg(len(origArgs)+len(seeds), n.Dims, n.DT)
			leaf := resLeaves[i]
			leaf.Path = "ct." + leaf.Path
			from, seeds = append(from, n), append(seeds, seed)
			seedLeaves[seed] = leaf
		}
	}
	for _, a := range origArgs {
		if graph.Float(a.DT) {
			wrt = append(wrt, a)
		}
	}
	grads := c.g.VJP(from, seeds, wrt)
	bwd := &Module{}
	var bwdOuts []*graph.Node
	for i, a := range origArgs {
		if !graph.Float(a.DT) {
			continue
		}
		g := grads[slices.Index(wrt, a)]
		if g == nil {
			g = c.g.Fill(0, a.Dims, a.DT)
		}
		g = c.g.Convert(g, c.opts.Float)
		bwdOuts = append(bwdOuts, g)
		bwd.Outputs = append(bwd.Outputs, Leaf{Path: "grad." + origInputs[i].Path, Axes: origInputs[i].Axes, Dims: g.Dims, DType: g.DT})
	}
	bwd.Results = len(bwdOuts)

	usedOrig, usedOuts, extra, usedSeeds := c.g.Residuals(cut, origArgs, fwdOuts, seeds, bwdOuts)
	origByNode := map[*graph.Node]Leaf{}
	for i, a := range origArgs {
		origByNode[a] = origInputs[i]
	}
	outByNode := map[*graph.Node]Leaf{}
	for i, n := range fwdOuts {
		if _, exists := outByNode[n]; !exists {
			outByNode[n] = m.Outputs[i]
		}
	}
	var bwdArgs []*graph.Node
	halves := map[*graph.Node]bool{}
	for _, a := range usedOrig {
		bwdArgs = append(bwdArgs, a)
		bwd.Inputs = append(bwd.Inputs, origByNode[a])
	}
	for _, n := range usedOuts {
		bwdArgs = append(bwdArgs, n)
		bwd.Inputs = append(bwd.Inputs, outByNode[n])
	}
	for i, r := range extra {
		path := fmt.Sprintf("res.%d", i)
		outNode := r
		if c.opts.Short && r.DT == "i64" {
			outNode, halves[r] = c.g.Halves(r), true // a seed needs all of its bits
		}
		leaf := Leaf{Path: path, Dims: outNode.Dims, DType: outNode.DT}
		fwdOuts = append(fwdOuts, outNode)
		m.Outputs = append(m.Outputs, leaf)
		bwdArgs = append(bwdArgs, r)
		bwd.Inputs = append(bwd.Inputs, leaf)
	}
	for _, s := range usedSeeds {
		bwdArgs = append(bwdArgs, s)
		bwd.Inputs = append(bwd.Inputs, seedLeaves[s])
	}
	m.Backward = bwd
	bwdOuts = c.watch(bwd, bwdArgs, bwdOuts)
	bwd.MLIR = c.g.ModuleFromHalves(bwdArgs, bwdOuts, halves)
	return fwdOuts
}

// differentiated wraps f in a function that returns its value and gradient.
func differentiated(f *syntax.Func, wrt string) *syntax.Func {
	call := &syntax.Call{Pos: f.Pos, Fn: f.Name, Grad: "value_and_grad", Wrt: syntax.Name{Pos: f.Pos, ID: wrt}}
	for i := range f.Params {
		call.Args = append(call.Args, &f.Params[i].Name)
	}
	return &syntax.Func{Name: syntax.Name{Pos: f.Pos}, Params: f.Params, Body: &syntax.Block{Result: call}}
}

// enter evaluates the function being compiled or checked.
func (c *Compiler) enter(f *syntax.Func) *Val {
	file := c.file(f.File)
	s := &scope{Compiler: c, fn: f, vars: map[string]*Val{}, given: map[string]syntax.Pos{},
		groups: map[string][]string{}, coords: map[string]*coord{}}
	prevLoc := c.g.Loc
	if f.ID != "" {
		s.path, s.calls = []string{f.ID}, []syntax.Name{f.Name}
		c.g.Loc = f.ID
	}
	defer func() { c.g.Loc = prevLoc }()
	if s.trail = c.follow(); s.trail != nil {
		c.report.Uses[c.homes.Key(f.Name)] = s.trail.uses
	}
	for k, v := range file.vars {
		s.vars[k] = v
	}
	s.mode = c.plan.Mode(s.path, c.host)
	s.visit(s.path, "function", f.Pos)
	for _, p := range f.Params {
		saved := s.mode
		s.mode = c.plan.Mode(append(s.path, p.ID), saved)
		s.bindParam(p, s.input(p))
		s.mode = saved
	}
	for _, p := range f.Params {
		if i, ok := strings.CutPrefix(typeElem(p.Type), "&"); ok {
			v := *s.vars[p.ID]
			v.Index.n = s.along(p.Type, i, f, s.params(f)) // which all parameters together say
			s.vars[p.ID] = &v
		}
	}
	if c.draws(f) {
		for _, p := range f.Params {
			if p.ID == "seed" {
				s.fail(p.Pos, "%s draws random numbers, so it takes a seed besides its parameters. Give this one another name", f.ID)
			}
		}
		c.seed = s.leaf("seed", &syntax.Type{Pos: f.Pos, Elem: "int"}, nil, nil, nil, 0).Node
	}
	for _, v := range s.params(f) {
		for _, a := range v.outer() {
			if strings.HasPrefix(a, "…") {
				s.within = append(s.within, under{name: plain(a), axis: a, n: v.dim(a)})
			}
		}
	}
	v := s.finish()
	s.record(f.Name, v, false)
	return v
}

// paths visits every tensor of a value with a name such as out.w.k or out_1.
func (v *Val) paths(at string, visit func(string, *Val)) {
	if v.Node != nil {
		visit(at, v)
		return
	}
	for i, x := range v.Items {
		if v.Rec != nil {
			x.paths(at+"."+v.Keys[i], visit)
		} else {
			x.paths(fmt.Sprintf("%s_%d", at, i), visit)
		}
	}
}

// input makes the value of a parameter of the compiled function.
func (s *scope) input(p syntax.Param) *Val {
	t := p.Type
	if t == nil {
		t = &syntax.Type{Pos: p.Pos}
	}
	if n, ok := s.opts.Static[p.ID]; ok && !t.Shaped && (t.Elem == "int" || p.Type == nil) {
		return &Val{Node: s.g.Int(n)}
	}
	if s.sample != nil && !t.Shaped && t.Elem == "int" {
		return &Val{Node: s.g.Int(s.sample.integer(p.ID)), from: named(p.ID)}
	}
	return s.leaf(p.ID, t, nil, nil, nil, 0)
}

// leaf builds the tensors of a type. The axes of the records around it come first, and each has a key such as w.bl.l.
func (s *scope) leaf(path string, t *syntax.Type, axes, keys []string, dims []int64, depth int) *Val {
	dots := strings.Repeat(".", depth)
	for _, slot := range t.Slots {
		if slot.Many && s.sample != nil {
			// A parameter index (i) must work for several indices.
			s.groups[slot.Name] = nil
			for k := range 2 {
				a := fmt.Sprintf("%s|%d", slot.Name, k)
				s.groups[slot.Name] = append(s.groups[slot.Name], a)
				axes, keys, dims = append(axes, a), append(keys, ""), append(dims, s.sample.length(path+"."+a))
			}
			continue
		}
		key := path + "." + slot.Name
		axes, keys, dims = append(axes, dots+slot.Name), append(keys, key), append(dims, s.length(key, slot))
	}
	if t.Rest && s.sample != nil {
		axes, keys, dims = append(axes, "…extra"), append(keys, ""), append(dims, s.sample.length("…"+path))
	}
	if r := s.typeOf(t); r != nil {
		out := &Val{Rec: r}
		for _, f := range r.Fields {
			out.Keys = append(out.Keys, f.ID)
			out.Items = append(out.Items, s.leaf(path+"."+f.ID, f.Type, slices.Clone(axes), slices.Clone(keys), slices.Clone(dims), depth+1))
		}
		return out
	}
	if want, ok := s.opts.Shapes[path]; ok {
		if len(want) != len(axes) {
			s.fail(t.Pos, "%s has %d indices, but the shape given for it has %d", path, len(axes), len(want))
		}
		for _, slot := range t.Slots {
			if i := slices.Index(axes, dots+slot.Name); slot.Size != nil && want[i] != dims[i] {
				s.fail(t.Pos, "index '%s' of %s has length %d, but its type says %d", slot.Name, path, want[i], dims[i])
			}
		}
		dims = want
		for i, a := range axes {
			if n, ok := s.lengths[keys[i]]; ok && n != dims[i] {
				s.fail(t.Pos, "index '%s' of %s has length %d, but it has length %d elsewhere in the same record", plain(a), path, dims[i], n)
			}
			s.lengths[keys[i]] = dims[i]
		}
	}
	for i, n := range dims {
		if n < 0 {
			s.fail(t.Pos, "index '%s' of %s needs a length. Give it with --dims %s=… or --shapes %s=…", plain(axes[i]), path, plain(axes[i]), path)
		}
	}
	v := &Val{Axes: slices.Clone(axes)}
	leaf := Leaf{Path: path, Dims: slices.Clone(dims), DType: s.host.Storage}
	for _, a := range axes {
		leaf.Axes = append(leaf.Axes, plain(a))
	}
	switch {
	case t.Elem == "bool":
		leaf.DType = "i1"
	case t.Elem == "int":
		leaf.DType = "i64"
	case strings.HasPrefix(t.Elem, "&"):
		leaf.DType, leaf.Index, v.Index.name = "i64", t.Elem[1:], dots+t.Elem[1:]
	}
	want := leaf.DType
	if want == "i64" && s.opts.Short {
		leaf.DType = "i32"
	}
	arg := s.g.Arg(len(s.args), leaf.Dims, leaf.DType)
	s.args, v.Node = append(s.args, arg), s.g.Convert(arg, want)
	s.inputs = append(s.inputs, leaf)
	return v
}

// length finds how long an index of a parameter is, or -1 when nothing says so.
func (s *scope) length(key string, slot syntax.Slot) int64 {
	n, given := s.opts.Dims[key]
	if !given {
		n, given = s.opts.Dims[slot.Name]
	}
	switch {
	case slot.Size != nil:
		size := s.file(slot.Size.At().File).whole(slot.Size, slot.Name)
		if given && n != size {
			s.fail(slot.Size.At(), "index '%s' of %s has length %d, but its type says %d", slot.Name, strings.TrimSuffix(key, "."+slot.Name), n, size)
		}
		return size
	case s.sample != nil:
		return s.sample.length(key)
	case given:
		return n
	}
	return -1
}

// ---- decisions, probes and types for the editor ----

// looped is a loop of the program.
type looped struct {
	path string
	body *graph.Block
}

// choices are the layouts of the results and what each loop does for the backward pass, as a plan.
func (c *Compiler) choices(results []Leaf) (p plan.Plan) {
	add := func(path, key string, args ...string) {
		rule := plan.Rule{Path: strings.Split(path, "/"), Key: key, Args: args}
		if !slices.ContainsFunc(p, func(r plan.Rule) bool { return r.Key == key && slices.Equal(r.Path, rule.Path) }) {
			p = append(p, rule)
		}
	}
	for _, l := range results {
		if len(l.Axes) > 0 {
			add(l.Path, "layout", l.Axes...)
		}
	}
	for _, l := range c.loops {
		if l.body.Back {
			add(l.path, map[bool]string{true: "recompute", false: "save"}[l.body.Remat])
		}
	}
	return p
}

// probe is a log setting, for values inside the program.
type probe struct {
	plan.Rule
	by     *syntax.Func    // what to log of a value, or nil for all of it
	picked map[string]bool // the indices of Pick that some value has
}

// measure finds the function that a log setting names.
func measure(files []*syntax.File, rule plan.Rule) (*syntax.Func, *syntax.Error) {
	if len(rule.Args) == 0 {
		return nil, nil
	}
	f, err := syntax.Find(files, rule.Args[0])
	if err != nil {
		return nil, rule.Fail("%s", err)
	}
	if n := len(f.Params); n != 1 {
		return nil, rule.Fail("log needs a function of one argument, and %s has %d", f.ID, n)
	}
	return f, nil
}

// source is a value that a plot can take as coordinates, since it has just one index.
type source struct {
	path []string
	axis string
	f    *found // nil when checking
}

// viewed finds the index behind each role of a plot, and the values that say where the entries of an index lie.
// Every index needs a role. Without lengths, it only looks for a way to read the plot.
func viewed(rule plan.Rule, label string, axes []string, dims []int64, sources []source) (view map[string]string, from map[string]source, err *syntax.Error) {
	view, from = map[string]string{}, map[string]source{}
	roles, named := map[string]string{}, map[string]bool{} // of each index, and whether the plan names it
	for _, name := range rule.View {
		named[name] = true
	}
	for _, role := range plan.PlotRoles {
		name, ok := rule.View[role]
		if !ok {
			continue
		}
		axis, index := name, slices.Contains(axes, name)
		var fits, free []source
		for _, x := range sources {
			b1 := slices.Contains(plan.Places, role) && slices.Contains(axes, x.axis)
			if b1 && (!index || x.axis == name) && plan.Match(strings.Split(name, "/"), x.path) {
				fits = append(fits, x)
				if !named[x.axis] && roles[x.axis] == "" {
					free = append(free, x)
				}
			}
		}
		if len(free) > 0 {
			fits = free
		}
		switch exact := dims != nil; {
		case index && exact && len(fits) > 0:
			path := strings.Join(fits[0].path, "/")
			return nil, nil, rule.Fail("'%s' is an index of '%s' and also the value %s. Write %s=%s for the value, or rename one of them", name, label, path, role, path)
		case index:
		case len(fits) == 0 && len(axes) == 0:
			return nil, nil, rule.Fail("'%s' is a scalar and has no index '%s' to plot", label, name)
		case len(fits) == 0:
			return nil, nil, rule.Fail("'%s' has no index '%s' to plot (it has %s), and no value '%s' has numbers along just one of them", label, name, strings.Join(axes, ", "), name)
		case len(fits) > 1 && exact:
			one, two := strings.Join(fits[0].path, "/"), strings.Join(fits[1].path, "/")
			if one == two {
				return nil, nil, fits[1].f.twice(fits[0].f, one)
			}
			return nil, nil, rule.Fail("'%s' can be %s or %s here. Write more of its path", name, one, two)
		default:
			axis = fits[0].axis
			from[axis] = fits[0]
		}
		if other := roles[axis]; other != "" {
			return nil, nil, rule.Fail("index '%s' of '%s' cannot be both '%s' and '%s'", axis, label, other, role)
		}
		view[role], roles[axis] = axis, role
		if dims == nil {
			continue
		}
		switch n := dims[slices.Index(axes, axis)]; {
		case role == "rgb" && n != 3:
			return nil, nil, rule.Fail("plot role 'rgb' needs length 3, but '%s' has %d", axis, n)
		case role == "band" && n != 3:
			return nil, nil, rule.Fail("plot role 'band' needs length 3 (low, middle, high), but '%s' has %d", axis, n)
		case role == "xy" && n != 2:
			return nil, nil, rule.Fail("plot role 'xy' needs length 2, but '%s' has %d", axis, n)
		}
	}
	for _, axis := range axes {
		if roles[axis] == "" {
			return nil, nil, rule.Fail("index '%s' of '%s' has no role in plot. Map it or pick one entry with [%s=0]", axis, label, axis)
		}
	}
	return view, from, nil
}

// found is a value that a probe returns, or without one a value that plots may take as coordinates.
type found struct {
	*probe
	name     string
	whole    *Val
	v        *Val                 // what is left after picking entries and measuring
	rest     map[string]plan.Pick // for the loops around the value
	steps    plan.Pick            // for the innermost of them
	pos      syntax.Pos
	calls    []syntax.Name       // that led to it
	viewRule plan.Rule           // optional plot rule attached to this logged value
	ticks    map[string][2]int64 // axis -> [start, step] for non-trivial picks
	sizes    map[string]int64    // of the indices to pick from
	axis     string              // of coordinates
}

// noteTick records non-default start/step for a sliced probe axis.
func (f *found) noteTick(axis string, p plan.Pick) {
	if p.One || (p.From == 0 && p.By == 1) {
		return
	}
	if f.ticks == nil {
		f.ticks = map[string][2]int64{}
	}
	f.ticks[axis] = [2]int64{p.From, p.By}
}

// entries finds the ones that a probe asks for along an index of this length.
func (s *scope) entries(p *found, axis string, size int64) plan.Pick {
	x, _ := plan.ParsePick(p.Pick[axis].Text, size)
	if x.One && (x.From < 0 || x.From >= size) || size > 0 && x.Count == 0 {
		s.refuse(p.Fail("%s=%s is outside 0 to %d", axis, x.Text, size-1))
		x.From, x.Count = 0, 1
	}
	delete(p.rest, axis)
	p.picked[axis] = true
	if p.sizes == nil {
		p.sizes = map[string]int64{}
	}
	p.sizes[axis] = size
	return x
}

func (s *scope) refuse(err *syntax.Error) {
	if s.unlogged == nil {
		s.unlogged = err
	}
}

func pickKey(pick map[string]plan.Pick) string {
	axes := slices.Sorted(maps.Keys(pick))
	parts := make([]string, len(axes))
	for i, axis := range axes {
		parts[i] = axis + "=" + pick[axis].Text
	}
	return strings.Join(parts, ",")
}

// offer keeps a value that a plot could take as coordinates, since it has numbers along just one index or for each step of one loop.
func (s *scope) offer(path []string, at syntax.Pos, v *Val) {
	if v.Node == nil || v.Node.DT == "i1" || len(v.Axes)+len(s.enclosing) != 1 || !s.plan.Reads(path) {
		return
	}
	f := &found{name: "coord:" + strings.Join(path, "/"), whole: v, v: v, pos: at, calls: s.calls}
	if len(s.enclosing) == 0 {
		f.axis = plain(v.Axes[0])
	} else if f.axis = s.enclosing[0]; !s.opts.Plot {
		f.v = &Val{} // the loop keeps nothing for a plot that nobody draws
	}
	if old := s.first[f.name]; old == nil || !slices.Equal(old.whole.nodes(), v.nodes()) {
		s.first[f.name], s.found = f, append(s.found, f)
	}
}

// probe keeps a value that the plan logs. The loops around it add their steps later.
func (s *scope) probe(path []string, at syntax.Pos, v *Val) {
	if len(s.calls) == 0 || s.probes == nil {
		return // in a constant, or in a function that measures another value
	}
	s.offer(path, at, v)
	var logged []*found
	for _, i := range s.plan.Logs(path) {
		p := s.probes[i]
		name := "probe:" + strings.Join(path, "/")
		if p.by != nil {
			name += "/" + p.by.ID
		}
		if pk := pickKey(p.Pick); pk != "" {
			name += "[" + pk + "]"
		}
		f := &found{probe: p, name: name, whole: v, v: v, rest: maps.Clone(p.Pick), pos: at, calls: s.calls}
		if old := s.first[name]; old != nil {
			if !slices.Equal(old.whole.nodes(), v.nodes()) {
				s.refuse(f.twice(old, strings.Join(path, "/")))
			} else {
				logged = append(logged, old)
			}
			continue
		}
		s.first[name] = f
		for _, axis := range slices.Sorted(maps.Keys(p.Pick)) {
			f.v = f.v.each(func(x *Val) *Val {
				i := slices.IndexFunc(x.Axes, func(a string) bool { return plain(a) == axis })
				if i < 0 {
					return x
				}
				at := s.entries(f, axis, x.Node.Dims[i])
				if at.One {
					return &Val{Node: s.g.At(x.Node, i, s.g.Int(at.From)), Axes: slices.Delete(slices.Clone(x.Axes), i, i+1)}
				}
				f.noteTick(axis, at)
				from, to, by := make([]int64, len(x.Axes)), slices.Clone(x.Node.Dims), slices.Repeat([]int64{1}, len(x.Axes))
				from[i], to[i], by[i] = at.From, at.From+at.Count*at.By-at.By+1, at.By
				return &Val{Node: s.g.Slice(x.Node, from, to, by), Axes: x.Axes, Index: x.Index}
			})
		}
		if p.by != nil {
			f.v = s.measured(f, path)
		}
		s.found = append(s.found, f)
		logged = append(logged, f)
	}
	if len(logged) == 0 {
		return
	}
	for _, i := range s.plan.Plots(path) {
		rule := s.opts.Plan[i]
		pk := pickKey(rule.Pick)
		for _, f := range logged {
			if pk == "" || pickKey(f.Pick) == pk {
				f.viewRule = s.plan.Use(i)
			}
		}
	}
}

// measured applies a function to every array of a value, in the format of the inputs. Nothing in the function is logged itself.
func (s *scope) measured(p *found, path []string) (out *Val) {
	probes := s.probes
	defer func() {
		s.Compiler.probes = probes
		switch r := recover().(type) {
		case nil:
		case *syntax.Error:
			s.refuse(p.Fail("%s cannot measure '%s': %s", p.by.ID, strings.Join(path, "/"), r.Msg))
			out = p.v
		default:
			panic(r)
		}
	}()
	s.Compiler.probes = nil
	in := *s
	in.path, in.mode = path, s.host
	return p.v.each(func(field *Val) *Val {
		x := *field
		x.Axes = slices.Clone(x.Axes)
		for i, a := range x.Axes {
			x.Axes[i] = strings.TrimLeft(a, ".") // a record hides the indices of its fields
		}
		call := &syntax.Call{Pos: p.pos, Fn: p.by.Name, Args: []syntax.Expr{p.pos}}
		if slots := p.by.Slots(); len(slots) == 1 && slots[0].Many {
			call.In = [][]string{x.free()} // one index can stand for all of them, even for none
		}
		return in.apply(call, p.by, []*Val{&x})
	})
}

// twice explains why a path leads to two values. Mostly, one expression calls a function twice.
func (f *found) twice(old *found, path string) *syntax.Error {
	for i, call := range f.calls {
		if i < len(old.calls) && call != old.calls[i] {
			return &syntax.Error{Pos: call.Pos, Msg: fmt.Sprintf("'%s' stands for two values, since %s is also called at line %d. Name the result of one call first, as in y = %s(…)", path, call.ID, old.calls[i].Line, call.ID)}
		}
	}
	return &syntax.Error{Pos: f.pos, Msg: fmt.Sprintf("'%s' stands for two values, here and at line %d. Rename one of them", path, old.pos.Line)}
}

// record tells the editor about a binding.
func (s *scope) record(n syntax.Name, v *Val, storage bool) {
	if s.report != nil && len(s.calls) <= 1 {
		s.report.Types[n.Pos] = v.in(n.File)
	}
	if s.opts.Inspection == nil || s.fn == nil {
		return
	}
	b := Binding{Source: n.File, Name: n.ID, Context: strings.Join(s.path, "/"), Line: n.Line, Col: n.Col, Mode: s.mode, StorageOnly: storage}
	if v.Node != nil {
		b.DType, b.Axes, b.Dims = v.Node.DT, names(v.Axes), v.Node.Dims
	}
	s.opts.Inspection.Bindings = append(s.opts.Inspection.Bindings, b)
	s.fields(v, b, b.Context+"/"+b.Name)
}

// fields tells the editor about each field of a record, named by its path such as main/p.wd and placed where the type declares the field,
// so that every mention of the field shows the lengths it had.
func (s *scope) fields(v *Val, parent Binding, at string) {
	if v.Rec == nil {
		return
	}
	for i, f := range v.Rec.Fields {
		if i >= len(v.Items) || v.Items[i] == nil {
			continue
		}
		x, b := v.Items[i], parent
		b.Source, b.Name, b.Line, b.Col = f.File, f.ID, f.Line, f.Col
		b.Context = at + "." + f.ID
		b.DType, b.Axes, b.Dims = "", nil, nil
		if x.Node != nil {
			b.DType, b.Axes, b.Dims = x.Node.DT, names(x.Axes), x.Node.Dims
		}
		s.opts.Inspection.Bindings = append(s.opts.Inspection.Bindings, b)
		s.fields(x, b, b.Context)
	}
}
