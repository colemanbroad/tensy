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
	host      plan.Mode
	opts      Options
	inputs    []Leaf
	args      []*graph.Node
	lengths   map[string]int64 // of each index of a parameter or record in it
	binders   int
	probes    map[int]*probe    // the log settings by their place in the plan
	found     []*found          // for the probes
	first     map[string]*found // under each name
	loops     []looped
	unlogged  *syntax.Error // the first value that cannot be logged as asked
	sample    *sampler      // set when checking
	report    *Report
}

type Options struct {
	Grad       string             // also return the gradient for this parameter
	Float      string             // format of floating inputs and outputs, f32 unless f64
	Dims       map[string]int64   // length of each index name
	Shapes     map[string][]int64 // shapes of single inputs, such as "w.inc.wa"
	Static     map[string]int64   // integer arguments fixed when compiling
	Plan       plan.Plan
	Inspection *Inspection
	Split      bool // also make a module that turns a gradient for each result into one for each parameter
	Short      bool // integers have 32 bits outside, as in JAX
	GPU        bool
	CuDNN      bool // write attention in 16 bits as calls of functions, which cuDNN has a faster version of
}

// Leaf describes one array going in or out of a compiled function.
type Leaf struct {
	Path  string
	Axes  []string
	Dims  []int64
	DType string
	Index string `json:",omitempty"` // i for positions of type &i
}

type Module struct {
	MLIR     string
	Inputs   []Leaf
	Outputs  []Leaf    // results, then probes, then what the backward module needs
	Results  int       // how many outputs are results
	Plan     plan.Plan // the layouts and loops that the compiler chose
	Summary  string    // counts of operations, loops and the largest values
	Backward *Module   // set when Split is true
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
		constants: map[string]*scope{}, lengths: map[string]int64{}, first: map[string]*found{}, plan: plan.Plan(nil).Resolver(), host: plan.Uniform("f32")}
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
	s := &scope{Compiler: c, vars: map[string]*Val{}, given: map[string]syntax.Pos{}, sizes: map[string]int64{}, inner: map[string][]int64{}, coords: map[string]*coord{}, mode: c.host}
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
	if c.unlogged != nil {
		return nil, c.unlogged
	}
	for path := range opts.Shapes {
		if !slices.ContainsFunc(c.inputs, func(l Leaf) bool { return l.Path == path }) {
			return nil, fmt.Errorf("%s has no input '%s'", name, path)
		}
	}
	m = &Module{}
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
	})
	m.Results = len(outs)
	for _, f := range c.found {
		f.v.paths(f.name, output)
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
	m.MLIR = c.g.Module(c.args, outs)
	return m, nil
}

// splitPull builds the backward pass as a separate module and appends any saved
// forward intermediates ("res.0", …) to the forward outputs.
func (c *Compiler) splitPull(m *Module, fwdOuts []*graph.Node) []*graph.Node {
	cut := c.g.Mark()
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
	cast := map[*graph.Node]string{}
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
			outNode = c.g.Convert(r, "i32")
			cast[r] = "i32"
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
	bwd.MLIR = c.g.ModuleWithCasts(bwdArgs, bwdOuts, cast)
	m.Backward = bwd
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
	s := &scope{Compiler: c, fn: f, vars: map[string]*Val{}, given: map[string]syntax.Pos{}, sizes: map[string]int64{}, inner: map[string][]int64{},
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
	for k, n := range file.sizes {
		s.sizes[k] = n
	}
	s.mode = c.plan.Mode(s.path, c.host)
	s.visit(s.path, "function", f.Pos)
	for _, p := range f.Params {
		saved := s.mode
		s.mode = c.plan.Mode(append(s.path, p.ID), saved)
		s.bindParam(p, s.input(p))
		s.mode = saved
	}
	// An index that only the result or a type &i has gets its length from the caller.
	var open []string
	for _, p := range f.Params {
		if i, ok := strings.CutPrefix(typeElem(p.Type), "&"); ok {
			open = append(open, i)
		}
	}
	if f.Result != nil {
		for _, slot := range f.Result.Slots {
			open = append(open, slot.Name)
		}
	}
	for _, i := range open {
		if n := s.length(f.Pos, "", "", i); n >= 0 && s.sizes[i] == 0 && s.groups[i] == nil {
			s.inner[i] = []int64{n}
		}
	}
	v := s.result(f, s.block(f.Body))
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
	return s.leaf(p.ID, "", t, nil, nil, 0)
}

// leaf builds the tensors of a type. home is the record holding it, and depth how many records enclose it.
func (s *scope) leaf(path, home string, t *syntax.Type, axes []string, dims []int64, depth int) *Val {
	dots := strings.Repeat(".", depth)
	for _, slot := range t.Slots {
		if slot.Many && s.sample != nil {
			// A parameter index (i) must work for several indices.
			s.groups[slot.Name] = nil
			for k := range 2 {
				a := fmt.Sprintf("%s|%d", slot.Name, k)
				s.groups[slot.Name] = append(s.groups[slot.Name], a)
				axes, dims = append(axes, a), append(dims, s.sample.length(a))
			}
			continue
		}
		axes = append(axes, dots+slot.Name)
		dims = append(dims, s.length(t.Pos, path, home, slot.Name))
	}
	if t.Rest && s.sample != nil {
		axes, dims = append(axes, "…extra"), append(dims, s.sample.length("…extra"))
	}
	if r := s.typeOf(t); r != nil {
		out := &Val{Rec: r}
		for _, f := range r.Fields {
			out.Keys = append(out.Keys, f.ID)
			out.Items = append(out.Items, s.leaf(path+"."+f.ID, path, f.Type, axes, dims, depth+1))
		}
		return out
	}
	if want, ok := s.opts.Shapes[path]; ok {
		if len(want) != len(axes) {
			s.fail(t.Pos, "%s has %d indices, but the shape given for it has %d", path, len(axes), len(want))
		}
		dims = want
		for i, a := range axes {
			key := plain(a)
			if home := s.home(path, a); home != "" {
				key = home + "/" + key
			}
			if n, ok := s.lengths[key]; ok && n != dims[i] {
				s.fail(t.Pos, "index '%s' of %s has length %d, but it has length %d elsewhere in the same record", plain(a), path, dims[i], n)
			}
			s.lengths[key] = dims[i]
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
		leaf.DType, leaf.Index, v.Index = "i64", t.Elem[1:], dots+t.Elem[1:]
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

// home is the path of the record that an axis belongs to.
func (s *scope) home(path, axis string) string {
	depth := len(axis) - len(strings.TrimLeft(axis, "."))
	parts := strings.Split(path, ".")
	return strings.Join(parts[:depth], ".")
}

// length finds how long an index of a parameter is, or -1 when nothing says so.
// A top-level |j| = 3 applies to every type written in that file.
func (s *scope) length(at syntax.Pos, path, home, name string) int64 {
	key := name
	if home != "" {
		key = home + "/" + name
	}
	fixed, ok := s.file(at.File).sizes[name]
	switch {
	case ok:
		if s.sample != nil && home == "" {
			s.sample.equal(named("|"+name+"|"), number(fixed), true)
		}
		return fixed
	case s.sample != nil:
		return s.sample.length(key)
	}
	if n, ok := s.lengths[key]; ok {
		return n
	}
	if n, ok := s.opts.Dims[name]; ok {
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

// found is a value that a probe returns.
type found struct {
	*probe
	name  string
	whole *Val
	v     *Val                 // what is left after picking entries and measuring
	rest  map[string]plan.Pick // for the loops around the value
	steps plan.Pick            // for the innermost of them
	pos   syntax.Pos
	calls []syntax.Name // that led to it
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
	return x
}

func (s *scope) refuse(err *syntax.Error) {
	if s.unlogged == nil {
		s.unlogged = err
	}
}

// probe keeps a value that the plan logs. The loops around it add their steps later.
func (s *scope) probe(path []string, at syntax.Pos, v *Val) {
	if len(s.calls) == 0 || s.probes == nil {
		return // in a constant, or in a function that measures another value
	}
	for _, i := range s.plan.Logs(path) {
		p := s.probes[i]
		name := "probe:" + strings.Join(path, "/")
		if p.by != nil {
			name += "/" + p.by.ID
		}
		var picks []string
		axes := slices.Sorted(maps.Keys(p.Pick))
		for _, axis := range axes {
			picks = append(picks, axis+"="+p.Pick[axis].Text)
		}
		if len(picks) > 0 {
			name += "[" + strings.Join(picks, ",") + "]"
		}
		f := &found{p, name, v, v, maps.Clone(p.Pick), plan.Pick{}, at, s.calls}
		if old := s.first[name]; old != nil {
			if !slices.Equal(old.whole.nodes(), v.nodes()) {
				s.refuse(f.twice(old, strings.Join(path, "/")))
			}
			continue
		}
		s.first[name] = f
		for _, axis := range axes {
			f.v = f.v.each(func(x *Val) *Val {
				i := slices.IndexFunc(x.Axes, func(a string) bool { return plain(a) == axis })
				if i < 0 {
					return x
				}
				at := s.entries(f, axis, x.Node.Dims[i])
				if at.One {
					return &Val{Node: s.g.At(x.Node, i, s.g.Int(at.From)), Axes: slices.Delete(slices.Clone(x.Axes), i, i+1)}
				}
				from, to, by := make([]int64, len(x.Axes)), slices.Clone(x.Node.Dims), slices.Repeat([]int64{1}, len(x.Axes))
				from[i], to[i], by[i] = at.From, at.From+at.Count*at.By-at.By+1, at.By
				return &Val{Node: s.g.Slice(x.Node, from, to, by), Axes: x.Axes, Index: x.Index}
			})
		}
		if p.by != nil {
			f.v = s.measured(f, path)
		}
		s.found = append(s.found, f)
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
