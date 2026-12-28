package compile

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"

	"tensy/graph"
	"tensy/policy"
	"tensy/precision"
	"tensy/schedule"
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
	prec      *precision.Resolver
	host      precision.Mode
	opts      Options
	inputs    []Leaf
	args      []*graph.Node
	lengths   map[string]int64 // of each index of a parameter or record in it
	binders   int
	probes    []*probe
	found     []*found          // for the probes
	first     map[string]*found // under each name
	schedule  *schedule.Resolver
	loops     []looped
	ambiguous *syntax.Error // the first probe that stands for two values
	sample    *sampler      // set when checking
	report    *Report
}

type Options struct {
	Grad       string             // also return the gradient for this parameter
	Float      string             // format of floating inputs and outputs, f32 unless f64
	Dims       map[string]int64   // length of each index name
	Shapes     map[string][]int64 // shapes of single inputs, such as "w.inc.wa"
	Static     map[string]int64   // integer arguments fixed when compiling
	Probes     []string
	Precision  *precision.Policy
	Schedule   *schedule.Schedule
	Inspection *Inspection
	Remat      bool // recompute loop steps in the backward pass
	VJP        bool // also take a gradient for each result, and return one for each parameter
	Split      bool // compile forward (with residuals) and backward as separate modules
	Short      bool // integers have 32 bits outside, as in JAX
	GPU        bool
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
	MLIR            string
	Inputs          []Leaf
	Outputs         []Leaf // results, then probes, then residuals (when Split)
	Results         int    // how many outputs are results
	UnmatchedProbes []string
	Schedule        string  // the choices made, in schedule syntax
	Summary         string  // human-readable lowering summary (ops, loops, largest intermediates, warnings)
	Backward        *Module // set when Split is true
}

// Inspection records numerical choices for the editor.
type Inspection struct {
	Bindings []Binding
	Schedule map[string]schedule.Decision
}

type Binding struct {
	Source, Name, Context string
	Line, Col             int // one-based line, zero-based column
	Mode                  precision.Mode
	StorageOnly           bool
	DType                 string
	Axes                  []string
	Dims                  []int64
}

func newCompiler(files []*syntax.File) *Compiler {
	c := &Compiler{g: graph.New(), homes: syntax.FindHomes(files), funcs: map[string]*syntax.Func{}, records: map[string]*syntax.Record{}, files: map[string]*syntax.File{},
		constants: map[string]*scope{}, lengths: map[string]int64{}, first: map[string]*found{}, schedule: (*schedule.Schedule)(nil).Resolver(), host: precision.Uniform("f32")}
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
	c.g.GPU = opts.GPU
	c.opts, c.host, c.prec, c.schedule = opts, precision.Uniform(opts.Float), opts.Precision.Resolver(), opts.Schedule.Resolver()
	for _, p := range opts.Probes {
		q, err := parseProbe(p)
		if err != nil {
			return nil, err
		}
		c.probes = append(c.probes, q)
	}
	v := c.enter(f)
	if c.ambiguous != nil {
		return nil, c.ambiguous
	}
	if err := c.prec.Check(c.homes.PathHint); err != nil {
		return nil, err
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
		for _, a := range strings.Fields(c.schedule.Layout(path, have).Value) {
			i := slices.Index(have, a)
			want, dims = append(want, x.Axes[i]), append(dims, x.Node.Dims[i])
		}
		output(path, c.order(x, want, dims))
	})
	m.Results = len(outs)
	for _, f := range c.found {
		f.v.paths(f.name, output)
	}
	for _, p := range c.probes {
		if !p.matched {
			m.UnmatchedProbes = append(m.UnmatchedProbes, p.raw)
			continue
		}
		for axis := range p.at {
			if !p.picked[axis] {
				return nil, fmt.Errorf("probe %s: there is no index '%s' to pick from", p.raw, axis)
			}
		}
	}
	if opts.Split {
		outs = c.splitPull(m, outs)
	} else if opts.VJP {
		c.pull(outs[:m.Results], m.Outputs[:m.Results], output)
	}
	m.Inputs = c.inputs
	if err := c.schedule.Check(c.homes.PathHint); err != nil {
		return nil, err
	}
	m.decisions(c)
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

// pull adds a gradient for each floating result to the inputs, and one for each floating parameter to the outputs.
func (c *Compiler) pull(outs []*graph.Node, leaves []Leaf, output func(string, *Val)) {
	params, args := slices.Clone(c.inputs), slices.Clone(c.args)
	var from, seeds, wrt []*graph.Node
	for i, n := range outs {
		if graph.Float(n.DT) {
			seed := c.g.Arg(len(c.args), n.Dims, n.DT)
			leaf := leaves[i]
			leaf.Path = "ct." + leaf.Path
			c.args, c.inputs = append(c.args, seed), append(c.inputs, leaf)
			from, seeds = append(from, n), append(seeds, seed)
		}
	}
	for _, a := range args {
		if graph.Float(a.DT) {
			wrt = append(wrt, a)
		}
	}
	grads := c.g.VJP(from, seeds, wrt)
	for i, a := range args {
		if !graph.Float(a.DT) {
			continue
		}
		g := grads[slices.Index(wrt, a)]
		if g == nil {
			g = c.g.Fill(0, a.Dims, a.DT)
		}
		output("grad."+params[i].Path, &Val{Node: g, Axes: params[i].Axes})
	}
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
	if f.ID != "" {
		s.path, s.calls = []string{f.ID}, []syntax.Name{f.Name}
	}
	if s.trail = c.follow(); s.trail != nil {
		c.report.Uses[c.homes.Key(f.Name)] = s.trail.uses
	}
	for k, v := range file.vars {
		s.vars[k] = v
	}
	for k, n := range file.sizes {
		s.sizes[k] = n
	}
	s.mode = c.prec.At(s.path, c.host)
	for _, p := range f.Params {
		saved := s.mode
		s.mode = c.prec.At(append(s.path, p.ID), saved)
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

// looped is a loop of the program and the schedule rule for its backward pass.
type looped struct {
	path string
	line int
	body *graph.Block
}

func (m *Module) decisions(c *Compiler) {
	out, info := &schedule.Schedule{}, map[string]schedule.Decision{}
	for _, l := range m.Outputs[:m.Results] {
		if len(l.Axes) == 0 {
			continue
		}
		out.Add(l.Path, "layout", l.Axes...)
		d := schedule.Decision{Value: strings.Join(l.Axes, " ")}
		if rule := c.schedule.Layout(l.Path, l.Axes); rule.Value == d.Value {
			d = rule
		}
		info[l.Path+" layout"] = d
	}
	for _, l := range c.loops {
		d := schedule.Decision{Value: "save", Line: l.line}
		if l.body.Remat {
			d.Value = "recompute"
		}
		if _, listed := info[l.path+" loop"]; l.body.Back && !listed {
			out.Add(l.path, d.Value)
			info[l.path+" loop"] = d
		}
	}
	m.Schedule = out.Format()
	if c.opts.Inspection != nil {
		c.opts.Inspection.Schedule = info
	}
}

// probe asks for a value inside the program, such as "attn/z" or "**/softmax/ex[b=0]".
type probe struct {
	raw     string
	path    []string
	at      map[string]pick
	matched bool
	picked  map[string]bool // the indices of `at` that some value has
}

// pick selects entries of an index, either one as in i=-1 or a slice as in i=::10.
// They are from, from+by, and so on.
type pick struct {
	text            string // after i=
	one             bool
	from, by, count int64
}

// found is a value that a probe returns.
type found struct {
	*probe
	name  string
	whole *Val
	v     *Val            // what is left after picking positions
	rest  map[string]pick // for the loops around the value
	steps pick            // for the innermost of them
	pos   syntax.Pos
	calls []syntax.Name // that led to it
}

func parseProbe(raw string) (*probe, error) {
	p := &probe{raw: raw, at: map[string]pick{}, picked: map[string]bool{}}
	path, picks, sliced := strings.Cut(strings.TrimSpace(raw), "[")
	if sliced {
		picks, ok := strings.CutSuffix(picks, "]")
		if !ok {
			return nil, fmt.Errorf("probe %q lacks a closing ]", raw)
		}
		for _, part := range strings.FieldsFunc(picks, func(r rune) bool { return r == ',' || r == ' ' }) {
			name, text, _ := strings.Cut(part, "=")
			if _, ok := parsePick(text, 1); !ok {
				return nil, fmt.Errorf("probe %q: write a position as i=0 or a slice as i=::10, not %q", raw, part)
			}
			p.at[name] = pick{text: text}
		}
	}
	for _, part := range strings.Split(path, "/") {
		if part = strings.TrimSpace(part); part != "" {
			p.path = append(p.path, part)
		}
	}
	if len(p.path) == 0 {
		return nil, errors.New("a probe needs a path such as f/x")
	}
	return p, nil
}

// parsePick reads a position or a slice as Python does, for an index of this length.
// Negative numbers count from the end.
func parsePick(text string, size int64) (p pick, ok bool) {
	parts := strings.Split(text, ":")
	at := []int64{0, size, 1}
	for i, part := range parts {
		if part == "" && len(parts) > 1 {
			continue
		}
		n, err := strconv.ParseInt(part, 10, 64)
		if err != nil || i > 2 || i == 2 && n < 1 {
			return p, false
		}
		if n < 0 {
			n += size
		}
		at[i] = n
	}
	if len(parts) == 1 {
		return pick{text, true, at[0], 1, 1}, true
	}
	from, to := max(at[0], 0), min(at[1], size)
	return pick{text, false, from, at[2], max(0, (to-from+at[2]-1)/at[2])}, true
}

// take finds the entries that a probe asks for along an index of this length.
func (p *found) take(axis string, size int64) pick {
	x, _ := parsePick(p.at[axis].text, size)
	if x.one && (x.from < 0 || x.from >= size) || size > 0 && x.count == 0 {
		panic(&syntax.Error{Pos: p.pos, Msg: fmt.Sprintf("probe %s: %s=%s is outside 0 to %d", p.raw, axis, x.text, size-1)})
	}
	delete(p.rest, axis)
	p.picked[axis] = true
	return x
}

// probe keeps a value that a probe asks for. The loops around it add their steps later.
func (s *scope) probe(path []string, at syntax.Pos, v *Val) {
	if len(s.calls) == 0 {
		return
	}
	for _, p := range s.probes {
		if !policy.MatchSegments(p.path, path) {
			continue
		}
		p.matched = true
		f := &found{p, "probe:" + strings.Join(path, "/"), v, v, maps.Clone(p.at), pick{}, at, s.calls}
		var picks []string
		axes := slices.Sorted(maps.Keys(p.at))
		for _, axis := range axes {
			picks = append(picks, axis+"="+p.at[axis].text)
		}
		if len(picks) > 0 {
			f.name += "[" + strings.Join(picks, ",") + "]"
		}
		if old := s.first[f.name]; old != nil {
			if s.ambiguous == nil && !slices.Equal(old.whole.nodes(), v.nodes()) {
				s.ambiguous = f.twice(old, strings.Join(path, "/"))
			}
			continue
		}
		s.first[f.name] = f
		for _, axis := range axes {
			f.v = f.v.each(func(x *Val) *Val {
				i := slices.IndexFunc(x.Axes, func(a string) bool { return plain(a) == axis })
				if i < 0 {
					return x
				}
				at := f.take(axis, x.Node.Dims[i])
				if at.one {
					return &Val{Node: s.g.At(x.Node, i, s.g.Int(at.from)), Axes: slices.Delete(slices.Clone(x.Axes), i, i+1)}
				}
				from, to, by := make([]int64, len(x.Axes)), slices.Clone(x.Node.Dims), slices.Repeat([]int64{1}, len(x.Axes))
				from[i], to[i], by[i] = at.from, at.from+at.count*at.by-at.by+1, at.by
				return &Val{Node: s.g.Slice(x.Node, from, to, by), Axes: x.Axes, Index: x.Index}
			})
		}
		s.found = append(s.found, f)
	}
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
