package compile

import (
	"fmt"
	"slices"
	"strings"

	"tensy/syntax"
)

// Interface is what a host such as Python has to know about the functions and types of a file.
type Interface struct {
	Functions []Signature
	Types     []Fields
}

type Signature struct {
	Name, Doc, Text string
	Inputs, Results []Array
	Order           string // the results as the signature should declare them, if a host could mix up their axes
}

type Fields struct {
	Name, Doc string
	Fields    []Array
}

// Array is an input, a result or a field, with a path such as w.k or out_1.
type Array struct {
	Path    string
	Indices []Axis
	Type    string // float, int, bool, &i for positions along i, or random for the seed of random numbers
	Within  string // the input and the index that say how many positions there are, such as table.word, or ""
}

type Axis struct {
	Name, Tag, Meaning string
	Length             int64 // or 0 if it depends on the call
	inside             bool  // a record
}

// Interface describes some of the files that the report is about.
func (r *Report) Interface(files []*syntax.File) Interface {
	out := Interface{Functions: []Signature{}, Types: []Fields{}}
	for _, f := range files {
		for _, fn := range f.Funcs {
			if x := r.signatures[r.Homes.Key(fn.Name)]; x != nil {
				x.Text = r.Called(fn)
				out.Functions = append(out.Functions, *x)
			}
		}
		for _, rec := range f.Records {
			out.Types = append(out.Types, r.fields(rec))
		}
	}
	return out
}

// Order is how the signature of a function should declare its results, or "" if nobody can mix up their axes.
func (r *Report) Order(f *syntax.Func) string {
	if x := r.signatures[r.Homes.Key(f.Name)]; x != nil {
		return x.Order
	}
	return ""
}

// note keeps what one evaluation with made-up lengths says about a function. Lengths that differ from an earlier one depend on the call.
func (r *Report) note(c *Compiler, f *syntax.Func, v *Val) {
	x := &Signature{Name: f.ID, Doc: f.Doc, Inputs: []Array{}}
	for i, p := range f.Params {
		x.Inputs = append(x.Inputs, c.describe(p.ID, c.arguments[i], f.File)...)
	}
	for _, l := range c.inputs {
		if l.Count > 0 {
			at := slices.IndexFunc(x.Inputs, func(y Array) bool { return y.Path == l.Path })
			x.Inputs[at].Within = within(x.Inputs, c.sample.find(l.Count))
		}
	}
	if c.seed != nil {
		x.Inputs = append(x.Inputs, Array{Path: "seed", Indices: []Axis{}, Type: "random"})
	}
	x.Results = c.describe("out", v, f.File)
	several := func(x *Val) bool {
		return len(names(slices.DeleteFunc(slices.Clone(x.Axes), func(a string) bool { return hidden(a) || strings.HasPrefix(a, "…") }))) > 1
	}
	if len(f.Results) == 0 && slices.ContainsFunc(v.leaves(), several) {
		x.Order = "→ " + strings.ReplaceAll(returns(v, f.File), "]float", "]")
	}
	key := r.Homes.Key(f.Name)
	if old := r.signatures[key]; old != nil {
		vary(x.Inputs, old.Inputs)
		vary(x.Results, old.Results)
	}
	r.signatures[key] = x
}

// vary clears the lengths that differ between two descriptions of the same arrays.
func vary(now, before []Array) {
	for i := range now {
		for j := range now[i].Indices {
			if now[i].Indices[j].Length != before[i].Indices[j].Length {
				now[i].Indices[j].Length = 0
			}
		}
	}
}

// settle clears the lengths of results that only happened to be equal, as those of min(x.i, 256) for two large x.i.
func (x *Signature) settle(laws []*formula) {
	for _, y := range x.Results {
		for i := range y.Indices {
			at := &y.Indices[i]
			if !at.inside && !slices.ContainsFunc(laws, func(l *formula) bool {
				return l.op == "=" && l.parts[0].name == "out."+at.Name && l.parts[1].isNumber()
			}) {
				at.Length = 0
			}
		}
	}
}

// within finds the input and its index with this made-up length, which no other has.
func within(inputs []Array, length int64) string {
	for _, x := range inputs {
		for _, i := range x.Indices {
			if i.Length == length {
				return x.Path + "." + i.Name
			}
		}
	}
	return ""
}

// describe lists the arrays of a value. files are the one that names it, and those of the records around it.
func (c *Compiler) describe(path string, v *Val, files ...string) (out []Array) {
	for i, x := range v.Items {
		if v.Rec == nil {
			out = append(out, c.describe(fmt.Sprintf("%s_%d", path, i), x, files...)...)
		} else {
			out = append(out, c.describe(path+"."+v.Keys[i], x, append(slices.Clone(files), v.Rec.File)...)...)
		}
	}
	if v.Node == nil {
		return out
	}
	x := Array{Path: path, Indices: []Axis{}, Type: v.elem(files[0])}
	for i, a := range v.Axes {
		b1 := strings.HasPrefix(a, "…")                               // a host passes no extra indices
		b2 := strings.Contains(a, "|") && !strings.HasSuffix(a, "|0") // and one for (i)
		if b1 || b2 {
			continue
		}
		depth := min(len(a)-len(strings.TrimLeft(a, ".")), len(files)-1)
		index, _ := c.files[files[depth]].Index(plain(a))
		x.Indices = append(x.Indices, Axis{plain(a), index.Tag.ID, index.Doc, v.Node.Dims[i], hidden(a)})
	}
	return []Array{x}
}

// fields describes a type. Two sets of made-up lengths tell which ones the type gives itself.
func (r *Report) fields(rec *syntax.Record) Fields {
	out := Fields{Name: rec.ID, Doc: rec.Doc}
	for _, t := range []*sampler{newSampler(nil), newSampler(newSampler(nil))} {
		c := newCompiler(r.files)
		c.sample = t
		before := out.Fields
		v := (&scope{Compiler: c, groups: map[string][]string{}}).leaf("", &syntax.Type{Pos: rec.Pos, Elem: rec.ID}, nil, nil, nil, 0)
		if out.Fields = c.describe("", v, rec.File); before != nil {
			vary(out.Fields, before)
		}
	}
	for i := range out.Fields {
		out.Fields[i].Path = out.Fields[i].Path[1:]
	}
	return out
}
