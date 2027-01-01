// Package compile evaluates Tensy programs into graphs of tensor operations.
// Checking a function is the same evaluation with made-up lengths.
//
// Every axis of a value has a name. The first character tells its kind:
//
//	p     an index in scope
//	p#3   the coordinate of `for p` number 3, one entry per iteration
//	.p    an index inside a record field, hidden until the field is read
//	…p    an extra index of the caller, carried through `...`
//	i|0   one of several indices passed for a parameter index (i)
//	i|?0  the same, if the caller did not list them and so gave no order
package compile

import (
	"slices"
	"strings"

	"tensy/graph"
	"tensy/syntax"
)

// Val is a tensor (Node), a record (Rec, Keys, Items) or a tuple (Items).
type Val struct {
	Node  *graph.Node
	Axes  []string
	Index position // what the numbers are positions of, if they are any
	Rec   *syntax.Record
	Keys  []string
	Items []*Val
	guard bool     // a condition that other factors depend on
	from  *formula // how an integer follows from lengths, to show rules
}

// position is the index that numbers of type &i belong to.
type position struct {
	name string // or ""
	n    int64  // how long it is, or 0 if nothing says so
}

func bound(axis string) bool  { return strings.Contains(axis, "#") }
func hidden(axis string) bool { return strings.HasPrefix(axis, ".") }

// plain names an axis the way the source does.
func plain(axis string) string {
	axis = strings.TrimLeft(axis, ".…")
	if at := strings.IndexAny(axis, "#|"); at >= 0 {
		return axis[:at]
	}
	return axis
}

// each rebuilds a value from its tensors.
func (v *Val) each(f func(*Val) *Val) *Val {
	if v.Node != nil {
		return f(v)
	}
	out := *v
	out.Items = make([]*Val, len(v.Items))
	for i, x := range v.Items {
		out.Items[i] = x.each(f)
	}
	return &out
}

func (v *Val) leaves() []*Val {
	if v.Node != nil {
		return []*Val{v}
	}
	var out []*Val
	for _, x := range v.Items {
		out = append(out, x.leaves()...)
	}
	return out
}

func (v *Val) with(nodes []*graph.Node) *Val {
	i := 0
	return v.each(func(x *Val) *Val {
		out := *x
		out.Node = nodes[i]
		i++
		return &out
	})
}

func (v *Val) nodes() []*graph.Node {
	var out []*graph.Node
	for _, x := range v.leaves() {
		out = append(out, x.Node)
	}
	return out
}

// outer lists the visible axes shared by all parts of a value.
func (v *Val) outer() []string {
	var out []string
	for _, x := range v.leaves() {
		for _, a := range x.Axes {
			if !hidden(a) && !slices.Contains(out, a) {
				out = append(out, a)
			}
		}
	}
	return out
}

func (v *Val) free() []string { return slices.DeleteFunc(v.outer(), bound) }

// dim is how long a visible index is.
func (v *Val) dim(axis string) int64 {
	for _, x := range v.leaves() {
		if i := slices.Index(x.Axes, axis); i >= 0 {
			return x.Node.Dims[i]
		}
	}
	panic("no index " + axis)
}

func (v *Val) has(axis string) bool { return slices.Contains(v.outer(), axis) }

// elem names the element type as a file does.
func (v *Val) elem(file string) string {
	switch {
	case v.Rec != nil:
		return v.Rec.In(file)
	case v.Node == nil:
		parts := make([]string, len(v.Items))
		for i, x := range v.Items {
			parts[i] = x.in(file)
		}
		return "(" + strings.Join(parts, ", ") + ")"
	case v.Index.name != "":
		return "&" + plain(v.Index.name)
	case v.Node.DT == "i64":
		return "int"
	case v.Node.DT == "i1":
		return "bool"
	}
	return "float"
}

func (v *Val) String() string { return v.in("") }

// in writes the type of a value as a file does, such as [b p]float or [l]spiral.Net.
func (v *Val) in(file string) string {
	axes := names(v.outer())
	if len(axes) == 0 || v.Node == nil && v.Rec == nil {
		return v.elem(file)
	}
	return "[" + strings.Join(axes, " ") + "]" + v.elem(file)
}

// names are the visible spellings of some axes. Extra indices print as "...".
func names(axes []string) []string {
	var out []string
	extra := false
	for _, a := range axes {
		switch {
		case bound(a):
		case strings.HasPrefix(a, "…"):
			extra = true
		case !slices.Contains(out, plain(a)):
			out = append(out, plain(a))
		}
	}
	if extra {
		out = append(out, "...")
	}
	return out
}

// rename maps axis names, leaving others alone.
func (v *Val) rename(to map[string]string) *Val {
	return v.each(func(x *Val) *Val {
		out := *x
		out.Axes = slices.Clone(x.Axes)
		for i, a := range out.Axes {
			if b, ok := to[a]; ok {
				out.Axes[i] = b
			}
		}
		if b, ok := to[x.Index.name]; ok {
			out.Index.name = b
		}
		return &out
	})
}

func subset(a, b []string) bool {
	return !slices.ContainsFunc(a, func(x string) bool { return !slices.Contains(b, x) })
}

// arrange transposes and repeats a tensor to have exactly these axes.
func (c *Compiler) arrange(v *Val, axes []string, dims []int64) *graph.Node {
	perm := make([]int, 0, len(v.Axes))
	at := make([]int, 0, len(v.Axes))
	for i, a := range axes {
		if j := slices.Index(v.Axes, a); j >= 0 {
			perm = append(perm, j)
			at = append(at, i)
		}
	}
	return c.g.Broadcast(c.g.Transpose(v.Node, perm), dims, at)
}

// order puts some axes first and repeats the tensor along missing ones.
func (c *Compiler) order(v *Val, first []string, dims []int64) *Val {
	axes, all := slices.Clone(first), slices.Clone(dims)
	for i, a := range v.Axes {
		if !slices.Contains(axes, a) {
			axes, all = append(axes, a), append(all, v.Node.Dims[i])
		}
	}
	return &Val{Node: c.arrange(v, axes, all), Axes: axes, Index: v.Index}
}

// like puts the indices of v that are in want first, in that order.
func (c *Compiler) like(v *Val, want []string) *Val {
	axes, dims := []string{}, []int64{}
	for _, a := range want {
		if v.has(a) && !slices.Contains(axes, a) {
			axes, dims = append(axes, a), append(dims, v.dim(a))
		}
	}
	return c.order(v, axes, dims)
}

// tidy orders the axes of every tensor: those in want, then those of each
// enclosing field as its type lists them.
func (c *Compiler) tidy(v *Val, want []string, depth int) *Val {
	if v.Node != nil {
		var axes []string
		var dims []int64
		for _, a := range want {
			if slices.Contains(v.Axes, a) && !slices.Contains(axes, a) {
				axes, dims = append(axes, a), append(dims, v.dim(a))
			}
		}
		return c.order(v, axes, dims)
	}
	out := *v
	out.Items = make([]*Val, len(v.Items))
	for i, x := range v.Items {
		if v.Rec == nil {
			out.Items[i] = c.tidy(x, want, depth)
			continue
		}
		own := slices.Clone(want)
		for _, s := range v.Rec.Fields[i].Type.Slots {
			own = append(own, strings.Repeat(".", depth+1)+s.Name)
		}
		out.Items[i] = c.tidy(x, own, depth+1)
	}
	return &out
}

// returned puts the indices of each of f's values in order: as its type lists them or, if f declares
// none, as the parameters and then the body name them first.
func (c *Compiler) returned(f *syntax.Func, v *Val, put func(v *Val, want []string) *Val) *Val {
	list := func(slots []syntax.Slot) (out []string) {
		for _, s := range slots {
			out = append(out, s.Name)
		}
		return out
	}
	switch len(f.Results) {
	case 0:
		return put(v, append(list(f.Slots()), c.mentioned(f)...))
	case 1:
		return put(v, list(f.Results[0].Slots))
	}
	out := *v
	out.Items = make([]*Val, len(v.Items))
	for i, x := range v.Items {
		out.Items[i] = put(x, list(f.Results[i].Slots))
	}
	return &out
}

// mentioned lists the names in the source of a function.
func (c *Compiler) mentioned(f *syntax.Func) (out []string) {
	if file := c.files[f.File]; file != nil {
		for i, t := range file.Tokens {
			after := i > 0 && file.Tokens[i-1].Text == "." // a field or a length
			if t.Line >= f.Line && t.Line <= f.Last && t.Kind == "name" && !after {
				out = append(out, t.Text)
			}
		}
	}
	return out
}
