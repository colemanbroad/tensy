// Package diagram draws a function as a graph of tensors, whose edges are indices.
package diagram

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"tensy/compile"
	"tensy/syntax"
)

type Node struct {
	ID    string
	Label string
	Kind  string // input, param, op, contract, reduce, call or out
	Axes  []string
}

type Edge struct {
	From, To   string
	Axes       []string
	Contracted []string // the axes summed over at To
	Kind       string   // data, contract or index
}

type Graph struct {
	Func  string
	Nodes []Node
	Edges []Edge
}

// builder walks the body of one function. at maps names, and fields such as p.w, to nodes.
type builder struct {
	*Graph
	report *compile.Report
	at     map[string]string
	axes   map[string][]string
}

// Build draws a function of checked files.
func Build(files []*syntax.File, report *compile.Report, name string) (*Graph, error) {
	b := &builder{&Graph{Func: name}, report, map[string]string{}, map[string][]string{}}
	fn, err := syntax.Find(files, name)
	if err != nil {
		return nil, err
	}
	for _, p := range fn.Params {
		kind, label, axes := "input", p.ID, []string(nil)
		if t := p.Type; t != nil {
			axes = indices(t.String())
			if report.Homes.Home(syntax.Name{Pos: t.Pos, ID: t.Elem}) != nil {
				kind, label = "param", p.ID+" : "+t.Elem
			}
		}
		b.at[p.ID] = b.node(label, kind, axes)
	}
	last := b.block(fn.Body)
	out := b.node("OUT", "out", b.axes[last])
	b.edge(last, out, nil, "data")
	// Drop parameters that only appear through their fields.
	b.Nodes = slices.DeleteFunc(b.Nodes, func(n Node) bool {
		return !slices.ContainsFunc(b.Edges, func(e Edge) bool { return e.From == n.ID || e.To == n.ID })
	})
	return b.Graph, nil
}

// indices reads the names in a type such as [b p]float.
func indices(typ string) []string {
	if !strings.HasPrefix(typ, "[") {
		return nil
	}
	inside, _, _ := strings.Cut(typ[1:], "]")
	return strings.Fields(inside)
}

func (b *builder) node(label, kind string, axes []string) string {
	id := fmt.Sprintf("n%d", len(b.Nodes))
	b.Nodes = append(b.Nodes, Node{id, label, kind, axes})
	b.axes[id] = axes
	return id
}

func (b *builder) edge(from, to string, over []string, kind string) {
	b.Edges = append(b.Edges, Edge{from, to, b.axes[from], over, kind})
}

func (b *builder) block(body *syntax.Block) string {
	outside := maps.Clone(b.at)
	defer func() { b.at = outside }()
	for _, st := range body.Stmts {
		if a, ok := st.(*syntax.Assign); ok {
			var names []string
			for _, t := range a.Targets {
				names = append(names, t.ID)
			}
			left := strings.Join(names, ", ")
			if a.Over != nil {
				left = "[" + strings.Join(a.Over, " ") + ": " + left + "]"
			}
			id := b.expr(a.Value, left+" = ")
			for _, n := range names {
				b.at[n] = id
			}
		}
	}
	return b.expr(body.Result, "")
}

// expr draws an expression and returns its node. hint starts the label of a named value.
func (b *builder) expr(e syntax.Expr, hint string) string {
	axes := indices(b.report.Exprs[e])
	add := func(label, kind string, over []string, from ...string) string {
		id := b.node(hint+label, kind, axes)
		for _, f := range from {
			if over != nil {
				b.edge(f, id, over, "contract")
			} else {
				b.edge(f, id, nil, "data")
			}
		}
		return id
	}
	one := func(x syntax.Expr) string { return b.expr(x, "") }
	switch e := e.(type) {
	case *syntax.Name:
		if id, ok := b.at[e.ID]; ok {
			return id
		}
		return b.node(e.ID, "input", axes)
	case *syntax.Num:
		return b.node(e.Text, "input", nil)
	case *syntax.Field:
		if path := chain(e); path != "" {
			if b.at[path] == "" {
				b.at[path] = b.node(path, "param", axes)
			}
			return b.at[path]
		}
		return add("."+e.Name, "op", nil, one(e.X))
	case *syntax.Contract:
		return add("*{"+strings.Join(e.Over, " ")+"}", "contract", e.Over, one(e.L), one(e.R))
	case *syntax.Reduce:
		return add(e.Op+"{"+strings.Join(e.Over, " ")+"}", "reduce", e.Over, one(e.X))
	case *syntax.Unary:
		return add(e.Op, "op", nil, one(e.X))
	case *syntax.Binary:
		return add(e.Op, "op", nil, one(e.L), one(e.R))
	case *syntax.If:
		id := add("if", "op", nil, one(e.Then), one(e.Else))
		b.edge(one(e.Cond), id, nil, "index")
		return id
	case *syntax.Gather:
		id := add("read", "op", nil, one(e.X))
		for _, it := range e.Items {
			b.edge(one(it.X), id, []string{it.Index}, "index")
		}
		return id
	case *syntax.Rename:
		var from, to []string
		for _, it := range e.Items {
			old := group(it.Old)
			if it.Slice {
				old += "[…]"
			}
			from, to = append(from, old), append(to, group(it.New))
		}
		label := strings.Join(from, " ")
		if names := strings.ReplaceAll(label, "[…]", ""); names != strings.Join(to, " ") {
			label += " → " + strings.Join(to, " ")
		}
		return add("{"+label+"}", "op", nil, one(e.X))
	case *syntax.For:
		return add("for "+strings.Join(e.Over, " "), "op", nil, b.block(e.Body))
	case *syntax.Loop:
		word := map[bool]string{false: "for ", true: "scan "}[e.Scan]
		outside := maps.Clone(b.at)
		for i, v := range e.Vars {
			b.at[v.ID] = b.expr(e.Init[i], v.ID+" = ")
		}
		id := add(word+e.Over, "op", nil, b.block(e.Body))
		b.at = outside
		return id
	case *syntax.Tuple:
		var from []string
		for _, x := range e.Items {
			from = append(from, one(x))
		}
		return add("( , )", "op", nil, from...)
	case *syntax.Array:
		var from []string
		for _, x := range e.Cells() {
			from = append(from, one(x))
		}
		return add("["+strings.Join(e.Over, " ")+": ]", "op", nil, from...)
	case *syntax.Call:
		var from []string
		for _, x := range e.Args {
			from = append(from, one(x))
		}
		label := e.Fn.ID
		if e.Grad != "" {
			label = e.Grad + "{" + e.Wrt.ID + "}(" + label + ")"
		}
		return add(label, "call", nil, from...)
	}
	return add("?", "op", nil)
}

// chain writes p.a.w for fields of a name, and "" for fields of other values.
func chain(e *syntax.Field) string {
	switch x := e.X.(type) {
	case *syntax.Name:
		return x.ID + "." + e.Name
	case *syntax.Field:
		if at := chain(x); at != "" {
			return at + "." + e.Name
		}
	}
	return ""
}

func (e Edge) label() string {
	var out []string
	for _, a := range e.Axes {
		if slices.Contains(e.Contracted, a) {
			a = "*" + a
		}
		out = append(out, a)
	}
	return strings.Join(out, " ")
}

type look struct{ mermaid, shape, fill, stroke string }

var looks = map[string]look{
	"input":    {`(["%s"])`, "oval", "#e3f2fd", "#1565c0"},
	"param":    {`(["%s"])`, "box", "#fff3e0", "#e65100"},
	"contract": {`(("%s"))`, "circle", "#fce4ec", "#c2185b"},
	"reduce":   {`(("%s"))`, "diamond", "#f3e5f5", "#7b1fa2"},
	"call":     {`["%s"]`, "box", "#e8f5e9", "#2e7d32"},
	"op":       {`["%s"]`, "box", "#f5f5f5", "#616161"},
	"out":      {`(["%s"])`, "doubleoctagon", "#ede7f6", "#4527a0"},
}

// Mermaid writes a flowchart.
func (g *Graph) Mermaid() string {
	out := "flowchart LR\n"
	for _, n := range g.Nodes {
		out += "  " + n.ID + fmt.Sprintf(looks[n.Kind].mermaid, n.Label) + ":::" + n.Kind + "\n"
	}
	for _, e := range g.Edges {
		arrow := map[string]string{"data": "-->", "contract": "==>", "index": "-.->"}[e.Kind]
		if l := e.label(); l != "" {
			arrow += `|"` + l + `"|`
		}
		out += fmt.Sprintf("  %s %s %s\n", e.From, arrow, e.To)
	}
	for _, k := range slices.Sorted(maps.Keys(looks)) {
		out += fmt.Sprintf("  classDef %s fill:%s,stroke:%s,color:#212121\n", k, looks[k].fill, looks[k].stroke)
	}
	return out
}

var colors = []string{"#1565c0", "#c62828", "#2e7d32", "#ef6c00", "#6a1b9a", "#00838f", "#ad1457", "#4e342e", "#283593", "#558b2f"}

// DOT writes a Graphviz graph in which each index has its own color.
func (g *Graph) DOT() string {
	out := fmt.Sprintf("digraph %q {\n  rankdir=LR;\n  node [fontname=Helvetica, style=filled];\n  edge [fontname=Helvetica, fontsize=10];\n", g.Func)
	for _, n := range g.Nodes {
		out += fmt.Sprintf("  %s [label=%q, shape=%s, fillcolor=%q];\n", n.ID, n.Label, looks[n.Kind].shape, looks[n.Kind].fill)
	}
	for _, e := range g.Edges {
		color, style := "#455a64", map[string]string{"data": "solid", "contract": "bold", "index": "dashed"}[e.Kind]
		if axes := append(slices.Clone(e.Contracted), e.Axes...); len(axes) > 0 {
			sum := 0
			for _, r := range axes[0] {
				sum = 31*sum + int(r)
			}
			color = colors[uint(sum)%uint(len(colors))]
		}
		out += fmt.Sprintf("  %s -> %s [label=%q, color=%q, style=%s];\n", e.From, e.To, e.label(), color, style)
	}
	return out + "}\n"
}

// ASCII lists the edges for a terminal.
func (g *Graph) ASCII() string {
	labels := map[string]string{}
	for _, n := range g.Nodes {
		labels[n.ID] = n.Label
	}
	out := g.Func + "\n"
	for _, e := range g.Edges {
		line := map[string]string{"data": "──", "contract": "══", "index": "··"}[e.Kind]
		out += fmt.Sprintf("  %-24s %s %-18s %s> %s\n", labels[e.From], line, "["+e.label()+"]", line, labels[e.To])
	}
	return out
}

func group(names []string) string {
	if len(names) == 1 {
		return names[0]
	}
	return "(" + strings.Join(names, " ") + ")"
}
