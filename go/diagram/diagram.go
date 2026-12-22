package diagram

import (
	"fmt"
	"strings"

	"tensy/check"
	"tensy/syntax"
)

// Node represents a tensor or operation vertex in a Penrose contraction graph.
type Node struct {
	ID    string
	Label string
	Kind  string // "input", "param", "op", "contract", "reduce", "call", "out"
	Axes  []string
}

// Edge represents a tensor leg (carrying named axes) between two nodes.
type Edge struct {
	From       string
	To         string
	Axes       []string
	Contracted []string // subset of Axes contracted at the destination (if any)
	Kind       string   // "data", "contract", "index"
}

// Graph is a Penrose-style tensor network extracted from a checked Tensy function.
type Graph struct {
	FuncName string
	Nodes    []Node
	Edges    []Edge
	Domains  map[string]string // axis -> domain name (for Rainbow-Array coloring)
}

// Build extracts a tensor contraction graph for `fnName` from a checked Analysis.
func Build(an *check.Analysis, fnName string) (*Graph, error) {
	fi, ok := an.Funcs[fnName]
	if !ok {
		return nil, fmt.Errorf("unknown function %q", fnName)
	}
	g := &Graph{
		FuncName: fnName,
		Domains:  map[string]string{},
	}
	for a, d := range an.Domains {
		g.Domains[a] = d
	}
	if fd := an.DomainsByFile[fi.Path]; fd != nil {
		for a, d := range fd {
			g.Domains[a] = d
		}
	}

	var seq int
	fresh := func(pfx string) string {
		seq++
		return fmt.Sprintf("%s%d", pfx, seq)
	}

	nodeByVar := map[string]string{}
	nodeAxes := map[string][]string{}
	paramFields := map[string]string{} // "p.w" -> nodeID

	// Register parameters as input/param nodes.
	for i, p := range fi.Node.Params {
		ps := fi.ParamShapes[i]
		kind := "input"
		if _, isStruct := an.Types[ps.Elem]; isStruct {
			kind = "param"
		}
		id := fresh("in_")
		lbl := p.Name
		if len(ps.Axes) > 0 {
			lbl = fmt.Sprintf("%s [%s]", p.Name, strings.Join(ps.Axes, " "))
		} else if kind == "param" {
			lbl = fmt.Sprintf("%s : %s", p.Name, ps.Elem)
		}
		g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: kind, Axes: append([]string{}, ps.Axes...)})
		nodeByVar[p.Name] = id
		nodeAxes[id] = append([]string{}, ps.Axes...)
	}

	shapeAxes := func(e syntax.Expr) []string {
		if sh := an.ExprShapes[e]; sh != nil {
			return append([]string{}, sh.Axes...)
		}
		return nil
	}

	var walkExpr func(e syntax.Expr, nameHint string) string
	walkExpr = func(e syntax.Expr, nameHint string) string {
		if e == nil {
			return ""
		}
		ax := shapeAxes(e)
		switch v := e.(type) {
		case *syntax.Name:
			if id, ok := nodeByVar[v.ID]; ok {
				return id
			}
			// Axis coordinate or scalar constant: keep lightweight
			id := fresh("c_")
			g.Nodes = append(g.Nodes, Node{ID: id, Label: v.ID, Kind: "input", Axes: ax})
			nodeAxes[id] = ax
			return id
		case *syntax.Num:
			id := fresh("lit_")
			g.Nodes = append(g.Nodes, Node{ID: id, Label: v.Text, Kind: "input", Axes: nil})
			return id
		case *syntax.MemberExpr:
			// Collapse chained struct field accesses like `p.at.w` into a single parameter tensor node!
			if chain, isStructPath := memberChain(v); isStructPath {
				if id, ok := paramFields[chain]; ok {
					return id
				}
				root := strings.SplitN(chain, ".", 2)[0]
				if _, ok := nodeByVar[root]; ok {
					if sh := an.ExprShapes[v.Obj]; sh != nil {
						if _, isStruct := an.Types[sh.Elem]; isStruct {
							id := fresh("w_")
							lbl := chain
							if len(ax) > 0 {
								lbl = fmt.Sprintf("%s [%s]", chain, strings.Join(ax, " "))
							}
							g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "param", Axes: ax})
							paramFields[chain] = id
							nodeAxes[id] = ax
							return id
						}
					}
				}
			}
			// Member-set projection like `z.q`, `z.k`, `z.v`
			src := walkExpr(v.Obj, "")
			id := fresh("m_")
			lbl := "." + v.Attr
			if nameHint != "" {
				lbl = nameHint + " = ." + v.Attr
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: src, To: id, Axes: nodeAxes[src], Kind: "data"})
			return id
		case *syntax.Contract:
			lID := walkExpr(v.Left, "")
			rID := walkExpr(v.Right, "")
			id := fresh("dot_")
			opStr := "*" + strings.Join(v.Axes, " ")
			if len(v.Axes) > 1 {
				opStr = "*{" + strings.Join(v.Axes, " ") + "}"
			}
			lbl := opStr
			if nameHint != "" {
				lbl = nameHint + " : " + opStr
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "contract", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: lID, To: id, Axes: nodeAxes[lID], Contracted: append([]string{}, v.Axes...), Kind: "contract"})
			g.Edges = append(g.Edges, Edge{From: rID, To: id, Axes: nodeAxes[rID], Contracted: append([]string{}, v.Axes...), Kind: "contract"})
			return id
		case *syntax.ReduceExpr:
			bID := walkExpr(v.Body, "")
			id := fresh("red_")
			var rAxes []string
			for _, d := range v.Dims {
				rAxes = append(rAxes, d.Expand()...)
			}
			opStr := fmt.Sprintf("%s{%s}", v.Op, strings.Join(rAxes, " "))
			lbl := opStr
			if nameHint != "" {
				lbl = nameHint + " : " + opStr
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "reduce", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: bID, To: id, Axes: nodeAxes[bID], Contracted: rAxes, Kind: "contract"})
			return id
		case *syntax.CallExpr:
			fname := calleeLabel(v.Callee)
			argIDs := make([]string, len(v.Args))
			for i, a := range v.Args {
				argIDs[i] = walkExpr(a, "")
			}
			id := fresh("call_")
			lbl := fname
			if nameHint != "" {
				lbl = nameHint + " = " + fname
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "call", Axes: ax})
			nodeAxes[id] = ax
			for _, aid := range argIDs {
				if aid != "" {
					g.Edges = append(g.Edges, Edge{From: aid, To: id, Axes: nodeAxes[aid], Kind: "data"})
				}
			}
			return id
		case *syntax.Binary:
			lID := walkExpr(v.Left, "")
			rID := walkExpr(v.Right, "")
			id := fresh("bin_")
			lbl := v.Op
			if nameHint != "" {
				lbl = nameHint + " (" + v.Op + ")"
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: lID, To: id, Axes: nodeAxes[lID], Kind: "data"})
			g.Edges = append(g.Edges, Edge{From: rID, To: id, Axes: nodeAxes[rID], Kind: "data"})
			return id
		case *syntax.Unary:
			oID := walkExpr(v.Operand, "")
			id := fresh("un_")
			lbl := v.Op
			if nameHint != "" {
				lbl = nameHint + " (" + v.Op + ")"
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: oID, To: id, Axes: nodeAxes[oID], Kind: "data"})
			return id
		case *syntax.IfExpr:
			cID := walkExpr(v.Cond, "")
			tID := walkExpr(v.ThenExpr, "")
			eID := walkExpr(v.ElseExpr, "")
			id := fresh("if_")
			lbl := "select"
			if nameHint != "" {
				lbl = nameHint + " (if)"
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: cID, To: id, Axes: nodeAxes[cID], Kind: "index"})
			g.Edges = append(g.Edges, Edge{From: tID, To: id, Axes: nodeAxes[tID], Kind: "data"})
			g.Edges = append(g.Edges, Edge{From: eID, To: id, Axes: nodeAxes[eID], Kind: "data"})
			return id
		case *syntax.IndexExpr:
			tID := walkExpr(v.Tensor, "")
			var idxIDs []string
			var idxLabels []string
			for _, it := range v.Items {
				if it.Target != nil {
					idxLabels = append(idxLabels, strings.Join(it.Target.Expand(), " "))
					idxIDs = append(idxIDs, walkExpr(it.Expr, ""))
				} else {
					idxLabels = append(idxLabels, "slice")
				}
			}
			id := fresh("idx_")
			lbl := "gather[" + strings.Join(idxLabels, ",") + "]"
			if nameHint != "" {
				lbl = nameHint + " : " + lbl
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: tID, To: id, Axes: nodeAxes[tID], Kind: "data"})
			for _, iid := range idxIDs {
				g.Edges = append(g.Edges, Edge{From: iid, To: id, Axes: nodeAxes[iid], Kind: "index"})
			}
			return id
		case *syntax.AxisOp:
			tID := walkExpr(v.Tensor, "")
			id := fresh("ax_")
			var ops []string
			for _, item := range v.Ops {
				ops = append(ops, strings.Join(item.Target.Expand(), " ")+"="+strings.Join(item.Source.Expand(), " "))
			}
			lbl := "{" + strings.Join(ops, " ") + "}"
			if nameHint != "" {
				lbl = nameHint + " " + lbl
			}
			g.Nodes = append(g.Nodes, Node{ID: id, Label: lbl, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			g.Edges = append(g.Edges, Edge{From: tID, To: id, Axes: nodeAxes[tID], Kind: "data"})
			return id
		default:
			id := fresh("x_")
			g.Nodes = append(g.Nodes, Node{ID: id, Label: nameHint, Kind: "op", Axes: ax})
			nodeAxes[id] = ax
			return id
		}
	}

	var lastID string
	for _, st := range fi.Node.Body {
		switch s := st.(type) {
		case *syntax.AssignStmt:
			nm := targetName(s.Target)
			id := walkExpr(s.Value, nm)
			if nm != "" && id != "" {
				nodeByVar[nm] = id
			}
			lastID = id
		case *syntax.ExprStmt:
			lastID = walkExpr(s.Expr, "")
		}
	}

	// Remove unused top-level struct param placeholders if their fields were broken out directly.
	used := map[string]bool{}
	for _, ed := range g.Edges {
		used[ed.From] = true
		used[ed.To] = true
	}
	if lastID != "" {
		used[lastID] = true
		outAxes := nodeAxes[lastID]
		if fi.ReturnShape != nil && len(fi.ReturnShape.Axes) > 0 {
			outAxes = fi.ReturnShape.Axes
		}
		outID := "out"
		outLbl := "OUT"
		if len(outAxes) > 0 {
			outLbl = fmt.Sprintf("OUT [%s]", strings.Join(outAxes, " "))
		}
		g.Nodes = append(g.Nodes, Node{ID: outID, Label: outLbl, Kind: "out", Axes: outAxes})
		g.Edges = append(g.Edges, Edge{From: lastID, To: outID, Axes: outAxes, Kind: "data"})
		used[outID] = true
	}
	var kept []Node
	for _, n := range g.Nodes {
		if used[n.ID] {
			kept = append(kept, n)
		}
	}
	g.Nodes = kept
	return g, nil
}

func memberChain(e *syntax.MemberExpr) (string, bool) {
	switch obj := e.Obj.(type) {
	case *syntax.Name:
		return obj.ID + "." + e.Attr, true
	case *syntax.MemberExpr:
		if p, ok := memberChain(obj); ok {
			return p + "." + e.Attr, true
		}
	}
	return "", false
}

func targetName(e syntax.Expr) string {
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

func calleeLabel(e syntax.Expr) string {
	switch v := e.(type) {
	case *syntax.Name:
		return v.ID
	case *syntax.DimBind:
		base := calleeLabel(v.Callee)
		var parts []string
		for _, d := range v.InDims {
			parts = append(parts, strings.Join(d.Expand(), " "))
		}
		for _, nd := range v.NamedDims {
			parts = append(parts, nd.Slot+"="+strings.Join(nd.Arg.Expand(), " "))
		}
		if v.HasArrow {
			var outs []string
			for _, d := range v.OutDims {
				outs = append(outs, strings.Join(d.Expand(), " "))
			}
			return fmt.Sprintf("%s{%s -> %s}", base, strings.Join(parts, " "), strings.Join(outs, " "))
		}
		return fmt.Sprintf("%s{%s}", base, strings.Join(parts, " "))
	}
	return "fn"
}

func fmtEdgeAxes(e Edge) string {
	if len(e.Axes) == 0 {
		return ""
	}
	cset := map[string]bool{}
	for _, a := range e.Contracted {
		cset[a] = true
	}
	parts := make([]string, len(e.Axes))
	for i, a := range e.Axes {
		if cset[a] {
			parts[i] = "*" + a
		} else {
			parts[i] = a
		}
	}
	return "[" + strings.Join(parts, " ") + "]"
}

// RenderMermaid emits a Mermaid `flowchart LR` diagram with Penrose legs & role colors.
func (g *Graph) RenderMermaid() string {
	var b strings.Builder
	b.WriteString("flowchart LR\n")
	for _, n := range g.Nodes {
		lbl := strings.ReplaceAll(n.Label, `"`, `'`)
		switch n.Kind {
		case "input", "param":
			b.WriteString(fmt.Sprintf("  %s([\"%s\"]):::%s\n", n.ID, lbl, n.Kind))
		case "contract", "reduce":
			b.WriteString(fmt.Sprintf("  %s((\"%s\")):::%s\n", n.ID, lbl, n.Kind))
		case "out":
			b.WriteString(fmt.Sprintf("  %s([\"%s\"]):::out\n", n.ID, lbl))
		default:
			b.WriteString(fmt.Sprintf("  %s[\"%s\"]:::%s\n", n.ID, lbl, n.Kind))
		}
	}
	for _, e := range g.Edges {
		lbl := fmtEdgeAxes(e)
		arrow := "-->"
		if e.Kind == "contract" {
			arrow = "==>"
		} else if e.Kind == "index" {
			arrow = "-.->"
		}
		if lbl != "" {
			b.WriteString(fmt.Sprintf("  %s %s|\"%s\"| %s\n", e.From, arrow, lbl, e.To))
		} else {
			b.WriteString(fmt.Sprintf("  %s %s %s\n", e.From, arrow, e.To))
		}
	}
	b.WriteString("  classDef input fill:#e3f2fd,stroke:#1565c0,color:#0d47a1\n")
	b.WriteString("  classDef param fill:#fff3e0,stroke:#e65100,color:#bf360c\n")
	b.WriteString("  classDef contract fill:#fce4ec,stroke:#c2185b,color:#880e4f\n")
	b.WriteString("  classDef reduce fill:#f3e5f5,stroke:#7b1fa2,color:#4a148c\n")
	b.WriteString("  classDef call fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20\n")
	b.WriteString("  classDef op fill:#f5f5f5,stroke:#616161,color:#212121\n")
	b.WriteString("  classDef out fill:#ede7f6,stroke:#4527a0,color:#311b92,stroke-width:2px\n")
	return b.String()
}

var rainbowPalette = []string{
	"#1565c0", "#c62828", "#2e7d32", "#ef6c00", "#6a1b9a",
	"#00838f", "#ad1457", "#4e342e", "#283593", "#558b2f",
}

func (g *Graph) domainColor(axis string) string {
	key := axis
	if d, ok := g.Domains[axis]; ok && d != "" {
		key = d
	}
	h := 0
	for _, r := range key {
		h = h*31 + int(r)
	}
	if h < 0 {
		h = -h
	}
	return rainbowPalette[h%len(rainbowPalette)]
}

// RenderDOT emits a Graphviz DOT graph with Rainbow-Array per-domain colored legs.
func (g *Graph) RenderDOT() string {
	var b strings.Builder
	b.WriteString(fmt.Sprintf("digraph %s {\n  rankdir=LR;\n  node [fontname=\"Helvetica\"];\n  edge [fontname=\"Helvetica\", fontsize=10];\n", g.FuncName))
	for _, n := range g.Nodes {
		shape, fill := "box", "#f5f5f5"
		switch n.Kind {
		case "input":
			shape, fill = "oval", "#e3f2fd"
		case "param":
			shape, fill = "box", "#fff3e0"
		case "contract":
			shape, fill = "circle", "#fce4ec"
		case "reduce":
			shape, fill = "diamond", "#f3e5f5"
		case "call":
			shape, fill = "box", "#e8f5e9"
		case "out":
			shape, fill = "doubleoctagon", "#ede7f6"
		}
		lbl := strings.ReplaceAll(n.Label, `"`, `\"`)
		b.WriteString(fmt.Sprintf("  %s [label=\"%s\", shape=%s, style=filled, fillcolor=\"%s\"];\n", n.ID, lbl, shape, fill))
	}
	for _, e := range g.Edges {
		lbl := fmtEdgeAxes(e)
		color := "#455a64"
		if len(e.Contracted) > 0 {
			color = g.domainColor(e.Contracted[0])
		} else if len(e.Axes) > 0 {
			color = g.domainColor(e.Axes[0])
		}
		style := "solid"
		pen := "1.2"
		if e.Kind == "contract" {
			pen = "2.2"
		} else if e.Kind == "index" {
			style = "dashed"
		}
		b.WriteString(fmt.Sprintf("  %s -> %s [label=\"%s\", color=\"%s\", style=%s, penwidth=%s];\n",
			e.From, e.To, lbl, color, style, pen))
	}
	b.WriteString("}\n")
	return b.String()
}

// RenderASCII emits a compact terminal-friendly Penrose leg & contraction view.
func (g *Graph) RenderASCII() string {
	var b strings.Builder
	byID := map[string]Node{}
	for _, n := range g.Nodes {
		byID[n.ID] = n
	}
	b.WriteString(fmt.Sprintf("Penrose tensor graph: %s\n", g.FuncName))
	b.WriteString(strings.Repeat("-", 64) + "\n")
	for _, e := range g.Edges {
		src := byID[e.From]
		dst := byID[e.To]
		arrow := "──"
		if e.Kind == "contract" {
			arrow = "══"
		} else if e.Kind == "index" {
			arrow = "··"
		}
		lbl := fmtEdgeAxes(e)
		if lbl == "" {
			lbl = "()"
		}
		b.WriteString(fmt.Sprintf("  %-24s %s %-18s %s> %s\n", src.Label, arrow, lbl, arrow, dst.Label))
	}
	return b.String()
}
