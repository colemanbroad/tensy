package graph

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
)

// LoopInfo connects a compiled loop block to its source path for summaries.
type LoopInfo struct {
	Path string
	Body *Block
}

// TensorStat records one large intermediate tensor in the lowered graph.
type TensorStat struct {
	Op     string
	Dims   []int64
	DT     string
	Bytes  int64
	InLoop bool
}

// LoopStat describes one loop and its saved backward tape size.
type LoopStat struct {
	Path      string
	Steps     int64
	Backward  bool
	Remat     bool
	Tapes     int
	TapeBytes int64
}

// Summary describes what a graph lowered to: op counts, loops, largest tensors and warnings.
type Summary struct {
	Ops      map[string]int
	Loops    []LoopStat
	Largest  []TensorStat
	Warnings []string
}

func elemBytes(dt string) int64 {
	switch dt {
	case "f64", "i64":
		return 8
	case "f32", "i32":
		return 4
	case "bf16":
		return 2
	case "i1":
		return 1
	}
	return 4
}

func nodeBytes(n *Node) int64 { return size(n.Dims) * elemBytes(n.DT) }

func formatBytes(n int64) string {
	switch {
	case n >= 1<<20:
		return fmt.Sprintf("%.2f MiB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KiB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d B", n)
	}
}

// Summarize inspects every operation reachable from outs.
func (g *Graph) Summarize(outs []*Node, infos []LoopInfo) Summary {
	s := Summary{Ops: map[string]int{}}
	byBlock := map[*Block]string{}
	for _, info := range infos {
		if info.Body != nil && byBlock[info.Body] == "" {
			byBlock[info.Body] = info.Path
		}
	}
	seen := map[*Node]bool{}
	seenBlocks := map[*Block]bool{}
	var tensors []TensorStat
	var visit func(n *Node, inLoop bool)
	visit = func(n *Node, inLoop bool) {
		if n == nil || seen[n] {
			return
		}
		seen[n] = true
		for _, x := range n.In {
			visit(x, inLoop)
		}
		if n.Op == "while" && n.Body != nil {
			s.Ops["while"]++
			if !seenBlocks[n.Body] {
				seenBlocks[n.Body] = true
				ls := LoopStat{Path: byBlock[n.Body], Steps: n.Body.N, Backward: n.Body.Back, Remat: n.Body.Remat}
				for _, idx := range n.Body.saved {
					ls.Tapes++
					ls.TapeBytes += nodeBytes(n.In[idx])
				}
				if ls.Path != "" || ls.Tapes > 0 || ls.Backward {
					s.Loops = append(s.Loops, ls)
				}
				for _, r := range n.Body.Results {
					visit(r, true)
				}
			}
			return
		}
		switch n.Op {
		case "dot", "conv", "scatter", "window", "gather", "argsort", "winner", "reduce", "transpose", "broadcast", "select":
			op := n.Op
			if op == "argsort" {
				op = "sort"
			}
			s.Ops[op]++
		}
		switch n.Op {
		case "arg", "const", "param", "get", "id", "stop", "iota":
		default:
			if n.Op == "broadcast" && len(n.In) > 0 && n.In[0].Op == "const" {
				break
			}
			if b := nodeBytes(n); b > 0 {
				tensors = append(tensors, TensorStat{Op: n.Op, Dims: n.Dims, DT: n.DT, Bytes: b, InLoop: inLoop})
			}
		}
		// Anti-cliff checks: flag large expanding gathers (un-lowered windows/weight gathers)
		// and large expanding broadcasts into comparisons (un-lowered dense scatters/masks).
		if n.Op == "gather" && len(n.In) > 0 {
			outB, srcB := nodeBytes(n), nodeBytes(n.In[0])
			if outB >= 1<<20 && len(n.Dims) >= 3 && outB >= 4*max(srcB, 1) || outB >= 4<<20 && outB >= 4*max(srcB, 1) {
				s.Warnings = append(s.Warnings, fmt.Sprintf("large gather %s (%s) expands source %s (%s); check for an un-lowered window or weight gather",
					Type(n.Dims, n.DT), formatBytes(outB), Type(n.In[0].Dims, n.In[0].DT), formatBytes(srcB)))
			}
		}
		if (n.Op == "compare" || n.Op == "select") && nodeBytes(n) >= 1<<20 {
			for _, x := range n.In {
				if x.Op == "broadcast" && len(x.In) > 0 && size(n.Dims) >= 8*max(size(x.In[0].Dims), 1) {
					s.Warnings = append(s.Warnings, fmt.Sprintf("large %s %s (%s) over broadcast from %s; check for an un-lowered scatter or dense mask",
						n.Op, Type(n.Dims, n.DT), formatBytes(nodeBytes(n)), Type(x.In[0].Dims, x.In[0].DT)))
					break
				}
			}
		}
	}
	for _, n := range outs {
		visit(n, false)
	}
	slices.SortFunc(tensors, func(a, b TensorStat) int {
		return cmp.Or(cmp.Compare(b.Bytes, a.Bytes), cmp.Compare(a.Op, b.Op))
	})
	if len(tensors) > 5 {
		tensors = tensors[:5]
	}
	s.Largest = tensors
	slices.Sort(s.Warnings)
	s.Warnings = slices.Compact(s.Warnings)
	return s
}

// Format renders the lowering summary for terminals.
func (s Summary) Format() string {
	var b strings.Builder
	order := []string{"dot", "conv", "window", "scatter", "gather", "sort", "while", "reduce", "transpose", "broadcast", "select"}
	var parts []string
	for _, op := range order {
		if n := s.Ops[op]; n > 0 {
			parts = append(parts, fmt.Sprintf("%s=%d", op, n))
		}
	}
	if len(parts) == 0 {
		parts = append(parts, "none")
	}
	fmt.Fprintf(&b, "ops: %s\n", strings.Join(parts, "  "))
	if len(s.Loops) > 0 {
		b.WriteString("loops:\n")
		for _, l := range s.Loops {
			name := l.Path
			if name == "" {
				name = "(backward)"
			}
			mode := "forward"
			if l.Backward {
				mode = "save"
				if l.Remat {
					mode = "recompute"
				}
			}
			if l.Tapes > 0 {
				fmt.Fprintf(&b, "  %-24s %4d steps  %-9s  %d saved (%s)\n", name, l.Steps, mode, l.Tapes, formatBytes(l.TapeBytes))
			} else {
				fmt.Fprintf(&b, "  %-24s %4d steps  %s\n", name, l.Steps, mode)
			}
		}
	}
	if len(s.Largest) > 0 {
		b.WriteString("largest intermediates:\n")
		for _, t := range s.Largest {
			loc := ""
			if t.InLoop {
				loc = " (in loop)"
			}
			fmt.Fprintf(&b, "  %-10s %-28s %10s%s\n", t.Op, Type(t.Dims, t.DT), formatBytes(t.Bytes), loc)
		}
	}
	if len(s.Warnings) > 0 {
		b.WriteString("warnings:\n")
		for _, w := range s.Warnings {
			fmt.Fprintf(&b, "  ! %s\n", w)
		}
	}
	return b.String()
}
