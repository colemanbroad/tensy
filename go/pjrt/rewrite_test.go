package pjrt

import (
	"cmp"
	"fmt"
	"hash/fnv"
	"maps"
	"math"
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/syntax"
)

// A rewrite changes how a program is written, but not what it says.
type rewrite struct {
	name  string
	apply func(v *version)
}

var rewrites = []rewrite{
	{"letters and names", func(v *version) { v.rename(0) }},
	{"other letters than the library", func(v *version) { v.rename(1) }},
	{"a name for each step", named},
	{"steps without names", unnamed},
	{"another order of lines", reordered},
	{"helpers", extracted},
	{"a for around", wrapped},
}

// inside gives the places of the expressions right inside another one, so that they can be replaced. Lengths are not among
// them, and neither is the x of x[i=j] or x{i → j}, which is the whole x even in a loop over i.
func inside(e syntax.Expr) (out []*syntax.Expr) {
	list := func(xs []syntax.Expr) {
		for i := range xs {
			out = append(out, &xs[i])
		}
	}
	switch e := e.(type) {
	case *syntax.Unary:
		return []*syntax.Expr{&e.X}
	case *syntax.Binary:
		return []*syntax.Expr{&e.L, &e.R}
	case *syntax.Contract:
		return []*syntax.Expr{&e.L, &e.R}
	case *syntax.If:
		return []*syntax.Expr{&e.Cond, &e.Then, &e.Else}
	case *syntax.Tuple:
		list(e.Items)
	case *syntax.Array:
		list(e.Items)
	case *syntax.Call:
		list(e.Args)
	case *syntax.Reduce:
		return []*syntax.Expr{&e.X}
	case *syntax.Loop:
		list(e.Init)
	case *syntax.Gather:
		for i := range e.Items {
			out = append(out, &e.Items[i].X)
		}
	case *syntax.Field:
		return []*syntax.Expr{&e.X}
	}
	return out
}

func body(e syntax.Expr) *syntax.Block {
	switch e := e.(type) {
	case *syntax.For:
		return e.Body
	case *syntax.Loop:
		return e.Body
	}
	return nil
}

// each visits an expression and all expressions in it, also in the bodies of loops, from the inside out.
func each(e syntax.Expr, visit func(syntax.Expr)) {
	if b := body(e); b != nil {
		for _, st := range b.Stmts {
			each(content(st), visit)
		}
		each(b.Result, visit)
	}
	for _, x := range syntax.Parts(e) {
		each(x, visit)
	}
	visit(e)
}

func content(st syntax.Stmt) syntax.Expr {
	if a, ok := st.(*syntax.Assign); ok {
		return a.Value
	}
	return st.(*syntax.Assert).Cond
}

// blocks visits the body of every function and loop, from the inside out.
func (v *version) blocks(visit func(*syntax.Func, *syntax.Block)) {
	for _, f := range v.files {
		for _, fn := range f.Funcs {
			if v.left[v.report.Homes.Key(fn.Name)] {
				continue
			}
			each(&syntax.For{Body: fn.Body}, func(e syntax.Expr) {
				if b := body(e); b != nil {
					visit(fn, b)
				}
			})
		}
	}
}

// version is one way to write an example.
type version struct {
	source [][2]string // the path and text of each file
	files  []*syntax.File
	report *compile.Report
	opts   compile.Options
	left   map[string]bool // functions to leave as they are
}

// read parses and checks the files.
func (v *version) read() {
	v.files = nil
	for _, s := range v.source {
		v.files = append(v.files, syntax.Parse(s[0], s[1]))
	}
	v.report = compile.Check(v.files)
}

// rename gives indices, variables and fields other names, whose alphabetical order is the opposite. It starts with a file.
func (v *version) rename(from int) {
	names, kept := map[string]bool{}, map[string]bool{"out": true, "pi": true, "inf": true}
	add := func(xs ...string) {
		for _, x := range xs {
			names[syntax.Letter(x)] = true
		}
	}
	for _, f := range v.files {
		kept[syntax.Module(f.Path)] = true
		for _, x := range f.Indices {
			add(x.ID)
		}
		for _, r := range f.Records {
			kept[r.ID] = true
			for _, p := range r.Fields {
				add(p.ID)
				for _, s := range p.Type.Slots {
					add(s.Name)
				}
			}
		}
		for _, fn := range f.Funcs {
			kept[fn.ID] = true
			for _, p := range fn.Params {
				add(p.ID)
			}
			for _, s := range fn.Slots() {
				add(s.Name)
			}
		}
	}
	v.blocks(func(fn *syntax.Func, b *syntax.Block) {
		for _, st := range b.Stmts {
			if a, ok := st.(*syntax.Assign); ok {
				for _, n := range a.Targets {
					add(n.ID)
				}
			}
			add(v.mentioned(content(st))...)
		}
		add(v.mentioned(b.Result)...)
	})
	other := func(x string) string {
		letter := syntax.Letter(x)
		if !names[letter] || kept[letter] {
			return x
		}
		turned := strings.Map(func(r rune) rune {
			switch {
			case 'a' <= r && r <= 'z':
				return 'a' + 'z' - r
			case 'A' <= r && r <= 'Z':
				return 'A' + 'Z' - r
			}
			return r
		}, letter)
		return turned + "_" + x[len(letter):]
	}
	all := func(text string) string { return words.ReplaceAllStringFunc(text, other) }
	for i := range v.source[from:] {
		v.source[from+i][1] = all(v.source[from+i][1])
	}
	v.opts.Grad = all(v.opts.Grad)
	v.opts.Dims, v.opts.Static, v.opts.Shapes = keys(v.opts.Dims, all), keys(v.opts.Static, all), keys(v.opts.Shapes, all)
	v.read()
}

func keys[T any](m map[string]T, to func(string) string) map[string]T {
	out := map[string]T{}
	for k, x := range m {
		out[to(k)] = x
	}
	return out
}

// named gives every step its own name, so that no expression contains another one.
func named(v *version) {
	n := 0
	v.blocks(func(fn *syntax.Func, b *syntax.Block) {
		var out []syntax.Stmt
		var split func(e syntax.Expr)
		split = func(e syntax.Expr) {
			for _, x := range inside(e) {
				row, isRow := (*x).(*syntax.Array)
				switch (*x).(type) {
				case nil, *syntax.Num, *syntax.Name:
					continue
				}
				split(*x)
				if isRow && row.Row {
					continue
				}
				n++
				name := syntax.Name{Pos: unique((*x).At(), n), ID: fmt.Sprint("step", n)}
				out = append(out, &syntax.Assign{Pos: name.Pos, Targets: []syntax.Name{name}, Value: *x})
				*x = &name
			}
		}
		for _, st := range b.Stmts {
			if a, ok := st.(*syntax.Assign); ok {
				split(a.Value)
			}
			out = append(out, st)
		}
		split(b.Result)
		b.Stmts = out
	})
}

// unique is a position that no other expression has.
func unique(p syntax.Pos, n int) syntax.Pos {
	p.Col, p.End = 1000+n, 1000+n
	return p
}

// reads tells whether an expression reads a variable, also in the bodies of loops.
func reads(e syntax.Expr, name string) (found bool) {
	each(e, func(x syntax.Expr) {
		n, ok := x.(*syntax.Name)
		found = found || ok && n.ID == name
	})
	return found
}

// unnamed writes the value of a variable wherever its block reads it. Bodies of loops and lengths still need the name.
func unnamed(v *version) {
	v.blocks(func(fn *syntax.Func, b *syntax.Block) {
		for i := 0; i < len(b.Stmts); i++ {
			a, ok := b.Stmts[i].(*syntax.Assign)
			if !ok || len(a.Targets) > 1 || a.Over != nil {
				continue
			}
			var put func(x *syntax.Expr)
			put = func(x *syntax.Expr) {
				if n, ok := (*x).(*syntax.Name); ok && n.ID == a.Targets[0].ID {
					*x = a.Value
				} else if *x != nil {
					for _, y := range inside(*x) {
						put(y)
					}
				}
			}
			left := false
			for _, st := range b.Stmts[i+1:] {
				if later, ok := st.(*syntax.Assign); ok {
					put(&later.Value)
				}
				left = left || reads(content(st), a.Targets[0].ID)
			}
			put(&b.Result)
			if !left && !reads(b.Result, a.Targets[0].ID) {
				b.Stmts = slices.Delete(b.Stmts, i, i+1)
				i--
			}
		}
	})
}

// reordered puts each line as far up as it can go, starting with the last one.
func reordered(v *version) {
	v.blocks(func(fn *syntax.Func, b *syntax.Block) {
		needs := func(later, st syntax.Stmt) bool {
			a, ok := st.(*syntax.Assign)
			_, check := later.(*syntax.Assert)
			return !ok || check || slices.ContainsFunc(a.Targets, func(n syntax.Name) bool { return reads(content(later), n.ID) })
		}
		var out []syntax.Stmt
		for left := b.Stmts; len(left) > 0; {
			i := len(left) - 1
			for slices.ContainsFunc(left[:i], func(st syntax.Stmt) bool { return needs(left[i], st) }) {
				i--
			}
			out, left = append(out, left[i]), slices.Delete(slices.Clone(left), i, i+1)
		}
		b.Stmts = out
	})
}

// extracted moves every line of a function to a helper, whose signature says what the checker knows about the variables.
func extracted(v *version) {
	n := 0
	for _, f := range v.files {
		for _, fn := range slices.Clone(f.Funcs) {
			if v.left[v.report.Homes.Key(fn.Name)] || slices.ContainsFunc(fn.Body.Stmts, func(st syntax.Stmt) bool { _, ok := st.(*syntax.Assert); return ok }) {
				continue // the helper would not know what an assertion says
			}
			var known []syntax.Name
			for _, p := range fn.Params {
				known = append(known, p.Name)
			}
			move := func(x *syntax.Expr) {
				switch (*x).(type) {
				case *syntax.Num, *syntax.Name, *syntax.Tuple, *syntax.Field:
					return
				}
				n++
				var params []string
				at := unique((*x).At(), n)
				call := &syntax.Call{Pos: at, Fn: syntax.Name{Pos: at, ID: fmt.Sprint("helper", n)}}
				for _, k := range known {
					if reads(*x, k.ID) {
						params = append(params, strings.TrimSuffix(syntax.Typed(k.ID, strings.TrimSuffix(v.report.Types[k.Pos], "float")), " : ")) // any numbers
						call.Args = append(call.Args, &syntax.Name{Pos: at, ID: k.ID})
					}
				}
				made := syntax.Parse(f.Path, strings.Repeat("\n", at.Line-1)+call.Fn.ID+"("+strings.Join(params, ", ")+") = 0\n")
				if len(made.Errors) > 0 {
					panic(made.Errors[0])
				}
				helper := made.Funcs[0]
				for _, t := range helper.Types() {
					for i, slot := range t.Slots {
						t.Slots[i].Many = slices.ContainsFunc(fn.Slots(), func(s syntax.Slot) bool { return s.Many && s.Name == slot.Name })
					}
				}
				helper.Body.Result = *x
				f.Funcs = append(f.Funcs, helper)
				*x = call
			}
			for _, st := range fn.Body.Stmts {
				a := st.(*syntax.Assign)
				move(&a.Value)
				known = append(known, a.Targets...)
			}
			move(&fn.Body.Result)
		}
	}
}

// words are names, with numbers and comments apart so that the e of 1e-5 is not one.
var words, word = regexp.MustCompile(`#.*|\d[\d.]*(e[+-]?\d+)?|\pL[\pL\d_]*['"]*`), regexp.MustCompile(`\pL[\pL\d_]*['"]*`)

// wrapped writes `for b:` in front of a line with b as its first index, if the line does not mention b.
func wrapped(v *version) {
	v.blocks(func(fn *syntax.Func, b *syntax.Block) {
		wrap := func(x *syntax.Expr) {
			typ := v.report.Exprs[*x]
			first := word.FindString(typ)
			many := slices.ContainsFunc(fn.Slots(), func(s syntax.Slot) bool { return s.Many && s.Name == first })
			if !strings.HasPrefix(typ, "["+first) || first == "" || many || slices.Contains(v.mentioned(*x), first) {
				return
			}
			at := (*x).At()
			*x = &syntax.For{Pos: at, Over: []string{first}, Sizes: []syntax.Expr{nil}, Body: &syntax.Block{Result: *x}}
		}
		for _, st := range b.Stmts {
			if a, ok := st.(*syntax.Assign); ok && a.Over == nil && len(a.Targets) == 1 {
				wrap(&a.Value)
			}
		}
		if _, ok := b.Result.(*syntax.Tuple); !ok {
			wrap(&b.Result)
		}
	})
}

// mentioned lists the indices that an expression names, also in calls that leave them out.
func (v *version) mentioned(e syntax.Expr) (out []string) {
	each(e, func(x syntax.Expr) {
		switch x := x.(type) {
		case *syntax.Name:
			out = append(out, x.ID)
		case *syntax.Contract:
			out = append(out, x.Over...)
		case *syntax.Array:
			out = append(out, x.Over...)
		case *syntax.Call:
			out = append(out, slices.Concat(slices.Concat(x.In...), slices.Concat(x.Out...))...)
			out = append(out, word.FindAllString(v.report.Calls[x].List, -1)...)
			if home := v.report.Homes.Home(x.Fn); home != nil {
				for _, fn := range home.Funcs {
					for _, s := range fn.Slots() {
						if v.report.Homes.Key(fn.Name) == v.report.Homes.Key(x.Fn) {
							out = append(out, s.Name)
						}
					}
				}
			}
		case *syntax.Reduce:
			out = append(out, x.Over...)
		case *syntax.For:
			out = append(out, x.Over...)
		case *syntax.Loop:
			out = append(out, x.Over)
		case *syntax.Gather:
			for _, it := range x.Items {
				out = append(out, it.Index)
			}
		case *syntax.Rename:
			for _, it := range x.Items {
				out = append(append(out, it.Old...), it.New...)
			}
		}
	})
	return out
}

var value, place, kind = regexp.MustCompile(`%[\w]+`), regexp.MustCompile(` loc\(#loc\d+\)`), regexp.MustCompile(`stablehlo\.\w+|@tensy\.[a-z]+`)

// meaning describes each result of a program by all operations that lead to it. It does not depend on their order, nor on names.
// It also counts the different operations of each kind.
func meaning(mlir string) (results []string, kinds map[string]int) {
	known, seen := map[string]string{}, map[string]bool{}
	kinds = map[string]int{}
	define := func(name, op string) {
		known[name] = digest(op)
		if !seen[known[name]] {
			seen[known[name]] = true
			kinds[kind.FindString(op)]++
		}
	}
	put := func(s string) string {
		return value.ReplaceAllStringFunc(s, func(x string) string { return cmp.Or(known[x], x) })
	}
	type region struct {
		name, text string
		args       int
	}
	var open []region
	main, _, _ := strings.Cut(mlir, "func.func private") // those have names that say what they do
	for _, line := range strings.Split(main, "\n") {
		line = strings.TrimSpace(place.ReplaceAllString(line, ""))
		name, op, defines := strings.Cut(line, " = ")
		name, _, _ = strings.Cut(name, ":")
		last := len(open) - 1
		switch {
		case strings.HasPrefix(line, "return"):
			return strings.Split(put(line), ", "), kinds
		case strings.HasPrefix(line, "^bb0"):
			for _, x := range value.FindAllString(line, -1) {
				known[x] = fmt.Sprintf("<%d.%d>", last, open[last].args)
				open[last].args++
			}
		case strings.HasPrefix(line, "})"):
			define(open[last].name, open[last].text+put(line))
			open = open[:last]
		case defines && strings.HasSuffix(line, "({"):
			open = append(open, region{name: name, text: put(op)})
		case defines:
			define(name, put(op))
		case last >= 0:
			open[last].text += put(line)
		}
	}
	panic("the program returns nothing")
}

func digest(s string) string {
	h := fnv.New64a()
	h.Write([]byte(s))
	return fmt.Sprintf("<%x>", h.Sum64())
}

// Fast operations, which a rewrite must not lose, and slow ones, which it must not add.
var fast, slow = []string{"stablehlo.convolution", "stablehlo.reduce_window", "@tensy.attention"}, []string{"stablehlo.gather", "stablehlo.scatter", "stablehlo.while", "stablehlo.sort", "stablehlo.dot_general"}

// ways are different ways to write one operation. Each has to become the fast one, with its gradient.
var ways = []struct {
	params, result, dims, static string
	op                           string
	forms                        []string
	misses                       []string // the same numbers without the fast operation
}{
	{"x[b p c], w[u c d]", "b p d", "b=2 p=9 u=3 c=2 d=3", "", "stablehlo.convolution", []string{
		"conv(x, w)",
		"(for p u: x[p=p + u - w.u // 2] * (0 ≤ p + u - w.u // 2 and p + u - w.u // 2 < x.p)) *{u c} w",
		"(for p u: x[p=p + u - 1] if 0 ≤ p + u - 1 < x.p else 0) *{u c} w",
		"(for p < x.p, u: [p: for p < 1: 0 * x[p=0], x, for p < 1: 0 * x[p=0]][p=p + u]) *{u c} w",
		"sum{u} for p u: (x[p=p + u - 1] if 0 ≤ p + u - 1 < x.p else 0) *c w",
		"sum{c} for p c: (for u: x[p=p + u - 1] if 0 ≤ p + u - 1 < x.p else 0) *u w",
		"(for p u: pick{s}(x{p → s}, p + u - 1)) *{u c} w",
	}, nil},
	{"y[n], x : [n]&i, k : int", "i", "n=12 i=5", "k=5", "stablehlo.scatter", []string{
		"for i < k: sum{n} y * (x == i)",
		"for i < k: sum{n} (y if x == i else 0)",
		"y *n (for i < k: x == i)",
		"(for i < k: 1 if x == i else 0) *n y",
	}, []string{
		"(sum{n} y * (for i < k, i' < k: 1 if i == i' else 0)[i=x]){i' → i}",
	}},
	{"q[b h p d], k[b h s d], v[b h s d]", "b h p d", "b=2 h=2 p=4 s=5 d=8", "", "@tensy.attention", []string{
		"attn(q, k, v)",
		"softmax{s}((q *d k) * q.d^(-0.5)) *s v",
		"softmax{s}((q / sqrt(q.d)) *d k) *s v",
		"v *s softmax{s}(for p s: q *d k / sqrt(q.d))",
	}, []string{
		"(exp((q *d k) / sqrt(q.d)) *s v) / sum{s} exp((q *d k) / sqrt(q.d))",
	}},
}

// wayOf is a program for one of the ways, with a loss.
func wayOf(params, result, form string) string {
	names := strings.Join(regexp.MustCompile(`\w+(\[| :)`).FindAllString(params, -1), ", ")
	names = strings.NewReplacer("[", "", " :", "").Replace(names)
	return fmt.Sprintf("index\n    b   : Batch\n    p s : Position\n    c d : Channel\n    u   : Offset\n\npick(x[p ...], at : int) = x[p=at] if 0 ≤ at and at < x.p else 0\n\nway(%s) → [%s] = %s\n\nloss(%s) = sum{%[2]s} (way(%[5]s) + 1)^2\n", params, result, form, params, names)
}

func TestWays(t *testing.T) {
	for _, w := range ways {
		var want [][]float64
		for i, form := range slices.Concat(w.forms, w.misses) {
			files := load(t, "", wayOf(w.params, w.result, form))
			first, _, _ := strings.Cut(w.params, "[")
			o := compile.Options{Float: "f64", Grad: first, Dims: parseDims(t, w.dims), Static: parseDims(t, w.static)}
			p := compiled(t, files, "loss", o)
			got := run(t, p, random(p, o.Dims, nil))
			if i == 0 {
				want = got
			}
			for j := range want {
				if !near(got[j], want[j]) {
					t.Errorf("%s: result %d is %v, not %v", form, j, got[j], want[j])
				}
			}
			o = compile.Options{Dims: o.Dims, Static: o.Static, GPU: true, CuDNN: true, Plan: planned(t, "*: storage bf16; compute bf16; accumulate f32")}
			m, err := compile.Compile(files, "way", o)
			if err != nil {
				t.Fatal(err)
			}
			if _, ops := meaning(m.MLIR); (ops[w.op] == 1) != (i < len(w.forms)) {
				t.Errorf("%s has %d %s\n%s", form, ops[w.op], w.op, m.MLIR)
			}
		}
	}
}

// However a program is written, it stays the same program, also in its gradient and with the fast operations of a GPU.
func TestRewrites(t *testing.T) {
	programs := slices.Clone(examples)
	for _, w := range ways {
		for _, form := range w.forms {
			first, _, _ := strings.Cut(w.params, "[")
			programs = append(programs, example{fn: "loss", grad: first, dims: w.dims, static: w.static, extra: wayOf(w.params, w.result, form)})
		}
	}
	for _, e := range programs {
		for _, r := range rewrites {
			t.Run(e.files+" "+e.fn+" "+r.name, func(t *testing.T) {
				t.Parallel()
				start := func() *version {
					v := &version{opts: compile.Options{Grad: e.grad, Dims: parseDims(t, e.dims), Static: parseDims(t, e.static), Shapes: e.shapes}}
					for _, n := range strings.Fields("stdlib " + e.files) {
						src, err := os.ReadFile("../../examples/" + n + ".tensy")
						if err != nil {
							t.Fatal(err)
						}
						v.source = append(v.source, [2]string{n + ".tensy", string(src)})
					}
					v.source = append(v.source, [2]string{"test.tensy", e.extra})
					v.read()
					return v
				}
				old, new := start(), start()
				fn, err := syntax.Find(old.files, e.fn)
				if err != nil {
					t.Fatal(err)
				}
				if old.report.Seeded[old.report.Homes.Key(fn.Name)] {
					t.Skip("its random numbers depend on names")
				}
				// The checker may refuse a rewrite, such as a helper that cannot see how long an index is. Leave those functions alone.
				left, all := map[string]bool{}, 0
				for again := true; again; {
					again = false
					new.left = left
					r.apply(new)
					for _, err := range compile.Check(new.files).Errors {
						if err.From != nil {
							err.Pos = *err.From
						}
						for _, f := range old.files {
							for _, fn := range f.Funcs {
								if key := old.report.Homes.Key(fn.Name); f.Path == err.File && fn.Line <= err.Line && err.Line <= fn.Last && !left[key] {
									left[key], again = true, true
								}
							}
						}
						if !again {
							t.Fatal(err)
						}
					}
					if again {
						new = start()
					}
				}
				for _, f := range old.files {
					all += len(f.Funcs)
				}
				if 10*len(left) > all {
					t.Errorf("the checker refuses %d of %d functions: %v", len(left), all, slices.Sorted(maps.Keys(left)))
				}
				for _, target := range []string{"CPU", "GPU", "GPU in 16 bits"} {
					program := func(v *version) *compile.Module {
						o := v.opts
						o.Float, o.GPU, o.CuDNN = "f64", target != "CPU", target != "CPU"
						if target == "GPU in 16 bits" {
							o.Float, o.Plan = "f32", planned(t, "*: storage bf16; compute bf16; accumulate f32")
						}
						m, err := compile.Compile(v.files, e.fn, o)
						if err != nil {
							t.Fatal(err)
						}
						return m
					}
					a, b := program(old), program(new)
					want, had := meaning(a.MLIR)
					got, has := meaning(b.MLIR)
					for _, op := range fast {
						if has[op] < had[op] {
							t.Errorf("%s: %d %s, not %d\n%s", target, has[op], op, had[op], e.extra)
						}
					}
					for _, op := range slow {
						if has[op] > had[op] {
							t.Errorf("%s: %d %s, not %d\n%s", target, has[op], op, had[op], e.extra)
						}
					}
					// An extra `for` can change the order of axes. Names decide where 16-bit numbers are rounded, so there is nothing to compare.
					if target == "GPU in 16 bits" || slices.Equal(got, want) {
						continue
					}
					if r.name != "a for around" {
						t.Errorf("%s: another program\n%s", target, difference(a.MLIR, b.MLIR))
					}
					p, q := loaded(t, a), loaded(t, b)
					in := random(p, old.opts.Dims, e.given)
					x, y := run(t, p, in), run(t, q, in)
					for i := range x {
						for j := range x[i] {
							// Rounding has grown to 2e-6 after the 1000 steps of `raced`.
							if math.Abs(y[i][j]-x[i][j]) > 1e-5*max(1, math.Abs(x[i][j])) {
								t.Fatalf("%s: %s is %v, not %v", target, p.Outputs[i].Path, y[i], x[i])
							}
						}
					}
				}
			})
		}
	}
}

// difference lists the operations that only one of two programs has, without the names of values.
func difference(a, b string) string {
	count := map[string]int{}
	for sign, text := range map[int]string{-1: a, 1: b} {
		for _, line := range strings.Split(text, "\n") {
			if _, op, ok := strings.Cut(place.ReplaceAllString(line, ""), " = stablehlo."); ok {
				count[value.ReplaceAllString(op, "%")] += sign
			}
		}
	}
	var out []string
	for _, op := range slices.Sorted(maps.Keys(count)) {
		if n := count[op]; n != 0 {
			out = append(out, fmt.Sprintf("%+d %s", n, op))
		}
	}
	return strings.Join(out, "\n")
}
