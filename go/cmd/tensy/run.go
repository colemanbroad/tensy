package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"golang.org/x/term"

	"tensy/compile"
	"tensy/data"
	"tensy/pjrt"
	"tensy/syntax"
)

// inputs sorts arguments into source files and values such as x=points.npy, lr=0.1 or an .npz file of several.
// named lists the inputs that were given one at a time.
func inputs(args []string) (paths, named []string, in map[string]data.Array) {
	in = map[string]data.Array{}
	for _, arg := range args {
		name, value, ok := strings.Cut(arg, "=")
		if !ok && filepath.Ext(arg) == ".tensy" {
			paths = append(paths, arg)
			continue
		}
		if !ok && filepath.Ext(arg) == ".npz" {
			name, value = "", arg
		} else if !ok {
			fatal(fmt.Errorf("%q is neither a .tensy file nor an input such as x=points.npy or lr=0.1", arg))
		}
		arrays, err := data.Read(value)
		if err != nil {
			fatal(err)
		}
		for k, a := range arrays {
			in[strings.Trim(name+"."+k, ".")] = a // w=weights.npz fills the fields of w
		}
		if _, single := arrays[""]; single {
			named = append(named, name)
		}
	}
	return paths, named, in
}

// fields lists the tensors in a parameter, such as w.k and w.b.
func fields(files []*syntax.File, path string, t *syntax.Type) (out []string) {
	for _, f := range files {
		for _, r := range f.Records {
			if t != nil && r.ID == t.Elem {
				for _, p := range r.Fields {
					out = append(out, fields(files, path+"."+p.ID, p.Type)...)
				}
				return out
			}
		}
	}
	return []string{path}
}

// run compiles main for the shapes of its inputs, executes it and prints what it returns.
func run(args []string) {
	f := flag.NewFlagSet("run", flag.ExitOnError)
	save, x := f.String("o", "", ""), newOutside(f)
	f.Parse(args)
	paths, named, in := inputs(f.Args())
	files, own, _ := checked(paths)
	var main *syntax.Func
	for _, f := range own {
		for _, fn := range f.Funcs {
			if fn.ID == "main" && main == nil {
				main = fn
			}
		}
	}
	if main == nil {
		fatal(fmt.Errorf("%s has no function main to run", strings.Join(paths, ", ")))
	}
	o := compile.Options{Static: map[string]int64{}, Shapes: map[string][]int64{}}
	x.add(&o)
	for _, p := range main.Params {
		for _, path := range fields(files, p.ID, p.Type) {
			a, ok := in[path]
			if !ok {
				fatal(fmt.Errorf("main needs a value for %s, such as %s=data.npy, %s=data.csv or %s=0.1", path, path, path, path))
			}
			named = slices.DeleteFunc(named, func(n string) bool { return n == path })
			if p.Type != nil && p.Type.Elem == "int" && !p.Type.Shaped && len(a.Dims) == 0 {
				whole(path, a)
				o.Static[path] = int64(a.Data[0]) // lengths can depend on it
			} else {
				o.Shapes[path] = a.Dims
			}
		}
	}
	if len(named) > 0 {
		fatal(fmt.Errorf("main has no input %s", named[0]))
	}
	m := compiled(files, "main", o)
	values := map[string][]float64{}
	for _, l := range m.Inputs {
		if values[l.Path] = in[l.Path].Data; l.DType == "i64" {
			whole(l.Path, in[l.Path])
		}
	}
	client, err := pjrt.NewClient("cpu")
	if err != nil {
		fatal(err)
	}
	p, err := pjrt.Load(client, m)
	if err != nil {
		fatal(err)
	}
	results, err := p.Run(values)
	if err != nil {
		fatal(err)
	}
	var names []string
	var arrays []data.Array
	out := screen()
	for i, l := range m.Outputs {
		a := data.Array{Dims: l.Dims, Data: results[i], DType: l.DType}
		names, arrays = append(names, title(main, l.Path)), append(arrays, a)
		if len(m.Outputs) > 1 && len(l.Dims) == 0 {
			fmt.Print(names[i], " ")
		} else if len(m.Outputs) > 1 {
			shape := make([]string, len(l.Dims))
			for j, d := range l.Dims {
				shape[j] = fmt.Sprintf("%s=%d", l.Axes[j], d)
			}
			fmt.Printf("%s [%s]\n", names[i], strings.Join(shape, " "))
		}
		if n, picture := a.Film(l.Axes, out); n > 0 {
			play(n, picture)
		} else {
			fmt.Println(a.String(l.Axes, out))
		}
	}
	if *save != "" {
		if err := data.Write(*save, names, arrays); err != nil {
			fatal(err)
		}
	}
}

// screen finds out what the terminal can show. A file or pipe gets numbers, unless CLICOLOR_FORCE is set.
func screen() data.Screen {
	width, height, err := term.GetSize(int(os.Stdout.Fd()))
	switch b1, b2 := err == nil, os.Getenv("CLICOLOR_FORCE") != ""; {
	case !b1 && !b2:
		return data.Screen{Width: 120}
	case b2 && !b1:
		return data.Screen{Width: 120, Colors: 1 << 24}
	case os.Getenv("TERM") == "dumb":
		return data.Screen{Width: width}
	case os.Getenv("NO_COLOR") != "":
		return data.Screen{Width: width, Height: height}
	case os.Getenv("COLORTERM") == "":
		return data.Screen{Width: width, Height: height, Colors: 256}
	}
	return data.Screen{Width: width, Height: height, Colors: 1 << 24}
}

func whole(name string, a data.Array) {
	if slices.ContainsFunc(a.Data, func(x float64) bool { return x != math.Trunc(x) }) {
		fatal(fmt.Errorf("%s needs whole numbers", name))
	}
}

// title names a result after its field or the variable that main returns, and a probed value after its path.
func title(main *syntax.Func, path string) string {
	if at, ok := strings.CutPrefix(path, "probe:"); ok {
		return at
	}
	returned := map[string]syntax.Expr{"out": main.Body.Result}
	if t, ok := main.Body.Result.(*syntax.Tuple); ok {
		for i, x := range t.Items {
			returned[fmt.Sprintf("out_%d", i)] = x
		}
	}
	first, rest, inside := strings.Cut(path, ".")
	if n, ok := returned[first].(*syntax.Name); ok {
		return strings.TrimSuffix(n.ID+"."+rest, ".")
	} else if inside && first == "out" {
		return rest
	}
	return path
}
