// Command tensy checks, runs and compiles Tensy programs.
package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"tensy/bind"
	"tensy/compile"
	"tensy/diagram"
	"tensy/format"
	"tensy/lsp"
	"tensy/precision"
	"tensy/repl"
	"tensy/schedule"
	"tensy/syntax"
)

const usage = `tensy runs named-index tensor programs with XLA

  tensy run     [-o OUT.npz] [--probe PATHS] [--schedule FILE] [--precision FILE] FILE... [x=DATA...]    run main
  tensy check   FILE...
  tensy shapes  FILE...
  tensy fmt     [-w | --check] [--lint] [--ascii] FILE...
  tensy diagram --fn F [--format ascii|mermaid|dot] FILE...
  tensy hlo     --fn F [OPTIONS] FILE...
  tensy repl    [--addr 127.0.0.1:8787]
  tensy bind    --fn F [OPTIONS] [--pkg NAME] FILE...    Go code that calls F
  tensy lsp     the language server, on standard input and output

DATA is numbers such as 0.1 or [[1, 2], [3, 4]], or a .csv, .npy or .npz file.

Options for compiling:
  --grad P             also return the gradient of F for its parameter P
  --dims b=4,p=64      length of each index
  --shapes w.k=3x4x8   shape of a single input, when a name has several lengths
  --static k=2         integer arguments fixed when compiling
  --probe f/x,**/ex    also return these inner values
  --schedule FILE      layouts and checkpointing
  --precision FILE     numerical formats
  --vjp                also take a gradient for each result, and return one for each parameter
  --split              compile forward (with residuals) and backward as separate modules (with --json)
  --f64                use f64 instead of f32
  --i32                integers have 32 bits outside, as in JAX
  --gpu                keep convolutions that only a CPU runs faster as products of matrices
  --remat              recompute loop steps in the backward pass
  --json               print inputs, outputs and StableHLO as JSON
  --summary            print lowered op counts, loop memory and warnings
  --inspect            print the choices made as JSON
  --dump-schedule      print the choices made as a schedule`

func fatal(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}

func read(paths []string) []*syntax.File {
	if len(paths) == 0 {
		fatal(errors.New("name at least one .tensy file"))
	}
	var files []*syntax.File
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			fatal(err)
		}
		files = append(files, syntax.Parse(p, string(src)))
	}
	return files
}

// checked reads files, the standard library and the files that they name, and stops at errors.
// own are the files that were named on the command line.
func checked(paths []string) (files, own []*syntax.File, report *compile.Report) {
	own = read(paths)
	files = syntax.Complete(own, os.ReadFile)
	report = compile.Check(files)
	for _, e := range report.Errors {
		if e.Missing != nil && !strings.Contains(e.Msg, ". ") {
			e.Msg += syntax.FindHomes(append(neighbors(e.Missing.File), files...)).Hint(*e.Missing)
		}
		fmt.Fprintln(os.Stderr, e)
	}
	if len(report.Errors) > 0 {
		os.Exit(1)
	}
	return files, own, report
}

// neighbors reads the files in the folder of another one, to say where a missing name is.
func neighbors(path string) (files []*syntax.File) {
	paths, _ := filepath.Glob(filepath.Join(filepath.Dir(path), "*.tensy"))
	for _, p := range paths {
		if src, err := os.ReadFile(p); err == nil {
			files = append(files, syntax.Parse(p, string(src)))
		}
	}
	return files
}

// items splits a=1,b=2.
func items(list string) [][2]string {
	var out [][2]string
	for _, part := range strings.Split(list, ",") {
		if part = strings.TrimSpace(part); part != "" {
			k, v, ok := strings.Cut(part, "=")
			if !ok {
				fatal(fmt.Errorf("expected name=value, not %q", part))
			}
			out = append(out, [2]string{k, v})
		}
	}
	return out
}

func number(text string) int64 {
	n, err := strconv.ParseInt(text, 10, 64)
	if err != nil {
		fatal(fmt.Errorf("%q is not an integer", text))
	}
	return n
}

func numbers(list string) map[string]int64 {
	out := map[string]int64{}
	for _, kv := range items(list) {
		out[kv[0]] = number(kv[1])
	}
	return out
}

// outside holds the flags that refer to a program by its paths: what to log, how to run it and how to round.
type outside struct{ probe, schedule, precision *string }

func newOutside(f *flag.FlagSet) outside {
	return outside{f.String("probe", "", ""), f.String("schedule", "", ""), f.String("precision", "", "")}
}

func (x outside) add(o *compile.Options) {
	o.Probes = probes(*x.probe)
	parse := func(path string, use func(src string) error) {
		if path == "" {
			return
		}
		src, err := os.ReadFile(path)
		if err != nil {
			fatal(err)
		}
		if err := use(string(src)); err != nil {
			fatal(fmt.Errorf("%s: %w", path, err))
		}
	}
	parse(*x.schedule, func(src string) (err error) { o.Schedule, err = schedule.Parse(src); return })
	parse(*x.precision, func(src string) (err error) { o.Precision, err = precision.Parse(src); return })
}

// job is one compilation described by flags.
type job struct {
	*flag.FlagSet
	outside
	fn, grad, dims, shapes, static *string
	f64, remat, vjp, split, i32, gpu *bool
	files                            []*syntax.File // set by compile
}

func newJob(name string) *job {
	f := flag.NewFlagSet(name, flag.ExitOnError)
	return &job{f, newOutside(f), f.String("fn", "", ""), f.String("grad", "", ""), f.String("dims", "", ""), f.String("shapes", "", ""), f.String("static", "", ""),
		f.Bool("f64", false, ""), f.Bool("remat", false, ""), f.Bool("vjp", false, ""), f.Bool("split", false, ""), f.Bool("i32", false, ""), f.Bool("gpu", false, ""), nil}
}

func (j *job) options() compile.Options {
	if *j.fn == "" {
		fatal(errors.New("name the function to compile with --fn"))
	}
	o := compile.Options{Grad: *j.grad, Dims: numbers(*j.dims), Static: numbers(*j.static), Shapes: map[string][]int64{}, Float: "f32", Remat: *j.remat, VJP: *j.vjp, Split: *j.split, Short: *j.i32, GPU: *j.gpu}
	for _, kv := range items(*j.shapes) {
		o.Shapes[kv[0]] = []int64{}
		for _, d := range strings.FieldsFunc(kv[1], func(r rune) bool { return r == 'x' }) {
			o.Shapes[kv[0]] = append(o.Shapes[kv[0]], number(d))
		}
	}
	if (o.VJP || o.Split) && o.Grad != "" {
		fatal(errors.New("--grad and --vjp/--split cannot be used together"))
	}
	if o.VJP && o.Split {
		fatal(errors.New("--vjp and --split cannot be used together"))
	}
	if *j.f64 {
		o.Float = "f64"
	}
	j.outside.add(&o)
	return o
}

func (j *job) compile(o compile.Options) *compile.Module {
	j.files, _, _ = checked(j.Args())
	return compiled(j.files, *j.fn, o)
}

func compiled(files []*syntax.File, fn string, o compile.Options) *compile.Module {
	m, err := compile.Compile(files, fn, o)
	if err != nil {
		fatal(err)
	}
	for _, p := range m.UnmatchedProbes {
		fmt.Fprintf(os.Stderr, "warning: probe %q matches nothing%s\n", p, syntax.FindHomes(files).PathHint(p))
	}
	return m
}

// probes splits f/x,f/y[i=0,j=1] at the commas outside brackets.
func probes(list string) []string {
	inside := false
	return strings.FieldsFunc(list, func(r rune) bool {
		inside = r == '[' || inside && r != ']'
		return r == ',' && !inside
	})
}

// bundle is what `tensy hlo --json` prints so a host gets metadata and MLIR in one compile.
type bundle struct {
	In              []compile.Leaf
	Out             []compile.Leaf
	Results         int
	MLIR            string
	UnmatchedProbes []string `json:",omitempty"`
	Backward        *bundle  `json:",omitempty"`
}

func toBundle(m *compile.Module) *bundle {
	b := &bundle{In: m.Inputs, Out: m.Outputs, Results: m.Results, MLIR: m.MLIR, UnmatchedProbes: m.UnmatchedProbes}
	if m.Backward != nil {
		b.Backward = toBundle(m.Backward)
	}
	return b
}

func (j *job) emitJSON() {
	m := j.compile(j.options())
	if err := json.NewEncoder(os.Stdout).Encode(toBundle(m)); err != nil {
		fatal(err)
	}
}

// snapshot is what --inspect prints. Inputs maps each source file to its hash.
type snapshot struct {
	Entry, Host  string
	Inputs       map[string]string
	In, Out      []compile.Leaf
	Bindings     []compile.Binding
	Schedule     map[string]schedule.Decision
	Precision    string `json:",omitempty"`
	ScheduleFile string `json:",omitempty"`
}

func (j *job) inspect() {
	o := j.options()
	o.Inspection = &compile.Inspection{}
	m := j.compile(o)
	s := snapshot{Entry: *j.fn, Host: o.Float, Inputs: map[string]string{}, In: m.Inputs, Out: m.Outputs, Schedule: o.Inspection.Schedule}
	hash := func(path string) string {
		if path == "" {
			return ""
		}
		full, err := filepath.Abs(path)
		if err != nil {
			fatal(err)
		}
		src, err := os.ReadFile(path)
		if err != nil {
			fatal(err)
		}
		s.Inputs[full] = fmt.Sprintf("%x", sha256.Sum256(src))
		return full
	}
	full := map[string]string{}
	for _, f := range j.files {
		if f.Path != syntax.Library { // the one inside the command
			full[f.Path] = hash(f.Path)
		}
	}
	s.Precision, s.ScheduleFile = hash(*j.precision), hash(*j.schedule)
	for _, b := range o.Inspection.Bindings {
		b.Source = full[b.Source]
		s.Bindings = append(s.Bindings, b)
	}
	out := json.NewEncoder(os.Stdout)
	out.SetIndent("", "  ")
	out.Encode(s)
}

func reformat(args []string) {
	f := flag.NewFlagSet("fmt", flag.ExitOnError)
	write, check := f.Bool("w", false, "write the result to the files"), f.Bool("check", false, "only fail if a file is not formatted")
	lint, ascii := f.Bool("lint", false, "report unusual names"), f.Bool("ascii", false, "write -> <= >= != instead of → ≤ ≥ ≠")
	f.Parse(args)
	failed := false
	for _, p := range f.Args() {
		src, err := os.ReadFile(p)
		if err != nil {
			fatal(err)
		}
		out := format.Source(string(src), *ascii)
		if *lint {
			for _, w := range format.Lint(syntax.Parse(p, out)) {
				fmt.Fprintln(os.Stderr, w)
			}
		}
		switch changed := out != string(src); {
		case *check && changed:
			fmt.Fprintf(os.Stderr, "%s: needs formatting\n", p)
			failed = true
		case *write && changed:
			if err := os.WriteFile(p, []byte(out), 0o644); err != nil {
				fatal(err)
			}
		case !*check && !*write:
			fmt.Print(out)
		}
	}
	if failed {
		os.Exit(1)
	}
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	args := os.Args[2:]
	switch os.Args[1] {
	case "check":
		_, own, _ := checked(args)
		types, funcs := 0, 0
		for _, f := range own {
			types, funcs = types+len(f.Records), funcs+len(f.Funcs)
		}
		fmt.Printf("ok: %d files, %d types, %d functions\n", len(args), types, funcs)
	case "shapes":
		_, own, report := checked(args)
		for _, f := range own {
			for _, fn := range f.Funcs {
				fmt.Println(report.Shown[report.Homes.Key(fn.Name)])
			}
		}
	case "fmt":
		reformat(args)
	case "diagram":
		f := flag.NewFlagSet("diagram", flag.ExitOnError)
		fn, style := f.String("fn", "", ""), f.String("format", "ascii", "")
		f.Parse(args)
		files, _, report := checked(f.Args())
		g, err := diagram.Build(files, report, *fn)
		if err != nil {
			fatal(err)
		}
		draw := map[string]func() string{"ascii": g.ASCII, "mermaid": g.Mermaid, "dot": g.DOT}[*style]
		if draw == nil {
			fatal(fmt.Errorf("the format is ascii, mermaid or dot, not %q", *style))
		}
		fmt.Print(draw())
	case "hlo":
		j := newJob("hlo")
		inspect, dump, asJSON, summary := j.Bool("inspect", false, ""), j.Bool("dump-schedule", false, ""), j.Bool("json", false, ""), j.Bool("summary", false, "")
		j.Parse(args)
		modes := 0
		for _, on := range []bool{*inspect, *dump, *asJSON, *summary} {
			if on {
				modes++
			}
		}
		if modes > 1 {
			fatal(errors.New("--inspect, --dump-schedule, --json and --summary cannot be used together"))
		}
		if *j.split && !*asJSON {
			fatal(errors.New("--split needs --json"))
		}
		switch {
		case *inspect:
			j.inspect()
		case *dump:
			fmt.Print(j.compile(j.options()).Schedule)
		case *asJSON:
			j.emitJSON()
		case *summary:
			fmt.Print(j.compile(j.options()).Summary)
		default:
			fmt.Print(j.compile(j.options()).MLIR)
		}
	case "run":
		run(args)
	case "repl":
		f := flag.NewFlagSet("repl", flag.ExitOnError)
		addr := f.String("addr", "127.0.0.1:8787", "address or port")
		f.Parse(args)
		if !strings.Contains(*addr, ":") {
			*addr = "127.0.0.1:" + *addr
		}
		ln, err := net.Listen("tcp", *addr)
		if err != nil {
			fatal(err)
		}
		s, err := repl.NewServer()
		if err != nil {
			fatal(err)
		}
		fmt.Printf("Tensy REPL on http://%s (Ctrl-C to stop)\n", ln.Addr())
		fatal(http.Serve(ln, s.Handler()))
	case "lsp":
		if err := lsp.Serve(os.Stdin, os.Stdout); err != nil {
			fatal(err)
		}
	case "bind":
		j := newJob("bind")
		pkg := j.String("pkg", "tensybind", "")
		j.Parse(args)
		if *j.i32 {
			fatal(errors.New("Go code uses integers of 64 bits, so --i32 is only for hlo"))
		}
		code, err := bind.Generate(j.compile(j.options()), *j.fn, *pkg)
		if err != nil {
			fatal(err)
		}
		fmt.Print(code)
	default:
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
}
