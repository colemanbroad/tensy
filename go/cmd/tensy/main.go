package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"tensy/ad"
	"tensy/bind"
	"tensy/check"
	"tensy/diagram"
	"tensy/format"
	"tensy/precision"
	"tensy/repl"
	"tensy/schedule"
	"tensy/stablehlo"
)

func usage() {
	fmt.Fprintln(os.Stderr, `tensy — zero-Python Tensy compiler (Go -> StableHLO -> OpenXLA)

Usage:
  tensy check   FILE...
  tensy fmt     [-w | --check] [--lint] [--ascii] FILE...
  tensy shapes  FILE...
  tensy ad      [--expand | --fn FN --wrt WRT] [--remat] FILE...
  tensy hlo     --fn FN [--dims k=v,...] [--static k=v,...] [--probe p1,p2] [--schedule FILE] [--dump-schedule | --inspect] [--precision FILE] [--f64] [--expand] [--remat] FILE...
  tensy bind    --fn FN [--pkg PKG] [--dims k=v,...] [--static k=v,...] [--probe p1,p2] [--precision FILE] [--f64] [-o out.go] FILE...
  tensy diagram --fn FN [--format mermaid|dot|ascii] FILE...
  tensy repl    [--addr 127.0.0.1:8787] [--stdlib PATH]`)
	os.Exit(2)
}

func readFiles(paths []string) []check.SourceFile {
	if len(paths) == 0 {
		usage()
	}
	files := make([]check.SourceFile, 0, len(paths))
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		files = append(files, check.SourceFile{Path: p, Src: string(b)})
	}
	return files
}

func parseKV(s string) map[string]int64 {
	out := map[string]int64{}
	if strings.TrimSpace(s) == "" {
		return out
	}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		kv := strings.SplitN(part, "=", 2)
		if len(kv) != 2 {
			fmt.Fprintf(os.Stderr, "invalid key=val %q\n", part)
			os.Exit(2)
		}
		v, err := strconv.ParseInt(strings.TrimSpace(kv[1]), 10, 64)
		if err != nil {
			fmt.Fprintf(os.Stderr, "invalid int in %q: %v\n", part, err)
			os.Exit(2)
		}
		out[strings.TrimSpace(kv[0])] = v
	}
	return out
}

func printDiags(diags []check.Diag) {
	for _, d := range diags {
		fmt.Fprintf(os.Stderr, "%s:%d:%d: %s: %s\n", d.Path, d.Line, d.Col, d.Severity, d.Message)
	}
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	cmd := os.Args[1]
	args := os.Args[2:]

	switch cmd {
	case "check":
		files := readFiles(args)
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			printDiags(an.Diags)
			os.Exit(1)
		}
		fmt.Printf("ok: %d files, %d types, %d functions\n", len(files), len(an.Types), len(an.Funcs))

	case "fmt":
		fs := flag.NewFlagSet("fmt", flag.ExitOnError)
		write := fs.Bool("w", false, "write formatted result back to source files")
		checkOnly := fs.Bool("check", false, "exit non-zero if any file is not canonically formatted")
		lint := fs.Bool("lint", false, "print naming-convention lint warnings")
		ascii := fs.Bool("ascii", false, "keep ASCII operators (in, ->, <=, >=, !=) instead of Unicode")
		_ = fs.Parse(args)
		paths := fs.Args()
		if len(paths) == 0 {
			usage()
		}
		unformatted := 0
		for _, p := range paths {
			b, err := os.ReadFile(p)
			if err != nil {
				fmt.Fprintf(os.Stderr, "error: %v\n", err)
				os.Exit(1)
			}
			src := string(b)
			out := format.Source(src)
			if *ascii {
				out = format.SourceASCII(src)
			}
			if *lint {
				for _, w := range format.Lint(p, out) {
					fmt.Fprintln(os.Stderr, w.String())
				}
			}
			if *checkOnly {
				if out != src {
					fmt.Fprintf(os.Stderr, "%s: needs formatting\n", p)
					unformatted++
				}
			} else if *write {
				if out != src {
					if err := os.WriteFile(p, []byte(out), 0o644); err != nil {
						fmt.Fprintf(os.Stderr, "write %s: %v\n", p, err)
						os.Exit(1)
					}
				}
			} else {
				fmt.Print(out)
			}
		}
		if *checkOnly && unformatted > 0 {
			os.Exit(1)
		}

	case "shapes":
		files := readFiles(args)
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			printDiags(an.Diags)
			os.Exit(1)
		}
		var fnames []string
		for k := range an.Funcs {
			fnames = append(fnames, k)
		}
		sort.Strings(fnames)
		for _, fn := range fnames {
			fi := an.Funcs[fn]
			var ps []string
			for i, p := range fi.Node.Params {
				sh := &check.Shape{
					Axes:        fi.ParamShapes[i].Axes,
					HasEllipsis: fi.ParamShapes[i].HasEllipsis,
					Elem:        fi.ParamShapes[i].Elem,
				}
				ps = append(ps, fmt.Sprintf("%s:%s", p.Name, sh.Format()))
			}
			ret := "<unknown>"
			if fi.ReturnShape != nil {
				ret = fi.ReturnShape.Format()
			}
			fmt.Printf("%s(%s) -> %s\n", fn, strings.Join(ps, ", "), ret)
		}

	case "ad":
		fs := flag.NewFlagSet("ad", flag.ExitOnError)
		fn := fs.String("fn", "", "function to differentiate")
		wrt := fs.String("wrt", "", "comma-separated wrt parameter names")
		expand := fs.Bool("expand", false, "expand grad and value_and_grad calls in source")
		remat := fs.Bool("remat", false, "use activation checkpointing (recompute scan forward instead of saving residuals)")
		_ = fs.Parse(args)
		files := readFiles(fs.Args())
		opts := ad.Options{Remat: *remat}
		if *expand || *fn == "" {
			out, err := ad.ExpandGradsWithOptions(files, opts)
			if err != nil {
				fmt.Fprintf(os.Stderr, "ad error: %v\n", err)
				os.Exit(1)
			}
			// Print the last file (typically the model file, after stdlib)
			fmt.Print(out[len(out)-1].Src)
			return
		}
		if strings.TrimSpace(*wrt) == "" {
			fmt.Fprintln(os.Stderr, "error: --wrt required when --fn is given")
			os.Exit(2)
		}
		src, err := ad.DifferentiateWithOptions(files, *fn, strings.TrimSpace(*wrt), "auto", opts)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ad error: %v\n", err)
			os.Exit(1)
		}
		fmt.Println(src)

	case "hlo":
		fs := flag.NewFlagSet("hlo", flag.ExitOnError)
		fn := fs.String("fn", "", "entry function name")
		dims := fs.String("dims", "", "comma-separated dim sizes, e.g. b=4,pos=32,dim=64")
		statics := fs.String("static", "", "comma-separated static int args, e.g. k=2,cap=16")
		probes := fs.String("probe", "", "comma-separated external probe path patterns, e.g. gpt2/xl,**/softmax/ex")
		schedFile := fs.String("schedule", "", "optional path to an external .sched schedule file")
		inspect := fs.Bool("inspect", false, "print a JSON snapshot of resolved policies and binding shapes")
		dumpSched := fs.Bool("dump-schedule", false, "print the editable default schedule lockfile instead of MLIR")
		prec := fs.String("precision", "", "path to a .prec numerical policy")
		f64 := fs.Bool("f64", false, "use f64 for host tensors and default arithmetic")
		expand := fs.Bool("expand", false, "run source-to-source AD expansion before lowering")
		remat := fs.Bool("remat", false, "use activation checkpointing in AD expansion")
		_ = fs.Parse(args)
		if *fn == "" {
			fmt.Fprintln(os.Stderr, "error: --fn is required")
			os.Exit(2)
		}
		var report *snapshot
		if *inspect {
			if *dumpSched {
				fmt.Fprintln(os.Stderr, "--inspect and --dump-schedule are mutually exclusive")
				os.Exit(2)
			}
			report = &snapshot{Inspection: &stablehlo.Inspection{}, Entry: *fn, Inputs: map[string]string{}}
		}
		var sched *schedule.Schedule
		if *schedFile != "" {
			sb, err := os.ReadFile(*schedFile)
			if err != nil {
				fmt.Fprintf(os.Stderr, "read schedule %s: %v\n", *schedFile, err)
				os.Exit(1)
			}
			if report != nil {
				report.ScheduleFile = report.input(*schedFile, string(sb))
			}
			sched, err = schedule.Parse(string(sb))
			if err != nil {
				fmt.Fprintf(os.Stderr, "schedule error: %v\n", err)
				os.Exit(1)
			}
		}
		useRemat := *remat
		if sched != nil {
			if r, ok := sched.RematFor(*fn); ok {
				useRemat = r
			}
		}
		files := readFiles(fs.Args())
		originals := files
		if *expand {
			var err error
			files, err = ad.ExpandGradsWithOptions(files, ad.Options{Remat: useRemat})
			if err != nil {
				fmt.Fprintf(os.Stderr, "ad error: %v\n", err)
				os.Exit(1)
			}
		}
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			printDiags(an.Diags)
			os.Exit(1)
		}
		dt := "f32"
		if *f64 {
			dt = "f64"
		}
		var probeList []string
		for _, p := range strings.Split(*probes, ",") {
			if p = strings.TrimSpace(p); p != "" {
				probeList = append(probeList, p)
			}
		}
		var inspection *stablehlo.Inspection
		if report != nil {
			inspection = report.Inspection
			report.Host = dt
		}
		mod, err := stablehlo.Compile(an, *fn, stablehlo.Options{
			Inspection: inspection,
			FloatDType: dt,
			Precision:  readPrecision(*prec, report),
			Dims:       parseKV(*dims),
			StaticArgs: parseKV(*statics),
			Probes:     probeList,
			Schedule:   sched,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "stablehlo error: %v\n", err)
			os.Exit(1)
		}
		for _, u := range mod.UnmatchedProbes {
			fmt.Fprintf(os.Stderr, "warning: probe pattern %q matched no binding\n", u)
		}
		for _, n := range mod.Notes {
			fmt.Fprintf(os.Stderr, "note: %s\n", n)
		}
		if report != nil {
			report.Notes = mod.Notes
			if err := report.write(originals, sched, *expand, useRemat); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		} else if *dumpSched {
			fmt.Print(mod.DefaultSchedule)
		} else {
			fmt.Print(mod.MLIR)
		}

	case "bind":
		fs := flag.NewFlagSet("bind", flag.ExitOnError)
		fn := fs.String("fn", "", "entry function name")
		pkg := fs.String("pkg", "tensybind", "generated Go package name")
		dims := fs.String("dims", "", "comma-separated dim sizes")
		statics := fs.String("static", "", "comma-separated static int args")
		probes := fs.String("probe", "", "comma-separated external probe patterns")
		prec := fs.String("precision", "", "path to a .prec numerical policy")
		f64 := fs.Bool("f64", false, "use f64 for host tensors and default arithmetic")
		outFile := fs.String("o", "", "output .go file path (stdout if omitted)")
		_ = fs.Parse(args)
		if *fn == "" {
			fmt.Fprintln(os.Stderr, "error: --fn is required")
			os.Exit(2)
		}
		files := readFiles(fs.Args())
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			printDiags(an.Diags)
			os.Exit(1)
		}
		dt := "f32"
		if *f64 {
			dt = "f64"
		}
		var probeList []string
		for _, p := range strings.Split(*probes, ",") {
			if p = strings.TrimSpace(p); p != "" {
				probeList = append(probeList, p)
			}
		}
		code, err := bind.Generate(an, bind.Options{
			Package:    *pkg,
			EntryFn:    *fn,
			FloatDType: dt,
			Precision:  readPrecision(*prec, nil),
			Dims:       parseKV(*dims),
			Statics:    parseKV(*statics),
			Probes:     probeList,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "bind error: %v\n", err)
			os.Exit(1)
		}
		if *outFile != "" {
			if err := os.WriteFile(*outFile, []byte(code), 0o644); err != nil {
				fmt.Fprintf(os.Stderr, "write %s: %v\n", *outFile, err)
				os.Exit(1)
			}
		} else {
			fmt.Print(code)
		}

	case "diagram":
		fs := flag.NewFlagSet("diagram", flag.ExitOnError)
		fn := fs.String("fn", "", "function to render")
		format := fs.String("format", "ascii", "output format: ascii, mermaid, or dot")
		_ = fs.Parse(args)
		if *fn == "" {
			fmt.Fprintln(os.Stderr, "error: --fn is required")
			os.Exit(2)
		}
		files := readFiles(fs.Args())
		an := check.Analyze(files)
		if len(an.Diags) > 0 {
			printDiags(an.Diags)
			os.Exit(1)
		}
		g, err := diagram.Build(an, *fn)
		if err != nil {
			fmt.Fprintf(os.Stderr, "diagram error: %v\n", err)
			os.Exit(1)
		}
		switch *format {
		case "mermaid":
			fmt.Print(g.RenderMermaid())
		case "dot":
			fmt.Print(g.RenderDOT())
		case "ascii":
			fmt.Print(g.RenderASCII())
		default:
			fmt.Fprintf(os.Stderr, "unknown format %q (use ascii, mermaid, or dot)\n", *format)
			os.Exit(2)
		}

	case "repl":
		fs := flag.NewFlagSet("repl", flag.ExitOnError)
		addr := fs.String("addr", "127.0.0.1:8787", "HTTP listen port or address (e.g. 8787, :8787, 127.0.0.1:8787)")
		stdlib := fs.String("stdlib", "", "optional path to stdlib.tensy (auto-detected if omitted)")
		_ = fs.Parse(args)
		listenAddr := strings.TrimSpace(*addr)
		network := "tcp"
		if listenAddr == "" {
			listenAddr = "127.0.0.1:8787"
			network = "tcp4"
		} else if _, err := strconv.Atoi(listenAddr); err == nil {
			listenAddr = "127.0.0.1:" + listenAddr
			network = "tcp4"
		} else if strings.HasPrefix(listenAddr, ":") {
			listenAddr = "127.0.0.1" + listenAddr
			network = "tcp4"
		} else if strings.HasPrefix(listenAddr, "127.0.0.1:") || strings.HasPrefix(listenAddr, "localhost:") {
			network = "tcp4"
		}
		ln, err := net.Listen(network, listenAddr)
		if err != nil {
			fmt.Fprintf(os.Stderr, "repl bind error (%s): %v\n", listenAddr, err)
			os.Exit(1)
		}
		srv, err := repl.NewServer(*stdlib)
		if err != nil {
			_ = ln.Close()
			fmt.Fprintf(os.Stderr, "repl init error: %v\n", err)
			os.Exit(1)
		}
		defer srv.Close()

		httpSrv := &http.Server{Handler: srv.Handler()}
		url := "http://" + ln.Addr().String()
		fmt.Printf("Tensy visual Web REPL listening on %s (OpenXLA PJRT CPU ready, Ctrl-C to stop)\n", url)

		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
		go func() {
			<-sigCh
			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			_ = httpSrv.Shutdown(ctx)
		}()
		if err := httpSrv.Serve(ln); err != nil && err != http.ErrServerClosed {
			fmt.Fprintf(os.Stderr, "repl server error: %v\n", err)
			os.Exit(1)
		}

	default:
		usage()
	}
}

func readPrecision(path string, report *snapshot) *precision.Policy {
	if path == "" {
		return nil
	}
	src, err := os.ReadFile(path)
	if err == nil {
		if report != nil {
			report.PrecisionFile = report.input(path, string(src))
		}
		var p *precision.Policy
		p, err = precision.Parse(string(src))
		if err == nil {
			return p
		}
	}
	fmt.Fprintf(os.Stderr, "%s: %v\n", path, err)
	os.Exit(1)
	return nil
}
