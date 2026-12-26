// Package repl serves a web page that checks, runs and plots Tensy programs.
package repl

import (
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	xla "github.com/gomlx/go-xla/pjrt"

	"tensy/compile"
	"tensy/diagram"
	"tensy/pjrt"
	"tensy/precision"
	"tensy/schedule"
	"tensy/syntax"
)

//go:embed web/*
var web embed.FS

// page is the name of the editor's text among the source files.
const page = "repl.tensy"

// most is how many programs stay compiled, and how many numbers of a tensor are sent.
const (
	mostPrograms = 32
	mostNumbers  = 200000
)

// Server holds the compiled programs, keyed by their StableHLO.
type Server struct {
	stdlib string
	mu     sync.Mutex
	client *xla.Client
	cache  map[string]*pjrt.Program
}

func example(name string) (string, error) {
	for _, dir := range []string{"examples", "../examples", "../../examples"} {
		if src, err := os.ReadFile(filepath.Join(dir, name)); err == nil {
			return string(src), nil
		}
	}
	return "", fmt.Errorf("there is no examples/%s", name)
}

func NewServer() (*Server, error) {
	stdlib, err := example("stdlib.tensy")
	if err != nil {
		return nil, err
	}
	client, err := pjrt.NewClient("cpu")
	return &Server{stdlib: stdlib, client: client, cache: map[string]*pjrt.Program{}}, err
}

func (s *Server) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, p := range s.cache {
		p.Destroy()
	}
	s.client.Destroy()
}

func reply(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

// post serves JSON requests of type T.
func post[T any](handle func(T) any) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		var req T
		if r.Method != http.MethodPost {
			reply(w, http.StatusMethodNotAllowed, map[string]string{"error": "send a POST request"})
		} else if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		} else {
			reply(w, http.StatusOK, handle(req))
		}
	}
}

func (s *Server) Handler() http.Handler {
	files, err := fs.Sub(web, "web")
	if err != nil {
		panic(err)
	}
	mux := http.NewServeMux()
	mux.Handle("/", http.FileServer(http.FS(files)))
	mux.HandleFunc("/api/check", post(s.check))
	mux.HandleFunc("/api/run", post(func(r runRequest) any {
		out, err := s.run(r)
		if err != nil {
			out.Error = err.Error()
		}
		out.OK = err == nil
		return out
	}))
	mux.HandleFunc("/api/diagram", post(s.diagram))
	mux.HandleFunc("/api/example", func(w http.ResponseWriter, r *http.Request) {
		name := filepath.Base(r.URL.Query().Get("name"))
		src, err := example(name)
		if err != nil || filepath.Ext(name) != ".tensy" {
			reply(w, http.StatusNotFound, map[string]string{"error": "there is no such example"})
			return
		}
		reply(w, http.StatusOK, map[string]string{"name": name, "code": src})
	})
	return mux
}

func (s *Server) parse(code string) ([]*syntax.File, *compile.Report) {
	files := []*syntax.File{syntax.Parse("stdlib.tensy", s.stdlib), syntax.Parse(page, code)}
	return files, compile.Check(files)
}

type checkRequest struct {
	Code string `json:"code"`
}

type problem struct {
	Line    int    `json:"line"`
	Col     int    `json:"col"`
	Message string `json:"message"`
}

type funcInfo struct {
	Name   string            `json:"name"`
	Params []string          `json:"params"`
	Return string            `json:"return"`
	Locals map[string]string `json:"locals"`
	Line   int               `json:"line"`
}

type checkReply struct {
	OK      bool       `json:"ok"`
	Errors  []problem  `json:"errors"`
	Funcs   []funcInfo `json:"funcs"`
	Indices []string   `json:"indices"`
}

func (s *Server) check(r checkRequest) any {
	files, report := s.parse(r.Code)
	out := checkReply{OK: len(report.Errors) == 0}
	for _, e := range report.Errors {
		out.Errors = append(out.Errors, problem{e.Line, e.Col + 1, e.Msg})
	}
	for _, f := range files[1].Funcs {
		info := funcInfo{Name: f.ID, Line: f.Line, Locals: map[string]string{}, Return: report.Types[f.Pos]}
		for _, p := range f.Params {
			info.Params = append(info.Params, p.ID+" : "+report.Types[p.Pos])
		}
		for _, slot := range f.Slots() {
			out.Indices = append(out.Indices, slot.Name)
		}
		if f.Result != nil {
			for _, slot := range f.Result.Slots {
				out.Indices = append(out.Indices, slot.Name)
			}
		}
		for _, st := range f.Body.Stmts {
			if a, ok := st.(*syntax.Assign); ok {
				for _, t := range a.Targets {
					info.Locals[t.ID] = report.Types[t.Pos]
				}
			}
		}
		out.Funcs = append(out.Funcs, info)
	}
	slices.Sort(out.Indices)
	out.Indices = slices.Compact(out.Indices)
	return out
}

type diagramRequest struct {
	Code string `json:"code"`
	Fn   string `json:"fn"`
}

func (s *Server) diagram(r diagramRequest) any {
	files, report := s.parse(r.Code)
	g, err := diagram.Build(files, report, r.Fn)
	if err != nil {
		return map[string]string{"error": err.Error()}
	}
	return map[string]any{"graph": g, "ascii": g.ASCII(), "mermaid": g.Mermaid(), "dot": g.DOT()}
}

type runRequest struct {
	Code        string           `json:"code"`
	Fn          string           `json:"fn"` // the last function when empty
	Dims        map[string]int64 `json:"dims"`
	Statics     map[string]int64 `json:"statics"`
	DType       string           `json:"dtype"`
	GradWrt     string           `json:"gradWrt"`
	Remat       bool             `json:"remat"`
	Seed        int64            `json:"seed"`
	InputPreset string           `json:"inputPreset"`
	Probes      []string         `json:"probes"`
	Precision   string           `json:"precision"`
	Schedule    string           `json:"schedule"`
}

type tensor struct {
	Path   string    `json:"path"`
	Axes   []string  `json:"axes"`
	Dims   []int64   `json:"dims"`
	DType  string    `json:"dtype"`
	Values []float64 `json:"values"`
	Min    float64   `json:"min"`
	Max    float64   `json:"max"`
	Mean   float64   `json:"mean"`
	Std    float64   `json:"std"`
	Bad    int       `json:"bad"` // NaN or infinite
}

type runReply struct {
	OK              bool           `json:"ok"`
	Error           string         `json:"error,omitempty"`
	EntryFn         string         `json:"entryFn"`
	CompileGoMs     float64        `json:"compileGoMs"`
	CompileXlaMs    float64        `json:"compileXlaMs"`
	CachedXla       bool           `json:"cachedXla"`
	ExecMs          float64        `json:"execMs"`
	Inputs          []tensor       `json:"inputs"`
	Outputs         []tensor       `json:"outputs"`
	UnmatchedProbes []string       `json:"unmatchedProbes,omitempty"`
	DefaultSchedule string         `json:"defaultSchedule,omitempty"`
	MLIR            string         `json:"mlir"`
	MLIRStats       map[string]int `json:"mlirStats"`
	DiagramASCII    string         `json:"diagramAscii,omitempty"`
	DiagramGraph    *diagram.Graph `json:"diagramGraph,omitempty"`
}

func since(t time.Time) float64 { return float64(time.Since(t).Microseconds()) / 1000 }

func (s *Server) run(r runRequest) (out runReply, err error) {
	start := time.Now()
	files, report := s.parse(r.Code)
	if len(report.Errors) > 0 {
		return out, report.Errors[0]
	}
	if own := files[1].Funcs; r.Fn == "" && len(own) > 0 {
		r.Fn = own[len(own)-1].ID
	} else if r.Fn == "" {
		return out, errors.New("there is no function to run")
	}
	out.EntryFn = r.Fn
	if out.DiagramGraph, err = diagram.Build(files, report, r.Fn); err != nil {
		return out, err
	}
	out.DiagramASCII = out.DiagramGraph.ASCII()
	o := compile.Options{Grad: r.GradWrt, Float: r.DType, Dims: r.Dims, Static: r.Statics, Probes: r.Probes, Remat: r.Remat}
	if o.Precision, err = precision.Parse(r.Precision); err != nil {
		return out, err
	}
	if o.Schedule, err = schedule.Parse(r.Schedule); err != nil {
		return out, err
	}
	m, err := compile.Compile(files, r.Fn, o)
	if err != nil {
		return out, err
	}
	out.CompileGoMs, out.MLIR, out.UnmatchedProbes, out.DefaultSchedule = since(start), m.MLIR, m.UnmatchedProbes, m.Schedule
	out.MLIRStats = map[string]int{"bytes": len(m.MLIR), "lines": strings.Count(m.MLIR, "\n")}
	for name, op := range map[string]string{"dots": "dot_general", "convs": "convolution", "scatters": `scatter"`, "whiles": "while", "ifs": `if"`, "transposes": "transpose"} {
		out.MLIRStats[name] = strings.Count(m.MLIR, "stablehlo."+op)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	p := s.cache[m.MLIR]
	if out.CachedXla = p != nil; p == nil {
		start = time.Now()
		if p, err = pjrt.Load(s.client, m); err != nil {
			return out, err
		}
		out.CompileXlaMs = since(start)
		for k, old := range s.cache {
			if len(s.cache) >= mostPrograms {
				old.Destroy()
				delete(s.cache, k)
			}
		}
		s.cache[m.MLIR] = p
	}
	in := map[string][]float64{}
	rng := rand.New(rand.NewSource(r.Seed))
	for _, l := range m.Inputs {
		in[l.Path] = input(l, r, rng)
		out.Inputs = append(out.Inputs, describe(l, in[l.Path]))
	}
	start = time.Now()
	values, err := p.Run(in)
	if err != nil {
		return out, err
	}
	out.ExecMs = since(start)
	for i, l := range m.Outputs {
		out.Outputs = append(out.Outputs, describe(l, values[i]))
	}
	return out, nil
}

// describe summarizes a tensor. JSON has no NaN or infinity, so those become zero and are counted.
func describe(l compile.Leaf, xs []float64) tensor {
	t := tensor{Path: l.Path, Axes: l.Axes, Dims: l.Dims, DType: l.DType, Values: slices.Clone(xs)}
	for i, x := range t.Values {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			t.Values[i] = 0
			t.Bad++
		}
	}
	if n := float64(len(xs)); n > 0 {
		t.Min, t.Max = slices.Min(t.Values), slices.Max(t.Values)
		for _, x := range t.Values {
			t.Mean += x / n
		}
		for _, x := range t.Values {
			t.Std += (x - t.Mean) * (x - t.Mean) / n
		}
		t.Std = math.Sqrt(t.Std)
	}
	t.Values = t.Values[:min(len(xs), mostNumbers)]
	return t
}

// ball is an ellipsoid in the unit cube given by its center and squared radii.
type ball struct{ z, y, x, a, b, c float64 }

var cells = []ball{{0.32, 0.30, 0.35, 0.07, 0.04, 0.05}, {0.65, 0.68, 0.62, 0.08, 0.05, 0.04}, {0.48, 0.72, 0.25, 0.14, 0.025, 0.025}, {0.55, 0.25, 0.75, 0.06, 0.03, 0.03}}

var blobs = []ball{{0.3, 0.3, 0.3, 0.045, 0.045, 0.045}, {0.7, 0.7, 0.7, 0.055, 0.055, 0.055}, {0.5, 0.25, 0.75, 0.035, 0.035, 0.035}}

// paint labels each voxel with the last ball that contains it.
func paint(dims []int64, balls []ball) []float64 {
	var out []float64
	for z := range dims[0] {
		for y := range dims[1] {
			for x := range dims[2] {
				label := 0.0
				for i, b := range balls {
					dz, dy, dx := float64(z)/float64(dims[0])-b.z, float64(y)/float64(dims[1])-b.y, float64(x)/float64(dims[2])-b.x
					if dz*dz/b.a+dy*dy/b.b+dx*dx/b.c < 1 {
						label = float64(i + 1)
					}
				}
				out = append(out, label)
			}
		}
	}
	return out
}

// input makes the numbers for one argument: a preset's picture or random numbers.
func input(l compile.Leaf, r runRequest, rng *rand.Rand) []float64 {
	switch r.InputPreset + " " + l.Path {
	case "lsd3d seg":
		return paint(l.Dims, cells)
	case "lsd3d sv":
		return []float64{1.5, 2.5, 2.5}
	case "lsd3d vs":
		return []float64{40, 8, 8}
	case "components3d mask":
		return paint(l.Dims, blobs)
	}
	n := int64(1)
	for _, d := range l.Dims {
		n *= d
	}
	below := int64(8)
	if size := r.Dims[l.Index]; size > 0 {
		below = size
	}
	out := make([]float64, n)
	for i := range out {
		switch {
		case r.InputPreset+" "+l.Path == "lsd3d lbs":
			if out[i] = float64(i); i > len(cells) {
				out[i] = -1
			}
		case r.InputPreset == "ramp" && len(l.Dims) == 1:
			out[i] = -4 + 8*float64(i)/float64(max(1, n-1))
		case l.DType == "i1":
			if rng.Float64() < 0.35 {
				out[i] = 1
			}
		case l.DType == "i64":
			out[i] = float64(rng.Int63n(below))
		default:
			out[i] = 0.35 * rng.NormFloat64()
		}
	}
	return out
}
