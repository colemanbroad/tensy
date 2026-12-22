package repl

import (
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	xla "github.com/gomlx/go-xla/pjrt"
	"tensy/ad"
	"tensy/check"
	"tensy/diagram"
	"tensy/pjrt"
	"tensy/precision"
	"tensy/schedule"
	"tensy/stablehlo"
)

//go:embed web/*
var webFS embed.FS

// Server hosts the visual Tensy Web REPL backed by Go -> StableHLO -> OpenXLA PJRT.
type Server struct {
	stdSrc string

	mu     sync.Mutex
	client *xla.Client
	cache  map[string]*xla.LoadedExecutable // sha256(mlir) -> compiled executable
}

// NewServer creates a REPL server with a warm OpenXLA PJRT CPU client and stdlib prelude.
func NewServer(stdlibPath string) (*Server, error) {
	stdSrc := ""
	if stdlibPath != "" {
		b, err := os.ReadFile(stdlibPath)
		if err != nil {
			return nil, fmt.Errorf("read stdlib %s: %w", stdlibPath, err)
		}
		stdSrc = string(b)
	} else {
		// Search standard repo locations for examples/stdlib.tensy
		for _, cand := range []string{"examples/stdlib.tensy", "../examples/stdlib.tensy", "../../examples/stdlib.tensy"} {
			if b, err := os.ReadFile(cand); err == nil {
				stdSrc = string(b)
				break
			}
		}
	}
	client, err := pjrt.NewClient("cpu")
	if err != nil {
		return nil, fmt.Errorf("init PJRT CPU client: %w", err)
	}
	return &Server{
		stdSrc: stdSrc,
		client: client,
		cache:  map[string]*xla.LoadedExecutable{},
	}, nil
}

// Close releases cached PJRT executables and the PJRT client.
func (s *Server) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, ex := range s.cache {
		_ = ex.Destroy()
	}
	s.cache = nil
	if s.client != nil {
		_ = s.client.Destroy()
		s.client = nil
	}
}

// Handler returns the http.Handler serving both static UI assets and JSON API endpoints.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/api/check", s.handleCheck)
	mux.HandleFunc("/api/run", s.handleRun)
	mux.HandleFunc("/api/ad", s.handleAD)
	mux.HandleFunc("/api/diagram", s.handleDiagram)
	mux.HandleFunc("/api/example", s.handleExample)

	sub, err := fs.Sub(webFS, "web")
	if err != nil {
		panic(err)
	}
	mux.Handle("/", http.FileServer(http.FS(sub)))
	return mux
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) sourceFiles(code string) []check.SourceFile {
	var files []check.SourceFile
	if s.stdSrc != "" {
		files = append(files, check.SourceFile{Path: "stdlib.tensy", Src: s.stdSrc})
	}
	files = append(files, check.SourceFile{Path: "repl.tensy", Src: code})
	return files
}

// ---- /api/example ----

func (s *Server) handleExample(w http.ResponseWriter, r *http.Request) {
	name := filepath.Base(r.URL.Query().Get("name"))
	if name == "" || !strings.HasSuffix(name, ".tensy") {
		writeJSON(w, 400, map[string]string{"error": "invalid example name"})
		return
	}
	for _, dir := range []string{"examples", "../examples", "../../examples"} {
		if b, err := os.ReadFile(filepath.Join(dir, name)); err == nil {
			writeJSON(w, 200, map[string]string{"name": name, "code": string(b)})
			return
		}
	}
	writeJSON(w, 404, map[string]string{"error": "example not found"})
}

// ---- /api/check ----

type checkReq struct {
	Code string `json:"code"`
}

type funcSummary struct {
	Name   string            `json:"name"`
	Params []string          `json:"params"`
	Return string            `json:"return"`
	Locals map[string]string `json:"locals"`
	Line   int               `json:"line"`
}

type checkResp struct {
	OK      bool              `json:"ok"`
	Diags   []check.Diag      `json:"diags"`
	Funcs   []funcSummary     `json:"funcs"`
	Domains map[string]string `json:"domains"`
}

func (s *Server) handleCheck(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"error": "POST required"})
		return
	}
	var req checkReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return
	}
	an := check.Analyze(s.sourceFiles(req.Code))

	var userDiags []check.Diag
	hasErr := false
	for _, d := range an.Diags {
		if d.Path == "repl.tensy" {
			userDiags = append(userDiags, d)
			if d.Severity == "error" {
				hasErr = true
			}
		}
	}
	var funcs []funcSummary
	for _, fname := range an.FuncOrder {
		fi := an.Funcs[fname]
		if fi == nil || fi.Path != "repl.tensy" {
			continue
		}
		ps := make([]string, len(fi.Node.Params))
		for i, p := range fi.Node.Params {
			sh := &check.Shape{
				Axes:        fi.ParamShapes[i].Axes,
				HasEllipsis: fi.ParamShapes[i].HasEllipsis,
				Elem:        fi.ParamShapes[i].Elem,
			}
			ps[i] = fmt.Sprintf("%s : %s", p.Name, sh.Format())
		}
		ret := "?"
		if fi.ReturnShape != nil {
			ret = fi.ReturnShape.Format()
		}
		locals := map[string]string{}
		for k, v := range fi.LocalShapes {
			if v != nil {
				locals[k] = v.Format()
			}
		}
		funcs = append(funcs, funcSummary{
			Name:   fname,
			Params: ps,
			Return: ret,
			Locals: locals,
			Line:   fi.Node.Span.Line,
		})
	}
	doms := map[string]string{}
	for k, v := range an.DomainsByFile["repl.tensy"] {
		doms[k] = v
	}
	writeJSON(w, 200, checkResp{
		OK:      !hasErr,
		Diags:   userDiags,
		Funcs:   funcs,
		Domains: doms,
	})
}

// ---- /api/ad ----

type adReq struct {
	Code   string `json:"code"`
	Fn     string `json:"fn"`
	Wrt    string `json:"wrt"`
	Expand bool   `json:"expand"`
	Remat  bool   `json:"remat"`
}

func (s *Server) handleAD(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"error": "POST required"})
		return
	}
	var req adReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return
	}
	files := s.sourceFiles(req.Code)
	opts := ad.Options{Remat: req.Remat}
	if req.Expand || req.Wrt == "" {
		out, err := ad.ExpandGradsWithOptions(files, opts)
		if err != nil {
			writeJSON(w, 400, map[string]string{"error": err.Error()})
			return
		}
		writeJSON(w, 200, map[string]string{"code": out[len(out)-1].Src})
		return
	}
	src, err := ad.DifferentiateWithOptions(files, req.Fn, req.Wrt, "auto", opts)
	if err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]string{"code": src})
}

// ---- /api/diagram ----

type diagReq struct {
	Code string `json:"code"`
	Fn   string `json:"fn"`
}

func (s *Server) handleDiagram(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"error": "POST required"})
		return
	}
	var req diagReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return
	}
	an := check.Analyze(s.sourceFiles(req.Code))
	g, err := diagram.Build(an, req.Fn)
	if err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return
	}
	writeJSON(w, 200, map[string]any{
		"graph":   g,
		"ascii":   g.RenderASCII(),
		"mermaid": g.RenderMermaid(),
		"dot":     g.RenderDOT(),
	})
}

// ---- /api/run ----

type runReq struct {
	Code        string           `json:"code"`
	Fn          string           `json:"fn"`
	Dims        map[string]int64 `json:"dims"`
	Statics     map[string]int64 `json:"statics"`
	DType       string           `json:"dtype"`       // "f32" or "f64"
	Expand      bool             `json:"expand"`      // run AD ExpandGrads
	GradWrt     string           `json:"gradWrt"`     // optional: differentiate fn wrt param and run grad
	Remat       bool             `json:"remat"`       // AD checkpointing mode
	Seed        int64            `json:"seed"`        // PRNG seed for synthetic inputs
	InputPreset string           `json:"inputPreset"` // "", "lsd3d", "components3d", "ramp"
	Probes      []string         `json:"probes"`      // optional external probe path patterns
	Precision   string           `json:"precision"`
	Schedule    string           `json:"schedule"` // optional external schedule text
}

type tensorResult struct {
	Path    string    `json:"path"`
	Axes    []string  `json:"axes"`
	Domains []string  `json:"domains"`
	Dims    []int64   `json:"dims"`
	DType   string    `json:"dtype"`
	Values  []float64 `json:"values"`
	Min     float64   `json:"min"`
	Max     float64   `json:"max"`
	Mean    float64   `json:"mean"`
	Std     float64   `json:"std"`
}

type mlirStats struct {
	Bytes      int `json:"bytes"`
	Lines      int `json:"lines"`
	Dots       int `json:"dots"`
	Convs      int `json:"convs"`
	Scatters   int `json:"scatters"`
	Whiles     int `json:"whiles"`
	Ifs        int `json:"ifs"`
	Transposes int `json:"transposes"`
}

type runResp struct {
	OK              bool           `json:"ok"`
	Error           string         `json:"error,omitempty"`
	Diags           []check.Diag   `json:"diags,omitempty"`
	EntryFn         string         `json:"entryFn"`
	CompileGoMs     float64        `json:"compileGoMs"`
	CompileXlaMs    float64        `json:"compileXlaMs"`
	CachedXla       bool           `json:"cachedXla"`
	ExecMs          float64        `json:"execMs"`
	Inputs          []tensorResult `json:"inputs"`
	Outputs         []tensorResult `json:"outputs"`
	UnmatchedProbes []string       `json:"unmatchedProbes,omitempty"`
	DefaultSchedule string         `json:"defaultSchedule,omitempty"`
	Notes           []string       `json:"notes,omitempty"`
	MLIR            string         `json:"mlir"`
	MLIRStats       mlirStats      `json:"mlirStats"`
	ADCode          string         `json:"adCode,omitempty"`
	DiagramASCII    string         `json:"diagramAscii,omitempty"`
	DiagramGraph    *diagram.Graph `json:"diagramGraph,omitempty"`
}

func summarizeValues(vals []float64) (mn, mx, mean, std float64) {
	if len(vals) == 0 {
		return 0, 0, 0, 0
	}
	mn, mx = vals[0], vals[0]
	var sum float64
	for _, v := range vals {
		if v < mn {
			mn = v
		}
		if v > mx {
			mx = v
		}
		sum += v
	}
	mean = sum / float64(len(vals))
	var sq float64
	for _, v := range vals {
		d := v - mean
		sq += d * d
	}
	std = math.Sqrt(sq / float64(len(vals)))
	return mn, mx, mean, std
}

func resolveDomains(an *check.Analysis, path string, axes []string) []string {
	fd := an.DomainsByFile[path]
	out := make([]string, len(axes))
	for i, a := range axes {
		base := strings.TrimRight(a, "'\"")
		if fd != nil {
			if d, ok := fd[a]; ok {
				out[i] = d
				continue
			}
			if d, ok := fd[base]; ok {
				out[i] = d
				continue
			}
		}
		if d, ok := an.Domains[a]; ok {
			out[i] = d
		}
	}
	return out
}

func (s *Server) handleRun(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, 405, map[string]string{"error": "POST required"})
		return
	}
	var req runReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeJSON(w, 400, map[string]string{"error": err.Error()})
		return
	}
	if req.DType == "" {
		req.DType = "f32"
	}
	if req.Seed == 0 {
		req.Seed = 42
	}
	if req.Dims == nil {
		req.Dims = map[string]int64{}
	}
	if req.Statics == nil {
		req.Statics = map[string]int64{}
	}

	t0 := time.Now()
	files := s.sourceFiles(req.Code)
	adCode := ""
	entryFn := req.Fn

	// Check initial code first so user gets crisp diagnostics on errors.
	an0 := check.Analyze(files)
	var userDiags []check.Diag
	hasErr := false
	for _, d := range an0.Diags {
		if d.Path == "repl.tensy" {
			userDiags = append(userDiags, d)
			if d.Severity == "error" {
				hasErr = true
			}
		}
	}
	if hasErr {
		writeJSON(w, 200, runResp{OK: false, Error: userDiags[0].String(), Diags: userDiags})
		return
	}
	// Default entry function: last function defined in repl.tensy.
	if entryFn == "" {
		for i := len(an0.FuncOrder) - 1; i >= 0; i-- {
			if fi := an0.Funcs[an0.FuncOrder[i]]; fi != nil && fi.Path == "repl.tensy" {
				entryFn = fi.Node.Name
				break
			}
		}
	}
	if entryFn == "" {
		writeJSON(w, 200, runResp{OK: false, Error: "no function defined to run"})
		return
	}

	// Build Penrose diagram of the original entry function before AD expansion.
	var diagGraph *diagram.Graph
	var diagASCII string
	if g, err := diagram.Build(an0, entryFn); err == nil {
		diagGraph = g
		diagASCII = g.RenderASCII()
	}

	var prec *precision.Policy
	if strings.TrimSpace(req.Precision) != "" {
		var err error
		prec, err = precision.Parse(req.Precision)
		if err != nil {
			writeJSON(w, 200, runResp{OK: false, Error: err.Error()})
			return
		}
	}
	var sched *schedule.Schedule
	if strings.TrimSpace(req.Schedule) != "" {
		var err error
		sched, err = schedule.Parse(req.Schedule)
		if err != nil {
			writeJSON(w, 200, runResp{OK: false, Error: "schedule error: " + err.Error()})
			return
		}
	}
	useRemat := req.Remat
	if sched != nil {
		if r, ok := sched.RematFor(entryFn); ok {
			useRemat = r
		}
	}
	adOpts := ad.Options{Remat: useRemat}
	if req.GradWrt != "" {
		gSrc, err := ad.DifferentiateWithOptions(files, entryFn, req.GradWrt, "auto", adOpts)
		if err != nil {
			writeJSON(w, 200, runResp{OK: false, Error: "AD error: " + err.Error()})
			return
		}
		adCode = gSrc
		files[len(files)-1].Src += "\n" + gSrc
		anTmp := check.Analyze(files)
		if _, ok := anTmp.Funcs[entryFn+"_grad_"+req.GradWrt]; ok {
			entryFn = entryFn + "_grad_" + req.GradWrt
		} else {
			entryFn = entryFn + "_vjp_" + req.GradWrt
		}
	} else if req.Expand || strings.Contains(req.Code, "grad{") {
		var err error
		files, err = ad.ExpandGradsWithOptions(files, adOpts)
		if err != nil {
			writeJSON(w, 200, runResp{OK: false, Error: "AD error: " + err.Error()})
			return
		}
		adCode = files[len(files)-1].Src
	}

	an := check.Analyze(files)
	for _, d := range an.Diags {
		if d.Severity == "error" {
			writeJSON(w, 200, runResp{OK: false, Error: d.String(), Diags: an.Diags})
			return
		}
	}

	mod, err := stablehlo.Compile(an, entryFn, stablehlo.Options{
		FloatDType: req.DType,
		Dims:       req.Dims,
		StaticArgs: req.Statics,
		Probes:     req.Probes,
		Precision:  prec,
		Schedule:   sched,
	})
	if err != nil {
		writeJSON(w, 200, runResp{OK: false, Error: "StableHLO compile: " + err.Error(), ADCode: adCode})
		return
	}
	compileGoMs := float64(time.Since(t0).Nanoseconds()) / 1e6

	// Compile on OpenXLA PJRT CPU (cached by MLIR hash for instant re-runs!)
	sum := sha256.Sum256([]byte(mod.MLIR))
	key := hex.EncodeToString(sum[:])

	s.mu.Lock()
	exec, cached := s.cache[key]
	var compileXlaMs float64
	if !cached {
		tx := time.Now()
		exec, err = pjrt.CompileStableHLO(s.client, mod.MLIR)
		if err != nil {
			s.mu.Unlock()
			writeJSON(w, 200, runResp{OK: false, Error: "PJRT compile: " + err.Error(), MLIR: mod.MLIR, ADCode: adCode})
			return
		}
		compileXlaMs = float64(time.Since(tx).Nanoseconds()) / 1e6
		// Cap cache at 32 compiled executables to keep memory bounded
		if len(s.cache) >= 32 {
			for k, old := range s.cache {
				_ = old.Destroy()
				delete(s.cache, k)
				break
			}
		}
		s.cache[key] = exec
	}

	// Build inputs (deterministic synthetic / preset-aware)
	bufs, inResults, err := s.buildInputs(an, mod, req)
	if err != nil {
		s.mu.Unlock()
		writeJSON(w, 200, runResp{OK: false, Error: "input build: " + err.Error(), MLIR: mod.MLIR})
		return
	}
	defer func() {
		for _, b := range bufs {
			_ = b.Destroy()
		}
	}()

	te := time.Now()
	outs, err := exec.Execute(bufs...).Done()
	execMs := float64(time.Since(te).Nanoseconds()) / 1e6
	s.mu.Unlock()
	if err != nil {
		writeJSON(w, 200, runResp{OK: false, Error: "PJRT execute: " + err.Error(), MLIR: mod.MLIR})
		return
	}

	outResults := make([]tensorResult, len(outs))
	for i, ob := range outs {
		spec := mod.Outputs[i]
		vals, err := bufferToFloat64(ob, spec.DType)
		_ = ob.Destroy()
		if err != nil {
			writeJSON(w, 200, runResp{OK: false, Error: "read output: " + err.Error()})
			return
		}
		mn, mx, mean, std := summarizeValues(vals)
		// Cap JSON array payload for massive tensors (> 200k elements) cleanly
		visVals := vals
		if len(visVals) > 200000 {
			visVals = visVals[:200000]
		}
		outResults[i] = tensorResult{
			Path:    spec.Path,
			Axes:    spec.Axes,
			Domains: resolveDomains(an, "repl.tensy", spec.Axes),
			Dims:    spec.Dims,
			DType:   spec.DType,
			Values:  visVals,
			Min:     mn,
			Max:     mx,
			Mean:    mean,
			Std:     std,
		}
	}

	stats := mlirStats{
		Bytes:      len(mod.MLIR),
		Lines:      strings.Count(mod.MLIR, "\n") + 1,
		Dots:       strings.Count(mod.MLIR, "stablehlo.dot_general"),
		Convs:      strings.Count(mod.MLIR, "stablehlo.convolution"),
		Scatters:   strings.Count(mod.MLIR, "stablehlo.scatter"),
		Whiles:     strings.Count(mod.MLIR, `"stablehlo.while"`),
		Ifs:        strings.Count(mod.MLIR, `"stablehlo.if"`),
		Transposes: strings.Count(mod.MLIR, "stablehlo.transpose"),
	}

	writeJSON(w, 200, runResp{
		OK:              true,
		EntryFn:         entryFn,
		CompileGoMs:     compileGoMs,
		CompileXlaMs:    compileXlaMs,
		CachedXla:       cached,
		ExecMs:          execMs,
		Inputs:          inResults,
		Outputs:         outResults,
		UnmatchedProbes: mod.UnmatchedProbes,
		DefaultSchedule: mod.DefaultSchedule,
		Notes:           mod.Notes,
		MLIR:            mod.MLIR,
		MLIRStats:       stats,
		ADCode:          adCode,
		DiagramASCII:    diagASCII,
		DiagramGraph:    diagGraph,
	})
}

func bufferToFloat64(b *xla.Buffer, dtype string) ([]float64, error) {
	switch dtype {
	case "f64":
		arr, _, err := pjrt.BufferToArrayF64(b)
		return arr, err
	case "i64":
		arr, _, err := pjrt.BufferToArrayI64(b)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(arr))
		for i, v := range arr {
			out[i] = float64(v)
		}
		return out, nil
	case "i1":
		raw, _, err := xla.BufferToArray[bool](b)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(raw))
		for i, v := range raw {
			if v {
				out[i] = 1
			}
		}
		return out, nil
	default:
		arr, _, err := pjrt.BufferToArrayF32(b)
		if err != nil {
			return nil, err
		}
		out := make([]float64, len(arr))
		for i, v := range arr {
			out[i] = float64(v)
		}
		return out, nil
	}
}

func (s *Server) buildInputs(an *check.Analysis, mod *stablehlo.CompiledModule, req runReq) ([]*xla.Buffer, []tensorResult, error) {
	rng := rand.New(rand.NewSource(req.Seed))
	bufs := make([]*xla.Buffer, len(mod.Inputs))
	res := make([]tensorResult, len(mod.Inputs))

	// Determine integer upper bound from dims (e.g. vo, v, a, c, t)
	intUpper := func(spec stablehlo.LeafSpec) int {
		for _, k := range []string{"vo", "v", "c", "a", "t"} {
			if sz, ok := req.Dims[k]; ok && sz > 0 {
				return int(sz)
			}
		}
		return 8
	}

	for i, spec := range mod.Inputs {
		sh := make([]int, len(spec.Dims))
		total := 1
		for k, d := range spec.Dims {
			sh[k] = int(d)
			total *= int(d)
		}
		var valsF64 []float64
		var err error

		// Preset-specific structured inputs for rich visual demos!
		if req.InputPreset == "lsd3d" {
			switch spec.Path {
			case "seg":
				Z, Y, X := sh[0], sh[1], sh[2]
				arr := make([]int64, total)
				// Draw 4 overlapping organic 3D neuron ellipsoids + tubes
				for z := 0; z < Z; z++ {
					for y := 0; y < Y; y++ {
						for x := 0; x < X; x++ {
							zf, yf, xf := float64(z)/float64(Z), float64(y)/float64(Y), float64(x)/float64(X)
							var id int64
							if (zf-0.32)*(zf-0.32)/0.07+(yf-0.30)*(yf-0.30)/0.04+(xf-0.35)*(xf-0.35)/0.05 < 1 {
								id = 1
							}
							if (zf-0.65)*(zf-0.65)/0.08+(yf-0.68)*(yf-0.68)/0.05+(xf-0.62)*(xf-0.62)/0.04 < 1 {
								id = 2
							}
							if (zf-0.48)*(zf-0.48)/0.14+(yf-0.72)*(yf-0.72)/0.025+(xf-0.25)*(xf-0.25)/0.025 < 1 {
								id = 3
							}
							if (zf-0.55)*(zf-0.55)/0.06+(yf-0.25)*(yf-0.25)/0.03+(xf-0.75)*(xf-0.75)/0.03 < 1 {
								id = 4
							}
							arr[(z*Y+y)*X+x] = id
						}
					}
				}
				bufs[i], err = pjrt.ArrayToBufferI64(s.client, arr, sh...)
				valsF64 = make([]float64, total)
				for k, v := range arr {
					valsF64[k] = float64(v)
				}
			case "lbs":
				arr := make([]int64, total)
				for k := range arr {
					if k <= 4 {
						arr[k] = int64(k)
					} else {
						arr[k] = -1
					}
				}
				bufs[i], err = pjrt.ArrayToBufferI64(s.client, arr, sh...)
				valsF64 = make([]float64, total)
				for k, v := range arr {
					valsF64[k] = float64(v)
				}
			case "sv":
				valsF64 = []float64{1.5, 2.5, 2.5}
				bufs[i], err = floatBuf(s.client, valsF64, spec.DType, sh)
			case "vs":
				valsF64 = []float64{40.0, 8.0, 8.0}
				bufs[i], err = floatBuf(s.client, valsF64, spec.DType, sh)
			}
		} else if req.InputPreset == "components3d" && spec.DType == "i1" && len(sh) == 3 {
			Z, Y, X := sh[0], sh[1], sh[2]
			arr := make([]bool, total)
			valsF64 = make([]float64, total)
			for z := 0; z < Z; z++ {
				for y := 0; y < Y; y++ {
					for x := 0; x < X; x++ {
						zf, yf, xf := float64(z)/float64(Z), float64(y)/float64(Y), float64(x)/float64(X)
						c1 := (zf-0.3)*(zf-0.3)+(yf-0.3)*(yf-0.3)+(xf-0.3)*(xf-0.3) < 0.045
						c2 := (zf-0.7)*(zf-0.7)+(yf-0.7)*(yf-0.7)+(xf-0.7)*(xf-0.7) < 0.055
						c3 := (zf-0.5)*(zf-0.5)+(yf-0.25)*(yf-0.25)+(xf-0.75)*(xf-0.75) < 0.035
						if c1 || c2 || c3 {
							idx := (z*Y+y)*X + x
							arr[idx] = true
							valsF64[idx] = 1
						}
					}
				}
			}
			bufs[i], err = xla.ArrayToBuffer(s.client, arr, sh...)
		}

		// Default synthetic input generation
		if bufs[i] == nil && err == nil {
			switch spec.DType {
			case "i1":
				arr := make([]bool, total)
				valsF64 = make([]float64, total)
				for k := range arr {
					arr[k] = rng.Float64() < 0.35
					if arr[k] {
						valsF64[k] = 1
					}
				}
				bufs[i], err = xla.ArrayToBuffer(s.client, arr, sh...)
			case "i64":
				hi := intUpper(spec)
				arr := make([]int64, total)
				valsF64 = make([]float64, total)
				for k := range arr {
					arr[k] = int64(rng.Intn(hi))
					valsF64[k] = float64(arr[k])
				}
				bufs[i], err = pjrt.ArrayToBufferI64(s.client, arr, sh...)
			default:
				valsF64 = make([]float64, total)
				if req.InputPreset == "ramp" && len(sh) == 1 {
					for k := range valsF64 {
						valsF64[k] = -4.0 + 8.0*float64(k)/float64(max(1, total-1))
					}
				} else {
					for k := range valsF64 {
						valsF64[k] = rng.NormFloat64() * 0.35
					}
				}
				bufs[i], err = floatBuf(s.client, valsF64, spec.DType, sh)
			}
		}
		if err != nil {
			return nil, nil, fmt.Errorf("input %s: %w", spec.Path, err)
		}
		mn, mx, mean, std := summarizeValues(valsF64)
		visVals := valsF64
		if len(visVals) > 200000 {
			visVals = visVals[:200000]
		}
		res[i] = tensorResult{
			Path:    spec.Path,
			Axes:    spec.Axes,
			Domains: resolveDomains(an, "repl.tensy", spec.Axes),
			Dims:    spec.Dims,
			DType:   spec.DType,
			Values:  visVals,
			Min:     mn,
			Max:     mx,
			Mean:    mean,
			Std:     std,
		}
	}
	// Stable sort is preserved by mod.Inputs order
	_ = sort.Strings
	return bufs, res, nil
}

func floatBuf(client *xla.Client, vals []float64, dtype string, sh []int) (*xla.Buffer, error) {
	if dtype == "f64" {
		return pjrt.ArrayToBufferF64(client, vals, sh...)
	}
	f32 := make([]float32, len(vals))
	for i, v := range vals {
		f32[i] = float32(v)
	}
	return pjrt.ArrayToBufferF32(client, f32, sh...)
}
