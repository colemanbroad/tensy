package stablehlo

import (
	"os"
	"slices"
	"strings"
	"testing"

	"tensy/check"
	"tensy/precision"
	"tensy/schedule"
)

func loadExamples(t *testing.T, names ...string) *check.Analysis {
	t.Helper()
	var files []check.SourceFile
	for _, n := range names {
		p := "../../examples/" + n
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, check.SourceFile{Path: p, Src: string(b)})
	}
	an := check.Analyze(files)
	if len(an.Diags) > 0 {
		t.Fatalf("check errors: %v", an.Diags)
	}
	return an
}

func TestGroupReductionKeepsAxes(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "group.tensy", Src: `
normalize(x[i]) = x / (sum{i} x)
image(x[h w]) = x - normalize{(w h)}(x)
`}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	mod, err := Compile(an, "image", Options{Dims: map[string]int64{"h": 2, "w": 3}})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mod.Outputs[0].Dims, []int64{2, 3}) || strings.Contains(mod.MLIR, "stablehlo.reshape") {
		t.Fatalf("expected a reduction over both independent axes:\n%s", mod.MLIR)
	}
}

func TestProbeNamedPatches(t *testing.T) {
	an := loadExamples(t, "patches.tensy")
	mod, err := Compile(an, "correlate2d", Options{
		Dims:   map[string]int64{"h": 2, "w": 4, "h'": 3, "w'": 5},
		Probes: []string{"**/samples"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(mod.Probes) != 1 || !slices.Equal(mod.Probes[0].Dims, []int64{2, 4, 3, 5}) {
		t.Fatalf("expected full patch for probe, got %v", mod.Probes)
	}
}

func TestStridedGrid(t *testing.T) {
	an := loadExamples(t, "patches.tensy")
	opts := Options{Dims: map[string]int64{"h": 8, "w": 11, "u": 3, "v": 4}, StaticArgs: map[string]int64{"step": 2}}
	mod, err := Compile(an, "stride2d", opts)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mod.Outputs[0].Dims, []int64{3, 4}) || !strings.Contains(mod.MLIR, "stablehlo.while") ||
		strings.Contains(mod.MLIR, "tensor<3x4x3x4x") {
		t.Fatalf("expected a streamed 3×4 output grid:\n%s", mod.MLIR)
	}
	opts.StaticArgs["step"] = 0
	if _, err := Compile(an, "stride2d", opts); err == nil {
		t.Fatal("expected zero stride to fail")
	}
}

func TestEmitGPT2LossAndMoE(t *testing.T) {
	an := loadExamples(t, "stdlib.tensy", "gpt2.tensy")
	mod, err := Compile(an, "gptloss", Options{
		FloatDType: "f32",
		Dims: map[string]int64{
			"b": 2, "pos": 8, "dim": 16, "h": 2, "c": 8, "f": 32, "l": 2, "vo": 32, "j": 3,
		},
	})
	if err != nil {
		t.Fatalf("compile gptloss: %v", err)
	}
	if !strings.Contains(mod.MLIR, "stablehlo.while") {
		t.Fatalf("expected stablehlo.while in gptloss MLIR:\n%s", mod.MLIR)
	}
	if !strings.Contains(mod.MLIR, "stablehlo.dot_general") {
		t.Fatalf("expected stablehlo.dot_general in gptloss MLIR")
	}
	t.Logf("gptloss MLIR: %d bytes, %d inputs, %d outputs", len(mod.MLIR), len(mod.Inputs), len(mod.Outputs))

	anMoe := loadExamples(t, "stdlib.tensy", "moe.tensy")
	modTopk, err := Compile(anMoe, "topk", Options{
		FloatDType: "f32",
		Dims:       map[string]int64{"e": 8},
		StaticArgs: map[string]int64{"k": 2},
	})
	if err != nil {
		t.Fatalf("compile topk: %v", err)
	}
	if !strings.Contains(modTopk.MLIR, "stablehlo.scatter") {
		t.Fatalf("expected stablehlo.scatter for topk MLIR:\n%s", modTopk.MLIR)
	}
	modMoe, err := Compile(anMoe, "moe_capacity", Options{
		FloatDType: "f32",
		Dims:       map[string]int64{"n": 8, "m": 16, "f": 32, "e": 4},
		StaticArgs: map[string]int64{"k": 2, "cap": 6},
	})
	if err != nil {
		t.Fatalf("compile moe_capacity: %v", err)
	}
	t.Logf("moe_capacity MLIR: %d bytes, %d inputs, %d outputs", len(modMoe.MLIR), len(modMoe.Inputs), len(modMoe.Outputs))
}

func TestLengthArgumentScope(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "ramp.tensy", Src: `ramp(k : int) = for k. k
forward(k : int, width : int) = ramp(width)
`}})
	opts := Options{StaticArgs: map[string]int64{"k": 7}}
	if _, err := Compile(an, "forward", opts); err == nil || !strings.Contains(err.Error(), "static length") {
		t.Fatalf("unexpected result for dynamic width: %v", err)
	}
	opts.StaticArgs["width"] = 3
	mod, err := Compile(an, "forward", opts)
	if err != nil {
		t.Fatal(err)
	}
	if got := mod.Outputs[0].Dims[0]; got != 3 {
		t.Fatalf("expected width 3, got %d", got)
	}
}

func TestScheduleLayoutAndDefaultDump(t *testing.T) {
	an := loadExamples(t, "components.tensy")
	sc, err := schedule.Parse("out: layout z h w\n")
	if err != nil {
		t.Fatalf("parse schedule: %v", err)
	}
	mod, err := Compile(an, "components", Options{
		Dims:       map[string]int64{"z": 4, "h": 6, "w": 8},
		StaticArgs: map[string]int64{"steps": 6},
		Schedule:   sc, FloatDType: "f64",
	})
	if err != nil {
		t.Fatalf("compile components with schedule: %v", err)
	}
	if mod.Outputs[0].DType != "i64" {
		t.Fatalf("expected host dtype i64, got %s", mod.Outputs[0].DType)
	}
	if got := strings.Join(mod.Outputs[0].Axes, " "); got != "z h w" {
		t.Fatalf("expected schedule layout 'z h w', got %q", got)
	}
	if mod.Outputs[0].Dims[0] != 4 || mod.Outputs[0].Dims[1] != 6 || mod.Outputs[0].Dims[2] != 8 {
		t.Fatalf("expected dims [4 6 8], got %v", mod.Outputs[0].Dims)
	}
	// Default schedule dump must parse back cleanly!
	if _, err := schedule.Parse(mod.DefaultSchedule); err != nil {
		t.Fatalf("default schedule failed to parse: %v\n%s", err, mod.DefaultSchedule)
	}
}

func TestNativeSpatialResultNames(t *testing.T) {
	lib, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	an := check.Analyze([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(lib)},
		{Path: "use.tensy", Src: `pool(x[p]) = sum{p'} maxpool(x)
join(x[p], y[p']) = sum{p"} concat(x, y)
up(x[p c], w[r c c']) = sum{(p' c')} upconv_nb(x, w)
`},
	})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	for fn, op := range map[string]string{"pool": "reduce_window", "join": "concatenate", "up": "dot_general"} {
		mod, err := Compile(an, fn, Options{Dims: map[string]int64{"p": 5, "p'": 2, "r": 2, "c": 3, "c'": 4}})
		if err != nil {
			t.Fatalf("%s: %v", fn, err)
		}
		if !strings.Contains(mod.MLIR, "stablehlo."+op) || !strings.Contains(mod.MLIR, "-> tensor<f32>") {
			t.Fatalf("expected %s and a scalar result for %s:\n%s", op, fn, mod.MLIR)
		}
	}
}

func TestMaxpool2D(t *testing.T) {
	an := loadExamples(t, "stdlib.tensy")
	mod, err := Compile(an, "maxpool2d", Options{Dims: map[string]int64{"h": 5, "w": 7}})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(mod.MLIR, "stablehlo.reduce_window") != 2 || !strings.Contains(mod.MLIR, "tensor<2x3xf32>") {
		t.Fatalf("expected two pooling passes with a 2x3 result:\n%s", mod.MLIR)
	}
}

func TestExtentConstraintsAtSpecialization(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "extent.tensy", Src: `use(x[p], y[q])
    z = y{p=q}
    p + z
inline(x[p], y[q]) = x + y{p=q}
dot(x[p], y[q]) = x *p y{p=q}
`}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	opts := Options{Dims: map[string]int64{"p": 3, "q": 3}}
	if _, err := Compile(an, "use", opts); err != nil {
		t.Fatal(err)
	}
	opts.Dims["q"] = 5
	if _, err := Compile(an, "use", opts); err == nil || !strings.Contains(err.Error(), "conflicting extents for index 'p'") {
		t.Fatalf("expected an extent conflict, got %v", err)
	}
	opts.Dims["q"] = 1
	for _, name := range []string{"inline", "dot"} {
		if _, err := Compile(an, name, opts); err == nil || !strings.Contains(err.Error(), "conflicting extents for index 'p'") {
			t.Fatalf("%s should reject singleton expansion, got %v", name, err)
		}
	}
}

func TestRecordFieldIndicesStayLocal(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "grid.tensy", Src: `type Grid
    data : [p c]float
pack(x[b p c]) → [b]Grid = Grid(data=x)
read(x : [b]Grid) = x.data
sample(x[n h d]) = read{n}(pack{n h d}(x))
`}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	mod, err := Compile(an, "sample", Options{Dims: map[string]int64{"n": 2, "h": 5, "d": 3}})
	if err != nil {
		t.Fatal(err)
	}
	out := mod.Outputs[0]
	if !equalStrSlice(out.Axes, []string{"n", "p", "c"}) {
		t.Fatalf("expected outer n and private field indices p c, got %v", out)
	}
}

func TestTensorExtents(t *testing.T) {
	an := loadExamples(t, "dependent.tensy")
	opts := Options{Dims: map[string]int64{"b": 3, "s": 4, "t": 3, "d": 1}}
	for name, op := range map[string]string{"token_count": "stablehlo.reduce", "selected_lengths": "stablehlo.gather"} {
		mod, err := Compile(an, name, opts)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(mod.MLIR, op) {
			t.Errorf("expected %s in %s", op, mod.MLIR)
		}
	}
	if _, err := Compile(an, "sequence_sum", opts); err == nil || !strings.Contains(err.Error(), "ragged") {
		t.Fatalf("expected ragged storage error, got %v", err)
	}
}

func TestDenseGraphRows(t *testing.T) {
	an := loadExamples(t, "stdlib.tensy", "graph_rows.tensy")
	mod, err := Compile(an, "gat_rows", Options{FloatDType: "f32", Dims: map[string]int64{"v": 3, "e": 2, "m": 4, "m'": 5}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(mod.MLIR, "stablehlo.gather") {
		t.Fatal("missing neighbor gather")
	}
}

func TestNumericBindings(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "numeric.tensy", Src: `type Batch int
type Time int
b : Batch = 3
t : [b]Time = [1 14 9]
u : [3]&t = [0,2,1]
refs() = u
grid()
    i = 32
    j = 20
    for i j. i^2 - 2 * j + 3
ramp()
    i : int = 3
    for i. i + |i|
count(x[i]) = sum{i} 1
`}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	for name, want := range map[string]string{"refs": "dense<[0, 2, 1]> : tensor<3xi64>", "grid": "tensor<32x20xi64>", "ramp": "stablehlo.iota", "count": "stablehlo.broadcast_in_dim"} {
		t.Run(name, func(t *testing.T) {
			mod, err := Compile(an, name, Options{Dims: map[string]int64{"i": 32}})
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(mod.MLIR, want) {
				t.Fatalf("missing %s in %s", want, mod.MLIR)
			}
		})
	}
}

func TestNominalTypeCannotSupplyAnAxisSize(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "extent.tensy", Src: `type Spatial int
p q : Spatial
outer(x[p], y[q]) = x * y
`}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	if _, err := Compile(an, "outer", Options{Dims: map[string]int64{"p": 3, "Spatial": 3}}); err == nil {
		t.Fatal("q needs its own size")
	}
	if _, err := Compile(an, "outer", Options{Dims: map[string]int64{"p": 3, "q": 5}}); err != nil {
		t.Fatal(err)
	}
}

func TestScatterRequiresCoordinate(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "bins.tensy", Src: `v = 3
match(val[b s], idx : [b s]int) = sum{s} val * (idx == v)
`}})
	if len(an.Diags) > 0 {
		t.Fatal(an.Diags)
	}
	mod, err := Compile(an, "match", Options{Dims: map[string]int64{"b": 2, "s": 3}})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(mod.MLIR, "stablehlo.scatter") {
		t.Fatal("a scalar comparison must not scatter")
	}
}

func TestPrecisionScope(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "f.tensy", Src: `project(x[b i], w[i o])
    h = x *i w
    sum{o} h
`}})
	if len(an.Diags) != 0 {
		t.Fatal(an.Diags)
	}
	mode, err := precision.Parse("*: f32\nproject/h: storage bf16; compute bf16; accumulate f32")
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{Precision: mode, Dims: map[string]int64{"b": 2, "i": 3, "o": 5}}
	mod, err := Compile(an, "project", opts)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"(tensor<2x3xbf16>, tensor<3x5xbf16>) -> tensor<2x5xf32>",
		"(tensor<2x5xf32>) -> tensor<2x5xbf16>",
		"(tensor<2x5xf32>, tensor<f32>) -> tensor<2xf32>",
	} {
		if !strings.Contains(mod.MLIR, want) {
			t.Fatalf("missing %s in %s", want, mod.MLIR)
		}
	}
	opts.Precision, err = precision.Parse("project/missing: bf16")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Compile(an, "project", opts); err == nil {
		t.Fatal("unmatched precision rule")
	}
	if _, err := schedule.Parse("*: dtype f64"); err == nil {
		t.Fatal("dtype still changes a schedule")
	}
}

func TestInspectCallContexts(t *testing.T) {
	an := check.Analyze([]check.SourceFile{{Path: "pair.tensy", Src: `double(x[i]) = x + x
pair(x[i])
    a = double(x)
    b = double(x)
    a + b
`}})
	p, err := precision.Parse("*: f32\npair/a: storage bf16")
	if err != nil {
		t.Fatal(err)
	}
	s, err := schedule.Parse("*: separable off\nout: layout i")
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{Precision: p, Schedule: s, Dims: map[string]int64{"i": 12}}
	plain, err := Compile(an, "pair", opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.Inspection = &Inspection{}
	inspected, err := Compile(an, "pair", opts)
	if err != nil {
		t.Fatal(err)
	}
	if inspected.MLIR != plain.MLIR {
		t.Fatal("inspection changed emitted StableHLO")
	}
	var calls []BindingDecision
	for _, b := range opts.Inspection.Bindings {
		if b.Name == "double" {
			calls = append(calls, b)
		}
	}
	if len(calls) != 2 || calls[0].CallLine != 3 || calls[1].CallLine != 4 || calls[0].DType != "bf16" || calls[0].Mode.Lines != (precision.Lines{Storage: 2, Compute: 1, Accumulate: 1}) || calls[1].DType != "f32" || calls[1].Mode.Lines.Storage != 1 {
		t.Fatalf("wrong call origins: %+v", calls)
	}
	if opts.Inspection.Schedule["out layout"].Line != 2 || opts.Inspection.Schedule["separable"].Line != 1 {
		t.Fatal(opts.Inspection.Schedule)
	}
}
