package bind

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"tensy/check"
	"tensy/pjrt"
	"tensy/stablehlo"
)

func TestGenerateAndExecuteGoBindingWithProbes(t *testing.T) {
	src := `type Batch int
type In int
type Out int
b : Batch
i : In
o : Out
j = 3

mlp(x[b i], w[i o], bias[o]) -> [b o]float
    h = x *i w + bias
    h * (h > 0)
`
	an := check.Analyze([]check.SourceFile{{Path: "mlp.tensy", Src: src}})
	if len(an.Diags) > 0 {
		t.Fatalf("check failed: %v", an.Diags)
	}

	// 1. Verify StableHLO external probe capture + unmatched probe soft reporting.
	mod, err := stablehlo.Compile(an, "mlp", stablehlo.Options{
		FloatDType: "f32",
		Dims:       map[string]int64{"b": 2, "i": 3, "o": 4},
		Probes:     []string{"mlp/h", "**/h[b=1]", "mlp/does_not_exist"},
	})
	if err != nil {
		t.Fatalf("stablehlo compile: %v", err)
	}
	if mod.MainOutputCount != 1 || len(mod.Probes) != 2 {
		t.Fatalf("expected 1 main + 2 probes, got main=%d probes=%d (%+v)", mod.MainOutputCount, len(mod.Probes), mod.Probes)
	}
	if len(mod.UnmatchedProbes) != 1 || mod.UnmatchedProbes[0] != "mlp/does_not_exist" {
		t.Fatalf("expected 1 unmatched probe, got %v", mod.UnmatchedProbes)
	}
	// Verify PJRT execution returns main output + full probe `h` + sliced probe `h[b=1]`!
	client, err := pjrt.NewClient("cpu")
	if err != nil {
		t.Fatalf("pjrt client: %v", err)
	}
	defer client.Destroy()
	ex, err := pjrt.CompileStableHLO(client, mod.MLIR)
	if err != nil {
		t.Fatalf("pjrt compile: %v", err)
	}
	defer ex.Destroy()
	bx, _ := pjrt.ArrayToBufferF32(client, []float32{1, 2, 3, -1, -2, -3}, 2, 3)
	bw, _ := pjrt.ArrayToBufferF32(client, []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1}, 3, 4)
	bb, _ := pjrt.ArrayToBufferF32(client, []float32{0.5, -0.5, 0.25, 0}, 4)
	defer bx.Destroy()
	defer bw.Destroy()
	defer bb.Destroy()
	outs, err := ex.Execute(bx, bw, bb).Done()
	if err != nil {
		t.Fatalf("pjrt exec: %v", err)
	}
	defer func() {
		for _, o := range outs {
			_ = o.Destroy()
		}
	}()
	if len(outs) != 3 {
		t.Fatalf("expected 3 PJRT outputs (1 main + 2 probes), got %d", len(outs))
	}
	hSlice, hSliceDims, _ := pjrt.BufferToArrayF32(outs[2])
	// For b=1, x = [-1, -2, -3], h = [-0.5, -2.5, -2.75, -3.0]
	if len(hSliceDims) != 1 || hSliceDims[0] != 4 || math.Abs(float64(hSlice[0])-(-0.5)) > 1e-5 {
		t.Fatalf("unexpected sliced probe h[b=1]: dims=%v vals=%v", hSliceDims, hSlice)
	}

	// 2. Generate Go binding source and verify it compiles with `go build` inside a temp package!
	code, err := Generate(an, Options{
		Package:    "mlpbind",
		EntryFn:    "mlp",
		FloatDType: "f32",
		Dims:       map[string]int64{"b": 2, "i": 3, "o": 4},
		Probes:     []string{"mlp/h"},
	})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	for _, want := range []string{
		"type Batch int64",
		"type In int64",
		"type Out int64",
		"func (t *OutOutTensor) At(b Batch, o Out) float32",
		"func (r *Runner) Call(in Inputs) (Result, Probes, Status, error)",
	} {
		if !strings.Contains(code, want) {
			t.Fatalf("generated binding missing %q:\n%s", want, code)
		}
	}

	// Write into a temporary subpackage under go/ and verify `go build` succeeds cleanly!
	tmpDir, err := os.MkdirTemp("..", "bindgen_check_*")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(tmpDir)
	if err := os.WriteFile(filepath.Join(tmpDir, "mlp_bind.go"), []byte(code), 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "build", "./"+filepath.Base(tmpDir))
	cmd.Dir = ".."
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("generated Go binding failed to compile: %v\n%s\n--- code ---\n%s", err, string(out), code)
	}
}
