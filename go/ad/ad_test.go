package ad

import (
	"os"
	"strings"
	"testing"

	"tensy/check"
	"tensy/stablehlo"
)

// A gradient that misses a tuple item or a record field is written as zero times the parameter.
func TestGradientsReachTuplesAndRecords(t *testing.T) {
	for _, body := range []string{
		"(a, s) = (x * p.w, p.w)\n    sum{(b d)} a * s",
		"(a, s) = for b. (x * p.w, p.w)\n    sum{(b d)} a * s",
		"(a, s) = (x * p.w, p.w) if sum{d} x > 0 else (p.w, x)\n    sum{(b d)} a * s",
		"q = for b. p * 2\n    sum{(b d)} x * q.w",
		"(q, s) = for b. (p, x)\n    sum{(b d)} s * q.w",
		"sum{d} p.w",
	} {
		src := "type P\n    w : [d]float\nloss(p : P, x[b d])\n    " + body + "\nf(p : P, x[b d]) -> P = grad{p}(loss)(p, x)\n"
		out, err := ExpandGrads([]check.SourceFile{{Path: "loss.tensy", Src: src}})
		if err != nil {
			t.Errorf("%s: %v", body, err)
			continue
		}
		if an := check.Analyze(out); len(an.Diags) > 0 || strings.Contains(out[0].Src, "w=(0 * p.w)") {
			t.Errorf("%s: %v\n%s", body, an.Diags, out[0].Src)
		}
	}
}

func TestExpandGradsGPT2AndEmitStableHLO(t *testing.T) {
	std, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	gpt, err := os.ReadFile("../../examples/gpt2.tensy")
	if err != nil {
		t.Fatal(err)
	}
	expanded, err := ExpandGrads([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(std)},
		{Path: "gpt2.tensy", Src: string(gpt)},
	})
	if err != nil {
		t.Fatalf("ExpandGrads: %v", err)
	}
	for _, f := range expanded {
		if strings.Contains(f.Src, "grad{") {
			t.Fatalf("grad{ still present in %s", f.Path)
		}
	}
	if !strings.Contains(expanded[1].Src, "gptblock_fwd_res_x_p(") || !strings.Contains(expanded[1].Src, "gptblock_bwd_res_x_p(") {
		t.Fatalf("expected residual-saving gptblock_fwd_res_x_p / gptblock_bwd_res_x_p in expanded gpt2")
	}
	if !strings.Contains(expanded[1].Src, "gptloss_grad_p(") {
		t.Fatalf("expected gptloss_grad_p in expanded gpt2")
	}

	// Also verify --remat (activation checkpointing) mode emits combined gptblock_vjp_x_p cleanly!
	expRemat, err := ExpandGradsWithOptions([]check.SourceFile{
		{Path: "stdlib.tensy", Src: string(std)},
		{Path: "gpt2.tensy", Src: string(gpt)},
	}, Options{Remat: true})
	if err != nil {
		t.Fatalf("ExpandGradsWithOptions(Remat): %v", err)
	}
	if !strings.Contains(expRemat[1].Src, "gptblock_vjp_x_p(") {
		t.Fatalf("expected combined gptblock_vjp_x_p in remat expanded gpt2")
	}
	anRemat := check.Analyze(expRemat)
	for _, d := range anRemat.Diags {
		if d.Severity == "error" {
			t.Fatalf("check error in remat expanded gpt2: %s", d.String())
		}
	}

	an := check.Analyze(expanded)
	for _, d := range an.Diags {
		if d.Severity == "error" {
			t.Fatalf("check error in expanded gpt2: %s", d.String())
		}
	}

	// Compile full 5-step AdamW `gpttrain` directly = StableHLO MLIR (ZERO Python, ZERO jax.grad)!
	mod, err := stablehlo.Compile(an, "gpttrain", stablehlo.Options{
		FloatDType: "f32",
		Dims: map[string]int64{
			"s": 5, "b": 4, "pos": 24, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 3, "vo": 128, "j": 3,
		},
	})
	if err != nil {
		t.Fatalf("stablehlo.Compile(gpttrain): %v", err)
	}
	if !strings.Contains(mod.MLIR, "stablehlo.scatter") {
		t.Fatalf("expected stablehlo.scatter for d_p_we in gpttrain MLIR")
	}
	t.Logf("FULL GPT-2 5-step AdamW training StableHLO MLIR: %d bytes, %d inputs, %d outputs",
		len(mod.MLIR), len(mod.Inputs), len(mod.Outputs))
}
