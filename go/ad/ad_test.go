package ad

import (
	"os"
	"strings"
	"testing"

	"tensy/check"
	"tensy/stablehlo"
)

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
