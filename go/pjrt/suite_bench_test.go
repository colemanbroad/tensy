package pjrt

import (
	"fmt"
	"os"
	"testing"
	"time"

	xla "github.com/gomlx/go-xla/pjrt"
	"tensy/ad"
	"tensy/check"
	"tensy/stablehlo"
)

type suiteCase struct {
	model     string
	config    string
	fn        string
	files     []string
	gradWrt   string // if non-empty, differentiate `fn` wrt `gradWrt` and run `<fn>_grad_<gradWrt>` (or `_vjp_`)
	expand    bool   // if true, call ad.ExpandGrads
	dims      map[string]int64
	statics   map[string]int64
	leafDims  map[string][]int64
	repeats   int
}

func makeUnetLeafs(B, P int64) map[string][]int64 {
	dconv := func(pfx string, cin, cout int64) map[string][]int64 {
		return map[string][]int64{
			pfx + ".wa": {3, cin, cout}, pfx + ".wb": {3, cout, cout},
			pfx + ".ga": {cout}, pfx + ".sa": {cout}, pfx + ".gb": {cout}, pfx + ".sb": {cout},
		}
	}
	m := map[string][]int64{"x": {B, P, 4}, "w.wo": {16, 4}, "w.bo": {4}}
	merge := func(src map[string][]int64) {
		for k, v := range src {
			m[k] = v
		}
	}
	merge(dconv("w.inc", 4, 16))
	merge(dconv("w.d1", 16, 32))
	merge(dconv("w.d2", 32, 64))
	merge(dconv("w.d3", 64, 64))
	merge(dconv("w.d4", 64, 128))
	up := func(pfx string, cin, skip, cout int64) {
		m[pfx+".wt"] = []int64{2, cin, cout}
		m[pfx+".bt"] = []int64{cout}
		merge(dconv(pfx+".k", skip+cout, cout))
	}
	up("w.u1", 128, 64, 64)
	up("w.u2", 64, 64, 32)
	up("w.u3", 32, 32, 16)
	up("w.u4", 16, 16, 16)
	return m
}

func runSuiteCase(t *testing.T, client *xla.Client, stdSrc string, sc suiteCase) {
	t.Helper()
	srcFiles := []check.SourceFile{{Path: "stdlib.tensy", Src: stdSrc}}
	for _, f := range sc.files {
		b, err := os.ReadFile("../../examples/" + f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		srcFiles = append(srcFiles, check.SourceFile{Path: f, Src: string(b)})
	}

	t0 := time.Now()
	entryFn := sc.fn
	if sc.expand {
		var err error
		srcFiles, err = ad.ExpandGrads(srcFiles)
		if err != nil {
			t.Fatalf("%s (%s) ExpandGrads: %v", sc.model, sc.config, err)
		}
	} else if sc.gradWrt != "" {
		gSrc, err := ad.Differentiate(srcFiles, sc.fn, sc.gradWrt, "auto")
		if err != nil {
			t.Fatalf("%s (%s) AD: %v", sc.model, sc.config, err)
		}
		srcFiles[len(srcFiles)-1].Src += "\n" + gSrc
		anTmp := check.Analyze(srcFiles)
		if _, ok := anTmp.Funcs[sc.fn+"_grad_"+sc.gradWrt]; ok {
			entryFn = sc.fn + "_grad_" + sc.gradWrt
		} else {
			entryFn = sc.fn + "_vjp_" + sc.gradWrt
		}
	}
	an := check.Analyze(srcFiles)
	if len(an.Diags) > 0 {
		t.Fatalf("%s (%s) check errors: %v", sc.model, sc.config, an.Diags)
	}
	mod, err := stablehlo.Compile(an, entryFn, stablehlo.Options{
		FloatDType: "f32",
		Dims:       sc.dims,
		StaticArgs: sc.statics,
		LeafDims:   sc.leafDims,
	})
	if err != nil {
		t.Fatalf("%s (%s) stablehlo: %v", sc.model, sc.config, err)
	}
	goMs := float64(time.Since(t0).Nanoseconds()) / 1e6

	xlaMs, st := timeExec(t, client, mod, 5, sc.repeats)
	fmt.Printf("%-24s | %-28s | %8.2f | %8.1f | %13s %-13s\n",
		sc.model, sc.config, goMs, xlaMs, st.fmtMedIQR(), st.fmtP10P90())
}

func TestBenchGoPJRTSuite(t *testing.T) {
	if os.Getenv("TENSY_BENCH_SUITE") == "" {
		t.Skip("set TENSY_BENCH_SUITE=1 to run full multi-scale benchmark suite")
	}
	client, err := NewClient("cpu")
	if err != nil {
		t.Fatalf("NewClient: %v", err)
	}
	defer client.Destroy()

	stdBytes, err := os.ReadFile("../../examples/stdlib.tensy")
	if err != nil {
		t.Fatal(err)
	}
	stdSrc := string(stdBytes)

	cases := []suiteCase{
		// 1. GPT-2 forward loss (3 scales)
		{model: "gpt2 (fwd)", config: "S: L=2 M=32 B=2 N=16 V=128", fn: "gptloss", files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 2, "pos": 16, "dim": 32, "h": 2, "c": 16, "f": 128, "l": 2, "vo": 128, "j": 3}, repeats: 30},
		{model: "gpt2 (fwd)", config: "M: L=4 M=64 B=4 N=32 V=256", fn: "gptloss", files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 4, "pos": 32, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 4, "vo": 256, "j": 3}, repeats: 30},
		{model: "gpt2 (fwd)", config: "L: L=6 M=128 B=4 N=64 V=512", fn: "gptloss", files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 4, "pos": 64, "dim": 128, "h": 4, "c": 32, "f": 512, "l": 6, "vo": 512, "j": 3}, repeats: 20},

		// 2. GPT-2 grad wrt p (Go src->src AD, 3 scales)
		{model: "gpt2 (grad p)", config: "S: L=2 M=32 B=2 N=16 V=128", fn: "gptloss", gradWrt: "p", files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 2, "pos": 16, "dim": 32, "h": 2, "c": 16, "f": 128, "l": 2, "vo": 128, "j": 3}, repeats: 30},
		{model: "gpt2 (grad p)", config: "M: L=3 M=64 B=4 N=24 V=128", fn: "gptloss", gradWrt: "p", files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 4, "pos": 24, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 3, "vo": 128, "j": 3}, repeats: 20},
		{model: "gpt2 (grad p)", config: "L: L=4 M=128 B=4 N=32 V=256", fn: "gptloss", gradWrt: "p", files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 4, "pos": 32, "dim": 128, "h": 4, "c": 32, "f": 512, "l": 4, "vo": 256, "j": 3}, repeats: 15},

		// 3. GPT-2 5-step AdamW training (Go src->src AD, 2 scales)
		{model: "gpt2 (train 5st)", config: "S: L=2 M=32 B=2 N=16 V=128", fn: "gpttrain", expand: true, files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 2, "pos": 16, "dim": 32, "h": 2, "c": 16, "f": 128, "l": 2, "vo": 128, "j": 3, "s": 5}, repeats: 20},
		{model: "gpt2 (train 5st)", config: "M: L=3 M=64 B=4 N=24 V=128", fn: "gpttrain", expand: true, files: []string{"gpt2.tensy"},
			dims: map[string]int64{"b": 4, "pos": 24, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 3, "vo": 128, "j": 3, "s": 5}, repeats: 20},

		// 4. U-Net 1D (3 spatial scales)
		{model: "unet (fwd)", config: "S: B=2 P=128 C=16..128", fn: "unet", files: []string{"unet.tensy"},
			dims: map[string]int64{"b": 2, "p": 128, "c": 4, "u": 4, "r": 2, "k": 3, "m": 16, "d": 16}, leafDims: makeUnetLeafs(2, 128), repeats: 30},
		{model: "unet (fwd)", config: "M: B=4 P=256 C=16..128", fn: "unet", files: []string{"unet.tensy"},
			dims: map[string]int64{"b": 4, "p": 256, "c": 4, "u": 4, "r": 2, "k": 3, "m": 16, "d": 16}, leafDims: makeUnetLeafs(4, 256), repeats: 30},
		{model: "unet (fwd)", config: "L: B=4 P=512 C=16..128", fn: "unet", files: []string{"unet.tensy"},
			dims: map[string]int64{"b": 4, "p": 512, "c": 4, "u": 4, "r": 2, "k": 3, "m": 16, "d": 16}, leafDims: makeUnetLeafs(4, 512), repeats: 20},

		// 4b. ViT-3D transformer trunk (`trunk` fwd & vjp wrt p, 2 scales)
		{model: "vit3d (trunk fwd)", config: "S: L=4 Tok=64 M=64", fn: "trunk", files: []string{"vit3d.tensy"},
			dims: map[string]int64{"tok": 64, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 4, "j": 3, "ch": 1, "pz": 4, "py": 4, "px": 4}, repeats: 30},
		{model: "vit3d (trunk fwd)", config: "L: L=6 Tok=128 M=128", fn: "trunk", files: []string{"vit3d.tensy"},
			dims: map[string]int64{"tok": 128, "dim": 128, "h": 4, "c": 32, "f": 512, "l": 6, "j": 3, "ch": 1, "pz": 4, "py": 4, "px": 4}, repeats: 20},
		{model: "vit3d (trunk vjp)", config: "S: L=4 Tok=64 M=64", fn: "trunk", gradWrt: "p", files: []string{"vit3d.tensy"},
			dims: map[string]int64{"tok": 64, "dim": 64, "h": 4, "c": 16, "f": 256, "l": 4, "j": 3, "ch": 1, "pz": 4, "py": 4, "px": 4}, repeats: 20},

		// 5. MoE capacity routing (3 scales)
		{model: "moe_capacity (fwd)", config: "S: N=32 M=32 F=64 E=4 K=2", fn: "moe_capacity", files: []string{"moe.tensy"},
			dims: map[string]int64{"n": 32, "m": 32, "f": 64, "e": 4}, statics: map[string]int64{"k": 2, "cap": 24}, repeats: 30},
		{model: "moe_capacity (fwd)", config: "M: N=64 M=64 F=128 E=8 K=2", fn: "moe_capacity", files: []string{"moe.tensy"},
			dims: map[string]int64{"n": 64, "m": 64, "f": 128, "e": 8}, statics: map[string]int64{"k": 2, "cap": 24}, repeats: 30},
		{model: "moe_capacity (fwd)", config: "L: N=128 M=64 F=256 E=8 K=2", fn: "moe_capacity", files: []string{"moe.tensy"},
			dims: map[string]int64{"n": 128, "m": 64, "f": 256, "e": 8}, statics: map[string]int64{"k": 2, "cap": 48}, repeats: 20},

		// 6. VAE (fwd & grad wrt w, 2 scales)
		{model: "vae (fwd)", config: "S: B=16 P=64 K=64 Q=16", fn: "vaeloss", files: []string{"vae.tensy"},
			dims: map[string]int64{"b": 16, "p": 64, "k": 64, "q": 16}, repeats: 30},
		{model: "vae (grad w)", config: "S: B=16 P=64 K=64 Q=16", fn: "vaeloss", gradWrt: "w", files: []string{"vae.tensy"},
			dims: map[string]int64{"b": 16, "p": 64, "k": 64, "q": 16}, repeats: 30},
		{model: "vae (fwd)", config: "L: B=64 P=784 K=256 Q=32", fn: "vaeloss", files: []string{"vae.tensy"},
			dims: map[string]int64{"b": 64, "p": 784, "k": 256, "q": 32}, repeats: 30},
		{model: "vae (grad w)", config: "L: B=64 P=784 K=256 Q=32", fn: "vaeloss", gradWrt: "w", files: []string{"vae.tensy"},
			dims: map[string]int64{"b": 64, "p": 784, "k": 256, "q": 32}, repeats: 30},

		// 7. Diffusion DDPM (fwd, grad wrt w, reverse sample, 2 scales)
		{model: "diffusion (dloss)", config: "S: B=16 D=32 K=64 F=16 T=20", fn: "dloss", files: []string{"diffusion.tensy"},
			dims: map[string]int64{"b": 16, "d": 32, "k": 64, "f": 16, "j": 2, "t": 20, "s": 20}, repeats: 30},
		{model: "diffusion (grad w)", config: "S: B=16 D=32 K=64 F=16 T=20", fn: "dloss", gradWrt: "w", files: []string{"diffusion.tensy"},
			dims: map[string]int64{"b": 16, "d": 32, "k": 64, "f": 16, "j": 2, "t": 20, "s": 20}, repeats: 30},
		{model: "diffusion (grad w)", config: "L: B=64 D=64 K=256 F=32 T=50", fn: "dloss", gradWrt: "w", files: []string{"diffusion.tensy"},
			dims: map[string]int64{"b": 64, "d": 64, "k": 256, "f": 32, "j": 2, "t": 50, "s": 50}, repeats: 30},
		{model: "diffusion (sample)", config: "L: B=64 D=64 K=256 F=32 T=50", fn: "ddpm_sample", files: []string{"diffusion.tensy"},
			dims: map[string]int64{"b": 64, "d": 64, "k": 256, "f": 32, "j": 2, "t": 50, "s": 50}, repeats: 20},

		// 8. GMM EM — diagonal & full-covariance (2 scales each)
		{model: "gmm (em 10it)", config: "S: N=128 K=4 D=8 I=10", fn: "em", files: []string{"gmm.tensy"},
			dims: map[string]int64{"n": 128, "k": 4, "d": 8, "i": 10}, repeats: 30},
		{model: "gmm (em 10it)", config: "L: N=512 K=8 D=16 I=10", fn: "em", files: []string{"gmm.tensy"},
			dims: map[string]int64{"n": 512, "k": 8, "d": 16, "i": 10}, repeats: 30},
		{model: "gmm (em_full 10it)", config: "S: N=128 K=4 D=8 I=10", fn: "em_full", files: []string{"gmm.tensy"},
			dims: map[string]int64{"n": 128, "k": 4, "d": 8, "d'": 8, "i": 10}, repeats: 30},
		{model: "gmm (em_full 10it)", config: "L: N=512 K=8 D=16 I=10", fn: "em_full", files: []string{"gmm.tensy"},
			dims: map[string]int64{"n": 512, "k": 8, "d": 16, "d'": 16, "i": 10}, repeats: 20},

		// 9. Graph neural nets (GCN, GAT, EGNN, 2 scales)
		{model: "graph/gcn (fwd)", config: "S: V=64 E=256 M=32", fn: "gcn", files: []string{"graph.tensy"},
			dims: map[string]int64{"v": 64, "e": 256, "m": 32, "m'": 32}, repeats: 30},
		{model: "graph/gcn (fwd)", config: "L: V=256 E=1024 M=64", fn: "gcn", files: []string{"graph.tensy"},
			dims: map[string]int64{"v": 256, "e": 1024, "m": 64, "m'": 64}, repeats: 30},
		{model: "graph/gat (fwd)", config: "L: V=256 E=1024 M=64", fn: "gat", files: []string{"graph.tensy"},
			dims: map[string]int64{"v": 256, "e": 1024, "m": 64, "m'": 64}, repeats: 30},
		{model: "graph/egnn (fwd)", config: "L: V=256 E=1024 M=64 J=64", fn: "egnnh", files: []string{"graph.tensy"},
			dims: map[string]int64{"v": 256, "e": 1024, "m": 64, "m'": 64, "k": 3, "j": 64}, repeats: 30},

		// 10. 3D Connected Components (2 scales)
		{model: "components (3D)", config: "S: 8x8x8 steps=24", fn: "components", files: []string{"components.tensy"},
			dims: map[string]int64{"z": 8, "h": 8, "w": 8}, statics: map[string]int64{"steps": 24}, repeats: 30},
		{model: "components (3D)", config: "L: 16x16x16 steps=48", fn: "components", files: []string{"components.tensy"},
			dims: map[string]int64{"z": 16, "h": 16, "w": 16}, statics: map[string]int64{"steps": 48}, repeats: 20},

		// 11. DQN with ring replay buffer + Go AD grad (2 scales)
		{model: "dqn (train+AD)", config: "S: F=16 A=4 M=8 S=16 C=32", fn: "dqn", expand: true, files: []string{"dqn.tensy"},
			dims: map[string]int64{"f": 16, "a": 4, "m": 8, "s": 16, "c": 32}, repeats: 30},
		{model: "dqn (train+AD)", config: "L: F=64 A=8 M=32 S=32 C=128", fn: "dqn", expand: true, files: []string{"dqn.tensy"},
			dims: map[string]int64{"f": 64, "a": 8, "m": 32, "s": 32, "c": 128}, repeats: 20},
	}

	fmt.Println("\nGo -> StableHLO -> OpenXLA PJRT CPU (f32, ZERO Python!)  |  Compile + Runtime across scales")
	fmt.Println("--------------------------------------------------------------------------------------------------------------")
	fmt.Printf("%-24s | %-28s | %8s | %8s | %13s %-13s\n",
		"Model", "Params", "Go+AD ms", "XLA ms", "f32 med±IQR", "[p10,p90]")
	fmt.Println("--------------------------------------------------------------------------------------------------------------")
	for _, sc := range cases {
		runSuiteCase(t, client, stdSrc, sc)
	}
	fmt.Println("--------------------------------------------------------------------------------------------------------------")
}
