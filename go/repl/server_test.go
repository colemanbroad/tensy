package repl

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func postJSON(t *testing.T, h http.Handler, path string, body any) *httptest.ResponseRecorder {
	t.Helper()
	b, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(b))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestREPLServer(t *testing.T) {
	srv, err := NewServer("")
	if err != nil {
		t.Fatalf("NewServer: %v", err)
	}
	defer srv.Close()
	h := srv.Handler()

	t.Run("static_index", func(t *testing.T) {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != 200 {
			t.Fatalf("GET /: status %d", rec.Code)
		}
		if !strings.Contains(rec.Body.String(), "Tensy REPL") {
			t.Fatalf("GET /: unexpected index body")
		}
	})

	t.Run("check_valid_and_invalid", func(t *testing.T) {
		code := "type Y int\ntype X int\ny : Y\nx : X\nf(a[y x]) -> [y x]float\n    b = a * 2.0\n    b + 1.0\n"
		rec := postJSON(t, h, "/api/check", checkReq{Code: code})
		if rec.Code != 200 {
			t.Fatalf("status %d", rec.Code)
		}
		var resp checkResp
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if !resp.OK || len(resp.Funcs) != 1 || resp.Funcs[0].Name != "f" {
			t.Fatalf("unexpected check resp: %+v", resp)
		}
		if resp.Domains["y"] != "Y" || resp.Domains["x"] != "X" {
			t.Fatalf("missing domains: %+v", resp.Domains)
		}
		if resp.Funcs[0].Locals["b"] == "" {
			t.Fatalf("missing local shape for b: %+v", resp.Funcs[0].Locals)
		}

		// Missing-axis contraction error check
		bad := "type Y int\ntype X int\ny : Y\nx : X\nf(a[y], b[x])\n    a *x b\n"
		rec2 := postJSON(t, h, "/api/check", checkReq{Code: bad})
		var resp2 checkResp
		_ = json.Unmarshal(rec2.Body.Bytes(), &resp2)
		if resp2.OK || len(resp2.Diags) == 0 || !strings.Contains(resp2.Diags[0].Message, "lacks index") {
			t.Fatalf("expected missing-index diagnostic for bad code, got %+v", resp2)
		}
	})

	t.Run("run_2d_wave_and_cache", func(t *testing.T) {
		code := `type Y int
type X int
y : Y
x : X
wave(k : float) -> [y x]float
    yn[y] = (2.0 * y / (|y| - 1)) - 1.0
    xn[x] = (2.0 * x / (|x| - 1)) - 1.0
    sin(k * xn) * cos(k * yn)
`
		req := runReq{
			Code:  code,
			Fn:    "wave",
			Dims:  map[string]int64{"y": 16, "x": 16},
			DType: "f32",
			Seed:  7,
		}
		rec := postJSON(t, h, "/api/run", req)
		var resp runResp
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if !resp.OK {
			t.Fatalf("run failed: %s", resp.Error)
		}
		if len(resp.Outputs) != 1 || len(resp.Outputs[0].Values) != 256 {
			t.Fatalf("expected 16x16 output, got %+v", resp.Outputs)
		}
		gotAxes := strings.Join(resp.Outputs[0].Axes, " ")
		gotDoms := strings.Join(resp.Outputs[0].Domains, " ")
		if (gotAxes != "x y" || gotDoms != "X Y") && (gotAxes != "y x" || gotDoms != "Y X") {
			t.Fatalf("unexpected axes/domains: axes=%q doms=%q", gotAxes, gotDoms)
		}
		if resp.CachedXla {
			t.Fatalf("first run should not be cached")
		}
		// Second run with different seed should hit the PJRT executable cache!
		req.Seed = 99
		rec2 := postJSON(t, h, "/api/run", req)
		var resp2 runResp
		_ = json.Unmarshal(rec2.Body.Bytes(), &resp2)
		if !resp2.OK || !resp2.CachedXla {
			t.Fatalf("expected cached XLA hit on second run, got ok=%v cached=%v", resp2.OK, resp2.CachedXla)
		}
		req.Precision = "wave/yn: storage bf16"
		rec3 := postJSON(t, h, "/api/run", req)
		var mixed runResp
		if err := json.Unmarshal(rec3.Body.Bytes(), &mixed); err != nil {
			t.Fatal(err)
		}
		if !mixed.OK || mixed.CachedXla || !strings.Contains(mixed.MLIR, "bf16") {
			t.Fatalf("expected new executable with bf16 storage, cached=%v error=%s", mixed.CachedXla, mixed.Error)
		}
	})

	t.Run("run_lsd3d_preset_and_struct_outputs", func(t *testing.T) {
		b, err := os.ReadFile("../../examples/lsd.tensy")
		if err != nil {
			t.Fatalf("read lsd.tensy: %v", err)
		}
		req := runReq{
			Code:        string(b),
			Fn:          "lsd3d",
			Dims:        map[string]int64{"z": 8, "y": 12, "x": 12, "d": 3, "kz": 7, "ky": 9, "kx": 9, "lb": 6},
			DType:       "f32",
			InputPreset: "lsd3d",
		}
		rec := postJSON(t, h, "/api/run", req)
		var resp runResp
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if !resp.OK {
			t.Fatalf("lsd3d run failed: %s", resp.Error)
		}
		// Descriptor has 6 struct fields: off, va, zy, zx, yx, cnt
		if len(resp.Outputs) != 6 {
			t.Fatalf("expected 6 Descriptor output leaves, got %d", len(resp.Outputs))
		}
		if resp.Outputs[0].Path != "out.off" || len(resp.Outputs[0].Dims) != 4 {
			t.Fatalf("unexpected first leaf: %+v", resp.Outputs[0].Path)
		}
		if resp.MLIRStats.Convs == 0 || resp.MLIRStats.Ifs == 0 {
			t.Fatalf("expected convs & ifs in LSD MLIR, got %+v", resp.MLIRStats)
		}
	})

	t.Run("run_with_ad_grad_and_diagram", func(t *testing.T) {
		code := `i : int
o : int
loss(x[i], w[i o]) -> float
    y = tanh(x *i w)
    sum{o} y^2
`
		rec := postJSON(t, h, "/api/run", runReq{
			Code:    code,
			Fn:      "loss",
			Dims:    map[string]int64{"i": 6, "o": 4},
			DType:   "f64",
			GradWrt: "w",
		})
		var resp runResp
		if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if !resp.OK {
			t.Fatalf("AD run failed: %s", resp.Error)
		}
		if resp.ADCode == "" || len(resp.Outputs) != 1 || len(resp.Outputs[0].Values) != 24 {
			t.Fatalf("expected 6x4 grad output + AD code, got outputs=%d adLen=%d", len(resp.Outputs), len(resp.ADCode))
		}
		if resp.DiagramGraph == nil || len(resp.DiagramGraph.Nodes) == 0 {
			t.Fatalf("expected non-empty Penrose diagram graph")
		}

		// /api/diagram endpoint
		recD := postJSON(t, h, "/api/diagram", diagReq{Code: code, Fn: "loss"})
		if recD.Code != 200 || !strings.Contains(recD.Body.String(), "mermaid") {
			t.Fatalf("diagram endpoint failed: %d %s", recD.Code, recD.Body.String())
		}
	})

	t.Run("ui_presets_smoke", func(t *testing.T) {
		// /api/example
		reqEx := httptest.NewRequest(http.MethodGet, "/api/example?name=lsd.tensy", nil)
		recEx := httptest.NewRecorder()
		h.ServeHTTP(recEx, reqEx)
		if recEx.Code != 200 || !strings.Contains(recEx.Body.String(), "lsd3d") {
			t.Fatalf("/api/example failed: %d", recEx.Code)
		}

		// 3D Connected Components
		compSrc, err := os.ReadFile("../../examples/components.tensy")
		if err != nil {
			t.Fatalf("read components: %v", err)
		}
		recC := postJSON(t, h, "/api/run", runReq{
			Code:        string(compSrc),
			Fn:          "components",
			Dims:        map[string]int64{"z": 8, "h": 12, "w": 12},
			Statics:     map[string]int64{"steps": 16},
			DType:       "f32",
			InputPreset: "components3d",
		})
		var respC runResp
		_ = json.Unmarshal(recC.Body.Bytes(), &respC)
		if !respC.OK || len(respC.Outputs) != 1 || len(respC.Outputs[0].Dims) != 3 {
			t.Fatalf("components3d failed: ok=%v err=%s", respC.OK, respC.Error)
		}

		// MoE Capacity Dispatch
		moeSrc, err := os.ReadFile("../../examples/moe.tensy")
		if err != nil {
			t.Fatalf("read moe: %v", err)
		}
		recM := postJSON(t, h, "/api/run", runReq{
			Code:    string(moeSrc),
			Fn:      "moe_capacity",
			Dims:    map[string]int64{"n": 12, "m": 8, "f": 16, "e": 4},
			Statics: map[string]int64{"k": 2, "cap": 10},
			DType:   "f32",
		})
		var respM runResp
		_ = json.Unmarshal(recM.Body.Bytes(), &respM)
		if !respM.OK || len(respM.Outputs) != 1 {
			t.Fatalf("moe_capacity failed: ok=%v err=%s", respM.OK, respM.Error)
		}

		// GPT-2 Forward + AD Gradients
		gptSrc, err := os.ReadFile("../../examples/gpt2.tensy")
		if err != nil {
			t.Fatalf("read gpt2: %v", err)
		}
		recG := postJSON(t, h, "/api/run", runReq{
			Code:    string(gptSrc),
			Fn:      "gptloss",
			Dims:    map[string]int64{"b": 2, "pos": 8, "dim": 16, "h": 2, "c": 8, "f": 32, "l": 2, "vo": 24},
			DType:   "f32",
			GradWrt: "p",
		})
		var respG runResp
		_ = json.Unmarshal(recG.Body.Bytes(), &respG)
		if !respG.OK || len(respG.Outputs) == 0 || respG.ADCode == "" {
			t.Fatalf("gpt2 AD failed: ok=%v err=%s", respG.OK, respG.Error)
		}
	})
}
