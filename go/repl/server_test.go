package repl

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"tensy/examples"
)

// preset is the part of a page's preset that the server needs.
type preset struct{ id, code, fn, dims, statics, grad, picture string }

// presets reads the examples offered by the page, so that they cannot go stale.
func presets(t *testing.T) []preset {
	src, err := os.ReadFile("web/app.js")
	if err != nil {
		t.Fatal(err)
	}
	list, _, _ := strings.Cut(string(src), "Colormap LUTs")
	var out []preset
	for _, part := range strings.Split(list, "\n      id: ")[1:] {
		get := func(key string) string {
			part := strings.ReplaceAll(part, `\'`, "′")
			m := regexp.MustCompile(`(?s)\n      ` + key + ": (?:'([^']*)'|\"([^\"]*)\"|`(.*?)`)").FindStringSubmatch("\n      id: " + part)
			if m == nil {
				return ""
			}
			return m[1] + m[2] + m[3]
		}
		p := preset{get("id"), get("code"), get("fn"), get("dims"), get("statics"), get("gradWrt"), get("inputPreset")}
		if name := get("example"); name != "" {
			src, err := examples.Files.ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			p.code = string(src)
		}
		out = append(out, p)
	}
	return out
}

func numbers(t *testing.T, list string) map[string]int64 {
	out := map[string]int64{}
	for _, part := range strings.Fields(list) {
		k, v, _ := strings.Cut(part, "=")
		n, err := strconv.ParseInt(v, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		out[k] = n
	}
	return out
}

func TestServer(t *testing.T) {
	s, err := NewServer()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	call := func(path string, body, reply any) {
		t.Helper()
		src, _ := json.Marshal(body)
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest("POST", path, bytes.NewReader(src)))
		if err := json.Unmarshal(w.Body.Bytes(), reply); w.Code != 200 || err != nil {
			t.Fatalf("%s: status %d, %v", path, w.Code, err)
		}
	}
	all := presets(t)
	if len(all) != 8 {
		t.Fatalf("found %d presets", len(all))
	}
	for _, p := range all {
		req := runRequest{Code: p.code, Fn: p.fn, Dims: numbers(t, p.dims), Statics: numbers(t, p.statics), DType: "f32", GradWrt: p.grad, InputPreset: p.picture, Seed: 42}
		var out runReply
		call("/api/run", req, &out)
		if !out.OK || len(out.Outputs) == 0 || out.CachedXla {
			t.Fatalf("%s: %s", p.id, out.Error)
		}
		for _, x := range out.Outputs {
			if x.Bad > 0 || p.grad == "" && x.Min == x.Max {
				t.Errorf("%s: %s has %d bad values and range %v to %v", p.id, x.Path, x.Bad, x.Min, x.Max)
			}
		}
		if call("/api/run", req, &out); !out.CachedXla {
			t.Errorf("%s was compiled twice", p.id)
		}
		var check checkReply
		if call("/api/check", checkRequest{p.code}, &check); !check.OK || len(check.Funcs) == 0 || len(check.Indices) == 0 {
			t.Errorf("%s: %+v", p.id, check)
		}
		var picture map[string]any
		if call("/api/diagram", diagramRequest{p.code, p.fn}, &picture); !strings.Contains(picture["dot"].(string), "digraph") {
			t.Errorf("%s has no diagram", p.id)
		}
	}

	var bad checkReply
	call("/api/check", checkRequest{"f(a[y], b[x]) = a + b\n"}, &bad)
	if bad.OK || len(bad.Errors) != 1 || bad.Errors[0].Line != 1 {
		t.Errorf("a silent outer product passed: %+v", bad)
	}
	req := runRequest{Code: "f(x[n])\n    y = x * x\n    sum{n} y\n", Dims: map[string]int64{"n": 6}, DType: "f64", GradWrt: "x", Probes: []string{"f/y"}, Precision: "f/y: storage bf16"}
	var out runReply
	call("/api/run", req, &out)
	if !out.OK || out.EntryFn != "f" || len(out.Outputs) != 3 || !strings.Contains(out.MLIR, "bf16") {
		t.Errorf("a gradient with a probe and a precision policy: %q, %d outputs", out.Error, len(out.Outputs))
	}
}
