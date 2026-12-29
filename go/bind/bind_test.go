package bind

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/plan"
	"tensy/syntax"
)

const program = `package main

import (
	"fmt"

	"tensy/pjrt"
)

func main() {
	client, err := pjrt.NewClient("cpu")
	if err != nil {
		panic(err)
	}
	p, err := Compile(client)
	if err != nil {
		panic(err)
	}
	in := In{X: NewInX(), W: NewInW(), PBias: NewInPBias()}
	in.X.Set(B(1), I(2), 5)
	in.W.Set(I(2), O(3), 7)
	in.PBias.Set(O(0), 1)
	out, probe, err := p.Call(in)
	if err != nil {
		panic(err)
	}
	fmt.Println("result", out.Out.At(1, 3), out.Out.At(0, 0), probe.MlpH.At(1, 3), out.Out.Dims)
	_, _, err = p.Call(In{})
	fmt.Println("empty", err != nil)
}
`

// The generated package compiles and runs.
func TestGenerate(t *testing.T) {
	files := []*syntax.File{syntax.Parse("mlp", "type P\n    bias : [o]float\nmlp(x[b i], w[i o], p : P) → [b o]\n    h = x *i w + p.bias\n    2 * h\n")}
	h, err := plan.Log("mlp/h")
	if err != nil {
		t.Fatal(err)
	}
	m, err := compile.Compile(files, "mlp", compile.Options{Dims: map[string]int64{"b": 2, "i": 3, "o": 4}, Plan: plan.Plan{h}})
	if err != nil {
		t.Fatal(err)
	}
	code, err := Generate(m, "mlp", "main")
	if err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp("..", "bindtest")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	for name, src := range map[string]string{"bind.go": code, "main.go": program} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command("go", "run", "./"+filepath.Base(dir))
	cmd.Dir = ".."
	out, err := cmd.CombinedOutput()
	if err != nil || !strings.Contains(string(out), "result 70 2 35 [2 4]\nempty true\n") {
		t.Fatalf("%v\n%s\n%s", err, out, code)
	}
}
