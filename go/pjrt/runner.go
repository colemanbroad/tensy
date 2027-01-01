// Package pjrt runs compiled programs with OpenXLA.
package pjrt

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"
	"unsafe"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-xla/installer"
	"github.com/gomlx/go-xla/pjrt"

	"tensy/compile"
)

var (
	initOnce sync.Once
	initErr  error
	cachedPl *pjrt.Plugin
)

// Plugin loads the OpenXLA PJRT plugin (default "cpu"), auto-installing the CPU
// plugin binary on first use if not already present.
func Plugin(name string) (*pjrt.Plugin, error) {
	if name == "" {
		name = "cpu"
	}
	if name == "cpu" {
		initOnce.Do(func() {
			pl, err := pjrt.GetPlugin("cpu")
			if err != nil {
				instPath, pErr := installer.DefaultHomeLibPath()
				if pErr != nil {
					initErr = fmt.Errorf("default PJRT install path: %w", pErr)
					return
				}
				targetDir := filepath.Join(instPath, "go-xla")
				stdout := os.Stdout
				os.Stdout = os.Stderr // the installer prints its progress, but programs own the output
				instErr := installer.CPUAutoInstall(targetDir, true, installer.Normal)
				if os.Stdout = stdout; instErr != nil {
					initErr = fmt.Errorf("auto-install PJRT CPU plugin: %w (initial error: %v)", instErr, err)
					return
				}
				pl, err = pjrt.GetPlugin("cpu")
				if err != nil {
					initErr = fmt.Errorf("load PJRT CPU plugin after install: %w", err)
					return
				}
			}
			cachedPl = pl
		})
		return cachedPl, initErr
	}
	return pjrt.GetPlugin(name)
}

// NewClient initializes a PJRT Client for the given plugin ("cpu", "cuda", etc.).
func NewClient(pluginName string) (*pjrt.Client, error) {
	pl, err := Plugin(pluginName)
	if err != nil {
		return nil, err
	}
	var client *pjrt.Client
	var cerr error
	// The hack closes file 2 for a moment. A first timer makes Go open its event queue now, which
	// would otherwise get that number if it came later, and crash when the hack takes it back.
	time.Sleep(time.Nanosecond)
	pjrt.SuppressAbseilLoggingHack(func() {
		client, cerr = pl.NewClient(nil)
	})
	if cerr != nil {
		return nil, fmt.Errorf("new PJRT client: %w", cerr)
	}
	return client, nil
}

// CompileStableHLO JIT-compiles textual StableHLO MLIR directly via OpenXLA PJRT.
func CompileStableHLO(client *pjrt.Client, mlir string) (*pjrt.LoadedExecutable, error) {
	exec, err := client.Compile().WithStableHLO([]byte(mlir)).Done()
	if err != nil {
		return nil, fmt.Errorf("PJRT compile StableHLO: %w", err)
	}
	return exec, nil
}

// Program is a compiled function with named inputs and outputs.
type Program struct {
	*compile.Module
	client *pjrt.Client
	exec   *pjrt.LoadedExecutable
}

func Load(client *pjrt.Client, m *compile.Module) (*Program, error) {
	exec, err := CompileStableHLO(client, m.MLIR)
	if err != nil {
		return nil, err
	}
	return &Program{m, client, exec}, nil
}

func (p *Program) Destroy() { p.exec.Destroy() }

// within stops at a position that lies outside its index. The program itself would read the nearest entry.
func within[T float64 | int64 | int32](l compile.Leaf, xs []T) error {
	for _, x := range xs {
		if l.Count > 0 && (x < 0 || x >= T(l.Count)) {
			return fmt.Errorf("%s holds positions along '%s', which go from 0 to %d, but has %v", l.Path, l.Index, l.Count-1, x)
		}
	}
	return nil
}

// Upload copies numbers to the device in the format of one input.
func Upload(client *pjrt.Client, l compile.Leaf, xs []float64) (*pjrt.Buffer, error) {
	dims, n := make([]int, len(l.Dims)), 1
	for i, d := range l.Dims {
		dims[i] = int(d)
		n *= int(d)
	}
	if n != len(xs) {
		return nil, fmt.Errorf("%s needs %d numbers for its shape %v, not %d", l.Path, n, dims, len(xs))
	}
	for _, x := range xs {
		if l.DType[0] == 'i' && x != math.Trunc(x) || l.DType == "i1" && x != 0 && x != 1 {
			return nil, fmt.Errorf("%s needs %s, not %v", l.Path, map[bool]string{true: "true or false", false: "whole numbers"}[l.DType == "i1"], x)
		}
	}
	if err := within(l, xs); err != nil {
		return nil, err
	}
	switch l.DType {
	case "f64":
		return pjrt.ArrayToBuffer(client, xs, dims...)
	case "f32":
		return pjrt.ArrayToBuffer(client, cast(xs, func(x float64) float32 { return float32(x) }), dims...)
	case "i32":
		return pjrt.ArrayToBuffer(client, cast(xs, func(x float64) int32 { return int32(x) }), dims...)
	case "i1":
		return pjrt.ArrayToBuffer(client, cast(xs, func(x float64) bool { return x != 0 }), dims...)
	}
	return pjrt.ArrayToBuffer(client, cast(xs, func(x float64) int64 { return int64(x) }), dims...)
}

// Download reads an output back as numbers.
func Download(b *pjrt.Buffer, dt string) ([]float64, error) {
	switch dt {
	case "f64":
		xs, _, err := pjrt.BufferToArray[float64](b)
		return xs, err
	case "f32":
		xs, _, err := pjrt.BufferToArray[float32](b)
		return cast(xs, func(x float32) float64 { return float64(x) }), err
	case "i32":
		xs, _, err := pjrt.BufferToArray[int32](b)
		return cast(xs, func(x int32) float64 { return float64(x) }), err
	case "i1":
		xs, _, err := pjrt.BufferToArray[bool](b)
		return cast(xs, func(x bool) float64 {
			if x {
				return 1
			}
			return 0
		}), err
	}
	xs, _, err := pjrt.BufferToArray[int64](b)
	return cast(xs, func(x int64) float64 { return float64(x) }), err
}

func cast[A, B any](xs []A, f func(A) B) []B {
	out := make([]B, len(xs))
	for i, x := range xs {
		out[i] = f(x)
	}
	return out
}

// execute runs the program on buffers made by `put` and hands each output to `get`.
func (p *Program) execute(put func(i int, l compile.Leaf) (*pjrt.Buffer, error), get func(i int, b *pjrt.Buffer) error) error {
	if len(p.Outputs) == 0 {
		return nil // PJRT cannot run a program without results
	}
	var bufs []*pjrt.Buffer
	defer func() {
		for _, b := range bufs {
			b.Destroy()
		}
	}()
	for i, l := range p.Inputs {
		b, err := put(i, l)
		if err != nil {
			return err
		}
		bufs = append(bufs, b)
	}
	outs, err := p.exec.Execute(bufs...).Done()
	if err != nil {
		return err
	}
	bufs = append(bufs, outs...)
	if p.Check != nil {
		code, err := Download(outs[len(p.Outputs)], p.Check.DType)
		if err == nil {
			err = p.Check.Failure(code)
		}
		if err != nil {
			return err
		}
	}
	for i, b := range outs[:len(p.Outputs)] {
		if err := get(i, b); err != nil {
			return err
		}
	}
	return nil
}

// Run executes the program on named inputs and returns its outputs in order.
func (p *Program) Run(in map[string][]float64) ([][]float64, error) {
	out := make([][]float64, len(p.Outputs))
	return out, p.execute(func(i int, l compile.Leaf) (*pjrt.Buffer, error) {
		xs, ok := in[l.Path]
		if !ok {
			return nil, fmt.Errorf("there is no value for the input %s", l.Path)
		}
		return Upload(p.client, l, xs)
	}, func(i int, b *pjrt.Buffer) (err error) {
		out[i], err = Download(b, p.Outputs[i].DType)
		return err
	})
}

// Array is a tensor in host memory in row-major order. Generated bindings use it.
type Array[T float32 | float64 | int64 | bool] struct {
	Data []T
	Dims []int
}

func (a *Array[T]) put(c *pjrt.Client, l compile.Leaf) (*pjrt.Buffer, error) {
	if xs, ok := any(a.Data).([]int64); ok {
		if err := within(l, xs); err != nil {
			return nil, err
		}
	}
	return pjrt.ArrayToBuffer(c, a.Data, a.Dims...)
}

func (a *Array[T]) get(b *pjrt.Buffer) (err error) {
	a.Data, a.Dims, err = pjrt.BufferToArray[T](b)
	return err
}

type Host interface {
	put(*pjrt.Client, compile.Leaf) (*pjrt.Buffer, error)
	get(*pjrt.Buffer) error
}

// Call executes the program on arrays in the order of its inputs and fills those of its outputs.
func (p *Program) Call(in, out []Host) error {
	return p.execute(func(i int, l compile.Leaf) (*pjrt.Buffer, error) {
		b, err := in[i].put(p.client, l)
		if err != nil {
			return nil, fmt.Errorf("input %s: %w", l.Path, err)
		}
		return b, nil
	}, func(i int, b *pjrt.Buffer) error { return out[i].get(b) })
}

func pjrtDType(dt string) (dtypes.DType, error) {
	switch dt {
	case "f32":
		return dtypes.Float32, nil
	case "f64":
		return dtypes.Float64, nil
	case "bf16":
		return dtypes.BFloat16, nil
	case "i64":
		return dtypes.Int64, nil
	case "i32":
		return dtypes.Int32, nil
	case "i1":
		return dtypes.Bool, nil
	}
	return dtypes.InvalidDType, fmt.Errorf("unsupported dtype %q", dt)
}

func intDims(dims []int64) []int {
	out := make([]int, len(dims))
	for i, d := range dims {
		out[i] = int(d)
	}
	return out
}

// RunRaw executes the program on row-major bytes for each input and writes those of each output.
// A CPU reads aligned inputs where they are, so they must stay as they are until this returns.
func (p *Program) RunRaw(in, out [][]byte) error {
	if len(in) != len(p.Inputs) || len(out) != len(p.Outputs) {
		return fmt.Errorf("the program has %d inputs and %d outputs, not %d and %d", len(p.Inputs), len(p.Outputs), len(in), len(out))
	}
	return p.execute(func(i int, l compile.Leaf) (*pjrt.Buffer, error) {
		dt, err := pjrtDType(l.DType)
		if err != nil {
			return nil, err
		}
		dims := intDims(l.Dims)
		if n := dt.SizeForDimensions(dims...); len(in[i]) != n {
			return nil, fmt.Errorf("%s needs %d bytes, not %d", l.Path, n, len(in[i]))
		}
		start := unsafe.Pointer(unsafe.SliceData(in[i]))
		if n := len(in[i]); l.DType == "i64" {
			err = within(l, unsafe.Slice((*int64)(start), n/8))
		} else if l.DType == "i32" {
			err = within(l, unsafe.Slice((*int32)(start), n/4))
		}
		if err != nil {
			return nil, err
		}
		if len(in[i]) > 0 && uintptr(start)%pjrt.BufferAlignment == 0 && p.client.Plugin().IsCPU() {
			return p.client.CreateViewOfDeviceBuffer(start, dt, dims)
		}
		return p.client.BufferFromHost().FromRawData(in[i], dt, dims).Done()
	}, func(i int, b *pjrt.Buffer) error {
		if len(out[i]) == 0 {
			return nil
		}
		return b.ToHost(out[i])
	})
}
