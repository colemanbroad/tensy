// Package main exports a small C ABI for compiling and running Tensy programs
// directly on OpenXLA PJRT from host languages such as PyTorch and NumPy.
package main

/*
#include <stdint.h>
#include <stdlib.h>
*/
import "C"

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"unsafe"

	xla "github.com/gomlx/go-xla/pjrt"

	"tensy/compile"
	"tensy/pjrt"
	"tensy/precision"
	"tensy/schedule"
	"tensy/syntax"
)

var (
	mu       sync.Mutex
	clients        = map[string]*xla.Client{}
	programs       = map[int32]*pjrt.Program{}
	nextID   int32 = 1
)

func getClient(device string) (*xla.Client, error) {
	if device == "" {
		device = "cpu"
	}
	mu.Lock()
	defer mu.Unlock()
	if c := clients[device]; c != nil {
		return c, nil
	}
	c, err := pjrt.NewClient(device)
	if err != nil {
		return nil, err
	}
	clients[device] = c
	return c, nil
}

func register(p *pjrt.Program) int32 {
	mu.Lock()
	defer mu.Unlock()
	id := nextID
	nextID++
	programs[id] = p
	return id
}

func lookup(id int32) *pjrt.Program {
	mu.Lock()
	defer mu.Unlock()
	return programs[id]
}

func loadChecked(path string) ([]*syntax.File, []*syntax.File, *compile.Report, error) {
	src, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, nil, err
	}
	own := []*syntax.File{syntax.Parse(path, string(src))}
	files := syntax.Complete(own, os.ReadFile)
	report := compile.Check(files)
	if len(report.Errors) > 0 {
		var msgs []string
		for _, e := range report.Errors {
			msgs = append(msgs, e.Error())
		}
		return nil, nil, nil, fmt.Errorf("%s", strings.Join(msgs, "\n"))
	}
	return files, own, report, nil
}

func setErr(errOut **C.char, err error) C.int {
	if errOut != nil {
		*errOut = C.CString(err.Error())
	}
	return -1
}

//export tensy_free_str
func tensy_free_str(p *C.char) {
	if p != nil {
		C.free(unsafe.Pointer(p))
	}
}

//export tensy_free
func tensy_free(handle C.int) {
	mu.Lock()
	p := programs[int32(handle)]
	delete(programs, int32(handle))
	mu.Unlock()
	if p != nil {
		p.Destroy()
	}
}

//export tensy_shapes
func tensy_shapes(file *C.char, out **C.char, errOut **C.char) C.int {
	_, own, report, err := loadChecked(C.GoString(file))
	if err != nil {
		return setErr(errOut, err)
	}
	var lines []string
	for _, f := range own {
		for _, fn := range f.Funcs {
			lines = append(lines, report.Shown[report.Homes.Key(fn.Name)])
		}
	}
	*out = C.CString(strings.Join(lines, "\n"))
	return 0
}

type compileReq struct {
	File      string             `json:"file"`
	Fn        string             `json:"fn"`
	Shapes    map[string][]int64 `json:"shapes"`
	Static    map[string]int64   `json:"static"`
	Probes    []string           `json:"probes"`
	Precision string             `json:"precision"`
	Schedule  string             `json:"schedule"`
	Float     string             `json:"float"`
	Split     bool               `json:"split"`
	Device    string             `json:"device"`
}

type compiledMeta struct {
	Handle          int32          `json:"handle"`
	In              []compile.Leaf `json:"in"`
	Out             []compile.Leaf `json:"out"`
	Results         int            `json:"results"`
	UnmatchedProbes []string       `json:"unmatched_probes,omitempty"`
	Backward        *compiledMeta  `json:"backward,omitempty"`
}

//export tensy_compile
func tensy_compile(optsJSON *C.char, outMeta **C.char, errOut **C.char) C.int {
	var req compileReq
	if err := json.Unmarshal([]byte(C.GoString(optsJSON)), &req); err != nil {
		return setErr(errOut, err)
	}
	files, _, _, err := loadChecked(req.File)
	if err != nil {
		return setErr(errOut, err)
	}
	opts := compile.Options{
		Float:  req.Float,
		Shapes: req.Shapes,
		Static: req.Static,
		Probes: req.Probes,
		Split:  req.Split,
		GPU:    req.Device != "" && req.Device != "cpu",
	}
	if req.Precision != "" {
		src, err := os.ReadFile(req.Precision)
		if err != nil {
			return setErr(errOut, err)
		}
		if opts.Precision, err = precision.Parse(string(src)); err != nil {
			return setErr(errOut, fmt.Errorf("%s: %w", req.Precision, err))
		}
	}
	if req.Schedule != "" {
		src, err := os.ReadFile(req.Schedule)
		if err != nil {
			return setErr(errOut, err)
		}
		if opts.Schedule, err = schedule.Parse(string(src)); err != nil {
			return setErr(errOut, fmt.Errorf("%s: %w", req.Schedule, err))
		}
	}
	m, err := compile.Compile(files, req.Fn, opts)
	if err != nil {
		return setErr(errOut, err)
	}
	client, err := getClient(req.Device)
	if err != nil {
		return setErr(errOut, err)
	}
	fwd, err := pjrt.Load(client, m)
	if err != nil {
		return setErr(errOut, err)
	}
	meta := compiledMeta{
		Handle:          register(fwd),
		In:              m.Inputs,
		Out:             m.Outputs,
		Results:         m.Results,
		UnmatchedProbes: m.UnmatchedProbes,
	}
	if m.Backward != nil {
		bwd, err := pjrt.Load(client, m.Backward)
		if err != nil {
			tensy_free(C.int(meta.Handle))
			return setErr(errOut, err)
		}
		meta.Backward = &compiledMeta{
			Handle:  register(bwd),
			In:      m.Backward.Inputs,
			Out:     m.Backward.Outputs,
			Results: m.Backward.Results,
		}
	}
	raw, err := json.Marshal(meta)
	if err != nil {
		tensy_free(C.int(meta.Handle))
		if meta.Backward != nil {
			tensy_free(C.int(meta.Backward.Handle))
		}
		return setErr(errOut, err)
	}
	*outMeta = C.CString(string(raw))
	return 0
}

//export tensy_run
func tensy_run(
	handle C.int,
	nIn C.int, inPtrs *unsafe.Pointer, inBytes *C.int64_t,
	nOut C.int, outPtrs *unsafe.Pointer, outBytes *C.int64_t,
	errOut **C.char,
) C.int {
	prog := lookup(int32(handle))
	if prog == nil {
		return setErr(errOut, fmt.Errorf("invalid tensy program handle %d", int(handle)))
	}
	ni, no := int(nIn), int(nOut)
	inData := make([][]byte, ni)
	if ni > 0 {
		ptrs := unsafe.Slice(inPtrs, ni)
		sizes := unsafe.Slice(inBytes, ni)
		for i := range ni {
			if sizes[i] > 0 {
				inData[i] = unsafe.Slice((*byte)(ptrs[i]), int(sizes[i]))
			} else {
				inData[i] = []byte{}
			}
		}
	}
	outData := make([][]byte, no)
	if no > 0 {
		ptrs := unsafe.Slice(outPtrs, no)
		sizes := unsafe.Slice(outBytes, no)
		for i := range no {
			if sizes[i] > 0 {
				outData[i] = unsafe.Slice((*byte)(ptrs[i]), int(sizes[i]))
			} else {
				outData[i] = []byte{}
			}
		}
	}
	if err := prog.RunRaw(inData, outData); err != nil {
		return setErr(errOut, err)
	}
	return 0
}

func main() {}
