package pjrt

import (
	"fmt"
	"path/filepath"
	"sync"

	"github.com/gomlx/go-xla/installer"
	"github.com/gomlx/go-xla/pjrt"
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
				if instErr := installer.CPUAutoInstall(targetDir, true, installer.Normal); instErr != nil {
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

// Re-export buffer helpers for convenience.
func ArrayToBufferF32(c *pjrt.Client, data []float32, dims ...int) (*pjrt.Buffer, error) {
	return pjrt.ArrayToBuffer(c, data, dims...)
}

func ArrayToBufferF64(c *pjrt.Client, data []float64, dims ...int) (*pjrt.Buffer, error) {
	return pjrt.ArrayToBuffer(c, data, dims...)
}

func ArrayToBufferI64(c *pjrt.Client, data []int64, dims ...int) (*pjrt.Buffer, error) {
	return pjrt.ArrayToBuffer(c, data, dims...)
}

func BufferToArrayF32(b *pjrt.Buffer) ([]float32, []int, error) {
	return pjrt.BufferToArray[float32](b)
}

func BufferToArrayF64(b *pjrt.Buffer) ([]float64, []int, error) {
	return pjrt.BufferToArray[float64](b)
}

func BufferToArrayI64(b *pjrt.Buffer) ([]int64, []int, error) {
	return pjrt.BufferToArray[int64](b)
}
