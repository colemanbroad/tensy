package data

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestPlotTerminalAndHTML(t *testing.T) {
	// 1D curves with hue (lr) and length-3 band (lo, mid, hi) along sliced x (step=::10).
	curveData := make([]float64, 2*3*12)
	for h := range 2 {
		for b := range 3 {
			for x := range 12 {
				curveData[(h*3+b)*12+x] = float64(x)*0.1 + float64(b-1)*0.05 + float64(h)*0.2
			}
		}
	}
	curve := Array{Dims: []int64{2, 3, 12}, Data: curveData, DType: "f32"}
	curveAxes := []string{"lr", "spread", "step"}
	curveView := map[string]string{"hue": "lr", "band": "spread", "x": "step"}
	curveTicks := map[string][2]int64{"step": {0, 10}}
	scr := Screen{Width: 80, Height: 24, Colors: 1 << 24}

	out := curve.PlotString(curveAxes, curveView, curveTicks, scr)
	for _, want := range []string{"lr=0", "lr=1", "x=step (0..110)", "band=spread (low, mid, high)"} {
		if !strings.Contains(out, want) {
			t.Errorf("curve terminal output missing %q:\n%s", want, out)
		}
	}

	// 2D heatmap with col=h (wrapping) and swapped axis order (k before q -> permuted by name).
	imgData := make([]float64, 2*6*4)
	for i := range imgData {
		imgData[i] = float64(i)
	}
	img := Array{Dims: []int64{2, 6, 4}, Data: imgData, DType: "f32"}
	imgOut := img.PlotString([]string{"h", "k", "q"}, map[string]string{"col": "h", "y": "q", "x": "k"}, nil, scr)
	for _, want := range []string{"[h=0]", "[h=1]", "axes: y=q (4), x=k (6)"} {
		if !strings.Contains(imgOut, want) {
			t.Errorf("image terminal output missing %q:\n%s", want, imgOut)
		}
	}

	// 2D scatter with xy=d, hue=c, point=n.
	pts := Array{Dims: []int64{2, 8, 2}, Data: make([]float64, 32), DType: "f32"}
	for i := range pts.Data {
		pts.Data[i] = float64(i) * 0.25
	}
	scOut := pts.PlotString([]string{"c", "n", "d"}, map[string]string{"hue": "c", "point": "n", "xy": "d"}, nil, scr)
	if !strings.Contains(scOut, "c=0") || !strings.Contains(scOut, "xy=d") {
		t.Errorf("scatter terminal output unexpected:\n%s", scOut)
	}

	// Animated frame plot with tick stride.
	frames := Array{Dims: []int64{12, 4, 4}, Data: make([]float64, 12*16), DType: "f32"}
	n, pic := frames.PlotFilm([]string{"z", "y", "x"}, map[string]string{"frame": "z", "y": "y", "x": "x"}, map[string][2]int64{"z": {0, 10}}, scr)
	if n != 12 || !strings.Contains(pic(3), "[z=30/110]") {
		t.Errorf("PlotFilm got n=%d, frame3=%q", n, pic(3))
	}

	// Self-contained HTML output uses binary float32 base64, never emits null axes/dims for scalars, and preserves ticks.
	htmlPath := filepath.Join(t.TempDir(), "out.html")
	err := WriteHTML(htmlPath, []Plot{
		{Title: "acc", Data: []float64{0.99}, Dims: nil, DType: "f32", Axes: nil, View: nil},
		{Title: "losses", Data: curve.Data, Dims: curve.Dims, DType: "f32", Axes: curveAxes, View: curveView, Ticks: curveTicks},
		{Title: "attn", Data: img.Data, Dims: img.Dims, DType: "f32", Axes: []string{"h", "k", "q"}, View: map[string]string{"col": "h", "y": "q", "x": "k"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(htmlPath)
	if err != nil {
		t.Fatal(err)
	}
	text := string(raw)
	for _, want := range []string{"<!doctype html>", `"title":"acc"`, `"axes":[]`, `"dims":[]`, `"title":"losses"`, `"data_b64":"`, `"band":"spread"`, `"col":"h"`, `"y":"q"`, `"step":[0,10]`} {
		if !strings.Contains(text, want) {
			t.Errorf("HTML missing %q", want)
		}
	}
}
