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
	curve := Plot{
		Array: Array{Dims: []int64{2, 3, 12}, Data: curveData, DType: "f32"},
		Title: "losses",
		Axes:  []string{"lr", "spread", "step"},
		View:  map[string]string{"hue": "lr", "band": "spread", "x": "step"},
		Ticks: map[string][2]int64{"step": {0, 10}},
	}
	scr := Screen{Width: 80, Height: 24, Colors: 1 << 24}

	out := curve.String(scr)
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
	img := Plot{
		Array: Array{Dims: []int64{2, 6, 4}, Data: imgData, DType: "f32"},
		Title: "attn",
		Axes:  []string{"h", "k", "q"},
		View:  map[string]string{"col": "h", "y": "q", "x": "k"},
	}
	imgOut := img.String(scr)
	for _, want := range []string{"[h=0]", "[h=1]", "axes: y=q (4), x=k (6)"} {
		if !strings.Contains(imgOut, want) {
			t.Errorf("image terminal output missing %q:\n%s", want, imgOut)
		}
	}

	// 2D scatter with xy=d, hue=c, point=n.
	pts := Plot{
		Array: Array{Dims: []int64{2, 8, 2}, Data: make([]float64, 32), DType: "f32"},
		Axes:  []string{"c", "n", "d"},
		View:  map[string]string{"hue": "c", "point": "n", "xy": "d"},
	}
	for i := range pts.Data {
		pts.Data[i] = float64(i) * 0.25
	}
	scOut := pts.String(scr)
	if !strings.Contains(scOut, "c=0") || !strings.Contains(scOut, "xy=d") {
		t.Errorf("scatter terminal output unexpected:\n%s", scOut)
	}

	// Animated frame plot with tick stride.
	frames := Plot{
		Array: Array{Dims: []int64{12, 4, 4}, Data: make([]float64, 12*16), DType: "f32"},
		Axes:  []string{"z", "y", "x"},
		View:  map[string]string{"frame": "z", "y": "y", "x": "x"},
		Ticks: map[string][2]int64{"z": {0, 10}},
	}
	n, pic := frames.Film(scr)
	if n != 12 || !strings.Contains(pic(3), "[z=30/110]") {
		t.Errorf("Film got n=%d, frame 3 is %q", n, pic(3))
	}

	// A cloud of points that shrinks keeps the limits of the first frame, both in a film and in a list of frames.
	cloud := Plot{
		Array: Array{Dims: []int64{12, 3, 2}, Data: make([]float64, 12*6), DType: "f32"},
		Axes:  []string{"s", "n", "d"},
		View:  map[string]string{"frame": "s", "point": "n", "xy": "d"},
	}
	for i := range cloud.Data {
		cloud.Data[i] = float64(i%6-2) / float64(1+i/6)
	}
	n, pic = cloud.Film(scr)
	want := "xy=d (x: -2..2, y: -1..3)"
	if n != 12 || !strings.Contains(pic(0), want) || !strings.Contains(pic(11), want) {
		t.Errorf("the last of %d frames has other limits than %q:\n%s", n, want, pic(11))
	}
	if got := strings.Count(cloud.String(scr), want); got != 6 {
		t.Errorf("%d of the 6 frames have the limits %q", got, want)
	}

	// Self-contained HTML output uses binary float32 base64, never emits null axes/dims for scalars, and preserves ticks.
	htmlPath := filepath.Join(t.TempDir(), "out.html")
	err := WriteHTML(htmlPath, []Plot{
		{Title: "acc", Array: Array{Data: []float64{0.99}, DType: "f32"}},
		curve,
		img,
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
