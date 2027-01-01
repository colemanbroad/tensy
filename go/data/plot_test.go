package data

import (
	"fmt"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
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

// Values on an axis place the entries, and name them wherever a position would stand.
func TestPlotCoordinates(t *testing.T) {
	nan := math.NaN()
	for _, c := range []struct {
		at   []float64
		want bool
	}{
		{[]float64{1e-3, 1e-2, 1e-1, 1}, true},
		{[]float64{3, 0.1, 0.01, 1, 0.03, nan}, true}, // in any order
		{[]float64{1, 2, 5, 10, 20, 50}, true},
		{[]float64{1, 1.1, 1.21}, false}, // too close to matter
		{[]float64{0, 1, 10, 100}, false},
		{[]float64{0.01, 100}, false},
		{nil, false},
	} {
		if geometric(c.at) != c.want {
			t.Errorf("geometric(%v) is not %v", c.at, c.want)
		}
	}
	time := make([]float64, 5000) // steps of equal size, though they span a factor of 5000
	for i := range time {
		time[i] = 0.05 * float64(i+1)
	}
	if geometric(time) {
		t.Error("equal steps in time are drawn on a logarithmic axis")
	}

	scr := Screen{Width: 80, Height: 24, Colors: 1 << 24}
	p := Plot{
		Array: Array{Dims: []int64{2, 3}, Data: []float64{0, 1, 2, 3, 4, 5}, DType: "f32"},
		Title: "loss",
		Axes:  []string{"k", "r"},
		View:  map[string]string{"hue": "k", "x": "r"},
		Ticks: map[string][2]int64{"r": {1, 2}}, // entries 1, 3 and 5
		Coord: map[string]Coord{"r": {"lr", []float64{9, 1, 9, 10, 9, 1000}}, "k": {"decay", []float64{0.5, 0.25}}},
	}
	at, _ := p.along("r")
	if want := []float64{0, 1. / 3, 1}; !slices.EqualFunc(at, want, func(a, b float64) bool { return math.Abs(a-b) < 1e-12 }) {
		t.Errorf("entries lie at %v, not %v", at, want)
	}
	out := p.String(scr)
	for _, want := range []string{"decay=0.5", "decay=0.25", "x=lr (1..1000, log)"} {
		if !strings.Contains(out, want) {
			t.Errorf("the curves lack %q:\n%s", want, out)
		}
	}
	p.View = map[string]string{"y": "k", "x": "r"}
	if out := p.String(scr); !strings.Contains(out, "axes: y=decay (2, 0.5..0.25), x=lr (3, 1..1000)") {
		t.Errorf("the image names its axes wrongly:\n%s", out)
	}
	p.View = map[string]string{"col": "k", "x": "r"}
	if out := p.String(scr); !strings.Contains(out, "[decay=0.25]") {
		t.Errorf("the panels lack their values:\n%s", out)
	}
	// The same value everywhere, or none that is a number, leaves nothing to divide by.
	p.Coord["r"] = Coord{"lr", []float64{2, 2, 2, 2, 2, 2}}
	if at, _ := p.along("r"); !slices.Equal(at, []float64{0.5, 0.5, 0.5}) {
		t.Errorf("equal values lie at %v", at)
	}
	p.Coord["r"] = Coord{"lr", []float64{nan, nan, nan, nan, nan, nan}}
	p.String(scr)

	// Values in any order: curves run from left to right, and numbers move along with their place.
	p.View = map[string]string{"hue": "k", "x": "r"}
	p.Coord["r"] = Coord{"lr", []float64{0, 100, 0, 1, 0, 10}}
	s := p.sorted()
	if at, _ := s.along("r"); !slices.Equal(s.Data, []float64{1, 2, 0, 4, 5, 3}) || !slices.Equal(s.Coord["r"].At, []float64{1, 10, 100}) || !slices.IsSorted(at) {
		t.Errorf("sorted along lr, the curves are %v at %v", s.Data, s.Coord["r"].At)
	}
	if !slices.Equal(p.Data, []float64{0, 1, 2, 3, 4, 5}) || p.Coord["r"].At[1] != 100 || len(p.Ticks) != 1 {
		t.Error("sorting changed the plot itself")
	}

	// Printed as numbers, the entries stay where they are, like those of the result that says where they lie.
	if got, want := p.String(Screen{Width: 80}), p.Array.String(p.Axes, Screen{Width: 80}); got != want {
		t.Errorf("printed for a file, the curves are\n%s\nnot\n%s", got, want)
	}

	// Points in time are large and close to each other. A page keeps them apart, and so do the labels.
	p.Ticks, p.Coord["r"] = nil, Coord{"time", []float64{1700000000, 1700000001, 1700000003}}
	if out := p.String(scr); !strings.Contains(out, "x=time (1700000000..1700000003)") {
		t.Errorf("the labels do not tell the values apart:\n%s", out)
	}
	path := filepath.Join(t.TempDir(), "out.html")
	if err := WriteHTML(path, []Plot{p}); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	want := fmt.Sprintf(`"r":{"name":"time","data_b64":"%s"`, encodeB64(p.Coord["r"].At))
	if err != nil || !strings.Contains(string(raw), want) || !strings.Contains(string(raw), `"coord":{"k":{"name":"decay"`) {
		t.Errorf("the page lacks the values (%v)", err)
	}
}

// The entries of a curve get dots if there is room for them, also at the edges.
func TestDots(t *testing.T) {
	pixels := func(text string) (n int) {
		for _, c := range text {
			if c > 0x2800 && c < 0x2900 {
				n += bits.OnesCount32(uint32(c - 0x2800))
			}
		}
		return n
	}
	for _, c := range []struct{ entries, want int }{{5, 9}, {200, 1}} {
		for _, hues := range []int{1, 2} {
			// Three entries without neighbors, so that no line connects them: the first, a middle one and the last.
			p := Plot{
				Array: Array{Dims: []int64{int64(hues), int64(c.entries)}, Data: slices.Repeat([]float64{math.NaN()}, hues*c.entries)},
				Axes:  []string{"k", "r"},
				View:  map[string]string{"hue": "k", "x": "r"},
			}
			for h := range hues {
				for i, at := range []int{0, c.entries / 2, c.entries - 1} {
					p.Data[h*c.entries+at] = float64(i*2 + h)
				}
			}
			if got := pixels(p.String(Screen{Width: 80, Colors: 256})); got != 3*hues*c.want {
				t.Errorf("%d curves with %d entries have %d pixels, want %d", hues, c.entries, got, 3*hues*c.want)
			}
		}
	}
}

// Without a plan, names and not lengths say what an axis is, and no axis gets lost.
func TestDefaultView(t *testing.T) {
	for _, c := range []struct {
		axes string
		dims []int64
		want string
	}{
		{"t", []int64{5}, "x=t"},
		{"h w", []int64{5, 6}, "x=w y=h"},
		{"h w rgb", []int64{5, 6, 3}, "rgb=rgb x=w y=h"},
		{"batch head t", []int64{2, 4, 3}, "col=batch x=t y=head"},
		{"s h w", []int64{11, 6, 7}, "frame=s x=w y=h"},
		{"s a b h w rgb", []int64{2, 2, 2, 6, 7, 3}, "col=b frame=s rgb=rgb row=a x=w y=h"},
		{"s a b c h w", []int64{2, 2, 2, 2, 6, 7}, ""},
	} {
		var got []string
		for role, axis := range DefaultView(strings.Fields(c.axes), c.dims) {
			got = append(got, role+"="+axis)
		}
		if slices.Sort(got); strings.Join(got, " ") != c.want {
			t.Errorf("[%s] is drawn with %v, want %s", c.axes, got, c.want)
		}
	}
}
