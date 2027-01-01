package data

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"html/template"
	"maps"
	"math"
	"os"
	"slices"
	"strings"
)

// Plot is a tensor with the names of its axes and the role that a plan gives each of them.
// Ticks holds the first position and the step for an axis of which the plan picks a slice.
type Plot struct {
	Array
	Title string
	Axes  []string
	View  map[string]string // role -> axis
	Ticks map[string][2]int64
	Coord map[string]Coord // of the axes that show values instead of positions
}

// Coord is a value that says where each entry of an axis lies, before the plan picked a slice.
type Coord struct {
	Name string
	At   []float64
}

// palette holds distinct categorical colors (Tableau-10 inspired) for hue series in terminal and HTML.
var palette = [][3]int{
	{78, 121, 167},  // blue
	{242, 142, 43},  // orange
	{225, 87, 89},   // red
	{118, 183, 178}, // teal
	{89, 161, 79},   // green
	{237, 201, 72},  // yellow
	{176, 122, 161}, // purple
	{255, 157, 167}, // pink
	{156, 117, 95},  // brown
	{186, 176, 172}, // gray
}

// permute reorders a row-major array from axes into want order (each name in want must exist in axes).
func permute(a Array, axes, want []string) Array {
	k := len(want)
	perm := make([]int, k)
	newDims := make([]int64, k)
	for i, w := range want {
		idx := slices.Index(axes, w)
		perm[i] = idx
		newDims[i] = a.Dims[idx]
	}
	if slices.Equal(axes, want) {
		return Array{Dims: newDims, Data: a.Data, DType: a.DType}
	}
	oldStrides := make([]int64, len(a.Dims))
	s := int64(1)
	for i := len(a.Dims) - 1; i >= 0; i-- {
		oldStrides[i] = s
		s *= a.Dims[i]
	}
	newStrides := make([]int64, k)
	s = 1
	for i := k - 1; i >= 0; i-- {
		newStrides[i] = s
		s *= newDims[i]
	}
	out := make([]float64, s)
	for flat := range s {
		rem, src := flat, int64(0)
		for i := range k {
			coord := rem / newStrides[i]
			rem %= newStrides[i]
			src += coord * oldStrides[perm[i]]
		}
		out[flat] = a.Data[src]
	}
	return Array{Dims: newDims, Data: out, DType: a.DType}
}

// colored tells whether the last axis holds red, green and blue. It has to say so, since any axis can have length 3.
func colored(axes []string, dims []int64) bool {
	n := len(axes)
	return n > 2 && axes[n-1] == "rgb" && dims[n-1] == 3
}

// DefaultView gives each axis a role if no plan does, or returns nil if there are more axes than roles.
func DefaultView(axes []string, dims []int64) map[string]string {
	n, v := len(axes), map[string]string{}
	if colored(axes, dims) {
		n--
		v["rgb"] = axes[n]
	}
	roles := map[int][]string{1: {"x"}, 2: {"y", "x"}, 3: {"col", "y", "x"}, 4: {"frame", "col", "y", "x"}, 5: {"frame", "row", "col", "y", "x"}}[n]
	if roles == nil {
		return nil
	}
	for i, role := range roles {
		v[role] = axes[i]
	}
	if n == 3 && dims[0] > 10 {
		delete(v, "col")
		v["frame"] = axes[0]
	}
	return v
}

// place is where an entry lies on its axis: the value that the plot reads there, or its position before the plan picked a slice.
func (p Plot) place(axis string, i int64) float64 {
	if t, ok := p.Ticks[axis]; ok {
		i = t[0] + i*t[1]
	}
	if c, ok := p.Coord[axis]; ok {
		return c.At[i]
	}
	return float64(i)
}

// tick writes the place of an entry.
func (p Plot) tick(axis string, i int64) string {
	if _, ok := p.Coord[axis]; ok {
		return p.write(axis, p.place(axis, i))
	}
	return fmt.Sprintf("%.0f", p.place(axis, i))
}

// digits are enough to tell apart the values on an axis, such as points in time that all start with 17000000.
func (p Plot) digits(axis string) int {
	lo, hi := finiteRange(p.places(axis))
	if !(lo < hi) {
		return 4
	}
	return min(17, 4+int(math.Log10(max(math.Abs(lo), math.Abs(hi))/(hi-lo)+1)))
}

func (p Plot) write(axis string, x float64) string {
	return fmt.Sprintf("%.*g", p.digits(axis), x)
}

// name is what an axis shows.
func (p Plot) name(axis string) string {
	if c, ok := p.Coord[axis]; ok {
		return c.Name
	}
	return axis
}

// entry names an entry of an axis, as in step=30 or lr=0.01.
func (p Plot) entry(axis string, i int64) string { return p.name(axis) + "=" + p.tick(axis, i) }

// places are where the entries of an axis lie.
func (p Plot) places(axis string) (at []float64) {
	for i := range p.Dims[slices.Index(p.Axes, axis)] {
		at = append(at, p.place(axis, i))
	}
	return at
}

// geometric tells whether numbers are spaced like 1 10 100 rather than 1 2 3: their median is closer to the middle of a logarithmic scale.
func geometric(xs []float64) bool {
	xs = slices.DeleteFunc(slices.Clone(xs), func(x float64) bool { return !finite(x) })
	if slices.Sort(xs); len(xs) == 0 || xs[0] <= 0 || xs[len(xs)-1] < 10*xs[0] {
		return false
	}
	lo, mid, hi := xs[0], (xs[(len(xs)-1)/2]+xs[len(xs)/2])/2, xs[len(xs)-1]
	return math.Abs(math.Log(mid/lo)/math.Log(hi/lo)-0.5) < math.Abs((mid-lo)/(hi-lo)-0.5)
}

// along spreads the entries of an axis from 0 to 1 by their places, and describes the axis.
func (p Plot) along(axis string) (at []float64, note string) {
	at = p.places(axis)
	c, values := p.Coord[axis]
	if n := len(at); !values {
		return even(n), fmt.Sprintf("%s (%s..%s)", axis, p.tick(axis, 0), p.tick(axis, int64(max(0, n-1))))
	}
	lo, hi := finiteRange(at)
	note = fmt.Sprintf("%s (%s..%s)", c.Name, p.write(axis, lo), p.write(axis, hi))
	if geometric(at) {
		note = strings.TrimSuffix(note, ")") + ", log)"
		for i, x := range at {
			at[i] = math.Log(x)
		}
		lo, hi = math.Log(lo), math.Log(hi)
	}
	for i, x := range at {
		if at[i] = (x - lo) / (hi - lo); lo == hi && finite(x) {
			at[i] = 0.5
		}
	}
	return at, note
}

// sorted puts the entries of curves in order from left to right, if values say where they lie.
func (p Plot) sorted() Plot {
	axis := p.View["x"]
	c, ok := p.Coord[axis]
	if !ok || p.View["y"] != "" {
		return p
	}
	at := p.places(axis)
	order := make([]int, len(at))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(i, j int) int { return cmp.Compare(at[i], at[j]) })
	k, after := slices.Index(p.Axes, axis), 1
	for _, d := range p.Dims[k+1:] {
		after *= int(d)
	}
	list := p.Data
	p.Data, c.At = make([]float64, len(list)), make([]float64, len(at))
	for i := range list {
		j := i / after % len(at)
		p.Data[i] = list[i+(order[j]-j)*after]
	}
	for i, j := range order {
		c.At[i] = at[j]
	}
	p.Coord, p.Ticks = maps.Clone(p.Coord), maps.Clone(p.Ticks)
	p.Coord[axis] = c
	delete(p.Ticks, axis) // At has just the entries that are drawn
	return p
}

// reach describes an axis of an image, whose rows and columns stay evenly spread.
func (p Plot) reach(axis string, n int64) string {
	if _, ok := p.Coord[axis]; ok && n > 0 {
		return fmt.Sprintf("%s (%d, %s..%s)", p.name(axis), n, p.tick(axis, 0), p.tick(axis, n-1))
	}
	return fmt.Sprintf("%s (%d)", axis, n)
}

// span is the range of the finite ones among some numbers.
type span struct{ lo, hi float64 }

// limits are the ranges of x and y for points, and of the values for curves and images. All panels and frames share them.
func (p Plot) limits() (x, y span) {
	xy, points := p.View["xy"]
	if !points {
		y.lo, y.hi = finiteRange(p.Data)
		return x, y
	}
	data := permute(p.Array, p.Axes, append(withoutAxis(p.Axes, xy), xy)).Data
	var xs, ys []float64
	for i := 0; i+1 < len(data); i += 2 {
		if finite(data[i]) && finite(data[i+1]) {
			xs, ys = append(xs, data[i]), append(ys, data[i+1])
		}
	}
	for _, s := range []struct {
		*span
		list []float64
	}{{&x, xs}, {&y, ys}} {
		if s.lo, s.hi = finiteRange(s.list); !(s.lo < s.hi) {
			s.lo, s.hi = s.lo-1, s.hi+1
		}
	}
	return x, y
}

// frames splits a film into one plot for each entry of the frame axis.
func (p Plot) frames() (n int64, frame func(i int64) Plot) {
	rest := withoutAxis(p.Axes, p.View["frame"])
	all := permute(p.Array, p.Axes, append([]string{p.View["frame"]}, rest...))
	size := int64(1)
	for _, d := range all.Dims[1:] {
		size *= d
	}
	return all.Dims[0], func(i int64) Plot {
		q := p
		q.Array, q.Axes = Array{Dims: all.Dims[1:], Data: all.Data[i*size : (i+1)*size], DType: p.DType}, rest
		return q
	}
}

// Film returns the pictures of a plot with more than 10 frames, if the terminal can show one after the other.
func (p Plot) Film(screen Screen) (n int64, picture func(i int64) string) {
	axis, ok := p.View["frame"]
	if !ok || screen.Height == 0 || screen.Colors == 0 {
		return 0, nil
	}
	n, frame := p.frames()
	if n <= 10 {
		return 0, nil
	}
	x, y := p.limits()
	return n, func(i int64) string {
		return fmt.Sprintf("[%s/%s]\n", p.entry(axis, i), p.tick(axis, n-1)) + frame(i).draw(screen, x, y)
	}
}

// String draws a plot, with up to 6 of its frames below each other. Without colors, it prints the numbers.
func (p Plot) String(screen Screen) string {
	screen.Height = 0
	x, y := p.limits()
	axis, ok := p.View["frame"]
	if !ok {
		return strings.TrimSuffix(p.draw(screen, x, y), "\n")
	}
	var out strings.Builder
	n, frame := p.frames()
	for _, i := range ends(n, 6) {
		if i < 0 {
			out.WriteString("…\n")
			continue
		}
		fmt.Fprintf(&out, "[%s]\n%s\n", p.entry(axis, i), frame(i).draw(screen, x, y))
	}
	return strings.TrimSuffix(out.String(), "\n")
}

// draw shows one frame.
func (p Plot) draw(screen Screen, x, y span) string {
	if screen.Colors == 0 {
		return p.Array.String(p.Axes, screen)
	}
	var facets []string
	for _, role := range []string{"row", "col"} {
		if axis, ok := p.View[role]; ok {
			facets = append(facets, axis)
		}
	}
	if p.View["xy"] != "" {
		return p.points(facets, screen, x, y)
	} else if p.View["y"] != "" {
		return p.image(facets, screen, y)
	}
	return p.curves(facets, screen, y)
}

func (p Plot) image(facets []string, screen Screen, y span) string {
	yAx, xAx := p.View["y"], p.View["x"]
	rgbAx, hasRGB := p.View["rgb"]
	order := append(slices.Clone(facets), yAx, xAx)
	if hasRGB {
		order = append(order, rgbAx)
	}
	all := permute(p.Array, p.Axes, order)
	rows, cols := all.Dims[len(facets)], all.Dims[len(facets)+1]
	parts := int64(1)
	if hasRGB {
		parts = 3
	}
	nPanels := int64(1)
	for i := range facets {
		nPanels *= all.Dims[i]
	}
	lines := math.MaxInt32 / 4
	if screen.Height > 0 {
		lines = max(2, (screen.Height-4)/int(min(nPanels, 4)))
	}
	size := rows * cols * parts
	var out strings.Builder
	for _, idx := range ends(nPanels, 8) {
		if idx < 0 {
			out.WriteString("…\n")
			continue
		}
		if len(facets) > 0 {
			out.WriteString(p.panel(facets, all.Dims, idx) + "\n")
		}
		pic := picture{rows: rows, cols: cols, parts: parts, data: all.Data[idx*size : (idx+1)*size]}
		if hasRGB {
			pic = pic.fit(2*lines, screen.Width)
			out.WriteString(pic.blocks(screen, pic.rgb))
		} else {
			pic = pic.fit(2*lines, screen.Width)
			out.WriteString(pic.blocks(screen, func(r, c int64) color { return heat(pic.at(r, c, 0), y.lo, y.hi) }))
		}
	}
	if !hasRGB {
		out.WriteString(screen.scale(y.lo, y.hi))
	}
	fmt.Fprintf(&out, "axes: y=%s, x=%s\n", p.reach(yAx, rows), p.reach(xAx, cols))
	return out.String()
}

func (p Plot) curves(facets []string, screen Screen, y span) string {
	p = p.sorted()
	xAx := p.View["x"]
	hueAx, hasHue := p.View["hue"]
	bandAx, hasBand := p.View["band"]
	order := slices.Clone(facets)
	if hasHue {
		order = append(order, hueAx)
	}
	if hasBand {
		order = append(order, bandAx)
	}
	order = append(order, xAx)
	all := permute(p.Array, p.Axes, order)
	nPanels := int64(1)
	for i := range facets {
		nPanels *= all.Dims[i]
	}
	nHue, nBand := int64(1), int64(1)
	at := len(facets)
	if hasHue {
		nHue = all.Dims[at]
		at++
	}
	if hasBand {
		nBand = all.Dims[at] // validated == 3: low, middle, high
		at++
	}
	nX := all.Dims[at]
	panelStride := nHue * nBand * nX
	places, note := p.along(xAx)
	var out strings.Builder
	for _, idx := range ends(nPanels, 8) {
		if idx < 0 {
			out.WriteString("…\n")
			continue
		}
		if len(facets) > 0 {
			out.WriteString(p.panel(facets, all.Dims, idx) + "\n")
		}
		var series []curveSeries
		for h := range nHue {
			base := idx*panelStride + h*nBand*nX
			if hasBand {
				// Draw low (0), high (2), then middle (1) on top in the same hue color.
				for _, b := range []int64{0, 2, 1} {
					series = append(series, curveSeries{hue: int(h), faint: b != 1, ys: all.Data[base+b*nX : base+(b+1)*nX]})
				}
			} else {
				series = append(series, curveSeries{hue: int(h), ys: all.Data[base : base+nX]})
			}
		}
		out.WriteString(screen.multiCurve(series, places, y.lo, y.hi))
	}
	if hasHue {
		var legend []string
		for h := range min(nHue, 10) {
			c := palette[int(h)%len(palette)]
			legend = append(legend, fmt.Sprintf("\x1b[38;%sm■\x1b[0m %s", screen.code(color{c[0], c[1], c[2]}), p.entry(hueAx, h)))
		}
		if nHue > 10 {
			legend = append(legend, fmt.Sprintf("… (%d total)", nHue))
		}
		out.WriteString(strings.Join(legend, "  ") + "\n")
	}
	if hasBand {
		note += fmt.Sprintf("  |  band=%s (low, mid, high)", bandAx)
	}
	out.WriteString("x=" + note + "\n")
	return out.String()
}

func (p Plot) points(facets []string, screen Screen, x, y span) string {
	xyAx := p.View["xy"]
	hueAx, hasHue := p.View["hue"]
	ptAx, hasPt := p.View["point"]
	order := slices.Clone(facets)
	if hasHue {
		order = append(order, hueAx)
	}
	if hasPt {
		order = append(order, ptAx)
	}
	order = append(order, xyAx)
	all := permute(p.Array, p.Axes, order)
	nPanels := int64(1)
	for i := range facets {
		nPanels *= all.Dims[i]
	}
	nHue, nPt := int64(1), int64(1)
	at := len(facets)
	if hasHue {
		nHue = all.Dims[at]
		at++
	}
	if hasPt {
		nPt = all.Dims[at]
	}
	stride := nHue * nPt * 2
	var out strings.Builder
	rows, cols := int64(32), int64(max(16, min(96, 2*(screen.Width-10))))
	for _, idx := range ends(nPanels, 8) {
		if idx < 0 {
			out.WriteString("…\n")
			continue
		}
		if len(facets) > 0 {
			out.WriteString(p.panel(facets, all.Dims, idx) + "\n")
		}
		grid := make([]int, rows*cols)
		for i := range grid {
			grid[i] = -1
		}
		base := idx * stride
		for h := range nHue {
			for pt := range nPt {
				a, b := all.Data[base+(h*nPt+pt)*2], all.Data[base+(h*nPt+pt)*2+1]
				if !finite(a) || !finite(b) {
					continue
				}
				cx := int64((a-x.lo)/(x.hi-x.lo)*float64(cols-1) + 0.5)
				cy := int64((y.hi-b)/(y.hi-y.lo)*float64(rows-1) + 0.5)
				grid[cy*cols+cx] = int(h)
			}
		}
		out.WriteString(screen.brailleColored(rows, cols, grid, y.lo, y.hi))
	}
	if hasHue {
		var legend []string
		for h := range min(nHue, 10) {
			c := palette[int(h)%len(palette)]
			legend = append(legend, fmt.Sprintf("\x1b[38;%sm●\x1b[0m %s", screen.code(color{c[0], c[1], c[2]}), p.entry(hueAx, h)))
		}
		out.WriteString(strings.Join(legend, "  ") + "\n")
	}
	fmt.Fprintf(&out, "xy=%s (x: %.3g..%.3g, y: %.3g..%.3g)\n", xyAx, x.lo, x.hi, y.lo, y.hi)
	return out.String()
}

type curveSeries struct {
	hue   int
	faint bool
	ys    []float64
}

func (s Screen) multiCurve(series []curveSeries, at []float64, lo, hi float64) string {
	if len(series) == 1 && len(series[0].ys) > 1 && lo < hi {
		return s.curve(series[0].ys, at, lo, hi)
	}
	if !(lo < hi) {
		lo, hi = lo-1, hi+1
	}
	rows, cols := int64(32), int64(2*max(8, min(72, s.Width-10)))
	grid := make([]int, rows*cols)
	for i := range grid {
		grid[i] = -1
	}
	height := func(x float64) float64 { return x }
	if lo > 0 && hi > 1000*lo {
		height = math.Log
	}
	for _, ser := range series {
		if len(ser.ys) == 0 {
			continue
		}
		var x0, y0 float64
		joined := false
		edge := radius(len(ser.ys), cols)
		for i, v := range ser.ys {
			x := float64(edge) + at[i]*float64(cols-1-2*edge)
			y := float64(edge) + (height(hi)-height(v))/(height(hi)-height(lo))*float64(rows-1-2*edge)
			drawn := finite(v) && finite(x)
			if drawn {
				if ser.faint {
					r := min(max(int64(y+0.5), 0), rows-1)
					c := min(max(int64(x+0.5), 0), cols-1)
					if grid[r*cols+c] < 0 {
						grid[r*cols+c] = ser.hue
					}
				} else {
					if !joined {
						x0, y0 = x, y
					}
					n := math.Ceil(max(math.Abs(x-x0), math.Abs(y-y0), 1))
					for k := range int(n) + 1 {
						t := float64(k) / n
						r := min(max(int64(y0+t*(y-y0)+0.5), 0), rows-1)
						c := min(max(int64(x0+t*(x-x0)+0.5), 0), cols-1)
						grid[r*cols+c] = ser.hue
					}
					spot(int64(y+0.5), int64(x+0.5), edge, func(r, c int64) { grid[r*cols+c] = ser.hue })
				}
			}
			x0, y0, joined = x, y, drawn
		}
	}
	return s.brailleColored(rows, cols, grid, lo, hi)
}

func (s Screen) brailleColored(rows, cols int64, grid []int, lo, hi float64) string {
	nLines := int(rows / 4)
	labels := make([]string, nLines)
	labels[0], labels[nLines-1] = fmt.Sprintf("%.3g", hi), fmt.Sprintf("%.3g", lo)
	if lo > 0 && hi > 1000*lo && nLines > 4 {
		labels[nLines/2] = "log"
	}
	side := max(len(labels[0]), len(labels[nLines-1]), 3)
	dots := []rune{1, 8, 2, 16, 4, 32, 64, 128}
	var out strings.Builder
	for line := range nLines {
		fmt.Fprintf(&out, "%*s ", side, labels[line])
		r0 := int64(line * 4)
		for c0 := int64(0); c0 < cols; c0 += 2 {
			sign, owner := '⠀', -1
			for i, dot := range dots {
				r, c := r0+int64(i)/2, c0+int64(i)%2
				if r < rows && c < cols && grid[r*cols+c] >= 0 {
					sign += dot
					owner = grid[r*cols+c]
				}
			}
			if owner < 0 {
				out.WriteRune(' ')
			} else {
				rgb := palette[owner%len(palette)]
				fmt.Fprintf(&out, "\x1b[38;%sm%c\x1b[0m", s.code(color{rgb[0], rgb[1], rgb[2]}), sign)
			}
		}
		out.WriteByte('\n')
	}
	return out.String()
}

// panel names the panel at a position among all of them, as in [layer=1 head=0].
func (p Plot) panel(facets []string, dims []int64, idx int64) string {
	parts := make([]string, len(facets))
	for i := len(facets) - 1; i >= 0; i-- {
		parts[i] = p.entry(facets[i], idx%dims[i])
		idx /= dims[i]
	}
	return "[" + strings.Join(parts, " ") + "]"
}

func withoutAxis(axes []string, drop string) (out []string) {
	for _, a := range axes {
		if a != drop {
			out = append(out, a)
		}
	}
	return out
}

func finiteRange(xs []float64) (lo, hi float64) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for _, x := range xs {
		if finite(x) {
			lo, hi = min(lo, x), max(hi, x)
		}
	}
	return lo, hi
}

func half(xs []float64) []float32 {
	out := make([]float32, len(xs))
	for i, x := range xs {
		out[i] = float32(x)
	}
	return out
}

// encodeB64 writes numbers with 32 or 64 bits as text.
func encodeB64[T float32 | float64](xs []T) string {
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, xs)
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}

// WriteHTML writes a self-contained interactive HTML canvas viewer with binary float32 payloads.
func WriteHTML(path string, plots []Plot) error {
	type wireCoord struct {
		Name    string `json:"name"`
		DataB64 string `json:"data_b64"`
		Log     bool   `json:"log"`
		Digits  int    `json:"digits"`
	}
	type wirePlot struct {
		Title   string              `json:"title"`
		DataB64 string              `json:"data_b64"`
		Dims    []int64             `json:"dims"`
		DType   string              `json:"dtype"`
		Axes    []string            `json:"axes"`
		View    map[string]string   `json:"view"`
		Ticks   map[string][2]int64 `json:"ticks,omitempty"`

		Coord map[string]wireCoord `json:"coord,omitempty"`
	}
	wire := make([]wirePlot, len(plots))
	for i, p := range plots {
		p = p.sorted()
		view := p.View
		if len(view) == 0 && len(p.Axes) > 0 {
			view = DefaultView(p.Axes, p.Dims)
		}
		axes := p.Axes
		if axes == nil {
			axes = []string{}
		}
		dims := p.Dims
		if dims == nil {
			dims = []int64{}
		}
		coord := map[string]wireCoord{}
		for axis, c := range p.Coord {
			coord[axis] = wireCoord{c.Name, encodeB64(p.places(axis)), geometric(p.places(axis)), p.digits(axis)}
		}
		wire[i] = wirePlot{
			Title:   p.Title,
			DataB64: encodeB64(half(p.Data)),
			Dims:    dims,
			DType:   p.DType,
			Axes:    axes,
			View:    view,
			Ticks:   p.Ticks,
			Coord:   coord,
		}
	}
	raw, err := json.Marshal(wire)
	if err != nil {
		return err
	}
	safe := strings.ReplaceAll(string(raw), "</", `<\/`)
	t, err := template.New("plot").Parse(plotHTML)
	if err != nil {
		return err
	}
	var buf strings.Builder
	if err := t.Execute(&buf, template.JS(safe)); err != nil {
		return err
	}
	return os.WriteFile(path, []byte(buf.String()), 0644)
}

const plotHTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tensy Plots</title>
<style>
  :root { --bg:#111318; --card:#181c24; --border:#272d3a; --ink:#e6ebf2; --muted:#93a0b5; --accent:#5b86ff; }
  @media (prefers-color-scheme: light) {
    :root { --bg:#f6f7f9; --card:#ffffff; --border:#dde2ea; --ink:#171c26; --muted:#5c687a; --accent:#2958d9; }
  }
  * { box-sizing: border-box; }
  body { margin: 0 auto; max-width: 1120px; padding: 24px; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); }
  h1 { margin: 0 0 18px; font-size: 18px; font-weight: 600; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; margin-bottom: 20px; }
  .head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
  .title { font: 600 15px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; }
  .meta { color: var(--muted); font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-bottom: 12px; font-size: 13px; color: var(--muted); }
  .controls button { background: var(--bg); color: var(--ink); border: 1px solid var(--border); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
  .controls input[type=range] { width: 220px; accent-color: var(--accent); }
  .grid { display: grid; gap: 14px; align-items: start; justify-items: start; }
  .panel { display: flex; flex-direction: column; align-items: flex-start; gap: 4px; max-width: 100%; }
  .ptitle { font: 12px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); }
  canvas { display: block; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); max-width: 100%; height: auto; }
  .legend { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; font: 12px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
  .readout { margin-top: 8px; min-height: 18px; font: 12px/1.3 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); }
  .scalar { font: 600 20px/1.2 ui-monospace, SFMono-Regular, Menlo, monospace; }
</style>
</head>
<body>
<h1>Tensy Plots</h1>
<div id="root"></div>
<script>
const PLOTS = {{.}};
const PALETTE = ['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f','#edc948','#b07aa1','#ff9da7','#9c755f','#bab0ac'];
const VIRIDIS = [[68,1,84],[72,40,120],[62,74,137],[49,104,142],[38,130,142],[31,158,137],[53,183,121],[109,205,89],[180,222,44],[253,231,37]];

function decode(b64, Kind) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Kind(bytes.buffer);
}

function heatRGB(v, lo, hi) {
  if (!Number.isFinite(v)) return [0,0,0,0];
  const t = hi > lo ? Math.min(Math.max((v - lo) / (hi - lo), 0), 1) * (VIRIDIS.length - 1) : 0;
  const i = Math.min(Math.floor(t), VIRIDIS.length - 2);
  const f = t - i;
  return [
    Math.round(VIRIDIS[i][0] + f * (VIRIDIS[i+1][0] - VIRIDIS[i][0])),
    Math.round(VIRIDIS[i][1] + f * (VIRIDIS[i+1][1] - VIRIDIS[i][1])),
    Math.round(VIRIDIS[i][2] + f * (VIRIDIS[i+1][2] - VIRIDIS[i][2])),
    255,
  ];
}

function fmt(x) {
  if (!Number.isFinite(x)) return 'NaN';
  return Math.abs(x) >= 1e4 || (Math.abs(x) > 0 && Math.abs(x) < 1e-3) ? x.toExponential(3).replace(/\.?0+e/, 'e') : Number(x.toPrecision(4)).toString();
}

function makeIndexer(plot) {
  const data = decode(plot.data_b64, Float32Array);
  const dims = plot.dims || [];
  const axes = plot.axes || [];
  const strides = new Array(dims.length).fill(1);
  for (let i = dims.length - 2; i >= 0; i--) strides[i] = strides[i+1] * dims[i+1];
  const axisPos = {};
  axes.forEach((a, i) => axisPos[a] = i);
  const ticks = plot.ticks || {}, coord = {};
  for (const [a, c] of Object.entries(plot.coord || {})) coord[a] = { ...c, at: decode(c.data_b64, Float64Array) };
  const position = (a, i) => ticks[a] ? ticks[a][0] + i * ticks[a][1] : i;
  // The value that the plot reads for an entry, or its position before the plan picked a slice.
  const place = (a, i) => coord[a] ? coord[a].at[i] : position(a, i);
  const write = (a, x) => coord[a] && coord[a].digits > 4 ? Number(x.toPrecision(coord[a].digits)).toString() : fmt(x);
  return {
    data,
    place,
    write,
    isValue: a => a in coord,
    isLog: a => a in coord && coord[a].log,  // spaced like 1 10 100
    name: a => coord[a] ? coord[a].name : a,
    dim: a => dims[axisPos[a]],
    tick: (a, i) => coord[a] ? write(a, place(a, i)) : position(a, i),
    at: coords => {
      let off = 0;
      for (const [a, v] of Object.entries(coords)) off += v * strides[axisPos[a]];
      return data[off];
    },
  };
}

function sizeCanvas(cv, W, H) {
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(W * dpr);
  cv.height = Math.round(H * dpr);
  cv.style.width = W + 'px';
  cv.style.height = 'auto';
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

function renderPlot(plot) {
  const idx = makeIndexer(plot);
  const axes = plot.axes || [], dims = plot.dims || [];
  const card = document.createElement('section');
  card.className = 'card';
  const head = document.createElement('div');
  head.className = 'head';
  const shapeStr = axes.map((a, i) => a + '=' + dims[i]).join(' ');
  const viewStr = plot.view ? Object.entries(plot.view).map(([r, a]) => r + '=' + idx.name(a)).join(' ') : '';
  head.innerHTML = '<div class="title">' + plot.title + '</div><div class="meta">' + (shapeStr ? '[' + shapeStr + ']' : 'scalar') + (viewStr ? '  ·  ' + viewStr : '') + '</div>';
  card.appendChild(head);

  if (!plot.view || dims.length === 0) {
    const sc = document.createElement('div');
    sc.className = dims.length ? 'meta' : 'scalar';
    sc.textContent = dims.length ? 'Too many indices to draw at once. Pick entries of a value in a plan, as in f/x[b=0]: log; plot y=h x=w'
      : idx.data.length ? fmt(idx.data[0]) : 'empty';
    card.appendChild(sc);
    return card;
  }

  const v = plot.view;
  const frameAx = v.frame || null;
  const nFrames = frameAx ? idx.dim(frameAx) : 1;
  let frame = 0, playing = false, timer = null, logY = false, logX = false;

  const controls = document.createElement('div');
  controls.className = 'controls';
  let frameLabel = null, slider = null, playBtn = null;
  if (frameAx) {
    playBtn = document.createElement('button');
    playBtn.textContent = 'Play';
    slider = document.createElement('input');
    slider.type = 'range'; slider.min = 0; slider.max = Math.max(0, nFrames - 1); slider.value = 0;
    frameLabel = document.createElement('span');
    controls.append(playBtn, slider, frameLabel);
  }
  const toggle = (text, on, set) => {
    const lbl = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.checked = on;
    cb.onchange = () => { set(cb.checked); draw(); };
    lbl.append(cb, ' ' + text);
    controls.appendChild(lbl);
  };
  const xs = [];  // where the entries of a curve lie
  if (v.x && !v.y && !v.xy) {
    toggle('Log Y', false, on => logY = on);
    for (let i = 0; i < idx.dim(v.x); i++) xs.push(idx.place(v.x, i));
    logX = idx.isLog(v.x);
    if (idx.isValue(v.x) && !xs.some(x => x <= 0)) toggle('Log X', logX, on => logX = on);
  }
  if (controls.childNodes.length) card.appendChild(controls);

  const grid = document.createElement('div');
  grid.className = 'grid';
  card.appendChild(grid);
  const legend = document.createElement('div');
  legend.className = 'legend';
  const readout = document.createElement('div');
  readout.className = 'readout';
  card.append(legend, readout);

  let gLo = Infinity, gHi = -Infinity, gPosLo = Infinity, gPosHi = -Infinity;
  for (let i = 0; i < idx.data.length; i++) {
    const x = idx.data[i];
    if (Number.isFinite(x)) {
      if (x < gLo) gLo = x;
      if (x > gHi) gHi = x;
      if (x > 0) { if (x < gPosLo) gPosLo = x; if (x > gPosHi) gPosHi = x; }
    }
  }
  if (!Number.isFinite(gLo)) { gLo = 0; gHi = 1; }
  if (!Number.isFinite(gPosLo)) { gPosLo = 1e-6; gPosHi = 1; }

  let gridCols = 1;
  const panels = [];
  if (v.row && v.col) {
    const nR = idx.dim(v.row), nC = idx.dim(v.col);
    gridCols = nC;
    grid.style.gridTemplateColumns = 'repeat(' + nC + ', minmax(0, 1fr))';
    for (let r = 0; r < nR; r++) for (let c = 0; c < nC; c++) {
      panels.push({ coords: { [v.row]: r, [v.col]: c }, label: idx.name(v.row) + '=' + idx.tick(v.row, r) + ' ' + idx.name(v.col) + '=' + idx.tick(v.col, c) });
    }
  } else if (v.col) {
    const nC = idx.dim(v.col);
    gridCols = Math.min(nC, nC <= 4 ? nC : Math.ceil(Math.sqrt(nC)));
    grid.style.gridTemplateColumns = 'repeat(' + gridCols + ', minmax(0, 1fr))';
    for (let c = 0; c < nC; c++) panels.push({ coords: { [v.col]: c }, label: idx.name(v.col) + '=' + idx.tick(v.col, c) });
  } else if (v.row) {
    const nR = idx.dim(v.row);
    grid.style.gridTemplateColumns = 'minmax(0, 1fr)';
    for (let r = 0; r < nR; r++) panels.push({ coords: { [v.row]: r }, label: idx.name(v.row) + '=' + idx.tick(v.row, r) });
  } else {
    grid.style.gridTemplateColumns = 'minmax(0, 1fr)';
    panels.push({ coords: {}, label: '' });
  }

  // Shared global scatter bounds across all frames and panels.
  let sXLo = Infinity, sXHi = -Infinity, sYLo = Infinity, sYHi = -Infinity;
  if (v.xy) {
    const nH = v.hue ? idx.dim(v.hue) : 1, nP = v.point ? idx.dim(v.point) : 1;
    for (let f = 0; f < nFrames; f++) {
      for (const p of panels) {
        const base = Object.assign({}, p.coords, frameAx ? { [frameAx]: f } : {});
        for (let h = 0; h < nH; h++) for (let pt = 0; pt < nP; pt++) {
          const c = { ...base };
          if (v.hue) c[v.hue] = h;
          if (v.point) c[v.point] = pt;
          const x = idx.at({ ...c, [v.xy]: 0 }), y = idx.at({ ...c, [v.xy]: 1 });
          if (Number.isFinite(x)) { if (x < sXLo) sXLo = x; if (x > sXHi) sXHi = x; }
          if (Number.isFinite(y)) { if (y < sYLo) sYLo = y; if (y > sYHi) sYHi = y; }
        }
      }
    }
    if (!Number.isFinite(sXLo)) { sXLo = 0; sXHi = 1; }
    if (!Number.isFinite(sYLo)) { sYLo = 0; sYHi = 1; }
    if (sXLo === sXHi) { sXLo -= 1; sXHi += 1; }
    if (sYLo === sYHi) { sYLo -= 1; sYHi += 1; }
    const xPad = (sXHi - sXLo) * 0.06, yPad = (sYHi - sYLo) * 0.06;
    sXLo -= xPad; sXHi += xPad; sYLo -= yPad; sYHi += yPad;
  }

  const canvases = panels.map(p => {
    const wrap = document.createElement('div');
    wrap.className = 'panel';
    if (p.label) {
      const pt = document.createElement('div');
      pt.className = 'ptitle';
      pt.textContent = p.label;
      wrap.appendChild(pt);
    }
    const cv = document.createElement('canvas');
    wrap.appendChild(cv);
    grid.appendChild(wrap);
    return { p, cv };
  });

  if (v.hue) {
    const nH = idx.dim(v.hue);
    for (let h = 0; h < Math.min(nH, 16); h++) {
      const item = document.createElement('span');
      item.innerHTML = '<span class="swatch" style="background:' + PALETTE[h % PALETTE.length] + '"></span>' + idx.name(v.hue) + '=' + idx.tick(v.hue, h);
      legend.appendChild(item);
    }
    if (nH > 16) legend.appendChild(document.createTextNode('… (' + nH + ' total)'));
  }
  // An image keeps its rows and columns evenly spread, so its values are named by the first and the last.
  const reach = a => idx.name(a) + (idx.isValue(a) ? ' (' + idx.tick(a, 0) + '..' + idx.tick(a, idx.dim(a) - 1) + ')' : '');
  if (v.band) {
    const note = document.createElement('span');
    note.textContent = 'band: ' + v.band + ' (low, mid, high)';
    legend.appendChild(note);
  }
  if (v.y && v.x && !v.rgb) {
    const note = document.createElement('span');
    note.textContent = 'scale: ' + fmt(gLo) + ' .. ' + fmt(gHi) + '  |  y=' + reach(v.y) + ', x=' + reach(v.x);
    legend.appendChild(note);
  } else if (v.y && v.x && v.rgb) {
    const note = document.createElement('span');
    note.textContent = 'rgb=' + v.rgb + '  |  y=' + reach(v.y) + ', x=' + reach(v.x);
    legend.appendChild(note);
  }

  function draw() {
    if (frameLabel) frameLabel.textContent = idx.name(frameAx) + ' = ' + idx.tick(frameAx, frame) + ' / ' + idx.tick(frameAx, Math.max(0, nFrames - 1));
    for (const { p, cv } of canvases) {
      const base = Object.assign({}, p.coords, frameAx ? { [frameAx]: frame } : {});
      if (v.xy) drawScatter(cv, base, p.label);
      else if (v.y) drawImage(cv, base, p.label);
      else drawCurve(cv, base, p.label);
    }
  }

  function drawImage(cv, base, plabel) {
    const H = idx.dim(v.y), W = idx.dim(v.x);
    const maxPanel = gridCols > 1 ? Math.max(120, Math.floor((1040 - (gridCols - 1) * 14) / gridCols)) : 360;
    const scale = Math.max(1, Math.min(6, Math.floor(maxPanel / Math.max(H, W))));
    const cssW = W * scale, cssH = H * scale;
    cv.width = cssW; cv.height = cssH;
    cv.style.width = cssW + 'px'; cv.style.height = 'auto'; cv.style.imageRendering = 'pixelated';
    const off = document.createElement('canvas'); off.width = W; off.height = H;
    const octx = off.getContext('2d');
    const img = octx.createImageData(W, H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
      const k = (r * W + c) * 4;
      if (v.rgb) {
        const R = idx.at({ ...base, [v.y]: r, [v.x]: c, [v.rgb]: 0 });
        const G = idx.at({ ...base, [v.y]: r, [v.x]: c, [v.rgb]: 1 });
        const B = idx.at({ ...base, [v.y]: r, [v.x]: c, [v.rgb]: 2 });
        img.data[k]   = Math.round(Math.min(Math.max(Number.isFinite(R) ? R : 0, 0), 1) * 255);
        img.data[k+1] = Math.round(Math.min(Math.max(Number.isFinite(G) ? G : 0, 0), 1) * 255);
        img.data[k+2] = Math.round(Math.min(Math.max(Number.isFinite(B) ? B : 0, 0), 1) * 255);
        img.data[k+3] = 255;
      } else {
        const rgba = heatRGB(idx.at({ ...base, [v.y]: r, [v.x]: c }), gLo, gHi);
        img.data[k] = rgba[0]; img.data[k+1] = rgba[1]; img.data[k+2] = rgba[2]; img.data[k+3] = rgba[3];
      }
    }
    octx.putImageData(img, 0, 0);
    const ctx = cv.getContext('2d');
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, cssW, cssH);
    cv.onmousemove = ev => {
      const rect = cv.getBoundingClientRect();
      const c = Math.min(W - 1, Math.max(0, Math.floor((ev.clientX - rect.left) / rect.width * W)));
      const r = Math.min(H - 1, Math.max(0, Math.floor((ev.clientY - rect.top) / rect.height * H)));
      if (v.rgb) {
        const R = idx.at({ ...base, [v.y]: r, [v.x]: c, [v.rgb]: 0 });
        const G = idx.at({ ...base, [v.y]: r, [v.x]: c, [v.rgb]: 1 });
        const B = idx.at({ ...base, [v.y]: r, [v.x]: c, [v.rgb]: 2 });
        readout.textContent = (plabel ? plabel + '  ' : '') + idx.name(v.y) + '=' + idx.tick(v.y, r) + ', ' + idx.name(v.x) + '=' + idx.tick(v.x, c) + ' → rgb(' + fmt(R) + ', ' + fmt(G) + ', ' + fmt(B) + ')';
      } else {
        const val = idx.at({ ...base, [v.y]: r, [v.x]: c });
        readout.textContent = (plabel ? plabel + '  ' : '') + idx.name(v.y) + '=' + idx.tick(v.y, r) + ', ' + idx.name(v.x) + '=' + idx.tick(v.x, c) + ' → ' + fmt(val);
      }
    };
  }

  function drawCurve(cv, base, plabel) {
    const W = panels.length > 1 ? 420 : 680, H = panels.length > 1 ? 220 : 300;
    const padL = 68, padR = 20, padT = 18, padB = 36;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const ctx = sizeCanvas(cv, W, H);
    ctx.clearRect(0, 0, W, H);
    const nX = idx.dim(v.x), nH = v.hue ? idx.dim(v.hue) : 1;
    const series = [];
    for (let h = 0; h < nH; h++) {
      const low = [], mid = [], high = [];
      for (let x = 0; x < nX; x++) {
        const c = { ...base, [v.x]: x };
        if (v.hue) c[v.hue] = h;
        if (v.band) {
          low.push(idx.at({ ...c, [v.band]: 0 }));
          mid.push(idx.at({ ...c, [v.band]: 1 }));
          high.push(idx.at({ ...c, [v.band]: 2 }));
        } else {
          mid.push(idx.at(c));
        }
      }
      series.push({ low, mid, high });
    }
    let lo = logY ? gPosLo : gLo, hi = logY ? gPosHi : gHi;
    if (lo === hi) { lo -= 1; hi += 1; }
    if (!logY) {
      const margin = (hi - lo) * 0.06;
      lo = lo >= 0 ? Math.max(0, lo - margin) : lo - margin;
      hi += margin;
    }
    const yMin = logY ? Math.log10(Math.max(lo, 1e-12)) : lo;
    const yMax = logY ? Math.log10(Math.max(hi, 1e-12)) : hi;
    const mapY = y => {
      const a = logY ? Math.log10(Math.max(y, 1e-12)) : y;
      return padT + (yMax - a) / Math.max(yMax - yMin, 1e-12) * plotH;
    };
    // Entries lie by their place along x, which is even for positions.
    const flat = x => logX ? Math.log10(x) : x, back = x => logX ? Math.pow(10, x) : x;
    const placed = xs.filter(Number.isFinite).map(flat);
    const xMin = placed.reduce((a, b) => Math.min(a, b), Infinity), xMax = placed.reduce((a, b) => Math.max(a, b), -Infinity);
    const mapPlace = x => padL + (xMax > xMin ? (flat(x) - xMin) / (xMax - xMin) : 0.5) * plotW;
    const mapX = i => mapPlace(xs[i]);

    const borderCol = getComputedStyle(document.body).getPropertyValue('--border');
    const mutedCol = getComputedStyle(document.body).getPropertyValue('--muted');
    ctx.font = '11px ui-monospace, Menlo, monospace';
    ctx.fillStyle = mutedCol;
    ctx.strokeStyle = borderCol;
    ctx.lineWidth = 1;

    // Subtle horizontal gridlines + 5 y-ticks.
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let k = 0; k <= 4; k++) {
      const t = k / 4;
      const py = padT + t * plotH;
      const val = logY ? Math.pow(10, yMax - t * (yMax - yMin)) : (hi - t * (hi - lo));
      ctx.globalAlpha = k === 4 ? 1 : 0.35;
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.fillText(fmt(val), padL - 8, py);
    }
    // Y-axis line.
    ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + plotH); ctx.stroke();

    // X-ticks + x-axis label.
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const xTicks = Math.min(nX, 5);
    if (idx.isValue(v.x)) {
      // Powers of ten on a logarithmic axis with several, otherwise five even places.
      const from = Math.ceil(xMin - 1e-6), powers = Math.floor(xMax + 1e-6) - from;
      let marks = xMax > xMin ? [0, 1, 2, 3, 4].map(k => xMin + k / 4 * (xMax - xMin)) : [xMin];
      if (logX && powers >= 1) marks = Array.from({ length: powers + 1 }, (_, k) => from + k).filter((_, k) => k % Math.ceil(powers / 6) === 0);
      for (const m of marks) {
        const text = idx.write(v.x, back(m)), half = ctx.measureText(text).width / 2;
        ctx.fillText(text, Math.min(mapPlace(back(m)), W - half - 4), padT + plotH + 6);  // long ones stay inside
      }
    } else for (let k = 0; k < xTicks; k++) {
      const xi = xTicks > 1 ? Math.round(k * (nX - 1) / (xTicks - 1)) : 0;
      ctx.fillText(String(idx.tick(v.x, xi)), mapX(xi), padT + plotH + 6);
    }
    ctx.fillText(idx.name(v.x), padL + plotW / 2, H - 14);

    // Clip plotted geometry strictly inside the axes box.
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();
    for (let h = 0; h < nH; h++) {
      const col = PALETTE[h % PALETTE.length];
      const { low, mid, high } = series[h];
      if (v.band) {
        ctx.fillStyle = col + '33';
        ctx.beginPath();
        let any = false;
        for (let x = 0; x < nX; x++) if (Number.isFinite(high[x]) && Number.isFinite(xs[x])) {
          const px = mapX(x), py = mapY(high[x]);
          if (!any) { ctx.moveTo(px, py); any = true; } else ctx.lineTo(px, py);
        }
        for (let x = nX - 1; x >= 0; x--) if (Number.isFinite(low[x]) && Number.isFinite(xs[x])) ctx.lineTo(mapX(x), mapY(low[x]));
        if (any) { ctx.closePath(); ctx.fill(); }
      }
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
      let started = false;
      for (let x = 0; x < nX; x++) {
        if (!Number.isFinite(mid[x]) || !Number.isFinite(xs[x]) || (logY && mid[x] <= 0)) { started = false; continue; }
        const px = mapX(x), py = mapY(mid[x]);
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.restore();

    // Dots where there is room for one at each entry, and always for an entry without a neighbor, which no line shows.
    const gap = plotW / nX, size = Math.min(Math.max(gap / 6, 3), 4), ground = getComputedStyle(document.body).getPropertyValue('--bg');
    for (let h = 0; h < nH; h++) {
      const { mid } = series[h], shown = x => Number.isFinite(mid[x]) && Number.isFinite(xs[x]) && !(logY && mid[x] <= 0);
      for (let x = 0; x < nX; x++) if (shown(x) && (gap >= 12 || !shown(x - 1) && !shown(x + 1))) {
        for (const [r, col] of [[size + 1.5, ground], [size, PALETTE[h % PALETTE.length]]]) {  // a ring keeps dots apart from lines
          ctx.fillStyle = col; ctx.beginPath(); ctx.arc(mapX(x), mapY(mid[x]), r, 0, Math.PI * 2); ctx.fill();
        }
      }
    }

    cv.onmousemove = ev => {
      const rect = cv.getBoundingClientRect();
      const px = (ev.clientX - rect.left) / rect.width * W;
      let x = 0;
      for (let i = 1; i < nX; i++) if (Math.abs(mapX(i) - px) < Math.abs(mapX(x) - px) || !Number.isFinite(xs[x])) x = i;
      const vals = series.slice(0, 8).map((s, h) => {
        const pre = v.hue ? idx.name(v.hue) + '=' + idx.tick(v.hue, h) + ':' : '';
        return v.band ? pre + fmt(s.mid[x]) + ' [' + fmt(s.low[x]) + '..' + fmt(s.high[x]) + ']' : pre + fmt(s.mid[x]);
      }).join('  ');
      readout.textContent = (plabel ? plabel + '  ' : '') + idx.name(v.x) + '=' + idx.tick(v.x, x) + ' → ' + vals;
    };
  }

  function drawScatter(cv, base, plabel) {
    const W = 400, H = 340, pad = 34;
    const ctx = sizeCanvas(cv, W, H);
    ctx.clearRect(0, 0, W, H);
    const nH = v.hue ? idx.dim(v.hue) : 1, nP = v.point ? idx.dim(v.point) : 1;
    const pts = [];
    for (let h = 0; h < nH; h++) for (let p = 0; p < nP; p++) {
      const c = { ...base };
      if (v.hue) c[v.hue] = h;
      if (v.point) c[v.point] = p;
      const x = idx.at({ ...c, [v.xy]: 0 }), y = idx.at({ ...c, [v.xy]: 1 });
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      pts.push({ h, p, x, y });
    }
    const mapX = x => pad + (x - sXLo) / (sXHi - sXLo) * (W - 2 * pad);
    const mapY = y => pad + (sYHi - y) / (sYHi - sYLo) * (H - 2 * pad);
    for (const pt of pts) {
      ctx.fillStyle = PALETTE[pt.h % PALETTE.length];
      ctx.beginPath(); ctx.arc(mapX(pt.x), mapY(pt.y), 2.5, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = getComputedStyle(document.body).getPropertyValue('--muted');
    ctx.font = '11px ui-monospace, Menlo, monospace';
    ctx.fillText(v.xy + ': x=[' + fmt(sXLo) + ',' + fmt(sXHi) + '] y=[' + fmt(sYLo) + ',' + fmt(sYHi) + ']', pad, H - 10);
  }

  if (slider) {
    slider.oninput = () => { frame = Number(slider.value); draw(); };
    playBtn.onclick = () => {
      playing = !playing;
      playBtn.textContent = playing ? 'Pause' : 'Play';
      if (playing) timer = setInterval(() => { frame = (frame + 1) % nFrames; slider.value = frame; draw(); }, 80);
      else clearInterval(timer);
    };
  }
  draw();
  return card;
}

const root = document.getElementById('root');
for (const p of PLOTS) root.appendChild(renderPlot(p));
</script>
</body>
</html>
`
