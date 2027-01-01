package data

import (
	"fmt"
	"math"
	"strings"
)

// Screen says what can be drawn where results are printed.
type Screen struct {
	Width  int // in characters
	Height int // in lines, or 0 if what is printed stays, as in a file
	Colors int // 0, 256 or more
}

// color has red, green and blue from 0 to 255. Nothing is drawn where it is nil.
type color []int

// code selects a color in the terminal. With just 256 of them, each part has the levels 0, 95, 135, 175, 215 and 255.
func (s Screen) code(c color) string {
	if s.Colors > 256 {
		return fmt.Sprintf("2;%d;%d;%d", c[0], c[1], c[2])
	}
	level := func(x int) int {
		if x < 48 {
			return 0
		}
		return max(1, (x-35)/40)
	}
	return fmt.Sprintf("5;%d", 16+36*level(c[0])+6*level(c[1])+level(c[2]))
}

// The colors from the smallest to the largest number, as in the REPL.
var viridis = [][3]float64{{68, 1, 84}, {72, 40, 120}, {62, 74, 137}, {49, 104, 142}, {38, 130, 142}, {31, 158, 137}, {53, 183, 121}, {109, 205, 89}, {180, 222, 44}, {253, 231, 37}}

// picture is a matrix of pixels with one or three numbers each.
type picture struct {
	rows, cols, parts int64
	data              []float64
}

// at gives NaN outside.
func (p picture) at(r, c, part int64) float64 {
	if r >= p.rows || c >= p.cols {
		return math.NaN()
	}
	return p.data[(r*p.cols+c)*p.parts+part]
}

// fit averages squares of pixels until there are at most rows by cols.
func (p picture) fit(rows, cols int) picture {
	side := max(1, float64(p.rows)/float64(rows), float64(p.cols)/float64(cols))
	if side == 1 {
		return p
	}
	q := picture{max(1, int64(float64(p.rows)/side+0.5)), max(1, int64(float64(p.cols)/side+0.5)), p.parts, nil}
	// Squares can cover parts of pixels. share is how much of pixel i belongs to square k.
	share := func(i, k int64) float64 {
		return min(float64(i+1), float64(k+1)*side) - max(float64(i), float64(k)*side)
	}
	for i := range q.rows * q.cols * q.parts {
		row, col, sum, n := i/q.parts/q.cols, i/q.parts%q.cols, 0.0, 0.0
		for r := int64(float64(row) * side); share(r, row) > 1e-6; r++ {
			for c := int64(float64(col) * side); share(c, col) > 1e-6; c++ {
				if x, w := p.at(r, c, i%q.parts), share(r, row)*share(c, col); finite(x) {
					sum, n = sum+w*x, n+w
				}
			}
		}
		q.data = append(q.data, sum/n)
	}
	return q
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// dots draws conditions with 2 by 4 pixels in each character.
func (p picture) dots() string {
	var out strings.Builder
	for r := int64(0); r < p.rows; r += 4 {
		for c := int64(0); c < p.cols; c += 2 {
			sign := '⠀'
			for i, dot := range []rune{1, 8, 2, 16, 4, 32, 64, 128} {
				if p.at(r+int64(i)/2, c+int64(i)%2, 0) > 0 {
					sign += dot
				}
			}
			out.WriteRune(sign)
		}
		out.WriteString("\n")
	}
	return out.String()
}

// blocks draws two pixels in each character, one above the other.
func (p picture) blocks(s Screen, pixel func(r, c int64) color) string {
	var out strings.Builder
	for r := int64(0); r < p.rows; r += 2 {
		last := ""
		for c := range p.cols {
			top, bottom := pixel(r, c), pixel(r+1, c)
			style, sign := "0", " "
			switch {
			case top != nil && bottom != nil:
				style, sign = "38;"+s.code(top)+";48;"+s.code(bottom), "▀"
			case top != nil:
				style, sign = "0;38;"+s.code(top), "▀"
			case bottom != nil:
				style, sign = "0;38;"+s.code(bottom), "▄"
			}
			if style != last {
				fmt.Fprintf(&out, "\x1b[%sm", style)
			}
			out.WriteString(sign)
			last = style
		}
		out.WriteString("\x1b[0m\n")
	}
	return out.String()
}

// rgb shows three numbers from 0 to 1 as red, green and blue.
func (p picture) rgb(r, c int64) color {
	x := make(color, 3)
	for i := range x {
		v := p.at(r, c, int64(i))
		if !finite(v) {
			return nil
		}
		x[i] = int(255*min(max(v, 0), 1) + 0.5)
	}
	return x
}

// heat gives the color of a number between lo and hi.
func heat(x, lo, hi float64) color {
	if !finite(x) {
		return nil
	}
	at := 0.0
	if hi > lo {
		at = min(max((x-lo)/(hi-lo), 0), 1) * float64(len(viridis)-1)
	}
	i := min(int(at), len(viridis)-2)
	c := make(color, 3)
	for k := range c {
		c[k] = int(viridis[i][k] + (at-float64(i))*(viridis[i+1][k]-viridis[i][k]) + 0.5)
	}
	return c
}

// scale shows which colors the numbers from lo to hi have.
func (s Screen) scale(lo, hi float64) string {
	bar := picture{rows: 1, cols: 24}.blocks(s, func(r, c int64) color { return heat(float64(c), 0, 23) })
	return fmt.Sprintf("%.3g %s %.3g\n", lo, strings.TrimSuffix(bar, "\n"), hi)
}

// even spreads n places from 0 to 1.
func even(n int) []float64 {
	at := make([]float64, n)
	for i := range at {
		at[i] = float64(i) / float64(max(n-1, 1))
	}
	return at
}

// radius is how many pixels the dots of a curve with n points extend to each side: none if they would run together.
func radius(n int, cols int64) int64 {
	if 6*int64(n) > cols {
		return 0
	}
	return 1
}

// spot calls set for the pixels of a dot.
func spot(r, c, radius int64, set func(r, c int64)) {
	for i := r - radius; i <= r+radius; i++ {
		for j := c - radius; j <= c+radius; j++ {
			set(i, j)
		}
	}
}

// curve draws a list between its smallest and its largest number, with each entry at its place from the left at 0 to the right at 1.
// Few entries get a dot each. The scale is logarithmic if they are positive and more than a factor of 1000 apart.
func (s Screen) curve(list, at []float64, lo, hi float64) string {
	labels := [8]string{0: fmt.Sprintf("%.3g", hi), 7: fmt.Sprintf("%.3g", lo)}
	height := func(x float64) float64 { return x }
	if lo > 0 && hi > 1000*lo {
		height, labels[4] = math.Log, "log"
	}
	side := max(len(labels[0]), len(labels[4]), len(labels[7]))
	p := picture{rows: 4 * int64(len(labels)), cols: 2 * int64(max(8, min(72, s.Width-side-1))), parts: 1}
	p.data = make([]float64, p.rows*p.cols)
	var x0, y0 float64
	joined := false
	edge := radius(len(list), p.cols)
	for i, v := range list {
		x := float64(edge) + at[i]*float64(p.cols-1-2*edge)
		y := float64(edge) + (height(hi)-height(v))/(height(hi)-height(lo))*float64(p.rows-1-2*edge)
		drawn := finite(v) && finite(x)
		if drawn {
			if !joined {
				x0, y0 = x, y
			}
			n := math.Ceil(max(math.Abs(x-x0), math.Abs(y-y0), 1))
			for k := range int(n) + 1 { // a line from the last point
				t := float64(k) / n
				p.data[int64(y0+t*(y-y0)+0.5)*p.cols+int64(x0+t*(x-x0)+0.5)] = 1
			}
			spot(int64(y+0.5), int64(x+0.5), edge, func(r, c int64) { p.data[r*p.cols+c] = 1 })
		}
		x0, y0, joined = x, y, drawn
	}
	var out strings.Builder
	for i, line := range strings.Split(strings.TrimSuffix(p.dots(), "\n"), "\n") {
		fmt.Fprintf(&out, "%*s \x1b[38;%sm%s\x1b[0m\n", side, labels[i], s.code(heat(float64(9-i), 0, 9)), line)
	}
	return out.String()
}
