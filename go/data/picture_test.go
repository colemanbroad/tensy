package data

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// fill makes an array from a function of the position.
func fill(kind string, f func(at int64) float64, dims ...int64) Array {
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	a := Array{dims, make([]float64, n), kind}
	for i := range a.Data {
		a.Data[i] = f(int64(i))
	}
	return a
}

func TestPictures(t *testing.T) {
	none, few, full := Screen{Width: 80}, Screen{Width: 80, Colors: 256}, Screen{Width: 80, Colors: 1 << 24}
	diagonal := fill("i1", func(i int64) float64 { return map[bool]float64{true: 1}[i/16 == i%16] }, 16, 16)
	ramp := fill("f32", func(i int64) float64 { return float64(i / 16) }, 16, 16)
	hole := fill("f32", func(i int64) float64 {
		if i < 16 {
			return math.Inf(-1)
		}
		return 1
	}, 16, 16)
	red := fill("f32", func(i int64) float64 { return map[bool]float64{true: 1}[i%3 == 0] }, 16, 20, 3)
	for _, c := range []struct {
		name   string
		a      Array
		axes   string
		screen Screen
		want   string
	}{
		{"dots", diagonal, "y x", none, "⠑⢄⠀⠀⠀⠀⠀⠀\n⠀⠀⠑⢄⠀⠀⠀⠀\n"},
		{"narrow dots", diagonal, "y x", Screen{Width: 4}, "⠑⢄⠀⠀\n⠀⠀⠑⢄"},
		{"pages of dots", fill("i1", func(i int64) float64 { return float64(i / 256) }, 2, 16, 16), "t y x", none, "[t=1]\n⣿⣿⣿⣿⣿⣿⣿⣿\n"},
		{"numbers in a file", ramp, "y x", none, "0   0   0"},
		{"colors", ramp, "y x", full, "\x1b[38;2;68;1;84;48;2;"},
		{"scale", ramp, "y x", full, "\n0 \x1b["},
		{"few colors", ramp, "y x", few, "\x1b[38;5;53;48;5;"},
		{"nothing to draw", hole, "y x", full, "\x1b[0;38;2;68;1;84m▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄\x1b[0m\n"},
		{"red", red, "y x rgb", full, "\x1b[38;2;255;0;0;48;2;255;0;0m" + strings.Repeat("▀", 20) + "\x1b[0m\n"},
		{"another index of length 3", red, "y x fold", full, "[y=0]\n1  0  0\n"},
		{"rising", fill("f32", func(i int64) float64 { return float64(i) }, 31), "t", full, "⣀⣀⠤⠤⠒⠒⠊⠉\x1b[0m\n"},
		{"labels", fill("i64", func(i int64) float64 { return float64(i) - 5 }, 16), "t", full, "\x1b[0m\n-5  -4  -3  -2  -1  …  6  7  8  9  10"},
		{"log", fill("f32", func(i int64) float64 { return math.Pow(10, -float64(i)) }, 16), "t", full, "\n  log \x1b[38;2;"},
		{"a gap", fill("f32", func(i int64) float64 {
			if i == 8 {
				return math.NaN()
			}
			return float64(i / 8)
		}, 17), "t", full, "⠀⠀⠀⠀"},
		{"list in a file", fill("f32", func(i int64) float64 { return float64(i) }, 16), "t", none, "0  1  2  3  4  …  11  12  13  14  15"},
		{"small", fill("f32", func(i int64) float64 { return 1 }, 2, 3), "y x", full, "1  1  1\n1  1  1"},
	} {
		if got := c.a.String(strings.Fields(c.axes), c.screen); !strings.Contains(got, c.want) {
			t.Errorf("%s: got\n%q\nwithout\n%q", c.name, got, c.want)
		}
	}
	for _, a := range []Array{fill("f32", func(i int64) float64 { return 3 }, 40), fill("f32", func(i int64) float64 { return math.NaN() }, 40), fill("f32", func(i int64) float64 { return float64(i) }, 10)} {
		if got := a.String([]string{"t"}, full); strings.Contains(got, "\n") {
			t.Errorf("a list without a curve became %q", got)
		}
	}
	if got := red.String([]string{"y", "x", "rgb"}, Screen{Width: 10, Colors: 1 << 24}); strings.Count(got, "▀") != 40 {
		t.Errorf("20 by 16 pixels need 10 by 4 characters, not %q", got)
	}
}

// More than ten pictures become a film where the screen can change, and each must leave room for the cursor.
func TestFilm(t *testing.T) {
	at := func(i int64) float64 { return float64(i) }
	axes := []string{"t", "y", "x"}
	for _, c := range []struct {
		name   string
		a      Array
		screen Screen
		n      int64
	}{
		{"numbers", fill("f32", at, 12, 32, 40), Screen{80, 24, 256}, 12},
		{"conditions", fill("i1", at, 12, 90, 40), Screen{80, 24, 0}, 12},
		{"short screen", fill("f32", at, 12, 60, 40), Screen{80, 10, 256}, 12},
		{"narrow screen", fill("f32", at, 12, 60, 40), Screen{9, 40, 256}, 12},
		{"ten pictures", fill("f32", at, 10, 32, 40), Screen{80, 24, 256}, 0},
		{"a file", fill("f32", at, 12, 32, 40), Screen{80, 0, 256}, 0},
		{"no colors", fill("f32", at, 12, 32, 40), Screen{80, 24, 0}, 0},
		{"small matrices", fill("f32", at, 12, 3, 4), Screen{80, 24, 256}, 0},
	} {
		n, picture := c.a.Film(axes, c.screen)
		if n != c.n {
			t.Errorf("%s: a film of %d pictures, not %d", c.name, n, c.n)
		}
		if n == 0 {
			continue
		}
		text := picture(n - 1)
		if lines := strings.Count(text, "\n"); lines >= c.screen.Height || !strings.HasPrefix(text, "[t=11]\n") {
			t.Errorf("%s: %d lines do not fit in %d, or the position is missing:\n%q", c.name, lines, c.screen.Height, text)
		}
		if row := strings.Split(text, "\n")[1]; strings.Count(row, "▀") > c.screen.Width {
			t.Errorf("%s: %q is too wide", c.name, row)
		}
	}
	if got := fill("i1", at, 12, 16, 16).String(axes, Screen{Width: 80}); !strings.Contains(got, "⣿\n…\n[t=7]\n") || strings.Count(got, "[t=") != 10 {
		t.Errorf("a file needs the first and the last five pictures, not\n%s", got)
	}
	// 3 pixels become 2, so each new one covers half of the pixel in the middle.
	if got := (picture{3, 3, 1, []float64{0, 3, 6, 0, 3, 6, 0, 3, 6}}).fit(2, 2).data; !slices.Equal(got, []float64{1, 5, 1, 5}) {
		t.Errorf("the averages should be 1 and 5, not %v", got)
	}
}
