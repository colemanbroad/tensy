package graph

import (
	"slices"
	"testing"
)

// Padding by -1 and 1 moves the entries although the length stays, and entries
// that were cut off do not come back.
func TestPad(t *testing.T) {
	g := New()
	x := g.Arg(0, []int64{4}, "f64")
	pad := func(x *Node, lo, hi int64) *Node { return g.Pad(x, 0, []int64{lo}, []int64{hi}, []int64{0}) }
	if pad(x, 0, 0) != x || pad(pad(x, 1, 2), -1, -2) != x {
		t.Error("padding by nothing is not x")
	}
	if y := pad(x, -1, 1); y == x || !slices.Equal(y.Dims, x.Dims) {
		t.Error("a shift is lost")
	}
	if pad(pad(x, 1, 0), 2, 0) != pad(x, 3, 0) || pad(pad(x, -1, 0), -2, 0) != pad(x, -3, 0) {
		t.Error("two pads in one direction are not merged")
	}
	if pad(pad(x, -1, 0), 1, 0) == x || pad(pad(x, 0, -2), 0, 1) == pad(x, 0, -1) {
		t.Error("entries that were cut off come back")
	}
}
