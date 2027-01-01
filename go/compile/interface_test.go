package compile

import (
	"fmt"
	"strings"
	"testing"

	"tensy/syntax"
)

// A host learns the order, tag and length of each index, which input limits positions, and which results lack an order.
func TestInterface(t *testing.T) {
	src := `index
    b    : Batch  # example
    word : Word   # entry of the vocabulary
    c    : Channel

type Layer
    k : [c c'<3]float
type Net
    table  : [word c]float
    layers : [l]Layer

# Look up words.
lookup(n : Net, text[b t]&word, at[b]&text.t) → [b t c], [b]&t = n.table[word=text], at
loose(x[b c], steps : int) = x * steps, sum{c} x, x > 0
outer(n[b l]Net) = n
inner(n[b]Net) = n
nearest(x[b c]) → [c r] = smallest{b → r}(x, 256)
corners()
    z = normal()
    z + [b c: [0, 0], [3, 0]]
passed(x[b ...], y[(c)]) = x, y
`
	own := []*syntax.File{syntax.Parse("a.tensy", src)}
	r := Check(syntax.Complete(own, nil))
	if len(r.Errors) > 0 {
		t.Fatal(r.Errors[0])
	}
	about, got := r.Interface(own), ""
	list := func(what string, xs []Array) {
		for _, x := range xs {
			got += fmt.Sprintf("  %s %s [", what, x.Path)
			for i, a := range x.Indices {
				got += strings.Repeat(" ", min(i, 1)) + a.Name
				if a.Length > 0 {
					got += fmt.Sprint("<", a.Length)
				}
			}
			got += "]" + strings.TrimRight(x.Type+" "+x.Within, " ") + "\n"
		}
	}
	for _, f := range about.Functions {
		got += strings.TrimRight(f.Name+" "+f.Order, " ") + "\n"
		list("in", f.Inputs)
		list("out", f.Results)
	}
	for _, x := range about.Types {
		got += x.Name + "\n"
		list("field", x.Fields)
	}
	want := `lookup
  in n.table [word c]float
  in n.layers.k [l c c'<3]float
  in text [b t]&word n.table.word
  in at [b]&t text.t
  out out_0 [b t c]float
  out out_1 [b]&t
loose → [b c], [b], [b c]bool
  in x [b c]float
  in steps []int
  out out_0 [b c]float
  out out_1 [b]float
  out out_2 [b c]bool
outer → [b l]Net
  in n.table [b l word c]float
  in n.layers.k [b l l c c'<3]float
  out out.table [b l word c]float
  out out.layers.k [b l l c c'<3]float
inner
  in n.table [b word c]float
  in n.layers.k [b l c c'<3]float
  out out.table [b word c]float
  out out.layers.k [b l c c'<3]float
nearest
  in x [b c]float
  out out [c r]&b
corners → [b c]
  in seed []random
  out out [b<2 c<2]float
passed
  in x [b]float
  in y [c]float
  out out_0 [b]float
  out out_1 [c]float
Layer
  field k [c c'<3]float
Net
  field table [word c]float
  field layers.k [l c c'<3]float
`
	if got != want {
		t.Errorf("gives\n%s\nnot\n%s", got, want)
	}
	first := about.Functions[0]
	if at := first.Inputs[0].Indices[0]; first.Doc != "Look up words." || at.Tag != "Word" || at.Meaning != "entry of the vocabulary" {
		t.Error(first.Doc, at)
	}
}
