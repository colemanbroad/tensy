// Package syntax parses Tensy source.
package syntax

import (
	"fmt"
	"slices"
	"strings"
)

// Pos is a source range on one line. Line is one-based, columns count runes from zero.
type Pos struct {
	File           string
	Line, Col, End int
}

func (p Pos) At() Pos { return p }
func (p Pos) String() string {
	if p.Line == 0 {
		return p.File // not a place in a file, but a flag
	}
	return fmt.Sprintf("%s:%d:%d", p.File, p.Line, p.Col+1)
}

// Error is a message about one place in the source.
type Error struct {
	Pos
	Msg     string
	From    *Pos  // where a called function failed
	Missing *Name // a function or type that no file defines
}

func (e *Error) Error() string {
	if e.From != nil {
		return fmt.Sprintf("%s: %s (%s)", e.Pos, e.Msg, e.From)
	}
	return e.Pos.String() + ": " + e.Msg
}

type Expr interface{ At() Pos }

type Stmt interface{ At() Pos }

type (
	Num struct {
		Pos
		Text string
	}
	Name struct {
		Pos
		ID string
	}
	Unary struct {
		Pos
		Op string
		X  Expr
	}
	Binary struct {
		Pos
		Op   string
		L, R Expr
	}
	// Contract is x *d y or x *{h c} y.
	Contract struct {
		Pos
		Over []string
		L, R Expr
	}
	If struct {
		Pos
		Cond, Then, Else Expr
	}
	Tuple struct {
		Pos
		Items []Expr
	}
	// Array is [d: a, b]. In [i d: [a, b], [c, e]] the items are rows, which are arrays over the other indices.
	Array struct {
		Pos
		Over  []string
		Items []Expr
		Row   bool
	}
	// Call covers functions f{a (h w) → c}(x), records R(x=a) and grad{w}(f)(x). A function or type of
	// another file has a name such as muon.adam, with the position of its last part.
	Call struct {
		Pos
		Fn      Name
		Grad    string // "", "grad" or "value_and_grad"
		Wrt     Name
		In, Out [][]string // nil Out without an arrow
		Args    []Expr
		Fields  []Name // set for a record
	}
	// Reduce is sum{i j} x.
	Reduce struct {
		Pos
		Op   string
		Over []string
		X    Expr
	}
	// For is `for i j < 3: body`.
	For struct {
		Pos
		Over  []string
		Sizes []Expr // a bound such as 3, or nil
		Body  *Block
	}
	// Loop is `fold i < 3 with x = a: body` or `scan i with x = a: body`.
	Loop struct {
		Pos
		Scan bool
		Over string
		Size Expr // or nil
		Vars []Name
		Init []Expr
		Body *Block
	}
	// Gather is x[i=a j=b]. All items read x at once.
	Gather struct {
		Pos
		X     Expr
		Items []Item
	}
	Item struct {
		Pos
		Index string
		X     Expr
	}
	// Rename is x{old → new}, x{(f g) → e}, x{e → (f g<4)}, x{p[5:10] → q} or x{p[5:10]}, which keeps the name.
	Rename struct {
		Pos
		X     Expr
		Items []Swap
	}
	Swap struct {
		Pos
		Old, New []string
		Sizes    []Expr // of the new indices, or nil
		Slice    bool
		From, To Expr // of a slice, or nil
	}
	// Field is x.f for a field of a record, or x.i for the length of an index.
	Field struct {
		Pos
		X    Expr
		Name string
	}
)

type Block struct {
	Stmts  []Stmt
	Result Expr
}

type (
	// Assign is `x = a`, or `x, y = a, b` for a tuple. `[d: x, y] = a` names the entries of a tensor along the
	// indices Over, which have as many entries as Sizes says.
	Assign struct {
		Pos
		Targets []Name
		Over    []string
		Sizes   []int
		Value   Expr
	}
	Assert struct {
		Pos
		Cond Expr
	}
)

// Slot is one index of a type. Many marks (i), which also accepts several indices, and Size is the 3 of j<3.
type Slot struct {
	Name string
	Many bool
	Size Expr
}

type Type struct {
	Pos
	Shaped bool
	Slots  []Slot
	Rest   bool   // ...
	Elem   string // "" when unstated, else float, int, bool, &i or a record such as Net or spiral.Net
	Of     Name   // the parameter in &x.i, which says how many positions there are
}

// String writes a type as the source does.
func (t *Type) String() string {
	out := ""
	if t.Shaped {
		var in []string
		for _, s := range t.Slots {
			switch {
			case s.Many:
				in = append(in, "("+s.Name+")")
			case s.Size != nil:
				in = append(in, s.Name+"<"+Source(s.Size))
			default:
				in = append(in, s.Name)
			}
		}
		if t.Rest {
			in = append(in, "...")
		}
		out = "[" + strings.Join(in, " ") + "]"
	}
	if t.Of.ID != "" {
		return out + "&" + t.Of.ID + "." + t.Elem[1:]
	}
	return out + t.Elem
}

// Typed writes a name with its type as signatures do: x[i]float, but n : int.
func Typed(name, typ string) string {
	if strings.HasPrefix(typ, "[") {
		return name + typ
	}
	return name + " : " + typ
}

// Source writes a number, a name or a field as in w.d1.wa. Other expressions become "…".
func Source(e Expr) string {
	switch e := e.(type) {
	case *Num:
		return e.Text
	case *Name:
		return e.ID
	case *Field:
		return Source(e.X) + "." + e.Name
	}
	return "…"
}

// Parts lists the expressions inside another one. The bodies of `for` and loops are blocks, so they are not among them.
func Parts(e Expr) (out []Expr) {
	switch e := e.(type) {
	case *Unary:
		out = []Expr{e.X}
	case *Binary:
		out = []Expr{e.L, e.R}
	case *Contract:
		out = []Expr{e.L, e.R}
	case *If:
		out = []Expr{e.Then, e.Cond, e.Else}
	case *Tuple:
		out = e.Items
	case *Array:
		out = e.Items
	case *Call:
		out = e.Args
	case *Reduce:
		out = []Expr{e.X}
	case *For:
		out = e.Sizes
	case *Loop:
		out = append([]Expr{e.Size}, e.Init...)
	case *Gather:
		out = []Expr{e.X}
		for _, it := range e.Items {
			out = append(out, it.X)
		}
	case *Rename:
		out = []Expr{e.X}
		for _, it := range e.Items {
			out = append(append(out, it.Sizes...), it.From, it.To)
		}
	case *Field:
		out = []Expr{e.X}
	}
	return slices.DeleteFunc(slices.Clone(out), func(x Expr) bool { return x == nil })
}

// Mentions tells whether an expression reads a variable, outside the bodies of loops.
func Mentions(e Expr, name string) bool {
	n, ok := e.(*Name)
	return ok && n.ID == name || slices.ContainsFunc(Parts(e), func(x Expr) bool { return Mentions(x, name) })
}

// Conditions splits a condition at `and`.
func Conditions(e Expr) []Expr {
	if b, ok := e.(*Binary); ok && b.Op == "and" {
		return append(Conditions(b.L), Conditions(b.R)...)
	}
	return []Expr{e}
}

// Cells are the items of all rows in order.
func (a *Array) Cells() (out []Expr) {
	for _, x := range a.Items {
		if row, ok := x.(*Array); ok && row.Row {
			out = append(out, row.Cells()...)
		} else {
			out = append(out, x)
		}
	}
	return out
}

type Param struct {
	Name
	Type *Type // nil for a bare name
}

type Func struct {
	Name
	Params  []Param
	Results []*Type // after →, one for each value that the body returns, or none
	Body    *Block
	Claims  []Expr // what assertions say about the result, which they call out
	Doc     string
	Last    int // last line of the body
}

type Record struct {
	Name
	Fields []Param
	Doc    string
}

// Index says what a letter means in its file.
type Index struct {
	Name
	Tag Name   // its ID is "" if the file gives none
	Doc string // the comment behind it
}

// Bound is an index in the header of a loop. Limit are the tokens of its limit such as `< 3`, if it has one.
type Bound struct {
	Name  Token
	Limit []Token
}

// Headers lists what each `for`, `fold` and `scan` goes through.
func Headers(tokens []Token) (out [][]Bound) {
	for i, t := range tokens {
		if t.Kind != "name" || !slices.Contains([]string{"for", "fold", "scan"}, t.Text) {
			continue
		}
		var items []Bound
		depth, open := 0, false // whether a limit has started
		for _, t := range tokens[i+1:] {
			if depth == 0 && slices.Contains([]string{":", ",", "with"}, t.Text) {
				if open = false; t.Text != "," {
					break
				}
				continue
			}
			if strings.Contains("([{", t.Text) {
				depth++
			} else if strings.Contains(")]}", t.Text) {
				depth--
			}
			if open = open || t.Text == "<"; open && len(items) > 0 {
				last := &items[len(items)-1]
				last.Limit = append(last.Limit, t)
			} else if t.Kind == "name" {
				items = append(items, Bound{Name: t})
			}
		}
		out = append(out, items)
	}
	return out
}

type File struct {
	Path    string
	Extra   bool // nobody named it, but another file uses it
	Indices []Index
	Tokens  []Token
	Outside []Name // the functions and types of other files, such as muon.adam
	Consts  []Stmt // in order
	Funcs   []*Func
	Records []*Record
	Errors  []*Error
}

// Letter is an index name without its primes.
func Letter(index string) string { return strings.TrimRight(index, "'\"") }

// Index finds what the file says about an index. Those of p also hold for p' and p".
func (f *File) Index(name string) (Index, bool) {
	at := slices.IndexFunc(f.Indices, func(x Index) bool { return x.ID == Letter(name) })
	if at < 0 {
		return Index{}, false
	}
	return f.Indices[at], true
}

// Types are the types that the signature writes.
func (f *Func) Types() (out []*Type) {
	for _, p := range f.Params {
		out = append(out, p.Type)
	}
	return slices.DeleteFunc(append(out, f.Results...), func(t *Type) bool { return t == nil })
}

// Returned lists the distinct indices that the signature gives for the results, in order.
func (f *Func) Returned() (out []string) {
	for _, t := range f.Results {
		for _, s := range t.Slots {
			if !slices.Contains(out, s.Name) {
				out = append(out, s.Name)
			}
		}
	}
	return out
}

// Slots lists the distinct indices of a function's parameters in order.
func (f *Func) Slots() []Slot {
	var out []Slot
	seen := map[string]int{}
	for _, p := range f.Params {
		if p.Type == nil {
			continue
		}
		for _, s := range p.Type.Slots {
			if at, ok := seen[s.Name]; ok {
				out[at].Many = out[at].Many && s.Many
				continue
			}
			seen[s.Name] = len(out)
			out = append(out, s)
		}
	}
	return out
}
