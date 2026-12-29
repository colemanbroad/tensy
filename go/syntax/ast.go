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
	// Len is |i|.
	Len struct {
		Pos
		Index string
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
	// Array is [d: a, b] or [i d: [a, b], [c, e]], with the items of all rows in order.
	Array struct {
		Pos
		Over  []string
		Dims  []int64
		Items []Expr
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
	// For is `for i j: body`.
	For struct {
		Pos
		Over []string
		Body *Block
	}
	// Loop is `fold i with x = a: body` or `scan i with x = a: body`.
	Loop struct {
		Pos
		Scan bool
		Over string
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
	// Rename is x{old → new}, x{(f g) → e}, x{e → (f g)} or x{p[5:10] → q}.
	Rename struct {
		Pos
		X     Expr
		Items []Swap
	}
	Swap struct {
		Pos
		Old, New []string
		Slice    bool
		From, To Expr // of a slice, or nil
	}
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
	Assign struct {
		Pos
		Targets []Name
		Value   Expr
	}
	// SetLen is |i| = n. A bound such as `for i < n:` puts one before its statement.
	SetLen struct {
		Pos
		Index Name
		Value Expr
	}
	Assert struct {
		Pos
		Cond Expr
	}
)

// Slot is one index of a type. Many marks (i), which also accepts several indices.
type Slot struct {
	Name string
	Many bool
}

type Type struct {
	Pos
	Shaped bool
	Slots  []Slot
	Rest   bool   // ...
	Elem   string // "" when unstated, else float, int, bool, &i or a record such as Net or spiral.Net
}

// String writes a type as the source does.
func (t *Type) String() string {
	out := ""
	if t.Shaped {
		var in []string
		for _, s := range t.Slots {
			if s.Many {
				in = append(in, "("+s.Name+")")
			} else {
				in = append(in, s.Name)
			}
		}
		if t.Rest {
			in = append(in, "...")
		}
		out = "[" + strings.Join(in, " ") + "]"
	}
	return out + t.Elem
}

type Param struct {
	Name
	Type *Type // nil for a bare name
}

type Func struct {
	Name
	Params []Param
	Result *Type
	Body   *Block
	Doc    string
	Last   int // last line of the body
}

type Record struct {
	Name
	Fields []Param
	Doc    string
}

// Index says what a letter means in its file.
type Index struct {
	Name
	Tag Name // its ID is "" if the file gives none
}

type File struct {
	Path    string
	Extra   bool // nobody named it, but another file uses it
	Indices []Index
	Tokens  []Token
	Outside []Name      // the functions and types of other files, such as muon.adam
	Consts  []Stmt      // Assign and SetLen, in order
	Lengths map[Pos]Pos // where an index gets its length, and the text of the length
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
