package syntax

import "strings"

// Span records 1-based line and 0-based column bounds.
type Span struct {
	Line    int
	Col     int
	EndLine int
	EndCol  int
}

// ParseError is a syntax error with source location.
type ParseError struct {
	Line int
	Col  int
	Msg  string
}

func (e ParseError) Error() string { return e.Msg }

// Program is one parsed .tensy file.
type Program struct {
	Path  string
	Stmts []Stmt
	Lines []string
}

// ---- Types & Axis Specs ----

type AxisItem struct {
	Span   Span
	Kind   string     // "ident", "ellipsis", "tuple", "number"
	Name   string     // for ident/number
	Domain Expr       // optional `: Domain`
	Items  []AxisItem // for tuple
}

type AxisSpec struct {
	Span   Span
	Groups [][]AxisItem // split by `;`
}

func (a *AxisSpec) FlatItems() []AxisItem {
	if a == nil {
		return nil
	}
	var out []AxisItem
	for _, g := range a.Groups {
		out = append(out, g...)
	}
	return out
}

type TypeExpr struct {
	Span  Span
	Shape *AxisSpec   // nil for scalar / struct
	Elem  string      // scalar or struct name; empty if TupleElems non-empty
	Tuple []*TypeExpr // tuple element type `(Gz, Gy, Gx)` or tuple return `([pos dim]float, GptBlockW)`
}

type Param struct {
	Span      Span
	Name      string
	Shape     *AxisSpec
	TypeExpr  *TypeExpr
	IsFnParam bool
	FnParams  []*Param
	IsLength  bool // scalar argument used as an index length
}

// ---- Statements ----

type Stmt interface {
	stmtNode()
	GetSpan() Span
}

type TypeDecl struct {
	Span     Span
	Names    []string
	TypeExpr *TypeExpr
}

func (*TypeDecl) stmtNode()       {}
func (s *TypeDecl) GetSpan() Span { return s.Span }

type TypeDef struct {
	Base   string
	Span   Span
	Name   string
	Fields []*TypeDecl
}

func (*TypeDef) stmtNode()       {}
func (s *TypeDef) GetSpan() Span { return s.Span }

type DomainDecl struct {
	ExtentType *TypeExpr // t : [b]Time
	Span       Span
	Names      []string
	Domain     Expr // optional nominal numeric type
	SizeExpr   Expr // optional length expression
}

func (*DomainDecl) stmtNode()       {}
func (s *DomainDecl) GetSpan() Span { return s.Span }

type AliasDef struct {
	Span       Span
	Name       string
	TargetType *TypeExpr
	TargetExpr Expr
}

func (*AliasDef) stmtNode()       {}
func (s *AliasDef) GetSpan() Span { return s.Span }

type AssertStmt struct {
	Span Span
	Expr Expr
}

func (*AssertStmt) stmtNode()       {}
func (s *AssertStmt) GetSpan() Span { return s.Span }

type LogStmt struct {
	Span  Span
	Name  string
	Value Expr // nil for shorthand `log x`
	Cond  Expr // optional `if cond`
}

func (*LogStmt) stmtNode()       {}
func (s *LogStmt) GetSpan() Span { return s.Span }

type AssignStmt struct {
	Span   Span
	Target Expr
	Value  Expr
}

func (*AssignStmt) stmtNode()       {}
func (s *AssignStmt) GetSpan() Span { return s.Span }

type FuncDef struct {
	Span         Span
	Name         string
	Params       []*Param
	ReturnType   *TypeExpr
	Body         []Stmt
	Callees      []string
	ForwardReads bool
}

func (*FuncDef) stmtNode()       {}
func (s *FuncDef) GetSpan() Span { return s.Span }

type ExprStmt struct {
	Span Span
	Expr Expr
}

func (*ExprStmt) stmtNode()       {}
func (s *ExprStmt) GetSpan() Span { return s.Span }

// ---- Expressions ----

type Expr interface {
	exprNode()
	GetSpan() Span
}

type Typed struct {
	Span    Span
	Type    *TypeExpr
	Storage string
	Values  []string // non-nil for vector literals
	Value   Expr
}

func (*Typed) exprNode()       {}
func (e *Typed) GetSpan() Span { return e.Span }

type Broadcast struct {
	Span  Span
	Packs []string
	Axes  []string
	Names []string
	Body  Expr
}

func (*Broadcast) exprNode()       {}
func (e *Broadcast) GetSpan() Span { return e.Span }

type Num struct {
	Span Span
	Text string
}

func (*Num) exprNode()       {}
func (e *Num) GetSpan() Span { return e.Span }

type Coordinate struct {
	Span Span
	ID   string
}

func (*Coordinate) exprNode()       {}
func (e *Coordinate) GetSpan() Span { return e.Span }

type Name struct {
	Span Span
	ID   string
}

func (*Name) exprNode()       {}
func (e *Name) GetSpan() Span { return e.Span }

type Unary struct {
	Span    Span
	Op      string
	Operand Expr
}

func (*Unary) exprNode()       {}
func (e *Unary) GetSpan() Span { return e.Span }

type Binary struct {
	Span  Span
	Op    string
	Left  Expr
	Right Expr
}

func (*Binary) exprNode()       {}
func (e *Binary) GetSpan() Span { return e.Span }

type Contract struct {
	Span  Span
	Axes  []string
	Left  Expr
	Right Expr
}

func (*Contract) exprNode()       {}
func (e *Contract) GetSpan() Span { return e.Span }

type IfExpr struct {
	Span     Span
	ThenExpr Expr
	Cond     Expr
	ElseExpr Expr
}

func (*IfExpr) exprNode()       {}
func (e *IfExpr) GetSpan() Span { return e.Span }

type SizeExpr struct {
	Span Span
	Expr Expr
}

func (*SizeExpr) exprNode()       {}
func (e *SizeExpr) GetSpan() Span { return e.Span }

type TupleExpr struct {
	Span  Span
	Items []Expr
}

func (*TupleExpr) exprNode()       {}
func (e *TupleExpr) GetSpan() Span { return e.Span }

type DimArg struct {
	Span  Span
	Kind  string // "ident", "tuple", "star", "pack_of"
	Name  string
	Items []DimArg
}

func (d DimArg) Display() string {
	if d.Kind == "ident" || d.Kind == "star" {
		return d.Name
	}
	if d.Kind == "pack_of" && len(d.Items) == 1 {
		return d.Name + " of " + d.Items[0].Display()
	}
	parts := make([]string, len(d.Items))
	for i, it := range d.Items {
		parts[i] = it.Display()
	}
	return "(" + strings.Join(parts, " ") + ")"
}

func (d DimArg) Expand() []string {
	if d.Kind == "ident" || d.Kind == "star" {
		if d.Name == "" {
			return nil
		}
		return []string{d.Name}
	}
	var out []string
	for _, it := range d.Items {
		out = append(out, it.Expand()...)
	}
	return out
}

type NamedDim struct {
	Slot string
	Arg  DimArg
}

type DimBind struct {
	Span      Span
	Callee    Expr
	InDims    []DimArg
	NamedDims []NamedDim
	OutDims   []DimArg // non-nil when `->` was present (even if empty)
	HasArrow  bool
}

func (*DimBind) exprNode()       {}
func (e *DimBind) GetSpan() Span { return e.Span }

type AxisOpItem struct {
	Span   Span
	Target DimArg
	Source DimArg
	Mode   string // "rename", "ravel", "unravel", "group"
}

type AxisOp struct {
	Span       Span
	Tensor     Expr
	Ops        []AxisOpItem
	Constraint Expr
}

func (*AxisOp) exprNode()       {}
func (e *AxisOp) GetSpan() Span { return e.Span }

type IndexItem struct {
	Span   Span
	Target *DimArg // nil on the left of an assignment
	Expr   Expr
}

type IndexExpr struct {
	Span   Span
	Tensor Expr
	Items  []IndexItem
}

func (*IndexExpr) exprNode()       {}
func (e *IndexExpr) GetSpan() Span { return e.Span }

type MemberExpr struct {
	Span Span
	Obj  Expr
	Attr string
}

func (*MemberExpr) exprNode()       {}
func (e *MemberExpr) GetSpan() Span { return e.Span }

type CallExpr struct {
	Span   Span
	Callee Expr
	Args   []Expr
}

func (*CallExpr) exprNode()       {}
func (e *CallExpr) GetSpan() Span { return e.Span }

type StructField struct {
	Name  string
	Value Expr
}

type StructLit struct {
	Span     Span
	TypeName string
	Fields   []StructField
}

func (*StructLit) exprNode()       {}
func (e *StructLit) GetSpan() Span { return e.Span }

type ReduceExpr struct {
	Span Span
	Op   string
	Dims []DimArg
	Body Expr
}

func (*ReduceExpr) exprNode()       {}
func (e *ReduceExpr) GetSpan() Span { return e.Span }

type Binding struct {
	Span Span
	Name string
	Init Expr
}

type Block struct {
	Span     Span
	Bindings []Binding
	Result   Expr
}

func (*Block) exprNode()       {}
func (e *Block) GetSpan() Span { return e.Span }

// LoopExpr is an ordered fold (`for`) or scan (`scan`):
//
//	for p of s with x = init             # compile-time unroll over axis tuple
//	for l with x = init                  # runtime fold over existing index `l`
//	for i to 10 with x = x0  # runtime fold over fresh bounded index `i`
//	scan l [to N] with x = init          # runtime scan over index `l` (stacked `[l ...]`)
type LoopExpr struct {
	Span      Span
	Kind      string // "for" or "scan"
	Mode      string // "of" (axis tuple) or "index" (index loop)
	Reverse   bool
	Exclusive bool
	AxisVar   string
	Pack      DimArg // when Mode == "of"
	Bound     Expr   // optional `to <int>` when Mode == "index"
	Binds     []Binding
	Body      []Stmt
}

func (*LoopExpr) exprNode()       {}
func (e *LoopExpr) GetSpan() Span { return e.Span }
