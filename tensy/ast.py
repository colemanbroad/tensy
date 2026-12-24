"""AST nodes for Tensy with exact source spans."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union


@dataclass(frozen=True)
class Span:
    line: int       # 1-based start line
    col: int        # 0-based start column
    end_line: int   # 1-based end line
    end_col: int    # 0-based end column (exclusive)


# ---- Axis specs & types ----

@dataclass
class AxisItem:
    span: Span
    kind: str  # "ident", "tuple", "ellipsis", "number"
    name: Optional[str] = None
    domain: Optional[Expr] = None
    items: List[AxisItem] = field(default_factory=list)


@dataclass
class AxisSpec:
    span: Span
    # Outer -> inner groups separated by `;`. Usually length 1 for rectangular tensors.
    groups: List[List[AxisItem]]

    @property
    def has_ellipsis(self) -> bool:
        return any(item.kind == "ellipsis" for g in self.groups for item in g)

    @property
    def flat_items(self) -> List[AxisItem]:
        return [item for g in self.groups for item in g]


@dataclass
class TypeExpr:
    span: Span
    shape: Optional[AxisSpec]          # None for scalar / bare type name
    elem: Union[str, List[TypeExpr]]   # "float" / "BlockW" or tuple of elem types


@dataclass
class Param:
    span: Span
    name: str
    shape: Optional[AxisSpec] = None   # from `x[i ...]` or `x : [i ...]float`
    type_expr: Optional[TypeExpr] = None
    is_fn_param: bool = False
    fn_params: List[Param] = field(default_factory=list)
    is_length: bool = False  # scalar argument used as an index length


# ---- Statements ----

@dataclass
class Stmt:
    span: Span


@dataclass
class TypeDecl(Stmt):
    names: List[str]
    type_expr: TypeExpr


@dataclass
class TypeDef(Stmt):
    name: str
    fields: List[TypeDecl]
    base: Optional[str] = None


@dataclass
class DomainDecl(Stmt):
    names: List[str]
    domain: Optional[Expr]
    size_expr: Optional[Expr] = None
    numeric_type: Optional[str] = None
    extent_type: Optional[TypeExpr] = None  # t : [b]Time


@dataclass
class AliasDef(Stmt):
    name: str
    target: Union[TypeExpr, Expr]


@dataclass
class AssertStmt(Stmt):
    expr: Expr


@dataclass
class LogStmt(Stmt):
    name: str
    value: Optional[Expr]      # None for shorthand `log x`
    cond: Optional[Expr]       # Optional `if cond` filter


@dataclass
class AssignStmt(Stmt):
    target: Expr               # Name, IndexExpr, TupleExpr
    value: Expr


@dataclass
class FuncDef(Stmt):
    name: str
    params: List[Param]
    return_type: Optional[TypeExpr]
    body: List[Stmt]           # statements ending with ExprStmt (or AssignStmt)
    callees: List[str] = field(default_factory=list, repr=False, compare=False)
    forward_reads: bool = field(default=False, repr=False, compare=False)


@dataclass
class ExprStmt(Stmt):
    expr: Expr


@dataclass
class Program:
    path: str
    stmts: List[Stmt]
    lines: List[str]
    # Source occurrences survive lowering, including local coordinate aliases.
    axis_reads: dict = field(default_factory=dict)
    identifiers: list = field(default_factory=list, repr=False)
    field_labels: dict = field(default_factory=dict, repr=False)


# ---- Expressions ----

@dataclass
class Expr:
    span: Span


@dataclass
class Typed(Expr):
    ty: TypeExpr
    value: Union[Expr, List[str]]
    storage: str = ""


@dataclass
class Comprehension(Expr):
    axes: tuple
    names: tuple
    body: Expr
    packs: tuple = ()


@dataclass
class Num(Expr):
    text: str


@dataclass
class Name(Expr):
    id: str


@dataclass
class Coordinate(Name):
    """A coordinate bound by a comprehension or a reduction."""


@dataclass
class Unary(Expr):
    op: str
    operand: Expr


@dataclass
class Binary(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class Contract(Expr):
    axes: List[str]            # ["d"] for `*d`, ["h", "c"] for `*{h c}`
    left: Expr
    right: Expr


@dataclass
class IfExpr(Expr):
    then_expr: Expr
    cond: Expr
    else_expr: Expr


@dataclass
class SizeExpr(Expr):
    expr: Expr


@dataclass
class TupleExpr(Expr):
    items: List[Expr]


@dataclass
class DimArg:
    span: Span
    kind: str                  # "ident", "tuple", "star", or "pack_of"
    name: Optional[str] = None
    items: List[DimArg] = field(default_factory=list)

    def expand(self) -> List[str]:
        if self.kind in ("ident", "star"):
            return [self.name] if self.name else []
        return [axis for item in self.items for axis in item.expand()]

    def display(self) -> str:
        if self.kind in ("ident", "star"):
            return self.name or ""
        if self.kind == "pack_of" and len(self.items) == 1:
            return f"{self.name} of {self.items[0].display()}"
        return "(" + " ".join(i.display() for i in self.items) + ")"


@dataclass
class DimBind(Expr):
    callee: Expr
    in_dims: List[DimArg]
    out_dims: Optional[List[DimArg]]  # None if no `->`
    named_dims: List[Tuple[str, DimArg]] = field(default_factory=list)


@dataclass
class AxisOpItem:
    span: Span
    target: DimArg
    source: DimArg
    mode: str = "rename"       # "rename", "ravel", "unravel", "group"


@dataclass
class AxisOp(Expr):
    tensor: Expr
    ops: List[AxisOpItem]
    constraint: Optional[Expr] = None


@dataclass
class IndexItem:
    span: Span
    target: Optional[DimArg]   # None for bare expr/predicate (`a in Tok`, `b < 10`)
    expr: Expr


@dataclass
class IndexExpr(Expr):
    tensor: Expr
    items: List[IndexItem]


@dataclass
class MemberExpr(Expr):
    obj: Expr
    attr: str


@dataclass
class CallExpr(Expr):
    callee: Expr
    args: List[Expr]


@dataclass
class StructLit(Expr):
    type_name: str
    fields: List[Tuple[str, Expr]]


@dataclass
class Broadcast(Expr):
    """Internal named broadcast, with the requested axes leading the result."""
    axes: Tuple[str, ...]
    body: Expr
    packs: tuple = ()


@dataclass
class ReduceExpr(Expr):
    op: str
    dims: List[DimArg]
    body: Expr


@dataclass
class Binding:
    span: Span
    name: str
    init: Expr


@dataclass
class Block(Expr):
    bindings: List[Binding]
    result: Expr


@dataclass
class LoopExpr(Expr):
    kind: str                  # "for" or "scan"
    mode: str                  # "of" (axis tuple) or "index" (index loop)
    axis_var: str
    pack: Optional[DimArg]     # when mode == "of"
    bound: Optional[Expr]      # optional `to <int>` when mode == "index"
    binds: List[Binding]
    body: List[Stmt]
    reverse: bool = False
    exclusive: bool = False
