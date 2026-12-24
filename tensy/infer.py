"""Shape/dim inference and static checker for Tensy."""

from __future__ import annotations

from copy import deepcopy
from functools import cached_property
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

from . import ast as A
from .extents import ExtentScope
from .parser import ParseError, parse

BUILTIN_SCALAR_FNS = {
    "exp", "log", "sqrt", "sin", "cos", "tan", "tanh", "abs", "erf",
    "floor", "ceil", "round", "sign", "stopgrad",
}
BUILTIN_REDUCE_FNS = {"sum", "prod", "mean", "max", "min", "lse", "var"}
PRIMITIVE_TYPES = {
    "float",
    "int", "bool",
}


@dataclass(frozen=True)
class Shape:
    axes: Tuple[str, ...]
    elem: str = "float"
    sub_shapes: Optional[Tuple[Shape, ...]] = None
    has_ellipsis: bool = False

    # Substitutions belong to this value, never to the shared declaration.
    field_renames: Tuple[Tuple[str, str], ...] = ()

    def as_field(self, renames, types):
        if not renames:
            return self
        names = dict(renames)
        target = _ix_target(self.elem)
        return replace(self, axes=tuple(names.get(a, a) for a in self.axes),
                       elem=f"&{names[target]}" if target in names else self.elem,
                       field_renames=renames if self.elem in types else ())

    def map_axes(self, transform) -> Shape:
        """Change the axes of each result while preserving its element and field bindings."""
        if self.sub_shapes is None:
            return replace(self, axes=transform(self.axes))
        parts = tuple(s.map_axes(transform) for s in self.sub_shapes)
        return Shape((), "(" + ", ".join(s.format() for s in parts) + ")",
                     sub_shapes=parts, has_ellipsis=self.has_ellipsis)

    def tuple_parts(self) -> Tuple[Shape, ...]:
        if self.sub_shapes is not None:
            return self.sub_shapes
        if self.elem.startswith("("):
            return tuple(Shape(self.axes, elem) for elem in self.elem[1:-1].split(", "))
        return ()

    def has_anonymous(self) -> bool:
        return any(a.startswith("$") for a in self.axes) or any(
            sh.has_anonymous() for sh in self.sub_shapes or ())

    def format(self) -> str:
        if self.sub_shapes is not None:
            return "(" + ", ".join(s.format() for s in self.sub_shapes) + ")"
        ax_list = ["_" if a.startswith("$") else a for a in self.axes] + (["..."] if self.has_ellipsis else [])
        if not ax_list:
            return self.elem
        return "[" + " ".join(ax_list) + "]" + self.elem


@dataclass(frozen=True)
class Diag:
    path: str
    line: int
    col: int
    end_col: int
    severity: str       # "error", "warning", "note"
    message: str


@dataclass
class FuncInfo:
    path: str
    node: A.FuncDef
    in_dims: List[str]                  # ordered local dim params (first appearance)
    param_shapes: List[Tuple[Tuple[str, ...], bool, str]]  # (axes, has_ellipsis, elem)
    pack_dims: Set[str] = field(default_factory=set)
    param_domains: Dict[str, str] = field(default_factory=dict)
    return_shape: Optional[Shape] = None
    local_shapes: Dict[str, Shape] = field(default_factory=dict)
    extent_axes: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    index_bindings: Dict[str, A.IndexExpr] = field(default_factory=dict)
    slice_names: Dict[int, Dict[str, str]] = field(default_factory=dict)
    result_names: Dict[str, str] = field(default_factory=dict)
    dependent_data: bool = False
    # (removed, retained) pairs. "..." stands for caller broadcast axes.
    reductions: Set[Tuple[str, str]] = field(default_factory=set)
    scan_axes: Dict[A.Span, Tuple[str, ...]] = field(default_factory=dict)
    resized_from: Dict[str, Set[str]] = field(default_factory=dict)


@dataclass
class ReductionCall:
    caller: Optional[FuncInfo]
    callee: FuncInfo
    mapping: Dict[str, List[str]]
    parents: Dict[str, Tuple[str, ...]]
    path: str
    expr: A.CallExpr

    def mapped(self) -> Iterator[Tuple[str, str]]:
        # A recursive call can add pairs to its own function during propagation.
        for removed, kept in tuple(self.callee.reductions):
            for parent in self.mapping.get(removed, ()):
                for child in self.mapping.get(kept, ()):
                    yield parent, child


@dataclass
class TypeInfo:
    path: str
    node: A.TypeDef
    fields: Dict[str, Shape]            # field_name -> Shape


@dataclass
class FuncAlias:
    path: str
    node: A.AssignStmt
    name: str
    target_fn: str
    in_dims: List[A.DimArg]
    out_dims: Optional[List[A.DimArg]]
    named_dims: List[Tuple[str, A.DimArg]] = field(default_factory=list)


@dataclass
class ExtentBinding:
    scope: Optional[A.Span]
    site: A.Span
    parents: Tuple[str, ...]
    source: Optional[str] = None
    selection: Optional[A.IndexExpr] = None
    index_domain: Optional[str] = None
    numeric_type: Optional[str] = None
    inferred: bool = False


@dataclass
class Analysis:
    programs: List[A.Program]
    diags: List[Diag]
    funcs: Dict[str, FuncInfo]
    func_aliases: Dict[str, FuncAlias]
    types: Dict[str, TypeInfo]
    domains: Dict[str, str]             # index_name -> domain_name
    domains_by_file: Dict[str, Dict[str, str]]  # path -> index_name -> domain_name
    globals_: Dict[str, Shape]          # merged top-level tensor/constant shapes (convenience)
    globals_by_file: Dict[str, Dict[str, Shape]]  # path -> top-level tensor/constant shapes
    defs_by_file: Dict[str, Dict[str, Tuple[A.Stmt, str]]]  # path -> name -> (stmt, kind)
    expr_shapes: Dict[int, Shape]       # id(expr) -> inferred Shape
    step_axes: Dict[int, Tuple[str, ...]] = field(default_factory=dict)
    vector_shapes: Dict[int, Shape] = field(default_factory=dict)
    numeric: Dict[str, str] = field(default_factory=dict)
    domain_sizes_by_file: Dict[str, Dict[str, int]] = field(default_factory=dict)
    extent_defs: Dict[Tuple[str, str], List[ExtentBinding]] = field(default_factory=dict)
    implicit_calls: Dict[Tuple[str, A.Span], Dict[str, str]] = field(default_factory=dict)
    slice_origins: Dict[Tuple[str, str], A.Expr] = field(default_factory=dict)

    sources: Dict[str, str] = field(default_factory=dict, repr=False)

    def vector_shape(self, expr):
        """Shape across all iterations, used to lower a vectorized body."""
        return self.vector_shapes.get(id(expr)) or self.expr_shapes.get(id(expr))

    def specialize(self, name: str, dependencies: Dict[str, Tuple[str, ...]]) -> Analysis:
        """Recheck one entry with concrete input dependencies, keeping helpers generic."""
        info = self.funcs[name]
        check = Checker(self.programs, [])
        check.funcs = self.funcs.copy()
        check.types = self.types
        check.func_aliases = self.func_aliases
        check.domains_by_file = self.domains_by_file
        check.domain_sizes_by_file = self.domain_sizes_by_file
        check.globals_by_file = self.globals_by_file
        check._file_parents[info.path] = {
            axis: b.parents for (path, axis), bindings in self.extent_defs.items()
            if path == info.path for b in bindings if b.scope is None
        }
        check._file_parents[info.path].update(dependencies)
        # Inference may insert broadcasts. Only the new entry owns these edits.
        check._register_func(info.path, deepcopy(info.node))
        check._check_func(check.funcs[name], True)
        check._check_reduction_calls()
        return replace(self, funcs=check.funcs, diags=check.diags,
                       expr_shapes=self.expr_shapes | check.expr_shapes | check._local,
                       vector_shapes=self.vector_shapes | {k: check.expr_shapes[k] for k in check._local},
                       step_axes=self.step_axes | check.step_axes,
                       implicit_calls=self.implicit_calls | check.implicit_calls)

    @cached_property
    def symbols(self):
        """Build editor data only when this checked snapshot is queried."""
        from .semantic import SymbolIndex
        return SymbolIndex(self)


def _dedup(seq: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return tuple(out)


def _ix_target(elem: str) -> Optional[str]:
    if elem.startswith("&") and len(elem) > 1:
        return elem[1:]
    return None


def _collect_inline_domains(spec: Optional[A.AxisSpec]) -> Dict[str, str]:
    if spec is None:
        return {}
    out: Dict[str, str] = {}
    for it in spec.flat_items:
        if it.kind == "ident" and it.name and isinstance(it.domain, A.Name):
            out[it.name] = it.domain.id
    return out


def _collect_pack_dims(spec: Optional[A.AxisSpec]) -> Set[str]:
    if spec is None:
        return set()
    out: Set[str] = set()
    for it in spec.flat_items:
        if it.kind == "tuple" and len(it.items) == 1 and it.items[0].kind == "ident" and it.items[0].name:
            out.add(it.items[0].name)
    return out


_expand_dim_arg = A.DimArg.expand


def _eval_const_domain_size(expr: A.Expr) -> Optional[int]:
    if isinstance(expr, A.Num):
        try:
            return int(expr.text)
        except ValueError:
            return None
    return None


def _expand_axis_items(spec: Optional[A.AxisSpec]) -> Tuple[Tuple[str, ...], bool]:
    if spec is None:
        return (), False
    axes: List[str] = []
    has_ellipsis = False
    for item in spec.flat_items:
        if item.kind == "ellipsis":
            has_ellipsis = True
        elif item.kind in ("ident", "number") and item.name:
            axes.append(item.name)
        elif item.kind == "tuple":
            for sub in item.items:
                if sub.name:
                    axes.append(sub.name)
    return _dedup(axes), has_ellipsis


def _elem_str(ty: A.TypeExpr) -> str:
    if isinstance(ty.elem, str):
        return ty.elem
    return "(" + ", ".join(_elem_str(sub) for sub in ty.elem) + ")"


def _type_to_shape(ty: A.TypeExpr) -> Tuple[Shape, bool]:
    if ty.shape is None and isinstance(ty.elem, list):
        subs: List[Shape] = []
        any_ell = False
        for sub_ty in ty.elem:
            sh, ell = _type_to_shape(sub_ty)
            subs.append(sh)
            any_ell = any_ell or ell
        return Shape((), "(" + ", ".join(s.format() for s in subs) + ")", sub_shapes=tuple(subs), has_ellipsis=any_ell), any_ell
    axes, has_ell = _expand_axis_items(ty.shape)
    return Shape(axes, _elem_str(ty), has_ellipsis=has_ell), has_ell


def _lhs_names(expr: A.Expr) -> List[str]:
    if isinstance(expr, A.TupleExpr):
        out: List[str] = []
        for it in expr.items:
            out.extend(_lhs_names(it))
        return out
    n = _lhs_name(expr)
    return [n] if n else []


def _lhs_name(expr: A.Expr) -> Optional[str]:
    if isinstance(expr, A.Name):
        return expr.id
    if isinstance(expr, A.IndexExpr):
        return _lhs_name(expr.tensor)
    return None


def _lhs_axes(expr: A.Expr) -> Tuple[str, ...]:
    if isinstance(expr, A.IndexExpr):
        axes: List[str] = []
        for item in expr.items:
            if item.target is not None:
                axes.extend(_expand_dim_arg(item.target))
            elif isinstance(item.expr, A.Name):
                axes.append(item.expr.id)
        return _dedup(axes)
    return ()


class Checker:
    def __init__(self, programs: List[A.Program], parse_diags: List[Diag]):
        self.programs = programs
        self.diags: List[Diag] = list(parse_diags)
        self.funcs: Dict[str, FuncInfo] = {}
        self.func_aliases: Dict[str, FuncAlias] = {}
        self.types: Dict[str, TypeInfo] = {}
        self.numeric = {s.name: s.base for p in programs for s in p.stmts
                        if isinstance(s, A.TypeDef) and s.base}
        self.domains: Dict[str, str] = {}
        self.domains_by_file: Dict[str, Dict[str, str]] = {}
        self.domain_sizes_by_file: Dict[str, Dict[str, int]] = {}
        self.globals_: Dict[str, Shape] = {}
        self.globals_by_file: Dict[str, Dict[str, Shape]] = {}
        self.defs_by_file: Dict[str, Dict[str, Tuple[A.Stmt, str]]] = {}
        self.expr_shapes: Dict[int, Shape] = {}
        self._cur_local_dims: Set[str] = set()
        self._cur_local_sizes: Dict[str, int] = {}
        self._cur_local_vars: Set[str] = set()
        self._extents = ExtentScope([])
        self._parents: Dict[str, Tuple[str, ...]] = {}
        self.extent_defs: Dict[Tuple[str, str], List[ExtentBinding]] = {}
        self._file_parents: Dict[str, Dict[str, Tuple[str, ...]]] = {}
        self._bound = frozenset()
        self._local = {}
        self._steps = ()
        self.step_axes = {}
        self._dependent_data = False
        self._current_func: Optional[FuncInfo] = None
        self._reduction_calls: List[ReductionCall] = []
        self.implicit_calls = {}
        self.slice_origins = {}

    def error(self, path: str, span: A.Span, msg: str) -> None:
        self.diags.append(Diag(path, span.line, span.col, span.end_col, "error", msg))

    def warning(self, path: str, span: A.Span, msg: str) -> None:
        self.diags.append(Diag(path, span.line, span.col, span.end_col, "warning", msg))

    def run(self) -> Analysis:
        # Pass 1: register domains, member sets, structs, function signatures, aliases, and top-level decls/constants.
        for prog in self.programs:
            self.defs_by_file[prog.path] = {}
            self.domains_by_file[prog.path] = {}
            self.domain_sizes_by_file[prog.path] = {}
            self.globals_by_file[prog.path] = {}
            self._collect_top(prog)
        for prog in self.programs:
            self._validate_types(prog.path, prog.stmts)
            self._register_named_func_aliases(prog)
        for prog in self.programs:
            self._collect_top_constants(prog)

        for prog in self.programs:
            self._parents = {}
            self._extents = ExtentScope(prog.stmts)
            self._declare_extents(prog.stmts, self.globals_by_file[prog.path], prog.path, True)
            self._file_parents[prog.path] = self._parents

        # Pass 2: infer function bodies (2 passes so forward-referenced helpers resolve).
        for _ in range(2):
            for info in self.funcs.values():
                self._check_func(info, emit_errors=False)
        for alias in self.func_aliases.values():
            self._validate_func_alias(alias)
        for info in self.funcs.values():
            self._check_func(info, emit_errors=True)

        # Pass 3: infer remaining top-level assignments & expressions.
        for prog in self.programs:
            self._check_top_stmts(prog)
        self._check_reduction_calls()

        # Dependency checks need the full axes through the last pass. Publish
        # the local view and retain only the differences for vectorized lowering.
        vectors = {key: self.expr_shapes[key] for key in self._local}
        self.expr_shapes.update(self._local)
        return Analysis(
            vector_shapes=vectors,
            step_axes=self.step_axes,
            programs=self.programs,
            diags=self.diags,
            funcs=self.funcs,
            func_aliases=self.func_aliases,
            types=self.types,
            domains=self.domains,
            domains_by_file=self.domains_by_file,
            globals_=self.globals_,
            globals_by_file=self.globals_by_file,
            defs_by_file=self.defs_by_file,
            expr_shapes=self.expr_shapes,
            numeric=self.numeric,
            domain_sizes_by_file=self.domain_sizes_by_file,
            extent_defs=self.extent_defs,
            implicit_calls=self.implicit_calls,
            slice_origins=self.slice_origins,
        )

    def _validate_types(self, path, stmts):
        def check(ty):
            if ty is None:
                return
            if isinstance(ty.elem, list):
                for item in ty.elem:
                    check(item)
            elif (not ty.elem.startswith("&") and ty.elem not in PRIMITIVE_TYPES
                  and ty.elem not in self.types and ty.elem not in self.numeric):
                self.error(path, ty.span, f"unknown type '{ty.elem}'")

        for stmt in stmts:
            if isinstance(stmt, A.TypeDef):
                for field in stmt.fields:
                    check(field.type_expr)
            elif isinstance(stmt, A.TypeDecl):
                check(stmt.type_expr)
            elif isinstance(stmt, A.FuncDef):
                for param in stmt.params:
                    check(param.type_expr)
                check(stmt.return_type)
                self._validate_types(path, stmt.body)

    def _collect_top(self, prog: A.Program) -> None:
        fdefs = self.defs_by_file[prog.path]
        for stmt in prog.stmts:
            if isinstance(stmt, A.DomainDecl):
                dom_name = stmt.domain.id if isinstance(stmt.domain, A.Name) else ""
                for name in stmt.names:
                    if dom_name:
                        self.domains[name] = dom_name
                    if dom_name or name not in self.domains_by_file[prog.path]:
                        self.domains_by_file[prog.path][name] = dom_name
                        fdefs[name] = (stmt, "index")
                    if stmt.size_expr is not None:
                        sz = _eval_const_domain_size(stmt.size_expr)
                        if sz is not None and sz >= 0:
                            self.domain_sizes_by_file[prog.path][name] = sz
            elif isinstance(stmt, A.TypeDef):
                if stmt.base:
                    fdefs[stmt.name] = (stmt, "type")
                    continue
                fields: Dict[str, Shape] = {}
                for decl in stmt.fields:
                    sh, _ = _type_to_shape(decl.type_expr)
                    for fname in decl.names:
                        fields[fname] = sh
                self.types[stmt.name] = TypeInfo(prog.path, stmt, fields)
                fdefs[stmt.name] = (stmt, "type")
            elif isinstance(stmt, A.TypeDecl):
                sh, _ = _type_to_shape(stmt.type_expr)
                for name in stmt.names:
                    self.globals_[name] = sh
                    self.globals_by_file[prog.path][name] = sh
                    fdefs[name] = (stmt, "var")
            elif isinstance(stmt, A.AliasDef):
                fdefs[stmt.name] = (stmt, "alias")
            elif isinstance(stmt, A.AssignStmt):
                name = _lhs_name(stmt.target)
                if name:
                    if isinstance(stmt.target, A.Name) and isinstance(stmt.value, A.DimBind) and isinstance(stmt.value.callee, A.Name):
                        self.func_aliases[name] = FuncAlias(
                            path=prog.path,
                            node=stmt,
                            name=name,
                            target_fn=stmt.value.callee.id,
                            in_dims=stmt.value.in_dims,
                            out_dims=stmt.value.out_dims,
                            named_dims=list(stmt.value.named_dims),
                        )
                        fdefs[name] = (stmt, "func_alias")
                    else:
                        fdefs[name] = (stmt, "var")
            elif isinstance(stmt, A.FuncDef):
                self._register_func(prog.path, stmt)
                fdefs[stmt.name] = (stmt, "func")

    def _register_named_func_aliases(self, prog: A.Program) -> None:
        """Promote `upd = up{c=d e=d}` (parsed as AxisOp when no `(` or `->`) to FuncAlias when RHS is a function."""
        fdefs = self.defs_by_file[prog.path]
        changed = True
        while changed:
            changed = False
            for stmt in prog.stmts:
                if not (isinstance(stmt, A.AssignStmt) and isinstance(stmt.target, A.Name)):
                    continue
                name = stmt.target.id
                if name in self.func_aliases:
                    continue
                val = stmt.value
                if (
                    isinstance(val, A.AxisOp)
                    and isinstance(val.tensor, A.Name)
                    and val.constraint is None
                    and (val.tensor.id in self.funcs or val.tensor.id in self.func_aliases)
                    and all(op.target.kind == "ident" and op.mode in ("rename", "group") for op in val.ops)
                ):
                    self.func_aliases[name] = FuncAlias(
                        path=prog.path,
                        node=stmt,
                        name=name,
                        target_fn=val.tensor.id,
                        in_dims=[],
                        out_dims=None,
                        named_dims=[(op.target.name or "", op.source) for op in val.ops],
                    )
                    fdefs[name] = (stmt, "func_alias")
                    changed = True

    def _collect_top_constants(self, prog: A.Program) -> None:
        fglobals = self.globals_by_file[prog.path]
        for stmt in prog.stmts:
            if isinstance(stmt, A.AssignStmt) and not isinstance(stmt.value, A.DimBind):
                name = _lhs_name(stmt.target)
                if name and name in self.func_aliases:
                    continue
                if name and name not in fglobals:
                    sh = self._infer_expr(stmt.value, fglobals, prog.path, emit_errors=False)
                    if sh is not None:
                        lhs_ax = _lhs_axes(stmt.target)
                        axes = _dedup(lhs_ax + sh.axes) if lhs_ax else sh.axes
                        fglobals[name] = Shape(axes, sh.elem)
                        self.globals_[name] = fglobals[name]

    def _eval_int_lit(self, expr: A.Expr) -> Optional[int]:
        if isinstance(expr, A.Num) and expr.text.isdigit():
            return int(expr.text)
        if isinstance(expr, A.Unary) and expr.op == "-" and isinstance(expr.operand, A.Num) and expr.operand.text.isdigit():
            return -int(expr.operand.text)
        return None

    def _domain_of(self, ax: str, path: str) -> str:
        if ax.startswith("$"):
            ax = ax[1:].split("@")[0]
        loc = getattr(self, "_cur_local_domains", {})
        if ax in loc and loc[ax]:
            return loc[ax]
        fdoms = self.domains_by_file.get(path, {})
        if ax in fdoms and fdoms[ax]:
            return fdoms[ax]
        return ""

    def _elem_domain(self, elem: str, path: str) -> str:
        ix_ax = _ix_target(elem)
        if ix_ax is not None:
            return self._domain_of(ix_ax, path)
        if elem and elem[:1].isupper() and elem not in PRIMITIVE_TYPES and elem not in self.types:
            return elem
        return ""

    def _size_of_axis(self, axis: str, path: str) -> Optional[int]:
        if axis in self._cur_local_sizes:
            return self._cur_local_sizes[axis]
        fsizes = self.domain_sizes_by_file.get(path, {})
        return fsizes.get(axis)

    def _resolve_func_alias(
        self, name: str
    ) -> Optional[Tuple[FuncInfo, List[A.DimArg], List[Tuple[str, A.DimArg]], Optional[List[A.DimArg]]]]:
        seen: Set[str] = set()
        cur = name
        chain: List[FuncAlias] = []
        while cur in self.func_aliases and cur not in seen:
            seen.add(cur)
            al = self.func_aliases[cur]
            chain.append(al)
            cur = al.target_fn
        if not chain or cur not in self.funcs:
            return None
        in_dims: List[A.DimArg] = []
        named_dims: List[Tuple[str, A.DimArg]] = []
        out_dims: Optional[List[A.DimArg]] = None
        for al in reversed(chain):
            if al.in_dims:
                in_dims = list(al.in_dims)
            named_dims.extend(al.named_dims)
            if al.out_dims is not None:
                out_dims = al.out_dims
        return self.funcs[cur], in_dims, named_dims, out_dims

    def _validate_func_alias(self, alias: FuncAlias) -> None:
        resolved = self._resolve_func_alias(alias.name)
        if resolved is None:
            self.error(alias.path, alias.node.span, f"alias '{alias.name}' targets unknown function '{alias.target_fn}'")
            return
        finfo, in_dims, named_dims, out_dims = resolved
        if in_dims and len(in_dims) != len(finfo.in_dims) and not named_dims:
            self.error(
                alias.path,
                alias.node.span,
                f"alias '{alias.name}': '{finfo.node.name}' expects {len(finfo.in_dims)} index arg(s) "
                f"({' '.join(finfo.in_dims)}), got {len(in_dims)}",
            )
        for slot, _ in named_dims:
            if slot not in finfo.in_dims:
                self.error(
                    alias.path,
                    alias.node.span,
                    f"alias '{alias.name}': '{finfo.node.name}' has no index slot '{slot}' (available: {' '.join(finfo.in_dims)})",
                )
        if out_dims is not None and finfo.return_shape is not None:
            if len(out_dims) > len(finfo.return_shape.axes):
                self.error(
                    alias.path,
                    alias.node.span,
                    f"alias '{alias.name}': '{finfo.node.name}' returns {len(finfo.return_shape.axes)} index/indices "
                    f"({' '.join(finfo.return_shape.axes)}), got {len(out_dims)} after '->'",
                )

    def _register_func(self, path: str, stmt: A.FuncDef) -> None:
        in_dims: List[str] = []
        seen: Set[str] = set()
        pack_dims: Set[str] = set()
        param_domains: Dict[str, str] = {}
        param_shapes: List[Tuple[Tuple[str, ...], bool, str]] = []
        for p in stmt.params:
            if p.type_expr is not None:
                sh, has_ell = _type_to_shape(p.type_expr)
                axes, elem = sh.axes, sh.elem
                pack_dims.update(_collect_pack_dims(p.type_expr.shape))
                param_domains.update(_collect_inline_domains(p.type_expr.shape))
            else:
                axes, has_ell = _expand_axis_items(p.shape)
                elem = "float"
                pack_dims.update(_collect_pack_dims(p.shape))
                param_domains.update(_collect_inline_domains(p.shape))
            param_shapes.append((axes, has_ell, elem))
            for a in axes:
                if a not in seen:
                    seen.add(a)
                    in_dims.append(a)
        ret_shape: Optional[Shape] = None
        if stmt.return_type is not None:
            ret_shape, _ = _type_to_shape(stmt.return_type)
        self.funcs[stmt.name] = FuncInfo(
            path=path,
            node=stmt,
            in_dims=in_dims,
            param_shapes=param_shapes,
            pack_dims=pack_dims,
            param_domains=param_domains,
            return_shape=ret_shape,
        )

    def _check_func(self, info: FuncInfo, emit_errors: bool) -> None:
        self._current_func = info
        env: Dict[str, Shape] = {}
        for p, (axes, has_ell, elem) in zip(info.node.params, info.param_shapes):
            if p.is_fn_param:
                env[p.name] = Shape((), "__fn_param")
            else:
                env[p.name] = Shape(axes, elem, has_ellipsis=has_ell)
        local_dims: Set[str] = set(info.in_dims)
        for _axes, _has_ell, elem in info.param_shapes:
            ix_ax = _ix_target(elem)
            if ix_ax is not None:
                local_dims.add(ix_ax)
        local_domains: Dict[str, str] = dict(info.param_domains)
        local_sizes: Dict[str, int] = {}
        if info.node.return_type is not None:
            rsh, _ = _type_to_shape(info.node.return_type)
            local_dims.update(rsh.axes)
        for stmt in info.node.body:
            if isinstance(stmt, A.DomainDecl):
                dom_name = stmt.domain.id if isinstance(stmt.domain, A.Name) else ""
                lit = _eval_const_domain_size(stmt.size_expr) if stmt.size_expr is not None else None
                for ax in stmt.names:
                    local_dims.add(ax)
                    if dom_name:
                        local_domains[ax] = dom_name
                    if lit is not None:
                        local_sizes[ax] = lit
        self._cur_local_dims = local_dims
        self._cur_local_domains = local_domains
        self._cur_pack_dims = set(info.pack_dims)
        self._cur_local_sizes = local_sizes
        self._cur_local_vars = {
            n for s in info.node.body
            if isinstance(s, A.AssignStmt)
            for n in _lhs_names(s.target)
        }
        self._cur_nested_locals: Dict[str, Shape] = {}

        # Fixed-point pass over body statements (handles recurrences like xp/xl, pp/p).
        last_shape: Optional[Shape] = None
        for pass_idx in range(3):
            report = emit_errors and (pass_idx == 2)
            info.index_bindings.clear()
            info.slice_names.clear()
            info.scan_axes.clear()
            self._extents = self._extent_scope(info.node.body, info.path, report)
            self._parents = dict(self._file_parents[info.path])
            self._dependent_data = False
            self._declare_extents(info.node.body, env, info.path, report, info.node.span)
            for p in info.node.params:
                self._check_parents(env[p.name], info.path, p.span, report)
            last_shape = None
            for stmt in info.node.body:
                if isinstance(stmt, A.AssignStmt):
                    if self._bind_index_value(stmt, env, info, report):
                        continue
                    val_sh = self._infer_expr(stmt.value, env, info.path, report)
                    for binding in _lhs_names(stmt.target):
                        self._extents.versions[binding] = stmt.span.line
                    if isinstance(stmt.target, A.TupleExpr) and val_sh and (parts := val_sh.tuple_parts()):
                        if report and len(parts) != len(stmt.target.items):
                            self.error(info.path, stmt.span, "tuple assignment arity mismatch")
                        for t_item, sub_sh in zip(stmt.target.items, parts):
                            nm = _lhs_name(t_item)
                            if nm:
                                env[nm] = sub_sh
                        continue
                    name = _lhs_name(stmt.target)
                    lhs_ax = _lhs_axes(stmt.target)
                    if name and val_sh is not None:
                        axes = _dedup(lhs_ax + val_sh.axes) if lhs_ax else val_sh.axes
                        env[name] = replace(val_sh, axes=axes)
                        self._cur_local_dims.update(axes)
                    elif name and lhs_ax and name not in env:
                        env[name] = Shape(lhs_ax, "float")
                elif isinstance(stmt, A.TypeDecl):
                    sh, _ = _type_to_shape(stmt.type_expr)
                    for name in stmt.names:
                        env[name] = sh
                elif isinstance(stmt, A.AssertStmt):
                    self._infer_expr(stmt.expr, env, info.path, report)
                elif isinstance(stmt, A.LogStmt):
                    if stmt.value is not None:
                        lsh = self._infer_expr(stmt.value, env, info.path, report)
                        if lsh is not None and stmt.name not in env:
                            env[stmt.name] = lsh
                    else:
                        self._infer_expr(A.Name(stmt.span, stmt.name), env, info.path, report)
                    if stmt.cond is not None:
                        self._infer_expr(stmt.cond, env, info.path, report)
                elif isinstance(stmt, A.ExprStmt):
                    last_shape = self._infer_expr(stmt.expr, env, info.path, report)

        nested_locals = self._cur_nested_locals
        self._cur_local_dims = set()
        self._cur_local_domains = {}
        self._cur_pack_dims = set()
        self._cur_local_sizes = {}
        self._cur_local_vars = set()
        self._cur_nested_locals = {}
        info.local_shapes = {**nested_locals, **env}
        if info.node.return_type is not None:
            ret_sh, _ = _type_to_shape(info.node.return_type)
            if last_shape is not None and last_shape.has_ellipsis and not ret_sh.has_ellipsis and ret_sh.sub_shapes is None:
                ret_sh = Shape(ret_sh.axes, ret_sh.elem, has_ellipsis=True)
            if emit_errors and last_shape and ret_sh.elem in self.numeric and ret_sh.elem != last_shape.elem:
                self.error(info.path, info.node.span, f"expected {ret_sh.elem}, got {last_shape.elem}")
            if last_shape and last_shape.elem == ret_sh.elem and last_shape.field_renames:
                ret_sh = replace(ret_sh, field_renames=last_shape.field_renames)
            info.return_shape = ret_sh
        elif last_shape is not None:
            info.return_shape = last_shape

        info.result_names = {}
        if last_shape and last_shape.has_anonymous():
            # A declared result may introduce fresh names, never identify a
            # selected extent with an existing one or reorder named axes.
            target = info.return_shape
            used = set(info.in_dims) | self._extents.bounds | self._parents.keys()
            used.update(a for sh in env.values() for a in sh.axes)
            if (info.node.return_type and not last_shape.sub_shapes and not target.sub_shapes
                    and not target.has_ellipsis and len(target.axes) == len(last_shape.axes)
                    and len(set(target.axes)) == len(target.axes)
                    and all(b not in used if a.startswith("$") else a == b
                            for a, b in zip(last_shape.axes, target.axes))):
                info.result_names = {a: b for a, b in zip(last_shape.axes, target.axes) if a.startswith("$")}
            elif emit_errors:
                self.error(info.path, info.node.span, "anonymous slice axes need fresh names in the return type or an explicit rename")
        self._check_parents(info.return_shape, info.path, info.node.span, emit_errors)
        self._current_func = None
        # Only selected roots take part in packing. Other independent
        # dimensions stay dense unless they are parents of a packed axis.
        info.extent_axes = {a: ps for a, ps in self._parents.items()
                            if ps or a.startswith("$") or a in self._extents.selections}
        info.dependent_data = self._dependent_data
        info.resized_from = {
            axis: sources.intersection(info.in_dims)
            for axis, sources in self._extents.derived.items()
            if info.return_shape and axis in info.return_shape.axes
        }

    def _check_top_stmts(self, prog: A.Program) -> None:
        self._extents = self._extent_scope(prog.stmts, prog.path, True)
        self._extents.result = None
        self._parents = dict(self._file_parents[prog.path])
        env = dict(self.globals_by_file[prog.path])
        for stmt in prog.stmts:
            if isinstance(stmt, A.AssignStmt):
                if isinstance(stmt.value, A.DimBind):
                    continue
                name = _lhs_name(stmt.target)
                if name and name in self.func_aliases:
                    continue
                sh = self._infer_expr(stmt.value, env, prog.path, emit_errors=True)
                if name:
                    self._extents.versions[name] = stmt.span.line
                lhs_ax = _lhs_axes(stmt.target)
                if name and sh is not None:
                    axes = _dedup(lhs_ax + sh.axes) if lhs_ax else sh.axes
                    env[name] = Shape(axes, sh.elem)
                    self.globals_by_file[prog.path][name] = env[name]
                    self.globals_[name] = env[name]
            elif isinstance(stmt, A.AssertStmt):
                self._infer_expr(stmt.expr, env, prog.path, emit_errors=True)
            elif isinstance(stmt, A.LogStmt):
                if stmt.value is not None:
                    self._infer_expr(stmt.value, env, prog.path, emit_errors=True)
                else:
                    self._infer_expr(A.Name(stmt.span, stmt.name), env, prog.path, emit_errors=True)
                if stmt.cond is not None:
                    self._infer_expr(stmt.cond, env, prog.path, emit_errors=True)
            elif isinstance(stmt, A.ExprStmt):
                self._infer_expr(stmt.expr, env, prog.path, emit_errors=True)

    def _declare_extents(self, body: Sequence[A.Stmt], env: Dict[str, Shape], path: str,
                         report: bool, scope: Optional[A.Span] = None) -> None:
        """Collect parent sets before checking values, including forward declarations."""
        self._extents.location = scope
        declared = {}
        sites = {}
        bounds = []
        index_domains = {}
        numeric_types = {}
        for st in body:
            if isinstance(st, A.DomainDecl) and st.extent_type:
                names, ty = st.names, st.extent_type
                numeric_types.update(dict.fromkeys(names, st.numeric_type))
                index_domains.update(dict.fromkeys(names, st.domain.id if st.domain else ""))
                shape, _ = _type_to_shape(ty)
                for name in names:
                    if report and (shape.elem != "int" or shape.has_ellipsis or name in declared):
                        self.error(path, st.span, f"expected one concrete int extent type for '{name}'")
                    sites[name] = st.span
                    declared[name] = shape.axes
                    self._parents[name] = shape.axes
            elif isinstance(st, A.DomainDecl) and st.size_expr is not None:
                bounds.append((st.names, st.size_expr, st.span))
        for names, expr, site in bounds:
            sh = self._infer_expr(expr, env, path, report)
            for name in names:
                if self._extents.references.get(name):
                    sites.setdefault(name, site)
            if sh is None:
                continue
            coord = isinstance(expr, A.Name) and expr.id not in env and expr.id not in self.globals_by_file[path]
            if sh.elem != "int" or (coord and sh.axes):
                if report:
                    self.error(path, expr.span, "extent must be an int scalar or tensor of lengths, not a coordinate")
                continue
            for name in names:
                if report and name in self._parents and set(self._parents[name]) != set(sh.axes):
                    self.error(path, expr.span, f"bound for '{name}' disagrees with its declared extent shape")
                if sh.axes:
                    self._parents[name] = sh.axes
                    sites.setdefault(name, site)
        if not self._parents and not sites:
            return
        for st in body:
            if isinstance(st, A.TypeDecl):
                self._check_parents(_type_to_shape(st.type_expr)[0], path, st.span, report)
        if not report:
            return
        for name, span in sites.items():
            if name in self._parents:
                binding = ExtentBinding(scope, span, self._parents[name], index_domain=index_domains.get(name), numeric_type=numeric_types.get(name))
                self.extent_defs.setdefault((path, name), []).append(binding)
            if not self._check_cycle(name, path, span):
                self._check_parents(Shape(self._parents.get(name, ()), "int"), path, span, True)

    def _check_cycle(self, axis: str, path: str, span: A.Span) -> bool:
        cycle = self._extents.cycle(axis, self._parents)
        if cycle and axis not in self._extents.reported_cycles:
            self._extents.reported_cycles.update(cycle)
            self.error(path, span, "cyclic extent dependency " + " → ".join(cycle))
        return bool(cycle)

    def _check_parents(self, shape: Optional[Shape], path: str, span: A.Span, report: bool,
                       seen=frozenset()) -> None:
        if not shape:
            return
        if shape.sub_shapes:
            for sub in shape.sub_shapes:
                self._check_parents(sub, path, span, report)
            return
        if shape.elem in self.types:
            if shape.elem in seen:
                return
            for name, field in self.types[shape.elem].fields.items():
                field = field.as_field(shape.field_renames, self.types)
                for axis in field.axes:
                    if report and axis in shape.axes:
                        self.error(path, span, f"outer index '{axis}' overlaps field '{shape.elem}.{name}'")
                self._check_parents(replace(field, axes=shape.axes + field.axes), path, span, report, seen | {shape.elem})
            return
        if not self._parents:
            return
        target = _ix_target(shape.elem)
        for axis in shape.axes + ((target,) if target else ()):
            for parent in self._parents.get(axis, ()):
                if axis in shape.axes:
                    self._dependent_data = True
                if report and parent not in shape.axes and parent not in self._steps:
                    self.error(path, span, f"index '{axis}' requires parent '{parent}' in {shape.format()}")

    def _rename_dependencies(self, expr: A.AxisOp, path: str, report: bool) -> None:
        # Compose the gather with the renames before publishing any new bindings.
        substitutions = {}
        selectors = {}
        if isinstance(expr.tensor, A.IndexExpr):
            for item in expr.tensor.items:
                idx = self.expr_shapes.get(id(item.expr))
                if item.target and item.target.kind == "ident" and idx:
                    substitutions[item.target.name] = idx.axes
                    selectors[item.target.name] = self._extents.selector(item.expr)
        renamed = {op.source.name: op.target.name for op in expr.ops
                   if op.source.kind == op.target.kind == "ident"}
        for source, dest in renamed.items():
            if source not in self._parents:
                continue
            parents = _dedup(a for p in self._parents[source]
                             for a in substitutions.get(p, (renamed.get(p, p),)))
            substituted = any(p in substitutions for p in self._parents[source])
            selections = self._extents.selections
            origin = None
            if substituted:
                origin = (source, tuple((p, selectors.get(p, ("axis", renamed.get(p, p))))
                                        for p in self._parents[source]))
            elif source in selections:
                origin = selections[source]
            if origin and dest in self._extents.bounds and dest not in self._parents:
                if report:
                    self.error(path, expr.span, f"cannot replace the extent of '{dest}' with a selection")
                continue
            if dest in self._parents and (
                selections.get(dest) != origin or set(self._parents[dest]) != set(parents)
            ):
                if report:
                    self.error(path, expr.span, f"cannot replace the extent of '{dest}' with a different selection")
                continue
            if report and dest not in self._parents:
                site = next(op.target.span for op in expr.ops if op.source.name == source)
                selection = expr.tensor if substituted else None
                binding = ExtentBinding(self._extents.location, site, parents, source, selection)
                self.extent_defs.setdefault((path, dest), []).append(binding)
            if origin is not None:
                selections[dest] = origin
            self._parents[dest] = parents
            if report:
                self._check_cycle(dest, path, expr.span)

    def _reduction(self, removed: Sequence[str], result: Shape, report: bool) -> Shape:
        fn = self._current_func
        if report and fn:
            kept = result.axes + (("...",) if result.has_ellipsis else ())
            fn.reductions.update((p, child) for p in removed if p in fn.in_dims
                                 for child in kept if child == "..." or child in fn.in_dims)
        return result

    def _check_reduction_calls(self) -> None:
        # Compose requirements through wrappers, including forward references.
        # The finite set of input pairs only grows, even for recursive calls.
        changed = True
        while changed:
            changed = False
            for call in self._reduction_calls:
                fn = call.caller
                if not fn:
                    continue
                before = len(fn.reductions)
                fn.reductions.update((p, child) for p, child in call.mapped()
                                     if p in fn.in_dims and (child == "..." or child in fn.in_dims))
                changed |= before != len(fn.reductions)

        for call in self._reduction_calls:
            if not call.parents:
                continue
            result = self.expr_shapes.get(id(call.expr))
            for p, child in sorted(set(call.mapped())):
                # A missing parent on the visible result was already diagnosed.
                if result and child in result.axes and p not in result.axes:
                    continue
                if p in call.parents.get(child, ()):
                    self.error(call.path, call.expr.span, f"call to '{call.callee.node.name}' reduces "
                               f"'{p}' while retaining '{child}', which requires parent '{p}'")

    def _check_ix(self, axis: str, elem: str, path: str, span: A.Span) -> None:
        target = _ix_target(elem)
        if not target or target == axis:
            return
        if (target in self._parents or axis in self._parents
                or any(target in ps or axis in ps for ps in self._parents.values())):
            self.error(path, span, f"expected &{axis}, got {elem} with a different extent binding")

    # ---- expression inference ----

    def _bind_index_value(self, stmt, env, info, report):
        """Bind q = t[b=pick] as an index. The new length inherits the selected storage type."""
        target, expr = stmt.target, stmt.value
        if not isinstance(target, A.Name):
            return False
        dst = target.id
        if dst in info.index_bindings:
            if report:
                self.error(info.path, target.span, f"cannot rebind selected index '{dst}'")
            return True
        if not (isinstance(expr, A.IndexExpr) and isinstance(expr.tensor, A.Name)
                and len(expr.items) == 1 and expr.tensor.id not in env
                and expr.tensor.id not in self.globals_by_file[info.path]):
            return False
        src, item = expr.tensor.id, expr.items[0]
        if not item.target or item.target.kind != "ident" or item.target.name not in self._parents.get(src, ()):
            return False
        # Reuse ordinary gather checks for selector domains, bounds and Ix provenance.
        lengths = A.SizeExpr(expr.tensor.span, expr.tensor)
        self._infer_expr_inner(replace(expr, tensor=lengths), env, info.path, report)
        pos = self.expr_shapes.get(id(item.expr))
        key = (src, self._extents.selector(item.expr))
        if self._register_selection(key, dst, pos, expr, env, info, report, target.span):
            info.index_bindings[dst] = expr
            info.slice_names[id(expr)] = {src: dst}
        return True

    def _register_selection(self, key, dst, pos, expr, env, info, report, site=None, indices=()):
        src, selector = key
        parent = expr.items[0].target.name
        inferred = site is None
        site = site or expr.span
        if (self._parents[src] != (parent,) or not pos or pos.has_ellipsis
                or pos.elem not in ("int", f"&{parent}")):
            if report:
                self.error(info.path, expr.span, "index selection requires one parent and integer coordinates")
            return False
        if (dst in env or dst in self.globals_by_file[info.path] or dst in self._parents
                or dst in info.in_dims or dst in self._extents.bounds or dst in pos.axes
                or key in self._extents.index_values or dst in indices
                or inferred and (dst in self._cur_local_vars or dst in self.domains_by_file[info.path])):
            if report:
                msg = (f"index {dst} is already bound. Name the selection of {src} explicitly" if inferred
                       else "index selection requires a fresh name and a unique binding")
                self.error(info.path, site, msg)
            return False
        self._extents.index_values[key] = dst
        self._extents.selections[dst] = (src, ((parent, selector),))
        self._parents[dst] = pos.axes
        domain = self._domain_of(src, info.path)
        self._cur_local_domains[dst] = domain
        sources = self.extent_defs.get((info.path, src), ())
        numeric_type = next((b.numeric_type for b in reversed(sources)
                             if b.scope is None or b.scope == info.node.span), None)
        if not inferred:
            self.expr_shapes[id(expr)] = Shape(pos.axes, numeric_type or domain or "int")
        if report:
            binding = ExtentBinding(info.node.span, site, pos.axes, src, expr, domain, numeric_type, inferred)
            self.extent_defs.setdefault((info.path, dst), []).append(binding)
            self._check_cycle(dst, info.path, site)
            self._check_parents(Shape(pos.axes, "int"), info.path, site, True)
        return True

    def _field_indices(self, shape, seen=()):
        if shape.elem not in self.types or shape.elem in seen:
            return
        for field in self.types[shape.elem].fields.values():
            yield from field.axes
            if target := _ix_target(field.elem):
                yield target
            yield from self._field_indices(field, seen + (shape.elem,))

    def _select_slice(self, expr, shape, env, path, consumed, report):
        if len(expr.items) != 1:
            return shape
        item = expr.items[0]
        pos = self.expr_shapes.get(id(item.expr))
        if not item.target or item.target.kind != "ident" or not pos:
            return shape
        target = _ix_target(shape.elem)
        selector = self._extents.selector(item.expr)
        names = {}
        source = self.expr_shapes[id(expr.tensor)]
        for axis in shape.axes + ((target,) if target else ()):
            if axis != target and axis not in source.axes:
                continue
            if self._parents.get(axis) != (item.target.name,):
                continue
            dst = self._extents.index_values.get((axis, selector))
            if dst and (axis == target or axis not in consumed):
                names[axis] = dst
            elif not target and not consumed and not pos.axes and pos.elem == "int":
                fresh = f"${axis}@{expr.span.line}.{expr.span.col}"
                self.slice_origins[path, fresh] = expr
                self._parents[fresh] = ()
                names[axis] = fresh
        fields = dict(source.field_renames)
        indices = dict.fromkeys(self._field_indices(source))
        for declared in indices:
            axis = fields.get(declared, declared)
            if item.target.name not in self._parents.get(axis, ()):
                continue
            key = (axis, selector)
            dst = self._extents.index_values.get(key)
            if not dst:
                # Never choose a different spelling based on unrelated bindings.
                dst = axis[:-1] + '"' if axis.endswith("'") else axis + "'"
                info = self._current_func
                if not info or not self._register_selection(key, dst, pos, expr, env, info, report, indices=indices):
                    continue
            fields[declared] = names[axis] = dst
        if not names:
            return shape
        if self._current_func:
            self._current_func.slice_names[id(expr)] = names
        axes = tuple(names.get(a, a) for a in shape.axes)
        if report:
            self._check_distinct(axes, path, expr.span, "index selection")
        elem = f"&{names[target]}" if target in names else shape.elem
        return replace(shape, axes=axes, elem=elem, field_renames=tuple(fields.items()))

    def _step_signature(self, loop):
        """A direct step's declared input and result give ordered carry slots."""
        if loop.mode != "index" or len(loop.binds) != 1 or len(loop.body) != 1:
            return None
        stmt = loop.body[0]
        call = stmt.expr if isinstance(stmt, A.ExprStmt) else None
        if not isinstance(call, A.CallExpr) or not isinstance(call.callee, A.Name):
            return None
        fn = self.funcs.get(call.callee.id)
        if (not fn or fn.pack_dims or not fn.node.return_type or not fn.return_shape
                or fn.return_shape.has_ellipsis or fn.return_shape.sub_shapes):
            return None
        positions = [i for i, arg in enumerate(call.args)
                     if isinstance(arg, A.Name) and arg.id == loop.binds[0].name]
        if len(positions) != 1 or len(call.args) != len(fn.param_shapes):
            return None
        axes, ell, _ = fn.param_shapes[positions[0]]
        result = fn.return_shape.axes
        if ell or not axes or len(axes) != len(result):
            return None
        return axes, result, fn

    def _declared_seed(self, name, rank):
        # An elementwise expression's operand order must not decide carry order.
        line = self._extents.versions.get(name)
        if line is None:
            return any(p.name == name for p in self._current_func.node.params)
        for stmt in self._current_func.node.body:
            if (stmt.span.line != line or not isinstance(stmt, A.AssignStmt)
                    or not isinstance(stmt.target, A.Name) or stmt.target.id != name
                    or not isinstance(stmt.value, A.CallExpr)):
                continue
            callee = stmt.value.callee
            if isinstance(callee, A.DimBind):
                callee = callee.callee
            fn = self.funcs.get(callee.id) if isinstance(callee, A.Name) else None
            return (fn and fn.node.return_type and fn.return_shape and not fn.pack_dims
                    and not fn.return_shape.has_ellipsis and len(fn.return_shape.axes) == rank)
        return False

    def _scan_slots(self, loop, env, signature, fresh):
        """Match declarations, never runtime sizes or the spelling of primes."""
        seed = loop.binds[0].init
        if not signature or not isinstance(seed, A.Name):
            return None
        shape = env.get(seed.id)
        slots, result, _ = signature
        if (not shape or shape.has_ellipsis or shape.has_anonymous() or shape.sub_shapes
                or len(shape.axes) != len(slots) or shape.axes == slots
                or loop.axis_var in shape.axes or not self._declared_seed(seed.id, len(slots))):
            return None
        # A shared name must keep its slot across all three patterns.
        positions = {}
        for i, names in enumerate(zip(shape.axes, slots, result)):
            if any(positions.setdefault(a, i) != i for a in names):
                return None
            source, slot, target = names
            if source == slot == target:
                continue
            if source == slot or target == slot or not fresh(slot):
                return None
        return slots

    def _bind_slices(self, expr, finfo, shapes, mapping, explicit, path, report):
        # Named axes match first. Only a complete fixed-rank pattern can
        # consume the ordered remainder of a selected slice.
        inferred = {}
        for arg, shape, (axes, ell, _) in zip(expr.args, shapes, finfo.param_shapes):
            if not shape:
                continue
            fresh = [a for a in shape.axes if a.startswith("$")]
            if not fresh:
                continue
            slots = [a for a in axes if a not in explicit and a not in shape.axes]
            if ell or finfo.pack_dims or len(slots) != len(fresh) or len(axes) != len(shape.axes):
                if report:
                    self.error(path, arg.span, "ambiguous slice binding; rename selected axes explicitly")
                return False
            for slot, axis in zip(slots, fresh):
                if slot in inferred and inferred[slot] != axis:
                    if report:
                        self.error(path, arg.span, f"independent slices cannot share index '{slot}'")
                    return False
                inferred[slot] = axis
        if inferred:
            self.implicit_calls[path, expr.span] = inferred
            mapping.update({a: [v] for a, v in inferred.items()})
        return True

    def _body_shape(self, axes, body, env, path, emit_errors, consumed=()):
        # Parent lists are transitively closed by the DAG check.
        outer = self._bound
        self._bound = outer.union(axes, (p for a in axes for p in self._parents.get(a, ())))
        try:
            return self._infer_expr(body, env, path, emit_errors, consumed)
        finally:
            self._bound = outer

    def _local_shape(self, sh):
        axes = tuple(a for a in sh.axes if a not in self._bound)
        parts = tuple(self._local_shape(s) for s in sh.sub_shapes) if sh.sub_shapes else None
        if axes == sh.axes and parts == sh.sub_shapes:
            return sh
        return replace(sh, axes=axes, sub_shapes=parts)

    def _infer_expr(self, expr: A.Expr, env: Dict[str, Shape], path: str, emit_errors: bool,
                    consumed: Sequence[str] = (), renaming: bool = False, receiver: bool = False) -> Optional[Shape]:
        sh = self._infer_expr_inner(expr, env, path, emit_errors)
        if sh is not None and isinstance(expr, A.IndexExpr) and self._parents and not renaming:
            sh = self._select_slice(expr, sh, env, path, consumed, emit_errors)
        if sh is not None:
            # Ordered steps need actual gathers. Let an explicit selector or
            # field projection read its receiver before selecting remaining axes.
            if self._steps and not receiver and not renaming and isinstance(
                    expr, (A.Name, A.SizeExpr, A.MemberExpr, A.IndexExpr, A.AxisOp)):
                selected = tuple(a for a in self._steps if a in sh.axes)
                if selected:
                    sh = replace(sh, axes=tuple(a for a in sh.axes if a not in selected))
                    if emit_errors:
                        self.step_axes[id(expr)] = selected
            self.expr_shapes[id(expr)] = sh
            if emit_errors and self._bound and not receiver and not renaming:
                local = self._local_shape(sh)
                if local is not sh:
                    self._local[id(expr)] = local
            if self._parents:
                if isinstance(expr, A.IndexExpr) and emit_errors:
                    # Even a permutation over the same parent axis changes row lengths.
                    selected = {item.target.name for item in expr.items if item.target and item.target.kind == "ident"}
                    target = _ix_target(sh.elem)
                    source = self.expr_shapes[id(expr.tensor)]
                    if target != _ix_target(source.elem):
                        target = None
                    for axis in sh.axes + ((target,) if target else ()):
                        if axis != target and axis not in source.axes:
                            continue
                        if selected.intersection(self._parents.get(axis, ())) and (
                            (axis == target and not renaming) or (axis not in consumed and "*" not in consumed)
                        ):
                            self.error(path, expr.span, f"selecting a parent of '{axis}' requires a fresh index or reduction")
                if isinstance(expr, A.AxisOp):
                    self._rename_dependencies(expr, path, emit_errors)
            if isinstance(expr, (A.ReduceExpr, A.Contract, A.AxisOp, A.CallExpr)) or (
                sh.elem in self.types and isinstance(expr, (A.StructLit, A.Binary, A.IfExpr, A.IndexExpr))
            ):
                self._check_parents(sh, path, expr.span, emit_errors)
        return sh

    def _infer_expr_inner(self, expr: A.Expr, env: Dict[str, Shape], path: str, emit_errors: bool) -> Optional[Shape]:
        if isinstance(expr, A.Typed):
            from .bindings import literal
            shape, _ = _type_to_shape(expr.ty)
            self._check_parents(shape, path, expr.span, emit_errors)
            if not isinstance(expr.value, list) and literal(expr.value) is None:
                actual = self._infer_expr(expr.value, env, path, emit_errors)
                if emit_errors and (not actual or actual.axes != shape.axes or actual.elem != shape.elem):
                    self.error(path, expr.span, f"initializer must have type {shape.format()}")
            return shape

        if isinstance(expr, A.Num):
            return Shape((), "int" if expr.text.isdigit() else "float")

        if isinstance(expr, A.Coordinate):
            parents = self._parents.get(expr.id, ())
            self._dependent_data |= bool(parents)
            return Shape((*parents, expr.id), "int")

        if isinstance(expr, A.Name):
            if expr.id in env:
                return env[expr.id]
            if expr.id in self._cur_local_vars and expr.id not in self._extents.index_values.values():
                return None
            file_globals = self.globals_by_file.get(path, self.globals_)
            if expr.id in file_globals:
                return file_globals[expr.id]
            if expr.id in self._parents:
                # An inferred field index has no declaration for the parser
                # to recognize as a length read outside its coordinate scope.
                if expr.id not in self._bound and expr.id in self._extents.index_values.values():
                    return Shape(self._parents[expr.id], "int")
                if self._parents[expr.id]:
                    self._dependent_data = True
                return Shape(_dedup((*self._parents[expr.id], expr.id)), "int")
            file_domains = self.domains_by_file.get(path, self.domains)
            if expr.id in file_domains:
                # An index name used as a value has its own 1D index of ints! (e.g. `gz + d.so.z`, `pos' <= pos`)
                return Shape((expr.id,), "int")
            local_dims = getattr(self, "_cur_local_dims", set())
            pack_dims = getattr(self, "_cur_pack_dims", set())
            base = expr.id.rstrip("'\"")
            if expr.id in pack_dims:
                if emit_errors:
                    self.error(
                        path,
                        expr.span,
                        f"index tuple '{expr.id}' cannot be used directly as a coordinate; use 'ravel({expr.id})' for explicit linear order",
                    )
                return Shape((expr.id,), "int")
            if expr.id in local_dims or base in local_dims:
                return Shape((expr.id,), "int")
            if expr.id in ("inf", "pi", "e"):
                return Shape((), "float")
            if expr.id in ("true", "false"):
                return Shape((), "bool")
            return None

        if isinstance(expr, A.SizeExpr):
            parents = self._parents.get(expr.expr.id, ()) if isinstance(expr.expr, A.Name) else ()
            return Shape(parents, "int")

        if isinstance(expr, A.TupleExpr):
            elem_shapes = [self._infer_expr(it, env, path, emit_errors) for it in expr.items]
            axes: List[str] = []
            elems: List[str] = []
            subs: List[Shape] = []
            has_ell = False
            for sh in elem_shapes:
                if sh is not None:
                    axes.extend(sh.axes)
                    elems.append(sh.elem)
                    subs.append(sh)
                    has_ell = has_ell or sh.has_ellipsis
            sub_tuple = tuple(subs) if len(subs) == len(expr.items) else None
            return Shape(_dedup(axes), "(" + ", ".join(elems) + ")", sub_shapes=sub_tuple, has_ellipsis=has_ell)

        if isinstance(expr, A.Unary):
            sh = self._infer_expr(expr.operand, env, path, emit_errors)
            if sh is None:
                return None
            if emit_errors:
                self._check_record_op(expr.op, sh.elem, "", path, expr.span)
            if expr.op == "not":
                return Shape(sh.axes, "bool", has_ellipsis=sh.has_ellipsis)
            return sh

        if isinstance(expr, A.Binary):
            ls = self._infer_expr(expr.left, env, path, emit_errors)
            rs = self._infer_expr(expr.right, env, path, emit_errors)
            if ls is None or rs is None:
                return ls or rs
            axes = _dedup(ls.axes + rs.axes)
            has_ell = ls.has_ellipsis or rs.has_ellipsis
            if emit_errors and ls.elem != rs.elem and ls.elem in self.numeric and rs.elem in self.numeric:
                self.error(path, expr.span, f"incompatible numeric types '{ls.elem}' and '{rs.elem}'")
            if expr.op in ("==", "!=", "<", "<=", ">", ">=", "and", "or"):
                if emit_errors and (ls.elem in self.types or rs.elem in self.types):
                    self.error(path, expr.span, "project a field before comparing records")
                return Shape(axes, "bool", has_ellipsis=has_ell)
            elem = self._operator_elem(ls, rs, path, expr.span, emit_errors, expr.op)
            if expr.op == "/" and (elem.startswith("&") or self.numeric.get(elem, elem) == "int"):
                elem = "float"
            return Shape(axes, elem, has_ellipsis=has_ell)

        if isinstance(expr, A.Contract):
            ls = self._infer_expr(expr.left, env, path, emit_errors)
            rs = self._infer_expr(expr.right, env, path, emit_errors)
            if ls is None or rs is None:
                return None
            for ax in expr.axes:
                if ax not in ls.axes and emit_errors:
                    self.error(path, expr.span, f"contraction '*{ax}': left operand [{ ' '.join(ls.axes) }] lacks index '{ax}'")
                if ax not in rs.axes and emit_errors:
                    self.error(path, expr.span, f"contraction '*{ax}': right operand [{ ' '.join(rs.axes) }] lacks index '{ax}'")
            contracted = set(expr.axes)
            axes = _dedup([a for a in ls.axes + rs.axes if a not in contracted])
            result = Shape(axes, self._operator_elem(ls, rs, path, expr.span, emit_errors, "*"), has_ellipsis=ls.has_ellipsis or rs.has_ellipsis)
            return self._reduction(expr.axes, result, emit_errors)

        if isinstance(expr, A.IfExpr):
            ts = self._infer_expr(expr.then_expr, env, path, emit_errors)
            cs = self._infer_expr(expr.cond, env, path, emit_errors)
            es = self._infer_expr(expr.else_expr, env, path, emit_errors)
            axes: List[str] = []
            has_ell = False
            for s in (cs, ts, es):
                if s is not None:
                    axes.extend(s.axes)
                    has_ell = has_ell or s.has_ellipsis
            elem = "float"
            if ts is not None and es is not None:
                elem = self._operator_elem(ts, es, path, expr.span, emit_errors)
            elif ts is not None:
                elem = ts.elem
            elif es is not None:
                elem = es.elem
            return Shape(_dedup(axes), elem, has_ellipsis=has_ell)

        if isinstance(expr, A.LoopExpr):
            # A fresh seed rename binds a scalar per step. The enclosing
            # scan collects those extents alongside its post-step values.
            scan_parents = self._parents
            signature = self._step_signature(expr)
            slots = None
            if expr.kind == "scan" and self._current_func and len(expr.binds) == 1:
                seed = expr.binds[0].init
                # A rename alone can still initialize a fixed-shape scan.
                # Infer varying lengths only for names rebound by the step.
                last = expr.body[-1] if expr.body else None
                result = last.expr if isinstance(last, A.ExprStmt) else None
                call = result.callee if isinstance(result, A.CallExpr) else None
                outputs = call.out_dims if isinstance(call, A.DimBind) else None
                rebound = {a for d in outputs or () for a in d.expand()}

                def available(axis):
                    return (axis != expr.axis_var and axis not in self._current_func.in_dims
                            and axis not in self.domain_sizes_by_file[path]
                            and axis not in self._extents.bounds and axis not in self._extents.selections)

                def fresh(axis):
                    # Later assignments may still be in env from an earlier pass.
                    return available(axis) and axis not in scan_parents and not any(
                        axis in env[n].axes for n in self._extents.versions if n in env)

                slots = self._scan_slots(expr, env, signature, fresh)
                sites = {}
                if slots:
                    sites = {a: seed.span for a, b in zip(slots, env[seed.id].axes) if a != b}
                    rebound = set(sites)
                    self._current_func.scan_axes[expr.span] = slots
                elif isinstance(seed, A.AxisOp):
                    sites = {op.target.name: op.target.span for op in seed.ops
                             if op.mode == "rename" and op.source.kind == op.target.kind == "ident"
                             and op.source.name != op.target.name}
                step_axes = set()
                for axis, site in sites.items():
                    if not available(axis):
                        continue
                    if axis in rebound and fresh(axis):
                        scan_parents[axis] = (expr.axis_var,)
                        if emit_errors:
                            if not self._check_cycle(axis, path, site):
                                self._check_parents(Shape((expr.axis_var,), "int"), path, site, True)
                            binding = ExtentBinding(self._extents.location, site, (expr.axis_var,), inferred=bool(slots))
                            self.extent_defs.setdefault((path, axis), []).append(binding)
                    if scan_parents.get(axis) == (expr.axis_var,):
                        step_axes.add(axis)
                        if emit_errors:
                            # The history on the left of the scan still has vector lengths.
                            body = replace(expr.span, line=expr.body[0].span.line) if expr.body else expr.span
                            local = ExtentBinding(body, site, (), inferred=bool(slots))
                            self.extent_defs.setdefault((path, axis), []).append(local)
                if step_axes:
                    self._dependent_data = True
                    self._parents = {a: ps for a, ps in scan_parents.items() if a not in step_axes}
            init_shapes = [self._infer_expr(b.init, env, path, emit_errors) for b in expr.binds]
            if slots:
                init_shapes[0] = replace(init_shapes[0], axes=slots)
            implicit = (expr.kind == "for" and expr.mode == "index"
                        and len(init_shapes) == 1 and init_shapes[0] is not None
                        and init_shapes[0].has_anonymous())
            if implicit:
                # A saved seed and the evolving state can be in scope together.
                seed = init_shapes[0]
                axes = []
                for a in seed.axes:
                    if a.startswith("$"):
                        fresh = f"{a}@{expr.span.line}.{expr.span.col}"
                        self.slice_origins[path, fresh] = self.slice_origins[path, a]
                        a = fresh
                    axes.append(a)
                init_shapes[0] = replace(seed, axes=tuple(axes))
            if expr.mode == "of":
                pack_dims = getattr(self, "_cur_pack_dims", set())
                if expr.pack is not None and expr.pack.kind == "ident" and expr.pack.name not in pack_dims and emit_errors:
                    self.error(
                        path,
                        expr.pack.span,
                        f"'{expr.pack.name}' is not an ordered index tuple; declare it as '[({expr.pack.name}) ...]' in the signature",
                    )
                sub_env = dict(env)
                nested_locals = getattr(self, "_cur_nested_locals", None)
                for b, ish in zip(expr.binds, init_shapes):
                    if ish is not None:
                        sub_env[b.name] = ish
                        if nested_locals is not None:
                            nested_locals[b.name] = ish
                # Check a representative step with the current component in
                # scope. The pack stands for the remaining components.
                components = _expand_dim_arg(expr.pack) if expr.pack else []
                for name, value in sub_env.items():
                    if value and components and all(a in value.axes for a in components):
                        sub_env[name] = replace(value, axes=_dedup((*value.axes, expr.axis_var)))
                sub_env[expr.axis_var] = Shape((expr.axis_var,), "int")
                outer, parents = self._extents, self._parents
                self._parents = dict(parents)
                self._extents = self._extent_scope(expr.body, path, emit_errors)
                self._declare_extents(expr.body, sub_env, path, emit_errors, expr.span)
                body_sh: Optional[Shape] = None
                for st in expr.body:
                    if isinstance(st, A.AssignStmt):
                        vsh = self._infer_expr(st.value, sub_env, path, emit_errors)
                        for binding in _lhs_names(st.target):
                            self._extents.versions[binding] = st.span.line
                        if isinstance(st.target, A.TupleExpr) and vsh is not None and vsh.sub_shapes is not None:
                            for t_item, ss in zip(st.target.items, vsh.sub_shapes):
                                nm = _lhs_name(t_item)
                                if nm:
                                    sub_env[nm] = ss
                                    if nested_locals is not None:
                                        nested_locals[nm] = ss
                        else:
                            nm = _lhs_name(st.target)
                            if nm and vsh is not None:
                                sub_env[nm] = vsh
                                if nested_locals is not None:
                                    nested_locals[nm] = vsh
                    elif isinstance(st, A.ExprStmt):
                        body_sh = self._infer_expr(st.expr, sub_env, path, emit_errors)
                changed = expr.axis_var in self._extents.derived.get(expr.axis_var, set())
                self._extents, self._parents = outer, parents
                if changed:
                    for name in components:
                        self._record_extent(expr, name, name, path, emit_errors)
                if emit_errors and len(expr.binds) > 1 and (
                    body_sh is None or len(body_sh.sub_shapes or ()) != len(expr.binds)
                ):
                    self.error(path, expr.span, "tuple fold must return one value per carry")
                if body_sh is not None:
                    if body_sh.sub_shapes is not None:
                        subs = tuple(
                            Shape(_dedup(a for a in ss.axes if a != expr.axis_var), ss.elem, has_ellipsis=ss.has_ellipsis)
                            for ss in body_sh.sub_shapes
                        )
                        return Shape((), "(" + ", ".join(s.format() for s in subs) + ")", sub_shapes=subs, has_ellipsis=body_sh.has_ellipsis)
                    return Shape(
                        _dedup(a for a in body_sh.axes if a != expr.axis_var),
                        body_sh.elem,
                        sub_shapes=body_sh.sub_shapes,
                        has_ellipsis=body_sh.has_ellipsis,
                    )
                if len(init_shapes) == 1:
                    return init_shapes[0]
                subs = tuple(s if s is not None else Shape((), "float") for s in init_shapes)
                return Shape((), "(" + ", ".join(s.format() for s in subs) + ")", sub_shapes=subs)

            # mode == "index": runtime ordered fold (`for`) or scan (`scan`) over an index.
            if expr.bound is not None:
                b_sh = self._infer_expr(expr.bound, env, path, emit_errors)
                if emit_errors and b_sh is not None and b_sh.axes:
                    self.error(path, expr.bound.span, f"'to' bound for '{expr.axis_var}' must be a scalar int, got {b_sh.format()}")
            nested_locals = getattr(self, "_cur_nested_locals", None)
            sub_env = dict(env)
            for b, ish in zip(expr.binds, init_shapes):
                if ish is not None:
                    sub_env[b.name] = ish
                    if nested_locals is not None:
                        nested_locals[b.name] = ish
            sub_env[expr.axis_var] = Shape((), "int")
            steps = self._steps
            self._steps = steps + (expr.axis_var,)
            local_dims = getattr(self, "_cur_local_dims", set())
            local_domains = getattr(self, "_cur_local_domains", {})
            had_local = expr.axis_var in local_dims
            had_dom = expr.axis_var in local_domains
            old_dom = local_domains.get(expr.axis_var, "")
            local_dims.add(expr.axis_var)
            body_sh = None
            outer, parents = self._extents, self._parents
            try:
                for pass_idx in range(2):
                    rep = emit_errors and (pass_idx == 1)
                    self._parents = dict(parents)
                    self._extents = self._extent_scope(expr.body, path, rep)
                    self._declare_extents(expr.body, sub_env, path, rep, expr.span)
                    body_sh = None
                    for st in expr.body:
                        if isinstance(st, A.DomainDecl):
                            for nm in st.names:
                                local_dims.add(nm)
                                if isinstance(st.domain, A.Name):
                                    local_domains[nm] = st.domain.id
                        elif isinstance(st, A.AssignStmt):
                            vsh = self._infer_expr(st.value, sub_env, path, rep)
                            for binding in _lhs_names(st.target):
                                self._extents.versions[binding] = st.span.line
                            if isinstance(st.target, A.TupleExpr) and vsh is not None and vsh.sub_shapes is not None:
                                for t_item, ss in zip(st.target.items, vsh.sub_shapes):
                                    nm = _lhs_name(t_item)
                                    if nm:
                                        sub_env[nm] = ss
                                        if nested_locals is not None:
                                            nested_locals[nm] = ss
                            else:
                                nm = _lhs_name(st.target)
                                if nm and vsh is not None:
                                    sub_env[nm] = vsh
                                    if nested_locals is not None:
                                        nested_locals[nm] = vsh
                        elif isinstance(st, A.AssertStmt):
                            self._infer_expr(st.expr, sub_env, path, rep)
                        elif isinstance(st, A.LogStmt):
                            if st.value is not None:
                                self._infer_expr(st.value, sub_env, path, rep)
                            if st.cond is not None:
                                self._infer_expr(st.cond, sub_env, path, rep)
                        elif isinstance(st, A.ExprStmt):
                            body_sh = self._infer_expr(st.expr, sub_env, path, rep)
                    if body_sh is not None:
                        if slots:
                            if body_sh.axes == signature[1]:
                                body_sh = replace(body_sh, axes=slots)
                            elif rep:
                                self.error(path, expr.span, "scan step must return its declared axes without broadcasting")
                        if implicit:
                            seed = init_shapes[0]
                            # A per-step length loses its parent when passed to the next step.
                            def matches(a, b):
                                return a == b or (a.startswith("$") and
                                    (b.startswith("$") or self._parents.get(b) == (expr.axis_var,)
                                     or (signature and b in signature[1] and b not in signature[2].in_dims)))
                            if rep and (body_sh.elem != seed.elem or len(seed.axes) != len(body_sh.axes)
                                        or not all(matches(a, b) for a, b in zip(seed.axes, body_sh.axes))):
                                self.error(path, expr.span, "fold result must match the named and anonymous carry axes")
                            body_sh = seed
                        if len(expr.binds) == 1:
                            sub_env[expr.binds[0].name] = body_sh
                            if nested_locals is not None:
                                nested_locals[expr.binds[0].name] = body_sh
                        elif body_sh.sub_shapes is not None and len(body_sh.sub_shapes) == len(expr.binds):
                            for b, ss in zip(expr.binds, body_sh.sub_shapes):
                                sub_env[b.name] = ss
                                if nested_locals is not None:
                                    nested_locals[b.name] = ss
            finally:
                self._steps = steps
                self._extents, self._parents = outer, scan_parents
                if not had_local:
                    local_dims.discard(expr.axis_var)
                if had_dom:
                    local_domains[expr.axis_var] = old_dom
                else:
                    local_domains.pop(expr.axis_var, None)

            res = body_sh
            if res is None:
                if len(init_shapes) == 1:
                    res = init_shapes[0]
                else:
                    subs = tuple(s if s is not None else Shape((), "float") for s in init_shapes)
                    res = Shape((), "(" + ", ".join(s.format() for s in subs) + ")", sub_shapes=subs)
            if res is None:
                return None
            if expr.kind == "scan":
                if expr.exclusive:
                    if len(init_shapes) != 1 or res.sub_shapes or not init_shapes[0]:
                        if emit_errors:
                            self.error(path, expr.span, "exclusive scan requires one carry")
                        return None
                    seed = init_shapes[0]
                    if emit_errors and (set(seed.axes) != set(res.axes) or seed.elem != res.elem
                                        or expr.axis_var in seed.axes):
                        self.error(path, expr.span, "exclusive scan must preserve a carry independent of its loop axis")
                    history = replace(seed, axes=(expr.axis_var,) + seed.axes)
                    # Only the history carries l. Varying final axes have fresh
                    # identities, just like those of an independently selected slice.
                    axes = []
                    for a in seed.axes:
                        if scan_parents.get(a) == (expr.axis_var,):
                            a = f"${a}@{expr.span.line}.{expr.span.col}"
                            self.slice_origins[path, a] = expr
                        axes.append(a)
                    final = replace(seed, axes=tuple(axes))
                    return Shape((), f"({history.format()}, {final.format()})", sub_shapes=(history, final))
                if emit_errors and parents is not scan_parents and init_shapes[0]:
                    seed_shape = init_shapes[0]
                    if set(seed_shape.axes) != set(res.axes) or seed_shape.elem != res.elem:
                        self.error(path, expr.span, "scan step must preserve carry axes and element type")
                if res.sub_shapes is not None:
                    subs = tuple(
                        Shape(_dedup((expr.axis_var,) + ss.axes), ss.elem, has_ellipsis=ss.has_ellipsis)
                        for ss in res.sub_shapes
                    )
                    return Shape((), "(" + ", ".join(s.format() for s in subs) + ")", sub_shapes=subs, has_ellipsis=res.has_ellipsis)
                return Shape(_dedup((expr.axis_var,) + res.axes), res.elem, has_ellipsis=res.has_ellipsis)
            return res

        if isinstance(expr, A.Broadcast):
            body = self._body_shape(expr.axes, expr.body, env, path, emit_errors)
            if body is None:
                return None
            # Don't let the result of an early inference pass supply its own extent.
            for a in expr.axes:
                if a not in self._cur_local_dims and a not in self._parents and a not in self.domains_by_file[path]:
                    if emit_errors:
                        self.error(path, expr.span, f"unknown extent '{a}'")
                    return None
            if emit_errors:
                self._check_distinct(expr.axes, path, expr.span, "broadcast")
            parents = tuple(p for a in expr.axes for p in self._parents.get(a, ()) if p not in expr.axes)
            result = body.map_axes(lambda axes: _dedup(parents + expr.axes + axes))
            for part in result.tuple_parts() or (result,):
                self._check_parents(part, path, expr.span, emit_errors)
            return result

        if isinstance(expr, A.ReduceExpr):
            if len(expr.dims) == 1 and expr.dims[0].kind == "pack_of":
                pvar = expr.dims[0].name or ""
                pack_arg = expr.dims[0].items[0]
                pack_dims = getattr(self, "_cur_pack_dims", set())
                if pack_arg.kind == "ident" and pack_arg.name not in pack_dims and emit_errors:
                    self.error(
                        path,
                        pack_arg.span,
                        f"'{pack_arg.name}' is not an ordered index tuple; declare it as '[({pack_arg.name}) ...]' in the signature",
                    )
                sub_env = dict(env)
                sub_env[pvar] = Shape((pvar,), "int")
                bs = self._infer_expr(expr.body, sub_env, path, False)
                if bs is None:
                    return None
                return Shape(tuple(a for a in bs.axes if a != pvar), bs.elem, has_ellipsis=bs.has_ellipsis)
            red_axes: List[str] = []
            for d in expr.dims:
                red_axes.extend(_expand_dim_arg(d))
            has_star = "*" in red_axes
            sub_env = env
            if has_star:
                sub_env = dict(env)
                for ax in red_axes:
                    if ax != "*":
                        sub_env[f"__member_wild_{ax}"] = Shape((), "__member_wild")
            bs = self._body_shape(red_axes, expr.body, sub_env, path, emit_errors, red_axes)
            if bs is None:
                return None
            missing = tuple(a for a in red_axes if a not in bs.axes)
            if (missing and not has_star and bs.elem not in self.types
                    and all(a in self._cur_local_dims or a in self._parents
                            or a in self.domains_by_file[path] for a in missing)):
                # Insert only the missing broadcasts, preserving scatter patterns.
                expr.body = A.Broadcast(expr.body.span, missing, expr.body)
                bs = self._body_shape(red_axes, expr.body, sub_env, path, emit_errors)
                if bs is None:
                    return None
            if emit_errors and expr.op in BUILTIN_REDUCE_FNS and expr.op not in self.funcs:
                self._check_record_op(expr.op, bs.elem, "", path, expr.span)
            if has_star:
                elem = "float" if expr.op in ("mean", "lse", "var") else bs.elem
                return Shape((), elem, has_ellipsis=False)
            if emit_errors:
                for ax in red_axes:
                    if ax not in bs.axes:
                        if bs.elem in self.types:
                            self.error(path, expr.span, f"record '{bs.elem}' has no outer index '{ax}'")
                            continue
                        self.warning(
                            path,
                            expr.span,
                            f"reduction '{expr.op}{{{ax}}}' does not use index '{ax}' (body has indices [{' '.join(bs.axes)}])",
                        )
            red_set = set(red_axes)
            axes = tuple(a for a in bs.axes if a not in red_set)
            elem = "float" if bs.elem not in self.types and expr.op in ("mean", "lse", "var") else bs.elem
            return self._reduction(red_axes, Shape(axes, elem, has_ellipsis=bs.has_ellipsis), emit_errors)

        if isinstance(expr, A.AxisOp):
            if isinstance(expr.tensor, A.Name) and expr.tensor.id in self.funcs:
                return Shape((), "__fn_val")
            renamed = [op.source.name for op in expr.ops if op.source.kind == op.target.kind == "ident"
                       and op.source.name != op.target.name]
            ts = self._infer_expr(expr.tensor, env, path, emit_errors, renamed, renaming=True)
            if ts is None:
                return None
            elem = ts.elem
            target = _ix_target(elem)
            selected = {it.target.name for it in expr.tensor.items if it.target and it.target.kind == "ident"} \
                if isinstance(expr.tensor, A.IndexExpr) else set()
            axes = list(ts.axes)
            for op in expr.ops:
                src = _expand_dim_arg(op.source)
                dst = _expand_dim_arg(op.target)
                if (target and src == [target] and len(dst) == 1
                        and selected.intersection(self._parents.get(target, ()))):
                    elem = f"&{dst[0]}"
                    if target not in axes:
                        continue
                missing = [a for a in src if a not in axes]
                if missing:
                    if emit_errors:
                        self.error(path, op.span, f"index op: tensor [{ ' '.join(ts.axes) }] lacks index '{missing[0]}'")
                    continue
                if len(src) == len(dst) == 1 and src != dst:
                    for origin in sorted(self._extents.derived.get(src[0], ())):
                        self._record_extent(expr, dst[0], origin, path, emit_errors)
                first_pos = min(axes.index(a) for a in src)
                remaining = [a for a in axes if a not in src]
                axes = remaining[:first_pos] + dst + remaining[first_pos:]
                if emit_errors:
                    self._check_distinct(axes, path, op.span, "index transformation")
            return Shape(_dedup(axes), elem, has_ellipsis=ts.has_ellipsis)

        if isinstance(expr, A.IndexExpr):
            ts = self._infer_expr(expr.tensor, env, path, emit_errors, receiver=True)
            if ts is None:
                return None
            axes = list(ts.axes)
            has_ell = ts.has_ellipsis
            for item in expr.items:
                if item.target is not None:
                    tgt_axes = _expand_dim_arg(item.target)
                    val_sh = self._infer_expr(item.expr, env, path, emit_errors)
                    if val_sh is not None:
                        has_ell = has_ell or val_sh.has_ellipsis
                    missing = [a for a in tgt_axes if a not in axes]
                    if missing and emit_errors:
                        self.error(path, item.span, f"index '{missing[0]}' not in tensor indices [{ ' '.join(ts.axes) }]")
                    if not missing:
                        if len(tgt_axes) > 1 and emit_errors and val_sh is not None:
                            parts = val_sh.tuple_parts()
                            if len(parts) != len(tgt_axes) or len(set(tgt_axes)) != len(tgt_axes):
                                self.error(path, item.span, "expected one coordinate per distinct gather axis")
                            else:
                                for axis, part in zip(tgt_axes, parts):
                                    self._check_ix(axis, part.elem, path, item.span)
                        if len(tgt_axes) == 1 and emit_errors:
                            if val_sh is not None:
                                self._check_ix(tgt_axes[0], val_sh.elem, path, item.span)
                            ax_dom = self._domain_of(tgt_axes[0], path)
                            idx_dom = self._elem_domain(val_sh.elem, path) if val_sh is not None else ""
                            if not idx_dom and isinstance(item.expr, A.Name) and item.expr.id not in env:
                                idx_dom = self._domain_of(item.expr.id, path)
                            if ax_dom and idx_dom and ax_dom != idx_dom:
                                self.error(
                                    path,
                                    item.span,
                                    f"domain mismatch indexing '{tgt_axes[0]}' (domain '{ax_dom}') with domain '{idx_dom}'",
                                )
                            lit_idx = self._eval_int_lit(item.expr)
                            if lit_idx is not None:
                                bound = self._size_of_axis(tgt_axes[0], path)
                                if bound is not None and not (0 <= lit_idx < bound):
                                    self.error(
                                        path,
                                        item.span,
                                        f"index {lit_idx} is out of bounds for '{tgt_axes[0]}' (size {bound})",
                                    )
                        first_pos = min(axes.index(a) for a in tgt_axes)
                        remaining = [a for a in axes if a not in tgt_axes]
                        ins = [a for a in (val_sh.axes if val_sh else ()) if a not in remaining]
                        axes = remaining[:first_pos] + ins + remaining[first_pos:]
                else:
                    # Positional scalar index
                    if isinstance(item.expr, A.Num) and expr.positional and axes:
                        axes = axes[1:]
            return replace(ts, axes=_dedup(axes), has_ellipsis=has_ell)

        if isinstance(expr, A.MemberExpr):
            os_ = self._infer_expr(expr.obj, env, path, emit_errors, receiver=True)
            if os_ is None:
                return None
            # Record member-wildcard projection (`g.k` inside `sum{k ; *} ...`)
            if f"__member_wild_{expr.attr}" in env:
                return Shape((), "float", has_ellipsis=True)
            # Struct field lookup
            if os_.elem in self.types:
                tinfo = self.types[os_.elem]
                if expr.attr in tinfo.fields:
                    fsh = tinfo.fields[expr.attr].as_field(os_.field_renames, self.types)
                    if emit_errors:
                        self._check_distinct(os_.axes + fsh.axes, path, expr.span, f"field '{expr.attr}'")
                    return replace(fsh, axes=_dedup(os_.axes + fsh.axes), has_ellipsis=os_.has_ellipsis or fsh.has_ellipsis)
                if emit_errors:
                    self.error(path, expr.span, f"type '{os_.elem}' has no field '{expr.attr}'")
                return None
            if emit_errors and os_.elem in ("float", "int", "bool"):
                self.error(path, expr.span, f"unknown member '.{expr.attr}' on {os_.format()}")
            return os_

        if isinstance(expr, A.DimBind):
            # Standalone DimBind without CallExpr (rare; e.g. passed as value)
            return None

        if isinstance(expr, A.CallExpr):
            return self._infer_call(expr, env, path, emit_errors)

        if isinstance(expr, A.StructLit):
            if expr.type_name not in self.types:
                if emit_errors:
                    self.error(path, expr.span, f"unknown struct type '{expr.type_name}'")
                return None
            tinfo = self.types[expr.type_name]
            extra_axes: List[str] = []
            has_ell = False
            provided: Set[str] = set()
            for fname, fexpr in expr.fields:
                if emit_errors and fname in provided:
                    self.error(path, fexpr.span, f"duplicate field '{fname}'")
                provided.add(fname)
                fval = self._infer_expr(fexpr, env, path, emit_errors)
                if fname not in tinfo.fields:
                    if emit_errors:
                        self.error(path, fexpr.span, f"type '{expr.type_name}' has no field '{fname}'")
                    continue
                expected = tinfo.fields[fname]
                if fval is not None:
                    has_ell = has_ell or fval.has_ellipsis
                    if emit_errors:
                        for axis in expected.axes:
                            if axis not in fval.axes:
                                self.error(path, fexpr.span, f"field '{fname}' requires index '{axis}'")
                    if emit_errors and (expected.elem in self.types or expected.elem in self.numeric or fval.elem in self.types) and fval.elem != expected.elem:
                        self.error(path, fexpr.span, f"field '{fname}' of '{expr.type_name}' expects '{expected.elem}', got '{fval.elem}'")
                    exp_set = set(expected.axes)
                    for ax in fval.axes:
                        if ax not in exp_set:
                            extra_axes.append(ax)
            if emit_errors:
                missing = [fn for fn in tinfo.fields if fn not in provided]
                if missing:
                    self.error(path, expr.span, f"struct '{expr.type_name}' missing field(s): {', '.join(missing)}")
            return Shape(_dedup(extra_axes), expr.type_name, has_ellipsis=has_ell)

        return None

    def _extent_scope(self, body: List[A.Stmt], path: str, report: bool) -> ExtentScope:
        scope = ExtentScope(body)
        if report:
            for name, span in scope.conflicts:
                self.error(path, span, f"cannot rebind the extent of '{name}' in this scope")
        return scope

    def _record_extent(self, expr: A.Expr, name: str, source: str, path: str, report: bool) -> None:
        if self._extents.record(name, source) and report and expr is not self._extents.result:
            self.error(path, expr.span, f"cannot change the extent of '{name}' in this scope; use a fresh output index")

    def _check_distinct(self, axes: Sequence[str], path: str, span: A.Span, context: str) -> None:
        seen = set()
        for axis in axes:
            if axis in seen:
                self.error(path, span, f"{context} would merge independent indices named '{axis}'")
                return
            seen.add(axis)

    def _infer_call(self, expr: A.CallExpr, env: Dict[str, Shape], path: str, emit_errors: bool) -> Optional[Shape]:
        # Higher-order `grad{p}(loss)(pp, tk, y)`
        if isinstance(expr.callee, A.CallExpr) and self._is_grad_call(expr.callee):
            return self._infer_grad_apply(expr, env, path, emit_errors)

        in_dims: Optional[List[A.DimArg]] = None
        named_dims: List[Tuple[str, A.DimArg]] = []
        out_dims: Optional[List[A.DimArg]] = None
        callee = expr.callee
        if isinstance(callee, A.DimBind):
            if expr.positional and emit_errors:
                self.error(path, expr.span, "cannot combine positional '@' call with named index binding '{...}'")
            in_dims = callee.in_dims
            named_dims = list(callee.named_dims)
            out_dims = callee.out_dims
            callee = callee.callee

        if not isinstance(callee, A.Name):
            return None
        fname = callee.id

        # `grad{p}(fn)` returns a callable, handled when applied.
        if fname in ("grad", "value_and_grad"):
            return None

        # Explicit axis-tuple linearization: `ravel(s)` or `ravel(z, h, w)`.
        if fname == "ravel":
            pack_dims = getattr(self, "_cur_pack_dims", set())
            if len(expr.args) == 1 and isinstance(expr.args[0], A.Name):
                nm = expr.args[0].id
                if nm not in pack_dims and emit_errors:
                    self.error(
                        path,
                        expr.span,
                        f"'ravel({nm})' expects an ordered index tuple (declared '[({nm}) ...]') or multiple indices",
                    )
                return Shape((nm,), "int")
            if len(expr.args) > 1:
                axes: List[str] = []
                for a in expr.args:
                    if isinstance(a, A.Name):
                        axes.append(a.id)
                    elif emit_errors:
                        self.error(path, a.span, "ravel(...) arguments must be index names")
                return Shape(_dedup(axes), "int")
            if emit_errors:
                self.error(path, expr.span, "ravel(...) expects an index tuple or index names")
            return Shape((), "int")

        arg_shapes = [self._infer_expr(a, env, path, emit_errors) for a in expr.args]

        # Compile-time function parameter call (`f{p=v}(xb, w)` inside `blocked(f(x[p], w), ...)`).
        if fname in env and env[fname].elem == "__fn_param":
            if arg_shapes and arg_shapes[0] is not None:
                return arg_shapes[0]
            return Shape((), "float", has_ellipsis=True)

        # Builtin scalar math functions: `exp(x)`, `sqrt(x)`, `stopgrad(x)`
        if fname in BUILTIN_SCALAR_FNS:
            axes: List[str] = []
            elem = "float"
            has_ell = False
            for sh in arg_shapes:
                if sh is not None:
                    axes.extend(sh.axes)
                    has_ell = has_ell or sh.has_ellipsis
                    if fname == "stopgrad":
                        elem = sh.elem
            return Shape(_dedup(axes), elem, has_ellipsis=has_ell)

        # Builtin reduction called with parens: `sum{i}(x)`, `max(x)`
        if fname in BUILTIN_REDUCE_FNS and fname not in self.funcs:
            if not arg_shapes or arg_shapes[0] is None:
                return Shape((), "float")
            base = arg_shapes[0]
            if emit_errors:
                self._check_record_op(fname, base.elem, "", path, expr.span)
            if in_dims is not None:
                red: List[str] = []
                for d in in_dims:
                    red.extend(_expand_dim_arg(d))
                result = Shape(tuple(a for a in base.axes if a not in set(red)), base.elem, has_ellipsis=base.has_ellipsis)
                return self._reduction(red, result, emit_errors)
            return Shape((), base.elem, has_ellipsis=base.has_ellipsis)

        # User-defined function or first-class dim-bound function alias (`upd = up{...}`)
        alias_hit = self._resolve_func_alias(fname) if fname in self.func_aliases else None
        if alias_hit is not None:
            finfo, alias_in, alias_named, alias_out = alias_hit
            if in_dims is None or (len(in_dims) == 0 and not named_dims):
                in_dims = alias_in
            named_dims = list(alias_named) + named_dims
            if out_dims is None:
                out_dims = alias_out
        elif fname in self.funcs:
            finfo = self.funcs[fname]
        else:
            if emit_errors:
                self.error(path, callee.span, f"unknown function '{fname}'")
            return None

        if len(expr.args) != len(finfo.node.params):
            if emit_errors:
                self.error(path, expr.span, f"'{fname}' expects {len(finfo.node.params)} arg(s), got {len(expr.args)}")
            return finfo.return_shape

        # Build dim mapping: fn_local_dim -> list of caller axes.
        # Supports positional (`softmax{t}`), named (`dconv{p=o}`), or `-> out_dims` (`upconv{-> p}`).
        dim_map: Dict[str, List[str]] = {local: [local] for local in finfo.in_dims}
        if in_dims is not None and len(in_dims) > 0:
            if len(in_dims) != len(finfo.in_dims) and not named_dims:
                if emit_errors:
                    self.error(
                        path,
                        expr.span,
                        f"'{fname}' expects {len(finfo.in_dims)} index arg(s) ({' '.join(finfo.in_dims)}), got {len(in_dims)}",
                    )
            for local, caller in zip(finfo.in_dims, in_dims):
                dim_map[local] = _expand_dim_arg(caller)
        for slot, caller in named_dims:
            if slot not in finfo.in_dims:
                if emit_errors:
                    self.error(
                        path,
                        expr.span,
                        f"'{fname}' has no index slot '{slot}' (available: {' '.join(finfo.in_dims)})",
                    )
                continue
            dim_map[slot] = _expand_dim_arg(caller)

        if any(sh and sh.has_anonymous() for sh in arg_shapes):
            explicit = set(finfo.in_dims[:len(in_dims or [])]) | {slot for slot, _ in named_dims}
            if not self._bind_slices(expr, finfo, arg_shapes, dim_map, explicit, path, emit_errors):
                return None
        if emit_errors:
            for local, want_dom in finfo.param_domains.items():
                mapped = dim_map.get(local, [])
                if len(mapped) == 1:
                    got_dom = self._domain_of(mapped[0], path)
                    if got_dom and got_dom != want_dom:
                        self.error(
                            path,
                            expr.span,
                            f"call to '{fname}': index '{mapped[0]}' has domain '{got_dom}', expected '{want_dom}'",
                        )

        # Check each argument's element/record type, expected axes, and opt-in `...` broadcasting.
        extra_axes: List[str] = []
        for param, (p_axes, has_ell, p_elem), ash in zip(finfo.node.params, finfo.param_shapes, arg_shapes):
            if ash is None:
                continue
            if emit_errors:
                if (p_elem in self.types or p_elem in self.numeric) and ash.elem != p_elem:
                    self.error(
                        path,
                        expr.span,
                        f"call to '{fname}': argument for '{param.name}' has type '{ash.elem}', expected '{p_elem}'",
                    )
                elif (
                    ash.elem in self.types
                    and p_elem in PRIMITIVE_TYPES
                    and (param.type_expr is not None or param.shape is not None)
                ):
                    self.error(
                        path,
                        expr.span,
                        f"call to '{fname}': argument for '{param.name}' has type '{ash.elem}', expected '{p_elem}'",
                    )
                else:
                    ix_ax = _ix_target(p_elem)
                    if ix_ax is not None:
                        mapped = dim_map.get(ix_ax, [])
                        if len(mapped) == 1:
                            self._check_ix(mapped[0], ash.elem, path, expr.span)
                            want_dom = self._domain_of(mapped[0], path)
                            got_dom = self._elem_domain(ash.elem, path)
                            if want_dom and got_dom and want_dom != got_dom:
                                self.error(
                                    path,
                                    expr.span,
                                    f"call to '{fname}': argument for '{param.name}' has domain '{got_dom}', expected '{want_dom}'",
                                )
                    else:
                        want_dom = self._elem_domain(p_elem, path)
                        if want_dom:
                            got_dom = self._elem_domain(ash.elem, path)
                            if got_dom and got_dom != want_dom:
                                self.error(
                                    path,
                                    expr.span,
                                    f"call to '{fname}': argument for '{param.name}' has domain '{got_dom}', expected '{want_dom}'",
                                )
            expected: List[str] = []
            for a in p_axes:
                expected.extend(dim_map.get(a, [a]))
            if emit_errors:
                self._check_distinct(expected, path, expr.span, f"argument '{param.name}'")
            exp_set = set(expected)
            missing = [a for a in expected if a not in ash.axes]
            if missing and emit_errors:
                self.error(
                    path,
                    expr.span,
                    f"call to '{fname}': argument for '{param.name}' ([{' '.join(ash.axes)}]) lacks expected index '{missing[0]}'",
                )
            extras = [a for a in ash.axes if a not in exp_set]
            # A lexical iteration supplies these coordinates. Only remaining
            # free axes require the parameter to opt into broadcasting.
            free = [a for a in extras if a not in self._bound]
            if free and not has_ell:
                if emit_errors:
                    self.error(
                        path,
                        expr.span,
                        f"call to '{fname}': argument for '{param.name}' has extra index/indices [{ ' '.join(free) }], "
                        f"but '{param.name}' does not opt in to broadcasting with '...'",
                    )
            extra_axes.extend(extras)

        # Compute output axes.
        call_has_ell = any(ash.has_ellipsis for ash in arg_shapes if ash is not None)
        if emit_errors:
            mapping = {**dim_map, "...": list(_dedup(extra_axes)) + (["..."] if call_has_ell else [])}
            self._reduction_calls.append(ReductionCall(self._current_func, finfo, mapping,
                                                       self._parents, path, expr))
        ret = finfo.return_shape
        if ret is None:
            return Shape(_dedup(extra_axes), "float", has_ellipsis=call_has_ell)

        if ret.sub_shapes is not None:
            mapped_subs: List[Shape] = []
            for sub in ret.sub_shapes:
                sub_out: List[str] = []
                for a in sub.axes:
                    sub_out.extend(dim_map.get(a, [a]))
                if emit_errors:
                    self._check_distinct(list(_dedup(extra_axes)) + sub_out, path, expr.span, f"result of '{fname}'")
                mapped_subs.append(Shape(_dedup(extra_axes + sub_out), sub.elem, has_ellipsis=call_has_ell))
            return Shape(_dedup(extra_axes), "(" + ", ".join(s.format() for s in mapped_subs) + ")", sub_shapes=tuple(mapped_subs), has_ellipsis=call_has_ell)

        if out_dims is not None:
            if len(out_dims) > len(ret.axes) and emit_errors:
                self.error(
                    path,
                    expr.span,
                    f"'{fname}' returns {len(ret.axes)} index/indices ({' '.join(ret.axes)}), got {len(out_dims)} after '->'",
                )
            out_axes: List[str] = []
            for idx_o, a in enumerate(ret.axes):
                if idx_o < len(out_dims):
                    names = _expand_dim_arg(out_dims[idx_o])
                    if emit_errors and a in finfo.pack_dims and len(names) != len(dim_map[a]):
                        self.error(path, expr.span, f"ordered tuple '{a}' needs {len(dim_map[a])} output names")
                    out_axes.extend(names)
                else:
                    out_axes.extend(dim_map.get(a, [a]))
        else:
            out_axes = []
            for a in ret.axes:
                out_axes.extend(dim_map.get(a, [a]))

        for i, axis in enumerate(ret.axes):
            targets = (_expand_dim_arg(out_dims[i]) if out_dims and i < len(out_dims)
                       else dim_map.get(axis, [axis]))
            if axis in dim_map and not finfo.resized_from.get(axis):
                for source, target in zip(dim_map[axis], targets):
                    if source != target:
                        for origin in sorted(self._extents.derived.get(source, ())):
                            self._record_extent(expr, target, origin, path, emit_errors)
            for origin in sorted(finfo.resized_from.get(axis, ())):
                sources = dim_map[origin]
                for j, target in enumerate(targets):
                    # Ordered tuples transform each component independently.
                    inputs = [sources[j]] if len(sources) == len(targets) else sources
                    for source in inputs:
                        self._record_extent(expr, target, source, path, emit_errors)

        # Result element type: for polymorphic functions like `ema(ea, sa, mo)`, propagate struct elem from generic arg 0.
        ret_elem = ret.elem
        # The element references an input extent, independently of the result axes.
        target = _ix_target(ret_elem)
        if target in dim_map and len(dim_map[target]) == 1:
            ret_elem = "&" + dim_map[target][0]
        if (
            ret_elem == "float"
            and finfo.node.return_type is None
            and finfo.node.params
            and finfo.node.params[0].type_expr is None
            and finfo.node.params[0].shape is None
            and arg_shapes
            and arg_shapes[0] is not None
            and arg_shapes[0].elem in self.types
        ):
            ret_elem = arg_shapes[0].elem

        if emit_errors:
            self._check_distinct(list(_dedup(extra_axes)) + out_axes, path, expr.span, f"result of '{fname}'")
        return Shape(_dedup(extra_axes + out_axes), ret_elem, has_ellipsis=call_has_ell)

    def _is_grad_call(self, call: A.CallExpr) -> bool:
        c = call.callee
        if isinstance(c, A.DimBind):
            c = c.callee
        return isinstance(c, A.Name) and c.id in ("grad", "value_and_grad")

    def _infer_grad_apply(self, expr: A.CallExpr, env: Dict[str, Shape], path: str, emit_errors: bool) -> Optional[Shape]:
        grad_call = expr.callee
        assert isinstance(grad_call, A.CallExpr)
        if not grad_call.args or not isinstance(grad_call.args[0], A.Name):
            return None
        target_fn = self.funcs.get(grad_call.args[0].id)
        if target_fn is None:
            if emit_errors:
                self.error(path, grad_call.args[0].span, f"unknown function '{grad_call.args[0].id}' in grad")
            return None
        op, i = grad_call.callee, 0
        if isinstance(op, A.DimBind):
            names = [p.name for p in target_fn.node.params]
            wrt_name = op.in_dims[0].name if op.in_dims else names[0]
            if wrt_name not in names:
                if emit_errors:
                    self.error(path, op.span, f"'{target_fn.node.name}' has no parameter '{wrt_name}'")
                return None
            op, i = op.callee, names.index(wrt_name)
        ret = target_fn.return_shape or Shape((), "float")
        if emit_errors and (ret.axes or ret.sub_shapes or ret.elem in self.types):
            self.error(path, expr.span, f"{op.id} requires a scalar loss")
        # The arguments follow the rules for calling the loss. Extra indices map the whole gradient.
        loss = self._infer_call(replace(expr, callee=grad_call.args[0]), env, path, emit_errors)
        arg = self._infer_expr(expr.args[i], env, path, False) if i < len(expr.args) else None
        if loss is None or arg is None:
            return None
        grad = replace(arg, axes=_dedup(loss.axes + arg.axes), has_ellipsis=loss.has_ellipsis or arg.has_ellipsis)
        if op.id == "grad":
            return grad
        return Shape(loss.axes, f"({loss.format()}, {grad.format()})", sub_shapes=(loss, grad), has_ellipsis=loss.has_ellipsis)

    def _check_record_op(self, op, left, right, path, span):
        # Fieldwise operations return the same record. Every leaf must
        # support the operation and retain its declared element type.
        record = left if left in self.types else right
        if record not in self.types:
            return
        scalar = right if left == record else left
        seen = set()

        def check(elem, field):
            if elem in self.types:
                if elem in seen:
                    return True
                seen.add(elem)
                return all(check(f.elem, f"{field}.{name}") for name, f in self.types[elem].fields.items())
            other = elem if scalar in ("", record) else scalar
            base, arg = self.numeric.get(elem, elem), self.numeric.get(other, other)
            mismatch = elem != other and elem in self.numeric and other in self.numeric
            widen = base == "int" and (arg == "float" or op in ("/", "mean", "lse", "var"))
            mask = arg == "bool" and op in ("+", "-", "*")
            numeric = base in ("int", "float") and (arg in ("int", "float") or mask)
            if numeric and op != "not" and not mismatch and not widen:
                return True
            a, b = (elem, other) if left == record else (other, elem)
            operands = f"{a} {op} {b}" if right else f"{op} {elem}"
            self.error(path, span, f"cannot apply '{op}' to {record}: field {field} requires {operands} to return {elem}")
            return False

        check(record, record)

    def _operator_elem(self, left, right, path, span, report, op=None):
        if report and left.elem in self.types and right.elem in self.types and left.elem != right.elem:
            self.error(path, span, f"incompatible record types '{left.elem}' and '{right.elem}'")
        elif report and op:
            self._check_record_op(op, left.elem, right.elem, path, span)
        return self._combine_elem(left.elem, right.elem)

    def _combine_elem(self, a: str, b: str) -> str:
        if a in self.types:
            return a
        if b in self.types:
            return b
        if a == "float" or b == "float":
            return "float"
        if a == "int" or b == "int" or (a == "bool" and b == "bool"):
            return "int"
        return a


def analyze(files: List[Tuple[str, str]], *, parse_file=parse) -> Analysis:
    programs: List[A.Program] = []
    parse_diags: List[Diag] = []
    for path, src in files:
        prog, errs = parse_file(src, path)
        programs.append(prog)
        for e in errs:
            parse_diags.append(Diag(path, e.line, e.col, e.col + 1, "error", e.message))
    return Checker(programs, parse_diags).run()
