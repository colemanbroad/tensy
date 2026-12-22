"""Binding identity within one checked snapshot. Locations use zero-based rows and columns."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Optional

from . import ast as A
from .bindings import nodes
from .infer import Analysis, Shape

Location = tuple[str, int, int, int]


@dataclass(frozen=True)
class Binding:
    name: str
    kind: str
    definition: Location
    shape: Optional[Shape] = None
    owner: str = ""
    parents: tuple[str, ...] = ()
    contractions: tuple[str, ...] = ()
    use_shape: Optional[Shape] = None


def extent_at(analysis, path, name, line):
    # Prefer the step's scalar binding over a weight rename in the enclosing loop.
    best = None
    for binding in analysis.extent_defs.get((path, name), ()):
        scope = binding.scope
        if scope and not scope.line <= line <= scope.end_line:
            continue
        if binding.inferred and line < binding.site.line:
            if binding.selection or not scope or line != scope.line:
                continue
        if not best or not best.scope or (scope and scope.line >= best.scope.line):
            best = binding
    return best


def _targets(expr):
    if isinstance(expr, A.Name):
        yield expr
    elif isinstance(expr, A.TupleExpr):
        for item in expr.items:
            yield from _targets(item)
    elif isinstance(expr, A.IndexExpr):
        yield from _targets(expr.tensor)


class SymbolIndex:
    """Keep use sites and reverse edges together so navigation and edits agree."""

    def __init__(self, analysis: Analysis):
        self._analysis = analysis
        self._rows = defaultdict(list)
        self._refs = defaultdict(list)
        self._pending = {p.path: p for p in analysis.programs}
        self._tokens = defaultdict(list)
        for prog in analysis.programs:
            for token in prog.identifiers:
                self._tokens[prog.path, token.line].append(token)
        self._fields = {}
        self._globals = {}
        for name, info in analysis.types.items():
            for decl in info.node.fields:
                for field in decl.names:
                    site = self._site(info.path, decl.span, field)
                    self._fields[name, field] = Binding(field, "field", site, info.fields[field], name)
        for path, defs in analysis.defs_by_file.items():
            for name, (stmt, kind) in defs.items():
                shape = analysis.globals_by_file[path].get(name)
                if kind == "func" and name in analysis.funcs:
                    shape = analysis.funcs[name].return_shape
                self._globals[path, name] = Binding(name, kind, self._site(path, stmt.span, name), shape)

    def _ensure(self, path):
        prog = self._pending.pop(path, None)
        if prog:
            self._file(prog)

    def _site(self, path, span, name):
        col = next((t.col for t in self._tokens[path, span.line]
                    if t.col >= span.col and t.value == name), span.col)
        return path, span.line - 1, col, col + len(name)

    def _file(self, prog):
        an, path = self._analysis, prog.path
        fields = dict(prog.field_labels)
        reads = {}
        locals_by_row = {}
        indices = {}
        implicit = {}
        file_indices = {}
        wildcards = set()
        explicit = {}
        for stmt in prog.stmts:
            if isinstance(stmt, A.TypeDef):
                for decl in stmt.fields:
                    for name in decl.names:
                        _, row, col, _ = self._site(path, decl.span, name)
                        fields[row + 1, col] = stmt.name
            if isinstance(stmt, A.FuncDef) and stmt.name in an.funcs:
                fn = an.funcs[stmt.name]
                scope = {}
                for param, (axes, ell, elem) in zip(stmt.params, fn.param_shapes):
                    site = self._site(path, param.span, param.name)
                    scope[param.name] = Binding(param.name, "parameter", site,
                                                Shape(axes, elem, has_ellipsis=ell), stmt.name)
                for item in nodes(stmt.params):
                    if isinstance(item, A.AxisItem) and item.kind == "ident":
                        site = self._site(path, item.span, item.name)
                        indices.setdefault((stmt.name, item.name),
                                           Binding(item.name, "index parameter", site, Shape((), "int"), stmt.name))
                self._block(path, fn, stmt.span, stmt.body, scope, locals_by_row, explicit)
            # An undeclared axis in a record or expression has no separate
            # declaration. Its first written occurrence anchors navigation.
            names = set()
            for expr in nodes(stmt):
                if isinstance(expr, A.MemberExpr):
                    key = expr.span.end_line, expr.span.end_col - len(expr.attr)
                    receiver = an.expr_shapes.get(id(expr.obj))
                    fields[key] = receiver.elem if receiver else ""
                    # Projection inherits any remaining outer axes of the record.
                    if id(expr) in an.expr_shapes:
                        reads[key] = an.expr_shapes[id(expr)]
                elif isinstance(expr, (A.Name, A.SizeExpr)) and (
                        id(expr) in an.vector_shapes or id(expr) in an.step_axes):
                    span = expr.expr.span if isinstance(expr, A.SizeExpr) else expr.span
                    reads[span.line, span.col] = an.expr_shapes[id(expr)]
                elif isinstance(expr, A.ReduceExpr):
                    axes = {a for d in expr.dims for a in d.expand()}
                    if "*" in axes:
                        for member in nodes(expr.body):
                            if isinstance(member, A.MemberExpr) and member.attr in axes:
                                wildcards.add((member.span.end_line, member.span.end_col - len(member.attr)))
                elif isinstance(expr, A.LoopExpr):
                    names.add(expr.axis_var)
                elif isinstance(expr, (A.AxisItem, A.DimArg)) and expr.kind == "ident":
                    names.add(expr.name)
                elif isinstance(expr, A.TypeExpr) and isinstance(expr.elem, str) and expr.elem.startswith("&"):
                    names.add(expr.elem[1:])
                elif isinstance(expr, (A.Contract, A.Broadcast)):
                    names.update(expr.axes)
                elif isinstance(expr, A.SizeExpr) and isinstance(expr.expr, A.Name):
                    names.add(expr.expr.id)
            scoped = isinstance(stmt, (A.FuncDef, A.TypeDef))
            owner, bindings = (stmt.name, {}) if scoped else ("", file_indices)
            for line in range(stmt.span.line, stmt.span.end_line + 1):
                implicit[line] = owner, names, bindings

        for token in prog.identifiers:
            name, line, col = token.value, token.line, token.col
            key = line, col
            scope, fn = locals_by_row.get(line, ({}, None))
            if key in explicit:
                symbol = explicit[key]
            elif key in fields and key not in wildcards:
                symbol = self._fields.get((fields[key], name))
            else:
                axis = prog.axis_reads.get(key, (name,))[0]
                symbol = self._resolve(path, line, axis, scope, fn, indices)
                if symbol is None and line in implicit:
                    owner, names, local_indices = implicit[line]
                    if axis in names:
                        if axis not in local_indices and axis == name:
                            site = path, line - 1, col, token.end_col
                            local_indices[axis] = Binding(axis, "implicit index", site, Shape((), "int"), owner)
                        symbol = local_indices.get(axis)
            if symbol:
                if key in reads:
                    symbol = replace(symbol, use_shape=reads[key])
                loc = path, line - 1, col, token.end_col
                self._rows[path, line - 1].append((loc, symbol))
                self._refs[symbol.definition, symbol.name].append(loc)

    def _block(self, path, fn, span, stmts, scope, rows, explicit):
        # A loop's initializers see the outer environment. Its body sees the carry.
        for line in range(span.line, span.end_line + 1):
            rows[line] = scope, fn
        for stmt in stmts:
            if isinstance(stmt, A.AssignStmt):
                value = stmt.value
                contracted = tuple(dict.fromkeys(a for n in nodes(value) if isinstance(n, A.Contract)
                                                 for a in n.axes)) if not isinstance(value, A.LoopExpr) else ()
                for target in _targets(stmt.target):
                    site = self._site(path, target.span, target.id)
                    shape = self._analysis.expr_shapes.get(id(value)) if target is stmt.target else None
                    scope[target.id] = Binding(target.id, "local", site, shape or fn.local_shapes.get(target.id),
                                               fn.node.name, contractions=contracted)
            elif isinstance(stmt, A.ExprStmt):
                value = stmt.expr
            elif isinstance(stmt, (A.TypeDecl, A.DomainDecl)):
                for name in stmt.names:
                    scope[name] = Binding(name, "local", self._site(path, stmt.span, name),
                                          fn.local_shapes.get(name), fn.node.name)
                continue
            else:
                continue
            if isinstance(value, A.LoopExpr) and value.body:
                inner = scope.copy()
                if value.bound is not None or value.mode == "of":
                    site = self._site(path, value.span, value.axis_var)
                    axis = Binding(value.axis_var, "index", site, Shape((), "int"), fn.node.name)
                    inner[value.axis_var] = axis
                    explicit[site[1] + 1, site[2]] = axis
                for bind in value.binds:
                    site = self._site(path, bind.span, bind.name)
                    shape = self._analysis.expr_shapes.get(id(bind.init))
                    if shape and value.span in fn.scan_axes:
                        shape = replace(shape, axes=fn.scan_axes[value.span])
                    carry = Binding(bind.name, "local", site, shape, fn.node.name)
                    inner[bind.name] = carry
                    explicit[site[1] + 1, site[2]] = carry
                self._block(path, fn, A.Span(value.body[0].span.line, 0, value.span.end_line, 0),
                            value.body, inner, rows, explicit)

    def _resolve(self, path, line, name, scope, fn, indices):
        an = self._analysis
        extent = extent_at(an, path, name, line)
        if extent:
            if extent.inferred:
                span = extent.site
                end = span.end_col if span.line == span.end_line else span.col + 1
                site = path, span.line - 1, span.col, end
            else:
                site = self._site(path, extent.site, name)
            shape = Shape(extent.parents, extent.numeric_type or extent.index_domain or "int")
            return Binding(name, "index", site, shape, parents=extent.parents)
        if name in scope:
            return scope[name]
        global_ = self._globals.get((path, name))
        if global_ and global_.kind == "index":
            return global_
        if fn and (fn.node.name, name) in indices:
            return indices[fn.node.name, name]
        if global_:
            return global_
        for table in (an.funcs, an.types, an.func_aliases):
            if name in table:
                return self._globals.get((table[name].path, name))

    def at(self, path, row, col):
        """Return the use location and its declaration, or None off an identifier."""
        self._ensure(path)
        return next(((loc, sym) for loc, sym in self._rows.get((path, row), ())
                     if loc[2] <= col < loc[3]), None)

    def references(self, binding, include_declaration=True, path=None):
        if path is not None:
            self._ensure(path)
        elif binding.kind in ("func", "func_alias", "type", "field"):
            for sibling in list(self._pending):
                self._ensure(sibling)
        else:
            self._ensure(binding.definition[0])
        return sorted(loc for loc in self._refs[binding.definition, binding.name]
                      if (path is None or loc[0] == path)
                      and (include_declaration or loc != binding.definition))
