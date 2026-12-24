"""Track the input extents used to derive new indices across call boundaries."""

from __future__ import annotations

from typing import Dict, List, Set

from . import ast as A


def _size_refs(expr: A.Expr, values: Dict[str, Set[str]]) -> Set[str]:
    """Follow explicit size reads through expressions and earlier value bindings."""
    if isinstance(expr, A.SizeExpr) and isinstance(expr.expr, A.Name):
        return {expr.expr.id}
    if isinstance(expr, A.Name):
        return values.get(expr.id, set())
    if isinstance(expr, (A.Binary, A.Contract)):
        return _size_refs(expr.left, values) | _size_refs(expr.right, values)
    if isinstance(expr, A.Unary):
        return _size_refs(expr.operand, values)
    if isinstance(expr, A.Block):
        local = dict(values)
        for b in expr.bindings:
            local[b.name] = _size_refs(b.init, local)
        return _size_refs(expr.result, local)
    if isinstance(expr, (A.ReduceExpr, A.Broadcast)):
        return _size_refs(expr.body, values)
    if isinstance(expr, A.AxisOp):
        return _size_refs(expr.tensor, values)
    if isinstance(expr, A.MemberExpr):
        return _size_refs(expr.obj, values)
    if isinstance(expr, A.IndexExpr):
        children = [expr.tensor, *(item.expr for item in expr.items)]
    elif isinstance(expr, A.IfExpr):
        children = [expr.cond, expr.then_expr, expr.else_expr]
    elif isinstance(expr, A.CallExpr):
        children = expr.args
    else:
        return set()
    return set().union(*(_size_refs(child, values) for child in children))


class ExtentScope:
    def __init__(self, body: List[A.Stmt]):
        # A selected extent is identified by its source and parent substitutions.
        self.location: A.Span | None = None
        self.index_values: Dict[tuple, str] = {}
        self.selections: Dict[str, tuple] = {}
        self.references: Dict[str, List[str]] = {}
        self.reported_cycles: Set[str] = set()
        self.assignments: Dict[str, A.AssignStmt] = {}
        self.early_reads = {}  # Name -> shape seen before its assignment in this scope.
        self.derived: Dict[str, Set[str]] = {}
        self.bounds: Set[str] = set()
        self.conflicts: List[tuple[str, A.Span]] = []
        self.result = body[-1].expr if body and isinstance(body[-1], A.ExprStmt) else None
        values: Dict[str, Set[str]] = {}
        for stmt in body:
            if isinstance(stmt, A.DomainDecl) and stmt.size_expr is not None:
                for name in stmt.names:
                    self._bound(name, stmt.size_expr, values)
            elif isinstance(stmt, A.AssignStmt) and isinstance(stmt.target, A.Name):
                values[stmt.target.id] = _size_refs(stmt.value, values)

    def cycle(self, root: str, parents: Dict[str, tuple]) -> List[str]:
        """Find a path back to root through parent axes and explicit size reads."""
        seen = set()
        path = []

        def visit(axis: str) -> bool:
            if axis == root and path:
                path.append(axis)
                return True
            if axis in seen:
                return False
            seen.add(axis)
            path.append(axis)
            for dep in (*parents.get(axis, ()), *self.references.get(axis, ())):
                if visit(dep):
                    return True
            path.pop()
            return False

        return path if visit(root) else []

    def selector(self, expr: A.Expr) -> tuple:
        if isinstance(expr, A.Name):
            return ("binding", expr.id, id(self.assignments.get(expr.id)))
        if isinstance(expr, A.Num):
            return ("literal", expr.text)
        # Never assume separately computed selectors agree.
        return ("expression", id(expr))

    def _bound(self, name: str, bound: A.Expr, values: Dict[str, Set[str]]) -> None:
        refs = sorted(_size_refs(bound, values))
        self.references[name] = refs
        if name in self.bounds:
            self.conflicts.append((name, bound.span))
        self.bounds.add(name)
        # A direct copy of |i| preserves the extent.
        if not isinstance(bound, A.SizeExpr):
            for source in refs:
                self.record(name, source)

    def unrelated(self, name: str, sources: List[str]) -> str:
        """Origins of an earlier length called `name` that shares none with these sources."""
        old = self.derived.get(name, set()) - {name}
        new = set(sources).union(*(self.derived.get(s, ()) for s in sources))
        return " and ".join(sorted(old)) if sources and name not in new and not old & new else ""

    def record(self, name: str, source: str) -> bool:
        # A path back through a different index can be a constraint
        # (e.g. upsampling to an existing skip tensor's resolution).
        origins = {source} | (self.derived.get(source, set()) - {name})
        self.derived.setdefault(name, set()).update(origins)
        return name == source
