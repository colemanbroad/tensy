"""Resolve numeric declarations and lexical coordinate scopes before inference."""
from dataclasses import fields, is_dataclass, replace

from . import ast as A
from .parser import ParseError


NUMERIC = {"float", "int"}
UNNAMED_INDEX = "name the index to select, as in x[i=0]. Use a conditional to mask entries"


def literal(value):
    if isinstance(value, A.Num):
        return value.text
    if isinstance(value, A.Unary) and value.op == "-" and isinstance(value.operand, A.Num):
        return "-" + value.operand.text
    return None


def nodes(n):
    yield n
    if is_dataclass(n):
        for f in fields(n):
            yield from nodes(getattr(n, f.name))
    elif isinstance(n, (list, tuple)):
        for child in n:
            yield from nodes(child)


def resolve(program, errors):
    def ref_target(ty):
        if ty and isinstance(ty.elem, str) and ty.elem.startswith("&"):
            return ty.elem[1:]

    def reduced(n):
        return tuple(a for d in n.dims if d.kind in ("tuple", "ident") for a in d.expand())

    def error(node, msg):
        errors.append(ParseError(node.span.line, node.span.col, msg))

    bases = {}
    for s in program.stmts:
        if isinstance(s, A.TypeDef) and s.base:
            if s.base not in NUMERIC or s.name in NUMERIC or s.name in bases:
                error(s, "expected a fresh nominal type with a numeric base")
            bases[s.name] = s.base

    def typed(v, facts):
        """Check literal rank, representation and per-parent coordinate bounds."""
        ty = v.ty
        dims = ty.shape.flat_items if ty.shape else []
        ref = ty.elem.startswith("&")
        elem = ty.elem
        if ref:
            elem, parents, bounds = facts.get(ty.elem[1:], ("", (), None))
            if bases.get(elem, elem) != "int":
                error(v, "expected an integer reference target")
            if len(parents) == len(dims) == 1 and dims[0].kind == "number":
                size = facts.get(parents[0], (None, None, None))[2]
                if size == dims[0].name:
                    dims[0].kind, dims[0].name = "ident", parents[0]
            if any(a not in [d.name for d in dims] for a in parents):
                error(v, f"reference {ty.elem} requires parent {parents}")
        v.storage = bases.get(elem, elem)
        if v.storage not in NUMERIC:
            error(v, f"expected numeric type, got {elem}")
            return None
        vector = isinstance(v.value, list)
        data = v.value if vector else literal(v.value)
        if data is not None:
            if len(dims) != int(vector):
                error(v, "literal rank disagrees with declared shape")
            if vector and dims:
                d = dims[0]
                size = d.name if d.kind == "number" else facts.get(d.name, (None, None, None))[2]
                if size is not None and str(len(data)) != size:
                    error(v, f"expected {size} elements, got {len(data)}")
            for i, x in enumerate(data if vector else [data]):
                if v.storage.startswith("f"):
                    continue
                if not x.removeprefix("-").isdigit() or len(x) > 21 or not -(1 << 63) <= int(x) < 1 << 63:
                    error(v, f"{x} out of range for {v.storage}")
                elif ref:
                    limit = (bounds[i] if i < len(bounds) else None) if isinstance(bounds, list) else bounds
                    if not limit or not limit.isdigit() or not 0 <= int(x) < int(limit):
                        error(v, f"invalid {ty.elem} coordinate {x} at row {i} (length {limit})")
        return ty.elem, tuple(d.name for d in dims), data

    # Each fact records the declared element, named axes and literal values if known.
    def scope(stmts, outer, fn=None):
        params = fn.params if fn else ()
        facts = outer.copy()
        axes = set()
        def collect_shape(shape):
            if shape:
                for a in shape.flat_items:
                    if a.kind == "ident":
                        axes.add(a.name)
                    elif a.kind == "tuple" and len(a.items) == 1:
                        axes.add(a.items[0].name)
        for p in params:
            collect_shape(p.shape or (p.type_expr and p.type_expr.shape))
            if target := ref_target(p.type_expr):
                axes.add(target)
        if fn and fn.return_type:
            collect_shape(fn.return_type.shape)
        definitions = {p.name: 0 for p in params}

        selections = set()
        if stmts is program.stmts:
            # A global length may be used only by a nested function.
            globals_ = {s.target.id for s in stmts if isinstance(s, A.AssignStmt) and isinstance(s.target, A.Name)}
            for item in nodes(stmts) if globals_ else ():
                if isinstance(item, A.AxisItem) and item.name in globals_:
                    axes.add(item.name)
                if isinstance(item, A.TypeExpr) and (target := ref_target(item)) in globals_:
                    axes.add(target)
                if isinstance(item, A.LoopExpr) and item.axis_var in globals_:
                    axes.add(item.axis_var)
                if isinstance(item, A.AssignStmt) and isinstance(item.target, A.IndexExpr):
                    axes.update(i.expr.id for i in item.target.items if isinstance(i.expr, A.Name) and i.expr.id in globals_)
                if isinstance(item, A.Comprehension):
                    axes.update(globals_.intersection(item.axes))
                if isinstance(item, A.ReduceExpr):
                    axes.update(globals_.intersection(reduced(item)))

        def collect(n):
            if isinstance(n, A.TypeDef):
                for d in n.fields:
                    if d.type_expr.shape:
                        axes.update(a.name for a in d.type_expr.shape.flat_items if a.name in globals_)
                return
            if isinstance(n, A.FuncDef):
                return
            if isinstance(n, A.AxisItem) and n.kind == "ident":
                axes.add(n.name)
            if isinstance(n, A.TypeExpr) and (target := ref_target(n)):
                axes.add(target)

            if isinstance(n, A.CallExpr) and fn:
                target = n.callee
                if isinstance(target, A.Name) and target.id == "ravel":
                    axes.update(a.id for a in n.args if isinstance(a, A.Name))
                if isinstance(target, A.DimBind):
                    if isinstance(target.callee, A.Name) and target.callee.id not in ("grad", "value_and_grad"):
                        for arg in target.in_dims + [d for _, d in target.named_dims]:
                            axes.update(arg.expand())
                    target = target.callee
                elif isinstance(target, A.CallExpr) and target.args:
                    # grad{p}(loss)(...) depends on the loss function.
                    target = target.args[0]
                if isinstance(target, A.Name):
                    fn.callees.append(target.id)
            if isinstance(n, A.Contract):
                axes.update(n.axes)
            if isinstance(n, A.IndexItem):
                if n.target:
                    axes.update(n.target.expand())
                else:
                    error(n, UNNAMED_INDEX)
            if isinstance(n, A.AxisOp):
                for op in n.ops:
                    axes.update(op.target.expand())
            if isinstance(n, A.LoopExpr) and n.bound is None:
                axes.add(n.axis_var)
            if isinstance(n, A.ReduceExpr):
                axes.update(reduced(n))
            if isinstance(n, A.Comprehension):
                axes.update(n.axes)
            if isinstance(n, A.AssignStmt):
                if isinstance(n.target, A.Name):
                    definitions.setdefault(n.target.id, n.span.line)
                elif isinstance(n.target, A.TupleExpr):
                    for item in n.target.items:
                        if isinstance(item, A.Name):
                            definitions.setdefault(item.id, n.span.line)
                elif isinstance(n.target, A.IndexExpr):
                    lhs = n.target
                    if (not isinstance(lhs.tensor, A.Name) or not lhs.items
                            or any(i.target or not isinstance(i.expr, A.Name) for i in lhs.items)):
                        error(lhs, "expected a tensor name and bare indices on the left")
                        return
                    dims = tuple(i.expr.id for i in lhs.items)
                    n.target = lhs.tensor
                    n.value = A.Comprehension(n.span, dims, dims, n.value)
                    definitions.setdefault(n.target.id, n.span.line)
            if is_dataclass(n):
                for f in fields(n):
                    collect(getattr(n, f.name))
            elif isinstance(n, list):
                for child in n:
                    collect(child)
        collect(stmts)
        axes.update(global_sizes - definitions.keys())
        # A scalar argument supplies its own length when used as an index.
        # Keep ordinary integers as values, including under JIT.
        for p in params:
            ty = p.type_expr
            if p.name in axes and ty and not ty.shape and isinstance(ty.elem, str):
                p.is_length = bases.get(ty.elem, ty.elem) == "int"
        lengths = {p.name for p in params if p.is_length}
        result = []
        initialized = lengths.copy()
        for s in stmts:
            if isinstance(s, A.TypeDecl) and isinstance(s.type_expr.elem, str):
                ty = s.type_expr
                if bases.get(ty.elem, ty.elem) == "int":
                    parents = ty.shape.flat_items if ty.shape else []
                    if any(d.kind != "ident" or d.domain for d in parents) or len({d.name for d in parents}) != len(parents):
                        error(s, "expected distinct parent names")
                    for name in s.names:
                        facts[name] = (ty.elem, tuple(a.name for a in ty.shape.flat_items) if ty.shape else (), None)
                    axes.update(s.names)
                    dom = A.Name(ty.span, ty.elem) if ty.elem in bases else None
                    s = A.DomainDecl(s.span, s.names, dom, numeric_type=ty.elem, extent_type=replace(ty, elem="int"))
            if isinstance(s, A.AssignStmt) and isinstance(s.target, A.Name):
                name, v = s.target.id, s.value
                if name in lengths:
                    error(s, f"cannot rebind input index '{name}'")
                if isinstance(v, A.Typed):
                    ty = v.ty
                    fact = typed(v, facts)
                    if not fact:
                        continue
                    facts[name] = fact
                    elem, dims, data = fact
                    initialized.add(name)
                    if name in axes:
                        if v.storage != "int" or elem.startswith("&"):
                            error(s, "expected integer lengths")
                        values = data if isinstance(data, list) else [data]
                        if any(x and x.startswith("-") and x != "-0" for x in values):
                            error(s, "length must be nonnegative")
                        dom = A.Name(ty.span, ty.elem) if ty.elem in bases else None
                        result.append(A.DomainDecl(s.span, [name], dom, numeric_type=ty.elem, size_expr=None if dims else v.value,
                                                   extent_type=replace(ty, elem="int") if dims else None))
                else:
                    if isinstance(v, A.IndexExpr) and isinstance(v.tensor, A.Name) and len(v.items) == 1:
                        source = facts.get(v.tensor.id)
                        dim = v.items[0].target
                        if source and source[2] is None and dim and dim.name in source[1]:
                            selections.add(name)
                            axes.add(name)
                    if name in facts and name not in outer and name in axes:
                        error(s, f"cannot rebind the extent of '{name}' in this scope")
                    if name in axes and (literal(v) or "").startswith("-"):
                        error(s, "length must be nonnegative")
                    facts[name] = ("int", (), literal(v))
            result.append(s)

        loop_vars = set()
        visible = set()
        def visit(n, bound):
            nonlocal visible
            if isinstance(n, A.Block):
                saved = visible
                visible = saved.copy()
                for b in n.bindings:
                    if b.name in bound:
                        error(b, f"cannot rebind coordinate '{b.name}'")
                    b.init = visit(b.init, bound)
                    visible.add(b.name)
                n.result = visit(n.result, bound)
                visible = saved
                return n
            if isinstance(n, A.SizeExpr):
                name = n.expr.id
                if bound.get(name) != name:
                    error(n, f"|{name}| needs a coordinate named {name}. Read {bound.get(name, name)} for the length outside its binder")
                return n
            if isinstance(n, (A.FuncDef, A.DomainDecl, A.TypeExpr, A.AxisItem, A.Span)):
                return n
            if isinstance(n, A.Name):
                if n.id in bound:
                    axis = bound[n.id]
                    program.axis_reads[n.span.line, n.span.col] = (axis, True)
                    # Ordered loops provide a scalar through their environment.
                    return replace(n, id=axis) if axis in loop_vars else A.Coordinate(n.span, axis)
                if n.id in visible:
                    return n
                if definitions.get(n.id, 0) >= n.span.line:
                    if fn:
                        fn.forward_reads = True
                    if bound and n.id not in axes:
                        error(n, f"'{n.id}' is not yet defined. Use scan for a recurrence")
                if ((n.id in global_sizes and n.id not in definitions)
                        or (n.id in axes - initialized and definitions.get(n.id) != 0)):
                    program.axis_reads[n.span.line, n.span.col] = (n.id, False)
                    return A.SizeExpr(n.span, n)
                return n
            if isinstance(n, (A.Comprehension, A.ReduceExpr)):
                comp = isinstance(n, A.Comprehension)
                dims = n.axes if comp else reduced(n)
                local = dict(zip(n.names if comp else dims, dims))
                if local.keys() & bound.keys() or set(dims).intersection(bound.values()):
                    error(n, "coordinate already bound")
                if any(k != a and (k in axes or k in definitions) for k, a in local.items()):
                    error(n, "coordinate alias hides an existing name")
                body = visit(n.body, bound | local)
                if comp:
                    return A.Broadcast(n.span, dims, body, n.packs)
                if dims and isinstance(body, A.Num):
                    body = A.Broadcast(n.span, dims, body)
                return replace(n, body=body)
            if isinstance(n, A.LoopExpr):
                loop_vars.add(n.axis_var)
                body = visit(n.body, bound | {n.axis_var: n.axis_var})
                loop_vars.discard(n.axis_var)
                return replace(n, bound=visit(n.bound, bound), binds=visit(n.binds, bound), body=body)
            if isinstance(n, A.AssignStmt):
                if isinstance(n.target, A.Name) and n.target.id in selections:
                    # Preserve the source identity for the gather substitution pass.
                    return replace(n, value=replace(n.value, items=visit(n.value.items, bound)))
                rhs = visit(n.value, bound)
                if isinstance(n.target, A.Name) and n.target.id in axes - initialized:
                    return A.DomainDecl(n.span, [n.target.id], None, size_expr=rhs)
                return replace(n, value=rhs)
            if isinstance(n, A.CallExpr):
                if isinstance(n.callee, A.Name) and n.callee.id == "ravel":
                    return n  # ravel takes index names, not their lengths.
                return replace(n, args=visit(n.args, bound))
            if isinstance(n, tuple):
                return tuple(visit(child, bound) for child in n)
            if isinstance(n, list):
                return [visit(child, bound) for child in n]
            if is_dataclass(n):
                return replace(n, **{f.name: visit(getattr(n, f.name), bound) for f in fields(n)})
            return n
        stmts[:] = visit(result, {})
        return facts

    global_sizes = set()
    facts = scope(program.stmts, {})
    global_sizes.update(name for s in program.stmts if isinstance(s, A.DomainDecl)
                        for name in s.names if not s.numeric_type or facts[name][2] is None)
    for fn in program.stmts:
        if isinstance(fn, A.FuncDef):
            scope(fn.body, facts, fn)
