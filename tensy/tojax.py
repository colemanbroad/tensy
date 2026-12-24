"""Compile checked Tensy modules to JAX Python code.

    python3 -m tensy jax examples/stdlib.tensy examples/gpt2.tensy -o gpt2_jax.py

Each Tensy function compiles to a Python function on its exact pattern axes
(in pattern order). Call sites align/transpose arguments, reshape product
axes `(a b)` in and out, and wrap extra `...` axes in `jax.vmap` (skipping
`vmap` for pointwise scalar functions). Contractions become `jnp.einsum`,
reductions become `jnp.sum`/`jnp.mean`/`jnp.max`/etc., recurrences become
`lax.scan`, records are dicts with `jax.tree_util.tree_map`, and `grad{p}(f)`
becomes `jax.grad(f, argnums=...)`.
"""

from __future__ import annotations

import inspect
import keyword
from dataclasses import dataclass, field, replace
from functools import cache, partial, reduce, wraps
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from types import MappingProxyType
from typing import Dict, List, Optional, Sequence, Set, Tuple
from weakref import WeakKeyDictionary

from . import ast as A
from .parser import INDEX_REDUCTIONS, PREDICATE_REDUCTIONS, PRIMITIVE_REDUCTIONS
from .packed import _derived_axes, _pack_dag
from .infer import (
    BUILTIN_REDUCE_FNS,
    BUILTIN_SCALAR_FNS,
    Analysis,
    FuncInfo,
    Shape,
    _ix_target,
    analyze,
    join_elem,
    number_elem,
)

JNP_SCALAR = {
    "exp": "jnp.exp",
    "log": "jnp.log",
    "sqrt": "jnp.sqrt",
    "sin": "jnp.sin",
    "cos": "jnp.cos",
    "tan": "jnp.tan",
    "tanh": "jnp.tanh",
    "abs": "jnp.abs",
    "erf": "jax.scipy.special.erf",
    "floor": "jnp.floor",
    "ceil": "jnp.ceil",
    "round": "jnp.round",
    "sign": "jnp.sign",
    "stopgrad": "lax.stop_gradient",
}

JNP_REDUCE = {op: f"jnp.{op}" for op in PRIMITIVE_REDUCTIONS} | {"max": "_max", "min": "_min"}

PY_BINOP = {
    "+": "+",
    "-": "-",
    "*": "*",
    "/": "/",
    "//": "//",
    "%": "%",
    "^": "**",
    "==": "==",
    "!=": "!=",
    "<": "<",
    "<=": "<=",
    ">": ">",
    ">=": ">=",
    "and": "&",
    "or": "|",
}

EINSUM_POOL = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


class CompileError(Exception):
    pass


def py_name(name: str) -> str:
    s = name.replace("'", "_p").replace('"', "_pp")
    if keyword.iskeyword(s) or s in ("jax", "jnp", "lax", "np", "math"):
        s += "_"
    return s


def _dedup(seq: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return tuple(out)


def _lhs_name(expr: A.Expr) -> Optional[str]:
    if isinstance(expr, A.Name):
        return expr.id
    if isinstance(expr, A.IndexExpr):
        return _lhs_name(expr.tensor)
    return None


def _lhs_names(expr: A.Expr) -> List[str]:
    if isinstance(expr, A.TupleExpr):
        out: List[str] = []
        for it in expr.items:
            out.extend(_lhs_names(it))
        return out
    n = _lhs_name(expr)
    return [n] if n else []


@dataclass
class Val:
    code: str
    axes: Tuple[str, ...]
    elem: str = "float"
    sub_vals: Optional[Tuple[Val, ...]] = None
    field_renames: Tuple[Tuple[str, str], ...] = ()

    def parts(self):
        if self.sub_vals or not self.elem.startswith("("):
            return self.sub_vals
        return tuple(Val(f"{self.code}[{i}]", self.axes, elem)
                     for i, elem in enumerate(self.elem[1:-1].split(", ")))


def _walk_expr(expr: A.Expr):
    yield expr
    if isinstance(expr, A.StructLit):
        for _, fexpr in expr.fields:
            yield from _walk_expr(fexpr)
        return
    if isinstance(expr, A.LoopExpr):
        for b in expr.binds:
            yield from _walk_expr(b.init)
        for st in expr.body:
            if isinstance(st, A.AssignStmt):
                yield from _walk_expr(st.value)
            elif isinstance(st, A.ExprStmt):
                yield from _walk_expr(st.expr)
        return
    for val in vars(expr).values():
        if isinstance(val, A.Expr):
            yield from _walk_expr(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, A.Expr):
                    yield from _walk_expr(item)
                elif isinstance(item, A.Binding):
                    yield from _walk_expr(item.init)
                elif isinstance(item, A.IndexItem):
                    yield from _walk_expr(item.expr)


def _flatten_mul(expr: A.Expr) -> List[A.Expr]:
    if isinstance(expr, A.Binary) and expr.op == "*":
        return _flatten_mul(expr.left) + _flatten_mul(expr.right)
    return [expr]


def _is_last_index_expr(expr: A.Expr, name: str, ax: str) -> bool:
    """True if expr is `name[ax = |ax| - 1]`."""
    if not isinstance(expr, A.IndexExpr) or not isinstance(expr.tensor, A.Name) or expr.tensor.id != name:
        return False
    if len(expr.items) != 1 or expr.items[0].target.name != ax:
        return False
    rhs = expr.items[0].expr
    return (
        isinstance(rhs, A.Binary)
        and rhs.op == "-"
        and isinstance(rhs.left, A.SizeExpr)
        and isinstance(rhs.left.expr, A.Name)
        and rhs.left.expr.id == ax
        and isinstance(rhs.right, A.Num)
        and rhs.right.text == "1"
    )


def _literal_code(expr):
    from .bindings import literal
    data = "[" + ", ".join(expr.value) + "]" if isinstance(expr.value, list) else literal(expr.value)
    if data is None:
        return None
    if expr.storage == "int":
        return f"_int({data})"
    return f"jnp.asarray({data}, dtype=float)"


def _input_graph(parents):
    """Close direct dependencies over ancestors, with a stable cache key."""
    closed = {}
    active = set()

    def visit(axis):
        if axis in active:
            raise CompileError(f"cycle in input dependencies at '{axis}'")
        if axis in closed:
            return closed[axis]
        active.add(axis)
        direct = parents.get(axis, ())
        direct = (direct,) if isinstance(direct, str) else tuple(direct)
        if len(set(direct)) != len(direct):
            raise CompileError(f"duplicate parent for '{axis}'")
        ancestors = set(direct)
        for parent in direct:
            ancestors.update(visit(parent))
        active.remove(axis)
        closed[axis] = tuple(sorted(ancestors, key=lambda a: (len(closed[a]), a)))
        return closed[axis]

    for child in parents:
        visit(child)
    if not any(closed.values()):
        raise CompileError("expected at least one input dependency")
    return _graph_key(closed)


def _graph_key(deps):
    # Keep isolated roots when a reduction removes their last child.
    implied = {p for ps in deps.values() for p in ps}
    return tuple(sorted((a, ps) for a, ps in deps.items() if ps or a not in implied))


def _leaf_axes(types, shape, seen=()):
    if shape.elem not in types:
        yield set(shape.axes)
    elif shape.elem not in seen:
        for member in types[shape.elem].fields.values():
            child = member.as_field(shape.field_renames, types)
            for axes in _leaf_axes(types, child, seen + (shape.elem,)):
                yield axes.union(shape.axes)


@dataclass
class _Join:
    children: WeakKeyDictionary = field(default_factory=WeakKeyDictionary)
    result: _Packing | None = None


@dataclass(frozen=True, eq=False)
class _Packing:
    graph: tuple
    lengths: dict
    order: tuple
    layouts: dict = field(default_factory=dict, repr=False)
    joins: _Join = field(default_factory=_Join, repr=False)

    def join(self, others):
        # Cache by packing identity. A long-lived input must not retain every
        # batch it has ever been paired with.
        if not others:
            return self
        node = self.joins
        for other in others:
            if other not in node.children:
                node.children[other] = _Join()
            node = node.children[other]
        if node.result is None:
            node.result = _join_packings((self, *others))
        return node.result


def _join_packings(packings):
    """Find a common traversal without permuting any input buffers."""
    import numpy as np

    # Traversal constraints are physical. Never add them to the dependency
    # graph. Length vectors are comparable only after checking their order.
    traversal = TopologicalSorter()
    for packing in packings:
        traversal.add(packing.order[0])
        for prev, axis in zip(packing.order, packing.order[1:]):
            traversal.add(axis, prev)
    try:
        order = tuple(traversal.static_order())
    except CycleError as exc:
        raise ValueError(f"incompatible packed traversal orders: {' -> '.join(exc.args[1])}") from None

    deps, lengths = {}, {}
    for packing in packings:
        graph = dict(packing.graph)
        for a, size in packing.lengths.items():
            parents = graph.get(a, ())
            if a in lengths:
                if set(deps[a]) != set(parents):
                    raise ValueError(f"packed arguments disagree on parents of '{a}'")
                if not np.array_equal(lengths[a], size):
                    raise ValueError(f"packed arguments disagree on lengths of '{a}'")
            else:
                deps[a] = parents
                lengths[a] = size
    return _Packing(_graph_key(deps), lengths, order)


@dataclass(frozen=True, init=False, eq=False)
class PackedTensor:
    """Values with named host lengths. Reuse the packing across value updates."""
    values: object
    _packing: _Packing

    def __init__(self, values, lengths, parents, order=None):
        import numpy as np

        graph = _input_graph(parents)
        deps = dict(graph)
        axes = set(deps).union(*deps.values())
        if set(lengths) != axes:
            raise ValueError(f"expected lengths for {sorted(axes)}")
        if order is None:
            order = sorted(axes, key=lambda a: (len(deps.get(a, ())), a))
        order = tuple(order)
        if len(order) != len(axes) or set(order) != axes:
            raise ValueError("order must name each packed index once")
        # A cached projection must never outlive a change in the input lengths.
        sizes = {}
        for i, a in enumerate(order):
            if not set(deps.get(a, ())).issubset(order[:i]):
                raise ValueError(f"order must place parents before '{a}'")
            sizes[a] = np.array(lengths[a], copy=True)
            sizes[a].flags.writeable = False
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "_packing", _Packing(graph, sizes, order))

    @property
    def lengths(self):
        return MappingProxyType(self._packing.lengths)

    @property
    def parents(self):
        return dict(self._packing.graph)

    @property
    def order(self):
        return self._packing.order

    def with_values(self, values):
        """Share the same lengths and prepared layouts, including during grad."""
        return self._from_packing(values, self._packing)

    @classmethod
    def _from_packing(cls, values, packing):
        obj = object.__new__(cls)
        object.__setattr__(obj, "values", values)
        object.__setattr__(obj, "_packing", packing)
        return obj


class _PackedCall:
    """Host dispatch for a specialized kernel. Only values and layout arrays enter JIT."""

    def __init__(self, jax, fn, emitter):
        self.run = jax.jit(fn)
        self.jax = jax
        self.pack = fn.pack
        self.kernel_args = tuple(k for k in inspect.signature(fn).parameters if k != "_layout")
        self.host_args = tuple(inspect.signature(fn.pack).parameters)[2:]
        self.graph = emitter.graph
        self.derived = tuple(_derived_axes(self.graph, emitter.selections))
        self.picks = [(name, axes) for _, name, axes, _ in emitter.selections]
        target = emitter.info.return_shape
        self.target = target.axes
        self.output = set().union(*_leaf_axes(emitter.an.types, target))
        self.inputs = {
            py_name(p.name): set().union(*_leaf_axes(emitter.an.types, Shape(axes, elem)))
            for p, (axes, _, elem) in zip(emitter.info.node.params, emitter.info.param_shapes)
        }

    def prepare(self, packing, args):
        lengths = dict(packing.lengths)
        order = list(packing.order)
        for name, axes in self.picks:
            if len(axes) == 1 and axes[0] not in lengths and name in args:
                lengths[axes[0]] = len(args[name])
                order.append(axes[0])
        layout = self.pack(lengths, order, **{k: args[k] for k in self.host_args})
        out = tuple(a for a in (*order, *self.derived) if a in self.output)
        result = None
        if any(self.graph[a] for a in out):
            graph = _graph_key({a: self.graph[a] for a in out})
            if out == packing.order and graph == packing.graph:
                result = packing
            else:
                for axis in self.derived:
                    if axis in out:
                        lengths[axis] = layout["lengths"][axis]
                        lengths[axis].flags.writeable = False
                result = _Packing(graph, {a: lengths[a] for a in out}, out)
        elif len(out) > 1:
            # Several independent roots share one physical dimension.
            result = (out, tuple(int(lengths[a]) for a in out))
        # Never cache a tracer if the first call is under an outer jit.
        with self.jax.ensure_compile_time_eval():
            return self.jax.device_put(layout), result

    def __call__(self, packing, args):
        # Selections depend on values and must be rebuilt even for the same shape.
        if self.host_args or self.derived:
            layout, result = self.prepare(packing, args)
        else:
            if self not in packing.layouts:
                packing.layouts[self] = self.prepare(packing, args)
            layout, result = packing.layouts[self]
        values = self.run(*(args[k] for k in self.kernel_args), _layout=layout)
        if isinstance(result, _Packing):
            return PackedTensor._from_packing(values, result)
        if result is None:
            return values
        roots, sizes = result
        physical = _dedup(["@" if a in roots else a for a in self.target])
        pos = physical.index("@")
        axes = physical[:pos] + roots + physical[pos + 1:]

        def unpack(x):
            shape = x.shape[:pos] + sizes + x.shape[pos + 1:]
            order = tuple(axes.index(a) for a in self.target) + tuple(range(len(axes), len(shape)))
            return x.reshape(shape).transpose(order)

        return self.jax.tree_util.tree_map(unpack, values)


class JaxCompiler:
    def __init__(self, analysis: Analysis, *, inspect_entry=None):
        self.an = analysis
        self.inspect_entry = inspect_entry
        self.pointwise_cache: Dict[str, bool] = {}

    def load(self):
        """Load JAX functions with lazy dispatch on named packed inputs."""
        namespace = {}
        exec(self.compile(), namespace)
        if "pack_rows" not in namespace:
            exec(_PACK_ROWS, namespace)
        # Leave internal calls bound to the original compiled module.
        public = namespace.copy()
        for name, info in self.an.funcs.items():
            if not info.dependent_data:
                public[py_name(name)] = self._dispatch(info, namespace)
        return public

    def _dispatch(self, info, namespace):
        dense = namespace[py_name(info.node.name)]

        @cache
        def variant(graph, rows):
            dependencies = dict(graph)
            for child, parents in graph:
                missing = set(parents) - self._possible_parents(info, child)
                if missing:
                    raise CompileError(f"inputs carrying '{child}' lack parents {sorted(missing)}")
            checked = self.an.specialize(info.node.name, dependencies)
            errors = [d.message for d in checked.diags if d.severity == "error"]
            if errors:
                raise CompileError(f"{info.node.name} with {dependencies}: " + "\n".join(errors))
            entry = checked.funcs[info.node.name]
            entry.extent_axes.update(dependencies)  # Preserve explicitly packed independent roots.
            emitter = _PackedEmitter(JaxCompiler(checked), entry)
            source = "\n".join(emitter.emit(force_layout=not rows))
            if rows and not emitter.simple:
                raise CompileError("use specialize() for a multi-index layout")
            module = dict(namespace, _pack_dag=_pack_dag)
            exec(source, module)
            fn = module[py_name(info.node.name)]
            if not rows:
                fn.pack = module["pack_" + py_name(info.node.name)]
                fn.packed = _PackedCall(namespace["jax"], fn, emitter)
            return fn

        def specialize(parents):
            """Compile once per dependency graph. Pack lengths separately per batch."""
            return variant(_input_graph(parents), False)

        @cache
        def row_variant(child):
            parents = self._possible_parents(info, child)
            if len(parents) != 1:
                raise CompileError(f"cannot infer one parent for '{child}' in {info.node.name}")
            return variant(((child, tuple(parents)),), True)

        @cache
        def signature():
            return inspect.signature(dense)

        @wraps(dense)
        def call(*args, _rows=None, **kwargs):
            tensors = [x for x in (*args, *kwargs.values()) if isinstance(x, PackedTensor)]
            if tensors:
                if _rows is not None:
                    raise TypeError("packed tensors already supply their lengths")
                params = signature().bind(*args, **kwargs).arguments
                packing = tensors[0]._packing
                if len(tensors) > 1:
                    first, *others = dict.fromkeys(v._packing for v in params.values()
                                                  if isinstance(v, PackedTensor))
                    packing = first.join(others)
                packed = variant(packing.graph, False).packed
                for k, v in params.items():
                    if isinstance(v, PackedTensor):
                        expected = packed.inputs[k].intersection(packing.order)
                        if expected != set(v.order):
                            raise ValueError(f"expected packed indices {sorted(expected)} for '{k}', got {v.order}")
                        params[k] = v.values
                return packed(packing, params)
            if _rows is None:
                return dense(*args, **kwargs)
            if not isinstance(_rows, dict) or len(_rows) != 1:
                raise CompileError("expected one named packed index, e.g. _rows={'e': rows}")
            (child, rows), = _rows.items()
            return row_variant(child)(*args, _rows=rows, **kwargs)

        call.specialize = specialize
        return call

    def _possible_parents(self, info, child):
        # A parent must be present on every input leaf carrying the child.
        # Matching dimension sizes provide no evidence of a dependency.
        if child in self.an.domains_by_file[info.path] or any(
                isinstance(st, A.DomainDecl) and child in st.names for st in info.node.body):
            raise CompileError(f"cannot replace declared index '{child}' with a packed input")
        inputs = [a - {child} for axes, _, elem in info.param_shapes
                  for a in _leaf_axes(self.an.types, Shape(axes, elem)) if child in a]
        if not inputs:
            raise CompileError(f"no input to {info.node.name} carries index '{child}'")
        return set.intersection(*inputs)

    def is_pointwise(self, fname: str, seen: Tuple[str, ...] = ()) -> bool:
        if fname in self.pointwise_cache:
            return self.pointwise_cache[fname]
        if fname in seen or fname not in self.an.funcs:
            return False
        info = self.an.funcs[fname]
        if info.in_dims or info.node.return_type is not None:
            self.pointwise_cache[fname] = False
            return False
        if any(elem in self.an.types for _, _, elem in info.param_shapes):
            self.pointwise_cache[fname] = False
            return False
        body = info.node.body
        if (not body or not isinstance(body[-1], A.ExprStmt)
                or any(not isinstance(st, A.AssignStmt) or not isinstance(st.target, A.Name)
                       for st in body[:-1])):
            self.pointwise_cache[fname] = False
            return False
        # Local scalar intermediates lift over record fields just like the result.
        exprs = [st.value for st in body[:-1]] + [body[-1].expr]
        ok = True
        for node in (n for expr in exprs for n in _walk_expr(expr)):
            if isinstance(node, (A.Contract, A.ReduceExpr, A.IndexExpr, A.AxisOp, A.SizeExpr,
                                 A.MemberExpr, A.LoopExpr, A.TupleExpr, A.StructLit, A.Comprehension, A.Broadcast)):
                ok = False
                break
            if isinstance(node, A.CallExpr):
                if isinstance(node.callee, A.Name):
                    cn = node.callee.id
                    if cn in BUILTIN_SCALAR_FNS:
                        continue
                    if cn in self.an.funcs and self.is_pointwise(cn, seen + (fname,)):
                        continue
                ok = False
                break
        self.pointwise_cache[fname] = ok
        return ok

    def compile(self) -> str:
        lines: List[str] = [
            '"""Compiled from Tensy by tensy.tojax."""',
            "import math",
            "import operator",
            "import jax",
            "import jax.numpy as jnp",
            "import jax.scipy.special",
            "from jax import lax",
            "",
            "def _length(name, value):",
            "    n = operator.index(value)",
            "    if n < 0:",
            "        raise ValueError(f'length {name!r} must be nonnegative')",
            "    return n",
            "",
            "@jax.enable_x64()",
            "def _ravel(shape):",
            "    return jnp.arange(math.prod(shape), dtype=jnp.int64).reshape(shape)",
            "",
            "@jax.enable_x64()",
            "def _int(x):",
            "    return jnp.asarray(x, dtype=jnp.int64)",
            "",
            # Widen before integer operations. Keep static shape expressions in
            # Python and leave the caller's floating-point mode untouched.
            "@jax.enable_x64()",
            "def _int_op(op, *args):",
            "    return op(*(_int(x) if hasattr(x, 'dtype') and x.dtype.kind in 'iu' else x for x in args))",
            "",
            "@jax.enable_x64()",
            "def _clip_index(x, size):",
            "    ix = jnp.clip(_int(x), 0, size - 1)",
            "    return ix.astype(jnp.int32) if size <= 2**31 else ix",
            "",
            # An empty slice reduces to the identity, as it does for packed rows and StableHLO.
            "def _max(x, axis=None):",
            "    low = jnp.iinfo(x.dtype).min if x.dtype.kind in 'iu' else -jnp.inf",
            "    return jnp.max(x, axis=axis, **({} if x.size else {'initial': low}))",
            "",
            "def _min(x, axis=None):",
            "    high = jnp.iinfo(x.dtype).max if x.dtype.kind in 'iu' else jnp.inf",
            "    return jnp.min(x, axis=axis, **({} if x.size else {'initial': high}))",
            "",
            # Every gather clamps, like the StableHLO op.
            "@jax.enable_x64()",
            "def _take(x, index, axis):",
            "    # With x64 off, JAX transposes a clipped float gather into a",
            "    # scatter with int32 bounds. Clip wide indices before narrowing.",
            "    wide = not hasattr(index, 'dtype') or index.dtype.itemsize > 4",
            "    if x.dtype.kind == 'f' and wide:",
            "        index = _clip_index(index, x.shape[axis])",
            "    return jnp.take(x, index, axis=axis, mode='clip')",
            "",
            "@jax.enable_x64()",
            "def _int_where(cond, x, y):",
            "    if isinstance(cond, bool) and isinstance(x, int) and isinstance(y, int):",
            "        return x if cond else y",
            "    return jnp.where(cond, _int(x), _int(y))",
            "",
            # Named axes precede any trailing axes supplied through an ellipsis.
            "def _where_tail(select, *args):",
            "    rank = max(getattr(x, 'ndim', 0) for x in args)",
            "    return select(*(x.reshape(x.shape + (1,) * (rank - x.ndim)) if getattr(x, 'ndim', 0) else x for x in args))",
            "",
            "def _aligned_fields(op, ranks=()):",
            "    def apply(*leaves):",
            "        shapes = [getattr(x, 'shape', ())[ranks[i] if ranks else 0:] for i, x in enumerate(leaves)]",
            "        if any(s != shapes[0] for s in shapes[1:]):",
            "            raise ValueError(f'conflicting shapes for corresponding record fields: {shapes}')",
            "        return op(*leaves)",
            "    return apply",
            "",
            "@jax.enable_x64()",
            "def _scatter_add(size, idx, val, batch_dims):",
            "    batch = tuple(idx.shape[d] for d in batch_dims)",
            "    tail = val.shape[idx.ndim:]",
            "    ok = (idx >= 0) & (idx < size)",
            "    safe_idx = jnp.where(ok, idx, 0)",
            "    safe_val = jnp.where(ok.reshape(idx.shape + (1,) * len(tail)), val, 0)",
            "    grids = tuple(jnp.arange(idx.shape[d]).reshape((1,) * d + (-1,) + (1,) * (idx.ndim - d - 1)) for d in batch_dims)",
            "    dest = grids + (safe_idx,)",
            "    out = jnp.zeros(batch + (size,) + tail, dtype=val.dtype)",
            '    if hasattr(out, "at"):',
            "        return out.at[dest].add(safe_val)",
            "    import numpy as _np",
            "    _np.add.at(out, dest, safe_val)",
            "    return out",
            "",
            "LOG = []",
            "def _tensy_log(name, val, cond=True):",
            "    def _cb(v, c):",
            "        if bool(c):",
            "            LOG.append((name, v))",
            "    if hasattr(jax, 'debug') and hasattr(jax.debug, 'callback'):",
            "        jax.debug.callback(_cb, val, cond)",
            "    else:",
            "        _cb(val, cond)",
            "",
        ]

        # Emit top-level scalar constants (deduplicated by name)
        emitted_consts: Set[str] = set()
        initializers = []
        for prog in self.an.programs:
            for stmt in prog.stmts:
                if isinstance(stmt, A.AssignStmt) and isinstance(stmt.target, A.Name):
                    name = stmt.target.id
                    if name in emitted_consts or isinstance(stmt.value, A.DimBind):
                        continue
                    if isinstance(stmt.value, (A.Typed, A.Broadcast)):
                        emitted_consts.add(name)
                        code = _literal_code(stmt.value) if isinstance(stmt.value, A.Typed) else None
                        if code is not None:
                            lines.append(f"{py_name(name)} = {code}")
                        else:
                            # Evaluate expression initializers after function definitions.
                            node = A.FuncDef(stmt.span, name, [], None, [])
                            emitter = _FnEmitter(self, FuncInfo(prog.path, node, [], []))
                            result = emitter.emit_expr(stmt.value)
                            initializers.extend(emitter.stmts_out)
                            initializers.append(f"{py_name(name)} = {result.code}")
                    if isinstance(stmt.value, A.Num):
                        emitted_consts.add(name)
                        lines.append(f"{py_name(name)} = {stmt.value.text}")
        lines.append("")

        if any(info.dependent_data for info in self.an.funcs.values()):
            lines.extend(_PACK_ROWS.splitlines())
            if any(len(info.extent_axes) > 1 or any(len(ps) > 1 for ps in info.extent_axes.values())
                   for info in self.an.funcs.values() if info.dependent_data):
                lines.extend([inspect.getsource(_derived_axes), inspect.getsource(_pack_dag), ""])

        # Emit every function
        for fname, info in self.an.funcs.items():
            fn_lines = _FnEmitter(self, info).emit()
            lines.extend(fn_lines)
            lines.append("")

        lines.extend(initializers)
        return "\n".join(lines).rstrip() + "\n"


class _FnEmitter:
    def __init__(self, compiler: JaxCompiler, info: FuncInfo):
        self.comp = compiler
        self.an = compiler.an
        self.info = info
        self.path = info.path
        self.env: Dict[str, Val] = {}
        self.sizes: Dict[str, str] = {}
        self.bound_sizes: Dict[str, str] = {}
        self.stmts_out: List[str] = []
        self.tmp_counter = 0
        self.packs: Dict[str, Tuple[str, ...]] = {}
        self.axis_alias: Dict[str, str] = {}
        self.trace_step = None

    def _observe(self, span, value):
        """Expose shapes during an explicit host trace. Normal modules have no hooks."""
        if self.comp.inspect_entry != self.info.node.name or self.is_struct(value.elem) or value.sub_vals:
            return
        step = f", {self.trace_step}" if self.trace_step else ""
        self.stmts_out.append(f"_observe({span.line}, {span.col}, {value.axes!r}, {value.code}{step})")

    def _axes(self, axes: Sequence[str]) -> Tuple[str, ...]:
        return tuple(a for name in axes for a in self.packs.get(name, (self.axis_alias.get(name, name),)))

    def _dims(self, arg: A.DimArg) -> List[str]:
        return list(self._axes(arg.expand()))

    def _call_axes(self, slots, positional, named):
        """Resolve every index argument in the caller's scope, including tuples."""
        mapping = {slot: list(self._axes((slot,))) for slot in slots}
        for slot, arg in zip(slots, positional or ()):
            mapping[slot] = self._dims(arg)
        for slot, arg in named or ():
            mapping[slot] = self._dims(arg)
        return mapping

    def fresh(self, prefix: str = "_t") -> str:
        self.tmp_counter += 1
        return f"{prefix}{self.tmp_counter}"

    def is_struct(self, elem: str) -> bool:
        return elem in self.an.types

    def _register_sizes_from_val(self, val: Val, code_expr: str) -> None:
        if val.sub_vals:
            for i, part in enumerate(val.sub_vals):
                self._register_sizes_from_val(part, f"{code_expr}[{i}]")
        elif val.elem.startswith("("):
            for idx, ax in enumerate(val.axes):
                self._bind_size(ax, f"{code_expr}[0].shape[{idx}]")
        elif val.elem in self.an.types:
            self._register_struct_sizes(val.elem, val.axes, code_expr, set(), len(val.axes))
        else:
            for idx, ax in enumerate(val.axes):
                self._bind_size(ax, f"{code_expr}.shape[{idx}]")

    def _bind_size(self, axis: str, size: str) -> None:
        # Python shape comparisons run once at JAX trace time. Record field
        # names are local to their record and only provide fallback sizes.
        self._check_size(self.bound_sizes, axis, size)
        self.sizes[axis] = self.bound_sizes[axis]

    def _check_size(self, sizes, axis, size):
        previous = sizes.setdefault(axis, size)
        if previous != size:
            self.stmts_out.append(f"if {previous} != {size}:")
            msg = f"conflicting extents for index '{axis}' in {self.info.node.name}"
            self.stmts_out.append(f"    raise ValueError({msg!r})")

    def _register_struct_sizes(self, tname: str, outer_axes: Tuple[str, ...], expr: str, visited: Set[str], outer_rank: int) -> None:
        if tname in visited or tname not in self.an.types:
            return
        visited = visited | {tname}
        tinfo = self.an.types[tname]
        for fname, fsh in tinfo.fields.items():
            fexpr = f"{expr}[{fname!r}]"
            full_axes = _dedup(outer_axes + fsh.axes)
            if fsh.elem in self.an.types:
                self._register_struct_sizes(fsh.elem, full_axes, fexpr, visited, outer_rank)
            else:
                for idx, ax in enumerate(full_axes):
                    register = self._bind_size if idx < outer_rank else self._set_size
                    register(ax, f"{fexpr}.shape[{idx}]")

    def _set_size(self, ax: str, expr: str) -> None:
        if ax not in self.sizes:
            self.sizes[ax] = expr

    def size_of(self, name: str) -> str:
        if name in self.packs:
            return "(" + " * ".join(self._axis_size(a) for a in self.packs[name]) + ")"
        return self._axis_size(self.axis_alias.get(name, name))

    def _axis_size(self, name: str) -> str:
        # Already resolved by _axes. A caller axis may share a callee's name.
        if name in self.sizes:
            return self.sizes[name]
        fsizes = self.an.domain_sizes_by_file.get(self.path, {})
        if name in fsizes:
            return str(fsizes[name])
        base = name.rstrip("'\"")
        if base != name and base in self.sizes and name not in self.info.ref_inputs:
            return self.sizes[base]
        raise CompileError(f"cannot determine runtime size of '{name}' in '{self.info.node.name}'")

    def _name_result(self, val):
        names = self.info.result_names
        if not val or not names:
            return val
        return replace(val, axes=tuple(names.get(a, a) for a in val.axes))

    # ---- top-level function emission ----

    def emit(self) -> List[str]:
        fname = self.info.node.name
        params = [py_name(p.name) for p in self.info.node.params]

        # A record carry can change field widths without exposing them as
        # axes of the enclosing function. Its history is a tuple of slices.
        loops = [s.value for s in self.info.node.body
                 if isinstance(s, A.AssignStmt) and isinstance(s.value, A.LoopExpr)]
        record_levels = {loop.axis_var for loop in loops if loop.exclusive
                         and (seed := self.an.vector_shape(loop.binds[0].init)) and self.is_struct(seed.elem)}
        if self.info.dependent_data or record_levels:
            try:
                if any(loop.kind == "for" or (loop.exclusive and not self.info.extent_axes.get(loop.axis_var))
                       for loop in loops):
                    return _LevelEmitter(self.comp, self.info).emit_fold(record_levels)
                scan = _terminal_scan(self.info)
                if scan:
                    return _LevelEmitter(self.comp, self.info).emit_scan(scan)
                return _PackedEmitter(self.comp, self.info).emit()
            except CompileError as err:
                return [
                    f"def {py_name(fname)}({', '.join([*params, '*', '_rows=None'])}):",
                    f"    raise NotImplementedError({str(err)!r})",
                ]

        # Special-case stdlib structural & spatial primitives for XLA-native kernels
        def signature(*patterns):
            # Match index positions so renaming a formal axis preserves the kernel.
            dims = self.info.in_dims
            return len(params) == len(patterns) and all(
                len(axes) == len(pattern) and all(i < len(dims) and a == dims[i] for a, i in zip(axes, pattern))
                for (axes, _, _), pattern in zip(self.info.param_shapes, patterns)
            )

        ret = self.info.return_shape
        if (fname == "smallest" and signature((0,), ()) and ret and len(ret.axes) == 1
                and ret.elem == "&" + self.info.in_dims[0]):
            x, k = params
            return [
                f"def {py_name(fname)}({x}, {k}):",
                f"    if {k} < 0: raise ValueError('negative selection size')",
                f"    return jnp.argsort({x}, axis=0, stable=True)[:{k}]",
            ]
        if fname == "concat" and signature((0,), (1,)):
            return [
                f"def {py_name(fname)}({', '.join(params)}):",
                f"    return jnp.concatenate([{params[0]}, {params[1]}], axis=0)",
            ]
        if fname == "conv" and signature((0, 1), (2, 1, 3)):
            return [
                f"def {py_name(fname)}({params[0]}, {params[1]}):",
                f"    return lax.conv_general_dilated({params[0]}[None], {params[1]}, (1,), 'SAME', dimension_numbers=('NWC', 'WIO', 'NWC'))[0]",
            ]
        if fname == "maxpool" and signature((0,)):
            return [
                f"def {py_name(fname)}({params[0]}):",
                f"    return lax.reduce_window({params[0]}, -jnp.inf, lax.max, (2,), (2,), 'VALID')",
            ]
        if fname == "upconv" and signature((0, 1), (2, 1, 3), (3,)):
            return [
                f"def {py_name(fname)}({params[0]}, {params[1]}, {params[2]}):",
                f"    return jnp.einsum('oc,rcd->ord', {params[0]}, {params[1]}).reshape(({params[0]}.shape[0] * {params[1]}.shape[0], {params[1]}.shape[2])) + {params[2]}[None, :]",
            ]
        if fname == "upconv_nb" and signature((0, 1), (2, 1, 3)):
            return [
                f"def {py_name(fname)}({params[0]}, {params[1]}):",
                f"    return jnp.einsum('oc,rcd->ord', {params[0]}, {params[1]}).reshape(({params[0]}.shape[0] * {params[1]}.shape[0], {params[1]}.shape[2]))",
            ]
        if fname == "patchify" and signature((0, 1), (2, 1, 3), (3,)):
            return [
                f"def {py_name(fname)}({params[0]}, {params[1]}, {params[2]}):",
                f"    return jnp.einsum('grc,rcm->gm', {params[0]}.reshape(({params[0]}.shape[0] // {params[1]}.shape[0], {params[1]}.shape[0], {params[0]}.shape[1])), {params[1]}) + {params[2]}[None, :]",
            ]

        # Seed env & sizes from parameters first, then file-scoped index sizes
        for p, (axes, _has_ell, elem) in zip(self.info.node.params, self.info.param_shapes):
            v = Val(py_name(p.name), self._axes(axes), elem)
            self.env[p.name] = v
            self._register_sizes_from_val(v, py_name(p.name))
            self._observe(p.span, v)
            if p.is_length:
                size = f"_sz_{py_name(p.name)}"
                self.stmts_out.append(f"{size} = _length({p.name!r}, {v.code})")
                self._bind_size(p.name, size)
        for k, sz in self.an.domain_sizes_by_file.get(self.path, {}).items():
            if k not in self.sizes:
                self.sizes[k] = str(sz)
        try:
            ret_val = self._emit_stmts(self.info.node.body)
            if ret_val is None:
                raise CompileError(f"function '{fname}' has no return expression")
            # Canonicalize return axis order to match `info.return_shape.axes`
            if self.info.return_shape is not None:
                if self.info.return_shape.sub_shapes is not None and ret_val.sub_vals is not None:
                    canon_parts: List[str] = []
                    for sv, target_sh in zip(ret_val.sub_vals, self.info.return_shape.sub_shapes):
                        target_axes = self._axes(target_sh.axes)
                        if sv.axes and set(target_axes) == set(sv.axes) and target_axes != sv.axes:
                            sv = self._transpose(sv, target_axes)
                        canon_parts.append(sv.code)
                    ret_val = Val("(" + ", ".join(canon_parts) + ")", (), ret_val.elem, ret_val.sub_vals)
                elif ret_val.sub_vals and self.info.return_shape.axes:
                    target_axes = self._axes(self.info.return_shape.axes)
                    parts = [self._transpose(v, target_axes).code for v in ret_val.sub_vals]
                    ret_val = replace(ret_val, code="(" + ", ".join(parts) + ")")
                elif ret_val.axes:
                    target_axes = self._axes(self.info.return_shape.axes)
                    if set(target_axes) == set(ret_val.axes) and target_axes != ret_val.axes:
                        ret_val = self._transpose(ret_val, target_axes)
            out = [f"def {py_name(fname)}({', '.join(params)}):"]
            for line in self.stmts_out:
                out.append("    " + line)
            out.append(f"    return {ret_val.code}")
            return out
        except CompileError as err:
            return [
                f"def {py_name(fname)}({', '.join(params)}):",
                f"    raise NotImplementedError({str(err)!r})",
            ]

    def _emit_bound(self, axis: str, value: Val) -> None:
        if axis in self.info.pack_sources:
            parts = value.sub_vals or ()
            axes = self._axes((axis,))
            if len(parts) != len(axes):
                raise CompileError(f"expected {len(axes)} lengths for ({axis})")
            for a, part in zip(axes, parts):
                size = self.fresh("_lengths")
                self.stmts_out.append(f"{size} = _length({axis!r}, {part.code})")
                self._bind_size(a, size)
            return
        if self.info.extent_axes.get(axis):
            self.env[f"|{axis}|"] = value
            return
        sv = f"_sz_{py_name(axis)}"
        self.stmts_out.append(f"{sv} = int({value.code})")
        self._bind_size(axis, sv)

    def _static_shape_expr(self, expr):
        # Only Python shape arithmetic is safe to branch on while tracing.
        if isinstance(expr, A.Num):
            return True
        if isinstance(expr, A.Name):
            return any(isinstance(node, A.Name) and node.id == expr.id
                       for st in self.info.node.body if isinstance(st, A.DomainDecl) and st.size_expr
                       for node in _walk_expr(st.size_expr))
        if isinstance(expr, A.SizeExpr) and isinstance(expr.expr, A.Name):
            return expr.expr.id in self.bound_sizes and not self.info.extent_axes.get(expr.expr.id)
        return (isinstance(expr, A.Binary) and self._static_shape_expr(expr.left)
                and self._static_shape_expr(expr.right))

    def _emit_stmts(self, stmts: List[A.Stmt]) -> Optional[Val]:
        last: Optional[Val] = None
        consumers = self._product_consumers(stmts)
        reduced = {}
        for idx, stmt in enumerate(stmts):
            if isinstance(stmt, A.AssertStmt):
                if self._static_shape_expr(stmt.expr):
                    check = self.emit_expr(stmt.expr).code
                    message = f"shape assertion failed in {self.info.node.name}: {check}"
                    self.stmts_out.extend([f"if not ({check}):", f"    raise ValueError({message!r})"])
                continue
            if isinstance(stmt, A.LogStmt):
                val_e = stmt.value if stmt.value is not None else A.Name(stmt.span, stmt.name)
                vv = self.emit_expr(val_e)
                if stmt.cond is not None:
                    cv = self.emit_expr(stmt.cond)
                    self.stmts_out.append(f"_tensy_log({stmt.name!r}, {vv.code}, {cv.code})")
                else:
                    self.stmts_out.append(f"_tensy_log({stmt.name!r}, {vv.code})")
                continue
            if isinstance(stmt, A.DomainDecl):
                if stmt.size_expr is not None:
                    v = self.emit_expr(stmt.size_expr)
                    for ax in stmt.names:
                        self._emit_bound(ax, v)
                continue
            if isinstance(stmt, A.AssignStmt):
                if isinstance(stmt.target, A.Name) and self.info.index_bindings.get(stmt.target.id) is stmt.value:
                    gather = stmt.value
                    lengths = self.emit_expr(A.SizeExpr(gather.tensor.span, gather.tensor))
                    self.env[f"|{stmt.target.id}|"] = self._index(lengths, gather)
                    continue
                # Capture operands here, before any intervening rebinding.
                if id(stmt) in consumers:
                    use, reduction = consumers[id(stmt)]
                    value = self._reduce_product(reduction, stmt.value, named=True)
                    if value is not None:
                        reduced[use] = value
                        continue
                v = reduced.get(idx) or self.emit_expr(stmt.value)
                if isinstance(stmt.target, A.TupleExpr) and (parts := v.parts()) is not None:
                    pvars = []
                    for t_item, sv in zip(stmt.target.items, parts):
                        nm = _lhs_name(t_item)
                        if nm:
                            pv = py_name(nm)
                            pvars.append(pv)
                            stored = Val(pv, sv.axes, sv.elem)
                            self.env[nm] = stored
                    self.stmts_out.append(f"{', '.join(pvars)} = {v.code}")
                    for target, pv, sv in zip(stmt.target.items, pvars, parts):
                        self._register_sizes_from_val(sv, pv)
                        self._observe(target.span, replace(sv, code=pv))
                    continue
                name = _lhs_name(stmt.target)
                if name:
                    pvar = py_name(name)
                    self.stmts_out.append(f"{pvar} = {v.code}")
                    stored = replace(v, code=pvar)
                    if v.sub_vals:
                        stored.sub_vals = tuple(replace(part, code=f"{pvar}[{i}]")
                                                for i, part in enumerate(v.sub_vals))
                    self.env[name] = stored
                    self._register_sizes_from_val(stored, pvar)
                    self._observe(stmt.target.span, stored)
            elif isinstance(stmt, A.ExprStmt):
                last = reduced.get(idx) or self.emit_expr(stmt.expr)
        return last

    def _loop_scope(self):
        # Loop bodies inherit the enclosing specialization, including any
        # ordered indices that a nested tuple fold will visit.
        step = _FnEmitter(self.comp, self.info)
        step.env = self.env.copy()
        step.sizes = self.sizes.copy()
        step.packs = self.packs
        step.axis_alias = self.axis_alias.copy()
        return step

    def _emit_tuple_reduction(self, expr: A.ReduceExpr) -> Val:
        # Each term reads the same inputs. Align by name before combining,
        # since selecting a different axis can change the physical order.
        binder, = expr.dims
        axes = self._dims(binder.items[0])
        if not axes:
            raise CompileError("cannot reduce an empty index tuple")
        op = {"sum": "+", "mean": "+", "prod": "*", "any": "or", "all": "and",
              "min": "min", "max": "max"}.get(expr.op)
        if not op:
            raise CompileError(f"unsupported index tuple reduction '{expr.op}'")
        result = None
        for axis in axes:
            term = self._loop_scope()
            term.axis_alias[binder.name] = axis
            term.tmp_counter = self.tmp_counter
            value = term.emit_expr(expr.body)
            self.tmp_counter = term.tmp_counter
            self.stmts_out.extend(term.stmts_out)
            result = value if result is None else self._binary(op, result, value)
        if expr.op == "mean":
            return self._binary("/", result, Val(str(len(axes)), (), "int"))
        return result

    def _emit_tuple_fold(self, expr: A.LoopExpr) -> Val:
        if expr.kind != "for" or expr.pack is None:
            raise CompileError("ordered index tuples require a for fold")
        carries = [self.emit_expr(b.init) for b in expr.binds]
        for axis in self._dims(expr.pack):
            # A separate scope per step allows the carry to change shape and
            # prevents body-local assignments from shadowing caller values.
            step = self._loop_scope()
            step.axis_alias[expr.axis_var] = axis
            params = []
            for b, value in zip(expr.binds, carries):
                param = py_name(b.name)
                params.append(param)
                step.env[b.name] = replace(value, code=param)
                for i, a in enumerate(value.axes):
                    step._bind_size(a, f"{param}.shape[{i}]")
            result = step._emit_stmts(expr.body)
            if result is None:
                raise CompileError("tuple fold requires a result")
            parts = (result,) if len(carries) == 1 else result.sub_vals
            if not parts or len(parts) != len(carries):
                raise CompileError("tuple fold must return one value per carry")
            fn = self.fresh("_step")
            self.stmts_out.append(f"def {fn}({', '.join(params)}):")
            self.stmts_out.extend("    " + line for line in step.stmts_out)
            self.stmts_out.append(f"    return {result.code}")
            args = ", ".join(v.code for v in carries)
            names = [self.fresh("_carry") for _ in parts]
            self.stmts_out.append(f"{', '.join(names)} = {fn}({args})")
            carries = [replace(v, code=n) for v, n in zip(parts, names)]
        if len(carries) == 1:
            return carries[0]
        return Val("(" + ", ".join(v.code for v in carries) + ")", (), "tuple", tuple(carries))

    def _emit_loop_expr(self, expr: A.LoopExpr) -> Val:
        if expr.mode == "of":
            return self._emit_tuple_fold(expr)
        # Resolve loop length from explicit `to <bound>` or the current axis
        loop_len = None
        if expr.bound is not None:
            bv = self.emit_expr(expr.bound)
            loop_len = f"int({bv.code})"
        else:
            loop_len = self.size_of(expr.axis_var)

        n_binds = len(expr.binds)
        init_vals = [self.emit_expr(b.init) for b in expr.binds]

        # Dry-run step body once if any init is scalar 0 (e.g. Adam moments `m = 0, v = 0` for struct `GptW`).
        need_promote = any(not iv.axes and isinstance(b.init, A.Num) and b.init.text == "0" for b, iv in zip(expr.binds, init_vals))
        if need_promote:
            dry = self._loop_scope()
            dry.env[expr.axis_var] = Val("0", (), "int")
            for b, iv in zip(expr.binds, init_vals):
                dry.env[b.name] = iv
                dry._register_sizes_from_val(iv, iv.code)
            dry_out = dry._emit_stmts(expr.body)
            dry_next = (dry_out.sub_vals if (n_binds > 1 and dry_out and dry_out.sub_vals) else ([dry_out] if dry_out else []))
            if len(dry_next) == n_binds:
                for i, (b, iv, nv) in enumerate(zip(expr.binds, init_vals, dry_next)):
                    if not iv.axes and isinstance(b.init, A.Num) and b.init.text == "0":
                        if self.is_struct(nv.elem):
                            # Find a struct carry template to zeros_like
                            tmpl = next((o for o in init_vals if o.elem == nv.elem), None)
                            if tmpl is not None:
                                init_vals[i] = Val(f"jax.tree_util.tree_map(jnp.zeros_like, {tmpl.code})", tmpl.axes, tmpl.elem)
                        elif nv.axes:
                            sh = ", ".join(self.size_of(a) for a in nv.axes)
                            init_vals[i] = Val(f"jnp.zeros(({sh},), dtype=jnp.float64)", nv.axes, nv.elem)

        step_fn = self.fresh("_step")
        sub = self._loop_scope()
        sub.tmp_counter = self.tmp_counter

        carry_vars = [py_name(b.name) for b in expr.binds]
        for b, iv in zip(expr.binds, init_vals):
            sub.env[b.name] = Val(py_name(b.name), iv.axes, iv.elem)
            sub._register_sizes_from_val(iv, py_name(b.name))
        sub.env[expr.axis_var] = Val("_scan_i", (), "int")

        step_out = sub._emit_stmts(expr.body)
        self.tmp_counter = sub.tmp_counter
        if step_out is None:
            raise CompileError(f"'{expr.kind}' body produced no value")
        if n_binds == 1:
            next_vals = [step_out]
        else:
            if step_out.sub_vals is None or len(step_out.sub_vals) != n_binds:
                raise CompileError(f"'{expr.kind}' expects {n_binds} returned state value(s)")
            next_vals = list(step_out.sub_vals)

        aligned_codes: List[str] = []
        for i, (iv, nv) in enumerate(zip(init_vals, next_vals)):
            code = sub._align_to(nv, iv.axes) if not self.is_struct(iv.elem) and nv.axes != iv.axes else nv.code
            # A literal seed can default to int32 while index arithmetic yields int64.
            # Both sides of a scan carry need the same dtype.
            if self._integer(iv.elem) and self._integer(nv.elem):
                init_vals[i] = replace(iv, code=f"_int({iv.code})")
                code = f"_int({code})"
            aligned_codes.append(code)

        self.stmts_out.append(f"def {step_fn}(_carry, _scan_i):")
        if n_binds == 1:
            self.stmts_out.append(f"    {carry_vars[0]} = _carry")
        else:
            self.stmts_out.append(f"    {', '.join(carry_vars)} = _carry")
        for sline in sub.stmts_out:
            self.stmts_out.append("    " + sline)
        carry_ret = aligned_codes[0] if n_binds == 1 else "(" + ", ".join(aligned_codes) + ")"
        y_ret = carry_ret if expr.kind == "scan" else "None"
        if expr.exclusive:
            y_ret = "_carry"
        self.stmts_out.append(f"    return {carry_ret}, {y_ret}")

        init_arg = init_vals[0].code if n_binds == 1 else "(" + ", ".join(iv.code for iv in init_vals) + ")"
        fin_vars = [self.fresh(f"_fin_{py_name(b.name)}") for b in expr.binds]
        lhs_carry = fin_vars[0] if n_binds == 1 else "(" + ", ".join(fin_vars) + ")"
        if expr.kind == "scan":
            ys_vars = [self.fresh(f"_ys_{py_name(b.name)}") for b in expr.binds]
            lhs_ys = ys_vars[0] if n_binds == 1 else "(" + ", ".join(ys_vars) + ")"
            if expr.exclusive:
                # A zero-trip scan returns an empty history and the original seed.
                self.stmts_out.extend([f"{lhs_carry} = {init_arg}", f"if {loop_len} > 0:",
                    f"    {lhs_carry}, {lhs_ys} = lax.scan({step_fn}, {lhs_carry}, jnp.arange({loop_len}))",
                    "else:", f"    {lhs_ys} = jax.tree_util.tree_map(lambda a: jnp.asarray(a)[None][:0], {lhs_carry})"])
                initial, = init_vals
                history = replace(initial, code=lhs_ys, axes=(expr.axis_var,) + initial.axes)
                final = replace(initial, code=lhs_carry)
                return Val(f"({lhs_ys}, {lhs_carry})", (), "tuple", (history, final))
            self.stmts_out.append(f"{lhs_carry}, {lhs_ys} = lax.scan({step_fn}, {init_arg}, jnp.arange({loop_len}))")
            out_subs = tuple(Val(yv, (expr.axis_var,) + iv.axes, iv.elem) for yv, iv in zip(ys_vars, init_vals))
            if n_binds == 1:
                return out_subs[0]
            elems = "(" + ", ".join(v.elem for v in out_subs) + ")"
            return Val("(" + ", ".join(v.code for v in out_subs) + ")", (), elems, sub_vals=out_subs)
        direction = ", reverse=True" if expr.reverse else ""
        # Tracing a zero-trip body can still attempt a gather from an empty axis.
        self.stmts_out.extend([f"{lhs_carry} = {init_arg}", f"if {loop_len} > 0:",
                               f"    {lhs_carry}, _ = lax.scan({step_fn}, {lhs_carry}, jnp.arange({loop_len}){direction})"])
        out_subs = tuple(Val(fv, iv.axes, iv.elem) for fv, iv in zip(fin_vars, init_vals))
        if n_binds == 1:
            return out_subs[0]
        elems = "(" + ", ".join(v.elem for v in out_subs) + ")"
        return Val("(" + ", ".join(v.code for v in out_subs) + ")", (), elems, sub_vals=out_subs)

    # ---- expression lowering ----

    def _transpose(self, v: Val, target_axes: Tuple[str, ...]) -> Val:
        if v.axes == target_axes:
            return v
        perm = tuple(v.axes.index(a) for a in target_axes)
        if self.is_struct(v.elem):
            # Only permute the outer record axes. Field axes follow them.
            code = (f"jax.tree_util.tree_map(lambda _a: jnp.transpose(_a, "
                    f"{perm} + tuple(range({len(v.axes)}, _a.ndim))), {v.code})")
        else:
            code = f"jnp.transpose({v.code}, {perm})"
        return Val(code, target_axes, v.elem)

    def _align_to(self, v: Val, target: Tuple[str, ...]) -> str:
        if v.axes == target:
            return v.code
        if not v.axes:
            return v.code
        present = tuple(a for a in target if a in v.axes)
        cur = self._transpose(v, present)
        if present == target:
            return cur.code
        slices = [":" if a in present else "None" for a in target]
        return f"({cur.code})[{', '.join(slices)}]"

    def _check_shared(self, *args):
        """Only absent axes broadcast. Check inline operands before JAX can expand a singleton."""
        if len(args) < 2:
            return args
        sizes = self.bound_sizes.copy()
        checked = list(args)
        for i, v in enumerate(args):
            if not v.axes or v.sub_vals or self.is_struct(v.elem):
                continue
            # Parameters and assignments have already established their lengths.
            if self.env.get(v.code) is v and all(a in self.bound_sizes for a in v.axes):
                continue
            shared = [(j, a) for j, a in enumerate(v.axes) if any(a in u.axes for u in args if u is not v)]
            if not shared:
                continue
            code = v.code
            if not code.isidentifier():
                code = self.fresh("_operand")
                self.stmts_out.append(f"{code} = {v.code}")
                checked[i] = replace(v, code=code)
            for j, a in shared:
                self._check_size(sizes, a, f"{code}.shape[{j}]")
        return checked

    def _integer(self, elem: str) -> bool:
        return elem.startswith("&") or self.an.numeric.get(elem, elem) == "int"

    def _operator_elem(self, *vals: Val) -> str:
        return reduce(partial(join_elem, self.an.types), (number_elem(v.elem) for v in vals))

    def _number(self, v: Val) -> Val:
        """JAX adds booleans as a logical or. Count them instead."""
        return replace(v, code=f"jnp.asarray({v.code}, dtype=jnp.int32)", elem="int") if v.elem == "bool" else v

    def _try_fused_struct_expr(self, expr: A.Expr) -> Optional[Val]:
        """Fuse a pure elementwise struct expression into ONE `jax.tree_util.tree_map` call."""
        struct_args: Dict[str, Tuple[str, Val]] = {}  # code -> (lambda_param, Val)
        struct_type: Optional[str] = None
        struct_axes: Tuple[str, ...] = ()
        op_count = 0

        def build_body(e: A.Expr) -> Optional[str]:
            nonlocal struct_type, struct_axes, op_count
            if isinstance(e, A.Num):
                return e.text
            if isinstance(e, A.Name):
                if e.id in self.env:
                    v = self.env[e.id]
                    if self.is_struct(v.elem):
                        if struct_type is None:
                            struct_type = v.elem
                            struct_axes = v.axes
                        elif struct_type != v.elem or struct_axes != v.axes:
                            return None
                        if v.code not in struct_args:
                            struct_args[v.code] = (f"_s{len(struct_args)}", v)
                        return struct_args[v.code][0]
                    if not v.axes:
                        return v.code
                    return None
                file_globals = self.an.globals_by_file.get(self.path, self.an.globals_)
                if e.id in file_globals and not file_globals[e.id].axes:
                    return py_name(e.id)
                return None
            if isinstance(e, A.Unary) and e.op in ("+", "-"):
                inner = build_body(e.operand)
                if inner is None:
                    return None
                op_count += 1
                return f"({e.op}{inner})"
            if isinstance(e, A.Binary) and e.op in ("+", "-", "*", "/", "^"):
                lb = build_body(e.left)
                rb = build_body(e.right)
                if lb is None or rb is None:
                    return None
                op_count += 1
                return f"({lb} {PY_BINOP[e.op]} {rb})"
            if isinstance(e, A.CallExpr) and isinstance(e.callee, A.Name) and e.callee.id in JNP_SCALAR and len(e.args) == 1:
                ab = build_body(e.args[0])
                if ab is None:
                    return None
                op_count += 1
                return f"{JNP_SCALAR[e.callee.id]}({ab})"
            return None

        body_code = build_body(expr)
        if body_code is None or struct_type is None or not struct_args or op_count < 2:
            return None
        params_s = ", ".join(p for p, _ in struct_args.values())
        args_s = ", ".join(struct_args.keys())
        op = f"lambda {params_s}: {body_code}"
        if len(struct_args) > 1:
            op = f"_aligned_fields({op})"
        return Val(f"jax.tree_util.tree_map({op}, {args_s})", struct_axes, struct_type)

    @staticmethod
    def _mapped_call(fn, codes, axes, prefixes):
        # Prefixes are ordered subsequences of axes. Each vmap peels the
        # first remaining axis from arguments that have it.
        for axis in reversed(axes):
            spec = ", ".join("0" if axis in prefix else "None" for prefix in prefixes)
            fn = f"jax.vmap({fn}, in_axes=({spec},))"
        return f"{fn}({', '.join(codes)})"

    def _lift(self, args, axes, body, elem):
        """Map a single-coordinate expression over the named outer axes."""
        prefixes = [tuple(a for a in axes if a in v.axes) for v in args]
        codes = [self._transpose(v, prefix + tuple(a for a in v.axes if a not in axes)).code
                 for v, prefix in zip(args, prefixes)]
        params = ", ".join(f"_v{i}" for i in range(len(args)))
        code = self._mapped_call(f"(lambda {params}: {body})", codes, axes, prefixes)
        return Val(code, axes, elem)

    def _record_op(self, args, body, mapped=None, result=None):
        # Numeric operands are shared by every field at one coordinate.
        records = [i for i, v in enumerate(args) if self.is_struct(v.elem)]
        names = ", ".join(f"_v{i}" for i in records)
        if mapped is None:
            mapped = _dedup([a for v in args for a in v.axes])
            if all(v.axes == mapped if self.is_struct(v.elem) else not v.axes for v in args):
                result, mapped = mapped, ()
        op = f"lambda {names}: {body}"
        if len(records) > 1:
            # A contraction can leave different outer axes on the operands.
            # Compare the corresponding field shapes after those axes.
            outer = [tuple(a for a in args[i].axes if a not in mapped) for i in records]
            ranks = tuple(map(len, outer)) if len(set(outer)) > 1 else ()
            op = f"_aligned_fields({op}, {ranks!r})"
        tree = f"jax.tree_util.tree_map({op}, {names})"
        v = self._lift(args, mapped, tree, args[records[0]].elem)
        return v if result is None else Val(v.code, result, v.elem)

    def _product_consumers(self, stmts):
        """Pair a call with its only reader in the same straight-line scope."""
        if stmts is not self.info.node.body or self.comp.inspect_entry == self.info.node.name:
            return {}
        pairs = {}
        for i, stmt in enumerate(stmts):
            if not isinstance(stmt, (A.AssignStmt, A.ExprStmt)):
                continue
            rhs = stmt.value if isinstance(stmt, A.AssignStmt) else stmt.expr
            if isinstance(rhs, A.ReduceExpr):
                operand = rhs.body
            elif isinstance(rhs, A.Contract):
                operand = rhs.left
            else:
                continue
            if isinstance(operand, A.Name):
                source = self.info.single_use_defs.get(operand.id)
                if not source or not isinstance(source.target, A.Name) or not isinstance(source.value, A.CallExpr):
                    continue
                # A contraction also reads the weights. Don't move that read
                # across a statement that could supply or replace them.
                if isinstance(rhs, A.Contract) and (not i or stmts[i-1] is not source):
                    continue
                pairs[id(source)] = i, rhs
        return pairs

    def _reduce_product(self, reduction, call, *, named=False):
        """Fuse a two-tuple comprehension with a reduction of its second tuple."""
        contract = isinstance(reduction, A.Contract)
        if contract:
            op, red = "sum", self._axes(reduction.axes)
            if not isinstance(reduction.right, A.Name) or reduction.right.id not in self.env:
                return None
        else:
            op = reduction.op
            if op not in ("sum", "min", "max") or any(d.kind not in ("ident", "tuple") for d in reduction.dims):
                return None
            red = [a for d in reduction.dims for a in self._dims(d)]
        target = call.callee
        actual, named_dims, outputs = (), (), ()
        if isinstance(target, A.DimBind):
            outputs = target.out_dims or ()
            if len(outputs) > 1:
                return None
            actual, named_dims, target = target.in_dims, target.named_dims, target.callee
        fn = self.an.funcs.get(target.id) if isinstance(target, A.Name) else None
        if (not fn or not fn.return_shape or not call.args or len(fn.in_dims) != 2
                or not fn.pack_dims.issuperset(fn.in_dims) or len(fn.param_shapes) != len(call.args)
                or not fn.node.body or not isinstance(fn.node.body[-1], A.ExprStmt)):
            return None
        spatial, kernel = fn.in_dims
        setup, comp = fn.node.body[:-1], fn.node.body[-1].expr
        if (not isinstance(comp, A.Broadcast) or len(comp.axes) != 2 or comp.axes[1] != kernel
                or fn.return_shape.axes != tuple(comp.axes)
                or any(not isinstance(st, (A.DomainDecl, A.AssertStmt)) for st in setup)):
            return None
        grid = comp.axes[0]
        if grid != spatial and fn.pack_sources.get(grid) != spatial:
            return None
        if outputs and grid == spatial:
            return None
        # The second tuple either comes from a pointwise tensor argument or
        # takes its lengths from the caller. Other arguments must be scalars.
        shape_only = fn.shape_inputs == (kernel,)
        if not shape_only and (contract or len(call.args) != 2):
            return None
        expected = [(spatial,)] + ([()] * (len(call.args) - 1) if shape_only else [(kernel,)])
        if (any(axes != want or ell for want, (axes, ell, _) in zip(expected, fn.param_shapes))
                or fn.return_shape.elem != "float"):
            return None
        # Slicing the kernel is valid only for pointwise reads. Explicit
        # gathers must read the image, never another kernel position.
        x = fn.node.params[0].name
        for node in _walk_expr(comp.body):
            if isinstance(node, A.Block) and any(b.name == x for b in node.bindings):
                return None
            if isinstance(node, A.IndexExpr):
                if not isinstance(node.tensor, A.Name) or node.tensor.id != x:
                    return None
            elif isinstance(node, A.CallExpr):
                if (not isinstance(node.callee, A.Name) or node.callee.id not in PREDICATE_REDUCTIONS
                        or len(node.args) != 1 or not (shape := self.an.vector_shape(node.args[0])) or not shape.pack):
                    return None
            elif not isinstance(node, (A.Block, A.Name, A.Coordinate, A.SizeExpr, A.Num, A.Binary, A.Unary, A.IfExpr)):
                return None
        mapping = self._call_axes(fn.in_dims, actual, named_dims)
        axes, offsets = tuple(mapping[spatial]), tuple(mapping[kernel])
        result = axes if grid == spatial else self._axes((grid,))
        if outputs:
            result = tuple(self._dims(outputs[0]))
        if len(axes) != len(result):
            return None
        if set(offsets) != set(red) or not axes or not offsets or set(axes).intersection(offsets):
            return None
        weights = self.env[reduction.right.id] if contract else None
        image, *extras = [self.emit_expr(a) for a in call.args]
        if not shape_only:
            weights = extras.pop()
        if set(image.axes) != set(axes) or any(v.axes or v.elem not in ("int", "float", "bool") for v in extras):
            return None
        if weights and (set(weights.axes) != set(offsets) or weights.elem != "float"):
            return None
        image = self._transpose(image, axes)
        source, step, shape = self.fresh("_image"), self.fresh("_offset"), self.fresh("_shape")
        self.stmts_out.append(f"{source} = jnp.asarray({image.code})")
        dtypes = [source]
        if weights:
            weights = self._transpose(weights, offsets)
            filt = self.fresh("_kernel")
            self.stmts_out.append(f"{filt} = jnp.asarray({weights.code})")
            self.stmts_out.append(f"{shape} = {filt}.shape")
            weight = Val(f"{filt}.reshape(-1)[_i]", (), weights.elem)
            dtypes.append(filt)
        else:
            self.stmts_out.append(f"{shape} = ({', '.join(self.size_of(a) for a in offsets)},)")
        if named:
            self._register_sizes_from_val(image, source)
            if weights:
                self._register_sizes_from_val(weights, filt)
        inner = _FnEmitter(self.comp, fn)
        inner.packs = {spatial: tuple(f"$x{i}" for i in range(len(axes))),
                       kernel: tuple(f"$k{i}" for i in range(len(offsets)))}
        inner.env[x] = replace(image, axes=inner.packs[spatial], code=source)
        inner._register_sizes_from_val(inner.env[x], source)
        for i, axis in enumerate(inner.packs[kernel]):
            inner.sizes[axis] = f"{shape}[{i}]"
        if not shape_only:
            inner.env[fn.node.params[1].name] = weight
        for param, v in zip(fn.node.params[1:], extras):
            arg = self.fresh("_scalar")
            self.stmts_out.append(f"{arg} = {v.code}")
            inner.env[param.name] = replace(v, code=arg)
            if v.elem == "float":
                dtypes.append(arg)
        # Compute the grid once, before tracing the offset loop. A stride
        # changes the accumulator shape, while image reads keep their axes.
        for slot, origin in fn.pack_sources.items():
            inner.packs[slot] = tuple(f"${slot}_{i}" for i in range(len(mapping[origin])))
        inner.tmp_counter = self.tmp_counter
        inner._emit_stmts(setup)
        self.tmp_counter = inner.tmp_counter
        self.stmts_out.extend(inner.stmts_out)
        inner.stmts_out.clear()
        sizes = [inner.size_of(a) for a in inner.packs[grid]]
        if named and grid != spatial:
            for a, size in zip(result, sizes):
                self._bind_size(a, size)
        inner.env["$" + kernel] = self._components(
            Val(f"_coord[{i}]", (), "int") for i in range(len(offsets)))
        value = inner.emit_expr(comp.body)
        if not set(value.axes).issubset(inner.packs[grid]):
            return None
        code = inner._align_to(value, inner.packs[grid])
        if contract:
            code = f"({code}) * {weight.code}"
        combine, init = {"sum": ("add", "0"), "min": ("minimum", "jnp.inf"),
                         "max": ("maximum", "-jnp.inf")}[op]
        self.stmts_out.append(f"def {step}(_acc, _i):")
        self.stmts_out.append(f"    _coord = jnp.unravel_index(_i, {shape})")
        self.stmts_out.extend("    " + line for line in inner.stmts_out)
        self.stmts_out.append(f"    return jnp.{combine}(_acc, {code}), None")
        seed = self.fresh("_seed")
        self.stmts_out.append(f"{seed} = jnp.full(({', '.join(sizes)},), {init}, dtype=jnp.result_type({', '.join(dtypes)}, 0.0))")
        if op == "sum":
            # The transpose of addition needs no old accumulator. Recompute
            # one offset's reads instead of saving them all for the backward pass.
            step = f"jax.checkpoint({step}, prevent_cse=False)"
        # Even a zero-trip scan traces the kernel read, which has no valid index.
        scan = f"jax.lax.scan({step}, {seed}, jnp.arange(math.prod({shape})))[0]"
        return Val(f"({scan} if math.prod({shape}) else {seed})", result)

    def _gather_coordinates(self, tensor, targets, index):
        parts = index.parts() or ()
        if len(targets) != len(parts) or len(set(targets)) != len(targets):
            raise CompileError(f"expected one coordinate per distinct axis in {targets}")
        axes = _dedup(a for part in parts for a in part.axes)
        shared = tuple(a for a in tensor.axes if a in axes and a not in targets)
        tail = tuple(a for a in tensor.axes if a not in axes and a not in targets)
        # Adjacent advanced indices give the broadcast coordinate axes first.
        source = self._transpose(tensor, shared + tuple(targets) + tail)
        indices = [self._align_to(Val(f"jnp.arange({self.size_of(a)})", (a,), "int"), axes)
                   for a in shared]
        for axis, part in zip(targets, parts):
            code = self._align_to(part, axes)
            indices.append(f"_clip_index({code}, {self.size_of(axis)})")
        return Val(f"{source.code}[{', '.join(indices)}]", axes + tail, tensor.elem)

    def _index(self, tv: Val, expr: A.IndexExpr) -> Val:
        cur = tv
        for item in expr.items:
            tgt_axes = self._dims(item.target)
            iv = self.emit_expr(item.expr)
            if len(tgt_axes) == 1:
                if iv.sub_vals and len(iv.sub_vals) == 1:
                    iv = iv.sub_vals[0]
                ax = tgt_axes[0]
                pos = cur.axes.index(ax)
                rem_axes = cur.axes[:pos] + cur.axes[pos + 1 :]
                shared = [a for a in iv.axes if a in rem_axes]
                if self.is_struct(cur.elem) and iv.axes:
                    new = tuple(a for a in iv.axes if a not in rem_axes)
                    outer = cur.axes[:pos] + new + cur.axes[pos + 1:]
                    # The source axis stays inside take even for a permutation p[e=ids[e]].
                    source = replace(cur, axes=cur.axes[:pos] + ("$source",) + cur.axes[pos + 1:])
                    cur = self._record_op([source, iv], "_take(_v0, _v1, axis=0)", mapped=outer)
                elif not shared:
                    if not iv.axes:
                        cur = self._take_scalar(cur, ax, iv.code)
                    else:
                        code = f"_take({cur.code}, {iv.code}, {pos})"
                        new_axes = cur.axes[:pos] + iv.axes + cur.axes[pos + 1 :]
                        cur = Val(code, new_axes, cur.elem)
                elif set(iv.axes).issubset(set(rem_axes)):
                    # All axes of `iv` are already present on `cur` (e.g. batched `v1[vo=y]` where v1:[b pos vo], y:[b pos]):
                    # align `iv` to `rem_axes`, insert dim at `pos`, and `jnp.take_along_axis` + squeeze `pos`!
                    aligned_iv = f"_clip_index({self._align_to(iv, rem_axes)}, {cur.code}.shape[{pos}])"
                    code = f"jnp.squeeze(jnp.take_along_axis({cur.code}, jnp.expand_dims({aligned_iv}, axis={pos}), axis={pos}), axis={pos})"
                    cur = Val(code, rem_axes, cur.elem)
                else:
                    # Partially shared axes (e.g. `z[e = tp]` where `z:[n e]`, `tp:[n r]`):
                    # align `iv` to `cur.axes` with `new_iv[0]` at `pos`, then `jnp.take_along_axis`!
                    new_iv = [a for a in iv.axes if a not in rem_axes]
                    if len(new_iv) == 1:
                        target_iv_axes = cur.axes[:pos] + (new_iv[0],) + cur.axes[pos + 1 :]
                        aligned_iv = self._align_to(iv, target_iv_axes)
                        idx_var = self.fresh("_ix")
                        self.stmts_out.append(f"{idx_var} = _clip_index({aligned_iv}, {cur.code}.shape[{pos}])")
                        code = f"jnp.take_along_axis({cur.code}, {idx_var}, axis={pos})"
                        cur = Val(code, target_iv_axes, cur.elem)
                    else:
                        raise CompileError(f"indexing '{ax}' with partially shared axes {shared} not yet supported")
            else:
                cur = self._gather_coordinates(cur, tgt_axes, iv)
        return cur

    def _contract(self, lv: Val, rv: Val, axes: Tuple[str, ...]) -> Val:
        lv, rv = self._check_shared(lv, rv)
        contracted = set(axes)
        out_axes = _dedup([a for a in lv.axes + rv.axes if a not in contracted])
        lmap: Dict[str, str] = {}
        for ax in lv.axes + rv.axes:
            if ax not in lmap:
                lmap[ax] = EINSUM_POOL[len(lmap)]
        s_l = "".join(lmap[a] for a in lv.axes)
        s_r = "".join(lmap[a] for a in rv.axes)
        s_o = "".join(lmap[a] for a in out_axes)
        if self.is_struct(lv.elem) or self.is_struct(rv.elem):
            # Ellipses stand for matching field-local suffixes of arbitrary rank.
            if self.is_struct(lv.elem):
                s_l += "..."
            if self.is_struct(rv.elem):
                s_r += "..."
            spec = f"{s_l},{s_r}->{s_o}..."
            return self._record_op([lv, rv], f"jnp.einsum({spec!r}, _v0, _v1)", mapped=(), result=out_axes)
        if lv.elem == rv.elem == "bool":
            lv, rv = self._number(lv), self._number(rv)
        return Val(f"jnp.einsum({f'{s_l},{s_r}->{s_o}'!r}, {lv.code}, {rv.code})", out_axes, self._operator_elem(lv, rv))

    def _broadcast(self, v: Val, target: Tuple[str, ...]) -> Val:
        if set(v.axes) == set(target):
            return self._transpose(v, target)
        return self._repeat(v, target, [self.size_of(a) for a in target])

    def _lead(self, v: Val, shape: Shape) -> Val:
        parts = v.parts()
        if parts is None:
            return self._broadcast(v, self._axes(shape.axes))
        parts = tuple(self._lead(p, s) for p, s in zip(parts, shape.tuple_parts()))
        return Val("(" + ", ".join(p.code for p in parts) + ")", (), v.elem, sub_vals=parts)

    def _repeat(self, v: Val, target: Tuple[str, ...], sizes: List[str]) -> Val:
        shape = f"({', '.join(sizes)},)"
        if not self.is_struct(v.elem):
            return Val(f"jnp.broadcast_to({_FnEmitter._align_to(self, v, target)}, {shape})", target, v.elem)
        # Repeat every field over the missing outer axes, ahead of its own indices.
        v = self._transpose(v, tuple(a for a in target if a in v.axes))
        slots = ", ".join(":" if a in v.axes else "None" for a in target)
        op = f"lambda _a: jnp.broadcast_to(jnp.asarray(_a)[{slots}], {shape} + jnp.shape(_a)[{len(v.axes)}:])"
        return Val(f"jax.tree_util.tree_map({op}, {v.code})", target, v.elem)

    def _take_scalar(self, value, axis, index):
        pos = value.axes.index(axis)
        if self.is_struct(value.elem):
            code = f"jax.tree_util.tree_map(lambda _a: _take(_a, {index}, axis={pos}), {value.code})"
        else:
            code = f"_take({value.code}, {index}, axis={pos})"
        return Val(code, value.axes[:pos] + value.axes[pos + 1:], value.elem)

    def emit_expr(self, expr: A.Expr) -> Val:
        value = self._emit_expr(expr)
        for axis in self.an.step_axes.get(id(expr), ()):
            offset = self.env.get("offset:" + axis, self.env[axis])
            value = self._take_scalar(value, axis, offset.code)
        if self.trace_step and isinstance(expr, A.Name) and expr.id in self.env:
            self._observe(expr.span, value)
        return value

    def _field(self, record: Val, name: str) -> Val:
        if not self.is_struct(record.elem):
            raise CompileError(f"cannot resolve member '.{name}' on '{record.elem}'")
        field = self.an.types[record.elem].fields[name]
        field = field.as_field(record.field_renames, self.an.types)
        return Val(f"{record.code}[{name!r}]", _dedup(record.axes + field.axes), field.elem,
                   field_renames=field.field_renames)

    @staticmethod
    def _components(parts):
        parts = tuple(parts)
        return Val("(" + ", ".join(p.code for p in parts) + ",)", (), parts[0].elem, sub_vals=parts)

    def _unary(self, operator, v):
        if v.sub_vals:
            return self._components(self._unary(operator, part) for part in v.sub_vals)
        op = "~" if operator == "not" else operator
        if self.is_struct(v.elem):
            return Val(f"jax.tree_util.tree_map(lambda _a: {op}_a, {v.code})", v.axes, v.elem)
        if operator != "not":
            v = self._number(v)
        if op == "-" and self._integer(v.elem):
            return Val(f"_int_op(lambda x: -x, {v.code})", v.axes, "int")
        return replace(v, code=f"({op}{v.code})")

    def _binary(self, operator, lv, rv):
        if lv.sub_vals or rv.sub_vals:
            left = lv.sub_vals or (lv,) * len(rv.sub_vals)
            right = rv.sub_vals or (rv,) * len(lv.sub_vals)
            if len(left) != len(right):
                raise CompileError("index tuples require equal arity")
            return self._components(self._binary(operator, l, r) for l, r in zip(left, right))
        lv, rv = self._check_shared(lv, rv)
        if operator in ("min", "max"):
            axes = _dedup(lv.axes + rv.axes)
            left, right = self._align_to(lv, axes), self._align_to(rv, axes)
            fn = "jnp.minimum" if operator == "min" else "jnp.maximum"
            code = (f"_int_op({fn}, {left}, {right})" if self._integer(lv.elem) and self._integer(rv.elem)
                    else f"{fn}({left}, {right})")
            return Val(code, axes, join_elem(self.an.types, lv.elem, rv.elem))
        op = PY_BINOP[operator]
        if self.is_struct(lv.elem) or self.is_struct(rv.elem):
            return self._record_op([lv, rv], f"_v0 {op} _v1")

        logical = operator in ("==", "!=", "<", "<=", ">", ">=", "and", "or")
        if not logical and "float" not in (lv.elem, rv.elem):
            lv, rv = self._number(lv), self._number(rv)
        axes = _dedup(lv.axes + rv.axes)
        lc = self._align_to(lv, axes)
        rc = self._align_to(rv, axes)
        out_elem = "bool" if logical else self._operator_elem(lv, rv)
        if self._integer(lv.elem) and self._integer(rv.elem):
            if op != "/":
                return Val(f"_int_op(lambda x, y: x {op} y, {lc}, {rc})", axes, out_elem)
            out_elem = "float"
            lc, rc = (f"jnp.asarray({x}, dtype=float)" for x in (lc, rc))
        return Val(f"({lc} {op} {rc})", axes, out_elem)

    def _emit_expr(self, expr: A.Expr) -> Val:
        if isinstance(expr, A.Block):
            outer = self.env
            self.env = dict(outer)
            try:
                for b in expr.bindings:
                    v = self.emit_expr(b.init)
                    tmp = self.fresh("_local")
                    self.stmts_out.append(f"{tmp} = {v.code}")
                    parts = tuple(replace(part, code=f"{tmp}[{i}]") for i, part in enumerate(v.sub_vals or ()))
                    self.env[b.name] = replace(v, code=tmp, sub_vals=parts or None)
                return self.emit_expr(expr.result)
            finally:
                self.env = outer
        if isinstance(expr, A.Broadcast):
            return self._lead(self.emit_expr(expr.body), self.an.vector_shape(expr))
        # Fuse multi-op elementwise struct arithmetic into a single `tree_map`
        if isinstance(expr, (A.Binary, A.Unary)):
            fused = self._try_fused_struct_expr(expr)
            if fused is not None:
                return fused

        if isinstance(expr, A.Typed):
            code = _literal_code(expr)
            if code is None:
                return self.emit_expr(expr.value)
            axes = tuple(d.name for d in expr.ty.shape.flat_items) if expr.ty.shape else ()
            return Val(code, axes, expr.ty.elem)

        if isinstance(expr, A.Num):
            return Val(expr.text, (), "int" if expr.text.isdigit() else "float")

        if isinstance(expr, A.Coordinate):
            if "$" + expr.id in self.env:
                return self.env["$" + expr.id]
            if expr.id in self.packs:
                return self._components(Val(f"jnp.arange({self._axis_size(a)})", (a,), "int")
                                        for a in self._axes((expr.id,)))
            return Val(f"jnp.arange({self.size_of(expr.id)})", self._axes((expr.id,)), "int")

        if isinstance(expr, A.Name):
            if expr.id in self.env:
                return self.env[expr.id]
            if expr.id == "inf":
                return Val("jnp.inf", (), "float")
            if expr.id == "pi":
                return Val("math.pi", (), "float")
            if expr.id == "true":
                return Val("True", (), "bool")
            if expr.id == "false":
                return Val("False", (), "bool")
            file_globals = self.an.globals_by_file.get(self.path, self.an.globals_)
            if expr.id in file_globals:
                sh = file_globals[expr.id]
                return Val(py_name(expr.id), sh.axes, sh.elem)
            if expr.id in self.axis_alias:
                return Val(f"jnp.arange({self.size_of(expr.id)})", self._axes((expr.id,)), "int")
            return self._emit_expr(A.SizeExpr(expr.span, expr))

        if isinstance(expr, A.SizeExpr):
            if isinstance(expr.expr, A.Name):
                if expr.expr.id in self.packs:
                    return self._components(Val(self._axis_size(a), (), "int") for a in self._axes((expr.expr.id,)))
                key = f"|{expr.expr.id}|"
                if self.info.extent_axes.get(expr.expr.id) or key in self.env:
                    if key not in self.env:
                        name = expr.expr.id
                        if name in self.env or name in self.an.globals_by_file[self.path]:
                            return self.emit_expr(expr.expr)
                        raise CompileError(f"missing lengths for {key}")
                    return self.env[key]
                return Val(self.size_of(expr.expr.id), (), "int")
            inner = self.emit_expr(expr.expr)
            return Val(f"jnp.abs({inner.code})", inner.axes, inner.elem)

        if isinstance(expr, A.LoopExpr):
            return self._emit_loop_expr(expr)

        if isinstance(expr, A.TupleExpr):
            vals = [self.emit_expr(it) for it in expr.items]
            # Tuple of distinct values (e.g. `(d_x, GptBlockW(...))` from combined VJP)
            if any(self.is_struct(v.elem) for v in vals) or len({v.axes for v in vals}) > 1:
                elems = "(" + ", ".join(v.elem for v in vals) + ")"
                return Val("(" + ", ".join(v.code for v in vals) + ")", (), elems, sub_vals=tuple(vals))
            axes = _dedup([a for v in vals for a in v.axes])
            aligned = [self._align_to(v, axes) for v in vals]
            elems = "(" + ", ".join(v.elem for v in vals) + ")"
            return Val("(" + ", ".join(aligned) + ")", axes, elems, sub_vals=tuple(vals))

        if isinstance(expr, A.Unary):
            return self._unary(expr.op, self.emit_expr(expr.operand))

        if isinstance(expr, A.Binary):
            return self._binary(expr.op, self.emit_expr(expr.left), self.emit_expr(expr.right))

        if isinstance(expr, A.IfExpr):
            cv = self.emit_expr(expr.cond)
            tv = self.emit_expr(expr.then_expr)
            ev = self.emit_expr(expr.else_expr)

            def select(left, right, cv=cv):
                operands = self._check_shared(cv, left, right)
                axes = _dedup(cv.axes + left.axes + right.axes)
                cc, tc, ec = (self._align_to(v, axes) for v in operands)
                where = "_int_where" if self._integer(left.elem) and self._integer(right.elem) else "jnp.where"
                shape = self.an.vector_shape(expr)
                if axes and shape and shape.has_ellipsis:
                    code = f"_where_tail({where}, {cc}, {tc}, {ec})"
                else:
                    code = f"{where}({cc}, {tc}, {ec})"
                return Val(code, axes, join_elem(self.an.types, left.elem, right.elem))

            if (shape := self.an.vector_shape(expr)) and shape.pack:
                count = len(self._axes((shape.pack,)))
                def part(v, i):
                    return v.sub_vals[i] if v.sub_vals else v
                return self._components(select(part(tv, i), part(ev, i), part(cv, i)) for i in range(count))
            if tv.sub_vals or ev.sub_vals:
                if not tv.sub_vals or not ev.sub_vals or len(tv.sub_vals) != len(ev.sub_vals):
                    raise CompileError("conditional tuple arity mismatch")
                parts = tuple(select(l, r) for l, r in zip(tv.sub_vals, ev.sub_vals))
                return Val("(" + ", ".join(v.code for v in parts) + ")", (), tv.elem, parts)
            if self.is_struct(tv.elem) or self.is_struct(ev.elem):
                return self._record_op([cv, tv, ev], "jnp.where(_v0, _v1, _v2)")
            return select(tv, ev)

        if isinstance(expr, A.Contract):
            if isinstance(expr.left, A.CallExpr):
                streamed = self._reduce_product(expr, expr.left)
                if streamed is not None:
                    return streamed
            lv = self.emit_expr(expr.left)
            rv = self.emit_expr(expr.right)
            return self._contract(lv, rv, self._axes(expr.axes))

        if isinstance(expr, A.ReduceExpr):
            if len(expr.dims) == 1 and expr.dims[0].kind == "pack_of":
                return self._emit_tuple_reduction(expr)
            if isinstance(expr.body, A.CallExpr):
                streamed = self._reduce_product(expr, expr.body)
                if streamed is not None:
                    return streamed
            red_axes = [a for d in expr.dims for a in self._dims(d)]
            if "*" in red_axes:
                jnp_op = JNP_REDUCE.get(expr.op, "jnp.sum")
                member_var = next((a for a in red_axes if a != "*"), None)
                if member_var is None:
                    bv = self.emit_expr(expr.body)
                    if expr.op in JNP_REDUCE:
                        return self._reduce(expr.op, bv, ("*",))
                    return Val(f"{jnp_op}({bv.code})", (), "float")
                # Find the struct expression accessed via `.member_var` and lower via `jax.tree_util.tree_leaves`.
                struct_ref = [None]
                def _find_struct(ex):
                    if isinstance(ex, A.MemberExpr) and ex.attr == member_var:
                        struct_ref[0] = self.emit_expr(ex.obj)
                        return A.Name(ex.span, "__leaf__")
                    if isinstance(ex, A.Binary):
                        return A.Binary(ex.span, ex.op, _find_struct(ex.left), _find_struct(ex.right))
                    if isinstance(ex, A.Unary):
                        return A.Unary(ex.span, ex.op, _find_struct(ex.operand))
                    if isinstance(ex, A.CallExpr):
                        return A.CallExpr(ex.span, ex.callee, [_find_struct(a) for a in ex.args])
                    return ex
                sub_body = _find_struct(expr.body)
                if struct_ref[0] is not None:
                    saved = self.env.get("__leaf__")
                    self.env["__leaf__"] = Val("_lf", (), "float")
                    lv = self.emit_expr(sub_body)
                    if saved is None:
                        self.env.pop("__leaf__", None)
                    else:
                        self.env["__leaf__"] = saved
                    leaves_expr = f"jax.tree_util.tree_leaves({struct_ref[0].code})"
                    if expr.op in PREDICATE_REDUCTIONS:
                        return Val(f"{jnp_op}(jnp.stack([{jnp_op}({lv.code}) for _lf in {leaves_expr}]))", (), "bool")
                    if expr.op == "mean":
                        return Val(f"(sum(jnp.sum({lv.code}) for _lf in {leaves_expr}) / sum(_lf.size for _lf in {leaves_expr}))", (), "float")
                    comb = {"sum": "sum", "max": "max", "min": "min"}.get(expr.op, "sum")
                    return Val(f"{comb}({jnp_op}({lv.code}) for _lf in {leaves_expr})", (), "float")
            red_set = set(red_axes)
            if expr.op == "sum":
                # A broadcast over axes already present is only a permutation.
                # Drop it here when those same axes are about to be summed out.
                summand = expr.body
                if isinstance(summand, A.Broadcast) and set(summand.axes) == set(red_axes):
                    inner = self.an.vector_shape(summand.body)
                    if set(summand.axes).issubset(inner.axes):
                        summand = summand.body
                factors = _flatten_mul(summand)
                # Pattern 1: O(N*D) scatter-add for `sum{red_axes} val * (idx == ax)`!
                if len(factors) == 2:
                    scat = self._try_emit_scatter_add(factors, red_set)
                    if scat is not None:
                        return scat
                # Pattern 2: Fuse `sum{axes} (f0 * f1 * ...)` into a single `jnp.einsum`!
                if len(factors) >= 2:
                    fvals = self._check_shared(*(self.emit_expr(f) for f in factors))
                    if not any(self.is_struct(v.elem) for v in fvals):
                        all_ax = _dedup([a for v in fvals for a in v.axes])
                        if len(all_ax) <= len(EINSUM_POOL):
                            lmap = {ax: EINSUM_POOL[i] for i, ax in enumerate(all_ax)}
                            in_specs = ["".join(lmap[a] for a in v.axes) for v in fvals]
                            out_axes = tuple(a for a in all_ax if a not in red_set)
                            out_spec = "".join(lmap[a] for a in out_axes)
                            spec = f"{','.join(in_specs)}->{out_spec}"
                            if all(v.elem == "bool" for v in fvals):
                                fvals = [self._number(v) for v in fvals]
                            args = ", ".join(v.code for v in fvals)
                            return Val(f"jnp.einsum({spec!r}, {args})", out_axes, self._operator_elem(*fvals))

            bv = self.emit_expr(expr.body)
            if expr.op in JNP_REDUCE:
                return self._reduce(expr.op, bv, tuple(red_axes))
            # User-defined reduction (`lse`, `var`) -> lower as a function call
            if expr.op in self.an.funcs:
                return self._emit_user_call(
                    self.an.funcs[expr.op],
                    expr.dims,
                    None,
                    [bv],
                )
            raise CompileError(f"unsupported reduction '{expr.op}'")

        if isinstance(expr, A.AxisOp):
            tv = self.emit_expr(expr.tensor)
            cur = tv
            for op in expr.ops:
                src = self._dims(op.source)
                dst = self._dims(op.target)
                # Pure rename (1 -> 1): zero runtime cost!
                if len(src) == 1 and len(dst) == 1:
                    if src[0] in self.sizes and dst[0] not in self.sizes:
                        self._set_size(dst[0], self.sizes[src[0]])
                    new_axes = tuple(dst[0] if a == src[0] else a for a in cur.axes)
                    cur = Val(cur.code, new_axes, cur.elem)
                    continue
                # Ravel (N -> 1): transpose src adjacent, reshape to -1
                if len(src) > 1 and len(dst) == 1:
                    first_pos = min(cur.axes.index(a) for a in src)
                    before = tuple(a for a in cur.axes[:first_pos] if a not in src)
                    after = tuple(a for a in cur.axes[first_pos:] if a not in src)
                    aligned = self._transpose(cur, before + tuple(src) + after)
                    tv_name = self.fresh("_rv")
                    self.stmts_out.append(f"{tv_name} = {aligned.code}")
                    shape_parts = [f"{tv_name}.shape[{i}]" for i in range(len(before))]
                    shape_parts.append("-1")
                    shape_parts.extend(f"{tv_name}.shape[{len(before) + len(src) + i}]" for i in range(len(after)))
                    cur = Val(f"{tv_name}.reshape(({', '.join(shape_parts)},))", before + (dst[0],) + after, cur.elem)
                    continue
                # Unravel (1 -> N): reshape using known sizes and -1 for unknown
                if len(src) == 1 and len(dst) > 1:
                    pos = cur.axes.index(src[0])
                    tv_name = self.fresh("_ur")
                    self.stmts_out.append(f"{tv_name} = {cur.code}")
                    shape_parts = [f"{tv_name}.shape[{i}]" for i in range(pos)]
                    unknown_used = False
                    for d in dst:
                        if d in self.sizes:
                            shape_parts.append(self.size_of(d))
                        elif not unknown_used:
                            shape_parts.append("-1")
                            unknown_used = True
                        else:
                            raise CompileError(f"unravel '{op.target.display()}={src[0]}': multiple unknown sizes")
                    shape_parts.extend(f"{tv_name}.shape[{i}]" for i in range(pos + 1, len(cur.axes)))
                    new_axes = cur.axes[:pos] + tuple(dst) + cur.axes[pos + 1 :]
                    res_var = self.fresh("_urv")
                    self.stmts_out.append(f"{res_var} = {tv_name}.reshape(({', '.join(shape_parts)},))")
                    cur = Val(res_var, new_axes, cur.elem)
                    self._register_sizes_from_val(cur, res_var)
                    continue
            return cur

        if isinstance(expr, A.IndexExpr):
            tv = self.emit_expr(expr.tensor)
            return self._index(tv, expr)

        if isinstance(expr, A.MemberExpr):
            return self._field(self.emit_expr(expr.obj), expr.attr)

        if isinstance(expr, A.CallExpr):
            return self._emit_call(expr)

        if isinstance(expr, A.StructLit):
            tinfo = self.an.types[expr.type_name]
            entries: List[str] = []
            extra_axes: List[str] = []
            emitted_fields: List[Tuple[str, Val]] = []
            for fname, fexpr in expr.fields:
                fv = self.emit_expr(fexpr)
                emitted_fields.append((fname, fv))
                exp_axes = tinfo.fields[fname].axes
                for ax in fv.axes:
                    if ax not in exp_axes:
                        extra_axes.append(ax)
            ext = _dedup(extra_axes)
            broadcast = any(not set(ext).issubset(v.axes) for _, v in emitted_fields)
            values = []
            for i, (fname, fv) in enumerate(emitted_fields):
                target = tuple(a for a in ext if a in fv.axes) + tinfo.fields[fname].axes
                fv = self._broadcast(fv, target)
                values.append(fv)
                entries.append(f"{fname!r}: " + (f"_v{i}" if broadcast else fv.code))
            body = "{" + ", ".join(entries) + "}"
            if broadcast:
                return self._lift(values, ext, body, expr.type_name)
            return Val(body, ext, expr.type_name)

        raise CompileError(f"unsupported expression node {type(expr).__name__}")

    def _try_emit_scatter_add(
        self,
        factors: List[A.Expr],
        red_set: Set[str],
    ) -> Optional[Val]:
        """Lower `sum{red_axes} val * (idx == ax)` to O(N*D) `_scatter_add(size(ax), idx, val)`."""
        for i_eq, i_val in ((1, 0), (0, 1)):
            eq_e, val_e = factors[i_eq], factors[i_val]
            if not (isinstance(eq_e, A.Binary) and eq_e.op == "=="):
                continue
            def coordinate(expr):
                body = expr.body if isinstance(expr, A.Broadcast) else expr
                if not isinstance(body, A.Name) or body.id in red_set:
                    return None
                if not isinstance(body, A.Coordinate) and body.id in self.env:
                    return None
                # A numeric extent alone is a scalar, not the coordinate it bounds.
                shape = self.an.vector_shape(expr)
                return body.id if shape and shape.axes == (body.id,) else None

            target_ax, idx_e = coordinate(eq_e.right), eq_e.left
            if target_ax is None:
                target_ax, idx_e = coordinate(eq_e.left), eq_e.right
            if target_ax is None:
                continue
            # Ensure target_ax has a known runtime size
            try:
                sz = self.size_of(target_ax)
            except CompileError:
                continue
            val_v = self.emit_expr(val_e)
            idx_v = self.emit_expr(idx_e)
            if self.is_struct(val_v.elem) or target_ax in val_v.axes or target_ax in idx_v.axes:
                continue
            # Unreduced index axes select independent batches. Value-only axes
            # are entire slices added at each destination.
            if idx_v.elem in ("bool", "float") or not red_set.issubset(idx_v.axes):
                continue
            batch_dims = tuple(i for i, a in enumerate(idx_v.axes) if a not in red_set)
            batch = tuple(idx_v.axes[i] for i in batch_dims)
            tail = tuple(a for a in val_v.axes if a not in idx_v.axes)
            updates = self._broadcast(val_v, idx_v.axes + tail)
            if updates.elem == "bool":
                updates = Val(f"jnp.asarray({updates.code}, dtype=jnp.int32)", updates.axes, "int")
            code = f"_scatter_add({sz}, {idx_v.code}, {updates.code}, {batch_dims})"
            return Val(code, batch + (target_ax,) + tail, updates.elem)
        return None

    # ---- call lowering ----

    def _reduce(self, op: str, v: Val, axes: Tuple[str, ...]) -> Val:
        if axes == ("*",):
            fn = JNP_REDUCE[op]
            if op in PREDICATE_REDUCTIONS and self.is_struct(v.elem):
                leaves = f"jax.tree_util.tree_leaves({v.code})"
                return Val(f"{fn}(jnp.stack([{fn}(x) for x in {leaves}]))", (), "bool")
            axes = v.axes
        dims = tuple(v.axes.index(a) for a in axes if a in v.axes)
        if op in INDEX_REDUCTIONS and len(dims) != 1:
            raise CompileError(f"{op} requires one index")
        if op not in PREDICATE_REDUCTIONS:
            v = self._number(v)
        if not dims:
            return v
        kept = tuple(a for a in v.axes if a not in axes)
        axis = dims[0] if len(dims) == 1 else dims
        fn = JNP_REDUCE[op]
        if self.is_struct(v.elem):
            return replace(v, code=f"jax.tree_util.tree_map(lambda x: {fn}(x, axis={axis}), {v.code})", axes=kept)
        elem = "float" if op == "mean" else v.elem
        if op in INDEX_REDUCTIONS:
            elem = "&" + axes[0]
        if op != "mean" and self._integer(v.elem):
            return Val(f"_int_op(lambda x: {fn}(x, axis={axis}), {v.code})", kept, elem)
        return Val(f"{fn}({v.code}, axis={axis})", kept, elem)

    def _emit_ravel(self, axes: Tuple[str, ...]) -> Val:
        sizes = ", ".join(self._axis_size(a) for a in axes)
        return Val(f"_ravel(({sizes},))", axes, "int")

    def _emit_call(self, expr: A.CallExpr) -> Val:
        in_dims: Optional[List[A.DimArg]] = None
        named_dims: List[Tuple[str, A.DimArg]] = []
        out_dims: Optional[List[A.DimArg]] = None
        callee, grad = expr.callee, None
        # `grad{p}(loss)(pp, tk, y)` calls the loss like any other function.
        if isinstance(callee, A.CallExpr):
            grad, callee = callee.callee, callee.args[0]
        if isinstance(callee, A.DimBind):
            in_dims = callee.in_dims
            named_dims = list(callee.named_dims)
            out_dims = callee.out_dims
            callee = callee.callee
        if not isinstance(callee, A.Name):
            raise CompileError("unsupported dynamic callee")
        fname = callee.id

        if fname == "ravel":
            return self._emit_ravel(self._axes([a.id for a in expr.args]))

        arg_vals = self._check_shared(*(self.emit_expr(a) for a in expr.args))

        # Builtin scalar math functions (`exp`, `sqrt`, `erf`, `stopgrad`, ...)
        if fname in JNP_SCALAR:
            jfn = JNP_SCALAR[fname]
            if len(arg_vals) == 1 and self.is_struct(arg_vals[0].elem):
                return Val(f"jax.tree_util.tree_map({jfn}, {arg_vals[0].code})", arg_vals[0].axes, arg_vals[0].elem)
            axes = _dedup([a for v in arg_vals for a in v.axes])
            aligned = [self._align_to(v, axes) for v in arg_vals]
            elem = arg_vals[0].elem if fname == "stopgrad" and arg_vals else "float"
            return Val(f"{jfn}({', '.join(aligned)})", axes, elem)

        # Builtin reduction called with parens
        if fname in JNP_REDUCE and fname not in self.an.funcs:
            bv = arg_vals[0]
            if bv.sub_vals and fname in PREDICATE_REDUCTIONS:
                result = bv.sub_vals[0]
                for part in bv.sub_vals[1:]:
                    result = self._binary("and" if fname == "all" else "or", result, part)
                return result
            red = tuple(a for d in in_dims for a in self._dims(d)) if in_dims else bv.axes
            return self._reduce(fname, bv, red)

        # Resolve first-class dim-bound alias (`upd`, `upp`, `tok`, `stp`)
        if fname in self.an.func_aliases:
            cur = fname
            chain = []
            while cur in self.an.func_aliases:
                al = self.an.func_aliases[cur]
                chain.append(al)
                cur = al.target_fn
            finfo = self.an.funcs[cur]
            al_in: List[A.DimArg] = []
            al_named: List[Tuple[str, A.DimArg]] = []
            al_out: Optional[List[A.DimArg]] = None
            for al in reversed(chain):
                if al.in_dims:
                    al_in = list(al.in_dims)
                al_named.extend(al.named_dims)
                if al.out_dims is not None:
                    al_out = al.out_dims
            if in_dims is None or (len(in_dims) == 0 and not named_dims):
                in_dims = al_in
            named_dims = al_named + named_dims
            if out_dims is None:
                out_dims = al_out
        elif fname in self.an.funcs:
            finfo = self.an.funcs[fname]
        else:
            raise CompileError(f"unknown function '{fname}'")

        for slot, axis in self.an.implicit_calls.get((self.path, expr.span), {}).items():
            named_dims.append((slot, A.DimArg(expr.span, "ident", axis)))
        for slot, i in finfo.ref_inputs.items():
            arg = self.an.vector_shape(expr.args[i])
            if arg and (target := _ix_target(arg.elem)):
                named_dims.append((slot, A.DimArg(expr.span, "ident", target)))
        return self._emit_user_call(finfo, in_dims, out_dims, arg_vals, named_dims=named_dims, grad=grad)

    def _emit_user_call(
        self,
        finfo: FuncInfo,
        in_dims: Optional[List[A.DimArg]],
        out_dims: Optional[List[A.DimArg]],
        arg_vals: List[Val],
        named_dims: Optional[List[Tuple[str, A.DimArg]]] = None,
        grad: Optional[A.Expr] = None,
    ) -> Val:
        fname = finfo.node.name

        # Fast path: pointwise scalar function (e.g. `relu`, `lrelu`, `gelu`, `gelutanh`, `ema`)
        if self.comp.is_pointwise(fname) and not grad:
            if any(self.is_struct(v.elem) for v in arg_vals):
                params = ", ".join(f"_v{i}" for i in range(len(arg_vals)))
                return self._record_op(arg_vals, f"{py_name(fname)}({params})")
            axes = _dedup([a for v in arg_vals for a in v.axes])
            aligned = [self._align_to(v, axes) for v in arg_vals]
            return Val(f"{py_name(fname)}({', '.join(aligned)})", axes, "float")

        dim_map = self._call_axes(finfo.in_dims, in_dims, named_dims)

        # Compute per-arg expected axes & extra axes
        arg_expected: List[List[str]] = []
        arg_extras: List[List[str]] = []
        all_extras: List[str] = []
        for (p_axes, _has_ell, _p_elem), av in zip(finfo.param_shapes, arg_vals):
            exp = [a for pa in p_axes for a in dim_map.get(pa, [pa])]
            exp_set = set(exp)
            ext = [a for a in av.axes if a not in exp_set]
            arg_expected.append(exp)
            arg_extras.append(ext)
            all_extras.extend(ext)
        extra_axes = _dedup(all_extras)

        # Specialize groups on their component axes. The callee never sees a
        # linear position unless the source explicitly requests one.
        prepped_codes: List[str] = []
        prepped_extra_lists: List[Tuple[str, ...]] = []
        for av, exp, ext in zip(arg_vals, arg_expected, arg_extras):
            arg_ext = tuple(a for a in extra_axes if a in ext)
            prepped_extra_lists.append(arg_ext)
            prepped_codes.append(self._transpose(av, arg_ext + tuple(exp)).code)

        fn_expr = py_name(fname)
        # Capture lengths supplied by the caller, never by reference values.
        captured_sizes = {slot: self.sizes[dim_map[slot][0]] for slot in finfo.ref_inputs
                          if dim_map[slot][0] in self.sizes}
        for slot in finfo.shape_inputs:
            for i, axis in enumerate(dim_map[slot]):
                captured_sizes[f"${slot}_{i}"] = self.size_of(axis)
        if out_dims and finfo.return_shape:
            for local, actual in zip(finfo.return_shape.axes, out_dims):
                axes = self._dims(actual)
                if local not in dim_map and local not in finfo.pack_sources and local not in finfo.resized_from and all(a in self.sizes for a in axes):
                    captured_sizes[local] = " * ".join(self.size_of(a) for a in axes)
        groups = [slot for slot, axes in dim_map.items() if len(axes) > 1 or slot in finfo.pack_dims]
        if groups or captured_sizes:
            fn_expr = self.fresh("_specialized")
            sub = _FnEmitter(self.comp, replace(finfo, node=replace(finfo.node, name=fn_expr)))
            for local, size in captured_sizes.items():
                captured = self.fresh("_extent")
                self.stmts_out.append(f"{captured} = {size}")
                sub.sizes[local] = captured
            sub.tmp_counter = self.tmp_counter
            sub.packs = {
                slot: tuple(f"${slot}_{i}" for i in range(len(dim_map[slot])))
                for slot in groups
            }
            for slot, source in finfo.pack_sources.items():
                sub.packs[slot] = tuple(f"${slot}_{i}" for i in range(len(dim_map[source])))
            self.stmts_out.extend(sub.emit())
        if grad:
            # Differentiate one loss, then map over the caller's extra indices.
            op, wrt = (grad.callee.id, grad.in_dims[0].name) if isinstance(grad, A.DimBind) else (grad.id, None)
            i = next((i for i, p in enumerate(finfo.node.params) if p.name == wrt), 0)
            fn_expr = f"jax.{op}({fn_expr}, argnums={i})"
        call_code = self._mapped_call(fn_expr, prepped_codes, extra_axes, prepped_extra_lists)
        if grad:
            # The gradient has the indices and type of its argument.
            slope = Val(call_code, extra_axes + tuple(arg_expected[i]), arg_vals[i].elem)
            if op == "grad":
                return slope
            result = self.fresh("_tuple")
            self.stmts_out.append(f"{result} = {call_code}")
            loss = Val(f"{result}[0]", extra_axes, finfo.return_shape.elem if finfo.return_shape else "float")
            slope = replace(slope, code=f"{result}[1]")
            return Val(result, extra_axes, f"({loss.elem}, {slope.elem})", (loss, slope))

        # Translate the result back to the caller’s names.
        for slot in finfo.pack_sources:
            dim_map[slot] = self._axes((slot,))
        ret = finfo.return_shape or Shape((), "float")
        if ret.sub_shapes is not None:
            sub_vals: List[Val] = []
            result = self.fresh("_tuple")
            self.stmts_out.append(f"{result} = {call_code}")
            for i, sub in enumerate(ret.sub_shapes):
                sub_out = tuple(a for ra in sub.axes for a in dim_map.get(ra, [ra]))
                sub_vals.append(Val(f"{result}[{i}]", extra_axes + sub_out, sub.elem))
            return Val(result, extra_axes, ret.elem, sub_vals=tuple(sub_vals))
        ret_elem = ret.elem
        if out_dims is not None:
            out_groups = [
                tuple(self._dims(out_dims[idx_o])) if idx_o < len(out_dims) else tuple(dim_map.get(a, [a]))
                for idx_o, a in enumerate(ret.axes)
            ]
        else:
            out_groups = [tuple(dim_map.get(a, [a])) for a in ret.axes]

        flat_out_axes = tuple(a for grp in out_groups for a in grp)
        return Val(call_code, extra_axes + flat_out_axes, ret_elem)


# Emitted alongside packed entry points so generated modules remain standalone.
_PACK_ROWS = '''
def _packed_assert(condition, message):
    # Reduce over the caller's implicit batch, including the empty batch.
    def check(values):
        import numpy as np
        failed = np.flatnonzero(np.logical_not(values))
        if failed.size:
            location = f" at packed row {failed[0]}" if np.ndim(values) == 1 else ""
            raise ValueError(message + location)

    if hasattr(jax, "core") and isinstance(condition, jax.core.Tracer):
        # Only transfer the predicate on failure. Under vmap both branches
        # may execute, so the callback also checks the predicate.
        jax.lax.cond(jnp.all(condition), lambda: None, lambda: jax.debug.callback(check, condition))
    else:
        check(condition)


def _segment_arg(reduce, data, coord, owners, size, indices_are_sorted):
    # Segment entries can interleave. Break ties on the original local index.
    best = reduce(data, owners, size, indices_are_sorted=indices_are_sorted)
    match = (data == best[owners]) | (data != data)
    coord = jnp.asarray(coord, dtype=jnp.int32).reshape((-1,) + (1,) * (data.ndim - 1))
    missing = jnp.iinfo(jnp.int32).max
    pos = jax.ops.segment_min(jnp.where(match, coord, missing), owners, size,
                              indices_are_sorted=indices_are_sorted)
    _packed_assert(pos != missing, "argmin/argmax requires nonempty slices")
    return pos


def _scan_rows(step, seed, lengths, owners):
    """Exclusive history and final carry for each contiguous row, including empty ones."""
    if not owners.size:
        return seed[:0], seed
    seed, owners = jnp.asarray(seed), jnp.asarray(owners)
    ends = jnp.cumsum(lengths)
    starts = ends - lengths

    def advance(carry, i):
        row = owners[i]
        local = i - starts[row]
        before = jnp.where(local == 0, seed[row], carry)
        after = step(before, i, row, local, ends[row] - starts[row])
        return after, (before, after)

    _, (before, after) = lax.scan(advance, seed[0], jnp.arange(owners.size))
    empty = (lengths == 0).reshape((-1,) + (1,) * (seed.ndim - 1))
    final = jnp.where(empty, seed, after[jnp.maximum(ends - 1, 0)])
    return before, final


def pack_rows(lengths):
    """Build reusable (row lengths, owner of each flat entry) arrays before JIT."""
    import numpy as np
    n = np.asarray(lengths)
    if n.ndim != 1 or (n.size and n.dtype.kind not in "iu") or np.any(n < 0):
        raise ValueError("row lengths must be a vector of nonnegative integers")
    if sum(map(int, n)) > np.iinfo(np.int32).max:
        raise ValueError("packed row offsets exceed int32")
    n = n.astype(np.int32)
    return n, np.repeat(np.arange(n.size, dtype=np.int32), n)

'''


def _is_extent_decl(stmt):
    return (isinstance(stmt, A.DomainDecl) and stmt.size_expr is None)


def _terminal_scan(info: FuncInfo):
    body = [s for s in info.node.body if not _is_extent_decl(s)]
    if len(body) == 1 and isinstance(body[0], A.ExprStmt):
        loop = body[0].expr
        if isinstance(loop, A.LoopExpr) and loop.kind == "scan":
            return loop
    return None


class _LevelEmitter(_FnEmitter):
    """Trace one dense step per level. Only pack scans crossing the JAX boundary."""

    def _static_shape_expr(self, expr):
        if isinstance(expr, A.Name) and expr.id == self.level and expr.id in self.env:
            return True
        return super()._static_shape_expr(expr)

    def emit_expr(self, expr):
        # Select the stage before projecting its fields. Rebuilding a tuple
        # of all stages at every step would take quadratic tracing work.
        if isinstance(expr, A.MemberExpr) and self.an.step_axes.get(id(expr)) == (self.level,):
            record = self.emit_expr(expr.obj)
            if record.axes[:1] == (self.level,):
                item = self._take_scalar(record, self.level, self.env[self.level].code)
                return self._field(item, expr.attr)
            return self._take_scalar(self._field(record, expr.attr), self.level, self.env[self.level].code)
        return super().emit_expr(expr)

    def _emit_expr(self, expr):
        # A level coordinate is known at trace time. Emit the bounds checks
        # and reads in their respective branches, including on the first step.
        if isinstance(expr, A.IfExpr) and self._static_shape_expr(expr.cond):
            left, right = (self.an.vector_shape(e) for e in (expr.then_expr, expr.else_expr))
            if left == right and left is not None:
                test = self.emit_expr(expr.cond)
                tmp = self.fresh("_choice")
                for header, branch in [(f"if {test.code}:", expr.then_expr), ("else:", expr.else_expr)]:
                    self.stmts_out.append(header)
                    start = len(self.stmts_out)
                    value = self.emit_expr(branch)
                    self.stmts_out.append(f"{tmp} = {value.code}")
                    self.stmts_out[start:] = ["    " + s for s in self.stmts_out[start:]]
                return replace(value, code=tmp)
        return super()._emit_expr(expr)

    def _field(self, record, name):
        field = super()._field(record, name)
        if record.axes[:1] == (self.level,):
            # The tuple is static during tracing. Projection moves no array data.
            return replace(field, code=f"tuple(_item[{name!r}] for _item in {record.code})")
        return field

    def _register_struct_sizes(self, tname, outer_axes, expr, visited, outer_rank):
        if self.level in outer_axes:
            self._register_sizes_from_val(Val(expr, outer_axes, tname), expr)
            return
        super()._register_struct_sizes(tname, outer_axes, expr, visited, outer_rank)

    def _slice_checks(self, val, code):
        if not self.is_struct(val.elem):
            message = f"wrong slice rank for {code}"
            return [f"if any(_slice.ndim != {len(val.axes)-1} for _slice in {code}):",
                    f"    raise ValueError({message!r})"]

        # Each record introduces its own field indices. Compare their lengths
        # within one slice, never across levels or between sibling records.
        checks = []
        def visit(elem, path, label, outer, seen):
            if elem in seen:
                raise CompileError("recursive level record")
            sizes = {}
            for name, field in self.an.types[elem].fields.items():
                leaf = f"{path}[{name!r}]"
                where = f"{label}.{name}"
                axes = outer + tuple((sizes, a) for a in field.axes)
                if self.is_struct(field.elem):
                    visit(field.elem, leaf, where, axes, seen | {elem})
                    continue
                tests = [f"jnp.ndim({leaf}) != {len(axes)}"]
                for i, (scope, axis) in enumerate(axes):
                    size = f"{leaf}.shape[{i}]"
                    previous = scope.setdefault(axis, size)
                    if previous != size:
                        tests.append(f"{size} != {previous}")
                message = f"wrong shape for {where} at level "
                checks.extend([f"    if {' or '.join(tests)}:",
                               f"        raise ValueError({message!r} + str(_idx))"])

        shared = dict(self.bound_sizes)
        visit(val.elem, "_slice", code, tuple((shared, a) for a in val.axes[1:]), set())
        return [f"for _idx, _slice in enumerate({code}):", *checks] if checks else []

    def _take_scalar(self, value, axis, index):
        if axis == self.level and axis not in value.axes:
            return value  # The step already read this length from the selected slice.
        if axis == self.level and value.axes[:1] == (axis,):
            return Val(f"{value.code}[{index}]", value.axes[1:], value.elem)
        return super()._take_scalar(value, axis, index)

    def _index(self, tv: Val, expr: A.IndexExpr) -> Val:
        if self.level not in tv.axes:
            return super()._index(tv, expr)
        if len(expr.items) != 1 or tv.axes[0] != self.level:
            raise CompileError("expected one level selection")
        item = expr.items[0]
        if not item.target or item.target.name != self.level:
            raise CompileError("expected a named level selection")
        pos = self.emit_expr(item.expr)
        if pos.axes or pos.elem != "int":
            raise CompileError("expected a static integer level")
        self.stmts_out.extend([f"if not 0 <= {pos.code} < len({tv.code}):",
                               "    raise ValueError('level index out of range')"])
        shape = self.an.vector_shape(expr)
        return Val(f"{tv.code}[{pos.code}]", shape.axes, tv.elem)

    def emit_fold(self, record_levels=()) -> List[str]:
        """Use dense tuples for level inputs and intermediate scan results."""
        roots = set(record_levels) | {p for ps in self.info.extent_axes.values() for p in ps}
        if len(roots) != 1:
            raise CompileError("a level fold requires one independent level index")
        self.level, = roots
        self.level_sizes = {}
        params = []
        for p, (dims, _, elem) in zip(self.info.node.params, self.info.param_shapes):
            name = py_name(p.name)
            params.append(name)
            val = Val(name, dims, elem)
            self.env[p.name] = val
            self._register_sizes_from_val(val, name)
            self._observe(p.span, val)
        if self.level not in self.sizes:
            raise CompileError("level count must come from an input sequence")
        result = self._name_result(self._emit_stmts(self.info.node.body))
        target = self.info.return_shape
        if (not result or not target or self.level in result.axes
                or set(result.axes) != set(target.axes)):
            raise CompileError("level fold must return a dense tensor")
        final = self._transpose(result, target.axes)
        return [f"def {py_name(self.info.node.name)}({', '.join(params)}):",
                *("    " + line for line in self.stmts_out), f"    return {final.code}"]

    def _register_sizes_from_val(self, val, code):
        if self.level not in val.axes:
            return super()._register_sizes_from_val(val, code)
        if val.axes[0] != self.level:
            raise CompileError("expected level-major slices")
        self._bind_size(self.level, f"len({code})")
        self.stmts_out.extend(self._slice_checks(val, code))
        if self.is_struct(val.elem):
            return
        for i, axis in enumerate(val.axes[1:]):
            if self.info.extent_axes.get(axis) == (self.level,):
                sizes = f"tuple(_slice.shape[{i}] for _slice in {code})"
                previous = self.level_sizes.setdefault(axis, sizes)
                if previous != sizes:
                    message = f"conflicting per-level extents for '{axis}'"
                    self.stmts_out.extend([f"if {previous} != {sizes}:", f"    raise ValueError({message!r})"])
            elif axis in self.bound_sizes:
                message = f"conflicting shared extent for '{axis}'"
                self.stmts_out.extend([f"if any(_slice.shape[{i}] != {self.bound_sizes[axis]} for _slice in {code}):",
                                       f"    raise ValueError({message!r})"])

    def _emit_user_call(self, finfo, in_dims, out_dims, arg_vals, named_dims=None, grad=None):
        if not finfo.dependent_data:
            return super()._emit_user_call(finfo, in_dims, out_dims, arg_vals, named_dims, grad)
        scan = _terminal_scan(finfo)
        if (grad or not scan or scan.axis_var != self.level or in_dims or named_dims
                or any(v.axes != shape[0] for v, shape in zip(arg_vals, finfo.param_shapes))):
            raise CompileError("level fold requires a scan with matching input axes")
        ret = finfo.return_shape
        axes = tuple(d.name for d in out_dims) if out_dims else ret.axes
        if len(axes) != len(ret.axes) or axes[0] != self.level:
            raise CompileError("scan result must retain the level axis")
        args = ", ".join(v.code for v in arg_vals)
        return Val(f"{py_name(finfo.node.name)}({args}, _slices=True)", axes, ret.elem)

    def _emit_loop_expr(self, loop):
        if loop.mode != "index" or len(loop.binds) != 1 or (loop.kind == "scan" and not loop.exclusive):
            raise CompileError("expected a single-carry level fold or exclusive scan")
        bind, = loop.binds
        bound = self.emit_expr(loop.bound).code if loop.bound else self.size_of(loop.axis_var)
        init = self.emit_expr(bind.init)
        slots = self.info.scan_axes.get(loop.span)
        if slots:
            init = replace(init, axes=slots)
        if any(a.startswith("$") for a in init.axes):
            init = replace(init, axes=self.an.vector_shape(loop).axes)
        carry, index = self.fresh("_carry"), self.fresh("_index")
        step = _LevelEmitter(self.comp, self.info)
        step.level = self.level
        step.level_sizes = dict(self.level_sizes)
        step.env, step.sizes = dict(self.env), dict(self.sizes)
        step.env[bind.name] = replace(init, code=carry)
        step.env[loop.axis_var] = Val(index, (), "int")
        step.trace_step = f"{loop.axis_var!r}, {index}"
        step.tmp_counter = self.tmp_counter
        step._register_sizes_from_val(step.env[bind.name], carry)
        step._observe(bind.span, step.env[bind.name])
        result = step._emit_stmts(loop.body)
        if result and (slots or any(a.startswith("$") for a in init.axes)):
            # The checker matched the anonymous output positions to the carry.
            result = replace(result, axes=init.axes)
        if not result or set(result.axes) != set(init.axes) or result.elem != init.elem:
            raise CompileError("level fold must preserve carry axes and element type")
        self.tmp_counter = step.tmp_counter
        # Keep body assignments local to the step, including shadowed names.
        fn = self.fresh("_step")
        self.stmts_out.append(f"def {fn}({carry}, {index}):")
        self.stmts_out.extend("    " + line for line in step.stmts_out)
        self.stmts_out.append(f"    return {step._transpose(result, init.axes).code}")
        order = f"reversed(range({bound}))" if loop.reverse else f"range({bound})"
        self.stmts_out.append(f"{carry} = {init.code}")
        if loop.exclusive:
            history = self.fresh("_history")
            self.stmts_out.append(f"{history} = []")
        self.stmts_out.append(f"for {index} in {order}:")
        if loop.exclusive:
            self.stmts_out.append(f"    {history}.append({carry})")
        self.stmts_out.append(f"    {carry} = {fn}({carry}, {index})")
        final = replace(init, code=carry)
        if loop.exclusive:
            before, after = self.an.vector_shape(loop).sub_shapes
            saved = replace(init, code=f"tuple({history})", axes=before.axes)
            final = replace(final, axes=after.axes)
            return Val(f"({saved.code}, {carry})", (), "tuple", (saved, final))
        return final

    def emit_scan(self, loop: A.LoopExpr) -> List[str]:
        self.level = loop.axis_var
        if loop.mode != "index" or loop.bound or len(loop.binds) != 1:
            raise CompileError("expected one carry and an input-driven scan")
        bind, = loop.binds
        target = self.info.return_shape
        if not target or target.axes[:1] != (self.level,) or target.sub_shapes or self.is_struct(target.elem):
            raise CompileError("packed scan must return levels first")
        axes = target.axes[1:]
        parents = self.info.extent_axes
        varying = tuple(a for a in axes if parents.get(a) == (self.level,))
        fixed = tuple(a for a in axes if a not in varying)
        if not varying or any(parents.get(a) for a in fixed):
            raise CompileError("scan requires independent per-level extents")

        slices = []
        params = []
        for p, (dims, _, elem) in zip(self.info.node.params, self.info.param_shapes):
            name = py_name(p.name)
            params.append(name)
            val = Val(name, dims, elem)
            self.env[p.name] = val
            if self.level in dims:
                if dims[0] != self.level or any(parents.get(a) != (self.level,) for a in dims[1:]):
                    raise CompileError("expected level-major slices")
                slices.append(name)
                for pos, axis in enumerate(dims[1:]):
                    self.env[f"|{axis}|"] = Val(f"{name}[_level].shape[{pos}]", (), "int")
                self.stmts_out.extend(self._slice_checks(val, name))
            else:
                self.stmts_out.extend([f"if {name}.ndim != {len(dims)}:",
                                       f"    raise ValueError('wrong rank for {name}')"])
                self._register_sizes_from_val(val, name)
        if not slices:
            raise CompileError("packed scan needs a sequence of input slices")
        self._set_size(self.level, "_count")
        seed = self.emit_expr(bind.init)
        slots = self.info.scan_axes.get(loop.span)
        if slots:
            seed = replace(seed, axes=slots)
        if set(seed.axes) != set(axes) or seed.elem != target.elem:
            raise CompileError("seed and step must agree on carry axes and element type")
        lines = [f"_count = len({slices[0]})"]
        for name in slices[1:]:
            lines.extend([f"if len({name}) != _count:", "    raise ValueError('inconsistent level counts')"])
        lines.extend(self.stmts_out)
        lines.append(f"_state = {self._transpose(seed, axes).code}")
        lines.append("_parts = []")
        lines.append(f"_sizes = {{a: [] for a in {varying!r}}}")
        dense = ", ".join(f"_state.shape[{axes.index(a)}]" for a in fixed)
        lines.append(f"_fixed = ({dense},)" if fixed else "_fixed = ()")
        lines.append("for _level in range(_count):")

        self.stmts_out = []
        self.env[self.level] = Val("_level", (), "int")
        self.env[bind.name] = Val("_state", axes, seed.elem)
        self.trace_step = f"{self.level!r}, _level"
        self._observe(bind.span, self.env[bind.name])
        for i, a in enumerate(axes):
            self.sizes[a] = f"_state.shape[{i}]"
        self.info = replace(self.info, extent_axes={a: ps for a, ps in parents.items() if a not in varying})
        step = self._emit_stmts(loop.body)
        if slots and step:
            step = replace(step, axes=slots)
        if not step or set(step.axes) != set(axes) or step.elem != target.elem:
            raise CompileError("scan step must preserve carry axes and element type")
        self.stmts_out.append(f"_state = {self._transpose(step, axes).code}")
        if fixed:
            self.stmts_out.extend([f"if ({dense},) != _fixed:",
                                   "    raise ValueError('scan changed a shared extent')"])
        self.stmts_out.extend(["if _slices:", "    _parts.append(_state)", "    continue"])
        for a in varying:
            self.stmts_out.append(f"_sizes[{a!r}].append(_state.shape[{axes.index(a)}])")
        flat = self._transpose(Val("_state", axes, seed.elem), varying + fixed)
        width = " * ".join(f"_state.shape[{axes.index(a)}]" for a in varying)
        self.stmts_out.append(f"_parts.append({flat.code}.reshape(({width},) + _fixed))")
        lines.extend("    " + line for line in self.stmts_out)
        lines.extend(["if _slices:", "    return tuple(_parts)",
                      "_flat = jnp.concatenate(_parts) if _parts else jnp.empty((0,) + _fixed, dtype=_state.dtype)",
                      "_lengths = {a: jnp.asarray(v, dtype=jnp.int32) for a, v in _sizes.items()}",
                      f"_lengths[{self.level!r}] = _count",
                      "return _flat, _lengths"])
        return [f"def {py_name(self.info.node.name)}({', '.join(params)}, *, _slices=False):",
                *("    " + line for line in lines)]


class _PackedEmitter(_FnEmitter):
    """Keep logical axes in Val and lower each closed index set to one slot.

    A single parent and child use the existing row ABI. Larger graphs use
    @ internally for the slot shared by all axes of the current space.
    """

    def _check_shared(self, *args):
        # Packing already validates the lengths. Logical axes share a physical slot.
        return args

    @staticmethod
    def _slice(body, result, omitted=()):
        """Trace the assignments feeding result, respecting rebinding."""
        def names(expr):
            return {n.id for n in _walk_expr(expr) if isinstance(n, A.Name) and id(n) not in omitted}

        live = names(result)
        used = []
        for stmt in reversed(body):
            if _is_extent_decl(stmt):
                continue
            if not isinstance(stmt, A.AssignStmt) or not isinstance(stmt.target, A.Name):
                raise CompileError("selector staging requires straight-line assignments")
            # A gather can bind an extent used later even if its data is dead.
            binds = omitted and any(isinstance(n, A.AxisOp) for n in _walk_expr(stmt.value))
            if stmt.target.id in live or binds:
                live.discard(stmt.target.id)
                live.update(names(stmt.value))
                used.append(stmt)
        return [*reversed(used), A.ExprStmt(result.span, result)], live

    def _stage_selectors(self):
        # Compile the slice that determines each pick with the ordinary
        # packed emitter. It can read input layouts, never its own output.
        body = self.info.node.body
        sites = []
        derived = set()
        for i, stmt in enumerate(body):
            if not isinstance(stmt, (A.AssignStmt, A.ExprStmt)):
                continue
            root = stmt.value if isinstance(stmt, A.AssignStmt) else stmt.expr
            for node in _walk_expr(root):
                if isinstance(node, A.AxisOp) and isinstance(node.tensor, A.IndexExpr):
                    derived.update(op.target.name for op in node.ops)
                    sites.extend((i, item) for item in node.tensor.items if item.target)
                elif isinstance(node, A.IndexExpr) and (renames := self._slice_renames(node)):
                    derived.update(dst for _, dst in renames)
                    sites.extend((i, item) for item in node.items if item.target)
        inputs = {a: ps for a, ps in self.graph.items() if a not in derived}
        params = self.info.node.params
        assigned = {}
        omitted = set()
        for i, item in sites:
            expr = item.expr
            prefix, live = self._slice(body[:i], expr)
            if isinstance(expr, A.Name) and len(prefix) == 1 and any(p.name == expr.id for p in params):
                continue
            nodes = (n for st in prefix
                     for n in _walk_expr(st.value if isinstance(st, A.AssignStmt) else st.expr))
            if any(isinstance(n, A.AxisOp) or (isinstance(n, A.Name) and n.id in derived)
                   for n in nodes):
                raise CompileError("computed pick depends on a previous layout selection")
            shape = self.an.vector_shape(expr)
            if not set(shape.axes).issubset(inputs):
                raise CompileError("computed pick requires input axes")
            # Rows and their Ix values often use the same local binding.
            key = (item.target.name, expr.text) if isinstance(expr, A.Num) else id(expr)
            if isinstance(expr, A.Name) and len(prefix) > 1:
                key = (item.target.name, id(prefix[-2]))
            if key not in assigned:
                name = f"_pick{len(assigned)}"
                fn = f"_{py_name(self.info.node.name)}{name}"
                args = [(p, sh) for p, sh in zip(params, self.info.param_shapes) if p.name in live]
                node = replace(self.info.node, name=fn, params=[p for p, _ in args], body=prefix)
                info = replace(self.info, node=node, param_shapes=[sh for _, sh in args],
                               extent_axes=inputs, return_shape=shape)
                stage = _PackedEmitter(self.comp, info)
                self.helpers.extend(stage.emit(stage_graph=inputs))
                argnames = [py_name(p.name) for p, _ in args]
                self.stage_inputs.update(argnames)
                metadata = (sorted(stage.spaces), sorted(stage.projections), sorted(stage.coordinates),
                            sorted(stage.length_reads), sorted(stage.starts))
                spec = ", ".join(map(repr, metadata))
                call = ", ".join([*argnames, f"_layout=_meta({spec})"])
                self.prepare.append(f"    def {name}(_meta):")
                self.prepare.append(f"        return {fn}({call})")
                assigned[key] = Val(name, shape.axes, shape.elem)
            self.computed[id(item)] = assigned[key]
            omitted.update(id(n) for n in _walk_expr(expr))
        if omitted:
            kernel, live = self._slice(body[:-1], body[-1].expr, omitted)
            self.info = replace(self.info, node=replace(self.info.node, body=kernel))
            self.stage_only = self.stage_inputs - {py_name(n) for n in live}

    def emit(self, stage_graph=None, *, force_layout=False) -> List[str]:
        deps = {a: ps for a, ps in self.info.extent_axes.items() if ps}
        self.graph = dict.fromkeys((p for ps in deps.values() for p in ps), ())
        self.graph.update((self.info.result_names.get(a, a), ps) for a, ps in self.info.extent_axes.items())
        self.helpers, self.prepare, self.computed = [], [], {}
        self.stage_inputs, self.stage_only = set(), set()
        if stage_graph is not None:
            self.graph = stage_graph
        elif len(self.graph) > 2:
            self._stage_selectors()
        self.selections = []
        self.gathers = []
        self.starts = set()
        self.simple = not force_layout and stage_graph is None and len(deps) == 1 and len(self.graph) == 2
        self.spaces = set()
        self.projections = set()
        self.coordinates = set()
        self.length_reads = set()
        self.active: Set[str] = set()
        params = [py_name(p.name) for p in self.info.node.params]
        if self.simple:
            self.child, (self.parent,) = next(iter(deps.items()))
            self._bind_size(self.parent, "_lengths.shape[0]")
            self._bind_size(self.child, "_owners.shape[0]")
        args = []
        for name, (axes, _, elem) in zip(params, self.info.param_shapes):
            val = Val(name, axes, elem)
            args.append(val)
            if name not in self.stage_only:
                self._bind_input(val)
        # Selected indices need layout metadata even when only |q| is read.
        if stage_graph is None:
            self.env = {p.name: v for p, v in zip(self.info.node.params, args)}
            for binding in self.info.index_bindings.values():
                self._selection_plan(binding)
        result = self._name_result(self._body(self.info, args, {}))
        target = self.info.return_shape
        if not target or set(target.axes) != set(result.axes):
            raise CompileError("unsupported ragged output axes")
        result = self._transpose(replace(result, axes=self._physical(result.axes)), self._physical(target.axes))
        fn = py_name(self.info.node.name)
        wrapper = []
        if stage_graph is not None:
            lines = ["@jax.jit", f"def {fn}({', '.join([*params, '*', '_layout'])}):"]
        elif self.simple:
            # Materialize constant row metadata once, outside traced code.
            scope = [s for prog in self.an.programs if prog.path == self.path for s in prog.stmts]
            literal = next((s.value for s in reversed(scope + self.info.node.body)
                            if isinstance(s, A.AssignStmt) and isinstance(s.target, A.Name)
                            and s.target.id == self.child and isinstance(s.value, A.Typed)
                            and isinstance(s.value.value, list)), None)
            lines = [
                f"def {fn}({', '.join([*params, '*', '_rows=None'])}):",
                "    if _rows is None:",
                "        raise NotImplementedError('ragged input requires _rows=pack_rows(lengths)')",
                "    _lengths, _owners = _rows",
            ]
            if literal:
                lines = [f"_{fn}_rows = pack_rows([{', '.join(literal.value)}])",
                         f"def {fn}({', '.join(params)}):",
                         f"    _lengths, _owners = _{fn}_rows"]
        else:
            # Keep the extents needed to interpret a flat selected result.
            self.length_reads.update(dst for plan in self.selections for _, dst in plan[3]
                                     if dst in target.axes)
            self.length_reads.update(dst for _, dst in target.field_renames)
            picks = sorted({plan[1] for plan in self.selections})
            direct = set(picks) - {v.code for v in self.computed.values()}
            original = params
            params = [name for name in original if name not in direct | self.stage_only]
            host = sorted(direct | self.stage_inputs)
            keywords = ", *, " + ", ".join(host) if host else ""
            lengths = "_lengths" if "lengths" in host else "lengths"
            order = "_order" if "order" in host else "order"
            extra = []
            if picks or self.starts:
                extra = [
                    f"                     selections={self.selections!r}, selectors=dict({', '.join(f'{p}={p}' for p in picks)}),",
                    f"                     gathers={self.gathers!r}, starts={sorted(self.starts)!r},",
                ]
            self.stmts_out[:0] = [f"{p} = _layout['selectors'][{p!r}]" for p in sorted(direct)]
            lines = [
                *self.helpers,
                f"def pack_{fn}({lengths}, {order}=None{keywords}):",
                *self.prepare,
                f"    return _pack_dag({lengths}, {order}, parents={self.graph!r},",
                f"                     spaces={sorted(self.spaces)!r}, projections={sorted(self.projections)!r},",
                *extra,
                f"                     coordinates={sorted(self.coordinates)!r}, reads={sorted(self.length_reads)!r})",
                "",
                f"def {fn}({', '.join([*params, '*', '_layout'])}):",
            ]
            if self.stage_inputs:
                host_args = ", ".join(f"{p}={p}" for p in host)
                call = ", ".join([*params, "_layout=_layout"])
                wrapper = [
                    "",
                    f"_{fn}_jit = jax.jit({fn})",
                    f"def run_{fn}({', '.join([*original, '*', '_lengths', '_order=None'])}):",
                    f"    _layout = pack_{fn}(_lengths, _order, {host_args})",
                    f"    return _{fn}_jit({call}), _layout['lengths']",
                ]
        return [*lines, *("    " + line for line in self.stmts_out), f"    return {result.code}", *wrapper, ""]

    def _require_uniform(self, elem, seen=()):
        # A single take or vmap cannot index vertex and edge buffers alike.
        if not self.is_struct(elem) or elem in seen:
            return
        for field in self.an.types[elem].fields.values():
            if self.graph.keys() & set(field.axes):
                raise CompileError(f"project a field of {elem} before changing packed record axes")
            self._require_uniform(field.elem, seen + (elem,))

    def _bind_input(self, value, seen=(), scopes=None):
        # Pack each leaf according to its full path. A field can introduce
        # another dependent index, replacing its parent's physical slot.
        if scopes is None:
            scopes = {}
        if self.is_struct(value.elem):
            if value.elem in seen:
                raise CompileError("recursive packed record")
            local = {}
            for name, field in self.an.types[value.elem].fields.items():
                private = dict.fromkeys(field.axes, local)
                self._bind_input(self._field(value, name), seen + (value.elem,), scopes | private)
            return
        physical = self._physical(value.axes)
        if physical:
            message = f"expected rank {len(physical)} for {value.code}"
            self.stmts_out.extend([f"if {value.code}.ndim != {len(physical)}:",
                                   f"    raise ValueError({message!r})"])
        for i, axis in enumerate(physical):
            size = f"{value.code}.shape[{i}]"
            if axis in scopes and axis not in self.graph:
                # Field axes are private to this record. A sibling field can
                # share one without constraining another record's width.
                scope = scopes[axis]
                expected = scope.setdefault(axis, size)
                self._set_size(axis, size)
                if size != expected:
                    message = f"conflicting field width for '{axis}' in {value.code}"
                    self.stmts_out.extend([f"if {size} != {expected}:", f"    raise ValueError({message!r})"])
            elif axis == "@":
                expected = self._size(self._space(value.axes))
                message = f"wrong packed length for {value.code}"
                self.stmts_out.extend([f"if {size} != {expected}:", f"    raise ValueError({message!r})"])
            else:
                self._bind_size(axis, size)

    def _space(self, axes: Sequence[str]) -> Tuple[str, ...]:
        # Stable set key, independent of the runtime traversal order.
        key = tuple(sorted(self.graph.keys() & set(axes)))
        if any(not set(self.graph[a]).issubset(key) for a in key):
            raise CompileError(f"packed axes {key} omit a required parent")
        if key:
            self.spaces.add(key)
        return key

    def _slot(self, space: Tuple[str, ...]) -> str:
        if self.simple:
            return self.child if self.child in space else self.parent
        return "@"

    def _size(self, space: Tuple[str, ...]) -> str:
        return "_lengths.shape[0]" if self.simple else f"_layout['shapes'][{space!r}].shape[0]"

    def _projection(self, source: Tuple[str, ...], target: Tuple[str, ...]) -> str:
        if self.simple:
            return "_owners"
        self.projections.add((source, target))
        return f"_layout['projections'][{(source, target)!r}]"

    def _physical(self, axes: Tuple[str, ...]) -> Tuple[str, ...]:
        space = self._space(axes)
        if not space:
            return axes
        if self.simple:
            return tuple(a for a in axes if a != self.parent or self.child not in space)
        return _dedup(["@" if a in space else a for a in axes])

    def _transpose(self, v, target_axes):
        if v.axes != target_axes:
            self._require_uniform(v.elem)
        return super()._transpose(v, target_axes)

    def _take_code(self, v, index, pos):
        if self.is_struct(v.elem):
            self._require_uniform(v.elem)
            return f"jax.tree_util.tree_map(lambda _a: _take(_a, {index}, axis={pos}), {v.code})"
        return f"_take({v.code}, {index}, axis={pos})"

    def _flat(self, v: Val, target: Tuple[str, ...]) -> Val:
        src, dst = self._space(v.axes), self._space(target)
        physical = self._physical(v.axes)
        if src and src != dst:
            pos = physical.index(self._slot(src))
            owners = self._projection(dst, src)
            axes = physical[:pos] + (self._slot(dst),) + physical[pos + 1:]
            return Val(self._take_code(v, owners, pos), axes, v.elem)
        return replace(v, axes=physical)

    def _broadcast(self, v: Val, target: Tuple[str, ...]) -> Val:
        # An inlined comprehension also carries its caller's batch axes.
        target = _dedup(target + v.axes)
        flat = self._flat(v, target)
        physical = self._physical(target)
        if set(flat.axes) == set(physical):
            return replace(self._transpose(flat, physical), axes=target)
        sizes = [self._size(self._space(target)) if a == "@" else self.size_of(a) for a in physical]
        self._require_uniform(v.elem)
        return replace(self._repeat(flat, physical, sizes), axes=target)

    def _align_to(self, v: Val, target: Tuple[str, ...]) -> str:
        return super()._align_to(self._flat(v, target), self._physical(target))

    def _lift(self, args, axes, body, elem):
        # One map over the flat slot replaces all maps over its logical axes.
        if axes:
            self._require_uniform(elem)
            for arg in args:
                self._require_uniform(arg.elem)
        if not self._space(axes):
            return super()._lift(args, axes, body, elem)
        values = [self._flat(v, axes) for v in args]
        return replace(super()._lift(values, self._physical(axes), body, elem), axes=axes)

    def _contract(self, lv: Val, rv: Val, axes: Tuple[str, ...]) -> Val:
        union = _dedup(lv.axes + rv.axes)
        space = self._space(union)
        if any(a in space for a in axes):
            if self.is_struct(lv.elem) or self.is_struct(rv.elem):
                return self._reduce("sum", self._record_op([lv, rv], "_v0 * _v1"), axes)
            left, right = self._align_to(lv, union), self._align_to(rv, union)
            return self._reduce("sum", Val(f"({left} * {right})", union), axes)
        val = super()._contract(self._flat(lv, union), self._flat(rv, union), axes)
        if not space:
            return val
        pos = val.axes.index(self._slot(space))
        return replace(val, axes=val.axes[:pos] + space + val.axes[pos + 1:])

    def _reduce(self, op: str, v: Val, axes: Tuple[str, ...]) -> Val:
        if axes == ("*",):
            if self.is_struct(v.elem):
                return super()._reduce(op, v, axes)
            axes = v.axes
        if op not in JNP_REDUCE or not set(axes).issubset(v.axes):
            raise CompileError(f"unsupported packed reduction {op} over {axes}")
        if op not in PREDICATE_REDUCTIONS:
            v = self._number(v)
        physical = self._physical(v.axes)
        kept = tuple(a for a in v.axes if a not in axes)
        if self.is_struct(v.elem):
            tmp = self.fresh("_record")
            self.stmts_out.append(f"{tmp} = {v.code}")
            fields = []
            for name, field in self.an.types[v.elem].fields.items():
                part = self._field(replace(v, code=tmp), name)
                reduced = self._reduce(op, part, axes)
                target = self._physical(kept + field.axes)
                ordered = self._transpose(replace(reduced, axes=self._physical(reduced.axes)), target)
                fields.append(f"{name!r}: {ordered.code}")
            return Val("{" + ", ".join(fields) + "}", kept, v.elem)
        src, dst = self._space(v.axes), self._space(kept)
        if not dst or src == dst:
            remaining = self._physical(kept)
            dims = tuple(a for a in physical if a not in remaining)
            result = super()._reduce(op, replace(v, axes=physical), dims)
            if op in INDEX_REDUCTIONS:
                return Val(result.code, kept, "&" + axes[0])
            return replace(result, axes=kept)

        pos = physical.index(self._slot(src))
        data = f"jnp.moveaxis({v.code}, {pos}, 0)" if pos else v.code
        owners, size = self._projection(src, dst), self._size(dst)
        segment = {"mean": "sum", "any": "max", "all": "min"}.get(op, op)
        # Only the single-parent fast path guarantees contiguous segments.
        options = f"{owners}, {size}, indices_are_sorted={self.simple}"
        code = f"jax.ops.segment_{segment}({data}, {options})"
        out = dst + tuple(a for a in physical if a != self._slot(src))
        if op in INDEX_REDUCTIONS:
            axis, = axes
            coord = self._packed_coordinate(axis)
            local = self._flat(coord, src).code
            code = f"_segment_arg(jax.ops.segment_{op[3:]}, {data}, {local}, {options})"
            return Val(code, out, "&" + axis)
        if op == "mean":
            counts = "_lengths" if self.simple else f"jax.ops.segment_sum(jnp.ones_like({owners}), {options})"
            count = self._align_to(Val(counts, dst, "int"), out)
            code = f"({code} / {count})"
        remaining = tuple(a for a in axes if a not in src)
        value = Val(code, out, v.elem)
        return self._reduce(op, value, remaining) if remaining else value

    def _emit_ravel(self, axes):
        if not self.graph.keys() & set(axes):
            return super()._emit_ravel(axes)
        if len(axes) == 1 and self.graph[axes[0]]:
            # With the parent supplied by broadcasting, restart at each row.
            return self._packed_coordinate(axes[0])
        if self.simple:
            # A contiguous parent-child pair visits each physical row once.
            if self.child not in axes:
                return super()._emit_ravel(axes)
            i = axes.index(self.child)
            if i and axes[i - 1] == self.parent:
                return replace(super()._emit_ravel(self._physical(axes)), axes=axes)
        raise CompileError(f"unsupported packed ravel order {axes}")

    def _packed_coordinate(self, axis):
        if self.simple:
            starts = "(jnp.cumsum(_lengths) - _lengths)"
            return Val(f"(jnp.arange(_owners.size) - {starts}[_owners])", (self.parent, self.child), "int")
        self.coordinates.add(axis)
        axes = self.graph[axis] + (axis,)
        self._space(axes)
        return Val(f"_layout['coordinates'][{axis!r}]", axes, "int")

    def emit_expr(self, expr: A.Expr) -> Val:
        name = expr.expr if isinstance(expr, A.SizeExpr) else expr
        if isinstance(name, A.Name) and name.id not in self.packs and (
                isinstance(expr, (A.SizeExpr, A.Coordinate)) or name.id not in self.env):
            axis, = self._axes((name.id,))
            if axis in self.graph and (not self.simple or axis == self.child):
                if isinstance(expr, A.Coordinate):
                    return self._packed_coordinate(axis)
                if self.simple:
                    return Val("_lengths", (self.parent,), "int")
                self.length_reads.add(axis)
                return Val(f"_layout['lengths'][{axis!r}]", self.graph[axis], "int")
        if isinstance(expr, A.ReduceExpr):
            axes = tuple(a for dim in expr.dims for a in self._dims(dim))
            value = self.emit_expr(expr.body)
            # A single named axis can use the same library body as op{i}(x).
            # Joint reductions keep their own grouping and denominator.
            if len(axes) == 1 and expr.op in self.an.funcs and expr.op not in self.active:
                return self._emit_user_call(self.an.funcs[expr.op], expr.dims, None, [value])
            return self._reduce(expr.op, value, axes)
        if isinstance(expr, A.CallExpr):
            callee = expr.callee
            if isinstance(callee, A.DimBind) and isinstance(callee.callee, A.Name):
                name = callee.callee.id
                if name in JNP_REDUCE and name not in self.an.funcs:
                    axes = tuple(a for dim in callee.in_dims for a in self._dims(dim))
                    return self._reduce(name, self.emit_expr(expr.args[0]), axes)
        if isinstance(expr, A.IndexExpr) and self._slice_renames(expr):
            return self._selection(expr)
        if isinstance(expr, A.AxisOp) and isinstance(expr.tensor, A.IndexExpr):
            return self._selection(expr)
        if isinstance(expr, A.AxisOp):
            raise CompileError("unsupported ragged rename")
        return super().emit_expr(expr)

    def _emit_loop_expr(self, loop):
        if (not self.simple or loop.mode != "index" or not loop.exclusive or loop.bound or loop.reverse
                or self._axes((loop.axis_var,)) != (self.child,) or len(loop.binds) != 1):
            raise CompileError("expected a forward exclusive scan over packed rows")
        # A flat offset is valid only for the current element. A gather
        # inside the step would need a separate row-local bounds check.
        pointwise = (A.Name, A.Num, A.SizeExpr, A.Unary, A.Binary, A.IfExpr)
        for stmt in loop.body:
            if not isinstance(stmt, (A.AssignStmt, A.ExprStmt)):
                raise CompileError("expected a pointwise packed scan step")
            expr = stmt.value if isinstance(stmt, A.AssignStmt) else stmt.expr
            if any(not isinstance(node, pointwise) for node in _walk_expr(expr)):
                raise CompileError("expected a pointwise packed scan step")
        bind, = loop.binds
        seed = self.emit_expr(bind.init)
        axes = tuple(a for a in seed.axes if a != self.parent)
        if seed.elem != "float" or self.child in axes:
            raise CompileError("expected a floating point row carry")
        seed = self._broadcast(seed, (self.parent,) + axes)
        # Slice the parent here. The ordinary step emitter takes the child
        # at the flat offset, so its body sees only the remaining dense axes.
        step = self._loop_scope()
        for name, v in self.env.items():
            if self.child in v.axes:
                physical = self._physical(v.axes)
                step.env[name] = replace(v, axes=tuple(loop.axis_var if a == self.child else a for a in physical))
            elif self.parent in v.axes:
                step.env[name] = self._take_scalar(v, self.parent, "_row")
        step.env[bind.name] = Val("_carry", axes)
        step.env["offset:" + loop.axis_var] = Val("_offset", (), "int")
        step.env[loop.axis_var] = Val("_local", (), "int")
        step.env["|" + loop.axis_var + "|"] = Val("_length", (), "int")
        result = step._emit_stmts(loop.body)
        if not result or set(result.axes) != set(axes) or result.elem != seed.elem:
            raise CompileError("packed step must preserve the row carry")
        fn = self.fresh("_step")
        self.stmts_out.append(f"def {fn}(_carry, _offset, _row, _local, _length):")
        self.stmts_out.extend("    " + line for line in step.stmts_out)
        self.stmts_out.append(f"    return {step._transpose(result, axes).code}")
        history = replace(seed, axes=(self.parent, self.child) + axes)
        code = f"_scan_rows({fn}, {seed.code}, _lengths, _owners)"
        return Val(code, (), "tuple", (history, seed))

    def _slice_renames(self, expr):
        return [(src, self.info.result_names.get(dst, dst))
                for src, dst in self.info.slice_names.get(id(expr), {}).items()]

    def _selection_plan(self, expr):
        gather = expr.tensor if isinstance(expr, A.AxisOp) else expr
        item = gather.items[0]
        axis = item.target.name
        ix = self.computed.get(id(item))
        if ix is None and isinstance(item.expr, A.Name):
            ix = self.env.get(item.expr.id)
        if (not ix or ix.elem not in (f"&{axis}", "int")
                or not set(ix.axes).issubset(self.graph)
                or not set(self.graph.get(axis, ())).issubset(ix.axes)):
            raise CompileError("layout selection requires integer coordinates with all parents")
        renames = self._slice_renames(gather)
        for op in expr.ops if isinstance(expr, A.AxisOp) else ():
            if (op.mode != "rename" or op.source.kind != "ident" or op.target.kind != "ident"
                    or axis not in self.graph.get(op.source.name, ())
                    or op.target.name not in self.graph):
                raise CompileError("only selected descendants can be renamed")
            renames.append((op.source.name, op.target.name))
        plan = (axis, ix.code, ix.axes, tuple(renames))
        if plan not in self.selections:
            self.selections.append(plan)
        return plan

    def _selection(self, expr) -> Val:
        gather = expr.tensor if isinstance(expr, A.AxisOp) else expr
        if self.simple or len(gather.items) != 1 or len(self.active) != 1:
            raise CompileError("expected a single packed selection in the entry point")
        plan = self._selection_plan(expr)
        tv = self.emit_expr(gather.tensor)
        result = self._name_result(self.an.vector_shape(expr))
        out = Val("", result.axes, result.elem, field_renames=result.field_renames)
        return self._select_value(tv, out, plan)

    def _select_value(self, tv, result, plan):
        # Each leaf uses its own index space. Equal spaces reuse the same
        # gather map, even across siblings in nested records.
        if self.is_struct(tv.elem) and result.field_renames:
            fields = []
            for name in self.an.types[tv.elem].fields:
                value = self._select_value(self._field(tv, name), self._field(result, name), plan)
                fields.append(f"{name!r}: {value.code}")
            return replace(result, code="{" + ", ".join(fields) + "}")
        src, dst = self._space(tv.axes), self._space(result.axes)
        if plan[0] not in src:
            raise CompileError("expected packed source")
        key = (src, dst, plan)
        if key not in self.gathers:
            self.gathers.append(key)
        pos = self._physical(tv.axes).index("@")
        ids = f"_layout['gathers'][{self.gathers.index(key)}]"
        physical = self._physical(tv.axes)
        if not dst:
            ids += "[0]"
            physical = tuple(a for a in physical if a != "@")
        code = self._take_code(tv, ids, pos)
        value = self._transpose(Val(code, physical, result.elem), self._physical(result.axes))
        return replace(value, axes=result.axes)

    def _index(self, tv: Val, expr: A.IndexExpr) -> Val:
        if len(expr.items) != 1:
            raise CompileError("packed execution requires one named gather")
        item = expr.items[0]
        target = self._dims(item.target)
        if len(target) == 1 and target[0] not in self.graph:
            # A scalar selection on a dense axis leaves the packed slot intact.
            self._require_uniform(tv.elem)
            ix = self.emit_expr(item.expr)
            if ix.axes and not self._space(tv.axes) and not set(ix.axes).intersection(tv.axes):
                # A dense lookup table indexed by packed references.
                pos = tv.axes.index(target[0])
                axes = tv.axes[:pos] + ix.axes + tv.axes[pos + 1:]
                return Val(self._take_code(tv, ix.code, pos), axes, tv.elem)
            if ix.axes:
                raise CompileError("expected a scalar selector on a dense axis of packed data")
            flat = replace(tv, axes=self._physical(tv.axes))
            result = self._take_scalar(flat, target[0], ix.code)
            return replace(result, axes=tuple(a for a in tv.axes if a != target[0]))
        if not self.simple:
            if len(target) != 1:
                raise CompileError("expected a single packed axis")
            axis, = target
            ix = self.emit_expr(item.expr)
            parents = self.graph.get(axis, ())
            if (not parents and self._space(tv.axes) == (axis,)
                    and set(ix.axes).issubset(self.graph)):
                # References to a root are absolute, even when stored in
                # the packed descendants of a different root.
                pos = self._physical(tv.axes).index("@")
                i = tv.axes.index(axis)
                axes = tv.axes[:i] + ix.axes + tv.axes[i + 1:]
                return Val(self._take_code(tv, ix.code, pos), axes, tv.elem)
            if (not parents or set(ix.axes) != set(parents)
                    or set(self._space(tv.axes)) != {*parents, axis}):
                raise CompileError("expected one coordinate per packed parent tuple")
            self.starts.add(axis)
            pos = self._physical(tv.axes).index("@")
            offsets = f"(_layout['starts'][{axis!r}] + {ix.code})"
            axes = tuple(a for a in tv.axes if a != axis)
            code = self._take_code(tv, offsets, pos)
            value = self._transpose(Val(code, self._physical(tv.axes), tv.elem), self._physical(axes))
            return replace(value, axes=axes)
        if self.child not in tv.axes:
            self._require_uniform(tv.elem)
            if target != [self.parent]:
                raise CompileError("packed gathers from dense data require the row axis")
            return super()._index(tv, expr)

        # Each parent can request a dense grid of row-local coordinates.
        ix = self.emit_expr(item.expr)
        if (target != [self.child] or self.parent not in ix.axes
                or set(ix.axes).intersection(tv.axes) != {self.parent}):
            raise CompileError("packed coordinates must share only the row axis with the source")
        physical = self._physical(tv.axes)
        pos = physical.index(self.child)
        starts = self._align_to(Val("(jnp.cumsum(_lengths) - _lengths)", (self.parent,), "int"), ix.axes)
        # Clip before narrowing so an integer lookup cannot spill into a neighboring row.
        local = ix.code
        if ix.elem == "int":
            lengths = self._align_to(Val("_lengths", (self.parent,), "int"), ix.axes)
            coord = self.fresh("_coord")
            self.stmts_out.extend([f"{coord} = {ix.code}", f"if {coord}.size:",
                                   "    _packed_assert(_lengths > 0, 'cannot gather from an empty row')"])
            local = f"_int_op(jnp.clip, {coord}, 0, {lengths} - 1)"
        offsets = f"({starts} + jnp.asarray({local}, dtype=jnp.int32))"
        axes = physical[:pos] + ix.axes + physical[pos + 1:]
        return Val(self._take_code(tv, offsets, pos), axes, tv.elem)

    def _emit_user_call(self, finfo, in_dims, out_dims, arg_vals, named_dims=None, grad=None):
        for v in arg_vals if grad else ():
            self._require_uniform(v.elem)
        if grad and any(self.graph.get(a) for v in arg_vals for a in v.axes):
            raise CompileError(f"cannot differentiate '{finfo.node.name}' over packed rows inside Tensy; use jax.grad on the whole function")
        if grad or self.comp.is_pointwise(finfo.node.name):
            return super()._emit_user_call(finfo, in_dims, out_dims, arg_vals, named_dims, grad)
        bindings = self._call_axes(finfo.in_dims, in_dims, named_dims)
        groups = {slot: tuple(self.info.result_names.get(a, a) for a in axes)
                  for slot, axes in bindings.items()}
        aliases = {slot: axes[0] for slot, axes in groups.items() if len(axes) == 1}
        packs = {slot: axes for slot, axes in groups.items() if slot in finfo.pack_dims or len(axes) != 1}
        result = self._body(finfo, arg_vals, aliases, packs)
        if not out_dims:
            return result

        # An inlined result is still in physical argument order. Rename by
        # logical identity, leaving implicit batch axes and the layout intact.
        names = {}
        for slot, arg in zip(finfo.return_shape.axes, out_dims):
            sources = groups.get(slot, (slot,))
            targets = self._dims(arg)
            if len(sources) != len(targets):
                raise CompileError("packed call cannot change index tuple arity")
            for src, dst in zip(sources, targets):
                if src == dst:
                    continue
                if src in self.graph or dst in self.graph:
                    raise CompileError("packed call cannot rename a layout index")
                self._bind_size(dst, self._axis_size(src))
                names[src] = dst
        return replace(result, axes=tuple(names.get(a, a) for a in result.axes))

    def _body(self, info: FuncInfo, args: List[Val], aliases: Dict[str, str], packs=None) -> Val:
        # Inline helpers so softmax and other ordinary functions see the same
        # physical layout. Fresh temporaries keep caller and callee locals apart.
        name = info.node.name
        if name in self.active:
            raise CompileError("recursive packed call")
        self.active.add(name)
        saved = self.env, self.axis_alias, self.path, self.packs, self.sizes, self.bound_sizes
        self.sizes, self.bound_sizes = self.sizes.copy(), self.bound_sizes.copy()
        self.env = {p.name: v for p, v in zip(info.node.params, args)}
        self.axis_alias, self.path, self.packs = aliases, info.path, packs or {}
        result = None
        for stmt in info.node.body:
            if _is_extent_decl(stmt):
                continue
            if isinstance(stmt, A.DomainDecl) and isinstance(stmt.size_expr, A.Num):
                # The inlined helper owns its constants. Keep the literal in
                # this scope so two calls can use different local ranks.
                for axis in stmt.names:
                    if info is self.info and self.simple and axis == self.parent:
                        self._bind_size(axis, stmt.size_expr.text)
                    else:
                        self.sizes[axis] = stmt.size_expr.text
                continue
            if isinstance(stmt, A.AssignStmt) and isinstance(stmt.target, (A.Name, A.TupleExpr)):
                if isinstance(stmt.target, A.Name) and info.index_bindings.get(stmt.target.id) is stmt.value:
                    continue
                v = self.emit_expr(stmt.value)
                tmp = self.fresh("_packed")
                self.stmts_out.append(f"{tmp} = {v.code}")
                if isinstance(stmt.target, A.Name):
                    self.env[stmt.target.id] = replace(v, code=tmp)
                else:
                    names, parts = _lhs_names(stmt.target), v.parts()
                    if not parts or len(names) != len(parts):
                        raise CompileError("expected a flat tuple assignment")
                    for i, (key, part) in enumerate(zip(names, parts)):
                        self.env[key] = replace(part, code=f"{tmp}[{i}]")
            elif isinstance(stmt, A.AssertStmt):
                condition = self.emit_expr(stmt.expr)
                message = f"assertion failed in {name} ({info.path}:{stmt.span.line})"
                self.stmts_out.append(f"_packed_assert({condition.code}, {message!r})")
            elif isinstance(stmt, A.ExprStmt):
                result = self.emit_expr(stmt.expr)
            else:
                raise CompileError(f"unsupported packed statement in {name}")
        self.env, self.axis_alias, self.path, self.packs, self.sizes, self.bound_sizes = saved
        self.active.remove(name)
        if result is None:
            raise CompileError(f"no packed result in {name}")
        return result


def _compiler(paths: List[str], *, inspect_entry=None) -> JaxCompiler:
    files = [(p, Path(p).read_bytes().decode("utf-8")) for p in paths]
    analysis = analyze(files)
    errors = [d for d in analysis.diags if d.severity == "error"]
    if errors:
        msg = "\n".join(f"{d.path}:{d.line}:{d.col}: {d.message}" for d in errors)
        raise CompileError(f"cannot compile due to check errors:\n{msg}")
    if inspect_entry:
        analysis.sources = dict(files)
    return JaxCompiler(analysis, inspect_entry=inspect_entry)


def translate_files(paths: List[str]) -> str:
    return _compiler(paths).compile()


def load_files(paths: List[str]) -> dict:
    """Load a module, specializing generic functions on input dependencies."""
    return _compiler(paths).load()
