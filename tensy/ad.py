"""Source-to-source reverse-mode automatic differentiation (`Tensy -> Tensy`).

Generates clean, readable Tensy functions for VJP (`fn_vjp_<wrt>`) and
scalar gradients (`fn_grad_<wrt>`), supporting:
  - Tensor ops, contractions, reductions, conditionals, gathers, axis ops
  - Member-set projections (`z.q`, `z.k`, `z.v`)
  - Struct-valued parameters (`AttnW`, `GptBlockW`, `GptW`) via `StructLit`
  - Forward recurrences (`xp[l] = ... else xl[l = l - 1]`) via reverse recurrences
  - Full program `grad{p}(fn)` desugaring (`expand_grads`)

    python3 -m tensy ad examples/stdlib.tensy examples/gpt2.tensy --fn gptloss --wrt p
    python3 -m tensy ad examples/stdlib.tensy examples/gpt2.tensy --expand
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from . import ast as A
from .infer import (
    BUILTIN_REDUCE_FNS,
    BUILTIN_SCALAR_FNS,
    Analysis,
    FuncInfo,
    Shape,
    analyze,
    join_elem,
    number_elem,
)
from .parser import PREDICATE_REDUCTIONS, INDEX_REDUCTIONS, PRIMITIVE_REDUCTIONS
from .tojax import _is_last_index_expr

NON_DIFF_OPS = {"==", "!=", "<", "<=", ">", ">=", "and", "or", "//", "%"}
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*['\"]*")


class ADError(Exception):
    pass


def _dedup(seq: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    seen: Set[str] = set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return tuple(out)


def _expand_dim_arg(arg: A.DimArg) -> List[str]:
    if arg.kind == "ident":
        return [arg.name] if arg.name else []
    out: List[str] = []
    for item in arg.items:
        out.extend(_expand_dim_arg(item))
    return out


def _fmt_axes_spec(axes: Sequence[str]) -> str:
    if len(axes) == 1:
        return axes[0]
    return "(" + " ".join(axes) + ")"


def _axis_op(src, dst, mode):
    if mode == "ravel":
        return f"{_fmt_axes_spec(dst)}=ravel({' '.join(src)})"
    if mode == "unravel":
        return f"({' '.join(dst)})={_fmt_axes_spec(src)}"
    return f"{_fmt_axes_spec(dst)}={_fmt_axes_spec(src)}"


def _reduce_to(cot_code: str, cot_axes: Tuple[str, ...], target_axes: Tuple[str, ...]) -> str:
    """Sum out any axes present in `cot_axes` that are absent from `target_axes`."""
    extra = [a for a in cot_axes if a not in target_axes]
    if not extra:
        return cot_code
    return f"(sum{{{_fmt_axes_spec(extra)}}} {cot_code})"


def _broadcast_to(cot_code: str, cot_axes: Tuple[str, ...], target_var: str, target_axes: Tuple[str, ...]) -> str:
    """Ensure `cot_code` carries all axes in `target_axes` (e.g. after sum/mean adjoint)."""
    missing = [a for a in target_axes if a not in cot_axes]
    if not missing:
        return cot_code
    return f"({cot_code} + 0 * {target_var})"


def _lhs_name(expr: A.Expr) -> Optional[str]:
    if isinstance(expr, A.Name):
        return expr.id
    if isinstance(expr, A.IndexExpr):
        return _lhs_name(expr.tensor)
    return None


def _func_has_recurrence(info: FuncInfo) -> bool:
    for s in info.node.body:
        if isinstance(s, A.AssignStmt) and isinstance(s.value, A.LoopExpr) and s.value.mode == "index":
            return True
        if isinstance(s, A.ExprStmt) and isinstance(s.expr, A.LoopExpr) and s.expr.mode == "index":
            return True
    return False


@dataclass
class TapeNode:
    var: str
    rhs: str
    shape: Shape
    op: str
    deps: Tuple[str, ...]
    meta: dict


class _Tracer:
    """Lowers a Tensy function body into a flat typed forward tape (keeping scans modular)."""

    def __init__(self, analysis: Analysis, info: FuncInfo):
        self.an = analysis
        self.info = info
        self.path = info.path
        self.tape: List[TapeNode] = []
        self.shapes: Dict[str, Shape] = {}
        self.items: Dict[str, List[str]] = {}  # the variables inside each traced tuple
        self.consts: Dict[str, str] = {}
        self.cse: Dict[Tuple[str, str], str] = {}
        self.used_names: Set[str] = set()
        self.tmp_idx = 0
        self.has_traced_scan = False
        # Generated helpers may live in a different file from the primal.
        self.literals = {(p.path, s.target.id): s.value.text for p in analysis.programs
                         for s in p.stmts if isinstance(s, A.AssignStmt)
                         and isinstance(s.target, A.Name) and isinstance(s.value, A.Num)}

    def fresh(self, hint: str = "v") -> str:
        if hint not in self.used_names and hint not in ("v", "c", "sz"):
            self.used_names.add(hint)
            return hint
        while True:
            self.tmp_idx += 1
            cand = f"{hint}{self.tmp_idx}" if hint in ("v", "c", "sz") else f"{hint}_{self.tmp_idx}"
            if cand not in self.used_names:
                self.used_names.add(cand)
                return cand

    def emit(
        self,
        rhs: str,
        shape: Shape,
        op: str,
        deps: Tuple[str, ...],
        meta: Optional[dict] = None,
        hint: str = "v",
    ) -> str:
        # Local hash-consing CSE on pure forward ops (eliminates duplicate `mean`, `r`, `p+u-r`, etc.)
        if op not in ("scan", "size", "const"):
            key = (op, rhs)
            if key in self.cse:
                return self.cse[key]
        var = self.fresh(hint)
        self.tape.append(TapeNode(var, rhs, shape, op, deps, meta or {}))
        self.shapes[var] = shape
        if op not in ("scan", "size", "const"):
            self.cse[(op, rhs)] = var
        return var

    ## Name a traced value, giving each name in a tuple target its own item.
    def _bind(self, target: A.Expr, var: str, env: Dict[str, str]) -> None:
        if isinstance(target, A.TupleExpr):
            if var not in self.items:
                raise ADError("cannot differentiate through this tuple; build it from separate values")
            for item, v in zip(target.items, self.items[var]):
                self._bind(item, v, env)
        elif name := _lhs_name(target):
            env[name] = var

    ## Trace `(a, b)`, remembering its items so gradients reach each one.
    def _tuple(self, items: List[str], hint: str) -> str:
        axes = _dedup([a for v in items for a in self.shapes[v].axes])
        elem = "(" + ", ".join(self.shapes[v].elem for v in items) + ")"
        rhs = "(" + ", ".join(self._expr_ref(v) for v in items) + ")"
        var = self.emit(rhs, Shape(axes, elem), "tuple", tuple(items), hint=hint)
        self.items[var] = items
        return var

    ## Give a traced value the leading axes of `for`, one tuple item at a time.
    def _lead(self, v: str, dims: Tuple[str, ...], hint: str) -> str:
        if v in self.items:
            return self._tuple([self._lead(item, dims, "v") for item in self.items[v]], hint)
        src = self.shapes[v]
        if set(dims).issubset(src.axes):
            return v
        shape = Shape(_dedup(dims + src.axes), src.elem)
        return self.emit(f"for {' '.join(dims)}. {self._expr_ref(v)}", shape, "broadcast", (v,), hint=hint)

    ## Trace `tv if cv else ev`, choosing between two tuples one item at a time.
    def _choose(self, cv: str, tv: str, ev: str, hint: str) -> str:
        if tv in self.items and ev in self.items:
            return self._tuple([self._choose(cv, t, e, "v") for t, e in zip(self.items[tv], self.items[ev])], hint)
        cs, ts, es = self.shapes[cv], self.shapes[tv], self.shapes[ev]
        axes = _dedup(cs.axes + ts.axes + es.axes)
        elem = join_elem(self.an.types, ts.elem, es.elem)
        rhs = f"{self._expr_ref(tv)} if {self._expr_ref(cv)} else {self._expr_ref(ev)}"
        return self.emit(rhs, Shape(axes, elem), "if", (tv, ev), {"cond": self._expr_ref(cv)}, hint=hint)

    def _operator_elem(self, a: str, b: str) -> str:
        return join_elem(self.an.types, number_elem(a), number_elem(b))

    def _expr_ref(self, var: str) -> str:
        return self.consts.get(var, var)

    def _subst_axes(self, axes: Sequence[str], dim_map: Dict[str, List[str]]) -> Tuple[str, ...]:
        out: List[str] = []
        for a in axes:
            if a in dim_map:
                out.extend(dim_map[a])
            else:
                out.append(a)
        return _dedup(out)

    def _subst_ax_single(self, ax: str, dim_map: Dict[str, List[str]]) -> str:
        mapped = dim_map.get(ax)
        if mapped and len(mapped) == 1:
            return mapped[0]
        return ax

    def trace_func(
        self,
        info: FuncInfo,
        arg_vars: List[str],
        dim_map: Dict[str, List[str]],
        env_override: Optional[Dict[str, str]] = None,
    ) -> str:
        env: Dict[str, str] = dict(env_override or {})
        for p, v in zip(info.node.params, arg_vars):
            env[p.name] = v

        stmts = info.node.body
        idx = 0
        last_var: Optional[str] = None
        while idx < len(stmts):
            stmt = stmts[idx]
            if isinstance(stmt, (A.AssertStmt, A.LogStmt)):
                idx += 1
                continue
            if isinstance(stmt, A.DomainDecl):
                if stmt.size_expr is not None:
                    val_v = self.trace_expr(stmt.size_expr, env, dim_map, info.path)
                    for nm in stmt.names:
                        ax = self._subst_ax_single(nm, dim_map)
                        self.emit(f"{ax} = {self._expr_ref(val_v)}", Shape((), "int"), "size", (), {"ax": ax}, hint="sz")
                idx += 1
                continue
            if isinstance(stmt, A.AssignStmt):
                val_v = self.trace_expr(stmt.value, env, dim_map, info.path, hint=_lhs_name(stmt.target) or "v")
                self._bind(stmt.target, val_v, env)
            elif isinstance(stmt, A.ExprStmt):
                last_var = self.trace_expr(stmt.expr, env, dim_map, info.path)
            idx += 1

        if last_var is None:
            raise ADError(f"function '{info.node.name}' has no return expression")
        return last_var

    def _trace_reduce(self, op, body, axes, hint):
        base = self.shapes[body]
        kept = () if "*" in axes else tuple(a for a in base.axes if a not in axes)
        rhs = f"{op}{{{_fmt_axes_spec(axes)}}} {self._expr_ref(body)}" if axes else f"{op}({self._expr_ref(body)})"
        if op in INDEX_REDUCTIONS or op in PREDICATE_REDUCTIONS:
            elem = "&" + axes[0] if op in INDEX_REDUCTIONS else base.elem
            return self.emit(rhs, Shape(kept, elem), "const", (), hint=hint)
        elem = "float" if op == "mean" else number_elem(base.elem)
        return self.emit(rhs, Shape(kept, elem), "reduce", (body,), {"op": op, "axes": axes}, hint=hint)

    def trace_expr(
        self,
        expr: A.Expr,
        env: Dict[str, str],
        dim_map: Dict[str, List[str]],
        path: str,
        hint: str = "v",
    ) -> str:
        if isinstance(expr, A.Block):
            local = dict(env)
            for b in expr.bindings:
                local[b.name] = self.trace_expr(b.init, local, dim_map, path, b.name)
            return self.trace_expr(expr.result, local, dim_map, path, hint)
        if isinstance(expr, A.Broadcast):
            v = self.trace_expr(expr.body, env, dim_map, path)
            return self._lead(v, self._subst_axes(expr.axes, dim_map), hint)
        if isinstance(expr, A.Num):
            sh = Shape((), "int" if expr.text.isdigit() else "float")
            var = self.emit(expr.text, sh, "const", (), hint="c")
            self.consts[var] = expr.text
            return var

        if isinstance(expr, A.Coordinate):
            mapped = dim_map.get(expr.id, [expr.id])
            if len(mapped) == 1:
                ax = mapped[0]
                var = self.emit(ax, Shape((ax,), "int"), "const", (), hint="c")
                self.consts[var] = f"(for {ax}. {ax})"
                return var
            raise ADError(f"cannot differentiate index expression over product axis {mapped}")

        if isinstance(expr, A.Name):
            if expr.id in env:
                return env[expr.id]
            if expr.id in ("inf", "pi", "true", "false"):
                sh = Shape((), "bool" if expr.id in ("true", "false") else "float")
                var = self.emit(expr.id, sh, "const", (), hint="c")
                self.consts[var] = expr.id
                return var
            fglobals = self.an.globals_by_file.get(path, {})
            if expr.id in fglobals:
                sh = fglobals[expr.id]
                var = self.emit(expr.id, sh, "const", (), hint="c")
                self.consts[var] = self.literals.get((path, expr.id), expr.id)
                return var
            expr = A.SizeExpr(expr.span, expr)

        if isinstance(expr, A.SizeExpr):
            if isinstance(expr.expr, A.Name):
                mapped = dim_map.get(expr.expr.id, [expr.expr.id])
                code = "(" + " * ".join(mapped) + ")" if len(mapped) > 1 else mapped[0]
                var = self.emit(code, Shape((), "int"), "const", (), hint="c")
                self.consts[var] = code
                return var
            iv = self.trace_expr(expr.expr, env, dim_map, path)
            return self.emit(f"abs({iv})", self.shapes[iv], "call_scalar", (iv,), {"fn": "abs"}, hint=hint)

        if isinstance(expr, A.Unary):
            ov = self.trace_expr(expr.operand, env, dim_map, path)
            sh = self.shapes[ov]
            op_code = f"({expr.op}{self._expr_ref(ov)})" if expr.op != "not" else f"(not {self._expr_ref(ov)})"
            out_sh = Shape(sh.axes, "bool" if expr.op == "not" else number_elem(sh.elem))
            return self.emit(op_code, out_sh, "un", (ov,), {"op": expr.op}, hint=hint)

        if isinstance(expr, A.Binary):
            lv = self.trace_expr(expr.left, env, dim_map, path)
            rv = self.trace_expr(expr.right, env, dim_map, path)
            ls, rs = self.shapes[lv], self.shapes[rv]
            axes = _dedup(ls.axes + rs.axes)
            elem = "bool" if expr.op in ("==", "!=", "<", "<=", ">", ">=", "and", "or") else self._operator_elem(ls.elem, rs.elem)
            rhs = f"{self._expr_ref(lv)} {expr.op} {self._expr_ref(rv)}"
            op_kind = "const" if expr.op in NON_DIFF_OPS else "bin"
            deps = () if op_kind == "const" else (lv, rv)
            return self.emit(rhs, Shape(axes, elem), op_kind, deps, {"op": expr.op}, hint=hint)

        if isinstance(expr, A.Contract):
            lv = self.trace_expr(expr.left, env, dim_map, path)
            rv = self.trace_expr(expr.right, env, dim_map, path)
            ls, rs = self.shapes[lv], self.shapes[rv]
            c_axes = self._subst_axes(expr.axes, dim_map)
            c_set = set(c_axes)
            out_axes = _dedup([a for a in ls.axes + rs.axes if a not in c_set])
            c_str = c_axes[0] if len(c_axes) == 1 else "{" + " ".join(c_axes) + "}"
            rhs = f"{self._expr_ref(lv)} *{c_str} {self._expr_ref(rv)}"
            return self.emit(rhs, Shape(out_axes, self._operator_elem(ls.elem, rs.elem)), "contract", (lv, rv), {"axes": c_axes}, hint=hint)

        if isinstance(expr, A.ReduceExpr):
            raw_axes = [a for d in expr.dims for a in d.expand()]
            r_axes = self._subst_axes(raw_axes, dim_map)
            if expr.op in self.an.funcs and (expr.op == "mean" or expr.op not in PRIMITIVE_REDUCTIONS):
                bv = self.trace_expr(expr.body, env, dim_map, path)
                finfo = self.an.funcs[expr.op]
                sub_map = {finfo.in_dims[0]: list(r_axes)} if finfo.in_dims else {}
                return self.trace_func(finfo, [bv], sub_map)
            bv = self.trace_expr(expr.body, env, dim_map, path)
            return self._trace_reduce(expr.op, bv, r_axes, hint)

        if isinstance(expr, A.TupleExpr):
            return self._tuple([self.trace_expr(item, env, dim_map, path) for item in expr.items], hint)

        if isinstance(expr, A.IfExpr):
            cv = self.trace_expr(expr.cond, env, dim_map, path)
            tv = self.trace_expr(expr.then_expr, env, dim_map, path)
            ev = self.trace_expr(expr.else_expr, env, dim_map, path)
            return self._choose(cv, tv, ev, hint)

        if isinstance(expr, A.AxisOp):
            tv = self.trace_expr(expr.tensor, env, dim_map, path)
            cur = tv
            for op in expr.ops:
                src = self._subst_axes(_expand_dim_arg(op.source), dim_map)
                dst = self._subst_axes(_expand_dim_arg(op.target), dim_map)
                ts = self.shapes[cur]
                first_pos = min(ts.axes.index(a) for a in src)
                rem = [a for a in ts.axes if a not in src]
                new_axes = _dedup(rem[:first_pos] + list(dst) + rem[first_pos:])
                rhs = f"{self._expr_ref(cur)}{{{_axis_op(src, dst, op.mode)}}}"
                inverse = {"ravel": "unravel", "unravel": "ravel"}.get(op.mode, op.mode)
                cur = self.emit(rhs, Shape(new_axes, ts.elem), "axis_op", (cur,),
                                {"inverse": _axis_op(dst, src, inverse)}, hint=hint)
            return cur

        if isinstance(expr, A.IndexExpr):
            # Recognize `xl[l = l - 1]` on a scan output
            if isinstance(expr.tensor, A.Name) and expr.tensor.id in env:
                tvar = env[expr.tensor.id]
                scan_node = next((n for n in self.tape if n.var == tvar and n.op == "scan"), None)
                if scan_node is not None and _is_last_index_expr(expr, expr.tensor.id, scan_node.meta["scan_ax"]):
                    ax = scan_node.meta["scan_ax"]
                    ts = self.shapes[tvar]
                    rem = tuple(a for a in ts.axes if a != ax)
                    rhs = f"{tvar}[{ax} = {ax} - 1]"
                    return self.emit(rhs, Shape(rem, ts.elem), "scan_last", (tvar,), {"axis": ax}, hint=hint)

            tv = self.trace_expr(expr.tensor, env, dim_map, path)
            cur = tv
            for item in expr.items:
                tgt = self._subst_axes(_expand_dim_arg(item.target), dim_map)
                ax = tgt[0]
                iv = self.trace_expr(item.expr, env, dim_map, path)
                ts = self.shapes[cur]
                ish = self.shapes[iv]
                pos = min(ts.axes.index(a) for a in tgt)
                rem = tuple(a for a in ts.axes if a not in tgt)
                if len(tgt) > 1:
                    new = tuple(a for a in ish.axes if a not in rem)
                    rhs = f"{self._expr_ref(cur)}[{_fmt_axes_spec(tgt)}={self._expr_ref(iv)}]"
                    cur = self.emit(rhs, Shape(rem[:pos] + new + rem[pos:], ts.elem), "tuple_index",
                                    (cur,), {"axes": tgt, "idx_var": iv}, hint=hint)
                    continue
                new_axes = _dedup(rem[:pos] + ish.axes + rem[pos:])
                rhs = f"{self._expr_ref(cur)}[{ax}={self._expr_ref(iv)}]"
                cur = self.emit(rhs, Shape(new_axes, ts.elem), "index", (cur,), {"axis": ax, "idx_var": iv}, hint=hint)
            return cur

        if isinstance(expr, A.MemberExpr):
            ov = self.trace_expr(expr.obj, env, dim_map, path)
            osh = self.shapes[ov]
            # Struct field access (`p.w`, `p.n1.g`, `p.we`)
            if osh.elem in self.an.types:
                tinfo = self.an.types[osh.elem]
                fsh = tinfo.fields[expr.attr]
                full_sh = Shape(_dedup(osh.axes + fsh.axes), fsh.elem)
                rhs = f"{self._expr_ref(ov)}.{expr.attr}"
                var = self.emit(rhs, full_sh, "field", (ov,), {"field": expr.attr, "owner_type": osh.elem}, hint=f"{ov}_{expr.attr}")
                # Inline field path string cleanly when referencing it later (e.g. `p.n1.g`)
                self.consts[var] = rhs
                return var
            raise ADError(f"cannot differentiate member access '.{expr.attr}' on '{osh.elem}'")

        if isinstance(expr, A.CallExpr):
            in_dims: Optional[List[A.DimArg]] = None
            named_dims: List[Tuple[str, A.DimArg]] = []
            out_dims: Optional[List[A.DimArg]] = None
            callee = expr.callee
            if isinstance(callee, A.DimBind):
                in_dims = callee.in_dims
                named_dims = list(callee.named_dims)
                out_dims = callee.out_dims
                callee = callee.callee
            if not isinstance(callee, A.Name):
                raise ADError("cannot differentiate dynamic call")
            fname = callee.id
            arg_vars = [self.trace_expr(a, env, dim_map, path) for a in expr.args]

            if fname in PRIMITIVE_REDUCTIONS and fname not in self.an.funcs:
                raw_axes = [a for d in (in_dims or []) for a in d.expand()]
                axes = self._subst_axes(raw_axes, dim_map) if in_dims else self.shapes[arg_vars[0]].axes
                return self._trace_reduce(fname, arg_vars[0], axes, hint)
            if fname == "rank" and len(arg_vars) == 1:
                # Integer ranks are piecewise constant. Keep product axes intact.
                bind = " ".join(_fmt_axes_spec(self._subst_axes(_expand_dim_arg(d), dim_map))
                                for d in (in_dims or []))
                fn = f"rank{{{bind}}}" if bind else "rank"
                arg = arg_vars[0]
                return self.emit(f"{fn}({self._expr_ref(arg)})", Shape(self.shapes[arg].axes, "int"),
                                 "const", (), hint=hint)
            if fname in BUILTIN_SCALAR_FNS:
                axes = _dedup([a for v in arg_vars for a in self.shapes[v].axes])
                rhs = f"{fname}({', '.join(self._expr_ref(v) for v in arg_vars)})"
                deps = () if fname == "stopgrad" else tuple(arg_vars)
                return self.emit(rhs, Shape(axes, "float"), "call_scalar", deps, {"fn": fname}, hint=hint)

            # Resolve dim-bound alias if any
            if fname in self.an.func_aliases:
                cur_n = fname
                chain = []
                while cur_n in self.an.func_aliases:
                    al = self.an.func_aliases[cur_n]
                    chain.append(al)
                    cur_n = al.target_fn
                finfo = self.an.funcs[cur_n]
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
                raise ADError(f"unknown function '{fname}' in AD")

            # Build dim_map for call
            sub_map: Dict[str, List[str]] = {
                local: list(self._subst_axes([local], dim_map)) for local in finfo.in_dims
            }
            if in_dims is not None and len(in_dims) > 0:
                for local, caller in zip(finfo.in_dims, in_dims):
                    sub_map[local] = list(self._subst_axes(_expand_dim_arg(caller), dim_map))
            for slot, caller in named_dims:
                sub_map[slot] = list(self._subst_axes(_expand_dim_arg(caller), dim_map))
            if out_dims is not None and finfo.return_shape is not None:
                for ret_ax, caller_out in zip(finfo.return_shape.axes, out_dims):
                    sub_map[ret_ax] = list(self._subst_axes(_expand_dim_arg(caller_out), dim_map))

            # Keep selectors intact for native lowering. Their discrete outputs
            # route cotangents through gathers but have no cotangent themselves.
            index_result = finfo.return_shape and finfo.return_shape.elem.startswith("&")
            modular = self.has_traced_scan or any(len(v) > 1 for v in sub_map.values())
            if index_result or (_func_has_recurrence(finfo) and modular):
                extra_axes: List[str] = []
                for (p_axes, _, _), av in zip(finfo.param_shapes, arg_vars):
                    exp = {a for pa in p_axes for a in sub_map.get(pa, [pa])}
                    for a in self.shapes[av].axes:
                        if a not in exp:
                            extra_axes.append(a)
                ret = finfo.return_shape or Shape((), "float")
                out_axes = _dedup(extra_axes + [a for ra in ret.axes for a in sub_map.get(ra, [ra])])
                def slots_for(axes):
                    return " ".join(_fmt_axes_spec(sub_map.get(a, [a])) for a in axes)

                # An enclosing call may already have renamed the callee's axes.
                binding = slots_for(finfo.in_dims)
                if out_dims:
                    binding += " -> " + slots_for(ret.axes)
                bind_s = "{" + binding.strip() + "}" if binding else ""
                rhs = f"{finfo.node.name}{bind_s}({', '.join(self._expr_ref(v) for v in arg_vars)})"
                if index_result:
                    elem = "&" + self._subst_ax_single(ret.elem[1:], sub_map)
                    return self.emit(rhs, Shape(out_axes, elem), "const", (), hint=hint)
                # The VJP also takes dy, introducing output-only axes as inputs.
                slots = _dedup(list(finfo.in_dims) + list(ret.axes))
                vjp_bind = "{" + slots_for(slots) + "}" if slots else ""
                return self.emit(
                    rhs,
                    Shape(out_axes, ret.elem),
                    "call_mod",
                    tuple(arg_vars),
                    {"callee": finfo.node.name, "bind_str": vjp_bind, "arg_vars": arg_vars, "extra": _dedup(extra_axes)},
                    hint=hint,
                )

            return self.trace_func(finfo, arg_vars, sub_map)

        if isinstance(expr, A.LoopExpr):
            if expr.exclusive:
                raise ADError("source AD does not support exclusive scans")
            if expr.reverse:
                raise ADError("source AD does not support reverse folds")
            if expr.mode != "index" or len(expr.binds) != 1 or len(expr.body) != 1:
                raise ADError(f"AD over '{expr.kind}' currently supports single-state index loops with a function-call step")
            step_st = expr.body[0]
            if not isinstance(step_st, A.ExprStmt) or not isinstance(step_st.expr, A.CallExpr):
                raise ADError(f"AD over '{expr.kind}' step body must be a function call")
            bind = expr.binds[0]
            init_v = self.trace_expr(bind.init, env, dim_map, path, hint=f"{bind.name}_init")
            call = step_st.expr
            callee = call.callee
            in_dims = None
            out_dims = None
            if isinstance(callee, A.DimBind):
                in_dims, out_dims, callee = callee.in_dims, callee.out_dims, callee.callee
            if not isinstance(callee, A.Name) or callee.id not in self.an.funcs:
                raise ADError(f"AD '{expr.kind}' step callee must be a named Tensy function")
            step_info = self.an.funcs[callee.id]

            step_arg_vars: List[Optional[str]] = []
            carry_arg_idx = -1
            deps: List[str] = [init_v]
            for a_idx, arg_e in enumerate(call.args):
                if isinstance(arg_e, A.Name) and arg_e.id == bind.name:
                    carry_arg_idx = a_idx
                    step_arg_vars.append(None)
                else:
                    tr_arg = arg_e
                    if (
                        isinstance(arg_e, A.IndexExpr)
                        and len(arg_e.items) == 1
                        and arg_e.items[0].target is not None
                        and isinstance(arg_e.items[0].expr, A.Name)
                        and arg_e.items[0].expr.id == expr.axis_var
                    ):
                        tr_arg = arg_e.tensor
                    av = self.trace_expr(tr_arg, env, dim_map, path)
                    step_arg_vars.append(av)
                    deps.append(av)
            if carry_arg_idx == -1:
                raise ADError(f"'{expr.kind}' step call does not reference carry '{bind.name}'")

            mapped_ax = self._subst_ax_single(expr.axis_var, dim_map)
            init_sh = self.shapes[init_v]
            prev_var = self.fresh(bind.name + "p")
            nxt_var = self.fresh(bind.name + "l")
            self.shapes[prev_var] = Shape((mapped_ax,) + init_sh.axes, init_sh.elem)
            self.shapes[nxt_var] = Shape((mapped_ax,) + init_sh.axes, init_sh.elem)

            carry = self.fresh("carry")
            call_arg_strs = [carry if av is None else self._expr_ref(av) +
                             (f"[{mapped_ax}={mapped_ax}]" if mapped_ax in self.shapes[av].axes else "")
                             for av in step_arg_vars]
            bind_s = ""
            if in_dims is not None or out_dims is not None:
                lhs_s = " ".join(d.display() for d in (in_dims or []))
                rhs_s = (" -> " + " ".join(d.display() for d in out_dims)) if out_dims is not None else ""
                bind_s = "{" + (lhs_s + rhs_s).strip() + "}"
            step_call_str = f"{callee.id}{bind_s}({', '.join(call_arg_strs)})"

            step_map = {a: _expand_dim_arg(d) for a, d in zip(step_info.in_dims, in_dims or [])}
            step_axes = self._subst_axes(step_info.return_shape.axes, step_map)
            self.has_traced_scan = True
            self.tape.append(
                TapeNode(
                    var=nxt_var,
                    rhs="",
                    shape=self.shapes[nxt_var],
                    op="scan",
                    deps=tuple(deps),
                    meta={
                        "prev_var": prev_var,
                        "scan_ax": mapped_ax,
                        "init_var": init_v,
                        "step_fn": step_info.node.name, "step_axes": step_axes,
                        "step_arg_vars": step_arg_vars,
                        "carry_arg_idx": carry_arg_idx,
                        "step_call_str": step_call_str,
                        "bind_str": bind_s,
                        "fwd_lines": [
                            f"{nxt_var} = scan {mapped_ax} with {carry} = {self._expr_ref(init_v)}",
                            f"    {step_call_str}",
                            f"{prev_var}[{mapped_ax}] = {self._expr_ref(init_v)} if {mapped_ax} == 0 else {nxt_var}[{mapped_ax} = {mapped_ax} - 1]",
                        ],
                    },
                )
            )
            if expr.kind == "scan":
                return nxt_var
            return self.emit(
                f"{nxt_var}[{mapped_ax} = {mapped_ax} - 1]",
                init_sh,
                "scan_last",
                (nxt_var,),
                {},
                hint=hint,
            )

        raise ADError(f"unsupported expression {type(expr).__name__} in source-to-source AD")


def _emit_backward_tensy(
    analysis: Analysis,
    info: FuncInfo,
    wrt_param: str,
    *,
    mode: str = "grad",
    fn_name: Optional[str] = None,
    helpers: Optional[Dict[str, str]] = None,
    wrt_params: Optional[List[str]] = None,
) -> str:
    """Emit a pure Tensy source function computing `grad`, `value_and_grad` or `vjp` of `info` w.r.t. one or more params."""
    if helpers is None:
        helpers = {}
    targets = wrt_params if wrt_params is not None else [wrt_param]
    param_names = [p.name for p in info.node.params]
    for wp in targets:
        if wp not in param_names:
            raise ADError(f"function '{info.node.name}' has no parameter '{wp}'")

    def ensure_vjp(callee_name: str, wrt_list: List[str]) -> str:
        vjp_name = f"{callee_name}_vjp_{'_'.join(wrt_list)}"
        if vjp_name not in helpers:
            helpers[vjp_name] = ""  # guard against cycles
            helpers[vjp_name] = _emit_backward_tensy(
                analysis,
                analysis.funcs[callee_name],
                wrt_list[0],
                mode="vjp",
                fn_name=vjp_name,
                helpers=helpers,
                wrt_params=wrt_list,
            )
        return vjp_name

    tracer = _Tracer(analysis, info)
    for p, (axes, _has_ell, elem) in zip(info.node.params, info.param_shapes):
        tracer.used_names.add(p.name)
        tracer.shapes[p.name] = Shape(axes, elem)
    for a in info.in_dims:
        tracer.used_names.add(a)

    out_var = tracer.trace_func(info, param_names, {})
    out_shape = tracer.shapes[out_var]

    if mode in ("grad", "value_and_grad") and out_shape.axes:
        raise ADError(
            f"cannot emit scalar grad for '{info.node.name}': return shape is {out_shape.format()} (use mode='vjp')"
        )

    # Reachability from all `targets` forward along tape deps
    active: Set[str] = set(targets)
    for node in tracer.tape:
        if any(d in active for d in node.deps):
            active.add(node.var)

    # Backward accumulation
    cots: Dict[str, List[str]] = {}
    # For struct fields: map `(owner_var, field_name) -> list of cotangent term strings`
    field_cots: Dict[Tuple[str, str], List[str]] = {}
    # Map `(owner_var, field_name) -> field tape var` (so nested structs can be walked)
    field_child_vars: Dict[Tuple[str, str], List[str]] = {}
    for node in tracer.tape:
        if node.op == "field":
            (owner_v,) = node.deps
            field_child_vars.setdefault((owner_v, node.meta["field"]), []).append(node.var)

    def add_cot(target: str, term: str) -> None:
        if target in active:
            cots.setdefault(target, []).append(term)

    ## Write the cotangent of a record from the cotangents of its fields.
    def build_struct_expr(owner_vars: List[str], type_name: str, access_path: str) -> str:
        tinfo = analysis.types[type_name]
        field_entries: List[str] = []
        for fname, fsh in tinfo.fields.items():
            direct_terms: List[str] = []
            child_vars: List[str] = []
            for ov in owner_vars:
                direct_terms.extend(field_cots.get((ov, fname), []))
                child_vars.extend(field_child_vars.get((ov, fname), []))
            sub_access = f"{access_path}.{fname}"
            if fsh.elem in analysis.types:
                if direct_terms and not any(
                    (cv, sub_f) in field_cots or (cv, sub_f) in field_child_vars
                    for cv in child_vars
                    for sub_f in analysis.types[fsh.elem].fields
                ):
                    val_code = " + ".join(direct_terms)
                elif child_vars:
                    val_code = build_struct_expr(child_vars, fsh.elem, sub_access)
                    if direct_terms:
                        val_code = " + ".join(direct_terms + [val_code])
                else:
                    val_code = f"(0 * {sub_access})"
            else:
                if direct_terms:
                    val_code = " + ".join(direct_terms)
                else:
                    val_code = f"(0 * {sub_access})"
            field_entries.append(f"{fname}={val_code}")
        return f"{type_name}({', '.join(field_entries)})"

    ## True once any field of a record, however deeply nested, has a cotangent.
    def has_field_cots(var: str) -> bool:
        return any(owner == var and ((owner, f) in field_cots or any(map(has_field_cots, children)))
                   for (owner, f), children in field_child_vars.items())

    dy_name = "dy" if "dy" not in tracer.used_names else "dy_out"
    if mode == "vjp":
        tracer.used_names.add(dy_name)
        cots[out_var] = [dy_name]
    else:
        cots[out_var] = ["1"]

    bwd_lines: List[str] = []
    cot_vars: Dict[str, str] = {}
    used_cot_names: Set[str] = set(tracer.used_names)

    def fresh_cot(base: str) -> str:
        cand = base
        k = 1
        while cand in used_cot_names:
            k += 1
            cand = f"{base}_{k}"
        used_cot_names.add(cand)
        return cand

    def get_cot_var(var: str) -> Optional[str]:
        if var in cot_vars:
            return cot_vars[var]
        terms = cots.get(var)
        if not terms:
            return None
        if len(terms) == 1 and (terms[0] == "1" or terms[0] == dy_name):
            cot_vars[var] = terms[0]
            return terms[0]
        cname = fresh_cot(f"d_{var}")
        rhs = " + ".join(terms)
        bwd_lines.append(f"    {cname} = {rhs}")
        cot_vars[var] = cname
        return cname

    # A fold uses only the terminal cotangent. A scan can additionally
    # receive a distinct contribution at every output position.
    stacked = {out_var}
    for n in tracer.tape:
        if n.op != "scan_last":
            stacked.update(n.deps)

    for node in reversed(tracer.tape):
        if node.var not in active:
            continue
        if node.op == "field":
            (owner_v,) = node.deps
            fname = node.meta["field"]
            if node.var in cots:
                dv = get_cot_var(node.var)
                if dv is not None:
                    field_cots.setdefault((owner_v, fname), []).append(dv)
            continue

        if has_field_cots(node.var):
            add_cot(node.var, build_struct_expr([node.var], node.shape.elem, node.var))
        if node.var not in cots:
            continue
        dv = get_cot_var(node.var)
        if dv is None:
            continue
        sv = node.shape
        ref = tracer._expr_ref

        if node.op in ("bin", "contract") and sv.elem in analysis.types:
            for d in node.deps:
                if d in active and tracer.shapes[d].elem not in analysis.types:
                    raise ADError(f"cannot differentiate the record '{node.rhs}' with respect to '{d}'; scale its fields separately")
        if node.op == "tuple":
            raise ADError(f"cannot differentiate the whole tuple {node.rhs}; use its items separately")
        elif node.op == "broadcast":
            (a,) = node.deps
            add_cot(a, _reduce_to(dv, sv.axes, tracer.shapes[a].axes))
        elif node.op == "un":
            (a,) = node.deps
            if node.meta["op"] == "-":
                add_cot(a, f"(-{dv})")
            elif node.meta["op"] == "+":
                add_cot(a, dv)

        elif node.op == "bin":
            a, b = node.deps
            sa, sb = tracer.shapes[a], tracer.shapes[b]
            op = node.meta["op"]
            ra, rb = ref(a), ref(b)
            if op == "+":
                add_cot(a, _reduce_to(dv, sv.axes, sa.axes))
                add_cot(b, _reduce_to(dv, sv.axes, sb.axes))
            elif op == "-":
                add_cot(a, _reduce_to(dv, sv.axes, sa.axes))
                add_cot(b, _reduce_to(f"(-{dv})", sv.axes, sb.axes))
            elif op == "*":
                add_cot(a, _reduce_to(f"({dv} * {rb})", sv.axes, sa.axes))
                add_cot(b, _reduce_to(f"({dv} * {ra})", sv.axes, sb.axes))
            elif op == "/":
                add_cot(a, _reduce_to(f"({dv} / {rb})", sv.axes, sa.axes))
                add_cot(b, _reduce_to(f"(-{dv} * {ra} / ({rb} ^ 2))", sv.axes, sb.axes))
            elif op == "^":
                add_cot(a, _reduce_to(f"({dv} * {rb} * ({ra} ^ ({rb} - 1)))", sv.axes, sa.axes))
                if b not in tracer.consts:
                    add_cot(b, _reduce_to(f"({dv} * {node.var} * log({ra}))", sv.axes, sb.axes))
            else:
                raise ADError(f"unsupported binary op '{op}' in AD")

        elif node.op == "contract":
            a, b = node.deps
            sa, sb = tracer.shapes[a], tracer.shapes[b]
            ra, rb = ref(a), ref(b)
            ca = [ax for ax in sv.axes if ax in sb.axes and ax not in sa.axes]
            if ca:
                cs = ca[0] if len(ca) == 1 else "{" + " ".join(ca) + "}"
                term_a = f"({dv} *{cs} {rb})"
                rem_axes = _dedup([ax for ax in sv.axes + sb.axes if ax not in set(ca)])
                add_cot(a, _reduce_to(term_a, rem_axes, sa.axes))
            else:
                add_cot(a, _reduce_to(f"({dv} * {rb})", _dedup(sv.axes + sb.axes), sa.axes))

            cb = [ax for ax in sv.axes if ax in sa.axes and ax not in sb.axes]
            if cb:
                cs = cb[0] if len(cb) == 1 else "{" + " ".join(cb) + "}"
                term_b = f"({dv} *{cs} {ra})"
                rem_axes = _dedup([ax for ax in sv.axes + sa.axes if ax not in set(cb)])
                add_cot(b, _reduce_to(term_b, rem_axes, sb.axes))
            else:
                add_cot(b, _reduce_to(f"({dv} * {ra})", _dedup(sv.axes + sa.axes), sb.axes))

        elif node.op == "reduce":
            (body,) = node.deps
            sb = tracer.shapes[body]
            r_axes = node.meta["axes"]
            rop = node.meta["op"]
            if rop == "sum":
                add_cot(body, _broadcast_to(dv, sv.axes, ref(body), sb.axes))
            elif rop == "mean":
                denom = " * ".join(r_axes)
                add_cot(body, _broadcast_to(f"({dv} / ({denom}))", sv.axes, ref(body), sb.axes))
            elif rop in ("max", "min"):
                m = f"({ref(body)} == {node.var})"
                add_cot(body, f"({dv} * {m} / (sum{{{_fmt_axes_spec(r_axes)}}} {m}))")
            elif rop == "prod":
                add_cot(body, f"({dv} * {node.var} / {ref(body)})")
            else:
                raise ADError(f"unsupported reduction '{rop}' in AD")

        elif node.op == "if":
            t_v, e_v = node.deps
            cond = node.meta["cond"]
            st, se = tracer.shapes[t_v], tracer.shapes[e_v]
            add_cot(t_v, _reduce_to(f"({dv} if {cond} else 0)", sv.axes, st.axes))
            add_cot(e_v, _reduce_to(f"(0 if {cond} else {dv})", sv.axes, se.axes))

        elif node.op == "call_scalar":
            fn = node.meta["fn"]
            if not node.deps:
                continue
            (a,) = node.deps
            ra = ref(a)
            if fn == "exp":
                add_cot(a, f"({dv} * {node.var})")
            elif fn == "log":
                add_cot(a, f"({dv} / {ra})")
            elif fn == "sqrt":
                add_cot(a, f"({dv} / (2 * {node.var}))")
            elif fn == "sin":
                add_cot(a, f"({dv} * cos({ra}))")
            elif fn == "cos":
                add_cot(a, f"(-{dv} * sin({ra}))")
            elif fn == "tanh":
                add_cot(a, f"({dv} * (1 - ({node.var} ^ 2)))")
            elif fn == "abs":
                add_cot(a, f"({dv} * sign({ra}))")
            elif fn == "erf":
                add_cot(a, f"({dv} * (2 / sqrt(pi)) * exp(-({ra} ^ 2)))")
            elif fn in ("floor", "ceil", "round", "sign", "stopgrad"):
                pass
            else:
                raise ADError(f"no AD rule for builtin '{fn}'")

        elif node.op == "axis_op":
            (a,) = node.deps
            add_cot(a, f"{dv}{{{node.meta['inverse']}}}")

        elif node.op == "index":
            (a,) = node.deps
            sa = tracer.shapes[a]
            ax = node.meta["axis"]
            iv = node.meta["idx_var"]
            ish = tracer.shapes[iv]
            idx_ref = ref(iv)
            rem_a = {x for x in sa.axes if x != ax}
            new_idx_axes = tuple(x for x in ish.axes if x not in rem_a)
            if not new_idx_axes:
                # Scalar index or index whose axes are already shared with `a` (e.g. batched `v1[vo=y]`):
                add_cot(a, f"({dv} * ({idx_ref} == (for {ax}. {ax})))")
            else:
                if (len(new_idx_axes) == 1 and ax not in new_idx_axes
                        and idx_ref == f"(for {new_idx_axes[0]}. {new_idx_axes[0]})"):
                    idx_ref = new_idx_axes[0]
                if ax in new_idx_axes:
                    p_ax = ax + "'"
                    dv_r = f"{dv}{{{p_ax}={ax}}}"
                    iv_r = f"{idx_ref}{{{p_ax}={ax}}}"
                    sum_axes = tuple(p_ax if x == ax else x for x in new_idx_axes)
                    add_cot(a, f"(sum{{{_fmt_axes_spec(sum_axes)}}} {dv_r} * ({iv_r} == (for {ax}. {ax})))")
                else:
                    add_cot(a, f"(sum{{{_fmt_axes_spec(new_idx_axes)}}} {dv} * ({idx_ref} == (for {ax}. {ax})))")

        elif node.op == "tuple_index":
            # Flatten only the selected dimensions. Repeated coordinates
            # accumulate through the same scatter rule as a single index.
            (a,) = node.deps
            axes = node.meta["axes"]
            iv = node.meta["idx_var"]
            kept = set(tracer.shapes[a].axes) - set(axes)
            red = tuple(x for x in tracer.shapes[iv].axes if x not in kept)
            coords = [fresh_cot("coord") for _ in axes]
            flat = fresh_cot("flat")
            offset = fresh_cot("offset")
            bwd_lines.append(f"    {', '.join(coords)} = {ref(iv)}")
            bwd_lines.append(f"    {flat} = " + " * ".join(axes))
            index = coords[0]
            for axis, coord in zip(axes[1:], coords[1:]):
                index = f"({index} * {axis} + {coord})"
            bwd_lines.append(f"    {offset} = {index}")
            term = f"{dv} * ({offset} == (for {flat}. {flat}))"
            if red:
                term = f"sum{{{_fmt_axes_spec(red)}}} {term}"
            add_cot(a, f"({term}){{{_fmt_axes_spec(axes)}={flat}}}")

        elif node.op == "scan_last":
            # Passes cotangent `dv` to the scan node as its final-step cotangent
            (scan_var,) = node.deps
            if scan_var in stacked:
                axis = tracer.shapes[scan_var].axes[0]
                dv = f"({dv} * (for {axis}. {axis} == |{axis}| - 1))"
            add_cot(scan_var, dv)

        elif node.op == "scan":
            # Emit reverse recurrence over `scan_ax` using a SINGLE combined VJP for carry + active args!
            prev_var = node.meta["prev_var"]
            scan_ax = node.meta["scan_ax"]
            init_var = node.meta["init_var"]
            step_fn = node.meta["step_fn"]
            step_info = analysis.funcs[step_fn]
            step_arg_vars = node.meta["step_arg_vars"]
            carry_idx = node.meta["carry_arg_idx"]
            bind_s = node.meta["bind_str"]

            carry_param_name = step_info.node.params[carry_idx].name
            active_non_carry: List[Tuple[int, str, str]] = []
            for a_idx, av in enumerate(step_arg_vars):
                if av is not None and av in active:
                    active_non_carry.append((a_idx, av, step_info.node.params[a_idx].name))

            wrt_list = [carry_param_name] + [pname for _, _, pname in active_non_carry]
            vjp_combined = ensure_vjp(step_fn, wrt_list)

            d_out_v = fresh_cot(f"d_{node.var}")
            d_in_v = fresh_cot(f"d_{prev_var}")
            # The reverse scan stores cotangents in traversal order. Restore
            # each stacked argument's order before returning its cotangent.
            rev = fresh_cot("reverse")
            bwd_lines.append(f"    {rev}[{scan_ax}] = |{scan_ax}| - 1 - {scan_ax}")
            at = f"[{scan_ax}={rev}[{scan_ax}={scan_ax}]]"
            args = [prev_var + at if av is None else ref(av) +
                    (at if scan_ax in tracer.shapes[av].axes else "") for av in step_arg_vars]
            seed, incoming = dv, d_out_v
            if node.var in stacked:
                seed = f"0 * {ref(init_var)}"
                incoming = f"({d_out_v} + {dv}{at})"
            call = f"{vjp_combined}{bind_s}({', '.join(args + [incoming])})"
            outputs, seeds = [d_in_v], [f"{d_out_v} = {seed}"]
            step_axes = set(node.meta["step_axes"])
            extra = tuple(a for a in sv.axes if a != scan_ax and a not in step_axes)
            for _, av, _ in active_non_carry:
                grad = fresh_cot(f"d_{av}")
                outputs.append(grad)
                per_step = scan_ax in tracer.shapes[av].axes
                seed = ref(av) + (f"[{scan_ax}=0]" if per_step else "")
                seeds.append(f"{fresh_cot('slot')} = {seed}")
                add_cot(av, f"{grad}[{scan_ax}={rev}]" if per_step else f"(sum{{{scan_ax}}} {grad})")
            lhs = ", ".join(outputs)
            bwd_lines.append(f"    {lhs} = scan {scan_ax} with {', '.join(seeds)}")
            if extra and active_non_carry:
                local = [fresh_cot("part") for _ in outputs]
                bwd_lines.append(f"        {', '.join(local)} = {call}")
                terms = [local[0]] + [_reduce_to(v, extra, ()) for v in local[1:]]
                call = ", ".join(terms)
            bwd_lines.append("        " + call)
            if init_var in active:
                add_cot(init_var, f"{d_in_v}[{scan_ax}={scan_ax} - 1]")

        elif node.op == "call_mod":
            callee_name = node.meta["callee"]
            callee_info = analysis.funcs[callee_name]
            arg_vars = node.meta["arg_vars"]
            bind_s = node.meta["bind_str"]
            call_args = [ref(av) for av in arg_vars] + [dv]
            for a_idx, av in enumerate(arg_vars):
                if av in active:
                    p_name = callee_info.node.params[a_idx].name
                    vjp_fn = ensure_vjp(callee_name, [p_name])
                    d_arg = fresh_cot(f"d_{av}")
                    bwd_lines.append(f"    {d_arg} = {vjp_fn}{bind_s}({', '.join(call_args)})")
                    av_sh = tracer.shapes[av]
                    extra_on_call = node.meta["extra"]
                    d_arg_axes = _dedup(extra_on_call + av_sh.axes)
                    add_cot(av, _reduce_to(d_arg, d_arg_axes, av_sh.axes))

    # Build final gradient expression(s) for each parameter in `targets`
    def _build_param_grad(wp: str) -> Tuple[str, str]:
        w_idx = param_names.index(wp)
        w_axes, w_ell, w_elem = info.param_shapes[w_idx]
        if w_elem in analysis.types:
            has_field_access = any(ov == wp for (ov, _) in field_cots) or any(ov == wp for (ov, _) in field_child_vars)
            whole_cot = get_cot_var(wp) if wp in cots else None
            if whole_cot is not None and not has_field_access:
                expr_s = whole_cot
            else:
                struct_expr = build_struct_expr([wp], w_elem, wp)
                expr_s = f"({whole_cot} + {struct_expr})" if whole_cot is not None else struct_expr
        else:
            if wp not in cots:
                expr_s = f"(0 * {wp})" if w_axes else "0"
            else:
                expr_s = get_cot_var(wp) or "0"
                if w_axes and expr_s in ("0", "1"):
                    expr_s = f"({expr_s} + 0 * {wp})"

        any_ell_local = any(e for _, e, _ in info.param_shapes)
        r_ax = list(info.signature_axes(w_axes)) + (["..."] if (w_ell or (mode == "vjp" and any_ell_local and w_elem in analysis.types)) else [])
        if w_elem in analysis.types:
            sh_p = ("[" + " ".join(r_ax) + "]") if r_ax else ""
            ann_s = f"{sh_p}{w_elem}"
        elif r_ax:
            ann_s = f"[{' '.join(r_ax)}]float"
        else:
            ann_s = "float"
        return expr_s, ann_s

    built = [_build_param_grad(wp) for wp in targets]
    # Root the primal in the same tape so forward pruning retains the loss.
    if mode == "value_and_grad":
        built.insert(0, (tracer._expr_ref(out_var), out_shape.elem))
    if len(built) == 1:
        final_expr = built[0][0]
        w_idx0 = param_names.index(targets[0])
        w_axes0, w_ell0, w_elem0 = info.param_shapes[w_idx0]
        any_ell0 = any(e for _, e, _ in info.param_shapes)
        r_ax0 = list(info.signature_axes(w_axes0)) + (["..."] if (w_ell0 or (mode == "vjp" and any_ell0 and w_elem0 in analysis.types)) else [])
        if w_elem0 in analysis.types:
            ret_ann = f" -> {('[' + ' '.join(r_ax0) + ']') if r_ax0 else ''}{w_elem0}"
        elif r_ax0:
            ret_ann = f" -> [{' '.join(r_ax0)}]"
        else:
            ret_ann = ""
    else:
        final_expr = ", ".join(e for e, _ in built)
        ret_ann = " -> (" + ", ".join(a for _, a in built) + ")"

    # A scan or extent binding also defines a name distinct from its tape variable.
    tape_by_var = {node.var: node for node in tracer.tape}
    needed_fwd: Set[str] = set()

    bindings = {}
    for node in tracer.tape:
        if node.op == "scan":
            bindings[node.meta["prev_var"]] = node.var
        elif node.op == "size" and not (mode == "vjp" and node.meta["ax"] in out_shape.axes):
            # The incoming cotangent already binds every output index.
            bindings[node.meta["ax"]] = node.var

    def mark_refs(text: str) -> bool:
        before = len(needed_fwd)
        for word in IDENT_RE.findall(text):
            if word in tape_by_var and word not in tracer.consts:
                needed_fwd.add(word)
            if word in bindings:
                needed_fwd.add(bindings[word])
        return len(needed_fwd) != before

    for line in bwd_lines:
        mark_refs(line)
    mark_refs(final_expr)
    changed = True
    while changed:
        changed = False
        for var in list(needed_fwd):
            node = tape_by_var[var]
            if node.op == "scan":
                for fl in node.meta["fwd_lines"]:
                    if mark_refs(fl):
                        changed = True
            else:
                if mark_refs(node.rhs):
                    changed = True

    # Build function header
    out_fn_name = fn_name or f"{info.node.name}_{mode}_{'_'.join(targets)}"
    param_strs: List[str] = []
    any_ell = any(e for _, e, _ in info.param_shapes)
    for p, (axes, has_ell, elem) in zip(info.node.params, info.param_shapes):
        if p.type_expr is not None:
            ax_list = list(info.signature_axes(axes)) + (["..."] if has_ell else [])
            sh_s = ("[" + " ".join(ax_list) + "]") if ax_list else ""
            param_strs.append(f"{p.name} : {sh_s}{elem}")
        elif p.shape is not None:
            ax_list = list(info.signature_axes(axes)) + (["..."] if has_ell else [])
            param_strs.append(f"{p.name}[{' '.join(ax_list)}]")
        else:
            param_strs.append(p.name)
    if mode == "vjp":
        dy_axes = list(info.signature_axes(out_shape.axes)) + (["..."] if any_ell else [])
        param_strs.append(f"{dy_name}[{' '.join(dy_axes)}]" if dy_axes else dy_name)

    header = f"{out_fn_name}({', '.join(param_strs)}){ret_ann}"
    lines = [header]
    for node in tracer.tape:
        if node.var in needed_fwd:
            if node.op == "size":
                lines.append(f"    {node.rhs}")
            elif node.op == "scan":
                for fl in node.meta["fwd_lines"]:
                    lines.append(f"    {fl}")
            else:
                lines.append(f"    {node.var} = {node.rhs}")
    lines.extend(bwd_lines)
    lines.append(f"    {final_expr}")
    return "\n".join(lines) + "\n"


def differentiate_function(
    files: List[Tuple[str, str]],
    fn_name: str,
    wrt_param: str,
    mode: str = "auto",
) -> str:
    """Generate pure Tensy source (including any modular VJP helpers) for `fn_name` w.r.t. `wrt_param`."""
    analysis = analyze(files)
    errors = [d for d in analysis.diags if d.severity == "error"]
    if errors:
        msg = "\n".join(f"{d.path}:{d.line}:{d.col}: {d.message}" for d in errors)
        raise ADError(f"input has check errors:\n{msg}")
    if fn_name not in analysis.funcs:
        raise ADError(f"unknown function '{fn_name}'")
    info = analysis.funcs[fn_name]
    if mode == "auto":
        ret = info.return_shape
        mode = "grad" if (ret is not None and not ret.axes) else "vjp"
    helpers: Dict[str, str] = {}
    main_src = _emit_backward_tensy(analysis, info, wrt_param, mode=mode, helpers=helpers)
    parts = [src for src in helpers.values() if src] + [main_src]
    return "\n".join(parts)


GRAD_CALL_RE = re.compile(r"\b(grad|value_and_grad)\{([A-Za-z][A-Za-z0-9_]*)\}\(([A-Za-z][A-Za-z0-9_]*)\)")


def expand_grads(files: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Desugar grad and value_and_grad calls into pure Tensy source."""
    analysis = analyze(files)
    errors = [d for d in analysis.diags if d.severity == "error"]
    if errors:
        msg = "\n".join(f"{d.path}:{d.line}:{d.col}: {d.message}" for d in errors)
        raise ADError(f"input has check errors:\n{msg}")

    helpers: Dict[str, str] = {}
    generated_mains: Dict[str, str] = {}
    out_files: List[Tuple[str, str]] = []

    for path, src in files:
        def repl(m: re.Match) -> str:
            mode, wrt, fn_name = m.groups()
            grad_fn = f"{fn_name}_{mode}_{wrt}"
            if grad_fn not in generated_mains:
                if fn_name not in analysis.funcs:
                    raise ADError(f"unknown function '{fn_name}' in {mode}{{{wrt}}}({fn_name})")
                generated_mains[grad_fn] = _emit_backward_tensy(
                    analysis,
                    analysis.funcs[fn_name],
                    wrt,
                    mode=mode,
                    fn_name=grad_fn,
                    helpers=helpers,
                )
            return grad_fn

        new_src = GRAD_CALL_RE.sub(repl, src)
        if generated_mains and new_src != src:
            emitted = [s for s in helpers.values() if s] + list(generated_mains.values())
            new_src = new_src.rstrip() + "\n\n# ---- generated by tensy.ad ----\n\n" + "\n".join(emitted)
            helpers.clear()
            generated_mains.clear()
        out_files.append((path, new_src))

    return out_files
