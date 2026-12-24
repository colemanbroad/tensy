"""Hover, go-to-definition, highlights, and document symbols for Tensy LSP."""

from __future__ import annotations

from typing import List, Optional, Tuple

from . import ast as A
from .infer import Analysis, FuncInfo, Shape, TypeInfo, _ix_target
from .lexer import split_comment
from .semantic import call_shape, extent_at as _extent_at


def _program_for(analysis: Analysis, path: str) -> Optional[A.Program]:
    return next((p for p in analysis.programs if p.path == path), None)


def _enclosing_typedef(prog: A.Program, lineno: int) -> Optional[A.TypeDef]:
    for stmt in prog.stmts:
        if isinstance(stmt, A.TypeDef) and stmt.span.line <= lineno <= stmt.span.end_line:
            return stmt
    return None


def _docs_for(prog: A.Program, line: int) -> str:
    """Leading `#` comment lines directly above `line` (1-based) plus trailing comment."""
    idx = line - 1
    out: List[str] = []
    r = idx - 1
    while r >= 0 and prog.lines[r].strip().startswith("#"):
        out.insert(0, prog.lines[r].strip().lstrip("#").strip())
        r -= 1
    if 0 <= idx < len(prog.lines):
        _, trail = split_comment(prog.lines[idx])
        if trail:
            out.append(trail.lstrip("#").strip())
    return "\n".join(out)


def _func_header(info: FuncInfo, prog: Optional[A.Program]) -> str:
    params_parts: List[str] = []
    for p, (axes, has_ell, elem) in zip(info.node.params, info.param_shapes):
        ax_list = list(info.signature_axes(axes)) + (["..."] if has_ell else [])
        if p.type_expr is not None:
            shape_str = ("[" + " ".join(ax_list) + "]") if ax_list else ""
            params_parts.append(f"{p.name} : {shape_str}{elem}")
        elif p.shape is not None:
            params_parts.append(f"{p.name}[{' '.join(ax_list)}]")
        else:
            params_parts.append(p.name)
    ret = info.return_shape.map_axes(info.signature_axes).format() if info.return_shape else "?"
    return f"{info.node.name}({', '.join(params_parts)}) -> {ret}"


def _type_block(tinfo: TypeInfo) -> str:
    lines = [f"type {tinfo.node.name}"]
    for fname, sh in tinfo.fields.items():
        lines.append(f"    {fname} : {sh.format()}")
    return "\n".join(lines)


def _axes_domain_info(
    analysis: Analysis,
    axes: Tuple[str, ...],
    prefer_path: str,
    fallback_path: Optional[str] = None,
) -> str:
    """Format per-axis domain info for a tensor hover, e.g. `pos: Seq, j: Proj {q k v}`."""
    if not axes:
        return ""
    doms_pref = analysis.domains_by_file.get(prefer_path, {})
    doms_fb = analysis.domains_by_file.get(fallback_path, {}) if fallback_path and fallback_path != prefer_path else {}
    fsizes_pref = analysis.domain_sizes_by_file.get(prefer_path, {})
    fsizes_fb = analysis.domain_sizes_by_file.get(fallback_path, {}) if fallback_path else {}
    parts: List[str] = []
    for ax in axes:
        if ax.startswith("$"):
            continue
        base = ax.rstrip("'\"")
        dom = doms_pref.get(ax) or doms_pref.get(base) or doms_fb.get(ax) or doms_fb.get(base)
        if dom:
            sz = fsizes_pref.get(ax, fsizes_fb.get(ax))
            sz_s = f" ({sz})" if sz is not None else ""
            parts.append(f"`{ax}`: `{dom}`{sz_s}")
        else:
            sz = fsizes_pref.get(ax, fsizes_fb.get(ax))
            sz_s = f" (= {sz})" if sz is not None else ""
            parts.append(f"`{ax}`{sz_s}")
    return "indices: " + ", ".join(parts)


def _index_hover(fn: FuncInfo, name: str) -> str:
    if name in fn.shape_inputs:
        return (f"Ordered index tuple `{name}` of `{fn.node.name}`. "
                f"The caller supplies its lengths explicitly, e.g. `{fn.node.name}{{{name}={name}}}(...)`.")
    if name in fn.pack_dims:
        return f"Ordered index tuple `{name}` of `{fn.node.name}`."
    text = f"Index parameter `{name}` of `{fn.node.name}`."
    if name in fn.ref_inputs:
        text += f" References of type `&{name}` identify the index without supplying its length."
    elif source := _index_source(fn, name):
        text += f" Bound by `{source}`."
    if reason := fn.single_dims.get(name):
        text += f"\n\nRequires a single index for {reason}."
    else:
        text += "\n\nAccepts one index or a group of indices."
    kept = [axis for axis in fn.in_dims + ["..."] if (name, axis) in fn.reductions]
    if kept:
        labels = ["broadcast indices" if a == "..." else f"`{a}`" for a in kept]
        text += f"\n\nReducing `{name}` keeps " + ", ".join(labels) + "."
        text += f" Their sizes must be independent of `{name}`."
    return text


def _index_source(fn, name):
    for param, (axes, ell, elem) in zip(fn.node.params, fn.param_shapes):
        if name in axes:
            return f"{param.name} : {Shape(axes, elem, has_ellipsis=ell).format()}"


def _index_text(analysis: Analysis, path: str, name: str, line: int, *, dependent_only=False, selected=()) -> str:
    binding = _extent_at(analysis, path, name, line)
    if binding is None or (dependent_only and not binding.parents and not binding.selection and not binding.inferred):
        return ""
    elem = binding.numeric_type or binding.index_domain or "int"
    parents = tuple(a for a in binding.parents if a not in selected)
    text = f"{name} : {Shape(parents, elem).format()}"
    size = analysis.domain_sizes_by_file.get(path, {}).get(name)
    if size is not None and binding.scope is None:
        text += f" = {size}"
    if binding.selection and binding.source:
        original = _extent_at(analysis, path, binding.source, line)
        args = []
        for item in binding.selection.items:
            if not original or not item.target or item.target.name not in original.parents:
                continue
            if isinstance(item.expr, (A.Name, A.Num)):
                value = item.expr.id if isinstance(item.expr, A.Name) else item.expr.text
                args.append(f"{item.target.name}={value}")
            else:
                return text
        if args:
            text += f" = {binding.source}[{', '.join(args)}]"
    return text


def _dependent_indices(analysis: Analysis, path: str, line: int, axes: Tuple[str, ...], elem: str, selected) -> str:
    target = _ix_target(elem)
    names = dict.fromkeys(axes + ((target,) if target else ()))
    return "".join(f"\n{info}" for name in names if (info := _index_text(analysis, path, name, line, dependent_only=True, selected=selected)))


def _slice_detail(analysis, path, lines, slot, axis):
    origin = analysis.slice_origins.get((path, axis))
    if not origin:
        return f"{slot} : int"
    site = origin.span
    source = axis[1:].split("@")[0]
    if isinstance(origin, A.LoopExpr):
        return f"{slot} : int   # starts at final {source} from scan on line {site.line}"
    selection = (f"{lines[site.line - 1][site.col:site.end_col]} (line {site.line})" if site.line == site.end_line
                 else f"line {site.line}")
    return f"{slot} : int   # {source} introduced by {selection}"


def _slice_hover(analysis, path, lines, line, col, shape=None):
    shape, bindings = call_shape(analysis, path, line, col, shape)
    return shape, "\n".join(_slice_detail(analysis, path, lines, slot, axis)
                            for slot, axis in bindings.items())


def hover(analysis: Analysis, path: str, text: str, line: int, col: int) -> str:
    """Markdown hover string at 0-based (line, col), or ''."""
    match = analysis.symbols.at(path, line, col)
    if not match:
        return ""
    (_, _, start_col, end_col), symbol = match
    prog = _program_for(analysis, path)
    lines = prog.lines
    lineno = line + 1
    name = lines[line][start_col:end_col]
    shape = symbol.use_shape or symbol.shape
    if symbol.kind == "field":
        owner_path, row, _, _ = symbol.definition
        doc = _docs_for(_program_for(analysis, owner_path), row + 1)
        info = _axes_domain_info(analysis, shape.axes, owner_path, path)
        details = _dependent_indices(analysis, path, lineno, shape.axes, shape.elem, ())
        body = f"```tensy\n{name} : {shape.format()}{details}\n```\nfield of `{symbol.owner}`"
        return "\n\n".join(filter(None, (body, info, doc)))

    hit = analysis.defs_by_file.get(path, {}).get(name)
    if hit and isinstance(hit[0], A.TypeDef) and hit[0].base:
        return f"```tensy\ntype {name} {hit[0].base}\n```\nNominal numeric type."
    read = prog.axis_reads.get((lineno, start_col)) if prog else None
    fn = analysis.funcs.get(symbol.owner)
    if fn and name in fn.pack_dims and symbol.kind in ("index parameter", "local", "implicit index"):
        if read and read[1]:
            return f"Current coordinates of `{name}`, one integer per index in tuple order."
        if start_col and lines[line][start_col - 1] == "|":
            return f"Lengths of `{name}`, one integer per index in tuple order."
        if name in fn.pack_sources:
            return (f"Computed index tuple `{name}`. One length per index in `{fn.pack_sources[name]}`, "
                    "in the same order.")
    if read and read[1]:
        axis = read[0]
        detail = f"\nCurrent index of `{axis}`." if axis != name else ""
        return f"```tensy\n{name} : int\n```{detail}"
    if symbol.use_shape and symbol.kind in ("index", "index parameter", "implicit index"):
        return f"```tensy\n{name} : {shape.format()}\n```"
    if symbol.kind == "index":
        header = _index_text(analysis, path, name, lineno)
        if not header:
            size = analysis.domain_sizes_by_file.get(path, {}).get(name)
            header = f"{name} = {size}" if size is not None else f"{name} : int"
        return f"```tensy\n{header}\n```"

    if symbol.kind == "implicit index":
        scope = f" in `{symbol.owner}`" if symbol.owner else ""
        return f"Implicit index `{name}`{scope}."
    if symbol.kind == "index parameter":
        return _index_hover(analysis.funcs[symbol.owner], name)

    if symbol.kind in ("local", "parameter") and shape:
        sh, roles = _slice_hover(analysis, path, lines, lineno, col, shape)
        doc = _docs_for(prog, symbol.definition[1] + 1) if symbol.kind == "local" else ""
        ax_info = _axes_domain_info(analysis, sh.axes, path)
        selected = set(symbol.shape.axes) - set(shape.axes) if symbol.shape else set()
        axes = sh.axes + tuple(dst for _, dst in sh.field_renames)
        details = "\n" + roles if roles else _dependent_indices(analysis, path, lineno, axes, sh.elem, selected)
        role = "local in" if symbol.kind == "local" else "parameter of"
        body = f"```tensy\n{name} : {sh.format()}{details}\n```\n{role} `{symbol.owner}`"
        if symbol.history:
            axis, carry = symbol.history
            body += f"\n\nSaves `{carry}` before each step of `{axis}`."
            if axis in selected:
                loop = next((l for l in analysis.symbols.loops_at(path, line) if l.axis_var == axis), None)
                if loop:
                    order = "last to first" if loop.reverse else "first to last"
                    body += f" This loop reads the saved values from {order}."
        if symbol.owner in analysis.funcs and (target := _ix_target(sh.elem)):
            source = _index_source(analysis.funcs[symbol.owner], target)
            if source:
                body += f"\n\n`&{target}` refers to index `{target}` of `{source}`."
        if symbol.contractions:
            body += "\n\nContracts " + ", ".join(f"`{a}`" for a in symbol.contractions)
        return "\n\n".join(filter(None, (body, ax_info, doc)))

    # Function
    if symbol.kind == "func" and name in analysis.funcs:
        finfo = analysis.funcs[name]
        fprog = _program_for(analysis, finfo.path)
        header = _func_header(finfo, fprog)
        singles = [a for a in finfo.in_dims if a in finfo.single_dims]
        if singles:
            header += "\n# Requires one index for " + ", ".join(singles)
        doc = _docs_for(fprog, finfo.node.span.line) if fprog else ""
        if fprog and finfo.result_names:
            header += "\n# Inferred result axes"
            for axis, name_out in finfo.result_names.items():
                header += "\n" + _slice_detail(analysis, finfo.path, fprog.lines, name_out, axis)
        _, roles = _slice_hover(analysis, path, lines, lineno, col)
        if roles:
            header += "\n# Inferred at this call\n" + roles
        return f"```tensy\n{header}\n```" + (f"\n\n{doc}" if doc else "")

    # First-class dim-bound function alias in current file (`upd = up{...}`)
    alias_hit = analysis.func_aliases.get(name)
    if alias_hit is not None and alias_hit.path == path:
        aprog = _program_for(analysis, alias_hit.path)
        src_line = split_comment(aprog.lines[alias_hit.node.span.line - 1])[0].strip() if aprog else name
        doc = _docs_for(aprog, alias_hit.node.span.line) if aprog else ""
        target_info = analysis.funcs.get(alias_hit.target_fn)
        target_sig = _func_header(target_info, _program_for(analysis, target_info.path)) if target_info else alias_hit.target_fn
        body = f"```tensy\n{src_line}\n```\nspecialization of `{target_sig}`"
        return body + (f"\n\n{doc}" if doc else "")

    # Struct type
    if name in analysis.types:
        tinfo = analysis.types[name]
        tprog = _program_for(analysis, tinfo.path)
        doc = _docs_for(tprog, tinfo.node.span.line) if tprog else ""
        return f"```tensy\n{_type_block(tinfo)}\n```" + (f"\n\n{doc}" if doc else "")

    # Global tensor / constant (file-scoped)
    file_globals = analysis.globals_by_file.get(path, {})
    if name in file_globals:
        sh = file_globals[name]
        ax_info = _axes_domain_info(analysis, sh.axes, path)
        if prog is not None:
            hit = analysis.defs_by_file.get(path, {}).get(name)
            if hit:
                stmt, _ = hit
                doc = _docs_for(prog, stmt.span.line)
                src_line = split_comment(prog.lines[stmt.span.line - 1])[0].strip()
                header = src_line if isinstance(stmt, A.AssignStmt) and isinstance(stmt.value, A.Num) else f"{name} : {sh.format()}"
                body = f"```tensy\n{header}\n```"
                if ax_info and not (isinstance(stmt, A.AssignStmt) and isinstance(stmt.value, A.Num)):
                    body += f"\n\n{ax_info}"
                return body + (f"\n\n{doc}" if doc else "")
        body = f"```tensy\n{name} : {sh.format()}\n```"
        return body + (f"\n\n{ax_info}" if ax_info else "")

    # Cross-file dim-bound function alias fallback
    if alias_hit is not None:
        aprog = _program_for(analysis, alias_hit.path)
        src_line = split_comment(aprog.lines[alias_hit.node.span.line - 1])[0].strip() if aprog else name
        doc = _docs_for(aprog, alias_hit.node.span.line) if aprog else ""
        target_info = analysis.funcs.get(alias_hit.target_fn)
        target_sig = _func_header(target_info, _program_for(analysis, target_info.path)) if target_info else alias_hit.target_fn
        body = f"```tensy\n{src_line}\n```\nspecialization of `{target_sig}`"
        return body + (f"\n\n{doc}" if doc else "")

    return ""


def definition(analysis: Analysis, path: str, text: str, line: int, col: int) -> Optional[Tuple[str, int, int, int]]:
    match = analysis.symbols.at(path, line, col)
    return match[1].definition if match else None


def highlights(analysis: Analysis, path: str, text: str, line: int, col: int) -> List[Tuple[int, int, int]]:
    match = analysis.symbols.at(path, line, col)
    if not match:
        return []
    return [(row, start, end) for _, row, start, end in analysis.symbols.references(match[1], path=path)]


def document_symbols(analysis: Analysis, path: str) -> List[dict]:
    """LSP DocumentSymbol list for outline navigation."""
    prog = _program_for(analysis, path)
    if prog is None:
        return []
    out: List[dict] = []
    for stmt in prog.stmts:
        rng = _lsp_range(stmt.span)
        if isinstance(stmt, A.FuncDef):
            finfo = analysis.funcs.get(stmt.name)
            detail = ("-> " + finfo.return_shape.format()) if finfo and finfo.return_shape else ""
            out.append(dict(name=stmt.name, detail=detail, kind=12, range=rng, selectionRange=rng))
        elif isinstance(stmt, A.TypeDef):
            if stmt.base:
                out.append(dict(name=stmt.name, detail=stmt.base, kind=5, range=rng, selectionRange=rng))
                continue
            children = []
            for decl in stmt.fields:
                drng = _lsp_range(decl.span)
                for fname in decl.names:
                    children.append(dict(name=fname, kind=8, range=drng, selectionRange=drng))
            out.append(dict(name=stmt.name, kind=23, range=rng, selectionRange=rng, children=children))
        elif isinstance(stmt, A.AssignStmt) and isinstance(stmt.target, A.Name):
            out.append(dict(name=stmt.target.id, kind=14, range=rng, selectionRange=rng))
    return out


def _lsp_range(span: A.Span) -> dict:
    return dict(
        start=dict(line=max(0, span.line - 1), character=span.col),
        end=dict(line=max(0, span.end_line - 1), character=span.end_col),
    )
