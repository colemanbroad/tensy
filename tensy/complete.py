"""Context-aware autocompletion for Tensy LSP."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple

from . import ast as A
from .hover import _docs_for, _enclosing_typedef, _func_header, _program_for
from .infer import (
    BUILTIN_REDUCE_FNS,
    BUILTIN_SCALAR_FNS,
    PRIMITIVE_TYPES,
    Analysis,
    FuncInfo,
    Shape,
)
from .lexer import KEYWORDS, split_comment
from .semantic import call_shape

# LSP CompletionItemKind constants
KIND_FUNCTION = 3
KIND_FIELD = 5
KIND_VARIABLE = 6
KIND_KEYWORD = 14
KIND_ENUM_MEMBER = 20
KIND_CONSTANT = 21
KIND_STRUCT = 23
KIND_TYPE_PARAM = 25

CHAIN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_'\"]*(?:\.[A-Za-z_][A-Za-z0-9_'\"]*)*)$")
IDENT_PART_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_'\"]*)?$")


def _enclosing_func_for_completion(prog: A.Program, lines: List[str], line0: int) -> Optional[A.FuncDef]:
    """Find enclosing FuncDef even when cursor is on an incomplete line at the end of its body."""
    lineno = line0 + 1
    # Exact span match first
    for stmt in prog.stmts:
        if isinstance(stmt, A.FuncDef) and stmt.span.line <= lineno <= stmt.span.end_line:
            return stmt
    # Fallback: if current line is indented (or blank inside a function), pick the nearest preceding FuncDef
    # before any subsequent top-level statement.
    cur_line = lines[line0] if 0 <= line0 < len(lines) else ""
    if cur_line == "" or cur_line[0] in (" ", "\t"):
        candidate: Optional[A.FuncDef] = None
        for stmt in prog.stmts:
            if stmt.span.line > lineno:
                break
            if isinstance(stmt, A.FuncDef):
                candidate = stmt
            else:
                candidate = None
        return candidate
    return None


def _lookup_var_shape(
    analysis: Analysis,
    path: str,
    finfo: Optional[FuncInfo],
    name: str,
) -> Optional[Shape]:
    if finfo is not None and name in finfo.local_shapes:
        return finfo.local_shapes[name]
    file_globals = analysis.globals_by_file.get(path, {})
    if name in file_globals:
        return file_globals[name]
    file_domains = analysis.domains_by_file.get(path, {})
    if name in file_domains:
        return Shape((name,), "int")
    return None


def _resolve_chain_shape(
    analysis: Analysis,
    path: str,
    finfo: Optional[FuncInfo],
    chain: str,
) -> Optional[Shape]:
    """Resolve `w.core.enc` or `z.q` to its Shape."""
    parts = chain.split(".")
    sh = _lookup_var_shape(analysis, path, finfo, parts[0])
    if sh is None:
        return None
    for attr in parts[1:]:
        if sh.elem in analysis.types:
            tinfo = analysis.types[sh.elem]
            if attr not in tinfo.fields:
                return None
            fsh = tinfo.fields[attr].as_field(sh.field_renames, analysis.types)
            axes = tuple(dict.fromkeys(sh.axes + fsh.axes))
            sh = replace(fsh, axes=axes, has_ellipsis=sh.has_ellipsis or fsh.has_ellipsis)
        else:
            return None
    return sh


def _item(
    label: str,
    kind: int,
    detail: str = "",
    doc: str = "",
    sort: str = "5_",
) -> dict:
    entry: dict = dict(label=label, kind=kind, sortText=sort + label)
    if detail:
        entry["detail"] = detail
    if doc:
        entry["documentation"] = dict(kind="markdown", value=doc)
    return entry


def _matches(label: str, prefix: str) -> bool:
    return not prefix or label.startswith(prefix)


def _find_open_delimiter(prefix: str) -> Optional[Tuple[str, int]]:
    """Return (delim, index) of the innermost unclosed `[` or `{` in prefix, else None."""
    stack: List[Tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    for idx, ch in enumerate(prefix):
        if ch in ("(", "[", "{"):
            stack.append((ch, idx))
        elif ch in pairs:
            if stack and stack[-1][0] == pairs[ch]:
                stack.pop()
    for ch, idx in reversed(stack):
        if ch in ("[", "{"):
            return ch, idx
    return None


def _in_scope_axes(analysis: Analysis, path: str, finfo: Optional[FuncInfo]) -> List[Tuple[str, str]]:
    """Ordered (axis_name, detail) pairs: axes from enclosing function first, then file-declared dims."""
    out: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    file_domains = analysis.domains_by_file.get(path, {})

    if finfo is not None:
        for ax in finfo.in_dims:
            if ax not in seen:
                seen.add(ax)
                dom = file_domains.get(ax)
                out.append((ax, f"param index ({dom})" if dom else "param index"))
        for ax, expr in finfo.index_bindings.items():
            if ax not in seen:
                seen.add(ax)
                out.append((ax, analysis.expr_shapes[id(expr)].format()))
        for lsh in finfo.local_shapes.values():
            for _, ax in lsh.field_renames:
                if ax not in seen and ax in finfo.extent_axes:
                    seen.add(ax)
                    out.append((ax, Shape(finfo.extent_axes[ax], "int").format()))
            for ax in lsh.axes:
                if not ax.startswith("$") and ax not in seen:
                    seen.add(ax)
                    dom = file_domains.get(ax)
                    out.append((ax, f"index in scope ({dom})" if dom else "index in scope"))

    fsizes = analysis.domain_sizes_by_file.get(path, {})
    for ax, dom in file_domains.items():
        if ax not in seen:
            seen.add(ax)
            sz = fsizes.get(ax)
            if dom:
                extra = f" = {sz}" if sz is not None else ""
                out.append((ax, f"{ax} : {dom}{extra}"))
            elif sz is not None:
                out.append((ax, f"{ax} = {sz}"))
            else:
                out.append((ax, f"{ax} (index)"))
    return out


def _dot_completions(
    analysis: Analysis,
    path: str,
    finfo: Optional[FuncInfo],
    receiver: str,
    partial: str,
) -> List[dict]:
    sh = _resolve_chain_shape(analysis, path, finfo, receiver)
    if sh is None:
        return []
    items: List[dict] = []

    # Struct fields
    if sh.elem in analysis.types:
        tinfo = analysis.types[sh.elem]
        tprog = _program_for(analysis, tinfo.path)
        for decl in tinfo.node.fields:
            doc = _docs_for(tprog, decl.span.line) if tprog else ""
            for fname in decl.names:
                if not _matches(fname, partial):
                    continue
                fsh = tinfo.fields[fname].as_field(sh.field_renames, analysis.types)
                full_axes = tuple(dict.fromkeys(sh.axes + fsh.axes))
                detail = Shape(full_axes, fsh.elem, has_ellipsis=sh.has_ellipsis or fsh.has_ellipsis).format()
                items.append(_item(fname, KIND_FIELD, detail=detail, doc=doc, sort="0_"))

    return items


def _type_completions(analysis: Analysis, path: str, partial: str) -> List[dict]:
    items: List[dict] = []
    seen: Set[str] = set()
    for prim in sorted(PRIMITIVE_TYPES):
        if _matches(prim, partial):
            seen.add(prim)
            items.append(_item(prim, KIND_KEYWORD, detail="primitive type", sort="0_"))
    for name, (stmt, _) in analysis.defs_by_file.get(path, {}).items():
        if isinstance(stmt, A.TypeDef) and stmt.base and _matches(name, partial):
            seen.add(name)
            items.append(_item(name, KIND_STRUCT, detail=f"type {name} {stmt.base}", sort="1_"))
    for tname, tinfo in sorted(analysis.types.items()):
        if tname not in seen and _matches(tname, partial):
            seen.add(tname)
            tprog = _program_for(analysis, tinfo.path)
            doc = _docs_for(tprog, tinfo.node.span.line) if tprog else ""
            items.append(_item(tname, KIND_STRUCT, detail=f"type {tname}", doc=doc, sort="1_"))
    file_domains = analysis.domains_by_file.get(path, {})
    for dom in sorted(set(file_domains.values())):
        if dom and dom not in seen and _matches(dom, partial):
            seen.add(dom)
            items.append(_item(dom, KIND_STRUCT, detail="domain", sort="2_"))
    return items


def _axis_completions(
    analysis: Analysis,
    path: str,
    finfo: Optional[FuncInfo],
    receiver: Optional[str],
    partial: str,
    include_ellipsis: bool = False,
) -> List[dict]:
    items: List[dict] = []
    seen: Set[str] = set()

    if receiver:
        sh = _resolve_chain_shape(analysis, path, finfo, receiver)
        if sh is not None:
            for ax in sh.axes:
                if not ax.startswith("$") and ax not in seen and _matches(ax, partial):
                    seen.add(ax)
                    items.append(_item(ax, KIND_TYPE_PARAM, detail=f"index of {receiver} ({sh.format()})", sort="0_"))

    for ax, detail in _in_scope_axes(analysis, path, finfo):
        if ax not in seen and _matches(ax, partial):
            seen.add(ax)
            items.append(_item(ax, KIND_TYPE_PARAM, detail=detail, sort="1_"))

    if include_ellipsis and _matches("...", partial):
        items.append(_item("...", KIND_KEYWORD, detail="opt-in broadcast over extra indices", sort="2_"))
    return items


def completions(analysis: Analysis, path: str, text: str, line: int, col: int) -> List[dict]:
    """Return LSP CompletionItem list at 0-based (line, col)."""
    lines = text.splitlines()
    if line < 0 or line >= len(lines):
        return []
    raw_line = lines[line]
    code_only, _ = split_comment(raw_line)
    # Don't complete inside comments
    if col > len(code_only):
        return []
    prefix = code_only[:col]

    prog = _program_for(analysis, path)
    fn = _enclosing_func_for_completion(prog, lines, line) if prog is not None else None
    finfo = analysis.funcs.get(fn.name) if fn is not None else None
    if finfo:
        finfo = replace(finfo, local_shapes=analysis.symbols.local_shapes(path, line, finfo))

    # Extract trailing partial identifier right before cursor
    m_part = IDENT_PART_RE.search(prefix)
    partial = m_part.group(1) or "" if m_part else ""
    before_part = prefix[: len(prefix) - len(partial)]

    # 1. Dot completion: `expr.` or `expr.par`
    if before_part.rstrip().endswith("&"):
        return _axis_completions(analysis, path, finfo, None, partial)
    if before_part.endswith("."):
        m_chain = CHAIN_RE.search(before_part[:-1])
        if m_chain:
            return _dot_completions(analysis, path, finfo, m_chain.group(1), partial)

    # 2. Contraction completion: `expr *par` (whitespace before `*`, no space after `*`)
    m_contract = re.search(r"([A-Za-z_][A-Za-z0-9_'\"]*(?:\.[A-Za-z_][A-Za-z0-9_'\"]*)*)\s+\*$", before_part)
    if m_contract:
        return _axis_completions(analysis, path, finfo, m_contract.group(1), partial)

    # 3. Inside unclosed `[...]` or `{...}`
    delim = _find_open_delimiter(before_part)
    if delim is not None:
        ch, idx = delim
        before_delim = before_part[:idx]
        # Multi-axis contraction `expr *{...`
        m_mcontract = re.search(r"([A-Za-z_][A-Za-z0-9_'\"]*(?:\.[A-Za-z_][A-Za-z0-9_'\"]*)*)\s+\*$", before_delim)
        if ch == "{" and m_mcontract:
            return _axis_completions(analysis, path, finfo, m_mcontract.group(1), partial)

        # Check what precedes `[` or `{`
        m_recv = CHAIN_RE.search(before_delim)
        receiver = m_recv.group(1) if m_recv else None
        is_type_shape = bool(re.search(r"(?::|->|→)\s*$", before_delim))
        if ch == "[" and "=" not in before_part[idx:]:
            # In a type shape `[...]`, parameter pattern, or tensor indexing `x[...]`
            is_param_or_type = is_type_shape or (fn is not None and line + 1 == fn.span.line)
            return _axis_completions(
                analysis,
                path,
                finfo,
                None if is_param_or_type else receiver,
                partial,
                include_ellipsis=is_param_or_type,
            )
        if ch == "{":
            # Distinguish tensor `x{...}` from function/reduction `fn{...}`
            if receiver and receiver not in analysis.funcs and receiver not in analysis.func_aliases and receiver not in BUILTIN_REDUCE_FNS and receiver not in ("grad", "value_and_grad"):
                return _axis_completions(analysis, path, finfo, receiver, partial)
            # `grad{...}` completes parameter names of the next function or general dims
            return _axis_completions(analysis, path, finfo, None, partial)

    # 4. Type position: after `:` or `-> [...]`
    if re.search(r"(?::\s*(?:\[[^\]]*\])?|(?:->|→)\s*(?:\[[^\]]*\])?)$", before_part):
        items = _type_completions(analysis, path, partial)
        return items

    # 5. General expression / statement completion
    items: List[dict] = []
    seen: Set[str] = set()

    # 5a. Local variables & parameters of enclosing function
    if finfo is not None:
        param_names = {p.name for p in finfo.node.params}
        for lname, lsh in finfo.local_shapes.items():
            if _matches(lname, partial):
                seen.add(lname)
                shape, _ = call_shape(analysis, path, line + 1, col, lsh)
                detail = shape.format() + (" (param)" if lname in param_names else "")
                items.append(_item(lname, KIND_VARIABLE, detail=detail, sort="0_"))

        for axis, detail in _in_scope_axes(analysis, path, finfo):
            if axis not in seen and axis not in analysis.domains_by_file.get(path, {}) and _matches(axis, partial):
                seen.add(axis)
                items.append(_item(axis, KIND_TYPE_PARAM, detail=detail, sort="0_"))

    # 5b. Functions & first-class dim-bound aliases
    for fname, info in sorted(analysis.funcs.items()):
        if fname not in seen and _matches(fname, partial):
            seen.add(fname)
            fprog = _program_for(analysis, info.path)
            sig = _func_header(info, fprog)
            doc = _docs_for(fprog, info.node.span.line) if fprog else ""
            items.append(_item(fname, KIND_FUNCTION, detail=sig, doc=doc, sort="1_"))
    for aname, alias in sorted(analysis.func_aliases.items()):
        if aname not in seen and _matches(aname, partial):
            seen.add(aname)
            aprog = _program_for(analysis, alias.path)
            src_line = split_comment(aprog.lines[alias.node.span.line - 1])[0].strip() if aprog else aname
            items.append(_item(aname, KIND_FUNCTION, detail=src_line, sort="1_"))

    # 5c. File-scoped globals & constants
    for gname, gsh in sorted(analysis.globals_by_file.get(path, {}).items()):
        if gname not in seen and _matches(gname, partial):
            seen.add(gname)
            items.append(_item(gname, KIND_CONSTANT, detail=gsh.format(), sort="2_"))

    # 5d. File-declared dims / indices
    fsizes = analysis.domain_sizes_by_file.get(path, {})
    for ax, dom in sorted(analysis.domains_by_file.get(path, {}).items()):
        if ax not in seen and _matches(ax, partial):
            seen.add(ax)
            if dom:
                detail = f"{ax} : {dom}"
            else:
                sz = fsizes.get(ax)
                detail = f"{ax} = {sz}" if sz is not None else f"{ax} (index)"
            items.append(_item(ax, KIND_TYPE_PARAM, detail=detail, sort="3_"))

    # 5e. Struct types
    for tname in sorted(analysis.types.keys()):
        if tname not in seen and _matches(tname, partial):
            seen.add(tname)
            items.append(_item(tname, KIND_STRUCT, detail=f"type {tname}", sort="4_"))

    # 5f. Builtins & keywords
    for bname in sorted(BUILTIN_SCALAR_FNS | BUILTIN_REDUCE_FNS | {"grad", "value_and_grad", "ravel"}):
        if bname not in seen and _matches(bname, partial):
            seen.add(bname)
            items.append(_item(bname, KIND_FUNCTION, detail="builtin", sort="5_"))
    for kw in sorted(KEYWORDS.keys()):
        if kw not in seen and _matches(kw, partial):
            seen.add(kw)
            items.append(_item(kw, KIND_KEYWORD, detail="keyword", sort="6_"))

    return items
