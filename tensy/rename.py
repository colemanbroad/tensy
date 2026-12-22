"""Scope-aware symbol rename (`prepareRename` and `rename`) for Tensy LSP."""

from __future__ import annotations

import re
from .infer import (
    BUILTIN_REDUCE_FNS,
    BUILTIN_SCALAR_FNS,
    PRIMITIVE_TYPES,
    Analysis,
)
from .lexer import KEYWORDS
from .semantic import extent_at

NON_RENAMEABLE = set(KEYWORDS.keys()) | PRIMITIVE_TYPES | BUILTIN_SCALAR_FNS | BUILTIN_REDUCE_FNS | {"grad", "value_and_grad", "ravel", "inf", "pi", "true", "false"}
VALID_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*['\"]*$")


def _renameable(analysis, path, line, col):
    match = analysis.symbols.at(path, line, col)
    if match:
        (_, _, start, end), symbol = match
        # The definition of an inferred index is a gather, with no name to edit.
        if symbol.kind == "index" and (binding := extent_at(analysis, path, symbol.name, line + 1)) and binding.inferred:
            return None
        if symbol.name not in NON_RENAMEABLE and symbol.name == next(
                p.lines[line][start:end] for p in analysis.programs if p.path == path):
            return match


def prepare_rename(analysis: Analysis, path: str, text: str, line: int, col: int):
    match = _renameable(analysis, path, line, col)
    if not match:
        return None
    (_, _, start, end), symbol = match
    return dict(range=dict(start=dict(line=line, character=start),
                           end=dict(line=line, character=end)), placeholder=symbol.name)


def rename_symbol(analysis: Analysis, path: str, text: str, line: int, col: int, new_name: str):
    if not VALID_IDENT_RE.fullmatch(new_name) or new_name in NON_RENAMEABLE:
        return None, f"invalid identifier {new_name!r}"
    match = _renameable(analysis, path, line, col)
    if not match:
        return None, "symbol at cursor cannot be renamed"
    symbol = match[1]
    edits = {}
    files = {p.path: p for p in analysis.programs}
    for file, row, start, end in analysis.symbols.references(symbol):
        # A coordinate alias may navigate to this axis but has its own spelling.
        if files[file].lines[row][start:end] == symbol.name:
            edits.setdefault(file, []).append((row, start, end))
    return edits, None
