"""CLI entry point for Tensy: `parse`, `check`, `shapes`, and `lsp`."""

from __future__ import annotations

import argparse
import sys
from typing import List, Tuple

from .ad import ADError, differentiate_function, expand_grads
from .infer import analyze
from .lsp import serve
from .parser import parse
from .tojax import CompileError, JaxCompiler


def _load_files(paths: List[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            out.append((p, fh.read()))
    return out


def cmd_parse(paths: List[str]) -> int:
    exit_code = 0
    for path, src in _load_files(paths):
        prog, errs = parse(src, path)
        if errs:
            exit_code = 1
            for e in errs:
                print(f"{path}:{e.line}:{e.col}: error: {e.message}", file=sys.stderr)
        else:
            print(f"{path}: OK ({len(prog.stmts)} statements)")
    return exit_code


def cmd_check(paths: List[str]) -> int:
    analysis = analyze(_load_files(paths))
    for d in analysis.diags:
        print(f"{d.path}:{d.line}:{d.col}: {d.severity}: {d.message}", file=sys.stderr)
    return 1 if any(d.severity == "error" for d in analysis.diags) else 0


def cmd_shapes(paths: List[str]) -> int:
    analysis = analyze(_load_files(paths))
    for d in analysis.diags:
        print(f"{d.path}:{d.line}:{d.col}: {d.severity}: {d.message}", file=sys.stderr)
    for prog in analysis.programs:
        print(f"=== {prog.path} ===")
        for stmt in prog.stmts:
            if hasattr(stmt, "name") and stmt.name in analysis.funcs:
                info = analysis.funcs[stmt.name]
                ret = info.return_shape.format() if info.return_shape else "?"
                print(f"  fn {info.node.name} -> {ret}")
                for lname, lsh in info.local_shapes.items():
                    if any(p.name == lname for p in info.node.params):
                        continue
                    print(f"      {lname} : {lsh.format()}")
    return 1 if any(d.severity == "error" for d in analysis.diags) else 0


def cmd_jax(paths: List[str], out_path: str | None) -> int:
    analysis = analyze(_load_files(paths))
    for d in analysis.diags:
        print(f"{d.path}:{d.line}:{d.col}: {d.severity}: {d.message}", file=sys.stderr)
    if any(d.severity == "error" for d in analysis.diags):
        return 1
    try:
        code = JaxCompiler(analysis).compile()
    except CompileError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(code)
    else:
        sys.stdout.write(code)
    return 0


def cmd_ad(paths: List[str], fn_name: str | None, wrt: str | None, mode: str, expand: bool) -> int:
    try:
        loaded = _load_files(paths)
        if expand:
            out_files = expand_grads(loaded)
            for idx, (path, src) in enumerate(out_files):
                if len(out_files) > 1:
                    if idx > 0:
                        sys.stdout.write("\n")
                    sys.stdout.write(f"# ==== {path} ====\n")
                sys.stdout.write(src)
            return 0
        if not fn_name or not wrt:
            print("error: specify --fn NAME --wrt PARAM, or pass --expand", file=sys.stderr)
            return 2
        src = differentiate_function(loaded, fn_name, wrt, mode=mode)
    except ADError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    sys.stdout.write(src)
    return 0


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(prog="tensy", description="Tensy parser, shape checker, and LSP")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse", help="parse .tensy files")
    p_parse.add_argument("files", nargs="+")

    p_check = sub.add_parser("check", help="parse and type/shape-check .tensy files")
    p_check.add_argument("files", nargs="+")

    p_shapes = sub.add_parser("shapes", help="print inferred shapes of functions and locals")
    p_shapes.add_argument("files", nargs="+")

    p_jax = sub.add_parser("jax", help="compile .tensy files to a JAX Python module")
    p_jax.add_argument("files", nargs="+")
    p_jax.add_argument("-o", "--out", default=None, help="output .py file (default: stdout)")

    p_ad = sub.add_parser("ad", help="source-to-source reverse-mode AD (Tensy -> Tensy)")
    p_ad.add_argument("files", nargs="+")
    p_ad.add_argument("--fn", default=None, help="function name to differentiate")
    p_ad.add_argument("--wrt", default=None, help="parameter name to differentiate w.r.t.")
    p_ad.add_argument("--mode", choices=("auto", "grad", "value_and_grad", "vjp"), default="auto")
    p_ad.add_argument("--expand", action="store_true", help="desugar grad and value_and_grad calls in files")

    sub.add_parser("lsp", help="run stdio Language Server Protocol server")

    ns = ap.parse_args(argv)
    if ns.cmd == "parse":
        return cmd_parse(ns.files)
    if ns.cmd == "check":
        return cmd_check(ns.files)
    if ns.cmd == "shapes":
        return cmd_shapes(ns.files)
    if ns.cmd == "jax":
        return cmd_jax(ns.files, ns.out)
    if ns.cmd == "ad":
        return cmd_ad(ns.files, ns.fn, ns.wrt, ns.mode, ns.expand)
    if ns.cmd == "lsp":
        return serve()
    return 2
