"""AST-accurate Lines-of-Code & Gradient-LoC counter for Tensy benchmark models.

Usage:
    python3 bench/loc.py
    just loc
"""

from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
BENCH_REF = os.path.join(ROOT, "bench", "ref")
if os.path.isdir(BENCH_REF):
    sys.path.insert(0, BENCH_REF)

from tensy import ast as A  # noqa: E402
from tensy.parser import parse  # noqa: E402

try:
    import count as ref_count  # noqa: E402
except ImportError:
    ref_count = None


# Curated benchmark model list (canonical unified Tensy files in examples/)
MODELS = [
    ("gpt2",       "examples/gpt2.tensy",       "bench/ref/gpt2_numpy.py",       "bench/ref/gpt2_torch.py"),
    ("unet",       "examples/unet.tensy",       "bench/ref/unet_numpy.py",       "bench/ref/unet_torch.py"),
    ("unetr",      "examples/unetr.tensy",      "bench/ref/unetr_numpy.py",      "bench/ref/unetr_torch.py"),
    ("vit3d",      "examples/vit3d.tensy",      None,                            None),
    ("moe",        "examples/moe.tensy",        None,                            None),
    ("jem",        "examples/jem.tensy",        None,                            None),
    ("jem2",       "examples/jem2.tensy",       None,                            None),
    ("vae",        "examples/vae.tensy",        "bench/ref/vae_numpy.py",        None),
    ("diffusion",  "examples/diffusion.tensy",  "bench/ref/diffusion_numpy.py",  None),
    ("gmm",        "examples/gmm.tensy",        "bench/ref/gmm_numpy.py",        None),
    ("graph",      "examples/graph.tensy",      "bench/ref/graph_numpy.py",      None),
    ("components", "examples/components.tensy", "bench/ref/components_numpy.py", None),
    ("dqn",        "examples/dqn.tensy",        "bench/ref/dqn_numpy.py",        None),
    ("lsd",        "examples/lsd.tensy",        None,                            None),
]

# Parameterized models for gradient-w.r.t.-params LoC measurement (using Go src->src AD)
GRAD_TARGETS = [
    ("gpt2",       ["examples/gpt2.tensy"],                                        "gptloss",      "p", "bench/ref/gpt2_numpy.py"),
    ("unet",       ["examples/unet.tensy"],                                        "unet",         "w", None),
    ("unetr",      ["examples/unetr.tensy"],                                       "unetr",        "w", None),
    ("vit3d",      ["examples/vit3d.tensy"],                                       "trunk",        "p", None),
    ("moe",        ["examples/moe.tensy"],                                         "moe_capacity", "p", None),
    ("jem",        ["examples/vit3d.tensy", "examples/jem.tensy"],                 "jem",          "w", None),
    ("jem2",       ["examples/vit3d.tensy", "examples/jem.tensy", "examples/jem2.tensy"], "jem2",  "w", None),
    ("vae",        ["examples/vae.tensy"],                                         "vaeloss",      "w", "bench/ref/vae_numpy.py"),
    ("diffusion",  ["examples/diffusion.tensy"],                                   "dloss",        "w", "bench/ref/diffusion_numpy.py"),
    ("graph/gcn",  ["examples/graph.tensy"],                                       "gcn",          "w", None),
    ("graph/egnn", ["examples/graph.tensy"],                                       "egnnh",        "w", None),
    ("dqn",        ["examples/dqn.tensy"],                                         "tdloss",       "w", "bench/ref/dqn_numpy.py"),
]


def strip_comment(line: str) -> str:
    return line.split("#", 1)[0].rstrip()


def count_tensy_src(src: str, path: str = "<mem>") -> dict:
    """Classify every non-blank, non-comment code line via the Tensy AST."""
    prog, errs = parse(src, path)
    if errs:
        raise ValueError(f"parse errors in {path}: {errs}")
    raw_lines = src.splitlines()
    code_lines = {}
    for idx, ln in enumerate(raw_lines, 1):
        c = strip_comment(ln)
        if c.strip():
            code_lines[idx] = c

    kinds: dict[int, str] = {}

    def mark(start: int, end: int, kind: str) -> None:
        for ln in range(start, end + 1):
            if ln in code_lines and ln not in kinds:
                kinds[ln] = kind

    for st in prog.stmts:
        s, e = st.span.line, st.span.end_line
        if isinstance(st, A.DomainDecl):
            mark(s, e, "axes")
        elif isinstance(st, A.TypeDef):
            mark(s, e, "types")
        elif isinstance(st, A.AssignStmt):
            if isinstance(st.target, A.SizeExpr):
                mark(s, e, "domains")
            else:
                # Top-level scalar constants (lr = 3e-4) or dim-bound aliases (upd = up{...})
                mark(s, e, "consts")
        elif isinstance(st, A.FuncDef):
            if st.body and st.body[0].span.line == s:
                # Single-line function `f(x) = expr`: counts as 1 fn_body line (work)
                mark(s, e, "fn_body")
            else:
                body_start = st.body[0].span.line if st.body else e + 1
                mark(s, body_start - 1, "fn_header")
                mark(body_start, e, "fn_body")
        else:
            mark(s, e, "fn_body")

    # Any unmapped code line falls back cleanly
    for ln in code_lines:
        kinds.setdefault(ln, "consts")

    buckets = {k: 0 for k in ("axes", "domains", "types", "consts", "fn_header", "fn_body")}
    chars = 0
    for ln, txt in code_lines.items():
        buckets[kinds[ln]] += 1
        chars += len("".join(txt.split()))
    total = len(code_lines)
    assert sum(buckets.values()) == total
    return {
        "total": total,
        "chars": chars,
        "n_funcs": sum(1 for st in prog.stmts if isinstance(st, A.FuncDef)),
        **buckets,
    }


def count_py_ref(rel_path: str | None) -> dict | None:
    if not rel_path or ref_count is None:
        return None
    full = os.path.join(ROOT, rel_path)
    if not os.path.exists(full):
        return None
    ps = ref_count.parts(full)
    all_items = [x for v in ps.values() for x in v]
    tot_n, _, tot_c = ref_count.size(all_items)
    work_n, _, work_c = ref_count.by_kind(all_items)["work"]
    bwd_items = ps.get("backward", [])
    bwd_n = ref_count.size(bwd_items)[0] if bwd_items else 0
    bwd_w = ref_count.by_kind(bwd_items)["work"][0] if bwd_items else 0
    return {"total": tot_n, "work": work_n, "chars": tot_c, "bwd_total": bwd_n, "bwd_work": bwd_w}


def run_go_ad(rel_paths: list[str], fn: str, wrt: str) -> str:
    cmd = [
        "go", "run", "./cmd/tensy", "ad",
        "--fn", fn, "--wrt", wrt,
        "../examples/stdlib.tensy",
        *["../" + p for p in rel_paths],
    ]
    res = subprocess.run(cmd, cwd=os.path.join(ROOT, "go"), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or res.stdout.strip())
    return res.stdout


def main() -> None:
    print("## 1. Model Lines of Code (AST breakdown, non-blank non-comment lines)\n")
    hdr = (
        f"{'Model':<12} | {'Total':>5} | {'Idx':>4} | {'Dom':>3} | {'Types':>5} | "
        f"{'Const':>5} | {'FnHdr':>5} | {'FnBody':>6} | {'Chars':>6} | "
        f"{'NumPy (tot/wrk)':>15} | {'Torch (tot/wrk)':>15}"
    )
    print(hdr)
    print("-" * len(hdr))

    totals = {k: 0 for k in ("total", "axes", "domains", "types", "consts", "fn_header", "fn_body", "chars")}
    for name, rel, np_rel, th_rel in MODELS:
        src = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        c = count_tensy_src(src, rel)
        for k in totals:
            totals[k] += c[k]
        np_c = count_py_ref(np_rel)
        th_c = count_py_ref(th_rel)
        np_s = f"{np_c['total']:>3} / {np_c['work']:<3}" if np_c else "      -"
        th_s = f"{th_c['total']:>3} / {th_c['work']:<3}" if th_c else "      -"
        print(
            f"{name:<12} | {c['total']:>5} | {c['axes']:>4} | {c['domains']:>3} | {c['types']:>5} | "
            f"{c['consts']:>5} | {c['fn_header']:>5} | {c['fn_body']:>6} | {c['chars']:>6} | "
            f"{np_s:>15} | {th_s:>15}"
        )
    print("-" * len(hdr))
    print(
        f"{f'ALL ({len(MODELS)})':<12} | {totals['total']:>5} | {totals['axes']:>4} | {totals['domains']:>3} | {totals['types']:>5} | "
        f"{totals['consts']:>5} | {totals['fn_header']:>5} | {totals['fn_body']:>6} | {totals['chars']:>6} |"
    )
    std = count_tensy_src(open(os.path.join(ROOT, "examples/stdlib.tensy"), encoding="utf-8").read(), "stdlib.tensy")
    print(
        f"{'stdlib (ref)':<12} | {std['total']:>5} | {std['axes']:>4} | {std['domains']:>3} | {std['types']:>5} | "
        f"{std['consts']:>5} | {std['fn_header']:>5} | {std['fn_body']:>6} | {std['chars']:>6} |"
    )

    print("\n## 2. Gradients w.r.t. Parameters (User LoC vs Generated Go Source-to-Source AD LoC)\n")
    ghdr = (
        f"{'Model':<12} | {'Fn (wrt)':<18} | {'User':>4} | "
        f"{'AD Total':>8} | {'AD Hdr':>6} | {'AD Body':>7} | {'AD Fns':>6} | {'NumPy bwd (tot/wrk)':>19}"
    )
    print(ghdr)
    print("-" * len(ghdr))
    for name, rels, fn, wrt, np_rel in GRAD_TARGETS:
        np_c = count_py_ref(np_rel)
        np_bwd = f"{np_c['bwd_total']:>3} / {np_c['bwd_work']:<3}" if (np_c and np_c["bwd_total"] > 0) else "        -"
        try:
            ad_src = run_go_ad(rels, fn, wrt)
            ac = count_tensy_src(ad_src, f"{name}_ad.tensy")
            print(
                f"{name:<12} | {f'{fn} ({wrt})':<18} | {'1':>4} | "
                f"{ac['total']:>8} | {ac['fn_header']:>6} | {ac['fn_body']:>7} | {ac['n_funcs']:>6} | {np_bwd:>19}"
            )
        except Exception as exc:
            print(f"{name:<12} | {f'{fn} ({wrt})':<18} | {'1':>4} |  ERROR: {exc}")


if __name__ == "__main__":
    main()
