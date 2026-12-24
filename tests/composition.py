"""Check generated Tensy programs and equivalent rewrites against logical cells."""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from tensy.infer import analyze
from tensy.tojax import JaxCompiler
from .programs import Stamp, generate, inputs, matrix, reference, render


class Failure(AssertionError):
    def __init__(self, phase, source, error):
        self.signature = (phase, type(error))
        self.source = source
        super().__init__(f"{phase} ({type(error).__name__})\n{error}")


@contextmanager
def checking(phase, source):
    try:
        yield
    except Exception as exc:
        raise Failure(phase, source, exc) from exc


def frontend(program, path, cli, form, vector_stamp=None):
    reason = {"parent": "requires parent 'v'", "merge": "would merge independent indices"}.get(form)
    src, shapes, reads = render(program, expanded=form == "expanded", fault=form if reason else None,
                                vector_stamp=vector_stamp if form == "vectors" else None)
    with checking(f"{form} Python check", src):
        analysis = analyze([(str(path), src)])
        errors = [d.message for d in analysis.diags if d.severity == "error"]
        if reason and not any(reason in e for e in errors):
            raise AssertionError((reason, errors))
        if not reason and errors:
            raise AssertionError(errors)
    if cli:
        path.write_text(src)
        with checking(f"{form} Go check", src):
            go = subprocess.run([cli, "shapes", path], capture_output=True, text=True)
            if go.returncode != int(bool(reason)) or (reason and reason not in go.stderr):
                raise AssertionError((reason, go.stderr))
            if not reason:
                trial = next(line for line in go.stdout.splitlines() if line.startswith("trial("))
                if not trial.endswith(f" -> [v]{program.elem}"):
                    raise AssertionError(trial)
    if reason:
        return
    with checking(f"{form} inference", src):
        fn = analysis.funcs["trial"]
        for name, (axes, elem) in shapes.items():
            shape = fn.local_shapes[name]
            if set(shape.axes) != axes or shape.elem != elem:
                raise AssertionError((name, shape, axes, elem))
        if fn.return_shape.axes != ("v",) or fn.return_shape.elem != program.elem:
            raise AssertionError(fn.return_shape)
    with checking(f"{form} editor", src):
        for row, length in reads:
            col = src.splitlines()[row].rindex(length)
            _, symbol = analysis.symbols.at(str(path), row, col)
            if symbol.definition[:2] != (str(path), row - 1) or symbol.shape.format() != "int":
                raise AssertionError(symbol)
    return src, analysis, len(reads)


def run_jax(program, analysis, x):
    ns = JaxCompiler(analysis).load()
    sizes = inputs(program)
    if program.layout == "diamond":
        lengths = {a: list(sizes[a].values()) if a in program.parents else sizes[a] for a in "vefg"}
        result = ns["trial"](x, _layout=ns["pack_trial"](lengths, "vefg"))
    elif program.parents:
        result = ns["trial"](x, _rows=ns["pack_rows"](list(sizes["e"].values())))
    else:
        result = ns["trial"](x)
    return [result["a"], result["b"]] if isinstance(result, dict) else [result]


def run_go(program, cli, path, x):
    import jax

    dims = ",".join(f"{a}={n}" for a, n in inputs(program).items())
    go = subprocess.run([cli, "hlo", "--fn", "trial", "--dims", dims, path], capture_output=True)
    if go.returncode:
        raise AssertionError(go.stderr.decode())
    device = jax.devices("cpu")[0]
    executable = device.client.compile_and_load(go.stdout, [device])
    return executable.execute([jax.device_put(x, device)])


def expand(program):
    return replace(program, layout="dense") if program.layout == "uniform" else program


def check(program, cli=None, path=Path("case.tensy"), *, vector_stamp=None):
    counts = Counter()
    x, expected = reference(program)
    forms = ["original", "expanded"]
    if vector_stamp and any(isinstance(s, Stamp) and s.ordered for s in program.steps):
        forms.insert(1, "vectors")
    for form in forms:
        expanded = form == "expanded"
        variant = expand(program) if expanded else program
        if expanded and program.layout == "uniform":
            x = x.reshape(3, 2, *x.shape[1:])
        src, analysis, reads = frontend(variant, path, cli, form, vector_stamp)
        if form == "vectors":
            counts["vector rewrites"] += 1
        counts["valid programs"] += 1
        counts["returned lengths resolved in editor"] += reads
        backend = "JAX packed" if variant.parents else "JAX dense"
        with checking(f"{form} {backend} execution", src):
            actual = run_jax(variant, analysis, x)
        with checking(f"{form} {backend} values", src):
            np.testing.assert_allclose(actual, expected, rtol=1e-6)
        counts[backend + " matched"] += 1
        if cli and not variant.parents:
            with checking(f"{form} Go dense execution", src):
                actual = run_go(variant, cli, path, x)
            with checking(f"{form} Go dense values", src):
                np.testing.assert_allclose(actual, expected, rtol=1e-6)
            counts["Go dense matched"] += 1
    if program.parents:
        frontend(program, path, cli, "parent")
        counts["missing parent rejected"] += 1
    if any(isinstance(s, Stamp) and s.rename and len(s.axes) > 1 for s in program.steps):
        frontend(program, path, cli, "merge")
        counts["merged indices rejected"] += 1
    return counts


def shrink(program, failure, run):
    """Keep only changes that reproduce the same check and error class."""
    while True:
        for candidate in program.smaller():
            try:
                run(candidate)
            except Failure as exc:
                if exc.signature == failure.signature:
                    program, failure = candidate, exc
                    break
        else:
            return failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random", type=int, metavar="N", help="run N consecutive seeds instead of the matrix")
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--depth", type=int, default=6, help="maximum generated steps")
    parser.add_argument("--show", action="store_true", help="print both forms for the seed and exit")
    args = parser.parse_args()
    if args.depth < 1 or (args.random is not None and args.random < 1):
        parser.error("depth and count must be positive")
    if args.show:
        program = generate(args.seed, args.depth)
        print(render(program)[0])
        print(render(expand(program), expanded=True)[0])
        return

    cases = enumerate(matrix()) if args.random is None else (
        (i, generate(i, args.depth)) for i in range(args.seed, args.seed + args.random)
    )
    counts = Counter()
    with TemporaryDirectory() as tmp:
        cli, path = Path(tmp) / "tensy", Path(tmp) / "case.tensy"
        subprocess.run(["go", "build", "-o", cli, "./cmd/tensy"], cwd="go", check=True)

        def run(program):
            return check(program, cli, path)

        for i, program in cases:
            try:
                counts.update(run(program))
            except Failure as exc:
                case = f"matrix case {i}" if args.random is None else f"--random 1 --seed {i} --depth {args.depth}"
                minimal = shrink(program, exc, run)
                raise SystemExit(f"{case}\n{minimal.source}\n{minimal}") from None
    for label, count in counts.items():
        print(f"{count:4}  {label}")


if __name__ == "__main__":
    main()
