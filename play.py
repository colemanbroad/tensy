# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["jax==0.12.1"]
# ///
"""Run the function in play.tensy on a 3–4–5 triangle with uv run play.py."""

from pathlib import Path

import jax.numpy as jnp

from tensy.tojax import CompileError, load_files


def main():
    source = Path(__file__).with_suffix(".tensy")
    try:
        functions = load_files([str(source)])
    except CompileError as exc:
        raise SystemExit(str(exc)) from None

    points = jnp.array([[0., 0.], [3., 0.], [0., 4.]])
    print(source.read_text(encoding="utf-8").strip())
    print("\nx =", points, sep="\n")
    if "distances" not in functions:
        raise SystemExit("Define distances(x[i d]) in play.tensy or change the function called by play.py.")
    print("\ndistances(x) =", functions["distances"](points), sep="\n")


if __name__ == "__main__":
    main()
