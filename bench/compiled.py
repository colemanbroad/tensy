"""Compile Tensy functions with the Go compiler and run them on JAX's CPU runtime."""

import functools
import json
from pathlib import Path
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CPU = jax.devices("cpu")[0]
TYPES = dict(f32=jnp.float32, f64=jnp.float64, i64=jnp.int64, i1=jnp.bool_)
jax.config.update("jax_enable_x64", True)

## Name the arrays of nested dicts, as in w.inc.wa.
def leaves(tree, path=""):
    if not isinstance(tree, dict):
        return {path: tree}
    return {k: x for name, sub in tree.items() for k, x in leaves(sub, f"{path}.{name}" if path else name).items()}

## Build the Go tool once per run.
@functools.cache
def tool():
    path = Path(tempfile.mkdtemp()) / "tensy"
    subprocess.run(["go", "build", "-o", path, "./cmd/tensy"], cwd=ROOT / "go", check=True)
    return path

## Run the Go tool and return what it prints.
def tensy(*args):
    out = subprocess.run([tool(), *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout

class Function:
    """A function in examples/, compiled once for each set of input shapes. Takes a dict of inputs and returns a dict of outputs."""

    def __init__(self, files, name, *flags):
        self.flags = ["--fn", name, *flags, *(ROOT / f"examples/{f}.tensy" for f in files.split())]
        self.programs = {}

    ## Flags for the Go tool that also fix the shapes of the inputs.
    def shaped(self, args):
        return ["--shapes", ",".join(f"{k}={'x'.join(map(str, np.shape(x)))}" for k, x in leaves(args).items()), *self.flags]

    ## Compile from source for some inputs.
    def compile(self, args):
        return CPU.client.compile_and_load(tensy("hlo", *self.shaped(args)).encode(), [CPU])

    ## The input and output leaves and the executable for some inputs.
    def program(self, args):
        shapes = self.shaped(args)[1]
        if shapes not in self.programs:
            found = json.loads(tensy("hlo", "--inspect", *self.shaped(args)))
            self.programs[shapes] = found["In"], found["Out"], self.compile(args)
        return self.programs[shapes]

    ## Put the inputs in the program's order and types.
    def inputs(self, args):
        flat = leaves(args)
        return [jnp.asarray(flat[x["Path"]], TYPES[x["DType"]]) for x in self.program(args)[0]]

    def __call__(self, args):
        _, outs, exe = self.program(args)
        return {x["Path"]: y for x, y in zip(outs, exe.execute(self.inputs(args)))}
