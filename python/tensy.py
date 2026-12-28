"""Call the functions of a .tensy file from JAX, also inside jax.jit and jax.grad.

    unet = tensy.load("unet.tensy")
    loss, grads = jax.jit(jax.value_and_grad(unet.unet_loss))(params, x, y)

A record is a dict with one entry per field. Tensy compiles a function once for each set of
shapes. It takes the gradients too, so JAX never looks inside. Use `for b:` instead of jax.vmap.
"""

import functools
import json
import re
import shutil
import subprocess

import jax
import jax.numpy as jnp
from jax import export
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import stablehlo
from jaxlib.mlir.passmanager import PassManager

stablehlo.register_stablehlo_passes()
TYPES = dict(f32=jnp.float32, f64=jnp.float64, i32=jnp.int32, i64=jnp.int64, i1=jnp.bool_)

## Run the tensy command and return what it prints.
def tensy(*args):
    assert shutil.which("tensy"), "the tensy command is missing. Install it with: go install ./cmd/tensy"
    out = subprocess.run(["tensy", *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout

## The arrays of a tree by path, such as w.inc.wa.
def flat(tree):
    name = lambda key: str(getattr(key, "key", getattr(key, "name", getattr(key, "idx", key))))
    return {".".join(map(name, keys)): x for keys, x in jax.tree_util.tree_flatten_with_path(tree)[0]}

## Results by path, such as out_1.w, as a tuple if there are several. Records become dicts.
def nested(outs):
    top = {}
    for path, x in outs.items():
        *above, last = path.split(".")
        at = top
        for name in above:
            at = at.setdefault(name, {})
        at[last] = x
    return top["out"] if "out" in top else tuple(top.values())

## A program in the format that JAX loads, which has no erf of its own.
def serialized(text):
    with make_ir_context():
        module = ir.Module.parse(text)
        PassManager.parse("builtin.module(func.func(chlo-legalize-to-stablehlo))").run(module.operation)
        return stablehlo.serialize_portable_artifact(module, stablehlo.get_current_version())

class Program:
    """A function compiled for the shapes of its inputs. Takes and returns arrays by path."""

    def __init__(self, file, name, shapes, *flags):
        flags = ["--fn", name, "--shapes", ",".join(f"{k}={'x'.join(map(str, s))}" for k, s in shapes), *flags, file]
        info = json.loads(tensy("hlo", "--inspect", *flags))
        self.ins, self.outs = ({x["Path"]: jax.core.ShapedArray(tuple(x["Dims"] or ()), TYPES[x["DType"]]) for x in info[k] or []} for k in ("In", "Out"))
        ins, outs = tuple(self.ins.values()), tuple(self.outs.values())
        # JAX has no official way to load a program that it did not make, so this fills in all fields of an exported one.
        self.exported = export.Exported(
            fun_name=name, in_tree=jax.tree.structure((ins, {})), in_avals=ins, out_tree=jax.tree.structure(outs), out_avals=outs,
            _in_named_shardings=(None,) * len(ins), _out_named_shardings=(None,) * len(outs), in_shardings_hlo=(None,) * len(ins), out_shardings_hlo=(None,) * len(outs),
            nr_devices=1, platforms=("cpu",), ordered_effects=(), unordered_effects=(), disabled_safety_checks=(export.DisabledSafetyCheck.platform(),),
            mlir_module_serialized=serialized(tensy("hlo", *flags)),
            calling_convention_version=export.maximum_supported_calling_convention_version, module_kept_var_idx=tuple(range(len(ins))), uses_global_constants=False, _get_vjp=None)

    def __call__(self, arrays):
        return dict(zip(self.outs, self.exported.call(*(arrays[k].astype(x.dtype) for k, x in self.ins.items()))))

class Function:
    def __init__(self, file, name, types, flags):
        self.file, self.name, self.types, self.flags = file, name, types, flags

    def __call__(self, *args, **named):
        inputs = dict(zip(self.types, args)) | named
        assert len(args) <= len(self.types) and inputs.keys() == self.types.keys(), f"{self.name} takes {', '.join(self.types)}"
        ints = {k: x for k, x in inputs.items() if self.types[k] == "int" and type(x) is int}  # such as a number of steps
        arrays = {k: jax.tree.map(jnp.asarray, x) for k, x in inputs.items() if k not in ints}
        return self.differentiable(",".join(f"{k}={x}" for k, x in ints.items()))(arrays)

    @functools.cache
    def program(self, shapes, *flags):
        return Program(self.file, self.name, shapes, *self.flags, *flags)

    ## The function of its arrays, for some integers.
    @functools.cache
    def differentiable(self, ints):
        def program(arrays, *flags):
            wide = any(x.dtype == jnp.float64 for x in arrays.values())
            options = {"--f64": wide, "--i32": not jax.config.jax_enable_x64, "--gpu": jax.default_backend() != "cpu"}
            return self.program(tuple((k, x.shape) for k, x in arrays.items()), "--static", ints, *flags, *(k for k, on in options.items() if on))

        def value(inputs):
            arrays = flat(inputs)
            return nested(program(arrays)(arrays))

        ## A loss computes its gradients right away, so that nothing runs twice.
        def forward(inputs):
            arrays = flat(inputs)
            pull = program(arrays, "--vjp")
            if "ct.out" in pull.ins and pull.ins["ct.out"].shape == ():
                outs = pull(arrays | {"ct.out": jnp.ones(())})
                return outs["out"], (inputs, outs)
            return value(inputs), (inputs, None)

        def backward(saved, ct):
            inputs, outs = saved
            arrays = flat(inputs)
            if outs is None:
                pull = program(arrays, "--vjp")
                names = list(dict.fromkeys(k.split(".")[0] for k in pull.outs if not k.startswith("grad.")))
                parts = dict(zip(names, ct)) if isinstance(ct, tuple) else {"out": ct}
                outs, ct = pull(arrays | {f"ct.{k}": x for k, x in flat(parts).items()}), 1
            grads = [outs[f"grad.{k}"] * ct if f"grad.{k}" in outs else None for k in arrays]
            return (jax.tree.unflatten(jax.tree.structure(inputs), grads),)

        f = jax.custom_vjp(value)
        f.defvjp(forward, backward)
        return f

class Module:
    def __init__(self, file, flags):
        for line in tensy("shapes", file).splitlines():
            name, params = line.split(") → ")[0].split("(", 1)
            pairs = [re.fullmatch(r"([^\[ ]+)(.*)", p).groups() for p in params.split(", ") if p]
            setattr(self, name, Function(file, name, {k: rest.removeprefix(" : ") for k, rest in pairs}, flags))

## The functions of a file, as attributes. A precision file can set the formats inside them.
def load(file, precision=None):
    return Module(str(file), ["--precision", str(precision)] if precision else [])
