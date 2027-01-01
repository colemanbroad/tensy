"""Call the functions of a .tensy file from JAX, also inside jax.jit and jax.grad.

    unet = tensy.load("unet.tensy")
    loss, grads = jax.jit(jax.value_and_grad(unet.loss))(params, x, y)

A record is a dict with one entry per field. Tensy compiles a function once for each set of
shapes, splitting forward (with residuals) and backward so composed layers never run forward
twice. Use `for b:` instead of jax.vmap.
"""

import functools
import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import export
from jax._src import dispatch
from jax._src.cudnn import fused_attention_stablehlo as cudnn
from jax._src.export import _export
from jax._src.interpreters import mlir
from jax.extend.core import Primitive
from jax.interpreters.mlir import make_ir_context
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import func, stablehlo
from jaxlib.mlir.passmanager import PassManager

from tensy_profile import profile
from tensy_types import Signature, Type, tree_from_paths

stablehlo.register_stablehlo_passes()
TYPES = dict(bf16=jnp.bfloat16, f32=jnp.float32, f64=jnp.float64, i32=jnp.int32, i64=jnp.int64, i1=jnp.bool_)

## Run the tensy command and return what it prints.
def tensy(*args):
    assert shutil.which("tensy"), "the tensy command is missing. Install it with: go install ./cmd/tensy"
    out = subprocess.run(["tensy", *args], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr.strip() or f"tensy exited with code {out.returncode}"
    return out.stdout

## The arrays of a tree by path, such as w.inc.wa.
def flat(tree):
    name = lambda key: str(getattr(key, "key", getattr(key, "name", getattr(key, "idx", key))))
    return {".".join(map(name, keys)): x for keys, x in jax.tree_util.tree_flatten_with_path(tree)[0]}

## The type of an array as Tensy calls it.
def kind(x):
    kinds = {"float": jnp.floating, "int": jnp.integer, "bool": jnp.bool_}
    return next((name for name, family in kinds.items() if jnp.issubdtype(x.dtype, family)), str(x.dtype))

## A shape of a record's field without numbers.
def empty(type, shape):
    return jax.ShapeDtypeStruct(shape, jnp.result_type({"float": float, "bool": bool}.get(type, int)))

## Results by path, such as out_1.w, as a tuple if there are several. Records become dicts.
def nested(outs):
    top = tree_from_paths(outs)
    return top["out"] if "out" in top else tuple(top.values())

## Turn nested dicts of arrays into JSON-safe Python numbers and lists.
def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    return np.asarray(x).tolist()

## Send what a plan logs to a function, or append it to a .jsonl file with one line per call.
def _make_sink(log):
    if log is None or callable(log):
        return log
    path, lock = Path(log), threading.Lock()
    assert path.suffix == ".jsonl", f"log takes a function or a path that ends in .jsonl, not {log}"
    path.parent.mkdir(parents=True, exist_ok=True)
    def write(logged):
        with lock, path.open("a") as f:
            f.write(json.dumps(_plain(logged)) + "\n")
    return write

## Static metadata carried from forward to backward in custom_vjp without becoming JAX leaves.
class _Static:
    def __init__(self, value):
        self.value = value

jax.tree_util.register_pytree_node(_Static, lambda s: ((), s.value), lambda value, _: _Static(value))

## A program in the format that JAX loads, which has no erf of its own.
def serialized(text):
    with make_ir_context():
        module = ir.Module.parse(text)
        PassManager.parse("builtin.module(func.func(chlo-legalize-to-stablehlo))").run(module.operation)
        return stablehlo.serialize_portable_artifact(module, stablehlo.get_current_version())

## Whether cuDNN has fused attention for these devices: NVIDIA GPUs since Ampere.
@functools.cache
def fuses():
    return cudnn.cuda_versions is not None and cudnn.check_compute_capability("8.0")

## The mask and the bias among some arrays, as JAX takes them. JAX hides pairs with a large negative number, since -inf gives NaN.
def extras(arrays):
    found = {"mask" if x.dtype == bool else "bias": x for x in arrays}
    if "bias" in found:
        found["bias"] = jnp.maximum(found["bias"], cudnn.get_large_negative_number(found["bias"].dtype))
    return found

## softmax(scale * q·k + bias) · v for q, k and v in Batch Head Tok Channel. With stats, also a number per query that kernel_back reads.
def attention(scale, q, k, v, *extra, stats=False):
    return cudnn.dot_product_attention(q, k, v, **extras(extra), scale=scale, qkv_layout="BNTH", return_residual=stats)

## cuDNN's gradients of q, k and v from the one of the result, and that of the bias if it is trained.
def kernel_back(scale, q, k, v, *extra, trained=False):
    *extra, stat, out, d = extra
    found, unused, layout = extras(extra), jnp.zeros(0, q.dtype), cudnn.AttentionLayout.BNTH.value
    bias = cudnn.combine_bias_and_mask(found.get("bias"), found.get("mask"), q.dtype)
    saved = (q, k, v, unused if bias is None else bias, *[unused] * 6, (), stat, out)
    uses = (bias is not None, trained)
    return cudnn._dot_product_attention_bwd_rule(scale, 42, 0.0, uses, cudnn.MaskType.NO_MASK, layout, None, None, cudnn.check_cudnn_version(), False, saved, d)[:3 + trained]

## The gradients, with that of the queries repaired. cuDNN rounds the gradient of the scores to bf16, which then no longer adds up
## to 0 over the keys, and the mean key leaks into the gradient of the queries (arXiv 2609.34272). In a trained 3D ViT that was
## off by up to 3.4 times its size. An extra channel, 0 in the queries and 1 in the keys, returns the leak, and the mean key that
## the weights give takes it out again. Centered keys make it smaller first. They leave the weights alone.
def attention_back(scale, q, k, v, *extra, trained=False):
    *extra, out, d = extra
    h, k = q.shape[-1], (k.astype("f") - k.astype("f").mean(2, keepdims=True)).astype(k.dtype)
    more = lambda x, one=0: jnp.concatenate([x, jnp.full((*x.shape[:-1], 1), one, x.dtype), jnp.zeros((*x.shape[:-1], 7), x.dtype)], -1)
    mean, stat = attention(scale, more(q), more(k, 1), more(k), *extra, stats=True)
    dq, dk, dv, *dz = kernel_back(scale, more(q), more(k, 1), more(v), *extra, stat, more(out), more(d), trained=trained)
    dq = dq[..., :h].astype("f") - dq[..., h:h + 1].astype("f") * mean[..., :h].astype("f")
    return dq.astype(q.dtype), dk[..., :h], dv[..., :h], *dz

## Put cuDNN's attention into the functions that Tensy wrote for it. JAX knows how to divide it over GPUs, and XLA doesn't.
def fuse(ctx, *args, exported):
    results = _export._call_exported_lowering(ctx, *args, exported=exported)
    for f in list(ctx.module_context.module.body.operations):
        name = re.match(r"tensy\.(attention|attention_back)_[\dx]+_([^_]+)", f.sym_name.value)
        body = list(f.body.blocks[0]) if name else []
        if not name or isinstance(body[0], func.CallOp):  # another function, or one that has it already
            continue
        types = [ir.RankedTensorType(x.type) for x in f.body.blocks[0].arguments]
        avals = [jax.ShapeDtypeStruct(x.shape, TYPES[str(x.element_type)]) for x in types]
        options = {"trained": True} if f.sym_name.value.endswith("_to_bias") else {}
        jaxpr = jax.make_jaxpr(functools.partial(globals()[name[1]], float(name[2]), **options))(*avals)
        fused = mlir.lower_jaxpr_to_fun(ctx.module_context, name[1], jaxpr.jaxpr, [], num_const_args=len(jaxpr.consts), in_avals=jaxpr.in_avals, out_avals=jaxpr.out_avals)
        for op in reversed(body):
            op.erase()
        with ir.InsertionPoint(f.body.blocks[0]):
            func.ReturnOp(func.CallOp(fused, list(f.body.blocks[0].arguments)).results)
    return results

call_fused = Primitive("call_tensy")
call_fused.multiple_results = True
call_fused.def_effectful_abstract_eval(_export._call_exported_abstract_eval)
call_fused.def_impl(functools.partial(dispatch.apply_primitive, call_fused))
mlir.register_lowering(call_fused, fuse)
dispatch.prim_requires_devices_during_lowering.add(call_fused)

class Program:
    """A function compiled for the shapes of its inputs. Takes and returns arrays by path."""

    def __init__(self, file, plans, name, shapes, *flags):
        cmd = ["--fn", name, "--shapes", ",".join(f"{k}={'x'.join(map(str, s))}" for k, s in shapes), *flags, file, *plans]
        self._load(name, json.loads(tensy("hlo", "--json", *cmd)))

    @classmethod
    def _from_bundle(cls, name, info):
        prog = cls.__new__(cls)
        prog._load(name, info)
        return prog

    def _load(self, name, info):
        self.ins = {x["Path"]: jax.core.ShapedArray(tuple(x["Dims"] or ()), TYPES[x["DType"]]) for x in info["In"] or []}
        self.outs = {x["Path"]: jax.core.ShapedArray(tuple(x["Dims"] or ()), TYPES[x["DType"]]) for x in info["Out"] or []}
        out_list = info["Out"] or []
        self.results = [x["Path"] for x in out_list[:info["Results"]]]
        self.probes = [x["Path"] for x in out_list[info["Results"]:] if x["Path"].startswith("probe:")]
        self.check = info.get("Check")
        code = [jax.core.ShapedArray(tuple(x["Dims"]), TYPES[x["DType"]]) for x in [self.check] if x]
        ins, outs = tuple(self.ins.values()), (*self.outs.values(), *code)
        # JAX has no official way to load a program that it did not make, so this fills in all fields of an exported one.
        self.exported = export.Exported(
            fun_name=name, in_tree=jax.tree.structure((ins, {})), in_avals=ins, out_tree=jax.tree.structure(outs), out_avals=outs,
            _in_named_shardings=(None,) * len(ins), _out_named_shardings=(None,) * len(outs), in_shardings_hlo=(None,) * len(ins), out_shardings_hlo=(None,) * len(outs),
            nr_devices=1, platforms=("cpu",), ordered_effects=(), unordered_effects=(), disabled_safety_checks=(export.DisabledSafetyCheck.platform(),),
            mlir_module_serialized=serialized(info["MLIR"]),
            calling_convention_version=export.maximum_supported_calling_convention_version, module_kept_var_idx=tuple(range(len(ins))), uses_global_constants=False, _get_vjp=None)
        self.fused = "@tensy.attention" in info["MLIR"]
        b1, b2 = info.get("Fused", False), jax.default_backend() == "cpu"
        assert not b1 or b2 or fuses(), f"the plan of {name} asks for fused attention, which needs an NVIDIA GPU since Ampere"
        self.backward = Program._from_bundle(f"{name}_vjp", info["Backward"]) if info.get("Backward") else None

    def __call__(self, arrays):
        inputs = [arrays[k].astype(x.dtype) for k, x in self.ins.items()]
        outs = call_fused.bind(*inputs, exported=self.exported) if self.fused else self.exported.call(*inputs)
        if self.check:
            jax.debug.callback(self.watch, outs[-1])
        return dict(zip(self.outs, outs))

    ## Stop if a plan's check found a number that went wrong. The code holds the place of a message, from 1, and its steps.
    def watch(self, code):
        text = ["", *self.check["Messages"]][code[0]]
        assert not text, text % tuple(code[1:1 + text.count("%d")])

class Function:
    """A function of a .tensy file. `inputs` and `results` say by path which indices each array has, in order."""

    def __init__(self, file, plans, signature, log=None, probes=()):
        self.file, self.plans, self.signature, self.log, self.probes = file, plans, signature, log, probes
        self.name, self.inputs, self.results, self.__doc__ = signature.name, signature.inputs, signature.results, signature.doc

    def __repr__(self):
        return self.signature.text

    ## The same function, explicitly returning `(result, logged)` with a dict of inner values.
    ## No gradient flows back through them. The cache keeps a loop from compiling again.
    @functools.cache
    def probe(self, *paths):
        assert paths, "probe needs at least one path such as 'f/x'"
        return Function(self.file, self.plans, self.signature, None, (*self.probes, *paths))

    def __call__(self, *args, **named):
        inputs = self.signature.bind(args, named)
        ints = {k: x for k, x in inputs.items() if self.signature.sets_lengths(k) and type(x) is int}  # such as a number of steps
        arrays = {k: jax.tree.map(jnp.asarray, x) for k, x in inputs.items() if k not in ints}
        self.check(flat(inputs), flat(arrays))
        return self.differentiable(",".join(f"{k}={x}" for k, x in ints.items()))(arrays)

    ## Stop at a wrong type, or at a position outside its index. Only numbers that are not on a device yet can be read without waiting for them.
    def check(self, given, arrays):
        self.signature.check(arrays, kind)
        for path, x in arrays.items():
            above, _, index = self.inputs[path].within.rpartition(".")
            if above and x.size and not isinstance(given[path], jax.Array):
                count = arrays[above].shape[[i.name for i in self.inputs[above].indices].index(index)]
                self.inputs[path].hold(f"{path} of {self.name}", np.min(given[path]), np.max(given[path]), count)

    @functools.cache
    def program(self, shapes, *flags):
        probe_flags = ("--probe", ",".join(self.probes)) if self.probes else ()
        return Program(self.file, self.plans, self.name, shapes, *probe_flags, *flags)

    def _unpack(self, prog, outs):
        result = nested({k: outs[k] for k in prog.results})
        if not prog.probes:
            return result
        logged = tree_from_paths({k.removeprefix("probe:"): outs[k] for k in prog.probes})
        if self.log is not None:
            jax.debug.callback(self.log, logged)  # ordered=True would fail on more than one device
            return result
        assert self.probes, "plan has log lines; pass log=callback or log='path.jsonl' to tensy.load()"
        return result, logged

    ## The function of its arrays, for some integers.
    @functools.cache
    def differentiable(self, ints):
        def program(arrays, *flags):
            wide = any(x.dtype == jnp.float64 for x in arrays.values())
            options = {"--f64": wide, "--i32": not jax.config.jax_enable_x64, "--gpu": jax.default_backend() != "cpu", "--cudnn": fuses()}
            extra = ("--static", ints) if ints else ()
            return self.program(tuple((k, x.shape) for k, x in arrays.items()), *extra, *flags, *(k for k, on in options.items() if on))

        def value(inputs):
            arrays = flat(inputs)
            prog = program(arrays)
            return self._unpack(prog, prog(arrays))

        def forward(inputs):
            arrays = flat(inputs)
            fwd = program(arrays, "--split")
            outs = fwd(arrays)
            bwd = fwd.backward
            saved = {k: arrays[k] if k in arrays else outs[k] for k in bwd.ins if not k.startswith("ct.")}
            meta = _Static((fwd, jax.tree.structure(inputs), tuple(arrays)))
            return self._unpack(fwd, outs), (meta, saved)

        def backward(res, ct):
            meta, saved = res
            fwd, in_tree, array_keys = meta.value
            bwd = fwd.backward
            if fwd.probes and self.log is None:
                ct, _ = ct
            names = list(dict.fromkeys(k.split(".")[0] for k in fwd.results))
            parts = dict(zip(names, ct)) if len(names) > 1 else {names[0]: ct}
            seeds = {f"ct.{k}": x for k, x in flat(parts).items() if f"ct.{k}" in bwd.ins}
            grads_by_path = bwd(saved | seeds)
            grads = [grads_by_path[f"grad.{k}"] if f"grad.{k}" in grads_by_path else None for k in array_keys]
            return (jax.tree.unflatten(in_tree, grads),)

        f = jax.custom_vjp(value)
        f.defvjp(forward, backward)
        return f

class Module:
    def __init__(self, file, plans, log=None):
        sink = _make_sink(log)
        about = json.loads(tensy("shapes", "--json", file))
        for x in about["Functions"]:
            setattr(self, x["Name"], Function(file, plans, Signature(x), sink))
        for x in about["Types"]:
            setattr(self, x["Name"], Type(x, empty))

## The functions and types of a file, as attributes. Plans say what to log inside them, how to run and how to round.
## Pass `log=callback` or `log="path.jsonl"` to receive plan `log` entries without changing return types.
def load(file, *plans, log=None):
    return Module(str(file), tuple(map(str, plans)), log)
