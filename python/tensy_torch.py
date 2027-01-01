"""Call the functions of a .tensy file from PyTorch, with autograd and zero JAX dependency.

    import torch, tensy_torch as tensy

    unet = tensy.load("examples/unet.tensy")
    loss = unet.loss(params, x, y)
    loss.backward()

A record is a dict of torch.Tensors (or nn.Parameters) with one entry per field. Tensy compiles
and executes in-process via OpenXLA PJRT (`libtensy`), splitting forward (with residuals) and
backward so composed layers never run forward twice. Programs run on the CPU, and tensors on a GPU
are copied there and back. A gradient of a gradient raises an error.
"""

import ctypes
import functools
import json
import os
import platform
import threading
import weakref
from pathlib import Path

import torch

from tensy_types import Signature, Type, tree_from_paths

DTYPES = {
    "bf16": torch.bfloat16,
    "f32": torch.float32,
    "f64": torch.float64,
    "i32": torch.int32,
    "i64": torch.int64,
    "i1": torch.bool,
}

def _lib_name():
    return "libtensy.dylib" if platform.system() == "Darwin" else "libtensy.so"

@functools.cache
def _lib():
    name = _lib_name()
    candidates = []
    if env := os.environ.get("TENSY_LIB"):
        candidates.append(Path(env))
    candidates.extend([
        Path(__file__).resolve().parent / name,
        Path.home() / "go" / "bin" / name,
        Path.home() / ".local" / "lib" / name,
    ])
    path = next((p for p in candidates if p.is_file()), None)
    assert path, f"{name} is missing. Build it with: just install-lib (or set TENSY_LIB)"
    lib = ctypes.CDLL(str(path))
    lib.tensy_free_str.argtypes = [ctypes.c_void_p]
    lib.tensy_free_str.restype = None
    lib.tensy_free.argtypes = [ctypes.c_int]
    lib.tensy_free.restype = None
    lib.tensy_shapes.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    lib.tensy_shapes.restype = ctypes.c_int
    lib.tensy_compile.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
    lib.tensy_compile.restype = ctypes.c_int
    lib.tensy_run.argtypes = [
        ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.tensy_run.restype = ctypes.c_int
    return lib

def _take_str(ptr):
    if not ptr.value:
        return ""
    try:
        return ctypes.string_at(ptr.value).decode()
    finally:
        _lib().tensy_free_str(ptr.value)

## Flatten nested dicts/tuples/lists of tensors into {dotted_path: tensor}.
def flat(tree, prefix=""):
    if isinstance(tree, dict):
        out = {}
        for k, v in tree.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(tree, (tuple, list)):
        out = {}
        for i, v in enumerate(tree):
            out.update(flat(v, f"{prefix}.{i}" if prefix else str(i)))
        return out
    return {prefix: tree}

## The type of a tensor as Tensy calls it.
def kind(x):
    b1 = x.is_floating_point()
    b2 = x.dtype == torch.bool
    b3 = x.is_complex()
    return "float" if b1 else "bool" if b2 else str(x.dtype) if b3 else "int"

## A shape of a record's field without numbers.
def empty(type, shape):
    return torch.empty(shape, dtype={"float": None, "bool": torch.bool}.get(type, torch.int64), device="meta")

## Results by path, such as out_1.w, as a tuple if there are several. Records become dicts.
def nested(outs):
    top = tree_from_paths(outs)
    return top["out"] if "out" in top else tuple(top.values())

## Turn nested dicts of tensors into JSON-safe Python numbers and lists.
def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    return x.detach().cpu().tolist()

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

class Program:
    """A compiled OpenXLA PJRT executable held in-process by libtensy."""

    def __init__(self, meta):
        lib = _lib()
        self.handle = meta["handle"]
        self._finalizer = weakref.finalize(self, lib.tensy_free, self.handle)
        self.ins = [(x["Path"], tuple(x["Dims"] or ()), DTYPES[x["DType"]]) for x in meta.get("in") or []]
        self.outs = [(x["Path"], tuple(x["Dims"] or ()), DTYPES[x["DType"]]) for x in meta.get("out") or []]
        self.in_map = {p: (dims, dt) for p, dims, dt in self.ins}
        out_list = meta.get("out") or []
        self.results = [x["Path"] for x in out_list[:meta["results"]]]
        self.probes = [x["Path"] for x in out_list[meta["results"]:] if x["Path"].startswith("probe:")]
        self.backward = Program(meta["backward"]) if meta.get("backward") else None

    def __call__(self, arrays):
        lib = _lib()
        ni, no = len(self.ins), len(self.outs)
        kept = []  # keep contiguous buffers alive across the C call
        in_ptrs = (ctypes.c_void_p * ni)()
        in_bytes = (ctypes.c_int64 * ni)()
        for i, (path, dims, dt) in enumerate(self.ins):
            t = arrays[path].detach()
            if t.device.type != "cpu" or t.dtype != dt or not t.is_contiguous():
                t = t.to(device="cpu", dtype=dt).contiguous()
            kept.append(t)
            in_ptrs[i] = t.data_ptr()
            in_bytes[i] = t.numel() * t.element_size()

        out_tensors = []
        out_ptrs = (ctypes.c_void_p * no)()
        out_bytes = (ctypes.c_int64 * no)()
        for i, (path, dims, dt) in enumerate(self.outs):
            t = torch.empty(dims, dtype=dt)
            out_tensors.append(t)
            out_ptrs[i] = t.data_ptr()
            out_bytes[i] = t.numel() * t.element_size()

        err = ctypes.c_void_p()
        rc = lib.tensy_run(self.handle, ni, in_ptrs, in_bytes, no, out_ptrs, out_bytes, ctypes.byref(err))
        assert rc == 0, _take_str(err) or "tensy_run failed"
        return {path: t for (path, _, _), t in zip(self.outs, out_tensors)}

## Passes gradients on, but fails if someone takes a gradient of them. PyTorch would call it zero.
class _LastGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *grads):
        return tuple(g.view_as(g) for g in grads)

    @staticmethod
    def backward(ctx, *_):
        assert False, "Tensy cannot take the gradient of a gradient"

class _SplitVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fwd, in_keys, out_keys, orig_device, log_sink, *in_tensors):
        in_dict = dict(zip(in_keys, in_tensors))
        all_outs = fwd(in_dict)
        if fwd.probes and log_sink is not None:
            log_sink(tree_from_paths({k.removeprefix("probe:"): all_outs[k].detach() for k in fwd.probes}))
        bwd = fwd.backward
        saved_keys = [p for p, _, _ in bwd.ins if not p.startswith("ct.")]
        saved_tensors = [in_dict[k].detach() if k in in_dict else all_outs[k] for k in saved_keys]
        ctx.bwd = bwd
        ctx.saved_keys = saved_keys
        ctx.in_keys = in_keys
        ctx.out_keys = out_keys
        ctx.orig_device = orig_device
        ctx.in_dtypes = [t.dtype for t in in_tensors]
        ctx.save_for_backward(*saved_tensors)

        probe_set = set(fwd.probes)
        outputs = []
        nondiff = []
        for k in out_keys:
            t = all_outs[k].to(orig_device)
            outputs.append(t)
            if k in probe_set or not t.is_floating_point():
                nondiff.append(t)
        if nondiff:
            ctx.mark_non_differentiable(*nondiff)
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        bwd = ctx.bwd
        saved = dict(zip(ctx.saved_keys, ctx.saved_tensors))
        seeds = {}
        for k, g in zip(ctx.out_keys, grad_outputs):
            ck = f"ct.{k}"
            if ck not in bwd.in_map:
                continue
            if g is None:
                dims, dt = bwd.in_map[ck]
                seeds[ck] = torch.zeros(dims, dtype=dt)
            else:
                seeds[ck] = g
        grads_by_path = bwd(saved | seeds)
        grads = []
        for k, dt in zip(ctx.in_keys, ctx.in_dtypes):
            gk = f"grad.{k}"
            if gk in grads_by_path:
                grads.append(grads_by_path[gk].to(device=ctx.orig_device, dtype=dt))
            else:
                grads.append(None)
        if torch.is_grad_enabled():  # with create_graph=True
            last = iter(_LastGradient.apply(*(g.requires_grad_() for g in grads if g is not None)))
            grads = [g if g is None else next(last) for g in grads]
        return (None, None, None, None, None, *grads)

class Function:
    """A function of a .tensy file. `inputs` and `results` say by path which indices each tensor has, in order."""

    def __init__(self, file, plans, signature, device, log=None, probes=()):
        self.file, self.plans, self.signature, self.device, self.log, self.probes = file, plans, signature, device, log, probes
        self.name, self.inputs, self.results, self.__doc__ = signature.name, signature.inputs, signature.results, signature.doc

    def __repr__(self):
        return self.signature.text

    ## The same function, explicitly returning `(result, logged)` with a dict of inner values.
    ## No gradient flows back through them. The cache keeps a loop from compiling again.
    @functools.cache
    def probe(self, *paths):
        assert paths, "probe needs at least one path such as 'f/x'"
        return Function(self.file, self.plans, self.signature, self.device, None, (*self.probes, *paths))

    @functools.cache
    def _compile(self, shapes, static, float_dt, split):
        req = {
            "file": self.file,
            "fn": self.name,
            "shapes": {k: list(s) for k, s in shapes},
            "static": dict(static),
            "plans": self.plans,
            "probes": self.probes,
            "float": float_dt,
            "split": split,
            "device": self.device,
        }
        out = ctypes.c_void_p()
        err = ctypes.c_void_p()
        rc = _lib().tensy_compile(json.dumps(req).encode(), ctypes.byref(out), ctypes.byref(err))
        assert rc == 0, _take_str(err) or "tensy_compile failed"
        return Program(json.loads(_take_str(out)))

    def _unpack(self, prog, out_dict):
        result = nested({k: out_dict[k] for k in prog.results})
        if not prog.probes or self.log is not None:
            return result
        logged = tree_from_paths({k.removeprefix("probe:"): out_dict[k] for k in prog.probes})
        return result, logged

    def __call__(self, *args, **named):
        inputs = self.signature.bind(args, named)
        static = tuple(sorted((k, x) for k, x in inputs.items() if self.signature.sets_lengths(k) and type(x) is int))
        static_keys = {k for k, _ in static}
        arrays = {}
        orig_device = torch.device("cpu")
        found_device = False
        for k, v in inputs.items():
            if k in static_keys:
                continue
            for path, x in flat(v, k).items():
                t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
                arrays[path] = t
                if not found_device:
                    orig_device, found_device = t.device, True
        self.signature.check(arrays, kind)

        wide = any(t.dtype == torch.float64 for t in arrays.values())
        float_dt = "f64" if wide else "f32"
        shapes = tuple(sorted((k, tuple(t.shape)) for k, t in arrays.items()))
        needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in arrays.values())

        if not needs_grad:
            prog = self._compile(shapes, static, float_dt, False)
            raw = prog(arrays)
            if prog.probes:
                if self.log is not None:
                    self.log(tree_from_paths({k.removeprefix("probe:"): raw[k].detach() for k in prog.probes}))
                else:
                    assert self.probes, "plan has log lines; pass log=callback or log='path.jsonl' to tensy.load()"
            out_dict = {k: v.to(orig_device) for k, v in raw.items()}
            return self._unpack(prog, out_dict)

        fwd = self._compile(shapes, static, float_dt, True)
        if fwd.probes and self.log is None:
            assert self.probes, "plan has log lines; pass log=callback or log='path.jsonl' to tensy.load()"
        in_keys = tuple(arrays.keys())
        out_keys = tuple(fwd.results) if self.log is not None else tuple(fwd.results) + tuple(fwd.probes)
        out_tensors = _SplitVJP.apply(fwd, in_keys, out_keys, orig_device, self.log, *(arrays[k] for k in in_keys))
        return self._unpack(fwd, dict(zip(out_keys, out_tensors)))

class Module:
    def __init__(self, file, plans, device, log=None):
        sink = _make_sink(log)
        out = ctypes.c_void_p()
        err = ctypes.c_void_p()
        rc = _lib().tensy_shapes(file.encode(), ctypes.byref(out), ctypes.byref(err))
        assert rc == 0, _take_str(err) or "tensy_shapes failed"
        about = json.loads(_take_str(out))
        for x in about["Functions"]:
            setattr(self, x["Name"], Function(file, plans, Signature(x), device, sink))
        for x in about["Types"]:
            setattr(self, x["Name"], Type(x, empty))

## The functions and types of a file, as attributes. Plans say what to log inside them, how to run and how to round.
## Pass `log=callback` or `log="path.jsonl"` to receive plan `log` entries without changing return types.
def load(file, *plans, device="cpu", log=None):
    return Module(str(file), tuple(map(str, plans)), device, log)
