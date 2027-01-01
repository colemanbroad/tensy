"""Check the Python bridge against JAX, inside jit, grad and scan. Run with just bridge."""

import functools
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")  # two devices on a CPU
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec

sys.path.insert(0, "python")
import tensy
from bench import native_jax
from bench.compare import gpt2, squared, unet, unetr

# In 32 bits, rounding can move a unit across the kink of a relu. It does not with these weights.
MODELS = (("gpt2", "loss", gpt2(), native_jax.gpt2_loss), ("unet", "loss", unet(), squared(native_jax.unet_lax)),
          ("unetr", "loss", unetr(), squared(native_jax.unetr_lax)))

PROGRAM = """
index
    n : Batch
    d : Channel

type P
    w : [d k]float
    b : [k]float

# Several results, a position and an integer that sets the number of steps.
mixed(p : P, x[n d], at[n]&k, steps : int)
    y = fold step < steps with y = x *d p.w + p.b:
        sin(y)
    y[k=at], at + 1, P(w=2 * p.w, b=p.b^2)

none() = [i: 1.0, 2.0]

# Its gradient is the noise.
noisy(x[n d])
    noise = for n, d: normal()
    sum{n d} x * noise
"""

ATTENTION = """
index
    b h : Batch
    t s : Position
    c   : Channel

heads(q[b t h c], k[b s h c], v[b s h c]) → [b t h c] = for b h: attn(q, k, v)

past(q[b t h c], k[b s h c], v[b s h c], z[h t s]) → [b t h c]
    softmax{s}(for b h t s: q *c k / 4 + z if s ≤ t else -inf) *s v
"""

LOOKUP = """
index
    b    : Batch
    t    : Position
    word : Word  # entry of the vocabulary
    c    : Channel

type Layer
    k : [c c'<3]float
    b : [c]float
type Net
    table  : [word c]float
    layers : [l]Layer
    head   : Layer

lookup(table[word c], text[b t]&word) → [b t c], [b t]&word = table[word=text], text
loose(table[word c], text[b t]&word) = table[word=text]
within(n : Net, text[b t]&word) → [b t c] = n.table[word=text]
hide(x[b c], seen[b]bool) → [b c] = x if seen else 0
"""

## The largest relative difference between two trees.
def worst(got, want):
    assert jax.tree.structure(got) == jax.tree.structure(want), f"{jax.tree.structure(got)} is not {jax.tree.structure(want)}"
    return max(float(jnp.abs(a - b).max() / jnp.abs(b).max()) for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want)))

def mixed(p, x, at, steps):
    y = x @ p["w"] + p["b"]
    for _ in range(steps):
        y = jnp.sin(y)
    return y[jnp.arange(len(x)), at], at + 1, dict(w=2 * p["w"], b=p["b"] ** 2)

def check(name, limit, got, want):
    far = worst(got, want)
    print(f"{name:34} largest relative difference {far:.1e}")
    assert far < limit, f"{name} differs from JAX"

## Without cuDNN, let plain functions take the place of its kernels. They round the gradient of the scores as cuDNN does.
def stand_in():
    f = functools.partial(jnp.einsum, preferred_element_type="f")
    def weights(scale, q, k, extra):
        found = tensy.extras(extra)
        z = scale * f("bnth,bnsh->bnts", q, k) + found.get("bias", 0)
        return jax.nn.softmax(jnp.where(found.get("mask", True), z, -jnp.inf))
    def plain(scale, q, k, v, *extra, stats=False):
        y = f("bnts,bnsh->bnth", weights(scale, q, k, extra), v).astype(q.dtype)
        return (y, jnp.zeros(q.shape[:3], "f")) if stats else y
    def plain_back(scale, q, k, v, *extra, trained=False):
        *extra, stat, out, d = extra
        p = weights(scale, q, k, extra)
        t = (p * (f("bnth,bnsh->bnts", d, v) - f("bnth,bnth->bnt", d, out)[..., None])).astype(q.dtype)
        grads = [scale * f("bnts,bnsh->bnth", t, k), scale * f("bnts,bnth->bnsh", t, q), f("bnts,bnth->bnsh", p.astype(q.dtype), d)]
        if trained:
            grads.append(t.astype("f").sum([i for i in (0, 1) if extra[-1].shape[i] == 1], keepdims=True))
        return [g.astype(x.dtype) for g, x in zip(grads, (q, k, v, *extra[-1:]))]
    if not tensy.fuses():
        tensy.fuses, tensy.attention, tensy.kernel_back = lambda: True, plain, plain_back

## Attention in 16 bits on a batch divided between all devices.
def fused():
    stand_in()
    ## What the program computes. Hidden pairs of the second one lie in the future.
    def heads(q, k, v, z=0, hidden=False):
        scores = jnp.einsum("bthc,bshc->bhts", q, k) / 4 + z
        return jnp.einsum("bhts,bshc->bthc", jax.nn.softmax(jnp.where(hidden, -jnp.inf, scores)), v)
    past = lambda q, k, v, z: heads(q, k, v, z, jnp.arange(q.shape[1])[:, None] < jnp.arange(k.shape[1]))
    devices = jax.devices()
    spread = NamedSharding(jax.make_mesh((len(devices),), ("device",)), PartitionSpec("device"))
    with tempfile.TemporaryDirectory() as folder:
        file, plan = Path(folder) / "heads.tensy", Path(folder) / "heads.plan"
        file.write_text(ATTENTION)
        plan.write_text("*: storage bf16; compute bf16; accumulate f32; fused\n")
        module = tensy.load(file, plan)
        cases = ("fused attention", module.heads, heads, (5, 7)), ("fused attention, masked", module.past, past, (6, 8)), ("fused attention, keys far from 0", module.heads, heads, (16, 64))
        for name, ours, theirs, (t, s) in cases:
            x = [jax.device_put(jax.random.normal(jax.random.key(i), (2 * len(devices), n, 3, 16)), spread) for i, n in enumerate((t, s, s))]
            if "far" in name:  # as in a trained vision transformer. The gradient of the queries needs the repair in tensy.attention_back.
                x[1] = x[1] / 4 + 8 * jax.random.normal(jax.random.key(4), (16,))
                x = [y.astype(jnp.bfloat16).astype("f") for y in x]  # so that only the kernels round
            if theirs is past:
                x.append(jax.random.normal(jax.random.key(3), (3, t, s)))  # a trained bias, the same for the whole batch
            loss = lambda f: jax.jit(jax.value_and_grad(lambda *x: ((f(*x) + 1) ** 2).mean(), tuple(range(len(x)))))
            step = loss(ours).lower(*x)
            assert "tensy.attention_back" in step.as_text(), "attention in 16 bits is not fused"
            assert "all-gather" not in step.compile().as_text(), "a device computes attention for the batch of another"
            check(name, 2e-2, ours(*x), theirs(*x))
            check(f"gradient of {name}", 5e-2, loss(ours)(*x), loss(theirs)(*x))

## A check in a plan stops a jitted step, and leaves the gradient alone if all is well.
def failures():
    source = "steps(x[i])\n    y = fold s < 3 with y = x:\n        log(y)\n    sum{i} y\nroot(x[i]) = sqrt(sum{i} x^2)\n"
    with tempfile.TemporaryDirectory() as folder:
        file, plan = Path(folder) / "f.tensy", Path(folder) / "f.plan"
        file.write_text(source)
        plan.write_text("*: check\n")
        module, plain = tensy.load(file, plan), tensy.load(file)
        for f, g, x, want in [(module.steps, plain.steps, [30.0, 20.0], None), (module.steps, plain.steps, [3.0, 2.0], "steps/y is NaN at step 2 of steps/y"),
                              (module.root, plain.root, [3.0, 4.0], None), (module.root, plain.root, [0.0, 0.0], "the backward pass of root is NaN")]:
            x, said = jnp.array(x), None
            try:
                got = jax.block_until_ready(jax.jit(jax.value_and_grad(f))(x))
                assert want or worst(got, jax.value_and_grad(g)(x)) < 1e-6, "a check changes the gradient"
            except (AssertionError, jax.errors.JaxRuntimeError) as e:
                said = str(e)
            assert said is None if want is None else said and want in said, f"a check says {said}, not {want}"
    print("a check stops at the first NaN and names it")

## What a function says when it is called with these arguments, or "" if nothing is wrong.
def refusal(f, *args):
    try:
        jax.block_until_ready(f(*args))
    except (AssertionError, jax.errors.JaxRuntimeError) as e:
        return str(e)
    return ""

## Python can ask for the indices and lengths of each array, and gets an error for what Tensy would have to guess.
def contract():
    with tempfile.TemporaryDirectory() as folder:
        file, plan = Path(folder) / "f.tensy", Path(folder) / "f.plan"
        file.write_text(LOOKUP)
        plan.write_text("*: check\n")
        module, checked = tensy.load(file), tensy.load(file, plan)
        text = module.lookup.inputs["text"]
        assert repr(module.lookup.inputs) == "{'table': [word c]float, 'text': [b t]&word}" and repr(module.lookup.results) == "{'out_0': [b t c]float, 'out_1': [b t]&word}", module.lookup.inputs
        assert text.within == "table.word" and module.lookup.inputs["table"].indices[0].meaning == "entry of the vocabulary"
        shapes = jax.tree.map(lambda x: x.shape, module.Net.shapes(word=5, c=4, l=2, **{"head.c": 7}))
        assert shapes == {"table": (5, 4), "layers": {"k": (2, 4, 3), "b": (2, 4)}, "head": {"k": (7, 3), "b": (7,)}}, shapes
        table, good, bad = jnp.ones((4, 2)), np.array([[0, 3]]), np.array([[0, 9]])
        net = jax.tree.map(lambda x: jnp.ones(x.shape), module.Net.shapes(word=4, c=2, l=1))
        jitted = lambda f: jax.jit(lambda *x: f(*x))
        for f, args, want in [
                (module.lookup, (table, good), ""),
                (module.lookup, (table, bad), "text of lookup holds positions along 'word', which go from 0 to 3, but has 9"),
                (module.lookup, (table, good - 1), "but has -1"),
                (jitted(module.lookup), (table, bad), ""),  # Nobody can see the numbers when this compiles. The plan below can.
                (jitted(checked.lookup), (table, good), ""),
                (module.within, (net, good), ""),
                (module.within, (net, bad), "text of within holds positions along 'word', which go from 0 to 3, but has 9"),
                (jitted(checked.lookup), (table, bad), "the input text has a position outside 0 to 3"),
                (module.lookup, (table, good / 2), "text of lookup should be [b t]&word, but this is float"),
                (jitted(module.lookup), (table, good / 2), "text of lookup should be [b t]&word, but this is float"),
                (module.lookup, (table > 0, good), "table of lookup should be [word c]float, but this is bool"),
                (module.lookup, (table.astype(jnp.uint8), good), ""),
                (module.lookup, ({"k": table}, good), "lookup has no input table.k"),
                (module.hide, (table, table[:, 0]), "seen of hide should be [b]bool, but this is float"),
                (module.hide, (table, table[:, 0] > 0), ""),
                (module.loose, (table, good), "Give them an order in the signature: loose(…) → [c b t]"),
                (lambda: module.Net.shapes(word=5, c=4), (), "Net.shapes needs the length of 'l' in layers.k : [l c c'<3]float"),
                (lambda: module.Net.shapes(word=5, c=4, l=2, d=1), (), "Net has no use for the length of d")]:
            said = refusal(f, *args)
            assert want in said and bool(want) == bool(said), f"{args} gives {said!r}, not {want!r}"
    print("Python sees all indices, and positions and types are checked")

## A profile finds the slow function, the backward pass, all of the memory and what moves between two devices.
def profiles():
    source = "slow(a[i j], b[j k]) = sum{i k} tanh(a *j b)\nf(b[j k], a[i j], c[i]) = slow(a, b) + sum{i} sin(c)\n"
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "f.tensy"
        file.write_text(source)
        f = tensy.load(file).f
        a, c = jnp.ones((600, 600)), jnp.ones(600)
        def step(b, a, c):
            g = jax.grad(f)(b, a, c)
            with jax.named_scope("update"):
                return b - 0.1 * g
        devices = jax.devices()[:2]
        mesh = jax.make_mesh((len(devices),), ("gpu",), devices=devices)
        a, c = (jax.device_put(x, NamedSharding(mesh, PartitionSpec("gpu"))) for x in (a, c))
        b = jax.device_put(jnp.ones((600, 600)), NamedSharding(mesh, PartitionSpec()))
        found = tensy.profile(jax.jit(step, donate_argnums=0), b, a, c)
    slow = lambda times: sum(x for path, x in times.items() if path[:2] == ("f", "slow"))
    every = [*found.forward.values(), *found.backward.values()]
    assert float(b[0, 0]) == 1, "a profile gives an argument away"
    assert abs(sum(every) + found.idle - found.ms) < 1e-6 * found.ms, "the times of a profile don't add up"
    assert slow(found.forward) + slow(found.backward) > 0.6 * sum(every), f"a profile misses the slow function:\n{found}"
    assert found.backward["f", "slow"] > 0, f"a profile misses the backward pass:\n{found}"
    held, stats = sum(found.bytes.values()), found.stats
    assert 0.98 * stats.temp_size_in_bytes <= held <= stats.temp_size_in_bytes, f"a profile finds {held} of {stats.temp_size_in_bytes} bytes"
    moves = [(kind, what, back) for kind, what, back in found.moves]
    assert len(devices) == 1 or moves == [("all-reduce", "f/slow", True)], f"a profile sees {moves} between devices"
    print("a profile finds the slow function, its memory and what moves between devices")

## Run all checks with numbers of 64 or 32 bits.
def compare(wide):
    jax.config.update("jax_enable_x64", wide)
    print(f"{64 if wide else 32} bits on {jax.devices()[0]}")
    loose = 1 if wide else 1e8
    jax.config.update("jax_default_matmul_precision", "highest")  # JAX rounds f32 products on some GPUs otherwise
    arrays = lambda tree: jax.tree.map(jnp.asarray, tree)
    for file, loss, args, native in MODELS:
        ours = getattr(tensy.load(f"examples/{file}.tensy"), loss)
        inputs = tuple(arrays(args).values())
        check(f"{file}, value and gradient in jit", 2e-12 * loose, jax.jit(jax.value_and_grad(ours))(*inputs), jax.value_and_grad(native)(*inputs))

    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "mixed.tensy"
        file.write_text(PROGRAM)
        module = tensy.load(file)
        ours = lambda p, x: module.mixed(p, x, at, steps=3)
        rng = np.random.default_rng(0)
        p, x, at = arrays((dict(w=rng.normal(size=(2, 3)), b=rng.normal(size=3)), rng.normal(size=(5, 2)), rng.integers(0, 3, 5)))
        theirs = lambda p, x: mixed(p, x, at, 3)
        check("no inputs", 1e-9, module.none(), jnp.array([1.0, 2.0], jnp.float32))
        # Both passes draw the same numbers, which depend only on the seed.
        (value, noise), again, (_, other) = (jax.jit(jax.value_and_grad(module.noisy))(x, seed) for seed in (1, jnp.array(1), 2))
        check("noise in the backward pass", 1e-12 * loose, (x * noise).sum(), value)
        check("the same seed as an array", 1e-13 * loose, again, (value, noise))
        assert worst(noise, other) > 0.1, "two seeds give the same noise"
        check("several results", 1e-13 * loose, ours(p, x), theirs(p, x))
        check("products in tf32", 1e-2, tensy.load(file, "bench/tf32.plan").mixed(p, x, at, steps=3), theirs(p, x))
        (y, i, q), pull = jax.vjp(ours, p, x)
        seeds = (jnp.cos(y), np.zeros(i.shape, jax.dtypes.float0), jax.tree.map(jnp.sin, q))
        check("the gradient of several results", 1e-13 * loose, pull(seeds), jax.vjp(theirs, p, x)[1](seeds))

        # Calling pull twice with different cotangents reuses the saved residuals without re-running forward.
        seeds2 = (jnp.sin(y), np.zeros(i.shape, jax.dtypes.float0), jax.tree.map(jnp.cos, q))
        check("second vjp pullback", 1e-13 * loose, pull(seeds2), jax.vjp(theirs, p, x)[1](seeds2))

        # Verify single subprocess compilation for split VJP and that backward does not duplicate the forward loop.
        orig_tensy = tensy.tensy
        calls = []
        def counted(*args):
            calls.append(args)
            return orig_tensy(*args)
        tensy.tensy = counted
        try:
            fresh = tensy.load(file)
            g = jax.jit(jax.grad(lambda p, x: (fresh.mixed(p, x, at, steps=3)[0] ** 2).mean()))(p, x)
            hlo_calls = [c for c in calls if c and c[0] == "hlo"]
            assert len(hlo_calls) == 1, f"expected 1 hlo compile for split VJP, got {len(hlo_calls)}: {hlo_calls}"
        finally:
            tensy.tensy = orig_tensy
        check("single-compile non-scalar grad", 1e-12 * loose, g, jax.grad(lambda p, x: (theirs(p, x)[0] ** 2).mean())(p, x))

        # A plan that recomputes a loop and logs from it, without changing the return type.
        plan = Path(folder) / "mixed.plan"
        plan.write_text("mixed/y: recompute\nmixed/y/y[step=::2]: log rms\n")

        # Omitting log= when a plan has log lines is an error.
        try:
            tensy.load(file, plan).mixed(p, x, at, steps=3)
            refused = False
        except AssertionError as e:
            refused = "log=" in str(e)
        assert refused, "a plan with log lines and no log= sink is not refused"

        entries = []
        planned = tensy.load(file, plan, log=entries.append)
        planned_g = jax.jit(jax.grad(lambda p, x: (planned.mixed(p, x, at, steps=3)[0] ** 2).mean()))(p, x)
        jax.effects_barrier()

        y0 = x @ p["w"] + p["b"]
        sizes = jnp.stack([jnp.sqrt(jnp.mean(y ** 2)) for y in (y0, jnp.sin(jnp.sin(y0)))])
        check("recompute and log callback in a plan", 1e-12 * loose, planned_g,
              jax.grad(lambda p, x: (theirs(p, x)[0] ** 2).mean())(p, x))
        assert len(entries) == 1, f"expected 1 log entry, got {len(entries)}"
        check("logged rms from callback", 1e-12 * loose, entries[0]["mixed/y/y/rms[step=::2]"], sizes)

        # A scan that trains on a batch split between all devices, and appends the logged values of the whole batch to a file.
        devices = jax.devices()
        spread = NamedSharding(jax.make_mesh((len(devices),), ("device",)), PartitionSpec("device"))
        xs, ats = (jax.device_put(jnp.concatenate([a] * len(devices)), spread) for a in (x, at))
        log_file = Path(folder) / "run.jsonl"
        disk = tensy.load(file, plan, log=log_file)
        def disk_step(p, _):
            g = jax.grad(lambda p: (disk.mixed(p, xs, ats, steps=3)[0] ** 2).mean())(p)
            return jax.tree.map(lambda a, b: a - 0.1 * b, p, g), p
        _, ps = jax.jit(lambda p: jax.lax.scan(disk_step, p, length=3))(p)
        jax.effects_barrier()
        lines = [json.loads(line) for line in log_file.read_text().splitlines()]
        assert len(lines) == 3, f"expected 3 jsonl lines from 3-step scan, got {len(lines)}"
        y0 = x @ ps["w"] + ps["b"][:, None]
        want = jnp.stack([jnp.sqrt(jnp.mean(y ** 2, (1, 2))) for y in (y0, jnp.sin(jnp.sin(y0)))], 1)
        check(f"jsonl scan entries on {len(devices)} devices", 1e-12 * loose, jnp.array([line["mixed/y/y/rms[step=::2]"] for line in lines]), want)

        try:
            tensy.load(file, plan, log=Path(folder) / "run.npz")
            refused = False
        except AssertionError as e:
            refused = ".jsonl" in str(e)
        assert refused, "a log file that is not .jsonl is not refused"

        bf16_file = Path(folder) / "bf16.plan"
        bf16_file.write_text("*: f32\nmixed/y: storage bf16\n")
        bf16_mod = tensy.load(file, bf16_file)
        bf16_g = jax.jit(jax.grad(lambda p, x: (bf16_mod.mixed(p, x, at, steps=3)[0] ** 2).mean()))(p, x)
        check("bf16 residuals in split VJP", 5e-2, bf16_g, jax.grad(lambda p, x: (theirs(p, x)[0] ** 2).mean())(p, x))

        # Probes: sliced loop probes, chained probes, inside jit and value_and_grad(..., has_aux=True).
        probed = module.mixed.probe("mixed/y/y[step=::2]")
        (out_p, logged) = jax.jit(lambda p, x: probed(p, x, at, steps=4))(p, x)
        y0 = x @ p["w"] + p["b"]
        want_steps = jnp.stack([y0, jnp.sin(jnp.sin(y0))])
        check("sliced loop probe in jit", 1e-13 * loose, logged["mixed/y/y[step=::2]"], want_steps)

        def probed_loss(p, x):
            res, aux = module.mixed.probe("mixed/y/y[step=-1]").probe("mixed/y")(p, x, at, steps=3)
            return (res[0] ** 2).mean(), aux
        (val_p, aux_p), grad_p = jax.jit(jax.value_and_grad(probed_loss, has_aux=True))(p, x)
        want_v, want_g = jax.value_and_grad(lambda p, x: (theirs(p, x)[0] ** 2).mean())(p, x)
        check("probed value_and_grad(has_aux)", 1e-12 * loose, (val_p, grad_p), (want_v, want_g))
        check("chained probe values", 1e-13 * loose, aux_p["mixed/y"], jnp.sin(jnp.sin(jnp.sin(y0))))

        assert module.mixed.probe("mixed/y") is module.mixed.probe("mixed/y"), "a probe compiles again on each call"

        try:
            module.mixed.probe("mixed/missing")(p, x, at, steps=3)
            refused = False
        except AssertionError as e:
            refused = "matches nothing to log" in str(e)
        assert refused, "a probe that leads nowhere is not refused"

        def train(f):
            step = lambda p, _: (lambda v, g: (jax.tree.map(lambda a, b: a - 0.1 * b, p, g), v))(*jax.value_and_grad(lambda p: (f(p, x)[0] ** 2).mean())(p))
            return jax.jit(lambda p: jax.lax.scan(step, p, length=20))(p)
        check("20 steps of training in scan", 1e-12 * loose, train(ours), train(theirs))

def main():
    compare(wide=True)
    compare(wide=False)
    fused()
    failures()
    contract()
    profiles()

if __name__ == "__main__":
    main()
