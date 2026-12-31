"""Tell where a program spends its time and memory, by the paths of its .tensy files.

    print(tensy.profile(step, params, x, y))

The step can be any function that JAX can compile, on one or several devices. From a terminal,
`tensy profile --fn loss --grad p --dims b=8,pos=128 gpt2.tensy` does the same with random inputs.
"""

import collections
import functools
import heapq
import json
import os
import re
import sys
import tempfile
import time
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp

COLLECTIVE = re.compile(r"all-gather|all-reduce|all-to-all|reduce-scatter|collective-permute|collective-broadcast")
PRODUCT = re.compile(r"^(dot|convolution)$|cublas|cudnn|dnn_|gemm|matmul|\$conv")
AROUND = ("while", "call", "conditional")  # they run other operations, which have times of their own

# ---- reading what XLA says ----

## The fields of a protocol buffer by number. XLA publishes no Python classes for its own.
def fields(data):
    found, at = collections.defaultdict(list), 0
    def number():
        nonlocal at
        n = shift = 0
        while True:
            byte = data[at]
            at, n, shift = at + 1, n | (byte & 127) << shift, shift + 7
            if byte < 128:
                return n
    while at < len(data):
        key = number()
        if key & 7 == 0:
            found[key >> 3].append(number())
        else:
            size = {1: 8, 2: 0, 5: 4}[key & 7] or number()
            found[key >> 3].append(data[at:at + size])
            at += size
    return found

## The first value of a field, or a default.
def first(message, key, default=b""):
    return message[key][0] if key in message else default

## The names that XLA joined when it merged operations, as in a/(b/c:d) for a/b/c and a/d.
def apart(name):
    at = depth = 0
    for at in range(len(name) - 1, -1, -1) if name.endswith(")") else ():
        depth += (name[at] == ")") - (name[at] == "(")
        if depth == 0:
            break
    parts = [""]
    for c in name[at + 1:-1]:
        depth += (c == "(") - (c == ")")
        if c == ":" and depth == 0:
            parts.append("")
        else:
            parts[-1] += c
    return [x for part in parts for x in apart(name[:at] + part)] if len(parts) > 1 else [name]

## The path of an operation from its name in XLA, such as jit(step)/jvp()/call_exported/loss/gpt2, and whether it is part of the backward pass.
def place(name):
    ours = re.search(r"\bcall_(?:exported|tensy)(?:/(.*?))?(?:/call_tensy.*)?$", name)
    if ours:
        path = [p for p in (ours[1] or "").split("/") if p]
        return tuple(path[path[:1] == ["grad"]:]), path[:1] == ["grad"]
    scopes = [p for p in name.split("/")[:-1] if re.fullmatch(r"[\w.\-]+", p)]  # those that jax.named_scope gives
    return ("JAX", *scopes) if name else (), "transpose(" in name

class Operation:
    """An instruction of the compiled program."""

    def __init__(self, message):
        text = lambda key: first(message, key).decode()
        self.name, self.kind, self.id = text(1), text(2), first(message, 35, 0)
        places = [place(x) for x in apart(first(fields(first(message, 7)), 2).decode())]
        self.back, self.parts = any(back for _, back in places), list(dict.fromkeys(path for path, _ in places))
        self.path = tuple(os.path.commonprefix(self.parts))
        self.packed = lambda key: list(message[key]) if all(type(x) is int for x in message[key]) else varints(b"".join(message[key]))
        self.reads, self.calls, self.does = self.packed(36), self.packed(38), {self.kind, text(28)}
        self.bytes = 0  # of the arrays that it makes

## The numbers of a packed field.
def varints(data):
    out, n, shift = [], 0, 0
    for byte in data:
        n, shift = n | (byte & 127) << shift, shift + 7
        if byte < 128:
            out.append(n)
            n = shift = 0
    return out

## The operations of a compiled program by name. What XLA adds without a path belongs to what it reads.
def operations(module):
    bodies = {first(c, 5, 0): [Operation(fields(i)) for i in c[2]] for c in map(fields, fields(module.as_serialized_hlo_module_proto())[3])}
    ops = {o.id: o for body in bodies.values() for o in body}
    for o in ops.values():
        if o.kind == "fusion" or o.kind.startswith("async"):
            inside = [x for c in o.calls for x in bodies[c]]
            o.does |= {kind for x in inside for kind in x.does}
            named = [x for x in inside if x.path]
            if not o.path and named:
                o.path, o.back, o.parts = named[-1].path, named[-1].back, named[-1].parts
    for o in sorted(ops.values(), key=lambda o: o.id):
        seen, near = set(), collections.deque([o])
        while near and not o.path:
            x = near.popleft()
            if x.path:
                o.path, o.back, o.parts = x.path, x.back, x.parts
            near.extend(ops[i] for i in x.reads if i in ops and i not in seen)
            seen.update(x.reads)
    return {o.name: o for o in ops.values()}

## The bytes of working memory that each operation holds, where each byte counts for the largest value ever stored there.
def workspace(plan, ops):
    held, by_id, buffers = collections.Counter(), {o.id: o for o in ops.values()}, {}
    for b in map(fields, plan[1]):
        o = buffers[first(b, 1, 0)] = by_id.get(first(fields(first(b, 3)), 4, 0))
        if o:
            o.bytes += first(b, 2, 0)
    for block in map(fields, plan[3]):
        if any(first(block, k, 0) for k in (3, 5, 7, 12)):  # of a thread, an argument, a result or a constant
            continue
        parts = sorted((first(p, 2, 0), first(p, 3, 0), first(p, 1, 0)) for p in map(fields, block[9]))
        edges, live, at = sorted({x for start, size, _ in parts for x in (start, start + size)}), [], 0
        for start, end in zip(edges, edges[1:]):
            while at < len(parts) and parts[at][0] <= start:
                heapq.heappush(live, (-parts[at][1], parts[at][0] + parts[at][1], parts[at][2]))
                at += 1
            while live and live[0][1] <= start:
                heapq.heappop(live)
            if live:
                held[buffers.get(live[0][2])] += end - start
    return held

## Where XLA puts the values of a program in memory, from a trace. JAX itself only tells that on a CPU.
def layout(data, ops):
    plane = next(p for p in map(fields, fields(data)[1]) if first(p, 2) == b"/host:metadata")
    for stat in (fields(s) for entry in plane[4] for s in fields(first(fields(entry), 2))[5]):
        program = fields(first(stat, 6))
        made = (fields(i) for body in fields(first(program, 1))[3] for i in fields(body)[2])
        if {(first(i, 1).decode(), first(i, 35, 0)) for i in made} == {(o.name, o.id) for o in ops.values()}:
            return fields(first(program, 3))
    assert False, "the profiler did not say where this program puts its values in memory"

# ---- measuring ----

## The time that each operation takes. Those that run at once on a device share it.
def shares(events):
    edges = sorted((t, on, name) for start, end, name in events for t, on in ((start, 1), (end, 0)))
    took, running, before = collections.Counter(), collections.Counter(), 0
    for t, on, name in edges:
        total = sum(running.values())
        if total and t > before:
            for x, n in running.items():
                took[x] += (t - before) * n / total
        before = t
        running[name] += 1 if on else -1
        if not running[name]:
            del running[name]
    return took

## The part of the time that each operation takes while a function runs, as a mean over devices, and what each holds in memory.
def trace(run, ops, program):
    warnings.filterwarnings("ignore", "builtin type event_stats", DeprecationWarning)
    options = jax.profiler.ProfileOptions()
    options.python_tracer_level = 0
    with tempfile.TemporaryDirectory() as folder:
        with jax.profiler.trace(folder, profiler_options=options):
            total = 1e6 * run()
        data = next(Path(folder).rglob("*.xplane.pb")).read_bytes()
    planes = list(jax.profiler.ProfileData.from_serialized_xspace(data).planes)
    devices = collections.defaultdict(list)
    on_device = [p for p in planes if p.name.startswith("/device:")]
    for plane in on_device or planes:
        for event in (e for line in plane.lines for e in line.events):
            stats = dict(event.stats)
            name = stats.get("hlo_op")
            if name and stats.get("hlo_module") == program and not (name in ops and ops[name].kind in AROUND):
                devices[plane.name, stats.get("device_ordinal")].append((event.start_ns, event.start_ns + event.duration_ns, name))
    assert devices, "the profiler saw no operation of this program"
    took = collections.Counter()
    for events in devices.values():
        for name, ns in shares(events).items():
            took[name] += ns / len(devices)
    return {name: ns / max(total, sum(took.values())) for name, ns in took.items()}, workspace(layout(data, ops), ops)

## Run a function some times. Returns the milliseconds in all, without those for copies of arguments that it gives away.
def repeat(compiled, args, times):
    leaves, tree = jax.tree.flatten(args)
    gone = [x.donated for x in jax.tree.leaves(compiled.args_info[0], is_leaf=lambda x: hasattr(x, "donated"))]
    spent = 0
    for _ in range(times):
        inputs = [jnp.copy(x) if g else x for x, g in zip(leaves, gone, strict=True)]
        jax.block_until_ready(inputs)
        start = time.perf_counter()
        jax.block_until_ready(compiled(*jax.tree.unflatten(tree, inputs)))
        spent += time.perf_counter() - start
    return 1e3 * spent

## Compile a function, run it and say where its time and memory go. The arguments stay usable.
def profile(f, *args):
    compiled = (f if hasattr(f, "lower") else jax.jit(f)).lower(*args).compile()
    repeat(compiled, args, 2)
    times = min(100, max(3, int(500 / repeat(compiled, args, 1))))
    module = compiled.runtime_executable().hlo_modules()[0]
    ops = operations(module)
    ms = repeat(compiled, args, times) / times
    return Profile(ops, ms, *trace(lambda: repeat(compiled, args, times), ops, module.name), compiled.memory_analysis())

# ---- showing ----

## Bytes with a unit.
def size(n):
    power = min(3, max(0, n.bit_length() - 1) // 10)
    n /= 1024**power
    return f"{n:.{max(0, 2 - len(str(int(n))) + 1) if power else 0}f} {('B', 'KiB', 'MiB', 'GiB')[power]}"

class Profile:
    """Milliseconds and bytes of each path. Print it to see them."""

    def __init__(self, ops, ms, took, held, stats):
        self.ms, self.idle, self.stats = ms, ms * (1 - sum(took.values())), stats
        self.forward, self.backward, self.bytes = (collections.Counter() for _ in range(3))
        self.products, self.moves = 0, collections.defaultdict(lambda: [0, 0])
        for name, part in took.items():
            o = ops.get(name)
            path, back, does, parts = (o.path, o.back, o.does, o.parts) if o else ((), False, (), ())
            (self.backward if back else self.forward)[path or ("other",)] += part * ms
            kinds = {m[0] for x in (*does, name) if (m := COLLECTIVE.search(x))}
            self.products += part * ms * (not kinds and any(PRODUCT.search(x) for x in does))
            for kind in kinds:
                at = self.moves[kind, ", ".join("/".join(p) for p in parts) or "other", back]
                at[0], at[1] = at[0] + part * ms / len(kinds), at[1] + (o.bytes if o else 0)
        for o, n in held.items():
            self.bytes[o and o.path or ("other",)] += n

    def __repr__(self):
        s = self.stats
        moved = sum(ms for ms, _ in self.moves.values())
        rest = self.ms - self.products - moved - self.idle
        parts = {"products": self.products, "communication": moved, "other operations": rest, "between operations": self.idle}
        lines = [f"{self.ms:.3g} ms per call: " + ", ".join(f"{k} {x / self.ms:.0%}" for k, x in parts.items()),
                 f"memory: arguments {size(s.argument_size_in_bytes)}, results {size(s.output_size_in_bytes)}, in between {size(s.temp_size_in_bytes)}", "",
                 "  share    forward   backward     memory  path"]
        paths = {p for c in (self.forward, self.backward, self.bytes) for p in c}
        below = lambda c, path: sum(x for p, x in c.items() if p[:len(path)] == path)
        cost = functools.cache(lambda path: tuple(below(c, path) for c in (self.forward, self.backward, self.bytes)))
        most = max(1, sum(self.bytes.values()))
        def show(path, name, depth):
            next = {p[:len(path) + 1] for p in paths if len(p) > len(path) and p[:len(path)] == path}
            same = [p for p in next if sum(cost(path)[:2]) - sum(cost(p)[:2]) < 0.01 * self.ms and cost(path)[2] - cost(p)[2] < 0.01 * most]
            if path and same:
                return show(same[0], f"{name}/{same[0][-1]}", depth)
            if path:
                fwd, bwd, held = cost(path)
                if fwd + bwd < 0.01 * self.ms and held < 0.01 * most:
                    return
                lines.append(f"{(fwd + bwd) / self.ms:7.1%} {fwd:7.3g} ms {bwd:7.3g} ms {size(held):>10}  {'  ' * depth}{name}")
            for p in sorted(next, key=lambda p: -sum(cost(p)[:2])):
                show(p, p[-1], depth + bool(path))
        show((), "", 0)
        if self.moves:
            lines += ["", "between devices:"]
        for (kind, what, back), (ms, n) in sorted(self.moves.items(), key=lambda x: -x[1][0]):
            lines.append(f"{ms / self.ms:7.1%} {ms:7.3g} ms {size(n):>10}  {kind} for {'the backward pass of ' * back}{what}")
        return "\n".join(lines)

# ---- the command ----

## Random numbers for an input. Whole numbers are 0, which is a position in every array.
def sample(x, key):
    return jax.random.normal(key, x.shape, x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else jnp.zeros(x.shape, x.dtype)

def main():
    import tensy
    options = {"--gpu": jax.default_backend() != "cpu", "--cudnn": tensy.fuses(), "--i32": "--f64" not in sys.argv, "--fn=main": not any(re.match("--?fn", a) for a in sys.argv)}
    jax.config.update("jax_enable_x64", "--f64" in sys.argv)
    info = json.loads(tensy.tensy("hlo", "--json", *(k for k, on in options.items() if on), *sys.argv[1:]))
    program = tensy.Program._from_bundle("tensy", info)
    keys = jax.random.split(jax.random.key(0), max(1, len(program.ins)))
    inputs = {k: sample(x, key) for (k, x), key in zip(program.ins.items(), keys)}
    print(profile(program, inputs))

if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        sys.exit(str(e))
