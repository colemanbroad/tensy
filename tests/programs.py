"""A small typed grammar for the composition checks. No compiler imports."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from random import Random

import numpy as np


@dataclass(frozen=True)
class Stamp:
    """Call a helper on a permutation of some live spatial indices."""
    axes: str
    ordered: bool
    broadcast: bool
    rename: bool


@dataclass(frozen=True)
class Sum:
    axis: str
    add_back: bool  # x + (sum{i} x) broadcasts the sum back over i.


@dataclass(frozen=True)
class Pair:
    pass


@dataclass(frozen=True)
class AddLength:
    axis: str


@dataclass(frozen=True)
class Program:
    layout: str
    spatial: str
    steps: tuple[Stamp | Sum | Pair | AddLength, ...]

    @property
    def elem(self):
        return "Pair" if Pair() in self.steps else "float"

    @property
    def parents(self):
        if self.layout == "diamond":
            return {"e": "v", "f": "v", "g": "vef"}
        return {} if self.layout == "dense" else {"e": "v"}

    @property
    def axes(self):
        return ("vefg" if self.layout == "diamond" else "ve") + self.spatial

    def reducible(self, live):
        # Keep v as a common observable result, even for empty rows.
        needed = "".join(self.parents.get(a, "") for a in live)
        return [a for a in live if a != "v" and a not in needed]

    def smaller(self):
        # Axis identities survive renaming. Re-rendering fixes uses and
        # helper signatures after deleting a step.
        used = "".join(s.axes if isinstance(s, Stamp) else s.axis
                       for s in self.steps if not isinstance(s, Pair))
        if self.layout == "diamond" and not set("fg").intersection(used):
            yield replace(self, layout="rows")
        for axis in self.spatial:
            if len(self.spatial) > 1 and axis not in used:
                yield replace(self, spatial=self.spatial.replace(axis, ""))
        for i, step in enumerate(self.steps):
            def change(*new):
                return replace(self, steps=self.steps[:i] + new + self.steps[i + 1:])

            # Restoring a reduced child can invalidate a later parent sum.
            restores = isinstance(step, Sum) and not step.add_back
            if not restores or not any(isinstance(s, Sum) and s.axis in self.parents.get(step.axis, "")
                                       for s in self.steps[i + 1:]):
                yield change()
            if isinstance(step, Stamp):
                for flag in ("rename", "broadcast", "ordered"):
                    if getattr(step, flag):
                        yield change(replace(step, **{flag: False}))
                if len(step.axes) > 1:
                    for j in range(len(step.axes)):
                        yield change(replace(step, axes=step.axes[:j] + step.axes[j + 1:]))


def matrix():
    """Exhaust all six switches in the original two-dimensional family."""
    for flags in sorted(product((False, True), repeat=6), key=sum):
        ragged, pair, ordered, broadcast, rename, reverse = flags
        stamp = Stamp("wh" if reverse else "hw", ordered, broadcast, rename)
        yield Program("rows" if ragged else "dense", "hw", (Pair(), stamp) if pair else (stamp,))


def generate(seed, depth=6):
    rng = Random(seed)
    program = Program(rng.choice(("dense", "rows", "uniform", "diamond")),
                      "hwd"[:rng.randint(1, 3)], ())
    live, steps = program.axes, []
    for _ in range(depth):
        spatial = [a for a in live if a in program.spatial]
        rows = [a for a in live if a in "efg"]
        choices = [Stamp, Stamp] if spatial else []
        if rows:
            choices.append(AddLength)
        if Pair() not in steps:
            choices.append(Pair)
        if program.reducible(live):
            choices.extend([Sum, Sum])
        if not choices:
            break
        kind = rng.choice(choices)
        if kind is Stamp:
            order = rng.sample(spatial, rng.randint(1, len(spatial)))
            steps.append(Stamp("".join(order), *(rng.choice([False, True]) for _ in range(3))))
        elif kind is AddLength:
            steps.append(AddLength(rng.choice(rows)))
        elif kind is Sum:
            step = Sum(rng.choice(program.reducible(live)), rng.choice([False, True]))
            if not step.add_back:
                live = live.replace(step.axis, "")
            steps.append(step)
        else:
            steps.append(Pair())
    return replace(program, steps=tuple(steps))


def render(program, *, expanded=False, fault=None, vector_stamp=None):
    """Lower one derivation to Tensy and retain expected local types.

    The expanded form uses scalar fields, explicit coordinates and the input
    lengths. Uniform rows also have an equivalent dense representation.
    """
    helpers, lines, shapes, reads = [], [], {}, []
    names = {a: a for a in program.axes}
    live, values, record = program.axes, ["x"], False

    def axes(group):
        return " ".join(names[a] for a in group)

    def bind(expr):
        var = f"y{len(lines)}"
        lines.append(f"    {var} = {expr}")
        shapes[var] = (set(axes(live).split()), "Pair" if record and not expanded else "float")
        return var

    header = [f"trial(x[{axes(live)}])"]
    for child, parents in program.parents.items():
        header.append(f"    {child} : [{axes(parents)}]int")
    if fault == "parent":
        lines.append("    bad = sum{v} x")

    for i, step in enumerate(program.steps):
        if isinstance(step, Pair):
            record = True
            x, = values
            values = [x, bind(f"2 * {x} + 1")] if expanded else [bind(f"Pair(a={x}, b=2*{x}+1)")]
        elif isinstance(step, AddLength):
            values = [bind(f"{x} + {step.axis}") for x in values]
        elif isinstance(step, Sum):
            axis = names[step.axis]
            if not step.add_back:
                live = live.replace(step.axis, "")
            values = [bind(f"{x} + (sum{{{axis}}} {x})" if step.add_back else f"sum{{{axis}}} {x}")
                      for x in values]
        elif expanded:
            first, *rest = step.axes
            pos = first
            for axis in rest:
                pos = f"({pos} * |{axis}| + {axis})"
            lines.append(f"    weight{i} = for {axes(step.axes)}. {i + 1} + {pos}")
            values = [bind(f"{x} * weight{i} * {first}") for x in values]
        else:
            other = [a for a in live if a not in step.axes]
            prefix = "" if step.broadcast else axes(other) + " "
            group = axes(step.axes)
            formal = "(s)" if step.ordered else group
            pattern = prefix + formal + (" ..." if step.broadcast else "")
            param = f"x : [{pattern}]Pair" if record else f"x[{pattern}]"
            order = "s" if step.ordered else group.replace(" ", ", ")
            position = f"ravel({order})" if step.ordered or len(step.axes) > 1 else f"(for {group}. {group})"
            # Distinct offsets prevent two opposite tuple orders from
            # masking a systematic reversal when their weights multiply.
            if vector_stamp and step.ordered:
                helpers.append(vector_stamp(i, param, group.split()))
            else:
                helpers.append(f"stamp{i}({param}) = x * ({i + 1} + {position})")
            grouped = step.ordered and not vector_stamp
            binding = prefix + f"({group})" if grouped else ""
            if step.rename:
                for a in step.axes:
                    names[a] = f"{a}{i}"
                if fault == "merge" and len(step.axes) > 1:
                    names[step.axes[1]] = names[step.axes[0]]
                    fault = None
                output = axes(step.axes)
                binding += " → " + prefix + (f"({output})" if grouped else output)
            call = f"stamp{i}" + ("{" + binding.strip() + "}" if binding else "")
            y = bind(f"{call}({values[0]})")
            # This length would be a coordinate inside the final sum.
            length = names[step.axes[0]]
            values = [bind(f"{y} * {length}")]
            if step.rename:
                reads.append((len(lines) - 1, length))

    if live != "v":
        live, reduced = "v", axes(live.replace("v", ""))
        values = [bind(f"sum{{{reduced}}} {x}") for x in values]
    lines.append(f"    Pair(a={values[0]}, b={values[1]})" if expanded and record else f"    {values[0]}")
    prelude = ["type Pair", "    a b : float", ""] if record else []
    for helper in helpers:
        prelude.extend([helper, ""])
    start = sum(1 + line.count("\n") for line in prelude) + len(header)
    return "\n".join(prelude + header + lines) + "\n", shapes, [(start + r, a) for r, a in reads]


def inputs(program):
    """Lengths use parent coordinates as keys, in physical input order."""
    sizes = dict(v=3, e=2, h=2, w=3, d=4)
    if program.parents:
        widths = [2, 2, 2] if program.layout == "uniform" else [1, 0, 3]
        sizes["e"] = {(v,): n for v, n in enumerate(widths)}
    if program.layout == "diamond":
        sizes["f"] = {(0,): 2, (1,): 1, (2,): 1}
        sizes["g"] = {(0, 0, 0): 1, (0, 0, 1): 0, (2, 0, 0): 2, (2, 1, 0): 1, (2, 2, 0): 0}
    return {a: sizes[a] for a in program.axes}


def reference(program):
    """Interpret each step on logical cells, without padding or segment IDs."""
    sizes = inputs(program)
    parents = program.parents

    def length(a, axes, point):
        if a not in parents:
            return sizes[a]
        return sizes[a][tuple(point[axes.index(p)] for p in parents[a])]

    def points(axes, point=()):
        if len(point) == len(axes):
            yield point
            return
        for i in range(length(axes[len(point)], axes, point)):
            yield from points(axes, point + (i,))

    live = program.axes
    cells = list(points(live))
    x = (np.arange(len(cells), dtype=np.float32) % 13) + 1
    data = {p: (float(v),) for p, v in zip(cells, x)}
    spatial = tuple(sizes[a] for a in program.spatial)
    x = x.reshape((-1, *spatial) if parents else (sizes["v"], sizes["e"], *spatial))

    def add(a, b):
        return tuple(i + j for i, j in zip(a, b))

    for offset, step in enumerate((*program.steps, Sum(program.axes[1:], False)), start=1):
        if isinstance(step, Pair):
            data = {p: (a, 2*a + 1) for p, (a,) in data.items()}
        elif isinstance(step, AddLength):
            data = {p: tuple(v + length(step.axis, live, p) for v in values)
                    for p, values in data.items()}
        elif isinstance(step, Stamp):
            shape = tuple(sizes[a] for a in step.axes)
            for p, values in data.items():
                pos = np.ravel_multi_index(tuple(p[live.index(a)] for a in step.axes), shape)
                data[p] = tuple(v * (offset + pos) * shape[0] for v in values)
        else:
            kept = "".join(a for a in live if a not in step.axis)
            slots = [live.index(a) for a in kept]
            def project(p):
                return tuple(p[i] for i in slots)
            zero = (0.,) * len(next(iter(data.values())))
            sums = dict.fromkeys(points(kept), zero)
            for p, v in data.items():
                key = project(p)
                sums[key] = add(sums[key], v)
            if step.add_back:
                data = {p: add(v, sums[project(p)]) for p, v in data.items()}
            else:
                live, data = kept, sums
    return x, np.array(list(data.values())).T
