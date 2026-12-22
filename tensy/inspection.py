"""Optional compiled-run information for hovers. Opening a file never invokes the compiler."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path


@lru_cache(maxsize=64)
def _digest(text):
    return sha256(text.encode()).hexdigest()


def _stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


@lru_cache(maxsize=8)
def _read(path, stamp):
    report = json.loads(path.read_bytes())
    sites = defaultdict(list)
    for b in report["Bindings"]:
        sites[b["Source"], b["Line"] - 1, b["Col"], b["Name"]].append(b)
    return report, sites


@lru_cache(maxsize=16)
def _policy_digest(path, stamp):
    return sha256(path.read_bytes()).hexdigest()


def _current(report, sources, folder):
    for path, digest in report["Inputs"].items():
        if path in sources:
            if _digest(sources[path]) != digest:
                return False
        elif path in (report["PrecisionFile"], report["ScheduleFile"]):
            # Never follow arbitrary paths from a workspace JSON file. External
            # policy origins describe the saved run only.
            policy = Path(path)
            if policy.parent == folder and policy.suffix in (".prec", ".sched"):
                if policy.is_symlink() or _policy_digest(policy, _stamp(policy)) != digest:
                    return False
        else:
            return False
    return True


def _origin(filename, line, default):
    return f"{Path(filename).name}:{line}" if line else default


def _describe(report, binding):
    dtype = binding["DType"]
    dims = binding["Dims"] or []
    axes = binding["Axes"] or []
    description = [binding["Context"]]
    if dtype:
        shape = " ".join(f"{axis}={size}" for axis, size in zip(axes, dims))
        description.append(f"[{shape}] {dtype}" if shape else dtype)
    if not dtype or dtype in ("bf16", "f32", "f64"):
        mode = binding["Mode"]
        settings = ("Storage",) if binding["StorageOnly"] else ("Storage", "Compute", "Accumulate")
        for key in settings:
            source = _origin(report["PrecisionFile"], mode["Lines"][key], "host default")
            description.append(f"{key:<12} {mode[key]:<5} {source}")
    return "\n".join(description)


def inspection_hover(analysis, path, row, col):
    folder = Path(path).parent
    snapshot = folder / ".tensy-inspect.json"
    try:
        report, sites = _read(snapshot, _stamp(snapshot))
        match = analysis.symbols.at(path, row, col)
        if not match:
            return ""
        loc, symbol = match
        bindings = sites.get((*symbol.definition[:3], symbol.name))
        if not bindings:
            return ""
        if symbol.kind == "func" and loc != symbol.definition:
            bindings = [b for b in bindings if (b.get("Caller"), b.get("CallLine"), b.get("CallCol", 0))
                        == (path, row + 1, loc[2])]
        if not bindings or not _current(report, analysis.sources, folder):
            return ""
        blocks = list(dict.fromkeys(_describe(report, b) for b in bindings))
        shown = blocks[:4]
        if len(blocks) > len(shown):
            shown.append(f"{len(blocks) - len(shown)} more contexts in the snapshot")
        if symbol.kind == "func" and symbol.name == report["Entry"]:
            schedule = []
            for setting, decision in report["Schedule"].items():
                source = _origin(report["ScheduleFile"], decision["Line"], "run default")
                schedule.append(f"{setting:<16} {decision['Value']}  {source}")
            shown.append("\n".join(schedule))
        # Keep paths, names and values in a plain code block.
        body = "\n\n".join(shown).replace("`", "'")
        return "\n\n**Compiled snapshot**\n\n```text\n" + body + "\n```"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        # An absent or partially written snapshot must not break static hovers.
        return ""
