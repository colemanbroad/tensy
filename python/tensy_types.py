"""What a .tensy file says about its functions and types, for the bridges to JAX and PyTorch."""

from dataclasses import dataclass

@dataclass(frozen=True)
class Index:
    name: str
    tag: str  # such as Channel, or ""
    meaning: str  # the comment of the index block, or ""
    length: int | None  # None if it depends on the call

@dataclass(frozen=True)
class Array:
    """An input, a result or a field. It prints as in a signature."""
    indices: tuple[Index, ...]
    type: str  # float, int, bool, &i for positions along i, or random for the seed of random numbers
    within: str  # the input and the index that say how many positions there are, such as table.word, or ""

    def __repr__(self):
        shape = " ".join(i.name if i.length is None else f"{i.name}<{i.length}" for i in self.indices)
        return f"[{shape}]{self.type}" if self.indices else self.type

    ## Stop if an argument has another type. As inside Tensy, an int also works as a float, and nothing else does.
    def accept(self, name, kind):
        b1 = kind == self.type
        b2 = kind == "int" and self.type != "bool"
        assert b1 or b2, f"{name} should be {'int' if self.type == 'random' else self}, but this is {kind}"

    ## Stop if positions from low to high do not all lie among those of an index.
    def hold(self, name, low, high, count):
        assert 0 <= low and high < count, f"{name} holds positions along '{self.type[1:]}', which go from 0 to {count - 1}, but has {low if low < 0 else high}"

## Arrays by path, from what `tensy shapes --json` says about them.
def arrays(found):
    index = lambda i: Index(i["Name"], i["Tag"], i["Meaning"], i["Length"] or None)
    return {x["Path"]: Array(tuple(map(index, x["Indices"])), x["Type"], x["Within"]) for x in found}

## Group dotted paths such as out_1.w into nested dicts.
def tree_from_paths(found):
    top = {}
    for path, x in found.items():
        *above, last = path.split(".")
        at = top
        for name in above:
            at = at.setdefault(name, {})
        at[last] = x
    return top

class Signature:
    """What a function takes and returns, by paths such as w.k and out_1."""

    def __init__(self, info):
        self.name, self.text, self.doc, self.order = info["Name"], info["Text"], info["Doc"], info["Order"]
        self.inputs, self.results = arrays(info["Inputs"]), arrays(info["Results"])
        self.params = tuple(dict.fromkeys(path.split(".")[0] for path in self.inputs))

    ## The arguments by parameter. Python sees the axes of a result only in order, so the signature has to give one.
    def bind(self, args, named):
        assert not self.order, f"Python would see the results of {self.name} without the names of their indices. Give them an order in the signature: {self.name}(…) {self.order}"
        found = dict(zip(self.params, args)) | named
        assert len(args) <= len(self.params) and found.keys() == set(self.params), f"{self.name} takes {', '.join(self.params)}"
        return found

    ## Whether a parameter is a whole number that can set lengths.
    def sets_lengths(self, param):
        return param in self.inputs and self.inputs[param].type == "int" and not self.inputs[param].indices

    ## Stop if arguments have other paths or types than the signature says. kind tells the type of an array.
    def check(self, found, kind):
        for path, x in found.items():
            assert path in self.inputs, f"{self.name} has no input {path}. Its signature is {self.text}"
            self.inputs[path].accept(f"{path} of {self.name}", kind(x))
        for path in self.inputs:
            b1 = path in found or self.sets_lengths(path)
            assert b1, f"{self.name} needs {path} : {self.inputs[path]}"

class Type:
    """A record of a .tensy file."""

    ## empty(type, shape) makes an array without numbers.
    def __init__(self, info, empty):
        self.name, self.doc, self.fields, self.empty = info["Name"], info["Doc"], arrays(info["Fields"]), empty

    def __repr__(self):
        return "\n".join([f"type {self.name}", *(f"    {path} : {x}" for path, x in self.fields.items())])

    ## Every field as an array without numbers, given the length of each index, as in net.Weights.shapes(dim=64, c=8).
    ## A path in front of an index, as in {"enc.blocks.l": 12}, limits a length to the fields below it. The longest one wins.
    def shapes(self, **lengths):
        used = set()
        def length(path, i):
            if i.length is not None:
                return i.length
            fits = [k for k in lengths if k.rpartition(".")[2] == i.name and f"{path}.".startswith(k.removesuffix(i.name))]
            assert fits, f"{self.name}.shapes needs the length of '{i.name}' in {path} : {self.fields[path]}"
            used.add(max(fits, key=len))
            return lengths[max(fits, key=len)]
        found = {path: self.empty(x.type, tuple(length(path, i) for i in x.indices)) for path, x in self.fields.items()}
        assert used == lengths.keys(), f"{self.name} has no use for the length of {', '.join(lengths.keys() - used)}"
        return tree_from_paths(found)
