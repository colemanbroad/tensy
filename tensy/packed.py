"""Host layout construction for generated JAX programs."""


def _derived_axes(parents, selections):
    # A later gather can select a previous result, even reducing its
    # number of parents. Sort within each selection, preserving data flow.
    derived = {}
    for plan in selections:
        for src, dst in sorted(plan[3], key=lambda pair: len(parents[pair[1]])):
            derived.setdefault(dst, (src, plan))
    return derived


def _pack_dag(lengths, order, *, parents, spaces, projections, coordinates, reads,
              selections=(), selectors=None, gathers=(), starts=()):
    """Build the requested projections in a topological order before JIT.

    A root length is a scalar. Child lengths are flat vectors over the
    parent space, in the same order as the data. Only requested maps and
    shape information need to reach the device.
    """
    import numpy as np

    derived = _derived_axes(parents, selections)
    inputs = [a for a in parents if a not in derived]
    if set(lengths) != set(inputs):
        raise ValueError(f"expected lengths for {tuple(inputs)}")
    if order is None:
        # Parent sets contain every ancestor, so cardinality is a valid rank.
        order = sorted(inputs, key=lambda a: len(parents[a]))
    order = tuple(order)
    if len(order) != len(inputs) or set(order) != set(inputs):
        raise ValueError("order must name each packed index once")
    # Selected spaces may use a different traversal from their sources.
    order += tuple(derived)
    for i, axis in enumerate(order):
        if not set(parents[axis]).issubset(order[:i]):
            raise ValueError(f"order must place parents before '{axis}'")

    def ordered(axes):
        return tuple(a for a in order if a in axes)

    # Each prefix has its own offsets. In (a,b,c), the same c lengths are
    # used once per (a,b), whereas in (a,c) they are used just once per a.
    offsets = {}
    owners = {}
    sizes = {(): 1}
    limit = np.iinfo(np.int32).max

    def project(source, target):
        # Walk back to the shared prefix. Keep only coordinates needed
        # to descend the other branch, then rank them in target order.
        coords = {}
        rank = None
        while source != target[:len(source)]:
            parent = owners[source] if rank is None else owners[source][rank]
            if source[-1] in target:
                if rank is None:
                    rank = np.arange(sizes[source], dtype=np.int32)
                coords[source[-1]] = rank - offsets[source][parent]
            rank = parent
            source = source[:-1]
        for i in range(len(source), len(target)):
            rank = offsets[target[:i + 1]][rank] + coords[target[i]]
        return rank

    def build(axes):
        if axes in sizes:
            return
        prefix, axis = axes[:-1], axes[-1]
        build(prefix)
        ps = ordered(parents[axis])
        if not set(ps).issubset(prefix):
            raise ValueError(f"missing parent of '{axis}' in {axes}")
        build(ps)
        counts = values[axis].reshape(-1)
        if ps != prefix:
            counts = counts[project(prefix, ps)]
        ends = np.cumsum(counts, dtype=np.int64)
        size = int(ends[-1]) if ends.size else 0
        if size > limit:
            raise ValueError(f"packed space {axes} exceeds int32")
        starts = (ends - counts).astype(np.int32)
        offsets[axes] = starts
        sizes[axes] = size
        owners[axes] = np.repeat(np.arange(sizes[prefix], dtype=np.int32), counts)

    def ranks(space, subspace):
        build(subspace)
        if space == subspace:
            return np.arange(sizes[space], dtype=np.int32)
        if not subspace:
            return np.zeros(sizes[space], dtype=np.int32)
        return project(space, subspace)

    def metadata(spaces, projections, coordinates, reads, starts):
        # Selector stages and the final kernel share the same prefix tables.
        # Zero-width arrays carry static segment counts without storing values.
        shapes = {}
        for key in spaces:
            axes = ordered(key)
            build(axes)
            shapes[key] = np.empty((sizes[axes], 0), dtype=np.uint8)
        maps = {(src, dst): project(ordered(src), ordered(dst)) for src, dst in projections}
        coords = {}
        for axis in coordinates:
            axes = ordered(parents[axis]) + (axis,)
            coords[axis] = np.arange(sizes[axes], dtype=np.int32) - offsets[axes][owners[axes]]
        return dict(starts={a: offsets[ordered(parents[a]) + (a,)] for a in starts},
                    shapes=shapes, projections=maps, coordinates=coords,
                    lengths={a: values[a] for a in reads})

    picks = {}

    def substitute(source, dest, plan):
        # Unrank each destination coordinate, replace the chosen axis,
        # then rank in source order. This also selects descendant lengths.
        axis, name, pick_axes, renames = plan
        rename = dict(renames)
        build(source)
        build(dest)
        ps = ordered(pick_axes)
        build(ps)
        if name not in picks:
            selector = selectors[name]
            pick = np.asarray(selector(metadata) if callable(selector) else selector)
            expected = (sizes[ps],) if ps else ()
            limits = values[axis].reshape(-1)[ranks(ps, ordered(parents[axis]))]
            if (pick.shape != expected or (pick.size and pick.dtype.kind not in 'iu')
                    or np.any(pick < 0) or np.any(pick.reshape(-1) >= limits)):
                raise ValueError(f"expected valid '{axis}' coordinates of shape {expected} for '{name}'")
            picks[name] = pick.astype(np.int32)
        # Matching innermost axes preserve each complete local block.
        # Compute the displacement once per block, including empty ones.
        if (source[-1] != axis and dest and dest[-1] not in ps
                and rename.get(source[-1], source[-1]) == dest[-1]):
            outer = substitute(source[:-1], dest[:-1], plan)
            shift = offsets[source][outer] - offsets[dest]
            return np.arange(sizes[dest], dtype=np.int32) + shift[owners[dest]]
        if source == (axis,) and dest == ps:
            return picks[name].reshape(-1)
        rank = np.zeros(sizes[dest], dtype=np.int32)
        for i, a in enumerate(source):
            if a == axis:
                coord = picks[name].reshape(-1)[ranks(dest, ps)]
            else:
                b = rename.get(a, a)
                local = ordered(parents[b]) + (b,)
                ids = ranks(dest, local)
                coord = ids - offsets[local][owners[local][ids]]
            rank = offsets[source[:i + 1]][rank] + coord
        return rank

    values = {}
    for axis in order:
        ps = ordered(parents[axis])
        build(ps)
        if axis in derived:
            src, plan = derived[axis]
            ids = substitute(ordered(parents[src]), ps, plan)
            n = values[src].reshape(-1)[ids].reshape((sizes[ps],) if ps else ())
        else:
            n = np.asarray(lengths[axis])
        expected = (sizes[ps],) if ps else ()
        if (n.shape != expected or (n.size and n.dtype.kind not in "iu")
                or np.any(n < 0) or np.any(n > limit)):
            raise ValueError(f"expected nonnegative int32 lengths of shape {expected} for '{axis}'")
        values[axis] = n.astype(np.int32)

    result = metadata(spaces, projections, coordinates, reads, starts)
    indices = [substitute(ordered(src), ordered(dst), plan) for src, dst, plan in gathers]
    result.update(gathers=indices, selectors=picks)
    return result
