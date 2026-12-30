"""Compare examples/stardist.tensy with SciPy, PyTorch and Shapely. Run with just stardist."""

import numpy as np
from scipy.ndimage import distance_transform_edt
import shapely
import torch
import torch.nn.functional as F

from bench.compiled import Function, leaves

RAYS = 32

## Share of the largest distance to another label, one nucleus at a time.
def central(label):
    out = np.zeros(label.shape)
    for k in np.unique(label[label > 0]):
        edge = distance_transform_edt(label == k)
        out += edge / edge.max()
    return out

## Walk from each pixel until the label changes, as the StarDist paper and its reference code define it.
def distances(label):
    out = np.zeros((*label.shape, RAYS))
    for h, w in np.argwhere(label > 0):
        for ray, a in enumerate(2 * np.pi * np.arange(RAYS) / RAYS):
            down, right, t, inside = np.sin(a), np.cos(a), 0, True
            while inside:
                t += 1
                y, x = round(h + t * down), round(w + t * right)
                inside = 0 <= y < label.shape[0] and 0 <= x < label.shape[1] and label[y, x] == label[h, w]
            out[h, w, ray] = t - 1 + 0.5 / max(abs(down), abs(right))
    return out

## Two convolutions with relu. Tensy keeps kernels as V U In Out, PyTorch as Out In V U.
def convs(x, k):
    for w, b in [(k["wa"], k["ba"]), (k["wb"], k["bb"])]:
        x = F.relu(F.conv2d(x, w.permute(3, 2, 0, 1), b, padding=1))
    return x

## The network for images of Batch H W.
def net(image, p):
    up = lambda x, skip, k: convs(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), skip], 1), k)
    x1 = convs(image[:, None], p["d1"])
    x2 = convs(F.max_pool2d(x1, 2), p["d2"])
    x3 = convs(F.max_pool2d(x2, 2), p["d3"])
    y3 = up(convs(F.max_pool2d(x3, 2), p["mid"]), x3, p["u3"])
    y1 = up(up(y3, x2, p["u2"]), x1, p["u1"])
    f = F.relu(F.conv2d(y1, p["wf"].permute(3, 2, 0, 1), p["bf"], padding=1)).permute(0, 2, 3, 1)
    return f @ p["ws"] + p["bs"], f @ p["wd"] + p["bd"]

def loss(p, image, sure, dist):
    s, d = net(image, p)
    miss = (sure * (d - dist).abs().mean(-1)).sum() / sure.sum()
    small = ((1 - sure) * d.abs().mean(-1)).mean()
    return F.binary_cross_entropy_with_logits(s, sure) + 0.2 * (miss + 1e-4 * small)

## Corners of a star as x and y.
def corners(y, x, dist):
    a = 2 * np.pi * np.arange(len(dist)) / len(dist)
    return np.stack([x + dist * np.cos(a), y + dist * np.sin(a)], 1)

## Greedy suppression. Overlaps are areas of polygons, or numbers of pixels. Returns the label image.
def suppress(sure, dist, exact):
    order = np.argsort(-sure.ravel(), kind="stable")
    order = order[sure.ravel()[order] > 0.5]
    y, x = np.unravel_index(order, sure.shape)
    stars = shapely.polygons([corners(*c) for c in zip(y, x, dist[y, x])])
    h, w = np.indices(sure.shape)
    masks = np.stack([shapely.contains_xy(s, w, h) for s in stars])
    size = shapely.area(stars) if exact else masks.sum((1, 2))
    left, label, found = np.ones(len(order), bool), np.zeros(sure.shape, int), 0
    for i in range(len(order)):
        if left[i]:
            found += 1
            label[masks[i] & (label == 0)] = found
            shared = shapely.area(shapely.intersection(stars[i], stars)) if exact else (masks[i] & masks).sum((1, 2))
            left &= shared <= 0.4 * np.minimum(size[i], size)
    return label, len(order)

## Give the objects of an image numbers in the order of their first pixels.
def renumber(label):
    _, first, back = np.unique(label, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[back].reshape(label.shape)

def close(name, got, want, most):
    error = np.abs(np.asarray(got) - np.asarray(want)).max() / np.abs(want).max()
    print(f"{name:34} largest relative difference {error:.1e}")
    assert error <= most, name

## Nested dict of tensors with the shapes that `start` gives, but random biases too.
def weights(n, rng):
    normal = lambda *shape: torch.tensor(rng.normal(size=shape) / np.sqrt(np.prod(shape[:-1])), requires_grad=True)
    two = lambda a, b, c: dict(wa=normal(3, 3, a, b), ba=normal(b), wb=normal(3, 3, b, c), bb=normal(c))
    sizes = dict(d1=(1, n, n), d2=(n, 2*n, 2*n), d3=(2*n, 4*n, 4*n), mid=(4*n, 8*n, 4*n), u3=(8*n, 4*n, 2*n), u2=(4*n, 2*n, n), u1=(2*n, n, n))
    p = {name: two(*s) for name, s in sizes.items()}
    return p | dict(wf=normal(3, 3, n, 4*n), bf=normal(4*n), ws=normal(4*n), bs=normal(1)[0].detach().requires_grad_(), wd=normal(4*n, RAYS), bd=normal(RAYS))

def main():
    rng, seeds = np.random.default_rng(0), range(5000, 5006)
    nuclei = Function("stardist emevals muon", "stardist.nuclei", "--static", "size=64", "--f64")
    goal = Function("stardist emevals muon", "stardist.goal", "--f64")
    made = [list(map(np.asarray, nuclei(dict(seed=s)).values())) for s in seeds]
    images, labels = np.stack([m[0] for m in made]), np.stack([m[1] for m in made]).astype(int)
    goals = [list(map(np.asarray, goal(dict(label=l)).values())) for l in labels]
    sure, dist = np.stack([g[0] for g in goals]), np.stack([g[1] for g in goals])
    close("how central pixels are, SciPy", sure, np.stack([central(l) for l in labels]), 1e-12)
    close("distances along the rays", dist, np.stack([distances(l) for l in labels]), 1e-12)

    p = weights(4, rng)
    want = loss(p, *map(torch.tensor, (images, sure, dist)))
    want.backward()
    arrays = {k: {i: x.detach().numpy() for i, x in v.items()} if isinstance(v, dict) else v.detach().numpy() for k, v in p.items()}
    grads = Function("stardist emevals muon", "stardist.loss", "--grad", "p", "--f64")
    got = grads(dict(p=arrays, image=images, goal=dict(sure=sure, dist=dist)))
    value, *back = map(np.asarray, got.values())
    close("loss, PyTorch", value, want.item(), 1e-12)
    pairs = [(x, g.grad.numpy()) for x, g in zip(back, leaves(p).values(), strict=True)]
    worst = max(pairs, key=lambda q: np.abs(q[0] - q[1]).max() / np.abs(q[1]).max())
    close(f"worst of {len(pairs)} gradients, PyTorch", *worst, 1e-9)

    # Pretend to be a network that is not quite right.
    objects = Function("stardist emevals muon", "stardist.objects", "--static", "most=1500", "--f64")
    for image in range(len(sure)):
        s = np.clip(sure[image] + 0.1 * rng.normal(size=sure[image].shape), 0.01, 0.99)
        d = np.maximum(dist[image] * (1 + 0.1 * rng.normal(size=dist[image].shape)), 0.5)
        got = np.asarray(*objects(dict(out=dict(sure=np.log(s / (1 - s)), dist=d))).values())
        pixels, count = suppress(s, d, False)
        areas, _ = suppress(s, d, True)
        assert (renumber(got) == renumber(pixels)).all()
        print(f"{count} candidates, {pixels.max()} objects like Shapely on pixels. Exact areas give {areas.max()} and the same label for {(renumber(areas) == renumber(got)).mean():.1%} of the pixels")


if __name__ == "__main__":
    main()
