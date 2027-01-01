"""Check the PyTorch bridge against native PyTorch, with autograd and zero JAX dependency.

Run with: just torch-bridge
"""

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "python")
import tensy_torch as tensy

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

def max_rel_err(got, want):
    a = tensy.flat(got)
    b = tensy.flat(want)
    assert a.keys() == b.keys(), f"{a.keys()} != {b.keys()}"
    return max(float((a[k] - b[k]).abs().max() / b[k].abs().max().clamp(min=1e-12)) for k in a)

def check(name, limit, got, want):
    err = max_rel_err(got, want)
    print(f"{name:38} largest relative difference {err:.1e}")
    assert err < limit, f"{name} differs from PyTorch ({err:.2e} >= {limit:.2e})"

def make_gpt2(dtype, b=4, pos=16, dim=32, h=4, f=64, vo=64, l=3):
    g = torch.Generator().manual_seed(0)
    normal = lambda *s: (0.2 * torch.randn(*s, generator=g, dtype=dtype))
    c = dim // h
    norm = lambda *lead: {"g": 1 + normal(*lead, dim), "sh": normal(*lead, dim)}
    p = {
        "we": normal(vo, dim),
        "wp": normal(pos, dim),
        "nf": norm(),
        "bl": {
            "n1": norm(l),
            "n2": norm(l),
            "at": {"w": normal(l, 3, dim, h, c), "bw": normal(l, 3, h, c), "u": normal(l, h, c, dim), "bu": normal(l, dim)},
            "ff": {"wa": normal(l, dim, f), "ba": normal(l, f), "wb": normal(l, f, dim), "bb": normal(l, dim)},
        },
    }
    tk = torch.randint(0, vo, (b, pos), generator=g, dtype=torch.int64)
    y = torch.randint(0, vo, (b, pos), generator=g, dtype=torch.int64)
    return p, tk, y

def torch_gpt2_loss(p, tk, y):
    def ln(x, g, sh):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return g * (x - mean) / torch.sqrt(var + 1e-5) + sh

    x = p["we"][tk] + p["wp"]
    l = p["bl"]["at"]["w"].shape[0]
    pos = x.shape[1]
    mask = torch.tril(torch.ones(pos, pos, dtype=torch.bool))
    for i in range(l):
        h1 = ln(x, p["bl"]["n1"]["g"][i], p["bl"]["n1"]["sh"][i])
        z = torch.einsum("bpd,jdhc->bpjhc", h1, p["bl"]["at"]["w"][i]) + p["bl"]["at"]["bw"][i]
        q, k, v = z[:, :, 0], z[:, :, 1], z[:, :, 2]
        c = q.shape[-1]
        sc = torch.einsum("bphc,bqhc->bhpq", q, k) / math.sqrt(c)
        sc = sc.masked_fill(~mask, float("-inf"))
        a = torch.softmax(sc, dim=-1)
        out = torch.einsum("bhpq,bqhc->bphc", a, v)
        r = x + torch.einsum("bphc,hcd->bpd", out, p["bl"]["at"]["u"][i]) + p["bl"]["at"]["bu"][i]
        h2 = ln(r, p["bl"]["n2"]["g"][i], p["bl"]["n2"]["sh"][i])
        ff = F.gelu(h2 @ p["bl"]["ff"]["wa"][i] + p["bl"]["ff"]["ba"][i], approximate="tanh")
        x = r + ff @ p["bl"]["ff"]["wb"][i] + p["bl"]["ff"]["bb"][i]
    logits = ln(x, p["nf"]["g"], p["nf"]["sh"]) @ p["we"].T
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

def make_unet(dtype, b=2, p=32, c=2, k=3, ws=(8, 12, 16, 16, 16)):
    g = torch.Generator().manual_seed(1)
    normal = lambda *s: (0.2 * torch.randn(*s, generator=g, dtype=dtype))
    def conv(a, b_):
        return {"wa": normal(3, a, b_), "wb": normal(3, b_, b_), "ga": 1 + normal(b_), "sa": normal(b_), "gb": 1 + normal(b_), "sb": normal(b_)}
    w = {"inc": conv(c, ws[0]), "wo": normal(ws[0], k), "bo": normal(k)}
    below = ws[4]
    for i in range(1, 5):
        skip = ws[4 - i]
        w[f"d{i}"] = conv(ws[i - 1], ws[i])
        w[f"u{i}"] = {"wt": normal(2, below, skip), "bt": normal(skip), "k": conv(2 * skip, skip)}
        below = skip
    return w, normal(b, p, c), normal(b, p, k)

def torch_unet_loss(w, x, y):
    def conv1d(t, kw):
        # t: [b, p, c], kw: [u, c, c']
        return F.conv1d(t.transpose(1, 2), kw.permute(2, 1, 0), padding=1).transpose(1, 2)
    def bnrelu(t, g, sh):
        mean = t.mean(dim=(0, 1), keepdim=True)
        var = ((t - mean) ** 2).mean(dim=(0, 1), keepdim=True)
        return F.relu(g * (t - mean) / torch.sqrt(var + 1e-5) + sh)
    def dconv(t, k):
        h = bnrelu(conv1d(t, k["wa"]), k["ga"], k["sa"])
        return bnrelu(conv1d(h, k["wb"]), k["gb"], k["sb"])
    def down(t, k):
        pooled = F.max_pool1d(t.transpose(1, 2), 2).transpose(1, 2)
        return dconv(pooled, k)
    def up(t, skip, k):
        # upconv: (t *c wt){(p r) -> p'}
        fine = torch.einsum("bpc,rcd->bprd", t, k["wt"]).reshape(t.shape[0], t.shape[1] * 2, -1) + k["bt"]
        return dconv(torch.cat([skip, fine], dim=-1), k["k"])

    x1 = dconv(x, w["inc"])
    x2 = down(x1, w["d1"])
    x3 = down(x2, w["d2"])
    x4 = down(x3, w["d3"])
    x5 = down(x4, w["d4"])
    y4 = up(x5, x4, w["u1"])
    y3 = up(y4, x3, w["u2"])
    y2 = up(y3, x2, w["u3"])
    y1 = up(y2, x1, w["u4"])
    pred = y1 @ w["wo"] + w["bo"]
    return ((pred - y) ** 2).mean()

def clone_req_grad(tree):
    if isinstance(tree, dict):
        return {k: clone_req_grad(v) for k, v in tree.items()}
    return tree.detach().clone().requires_grad_(True)

def grads_of(tree):
    if isinstance(tree, dict):
        return {k: grads_of(v) for k, v in tree.items()}
    return tree.grad

def torch_mixed(p, x, at, steps):
    y = x @ p["w"] + p["b"]
    for _ in range(steps):
        y = torch.sin(y)
    return y[torch.arange(x.shape[0]), at], at + 1, {"w": 2 * p["w"], "b": p["b"] ** 2}

def run_suite(dtype):
    label = "float64" if dtype == torch.float64 else "float32"
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    print(f"=== {label} ===")

    # 1. GPT-2 forward + backward through autograd.
    p0, tk, y = make_gpt2(dtype)
    p_t, p_ref = clone_req_grad(p0), clone_req_grad(p0)
    gpt2_mod = tensy.load("examples/gpt2.tensy")
    loss_t = gpt2_mod.loss(p_t, tk, y)
    loss_t.backward()
    loss_ref = torch_gpt2_loss(p_ref, tk, y)
    loss_ref.backward()
    check("gpt2 loss + grads", tol, {"loss": loss_t.detach(), "g": grads_of(p_t)}, {"loss": loss_ref.detach(), "g": grads_of(p_ref)})

    # 2. U-Net forward + backward through autograd.
    w0, x, yt = make_unet(dtype)
    w_t, w_ref = clone_req_grad(w0), clone_req_grad(w0)
    unet_mod = tensy.load("examples/unet.tensy")
    uloss_t = unet_mod.loss(w_t, x, yt)
    uloss_t.backward()
    uloss_ref = torch_unet_loss(w_ref, x, yt)
    uloss_ref.backward()
    check("unet loss + grads", tol, {"loss": uloss_t.detach(), "g": grads_of(w_t)}, {"loss": uloss_ref.detach(), "g": grads_of(w_ref)})

    # 3. Non-scalar composed layer, partial grad_outputs, no_grad, plans, probes, Adam step.
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "mixed.tensy"
        src.write_text(PROGRAM)
        mod = tensy.load(src)
        g = torch.Generator().manual_seed(2)
        p_init = {"w": torch.randn(2, 3, generator=g, dtype=dtype), "b": torch.randn(3, generator=g, dtype=dtype)}
        x_in = torch.randn(5, 2, generator=g, dtype=dtype)
        at = torch.randint(0, 3, (5,), generator=g, dtype=torch.int64)

        # no_grad forward-only + 0-input function
        with torch.no_grad():
            check("no inputs", 1e-7, mod.none(), torch.tensor([1.0, 2.0]))
            out_ng = mod.mixed(p_init, x_in, at, steps=3)
            ref_ng = torch_mixed(p_init, x_in, at, 3)
            check("no_grad multi-output", tol, {"a": out_ng[0], "b": out_ng[1].to(dtype), "c": out_ng[2]}, {"a": ref_ng[0], "b": ref_ng[1].to(dtype), "c": ref_ng[2]})

        # Both passes draw the same numbers, which depend only on the seed.
        noises = []
        for seed in 1, torch.tensor(1), 2:
            x_t = x_in.clone().requires_grad_(True)
            value = mod.noisy(x_t, seed)
            value.backward()
            check(f"noise in the backward pass, seed {int(seed)}", tol, (x_in * x_t.grad).sum(), value.detach())
            noises.append(x_t.grad)
        assert torch.equal(noises[0], noises[1]) and max_rel_err(noises[0], noises[2]) > 0.1, "noise does not follow the seed"

        # Partial output loss (grad_outputs has None for unused outputs)
        p_t, p_ref = clone_req_grad(p_init), clone_req_grad(p_init)
        x_t, x_ref = x_in.clone().requires_grad_(True), x_in.clone().requires_grad_(True)
        (y_t, _, _), (y_r, _, _) = mod.mixed(p_t, x_t, at, steps=3), torch_mixed(p_ref, x_ref, at, 3)
        (y_t ** 2).mean().backward()
        (y_r ** 2).mean().backward()
        check("partial-output backward", tol, {"p": grads_of(p_t), "x": x_t.grad}, {"p": grads_of(p_ref), "x": x_ref.grad})

        # Full multi-output backward (including record output)
        p_t, p_ref = clone_req_grad(p_init), clone_req_grad(p_init)
        y_t, _, q_t = mod.mixed(p_t, x_in, at, steps=3)
        y_r, _, q_r = torch_mixed(p_ref, x_in, at, 3)
        (y_t.sin().sum() + q_t["w"].cos().sum() + q_t["b"].sum()).backward()
        (y_r.sin().sum() + q_r["w"].cos().sum() + q_r["b"].sum()).backward()
        check("full multi-output backward", tol, grads_of(p_t), grads_of(p_ref))

        # A plan that recomputes a loop and logs from it, without changing the return type
        sched = Path(folder) / "mixed.plan"
        sched.write_text("mixed/y: recompute\nmixed/y/y[step=::2]: log rms\n")

        # Omitting log= when a plan has log lines is an error
        try:
            tensy.load(src, sched).mixed(p_init, x_in, at, steps=3)
            refused = False
        except AssertionError as e:
            refused = "log=" in str(e)
        assert refused, "a plan with log lines and no log= sink is not refused"

        entries = []
        remat = tensy.load(src, sched, log=entries.append)
        p_t, p_ref = clone_req_grad(p_init), clone_req_grad(p_init)
        out = remat.mixed(p_t, x_in, at, steps=3)
        (out[0] ** 2).mean().backward()
        (torch_mixed(p_ref, x_in, at, 3)[0] ** 2).mean().backward()
        y0 = x_in @ p_init["w"] + p_init["b"]
        sizes = torch.stack([y.square().mean().sqrt() for y in (y0, torch.sin(torch.sin(y0)))])
        assert len(entries) == 1, f"expected 1 log entry, got {len(entries)}"
        check("recompute and log callback in a plan", tol, {"g": grads_of(p_t), "s": entries[0]["mixed/y/y/rms[step=::2]"]}, {"g": grads_of(p_ref), "s": sizes})

        # Direct-to-disk .jsonl logging in both no_grad and autograd paths
        log_file = Path(folder) / "run.jsonl"
        disk = tensy.load(src, sched, log=log_file)
        with torch.no_grad():
            disk.mixed(p_init, x_in, at, steps=3)
        p_t = clone_req_grad(p_init)
        (disk.mixed(p_t, x_in, at, steps=3)[0] ** 2).mean().backward()
        lines = [json.loads(line) for line in log_file.read_text().splitlines()]
        assert len(lines) == 2, f"expected 2 jsonl lines, got {len(lines)}"
        check("jsonl disk log values", tol, torch.tensor(lines[0]["mixed/y/y/rms[step=::2]"], dtype=dtype), sizes)

        # bf16 storage residuals through split VJP
        prec = Path(folder) / "bf16.plan"
        prec.write_text("*: f32\nmixed/y: storage bf16\n")
        bf16_mod = tensy.load(src, prec)
        p_t, p_ref = clone_req_grad(p_init), clone_req_grad(p_init)
        (bf16_mod.mixed(p_t, x_in, at, steps=3)[0] ** 2).mean().backward()
        (torch_mixed(p_ref, x_in, at, 3)[0] ** 2).mean().backward()
        check("bf16 split residuals backward", 5e-2, grads_of(p_t), grads_of(p_ref))

        # Probes (sliced loop probe + chained probe + backward + a path that leads nowhere)
        p_t, p_ref = clone_req_grad(p_init), clone_req_grad(p_init)
        (res_p, logged) = mod.mixed.probe("mixed/y/y[step=::2]").probe("mixed/y")(p_t, x_in, at, steps=4)
        (res_p[0] ** 2).mean().backward()
        (torch_mixed(p_ref, x_in, at, 4)[0] ** 2).mean().backward()
        y0 = x_in @ p_init["w"] + p_init["b"]
        check("sliced loop probe + backward", tol, {"g": grads_of(p_t), "s": logged["mixed/y/y[step=::2]"], "y": logged["mixed/y"]},
              {"g": grads_of(p_ref), "s": torch.stack([y0, torch.sin(torch.sin(y0))]), "y": torch.sin(torch.sin(torch.sin(torch.sin(y0))))})

        try:
            mod.mixed.probe("mixed/missing")(p_init, x_in, at, steps=3)
            refused = False
        except AssertionError as e:
            refused = "matches nothing to log" in str(e)
        assert refused, "a probe that leads nowhere is not refused"

        # The same probes give the same function, so a loop does not compile again
        assert mod.mixed.probe("mixed/y") is mod.mixed.probe("mixed/y"), "a probe compiles again on each call"

        # A gradient of a gradient is an error, not a wrong number
        x_t = x_in.clone().requires_grad_(True)
        grad, = torch.autograd.grad(mod.mixed(p_init, x_t, at, steps=3)[0].sum(), x_t, create_graph=True)
        x_ref = x_in.clone().requires_grad_(True)
        check("gradient with create_graph", tol, grad.detach(), torch.autograd.grad(torch_mixed(p_init, x_ref, at, 3)[0].sum(), x_ref)[0])
        try:
            grad.sum().backward()
            refused = False
        except AssertionError as e:
            refused = "gradient of a gradient" in str(e)
        assert refused, "a gradient of a gradient should raise an error"

        # Composed nn.Module + torch.optim.AdamW for 10 steps
        class TensyNet(nn.Module):
            def __init__(self, init_p):
                super().__init__()
                self.w = nn.Parameter(init_p["w"].clone())
                self.b = nn.Parameter(init_p["b"].clone())
            def forward(self, x):
                return mod.mixed({"w": self.w, "b": self.b}, x, at, steps=3)[0]

        class TorchNet(nn.Module):
            def __init__(self, init_p):
                super().__init__()
                self.w = nn.Parameter(init_p["w"].clone())
                self.b = nn.Parameter(init_p["b"].clone())
            def forward(self, x):
                return torch_mixed({"w": self.w, "b": self.b}, x, at, 3)[0]

        net_t, net_r = TensyNet(p_init), TorchNet(p_init)
        opt_t, opt_r = torch.optim.AdamW(net_t.parameters(), lr=0.05), torch.optim.AdamW(net_r.parameters(), lr=0.05)
        for _ in range(10):
            opt_t.zero_grad(); (net_t(x_in) ** 2).mean().backward(); opt_t.step()
            opt_r.zero_grad(); (net_r(x_in) ** 2).mean().backward(); opt_r.step()
        check("10 steps nn.Module + AdamW", tol, {"w": net_t.w.detach(), "b": net_t.b.detach()}, {"w": net_r.w.detach(), "b": net_r.b.detach()})

## Wrong types, positions outside their index and results without an order are errors, and a type knows its shapes.
def contract():
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "f.tensy"
        src.write_text("type Net\n    table : [word c<2]float\n\nlookup(n : Net, text[b t]&word) → [b t c] = n.table[word=text]\nloose(n : Net, text[b t]&word) = n.table[word=text]\n")
        mod = tensy.load(src)
        shape = mod.Net.shapes(word=4)["table"]
        assert shape.shape == (4, 2) and shape.is_meta and repr(mod.lookup.results) == "{'out': [b t c<2]float}", mod.lookup.results
        net, good = {"table": torch.ones(4, 2)}, torch.tensor([[0, 3]])
        assert mod.lookup(net, good).shape == (1, 2, 2)
        for f, text, want in [(mod.lookup, good + 1, "text holds positions along 'word', which go from 0 to 3, but has 4"), (mod.lookup, good - 1, "but has -1"),
                              (mod.lookup, good / 2, "text of lookup should be [b t]&word, but this is float"), (mod.loose, good, "loose(…) → ")]:
            try:
                f(net, text)
                said = ""
            except AssertionError as e:
                said = str(e)
            assert want in said, f"{text} gives {said!r}, not {want!r}"
    print("types, positions and the order of results are checked")

## Median milliseconds of 25 steps that compute a loss and its gradients.
def step_ms(loss, params, *args):
    times = []
    for _ in range(30):
        for p in tensy.flat(params).values():
            p.grad = None
        start = time.perf_counter()
        loss(params, *args).backward()
        times.append(1e3 * (time.perf_counter() - start))
    return sorted(times[5:])[12]

## Compare speed at sizes where the work outweighs the cost of a call.
def time_models():
    p, *data = make_gpt2(torch.float32, b=4, pos=128, dim=256, h=8, f=1024, vo=4096, l=4)
    w, *images = make_unet(torch.float32, b=4, p=2048, ws=(32, 64, 128, 128, 128))
    for name, params, args, theirs in [("gpt2", p, data, torch_gpt2_loss), ("unet", w, images, torch_unet_loss)]:
        params = clone_req_grad(params)
        ours = tensy.load(f"examples/{name}.tensy").loss
        print(f"{name}, loss and gradients in f32: Tensy {step_ms(ours, params, *args):.1f} ms, PyTorch {step_ms(theirs, params, *args):.1f} ms")

def main():
    contract()
    run_suite(torch.float64)
    run_suite(torch.float32)
    time_models()

if __name__ == "__main__":
    main()
