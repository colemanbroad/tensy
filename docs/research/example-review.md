# Four models as a language design test

> **Historical.** This was written for the Python compiler, whose syntax had
> features that Tensy no longer has. Its commands and programs run at commit
> [`4855703c`](https://github.com/colemanbroad/tensy/tree/4855703c). See [the language](../grammar.md) for the current rules.

Read the code blocks as design sketches. The linked examples run today.
Each sketch reuses the corresponding model's weights and library functions
unless it explicitly defines a different interface. The question is what
a reader should learn from each line, and what the editor can explain.

## GPT-2 · Give the two positions names

[Working GPT-2](../../examples/gpt2.tensy) splits the three projections
before calling `attn_masked{pos c pos' c}`. Try writing the attention
itself. Keep the fused projection and the tied embedding.

```tensy
gptattn(x[pos dim ...], p : [...]AttnW)
    z = x *dim p.w + p.bw
    q = z[j=0]
    k = z[j=1]{pos'=pos}
    v = z[j=2]{pos'=pos}

    causal[pos pos'] = pos' ≤ pos
    score = q *c k / sqrt(c)
    a = softmax{pos'}(score if causal else -inf)
    assert (sum{pos'} a) == 1
    (a *pos' v) *{h c} p.u + p.bu

norm(x[dim ...], p : [...]NormW) = layernorm{dim}(x, p.g, p.sh, 1e-5)

gptblock(x[pos dim ...], p : [...]GptBlockW)
    r = x + gptattn(norm(x, p.n1), p.at)
    r + gptmlp(norm(r, p.n2), p.ff)

gpt2(tk : [pos ...]&vo, p : GptW)
    hidden = for l with x = p.we[vo=tk] + p.wp
        gptblock(x, p.bl)
    norm(hidden, p.nf) *dim p.we
```

This version runs with the existing weight types and `gptmlp`.
Single-sequence logits and a two-sequence `gptloss` matched the working
version exactly on a small float64 JAX run, including weight gradients
of the squared outputs. The Python entry point takes the declared pattern
axes. Calling `gpt2` directly on a two-dimensional token array failed at
the position embedding broadcast. The Tensy caller `gptloss` supplies
the batch mapping.

The contractions answer two different questions. Which features score a
pair of positions? Which positions contribute values? Both are now visible.
For a library user, the shared attention helper saves repeating the scaling,
mask and normalization check. I'd keep both views available through Go to
Definition. Hovering on `pos'` should lead back to the rename and show that
its length comes from `pos`. The nominal type `Seq` alone cannot establish that.

The training loop is a counterexample to easy abstraction. Writing
`v' = ema(v, g^2, d2)` alongside the corresponding first moment produces
eight JAX tree maps in the current GPT training function. The expanded
form takes seven including initialization. Retain the fused form until a
helper call preserves fusion over the record leaves.

## JEM2 · Name the grid and keep the crop decision together

[Working JEM2](../../examples/jem2.tensy) shares `target_logits` across
teacher and student. Its `inside` and `source` helpers express the same
overlap decision twice. Try a single result carrying both the validity
mask and the safe address. This sketch also uses the grammar's tuple
alias consistently in axis positions. Expanding it must preserve three
separate indices, including in the gather.

```tensy
grid := (gz gy gx)

crop_alignment(d : JemIn)
    z = dz(d)
    y = dy(d)
    x = dx(d)
    valid = (0 ≤ z < gz) * (0 ≤ y < gy) * (0 ≤ x < gx)
    coord = (z, y, x) if valid else (0, 0, 0)
    (valid, coord)

encode(patch[b grid dim], pos[grid dim], w : TeachW)
    residreg{grid dim reg}(patch + pos, w.enc, w.rg)

jem2(w : JemW, tw : TeachW, d : JemIn, st : int)
    assert l > 0
    pos = for gz gy gx. sincos{→ dim}(gz, gy, gx)
    raw = tembed(d, tw)
    patch = patchembed(d.vs, w.core.enc.wp, w.core.enc.bp)
    teacher = encode(raw, pos, tw)
    student = encode(w.mt if d.ms else patch, pos, w.core)

    (valid, coord) = crop_alignment(d)
    t = target_logits(teacher, d.lt, tw.hd)
    s = target_logits(student, d.lt, w.core.hd)
    prob = stopgrad(softmax{proto}(t[grid=coord]))
    logp = logsoftmax{proto}(s)
    kl = sum{proto} (prob > 0) * prob * (log(prob) - logp)

    weight = lweight(d.lt, l)
    visible = sum{tgt} weight * wmean{(b grid)}(kl, valid * (1 - d.ms))
    masked = sum{tgt} weight * wmean{(b grid)}(kl, valid * d.ms)
    global_loss = sum{tgt} weight * collapse_logp{b grid proto}(logp)

    final = layernorm{dim}(student[l=l-1], w.core.enc.gn, w.core.enc.bn, 1e-5)
    target = raw if d.ls == 0 else layerat{str l}(d.ls, teacher)
    pair_loss = structure(final, target[grid=coord], d.rn, valid, w.sh)
    jem_loss(visible, masked, global_loss, pair_loss, st)
```

A token at the origin and a token outside the crop can both address
`(0, 0, 0)`. Only the mask distinguishes them. The global loss deliberately
uses the whole student view. Both teacher gathers use the same coordinates.

**First compiler experiment.** Even with all grid names spelled out, both
checkers accepted the tuple binding and both source AD paths lost its
components. Preserve the two bindings through differentiation and compare
one training update with the reference before pursuing alias expansion.

## U-Net · Let the loop carry a tensor

The [unrolled model](../../examples/unet.tensy) gives each level private
spatial and channel lengths through a one-field record. The
[working stages](https://github.com/colemanbroad/tensy/blob/4855703c/examples/unet_levels.tensy) now carry tensors
directly. The scan infers per-level lengths from the seed and the step's
declared input and result. This sketch goes further by omitting step
return types and inferring the channel alignment at the head.

```tensy
down(x[b p c], w : DConvW)
    pooled = maxpool{p → p'}(x)
    dconv(pooled, w)

up(x[b p1 c1], skip[b p c], w : UnetUpW)
    assert 2 * p1 == p
    fine = upconv{→ p c'}(x, w.wt, w.bt)
    both = concat{c c' → c"}(skip, fine)
    dconv(both, w.k)

unet_levels(x[b p c], w : PyramidW) → [b p k]float
    assert l > 0
    assert p > 0
    assert p % (2^l) == 0
    first = dconv(x, w.inc)
    (skips, bottom) = scan l exclusive with state = first
        down(state, w.stages.down)
    out = for l in reverse with state = bottom
        up(state, skips, w.stages.up)
    out *c' w.wo + w.bo
```

This needs call-site inference for the changing axes, including binding the
last decoder channel to the head's `c'`. The spatial axis of the last step
must agree with the original `p`. The explicit upsample output binding
identifies the skip grid. The assertion checks the length. Either alone
would be insufficient. Keep explicit bindings wherever multiple maps fit.

For a two-stage model starting with eight positions, hover on the stored
skips should show lengths `[8 4]`. The first reverse step sees four positions
in its skip and two in the bottleneck. This is the test for whether deleting
the record actually made the model easier to understand.

## GAT · Put the references in the input

[Working GAT](https://github.com/colemanbroad/tensy/blob/4855703c/examples/graph_rows.tensy) already works for dense and
packed neighborhoods. If a caller owns vertex records, bundle their
features and source references. Name the score vectors by their roles.

```tensy
type Node
    x : [m]float
    src : [e]&v

type GatW
    project : [m m']float
    dst src : [m']float

gat_nodes(g : [v]Node, w : GatW)
    z = g.x *m w.project
    dst = z *m' w.dst
    src = z *m' w.src
    score = lrelu(dst + src[v=g.src], 0.2)
    softmax{e}(score) *e z[v=g.src]
```

This version also runs. On three vertices, its outputs and input and
parameter gradients matched `gat_rows` exactly in float64 JAX for both
two neighbors per vertex and packed row lengths `[2 0 1]`.

Here `g.src` is a vertex reference and `w.src` is a vector of coefficients.
Hover should distinguish them and show `score : [v e]float`. No declaration
of `e : [v]int` is necessary. The bundled interface suits a single graph.
The working array interface also permits extra batch axes and lets callers
reuse their input buffers directly.

Moving the source projection before the gather reduces its work from one
dot per edge to one per vertex. In two runs of
[`bench/packed_rows.py`](https://github.com/colemanbroad/tensy/blob/4855703c/bench/packed_rows.py) on CPU with 512 vertices,
4,096 edges and width 16, the warm packed forward medians changed as follows.
The rewrite also expresses the weighted sum as a contraction.

| Neighborhoods | Previous | Revised |
|---|---:|---:|
| Uniform | 114 µs | 91 µs |
| Uneven | 125 µs | 95 µs |
| Hub | 116 µs | 87 µs |

These measurements exclude grouping. A sparse graph with many isolated
vertices could favor scoring only the gathered sources.
