package pjrt

import (
	"maps"
	"math"
	"math/rand"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/gomlx/go-xla/pjrt"

	"tensy/compile"
	"tensy/syntax"
)

// load parses examples and extra source text.
func load(t *testing.T, names, extra string) []*syntax.File {
	t.Helper()
	var files []*syntax.File
	for _, n := range strings.Fields("stdlib " + names) {
		src, err := os.ReadFile("../../examples/" + n + ".tensy")
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, syntax.Parse(n+".tensy", string(src)))
	}
	files = append(files, syntax.Parse("test.tensy", extra))
	for _, e := range compile.Check(files).Errors {
		t.Error(e)
	}
	if t.Failed() {
		t.FailNow()
	}
	return files
}

// Tests share a client because opening several at once is not safe.
var client = sync.OnceValues(func() (*pjrt.Client, error) { return NewClient("cpu") })

func compiled(t *testing.T, files []*syntax.File, fn string, o compile.Options) *Program {
	t.Helper()
	m, err := compile.Compile(files, fn, o)
	if err != nil {
		t.Fatal(err)
	}
	return loaded(t, m)
}

func loaded(t *testing.T, m *compile.Module) *Program {
	t.Helper()
	c, err := client()
	if err != nil {
		t.Fatal(err)
	}
	p, err := Load(c, m)
	if err != nil {
		t.Fatal(err, "\n", m.MLIR)
	}
	t.Cleanup(p.Destroy)
	return p
}

func run(t *testing.T, p *Program, in map[string][]float64) [][]float64 {
	t.Helper()
	out, err := p.Run(in)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// random fills the inputs that `given` does not. Positions stay in range.
func random(p *Program, dims map[string]int64, given map[string][]float64) map[string][]float64 {
	rng := rand.New(rand.NewSource(1))
	in := map[string][]float64{}
	for _, l := range p.Inputs {
		n := 1
		for _, d := range l.Dims {
			n *= int(d)
		}
		xs := make([]float64, n)
		for i := range xs {
			switch {
			case l.Index != "":
				xs[i] = float64(rng.Int63n(dims[l.Index]))
			case l.DType == "i64":
				xs[i] = float64(rng.Int63n(3))
			case l.DType == "i1":
				xs[i] = float64(rng.Intn(2))
			default:
				xs[i] = 0.4 * rng.NormFloat64()
			}
		}
		if g := given[l.Path]; g != nil {
			xs = g
		}
		in[l.Path] = xs
	}
	return in
}

type example struct {
	files, fn, grad, dims, static string
	extra                         string // more source, such as a loss for an example without one
	given                         map[string][]float64
	shapes                        map[string][]int64
}

func parseDims(t *testing.T, s string) map[string]int64 {
	out := map[string]int64{}
	for _, part := range strings.Fields(s) {
		k, v, _ := strings.Cut(part, "=")
		n := int64(0)
		for _, c := range v {
			n = 10*n + int64(c-'0')
		}
		out[k] = n
	}
	return out
}

func repeat(n int, xs ...float64) []float64 {
	var out []float64
	for range n {
		out = append(out, xs...)
	}
	return out
}

const vitDims = " b=2 ch=1 vz=4 vy=4 vx=4 pz=2 py=2 px=2 gz=2 gy=2 gx=2 dim=12 h=2 c=8 f=8 l=2 reg=2"

const jemDims = vitDims + " hid=6 hid'=5 bot=4 proto=5 sdim=4 tgt=2 str=2"

var origins = map[string][]float64{
	"d.so.z": {0, 1}, "d.so.y": {1, 0}, "d.so.x": {0, 0}, "d.t_o.z": {0, 0}, "d.t_o.y": {0, 0}, "d.t_o.x": {1, 0}, "d.lt": {1, 2}, "d.ls": {0, 1},
}

func unetShapes(p, c, k int64) map[string][]int64 {
	ws := []int64{4, 6, 8, 8, 10}
	out := map[string][]int64{"x": {2, p, c}, "y": {2, p, k}, "w.wo": {ws[0], k}, "w.bo": {k}}
	conv := func(at string, a, b int64) {
		out[at+".wa"], out[at+".wb"] = []int64{3, a, b}, []int64{3, b, b}
		for _, n := range []string{"ga", "sa", "gb", "sb"} {
			out[at+"."+n] = []int64{b}
		}
	}
	conv("w.inc", c, ws[0])
	below := ws[4]
	for i := 1; i < 5; i++ {
		n, skip := string(rune('0'+i)), ws[4-i]
		conv("w.d"+n, ws[i-1], ws[i])
		out["w.u"+n+".wt"], out["w.u"+n+".bt"] = []int64{2, below, skip}, []int64{skip}
		conv("w.u"+n+".k", 2*skip, skip)
		below = skip
	}
	return out
}

func unetrShapes(m, h, c, s int64) map[string][]int64 {
	out := map[string][]int64{"x": {1, 16, 1}, "y": {1, 16, 2}, "w.vt.we": {16, 1, m}, "w.vt.be": {m}, "w.vt.pe": {1, m}, "w.vt.gf": {m}, "w.vt.sf": {m}, "w.wo": {s, 2}, "w.bo": {2}}
	for n, d := range map[string][]int64{"ga": {m}, "sa": {m}, "gb": {m}, "sb": {m}, "w": {3, m, h, c}, "u": {h, c, m}, "bu": {m}, "wa": {m, 6}, "ba": {6}, "wb": {6, m}, "bb": {m}} {
		out["w.vt.bl."+n] = append([]int64{12}, d...)
	}
	res := func(at string, a, b int64, skip bool) {
		out[at+".wa"], out[at+".wb"] = []int64{3, a, b}, []int64{3, b, b}
		if skip {
			out[at+".wp"] = []int64{a, b}
		}
	}
	step := func(at string, a, b int64) { out[at+".wt"] = []int64{2, a, b} }
	res("w.e1", 1, s, true)
	step("w.t2", m, 2*s)
	for i, n := range []string{"w.t2", "w.t3", "w.t4"} {
		out[n] = []int64{2, m, 2 * s << i}
		delete(out, n+".wt")
	}
	for n, k := range map[string]int64{"w.s2a": 2 * s, "w.s2b": 2 * s, "w.s3": 4 * s} {
		step(n, k, k)
		res(n+".k", k, k, false)
	}
	from := m
	for i, n := range []string{"w.u5", "w.u4", "w.u3", "w.u2"} {
		k := 8 * s >> i
		step(n, from, k)
		res(n+".k", 2*k, k, true)
		from = k
	}
	return out
}

// Two triangles that share an edge, in a unit square.
var square = map[string][]float64{"x": {0, 0, 1, 0, 0, 1, 1, 1}, "node": {0, 1, 2, 1, 3, 2}, "fixed": {1, 1, 0, 0}, "value": {0, 0.5, 0, 0}}

var examples = []example{
	{files: "gpt2", fn: "loss", grad: "p", dims: "b=2 pos=5 dim=8 h=2 c=8 f=12 vo=7 l=2"},
	{files: "gpt2", fn: "train", dims: "s=2 b=2 pos=3 dim=4 h=2 c=2 f=6 vo=5 l=2"},
	{files: "unet", fn: "loss", grad: "w", shapes: unetShapes(16, 2, 3)},
	{files: "unetr", fn: "loss", grad: "w", shapes: unetrShapes(4, 2, 8, 1)},
	{files: "graph", fn: "gcn_loss", grad: "w", dims: "v=5 m=3 m'=4 e=9"},
	{files: "graph", fn: "gat_loss", grad: "w", dims: "v=5 m=3 m'=4 e=9"},
	{files: "graph", fn: "egnn_loss", grad: "w", dims: "v=5 m=3 m'=3 k=2 e=9 j=4"},
	{files: "gmm", fn: "log_likelihood", grad: "mu", dims: "n=6 k=3 d=2", given: map[string][]float64{"variance": repeat(6, 0.8), "weight": {0.2, 0.3, 0.5}}},
	{files: "gmm", fn: "log_likelihood_full", grad: "mu", dims: "n=6 k=2 d=2 d'=2", given: map[string][]float64{"cov": {1, 0.2, 0.2, 0.7, 1, 0.2, 0.2, 0.7}, "weight": {0.4, 0.6}}},
	{files: "gmm", fn: "em_misfit", grad: "mu", dims: "n=8 k=2 d=2", static: "steps=3", given: map[string][]float64{"variance": repeat(4, 0.8), "weight": {0.4, 0.6}},
		extra: "em_misfit(mu[k d], data[n d], variance[k d], weight[k], steps : int)\n    m, v, w = gmm.em(data, mu, variance, weight, steps)\n    (sum{k d} m^2 * v) + sum{k} w^2\n"},
	{files: "gmm", fn: "em_full_misfit", grad: "mu", dims: "n=8 k=2 d=2 d'=2", static: "steps=2", given: map[string][]float64{"cov": repeat(2, 1, 0.2, 0.2, 0.7), "weight": {0.4, 0.6}},
		extra: "em_full_misfit(mu[k d], data[n d], cov[k d d'], weight[k], steps : int)\n    m, c, w = gmm.em_full(data, mu, cov, weight, steps)\n    (sum{k d} m^2) + (sum{k d d'} c^2) + sum{k} w^2\n"},
	{files: "moe", fn: "loss", grad: "p", dims: "n=5 m=4 e=3 f=6", static: "k=2"},
	{files: "moe", fn: "pack_loss", grad: "p", dims: "n=5 m=4 e=3 f=6", static: "k=2 cap=3"},
	{files: "sequences", fn: "pool_loss", grad: "q", dims: "b=3 t=4 d=2", given: map[string][]float64{"lengths": {1, 4, 2}}},
	{files: "sequences", fn: "rnn_loss", grad: "u", dims: "b=3 t=4 d=2 h=3 h'=3", given: map[string][]float64{"lengths": {1, 4, 2}}},
	{files: "lejepa", fn: "lejepa", grad: "x", dims: "v=2 b=7 d=5 r=11", given: map[string][]float64{"mix": {0.15}}},
	{files: "attention", fn: "attention_loss", grad: "key", dims: "b=2 h=3 t=5 k=8 v=8",
		extra: "attention_loss(q[b h t k], key[b h t k], value[b h t v], step[b h t v], rate[k v], keep[b h t k], erase[b h t k], write[b h t v])\n    kept = attention.softmax_attention(q, key, value) * attention.linear_attention(q, key, value)\n    sum{b h t v} (kept + attention.mamba(q, key, value, step, rate) + attention.delta2(q, key, value, keep, erase, write))^2\n"},
	{files: "sequences", fn: "mean_and_last", grad: "x", dims: "b=3 t=4 d=2", given: map[string][]float64{"lengths": {1, 4, 2}},
		extra: "mean_and_last(x[b t d], lengths : [b]int) = sum{b d} sequences.masked_mean(x, lengths) * sequences.last_step(x, lengths)\n"},
	{files: "diffusion", fn: "ddpm", grad: "w", dims: "b=3 t=6 d=4 k=5 f=3",
		static: "steps=6",
		extra:  "ddpm(w : diffusion.DenW, x0[b d], ep[b d], tt : [b]&t, steps : int) = diffusion.loss(w, x0, ep, tt, diffusion.abar(diffusion.beta{→ t}(steps)))\n"},
	{files: "diffusion", fn: "sampled", grad: "w", dims: "b=2 s=4 d=3 k=5 f=3",
		extra: "sampled(w : diffusion.DenW, x[b d], z[s b d]) = sum{b d} diffusion.sample{b d s s}(x, z, diffusion.beta{→ s}(z.s), w)^2\n"},
	{files: "vae", fn: "loss", grad: "w", dims: "b=2 p=6 k=5 q=3"},
	{files: "vae", fn: "sample", dims: "b=2 p=6 k=5 q=3"},
	{files: "vit3d", fn: "loss", grad: "p", dims: vitDims},
	{files: "vit3d", fn: "registers", grad: "p", dims: vitDims,
		extra: "registers(p : vit3d.EncW, h0[gz gy gx dim], rg[reg dim]) = sum{l gz gy gx dim} vit3d.residreg{(gz gy gx) dim reg}(h0, p, rg)^2\n"},
	{files: "vit3d mae", fn: "mae", grad: "w", dims: vitDims + " dim'=12 l'=1 v=8 seen=3 masked=5 tok=8"},
	{files: "vit3d jem", fn: "jem", grad: "w", dims: jemDims, given: origins},
	{files: "vit3d jem jem2", fn: "jem2", grad: "w", dims: jemDims, given: origins},
	{files: "vit3d jem jem2 jem_train", fn: "trained", dims: jemDims, given: origins,
		extra: "trained(w : jem.Weights, d : jem.Inputs)\n    a, s1 = jem_train.update(jem_train.start(w), d, 0.01)\n    b, s2 = jem_train.update(s1, d, 0.01)\n    a, b, s2.w.mt\n"},
	{files: "spiral", fn: "loss", grad: "p", dims: "c=2 n=5 d=2 h=3 h'=4"},
	{files: "spiral muon", fn: "updates", grad: "g", dims: "i=3 o=5", given: map[string][]float64{"v": repeat(5, 0.3)},
		extra: "updates(g[i o], m[i o], v[o], target[i o])\n    x, m' = muon.muon(g, m)\n    y, v' = muon.normuon(x, v)\n    (sum{i o} target * y * x) + sum{o} v'\n"},
	{files: "spiral muon", fn: "raced", dims: "c=2 n=5 d=2 h=3 h'=4 rule=3",
		extra: "raced(p : spiral.Net, x[c n d], rate[rule]) = for rule: muon.race(p, x, rule, 0.1 * rate^2)\n"},
	{files: "spiral muon flow", fn: "flow.loss", grad: "p", dims: "c=2 n=4 d=2 k=5 k'=5 f=3"},
	{files: "csa", fn: "csa_loss", grad: "p", dims: "t=11 m=4 h=2 g=2 c=3 j=2 u=2", static: "k=2 back=3",
		extra: "csa_loss(p : csa.SparseW, x[t m], y[t m], k : int, back : int) = mse(csa.csa(x, p, k, back), y)\n"},
	{files: "motion", fn: "miss", grad: "v", dims: "d=2"},
	{files: "motion", fn: "flight", grad: "x", dims: "i=3 d=2", given: map[string][]float64{"x": {-1, 0.2, 0, 0.1, 1, -0.3}, "v": {0.5, 0.4, -0.9, -0.8, 0.4, 0.4}},
		extra: "flight(x[i d], v[i d]) = mean{t i d} motion.simulate(x, v, 0.001)^2\n"},
	{files: "dqn", fn: "tdloss", grad: "w", dims: "f=3 a=2 m=4"},
	{files: "dqn", fn: "dqn", dims: "f=3 a=2 m=4 s=6 c=3", static: "slots=3"},
	{files: "poisson", fn: "misfit", grad: "source", dims: "v=4 e=2", static: "steps=4", given: with(square, "tol", 0)},
	{files: "poisson elasticity", fn: "energy", grad: "y", dims: "v=4 e=2", given: with(with(with(square, "y", 0, 0, 1.1, 0.1, 0.1, 1, 1.2, 1.2), "mu", 1), "lam", 2),
		extra: "energy(y[v d'<2], x[v d<2], node : [e a<3]&v, mu, lam)\n    energy, force = elasticity.elasticity(x, y, node, mu, lam)\n    energy + sum{v d'} force^2\n"},
	{files: "radiance", fn: "field_loss", grad: "net", dims: "p=3 t=4 f=5 m=6 c=3", given: map[string][]float64{"depth": repeat(12, 0.5)}},
	{files: "radiance", fn: "nerf_loss", grad: "net", dims: "p=3 t=4 v=6 a=8 d=3 f=5 m=6 c=3", given: map[string][]float64{"frac": repeat(36, 0.3)},
		extra: "nerf_loss(net : radiance.Field, code[v f], corner : [p t a]&v, frac[p t d], bits : [a d]int, delta, sky[p c]) = sum{p c} radiance.nerf(code, corner, frac, bits, net, delta, sky)^2\n"},
	{files: "radiance", fn: "splat_loss", grad: "center", dims: "p=3 t=4 d=2 c=3 g=4 xyz=3", given: map[string][]float64{"radius": {1, 0.5, 0.8, 1.2}},
		extra: "splat_loss(center[t xyz], basis[d xyz], pixel[p d], radius[t], opacity[t], color[t c], sky[p c]) = sum{p c} radiance.splat(pixel, radiance.project_points{t xyz d}(center, basis), radius, opacity, color, sky)^2\n"},
	{files: "radiance", fn: "ray_points", dims: "p=3 t=4 d=2 xyz=3"},
	{files: "mandel", fn: "mandelbrot"},
	{files: "components", fn: "components", dims: "z=2 h=3 w=4", static: "steps=8"},
	{files: "components", fn: "components2d", dims: "h=3 w=4", static: "steps=8"},
	{files: "emevals", fn: "main"},
	{files: "emevals", fn: "traced", grad: "place", dims: "v=8 e=7 k=3 t=3 s=4", given: map[string][]float64{"neuron": {1, 1, 1, 1, 2, 2, 2, 2}, "seg": {1, 1, 1, 2, 3, 3, 0, 3}, "a": {0, 1, 2, 4, 5, 6, 4}},
		extra: "traced(place[v k], neuron : [v]&t, seg : [v]&s, a : [e]&v) = emevals.erl(emevals.overlap(neuron, seg, for v < neuron.v: 1, 3, 4), neuron, seg, place, a, a + 1, 0).nerl\n"},
	{files: "stardist emevals muon spiral", fn: "star_loss", grad: "shift",
		extra: "star_loss(shift)\n    image, label = for b < 2: stardist.nuclei(32)\n    stardist.loss(stardist.start(2, 32) + shift, image, for b: stardist.goal(label))\n"},
	{files: "patches", fn: "correlate_loss", grad: "kern", dims: "h=5 w=6 u=3 v=3"},
	{files: "patches", fn: "pooled", grad: "x", dims: "h=5 w=6 kern.u=3 kern.v=2 wide.u=3 wide.v=5",
		extra: "pooled(x[h w], kern[u v], wide[u v]) = (sum{h w} (patches.local_max2d(x, 3, 3)^2 + patches.bandpass(x, kern, wide)^2)) + sum{h w} patches.strided2d(x, kern, 2)^2\n"},
	{files: "lsd", fn: "lsd", dims: "z=4 y=6 x=5 lb=4", static: "nz=3 ny=5 nx=3", given: map[string][]float64{"lbs": {1, 2, 0, -1}, "sv": {1, 1.5, 1}, "vs": {4, 1, 1}}},
	{files: "lsd", fn: "lsd_misfit", grad: "sv", dims: "z=4 y=6 x=5 lb=3", static: "nz=3 ny=5 nx=3", given: map[string][]float64{"lbs": {1, 2, -1}, "sv": {1, 1.5, 1}, "vs": {4, 1, 1}},
		extra: "lsd_misfit(sv[d<3], seg : [z y x]int, lbs : [lb]int, vs[d<3], nz : int, ny : int, nx : int)\n    l = lsd.lsd(seg, lbs, sv, vs, nz, ny, nx)\n    (sum{z y x d} (l.off^2 + l.va^2)) + sum{z y x} (l.zy^2 + l.zx^2 + l.yx^2)\n"},
	{fn: "solved", grad: "a", dims: "i=4 j=4", extra: "solved(a[i j], b[i])\n    m = a *j a{i → i'} + for i < a.i, i' < a.i: 2 if i == i' else 0\n    l = cholesky{i i'}(m)\n    sum{i} tril_solve{i i'}(l, b)^2\n"},
	{fn: "slices", grad: "x", dims: "t=6 k=3", static: "n=2",
		extra: "slices(x[t k], n : int) = (sum{s k} x{t[1:] → s} * x{t[:x.t - 1] → s}^2) + sum{r j} x{t[n:n + 3] k[1:] → r j}^3\n"},
	{fn: "activations", grad: "x", dims: "n=7", extra: "activations(x[n]) = sum{n} (relu(x) + lrelu(x, 0.1) + sigmoid(x) + silu(x) + gelu(x) + gelutanh(x) + clamp(x, -0.2, 0.3) + affine01{n}(x) * x)\n"},
	{fn: "norms", grad: "x", dims: "b=3 n=5",
		extra: "norms(x[b n], g[n], y : [b]&n)\n    a = softmax{n}(x) * logsoftmax{n}(x) + l2norm{n}(x, 1e-6) + rmsnorm{n}(x, g, 1e-5)\n    (sum{b n} a * g) + (sum{b} (var{n}(x) + xent{n}(x, y))) + wmean{(b n)}(x, x^2)\n"},
	{fn: "nested", grad: "x", dims: "i=3",
		extra: "nested(x[i])\n    y, z = fold r < 2 with y = x, z = 0:\n        a = scan s < 3 with u = y:\n            b = scan t < 2 with v = u:\n                sin(v) + 0.1 * u * s\n            b[t=1] * u\n        a[s=1], z + (sum{s} a) * y\n    sum{i} y * z\n"},
	{fn: "readout", grad: "w", dims: "t=4 i=3 h=5 o=2",
		extra: "readout(w[h o], x[t i], u[i h], y[t o])\n    s, r = scan t with s = 0, r = 0:\n        s' = tanh(x *i u + s)\n        s', s' *h w\n    sum{t o} (r - y)^2\n"},
	{fn: "readouts", grad: "u", dims: "e=2 t=4 i=3 h=5 o=2",
		extra: "readouts(u[i h], x[e t i], w[h o])\n    s, r = scan e with s = 0, r = 0:\n        s', r' = scan t with s = s, r = 0:\n            s\" = tanh(x *i u + s)\n            s\", s\" *h w\n        s'[t=x.t - 1], r' * r'[t=0]\n    sum{e t o} r^3\n"},
	{fn: "pieces", grad: "x", dims: "n=5 m=3",
		extra: "pieces(x[n m], w[n m])\n    s = smallest{n → k}(x, 2)\n    top = for k: x[n=s]\n    g = gram{n m → n n'}(x)\n    (sum{k m} top^2) + (sum{n n'} pairmask{n → n n'}(x[m=0]) * g) + (sum{n m} rank{n}(x) * x) + mse{(n m)}(matmul{m n'}(x, w{n → n'}) *n' x{n → n'}, x)\n"},
}

func with(m map[string][]float64, k string, xs ...float64) map[string][]float64 {
	out := map[string][]float64{k: xs}
	for k, v := range m {
		out[k] = v
	}
	return out
}

// The loops over tokens give what the papers' other forms do: sums over all pairs of tokens, and a product with an erasing matrix.
func TestAttentionForms(t *testing.T) {
	files := load(t, "attention", `
loops(q[t k], key[t k], value[t v], step[t v], rate[k v], keep[t k], erase[t k], write[t v])
    attention.linear_attention(q, key, value), attention.mamba(q, key, value, step, rate), attention.delta2(q, key, value, keep, erase, write)

forms(q[t k], key[t k], value[t v], step[t v], rate[k v], keep[t k], erase[t k], write[t v])
    score  = (attention.elu(q) + 1) *k (attention.elu(key) + 1){t → t'}
    past   = for t, t' < q.t: score if t' ≤ t else 0
    linear = (past *t' value{t → t'}) / sum{t'} past

    clock = scan t with s = 0:
        s + step
    fade  = for t, t' < q.t, k v: exp(-rate * (clock - clock{t → t'})) if t' ≤ t else 0
    pairs = for t t' k v: q * key{t → t'} * (step * value){t → t'} * fade

    memory = scan t with m = 0:
        hold = for k, k' < key.k: (1 if k == k' else 0) - key * (erase * key){k → k'}
        for k v: (hold *k' (keep * m){k → k'}) + key * write * value
    linear, sum{t' k} pairs, q *k memory
`)
	o := compile.Options{Float: "f64", Dims: parseDims(t, "t=7 k=3 v=4")}
	loops := compiled(t, files, "loops", o)
	in := random(loops, nil, nil)
	got, want := run(t, loops, in), run(t, compiled(t, files, "forms", o), in)
	for i, name := range []string{"linear_attention", "mamba", "delta2"} {
		if !near(got[i], want[i]) {
			t.Errorf("%s gives %v\nwant %v", name, got[i], want[i])
		}
	}
}

// Scores worked out by hand for two objects of four voxels, or two neurons of four nodes in a line.
func TestSegmentationScores(t *testing.T) {
	files := load(t, "emevals", `
scores(truth : [p]&t, pred : [p]&s, spare)
    n = emevals.overlap(truth, pred, for p < truth.p: 1, 3, 4)
    wrong = emevals.errors(n, spare)
    split, merge = emevals.voi(n)
    rand  = emevals.rand_error(n)
    match = emevals.pq(n)
    trace = emevals.erl(n, truth, pred, for p < truth.p, k < 1: p, [e: 2, 3, 4, 6, 7, 8], [e: 3, 4, 5, 7, 8, 9], spare)
    [m: wrong.false_splits, wrong.false_merges, split, merge, rand, match.pq, match.sq, match.rq, trace.erl, trace.nerl, trace.splits, trace.mergers]

classes(truth : [p]&t, pred : [p]&s)
    c = emevals.semantic(emevals.overlap(truth, pred, for p < truth.p: 1, 3, 3))
    [m: c.iou, c.dice, c.accuracy]
`)
	o := compile.Options{Float: "f64", Dims: parseDims(t, "p=10")}
	scores, classes := compiled(t, files, "scores", o), compiled(t, files, "classes", o)
	truth := []float64{0, 0, 1, 1, 1, 1, 2, 2, 2, 2}
	for _, c := range []struct {
		name  string
		pred  []float64
		spare float64
		want  []float64
	}{
		{"perfect", truth, 0, []float64{0, 0, 0, 0, 0, 1, 1, 1, 3, 1, 0, 0}},
		{"a cut", []float64{0, 0, 1, 1, 3, 3, 2, 2, 2, 2}, 0, []float64{1, 0, 0.5, 0, 1. / 7, 0.4, 1, 0.4, 11. / 6, 11. / 18, 1, 0}},
		{"a merger", []float64{0, 0, 1, 1, 1, 1, 1, 1, 1, 1}, 0, []float64{0, 1, 0, 1, 1. / 3, 0, 0, 0, 0, 0, 0, 2}},
		{"a merger of two nodes", []float64{0, 0, 2, 2, 1, 1, 2, 2, 2, 2}, 2, []float64{0, 0, 0.5, 0.75*math.Log2(3) - 0.5, 1. / 3, 1. / 3, 4. / 6, 0.5, 11. / 6, 11. / 18, 1, 0}},
	} {
		if got := run(t, scores, map[string][]float64{"truth": truth, "pred": c.pred, "spare": {c.spare}})[0]; !near(got, c.want) {
			t.Errorf("%s gives %v\nwant %v", c.name, got, c.want)
		}
	}
	got := run(t, classes, map[string][]float64{"truth": truth, "pred": {0, 0, 1, 1, 2, 2, 2, 2, 2, 2}})[0]
	if want := []float64{(1 + 1./2 + 4./6) / 3, (1 + 4./6 + 8./10) / 3, 0.8}; !near(got, want) {
		t.Errorf("classes give %v\nwant %v", got, want)
	}
}

// Picking blocks gives what masking the others does, and no token changes the outputs before it.
func TestSparseAttention(t *testing.T) {
	files := load(t, "csa", "")
	o := compile.Options{Float: "f64", Dims: parseDims(t, "t=11 m=4 h=2 g=2 c=3 j=2 u=2"), Static: parseDims(t, "k=2 back=3")}
	sparse := compiled(t, files, "csa", o)
	in := random(sparse, nil, nil)
	got := run(t, sparse, in)[0]
	if want := run(t, compiled(t, files, "csa_dense", o), in)[0]; !near(got, want) {
		t.Errorf("gives %v\nwant  %v", got, want)
	}
	for n := range 11 {
		later := maps.Clone(in)
		later["x"] = slices.Clone(in["x"])
		for i := 4 * n; i < 44; i++ {
			later["x"][i] += float64(i)
		}
		if after := run(t, sparse, later)[0]; !near(got[:4*n], after[:4*n]) || near(got[4*n:], after[4*n:]) {
			t.Errorf("tokens from %d on change the outputs before them, or not their own", n)
		}
	}
}

// The right distances give back the nuclei that they come from.
func TestStars(t *testing.T) {
	files := load(t, "stardist emevals muon spiral", `
again()
    image, label = stardist.nuclei(64)
    goal = stardist.goal(label)
    found = stardist.objects(stardist.Star(sure = 20 * goal.sure - 10, dist = goal.dist), 1024)
    stardist.precision(label, found, 1024), mean{h w} ((found > 0) == (label > 0))
`)
	p := compiled(t, files, "again", compile.Options{Float: "f32"})
	for seed := range 5 {
		if got := run(t, p, map[string][]float64{"seed": {float64(seed)}}); got[0][0] != 1 || got[1][0] < 0.97 {
			t.Errorf("image %d: precision %v, and %v of the pixels are right", seed, got[0], got[1])
		}
	}
}

// Every example runs, and its gradient predicts how the loss changes in a random direction.
func TestExamples(t *testing.T) {
	for _, e := range examples {
		t.Run(e.files+" "+e.fn, func(t *testing.T) {
			t.Parallel()
			o := compile.Options{Float: "f64", Grad: e.grad, Dims: parseDims(t, e.dims), Static: parseDims(t, e.static), Shapes: e.shapes}
			files := load(t, e.files, e.extra)
			p := compiled(t, files, e.fn, o)
			in := random(p, o.Dims, e.given)
			out := run(t, p, in)
			for i, xs := range out {
				for _, x := range xs {
					if math.IsNaN(x) || math.IsInf(x, 0) {
						t.Fatalf("%s contains %v", p.Outputs[i].Path, x)
					}
				}
			}
			if e.grad == "" {
				return
			}
			rng := rand.New(rand.NewSource(2))
			want, k := 0.0, 1
			ahead, behind := map[string][]float64{}, map[string][]float64{}
			const step = 1e-6
			for _, l := range p.Inputs {
				ahead[l.Path], behind[l.Path] = in[l.Path], in[l.Path]
				if l.Path != e.grad && !strings.HasPrefix(l.Path, e.grad+".") {
					continue
				}
				a, b := append([]float64{}, in[l.Path]...), append([]float64{}, in[l.Path]...)
				if len(out[k]) != len(a) {
					t.Fatalf("the gradient of %s has %d entries, not %d", l.Path, len(out[k]), len(a))
				}
				for i := range a {
					if d := rng.NormFloat64(); l.DType == "f64" {
						want += out[k][i] * d
						a[i] += step * d
						b[i] -= step * d
					}
				}
				ahead[l.Path], behind[l.Path] = a, b
				k++
			}
			o.Grad = ""
			f := compiled(t, files, e.fn, o)
			got := (run(t, f, ahead)[0][0] - run(t, f, behind)[0][0]) / (2 * step)
			if math.Abs(got-want) > 1e-5*math.Max(1e-2, math.Abs(want)) || want == 0 {
				t.Errorf("the loss changes by %v along a direction, but the gradient says %v", got, want)
			}
			// Splitting the program into a forward and a backward one changes neither the loss nor the gradient.
			in["ct.out"] = []float64{1}
			_, split := pullback(t, files, e.fn, o, in)
			k = 1
			for _, l := range p.Inputs {
				if l.Path == e.grad || strings.HasPrefix(l.Path, e.grad+".") {
					if l.DType == "f64" && !near(split["grad."+l.Path], out[k]) {
						t.Errorf("the split program has another gradient for %s", l.Path)
					}
					k++
				}
			}
			if !near(split["out"], out[0]) {
				t.Errorf("the split program returns %v, not %v", split["out"], out[0])
			}
		})
	}
}
