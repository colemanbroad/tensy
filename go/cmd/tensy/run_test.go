package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// The command must run programs and explain what is wrong with their inputs.
func TestRun(t *testing.T) {
	dir := t.TempDir()
	tool := filepath.Join(dir, "tensy")
	if out, err := exec.Command("go", "build", "-o", tool, ".").CombinedOutput(); err != nil {
		t.Fatal(string(out))
	}
	examples, err := filepath.Abs("../../../examples")
	if err != nil {
		t.Fatal(err)
	}
	example := func(name string) string { return filepath.Join(examples, name+".tensy") }
	for name, text := range map[string]string{
		"dist.tensy":  "main(x[i d])\n    y = x{i → j}\n    sqrt(for i j: sum{d} (x - y)^2)\n",
		"net.tensy":   "type Net\n    w : [d h]float\n    b : [h]float\n\nmain(n : int, p : Net) → Net, [d h]bool, float\n    big = for d < 2, h < n: d > h\n    q   = Net(w=for h < n, d < 2: 10 * d + h, b=for h < n: h)\n    q, big, sum{d h} p.w\n",
		"word.tensy":  "main(table[w c], text[t]&w, show : bool) = table[w=text] if show else 0\n",
		"load.tensy":  "type Net\n    w : [d h]float\n    b : [h]float\n\nmain(q : Net) = q.w[d=1]\n",
		"soft.tensy":  "main(z[i], at : int) = softmax(z)[i=at]\n",
		"one.tensy":   "main()\n    z = for i < 2: 1.0 + i\n    z\n",
		"cube.tensy":  "main(x[a b c]) = 2 * x\n",
		"none.tensy":  "f(x) = x\n",
		"long.tensy":  "main() = for i < 12: i\n",
		"dice.tensy":  "main(n : int) = for k < n: randint(1)\n",
		"loop.tensy":  "steps(x)\n    fold s < 3 with a = x:\n        half = a / 2\n        half\n\nmain()\n    y = steps(1.0)\n    y\n",
		"half.plan":   "net: storage bf16; compute bf16; accumulate f32\n",
		"typo.plan":   "g/loss: log\nnett: bf16\n",
		"less.plan":   "throw/x: recompute\n",
		"log.plan":    "g/loss[step=::10]: log  # every tenth\ntrained/g[step=-1]: log rms\n",
		"first.tensy": "main() = area.area(1)\n",
		"area.tensy":  "area(r) = turn.turn([d: r, 2])[d=0]\nmain() = 5\n",
		"turn.tensy":  "turn(x[d]) = [d: -x[d=1], x[d=0]]\n",
		"twice.tensy": "main() = both1.both(1), both2.both(1)\n",
		"both1.tensy": "both(x) = x\n",
		"both2.tensy": "both(x) = 2 * x\n",
		"plain.tensy": "main() = both(1)\n",
		"conv.tensy":  "conv(x) = 3 * x\nmain() = conv(1)\n",
		"kind.tensy":  "f(p : kinds.Kind) = p.a\n",
		"kinds.tensy": "type Kind\n    a : float\n",
		"other.tensy": "type Kind\n    b : float\n\nmain(q : kinds.Kind, r : Kind) = q.a - r.b\n",
		"area.plan":   "main/area.area: bf16\n",
		"rows.csv":    "x, y\n0, 0\n3, 0\n0, 4\n",
		"one.csv":     "0\n0\n",
		"bad.csv":     "1,2\n3,oops\n",
	} {
		os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644)
	}
	for _, c := range []struct{ args, want string }{
		{"dist.tensy x=[[0,0],[3,0],[0,4]]", "0  3  4\n3  0  5\n4  5  0"},
		{"dist.tensy x=rows.csv", "0  3  4\n3  0  5\n4  5  0"},
		{"-o out.npz net.tensy n=3 p.w=[[1,2],[3,4]] p.b=[0,1]", "q.w [d=2 h=3]\n 0   1   2\n10  11  12\nq.b [h=3]\n0  1  2\nbig [d=2 h=3]\n···\n█··\nout_2 10"},
		{"load.tensy out.npz", "10  11  12"},
		{"word.tensy table=[[1,2],[3,4]] text=[1,1] show=1", "3  3\n4  4"},
		{"word.tensy table=[[1,2],[3,4]] text=[1,2] show=1", "text holds positions along 'w', which go from 0 to 1, but has 2\n"},
		{"word.tensy table=[[1,2],[3,4]] text=[-1,1] show=1", "text holds positions along 'w', which go from 0 to 1, but has -1\n"},
		{"word.tensy table=[[1,2],[3,4]] text=[1,1] show=2", "show needs true or false, not 2\n"},
		{"-o out2.npz word.tensy table=[[1,2],[3,4]] text=[1,1] show=1", "main has to declare its result, as in main(…) → [c t]\n"},
		{"-o one.npz one.tensy", "1  2"},
		{"soft.tensy one.npz at=1", "0.73106"},
		{"load.tensy q=out.npz", "main needs a value for q.w"},
		{"load.tensy out.npz lr=1", "main has no input lr"},
		{"soft.tensy z=one.csv at=1", "0.5"},
		{"soft.tensy z=one.csv at=0.5", "at needs whole numbers"},
		{"soft.tensy z=one.csv", "main needs a value for at"},
		{"cube.tensy x=[[[1,2]],[[3,4]]]", "[a=0]\n2  4\n[a=1]\n6  8"},
		{"dist.tensy x=[[1],[2,3]]", "need equal lengths"},
		{"dist.tensy x=3", "x has 2 indices, but the shape given for it has 0"},
		{"dist.tensy x=bad.csv", `bad.csv: line 2 has "oops"`},
		{"dist.tensy x=gone.npy", "no such file"},
		{"dist.tensy points", "neither a .tensy or .plan file nor an input"},
		{example("spiral"), "accuracy 1\nmap [frame=100 row=72 col=72 rgb=3]\n[frame=0 row=0]\n"},
		{"--probe g/loss[step=-1] " + example("spiral"), "main/nets/train/trained/g/loss[step=-1] 2.5"},
		{example("mandel"), "\n…\n[frame=95]\n"},
		{example("motion"), "speed [d=2]\n10.76  14.39\nhit [d=2]\n10  "},
		{example("sweep"), "after [r=8]\n0.716"},
		{example("sweep") + " " + filepath.Join(examples, "sweep.plan"), "after [r=8]\n0.71611  0.68897  0.66751  0.65318  0.6088  0.4424  0.055156  0.0056445\n"},
		{example("cover") + " " + filepath.Join(examples, "cover.plan"), "[frame=0]\n[h=0]\n0.08  0.08  0.08\n"},
		{example("elasticity"), "[frame=99]\n-Inf  -Inf"},
		{"first.tensy", "-2\n"},
		{"twice.tensy", "1\nout_1 2\n"},
		{"plain.tensy", "plain.tensy:1:10: unknown function 'both'. Did you mean both1.both or both2.both?"},
		{"conv.tensy", "3\n"},
		{"kind.tensy", "kind.tensy: there is no function 'main'\n"},
		{"--probe g/loss[step=::10] " + example("spiral"), "main/nets/train/trained/g/loss[step=::10] [step=100]\n0.74152  0.64648  0.58132"},
		{"--probe g/loss[step=::10] half.plan " + example("spiral"), "[step=100]\n0.74156  0.64643"},
		{example("spiral") + " " + filepath.Join(examples, "spiral.plan"), "main/nets/train/trained/g/rms[step=::100].wa [step=10]\n0.0020"},
		{example("spiral") + " half.plan log.plan", "[step=100]\n0.74156  0.64643"},
		{example("spiral") + " log.plan", "main/nets/train/trained/g/rms[step=-1].wa 3.6"},
		{"typo.plan " + example("spiral"), "typo.plan:2:1: 'nett' matches no function or variable\n"},
		{"less.plan " + example("motion"), "hit [d=2]\n10  "},
		{"gone.plan " + example("motion"), "no such file"},
		{"--probe steps/half,main/y/steps/a[s=1] -o log.npz loop.tensy", "y 0.125\nmain/y/steps/a[s=1] 0.5\nmain/y/steps/half [s=3]\n0.5  0.25  0.125"},
		{"--probe y/none loop.tensy", "probe y/none: 'y/none' matches nothing to log\n"},
		{"--probe main/area.area first.tensy", "probe main/area.area: 'main/area.area' matches nothing to log. Paths leave out the file, as in main/area\n"},
		{"area.plan first.tensy", "area.plan:1:1: 'main/area.area' matches no function or variable. Paths leave out the file, as in main/area\n"},
		{"area.tensy first.tensy", "area.tensy, first.tensy: 'main' could be area.main at area.tensy:2:1 or first.main at first.tensy:1:1"},
		{"other.tensy q.a=5 r.b=3", "2\n"},
		{"other.tensy q.a=5", "main needs a value for r.b"},
		{"long.tensy", "0  1  2  3  4  …  7  8  9  10  11\n"},
		{"dice.tensy n=3 seed=0", "0  0  0\n"},
		{"dice.tensy n=3", "main draws random numbers, so it needs a seed, such as seed=0\n"},
		{"dice.tensy n=3 seed=0.5", "seed needs whole numbers"},
		{"none.tensy", "none.tensy: there is no function 'main'\n"},
	} {
		cmd := exec.Command(tool, append([]string{"run"}, strings.Fields(c.args)...)...)
		cmd.Dir = dir
		out, _ := cmd.CombinedOutput()
		if !strings.Contains(string(out), c.want) {
			t.Errorf("tensy run %s\n%s\nwithout\n%s", c.args, out, c.want)
		}
	}
}
