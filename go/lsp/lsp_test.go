package lsp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"tensy/compile"
	"tensy/syntax"
)

func sources(t testing.TB) []*syntax.File {
	paths, _ := filepath.Glob("../../examples/*.tensy")
	var files []*syntax.File
	for _, p := range paths {
		src, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, syntax.Parse(p, string(src)))
	}
	return files
}

// Renaming every symbol at once must leave correct programs, so no mention is missed or mixed up.
func TestRenameEverything(t *testing.T) {
	files := sources(t)
	tab := newTable(files)
	fresh := map[*Symbol]string{}
	rows := map[string][][]rune{}
	for _, f := range files {
		src, _ := os.ReadFile(f.Path)
		for _, l := range strings.Split(string(src), "\n") {
			rows[f.Path] = append(rows[f.Path], []rune(l))
		}
	}
	name := func(s *Symbol) {
		to := fmt.Sprintf("v%d", len(fresh))
		if s.fixed() {
			to = s.Name
		}
		for _, x := range tab.same(s) {
			fresh[x] = to + strings.TrimPrefix(x.Name, s.Name)
		}
	}
	for _, f := range files {
		for _, x := range f.Indices {
			name(tab.letters[f.Path][x.ID])
		}
	}
	at := slices.Collect(maps.Keys(tab.sites))
	slices.SortFunc(at, func(a, b syntax.Pos) int { return b.Col - a.Col }) // right to left
	for _, p := range at {
		s := tab.sites[p].Symbol
		if s.Kind == "file" {
			continue
		}
		if fresh[s] == "" {
			name(s)
		}
		row := rows[p.File][p.Line-1]
		if got := string(row[p.Col:p.End]); got != s.Name {
			t.Fatalf("%s: found %q, not %q", p, got, s.Name)
		}
		rows[p.File][p.Line-1] = slices.Concat(row[:p.Col], []rune(fresh[s]), row[p.End:])
	}
	tags := map[string]string{}
	for _, s := range tab.sites {
		if s.Kind == "tag" {
			tags[s.Name] = fresh[s.Symbol]
		}
	}
	var renamed []*syntax.File
	for _, f := range files {
		var text []string
		// A name that another file decided needs its tag here.
		declared := map[string]bool{}
		for _, x := range tab.letters[f.Path] {
			declared[fresh[x]] = true
		}
		for _, fn := range f.Funcs {
			for _, s := range tab.own[fn.ID] { // also those that only a call brings in
				letter, tag := syntax.Letter(fresh[s]), tags[tab.tag(f.Path, s.Name)]
				if letter != "" && tag != "" && !declared[letter] {
					declared[letter] = true
					text = append(text, "index", "    "+letter+" : "+tag)
				}
			}
		}
		for _, r := range rows[f.Path] {
			text = append(text, string(r))
		}
		renamed = append(renamed, syntax.Parse(f.Path, strings.Join(text, "\n")))
	}
	report := compile.Check(renamed)
	for _, e := range report.Errors {
		t.Error(e)
	}
	for fn, s := range tab.globals {
		// Lengths that have to match can lose a name that they shared by chance.
		before, _, _ := strings.Cut(tab.report.Shown[fn], " where ")
		after, _, _ := strings.Cut(report.Shown[fresh[s]], " where ")
		if s.Kind == "function" && strings.Count(before, " ") != strings.Count(after, " ") {
			t.Errorf("%s became %s", tab.report.Shown[fn], report.Shown[fresh[s]])
		}
	}
	t.Logf("%d symbols, %d mentions", len(fresh), len(at))
}

// client talks to a server as an editor does.
type client struct {
	t   *testing.T
	in  io.Writer
	out *bufio.Reader
	dir string
	id  int
}

func start(t *testing.T, files map[string]string) *client {
	c := &client{t: t, dir: t.TempDir()}
	for name, text := range files {
		os.WriteFile(filepath.Join(c.dir, name), []byte(text), 0o644)
	}
	in, toServer := io.Pipe()
	fromServer, out := io.Pipe()
	go Serve(in, out)
	t.Cleanup(func() { toServer.Close() })
	c.in, c.out = toServer, bufio.NewReader(fromServer)
	return c
}

func (c *client) write(m object) {
	body, _ := json.Marshal(m)
	fmt.Fprintf(c.in, "Content-Length: %d\r\n\r\n%s", len(body), body)
}

func (c *client) read() map[string]any {
	var size int
	if _, err := fmt.Fscanf(c.out, "Content-Length: %d\r\n\r\n", &size); err != nil {
		c.t.Fatal(err)
	}
	body := make([]byte, size)
	io.ReadFull(c.out, body)
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		c.t.Fatal(err)
	}
	return m
}

// open sends a file's text and returns its errors.
func (c *client) open(name, text string) string {
	uri := uriOf(filepath.Join(c.dir, name))
	c.write(object{"method": "textDocument/didOpen", "params": object{"textDocument": object{"uri": uri, "text": text}}})
	for {
		if m := c.read(); m["method"] == "textDocument/publishDiagnostics" {
			if p := m["params"].(map[string]any); p["uri"] == uri {
				return dump(p["diagnostics"])
			}
		}
	}
}

func dump(v any) string {
	b, _ := json.Marshal(v)
	return strings.NewReplacer(`\n`, "\n", `\u003c`, "<").Replace(string(b))
}

// ask sends a request about the place marked by ‸ in a line of the text.
func (c *client) ask(method, name, text, mark string, more ...object) string {
	before, after, _ := strings.Cut(mark, "‸")
	params := object{"textDocument": object{"uri": uriOf(filepath.Join(c.dir, name))}}
	found := false
	for i, l := range strings.Split(text, "\n") {
		if at := strings.Index(l, before+after); at >= 0 && !found {
			params["position"] = object{"line": i, "character": len([]rune(l[:at] + before))}
			found = true
		}
	}
	if !found {
		c.t.Fatalf("no %q in the text", before+after)
	}
	for _, m := range more {
		maps.Copy(params, m)
	}
	c.id++
	c.write(object{"id": c.id, "method": "textDocument/" + method, "params": params})
	for {
		if m := c.read(); m["id"] == float64(c.id) {
			if m["error"] != nil {
				return dump(m["error"])
			}
			return dump(m["result"])
		}
	}
}

const lib = `# Weights of one layer.
type Layer
    k : [i o]float  # the kernel
    b : [o]float

# Apply one layer.
dense(x[i ...]float, w : Layer) = x *i w.k + w.b
square(x[i]) = sum{i} x^2
`

const app = `gap = 3
eps = 0.5

loss(x[n i]float, w : lib.Layer, t[n]&o)
    y = lib.dense(x, w)
    v = y + eps
    z = for n: v[o=t]
    acc = fold i with s = 0:
        s + sum{n} z * x
    acc + sum{j} for j < gap: j * eps

size(w : lib.Layer) = lib.square(w.b)
`

func TestEditor(t *testing.T) {
	c := start(t, map[string]string{"lib.tensy": lib})
	if got := c.open("app.tensy", app); got != "[]" {
		t.Fatal(got)
	}
	for _, x := range []struct {
		method, mark string
		want         []string
	}{
		{"hover", "de‸nse(x, w)", []string{"dense(x[i ...]float, w : Layer) → [o ...]float", "# here: [", "Apply one layer."}},
		{"hover", "sq‸uare(w.b)", []string{"# here: square{o} → float"}},
		{"hover", "w : lib.La‸yer", []string{"type Layer", "k : [i o]float", "Weights of one layer."}},
		{"hover", "li‸b.dense", []string{"# lib.tensy", "Weights of one layer."}},
		{"hover", "l‸ib.Layer, t", []string{"# lib.tensy"}},
		{"definition", "li‸b.dense", []string{"lib.tensy", `"line":0`}},
		{"definition", "w : lib.La‸yer", []string{"lib.tensy", `"line":1`}},
		{"rename", "li‸b.dense", []string{"rename the file lib.tensy itself"}},
		{"hover", "‸v[o=t]", []string{"v[o]float", "local of `loss`"}},
		{"hover", "v[‸o=t]", []string{"index o", "First used on line 4."}},
		{"hover", "sum{‸n} z", []string{"Index of `x[n i]float`"}},
		{"hover", "sum{‸j}", []string{"index j\nj < gap"}},
		{"hover", "+ e‸ps", []string{"eps = 0.5", "eps : float"}},
		{"definition", "de‸nse(x, w)", []string{"lib.tensy", `"line":6`}},
		{"definition", "for n: ‸v[", []string{`"line":5`}},
		{"definition", "v = ‸y + eps", []string{`"line":4`}},
		{"definition", "j < g‸ap", []string{`"character":0,"line":0`}},
		{"definition", "    ‸s + sum", []string{`"character":22,"line":7`}},
		{"prepareRename", "+ e‸ps", []string{`"placeholder":"eps"`}},
		{"prepareRename", "s‸um{j}", []string{"null"}},
		{"documentSymbol", "‸eps = 0.5", []string{`"name":"eps"`, `"detail":"float"`, `"name":"loss"`}},
		{"formatting", "‸eps = 0.5", []string{"[]"}},
	} {
		got := c.ask(x.method, "app.tensy", app, x.mark)
		for _, w := range x.want {
			if !strings.Contains(got, w) {
				t.Errorf("%s at %s gave\n%s\nwithout %s", x.method, x.mark, got, w)
			}
		}
	}
	if got := c.ask("documentHighlight", "app.tensy", app, "+ e‸ps"); strings.Count(got, "range") != 3 {
		t.Errorf("eps appears three times, not in %s", got)
	}
}

func TestFieldsAndRename(t *testing.T) {
	c := start(t, map[string]string{"app.tensy": app})
	c.open("lib.tensy", lib)
	if got := c.ask("hover", "lib.tensy", lib, "w.‸k"); !strings.Contains(got, "k : [i o]float") || !strings.Contains(got, "the kernel") || !strings.Contains(got, "field of `Layer`") {
		t.Error(got)
	}
	if got := c.ask("rename", "lib.tensy", lib, "w.‸k", object{"newName": "kernel"}); strings.Count(got, "newText") != 2 {
		t.Errorf("k has two mentions, not %s", got)
	}
	// The other file is not open, but its call changes too.
	if got := c.ask("rename", "lib.tensy", lib, "den‸se(", object{"newName": "linear"}); strings.Count(got, "newText") != 2 || !strings.Contains(got, "app.tensy") {
		t.Error(got)
	}
	// Its name can be that of a function in another file.
	if got := c.ask("rename", "lib.tensy", lib, "den‸se(", object{"newName": "loss"}); strings.Count(got, "newText") != 2 {
		t.Error(got)
	}
	if got := c.ask("rename", "lib.tensy", lib, "type La‸yer", object{"newName": "Weights"}); strings.Count(got, "newText") != 4 {
		t.Errorf("Layer has four mentions, not %s", got)
	}
	for to, want := range map[string]string{"square": "already used at", "sum": "cannot be a name", "2x": "cannot be a name"} {
		if got := c.ask("rename", "lib.tensy", lib, "den‸se(", object{"newName": to}); !strings.Contains(got, want) {
			t.Errorf("renaming to %s gave %s", to, got)
		}
	}
	// After an error, fields keep their declared types and unknown ones are not indices.
	twin := "\ntype Twin\n    k : float\n"
	broken := strings.Replace(lib, "x *i w.k + w.b", "x *o w.b + w.k + w.nothing", 1) + twin
	c.open("lib.tensy", broken)
	for mark, want := range map[string]string{"w.‸k": "field of `Layer`", "w.no‸thing": "null"} {
		if got := c.ask("hover", "lib.tensy", broken, mark); !strings.Contains(got, want) {
			t.Errorf("%s gave %s", mark, got)
		}
	}
	c.open("lib.tensy", lib)
	// Errors follow the unsaved text of the other file.
	if got := c.open("app.tensy", strings.Replace(app, "dense(x, w)", "dense(x)", 1)); !strings.Contains(got, `"line":4`) {
		t.Error(got)
	}
	if got := c.ask("rename", "lib.tensy", lib, "w.‸k", object{"newName": "kernel"}); !strings.Contains(got, "fix the errors first") {
		t.Error(got)
	}
}

// Completion must work while the line is unfinished.
// A folder without a standard library uses the one in the command, which cannot change.
func TestLibrary(t *testing.T) {
	text := "f(x[i]) = softmax{i}(x)\n\ng(x[i]) = znorm(x, 1e-5)\n\nmain() = rand(hash(1, 2, 3))\n"
	c := start(t, map[string]string{"other.tensy": "main() = 2\n"})
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for _, x := range [][3]string{{"hover", "soft‸max{", "softmax(x[(i) ...])"}, {"definition", "soft‸max{", "null"}, {"rename", "soft‸max{", "the standard library needs the name 'softmax'"},
		{"rename", "ha‸sh(", "'hash' is part of the language"}, {"rename", "= ra‸nd(", "'rand' is part of the language"}, {"hover", "ha‸sh(", "hash(seed : int, part : int) → int"},
		{"rename", "f(x[‸i", "newText"}, {"rename", "g(x[‸i", "List the indices of its calls, as in f{letter}(x)"}} {
		if got := c.ask(x[0], "a.tensy", text, x[1], object{"newName": "letter"}); !strings.Contains(got, x[2]) {
			t.Errorf("%s at %s gave %s", x[0], x[1], got)
		}
	}
	// Hovering tells which indices have random numbers of their own.
	text = "noisy(x[...]) = x + normal()\n\nf(x[b])\n    high = for k < 3: rand()\n    (sum{k} high) * noisy(x)\n\ng() = rand()\n\nh() = rand(1)\n"
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for mark, want := range map[string]string{"k < 3: ra‸nd": "A new number for each `k` in each call.", "+ nor‸mal": "A new number for each `...` in each call.", "g() = ra‸nd": "One number for each call.", "h() = ra‸nd": "rand(seed : int) → float"} {
		if got := c.ask("hover", "a.tensy", text, mark); !strings.Contains(got, want) || strings.HasPrefix(mark, "h()") && strings.Contains(got, "number for each") {
			t.Errorf("hover at %s gave %s", mark, got)
		}
	}
	// A file's own function comes first, but only there.
	text = "relu(x[i]) = sum{i} x\n\nf(x[i]) = relu(x)\n"
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for _, x := range [][3]string{{"hover", "= re‸lu", "relu(x[i]) → float"}, {"definition", "= re‸lu", "a.tensy"}, {"rename", "= re‸lu", "newText"}, {"completion", "= re‸lu", "relu(x[i]) → float"}} {
		if got := c.ask(x[0], "a.tensy", text, x[1], object{"newName": "total"}); !strings.Contains(got, x[2]) {
			t.Errorf("%s at %s gave %s", x[0], x[1], got)
		}
	}
	text = "g(x[i]) = relu(x)\n"
	c.open("c.tensy", text)
	if got := c.ask("hover", "c.tensy", text, "re‸lu"); !strings.Contains(got, "relu(x[...]) → [...]float") {
		t.Error(got)
	}
}

// An index can have the name of a function, here one of the standard library, and stays an index everywhere.
func TestIndexNamedLikeFunction(t *testing.T) {
	text := "low(x[t d], down[d rank], up[rank d]) = x *d down *rank up\n\nrank(x[i]) = sum{i} x\n\norder(x[rank]) = rank{rank}(x)\n"
	c := start(t, map[string]string{"a.tensy": text})
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for mark, want := range map[string]string{"down[d ra‸nk": "index rank", "*ra‸nk up": "index rank", "x[ra‸nk]": "index rank", "{ra‸nk}": "index rank", "= ra‸nk{": "rank(x[i]) → float"} {
		if got := c.ask("hover", "a.tensy", text, mark); !strings.Contains(got, want) {
			t.Errorf("%s gave %s", mark, got)
		}
	}
	for mark, want := range map[string]int{"*ra‸nk up": 3, "{ra‸nk}": 2, "= ra‸nk{": 2} {
		if got := c.ask("rename", "a.tensy", text, mark, object{"newName": "place"}); strings.Count(got, "newText") != want {
			t.Errorf("renaming at %s should change %d places, not %s", mark, want, got)
		}
	}
}

// The ends of a slice are expressions, and its indices are names like all others.
func TestSlices(t *testing.T) {
	text := "cut(x[p], start : int) = x{p[start:x.p - 1] → q}\n"
	c := start(t, nil)
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for mark, want := range map[string]int{"[sta‸rt": 2, "x.‸p": 3, "→ ‸q": 1} {
		if got := c.ask("rename", "a.tensy", text, mark, object{"newName": "r"}); strings.Count(got, "newText") != want {
			t.Errorf("renaming at %s should change %d places, not %s", mark, want, got)
		}
	}
	if got := c.ask("hover", "a.tensy", text, "→ ‸q"); !strings.Contains(got, "`{p[…] → q}`") {
		t.Error(got)
	}
}

// The names and the indices of an unpacking are symbols like others.
func TestUnpacking(t *testing.T) {
	text := "index\n    j : Part\n\nf(z[j t]) → [t]\n    [j: low, high] = z\n    high - low\n"
	c := start(t, nil)
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for mark, name := range map[string]string{"[j: lo‸w": "low'", "[‸j: low": "j'"} {
		if got := c.ask("rename", "a.tensy", text, mark, object{"newName": name}); strings.Count(got, "newText") != 2 {
			t.Errorf("renaming at %s gives %s", mark, got)
		}
	}
	for mark, want := range map[string]string{", hi‸gh": "high[t]float", "[‸j: low": "Part"} {
		if got := c.ask("hover", "a.tensy", text, mark); !strings.Contains(got, want) {
			t.Errorf("hover at %s gives %s", mark, got)
		}
	}
}

// Assertions about the result and positions along an array mention indices like everything else.
func TestClaims(t *testing.T) {
	text := "f(x[p], y[p], at : [e]&y.p) → [p]\n    assert out.p == x.p // 2 and y.p == out.p\n    (for p < x.p // 2: x[p=2 * p]) + sum{e} y[p=at]\n"
	c := start(t, nil)
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	for mark, want := range map[string]int{"f(x[‸p": 13, "&y.‸p": 13, "&‸y": 4, "‸x.p //": 4} {
		if got := c.ask("rename", "a.tensy", text, mark, object{"newName": "r"}); strings.Count(got, "newText") != want {
			t.Errorf("renaming at %s should change %d places, not %s", mark, want, got)
		}
	}
	if got := c.ask("hover", "a.tensy", text, "‸f(x"); !strings.Contains(got, "where y.p = x.p // 2") {
		t.Error(got)
	}
}

// The end of a signature shows what the lengths have to do with each other.
func TestHints(t *testing.T) {
	text := "half(x[p ...]) → [p ...] = for p < x.p // 2: x[p=2 * p]\nplain(x[p]) = 2 * x\nmiss(x[p],\n     y[p])  # a loss\n    mean{p} (half(x) - y)^2\n"
	c := start(t, nil)
	if got := c.open("a.tensy", text); got != "[]" {
		t.Error(got)
	}
	want := `[{"label":"where out.p = x.p // 2","paddingLeft":true,"position":{"character":24,"line":0}},{"label":"where y.p = x.p // 2","paddingLeft":true,"position":{"character":10,"line":3}}]`
	if got := c.ask("inlayHint", "a.tensy", text, "‸half"); got != want {
		t.Errorf("gives %s\nwant  %s", got, want)
	}
}

// Each file of a folder can have a main with names of its own.
func TestMains(t *testing.T) {
	text := "main(x[i k])\n    y = sum{k} x\n    y\n"
	c := start(t, map[string]string{"b.tensy": "main(x[n])\n    y = max{n} x\n    y\n"})
	if got := c.open("a.tensy", text); got != "[]" {
		t.Fatal(got)
	}
	for _, x := range [][2]string{{"‸main", "main(x[i k]) → [i]float"}, {"‸y = ", "y[i]float"}, {"‸y = ", "local of `main`"}, {"main(‸x", "x[i k]float"}} {
		if got := c.ask("hover", "a.tensy", text, x[0]); !strings.Contains(got, x[1]) {
			t.Errorf("hover at %s gave %s without %s", x[0], got, x[1])
		}
	}
	if got := c.ask("references", "a.tensy", text, "‸y = ", object{"context": object{"includeDeclaration": true}}); strings.Count(got, "range") != 2 {
		t.Errorf("y appears twice, not in %s", got)
	}
}

const letters = `index
    b   : Batch     # example
    p   : Position  # place
    c m : Channel   # feature
    k   # class

pool(x[b p c]) → [b p' c]
    n = x.p // 2
    for p' < n: x[p=2 * p']

halves(x[b p c]) = mean{k} for p' < x.p // 2, k < 2: x[p=2 * p' + k]

self(x[b p c], w[c k]) = attn(x, x{p → p'}, x{p → p'}) *c w
`

// An index block explains its letters everywhere in the file.
func TestIndices(t *testing.T) {
	c := start(t, nil)
	if got := c.open("a.tensy", letters); got != "[]" {
		t.Fatal(got)
	}
	for _, x := range []struct {
		method, mark, to string
		want             []string
	}{
		{"hover", "for ‸p' < n", "", []string{"index p' : Position\np' < n\n", "\n\nplace"}},
		{"hover", "[b p ‸c], w", "", []string{"index c : Channel", "\n\nfeature", "Index of `x[b p c]`"}},
		{"hover", "w[c ‸k]", "", []string{"index k\n", "\n\nclass"}},
		{"hover", "‸c m :", "", []string{"index c : Channel", "\n\nfeature"}},
		{"hover", ": Chan‸nel", "", []string{"tag Channel", "Tag of `c`, `m`."}},
		{"hover", "at‸tn(", "", []string{"# here: attn{c p' c} →"}},
		{"hover", "at‸tn(", "", []string{"s : Position  # entry that attention reads", "[b p c]float\nindex\n    c : Channel   # feature\n    p : Position  # place\n    b : Batch     # example\n```"}},
		{"hover", "‸pool(x", "", []string{"→ [b p' c]float\n    where out.p' = x.p // 2\nindex\n    b : Batch     # example\n    p : Position  # place\n    c : Channel   # feature\n```"}},
		{"hover", ", ‸w[c", "", []string{"w[c k]float\nindex\n    c : Channel  # feature\n    k            # class\n```"}},
		{"hover", "pool(x[‸b", "", []string{"Only passed along. Every `b` is computed on its own, in the same way."}},
		{"hover", "pool(x[b ‸p", "", []string{"Used by\n- `x.p`, `[p=…]`"}},
		{"hover", "self(x[b ‸p", "", []string{"Renamed to `p'`."}},
		{"hover", "x{p → ‸p'}, x", "", []string{"Used by\n- `*s` in `attn`\n- `max{i}`, `sum{i}` in `softmax`, through `attn`\n\nRenamed from `p`."}},
		{"hover", "‸b   : B", "", []string{"Only passed along in this file."}},
		{"hover", "‸p   : P", "", []string{"Used in\n- `pool`: `x.p`, `[p=…]`, `p'` as a number", "\n- `self`: `*s` in `attn`\n"}},
		{"hover", "for ‸p' < x", "", []string{"index p' : Position\np' < x.p // 2", "\n\nplace", "Used by\n- `p'` as a number"}},
		{"hover", "* p' + ‸k", "", []string{"index k\nk < 2", "`mean{k}`"}},
		{"definition", "* p' + ‸k", "", []string{`"line":4`}},
		{"references", "‸k   #", "", []string{`"line":10`, `"line":12`}},
		{"rename", "w[c ‸k]", "q", []string{"newText"}},
		{"rename", "x[b p ‸c], w", "m", []string{"newText"}},
		{"rename", "x[b p ‸c], w", "q", []string{"'c' and 'q' need the same tag in the index block of a.tensy"}},
		{"rename", "‸p   : P", "t", []string{`"character":4,"line":2`, `"character":10,"line":7`, `"newText":"t'"`}},
		{"rename", "‸p   : P", "t'", []string{"cannot be a name"}},
		{"rename", "‸p   : P", "b", []string{"already used"}},
		{"rename", "‸Batch", "Example", []string{"newText"}},
	} {
		got := c.ask(x.method, "a.tensy", letters, x.mark, object{"newName": x.to, "context": object{"includeDeclaration": true}})
		for _, w := range x.want {
			if !strings.Contains(got, w) {
				t.Errorf("%s at %s gave\n%s\nwithout %s", x.method, x.mark, got, w)
			}
		}
	}
	for mark, want := range map[string][]string{"    q : ‸": {`"Position"`, `"Batch"`}, "x[b p c‸": {`"c"`, "Channel index"}} {
		text := strings.Replace(letters, "    k   # class", "    q : ", 1)
		if strings.HasPrefix(mark, "x") {
			text = letters
		}
		c.open("a.tensy", text)
		got := c.ask("completion", "a.tensy", text, mark)
		for _, w := range want {
			if !strings.Contains(got, w) || strings.Contains(got, `"dense"`) {
				t.Errorf("%s gave %s without %s", mark, got, w)
			}
		}
	}
}

func TestComplete(t *testing.T) {
	c := start(t, map[string]string{"lib.tensy": lib})
	c.open("app.tensy", app)
	for _, x := range []struct {
		line, mark string
		want, not  []string
	}{
		{"    q = w.", "q = w.‸", []string{`"k"`, `"b"`, "[i o]float field"}, []string{`"dense"`}},
		{"    q = x *", "x *‸", []string{`"n"`, `"i"`, `"j"`}, []string{`"dense"`}},
		{"    q = sum{", "sum{‸", []string{`"n"`}, []string{`"y"`}},
		{"    q = x[n=", "x[n=‸", []string{`"y"`, `"eps"`}, nil},
		{"    q = de", "q = de‸", []string{`"size"`, `"y"`, `"eps"`, `"sum"`, `"exp"`, `"for"`, `"lib"`, `"softmax"`}, []string{`"dense"`, `"Layer"`}},
		{"    q = lib.", "q = lib.‸", []string{`"dense"`, `"square"`, `"Layer"`, "→ [o ...]float"}, []string{`"y"`}},
		{"g(x : ", "g(x : ‸", []string{`"float"`, `"lib"`}, []string{`"dense"`, `"Layer"`}},
		{"g(x : lib.", "g(x : lib.‸", []string{`"Layer"`}, []string{`"float"`}},
		{"    q = 1  # w.", "# w.‸", []string{"[]"}, nil},
	} {
		text := strings.Replace(app, "    v = y + eps", x.line, 1)
		c.open("app.tensy", text)
		got := c.ask("completion", "app.tensy", text, x.mark)
		for _, w := range x.want {
			if !strings.Contains(got, w) {
				t.Errorf("%q gave %s without %s", x.mark, got, w)
			}
		}
		for _, w := range x.not {
			if strings.Contains(got, w) {
				t.Errorf("%q gave %s", x.mark, w)
			}
		}
	}
}

func BenchmarkTable(b *testing.B) {
	files := sources(b)
	for b.Loop() {
		newTable(files)
	}
}

// A plan is checked against the programs in its folder, and its paths lead to them.
func TestPlanFiles(t *testing.T) {
	c := start(t, map[string]string{"lib.tensy": lib, "app.tensy": app})
	text := "# how to run it\nloss/y:         bf16; log rms\nloss/acc:       recompute\nlib/y:          log\ny/dense[o=::2]: log square\nloss/v:         tile 3\nloss/\nloss/y: compute \nz:  log s\n"
	got := c.open("app.plan", text)
	for _, want := range []string{"'lib/y' matches nothing to log", "there is no setting 'tile'", "a line needs a path and a setting", "compute needs one of", "there is no function 's'"} {
		if !strings.Contains(got, want) {
			t.Errorf("the errors lack %q: %s", want, got)
		}
	}
	if n := strings.Count(got, `"message"`); n != 5 {
		t.Errorf("%d errors, not 5: %s", n, got)
	}
	for _, x := range []struct {
		method, mark string
		want         []string
	}{
		{"hover", "loss/‸y:         bf16", []string{"y[n o]float", "local of `loss`", "Leads to", "loss/y"}},
		{"hover", "‸loss/acc", []string{"loss(x[n i]float", "Leads to"}},
		{"hover", "y/den‸se", []string{"Apply one layer.", "loss/y/dense"}},
		{"hover", "recom‸pute", []string{"Repeat the steps"}},
		{"hover", "log squ‸are", []string{"square(x[i]) → float"}},
		{"hover", "# ho‸w to", []string{"null"}},
		{"definition", "loss/a‸cc", []string{"app.tensy", `"line":7`}},
		{"definition", "y/den‸se", []string{"lib.tensy", `"line":6`}},
		{"definition", "log squ‸are", []string{"lib.tensy"}},
		{"completion", "loss/‸\n", []string{`"label":"acc"`, `"label":"y"`, `"label":"z"`}},
		{"completion", "y/‸dense", []string{`"label":"dense"`}},
		{"completion", "loss/v:         ‸tile", []string{`"label":"recompute"`, `"label":"log"`}},
		{"completion", "compute ‸", []string{`"label":"tf32"`, `"label":"bf16"`}},
		{"completion", "log ‸s", []string{`"label":"rms"`, `"label":"lib.square"`}},
		{"formatting", "‸loss/acc", []string{"null"}},
		{"documentSymbol", "‸loss/acc", []string{"null"}},
	} {
		got := c.ask(x.method, "app.plan", text, strings.TrimSuffix(x.mark, "\n"))
		for _, w := range x.want {
			if !strings.Contains(got, w) {
				t.Errorf("%s at %s gave\n%s\nwithout %s", x.method, x.mark, got, w)
			}
		}
	}
	// Two programs can both have a function for logging, and a run sees only its own.
	c.open("twin.tensy", "square(x[(i)]) = sum{i} x^2\n")
	if got := c.open("run.plan", "loss/y: log square\n"); got != "[]" {
		t.Error(got)
	}
	// A new name in the program shows up as an error in the plan.
	if got := c.open("run.plan", "loss/acc: recompute\n"); got != "[]" {
		t.Error(got)
	}
	c.open("app.tensy", strings.ReplaceAll(app, "acc", "total"))
	if got := c.open("run.plan", "loss/acc: recompute\n"); !strings.Contains(got, "'loss/acc' matches no loop") {
		t.Errorf("after the renaming, the plan gives %s", got)
	}
}
