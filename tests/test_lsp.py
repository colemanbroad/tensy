"""Tests for Tensy hover, go-to-definition, highlights, symbols, and stdio LSP."""

from hashlib import sha256
from tempfile import TemporaryDirectory
import glob
import io
import json
import os
from pathlib import Path
import unittest

from tensy.complete import completions
from tensy.hover import definition, document_symbols, highlights, hover
from tensy.infer import analyze
from tensy.inspection import inspect_shapes, inspection_hover
from tensy.lsp import analyze_doc, read_msg, send_msg, serve
from tensy.rename import prepare_rename, rename_symbol


def _frame(msg: dict) -> bytes:
    body = json.dumps(dict(msg, jsonrpc="2.0")).encode("utf-8")
    return b"Content-Length: %d\r\n\r\n" % len(body) + body


class TestHoverAndNavigation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = sorted(glob.glob("examples/*.tensy"))
        cls.texts = {os.path.abspath(p): Path(p).read_text(encoding="utf-8") for p in cls.paths}
        cls.analysis = analyze(list(cls.texts.items()))

    def _pos(self, rel_path: str, snippet: str, offset: int = 0):
        abspath = os.path.abspath(rel_path)
        lines = self.texts[abspath].splitlines()
        for idx, line in enumerate(lines):
            if snippet in line:
                return abspath, idx, line.index(snippet) + offset
        raise AssertionError(f"snippet {snippet!r} not found in {rel_path}")

    def test_numeric_bindings(self):
        src = """type Time int
t : Time = 3
size(x[i]) = x + i
ramp(x[i]) = for k in i. x + k
"""
        path = "numeric.tensy"
        an = analyze([(path, src)])
        self.assertIn("type Time int", hover(an, path, src, 1, 5))
        self.assertEqual(definition(an, path, src, 1, 5), (path, 0, 5, 9))
        for line, label in [(2, "Index parameter `i`"), (3, "k : int")]:
            col = len(src.splitlines()[line]) - 1
            self.assertIn(label, hover(an, path, src, line, col))
            self.assertEqual(definition(an, path, src, line, col), (path, line, 7, 8))

    def test_reference_target_binds_an_index(self):
        src = "count(x : [c b]&a) = a\n"
        an = analyze([("p", src)])
        self.assertEqual(an.diags, [])
        self.assertEqual(an.funcs["count"].in_dims, ["c", "b", "a"])
        target, use = src.index("&a") + 1, src.rindex("a")
        self.assertIn("Index parameter `a`", hover(an, "p", src, 0, use))
        self.assertEqual(definition(an, "p", src, 0, use), ("p", 0, target, target + 1))

    def test_comprehension_local(self):
        src = """f(x[p])
    q = 0
    y = for p.
        q = |p| - 1 - p
        x[p=q]
    y + q
"""
        an = analyze([("p", src)])
        self.assertEqual(an.diags, [])
        self.assertIn("q : int", hover(an, "p", src, 4, 12))
        self.assertEqual(definition(an, "p", src, 4, 12), ("p", 3, 8, 9))
        self.assertEqual(definition(an, "p", src, 5, 8), ("p", 1, 4, 5))
        self.assertEqual(highlights(an, "p", src, 4, 12), [(3, 8, 9), (4, 12, 13)])

    def test_iteration_local_reads(self):
        src = """b c : [a]int
d : [a b c]int
partial(x[a b c d]) = for a b. x + d
full(x[a b c d]) = for d. x + |d|
"""
        an = analyze([("p", src)])
        self.assertEqual(an.diags, [])
        for row, x_type, d_type in [(2, "[c d]float", "[c]int"), (3, "float", "int")]:
            line = src.splitlines()[row]
            x = line.index("x +")
            self.assertIn("x : " + x_type, hover(an, "p", src, row, x))
            self.assertIn("d : " + d_type, hover(an, "p", src, row, line.rindex("d")))
            self.assertEqual(definition(an, "p", src, row, x)[2], line.index("x["))
        self.assertEqual(an.funcs["full"].return_shape.axes, ("a", "b", "c", "d"))

    def test_index_parameter_arity(self):
        for file, snippet, offset, expected in [
            ("stdlib", "softmax(x[i ...]", 10, "one index or a group"),
            ("patches", "windows(x : [p", 13, "single index for a scalar coordinate"),
            ("patches", "patch(x[(s)]", 2, "patch(x[(s)], fill : float) -> [(s) (k)]"),
            ("patches", "→ [(s) (k)]", 8, "patch{k=k}"),
            ("patches", "s' = (s - k)", 0, "One length per index in `s`"),
        ]:
            path, line, col = self._pos(f"examples/{file}.tensy", snippet, offset)
            self.assertIn(expected, hover(self.analysis, path, self.texts[path], line, col))

    def test_graph_extent_navigation(self):
        path, line, col = self._pos("examples/graph_rows.tensy", "softmax{e}", 8)
        text = self.texts[path]
        generic = hover(self.analysis, path, text, line, col)
        self.assertIn("Index parameter `e` of `gat_rows`", generic)
        generic_index = self.analysis.symbols.at(path, line, col)[1]
        self.assertEqual(generic_index.kind, "index parameter")
        self.assertIn("Reducing `e` keeps `v`", generic)
        self.assertIn("sr : [v e ...]&v", generic)
        self.assertNotIn("e : [v]int", generic)
        _, header, index = self._pos("examples/graph_rows.tensy", "[v e ...]", 3)
        self.assertEqual(definition(self.analysis, path, text, line, col), (path, header, index, index + 1))
        _, line, col = self._pos("examples/graph_rows.tensy", "src[v=sr]", 6)
        self.assertIn("index `v` of `x : [v m ...]float`", hover(self.analysis, path, text, line, col))
        signature = text.splitlines()[header]
        vertex = signature.index("x[v") + 2
        self.assertEqual(definition(self.analysis, path, text, header, signature.index("&v") + 1),
                         (path, header, vertex, vertex + 1))
        _, line, col = self._pos("examples/graph_rows.tensy", "ag = sum{e}", 9)
        self.assertIn("e : [v]int", hover(self.analysis, path, text, line, col))
        packed = self.analysis.symbols.at(path, line, col)[1]
        self.assertEqual(packed.parents, ("v",))
        self.assertNotEqual(generic_index.definition, packed.definition)
        _, row, start = self._pos("examples/graph_rows.tensy", "e : [v]int")
        self.assertEqual(definition(self.analysis, path, text, line, col), (path, row, start, start + 1))
        self.assertEqual(self.analysis.funcs["gat_rows"].return_shape, self.analysis.funcs["gat"].return_shape)

    def test_double_prime_index(self):
        path, line, col = self._pos("examples/unet.tensy", '[b p c"]float', 6)
        text = self.texts[path]
        self.assertIn('c" : Chan', hover(self.analysis, path, text, line, col))
        _, row, start = self._pos("examples/unet.tensy", 'c" c0')
        self.assertEqual(definition(self.analysis, path, text, line, col), (path, row, start, start + 2))

    def test_decoder_skip_navigation(self):
        for model in ("decoder", "unet_levels"):
            path, row, col = self._pos(f"examples/{model}.tensy", "skips, bottom = scan")
            _, line, use = self._pos(path, "state, skips", 7)
            text = self.texts[path]
            history = hover(self.analysis, path, text, row, col)
            self.assertIn("skips : [l b p c]float", history)
            self.assertIn("p : [l]int", history)
            self.assertIn("c : [l]int", history)
            md = hover(self.analysis, path, text, line, use)
            self.assertIn("skips : [b p c]float", md)
            self.assertIn("before each step of `l`", history)
            self.assertIn("last to first", md)
            self.assertIn("p : int", md)
            self.assertNotIn("p : [l]int", md)
            self.assertEqual(definition(self.analysis, path, text, line, use), (path, row, col, col + 5))
            items = {i["label"]: i["detail"] for i in completions(self.analysis, path, text, line, use)}
            self.assertEqual(items["skips"], "[b p c]float")
            self.assertEqual(items["state"], "[b p1 c1]float")
            encoder = {i["label"]: i["detail"] for i in completions(self.analysis, path, text, row + 1, 8)}
            self.assertEqual(encoder["state"], "[b p c]float")
            self.assertNotIn("skips", encoder)
        path, line, col = self._pos("examples/decoder.tensy", "decoder_step(state")
        call = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("final p from scan", call)
        self.assertNotIn("$", call)

    def test_local_result_length(self):
        src = """trim(x[p]) → [p']
    p' = p - 1
    for p'. x[p=p']
size(x[p])
    y = trim(x)
    p'
"""
        an = analyze([("local", src)])
        self.assertIn("p' : int", hover(an, "local", src, 5, 4))
        self.assertEqual(definition(an, "local", src, 5, 4), ("local", 4, 8, 15))
        self.assertIsNone(prepare_rename(an, "local", src, 5, 4))
        self.assertIn("p'", {item["label"] for item in completions(an, "local", src, 5, 5)})

    def test_inferred_field_index(self):
        path, row, start = self._pos("examples/graph_rows.tensy", "h = g[v=pick]", 4)
        _, line, use = self._pos("examples/graph_rows.tensy", "*e' g.x", 1)
        text = self.texts[path]
        self.assertIn("e' : [s]int = e[v=pick]", hover(self.analysis, path, text, line, use))
        self.assertEqual(definition(self.analysis, path, text, line, use),
                         (path, row, start, start + len("g[v=pick]")))
        items = completions(self.analysis, path, text, line, use)
        self.assertTrue(any(i["label"] == "e'" and "[s e']float" in i["detail"] for i in items))

    def test_inferred_result_axes(self):
        path, line, col = self._pos("examples/pyramid.tensy", "bottleneck(")
        md = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("p' : int", md)
        self.assertIn("c' : int", md)
        self.assertIn("x[l=l - 1]", md)
        self.assertNotIn("$", md)

    def test_scan_step_extent_navigation(self):
        path, line, col = self._pos("examples/encoder.tensy", "[l b p c]", 5)
        text = self.texts[path]
        md = hover(self.analysis, path, text, line, col)
        self.assertIn("p : [l]int", md)
        self.assertNotIn("|p|", md)
        _, row, start = self._pos("examples/encoder.tensy", "state = x", 8)
        self.assertEqual(definition(self.analysis, path, text, line, col), (path, row, start, start + 1))
        _, line, col = self._pos("examples/encoder.tensy", "pool_project(state", 13)
        md = hover(self.analysis, path, text, line, col)
        self.assertIn("state : [b p c]float", md)
        self.assertIn("c : int", md)
        self.assertIn("p : int", md)

    def test_selected_length_is_integer(self):
        src = "t : [b]int\nf(pick : [s]&b)\n    q = t[b=pick]\n    q\n"
        result = analyze([("length.tensy", src)])
        self.assertEqual(result.diags, [])
        self.assertIn("q : [s]int", hover(result, "length.tensy", src, 2, 4))

    def test_selected_extent_navigation(self):
        path, row, col = self._pos("examples/dependent.tensy", "rows[t'=ends]", 5)
        text = self.texts[path]
        for offset in (0, 3):
            md = hover(self.analysis, path, text, row, col + offset)
            self.assertIn("t' : [s]Time", md)
            self.assertIn("= t[b=pick]", md)
        dest = definition(self.analysis, path, text, row, col)
        _, site, q = self._pos("examples/dependent.tensy", "t'   = t[b=pick]")
        self.assertIn("t' : [s]Time", hover(self.analysis, path, text, site, q))
        self.assertEqual(dest, (path, site, q, q + 2))
        _, header, pos = self._pos("examples/dependent.tensy", "pos : [b]&t")
        self.assertIn("pos : [b]&t", hover(self.analysis, path, text, header, pos))
        _, header, ix = self._pos("examples/dependent.tensy", "&t", 1)
        _, decl, start = self._pos("examples/dependent.tensy", "t : [b]Time")
        for line, column in [(header, ix), (decl, start)]:
            md = hover(self.analysis, path, text, line, column)
            self.assertIn("t : [b]Time", md)
            self.assertEqual(md, "```tensy\nt : [b]Time\n```")
        self.assertEqual(definition(self.analysis, path, text, header, ix),
                         (path, decl, start, start + 1))

    def test_edit_rechecks_cached_sibling_against_unsaved_text(self):
        uri = "file:///virtual/main.tensy"
        sibling = "file:///virtual/lib.tensy"
        texts = {uri: "f(x[i]) = g(x)\n", sibling: "g(x[i]) = x\n"}
        first = analyze_doc(uri, texts)
        self.assertEqual(first.funcs["f"].return_shape.axes, ("i",))
        texts[sibling] = "g(x[i]) = sum{i} x\n"
        second = analyze_doc(uri, texts)
        self.assertIs(first.programs[0], second.programs[0])
        self.assertEqual(second.funcs["f"].return_shape.axes, ())
        self.assertEqual(first.funcs["f"].return_shape.axes, ("i",))

    def test_hover_local_tensor_shows_inferred_dims(self):
        path, line, col = self._pos("examples/jem.tensy", "tg = tl[(gz gy gx) = ti]", 0)
        md = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("tg :", md)
        for ax in ("tgt", "b", "gz", "gy", "gx", "proto"):
            self.assertIn(ax, md)
        # Also shows domain for each known index!
        self.assertIn("indices:", md)
        self.assertIn("`b`: `Batch`", md)
        self.assertIn("`proto`: `Proto`", md)

        # Bounded untyped index + parameter hover in gpt2.tensy
        path_g, line_g, col_g = self._pos("examples/gpt2.tensy", "z  = x *dim p.w + p.bw", 0)
        md_g = hover(self.analysis, path_g, self.texts[path_g], line_g, col_g)
        self.assertIn("`pos`: `Seq`", md_g)
        self.assertIn("`j`", md_g)
        self.assertIn("`h`: `Head`", md_g)
        self.assertIn("`c`: `HeadDim`", md_g)

        # Generic stdlib tensor shows index without crashing when domain is unknown
        path_s, line_s, col_s = self._pos("examples/stdlib.tensy", "softmax(x[i ...])", 8)
        md_s = hover(self.analysis, path_s, self.texts[path_s], line_s, col_s)
        self.assertIn("indices: `i`", md_s)

    def test_hover_cross_file_function_call(self):
        path, line, col = self._pos("examples/gpt2.tensy", "attn_masked{pos", 1)
        md = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("attn_masked(", md)
        self.assertIn("-> [t e ...]float", md)

    def test_hover_struct_field_and_bounded_index(self):
        path, line, col = self._pos("examples/gpt2.tensy", "z[j = 0]", 2)
        md = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("j = 3", md)

        path, line, col = self._pos("examples/gpt2.tensy", "p.we[vo=tk]", 2)
        md = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("[vo dim]float", md)
        self.assertIn("GptW", md)

    def test_goto_definition_across_files(self):
        # Jump from jem.tensy -> vit3d.tensy (`residreg`)
        path, line, col = self._pos("examples/jem.tensy", "residreg{(gz gy gx)", 1)
        hit = definition(self.analysis, path, self.texts[path], line, col)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit[0].endswith("examples/vit3d.tensy"))

        # Jump from jem.tensy -> stdlib.tensy (`softmax`)
        path, line, col = self._pos("examples/jem.tensy", "softmax{proto}(tg)", 1)
        hit = definition(self.analysis, path, self.texts[path], line, col)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit[0].endswith("examples/stdlib.tensy"))

    def test_highlights_local_vs_global(self):
        # Local `a` inside `gptblock` should stay inside `gptblock`, not hit other functions
        path, line, col = self._pos("examples/gpt2.tensy", "a = layernorm{dim}(x,", 0)
        spans = highlights(self.analysis, path, self.texts[path], line, col)
        rows = [r for r, _, _ in spans]
        self.assertEqual(rows, [line, line + 1])

        # Param `x` on `jemhead` header must highlight `jemhead`'s own body (not previous `headmlp`!)
        path_j, line_j, col_j = self._pos("examples/jem.tensy", "jemhead(x[dim ...]", 8)
        spans_j = highlights(self.analysis, path_j, self.texts[path_j], line_j, col_j)
        self.assertEqual([r for r, _, _ in spans_j], [line_j, line_j + 1])
        self.assertIn("parameter of `jemhead`", hover(self.analysis, path_j, self.texts[path_j], line_j, col_j))

    def test_hover_and_goto_dim_bound_alias(self):
        path, line, col = self._pos("examples/unetr.tensy", "tok(z[l=3]", 1)
        md = hover(self.analysis, path, self.texts[path], line, col)
        self.assertIn("tok = upconv_nb{n m r d → p4 c4}", md)
        self.assertIn("specialization of `upconv_nb(", md)

        hit = definition(self.analysis, path, self.texts[path], line, col)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertTrue(hit[0].endswith("examples/unetr.tensy"))
        self.assertIn("tok", self.texts[path].splitlines()[hit[1]])

    def test_hover_per_file_domains_and_receiver_aware_fields(self):
        # In unet.tensy, `p` is Spatial and `c` is Chan (NOT unetr.tensy's Voxel / HeadDim!)
        path, line, col = self._pos("examples/unet.tensy", "dconv(x[b p c]", 10)
        self.assertIn("p : Spatial", hover(self.analysis, path, self.texts[path], line, col))
        self.assertIn("c : Chan", hover(self.analysis, path, self.texts[path], line, col + 2))

        # In unetr.tensy, `p` is Voxel and `c` is HeadDim
        path_r, line_r, col_r = self._pos("examples/unetr.tensy", "res(x[b p c]", 8)
        self.assertIn("p : Voxel", hover(self.analysis, path_r, self.texts[path_r], line_r, col_r))
        self.assertIn("c : HeadDim", hover(self.analysis, path_r, self.texts[path_r], line_r, col_r + 2))

        # Receiver-aware field hover & goto: `.wa` in unet.tensy resolves to DConvW, not GptMlpW
        path_f, line_f, col_f = self._pos("examples/unet.tensy", ".wa", 1)
        md_f = hover(self.analysis, path_f, self.texts[path_f], line_f, col_f)
        self.assertIn("field of `DConvW`", md_f)
        self.assertIn("[u c c']float", md_f)
        hit_f = definition(self.analysis, path_f, self.texts[path_f], line_f, col_f)
        self.assertIsNotNone(hit_f)
        assert hit_f is not None
        self.assertTrue(hit_f[0].endswith("examples/unet.tensy"))

        path, row, col = self._pos("examples/unet_levels.tensy", "stages.down", 7)
        self.assertIn("down : DConvW", hover(self.analysis, path, self.texts[path], row, col))
        self.assertEqual(definition(self.analysis, path, self.texts[path], row, col)[:3],
                         self._pos(path, "down : DConvW", 0))

        # Field declaration inside `type UNetW`: `d1` / `d2` show `DConvW` (NOT gpt2's `d1 = 0.9` / `d2 = 0.999`!)
        path_u, line_u, col_u = self._pos("examples/unet.tensy", "inc d1 d2 d3 d4", 4)
        md_d1 = hover(self.analysis, path_u, self.texts[path_u], line_u, col_u)
        self.assertIn("d1 : DConvW", md_d1)
        self.assertIn("field of `UNetW`", md_d1)
        md_d2 = hover(self.analysis, path_u, self.texts[path_u], line_u, col_u + 3)
        self.assertIn("d2 : DConvW", md_d2)
        self.assertNotIn("0.999", md_d2)

        # Axis `tok` in jem.tensy resolves to `tok : Tok` (NOT unetr.tensy's `tok = upconv_nb{...}` alias!)
        path_j, line_j, col_j = self._pos("examples/jem.tensy", "smallest{tok", 9)
        md_tok = hover(self.analysis, path_j, self.texts[path_j], line_j, col_j)
        self.assertIn("tok : Tok", md_tok)
        self.assertNotIn("upconv_nb", md_tok)
        hit_tok = definition(self.analysis, path_j, self.texts[path_j], line_j, col_j)
        self.assertIsNotNone(hit_tok)
        assert hit_tok is not None
        self.assertTrue(hit_tok[0].endswith("examples/jem.tensy"))
        edits_tok, err_tok = rename_symbol(self.analysis, path_j, self.texts[path_j], line_j, col_j, "tk")
        self.assertIsNone(err_tok)
        assert edits_tok is not None
        self.assertEqual(set(edits_tok.keys()), {path_j})

        # Loop-body local `resp` in gmm.tensy resolves to local `[n k]float` in `em`,
        # NOT unetr.tensy's global function `resp(x[b p c], k : ResProjW)`!
        path_m, line_m, col_m = self._pos("examples/gmm.tensy", "resp      = e_step", 0)
        md_resp = hover(self.analysis, path_m, self.texts[path_m], line_m, col_m)
        self.assertIn("resp : [n k]float", md_resp)
        self.assertIn("local in `em`", md_resp)
        self.assertNotIn("ResProjW", md_resp)
        hit_resp = definition(self.analysis, path_m, self.texts[path_m], line_m + 1, self.texts[path_m].splitlines()[line_m + 1].index("resp"))
        self.assertIsNotNone(hit_resp)
        assert hit_resp is not None
        self.assertEqual(hit_resp[0], path_m)
        self.assertEqual(hit_resp[1], line_m)
        edits_resp, err_resp = rename_symbol(self.analysis, path_m, self.texts[path_m], line_m, col_m, "gamma")
        self.assertIsNone(err_resp)
        assert edits_resp is not None
        self.assertEqual(set(edits_resp.keys()), {path_m})

    def test_document_symbols(self):
        path = os.path.abspath("examples/gpt2.tensy")
        syms = document_symbols(self.analysis, path)
        names = {s["name"] for s in syms}
        self.assertTrue({"GptW", "GptBlockW", "gpt2", "gptloss", "gpttrain"}.issubset(names))


class TestStdioLSP(unittest.TestCase):
    def test_sibling_references_and_diagnostics_follow_unsaved_edits(self):
        main = "file:///virtual/main.tensy"
        lib = "file:///virtual/my%20lib.tensy"

        def opened(uri, text):
            return dict(method="textDocument/didOpen", params=dict(textDocument=dict(uri=uri, text=text)))

        def refs(id_, include):
            return dict(id=id_, method="textDocument/references", params=dict(
                textDocument=dict(uri=main), position=dict(line=0, character=10),
                context=dict(includeDeclaration=include)))

        requests = [
            dict(id=1, method="initialize"),
            opened(main, "f(x[i]) = g(x)\n"),
            opened(lib, "g(x[i]) = x\n"),
            refs(2, True),
            refs(3, False),
            dict(method="textDocument/didChange", params=dict(
                textDocument=dict(uri=lib), contentChanges=[dict(text="h(x[i]) = x\n")])),
            refs(4, True),
            dict(method="textDocument/didClose", params=dict(textDocument=dict(uri=lib))),
        ]
        out = io.BytesIO()
        serve(io.BytesIO(b"".join(map(_frame, requests))), out)
        out.seek(0)
        messages = list(iter(lambda: read_msg(out), None))
        results = {m["id"]: m["result"] for m in messages if "id" in m}
        self.assertTrue(results[1]["capabilities"]["referencesProvider"])
        self.assertEqual([loc["uri"] for loc in results[2]], [main, lib])
        self.assertEqual(results[3], results[2][:1])
        self.assertEqual(results[4], [])
        reports = [m["params"] for m in messages if "method" in m]
        self.assertEqual([bool(r["diagnostics"]) for r in reports if r["uri"] == main],
                         [True, False, True, True])

    def test_jax_skip_history_and_reverse_read(self):
        try:
            import jax
        except ImportError:
            self.skipTest("JAX required for shape tracing")
        with TemporaryDirectory() as root:
            paths = [Path(root) / f"{name}.tensy" for name in ("stdlib", "encoder", "decoder")]
            for path in paths:
                path.write_bytes((Path("examples") / path.name).read_bytes())
            path = paths[-1]
            def tensor(*shape):
                return jax.ShapeDtypeStruct(shape, "float32")

            report = inspect_shapes(paths, "mini_unet", tensor(2, 8, 2),
                                    (tensor(2, 4), tensor(4, 8)), (tensor(6, 2), tensor(12, 4)))
            (path.parent / ".tensy-inspect.json").write_text(json.dumps(report))
            src = path.read_text()
            uri = path.as_uri()
            analysis = analyze_doc(uri, {uri: src})
            saved, read = [(i, line.index("skips")) for i, line in enumerate(src.splitlines()) if "skips" in line]
            history = inspection_hover(analysis, str(path), *saved)
            selected = inspection_hover(analysis, str(path), *read)
            self.assertLess(history.index("p=8"), history.index("p=4"))
            self.assertLess(selected.index("p=4"), selected.index("p=8"))
            edited = analyze_doc(uri, {uri: src + "# edited\n"})
            self.assertEqual(inspection_hover(edited, str(path), *read), "")

    def test_compiled_hover_expires_on_source_or_policy_change(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "f.tensy"
            policy = path.with_suffix(".prec")
            text = "f(x[i]) = x\n"
            policy.write_text("f/x: storage bf16\n")
            report = dict(Entry="f", PrecisionFile=str(policy), ScheduleFile="",
                          Inputs={str(path): sha256(text.encode()).hexdigest(),
                                  str(policy): sha256(policy.read_bytes()).hexdigest()},
                          Bindings=[dict(Source=str(path), Line=1, Col=2, Name="x", Context="f",
                                         Mode=dict(Storage="bf16", Lines=dict(Storage=1)),
                                         StorageOnly=True, DType="bf16", Dims=[4], Axes=["i"])])
            (path.parent / ".tensy-inspect.json").write_text(json.dumps(report))

            def inspect(src):
                analysis = analyze_doc(path.as_uri(), {path.as_uri(): src})
                return inspection_hover(analysis, str(path), 0, 10)

            md = inspect(text)
            self.assertIn("[i=4] bf16", md)
            self.assertIn("f.prec:1", md)
            self.assertNotIn("Compute", md)
            self.assertEqual(inspect(text + "# edited\n"), "")
            policy.write_text("*: f32\n")
            self.assertEqual(inspect(text), "")

    def test_full_lsp_session(self):
        gpt2_path = os.path.abspath("examples/gpt2.tensy")
        gpt2_uri = "file://" + gpt2_path
        gpt2_text = Path(gpt2_path).read_text(encoding="utf-8")
        # Find line of `xf = for l with x = x0`
        xp_line = next(i for i, l in enumerate(gpt2_text.splitlines()) if "xf = for l with" in l)
        xp_col = gpt2_text.splitlines()[xp_line].index("xf")

        requests = [
            dict(id=1, method="initialize", params={}),
            dict(method="textDocument/didOpen", params=dict(
                textDocument=dict(uri=gpt2_uri, languageId="tensy", version=1, text=gpt2_text)
            )),
            dict(id=2, method="textDocument/hover", params=dict(
                textDocument=dict(uri=gpt2_uri), position=dict(line=xp_line, character=xp_col)
            )),
            dict(id=3, method="textDocument/documentSymbol", params=dict(
                textDocument=dict(uri=gpt2_uri)
            )),
            dict(id=4, method="shutdown", params=None),
            dict(method="exit", params=None),
        ]

        in_buf = io.BytesIO(b"".join(_frame(r) for r in requests))
        out_buf = io.BytesIO()
        code = serve(in_buf, out_buf)
        self.assertEqual(code, 0)

        out_buf.seek(0)
        responses = []
        while (msg := read_msg(out_buf)) is not None:
            responses.append(msg)

        by_id = {m["id"]: m for m in responses if "id" in m}
        diags = [m for m in responses if m.get("method") == "textDocument/publishDiagnostics"]

        self.assertTrue(by_id[1]["result"]["capabilities"]["hoverProvider"])
        self.assertEqual(len(diags), 1)
        self.assertEqual(diags[0]["params"]["diagnostics"], [])
        self.assertIn("xf : [pos dim ...]float", by_id[2]["result"]["contents"]["value"])
        self.assertTrue(any(s["name"] == "gpt2" for s in by_id[3]["result"]))


class TestCompletion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = sorted(glob.glob("examples/*.tensy"))
        cls.texts = {os.path.abspath(p): Path(p).read_text(encoding="utf-8") for p in cls.paths}
        cls.analysis = analyze(list(cls.texts.items()))

    def _complete_after_insert(self, rel_path: str, anchor: str, inserted_line: str):
        """Insert a mid-edit incomplete line right after `anchor`, re-analyze, and complete at end of line."""
        abspath = os.path.abspath(rel_path)
        lines = self.texts[abspath].splitlines()
        idx = next(i for i, l in enumerate(lines) if anchor in l)
        new_lines = lines[: idx + 1] + [inserted_line] + lines[idx + 1 :]
        new_text = "\n".join(new_lines) + "\n"
        files = [(abspath, new_text)] + [(p, t) for p, t in self.texts.items() if p != abspath]
        analysis = analyze(files)
        return completions(analysis, abspath, new_text, idx + 1, len(inserted_line))

    def test_struct_field_and_chained_dot_completion_mid_edit(self):
        # Chained struct completion: `w.core.enc.` inside `sstream` in jem.tensy
        items = self._complete_after_insert("examples/jem.tensy", "se = patchembed(", "    tmp = w.core.enc.")
        labels = {it["label"]: it for it in items}
        self.assertEqual(set(labels.keys()), {"wp", "bp", "bl", "gn", "bn"})
        self.assertIn("[ch pz py px dim]float", labels["wp"]["detail"])

    def test_contraction_axis_completion_mid_edit(self):
        # `x *` inside `gptattn` suggests `x`'s axes (`pos`, `dim`) first
        items = self._complete_after_insert("examples/gpt2.tensy", "z  = x *dim p.w + p.bw", "    tmp = x *")
        top_two = [it["label"] for it in items[:2]]
        self.assertEqual(set(top_two), {"pos", "dim"})

    def test_indexing_and_brace_axis_completion_mid_edit(self):
        # `xl[` inside `residreg` (from `scan l : Layer`) suggests `xl`'s axes (`l`, `tok'`, `dim`) first
        items = self._complete_after_insert("examples/vit3d.tensy", "block{tok' dim}(x, p.bl)", "    tmp = xl[")
        top_three = [it["label"] for it in items[:3]]
        self.assertEqual(set(top_three), {"l", "tok'", "dim"})

        # `z{` inside `gptattn` suggests `z`'s axes (`pos`, `j`, `h`, `c`) first
        items = self._complete_after_insert("examples/gpt2.tensy", "z  = x *dim p.w + p.bw", "    tmp = z{")
        top_four = [it["label"] for it in items[:4]]
        self.assertEqual(set(top_four), {"pos", "j", "h", "c"})

    def test_type_completion_and_general_completion(self):
        items = self._complete_after_insert("examples/dependent.tensy", "b : Batch", "q : [b]Ti")
        self.assertIn("Time", {it["label"] for it in items})
        items = self._complete_after_insert("examples/dependent.tensy", "d : Feature", "pos : [b]&")
        self.assertIn("t", {it["label"] for it in items})

        # After `:` suggests primitives, struct types, and domains
        items = self._complete_after_insert("examples/gpt2.tensy", "type GptW", "    extra : Gpt")
        labels = {it["label"] for it in items}
        self.assertTrue({"GptW", "GptBlockW", "GptMlpW"}.issubset(labels))

        # General expression completion inside `klterm` includes locals with inferred shapes + cross-file funcs
        items = self._complete_after_insert("examples/jem.tensy", "tg = tl[(gz gy gx) = ti]", "    tmp = soft")
        labels = {it["label"]: it for it in items}
        self.assertIn("softmax", labels)
        self.assertIn("-> [i ...]float", labels["softmax"]["detail"])

        # Prefix matching locals (`t`) ranks local `tg` ahead of globals/funcs
        items = self._complete_after_insert("examples/jem.tensy", "tg = tl[(gz gy gx) = ti]", "    tmp = t")
        tg_item = next(it for it in items if it["label"] == "tg")
        self.assertIn("proto", tg_item["detail"])
        self.assertTrue(tg_item["sortText"].startswith("0_"))

    def test_lsp_completion_over_stdio(self):
        gpt2_path = os.path.abspath("examples/gpt2.tensy")
        gpt2_uri = "file://" + gpt2_path
        lines = self.texts[gpt2_path].splitlines()
        idx = next(i for i, l in enumerate(lines) if "z  = x *dim p.w + p.bw" in l)
        edited = "\n".join(lines[: idx + 1] + ["    tmp = p."] + lines[idx + 1 :]) + "\n"

        requests = [
            dict(id=1, method="initialize", params={}),
            dict(method="textDocument/didOpen", params=dict(
                textDocument=dict(uri=gpt2_uri, languageId="tensy", version=1, text=edited)
            )),
            dict(id=2, method="textDocument/completion", params=dict(
                textDocument=dict(uri=gpt2_uri), position=dict(line=idx + 1, character=len("    tmp = p."))
            )),
            dict(id=3, method="shutdown", params=None),
            dict(method="exit", params=None),
        ]

        in_buf = io.BytesIO(b"".join(_frame(r) for r in requests))
        out_buf = io.BytesIO()
        self.assertEqual(serve(in_buf, out_buf), 0)

        out_buf.seek(0)
        responses = []
        while (msg := read_msg(out_buf)) is not None:
            responses.append(msg)
        by_id = {m["id"]: m for m in responses if "id" in m}

        self.assertIn(".", by_id[1]["result"]["capabilities"]["completionProvider"]["triggerCharacters"])
        comp_labels = {it["label"] for it in by_id[2]["result"]["items"]}
        self.assertEqual(comp_labels, {"w", "bw", "u", "bu"})


class TestRename(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = sorted(glob.glob("examples/*.tensy"))
        cls.texts = {os.path.abspath(p): Path(p).read_text(encoding="utf-8") for p in cls.paths}
        cls.analysis = analyze(list(cls.texts.items()))

    def _pos(self, rel_path: str, snippet: str, offset: int = 0):
        abspath = os.path.abspath(rel_path)
        lines = self.texts[abspath].splitlines()
        for idx, line in enumerate(lines):
            if snippet in line:
                return abspath, idx, line.index(snippet) + offset
        raise AssertionError(f"snippet {snippet!r} not found in {rel_path}")

    def test_rename_local_stays_scoped_to_function(self):
        path, line, col = self._pos("examples/gpt2.tensy", "a = layernorm{dim}(x,", 0)
        edits, err = rename_symbol(self.analysis, path, self.texts[path], line, col, "norm_x")
        self.assertIsNone(err)
        assert edits is not None
        self.assertEqual(list(edits.keys()), [path])
        rows = [r for r, _, _ in edits[path]]
        self.assertEqual(rows, [line, line + 1])

    def test_rename_function_across_files(self):
        path, line, col = self._pos("examples/jem.tensy", "residreg{(gz gy gx)", 1)
        edits, err = rename_symbol(self.analysis, path, self.texts[path], line, col, "resid_with_reg")
        self.assertIsNone(err)
        assert edits is not None
        vit_path = os.path.abspath("examples/vit3d.tensy")
        self.assertIn(path, edits)
        self.assertIn(vit_path, edits)
        self.assertEqual(len(edits[path]), 2)
        self.assertEqual(len(edits[vit_path]), 1)

    def test_rename_struct_field_from_decl_and_access(self):
        path, line, col = self._pos("examples/gpt2.tensy", "p.bw", 2)
        edits, err = rename_symbol(self.analysis, path, self.texts[path], line, col, "bias_qkv")
        self.assertIsNone(err)
        assert edits is not None
        self.assertIn(path, edits)
        rows = {r for r, _, _ in edits[path]}
        # Both field decl in AttnW and `p.bw` in gptattn are renamed
        decl_row = next(i for i, l in enumerate(self.texts[path].splitlines()) if "bw : [j h c]float" in l)
        self.assertIn(decl_row, rows)
        self.assertIn(line, rows)

    def test_field_identity_survives_constructor_and_same_spelling(self):
        src = """type A
    w : float
type B
    w : float
f(a : A, b : B) = A(w=a.w + b.w)  # w
"""
        an = analyze([("p", src)])
        edits, err = rename_symbol(an, "p", src, 1, 4, "weight")
        self.assertIsNone(err)
        self.assertEqual(edits["p"], [(1, 4, 5), (4, 20, 21), (4, 24, 25)])
        self.assertEqual(highlights(an, "p", src, 4, 30), [(3, 4, 5), (4, 30, 31)])
        self.assertIsNone(definition(an, "p", src, 4, 36))

    def test_implicit_indices_are_local_to_the_record(self):
        src = "type A\n    w : [i]float\n    b : [i]float\ntype B\n    w : [i]float\n"
        an = analyze([("p", src)])
        self.assertEqual(highlights(an, "p", src, 2, 9), [(1, 9, 10), (2, 9, 10)])
        self.assertEqual(definition(an, "p", src, 2, 9), ("p", 1, 9, 10))

    def test_rename_dim_includes_contraction_and_stays_in_file(self):
        path, line, col = self._pos("examples/gpt2.tensy", "dim : Dim", 0)
        edits, err = rename_symbol(self.analysis, path, self.texts[path], line, col, "d_model")
        self.assertIsNone(err)
        assert edits is not None
        self.assertEqual(list(edits.keys()), [path])
        # Includes `x *dim p.w` contraction line
        contract_row = next(i for i, l in enumerate(self.texts[path].splitlines()) if "x *dim p.w" in l)
        self.assertIn(contract_row, {r for r, _, _ in edits[path]})

    def test_prepare_rename_and_invalid_new_name(self):
        # Keyword `for` cannot be renamed
        path, line, col = self._pos("examples/gpt2.tensy", "for l with", 0)
        self.assertIsNone(prepare_rename(self.analysis, path, self.texts[path], line, col))

        # Valid local symbol returns placeholder
        path, line, col = self._pos("examples/gpt2.tensy", "mk = for pos pos'. pos' ≤ pos", 0)
        prep = prepare_rename(self.analysis, path, self.texts[path], line, col)
        self.assertIsNotNone(prep)
        assert prep is not None
        self.assertEqual(prep["placeholder"], "mk")

        # Invalid identifier rejected
        edits, err = rename_symbol(self.analysis, path, self.texts[path], line, col, "123bad")
        self.assertIsNone(edits)
        self.assertIsNotNone(err)

    def test_lsp_prepare_and_rename_over_stdio(self):
        gpt2_path = os.path.abspath("examples/gpt2.tensy")
        gpt2_uri = "file://" + gpt2_path
        gpt2_text = self.texts[gpt2_path]
        mk_line = next(i for i, l in enumerate(gpt2_text.splitlines()) if "mk = for pos pos'. pos' ≤ pos" in l)
        mk_col = gpt2_text.splitlines()[mk_line].index("mk")

        requests = [
            dict(id=1, method="initialize", params={}),
            dict(method="textDocument/didOpen", params=dict(
                textDocument=dict(uri=gpt2_uri, languageId="tensy", version=1, text=gpt2_text)
            )),
            dict(id=2, method="textDocument/prepareRename", params=dict(
                textDocument=dict(uri=gpt2_uri), position=dict(line=mk_line, character=mk_col)
            )),
            dict(id=3, method="textDocument/rename", params=dict(
                textDocument=dict(uri=gpt2_uri), position=dict(line=mk_line, character=mk_col), newName="causal_mask"
            )),
            dict(id=4, method="textDocument/rename", params=dict(
                textDocument=dict(uri=gpt2_uri), position=dict(line=mk_line, character=mk_col), newName="if"
            )),
            dict(id=5, method="shutdown", params=None),
            dict(method="exit", params=None),
        ]

        in_buf = io.BytesIO(b"".join(_frame(r) for r in requests))
        out_buf = io.BytesIO()
        self.assertEqual(serve(in_buf, out_buf), 0)

        out_buf.seek(0)
        responses = []
        while (msg := read_msg(out_buf)) is not None:
            responses.append(msg)
        by_id = {m["id"]: m for m in responses if "id" in m}

        self.assertTrue(by_id[1]["result"]["capabilities"]["renameProvider"]["prepareProvider"])
        self.assertEqual(by_id[2]["result"]["placeholder"], "mk")
        changes = by_id[3]["result"]["changes"][gpt2_uri]
        self.assertEqual(len(changes), 2)
        self.assertTrue(all(c["newText"] == "causal_mask" for c in changes))
        self.assertIn("error", by_id[4])


if __name__ == "__main__":
    unittest.main()
