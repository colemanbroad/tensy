# tree-sitter-tensy

Tree-sitter grammar and highlight queries for Tensy (`.tensy` files).

```sh
tree-sitter generate
tree-sitter test
tree-sitter parse ../examples/*.tensy
```

Queries live in `queries/highlights.scm`.

## Helix setup (`~/.config/helix/languages.toml`)

Run `just helix-install` from the repository root after grammar changes.
It builds the parser and external scanner together and links the queries into
the Helix runtime. Restart Helix to load the new grammar. An older parser
can cause highlighting to disappear when the query refers to new node names.

Set the directory below to the absolute path of your checkout.

```toml
[language-server.tensy-lsp]
command = "uv"
args = ["run", "--python", "3.12", "--directory", "/absolute/path/to/tensy", "python", "-m", "tensy", "lsp"]

[[language]]
name = "tensy"
language-servers = ["tensy-lsp"]
scope = "source.tensy"
injection-regex = "^tensy$"
file-types = ["tensy"]
comment-token = "#"
indent = { tab-width = 4, unit = "    " }
```

## Trying the language server

Run `python3 -m tensy lsp` from the repository root for the stdio server.
It checks sibling `.tensy` files together. Unsaved edits take precedence
over files on disk. Closing a buffer restores the disk version for callers.

- In `examples/gpt2.tensy`, hover over `z` in `gptattn` to see the inferred
  tensor type and the contracted index `dim`.
- In `examples/graph_rows.tensy`, compare `e` in `gat_rows` and `gcn_rows`.
  The generic function leaves the dependency open. The packed function
  declares a length per vertex. Find References keeps the two scopes separate.
- In `examples/unet.tensy`, try Find References on `wa` in `DConvW`.
  Fields with the same name in other record types have separate identities.

Go to Definition uses the first written occurrence for an implicit index
without a declaration in its scope. Hover reports static information by default. A [compiled snapshot](../docs/precision.md#inspecting-a-compiled-run-in-the-editor) adds concrete shapes, precision and schedule origins.
