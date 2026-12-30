# tree-sitter-tensy

Tree-sitter grammar and highlight queries for Tensy (`.tensy` files).

```sh
tree-sitter generate
tree-sitter test
tree-sitter parse ../examples/*.tensy
```

Queries live in `queries/`.

## Helix setup (`~/.config/helix/languages.toml`)

Run `just helix-install` from the repository root after grammar changes.
It builds the parser and external scanner together and links the queries into
the Helix runtime. Restart Helix to load the new grammar. An older parser
can cause highlighting to disappear when the query refers to new node names.

```toml
[language-server.tensy-lsp]
command = "tensy"
args = ["lsp"]

[[language]]
name = "tensy"
language-servers = ["tensy-lsp"]
scope = "source.tensy"
injection-regex = "^tensy$"
file-types = ["tensy"]
comment-token = "#"
indent = { tab-width = 4, unit = "    " }

[[language]]
name = "tensy-plan"
language-servers = ["tensy-lsp"]
scope = "source.tensy-plan"
file-types = ["plan"]
comment-token = "#"
```

The second language is for [plans](../docs/plan.md), which the same server checks.
They have no grammar for highlighting yet.

`just install` puts the `tensy` command in Go's bin folder, which has to be
on the `PATH`. Otherwise write its full path in `command`.

The server can also show how lengths depend on each other after each signature,
such as `where out.p = x.p // 2`. Helix hides these hints unless you turn them on
in `~/.config/helix/config.toml`:

```toml
[editor.lsp]
display-inlay-hints = true
```

## Trying the language server

`tensy lsp` checks sibling `.tensy` files together. Unsaved edits take
precedence over files on disk. Closing a buffer restores the disk version
for callers.

- In `examples/gpt2.tensy`, hover over `z` in `mha` to see the inferred
  tensor type, the contracted index `dim` and what the indices mean.
- In `examples/unet.tensy`, hover over `b` in the signature of `unet` to see
  which operation needs it, also inside the functions that `unet` calls. Over
  `b` in the `index` block, you see that for every function of the file. An
  index that nothing uses is only passed along. Then the function could take one
  example, and its caller could write `for b:` in front.
- In `examples/unet.tensy`, try Find References on `wa` in `DConvW`.
  Fields with the same name in other record types have separate identities.
- Rename an index in a type. The rename follows it into every field,
  function and call that has to use the same name.

Go to Definition uses the first written occurrence for an implicit index
without a declaration in its scope. Hover reports static information by default. A [compiled snapshot](../docs/plan.md#in-the-editor) adds concrete shapes and formats.
