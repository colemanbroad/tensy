# Tensy for VS Code

Syntax highlighting for `.tensy` files, plus a client for `tensy lsp`
(hover, go to definition, references, rename, outline, formatting).

## Install

```sh
just install                     # puts tensy on the PATH (Go's bin folder)
cd vscode
npm install
npx @vscode/vsce@2.24.0 package --allow-missing-repository --skip-license
code --install-extension tensy-lsp-*.vsix
```

If `tensy` is not on the PATH, set `tensy.path` in VS Code's settings.
To see compiled lengths in hovers, save the output of `tensy hlo --inspect`
as described in [docs/plan.md](../docs/plan.md#in-the-editor).
