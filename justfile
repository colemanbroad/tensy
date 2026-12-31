# Tensy development commands

# An inherited GOROOT can point at another Go version
export GOROOT := ""
python := "uv run --python 3.12 --with jax --with scipy python -B -m"
helix_runtime := env_var("HOME") / ".config/helix/runtime"

# List available recipes
[private]
default:
    @just --list --unsorted

# ---- Testing ----

# Run the Go tests (including every example forward and backward on OpenXLA), the example checks and the tree-sitter tests
[group('test')]
[parallel]
test: go-test check fmt ts-test

# Test the compiler, the language server and the runtime. Go's test cache would miss changes to the examples
[group('test')]
go-test:
    cd go && go vet ./... && go test -count=1 ./...

# Run the tree-sitter tests and parse all examples
[group('test')]
ts-test:
    cd tree-sitter-tensy && tree-sitter test && tree-sitter parse -q ../examples/*.tensy

# Compare losses, gradients and speed with hand-written JAX
[group('test')]
compare:
    {{python}} bench.compare

# Compare functions called through the Python bridge with JAX, inside jit, grad and scan
[group('test')]
bridge: install
    {{python}} bench.bridge
    {{python}} bench.attention

# Compare functions called through the PyTorch bridge with native PyTorch (no JAX required)
[group('test')]
torch-bridge: install-lib
    uv run --python 3.12 --with torch --with numpy python -B -m bench.torch_bridge

# Compare the Poisson solver with SciPy and the elastic forces with an exact solution
[group('test')]
meshes:
    {{python}} bench.poisson
    {{python}} bench.elasticity

# Compare StarDist with SciPy, PyTorch and Shapely
[group('test')]
stardist:
    uv run --python 3.12 --with jax --with scipy --with torch --with shapely python -B -m bench.stardist

# ---- Compiler & tools ----

# Put the tensy command in Go's bin folder, and build the library for PyTorch so that both have the same compiler
[group('tools')]
install: install-lib
    go -C go install ./cmd/tensy

# Build the shared library used by the PyTorch bridge
[group('tools')]
install-lib:
    go -C go build -buildmode=c-shared -o ../python/libtensy.$(if [ "$(uname)" = "Darwin" ]; then echo dylib; else echo so; fi) ./capi
    rm -f python/libtensy.h

# Open the visual REPL on http://localhost:8787
[group('tools')]
repl port="8787":
    go -C go run ./cmd/tensy repl --addr {{port}}

# Check .tensy files and plans (defaults to all examples)
[group('tools')]
check *files="examples/*.tensy examples/*.plan":
    go -C go run ./cmd/tensy check $(realpath {{files}})

# Print the signature of every function (defaults to all examples)
[group('tools')]
shapes *files="examples/*.tensy":
    go -C go run ./cmd/tensy shapes $(realpath {{files}})

# Check that the examples are formatted and in good style. Use tensy fmt -w --fix to change a file
[group('tools')]
fmt:
    go -C go run ./cmd/tensy fmt --check --lint --fix $(realpath examples/*.tensy)

# Build the website from the README, docs and examples, and show it on http://localhost:8000
[group('tools')]
site port="8000":
    uv run site/build.py
    python3 -m http.server -d _site {{port}}

# Draw the README's pictures again
[group('tools')]
pictures:
    python3 docs/pictures.py

# ---- Editor & grammar ----

# Regenerate the tree-sitter parser
[group('editor')]
ts-gen:
    cd tree-sitter-tensy && tree-sitter generate

# Rebuild and install the tree-sitter grammar and queries for Helix
[group('editor')]
helix-install: ts-gen
    mkdir -p "{{helix_runtime}}/grammars" "{{helix_runtime}}/queries/tensy"
    cc -shared -fPIC -O2 -I tree-sitter-tensy/src tree-sitter-tensy/src/parser.c tree-sitter-tensy/src/scanner.c -o "{{helix_runtime}}/grammars/tensy.so"
    ln -sf "{{justfile_directory()}}/tree-sitter-tensy/queries/highlights.scm" "{{helix_runtime}}/queries/tensy/highlights.scm"
    ln -sf "{{justfile_directory()}}/tree-sitter-tensy/queries/textobjects.scm" "{{helix_runtime}}/queries/tensy/textobjects.scm"
    hx --health tensy
