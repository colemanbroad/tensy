# Tensy development commands

python := "python3"
examples := "examples/*.tensy"
go_bin := "go/tensy"
helix_runtime := env_var("HOME") / ".config/helix/runtime"

# List available recipes
[private]
default:
    @just --list --unsorted

[private]
go-build:
    @go -C go build -o tensy ./cmd/tensy

# ---- Testing & checking ----

# Run all tests and checks (Python, Go/PJRT, examples, tree-sitter)
[group('test')]
test-all: test check go-check ts-test go-test

# Run Python unit, AD, LSP, JAX, and Go-parity tests
[group('test')]
test:
    {{python}} -m unittest discover -s tests -v

# Check generated programs against logical loops, JAX and Go/StableHLO
[group('test')]
composition *args:
    uv run --python 3.12 --with jax python -B -m tests.composition {{args}}

# Run Go compiler, AD, StableHLO, and OpenXLA PJRT tests
[group('test')]
go-test:
    go -C go test -v ./...

# Run tree-sitter corpus/highlight tests and parse all examples
[group('test')]
[working-directory('tree-sitter-tensy')]
ts-test:
    tree-sitter test && tree-sitter parse -q ../examples/*.tensy

# Type/shape-check .tensy files with the Python compiler (defaults to all examples)
[group('test')]
check *files:
    {{python}} -m tensy check {{ if files == "" { examples } else { files } }}

# Type/shape-check .tensy files with the Go compiler (defaults to all examples)
[group('test')]
go-check *files: go-build
    {{go_bin}} check {{ if files == "" { examples } else { files } }}

# ---- Compiler & tools ----

# Parse .tensy files (defaults to all examples)
[group('compiler')]
parse *files:
    {{python}} -m tensy parse {{ if files == "" { examples } else { files } }}

# Print inferred shapes for functions and locals (defaults to all examples)
[group('compiler')]
shapes *files:
    {{python}} -m tensy shapes {{ if files == "" { examples } else { files } }}

# Format or lint .tensy files with the Go formatter (pass -w to write in place)
[group('compiler')]
fmt *args: go-build
    {{go_bin}} fmt {{ if args == "" { "--check --lint " + examples } else { args } }}

# Compile .tensy files to JAX Python on stdout (pass -o out.py to write a file)
[group('compiler')]
jax *args:
    {{python}} -m tensy jax {{ if args == "" { "examples/stdlib.tensy examples/gpt2.tensy" } else { args } }}

# Generate source-to-source reverse-mode AD (Python)
[group('compiler')]
ad fn wrt *files:
    {{python}} -m tensy ad --fn {{fn}} --wrt {{wrt}} {{ if files == "" { "examples/stdlib.tensy" } else { files } }}

# Emit StableHLO MLIR with the Go compiler
[group('compiler')]
go-hlo *args: go-build
    {{go_bin}} hlo {{ if args == "" { "--fn gptloss --dims b=2,pos=8,dim=16,h=2,c=8,f=32,l=2,vo=32,j=3 examples/stdlib.tensy examples/gpt2.tensy" } else { args } }}

# Expand source-to-source AD with the Go compiler
[group('compiler')]
go-ad *args: go-build
    {{go_bin}} ad {{ if args == "" { "--expand examples/stdlib.tensy examples/gpt2.tensy" } else { args } }}

# Emit Penrose tensor contraction diagram (formats: ascii, mermaid, dot)
[group('compiler')]
go-diagram fn format="ascii" *files: go-build
    {{go_bin}} diagram --fn {{fn}} --format {{format}} {{ if files == "" { examples } else { files } }}

# Generate typed Go host bindings for a Tensy entry function
[group('compiler')]
bind *args: go-build
    {{go_bin}} bind {{args}}

# Launch the interactive visual Web REPL (Go -> StableHLO -> PJRT CPU)
[group('compiler')]
repl port="8787": go-build
    {{go_bin}} repl --addr {{port}}

# ---- Benchmarks ----

# Benchmark Tensy -> JAX vs hand-written JAX and NumPy mirrors
[group('bench')]
bench:
    uv run --python 3.12 --with jax python bench/bench_jax_vs_numpy.py

# Benchmark Go -> StableHLO -> OpenXLA PJRT CPU
[group('bench')]
go-bench:
    TENSY_BENCH=1 go -C go test -count=1 -v -run TestBenchGoPJRT ./pjrt

# Multi-scale Go -> StableHLO -> PJRT CPU benchmark suite
[group('bench')]
go-bench-suite:
    TENSY_BENCH_SUITE=1 go -C go test -count=1 -v -run TestBenchGoPJRTSuite ./pjrt

# Print AST-accurate LoC and Grad-LoC tables for all benchmark models
[group('bench')]
loc:
    {{python}} bench/loc.py

# Check label propagation, window reductions and gradients with real JAX
[group('bench')]
bench-stencils:
    uv run --python 3.12 --with jax python bench/stencils.py

# ---- Editor & grammar ----

# Run the stdio Language Server Protocol server
[group('editor')]
lsp:
    {{python}} -m tensy lsp

# Regenerate the tree-sitter-tensy C parser
[group('editor')]
[working-directory('tree-sitter-tensy')]
ts-gen:
    tree-sitter generate

# Rebuild and install tree-sitter grammar and Helix queries
[group('editor')]
helix-install: ts-gen
    mkdir -p "{{helix_runtime}}/grammars" "{{helix_runtime}}/queries/tensy"
    cc -shared -fPIC -O2 -I tree-sitter-tensy/src tree-sitter-tensy/src/parser.c tree-sitter-tensy/src/scanner.c -o "{{helix_runtime}}/grammars/tensy.so"
    ln -sf "{{justfile_directory()}}/tree-sitter-tensy/queries/highlights.scm" "{{helix_runtime}}/queries/tensy/highlights.scm"
    ln -sf "{{justfile_directory()}}/tree-sitter-tensy/queries/textobjects.scm" "{{helix_runtime}}/queries/tensy/textobjects.scm"
    hx --health tensy

# Check Helix LSP and tree-sitter health for tensy
[group('editor')]
helix-health:
    hx --health tensy
