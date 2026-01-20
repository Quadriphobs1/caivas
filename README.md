# CAIVAS

AI/ML learning space

## Prerequisites

- [Nix](https://nixos.org/download.html) with flakes enabled
- [direnv](https://direnv.net/) (optional, for automatic environment loading)

## Quick Start

```bash
# Enter the development environment
nix develop

# Or with direnv (automatic)
direnv allow
```

## Available Tools

| Language | Toolchain | LSP |
|----------|-----------|-----|
| Python 3.12 | PyTorch, Jupyter, NumPy, etc. | Pyright, pylsp |
| C | GCC, Clang, GDB, Valgrind | clangd |
| C++ | GCC, Clang, CMake | clangd |
| Rust | Latest stable + rust-analyzer | rust-analyzer |
| Zig | Latest + ZLS | ZLS |
| TypeScript/JS | Bun, tsgo (native), oxc (lint/fmt) | oxc, typescript-language-server |
| Nix | nixfmt | nil |

## Project Structure

```
caivas/
├── src/
│   ├── python/      # Python ML code
│   ├── c/           # C implementations
│   ├── cpp/         # C++ implementations
│   ├── rust/        # Rust implementations
│   ├── zig/         # Zig implementations
│   └── ts/          # TypeScript/JavaScript code
├── notebooks/       # Jupyter notebooks
├── tests/           # Test files
├── data/            # Datasets
├── models/          # Saved models
└── build/           # Build outputs
```

## Running Examples

### Python/PyTorch

```bash
python src/python/hello_pytorch.py
pytest tests/
```

### Jupyter

```bash
jupyter lab
# Open notebooks/01_pytorch_basics.ipynb
```

### C

```bash
gcc -o build/hello_ml src/c/hello_ml.c -lm
./build/hello_ml
```

### C++

```bash
clang++ -std=c++17 -o build/neural_net src/cpp/neural_net.cpp
./build/neural_net
```

### Rust

```bash
cd src/rust
cargo run --bin tensor_ops
```

### Zig

```bash
zig run src/zig/matrix.zig
```

### TypeScript (Bun + oxc)

```bash
bun install  # First time only
bun run src/ts/index.ts
bun run src/ts/matrix.ts
bun run src/ts/neural_net.ts

# Linting & Formatting (oxc)
bun run lint           # Run oxlint
bun run lint:fix       # Auto-fix lint issues
bun run format         # Format with oxfmt
bun run format:check   # Check formatting

# Type checking (TypeScript native)
bun run typecheck      # Run tsgo
```

## VSCode Setup

1. Open the project in VSCode
2. Install recommended extensions when prompted
3. The environment will automatically activate with direnv

## GPU Support

To enable CUDA support, edit `flake.nix`:

```nix
config = {
  allowUnfree = true;
  cudaSupport = true;  # Change to true
};
```

Then rebuild the environment:

```bash
nix develop --refresh
```
