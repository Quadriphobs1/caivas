{
  description = "CAIVAS - AI Learning and Development Workspace";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    zig-overlay = {
      url = "github:mitchellh/zig-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    zls-overlay = {
      url = "github:zigtools/zls";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, flake-utils, rust-overlay, zig-overlay, zls-overlay }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        overlays = [ (import rust-overlay) ];
        pkgs = import nixpkgs {
          inherit system overlays;
          config = {
            allowUnfree = true;
            cudaSupport = false; # Set to true if you have NVIDIA GPU
          };
        };

        # Zig 0.16.0-dev (master) with matching ZLS
        # Use the zig version from zls-overlay's zig-overlay for compatibility
        zigPkg = zls-overlay.inputs.zig-overlay.packages.${system}.master;
        zlsPkg = zls-overlay.packages.${system}.zls.overrideAttrs (old: {
          nativeBuildInputs = [ zigPkg ];
        });

        # Python with AI/ML packages
        pythonEnv = pkgs.python313.withPackages (ps: with ps; [
          # Core ML/AI
          torch
          torchvision
          torchaudio
          numpy
          scipy
          pandas
          scikit-learn

          # Deep Learning
          transformers
          datasets
          accelerate

          # Visualization
          matplotlib
          seaborn
          plotly

          # Jupyter
          jupyter
          jupyterlab
          notebook
          ipykernel
          ipywidgets

          # Development tools
          black
          isort
          flake8
          mypy
          pytest
          pytest-cov

          # Utilities
          tqdm
          pillow
          requests
          pyyaml
          python-dotenv

          # Additional ML tools
          opencv4
          onnx
          onnxruntime
        ]);

        # Rust toolchain (latest stable)
        rustToolchain = pkgs.rust-bin.stable.latest.default.override {
          extensions = [ "rust-src" "rust-analyzer" "clippy" "rustfmt" ];
        };

      in
      {
        devShells.default = pkgs.mkShell {
          name = "caivas-dev";

          buildInputs = with pkgs; [
            # Python environment
            pythonEnv

            # C/C++ toolchain
            gcc
            clang
            cmake
            gnumake
            ninja
            pkg-config
            # gdb       # Broken on macOS, uncomment on Linux
            lldb
            # valgrind  # Broken on macOS, uncomment on Linux

            # C/C++ libraries for ML
            openblas
            lapack
            eigen

            # Zig (0.16.0-dev master) with matching ZLS
            zigPkg
            zlsPkg

            # Rust
            rustToolchain

            # JavaScript/TypeScript (Bun)
            bun

            # Build tools
            meson

            # Version control & utilities
            git
            curl
            wget
            jq

            # ===== Language Servers =====
            # Python LSP
            pyright
            python313Packages.python-lsp-server

            # C/C++ LSP
            clang-tools  # clangd, clang-format
            cmake-language-server

            # TypeScript/JavaScript LSP
            typescript-language-server
            typescript
            vscode-langservers-extracted  # HTML, CSS, JSON, ESLint

            # Nix LSP
            nil  # Nix Language Server
            nixfmt  # Nix formatter

            # YAML/TOML LSP
            yaml-language-server
            taplo  # TOML LSP

            # Markdown LSP
            marksman

            # Additional tools
            htop
            tree
            ripgrep
            fd
          ];

          shellHook = ''
            echo ""
            echo "CAIVAS AI Development Environment"
            echo "=================================="
            echo ""
            echo "Available tools:"
            echo "  Python: $(python --version)"
            echo "  GCC:    $(gcc --version | head -1)"
            echo "  Clang:  $(clang --version | head -1)"
            echo "  Zig:    $(zig version)"
            echo "  Rust:   $(rustc --version)"
            echo "  Bun:    $(bun --version)"
            echo ""
            echo "Quick commands:"
            echo "  jupyter lab     - Start JupyterLab"
            echo "  python          - Start Python REPL"
            echo "  pytest          - Run tests"
            echo "  bun run         - Run TypeScript/JavaScript"
            echo ""

            # Set up Python path for local packages
            export PYTHONPATH="$PWD/src:$PYTHONPATH"

            # Register Jupyter kernel with Nix Python
            export JUPYTER_DATA_DIR="$PWD/.jupyter"
            mkdir -p "$JUPYTER_DATA_DIR/kernels"
            python -m ipykernel install --user --name caivas --display-name "Python 3.13 (CAIVAS)" 2>/dev/null || true

            # Rust environment
            export RUST_BACKTRACE=1

            # Create virtual environment indicator
            export PS1="(caivas) $PS1"
          '';

          # Environment variables
          PYTHONDONTWRITEBYTECODE = "1";
          PYTHONUNBUFFERED = "1";

          # For PyTorch
          OMP_NUM_THREADS = "1";
        };

        # Package for building the project
        packages.default = pkgs.stdenv.mkDerivation {
          pname = "caivas";
          version = "0.1.0";
          src = ./.;

          buildInputs = [ pythonEnv ];

          installPhase = ''
            mkdir -p $out
            cp -r . $out/
          '';
        };
      }
    );
}
