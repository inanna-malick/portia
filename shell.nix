{ pkgs ? import <nixpkgs> {} }:

let
  staticPkgs = pkgs.pkgsStatic;
  exoStaticTools = pkgs.runCommand "portia-exo-static-tools" {} ''
    mkdir -p $out/bin
    cp -L ${staticPkgs.jujutsu}/bin/jj ${staticPkgs.ripgrep}/bin/rg ${staticPkgs.fd}/bin/fd $out/bin/
    chmod 0755 $out/bin/*
  '';
  libPath = pkgs.lib.makeLibraryPath (
    [
      pkgs.stdenv.cc.cc.lib
      pkgs.zlib
    ]
    ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
      pkgs.glib
    ]
  );
in
pkgs.mkShell rec {
  name = "portia-dev-shell";

  buildInputs = [
    pkgs.rustc
    pkgs.cargo
    pkgs.clippy
    pkgs.rustfmt
    pkgs.cargo-nextest
    pkgs.sccache
    pkgs.clang
    pkgs.lld
    pkgs.pkg-config
    pkgs.rustPlatform.bindgenHook
    pkgs.libclang
    pkgs.python3
    pkgs.uv
    pkgs.git
    pkgs.jujutsu
    pkgs.ripgrep
    pkgs.fd
    pkgs.postgresql_17
    pkgs.zlib
    pkgs.stdenv.cc.cc.lib
  ] ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
    pkgs.mold
    pkgs.pkgsCross.musl64.stdenv.cc
  ];

  LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.libclang}/lib";
  EXO_STATIC_TOOLS_DIR = "${exoStaticTools}/bin";

  passthru.tests.worktreeVenv = pkgs.runCommandLocal "portia-worktree-venv-test" {
    nativeBuildInputs = [ pkgs.git pkgs.uv ];
    activation = shellHook;
    passAsFile = [ "activation" ];
  } ''
    export HOME="$TMPDIR/home" UV_OFFLINE=1
    mkdir -p "$HOME"
    git init -q "main tree"
    cd "main tree"
    printf '%s\n' '[project]' 'name="donor-test"' 'version="1"' 'requires-python=">=3.11"' 'dependencies=[]' > pyproject.toml
    uv lock --python "${pkgs.python3}/bin/python3"
    git add pyproject.toml uv.lock
    git -c user.name=fixture -c user.email=fixture@localhost commit -qm fixture
    git worktree add -q --detach ../borrow

    donor="$PWD/.venv"
    pool="$PWD/.git/portia-venvs"
    mkdir -p "$donor/bin"
    hash=$(sha256sum < uv.lock | cut -d' ' -f1)
    cd ../borrow
    for fixture in valid mismatched directory; do
      rm -rf "$pool" "$donor/bin/python"
      stamp="$hash"
      if [ "$fixture" = directory ]; then
        mkdir "$donor/bin/python"
      else
        ln -s "${pkgs.python3}/bin/python3" "$donor/bin/python"
        if [ "$fixture" = mismatched ]; then stamp=wrong; fi
      fi
      printf '%s\n' "$stamp" > "$donor/.portia_uv_lock_stamp"
      (
        source "$activationPath"
        if [ "$fixture" = valid ]; then
          test "$VIRTUAL_ENV" = "$donor"
        else
          [[ "$VIRTUAL_ENV" == "$pool/"* ]]
          test "$(cat "$VIRTUAL_ENV/.portia_uv_lock_stamp")" = "$hash"
        fi
        test "$(command -v python)" = "$PORTIA_PYTHON"
        "$PORTIA_PYTHON" -V
      )
    done
    rm -rf "$donor" "$pool"
    if (
      uv() {
        if [ "$1" = sync ]; then mkdir -p "$UV_PROJECT_ENVIRONMENT/bin/python"; else command uv "$@"; fi
      }
      source "$activationPath"
    ); then
      echo 'Shell accepted a sync that produced a directory instead of Python' >&2; exit 1
    fi
    test -d "$pool"/*/bin/python
    test -z "$(find "$pool" -name .portia_uv_lock_stamp -print)"
    touch "$out"
  '';

  shellHook = ''
    ${pkgs.lib.optionalString pkgs.stdenv.isLinux ''
      export LD_LIBRARY_PATH="/run/opengl-driver/lib:${libPath}:''${LD_LIBRARY_PATH:-}"
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="${pkgs.clang}/bin/clang"
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C link-arg=-fuse-ld=${pkgs.mold}/bin/mold ''${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS:-}"
      export CC_x86_64_unknown_linux_musl="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-cc"
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER="${pkgs.pkgsCross.musl64.stdenv.cc}/bin/x86_64-unknown-linux-musl-cc"
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS="-C target-feature=+crt-static ''${CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS:-}"
      export EXO_MUSL_CARGO="${pkgs.pkgsCross.musl64.buildPackages.cargo}/bin/cargo"
      export EXO_MUSL_RUSTC="${pkgs.pkgsCross.musl64.buildPackages.rustc}/bin/rustc"
    ''}
    export SCCACHE_DIR="''${SCCACHE_DIR:-$HOME/.cache/sccache}"
    mkdir -p "$SCCACHE_DIR"
    TMPDIR=/tmp "${pkgs.sccache}/bin/sccache" --start-server >/dev/null 2>&1 || true
    export RUSTC_WRAPPER="${pkgs.sccache}/bin/sccache"
    export TRANSFORMERS_NO_TORCHVISION=1
    export PYTORCH_ENABLE_MPS_FALLBACK=1

    EXO_TARGET_DIR="''${CARGO_TARGET_DIR:-$PWD/target}"
    if [ -x "$EXO_TARGET_DIR/x86_64-unknown-linux-musl/release/portia-exo-guest" ] && [ -d "${exoStaticTools}/bin" ]; then
      mkdir -p "$EXO_TARGET_DIR/exo-static-bins"
      cp -fL "${exoStaticTools}/bin/jj" "${exoStaticTools}/bin/rg" "${exoStaticTools}/bin/fd" "$EXO_TARGET_DIR/x86_64-unknown-linux-musl/release/portia-exo-guest" "$EXO_TARGET_DIR/exo-static-bins/"
      chmod 0755 "$EXO_TARGET_DIR/exo-static-bins/"*
    fi

    if [ -f pyproject.toml ] && [ -f uv.lock ]; then
      lock_hash() { sha256sum < uv.lock | cut -d' ' -f1; }
      LOCK_HASH="$(lock_hash)"
      uv lock --check --python "${pkgs.python3}/bin/python3" || exit 1
      generation="${builtins.baseNameOf (toString pkgs.python3)}-$LOCK_HASH"
      pool="''${XDG_CACHE_HOME:-$HOME/.cache}/portia-venvs"
      if common_dir="$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" &&
          common_dir="$(realpath "$common_dir")" && [[ "$common_dir" != *:* ]]; then
        pool="$common_dir/portia-venvs"
      fi
      mkdir -p "$pool" || exit 1
      pool="$(realpath "$pool")" || exit 1
      [[ "$pool" != *:* ]] || { echo "PORTIA: venv cache path cannot contain ':' ($pool)" >&2; exit 1; }
      venv="$pool/$generation"
      has_python() { [ -f "$1/bin/python" ] && [ -x "$1/bin/python" ]; }
      valid_venv() {
        [[ "$1" != *:* ]] && has_python "$1" && [ -f "$1/.portia_uv_lock_stamp" ] &&
          [ "$(cat "$1/.portia_uv_lock_stamp")" = "$LOCK_HASH" ]
      }
      if ! valid_venv "$venv"; then
        while IFS= read -r -d "" field; do
          [[ "$field" == 'worktree '* && "$field" != *:* ]] || continue
          candidate="$(realpath -e "''${field#worktree }/.venv" 2>/dev/null)" || continue
          if valid_venv "$candidate"; then
            venv="$candidate"
            break
          fi
        done < <(git worktree list --porcelain -z 2>/dev/null)
        if ! valid_venv "$venv"; then
          (
            ${if pkgs.stdenv.isLinux then pkgs.util-linux else pkgs.flock}/bin/flock -x 9 || exit 1
            valid_venv "$venv" && exit 0
            if [ -e "$venv/.portia_uv_lock_stamp" ]; then
              echo "PORTIA: damaged published environment: $venv" >&2; exit 1
            fi
            echo "[portia nix-shell] Creating pinned Python environment: $venv"
            UV_PROJECT_ENVIRONMENT="$venv" uv sync --locked --python "${pkgs.python3}/bin/python3" || exit 1
            [ "$(lock_hash)" = "$LOCK_HASH" ] && has_python "$venv" &&
              printf '%s\n' "$LOCK_HASH" > "$venv/.stamp.tmp" &&
              mv "$venv/.stamp.tmp" "$venv/.portia_uv_lock_stamp"
          ) 9>"$venv.lock" || exit 1
        fi
      fi
      export PORTIA_PYTHON="$venv/bin/python"
      export VIRTUAL_ENV="$venv"
      export PATH="$venv/bin:$EXO_TARGET_DIR/release:$EXO_TARGET_DIR/debug:$PATH"
      export PYTHONPATH="$PWD/scripts:''${PYTHONPATH:-}"
    fi

    echo "[portia nix-shell] Ready (PORTIA_PYTHON=''${PORTIA_PYTHON:-python3})."
    echo "  Build CLI : cargo build --release -p portia-cli"
    echo "  Open TUI  : cargo run --release -p portia-cli -- tui --db examples/bgp_incidents.sqlite"
  '';
}
