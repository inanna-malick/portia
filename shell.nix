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
        test -f .venv/pyvenv.cfg && test ! -L .venv/pyvenv.cfg
        for launcher in .venv/bin/python .venv/bin/python3; do
          test "$(env -u PORTIA_PYTHON "$launcher" -c 'import sys;print(sys.prefix)')" = "$PWD/.venv"
        done
        if [ "$fixture" = mismatched ]; then
          shared_lib=$("$PORTIA_PYTHON" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
          mkdir "$shared_lib/shared_probe" "$shared_lib/shared_probe-1.dist-info"
          echo 'value = 42' > "$shared_lib/shared_probe/__init__.py"
          printf 'Metadata-Version: 2.1\nName: shared-probe\nVersion: 1\n' > "$shared_lib/shared_probe-1.dist-info/METADATA"
          printf 'shared_probe/__init__.py,,\nshared_probe-1.dist-info/METADATA,,\nshared_probe-1.dist-info/RECORD,,\n' > "$shared_lib/shared_probe-1.dist-info/RECORD"
          before=$(tar -cf - -C "$VIRTUAL_ENV" . | sha256sum)
          .venv/bin/python -Ic 'import shared_probe; assert shared_probe.value == 42'
          uv sync --locked --python "${pkgs.python3}/bin/python3"
          test "$(tar -cf - -C "$VIRTUAL_ENV" . | sha256sum)" = "$before"
        fi
      )
    done
    rm -r "$donor/bin/python"
    uv venv --allow-existing --python "${pkgs.python3}/bin/python3" "$donor"
    (cd "../main tree"; source "$activationPath"; test ! -e .venv/.portia-launchers)
    rm -rf "$donor" "$pool"
    for fault in directory changed_lock; do
      rm -rf .venv "$pool"
      if (
        uv() {
          if [ "$1" != sync ]; then command uv "$@"
          elif [ "$fault" = directory ]; then mkdir -p "$UV_PROJECT_ENVIRONMENT/bin/python"
          else printf '\n' >> uv.lock; fi
        }
        source "$activationPath"
      ) 2>sync.err; then
        echo "Shell published a bad sync ($fault)" >&2; exit 1
      fi
      expected="$pool/${builtins.baseNameOf (toString pkgs.python3)}-$hash"
      if [ "$fault" = directory ]; then
        grep -F "not a regular executable after sync: $expected/bin/python" sync.err
      else
        grep -F "uv.lock changed during sync; not publishing $expected" sync.err
      fi
      test -z "$(find "$pool" -name .portia_uv_lock_stamp -print)"
    done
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
            if [ "$(lock_hash)" != "$LOCK_HASH" ]; then
              echo "PORTIA: uv.lock changed during sync; not publishing $venv" >&2; exit 1
            fi
            if ! has_python "$venv"; then
              echo "PORTIA: not a regular executable after sync: $venv/bin/python" >&2; exit 1
            fi
            printf '%s\n' "$LOCK_HASH" > "$venv/.stamp.tmp" &&
              mv "$venv/.stamp.tmp" "$venv/.portia_uv_lock_stamp"
          ) 9>"$venv.lock" || exit 1
        fi
      fi
      export PORTIA_PYTHON="$venv/bin/python"
      if [[ ! -e .venv && ! -L .venv || -f .venv/.portia-launchers && ! -L .venv ]]; then
        "$PORTIA_PYTHON" -IB - <<'PY' || exit 1
import os, site, sys, sysconfig, tempfile
from pathlib import Path

root = Path.cwd() / ".venv"
with tempfile.TemporaryDirectory(dir=root.parent, prefix=".venv-launchers.") as tmp:
    stage = Path(tmp)
    facade = stage / "env"
    (facade / "bin").mkdir(parents=True)
    (facade / "bin/python").symlink_to(sys.executable)
    (facade / "bin/python3").symlink_to("python")
    (facade / "pyvenv.cfg").write_text(f"home = {Path(sys._base_executable).parent}\ninclude-system-site-packages = false\n")
    (facade / ".portia-launchers").touch()
    paths = sysconfig.get_paths(vars={"base": str(facade), "platbase": str(facade)})
    relative_lib = Path(paths["purelib"]).relative_to(facade)
    lib = facade / relative_lib
    lib.mkdir(parents=True)
    pth = relative_lib / "_portia_shared.pth"
    (facade / pth).write_text(
        "import sys; sys.pycache_prefix = sys.pycache_prefix or sys.prefix + '/.pycache'\n"
        + "".join(f"import site; site.addsitedir({path!r})\n" for path in site.getsitepackages([sys.prefix]))
    )
    if not os.path.lexists(root):
        try:
            facade.rename(root)
        except OSError:
            if not root.is_dir():
                raise
    if not root.is_symlink() and (root / ".portia-launchers").is_file() and facade.exists():
        (root / relative_lib).mkdir(parents=True, exist_ok=True)
        for entry in (pth, Path("pyvenv.cfg"), Path("bin/python")):
            (facade / entry).replace(root / entry)
PY
      fi
      export VIRTUAL_ENV="$venv"
      export PATH="$venv/bin:$EXO_TARGET_DIR/release:$EXO_TARGET_DIR/debug:$PATH"
      export PYTHONPATH="$PWD/scripts:''${PYTHONPATH:-}"
    fi

    echo "[portia nix-shell] Ready (PORTIA_PYTHON=''${PORTIA_PYTHON:-python3})."
    echo "  Build CLI : cargo build --release -p portia-cli"
    echo "  Open TUI  : cargo run --release -p portia-cli -- tui --db examples/bgp_incidents.sqlite"
  '';
}
