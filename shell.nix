{ pkgs ? import <nixpkgs> {} }:

let
  staticPkgs = pkgs.pkgsStatic;
  flock = "${if pkgs.stdenv.isLinux then pkgs.util-linux else pkgs.flock}/bin/flock";
  materializeBorrower = pkgs.writeShellScript "portia-materialize-borrower" ''
    set -eu
    launcher=$1; shift
    bin=''${launcher%/*}
    (
      ${flock} -x 9
      cd -P -- "$bin/.."
      if [[ -f .portia-launchers ]]; then
        ${pkgs.uv}/bin/uv venv --no-project --allow-existing --python ${pkgs.python3}/bin/python3 "$PWD" >&2
        test -f pyvenv.cfg && test -L bin/python || exit 1
        rm -- .portia-launchers
      fi
      test -f pyvenv.cfg || exit 1
    ) 9<"$bin/../.."
    exec "$launcher" "$@"
  '';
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
    ${pkgs.python3}/bin/python3 - <<'PY'
from zipfile import ZipFile

for version in (1, 2):
    info = f"version_probe-{version}.dist-info"
    with ZipFile(f"version_probe-{version}-py3-none-any.whl", "w") as wheel:
        wheel.writestr("version_probe.py", f"value = {version}\n")
        wheel.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: version-probe\nVersion: {version}\n")
        wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in [*wheel.namelist(), f"{info}/RECORD"]))
PY
    mkdir ../wheels
    mv *.whl ../wheels/
    printf '%s\n' '[project]' 'name="donor-test"' 'version="1"' 'requires-python=">=3.11"' 'dependencies=["version-probe"]' \
      '[tool.uv.sources]' 'version-probe={path="../wheels/version_probe-1-py3-none-any.whl"}' > pyproject.toml
    uv lock --python "${pkgs.python3}/bin/python3"
    git add pyproject.toml uv.lock
    git -c user.name=fixture -c user.email=fixture@localhost commit -qm fixture
    git worktree add -q --detach ../borrow
    git worktree add -q --detach ../stay-borrowed

    donor="$TMPDIR/"$'standalone\n'
    ln -s "$donor" .venv
    pool="$TMPDIR/"$'pool\n'
    mkdir "$pool"
    ln -s "$pool" .git/portia-venvs
    hash=$(sha256sum < uv.lock | cut -d' ' -f1)
    cd ../borrow
    version() { "$1" -IBc 'import version_probe; print(version_probe.value)'; }
    digest() { tar -cf - -C "$1" . | sha256sum; }
    for fixture in valid mismatched empty bare directory; do
      rm -rf "$pool/"* "$donor"
      stamp="$hash"
      case "$fixture" in
        valid|mismatched)
          UV_PROJECT_ENVIRONMENT="$donor" uv sync --locked --python ${pkgs.python3}/bin/python3
          rm -- "$donor/.lock"
          if [ "$fixture" = mismatched ]; then stamp=wrong; fi ;;
        empty) uv venv --python ${pkgs.python3}/bin/python3 "$donor" ;;
        bare) mkdir -p "$donor/bin"; ln -s ${pkgs.python3}/bin/python3 "$donor/bin/python" ;;
        directory) mkdir -p "$donor/bin/python" ;;
      esac
      printf '%s\n' "$stamp" > "$donor/.portia_uv_lock_stamp"
      original=$(digest "$donor")
      (
        source "$activationPath"
        if [ "$fixture" = valid ]; then
          test "$VIRTUAL_ENV" = "$donor"
        else
          [[ "$VIRTUAL_ENV" == "$pool/"* ]]
          test "$(cat "$VIRTUAL_ENV/.portia_uv_lock_stamp")" = "$hash"
        fi
        test "$(version "$PORTIA_PYTHON")" = 1
        test "$(command -v python)" = "$PORTIA_PYTHON"
        test -f .venv/.portia-launchers
        test ! -e .venv/pyvenv.cfg
        test ! -e .venv/lib
        for launcher in .venv/bin/python .venv/bin/python3; do
          test "$(env -u PORTIA_PYTHON "$launcher" -c 'import sys;print(sys.executable)')" = "$PORTIA_PYTHON"
        done
      )
      test "$(digest "$donor")" = "$original"
    done
    generation1="$pool/${builtins.baseNameOf (toString pkgs.python3)}-$hash"
    shared_lib=$("$generation1/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
    mkdir "$shared_lib/shared_probe" "$shared_lib/shared_probe-1.dist-info"
    echo 'value = 42' > "$shared_lib/shared_probe/__init__.py"
    printf 'Metadata-Version: 2.1\nName: shared-probe\nVersion: 1\n' > "$shared_lib/shared_probe-1.dist-info/METADATA"
    printf 'shared_probe/__init__.py,,\nshared_probe-1.dist-info/METADATA,,\nshared_probe-1.dist-info/RECORD,,\n' > "$shared_lib/shared_probe-1.dist-info/RECORD"
    before=$(digest "$generation1")
    (cd ../stay-borrowed; source "$activationPath"; source "$activationPath"; test -f .venv/.portia-launchers)
    .venv/bin/python -Ic 'import shared_probe; assert shared_probe.value == 42'
    uv sync --locked
    test ! -e .venv/.portia-launchers
    test -f .venv/pyvenv.cfg
    .venv/bin/python -IBc 'from importlib.util import find_spec; assert find_spec("shared_probe") is None'
    test "$(digest "$generation1")" = "$before"
    printf '%s\n' "$hash" > .venv/.portia_uv_lock_stamp
    standalone=$(digest .venv)
    (source "$activationPath"; test "$PORTIA_PYTHON" = "$PWD/.venv/bin/python")
    sed -i 's/version_probe-1-/version_probe-2-/' pyproject.toml
    UV_PROJECT_ENVIRONMENT=${pkgs.python3} uv lock --python ${pkgs.python3}/bin/python3
    cp pyproject.toml uv.lock ../stay-borrowed/
    (
      source "$activationPath"
      test "$(version "$PORTIA_PYTHON")" = 2
      test "$(version .venv/bin/python)" = 1
      test "$(digest .venv)" = "$standalone"
      uv sync --locked
      test "$(version .venv/bin/python)" = "$(version "$PORTIA_PYTHON")"
    )
    (cd ../stay-borrowed; source "$activationPath"; test -f .venv/.portia-launchers; test "$(version .venv/bin/python3)" = 2)
    (
      cd ../stay-borrowed
      git restore pyproject.toml uv.lock
      (source "$activationPath"; test "$(version .venv/bin/python)" = 1)
      if (
        function ${flock}() {
          (
            unset -f '${flock}'
            cp ../borrow/{pyproject.toml,uv.lock} . || exit 1
            source "$activationPath"
          ) || exit 1
          command ${flock} "$@"
        }
        source "$activationPath"
      ) 2>stale.err; then echo 'Stale activation overwrote the new launcher' >&2; exit 1; fi
      grep -F 'uv.lock changed during validation; not activating' stale.err
      test "$(version .venv/bin/python)" = 2
    )
    git restore pyproject.toml uv.lock
    standalone=$(digest .venv)
    (source "$activationPath"; test "$VIRTUAL_ENV" = "$generation1"; test "$(version "$PORTIA_PYTHON")" = 1)
    rm -rf "$pool/"*
    (
      cd ../stay-borrowed
      git restore pyproject.toml uv.lock
      source "$activationPath"
      test "$VIRTUAL_ENV" = "$generation1"
      test "$(version .venv/bin/python)" = 1
    )
    test "$(digest .venv)" = "$standalone"
    test "$(version .venv/bin/python)" = 2
    if (
      cd ../stay-borrowed
      git restore pyproject.toml uv.lock
      uv() { printf '\n' >> uv.lock && command uv "$@"; }
      source "$activationPath"
    ) 2>reuse.err; then echo 'Activated stale cached generation' >&2; exit 1; fi
    grep -F 'uv.lock changed during validation; not activating' reuse.err
    rm -r "$donor/bin/python"
    uv venv --allow-existing --python "${pkgs.python3}/bin/python3" "$donor"
    (cd "../main tree"; source "$activationPath"; test ! -e .venv/.portia-launchers)
    rm -rf "$donor" "$pool/"*
    for fault in directory changed_lock; do
      rm -rf .venv "$pool/"*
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
      UV_PROJECT_ENVIRONMENT="${pkgs.python3}" uv lock --check --python "${pkgs.python3}/bin/python3" || exit 1
      generation="${builtins.baseNameOf (toString pkgs.python3)}-$LOCK_HASH"
      pool="''${XDG_CACHE_HOME:-$HOME/.cache}/portia-venvs"
      resolve_path() { IFS= read -r -d "" "$1" < <(realpath -ez -- "$2" 2>/dev/null); }
      if IFS= read -r -d "" common_dir < <(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null && printf '\0') &&
          resolve_path common_dir "''${common_dir%$'\n'}" && [[ "$common_dir" != *:* ]]; then
        pool="$common_dir/portia-venvs"
      fi
      mkdir -p "$pool" || exit 1
      resolve_path pool "$pool" || exit 1
      [[ "$pool" != *:* ]] || { echo "PORTIA: venv cache path cannot contain ':' ($pool)" >&2; exit 1; }
      venv="$pool/$generation"
      has_python() { [ -f "$1/bin/python" ] && [ -x "$1/bin/python" ]; }
      is_venv() {
        [[ -f "$1/pyvenv.cfg" ]] && has_python "$1" && "$1/bin/python" -IBc \
          'import os, sys; sys.exit(not (sys.prefix != sys.base_prefix and os.path.samefile(sys.prefix, sys.argv[1])))' "$1"
      }
      stamped_venv() {
        [[ "$1" != *:* && ! -e "$1/.portia-launchers" && -f "$1/.portia_uv_lock_stamp" ]] &&
          [[ "$(cat "$1/.portia_uv_lock_stamp")" = "$LOCK_HASH" ]] && is_venv "$1"
      }
      valid_donor() (
        stamped_venv "$1" || exit 1
        local audit="$1"
        if [[ ! -f "$audit/.lock" || -L "$audit/.lock" ]]; then
          audit=$(mktemp -d) || exit 1
          trap 'rm -rf -- "$audit"' EXIT
          ln -s -- "$1"/{pyvenv.cfg,bin,lib,lib64} "$audit/" || exit 1
        fi
        UV_PROJECT_ENVIRONMENT="$audit" uv sync --locked --check --offline --quiet --python "${pkgs.python3}/bin/python3"
      )
      if resolve_path candidate .venv && valid_donor "$candidate"; then
        venv="$candidate"
      elif ! stamped_venv "$venv"; then
        while IFS= read -r -d "" field; do
          [[ "$field" == 'worktree '* && "$field" != *:* ]] || continue
          resolve_path candidate "''${field#worktree }/.venv" || continue
          if valid_donor "$candidate"; then
            venv="$candidate"
            break
          fi
        done < <(git worktree list --porcelain -z 2>/dev/null)
        if ! stamped_venv "$venv"; then
          (
            ${flock} -x 9 || exit 1
            stamped_venv "$venv" && exit 0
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
            is_venv "$venv" || { echo "PORTIA: not a virtual environment after sync: $venv" >&2; exit 1; }
            printf '%s\n' "$LOCK_HASH" > "$venv/.stamp.tmp" &&
              mv "$venv/.stamp.tmp" "$venv/.portia_uv_lock_stamp"
          ) 9>"$venv.lock" || exit 1
        fi
      fi
      (
        ${flock} -x 9 || exit 1
        if [[ "$(lock_hash)" != "$LOCK_HASH" ]]; then
          echo "PORTIA: uv.lock changed during validation; not activating $venv" >&2; exit 1
        fi
        [[ ! -L .venv ]] || exit 0
        if [[ ! -e .venv ]]; then
          mkdir -p .venv/bin && touch .venv/.portia-launchers || exit 1
        fi
        [[ -f .venv/.portia-launchers ]] || exit 0
        if [[ -f .venv/pyvenv.cfg ]]; then
          shopt -s nullglob dotglob
          for pth in .venv/lib/python*/site-packages/_portia_shared.pth; do rm -- "$pth" || exit 1; done
          packages=(.venv/lib/python*/site-packages/*)
          if (( ''${#packages[@]} )) || [[ -f .venv/bin/activate ]]; then
            rm -- .venv/.portia-launchers; exit $?
          fi
          rm -- .venv/pyvenv.cfg || exit 1
        fi
        stub=$(mktemp .venv/bin/.python.XXXXXXXX) || exit 1
        trap 'rm -f -- "$stub"' EXIT
        printf '#!%s\nif [[ -n ''${UV:-} ]]; then exec %s "$0" "$@"; fi\nexec %q -B "$@"\n' \
          '${pkgs.runtimeShell}' '${materializeBorrower}' "$venv/bin/python" > "$stub" &&
          chmod 755 "$stub" && mv -f -- "$stub" .venv/bin/python && ln -sfn python .venv/bin/python3
      ) 9<. || exit 1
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
