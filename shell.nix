{ pkgs ? import <nixpkgs> {} }:

let
  staticPkgs = pkgs.pkgsStatic;
  flock = "${if pkgs.stdenv.isLinux then pkgs.util-linux else pkgs.flock}/bin/flock";
  checkRecords = pkgs.writeText "portia-check-wheel-records.py" ''
    import csv
    import os
    import stat
    import sys
    import sysconfig

    if not os.path.samefile(sys.base_prefix, sys.argv[1]):
        sys.exit(f"Unexpected base Python: {sys.base_prefix} (expected {sys.argv[1]})")
    for root in {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}:
        for entry in os.scandir(root):
            if not entry.name.endswith(".dist-info"):
                continue
            with open(os.path.join(entry.path, "RECORD"), encoding="utf-8", newline="") as record:
                rows = csv.reader(record, strict=True)
                for path, _, size in rows:
                    installed = os.stat(os.path.join(root, path))
                    if not stat.S_ISREG(installed.st_mode) or (size and installed.st_size != int(size)):
                        sys.exit(f"Invalid installed file in {entry.name}: {path}")
                if not rows.line_num:
                    sys.exit(f"Empty wheel RECORD: {entry.path}")
  '';
  venvChecks = ''
    has_python() { [ -f "$1/bin/python" ] && [ -x "$1/bin/python" ]; }
    is_venv() {
      [[ -f "$1/pyvenv.cfg" ]] && has_python "$1" && env -u UV "$1/bin/python" -IBc \
        'import os, sys; sys.exit(not (sys.prefix != sys.base_prefix and os.path.samefile(sys.prefix, sys.argv[1])))' "$1"
    }
    converted_venv() { [[ ! -L "$1/bin" ]] && is_venv "$1"; }
  '';
  materializeBorrower = pkgs.writeShellScript "portia-materialize-borrower" ''
    set -eu
    ${venvChecks}
    launcher=$1; shift
    bin=''${launcher%/*}
    (
      ${flock} -x 9
      cd -P -- "$bin/.."
      if [[ -f .portia-launchers ]]; then
        if ! converted_venv "$PWD"; then
          ${pkgs.uv}/bin/uv venv --no-project --allow-existing --python ${pkgs.python3}/bin/python3 "$PWD" >&2
          converted_venv "$PWD" || exit 1
        fi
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
  # uv supplies the worker dependencies. Keep caller-provided Python paths visible.
  dontAddPythonPath = true;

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
    staticPkgs.pueue
  ];

  LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.libclang}/lib";
  EXO_STATIC_TOOLS_DIR = "${exoStaticTools}/bin";
  PORTIA_STATIC_PUEUE_DIR = pkgs.lib.optionalString pkgs.stdenv.isLinux "${staticPkgs.pueue}/bin";

  passthru.tests.worktreeVenv = pkgs.runCommandLocal "portia-worktree-venv-test" {
    nativeBuildInputs = [ pkgs.git pkgs.uv pkgs.python3 ];
    inherit dontAddPythonPath;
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
        wheel.writestr("version_probe.py", f"value = {version}\ndef main(): print(value)\n")
        if version == 1:
            wheel.writestr(f"{info}/entry_points.txt", "[console_scripts]\nportia-l1-only = version_probe:main\n")
        wheel.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: version-probe\nVersion: {version}\n")
        wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        wheel.writestr(f"{info}/RECORD", "".join(f"{member.filename},,{member.file_size}\n" for member in wheel.infolist()) + f"{info}/RECORD,,\n")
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

    donor="$PWD/.venv"
    pool="$TMPDIR/"$'pool\n'
    mkdir "$pool"
    ln -s "$pool" .git/portia-venvs
    hash=$(sha256sum < uv.lock | cut -d' ' -f1)
    generation1="$pool/${builtins.baseNameOf (toString pkgs.python3)}-$hash"
    cd ../borrow
    version() { "$1" -IBc 'import version_probe; print(version_probe.value)'; }
    digest() { tar -cf - -C "$1" . | sha256sum; }
    mkdir -p .venv/bin
    for fixture in mismatched empty bare directory valid; do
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
        cd "../main tree"
        source "$activationPath"
        test "$PYTHONPATH" = "$PWD/scripts"
        if [ "$fixture" = valid ]; then
          test "$VIRTUAL_ENV" = "$donor"
          test ! -e "$generation1"
        else
          test "$VIRTUAL_ENV" = "$generation1"
        fi
      )
      (
        export UV_LINK_MODE=symlink
        source "$activationPath"
        test "$VIRTUAL_ENV" = "$generation1"
        test "$(cat "$VIRTUAL_ENV/.portia_uv_lock_stamp")" = "$hash"
        test "$(version "$PORTIA_PYTHON")" = 1
        "$PORTIA_PYTHON" -IBc 'from pathlib import Path; import version_probe; assert not Path(version_probe.__file__).is_symlink()'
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
    rm .venv/bin/python
    touch .venv/pyvenv.cfg
    (source "$activationPath"; test ! -e .venv/pyvenv.cfg; test -f .venv/.portia-launchers
     test "$(version .venv/bin/python)" = 1; test "$(version .venv/bin/python3)" = 1)
    for layout in symlink copied; do
      git worktree add -q --detach "../converted-$layout"
      (
        cd "../converted-$layout"
        source "$activationPath"
        uv venv --no-project --allow-existing --python ${pkgs.python3}/bin/python3 .venv
        test -f .venv/.portia-launchers && test -L .venv/bin/python
        uv sync --locked
        if [ "$layout" = copied ]; then
          cp -L .venv/bin/python .venv/bin/copied-python && mv -fT .venv/bin/copied-python .venv/bin/python
          test ! -L .venv/bin/python
        fi
        test -f .venv/.portia-launchers && test "$(version .venv/bin/python)" = 1
        printf '%s\n' "$hash" > .venv/.portia_uv_lock_stamp
        converted_digest() { tar -cf - --exclude='./.portia-launchers' -C .venv . | sha256sum; }
        before=$(converted_digest)
        source "$activationPath"
        test ! -e .venv/.portia-launchers && test "$VIRTUAL_ENV" = "$PWD/.venv"
        test "$(converted_digest)" = "$before"
        test "$(version .venv/bin/python3)" = 1
      )
    done
    (
      source "$activationPath"
      (
        cd "../main tree"
        sed -i 's/version_probe-1-/version_probe-2-/' pyproject.toml
        UV_PROJECT_ENVIRONMENT="$donor" uv lock --python ${pkgs.python3}/bin/python3
        UV_PROJECT_ENVIRONMENT="$donor" uv sync --locked
        test "$(version "$donor/bin/python")" = 2
      )
      test "$(version "$PORTIA_PYTHON")" = 1
      test "$(version .venv/bin/python)" = 1
    )
    shared_lib=$("$generation1/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
    reject_damaged() {
      local damaged
      damaged=$(digest "$generation1")
      if (source "$activationPath") 2>damaged.err; then echo 'Reused damaged pool generation' >&2; exit 1; fi
      grep -F "damaged published environment: $generation1" damaged.err
      test "$(digest "$generation1")" = "$damaged"
    }
    printf '%s\0\n' "$hash" > "$generation1/.portia_uv_lock_stamp"
    reject_damaged
    printf '%s\n' "$hash" > "$generation1/.portia_uv_lock_stamp"
    mv "$shared_lib/version_probe.py" ../saved-probe.py
    reject_damaged
    printf 'v' > "$shared_lib/version_probe.py"
    reject_damaged
    mv ../saved-probe.py "$shared_lib/version_probe.py"
    rm -- "$generation1/.portia_uv_lock_stamp" "$shared_lib/version_probe.py"
    (source "$activationPath"; test "$VIRTUAL_ENV" = "$generation1"; test "$(version "$PORTIA_PYTHON")" = 1
     cmp "$generation1/.portia_uv_lock_stamp" <(printf '%s\n' "$hash"))
    mkdir "$shared_lib/shared_probe" "$shared_lib/shared_probe-1.dist-info"
    echo 'value = 42' > "$shared_lib/shared_probe/__init__.py"
    printf 'Metadata-Version: 2.1\nName: shared-probe\nVersion: 1\n' > "$shared_lib/shared_probe-1.dist-info/METADATA"
    printf 'shared_probe/__init__.py,,\nshared_probe-1.dist-info/METADATA,,\nshared_probe-1.dist-info/RECORD,,\n' > "$shared_lib/shared_probe-1.dist-info/RECORD"
    reject_damaged
    rm -r -- "$shared_lib/shared_probe-1.dist-info"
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
    (
      cd ../stay-borrowed
      git restore pyproject.toml uv.lock
      source "$activationPath"
      test "$(command -v portia-l1-only)" = "$generation1/bin/portia-l1-only"
      cp ../borrow/{pyproject.toml,uv.lock} .
      source "$activationPath"
      test -f .venv/.portia-launchers && test "$(version .venv/bin/python3)" = 2
      if command -v portia-l1-only; then echo 'Stale L1 command on PATH' >&2; exit 1; fi
    )
    (
      cd ../stay-borrowed
      git restore pyproject.toml uv.lock
      (source "$activationPath"; test "$(version .venv/bin/python)" = 1)
      if (
        function ${flock}() {
          if [[ ! . -ef /dev/fd/9 ]]; then command ${flock} "$@"; return; fi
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
      uv() {
        if [[ "$1" = sync && " $* " != *' --check '* ]]; then
          cp '../main tree/'{pyproject.toml,uv.lock} . || return 1
          command uv "$@" || return 1
          git restore pyproject.toml uv.lock
          touch interleaved
        else command uv "$@"; fi
      }
      source "$activationPath"
      test -f interleaved
      test "$VIRTUAL_ENV" = "$generation1"
      test "$(version "$PORTIA_PYTHON")" = 1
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
    if (
      cd ../stay-borrowed
      git restore pyproject.toml uv.lock
      function ${flock}() {
        command ${flock} "$@" || return 1
        if [[ . -ef /dev/fd/9 ]]; then sed -i 's/dependencies=\["version-probe"\]/dependencies=[]/' pyproject.toml; fi
      }
      source "$activationPath"
    ) 2>reuse.err; then echo 'Activated despite manifest-only drift' >&2; exit 1; fi
    grep -F 'pyproject.toml changed during validation; not activating' reuse.err
    git worktree add -q --detach '../colon:tree'
    if (cd '../colon:tree'; source "$activationPath") 2>colon.err; then echo 'Accepted colon in worktree' >&2; exit 1; fi
    grep -F "without ':'" colon.err
    test ! -e '../colon:tree/.venv'
    ln -s '../colon:tree' scripts
    if (source "$activationPath") 2>colon.err; then echo 'Accepted colon in scripts path' >&2; exit 1; fi
    grep -F "without ':'" colon.err
    rm scripts
    for fault in directory wrong_install changed_manifest changed_lock; do
      git restore pyproject.toml uv.lock
      rm -rf .venv "$pool/"*
      if (
        uv() {
          if [[ "$1" != sync || " $* " == *' --check '* ]]; then command uv "$@"
          elif [ "$fault" = directory ]; then mkdir -p "$UV_PROJECT_ENVIRONMENT/bin/python"
          elif [ "$fault" = wrong_install ]; then UV_PROJECT_ENVIRONMENT="$UV_PROJECT_ENVIRONMENT" command uv sync --project '../main tree' --locked --python ${pkgs.python3}/bin/python3
          elif [ "$fault" = changed_manifest ]; then command uv "$@" && sed -i 's/dependencies=\["version-probe"\]/dependencies=[]/' pyproject.toml
          else printf '\n' >> uv.lock; fi
        }
        source "$activationPath"
      ) 2>sync.err; then
        echo "Shell published a bad sync ($fault)" >&2; exit 1
      fi
      expected="$pool/${builtins.baseNameOf (toString pkgs.python3)}-$hash"
      if [ "$fault" = directory ]; then
        grep -F "not a regular executable after sync: $expected/bin/python" sync.err
      elif [ "$fault" = wrong_install ]; then
        grep -F "installed files or dependencies do not match after sync: $expected" sync.err
      elif [ "$fault" = changed_manifest ]; then
        grep -F "pyproject.toml changed during sync; not publishing $expected" sync.err
      else
        grep -F "uv.lock changed during sync; not publishing $expected" sync.err
      fi
      test -z "$(find "$pool" -name .portia_uv_lock_stamp -print)"
    done
    touch "$out"
  '';

  shellHook = ''
    if ! IFS= read -r -d "" scripts_path < <(realpath -mz -- "$PWD/scripts") ||
        [[ "$PWD" == *:* || "$scripts_path" == *:* ]]; then
      echo "PORTIA: worktree and scripts paths must be resolvable without ':' ($PWD/scripts)" >&2; exit 1
    fi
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
      file_hash() { local sum; sum=$(sha256sum < "$1") || return 1; printf '%s\n' "''${sum%% *}"; }
      LOCK_HASH="$(file_hash uv.lock)" && manifest_hash="$(file_hash pyproject.toml)" || exit 1
      check_inputs() {
        local root="$1" stage="$2" action="$3" file expected
        for file in uv.lock pyproject.toml; do
          if [[ "$file" = uv.lock ]]; then expected=$LOCK_HASH; else expected=$manifest_hash; fi
          if [[ "$(file_hash "$root/$file")" != "$expected" ]]; then
            echo "PORTIA: $file changed $stage; $action $venv" >&2; return 1
          fi
        done
      }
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
      ${venvChecks}
      stamped_venv() {
        [[ "$1" != *:* && ! -e "$1/.portia-launchers" && -f "$1/.portia_uv_lock_stamp" ]] &&
          cmp -s -- "$1/.portia_uv_lock_stamp" <(printf '%s\n' "$LOCK_HASH")
      }
      installed_as_locked() (
        is_venv "$1" && "$1/bin/python" -IB ${checkRecords} "${pkgs.python3}" || exit 1
        local audit="$1"
        if [[ ! -f "$audit/.lock" || -L "$audit/.lock" ]]; then
          audit=$(mktemp -d) || exit 1
          trap 'rm -rf -- "$audit"' EXIT
          ln -s -- "$1"/{pyvenv.cfg,bin,lib,lib64} "$audit/" || exit 1
        fi
        UV_PROJECT_ENVIRONMENT="$audit" uv sync --project "$2" --locked --check --offline --quiet --python "$audit/bin/python"
      )
      valid_environment() { stamped_venv "$1" && installed_as_locked "$1" "$PWD"; }
      if [[ ! -L .venv && -f .venv/.portia-launchers && -f .venv/pyvenv.cfg ]]; then
        (
          ${flock} -x 9 || exit 1
          if [[ ! -L .venv && -f .venv/.portia-launchers ]] && converted_venv .venv; then
            rm -- .venv/.portia-launchers
          fi
        ) 9<. || exit 1
      fi
      if [[ ! -L .venv ]] && resolve_path candidate .venv && valid_environment "$candidate"; then
        venv="$candidate"
      else
        (
          ${flock} -x 9 || exit 1
          if [[ -L "$venv" || -e "$venv/.portia_uv_lock_stamp" || -L "$venv/.portia_uv_lock_stamp" ]]; then
            [[ ! -L "$venv" ]] && valid_environment "$venv" && exit 0
            echo "PORTIA: damaged published environment: $venv" >&2; exit 1
          fi
          echo "[portia nix-shell] Creating pinned Python environment: $venv"
          snapshot=$(mktemp -d -- "$PWD/../.portia-sync.XXXXXXXX" 2>/dev/null || mktemp -d) || exit 1
          trap 'rm -rf -- "$snapshot"' EXIT
          cp -- pyproject.toml uv.lock "$snapshot/" || exit 1
          check_inputs "$snapshot" 'before sync' 'not publishing' || exit 1
          rm -rf -- "$venv" || exit 1
          UV_LINK_MODE=hardlink UV_PROJECT_ENVIRONMENT="$venv" uv sync --project "$snapshot" --locked --python "${pkgs.python3}/bin/python3" || exit 1
          check_inputs . 'during sync' 'not publishing' || exit 1
          if ! has_python "$venv"; then
            echo "PORTIA: not a regular executable after sync: $venv/bin/python" >&2; exit 1
          fi
          installed_as_locked "$venv" "$snapshot" || { echo "PORTIA: installed files or dependencies do not match after sync: $venv" >&2; exit 1; }
          check_inputs . 'during validation' 'not publishing' || exit 1
          printf '%s\n' "$LOCK_HASH" > "$venv/.stamp.tmp" &&
            mv "$venv/.stamp.tmp" "$venv/.portia_uv_lock_stamp"
        ) 9>>"$venv.lock" || exit 1
      fi
      (
        ${flock} -x 9 || exit 1
        check_inputs . 'during validation' 'not activating' || exit 1
        [[ ! -L .venv ]] || exit 0
        if [[ -f .venv/.portia-launchers ]]; then
          if converted_venv .venv; then rm -- .venv/.portia-launchers; exit $?; fi
          [[ ! -L .venv/bin ]] || exit 1
          mkdir -p .venv/bin && rm -f -- .venv/pyvenv.cfg || exit 1
        else
          if [[ -e .venv ]]; then
            [[ -d .venv ]] || exit 0
            shopt -s nullglob dotglob
            entries=(.venv/*)
            if (( ''${#entries[@]} )); then
              [[ ''${#entries[@]} == 1 && -d .venv/bin && ! -L .venv/bin ]] || exit 0
              entries=(.venv/bin/*)
              (( ''${#entries[@]} == 0 )) || exit 0
            fi
          fi
          mkdir -p .venv/bin && touch .venv/.portia-launchers || exit 1
        fi
        stub=$(mktemp .venv/bin/.python.XXXXXXXX) || exit 1
        trap 'rm -f -- "$stub"' EXIT
        printf '#!%s\nif [[ -n ''${UV:-} ]]; then exec %s "$0" "$@"; fi\nexec %q -B "$@"\n' \
          '${pkgs.runtimeShell}' '${materializeBorrower}' "$venv/bin/python" > "$stub" &&
          chmod 755 "$stub" && mv -f -- "$stub" .venv/bin/python && ln -sfn python .venv/bin/python3
      ) 9<. || exit 1
      export PORTIA_PYTHON="$venv/bin/python"
      export VIRTUAL_ENV="$venv"
      path_suffix=":$PATH:"
      if [[ -n ''${PORTIA_MANAGED_BIN:-} ]]; then
        while [[ "$path_suffix" == *":$PORTIA_MANAGED_BIN:"* ]]; do
          path_suffix=''${path_suffix/":$PORTIA_MANAGED_BIN:"/:}
        done
      fi
      export PORTIA_MANAGED_BIN="$venv/bin"
      export PATH="$PORTIA_MANAGED_BIN:$EXO_TARGET_DIR/release:$EXO_TARGET_DIR/debug''${path_suffix%:}"
      export PYTHONPATH="$PWD/scripts''${PYTHONPATH:+:$PYTHONPATH}"
    fi

    echo "[portia nix-shell] Ready (PORTIA_PYTHON=''${PORTIA_PYTHON:-python3})."
    echo "  Build CLI : cargo build --release -p portia-cli"
    echo "  Open TUI  : cargo run --release -p portia-cli -- tui --db examples/bgp_incidents.sqlite"
  '';
}
