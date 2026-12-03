{ pkgs, libraryPath }:
let
  inherit (pkgs) lib python3;
  # Ask uv for the project's locked default requirements. Select the highest
  # priority compatible wheel with packaging's CPython/Linux compatibility tags.
  selection = pkgs.runCommand "portia-cpython-wheels.json" {
    nativeBuildInputs = [ pkgs.uv (python3.withPackages (p: [ p.packaging ])) ];
  } ''
    cp ${../pyproject.toml} pyproject.toml
    cp ${../uv.lock} uv.lock
    export UV_OFFLINE=1 UV_CACHE_DIR="$TMPDIR/cache" UV_PYTHON_DOWNLOADS=never
    uv export --locked --python ${python3}/bin/python3 --no-dev --no-emit-project \
      --no-config --format requirements.txt --no-annotate --no-hashes --no-header > requirements.txt
    python3 - <<'PY' > "$out"
    import base64
    import json
    import tomllib
    from pathlib import Path
    from urllib.parse import unquote, urlsplit
    from packaging.requirements import Requirement
    from packaging.tags import sys_tags
    from packaging.utils import canonicalize_name, parse_wheel_filename

    lock = tomllib.loads(Path("uv.lock").read_text())
    packages = {(canonicalize_name(p["name"]), p["version"]): p for p in lock["package"]}
    priority = {tag: index for index, tag in enumerate(sys_tags())}
    selected = []
    for line in Path("requirements.txt").read_text().splitlines():
        if not line.strip():
            continue
        req = Requirement(line)
        if req.marker and not req.marker.evaluate():
            continue
        (pin,) = req.specifier
        if pin.operator != "==" or req.url:
            raise ValueError(f"{req} is not a locked registry package")
        package = packages[canonicalize_name(req.name), pin.version]
        candidates = []
        for wheel in package.get("wheels", []):
            name = unquote(urlsplit(wheel["url"]).path.rsplit("/", 1)[1])
            tags = parse_wheel_filename(name)[-1]
            rank = min((priority[t] for t in tags if t in priority), default=None)
            if rank is not None:
                candidates.append((rank, name, wheel))
        if not candidates:
            raise ValueError(f"no compatible wheel in uv.lock for {req}")
        _, name, wheel = min(candidates)
        algorithm, digest = wheel["hash"].split(":")
        if algorithm != "sha256":
            raise ValueError(f"expected SHA256 for {name}")
        sri = base64.b64encode(bytes.fromhex(digest)).decode()
        selected.append({"name": name, "url": wheel["url"], "hash": f"sha256-{sri}"})
    print(json.dumps(selected, sort_keys=True))
    PY
  '';
  wheels = builtins.fromJSON (builtins.readFile selection);
  wheelhouse = pkgs.linkFarm "portia-python-wheelhouse" (map (wheel: {
    inherit (wheel) name;
    path = pkgs.fetchurl { inherit (wheel) name url hash; };
  }) wheels);
  venv = pkgs.runCommand "portia-test-python-${python3.version}" { } ''
    export HOME="$TMPDIR" UV_CACHE_DIR="$TMPDIR/uv" UV_PYTHON_DOWNLOADS=never
    ${pkgs.uv}/bin/uv venv --offline --no-project --python ${python3}/bin/python3 "$out"
    # All archives have already passed their fixed-output hash check. Unpack
    # directly into the final venv without a second six-GiB pip or uv cache.
    PYTHONPATH=${python3.pkgs.installer}/${python3.sitePackages} \
      "$out/bin/python" -B -m installer --prefix "$out" --no-compile-bytecode \
      --overwrite-existing ${wheelhouse}/*.whl
    CUDA_VISIBLE_DEVICES="" LD_LIBRARY_PATH=${libraryPath} \
      "$out/bin/python" -IB -c 'import torch, transformers, numpy, pyarrow, safetensors'
  '';
  # A shebang launcher also works when referenced by a workspace .venv/bin
  # symlink. CPython must discover pyvenv.cfg at the retained Nix venv.
  commands = pkgs.runCommand "portia-test-python-commands" { } ''
    mkdir -p "$out/bin"
    cat > "$out/bin/python" <<'SH'
    #!${pkgs.bash}/bin/bash
    export LD_LIBRARY_PATH="${libraryPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    exec ${venv}/bin/python "$@"
    SH
    chmod +x "$out/bin/python"
    ln -s python "$out/bin/python3"
  '';
  # An independently reproducible version of the Buck test resource. The
  # worker already mounts this venv; the archive travels as a test input.
  hotBytecode = pkgs.runCommand "portia-qwen-bytecode.tar.gz" { } ''
    ${pkgs.runtimeShell} ${../build/fixtures/prepare-python-bytecode} ${commands}/bin/python "$out"
  '';
in
{ inherit venv commands hotBytecode; }
