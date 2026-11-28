"""Stage, verify and distribute binary relay artifacts."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import fleet as _pkg


@dataclass(frozen=True)
class BinaryRelayArtifact:
    """Verified local staging bundle exported from warm builder Node 0 for `< 25s` sibling fan-out."""

    local_tarball_path: Path
    tarball_sha256: str
    manifest: dict[str, Any]
    remote_portia_dir: str = _pkg.DEFAULT_REMOTE_PORTIA_DIR


def stage_binary_relay_from_builder(
    builder_lease: _pkg.ColabWorkerLease,
    local_staging_dir: str | Path,
    *,
    remote_portia_dir: str = _pkg.DEFAULT_REMOTE_PORTIA_DIR,
    remote_relay_dir: str = _pkg.DEFAULT_REMOTE_RELAY_DIR,
    remote_src_tarball: str = "/content/portia_src.tar.gz",
    tensor_vm_bundle_dirs: Sequence[str] = (),
    ensure_release_binaries_built: bool = False,
    timeout: float | None = 900.0,
) -> BinaryRelayArtifact:
    """Export `/content/portia/target/release/{portia-cli,portia-lab}` + `TensorVmBundle`s + `portia_src.tar.gz`
    from warm builder Node 0 (`wsm-l4`) via streaming `colab ssh -- tar -czf -` into a local relay tarball.
    """
    staging_root = _pkg.Path(local_staging_dir).expanduser().resolve()
    staging_root.mkdir(parents=True, exist_ok=True)
    remote_payload_dir = f"{remote_relay_dir.rstrip('/')}/payload"

    bundle_json = _pkg.json.dumps([str(p) for p in tensor_vm_bundle_dirs])
    build_clause = (
        f"if [ ! -x {_pkg.shlex.quote(remote_portia_dir)}/target/release/portia-lab ] || "
        f"[ ! -x {_pkg.shlex.quote(remote_portia_dir)}/target/release/portia-cli ]; then "
        f"(cd {_pkg.shlex.quote(remote_portia_dir)} && CARGO_BUILD_JOBS=4 cargo build --release --bin portia-cli --bin portia-lab); "
        "fi\n"
        if ensure_release_binaries_built
        else ""
    )

    remote_pack_py = (
        "import hashlib, json, os, pathlib, shutil, subprocess\n"
        f"portia_dir = pathlib.Path({remote_portia_dir!r})\n"
        f"relay_dir = pathlib.Path({remote_relay_dir!r})\n"
        f"src_tar_hint = pathlib.Path({remote_src_tarball!r})\n"
        f"bundle_dirs = json.loads({bundle_json!r})\n"
        "if relay_dir.exists(): shutil.rmtree(relay_dir)\n"
        "payload_dir = relay_dir / 'payload'\n"
        "(payload_dir / 'target' / 'release').mkdir(parents=True, exist_ok=True)\n"
        "(payload_dir / 'tensor_vm_bundles').mkdir(parents=True, exist_ok=True)\n"
        "def sha256_f(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        while c := f.read(1048576): h.update(c)\n"
        "    return h.hexdigest()\n"
        "files_meta = {}\n"
        "for bin_name in ('portia-cli', 'portia-lab'):\n"
        "    src_b = portia_dir / 'target' / 'release' / bin_name\n"
        "    if not src_b.is_file():\n"
        "        raise FileNotFoundError(f'Missing release binary on builder node: {src_b}')\n"
        "    dst_b = payload_dir / 'target' / 'release' / bin_name\n"
        "    shutil.copy2(src_b, dst_b)\n"
        "    os.chmod(dst_b, 0o755)\n"
        "    files_meta[f'target/release/{bin_name}'] = sha256_f(dst_b)\n"
        "dst_src_tar = payload_dir / 'portia_src.tar.gz'\n"
        "if src_tar_hint.is_file():\n"
        "    shutil.copy2(src_tar_hint, dst_src_tar)\n"
        "else:\n"
        "    subprocess.run([\n"
        "        'tar', '-czf', str(dst_src_tar),\n"
        "        '--exclude=target', '--exclude=.git', '--exclude=.venv', '--exclude=__pycache__',\n"
        "        '-C', str(portia_dir), '.'\n"
        "    ], check=True)\n"
        "files_meta['portia_src.tar.gz'] = sha256_f(dst_src_tar)\n"
        "resolved_bundles = list(bundle_dirs)\n"
        "default_vm_root = portia_dir / 'artifacts' / 'tensor_vm_bundles'\n"
        "if not resolved_bundles and default_vm_root.is_dir():\n"
        "    for child in sorted(default_vm_root.iterdir()):\n"
        "        if child.is_dir() and (child / 'manifest.json').is_file() and (child / 'tables.safetensors').is_file():\n"
        "            resolved_bundles.append(str(child))\n"
        "bundles_meta = {}\n"
        "for b_raw in resolved_bundles:\n"
        "    bp = pathlib.Path(b_raw)\n"
        "    slug = bp.name\n"
        "    out_b = payload_dir / 'tensor_vm_bundles' / slug\n"
        "    out_b.mkdir(parents=True, exist_ok=True)\n"
        "    for req_f in ('manifest.json', 'tables.safetensors'):\n"
        "        sf = bp / req_f\n"
        "        if not sf.is_file():\n"
        "            raise FileNotFoundError(f'TensorVmBundle {bp} missing {req_f}')\n"
        "        df = out_b / req_f\n"
        "        shutil.copy2(sf, df)\n"
        "        rel_k = f'tensor_vm_bundles/{slug}/{req_f}'\n"
        "        files_meta[rel_k] = sha256_f(df)\n"
        "    bundles_meta[slug] = {\n"
        "        'manifest_sha256': files_meta[f'tensor_vm_bundles/{slug}/manifest.json'],\n"
        "        'tables_safetensors_sha256': files_meta[f'tensor_vm_bundles/{slug}/tables.safetensors'],\n"
        "    }\n"
        "manifest = {\n"
        "    'schema': 'portia-cavalry-binary-relay-v1',\n"
        "    'builder_session': " + repr(builder_lease.session_name) + ",\n"
        "    'remote_portia_dir': str(portia_dir),\n"
        "    'files_sha256': files_meta,\n"
        "    'tensor_vm_bundles': bundles_meta,\n"
        "}\n"
        "(payload_dir / 'relay_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding='utf-8')\n"
    )
    remote_script = (
        "set -euo pipefail\n"
        + build_clause
        + f"python3 -c {_pkg.shlex.quote(remote_pack_py)}\n"
    )
    builder_lease.ssh_bash(remote_script, timeout=timeout)

    local_tarball = staging_root / "portia_binary_relay.tar.gz"
    builder_lease.ssh_stream_tar_download(remote_payload_dir, local_tarball, timeout=timeout)

    if not local_tarball.is_file() or local_tarball.stat().st_size == 0:
        raise _pkg.ColabCavalryError(f"Builder SSH tar stream produced empty/missing relay tarball at {local_tarball}")

    manifest_data = _pkg.verify_local_binary_relay_tarball(local_tarball)
    return _pkg.BinaryRelayArtifact(
        local_tarball_path=local_tarball,
        tarball_sha256=_pkg._sha256_file(local_tarball),
        manifest=manifest_data,
        remote_portia_dir=remote_portia_dir,
    )


def verify_local_binary_relay_tarball(tarball_path: str | Path) -> dict[str, Any]:
    """Validate `relay_manifest.json` and per-member SHA-256 digests inside a local relay tarball."""
    tpath = _pkg.Path(tarball_path)
    if not tpath.is_file():
        raise FileNotFoundError(f"Binary relay tarball not found: {tpath}")

    with _pkg.tempfile.TemporaryDirectory(prefix="portia_relay_verify_") as tmp_s:
        tmp_dir = _pkg.Path(tmp_s)
        with _pkg.tarfile.open(tpath, "r:gz") as tf:
            for member in tf.getmembers():
                norm_name = _pkg.Path(member.name)
                if norm_name.is_absolute() or ".." in norm_name.parts:
                    raise _pkg.ColabCavalryError(f"Unsafe path in binary relay tarball: {member.name!r}")
            try:
                tf.extractall(tmp_dir, filter="data")
            except TypeError:
                tf.extractall(tmp_dir)

        manifest_file = tmp_dir / "relay_manifest.json"
        if not manifest_file.is_file():
            raise _pkg.ColabCavalryError(f"Binary relay tarball {tpath} missing relay_manifest.json")
        manifest: dict[str, Any] = _pkg.json.loads(manifest_file.read_text(encoding="utf-8"))
        files_sha256 = manifest.get("files_sha256")
        if not isinstance(files_sha256, dict):
            raise _pkg.ColabCavalryError("relay_manifest.json missing 'files_sha256' object")

        for req_key in ("target/release/portia-cli", "target/release/portia-lab", "portia_src.tar.gz"):
            if req_key not in files_sha256:
                raise _pkg.ColabCavalryError(f"relay_manifest.json missing required artifact {req_key!r}")

        for rel_path, expected_sha in files_sha256.items():
            extracted = tmp_dir / rel_path
            if not extracted.is_file():
                raise _pkg.ColabCavalryError(f"Relay tarball missing declared file {rel_path!r}")
            actual_sha = _pkg._sha256_file(extracted)
            if actual_sha != expected_sha:
                raise _pkg.ColabCavalryError(
                    f"SHA-256 mismatch in binary relay tarball for {rel_path!r}: {actual_sha} != {expected_sha}"
                )
        return manifest


def hydrate_worker_from_binary_relay(
    worker_lease: _pkg.ColabWorkerLease,
    artifact: BinaryRelayArtifact,
    *,
    remote_relay_dir: str = _pkg.DEFAULT_REMOTE_RELAY_DIR,
    remote_custody_vault: str = _pkg.DEFAULT_REMOTE_CUSTODY_VAULT,
    timeout: float | None = 300.0,
) -> None:
    """Stream `portia_binary_relay.tar.gz` over `colab ssh -s <name> -- tar -xzf - -C ...` to a sibling
    Colab GPU node (zero `/api/contents/` size cap!), verify SHA-256 digests, install `0755` release
    binaries + `TensorVmBundle`s, and seal the `0700` custody vault.
    """
    remote_unpack_dir = f"{remote_relay_dir.rstrip('/')}/unpacked"
    worker_lease.ssh_bash(
        f"rm -rf {_pkg.shlex.quote(remote_unpack_dir)} && "
        f"mkdir -p {_pkg.shlex.quote(remote_unpack_dir)} && "
        f"install -d -m 0700 {_pkg.shlex.quote(remote_custody_vault)}",
        timeout=60.0,
    )
    worker_lease.ssh_stream_tar_extract(
        artifact.local_tarball_path,
        remote_unpack_dir,
        timeout=timeout,
    )

    install_py = (
        "import hashlib, json, os, pathlib, shutil, subprocess\n"
        f"unpack_dir = pathlib.Path({remote_unpack_dir!r})\n"
        f"portia_dir = pathlib.Path({artifact.remote_portia_dir!r})\n"
        "def sha256_f(p):\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        while c := f.read(1048576): h.update(c)\n"
        "    return h.hexdigest()\n"
        "manifest = json.loads((unpack_dir / 'relay_manifest.json').read_text(encoding='utf-8'))\n"
        "for rel_p, exp_s in manifest['files_sha256'].items():\n"
        "    got_s = sha256_f(unpack_dir / rel_p)\n"
        "    if got_s != exp_s:\n"
        "        raise RuntimeError(f'Relay member SHA-256 mismatch on {rel_p}: {got_s} != {exp_s}')\n"
        "portia_dir.mkdir(parents=True, exist_ok=True)\n"
        "subprocess.run(['tar', '-xzf', str(unpack_dir / 'portia_src.tar.gz'), '-C', str(portia_dir)], check=True)\n"
        "rel_bin_dir = portia_dir / 'target' / 'release'\n"
        "rel_bin_dir.mkdir(parents=True, exist_ok=True)\n"
        "for bin_name in ('portia-cli', 'portia-lab'):\n"
        "    dst_b = rel_bin_dir / bin_name\n"
        "    shutil.copy2(unpack_dir / 'target' / 'release' / bin_name, dst_b)\n"
        "    os.chmod(dst_b, 0o755)\n"
        "vm_src = unpack_dir / 'tensor_vm_bundles'\n"
        "if vm_src.is_dir():\n"
        "    vm_dst = portia_dir / 'artifacts' / 'tensor_vm_bundles'\n"
        "    vm_dst.mkdir(parents=True, exist_ok=True)\n"
        "    for child in sorted(vm_src.iterdir()):\n"
        "        if child.is_dir():\n"
        "            target_c = vm_dst / child.name\n"
        "            if target_c.exists(): shutil.rmtree(target_c)\n"
        "            shutil.copytree(child, target_c)\n"
        "subprocess.run([str(rel_bin_dir / 'portia-lab'), '--help'], stdout=subprocess.DEVNULL, check=True)\n"
    )
    worker_lease.ssh_bash(f"set -euo pipefail\npython3 -c {_pkg.shlex.quote(install_py)}", timeout=timeout)


def fan_out_binary_relay_to_workers(
    worker_leases: Sequence[_pkg.ColabWorkerLease],
    artifact: BinaryRelayArtifact,
    *,
    skip_sessions: Sequence[str] = (),
    max_parallel_uploads: int | None = None,
    timeout: float | None = 300.0,
) -> list[str]:
    """Hydrate sibling `L4` worker node(s) concurrently from `artifact`, skipping warm builder Node 0."""
    skip_set = {s.strip() for s in skip_sessions if s.strip()}
    builder_sess = str(artifact.manifest.get("builder_session") or "").strip()
    if builder_sess:
        skip_set.add(builder_sess)

    targets = [w for w in worker_leases if w.session_name not in skip_set]
    if not targets:
        return []

    max_workers = max(1, min(len(targets), _pkg.MAX_CONCURRENT_COLAB_SESSIONS, max_parallel_uploads or len(targets)))
    hydrated: list[str] = []
    with _pkg.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_sess = {
            pool.submit(_pkg.hydrate_worker_from_binary_relay, w, artifact, timeout=timeout): w.session_name
            for w in targets
        }
        for fut in _pkg.as_completed(fut_to_sess):
            sess = fut_to_sess[fut]
            fut.result()
            hydrated.append(sess)
    hydrated.sort()
    return hydrated
