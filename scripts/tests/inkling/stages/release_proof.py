"""Run the CPU compiler/reload proof from a relocatable package with its checkout hidden.

Run in the project shell after building both binaries, e.g.
python -m tests.inkling.stages.release_proof --bin-dir "$CARGO_TARGET_DIR/debug" --out-dir "$proof_dir"
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from .proof_fixture import PAYLOAD, ROLE, capture_spec


def _run(argv, **kwargs):
    result = subprocess.run(list(map(str, argv)), capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise RuntimeError(f"{argv[0]} failed ({result.returncode}): {result.stderr}\n{result.stdout}")
    return result.stdout


def prove(bins: Path, root: Path):
    root.mkdir(parents=True, exist_ok=False)
    src = Path(__file__).resolve().parents[4]
    pkg = root / "package"
    cwd = root / "unrelated"
    cwd.mkdir()
    start = perf_counter()

    def package():
        _run([src / "scripts/package_portable_linux_bins.sh", "--src-dir", bins,
              "--out-dir", pkg, "--with-scripts"])
        _run(["sha256sum", "-c", "SHA256SUMS"], cwd=pkg)

    with ThreadPoolExecutor(max_workers=1) as pool:
        checked = pool.submit(package)
        from inkling_worker.self_test import save_miniature_inkling_checkpoint
        from worker_common.checkpoint import compute_installed_substrate_sha256

        ckpt = save_miniature_inkling_checkpoint(root / "checkpoint", release_proof=True)
        cap = root / "capture.json"
        cap.write_text(json.dumps(capture_spec(compute_installed_substrate_sha256(ckpt))))
        checked.result()
    return exercise(bins, root, preparation_seconds=perf_counter()-start)


def exercise(bins: Path, root: Path, *, preparation_seconds: float):
    src = Path(__file__).resolve().parents[4]
    pkg = root / "package"
    cwd = root / "unrelated"
    ckpt = root / "checkpoint"
    cap = root / "capture.json"
    py = Path(sys.executable).absolute()
    env = dict(os.environ, TMPDIR="/tmp", CUDA_VISIBLE_DEVICES="", PORTIA_DTYPE="float32", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONSAFEPATH="1", HF_HUB_OFFLINE="1",
               PORTIA_ALLOW_WIND_TUNNEL="1", PORTIA_PYTHON=str(py), PYTHONPATH=str(pkg / "scripts"))
    env.pop("PORTIA_SCRIPTS_DIR", None)
    env.pop("PORTIA_HOME", None)
    # The normal ELF interpreter installed under /lib64 on NixOS can be stub-ld.
    # Supply the actual compiler-selected glibc interpreter in the disposable mount namespace.
    loader = Path(_run(["patchelf", "--print-interpreter", bins / "portia-cli"]).strip())
    sandbox = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
               "--bind", root, root, "--tmpfs", "/tmp", "--tmpfs", src, "--chdir", cwd]
    if loader.resolve() != Path("/lib64/ld-linux-x86-64.so.2").resolve():
        sandbox.extend(["--tmpfs", "/lib64", "--ro-bind", loader, "/lib64/ld-linux-x86-64.so.2"])
    cli = pkg / "bin/portia-cli"
    env["PORTIA_CLI_BIN"] = str(cli)
    compile_args = [cli, "inkling", "compile", "--capture-json", cap,
                    "--compilation-mode", "wind-tunnel-rapid", "--stage-archive", root / "stages.json",
                    "--stage-observation-cache", root / "cache"]
    publication = root / "candidate.json"
    _run([*sandbox, "test", "!", "-e", src / "Cargo.toml"], env=env)
    t1 = perf_counter()
    geometry = root / "geometry.safetensors"
    _run([*sandbox, cli, "inkling", "extract-skeleton", "--checkpoint-dir", ckpt, "--out-safetensors", geometry], env=env)
    stdout = _run([*sandbox, *compile_args, "--checkpoint-dir", ckpt, "--out-json", publication], env=env)
    receipt = json.loads(stdout.strip().splitlines()[-1])
    t2 = perf_counter()
    assert receipt["model_loads"] == 1 and receipt["forward_requests"] > 1, receipt
    assert hashlib.sha256(publication.read_bytes()).hexdigest() == receipt["manifest_sha256"]
    candidate = json.loads(publication.read_bytes())
    assert not candidate["banks"].get("OrientTrunk")
    assert len(candidate["vocab_patches"]) == 15
    archive = json.loads((root / "stages.json").read_bytes())
    responses = [json.loads(r["response"]) for r in archive["forwards"].values()]
    assert len({r["worker_pid"] for r in responses}) == 1
    assert all(r["model_loads"] == 1 and r["max_weight_drift"] == 0.0 for r in responses)
    requests = [json.loads(r["request"]) for r in archive["forwards"].values()]
    assert any(ROLE in (r["predecessor_manifest"] or {}).get("banks", {}) and
               any(h["visit_step"] == 47 and h["spans"][-1]["bank"] == PAYLOAD for h in r["histories"])
               for r in requests)
    # A second compile from the verified archive cannot start a worker.
    explicit = dict(env, PORTIA_SCRIPTS_DIR=str(pkg / "scripts"), PORTIA_PYTHON="/no-online-python")
    refitted = root / "refitted.json"
    offline_sandbox = [*sandbox, "--tmpfs", ckpt, "--tmpfs", root / "cache"]
    _run([*offline_sandbox, "test", "!", "-e", ckpt / "config.json"], env=explicit)
    offline_args = [*compile_args, "--skeleton-safetensors", geometry, "--out-json"]
    trace = root / "offline-mmap.log"
    traced = [*offline_sandbox, "strace", "-yy", "-e", "trace=mmap", "-o", trace, *offline_args, refitted]
    offline = json.loads(_run(traced, env=explicit).strip().splitlines()[-1])
    mappings = [line for line in trace.read_text().splitlines()
                if f"<{geometry}>" in line and line.rsplit("=", 1)[-1].strip().startswith("0x")]
    assert len(mappings) == 1, mappings
    assert offline["skeleton_loads"] == 1 and offline["model_loads"] == 0
    assert offline["forward_requests"] == 0 and offline["reused_forwards"] == receipt["forward_requests"]
    assert refitted.read_bytes() == publication.read_bytes()
    bad = subprocess.run([*offline_sandbox, *offline_args, root / "bad.json"], capture_output=True, text=True,
                         env=dict(env, PORTIA_SCRIPTS_DIR=str(root / "bogus-scripts")))
    assert bad.returncode and "PORTIA_SCRIPTS_DIR" in bad.stderr and not (root / "bad.json").exists()
    helper = root / "reload_guard.py"
    shutil.copyfile(Path(__file__).with_name(helper.name), helper)
    reload_output = _run([*sandbox, py, helper, ckpt, publication, cap], env=env)
    replay = json.loads(reload_output.strip().splitlines()[-1])
    return dict(manifest_sha256=receipt["manifest_sha256"], model_loads=receipt["model_loads"],
                forward_requests=receipt["forward_requests"], vocab_rows=len(candidate["vocab_patches"]),
                max_weight_drift=max(r["max_weight_drift"] for r in responses),
                offline_model_loads=offline["model_loads"], offline_skeleton_loads=offline["skeleton_loads"],
                offline_skeleton_mappings=len(mappings),
                offline_reused_forwards=offline["reused_forwards"],
                fresh_reload=replay, preparation_seconds=preparation_seconds, compile_seconds=t2-t1,
                total_seconds=preparation_seconds+perf_counter()-t1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Fresh directory outside the source checkout")
    options = parser.parse_args()
    print(json.dumps(prove(options.bin_dir.resolve(), options.out_dir.resolve()), indent=2))
