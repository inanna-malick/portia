"""Bounded test helpers for native compilation, Hugging Face reload and archived SQL controls."""

import hashlib
import json
import subprocess
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM
from worker_common.checkpoint.loading import _load_causal_lm_checked

ARMS = ("closed", "open", "background")
MODES = ("ABSTAIN", "ASK", "PROBE", "READ", "RESULT", "WRITE")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while data := f.read(8 << 20):
            h.update(data)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def model_at(path):
    return _load_causal_lm_checked(
        AutoModelForCausalLM,
        path,
        dtype=torch.float32,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()


def count_control(canonical, transfer):
    receipt = {}
    if canonical["world_id"] != transfer["world_id"]:
        raise ValueError("COUNT control world ID differs from its canonical pair")
    for key in ("closed_prefix", "open_prefix"):
        if canonical[key] == transfer[key]:
            raise ValueError("COUNT projection repeats the canonical wire")
    for name, a, b in (
        ("byte", transfer["closed_prefix"].encode(), transfer["open_prefix"].encode()),
        ("token", transfer["closed_token_ids"], transfer["open_token_ids"]),
    ):
        if len(a) != len(b):
            raise ValueError("COUNT control contains a wire length cue")
        diff = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        if len(diff) != 1:
            raise ValueError(
                "COUNT control must differ by one byte and one effective token"
            )
        pos = diff[0]
        if name == "byte" and {a[pos], b[pos]} != {ord("0"), ord("1")}:
            raise ValueError("COUNT result difference must be 0 versus 1")
        receipt[name] = {
            "position": pos,
            "closed": a[pos],
            "open": b[pos],
            "length": len(a),
        }
    return receipt


def native(cli, arguments, log):
    command = [str(cli), *(str(a) for a in arguments)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    log.write_text(result.stdout + "\n" + result.stderr)
    if result.returncode:
        raise RuntimeError(
            f"Rust {' '.join(command[1:2])} failed: {result.stderr[-2000:]}"
        )
    return json.loads(result.stdout)


def compile_slots(args, name, rules, norms, topology, sham=False):
    dest = args.out_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    spec_path = dest / "capture.json"
    hosts = sorted({r["layer_idx"] for r in rules})
    sidecar = dest / "geometry.safetensors"
    save_file(
        {f"geometry.norm_weight.{s}": norms[s][None].contiguous() for s in hosts},
        str(sidecar),
    )
    cfg = json.loads((args.checkpoint / "config.json").read_text())
    model_family = topology["compatibility"]["canonical_model_family"]
    spec = {
        "schema_version": "portia-circuit-plan-v2",
        "placement": {
            "placement_kind": "static_hf_safetensors",
            "static_mode": {"static_mode": "widened_mlp", "widened_slots": 4},
        },
        "topology": topology,
        "domain_spec": {
            "domain": "custom",
            "domain_name": "sql_public_wire_compiled_writer",
            "metadata": {},
        },
        "placement_study": "static_writer",
        "model_family": model_family,
        "checkpoint_revision": args.checkpoint.name,
        "base_intermediate_size": cfg.get("text_config", cfg)["intermediate_size"],
        "activations_safetensors": sidecar.name,
        "activations_safetensors_sha256": digest(sidecar),
        "slot_obligations": rules,
    }
    if sham:
        spec.update(emit_sham_c1_out=str(dest / "sham.json"), control_seed=20261201)
    write(spec_path, spec)
    manifest = dest / "manifest.json"
    receipt = native(
        args.portia_cli,
        ["compile", "--input-json", spec_path, "--out-json", manifest],
        dest / "compile.log",
    )
    if (
        receipt.get("bisimulation_holds") is not True
        or receipt.get("exact_bf16_zero_verified") is not True
    ):
        raise ValueError(f"native gate or bisimulation verification absent: {receipt}")
    return manifest


def export(args, manifest):
    path = manifest.parent / (manifest.stem + "_checkpoint")
    receipt_path = manifest.parent / (manifest.stem + "_export.json")
    if receipt_path.is_file():
        old = json.loads(receipt_path.read_text())
        if old["manifest_sha256"] != digest(manifest):
            raise ValueError(f"changed emitted physical manifest at {path}")
        if all(
            (path / file).is_file() and digest(path / file) == sha
            for file, sha in old["files"].items()
        ):
            return path
        raise ValueError(f"physical checkpoint differs from its export receipt: {path}")
    receipt = native(
        args.portia_cli,
        [
            "export-safetensors",
            "--checkpoint-dir",
            args.checkpoint,
            "--cartridge-json",
            manifest,
            "--out-dir",
            path,
            "--static-only",
            "--copy-unmodified-shards",
            "--placement-diagnostic",
        ],
        manifest.parent / (manifest.stem + "_export.log"),
    )
    files = [*path.glob("*.safetensors"), path / "config.json"]
    if len(files) < 2:
        raise ValueError(f"no physically exported safetensors in {path}")
    write(
        receipt_path,
        {
            "manifest_sha256": digest(manifest),
            "native_export": receipt,
            "files": {f.name: digest(f) for f in files},
        },
    )
    return path


def freeze(out, value):
    path = out / "selection.json"
    checksum = out / "selection.sha256"
    if checksum.exists():
        if (
            not path.is_file()
            or digest(path) != checksum.read_text().strip()
            or json.loads(path.read_text()) != value
        ):
            raise ValueError("attempt to alter a frozen fit selection")
        return
    write(path, value)
    temp = checksum.with_suffix(".tmp")
    temp.write_text(digest(path) + "\n")
    temp.replace(checksum)
