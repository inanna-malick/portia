"""Bind a phase-switched overlay to the local installed checkpoint through Rust inspection."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from worker_common.banks import (compute_mounted_qwen_banks_sha256, requires_placement_evidence, resolve_declared_bank,
                                 resolve_fallback_bank_key, validate_mlp_bundle_tensors)

from .cli_binary import resolve_portia_cli_binary


class ResidentFingerprintVerifier:
    """One local Rust verifier over its private parent-child stream."""

    def __init__(self):
        self._process = None
        self._command = None

    def fingerprint(self, binary, checkpoint, dtype, cartridge, proof):
        command = (str(binary), "fingerprint-worker", "--model", str(checkpoint), "--dtype", dtype)
        if self._command != command:
            self.close()
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            self._command = command
        process = self._process
        try:
            process.stdin.write(json.dumps({"cartridge": str(cartridge), "proof": proof}) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError("resident Rust fingerprint stream closed unexpectedly")
            reply = json.loads(line)
        except (OSError, ValueError, RuntimeError):
            self.close()
            raise
        if "Err" in reply:
            raise ValueError(f"Rust bank release verification failed: {reply['Err']}")
        return reply["Ok"]

    def close(self):
        process, self._process = self._process, None
        self._command = None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


@dataclass(frozen=True, slots=True)
class VerifiedBankRelease:
    manifest: dict
    steered: frozenset[str]
    passthrough: frozenset[str]
    replay_sha256: str
    recurrent_shutter_sha256: str | None

    def resolve(self, requested, available):
        return resolve_declared_bank(requested, available, self.steered, self.passthrough)


def recurrent_host(checkpoint, model_config=None):
    attrs = model_config if isinstance(model_config, dict) else getattr(model_config, "__dict__", {})
    loaded = attrs.get("portia_recurrent_host")
    expected = loaded
    if checkpoint and (Path(checkpoint) / "config.json").is_file():
        config = json.loads((Path(checkpoint) / "config.json").read_bytes())
        if "portia_recurrent_host" in config:
            expected = config["portia_recurrent_host"]
            if not isinstance(expected, dict):
                raise ValueError("Invalid installed recurrent host")
        elif loaded is not None:
            raise ValueError("Resident recurrent host differs from installed config")
    if expected is not None and (not isinstance(expected, dict) or
            not isinstance(expected.get("pin_executable_sha256"), str) or
            len(expected["pin_executable_sha256"]) != 64 or
            (model_config is not None and expected != loaded)):
        raise ValueError("Mismatched loaded recurrent host")
    return expected


def require_recurrent_release(raw, checkpoint, model_config=None):
    host = recurrent_host(checkpoint, model_config)
    release = (raw or {}).get("bank_release") or {}
    if not isinstance(release, dict) or not isinstance(release.get("installed_substrate", {}), dict):
        raise ValueError("Invalid bank release substrate")
    witnessed = (release.get("installed_substrate") or {}).get("recurrent_host")
    if host != witnessed or (host is not None) != (release.get("recurrent_shutters") is not None):
        raise ValueError("Resident recurrent host requires its verified phase shutter")
    return host


def inspect_bank_release(raw, checkpoint, path, manifest_sha, *, inkling=False, allow_mismatch=False, compute_dtype=None, verifier=None):
    return _inspect_bank_release(raw, checkpoint, path, manifest_sha, inkling=inkling, allow_mismatch=allow_mismatch,
                                 compute_dtype=compute_dtype, allow_rapid=os.environ.get("PORTIA_ALLOW_WIND_TUNNEL") == "1",
                                 verifier=verifier)


def inspect_recorded_qwen_banks(raw, checkpoint, path, manifest_sha, mounted_sha, compute_dtype, text_config):
    """Authenticate the source of historical tokens and return only its bank resolver."""
    release = _inspect_bank_release(raw, checkpoint, path, manifest_sha, inkling=False, allow_mismatch=False,
                                    compute_dtype=compute_dtype, allow_rapid=True)
    layer_types = text_config.get("layer_types")
    v_heads = text_config.get("linear_num_value_heads")
    v_heads_by_layer = (
        {idx: int(v_heads) for idx, kind in enumerate(layer_types) if kind == "linear_attention"}
        if isinstance(layer_types, list) and isinstance(v_heads, int)
        else None
    )
    validate_mlp_bundle_tensors(raw, d_model=text_config["hidden_size"], base_m=text_config["intermediate_size"],
                                num_layers=text_config["num_hidden_layers"], verified_release=release,
                                n_v_heads_by_layer=v_heads_by_layer)
    # Live Qwen stages a bank key when its validated MLP or recurrent-gate map contains at least one layer.
    available_mlp = {bank: layers for bank, layers in raw.get("banks", {}).items() if layers}
    available_gates = {bank: layers for bank, layers in (raw.get("recurrent_span_gates") or {}).items() if layers}
    available_keys = set(available_mlp) | set(available_gates)
    if release is None:
        import torch
        # The hello digest canonicalizes single entries and lists, casts through the actual
        # load dtype, and includes permanent rows even if every requested bank fell back to Base.
        observed = compute_mounted_qwen_banks_sha256(
            available_mlp, raw.get("permanent_static", {}),
            torch_mod=torch, compute_dtype=getattr(torch, compute_dtype),
            recurrent_span_gates=available_gates,
        )
    else:
        observed = release.replay_sha256
    if observed != mounted_sha:
        raise ValueError("Verified acquisition differs from the worker's measured mounted bank digest")
    return lambda requested: resolve_fallback_bank_key(requested, available_keys, release)


def _inspect_bank_release(raw, checkpoint, path, manifest_sha, *, inkling, allow_mismatch, compute_dtype, allow_rapid, verifier=None):
    host = require_recurrent_release(raw, checkpoint)
    if raw is None:
        return None
    release = raw.get("bank_release")
    compiled = raw.get("compilation")
    measured = requires_placement_evidence(raw)
    if release is None:
        if compiled is not None:
            raise ValueError("A fitted dynamic cartridge requires an exhaustive bank release")
        if measured:
            raise ValueError("Measured placement requires verification for a dynamically mounted cartridge")
        return None
    if not isinstance(release, dict) or not isinstance(compiled, dict):
        raise ValueError("Dynamic bank release requires a Rust compilation receipt")
    mode = compiled.get("mode")
    if release.get("mode") != mode:
        raise ValueError("Compilation mode differs from bank release")
    rapid = mode == "wind_tunnel_rapid"
    if mode != "release_sealed" and not (rapid and allow_rapid):
        raise ValueError("Wind-tunnel mounting requires an explicit diagnostic worker")
    if str(compute_dtype).removeprefix("torch.") != release.get("compute_dtype"):
        raise ValueError("Released coefficients require the recorded compute dtype")
    protocol = "inkling_exo" if inkling else "qwen_post_think_direct"
    if release.get("protocol") != protocol:
        raise ValueError("Dynamic bank release uses another worker protocol")
    if not checkpoint or not Path(checkpoint).is_dir() or path is None:
        raise ValueError("Dynamic bank release requires an installed checkpoint and original manifest file")
    if allow_mismatch:
        raise ValueError("A dynamic bank release requires exact installed checkpoint identity")
    opened = Path(path).read_bytes()
    if hashlib.sha256(opened).hexdigest() != manifest_sha or json.loads(opened) != raw:
        raise ValueError("In-memory bank coefficients differ from opened manifest")
    proof = None
    proof_sha = None
    if measured and not rapid:
        evidence = os.environ.get("PORTIA_PLACEMENT_EVIDENCE_PATH")
        proof_sha = os.environ.get("PORTIA_PLACEMENT_EVIDENCE_SHA256")
        if not evidence or not proof_sha:
            raise ValueError("Measured bank placement requires the operator-pinned physical confirmation")
        proof = (evidence, proof_sha)
    binary = resolve_portia_cli_binary()
    if verifier is not None:
        fingerprint = verifier.fingerprint(binary, checkpoint, release["compute_dtype"], path, proof)
    else:
        args = [str(binary), "fingerprint", "--model", str(checkpoint),
                "--cartridge", str(path), "--dtype", release["compute_dtype"]]
        if proof is not None:
            args.extend(("--placement-evidence", proof[0], "--placement-evidence-sha256", proof[1]))
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
        if result.returncode:
            raise ValueError(f"Rust bank release verification failed: {result.stderr.strip()}")
        fingerprint = json.loads(result.stdout)
    replay = release.get("replay_sha256")
    if (not isinstance(replay, str) or len(replay) != 64 or fingerprint.get("bank_release_sha256") != replay
            or fingerprint["provenance"].get("cartridge_sha256") != manifest_sha):
        raise ValueError("Rust fingerprint differs from opened bank release")
    steered = frozenset(release["steered_banks"])
    shutter_sha = fingerprint.get("recurrent_shutter_sha256")
    if host is not None:
        pinned = os.environ.get("PORTIA_RECURRENT_SHUTTER_SHA256")
        if not isinstance(shutter_sha, str) or len(shutter_sha) != 64 or (pinned and pinned != shutter_sha):
            raise ValueError("Released recurrent shutter differs from verified publication")
    elif shutter_sha is not None:
        raise ValueError("Fingerprint reported a shutter for an unmarked substrate")
    if proof_sha is not None:
        proof = fingerprint.get("placement_custody") or {}
        mount = proof.get("mount") or {}
        if (proof.get("use") != "verified_placement" or proof.get("candidate_sha256") != manifest_sha
                or proof.get("confirmation_sha256") != proof_sha or mount.get("kind") != "dynamic_banks"
                or mount.get("replay_sha256") != replay or set(mount.get("banks", [])) != steered):
            raise ValueError("Physical confirmation differs from requested banks, substrate or candidate")
    return VerifiedBankRelease(raw, steered, frozenset(release["declared_base_passthrough_banks"]), replay, shutter_sha)
