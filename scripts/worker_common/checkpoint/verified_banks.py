"""Bind a phase-switched overlay to the local installed checkpoint through Rust inspection."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from worker_common.banks import requires_placement_evidence

from .cli_binary import resolve_portia_cli_binary


@dataclass(frozen=True, slots=True)
class VerifiedBankRelease:
    manifest: dict
    steered: frozenset[str]
    passthrough: frozenset[str]
    replay_sha256: str

    def resolve(self, requested, available):
        if requested in self.passthrough:
            return "Base"
        if requested in self.steered and requested in available:
            return requested
        raise ValueError(f"Missing or unreachable released bank {requested!r}")


def inspect_bank_release(raw, checkpoint, path, manifest_sha, *, inkling=False, allow_mismatch=False, compute_dtype=None):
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
    if mode != "release_sealed" and not (rapid and os.environ.get("PORTIA_ALLOW_WIND_TUNNEL") == "1"):
        raise ValueError("Wind-tunnel mounting requires an explicit diagnostic worker")
    if str(compute_dtype).removeprefix("torch.") != release.get("compute_dtype"):
        raise ValueError("Released coefficients require the recorded compute dtype")
    protocols = {"inkling_exo"} if inkling else {"qwen_post_think_direct", "qwen_pre_think_with_plan"}
    if release.get("protocol") not in protocols:
        raise ValueError("Dynamic bank release uses another worker protocol")
    if not checkpoint or not Path(checkpoint).is_dir() or path is None:
        raise ValueError("Dynamic bank release requires an installed checkpoint and original manifest file")
    if allow_mismatch:
        raise ValueError("A dynamic bank release requires exact installed checkpoint identity")
    opened = Path(path).read_bytes()
    if hashlib.sha256(opened).hexdigest() != manifest_sha or json.loads(opened) != raw:
        raise ValueError("In-memory bank coefficients differ from opened manifest")
    args = [
        str(resolve_portia_cli_binary()), "fingerprint", "--model", str(checkpoint),
        "--cartridge", str(path), "--dtype", release["compute_dtype"],
    ]
    proof_sha = None
    if measured and not rapid:
        evidence = os.environ.get("PORTIA_PLACEMENT_EVIDENCE_PATH")
        proof_sha = os.environ.get("PORTIA_PLACEMENT_EVIDENCE_SHA256")
        if not evidence or not proof_sha:
            raise ValueError("Measured bank placement requires the operator-pinned physical confirmation")
        args.extend(("--placement-evidence", evidence, "--placement-evidence-sha256", proof_sha))
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if result.returncode:
        raise ValueError(f"Rust bank release verification failed: {result.stderr.strip()}")
    fingerprint = json.loads(result.stdout)
    replay = release.get("replay_sha256")
    if (not isinstance(replay, str) or len(replay) != 64 or fingerprint.get("bank_release_sha256") != replay
            or fingerprint["provenance"].get("cartridge_sha256") != manifest_sha):
        raise ValueError("Rust fingerprint differs from opened bank release")
    steered = frozenset(release["steered_banks"])
    if proof_sha is not None:
        proof = fingerprint.get("placement_custody") or {}
        mount = proof.get("mount") or {}
        if (proof.get("use") != "verified_placement" or proof.get("candidate_sha256") != manifest_sha
                or proof.get("confirmation_sha256") != proof_sha or mount.get("kind") != "dynamic_banks"
                or mount.get("replay_sha256") != replay or set(mount.get("banks", [])) != steered):
            raise ValueError("Physical confirmation differs from requested banks, substrate or candidate")
    return VerifiedBankRelease(raw, steered, frozenset(release["declared_base_passthrough_banks"]), replay)
