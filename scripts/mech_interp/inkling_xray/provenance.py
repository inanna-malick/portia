"""Bind visit measurements to the manifest bytes used for their forward pass."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from mech_interp.branch_tree_xray.harvest import CartridgeReplayStatus, resolve_replay_cartridge


@dataclass(frozen=True)
class CaptureIdentity:
    path: str | None
    digest: str | None

    @classmethod
    def read(cls, metadata):
        digest = metadata.get("cartridge_sha256")
        path = metadata.get("cartridge_path")
        if digest is not None and digest != "none" and not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid recorded cartridge_sha256")
        if digest == "none" and path not in (None, "", "none"):
            raise ValueError("stock capture contains a cartridge path")
        return cls(path or None, digest)

    def bind(self, measured, relocation=None, counterfactual=None):
        # Historical D1 generations can have neither an original path nor a digest.
        original = self.path or (relocation if self.digest is None else None)
        manifest, replay = resolve_replay_cartridge(
            original, self.digest if self.digest != "none" else None, self.digest == "none",
            relocation, counterfactual,
        )
        analyzed = replay.analyzed_sha256 or "none"
        if (counterfactual is not None or self.digest is not None or measured.digest is not None) and measured.digest != analyzed:
            raise ValueError("measured sidecar cartridge_sha256 differs from the analyzed cartridge; capture under the selected weights")
        mode = {
            CartridgeReplayStatus.VERIFIED: "matched", CartridgeReplayStatus.STOCK: "matched",
            CartridgeReplayStatus.COUNTERFACTUAL: "counterfactual", CartridgeReplayStatus.LEGACY_UNVERIFIED: "legacy_unverified",
        }[replay.status]
        return manifest, {
            "source_cartridge_sha256": self.digest, "analyzed_cartridge_sha256": analyzed if measured.digest is not None else None,
            "comparison_mode": mode, "plot_header": replay.plot_header(),
        }


def manifest_identity(generation, anchor_ids=None):
    records = (generation.manifest or {}).get("capture_provenance", {}) if generation else {}
    keys = records if anchor_ids is None else [str(i) for i in anchor_ids]
    identities = [CaptureIdentity.read(records.get(k, {})) for k in keys]
    if not identities:
        return CaptureIdentity(None, None)
    if len({i.digest for i in identities}) != 1 or (identities[0].digest is None and len(set(identities)) != 1):
        raise ValueError("selected D1 anchors have different cartridge identities")
    return identities[0]


def verify_same_cursor(source, measured):
    prefix = source.metadata.get("prefix_token_ids_sha256")
    if not prefix or prefix != measured.metadata.get("prefix_token_ids_sha256") or (
        source.token_ids, source.visit_steps, source.model_id
    ) != (measured.token_ids, measured.visit_steps, measured.model_id):
        raise ValueError("counterfactual sidecar does not measure the recorded token prefix and visits")


def verify_flight_cursor(state, turn_id, measured):
    checkpoint = next((entry for entry in state.get("turn_checkpoints", ())
                       if entry["global_step"] == turn_id), None)
    if checkpoint is None or not checkpoint.get("prefix_token_ids_sha256"):
        raise ValueError("counterfactual flight replay requires a recorded turn prefix or --recorded-sidecar")
    if (checkpoint["prefix_token_ids_sha256"] != measured.metadata.get("prefix_token_ids_sha256")
            or tuple(checkpoint.get("emitted_tokens", ())) != measured.token_ids
            or measured.visit_steps != tuple(range(48))):
        raise ValueError("counterfactual capture differs from the recorded flight cursor")


def write_summary(directory, comparison):
    (Path(directory) / "inkling_xray_summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
