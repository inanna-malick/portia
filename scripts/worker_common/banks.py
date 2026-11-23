"""Canonical `CartridgeBank` and `LoopSiteCoord` (`"22"` / `"17@2"`) wire parsers (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

INKLING_2_MINI_TOTAL_VISITS: int = 48
INKLING_2_MINI_GLOBAL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)

_SIMPLE_BANKS: dict[str, str] = {"Base": "Base", "OrientTrunk": "OrientTrunk"}
_CANONICAL_MODES: tuple[str, ...] = ("PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN")
_PREFILL_BANKS: dict[str, str] = {
    "Schema": "Prefill:Schema",
    "User": "Prefill:User",
    "ToolObs": "Prefill:ToolObs",
}
_ROLE_BANKS: dict[str, str] = {
    "coordinator": "Role:Coordinator",
    "implementer": "Role:Implementer",
    "spectester": "Role:SpecTester",
    "spec_tester": "Role:SpecTester",
    "reviewer": "Role:Reviewer",
}
_EXO_CHANNELS: frozenset[str] = frozenset(
    {
        "fork",
        "bash",
        "rewind",
        "broadcast_peer",
        "msg_subagent",
        "msg_parent",
        "respond",
        "read",
        "rg",
        "edit",
        "commit",
        "escalate",
        "fold",
        "python",
    }
)


def _canonicalize_mode_token(raw_mode: str, prefix: str = "ModePayload") -> str | None:
    mode = raw_mode.strip().upper()
    return f"{prefix}:{mode.capitalize()}" if mode in _CANONICAL_MODES else None


def _canonicalize_exo_channel(raw_ch: str, prefix: str) -> str | None:
    ch = raw_ch.strip().lower()
    return f"{prefix}:{ch}" if ch in _EXO_CHANNELS else None


def canonical_manifest_bank(name: str) -> str:
    """Match Rust `CartridgeBank::from_wire_key` strictly on canonical serialized dynamic bank names."""
    text = name.strip()
    if text in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[text]
    for prefix in ("ModePayload", "ModePlan"):
        if text.startswith(f"{prefix}:") and (res := _canonicalize_mode_token(text.split(":", 1)[1], prefix)) is not None:
            return res
    for prefix in ("ExoPayload", "ExoPlan"):
        if text.startswith(f"{prefix}:") and (res := _canonicalize_exo_channel(text.split(":", 1)[1], prefix)) is not None:
            return res
    if text.startswith("Role:") and (role := _ROLE_BANKS.get(text.split(":", 1)[1].strip().lower())) is not None:
        return role
    if text.startswith("Prefill:") and (seg := text.split(":", 1)[1].strip()) in _PREFILL_BANKS:
        return _PREFILL_BANKS[seg]
    raise ValueError(f"Unsupported cartridge bank {name!r}")


def normalize_bank_key(bank: Any) -> str:
    """Normalize canonical colon strings or legacy externally-tagged enum objects into `CartridgeBank::wire_key`."""
    if isinstance(bank, dict):
        for prefix in ("ModePayload", "ModePlan"):
            if prefix in bank:
                raw_mode = str(bank[prefix])
                return _canonicalize_mode_token(raw_mode, prefix) or f"{prefix}:{raw_mode.strip().capitalize()}"
        for prefix in ("ExoPayload", "ExoPlan"):
            if prefix in bank:
                raw_ch = str(bank[prefix])
                return _canonicalize_exo_channel(raw_ch, prefix) or f"{prefix}:{raw_ch.strip().lower()}"
        if "RoleStance" in bank:
            raw_role = str(bank["RoleStance"]).strip()
            return _ROLE_BANKS.get(raw_role.lower(), f"Role:{raw_role}")
        if "PrefillSegment" in bank:
            return _PREFILL_BANKS.get(seg := str(bank["PrefillSegment"]).strip(), f"Prefill:{seg}")
    s = str(bank).strip()
    if s in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[s]
    if s.startswith("ModePlan:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePlan") or s
    if s.startswith("ModePayload:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePayload") or s
    if s.startswith("ExoPlan:"):
        return _canonicalize_exo_channel(s.split(":", 1)[1], "ExoPlan") or s
    if s.startswith("ExoPayload:"):
        return _canonicalize_exo_channel(s.split(":", 1)[1], "ExoPayload") or s
    if s.startswith("Role:"):
        raw_role = s.split(":", 1)[1].strip()
        return _ROLE_BANKS.get(raw_role.lower(), s)
    if s.startswith("Prefill:"):
        return _PREFILL_BANKS.get(s.split(":", 1)[1].strip(), s)
    return _canonicalize_mode_token(s, "ModePayload") or s


def resolve_fallback_bank_key(bank: Any, available_banks: Any) -> str:
    """Resolve `bank` to itself when mounted in `available_banks`; otherwise fall back strictly to `'Base'`."""
    bank_key = normalize_bank_key(bank)
    return bank_key if bank_key != "Base" and bank_key in available_banks else "Base"


@dataclass(frozen=True, slots=True)
class LoopSiteKey:
    """Typed `(layer, visit)` coordinate mirroring `portia_core::coords::LoopSiteCoord` (`ADR-03`)."""

    layer: int
    visit: int = 0

    def to_canonical_wire_key(self) -> str:
        if self.visit == 0:
            return str(self.layer)
        return f"{self.layer}@{self.visit}"


def parse_canonical_site_key(raw_key: str) -> LoopSiteKey:
    """Parse `"22"` -> `(22, 0)` or `"17@2"` -> `(17, 2)`, rejecting `"17@0"` fail-closed (`ADR-03`)."""
    raise NotImplementedError("@scaffold: Station 4")


def coord_to_visit_step(coord: LoopSiteKey) -> int:
    """Map `LoopSiteKey(layer, visit)` onto `0..47` under `INKLING_2_MINI_3PASS` (`ADR-03`)."""
    raise NotImplementedError("@scaffold: Station 4")


def visit_step_to_coord(visit_step: int) -> LoopSiteKey:
    """Map unrolled `visit_step` (`0..47`) onto `LoopSiteKey(layer, visit)` (`ADR-03`)."""
    raise NotImplementedError("@scaffold: Station 4")


def visit_to_cache_idx(visit_step: int) -> int:
    """Map unrolled `visit_step` (`0..47`) onto HF `DynamicCache.layers` index (`ADR-08`, `ADR-10`)."""
    raise NotImplementedError("@scaffold: Station 4")
