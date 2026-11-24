"""Canonical `CartridgeBank` and `LoopSiteCoord` (`"22"` / `"17@2"`) wire parsers (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

MAX_WIRE_LAYER_INDEX: int = 1024
MAX_WIRE_VISIT_INDEX: int = 64
INKLING_2_MINI_TOTAL_VISITS: int = 48
INKLING_2_MINI_HIDDEN_SIZE: int = 2304
INKLING_2_MINI_GLOBAL_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)

BASE_BANK: str = "Base"
ORIENT_TRUNK_BANK: str = "OrientTrunk"


class AnchorKind(StrEnum):
    """Canonical `5` biological `ExoAnchorKind` discriminants (`ADR-03`, `D1`, `D2`)."""

    TURN_OPEN_THINK = "turn_open_think"
    COT_MID_REALIZATION = "cot_mid_realization"
    COT_END_HANDOFF = "cot_end_handoff"
    CODE_FENCE_HINGE = "code_fence_hinge"
    POST_PROBE_DIGEST = "post_probe_digest"


class SpliceRegime(StrEnum):
    """Canonical `ExoSpliceRegime` wire discriminants (`ADR-08`)."""

    TIP_OF_PHASE_EXACT = "tip_of_phase_exact"
    INTERIOR_COLLARED_SPLICE = "interior_collared_splice"


_SIMPLE_BANKS: dict[str, str] = {BASE_BANK: BASE_BANK, ORIENT_TRUNK_BANK: ORIENT_TRUNK_BANK}
_CANONICAL_MODES: tuple[str, ...] = ("PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN")
_PREFILL_BANKS: dict[str, str] = {
    "Schema": "Prefill:Schema",
    "User": "Prefill:User",
    "ToolObs": "Prefill:ToolObs",
}
_EXO_ROLE_STANCES: dict[str, str] = {
    "coordinator": "ExoRole:coordinator",
    "spec_tester": "ExoRole:spec_tester",
    "spectester": "ExoRole:spec_tester",
    "implementer": "ExoRole:implementer",
    "reviewer": "ExoRole:reviewer",
}
EXO_13_CHANNELS: frozenset[str] = frozenset(
    {
        "fork",
        "bash",
        "rewind",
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
    return f"{prefix}:{ch}" if ch in EXO_13_CHANNELS else None


def _canonicalize_exo_role(raw_role: str) -> str | None:
    return _EXO_ROLE_STANCES.get(raw_role.strip().lower())


def canonical_manifest_bank(name: str) -> str:
    """Match Rust `CartridgeBank::from_wire_key` strictly on canonical serialized dynamic bank names."""
    text = name.strip()
    if text in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[text]
    for prefix in ("ModePayload", "ModePlan"):
        if (
            text.startswith(f"{prefix}:")
            and (res := _canonicalize_mode_token(text.split(":", 1)[1], prefix)) is not None
        ):
            return res
    for prefix in ("ExoPayload", "ExoPlan"):
        if (
            text.startswith(f"{prefix}:")
            and (res := _canonicalize_exo_channel(text.split(":", 1)[1], prefix)) is not None
        ):
            return res
    if ":" in text:
        pfx, rest = text.split(":", 1)
        if pfx.strip().lower() in ("exorole", "exo_role", "role") and (
            role := _canonicalize_exo_role(rest)
        ) is not None:
            return role
    if text.startswith("Prefill:") and (seg := text.split(":", 1)[1].strip()) in _PREFILL_BANKS:
        return _PREFILL_BANKS[seg]
    raise ValueError(f"Unsupported cartridge bank {name!r}")


def normalize_bank_key(bank: Any) -> str:
    """Normalize canonical colon strings or legacy externally-tagged enum objects into `CartridgeBank::wire_key`."""
    if isinstance(bank, dict):
        for key_name, prefix in (
            ("ModePayload", "ModePayload"),
            ("mode_payload", "ModePayload"),
            ("ModePlan", "ModePlan"),
            ("mode_plan", "ModePlan"),
        ):
            if key_name in bank:
                raw_mode = str(bank[key_name])
                return _canonicalize_mode_token(raw_mode, prefix) or f"{prefix}:{raw_mode.strip().capitalize()}"
        for key_name, prefix in (
            ("ExoPayload", "ExoPayload"),
            ("exo_payload", "ExoPayload"),
            ("ExoPlan", "ExoPlan"),
            ("exo_plan", "ExoPlan"),
        ):
            if key_name in bank:
                raw_ch = str(bank[key_name])
                return _canonicalize_exo_channel(raw_ch, prefix) or f"{prefix}:{raw_ch.strip().lower()}"
        for key_name in ("ExoRole", "exo_role", "RoleStance", "role_stance"):
            if key_name in bank:
                raw_role = str(bank[key_name]).strip()
                return _canonicalize_exo_role(raw_role) or f"ExoRole:{raw_role.lower()}"
        for key_name in ("PrefillSegment", "prefill_segment"):
            if key_name in bank:
                return _PREFILL_BANKS.get(seg := str(bank[key_name]).strip(), f"Prefill:{seg}")
    s = str(bank).strip()
    if s in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[s]
    if s.startswith("ModePlan:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePlan") or s
    if s.startswith("ModePayload:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePayload") or s
    if ":" in s:
        pfx, rest = s.split(":", 1)
        pfx_low = pfx.strip().lower()
        if pfx_low == "exoplan":
            return _canonicalize_exo_channel(rest, "ExoPlan") or s
        if pfx_low == "exopayload":
            return _canonicalize_exo_channel(rest, "ExoPayload") or s
        if pfx_low in ("exorole", "exo_role", "role"):
            return _canonicalize_exo_role(rest) or s
    if s.startswith("Prefill:"):
        return _PREFILL_BANKS.get(s.split(":", 1)[1].strip(), s)
    return _canonicalize_mode_token(s, "ModePayload") or s


def resolve_fallback_bank_key(bank: Any, available_banks: Any) -> str:
    """Resolve `bank` to itself when mounted in `available_banks`; otherwise fall back strictly to `BASE_BANK`."""
    bank_key = normalize_bank_key(bank)
    return bank_key if bank_key != BASE_BANK and bank_key in available_banks else BASE_BANK


@dataclass(frozen=True, slots=True)
class LoopSiteKey:
    """Typed `(layer, visit)` coordinate mirroring `portia_core::coords::LoopSiteCoord` (`ADR-03`)."""

    layer: int
    visit: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or not 0 <= self.layer < MAX_WIRE_LAYER_INDEX:
            raise ValueError(f"Invalid layer index {self.layer!r}")
        if isinstance(self.visit, bool) or not isinstance(self.visit, int) or not 0 <= self.visit < MAX_WIRE_VISIT_INDEX:
            raise ValueError(f"Invalid visit index {self.visit!r}")

    def to_canonical_wire_key(self) -> str:
        if self.visit == 0:
            return str(self.layer)
        return f"{self.layer}@{self.visit}"


@dataclass(frozen=True, slots=True)
class RecurrentLoopTopology:
    """Prelude + middle-loop + coda transformer visit topology (`ADR-03`, `ADR-10`)."""

    prelude_layers: int = 6
    loop_layers: int = 12
    loop_passes: int = 3
    coda_layers: int = 6

    @classmethod
    def from_text_config(cls, text_cfg: Any) -> RecurrentLoopTopology:
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 24))
        loop_start = int(getattr(text_cfg, "loop_layer_index_start", 6))
        loop_end = int(getattr(text_cfg, "loop_layer_index_end", 18))
        loop_passes = int(getattr(text_cfg, "loop_num_passes", 3))
        return cls(
            prelude_layers=loop_start,
            loop_layers=loop_end - loop_start,
            loop_passes=loop_passes,
            coda_layers=n_layers - loop_end,
        )

    @property
    def total_physical_layers(self) -> int:
        return self.prelude_layers + self.loop_layers + self.coda_layers

    @property
    def total_visit_steps(self) -> int:
        return self.prelude_layers + (self.loop_layers * self.loop_passes) + self.coda_layers


INKLING_2_MINI_3PASS = RecurrentLoopTopology(6, 12, 3, 6)


def _parse_canonical_decimal(raw_part: str, whole_key: str) -> int:
    if not raw_part or not raw_part.isascii() or not raw_part.isdigit():
        raise ValueError(f"Non-canonical coordinate key {whole_key!r}")
    if len(raw_part) > 1 and raw_part.startswith("0"):
        raise ValueError(f"Non-canonical leading-zero coordinate key {whole_key!r}")
    return int(raw_part)


def parse_canonical_site_key(
    raw_key: str,
    topology: RecurrentLoopTopology | None = None,
) -> LoopSiteKey:
    """Parse `"22"` -> `(22, 0)` or `"17@2"` -> `(17, 2)`, rejecting `"17@0"` fail-closed (`ADR-03`)."""
    if not isinstance(raw_key, str) or not raw_key:
        raise ValueError(f"Empty or non-string coordinate key {raw_key!r}")
    if "@" in raw_key:
        layer_str, visit_str = raw_key.split("@", 1)
        if "@" in visit_str:
            raise ValueError(f"Multiple '@' separators in coordinate key {raw_key!r}")
        layer_idx = _parse_canonical_decimal(layer_str, raw_key)
        visit_idx = _parse_canonical_decimal(visit_str, raw_key)
        if layer_idx >= MAX_WIRE_LAYER_INDEX:
            raise ValueError(f"Layer index {layer_idx} out of range (< {MAX_WIRE_LAYER_INDEX})")
        if visit_idx == 0:
            raise ValueError(f"Redundant @0 visit suffix in {raw_key!r}; serialize visit 0 as {layer_idx!r}")
        if visit_idx >= MAX_WIRE_VISIT_INDEX:
            raise ValueError(f"Visit index {visit_idx} out of range (< {MAX_WIRE_VISIT_INDEX})")
        site = LoopSiteKey(layer=layer_idx, visit=visit_idx)
    else:
        layer_idx = _parse_canonical_decimal(raw_key, raw_key)
        if layer_idx >= MAX_WIRE_LAYER_INDEX:
            raise ValueError(f"Layer index {layer_idx} out of range (< {MAX_WIRE_LAYER_INDEX})")
        site = LoopSiteKey(layer=layer_idx, visit=0)
    if topology is not None:
        coord_to_visit_step(site, topology)
    return site


def coord_to_visit_step(
    coord: LoopSiteKey | str,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> int:
    """Map `LoopSiteKey(layer, visit)` onto `0..47` under `INKLING_2_MINI_3PASS` (`ADR-03`)."""
    site = parse_canonical_site_key(coord) if isinstance(coord, str) else coord
    l, v = site.layer, site.visit
    loop_end = topology.prelude_layers + topology.loop_layers
    total_layers = loop_end + topology.coda_layers
    if not 0 <= l < total_layers:
        raise ValueError(f"Coordinate {site} layer out of topology range 0..{total_layers}")
    if l < topology.prelude_layers:
        if v != 0:
            raise ValueError(f"Prelude layer {l} only visits once (visit=0), got visit={v}")
        return l
    if l < loop_end:
        if not 0 <= v < topology.loop_passes:
            raise ValueError(f"Loop layer {l} visit={v} out of range 0..{topology.loop_passes}")
        return topology.prelude_layers + (v * topology.loop_layers) + (l - topology.prelude_layers)
    if v != 0:
        raise ValueError(f"Coda layer {l} only visits once (visit=0), got visit={v}")
    return topology.prelude_layers + (topology.loop_layers * topology.loop_passes) + (l - loop_end)


def visit_step_to_coord(
    visit_step: int,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> LoopSiteKey:
    """Map unrolled `visit_step` (`0..47`) onto `LoopSiteKey(layer, visit)` (`ADR-03`)."""
    if isinstance(visit_step, bool) or not isinstance(visit_step, int):
        raise ValueError(f"visit_step must be int, got {visit_step!r}")
    loop_span = topology.loop_layers * topology.loop_passes
    total = topology.prelude_layers + loop_span + topology.coda_layers
    if not 0 <= visit_step < total:
        raise ValueError(f"visit_step {visit_step} out of range 0..{total}")
    if visit_step < topology.prelude_layers:
        return LoopSiteKey(layer=visit_step, visit=0)
    after_prelude = visit_step - topology.prelude_layers
    if after_prelude < loop_span and topology.loop_layers > 0:
        return LoopSiteKey(
            layer=topology.prelude_layers + (after_prelude % topology.loop_layers),
            visit=after_prelude // topology.loop_layers,
        )
    coda_offset = after_prelude - loop_span
    return LoopSiteKey(layer=topology.prelude_layers + topology.loop_layers + coda_offset, visit=0)


def visit_to_cache_idx(
    visit_step: int,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
) -> int:
    """Map unrolled `visit_step` (`0..47`) onto HF `DynamicCache.layers` index (`ADR-08`, `ADR-10`)."""
    if isinstance(visit_step, bool) or not isinstance(visit_step, int):
        raise ValueError(f"visit_step must be int, got {visit_step!r}")
    loop_span = topology.loop_layers * topology.loop_passes
    total = topology.prelude_layers + loop_span + topology.coda_layers
    if not 0 <= visit_step < total:
        raise ValueError(f"visit_step {visit_step} out of range 0..{total}")
    pass0_end = topology.prelude_layers + topology.loop_layers
    loop_steps_end = topology.prelude_layers + loop_span
    n_layers = topology.total_physical_layers
    if visit_step < pass0_end:
        return visit_step
    if visit_step >= loop_steps_end:
        return pass0_end + (visit_step - loop_steps_end)
    return n_layers + (visit_step - pass0_end)
