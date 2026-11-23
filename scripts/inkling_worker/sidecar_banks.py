"""Post-`post_mlp_convolution` `VisitStepSidecarBank` (`0..47`) guaranteeing `0.0` `conv_states[3]` bleed (`ADR-10`)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from qwen_worker.cartridge import cartridge_family
from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    RecurrentLoopTopology,
    canonical_manifest_bank,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
)


@dataclass(frozen=True, slots=True)
class SoftcappedSwiGLUSidecar:
    """Additive `SoftcappedSwiGLU(gate_cap=4.0, up_cap=25.0)` slot bundle mounted at a single `visit_step`."""

    visit_step: int
    w_gate: Any
    w_up: Any
    w_down: Any
    gate_cap: float = 4.0
    up_cap: float = 25.0

    def apply(self, post_conv_hidden: Any, *, pre_mlp_input: Any | None = None) -> Any:
        import torch
        import torch.nn.functional as F

        src = pre_mlp_input if pre_mlp_input is not None else post_conv_hidden
        x = src.float()
        dev = x.device
        wg = self.w_gate if (self.w_gate.device == dev and self.w_gate.dtype == torch.float32) else self.w_gate.to(device=dev, dtype=torch.float32)
        wu = self.w_up if (self.w_up.device == dev and self.w_up.dtype == torch.float32) else self.w_up.to(device=dev, dtype=torch.float32)
        wd = self.w_down if (self.w_down.device == dev and self.w_down.dtype == torch.float32) else self.w_down.to(device=dev, dtype=torch.float32)
        gate = F.linear(x, wg)
        up = F.linear(x, wu)
        gated = (
            (torch.tanh(gate / self.gate_cap) * self.gate_cap)
            * torch.sigmoid(gate)
            * (torch.tanh(up / self.up_cap) * self.up_cap)
        )
        delta = F.linear(gated, wd)
        return (post_conv_hidden.float() + delta).to(dtype=post_conv_hidden.dtype)


class VisitStepSidecarBank:
    """`48`-step sidecar table indexed by `bank_key -> visit_step (0..47) -> SoftcappedSwiGLUSidecar` (`ADR-10`)."""

    def __init__(
        self,
        *,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
    ) -> None:
        self.topology = topology
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self._by_bank: dict[str, dict[int, SoftcappedSwiGLUSidecar]] = {}
        self._permanent_static: dict[int, SoftcappedSwiGLUSidecar] = {}

    @property
    def available_banks(self) -> list[str]:
        return sorted(k for k in self._by_bank if k != "Base")

    @property
    def is_mounted(self) -> bool:
        return bool(self._by_bank or self._permanent_static)

    def resolve_bank_key(self, bank: Any) -> str:
        if bank is None:
            return "Base"
        key = normalize_bank_key(bank)
        if key == "Base" or not self.is_mounted:
            return "Base"
        if key in self._by_bank or key == "OrientTrunk" or key.startswith("ModePayload:"):
            return key
        return "Base"

    def has_active_sidecar(self, bank: Any) -> bool:
        if self._permanent_static:
            return True
        resolved = self.resolve_bank_key(bank)
        return resolved != "Base" and bool(self._by_bank.get(resolved))

    def mount_sidecar(self, bank_key: str, sidecar: SoftcappedSwiGLUSidecar) -> None:
        if not 0 <= sidecar.visit_step < self.topology.total_visit_steps:
            raise ValueError(
                f"visit_step {sidecar.visit_step} out of range 0..{self.topology.total_visit_steps}"
            )
        if bank_key == "__permanent_static__" or bank_key == "UnifiedStatic":
            self._permanent_static[sidecar.visit_step] = sidecar
            return
        canon = canonical_manifest_bank(bank_key)
        if canon == "Base":
            raise ValueError("Dynamic sidecar cannot be mounted directly onto 'Base'; use permanent_static")
        self._by_bank.setdefault(canon, {})[sidecar.visit_step] = sidecar

    def to_device(self, device: Any) -> None:
        import torch

        def _move(sc: SoftcappedSwiGLUSidecar) -> SoftcappedSwiGLUSidecar:
            return SoftcappedSwiGLUSidecar(
                visit_step=sc.visit_step,
                w_gate=sc.w_gate.to(device=device, dtype=torch.float32),
                w_up=sc.w_up.to(device=device, dtype=torch.float32),
                w_down=sc.w_down.to(device=device, dtype=torch.float32),
                gate_cap=sc.gate_cap,
                up_cap=sc.up_cap,
            )

        self._permanent_static = {vs: _move(sc) for vs, sc in self._permanent_static.items()}
        self._by_bank = {
            bk: {vs: _move(sc) for vs, sc in smap.items()} for bk, smap in self._by_bank.items()
        }

    @classmethod
    def from_cartridge_manifest(
        cls,
        raw: dict[str, Any],
        *,
        d_model: int,
        base_m: int | None = None,
        topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
        device: Any = "cpu",
    ) -> VisitStepSidecarBank:
        import torch

        cartridge_family(raw)
        capacity = raw.get("widened_slots")
        if not isinstance(capacity, int) or isinstance(capacity, bool) or not 1 <= capacity <= 128:
            raise ValueError(f"Invalid widened_slots {capacity!r}: expected 1..128")
        hdr = raw.get("header") if isinstance(raw.get("header"), dict) else {}
        manifest_base_m = raw.get("base_intermediate_size", hdr.get("base_intermediate_size", base_m))
        if not isinstance(manifest_base_m, int) or isinstance(manifest_base_m, bool) or manifest_base_m <= 0:
            raise ValueError(f"Invalid base_intermediate_size {manifest_base_m!r}")
        if base_m is not None and manifest_base_m != base_m and "base_intermediate_size" not in raw:
            manifest_base_m = base_m
        if any(k in hdr and hdr[k] != d_model for k in ("hidden_dim", "d_model")):
            raise ValueError("Cartridge hidden_dim / d_model does not match model")

        bank_map = raw.get("banks", {})
        permanent = raw.get("permanent_static", {})
        if not isinstance(bank_map, dict) or not isinstance(permanent, dict):
            raise ValueError("banks and permanent_static must be site maps")

        out = cls(topology=topology, gate_cap=gate_cap, up_cap=up_cap)
        seen_banks: set[str] = set()
        bank_items: list[tuple[str, Any]] = []
        for raw_bank_name, smap in bank_map.items():
            canon_bank = canonical_manifest_bank(raw_bank_name)
            if canon_bank == "Base":
                raise ValueError("Dynamic sidecar bank 'Base' is forbidden; use permanent_static")
            if canon_bank in seen_banks:
                raise ValueError(f"Duplicate canonical bank key {canon_bank!r}")
            seen_banks.add(canon_bank)
            bank_items.append((canon_bank, smap))
        bank_items.append(("__permanent_static__", permanent))

        occupied: dict[tuple[str, int], set[int]] = {}
        entry_count = 0
        for bank_name, sites in bank_items:
            if not isinstance(sites, dict):
                raise ValueError(f"Cartridge bank {bank_name!r} must map site keys to slot entries")
            seen_steps_in_bank: set[int] = set()
            for raw_site_key, raw_entries in sites.items():
                coord = parse_canonical_site_key(raw_site_key)
                v_step = coord_to_visit_step(coord, topology)
                if v_step in seen_steps_in_bank:
                    raise ValueError(f"Duplicate site key {raw_site_key!r} for visit_step {v_step}")
                seen_steps_in_bank.add(v_step)
                entries = raw_entries if isinstance(raw_entries, list) else [raw_entries]
                if not entries:
                    raise ValueError(f"Empty slot entry list at {bank_name!r} site {raw_site_key!r}")
                slots = occupied.setdefault((bank_name, v_step), set())
                wg_parts: list[Any] = []
                wu_parts: list[Any] = []
                wd_parts: list[Any] = []
                for entry in entries:
                    entry_count += 1
                    if not isinstance(entry, dict):
                        raise ValueError("Cartridge slot entries must be objects")
                    lo, hi = entry.get("slot_lo"), entry.get("slot_hi")
                    if (
                        any(not isinstance(x, int) or isinstance(x, bool) for x in (lo, hi))
                        or not manifest_base_m <= lo < hi <= manifest_base_m + capacity  # type: ignore[operator]
                    ):
                        raise ValueError("Cartridge slot outside declared widened bounds")
                    if slots.intersection(range(lo, hi)):  # type: ignore[arg-type]
                        raise ValueError(f"Overlapping slots in {bank_name!r} at site {raw_site_key!r}")
                    slots.update(range(lo, hi))  # type: ignore[arg-type]
                    width = int(hi - lo)  # type: ignore[operator]
                    for key, rows, cols in (("w_gate", width, d_model), ("w_up", width, d_model), ("w_down", d_model, width)):
                        vals = entry.get(key)
                        if (
                            not isinstance(vals, list)
                            or len(vals) != rows
                            or any(not isinstance(r, list) or len(r) != cols for r in vals)
                        ):
                            raise ValueError(f"Invalid dimensions for {key} at site {raw_site_key!r}")
                        if any(
                            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                            for r in vals
                            for v in r
                        ):
                            raise ValueError(f"Nonfinite or invalid weight in {key}")
                    wg_parts.append(torch.tensor(entry["w_gate"], dtype=torch.float32, device=device))
                    wu_parts.append(torch.tensor(entry["w_up"], dtype=torch.float32, device=device))
                    wd_parts.append(torch.tensor(entry["w_down"], dtype=torch.float32, device=device))

                sidecar = SoftcappedSwiGLUSidecar(
                    visit_step=v_step,
                    w_gate=torch.cat(wg_parts, dim=0),
                    w_up=torch.cat(wu_parts, dim=0),
                    w_down=torch.cat(wd_parts, dim=1),
                    gate_cap=gate_cap,
                    up_cap=up_cap,
                )
                out.mount_sidecar(bank_name, sidecar)

        if not entry_count:
            raise ValueError("Empty executable sidecar cartridge")
        for (b_name, v_step), s_set in occupied.items():
            if b_name != "__permanent_static__" and s_set.intersection(
                occupied.get(("__permanent_static__", v_step), set())
            ):
                raise ValueError(f"Permanent static and dynamic slots overlap at visit_step {v_step}")
        return out

    def apply_visit_step(
        self,
        bank_key: str,
        visit_step: int,
        post_conv_hidden: Any,
        *,
        pre_mlp_input: Any | None = None,
    ) -> Any:
        perm = self._permanent_static.get(visit_step)
        resolved = self.resolve_bank_key(bank_key)
        dyn = None if resolved == "Base" else self._by_bank.get(resolved, {}).get(visit_step)
        if perm is None and dyn is None:
            return post_conv_hidden
        out = post_conv_hidden
        if perm is not None:
            out = perm.apply(out, pre_mlp_input=pre_mlp_input)
        if dyn is not None:
            out = dyn.apply(out, pre_mlp_input=pre_mlp_input)
        return out
