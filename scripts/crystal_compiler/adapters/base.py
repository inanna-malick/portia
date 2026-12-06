"""Architecture-polymorphic `ArchAdapter` protocol (`qwen.py ⊥ inkling.py`) for `crystal_compiler`."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from ..optics import PlacementSpec, ResidencyGrade, StageBand
from ..tape import SiteCoord


@dataclass(frozen=True)
class ModelGeometry:
    """Static subspace, nonlinearity, & topology summary measured once from a loaded checkpoint."""

    model_id: str
    family: str
    d_model: int
    base_intermediate_size: int
    num_layers: int
    total_visits: int
    vocab_size: int
    compute_dtype: str
    rmsnorm_convention: str
    rms_norm_eps: float
    w_u: torch.Tensor
    final_norm_scale: torch.Tensor
    w_u_top_basis: torch.Tensor
    natural_vocab_limit: int | None = None
    gate_softcap: float | None = None
    up_softcap: float | None = None
    logit_softcap: float | None = None
    checkpoint_dir: Path | None = None
    layer_attention_kinds: tuple[str, ...] = ()
    head_dim: int | None = None
    num_attention_heads: int | None = None
    num_key_value_heads: int | None = None


@dataclass(frozen=True)
class CapturedCursorPoint:
    """Per-cursor activation bundle (`resid_pre`, `mlp_in`, `final_norm_out`, optional `coda_norm_input`, & `readout_cotangent`)."""

    resid_pre: torch.Tensor
    mlp_in: torch.Tensor
    coda_norm_input: torch.Tensor | None = None
    readout_cotangent: torch.Tensor | None = None
    final_norm_out: torch.Tensor | None = None


@dataclass(frozen=True)
class FittedSlotBlock:
    """Physical `SwiGLU` / `3D MoE` slot block supporting both Qwen widened rows and Inkling sidecars/alcoves."""

    leaf_name: str
    site: SiteCoord
    bank: str
    residency: ResidencyGrade
    slot_lo: int
    slot_hi: int
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    post_conv_calibrated: bool = False
    router_weights: torch.Tensor | None = None
    router_biases: torch.Tensor | None = None
    alcove_habitat: tuple[int, int] | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def num_slots(self) -> int:
        return int(self.slot_hi - self.slot_lo)


@dataclass(frozen=True)
class StaticWeightEdit:
    """Architecture-specific standalone `.safetensors` edit (`q_proj_gate`, `Ballast`, `QuietAlcove`, `Vocab`)."""

    kind: str
    site: SiteCoord | None
    payload: dict[str, Any]


@dataclass(frozen=True)
class CursorCaptureQuery:
    """Request to capture `CapturedCursorPoint` at `(seq_idx, token_pos, site)`."""

    seq_idx: int
    token_pos: int
    site: SiteCoord


def eval_swiglu_activation(
    gate_pre: torch.Tensor,
    up_pre: torch.Tensor,
    *,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """Evaluate standard `SiLU(g)*u` or Inkling `SoftcappedSwiGLU` `(cap_g * tanh(g / cap_g)) * sigmoid(g) * (cap_u * tanh(u / cap_u))`."""
    if gate_softcap is not None and gate_softcap > 0.0:
        g_act = (gate_softcap * torch.tanh(gate_pre / gate_softcap)) * torch.sigmoid(gate_pre)
    else:
        g_act = F.silu(gate_pre)
    if up_softcap is not None and up_softcap > 0.0:
        u_act = up_softcap * torch.tanh(up_pre / up_softcap)
    else:
        u_act = up_pre
    return g_act * u_act


MAX_WIDENED_SLOTS: int = 128


def allocate_non_overlapping_slots(
    blocks: Sequence[FittedSlotBlock],
    *,
    base_intermediate_size: int,
    max_widened_slots: int = MAX_WIDENED_SLOTS,
) -> tuple[list[FittedSlotBlock], int]:
    """Pack `STATIC_TRUNK` slots per physical layer ahead of `(bank, physical_layer)` dynamic lanes.

    Keying by `blk.site.layer` (`0..num_layers-1`) rather than `wire_key` guarantees `"17"` and `"17@2"`
    never collide across loop passes (`manifest.rs:668-678`), and returns `widened_slots == 0` when `blocks`
    is empty (supporting alcove/vocab-only Inkling manifests).
    """
    static_width_by_layer: dict[int, int] = defaultdict(int)
    placed: list[FittedSlotBlock] = []

    for blk in blocks:
        if blk.residency is ResidencyGrade.STATIC_TRUNK:
            cur = base_intermediate_size + static_width_by_layer[blk.site.layer]
            width = blk.num_slots
            placed.append(
                FittedSlotBlock(
                    leaf_name=blk.leaf_name,
                    site=blk.site,
                    bank=blk.bank,
                    residency=blk.residency,
                    slot_lo=cur,
                    slot_hi=cur + width,
                    w_gate=blk.w_gate,
                    w_up=blk.w_up,
                    w_down=blk.w_down,
                    post_conv_calibrated=blk.post_conv_calibrated,
                    router_weights=blk.router_weights,
                    router_biases=blk.router_biases,
                    alcove_habitat=blk.alcove_habitat,
                    metrics=blk.metrics,
                )
            )
            static_width_by_layer[blk.site.layer] += width

    max_static_width = max(static_width_by_layer.values(), default=0)
    dyn_base = base_intermediate_size + max_static_width
    dyn_by_bank_layer: dict[tuple[str, int], int] = defaultdict(int)

    for blk in blocks:
        if blk.residency is ResidencyGrade.DYNAMIC_CARTRIDGE:
            key = (blk.bank, blk.site.layer)
            cur = dyn_base + dyn_by_bank_layer[key]
            width = blk.num_slots
            placed.append(
                FittedSlotBlock(
                    leaf_name=blk.leaf_name,
                    site=blk.site,
                    bank=blk.bank,
                    residency=blk.residency,
                    slot_lo=cur,
                    slot_hi=cur + width,
                    w_gate=blk.w_gate,
                    w_up=blk.w_up,
                    w_down=blk.w_down,
                    post_conv_calibrated=blk.post_conv_calibrated,
                    router_weights=blk.router_weights,
                    router_biases=blk.router_biases,
                    alcove_habitat=blk.alcove_habitat,
                    metrics=blk.metrics,
                )
            )
            dyn_by_bank_layer[key] += width

    max_dyn_width = max(dyn_by_bank_layer.values(), default=0)
    widened_slots = (max_static_width + max_dyn_width) if blocks else 0
    if widened_slots > max_widened_slots:
        raise ValueError(f"Allocated widened_slots={widened_slots} exceeds MAX_WIDENED_SLOTS={max_widened_slots}")
    return placed, widened_slots


@runtime_checkable
class ArchAdapter(Protocol):
    """Star-DAG backend interface unifying Qwen (`DeltaNet + GQA`) and Inkling (`48-visit looped 3D MoE`)."""

    def family_name(self) -> str: ...

    def inspect_geometry(
        self,
        model: Any,
        tokenizer: Any,
        model_id: str,
        *,
        top_k_wu: int = 192,
        checkpoint_dir: Path | None = None,
    ) -> ModelGeometry: ...

    def candidate_sites(self, geom: ModelGeometry, band: StageBand) -> tuple[SiteCoord, ...]: ...

    def visit_step_index(self, geom: ModelGeometry, plc: PlacementSpec) -> int: ...

    def diode_targets(self, geom: ModelGeometry) -> tuple[float, float, float]:
        """Return `(g_pos_target, g_neg_target, max_guard_neg_gate)`."""
        ...

    def eval_gated_activation(
        self,
        geom: ModelGeometry,
        gate_pre: torch.Tensor,
        up_pre: torch.Tensor,
    ) -> torch.Tensor: ...

    def forbidden_write_basis(
        self,
        geom: ModelGeometry,
        site: SiteCoord,
        x_pos: torch.Tensor | None = None,
        *,
        residency: ResidencyGrade = ResidencyGrade.DYNAMIC_CARTRIDGE,
    ) -> torch.Tensor: ...

    def capture_site_activations(
        self,
        model: Any,
        geom: ModelGeometry,
        sequences: Sequence[tuple[int, ...]],
        sequence_banks: Sequence[tuple[tuple[str, int], ...]],
        queries: Sequence[CursorCaptureQuery],
        mounted_blocks: Sequence[FittedSlotBlock] = (),
        *,
        batch_size: int = 16,
    ) -> dict[tuple[int, int, str], CapturedCursorPoint]: ...

    def readout_direction(
        self,
        geom: ModelGeometry,
        pos_token_ids: Sequence[int],
        neg_token_ids: Sequence[int],
        *,
        coda_states: torch.Tensor | None = None,
        cursor_points: Sequence[CapturedCursorPoint] | None = None,
        per_row_contrasts: Sequence[tuple[int, tuple[int, ...]]] | None = None,
    ) -> torch.Tensor: ...

    def quantize_slot_block(self, block: FittedSlotBlock, geom: ModelGeometry) -> FittedSlotBlock: ...

    def validate_manifest(self, manifest: dict[str, Any], geom: ModelGeometry, *, base_m: int) -> None: ...

    def export_static_checkpoint(
        self,
        src_checkpoint_dir: Path,
        dst_checkpoint_dir: Path,
        geom: ModelGeometry,
        static_blocks: Sequence[FittedSlotBlock],
        static_edits: Sequence[StaticWeightEdit] = (),
    ) -> dict[str, Any]: ...
