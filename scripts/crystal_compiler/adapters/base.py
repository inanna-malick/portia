"""Architecture-polymorphic `ArchAdapter` protocol (`arch_qwen.py ⊥ arch_inkling.py`) for `crystal_compiler`."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from ..optics import ResidencyGrade, StageBand
from ..tape import SiteCoord


@dataclass(frozen=True)
class ModelGeometry:
    """Static subspace & topology summary measured once from a loaded checkpoint."""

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


@dataclass(frozen=True)
class FittedSlotBlock:
    """Physical `SwiGLU` / `3D MoE` slot block produced by `solver.py` and consumed by `scanner.py` & `emit.py`."""

    leaf_name: str
    site: SiteCoord
    bank: str
    residency: ResidencyGrade
    slot_lo: int
    slot_hi: int
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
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
    """Request to capture `(resid_pre_mlp, pre_mlp_normed)` at `(seq_idx, token_pos, site)`."""

    seq_idx: int
    token_pos: int
    site: SiteCoord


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
    ) -> ModelGeometry: ...

    def candidate_sites(self, geom: ModelGeometry, band: StageBand) -> tuple[SiteCoord, ...]: ...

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
    ) -> dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]]: ...

    def readout_direction(
        self,
        geom: ModelGeometry,
        pos_token_ids: Sequence[int],
        neg_token_ids: Sequence[int],
    ) -> torch.Tensor: ...

    def quantize_slot_block(self, block: FittedSlotBlock, geom: ModelGeometry) -> FittedSlotBlock: ...

    def export_static_checkpoint(
        self,
        src_checkpoint_dir: Path,
        dst_checkpoint_dir: Path,
        geom: ModelGeometry,
        static_blocks: Sequence[FittedSlotBlock],
        static_edits: Sequence[StaticWeightEdit] = (),
    ) -> dict[str, Any]: ...
