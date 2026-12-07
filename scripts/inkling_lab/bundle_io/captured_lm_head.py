"""Validation and sorted unique union-merge for `d1_captured_lm_head_{token_ids,rows}` in `D1` bundles."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


def normalize_captured_lm_head_pair(
    captured_lm_head_token_ids: Sequence[int] | torch.Tensor | None,
    captured_lm_head_rows: torch.Tensor | None,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Validate and sort/deduplicate optional `(d1_captured_lm_head_token_ids, d1_captured_lm_head_rows)`."""
    if captured_lm_head_token_ids is None and captured_lm_head_rows is None:
        return None
    if captured_lm_head_token_ids is None or captured_lm_head_rows is None:
        raise ValueError("captured_lm_head_token_ids and captured_lm_head_rows must be provided together")
    ids_t = (
        captured_lm_head_token_ids.detach().cpu().to(torch.int32).contiguous()
        if isinstance(captured_lm_head_token_ids, torch.Tensor)
        else torch.tensor([int(t) for t in captured_lm_head_token_ids], dtype=torch.int32)
    )
    rows_t = captured_lm_head_rows.detach().cpu().to(torch.bfloat16).contiguous()
    if ids_t.ndim != 1 or rows_t.ndim != 2 or tuple(int(x) for x in rows_t.shape) != (int(ids_t.numel()), hidden_size):
        raise ValueError(
            f"captured_lm_head shapes ids={tuple(ids_t.shape)} rows={tuple(rows_t.shape)} incompatible with hidden_size={hidden_size}"
        )
    if int(ids_t.numel()) == 0:
        return None
    if not torch.isfinite(rows_t.float()).all():
        raise ValueError("captured_lm_head_rows must contain strictly finite values")
    by_tid: dict[int, torch.Tensor] = {}
    for idx_i, raw_tid in enumerate(ids_t.tolist()):
        tid = int(raw_tid)
        if tid < 0:
            raise ValueError(f"Negative token_id {tid} in captured_lm_head_token_ids")
        by_tid[tid] = rows_t[idx_i]
    sorted_tids = sorted(by_tid.keys())
    return (
        torch.tensor(sorted_tids, dtype=torch.int32).contiguous(),
        torch.stack([by_tid[t] for t in sorted_tids], dim=0).contiguous(),
    )


def merge_slab_captured_lm_head(
    prior_tensors: Mapping[str, torch.Tensor],
    next_tensors: Mapping[str, torch.Tensor],
    out_tensors: dict[str, torch.Tensor],
    hidden_size: int,
) -> None:
    """Union-merge `d1_captured_lm_head_{token_ids,rows}` across `append_states_safetensors` slabs."""
    if ("d1_captured_lm_head_token_ids" in prior_tensors) != ("d1_captured_lm_head_rows" in prior_tensors):
        raise ValueError("Prior slab must pair d1_captured_lm_head_token_ids and d1_captured_lm_head_rows")
    if ("d1_captured_lm_head_token_ids" in next_tensors) != ("d1_captured_lm_head_rows" in next_tensors):
        raise ValueError("Incoming slab must pair d1_captured_lm_head_token_ids and d1_captured_lm_head_rows")
    if "d1_captured_lm_head_token_ids" not in prior_tensors and "d1_captured_lm_head_token_ids" not in next_tensors:
        return
    merged_cap: dict[int, torch.Tensor] = {}
    for slab_t in (prior_tensors, next_tensors):
        if "d1_captured_lm_head_token_ids" not in slab_t:
            continue
        c_ids = slab_t["d1_captured_lm_head_token_ids"].to(torch.int32)
        c_rows = slab_t["d1_captured_lm_head_rows"].to(torch.bfloat16)
        if c_ids.ndim != 1 or c_rows.ndim != 2 or tuple(int(x) for x in c_rows.shape) != (int(c_ids.numel()), hidden_size):
            raise ValueError("Invalid d1_captured_lm_head tensor shapes during append")
        for c_i, raw_tid in enumerate(c_ids.tolist()):
            if int(raw_tid) < 0:
                raise ValueError(f"Negative token_id {raw_tid} in d1_captured_lm_head_token_ids")
            merged_cap[int(raw_tid)] = c_rows[c_i]
    if merged_cap:
        s_tids = sorted(merged_cap.keys())
        out_tensors["d1_captured_lm_head_token_ids"] = torch.tensor(s_tids, dtype=torch.int32).contiguous()
        out_tensors["d1_captured_lm_head_rows"] = torch.stack([merged_cap[t] for t in s_tids], dim=0).contiguous()
