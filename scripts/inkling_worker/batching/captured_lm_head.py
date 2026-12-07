"""VRAM `lm_head` row harvest (`{emitted_token_id} ∪ top_5_coda_competitor_tids(v ∈ {17, 23, 29, 41, 47})`,
`U <= 64`), sorted unique `states.safetensors` union-merge, and turn anchor slab persistence (`D1`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def merge_captured_lm_head_into_extra(
    extra_tensors: dict[str, torch.Tensor],
    cap_tids: torch.Tensor | None,
    cap_rows: torch.Tensor | None,
    d_model: int,
) -> None:
    """Merge sorted unique `d1_captured_lm_head_token_ids: I32[U]` and `d1_captured_lm_head_rows: BF16[U, D]`."""
    if cap_tids is None and cap_rows is None:
        return
    if cap_tids is None or cap_rows is None:
        raise ValueError("captured_lm_head_token_ids and captured_lm_head_rows must be provided together")
    ids_cpu = cap_tids.detach().to(device="cpu", dtype=torch.int32).contiguous()
    rows_cpu = cap_rows.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    if ids_cpu.ndim != 1 or rows_cpu.ndim != 2 or tuple(rows_cpu.shape) != (int(ids_cpu.numel()), d_model):
        raise ValueError(
            f"Invalid captured lm_head shapes ids={tuple(ids_cpu.shape)} rows={tuple(rows_cpu.shape)} for d_model={d_model}"
        )
    if int(ids_cpu.numel()) == 0:
        return

    by_tid: dict[int, torch.Tensor] = {}
    old_ids = extra_tensors.get("d1_captured_lm_head_token_ids")
    old_rows = extra_tensors.get("d1_captured_lm_head_rows")
    if old_ids is not None and old_rows is not None and int(old_ids.numel()) > 0:
        old_ids_cpu = old_ids.detach().to(device="cpu", dtype=torch.int32)
        old_rows_cpu = old_rows.detach().to(device="cpu", dtype=torch.bfloat16)
        for idx_o, tid_o in enumerate(old_ids_cpu.tolist()):
            if int(tid_o) >= 0:
                by_tid[int(tid_o)] = old_rows_cpu[idx_o]
    for idx_n, tid_n in enumerate(ids_cpu.tolist()):
        if int(tid_n) < 0:
            raise ValueError(f"Negative token_id {tid_n} in captured_lm_head_token_ids")
        by_tid[int(tid_n)] = rows_cpu[idx_n]
    if not by_tid:
        return
    sorted_tids = sorted(by_tid.keys())
    extra_tensors["d1_captured_lm_head_token_ids"] = torch.tensor(sorted_tids, dtype=torch.int32).contiguous()
    extra_tensors["d1_captured_lm_head_rows"] = torch.stack([by_tid[t] for t in sorted_tids], dim=0).contiguous()


def harvest_d1_captured_lm_head_rows(
    engine: Any,
    sidecar_bank: Any,
    captured_by_kind: dict[str, Any],
    present_kinds: list[str],
    anchor_site_steps: list[int],
    *,
    max_tokens: int = 64,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Harvest sorted unique `{emitted_token_id} ∪ top_5_coda_competitor_tids(v ∈ {17, 23, 29, 41, 47})`
    (`U <= 64`) and their exact `BF16[U, d_model]` `lm_head` rows from resident VRAM."""
    from worker_common.inkling_loop_pass import unwrap_inkling_text_backbone

    if not present_kinds or max_tokens <= 0:
        return None, None
    eff_sb = sidecar_bank if sidecar_bank is not None else getattr(engine, "sidecar_bank", None)
    eff_model = (
        eff_sb.effective_model(engine.model)
        if eff_sb is not None and hasattr(eff_sb, "effective_model")
        else engine.model
    )
    backbone = unwrap_inkling_text_backbone(eff_model)
    tm = backbone.text_model
    cfg = backbone.text_config
    lm_w = backbone.lm_head.weight.detach()
    vocab_out = min(int(lm_w.shape[0]), int(getattr(cfg, "unpadded_vocab_size", lm_w.shape[0])))
    if vocab_out <= 0:
        return None, None

    cap_limit = min(int(max_tokens), vocab_out)
    chosen: set[int] = set()
    emitted_per_anc: list[int | None] = []
    for kind in present_kinds:
        em_raw = captured_by_kind[kind].emitted_token_id
        em_tid = int(em_raw) if (em_raw is not None and 0 <= int(em_raw) < vocab_out) else None
        emitted_per_anc.append(em_tid)
        if em_tid is not None and len(chosen) < cap_limit:
            chosen.add(em_tid)

    step_to_pos = {int(s): idx for idx, s in enumerate(anchor_site_steps)}
    probe_positions = [step_to_pos[v] for v in (47, 41, 29, 23, 17) if v in step_to_pos]
    if not probe_positions and anchor_site_steps:
        probe_positions = [len(anchor_site_steps) - 1]

    if probe_positions and len(chosen) < cap_limit:
        with torch.no_grad():
            dev = lm_w.device
            norm_dtype = tm.norm.weight.dtype
            h_probe = torch.stack(
                [captured_by_kind[k].resid_post_bf16[probe_positions] for k in present_kinds],
                dim=0,
            ).to(device=dev, dtype=norm_dtype)
            normed = tm.norm(h_probe)
            raw_logits = backbone.lm_head(normed)
            if eff_sb is not None and getattr(eff_sb, "has_unembed_overlay", False):
                raw_logits = eff_sb.apply_unembed_overlay(normed, raw_logits)
            k_top = min(6, vocab_out)
            top_ids_cpu = torch.topk(raw_logits[..., :vocab_out], k=k_top, dim=-1).indices.detach().cpu().tolist()

        n_anc = len(present_kinds)
        n_prb = len(probe_positions)
        comp_counts = [[0] * n_prb for _ in range(n_anc)]
        for rank_i in range(k_top):
            for p_i in range(n_prb):
                for a_i in range(n_anc):
                    if len(chosen) >= cap_limit:
                        break
                    if comp_counts[a_i][p_i] >= 5:
                        continue
                    cand_tid = int(top_ids_cpu[a_i][p_i][rank_i])
                    if cand_tid != emitted_per_anc[a_i]:
                        comp_counts[a_i][p_i] += 1
                    if 0 <= cand_tid < vocab_out:
                        chosen.add(cand_tid)

    if not chosen:
        return None, None

    sorted_tids = sorted(chosen)
    with torch.no_grad():
        idx_dev = torch.tensor(sorted_tids, dtype=torch.long, device=lm_w.device)
        rows_cpu = lm_w.index_select(0, idx_dev).detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        patch_ids = getattr(eff_sb, "_unembed_patch_ids", None) if eff_sb is not None else None
        patch_mat = getattr(eff_sb, "_unembed_patch_matrix", None) if eff_sb is not None else None
        if patch_ids is not None and patch_mat is not None:
            patch_lut = {int(pid): r_i for r_i, pid in enumerate(patch_ids.detach().cpu().tolist())}
            patch_mat_cpu = patch_mat.detach().to(device="cpu", dtype=torch.bfloat16)
            for out_i, tid in enumerate(sorted_tids):
                if tid in patch_lut:
                    rows_cpu[out_i] = patch_mat_cpu[patch_lut[tid]]

    return torch.tensor(sorted_tids, dtype=torch.int32).contiguous(), rows_cpu


def persist_turn_anchor_states_and_blob(
    *,
    engine: Any,
    sidecar_bank: Any,
    captured_by_kind: dict[str, Any],
    present_kinds: list[str],
    anchor_site_steps: list[int],
    states_out_path: Path | None,
    emit_states_blob: bool,
    blob_prefix: str,
    append_fn: Any,
    write_blob_fn: Any,
) -> tuple[int, str | None]:
    """Persist `mlp_in`, `resid_post`, and harvested `d1_captured_lm_head_{token_ids,rows}` for one turn/sibling."""
    z_rows = [captured_by_kind[k].mlp_in_bf16 for k in present_kinds]
    h_rows = [captured_by_kind[k].resid_post_bf16 for k in present_kinds]
    cap_lm_ids, cap_lm_rows = (
        harvest_d1_captured_lm_head_rows(engine, sidecar_bank, captured_by_kind, present_kinds, anchor_site_steps)
        if (states_out_path is not None or emit_states_blob)
        else (None, None)
    )
    if states_out_path is not None:
        base_aid = append_fn(
            states_out_path,
            z_rows,
            h_rows,
            anchor_site_steps,
            captured_lm_head_token_ids=cap_lm_ids,
            captured_lm_head_rows=cap_lm_rows,
        )
    else:
        base_aid = engine._allocate_ephemeral_anchor_ids(len(z_rows))

    states_blob_sha256: str | None = None
    if emit_states_blob:
        blob_store = getattr(engine, "blob_store", None)
        if blob_store is None:
            raise RuntimeError("emit_states_blob requires an active BlobStore on engine")
        tmp_st = blob_store.new_temp_path(prefix=blob_prefix, suffix=".safetensors")
        write_blob_fn(
            tmp_st,
            z_rows,
            h_rows,
            anchor_site_steps,
            captured_lm_head_token_ids=cap_lm_ids,
            captured_lm_head_rows=cap_lm_rows,
        )
        states_blob_sha256, _ = blob_store.commit_local_file(tmp_st)
    return int(base_aid), states_blob_sha256
