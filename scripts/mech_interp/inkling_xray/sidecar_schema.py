"""Typed schema validator and loader for `portia-inkling-visit48-v1` `.safetensors` sidecars
and direct `D1` `Parquet ⋈ states.safetensors` bundles (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"
D1_BUNDLE_SCHEMA_PREFIX: str = "portia-exo-bundle-"
D1_PAD_EXPERT_ID_U8: int = 255

REQUIRED_VISIT48_TENSOR_NAMES: tuple[str, ...] = (
    "hidden_48",
    "z_pre_mlp_48",
    "coda_top_logits",
    "coda_top_ids",
    "dla_attn_48",
    "dla_mlp_48",
    "atp_visit_48",
    "msg_gate_norms",
    "router_topk_idx",
    "router_tau8_48",
    "block_alpha",
    "l23_clause_attn",
)

OPTIONAL_VISIT48_TENSOR_NAMES: tuple[str, ...] = (
    "msg_gate_loop3",
    "msg_beta23",
    "outlier_rms_topk_coords",
    "outlier_rms_topk_traj",
    "sidecar_norm_48",
    "sidecar_atp_48",
    "unforced_token_mask",
)

_ANCHOR_KIND_SHORT_LABELS: dict[str, str] = {
    "turn_open_think": "open",
    "cot_mid_realization": "mid",
    "cot_end_handoff": "end",
    "code_fence_hinge": "code",
    "post_probe_digest": "post",
    "post_probe_turn": "post",
}

_CHANNEL_SYNTH_TOKEN_IDS: dict[str, int] = {
    "fork": 200_039,
    "bash": 200_040,
    "rewind": 200_041,
    "msg_subagent": 200_046,
    "msg_parent": 200_047,
    "respond": 200_048,
    "invoke_tool_json": 200_049,
    "read": 200_050,
    "rg": 200_051,
    "edit": 200_052,
    "commit": 200_053,
    "escalate": 200_055,
    "fold": 200_056,
    "python": 200_057,
    "content_text": 200_004,
}


@dataclass(frozen=True, slots=True)
class Visit48SidecarBundle:
    schema_version: str
    model_id: str
    token_ids: tuple[int, ...]
    token_pieces: tuple[str, ...]
    visit_steps: tuple[int, ...]
    tensors: dict[str, Any]
    coda_lens_mode: str = "block4_layers18_23_final_input"
    first_unforced_locus: int = -1
    metadata: dict[str, str] = field(default_factory=dict)


def _validate_visit48_bundle_shapes(
    tensors: dict[str, Any],
    *,
    token_ids: tuple[int, ...],
    token_pieces: tuple[str, ...],
    visit_steps: tuple[int, ...],
) -> None:
    missing = [name for name in REQUIRED_VISIT48_TENSOR_NAMES if name not in tensors]
    if missing:
        raise ValueError(f"Visit48 sidecar missing required tensors: {missing}")

    n_visits = len(visit_steps)
    n_toks = len(token_ids)
    if len(token_pieces) != n_toks:
        raise ValueError(f"token_pieces length ({len(token_pieces)}) != token_ids length ({n_toks})")
    if tuple(tensors["hidden_48"].shape[:2]) != (n_visits, n_toks):
        raise ValueError(
            f"hidden_48 shape {tuple(tensors['hidden_48'].shape)} inconsistent with ({n_visits}, {n_toks}, D)"
        )
    if tuple(tensors["z_pre_mlp_48"].shape) != tuple(tensors["hidden_48"].shape):
        raise ValueError("z_pre_mlp_48 shape must match hidden_48")
    for two_d in ("dla_attn_48", "dla_mlp_48", "atp_visit_48"):
        if tuple(tensors[two_d].shape) != (n_visits, n_toks):
            raise ValueError(f"{two_d} shape {tuple(tensors[two_d].shape)} != ({n_visits}, {n_toks})")
    if tuple(tensors["msg_gate_norms"].shape) != (n_visits, n_toks, 4):
        raise ValueError(
            f"msg_gate_norms shape {tuple(tensors['msg_gate_norms'].shape)} != ({n_visits}, {n_toks}, 4)"
        )
    if tuple(tensors["block_alpha"].shape) != (n_visits, n_toks, 5):
        raise ValueError(
            f"block_alpha shape {tuple(tensors['block_alpha'].shape)} != ({n_visits}, {n_toks}, 5)"
        )
    if tuple(tensors["l23_clause_attn"].shape[1:]) != (n_toks, n_toks + 1):
        raise ValueError(
            f"l23_clause_attn shape {tuple(tensors['l23_clause_attn'].shape)} must end with ({n_toks}, {n_toks + 1})"
        )

    if "msg_gate_loop3" in tensors and tuple(tensors["msg_gate_loop3"].shape[1:]) != (n_toks, 4):
        raise ValueError(
            f"msg_gate_loop3 shape {tuple(tensors['msg_gate_loop3'].shape)} must end with ({n_toks}, 4)"
        )
    if "msg_beta23" in tensors and tuple(tensors["msg_beta23"].shape) != (n_visits, n_toks, 4, 2):
        raise ValueError(
            f"msg_beta23 shape {tuple(tensors['msg_beta23'].shape)} != ({n_visits}, {n_toks}, 4, 2)"
        )
    if "outlier_rms_topk_traj" in tensors:
        k_out = int(tensors["outlier_rms_topk_traj"].shape[-1])
        if tuple(tensors["outlier_rms_topk_traj"].shape[:2]) != (n_visits, n_toks):
            raise ValueError("outlier_rms_topk_traj leading shape must match (n_visits, n_toks)")
        if "outlier_rms_topk_coords" in tensors and tuple(tensors["outlier_rms_topk_coords"].shape) != (k_out,):
            raise ValueError("outlier_rms_topk_coords length must match outlier_rms_topk_traj last dim")
    for opt_2d in ("sidecar_norm_48", "sidecar_atp_48"):
        if opt_2d in tensors and tuple(tensors[opt_2d].shape) != (n_visits, n_toks):
            raise ValueError(f"{opt_2d} shape {tuple(tensors[opt_2d].shape)} != ({n_visits}, {n_toks})")
    if "unforced_token_mask" in tensors and tuple(tensors["unforced_token_mask"].shape) != (n_toks,):
        raise ValueError(
            f"unforced_token_mask shape {tuple(tensors['unforced_token_mask'].shape)} != ({n_toks},)"
        )


def _slice_anchor_state_3d(
    sf: Any,
    key: str,
    sel_ids: list[int],
    n_visits: int,
) -> Any:
    """Load `[V, T, D]` `float32` slice from either `[N_anchors, V, D]` (`D1`) or `[V, N_anchors, D]`."""
    import torch

    full = sf.get_tensor(key)
    if full.ndim != 3:
        raise ValueError(f"Expected 3D state tensor for {key!r}, got {tuple(full.shape)}")
    idx = torch.tensor(sel_ids, dtype=torch.long)
    if int(full.shape[1]) == n_visits and int(full.shape[0]) >= max(sel_ids) + 1:
        # Canonical D1 shape: [N_anchors, n_sites, D] -> [n_sites, T, D]
        return full.index_select(0, idx).transpose(0, 1).float().contiguous()
    if int(full.shape[0]) == n_visits and int(full.shape[1]) >= max(sel_ids) + 1:
        return full.index_select(1, idx).float().contiguous()
    raise ValueError(
        f"Tensor {key!r} shape {tuple(full.shape)} incompatible with selected anchor_ids {sel_ids} and n_visits={n_visits}"
    )


def load_visit48_from_d1_bundle(
    bundle_dir: Path | str,
    *,
    anchor_ids: Sequence[int] | None = None,
    episode_id: str | None = None,
    turn_id: int | None = None,
    top_k_coda: int = 5,
) -> Visit48SidecarBundle:
    """Reconstruct a `Visit48SidecarBundle` directly from a `D1` `Parquet ⋈ states.safetensors` bundle."""
    import pyarrow.parquet as pq
    from safetensors import safe_open
    import torch
    import torch.nn.functional as F

    raw_path = Path(bundle_dir)
    root = raw_path.parent if raw_path.is_file() else raw_path
    anchors_path = root / "anchors.parquet"
    states_path = root / "states.safetensors"
    expert_path = root / "expert_fires.parquet"
    attn_path = root / "attn_spans.parquet"

    if not anchors_path.is_file():
        raise FileNotFoundError(f"D1 bundle missing anchors.parquet: {anchors_path}")
    if not states_path.is_file():
        raise FileNotFoundError(f"D1 bundle missing states.safetensors: {states_path}")

    anchors_tbl = pq.read_table(anchors_path)
    all_rows = anchors_tbl.to_pylist()
    if not all_rows:
        raise ValueError(f"anchors.parquet in {root} contains zero anchor rows")

    by_id: dict[int, dict[str, Any]] = {int(r["anchor_id"]): r for r in all_rows}
    if anchor_ids is not None:
        sel_ids = [int(a) for a in anchor_ids]
        if not sel_ids:
            raise ValueError("anchor_ids passed to load_visit48_from_d1_bundle must be non-empty")
        missing_ids = [aid for aid in sel_ids if aid not in by_id]
        if missing_ids:
            raise ValueError(f"Requested anchor_ids {missing_ids} not found in {anchors_path}")
        selected_rows = [by_id[aid] for aid in sel_ids]
        selection_mode = "explicit_anchor_ids"
    elif episode_id is not None or turn_id is not None:
        matched: list[dict[str, Any]] = []
        for r in all_rows:
            if episode_id is not None:
                cand_eps = {
                    str(r.get("episode_id") or ""),
                    str(r.get("task_id") or ""),
                    str(r.get("run_id") or ""),
                }
                if episode_id not in cand_eps:
                    continue
            if turn_id is not None:
                r_turn = r.get("turn_id") if r.get("turn_id") is not None else r.get("turn_seq", -1)
                if int(r_turn) != int(turn_id):
                    continue
            matched.append(r)
        matched.sort(
            key=lambda r: (
                int(r.get("turn_id") if r.get("turn_id") is not None else r.get("turn_seq", 0)),
                int(r.get("tok_idx", 0)),
                int(r["anchor_id"]),
            )
        )
        if not matched:
            raise ValueError(
                f"No anchors matched episode_id={episode_id!r}, turn_id={turn_id!r} in {anchors_path}"
            )
        selected_rows = matched
        sel_ids = [int(r["anchor_id"]) for r in selected_rows]
        selection_mode = "filtered_episode_turn"
    else:
        ordered = sorted(all_rows, key=lambda r: int(r["anchor_id"]))
        if len(ordered) > 64:
            selected_rows = ordered[:64]
            selection_mode = f"truncated_first_64_of_{len(ordered)}"
        else:
            selected_rows = ordered
            selection_mode = "all_anchors"
        sel_ids = [int(r["anchor_id"]) for r in selected_rows]

    n_toks = len(sel_ids)
    k_coda = max(2, int(top_k_coda))

    with safe_open(str(states_path), framework="pt", device="cpu") as sf:
        st_meta = {str(k): str(v) for k, v in (sf.metadata() or {}).items()}
        st_keys = set(sf.keys())

        if "site_visits" in st_keys:
            visit_steps = tuple(int(v) for v in sf.get_tensor("site_visits").tolist())
        elif "visit_steps_json" in st_meta:
            visit_steps = tuple(int(v) for v in json.loads(st_meta["visit_steps_json"]))
        elif "resid_post" in st_keys:
            visit_steps = tuple(range(int(sf.get_slice("resid_post").get_shape()[1])))
        elif "hidden_48" in st_keys:
            visit_steps = tuple(range(int(sf.get_slice("hidden_48").get_shape()[0])))
        else:
            raise ValueError(f"states.safetensors in {root} missing 'resid_post'/'hidden_48'")

        n_visits = len(visit_steps)
        if n_visits < 1:
            raise ValueError("D1 bundle must contain at least 1 captured visit step")

        if "resid_post" in st_keys:
            hidden_48 = _slice_anchor_state_3d(sf, "resid_post", sel_ids, n_visits)
            hidden_source = "states.resid_post"
        elif "hidden_48" in st_keys:
            hidden_48 = _slice_anchor_state_3d(sf, "hidden_48", sel_ids, n_visits)
            hidden_source = "states.hidden_48"
        else:
            raise ValueError(f"states.safetensors in {root} missing 'resid_post' or 'hidden_48'")

        if "mlp_in" in st_keys:
            z_pre_mlp_48 = _slice_anchor_state_3d(sf, "mlp_in", sel_ids, n_visits)
            z_source = "states.mlp_in"
        elif "z_pre_mlp_48" in st_keys:
            z_pre_mlp_48 = _slice_anchor_state_3d(sf, "z_pre_mlp_48", sel_ids, n_visits)
            z_source = "states.z_pre_mlp_48"
        else:
            z_pre_mlp_48 = hidden_48.clone()
            z_source = "approximated_from_hidden_48"

    d_hidden = int(hidden_48.shape[-1])
    step_to_row = {s: idx for idx, s in enumerate(visit_steps)}
    anchor_to_col = {aid: col for col, aid in enumerate(sel_ids)}

    token_ids_list: list[int] = []
    token_pieces_list: list[str] = []
    raw_kinds: list[str] = []
    for pos, row in enumerate(selected_rows):
        tok_idx = int(row.get("tok_idx", pos))
        token_ids_list.append(max(0, min(199_997, tok_idx)))
        kind = str(row.get("anchor_kind") or "hinge")
        raw_kinds.append(kind)
        short = _ANCHOR_KIND_SHORT_LABELS.get(kind, kind[:6])
        turn_no = int(row.get("turn_id") if row.get("turn_id") is not None else row.get("turn_seq", 0))
        token_pieces_list.append(f"t{turn_no}:{short}@{tok_idx}")

    token_ids = tuple(token_ids_list)
    token_pieces = tuple(token_pieces_list)

    # `turn_open_think` corresponds to the HarnessPen `<|content_thinking|>` opener; downstream hinges are `B_choice`:
    has_non_opener = any(k != "turn_open_think" for k in raw_kinds)
    unforced_flags = [
        0 if (has_non_opener and k == "turn_open_think") else 1
        for k in raw_kinds
    ]
    unforced_token_mask = torch.tensor(unforced_flags, dtype=torch.int32)
    unforced_positions = [i for i, v in enumerate(unforced_flags) if v == 1]
    first_unforced_locus = int(unforced_positions[0]) if unforced_positions else -1

    # Geometric Coda-Lens, sublayer DLA, and residual AtP* proxies from `hidden_48` / `z_pre_mlp_48`:
    h_final_dir = F.normalize(hidden_48[-1], dim=-1, eps=1e-8)  # [T, D]
    h_unit = F.normalize(hidden_48, dim=-1, eps=1e-8)
    cos_to_final = (h_unit * h_final_dir.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)  # [V, T]

    margin_scales = torch.tensor(
        [
            abs(float(r["opcode_margin_logits"]))
            if r.get("opcode_margin_logits") is not None and abs(float(r["opcode_margin_logits"])) > 1e-6
            else 1.0
            for r in selected_rows
        ],
        dtype=torch.float32,
    )
    coda_top_logits = torch.zeros((n_visits, n_toks, k_coda), dtype=torch.float32)
    coda_top_logits[:, :, 0] = cos_to_final * margin_scales.unsqueeze(0)

    coda_top_ids = torch.zeros((n_visits, n_toks, k_coda), dtype=torch.int32)
    for col_i, row in enumerate(selected_rows):
        ch_name = str(row.get("channel") or "content_text").strip().lower()
        top0 = _CHANNEL_SYNTH_TOKEN_IDS.get(ch_name, 100 + col_i)
        coda_top_ids[:, col_i, 0] = int(top0)
        for rank in range(1, k_coda):
            coda_top_ids[:, col_i, rank] = int(rank)

    h_prev = torch.cat([torch.zeros_like(hidden_48[:1]), hidden_48[:-1]], dim=0)
    step_delta = hidden_48 - h_prev
    visit_proj = (step_delta * h_final_dir.unsqueeze(0)).sum(dim=-1)  # [V, T]
    if z_source != "approximated_from_hidden_48":
        h_norm = hidden_48.norm(dim=-1, keepdim=True)
        z_norm = z_pre_mlp_48.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        z_scaled = z_pre_mlp_48 * (h_norm / z_norm)
        dla_attn_48 = ((z_scaled - h_prev) * h_final_dir.unsqueeze(0)).sum(dim=-1).to(torch.float32)
        dla_mlp_48 = ((hidden_48 - z_scaled) * h_final_dir.unsqueeze(0)).sum(dim=-1).to(torch.float32)
        dla_source = "telescopic_pre_post_mlp_projection_onto_final_visit"
    else:
        dla_attn_48 = (0.5 * visit_proj).to(torch.float32)
        dla_mlp_48 = (0.5 * visit_proj).to(torch.float32)
        dla_source = "half_split_step_delta_projection_onto_final_visit"
    atp_visit_48 = visit_proj.to(torch.float32)

    # Inter-pass `MessageGate` state-drift proxy on recurrent loop passes 1..2 (`v18..v41`):
    msg_gate_norms = torch.zeros((n_visits, n_toks, 4), dtype=torch.float32)
    for v_row, v_step in enumerate(visit_steps):
        if 18 <= v_step < 42 and (v_step - 12) in step_to_row:
            prev_pass_row = step_to_row[v_step - 12]
            h_pass_l2 = (hidden_48[v_row] - hidden_48[prev_pass_row]).norm(dim=-1)
            z_pass_l2 = (z_pre_mlp_48[v_row] - z_pre_mlp_48[prev_pass_row]).norm(dim=-1)
            msg_gate_norms[v_row, :, 0] = 0.5 * h_pass_l2
            msg_gate_norms[v_row, :, 1] = 0.35 * h_pass_l2
            msg_gate_norms[v_row, :, 2] = 0.5 * h_pass_l2
            msg_gate_norms[v_row, :, 3] = z_pass_l2

    # 5-tower `BlockAttnRes` alignment proxy across available block boundaries (`v5, v11/23/35, v17/29/41, v42`) + Partial:
    block_alpha = torch.zeros((n_visits, n_toks, 5), dtype=torch.float32)
    for v_row, v_step in enumerate(visit_steps):
        cand_steps = [
            5 if v_step > 5 else None,
            (35 if v_step > 35 else (23 if v_step > 23 else (11 if v_step > 11 else None))),
            (41 if v_step > 41 else (29 if v_step > 29 else (17 if v_step > 17 else None))),
            42 if v_step > 42 else None,
        ]
        scores = torch.zeros((n_toks, 5), dtype=torch.float32)
        z_u = F.normalize(z_pre_mlp_48[v_row], dim=-1, eps=1e-8)
        for tower_i, b_step in enumerate(cand_steps):
            if b_step is not None and b_step in step_to_row:
                b_u = F.normalize(hidden_48[step_to_row[b_step]], dim=-1, eps=1e-8)
                scores[:, tower_i] = (z_u * b_u).sum(dim=-1).clamp_min(0.0) + 0.05
        scores[:, 4] = (z_u * h_unit[v_row]).sum(dim=-1).clamp_min(0.0) + 0.20
        block_alpha[v_row] = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Router top-8 indices (`255 -> -1`) and weights from `expert_fires.parquet`:
    router_topk_idx = torch.full((n_visits, n_toks, 8), -1, dtype=torch.int32)
    router_tau8_48 = torch.zeros((n_visits, n_toks, 8), dtype=torch.float32)
    if expert_path.is_file():
        ef_tbl = pq.read_table(expert_path)
        ef_cols = set(ef_tbl.column_names)
        scalar_slot_cursor: dict[tuple[int, int], int] = {}
        for ef_row in ef_tbl.to_pylist():
            aid = int(ef_row["anchor_id"])
            v_step = int(ef_row["visit_idx"])
            if aid not in anchor_to_col or v_step not in step_to_row:
                continue
            r_i = step_to_row[v_step]
            c_i = anchor_to_col[aid]
            if "top8_ids" in ef_cols and "top8_weights" in ef_cols:
                raw_ids = list(ef_row["top8_ids"])[:8]
                raw_w = list(ef_row["top8_weights"])[:8]
                for k_i, (eid, ew) in enumerate(zip(raw_ids, raw_w)):
                    eid_int = int(eid)
                    router_topk_idx[r_i, c_i, k_i] = -1 if eid_int == D1_PAD_EXPERT_ID_U8 else eid_int
                    router_tau8_48[r_i, c_i, k_i] = 0.0 if eid_int == D1_PAD_EXPERT_ID_U8 else float(ew)
            elif "expert_id" in ef_cols and "gate_weight" in ef_cols:
                cur_k = scalar_slot_cursor.get((r_i, c_i), 0)
                if cur_k < 8:
                    eid_int = int(ef_row["expert_id"])
                    router_topk_idx[r_i, c_i, cur_k] = -1 if eid_int == D1_PAD_EXPERT_ID_U8 else eid_int
                    router_tau8_48[r_i, c_i, cur_k] = float(ef_row["gate_weight"])
                    scalar_slot_cursor[(r_i, c_i)] = cur_k + 1
        router_source = "expert_fires.parquet"
    else:
        router_source = "empty_default"

    # Global-hub `L23` post-sink clause attention `[H_q, T, T + 1]` from `attn_spans.parquet`:
    if attn_path.is_file():
        as_tbl = pq.read_table(attn_path)
        as_rows = [
            r for r in as_tbl.to_pylist() if int(r["anchor_id"]) in anchor_to_col
        ]
        if as_rows:
            avail_visits = {int(r["visit_idx"]) for r in as_rows}
            hub_visit = 47 if 47 in avail_visits else max(avail_visits)
            hub_rows = [r for r in as_rows if int(r["visit_idx"]) == hub_visit]
            max_head = max(int(r.get("head_id", 0)) for r in hub_rows)
            n_heads = max(1, max_head + 1)
            l23_clause_attn = torch.zeros((n_heads, n_toks, n_toks + 1), dtype=torch.float32)
            touched_hq: set[tuple[int, int]] = set()
            for sp_row in hub_rows:
                q_col = anchor_to_col[int(sp_row["anchor_id"])]
                h_id = int(sp_row.get("head_id", 0))
                skind = str(sp_row.get("span_kind") or "")
                mass = max(0.0, float(sp_row.get("attn_mass", 0.0)))
                touched_hq.add((h_id, q_col))
                if skind == "sink":
                    l23_clause_attn[h_id, q_col, n_toks] += mass
                elif skind.startswith("goal_clause"):
                    suffix = skind.removeprefix("goal_clause_")
                    clause_idx = int(suffix) if suffix.isdigit() else 0
                    k_col = min(q_col, max(0, clause_idx))
                    l23_clause_attn[h_id, q_col, k_col] += mass
                elif skind == "self_prev_edits":
                    l23_clause_attn[h_id, q_col, max(0, q_col // 2)] += mass
                elif skind == "live_traceback":
                    l23_clause_attn[h_id, q_col, max(0, q_col - 1)] += mass
                else:
                    l23_clause_attn[h_id, q_col, q_col] += mass

            for h_id, q_col in touched_hq:
                causal_sum = float(l23_clause_attn[h_id, q_col, :n_toks].sum().item())
                explicit_sink = float(l23_clause_attn[h_id, q_col, n_toks].item())
                total = causal_sum + explicit_sink
                if total > 1.0 + 1e-6:
                    l23_clause_attn[h_id, q_col, :] /= total
                elif explicit_sink == 0.0:
                    l23_clause_attn[h_id, q_col, n_toks] = max(0.0, 1.0 - causal_sum)
            l23_source = f"attn_spans.parquet@v{hub_visit}"
        else:
            l23_clause_attn = torch.zeros((4, n_toks, n_toks + 1), dtype=torch.float32)
            l23_source = "attn_spans.parquet_empty_for_selection"
    else:
        l23_clause_attn = torch.zeros((4, n_toks, n_toks + 1), dtype=torch.float32)
        l23_source = "zero_default"

    k_out = min(16, d_hidden)
    coord_rms = torch.sqrt(hidden_48.pow(2).mean(dim=(0, 1)) + 1e-12)
    outlier_rms_topk_coords = torch.topk(coord_rms, k=k_out, dim=-1).indices.to(torch.int32)
    outlier_rms_topk_traj = hidden_48[:, :, outlier_rms_topk_coords.long()].to(torch.float32).contiguous()

    tensors: dict[str, Any] = {
        "hidden_48": hidden_48,
        "z_pre_mlp_48": z_pre_mlp_48,
        "coda_top_logits": coda_top_logits,
        "coda_top_ids": coda_top_ids,
        "dla_attn_48": dla_attn_48,
        "dla_mlp_48": dla_mlp_48,
        "atp_visit_48": atp_visit_48,
        "msg_gate_norms": msg_gate_norms,
        "router_topk_idx": router_topk_idx,
        "router_tau8_48": router_tau8_48,
        "block_alpha": block_alpha,
        "l23_clause_attn": l23_clause_attn,
        "outlier_rms_topk_coords": outlier_rms_topk_coords,
        "outlier_rms_topk_traj": outlier_rms_topk_traj,
        "unforced_token_mask": unforced_token_mask,
    }
    for t_name, t_val in tensors.items():
        if not torch.isfinite(t_val.float()).all():
            raise ValueError(f"Non-finite values encountered in reconstructed D1 tensor {t_name!r}")

    _validate_visit48_bundle_shapes(
        tensors,
        token_ids=token_ids,
        token_pieces=token_pieces,
        visit_steps=visit_steps,
    )

    model_id = str(st_meta.get("model_id", "thinkingmachines/Inkling-2-Mini"))
    coda_lens_mode = "d1_final_visit_alignment_proxy"
    out_meta = {
        **st_meta,
        "source_bundle_format": st_meta.get("schema_version", "portia-exo-bundle-v2.3"),
        "source_bundle_dir": str(root),
        "anchor_selection_mode": selection_mode,
        "selected_anchor_ids_json": json.dumps(sel_ids),
        "hidden_48_source": hidden_source,
        "z_pre_mlp_source": z_source,
        "coda_lens_source": "cosine_alignment_to_final_visit_proxy",
        "dla_source": dla_source,
        "atp_source": "step_delta_alignment_onto_final_visit",
        "msg_gate_source": "inter_pass_delta_proxy",
        "router_source": router_source,
        "block_alpha_source": "block_boundary_alignment_proxy",
        "l23_attn_source": l23_source,
    }
    return Visit48SidecarBundle(
        schema_version=PORTIA_INKLING_VISIT48_SCHEMA_V1,
        model_id=model_id,
        token_ids=token_ids,
        token_pieces=token_pieces,
        visit_steps=visit_steps,
        tensors=tensors,
        coda_lens_mode=coda_lens_mode,
        first_unforced_locus=first_unforced_locus,
        metadata=out_meta,
    )


def load_visit48_sidecar(path: Path | str) -> Visit48SidecarBundle:
    """Load a `portia-inkling-visit48-v1` `.safetensors` sidecar OR auto-dispatch a `D1` bundle."""
    from safetensors import safe_open

    sidecar_path = Path(path)
    if sidecar_path.is_dir():
        if (sidecar_path / "anchors.parquet").is_file() and (sidecar_path / "states.safetensors").is_file():
            return load_visit48_from_d1_bundle(sidecar_path)
        raise FileNotFoundError(
            f"Directory {sidecar_path} does not contain both anchors.parquet and states.safetensors"
        )

    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Visit48 sidecar file not found: {sidecar_path}")

    if sidecar_path.name == "anchors.parquet":
        return load_visit48_from_d1_bundle(sidecar_path.parent)

    tensors: dict[str, Any] = {}
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as reader:
        meta = dict(reader.metadata() or {})
        schema_ver = str(meta.get("schema_version", ""))
        if (
            schema_ver != PORTIA_INKLING_VISIT48_SCHEMA_V1
            and sidecar_path.name == "states.safetensors"
            and (sidecar_path.parent / "anchors.parquet").is_file()
        ):
            return load_visit48_from_d1_bundle(sidecar_path.parent)
        for key in reader.keys():
            tensors[key] = reader.get_tensor(key)

    if schema_ver != PORTIA_INKLING_VISIT48_SCHEMA_V1:
        raise ValueError(
            f"Unsupported visit48 sidecar schema_version {schema_ver!r}; expected {PORTIA_INKLING_VISIT48_SCHEMA_V1!r}"
        )

    token_ids = tuple(int(x) for x in json.loads(meta.get("token_ids_json", "[]")))
    token_pieces = tuple(str(x) for x in json.loads(meta.get("token_pieces_json", "[]")))
    visit_steps = tuple(int(x) for x in json.loads(meta.get("visit_steps_json", "[]")))
    model_id = str(meta.get("model_id", "thinkingmachines/Inkling-2-Mini"))
    coda_lens_mode = str(meta.get("coda_lens_mode", "legacy_norm_lm_head"))
    try:
        first_unforced_locus = int(meta.get("first_unforced_locus", "-1"))
    except ValueError:
        first_unforced_locus = -1

    _validate_visit48_bundle_shapes(
        tensors,
        token_ids=token_ids,
        token_pieces=token_pieces,
        visit_steps=visit_steps,
    )

    return Visit48SidecarBundle(
        schema_version=schema_ver,
        model_id=model_id,
        token_ids=token_ids,
        token_pieces=token_pieces,
        visit_steps=visit_steps,
        tensors=tensors,
        coda_lens_mode=coda_lens_mode,
        first_unforced_locus=first_unforced_locus,
        metadata={str(k): str(v) for k, v in meta.items()},
    )
