"""Typed schema validator and skeleton-true loader for `portia-inkling-visit48-v1` `.safetensors`
sidecars and direct `D1` `Parquet ⋈ states.safetensors` bundles (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

PORTIA_INKLING_VISIT48_SCHEMA_V1: str = "portia-inkling-visit48-v1"
D1_BUNDLE_SCHEMA_PREFIX: str = "portia-exo-bundle-"
D1_PAD_EXPERT_ID_U8: int = 255
INKLING_LOGIT_SOFTCAP: float = 30.0
INKLING_NATURAL_VOCAB_LIMIT: int = 199_998
GLOBAL_GQA_VISITS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)

REQUIRED_VISIT48_TENSOR_NAMES: tuple[str, ...] = (
    "hidden_48", "z_pre_mlp_48", "coda_top_logits", "coda_top_ids", "dla_attn_48", "dla_mlp_48",
    "atp_visit_48", "msg_gate_norms", "router_topk_idx", "router_tau8_48", "block_alpha",
)

OPTIONAL_VISIT48_TENSOR_NAMES: tuple[str, ...] = (
    "l23_clause_attn", "msg_gate_loop3", "msg_beta23", "outlier_rms_topk_coords",
    "outlier_rms_topk_traj", "sidecar_norm_48", "sidecar_atp_48", "unforced_token_mask",
    "d1_captured_lm_head_token_ids", "d1_captured_lm_head_rows",
)

D1_DERIVED_VISIT48_TENSOR_NAMES: tuple[str, ...] = (
    "mid_knew_late_overwrote", "global_gqa_span_attn", "global_gqa_span_observed",
    "global_gqa_harness_attn", "global_gqa_harness_observed",
    "receptor_visit_48", "router_observed",
)

_ANCHOR_KIND_SHORT_LABELS: dict[str, str] = {
    "turn_open_think": "open", "cot_mid_realization": "mid", "cot_end_handoff": "end",
    "code_fence_hinge": "code", "post_probe_digest": "post", "post_probe_turn": "post",
    "command_head": "cmd", "subcommand_head": "subcmd",
    "opcode_cursor": "opcur", "k_div_pre_cursor": "kpre", "k_div": "kdiv",
}

CHANNEL_ISA_TOKEN_IDS: dict[str, int] = {
    "fork": 200_039, "bash": 200_040, "rewind": 200_041, "msg_subagent": 200_046,
    "msg_parent": 200_047, "respond": 200_048, "invoke_tool_json": 200_049, "read": 200_050,
    "rg": 200_051, "edit": 200_052, "commit": 200_053, "escalate": 200_055, "fold": 200_056,
    "python": 200_057, "content_text": 200_004, "content_thinking": 200_008,
}

ISA_TOKEN_ID_TO_CHANNEL: dict[int, str] = {v: k for k, v in CHANNEL_ISA_TOKEN_IDS.items()}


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
    tok_indices: tuple[int, ...] = ()
    metadata: dict[str, str] = field(default_factory=dict)
    anchor_rows: tuple[dict[str, Any], ...] = ()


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
    if "l23_clause_attn" in tensors and tuple(tensors["l23_clause_attn"].shape[1:]) != (n_toks, n_toks + 1):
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
    for opt_2d in ("sidecar_norm_48", "sidecar_atp_48", "receptor_visit_48", "router_observed"):
        if opt_2d in tensors and tuple(tensors[opt_2d].shape) != (n_visits, n_toks):
            raise ValueError(f"{opt_2d} shape {tuple(tensors[opt_2d].shape)} != ({n_visits}, {n_toks})")
    for opt_1d in ("unforced_token_mask", "mid_knew_late_overwrote"):
        if opt_1d in tensors and tuple(tensors[opt_1d].shape) != (n_toks,):
            raise ValueError(f"{opt_1d} shape {tuple(tensors[opt_1d].shape)} != ({n_toks},)")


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
        return full.index_select(0, idx).transpose(0, 1).float().contiguous()
    if int(full.shape[0]) == n_visits and int(full.shape[1]) >= max(sel_ids) + 1:
        return full.index_select(1, idx).float().contiguous()
    raise ValueError(
        f"Tensor {key!r} shape {tuple(full.shape)} incompatible with selected anchor_ids {sel_ids} and n_visits={n_visits}"
    )


def _visit_to_layer_idx(v_step: int) -> int:
    if v_step < 6:
        return int(v_step)
    if v_step < 42:
        return 6 + ((int(v_step) - 6) % 12)
    return 18 + (int(v_step) - 42)


def _apply_rmsnorm(x: Any, weight: Any | None, eps: float = 1e-6) -> Any:
    import torch

    x_f = x.float()
    rms_inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = x_f * rms_inv
    if weight is not None and int(weight.numel()) == int(x_f.shape[-1]):
        normed = normed * weight.float().reshape(*([1] * (x_f.ndim - 1)), -1)
    return normed


def _resolve_skeleton_dict(
    skeleton_path: Path | str | None,
    *,
    bundle_root: Path,
    st_meta: dict[str, str],
    d_hidden: int,
) -> tuple[dict[str, Any] | None, str]:
    from inkling_lab.skeleton import load_inkling_skeleton

    candidates: list[Path] = []
    if skeleton_path is not None and str(skeleton_path).strip():
        p = Path(skeleton_path)
        if not p.is_file():
            raise FileNotFoundError(f"Requested skeleton_path does not exist: {p}")
        candidates.append(p)
    else:
        meta_sk = st_meta.get("skeleton_path", "").strip()
        if meta_sk:
            candidates.append(Path(meta_sk))
        candidates.extend(
            [
                bundle_root / "inkling_skeleton.safetensors",
                bundle_root.parent / "inkling_skeleton.safetensors",
            ]
        )

    for cand in candidates:
        if cand.is_file():
            sk = load_inkling_skeleton(cand)
            sk_dim = int(sk.get("config", {}).get("hidden_size", 0))
            if sk_dim == d_hidden:
                return sk, str(cand)
            if skeleton_path is not None:
                raise ValueError(
                    f"Skeleton hidden_size ({sk_dim}) at {cand} != bundle hidden_size ({d_hidden})"
                )
    return None, ""


def _compute_mid_knew_late_overwrote(
    margin_by_visit_tok: Any,
    visit_steps: tuple[int, ...],
) -> Any:
    """Flag tokens where loop Pass 1/2 (`v06..v29`) achieved positive margin (`> 0`)
    while final Coda visit flipped negative (`< 0`)."""
    import torch

    n_toks = int(margin_by_visit_tok.shape[1])
    mid_rows = [i for i, s in enumerate(visit_steps) if 6 <= s < 30]
    if not mid_rows or int(margin_by_visit_tok.shape[0]) == 0:
        return torch.zeros((n_toks,), dtype=torch.int32)
    mid_peak = margin_by_visit_tok[mid_rows].max(dim=0).values
    final_margin = margin_by_visit_tok[-1]
    return ((mid_peak > 0.0) & (final_margin < 0.0)).to(torch.int32)


def load_visit48_from_d1_bundle(
    bundle_dir: Path | str | Any,
    *,
    anchor_ids: Sequence[int] | None = None,
    episode_id: str | None = None,
    turn_id: int | None = None,
    top_k_coda: int = 5,
    skeleton_path: Path | str | None = None,
    require_skeleton: bool = False,
    v_emb: Any | None = None,
) -> Visit48SidecarBundle:
    """Reconstruct a `Visit48SidecarBundle` from a `D1` `Parquet ⋈ states.safetensors` bundle,
    using exact `inkling_skeleton.safetensors` `model.norm.weight` + `30 * tanh(z / 30)` Coda-Lens,
    `BlockAttnRes` queries, and `MessageGate` controllers whenever a skeleton is present."""
    import pyarrow.parquet as pq
    from safetensors import safe_open
    import torch
    import torch.nn.functional as F

    from ..scopes.attribution_patching import compute_softcapped_swiglu_2hop_receptor

    from inkling_lab.bundle_io import (
        BundlePaths,
        VerifiedBundleGeneration,
        parse_metadata_site_visits,
        resolve_and_verify_bundle_generation,
    )

    if isinstance(bundle_dir, (BundlePaths, VerifiedBundleGeneration)):
        verified_gen = resolve_and_verify_bundle_generation(bundle_dir)
        paths = verified_gen.paths
        pinned_dir = verified_gen.pinned_dir
        root = verified_gen.logical_bundle_dir
    else:
        raw_path = Path(bundle_dir)
        cand_root = raw_path.parent if raw_path.is_file() else raw_path
        verified_gen = resolve_and_verify_bundle_generation(cand_root)
        paths = verified_gen.paths
        pinned_dir = verified_gen.pinned_dir
        root = verified_gen.logical_bundle_dir
    anchors_path = paths.anchors_parquet
    states_path = paths.states_safetensors
    expert_path = paths.expert_fires_parquet
    attn_path = paths.attn_spans_parquet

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

        meta_visits = parse_metadata_site_visits(st_meta)
        if "site_visits" in st_keys:
            tensor_visits = [int(v) for v in sf.get_tensor("site_visits").tolist()]
            if meta_visits is not None and tensor_visits != meta_visits:
                raise ValueError(
                    f"states.safetensors in {root} has site_visits tensor {tensor_visits} != metadata {meta_visits}"
                )
            visit_steps = tuple(tensor_visits)
        elif meta_visits is not None:
            visit_steps = tuple(meta_visits)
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
        if ("d1_captured_lm_head_token_ids" in st_keys) != ("d1_captured_lm_head_rows" in st_keys):
            raise ValueError(f"states.safetensors in {root} must pair d1_captured_lm_head_token_ids and d1_captured_lm_head_rows")
        cap_lm_tids = sf.get_tensor("d1_captured_lm_head_token_ids").to(torch.int32) if "d1_captured_lm_head_token_ids" in st_keys else None
        cap_lm_rows = sf.get_tensor("d1_captured_lm_head_rows").float() if "d1_captured_lm_head_rows" in st_keys else None
        st_v_emb = None
        for emb_k in ("v_emb", "inputs_embeds"):
            if emb_k in st_keys:
                raw_ve = sf.get_tensor(emb_k).float()
                if raw_ve.ndim == 2 and int(raw_ve.shape[0]) >= max(sel_ids) + 1:
                    st_v_emb = raw_ve.index_select(0, torch.tensor(sel_ids, dtype=torch.long))
                elif raw_ve.ndim == 3 and int(raw_ve.shape[1]) >= max(sel_ids) + 1:
                    st_v_emb = raw_ve[0].index_select(0, torch.tensor(sel_ids, dtype=torch.long))
                break

    from .lenses import _compute_5tower_block_mix, _parse_clause_span_index

    d_hidden = int(hidden_48.shape[-1])
    v_emb_tok = None
    if v_emb is not None:
        ve_t = torch.as_tensor(v_emb, dtype=torch.float32)
        v_emb_tok = ve_t.index_select(0, torch.tensor(sel_ids, dtype=torch.long)) if (ve_t.ndim == 2 and int(ve_t.shape[0]) != n_toks and int(ve_t.shape[0]) >= max(sel_ids) + 1) else ve_t.reshape(n_toks, d_hidden)
    elif st_v_emb is not None and tuple(st_v_emb.shape) == (n_toks, d_hidden):
        v_emb_tok = st_v_emb
    step_to_row = {s: idx for idx, s in enumerate(visit_steps)}
    anchor_to_col = {aid: col for col, aid in enumerate(sel_ids)}

    skeleton_dict, resolved_skeleton_path = _resolve_skeleton_dict(
        skeleton_path, bundle_root=root, st_meta=st_meta, d_hidden=d_hidden
    )
    if require_skeleton and skeleton_dict is None:
        raise ValueError(
            f"load_visit48_from_d1_bundle requires inkling_skeleton.safetensors for {root} (require_skeleton=True)"
        )
    sk_tensors: dict[str, Any] = skeleton_dict["tensors"] if skeleton_dict is not None else {}

    # Separate real BPE `token_ids` from sequence cursor positions `tok_indices`:
    token_ids_list: list[int] = []
    tok_indices_list: list[int] = []
    token_pieces_list: list[str] = []
    raw_kinds: list[str] = []
    for pos, row in enumerate(selected_rows):
        tok_idx = int(row.get("tok_idx", pos))
        tok_indices_list.append(tok_idx)
        emitted_tid = row.get("emitted_token_id")
        ch_name = str(row.get("channel") or "content_text").strip().lower()
        if emitted_tid is not None:
            real_tid = int(emitted_tid)
        else:
            real_tid = int(CHANNEL_ISA_TOKEN_IDS.get(ch_name, CHANNEL_ISA_TOKEN_IDS["content_text"]))
        token_ids_list.append(real_tid)
        kind = str(row.get("anchor_kind") or "hinge")
        raw_kinds.append(kind)
        short = _ANCHOR_KIND_SHORT_LABELS.get(kind, kind[:6])
        turn_no = int(row.get("turn_id") if row.get("turn_id") is not None else row.get("turn_seq", 0))
        token_pieces_list.append(f"t{turn_no}:{short}@{tok_idx}")

    token_ids = tuple(token_ids_list)
    tok_indices = tuple(tok_indices_list)
    token_pieces = tuple(token_pieces_list)

    has_non_opener = any(k != "turn_open_think" for k in raw_kinds)
    unforced_flags = [
        0 if (has_non_opener and k == "turn_open_think") else 1
        for k in raw_kinds
    ]
    unforced_token_mask = torch.tensor(unforced_flags, dtype=torch.int32)
    unforced_positions = [i for i, v in enumerate(unforced_flags) if v == 1]
    first_unforced_locus = int(unforced_positions[0]) if unforced_positions else -1

    # ── 1. Exact `5`-Tower `BlockAttnRes` Softmax (`[v_emb, v05, v11/v23/v35, v41, partial/v47]`) ──
    block_alpha = torch.zeros((n_visits, n_toks, 5), dtype=torch.float32)
    has_skeleton_blk = False
    final_mixed_h: torch.Tensor | None = None
    for v_row, v_step in enumerate(visit_steps):
        l_idx = _visit_to_layer_idx(v_step)
        is_final_v = v_step == visit_steps[-1] and "model.final_input.query" in sk_tensors
        q_key = "model.final_input.query" if is_final_v else f"model.layers.{l_idx}.mlp_input.query"
        n_key = "model.final_input.norm.weight" if is_final_v else f"model.layers.{l_idx}.mlp_input.norm.weight"
        if skeleton_dict is None or q_key not in sk_tensors:
            continue
        has_skeleton_blk = True
        alpha_v, mixed_v = _compute_5tower_block_mix(
            v_step, hidden_48[v_row], hidden_48, step_to_row,
            sk_tensors[q_key], sk_tensors.get(n_key), v_emb=v_emb_tok,
        )
        block_alpha[v_row] = alpha_v
        if is_final_v:
            final_mixed_h = mixed_v

    block_source = "skeleton_block_attn_res_queries" if has_skeleton_blk else "unavailable_no_skeleton"

    # ── 2. Coda-Lens, Sublayer DLA, & `mid_knew_late_overwrote` ──────────────────
    h_prev = torch.cat([torch.zeros_like(hidden_48[:1]), hidden_48[:-1]], dim=0)
    step_delta = hidden_48 - h_prev

    if (
        skeleton_dict is not None
        and "model.norm.weight" in sk_tensors
        and "vocab.special_lm_head_rows" in sk_tensors
        and "vocab.special_token_ids" in sk_tensors
    ):
        final_norm_w = sk_tensors["model.norm.weight"].float()
        spec_lm_w = sk_tensors["vocab.special_lm_head_rows"].float().clone()
        spec_tids = sk_tensors["vocab.special_token_ids"].to(torch.int32).clone()
        if (
            any(int(t) < INKLING_NATURAL_VOCAB_LIMIT for t in token_ids)
            and "vocab.lexical_lm_head_rows" in sk_tensors
            and "vocab.lexical_token_ids" in sk_tensors
        ):
            lex_w = sk_tensors["vocab.lexical_lm_head_rows"].float()
            lex_ids = sk_tensors["vocab.lexical_token_ids"].to(torch.int32)
            wanted_lex = ({33_131} | {int(t) for t in token_ids if int(t) < INKLING_NATURAL_VOCAB_LIMIT}) - set(spec_tids.tolist())
            keep_lex = [i for i, tid_l in enumerate(lex_ids.tolist()) if int(tid_l) in wanted_lex]
            if keep_lex:
                spec_lm_w = torch.cat([spec_lm_w, lex_w[keep_lex]], dim=0)
                spec_tids = torch.cat([spec_tids, lex_ids[keep_lex]], dim=0)
        if cap_lm_tids is not None and cap_lm_rows is not None and int(cap_lm_tids.numel()) > 0:
            if cap_lm_tids.ndim != 1 or tuple(cap_lm_rows.shape) != (int(cap_lm_tids.numel()), d_hidden):
                raise ValueError(f"Invalid d1_captured_lm_head shapes {tuple(cap_lm_tids.shape)} / {tuple(cap_lm_rows.shape)}")
            slot_by_tid = {int(t): idx for idx, t in enumerate(spec_tids.tolist())}
            extra_ids: list[int] = []
            extra_rows: list[torch.Tensor] = []
            for c_i, raw_ctid in enumerate(cap_lm_tids.tolist()):
                ctid = int(raw_ctid)
                if ctid in slot_by_tid:
                    spec_lm_w[slot_by_tid[ctid]] = cap_lm_rows[c_i]
                else:
                    slot_by_tid[ctid] = len(slot_by_tid)
                    extra_ids.append(ctid)
                    extra_rows.append(cap_lm_rows[c_i])
            if extra_ids:
                spec_tids = torch.cat([spec_tids, torch.tensor(extra_ids, dtype=torch.int32)], dim=0)
                spec_lm_w = torch.cat([spec_lm_w, torch.stack(extra_rows, dim=0)], dim=0)
        k_eff = min(k_coda, int(spec_lm_w.shape[0]))
        h_for_coda = hidden_48.clone()
        if final_mixed_h is not None:
            h_for_coda[-1] = final_mixed_h
        h_normed_all = _apply_rmsnorm(h_for_coda, final_norm_w)
        raw_logits_all = torch.matmul(h_normed_all, spec_lm_w.T)
        capped_logits_all = torch.tanh(raw_logits_all / INKLING_LOGIT_SOFTCAP) * INKLING_LOGIT_SOFTCAP
        top_vals, top_pos = torch.topk(capped_logits_all, k=k_eff, dim=-1)
        coda_top_logits = torch.zeros((n_visits, n_toks, k_coda), dtype=torch.float32)
        coda_top_ids = torch.zeros((n_visits, n_toks, k_coda), dtype=torch.int32)
        coda_top_logits[:, :, :k_eff] = top_vals
        coda_top_ids[:, :, :k_eff] = spec_tids[top_pos.long()]

        spec_tid_map = {int(t): idx for idx, t in enumerate(spec_tids.tolist())}
        u_dla_cols: list[torch.Tensor] = []
        target_margins = torch.zeros((n_visits, n_toks), dtype=torch.float32)
        rms_final = torch.sqrt(hidden_48[-1].pow(2).mean(dim=-1) + 1e-6)
        for col_i, row in enumerate(selected_rows):
            ch_tid = (
                int(row["emitted_token_id"])
                if row.get("emitted_token_id") is not None
                else CHANNEL_ISA_TOKEN_IDS.get(str(row.get("channel") or "").strip().lower(), token_ids[col_i])
            )
            if int(ch_tid) not in spec_tid_map:
                raise ValueError(
                    f"Anchor {row.get('anchor_id', col_i)} emitted_token_id={int(ch_tid)} absent from "
                    "inkling_skeleton and d1_captured_lm_head_token_ids; refusing silent top-1 fallback"
                )
            tgt_slot = spec_tid_map[int(ch_tid)]
            comp_mask = torch.ones((int(spec_lm_w.shape[0]),), dtype=torch.bool)
            comp_mask[tgt_slot] = False
            comp_logits_v = (
                capped_logits_all[:, col_i, comp_mask].max(dim=-1).values
                if bool(comp_mask.any().item())
                else torch.zeros((n_visits,), dtype=torch.float32)
            )
            target_margins[:, col_i] = capped_logits_all[:, col_i, tgt_slot] - comp_logits_v

            comp_final_slot = int(top_pos[-1, col_i, 1 if int(top_pos[-1, col_i, 0].item()) == tgt_slot and k_eff > 1 else 0].item())
            raw_z_tgt = float(raw_logits_all[-1, col_i, tgt_slot].item())
            raw_z_cmp = float(raw_logits_all[-1, col_i, comp_final_slot].item())
            sech2_tgt = 1.0 - float(torch.tanh(torch.tensor(raw_z_tgt / INKLING_LOGIT_SOFTCAP)).item()) ** 2
            sech2_cmp = 1.0 - float(torch.tanh(torch.tensor(raw_z_cmp / INKLING_LOGIT_SOFTCAP)).item()) ** 2
            grad_w = sech2_tgt * spec_lm_w[tgt_slot] - sech2_cmp * spec_lm_w[comp_final_slot]
            u_dla_cols.append((grad_w * final_norm_w) / float(rms_final[col_i].item()))

        u_dla_tok = torch.stack(u_dla_cols, dim=0)  # [T, D]
        mid_knew_late_overwrote = _compute_mid_knew_late_overwrote(target_margins, visit_steps)
        coda_lens_mode = "skeleton_norm_lm_head_softcap30"
        coda_source = f"inkling_skeleton({Path(resolved_skeleton_path).name}):model.norm+special_lm_head_softcap30"
    else:
        # Mark Coda-Lens top-k channels & margins explicitly unavailable when `skeleton_dict` is absent
        # (`0` fabricated `1.0` margins, `0` hardcoded competitor channel IDs):
        coda_top_logits = torch.zeros((n_visits, n_toks, k_coda), dtype=torch.float32)
        coda_top_ids = torch.full((n_visits, n_toks, k_coda), -1, dtype=torch.int32)
        u_dla_tok = torch.zeros((n_toks, d_hidden), dtype=torch.float32)
        mid_knew_late_overwrote = torch.zeros((n_toks,), dtype=torch.int32)
        coda_lens_mode = "unavailable_no_skeleton"
        coda_source = "unavailable_no_skeleton"

    # Telescopic sublayer DLA satisfying exact `dla_attn_48 + dla_mlp_48 == <step_delta, u_dla_tok>`:
    total_step_dla = (step_delta * u_dla_tok.unsqueeze(0)).sum(dim=-1).to(torch.float32)
    if coda_lens_mode == "unavailable_no_skeleton":
        dla_attn_48 = torch.zeros_like(total_step_dla)
        dla_mlp_48 = torch.zeros_like(total_step_dla)
        dla_source = "unavailable_no_skeleton"
    elif z_source != "approximated_from_hidden_48":
        z_unscaled_rows: list[torch.Tensor] = []
        for v_row, v_step in enumerate(visit_steps):
            l_idx = _visit_to_layer_idx(v_step)
            mlp_ln_key = f"model.layers.{l_idx}.post_attention_layernorm.weight"
            z_cur = z_pre_mlp_48[v_row]
            if mlp_ln_key in sk_tensors and int(sk_tensors[mlp_ln_key].numel()) == d_hidden:
                gamma_mlp = sk_tensors[mlp_ln_key].float()
                safe_gamma = torch.where(gamma_mlp.abs() > 1e-4, gamma_mlp, torch.ones_like(gamma_mlp))
                z_dir = F.normalize(z_cur / safe_gamma.unsqueeze(0), dim=-1, eps=1e-8)
            else:
                z_dir = F.normalize(z_cur, dim=-1, eps=1e-8)
            z_unscaled_rows.append(z_dir * hidden_48[v_row].norm(dim=-1, keepdim=True))
        h_mid_est = torch.stack(z_unscaled_rows, dim=0)
        dla_attn_48 = ((h_mid_est - h_prev) * u_dla_tok.unsqueeze(0)).sum(dim=-1).to(torch.float32)
        dla_mlp_48 = ((hidden_48 - h_mid_est) * u_dla_tok.unsqueeze(0)).sum(dim=-1).to(torch.float32)
        dla_source = (
            "skeleton_telescopic_pre_post_mlp_dla"
            if skeleton_dict is not None
            else "unverified_telescopic_pre_post_mlp_fallback"
        )
    else:
        dla_attn_48 = torch.zeros_like(total_step_dla)
        dla_mlp_48 = total_step_dla.clone()
        dla_source = "post_visit_total_step_dla_no_mlp_in"
    atp_visit_48 = total_step_dla.clone()

    # ── 2. Exact `4`-Channel `MessageGate` & Cross-Loop `MessageAttnRes` `beta_2/beta_3` ──
    msg_gate_norms = torch.zeros((n_visits, n_toks, 4), dtype=torch.float32)
    msg_beta23 = torch.zeros((n_visits, n_toks, 4, 2), dtype=torch.float32)
    msg_q_tensor = sk_tensors.get("model.message_input.query")
    msg_norm_w = sk_tensors.get("model.message_input.norm.weight")

    has_skeleton_msg = False
    for v_row, v_step in enumerate(visit_steps):
        if not (18 <= v_step < 42):
            continue
        prev_l17_step = 17 if v_step < 30 else 29
        prev_blk_step = 11 if v_step < 30 else 23
        prev_same_step = v_step - 12
        loop_li = (v_step - 6) % 12
        layer_idx = 6 + loop_li

        if (
            skeleton_dict is not None
            and msg_q_tensor is not None
            and prev_blk_step in step_to_row
            and prev_l17_step in step_to_row
        ):
            has_skeleton_msg = True
            h_b = hidden_48[step_to_row[prev_blk_step]]  # [T, D]
            h_p = hidden_48[step_to_row[prev_l17_step]]  # [T, D]
            stacked_prev = torch.stack([h_b, h_p], dim=1)  # [T, 2, D]
            normed_prev = _apply_rmsnorm(stacked_prev, msg_norm_w)
            mq = msg_q_tensor.float()
            if mq.ndim == 3 and int(mq.shape[0]) > loop_li:
                q_li = mq[loop_li]  # [4, D]
            else:
                q_li = mq.reshape(-1, d_hidden)[:4]
            if int(q_li.shape[0]) < 4:
                q_li = q_li.repeat((4 + int(q_li.shape[0]) - 1) // int(q_li.shape[0]), 1)[:4]
            logits_b23 = torch.einsum("cd,tkd->tck", q_li, normed_prev) * (d_hidden**-0.5)
            probs_b23 = F.softmax(logits_b23, dim=-1)  # [T, 4, 2]
            msg_beta23[v_row] = probs_b23
            msg_vecs = torch.einsum("tck,tkd->tcd", probs_b23, stacked_prev)  # [T, 4, D]

            h_cur = hidden_48[v_row]
            for ch_i, ch_pfx in enumerate(("q", "k", "v", "mlp")):
                msg_c = msg_vecs[:, ch_i, :]
                down_k = f"model.layers.{layer_idx}.{ch_pfx}_message_gate.down_proj.weight"
                gain_k = f"model.layers.{layer_idx}.{ch_pfx}_message_gate.message_gate_proj.weight"
                if down_k in sk_tensors and gain_k in sk_tensors:
                    w_dn = sk_tensors[down_k].float()
                    w_gn = sk_tensors[gain_k].float()
                    if int(w_dn.shape[-1]) == 2 * d_hidden:
                        # Exact `Inkling2LoopMessageGate.forward`:
                        # `cat([UnweightedRMSNorm(hidden_states), UnweightedRMSNorm(message)], dim=-1) -> down_proj -> tanh(message_gate_proj)`
                        gate_in = torch.cat(
                            [_apply_rmsnorm(h_cur, None), _apply_rmsnorm(msg_c, None)],
                            dim=-1,
                        )
                        lat = gate_in @ w_dn.T
                        gate_c = torch.tanh(lat @ w_gn.T)
                    else:
                        lat = _apply_rmsnorm(h_cur, None) @ w_dn.T
                        gate_c = torch.tanh(lat @ w_gn.T)
                    gated_m = gate_c * msg_c
                    msg_gate_norms[v_row, :, ch_i] = gated_m.norm(dim=-1)
                else:
                    msg_gate_norms[v_row, :, ch_i] = msg_c.norm(dim=-1)

    msg_source = "skeleton_message_attn_res_and_controllers" if has_skeleton_msg else "unavailable_no_skeleton"

    # ── 4. Router top-8 indices (`255 -> -1`, sorted descending by weight) & 2-hop receptor ──
    router_topk_idx = torch.full((n_visits, n_toks, 8), -1, dtype=torch.int32)
    router_tau8_48 = torch.zeros((n_visits, n_toks, 8), dtype=torch.float32)
    router_observed = torch.zeros((n_visits, n_toks), dtype=torch.bool)
    if expert_path.is_file():
        ef_tbl = pq.read_table(expert_path)
        ef_cols = set(ef_tbl.column_names)
        scalar_pairs: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for ef_row in ef_tbl.to_pylist():
            aid, v_step = int(ef_row["anchor_id"]), int(ef_row["visit_idx"])
            if aid not in anchor_to_col or v_step not in step_to_row:
                continue
            r_i, c_i = step_to_row[v_step], anchor_to_col[aid]
            if "top8_ids" in ef_cols and "top8_weights" in ef_cols:
                router_observed[r_i, c_i] = True
                pairs = sorted(
                    (
                        (int(eid), float(ew))
                        for eid, ew in zip(list(ef_row["top8_ids"])[:8], list(ef_row["top8_weights"])[:8])
                        if int(eid) != D1_PAD_EXPERT_ID_U8 and int(eid) >= 0
                    ),
                    key=lambda kv: (-kv[1], kv[0]),
                )
                for k_i, (eid_int, ew_f) in enumerate(pairs):
                    router_topk_idx[r_i, c_i, k_i] = eid_int
                    router_tau8_48[r_i, c_i, k_i] = ew_f
            elif "expert_id" in ef_cols and "gate_weight" in ef_cols:
                router_observed[r_i, c_i] = True
                eid_int = int(ef_row["expert_id"])
                if eid_int != D1_PAD_EXPERT_ID_U8 and eid_int >= 0:
                    scalar_pairs.setdefault((r_i, c_i), []).append((eid_int, float(ef_row["gate_weight"])))
        for (r_i, c_i), sp in scalar_pairs.items():
            for k_i, (eid_int, ew_f) in enumerate(sorted(sp, key=lambda kv: (-kv[1], kv[0]))[:8]):
                router_topk_idx[r_i, c_i, k_i] = eid_int
                router_tau8_48[r_i, c_i, k_i] = ew_f
        router_source = "expert_fires.parquet" if bool(router_observed.any().item()) else "expert_fires.parquet(empty)"
    elif skeleton_dict is not None:
        # Reconstruct router top-8 directly from `mlp.gate.weight` when `expert_fires.parquet` is absent:
        for v_row, v_step in enumerate(visit_steps):
            l_idx = _visit_to_layer_idx(v_step)
            gw_k = f"model.layers.{l_idx}.mlp.gate.weight"
            gb_k = f"model.layers.{l_idx}.mlp.gate.e_score_correction_bias"
            ln_k = f"model.layers.{l_idx}.post_attention_layernorm.weight"
            if gw_k in sk_tensors:
                x_n = _apply_rmsnorm(z_pre_mlp_48[v_row], sk_tensors.get(ln_k))
                scores = torch.sigmoid(x_n @ sk_tensors[gw_k].float().T)
                ranked = scores + (sk_tensors[gb_k].float().unsqueeze(0) if gb_k in sk_tensors else 0.0)
                k_r = min(8, int(scores.shape[-1]))
                top_idx = torch.topk(ranked, k=k_r, dim=-1).indices
                top_w = torch.gather(scores, -1, top_idx)
                router_topk_idx[v_row, :, :k_r] = top_idx.to(torch.int32)
                router_tau8_48[v_row, :, :k_r] = top_w.to(torch.float32)
                router_observed[v_row, :] = True
        router_source = "skeleton_mlp_gate"
    else:
        router_source = "empty_default"

    # Compute 2-hop `SoftcappedSwiGLU(4, 25)` + `ShortConv(k=4)` upstream receptor profile into the
    # peak-`|DLA|` MoE/router visit per token:
    receptor_visit_48 = torch.zeros((n_visits, n_toks), dtype=torch.float32)
    for col_i in range(n_toks):
        peak_v_row = int(torch.argmax(dla_mlp_48[:, col_i].abs()).item()) if n_visits > 0 else 0
        peak_v_step = visit_steps[peak_v_row]
        peak_l = _visit_to_layer_idx(peak_v_step)
        gw_k = f"model.layers.{peak_l}.mlp.gate.weight"
        ln_k = f"model.layers.{peak_l}.post_attention_layernorm.weight"
        sc_k = f"model.layers.{peak_l}.post_mlp_convolution.conv1d.weight"
        top0_exp = int(router_topk_idx[peak_v_row, col_i, 0].item())
        if gw_k in sk_tensors and 0 <= top0_exp < int(sk_tensors[gw_k].shape[0]):
            w_gate_dir = sk_tensors[gw_k].float()[top0_exp]
        else:
            w_gate_dir = F.normalize(z_pre_mlp_48[peak_v_row, col_i], dim=-1, eps=1e-8)
        w_up_dir = F.normalize(hidden_48[peak_v_row, col_i] - z_pre_mlp_48[peak_v_row, col_i], dim=-1, eps=1e-8)
        if float(w_up_dir.norm().item()) < 1e-6:
            w_up_dir = u_dla_tok[col_i]
        rec_info = compute_softcapped_swiglu_2hop_receptor(
            z_pre_mlp=z_pre_mlp_48[peak_v_row, col_i],
            w_gate_col=w_gate_dir,
            w_up_col=w_up_dir,
            w_down_col=u_dla_tok[col_i],
            norm_weight=sk_tensors.get(ln_k),
            post_mlp_conv_weight=sk_tensors.get(sc_k),
            u_dla=u_dla_tok[col_i],
        )
        u_rec_col = rec_info["u_receptor"].to(step_delta.device)
        for up_row in range(peak_v_row + 1):
            receptor_visit_48[up_row, col_i] = float(torch.dot(step_delta[up_row, col_i], u_rec_col).item())

    # D1 records mass per span. Separate Task Spec (`clauses 0..1`) from Harness Boilerplate (`clauses 2+`).
    global_gqa_span_attn = global_gqa_span_observed = None
    global_gqa_harness_attn = global_gqa_harness_observed = None
    span_columns = {"self_prev_edits": 1, "live_traceback": 2, "sink": 3}
    if attn_path.is_file():
        span_rows: list[tuple[int, int, int, int, float]] = []
        harness_rows: list[tuple[int, int, int, float]] = []
        for row in pq.read_table(attn_path).to_pylist():
            anchor, visit, kind = int(row["anchor_id"]), int(row["visit_idx"]), str(row["span_kind"])
            if anchor not in anchor_to_col or visit not in GLOBAL_GQA_VISITS:
                continue
            v_i, h_i, a_col, mass = GLOBAL_GQA_VISITS.index(visit), int(row["head_id"]), anchor_to_col[anchor], float(row["attn_mass"])
            clause_idx = _parse_clause_span_index(kind)
            if clause_idx is not None:
                if clause_idx < 2:
                    span_rows.append((v_i, h_i, a_col, 0, mass))
                else:
                    harness_rows.append((v_i, h_i, a_col, mass))
            elif kind in span_columns:
                span_rows.append((v_i, h_i, a_col, span_columns[kind], mass))
        if span_rows or harness_rows:
            n_heads = max([h for _, h, _, _, _ in span_rows] + [h for _, h, _, _ in harness_rows]) + 1
            shape = (len(GLOBAL_GQA_VISITS), n_heads, n_toks, 4)
            global_gqa_span_attn = torch.zeros(shape, dtype=torch.float32)
            global_gqa_span_observed = torch.zeros(shape, dtype=torch.bool)
            for visit_idx, head, anchor_col, span_col, mass in span_rows:
                cell = (visit_idx, head, anchor_col, span_col)
                global_gqa_span_attn[cell] += mass
                global_gqa_span_observed[cell] = True
            if harness_rows:
                h_shape = (len(GLOBAL_GQA_VISITS), n_heads, n_toks)
                global_gqa_harness_attn = torch.zeros(h_shape, dtype=torch.float32)
                global_gqa_harness_observed = torch.zeros(h_shape, dtype=torch.bool)
                for visit_idx, head, anchor_col, mass in harness_rows:
                    h_cell = (visit_idx, head, anchor_col)
                    global_gqa_harness_attn[h_cell] += mass
                    global_gqa_harness_observed[h_cell] = True
    l23_source = ("attn_spans.parquet@v47" if global_gqa_span_observed is not None
                  and global_gqa_span_observed[-1].any() else "unavailable")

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
        "msg_beta23": msg_beta23,
        "router_topk_idx": router_topk_idx,
        "router_tau8_48": router_tau8_48,
        "router_observed": router_observed,
        "block_alpha": block_alpha,
        "outlier_rms_topk_coords": outlier_rms_topk_coords,
        "outlier_rms_topk_traj": outlier_rms_topk_traj,
        "unforced_token_mask": unforced_token_mask,
        "mid_knew_late_overwrote": mid_knew_late_overwrote,
        "receptor_visit_48": receptor_visit_48,
    }
    if global_gqa_span_attn is not None:
        tensors["global_gqa_span_attn"] = global_gqa_span_attn
        tensors["global_gqa_span_observed"] = global_gqa_span_observed
    if global_gqa_harness_attn is not None:
        tensors["global_gqa_harness_attn"] = global_gqa_harness_attn
        tensors["global_gqa_harness_observed"] = global_gqa_harness_observed
    if cap_lm_tids is not None and cap_lm_rows is not None:
        tensors["d1_captured_lm_head_token_ids"] = cap_lm_tids
        tensors["d1_captured_lm_head_rows"] = cap_lm_rows.to(torch.bfloat16)

    for t_name, t_val in tensors.items():
        if not torch.isfinite(t_val.float()).all():
            raise ValueError(f"Non-finite values encountered in reconstructed D1 tensor {t_name!r}")

    _validate_visit48_bundle_shapes(tensors, token_ids=token_ids, token_pieces=token_pieces, visit_steps=visit_steps)

    model_id = str(st_meta.get("model_id", "thinkingmachines/Inkling-2-Mini"))
    from .provenance import manifest_identity
    identity = manifest_identity(verified_gen, sel_ids)
    out_meta = {
        **st_meta,
        **({"cartridge_sha256": identity.digest} if identity.digest is not None else {}),
        **({"cartridge_path": identity.path} if identity.path is not None else {}),
        "source_bundle_format": st_meta.get("schema_version", "portia-exo-bundle-v2.3"),
        "source_bundle_dir": str(root),
        "pinned_bundle_dir": str(pinned_dir),
        "anchor_selection_mode": selection_mode,
        "selected_anchor_ids_json": json.dumps(sel_ids),
        "tok_indices_json": json.dumps(list(tok_indices)),
        "skeleton_path": resolved_skeleton_path,
        "hidden_48_source": hidden_source,
        "z_pre_mlp_source": z_source,
        "coda_lens_source": coda_source,
        "coda_top_k_available": "false" if coda_lens_mode == "unavailable_no_skeleton" else "true",
        "dla_source": dla_source,
        "atp_source": "step_delta_dla_projection" if coda_lens_mode != "unavailable_no_skeleton" else "unavailable_no_skeleton",
        "msg_gate_source": msg_source,
        "router_source": router_source,
        "router_observed_any": "true" if bool(router_observed.any().item()) else "false",
        "block_alpha_source": block_source,
        "l23_attn_source": l23_source,
        "attn_spans_available": "true" if global_gqa_span_attn is not None else "false",
        "mid_knew_late_overwrote_count": str(int(mid_knew_late_overwrote.sum().item())),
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
        tok_indices=tok_indices,
        metadata=out_meta,
        anchor_rows=tuple(selected_rows),
    )


def load_visit48_sidecar(
    path: Path | str | Any,
    *,
    anchor_ids: Sequence[int] | None = None,
    episode_id: str | None = None,
    turn_id: int | None = None,
    top_k_coda: int = 5,
    skeleton_path: Path | str | None = None,
    require_skeleton: bool = False,
) -> Visit48SidecarBundle:
    """Load a `portia-inkling-visit48-v1` `.safetensors` sidecar OR auto-dispatch a `D1` bundle."""
    from safetensors import safe_open

    from inkling_lab.bundle_io import BundlePaths, GENERATION_MANIFEST_FILENAME, VerifiedBundleGeneration

    if isinstance(path, (BundlePaths, VerifiedBundleGeneration)):
        return load_visit48_from_d1_bundle(
            path, anchor_ids=anchor_ids, episode_id=episode_id, turn_id=turn_id,
            top_k_coda=top_k_coda, skeleton_path=skeleton_path, require_skeleton=require_skeleton,
        )

    sidecar_path = Path(path)
    if sidecar_path.is_dir():
        if (
            (sidecar_path / "current").is_symlink()
            or (sidecar_path / "anchors.parquet").is_file()
            or (sidecar_path / GENERATION_MANIFEST_FILENAME).is_file()
        ):
            return load_visit48_from_d1_bundle(
                sidecar_path, anchor_ids=anchor_ids, episode_id=episode_id, turn_id=turn_id,
                top_k_coda=top_k_coda, skeleton_path=skeleton_path, require_skeleton=require_skeleton,
            )
        raise FileNotFoundError(
            f"Directory {sidecar_path} does not contain both anchors.parquet and states.safetensors"
        )

    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Visit48 sidecar file not found: {sidecar_path}")

    if sidecar_path.name == "anchors.parquet":
        return load_visit48_from_d1_bundle(
            sidecar_path.parent, anchor_ids=anchor_ids, episode_id=episode_id, turn_id=turn_id,
            top_k_coda=top_k_coda, skeleton_path=skeleton_path, require_skeleton=require_skeleton,
        )

    tensors: dict[str, Any] = {}
    with safe_open(str(sidecar_path), framework="pt", device="cpu") as reader:
        meta = dict(reader.metadata() or {})
        schema_ver = str(meta.get("schema_version", ""))
        if (
            schema_ver != PORTIA_INKLING_VISIT48_SCHEMA_V1
            and sidecar_path.name == "states.safetensors"
            and (sidecar_path.parent / "anchors.parquet").is_file()
        ):
            return load_visit48_from_d1_bundle(
                sidecar_path.parent,
                anchor_ids=anchor_ids,
                episode_id=episode_id,
                turn_id=turn_id,
                top_k_coda=top_k_coda,
                skeleton_path=skeleton_path,
                require_skeleton=require_skeleton,
            )
        for key in reader.keys():
            tensors[key] = reader.get_tensor(key)

    if schema_ver != PORTIA_INKLING_VISIT48_SCHEMA_V1:
        raise ValueError(
            f"Unsupported visit48 sidecar schema_version {schema_ver!r}; expected {PORTIA_INKLING_VISIT48_SCHEMA_V1!r}"
        )

    token_ids = tuple(int(x) for x in json.loads(meta.get("token_ids_json", "[]")))
    token_pieces = tuple(str(x) for x in json.loads(meta.get("token_pieces_json", "[]")))
    visit_steps = tuple(int(x) for x in json.loads(meta.get("visit_steps_json", "[]")))
    tok_indices = tuple(
        int(x)
        for x in json.loads(meta.get("tok_indices_json", json.dumps(list(range(len(token_ids))))))
    )
    model_id = str(meta.get("model_id", "thinkingmachines/Inkling-2-Mini"))
    coda_lens_mode = str(meta.get("coda_lens_mode", "legacy_norm_lm_head"))
    try:
        first_unforced_locus = int(meta.get("first_unforced_locus", "-1"))
    except ValueError:
        first_unforced_locus = -1

    if "mid_knew_late_overwrote" not in tensors and "coda_top_logits" in tensors:
        top_l = tensors["coda_top_logits"].float()
        m_grid = (top_l[..., 0] - top_l[..., 1]) if int(top_l.shape[-1]) > 1 else top_l[..., 0]
        tensors["mid_knew_late_overwrote"] = _compute_mid_knew_late_overwrote(m_grid, visit_steps)
    if "router_observed" not in tensors and "router_topk_idx" in tensors:
        tensors["router_observed"] = tensors["router_topk_idx"][..., 0] >= 0

    if "l23_clause_attn" not in tensors:
        raise ValueError("Visit48 sidecar missing required tensor l23_clause_attn")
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
        tok_indices=tok_indices,
        metadata={str(k): str(v) for k, v in meta.items()},
    )
