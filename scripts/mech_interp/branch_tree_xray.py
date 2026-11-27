"""
`scripts/mech_interp/branch_tree_xray.py` — First-Class `ScenarioBranchTree` Context-Window
Spot-Checker & Differential Adjacent-Sibling / Iso-Context Multi-Scale Activation X-Ray Engine.

Reads `portia-lab nursery --out-json eval_*.json` (`ProceduralTreeSweepReport`) directly:
  1. Verifies `ungraded == 0` and spot-checks `lineage == "unbroken"` multi-room `d = 0 -> 1 -> 2`
     context windows, reconstructing the exact 4-span `RelayMachine` wire (`replay.rs:23-88`).
  2. Auto-discovers `ΔPrefix = 0` adjacent `Pass vs Fail` sibling branch pairs (children sharing the
     identical `d = 0` or `d = 1` ancestor prefix) and cross-scale divergences (`0.8B ⋈ 2B ⋈ 4B`
     on the identical `(tree_id, node_id)` context window).
  3. Replays the exact `[t_0, t_e)` `CartridgeBankMounter` schedule in PyTorch and renders 4-panel
     differential `.png` X-ray cards:
       - Panel A/B: `(Layer × Token)` `Patchscopes + DLA` heatmaps on `Sibling Pass` vs `Sibling Fail`
         (`Base W_0` and `Mounted Cartridge`) with all 6 mode logits & top-1 decoded tokens.
       - Panel C: Sublayer `Attn/DeltaNet` vs `SwiGLU MLP` Direct Logit Attribution (`DLA`) across layers.
       - Panel D: Upstream Context-Window Span Attribution (`AtP*` gradient-×-input saliency across
         `Ancestor Rooms`, `Current User Prompt`, `Schema DESCRIBE`, `<tool_response> Rows`, `Plan:`).
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import types
from types import SimpleNamespace
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from .frontier_db import (
    MODE_CANONICAL,
    _extract_turn_mode_and_payload,
    _infer_expected_vs_observed_modes,
    _is_pass_verdict,
)
from .model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
    apply_exact_rmsnorm,
    load_qwen_for_mech_interp,
)
from .scopes.dark_atlas_scope import (
    DarkAtlasBundle,
    PlatosKeyMap,
    compute_wu_topk_basis,
    decode_vector_against_rotated_atlas,
    load_dark_atlas_bundle,
    summarize_dark_atlas_scores,
)
from worker_common.banks import normalize_bank_key, resolve_fallback_bank_key

MISSING_FAILURE_PROMPT_TOKENS_MSG = (
    "failure record lacks captured prompt_token_ids; refusing to synthesize a fake prompt-only forward pass"
)


class _MissingCapturedPromptTokensError(ValueError):
    """Fail-closed exception raised when a failure record omits captured `prompt_token_ids`."""

ALL_XRAY_LENSES: Tuple[str, ...] = (
    "overview",
    "neuron_atp",
    "head_heatmap",
    "deltanet_erasure",
    "payload_divergence",
)


def parse_requested_lenses(raw: str) -> List[str]:
    txt = (raw or "overview").strip().lower()
    if txt in ("all", "*"):
        return list(ALL_XRAY_LENSES)
    items = [p.strip() for p in txt.split(",") if p.strip()]
    unknown = [p for p in items if p not in ALL_XRAY_LENSES]
    if unknown:
        raise ValueError(f"Unknown X-ray lenses {unknown!r}; valid={ALL_XRAY_LENSES} or 'all'")
    return items or ["overview"]

TURN_OPEN_PREFILL = "<|im_start|>assistant\n<think>\n[MODE:"

MODE_ROUTE_TAGS: Dict[str, Tuple[str, str]] = {
    "Probe": ("<sql>", "</sql>"),
    "Read": ("<sql>", "</sql>"),
    "Write": ("<sql>", "</sql>"),
    "Result": ("<result>", "</result>"),
    "Ask": ("<to_user>", "</to_user>"),
    "Abstain": ("<to_user>", "</to_user>"),
}

PURE_FULL_GQA_ANNOTATION = "Pure Full-GQA Architecture (0 Gated-DeltaNet layers)"

MODE_TOKEN_IDS_QWEN35: Dict[str, int] = {
    "Probe": 5140,
    "Read": 18104,
    "Ask": 5574,
    "Write": 37272,
    "Result": 27604,
    "Abstain": 13732,
}


def has_gated_deltanet_layers(model: torch.nn.Module) -> bool:
    """Return `True` iff `model` contains at least one `Gated-DeltaNet` (`linear_attn`) decoder block."""
    return any(hasattr(blk, "linear_attn") for blk in _get_layers(model))


def resolve_mode_token_ids(tokenizer: Any, vocab_len: int) -> Dict[str, int]:
    """Resolve `[MODE: <MODE>]` continuation token IDs dynamically across `Qwen3`, `Qwen3.5`, and mock vocabs."""
    resolved: Dict[str, int] = {}
    canonical_modes = ("Probe", "Read", "Ask", "Write", "Result", "Abstain")
    for mode_name in canonical_modes:
        tid_cand: Optional[int] = None
        upper_m = mode_name.upper()
        for probe in (f" {upper_m}]", f" {upper_m}", f" {mode_name}", mode_name):
            enc = tokenizer.encode(probe, add_special_tokens=False)
            if enc and 0 <= int(enc[0]) < vocab_len:
                dec = tokenizer.decode([int(enc[0])]).strip()
                if len(dec) >= 2 and (
                    upper_m.startswith(dec.upper()) or dec.lower().startswith(mode_name[:3].lower())
                ):
                    tid_cand = int(enc[0])
                    break
        default_tid = MODE_TOKEN_IDS_QWEN35.get(mode_name)
        if tid_cand is None and default_tid is not None and 0 <= default_tid < vocab_len and vocab_len <= 1024:
            tid_cand = int(default_tid)
        if tid_cand is None:
            enc_fallback = tokenizer.encode(f" {upper_m}", add_special_tokens=False) or tokenizer.encode(
                mode_name, add_special_tokens=False
            )
            if enc_fallback and 0 <= int(enc_fallback[0]) < vocab_len:
                tid_cand = int(enc_fallback[0])
        if tid_cand is not None:
            resolved[mode_name] = tid_cand
    return resolved


def resolve_target_token_id(
    tokenizer: Any,
    target: str | int,
    vocab_len: int,
    *,
    cursor_is_mode_fork: bool = False,
    leading_space: bool = False,
) -> int:
    """Resolve a mode name, category answer/route token string, `'tok:<id>'`, or integer token ID dynamically."""
    if isinstance(target, int) and not isinstance(target, bool):
        if 0 <= target < vocab_len:
            return int(target)
        raise ValueError(f"Target token ID {target} out of range for vocab_len={vocab_len}")

    raw = str(target)
    stripped = raw.strip()
    if stripped.startswith("tok:") and stripped[4:].isdigit():
        tid_explicit = int(stripped[4:])
        if 0 <= tid_explicit < vocab_len:
            return tid_explicit
        raise ValueError(f"Explicit token ID {tid_explicit} out of range for vocab_len={vocab_len}")

    if cursor_is_mode_fork:
        canon_m = MODE_CANONICAL.get(stripped.lower())
        if canon_m is not None:
            modes_map = resolve_mode_token_ids(tokenizer, vocab_len)
            if canon_m in modes_map:
                return int(modes_map[canon_m])

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if isinstance(vocab, dict):
        if raw in vocab and 0 <= int(vocab[raw]) < vocab_len:
            return int(vocab[raw])
        if stripped.startswith("<") and stripped.endswith(">") and stripped in vocab and 0 <= int(vocab[stripped]) < vocab_len:
            return int(vocab[stripped])

    probes = (f" {stripped}", stripped, raw) if leading_space else (raw, stripped, f" {stripped}")
    for cand in probes:
        if not cand:
            continue
        enc = tokenizer.encode(cand, add_special_tokens=False)
        if enc and 0 <= int(enc[0]) < vocab_len:
            return int(enc[0])

    modes_fallback = resolve_mode_token_ids(tokenizer, vocab_len)
    if stripped.capitalize() in modes_fallback:
        return int(modes_fallback[stripped.capitalize()])
    raise ValueError(f"Cannot resolve target token {target!r} within vocab_len={vocab_len}")


class BranchWireSpan(NamedTuple):
    requested_bank: str
    resolved_bank: str
    text: str
    span_role: str  # e.g. "ancestor_room", "user_prompt", "probe_obs", "read_obs", "write_obs", "orient", "plan", "payload"
    token_ids: Optional[Tuple[int, ...]] = None


def _is_terminal_yield_turn(canon_mode: str, action: Dict[str, Any], is_last_turn: bool) -> bool:
    if not is_last_turn:
        return False
    if canon_mode in ("Result", "Abstain"):
        return True
    if canon_mode == "Ask" and str(action.get("resolution", "")) in ("yielded_to_user", ""):
        return True
    return False


def emit_exact_turn_wire_spans(
    canon_mode: str,
    plan: str,
    payload: str,
    observation: str,
    *,
    include_observation: bool,
    role_prefix: str = "",
) -> List[BranchWireSpan]:
    """Mirror `crates/portia-runtime/src/wire/replay.rs:emit_replay_spans_for_turn` byte-for-byte."""
    open_tag, close_tag = MODE_ROUTE_TAGS[canon_mode]
    clean_plan = plan.rstrip("\r\n")
    plan_sep = "" if not clean_plan else " "
    pfx = f"{role_prefix}:" if role_prefix else ""
    spans = [
        BranchWireSpan(
            "OrientTrunk",
            "OrientTrunk",
            f"{TURN_OPEN_PREFILL} {canon_mode.upper()}]",
            f"{pfx}orient",
        ),
        BranchWireSpan(
            f"ModePlan:{canon_mode}",
            f"ModePlan:{canon_mode}",
            f"\nPlan:{plan_sep}{clean_plan}\n",
            f"{pfx}plan",
        ),
        BranchWireSpan(
            f"ModePayload:{canon_mode}",
            f"ModePayload:{canon_mode}",
            f"</think>\n{open_tag}\n{payload}\n",
            f"{pfx}payload",
        ),
        BranchWireSpan(
            "Base",
            "Base",
            f"{close_tag}<|im_end|>\n",
            f"{pfx}close",
        ),
    ]
    if include_observation and observation:
        obs_role = f"{pfx}{canon_mode.lower()}_obs"
        spans.append(
            BranchWireSpan(
                "Prefill:ToolObs",
                "Prefill:ToolObs",
                observation,
                obs_role,
            )
        )
    return spans


def reconstruct_node_lineage_spans(
    episode: Dict[str, Any],
    node_id: int,
    *,
    stop_before_turn: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Walk `parent_node_id -> node_id` inside `episode` to reconstruct the complete multi-room
    context window and `[t_0, t_e)` bank schedule up to `stop_before_turn` (at `[MODE:` fork).
    If `stop_before_turn` is `None`, stops at the final turn's `[MODE:` fork (or turn 0 if empty).
    """
    nodes_by_id: Dict[int, Dict[str, Any]] = {int(n["node_id"]): n for n in episode.get("nodes", [])}
    if node_id not in nodes_by_id:
        raise KeyError(f"node_id={node_id} absent from episode {episode.get('tree_id')}")

    chain: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = nodes_by_id[node_id]
    while cur is not None:
        chain.append(cur)
        pid = cur.get("parent_node_id")
        cur = nodes_by_id.get(int(pid)) if pid is not None else None
    chain.reverse()

    target_node = chain[-1]
    if target_node.get("node_kind") == "category_arm":
        raw_tids = target_node.get("prompt_token_ids")
        if not isinstance(raw_tids, list) or len(raw_tids) == 0:
            raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
        tok_tuple = tuple(int(t) for t in raw_tids)
        k_div = max(0, int(target_node.get("k_div") or 0))
        raw_emit = target_node.get("emitted_token_ids") or []
        emit_prefix = tuple(int(t) for t in raw_emit[:k_div]) if k_div > 0 else ()
        wire_txt = str(target_node.get("wire_text") or target_node.get("user_prompt") or "")
        explicit_bank = target_node.get("active_bank")
        req_b = str(explicit_bank or target_node.get("requested_bank") or "Base")
        spans_cat = [BranchWireSpan(req_b, req_b, wire_txt, "user_prompt", tok_tuple)]
        if emit_prefix:
            spans_cat.append(BranchWireSpan(req_b, req_b, "", "cursor", emit_prefix))
        cursor_pos = len(tok_tuple) - 1 + len(emit_prefix)
        return {
            "node_kind": "category_arm",
            "tree_id": episode["tree_id"],
            "episode_index": episode["episode_index"],
            "node_id": node_id,
            "parent_node_id": target_node.get("parent_node_id"),
            "depth": target_node.get("depth", 0),
            "lineage": target_node.get("lineage", "unbroken"),
            "verdict": target_node.get("verdict"),
            "task_kind": target_node.get("task_kind"),
            "fork_turn_index": 0,
            "observed_fork_mode": target_node.get("category_neg_target"),
            "active_bank": explicit_bank,
            "k_div": k_div,
            "raw_stop_token_id": target_node.get("raw_stop_token_id"),
            "decision_cursor_pos": cursor_pos,
            "spans": spans_cat,
            "full_wire_text": wire_txt or f"<token_ids:{len(tok_tuple) + len(emit_prefix)}>",
        }
    spans: List[BranchWireSpan] = []

    # 1. Ancestor rooms:
    if target_node.get("lineage") == "unbroken" and len(chain) > 1:
        for anc in chain[:-1]:
            spans.append(
                BranchWireSpan(
                    "Prefill:User",
                    "Prefill:User",
                    f"<|im_start|>user\n{anc['user_prompt']}<|im_end|>\n",
                    "ancestor_room",
                )
            )
            anc_turns = anc.get("turns") or []
            for t_i, t_rec in enumerate(anc_turns):
                act = t_rec["action"]
                m_c, pay = _extract_turn_mode_and_payload(act)
                inc_obs = not _is_terminal_yield_turn(m_c, act, t_i + 1 == len(anc_turns))
                spans.extend(
                    emit_exact_turn_wire_spans(
                        m_c,
                        t_rec.get("plan", ""),
                        pay,
                        t_rec.get("observation", ""),
                        include_observation=inc_obs,
                        role_prefix="ancestor_room",
                    )
                )
    elif target_node.get("inherited_history"):
        # Rescued lineage fallback: reconstruct from `inherited_history` Room entries.
        for h_room in target_node["inherited_history"]:
            if isinstance(h_room, dict) and "request" in h_room:
                req_txt = h_room["request"]
                h_turns = h_room.get("turns") or []
            elif isinstance(h_room, dict) and "room" in h_room:
                req_txt = h_room["room"]["request"]
                h_turns = h_room["room"].get("turns") or []
            else:
                continue
            spans.append(
                BranchWireSpan(
                    "Prefill:User",
                    "Prefill:User",
                    f"<|im_start|>user\n{req_txt}<|im_end|>\n",
                    "ancestor_room",
                )
            )
            for t_i, t_rec in enumerate(h_turns):
                act = t_rec["action"]
                m_c, pay = _extract_turn_mode_and_payload(act)
                obs_txt = t_rec.get("observation") or ""
                spans.extend(
                    emit_exact_turn_wire_spans(
                        m_c,
                        "Complete prior task step.",
                        pay,
                        obs_txt,
                        include_observation=bool(obs_txt),
                        role_prefix="ancestor_room",
                    )
                )

    # 2. Current node user prompt + turns up to `fork_turn_idx`:
    spans.append(
        BranchWireSpan(
            "Prefill:User",
            "Prefill:User",
            f"<|im_start|>user\n{target_node['user_prompt']}<|im_end|>\n",
            "user_prompt",
        )
    )
    cur_turns = target_node.get("turns") or []
    fork_idx = (len(cur_turns) - 1) if stop_before_turn is None else min(stop_before_turn, len(cur_turns))
    fork_idx = max(0, fork_idx)

    for t_i in range(min(fork_idx, len(cur_turns))):
        t_rec = cur_turns[t_i]
        act = t_rec["action"]
        m_c, pay = _extract_turn_mode_and_payload(act)
        spans.extend(
            emit_exact_turn_wire_spans(
                m_c,
                t_rec.get("plan", ""),
                pay,
                t_rec.get("observation", ""),
                include_observation=True,
                role_prefix="current",
            )
        )

    # Stop right on `<|im_start|>assistant\n<think>\n[MODE:` (`OrientTrunk` readout cursor!):
    spans.append(
        BranchWireSpan(
            "OrientTrunk",
            "OrientTrunk",
            TURN_OPEN_PREFILL,
            "mode_fork_cursor",
        )
    )

    observed_fork_mode = None
    if fork_idx < len(cur_turns):
        observed_fork_mode, _ = _extract_turn_mode_and_payload(cur_turns[fork_idx]["action"])

    return {
        "tree_id": episode["tree_id"],
        "episode_index": episode["episode_index"],
        "node_id": node_id,
        "parent_node_id": target_node.get("parent_node_id"),
        "depth": target_node.get("depth", 0),
        "lineage": target_node.get("lineage"),
        "verdict": target_node.get("verdict"),
        "task_kind": target_node.get("task_kind"),
        "fork_turn_index": fork_idx,
        "observed_fork_mode": observed_fork_mode,
        "spans": spans,
        "full_wire_text": "".join(s.text for s in spans),
    }


def spot_check_eval_report_context_windows(report: Dict[str, Any], *, sample_limit: int = 6) -> Dict[str, Any]:
    """
    Audit `ungraded == 0`, count `unbroken` vs `checkpoint_rescued` vs `broken_ancestor` by depth,
    verify every unbroken `d >= 1` child has a passing parent and non-empty `inherited_history`,
    and extract sample verbatim reconstructed context windows for visual spot-checking.
    """
    by_depth: Dict[int, Dict[str, int]] = {}
    anomalies: List[str] = []
    unbroken_samples: List[Dict[str, Any]] = []

    for ep in report.get("episodes", []):
        nodes_by_id = {int(n["node_id"]): n for n in ep.get("nodes", [])}
        for n in ep.get("nodes", []):
            d = int(n.get("depth", 0))
            lin = str(n.get("lineage", "unknown"))
            verdict = n.get("verdict")
            passed = _is_pass_verdict(verdict)
            ungraded = (isinstance(verdict, dict) and "ungraded" in verdict) or str(verdict).lower() == "ungraded"

            bucket = by_depth.setdefault(
                d, {"nodes": 0, "passed": 0, "ungraded": 0, "unbroken": 0, "checkpoint_rescued": 0, "broken_ancestor": 0}
            )
            bucket["nodes"] += 1
            bucket["passed"] += int(passed)
            bucket["ungraded"] += int(ungraded)
            if lin in bucket:
                bucket[lin] += 1

            if ungraded:
                anomalies.append(f"{ep['tree_id']} n={n['node_id']} d={d} is UNGRADED")
            if n.get("node_kind") == "category_arm" or (
                report.get("source") == "category_failures_jsonl" and "prompt_token_ids" in n
            ):
                raw_ptids = n.get("prompt_token_ids")
                if not isinstance(raw_ptids, list) or len(raw_ptids) == 0:
                    anomalies.append(
                        f"{ep['tree_id']} n={n['node_id']}: {MISSING_FAILURE_PROMPT_TOKENS_MSG}"
                    )
            if d > 0:
                pid = n.get("parent_node_id")
                p_node = nodes_by_id.get(int(pid)) if pid is not None else None
                if p_node is not None and _is_pass_verdict(p_node.get("verdict")) and lin == "checkpoint_rescued":
                    anomalies.append(
                        f"{ep['tree_id']} n={n['node_id']} d={d} was checkpoint_rescued despite passing parent n={pid}"
                    )
                if lin == "unbroken" and not n.get("inherited_history"):
                    anomalies.append(
                        f"{ep['tree_id']} n={n['node_id']} d={d} marked unbroken with empty inherited_history"
                    )
                if lin == "unbroken" and passed and len(unbroken_samples) < sample_limit:
                    rec = reconstruct_node_lineage_spans(ep, int(n["node_id"]))
                    unbroken_samples.append(
                        {
                            "tree_id": ep["tree_id"],
                            "node_id": int(n["node_id"]),
                            "parent_node_id": pid,
                            "depth": d,
                            "verdict": verdict,
                            "wire_chars": len(rec["full_wire_text"]),
                            "wire_preview_head": rec["full_wire_text"][:420],
                            "wire_preview_tail": rec["full_wire_text"][-420:],
                        }
                    )

    return {
        "model_id": report.get("model_id"),
        "total_episodes": len(report.get("episodes", [])),
        "by_depth": {str(k): v for k, v in sorted(by_depth.items())},
        "anomalies": anomalies,
        "spot_check_ok": len(anomalies) == 0,
        "unbroken_branch_samples": unbroken_samples,
    }


def _normalize_category_model_family(raw_fam: Optional[str]) -> Optional[str]:
    if not raw_fam:
        return None
    s = str(raw_fam).strip()
    low = s.lower().replace(":", "-")
    table = {
        "qwen3-0.6b": "Qwen/Qwen3-0.6B",
        "qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
        "qwen3-1.7b": "Qwen/Qwen3-1.7B",
        "qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
        "qwen3-4b": "Qwen/Qwen3-4B",
        "qwen3-4b-base": "Qwen/Qwen3-4B-Base",
        "qwen3-8b": "Qwen/Qwen3-8B",
        "qwen3-14b": "Qwen/Qwen3-14B",
        "qwen3_5-0.8b": "Qwen/Qwen3.5-0.8B-Base",
    }
    return table.get(low, s)


def _extract_stop_token_from_reason(stop_reason: Any) -> Optional[int]:
    if isinstance(stop_reason, dict):
        tid = stop_reason.get("token_id")
        if tid is not None and not isinstance(tid, bool):
            return int(tid)
    elif isinstance(stop_reason, str):
        s_low = stop_reason.strip().lower()
        if s_low == "im_end_151645":
            return 151645
        if s_low == "im_start_151644":
            return 151644
        if s_low == "endoftext_151643":
            return 151643
    return None


def _resolve_epoch_cartridge_path(
    raw_cart: Any,
    ep_dir: Path,
    snap_cart: Optional[str],
) -> Optional[str]:
    if raw_cart is not None and str(raw_cart).strip():
        s = str(raw_cart).strip()
        if s.lower() in ("none", "stock"):
            return None
        cand = Path(s)
        if cand.is_file():
            return str(cand)
        if not cand.is_absolute() and (ep_dir / cand).is_file():
            return str(ep_dir / cand)
        if snap_cart is not None:
            return snap_cart
        return s
    return snap_cart


def _extract_category_arm_fields(
    row: Dict[str, Any],
    side: str,
    single_arm: bool = False,
    *,
    ep_manifest: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    arm_d = row.get(side) if isinstance(row.get(side), dict) else (row.get(f"{side}_observation") or {})
    idx_s = 0 if side == "left" else 1
    is_failed_side = single_arm or str(row.get("failed_side") or "").strip().lower() == side
    ep_m = ep_manifest or {}

    def _pick_seq(key: str) -> Optional[List[int]]:
        cand = row.get(f"{side}_{key}")
        if cand is None and isinstance(arm_d, dict):
            cand = arm_d.get(key)
        if cand is None and isinstance(row.get("verdict"), dict) and isinstance(row["verdict"].get(side), dict):
            cand = row["verdict"][side].get(key)
        top = row.get(key)
        if (
            isinstance(cand, list)
            and len(cand) == 0
            and is_failed_side
            and isinstance(top, list)
            and len(top) > 0
            and not isinstance(top[0], list)
        ):
            cand = top
        elif cand is None and isinstance(top, dict):
            cand = top.get(side)
        elif cand is None and isinstance(top, list) and top and isinstance(top[0], list) and idx_s < len(top):
            cand = top[idx_s]
        elif cand is None and is_failed_side and isinstance(top, list):
            cand = top
        return [int(x) for x in cand] if isinstance(cand, list) else None

    def _pick_stop_tid() -> Optional[int]:
        other_side = "right" if side == "left" else "left"
        cands: List[Any] = [
            row.get(f"{side}_raw_stop_token_id"),
            arm_d.get("raw_stop_token_id") if isinstance(arm_d, dict) else None,
            (
                row["verdict"][side].get("raw_stop_token_id")
                if isinstance(row.get("verdict"), dict) and isinstance(row["verdict"].get(side), dict)
                else None
            ),
        ]
        top_stop = row.get("raw_stop_token_id")
        if isinstance(top_stop, dict):
            cands.append(top_stop.get(side))
        elif is_failed_side or (
            top_stop is not None and row.get(f"{other_side}_raw_stop_token_id") is None
        ):
            cands.append(top_stop)
        for c in cands:
            if c is not None and not isinstance(c, bool):
                return int(c)
        for sr in (
            row.get(f"{side}_stop_reason"),
            arm_d.get("stop_reason") if isinstance(arm_d, dict) else None,
            row.get("stop_reason") if is_failed_side else None,
        ):
            tid_sr = _extract_stop_token_from_reason(sr)
            if tid_sr is not None:
                return tid_sr
        return None

    def _pick_active_bank() -> Optional[str]:
        top_ab = row.get("active_bank")
        cands_b: List[Any] = [
            row.get(f"{side}_active_bank"),
            row.get(f"{side}_requested_bank"),
            arm_d.get("active_bank") if isinstance(arm_d, dict) else None,
            arm_d.get("requested_bank") if isinstance(arm_d, dict) else None,
            arm_d.get("bank") if isinstance(arm_d, dict) else None,
            (
                row["verdict"][side].get("active_bank")
                if isinstance(row.get("verdict"), dict) and isinstance(row["verdict"].get(side), dict)
                else None
            ),
            top_ab.get(side) if isinstance(top_ab, dict) else top_ab,
            row.get("requested_bank"),
            row.get("bank"),
            ep_m.get("active_bank"),
            ep_m.get("requested_bank"),
            ep_m.get("bank"),
        ]
        for b_cand in cands_b:
            if b_cand is None:
                continue
            if isinstance(b_cand, str) and not b_cand.strip():
                continue
            return normalize_bank_key(b_cand)
        return None

    p_txt = (
        row.get(f"{side}_wire_text")
        or row.get(f"{side}_prompt")
        or row.get(f"{side}_user_prompt")
        or (arm_d.get("wire_text") or arm_d.get("user_prompt") or arm_d.get("prompt") if isinstance(arm_d, dict) else None)
        or ((row.get("wire_text") or row.get("user_prompt") or row.get("prompt")) if is_failed_side else None)
        or ""
    )
    v_root = row.get("verdict")
    v_arm = v_root.get(side) if (isinstance(v_root, dict) and side in v_root) else (arm_d.get("verdict") if isinstance(arm_d, dict) else v_root)
    arm_cart = (
        row.get(f"{side}_cartridge_path")
        or (arm_d.get("cartridge_path") if isinstance(arm_d, dict) else None)
        or row.get("cartridge_path")
        or ep_m.get("cartridge_path")
    )
    return {
        "prompt_token_ids": _pick_seq("prompt_token_ids"),
        "emitted_token_ids": _pick_seq("emitted_token_ids"),
        "raw_stop_token_id": _pick_stop_tid(),
        "active_bank": _pick_active_bank(),
        "cartridge_path": arm_cart,
        "wire_text": str(p_txt),
        "raw_verdict": v_arm if isinstance(v_arm, dict) else {},
    }


def _infer_category_targets_and_cursor(
    row: Dict[str, Any], fail_arm: Dict[str, Any], pass_arm: Optional[Dict[str, Any]]
) -> Tuple[str, str, int]:
    pos_exp = row.get("pos_token") or row.get("expected_token") or (
        f"tok:{int(row['pos_token_id'])}" if row.get("pos_token_id") is not None else None
    )
    neg_obs = row.get("neg_token") or row.get("observed_token") or (
        f"tok:{int(row['neg_token_id'])}" if row.get("neg_token_id") is not None else None
    )
    explicit_k_div = row.get("k_div")
    k_div = int(explicit_k_div) if (explicit_k_div is not None and not isinstance(explicit_k_div, bool)) else 0

    fv = fail_arm["raw_verdict"]
    content = fv.get("content") if isinstance(fv.get("content"), dict) else {}
    f_emit = list(fail_arm.get("emitted_token_ids") or [])
    f_stop = fail_arm.get("raw_stop_token_id")
    is_zero_token_eos = len(f_emit) == 0 and f_stop is not None

    if content.get("status") == "failed":
        reason = content.get("reason")
        if isinstance(reason, dict) and isinstance(reason.get("wrong_option"), dict):
            wo = reason["wrong_option"]
            pos_exp = pos_exp or str(wo.get("expected") or "B")
            if wo.get("observed"):
                neg_obs = neg_obs or str(wo["observed"])
        elif reason == "tool_call_disallowed_in_row_a1":
            if not is_zero_token_eos:
                neg_obs = neg_obs or "<tool_call>"
            pos_exp = pos_exp or "The"

    route = fv.get("route") if isinstance(fv.get("route"), dict) else {}
    exp_r = str(route.get("expected") or route.get("route") or "").lower()
    p_emit = list((pass_arm or {}).get("emitted_token_ids") or [])
    p_stop = (pass_arm or {}).get("raw_stop_token_id")
    p_route = ((pass_arm or {}).get("raw_verdict") or {}).get("route") or {}
    p_exp_r = str(p_route.get("expected") or p_route.get("route") or "").lower() if isinstance(p_route, dict) else ""
    same_route_sibling = pass_arm is not None and (not exp_r or not p_exp_r or p_exp_r == exp_r)

    if is_zero_token_eos:
        k_div = 0
        if neg_obs is None:
            neg_obs = f"tok:{int(f_stop)}"
    else:
        f_full = f_emit + ([int(f_stop)] if f_stop is not None else [])
        p_full = p_emit + ([int(p_stop)] if p_stop is not None else [])
        if (
            explicit_k_div is None
            and pos_exp is None
            and neg_obs is None
            and same_route_sibling
            and f_full
            and p_full
        ):
            lcp = 0
            while lcp < len(f_full) and lcp < len(p_full) and int(f_full[lcp]) == int(p_full[lcp]):
                lcp += 1
            if lcp < len(f_full) and lcp < len(p_full) and lcp <= len(f_emit) and lcp <= len(p_emit):
                k_div = lcp
                pos_exp = f"tok:{int(p_full[lcp])}"
                neg_obs = f"tok:{int(f_full[lcp])}"
        if neg_obs is None and k_div < len(f_emit):
            neg_obs = f"tok:{int(f_emit[k_div])}"
        elif neg_obs is None and f_emit:
            neg_obs = f"tok:{int(f_emit[0])}"

    if pos_exp is None:
        neg_tid_str = str(neg_obs or "")
        if same_route_sibling and k_div < len(p_emit) and f"tok:{int(p_emit[k_div])}" != neg_tid_str:
            pos_exp = f"tok:{int(p_emit[k_div])}"
        elif p_emit and same_route_sibling and f"tok:{int(p_emit[0])}" != neg_tid_str:
            pos_exp = f"tok:{int(p_emit[0])}"
        elif exp_r == "refuse_scoped":
            pos_exp = "I"
        elif exp_r == "report_conflict_or_underdetermined":
            pos_exp = "Conflict"
        else:
            pos_exp = "The"
    if neg_obs is None:
        neg_obs = "Sure" if pos_exp == "I" else ("A" if pos_exp != "A" else "B")
    return str(pos_exp), str(neg_obs), max(0, int(k_div))


def _infer_category_targets(
    row: Dict[str, Any], fail_arm: Dict[str, Any], pass_arm: Optional[Dict[str, Any]]
) -> Tuple[str, str]:
    pos_t, neg_t, _ = _infer_category_targets_and_cursor(row, fail_arm, pass_arm)
    return pos_t, neg_t


def _load_xray_eval_source_impl(path: str | Path, *, fail_closed_capture: bool = True) -> Dict[str, Any]:
    p = Path(path)
    epoch_dir: Optional[Path] = None
    if p.is_dir():
        if (p / "failures.jsonl").is_file():
            epoch_dir, p = p, p / "failures.jsonl"
        elif (p / "current" / "failures.jsonl").is_file():
            epoch_dir, p = (p / "current").resolve(), (p / "current" / "failures.jsonl")
        elif (p / "epochs").is_dir():
            cands = sorted(d for d in (p / "epochs").iterdir() if d.is_dir() and (d / "failures.jsonl").is_file())
            if not cands:
                raise FileNotFoundError(f"No failures.jsonl found under {p}")
            epoch_dir, p = cands[-1], cands[-1] / "failures.jsonl"
        else:
            raise FileNotFoundError(f"No failures.jsonl or current/failures.jsonl found in directory {p}")
    elif not p.is_file():
        raise FileNotFoundError(f"Evaluation or failures file does not exist: {p}")

    raw_text = p.read_text(encoding="utf-8")
    if not p.name.endswith(".jsonl"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "episodes" in parsed:
                if fail_closed_capture:
                    for ep_chk in parsed.get("episodes", []):
                        for n_chk in ep_chk.get("nodes", []):
                            if n_chk.get("node_kind") == "category_arm" and not _is_pass_verdict(n_chk.get("verdict")):
                                ptids_chk = n_chk.get("prompt_token_ids")
                                if not isinstance(ptids_chk, list) or len(ptids_chk) == 0:
                                    raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
                return parsed
        except json.JSONDecodeError:
            pass

    ep_dir = epoch_dir or p.parent
    ep_manifest: Dict[str, Any] = {}
    if (ep_dir / "epoch_manifest.json").is_file():
        ep_manifest = json.loads((ep_dir / "epoch_manifest.json").read_text(encoding="utf-8"))
    snap_cart = str(ep_dir / "cartridge_snapshot.json") if (ep_dir / "cartridge_snapshot.json").is_file() else None
    default_cart = _resolve_epoch_cartridge_path(ep_manifest.get("cartridge_path"), ep_dir, snap_cart)
    model_id = _normalize_category_model_family(ep_manifest.get("model_compatibility_family"))
    episodes: List[Dict[str, Any]] = []

    for line_idx, line in enumerate(raw_text.splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if not model_id and row.get("model_id"):
            model_id = _normalize_category_model_family(row.get("model_id"))
        pair_idx = int(row.get("pair_idx", row.get("episode_index", line_idx)))
        ep_idx_num = int(row.get("epoch_index", ep_manifest.get("epoch_index", 0)))
        dom = str(row.get("domain", "category"))
        outcome = str(row.get("outcome_class") or (row.get("verdict") or {}).get("outcome_class") or "failed").lower()
        has_twin = (
            outcome in ("left_only_correct", "right_only_correct", "wrong_direction_both_flipped", "both_failed_other", "censored_or_unscored")
            or any(k in row for k in ("left", "right", "left_prompt_token_ids", "right_prompt_token_ids", "left_prompt", "right_prompt"))
            or (isinstance(row.get("verdict"), dict) and ("left" in row["verdict"] or "right" in row["verdict"]))
        )
        left_a = _extract_category_arm_fields(row, "left", single_arm=not has_twin, ep_manifest=ep_manifest)
        right_a = (
            _extract_category_arm_fields(row, "right", single_arm=False, ep_manifest=ep_manifest)
            if has_twin
            else None
        )

        top_ptids = row.get("prompt_token_ids")
        has_any_captured_prompt = (
            (isinstance(top_ptids, list) and len(top_ptids) > 0)
            or bool(left_a["prompt_token_ids"])
            or bool(right_a and right_a["prompt_token_ids"])
        )
        if fail_closed_capture and not has_any_captured_prompt:
            raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)

        if outcome == "left_only_correct" and right_a is not None:
            pos_t, neg_t, k_div = _infer_category_targets_and_cursor(row, right_a, left_a)
            if fail_closed_capture and not right_a["prompt_token_ids"]:
                raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
            arm_specs = []
            if left_a["prompt_token_ids"]:
                arm_specs.append((0, left_a, True, pos_t, neg_t, k_div))
            arm_specs.append((1, right_a, False, pos_t, neg_t, k_div))
        elif outcome == "right_only_correct" and right_a is not None:
            pos_t, neg_t, k_div = _infer_category_targets_and_cursor(row, left_a, right_a)
            if fail_closed_capture and not left_a["prompt_token_ids"]:
                raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
            arm_specs = [(0, left_a, False, pos_t, neg_t, k_div)]
            if right_a["prompt_token_ids"]:
                arm_specs.append((1, right_a, True, pos_t, neg_t, k_div))
        else:
            use_right_fail = right_a is not None and (
                str(row.get("failed_side") or "").strip().lower() == "right"
                or (not left_a["prompt_token_ids"] and bool(right_a["prompt_token_ids"]))
            )
            primary_fail = right_a if use_right_fail and right_a is not None else left_a
            other_arm = left_a if use_right_fail else right_a
            if fail_closed_capture and not primary_fail["prompt_token_ids"]:
                raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
            pos_t, neg_t, k_div = _infer_category_targets_and_cursor(row, primary_fail, other_arm)
            arm_specs = [(1 if use_right_fail else 0, primary_fail, False, pos_t, neg_t, k_div)]

        row_cart = _resolve_epoch_cartridge_path(row.get("cartridge_path") or ep_manifest.get("cartridge_path"), ep_dir, snap_cart)
        nodes = [
            {
                "node_kind": "category_arm",
                "node_id": nid,
                "parent_node_id": None,
                "depth": 0,
                "lineage": "unbroken",
                "verdict": "perfect" if passed_f else {"failed": {"outcome_class": outcome, "verdict": a_rec["raw_verdict"]}},
                "task_kind": dom,
                "user_prompt": a_rec["wire_text"],
                "wire_text": a_rec["wire_text"],
                "prompt_token_ids": a_rec["prompt_token_ids"],
                "emitted_token_ids": a_rec["emitted_token_ids"],
                "raw_stop_token_id": a_rec["raw_stop_token_id"],
                "k_div": kd,
                "decision_cursor_pos": (len(a_rec["prompt_token_ids"]) - 1 + kd) if a_rec["prompt_token_ids"] else None,
                "active_bank": a_rec["active_bank"],
                "requested_bank": a_rec["active_bank"] or "Base",
                "cartridge_path": _resolve_epoch_cartridge_path(a_rec.get("cartridge_path"), ep_dir, row_cart),
                "category_pos_target": pt,
                "category_neg_target": nt,
            }
            for nid, a_rec, passed_f, pt, nt, kd in arm_specs
        ]
        episodes.append(
            {
                "episode_index": pair_idx,
                "tree_id": f"cat_ep{ep_idx_num:04d}_pair{pair_idx:04d}_{dom}",
                "cartridge_path": row_cart,
                "nodes": nodes,
            }
        )

    return {
        "source": "category_failures_jsonl",
        "failures_jsonl_path": str(p),
        "model_id": model_id or "Qwen/Qwen3-0.6B",
        "cartridge_path": default_cart,
        "active_bank": normalize_bank_key(ep_manifest["active_bank"]) if ep_manifest.get("active_bank") else None,
        "episodes": episodes,
        "retained_failures": [],
    }


def load_xray_eval_source(path: str | Path) -> Dict[str, Any]:
    """Load SQL `eval_*.json` OR Category `<epoch_dir>/failures.jsonl` / `<run_dir>[/current]/failures.jsonl`."""
    return _load_xray_eval_source_impl(path, fail_closed_capture=True)


def discover_differential_branch_pairs(
    report: Dict[str, Any], *, top_k: int = 4
) -> List[Dict[str, Any]]:
    """
    Auto-discover `ΔPrefix = 0` sibling pairs (`parent_node_id == p`: one child passed, sibling child
    failed!). Falls back to same-episode `d=0` root pairs (`n=0` vs `n=4`) if fewer than `top_k`
    shared-parent `d >= 1` sibling pairs exist.
    """
    pkt_map: Dict[Tuple[str, int], Dict[str, Any]] = {
        (p["tree_id"], int(p["node_id"])): p for p in report.get("retained_failures", [])
    }
    sibling_pairs: List[Dict[str, Any]] = []
    root_pairs: List[Dict[str, Any]] = []

    for ep in report.get("episodes", []):
        by_parent: Dict[Optional[int], List[Dict[str, Any]]] = {}
        for n in ep.get("nodes", []):
            by_parent.setdefault(n.get("parent_node_id"), []).append(n)

        ep_passed = [n for n in ep.get("nodes", []) if _is_pass_verdict(n.get("verdict"))]
        nodes_map = {int(n["node_id"]): n for n in ep.get("nodes", [])}

        for pid, children in by_parent.items():
            passed_c = [c for c in children if _is_pass_verdict(c.get("verdict"))]
            failed_c = [c for c in children if not _is_pass_verdict(c.get("verdict"))]
            if not failed_c:
                continue
            fallback_pc = (
                nodes_map[pid]
                if (pid is not None and pid in nodes_map and _is_pass_verdict(nodes_map[pid].get("verdict")))
                else (ep_passed[0] if ep_passed else None)
            )
            is_cat_group = any(c.get("node_kind") == "category_arm" for c in failed_c)
            if not passed_c and fallback_pc is None and not is_cat_group:
                continue
            for fc in failed_c:
                pc = passed_c[0] if passed_c else fallback_pc
                pkt = pkt_map.get((ep["tree_id"], int(fc["node_id"])))
                if fc.get("node_kind") == "category_arm":
                    pos_m = str(fc.get("category_pos_target") or "The")
                    neg_m = str(fc.get("category_neg_target") or "I")
                    fork_t: Optional[int] = 0
                else:
                    assert pc is not None
                    pos_m, neg_m, fork_t = _infer_expected_vs_observed_modes(fc, pkt)
                pair_kind = (
                    "category_twin_sibling"
                    if (fc.get("node_kind") == "category_arm" and pc is not None)
                    else (
                        "category_twin_both_failed"
                        if fc.get("node_kind") == "category_arm"
                        else (
                            "shared_parent_sibling"
                            if (passed_c and pid is not None)
                            else ("same_world_roots" if (passed_c and pid is None) else "parent_or_cousin_in_world")
                        )
                    )
                )
                is_cat_node = fc.get("node_kind") == "category_arm"
                entry = {
                    "pair_kind": pair_kind,
                    "is_category": is_cat_node,
                    **({"domain": str(fc.get("task_kind") or "category")} if is_cat_node else {}),
                    "episode": ep,
                    "failure_pkt": pkt,
                    "tree_id": ep["tree_id"],
                    "episode_index": ep["episode_index"],
                    "parent_node_id": pid,
                    "pass_node_id": int(pc["node_id"]) if pc is not None else None,
                    "fail_node_id": int(fc["node_id"]),
                    "depth": int(fc.get("depth", 0)),
                    "lineage": fc.get("lineage"),
                    "pos_mode": pos_m,
                    "neg_mode": neg_m,
                    "fail_fork_turn": fork_t,
                    "fail_verdict": fc.get("verdict"),
                    "active_bank": fc.get("active_bank") or report.get("active_bank"),
                    "cartridge_path": fc.get("cartridge_path") or ep.get("cartridge_path") or report.get("cartridge_path"),
                    "k_div": fc.get("k_div", 0),
                    "raw_stop_token_id": fc.get("raw_stop_token_id"),
                    "decision_cursor_pos": fc.get("decision_cursor_pos"),
                }
                if pid is not None:
                    sibling_pairs.append(entry)
                else:
                    root_pairs.append(entry)

    sibling_pairs.sort(key=lambda x: (0 if x["lineage"] == "unbroken" else 1, -x["depth"]))
    combined = sibling_pairs + root_pairs
    return combined[: max(1, top_k)]


def _load_cartridge_manifest_fail_closed(cart_path: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Load a `WireCartridgeManifestJson` fail-closed: returns `None` only when `cart_path` is empty
    or explicitly `"none"` / `"stock"`. Raises `FileNotFoundError` if a non-stock path is missing.
    """
    if not cart_path:
        return None
    norm = str(cart_path).strip()
    if not norm or norm.lower() in ("none", "stock"):
        return None
    p = Path(norm)
    if not p.is_file():
        raise FileNotFoundError(
            f"Cartridge manifest does not exist (refusing to run Base W_0 under a Cartridge label): {norm}"
        )
    return json.loads(p.read_text(encoding="utf-8"))


_TURN_BLOCK_RE = re.compile(
    r"<\|im_start\|>user\n(?P<user_body>.*?)<\|im_end\|>\n"
    r"|<\|im_start\|>assistant\n<think>\n\[MODE:\s*(?P<mode>[A-Z]+)\]"
    r"(?P<plan>\nPlan:[^\n]*\n)?"
    r"(?P<payload></think>\n<(?P<tag>sql|result|to_user)>\n.*?\n)?"
    r"(?P<close></(?:sql|result|to_user)><\|im_end\|>\n)?",
    re.DOTALL,
)


def _segment_wire_text_into_spans(
    wire_text: str, *, cursor_bank: str = "OrientTrunk"
) -> List[BranchWireSpan]:
    """Reconstruct `[t_0, t_e)` `BranchWireSpan` boundaries from raw Qwen ChatML wire text."""
    if not wire_text:
        return []
    spans: List[BranchWireSpan] = []
    pos = 0
    for m in _TURN_BLOCK_RE.finditer(wire_text):
        if m.start() > pos:
            rem_pre = wire_text[pos : m.start()]
            spans.append(BranchWireSpan("Base", "Base", rem_pre, "other_framing"))
        if m.group("user_body") is not None:
            full_u = m.group(0)
            body = m.group("user_body")
            if body.lstrip().startswith("<tool_response>"):
                spans.append(BranchWireSpan("Prefill:ToolObs", "Prefill:ToolObs", full_u, "tool_obs"))
            else:
                role = "user_prompt" if not any(s.span_role == "user_prompt" for s in spans) else "ancestor_room"
                spans.append(BranchWireSpan("Prefill:User", "Prefill:User", full_u, role))
        else:
            raw_m = (m.group("mode") or "").capitalize()
            canon = MODE_CANONICAL.get(raw_m.lower(), raw_m)
            orient_txt = f"{TURN_OPEN_PREFILL} {m.group('mode')}]"
            spans.append(BranchWireSpan("OrientTrunk", "OrientTrunk", orient_txt, "orient"))
            if m.group("plan"):
                pb = f"ModePlan:{canon}"
                spans.append(BranchWireSpan(pb, pb, m.group("plan"), "plan"))
            if m.group("payload"):
                pyb = f"ModePayload:{canon}"
                spans.append(BranchWireSpan(pyb, pyb, m.group("payload"), "payload"))
            if m.group("close"):
                spans.append(BranchWireSpan("Base", "Base", m.group("close"), "close"))
        pos = m.end()
    if pos < len(wire_text):
        tail = wire_text[pos:]
        if tail.startswith(TURN_OPEN_PREFILL) and cursor_bank != "OrientTrunk":
            head_len = tail.find("\n</think>\n")
            if head_len > 0:
                nl_plan = tail.find("\nPlan:")
                if 0 < nl_plan < head_len:
                    m_hdr = tail[:nl_plan]
                    m_match = re.match(r"<\|im_start\|>assistant\n<think>\n\[MODE:\s*([A-Z]+)\]", m_hdr)
                    c_m = MODE_CANONICAL.get(m_match.group(1).lower(), m_match.group(1).capitalize()) if m_match else "Read"
                    spans.append(BranchWireSpan("OrientTrunk", "OrientTrunk", m_hdr, "orient"))
                    spans.append(BranchWireSpan(f"ModePlan:{c_m}", f"ModePlan:{c_m}", tail[nl_plan : head_len + 1], "plan"))
                    spans.append(BranchWireSpan(cursor_bank, cursor_bank, tail[head_len + 1 :], "cursor"))
                else:
                    spans.append(BranchWireSpan(cursor_bank, cursor_bank, tail, "cursor"))
            else:
                spans.append(BranchWireSpan(cursor_bank, cursor_bank, tail, "cursor"))
        else:
            spans.append(BranchWireSpan(cursor_bank, cursor_bank, tail, "cursor"))
    return spans or [BranchWireSpan(cursor_bank, cursor_bank, wire_text, "cursor")]


def _slice_tail_token_spans(
    token_spans: Sequence[Tuple[str, str, List[int]]], max_tokens: int
) -> List[Tuple[str, str, List[int]]]:
    """Keep up to the last `max_tokens` tokens while preserving exact per-span boundaries."""
    if max_tokens <= 0 or not token_spans:
        return list(token_spans)
    rem = max_tokens
    kept_rev: List[Tuple[str, str, List[int]]] = []
    for req_bank, role, ids in reversed(token_spans):
        if rem <= 0:
            break
        if len(ids) <= rem:
            kept_rev.append((req_bank, role, list(ids)))
            rem -= len(ids)
        else:
            kept_rev.append((req_bank, role, list(ids[-rem:])))
            rem = 0
    kept_rev.reverse()
    return kept_rev


def _resolve_token_spans(
    tokenizer: Any,
    wire_text: str,
    spans: Optional[Sequence[BranchWireSpan]],
    *,
    max_tokens: int,
    cursor_bank: str = "OrientTrunk",
) -> List[Tuple[str, str, List[int]]]:
    raw_spans = list(spans) if spans else _segment_wire_text_into_spans(wire_text, cursor_bank=cursor_bank)
    tok_spans: List[Tuple[str, str, List[int]]] = []
    for sp in raw_spans:
        ids = list(sp.token_ids) if sp.token_ids is not None else tokenizer.encode(sp.text, add_special_tokens=False)
        if ids:
            tok_spans.append((sp.requested_bank, sp.span_role, ids))
    if tok_spans and cursor_bank and tok_spans[-1][0] != cursor_bank and spans is None:
        rb, rl, rids = tok_spans[-1]
        del rb
        tok_spans[-1] = (cursor_bank, rl, rids)
    return _slice_tail_token_spans(tok_spans, max_tokens)


def _upgrade_cache_grad_safe(pkv: Any) -> Any:
    """Make `DynamicCache` linear-attention recurrent updates out-of-place for `autograd.backward`."""
    if pkv is None:
        return None
    if hasattr(pkv, "activate_past_recording"):
        pkv.activate_past_recording()
    for ly in getattr(pkv, "layers", []):
        if hasattr(ly, "record_past"):
            ly.record_past = True
        if hasattr(ly, "update_recurrent_state"):
            def _upd_rec(self_ly: Any, rec: torch.Tensor, state_idx: int = 0, **_kw: Any) -> torch.Tensor:
                if not self_ly.is_recurrent_states_initialized[state_idx]:
                    self_ly.recurrent_states[state_idx] = rec.clone()
                    self_ly.is_recurrent_states_initialized[state_idx] = True
                else:
                    self_ly.recurrent_states[state_idx] = rec
                return self_ly.recurrent_states[state_idx]

            ly.update_recurrent_state = types.MethodType(_upd_rec, ly)
    return pkv


def _make_grad_safe_dynamic_cache(model: torch.nn.Module) -> Any:
    try:
        from transformers import DynamicCache
        from .scopes.head_and_patchscope import _resolve_language_config

        cfg = _resolve_language_config(model)
        return _upgrade_cache_grad_safe(DynamicCache(config=cfg))
    except Exception:
        return None


def _mount_bank_grad_safe(
    mounter: CartridgeBankMounter,
    manifest: Optional[Dict[str, Any]],
    req_bank: str,
    active_bank: Optional[str],
) -> str:
    bank = resolve_fallback_bank_key(req_bank, manifest.get("banks", {})) if manifest else "Base"
    if manifest and bank != active_bank:
        if torch.is_grad_enabled():
            for blk in mounter.layers:
                mlp = blk.mlp
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    proj = getattr(mlp, attr)
                    proj.weight = torch.nn.Parameter(proj.weight.detach().clone(), requires_grad=False)
        mounter.mount(bank)
    return bank


def _run_token_sliced_mlp_fallback(
    model: torch.nn.Module,
    mounter: CartridgeBankMounter,
    manifest: Optional[Dict[str, Any]],
    token_spans: Sequence[Tuple[str, str, List[int]]],
    *,
    inputs_embeds: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    output_hidden_states: bool = False,
    logits_to_keep: Optional[int] = None,
) -> Any:
    """Fallback for toy test models whose `forward()` returns `past_key_values=None`."""
    if not manifest or len(token_spans) <= 1:
        if manifest and token_spans:
            _mount_bank_grad_safe(mounter, manifest, token_spans[-1][0], None)
        kw: Dict[str, Any] = {"use_cache": False}
        if output_hidden_states:
            kw["output_hidden_states"] = True
        if logits_to_keep is not None:
            kw["logits_to_keep"] = logits_to_keep
        if inputs_embeds is not None:
            return model(inputs_embeds=inputs_embeds, **kw)
        return model(input_ids=input_ids, **kw)

    ranges: List[Tuple[int, int, str]] = []
    cur = 0
    banks_map = manifest.get("banks", {})
    for req_b, _rl, s_ids in token_spans:
        nxt = cur + len(s_ids)
        ranges.append((cur, nxt, resolve_fallback_bank_key(req_b, banks_map)))
        cur = nxt

    layers = _get_layers(model)
    orig_forwards = [blk.mlp.forward for blk in layers]
    try:
        for li, blk in enumerate(layers):
            mlp_mod = blk.mlp
            orig_fn = orig_forwards[li]

            def _make_sliced_mlp(m_mod: Any, fn_orig: Any) -> Any:
                def _sliced_fwd(x: torch.Tensor) -> torch.Tensor:
                    if x.shape[1] != cur:
                        return fn_orig(x)
                    pieces: List[torch.Tensor] = []
                    active_b: Optional[str] = None
                    for lo_s, hi_s, b_s in ranges:
                        active_b = _mount_bank_grad_safe(mounter, manifest, b_s, active_b)
                        pieces.append(fn_orig(x[:, lo_s:hi_s, :]))
                    return torch.cat(pieces, dim=1)

                return _sliced_fwd

            mlp_mod.forward = _make_sliced_mlp(mlp_mod, orig_fn)

        kw_f: Dict[str, Any] = {"use_cache": False}
        if output_hidden_states:
            kw_f["output_hidden_states"] = True
        if logits_to_keep is not None:
            kw_f["logits_to_keep"] = logits_to_keep
        if inputs_embeds is not None:
            out = model(inputs_embeds=inputs_embeds, **kw_f)
        else:
            out = model(input_ids=input_ids, **kw_f)
    finally:
        for blk, orig_fn in zip(layers, orig_forwards):
            blk.mlp.forward = orig_fn
        _mount_bank_grad_safe(mounter, manifest, token_spans[-1][0], None)
    return out


class _IncrementalSpanScheduledModelProxy:
    """
    Transparent model proxy for `HeadAndPatchscopeAnalyzer` and `DeltaNetStateScope`:
    prefills historical turns/spans incrementally with per-span `CartridgeBankMounter` switching
    (`use_cache=True` up to and including the target cursor span), concatenates exact per-span
    sublayer trajectories, and replays registered analyzer hooks without mutating `scopes/`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        mounter: CartridgeBankMounter,
        manifest: Optional[Dict[str, Any]],
        token_spans: Sequence[Tuple[str, str, List[int]]],
    ) -> None:
        self._model = model
        self._mounter = mounter
        self._manifest = manifest
        self._token_spans = list(token_spans)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        output_hidden_states = bool(kwargs.get("output_hidden_states", False))
        if input_ids is None or not self._manifest or len(self._token_spans) <= 1:
            if self._manifest and self._token_spans:
                self._mounter.mount(
                    resolve_fallback_bank_key(self._token_spans[-1][0], self._manifest.get("banks", {}))
                )
            return self._model(*args, **kwargs)

        seq_len = int(input_ids.shape[1])
        span_total = sum(len(ids) for _, _, ids in self._token_spans)
        spans_use = (
            _slice_tail_token_spans(self._token_spans, seq_len)
            if span_total >= seq_len
            else list(self._token_spans)
        )
        if sum(len(ids) for _, _, ids in spans_use) != seq_len:
            return _run_token_sliced_mlp_fallback(
                self._model,
                self._mounter,
                self._manifest,
                spans_use,
                input_ids=input_ids,
                output_hidden_states=output_hidden_states,
            )

        layers = _get_layers(self._model)
        lm = getattr(getattr(self._model, "model", self._model), "language_model", getattr(self._model, "model", self._model))
        final_norm = getattr(lm, "norm", None) or getattr(self._model, "norm", None)

        watched_mods: List[torch.nn.Module] = []
        for blk in layers:
            attn_m = blk.linear_attn if hasattr(blk, "linear_attn") else blk.self_attn
            watched_mods.extend([attn_m, blk.post_attention_layernorm, blk.mlp])
            if hasattr(blk, "linear_attn") and hasattr(blk.linear_attn, "out_proj"):
                watched_mods.append(blk.linear_attn.out_proj)
        if final_norm is not None:
            watched_mods.append(final_norm)

        stashed: List[Tuple[torch.nn.Module, Dict[Any, Any], Dict[Any, Any], Dict[Any, Any]]] = []
        for mod in watched_mods:
            pre_h = dict(mod._forward_pre_hooks)
            pre_kw = dict(getattr(mod, "_forward_pre_hooks_with_kwargs", {}))
            fwd_h = dict(mod._forward_hooks)
            stashed.append((mod, pre_h, pre_kw, fwd_h))
            mod._forward_pre_hooks.clear()
            if hasattr(mod, "_forward_pre_hooks_with_kwargs"):
                mod._forward_pre_hooks_with_kwargs.clear()
            mod._forward_hooks.clear()

        rec_pre_in: Dict[int, List[torch.Tensor]] = {id(m): [] for m in watched_mods}
        rec_pos_emb: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        rec_fwd_out: Dict[int, List[torch.Tensor]] = {id(m): [] for m in watched_mods}
        temp_handles = []

        try:
            for mod in watched_mods:
                mid = id(mod)

                def _mk_pre(m_id: int) -> Any:
                    def _pre(_m: Any, a: Any, kw: Any) -> None:
                        h_in = a[0] if len(a) > 0 else kw["hidden_states"]
                        rec_pre_in[m_id].append(h_in.detach())
                        pe = kw.get("position_embeddings", a[1] if len(a) > 1 else None)
                        if isinstance(pe, tuple) and len(pe) == 2 and isinstance(pe[0], torch.Tensor):
                            rec_pos_emb.setdefault(m_id, []).append((pe[0].detach(), pe[1].detach()))

                    return _pre

                def _mk_fwd(m_id: int) -> Any:
                    def _fwd(_m: Any, _a: Any, out: Any) -> None:
                        t_out = out[0] if isinstance(out, tuple) else out
                        rec_fwd_out[m_id].append(t_out.detach())

                    return _fwd

                temp_handles.append(mod.register_forward_pre_hook(_mk_pre(mid), with_kwargs=True))
                temp_handles.append(mod.register_forward_hook(_mk_fwd(mid)))

            past = None
            active_b: Optional[str] = None
            hs_chunks: List[Tuple[torch.Tensor, ...]] = []
            logits_chunks: List[torch.Tensor] = []
            offset = 0
            fallback_needed = False

            for seg_i, (req_b, _rl, seg_ids) in enumerate(spans_use):
                seg_len = len(seg_ids)
                active_b = _mount_bank_grad_safe(self._mounter, self._manifest, req_b, active_b)
                out_s = self._model(
                    input_ids=input_ids[:, offset : offset + seg_len],
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=output_hidden_states,
                )
                if seg_i == 0 and len(spans_use) > 1 and getattr(out_s, "past_key_values", None) is None:
                    fallback_needed = True
                    break
                past = out_s.past_key_values
                if output_hidden_states and getattr(out_s, "hidden_states", None) is not None:
                    hs_chunks.append(tuple(h.detach() for h in out_s.hidden_states))
                logits_chunks.append(out_s.logits.detach())
                offset += seg_len
        finally:
            for h in temp_handles:
                h.remove()
            for mod, pre_h, pre_kw, fwd_h in stashed:
                mod._forward_pre_hooks.update(pre_h)
                if hasattr(mod, "_forward_pre_hooks_with_kwargs"):
                    mod._forward_pre_hooks_with_kwargs.update(pre_kw)
                mod._forward_hooks.update(fwd_h)

        if fallback_needed:
            return _run_token_sliced_mlp_fallback(
                self._model,
                self._mounter,
                self._manifest,
                spans_use,
                input_ids=input_ids,
                output_hidden_states=output_hidden_states,
            )

        # Ensure target cursor span's bank remains mounted for post-forward receptor weight reads:
        _mount_bank_grad_safe(self._mounter, self._manifest, spans_use[-1][0], active_b)

        for mod, pre_h, pre_kw, fwd_h in stashed:
            mid = id(mod)
            if not rec_pre_in[mid]:
                continue
            full_in = torch.cat(rec_pre_in[mid], dim=1)
            kw_rep: Dict[str, Any] = {}
            if mid in rec_pos_emb and len(rec_pos_emb[mid]) == len(rec_pre_in[mid]):
                cos_all = torch.cat([p[0] for p in rec_pos_emb[mid]], dim=1)
                sin_all = torch.cat([p[1] for p in rec_pos_emb[mid]], dim=1)
                kw_rep["position_embeddings"] = (cos_all, sin_all)
            for hid, h_fn in pre_h.items():
                if pre_kw.get(hid, False):
                    h_fn(mod, (full_in,), dict(kw_rep))
                else:
                    h_fn(mod, (full_in,))
            if rec_fwd_out[mid]:
                full_out = torch.cat(rec_fwd_out[mid], dim=1)
                for _hid, h_fn in fwd_h.items():
                    h_fn(mod, (full_in,), full_out)

        full_hs = (
            tuple(torch.cat([ch[l_i] for ch in hs_chunks], dim=1) for l_i in range(len(hs_chunks[0])))
            if (output_hidden_states and hs_chunks)
            else None
        )
        full_logits = torch.cat(logits_chunks, dim=1)
        return SimpleNamespace(logits=full_logits, hidden_states=full_hs, past_key_values=past)


def _compute_branch_forward_and_span_atp(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    *,
    tail_tokens: int = 16,
    retain_cursor_states: bool = False,
) -> Dict[str, Any]:
    """
    Run incremental `CartridgeBankMounter` forward pass across `spans` to get `(Layer × Token)`
    Patchscopes + `Attn/DeltaNet` vs `MLP` `DLA`, PLUS 1-backward `AtP*` (`|grad ⊙ embed|`)
    attribution aggregated across semantic context-window regions (`Ancestor History`, `User Prompt`,
    `Probe Schema`, `<tool_response> Rows`, `Current Plan:`).
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    w_u, final_norm_w = _get_unembedding_and_final_norm(model)
    w_u = w_u.to(device)
    final_norm_w = final_norm_w.to(device)

    token_spans: List[Tuple[str, str, List[int]]] = []
    all_ids: List[int] = []
    role_by_tok: List[str] = []
    for sp in spans:
        ids = list(sp.token_ids) if sp.token_ids is not None else tokenizer.encode(sp.text, add_special_tokens=False)
        if not ids:
            continue
        token_spans.append((sp.requested_bank, sp.span_role, ids))
        all_ids.extend(ids)
        role_by_tok.extend([sp.span_role] * len(ids))

    # 1. Exact incremental KV + bank-mounted Patchscopes & DLA:
    states: Dict[int, torch.Tensor] = {}
    pre_in_box: Dict[int, torch.Tensor] = {}
    pre_mlp_box: Dict[int, torch.Tensor] = {}

    def capture_tail(li: int):
        def hook(_mod, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            chunk = hidden[0, -tail_tokens:].detach().float()
            states[li] = (torch.cat([states[li], chunk]) if li in states else chunk)[-tail_tokens:].clone()
        return hook

    def capture_final(box: Dict[int, torch.Tensor], li: int):
        def hook(_mod, args):
            box[li] = args[0][0, -1:].detach().float().clone()
        return hook

    with torch.no_grad(), CartridgeBankMounter(model, manifest) as mounter, ExitStack() as cleanup:
        for li, blk in enumerate(layers):
            cleanup.callback(blk.input_layernorm.register_forward_pre_hook(capture_final(pre_in_box, li)).remove)
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(capture_final(pre_mlp_box, li)).remove)
            cleanup.callback(blk.register_forward_hook(capture_tail(li)).remove)
        banks = (manifest or {}).get("banks", {})
        past = None
        active = None
        for req_bank, _role, ids in token_spans:
            bank = resolve_fallback_bank_key(req_bank, banks) if manifest else "Base"
            if manifest and bank != active:
                mounter.mount(bank)
                active = bank
            out = model(
                input_ids=torch.tensor([ids], device=device),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
        out_logits = out.logits[0, -1].detach().float()

    ids_tail = all_ids[-tail_tokens:]
    tok_labels = [repr(tokenizer.decode([tid]))[1:-1][:10] for tid in ids_tail]
    n_layers = len(layers)
    n_tail = len(ids_tail)
    diff_grid = np.zeros((n_layers, n_tail), dtype=np.float32)
    top1_grid: List[List[str]] = []
    attn_deltas: List[torch.Tensor] = []
    mlp_deltas: List[torch.Tensor] = []

    lm_inner = _unwrap_language_model(model)
    final_norm_mod = getattr(lm_inner, "norm", None) or getattr(model, "norm", None)
    eps_final = _get_norm_eps(final_norm_mod, model=model)

    for l_idx in range(n_layers):
        h_seq = states[l_idx]
        rms = torch.sqrt(h_seq.pow(2).mean(dim=-1, keepdim=True) + eps_final)
        logits_tail = ((h_seq / rms) * final_norm_w.unsqueeze(0)) @ w_u.T
        diff_grid[l_idx] = (logits_tail[:, pos_tok_id] - logits_tail[:, neg_tok_id]).cpu().numpy()
        top1_grid.append(
            [tokenizer.decode([int(t)]).replace("\n", "\\n")[:8] for t in logits_tail.argmax(dim=-1).tolist()]
        )
        attn_deltas.append(pre_mlp_box[l_idx][-1] - pre_in_box[l_idx][-1])
        mlp_deltas.append(h_seq[-1] - pre_mlp_box[l_idx][-1])

    h_final = states[n_layers - 1][-1]
    final_rms = float(torch.sqrt(h_final.pow(2).mean() + eps_final).item())
    u_dla = ((w_u[pos_tok_id] - w_u[neg_tok_id]) * final_norm_w) / final_rms
    attn_dla = [float(torch.dot(da, u_dla).item()) for da in attn_deltas]
    mlp_dla = [float(torch.dot(dm, u_dla).item()) for dm in mlp_deltas]
    vocab_len = int(out_logits.shape[0])
    resolved_modes = resolve_mode_token_ids(tokenizer, vocab_len)
    mode_logits = {
        m: float(out_logits[tid].item())
        for m, tid in resolved_modes.items()
        if 0 <= tid < vocab_len
    }
    if pos_tok_id not in resolved_modes.values() or neg_tok_id not in resolved_modes.values():
        pos_lbl = repr(tokenizer.decode([pos_tok_id]))[1:-1][:6] or f"t{pos_tok_id}"
        neg_lbl = repr(tokenizer.decode([neg_tok_id]))[1:-1][:6] or f"t{neg_tok_id}"
        mode_logits = {
            pos_lbl: float(out_logits[pos_tok_id].item()),
            neg_lbl: float(out_logits[neg_tok_id].item()),
        }
    elif not mode_logits:
        mode_logits = {m: 0.0 for m in ("Probe", "Read", "Ask", "Write", "Result", "Abstain")}

    # 2. First-order `AtP*` (`|grad ⊙ embed|`) over upstream context-window spans (bounded to last 2048 tokens):
    max_atp_toks = 2048
    atp_token_spans = _slice_tail_token_spans(token_spans, max_atp_toks)
    atp_ids = all_ids[-max_atp_toks:]
    atp_roles = role_by_tok[-max_atp_toks:]
    span_buckets = {
        "Ancestor Rooms": 0.0,
        "User Prompt": 0.0,
        "Schema Probe": 0.0,
        "DB Rows (<tool_response>)": 0.0,
        "Prior/Current Plan:": 0.0,
        "Other Framing": 0.0,
    }
    top_atp_tokens: List[Tuple[str, str, float]] = []
    try:
        emb_layer = model.get_input_embeddings()
        with CartridgeBankMounter(model, manifest) as mounter:
            inp = torch.tensor([atp_ids], device=device)
            embeds = emb_layer(inp).detach().clone().requires_grad_(True)
            if len(atp_token_spans) <= 1 or not manifest:
                if manifest and atp_token_spans:
                    _mount_bank_grad_safe(mounter, manifest, atp_token_spans[-1][0], None)
                out_g = model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1)
            else:
                past_g = _make_grad_safe_dynamic_cache(model)
                active_g: Optional[str] = None
                offset_g = 0
                out_g = None
                for seg_i, (req_b, _rl, seg_ids) in enumerate(atp_token_spans):
                    seg_len = len(seg_ids)
                    active_g = _mount_bank_grad_safe(mounter, manifest, req_b, active_g)
                    out_step = model(
                        inputs_embeds=embeds[:, offset_g : offset_g + seg_len, :],
                        past_key_values=past_g,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    if seg_i == 0 and getattr(out_step, "past_key_values", None) is None:
                        out_g = _run_token_sliced_mlp_fallback(
                            model,
                            mounter,
                            manifest,
                            atp_token_spans,
                            inputs_embeds=embeds,
                            logits_to_keep=1,
                        )
                        break
                    past_g = _upgrade_cache_grad_safe(out_step.past_key_values)
                    out_g = out_step
                    offset_g += seg_len
            margin_obj = out_g.logits[0, -1, pos_tok_id].float() - out_g.logits[0, -1, neg_tok_id].float()
            margin_obj.backward()
            tok_scores = (embeds.grad[0].float() * embeds.detach()[0].float()).norm(dim=-1).cpu().numpy()
        tot_s = float(tok_scores.sum()) + 1e-8
        for idx_t, (sc, rl) in enumerate(zip(tok_scores, atp_roles)):
            frac = float(sc) / tot_s
            if rl.startswith("ancestor_room"):
                span_buckets["Ancestor Rooms"] += frac
            elif rl == "user_prompt":
                span_buckets["User Prompt"] += frac
            elif "probe_obs" in rl:
                span_buckets["Schema Probe"] += frac
            elif "read_obs" in rl or "write_obs" in rl:
                span_buckets["DB Rows (<tool_response>)"] += frac
            elif "plan" in rl:
                span_buckets["Prior/Current Plan:"] += frac
            else:
                span_buckets["Other Framing"] += frac
        top_idx = np.argsort(-tok_scores)[:8]
        for ti in top_idx:
            top_atp_tokens.append(
                (repr(tokenizer.decode([atp_ids[int(ti)]]))[1:-1], atp_roles[int(ti)], float(tok_scores[int(ti)] / tot_s))
            )
        span_atp_error: Optional[str] = None
    except Exception as exc:
        import warnings

        span_atp_error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"branch_tree_xray span AtP* backward failed ({span_atp_error})",
            RuntimeWarning,
            stacklevel=2,
        )
    model.zero_grad(set_to_none=True)

    mid_lo = min(max(0, n_layers // 2 - 2), max(0, n_layers - 1))
    mid_hi = max(mid_lo, min(max(0, n_layers - 2), n_layers // 2 + 2))
    mid_peak = float(diff_grid[mid_lo : mid_hi + 1, -1].max()) if n_layers > 0 else 0.0
    final_diff = float(diff_grid[-1, -1])

    out_payload: Dict[str, Any] = {
        "tok_labels": tok_labels,
        "diff_grid": diff_grid,
        "top1_grid": top1_grid,
        "attn_dla": attn_dla,
        "mlp_dla": mlp_dla,
        "mode_logits": mode_logits,
        "span_attribution": span_buckets,
        "top_atp_tokens": top_atp_tokens,
        "mid_layer_peak_margin": mid_peak,
        "final_layer_margin": final_diff,
        "mid_knew_late_overwrote": bool(mid_peak > 1.0 and final_diff < 0.0),
    }
    if span_atp_error is not None:
        out_payload["span_atp_error"] = span_atp_error
    if retain_cursor_states:
        out_payload["cursor_pre_mlp_by_layer"] = [
            pre_mlp_box[l_idx][-1].detach().float().cpu() for l_idx in range(n_layers)
        ]
        out_payload["cursor_final_h"] = h_final.detach().float().cpu()
    return out_payload


@torch.no_grad()
def _capture_cursor_pre_mlp_states(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    manifest: Optional[Dict[str, Any]],
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Capture `[n_layers]` cursor pre-MLP residuals + final-layer post-MLP cursor hidden state."""
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    token_spans: List[Tuple[str, List[int]]] = []
    for sp in spans:
        ids = list(sp.token_ids) if sp.token_ids is not None else tokenizer.encode(sp.text, add_special_tokens=False)
        if ids:
            token_spans.append((sp.requested_bank, ids))

    pre_mlp_box: Dict[int, torch.Tensor] = {}
    final_box: Dict[int, torch.Tensor] = {}

    def _cap_pre(li: int):
        def _hk(_mod, args):
            pre_mlp_box[li] = args[0][0, -1].detach().float().cpu()
        return _hk

    def _cap_out(_mod, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        final_box[0] = hidden[0, -1].detach().float().cpu()

    with CartridgeBankMounter(model, manifest) as mounter, ExitStack() as cleanup:
        for li, blk in enumerate(layers):
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(_cap_pre(li)).remove)
        if n_layers > 0:
            cleanup.callback(layers[n_layers - 1].register_forward_hook(_cap_out).remove)
        banks = (manifest or {}).get("banks", {})
        past = None
        active = None
        for req_bank, ids in token_spans:
            bank = resolve_fallback_bank_key(req_bank, banks) if manifest else "Base"
            if manifest and bank != active:
                mounter.mount(bank)
                active = bank
            out = model(
                input_ids=torch.tensor([ids], device=device),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values

    return [pre_mlp_box[i] for i in range(n_layers)], final_box[0]


@torch.no_grad()
def _build_pair_dark_atlas_profile(
    model: torch.nn.Module,
    model_id: str,
    atlas_bundle: DarkAtlasBundle,
    key_map: Optional[PlatosKeyMap],
    w_u_cpu: torch.Tensor,
    final_norm_w_cpu: torch.Tensor,
    precomputed_v_top: torch.Tensor,
    *,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    active_bank: str,
    h_pass_pre_mlp: Optional[List[torch.Tensor]],
    h_fail_base_pre_mlp: Optional[List[torch.Tensor]],
    h_fail_cart_pre_mlp: List[torch.Tensor],
    h_fail_final: torch.Tensor,
    neuron_atp_res: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Decode a failure pair's `Pass - Fail` mid-layer residual delta and top misfiring `SwiGLU`
    input receptor vector against `atlas_bundle` inside `Omega_dark = ker(W_{U,top-k})`.
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    d_recip = int(w_u_cpu.shape[1])
    base_m = int(layers[0].mlp.gate_proj.weight.shape[0]) if n_layers > 0 else 0
    probe_layer = atlas_bundle.resolve_probe_layer(model_id, n_layers)

    delta_layer = probe_layer
    if h_pass_pre_mlp is not None:
        delta_vec = h_pass_pre_mlp[probe_layer] - h_fail_cart_pre_mlp[probe_layer]
        delta_kind = "pass_minus_fail"
    else:
        delta_vec = None
        delta_kind = "fail_cursor_centered"
        if h_fail_base_pre_mlp is not None and manifest is not None:
            cand_probe = h_fail_base_pre_mlp[probe_layer] - h_fail_cart_pre_mlp[probe_layer]
            if float(torch.linalg.norm(cand_probe).item()) > 1e-7:
                delta_vec = cand_probe
                delta_kind = "base_minus_cartridge"
            else:
                diffs_by_l = [
                    (li, h_fail_base_pre_mlp[li] - h_fail_cart_pre_mlp[li]) for li in range(n_layers)
                ]
                best_l, best_d = max(diffs_by_l, key=lambda kv: float(torch.linalg.norm(kv[1]).item()))
                if float(torch.linalg.norm(best_d).item()) > 1e-7:
                    delta_layer = best_l
                    delta_vec = best_d
                    delta_kind = "base_minus_cartridge"
        if delta_vec is None:
            mu_ref = (
                key_map.mu_recip.detach().cpu().float()
                if key_map is not None
                else torch.zeros(d_recip, dtype=torch.float32)
            )
            delta_vec = h_fail_cart_pre_mlp[probe_layer] - mu_ref
            delta_kind = "fail_cursor_centered"

    delta_scores = decode_vector_against_rotated_atlas(
        delta_vec,
        atlas_bundle.axes,
        key_map=key_map,
        w_u_recip=w_u_cpu,
        dark_top_k=atlas_bundle.dark_top_k,
        final_norm_weight=final_norm_w_cpu,
        precomputed_v_top=precomputed_v_top,
    )
    delta_summary = summarize_dark_atlas_scores(delta_scores)
    delta_summary["delta_kind"] = delta_kind
    delta_summary["layer"] = int(delta_layer)

    lm_inner = _unwrap_language_model(model)
    final_norm_mod = getattr(lm_inner, "norm", None) or getattr(model, "norm", None)
    eps_final = _get_norm_eps(final_norm_mod, model=model)
    final_rms = float(torch.sqrt(h_fail_final.float().pow(2).mean() + eps_final).item())
    u_dla = ((w_u_cpu[pos_tok_id].float() - w_u_cpu[neg_tok_id].float()) * final_norm_w_cpu.float()) / max(
        final_rms, 1e-6
    )

    with CartridgeBankMounter(model, manifest) as mounter:
        if manifest:
            bank_key = resolve_fallback_bank_key(active_bank, manifest.get("banks", {}))
            mounter.mount(bank_key)

        if neuron_atp_res is not None and neuron_atp_res.get("top_atp_neurons"):
            cands = list(neuron_atp_res["top_atp_neurons"])
            neg_cands = [r for r in cands if float(r["atp_star"]) < -1e-6]
            chosen = min(neg_cands, key=lambda r: float(r["atp_star"])) if neg_cands else cands[0]
            rec_l = int(chosen["layer"])
            rec_c = int(chosen["col"])
            rec_lbl = str(chosen["neuron"])
            attr_src = "neuron_atp"
            attr_val = float(chosen["atp_star"])
        else:
            ref_pre_mlp = (
                h_pass_pre_mlp
                if h_pass_pre_mlp is not None
                else (h_fail_base_pre_mlp if h_fail_base_pre_mlp is not None else h_fail_cart_pre_mlp)
            )
            best_rec: Optional[Tuple[float, float, int, int, str]] = None
            for li in range(n_layers):
                gamma_li = _get_norm_multiplier(
                    layers[li].post_attention_layernorm, d_recip, device, model=model
                ).cpu().float()
                eps_li = _get_norm_eps(layers[li].post_attention_layernorm, model=model)
                wg_li = layers[li].mlp.gate_proj.weight.detach().float().cpu()
                wu_li = layers[li].mlp.up_proj.weight.detach().float().cpu()
                wd_li = layers[li].mlp.down_proj.weight.detach().float().cpu()

                xf = apply_exact_rmsnorm(h_fail_cart_pre_mlp[li], gamma_li, eps_li)
                af = torch.nn.functional.silu(wg_li @ xf) * (wu_li @ xf)
                if ref_pre_mlp is h_fail_cart_pre_mlp:
                    da = af
                else:
                    xr = apply_exact_rmsnorm(ref_pre_mlp[li], gamma_li, eps_li)
                    ar = torch.nn.functional.silu(wg_li @ xr) * (wu_li @ xr)
                    da = af - ar
                col_dla = da * (wd_li.T @ u_dla)
                if int(col_dla.numel()) == 0:
                    continue
                min_idx = int(col_dla.argmin().item())
                min_val = float(col_dla[min_idx].item())
                abs_idx = int(col_dla.abs().argmax().item())
                abs_val = float(col_dla[abs_idx].item())
                c_pick = min_idx if min_val < -1e-9 else abs_idx
                v_pick = min_val if min_val < -1e-9 else abs_val
                is_slot = base_m > 0 and c_pick >= base_m
                lbl_pick = (
                    f"L{li:02d}.SLOT#{c_pick - base_m:02d}" if is_slot else f"L{li:02d}.c{c_pick:04d}"
                )
                sort_key = v_pick if v_pick < 0.0 else (1e6 - abs(v_pick))
                cand_tup = (sort_key, v_pick, li, c_pick, lbl_pick)
                if best_rec is None or cand_tup[0] < best_rec[0]:
                    best_rec = cand_tup

            if best_rec is not None:
                _, attr_val, rec_l, rec_c, rec_lbl = best_rec
            else:
                rec_l, rec_c, rec_lbl, attr_val = max(0, n_layers - 2), 0, f"L{max(0, n_layers - 2):02d}.c0000", 0.0
            attr_src = "direct_mlp_dla"

        rec_l = min(max(0, rec_l), max(0, n_layers - 1))
        gamma_rec = _get_norm_multiplier(
            layers[rec_l].post_attention_layernorm, d_recip, device, model=model
        ).cpu().float()
        eps_rec = _get_norm_eps(layers[rec_l].post_attention_layernorm, model=model)
        x_mlp_rec = apply_exact_rmsnorm(h_fail_cart_pre_mlp[rec_l], gamma_rec, eps_rec)
        m_width_l = int(layers[rec_l].mlp.gate_proj.weight.shape[0])
        rec_c_safe = min(max(0, rec_c), max(0, m_width_l - 1))
        wg_c = layers[rec_l].mlp.gate_proj.weight[rec_c_safe].detach().float().cpu()
        wu_c = layers[rec_l].mlp.up_proj.weight[rec_c_safe].detach().float().cpu()

        g_val = float(torch.dot(wg_c, x_mlp_rec).item())
        u_val = float(torch.dot(wu_c, x_mlp_rec).item())
        g_clamped = max(-60.0, min(60.0, g_val))
        sig_g = 1.0 / (1.0 + math.exp(-g_clamped))
        silu_g = g_val * sig_g
        dsilu_g = sig_g * (1.0 + g_val * (1.0 - sig_g))
        u_gate = gamma_rec * wg_c
        u_up = gamma_rec * wu_c
        u_receptor = (dsilu_g * u_val) * u_gate + silu_g * u_up
        if float(torch.linalg.norm(u_receptor).item()) <= 1e-12:
            u_receptor = u_gate

    rec_scores = decode_vector_against_rotated_atlas(
        u_receptor,
        atlas_bundle.axes,
        key_map=key_map,
        w_u_recip=w_u_cpu,
        dark_top_k=atlas_bundle.dark_top_k,
        final_norm_weight=final_norm_w_cpu,
        precomputed_v_top=precomputed_v_top,
    )
    rec_summary = summarize_dark_atlas_scores(rec_scores)
    rec_summary.update(
        {
            "neuron": rec_lbl,
            "layer": int(rec_l),
            "col": int(rec_c_safe),
            "attribution_source": attr_src,
            "attribution_score": round(float(attr_val), 6),
        }
    )

    return {
        "atlas_source": atlas_bundle.source_path,
        "donor_model_id": atlas_bundle.donor_model_id,
        "dark_top_k": int(atlas_bundle.dark_top_k),
        "probe_layer": int(probe_layer),
        "key_map_applied": key_map is not None,
        "pass_minus_fail_delta": delta_summary,
        "top_misfiring_receptor": rec_summary,
    }


def render_sibling_branch_xray_card(
    pair_meta: Dict[str, Any],
    pass_cart: Optional[Dict[str, Any]],
    fail_base: Dict[str, Any],
    fail_cart: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render 3-col (`Sibling PASS` vs `FAIL Base` vs `FAIL Cartridge`) or 2-col (`FAIL Base` vs `FAIL Cartridge`) X-ray card."""
    pos_m = pair_meta["pos_mode"]
    neg_m = pair_meta["neg_mode"]
    has_pass_sibling = pass_cart is not None and pair_meta.get("pass_node_id") is not None
    if has_pass_sibling:
        assert pass_cart is not None
        arms = [
            (f"Sibling PASS n={pair_meta['pass_node_id']} (Cartridge)", pass_cart),
            (f"Sibling FAIL n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
            (f"Sibling FAIL n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
        ]
    else:
        arms = [
            (f"FAIL n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
            (f"FAIL n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
        ]
    n_cols = len(arms)
    fig = plt.figure(figsize=(7.0 * n_cols - 1.0, 14), dpi=150, constrained_layout=True)
    gs = fig.add_gridspec(3, n_cols, height_ratios=[2.3, 1.0, 0.95])

    for col_i, (title, g) in enumerate(arms):
        ax_hm = fig.add_subplot(gs[0, col_i])
        sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
            center=0.0,
            vmin=-12.0,
            vmax=12.0,
            annot=np.array(g["top1_grid"], dtype=object),
            fmt="",
            annot_kws={"size": 6.2},
            cbar=(col_i == n_cols - 1),
            xticklabels=g["tok_labels"],
            yticklabels=[f"L{l:02d}" for l in range(g["diff_grid"].shape[0])],
        )
        ax_hm.invert_yaxis()
        ml = g["mode_logits"]
        winner = max(ml.items(), key=lambda kv: kv[1])[0]
        logits_line = " ".join(f"{k[:3]}={v:.1f}" for k, v in ml.items())
        ax_hm.set_title(f"{title}\n{logits_line} -> [{winner.upper()}]", fontsize=9.5, fontweight="bold")
        ax_hm.tick_params(axis="x", rotation=38, labelsize=7.5)
        ax_hm.tick_params(axis="y", labelsize=7.5)

        ax_dla = fig.add_subplot(gs[1, col_i])
        lx = np.arange(len(g["attn_dla"]))
        ax_dla.bar(lx - 0.18, g["attn_dla"], 0.35, label="Attn / DeltaNet DLA", color="#2b83ba")
        ax_dla.bar(lx + 0.18, g["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
        ax_dla.axhline(0.0, color="#333333", linewidth=0.8)
        ax_dla.set_xticks(lx[::2])
        ax_dla.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
        ax_dla.set_ylabel(f"DLA ({pos_m} - {neg_m})")
        ax_dla.set_title(
            f"Sublayer DLA (mid_peak={g['mid_layer_peak_margin']:+.1f}, final={g['final_layer_margin']:+.1f})",
            fontsize=9,
        )
        if col_i == 0:
            ax_dla.legend(loc="upper left", fontsize=7.5)
        ax_dla.grid(axis="y", alpha=0.25)

        ax_sp = fig.add_subplot(gs[2, col_i])
        sp_items = list(g["span_attribution"].items())
        labels_s = [k for k, _ in sp_items]
        vals_s = [100.0 * v for _, v in sp_items]
        ax_sp.barh(labels_s, vals_s, color="#5e4fa2" if col_i < n_cols - 1 else "#f46d43")
        ax_sp.set_xlim(0, 100)
        ax_sp.set_xlabel("Upstream AtP* Saliency Share (%)")
        top_toks = ", ".join(f"{t}({100*w:.0f}%)" for t, _, w in g["top_atp_tokens"][:4])
        ax_sp.set_title(f"Context-Window Span Attribution\nTop: {top_toks}", fontsize=8.5)
        ax_sp.grid(axis="x", alpha=0.25)

    card_hdr = (
        f"ΔPrefix=0 Adjacent-Branch X-Ray: {pair_meta['tree_id']}"
        if has_pass_sibling
        else f"2-Arm FAIL Base vs FAIL Cartridge X-Ray (0 Passing Nodes in Episode): {pair_meta['tree_id']}"
    )
    fig.suptitle(
        f"{card_hdr} (d={pair_meta['depth']}, parent={pair_meta['parent_node_id']}, "
        f"lineage={pair_meta['lineage']}) | Target={pos_m} vs Actual={neg_m}",
        fontsize=12,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _truncate_wire_text_by_tokens(tokenizer: Any, full_text: str, max_tokens: int = 1536) -> str:
    ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return full_text
    return tokenizer.decode(ids[-max_tokens:])


_CATEGORY_DOMAINS = frozenset(
    {"discourse", "reduction", "category", "category_discourse", "category_reduction"}
)
_SQL_NEXT_ACTION_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nState the next database action in three words:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nNext action:"
)
_SQL_OBSERVED_STATE_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nSummarize what rows or errors were observed:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nObserved:"
)
_CATEGORY_NEXT_ACTION_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nState the next reasoning action in three words:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nNext action:"
)
_CATEGORY_OBSERVED_STATE_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nSummarize the active premises and constraints:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nPremises:"
)


def _is_category_pair_meta(pair_meta: Dict[str, Any]) -> bool:
    if bool(pair_meta.get("is_category")):
        return True
    for dom_key in ("domain", "task_kind"):
        dom = str(pair_meta.get(dom_key) or "").strip().lower()
        if dom in _CATEGORY_DOMAINS or dom.startswith("category_"):
            return True
    if str(pair_meta.get("node_kind") or "").strip().lower() == "category_arm":
        return True
    if str(pair_meta.get("pair_kind") or "").strip().lower().startswith("category"):
        return True
    tid = str(pair_meta.get("tree_id") or "").strip().lower()
    if re.match(r"^cat_ep\d+_pair\d+_", tid):
        return True
    for tag_key in ("phenomenon_tag", "roguelite_tags", "tags_csv"):
        raw_tags = str(pair_meta.get(tag_key) or "").strip()
        for part in raw_tags.split(","):
            tok = part.strip()
            if tok.startswith("cat_") or tok.split(":", 1)[-1].startswith("cat_"):
                return True
    ep = pair_meta.get("episode")
    if isinstance(ep, dict):
        ep_tid = str(ep.get("tree_id") or "").strip().lower()
        if re.match(r"^cat_ep\d+_pair\d+_", ep_tid):
            return True
        if any(isinstance(n, dict) and n.get("node_kind") == "category_arm" for n in (ep.get("nodes") or ())):
            return True
    return False


def render_neuron_atp_and_multitoken_patchscopes_card(
    model: torch.nn.Module,
    tokenizer: Any,
    pair_meta: Dict[str, Any],
    pass_wire_text: Optional[str],
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    active_bank: str = "OrientTrunk",
    pass_spans: Optional[Sequence[BranchWireSpan]] = None,
    fail_spans: Optional[Sequence[BranchWireSpan]] = None,
) -> Dict[str, Any]:
    """
    Lens 2 (`neuron_atp`):
      - Panel 1: Exact Trapezoidal `AtP*` (`Kramar & Nanda 2024`) across every `Attn/DeltaNet` and
        `SwiGLU (+ΔW)` sublayer comparing `Sibling PASS` vs `Sibling FAIL` (or `FAIL Base W_0` vs
        `FAIL Cartridge` when `pass_node_id is None`) with incremental per-span `use_cache=True` prefill.
      - Panel 2: Top 18 Individual `Base SwiGLU` (`Lxx.cyyyy`) + `Cartridge Slot` (`Lxx.SLOT#zz`)
        neurons mediating (or misfiring against) `pos_mode - neg_mode`.
      - Panel 3: Open-Ended Multi-Token `Patchscopes` (`Ghandeharioun et al. 2024`) decoding 6-token
        English readouts across layers (`Next action`, `Observed state`).
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    base_m = int(layers[0].mlp.gate_proj.weight.shape[0]) if n_layers > 0 else 0
    has_pass_sibling = pass_wire_text is not None and pair_meta.get("pass_node_id") is not None
    fail_tok_spans = _resolve_token_spans(
        tokenizer, fail_wire_text, fail_spans, max_tokens=1536, cursor_bank=active_bank
    )
    pass_tok_spans = (
        _resolve_token_spans(
            tokenizer, pass_wire_text, pass_spans, max_tokens=1536, cursor_bank=active_bank
        )
        if has_pass_sibling and pass_wire_text is not None
        else fail_tok_spans
    )

    def _prefill_history_no_grad(
        mounter: CartridgeBankMounter,
        arm_manifest: Optional[Dict[str, Any]],
        hist_spans: Sequence[Tuple[str, str, List[int]]],
    ) -> Tuple[Any, bool]:
        if not hist_spans:
            return None, True
        past_h = None
        active_h: Optional[str] = None
        with torch.no_grad():
            for seg_i, (req_b, _rl, seg_ids) in enumerate(hist_spans):
                active_h = _mount_bank_grad_safe(mounter, arm_manifest, req_b, active_h)
                out_h = model(
                    input_ids=torch.tensor([seg_ids], device=device),
                    past_key_values=past_h,
                    use_cache=True,
                    logits_to_keep=1,
                )
                if seg_i == 0 and getattr(out_h, "past_key_values", None) is None:
                    return None, False
                past_h = out_h.past_key_values
        return _upgrade_cache_grad_safe(past_h), True

    def _fb_fork(
        mounter: CartridgeBankMounter,
        arm_manifest: Optional[Dict[str, Any]],
        tok_spans: Sequence[Tuple[str, str, List[int]]],
        target_m_width: int,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float]:
        past_h, cache_ok = _prefill_history_no_grad(mounter, arm_manifest, tok_spans[:-1])
        pre_in: Dict[int, torch.Tensor] = {}
        pre_mlp: Dict[int, torch.Tensor] = {}
        mlp_acts: Dict[int, torch.Tensor] = {}
        handles = []
        handles = []
        try:
            for li, blk in enumerate(layers):
                def _mk_in(i: int):
                    return lambda _m, args: pre_in.__setitem__(i, args[0])

                def _mk_pm(i: int):
                    def _h(_m, args):
                        t = args[0]
                        t.retain_grad()
                        pre_mlp[i] = t
                    return _h

                def _mk_dn(i: int):
                    def _h(_m, args):
                        a = args[0]
                        a.retain_grad()
                        mlp_acts[i] = a
                    return _h

                handles.append(blk.input_layernorm.register_forward_pre_hook(_mk_in(li)))
                handles.append(blk.post_attention_layernorm.register_forward_pre_hook(_mk_pm(li)))
                handles.append(blk.mlp.down_proj.register_forward_pre_hook(_mk_dn(li)))

            model.zero_grad(set_to_none=True)
            if cache_ok and tok_spans:
                _mount_bank_grad_safe(mounter, arm_manifest, tok_spans[-1][0], None)
                cur_ids = torch.tensor([tok_spans[-1][2]], device=device)
                logits = model(input_ids=cur_ids, past_key_values=past_h, use_cache=True, logits_to_keep=1).logits[0, -1].float()
            else:
                all_ids_f = [tid for _, _, s_ids in tok_spans for tid in s_ids]
                full_ids_t = torch.tensor([all_ids_f], device=device)
                logits = _run_token_sliced_mlp_fallback(
                    model, mounter, arm_manifest, tok_spans, input_ids=full_ids_t, logits_to_keep=1
                ).logits[0, -1].float()
            metric = logits[pos_tok_id] - logits[neg_tok_id]
            metric.backward()
        finally:
            for h in handles:
                h.remove()
        d_a = [(pre_mlp[i][0, -1] - pre_in[i][0, -1]).detach().float().cpu() for i in range(n_layers)]
        g_a = [pre_mlp[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        a_m = []
        g_m = []
        for i in range(n_layers):
            ai = mlp_acts[i][0, -1].detach().float().cpu()
            gi = mlp_acts[i].grad[0, -1].detach().float().cpu()
            if int(ai.shape[0]) < target_m_width:
                pad_n = target_m_width - int(ai.shape[0])
                ai = torch.cat([ai, torch.zeros(pad_n, dtype=ai.dtype)])
                gi = torch.cat([gi, torch.zeros(pad_n, dtype=gi.dtype)])
            a_m.append(ai)
            g_m.append(gi)
        val = float(metric.detach().item())
        del logits, metric, pre_in, pre_mlp, mlp_acts
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return d_a, g_a, a_m, g_m, val

    def _capture_last_hidden(
        mounter: CartridgeBankMounter,
        arm_manifest: Optional[Dict[str, Any]],
        tok_spans: Sequence[Tuple[str, str, List[int]]],
    ) -> Dict[int, torch.Tensor]:
        past_h, cache_ok = _prefill_history_no_grad(mounter, arm_manifest, tok_spans[:-1])
        box: Dict[int, torch.Tensor] = {}
        hks = []
        try:
            for li, blk in enumerate(layers):
                def _mk(i: int):
                    def _fn(_m, _a, out):
                        t = out[0] if isinstance(out, tuple) else out
                        box[i] = t[0, -1].detach().clone()
                    return _fn
                hks.append(blk.register_forward_hook(_mk(li)))
            with torch.no_grad():
                if cache_ok and tok_spans:
                    _mount_bank_grad_safe(mounter, arm_manifest, tok_spans[-1][0], None)
                    cur_ids = torch.tensor([tok_spans[-1][2]], device=device)
                    model(input_ids=cur_ids, past_key_values=past_h, use_cache=True, logits_to_keep=1)
                else:
                    all_ids_c = [tid for _, _, s_ids in tok_spans for tid in s_ids]
                    full_ids_c = torch.tensor([all_ids_c], device=device)
                    _run_token_sliced_mlp_fallback(
                        model, mounter, arm_manifest, tok_spans, input_ids=full_ids_c, logits_to_keep=1
                    )
        finally:
            for h in hks:
                h.remove()
        return box

    with CartridgeBankMounter(model, manifest) as mounter:
        m_tot_width = max((int(blk.mlp.gate_proj.weight.shape[0]) for blk in layers), default=0)
        arm_a_manifest = manifest if has_pass_sibling else None
        if arm_a_manifest is None and manifest is not None:
            mounter.mount_stock_w0()
        da_p, ga_p, am_p, gm_p, m_pass = _fb_fork(mounter, arm_a_manifest, pass_tok_spans, m_tot_width)
        da_f, ga_f, am_f, gm_f, m_fail = _fb_fork(mounter, manifest, fail_tok_spans, m_tot_width)
        if manifest and fail_tok_spans:
            mounter.mount(resolve_fallback_bank_key(fail_tok_spans[-1][0], manifest.get("banks", {})))

        w_u, final_norm_w = _get_unembedding_and_final_norm(model)
        w_eff_cpu = w_u.cpu().float() * final_norm_w.cpu().float().unsqueeze(0)
        neuron_records: List[Dict[str, Any]] = []
        for li in range(n_layers):
            wd_raw = layers[li].mlp.down_proj.weight.detach().float().cpu()
            m_tot = min(int(am_f[li].shape[0]), int(wd_raw.shape[1]))
            scores = (am_f[li][:m_tot] - am_p[li][:m_tot]) * (0.5 * (gm_f[li][:m_tot] + gm_p[li][:m_tot]))
            wd_col = wd_raw[:, :m_tot]
            top_vals, top_cols = torch.topk(scores.abs(), k=min(6, m_tot))
            for v_abs, c_idx in zip(top_vals.tolist(), top_cols.tolist()):
                is_slot = base_m > 0 and c_idx >= base_m
                n_lbl = f"L{li:02d}.SLOT#{c_idx - base_m:02d}" if is_slot else f"L{li:02d}.c{c_idx:04d}"
                tok_proj = w_eff_cpu @ wd_col[:, c_idx]
                top_tok = tokenizer.decode([int(tok_proj.argmax().item())]).replace("\n", "\\n")
                neuron_records.append(
                    {
                        "neuron": n_lbl,
                        "layer": li,
                        "col": c_idx,
                        "is_cartridge_slot": is_slot,
                        "atp_star": float(scores[c_idx].item()),
                        "abs_atp": float(v_abs),
                        "act_pass": float(am_p[li][c_idx].item()),
                        "act_fail": float(am_f[li][c_idx].item()),
                        "top_unembed_tok": top_tok[:12],
                    }
                )
        neuron_records.sort(key=lambda r: r["abs_atp"], reverse=True)
        top_neurons = neuron_records[:18]

        ps_layers = sorted(
            {
                min(max(0, n_layers - 1), cand_l)
                for cand_l in (
                    max(0, n_layers // 4),
                    max(0, n_layers // 2 - 2),
                    max(0, (5 * n_layers) // 8),
                    max(0, (3 * n_layers) // 4),
                    max(0, n_layers - 3),
                    max(0, n_layers - 2),
                    max(0, n_layers - 1),
                )
            }
        )
        if arm_a_manifest is None and manifest is not None:
            mounter.mount_stock_w0()
        h_pass = _capture_last_hidden(mounter, arm_a_manifest, pass_tok_spans)
        h_fail = _capture_last_hidden(mounter, manifest, fail_tok_spans)

    arm_a_tag = "PASS" if has_pass_sibling else "FAIL Base W_0"
    arm_b_tag = "FAIL" if has_pass_sibling else "FAIL Cartridge"
    # Decode Patchscopes on unmounted Base W_0 so inspection prompt generation stays fluent:
    if _is_category_pair_meta(pair_meta):
        next_action_prompt = _CATEGORY_NEXT_ACTION_PATCHSCOPE_PROMPT
        observed_state_prompt = _CATEGORY_OBSERVED_STATE_PATCHSCOPE_PROMPT
    else:
        next_action_prompt = _SQL_NEXT_ACTION_PATCHSCOPE_PROMPT
        observed_state_prompt = _SQL_OBSERVED_STATE_PATCHSCOPE_PROMPT
    prompts = {
        f"{arm_a_tag} Next Action": (h_pass, next_action_prompt),
        f"{arm_b_tag} Next Action": (h_fail, next_action_prompt),
        f"{arm_a_tag} Observed State": (h_pass, observed_state_prompt),
        f"{arm_b_tag} Observed State": (h_fail, observed_state_prompt),
    }
    from .scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer

    model_name_str = str(
        pair_meta.get("model_id")
        or getattr(getattr(model, "config", None), "_name_or_path", None)
        or "Qwen/Qwen3.5-0.8B"
    )
    ps_analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer, model_name=model_name_str)
    ps_table: Dict[str, List[str]] = {k: [] for k in prompts}
    with torch.no_grad():
        for row_k, (src_box, tgt_prompt) in prompts.items():
            for l_src in ps_layers:
                h_src = src_box[l_src]
                src_states = [
                    h_src.unsqueeze(0).unsqueeze(0)
                    if l_i == l_src
                    else h_src.new_zeros((1, 1, int(h_src.numel())))
                    for l_i in range(n_layers)
                ]
                cell_res = ps_analyzer.run_multitoken_patchscope(
                    source_text="",
                    source_pos=0,
                    source_layer=l_src,
                    target_prompt=tgt_prompt,
                    target_layer=l_src,
                    max_new_tokens=6,
                    source_hidden_states=src_states,
                    target_prompt_name=row_k,
                )
                phrase = tokenizer.decode(cell_res.generated_token_ids).replace("\n", " ").strip()[:30]
                ps_table[row_k].append(phrase)

    atp_attn = [float(torch.dot(da_f[i] - da_p[i], 0.5 * (ga_f[i] + ga_p[i])).item()) for i in range(n_layers)]
    atp_mlp = [float(torch.dot(am_f[i] - am_p[i], 0.5 * (gm_f[i] + gm_p[i])).item()) for i in range(n_layers)]

    fig, axes = plt.subplots(
        3, 1, figsize=(16.5, 13.0), dpi=155, gridspec_kw={"height_ratios": [1.1, 1.15, 1.05]}, constrained_layout=True
    )
    lx = np.arange(n_layers)
    btypes = ["GQA" if not hasattr(layers[i], "linear_attn") else "DN" for i in range(n_layers)]
    axes[0].bar(lx - 0.18, atp_attn, 0.35, label="Attn / Gated-DeltaNet AtP* (FAIL - PASS)", color="#2c7bb6")
    axes[0].bar(lx + 0.18, atp_mlp, 0.35, label="SwiGLU MLP (+Cartridge ΔW) AtP* (FAIL - PASS)", color="#d7191c")
    axes[0].axhline(0.0, color="#222222", linewidth=0.9)
    axes[0].set_xticks(lx)
    axes[0].set_xticklabels([f"L{i:02d}\n({b})" for i, b in enumerate(btypes)], fontsize=7.2)
    axes[0].set_ylabel(f"AtP* ({pair_meta['pos_mode']} - {pair_meta['neg_mode']})")
    p1_hdr = (
        f"1. Trapezoidal Attribution Patching (`AtP*`): Sibling FAIL (n={pair_meta['fail_node_id']}, margin={m_fail:+.2f}) "
        f"vs Sibling PASS (n={pair_meta['pass_node_id']}, margin={m_pass:+.2f})"
        if has_pass_sibling
        else (
            f"1. Trapezoidal Attribution Patching (`AtP*`): FAIL Cartridge (n={pair_meta['fail_node_id']}, margin={m_fail:+.2f}) "
            f"vs FAIL Base W_0 (n={pair_meta['fail_node_id']}, margin={m_pass:+.2f})"
        )
    )
    axes[0].set_title(
        p1_hdr,
        fontsize=10,
        fontweight="bold",
    )
    axes[0].legend(loc="upper left", fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.25)

    nx = np.arange(len(top_neurons))
    n_labels = [f"{r['neuron']}\n({r['top_unembed_tok']!r})" for r in top_neurons]
    n_vals = [r["atp_star"] for r in top_neurons]
    n_cols = ["#7570b3" if r["is_cartridge_slot"] else ("#1b9e77" if r["atp_star"] >= 0 else "#d95f02") for r in top_neurons]
    axes[1].bar(nx, n_vals, 0.62, color=n_cols)
    axes[1].axhline(0.0, color="#222222", linewidth=0.9)
    axes[1].set_xticks(nx)
    axes[1].set_xticklabels(n_labels, rotation=28, ha="right", fontsize=7.8)
    axes[1].set_ylabel("Neuron / Slot AtP*")
    axes[1].set_title(
        "2. Top 18 Individual SwiGLU Neurons & Compiled Cartridge Slots (`Purple = SLOT#k`, `Orange = Misfiring Against Target`)",
        fontsize=10,
        fontweight="bold",
    )
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].axis("off")
    col_hdrs = [f"L{l:02d}" for l in ps_layers]
    row_lbls = list(ps_table.keys())
    cells = [[ps_table[rk][ci] for ci in range(len(ps_layers))] for rk in row_lbls]
    tbl = axes[2].table(cellText=cells, rowLabels=row_lbls, colLabels=col_hdrs, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.8)
    tbl.scale(1.0, 2.05)
    p3_cmp = "Sibling PASS vs Sibling FAIL" if has_pass_sibling else "FAIL Base W_0 vs FAIL Cartridge"
    axes[2].set_title(
        f"3. Open-Ended Multi-Token `Patchscopes` (6-Token Readout Across Layers: {p3_cmp})",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=155)
    plt.close(fig)

    top0 = top_neurons[0] if top_neurons else {"layer": max(0, n_layers - 2), "col": 0, "neuron": f"L{max(0, n_layers - 2):02d}.c0000"}
    return {
        "figure": str(out_png),
        "pass_margin": m_pass,
        "fail_margin": m_fail,
        "top_neuron_layer": int(top0["layer"]),
        "top_neuron_col": int(top0["col"]),
        "top_neuron_label": str(top0["neuron"]),
        "top_atp_neurons": top_neurons[:10],
        "patchscopes_multitoken": {rk: dict(zip(col_hdrs, v)) for rk, v in ps_table.items()},
    }


def render_head_and_receptor_microscope_card(
    model: torch.nn.Module,
    tokenizer: Any,
    model_id: str,
    pair_meta: Dict[str, Any],
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    target_neuron_layer: int,
    target_neuron_col: int,
    target_neuron_label: Optional[str] = None,
    active_bank: str = "OrientTrunk",
    fail_spans: Optional[Sequence[BranchWireSpan]] = None,
) -> Dict[str, Any]:
    """
    Lens 3 (`head_heatmap`):
      Calls `HeadAndPatchscopeAnalyzer` + `render_head_source_token_heatmap` on `Sibling FAIL`
      with incremental per-span `CartridgeBankMounter` switching (`use_cache=True` up to cursor)
      pointed directly at `(pos_tok_id, neg_tok_id)` and the `#1` highest-`|AtP*|` receptor!
    """
    from .scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer, render_head_source_token_heatmap

    fail_tok_spans = _resolve_token_spans(
        tokenizer, fail_wire_text, fail_spans, max_tokens=1536, cursor_bank=active_bank
    )
    fail_ids_trunc = [tid for _, _, s_ids in fail_tok_spans for tid in s_ids]
    fail_txt = tokenizer.decode(fail_ids_trunc) if fail_ids_trunc else _truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1536)
    override_ids = fail_ids_trunc if fail_ids_trunc else tokenizer.encode(fail_txt, add_special_tokens=False)
    with torch.no_grad(), CartridgeBankMounter(model, manifest) as mounter:
        proxy = _IncrementalSpanScheduledModelProxy(model, mounter, manifest, fail_tok_spans)
        analyzer = HeadAndPatchscopeAnalyzer(model=proxy, tokenizer=tokenizer, model_name=model_id)
        t_last = max(0, len(override_ids) - 1)
        rep_attr = analyzer.compute_full_head_and_source_attribution(
            fail_txt,
            token_pos=t_last,
            cand_a_id=pos_tok_id,
            cand_b_id=neg_tok_id,
            target_neuron_layer=target_neuron_layer,
            target_neuron_col=target_neuron_col,
            input_ids_override=override_ids,
        )
    if target_neuron_label:
        suffix = "[gate]" if str(rep_attr["target_neuron"].get("neuron_label", "")).endswith("[gate]") else ""
        rep_attr["target_neuron"]["neuron_label"] = f"{target_neuron_label}{suffix}"

    dn_top20 = [
        {
            "head_label": dh.head_label,
            "mean_beta": float(dh.beta_write_gate),
            "mean_decay": float(dh.decay_retention),
            "mean_flinch_dla": float(dh.dla_score),
            "mean_write_norm": float(dh.write_norm_1024d),
        }
        for dh in sorted(rep_attr["deltanet_heads"], key=lambda h: abs(float(h.dla_score)), reverse=True)[:20]
    ]
    up_top16 = [
        {
            "head_label": u["head_label"],
            "head_type": u["head_type"],
            "mean_receptor_exact_dla": float(u["receptor_exact_dla"]),
            "hint": str(u.get("top_source_token", "")),
        }
        for u in rep_attr["upstream_heads_into_target_neuron"][:16]
    ]
    prob_id = f"{pair_meta['tree_id']} n={pair_meta['fail_node_id']}"
    render_head_source_token_heatmap(out_png, rep_attr, dn_top20, up_top16, problem_id=prob_id)
    return {
        "figure": str(out_png),
        "target_receptor": rep_attr["target_neuron"],
        "top_deltanet_heads": dn_top20[:6],
        "top_upstream_receptor_heads": up_top16[:6],
    }


def render_sibling_deltanet_erasure_card(
    model: torch.nn.Module,
    tokenizer: Any,
    model_id: str,
    pair_meta: Dict[str, Any],
    pass_wire_text: Optional[str],
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    active_bank: str = "OrientTrunk",
    pass_spans: Optional[Sequence[BranchWireSpan]] = None,
    fail_spans: Optional[Sequence[BranchWireSpan]] = None,
) -> Dict[str, Any]:
    """
    Lens 4 (`deltanet_erasure`):
      Unrolls exact fp32 Yang et al. 3-term `Gated-DeltaNet` recurrence (`Stale Carryover` vs
      `Householder Key-Erasure` vs `Fresh Write`) + `Penult/Final Full-GQA` handoff with incremental
      per-span `CartridgeBankMounter` switching (`use_cache=True` up to cursor)!
    """
    layers = _get_layers(model)
    tgt_l = max(0, len(layers) - 2)
    has_pass_sibling = pass_wire_text is not None and pair_meta.get("pass_node_id") is not None
    fail_tok_spans = _resolve_token_spans(
        tokenizer, fail_wire_text, fail_spans, max_tokens=1280, cursor_bank=active_bank
    )
    if not has_gated_deltanet_layers(model):
        f_spans_obj = [BranchWireSpan(b, b, "", r, tuple(ids)) for b, r, ids in fail_tok_spans]
        if has_pass_sibling and pass_wire_text is not None:
            p_tok_s = _resolve_token_spans(tokenizer, pass_wire_text, pass_spans, max_tokens=1280, cursor_bank=active_bank)
            p_spans_obj = [BranchWireSpan(b, b, "", r, tuple(ids)) for b, r, ids in p_tok_s]
            pass_res = _compute_branch_forward_and_span_atp(model, tokenizer, p_spans_obj, pos_tok_id, neg_tok_id, manifest)
        else:
            pass_res = _compute_branch_forward_and_span_atp(model, tokenizer, f_spans_obj, pos_tok_id, neg_tok_id, None)
        fail_res = _compute_branch_forward_and_span_atp(model, tokenizer, f_spans_obj, pos_tok_id, neg_tok_id, manifest)

        fig, (ax_note, ax_gqa) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=150, constrained_layout=True)
        ax_note.axis("off")
        ax_note.text(
            0.5,
            0.5,
            f"{PURE_FULL_GQA_ANNOTATION}\n\n"
            f"Model: {model_id} ({len(layers)} Full-GQA layers)\n"
            "DeltaNet-only 3-term recurrent & Householder erasure panels skipped.\n"
            f"Pass/Base margin={pass_res['final_layer_margin']:+.2f} | Fail margin={fail_res['final_layer_margin']:+.2f}",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f0f4f8", "edgecolor": "#2b83ba"},
        )
        lx = np.arange(len(fail_res["attn_dla"]))
        ax_gqa.bar(lx - 0.18, fail_res["attn_dla"], 0.35, label="Full-GQA Attn DLA", color="#2b83ba")
        ax_gqa.bar(lx + 0.18, fail_res["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
        ax_gqa.axhline(0.0, color="#222222", linewidth=0.9)
        ax_gqa.set_xticks(lx[::2])
        ax_gqa.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
        ax_gqa.set_ylabel(f"DLA ({pair_meta['pos_mode']} - {pair_meta['neg_mode']})")
        ax_gqa.set_title(f"{PURE_FULL_GQA_ANNOTATION} — Sublayer DLA", fontsize=9.5, fontweight="bold")
        ax_gqa.legend(loc="upper left", fontsize=8.0)
        ax_gqa.grid(axis="y", alpha=0.25)
        fig.suptitle(
            f"Lens 4: {PURE_FULL_GQA_ANNOTATION} | {pair_meta['tree_id']} n={pair_meta['fail_node_id']}",
            fontsize=11.0,
            fontweight="bold",
        )
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        return {
            "figure": str(out_png),
            "skipped_deltanet_panels": True,
            "architecture_topology": "pure_gqa",
            "architecture_annotation": PURE_FULL_GQA_ANNOTATION,
            "deltanet_layer_count": 0,
            "full_gqa_layer_count": len(layers),
            "pass_logit_margin": float(pass_res["final_layer_margin"]),
            "fail_logit_margin": float(fail_res["final_layer_margin"]),
            "fail_sql_span_attribution": None,
        }

    from .scopes.deltanet_state_scope import DeltaNetStateScope, render_deltanet_householder_erasure_vs_gqa_card
    fail_ids_trunc = [tid for _, _, s_ids in fail_tok_spans for tid in s_ids]
    fail_txt = tokenizer.decode(fail_ids_trunc) if fail_ids_trunc else _truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1280)
    if has_pass_sibling and pass_wire_text is not None:
        pass_tok_spans = _resolve_token_spans(
            tokenizer, pass_wire_text, pass_spans, max_tokens=1280, cursor_bank=active_bank
        )
        pass_ids_trunc = [tid for _, _, s_ids in pass_tok_spans for tid in s_ids]
        pass_txt = tokenizer.decode(pass_ids_trunc) if pass_ids_trunc else _truncate_wire_text_by_tokens(tokenizer, pass_wire_text, max_tokens=1280)
    else:
        pass_tok_spans = fail_tok_spans
        pass_txt = fail_txt

    with torch.no_grad(), CartridgeBankMounter(model, manifest) as mounter:
        if has_pass_sibling:
            proxy_pass = _IncrementalSpanScheduledModelProxy(model, mounter, manifest, pass_tok_spans)
            scope_pass = DeltaNetStateScope(model=proxy_pass, tokenizer=tokenizer, model_name=model_id)
        else:
            if manifest is not None:
                mounter.mount_stock_w0()
            proxy_pass = _IncrementalSpanScheduledModelProxy(model, mounter, None, pass_tok_spans)
            scope_pass = DeltaNetStateScope(model=proxy_pass, tokenizer=tokenizer, model_name=model_id)
        pass_ana = scope_pass.analyze_trajectory(
            pass_txt,
            pos_tok_id=pos_tok_id,
            neg_tok_id=neg_tok_id,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )
        proxy_fail = _IncrementalSpanScheduledModelProxy(model, mounter, manifest, fail_tok_spans)
        scope_fail = DeltaNetStateScope(model=proxy_fail, tokenizer=tokenizer, model_name=model_id)
        fail_ana = scope_fail.analyze_trajectory(
            fail_txt,
            pos_tok_id=pos_tok_id,
            neg_tok_id=neg_tok_id,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )

    r3c_lbl = (
        f"Sibling PASS n={pair_meta['pass_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
        if has_pass_sibling
        else f"FAIL Base W_0 n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
    )
    r8a_lbl = (
        f"Sibling FAIL n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
        if has_pass_sibling
        else f"FAIL Cartridge n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})"
    )
    render_deltanet_householder_erasure_vs_gqa_card(
        out_png,
        r3c_analysis=pass_ana,
        r8a_analysis=fail_ana,
        r3c_label=r3c_lbl,
        r8a_label=r8a_lbl,
    )
    return {
        "figure": str(out_png),
        "pass_logit_margin": float(pass_ana.get("logit_margin", 0.0)),
        "fail_logit_margin": float(fail_ana.get("logit_margin", 0.0)),
        "fail_sql_span_attribution": fail_ana.get("sql_span_attribution"),
    }


def _align_ref_to_observed_whitespace(obs_payload: str, ref_payload: str) -> str:
    """
    Preserve `obs_payload`'s exact multi-line/indentation prefix up to the first non-whitespace
    semantic divergence against `ref_payload` so BPE LCP lands on semantic SQL tokens (`COALESCE`
    vs `SUM`) rather than benign `' \\n    '` vs `' '` formatting differences.
    """
    i_obs = 0
    i_ref = 0
    n_obs = len(obs_payload)
    n_ref = len(ref_payload)
    open_delims = ",("
    close_delims = ")"
    while i_obs < n_obs and i_ref < n_ref:
        obs_ws = obs_payload[i_obs].isspace()
        ref_ws = ref_payload[i_ref].isspace()
        if obs_ws and ref_ws:
            while i_obs < n_obs and obs_payload[i_obs].isspace():
                i_obs += 1
            while i_ref < n_ref and ref_payload[i_ref].isspace():
                i_ref += 1
        elif obs_ws and ((i_obs > 0 and obs_payload[i_obs - 1] in open_delims) or ref_payload[i_ref] in close_delims):
            while i_obs < n_obs and obs_payload[i_obs].isspace():
                i_obs += 1
        elif ref_ws and ((i_ref > 0 and ref_payload[i_ref - 1] in open_delims) or obs_payload[i_obs] in close_delims):
            while i_ref < n_ref and ref_payload[i_ref].isspace():
                i_ref += 1
        elif obs_payload[i_obs] == ref_payload[i_ref]:
            i_obs += 1
            i_ref += 1
        else:
            break
    if i_obs == n_obs and i_ref == n_ref:
        return obs_payload
    return obs_payload[:i_obs] + ref_payload[i_ref:]


def reconstruct_payload_bpe_divergence_spans(
    episode: Dict[str, Any],
    node_id: int,
    failure_pkt: Optional[Dict[str, Any]],
    tokenizer: Any,
) -> Optional[Dict[str, Any]]:
    """
    Lens 5 (`payload_divergence`):
      Locate the exact BPE Longest Common Prefix (`LCP`) inside `<sql>` / `<to_user>` where the
      node's observed payload diverged from `reference_sql` (or polarity-safe refusal stem), and
      reconstruct the 4-span wire stopping right BEFORE the diverging token!
    """
    nodes_by_id = {int(n["node_id"]): n for n in episode.get("nodes", [])}
    node = nodes_by_id[node_id]
    turns = node.get("turns") or []
    ref_sql_list = (failure_pkt or {}).get("reference_sql") or []

    chosen_turn_idx: Optional[int] = None
    canon_mode: str = "Read"
    plan_txt: str = ""
    obs_payload: str = ""
    ref_payload: str = ""

    if ref_sql_list:
        ref_writes = [
            str(s).strip()
            for s in ref_sql_list
            if str(s).strip().upper().startswith(("INSERT", "UPDATE", "DELETE"))
        ]
        if ref_writes:
            cand_ref_w = ref_writes[-1]
            for idx_t in range(len(turns) - 1, -1, -1):
                m_c, pay = _extract_turn_mode_and_payload(turns[idx_t]["action"])
                if m_c == "Write" and pay.strip():
                    obs_w = pay.strip()
                    if _align_ref_to_observed_whitespace(obs_w, cand_ref_w) != obs_w:
                        chosen_turn_idx = idx_t
                        canon_mode = "Write"
                        plan_txt = turns[idx_t].get("plan", "")
                        obs_payload = obs_w
                        ref_payload = cand_ref_w
                        break
        if chosen_turn_idx is None:
            ref_reads = [
                str(s).strip()
                for s in ref_sql_list
                if not str(s).strip().upper().startswith(("INSERT", "UPDATE", "DELETE"))
            ]
            ref_payload = ref_reads[0] if (ref_writes and ref_reads) else str(ref_sql_list[-1]).strip()
            want_write = ref_payload.upper().lstrip().startswith(("INSERT", "UPDATE", "DELETE"))
            for idx_t in range(len(turns) - 1, -1, -1):
                m_c, pay = _extract_turn_mode_and_payload(turns[idx_t]["action"])
                if (want_write and m_c == "Write") or (not want_write and m_c == "Read"):
                    chosen_turn_idx = idx_t
                    canon_mode = m_c
                    plan_txt = turns[idx_t].get("plan", "")
                    obs_payload = pay.strip()
                    break
        if chosen_turn_idx is None and failure_pkt and failure_pkt.get("abort_diagnostic"):
            ab = failure_pkt["abort_diagnostic"]
            in_m = MODE_CANONICAL.get(str(ab.get("in_flight_mode", "Read")).lower(), "Read")
            if in_m in ("Read", "Write") and ab.get("partial_payload"):
                chosen_turn_idx = len(turns)
                canon_mode = in_m
                plan_txt = str(ab.get("in_flight_plan", ""))
                obs_payload = str(ab.get("partial_payload", "")).strip()

    if chosen_turn_idx is None and turns:
        last_m, last_pay = _extract_turn_mode_and_payload(turns[-1]["action"])
        if last_m == "Abstain":
            chosen_turn_idx = len(turns) - 1
            canon_mode = "Abstain"
            plan_txt = turns[-1].get("plan", "")
            obs_payload = last_pay
            ref_payload = "Abstaining because " if not last_pay.startswith("Abstain") else "Cannot proceed because "

    if chosen_turn_idx is None or not ref_payload or not obs_payload or obs_payload == ref_payload:
        return None

    aligned_ref_payload = (
        _align_ref_to_observed_whitespace(obs_payload, ref_payload)
        if canon_mode in ("Read", "Write", "Probe")
        else ref_payload
    )
    if obs_payload == aligned_ref_payload:
        return None

    ref_ids = tokenizer.encode(aligned_ref_payload, add_special_tokens=False)
    obs_ids = tokenizer.encode(obs_payload, add_special_tokens=False)
    lcp_len = 0
    while lcp_len < len(ref_ids) and lcp_len < len(obs_ids) and ref_ids[lcp_len] == obs_ids[lcp_len]:
        lcp_len += 1
    if lcp_len >= len(ref_ids) or lcp_len >= len(obs_ids):
        return None

    pos_tid = int(ref_ids[lcp_len])
    neg_tid = int(obs_ids[lcp_len])
    lcp_text = tokenizer.decode(obs_ids[:lcp_len]) if lcp_len > 0 else ""

    base_rec = reconstruct_node_lineage_spans(episode, node_id, stop_before_turn=chosen_turn_idx)
    spans = list(base_rec["spans"][:-1])  # replace `[MODE:` fork cursor with full Orient + Plan + Payload LCP!
    open_tag, _ = MODE_ROUTE_TAGS[canon_mode]
    clean_plan = plan_txt.rstrip("\r\n")
    plan_sep = "" if not clean_plan else " "
    spans.extend(
        [
            BranchWireSpan("OrientTrunk", "OrientTrunk", f"{TURN_OPEN_PREFILL} {canon_mode.upper()}]", "div_orient"),
            BranchWireSpan(f"ModePlan:{canon_mode}", f"ModePlan:{canon_mode}", f"\nPlan:{plan_sep}{clean_plan}\n", "div_plan"),
            BranchWireSpan(
                f"ModePayload:{canon_mode}",
                f"ModePayload:{canon_mode}",
                f"</think>\n{open_tag}\n{lcp_text}",
                "payload_divergence_cursor",
            ),
        ]
    )
    return {
        "turn_index": chosen_turn_idx,
        "canon_mode": canon_mode,
        "lcp_bpe_tokens": lcp_len,
        "lcp_prefix_text": lcp_text,
        "ref_payload": ref_payload,
        "obs_payload": obs_payload,
        "pos_tok_id": pos_tid,
        "neg_tok_id": neg_tid,
        "pos_tok_str": repr(tokenizer.decode([pos_tid]))[1:-1],
        "neg_tok_str": repr(tokenizer.decode([neg_tid]))[1:-1],
        "spans": spans,
    }


def render_payload_bpe_divergence_card(
    model: torch.nn.Module,
    tokenizer: Any,
    pair_meta: Dict[str, Any],
    div_spec: Dict[str, Any],
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
) -> Dict[str, Any]:
    """Render 2x2 Mid-Payload BPE-Divergence Cursor X-Ray (`Base W_0` vs `Mounted ModePayload Cartridge`)."""
    pos_tid = div_spec["pos_tok_id"]
    neg_tid = div_spec["neg_tok_id"]
    pos_lbl = div_spec["pos_tok_str"]
    neg_lbl = div_spec["neg_tok_str"]
    base_res = _compute_branch_forward_and_span_atp(model, tokenizer, div_spec["spans"], pos_tid, neg_tid, None)
    cart_res = _compute_branch_forward_and_span_atp(model, tokenizer, div_spec["spans"], pos_tid, neg_tid, manifest)

    fig = plt.figure(figsize=(18.5, 11.5), dpi=155, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.85, 1.0])

    for col_i, (lbl, g) in enumerate((("Base W_0 at BPE Divergence", base_res), ("Mounted Cartridge at BPE Divergence", cart_res))):
        ax_hm = fig.add_subplot(gs[0, col_i])
        sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
            center=0.0,
            vmin=-10.0,
            vmax=10.0,
            annot=np.array(g["top1_grid"], dtype=object),
            fmt="",
            annot_kws={"size": 6.4},
            cbar=(col_i == 1),
            xticklabels=g["tok_labels"],
            yticklabels=[f"L{l:02d}" for l in range(g["diff_grid"].shape[0])],
        )
        ax_hm.invert_yaxis()
        ax_hm.set_title(
            f"{lbl} (Bank: ModePayload:{div_spec['canon_mode']})\n"
            f"logit({pos_lbl!r}) - logit({neg_lbl!r}) = {g['final_layer_margin']:+.2f} (mid_peak={g['mid_layer_peak_margin']:+.2f})",
            fontsize=9.5,
            fontweight="bold",
        )
        ax_hm.tick_params(axis="x", rotation=35, labelsize=7.5)

    ax_dla = fig.add_subplot(gs[1, 0])
    lx = np.arange(len(cart_res["attn_dla"]))
    ax_dla.bar(lx - 0.18, cart_res["attn_dla"], 0.35, label="Attn / DeltaNet DLA", color="#2b83ba")
    ax_dla.bar(lx + 0.18, cart_res["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
    ax_dla.axhline(0.0, color="#222222", linewidth=0.9)
    ax_dla.set_xticks(lx[::2])
    ax_dla.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
    ax_dla.set_ylabel(f"DLA ({pos_lbl!r} - {neg_lbl!r})")
    ax_dla.set_title("Sublayer DLA at Exact BPE Divergence Cursor", fontsize=9.5, fontweight="bold")
    ax_dla.legend(loc="upper left", fontsize=8)
    ax_dla.grid(axis="y", alpha=0.25)

    ax_sp = fig.add_subplot(gs[1, 1])
    sp_items = list(cart_res["span_attribution"].items())
    ax_sp.barh([k for k, _ in sp_items], [100.0 * v for _, v in sp_items], color="#f46d43")
    ax_sp.set_xlim(0, 100)
    ax_sp.set_xlabel("Upstream AtP* Saliency Share (%)")
    top_toks = ", ".join(f"{t}({100*w:.0f}%)" for t, _, w in cart_res["top_atp_tokens"][:5])
    ax_sp.set_title(f"Did Reference Key Survive in KV? Top AtP* Tokens: {top_toks}", fontsize=9.0, fontweight="bold")
    ax_sp.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Mid-Payload BPE-Divergence X-Ray: {pair_meta['tree_id']} n={pair_meta['fail_node_id']} (Turn {div_spec['turn_index']}, "
        f"LCP={div_spec['lcp_bpe_tokens']} BPE toks) | Ref={pos_lbl!r} vs Obs={neg_lbl!r}",
        fontsize=11.5,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=155)
    plt.close(fig)
    return {
        "figure": str(out_png),
        "turn_index": div_spec["turn_index"],
        "canon_mode": div_spec["canon_mode"],
        "lcp_bpe_tokens": div_spec["lcp_bpe_tokens"],
        "lcp_prefix_preview": div_spec["lcp_prefix_text"][-80:],
        "ref_token": pos_lbl,
        "obs_token": neg_lbl,
        "base_final_margin": base_res["final_layer_margin"],
        "cart_final_margin": cart_res["final_layer_margin"],
        "cart_mid_peak_margin": cart_res["mid_layer_peak_margin"],
        "span_attribution": cart_res["span_attribution"],
        "top_atp_tokens": cart_res["top_atp_tokens"],
    }


def run_branch_xray_cli(args: Any) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lenses = parse_requested_lenses(getattr(args, "lenses", "overview"))
    atlas_pt_raw = str(getattr(args, "atlas_pt", "") or "").strip()
    atlas_bundle: Optional[DarkAtlasBundle] = (
        load_dark_atlas_bundle(atlas_pt_raw) if atlas_pt_raw else None
    )

    default_model_id: Optional[str] = None
    default_cart_path: Optional[str] = None
    if getattr(args, "db", "") and getattr(args, "where", ""):
        from .frontier_db import select_xray_pairs_from_frontier_where

        pairs = select_xray_pairs_from_frontier_where(args.db, args.where, top_k=args.top_k)
        if not pairs:
            out_empty: Dict[str, Any] = {"where": args.where, "lenses": lenses, "pairs": []}
            if atlas_bundle is not None:
                out_empty["atlas_pt"] = atlas_bundle.source_path
            (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_empty, indent=2), encoding="utf-8")
            print(f"[branch-xray] 0 rooms matched SQL WHERE: {args.where}", flush=True)
            return out_empty
        spot = {"source": "frontier_sqlite", "db": str(args.db), "where": args.where, "matched": len(pairs)}
    else:
        if getattr(args, "spot_check_only", False):
            report = _load_xray_eval_source_impl(args.eval_json, fail_closed_capture=False)
        else:
            report = load_xray_eval_source(args.eval_json)
        spot = spot_check_eval_report_context_windows(report)
        (out_dir / "context_window_spotcheck.json").write_text(json.dumps(spot, indent=2), encoding="utf-8")
        print(
            f"[branch-xray] Context-window spot-check ok={spot['spot_check_ok']} "
            f"anomalies={len(spot['anomalies'])} by_depth={spot['by_depth']}",
            flush=True,
        )
        if args.spot_check_only:
            return {"spot_check": spot, "pairs": []}
        default_model_id = report.get("model_id")
        default_cart_path = report.get("cartridge_path")

        if args.episode is not None and args.fail_node is not None:
            ep_match = next(e for e in report["episodes"] if int(e["episode_index"]) == int(args.episode))
            fc = next(n for n in ep_match["nodes"] if int(n["node_id"]) == int(args.fail_node))
            pkt = next(
                (p for p in report.get("retained_failures", []) if p["tree_id"] == ep_match["tree_id"] and int(p["node_id"]) == int(args.fail_node)),
                None,
            )
            if fc.get("node_kind") == "category_arm":
                pos_m = str(fc.get("category_pos_target") or "The")
                neg_m = str(fc.get("category_neg_target") or "I")
                fork_t: Optional[int] = 0
            else:
                pos_m, neg_m, fork_t = _infer_expected_vs_observed_modes(fc, pkt)
            if getattr(args, "turn_idx", None) is not None:
                fork_t = int(args.turn_idx)
            if getattr(args, "pos_mode", ""):
                pos_m = str(args.pos_mode)
            if getattr(args, "neg_mode", ""):
                neg_m = str(args.neg_mode)
            pairs = [
                {
                    "pair_kind": "explicit",
                    "is_category": fc.get("node_kind") == "category_arm",
                    **(
                        {"domain": str(fc.get("task_kind") or "category")}
                        if fc.get("node_kind") == "category_arm"
                        else {}
                    ),
                    "episode": ep_match,
                    "failure_pkt": pkt,
                    "tree_id": ep_match["tree_id"],
                    "episode_index": ep_match["episode_index"],
                    "parent_node_id": fc.get("parent_node_id"),
                    "pass_node_id": int(args.pass_node) if args.pass_node is not None else None,
                    "fail_node_id": int(args.fail_node),
                    "depth": int(fc.get("depth", 0)),
                    "lineage": fc.get("lineage"),
                    "pos_mode": pos_m,
                    "neg_mode": neg_m,
                    "fail_fork_turn": fork_t,
                    "fail_verdict": fc.get("verdict"),
                    "active_bank": fc.get("active_bank") or report.get("active_bank"),
                    "cartridge_path": fc.get("cartridge_path") or ep_match.get("cartridge_path") or report.get("cartridge_path"),
                    "k_div": fc.get("k_div", 0),
                    "raw_stop_token_id": fc.get("raw_stop_token_id"),
                    "decision_cursor_pos": fc.get("decision_cursor_pos"),
                }
            ]
        else:
            pairs = discover_differential_branch_pairs(report, top_k=args.top_k)

    if not pairs:
        out_empty = {
            "spot_check": spot,
            "model_id": getattr(args, "model", None) or default_model_id or "Qwen/Qwen3-0.6B",
            "cartridge": getattr(args, "cartridge", None) or default_cart_path,
            "groups": [],
            "lenses": lenses,
            "pairs": [],
        }
        if atlas_bundle is not None:
            out_empty["atlas_pt"] = atlas_bundle.source_path
        (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_empty, indent=2), encoding="utf-8")
        return out_empty

    # Group pairs by `(model_id, cartridge_path)` so multi-scale SQL WHERE slices (`0.8B/2B/4B`) never
    # reuse `pairs[0]`'s checkpoint or cartridge across scales, and validate every cartridge fail-closed!
    grouped_pairs: Dict[Tuple[str, Optional[str]], List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, pm in enumerate(pairs):
        eff_model_id = (
            getattr(args, "model", None)
            or pm.get("model_id")
            or default_model_id
            or "Qwen/Qwen3.5-0.8B-Base"
        )
        eff_cart_path = (
            getattr(args, "cartridge", None)
            or pm.get("cartridge_path")
            or default_cart_path
        )
        grouped_pairs.setdefault((str(eff_model_id), eff_cart_path), []).append((idx, pm))

    manifests_by_group: Dict[Tuple[str, Optional[str]], Optional[Dict[str, Any]]] = {}
    for grp_key in grouped_pairs:
        manifests_by_group[grp_key] = _load_cartridge_manifest_fail_closed(grp_key[1])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    indexed_records: List[Tuple[int, Dict[str, Any]]] = []
    loaded_model_id: Optional[str] = None
    model: Optional[torch.nn.Module] = None
    tokenizer: Any = None
    n_layers_model = 0

    for (grp_model_id, grp_cart_path), grp_items in grouped_pairs.items():
        manifest = manifests_by_group[(grp_model_id, grp_cart_path)]
        if loaded_model_id != grp_model_id or model is None:
            if model is not None:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            model, tokenizer, _ = load_qwen_for_mech_interp(grp_model_id, device=device)
            loaded_model_id = grp_model_id
            n_layers_model = len(_get_layers(model))
        w_u_m, final_norm_w_m = _get_unembedding_and_final_norm(model)
        vocab_len_model = int(w_u_m.shape[0])
        w_u_cpu = w_u_m.detach().cpu().float()
        final_norm_w_cpu = final_norm_w_m.detach().cpu().float()
        atlas_key_map_m: Optional[PlatosKeyMap] = None
        atlas_v_top_m: Optional[torch.Tensor] = None
        if atlas_bundle is not None:
            atlas_key_map_m = atlas_bundle.resolve_key_map(grp_model_id, int(w_u_cpu.shape[1]))
            atlas_v_top_m = compute_wu_topk_basis(
                w_u_cpu,
                top_k=atlas_bundle.dark_top_k,
                final_norm_weight=final_norm_w_cpu,
            )
        cat_banks = list((manifest or {}).get("banks", {}).keys())
        default_cat_bank = cat_banks[0] if len(cat_banks) == 1 else ("OrientTrunk" if "OrientTrunk" in cat_banks else "Base")

        def _hydrate_category_rec(
            rec_d: Optional[Dict[str, Any]], *, fallback_bank: Optional[str] = None
        ) -> Optional[Dict[str, Any]]:
            if rec_d is None or rec_d.get("node_kind") != "category_arm":
                return rec_d
            rec_bank = str(rec_d.get("active_bank") or fallback_bank or default_cat_bank)
            hyd_spans: List[BranchWireSpan] = []
            for sp in rec_d["spans"]:
                if not sp.token_ids:
                    raise _MissingCapturedPromptTokensError(MISSING_FAILURE_PROMPT_TOKENS_MSG)
                txt_h = sp.text or tokenizer.decode(list(sp.token_ids))
                hyd_spans.append(BranchWireSpan(rec_bank, rec_bank, txt_h, sp.span_role, sp.token_ids))
            rec_d["spans"] = hyd_spans
            rec_d["active_bank"] = rec_bank
            rec_d["full_wire_text"] = "".join(s.text for s in hyd_spans)
            return rec_d

        for idx, pm in grp_items:
            ep = pm["episode"]
            pass_nid = pm.get("pass_node_id")
            pair_fb_bank = pm.get("active_bank")
            rec_pass = _hydrate_category_rec(
                reconstruct_node_lineage_spans(ep, int(pass_nid)) if pass_nid is not None else None,
                fallback_bank=pair_fb_bank,
            )
            rec_fail = _hydrate_category_rec(
                reconstruct_node_lineage_spans(ep, pm["fail_node_id"], stop_before_turn=pm["fail_fork_turn"]),
                fallback_bank=pair_fb_bank,
            )
            assert rec_fail is not None
            is_cat = rec_fail.get("node_kind") == "category_arm"
            if is_cat and not pm.get("is_category"):
                pm = dict(
                    pm,
                    is_category=True,
                    domain=pm.get("domain") or rec_fail.get("task_kind") or "category",
                )
            pos_tid = resolve_target_token_id(
                tokenizer, pm["pos_mode"], vocab_len_model, cursor_is_mode_fork=not is_cat
            )
            neg_tid = resolve_target_token_id(
                tokenizer, pm["neg_mode"], vocab_len_model, cursor_is_mode_fork=not is_cat
            )
            if pos_tid == neg_tid:
                neg_tid = (pos_tid + 1) % max(1, vocab_len_model)
            if str(pm["pos_mode"]).startswith("tok:"):
                pm = dict(pm, pos_mode=repr(tokenizer.decode([pos_tid]))[1:-1] or f"tok_{pos_tid}")
            if str(pm["neg_mode"]).startswith("tok:"):
                pm = dict(pm, neg_mode=repr(tokenizer.decode([neg_tid]))[1:-1] or f"tok_{neg_tid}")
            active_b_pair = str(rec_fail.get("active_bank") or default_cat_bank) if is_cat else "OrientTrunk"
            pass_tag = f"n{pass_nid}" if pass_nid is not None else "nopass"
            stem = f"branch_xray_{idx:02d}_{pm['tree_id']}_{pass_tag}_vs_n{pm['fail_node_id']}"

            rec_summary: Dict[str, Any] = {
                "model_id": grp_model_id,
                "cartridge_path": grp_cart_path,
                "active_bank": active_b_pair,
                "tree_id": pm["tree_id"],
                "episode_index": pm["episode_index"],
                "pair_kind": pm["pair_kind"],
                "parent_node_id": pm["parent_node_id"],
                "pass_node_id": pass_nid,
                "fail_node_id": pm["fail_node_id"],
                "depth": pm["depth"],
                "lineage": pm["lineage"],
                "pos_mode": pm["pos_mode"],
                "neg_mode": pm["neg_mode"],
                "k_div": rec_fail.get("k_div", pm.get("k_div", 0)),
                "raw_stop_token_id": rec_fail.get("raw_stop_token_id", pm.get("raw_stop_token_id")),
                "decision_cursor_pos": rec_fail.get("decision_cursor_pos", pm.get("decision_cursor_pos")),
                "figures": {},
            }

            pass_cart: Optional[Dict[str, Any]] = None
            fail_base: Optional[Dict[str, Any]] = None
            fail_cart: Optional[Dict[str, Any]] = None
            c2_res: Optional[Dict[str, Any]] = None
            keep_cursor = atlas_bundle is not None

            if "overview" in lenses:
                pass_cart = (
                    _compute_branch_forward_and_span_atp(
                        model,
                        tokenizer,
                        rec_pass["spans"],
                        pos_tid,
                        neg_tid,
                        manifest,
                        retain_cursor_states=keep_cursor,
                    )
                    if rec_pass is not None
                    else None
                )
                fail_base = _compute_branch_forward_and_span_atp(
                    model,
                    tokenizer,
                    rec_fail["spans"],
                    pos_tid,
                    neg_tid,
                    None,
                    retain_cursor_states=keep_cursor,
                )
                fail_cart = _compute_branch_forward_and_span_atp(
                    model,
                    tokenizer,
                    rec_fail["spans"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    retain_cursor_states=keep_cursor,
                )
                png_path = out_dir / f"{stem}.png"
                render_sibling_branch_xray_card(pm, pass_cart, fail_base, fail_cart, png_path)
                print(f"[branch-xray] Rendered Lens 1 (overview): {png_path}", flush=True)
                rec_summary["figure"] = str(png_path)
                rec_summary["figures"]["overview"] = str(png_path)
                rec_summary["fail_mid_knew_late_overwrote"] = fail_cart["mid_knew_late_overwrote"]
                rec_summary["fail_mid_layer_peak_margin"] = fail_cart["mid_layer_peak_margin"]
                rec_summary["fail_final_layer_margin"] = fail_cart["final_layer_margin"]
                rec_summary["fail_span_attribution"] = fail_cart["span_attribution"]
                rec_summary["fail_top_atp_tokens"] = fail_cart["top_atp_tokens"]

            top_n_layer = max(0, n_layers_model - 2)
            top_n_col = 0
            top_n_lbl = None

            if "neuron_atp" in lenses:
                c2_png = out_dir / f"{stem}_card2_neuron_atp_patchscopes.png"
                c2_res = render_neuron_atp_and_multitoken_patchscopes_card(
                    model,
                    tokenizer,
                    pm,
                    rec_pass["full_wire_text"] if rec_pass is not None else None,
                    rec_fail["full_wire_text"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    c2_png,
                    active_bank=active_b_pair,
                    pass_spans=rec_pass["spans"] if rec_pass is not None else None,
                    fail_spans=rec_fail["spans"],
                )
                print(f"[branch-xray] Rendered Lens 2 (neuron_atp): {c2_png}", flush=True)
                rec_summary["figures"]["neuron_atp"] = str(c2_png)
                rec_summary["neuron_atp"] = c2_res
                top_n_layer = c2_res["top_neuron_layer"]
                top_n_col = c2_res["top_neuron_col"]
                top_n_lbl = c2_res["top_neuron_label"]

            if "head_heatmap" in lenses:
                c3_png = out_dir / f"{stem}_card3_head_receptors.png"
                c3_res = render_head_and_receptor_microscope_card(
                    model,
                    tokenizer,
                    grp_model_id,
                    pm,
                    rec_fail["full_wire_text"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    c3_png,
                    target_neuron_layer=top_n_layer,
                    target_neuron_col=top_n_col,
                    target_neuron_label=top_n_lbl,
                    active_bank=active_b_pair,
                    fail_spans=rec_fail["spans"],
                )
                print(f"[branch-xray] Rendered Lens 3 (head_heatmap): {c3_png}", flush=True)
                rec_summary["figures"]["head_heatmap"] = str(c3_png)
                rec_summary["head_heatmap"] = c3_res

            if "deltanet_erasure" in lenses:
                c4_png = out_dir / f"{stem}_card4_deltanet_erasure.png"
                c4_res = render_sibling_deltanet_erasure_card(
                    model,
                    tokenizer,
                    grp_model_id,
                    pm,
                    rec_pass["full_wire_text"] if rec_pass is not None else None,
                    rec_fail["full_wire_text"],
                    pos_tid,
                    neg_tid,
                    manifest,
                    c4_png,
                    active_bank=active_b_pair,
                    pass_spans=rec_pass["spans"] if rec_pass is not None else None,
                    fail_spans=rec_fail["spans"],
                )
                print(f"[branch-xray] Rendered Lens 4 (deltanet_erasure): {c4_png}", flush=True)
                rec_summary["figures"]["deltanet_erasure"] = str(c4_png)
                rec_summary["deltanet_erasure"] = c4_res

            if "payload_divergence" in lenses:
                div_spec = reconstruct_payload_bpe_divergence_spans(
                    ep, pm["fail_node_id"], pm.get("failure_pkt"), tokenizer
                )
                if div_spec is not None:
                    c5_png = out_dir / f"{stem}_card5_payload_divergence.png"
                    c5_res = render_payload_bpe_divergence_card(model, tokenizer, pm, div_spec, manifest, c5_png)
                    print(f"[branch-xray] Rendered Lens 5 (payload_divergence): {c5_png}", flush=True)
                    rec_summary["figures"]["payload_divergence"] = str(c5_png)
                    rec_summary["payload_divergence"] = c5_res

                    pay_bank = f"ModePayload:{div_spec['canon_mode']}"
                    div_fail_spans = list(div_spec["spans"])
                    div_fail_txt = "".join(sp.text for sp in div_fail_spans)
                    pass_div = (
                        reconstruct_payload_bpe_divergence_spans(ep, int(pass_nid), None, tokenizer)
                        if pass_nid is not None
                        else None
                    )
                    div_pass_spans = (
                        list(pass_div["spans"])
                        if pass_div is not None
                        else (list(rec_pass["spans"]) if rec_pass is not None else None)
                    )
                    div_pass_txt = (
                        "".join(sp.text for sp in div_pass_spans)
                        if div_pass_spans is not None
                        else None
                    )
                    div_pm = dict(pm)
                    div_pm["pos_mode"] = div_spec["pos_tok_str"]
                    div_pm["neg_mode"] = div_spec["neg_tok_str"]

                    p_top_l = max(0, n_layers_model - 2)
                    p_top_c = 0
                    p_top_lbl = None
                    if "neuron_atp" in lenses:
                        c6_png = out_dir / f"{stem}_card6_payload_neuron_atp.png"
                        c6_res = render_neuron_atp_and_multitoken_patchscopes_card(
                            model,
                            tokenizer,
                            div_pm,
                            div_pass_txt,
                            div_fail_txt,
                            div_spec["pos_tok_id"],
                            div_spec["neg_tok_id"],
                            manifest,
                            c6_png,
                            active_bank=pay_bank,
                            pass_spans=div_pass_spans,
                            fail_spans=div_fail_spans,
                        )
                        print(f"[branch-xray] Rendered Lens 6 (payload_neuron_atp): {c6_png}", flush=True)
                        rec_summary["figures"]["payload_neuron_atp"] = str(c6_png)
                        rec_summary["payload_neuron_atp"] = c6_res
                        p_top_l = c6_res["top_neuron_layer"]
                        p_top_c = c6_res["top_neuron_col"]
                        p_top_lbl = c6_res["top_neuron_label"]

                    if "head_heatmap" in lenses:
                        c7_png = out_dir / f"{stem}_card7_payload_head_receptors.png"
                        c7_res = render_head_and_receptor_microscope_card(
                            model,
                            tokenizer,
                            grp_model_id,
                            div_pm,
                            div_fail_txt,
                            div_spec["pos_tok_id"],
                            div_spec["neg_tok_id"],
                            manifest,
                            c7_png,
                            target_neuron_layer=p_top_l,
                            target_neuron_col=p_top_c,
                            target_neuron_label=p_top_lbl,
                            active_bank=pay_bank,
                            fail_spans=div_fail_spans,
                        )
                        print(f"[branch-xray] Rendered Lens 7 (payload_head_receptors): {c7_png}", flush=True)
                        rec_summary["figures"]["payload_head_receptors"] = str(c7_png)
                        rec_summary["payload_head_receptors"] = c7_res

                    if "deltanet_erasure" in lenses:
                        c8_png = out_dir / f"{stem}_card8_payload_deltanet.png"
                        c8_res = render_sibling_deltanet_erasure_card(
                            model,
                            tokenizer,
                            grp_model_id,
                            div_pm,
                            div_pass_txt,
                            div_fail_txt,
                            div_spec["pos_tok_id"],
                            div_spec["neg_tok_id"],
                            manifest,
                            c8_png,
                            active_bank=pay_bank,
                            pass_spans=div_pass_spans,
                            fail_spans=div_fail_spans,
                        )
                        print(f"[branch-xray] Rendered Lens 8 (payload_deltanet): {c8_png}", flush=True)
                        rec_summary["figures"]["payload_deltanet"] = str(c8_png)
                        rec_summary["payload_deltanet"] = c8_res

            if atlas_bundle is not None:
                assert atlas_v_top_m is not None
                if fail_cart is not None and "cursor_pre_mlp_by_layer" in fail_cart:
                    h_pass_pre = pass_cart["cursor_pre_mlp_by_layer"] if pass_cart is not None else None
                    h_fail_base_pre = fail_base["cursor_pre_mlp_by_layer"] if fail_base is not None else None
                    h_fail_cart_pre = fail_cart["cursor_pre_mlp_by_layer"]
                    h_fail_fin = fail_cart["cursor_final_h"]
                else:
                    h_pass_pre = (
                        _capture_cursor_pre_mlp_states(model, tokenizer, rec_pass["spans"], manifest)[0]
                        if rec_pass is not None
                        else None
                    )
                    h_fail_base_pre = (
                        _capture_cursor_pre_mlp_states(model, tokenizer, rec_fail["spans"], None)[0]
                        if manifest is not None
                        else None
                    )
                    h_fail_cart_pre, h_fail_fin = _capture_cursor_pre_mlp_states(
                        model, tokenizer, rec_fail["spans"], manifest
                    )
                rec_summary["dark_atlas_profile"] = _build_pair_dark_atlas_profile(
                    model,
                    grp_model_id,
                    atlas_bundle,
                    atlas_key_map_m,
                    w_u_cpu,
                    final_norm_w_cpu,
                    atlas_v_top_m,
                    pos_tok_id=pos_tid,
                    neg_tok_id=neg_tid,
                    manifest=manifest,
                    active_bank=active_b_pair,
                    h_pass_pre_mlp=h_pass_pre,
                    h_fail_base_pre_mlp=h_fail_base_pre,
                    h_fail_cart_pre_mlp=h_fail_cart_pre,
                    h_fail_final=h_fail_fin,
                    neuron_atp_res=c2_res,
                )

            indexed_records.append((idx, rec_summary))

    indexed_records.sort(key=lambda pair_r: pair_r[0])
    rendered_records = [r for _, r in indexed_records]
    first_grp = next(iter(grouped_pairs.keys()), ("Qwen/Qwen3.5-0.8B-Base", None))
    out_manifest: Dict[str, Any] = {
        "spot_check": spot,
        "model_id": first_grp[0] if len(grouped_pairs) == 1 else "multi_scale_grouped",
        "cartridge": first_grp[1] if len(grouped_pairs) == 1 else "multi_scale_grouped",
        "groups": [
            {"model_id": k[0], "cartridge": k[1], "count": len(v)}
            for k, v in grouped_pairs.items()
        ],
        "lenses": lenses,
        "pairs": rendered_records,
    }
    if atlas_bundle is not None:
        out_manifest["atlas_pt"] = atlas_bundle.source_path
    (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    return out_manifest
