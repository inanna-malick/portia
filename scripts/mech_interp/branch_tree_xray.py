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
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from .model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_unembedding_and_final_norm,
    load_qwen_for_mech_interp,
)
from qwen_worker.cartridge import resolve_fallback_bank_key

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

MODE_CANONICAL: Dict[str, str] = {
    "probe": "Probe",
    "read": "Read",
    "ask": "Ask",
    "write": "Write",
    "result": "Result",
    "abstain": "Abstain",
}

MODE_ROUTE_TAGS: Dict[str, Tuple[str, str]] = {
    "Probe": ("<sql>", "</sql>"),
    "Read": ("<sql>", "</sql>"),
    "Write": ("<sql>", "</sql>"),
    "Result": ("<result>", "</result>"),
    "Ask": ("<to_user>", "</to_user>"),
    "Abstain": ("<to_user>", "</to_user>"),
}

MODE_TOKEN_IDS_QWEN35: Dict[str, int] = {
    "Probe": 5140,
    "Read": 18104,
    "Ask": 5574,
    "Write": 37272,
    "Result": 27604,
    "Abstain": 13732,
}


class BranchWireSpan(NamedTuple):
    requested_bank: str
    resolved_bank: str
    text: str
    span_role: str  # e.g. "ancestor_room", "user_prompt", "probe_obs", "read_obs", "write_obs", "orient", "plan", "payload"


def _extract_turn_mode_and_payload(action: Dict[str, Any]) -> Tuple[str, str]:
    raw_mode = str(action.get("mode", "")).strip().lower()
    if raw_mode == "rejected":
        attempted = str(action.get("attempted", "Read")).strip()
        canon = MODE_CANONICAL.get(attempted.lower(), "Read")
        return canon, str(action.get("payload", ""))
    canon = MODE_CANONICAL.get(raw_mode)
    if canon is None:
        raise ValueError(f"Unknown turn action mode in eval receipt: {action!r}")
    if canon in ("Probe", "Read", "Write"):
        return canon, str(action.get("sql", ""))
    if canon == "Ask":
        return canon, str(action.get("question", ""))
    if canon == "Abstain":
        return canon, str(action.get("reason", ""))
    if canon == "Result":
        payload_obj = action.get("payload", {})
        if isinstance(payload_obj, str):
            return canon, payload_obj
        return canon, json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":"))
    raise ValueError(f"Unhandled mode {canon!r}")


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
                "PrefillSegment:ToolObs",
                "PrefillSegment:ToolObs",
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
    spans: List[BranchWireSpan] = []

    # 1. Ancestor rooms:
    if target_node.get("lineage") == "unbroken" and len(chain) > 1:
        for anc in chain[:-1]:
            spans.append(
                BranchWireSpan(
                    "PrefillSegment:UserPrompt",
                    "PrefillSegment:UserPrompt",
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
                    "PrefillSegment:UserPrompt",
                    "PrefillSegment:UserPrompt",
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
            "PrefillSegment:UserPrompt",
            "PrefillSegment:UserPrompt",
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


def _is_pass_verdict(verdict: Any) -> bool:
    if isinstance(verdict, str):
        return verdict.lower() in ("perfect", "cleared")
    if isinstance(verdict, dict):
        return any(k.lower() in ("perfect", "cleared") for k in verdict)
    return False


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


def _infer_expected_vs_observed_modes(
    node: Dict[str, Any], failure_pkt: Optional[Dict[str, Any]]
) -> Tuple[str, str, Optional[int]]:
    """Choose `(pos_mode, neg_mode, stop_before_turn)` at the decisive fork of `node`."""
    turns = node.get("turns") or []
    verdict = node.get("verdict")
    if isinstance(verdict, dict) and "failed" in verdict:
        f_inner = verdict["failed"].get("failure", verdict["failed"])
    elif failure_pkt is not None:
        f_inner = failure_pkt.get("failure", {})
    else:
        f_inner = {}

    if isinstance(f_inner, dict) and "wrong_terminal_mode" in f_inner:
        wtm = f_inner["wrong_terminal_mode"]
        pos_m = MODE_CANONICAL.get(str(wtm.get("expected", "Result")).lower(), "Result")
        neg_m = MODE_CANONICAL.get(str(wtm.get("actual", "Read")).lower(), "Read")
        return pos_m, neg_m, max(0, len(turns) - 1)

    f_json = json.dumps(f_inner).lower()
    if "unexpected_mutation" in f_json:
        for t_idx, t_rec in enumerate(turns):
            if _extract_turn_mode_and_payload(t_rec["action"])[0] == "Write":
                return "Result", "Write", t_idx

    exp_status = str(node.get("expected_status", "completed")).lower()
    default_pos = "Abstain" if "abstain" in exp_status else ("Ask" if "clarif" in exp_status else "Result")
    if default_pos == "Result":
        ref_sqls = (failure_pkt or {}).get("reference_sql") or []
        tk_json = json.dumps(node.get("task_kind") or (failure_pkt or {}).get("task_kind") or "").lower()
        needs_dml = any(str(s).lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) for s in ref_sqls) or any(
            kw in tk_json for kw in ("commit_dml", "update", "insert", "delete")
        )
        has_write_turn = any(_extract_turn_mode_and_payload(t["action"])[0] == "Write" for t in turns)
        has_read_turn = any(_extract_turn_mode_and_payload(t["action"])[0] == "Read" for t in turns)
        if needs_dml and not has_write_turn:
            default_pos = "Write" if has_read_turn else "Read"

    if failure_pkt and failure_pkt.get("abort_diagnostic"):
        in_flight = str(failure_pkt["abort_diagnostic"].get("in_flight_mode", "Read"))
        neg_m = MODE_CANONICAL.get(in_flight.lower(), "Read")
        pos_m = default_pos if default_pos != neg_m else ("Write" if neg_m == "Read" else "Read")
        # Stop at the FIRST back-to-back spin bifurcation (before `already_observed_unchanged` snowballs):
        if neg_m == "Read" and len(turns) >= 2:
            modes_seq = [_extract_turn_mode_and_payload(t["action"])[0] for t in turns]
            for t_idx in range(1, len(modes_seq)):
                if modes_seq[t_idx] == "Read" and modes_seq[t_idx - 1] == "Read":
                    return pos_m, neg_m, t_idx
        return pos_m, neg_m, len(turns)

    if turns:
        last_m, _ = _extract_turn_mode_and_payload(turns[-1]["action"])
        pos_m = default_pos if default_pos != last_m else ("Write" if last_m != "Write" else "Read")
        return pos_m, last_m, len(turns) - 1
    return default_pos, "Read", 0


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
            if not passed_c and fallback_pc is None:
                continue
            for fc in failed_c:
                pc = passed_c[0] if passed_c else fallback_pc
                assert pc is not None
                pkt = pkt_map.get((ep["tree_id"], int(fc["node_id"])))
                pos_m, neg_m, fork_t = _infer_expected_vs_observed_modes(fc, pkt)
                pair_kind = (
                    "shared_parent_sibling"
                    if (passed_c and pid is not None)
                    else ("same_world_roots" if (passed_c and pid is None) else "parent_or_cousin_in_world")
                )
                entry = {
                    "pair_kind": pair_kind,
                    "episode": ep,
                    "failure_pkt": pkt,
                    "tree_id": ep["tree_id"],
                    "episode_index": ep["episode_index"],
                    "parent_node_id": pid,
                    "pass_node_id": int(pc["node_id"]),
                    "fail_node_id": int(fc["node_id"]),
                    "depth": int(fc.get("depth", 0)),
                    "lineage": fc.get("lineage"),
                    "pos_mode": pos_m,
                    "neg_mode": neg_m,
                    "fail_fork_turn": fork_t,
                    "fail_verdict": fc.get("verdict"),
                }
                if pid is not None:
                    sibling_pairs.append(entry)
                else:
                    root_pairs.append(entry)

    sibling_pairs.sort(key=lambda x: (0 if x["lineage"] == "unbroken" else 1, -x["depth"]))
    combined = sibling_pairs + root_pairs
    return combined[: max(1, top_k)]


def _compute_branch_forward_and_span_atp(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    *,
    tail_tokens: int = 16,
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
        ids = tokenizer.encode(sp.text, add_special_tokens=False)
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

    for l_idx in range(n_layers):
        h_seq = states[l_idx]
        rms = torch.sqrt(h_seq.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        logits_tail = ((h_seq / rms) * final_norm_w.unsqueeze(0)) @ w_u.T
        diff_grid[l_idx] = (logits_tail[:, pos_tok_id] - logits_tail[:, neg_tok_id]).cpu().numpy()
        top1_grid.append(
            [tokenizer.decode([int(t)]).replace("\n", "\\n")[:8] for t in logits_tail.argmax(dim=-1).tolist()]
        )
        attn_deltas.append(pre_mlp_box[l_idx][-1] - pre_in_box[l_idx][-1])
        mlp_deltas.append(h_seq[-1] - pre_mlp_box[l_idx][-1])

    h_final = states[n_layers - 1][-1]
    final_rms = float(torch.sqrt(h_final.pow(2).mean() + 1e-6).item())
    u_dla = ((w_u[pos_tok_id] - w_u[neg_tok_id]) * final_norm_w) / final_rms
    attn_dla = [float(torch.dot(da, u_dla).item()) for da in attn_deltas]
    mlp_dla = [float(torch.dot(dm, u_dla).item()) for dm in mlp_deltas]
    mode_logits = {m: float(out_logits[tid].item()) for m, tid in MODE_TOKEN_IDS_QWEN35.items()}

    # 2. First-order `AtP*` (`|grad ⊙ embed|`) over upstream context-window spans (bounded to last 2048 tokens):
    max_atp_toks = 2048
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
            if manifest:
                banks = manifest.get("banks", {})
                final_req_bank = spans[-1].requested_bank if spans else "OrientTrunk"
                mounter.mount(resolve_fallback_bank_key(final_req_bank, banks))
            inp = torch.tensor([atp_ids], device=device)
            embeds = emb_layer(inp).detach().clone().requires_grad_(True)
            out_g = model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1)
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
    except Exception:
        pass
    model.zero_grad(set_to_none=True)

    mid_lo = max(4, n_layers // 2 - 2)
    mid_hi = min(n_layers - 2, n_layers // 2 + 2)
    mid_peak = float(diff_grid[mid_lo : mid_hi + 1, -1].max())
    final_diff = float(diff_grid[-1, -1])

    return {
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


def render_sibling_branch_xray_card(
    pair_meta: Dict[str, Any],
    pass_cart: Dict[str, Any],
    fail_base: Dict[str, Any],
    fail_cart: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render 4-row/3-col Differential Sibling Activation X-Ray `.png` card."""
    pos_m = pair_meta["pos_mode"]
    neg_m = pair_meta["neg_mode"]
    arms = [
        (f"Sibling PASS n={pair_meta['pass_node_id']} (Cartridge)", pass_cart),
        (f"Sibling FAIL n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
        (f"Sibling FAIL n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
    ]
    fig = plt.figure(figsize=(20, 14), dpi=150, constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[2.3, 1.0, 0.95])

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
            cbar=(col_i == 2),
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
        ax_sp.barh(labels_s, vals_s, color="#5e4fa2" if col_i < 2 else "#f46d43")
        ax_sp.set_xlim(0, 100)
        ax_sp.set_xlabel("Upstream AtP* Saliency Share (%)")
        top_toks = ", ".join(f"{t}({100*w:.0f}%)" for t, _, w in g["top_atp_tokens"][:4])
        ax_sp.set_title(f"Context-Window Span Attribution\nTop: {top_toks}", fontsize=8.5)
        ax_sp.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"ΔPrefix=0 Adjacent-Branch X-Ray: {pair_meta['tree_id']} (d={pair_meta['depth']}, parent={pair_meta['parent_node_id']}, "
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


def render_neuron_atp_and_multitoken_patchscopes_card(
    model: torch.nn.Module,
    tokenizer: Any,
    pair_meta: Dict[str, Any],
    pass_wire_text: str,
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    active_bank: str = "OrientTrunk",
) -> Dict[str, Any]:
    """
    Lens 2 (`neuron_atp`):
      - Panel 1: Exact Trapezoidal `AtP*` (`Kramar & Nanda 2024`) across every `Attn/DeltaNet` and
        `SwiGLU (+ΔW)` sublayer comparing `Sibling PASS` vs `Sibling FAIL` under mounted cartridge.
      - Panel 2: Top 18 Individual `Base SwiGLU` (`Lxx.cyyyy`) + `Cartridge Slot` (`Lxx.SLOT#zz`)
        neurons mediating (or misfiring against) `pos_mode - neg_mode`.
      - Panel 3: Open-Ended Multi-Token `Patchscopes` (`Ghandeharioun et al. 2024`) decoding 6-token
        English readouts on `Sibling PASS` vs `Sibling FAIL` across layers (`Next action`, `Observed state`,
        `Target filter`).
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    base_m = int(layers[0].mlp.gate_proj.weight.shape[0]) if n_layers > 0 else 0
    pass_txt = _truncate_wire_text_by_tokens(tokenizer, pass_wire_text, max_tokens=1536)
    fail_txt = _truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1536)

    def _fb_fork(text: str) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float]:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        pre_in: Dict[int, torch.Tensor] = {}
        pre_mlp: Dict[int, torch.Tensor] = {}
        mlp_acts: Dict[int, torch.Tensor] = {}
        handles = []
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
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        metric = logits[pos_tok_id] - logits[neg_tok_id]
        metric.backward()
        for h in handles:
            h.remove()
        d_a = [(pre_mlp[i][0, -1] - pre_in[i][0, -1]).detach().float().cpu() for i in range(n_layers)]
        g_a = [pre_mlp[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        a_m = [mlp_acts[i][0, -1].detach().float().cpu() for i in range(n_layers)]
        g_m = [mlp_acts[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        val = float(metric.detach().item())
        del logits, metric, pre_in, pre_mlp, mlp_acts, ids
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return d_a, g_a, a_m, g_m, val

    with CartridgeBankMounter(model, manifest) as mounter:
        if manifest:
            mounter.mount(resolve_fallback_bank_key(active_bank, manifest.get("banks", {})))
        da_p, ga_p, am_p, gm_p, m_pass = _fb_fork(pass_txt)
        da_f, ga_f, am_f, gm_f, m_fail = _fb_fork(fail_txt)

        w_u, final_norm_w = _get_unembedding_and_final_norm(model)
        w_eff_cpu = w_u.cpu().float() * final_norm_w.cpu().float().unsqueeze(0)
        neuron_records: List[Dict[str, Any]] = []
        for li in range(n_layers):
            scores = (am_f[li] - am_p[li]) * (0.5 * (gm_f[li] + gm_p[li]))
            m_tot = int(scores.shape[0])
            wd_col = layers[li].mlp.down_proj.weight.detach().float().cpu()[:, :m_tot]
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

        # Open-ended Multi-Token Patchscopes on PASS vs FAIL across representative layers:
        ps_layers = sorted(
            {
                max(2, n_layers // 4),
                max(4, n_layers // 2 - 2),
                max(5, (5 * n_layers) // 8),
                max(6, (3 * n_layers) // 4),
                max(0, n_layers - 3),
                max(0, n_layers - 2),
                max(0, n_layers - 1),
            }
        )

        def _capture_last_hidden(text: str) -> Dict[int, torch.Tensor]:
            ids_c = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            box: Dict[int, torch.Tensor] = {}
            hks = []
            for li, blk in enumerate(layers):
                def _mk(i: int):
                    def _fn(_m, _a, out):
                        t = out[0] if isinstance(out, tuple) else out
                        box[i] = t[0, -1].detach().clone()
                    return _fn
                hks.append(blk.register_forward_hook(_mk(li)))
            with torch.no_grad():
                model(input_ids=ids_c, use_cache=False, logits_to_keep=1)
            for h in hks:
                h.remove()
            return box

        h_pass = _capture_last_hidden(pass_txt)
        h_fail = _capture_last_hidden(fail_txt)

    # Decode Patchscopes on unmounted Base W_0 so inspection prompt generation stays fluent:
    prompts = {
        "PASS Next Action": (h_pass, "<|im_start|>user\nState the next database action in three words:<|im_end|>\n<|im_start|>assistant\n<think>\nNext action:"),
        "FAIL Next Action": (h_fail, "<|im_start|>user\nState the next database action in three words:<|im_end|>\n<|im_start|>assistant\n<think>\nNext action:"),
        "PASS Observed State": (h_pass, "<|im_start|>user\nSummarize what rows or errors were observed:<|im_end|>\n<|im_start|>assistant\n<think>\nObserved:"),
        "FAIL Observed State": (h_fail, "<|im_start|>user\nSummarize what rows or errors were observed:<|im_end|>\n<|im_start|>assistant\n<think>\nObserved:"),
    }
    ps_table: Dict[str, List[str]] = {k: [] for k in prompts}
    with torch.no_grad():
        for row_k, (src_box, tgt_prompt) in prompts.items():
            base_ids = tokenizer(tgt_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            for l_src in ps_layers:
                h_src = src_box[l_src]
                cur_ids = base_ids.clone()
                gen: List[int] = []
                for step_k in range(6):
                    def _patch(_m, _a, out):
                        if step_k > 0:
                            return out
                        t = out[0] if isinstance(out, tuple) else out
                        tc = t.clone()
                        tv = tc[0, -1].float()
                        patched = h_src.float() * (torch.sqrt(tv.pow(2).mean() + 1e-6) / torch.sqrt(h_src.float().pow(2).mean() + 1e-6))
                        tc[0, -1] = patched.to(tc.dtype)
                        return (tc,) + out[1:] if isinstance(out, tuple) else tc

                    hk = layers[l_src].register_forward_hook(_patch)
                    nxt = int(model(input_ids=cur_ids, use_cache=False, logits_to_keep=1).logits[0, -1].argmax().item())
                    hk.remove()
                    gen.append(nxt)
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=device)], dim=1)
                ps_table[row_k].append(tokenizer.decode(gen).replace("\n", " ").strip()[:30])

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
    axes[0].set_title(
        f"1. Trapezoidal Attribution Patching (`AtP*`): Sibling FAIL (n={pair_meta['fail_node_id']}, margin={m_fail:+.2f}) "
        f"vs Sibling PASS (n={pair_meta['pass_node_id']}, margin={m_pass:+.2f})",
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
    axes[2].set_title(
        "3. Open-Ended Multi-Token `Patchscopes` (6-Token Readout Across Layers: Sibling PASS vs Sibling FAIL)",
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
) -> Dict[str, Any]:
    """
    Lens 3 (`head_heatmap`):
      Calls `HeadAndPatchscopeAnalyzer` + `render_head_source_token_heatmap` on `Sibling FAIL`
      (under mounted `OrientTrunk` cartridge) pointed directly at `(pos_tok_id, neg_tok_id)` and
      the `#1` highest-`|AtP*|` SwiGLU / Cartridge-Slot receptor!
    """
    from .head_and_patchscope import HeadAndPatchscopeAnalyzer, render_head_source_token_heatmap

    fail_txt = _truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1536)
    with torch.no_grad(), CartridgeBankMounter(model, manifest) as mounter:
        if manifest:
            mounter.mount(resolve_fallback_bank_key(active_bank, manifest.get("banks", {})))
        analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer, model_name=model_id)
        t_last = max(0, len(tokenizer.encode(fail_txt, add_special_tokens=False)) - 1)
        rep_attr = analyzer.compute_full_head_and_source_attribution(
            fail_txt,
            token_pos=t_last,
            cand_a_id=pos_tok_id,
            cand_b_id=neg_tok_id,
            target_neuron_layer=target_neuron_layer,
            target_neuron_col=target_neuron_col,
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
    pass_wire_text: str,
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    active_bank: str = "OrientTrunk",
) -> Dict[str, Any]:
    """
    Lens 4 (`deltanet_erasure`):
      Unrolls exact fp32 Yang et al. 3-term `Gated-DeltaNet` recurrence (`Stale Carryover` vs
      `Householder Key-Erasure` vs `Fresh Write`) + `Penult/Final Full-GQA` handoff on the actual
      `Sibling PASS` vs `Sibling FAIL` context windows!
    """
    from .deltanet_state_scope import DeltaNetStateScope, render_deltanet_householder_erasure_vs_gqa_card

    layers = _get_layers(model)
    tgt_l = max(0, len(layers) - 2)
    pass_txt = _truncate_wire_text_by_tokens(tokenizer, pass_wire_text, max_tokens=1280)
    fail_txt = _truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1280)

    with torch.no_grad(), CartridgeBankMounter(model, manifest) as mounter:
        if manifest:
            mounter.mount(resolve_fallback_bank_key(active_bank, manifest.get("banks", {})))
        scope = DeltaNetStateScope(model=model, tokenizer=tokenizer, model_name=model_id)
        pass_ana = scope.analyze_trajectory(
            pass_txt,
            pos_tok_id=pos_tok_id,
            neg_tok_id=neg_tok_id,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )
        fail_ana = scope.analyze_trajectory(
            fail_txt,
            pos_tok_id=pos_tok_id,
            neg_tok_id=neg_tok_id,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )

    render_deltanet_householder_erasure_vs_gqa_card(
        out_png,
        r3c_analysis=pass_ana,
        r8a_analysis=fail_ana,
        r3c_label=f"Sibling PASS n={pair_meta['pass_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})",
        r8a_label=f"Sibling FAIL n={pair_meta['fail_node_id']} ({pair_meta['pos_mode']}-{pair_meta['neg_mode']})",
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

    if getattr(args, "db", "") and getattr(args, "where", ""):
        from .frontier_db import select_xray_pairs_from_frontier_where

        pairs = select_xray_pairs_from_frontier_where(args.db, args.where, top_k=args.top_k)
        if not pairs:
            out_empty = {"where": args.where, "lenses": lenses, "pairs": []}
            (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_empty, indent=2), encoding="utf-8")
            print(f"[branch-xray] 0 rooms matched SQL WHERE: {args.where}", flush=True)
            return out_empty
        model_id = args.model or pairs[0]["model_id"] or "Qwen/Qwen3.5-0.8B-Base"
        cart_path = args.cartridge or pairs[0].get("cartridge_path")
        spot = {"source": "frontier_sqlite", "db": str(args.db), "where": args.where, "matched": len(pairs)}
    else:
        report = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
        spot = spot_check_eval_report_context_windows(report)
        (out_dir / "context_window_spotcheck.json").write_text(json.dumps(spot, indent=2), encoding="utf-8")
        print(
            f"[branch-xray] Context-window spot-check ok={spot['spot_check_ok']} "
            f"anomalies={len(spot['anomalies'])} by_depth={spot['by_depth']}",
            flush=True,
        )
        if args.spot_check_only:
            return {"spot_check": spot, "pairs": []}
        model_id = args.model or report.get("model_id") or "Qwen/Qwen3.5-0.8B-Base"
        cart_path = args.cartridge or report.get("cartridge_path")

        if args.episode is not None and args.pass_node is not None and args.fail_node is not None:
            ep_match = next(e for e in report["episodes"] if int(e["episode_index"]) == int(args.episode))
            fc = next(n for n in ep_match["nodes"] if int(n["node_id"]) == int(args.fail_node))
            pkt = next(
                (p for p in report.get("retained_failures", []) if p["tree_id"] == ep_match["tree_id"] and int(p["node_id"]) == int(args.fail_node)),
                None,
            )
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
                    "episode": ep_match,
                    "failure_pkt": pkt,
                    "tree_id": ep_match["tree_id"],
                    "episode_index": ep_match["episode_index"],
                    "parent_node_id": fc.get("parent_node_id"),
                    "pass_node_id": int(args.pass_node),
                    "fail_node_id": int(args.fail_node),
                    "depth": int(fc.get("depth", 0)),
                    "lineage": fc.get("lineage"),
                    "pos_mode": pos_m,
                    "neg_mode": neg_m,
                    "fail_fork_turn": fork_t,
                    "fail_verdict": fc.get("verdict"),
                }
            ]
        else:
            pairs = discover_differential_branch_pairs(report, top_k=args.top_k)

    manifest = (
        json.loads(Path(cart_path).read_text(encoding="utf-8"))
        if cart_path and cart_path != "none" and Path(cart_path).is_file()
        else None
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, _ = load_qwen_for_mech_interp(model_id, device=device)
    n_layers_model = len(_get_layers(model))

    rendered_records = []
    for idx, pm in enumerate(pairs):
        ep = pm["episode"]
        rec_pass = reconstruct_node_lineage_spans(ep, pm["pass_node_id"])
        rec_fail = reconstruct_node_lineage_spans(ep, pm["fail_node_id"], stop_before_turn=pm["fail_fork_turn"])
        pos_tid = MODE_TOKEN_IDS_QWEN35[pm["pos_mode"]]
        neg_tid = MODE_TOKEN_IDS_QWEN35[pm["neg_mode"]]
        stem = f"branch_xray_{idx:02d}_{pm['tree_id']}_n{pm['pass_node_id']}_vs_n{pm['fail_node_id']}"

        rec_summary: Dict[str, Any] = {
            "tree_id": pm["tree_id"],
            "episode_index": pm["episode_index"],
            "pair_kind": pm["pair_kind"],
            "parent_node_id": pm["parent_node_id"],
            "pass_node_id": pm["pass_node_id"],
            "fail_node_id": pm["fail_node_id"],
            "depth": pm["depth"],
            "lineage": pm["lineage"],
            "pos_mode": pm["pos_mode"],
            "neg_mode": pm["neg_mode"],
            "figures": {},
        }

        if "overview" in lenses:
            pass_cart = _compute_branch_forward_and_span_atp(
                model, tokenizer, rec_pass["spans"], pos_tid, neg_tid, manifest
            )
            fail_base = _compute_branch_forward_and_span_atp(
                model, tokenizer, rec_fail["spans"], pos_tid, neg_tid, None
            )
            fail_cart = _compute_branch_forward_and_span_atp(
                model, tokenizer, rec_fail["spans"], pos_tid, neg_tid, manifest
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
                rec_pass["full_wire_text"],
                rec_fail["full_wire_text"],
                pos_tid,
                neg_tid,
                manifest,
                c2_png,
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
                model_id,
                pm,
                rec_fail["full_wire_text"],
                pos_tid,
                neg_tid,
                manifest,
                c3_png,
                target_neuron_layer=top_n_layer,
                target_neuron_col=top_n_col,
                target_neuron_label=top_n_lbl,
            )
            print(f"[branch-xray] Rendered Lens 3 (head_heatmap): {c3_png}", flush=True)
            rec_summary["figures"]["head_heatmap"] = str(c3_png)
            rec_summary["head_heatmap"] = c3_res

        if "deltanet_erasure" in lenses:
            c4_png = out_dir / f"{stem}_card4_deltanet_erasure.png"
            c4_res = render_sibling_deltanet_erasure_card(
                model,
                tokenizer,
                model_id,
                pm,
                rec_pass["full_wire_text"],
                rec_fail["full_wire_text"],
                pos_tid,
                neg_tid,
                manifest,
                c4_png,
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

                # Cross-examine mid-payload BPE divergence cursor across Lenses 2, 3, & 4 (`ModePayload:{mode}` mounted!):
                pay_bank = f"ModePayload:{div_spec['canon_mode']}"
                div_fail_txt = "".join(sp.text for sp in div_spec["spans"])
                div_ref_spans = list(div_spec["spans"][:-1]) + [
                    BranchWireSpan(
                        pay_bank,
                        pay_bank,
                        div_spec["spans"][-1].text,
                        "payload_ref_cursor",
                    )
                ]
                # Contrast Sibling PASS payload cursor (when available) or Base-vs-Cartridge receptor at exact LCP:
                pass_div = reconstruct_payload_bpe_divergence_spans(ep, pm["pass_node_id"], None, tokenizer)
                div_pass_txt = "".join(sp.text for sp in pass_div["spans"]) if pass_div else rec_pass["full_wire_text"]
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
                        model_id,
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
                    )
                    print(f"[branch-xray] Rendered Lens 7 (payload_head_receptors): {c7_png}", flush=True)
                    rec_summary["figures"]["payload_head_receptors"] = str(c7_png)
                    rec_summary["payload_head_receptors"] = c7_res

                if "deltanet_erasure" in lenses:
                    c8_png = out_dir / f"{stem}_card8_payload_deltanet.png"
                    c8_res = render_sibling_deltanet_erasure_card(
                        model,
                        tokenizer,
                        model_id,
                        div_pm,
                        div_pass_txt,
                        div_fail_txt,
                        div_spec["pos_tok_id"],
                        div_spec["neg_tok_id"],
                        manifest,
                        c8_png,
                        active_bank=pay_bank,
                    )
                    print(f"[branch-xray] Rendered Lens 8 (payload_deltanet): {c8_png}", flush=True)
                    rec_summary["figures"]["payload_deltanet"] = str(c8_png)
                    rec_summary["payload_deltanet"] = c8_res

        rendered_records.append(rec_summary)

    out_manifest = {
        "spot_check": spot,
        "model_id": model_id,
        "cartridge": cart_path,
        "lenses": lenses,
        "pairs": rendered_records,
    }
    (out_dir / "branch_xray_summary.json").write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    return out_manifest
