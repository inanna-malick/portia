"""Load SQL and category eval records and pair matched siblings."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg
from .lineage import _recorded_socket_span

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, assert_never


def _recorded_cartridge_digest(*digests: Optional[str]) -> Optional[str]:
    recorded = None
    for digest in digests:
        if digest is None:
            continue
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("invalid recorded cartridge_sha256")
        if recorded is not None and recorded != digest.lower():
            raise ValueError("conflicting recorded cartridge SHA-256 values")
        recorded = digest.lower()
    return recorded


def pair_cartridge_source(report, episode, node):
    return {
        "cartridge_path": node.get("cartridge_path") or episode.get("cartridge_path") or report.get("cartridge_path"),
        "cartridge_sha256": _recorded_cartridge_digest(report.get("cartridge_sha256"),
                                                      episode.get("cartridge_sha256"), node.get("cartridge_sha256")),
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
    if isinstance(stop_reason, dict) and stop_reason.get("kind") in (
        "stop_token", "message_end_token", "end_of_text_token", "next_role_turn_leak", "other_stop_token",
    ):
        tid = stop_reason.get("token_id")
        if type(tid) is int and 0 <= tid <= 0xFFFFFFFF:
            return tid
    return None


def _resolve_epoch_cartridge_path(
    raw_cart: Any,
    ep_dir: Path,
    snap_cart: Optional[str],
) -> Optional[str]:
    if raw_cart is not None and str(raw_cart).strip():
        s = str(raw_cart).strip()
        if s.lower() in ("none", "stock"):
            return "none"
        cand = _pkg.Path(s)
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
            tid_sr = _pkg._extract_stop_token_from_reason(sr)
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
            return _pkg.canonical_manifest_bank(b_cand)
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
        "cartridge_sha256": _recorded_cartridge_digest(
            ep_m.get("cartridge_sha256"), row.get("cartridge_sha256"), row.get(f"{side}_cartridge_sha256"),
            arm_d.get("cartridge_sha256") if isinstance(arm_d, dict) else None,
        ),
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
    pos_t, neg_t, _ = _pkg._infer_category_targets_and_cursor(row, fail_arm, pass_arm)
    return pos_t, neg_t


def _hydrate_sql_eval_report_wire_metadata(report: Dict[str, Any], report_path: Path) -> Dict[str, Any]:
    """Attach `wire_style` and bank-derived `sql_socket` metadata to Wave-4 SQL sweep reports."""
    channel = str(report.get("channel") or "human_colleague")
    want_sha = report.get("bank_content_sha256")
    bank_access_by_node: Dict[Tuple[str, int], str] = {}
    if want_sha:
        repo_root = Path(__file__).resolve().parents[3]
        cand_dirs = [
            report_path.parent,
            repo_root / "artifacts" / "nursery_bank",
        ]
        for bdir in cand_dirs:
            if not bdir.is_dir():
                continue
            for cand_file in sorted(bdir.glob("*.json")):
                if cand_file.resolve() == report_path.resolve():
                    continue
                try:
                    bdata = _pkg.json.loads(cand_file.read_text(encoding="utf-8"))
                except (OSError, _pkg.json.JSONDecodeError):
                    continue
                if (
                    isinstance(bdata, dict)
                    and isinstance(bdata.get("trees"), list)
                    and bdata.get("bank_content_sha256") == want_sha
                ):
                    channel = str(bdata.get("channel") or channel)
                    for tree in bdata.get("trees", []):
                        tid = str(tree.get("tree_id", ""))
                        for bn in tree.get("nodes", []):
                            nid = int((bn.get("coord") or {}).get("node_id", bn.get("node_id", 0)))
                            acc = str(bn.get("access_mode") or "read_write")
                            bank_access_by_node[(tid, nid)] = acc
                    break
            if bank_access_by_node:
                break

    for ep in report.get("episodes", []):
        ep.setdefault("model_id", report.get("model_id"))
        if report.get("wire_style") is not None:
            if ep.get("wire_style") not in (None, report["wire_style"]):
                raise ValueError("conflicting report and episode wire_style")
            ep["wire_style"] = report["wire_style"]
        tid = str(ep.get("tree_id", ""))
        for node in (*ep.get("lineage_setup", []), *ep.get("nodes", [])):
            if node.get("node_kind") == "category_arm":
                continue
            nid = int(node.get("node_id", 0))
            if _recorded_socket_span(node) is not None:
                continue
            if "sql_socket" not in node and (
                (tid, nid) in bank_access_by_node
                or node.get("access_mode") is not None
                or bool(want_sha)
            ):
                acc = str(node.get("access_mode") or bank_access_by_node.get((tid, nid)) or "read_write")
                node["sql_socket"] = {
                    "dialect": str(node.get("dialect") or report.get("dialect") or "sqlite3"),
                    "access_mode": acc,
                    "channel": channel,
                }
    return report


def _load_xray_eval_source_impl(path: str | Path, *, fail_closed_capture: bool = True) -> Dict[str, Any]:
    p = _pkg.Path(path)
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
            parsed = _pkg.json.loads(raw_text)
            if isinstance(parsed, dict) and "episodes" in parsed:
                if fail_closed_capture:
                    for ep_chk in parsed.get("episodes", []):
                        for n_chk in ep_chk.get("nodes", []):
                            if n_chk.get("node_kind") == "category_arm" and _pkg._is_failed_verdict(n_chk.get("verdict")):
                                ptids_chk = n_chk.get("prompt_token_ids")
                                if not isinstance(ptids_chk, list) or len(ptids_chk) == 0:
                                    raise _pkg._MissingCapturedPromptTokensError(_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG)
                return _hydrate_sql_eval_report_wire_metadata(parsed, p)
        except _pkg.json.JSONDecodeError:
            pass

    ep_dir = epoch_dir or p.parent
    ep_manifest: Dict[str, Any] = {}
    if (ep_dir / "epoch_manifest.json").is_file():
        ep_manifest = _pkg.json.loads((ep_dir / "epoch_manifest.json").read_text(encoding="utf-8"))
    snap_cart = str(ep_dir / "cartridge_snapshot.json") if (ep_dir / "cartridge_snapshot.json").is_file() else None
    default_cart = _pkg._resolve_epoch_cartridge_path(ep_manifest.get("cartridge_path"), ep_dir, snap_cart)
    model_id = _pkg._normalize_category_model_family(ep_manifest.get("model_compatibility_family"))
    episodes: List[Dict[str, Any]] = []

    for line_idx, line in enumerate(raw_text.splitlines()):
        if not line.strip():
            continue
        row = _pkg.json.loads(line)
        if not model_id and row.get("model_id"):
            model_id = _pkg._normalize_category_model_family(row.get("model_id"))
        pair_idx = int(row.get("pair_idx", row.get("episode_index", line_idx)))
        ep_idx_num = int(row.get("epoch_index", ep_manifest.get("epoch_index", 0)))
        dom = str(row.get("domain", "category"))
        outcome = str(row.get("outcome_class") or (row.get("verdict") or {}).get("outcome_class") or "failed").lower()
        has_twin = (
            outcome in ("left_only_correct", "right_only_correct", "wrong_direction_both_flipped", "both_failed_other", "censored_or_unscored")
            or any(k in row for k in ("left", "right", "left_prompt_token_ids", "right_prompt_token_ids", "left_prompt", "right_prompt"))
            or (isinstance(row.get("verdict"), dict) and ("left" in row["verdict"] or "right" in row["verdict"]))
        )
        left_a = _pkg._extract_category_arm_fields(row, "left", single_arm=not has_twin, ep_manifest=ep_manifest)
        right_a = (
            _pkg._extract_category_arm_fields(row, "right", single_arm=False, ep_manifest=ep_manifest)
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
            raise _pkg._MissingCapturedPromptTokensError(_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG)

        if outcome == "left_only_correct" and right_a is not None:
            pos_t, neg_t, k_div = _pkg._infer_category_targets_and_cursor(row, right_a, left_a)
            if fail_closed_capture and not right_a["prompt_token_ids"]:
                raise _pkg._MissingCapturedPromptTokensError(_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG)
            arm_specs = []
            if left_a["prompt_token_ids"]:
                arm_specs.append((0, left_a, True, pos_t, neg_t, k_div))
            arm_specs.append((1, right_a, False, pos_t, neg_t, k_div))
        elif outcome == "right_only_correct" and right_a is not None:
            pos_t, neg_t, k_div = _pkg._infer_category_targets_and_cursor(row, left_a, right_a)
            if fail_closed_capture and not left_a["prompt_token_ids"]:
                raise _pkg._MissingCapturedPromptTokensError(_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG)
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
                raise _pkg._MissingCapturedPromptTokensError(_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG)
            pos_t, neg_t, k_div = _pkg._infer_category_targets_and_cursor(row, primary_fail, other_arm)
            arm_specs = [(1 if use_right_fail else 0, primary_fail, False, pos_t, neg_t, k_div)]

        row_cart = _pkg._resolve_epoch_cartridge_path(row.get("cartridge_path") or ep_manifest.get("cartridge_path"), ep_dir, snap_cart)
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
                "cartridge_path": _pkg._resolve_epoch_cartridge_path(a_rec.get("cartridge_path"), ep_dir, row_cart),
                "cartridge_sha256": a_rec["cartridge_sha256"],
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
        "cartridge_sha256": ep_manifest.get("cartridge_sha256"),
        "recorded_stock": ep_manifest.get("schema_version") == "portia-category-epoch-v1"
            and "cartridge_sha256" in ep_manifest and ep_manifest["cartridge_sha256"] is None,
        "active_bank": _pkg.canonical_manifest_bank(ep_manifest["active_bank"]) if ep_manifest.get("active_bank") else None,
        "episodes": episodes,
        "retained_failures": [],
    }


def load_xray_eval_source(path: str | Path) -> Dict[str, Any]:
    """Load SQL `eval_*.json` OR Category `<epoch_dir>/failures.jsonl` / `<run_dir>[/current]/failures.jsonl`."""
    return _pkg._load_xray_eval_source_impl(path, fail_closed_capture=True)


def comparison_labels(pair):
    """Derive PASS and shared-prefix claims from the two actual nodes, including explicit CLI selections."""
    nodes = {int(n['node_id']): n for n in (pair.get('episode') or {}).get('nodes', [])}
    reference = nodes.get(pair.get('pass_node_id'), {})
    target = nodes.get(pair.get('fail_node_id'), {})
    passed = bool(reference) and _pkg._is_pass_verdict(reference.get('verdict'))
    parent = target.get('parent_node_id')
    if (passed and parent in nodes and reference is not target and reference.get('parent_node_id') == parent
            and _pkg._is_failed_verdict(target.get('verdict'))):
        inherited = reference.get('inherited_history')
        same_prefix = (reference.get('lineage') == target.get('lineage') == 'unbroken'
                       and bool(inherited) and inherited == target.get('inherited_history'))
        witnessed = pair.get("wire_provenance", {})
        if same_prefix and witnessed.get("pass") == witnessed.get("fail") == "recorded_rollout":
            title = "Shared recorded ancestor prefix"
        elif same_prefix:
            title = "Shared-Parent Branch X-Ray (inferred wire)"
        else:
            title = "Shared-Parent Branch X-Ray"
        return "Sibling PASS", "Sibling FAIL", title
    return ("PASS" if passed else "Reference"), "FAIL", "Branch Comparison X-Ray"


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

        ep_passed = [n for n in ep.get("nodes", []) if _pkg._is_pass_verdict(n.get("verdict"))]
        nodes_map = {int(n["node_id"]): n for n in ep.get("nodes", [])}

        for pid, children in by_parent.items():
            passed_c = [c for c in children if _pkg._is_pass_verdict(c.get("verdict"))]
            failed_c = [c for c in children if _pkg._is_failed_verdict(c.get("verdict"))]
            if not failed_c:
                continue
            fallback_pc = (
                nodes_map[pid]
                if (pid is not None and pid in nodes_map and _pkg._is_pass_verdict(nodes_map[pid].get("verdict")))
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
                    pos_m, neg_m, fork_t = _pkg._infer_expected_vs_observed_modes(fc, pkt)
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
                    **pair_cartridge_source(report, ep, fc),
                    "k_div": fc.get("k_div", 0),
                    "raw_stop_token_id": fc.get("raw_stop_token_id"),
                    "decision_cursor_pos": fc.get("decision_cursor_pos"),
                }
                if passed_c and pid is not None:
                    sibling_pairs.append(entry)
                else:
                    root_pairs.append(entry)

    sibling_pairs.sort(key=lambda x: (0 if x["lineage"] == "unbroken" else 1, -x["depth"]))
    combined = sibling_pairs + root_pairs
    return combined[: max(1, top_k)]


class CartridgeReplayStatus(StrEnum):
    VERIFIED = "Verified"
    COUNTERFACTUAL = "Counterfactual"
    LEGACY_UNVERIFIED = "LegacyUnverified"
    STOCK = "Stock"


@dataclass(frozen=True)
class CartridgeReplay:
    status: CartridgeReplayStatus
    recorded_path: Optional[str]
    recorded_sha256: Optional[str]
    recorded_stock: bool
    analyzed_path: Optional[str]
    analyzed_sha256: Optional[str]

    def plot_header(self) -> str:
        analyzed = self.analyzed_sha256[:12] if self.analyzed_sha256 else "stock"
        match self.status:
            case CartridgeReplayStatus.VERIFIED:
                return f"Verified cartridge · SHA-256 {analyzed}"
            case CartridgeReplayStatus.COUNTERFACTUAL:
                recorded = self.recorded_sha256[:12] if self.recorded_sha256 else ("stock" if self.recorded_stock else "unverified")
                return f"Counterfactual cartridge · recorded {recorded} · analyzed {analyzed}"
            case CartridgeReplayStatus.LEGACY_UNVERIFIED:
                return f"Legacy cartridge identity unverified · analyzed {analyzed}"
            case CartridgeReplayStatus.STOCK:
                return "Recorded stock · no cartridge mounted"
        assert_never(self.status)


def _manifest_path(value: Optional[str]) -> Optional[Path]:
    if value is None or str(value).strip().lower() in ("", "none", "stock"):
        return None
    return Path(value)


def resolve_replay_cartridge(
    recorded_path: Optional[str], recorded_sha256: Optional[str], recorded_stock: bool,
    relocation: Optional[str], counterfactual: Optional[str],
) -> Tuple[Optional[Dict[str, Any]], CartridgeReplay]:
    """Bind the decoded manifest to the exact bytes used in the replay receipt."""
    if relocation is not None and counterfactual is not None:
        raise ValueError("choose either --cartridge or --counterfactual-cartridge")
    original = _manifest_path(recorded_path)
    recorded_sha256 = _recorded_cartridge_digest(recorded_sha256)
    if recorded_path is not None and str(recorded_path).strip().lower() in ("stock", "none"):
        recorded_stock = True
    if recorded_stock and (recorded_sha256 is not None or original is not None):
        raise ValueError("recorded stock cartridge conflicts with the recorded cartridge identity")

    selection = counterfactual if counterfactual is not None else relocation
    chosen = original if selection is None else _manifest_path(selection)
    if counterfactual is None and relocation is not None and recorded_sha256 is None:
        if (chosen.resolve() if chosen else None) != (original.resolve() if original else None):
            raise ValueError("a different cartridge without a recorded digest requires --counterfactual-cartridge")

    raw = chosen.read_bytes() if chosen is not None else None
    actual = hashlib.sha256(raw).hexdigest() if raw is not None else None
    if counterfactual is not None:
        status = CartridgeReplayStatus.COUNTERFACTUAL
    elif recorded_sha256 is not None:
        if actual != recorded_sha256:
            raise ValueError(f"cartridge SHA-256 mismatch: recorded {recorded_sha256}, analyzed {actual or 'stock'}. "
                             "Use --cartridge for matching bytes or --counterfactual-cartridge for a substitution.")
        status = CartridgeReplayStatus.VERIFIED
    else:
        status = CartridgeReplayStatus.STOCK if recorded_stock else CartridgeReplayStatus.LEGACY_UNVERIFIED
    manifest = json.loads(raw) if raw is not None else None
    if raw is not None and (not isinstance(manifest, dict) or not manifest):
        raise ValueError(f"expected a cartridge manifest object in {chosen}")
    return manifest, CartridgeReplay(status, recorded_path, recorded_sha256, recorded_stock,
                                     str(chosen) if chosen else None, actual)
