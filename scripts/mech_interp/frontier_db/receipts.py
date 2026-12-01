"""Decode recorded nursery tasks, verdicts and schema traits into frontier columns."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple


def _verdict_tier(verdict: Any) -> str:
    if isinstance(verdict, dict) and len(verdict) == 1:
        verdict = next(iter(verdict))
    return str(verdict).lower()


def _confirmed_defect(node: Dict[str, Any]) -> bool:
    return any(
        review["decision"] == "confirmed" and "expected_clarification" not in review["basis"]
        for review in node.get("spec_reviews", [])
    )


def _operational_axes(node: Dict[str, Any], entry: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    kind = node.get("task_kind")
    task = kind.get("operational") if isinstance(kind, dict) else None
    from_room = task.get("arc") if isinstance(task, dict) else None
    from_bank = entry.get("family")
    if from_bank and from_room and from_bank != from_room:
        raise ValueError(f"Operational room family {from_room} differs from bank family {from_bank}")
    return from_bank or from_room, task.get("beat") if isinstance(task, dict) else None


def _parse_act(raw_act: Any) -> Tuple[str, str]:
    if isinstance(raw_act, str):
        return raw_act, "standard"
    if isinstance(raw_act, dict):
        k = next(iter(raw_act.keys()), "unknown")
        v = raw_act[k]
        return str(k), str(v) if isinstance(v, str) else json.dumps(v)
    return str(raw_act), "standard"


def _parse_task_kind(tk: Any) -> Tuple[str, str, Optional[str], Optional[str]]:
    if isinstance(tk, str):
        return tk, tk, None, None
    if isinstance(tk, dict) and tk:
        fam = next(iter(tk.keys()))
        inner = tk[fam]
        if isinstance(inner, str):
            return fam, inner, None, None
        if isinstance(inner, dict):
            if fam == "operational":
                return fam, inner["action"], None, None
            op = inner.get("op")
            appr = inner.get("approval")
            appr_str = appr if isinstance(appr, str) else (next(iter(appr.keys())) if isinstance(appr, dict) and appr else None)
            sub = str(op or appr_str or fam)
            return fam, sub, (str(op) if op else None), appr_str
    return "unknown", "unknown", None, None


def _parse_schema_trait(trait: str) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[int], Optional[int]]:
    parts = trait.split("__")
    pk = parts[0] if len(parts) > 0 else None
    naming = parts[1] if len(parts) > 1 else None
    c_trait = parts[2] if len(parts) > 2 else None
    topo = parts[3] if len(parts) > 3 else None
    cols_n, rows_n = None, None
    if len(parts) > 4:
        m = re.match(r"t(\d+)_c(\d+)_r(\d+)", parts[4])
        if m:
            cols_n = int(m.group(2))
            rows_n = int(m.group(3))
    return pk, naming, c_trait, topo, cols_n, rows_n


def _parse_verdict_and_failure(
    verdict: Any, pkt: Optional[Dict[str, Any]]
) -> Tuple[str, Optional[int], int, Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    tier = _verdict_tier(verdict)
    if tier not in ("perfect", "cleared", "failed", "needs_review", "ungraded"):
        raise ValueError(f"Unknown nursery room verdict: {verdict!r}")
    if tier in ("needs_review", "ungraded"):
        return tier, None, 0, None, None, None, None, None
    passed = 0
    perfect = 0
    clearance = None
    f_class = None
    f_detail = None
    abort_kind = None
    in_flight = None

    if isinstance(verdict, str):
        vl = verdict.lower()
        if vl == "perfect":
            return "perfect", 1, 1, None, None, None, None, None
        if vl == "cleared":
            return "cleared", 1, 0, None, None, None, None, None
    elif isinstance(verdict, dict):
        if "perfect" in verdict:
            return "perfect", 1, 1, None, None, None, None, None
        if "cleared" in verdict:
            codes = (verdict["cleared"] or {}).get("codes") or []
            return "cleared", 1, 0, ",".join(str(c) for c in codes), None, None, None, None
        if "failed" in verdict:
            inner = (verdict["failed"] or {}).get("failure", verdict["failed"])
            if isinstance(inner, str):
                f_class = inner
            elif isinstance(inner, dict) and inner:
                f_class = next(iter(inner.keys()))
                f_detail = json.dumps(inner[f_class], ensure_ascii=False)[:240]

    if pkt is not None:
        if f_class is None:
            pf = pkt.get("failure")
            if isinstance(pf, str):
                f_class = pf
            elif isinstance(pf, dict) and pf:
                f_class = next(iter(pf.keys()))
                f_detail = json.dumps(pf[f_class], ensure_ascii=False)[:240]
        ab = pkt.get("abort_diagnostic") or {}
        if ab:
            ak = ab.get("abort_kind")
            abort_kind = ak.get("kind") if isinstance(ak, dict) else (str(ak) if ak else None)
            raw_if = ab.get("in_flight_mode")
            in_flight = str(raw_if).strip().capitalize() if raw_if else None

    return tier, passed, perfect, clearance, (f_class or "unknown_failure"), f_detail, abort_kind, in_flight


def _expected_mode_from_status(exp_status: str) -> str:
    s = exp_status.lower()
    if "abstain" in s:
        return "Abstain"
    if "clarif" in s:
        return "Ask"
    return "Result"
