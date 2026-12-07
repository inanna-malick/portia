"""Reconstruct wire spans and validate inherited SQL context."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg
from .span_forward import BranchWireSpan

from typing import Any, Dict, List, Optional, Tuple

import torch

from portia_schemas.nursery_report import (
    SETTLED_ASSISTANT_TURN_ROLES,
    SETTLED_TURN_OPEN_MODE_FRAMING,
    recorded_sql_socket_envelope,
    settled_assistant_turn_texts,
    sql_socket_envelope,
)
from portia_schemas.sql_modes import MODE_TOKEN_IDS_QWEN35, mode_token_piece, require_mode_header_ids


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
        return list(_pkg.ALL_XRAY_LENSES)
    items = [p.strip() for p in txt.split(",") if p.strip()]
    unknown = [p for p in items if p not in _pkg.ALL_XRAY_LENSES]
    if unknown:
        raise ValueError(f"Unknown X-ray lenses {unknown!r}; valid={_pkg.ALL_XRAY_LENSES} or 'all'")
    return items or ["overview"]

POST_THINK_TURN_OPEN_PREFILL = "<|im_start|>assistant\n<think>\n"
POST_THINK_MODE_OPEN_FRAMING = "\n\n[MODE:"

MODE_ROUTE_TAGS: Dict[str, Tuple[str, str]] = {
    "Probe": ("<sql>", "</sql>"),
    "Read": ("<sql>", "</sql>"),
    "Write": ("<sql>", "</sql>"),
    "Result": ("<result>", "</result>"),
    "Ask": ("<to_user>", "</to_user>"),
    "Abstain": ("<to_user>", "</to_user>"),
}

PURE_FULL_GQA_ANNOTATION = "Pure Full-GQA Architecture (0 Gated-DeltaNet layers)"

def resolve_qwen35_header(tokenizer: Any, mode: str) -> List[int]:
    """Require the Rust Qwen3.5 calibration label and standalone bracket."""
    piece = mode_token_piece(mode)
    expected = [MODE_TOKEN_IDS_QWEN35[mode], 60]
    try:
        encoded = require_mode_header_ids(tokenizer, mode, len(tokenizer))
    except ValueError as exc:
        raise ValueError(f"{mode}: expected Rust header {piece + ']'} at IDs {expected}") from exc
    if encoded != expected:
        raise ValueError(f"{mode}: expected Rust header {piece + ']'} at IDs {expected}, got {encoded}")
    return encoded


def has_gated_deltanet_layers(model: torch.nn.Module) -> bool:
    """Return `True` iff `model` contains at least one `Gated-DeltaNet` (`linear_attn`) decoder block."""
    return any(hasattr(blk, "linear_attn") for blk in _pkg._get_layers(model))


def _is_terminal_yield_turn(canon_mode: str, action: Dict[str, Any], is_last_turn: bool) -> bool:
    if not is_last_turn:
        return False
    if canon_mode in ("Result", "Abstain"):
        return True
    if canon_mode == "Ask" and str(action.get("resolution", "")) in ("yielded_to_user", ""):
        return True
    return False


class MissingTurnFraming(ValueError):
    """The selected SQL fork has no usable physical history."""


def _normalize_access_label(raw_access: Optional[str]) -> Optional[str]:
    if not raw_access:
        return None
    norm = str(raw_access).strip().lower().replace("_", "-")
    if norm in ("read-only", "read-write"):
        return norm
    raise ValueError(f"Invalid SQL session access mode {raw_access!r}")


def _sql_socket_bytes(socket: Dict[str, Any]) -> str:
    dialect_raw = str(socket.get("dialect") or "sqlite3").strip().lower()
    dialect = "sqlite3" if dialect_raw in ("sqlite", "sqlite3") else dialect_raw
    access = _normalize_access_label(socket.get("access_mode") or socket.get("access")) or "read-write"
    caller_raw = str(socket.get("caller") or socket.get("channel") or "human_colleague").strip().lower()
    callers = {"subagent_ipc": "subagent IPC", "subagent-ipc": "subagent IPC", "subagent ipc": "subagent IPC",
               "subagent": "subagent IPC", "ipc": "subagent IPC", "human_colleague": "colleague session",
               "human-colleague": "colleague session", "colleague": "colleague session", "colleague session": "colleague session"}
    return sql_socket_envelope(dialect, access, callers.get(caller_raw, caller_raw), socket.get("current_date"))


def _recorded_socket_span(room: dict) -> dict | None:
    """Return the actual cold socket from a lean room or its full calibration history."""
    lean = room.get("sql_socket_span")
    rollout = room.get("rollout") or {}
    if lean is not None and room.get("rollout") is not None:
        raise ValueError("lean socket and full rollout cannot both supply the environment socket")
    spans = rollout.get("spans") or room.get("spans") or (room.get("turns") or [{}])[0].get("spans") or []
    first = spans[0] if spans else None
    full = first if first and isinstance(first.get("kind"), dict) and "EnvironmentSocket" in first["kind"] else None
    if lean is not None and full is not None and lean != full:
        raise ValueError("conflicting recorded environment sockets")
    return lean if lean is not None else full


def _format_task_user_envelope(user_prompt: str) -> str:
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n"


def _recorded_span(raw, role, phase):
    ids = raw["token_ids"]
    requested, resolved = raw["requested_bank"], raw["resolved_bank"]
    if (not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < 2**32 for t in ids)
            or not isinstance(raw["text"], str) or (raw["text"] and not ids)
            or not isinstance(requested, str) or resolved not in (requested, "Base")):
        raise ValueError("invalid token IDs, bytes or bank in recorded SQL rollout")
    return BranchWireSpan(requested, resolved, raw["text"], role, tuple(ids), phase)


def _settled_room_prefix(room, count, *, ancestor, socket_span):
    """Read the per-room settled prefix, including any replies to committed turns."""
    recorded = room["rollout"].get("settled_spans")
    if not recorded:
        raise MissingTurnFraming("exact SQL X-ray unavailable: missing settled rollout spans")
    base = room["depth"]
    prefix = "ancestor_room" if ancestor else "current"
    spans = []
    turn, step = base, 0
    entered = False
    saw_socket = False
    for i, raw in enumerate(recorded):
        kind, = raw["kind"]
        fields = raw["kind"][kind]
        bank, pen = raw["requested_bank"], raw["pen"]
        if kind == "EnvironmentSocket":
            if (i != 0 or socket_span is None or raw["kind"] != socket_span["kind"] or pen != "HarnessPen"
                    or _recorded_span(raw, "env_socket", kind) != _recorded_span(socket_span, "env_socket", kind)):
                raise ValueError("unexpected environment socket in settled SQL history")
            saw_socket = True
            role = "env_socket"
        elif kind == "UserPromptSegment":
            if (fields["turn_index"] != base or turn != base or step or pen != "HarnessPen"
                    or bank not in ("Base", "Prefill:" + fields["segment"])):
                raise ValueError("out-of-order recorded room entry")
            entered = True
            role = "ancestor_room" if ancestor else "user_prompt"
        elif kind == "ToolObservation":
            if (not entered or turn == base or step or fields["turn_index"] != turn - 1
                    or pen != "HarnessPen" or bank not in ("Base", "Prefill:ToolObs", "Prefill:ToolObsError")):
                raise ValueError("tool observation lacks its settled turn")
            compact = room["turns"][turn - base - 1]["action"]
            if compact["mode"].lower() in ("result", "abstain"):
                raise ValueError("terminal SQL action cannot issue a physical tool observation")
            role = prefix + ":tool_obs"
        elif kind == "AssistantCollapsedSpan":
            if turn == base + count and not ancestor:
                break
            if (not entered or turn >= base + count or fields["turn_index"] != turn
                    or fields["collapsed_index"] != step):
                raise ValueError("noncontiguous settled SQL turn")
            mode, _ = _pkg._extract_turn_mode_and_payload(room["turns"][turn - base]["action"])
            expected_bank = ("Base", "OrientTrunk", f"ModePlan:{mode}", f"ModePayload:{mode}", "Base")[step]
            if (bank != expected_bank or pen != ("HarnessPen", "RouterPen", "PayloadPen", "PayloadPen", "HarnessPen")[step]
                    or (step == 0 and raw["text"] != SETTLED_TURN_OPEN_MODE_FRAMING)):
                raise ValueError("invalid settled SQL bank, pen or opening")
            role = prefix + ":" + SETTLED_ASSISTANT_TURN_ROLES[step]
            step += 1
            if step == len(SETTLED_ASSISTANT_TURN_ROLES):
                turn += 1
                step = 0
        else:
            raise ValueError(f"unsupported settled SQL rollout span {kind!r}")
        spans.append(_recorded_span(raw, role, kind))
    if not entered or (socket_span is not None and not saw_socket) or turn != base + count or step:
        raise ValueError("incomplete settled SQL history")
    return spans


def _active_mode_fork(room, fork_index):
    """Use only the selected turn's active Orient prefix, not previous live thinking."""
    turn = room["depth"] + fork_index
    spans = []
    phases = []
    for raw in room["rollout"]["spans"]:
        relay = raw["kind"].get("AssistantRelaySpan", {})
        if relay.get("turn_index") != turn:
            continue
        phase = relay["phase"]
        if relay["span_index"] != len(spans):
            raise ValueError("noncontiguous active SQL relay span")
        if phase == "ModeLabel":
            if (len(phases) < 3 or phases[-1] != "PostThinkingPrefill"
                    or not spans[-1].token_ids or not raw["token_ids"]):
                raise ValueError("recorded router lacks a physical pre-label cursor")
            spans[-1] = spans[-1]._replace(span_role="mode_fork_cursor")
            return spans
        if phase == "TurnOpenPrefill":
            valid = not phases and raw["text"] == POST_THINK_TURN_OPEN_PREFILL
        elif phase == "ThinkingBody":
            valid = bool(phases) and phases[-1] in ("TurnOpenPrefill", "ThinkingBody")
        elif phase == "PostThinkingPrefill":
            valid = bool(phases) and phases[-1] == "ThinkingBody" and raw["text"] == POST_THINK_MODE_OPEN_FRAMING
        else:
            valid = False
        bank = "OrientTrunk" if phase == "PostThinkingPrefill" else "ThinkingStance"
        if not valid or raw["requested_bank"] != bank:
            raise ValueError("invalid active SQL mode-fork chronology or bank")
        phases.append(phase)
        spans.append(_recorded_span(raw, "current:orient" if phase == "PostThinkingPrefill" else "current:think", phase))
    raise MissingTurnFraming("exact SQL X-ray unavailable: no sampled ModeLabel at the selected turn")


def _rollout_prefix(chain, fork_index, socket_span):
    def measured_entry(room):
        return (room.get("lineage") == "unbroken"
                or (room.get("lineage") in ("conditional_after_rejected_ask", "conditional_after_ancestor_verdict")
                    and room.get("kv_entry") in ("resident", "replayed")))
    if any(not measured_entry(room) or room.get("rollout") is None for room in chain):
        raise MissingTurnFraming("exact SQL X-ray unavailable: inherited rollout prefix was rescued or not recorded")
    spans = []
    for depth, room in enumerate(chain):
        if room["depth"] != chain[0]["depth"] + depth:
            raise MissingTurnFraming("exact SQL X-ray unavailable: missing physical room ancestry")
        valid_entries = (None, "cold") if depth == 0 else (None, "resident", "replayed")
        if room.get("kv_entry") not in valid_entries:
            raise MissingTurnFraming("exact SQL X-ray unavailable: physical KV entry disagrees with room ancestry")
        ancestor = depth < len(chain) - 1
        if ancestor and room.get("completed_with_usable_poststate") is False:
            raise MissingTurnFraming("exact SQL X-ray unavailable: ancestor has no usable physical poststate")
        if depth == 0 and socket_span is None:
            raise ValueError("cold rollout lacks its recorded environment socket")
        count = len(room["turns"]) if ancestor else fork_index
        spans.extend(_settled_room_prefix(room, count, ancestor=ancestor, socket_span=socket_span if depth == 0 else None))
    spans.extend(_active_mode_fork(chain[-1], fork_index))
    return spans


def emit_settled_turn_wire_spans(
    canon_mode: str,
    plan: str,
    payload: str,
    observation: str,
    *,
    include_observation: bool,
    role_prefix: str = "",
) -> List[BranchWireSpan]:
    """Render compact history when no acknowledged assistant token IDs are available."""
    prefix = f"{role_prefix}:" if role_prefix else ""
    texts = settled_assistant_turn_texts(canon_mode, plan, payload)
    banks = ("Base", "OrientTrunk", f"ModePlan:{canon_mode}", f"ModePayload:{canon_mode}", "Base")
    spans = [_pkg.BranchWireSpan(bank, bank, text, prefix + role)
             for bank, text, role in zip(banks, texts, SETTLED_ASSISTANT_TURN_ROLES, strict=True)]
    if include_observation and observation:
        spans.append(_pkg.BranchWireSpan("Prefill:ToolObs", "Prefill:ToolObs", observation, prefix + canon_mode.lower() + "_obs"))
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
    nodes_by_id: Dict[int, Dict[str, Any]] = {int(n["node_id"]): n for n in (
        *episode.get("lineage_setup", []), *episode.get("nodes", [])
    )}
    if node_id not in nodes_by_id:
        raise KeyError(f"node_id={node_id} absent from episode {episode.get('tree_id')}")

    chain: List[Dict[str, Any]] = []
    seen = set()
    cold_anchor = False
    cur: Optional[Dict[str, Any]] = nodes_by_id[node_id]
    while cur is not None:
        if cur["node_id"] in seen:
            raise ValueError("cyclic SQL room ancestry")
        seen.add(cur["node_id"])
        chain.append(cur)
        # A measured cold room is self-contained even when earlier receipts are absent.
        if (cur.get("parent_node_id") is not None and cur.get("rollout") is not None
                and cur.get("kv_entry") in (None, "cold") and _recorded_socket_span(cur) is not None):
            cold_anchor = True
            break
        pid = cur.get("parent_node_id")
        if pid is not None and int(pid) not in nodes_by_id:
            raise MissingTurnFraming("SQL X-ray unavailable: missing inherited room")
        cur = nodes_by_id.get(int(pid)) if pid is not None else None
    chain.reverse()

    target_node = chain[-1]
    switched = cold_anchor
    # A cold receipt anchors the physical history even when compact metadata is absent.
    def access_of(room):
        socket = room.get("sql_socket") or {}
        recorded = _recorded_socket_span(room)
        if recorded is not None:
            typed = recorded.get("kind", {}).get("EnvironmentSocket", {}).get("socket", {})
            if (recorded.get("text") != recorded_sql_socket_envelope(typed)
                    or (socket and recorded["text"] != _sql_socket_bytes(socket))):
                raise ValueError("recorded environment socket conflicts with SQL session metadata")
            return _normalize_access_label(typed.get("access"))
        return _normalize_access_label(socket.get("access_mode") or socket.get("access") or room.get("access_mode"))
    for i in range(len(chain) - 1, 0, -1):
        room = chain[i]
        entry = room.get("kv_entry")
        recorded = _recorded_socket_span(room)
        before, after = access_of(chain[i - 1]), access_of(room)
        changed = before is not None and after is not None and before != after
        if entry in ("resident", "replayed") and (recorded is not None or changed):
            raise ValueError("warm SQL ancestry conflicts with its environment socket or access")
        if entry == "cold" and room.get("rollout") is not None and recorded is None:
            raise ValueError("cold SQL rollout lacks its environment socket")
        if changed and room.get("rollout") is not None and recorded is None:
            raise ValueError("recorded warm SQL ancestry changes access")
        if entry == "cold" or changed:
            chain = chain[i:]
            switched = True
            break
    if target_node.get("node_kind") == "category_arm":
        raw_tids = target_node.get("prompt_token_ids")
        if not isinstance(raw_tids, list) or len(raw_tids) == 0:
            raise _pkg._MissingCapturedPromptTokensError(_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG)
        tok_tuple = tuple(int(t) for t in raw_tids)
        k_div = max(0, int(target_node.get("k_div") or 0))
        raw_emit = target_node.get("emitted_token_ids") or []
        emit_prefix = tuple(int(t) for t in raw_emit[:k_div]) if k_div > 0 else ()
        wire_txt = str(target_node.get("wire_text") or target_node.get("user_prompt") or "")
        explicit_bank = target_node.get("active_bank")
        req_b = str(explicit_bank or target_node.get("requested_bank") or "Base")
        spans_cat = [_pkg.BranchWireSpan(req_b, req_b, wire_txt, "user_prompt", tok_tuple)]
        if emit_prefix:
            spans_cat.append(_pkg.BranchWireSpan(req_b, req_b, "", "cursor", emit_prefix))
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
    wire_style = "post_think_direct"
    if any(record.get("wire_style", wire_style) != wire_style for record in (episode, *chain)):
        raise ValueError("invalid recorded SQL wire style")
    spans: List[BranchWireSpan] = []
    root = chain[0]
    socket_span = _recorded_socket_span(root)
    first_socket = root.get("sql_socket") or (None if switched else episode.get("sql_socket"))
    if socket_span is not None:
        kind = socket_span.get("kind")
        fields = kind.get("EnvironmentSocket") if isinstance(kind, dict) else None
        recorded = fields.get("socket") if isinstance(fields, dict) else None
        text = socket_span.get("text")
        ids = socket_span.get("token_ids")
        if (not isinstance(recorded, dict)
                or not ({"dialect", "caller", "access"} <= set(recorded) <= {"dialect", "caller", "access", "current_date"})
                or fields.get("turn_index") != 0 or socket_span.get("pen") != "HarnessPen"
                or socket_span.get("requested_bank") != "Base" or socket_span.get("resolved_bank") != "Base"
                or socket_span.get("producer_bank") is not None or socket_span.get("inferred_mode") is not None
                or not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < 2**32 for i in ids)
                or text != recorded_sql_socket_envelope(recorded)
                or (first_socket is not None and text != _sql_socket_bytes(first_socket))):
            raise ValueError("recorded environment socket conflicts with SQL session metadata")
        first_socket = recorded
        spans.append(_pkg.BranchWireSpan("Base", "Base", text, "env_socket", tuple(ids)))
    else:
        first_socket = first_socket or target_node.get("sql_socket")
        if isinstance(first_socket, dict):
            spans.append(_pkg.BranchWireSpan("Base", "Base", _sql_socket_bytes(first_socket), "inferred_env_socket"))

    cur_turns = target_node.get("turns") or []
    fork_idx = max(0, len(cur_turns) - 1) if stop_before_turn is None else stop_before_turn
    if type(fork_idx) is not int or not 0 <= fork_idx <= len(cur_turns):
        raise ValueError("requested turn is outside the recorded SQL room")
    observed = (_pkg._extract_turn_mode_and_payload(cur_turns[fork_idx]["action"])[0]
                if fork_idx < len(cur_turns) else None)
    def result(spans, provenance):
        return {
            "tree_id": episode["tree_id"], "episode_index": episode["episode_index"], "node_id": node_id,
            "parent_node_id": target_node.get("parent_node_id"), "depth": target_node.get("depth", 0),
            "lineage": target_node.get("lineage"), "verdict": target_node.get("verdict"),
            "task_kind": target_node.get("task_kind"), "wire_style": wire_style,
            "fork_turn_index": fork_idx, "observed_fork_mode": observed, "wire_provenance": provenance,
            "spans": spans, "full_wire_text": "".join(s.text for s in spans),
        }
    if target_node.get("rollout") is not None:
        return result(_rollout_prefix(chain, fork_idx, socket_span), "recorded_rollout")
    if len(chain) > 1 and any(room.get("lineage") != "unbroken" for room in chain):
        raise MissingTurnFraming("SQL X-ray unavailable: rescued room lacks its consumed ancestral BPE history")
    if len(chain) == 1 and not switched and target_node.get("inherited_history"):
        raise MissingTurnFraming("SQL X-ray unavailable: inherited history has no recorded parent")

    # 1. Ancestor rooms:
    if target_node.get("lineage") == "unbroken" and len(chain) > 1:
        for anc in chain[:-1]:
            if anc.get("rollout") is not None:
                anchored_socket = socket_span if anc is root else None
                inherited = _settled_room_prefix(anc, len(anc["turns"]), ancestor=True, socket_span=anchored_socket)
                spans.extend(inherited[int(anchored_socket is not None):])
                continue
            anc_env = _format_task_user_envelope(anc["user_prompt"])
            spans.append(
                _pkg.BranchWireSpan(
                    "Prefill:User",
                    "Prefill:User",
                    anc_env,
                    "ancestor_room",
                )
            )
            anc_turns = anc.get("turns") or []
            for t_i, t_rec in enumerate(anc_turns):
                act = t_rec["action"]
                m_c, pay = _pkg._extract_turn_mode_and_payload(act)
                inc_obs = not _pkg._is_terminal_yield_turn(m_c, act, t_i + 1 == len(anc_turns))
                spans.extend(
                    _pkg.emit_settled_turn_wire_spans(
                        m_c,
                        t_rec.get("plan", ""),
                        pay,
                        t_rec.get("observation", ""),
                        include_observation=inc_obs,
                        role_prefix="ancestor_room",
                    )
                )
    # 2. Current node user prompt + turns up to `fork_turn_idx`:
    target_env = _format_task_user_envelope(target_node["user_prompt"])
    spans.append(
        _pkg.BranchWireSpan(
            "Prefill:User",
            "Prefill:User",
            target_env,
            "user_prompt",
        )
    )
    for t_i in range(min(fork_idx, len(cur_turns))):
        t_rec = cur_turns[t_i]
        act = t_rec["action"]
        m_c, pay = _pkg._extract_turn_mode_and_payload(act)
        spans.extend(
            _pkg.emit_settled_turn_wire_spans(
                m_c,
                t_rec.get("plan", ""),
                pay,
                t_rec.get("observation", ""),
                include_observation=not _pkg._is_terminal_yield_turn(m_c, act, t_i + 1 == len(cur_turns)),
                role_prefix="current",
            )
        )

    fork = cur_turns[fork_idx] if fork_idx < len(cur_turns) else {}
    spans.append(_pkg.BranchWireSpan(
        "ThinkingStance", "ThinkingStance",
        f"{POST_THINK_TURN_OPEN_PREFILL}{fork.get('thinking', '')}</think>", "current:think",
    ))
    spans.append(_pkg.BranchWireSpan(
        "OrientTrunk", "OrientTrunk", POST_THINK_MODE_OPEN_FRAMING, "mode_fork_cursor",
    ))

    return result(spans, "inferred_from_compact_turns")


def spot_check_eval_report_context_windows(report: Dict[str, Any], *, sample_limit: int = 6) -> Dict[str, Any]:
    """
    Audit `ungraded == 0`, count `unbroken` vs `checkpoint_rescued` vs `broken_ancestor` by depth,
    verify every unbroken `d >= 1` child has a physically usable parent and non-empty `inherited_history`,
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
            passed = _pkg._is_pass_verdict(verdict)
            ungraded = _pkg._verdict_tier(verdict) == "ungraded"
            pending = _pkg._verdict_tier(verdict) == "needs_review"

            bucket = by_depth.setdefault(
                d, {"nodes": 0, "passed": 0, "ungraded": 0, "needs_review": 0, "unbroken": 0, "checkpoint_rescued": 0, "live_after_ancestor_rescue": 0, "conditional_after_rejected_ask": 0, "conditional_after_ancestor_verdict": 0, "broken_ancestor": 0}
            )
            bucket["nodes"] += 1
            bucket["passed"] += int(passed)
            bucket["ungraded"] += int(ungraded)
            bucket["needs_review"] += int(pending)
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
                        f"{ep['tree_id']} n={n['node_id']}: {_pkg.MISSING_FAILURE_PROMPT_TOKENS_MSG}"
                    )
            if d > 0:
                pid = n.get("parent_node_id")
                p_node = nodes_by_id.get(int(pid)) if pid is not None else None
                if p_node is not None:
                    usable = p_node.get("completed_with_usable_poststate", _pkg._is_pass_verdict(p_node.get("verdict")))
                    if lin == "checkpoint_rescued" and usable:
                        anomalies.append(f"{ep['tree_id']} n={n['node_id']} d={d} was checkpoint_rescued despite usable parent n={pid}")
                    if lin == "unbroken" and (not usable or p_node.get("lineage") != "unbroken"):
                        anomalies.append(f"{ep['tree_id']} n={n['node_id']} d={d} marked unbroken without usable unbroken parent n={pid}")
                if lin == "unbroken" and not n.get("inherited_history"):
                    anomalies.append(
                        f"{ep['tree_id']} n={n['node_id']} d={d} marked unbroken with empty inherited_history"
                    )
                if lin == "unbroken" and passed and len(unbroken_samples) < sample_limit:
                    try:
                        rec = _pkg.reconstruct_node_lineage_spans(ep, int(n["node_id"]))
                    except MissingTurnFraming as exc:
                        anomalies.append(f"{ep['tree_id']} n={n['node_id']}: {exc}")
                        continue
                    unbroken_samples.append(
                        {
                            "tree_id": ep["tree_id"],
                            "node_id": int(n["node_id"]),
                            "parent_node_id": pid,
                            "depth": d,
                            "verdict": verdict,
                            "wire_chars": len(rec["full_wire_text"]),
                            "wire_provenance": rec.get("wire_provenance"),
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
