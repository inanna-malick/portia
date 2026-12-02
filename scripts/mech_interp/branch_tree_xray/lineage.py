"""Reconstruct wire spans and validate inherited SQL context."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch

from portia_schemas.nursery_report import recorded_sql_socket_envelopes, sql_socket_envelopes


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

TURN_OPEN_PREFILL = "<|im_start|>assistant\n<think>\n[MODE:"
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

MODE_TOKEN_IDS_QWEN35: Dict[str, int] = {
    "Probe": 5140,
    "Read": 18104,
    "Ask": 5574,
    "Write": 37272,
    "Result": 27604,
    "Abstain": 13732,
}


def resolve_qwen35_header(tokenizer: Any, mode: str) -> List[int]:
    """Require the exact calibration/types.rs mode pieces and portia-core/bpe.rs IDs."""
    first, tail = {
        'Probe': (' PRO', [(11261, 'BE')]), 'Read': (' READ', []), 'Write': (' WRITE', []),
        'Ask': (' AS', [(42, 'K')]), 'Result': (' RESULT', []), 'Abstain': (' AB', [(759, 'ST'), (6622, 'AIN')]),
    }[mode]
    header = [(MODE_TOKEN_IDS_QWEN35[mode], first), *tail, (60, ']')]
    for token_id, piece in header:
        encoded = tokenizer.encode(piece, add_special_tokens=False)
        if encoded != [token_id] or tokenizer.decode(encoded, skip_special_tokens=False, clean_up_tokenization_spaces=False) != piece:
            raise ValueError(f'{mode}: expected Rust header piece {piece!r} at ID {token_id}, got {encoded}')
    return [token_id for token_id, _ in header]


def has_gated_deltanet_layers(model: torch.nn.Module) -> bool:
    """Return `True` iff `model` contains at least one `Gated-DeltaNet` (`linear_attn`) decoder block."""
    return any(hasattr(blk, "linear_attn") for blk in _pkg._get_layers(model))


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
        default_tid = _pkg.MODE_TOKEN_IDS_QWEN35.get(mode_name)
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
        canon_m = _pkg.MODE_CANONICAL.get(stripped.lower())
        if canon_m is not None:
            modes_map = _pkg.resolve_mode_token_ids(tokenizer, vocab_len)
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

    modes_fallback = _pkg.resolve_mode_token_ids(tokenizer, vocab_len)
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


class MissingTurnFraming(ValueError):
    """The recorded history cannot distinguish the two SQL relay schedules."""


def _witnessed_wire_style(episode, chain):
    pre, post = "pre_think_with_plan", "post_think_direct"
    styles = set()
    for record in [episode, *chain]:
        explicit = record.get("wire_style")
        if explicit is not None:
            if explicit not in (pre, post):
                raise ValueError(f"Invalid recorded QwenTurnWireStyle {explicit!r}")
            styles.add(explicit)
        for container in [record, *record.get("turns", ())]:
            for span in container.get("spans", ()):
                if not span.get("token_ids"):
                    continue
                kind = span.get("kind", {})
                relay = kind.get("AssistantRelaySpan", {}) if isinstance(kind, dict) else {}
                phase = relay.get("phase", span.get("phase"))
                if phase in ("ThinkingBody", "PostThinkingPrefill"):
                    styles.add(post)
                if phase in ("PlanBody", "PostPlanPrefill"):
                    styles.add(pre)
                bank = span.get("requested_bank")
                if isinstance(bank, str) and bank.startswith("ModePlan:"):
                    styles.add(pre)
                collapsed = kind.get("AssistantCollapsedSpan", {}) if isinstance(kind, dict) else {}
                if collapsed.get("collapsed_index") == 0:
                    if bank == "Base":
                        styles.add(post)
                    elif bank == "OrientTrunk":
                        styles.add(pre)
    if len(styles) > 1:
        raise ValueError("conflicting turn framing in recorded wire_style and assistant spans")
    if not styles:
        raise MissingTurnFraming("SQL X-ray unavailable: history lacks a recorded wire_style or distinguishing assistant token spans")
    return styles.pop()


def _normalize_access_label(raw_access: Optional[str]) -> Optional[str]:
    if not raw_access:
        return None
    norm = str(raw_access).strip().lower().replace("_", "-")
    if norm in ("read-only", "read-write"):
        return norm
    raise ValueError(f"Invalid SQL session access mode {raw_access!r}")


def _sql_socket_bytes(socket: Dict[str, Any]) -> tuple[str, str]:
    dialect_raw = str(socket.get("dialect") or "sqlite3").strip().lower()
    dialect = "sqlite3" if dialect_raw in ("sqlite", "sqlite3") else dialect_raw
    access = _normalize_access_label(socket.get("access_mode") or socket.get("access")) or "read-write"
    caller_raw = str(socket.get("caller") or socket.get("channel") or "human_colleague").strip().lower()
    callers = {"subagent_ipc": "subagent IPC", "subagent-ipc": "subagent IPC", "subagent ipc": "subagent IPC",
               "subagent": "subagent IPC", "ipc": "subagent IPC", "human_colleague": "colleague session",
               "human-colleague": "colleague session", "colleague": "colleague session", "colleague session": "colleague session"}
    return sql_socket_envelopes(dialect, access, callers.get(caller_raw, caller_raw))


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


def _format_task_user_envelope(user_prompt: str, access_transition: Optional[str]) -> str:
    if access_transition:
        return f"<|im_start|>user\nenv: access changed to {access_transition}.\n{user_prompt}<|im_end|>\n"
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n"


def emit_exact_turn_wire_spans(
    canon_mode: str,
    plan: str,
    payload: str,
    observation: str,
    *,
    include_observation: bool,
    role_prefix: str = "",
    wire_style: str,
) -> List[BranchWireSpan]:
    """Mirror `crates/runtime/portia-runtime/src/wire/replay.rs:emit_replay_spans_for_turn_with_style` byte-for-byte."""
    open_tag, close_tag = _pkg.MODE_ROUTE_TAGS[canon_mode]
    pfx = f"{role_prefix}:" if role_prefix else ""
    if wire_style == "post_think_direct":
        spans = [
            _pkg.BranchWireSpan(
                "Base",
                "Base",
                f"{_pkg.POST_THINK_TURN_OPEN_PREFILL}{plan}</think>",
                f"{pfx}think",
            ),
            _pkg.BranchWireSpan(
                "OrientTrunk",
                "OrientTrunk",
                f"{_pkg.POST_THINK_MODE_OPEN_FRAMING} {canon_mode.upper()}]",
                f"{pfx}orient",
            ),
            _pkg.BranchWireSpan(
                f"ModePayload:{canon_mode}",
                f"ModePayload:{canon_mode}",
                f"\n{open_tag}\n{payload}\n",
                f"{pfx}payload",
            ),
            _pkg.BranchWireSpan(
                "Base",
                "Base",
                f"{close_tag}<|im_end|>\n",
                f"{pfx}close",
            ),
        ]
    else:
        clean_plan = plan.rstrip("\r\n")
        plan_sep = "" if not clean_plan else " "
        spans = [
            _pkg.BranchWireSpan(
                "OrientTrunk",
                "OrientTrunk",
                f"{_pkg.TURN_OPEN_PREFILL} {canon_mode.upper()}]",
                f"{pfx}orient",
            ),
            _pkg.BranchWireSpan(
                f"ModePlan:{canon_mode}",
                f"ModePlan:{canon_mode}",
                f"\nPlan:{plan_sep}{clean_plan}\n",
                f"{pfx}plan",
            ),
            _pkg.BranchWireSpan(
                f"ModePayload:{canon_mode}",
                f"ModePayload:{canon_mode}",
                f"</think>\n{open_tag}\n{payload}\n",
                f"{pfx}payload",
            ),
            _pkg.BranchWireSpan(
                "Base",
                "Base",
                f"{close_tag}<|im_end|>\n",
                f"{pfx}close",
            ),
        ]
    if include_observation and observation:
        obs_role = f"{pfx}{canon_mode.lower()}_obs"
        spans.append(
            _pkg.BranchWireSpan(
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
    nodes_by_id: Dict[int, Dict[str, Any]] = {int(n["node_id"]): n for n in (
        *episode.get("lineage_setup", []), *episode.get("nodes", [])
    )}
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
    wire_style = _witnessed_wire_style(episode, chain)
    spans: List[BranchWireSpan] = []
    disclosed_access: Optional[str] = None
    root = chain[0]
    socket_span = _recorded_socket_span(root)
    first_socket = root.get("sql_socket") or episode.get("sql_socket")
    if socket_span is not None:
        kind = socket_span.get("kind")
        fields = kind.get("EnvironmentSocket") if isinstance(kind, dict) else None
        recorded = fields.get("socket") if isinstance(fields, dict) else None
        text = socket_span.get("text")
        ids = socket_span.get("token_ids")
        if (not isinstance(recorded, dict) or set(recorded) != {"dialect", "caller", "access"}
                or fields.get("turn_index") != 0 or socket_span.get("pen") != "HarnessPen"
                or socket_span.get("requested_bank") != "Base" or socket_span.get("resolved_bank") != "Base"
                or socket_span.get("producer_bank") is not None or socket_span.get("inferred_mode") is not None
                or not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 2**32 for i in ids)
                or text not in recorded_sql_socket_envelopes(recorded)
                or (first_socket is not None and text not in _sql_socket_bytes(first_socket))):
            raise ValueError("recorded environment socket conflicts with SQL session metadata")
        first_socket = recorded
        spans.append(_pkg.BranchWireSpan("Base", "Base", text, "env_socket", tuple(ids) if ids else None))
    else:
        first_socket = first_socket or target_node.get("sql_socket")
        if isinstance(first_socket, dict):
            spans.append(_pkg.BranchWireSpan("Base", "Base", _sql_socket_bytes(first_socket)[1], "inferred_legacy_env_socket"))
    if isinstance(first_socket, dict):
        disclosed_access = _normalize_access_label(
            first_socket.get("access_mode") or first_socket.get("access")
        ) or "read-write"

    def _next_room_envelope(room_prompt: str, room_node: Optional[Dict[str, Any]]) -> str:
        nonlocal disclosed_access
        if disclosed_access is None or not isinstance(room_node, dict):
            return _format_task_user_envelope(room_prompt, None)
        sock = room_node.get("sql_socket")
        cur_access = _normalize_access_label(
            (sock.get("access_mode") or sock.get("access")) if isinstance(sock, dict) else room_node.get("access_mode")
        )
        if cur_access and cur_access != disclosed_access:
            disclosed_access = cur_access
            return _format_task_user_envelope(room_prompt, cur_access)
        return _format_task_user_envelope(room_prompt, None)

    # 1. Ancestor rooms:
    if target_node.get("lineage") == "unbroken" and len(chain) > 1:
        for anc_i, anc in enumerate(chain[:-1]):
            anc_env = (
                _format_task_user_envelope(anc["user_prompt"], None)
                if anc_i == 0
                else _next_room_envelope(anc["user_prompt"], anc)
            )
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
                    _pkg.emit_exact_turn_wire_spans(
                        m_c,
                        t_rec.get("plan", ""),
                        pay,
                        t_rec.get("observation", ""),
                        include_observation=inc_obs,
                        role_prefix="ancestor_room",
                        wire_style=wire_style,
                    )
                )
    elif target_node.get("inherited_history"):
        # Rescued lineage fallback: reconstruct from `inherited_history` Room entries.
        anc_chain = chain[:-1]
        for h_idx, h_room in enumerate(target_node["inherited_history"]):
            if isinstance(h_room, dict) and "request" in h_room:
                req_txt = h_room["request"]
                h_turns = h_room.get("turns") or []
            elif isinstance(h_room, dict) and "room" in h_room:
                req_txt = h_room["room"]["request"]
                h_turns = h_room["room"].get("turns") or []
            else:
                continue
            anc_meta = anc_chain[h_idx] if h_idx < len(anc_chain) else None
            anc_env = (
                _format_task_user_envelope(req_txt, None)
                if h_idx == 0
                else _next_room_envelope(req_txt, anc_meta)
            )
            spans.append(
                _pkg.BranchWireSpan(
                    "Prefill:User",
                    "Prefill:User",
                    anc_env,
                    "ancestor_room",
                )
            )
            synth_plan = (
                "Complete prior task step.\n"
                if wire_style == "post_think_direct"
                else "Complete prior task step."
            )
            for t_i, t_rec in enumerate(h_turns):
                act = t_rec["action"]
                m_c, pay = _pkg._extract_turn_mode_and_payload(act)
                obs_txt = t_rec.get("observation") or ""
                spans.extend(
                    _pkg.emit_exact_turn_wire_spans(
                        m_c,
                        synth_plan,
                        pay,
                        obs_txt,
                        include_observation=bool(obs_txt),
                        role_prefix="ancestor_room",
                        wire_style=wire_style,
                    )
                )

    # 2. Current node user prompt + turns up to `fork_turn_idx`:
    target_env = (
        _format_task_user_envelope(target_node["user_prompt"], None)
        if len(chain) == 1
        else _next_room_envelope(target_node["user_prompt"], target_node)
    )
    spans.append(
        _pkg.BranchWireSpan(
            "Prefill:User",
            "Prefill:User",
            target_env,
            "user_prompt",
        )
    )
    cur_turns = target_node.get("turns") or []
    fork_idx = (len(cur_turns) - 1) if stop_before_turn is None else min(stop_before_turn, len(cur_turns))
    fork_idx = max(0, fork_idx)

    for t_i in range(min(fork_idx, len(cur_turns))):
        t_rec = cur_turns[t_i]
        act = t_rec["action"]
        m_c, pay = _pkg._extract_turn_mode_and_payload(act)
        spans.extend(
            _pkg.emit_exact_turn_wire_spans(
                m_c,
                t_rec.get("plan", ""),
                pay,
                t_rec.get("observation", ""),
                include_observation=True,
                role_prefix="current",
                wire_style=wire_style,
            )
        )

    # Stop right on `[MODE:` (`OrientTrunk` readout cursor under `wire_style`):
    if wire_style == "post_think_direct":
        fork_plan = cur_turns[fork_idx].get("plan", "") if fork_idx < len(cur_turns) else ""
        spans.append(
            _pkg.BranchWireSpan(
                "Base",
                "Base",
                f"{_pkg.POST_THINK_TURN_OPEN_PREFILL}{fork_plan}</think>",
                "current:think",
            )
        )
        spans.append(
            _pkg.BranchWireSpan(
                "OrientTrunk",
                "OrientTrunk",
                _pkg.POST_THINK_MODE_OPEN_FRAMING,
                "mode_fork_cursor",
            )
        )
    else:
        spans.append(
            _pkg.BranchWireSpan(
                "OrientTrunk",
                "OrientTrunk",
                _pkg.TURN_OPEN_PREFILL,
                "mode_fork_cursor",
            )
        )

    observed_fork_mode = None
    if fork_idx < len(cur_turns):
        observed_fork_mode, _ = _pkg._extract_turn_mode_and_payload(cur_turns[fork_idx]["action"])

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
        "wire_style": wire_style,
        "spans": spans,
        "full_wire_text": "".join(s.text for s in spans),
    }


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
