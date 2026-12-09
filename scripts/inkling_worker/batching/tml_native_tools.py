"""First-party `tml_v0` 4-tool coding wire helpers (`ExoWireProfile::TmlNativeTools`).

Extends `tml_native_bash` post-thinking `tml_v0` decoding across the 4 native `tml_v0` tools
(`'bash' -> 'bash'`, `'read' -> 'read'`, `'edit' -> 'edit'`, `'grep' -> 'rg'`) plus natural-text
completion (`'<|content_text|>' -> 'respond'`) with `0` `200_039..200_056` `Exo` ISA opcode patches.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import os
from typing import Any

import torch

ENV_SPRING_READ_ECHOPRAXIA: str = "PORTIA_SPRING_READ_ECHOPRAXIA"
ENV_SPRING_WRAPUP_VERIFY: str = "PORTIA_SPRING_WRAPUP_VERIFY"
_NATURAL_VOCAB_LIMIT_DEFAULT: int = 199_998
_TOK_MESSAGE_USER: int = 200_000
_TOK_MESSAGE_MODEL: int = 200_001
_TOK_MESSAGE_SYSTEM: int = 200_002
_TOK_MESSAGE_TOOL: int = 200_003
_TOK_CONTENT_TEXT: int = 200_004
_TOK_END_MESSAGE: int = 200_010
_TOK_CONTENT_TOOL_ERROR: int = 200_022
_TOK_MESSAGE_CHILD: int = 200_042
_TOK_MESSAGE_PARENT: int = 200_044
_NON_MODEL_NON_TOOL_ROLES: frozenset[int] = frozenset(
    {_TOK_MESSAGE_USER, _TOK_MESSAGE_SYSTEM, _TOK_MESSAGE_CHILD, _TOK_MESSAGE_PARENT}
)


@dataclass(frozen=True, slots=True)
class ReadEchopraxiaSpringConfig:
    tension: float = 4.0
    horizon_tokens: int = 35
    min_reads: int = 2


@dataclass(frozen=True, slots=True)
class WrapupVerifySpringConfig:
    tension: float = 4.5


def _extract_hairsprings_map(req_or_turn: Any) -> dict[str, Any] | None:
    if isinstance(req_or_turn, dict):
        hs = req_or_turn.get("hairsprings")
        return hs if isinstance(hs, dict) else None
    for attr in ("base_turn", "inner", "req"):
        sub = getattr(req_or_turn, attr, None)
        if isinstance(sub, dict) and isinstance(sub.get("hairsprings"), dict):
            return sub["hairsprings"]
    return None


def _require_finite_tension(raw_val: Any, label: str) -> float:
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        raise ValueError(f"{label} tension must be a finite number, got {raw_val!r}")
    val = float(raw_val)
    if not math.isfinite(val):
        raise ValueError(f"{label} tension must be finite, got {raw_val!r}")
    return val


def resolve_read_echopraxia_spring(req_or_turn: Any) -> ReadEchopraxiaSpringConfig | None:
    """Parse opt-in `read_echopraxia` spring from `req['hairsprings']` or `PORTIA_SPRING_READ_ECHOPRAXIA`."""
    hs = _extract_hairsprings_map(req_or_turn)
    if hs is not None and "read_echopraxia" in hs and hs["read_echopraxia"] is not None:
        spec = hs["read_echopraxia"]
        if isinstance(spec, bool):
            return ReadEchopraxiaSpringConfig() if spec else None
        if isinstance(spec, (int, float)):
            t = _require_finite_tension(spec, "read_echopraxia")
            return ReadEchopraxiaSpringConfig(tension=t) if t > 0.0 else None
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid read_echopraxia spec: {spec!r}")
        if not bool(spec.get("enabled", True)):
            return None
        t = _require_finite_tension(spec.get("tension", 4.0), "read_echopraxia")
        horizon = int(spec.get("horizon_tokens", 35))
        min_reads = int(spec.get("min_reads", 2))
        if min_reads < 1:
            raise ValueError(f"read_echopraxia min_reads must be >= 1, got {min_reads}")
        return ReadEchopraxiaSpringConfig(tension=t, horizon_tokens=horizon, min_reads=min_reads) if (t > 0.0 and horizon > 0) else None

    env_raw = os.environ.get(ENV_SPRING_READ_ECHOPRAXIA, "").strip()
    if not env_raw or env_raw.lower() in ("0", "false", "off", "no", "none"):
        return None
    if env_raw in ("1",) or env_raw.lower() in ("true", "on", "yes"):
        return ReadEchopraxiaSpringConfig()
    parts = env_raw.split(":")
    if len(parts) > 3:
        raise ValueError(f"Invalid {ENV_SPRING_READ_ECHOPRAXIA}={env_raw!r}")
    t = _require_finite_tension(float(parts[0]), ENV_SPRING_READ_ECHOPRAXIA)
    horizon = int(parts[1]) if len(parts) >= 2 and parts[1].strip() else 35
    min_reads = int(parts[2]) if len(parts) == 3 and parts[2].strip() else 2
    if min_reads < 1:
        raise ValueError(f"{ENV_SPRING_READ_ECHOPRAXIA} min_reads must be >= 1, got {min_reads}")
    return ReadEchopraxiaSpringConfig(tension=t, horizon_tokens=horizon, min_reads=min_reads) if (t > 0.0 and horizon > 0) else None


def resolve_wrapup_verify_spring(req_or_turn: Any) -> WrapupVerifySpringConfig | None:
    """Parse opt-in `wrapup_verify` spring from `req['hairsprings']` or `PORTIA_SPRING_WRAPUP_VERIFY`."""
    hs = _extract_hairsprings_map(req_or_turn)
    if hs is not None and "wrapup_verify" in hs and hs["wrapup_verify"] is not None:
        spec = hs["wrapup_verify"]
        if isinstance(spec, bool):
            return WrapupVerifySpringConfig() if spec else None
        if isinstance(spec, (int, float)):
            t = _require_finite_tension(spec, "wrapup_verify")
            return WrapupVerifySpringConfig(tension=t) if t > 0.0 else None
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid wrapup_verify spec: {spec!r}")
        if not bool(spec.get("enabled", True)):
            return None
        t = _require_finite_tension(spec.get("tension", 4.5), "wrapup_verify")
        return WrapupVerifySpringConfig(tension=t) if t > 0.0 else None

    env_raw = os.environ.get(ENV_SPRING_WRAPUP_VERIFY, "").strip()
    if not env_raw or env_raw.lower() in ("0", "false", "off", "no", "none"):
        return None
    if env_raw in ("1",) or env_raw.lower() in ("true", "on", "yes"):
        return WrapupVerifySpringConfig()
    t = _require_finite_tension(float(env_raw), ENV_SPRING_WRAPUP_VERIFY)
    return WrapupVerifySpringConfig(tension=t) if t > 0.0 else None


def _decode_tool_header_tokens(engine: Any, hdr_tids: list[int]) -> str:
    if not hdr_tids:
        return ""
    codec = getattr(engine, "plain_codec", None)
    if codec is not None and hasattr(codec, "decode_plain"):
        return str(codec.decode_plain(hdr_tids))
    raw_fn = getattr(engine, "_raw_token_bytes", None)
    if callable(raw_fn):
        return b"".join(raw_fn(int(t)) for t in hdr_tids).decode("utf-8", errors="replace")
    return ""


def count_consecutive_trailing_reads(engine: Any, token_ids: Sequence[int]) -> int:
    """Count consecutive trailing `<|message_tool|>read...` blocks at history tail (ignoring `<|message_model|>`)."""
    limit = int(getattr(engine, "natural_vocab_limit", _NATURAL_VOCAB_LIMIT_DEFAULT))
    n = len(token_ids)
    consecutive = 0
    i = 0
    while i < n:
        tid = int(token_ids[i])
        if tid in _NON_MODEL_NON_TOOL_ROLES:
            consecutive = 0
            i += 1
            continue
        if tid == _TOK_MESSAGE_TOOL:
            j = i + 1
            hdr_tids: list[int] = []
            while j < n and int(token_ids[j]) < limit:
                hdr_tids.append(int(token_ids[j]))
                j += 1
            tag = int(token_ids[j]) if j < n else -1
            hdr_name = _decode_tool_header_tokens(engine, hdr_tids)
            if tag in (_TOK_CONTENT_TEXT, _TOK_CONTENT_TOOL_ERROR) and hdr_name == "read":
                consecutive += 1
            else:
                consecutive = 0
            i = j + 1
            while i < n and int(token_ids[i]) != _TOK_END_MESSAGE and int(token_ids[i]) < 200_000:
                i += 1
            continue
        i += 1
    return consecutive


def resolve_active_read_echopraxia_spring(
    engine: Any,
    req_or_turn: Any,
    token_ids: Sequence[int],
) -> ReadEchopraxiaSpringConfig | None:
    cfg = resolve_read_echopraxia_spring(req_or_turn)
    if cfg is None:
        return None
    return cfg if count_consecutive_trailing_reads(engine, token_ids) >= cfg.min_reads else None


def apply_read_echopraxia_spring_inplace(
    logits_1d: torch.Tensor,
    *,
    step_idx: int,
    spring: ReadEchopraxiaSpringConfig | None,
    tok_end_message: int = _TOK_END_MESSAGE,
) -> None:
    if spring is None or not (0 <= step_idx < spring.horizon_tokens):
        return
    if 0 <= int(tok_end_message) < int(logits_1d.shape[-1]) and bool(torch.isfinite(logits_1d[int(tok_end_message)])):
        decay = float(spring.tension) * (1.0 - (float(step_idx) / float(spring.horizon_tokens)))
        logits_1d[int(tok_end_message)] = logits_1d[int(tok_end_message)] - decay


def has_unverified_wrapup_tool_history(engine: Any, token_ids: Sequence[int]) -> bool:
    """Return `True` if latest `<|message_tool|>` errored or an `<|message_tool|>edit<|content_text|>` awaits `bash`."""
    limit = int(getattr(engine, "natural_vocab_limit", _NATURAL_VOCAB_LIMIT_DEFAULT))
    n = len(token_ids)
    last_obs_was_error = False
    has_unverified_edit = False
    i = 0
    while i < n:
        tid = int(token_ids[i])
        if tid in _NON_MODEL_NON_TOOL_ROLES:
            last_obs_was_error = False
            has_unverified_edit = False
            i += 1
            continue
        if tid == _TOK_MESSAGE_TOOL:
            j = i + 1
            hdr_tids: list[int] = []
            while j < n and int(token_ids[j]) < limit:
                hdr_tids.append(int(token_ids[j]))
                j += 1
            tag = int(token_ids[j]) if j < n else -1
            hdr_name = _decode_tool_header_tokens(engine, hdr_tids)
            if tag == _TOK_CONTENT_TOOL_ERROR:
                last_obs_was_error = True
            elif tag == _TOK_CONTENT_TEXT:
                last_obs_was_error = False
                if hdr_name == "edit":
                    has_unverified_edit = True
                elif hdr_name == "bash":
                    has_unverified_edit = False
            i = j + 1
            while i < n and int(token_ids[i]) != _TOK_END_MESSAGE and int(token_ids[i]) < 200_000:
                i += 1
            continue
        i += 1
    return bool(last_obs_was_error or has_unverified_edit)


def resolve_active_wrapup_verify_tension(
    engine: Any,
    req_or_turn: Any,
    token_ids: Sequence[int],
    *,
    is_tools: bool,
) -> float:
    if not is_tools:
        return 0.0
    cfg = resolve_wrapup_verify_spring(req_or_turn)
    if cfg is None:
        return 0.0
    return float(cfg.tension) if has_unverified_wrapup_tool_history(engine, token_ids) else 0.0


def apply_wrapup_verify_spring(
    logits_1d: torch.Tensor,
    *,
    tension: float,
    tok_content_text: int = _TOK_CONTENT_TEXT,
) -> torch.Tensor:
    if tension <= 0.0:
        return logits_1d
    work = logits_1d.detach().float().clone()
    idx = int(tok_content_text)
    if 0 <= idx < int(work.shape[-1]) and bool(torch.isfinite(work[idx])):
        work[idx] = work[idx] - float(tension)
    return work

TML_NATIVE_TOOL_HEADER_TO_CHANNEL: dict[str, str] = {
    "bash": "bash",
    "read": "read",
    "edit": "edit",
    "grep": "rg",
}

TML_NATIVE_CHANNEL_TO_TOOL_HEADER: dict[str, str] = {
    "bash": "bash",
    "read": "read",
    "edit": "edit",
    "rg": "grep",
}


def is_tml_native_tools_profile(raw: Any) -> bool:
    """Return `True` when `raw` selects `ExoWireProfile::TmlNativeTools`."""
    norm = str(raw or "").strip().lower()
    return norm in ("tmlnativetools", "tml_native_tools", "tml-native-tools")


def is_tml_native_v0_profile(raw: Any) -> bool:
    """Return `True` for stock `tml_v0` profiles (`TmlNativeBash` or `TmlNativeTools`)."""
    norm = str(raw or "").strip().lower()
    return norm in (
        "tmlnativebash",
        "tml_native_bash",
        "tml-native-bash",
        "tmlnativetools",
        "tml_native_tools",
        "tml-native-tools",
    )


def resolve_tool_header_token_ids(engine: Any, header_name: str) -> list[int]:
    """Encode a `tml_v0` tool header name (`'bash'`, `'read'`, `'edit'`, `'grep'`) into natural BPE IDs."""
    ids = [int(t) for t in engine.plain_codec.encode_plain(header_name)]
    if ids:
        return ids
    limit = int(getattr(engine, "natural_vocab_limit", 1))
    return [0 if limit > 0 else 0]


def resolve_tml_native_tools_branch(
    branches: list[Any],
    *,
    is_plain_text: bool,
    hdr_name: str,
) -> Any:
    """Map a `tml_v0` post-thinking block opener onto its active `ParsedExoIsaBranchSpec`."""
    target_ch = "respond" if is_plain_text else TML_NATIVE_TOOL_HEADER_TO_CHANNEL.get(hdr_name)
    if target_ch is not None:
        for branch in branches:
            if branch.channel == target_ch:
                return branch
    return branches[0]


def _extract_block_tool_header(mode_text: str) -> str:
    stripped = mode_text
    if stripped.startswith("<|message_model|>"):
        stripped = stripped[len("<|message_model|>") :]
    if stripped.endswith("<|content_invoke_tool_json|>"):
        stripped = stripped[: -len("<|content_invoke_tool_json|>")]
    return stripped


def resolve_tml_native_tools_turn_branch_and_payload(
    branches: list[Any],
    blocks: list[Any],
    tok_invoke_tool_json: int,
) -> tuple[Any, str]:
    """Resolve the emitted turn `ParsedExoIsaBranchSpec` and `raw_payload` across multi-block `tml_v0` turns.

    - Single tool call (with optional preceding `<|content_text|>` preamble): maps the tool header
      (`bash -> bash`, `read -> read`, `edit -> edit`, `grep -> rg`) and sets `raw_payload` to the
      tool block's JSON body.
    - Multiple tool calls: maps the first tool header (matching `finalize_span_output`) and joins
      block bodies so downstream `ClassifiedTmlNativeToolsTurn` surfaces `FormatError`.
    - Text-only completion (`0` tool calls): maps to `'respond'` (`ExoChannel::Respond`).
    """
    if not blocks:
        return branches[0], ""
    tool_blocks = [
        blk
        for blk in blocks
        if blk.mode_token_ids and int(blk.mode_token_ids[-1]) == int(tok_invoke_tool_json)
    ]
    if tool_blocks:
        first_hdr = _extract_block_tool_header(tool_blocks[0].mode_text)
        chosen = resolve_tml_native_tools_branch(branches, is_plain_text=False, hdr_name=first_hdr)
        raw_payload = (
            tool_blocks[0].body_text
            if len(tool_blocks) == 1
            else "\n".join(b.body_text for b in blocks)
        )
        return chosen, raw_payload

    chosen = resolve_tml_native_tools_branch(branches, is_plain_text=True, hdr_name="")
    raw_payload = blocks[0].body_text if len(blocks) == 1 else "\n".join(b.body_text for b in blocks)
    return chosen, raw_payload


def compute_tml_native_tools_coda_margin_and_map(
    logits_1d: torch.Tensor | None,
    *,
    engine: Any,
    branches: list[Any],
    tok_content_text: int,
) -> tuple[float | None, dict[str, float]]:
    """Measure `CodaAndAction` contrast at `200_001` across `{bash, read, edit, rg ('grep'), respond ('200004')}`."""
    if logits_1d is None:
        return None, {}
    v_len = int(logits_1d.shape[-1])
    det = logits_1d.detach().float()
    scores: dict[str, float] = {}
    for branch in branches:
        ch = branch.channel
        if ch == "respond":
            tid = int(tok_content_text)
        elif ch in TML_NATIVE_CHANNEL_TO_TOOL_HEADER:
            hdr = TML_NATIVE_CHANNEL_TO_TOOL_HEADER[ch]
            tid = resolve_tool_header_token_ids(engine, hdr)[0]
        else:
            continue
        if 0 <= tid < v_len:
            scores[ch] = float(det[tid].cpu().item())
    if "respond" not in scores and 0 <= int(tok_content_text) < v_len:
        scores["respond"] = float(det[int(tok_content_text)].cpu().item())
    if len(scores) < 2:
        return (0.0 if len(scores) == 1 else None), scores
    ordered = sorted(scores.values(), reverse=True)
    return float(ordered[0] - ordered[1]), scores


def decode_tml_native_bash_guided_replay(turn: Any):
    """Coroutine teacher-forcing a `GuidedReplay` turn under `TmlNativeBash` or `TmlNativeTools`."""
    from copy import copy as _shallow_copy
    from worker_common.banks import AnchorKind, BASE_BANK
    from worker_common.tml_bash_loci import scan_tml_bash_command_loci
    from ..engine import TOK_CONTENT_TEXT, TOK_END_MESSAGE, TOK_INVOKE_TOOL_JSON, TOK_MODEL_END_SAMPLING
    from .tml_native_bash import TmlPostThinkBlockRecord, resolve_bash_header_token_ids

    def _bind_anc(cursor_anchor: Any, emitted_tid: int) -> Any:
        bound = _shallow_copy(cursor_anchor)
        bound.emitted_token_id = int(emitted_tid)
        return bound

    is_tools = bool(getattr(turn, "is_tml_native_tools", False))
    if is_tools and turn.chosen_branch.channel == "respond":
        tool_hdr, mode_tids, mode_text = None, [TOK_CONTENT_TEXT], "<|content_text|>"
    else:
        tool_hdr = TML_NATIVE_CHANNEL_TO_TOOL_HEADER.get(turn.chosen_branch.channel, "bash") if is_tools else "bash"
        hdr_ids = (
            resolve_tool_header_token_ids(turn.eng, tool_hdr) if is_tools else resolve_bash_header_token_ids(turn.eng)
        )
        mode_tids, mode_text = [*hdr_ids, TOK_INVOKE_TOOL_JSON], f"{tool_hdr}<|content_invoke_tool_json|>"
    if AnchorKind.COT_END_HANDOFF.value in turn.captured_anchors_by_kind:
        turn.captured_anchors_by_kind[AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(mode_tids[0])

    turn.payload_token_ids = list(turn._guided_payload_ids)
    want_hinge_anchor = turn.need_anchors and AnchorKind.CODE_FENCE_HINGE.value in turn.parsed_anchor_kinds
    want_cmd_anchor = turn.need_anchors and AnchorKind.COMMAND_HEAD.value in turn.parsed_anchor_kinds
    want_subcmd_anchor = turn.need_anchors and AnchorKind.SUBCOMMAND_HEAD.value in turn.parsed_anchor_kinds

    cmd_idx: int | None = None
    sub_idx: int | None = None
    if (want_cmd_anchor or want_subcmd_anchor) and turn.payload_token_ids and tool_hdr == "bash":
        loci = scan_tml_bash_command_loci(turn.eng._raw_token_bytes(t) for t in turn.payload_token_ids)
        if want_cmd_anchor and loci.command_head is not None:
            cmd_idx = int(loci.command_head.token_index)
        if want_subcmd_anchor and loci.subcommand_head is not None:
            sub_idx = int(loci.subcommand_head.token_index)

    need_mode_for_cmd = cmd_idx == 0
    _, anc_mode = yield from turn._forward_chunk_on_slot(
        turn.resolved_orient_bank,
        mode_tids,
        want_anchor=(want_hinge_anchor or need_mode_for_cmd),
    )
    if want_hinge_anchor and anc_mode is not None:
        turn.captured_anchors_by_kind[AnchorKind.CODE_FENCE_HINGE.value] = anc_mode
    if need_mode_for_cmd and anc_mode is not None:
        turn.captured_anchors_by_kind[AnchorKind.COMMAND_HEAD.value] = _bind_anc(anc_mode, turn.payload_token_ids[0])

    turn.resolved_payload_bank = turn.eff_sb.resolve_bank_key(turn.chosen_branch.payload_bank)
    turn.hud_token_ids = []
    turn.injected_hud = None
    if turn.payload_token_ids:
        cursor_targets: dict[int, list[tuple[str, int]]] = {}
        if cmd_idx is not None and cmd_idx >= 1:
            cursor_targets.setdefault(cmd_idx - 1, []).append(
                (AnchorKind.COMMAND_HEAD.value, int(turn.payload_token_ids[cmd_idx]))
            )
        if sub_idx is not None and sub_idx >= 1:
            cursor_targets.setdefault(sub_idx - 1, []).append(
                (AnchorKind.SUBCOMMAND_HEAD.value, int(turn.payload_token_ids[sub_idx]))
            )
        cur_start = 0
        for cursor_pos in sorted(cursor_targets):
            chunk = turn.payload_token_ids[cur_start : cursor_pos + 1]
            _, anc_cur = yield from turn._forward_chunk_on_slot(
                turn.resolved_payload_bank,
                chunk,
                want_anchor=True,
            )
            if anc_cur is not None:
                for kind_key, emitted_tid in cursor_targets[cursor_pos]:
                    turn.captured_anchors_by_kind[kind_key] = _bind_anc(anc_cur, emitted_tid)
            cur_start = cursor_pos + 1
        if cur_start < len(turn.payload_token_ids):
            yield from turn._forward_chunk_on_slot(
                turn.resolved_payload_bank,
                turn.payload_token_ids[cur_start:],
                want_anchor=False,
            )
    yield from turn._forward_chunk_on_slot(
        BASE_BANK,
        [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
        want_anchor=False,
    )

    turn.tml_post_think_blocks = [
        TmlPostThinkBlockRecord(
            mode_token_ids=mode_tids,
            mode_text=mode_text,
            body_token_ids=list(turn.payload_token_ids),
            body_text=turn._guided_raw_payload,
            closed_with_end_msg=True,
            resolved_payload_bank=turn.resolved_payload_bank,
        )
    ]
    turn.tml_close_tokens_forwarded = True
    turn.raw_payload = turn._guided_raw_payload
    turn.closed_with_end_msg = True
    turn.payload_truncated = False
