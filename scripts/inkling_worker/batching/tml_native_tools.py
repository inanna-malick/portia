"""First-party `tml_v0` 4-tool coding wire helpers (`ExoWireProfile::TmlNativeTools`).

Extends `tml_native_bash` post-thinking `tml_v0` decoding across the 4 native `tml_v0` tools
(`'bash' -> 'bash'`, `'read' -> 'read'`, `'edit' -> 'edit'`, `'grep' -> 'rg'`) plus natural-text
completion (`'<|content_text|>' -> 'respond'`) with `0` `200_039..200_056` `Exo` ISA opcode patches.
"""
from __future__ import annotations

from typing import Any

import torch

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
            from ..engine.edit_hinge import EDIT_PAYLOAD_BANK, EditNewStringHingeTracker

            rem_ids = turn.payload_token_ids[cur_start:]
            if len(rem_ids) == 1 and turn.resolved_payload_bank == EDIT_PAYLOAD_BANK and tool_hdr is not None:
                phys_b = EditNewStringHingeTracker().step_token_bytes(turn.eng._raw_token_bytes(rem_ids[0]))
                yield from turn._forward_chunk_on_slot(phys_b, rem_ids, want_anchor=False)
                if turn.slot.session_token_banks:
                    turn.slot.session_token_banks[-1] = EDIT_PAYLOAD_BANK
            else:
                yield from turn._forward_chunk_on_slot(
                    turn.resolved_payload_bank,
                    rem_ids,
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
