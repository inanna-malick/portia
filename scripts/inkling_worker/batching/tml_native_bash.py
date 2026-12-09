"""First-party `tml_v0` single-tool `bash` wire decoding (`ExoWireProfile::TmlNativeBash`).

Implements unconstrained natural-BPE `<|content_thinking|>` continuation, post-thinking `tml_v0`
assistant envelope decoding (`[200001, 33131 ('bash'), 200049, ...json..., 200010, 200006]` and
non-terminating `[200001, 200004, ...text..., 200010, 200006]` blocks), `GuidedReplay` teacher
forcing, `33131` vs `200_004` Coda-Lens handoff contrast, and batched `GenerateDeflatedSiblings`
support on stock checkpoints without `200_039..200_056` `Exo` ISA opcode patches.
"""
from __future__ import annotations

from collections import deque
from copy import copy as _shallow_copy
from dataclasses import dataclass
from typing import Any

import torch

from worker_common.banks import AnchorKind, BASE_BANK
from worker_common.tml_bash_loci import TmlBashCommandAnchorScanner
from worker_common.utf8_stream import IncrementalUtf8Decoder
from .tml_native_tools import (
    apply_wrapup_verify_spring,
    compute_tml_native_tools_coda_margin_and_map,
    decode_tml_native_bash_guided_replay,
    is_tml_native_tools_profile,
    is_tml_native_v0_profile,
    resolve_active_wrapup_verify_tension,
    resolve_tml_native_tools_branch,
    resolve_tml_native_tools_turn_branch_and_payload,
)

TOK_H200K_BASH_NAME: int = 33_131
TML_NATIVE_BASH_MAX_BLOCKS: int = 8


def is_tml_native_bash_profile(raw: Any) -> bool:
    """Return `True` when `raw` selects `ExoWireProfile::TmlNativeBash`."""
    norm = str(raw or "").strip().lower()
    return norm in ("tmlnativebash", "tml_native_bash", "tml-native-bash")


def resolve_profile_min_p(
    sampling: dict[str, Any],
    req: dict[str, Any],
    *,
    is_tml_native_bash: bool,
    default_exo_min_p: float,
) -> float | None:
    """Resolve `min_p`, defaulting `TmlNativeBash` to `0.0` (`generation_config.json`) when unset."""
    if "min_p" in sampling:
        raw = sampling["min_p"]
        return float(raw) if raw is not None else None
    if "min_p" in req:
        raw = req["min_p"]
        return float(raw) if raw is not None else None
    return 0.0 if is_tml_native_bash else float(default_exo_min_p)


def resolve_bash_header_token_ids(engine: Any) -> list[int]:
    """Encode `'bash'` in the active checkpoint's natural BPE (`[33131]` on `H200k`)."""
    ids = [int(t) for t in engine.plain_codec.encode_plain("bash")]
    if ids:
        return ids
    limit = int(getattr(engine, "natural_vocab_limit", TOK_H200K_BASH_NAME + 1))
    return [TOK_H200K_BASH_NAME if TOK_H200K_BASH_NAME < limit else 0]


def compute_tml_native_bash_coda_margin_and_map(
    logits_1d: torch.Tensor | None,
    *,
    engine: Any,
    tok_content_text: int,
) -> tuple[float | None, dict[str, float]]:
    """Measure `CodaAndAction` contrast at `200_001 -> {bash ('33131') vs '<|content_text|>' ('200004')}`.

    Stores valid `ExoChannel` keys (`{"bash": logit_bash, "respond": logit_200004}`) so Rust
    `BTreeMap<ExoChannel, f32>` deserializes `opcode_logits_13` losslessly.
    """
    if logits_1d is None:
        return None, {}
    v_len = int(logits_1d.shape[-1])
    bash_tid = resolve_bash_header_token_ids(engine)[0]
    if not (0 <= bash_tid < v_len and 0 <= int(tok_content_text) < v_len):
        return None, {}
    det = logits_1d.detach().float()
    logit_bash = float(det[bash_tid].cpu().item())
    logit_text = float(det[int(tok_content_text)].cpu().item())
    return float(logit_bash - logit_text), {"bash": logit_bash, "respond": logit_text}


def _sample_plain_or_preserved_tokens(
    engine: Any,
    logits_1d: torch.Tensor,
    *,
    allow_plain: bool,
    preserved_token_ids: tuple[int, ...],
    temperature: float,
    min_p: float | None,
    generator: torch.Generator | None,
    empty_error: str,
) -> int:
    v_len = min(int(logits_1d.shape[-1]), int(engine.unpadded_vocab_size))
    work = logits_1d[:v_len].detach().float().clone()
    saved: list[tuple[int, float]] = []
    for tid in preserved_token_ids:
        t_i = int(tid)
        if 0 <= t_i < v_len:
            saved.append((t_i, float(work[t_i].item())))
    if allow_plain:
        limit = min(int(engine.natural_vocab_limit), v_len)
        if limit < v_len:
            work[limit:] = float("-inf")
        special_plain = getattr(engine.plain_codec, "_special_ids", ())
        for sp_id in special_plain:
            s_i = int(sp_id)
            if 0 <= s_i < limit:
                work[s_i] = float("-inf")
    else:
        work.fill_(float("-inf"))
    for t_i, val in saved:
        work[t_i] = val
    return int(
        engine._sample_from_logits(
            work,
            temperature=temperature,
            min_p=min_p,
            generator=generator,
            empty_error=empty_error,
        )
    )


@dataclass(slots=True)
class TmlPostThinkBlockRecord:
    mode_token_ids: list[int]
    mode_text: str
    body_token_ids: list[int]
    body_text: str
    closed_with_end_msg: bool
    resolved_payload_bank: str | None = None


def build_tml_native_bash_span_records(
    *,
    open_thinking_envelope: bool,
    thinking_budget_forced: bool,
    resolved_role_bank: str,
    resolved_orient_bank: str,
    resolved_payload_bank: str,
    orient_token_ids: list[int],
    orient_thinking_md: str,
    blocks: list[TmlPostThinkBlockRecord],
    tok_message_model: int,
    tok_content_thinking: int,
    tok_end_message: int,
    tok_model_end_sampling: int,
) -> list[dict[str, Any]]:
    """Construct `PenSpanRecord` dicts for `TmlNativeBash` matching physical KV bank history 1:1."""
    spans: list[dict[str, Any]] = []

    def _push(
        phase: str,
        pen: str,
        prod_bank: str | None,
        cons_bank: str,
        text: str,
        tids: list[int],
    ) -> None:
        spans.append(
            {
                "step_index": len(spans),
                "thinking_budget_forced": phase == "PostThinkingPrefill" and thinking_budget_forced,
                "phase": phase,
                "pen": pen,
                "producer_bank": prod_bank,
                "consumer_bank": cons_bank,
                "text": text,
                "token_ids": list(tids),
            }
        )

    if open_thinking_envelope:
        _push(
            "TurnOpenPrefill",
            "HarnessPen",
            None,
            resolved_role_bank,
            "<|message_model|><|content_thinking|>",
            [tok_message_model, tok_content_thinking],
        )
        if orient_token_ids:
            _push(
                "ThinkingBody",
                "PayloadPen",
                resolved_role_bank,
                resolved_role_bank,
                orient_thinking_md,
                orient_token_ids,
            )
        _push(
            "PostThinkingPrefill",
            "HarnessPen",
            None,
            resolved_orient_bank,
            "<|end_message|><|message_model|>",
            [tok_end_message, tok_message_model],
        )
    else:
        _push(
            "TurnOpenPrefill",
            "HarnessPen",
            None,
            resolved_orient_bank,
            "<|message_model|>",
            [tok_message_model],
        )

    for b_idx, blk in enumerate(blocks):
        is_last = b_idx + 1 == len(blocks)
        blk_bank = blk.resolved_payload_bank or resolved_payload_bank
        _push(
            "ModeLabel",
            "RouterPen",
            resolved_orient_bank,
            resolved_orient_bank,
            blk.mode_text,
            blk.mode_token_ids,
        )
        if blk.closed_with_end_msg:
            if blk.body_token_ids:
                _push(
                    "PayloadBody",
                    "PayloadPen",
                    blk_bank,
                    blk_bank,
                    blk.body_text,
                    blk.body_token_ids,
                )
            _push(
                "PayloadBody",
                "PayloadPen",
                blk_bank,
                BASE_BANK,
                "<|end_message|>",
                [tok_end_message],
            )
            if is_last:
                _push(
                    "TurnComplete",
                    "HarnessPen",
                    None,
                    BASE_BANK,
                    "<|content_model_end_sampling|>",
                    [tok_model_end_sampling],
                )
        else:
            if blk.body_token_ids:
                _push(
                    "PayloadBody",
                    "PayloadPen",
                    blk_bank,
                    blk_bank,
                    blk.body_text,
                    blk.body_token_ids,
                )
            _push(
                "TurnComplete",
                "HarnessPen",
                None,
                BASE_BANK,
                "<|end_message|><|content_model_end_sampling|>",
                [tok_end_message, tok_model_end_sampling],
            )

    return spans


def _bind_emitted_anchor(cursor_anchor: Any, emitted_tid: int) -> Any:
    bound = _shallow_copy(cursor_anchor)
    bound.emitted_token_id = int(emitted_tid)
    return bound


def decode_tml_native_bash_turn(turn: Any):
    """Coroutine decoding post-thinking `tml_v0` assistant blocks for `_OptionCTurn`."""
    from ..engine import (
        TOK_CONTENT_TEXT,
        TOK_END_MESSAGE,
        TOK_INVOKE_TOOL_JSON,
        TOK_MESSAGE_MODEL,
        TOK_MODEL_END_SAMPLING,
    )
    from .step_batcher.batch_loop import BatchStepCursor

    turn.resolved_payload_bank = turn.eff_sb.resolve_bank_key(turn.chosen_branch.payload_bank)
    turn.hud_token_ids = []
    turn.injected_hud = None
    want_hinge_anchor = turn.need_anchors and AnchorKind.CODE_FENCE_HINGE.value in turn.parsed_anchor_kinds
    want_cmd_anchor = turn.need_anchors and AnchorKind.COMMAND_HEAD.value in turn.parsed_anchor_kinds
    want_subcmd_anchor = turn.need_anchors and AnchorKind.SUBCOMMAND_HEAD.value in turn.parsed_anchor_kinds
    recorded_hinge = False
    recorded_handoff_tid = False
    scanned_first_bash_call = False

    is_tools = bool(getattr(turn, "is_tml_native_tools", False))
    wrapup_tension = resolve_active_wrapup_verify_tension(
        turn.eng,
        getattr(turn, "req", None),
        turn.slot.session_token_ids[: turn.seq_len_before],
        is_tools=is_tools,
    )
    max_budget = (
        max(max(1, int(b.max_payload_tokens)) for b in turn.branches)
        if is_tools
        else max(1, int(turn.chosen_branch.max_payload_tokens))
    )
    plain_used = 0
    blocks: list[TmlPostThinkBlockRecord] = []
    payload_truncated = False

    cur_mode_tids: list[int] = []
    while True:
        block_idx = len(blocks)
        prefix_str = "<|message_model|>" if block_idx > 0 else ""
        hdr_utf8 = IncrementalUtf8Decoder()
        hdr_pieces: list[str] = []
        hdr_plain_count = 0
        closed_role_opener: int | None = None
        opener_close_anchor: Any = None
        hdr_budget_cap = max_budget if not is_tools else (plain_used + max_budget)

        while plain_used < hdr_budget_cap:
            allowed_openers = (
                (TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON)
                if hdr_plain_count == 0
                else (TOK_INVOKE_TOOL_JSON,)
            )
            opener_logits = (
                apply_wrapup_verify_spring(
                    turn.slot.last_logits, tension=wrapup_tension, tok_content_text=TOK_CONTENT_TEXT
                )
                if (wrapup_tension > 0.0 and block_idx == 0 and hdr_plain_count == 0)
                else turn.slot.last_logits
            )
            tid = _sample_plain_or_preserved_tokens(
                turn.eng,
                opener_logits,
                allow_plain=True,
                preserved_token_ids=allowed_openers,
                temperature=turn.temperature,
                min_p=turn.min_p,
                generator=turn.generator,
                empty_error="No legal ModeLabel tokens remain under TmlNativeBash",
            )
            if not recorded_handoff_tid:
                recorded_handoff_tid = True
                if AnchorKind.COT_END_HANDOFF.value in turn.captured_anchors_by_kind:
                    turn.captured_anchors_by_kind[AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(tid)
            cur_mode_tids.append(tid)
            is_opener_close = tid in (TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON)
            if not is_opener_close:
                plain_used += 1
                hdr_plain_count += 1
                hdr_pieces.append(hdr_utf8.push_token_bytes(turn.eng._raw_token_bytes(tid), final=False))
            want_hinge_now = want_hinge_anchor and is_opener_close and not recorded_hinge
            want_cmd_seed_now = (
                (want_cmd_anchor or want_subcmd_anchor)
                and tid == TOK_INVOKE_TOOL_JSON
                and not scanned_first_bash_call
            )
            want_anc_now = want_hinge_now or want_cmd_seed_now
            step_res = yield BatchStepCursor(
                slot=turn.slot,
                token_id=tid,
                resolved_bank=turn.resolved_orient_bank,
                record_token=True,
                sidecar_bank=turn.eff_sb,
                clause_token_spans=turn.clause_spans,
                clause_mass_acc=turn.clause_mass_acc,
                anchor_site_steps=turn.anchor_site_steps if want_anc_now else None,
                anchor_named_spans=turn.anchor_named_spans if want_anc_now else None,
            )
            if want_anc_now:
                packed = turn._pack_step_anchor(step_res)
                if want_hinge_now:
                    recorded_hinge = True
                    if packed is not None:
                        turn.captured_anchors_by_kind[AnchorKind.CODE_FENCE_HINGE.value] = packed
                if want_cmd_seed_now:
                    opener_close_anchor = packed
            if is_opener_close:
                closed_role_opener = tid
                break

        if closed_role_opener is None:
            # Budget expired while still in RoleOpened: seal ModeLabel with `200_049` and close turn.
            hdr_pieces.append(hdr_utf8.push_token_bytes(b"", final=True))
            hdr_str = "".join(hdr_pieces)
            trunc_bank = (
                turn.eff_sb.resolve_bank_key(
                    resolve_tml_native_tools_branch(turn.branches, is_plain_text=False, hdr_name=hdr_str).payload_bank
                )
                if is_tools
                else turn.resolved_payload_bank
            )
            cur_mode_tids.append(TOK_INVOKE_TOOL_JSON)
            yield BatchStepCursor(
                slot=turn.slot,
                token_id=TOK_INVOKE_TOOL_JSON,
                resolved_bank=turn.resolved_orient_bank,
                record_token=True,
                sidecar_bank=turn.eff_sb,
                clause_token_spans=turn.clause_spans,
                clause_mass_acc=turn.clause_mass_acc,
            )
            yield from turn._forward_chunk_on_slot(
                BASE_BANK,
                [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
                want_anchor=False,
            )
            blocks.append(
                TmlPostThinkBlockRecord(
                    mode_token_ids=list(cur_mode_tids),
                    mode_text=f"{prefix_str}{hdr_str}<|content_invoke_tool_json|>",
                    body_token_ids=[],
                    body_text="",
                    closed_with_end_msg=False,
                    resolved_payload_bank=trunc_bank,
                )
            )
            payload_truncated = True
            break

        hdr_pieces.append(hdr_utf8.push_token_bytes(b"", final=True))
        hdr_name = "".join(hdr_pieces)
        blk_branch = (
            resolve_tml_native_tools_branch(
                turn.branches, is_plain_text=(closed_role_opener == TOK_CONTENT_TEXT), hdr_name=hdr_name
            )
            if is_tools
            else turn.chosen_branch
        )
        blk_payload_bank = (
            turn.eff_sb.resolve_bank_key(blk_branch.payload_bank) if is_tools else turn.resolved_payload_bank
        )
        blk_rem_budget = (
            max(0, max(1, int(blk_branch.max_payload_tokens)) - hdr_plain_count)
            if is_tools
            else max(0, max_budget - plain_used)
        )
        if closed_role_opener == TOK_CONTENT_TEXT:
            mode_text = f"{prefix_str}<|content_text|>"
            cmd_scanner: TmlBashCommandAnchorScanner | None = None
        else:
            mode_text = f"{prefix_str}{hdr_name}<|content_invoke_tool_json|>"
            if (want_cmd_anchor or want_subcmd_anchor) and not scanned_first_bash_call and hdr_name == "bash":
                scanned_first_bash_call = True
                cmd_scanner = TmlBashCommandAnchorScanner()
            else:
                cmd_scanner = None

        last_cursor_anchor = opener_close_anchor
        body_tids: list[int] = []
        body_utf8 = IncrementalUtf8Decoder()
        body_pieces: list[str] = []
        saw_end_msg = False
        body_used = 0

        while body_used < blk_rem_budget:
            p_tid = _sample_plain_or_preserved_tokens(
                turn.eng,
                turn.slot.last_logits,
                allow_plain=True,
                preserved_token_ids=(TOK_END_MESSAGE,),
                temperature=turn.temperature,
                min_p=turn.min_p,
                generator=turn.generator,
                empty_error="No legal PayloadBody tokens remain under TmlNativeBash",
            )
            if p_tid == TOK_END_MESSAGE:
                saw_end_msg = True
                break
            plain_used += 1
            body_used += 1
            body_tids.append(p_tid)
            raw_tok_bytes = turn.eng._raw_token_bytes(p_tid)
            body_pieces.append(body_utf8.push_token_bytes(raw_tok_bytes, final=False))
            want_body_anc = False
            if cmd_scanner is not None:
                hit_cmd, hit_sub = cmd_scanner.push_token_bytes(raw_tok_bytes)
                if (
                    hit_cmd
                    and want_cmd_anchor
                    and AnchorKind.COMMAND_HEAD.value not in turn.captured_anchors_by_kind
                    and last_cursor_anchor is not None
                ):
                    turn.captured_anchors_by_kind[AnchorKind.COMMAND_HEAD.value] = _bind_emitted_anchor(
                        last_cursor_anchor, p_tid
                    )
                if (
                    hit_sub
                    and want_subcmd_anchor
                    and AnchorKind.SUBCOMMAND_HEAD.value not in turn.captured_anchors_by_kind
                    and last_cursor_anchor is not None
                ):
                    turn.captured_anchors_by_kind[AnchorKind.SUBCOMMAND_HEAD.value] = _bind_emitted_anchor(
                        last_cursor_anchor, p_tid
                    )
                want_body_anc = cmd_scanner.wants_live_cursor_capture(want_cmd_anchor, want_subcmd_anchor)
            body_res = yield BatchStepCursor(
                slot=turn.slot,
                token_id=p_tid,
                resolved_bank=blk_payload_bank,
                record_token=True,
                sidecar_bank=turn.eff_sb,
                clause_token_spans=turn.clause_spans,
                clause_mass_acc=turn.clause_mass_acc,
                anchor_site_steps=turn.anchor_site_steps if want_body_anc else None,
                anchor_named_spans=turn.anchor_named_spans if want_body_anc else None,
            )
            if want_body_anc and (packed_body := turn._pack_step_anchor(body_res)) is not None:
                last_cursor_anchor = packed_body

        if not saw_end_msg and body_used >= blk_rem_budget:
            body_pieces.append(body_utf8.push_token_bytes(b"", final=True))
            yield from turn._forward_chunk_on_slot(
                BASE_BANK,
                [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
                want_anchor=False,
            )
            blocks.append(
                TmlPostThinkBlockRecord(
                    mode_token_ids=list(cur_mode_tids),
                    mode_text=mode_text,
                    body_token_ids=body_tids,
                    body_text="".join(body_pieces),
                    closed_with_end_msg=False,
                    resolved_payload_bank=blk_payload_bank,
                )
            )
            payload_truncated = True
            break

        body_pieces.append(body_utf8.push_token_bytes(b"", final=True))
        blocks.append(
            TmlPostThinkBlockRecord(
                mode_token_ids=list(cur_mode_tids),
                mode_text=mode_text,
                body_token_ids=body_tids,
                body_text="".join(body_pieces),
                closed_with_end_msg=True,
                resolved_payload_bank=blk_payload_bank,
            )
        )
        # Forward closing `<|end_message|>` on `BASE_BANK` before sampling at `Boundary`:
        yield BatchStepCursor(
            slot=turn.slot,
            token_id=TOK_END_MESSAGE,
            resolved_bank=BASE_BANK,
            record_token=True,
            sidecar_bank=turn.eff_sb,
            clause_token_spans=turn.clause_spans,
            clause_mass_acc=turn.clause_mass_acc,
        )

        b_tid = _sample_plain_or_preserved_tokens(
            turn.eng,
            turn.slot.last_logits,
            allow_plain=False,
            preserved_token_ids=(TOK_MODEL_END_SAMPLING, TOK_MESSAGE_MODEL),
            temperature=turn.temperature,
            min_p=turn.min_p,
            generator=turn.generator,
            empty_error="No legal boundary seal tokens remain under TmlNativeBash",
        )
        if b_tid == TOK_MODEL_END_SAMPLING:
            yield BatchStepCursor(
                slot=turn.slot,
                token_id=TOK_MODEL_END_SAMPLING,
                resolved_bank=BASE_BANK,
                record_token=True,
                sidecar_bank=turn.eff_sb,
                clause_token_spans=turn.clause_spans,
                clause_mass_acc=turn.clause_mass_acc,
            )
            break

        if (not is_tools and plain_used >= max_budget) or len(blocks) >= TML_NATIVE_BASH_MAX_BLOCKS:
            yield BatchStepCursor(
                slot=turn.slot,
                token_id=TOK_MODEL_END_SAMPLING,
                resolved_bank=BASE_BANK,
                record_token=True,
                sidecar_bank=turn.eff_sb,
                clause_token_spans=turn.clause_spans,
                clause_mass_acc=turn.clause_mass_acc,
            )
            payload_truncated = True
            break

        # Open subsequent assistant block (`<|message_model|>`) on `resolved_orient_bank`:
        cur_mode_tids = [TOK_MESSAGE_MODEL]
        yield BatchStepCursor(
            slot=turn.slot,
            token_id=TOK_MESSAGE_MODEL,
            resolved_bank=turn.resolved_orient_bank,
            record_token=True,
            sidecar_bank=turn.eff_sb,
            clause_token_spans=turn.clause_spans,
            clause_mass_acc=turn.clause_mass_acc,
        )

    turn.tml_post_think_blocks = blocks
    turn.tml_close_tokens_forwarded = True
    turn.payload_token_ids = [t for blk in blocks for t in blk.body_token_ids]
    if is_tools and blocks:
        turn.chosen_branch, turn.raw_payload = resolve_tml_native_tools_turn_branch_and_payload(
            turn.branches, blocks, TOK_INVOKE_TOOL_JSON
        )
        turn.resolved_payload_bank = turn.eff_sb.resolve_bank_key(turn.chosen_branch.payload_bank)
    else:
        turn.raw_payload = blocks[0].body_text if len(blocks) == 1 else "\n".join(b.body_text for b in blocks)
    turn.closed_with_end_msg = not payload_truncated
    turn.payload_truncated = payload_truncated


def decode_tml_native_bash_siblings(turn: Any) -> None:
    """Batched `[B <= K, 1, D]` post-thinking `tml_v0` decoding for `GenerateDeflatedSiblings`."""
    from ..engine import (
        TOK_CONTENT_TEXT,
        TOK_END_MESSAGE,
        TOK_INVOKE_TOOL_JSON,
        TOK_MESSAGE_MODEL,
        TOK_MODEL_END_SAMPLING,
    )

    k_sibs = turn.k_siblings
    for k in range(k_sibs):
        turn.handoff_logits_per_sib[k] = turn.cur_logits[k].detach().clone()
    turn.tentative_branches = [turn.branches[0] for _ in range(k_sibs)]
    turn.chosen_branches = [turn.branches[0] for _ in range(k_sibs)]
    turn.executed_plan_gears = [None for _ in range(k_sibs)]
    turn.plan_hdr_tokens_per_sib = [[] for _ in range(k_sibs)]
    turn.plan_body_tokens_per_sib = [[] for _ in range(k_sibs)]
    turn.plan_section_md_per_sib = [None for _ in range(k_sibs)]
    turn.resolved_plan_bank_per_sib = [BASE_BANK for _ in range(k_sibs)]
    turn.resolved_payload_banks = [
        turn.eff_sb.resolve_bank_key(turn.chosen_branches[k].payload_bank) for k in range(k_sibs)
    ]
    turn.hud_tokens_per_sib = [[] for _ in range(k_sibs)]
    turn.injected_hud_per_sib = [None for _ in range(k_sibs)]

    is_tools = bool(getattr(turn, "is_tml_native_tools", False))
    sib_wrapup_tension = resolve_active_wrapup_verify_tension(
        turn.eng,
        turn,
        turn.slot.session_token_ids[: turn.shared_prefix_seq_len],
        is_tools=is_tools,
    )
    init_max_b = max(max(1, int(b.max_payload_tokens)) for b in turn.branches)
    phase: list[str] = ["role_opened" for _ in range(k_sibs)]
    blocks_per_sib: list[list[TmlPostThinkBlockRecord]] = [[] for _ in range(k_sibs)]
    cur_mode_tids: list[list[int]] = [[] for _ in range(k_sibs)]
    cur_mode_text: list[str] = ["" for _ in range(k_sibs)]
    hdr_plain_count: list[int] = [0 for _ in range(k_sibs)]
    hdr_utf8s: list[IncrementalUtf8Decoder] = [IncrementalUtf8Decoder() for _ in range(k_sibs)]
    hdr_pieces: list[list[str]] = [[] for _ in range(k_sibs)]
    body_tids: list[list[int]] = [[] for _ in range(k_sibs)]
    body_utf8s: list[IncrementalUtf8Decoder] = [IncrementalUtf8Decoder() for _ in range(k_sibs)]
    body_pieces: list[list[str]] = [[] for _ in range(k_sibs)]
    plain_used: list[int] = [0 for _ in range(k_sibs)]
    max_budgets: list[int] = [
        init_max_b if is_tools else max(1, int(turn.chosen_branches[k].max_payload_tokens)) for k in range(k_sibs)
    ]
    truncated: list[bool] = [False for _ in range(k_sibs)]
    recorded_handoff: list[bool] = [False for _ in range(k_sibs)]
    recorded_hinge: list[bool] = [False for _ in range(k_sibs)]
    want_cmd_sib = turn.need_anchors and AnchorKind.COMMAND_HEAD.value in turn.parsed_anchor_kinds
    want_subcmd_sib = turn.need_anchors and AnchorKind.SUBCOMMAND_HEAD.value in turn.parsed_anchor_kinds
    scanned_bash_sib: list[bool] = [False for _ in range(k_sibs)]
    cmd_scanners: list[TmlBashCommandAnchorScanner | None] = [None for _ in range(k_sibs)]
    last_cursor_anc_sib: list[Any] = [None for _ in range(k_sibs)]
    pending_queue: list[deque[tuple[int, str, bool]]] = [deque() for _ in range(k_sibs)]

    while True:
        active = [k for k in range(k_sibs) if phase[k] != "done" or bool(pending_queue[k])]
        if not active:
            break

        step_sibs: list[int] = []
        step_tids: list[int] = []
        step_banks: list[str] = []
        step_anc: list[bool] = []
        step_anc_roles: list[str] = []

        for k in active:
            if pending_queue[k]:
                q_tid, q_bank, q_anc = pending_queue[k].popleft()
                step_sibs.append(k)
                step_tids.append(q_tid)
                step_banks.append(q_bank)
                step_anc.append(q_anc)
                step_anc_roles.append("")
                if not pending_queue[k] and phase[k] == "closing":
                    phase[k] = "done"
                continue

            if phase[k] == "role_opened":
                prefix_str = "<|message_model|>" if len(blocks_per_sib[k]) > 0 else ""
                if plain_used[k] >= max_budgets[k]:
                    hdr_pieces[k].append(hdr_utf8s[k].push_token_bytes(b"", final=True))
                    hdr_str_k = "".join(hdr_pieces[k])
                    if is_tools:
                        br_t = resolve_tml_native_tools_branch(turn.branches, is_plain_text=False, hdr_name=hdr_str_k)
                        turn.resolved_payload_banks[k] = turn.eff_sb.resolve_bank_key(br_t.payload_bank)
                    cur_mode_tids[k].append(TOK_INVOKE_TOOL_JSON)
                    blocks_per_sib[k].append(
                        TmlPostThinkBlockRecord(
                            mode_token_ids=list(cur_mode_tids[k]),
                            mode_text=f"{prefix_str}{hdr_str_k}<|content_invoke_tool_json|>",
                            body_token_ids=[],
                            body_text="",
                            closed_with_end_msg=False,
                            resolved_payload_bank=turn.resolved_payload_banks[k],
                        )
                    )
                    truncated[k] = True
                    phase[k] = "closing"
                    step_sibs.append(k)
                    step_tids.append(TOK_INVOKE_TOOL_JSON)
                    step_banks.append(turn.resolved_orient_bank)
                    step_anc.append(False)
                    step_anc_roles.append("")
                    pending_queue[k].append((TOK_END_MESSAGE, BASE_BANK, False))
                    pending_queue[k].append((TOK_MODEL_END_SAMPLING, BASE_BANK, False))
                    continue

                allowed_openers = (
                    (TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON)
                    if hdr_plain_count[k] == 0
                    else (TOK_INVOKE_TOOL_JSON,)
                )
                sib_opener_logits = (
                    apply_wrapup_verify_spring(
                        turn.cur_logits[k], tension=sib_wrapup_tension, tok_content_text=TOK_CONTENT_TEXT
                    )
                    if (sib_wrapup_tension > 0.0 and len(blocks_per_sib[k]) == 0 and hdr_plain_count[k] == 0)
                    else turn.cur_logits[k]
                )
                tid = _sample_plain_or_preserved_tokens(
                    turn.eng,
                    sib_opener_logits,
                    allow_plain=True,
                    preserved_token_ids=allowed_openers,
                    temperature=turn.temperature,
                    min_p=turn.min_p,
                    generator=turn.generators[k],
                    empty_error=f"No legal ModeLabel tokens remain on sibling {k}",
                )
                if not recorded_handoff[k]:
                    recorded_handoff[k] = True
                    if AnchorKind.COT_END_HANDOFF.value in turn.captured_anchors_per_sib[k]:
                        turn.captured_anchors_per_sib[k][AnchorKind.COT_END_HANDOFF.value].emitted_token_id = int(tid)
                cur_mode_tids[k].append(tid)
                is_close = tid in (TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON)
                want_hinge_k = turn.want_hinge_anchor and is_close and not recorded_hinge[k]
                want_seed_k = False
                if not is_close:
                    plain_used[k] += 1
                    hdr_plain_count[k] += 1
                    hdr_pieces[k].append(hdr_utf8s[k].push_token_bytes(turn.eng._raw_token_bytes(tid), final=False))
                else:
                    hdr_pieces[k].append(hdr_utf8s[k].push_token_bytes(b"", final=True))
                    hdr_name_k = "".join(hdr_pieces[k])
                    if is_tools:
                        br_k = resolve_tml_native_tools_branch(
                            turn.branches, is_plain_text=(tid == TOK_CONTENT_TEXT), hdr_name=hdr_name_k
                        )
                        turn.resolved_payload_banks[k] = turn.eff_sb.resolve_bank_key(br_k.payload_bank)
                        max_budgets[k] = max(1, int(br_k.max_payload_tokens))
                        plain_used[k] = hdr_plain_count[k]
                    cur_mode_text[k] = (
                        f"{prefix_str}<|content_text|>"
                        if tid == TOK_CONTENT_TEXT
                        else f"{prefix_str}{hdr_name_k}<|content_invoke_tool_json|>"
                    )
                    if (
                        tid == TOK_INVOKE_TOOL_JSON
                        and (want_cmd_sib or want_subcmd_sib)
                        and not scanned_bash_sib[k]
                        and hdr_name_k == "bash"
                    ):
                        scanned_bash_sib[k] = True
                        cmd_scanners[k] = TmlBashCommandAnchorScanner()
                        want_seed_k = True
                    else:
                        cmd_scanners[k] = None
                    last_cursor_anc_sib[k] = None
                    body_tids[k] = []
                    body_utf8s[k] = IncrementalUtf8Decoder()
                    body_pieces[k] = []
                    phase[k] = "inside_content"
                if want_hinge_k:
                    recorded_hinge[k] = True
                want_anc_k = want_hinge_k or want_seed_k
                role_k = "both_hinge_and_cursor" if (want_hinge_k and want_seed_k) else ("hinge" if want_hinge_k else ("cursor" if want_seed_k else ""))
                step_sibs.append(k)
                step_tids.append(tid)
                step_banks.append(turn.resolved_orient_bank)
                step_anc.append(want_anc_k)
                step_anc_roles.append(role_k)

            elif phase[k] == "inside_content":
                if plain_used[k] >= max_budgets[k]:
                    body_pieces[k].append(body_utf8s[k].push_token_bytes(b"", final=True))
                    blocks_per_sib[k].append(
                        TmlPostThinkBlockRecord(
                            mode_token_ids=list(cur_mode_tids[k]),
                            mode_text=cur_mode_text[k],
                            body_token_ids=list(body_tids[k]),
                            body_text="".join(body_pieces[k]),
                            closed_with_end_msg=False,
                            resolved_payload_bank=turn.resolved_payload_banks[k],
                        )
                    )
                    truncated[k] = True
                    phase[k] = "closing"
                    step_sibs.append(k)
                    step_tids.append(TOK_END_MESSAGE)
                    step_banks.append(BASE_BANK)
                    step_anc.append(False)
                    step_anc_roles.append("")
                    pending_queue[k].append((TOK_MODEL_END_SAMPLING, BASE_BANK, False))
                    continue

                p_tid = _sample_plain_or_preserved_tokens(
                    turn.eng,
                    turn.cur_logits[k],
                    allow_plain=True,
                    preserved_token_ids=(TOK_END_MESSAGE,),
                    temperature=turn.temperature,
                    min_p=turn.min_p,
                    generator=turn.generators[k],
                    empty_error=f"No legal PayloadBody tokens remain on sibling {k}",
                )
                if p_tid == TOK_END_MESSAGE:
                    body_pieces[k].append(body_utf8s[k].push_token_bytes(b"", final=True))
                    blocks_per_sib[k].append(
                        TmlPostThinkBlockRecord(
                            mode_token_ids=list(cur_mode_tids[k]),
                            mode_text=cur_mode_text[k],
                            body_token_ids=list(body_tids[k]),
                            body_text="".join(body_pieces[k]),
                            closed_with_end_msg=True,
                            resolved_payload_bank=turn.resolved_payload_banks[k],
                        )
                    )
                    cmd_scanners[k] = None
                    phase[k] = "boundary"
                    step_sibs.append(k)
                    step_tids.append(TOK_END_MESSAGE)
                    step_banks.append(BASE_BANK)
                    step_anc.append(False)
                    step_anc_roles.append("")
                else:
                    plain_used[k] += 1
                    body_tids[k].append(p_tid)
                    raw_b_k = turn.eng._raw_token_bytes(p_tid)
                    body_pieces[k].append(body_utf8s[k].push_token_bytes(raw_b_k, final=False))
                    want_body_k = False
                    sc_k = cmd_scanners[k]
                    if sc_k is not None:
                        hit_c_k, hit_s_k = sc_k.push_token_bytes(raw_b_k)
                        if (
                            hit_c_k
                            and want_cmd_sib
                            and AnchorKind.COMMAND_HEAD.value not in turn.captured_anchors_per_sib[k]
                            and last_cursor_anc_sib[k] is not None
                        ):
                            turn.captured_anchors_per_sib[k][AnchorKind.COMMAND_HEAD.value] = _bind_emitted_anchor(
                                last_cursor_anc_sib[k], p_tid
                            )
                        if (
                            hit_s_k
                            and want_subcmd_sib
                            and AnchorKind.SUBCOMMAND_HEAD.value not in turn.captured_anchors_per_sib[k]
                            and last_cursor_anc_sib[k] is not None
                        ):
                            turn.captured_anchors_per_sib[k][AnchorKind.SUBCOMMAND_HEAD.value] = _bind_emitted_anchor(
                                last_cursor_anc_sib[k], p_tid
                            )
                        want_body_k = sc_k.wants_live_cursor_capture(want_cmd_sib, want_subcmd_sib)
                    step_sibs.append(k)
                    step_tids.append(p_tid)
                    step_banks.append(turn.resolved_payload_banks[k])
                    step_anc.append(want_body_k)
                    step_anc_roles.append("cursor" if want_body_k else "")

            elif phase[k] == "boundary":
                b_tid = _sample_plain_or_preserved_tokens(
                    turn.eng,
                    turn.cur_logits[k],
                    allow_plain=False,
                    preserved_token_ids=(TOK_MODEL_END_SAMPLING, TOK_MESSAGE_MODEL),
                    temperature=turn.temperature,
                    min_p=turn.min_p,
                    generator=turn.generators[k],
                    empty_error=f"No legal boundary seal tokens remain on sibling {k}",
                )
                if b_tid == TOK_MODEL_END_SAMPLING:
                    phase[k] = "done"
                    step_sibs.append(k)
                    step_tids.append(TOK_MODEL_END_SAMPLING)
                    step_banks.append(BASE_BANK)
                    step_anc.append(False)
                    step_anc_roles.append("")
                elif (not is_tools and plain_used[k] >= max_budgets[k]) or len(blocks_per_sib[k]) >= TML_NATIVE_BASH_MAX_BLOCKS:
                    truncated[k] = True
                    phase[k] = "done"
                    step_sibs.append(k)
                    step_tids.append(TOK_MODEL_END_SAMPLING)
                    step_banks.append(BASE_BANK)
                    step_anc.append(False)
                    step_anc_roles.append("")
                else:
                    if is_tools:
                        plain_used[k] = 0
                        max_budgets[k] = init_max_b
                    cur_mode_tids[k] = [TOK_MESSAGE_MODEL]
                    hdr_plain_count[k] = 0
                    hdr_utf8s[k] = IncrementalUtf8Decoder()
                    hdr_pieces[k] = []
                    phase[k] = "role_opened"
                    step_sibs.append(k)
                    step_tids.append(TOK_MESSAGE_MODEL)
                    step_banks.append(turn.resolved_orient_bank)
                    step_anc.append(False)
                    step_anc_roles.append("")

        if not step_sibs:
            break
        _, anc_list = turn._step_radix_1tok(
            step_sibs,
            step_tids,
            step_banks,
            anchor_mask=step_anc,
        )
        for local_i, sib_k in enumerate(step_sibs):
            if step_anc[local_i] and anc_list[local_i] is not None:
                role_i = step_anc_roles[local_i]
                if role_i in ("hinge", "both_hinge_and_cursor"):
                    turn.captured_anchors_per_sib[sib_k][AnchorKind.CODE_FENCE_HINGE.value] = anc_list[local_i]
                if role_i in ("cursor", "both_hinge_and_cursor"):
                    last_cursor_anc_sib[sib_k] = anc_list[local_i]

    turn.tml_post_think_blocks_per_sib = blocks_per_sib
    turn.payload_tokens_per_sib = [[t for blk in blocks_per_sib[k] for t in blk.body_token_ids] for k in range(k_sibs)]
    if is_tools:
        turn.raw_payloads = []
        for k in range(k_sibs):
            ch_b, raw_p = resolve_tml_native_tools_turn_branch_and_payload(
                turn.branches, blocks_per_sib[k], TOK_INVOKE_TOOL_JSON
            )
            turn.chosen_branches[k] = ch_b
            turn.resolved_payload_banks[k] = turn.eff_sb.resolve_bank_key(ch_b.payload_bank)
            turn.raw_payloads.append(raw_p)
    else:
        turn.raw_payloads = [
            blocks_per_sib[k][0].body_text
            if len(blocks_per_sib[k]) == 1
            else "\n".join(b.body_text for b in blocks_per_sib[k])
            for k in range(k_sibs)
        ]
    turn.closed_with_end_msg = [not truncated[k] for k in range(k_sibs)]
    turn.payload_truncated_per_sib = list(truncated)
