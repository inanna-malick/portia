"""Exo token envelopes, parsed branch specifications and per-slot state."""
from __future__ import annotations

from .. import engine as _pkg

from dataclasses import dataclass
from typing import Any
import dataclasses

from ..batching.slot_leases import SlotPhase
from ..batching.tml_native_bash import (
    TOK_H200K_BASH_NAME,
    is_tml_native_bash_profile,
    is_tml_native_tools_profile,
    is_tml_native_v0_profile,
)
from ..kv_snapshots import TurnBoundarySnapshotStore
from ..sidecar_banks import VisitStepSidecarBank
from worker_common.banks import LoopSiteKey
from worker_common.grammar import PlainVocabCodec
from worker_common.utf8_stream import IncrementalUtf8Decoder


DEFAULT_EXO_MAX_TURN_TOKENS: int = 16_384
DEFAULT_EXO_TEMPERATURE: float = 1.0
DEFAULT_EXO_MIN_P: float = 0.02
PREFILL_CHUNK_TOKENS: int = 512

TOK_MESSAGE_USER: int = 200_000
TOK_MESSAGE_MODEL: int = 200_001
TOK_MESSAGE_SYSTEM: int = 200_002
TOK_MESSAGE_TOOL: int = 200_003
TOK_CONTENT_TEXT: int = 200_004
TOK_CONTENT_IMAGE: int = 200_005
TOK_MODEL_END_SAMPLING: int = 200_006
TOK_CONTENT_THINKING: int = 200_008
TOK_END_MESSAGE: int = 200_010
TOK_CONTENT_TOOL_ERROR: int = 200_022
TOK_CONTENT_XML: int = 200_024
TOK_MESSAGE_CHILD: int = 200_042
TOK_MESSAGE_PARENT: int = 200_044
TOK_INVOKE_TOOL_JSON: int = 200_049
TOK_IMAGE_PLACEHOLDER: int = 200_054
TOK_INVOKE_TOOL_TEXT: int = 200_057

TOK_INVOKE_FORK: int = 200_039
TOK_INVOKE_BASH: int = 200_040
TOK_INVOKE_REWIND: int = 200_041
TOK_INVOKE_MSG_SUBAGENT: int = 200_046
TOK_INVOKE_MSG_PARENT: int = 200_047
TOK_INVOKE_RESPOND: int = 200_048
TOK_INVOKE_READ: int = 200_050
TOK_INVOKE_RG: int = 200_051
TOK_INVOKE_EDIT: int = 200_052
TOK_INVOKE_COMMIT: int = 200_053
TOK_INVOKE_ESCALATE: int = 200_055
TOK_INVOKE_FOLD: int = 200_056
TOK_INVOKE_PYTHON: int = 200_057

EXO_CHANNEL_TOKEN_IDS: dict[str, int] = {
    "fork": TOK_INVOKE_FORK,
    "bash": TOK_INVOKE_BASH,
    "rewind": TOK_INVOKE_REWIND,
    "msg_subagent": TOK_INVOKE_MSG_SUBAGENT,
    "msg_parent": TOK_INVOKE_MSG_PARENT,
    "respond": TOK_INVOKE_RESPOND,
    "read": TOK_INVOKE_READ,
    "rg": TOK_INVOKE_RG,
    "edit": TOK_INVOKE_EDIT,
    "commit": TOK_INVOKE_COMMIT,
    "escalate": TOK_INVOKE_ESCALATE,
    "fold": TOK_INVOKE_FOLD,
    "python": TOK_INVOKE_PYTHON,
}

EXO_CHANNEL_TOKEN_STRINGS: dict[str, str] = {
    "fork": "<|content_invoke_tool_fork|>",
    "bash": "<|content_invoke_tool_bash|>",
    "rewind": "<|content_invoke_tool_rewind|>",
    "msg_subagent": "<|content_invoke_tool_msg_subagent|>",
    "msg_parent": "<|content_invoke_tool_msg_parent|>",
    "respond": "<|content_invoke_tool_respond|>",
    "read": "<|content_invoke_tool_read|>",
    "rg": "<|content_invoke_tool_rg|>",
    "edit": "<|content_invoke_tool_edit|>",
    "commit": "<|content_invoke_tool_commit|>",
    "escalate": "<|content_invoke_tool_escalate|>",
    "fold": "<|content_invoke_tool_fold|>",
    "python": "<|content_invoke_tool_text|>",
}

EXO_TOKEN_ID_TO_CHANNEL: dict[int, str] = {v: k for k, v in EXO_CHANNEL_TOKEN_IDS.items()}
EXO_TEXT_PAYLOAD_CHANNELS: frozenset[str] = frozenset({"fold", "python"})

_SPECIAL_TOKEN_STRINGS: dict[int, str] = {
    TOK_MESSAGE_USER: "<|message_user|>",
    TOK_MESSAGE_MODEL: "<|message_model|>",
    TOK_MESSAGE_SYSTEM: "<|message_system|>",
    TOK_MESSAGE_TOOL: "<|message_tool|>",
    TOK_MESSAGE_CHILD: "<|message_child|>",
    TOK_MESSAGE_PARENT: "<|message_parent|>",
    TOK_CONTENT_TEXT: "<|content_text|>",
    TOK_CONTENT_IMAGE: "<|content_image|>",
    TOK_MODEL_END_SAMPLING: "<|content_model_end_sampling|>",
    TOK_CONTENT_THINKING: "<|content_thinking|>",
    TOK_END_MESSAGE: "<|end_message|>",
    TOK_CONTENT_TOOL_ERROR: "<|content_tool_error|>",
    TOK_CONTENT_XML: "<|content_xml|>",
    TOK_INVOKE_TOOL_JSON: "<|content_invoke_tool_json|>",
    TOK_IMAGE_PLACEHOLDER: "<|unused_200054|>",
    **{tid: EXO_CHANNEL_TOKEN_STRINGS[ch] for ch, tid in EXO_CHANNEL_TOKEN_IDS.items()},
}

_TML_ROLE_OPENERS: tuple[tuple[str, int], ...] = (
    ("<|message_user|>", TOK_MESSAGE_USER),
    ("<|message_model|>", TOK_MESSAGE_MODEL),
    ("<|message_system|>", TOK_MESSAGE_SYSTEM),
    ("<|message_tool|>", TOK_MESSAGE_TOOL),
    ("<|message_child|>", TOK_MESSAGE_CHILD),
    ("<|message_parent|>", TOK_MESSAGE_PARENT),
)

_EXO_INVOKE_OPENERS: tuple[tuple[str, int], ...] = tuple(
    sorted(
        [(EXO_CHANNEL_TOKEN_STRINGS[ch], tid) for ch, tid in EXO_CHANNEL_TOKEN_IDS.items()],
        key=lambda kv: (-len(kv[0]), kv[0]),
    )
)

_TML_ROLE_CONTENT_OPENERS: tuple[tuple[str, int], ...] = (
    ("<|content_text|>", TOK_CONTENT_TEXT),
    ("<|content_thinking|>", TOK_CONTENT_THINKING),
    ("<|content_tool_error|>", TOK_CONTENT_TOOL_ERROR),
    ("<|content_xml|>", TOK_CONTENT_XML),
    ("<|content_invoke_tool_json|>", TOK_INVOKE_TOOL_JSON),
    *_EXO_INVOKE_OPENERS,
)

_TML_BOUNDARY_CONTINUATION_OPENERS: tuple[tuple[str, int], ...] = (
    ("<|content_text|>", TOK_CONTENT_TEXT),
    ("<|content_invoke_tool_json|>", TOK_INVOKE_TOOL_JSON),
    *_EXO_INVOKE_OPENERS,
)

_TML_BOUNDARY_SEALS: tuple[tuple[str, int], ...] = (
    ("<|content_model_end_sampling|>", TOK_MODEL_END_SAMPLING),
    ("<|model_end_sampling|>", TOK_MODEL_END_SAMPLING),
    ("<|end_message|>", TOK_END_MESSAGE),
)

_END_MESSAGE_STR: str = "<|end_message|>"


def _resolve_use_compile(use_compile: bool | None, device: Any) -> bool:
    if use_compile is not None:
        return bool(use_compile)
    env_raw = _pkg.os.environ.get("PORTIA_TORCH_COMPILE", "").strip().lower()
    if env_raw in ("1", "true", "yes", "on"):
        return True
    if env_raw in ("0", "false", "no", "off"):
        return False
    return str(getattr(device, "type", device)).startswith("cuda")


def tokenize_tml_v0_wire_text(text: str, plain_codec: PlainVocabCodec) -> list[int]:
    """Tokenize `tml_v0` + `15`-token `Exo` ISA framed wire text into `200_000..200_057` envelope IDs
    while encoding inner bodies strictly via `PlainVocabCodec` (`< 199_998`, `ADR-12`)."""
    if not text:
        return []

    starts_framed = any(
        text.startswith(tag)
        for group in (_pkg._TML_ROLE_OPENERS, _pkg._TML_BOUNDARY_CONTINUATION_OPENERS, _pkg._TML_BOUNDARY_SEALS)
        for tag, _ in group
    )
    if not starts_framed:
        return plain_codec.encode_plain(text)

    n = len(text)
    failed_offsets: set[int] = set()
    memo_offsets: dict[int, list[int]] = {n: []}

    def _parse_body_and_rest(body_start: int) -> tuple[list[int], list[int]] | None:
        search_from = body_start
        while True:
            end_idx = text.find(_pkg._END_MESSAGE_STR, search_from)
            if end_idx < 0:
                return None
            after_end = end_idx + len(_pkg._END_MESSAGE_STR)
            rest_tokens = _parse_from(after_end)
            if rest_tokens is not None:
                body_ids = plain_codec.encode_plain(text[body_start:end_idx])
                return body_ids, [_pkg.TOK_END_MESSAGE, *rest_tokens]
            search_from = end_idx + 1

    def _parse_from(pos: int) -> list[int] | None:
        if pos in memo_offsets:
            return memo_offsets[pos]
        if pos in failed_offsets:
            return None

        for seal_str, seal_tok in _pkg._TML_BOUNDARY_SEALS:
            if text.startswith(seal_str, pos):
                rest = _parse_from(pos + len(seal_str))
                if rest is not None:
                    out = [seal_tok, *rest]
                    memo_offsets[pos] = out
                    return out

        for role_str, role_tok in _pkg._TML_ROLE_OPENERS:
            if text.startswith(role_str, pos):
                after_role = pos + len(role_str)
                if after_role == n:
                    out = [role_tok]
                    memo_offsets[pos] = out
                    return out
                best: tuple[int, str, int] | None = None
                for c_str, c_tok in _pkg._TML_ROLE_CONTENT_OPENERS:
                    idx = text.find(c_str, after_role)
                    if idx >= 0 and (best is None or idx < best[0] or (idx == best[0] and len(c_str) > len(best[1]))):
                        best = (idx, c_str, c_tok)
                if best is None:
                    failed_offsets.add(pos)
                    return None
                c_idx, c_str, c_tok = best
                hdr_ids = plain_codec.encode_plain(text[after_role:c_idx])
                body_start = c_idx + len(c_str)
                if body_start == n:
                    out = [role_tok, *hdr_ids, c_tok]
                    memo_offsets[pos] = out
                    return out
                parsed_body = _parse_body_and_rest(body_start)
                if parsed_body is None:
                    failed_offsets.add(pos)
                    return None
                body_ids, close_and_rest = parsed_body
                out = [role_tok, *hdr_ids, c_tok, *body_ids, *close_and_rest]
                memo_offsets[pos] = out
                return out

        for cont_str, cont_tok in _pkg._TML_BOUNDARY_CONTINUATION_OPENERS:
            if text.startswith(cont_str, pos):
                body_start = pos + len(cont_str)
                if body_start == n:
                    out = [cont_tok]
                    memo_offsets[pos] = out
                    return out
                parsed_body = _parse_body_and_rest(body_start)
                if parsed_body is None:
                    failed_offsets.add(pos)
                    return None
                body_ids, close_and_rest = parsed_body
                out = [cont_tok, *body_ids, *close_and_rest]
                memo_offsets[pos] = out
                return out

        failed_offsets.add(pos)
        return None

    parsed = _parse_from(0)
    if parsed is not None:
        return parsed
    return plain_codec.encode_plain(text)


@dataclass(frozen=True, slots=True)
class ParsedPlanGearShiftSpec:
    plan_bank: str
    section_header_markdown: str
    max_plan_tokens: int
    arm_visit41_deflator: bool


@dataclass(frozen=True, slots=True)
class ParsedExoIsaBranchSpec:
    channel: str
    token_id: int
    token_str: str
    plan_gear_shift: ParsedPlanGearShiftSpec | None
    payload_bank: str
    payload_grammar: dict[str, Any] | str | None
    max_payload_tokens: int
    prefill_hud_text: str | None


@dataclasses.dataclass
class _InklingKvSlotState:
    cache: Any = None
    last_logits: Any = None
    session_token_ids: list[int] = dataclasses.field(default_factory=list)
    session_token_banks: list[str] = dataclasses.field(default_factory=list)
    role_bank: str = dataclasses.field(default_factory=lambda: _pkg.BASE_BANK)
    visit41_turn_history: list[Any] = dataclasses.field(default_factory=list)
    visit41_pin_basis_cpu: Any = None
    visit41_prompt_rows_cpu: Any = None
    last_step_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_captured_sites: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    last_captured_layers: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    active_ll_matcher: Any = None
    active_grammar_span_key: tuple[str, str] | None = None
    utf8_decoder: IncrementalUtf8Decoder = dataclasses.field(default_factory=IncrementalUtf8Decoder)
    snapshots: TurnBoundarySnapshotStore = dataclasses.field(default_factory=TurnBoundarySnapshotStore)
    auto_snapshots: TurnBoundarySnapshotStore = dataclasses.field(default_factory=TurnBoundarySnapshotStore)
    is_paged_to_cpu: bool = False
    bitmask_slot_idx: int = 0
    overlay_key: str | None = None
    sidecar_override: VisitStepSidecarBank | None = None
    use_stock_overlay: bool = False
    compiled_overlay_sha: str | None = None
    phase: SlotPhase = SlotPhase.IDLE_COMMITTED
    poison_reason: str | None = None

    def cache_seq_len(self) -> int:
        return int(self.cache.get_seq_length()) if self.cache is not None else 0

    def reset_corrupted_cache(self) -> None:
        self.cache = None
        self.last_logits = None
        self.active_ll_matcher = None
        self.active_grammar_span_key = None
        self.utf8_decoder.reset()
        self.auto_snapshots.clear()
        self.is_paged_to_cpu = False
        self.compiled_overlay_sha = None

    def mark_poisoned(self, reason: str) -> None:
        if self.phase != _pkg.SlotPhase.POISONED or not self.poison_reason:
            self.poison_reason = (
                str(reason).strip()
                if str(reason).strip()
                else "failed or cancelled operation"
            )
        self.phase = _pkg.SlotPhase.POISONED
        self.reset_corrupted_cache()


def _parse_site_coord_item(raw: Any) -> LoopSiteKey:
    if isinstance(raw, _pkg.LoopSiteKey):
        return raw
    if isinstance(raw, str):
        return _pkg.parse_canonical_site_key(raw)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return _pkg.LoopSiteKey(layer=raw, visit=0)
    if isinstance(raw, dict):
        return _pkg.LoopSiteKey(layer=int(raw["layer"]), visit=int(raw.get("visit", 0)))
    raise ValueError(f"Unsupported capture_sites coordinate item: {raw!r}")


def _resolve_allow_unpatched_exo_isa(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = _pkg.os.environ.get("PORTIA_ALLOW_UNPATCHED_EXO_ISA", "").strip().lower()
    return raw in ("1", "true", "yes")


def _tokenizer_has_unpatched_exo_isa(tokenizer: Any) -> bool:
    tok_str: str | None = None
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            raw_tok = tokenizer.convert_ids_to_tokens(_pkg.TOK_INVOKE_READ)
            if isinstance(raw_tok, str):
                tok_str = raw_tok
        except Exception:
            tok_str = None
    if tok_str is None and hasattr(tokenizer, "decode"):
        try:
            tok_str = str(tokenizer.decode([_pkg.TOK_INVOKE_READ], skip_special_tokens=False))
        except Exception:
            tok_str = None
    return tok_str == "<|unused_200050|>"
