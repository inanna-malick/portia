"""`LiveInkling2LoopEngine` driving 1-RTT Option C (`15`-token Parent-Hub ISA + intra-CoT `## {Op} Plan`
gear-shift), `T=1.0 / min_p=0.02` sampling, `Visit-41` QR deflation, `4`-token collared zero-RoPE KV
splicing, and multi-actor KV slot paging (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable
import copy
import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from typing import Any

from worker_common.banks import (
    BASE_BANK,
    ORIENT_TRUNK_BANK,
    _GPT2_UNICODE_TO_BYTE,
    LoopSiteKey,
    RecurrentLoopTopology,
    SpliceRegime,
    _load_explicit_cartridge_file,
    _normalize_kv_slot_id,
    cartridge_family,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
)
from worker_common.checkpoint import (
    _resolve_startup_load_dtype,
    resolve_local_or_hf_checkpoint,
    unwrap_inkling_text_model,
)
from worker_common.grammar import (
    INKLING_NATURAL_VOCAB_LIMIT,
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    PlainVocabCodec,
    build_ll_tokenizer,
)
from worker_common.inkling_loop_pass import (
    LayerVisitResult,
    VisitCallContext,
    execute_visit_subblocks,
    load_inkling_text_checkpoint,
    run_48_visit_pass,
    upgrade_inkling_cache_inplace,
)
from worker_common.sampling import sample_next_token
from worker_common.utf8_stream import IncrementalUtf8Decoder

from .attention_kernels import InklingCompiledDecodeKernels, patch_inkling_experts_sync_free
from .batching.blob_store import BlobStore, validate_sha256_hex
from .batching.gpu_deflator import VISIT_41_IDX, GpuVisit41DeflationStepper
from .batching.slot_leases import SlotPhase, format_poisoned_slot_error
from .batching.step_batcher import (
    BatchStepCursor,
    ContinuousStepBatcher,
    compute_l23_post_sink_clause_mass_step,
    compute_lane_basis_sha256,
    flush_turn_anchor_states_safetensors,
)
from .kv_snapshots import (
    INKLING_COLLAR_TOKENS,
    TurnBoundarySnapshot,
    TurnBoundarySnapshotStore,
    coalesce_bank_token_pairs,
    compute_token_pair_prefix_sha256,
    create_inkling_loop_cache,
    enforce_no_record_past,
    move_cache_to_device,
)
from .sidecar_banks import INKLING_UNPADDED_VOCAB_SIZE, VisitStepSidecarBank
from .visit48_capture import capture_visit48_safetensors, run_patchscopes_three_passes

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
    env_raw = os.environ.get("PORTIA_TORCH_COMPILE", "").strip().lower()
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
        for group in (_TML_ROLE_OPENERS, _TML_BOUNDARY_CONTINUATION_OPENERS, _TML_BOUNDARY_SEALS)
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
            end_idx = text.find(_END_MESSAGE_STR, search_from)
            if end_idx < 0:
                return None
            after_end = end_idx + len(_END_MESSAGE_STR)
            rest_tokens = _parse_from(after_end)
            if rest_tokens is not None:
                body_ids = plain_codec.encode_plain(text[body_start:end_idx])
                return body_ids, [TOK_END_MESSAGE, *rest_tokens]
            search_from = end_idx + 1

    def _parse_from(pos: int) -> list[int] | None:
        if pos in memo_offsets:
            return memo_offsets[pos]
        if pos in failed_offsets:
            return None

        for seal_str, seal_tok in _TML_BOUNDARY_SEALS:
            if text.startswith(seal_str, pos):
                rest = _parse_from(pos + len(seal_str))
                if rest is not None:
                    out = [seal_tok, *rest]
                    memo_offsets[pos] = out
                    return out

        for role_str, role_tok in _TML_ROLE_OPENERS:
            if text.startswith(role_str, pos):
                after_role = pos + len(role_str)
                if after_role == n:
                    out = [role_tok]
                    memo_offsets[pos] = out
                    return out
                best: tuple[int, str, int] | None = None
                for c_str, c_tok in _TML_ROLE_CONTENT_OPENERS:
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

        for cont_str, cont_tok in _TML_BOUNDARY_CONTINUATION_OPENERS:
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
    role_bank: str = BASE_BANK
    visit41_turn_history: list[Any] = dataclasses.field(default_factory=list)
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
        if self.phase != SlotPhase.POISONED or not self.poison_reason:
            self.poison_reason = (
                str(reason).strip()
                if str(reason).strip()
                else "failed or cancelled operation"
            )
        self.phase = SlotPhase.POISONED
        self.reset_corrupted_cache()


def _parse_site_coord_item(raw: Any) -> LoopSiteKey:
    if isinstance(raw, LoopSiteKey):
        return raw
    if isinstance(raw, str):
        return parse_canonical_site_key(raw)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return LoopSiteKey(layer=raw, visit=0)
    if isinstance(raw, dict):
        return LoopSiteKey(layer=int(raw["layer"]), visit=int(raw.get("visit", 0)))
    raise ValueError(f"Unsupported capture_sites coordinate item: {raw!r}")


def _resolve_allow_unpatched_exo_isa(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get("PORTIA_ALLOW_UNPATCHED_EXO_ISA", "").strip().lower()
    return raw in ("1", "true", "yes")


def _tokenizer_has_unpatched_exo_isa(tokenizer: Any) -> bool:
    tok_str: str | None = None
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        try:
            raw_tok = tokenizer.convert_ids_to_tokens(TOK_INVOKE_READ)
            if isinstance(raw_tok, str):
                tok_str = raw_tok
        except Exception:
            tok_str = None
    if tok_str is None and hasattr(tokenizer, "decode"):
        try:
            tok_str = str(tokenizer.decode([TOK_INVOKE_READ], skip_special_tokens=False))
        except Exception:
            tok_str = None
    return tok_str == "<|unused_200050|>"


class LiveInkling2LoopEngine:
    """`48`-visit `Inkling2LoopForCausalLM` dumb-tensor worker engine (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`)."""

    def __init__(
        self,
        model_path: str = "thinkingmachines/Inkling-2-Mini",
        cartridge_json: str | None = None,
        *,
        model_family: str | None = None,
        allow_cartridge_model_mismatch: bool = False,
        allow_unpatched_exo_isa: bool | None = None,
        device: str | None = None,
        use_compile: bool | None = None,
        blob_dir: str | Path | None = None,
        blob_store: BlobStore | None = None,
    ) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        import torch

        self.torch = torch
        requested_model = model_path.strip()

        cpath = _load_explicit_cartridge_file(cartridge_json)
        cartridge_bytes = cpath.read_bytes() if cpath is not None else None
        raw_bundle = json.loads(cartridge_bytes) if cartridge_bytes is not None else None
        artifact_family = cartridge_family(raw_bundle) if raw_bundle is not None else None

        req_dev = (device or os.environ.get("PORTIA_DEVICE", "")).strip().lower()
        if req_dev in ("cpu", "mps") or req_dev.startswith("cuda"):
            self.device = torch.device(req_dev)
        else:
            use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
            self.device = torch.device("cuda" if use_cuda else "cpu")
        self.load_dtype = _resolve_startup_load_dtype(torch)

        model, tokenizer, loaded_revision = load_inkling_text_checkpoint(
            requested_model,
            device=self.device,
            dtype=self.load_dtype,
        )
        try:
            ckpt_spec = resolve_local_or_hf_checkpoint(requested_model, allow_remote_download=False)
            resolved_path_str = str(ckpt_spec.resolved_dir)
        except FileNotFoundError:
            resolved_path_str = (
                str(Path(requested_model).resolve())
                if Path(requested_model).exists()
                else requested_model
            )

        resolved_family = model_family or artifact_family or (
            requested_model if "/" in requested_model and not Path(requested_model).exists() else None
        )
        provenance = {
            "requested_model": requested_model,
            "resolved_model_family": resolved_family,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": False,
            "actual_model_loaded": True,
            "checkpoint_revision": loaded_revision,
            "resolved_model_path": resolved_path_str,
            "device": str(self.device),
            "dtype": str(self.load_dtype),
        }
        resolved_compile = _resolve_use_compile(use_compile, self.device)
        self._init_from_loaded_components(
            model=model,
            tokenizer=tokenizer,
            ll_tokenizer=None,
            cartridge_bundle=raw_bundle,
            provenance=provenance,
            explicit_model_family=model_family,
            natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT,
            use_compile=resolved_compile,
            allow_unpatched_exo_isa=_resolve_allow_unpatched_exo_isa(allow_unpatched_exo_isa),
            blob_store=blob_store if blob_store is not None else BlobStore(blob_dir),
        )

    @classmethod
    def from_model_and_tokenizer(
        cls,
        model: Any,
        tokenizer: Any,
        *,
        ll_tokenizer: Any = None,
        cartridge_bundle: dict[str, Any] | None = None,
        requested_model: str = "thinkingmachines/Inkling-2-Mini",
        model_family: str | None = None,
        allow_cartridge_model_mismatch: bool = False,
        natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT,
        use_compile: bool = True,
        allow_unpatched_exo_isa: bool | None = None,
        blob_dir: str | Path | None = None,
        blob_store: BlobStore | None = None,
    ) -> LiveInkling2LoopEngine:
        import torch

        inst = cls.__new__(cls)
        inst.torch = torch
        param = next(model.parameters())
        inst.device = param.device
        inst.load_dtype = param.dtype
        model.eval()
        artifact_family = cartridge_family(cartridge_bundle) if cartridge_bundle is not None else None
        bundle_sha = (
            hashlib.sha256(
                json.dumps(cartridge_bundle, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            ).hexdigest()
            if cartridge_bundle is not None
            else None
        )
        provenance = {
            "requested_model": requested_model,
            "resolved_model_family": model_family or artifact_family or requested_model,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": bundle_sha,
            "cartridge_path": None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": False,
            "actual_model_loaded": True,
            "checkpoint_revision": None,
            "resolved_model_path": requested_model,
            "device": str(inst.device),
            "dtype": str(inst.load_dtype),
        }
        inst._init_from_loaded_components(
            model=model,
            tokenizer=tokenizer,
            ll_tokenizer=ll_tokenizer,
            cartridge_bundle=cartridge_bundle,
            provenance=provenance,
            explicit_model_family=model_family,
            natural_vocab_limit=natural_vocab_limit,
            use_compile=use_compile,
            allow_unpatched_exo_isa=_resolve_allow_unpatched_exo_isa(allow_unpatched_exo_isa),
            blob_store=blob_store if blob_store is not None else BlobStore(blob_dir),
        )
        return inst

    def _init_from_loaded_components(
        self,
        *,
        model: Any,
        tokenizer: Any,
        ll_tokenizer: Any,
        cartridge_bundle: dict[str, Any] | None,
        provenance: dict[str, Any],
        explicit_model_family: str | None = None,
        natural_vocab_limit: int,
        use_compile: bool,
        allow_unpatched_exo_isa: bool = False,
        blob_store: BlobStore | None = None,
    ) -> None:
        self.model = model
        self.text_model = unwrap_inkling_text_model(model)
        self._experts_patch_handle = patch_inkling_experts_sync_free(self.text_model)
        self.text_config = self.text_model.config
        self.tokenizer = tokenizer
        self.allow_unpatched_exo_isa = bool(allow_unpatched_exo_isa)
        self.blob_store: BlobStore = blob_store if blob_store is not None else BlobStore()
        self._slot_cancel_checker: Callable[[str], bool] | None = None
        self._inter_chunk_yield_hook: Callable[[str], None] | None = None
        self.prefill_chunk_tokens: int = PREFILL_CHUNK_TOKENS
        self.topology = RecurrentLoopTopology.from_text_config(self.text_config)
        self.d_model = int(self.text_config.hidden_size)
        if (
            str(getattr(self.device, "type", self.device)) == "cpu"
            and self.d_model <= 256
            and not os.environ.get("OMP_NUM_THREADS", "").strip()
        ):
            self.torch.set_num_threads(min(2, max(1, int(self.torch.get_num_threads()))))
        self.base_intermediate_size = int(self.text_config.moe_intermediate_size)
        self.unpadded_vocab_size = int(
            getattr(self.text_config, "unpadded_vocab_size", self.text_config.vocab_size)
        )
        self.natural_vocab_limit = min(int(natural_vocab_limit), self.unpadded_vocab_size)

        gate_cap = float(getattr(self.text_config, "mlp_gate_softcap", 4.0))
        up_cap = float(getattr(self.text_config, "mlp_up_softcap", 25.0))
        if cartridge_bundle is not None:
            self.sidecar_bank = VisitStepSidecarBank.from_cartridge_manifest(
                cartridge_bundle,
                d_model=self.d_model,
                base_m=self.base_intermediate_size,
                topology=self.topology,
                gate_cap=gate_cap,
                up_cap=up_cap,
                device=self.device,
            )
        else:
            self.sidecar_bank = VisitStepSidecarBank(
                topology=self.topology,
                gate_cap=gate_cap,
                up_cap=up_cap,
            )
        self.sidecar_bank.bind_model(self.model, self.text_model)
        self._stock_sidecar_bank = VisitStepSidecarBank(
            topology=self.topology,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )
        self._stock_sidecar_bank._overlay_sha = "stock"
        self._stock_sidecar_bank.bind_model(self.model, self.text_model)
        self._overlay_banks_by_sha: OrderedDict[str, VisitStepSidecarBank] = OrderedDict()

        self.decode_kernels = InklingCompiledDecodeKernels(self.text_config, use_compile=use_compile)
        self.plain_codec = PlainVocabCodec(self.tokenizer, natural_vocab_limit=self.natural_vocab_limit)
        self.ll_tokenizer = ll_tokenizer if ll_tokenizer is not None else build_ll_tokenizer(self.tokenizer)
        self.grammar_cache = GrammarCache(
            max_entries=64,
            ll_tokenizer=self.ll_tokenizer,
            tokenizer=self.tokenizer,
        )
        self.bitmask_buffer = PinnedGpuBitmaskBuffer(
            vocab_size=self.unpadded_vocab_size,
            device=self.device,
            natural_vocab_limit=self.natural_vocab_limit,
            ll_tokenizer=self.ll_tokenizer,
        )
        self._next_bitmask_slot_idx: int = 0
        self.active_bank = "Base"
        self._next_ephemeral_anchor_id: int = 0
        self.last_visit41_telemetry: dict[str, Any] = {
            "steps_applied": 0,
            "rut_events": 0,
            "max_adjacent_cosine": -1.0,
            "v41_whitened_max_lag4_cos": None,
        }
        self._kv_slots: dict[str, _InklingKvSlotState] = {"default": self._new_slot_state()}
        self._active_kv_slot_id = "default"
        self.step_batcher = ContinuousStepBatcher(self)
        provenance["cartridge_mounted"] = bool(self.sidecar_bank.is_mounted)
        init_sha = provenance.get("cartridge_sha256")
        if isinstance(init_sha, str) and len(init_sha) == 64:
            try:
                self.blob_store.set_category_pins("active_cartridge", [init_sha])
            except ValueError:
                pass
        self._explicit_model_family: str | None = explicit_model_family
        self.runtime_provenance = provenance
        self._refresh_measured_hello_and_provenance()

    def _refresh_measured_hello_and_provenance(self, *, cartridge_family_override: str | None = None) -> dict[str, Any]:
        from worker_common.checkpoint import compute_measured_worker_hello

        prov = self.runtime_provenance
        mounted_sha: str | None = None
        if getattr(self, "sidecar_bank", None) is not None and bool(self.sidecar_bank.is_mounted):
            raw_csha = prov.get("cartridge_sha256")
            if isinstance(raw_csha, str) and len(raw_csha) == 64:
                mounted_sha = raw_csha.lower()
            else:
                h_sb = hashlib.sha256(b"portia-mounted-inkling-sidecar-v1\0")
                for b_name in sorted(self.available_banks):
                    h_sb.update(b_name.encode("utf-8") + b"\0")
                mounted_sha = h_sb.hexdigest()

        eff_cart_fam = (
            cartridge_family_override
            if cartridge_family_override is not None
            else prov.get("cartridge_model_family")
        )
        hello, compat = compute_measured_worker_hello(
            model=self.model,
            tokenizer=self.tokenizer,
            resolved_model_path=prov.get("resolved_model_path"),
            requested_model=str(prov.get("requested_model", "")),
            explicit_model_family=getattr(self, "_explicit_model_family", None),
            cartridge_model_family=eff_cart_fam,
            load_dtype=self.load_dtype,
            base_intermediate_size_override=self.base_intermediate_size,
            mounted_banks_sha256=mounted_sha,
            capabilities=(
                "capture_visit48_sidecar",
                "clone_kv_slot",
                "generate_deflated_siblings",
                "generate_span",
                "generate_span_batch",
                "reload_cartridge_bundle",
                "replay_deflated_turn",
                "replay_from_snapshot",
                "splice_kv_slot",
            ),
            allow_mismatch=bool(prov.get("model_mismatch_override", False)),
        )
        prov["resolved_model_family"] = hello["canonical_model_family"]
        prov["tokenizer_has_exo_isa"] = not _tokenizer_has_unpatched_exo_isa(self.tokenizer)
        prov["vocab_patches_mounted"] = bool(
            getattr(getattr(self, "sidecar_bank", None), "vocab_patches", None)
        )
        prov["measured_hello"] = hello
        if compat is not None:
            prov["compatibility_key"] = compat
        return hello

    def _mounted_resident_overlay_sha(self) -> str:
        sb = getattr(self, "sidecar_bank", None)
        if sb is None or not bool(sb.is_mounted):
            return "stock"
        raw_csha = self.runtime_provenance.get("cartridge_sha256")
        if isinstance(raw_csha, str) and len(raw_csha) == 64:
            return raw_csha.lower()
        h_sb = hashlib.sha256(b"portia-mounted-inkling-sidecar-v1\0")
        for b_name in sorted(self.available_banks):
            h_sb.update(b_name.encode("utf-8") + b"\0")
        return h_sb.hexdigest()

    def _overlay_identity_for_bank(self, sidecar_bank: VisitStepSidecarBank | None) -> str:
        eff = sidecar_bank if sidecar_bank is not None else getattr(self, "sidecar_bank", None)
        if eff is None or eff is getattr(self, "_stock_sidecar_bank", None) or not bool(eff.is_mounted):
            return "stock"
        explicit_sha = getattr(eff, "_overlay_sha", None)
        if isinstance(explicit_sha, str) and explicit_sha:
            return explicit_sha
        if eff is getattr(self, "sidecar_bank", None):
            return self._mounted_resident_overlay_sha()
        for sha_k, ov_b in getattr(self, "_overlay_banks_by_sha", {}).items():
            if ov_b is eff:
                return sha_k
        return self._mounted_resident_overlay_sha()

    def _record_slot_overlay_forward(
        self,
        slot: _InklingKvSlotState,
        sidecar_bank: VisitStepSidecarBank | None,
        *,
        prior_seq_len: int,
    ) -> None:
        cur_ov = self._overlay_identity_for_bank(sidecar_bank)
        if prior_seq_len <= 0 or not slot.compiled_overlay_sha:
            slot.compiled_overlay_sha = cur_ov
        elif slot.compiled_overlay_sha != cur_ov:
            slot.compiled_overlay_sha = "__mixed__"

    def _effective_sidecar_bank_for_slot(
        self, slot: _InklingKvSlotState | None
    ) -> VisitStepSidecarBank:
        if slot is None:
            return self.sidecar_bank
        if slot.sidecar_override is not None:
            return slot.sidecar_override
        if slot.use_stock_overlay:
            return self._stock_sidecar_bank
        return self.sidecar_bank

    def _unbind_unreferenced_overlay(self, cand: VisitStepSidecarBank | None) -> None:
        if (
            cand is None
            or cand is self.sidecar_bank
            or cand is self._stock_sidecar_bank
            or any(ov is cand for ov in self._overlay_banks_by_sha.values())
            or any(st.sidecar_override is cand for st in self._kv_slots.values())
        ):
            return
        cand.unbind_model()

    def _load_or_cache_overlay_sidecar_bank(self, sha256: str) -> VisitStepSidecarBank:
        valid = validate_sha256_hex(sha256)
        cached = self._overlay_banks_by_sha.get(valid)
        if cached is not None:
            self._overlay_banks_by_sha.move_to_end(valid)
            self.blob_store.head(valid)
            return cached
        blob_path = self.blob_store.require_path(valid)
        raw_bundle = json.loads(blob_path.read_bytes())
        gate_cap = float(getattr(self.text_config, "mlp_gate_softcap", 4.0))
        up_cap = float(getattr(self.text_config, "mlp_up_softcap", 25.0))
        bank = VisitStepSidecarBank.from_cartridge_manifest(
            raw_bundle,
            d_model=self.d_model,
            base_m=self.base_intermediate_size,
            topology=self.topology,
            gate_cap=gate_cap,
            up_cap=up_cap,
            device=self.device,
        )
        bank._overlay_sha = valid
        bank.bind_model(self.model, self.text_model)
        self._overlay_banks_by_sha[valid] = bank
        while len(self._overlay_banks_by_sha) > 16:
            _, evicted = self._overlay_banks_by_sha.popitem(last=False)
            if not any(st.sidecar_override is evicted for st in self._kv_slots.values()):
                evicted.unbind_model()
        self._sync_slot_overlay_pins()
        return bank

    def _sync_slot_overlay_pins(self) -> None:
        active_shas: set[str] = set()
        for st in self._kv_slots.values():
            if st.overlay_key and st.overlay_key != "stock":
                try:
                    active_shas.add(validate_sha256_hex(st.overlay_key))
                except ValueError:
                    pass
        self.blob_store.set_category_pins("slot_overlays", active_shas)

    def _get_or_create_slot(self, slot_id: str) -> _InklingKvSlotState:
        norm_id = _normalize_kv_slot_id(slot_id)
        slot = self._kv_slots.get(norm_id)
        if slot is None:
            slot = self._new_slot_state()
            self._kv_slots[norm_id] = slot
        return slot

    def _assert_slot_not_poisoned(
        self,
        slot_or_id: _InklingKvSlotState | str | None,
        *,
        slot_id: str | None = None,
    ) -> None:
        if isinstance(slot_or_id, _InklingKvSlotState):
            st: _InklingKvSlotState | None = slot_or_id
            eff_id = _normalize_kv_slot_id(slot_id) if slot_id is not None else self._active_kv_slot_id
        elif slot_or_id is not None:
            eff_id = _normalize_kv_slot_id(slot_or_id)
            st = self._kv_slots.get(eff_id)
        elif slot_id is not None:
            eff_id = _normalize_kv_slot_id(slot_id)
            st = self._kv_slots.get(eff_id)
        else:
            eff_id = self._active_kv_slot_id
            st = self._kv_slots.get(eff_id)
        if st is not None and st.phase == SlotPhase.POISONED:
            raise RuntimeError(format_poisoned_slot_error(eff_id, st.poison_reason))

    def _begin_slot_lease(
        self,
        slot: _InklingKvSlotState,
        slot_id: str,
        *,
        allow_poisoned_recovery: bool = False,
    ) -> None:
        if not allow_poisoned_recovery and slot.phase == SlotPhase.POISONED:
            raise RuntimeError(format_poisoned_slot_error(slot_id, slot.poison_reason))
        slot.phase = SlotPhase.LEASED

    def _commit_slot_lease(self, slot: _InklingKvSlotState, slot_id: str) -> None:
        actual_cache_len = slot.cache_seq_len()
        logical_tok_len = len(slot.session_token_ids)
        logical_bank_len = len(slot.session_token_banks)
        if actual_cache_len != logical_tok_len or logical_bank_len != logical_tok_len:
            reason = (
                f"KV/token length invariant failed on commit for slot {slot_id!r}: "
                f"cache_seq_len={actual_cache_len}, session_token_ids={logical_tok_len}, "
                f"session_token_banks={logical_bank_len}"
            )
            slot.mark_poisoned(reason)
            raise RuntimeError(reason)
        slot.phase = SlotPhase.IDLE_COMMITTED
        slot.poison_reason = None

    def _poison_slot(self, slot: _InklingKvSlotState | None, reason: str) -> None:
        if slot is not None:
            slot.mark_poisoned(reason)

    def _poison_slot_by_id(self, slot_id: str, reason: str) -> None:
        norm_id = _normalize_kv_slot_id(slot_id)
        st = self._kv_slots.get(norm_id)
        if st is not None:
            st.mark_poisoned(reason)

    def resolve_slot_sidecar_bank(
        self,
        slot: _InklingKvSlotState | None = None,
        *,
        slot_id: str | None = None,
        req: dict[str, Any] | None = None,
        mutate_slot: bool = True,
    ) -> VisitStepSidecarBank:
        """Resolve the request's overlay. Diagnostics look up the bank without binding it to a slot."""
        target_slot = slot
        if target_slot is None and slot_id is not None:
            norm_id = _normalize_kv_slot_id(slot_id)
            target_slot = (
                self._get_or_create_slot(norm_id)
                if mutate_slot
                else self._kv_slots.get(norm_id)
            )

        raw_overlay: Any = None
        if isinstance(req, dict):
            if bool(req.get("use_stock_overlay", False)):
                raw_overlay = "stock"
            elif req.get("cartridge_overlay") is not None:
                raw_overlay = req.get("cartridge_overlay")
            elif req.get("overlay_cartridge_blob_sha256") is not None:
                raw_overlay = req.get("overlay_cartridge_blob_sha256")
            elif req.get("cartridge_blob_sha256") is not None:
                raw_overlay = req.get("cartridge_blob_sha256")

        if raw_overlay is None:
            return self._effective_sidecar_bank_for_slot(target_slot)

        key = str(raw_overlay).strip()
        if key.lower() in ("stock", "unpatched_stock", "w0"):
            key = "stock"
            bank = self._stock_sidecar_bank
        elif key.lower() in ("", "default", "mounted"):
            key = None
            bank = self.sidecar_bank
        else:
            bank = self._load_or_cache_overlay_sidecar_bank(key)
        if mutate_slot and target_slot is not None:
            previous = target_slot.sidecar_override
            target_slot.overlay_key = key
            target_slot.sidecar_override = bank if key is not None else None
            target_slot.use_stock_overlay = key == "stock"
            self._unbind_unreferenced_overlay(previous)
            self._sync_slot_overlay_pins()
        return bank

    def _allocate_ephemeral_anchor_ids(self, count: int) -> int:
        base = self._next_ephemeral_anchor_id
        self._next_ephemeral_anchor_id += max(0, int(count))
        return base

    def _check_slot_cancelled(self, slot_id: str) -> None:
        checker = getattr(self, "_slot_cancel_checker", None)
        if checker is not None and checker(slot_id):
            raise RuntimeError(f"Cancelled kv_slot {slot_id}")

    def _clear_all_kv_slots_to_default(self) -> None:
        old_overrides: list[VisitStepSidecarBank] = []
        for slot in self._kv_slots.values():
            if slot.sidecar_override is not None:
                old_overrides.append(slot.sidecar_override)
            slot.cache = None
            slot.last_logits = None
            slot.active_ll_matcher = None
            slot.overlay_key = None
            slot.sidecar_override = None
            slot.use_stock_overlay = False
            slot.compiled_overlay_sha = None
            slot.snapshots.clear()
            slot.auto_snapshots.clear()
            slot.session_token_ids.clear()
            slot.session_token_banks.clear()
            slot.visit41_turn_history.clear()
        self._kv_slots.clear()
        self._kv_slots["default"] = self._new_slot_state()
        self._active_kv_slot_id = "default"
        self.active_bank = BASE_BANK
        for ov in old_overrides:
            self._unbind_unreferenced_overlay(ov)
        self._sync_slot_overlay_pins()

    def reload_cartridge_bundle(self, cartridge_blob_sha256: str | None) -> dict[str, Any]:
        """Hot-swap or unmount the active `VisitStepSidecarBank` from `BlobStore` (`cartridge_blob_sha256`),
        restoring base `embed_tokens` / `lm_head` rows, clearing KV slots, and refreshing `StepBatcher`."""
        from worker_common.checkpoint import compute_measured_worker_hello

        gate_cap = float(getattr(self.text_config, "mlp_gate_softcap", 4.0))
        up_cap = float(getattr(self.text_config, "mlp_up_softcap", 25.0))

        if cartridge_blob_sha256 is None:
            new_bank = VisitStepSidecarBank(
                topology=self.topology,
                gate_cap=gate_cap,
                up_cap=up_cap,
            )
            new_bank._overlay_sha = "stock"
            old_bank = self.sidecar_bank
            old_bank.unbind_model()
            try:
                new_bank.bind_model(self.model, self.text_model)
            except BaseException:
                self.sidecar_bank = old_bank
                old_bank.bind_model(self.model, self.text_model)
                raise
            self.sidecar_bank = new_bank
            self.blob_store.set_category_pins("active_cartridge", ())
            self._clear_all_kv_slots_to_default()
            self.runtime_provenance["cartridge_mounted"] = False
            self.runtime_provenance["cartridge_sha256"] = None
            self.runtime_provenance["cartridge_path"] = None
            self.runtime_provenance["cartridge_model_family"] = None
            self._refresh_measured_hello_and_provenance()
            if getattr(self, "step_batcher", None) is not None:
                self.step_batcher.refresh_layer_wrappers()
            return {
                "status": "runtime_metadata",
                "executable_ready": bool(self.runtime_provenance.get("actual_model_loaded", True)),
                "provenance": self.runtime_provenance,
                "available_banks": sorted(b for b in self.available_banks if b != "Base"),
            }

        sha = validate_sha256_hex(str(cartridge_blob_sha256).strip())
        blob_path = self.blob_store.require_path(sha)
        raw_bundle = json.loads(blob_path.read_bytes())
        incoming_family = cartridge_family(raw_bundle)
        # Validate incoming cartridge family against measured model BEFORE unbinding or clearing slots (`R2-19`):
        _ = compute_measured_worker_hello(
            model=self.model,
            tokenizer=self.tokenizer,
            resolved_model_path=self.runtime_provenance.get("resolved_model_path"),
            requested_model=str(self.runtime_provenance.get("requested_model", "")),
            explicit_model_family=getattr(self, "_explicit_model_family", None),
            cartridge_model_family=incoming_family,
            load_dtype=self.load_dtype,
            base_intermediate_size_override=self.base_intermediate_size,
            mounted_banks_sha256=sha,
            allow_mismatch=bool(self.runtime_provenance.get("model_mismatch_override", False)),
        )
        new_bank = VisitStepSidecarBank.from_cartridge_manifest(
            raw_bundle,
            d_model=self.d_model,
            base_m=self.base_intermediate_size,
            topology=self.topology,
            gate_cap=gate_cap,
            up_cap=up_cap,
            device=self.device,
        )
        new_bank._overlay_sha = sha if bool(new_bank.is_mounted) else "stock"

        old_bank = self.sidecar_bank
        old_bank.unbind_model()
        try:
            new_bank.bind_model(self.model, self.text_model)
        except BaseException:
            self.sidecar_bank = old_bank
            old_bank.bind_model(self.model, self.text_model)
            raise
        self.sidecar_bank = new_bank

        self.blob_store.set_category_pins("active_cartridge", [sha])
        self._clear_all_kv_slots_to_default()
        self.runtime_provenance["cartridge_mounted"] = bool(self.sidecar_bank.is_mounted)
        self.runtime_provenance["cartridge_sha256"] = sha
        self.runtime_provenance["cartridge_path"] = str(blob_path)
        self.runtime_provenance["cartridge_model_family"] = incoming_family
        self._refresh_measured_hello_and_provenance()
        if getattr(self, "step_batcher", None) is not None:
            self.step_batcher.refresh_layer_wrappers()
        return {
            "status": "runtime_metadata",
            "executable_ready": bool(self.runtime_provenance.get("actual_model_loaded", True)),
            "provenance": self.runtime_provenance,
            "available_banks": sorted(b for b in self.available_banks if b != "Base"),
        }

    def warmup_cuda_step_batcher(
        self,
        batch_sizes: list[int] | tuple[int, ...] = (1, 2, 4),
    ) -> list[int]:
        """Run 1-step dummy `StepBatcher` passes across `batch_sizes` to warm Triton/Inductor caches."""
        warmed: list[int] = []
        valid_sizes = [int(b) for b in batch_sizes if int(b) >= 1]
        if not valid_sizes or getattr(self, "step_batcher", None) is None:
            return warmed
        pfx = "__warmup_slot_"
        try:
            for b_sz in valid_sizes:
                cursors: list[BatchStepCursor] = []
                for idx in range(b_sz):
                    sid = f"{pfx}{idx}"
                    self._kv_slots[sid] = self._new_slot_state()
                    cursors.append(
                        BatchStepCursor(
                            slot=self._kv_slots[sid],
                            token_id=TOK_MESSAGE_MODEL,
                            resolved_bank=BASE_BANK,
                            record_token=False,
                        )
                    )
                _ = self.step_batcher.step_decode_batch(cursors)
                self.drop_kv_slots_prefix(pfx)
                warmed.append(b_sz)
        finally:
            try:
                self.drop_kv_slots_prefix(pfx)
            except Exception:  # noqa: BLE001
                pass
            self.step_batcher.max_observed_batch_size = 0
            self.step_batcher.total_batched_steps = 0
            if getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
                self.torch.cuda.synchronize()
                self.torch.cuda.empty_cache()
        return warmed

    @property
    def available_banks(self) -> list[str]:
        return self.sidecar_bank.available_banks

    def _new_slot_state(self) -> _InklingKvSlotState:
        max_b = max(1, int(getattr(getattr(self, "bitmask_buffer", None), "max_slots", 32)))
        b_idx = int(getattr(self, "_next_bitmask_slot_idx", 0)) % max_b
        self._next_bitmask_slot_idx = (b_idx + 1) % max_b
        return _InklingKvSlotState(
            snapshots=TurnBoundarySnapshotStore(
                max_snapshots=4,
                topology=self.topology,
                target_device=self.device,
                pin_memory=False,
            ),
            auto_snapshots=TurnBoundarySnapshotStore(
                max_snapshots=2,
                topology=self.topology,
                target_device=self.device,
                pin_memory=False,
            ),
            bitmask_slot_idx=b_idx,
        )

    def _ensure_slot_resident(self, slot: _InklingKvSlotState) -> None:
        if not slot.is_paged_to_cpu:
            return
        move_cache_to_device(slot.cache, self.device)
        if slot.last_logits is not None:
            slot.last_logits = slot.last_logits.to(device=self.device)
        slot.snapshots.target_device = self.device
        slot.auto_snapshots.target_device = self.device
        slot.is_paged_to_cpu = False

    def _save_auto_boundary_snapshot(self, slot: _InklingKvSlotState) -> None:
        if slot.cache is None:
            return
        seq_len = int(slot.cache.get_seq_length())
        if seq_len > 0:
            slot.auto_snapshots.save_snapshot(f"__auto_len_{seq_len}", slot)

    def _find_best_prefix_snapshot(
        self, slot: _InklingKvSlotState, target_seq_len: int
    ) -> TurnBoundarySnapshot | None:
        cands: list[TurnBoundarySnapshot] = []
        for store in (slot.snapshots, slot.auto_snapshots):
            for snap in store._snapshots.values():
                if snap.seq_len <= target_seq_len and store.can_restore_in_place(snap, slot):
                    cands.append(snap)
        if not cands:
            return None
        return max(cands, key=lambda s: s.seq_len)

    def _resolve_slot_and_id(
        self,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> tuple[str, _InklingKvSlotState]:
        """Resolve `(slot_id, slot)` without mutating `self._active_kv_slot_id` (`S2-2E`)."""
        eff_id = (
            _normalize_kv_slot_id(slot_id)
            if slot_id is not None
            else self._active_kv_slot_id
        )
        if slot is None:
            slot = self._kv_slots.get(eff_id)
            if slot is None:
                slot = self._new_slot_state()
                self._kv_slots[eff_id] = slot
        self._ensure_slot_resident(slot)
        return eff_id, slot

    def _current_slot(self) -> _InklingKvSlotState:
        slot = self._kv_slots.get(self._active_kv_slot_id)
        if slot is None:
            slot = self._new_slot_state()
            self._kv_slots[self._active_kv_slot_id] = slot
        self._ensure_slot_resident(slot)
        return slot

    def select_kv_slot(self, raw_slot: Any = None) -> str:
        slot_id = _normalize_kv_slot_id(raw_slot)
        if slot_id not in self._kv_slots:
            self._kv_slots[slot_id] = self._new_slot_state()
        self._active_kv_slot_id = slot_id
        self._ensure_slot_resident(self._kv_slots[slot_id])
        return slot_id

    def _resolve_slot_role_bank(self, slot: _InklingKvSlotState | None) -> str:
        if slot is None:
            return "Base"
        eff_sb = self._effective_sidecar_bank_for_slot(slot)
        if slot.role_bank and slot.role_bank != "Base":
            return eff_sb.resolve_bank_key(slot.role_bank)
        for b_name in reversed(slot.session_token_banks):
            norm_b = normalize_bank_key(b_name)
            if norm_b.startswith("ExoRole:"):
                return eff_sb.resolve_bank_key(norm_b)
        return "Base"

    def clone_kv_slot_with_role(
        self,
        src_slot: Any,
        dst_slot: Any,
        *,
        dst_role_bank: Any = None,
        reprefill_spans: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Clone `src_slot` into `dst_slot`, executing fast `O(1)` tensor clone when role banks match
        and fresh coalesced batch-prefill (`reprefilled=True`) when switching mounted `ExoRole:*` banks (`D3`)."""
        src_id = _normalize_kv_slot_id(src_slot)
        dst_id = _normalize_kv_slot_id(dst_slot)
        self._check_slot_cancelled(src_id)
        self._check_slot_cancelled(dst_id)
        src = self._kv_slots.get(src_id)
        prev_dst = self._kv_slots.get(dst_id)
        if src is not None:
            self._assert_slot_not_poisoned(src, slot_id=src_id)
        if prev_dst is not None:
            self._assert_slot_not_poisoned(prev_dst, slot_id=dst_id)
        eff_sb = self._effective_sidecar_bank_for_slot(src)
        resolved_src = self._resolve_slot_role_bank(src)
        resolved_dst = (
            resolved_src
            if dst_role_bank is None
            else eff_sb.resolve_bank_key(dst_role_bank)
        )

        reprefill_flat_ids: list[int] | None = None
        if reprefill_spans:
            reprefill_flat_ids = [
                int(tid)
                for sp in reprefill_spans
                for tid in (
                    (sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ()))
                    or ()
                )
            ]

        same_effective_weights = (
            dst_role_bank is None
            or resolved_dst == resolved_src
            or eff_sb.banks_have_identical_weights(resolved_src, resolved_dst)
        )
        can_fast_clone = same_effective_weights and (
            not reprefill_spans
            or (src is not None and reprefill_flat_ids == src.session_token_ids)
        )

        prev_dst_override = prev_dst.sidecar_override if (prev_dst is not None and src_id != dst_id) else None

        def _slot_prefix_sha(tids: list[int], banks: list[str], n_len: int) -> str:
            eff_b = banks if len(banks) == len(tids) else [BASE_BANK] * len(tids)
            return compute_token_pair_prefix_sha256(list(zip(eff_b[:n_len], tids[:n_len])))

        # S4-1: Check missing `src` slot BEFORE mutating or wiping `dst`!
        if src is None and not reprefill_spans:
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": False,
                "reprefilled": False,
                "seq_len": 0,
            }

        if can_fast_clone:
            if src_id == dst_id:
                existed = src is not None
                seq_len = int(src.cache.get_seq_length()) if (src is not None and src.cache is not None) else 0
                if src is not None and dst_role_bank is not None:
                    src.role_bank = resolved_dst
                out_self: dict[str, Any] = {
                    "status": "kv_slot_cloned",
                    "src_kv_slot": src_id,
                    "dst_kv_slot": dst_id,
                    "existed": existed,
                    "reprefilled": False,
                    "seq_len": seq_len,
                }
                if existed and src is not None:
                    out_self["prefix_sha256"] = _slot_prefix_sha(
                        src.session_token_ids, src.session_token_banks, seq_len
                    )
                return out_self
            assert src is not None
            self._ensure_slot_resident(src)
            cloned_cache = copy.deepcopy(src.cache) if src.cache is not None else None
            if cloned_cache is not None:
                enforce_no_record_past(cloned_cache)
            seq_len = int(cloned_cache.get_seq_length()) if cloned_cache is not None else 0
            if resolved_dst == resolved_src:
                cloned_banks = list(src.session_token_banks)
            else:
                cloned_banks = [
                    resolved_dst
                    if (
                        normalize_bank_key(old_b).startswith("ExoRole:")
                        or (resolved_src != BASE_BANK and old_b == resolved_src)
                    )
                    else old_b
                    for old_b in src.session_token_banks
                ]
            eff_override = (
                src.sidecar_override
                if src.sidecar_override is not None
                else (self._stock_sidecar_bank if src.use_stock_overlay else None)
            )
            fresh_child = self._new_slot_state()
            cloned_token_ids = list(src.session_token_ids)
            if resolved_dst == resolved_src:
                child_ids_tup = tuple(cloned_token_ids)
                child_banks_tup = tuple(cloned_banks)
                for src_store, dst_store in (
                    (src.snapshots, fresh_child.snapshots),
                    (src.auto_snapshots, fresh_child.auto_snapshots),
                ):
                    cloned_store = src_store.clone_store()
                    dst_store.target_device = self.device
                    for sid, snap in cloned_store._snapshots.items():
                        if (
                            snap.seq_len <= len(cloned_token_ids)
                            and (
                                not snap.session_token_ids
                                or snap.session_token_ids[: snap.seq_len]
                                == child_ids_tup[: snap.seq_len]
                            )
                            and (
                                not snap.session_token_banks
                                or snap.session_token_banks[: snap.seq_len]
                                == child_banks_tup[: snap.seq_len]
                            )
                        ):
                            dst_store._snapshots[sid] = snap
            cloned_dst = _InklingKvSlotState(
                cache=cloned_cache,
                last_logits=src.last_logits.detach().clone() if src.last_logits is not None else None,
                session_token_ids=cloned_token_ids,
                session_token_banks=cloned_banks,
                role_bank=resolved_dst,
                visit41_turn_history=[v.detach().clone() for v in src.visit41_turn_history],
                last_step_token_ids=list(src.last_step_token_ids),
                last_captured_sites=copy.deepcopy(src.last_captured_sites),
                last_captured_layers=copy.deepcopy(src.last_captured_layers),
                active_ll_matcher=src.active_ll_matcher.deep_copy() if src.active_ll_matcher is not None else None,
                active_grammar_span_key=src.active_grammar_span_key,
                utf8_decoder=src.utf8_decoder.clone(),
                snapshots=fresh_child.snapshots,
                auto_snapshots=fresh_child.auto_snapshots,
                is_paged_to_cpu=False,
                bitmask_slot_idx=fresh_child.bitmask_slot_idx,
                overlay_key=src.overlay_key,
                sidecar_override=eff_override,
                use_stock_overlay=src.use_stock_overlay,
                compiled_overlay_sha=src.compiled_overlay_sha if seq_len > 0 else None,
                phase=SlotPhase.LEASED,
            )
            self._commit_slot_lease(cloned_dst, dst_id)
            self._kv_slots[dst_id] = cloned_dst
            self._unbind_unreferenced_overlay(prev_dst_override)
            self._sync_slot_overlay_pins()
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": True,
                "reprefilled": False,
                "seq_len": seq_len,
                "prefix_sha256": _slot_prefix_sha(cloned_token_ids, cloned_banks, seq_len),
            }

        # Cross-role switch with distinct weights: rebuild `dst_slot.cache` under `resolved_dst`!
        pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            for sp in reprefill_spans:
                raw_b = sp.get("bank", "Base") if isinstance(sp, dict) else getattr(sp, "bank", "Base")
                raw_tids = sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ())
                norm_b = normalize_bank_key(raw_b)
                eff_b = (
                    resolved_dst
                    if norm_b.startswith("ExoRole:")
                    else eff_sb.resolve_bank_key(norm_b)
                )
                for tid in raw_tids or ():
                    pairs.append((eff_b, int(tid)))
        elif src is not None and src.session_token_ids:
            old_len = len(src.session_token_ids)
            old_banks = (
                list(src.session_token_banks)
                if len(src.session_token_banks) == old_len
                else [resolved_src] * old_len
            )
            for old_b, tid in zip(old_banks, src.session_token_ids):
                norm_b = normalize_bank_key(old_b)
                eff_b = (
                    resolved_dst
                    if (norm_b.startswith("ExoRole:") or (resolved_src != "Base" and old_b == resolved_src))
                    else eff_sb.resolve_bank_key(norm_b)
                )
                pairs.append((eff_b, int(tid)))

        saved_v41_hist = [v.detach().clone() for v in src.visit41_turn_history] if src is not None else []
        existed = (src is not None) or bool(reprefill_spans)
        dst = self._new_slot_state()
        dst.role_bank = resolved_dst
        dst.visit41_turn_history = saved_v41_hist
        if src is not None:
            dst.overlay_key = src.overlay_key
            dst.sidecar_override = (
                src.sidecar_override
                if src.sidecar_override is not None
                else (self._stock_sidecar_bank if src.use_stock_overlay else None)
            )
            dst.use_stock_overlay = src.use_stock_overlay
        if not pairs:
            self._kv_slots[dst_id] = dst
            self._unbind_unreferenced_overlay(prev_dst_override)
            self._sync_slot_overlay_pins()
            out_empty: dict[str, Any] = {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": existed,
                "reprefilled": False,
                "seq_len": 0,
            }
            if existed:
                out_empty["prefix_sha256"] = compute_token_pair_prefix_sha256([])
            return out_empty

        dst.cache = create_inkling_loop_cache(self.text_config, device=self.device)
        self._begin_slot_lease(dst, dst_id)
        try:
            for bank_key, chunk_ids in coalesce_bank_token_pairs(pairs):
                self._forward_tokens(bank_key, chunk_ids, slot=dst, slot_id=dst_id, sidecar_bank=eff_sb)
            dst.role_bank = resolved_dst
            self._save_auto_boundary_snapshot(dst)
            self._commit_slot_lease(dst, dst_id)
        except BaseException as exc:
            dst_ov = dst.sidecar_override
            dst.overlay_key = None
            dst.sidecar_override = None
            dst.use_stock_overlay = False
            dst.compiled_overlay_sha = None
            self._poison_slot(dst, f"clone_kv_slot_with_role failed: {exc}")
            self._unbind_unreferenced_overlay(dst_ov)
            raise

        self._kv_slots[dst_id] = dst
        self._unbind_unreferenced_overlay(prev_dst_override)
        self._sync_slot_overlay_pins()
        seq_len = int(dst.cache.get_seq_length())
        out_reprefill: dict[str, Any] = {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
            "reprefilled": True,
            "seq_len": seq_len,
        }
        if existed:
            out_reprefill["prefix_sha256"] = _slot_prefix_sha(
                dst.session_token_ids, dst.session_token_banks, seq_len
            )
        return out_reprefill

    def clone_kv_slot(
        self,
        src_slot: Any,
        dst_slot: Any,
        *,
        dst_role_bank: Any = None,
        reprefill_spans: list[dict[str, Any]] | None = None,
    ) -> Any:
        outcome = self.clone_kv_slot_with_role(
            src_slot,
            dst_slot,
            dst_role_bank=dst_role_bank,
            reprefill_spans=reprefill_spans,
        )
        if dst_role_bank is None and reprefill_spans is None:
            return bool(outcome["existed"])
        return outcome

    def drop_kv_slot(self, raw_slot: Any) -> bool:
        slot_id = _normalize_kv_slot_id(raw_slot)
        removed = self._kv_slots.pop(slot_id, None)
        if self._active_kv_slot_id == slot_id:
            self._active_kv_slot_id = "default"
        if removed is not None:
            old_override = removed.sidecar_override
            removed.cache = None
            removed.last_logits = None
            removed.active_ll_matcher = None
            removed.overlay_key = None
            removed.sidecar_override = None
            removed.use_stock_overlay = False
            removed.compiled_overlay_sha = None
            removed.snapshots.clear()
            removed.auto_snapshots.clear()
            removed.session_token_ids.clear()
            removed.session_token_banks.clear()
            removed.visit41_turn_history.clear()
            self._unbind_unreferenced_overlay(old_override)
            self._sync_slot_overlay_pins()
            return True
        return False

    def drop_kv_slots_prefix(self, prefix: str) -> list[str]:
        """Drop all `kv_slot` entries (except `'default'`) matching `prefix` and clear their snapshots."""
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError("drop_kv_slots_prefix requires a non-empty prefix")
        pfx = prefix.strip()
        matching = sorted(
            sid for sid in list(self._kv_slots.keys()) if sid != "default" and sid.startswith(pfx)
        )
        dropped: list[str] = []
        for sid in matching:
            if self.drop_kv_slot(sid):
                dropped.append(sid)
        self._sync_slot_overlay_pins()
        if dropped and getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        return dropped

    @staticmethod
    def _infer_job_slot_prefix(active_set: set[str]) -> str | None:
        if not active_set or "default" in active_set:
            return None
        prefixes: set[str] = set()
        for sid in active_set:
            if "/" in sid:
                prefixes.add(sid[: sid.index("/") + 1])
            elif "_" in sid:
                prefixes.add(sid[: sid.index("_") + 1])
            else:
                return None
        if len(prefixes) == 1:
            only = next(iter(prefixes))
            return only if len(only) > 1 else None
        return None

    def page_inactive_slots(
        self,
        active_kv_slots: list[Any] | tuple[Any, ...],
        *,
        protected_kv_slots: Iterable[Any] = (),
    ) -> dict[str, Any]:
        """Page inactive actor `48`-visit `DynamicCache` + `conv_states` to CPU RAM (`ADR-02`, `ADR-09`),
        scoping eviction to the caller's `<job_prefix>_` / `<job_prefix>/` namespace under `--jobs > 1`."""
        active_set = {_normalize_kv_slot_id(s) for s in active_kv_slots if str(s).strip()}
        protected_set = {_normalize_kv_slot_id(s) for s in protected_kv_slots if str(s).strip()}
        job_prefix = self._infer_job_slot_prefix(active_set)
        paged_to_cpu: list[str] = []
        resident_gpu: list[str] = []

        for slot_id in sorted(self._kv_slots):
            slot = self._kv_slots[slot_id]
            if slot.phase == SlotPhase.POISONED:
                continue
            if slot_id in active_set:
                self._ensure_slot_resident(slot)
                resident_gpu.append(slot_id)
                continue
            if slot_id in protected_set or (job_prefix is not None and not slot_id.startswith(job_prefix)):
                if not slot.is_paged_to_cpu:
                    resident_gpu.append(slot_id)
                continue
            move_cache_to_device(slot.cache, "cpu")
            if slot.last_logits is not None:
                slot.last_logits = slot.last_logits.to(device="cpu")
            slot.snapshots.move_to_device("cpu")
            slot.auto_snapshots.move_to_device("cpu")
            slot.is_paged_to_cpu = True
            paged_to_cpu.append(slot_id)

        return {
            "status": "inactive_slots_paged",
            "paged_to_cpu_slots": paged_to_cpu,
            "resident_gpu_slots": resident_gpu,
        }

    def reset_task_execution_state(
        self,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> None:
        eff_id, eff_slot = self._resolve_slot_and_id(slot, slot_id)
        self._assert_slot_not_poisoned(eff_slot, slot_id=eff_id)
        eff_slot.last_step_token_ids.clear()
        eff_slot.utf8_decoder.reset()
        eff_slot.active_ll_matcher = None
        eff_slot.active_grammar_span_key = None

    def reset_session(
        self,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> None:
        eff_id, eff_slot = self._resolve_slot_and_id(slot, slot_id)
        eff_slot.cache = None
        eff_slot.last_logits = None
        eff_slot.session_token_ids.clear()
        eff_slot.session_token_banks.clear()
        eff_slot.role_bank = BASE_BANK
        eff_slot.visit41_turn_history.clear()
        eff_slot.last_captured_sites.clear()
        eff_slot.last_captured_layers.clear()
        eff_slot.snapshots.clear()
        eff_slot.auto_snapshots.clear()
        eff_slot.is_paged_to_cpu = False
        eff_slot.phase = SlotPhase.IDLE_COMMITTED
        eff_slot.poison_reason = None
        old_override = eff_slot.sidecar_override
        eff_slot.overlay_key = None
        eff_slot.sidecar_override = None
        eff_slot.use_stock_overlay = False
        eff_slot.compiled_overlay_sha = None
        self._unbind_unreferenced_overlay(old_override)
        self._sync_slot_overlay_pins()
        self.reset_task_execution_state(slot=eff_slot, slot_id=eff_id)
        self.active_bank = BASE_BANK

    def close(self) -> None:
        flush_turn_anchor_states_safetensors()
        self.sidecar_bank.unbind_model()
        self._stock_sidecar_bank.unbind_model()
        for ov_bank in self._overlay_banks_by_sha.values():
            ov_bank.unbind_model()
        self._overlay_banks_by_sha.clear()
        for slot in self._kv_slots.values():
            slot.cache = None
            slot.last_logits = None
            slot.active_ll_matcher = None
            slot.overlay_key = None
            slot.sidecar_override = None
            slot.use_stock_overlay = False
            slot.compiled_overlay_sha = None
            slot.snapshots.clear()
            slot.auto_snapshots.clear()
        self._kv_slots.clear()
        gc.collect()
        if getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def _raw_token_bytes(self, tid: int) -> bytes:
        idx = int(tid)
        if idx in _SPECIAL_TOKEN_STRINGS:
            return _SPECIAL_TOKEN_STRINGS[idx].encode("utf-8")
        tok = self.tokenizer
        if isinstance(raw_map := getattr(tok, "_map", None), dict) and idx in raw_map:
            m = raw_map[idx]
            return bytes(m) if isinstance(m, (bytes, bytearray)) else str(m).encode("utf-8")
        if (
            isinstance(raw_tokens := getattr(tok, "tokens", None), (list, tuple))
            and 0 <= idx < len(raw_tokens)
            and isinstance(raw_tokens[idx], (bytes, bytearray))
        ):
            return bytes(raw_tokens[idx])
        if self.ll_tokenizer is not None and hasattr(self.ll_tokenizer, "decode_bytes"):
            return bytes(self.ll_tokenizer.decode_bytes([idx]))
        if hasattr(tok, "convert_ids_to_tokens") and (p := tok.convert_ids_to_tokens(idx)):
            if isinstance(p, (bytes, bytearray)):
                return bytes(p)
            if isinstance(p, str) and all(ch in _GPT2_UNICODE_TO_BYTE for ch in p):
                return bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in p)
        try:
            return str(tok.decode([idx], skip_special_tokens=False, clean_up_tokenization_spaces=False)).encode("utf-8")
        except TypeError:
            return str(tok.decode([idx], skip_special_tokens=False)).encode("utf-8")

    def decode_single_token_piece(self, tid: int) -> str:
        if int(tid) in _SPECIAL_TOKEN_STRINGS:
            return _SPECIAL_TOKEN_STRINGS[int(tid)]
        return self._raw_token_bytes(int(tid)).decode("utf-8", errors="replace")

    def top_competitor_token_ids(
        self,
        k: int = 2,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
    ) -> list[int]:
        _, eff_slot = self._resolve_slot_and_id(slot, slot_id)
        if eff_slot.last_logits is None or int(k) <= 0:
            return []
        limit = min(int(eff_slot.last_logits.shape[-1]), self.unpadded_vocab_size)
        k_eff = min(int(k), limit)
        if k_eff <= 0:
            return []
        vec = eff_slot.last_logits[:limit].detach().float()
        return [int(t) for t in self.torch.topk(vec, k_eff).indices.cpu().tolist()]

    def _record_forwarded_tokens(self, slot: _InklingKvSlotState, resolved_bank: str, ids: list[int]) -> None:
        slot.session_token_ids.extend(ids)
        slot.session_token_banks.extend([resolved_bank] * len(ids))
        if resolved_bank.startswith("ExoRole:"):
            slot.role_bank = resolved_bank

    def _forward_tokens(
        self,
        bank: Any,
        ids: list[int],
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        sidecar_bank: VisitStepSidecarBank | None = None,
        record_tokens: bool = True,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
        active_thinking: bool = False,
        deflator: GpuVisit41DeflationStepper | None = None,
        deflator_last_token_only: bool = False,
        observe_passive_v41: bool = False,
        clause_token_spans: list[tuple[int, int]] | None = None,
        clause_mass_acc: list[float] | Any | None = None,
        anchor_site_steps: list[int] | None = None,
        anchor_out: dict[str, Any] | None = None,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        if not ids:
            return {}, {}
        eff_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        try:
            self._check_slot_cancelled(eff_slot_id)

            eff_sb = (
                sidecar_bank
                if sidecar_bank is not None
                else self._effective_sidecar_bank_for_slot(slot)
            )
            resolved_bank = eff_sb.resolve_bank_key(bank)
            chunk_sz = max(1, int(getattr(self, "prefill_chunk_tokens", PREFILL_CHUNK_TOKENS)))
            if len(ids) > chunk_sz and deflator is None:
                chunks = [ids[off : off + chunk_sz] for off in range(0, len(ids), chunk_sz)]
                last_cs: dict[str, dict[str, list[float]]] = {}
                last_cl: dict[str, dict[str, list[float]]] = {}
                for c_idx, sub_ids in enumerate(chunks):
                    is_last_chunk = c_idx == len(chunks) - 1
                    cs, cl = self._forward_tokens(
                        resolved_bank,
                        sub_ids,
                        slot=slot,
                        slot_id=eff_slot_id,
                        sidecar_bank=eff_sb,
                        record_tokens=record_tokens,
                        capture_sites=capture_sites if is_last_chunk else None,
                        capture_layers=capture_layers if is_last_chunk else None,
                        capture_residual=capture_residual,
                        active_thinking=active_thinking,
                        deflator=None,
                        deflator_last_token_only=deflator_last_token_only,
                        observe_passive_v41=observe_passive_v41 if is_last_chunk else False,
                        clause_token_spans=clause_token_spans,
                        clause_mass_acc=clause_mass_acc,
                        anchor_site_steps=anchor_site_steps if is_last_chunk else None,
                        anchor_out=anchor_out if is_last_chunk else None,
                    )
                    if is_last_chunk:
                        last_cs, last_cl = cs, cl
                    else:
                        if self._inter_chunk_yield_hook is not None:
                            self._inter_chunk_yield_hook(eff_slot_id)
                        self._check_slot_cancelled(eff_slot_id)
                return last_cs, last_cl

            if slot.cache is None:
                slot.cache = create_inkling_loop_cache(self.text_config, device=self.device)
            else:
                upgrade_inkling_cache_inplace(slot.cache, self.text_config, device=self.device)
            enforce_no_record_past(slot.cache)

            self.active_bank = resolved_bank

            site_targets: dict[int, str] = {}
            if capture_sites:
                for coord in capture_sites:
                    site_targets[coord_to_visit_step(coord, self.topology)] = coord.to_canonical_wire_key()
            layer_targets: dict[int, str] = {}
            if capture_layers:
                for lid in capture_layers:
                    if 0 <= int(lid) < self.topology.total_physical_layers:
                        v_s = coord_to_visit_step(LoopSiteKey(layer=int(lid), visit=0), self.topology)
                        layer_targets[v_s] = str(int(lid))

            anc_pos_map: dict[int, int] | None = None
            anc_z_buf: Any = None
            anc_h_buf: Any = None
            anc_r_ids_buf: Any = None
            anc_r_w_buf: Any = None
            if anchor_site_steps and anchor_out is not None:
                n_anc_steps = len(anchor_site_steps)
                anc_pos_map = {int(s): i for i, s in enumerate(anchor_site_steps)}
                anc_z_buf = self.torch.empty(
                    (n_anc_steps, self.d_model), dtype=self.torch.bfloat16, device=self.device
                )
                anc_h_buf = self.torch.empty(
                    (n_anc_steps, self.d_model), dtype=self.torch.bfloat16, device=self.device
                )
                anc_r_ids_buf = self.torch.full(
                    (n_anc_steps, 8), 255, dtype=self.torch.int32, device=self.device
                )
                anc_r_w_buf = self.torch.zeros(
                    (n_anc_steps, 8), dtype=self.torch.float32, device=self.device
                )

            captured_sites_out: dict[str, dict[str, list[float]]] = {}
            captured_layers_out: dict[str, dict[str, list[float]]] = {}
            has_deflator = deflator is not None and active_thinking
            has_passive_v41 = deflator is not None and observe_passive_v41 and not has_deflator
            total_steps = self.topology.total_visit_steps
            s_len = len(ids)
            past_seen = int(slot.cache.get_seq_length())

            def _vec_last(t: Any) -> list[float]:
                return [float(x) for x in t[0, -1].detach().to("cpu", dtype=self.torch.float32).tolist()]

            with self.torch.no_grad():
                input_ids = (
                    self.torch.full((1, 1), int(ids[0]), dtype=self.torch.long, device=self.device)
                    if s_len == 1
                    else self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
                )
                if (
                    s_len > 1
                    and not eff_sb.has_active_sidecar(resolved_bank)
                    and not site_targets
                    and not layer_targets
                    and not has_deflator
                    and not has_passive_v41
                    and not clause_token_spans
                    and anc_pos_map is None
                ):
                    out = run_48_visit_pass(
                        self.model,
                        input_ids,
                        cache=slot.cache,
                        use_cache=True,
                        logits_to_keep=1,
                        slice_final_to_keep=True,
                        return_logits=True,
                        embed_overlay_fn=eff_sb.embed_overlay_fn,
                        unembed_overlay_fn=eff_sb.unembed_overlay_fn,
                        topology=self.topology,
                    )
                    assert out.logits is not None
                    new_seq_len = int(slot.cache.get_seq_length())
                    if new_seq_len != past_seen + s_len:
                        raise RuntimeError(
                            f"Cache sequence length mismatch after _forward_tokens on slot {eff_slot_id!r}: "
                            f"expected {past_seen + s_len}, observed {new_seq_len}"
                        )
                    slot.last_logits = out.logits[0, -1, :].detach().float()
                    self._record_slot_overlay_forward(slot, eff_sb, prior_seq_len=past_seen)
                    if record_tokens:
                        self._record_forwarded_tokens(slot, resolved_bank, ids)
                    return {}, {}

                pos_ids = (
                    self.torch.full((1, 1), past_seen, dtype=self.torch.long, device=self.device)
                    if s_len == 1
                    else (self.torch.arange(s_len, device=self.device, dtype=self.torch.long) + past_seen).unsqueeze(0)
                )

                def _attn_1tok(ctx: VisitCallContext, q_in: Any, k_in: Any, v_in: Any) -> Any:
                    return self.decode_kernels.forward_layer_attn_and_post_conv_1tok(
                        ctx.decoder_layer, q_in, k_in, v_in, ctx.position_ids, slot.cache, ctx.cache_layer_idx
                    )

                def _post_mlp_1tok(ctx: VisitCallContext, mlp_out: Any) -> Any:
                    return self.decode_kernels.forward_post_mlp_conv_1tok(
                        ctx.decoder_layer, mlp_out, slot.cache, ctx.cache_layer_idx
                    )

                def _sidecar_hook(v_step: int, _layer_idx: int, post_mlp: Any, z_pre: Any) -> Any:
                    return eff_sb.apply_visit_step(
                        resolved_bank, v_step, post_mlp, pre_mlp_input=z_pre
                    )

                def _execute_engine_visit(ctx: VisitCallContext) -> LayerVisitResult:
                    want_r = anc_pos_map is not None and ctx.visit_idx in anc_pos_map
                    v_res = execute_visit_subblocks(
                        ctx,
                        attn_and_post_conv_fn=_attn_1tok if s_len == 1 else None,
                        post_mlp_conv_fn=_post_mlp_1tok if s_len == 1 else None,
                        post_mlp_hook=_sidecar_hook,
                        capture_router=want_r,
                    )
                    v_step = ctx.visit_idx
                    h_out = v_res.hidden_states
                    z_pre = v_res.mlp_in
                    assert z_pre is not None

                    if (
                        v_step == total_steps - 1
                        and clause_token_spans
                        and clause_mass_acc is not None
                        and v_res.q_in is not None
                    ):
                        compute_l23_post_sink_clause_mass_step(
                            ctx.decoder_layer.self_attn,
                            v_res.q_in,
                            ctx.position_ids,
                            slot.cache.layers[ctx.cache_layer_idx].keys,
                            clause_token_spans,
                            clause_mass_acc,
                        )

                    if has_deflator and deflator is not None and v_step == deflator.target_visit:
                        if s_len > 1 and deflator_last_token_only:
                            upd_tail = deflator.step_visit(
                                v_step,
                                h_out[:, -1:, :],
                                active_thinking=True,
                                track_intra_step=False,
                            )
                            if upd_tail is not h_out[:, -1:, :]:
                                h_out = h_out.clone()
                                h_out[:, -1:, :] = upd_tail
                        else:
                            h_out = deflator.step_visit(
                                v_step,
                                h_out,
                                active_thinking=True,
                                track_intra_step=not deflator_last_token_only,
                            )
                        v_res.hidden_states = h_out
                    elif has_passive_v41 and deflator is not None and v_step == deflator.target_visit:
                        deflator.observe_passive_turn_vector(h_out[:, -1:, :])

                    if v_step in site_targets or v_step in layer_targets:
                        rec: dict[str, list[float]] = {"pre_mlp": _vec_last(z_pre)}
                        if capture_residual:
                            rec["residual"] = _vec_last(h_out)
                        if v_step in site_targets:
                            captured_sites_out[site_targets[v_step]] = rec
                        if v_step in layer_targets:
                            captured_layers_out[layer_targets[v_step]] = dict(rec)

                    if anc_pos_map is not None and v_step in anc_pos_map:
                        anc_idx = anc_pos_map[v_step]
                        anc_z_buf[anc_idx].copy_(z_pre[0, -1].detach().to(dtype=self.torch.bfloat16))
                        anc_h_buf[anc_idx].copy_(h_out[0, -1].detach().to(dtype=self.torch.bfloat16))
                        if v_res.router_indices is not None and v_res.router_weights is not None:
                            ri_last = v_res.router_indices.view(s_len, -1)[-1]
                            rw_last = v_res.router_weights.view(s_len, -1)[-1]
                            k_cp = min(8, int(ri_last.shape[0]))
                            anc_r_ids_buf[anc_idx, :k_cp].copy_(ri_last[:k_cp].to(dtype=self.torch.int32))
                            anc_r_w_buf[anc_idx, :k_cp].copy_(rw_last[:k_cp].to(dtype=self.torch.float32))

                    return v_res

                pass_out = run_48_visit_pass(
                    self.model,
                    input_ids,
                    position_ids=pos_ids,
                    cache=slot.cache,
                    use_cache=True,
                    logits_to_keep=1,
                    slice_final_to_keep=True,
                    return_logits=True,
                    layer_executor=_execute_engine_visit,
                    build_hf_masks=(s_len > 1),
                    embed_overlay_fn=eff_sb.embed_overlay_fn,
                    unembed_overlay_fn=eff_sb.unembed_overlay_fn,
                    topology=self.topology,
                )
                assert pass_out.logits is not None
                new_seq_len = int(slot.cache.get_seq_length())
                if new_seq_len != past_seen + s_len:
                    raise RuntimeError(
                        f"Cache sequence length mismatch after _forward_tokens on slot {eff_slot_id!r}: "
                        f"expected {past_seen + s_len}, observed {new_seq_len}"
                    )
                slot.last_logits = pass_out.logits[0, -1, :].detach().float()
                self._record_slot_overlay_forward(slot, eff_sb, prior_seq_len=past_seen)
                if record_tokens:
                    self._record_forwarded_tokens(slot, resolved_bank, ids)

            if anchor_out is not None and anc_z_buf is not None and anc_h_buf is not None:
                if bool(anchor_out.get("_keep_on_device", False)):
                    anchor_out["mlp_in"] = anc_z_buf
                    anchor_out["resid_post"] = anc_h_buf
                    anchor_out["router_ids"] = anc_r_ids_buf
                    anchor_out["router_weights"] = anc_r_w_buf
                else:
                    anchor_out["mlp_in"] = anc_z_buf.to(device="cpu")
                    anchor_out["resid_post"] = anc_h_buf.to(device="cpu")
                    anchor_out["router_ids"] = anc_r_ids_buf.to(device="cpu")
                    anchor_out["router_weights"] = anc_r_w_buf.to(device="cpu")
            slot.last_captured_sites = dict(captured_sites_out)
            slot.last_captured_layers = dict(captured_layers_out)
            return captured_sites_out, captured_layers_out
        except BaseException as exc:
            self._poison_slot(slot, f"_forward_tokens failed: {exc}")
            raise

    def prefill(
        self,
        bank: Any,
        _pen: str = "HarnessPen",
        text: str = "",
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        sidecar_bank: VisitStepSidecarBank | None = None,
        cartridge_overlay: str | None = None,
        use_stock_overlay: bool = False,
        reset_kv: bool = False,
        token_batches: list[list[int]] | None = None,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[list[int], dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        del _pen
        cur_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        do_reset = bool(reset_kv)
        if not do_reset:
            self._assert_slot_not_poisoned(slot, slot_id=cur_slot_id)
        if sidecar_bank is None and (cartridge_overlay is not None or bool(use_stock_overlay)):
            sidecar_bank = self.resolve_slot_sidecar_bank(
                slot,
                req={
                    "cartridge_overlay": cartridge_overlay,
                    "use_stock_overlay": bool(use_stock_overlay),
                },
            )

        if token_batches is not None and len(token_batches) > 0:
            batches = [[int(t) for t in batch] for batch in token_batches]
        elif text:
            batches = [tokenize_tml_v0_wire_text(text, self.plain_codec)]
        else:
            batches = []

        eff_sb = (
            sidecar_bank
            if sidecar_bank is not None
            else self._effective_sidecar_bank_for_slot(slot)
        )
        resolved_b = eff_sb.resolve_bank_key(bank)
        self._begin_slot_lease(slot, cur_slot_id, allow_poisoned_recovery=do_reset)
        try:
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None
            slot.utf8_decoder.reset()
            if do_reset:
                slot.cache = None
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                slot.role_bank = BASE_BANK
                slot.visit41_turn_history.clear()
                slot.last_step_token_ids.clear()
                slot.last_captured_sites.clear()
                slot.last_captured_layers.clear()
                slot.snapshots.clear()
                slot.auto_snapshots.clear()
                slot.compiled_overlay_sha = None
                slot.poison_reason = None

            forwarded: list[int] = []
            cap_sites: dict[str, dict[str, list[float]]] = {}
            cap_layers: dict[str, dict[str, list[float]]] = {}
            non_empty_batches = [b for b in batches if b]
            for idx, batch in enumerate(non_empty_batches):
                is_last = idx == len(non_empty_batches) - 1
                cs, cl = self._forward_tokens(
                    resolved_b,
                    batch,
                    slot=slot,
                    slot_id=cur_slot_id,
                    sidecar_bank=eff_sb,
                    capture_sites=capture_sites if is_last else None,
                    capture_layers=capture_layers if is_last else None,
                    capture_residual=capture_residual,
                )
                forwarded.extend(batch)
                if is_last:
                    cap_sites, cap_layers = cs, cl
            if non_empty_batches:
                self._save_auto_boundary_snapshot(slot)
            self._commit_slot_lease(slot, cur_slot_id)
            return forwarded, cap_sites, cap_layers
        except BaseException as exc:
            self._poison_slot(slot, f"prefill failed: {exc}")
            raise

    def _sample_from_logits(
        self,
        logits_1d: Any,
        *,
        temperature: float | None = None,
        min_p: float | None = None,
        top_p: float | None = None,
        generator: Any = None,
        empty_error: str | None = None,
    ) -> int:
        return sample_next_token(
            logits_1d,
            temperature=temperature,
            min_p=min_p,
            top_p=top_p,
            generator=generator,
            empty_error=empty_error,
        )

    def sample_token(
        self,
        bank: Any,
        _pen: str = "PayloadPen",
        phase: str = "PayloadBody",
        allowed_token_ids: list[int] | None = None,
        grammar_spec: dict[str, Any] | str | None = None,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        temperature: float | None = None,
        min_p: float | None = None,
        top_p: float | None = None,
    ) -> tuple[int, str]:
        del _pen
        cur_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        self._assert_slot_not_poisoned(slot, slot_id=cur_slot_id)
        if slot.last_logits is None:
            raise RuntimeError("sample_token called before any prefill")
        bank_key = normalize_bank_key(bank)
        cur_span_key = (bank_key, str(phase))
        if cur_span_key != slot.active_grammar_span_key:
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = cur_span_key
        if grammar_spec is not None:
            slot.active_ll_matcher = self.grammar_cache.acquire_matcher(grammar_spec)

        logits = slot.last_logits.detach().float().clone()
        if slot.active_ll_matcher is not None:
            self.bitmask_buffer.apply_matcher_mask_inplace(
                slot.active_ll_matcher,
                logits,
                legal_stop_token_ids=(min(TOK_END_MESSAGE, self.unpadded_vocab_size - 1),),
                slot_idx=slot.bitmask_slot_idx,
            )
        elif allowed_token_ids is not None:
            valid = [int(t) for t in allowed_token_ids if 0 <= int(t) < int(logits.shape[-1])]
            if not valid:
                raise ValueError("Empty allowed_token_ids after vocabulary bounds filtering")
            masked = logits.clone().fill_(float("-inf"))
            for t in valid:
                masked[t] = logits[t]
            logits = masked

        next_tid = self._sample_from_logits(
            logits, temperature=temperature, min_p=min_p, top_p=top_p
        )
        if slot.active_ll_matcher is not None and next_tid < self.natural_vocab_limit:
            if not slot.active_ll_matcher.consume_token(next_tid):
                err = slot.active_ll_matcher.get_error()
                slot.active_ll_matcher = None
                slot.utf8_decoder.reset()
                raise RuntimeError(f"llguidance matcher rejected token {next_tid}: {err}")
            if slot.active_ll_matcher.is_stopped():
                slot.active_ll_matcher = None
        piece = slot.utf8_decoder.push_token_bytes(self._raw_token_bytes(next_tid), final=False)
        slot.last_step_token_ids = [next_tid]
        return next_tid, piece

    def consume_token(
        self,
        bank: Any,
        token_id: int,
        *,
        slot: _InklingKvSlotState | None = None,
        slot_id: str | None = None,
        sidecar_bank: VisitStepSidecarBank | None = None,
        cartridge_overlay: str | None = None,
        use_stock_overlay: bool = False,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        cur_slot_id, slot = self._resolve_slot_and_id(slot, slot_id)
        self._assert_slot_not_poisoned(slot, slot_id=cur_slot_id)
        if sidecar_bank is None and (cartridge_overlay is not None or bool(use_stock_overlay)):
            sidecar_bank = self.resolve_slot_sidecar_bank(
                slot,
                req={
                    "cartridge_overlay": cartridge_overlay,
                    "use_stock_overlay": bool(use_stock_overlay),
                },
            )
        tid = int(token_id)
        if slot.active_ll_matcher is not None and tid < self.natural_vocab_limit:
            if not slot.active_ll_matcher.consume_token(tid):
                err = slot.active_ll_matcher.get_error()
                slot.active_ll_matcher = None
                slot.utf8_decoder.reset()
                raise ValueError(f"llguidance matcher rejected token {tid}: {err}")
            if slot.active_ll_matcher.is_stopped():
                slot.active_ll_matcher = None
        eff_sb = (
            sidecar_bank
            if sidecar_bank is not None
            else self._effective_sidecar_bank_for_slot(slot)
        )
        resolved_b = eff_sb.resolve_bank_key(bank)
        self._begin_slot_lease(slot, cur_slot_id)
        try:
            cs, cl = self._forward_tokens(
                resolved_b,
                [tid],
                slot=slot,
                slot_id=cur_slot_id,
                sidecar_bank=eff_sb,
                capture_sites=capture_sites,
                capture_layers=capture_layers,
                capture_residual=capture_residual,
            )
            self._commit_slot_lease(slot, cur_slot_id)
            return cs, cl
        except BaseException as exc:
            self._poison_slot(slot, f"consume_token failed: {exc}")
            raise

    def _parse_exo_isa_branch(self, raw_b: dict[str, Any]) -> ParsedExoIsaBranchSpec:
        if not isinstance(raw_b, dict):
            raise ValueError("ExoIsaBranchSpec entry must be a JSON object")
        ch = str(raw_b.get("channel", "")).strip().lower()
        if ch not in EXO_CHANNEL_TOKEN_IDS:
            raise ValueError(f"Unsupported ExoChannel {raw_b.get('channel')!r}")
        raw_gear = raw_b.get("plan_gear_shift")
        gear_spec: ParsedPlanGearShiftSpec | None = None
        if raw_gear is not None:
            if not isinstance(raw_gear, dict):
                raise ValueError("plan_gear_shift must be an object or null")
            gear_spec = ParsedPlanGearShiftSpec(
                plan_bank=normalize_bank_key(raw_gear.get("plan_bank", f"ExoPlan:{ch}")),
                section_header_markdown=str(raw_gear.get("section_header_markdown", "")),
                max_plan_tokens=max(0, int(raw_gear.get("max_plan_tokens", 512))),
                arm_visit41_deflator=bool(raw_gear.get("arm_visit41_deflator", False)),
            )
        hud_raw = raw_b.get("prefill_hud_text")
        hud_text = str(hud_raw) if hud_raw is not None and str(hud_raw) != "" else None
        return ParsedExoIsaBranchSpec(
            channel=ch,
            token_id=EXO_CHANNEL_TOKEN_IDS[ch],
            token_str=EXO_CHANNEL_TOKEN_STRINGS[ch],
            plan_gear_shift=gear_spec,
            payload_bank=normalize_bank_key(raw_b.get("payload_bank", f"ExoPayload:{ch}")),
            payload_grammar=raw_b.get("payload_grammar", "Unconstrained"),
            max_payload_tokens=max(1, int(raw_b.get("max_payload_tokens", 4096))),
            prefill_hud_text=hud_text,
        )

    def _guard_exo_isa_branches_ready(
        self,
        branches: list[ParsedExoIsaBranchSpec] | tuple[ParsedExoIsaBranchSpec, ...],
        *,
        allow_unpatched_override: bool = False,
        sidecar_bank: VisitStepSidecarBank | None = None,
    ) -> None:
        """Guard against running `ExoChannel` ISA branches (`200_039..200_056`) on an unpatched
        `<|unused_200050|>` checkpoint without mounted `vocab_patches` (`Alpha P1-4`)."""
        if bool(allow_unpatched_override) or bool(getattr(self, "allow_unpatched_exo_isa", False)):
            return
        if not any(200_039 <= int(b.token_id) <= 200_056 for b in branches):
            return
        eff_sb = sidecar_bank if sidecar_bank is not None else self.sidecar_bank
        if bool(getattr(eff_sb, "vocab_patches", None)):
            return
        if _tokenizer_has_unpatched_exo_isa(self.tokenizer):
            raise RuntimeError(
                "Refusing to run ExoChannel ISA branches (200_039..200_056) on an unpatched checkpoint "
                "whose tokenizer still maps 200_050 to '<|unused_200050|>' without mounted vocab_patches "
                "(mount an Exo cartridge with vocab_patches, use a patched Exo checkpoint, or pass "
                "allow_unpatched_exo_isa=True)."
            )

    def generate_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Execute Option C (`2`-token lookahead + intra-CoT `## {Op} Plan` gear-shift) `15`-token ISA turn (`ADR-01`, `ADR-06`, `ADR-08`)."""
        return self.step_batcher.run_single_span(req, kv_slot=kv_slot)

    def generate_span_batch(
        self,
        specs: list[dict[str, Any]],
        *,
        kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Execute concurrent `[B, 1, D]` subblock-split Option C turns across `specs` (`D4`)."""
        return self.step_batcher.generate_span_batch(specs, default_kv_slot=kv_slot)

    def generate_deflated_siblings(
        self,
        req: dict[str, Any],
        *,
        kv_slot: str = "default",
    ) -> dict[str, Any]:
        """Execute two-stage `GenerateDeflatedSiblings` (`ADR-03`, `ADR-10`, `D1`, `D4`, `D5`)."""
        return self.step_batcher.generate_deflated_siblings(req, default_kv_slot=kv_slot)

    def replay_from_snapshot(
        self,
        req: dict[str, Any],
        *,
        kv_slot: str = "default",
        expected_prefix_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Restore `snapshot_id` (`O(1)` `.narrow(-2, 0, seq_len)` when `omit_kv=True` and Global KV is
        intact, or verified `expected_prefix_sha256` prefix recompute when evicted) and chunk-prefill
        `suffix_spans` (`ADR-08`). Never falls back on token length alone when a snapshot is missing."""
        norm_slot_id, slot = self._resolve_slot_and_id(slot_id=kv_slot)
        was_poisoned = slot.phase == SlotPhase.POISONED
        snapshot_id = str(req["snapshot_id"])
        raw_expected = req.get("prefix_unchanged_tokens")
        if raw_expected is not None and int(raw_expected) < 0:
            raise ValueError("prefix_unchanged_tokens must be >= 0")

        raw_sha = expected_prefix_sha256 if expected_prefix_sha256 is not None else req.get("expected_prefix_sha256")
        expected_sha: str | None = validate_sha256_hex(str(raw_sha)) if raw_sha is not None else None

        stored_snap = slot.snapshots.get(snapshot_id)
        snap_pairs: list[tuple[str, int]] = []
        old_pairs: list[tuple[str, int]] = []
        if stored_snap is not None:
            expected_prefix = stored_snap.seq_len
            if raw_expected is not None and int(raw_expected) != expected_prefix:
                raise ValueError(
                    f"ReplayFromSnapshot prefix_unchanged_tokens ({int(raw_expected)}) != snapshot {snapshot_id!r} seq_len ({expected_prefix})"
                )
            snap_banks = (
                list(stored_snap.session_token_banks)
                if len(stored_snap.session_token_banks) == len(stored_snap.session_token_ids)
                else [BASE_BANK] * len(stored_snap.session_token_ids)
            )
            snap_pairs = list(zip(snap_banks, stored_snap.session_token_ids))
            if expected_sha is not None:
                actual_sha = compute_token_pair_prefix_sha256(snap_pairs[:expected_prefix])
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"snapshot_prefix_sha256_mismatch: snapshot {snapshot_id!r} prefix[0:{expected_prefix}] "
                        f"sha256={actual_sha} != expected {expected_sha}"
                    )
        elif was_poisoned:
            if raw_expected is not None and int(raw_expected) == 0:
                if expected_sha is not None:
                    empty_sha = compute_token_pair_prefix_sha256([])
                    if empty_sha != expected_sha:
                        raise ValueError(
                            f"snapshot_evicted_or_prefix_diverged: snapshot {snapshot_id!r} evicted/missing and "
                            f"prefix[0:0] sha256={empty_sha} != expected {expected_sha}"
                        )
                expected_prefix = 0
            else:
                raise RuntimeError(format_poisoned_slot_error(norm_slot_id, slot.poison_reason))
        else:
            old_len = len(slot.session_token_ids)
            old_banks = (
                list(slot.session_token_banks)
                if len(slot.session_token_banks) == old_len
                else [BASE_BANK] * old_len
            )
            old_pairs = list(zip(old_banks, slot.session_token_ids))
            if expected_sha is None or raw_expected is None or not (0 <= int(raw_expected) <= len(old_pairs)):
                raise ValueError(
                    f"snapshot_evicted_or_prefix_diverged: snapshot_evicted_or_missing for {snapshot_id!r} "
                    f"(prefix_unchanged_tokens={raw_expected!r}, live_tokens={old_len}, "
                    f"expected_prefix_sha256={'present' if expected_sha is not None else 'missing'})"
                )
            expected_prefix = int(raw_expected)
            actual_old_sha = compute_token_pair_prefix_sha256(old_pairs[:expected_prefix])
            if actual_old_sha != expected_sha:
                raise ValueError(
                    f"snapshot_evicted_or_prefix_diverged: snapshot {snapshot_id!r} evicted/missing and live "
                    f"prefix[0:{expected_prefix}] sha256={actual_old_sha} != expected {expected_sha}"
                )

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req)
        raw_spans = req.get("suffix_spans") or []
        coalesced: list[tuple[str, list[int]]] = []
        replayed_suffix_tokens = 0
        for sp in raw_spans:
            tids = [int(t) for t in (sp.get("token_ids") or [])]
            if not tids:
                continue
            replayed_suffix_tokens += len(tids)
            resolved_b = eff_sb.resolve_bank_key(sp.get("bank", "Base"))
            if coalesced and coalesced[-1][0] == resolved_b:
                coalesced[-1][1].extend(tids)
            else:
                coalesced.append((resolved_b, list(tids)))

        self._begin_slot_lease(slot, norm_slot_id, allow_poisoned_recovery=True)
        try:
            if stored_snap is not None:
                if not was_poisoned and slot.snapshots.can_restore_in_place(stored_snap, slot):
                    restored_len = slot.snapshots.restore_snapshot(snapshot_id, slot)
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                else:
                    slot.cache = create_inkling_loop_cache(self.text_config, device=self.device)
                    slot.last_logits = None
                    slot.session_token_ids.clear()
                    slot.session_token_banks.clear()
                    slot.compiled_overlay_sha = None
                    slot.role_bank = str(stored_snap.role_bank)
                    slot.visit41_turn_history = [v.detach().clone() for v in stored_snap.visit41_turn_history]
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                    for b_key, c_ids in coalesce_bank_token_pairs(snap_pairs[:expected_prefix]):
                        self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                    restored_len = expected_prefix
            elif was_poisoned:
                slot.cache = create_inkling_loop_cache(self.text_config, device=self.device)
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                slot.compiled_overlay_sha = None
                slot.visit41_turn_history.clear()
                slot.active_ll_matcher = None
                slot.active_grammar_span_key = None
                slot.utf8_decoder.reset()
                restored_len = 0
            else:
                old_len = len(old_pairs)
                if (
                    expected_prefix == old_len
                    and slot.cache is not None
                    and int(slot.cache.get_seq_length()) == expected_prefix
                ):
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                    restored_len = expected_prefix
                else:
                    best_snap = self._find_best_prefix_snapshot(slot, expected_prefix)
                    if best_snap is not None:
                        slot.snapshots.restore_snapshot_object(best_snap, slot)
                        start_idx = best_snap.seq_len
                    else:
                        slot.cache = create_inkling_loop_cache(self.text_config, device=self.device)
                        slot.last_logits = None
                        slot.session_token_ids.clear()
                        slot.session_token_banks.clear()
                        slot.compiled_overlay_sha = None
                        if expected_prefix == 0:
                            slot.visit41_turn_history.clear()
                        start_idx = 0
                    slot.active_ll_matcher = None
                    slot.active_grammar_span_key = None
                    slot.utf8_decoder.reset()
                    if start_idx < expected_prefix:
                        for b_key, c_ids in coalesce_bank_token_pairs(old_pairs[start_idx:expected_prefix]):
                            self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                    restored_len = expected_prefix

            for bank_key, chunk_ids in coalesced:
                self._forward_tokens(bank_key, chunk_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)

            self._save_auto_boundary_snapshot(slot)
            seq_len_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            post_snap = req.get("save_post_replay_snapshot")
            if post_snap is not None and str(post_snap).strip():
                slot.snapshots.save_snapshot(str(post_snap), slot)
            self._commit_slot_lease(slot, norm_slot_id)
            return {
                "status": "replayed_from_snapshot",
                "snapshot_id": snapshot_id,
                "prefix_unchanged_tokens": restored_len,
                "replayed_suffix_tokens": replayed_suffix_tokens,
                "seq_len_after": seq_len_after,
            }
        except BaseException as exc:
            self._poison_slot(slot, f"replay_from_snapshot failed: {exc}")
            raise

    def replay_deflated_turn(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Replay a previously committed deflated sibling turn with its exact per-lane `Visit-41`
        `ExoDeflatedTurnInterventionSpec` (`B1` cold-replay KV/`ShortConv`/logit equivalence)."""
        norm_slot_id, slot = self._resolve_slot_and_id(slot_id=kv_slot)
        self._assert_slot_not_poisoned(slot, slot_id=norm_slot_id)
        cancel_fn = getattr(self, "_check_slot_cancelled", None)
        if callable(cancel_fn):
            cancel_fn(norm_slot_id)

        raw_interv = req.get("intervention")
        if not isinstance(raw_interv, dict):
            raise ValueError("replay_deflated_turn requires an 'intervention' object")

        arm_raw = str(raw_interv.get("arm", "deflated")).strip().lower()
        if arm_raw in ("deflated", "active"):
            arm_mode = "deflated"
        elif arm_raw == "random":
            arm_mode = "random"
        elif arm_raw in ("sham_deflate", "sham"):
            arm_mode = "sham_deflate"
        else:
            raise ValueError(f"Unsupported intervention.arm {arm_raw!r}")

        gamma = float(raw_interv.get("gamma", 1.0))
        if not math.isfinite(gamma) or gamma > 2.0:
            raise ValueError(f"intervention.gamma ({gamma}) must be finite and <= 2.0")
        if arm_mode in ("random", "sham_deflate"):
            if gamma < 0.0:
                raise ValueError(f"intervention.gamma ({gamma}) must be >= 0.0 for {arm_mode}")
        elif gamma <= 0.0:
            raise ValueError(f"intervention.gamma ({gamma}) must be > 0.0 for {arm_mode}")

        raw_basis_rows = raw_interv.get("lane_basis_vectors") or []
        if not isinstance(raw_basis_rows, list):
            raise ValueError("intervention.lane_basis_vectors must be a list of float32 rows")
        for idx_r, row in enumerate(raw_basis_rows):
            if not isinstance(row, (list, tuple)) or len(row) != self.d_model:
                raise ValueError(
                    f"intervention.lane_basis_vectors[{idx_r}] length must equal d_model={self.d_model}"
                )
            if any(not math.isfinite(float(v)) for v in row):
                raise ValueError(f"intervention.lane_basis_vectors[{idx_r}] contains non-finite float")

        expected_basis_sha = str(raw_interv.get("lane_basis_sha256", "")).strip().lower()
        computed_basis_sha = compute_lane_basis_sha256(raw_basis_rows)
        if expected_basis_sha != computed_basis_sha:
            raise ValueError(
                f"intervention.lane_basis_sha256 ({expected_basis_sha!r}) != computed ({computed_basis_sha!r})"
            )

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req)
        raw_spans = req.get("spans") or []
        turn_pairs: list[tuple[str, int]] = []
        for sp in raw_spans:
            resolved_b = eff_sb.resolve_bank_key(sp.get("bank", BASE_BANK))
            for tid in sp.get("token_ids") or ():
                turn_pairs.append((resolved_b, int(tid)))

        raw_windows = raw_interv.get("active_token_windows") or []
        active_windows: list[tuple[int, int]] = []
        for win in raw_windows:
            if not isinstance(win, (list, tuple)) or len(win) != 2:
                raise ValueError(f"Invalid active_token_windows entry {win!r}")
            w_lo, w_hi = int(win[0]), int(win[1])
            if w_lo < 0 or w_hi <= w_lo or w_hi > len(turn_pairs):
                raise ValueError(
                    f"Invalid active_token_windows bounds ({w_lo}, {w_hi}) for turn length {len(turn_pairs)}"
                )
            active_windows.append((w_lo, w_hi))
        active_windows.sort(key=lambda w: w[0])
        window_starts = {w_lo: w_hi for w_lo, w_hi in active_windows}
        active_indices = {idx for w_lo, w_hi in active_windows for idx in range(w_lo, w_hi)}

        prior_v41_hist = list(slot.visit41_turn_history)
        whitener_spec = raw_interv.get("whitener_spec")
        mu_dev = self.torch.zeros((self.d_model,), dtype=self.torch.float64, device=self.device)
        sigma_inv_sqrt_dev: Any = None
        sigma_inv_is_identity = True
        explicit_outlier_coords: tuple[int, ...] | None = None
        eff_max_rut_lag = 4
        if whitener_spec is not None:
            tmpl = GpuVisit41DeflationStepper.from_wire_spec(
                whitener_spec,
                d_model=self.d_model,
                device=self.device,
                max_tokens=max((w_hi - w_lo for w_lo, w_hi in active_windows), default=1),
                stem_tokens=max((w_hi - w_lo for w_lo, w_hi in active_windows), default=1),
                prior_turn_history=prior_v41_hist,
                blob_store=getattr(self, "blob_store", None),
            )
            assert tmpl is not None
            mu_dev = tmpl.mu_bg
            sigma_inv_sqrt_dev = tmpl.sigma_inv_sqrt
            sigma_inv_is_identity = tmpl.sigma_inv_is_identity
            explicit_outlier_coords = tmpl._explicit_outlier_coords
            eff_max_rut_lag = tmpl.max_rut_lag

        if raw_basis_rows:
            q_lane_f32 = self.torch.tensor(raw_basis_rows, dtype=self.torch.float32)
            q_lane_dev = q_lane_f32.T.to(device=self.device, dtype=self.torch.float64).contiguous()
        else:
            q_lane_dev = self.torch.empty((self.d_model, 0), dtype=self.torch.float64, device=self.device)

        init_win = max((w_hi - w_lo for w_lo, w_hi in active_windows), default=1)
        stepper = GpuVisit41DeflationStepper(
            mu_bg=mu_dev,
            q_k=q_lane_dev,
            gamma=gamma,
            target_visit=VISIT_41_IDX,
            max_tokens=init_win,
            stem_tokens=init_win,
            outlier_coords=explicit_outlier_coords,
            sigma_inv_sqrt=sigma_inv_sqrt_dev,
            sigma_inv_is_identity=sigma_inv_is_identity,
            max_rut_lag=eff_max_rut_lag,
            prior_turn_history=prior_v41_hist,
            device=self.device,
            armed=True,
            assume_orthonormal_q=False,
        )

        passive_indices: set[int] = set()
        if len(turn_pairs) >= 2 and turn_pairs[0][1] == TOK_MESSAGE_MODEL and turn_pairs[1][1] == TOK_CONTENT_THINKING:
            first_end = next(
                (i for i in range(2, len(turn_pairs)) if turn_pairs[i][1] == TOK_END_MESSAGE),
                len(turn_pairs),
            )
            orient_role_b = turn_pairs[0][0]
            idx_scan = 2
            while idx_scan < first_end and turn_pairs[idx_scan][0] == orient_role_b:
                if idx_scan not in active_indices:
                    passive_indices.add(idx_scan)
                idx_scan += 1
            if idx_scan < first_end:
                # Beat-3 plan section: skip `## {Op} Plan\n` header up to first newline token, then observe non-active body
                saw_hdr_nl = False
                while idx_scan < first_end:
                    if not saw_hdr_nl:
                        if b"\n" in self._raw_token_bytes(turn_pairs[idx_scan][1]):
                            saw_hdr_nl = True
                    elif idx_scan not in active_indices:
                        passive_indices.add(idx_scan)
                    idx_scan += 1

        self._begin_slot_lease(slot, norm_slot_id)
        try:
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None
            slot.utf8_decoder.reset()
            for t_idx, (b_key, tid) in enumerate(turn_pairs):
                if t_idx in window_starts:
                    stepper.max_tokens = window_starts[t_idx] - t_idx
                    stepper.arm(reset_window_budget=True)
                is_act = t_idx in active_indices
                is_pas = (t_idx in passive_indices) and not is_act
                self.step_batcher.step_decode_batch(
                    [
                        BatchStepCursor(
                            slot=slot,
                            token_id=tid,
                            resolved_bank=b_key,
                            record_token=True,
                            sidecar_bank=eff_sb,
                            active_thinking=is_act,
                            deflator=stepper if (is_act or is_pas) else None,
                            observe_passive_v41=is_pas,
                        )
                    ]
                )
            if turn_pairs and turn_pairs[0][0].startswith("ExoRole:"):
                slot.role_bank = turn_pairs[0][0]
            summary = stepper.read_turn_summary_cpu()
            if summary.turn_vector_cpu is not None:
                slot.visit41_turn_history.append(summary.turn_vector_cpu)
                if len(slot.visit41_turn_history) > 16:
                    del slot.visit41_turn_history[: len(slot.visit41_turn_history) - 16]
            self._save_auto_boundary_snapshot(slot)
            post_snap = req.get("save_post_turn_snapshot")
            if post_snap is not None and str(post_snap).strip():
                slot.snapshots.save_snapshot(str(post_snap), slot)
            seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            self._commit_slot_lease(slot, norm_slot_id)
            return {
                "status": "replayed_deflated_turn",
                "seq_len_after": seq_after,
            }
        except BaseException as exc:
            self._poison_slot(slot, f"replay_deflated_turn failed: {exc}")
            raise

    def splice_kv_slot(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Execute `TipOfPhaseExact` or `InteriorCollaredSplice` with exact `KL_H == 0.0`
        (`D-05`, `Plate 14C`: restore `prefix_unchanged` and chunk-prefill `[middle + tail]` with
        zero contaminated SWA tail reuse)."""
        norm_slot_id, slot = self._resolve_slot_and_id(slot_id=kv_slot)
        self._assert_slot_not_poisoned(slot, slot_id=norm_slot_id)
        raw_splice = req.get("splice") if isinstance(req.get("splice"), dict) else req
        if not isinstance(raw_splice, dict) or "regime" not in raw_splice:
            raise ValueError("splice_kv_slot requires a splice specification object")

        regime = str(raw_splice.get("regime", "")).strip().lower()
        if regime not in (
            SpliceRegime.TIP_OF_PHASE_EXACT.value,
            SpliceRegime.INTERIOR_COLLARED_SPLICE.value,
        ):
            raise ValueError(f"Unsupported ExoSpliceRegime {regime!r}")

        old_len = len(slot.session_token_ids)
        old_banks = (
            list(slot.session_token_banks)
            if len(slot.session_token_banks) == old_len
            else ["Base"] * old_len
        )
        old_pairs = list(zip(old_banks, slot.session_token_ids))

        prefix_unchanged = int(raw_splice.get("prefix_unchanged_tokens", 0))
        old_suffix_start = int(raw_splice.get("old_suffix_start_token", prefix_unchanged))
        new_suffix_start = int(raw_splice.get("new_suffix_start_token", prefix_unchanged))
        collar_req = max(0, int(raw_splice.get("collar_tokens", INKLING_COLLAR_TOKENS)))

        if not 0 <= prefix_unchanged <= old_len:
            raise ValueError(f"prefix_unchanged_tokens ({prefix_unchanged}) out of 0..{old_len}")
        if not prefix_unchanged <= old_suffix_start <= old_len:
            raise ValueError(
                f"old_suffix_start_token ({old_suffix_start}) out of {prefix_unchanged}..{old_len}"
            )

        eff_sb = self.resolve_slot_sidecar_bank(slot, req=req)
        raw_rep = req.get("replacement_spans") or []
        rep_pairs: list[tuple[str, int]] = []
        for sp in raw_rep:
            b_k = eff_sb.resolve_bank_key(sp.get("bank", BASE_BANK))
            for t in sp.get("token_ids") or ():
                rep_pairs.append((b_k, int(t)))

        def _restore_prefix(target_len: int) -> int:
            if target_len == old_len and slot.cache is not None and int(slot.cache.get_seq_length()) == target_len:
                return 0
            best_snap = self._find_best_prefix_snapshot(slot, target_len)
            if best_snap is not None:
                slot.snapshots.restore_snapshot_object(best_snap, slot)
                start_idx = best_snap.seq_len
            else:
                slot.cache = create_inkling_loop_cache(self.text_config, device=self.device)
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                slot.compiled_overlay_sha = None
                start_idx = 0
            if start_idx < target_len:
                for b_key, c_ids in coalesce_bank_token_pairs(old_pairs[start_idx:target_len]):
                    self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
            return target_len - start_idx

        self._begin_slot_lease(slot, norm_slot_id)
        try:
            if regime == SpliceRegime.TIP_OF_PHASE_EXACT.value:
                _restore_prefix(prefix_unchanged)
                if rep_pairs:
                    for b_key, c_ids in coalesce_bank_token_pairs(rep_pairs):
                        self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)
                self._save_auto_boundary_snapshot(slot)
                post_snap = req.get("save_post_splice_snapshot")
                if post_snap is not None and str(post_snap).strip():
                    slot.snapshots.save_snapshot(str(post_snap), slot)
                seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
                self._commit_slot_lease(slot, norm_slot_id)
                return {
                    "status": "kv_slot_spliced",
                    "regime": SpliceRegime.TIP_OF_PHASE_EXACT.value,
                    "prefix_unchanged_tokens": prefix_unchanged,
                    "old_suffix_start_token": old_suffix_start,
                    "new_suffix_start_token": new_suffix_start,
                    "collar_recompute_tokens": 0,
                    "tokens_saved": prefix_unchanged,
                    "seq_len_after": seq_after,
                }

            pre_collar_len = min(collar_req, prefix_unchanged)
            if (
                old_suffix_start == prefix_unchanged
                and new_suffix_start == prefix_unchanged
                and pre_collar_len > 0
                and rep_pairs[:pre_collar_len] == old_pairs[prefix_unchanged - pre_collar_len : prefix_unchanged]
            ):
                post_prefix_rep = rep_pairs[pre_collar_len:]
            else:
                post_prefix_rep = rep_pairs

            if new_suffix_start > prefix_unchanged and len(post_prefix_rep) == (new_suffix_start - prefix_unchanged):
                middle_pairs = post_prefix_rep
                tail_pairs = old_pairs[old_suffix_start:]
            else:
                old_cand_tail = old_pairs[old_suffix_start:]
                common_tail = sum(
                    1
                    for _ in itertools.takewhile(
                        lambda ab: ab[0] == ab[1],
                        zip(reversed(post_prefix_rep), reversed(old_cand_tail)),
                    )
                )
                if common_tail > 0:
                    middle_pairs = post_prefix_rep[:-common_tail]
                    tail_pairs = post_prefix_rep[-common_tail:]
                else:
                    middle_pairs = post_prefix_rep
                    tail_pairs = []

            tail_len = len(tail_pairs)
            collar_eff = collar_req if collar_req > 0 else INKLING_COLLAR_TOKENS
            prefix_recomputed = _restore_prefix(prefix_unchanged)
            for b_key, c_ids in coalesce_bank_token_pairs([*middle_pairs, *tail_pairs]):
                self._forward_tokens(b_key, c_ids, slot=slot, slot_id=norm_slot_id, sidecar_bank=eff_sb)

            self._save_auto_boundary_snapshot(slot)
            post_snap = req.get("save_post_splice_snapshot")
            if post_snap is not None and str(post_snap).strip():
                slot.snapshots.save_snapshot(str(post_snap), slot)

            seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            collar_recomputed = min(collar_eff, tail_len) if tail_len > 0 else min(collar_eff, prefix_unchanged)
            tokens_saved = max(0, prefix_unchanged - prefix_recomputed)
            self._commit_slot_lease(slot, norm_slot_id)
            return {
                "status": "kv_slot_spliced",
                "regime": "interior_collared_splice",
                "prefix_unchanged_tokens": prefix_unchanged,
                "old_suffix_start_token": old_suffix_start,
                "new_suffix_start_token": new_suffix_start,
                "collar_recompute_tokens": collar_recomputed,
                "tokens_saved": tokens_saved,
                "seq_len_after": seq_after,
            }
        except BaseException as exc:
            self._poison_slot(slot, f"splice_kv_slot failed: {exc}")
            raise

    def probe_patchscopes_passes(self, req: dict[str, Any], *, kv_slot: str | None = None) -> dict[str, Any]:
        """Patch Pass 1 / Pass 2 / Pass 3 hidden state at any cursor into a target inspection prompt."""
        if kv_slot is not None:
            self._assert_slot_not_poisoned(kv_slot)
        return run_patchscopes_three_passes(self, req, kv_slot=kv_slot)

    def capture_visit48_sidecar(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        norm_slot_id = _normalize_kv_slot_id(kv_slot)
        self._assert_slot_not_poisoned(norm_slot_id)
        emit_blob = bool(req.get("emit_output_blob", False))
        raw_path = req.get("output_safetensors_path")
        if not emit_blob and (raw_path is None or not str(raw_path).strip()):
            raise ValueError("capture_visit48_sidecar requires output_safetensors_path or emit_output_blob=True")
        bank = self.resolve_slot_sidecar_bank(slot_id=norm_slot_id, req=req, mutate_slot=False)
        path = (
            self.blob_store.new_temp_path(prefix=".visit48_", suffix=".safetensors")
            if emit_blob else Path(raw_path)
        )
        try:
            outcome = capture_visit48_safetensors(
                self,
                path,
                site_steps=req.get("site_steps"),
                spans=req.get("spans"),
                top_k_coda_logits=int(req.get("top_k_coda_logits", 16) or 16),
                kv_slot=norm_slot_id,
                payload_grammar=req.get("payload_grammar"),
                sidecar_bank=bank,
            )
            if emit_blob:
                sha256, _ = self.blob_store.commit_local_file(path)
                outcome["output_safetensors_path"] = str(self.blob_store.require_path(sha256))
                outcome["output_blob_sha256"] = sha256
                outcome["sha256"] = sha256
            return {"status": "captured_visit48_sidecar", **outcome}
        finally:
            if emit_blob:
                path.unlink(missing_ok=True)


def _resolve_capture_args(req: dict[str, Any]) -> tuple[list[int], int | None, list[LoopSiteKey], bool]:
    raw_layers = req.get("capture_layers")
    raw_single = req.get("capture_layer")
    legacy_single = int(raw_single) if raw_single is not None else None
    layers = list(dict.fromkeys(int(i) for i in (raw_layers if isinstance(raw_layers, list) else [])))
    if legacy_single is not None and legacy_single not in layers:
        layers.append(legacy_single)
    raw_sites = req.get("capture_sites")
    sites = [_parse_site_coord_item(s) for s in (raw_sites if isinstance(raw_sites, list) else [])]
    return layers, legacy_single, sites, bool(req.get("capture_residual", False))


def _attach_captures(
    resp: dict[str, Any],
    cap_layers: dict[str, dict[str, list[float]]],
    cap_sites: dict[str, dict[str, list[float]]],
    legacy_single: int | None,
) -> None:
    if cap_layers:
        resp["captured_layers"] = cap_layers
    if cap_sites:
        resp["captured_sites"] = cap_sites
    if legacy_single is not None and str(legacy_single) in cap_layers:
        resp["captured_pre_mlp"] = cap_layers[str(legacy_single)]["pre_mlp"]


def handle_inkling_worker_request(engine: LiveInkling2LoopEngine, req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch `Inkling` dumb-tensor JSON-over-stdio ops (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-09`, `ADR-10`)."""
    op = req.get("op")
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_k = int(req.get("top_k_competitors", 2))

    if op in ("runtime_metadata", "hello"):
        from worker_common.checkpoint import compute_measured_worker_hello

        prov = dict(getattr(engine, "runtime_provenance", {}) or {})
        hello_payload = prov.get("measured_hello")
        if not isinstance(hello_payload, dict) and getattr(engine, "model", None) is not None:
            refresh_fn = getattr(engine, "_refresh_measured_hello_and_provenance", None)
            if callable(refresh_fn):
                hello_payload = refresh_fn()
                prov = dict(getattr(engine, "runtime_provenance", {}) or {})
            else:
                mounted_sha = (
                    prov.get("cartridge_sha256")
                    if bool(prov.get("cartridge_mounted", False))
                    else None
                )
                hello_payload, compat = compute_measured_worker_hello(
                    model=engine.model,
                    tokenizer=getattr(engine, "tokenizer", None),
                    resolved_model_path=prov.get("resolved_model_path"),
                    requested_model=str(prov.get("requested_model", "")),
                    explicit_model_family=getattr(engine, "_explicit_model_family", None),
                    cartridge_model_family=prov.get("cartridge_model_family"),
                    load_dtype=getattr(engine, "load_dtype", None),
                    base_intermediate_size_override=getattr(engine, "base_intermediate_size", None),
                    mounted_banks_sha256=mounted_sha,
                    capabilities=(
                        "capture_visit48_sidecar",
                        "clone_kv_slot",
                        "generate_deflated_siblings",
                        "generate_span",
                        "generate_span_batch",
                        "reload_cartridge_bundle",
                        "replay_deflated_turn",
                        "replay_from_snapshot",
                        "splice_kv_slot",
                    ),
                    allow_mismatch=bool(prov.get("model_mismatch_override", False)),
                )
                prov["measured_hello"] = hello_payload
                if compat is not None and "compatibility_key" not in prov:
                    prov["compatibility_key"] = compat
        return {
            "status": "runtime_metadata",
            "executable_ready": bool(prov.get("actual_model_loaded", True)),
            "provenance": prov,
            "available_banks": sorted(b for b in getattr(engine, "available_banks", []) if b != "Base"),
        }

    if op == "reload_cartridge_bundle":
        raw_sha = req.get("cartridge_blob_sha256")
        if raw_sha is not None and not isinstance(raw_sha, str):
            raise ValueError("cartridge_blob_sha256 must be a 64-hex string or null")
        return engine.reload_cartridge_bundle(raw_sha)

    if op == "probe_patchscopes_passes":
        raw_ps_slot = req.get("kv_slot")
        eff_ps_slot = (
            _normalize_kv_slot_id(raw_ps_slot)
            if raw_ps_slot is not None and str(raw_ps_slot).strip()
            else None
        )
        return engine.probe_patchscopes_passes(req, kv_slot=eff_ps_slot)

    if op == "drop_kv_slots_prefix":
        raw_pfx = req.get("prefix")
        if not isinstance(raw_pfx, str) or not raw_pfx.strip():
            raise ValueError("drop_kv_slots_prefix requires a non-empty string 'prefix'")
        dropped = engine.drop_kv_slots_prefix(raw_pfx)
        return {"status": "dropped_kv_slots", "dropped_slots": dropped}

    if op == "clone_kv_slot":
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is None or not str(raw_dst).strip():
            raise ValueError("clone_kv_slot requires a non-empty dst_kv_slot")
        src_id = _normalize_kv_slot_id(req.get("src_kv_slot"))
        dst_id = _normalize_kv_slot_id(raw_dst)
        return engine.clone_kv_slot_with_role(
            src_id,
            dst_id,
            dst_role_bank=req.get("dst_role_bank"),
            reprefill_spans=req.get("reprefill_spans"),
        )

    if op == "generate_span_batch":
        batch_specs = req.get("specs") if req.get("specs") is not None else req.get("branches")
        return engine.generate_span_batch(batch_specs, kv_slot=slot_id)

    if op == "generate_deflated_siblings":
        return engine.generate_deflated_siblings(req, kv_slot=slot_id)

    if op == "drop_kv_slot":
        existed = bool(engine.drop_kv_slot(slot_id))
        return {"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}

    if op == "page_inactive_slots":
        raw_active = req.get("active_kv_slots") or []
        if not isinstance(raw_active, list):
            raise ValueError("page_inactive_slots requires a list of active_kv_slots")
        raw_protected = req.get("protected_kv_slots")
        if raw_protected:
            return engine.page_inactive_slots(raw_active, protected_kv_slots=raw_protected)
        return engine.page_inactive_slots(raw_active)

    if op == "reset_session":
        engine.reset_session(slot_id=slot_id)
        return {"status": "prefilled", "token_ids": []}

    if op in ("reset_task_state", "begin_task"):
        engine.reset_task_execution_state(slot_id=slot_id)
        return {"status": "prefilled", "token_ids": []}

    if op == "prefill":
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        do_reset = bool(req.get("reset_kv", False))
        if not do_reset:
            engine._assert_slot_not_poisoned(slot_id)
        eff_sb = engine.resolve_slot_sidecar_bank(slot_id=slot_id, req=req)
        tids, cap_sites, cap_layers = engine.prefill(
            req.get("bank", "Base"),
            req.get("pen", "HarnessPen"),
            req.get("text", ""),
            slot_id=slot_id,
            sidecar_bank=eff_sb,
            reset_kv=do_reset,
            token_batches=req.get("token_batches"),
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp: dict[str, Any] = {"status": "prefilled", "token_ids": tids}
        if top_ids := engine.top_competitor_token_ids(top_k, slot_id=slot_id):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "sample_token":
        engine._assert_slot_not_poisoned(slot_id)
        top_ids = engine.top_competitor_token_ids(top_k, slot_id=slot_id)
        tid, piece = engine.sample_token(
            req.get("bank", "Base"),
            req.get("pen", "PayloadPen"),
            req.get("phase", "PayloadBody"),
            req.get("allowed_token_ids"),
            req.get("grammar_spec"),
            slot_id=slot_id,
            temperature=req.get("temperature"),
            min_p=req.get("min_p"),
            top_p=req.get("top_p"),
        )
        resp = {
            "status": "sampled_token",
            "token_id": int(tid),
            "token_piece": str(piece),
            "token_ids": [int(tid)],
        }
        if top_ids:
            resp["top_token_ids"] = top_ids
        return resp

    if op == "consume_token":
        cid = int(req["token_id"])
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        engine._assert_slot_not_poisoned(slot_id)
        eff_sb = engine.resolve_slot_sidecar_bank(slot_id=slot_id, req=req)
        cap_sites, cap_layers = engine.consume_token(
            req.get("bank", "Base"),
            cid,
            slot_id=slot_id,
            sidecar_bank=eff_sb,
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp = {"status": "consumed_token", "token_ids": [cid]}
        if top_ids := engine.top_competitor_token_ids(top_k, slot_id=slot_id):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "generate_span":
        return engine.generate_span(req, kv_slot=slot_id)

    if op == "replay_from_snapshot":
        return engine.replay_from_snapshot(
            req,
            kv_slot=slot_id,
            expected_prefix_sha256=req.get("expected_prefix_sha256"),
        )

    if op == "replay_deflated_turn":
        return engine.replay_deflated_turn(req, kv_slot=slot_id)

    if op == "splice_kv_slot":
        return engine.splice_kv_slot(req, kv_slot=slot_id)

    if op == "capture_visit48_sidecar":
        return engine.capture_visit48_sidecar(req, kv_slot=slot_id)

    return {"status": "unknown_op", "op": "" if op is None else str(op)}


InklingStdioWorker = LiveInkling2LoopEngine
