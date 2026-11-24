"""`LiveInkling2LoopEngine` driving 1-RTT Option C (`15`-token Parent-Hub ISA + intra-CoT `## {Op} Plan`
gear-shift), `T=1.0 / min_p=0.02` sampling, `Visit-41` QR deflation, `4`-token collared zero-RoPE KV
splicing, and multi-actor KV slot paging (`ADR-01`, `ADR-02`, `ADR-03`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

from qwen_worker.cartridge import _load_explicit_cartridge_file, cartridge_family
from qwen_worker.checkpoint import (
    _load_causal_lm_checked,
    _resolve_startup_load_dtype,
    _set_hf_download_progress,
)
from qwen_worker.kv_slot import _GPT2_UNICODE_TO_BYTE, _normalize_kv_slot_id
from worker_common.banks import (
    LoopSiteKey,
    RecurrentLoopTopology,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
    visit_to_cache_idx,
)
from worker_common.checkpoint import resolve_local_or_hf_checkpoint, unwrap_inkling_text_model
from worker_common.grammar import (
    INKLING_NATURAL_VOCAB_LIMIT,
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    PlainVocabCodec,
    build_ll_tokenizer,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder

from .attention_kernels import InklingCompiledDecodeKernels, patch_inkling_experts_sync_free
from .batching.step_batcher import (
    ContinuousStepBatcher,
    compute_l23_post_sink_clause_mass_step,
    flush_turn_anchor_states_safetensors,
)
from .deflation import Visit41DeflationStepper
from .kv_snapshots import (
    INKLING_COLLAR_TOKENS,
    TurnBoundarySnapshot,
    TurnBoundarySnapshotStore,
    capture_tip_crop_checkpoint,
    coalesce_bank_token_pairs,
    create_inkling_loop_cache,
    crop_tip_exact,
    enforce_no_record_past,
    forward_swa_reused_tail_with_selective_global_refresh,
    move_cache_to_device,
)
from .sidecar_banks import INKLING_UNPADDED_VOCAB_SIZE, VisitStepSidecarBank
from .visit48_capture import capture_visit48_safetensors

DEFAULT_EXO_MAX_TURN_TOKENS: int = 16_384
DEFAULT_EXO_TEMPERATURE: float = 1.0
DEFAULT_EXO_MIN_P: float = 0.02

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
    role_bank: str = "Base"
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


def _load_inkling_text_checkpoint_local_first(
    *,
    requested_model: str,
    resolved_model: str,
    load_dtype: Any,
    transformers_mod: Any,
    cached_file_fn: Any,
    auto_config_cls: Any,
    auto_tokenizer_cls: Any,
    auto_model_cls: Any,
) -> tuple[Any, Any, str | None, str]:
    """Load text-only `Inkling2LoopForCausalLM` when `config` carries `text_config` (`Alpha P0-3`)."""
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    _set_hf_download_progress(False, transformers_mod)
    for local_only in (True, False):
        target_id = resolved_model if local_only else requested_model
        if not local_only:
            sys.stderr.write(
                f"[portia-worker] Downloading {requested_model} to HuggingFace cache (first-time setup)...\n"
            )
            sys.stderr.flush()
            _set_hf_download_progress(True, transformers_mod)
        try:
            cfg_dir = Path(cached_file_fn(target_id, "config.json", local_files_only=local_only)).parent
            cfg = auto_config_cls.from_pretrained(cfg_dir, local_files_only=True)
            loaded_revision = (
                cfg_dir.name if cfg_dir.parent.name == "snapshots" else getattr(cfg, "_commit_hash", None)
            )
            tokenizer = auto_tokenizer_cls.from_pretrained(
                target_id, revision=loaded_revision, local_files_only=local_only
            )
            text_cfg = getattr(cfg, "text_config", None)
            if text_cfg is not None:
                model_cls = Inkling2LoopForCausalLM
                load_cfg = text_cfg
            elif isinstance(cfg, Inkling2LoopTextConfig) or getattr(cfg, "model_type", "") == "inkling2_loop_text":
                model_cls = Inkling2LoopForCausalLM
                load_cfg = cfg
            else:
                model_cls = auto_model_cls
                load_cfg = cfg
            model = _load_causal_lm_checked(
                model_cls,
                target_id,
                config=load_cfg,
                revision=loaded_revision,
                local_files_only=local_only,
                dtype=load_dtype,
                low_cpu_mem_usage=True,
            )
            return tokenizer, model, loaded_revision, str(cfg_dir)
        except Exception:
            if not local_only:
                raise
        finally:
            if not local_only:
                _set_hf_download_progress(False, transformers_mod)
    raise RuntimeError(f"unreachable checkpoint resolution state for {requested_model!r}")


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
    ) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.utils.hub import cached_file

        transformers.utils.logging.set_verbosity_error()
        self.torch = torch
        requested_model = model_path.strip()
        try:
            ckpt_spec = resolve_local_or_hf_checkpoint(requested_model, allow_remote_download=False)
            resolved_hint = str(ckpt_spec.resolved_dir)
        except FileNotFoundError:
            resolved_hint = requested_model

        cpath = _load_explicit_cartridge_file(cartridge_json)
        cartridge_bytes = cpath.read_bytes() if cpath is not None else None
        raw_bundle = json.loads(cartridge_bytes) if cartridge_bytes is not None else None
        artifact_family = cartridge_family(raw_bundle) if raw_bundle is not None else None

        req_dev = (device or os.environ.get("PORTIA_DEVICE", "")).strip().lower()
        if req_dev in ("cpu", "mps"):
            self.device = torch.device(req_dev)
        else:
            use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
            self.device = torch.device("cuda" if use_cuda else "cpu")
        self.load_dtype = _resolve_startup_load_dtype(torch)

        tokenizer, model, loaded_revision, resolved = _load_inkling_text_checkpoint_local_first(
            requested_model=requested_model,
            resolved_model=resolved_hint,
            load_dtype=self.load_dtype,
            transformers_mod=transformers,
            cached_file_fn=cached_file,
            auto_config_cls=AutoConfig,
            auto_tokenizer_cls=AutoTokenizer,
            auto_model_cls=AutoModelForCausalLM,
        )
        model.to(self.device).eval()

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
            "resolved_model_path": str(resolved),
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
            natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT,
            use_compile=resolved_compile,
            allow_unpatched_exo_isa=_resolve_allow_unpatched_exo_isa(allow_unpatched_exo_isa),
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
        natural_vocab_limit: int = INKLING_NATURAL_VOCAB_LIMIT,
        use_compile: bool = True,
        allow_unpatched_exo_isa: bool | None = None,
    ) -> LiveInkling2LoopEngine:
        import torch

        inst = cls.__new__(cls)
        inst.torch = torch
        param = next(model.parameters())
        inst.device = param.device
        inst.load_dtype = param.dtype
        model.eval()
        artifact_family = cartridge_family(cartridge_bundle) if cartridge_bundle is not None else None
        provenance = {
            "requested_model": requested_model,
            "resolved_model_family": artifact_family or requested_model,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": None,
            "cartridge_path": None,
            "model_mismatch_override": False,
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
            natural_vocab_limit=natural_vocab_limit,
            use_compile=use_compile,
            allow_unpatched_exo_isa=_resolve_allow_unpatched_exo_isa(allow_unpatched_exo_isa),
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
        natural_vocab_limit: int,
        use_compile: bool,
        allow_unpatched_exo_isa: bool = False,
    ) -> None:
        self.model = model
        self.text_model = unwrap_inkling_text_model(model)
        self._experts_patch_handle = patch_inkling_experts_sync_free(self.text_model)
        self.text_config = self.text_model.config
        self.tokenizer = tokenizer
        self.allow_unpatched_exo_isa = bool(allow_unpatched_exo_isa)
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
        self.runtime_provenance = provenance

    def _allocate_ephemeral_anchor_ids(self, count: int) -> int:
        base = self._next_ephemeral_anchor_id
        self._next_ephemeral_anchor_id += max(0, int(count))
        return base

    @property
    def available_banks(self) -> list[str]:
        return self.sidecar_bank.available_banks

    def _new_slot_state(self) -> _InklingKvSlotState:
        return _InklingKvSlotState(
            snapshots=TurnBoundarySnapshotStore(
                max_snapshots=12,
                topology=self.topology,
                target_device=self.device,
            ),
            auto_snapshots=TurnBoundarySnapshotStore(
                max_snapshots=4,
                topology=self.topology,
                target_device=self.device,
            ),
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
        s1 = slot.snapshots.find_exact_or_nearest_prefix(target_seq_len)
        s2 = slot.auto_snapshots.find_exact_or_nearest_prefix(target_seq_len)
        if s1 is None:
            return s2
        if s2 is None:
            return s1
        return s1 if s1.seq_len >= s2.seq_len else s2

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
        if slot.role_bank and slot.role_bank != "Base":
            return self.sidecar_bank.resolve_bank_key(slot.role_bank)
        for b_name in reversed(slot.session_token_banks):
            norm_b = normalize_bank_key(b_name)
            if norm_b.startswith("ExoRole:"):
                return self.sidecar_bank.resolve_bank_key(norm_b)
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
        src = self._kv_slots.get(src_id)
        resolved_src = self._resolve_slot_role_bank(src)
        resolved_dst = (
            resolved_src
            if dst_role_bank is None
            else self.sidecar_bank.resolve_bank_key(dst_role_bank)
        )

        if dst_role_bank is None or resolved_dst == resolved_src:
            if src_id == dst_id:
                existed = src is not None
                seq_len = int(src.cache.get_seq_length()) if (src is not None and src.cache is not None) else 0
                if src is not None and dst_role_bank is not None:
                    src.role_bank = resolved_dst
                return {
                    "status": "kv_slot_cloned",
                    "kv_slot": dst_id,
                    "src_kv_slot": src_id,
                    "dst_kv_slot": dst_id,
                    "existed": existed,
                    "reprefilled": False,
                    "seq_len": seq_len,
                }
            if src is None:
                fresh_empty = self._new_slot_state()
                fresh_empty.role_bank = resolved_dst
                self._kv_slots[dst_id] = fresh_empty
                return {
                    "status": "kv_slot_cloned",
                    "kv_slot": dst_id,
                    "src_kv_slot": src_id,
                    "dst_kv_slot": dst_id,
                    "existed": False,
                    "reprefilled": False,
                    "seq_len": 0,
                }
            self._ensure_slot_resident(src)
            cloned_cache = copy.deepcopy(src.cache) if src.cache is not None else None
            if cloned_cache is not None:
                enforce_no_record_past(cloned_cache)
            seq_len = int(cloned_cache.get_seq_length()) if cloned_cache is not None else 0
            self._kv_slots[dst_id] = _InklingKvSlotState(
                cache=cloned_cache,
                last_logits=src.last_logits.detach().clone() if src.last_logits is not None else None,
                session_token_ids=list(src.session_token_ids),
                session_token_banks=list(src.session_token_banks),
                role_bank=resolved_dst,
                visit41_turn_history=[v.detach().clone() for v in src.visit41_turn_history],
                last_step_token_ids=list(src.last_step_token_ids),
                last_captured_sites=copy.deepcopy(src.last_captured_sites),
                last_captured_layers=copy.deepcopy(src.last_captured_layers),
                active_ll_matcher=src.active_ll_matcher.deep_copy() if src.active_ll_matcher is not None else None,
                active_grammar_span_key=src.active_grammar_span_key,
                utf8_decoder=src.utf8_decoder.clone(),
                snapshots=src.snapshots.clone_store(),
                auto_snapshots=src.auto_snapshots.clone_store(),
                is_paged_to_cpu=False,
            )
            return {
                "status": "kv_slot_cloned",
                "kv_slot": dst_id,
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": True,
                "reprefilled": False,
                "seq_len": seq_len,
            }

        # Cross-role switch (`resolved_dst != resolved_src`): rebuild `dst_slot.cache` under `resolved_dst`!
        pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            for sp in reprefill_spans:
                raw_b = sp.get("bank", "Base") if isinstance(sp, dict) else getattr(sp, "bank", "Base")
                raw_tids = sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ())
                norm_b = normalize_bank_key(raw_b)
                eff_b = (
                    resolved_dst
                    if norm_b.startswith("ExoRole:")
                    else self.sidecar_bank.resolve_bank_key(norm_b)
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
                    else self.sidecar_bank.resolve_bank_key(norm_b)
                )
                pairs.append((eff_b, int(tid)))

        saved_v41_hist = [v.detach().clone() for v in src.visit41_turn_history] if src is not None else []
        existed = (src is not None) or bool(reprefill_spans)
        dst = self._new_slot_state()
        dst.role_bank = resolved_dst
        dst.visit41_turn_history = saved_v41_hist
        if not pairs:
            self._kv_slots[dst_id] = dst
            return {
                "status": "kv_slot_cloned",
                "kv_slot": dst_id,
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": existed,
                "reprefilled": False,
                "seq_len": 0,
            }

        dst.cache = create_inkling_loop_cache(self.text_config)
        self._kv_slots[dst_id] = dst
        for bank_key, chunk_ids in coalesce_bank_token_pairs(pairs):
            self._record_forwarded_tokens(dst, bank_key, chunk_ids)
            self._forward_tokens(bank_key, chunk_ids, slot=dst)
        dst.role_bank = resolved_dst
        self._save_auto_boundary_snapshot(dst)
        seq_len = int(dst.cache.get_seq_length())
        return {
            "status": "kv_slot_cloned",
            "kv_slot": dst_id,
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
            "reprefilled": True,
            "seq_len": seq_len,
        }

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
            removed.cache = None
            removed.last_logits = None
            removed.active_ll_matcher = None
            removed.snapshots.clear()
            removed.auto_snapshots.clear()
            removed.session_token_ids.clear()
            removed.session_token_banks.clear()
            removed.visit41_turn_history.clear()
            return True
        return False

    def page_inactive_slots(self, active_kv_slots: list[Any] | tuple[Any, ...]) -> dict[str, Any]:
        """Page inactive actor `48`-visit `DynamicCache` + `conv_states` to CPU RAM (`ADR-02`, `ADR-09`)."""
        active_set = {_normalize_kv_slot_id(s) for s in active_kv_slots if str(s).strip()}
        paged_to_cpu: list[str] = []
        resident_gpu: list[str] = []

        for slot_id in sorted(self._kv_slots):
            slot = self._kv_slots[slot_id]
            if slot_id in active_set:
                self._ensure_slot_resident(slot)
                resident_gpu.append(slot_id)
            else:
                move_cache_to_device(slot.cache, "cpu")
                if slot.last_logits is not None:
                    slot.last_logits = slot.last_logits.to(device="cpu")
                slot.snapshots.move_to_device("cpu")
                slot.auto_snapshots.move_to_device("cpu")
                slot.is_paged_to_cpu = True
                paged_to_cpu.append(slot_id)

        if paged_to_cpu and getattr(self.torch, "cuda", None) is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

        return {
            "status": "inactive_slots_paged",
            "paged_to_cpu_slots": paged_to_cpu,
            "resident_gpu_slots": resident_gpu,
        }

    def reset_task_execution_state(self) -> None:
        slot = self._current_slot()
        slot.last_step_token_ids.clear()
        slot.utf8_decoder.reset()
        slot.active_ll_matcher = None
        slot.active_grammar_span_key = None

    def reset_session(self) -> None:
        slot = self._current_slot()
        slot.cache = None
        slot.last_logits = None
        slot.session_token_ids.clear()
        slot.session_token_banks.clear()
        slot.role_bank = "Base"
        slot.visit41_turn_history.clear()
        slot.last_captured_sites.clear()
        slot.last_captured_layers.clear()
        slot.snapshots.clear()
        slot.auto_snapshots.clear()
        slot.is_paged_to_cpu = False
        self.reset_task_execution_state()
        self.active_bank = "Base"

    def close(self) -> None:
        flush_turn_anchor_states_safetensors()
        self.sidecar_bank.unbind_model()
        for slot in self._kv_slots.values():
            slot.cache = None
            slot.last_logits = None
            slot.active_ll_matcher = None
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

    def top_competitor_token_ids(self, k: int = 2) -> list[int]:
        slot = self._current_slot()
        if slot.last_logits is None or int(k) <= 0:
            return []
        limit = min(int(slot.last_logits.shape[-1]), self.unpadded_vocab_size)
        k_eff = min(int(k), limit)
        if k_eff <= 0:
            return []
        vec = slot.last_logits[:limit].detach().float()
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
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
        active_thinking: bool = False,
        deflator: Visit41DeflationStepper | None = None,
        deflator_last_token_only: bool = False,
        observe_passive_v41: bool = False,
        clause_token_spans: list[tuple[int, int]] | None = None,
        clause_mass_acc: list[float] | None = None,
        anchor_site_steps: list[int] | None = None,
        anchor_out: dict[str, Any] | None = None,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        if not ids:
            return {}, {}
        if slot is None:
            slot = self._current_slot()
        else:
            self._ensure_slot_resident(slot)
        if slot.cache is None:
            slot.cache = create_inkling_loop_cache(self.text_config)
        enforce_no_record_past(slot.cache)

        resolved_bank = self.sidecar_bank.resolve_bank_key(bank)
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
        if anchor_site_steps and anchor_out is not None:
            anc_pos_map = {int(s): i for i, s in enumerate(anchor_site_steps)}
            anc_z_buf = self.torch.empty((len(anchor_site_steps), self.d_model), dtype=self.torch.bfloat16, device="cpu")
            anc_h_buf = self.torch.empty((len(anchor_site_steps), self.d_model), dtype=self.torch.bfloat16, device="cpu")

        captured_sites_out: dict[str, dict[str, list[float]]] = {}
        captured_layers_out: dict[str, dict[str, list[float]]] = {}
        has_deflator = deflator is not None and active_thinking
        has_passive_v41 = deflator is not None and observe_passive_v41 and not has_deflator
        total_steps = self.topology.total_visit_steps

        def _vec_last(t: Any) -> list[float]:
            return [float(x) for x in t[0, -1].detach().to("cpu", dtype=self.torch.float32).tolist()]

        tm = self.text_model
        cfg = self.text_config
        dtype = next(tm.parameters()).dtype
        loop_start = int(cfg.loop_layer_index_start)
        loop_end = int(cfg.loop_layer_index_end)

        with self.torch.no_grad():
            input_ids = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
            if (
                len(ids) > 1
                and not self.sidecar_bank.has_active_sidecar(resolved_bank)
                and not site_targets
                and not layer_targets
                and not has_deflator
                and not has_passive_v41
                and not clause_token_spans
                and anc_pos_map is None
            ):
                out = self.model(
                    input_ids=input_ids,
                    cache=slot.cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                slot.last_logits = out.logits[0, -1, :].detach().float()
                return {}, {}

            s_len = len(ids)
            past_seen = int(slot.cache.get_seq_length())
            pos_ids = (self.torch.arange(s_len, device=self.device, dtype=self.torch.long) + past_seen).unsqueeze(0)
            hidden = tm.embed_tokens(input_ids)
            block_states = hidden.new_zeros(1, s_len, 0, int(cfg.hidden_size))

            if s_len == 1:
                def _run_1tok_visit(
                    v_step: int,
                    layer_idx: int,
                    h_in: Any,
                    b_states: Any,
                    messages: Any = None,
                ) -> tuple[Any, Any]:
                    lyr = tm.layers[layer_idx]
                    c_idx = visit_to_cache_idx(v_step, self.topology)
                    block_res = h_in
                    mlp_msg = None
                    if lyr.attention_type == "sliding_attention":
                        h_a = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
                        if messages is None:
                            q_in = k_in = v_in = lyr.input_layernorm(h_a).to(dtype)
                        else:
                            qm, km, vm, mlp_msg = messages.unbind(-2)
                            q_in = lyr.input_layernorm(lyr.q_message_gate(h_a, qm)).to(dtype)
                            k_in = lyr.input_layernorm(lyr.k_message_gate(h_a, km)).to(dtype)
                            v_in = lyr.input_layernorm(lyr.v_message_gate(h_a, vm)).to(dtype)
                    else:
                        if lyr.attention_input is None:
                            qh = kh = vh = h_in
                        else:
                            qh, kh, vh = lyr.attention_input(b_states, h_in)
                        if messages is not None:
                            qm, km, vm, mlp_msg = messages.unbind(-2)
                            qh = lyr.q_message_gate(qh, qm)
                            kh = lyr.k_message_gate(kh, km)
                            vh = lyr.v_message_gate(vh, vm)
                        q_in = lyr.q_input_layernorm(qh).to(dtype)
                        k_in = lyr.k_input_layernorm(kh).to(dtype)
                        v_in = lyr.v_input_layernorm(vh).to(dtype)

                    attn_conv = self.decode_kernels.forward_layer_attn_and_post_conv_1tok(
                        lyr, q_in, k_in, v_in, pos_ids, slot.cache, c_idx
                    )
                    if (
                        v_step == total_steps - 1
                        and clause_token_spans
                        and clause_mass_acc is not None
                    ):
                        compute_l23_post_sink_clause_mass_step(
                            lyr.self_attn,
                            q_in,
                            pos_ids,
                            slot.cache.layers[c_idx].keys,
                            clause_token_spans,
                            clause_mass_acc,
                        )
                    res = h_m = attn_conv.float()
                    if lyr.is_block_boundary:
                        b_next = self.torch.cat([b_states, block_res.unsqueeze(-2)], dim=-2)
                    else:
                        b_next = b_states
                        res = h_m = block_res.float() + h_m

                    h_m_pre = lyr.mlp_input(b_next, h_m)[0]
                    if mlp_msg is not None:
                        h_m_pre = lyr.mlp_message_gate(h_m_pre, mlp_msg)
                    z_pre = lyr.post_attention_layernorm(h_m_pre).to(dtype)

                    if v_step in site_targets or v_step in layer_targets:
                        rec: dict[str, list[float]] = {"pre_mlp": _vec_last(z_pre)}
                        if capture_residual:
                            rec["residual"] = _vec_last(h_m_pre)
                        if v_step in site_targets:
                            captured_sites_out[site_targets[v_step]] = rec
                        if v_step in layer_targets:
                            captured_layers_out[layer_targets[v_step]] = dict(rec)

                    mlp_out = lyr.mlp(z_pre)
                    post_mlp = self.decode_kernels.forward_post_mlp_conv_1tok(lyr, mlp_out, slot.cache, c_idx)
                    post_mlp = self.sidecar_bank.apply_visit_step(
                        resolved_bank, v_step, post_mlp, pre_mlp_input=z_pre
                    )
                    h_out = (res + post_mlp).to(dtype)
                    if has_deflator and deflator is not None:
                        h_out = deflator.step_visit(
                            v_step,
                            h_out,
                            active_thinking=True,
                            track_intra_step=not deflator_last_token_only,
                        )
                    elif has_passive_v41 and deflator is not None and v_step == deflator.target_visit:
                        deflator.observe_passive_turn_vector(h_out)

                    if anc_pos_map is not None and v_step in anc_pos_map:
                        anc_idx = anc_pos_map[v_step]
                        anc_z_buf[anc_idx].copy_(z_pre[0, -1].detach().to(device="cpu", dtype=self.torch.bfloat16))
                        anc_h_buf[anc_idx].copy_(h_out[0, -1].detach().to(device="cpu", dtype=self.torch.bfloat16))
                    return h_out, b_next

                visit_fn = _run_1tok_visit
            else:
                from transformers.masking_utils import (
                    create_causal_mask,
                    create_recurrent_attention_mask,
                    create_sliding_window_causal_mask,
                )
                from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

                mk = {
                    "config": cfg,
                    "inputs_embeds": hidden,
                    "attention_mask": None,
                    "cache": slot.cache,
                    "position_ids": pos_ids,
                }
                c_masks = {
                    "full_attention": create_causal_mask(**mk),
                    "sliding_attention": create_sliding_window_causal_mask(**mk),
                    "linear_attention": create_recurrent_attention_mask(**mk),
                }
                r_dists = {
                    "full_attention": get_relative_distance(hidden, slot.cache, is_sliding=False),
                    "sliding_attention": get_relative_distance(hidden, slot.cache, is_sliding=True),
                }

                def _run_chunk_visit(
                    v_step: int,
                    layer_idx: int,
                    h_in: Any,
                    b_states: Any,
                    messages: Any = None,
                ) -> tuple[Any, Any]:
                    lyr = tm.layers[layer_idx]
                    c_idx = visit_to_cache_idx(v_step, self.topology)
                    c_offset = c_idx - layer_idx
                    block_res = h_in
                    mlp_msg = None
                    if lyr.attention_type == "sliding_attention":
                        h_a = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
                        if messages is None:
                            q_in = k_in = v_in = lyr.input_layernorm(h_a).to(dtype)
                        else:
                            qm, km, vm, mlp_msg = messages.unbind(-2)
                            q_in = lyr.input_layernorm(lyr.q_message_gate(h_a, qm)).to(dtype)
                            k_in = lyr.input_layernorm(lyr.k_message_gate(h_a, km)).to(dtype)
                            v_in = lyr.input_layernorm(lyr.v_message_gate(h_a, vm)).to(dtype)
                        attn_out, _ = lyr.self_attn(
                            hidden_states=q_in,
                            key_hidden_states=k_in,
                            value_hidden_states=v_in,
                            attention_mask=c_masks["sliding_attention"],
                            relative_distance=r_dists["sliding_attention"],
                            conv_mask=c_masks["linear_attention"],
                            cache=slot.cache,
                            cache_offset=c_offset,
                            position_ids=pos_ids,
                        )
                    else:
                        if lyr.attention_input is None:
                            qh = kh = vh = h_in
                        else:
                            qh, kh, vh = lyr.attention_input(b_states, h_in)
                        if messages is not None:
                            qm, km, vm, mlp_msg = messages.unbind(-2)
                            qh = lyr.q_message_gate(qh, qm)
                            kh = lyr.k_message_gate(kh, km)
                            vh = lyr.v_message_gate(vh, vm)
                        q_in = lyr.q_input_layernorm(qh).to(dtype)
                        k_in = lyr.k_input_layernorm(kh).to(dtype)
                        v_in = lyr.v_input_layernorm(vh).to(dtype)
                        attn_out, _ = lyr.self_attn(
                            hidden_states=q_in,
                            key_hidden_states=k_in,
                            value_hidden_states=v_in,
                            attention_mask=c_masks["full_attention"],
                            relative_distance=r_dists["full_attention"],
                            conv_mask=c_masks["linear_attention"],
                            cache=slot.cache,
                            cache_offset=c_offset,
                            position_ids=pos_ids,
                        )
                        if (
                            v_step == total_steps - 1
                            and clause_token_spans
                            and clause_mass_acc is not None
                        ):
                            compute_l23_post_sink_clause_mass_step(
                                lyr.self_attn,
                                q_in,
                                pos_ids,
                                slot.cache.layers[c_idx].keys,
                                clause_token_spans,
                                clause_mass_acc,
                            )

                    attn_conv = lyr.post_attention_convolution(
                        attn_out, cache=slot.cache, conv_mask=c_masks["linear_attention"], cache_offset=c_offset
                    )
                    res = h_m = attn_conv.float()
                    if lyr.is_block_boundary:
                        b_next = self.torch.cat([b_states, block_res.unsqueeze(-2)], dim=-2)
                    else:
                        b_next = b_states
                        res = h_m = block_res.float() + h_m

                    h_m_pre = lyr.mlp_input(b_next, h_m)[0]
                    if mlp_msg is not None:
                        h_m_pre = lyr.mlp_message_gate(h_m_pre, mlp_msg)
                    z_pre = lyr.post_attention_layernorm(h_m_pre).to(dtype)

                    if v_step in site_targets or v_step in layer_targets:
                        rec = {"pre_mlp": _vec_last(z_pre)}
                        if capture_residual:
                            rec["residual"] = _vec_last(h_m_pre)
                        if v_step in site_targets:
                            captured_sites_out[site_targets[v_step]] = rec
                        if v_step in layer_targets:
                            captured_layers_out[layer_targets[v_step]] = dict(rec)

                    mlp_out = lyr.mlp(z_pre)
                    post_mlp = lyr.post_mlp_convolution(
                        mlp_out, cache=slot.cache, conv_mask=c_masks["linear_attention"], cache_offset=c_offset
                    )
                    post_mlp = self.sidecar_bank.apply_visit_step(
                        resolved_bank, v_step, post_mlp, pre_mlp_input=z_pre
                    )
                    h_out = (res + post_mlp).to(dtype)
                    if has_deflator and deflator is not None:
                        if deflator_last_token_only and v_step == deflator.target_visit:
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
                            h_out = deflator.step_visit(v_step, h_out, active_thinking=True)
                    elif has_passive_v41 and deflator is not None and v_step == deflator.target_visit:
                        deflator.observe_passive_turn_vector(h_out[:, -1:, :])

                    if anc_pos_map is not None and v_step in anc_pos_map:
                        anc_idx = anc_pos_map[v_step]
                        anc_z_buf[anc_idx].copy_(z_pre[0, -1].detach().to(device="cpu", dtype=self.torch.bfloat16))
                        anc_h_buf[anc_idx].copy_(h_out[0, -1].detach().to(device="cpu", dtype=self.torch.bfloat16))
                    return h_out, b_next

                visit_fn = _run_chunk_visit

            v_cursor = 0
            for l_i in range(loop_start):
                hidden, block_states = visit_fn(v_cursor, l_i, hidden, block_states)
                v_cursor += 1
            pre_h, pre_b = hidden, block_states
            n_pre_b = int(pre_b.shape[-2])
            for l_i in range(loop_start, loop_end):
                hidden, block_states = visit_fn(v_cursor, l_i, hidden, block_states)
                v_cursor += 1
            for _pass in range(1, int(cfg.loop_num_passes)):
                prev_b = block_states[..., n_pre_b + 1 :, :]
                prev_h = hidden
                hidden, block_states = pre_h, pre_b
                for loop_li, l_i in enumerate(range(loop_start, loop_end)):
                    msgs = tm.message_input(prev_b, prev_h, loop_li)
                    hidden, block_states = visit_fn(v_cursor, l_i, hidden, block_states, msgs)
                    v_cursor += 1
            for l_i in range(loop_end, int(cfg.num_hidden_layers)):
                hidden, block_states = visit_fn(v_cursor, l_i, hidden, block_states)
                v_cursor += 1

            final_last = tm.final_input(block_states[:, -1:, :, :], hidden[:, -1:, :])[0]
            normed_last = tm.norm(final_last).to(dtype)
            logits_last = self.model.logit_softcap(self.model.lm_head(normed_last).float())
            slot.last_logits = logits_last[0, -1, :].detach().float()

        if anchor_out is not None and anc_z_buf is not None and anc_h_buf is not None:
            anchor_out["mlp_in"] = anc_z_buf
            anchor_out["resid_post"] = anc_h_buf
        slot.last_captured_sites = dict(captured_sites_out)
        slot.last_captured_layers = dict(captured_layers_out)
        return captured_sites_out, captured_layers_out

    def prefill(
        self,
        bank: Any,
        _pen: str = "HarnessPen",
        text: str = "",
        *,
        reset_kv: bool = False,
        token_batches: list[list[int]] | None = None,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[list[int], dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        del _pen
        slot = self._current_slot()
        slot.active_ll_matcher = None
        slot.active_grammar_span_key = None
        slot.utf8_decoder.reset()
        if bool(reset_kv):
            slot.cache = None
            slot.last_logits = None
            slot.session_token_ids.clear()
            slot.session_token_banks.clear()
            slot.role_bank = "Base"
            slot.visit41_turn_history.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_sites.clear()
            slot.last_captured_layers.clear()
            slot.snapshots.clear()
            slot.auto_snapshots.clear()

        if token_batches is not None and len(token_batches) > 0:
            batches = [[int(t) for t in batch] for batch in token_batches]
        elif text:
            batches = [tokenize_tml_v0_wire_text(text, self.plain_codec)]
        else:
            batches = []

        resolved_b = self.sidecar_bank.resolve_bank_key(bank)
        forwarded: list[int] = []
        cap_sites: dict[str, dict[str, list[float]]] = {}
        cap_layers: dict[str, dict[str, list[float]]] = {}
        non_empty_batches = [b for b in batches if b]
        for idx, batch in enumerate(non_empty_batches):
            is_last = idx == len(non_empty_batches) - 1
            self._record_forwarded_tokens(slot, resolved_b, batch)
            cs, cl = self._forward_tokens(
                resolved_b,
                batch,
                capture_sites=capture_sites if is_last else None,
                capture_layers=capture_layers if is_last else None,
                capture_residual=capture_residual,
            )
            forwarded.extend(batch)
            self._save_auto_boundary_snapshot(slot)
            if is_last:
                cap_sites, cap_layers = cs, cl
        return forwarded, cap_sites, cap_layers

    def _sample_from_logits(
        self,
        logits_1d: Any,
        *,
        temperature: float | None = None,
        min_p: float | None = None,
        top_p: float | None = None,
        generator: Any = None,
    ) -> int:
        temp = float(temperature) if temperature is not None else 0.0
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"Invalid sampling temperature: {temperature!r}")
        if temp > 0.0:
            scaled = logits_1d.float() / temp
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = self.torch.sort(scaled, descending=True)
                drop = self.torch.cumsum(self.torch.softmax(sorted_logits, dim=-1), dim=-1) > float(top_p)
                drop[..., 1:], drop[..., 0] = drop[..., :-1].clone(), False
                scaled = scaled.clone()
                scaled[sorted_idx[drop]] = float("-inf")
            probs = self.torch.softmax(scaled, dim=-1)
            if min_p is not None and 0.0 < float(min_p) <= 1.0:
                p_max = probs.max()
                thresh = float(min_p) * p_max
                probs = self.torch.where(probs >= thresh, probs, self.torch.zeros_like(probs))
                p_sum = probs.sum()
                probs = self.torch.where(p_sum > 0.0, probs / p_sum.clamp_min(1e-20), probs)
            if generator is not None and getattr(generator, "device", probs.device) != probs.device:
                probs = probs.to(device=generator.device)
            return int(self.torch.multinomial(probs, num_samples=1, generator=generator).item())
        return int(self.torch.argmax(logits_1d).item())

    def sample_token(
        self,
        bank: Any,
        _pen: str = "PayloadPen",
        phase: str = "PayloadBody",
        allowed_token_ids: list[int] | None = None,
        grammar_spec: dict[str, Any] | str | None = None,
        *,
        temperature: float | None = None,
        min_p: float | None = None,
        top_p: float | None = None,
    ) -> tuple[int, str]:
        del _pen
        slot = self._current_slot()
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
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        slot = self._current_slot()
        tid = int(token_id)
        resolved_b = self.sidecar_bank.resolve_bank_key(bank)
        self._record_forwarded_tokens(slot, resolved_b, [tid])
        return self._forward_tokens(
            resolved_b,
            [tid],
            capture_sites=capture_sites,
            capture_layers=capture_layers,
            capture_residual=capture_residual,
        )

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
    ) -> None:
        """Guard against running `ExoChannel` ISA branches (`200_039..200_056`) on an unpatched
        `<|unused_200050|>` checkpoint without mounted `vocab_patches` (`Alpha P1-4`)."""
        if bool(allow_unpatched_override) or bool(getattr(self, "allow_unpatched_exo_isa", False)):
            return
        if not any(200_039 <= int(b.token_id) <= 200_056 for b in branches):
            return
        if bool(getattr(self.sidecar_bank, "vocab_patches", None)):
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

    def replay_from_snapshot(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Restore `snapshot_id` and chunk-prefill `suffix_spans` (`ADR-08`)."""
        self.select_kv_slot(kv_slot)
        slot = self._current_slot()
        snapshot_id = str(req["snapshot_id"])
        restored_len = slot.snapshots.restore_snapshot(snapshot_id, slot)
        if "prefix_unchanged_tokens" in req and req["prefix_unchanged_tokens"] is not None:
            expected_prefix = int(req["prefix_unchanged_tokens"])
            if expected_prefix != restored_len:
                raise ValueError(
                    f"ReplayFromSnapshot prefix_unchanged_tokens ({expected_prefix}) != snapshot {snapshot_id!r} seq_len ({restored_len})"
                )

        raw_spans = req.get("suffix_spans") or []
        coalesced: list[tuple[str, list[int]]] = []
        replayed_suffix_tokens = 0
        for sp in raw_spans:
            tids = [int(t) for t in (sp.get("token_ids") or [])]
            if not tids:
                continue
            replayed_suffix_tokens += len(tids)
            resolved_b = self.sidecar_bank.resolve_bank_key(sp.get("bank", "Base"))
            if coalesced and coalesced[-1][0] == resolved_b:
                coalesced[-1][1].extend(tids)
            else:
                coalesced.append((resolved_b, list(tids)))

        for bank_key, chunk_ids in coalesced:
            self._record_forwarded_tokens(slot, bank_key, chunk_ids)
            self._forward_tokens(bank_key, chunk_ids)

        self._save_auto_boundary_snapshot(slot)
        seq_len_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
        post_snap = req.get("save_post_replay_snapshot")
        if post_snap is not None and str(post_snap).strip():
            slot.snapshots.save_snapshot(str(post_snap), slot)

        return {
            "status": "replayed_from_snapshot",
            "snapshot_id": snapshot_id,
            "prefix_unchanged_tokens": restored_len,
            "replayed_suffix_tokens": replayed_suffix_tokens,
            "seq_len_after": seq_len_after,
        }

    def splice_kv_slot(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Execute `TipOfPhaseExact` (`KL == 0.0`) or zero-RoPE `4`-token collared `InteriorCollaredSplice` (`ADR-08`)."""
        self.select_kv_slot(kv_slot)
        slot = self._current_slot()
        raw_splice = req.get("splice") if isinstance(req.get("splice"), dict) else req
        if not isinstance(raw_splice, dict) or "regime" not in raw_splice:
            raise ValueError("splice_kv_slot requires a splice specification object")

        regime = str(raw_splice.get("regime", "")).strip().lower()
        if regime not in ("tip_of_phase_exact", "interior_collared_splice"):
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

        def _restore_prefix(target_len: int) -> int:
            if target_len == old_len and slot.cache is not None and int(slot.cache.get_seq_length()) == target_len:
                return 0
            best_snap = self._find_best_prefix_snapshot(slot, target_len)
            if best_snap is not None:
                slot.snapshots.restore_snapshot_object(best_snap, slot)
                start_idx = best_snap.seq_len
            else:
                slot.cache = create_inkling_loop_cache(self.text_config)
                slot.last_logits = None
                slot.session_token_ids.clear()
                slot.session_token_banks.clear()
                start_idx = 0
            if start_idx < target_len:
                for b_key, c_ids in coalesce_bank_token_pairs(old_pairs[start_idx:target_len]):
                    self._record_forwarded_tokens(slot, b_key, c_ids)
                    self._forward_tokens(b_key, c_ids)
            return target_len - start_idx

        if regime == "tip_of_phase_exact":
            _restore_prefix(prefix_unchanged)
            self._save_auto_boundary_snapshot(slot)
            post_snap = req.get("save_post_splice_snapshot")
            if post_snap is not None and str(post_snap).strip():
                slot.snapshots.save_snapshot(str(post_snap), slot)
            seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
            return {
                "status": "kv_slot_spliced",
                "regime": "tip_of_phase_exact",
                "prefix_unchanged_tokens": prefix_unchanged,
                "old_suffix_start_token": old_suffix_start,
                "new_suffix_start_token": new_suffix_start,
                "collar_recompute_tokens": 0,
                "tokens_saved": prefix_unchanged,
                "seq_len_after": seq_after,
            }

        raw_rep = req.get("replacement_spans") or []
        rep_pairs: list[tuple[str, int]] = []
        for sp in raw_rep:
            b_k = self.sidecar_bank.resolve_bank_key(sp.get("bank", "Base"))
            for t in sp.get("token_ids") or ():
                rep_pairs.append((b_k, int(t)))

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
            common_tail = 0
            max_common = min(len(post_prefix_rep), len(old_cand_tail))
            while (
                common_tail < max_common
                and post_prefix_rep[-1 - common_tail] == old_cand_tail[-1 - common_tail]
            ):
                common_tail += 1
            if common_tail > 0:
                middle_pairs = post_prefix_rep[:-common_tail]
                tail_pairs = post_prefix_rep[-common_tail:]
            else:
                middle_pairs = post_prefix_rep
                tail_pairs = []

        tail_len = len(tail_pairs)
        collar_eff = collar_req if collar_req > 0 else INKLING_COLLAR_TOKENS
        max_ring = max(1, int(self.text_config.sliding_window_size) - 1)
        reused_swa_len = (
            min(tail_len - collar_eff, max_ring)
            if (slot.cache is not None and tail_len > collar_eff)
            else 0
        )

        old_swa_tail: dict[int, tuple[Any, Any, Any, Any]] = {}
        prelude_swa_limit = max(0, int(self.text_config.loop_layer_index_start) - 1)
        if reused_swa_len > 0 and slot.cache is not None:
            for v_step in range(min(prelude_swa_limit, self.topology.total_visit_steps)):
                c_idx = visit_to_cache_idx(v_step, self.topology)
                c_lyr = slot.cache.layers[c_idx]
                if (
                    getattr(c_lyr, "is_sliding", False)
                    and bool(getattr(c_lyr, "is_initialized", False))
                    and c_lyr.keys is not None
                    and c_lyr.values is not None
                    and int(c_lyr.keys.shape[-2]) >= reused_swa_len
                ):
                    c0 = c_lyr.conv_states.get(0)
                    c1 = c_lyr.conv_states.get(1)
                    old_swa_tail[v_step] = (
                        c_lyr.keys[:, :, -reused_swa_len:, :].detach().clone(),
                        c_lyr.values[:, :, -reused_swa_len:, :].detach().clone(),
                        c0.detach().clone() if c0 is not None else None,
                        c1.detach().clone() if c1 is not None else None,
                    )
            if not old_swa_tail:
                reused_swa_len = 0

        prefix_recomputed = _restore_prefix(prefix_unchanged)
        recompute_tail_part = tail_pairs[: tail_len - reused_swa_len]
        for b_key, c_ids in coalesce_bank_token_pairs([*middle_pairs, *recompute_tail_part]):
            self._record_forwarded_tokens(slot, b_key, c_ids)
            self._forward_tokens(b_key, c_ids)

        if reused_swa_len > 0:
            forward_swa_reused_tail_with_selective_global_refresh(
                self,
                slot,
                tail_pairs[tail_len - reused_swa_len :],
                old_swa_tail,
            )

        self._save_auto_boundary_snapshot(slot)
        post_snap = req.get("save_post_splice_snapshot")
        if post_snap is not None and str(post_snap).strip():
            slot.snapshots.save_snapshot(str(post_snap), slot)

        seq_after = int(slot.cache.get_seq_length()) if slot.cache is not None else 0
        collar_recomputed = min(collar_eff, tail_len) if tail_len > 0 else min(collar_eff, prefix_unchanged)
        tokens_saved = max(0, prefix_unchanged - prefix_recomputed) + reused_swa_len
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

    def capture_visit48_sidecar(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        outcome = capture_visit48_safetensors(
            self,
            Path(req["output_safetensors_path"]),
            site_steps=req.get("site_steps"),
            spans=req.get("spans"),
            top_k_coda_logits=int(req.get("top_k_coda_logits", 16) or 16),
            kv_slot=kv_slot,
            payload_grammar=req.get("payload_grammar"),
        )
        return {"status": "captured_visit48_sidecar", **outcome}


def strip_completed_thinking_spans(
    spans: list[dict[str, Any]],
    resolved_orient_bank: str,
) -> list[dict[str, Any]]:
    """Mirror `InklingExoIsaProtocol::strip_completed_thinking_spans` on pre-strip `spans`."""
    has_thinking = any(
        sp.get("phase") in ("ThinkingBody", "PostModePrefill", "PlanBody", "PostThinkingPrefill")
        for sp in spans
    )
    if not has_thinking:
        return [dict(sp) for sp in spans]
    out: list[dict[str, Any]] = []
    for sp in spans:
        phase = sp.get("phase")
        if phase == "TurnOpenPrefill":
            out.append(
                {
                    "step_index": len(out),
                    "phase": "TurnOpenPrefill",
                    "pen": "HarnessPen",
                    "producer_bank": None,
                    "consumer_bank": resolved_orient_bank,
                    "text": "<|message_model|>",
                    "token_ids": [TOK_MESSAGE_MODEL],
                }
            )
        elif phase in ("ThinkingBody", "PostModePrefill", "PlanBody", "PostThinkingPrefill"):
            continue
        else:
            copied = dict(sp)
            copied["step_index"] = len(out)
            out.append(copied)
    return out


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


def handle_inkling_worker_request(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch `Inkling` dumb-tensor JSON-over-stdio ops (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-09`, `ADR-10`)."""
    op = req.get("op")
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_k = int(req.get("top_k_competitors", 2))
    top_fn = getattr(engine, "top_competitor_token_ids", lambda _k: [])

    if op == "runtime_metadata":
        return {
            "status": "runtime_metadata",
            "provenance": engine.runtime_provenance,
            "available_banks": sorted(b for b in getattr(engine, "available_banks", []) if b != "Base"),
        }

    if op == "clone_kv_slot":
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is None or not str(raw_dst).strip():
            raise ValueError("clone_kv_slot requires a non-empty dst_kv_slot")
        src_id = _normalize_kv_slot_id(req.get("src_kv_slot"))
        dst_id = _normalize_kv_slot_id(raw_dst)
        if hasattr(engine, "clone_kv_slot_with_role"):
            return engine.clone_kv_slot_with_role(
                src_id,
                dst_id,
                dst_role_bank=req.get("dst_role_bank"),
                reprefill_spans=req.get("reprefill_spans"),
            )
        existed = bool(engine.clone_kv_slot(src_id, dst_id))
        return {
            "status": "kv_slot_cloned",
            "kv_slot": dst_id,
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": existed,
            "reprefilled": False,
            "seq_len": 0,
        }

    if op == "generate_span_batch":
        return engine.generate_span_batch(req.get("specs"), kv_slot=slot_id)

    if op == "drop_kv_slot":
        existed = bool(engine.drop_kv_slot(slot_id))
        return {"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}

    if op == "page_inactive_slots":
        raw_active = req.get("active_kv_slots") or []
        if not isinstance(raw_active, list):
            raise ValueError("page_inactive_slots requires a list of active_kv_slots")
        return engine.page_inactive_slots(raw_active)

    if op in (
        "reset_session",
        "reset_task_state",
        "begin_task",
        "prefill",
        "sample_token",
        "consume_token",
        "generate_span",
        "replay_from_snapshot",
        "splice_kv_slot",
        "capture_visit48_sidecar",
    ):
        engine.select_kv_slot(slot_id)

    if op == "reset_session":
        engine.reset_session()
        return {"status": "prefilled", "token_ids": []}

    if op in ("reset_task_state", "begin_task"):
        engine.reset_task_execution_state()
        return {"status": "prefilled", "token_ids": []}

    if op == "prefill":
        layers, legacy_single, sites, cap_res = _resolve_capture_args(req)
        tids, cap_sites, cap_layers = engine.prefill(
            req.get("bank", "Base"),
            req.get("pen", "HarnessPen"),
            req.get("text", ""),
            reset_kv=bool(req.get("reset_kv", False)),
            token_batches=req.get("token_batches"),
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp: dict[str, Any] = {"status": "prefilled", "token_ids": tids}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "sample_token":
        top_ids = top_fn(top_k)
        tid, piece = engine.sample_token(
            req.get("bank", "Base"),
            req.get("pen", "PayloadPen"),
            req.get("phase", "PayloadBody"),
            req.get("allowed_token_ids"),
            req.get("grammar_spec"),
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
        cap_sites, cap_layers = engine.consume_token(
            req.get("bank", "Base"),
            cid,
            capture_sites=sites,
            capture_layers=layers,
            capture_residual=cap_res,
        )
        resp = {"status": "consumed_token", "token_ids": [cid]}
        if top_ids := top_fn(top_k):
            resp["top_token_ids"] = top_ids
        _attach_captures(resp, cap_layers, cap_sites, legacy_single)
        return resp

    if op == "generate_span":
        return engine.generate_span(req, kv_slot=slot_id)

    if op == "replay_from_snapshot":
        return engine.replay_from_snapshot(req, kv_slot=slot_id)

    if op == "splice_kv_slot":
        return engine.splice_kv_slot(req, kv_slot=slot_id)

    if op == "capture_visit48_sidecar":
        return engine.capture_visit48_sidecar(req, kv_slot=slot_id)

    return {"status": "unknown_op", "op": "" if op is None else str(op)}


InklingStdioWorker = LiveInkling2LoopEngine
