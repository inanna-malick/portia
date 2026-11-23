"""`LiveInkling2LoopEngine` driving 1-RTT `GenerateSpan` with two-stage `RoutedSpanBranch` switching (`ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from qwen_worker.cartridge import _load_explicit_cartridge_file, cartridge_family
from qwen_worker.checkpoint import (
    _load_checkpoint_local_first,
    _resolve_startup_load_dtype,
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

from .attention_kernels import InklingCompiledDecodeKernels
from .kv_snapshots import (
    TurnBoundarySnapshotStore,
    create_inkling_loop_cache,
    enforce_no_record_past,
)
from .sidecar_banks import VisitStepSidecarBank
from .visit48_capture import capture_visit48_safetensors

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
TOK_INVOKE_TOOL_JSON: int = 200_049
TOK_IMAGE_PLACEHOLDER: int = 200_054
TOK_INVOKE_TOOL_TEXT: int = 200_057

_SPECIAL_TOKEN_STRINGS: dict[int, str] = {
    TOK_MESSAGE_USER: "<|message_user|>",
    TOK_MESSAGE_MODEL: "<|message_model|>",
    TOK_MESSAGE_SYSTEM: "<|message_system|>",
    TOK_MESSAGE_TOOL: "<|message_tool|>",
    TOK_CONTENT_TEXT: "<|content_text|>",
    TOK_CONTENT_IMAGE: "<|content_image|>",
    TOK_MODEL_END_SAMPLING: "<|content_model_end_sampling|>",
    TOK_CONTENT_THINKING: "<|content_thinking|>",
    TOK_END_MESSAGE: "<|end_message|>",
    TOK_CONTENT_TOOL_ERROR: "<|content_tool_error|>",
    TOK_CONTENT_XML: "<|content_xml|>",
    TOK_INVOKE_TOOL_JSON: "<|content_invoke_tool_json|>",
    TOK_IMAGE_PLACEHOLDER: "<|unused_200054|>",
    TOK_INVOKE_TOOL_TEXT: "<|content_invoke_tool_text|>",
}

_TML_ROLE_OPENERS: tuple[tuple[str, int], ...] = (
    ("<|message_user|>", TOK_MESSAGE_USER),
    ("<|message_model|>", TOK_MESSAGE_MODEL),
    ("<|message_system|>", TOK_MESSAGE_SYSTEM),
    ("<|message_tool|>", TOK_MESSAGE_TOOL),
)

_TML_ROLE_CONTENT_OPENERS: tuple[tuple[str, int], ...] = (
    ("<|content_text|>", TOK_CONTENT_TEXT),
    ("<|content_thinking|>", TOK_CONTENT_THINKING),
    ("<|content_tool_error|>", TOK_CONTENT_TOOL_ERROR),
    ("<|content_xml|>", TOK_CONTENT_XML),
    ("<|content_invoke_tool_json|>", TOK_INVOKE_TOOL_JSON),
    ("<|content_invoke_tool_text|>", TOK_INVOKE_TOOL_TEXT),
)

_TML_BOUNDARY_CONTINUATION_OPENERS: tuple[tuple[str, int], ...] = (
    ("<|content_text|>", TOK_CONTENT_TEXT),
    ("<|content_invoke_tool_json|>", TOK_INVOKE_TOOL_JSON),
    ("<|content_invoke_tool_text|>", TOK_INVOKE_TOOL_TEXT),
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
    """Tokenize `tml_v0` framed wire text into exact `200_000..200_057` envelope IDs while encoding inner bodies strictly via `PlainVocabCodec` (`< 199_998`, `ADR-12`)."""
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
                    if idx >= 0 and (best is None or idx < best[0]):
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
class RoutedBranchSpec:
    branch_id: str
    route: str
    header_token_ids: tuple[int, ...]
    payload_bank: str
    grammar_spec: dict[str, Any] | str | None
    max_payload_tokens: int
    header_prefix_text: str = ""
    mode_label_token_ids: tuple[int, ...] = ()
    matcher_ff_token_ids: tuple[int, ...] = ()
    mode_label_text: str = ""


@dataclasses.dataclass
class _InklingKvSlotState:
    cache: Any = None
    last_logits: Any = None
    session_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_step_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_captured_sites: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    last_captured_layers: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    active_ll_matcher: Any = None
    active_grammar_span_key: tuple[str, str] | None = None
    utf8_decoder: IncrementalUtf8Decoder = dataclasses.field(default_factory=IncrementalUtf8Decoder)
    snapshots: TurnBoundarySnapshotStore = dataclasses.field(default_factory=TurnBoundarySnapshotStore)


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


class LiveInkling2LoopEngine:
    """`48`-visit `Inkling2LoopForCausalLM` dumb-tensor worker engine (`ADR-06`, `ADR-08`, `ADR-10`)."""

    def __init__(
        self,
        model_path: str = "thinkingmachines/Inkling-2-Mini",
        cartridge_json: str | None = None,
        *,
        model_family: str | None = None,
        allow_cartridge_model_mismatch: bool = False,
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

        tokenizer, model, loaded_revision, resolved = _load_checkpoint_local_first(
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
    ) -> None:
        self.model = model
        self.text_model = unwrap_inkling_text_model(model)
        self.text_config = self.text_model.config
        self.tokenizer = tokenizer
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
        self._kv_slots: dict[str, _InklingKvSlotState] = {
            "default": _InklingKvSlotState(
                snapshots=TurnBoundarySnapshotStore(topology=self.topology)
            )
        }
        self._active_kv_slot_id = "default"
        provenance["cartridge_mounted"] = bool(self.sidecar_bank.is_mounted)
        self.runtime_provenance = provenance

    @property
    def available_banks(self) -> list[str]:
        return self.sidecar_bank.available_banks

    def _new_slot_state(self) -> _InklingKvSlotState:
        return _InklingKvSlotState(snapshots=TurnBoundarySnapshotStore(topology=self.topology))

    def _current_slot(self) -> _InklingKvSlotState:
        slot = self._kv_slots.get(self._active_kv_slot_id)
        if slot is None:
            slot = self._new_slot_state()
            self._kv_slots[self._active_kv_slot_id] = slot
        return slot

    def select_kv_slot(self, raw_slot: Any = None) -> str:
        slot_id = _normalize_kv_slot_id(raw_slot)
        if slot_id not in self._kv_slots:
            self._kv_slots[slot_id] = self._new_slot_state()
        self._active_kv_slot_id = slot_id
        return slot_id

    def clone_kv_slot(self, src_slot: Any, dst_slot: Any) -> bool:
        import copy

        src_id = _normalize_kv_slot_id(src_slot)
        dst_id = _normalize_kv_slot_id(dst_slot)
        if src_id == dst_id:
            return src_id in self._kv_slots
        src = self._kv_slots.get(src_id)
        if src is None:
            self._kv_slots[dst_id] = self._new_slot_state()
            return False
        cloned_cache = copy.deepcopy(src.cache) if src.cache is not None else None
        if cloned_cache is not None:
            enforce_no_record_past(cloned_cache)
        self._kv_slots[dst_id] = _InklingKvSlotState(
            cache=cloned_cache,
            last_logits=src.last_logits.detach().clone() if src.last_logits is not None else None,
            session_token_ids=list(src.session_token_ids),
            last_step_token_ids=list(src.last_step_token_ids),
            last_captured_sites=copy.deepcopy(src.last_captured_sites),
            last_captured_layers=copy.deepcopy(src.last_captured_layers),
            active_ll_matcher=src.active_ll_matcher.deep_copy() if src.active_ll_matcher is not None else None,
            active_grammar_span_key=src.active_grammar_span_key,
            utf8_decoder=src.utf8_decoder.clone(),
            snapshots=src.snapshots.clone_store(),
        )
        return True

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
            removed.session_token_ids.clear()
            return True
        return False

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
        slot.last_captured_sites.clear()
        slot.last_captured_layers.clear()
        slot.snapshots.clear()
        self.reset_task_execution_state()
        self.active_bank = "Base"

    def close(self) -> None:
        for slot in self._kv_slots.values():
            slot.cache = None
            slot.last_logits = None
            slot.active_ll_matcher = None
            slot.snapshots.clear()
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

    def _forward_tokens(
        self,
        bank: Any,
        ids: list[int],
        *,
        capture_sites: list[LoopSiteKey] | None = None,
        capture_layers: list[int] | None = None,
        capture_residual: bool = False,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
        if not ids:
            return {}, {}
        slot = self._current_slot()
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

        captured_sites_out: dict[str, dict[str, list[float]]] = {}
        captured_layers_out: dict[str, dict[str, list[float]]] = {}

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
                    return (res + post_mlp).to(dtype), b_next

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
                    return (res + post_mlp).to(dtype), b_next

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
            slot.last_step_token_ids.clear()
            slot.last_captured_sites.clear()
            slot.last_captured_layers.clear()
            slot.snapshots.clear()

        if token_batches is not None and len(token_batches) > 0:
            batches = [[int(t) for t in batch] for batch in token_batches]
        elif text:
            batches = [tokenize_tml_v0_wire_text(text, self.plain_codec)]
        else:
            batches = []

        forwarded: list[int] = []
        cap_sites: dict[str, dict[str, list[float]]] = {}
        cap_layers: dict[str, dict[str, list[float]]] = {}
        non_empty_batches = [b for b in batches if b]
        for idx, batch in enumerate(non_empty_batches):
            is_last = idx == len(non_empty_batches) - 1
            slot.session_token_ids.extend(batch)
            cs, cl = self._forward_tokens(
                bank,
                batch,
                capture_sites=capture_sites if is_last else None,
                capture_layers=capture_layers if is_last else None,
                capture_residual=capture_residual,
            )
            forwarded.extend(batch)
            if is_last:
                cap_sites, cap_layers = cs, cl
        return forwarded, cap_sites, cap_layers

    def _sample_from_logits(
        self,
        logits_1d: Any,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        generator: Any = None,
    ) -> int:
        temp = float(temperature) if temperature is not None else 0.0
        if temp > 0.0:
            scaled = logits_1d.float() / temp
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = self.torch.sort(scaled, descending=True)
                drop = self.torch.cumsum(self.torch.softmax(sorted_logits, dim=-1), dim=-1) > float(top_p)
                drop[..., 1:], drop[..., 0] = drop[..., :-1].clone(), False
                scaled = scaled.clone()
                scaled[sorted_idx[drop]] = float("-inf")
            probs = self.torch.softmax(scaled, dim=-1)
            if generator is not None and probs.device.type != "cpu":
                probs = probs.cpu()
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

        next_tid = self._sample_from_logits(logits, temperature=temperature, top_p=top_p)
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
        slot.session_token_ids.append(tid)
        return self._forward_tokens(
            bank,
            [tid],
            capture_sites=capture_sites,
            capture_layers=capture_layers,
            capture_residual=capture_residual,
        )

    def _parse_routed_branch(self, raw_b: dict[str, Any]) -> RoutedBranchSpec:
        branch_id = str(raw_b["branch_id"])
        route = str(raw_b["route"]).strip().lower()
        header_prefix_text = str(raw_b.get("header_prefix_text", ""))
        raw_hdr_ids = tuple(int(t) for t in (raw_b.get("header_token_ids") or ()))
        payload_bank = normalize_bank_key(raw_b.get("payload_bank", "Base"))
        grammar_spec = raw_b.get("grammar_spec")
        max_payload_tokens = max(1, int(raw_b.get("max_payload_tokens", 512)))

        if route == "invoke_tool_json":
            if TOK_INVOKE_TOOL_JSON in raw_hdr_ids:
                sep = raw_hdr_ids.index(TOK_INVOKE_TOOL_JSON)
                mode_label_ids = raw_hdr_ids
                ff_ids = raw_hdr_ids[sep + 1 :]
            else:
                fn_ids = tuple(self.plain_codec.encode_plain(branch_id))
                hdr_plain = raw_hdr_ids if raw_hdr_ids else tuple(self.plain_codec.encode_plain(header_prefix_text))
                self.plain_codec.validate_plain_ids(hdr_plain)
                mode_label_ids = (*fn_ids, TOK_INVOKE_TOOL_JSON, *hdr_plain)
                ff_ids = hdr_plain
            mode_label_text = f"{branch_id}<|content_invoke_tool_json|>{header_prefix_text}"
        elif route == "invoke_tool_text":
            if TOK_INVOKE_TOOL_TEXT in raw_hdr_ids:
                sep = raw_hdr_ids.index(TOK_INVOKE_TOOL_TEXT)
                mode_label_ids = raw_hdr_ids
                ff_ids = raw_hdr_ids[sep + 1 :]
            else:
                fn_ids = tuple(self.plain_codec.encode_plain(branch_id))
                hdr_plain = raw_hdr_ids if raw_hdr_ids else tuple(self.plain_codec.encode_plain(header_prefix_text))
                self.plain_codec.validate_plain_ids(hdr_plain)
                mode_label_ids = (*fn_ids, TOK_INVOKE_TOOL_TEXT, *hdr_plain)
                ff_ids = hdr_plain
            mode_label_text = f"{branch_id}<|content_invoke_tool_text|>{header_prefix_text}"
        elif route == "content_text":
            if raw_hdr_ids and raw_hdr_ids[0] == TOK_CONTENT_TEXT:
                mode_label_ids = raw_hdr_ids
                ff_ids = raw_hdr_ids[1:]
            else:
                hdr_plain = raw_hdr_ids if raw_hdr_ids else tuple(self.plain_codec.encode_plain(header_prefix_text))
                self.plain_codec.validate_plain_ids(hdr_plain)
                mode_label_ids = (TOK_CONTENT_TEXT, *hdr_plain)
                ff_ids = hdr_plain
            mode_label_text = f"<|content_text|>{header_prefix_text}"
        else:
            raise ValueError(f"Unsupported TmlRouteTag {route!r}")

        return RoutedBranchSpec(
            branch_id=branch_id,
            route=route,
            header_token_ids=raw_hdr_ids,
            payload_bank=payload_bank,
            grammar_spec=grammar_spec,
            max_payload_tokens=max_payload_tokens,
            header_prefix_text=header_prefix_text,
            mode_label_token_ids=mode_label_ids,
            matcher_ff_token_ids=ff_ids,
            mode_label_text=mode_label_text,
        )

    def generate_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Decode optional `<|content_thinking|>`, route header tokens under `OrientTrunk`, switch to `(payload_bank, grammar_spec)`, and strip thinking via snapshot rollback (`ΔKV == 0.0`)."""
        self.select_kv_slot(kv_slot)
        slot = self._current_slot()
        if slot.cache is None:
            slot.cache = create_inkling_loop_cache(self.text_config)
        slot.active_ll_matcher = None
        slot.active_grammar_span_key = None

        raw_branches = req.get("routed_branches") or []
        if not raw_branches:
            raise ValueError("generate_span requires at least one RoutedSpanBranch")
        branches = [self._parse_routed_branch(b) for b in raw_branches]

        pre_snap_id = req.get("save_pre_turn_snapshot")
        if pre_snap_id is not None and str(pre_snap_id).strip():
            slot.snapshots.save_snapshot(str(pre_snap_id), slot)

        orient_bank_req = req.get("orient_bank", "OrientTrunk")
        resolved_orient_bank = self.sidecar_bank.resolve_bank_key(orient_bank_req)
        temperature = req.get("temperature")
        seed = req.get("seed")
        generator = None
        if seed is not None:
            generator = self.torch.Generator(device="cpu")
            generator.manual_seed(int(seed))

        capture_sites = [_parse_site_coord_item(x) for x in (req.get("capture_sites") or [])]
        capture_residual = bool(req.get("capture_residual", False))
        captured_sites_final: dict[str, dict[str, list[float]]] = {}

        thinking_spec = req.get("thinking_phase")
        thinking_token_ids: list[int] = []
        thinking_text = ""
        thinking_truncated = False
        thinking_stripped_from_kv = False
        resolved_thinking_bank = "Base"
        internal_rollback_key = "__internal_pre_thinking_rollback__"

        if thinking_spec is not None:
            strip_thinking = bool(thinking_spec.get("strip_completed_thinking_from_kv", True))
            resolved_thinking_bank = self.sidecar_bank.resolve_bank_key(thinking_spec.get("bank", "Base"))
            max_think_tokens = max(0, int(thinking_spec.get("max_tokens", 0)))

            if strip_thinking:
                slot.snapshots.save_snapshot(internal_rollback_key, slot)

            open_think = [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
            slot.session_token_ids.extend(open_think)
            self._forward_tokens(resolved_thinking_bank, open_think)

            think_utf8 = IncrementalUtf8Decoder()
            think_pieces: list[str] = []
            saw_end_thinking = False
            for _ in range(max_think_tokens):
                t_logits = slot.last_logits.detach().float().clone()
                self.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                    t_logits,
                    allow_stop=True,
                    legal_stop_token_ids=(TOK_END_MESSAGE,),
                )
                t_tid = self._sample_from_logits(t_logits, temperature=temperature, generator=generator)
                if t_tid == TOK_END_MESSAGE:
                    saw_end_thinking = True
                    break
                thinking_token_ids.append(t_tid)
                think_pieces.append(think_utf8.push_token_bytes(self._raw_token_bytes(t_tid), final=False))
                slot.session_token_ids.append(t_tid)
                self._forward_tokens(resolved_thinking_bank, [t_tid])

            think_pieces.append(think_utf8.push_token_bytes(b"", final=True))
            thinking_text = "".join(think_pieces)
            thinking_truncated = (not saw_end_thinking) and (max_think_tokens > 0)

            post_think = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL]
            slot.session_token_ids.extend(post_think)
            cs_orient, _ = self._forward_tokens(
                resolved_orient_bank,
                post_think,
                capture_sites=capture_sites if not strip_thinking else None,
                capture_residual=capture_residual,
            )
            if cs_orient:
                captured_sites_final.update(cs_orient)
        else:
            strip_thinking = False
            open_turn = [TOK_MESSAGE_MODEL]
            slot.session_token_ids.extend(open_turn)
            cs_orient, _ = self._forward_tokens(
                resolved_orient_bank,
                open_turn,
                capture_sites=capture_sites,
                capture_residual=capture_residual,
            )
            if cs_orient:
                captured_sites_final.update(cs_orient)

        # Stage 1 (`OrientTrunk`): route across candidate branches' `mode_label_token_ids`
        candidates = list(branches)
        emitted_header: list[int] = []
        cursor = 0
        while True:
            if len(candidates) == 1:
                chosen_branch = candidates[0]
                rem = list(chosen_branch.mode_label_token_ids[cursor:])
                if rem:
                    slot.session_token_ids.extend(rem)
                    self._forward_tokens(resolved_orient_bank, rem)
                    emitted_header.extend(rem)
                break
            allowed_next = sorted(
                {b.mode_label_token_ids[cursor] for b in candidates if cursor < len(b.mode_label_token_ids)}
            )
            if not allowed_next:
                chosen_branch = candidates[0]
                break
            r_logits = slot.last_logits.detach().float().clone()
            masked = r_logits.clone().fill_(float("-inf"))
            for tid in allowed_next:
                if 0 <= tid < int(r_logits.shape[-1]):
                    masked[tid] = r_logits[tid]
            picked_tid = self._sample_from_logits(masked, temperature=temperature, generator=generator)
            candidates = [
                b
                for b in candidates
                if cursor < len(b.mode_label_token_ids) and b.mode_label_token_ids[cursor] == picked_tid
            ]
            slot.session_token_ids.append(picked_tid)
            self._forward_tokens(resolved_orient_bank, [picked_tid])
            emitted_header.append(picked_tid)
            cursor += 1

        # Stage 2 (`ExoPayload:<tool>` + `LLMatcher` fast-forwarded over `header_prefix_text`)
        resolved_payload_bank = self.sidecar_bank.resolve_bank_key(chosen_branch.payload_bank)
        matcher = self.grammar_cache.acquire_matcher(chosen_branch.grammar_spec)
        if matcher is not None:
            matcher = self.grammar_cache.fast_forward_prefix(
                matcher,
                header_prefix_text=chosen_branch.header_prefix_text,
                header_token_ids=chosen_branch.matcher_ff_token_ids,
                ll_tokenizer=self.ll_tokenizer,
            )

        payload_token_ids: list[int] = []
        payload_utf8 = IncrementalUtf8Decoder()
        payload_pieces: list[str] = []
        closed_with_end_msg = False
        require_non_ws = matcher is None and chosen_branch.route in ("content_text", "invoke_tool_text")
        has_non_ws_payload = bool(chosen_branch.header_prefix_text.strip())

        while len(payload_token_ids) < chosen_branch.max_payload_tokens:
            if (
                matcher is not None
                and not matcher.is_accepting()
                and hasattr(matcher, "compute_ff_tokens")
            ):
                rem_budget = chosen_branch.max_payload_tokens - len(payload_token_ids)
                ff_tids = [int(t) for t in matcher.compute_ff_tokens()[:rem_budget]]
                if ff_tids and all(0 <= t < self.natural_vocab_limit for t in ff_tids):
                    if not matcher.consume_tokens(ff_tids):
                        raise RuntimeError(
                            f"llguidance matcher rejected ff_tokens {ff_tids}: {matcher.get_error()}"
                        )
                    for ft in ff_tids:
                        piece = payload_utf8.push_token_bytes(self._raw_token_bytes(ft), final=False)
                        if piece.strip():
                            has_non_ws_payload = True
                        payload_pieces.append(piece)
                    payload_token_ids.extend(ff_tids)
                    slot.session_token_ids.extend(ff_tids)
                    self._forward_tokens(resolved_payload_bank, ff_tids)
                    continue

            step_idx = len(payload_token_ids)
            p_logits = slot.last_logits.detach().float().clone()
            if require_non_ws and not has_non_ws_payload:
                self.bitmask_buffer.apply_plain_and_stop_seal_inplace(
                    p_logits,
                    allow_stop=False,
                    legal_stop_token_ids=(TOK_END_MESSAGE,),
                )
                if step_idx == chosen_branch.max_payload_tokens - 1:
                    for ws_str in (" ", "\t", "\n", "\r"):
                        for ws_tid in self.plain_codec.encode_plain(ws_str):
                            if 0 <= ws_tid < int(p_logits.shape[-1]):
                                p_logits[ws_tid] = float("-inf")
            else:
                self.bitmask_buffer.apply_matcher_mask_inplace(
                    matcher,
                    p_logits,
                    legal_stop_token_ids=(TOK_END_MESSAGE,),
                )
            if not bool(self.torch.isfinite(p_logits).any().item()):
                raise RuntimeError("No legal payload tokens remain under grammar_spec")
            p_tid = self._sample_from_logits(p_logits, temperature=temperature, generator=generator)
            if p_tid == TOK_END_MESSAGE:
                closed_with_end_msg = True
                break
            if matcher is not None:
                if not matcher.consume_token(p_tid):
                    raise RuntimeError(
                        f"llguidance matcher rejected payload token {p_tid}: {matcher.get_error()}"
                    )
            payload_token_ids.append(p_tid)
            piece = payload_utf8.push_token_bytes(self._raw_token_bytes(p_tid), final=False)
            if piece.strip():
                has_non_ws_payload = True
            payload_pieces.append(piece)
            slot.session_token_ids.append(p_tid)
            self._forward_tokens(resolved_payload_bank, [p_tid])

        payload_pieces.append(payload_utf8.push_token_bytes(b"", final=True))
        body_suffix_text = "".join(payload_pieces)
        if not closed_with_end_msg and matcher is not None and not matcher.is_accepting():
            raise RuntimeError(
                f"max_payload_tokens ({chosen_branch.max_payload_tokens}) exhausted before grammar_spec accepted"
            )

        close_tokens = [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]
        if thinking_spec is not None and strip_thinking:
            thinking_stripped_from_kv = True
            slot.snapshots.restore_snapshot(internal_rollback_key, slot)
            slot.snapshots._snapshots.pop(internal_rollback_key, None)

            # Re-forward stripped action-only spans cleanly (`ΔKV == 0.0` vs fresh stripped tape!)
            if capture_sites:
                slot.session_token_ids.append(TOK_MESSAGE_MODEL)
                cs_re, _ = self._forward_tokens(
                    resolved_orient_bank,
                    [TOK_MESSAGE_MODEL],
                    capture_sites=capture_sites,
                    capture_residual=capture_residual,
                )
                captured_sites_final.update(cs_re)
                if emitted_header:
                    slot.session_token_ids.extend(emitted_header)
                    self._forward_tokens(resolved_orient_bank, emitted_header)
            else:
                orient_chunk = [TOK_MESSAGE_MODEL, *emitted_header]
                slot.session_token_ids.extend(orient_chunk)
                self._forward_tokens(resolved_orient_bank, orient_chunk)

            if payload_token_ids:
                slot.session_token_ids.extend(payload_token_ids)
                self._forward_tokens(resolved_payload_bank, payload_token_ids)
            slot.session_token_ids.extend(close_tokens)
            self._forward_tokens("Base", close_tokens)
        else:
            slot.session_token_ids.extend(close_tokens)
            self._forward_tokens("Base", close_tokens)

        post_snap_id = req.get("save_post_turn_snapshot")
        if post_snap_id is not None and str(post_snap_id).strip():
            slot.snapshots.save_snapshot(str(post_snap_id), slot)

        spans: list[dict[str, Any]] = []

        def _push_span(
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
                    "phase": phase,
                    "pen": pen,
                    "producer_bank": prod_bank,
                    "consumer_bank": cons_bank,
                    "text": text,
                    "token_ids": list(tids),
                }
            )

        if thinking_spec is not None and not thinking_stripped_from_kv:
            _push_span(
                "TurnOpenPrefill",
                "HarnessPen",
                None,
                resolved_thinking_bank,
                "<|message_model|><|content_thinking|>",
                [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING],
            )
            if thinking_token_ids:
                _push_span(
                    "ThinkingBody",
                    "PayloadPen",
                    resolved_thinking_bank,
                    resolved_thinking_bank,
                    thinking_text,
                    thinking_token_ids,
                )
            _push_span(
                "PostThinkingPrefill",
                "HarnessPen",
                None,
                resolved_orient_bank,
                "<|end_message|><|message_model|>",
                [TOK_END_MESSAGE, TOK_MESSAGE_MODEL],
            )
        else:
            _push_span(
                "TurnOpenPrefill",
                "HarnessPen",
                None,
                resolved_orient_bank,
                "<|message_model|>",
                [TOK_MESSAGE_MODEL],
            )

        _push_span(
            "ModeLabel",
            "RouterPen",
            resolved_orient_bank,
            resolved_orient_bank,
            chosen_branch.mode_label_text,
            emitted_header,
        )
        if payload_token_ids:
            _push_span(
                "PayloadBody",
                "PayloadPen",
                resolved_payload_bank,
                resolved_payload_bank,
                body_suffix_text,
                payload_token_ids,
            )
        _push_span(
            "PayloadBody",
            "PayloadPen",
            resolved_payload_bank,
            "Base",
            "<|end_message|>",
            [TOK_END_MESSAGE],
        )
        _push_span(
            "TurnComplete",
            "HarnessPen",
            None,
            "Base",
            "<|content_model_end_sampling|>",
            [TOK_MODEL_END_SAMPLING],
        )

        resp: dict[str, Any] = {
            "status": "generated_span",
            "selected_branch_id": chosen_branch.branch_id,
            "thinking_token_ids": thinking_token_ids,
            "thinking_text": thinking_text,
            "thinking_truncated": thinking_truncated,
            "thinking_stripped_from_kv": thinking_stripped_from_kv,
            "header_token_ids": emitted_header,
            "payload_token_ids": payload_token_ids,
            "payload_text": chosen_branch.header_prefix_text + body_suffix_text,
            "close_token_ids": close_tokens,
            "seq_len_after": int(slot.cache.get_seq_length()),
            "spans": spans,
        }
        if captured_sites_final:
            resp["captured_sites"] = captured_sites_final
        return resp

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
            slot.session_token_ids.extend(chunk_ids)
            self._forward_tokens(bank_key, chunk_ids)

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

    def capture_visit48_sidecar(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        outcome = capture_visit48_safetensors(
            self,
            Path(req["output_safetensors_path"]),
            site_steps=req.get("site_steps"),
            spans=req.get("spans"),
            top_k_coda_logits=int(req.get("top_k_coda_logits", 16) or 16),
            kv_slot=kv_slot,
        )
        return {"status": "captured_visit48_sidecar", **outcome}


InklingStdioWorker = LiveInkling2LoopEngine
