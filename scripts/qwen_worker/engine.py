"""`LiveQwen35Engine` dumb-tensor PyTorch + `llguidance` execution engine."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from worker_common.banks import (
    _GPT2_UNICODE_TO_BYTE,
    _clone_past_key_values,
    _load_explicit_cartridge_file,
    _normalize_kv_slot_id,
    cartridge_family,
    compute_mounted_qwen_banks_sha256,
    normalize_bank_key,
    resolve_fallback_bank_key,
    validate_mlp_bundle_tensors as validate_bundle_tensors,
)
from worker_common.checkpoint import (
    _load_checkpoint_local_first,
    _resolve_startup_load_dtype,
    compute_measured_worker_hello,
    try_resolve_cached_snapshot_dir,
    unwrap_text_backbone as _unwrap_language_model,
)
from worker_common.grammar import (
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    _is_unconstrained_grammar_spec,
    llguidance,
)
from worker_common.sampling import sample_next_token
from worker_common.utf8_stream import IncrementalUtf8Decoder

from .kv_slot import _KvSlotState, _new_utf8_decoder
from .mlp_banks import _MlpBankAndDeviceMixin

_QWEN_PHASE_IDLE: str = "idle_committed"
_QWEN_PHASE_LEASED: str = "leased"
_QWEN_PHASE_POISONED: str = "poisoned"
_QWEN_CAPABILITIES: tuple[str, ...] = (
    "clone_kv_slot",
    "generate_deflated_siblings",
    "generate_raw_tokens",
    "inspect_bf16_forward",
    "reload_cartridge",
)


class LiveQwen35Engine(_MlpBankAndDeviceMixin):
    """Pure PyTorch + `llguidance` dumb-tensor & intra-layer SwiGLU weight-bank engine."""

    def __init__(
        self,
        model_path: str,
        cartridge_json: str | None = None,
        *,
        model_family: str | None = None,
        allow_cartridge_model_mismatch: bool = False,
    ) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.utils.hub import cached_file

        transformers.utils.logging.set_verbosity_error()
        self.torch = torch
        requested_model = model_path.strip()
        resolved = self._resolve_model_path(requested_model)
        cpath = _load_explicit_cartridge_file(cartridge_json)
        cartridge_bytes = cpath.read_bytes() if cpath is not None else None
        raw_bundle = json.loads(cartridge_bytes) if cartridge_bytes is not None else None
        artifact_family = cartridge_family(raw_bundle) if raw_bundle is not None else None

        env_dev = os.environ.get("PORTIA_DEVICE", "").strip().lower()
        use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available()) and env_dev not in ("cpu", "mps")
        use_mps = (env_dev == "mps" or (not use_cuda and env_dev != "cpu")) and bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        self.device = torch.device("cuda" if use_cuda else ("mps" if use_mps else "cpu"))
        self.load_dtype = _resolve_startup_load_dtype(torch)

        self.tokenizer, self.model, loaded_revision, resolved = _load_checkpoint_local_first(
            requested_model=requested_model,
            resolved_model=resolved,
            load_dtype=self.load_dtype,
            transformers_mod=transformers,
            cached_file_fn=cached_file,
            auto_config_cls=AutoConfig,
            auto_tokenizer_cls=AutoTokenizer,
            auto_model_cls=AutoModelForCausalLM,
        )
        decoder_layers = _unwrap_language_model(self.model).layers
        first_mlp = decoder_layers[0].mlp
        self.base_intermediate_size = int(first_mlp.gate_proj.weight.shape[0])
        self.d_model = int(first_mlp.gate_proj.weight.shape[1])
        self.reserved_slots, self.extended_intermediate_size = 128, self.base_intermediate_size
        self.modified_layers, self.cartridges, self.permanent_static_layers, self.manifest_mode_grammars = set(), {}, {}, {}
        self.active_bank = "Uninitialized"
        self._in_mux_scope = False
        self._worker_poisoned = False
        self._worker_poison_reason: str | None = None
        self._mounted_banks_sha256: str | None = None
        self._kv_slots: dict[str, _KvSlotState] = {"default": _KvSlotState()}
        self._active_kv_slot_id: str = "default"
        self._cached_ll_bitmasks = None
        self._bitmask_buffer: PinnedGpuBitmaskBuffer | None = None
        self.ll_tokenizer: Any = llguidance.hf.from_tokenizer(self.tokenizer) if llguidance is not None else None
        q_vocab = int(getattr(self.ll_tokenizer, "vocab_size", len(self.tokenizer)))
        self.grammar_cache = GrammarCache(
            max_entries=64,
            ll_tokenizer=self.ll_tokenizer,
            tokenizer=self.tokenizer,
            natural_vocab_limit=q_vocab,
        )
        self.runtime_provenance: dict[str, Any] = {}

        try:
            self.model.to(self.device).eval()
        except (NotImplementedError, RuntimeError, TypeError):
            if self.device.type != "mps":
                raise
            self._fallback_mps_to_cpu()
            self.model.eval()

        # Verify measured model identity BEFORE mounting cartridge so family/geometry mismatches fail closed (`R2-19`):
        pre_hello, _ = compute_measured_worker_hello(
            model=self.model,
            tokenizer=self.tokenizer,
            resolved_model_path=resolved,
            requested_model=requested_model,
            explicit_model_family=model_family,
            cartridge_model_family=artifact_family,
            load_dtype=self.load_dtype,
            base_intermediate_size_override=self.base_intermediate_size,
            extended_intermediate_size_override=self.extended_intermediate_size,
            mounted_banks_sha256=None,
            capabilities=_QWEN_CAPABILITIES,
            allow_mismatch=bool(allow_cartridge_model_mismatch),
        )

        if raw_bundle is not None:
            validate_bundle_tensors(
                raw_bundle,
                d_model=self.d_model,
                base_m=self.base_intermediate_size,
                num_layers=len(decoder_layers),
            )
            self._load_and_widen_cartridge_bundle(raw_bundle)
            # Perform initial mount to `Base` (installing permanent_static if any) before reporting executable_ready:
            self._mount_bank("Base")
        else:
            self._mounted_banks_sha256 = None
            self.active_bank = "Base"

        measured_hello, compat_key = compute_measured_worker_hello(
            model=self.model,
            tokenizer=self.tokenizer,
            resolved_model_path=resolved,
            requested_model=requested_model,
            explicit_model_family=model_family,
            cartridge_model_family=artifact_family,
            load_dtype=self.load_dtype,
            base_intermediate_size_override=self.base_intermediate_size,
            extended_intermediate_size_override=self.extended_intermediate_size,
            mounted_banks_sha256=self._mounted_banks_sha256,
            capabilities=_QWEN_CAPABILITIES,
            allow_mismatch=bool(allow_cartridge_model_mismatch),
        )
        del pre_hello
        resolved_family = measured_hello["canonical_model_family"]
        self.runtime_provenance = {
            "requested_model": requested_model,
            "resolved_model_family": resolved_family,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": bool(self.cartridges or self.permanent_static_layers),
            "actual_model_loaded": True,
            "checkpoint_revision": loaded_revision,
            "resolved_model_path": str(resolved),
            "device": str(self.device),
            "dtype": str(self.load_dtype),
            "measured_hello": measured_hello,
            **({"compatibility_key": compat_key} if compat_key is not None else {}),
        }

    def ensure_measured_hello(self) -> dict[str, Any] | None:
        """Return or synthesize `measured_hello` strictly from a loaded `model` (`None` when unloaded)."""
        prov = getattr(self, "runtime_provenance", None)
        if isinstance(prov, dict) and isinstance(prov.get("measured_hello"), dict):
            return prov["measured_hello"]
        mdl = getattr(self, "model", None)
        if mdl is None:
            return None
        req_model = str(
            (prov or {}).get("requested_model")
            or (prov or {}).get("requested_model_id")
            or getattr(self, "requested_model", "")
            or ""
        )
        res_path = (prov or {}).get("resolved_model_path") or (prov or {}).get("resolved_local_path")
        hello, compat = compute_measured_worker_hello(
            model=mdl,
            tokenizer=getattr(self, "tokenizer", None),
            resolved_model_path=res_path,
            requested_model=req_model,
            explicit_model_family=getattr(self, "model_family", None),
            cartridge_model_family=(prov or {}).get("cartridge_model_family"),
            load_dtype=getattr(self, "load_dtype", None),
            base_intermediate_size_override=getattr(self, "base_intermediate_size", None),
            extended_intermediate_size_override=getattr(self, "extended_intermediate_size", None),
            mounted_banks_sha256=getattr(self, "_mounted_banks_sha256", None),
            capabilities=_QWEN_CAPABILITIES,
            allow_mismatch=bool((prov or {}).get("model_mismatch_override", True)),
        )
        if isinstance(prov, dict):
            prov["measured_hello"] = hello
            if compat is not None and "compatibility_key" not in prov:
                prov["compatibility_key"] = compat
        return hello

    def reload_cartridge(
        self,
        cartridge_path: str | Path | None = None,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Hot-reload or unmount SwiGLU cartridge banks in-place (`0` model reload, `os.getpid()` unchanged)."""
        if getattr(self, "_worker_poisoned", False):
            raise RuntimeError(
                f"worker_poisoned: {getattr(self, '_worker_poison_reason', 'unrecoverable bank mount failure')}"
            )
        raw_path_str = "" if cartridge_path is None else str(cartridge_path).strip()
        is_unmount = raw_path_str.lower() in ("", "none", "stock")

        exp_sha: str | None = None
        if expected_sha256 is not None and str(expected_sha256).strip():
            cand_sha = str(expected_sha256).strip().lower()
            if len(cand_sha) != 64 or any(c not in "0123456789abcdef" for c in cand_sha):
                raise ValueError(f"expected_sha256 ({expected_sha256!r}) must be a 64-char hex digest")
            if is_unmount:
                raise ValueError("expected_sha256 cannot be verified when unmounting cartridge")
            exp_sha = cand_sha

        prov = self.runtime_provenance if isinstance(getattr(self, "runtime_provenance", None), dict) else {}
        allow_mismatch = bool(prov.get("model_mismatch_override", False))

        cpath: Path | None = None
        manifest_sha: str | None = None
        artifact_family: str | None = None
        raw_bundle: dict[str, Any] | None = None

        if not is_unmount:
            cpath = _load_explicit_cartridge_file(raw_path_str)
            assert cpath is not None
            raw_bytes = cpath.read_bytes()
            manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
            if exp_sha is not None and manifest_sha != exp_sha:
                raise ValueError(
                    f"Cartridge manifest SHA-256 mismatch: expected {exp_sha}, got {manifest_sha}"
                )
            parsed = json.loads(raw_bytes)
            if not isinstance(parsed, dict):
                raise ValueError("Cartridge manifest must be a JSON object")
            raw_bundle = parsed
            hdr = raw_bundle.get("header") if isinstance(raw_bundle.get("header"), dict) else {}
            manifest_base_m = raw_bundle.get("base_intermediate_size", hdr.get("base_intermediate_size"))
            if (
                isinstance(manifest_base_m, bool)
                or not isinstance(manifest_base_m, int)
                or manifest_base_m != int(self.base_intermediate_size)
            ):
                raise ValueError(
                    f"Cartridge base_intermediate_size ({manifest_base_m!r}) != engine.base_intermediate_size ({self.base_intermediate_size})"
                )
            if "base_intermediate_size" in hdr and hdr["base_intermediate_size"] != int(self.base_intermediate_size):
                raise ValueError("Cartridge header.base_intermediate_size != engine.base_intermediate_size")
            artifact_family = cartridge_family(raw_bundle)
            if getattr(self.model, "config", None) is not None:
                compute_measured_worker_hello(
                    model=self.model,
                    tokenizer=getattr(self, "tokenizer", None),
                    resolved_model_path=prov.get("resolved_model_path") or prov.get("resolved_local_path"),
                    requested_model=str(prov.get("requested_model") or getattr(self, "requested_model", "") or ""),
                    explicit_model_family=getattr(self, "model_family", None),
                    cartridge_model_family=artifact_family,
                    load_dtype=getattr(self, "load_dtype", None),
                    base_intermediate_size_override=self.base_intermediate_size,
                    extended_intermediate_size_override=self.extended_intermediate_size,
                    mounted_banks_sha256=None,
                    capabilities=_QWEN_CAPABILITIES,
                    allow_mismatch=allow_mismatch,
                )
            new_carts, new_perm, new_grams, new_mods, max_hi = self._stage_validated_bundle_maps(raw_bundle)
            if max_hi > self.extended_intermediate_size:
                added = max(int(raw_bundle.get("widened_slots", 128)), max_hi - self.base_intermediate_size)
                self._widen_mlp_layers(self.base_intermediate_size, added)
        else:
            new_carts, new_perm, new_grams, new_mods = {}, {}, {}, set()

        prev_carts = getattr(self, "cartridges", {})
        prev_perm = getattr(self, "permanent_static_layers", {})
        prev_grams = getattr(self, "manifest_mode_grammars", {})
        prev_mods = set(getattr(self, "modified_layers", set()) or set())
        prev_sha = getattr(self, "_mounted_banks_sha256", None)
        prev_bank = getattr(self, "active_bank", "Base")

        self.cartridges = new_carts
        self.permanent_static_layers = new_perm
        self.manifest_mode_grammars = new_grams
        self.modified_layers = prev_mods | new_mods
        self.active_bank = "Uninitialized"
        try:
            self._mount_bank("Base")
        except BaseException:
            if not getattr(self, "_worker_poisoned", False):
                self.cartridges = prev_carts
                self.permanent_static_layers = prev_perm
                self.manifest_mode_grammars = prev_grams
                self.modified_layers = prev_mods
                self._mounted_banks_sha256 = prev_sha
                self.active_bank = "Uninitialized"
                try:
                    self._mount_bank(prev_bank if prev_bank not in ("Uninitialized", "Poisoned") else "Base")
                except BaseException:
                    pass
            raise
        self.modified_layers = new_mods

        self._mounted_banks_sha256 = compute_mounted_qwen_banks_sha256(
            self.cartridges,
            self.permanent_static_layers,
            torch_mod=self.torch,
            compute_dtype=getattr(self, "load_dtype", None),
        )

        slots, _ = self._ensure_kv_slot_table()
        self._write_model_rope_deltas(None)
        for slot in slots.values():
            slot.past_key_values = None
            slot.rope_deltas = None
            slot.last_logits = None
            slot.last_logits_bank = "Uninitialized"
            slot.mux_state = None
            slot.mux_spec_sha256 = None
            slot.kv_banks_sha256 = None
            slot.active_ll_matcher = None
            slot.active_grammar_span_key = None

        available_banks = sorted(b for b in self.cartridges.keys() if b != "Base" and self.cartridges[b])
        has_perm = any(bool(v) for v in self.permanent_static_layers.values())
        mounted = bool(available_banks or has_perm)

        prov["cartridge_model_family"] = artifact_family
        prov["cartridge_sha256"] = manifest_sha
        prov["cartridge_path"] = str(cpath.resolve()) if cpath is not None else None
        prov["cartridge_mounted"] = mounted
        if getattr(self.model, "config", None) is not None:
            hello, compat = compute_measured_worker_hello(
                model=self.model,
                tokenizer=getattr(self, "tokenizer", None),
                resolved_model_path=prov.get("resolved_model_path") or prov.get("resolved_local_path"),
                requested_model=str(prov.get("requested_model") or getattr(self, "requested_model", "") or ""),
                explicit_model_family=getattr(self, "model_family", None),
                cartridge_model_family=artifact_family,
                load_dtype=getattr(self, "load_dtype", None),
                base_intermediate_size_override=self.base_intermediate_size,
                extended_intermediate_size_override=self.extended_intermediate_size,
                mounted_banks_sha256=self._mounted_banks_sha256,
                capabilities=_QWEN_CAPABILITIES,
                allow_mismatch=allow_mismatch,
            )
            prov["measured_hello"] = hello
            if compat is not None:
                prov["compatibility_key"] = compat
        elif isinstance(prov.get("measured_hello"), dict):
            if self._mounted_banks_sha256 is not None:
                prov["measured_hello"]["mounted_banks_sha256"] = self._mounted_banks_sha256
            else:
                prov["measured_hello"].pop("mounted_banks_sha256", None)
            prov["measured_hello"]["capabilities"] = sorted(_QWEN_CAPABILITIES)
        self.runtime_provenance = prov

        return {
            "status": "reloaded_cartridge",
            "worker_pid": int(os.getpid()),
            "cartridge_mounted": mounted,
            "cartridge_sha256": manifest_sha,
            "mounted_banks_sha256": self._mounted_banks_sha256,
            "available_banks": available_banks,
            "has_permanent_static": has_perm,
        }

    def _ensure_kv_slot_table(self) -> tuple[dict[str, _KvSlotState], str]:
        slots = self.__dict__.get("_kv_slots")
        if slots is None:
            slots = {"default": _KvSlotState()}
            self.__dict__["_kv_slots"] = slots
        active_id = self.__dict__.get("_active_kv_slot_id")
        if not isinstance(active_id, str) or not active_id:
            active_id = "default"
            self.__dict__["_active_kv_slot_id"] = active_id
        return slots, active_id

    def _current_slot(self) -> _KvSlotState:
        slots, active_id = self._ensure_kv_slot_table()
        slot = slots.get(active_id)
        if slot is None:
            slot = _KvSlotState()
            slots[active_id] = slot
        return slot

    def _assert_slot_not_poisoned(self, slot: _KvSlotState, slot_id: str) -> None:
        if getattr(slot, "phase", _QWEN_PHASE_IDLE) == _QWEN_PHASE_POISONED:
            reason = getattr(slot, "poison_reason", None) or "failed or cancelled operation"
            raise RuntimeError(
                f"kv_slot '{slot_id}' is poisoned after failed/cancelled operation ({reason}); "
                f"call reset_session or replay from clean snapshot"
            )

    def _poison_slot(self, slot: _KvSlotState, reason: str) -> None:
        if getattr(slot, "phase", _QWEN_PHASE_IDLE) != _QWEN_PHASE_POISONED or not getattr(
            slot, "poison_reason", None
        ):
            slot.poison_reason = (  # type: ignore[attr-defined]
                str(reason).strip() if str(reason).strip() else "failed forward pass"
            )
        slot.phase = _QWEN_PHASE_POISONED  # type: ignore[attr-defined]
        slot.past_key_values = None
        slot.last_logits = None
        slot.active_ll_matcher = None
        slot.active_grammar_span_key = None
        slot.rope_deltas = None
        if getattr(slot, "utf8_decoder", None) is not None and hasattr(slot.utf8_decoder, "reset"):
            slot.utf8_decoder.reset()
        self._write_model_rope_deltas(None)

    @staticmethod
    def _record_forwarded_tokens(slot: _KvSlotState, ids: list[int], bank_key: str = "Base") -> None:
        slot.session_token_ids.extend(ids)
        if hasattr(slot, "session_token_banks"):
            slot.session_token_banks.extend([bank_key] * len(ids))

    def _read_model_rope_deltas(self) -> tuple[Any, ...] | None:
        mdl = getattr(self, "model", None)
        inner = getattr(mdl, "model", None)
        lm = _unwrap_language_model(mdl)
        if lm is mdl or lm is inner:
            lm = None
        has_outer = mdl is not None and hasattr(mdl, "rope_deltas")
        has_inner = inner is not None and hasattr(inner, "rope_deltas")
        has_lm = lm is not None and hasattr(lm, "rope_deltas")
        if not has_outer and not has_inner and not has_lm:
            return None
        return (
            getattr(mdl, "rope_deltas", None) if has_outer else None,
            getattr(inner, "rope_deltas", None) if has_inner else None,
            getattr(lm, "rope_deltas", None) if has_lm else None,
        )

    def _write_model_rope_deltas(self, triple: tuple[Any, ...] | None) -> None:
        mdl = getattr(self, "model", None)
        inner = getattr(mdl, "model", None)
        lm = _unwrap_language_model(mdl)
        if lm is mdl or lm is inner:
            lm = None
        if triple is None:
            outer_val, inner_val, lm_val = None, None, None
        elif len(triple) == 2:
            outer_val, inner_val, lm_val = triple[0], triple[1], None
        else:
            outer_val, inner_val, lm_val = triple[0], triple[1], triple[2]
        if mdl is not None and hasattr(mdl, "rope_deltas"):
            mdl.rope_deltas = outer_val
        if inner is not None and hasattr(inner, "rope_deltas"):
            inner.rope_deltas = inner_val
        if lm is not None and hasattr(lm, "rope_deltas"):
            lm.rope_deltas = lm_val

    def select_kv_slot(self, raw_slot: Any = None) -> str:
        slots, active_id = self._ensure_kv_slot_table()
        if (cur := slots.get(active_id)) is not None:
            cur.rope_deltas = self._read_model_rope_deltas()
        slot_id = _normalize_kv_slot_id(raw_slot)
        if slot_id not in slots:
            slots[slot_id] = _KvSlotState()
        self.__dict__["_active_kv_slot_id"] = slot_id
        self._write_model_rope_deltas(slots[slot_id].rope_deltas)
        return slot_id

    def clone_kv_slot_with_role(
        self,
        src_slot: Any,
        dst_slot: Any,
        *,
        dst_role_bank: Any = None,
        reprefill_spans: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        slots, active_id = self._ensure_kv_slot_table()
        if (cur := slots.get(active_id)) is not None:
            cur.rope_deltas = self._read_model_rope_deltas()
        src_id = _normalize_kv_slot_id(src_slot)
        dst_id = _normalize_kv_slot_id(dst_slot)
        src = slots.get(src_id)
        old_dst = slots.get(dst_id)
        if src is not None:
            self._assert_slot_not_poisoned(src, src_id)
        if old_dst is not None:
            self._assert_slot_not_poisoned(old_dst, dst_id)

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

        resolved_src = getattr(src, "role_bank", "Base") if src is not None else "Base"
        resolved_dst = (
            resolved_src
            if dst_role_bank is None
            else resolve_fallback_bank_key(dst_role_bank, getattr(self, "cartridges", {}))
        )

        carts = getattr(self, "cartridges", {})
        reprefill_flat_ids: list[int] | None = None
        reprefill_flat_banks: list[str] | None = None
        reprefill_pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            reprefill_flat_ids = []
            reprefill_flat_banks = []
            for sp in reprefill_spans:
                raw_b = sp.get("bank") if isinstance(sp, dict) else getattr(sp, "bank", None)
                raw_tids = sp.get("token_ids") if isinstance(sp, dict) else getattr(sp, "token_ids", ())
                if raw_b is None or not str(raw_b).strip():
                    eff_b = resolved_dst
                else:
                    norm_b = normalize_bank_key(raw_b)
                    eff_b = (
                        resolved_dst
                        if norm_b.startswith("ExoRole:")
                        else resolve_fallback_bank_key(norm_b, carts)
                    )
                for tid in raw_tids or ():
                    tid_i = int(tid)
                    reprefill_flat_ids.append(tid_i)
                    reprefill_flat_banks.append(eff_b)
                    reprefill_pairs.append((eff_b, tid_i))

        same_effective_weights = dst_role_bank is None or resolved_dst == resolved_src
        expected_last_bank = reprefill_flat_banks[-1] if reprefill_flat_banks else resolved_dst
        can_fast_clone = same_effective_weights and (
            not reprefill_spans
            or (
                src is not None
                and src.past_key_values is not None
                and src.last_logits is not None
                and getattr(src, "mux_spec_sha256", None) is None
                and reprefill_flat_ids == src.session_token_ids
                and reprefill_flat_banks == list(getattr(src, "session_token_banks", ()))
                and getattr(src, "last_logits_bank", resolved_src) == expected_last_bank
            )
        )

        if can_fast_clone:
            assert src is not None
            if src_id == dst_id:
                if dst_role_bank is not None:
                    src.role_bank = resolved_dst
                return {
                    "status": "kv_slot_cloned",
                    "src_kv_slot": src_id,
                    "dst_kv_slot": dst_id,
                    "existed": True,
                    "reprefilled": False,
                    "seq_len": len(src.session_token_ids),
                }
            # Stage all cloned tensors/decoders/matchers BEFORE mutating `old_dst` or `slots[dst_id]` (`R2-19` atomicity):
            cloned_pkv = _clone_past_key_values(src.past_key_values)
            if (
                src.last_logits is not None
                and callable(getattr(src.last_logits, "detach", None))
                and callable(getattr(src.last_logits, "clone", None))
            ):
                cloned_logits: Any = src.last_logits.detach().clone()
            elif hasattr(src.last_logits, "clone") and callable(src.last_logits.clone):
                cloned_logits = src.last_logits.clone()
            else:
                cloned_logits = copy.deepcopy(src.last_logits)
            src_dec = getattr(src, "utf8_decoder", None)
            if isinstance(src_dec, IncrementalUtf8Decoder):
                decoder = src_dec.clone()
            else:
                decoder = _new_utf8_decoder()
                if src_dec is not None and hasattr(src_dec, "getstate"):
                    decoder.setstate(src_dec.getstate())
            # ColdSeam4: grammar matchers NEVER leak into cloned branches (each span installs its own `.lark` matcher).
            cloned_rope = _clone_past_key_values(src.rope_deltas)
            cloned_captured = copy.deepcopy(src.last_captured_layers)
            cloned_toks = list(src.session_token_ids)
            cloned_banks = (
                list(src.session_token_banks)
                if len(getattr(src, "session_token_banks", ())) == len(cloned_toks)
                else [resolved_dst] * len(cloned_toks)
            )
            staged_dst = _KvSlotState(
                past_key_values=cloned_pkv,
                last_logits=cloned_logits,
                session_token_ids=cloned_toks,
                session_token_banks=cloned_banks,
                last_step_token_ids=list(src.last_step_token_ids),
                last_captured_layers=cloned_captured,
                active_ll_matcher=None,
                active_grammar_span_key=None,
                utf8_decoder=decoder,
                rope_deltas=cloned_rope,
                last_logits_bank=getattr(src, "last_logits_bank", "Base"),
                role_bank=resolved_dst,
                mux_state=getattr(src, "mux_state", None),
                mux_spec_sha256=getattr(src, "mux_spec_sha256", None),
                kv_banks_sha256=getattr(src, "kv_banks_sha256", None),
            )
            if old_dst is not None:
                old_dst.past_key_values, old_dst.last_logits, old_dst.active_ll_matcher = None, None, None
                old_dst.rope_deltas = None
            slots[dst_id] = staged_dst
            if active_id == dst_id:
                self._write_model_rope_deltas(cloned_rope)
            return {
                "status": "kv_slot_cloned",
                "src_kv_slot": src_id,
                "dst_kv_slot": dst_id,
                "existed": True,
                "reprefilled": False,
                "seq_len": len(cloned_toks),
            }

        # Cross-role switch or explicit `reprefill_spans` rebuild staged atomically BEFORE touching `slots[dst_id]`:
        pairs: list[tuple[str, int]] = []
        if reprefill_spans:
            pairs = list(reprefill_pairs)
        elif src is not None and src.session_token_ids:
            old_len = len(src.session_token_ids)
            old_banks = (
                list(src.session_token_banks)
                if len(getattr(src, "session_token_banks", ())) == old_len
                else [resolved_src] * old_len
            )
            for old_b, tid in zip(old_banks, src.session_token_ids):
                norm_b = normalize_bank_key(old_b)
                eff_b = (
                    resolved_dst
                    if (norm_b.startswith("ExoRole:") or (resolved_src != "Base" and old_b == resolved_src))
                    else resolve_fallback_bank_key(norm_b, carts)
                )
                pairs.append((eff_b, int(tid)))

        staged_reprefill = _KvSlotState(role_bank=resolved_dst)
        if pairs:
            coalesced: list[tuple[str, list[int]]] = []
            for b_key, tid in pairs:
                if coalesced and coalesced[-1][0] == b_key:
                    coalesced[-1][1].append(tid)
                else:
                    coalesced.append((b_key, [tid]))
            saved_active_rope = self._read_model_rope_deltas()
            try:
                self._write_model_rope_deltas(None)
                pkv_acc: Any = None
                logits_acc: Any = None
                last_b = "Base"
                for b_key, chunk_ids in coalesced:
                    self._mount_bank(b_key)
                    with self.torch.no_grad():
                        out = self.model(
                            input_ids=self.torch.tensor([chunk_ids], dtype=self.torch.long, device=self.device),
                            past_key_values=pkv_acc,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                    pkv_acc = out.past_key_values
                    logits_acc = out.logits[0, -1, :]
                    last_b = self.active_bank
                    staged_reprefill.session_token_ids.extend(chunk_ids)
                    staged_reprefill.session_token_banks.extend([b_key] * len(chunk_ids))
                staged_reprefill.past_key_values = pkv_acc
                staged_reprefill.last_logits = logits_acc
                staged_reprefill.last_logits_bank = last_b
                staged_reprefill.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
                staged_reprefill.rope_deltas = self._read_model_rope_deltas()
            finally:
                self._write_model_rope_deltas(saved_active_rope)

        if old_dst is not None:
            old_dst.past_key_values, old_dst.last_logits, old_dst.active_ll_matcher = None, None, None
            old_dst.rope_deltas = None
        slots[dst_id] = staged_reprefill
        if active_id == dst_id:
            self._write_model_rope_deltas(staged_reprefill.rope_deltas)
        return {
            "status": "kv_slot_cloned",
            "src_kv_slot": src_id,
            "dst_kv_slot": dst_id,
            "existed": (src is not None) or bool(reprefill_spans),
            "reprefilled": bool(pairs),
            "seq_len": len(staged_reprefill.session_token_ids),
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
        slots, active_id = self._ensure_kv_slot_table()
        slot_id = _normalize_kv_slot_id(raw_slot)
        removed = slots.pop(slot_id, None)
        if active_id == slot_id:
            self.__dict__["_active_kv_slot_id"] = "default"
            def_rope = slots["default"].rope_deltas if "default" in slots else None
            self._write_model_rope_deltas(def_rope)
        if removed is not None:
            removed.past_key_values, removed.last_logits, removed.active_ll_matcher = None, None, None
            removed.rope_deltas = None
            removed.session_token_ids.clear()
            if hasattr(removed, "session_token_banks"):
                removed.session_token_banks.clear()
            removed.last_step_token_ids.clear()
            removed.last_captured_layers.clear()
            return True
        return False

    def _release_accelerator_cache(self) -> None:
        gc.collect()
        torch_mod = getattr(self, "torch", None)
        if torch_mod is None:
            return
        if getattr(torch_mod, "cuda", None) is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
        elif getattr(torch_mod, "mps", None) is not None and hasattr(torch_mod.mps, "empty_cache"):
            try:
                torch_mod.mps.empty_cache()
            except Exception:
                pass

    past_key_values = property(lambda self: self._current_slot().past_key_values, lambda self, v: setattr(self._current_slot(), "past_key_values", v))
    last_logits = property(lambda self: self._current_slot().last_logits, lambda self, v: setattr(self._current_slot(), "last_logits", v))
    session_token_ids = property(lambda self: self._current_slot().session_token_ids, lambda self, v: setattr(self._current_slot(), "session_token_ids", v))
    _last_step_token_ids = property(lambda self: self._current_slot().last_step_token_ids, lambda self, v: setattr(self._current_slot(), "last_step_token_ids", v))
    _last_captured_layers = property(lambda self: self._current_slot().last_captured_layers, lambda self, v: setattr(self._current_slot(), "last_captured_layers", v))
    active_ll_matcher = property(lambda self: self._current_slot().active_ll_matcher, lambda self, v: setattr(self._current_slot(), "active_ll_matcher", v))
    _active_grammar_span_key = property(lambda self: self._current_slot().active_grammar_span_key, lambda self, v: setattr(self._current_slot(), "active_grammar_span_key", v))
    _utf8_decoder = property(
        lambda self: self._current_slot().utf8_decoder,
        lambda self, v: setattr(self._current_slot(), "utf8_decoder", _new_utf8_decoder() if v is None else v),
    )

    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        stripped = model_path.strip()
        return str(try_resolve_cached_snapshot_dir(stripped) or stripped)

    def _ensure_ll_tokenizer(self) -> Any:
        if getattr(self, "ll_tokenizer", None) is None:
            if llguidance is None:
                raise RuntimeError("llguidance is required to mount grammar_spec")
            self.ll_tokenizer = (
                self.tokenizer.to_ll_tokenizer()
                if hasattr(self.tokenizer, "to_ll_tokenizer")
                else llguidance.hf.from_tokenizer(self.tokenizer)
            )
        return self.ll_tokenizer

    def _ensure_grammar_cache(self) -> GrammarCache:
        g_cache = self.__dict__.get("grammar_cache")
        cur_tok = getattr(self, "tokenizer", None)
        cur_ll = getattr(self, "ll_tokenizer", None)
        if not isinstance(g_cache, GrammarCache):
            vocab_lim = int(getattr(cur_ll, "vocab_size", len(cur_tok) if cur_tok is not None and hasattr(cur_tok, "__len__") else 262_144))
            g_cache = GrammarCache(
                max_entries=64,
                ll_tokenizer=cur_ll,
                tokenizer=cur_tok,
                natural_vocab_limit=max(1, vocab_lim),
            )
            self.__dict__["grammar_cache"] = g_cache
        return g_cache

    def mount_grammar_cartridge(self, grammar_spec: dict[str, Any] | str | None) -> None:
        if _is_unconstrained_grammar_spec(grammar_spec):
            self.active_ll_matcher = None
            return
        try:
            matcher = self._ensure_grammar_cache().acquire_matcher(
                grammar_spec,
                ll_tokenizer=self._ensure_ll_tokenizer(),
                tokenizer=getattr(self, "tokenizer", None),
            )
        except Exception:
            self.active_ll_matcher = None
            raise
        self.active_ll_matcher = matcher

    def _utf8_incremental_decoder(self) -> IncrementalUtf8Decoder:
        dec = getattr(self, "_utf8_decoder", None)
        if dec is None:
            dec = _new_utf8_decoder()
            self._utf8_decoder = dec
        return dec

    def _decode_token_ids(self, tids: list[int]) -> str:
        try:
            return str(self.tokenizer.decode(tids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        except TypeError:
            return str(self.tokenizer.decode(tids, skip_special_tokens=False))

    def _raw_token_bytes(self, tid: int) -> bytes:
        idx, tok = int(tid), getattr(self, "tokenizer", None)
        if tok is not None:
            if isinstance(raw_map := getattr(tok, "_map", None), dict) and idx in raw_map:
                return bytes(m) if isinstance(m := raw_map[idx], (bytes, bytearray)) else str(m).encode("utf-8")
            if (
                isinstance(raw_tokens := getattr(tok, "tokens", None), (list, tuple))
                and 0 <= idx < len(raw_tokens)
                and isinstance(raw_tokens[idx], (bytes, bytearray))
            ):
                return bytes(raw_tokens[idx])
        ll_tok = getattr(self, "ll_tokenizer", None)
        if ll_tok is None and llguidance is not None and tok is not None:
            try:
                ll_tok = self._ensure_ll_tokenizer()
            except Exception:
                ll_tok = None
        if ll_tok is not None and hasattr(ll_tok, "decode_bytes"):
            return bytes(ll_tok.decode_bytes([idx]))
        if tok is not None and hasattr(tok, "convert_ids_to_tokens") and (p := tok.convert_ids_to_tokens(idx)):
            if isinstance(p, (bytes, bytearray)):
                return bytes(p)
            if isinstance(p, str):
                if p in set(getattr(tok, "all_special_tokens", ()) or ()):
                    return p.encode("utf-8")
                if all(ch in _GPT2_UNICODE_TO_BYTE for ch in p):
                    return bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in p)
        return self._decode_token_ids([idx]).encode("utf-8")

    def _decode_incremental_utf8_step(self, next_tid: int) -> str:
        dec = self._utf8_incremental_decoder()
        raw_b = self._raw_token_bytes(int(next_tid))
        if hasattr(dec, "push_token_bytes"):
            return dec.push_token_bytes(raw_b, final=False)
        return dec.decode(raw_b, final=False)

    def reset_task_execution_state(self) -> None:
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        self._last_step_token_ids.clear()
        self._utf8_incremental_decoder().reset()
        self.active_ll_matcher, self._active_grammar_span_key = None, None

    def _clear_model_transient_state(self) -> None:
        self._write_model_rope_deltas(None)
        slot = self._current_slot()
        slot.rope_deltas = None

    def reset_session(self) -> None:
        slot = self._current_slot()
        slot.past_key_values, slot.last_logits = None, None
        slot.mux_state, slot.mux_spec_sha256, slot.kv_banks_sha256 = None, None, None
        slot.phase = _QWEN_PHASE_IDLE  # type: ignore[attr-defined]
        slot.poison_reason = None  # type: ignore[attr-defined]
        slot.session_token_ids.clear()
        if hasattr(slot, "session_token_banks"):
            slot.session_token_banks.clear()
        slot.last_captured_layers.clear()
        self._clear_model_transient_state()
        self.reset_task_execution_state()
        self._mount_bank("Base")

    def close(self) -> None:
        slots, _ = self._ensure_kv_slot_table()
        for slot in slots.values():
            slot.past_key_values, slot.last_logits, slot.active_ll_matcher = None, None, None
            slot.session_token_ids.clear()
            if hasattr(slot, "session_token_banks"):
                slot.session_token_banks.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_layers.clear()
        slots.clear()
        self._cached_ll_bitmasks = None
        self._bitmask_buffer = None
        try:
            self.model.to("cpu")
        except Exception:
            pass
        self._release_accelerator_cache()

    def capture_layers_during(
        self, layers: list[int], capture_residual: bool, fn_call: Any
    ) -> tuple[Any, dict[str, dict[str, list[float]]]]:
        if (last_cap := getattr(self, "_last_captured_layers", None)) is not None:
            last_cap.clear()
        if not layers:
            return fn_call(), {}
        model_layers = getattr(_unwrap_language_model(self.model), "layers", None)
        if not model_layers:
            return fn_call(), {}
        captured: dict[str, dict[str, list[float]]] = {}
        handles: list[Any] = []

        def _last_vec(t: Any) -> list[float]:
            return [float(v) for v in t.reshape(-1, t.shape[-1])[-1].detach().to("cpu", dtype=self.torch.float32).tolist()]

        def _make_hook(lid: int) -> Any:
            def _hook(_mod: Any, inp: Any, *rest: Any) -> None:
                if len(rest) == 2:
                    kwargs, out = rest
                else:
                    kwargs, out = {}, rest[0]
                x_out = out[0] if isinstance(out, tuple) else out
                entry: dict[str, list[float]] = {"pre_mlp": _last_vec(x_out)}
                if capture_residual:
                    x_in = inp[0] if (isinstance(inp, tuple) and inp) else (
                        kwargs.get("hidden_states", kwargs.get("x")) if isinstance(kwargs, dict) else None
                    )
                    if x_in is None:
                        raise RuntimeError(
                            f"post_attention_layernorm hook at layer {lid} observed no pre-RMSNorm input tensor"
                        )
                    entry["residual"] = _last_vec(x_in)
                captured[str(lid)] = entry

            return _hook

        try:
            for lid in (int(r) for r in layers if 0 <= int(r) < len(model_layers)):
                norm_mod = getattr(model_layers[lid], "post_attention_layernorm", None)
                if norm_mod is not None and hasattr(norm_mod, "register_forward_hook"):
                    hook_fn = _make_hook(lid)
                    try:
                        handles.append(norm_mod.register_forward_hook(hook_fn, with_kwargs=True))
                    except TypeError:
                        handles.append(norm_mod.register_forward_hook(hook_fn))
            result = fn_call()
            self._last_captured_layers = dict(captured)
            return result, captured
        finally:
            for h in handles:
                h.remove()

    def top_competitor_token_ids(self, k: int = 2) -> list[int]:
        if (logits := getattr(self, "last_logits", None)) is None or int(k) <= 0:
            return []
        vocab_sz = int(logits.shape[-1])
        tok = getattr(self, "tokenizer", None)
        tok_len = len(tok) if tok is not None and hasattr(tok, "__len__") else vocab_sz
        limit = min(vocab_sz, tok_len) if tok_len > 0 else vocab_sz
        k_eff = min(int(k), limit)
        if k_eff <= 0:
            return []
        vec = logits[:limit].detach()
        vec = vec.float() if getattr(vec.device, "type", "cpu") == "cuda" else vec.to("cpu", dtype=self.torch.float32)
        return [int(t) for t in self.torch.topk(vec, k_eff).indices.cpu().tolist()]

    def _coalesce_bank_token_runs(
        self,
        token_ids: list[int],
        raw_banks: list[str],
        *,
        default_bank: str,
    ) -> list[tuple[str, list[int]]]:
        if not token_ids:
            return []
        carts = getattr(self, "cartridges", {})
        eff_banks = (
            [resolve_fallback_bank_key(b_raw, carts) for b_raw in raw_banks]
            if len(raw_banks) == len(token_ids)
            else [resolve_fallback_bank_key(default_bank, carts)] * len(token_ids)
        )
        coalesced: list[tuple[str, list[int]]] = []
        for eff_b, tid in zip(eff_banks, token_ids):
            if coalesced and coalesced[-1][0] == eff_b:
                coalesced[-1][1].append(int(tid))
            else:
                coalesced.append((eff_b, [int(tid)]))
        return coalesced

    def _replay_coalesced_bank_runs(
        self,
        runs: list[tuple[str, list[int]]],
        *,
        past_key_values: Any = None,
    ) -> tuple[Any, Any]:
        pkv_acc = past_key_values
        last_logits: Any = None
        for eff_b, chunk_ids in runs:
            if not chunk_ids:
                continue
            self._mount_bank(eff_b)
            with self.torch.no_grad():
                out = self.model(
                    input_ids=self.torch.tensor([chunk_ids], dtype=self.torch.long, device=self.device),
                    past_key_values=pkv_acc,
                    use_cache=True,
                    logits_to_keep=1,
                )
            pkv_acc = out.past_key_values
            last_logits = out.logits[0, -1, :]
        return pkv_acc, last_logits

    def _forward_tokens(self, bank: Any, ids: list[int]) -> None:
        self._mount_bank(bank)
        target_bank = self.active_bank
        slot = self._current_slot()
        if not getattr(self, "_in_mux_scope", False):
            slot.mux_state = None
            slot.mux_spec_sha256 = None
        saved_prev_ids: list[int] | None = None
        saved_prev_banks: list[str] | None = None
        has_banks_attr = hasattr(slot, "session_token_banks")
        try:
            forward_ids = [int(t) for t in ids]
            pkv_base = slot.past_key_values
            replayed_prefix_runs: list[tuple[str, list[int]]] = []
            if pkv_base is None and slot.session_token_ids:
                prev_ids = [int(t) for t in slot.session_token_ids]
                raw_prev_banks = list(getattr(slot, "session_token_banks", []))
                saved_prev_ids = list(prev_ids)
                if has_banks_attr:
                    saved_prev_banks = list(raw_prev_banks)
                runs = self._coalesce_bank_token_runs(
                    prev_ids,
                    raw_prev_banks,
                    default_bank=target_bank,
                )
                slot.session_token_ids.clear()
                if has_banks_attr:
                    slot.session_token_banks.clear()
                self._clear_model_rope_on_reset(slot)
                if len(runs) == 1 and runs[0][0] == target_bank:
                    forward_ids = prev_ids + forward_ids
                else:
                    if runs and runs[-1][0] == target_bank:
                        replayed_prefix_runs = runs[:-1]
                        forward_ids = runs[-1][1] + forward_ids
                    else:
                        replayed_prefix_runs = runs
                    if replayed_prefix_runs:
                        pkv_base, last_pre_logits = self._replay_coalesced_bank_runs(replayed_prefix_runs)
                        if not forward_ids:
                            slot.past_key_values = pkv_base
                            slot.last_logits = last_pre_logits
                            slot.last_logits_bank = self.active_bank
                            slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
                            slot.rope_deltas = self._read_model_rope_deltas()
                            for eff_b, chunk_ids in replayed_prefix_runs:
                                self._record_forwarded_tokens(slot, chunk_ids, eff_b)
                            self._mount_bank(target_bank)
                            return
                    self._mount_bank(target_bank)
            if not forward_ids:
                return
            with self.torch.no_grad():
                out = self.model(
                    input_ids=self.torch.tensor([forward_ids], dtype=self.torch.long, device=self.device),
                    past_key_values=pkv_base,
                    use_cache=True,
                    logits_to_keep=1,
                )
            slot.past_key_values, slot.last_logits = out.past_key_values, out.logits[0, -1, :]
            slot.last_logits_bank = self.active_bank
            slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
            slot.rope_deltas = self._read_model_rope_deltas()
            for eff_b, chunk_ids in replayed_prefix_runs:
                self._record_forwarded_tokens(slot, chunk_ids, eff_b)
            self._record_forwarded_tokens(slot, forward_ids, self.active_bank)
        except BaseException as exc:
            if saved_prev_ids is not None:
                slot.session_token_ids.clear()
                slot.session_token_ids.extend(saved_prev_ids)
                if saved_prev_banks is not None and has_banks_attr:
                    slot.session_token_banks.clear()
                    slot.session_token_banks.extend(saved_prev_banks)
            self._poison_slot(slot, f"_forward_tokens failed: {exc}")
            raise

    def prefill(
        self,
        bank: Any,
        _pen: str = "HarnessPen",
        text: str = "",
        *,
        reset_kv: bool = False,
        token_batches: list[list[int]] | None = None,
    ) -> list[int]:
        del _pen
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        do_reset = bool(reset_kv)
        if not do_reset:
            self._assert_slot_not_poisoned(slot, active_id)
        batches = token_batches if token_batches is not None else [
            self.tokenizer.encode(text, add_special_tokens=False)
        ]
        self._mount_bank(bank)
        slot.phase = _QWEN_PHASE_LEASED  # type: ignore[attr-defined]
        try:
            self.active_ll_matcher, self._active_grammar_span_key = None, None
            self._utf8_incremental_decoder().reset()
            if do_reset:
                slot.past_key_values, slot.last_logits = None, None
                slot.mux_state = None
                slot.mux_spec_sha256 = None
                slot.kv_banks_sha256 = None
                slot.poison_reason = None  # type: ignore[attr-defined]
                slot.session_token_ids.clear()
                if hasattr(slot, "session_token_banks"):
                    slot.session_token_banks.clear()
                slot.last_step_token_ids.clear()
                slot.last_captured_layers.clear()
                self._clear_model_rope_on_reset(slot)
            forwarded: list[int] = []
            for batch in batches:
                ids = [int(t) for t in batch]
                if ids:
                    self._forward_tokens(bank, ids)
                    forwarded.extend(ids)
            slot.phase = _QWEN_PHASE_IDLE  # type: ignore[attr-defined]
            slot.poison_reason = None  # type: ignore[attr-defined]
            return forwarded
        except BaseException as exc:
            self._poison_slot(slot, f"prefill failed: {exc}")
            raise

    def _clear_model_rope_on_reset(self, slot: _KvSlotState) -> None:
        self._write_model_rope_deltas(None)
        slot.rope_deltas = None

    def _ensure_bitmask_buffer(self, vocab_sz: int, dev: Any, natural_limit: int | None = None) -> PinnedGpuBitmaskBuffer:
        eff_limit = max(int(vocab_sz), int(natural_limit or vocab_sz))
        buf = self.__dict__.get("_bitmask_buffer")
        if (
            not isinstance(buf, PinnedGpuBitmaskBuffer)
            or buf.vocab_size != int(vocab_sz)
            or buf.natural_vocab_limit < eff_limit
        ):
            buf = PinnedGpuBitmaskBuffer(
                vocab_size=int(vocab_sz),
                device=dev,
                natural_vocab_limit=eff_limit,
            )
            self.__dict__["_bitmask_buffer"] = buf
        return buf

    def _get_ll_bitmask_buffers(self, vocab_sz: int, dev: Any) -> tuple[Any, Any | None]:
        buf = self._ensure_bitmask_buffer(int(vocab_sz), dev)
        cpu_mask, gpu_mask = buf._ensure_buffers(int(vocab_sz), dev)
        return cpu_mask[0:1], (gpu_mask[0:1] if gpu_mask is not None else None)

    def _apply_ll_bitmask(self, matcher: Any, logits: Any) -> Any:
        if llguidance is None:
            raise RuntimeError("llguidance is required when active_ll_matcher is mounted")
        ll_tok = self._ensure_ll_tokenizer()
        vocab_sz = int(getattr(ll_tok, "vocab_size", logits.shape[-1]))
        buf = self._ensure_bitmask_buffer(vocab_sz, logits.device, natural_limit=max(vocab_sz, int(logits.shape[-1])))
        dev_type = getattr(logits.device, "type", "cpu")
        if dev_type == "cuda":
            try:
                return buf.apply_matcher_mask_inplace(matcher, logits, legal_stop_token_ids=())
            except (NotImplementedError, RuntimeError):
                pass
        logits_cpu = logits.detach().to("cpu", dtype=self.torch.float32).clone()
        return buf.apply_matcher_mask_inplace(matcher, logits_cpu, legal_stop_token_ids=())

    def refresh_slot_last_logits(
        self,
        bank: Any,
        *,
        effective_logits_bank: str | None = None,
        before_final_token_fn: Any = None,
    ) -> None:
        """Recompute `slot.last_logits` on `(kv_len - 1)` prefix + final token for the active slot."""
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        kv_len = len(slot.session_token_ids)
        if kv_len < 1:
            raise ValueError(f"Slot {active_id!r} has no session_token_ids to refresh last_logits")
        prefix_ids = list(slot.session_token_ids[:-1])
        final_tid = int(slot.session_token_ids[-1])
        pkv = slot.past_key_values
        can_crop_pure_gqa = (
            kv_len == 1
            or (
                pkv is not None
                and hasattr(pkv, "layers")
                and len(pkv.layers) > 0
                and all(
                    not hasattr(lyr, "conv_states")
                    and not hasattr(lyr, "recurrent_states")
                    and isinstance(getattr(lyr, "keys", None), self.torch.Tensor)
                    and isinstance(getattr(lyr, "values", None), self.torch.Tensor)
                    and lyr.keys.ndim == 4
                    and int(lyr.keys.shape[-2]) == kv_len
                    and int(lyr.values.shape[-2]) == kv_len
                    for lyr in pkv.layers
                )
            )
        )
        has_recorded_banks = len(getattr(slot, "session_token_banks", ())) == kv_len
        target_bank = resolve_fallback_bank_key(bank, getattr(self, "cartridges", {}))
        try:
            if (
                pkv is None
                and has_recorded_banks
                and before_final_token_fn is None
                and effective_logits_bank is None
            ):
                replay_banks = list(slot.session_token_banks[:-1]) + [target_bank]
                coalesced_all = self._coalesce_bank_token_runs(
                    list(slot.session_token_ids),
                    replay_banks,
                    default_bank=target_bank,
                )
                self._write_model_rope_deltas(None)
                pkv_full, last_logits = self._replay_coalesced_bank_runs(coalesced_all)
                slot.past_key_values = pkv_full
                slot.last_logits = last_logits
                slot.last_logits_bank = self.active_bank
                slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
                slot.rope_deltas = self._read_model_rope_deltas()
                slot.session_token_banks[-1] = self.active_bank
                return

            if kv_len == 1:
                pkv_prefix: Any = None
                self._write_model_rope_deltas(None)
            elif can_crop_pure_gqa:
                pkv_prefix = _clone_past_key_values(pkv)
                for lyr in pkv_prefix.layers:
                    lyr.keys = lyr.keys[:, :, : kv_len - 1, :].contiguous()
                    lyr.values = lyr.values[:, :, : kv_len - 1, :].contiguous()
                if hasattr(pkv_prefix, "_seen_tokens"):
                    pkv_prefix._seen_tokens = kv_len - 1
                self._write_model_rope_deltas(slot.rope_deltas)
            else:
                raw_prefix_banks = list(slot.session_token_banks[:-1]) if has_recorded_banks else []
                coalesced = self._coalesce_bank_token_runs(
                    prefix_ids,
                    raw_prefix_banks,
                    default_bank="Base",
                )
                self._write_model_rope_deltas(None)
                pkv_prefix, _ = self._replay_coalesced_bank_runs(coalesced)

            self._mount_bank(bank)
            if callable(before_final_token_fn):
                before_final_token_fn()
            with self.torch.no_grad():
                out = self.model(
                    input_ids=self.torch.tensor([[final_tid]], dtype=self.torch.long, device=self.device),
                    past_key_values=pkv_prefix,
                    use_cache=True,
                    logits_to_keep=1,
                )
            slot.past_key_values = out.past_key_values
            slot.last_logits = out.logits[0, -1, :]
            eff_label = effective_logits_bank if effective_logits_bank is not None else self.active_bank
            slot.last_logits_bank = eff_label
            slot.kv_banks_sha256 = getattr(self, "_mounted_banks_sha256", None)
            slot.rope_deltas = self._read_model_rope_deltas()
            if has_recorded_banks:
                slot.session_token_banks[-1] = eff_label
        except BaseException as exc:
            self._poison_slot(slot, f"refresh_slot_last_logits failed: {exc}")
            raise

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
        min_p: float | None = None,
    ) -> tuple[int, str]:
        del _pen
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        resolved_bank = resolve_fallback_bank_key(bank, getattr(self, "cartridges", {}))
        if (
            slot.last_logits is None
            or getattr(slot, "last_logits_bank", "Base") != resolved_bank
        ) and slot.session_token_ids:
            self.refresh_slot_last_logits(resolved_bank)
        if slot.last_logits is None:
            raise RuntimeError("sample_token called before any prefill")
        bank_key = normalize_bank_key(bank)
        is_new_span = (cur_span_key := (bank_key, str(phase))) != slot.active_grammar_span_key
        slot.active_grammar_span_key = cur_span_key
        if is_new_span:
            slot.active_ll_matcher = None
        if grammar_spec is not None and not _is_unconstrained_grammar_spec(grammar_spec):
            self.mount_grammar_cartridge(grammar_spec)
        elif str(phase) == "PayloadBody" and is_new_span and (mg := self.resolve_manifest_grammar(bank_key)) is not None:
            self.mount_grammar_cartridge(mg)
        elif grammar_spec is not None:
            self.mount_grammar_cartridge(grammar_spec)
        self._mount_bank(bank)
        logits = (
            slot.last_logits.detach().float().clone()
            if getattr(slot.last_logits.device, "type", "cpu") == "cuda"
            else slot.last_logits.detach().to("cpu", dtype=self.torch.float32).clone()
        )
        matcher = slot.active_ll_matcher
        if matcher is not None:
            logits = self._apply_ll_bitmask(matcher, logits)
        elif allowed_token_ids is not None:
            if not (valid_tids := [int(t) for t in allowed_token_ids if 0 <= int(t) < int(logits.shape[-1])]):
                raise ValueError("Empty allowed token set after applying generation constraints")
            masked = logits.clone().fill_(float("-inf"))
            for t in valid_tids:
                masked[t] = logits[t]
            logits = masked

        next_tid = sample_next_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
        )

        if matcher is not None:
            if not matcher.consume_token(next_tid):
                err, slot.active_ll_matcher = matcher.get_error(), None
                slot.utf8_decoder.reset()
                raise RuntimeError(
                    f"llguidance matcher rejected token {next_tid} ({self._decode_token_ids([next_tid])!r}): {err}"
                )
            if matcher.is_stopped():
                slot.active_ll_matcher = None
        piece = self._decode_incremental_utf8_step(next_tid)
        slot.last_step_token_ids = [next_tid]
        return next_tid, piece

    def consume_token(self, bank: Any, token_id: int) -> None:
        _, active_id = self._ensure_kv_slot_table()
        slot = self._current_slot()
        self._assert_slot_not_poisoned(slot, active_id)
        tid = int(token_id)
        self._mount_bank(bank)
        slot.phase = _QWEN_PHASE_LEASED  # type: ignore[attr-defined]
        try:
            self._forward_tokens(bank, [tid])
            slot.phase = _QWEN_PHASE_IDLE  # type: ignore[attr-defined]
            slot.poison_reason = None  # type: ignore[attr-defined]
        except BaseException as exc:
            self._poison_slot(slot, f"consume_token failed: {exc}")
            raise


QwenStdioWorker = LiveQwen35Engine
