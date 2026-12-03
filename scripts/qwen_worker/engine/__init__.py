"""`LiveQwen35Engine` dumb-tensor PyTorch + `llguidance` execution engine."""
from __future__ import annotations

import copy
from functools import cached_property
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from worker_common.checkpoint.verified_banks import inspect_bank_release, require_recurrent_release
from worker_common.checkpoint.digests import compute_installed_substrate, installed_substrate_stamp
from worker_common.banks import (
    _GPT2_UNICODE_TO_BYTE,
    _clone_past_key_values,
    _load_explicit_cartridge_file,
    _normalize_kv_slot_id,
    cartridge_family,
    compute_mounted_qwen_banks_sha256,
    canonical_manifest_bank,
    resolve_cartridge_file,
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

from ..kv_slot import _KvSlotState, _new_utf8_decoder
from ..mlp_banks import _MlpBankAndDeviceMixin

_QWEN_PHASE_IDLE: str = "idle_committed"
_QWEN_PHASE_LEASED: str = "leased"
_QWEN_PHASE_POISONED: str = "poisoned"
_QWEN_CAPABILITIES: tuple[str, ...] = (
    "isolated_kv_slots",
    "clone_kv_slot",
    "resident_prefix_sha256",
    "generate_deflated_siblings",
    "generate_raw_tokens",
    "inspect_bf16_forward",
    "reload_cartridge",
)

from .kv_slots import _KvSlotLifecycle
from .session import _EngineSession
from .generation import _TokenGeneration

class LiveQwen35Engine(_KvSlotLifecycle, _EngineSession, _TokenGeneration, _MlpBankAndDeviceMixin):
    """Pure PyTorch + `llguidance` dumb-tensor & intra-layer SwiGLU weight-bank engine."""

    def _worker_capabilities(self) -> tuple[str, ...]:
        from ..frontier.cache import frontier_batch_supported

        if frontier_batch_supported(self):
            return (*_QWEN_CAPABILITIES, "frontier_slot_batch")
        return _QWEN_CAPABILITIES

    @cached_property
    def numerical_backend_sha256(self) -> str | None:
        from ..numerics import numerical_backend_sha256

        return numerical_backend_sha256(self)

    def _select_attention_implementation(self) -> None:
        requested = os.environ.get("PORTIA_ATTN_IMPLEMENTATION", "").strip()
        if not requested:
            return
        if requested not in {"eager", "sdpa", "flash_attention_2"}:
            raise ValueError("PORTIA_ATTN_IMPLEMENTATION must be eager, sdpa, or flash_attention_2")
        if requested == "flash_attention_2":
            from ..frontier.cache import native_flash2_supported

            if not native_flash2_supported(self.device, self.load_dtype):
                raise ValueError(
                    "explicit FlashAttention-2 requires native flash-attn on NVIDIA Ampere or newer "
                    "and bfloat16 or float16"
                )
        # Set this only on the text model, not the unused VLM vision encoder.
        # Select outside checkpoint download/retry handling so a broken kernel
        # or an unsupported explicit selection remains an operator error.
        text = _unwrap_language_model(self.model)
        text.set_attn_implementation(requested)
        actual = text.config._attn_implementation
        if actual != requested:
            raise ValueError(f"Qwen selected {actual!r} instead of requested {requested!r}")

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

        previous_root = Path(resolved).resolve()
        # A first HF download can materialize the snapshot during loading.
        previous_stamp = self._snapshot_stamp(previous_root) if previous_root.is_dir() else None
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
        self._substrate_root = Path(resolved).resolve()
        self._substrate_stamp = self._snapshot_stamp(self._substrate_root)
        if (previous_root == self._substrate_root and previous_stamp is not None
                and previous_stamp != self._substrate_stamp):
            self._substrate_stamp = None
        self._installed_substrate = None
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
        self._select_attention_implementation()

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
            capabilities=self._worker_capabilities(),
            allow_mismatch=bool(allow_cartridge_model_mismatch),
        )

        release = None
        require_recurrent_release(raw_bundle, resolved, getattr(getattr(self, "model", None), "config", None))
        if raw_bundle is not None:
            release = inspect_bank_release(raw_bundle, resolved, cpath, hashlib.sha256(cartridge_bytes).hexdigest(), allow_mismatch=allow_cartridge_model_mismatch, compute_dtype=self.load_dtype)
            validate_bundle_tensors(
                raw_bundle,
                d_model=self.d_model,
                base_m=self.base_intermediate_size,
                num_layers=len(decoder_layers),
                verified_release=release,
            )
            self._load_and_widen_cartridge_bundle(raw_bundle, release)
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
            verified_release=release,
            capabilities=self._worker_capabilities(),
            allow_mismatch=bool(allow_cartridge_model_mismatch),
        )
        del pre_hello
        resolved_family = measured_hello["canonical_model_family"]
        self.effective_tokenizer_bytes = self.tokenizer.backend_tokenizer.to_str().encode("utf-8")
        self.runtime_provenance = {
            "requested_model": requested_model,
            "resolved_model_family": resolved_family,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": bool(release or self.cartridges or self.permanent_static_layers),
            "bank_release": raw_bundle["bank_release"] if release else None,
            "actual_model_loaded": True,
            "checkpoint_revision": loaded_revision,
            "effective_tokenizer_sha256": hashlib.sha256(self.effective_tokenizer_bytes).hexdigest(),
            "resolved_model_path": str(resolved),
            "device": str(self.device),
            "dtype": str(self.load_dtype),
            "attention_implementation": getattr(getattr(_unwrap_language_model(self.model), "config", None), "_attn_implementation", None),
            "measured_hello": measured_hello,
            **({"compatibility_key": compat_key} if compat_key is not None else {}),
        }

    @staticmethod
    def _snapshot_stamp(root: Path) -> dict | None:
        try:
            return installed_substrate_stamp(root)
        except (OSError, ValueError):
            # Inference can use checkpoints outside the InstalledSubstrate format.
            return None

    def measured_installed_substrate(self) -> dict:
        root = self._substrate_root
        stamp = self._substrate_stamp
        if stamp is None or stamp != installed_substrate_stamp(root):
            raise ValueError("checkpoint files differ from the loaded substrate")
        if self._installed_substrate is None:
            descriptor = compute_installed_substrate(root)
            if stamp != installed_substrate_stamp(root):
                raise ValueError("checkpoint files changed during substrate measurement")
            hello = self.runtime_provenance["measured_hello"]
            if (descriptor["files"]["config.json"] != hello["config_sha256"]
                    or descriptor["worker_tokenizer_sha256"] != hello["tokenizer_sha256"]
                    or descriptor["base_intermediate_size"] != self.base_intermediate_size):
                raise ValueError("installed substrate differs from the loaded checkpoint hello")
            self._installed_substrate = descriptor
        return copy.deepcopy(self._installed_substrate)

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
            verified_release=getattr(self, "_verified_release", None),
            capabilities=self._worker_capabilities(),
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
        expected_recurrent_shutter_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Hot-reload or unmount SwiGLU cartridge banks in-place (`0` model reload, `os.getpid()` unchanged)."""
        if getattr(self, "_worker_poisoned", False):
            raise RuntimeError(
                f"worker_poisoned: {getattr(self, '_worker_poison_reason', 'unrecoverable bank mount failure')}"
            )

        exp_sha: str | None = None
        if expected_sha256 is not None and str(expected_sha256).strip():
            cand_sha = str(expected_sha256).strip().lower()
            if len(cand_sha) != 64 or any(c not in "0123456789abcdef" for c in cand_sha):
                raise ValueError(f"expected_sha256 ({expected_sha256!r}) must be a 64-char hex digest")
            if cartridge_path is None:
                raise ValueError("expected_sha256 cannot be verified when unmounting cartridge")
            exp_sha = cand_sha

        prov = self.runtime_provenance if isinstance(getattr(self, "runtime_provenance", None), dict) else {}
        allow_mismatch = bool(prov.get("model_mismatch_override", False))

        cpath: Path | None = None
        manifest_sha: str | None = None
        artifact_family: str | None = None
        raw_bundle: dict[str, Any] | None = None

        release = None
        if expected_recurrent_shutter_sha256 is not None and cartridge_path is None:
            raise ValueError("A recurrent shutter expectation requires its bank release")
        if cartridge_path is not None:
            cpath = resolve_cartridge_file(Path(cartridge_path))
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
                    capabilities=self._worker_capabilities(),
                    allow_mismatch=allow_mismatch,
                )
            release = inspect_bank_release(raw_bundle, prov.get("resolved_model_path") or prov.get("resolved_local_path"), cpath, manifest_sha, allow_mismatch=allow_mismatch, compute_dtype=self.load_dtype)
            if expected_recurrent_shutter_sha256 is not None and (
                release is None or expected_recurrent_shutter_sha256 != release.recurrent_shutter_sha256
            ):
                raise ValueError("Loaded shutter differs from the requested recurrent release")
            new_carts, new_perm, new_grams, new_mods, max_hi = self._stage_validated_bundle_maps(raw_bundle, release)
            if max_hi > self.extended_intermediate_size:
                added = max(int(raw_bundle.get("widened_slots", 128)), max_hi - self.base_intermediate_size)
                self._widen_mlp_layers(self.base_intermediate_size, added)
        else:
            require_recurrent_release(None, prov.get("resolved_model_path") or prov.get("resolved_local_path"), getattr(getattr(self, "model", None), "config", None))
            new_carts, new_perm, new_grams, new_mods = {}, {}, {}, set()

        prev_carts = getattr(self, "cartridges", {})
        prev_perm = getattr(self, "permanent_static_layers", {})
        prev_grams = getattr(self, "manifest_mode_grammars", {})
        prev_mods = set(getattr(self, "modified_layers", set()) or set())
        prev_release = getattr(self, "_verified_release", None)
        prev_sha = getattr(self, "_mounted_banks_sha256", None)
        prev_bank = getattr(self, "active_bank", "Base")

        self._verified_release = release
        self.cartridges = new_carts
        self.permanent_static_layers = new_perm
        self.manifest_mode_grammars = new_grams
        self.modified_layers = prev_mods | new_mods
        self.active_bank = "Uninitialized"
        try:
            self._mount_bank("Base")
        except BaseException:
            if not getattr(self, "_worker_poisoned", False):
                self._verified_release = prev_release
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

        if release is not None:
            self._mounted_banks_sha256 = release.replay_sha256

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
        mounted = bool(release or available_banks or has_perm)
        prov["bank_release"] = raw_bundle["bank_release"] if release else None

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
                verified_release=release,
                capabilities=self._worker_capabilities(),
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
            if release is not None and release.recurrent_shutter_sha256 is not None:
                prov["measured_hello"]["recurrent_shutter_sha256"] = release.recurrent_shutter_sha256
            else:
                prov["measured_hello"].pop("recurrent_shutter_sha256", None)
            prov["measured_hello"]["capabilities"] = sorted(self._worker_capabilities())
        self.runtime_provenance = prov

        return {
            "status": "reloaded_cartridge",
            "worker_pid": int(os.getpid()),
            "cartridge_mounted": mounted,
            "cartridge_sha256": manifest_sha,
            "mounted_banks_sha256": self._mounted_banks_sha256,
            "recurrent_shutter_sha256": release.recurrent_shutter_sha256 if release else None,
            "available_banks": available_banks,
            "has_permanent_static": has_perm,
        }




QwenStdioWorker = LiveQwen35Engine
