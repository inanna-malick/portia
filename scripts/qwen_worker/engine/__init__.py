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
from weakref import finalize

from worker_common.checkpoint.verified_banks import (
    ResidentFingerprintVerifier, inspect_bank_release, require_recurrent_release,
)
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
    trim_process_heap,
    try_resolve_cached_snapshot_dir,
    unwrap_text_backbone as _unwrap_language_model,
)
from worker_common.grammar import (
    DEFAULT_GRAMMAR_CACHE_ENTRIES,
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
        device: str | None = None,
        resident_fingerprint: bool = False,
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

        self.model_family = model_family
        env_dev = (device or os.environ.get("PORTIA_DEVICE", "")).strip().lower()
        use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available()) and env_dev not in ("cpu", "mps")
        use_mps = (env_dev == "mps" or (not use_cuda and env_dev != "cpu")) and bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        self.device = torch.device("cuda" if use_cuda else ("mps" if use_mps else "cpu"))
        self.load_dtype = _resolve_startup_load_dtype(torch)

        previous_root = Path(resolved).resolve()
        # A first HF download can materialize the snapshot during loading.
        previous_stamp = self._snapshot_stamp(previous_root) if previous_root.is_dir() else None
        self.checkpoint_load_count = 0
        self.tokenizer, self.model, loaded_revision, resolved = _load_checkpoint_local_first(
            requested_model=requested_model,
            resolved_model=resolved,
            load_dtype=self.load_dtype,
            transformers_mod=transformers,
            cached_file_fn=cached_file,
            auto_config_cls=AutoConfig,
            auto_tokenizer_cls=AutoTokenizer,
            auto_model_cls=AutoModelForCausalLM,
            target_device=self.device,
        )
        self.checkpoint_load_count += 1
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
        self.recurrent_span_gates, self._recurrent_bank_to_col = {}, {}
        self._recurrent_pad_col, self._recurrent_routing_override, self._recurrent_gate_stack = None, None, None
        self.active_bank = "Uninitialized"
        self._in_mux_scope = False
        self._worker_poisoned = False
        self._worker_poison_reason: str | None = None
        self._mounted_banks_sha256: str | None = None
        self._verified_release = None
        self._fingerprint_verifier = ResidentFingerprintVerifier() if resident_fingerprint else None
        if self._fingerprint_verifier is not None:
            finalize(self, self._fingerprint_verifier.close)
        self._kv_slots: dict[str, _KvSlotState] = {"default": _KvSlotState()}
        self._active_kv_slot_id: str = "default"
        self._cached_ll_bitmasks = None
        self._bitmask_buffer: PinnedGpuBitmaskBuffer | None = None
        self.ll_tokenizer: Any = llguidance.hf.from_tokenizer(self.tokenizer) if llguidance is not None else None
        q_vocab = int(getattr(self.ll_tokenizer, "vocab_size", len(self.tokenizer)))
        self.grammar_cache = GrammarCache(
            max_entries=DEFAULT_GRAMMAR_CACHE_ENTRIES,
            ll_tokenizer=self.ll_tokenizer,
            tokenizer=self.tokenizer,
            natural_vocab_limit=q_vocab,
        )
        self.runtime_provenance: dict[str, Any] = {}

        try:
            first_param = next(self.model.parameters(), None) if hasattr(self.model, "parameters") else None
            if first_param is None or first_param.device.type != self.device.type:
                self.model.to(self.device)
            self.model.eval()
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
        checkpoint = self._substrate_root
        require_recurrent_release(raw_bundle, checkpoint, getattr(self.model, "config", None))
        if raw_bundle is not None:
            if self._fingerprint_verifier is not None and raw_bundle.get("bank_release") is not None:
                if self._substrate_stamp is None or installed_substrate_stamp(checkpoint) != self._substrate_stamp:
                    raise ValueError("checkpoint files differ from the loaded substrate")
            release = inspect_bank_release(
                raw_bundle, checkpoint, cpath, hashlib.sha256(cartridge_bytes).hexdigest(),
                allow_mismatch=allow_cartridge_model_mismatch, compute_dtype=self.load_dtype,
                verifier=self._fingerprint_verifier,
            )
            if self._fingerprint_verifier is not None and release is not None:
                if installed_substrate_stamp(checkpoint) != self._substrate_stamp:
                    raise ValueError("checkpoint files changed during cartridge validation")
            validate_bundle_tensors(
                raw_bundle,
                d_model=self.d_model,
                base_m=self.base_intermediate_size,
                num_layers=len(decoder_layers),
                verified_release=release,
                layers=decoder_layers,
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
        backend = self.tokenizer.backend_tokenizer
        self.effective_tokenizer_bytes = backend.to_str().encode("utf-8")
        controls = {name: backend.token_to_id(piece) for name, piece in (
            ("think_close", "</think>"), ("im_end", "<|im_end|>"),
            ("endoftext", "<|endoftext|>"), ("im_start", "<|im_start|>"),
        )}
        if controls["endoftext"] is None and all(controls[key] is not None for key in ("think_close", "im_end", "im_start")):
            controls["endoftext"] = self.tokenizer.eos_token_id
        if any(row is not None and not 0 <= row < measured_hello["vocab_size"] for row in controls.values()):
            raise ValueError("Qwen ChatML control token lies outside the loaded checkpoint vocabulary")
        self.runtime_provenance = {
            **({"qwen_thinking_tokens": controls} if all(row is not None for row in controls.values()) else {}),
            "requested_model": requested_model,
            "resolved_model_family": resolved_family,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": bool(
                release or self.cartridges or self.permanent_static_layers or self.recurrent_span_gates
            ),
            "bank_release": raw_bundle["bank_release"] if release else None,
            "actual_model_loaded": True,
            "checkpoint_load_count": self.checkpoint_load_count,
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
        reset_slots: bool = False,
    ) -> dict[str, Any]:
        """Validate a new overlay before modifying the resident model or its slots."""
        if getattr(self, "_worker_poisoned", False):
            raise RuntimeError(f"worker_poisoned: {self._worker_poison_reason}")
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str):
                raise ValueError("expected_sha256 must be a 64-char hex digest")
            expected_sha256 = expected_sha256.strip().lower()
            if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
                raise ValueError("expected_sha256 must be a 64-char hex digest")
            if cartridge_path is None:
                raise ValueError("expected_sha256 cannot be verified when unmounting cartridge")

        prov = dict(self.runtime_provenance)
        allow_mismatch = bool(prov.get("model_mismatch_override", False))
        resolved_path = (getattr(self, "_substrate_root", None)
                         or prov.get("resolved_model_path") or prov.get("resolved_local_path"))
        config = getattr(self.model, "config", None)
        stamp = getattr(self, "_substrate_stamp", None)
        if stamp is not None and stamp != installed_substrate_stamp(self._substrate_root):
            raise ValueError("checkpoint files differ from the loaded substrate")

        cpath, manifest_sha, artifact_family, raw_bundle, release = None, None, None, None, None
        new_carts, new_perm, new_grams, new_rec_gates, new_mods = {}, {}, {}, {}, set()
        width = self.base_intermediate_size
        if cartridge_path is not None:
            cpath = resolve_cartridge_file(Path(cartridge_path)).resolve()
            raw_bytes = cpath.read_bytes()
            manifest_sha = hashlib.sha256(raw_bytes).hexdigest()
            if expected_sha256 is not None and manifest_sha != expected_sha256:
                raise ValueError(f"Cartridge manifest SHA-256 mismatch: expected {expected_sha256}, got {manifest_sha}")
            raw_bundle = json.loads(raw_bytes)
            if not isinstance(raw_bundle, dict):
                raise ValueError("Cartridge manifest must be a JSON object")
            header = raw_bundle.get("header")
            header = header if isinstance(header, dict) else {}
            manifest_width = raw_bundle.get("base_intermediate_size", header.get("base_intermediate_size"))
            if any(type(m) is not int or m != width for m in (manifest_width, header.get("base_intermediate_size", width))):
                raise ValueError(f"Cartridge base_intermediate_size ({manifest_width!r}) != engine.base_intermediate_size ({width})")
            artifact_family = cartridge_family(raw_bundle)
            require_recurrent_release(raw_bundle, resolved_path, config)
            release = inspect_bank_release(raw_bundle, resolved_path, cpath, manifest_sha,
                                           allow_mismatch=allow_mismatch, compute_dtype=self.load_dtype,
                                           verifier=getattr(self, "_fingerprint_verifier", None))
            if release is not None and getattr(self, "checkpoint_load_count", 0) and stamp is None:
                raise ValueError("Cannot verify release against the loaded substrate")
            new_carts, new_perm, new_grams, new_rec_gates, new_mods, max_hi = self._stage_validated_bundle_maps(
                raw_bundle, release
            )
            if max_hi > width:
                width += max(int(raw_bundle.get("widened_slots", 128)), max_hi - width)
        else:
            require_recurrent_release(None, resolved_path, config)
        shutter_sha = release.recurrent_shutter_sha256 if release else None
        if expected_recurrent_shutter_sha256 is not None and expected_recurrent_shutter_sha256 != shutter_sha:
            raise ValueError("Loaded shutter differs from the requested recurrent release")

        mounted_sha = release.replay_sha256 if release else compute_mounted_qwen_banks_sha256(
            new_carts,
            new_perm,
            torch_mod=self.torch,
            compute_dtype=self.load_dtype,
            recurrent_span_gates=new_rec_gates,
        )
        if config is not None:
            hello, compat = compute_measured_worker_hello(
                model=self.model,
                tokenizer=self.tokenizer,
                resolved_model_path=resolved_path,
                requested_model=str(prov.get("requested_model") or getattr(self, "requested_model", "")),
                explicit_model_family=getattr(self, "model_family", None),
                cartridge_model_family=artifact_family,
                load_dtype=self.load_dtype,
                base_intermediate_size_override=self.base_intermediate_size,
                extended_intermediate_size_override=width,
                mounted_banks_sha256=mounted_sha,
                verified_release=release,
                capabilities=self._worker_capabilities(),
                allow_mismatch=allow_mismatch,
            )
            prov.update(measured_hello=hello, resolved_model_family=hello["canonical_model_family"])
            if compat is not None:
                prov["compatibility_key"] = compat
            else:
                prov.pop("compatibility_key", None)
        elif isinstance(prov.get("measured_hello"), dict):
            hello = dict(prov["measured_hello"], capabilities=sorted(self._worker_capabilities()))
            for name, value in (("mounted_banks_sha256", mounted_sha), ("recurrent_shutter_sha256", shutter_sha)):
                if value is None:
                    hello.pop(name, None)
                else:
                    hello[name] = value
            prov["measured_hello"] = hello
        if stamp is not None and stamp != installed_substrate_stamp(self._substrate_root):
            raise ValueError("checkpoint files changed during cartridge validation")

        available_banks = sorted(
            {b for b in new_carts if b != "Base" and new_carts[b]}
            | {b for b in new_rec_gates if b != "Base" and new_rec_gates[b]}
        )
        has_perm = any(bool(v) for v in new_perm.values())
        mounted = bool(release or available_banks or has_perm)
        prov.update(cartridge_model_family=artifact_family, cartridge_sha256=manifest_sha,
                    cartridge_path=str(cpath) if cpath is not None else None, cartridge_mounted=mounted,
                    bank_release=raw_bundle["bank_release"] if release else None)
        self._replace_cartridge(new_carts, new_perm, new_grams, new_rec_gates, new_mods, release, width)
        self._mounted_banks_sha256 = mounted_sha
        self._reset_cartridge_kv(reset_slots)
        self.runtime_provenance = prov
        return {
            "status": "reloaded_cartridge",
            "worker_pid": os.getpid(),
            "cartridge_mounted": mounted,
            "cartridge_sha256": manifest_sha,
            "mounted_banks_sha256": mounted_sha,
            "recurrent_shutter_sha256": shutter_sha,
            "available_banks": available_banks,
            "has_permanent_static": has_perm,
        }


QwenStdioWorker = LiveQwen35Engine
