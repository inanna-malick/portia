"""Load model components and manage immutable overlays and slot leases."""
from __future__ import annotations

from .. import engine as _pkg

from worker_common.checkpoint.verified_banks import inspect_bank_release, require_recurrent_release

from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..batching.blob_store import BlobStore
from ..sidecar_banks import VisitStepSidecarBank
from .decode import _TurnDecode
from .replay import _SnapshotReplay
from .slots import _SlotOperations
from .wire import _InklingKvSlotState


class LiveInkling2LoopEngine(_SlotOperations, _TurnDecode, _SnapshotReplay):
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
        _pkg.os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        _pkg.os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
        _pkg.os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        import torch

        self.torch = torch
        requested_model = model_path.strip()

        cpath = _pkg._load_explicit_cartridge_file(cartridge_json)
        cartridge_bytes = cpath.read_bytes() if cpath is not None else None
        raw_bundle = _pkg.json.loads(cartridge_bytes) if cartridge_bytes is not None else None
        artifact_family = _pkg.cartridge_family(raw_bundle) if raw_bundle is not None else None

        req_dev = (device or _pkg.os.environ.get("PORTIA_DEVICE", "")).strip().lower()
        if req_dev in ("cpu", "mps") or req_dev.startswith("cuda"):
            self.device = torch.device(req_dev)
        else:
            use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
            self.device = torch.device("cuda" if use_cuda else "cpu")
        self.load_dtype = _pkg._resolve_startup_load_dtype(torch)

        model, tokenizer, loaded_revision = _pkg.load_inkling_text_checkpoint(
            requested_model,
            device=self.device,
            dtype=self.load_dtype,
        )
        try:
            ckpt_spec = _pkg.resolve_local_or_hf_checkpoint(requested_model, allow_remote_download=False)
            resolved_path_str = str(ckpt_spec.resolved_dir)
        except FileNotFoundError:
            resolved_path_str = (
                str(_pkg.Path(requested_model).resolve())
                if _pkg.Path(requested_model).exists()
                else requested_model
            )

        resolved_family = model_family or artifact_family or (
            requested_model if "/" in requested_model and not _pkg.Path(requested_model).exists() else None
        )
        provenance = {
            "requested_model": requested_model,
            "resolved_model_family": resolved_family,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": _pkg.hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None,
            "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": False,
            "actual_model_loaded": True,
            "checkpoint_revision": loaded_revision,
            "resolved_model_path": resolved_path_str,
            "device": str(self.device),
            "dtype": str(self.load_dtype),
        }
        resolved_compile = _pkg._resolve_use_compile(use_compile, self.device)
        self._init_from_loaded_components(
            model=model,
            tokenizer=tokenizer,
            ll_tokenizer=None,
            cartridge_bundle=raw_bundle,
            provenance=provenance,
            explicit_model_family=model_family,
            natural_vocab_limit=_pkg.INKLING_NATURAL_VOCAB_LIMIT,
            use_compile=resolved_compile,
            allow_unpatched_exo_isa=_pkg._resolve_allow_unpatched_exo_isa(allow_unpatched_exo_isa),
            blob_store=blob_store if blob_store is not None else _pkg.BlobStore(blob_dir),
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
        natural_vocab_limit: int | None = None,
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
        artifact_family = _pkg.cartridge_family(cartridge_bundle) if cartridge_bundle is not None else None
        store = blob_store if blob_store is not None else _pkg.BlobStore(blob_dir)
        bundle_sha = None
        if cartridge_bundle is not None:
            raw = _pkg.json.dumps(cartridge_bundle, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            bundle_sha, _ = store.put_bytes(raw)
        provenance = {
            "requested_model": requested_model,
            "resolved_model_family": model_family or artifact_family or requested_model,
            "cartridge_model_family": artifact_family,
            "cartridge_sha256": bundle_sha,
            "cartridge_path": str(store.require_path(bundle_sha)) if bundle_sha else None,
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
            natural_vocab_limit=_pkg.INKLING_NATURAL_VOCAB_LIMIT if natural_vocab_limit is None else natural_vocab_limit,
            use_compile=use_compile,
            allow_unpatched_exo_isa=_pkg._resolve_allow_unpatched_exo_isa(allow_unpatched_exo_isa),
            blob_store=store,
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
        self.text_model = _pkg.unwrap_inkling_text_model(model)
        self._experts_patch_handle = _pkg.patch_inkling_experts_sync_free(self.text_model)
        self.text_config = self.text_model.config
        self.tokenizer = tokenizer
        self.allow_unpatched_exo_isa = bool(allow_unpatched_exo_isa)
        self.blob_store: BlobStore = blob_store if blob_store is not None else _pkg.BlobStore()
        self._slot_cancel_checker: Callable[[str], bool] | None = None
        self._inter_chunk_yield_hook: Callable[[str], None] | None = None
        self.prefill_chunk_tokens: int = _pkg.PREFILL_CHUNK_TOKENS
        self.topology = _pkg.RecurrentLoopTopology.from_text_config(self.text_config)
        self.d_model = int(self.text_config.hidden_size)
        if (
            str(getattr(self.device, "type", self.device)) == "cpu"
            and self.d_model <= 256
            and not _pkg.os.environ.get("OMP_NUM_THREADS", "").strip()
        ):
            self.torch.set_num_threads(min(2, max(1, int(self.torch.get_num_threads()))))
        self.base_intermediate_size = int(self.text_config.moe_intermediate_size)
        self.unpadded_vocab_size = int(
            getattr(self.text_config, "unpadded_vocab_size", self.text_config.vocab_size)
        )
        self.natural_vocab_limit = min(int(natural_vocab_limit), self.unpadded_vocab_size)

        gate_cap = float(getattr(self.text_config, "mlp_gate_softcap", 4.0))
        up_cap = float(getattr(self.text_config, "mlp_up_softcap", 25.0))
        require_recurrent_release(cartridge_bundle, provenance.get("resolved_model_path"), getattr(getattr(self, "model", None), "config", None))
        if cartridge_bundle is not None:
            self.sidecar_bank = _pkg.VisitStepSidecarBank.from_cartridge_manifest(
                cartridge_bundle,
                verified_release=inspect_bank_release(cartridge_bundle, provenance.get("resolved_model_path"),
                                                      provenance.get("cartridge_path"), provenance.get("cartridge_sha256"),
                                                      inkling=True, compute_dtype=self.load_dtype, allow_mismatch=provenance.get("model_mismatch_override", False)),
                d_model=self.d_model,
                base_m=self.base_intermediate_size,
                topology=self.topology,
                gate_cap=gate_cap,
                up_cap=up_cap,
                device=self.device,
            )
        else:
            self.sidecar_bank = _pkg.VisitStepSidecarBank(
                topology=self.topology,
                gate_cap=gate_cap,
                up_cap=up_cap,
            )
        self.sidecar_bank.bind_model(self.model, self.text_model)
        self._stock_sidecar_bank = _pkg.VisitStepSidecarBank(
            topology=self.topology,
            gate_cap=gate_cap,
            up_cap=up_cap,
        )
        self._stock_sidecar_bank._overlay_sha = "stock"
        self._stock_sidecar_bank.bind_model(self.model, self.text_model)
        self._overlay_banks_by_sha: OrderedDict[str, VisitStepSidecarBank] = _pkg.OrderedDict()

        self.decode_kernels = _pkg.InklingCompiledDecodeKernels(self.text_config, use_compile=use_compile)
        self.plain_codec = _pkg.PlainVocabCodec(self.tokenizer, natural_vocab_limit=self.natural_vocab_limit)
        self.ll_tokenizer = ll_tokenizer if ll_tokenizer is not None else _pkg.build_ll_tokenizer(
            self.tokenizer, natural_vocab_limit=self.natural_vocab_limit, keep_eos_token_id=_pkg.INKLING_ENDOFTEXT_ID
        )
        self.grammar_cache = _pkg.GrammarCache(
            natural_vocab_limit=self.natural_vocab_limit,
            max_entries=64,
            ll_tokenizer=self.ll_tokenizer,
            tokenizer=self.tokenizer,
        )
        self.bitmask_buffer = _pkg.PinnedGpuBitmaskBuffer(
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
        self.step_batcher = _pkg.ContinuousStepBatcher(self)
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
                h_sb = _pkg.hashlib.sha256(b"portia-mounted-inkling-sidecar-v1\0")
                for b_name in sorted(self.available_banks):
                    h_sb.update(b_name.encode("utf-8") + b"\0")
                mounted_sha = h_sb.hexdigest()

        release = getattr(getattr(self, "sidecar_bank", None), "verified_release", None)
        prov["bank_release"] = release.manifest["bank_release"] if release else None
        if release is not None:
            mounted_sha = release.replay_sha256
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
            verified_release=release,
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
        prov["tokenizer_has_exo_isa"] = not _pkg._tokenizer_has_unpatched_exo_isa(self.tokenizer)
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
        if getattr(sb, "verified_release", None) is not None:
            return sb.verified_release.replay_sha256
        raw_csha = self.runtime_provenance.get("cartridge_sha256")
        if isinstance(raw_csha, str) and len(raw_csha) == 64:
            return raw_csha.lower()
        h_sb = _pkg.hashlib.sha256(b"portia-mounted-inkling-sidecar-v1\0")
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
        valid = _pkg.validate_sha256_hex(sha256)
        cached = self._overlay_banks_by_sha.get(valid)
        if cached is not None:
            self._overlay_banks_by_sha.move_to_end(valid)
            self.blob_store.head(valid)
            return cached
        blob_path = self.blob_store.require_path(valid)
        raw_bundle = _pkg.json.loads(blob_path.read_bytes())
        gate_cap = float(getattr(self.text_config, "mlp_gate_softcap", 4.0))
        up_cap = float(getattr(self.text_config, "mlp_up_softcap", 25.0))
        bank = _pkg.VisitStepSidecarBank.from_cartridge_manifest(
            raw_bundle,
            verified_release=inspect_bank_release(raw_bundle, self.runtime_provenance.get("resolved_model_path"),
                                                  blob_path, valid, inkling=True, compute_dtype=self.load_dtype, allow_mismatch=self.runtime_provenance.get("model_mismatch_override", False)),
            d_model=self.d_model,
            base_m=self.base_intermediate_size,
            topology=self.topology,
            gate_cap=gate_cap,
            up_cap=up_cap,
            device=self.device,
        )
        bank._overlay_sha = bank.verified_release.replay_sha256 if bank.verified_release is not None else valid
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
                    active_shas.add(_pkg.validate_sha256_hex(st.overlay_key))
                except ValueError:
                    pass
        self.blob_store.set_category_pins("slot_overlays", active_shas)

    def _get_or_create_slot(self, slot_id: str) -> _InklingKvSlotState:
        norm_id = _pkg._normalize_kv_slot_id(slot_id)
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
        if isinstance(slot_or_id, _pkg._InklingKvSlotState):
            st: _InklingKvSlotState | None = slot_or_id
            eff_id = _pkg._normalize_kv_slot_id(slot_id) if slot_id is not None else self._active_kv_slot_id
        elif slot_or_id is not None:
            eff_id = _pkg._normalize_kv_slot_id(slot_or_id)
            st = self._kv_slots.get(eff_id)
        elif slot_id is not None:
            eff_id = _pkg._normalize_kv_slot_id(slot_id)
            st = self._kv_slots.get(eff_id)
        else:
            eff_id = self._active_kv_slot_id
            st = self._kv_slots.get(eff_id)
        if st is not None and st.phase == _pkg.SlotPhase.POISONED:
            raise RuntimeError(_pkg.format_poisoned_slot_error(eff_id, st.poison_reason))

    def _begin_slot_lease(
        self,
        slot: _InklingKvSlotState,
        slot_id: str,
        *,
        allow_poisoned_recovery: bool = False,
    ) -> None:
        if not allow_poisoned_recovery and slot.phase == _pkg.SlotPhase.POISONED:
            raise RuntimeError(_pkg.format_poisoned_slot_error(slot_id, slot.poison_reason))
        slot.phase = _pkg.SlotPhase.LEASED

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
        slot.phase = _pkg.SlotPhase.IDLE_COMMITTED
        slot.poison_reason = None

    def _poison_slot(self, slot: _InklingKvSlotState | None, reason: str) -> None:
        if slot is not None:
            slot.mark_poisoned(reason)

    def _poison_slot_by_id(self, slot_id: str, reason: str) -> None:
        norm_id = _pkg._normalize_kv_slot_id(slot_id)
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
            norm_id = _pkg._normalize_kv_slot_id(slot_id)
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
            require_recurrent_release(None, self.runtime_provenance.get("resolved_model_path"), getattr(getattr(self, "model", None), "config", None))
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
            slot.visit41_pin_basis_cpu = None
            slot.visit41_prompt_rows_cpu = None
        self._kv_slots.clear()
        self._kv_slots["default"] = self._new_slot_state()
        self._active_kv_slot_id = "default"
        self.active_bank = _pkg.BASE_BANK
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
            require_recurrent_release(None,self.runtime_provenance.get("resolved_model_path"),getattr(getattr(self, "model", None), "config", None))
            new_bank = _pkg.VisitStepSidecarBank(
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

        sha = _pkg.validate_sha256_hex(str(cartridge_blob_sha256).strip())
        blob_path = self.blob_store.require_path(sha)
        raw_bundle = _pkg.json.loads(blob_path.read_bytes())
        incoming_family = _pkg.cartridge_family(raw_bundle)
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
        new_bank = _pkg.VisitStepSidecarBank.from_cartridge_manifest(
            raw_bundle,
            verified_release=inspect_bank_release(raw_bundle, self.runtime_provenance.get("resolved_model_path"),
                                                  blob_path, sha, inkling=True, compute_dtype=self.load_dtype, allow_mismatch=self.runtime_provenance.get("model_mismatch_override", False)),
            d_model=self.d_model,
            base_m=self.base_intermediate_size,
            topology=self.topology,
            gate_cap=gate_cap,
            up_cap=up_cap,
            device=self.device,
        )
        new_bank._overlay_sha = new_bank.verified_release.replay_sha256 if new_bank.verified_release is not None else (sha if new_bank.is_mounted else "stock")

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
