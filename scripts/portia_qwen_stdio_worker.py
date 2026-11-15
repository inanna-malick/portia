#!/usr/bin/env python3
"""Dumb-tensor PyTorch + `llguidance` JSON-over-stdio worker for `portia-runtime` / `portia-cli`."""
from __future__ import annotations

import argparse, codecs, dataclasses, gc, hashlib, json, math, os, sys, warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
for _k, _v in (
    ("PYTORCH_ENABLE_MPS_FALLBACK", "1"),
    ("TRANSFORMERS_VERBOSITY", "error"),
    ("TOKENIZERS_PARALLELISM", "false"),
):
    os.environ.setdefault(_k, _v)
warnings.filterwarnings("ignore")

try:
    import llguidance, llguidance.hf, llguidance.torch

    if hasattr(llguidance.torch.apply_token_bitmask_inplace_kernel, "_torchdynamo_orig_callable"):
        llguidance.torch.apply_token_bitmask_inplace_kernel = llguidance.torch.apply_token_bitmask_inplace_kernel._torchdynamo_orig_callable
except ImportError:
    llguidance = None  # type: ignore[assignment]

_SIMPLE_BANKS = {"Base": "Base", "OrientTrunk": "OrientTrunk"}
_CANONICAL_MODES = ("PROBE", "READ", "ASK", "WRITE", "RESULT", "ABSTAIN")
_PREFILL_BANKS = {"Schema": "Prefill:Schema", "User": "Prefill:User", "ToolObs": "Prefill:ToolObs"}
_BS = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_EXTRA_BS = [b for b in range(256) if b not in _BS]
_GPT2_UNICODE_TO_BYTE = {chr(c): b for b, c in zip(_BS + _EXTRA_BS, _BS + [256 + i for i in range(len(_EXTRA_BS))])}


def _canonicalize_mode_token(raw_mode: str, prefix: str = "ModePayload") -> str | None:
    mode = raw_mode.strip().upper()
    return f"{prefix}:{mode.capitalize()}" if mode in _CANONICAL_MODES else None


def canonical_manifest_bank(name: str) -> str:
    """Match Rust `CartridgeBank::from_wire_key` strictly on canonical serialized dynamic bank names."""
    text = name.strip()
    if text in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[text]
    for prefix in ("ModePayload", "ModePlan"):
        if text.startswith(f"{prefix}:") and (res := _canonicalize_mode_token(text.split(":", 1)[1], prefix)) is not None:
            return res
    if text.startswith("Prefill:") and (seg := text.split(":", 1)[1].strip()) in _PREFILL_BANKS:
        return _PREFILL_BANKS[seg]
    raise ValueError(f"Unsupported cartridge bank {name!r}")


def normalize_bank_key(bank: Any) -> str:
    if isinstance(bank, dict):
        for prefix in ("ModePayload", "ModePlan"):
            if prefix in bank:
                raw_mode = str(bank[prefix])
                return _canonicalize_mode_token(raw_mode, prefix) or f"{prefix}:{raw_mode.strip().capitalize()}"
        if "PrefillSegment" in bank:
            return _PREFILL_BANKS.get(seg := str(bank["PrefillSegment"]).strip(), f"Prefill:{seg}")
    s = str(bank).strip()
    if s in _SIMPLE_BANKS:
        return _SIMPLE_BANKS[s]
    if s.startswith("ModePlan:"):
        return _canonicalize_mode_token(s.split(":", 1)[1], "ModePlan") or s
    if s.startswith("Prefill:"):
        return _PREFILL_BANKS.get(s.split(":", 1)[1].strip(), s)
    return _canonicalize_mode_token(s.split(":", 1)[1] if s.startswith("ModePayload:") else s, "ModePayload") or s


def resolve_fallback_bank_key(bank: Any, available_banks: Any) -> str:
    """Resolve `bank` to itself when mounted in `available_banks`; otherwise fall back strictly to `'Base'`."""
    bank_key = normalize_bank_key(bank)
    return bank_key if bank_key != "Base" and bank_key in available_banks else "Base"


def cartridge_family(raw: dict[str, Any]) -> str | None:
    hdr = raw.get("header") if isinstance(raw.get("header"), dict) else {}
    h_compat = hdr.get("checkpoint_compatibility") if isinstance(hdr.get("checkpoint_compatibility"), dict) else {}
    t_compat = raw.get("checkpoint_compatibility") if isinstance(raw.get("checkpoint_compatibility"), dict) else {}
    cands = (hdr.get("model_family"), h_compat.get("canonical_model_family"), t_compat.get("canonical_model_family"), raw.get("model_family"), raw.get("model_id"))
    ids = [v for v in cands if v is not None]
    if any(not isinstance(v, str) or not v.strip() for v in ids) or len(set(ids)) > 1:
        raise ValueError("Conflicting or empty cartridge identities across header / checkpoint_compatibility / model_id")
    return ids[0] if ids else None


def validate_bundle_tensors(raw: dict[str, Any], *, d_model: int, base_m: int, num_layers: int) -> None:
    """Validate every mounted entry's dimensions, slot bounds, non-overlap, and finite weights before mounting."""
    cartridge_family(raw)
    capacity = raw.get("widened_slots")
    if not isinstance(capacity, int) or isinstance(capacity, bool) or not 1 <= capacity <= 128:
        raise ValueError("Invalid widened_slots: expected 1..128")
    hdr = raw.get("header") or {}
    if raw.get("base_intermediate_size", base_m) != base_m or hdr.get("base_intermediate_size", base_m) != base_m:
        raise ValueError("Cartridge base_intermediate_size does not match model")
    if any(k in hdr and hdr[k] != d_model for k in ("hidden_dim", "d_model")):
        raise ValueError("Cartridge hidden_dim / d_model does not match model")
    bank_map, permanent = raw.get("banks", {}), raw.get("permanent_static", {})
    if not isinstance(bank_map, dict) or not isinstance(permanent, dict):
        raise ValueError("banks and permanent_static must be layer maps")
    occupied: dict[tuple[str, int], set[int]] = {}
    entry_count = 0
    for bank, layers in [(canonical_manifest_bank(n), lmap) for n, lmap in bank_map.items()] + [("__permanent_static__", permanent)]:
        if not isinstance(layers, dict):
            raise ValueError(f"Cartridge bank {bank!r} must be a layer map")
        for layer, entries in layers.items():
            if not str(layer).isdigit() or not 0 <= int(layer) < num_layers:
                raise ValueError(f"Invalid layer {layer!r} for {num_layers} model layers")
            slots = occupied.setdefault((bank, int(layer)), set())
            for entry in entries if isinstance(entries, list) else [entries]:
                entry_count += 1
                if not isinstance(entry, dict):
                    raise ValueError("Cartridge slot entries must be objects")
                lo, hi = entry.get("slot_lo"), entry.get("slot_hi")
                if any(not isinstance(x, int) or isinstance(x, bool) for x in (lo, hi)) or not base_m <= lo < hi <= base_m + capacity:  # type: ignore[operator]
                    raise ValueError("Cartridge slot outside declared widened bounds")
                if slots.intersection(range(lo, hi)):  # type: ignore[arg-type]
                    raise ValueError("Overlapping slots in cartridge bank")
                slots.update(range(lo, hi))  # type: ignore[arg-type]
                for key, rows, cols in (("w_gate", hi - lo, d_model), ("w_up", hi - lo, d_model), ("w_down", d_model, hi - lo)):  # type: ignore[operator]
                    vals = entry.get(key)
                    if not isinstance(vals, list) or len(vals) != rows or any(not isinstance(r, list) or len(r) != cols for r in vals):
                        raise ValueError(f"Invalid dimensions for {key}")
                    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for r in vals for v in r):
                        raise ValueError(f"Nonfinite or invalid weight in {key}")
    if not entry_count:
        raise ValueError("Empty executable cartridge")
    if any(b != "__permanent_static__" and s.intersection(occupied.get(("__permanent_static__", l), set())) for (b, l), s in occupied.items()):
        raise ValueError("Permanent static and dynamic slots overlap")


def _load_explicit_cartridge_file(cartridge_arg: str | None) -> Path | None:
    raw = cartridge_arg if cartridge_arg is not None else os.environ.get("PORTIA_CARTRIDGE_JSON")
    if raw is None or not raw.strip() or raw.strip().lower() == "none":
        return None
    cand = Path(raw.strip())
    if not cand.is_absolute() and not cand.is_file() and (rc := Path(__file__).resolve().parent.parent / cand).is_file():
        return rc
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Cartridge JSON file not found: {raw!r}")


def _is_unconstrained_grammar_spec(gspec: Any) -> bool:
    if gspec is None or (isinstance(gspec, str) and gspec.strip().lower() in ("", "unconstrained", "none")):
        return True
    return isinstance(gspec, dict) and (
        ("Unconstrained" in gspec and len(gspec) == 1)
        or ("kind" in gspec and str(gspec.get("kind", "")).strip().lower() in ("", "unconstrained", "none"))
    )


def _grammar_to_lark(grammar_spec: Any, tok_obj: Any) -> str | None:
    if _is_unconstrained_grammar_spec(grammar_spec):
        return None
    if isinstance(grammar_spec, str):
        return grammar_spec
    if not isinstance(grammar_spec, dict):
        raise TypeError(f"Invalid grammar_spec type: {type(grammar_spec)!r}")
    for tag, mapped in (("LarkGrammar", "lark_grammar"), ("JsonSchema", "json_schema"), ("LiteralSet", "literal_set")):
        if tag in grammar_spec:
            kind, spec = mapped, grammar_spec[tag]
            break
    else:
        kind, spec = str(grammar_spec.get("kind", "")).strip().lower(), grammar_spec.get("spec")
    if kind == "lark_grammar":
        return str(spec)
    if kind == "json_schema":
        if llguidance is None:
            raise RuntimeError("llguidance is required to mount json_schema")
        return str(llguidance.LLMatcher.grammar_from_json_schema(spec if isinstance(spec, str) else json.dumps(spec)))
    if kind == "literal_set":
        literals = [str(s) for s in (spec or []) if str(s)]
        if not literals:
            return None
        branches = []
        for lit in literals:
            tids = [int(t) for t in tok_obj.encode(lit, add_special_tokens=False)] if hasattr(tok_obj, "encode") else []
            esc = lit.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
            branches.append(" ".join(f"<[{t}]>" for t in tids) if tids else f'"{esc}"')
        return "start: " + " | ".join(branches)
    raise ValueError(f"Unsupported grammar_spec kind: {kind!r}")


def _resolve_hf_hub_cache_root() -> Path:
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if val := os.environ.get(env_key, "").strip():
            return Path(val)
    if hf_home := os.environ.get("HF_HOME", "").strip():
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _resolve_hf_repo_cache(repo_dir: Path) -> str | None:
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.is_dir():
        return None
    valid = lambda d: d.is_dir() and (d / "config.json").is_file() and (
        any(p.is_file() for p in d.glob("*.safetensors"))
        or any(p.is_file() for p in d.glob("*.bin"))
        or (d / "model.safetensors.index.json").is_file()
    )
    ref_main = repo_dir / "refs" / "main"
    if (
        ref_main.is_file()
        and (rev := ref_main.read_text(encoding="utf-8").strip())
        and "/" not in rev
        and "\\" not in rev
        and rev not in (".", "..")
        and valid(snaps_dir / rev)
    ):
        return str(snaps_dir / rev)
    snaps = sorted(s for s in snaps_dir.iterdir() if valid(s))
    return str(snaps[-1]) if snaps else None


_EXPECTED_VLM_AUX_PREFIXES = ("mtp.", "model.mtp.", "visual.", "model.visual.")


def _verify_pretrained_loading_info(model: Any, loading_info: dict[str, Any]) -> None:
    if error_msgs := [str(e) for e in (loading_info.get("error_msgs") or ()) if str(e).strip()]:
        raise RuntimeError(f"HuggingFace from_pretrained reported load errors: {error_msgs}")
    if mismatched := list(loading_info.get("mismatched_keys") or ()):
        raise RuntimeError(f"HuggingFace from_pretrained reported mismatched tensor shapes: {mismatched}")
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None)
    tied_ok = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(text_cfg, "tie_word_embeddings", False))
    tied_keys = set(getattr(model, "_tied_weights_keys", None) or ())
    unexpected_missing: list[str] = []
    for key in loading_info.get("missing_keys") or ():
        k = str(key)
        if k.startswith(_EXPECTED_VLM_AUX_PREFIXES) or k.endswith(".inv_freq"):
            continue
        if (tied_ok and k in ("lm_head.weight", "model.lm_head.weight", "model.language_model.lm_head.weight")) or k in tied_keys:
            continue
        unexpected_missing.append(k)
    if unexpected_missing:
        raise RuntimeError(f"Checkpoint missing required decoder/trunk weights on load: {unexpected_missing}")


def _load_causal_lm_checked(auto_model_cls: Any, target_id: Any, **kwargs: Any) -> Any:
    try:
        loaded = auto_model_cls.from_pretrained(target_id, **kwargs, output_loading_info=True)
    except TypeError:
        return auto_model_cls.from_pretrained(target_id, **kwargs)
    if isinstance(loaded, tuple) and len(loaded) == 2 and isinstance(loaded[1], dict):
        model, loading_info = loaded
        _verify_pretrained_loading_info(model, loading_info)
        return model
    return loaded


def _resolve_capture_layers(req: dict[str, Any]) -> tuple[list[int], int | None, bool]:
    raw_multi, raw_single = req.get("capture_layers"), req.get("capture_layer")
    legacy_single = int(raw_single) if raw_single is not None else None
    ordered = list(dict.fromkeys(int(i) for i in (raw_multi if isinstance(raw_multi, list) else [])))
    if legacy_single is not None and legacy_single not in ordered:
        ordered.append(legacy_single)
    return ordered, legacy_single, bool(req.get("capture_residual", False))


def _new_utf8_decoder() -> codecs.IncrementalDecoder:
    return codecs.getincrementaldecoder("utf-8")(errors="replace")


@dataclasses.dataclass
class _KvSlotState:
    """Isolated per-session KV/DeltaNet cache, logits, llguidance automaton, and UTF-8 stream state."""

    past_key_values: Any = None
    last_logits: Any = None
    session_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_step_token_ids: list[int] = dataclasses.field(default_factory=list)
    last_captured_layers: dict[str, dict[str, list[float]]] = dataclasses.field(default_factory=dict)
    active_ll_matcher: Any = None
    active_grammar_span_key: tuple[str, str] | None = None
    utf8_decoder: codecs.IncrementalDecoder = dataclasses.field(default_factory=_new_utf8_decoder)
    needs_kv_rebuild: bool = False


def _normalize_kv_slot_id(raw_slot: Any) -> str:
    if raw_slot is None:
        return "default"
    text = str(raw_slot).strip()
    return text if text else "default"


def _set_hf_download_progress(enabled: bool, transformers_mod: Any) -> None:
    if enabled:
        transformers_mod.utils.logging.enable_progress_bar()
    else:
        transformers_mod.utils.logging.disable_progress_bar()
    try:
        import huggingface_hub.utils as hf_utils

        if enabled and not os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS", "").strip():
            hf_utils.enable_progress_bars()
        elif not enabled:
            hf_utils.disable_progress_bars()
    except Exception:
        pass


def _resolve_startup_load_dtype(torch_mod: Any, raw_env_dtype: str | None = None) -> Any:
    dtype_map = {
        "bf16": torch_mod.bfloat16,
        "bfloat16": torch_mod.bfloat16,
        "fp16": torch_mod.float16,
        "float16": torch_mod.float16,
        "fp32": torch_mod.float32,
        "float32": torch_mod.float32,
    }
    key = (raw_env_dtype if raw_env_dtype is not None else os.environ.get("PORTIA_DTYPE", "")).strip().lower()
    return dtype_map.get(key, torch_mod.bfloat16)


def _load_checkpoint_local_first(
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
            loaded_revision = cfg_dir.name if cfg_dir.parent.name == "snapshots" else getattr(cfg, "_commit_hash", None)
            tokenizer = auto_tokenizer_cls.from_pretrained(target_id, revision=loaded_revision, local_files_only=local_only)
            model = _load_causal_lm_checked(
                auto_model_cls,
                target_id,
                config=cfg,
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


class LiveQwen35Engine:
    """Pure PyTorch + `llguidance` dumb-tensor & intra-layer SwiGLU weight-bank engine."""

    def __init__(
        self, model_path: str, cartridge_json: str | None = None, *, model_family: str | None = None, allow_cartridge_model_mismatch: bool = False
    ) -> None:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
        import torch, transformers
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
        use_mps = (env_dev == "mps" or (not use_cuda and env_dev != "cpu")) and bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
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
        first_mlp = self.model.model.layers[0].mlp
        self.base_intermediate_size, self.d_model = int(first_mlp.gate_proj.weight.shape[0]), int(first_mlp.gate_proj.weight.shape[1])
        self.reserved_slots, self.extended_intermediate_size = 128, self.base_intermediate_size
        self.modified_layers, self.cartridges, self.permanent_static_layers, self.manifest_mode_grammars = set(), {}, {}, {}
        self.active_bank = "Uninitialized"
        self._kv_slots: dict[str, _KvSlotState] = {"default": _KvSlotState()}
        self._active_kv_slot_id: str = "default"
        self._cached_ll_bitmasks = None
        self.ll_tokenizer: Any = llguidance.hf.from_tokenizer(self.tokenizer) if llguidance is not None else None
        self.runtime_provenance: dict[str, Any] = {}

        try:
            self.model.to(self.device).eval()
        except (NotImplementedError, RuntimeError, TypeError):
            if self.device.type != "mps":
                raise
            self._fallback_mps_to_cpu()
            self.model.eval()

        if raw_bundle is not None:
            validate_bundle_tensors(raw_bundle, d_model=self.d_model, base_m=self.base_intermediate_size, num_layers=len(self.model.model.layers))
            self._load_and_widen_cartridge_bundle(raw_bundle)

        resolved_family = model_family or artifact_family or (requested_model if "/" in requested_model and not Path(requested_model).exists() else None)
        self.runtime_provenance = {
            "requested_model": requested_model, "resolved_model_family": resolved_family, "cartridge_model_family": artifact_family,
            "cartridge_sha256": hashlib.sha256(cartridge_bytes).hexdigest() if cartridge_bytes is not None else None,
            "cartridge_path": str(cpath.resolve()) if cpath else None, "model_mismatch_override": bool(allow_cartridge_model_mismatch),
            "cartridge_mounted": bool(self.cartridges or self.permanent_static_layers), "actual_model_loaded": True,
            "checkpoint_revision": loaded_revision, "resolved_model_path": str(resolved), "device": str(self.device), "dtype": str(self.load_dtype),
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

    def select_kv_slot(self, raw_slot: Any = None) -> str:
        slots, _ = self._ensure_kv_slot_table()
        slot_id = _normalize_kv_slot_id(raw_slot)
        if slot_id not in slots:
            slots[slot_id] = _KvSlotState()
        self.__dict__["_active_kv_slot_id"] = slot_id
        return slot_id

    def drop_kv_slot(self, raw_slot: Any) -> bool:
        slots, active_id = self._ensure_kv_slot_table()
        slot_id = _normalize_kv_slot_id(raw_slot)
        removed = slots.pop(slot_id, None)
        if active_id == slot_id:
            self.__dict__["_active_kv_slot_id"] = "default"
        if removed is not None:
            removed.past_key_values, removed.last_logits, removed.active_ll_matcher = None, None, None
            removed.session_token_ids.clear()
            removed.last_step_token_ids.clear()
            removed.last_captured_layers.clear()
            self._release_accelerator_cache()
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
        path = Path(stripped)
        if path.exists():
            if (path / "snapshots").is_dir() and (r := _resolve_hf_repo_cache(path)) is not None:
                return r
            if path.name == "snapshots" and path.is_dir() and (r := _resolve_hf_repo_cache(path.parent)) is not None:
                return r
            return str(path)
        hub = _resolve_hf_hub_cache_root()
        repo_dir = stripped if stripped.startswith("models--") else "models--" + stripped.replace("/", "--")
        return _resolve_hf_repo_cache(hub / repo_dir) or stripped

    def _ensure_ll_tokenizer(self) -> Any:
        if getattr(self, "ll_tokenizer", None) is None:
            if llguidance is None:
                raise RuntimeError("llguidance is required to mount grammar_spec")
            self.ll_tokenizer = self.tokenizer.to_ll_tokenizer() if hasattr(self.tokenizer, "to_ll_tokenizer") else llguidance.hf.from_tokenizer(self.tokenizer)
        return self.ll_tokenizer

    def mount_grammar_cartridge(self, grammar_spec: dict[str, Any] | str | None) -> None:
        lark = _grammar_to_lark(grammar_spec, getattr(self, "tokenizer", None))
        if lark is None:
            self.active_ll_matcher = None
            return
        matcher = llguidance.LLMatcher(self._ensure_ll_tokenizer(), lark, log_level=0)
        if matcher.is_error():
            self.active_ll_matcher = None
            raise ValueError(f"Invalid llguidance grammar: {matcher.get_error()}")
        self.active_ll_matcher = matcher

    @staticmethod
    def _iter_bundle_layers(raw_bundle: dict[str, Any]) -> list[tuple[str, str, Any]]:
        banks = raw_bundle.get("banks", {})
        return [(b, str(l), e) for b, bs in banks.items() if isinstance(bs, dict) for l, e in bs.items() if str(l).isdigit()] if isinstance(banks, dict) else []

    def _widen_mlp_layers_once(self, base_m: int, added_slots: int) -> None:
        torch, nn = self.torch, self.torch.nn
        cur_m = int(self.model.model.layers[0].mlp.gate_proj.weight.shape[0])
        if cur_m >= base_m + added_slots:
            self.base_intermediate_size, self.reserved_slots, self.extended_intermediate_size = base_m, added_slots, cur_m
            return
        m_ext = base_m + added_slots
        with torch.no_grad():
            for block in self.model.model.layers:
                blk_mlp = block.mlp
                gw, uw, dw = blk_mlp.gate_proj.weight, blk_mlp.up_proj.weight, blk_mlp.down_proj.weight
                d_model, dtype, dev = int(gw.shape[1]), gw.dtype, gw.device
                ng = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dtype)
                nu = nn.Linear(d_model, m_ext, bias=False, device=dev, dtype=dtype)
                nd = nn.Linear(m_ext, d_model, bias=False, device=dev, dtype=dtype)
                ng.weight.zero_(), nu.weight.zero_(), nd.weight.zero_()
                ng.weight[:base_m].copy_(gw.detach()[:base_m])
                nu.weight[:base_m].copy_(uw.detach()[:base_m])
                nd.weight[:, :base_m].copy_(dw.detach()[:, :base_m])
                if hasattr(blk_mlp, "intermediate_size"):
                    blk_mlp.intermediate_size = m_ext
                blk_mlp.gate_proj, blk_mlp.up_proj, blk_mlp.down_proj = ng, nu, nd
        self.base_intermediate_size, self.reserved_slots, self.extended_intermediate_size = base_m, m_ext - base_m, m_ext
        if getattr(self.device, "type", "cpu") in ("mps", "cuda"):
            self._release_accelerator_cache()

    def _widen_mlp_layers(self, base_m: int, added_slots: int) -> None:
        try:
            self._widen_mlp_layers_once(base_m, added_slots)
        except (NotImplementedError, RuntimeError):
            if getattr(self.device, "type", "cpu") != "mps":
                raise
            self._fallback_mps_to_cpu()
            self._widen_mlp_layers_once(base_m, added_slots)

    def _load_and_widen_cartridge_bundle(self, raw_bundle: dict[str, Any]) -> None:
        validate_bundle_tensors({**raw_bundle, "widened_slots": raw_bundle.get("widened_slots", 128)}, d_model=self.d_model, base_m=self.base_intermediate_size, num_layers=len(self.model.model.layers))
        self.permanent_static_layers, self.manifest_mode_grammars = getattr(self, "permanent_static_layers", {}), getattr(self, "manifest_mode_grammars", {})
        max_hi = self.base_intermediate_size
        for target_map, lkey, slot_data in [
            (self.cartridges.setdefault(canonical_manifest_bank(b), {}), l, d) for b, l, d in self._iter_bundle_layers(raw_bundle)
        ] + [(self.permanent_static_layers, l, d) for l, d in raw_bundle.get("permanent_static", {}).items() if str(l).isdigit()]:
            self.modified_layers.add(int(lkey))
            entries = list(slot_data if isinstance(slot_data, list) else [slot_data])
            target_map.setdefault(str(int(lkey)), []).extend(entries)
            max_hi = max([max_hi] + [int(e["slot_hi"]) for e in entries if isinstance(e, dict) and "slot_hi" in e])
        for mkey, gspec in (raw_bundle.get("mode_grammars") or {}).items() if isinstance(raw_bundle.get("mode_grammars"), dict) else ():
            norm_bkey = normalize_bank_key(mkey)
            self.manifest_mode_grammars[norm_bkey] = gspec
            self.manifest_mode_grammars[norm_bkey.split(":", 1)[1] if norm_bkey.startswith("ModePayload:") else str(mkey).strip()] = gspec
        if max_hi > self.base_intermediate_size:
            self._widen_mlp_layers(self.base_intermediate_size, max(int(raw_bundle.get("widened_slots", 128)), max_hi - self.base_intermediate_size))

    def resolve_manifest_grammar(self, bank: Any) -> Any | None:
        grammars, bank_key = getattr(self, "manifest_mode_grammars", None) or {}, normalize_bank_key(bank)
        cands = [bank_key] + ([s, s.upper(), s.lower()] if bank_key.startswith("ModePayload:") and (s := bank_key.split(":", 1)[1]) else [])
        return next((grammars[k] for k in cands if k in grammars and not _is_unconstrained_grammar_spec(grammars[k])), None)

    def _utf8_incremental_decoder(self) -> codecs.IncrementalDecoder:
        if getattr(self, "_utf8_decoder", None) is None:
            self._utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        return self._utf8_decoder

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
            if isinstance(raw_tokens := getattr(tok, "tokens", None), (list, tuple)) and 0 <= idx < len(raw_tokens) and isinstance(raw_tokens[idx], (bytes, bytearray)):
                return bytes(raw_tokens[idx])
        ll_tok = getattr(self, "ll_tokenizer", None)
        if ll_tok is None and llguidance is not None and tok is not None:
            try: ll_tok = self._ensure_ll_tokenizer()
            except Exception: ll_tok = None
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
        return self._utf8_incremental_decoder().decode(self._raw_token_bytes(int(next_tid)), final=False)

    def reset_task_execution_state(self) -> None:
        self._last_step_token_ids.clear()
        self._utf8_incremental_decoder().reset()
        self.active_ll_matcher, self._active_grammar_span_key = None, None

    def reset_session(self) -> None:
        slot = self._current_slot()
        slot.past_key_values, slot.last_logits, slot.needs_kv_rebuild = None, None, False
        slot.session_token_ids.clear()
        slot.last_captured_layers.clear()
        self.reset_task_execution_state()
        self._mount_bank("Base")
        self._release_accelerator_cache()

    def close(self) -> None:
        slots, _ = self._ensure_kv_slot_table()
        for slot in slots.values():
            slot.past_key_values, slot.last_logits, slot.active_ll_matcher, slot.needs_kv_rebuild = None, None, None, False
            slot.session_token_ids.clear()
            slot.last_step_token_ids.clear()
            slot.last_captured_layers.clear()
        slots.clear()
        self._cached_ll_bitmasks = None
        try: self.model.to("cpu")
        except Exception: pass
        self._release_accelerator_cache()

    def _infer_current_load_dtype(self) -> Any:
        if (dt := getattr(self, "load_dtype", None)) is not None:
            return dt
        layers = getattr(getattr(getattr(self, "model", None), "model", None), "layers", None)
        if layers:
            gw = getattr(getattr(layers[0], "mlp", None), "gate_proj", None)
            if gw is not None and hasattr(gw, "weight") and hasattr(gw.weight, "dtype"):
                return gw.weight.dtype
        return _resolve_startup_load_dtype(self.torch)

    def _iter_all_slot_entry_dicts(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for entries in (getattr(self, "permanent_static_layers", None) or {}).values():
            for s in (entries if isinstance(entries, list) else [entries]):
                if isinstance(s, dict):
                    out.append(s)
        for layer_map in (getattr(self, "cartridges", None) or {}).values():
            if not isinstance(layer_map, dict):
                continue
            for entries in layer_map.values():
                for s in (entries if isinstance(entries, list) else [entries]):
                    if isinstance(s, dict):
                        out.append(s)
        return out

    def _sync_cached_cartridge_tensors(self, dev: Any, dtype: Any) -> None:
        for s in self._iter_all_slot_entry_dicts():
            for k in ("w_gate", "w_up", "w_down"):
                v = s.get(k)
                if isinstance(v, self.torch.Tensor) and (v.device != dev or v.dtype != dtype or not v.is_contiguous()):
                    s[k] = v.detach().to(device=dev, dtype=dtype).contiguous()

    def _fallback_mps_to_cpu(self) -> None:
        cpu_dev = self.torch.device("cpu")
        preferred_dtype = self._infer_current_load_dtype()
        target_dtype = preferred_dtype
        if hasattr(self.model, "to"):
            try:
                self.model.to(cpu_dev, dtype=target_dtype)
            except (NotImplementedError, RuntimeError, TypeError):
                target_dtype = self.torch.float32
                self.model.to(cpu_dev, dtype=target_dtype)
        self.device = cpu_dev
        self.load_dtype = target_dtype
        self.active_bank = "Uninitialized"
        self._cached_ll_bitmasks = None
        self._sync_cached_cartridge_tensors(cpu_dev, target_dtype)
        slots, _ = self._ensure_kv_slot_table()
        for st in slots.values():
            had_kv_or_tokens = st.past_key_values is not None or bool(st.session_token_ids)
            st.past_key_values = None
            st.needs_kv_rebuild = bool(had_kv_or_tokens and st.session_token_ids)
            if st.last_logits is not None and hasattr(st.last_logits, "detach"):
                logit_dt = st.last_logits.dtype if getattr(st.last_logits, "dtype", None) in (target_dtype, self.torch.float32) else self.torch.float32
                try:
                    st.last_logits = st.last_logits.detach().to(cpu_dev, dtype=logit_dt)
                except (NotImplementedError, RuntimeError, TypeError):
                    st.last_logits = st.last_logits.detach().to(cpu_dev, dtype=self.torch.float32)
        if isinstance(prov := getattr(self, "runtime_provenance", None), dict):
            prov["device"] = str(cpu_dev)
            prov["dtype"] = str(target_dtype)
        self._release_accelerator_cache()

    def _copy_slot_entries(self, layer_idx: int, slot_entries: Any) -> None:
        mlp = self.model.model.layers[int(layer_idx)].mlp
        gw = mlp.gate_proj.weight
        dtype, dev = gw.dtype, gw.device
        for s in (slot_entries if isinstance(slot_entries, list) else [slot_entries]):
            lo, hi = int(s["slot_lo"]), int(s["slot_hi"])
            for k in ("w_gate", "w_up", "w_down"):
                v = s[k]
                if isinstance(v, self.torch.Tensor):
                    if v.device != dev or v.dtype != dtype or not v.is_contiguous():
                        s[k] = v.detach().to(device=dev, dtype=dtype).contiguous()
                else:
                    s[k] = self.torch.tensor(v, dtype=self.torch.float32, device="cpu").to(dtype=dtype).to(device=dev).contiguous()
            mlp.gate_proj.weight[lo:hi].copy_(s["w_gate"])
            mlp.up_proj.weight[lo:hi].copy_(s["w_up"])
            mlp.down_proj.weight[:, lo:hi].copy_(s["w_down"])

    active_bank_name = property(lambda self: self.active_bank, lambda self, v: setattr(self, "active_bank", v))

    def _apply_bank_weights(self, bank_key: str) -> None:
        lo, hi = self.base_intermediate_size, self.extended_intermediate_size
        with self.torch.no_grad():
            if hi > lo:
                layers = self.model.model.layers
                for l_idx in (self.modified_layers or range(len(layers))):
                    mlp = layers[int(l_idx)].mlp
                    if int(mlp.gate_proj.weight.shape[0]) >= hi:
                        mlp.gate_proj.weight[lo:hi].zero_(), mlp.up_proj.weight[lo:hi].zero_(), mlp.down_proj.weight[:, lo:hi].zero_()
            for l_str, entries in getattr(self, "permanent_static_layers", {}).items():
                self._copy_slot_entries(int(l_str), entries)
            if bank_key != "Base":
                for l_str, entries in self.cartridges.get(bank_key, {}).items():
                    self._copy_slot_entries(int(l_str), entries)

    def _mount_bank(self, bank: Any) -> None:
        bank_key = resolve_fallback_bank_key(bank, self.cartridges)
        if bank_key == self.active_bank:
            return
        try:
            self._apply_bank_weights(bank_key)
        except (NotImplementedError, RuntimeError):
            if getattr(self.device, "type", "cpu") != "mps":
                raise
            self._fallback_mps_to_cpu()
            self._apply_bank_weights(bank_key)
        self.active_bank = bank_key

    def capture_layers_during(self, layers: list[int], capture_residual: bool, fn_call: Any) -> tuple[Any, dict[str, dict[str, list[float]]]]:
        if (last_cap := getattr(self, "_last_captured_layers", None)) is not None:
            last_cap.clear()
        if not layers:
            return fn_call(), {}
        model_layers = getattr(getattr(self.model, "model", None), "layers", None)
        if not model_layers:
            return fn_call(), {}
        captured: dict[str, dict[str, list[float]]] = {}
        handles: list[Any] = []
        last_vec = lambda t: [float(v) for v in t.reshape(-1, t.shape[-1])[-1].detach().to("cpu", dtype=self.torch.float32).tolist()]

        def _make_hook(lid: int) -> Any:
            def _hook(_mod: Any, inp: Any, out: Any) -> None:
                x_out = out[0] if isinstance(out, tuple) else out
                captured[str(lid)] = {"pre_mlp": last_vec(x_out), **({"residual": last_vec(inp[0] if isinstance(inp, tuple) and inp else x_out)} if capture_residual else {})}

            return _hook

        try:
            for lid in (int(r) for r in layers if 0 <= int(r) < len(model_layers)):
                if (norm_mod := getattr(model_layers[lid], "post_attention_layernorm", None)) is not None and hasattr(norm_mod, "register_forward_hook"):
                    handles.append(norm_mod.register_forward_hook(_make_hook(lid)))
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
        limit = min(vocab_sz, tok_len) if (tok_len := len(tok) if tok is not None and hasattr(tok, "__len__") else vocab_sz) > 0 else vocab_sz
        k_eff = min(int(k), limit)
        if k_eff <= 0:
            return []
        vec = logits[:limit].detach()
        vec = vec.float() if getattr(vec.device, "type", "cpu") == "cuda" else vec.to("cpu", dtype=self.torch.float32)
        return [int(t) for t in self.torch.topk(vec, k_eff).indices.cpu().tolist()]

    def _forward_tokens(self, bank: Any, ids: list[int]) -> None:
        self._mount_bank(bank)
        slot = self._current_slot()
        step_ids = list(slot.session_token_ids) if (slot.needs_kv_rebuild and slot.past_key_values is None and slot.session_token_ids) else list(ids)
        with self.torch.no_grad():
            try:
                out = self.model(
                    input_ids=self.torch.tensor([step_ids], dtype=self.torch.long, device=self.device),
                    past_key_values=slot.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
            except (NotImplementedError, RuntimeError):
                if getattr(self.device, "type", "cpu") != "mps":
                    raise
                self._fallback_mps_to_cpu()
                self._mount_bank(bank)
                replay_ids = list(slot.session_token_ids) if slot.session_token_ids else list(ids)
                out = self.model(
                    input_ids=self.torch.tensor([replay_ids], dtype=self.torch.long, device=self.device),
                    past_key_values=None,
                    use_cache=True,
                    logits_to_keep=1,
                )
        slot.needs_kv_rebuild = False
        slot.past_key_values, slot.last_logits = out.past_key_values, out.logits[0, -1, :]

    def prefill(self, bank: Any, _pen: str = "HarnessPen", text: str = "", *, reset_kv: bool = False) -> list[int]:
        del _pen
        self.active_ll_matcher, self._active_grammar_span_key = None, None
        self._utf8_incremental_decoder().reset()
        self._mount_bank(bank)
        if bool(reset_kv):
            slot = self._current_slot()
            slot.past_key_values, slot.needs_kv_rebuild = None, False
            slot.session_token_ids.clear()
        ids = [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False)]
        if ids:
            self.session_token_ids.extend(ids)
            self._forward_tokens(bank, ids)
        return ids

    def _get_ll_bitmask_buffers(self, vocab_sz: int, dev: Any) -> tuple[Any, Any | None]:
        dev_type = getattr(dev, "type", "cpu")
        use_cuda = dev_type == "cuda" and bool(getattr(self.torch, "cuda", None) and self.torch.cuda.is_available())
        cache_key = (int(vocab_sz), str(dev) if use_cuda else "cpu")
        if (cached := getattr(self, "_cached_ll_bitmasks", None)) is not None and cached[:2] == cache_key:
            return cached[2], cached[3]
        cpu_mask = llguidance.torch.allocate_token_bitmask(1, int(vocab_sz))
        if use_cuda and hasattr(cpu_mask, "is_pinned") and not cpu_mask.is_pinned():
            try:
                cpu_mask = cpu_mask.pin_memory()
            except RuntimeError:
                pass
        gpu_mask = self.torch.empty_like(cpu_mask, device=dev) if use_cuda else None
        self._cached_ll_bitmasks = (*cache_key, cpu_mask, gpu_mask)
        return cpu_mask, gpu_mask

    def _apply_ll_bitmask(self, matcher: Any, logits: Any) -> Any:
        if llguidance is None:
            raise RuntimeError("llguidance is required when active_ll_matcher is mounted")
        ll_tok = self._ensure_ll_tokenizer()
        vocab_sz = int(getattr(ll_tok, "vocab_size", logits.shape[-1]))
        cpu_mask, gpu_mask = self._get_ll_bitmask_buffers(vocab_sz, logits.device)
        llguidance.torch.fill_next_token_bitmask(matcher, cpu_mask, 0)
        if gpu_mask is not None and getattr(logits.device, "type", "cpu") == "cuda":
            try:
                gpu_mask.copy_(cpu_mask, non_blocking=True)
                llguidance.torch.apply_token_bitmask_inplace(logits, gpu_mask)
                return logits
            except (NotImplementedError, RuntimeError):
                pass
        logits_cpu = logits.detach().to("cpu", dtype=self.torch.float32).clone()
        llguidance.torch.apply_token_bitmask_inplace(logits_cpu, cpu_mask)
        return logits_cpu

    def sample_token(
        self, bank: Any, _pen: str = "PayloadPen", phase: str = "PayloadBody", allowed_token_ids: list[int] | None = None,
        grammar_spec: dict[str, Any] | str | None = None, *, temperature: float | None = None, top_p: float | None = None,
    ) -> tuple[int, str]:
        del _pen
        if self.last_logits is None:
            raise RuntimeError("sample_token called before any prefill")
        bank_key = normalize_bank_key(bank)
        is_new_span = (cur_span_key := (bank_key, str(phase))) != getattr(self, "_active_grammar_span_key", None)
        self._active_grammar_span_key = cur_span_key
        if grammar_spec is not None and not _is_unconstrained_grammar_spec(grammar_spec):
            self.mount_grammar_cartridge(grammar_spec)
        elif str(phase) == "PayloadBody" and is_new_span and (mg := self.resolve_manifest_grammar(bank_key)) is not None:
            self.mount_grammar_cartridge(mg)
        elif grammar_spec is not None:
            self.mount_grammar_cartridge(grammar_spec)
        self._mount_bank(bank)
        logits = (
            self.last_logits.detach().float().clone()
            if getattr(self.last_logits.device, "type", "cpu") == "cuda"
            else self.last_logits.detach().to("cpu", dtype=self.torch.float32).clone()
        )
        if (matcher := getattr(self, "active_ll_matcher", None)) is not None:
            logits = self._apply_ll_bitmask(matcher, logits)
        elif allowed_token_ids is not None:
            if not (valid_tids := [int(t) for t in allowed_token_ids if 0 <= int(t) < int(logits.shape[-1])]):
                raise ValueError("Empty allowed token set after applying generation constraints")
            masked = logits.clone().fill_(float("-inf"))
            for t in valid_tids:
                masked[t] = logits[t]
            logits = masked

        if (temp := float(temperature) if temperature is not None else 0.0) > 0.0:
            scaled = logits.float() / temp
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = self.torch.sort(scaled, descending=True)
                drop = self.torch.cumsum(self.torch.softmax(sorted_logits, dim=-1), dim=-1) > float(top_p)
                drop[..., 1:], drop[..., 0] = drop[..., :-1].clone(), False
                scaled = scaled.clone()
                scaled[sorted_idx[drop]] = float("-inf")
            next_tid = int(self.torch.multinomial(self.torch.softmax(scaled, dim=-1), num_samples=1).item())
        else:
            next_tid = int(self.torch.argmax(logits).item())

        if matcher is not None:
            if not matcher.consume_token(next_tid):
                err, self.active_ll_matcher = matcher.get_error(), None
                self._utf8_incremental_decoder().reset()
                raise RuntimeError(f"llguidance matcher rejected token {next_tid} ({self._decode_token_ids([next_tid])!r}): {err}")
            if matcher.is_stopped():
                self.active_ll_matcher = None
        piece = self._decode_incremental_utf8_step(next_tid)
        self._last_step_token_ids = [next_tid]
        return next_tid, piece

    def consume_token(self, bank: Any, token_id: int) -> None:
        tid = int(token_id)
        self._mount_bank(bank)
        self.session_token_ids.append(tid)
        self._forward_tokens(bank, [tid])


QwenStdioWorker = LiveQwen35Engine


def _attach_capture_fields(resp: dict[str, Any], captured: dict[str, dict[str, list[float]]], legacy_single: int | None) -> None:
    if captured:
        resp["captured_layers"] = captured
    if legacy_single is not None and str(legacy_single) in captured:
        resp["captured_pre_mlp"] = captured[str(legacy_single)]["pre_mlp"]


def handle_worker_request(engine: LiveQwen35Engine, req: dict[str, Any]) -> dict[str, Any]:
    op, top_k = req.get("op"), int(req.get("top_k_competitors", 2))
    slot_id = _normalize_kv_slot_id(req.get("kv_slot"))
    top_fn = getattr(engine, "top_competitor_token_ids", lambda _k: [])
    if op == "runtime_metadata":
        return {"status": "runtime_metadata", "provenance": engine.runtime_provenance, "available_banks": sorted(b for b in getattr(engine, "cartridges", {}).keys() if b != "Base")}
    if op == "drop_kv_slot":
        drop_fn = getattr(engine, "drop_kv_slot", None)
        existed = bool(drop_fn(slot_id)) if callable(drop_fn) else False
        return {"status": "kv_slot_dropped", "kv_slot": slot_id, "existed": existed}
    if op in ("reset_session", "reset_task_state", "begin_task", "prefill", "sample_token", "consume_token"):
        select_fn = getattr(engine, "select_kv_slot", None)
        if callable(select_fn):
            select_fn(slot_id)
    if op in ("reset_session", "reset_task_state", "begin_task"):
        (engine.reset_session if op == "reset_session" else engine.reset_task_execution_state)()
        return {"status": "prefilled", "token_ids": []}
    if op == "prefill":
        layers, legacy_single, cap_res = _resolve_capture_layers(req)
        tids, captured = engine.capture_layers_during(
            layers, cap_res, lambda: engine.prefill(req.get("bank", "Base"), req.get("pen", "HarnessPen"), req.get("text", ""), reset_kv=bool(req.get("reset_kv", False)))
        )
        if req.get("grammar_spec") is not None:
            engine.mount_grammar_cartridge(req.get("grammar_spec"))
        resp: dict[str, Any] = {"status": "prefilled", "token_ids": tids, **({"top_token_ids": t} if (t := top_fn(top_k)) else {})}
        _attach_capture_fields(resp, captured, legacy_single)
        return resp
    if op == "sample_token":
        layers, legacy_single, cap_res = _resolve_capture_layers(req)
        top_ids = top_fn(top_k)
        tid, piece = engine.sample_token(
            req.get("bank", "Base"), req.get("pen", "PayloadPen"), req.get("phase", "PayloadBody"),
            req.get("allowed_token_ids"), req.get("grammar_spec"), temperature=req.get("temperature"), top_p=req.get("top_p"),
        )
        resp = {
            "status": "sampled_token", "token_id": int(tid), "token_piece": str(piece),
            "token_ids": list(getattr(engine, "_last_step_token_ids", [int(tid)])), **({"top_token_ids": top_ids} if top_ids else {}),
        }
        if layers:
            cached = getattr(engine, "_last_captured_layers", {})
            sampled_cap = {
                str(l): {"pre_mlp": cached[str(l)]["pre_mlp"], **({"residual": cached[str(l)]["residual"]} if cap_res and "residual" in cached[str(l)] else {})}
                for l in layers if str(l) in cached
            }
            _attach_capture_fields(resp, sampled_cap, legacy_single)
        return resp
    if op == "consume_token":
        cid = int(req["token_id"])
        layers, legacy_single, cap_res = _resolve_capture_layers(req)
        _, captured = engine.capture_layers_during(layers, cap_res, lambda: engine.consume_token(req.get("bank", "Base"), cid))
        resp = {"status": "consumed_token", "token_ids": [cid], **({"top_token_ids": t} if (t := top_fn(top_k)) else {})}
        _attach_capture_fields(resp, captured, legacy_single)
        return resp
    return {"status": "unknown_op", "op": "" if op is None else str(op)}


def run_self_test() -> dict[str, Any]:
    """Deterministic dumb-tensor engine self-test (`widen`, `mount_bank`, `ModePlan -> Base`, UTF-8, `capture_layers`, `top_token_ids`, `llguidance`)."""
    import torch
    from transformers import AutoTokenizer

    assert llguidance is not None, "llguidance must be installed in the worker environment"
    tokenizer_source, logits_vocab = "Qwen/Qwen3.5-0.8B-Base", 248320
    try:
        tok: Any = AutoTokenizer.from_pretrained(LiveQwen35Engine._resolve_model_path("Qwen/Qwen3.5-0.8B-Base"), local_files_only=True)
        ll_tok = llguidance.hf.from_tokenizer(tok)
    except Exception:
        tokenizer_source, logits_vocab = "byte_fallback", 256
        tok = type("ByteTok", (), {
            "eos_token_id": 0, "bos_token_id": None, "special_token_ids": [0], "tokens": [b"<eos>"] + [bytes([i]) for i in range(1, 256)],
            "__len__": lambda _s: 256, "__call__": lambda _s, s: [int(b) for b in s.encode("utf-8")],
            "encode": lambda _s, t, add_special_tokens=False: [int(b) for b in t.encode("utf-8")],
            "decode": lambda _s, tids, skip_special_tokens=False: bytes(int(t) for t in tids if 0 < int(t) < 256).decode("utf-8", errors="replace"),
        })()
        ll_tok = llguidance.LLTokenizer(llguidance.TokenizerWrapper(tok))

    def _mk_layer() -> Any:
        mlp = type("Mlp", (), {k: torch.nn.Linear(8, 8, bias=False) for k in ("gate_proj", "up_proj", "down_proj")})()
        for p in (mlp.gate_proj, mlp.up_proj, mlp.down_proj): p.weight.data.zero_()
        norm = torch.nn.Module()
        norm.forward = lambda x: x * 2.0  # type: ignore[method-assign]
        return type("Layer", (), {"mlp": mlp, "post_attention_layernorm": norm})()

    class RecordingModel:
        def __init__(self, ref: LiveQwen35Engine) -> None:
            self.ref, self.calls, self.model = ref, [], type("Inner", (), {"layers": [_mk_layer() for _ in range(4)]})()

        def __call__(self, input_ids: Any, past_key_values: Any = None, use_cache: bool = True, logits_to_keep: int = 1) -> Any:
            flat = [int(x) for x in input_ids[0].tolist()]
            for idx, lyr in enumerate(self.model.layers):
                lyr.post_attention_layernorm(torch.full((1, max(1, len(flat)), 8), float(idx + 1), dtype=torch.float32))
            self.calls.append({"input_ids": flat, "bank": self.ref.active_bank_name})
            logits = torch.full((1, 1, logits_vocab), -10.0, dtype=torch.float32)
            logits[0, 0, 11], logits[0, 0, 22] = 5.0, 3.0
            return type("Out", (), {"past_key_values": {"ids": flat} if use_cache else None, "logits": logits})()

    w = QwenStdioWorker.__new__(QwenStdioWorker)
    w.__dict__.update({
        "torch": torch, "device": torch.device("cpu"), "tokenizer": tok, "ll_tokenizer": ll_tok,
        "base_intermediate_size": 8, "d_model": 8, "reserved_slots": 0, "extended_intermediate_size": 8,
        "modified_layers": set(), "cartridges": {}, "permanent_static_layers": {}, "manifest_mode_grammars": {},
        "active_bank": "Uninitialized", "_kv_slots": {"default": _KvSlotState()}, "_active_kv_slot_id": "default",
        "runtime_provenance": {"requested_model": tokenizer_source, "cartridge_mounted": True},
    })
    w.model = RecordingModel(w)
    slot = {"slot_lo": 8, "slot_hi": 9, "w_gate": [[1.0] * 8], "w_up": [[1.0] * 8], "w_down": [[2.5] for _ in range(8)]}
    perm = {"slot_lo": 10, "slot_hi": 11, "w_gate": [[1.0] * 8], "w_up": [[1.0] * 8], "w_down": [[4.25] for _ in range(8)]}
    w._load_and_widen_cartridge_bundle({
        "model_id": "Qwen/Qwen3.5-0.8B-Base", "base_intermediate_size": 8, "widened_slots": 4,
        "banks": {"OrientTrunk": {"1": [slot]}, "ModePayload:Read": {"0": [slot]}},
        "permanent_static": {"1": [perm]}, "mode_grammars": {"Read": {"LarkGrammar": 'start: "SELECT 1;\\n</sql>"'}},
    })
    w._mount_bank("OrientTrunk")
    assert (float(w.model.model.layers[1].mlp.down_proj.weight[0, 10].item()), float(w.model.model.layers[1].mlp.down_proj.weight[0, 8].item())) == (4.25, 2.5)
    w._mount_bank("ModePlan:Read")
    assert w.active_bank == "Base" and float(w.model.model.layers[0].mlp.down_proj.weight[0, 8].item()) == 0.0

    pre = handle_worker_request(w, {"op": "prefill", "bank": "ModePayload:Read", "text": "</think>\n<sql>\n", "reset_kv": True, "capture_layers": [1, 3], "capture_residual": True})
    assert pre["top_token_ids"] == [11, 22] and pre["captured_layers"]["3"] == {"pre_mlp": [8.0] * 8, "residual": [4.0] * 8}

    sql_target, decoy_tid, pieces = "SELECT 1;\n</sql>", int(tok.encode("UPDATE", add_special_tokens=False)[0]), []
    for idx, tid in enumerate(int(t) for t in tok.encode(sql_target, add_special_tokens=False)):
        w.last_logits = torch.full((logits_vocab,), -10.0, dtype=torch.float32)
        if idx == 0:
            w.last_logits[decoy_tid] = 95.0
            if logits_vocab > 248077: w.last_logits[248100] = 999.0
        w.last_logits[tid] = 25.0
        samp = handle_worker_request(w, {"op": "sample_token", "bank": "ModePayload:Read", "phase": "PayloadBody"})
        assert samp["token_id"] == tid and (idx > 0 or samp["top_token_ids"][0] == decoy_tid)
        pieces.append(samp["token_piece"])
        cons = handle_worker_request(w, {"op": "consume_token", "bank": "Base" if "".join(pieces).endswith("\n</sql>") else "ModePayload:Read", "token_id": tid, "capture_layers": [2]})
        assert cons["captured_layers"]["2"] == {"pre_mlp": [6.0] * 8}
    assert "".join(pieces) == sql_target and w.active_ll_matcher is None and w.model.calls[-1]["bank"] == "Base"

    saved_tok, saved_ll = w.tokenizer, w.ll_tokenizer
    try:
        w.tokenizer, w.ll_tokenizer = type("PfxTok", (), {"_map": {1: b"SELECT", 2: b" '\xf0", 3: b"\x9f\xa6", 4: b"\x91';"}})(), None
        w.reset_session()
        assert [w._decode_incremental_utf8_step(t) for t in (1, 2, 3, 4)] == ["SELECT", " '", "", "🦑';"]
    finally:
        w.tokenizer, w.ll_tokenizer = saved_tok, saved_ll
    w.reset_session()
    assert w.past_key_values is None and w.active_bank == "Base"
    summary = {"status": "OK", "tokenizer_source": tokenizer_source, "sql_payload": "".join(pieces)}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Portia Qwen3.5 dumb-tensor PyTorch + llguidance stdio worker")
    p.add_argument("--model-path", "--model", dest="model_path", default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--cartridge-json", "--cartridge", dest="cartridge_json", default=None)
    p.add_argument("--model-family", default=None)
    p.add_argument("--allow-cartridge-model-mismatch", action="store_true")
    p.add_argument("--self-test", action="store_true", help="Run deterministic dumb-tensor worker self-test.")
    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    engine = LiveQwen35Engine(args.model_path, args.cartridge_json, model_family=args.model_family, allow_cartridge_model_mismatch=args.allow_cartridge_model_mismatch)
    for raw_line in sys.stdin:
        if not (line := raw_line.strip()): continue
        try: resp = handle_worker_request(engine, json.loads(line))
        except Exception as exc: resp = {"status": "error", "message": str(exc)}  # noqa: BLE001
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
