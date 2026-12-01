"""Measured worker hello and compatibility witnesses."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import checkpoint as _pkg


def _synthesize_in_memory_config_sha256(cfg: Any, text_cfg: Any, fallback_meta: dict[str, Any]) -> str:
    """Compute a deterministic 64-hex SHA-256 when `model` was constructed in-memory without a disk `config.json`."""
    payload: Any = None
    for candidate in (cfg, text_cfg):
        if candidate is None:
            continue
        to_dict = getattr(candidate, "to_dict", None)
        if callable(to_dict):
            try:
                payload = to_dict()
                break
            except Exception:
                pass
    if not isinstance(payload, dict):
        payload = fallback_meta
    canonical = _pkg.json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return _pkg.hashlib.sha256(b"portia-in-memory-config-v1\0" + canonical).hexdigest()


def _synthesize_in_memory_tokenizer_sha256(
    tokenizer: Any,
    *,
    vocab_size: int,
    eos_ids: list[int],
    canonical_family: str,
) -> str:
    """Compute a deterministic 64-hex SHA-256 when `tokenizer` has no on-disk `tokenizer.json`."""
    hasher = _pkg.hashlib.sha256()
    hasher.update(b"portia-in-memory-tokenizer-v1\0")
    backend_tok = getattr(tokenizer, "backend_tokenizer", None) if tokenizer is not None else None
    to_str = getattr(backend_tok, "to_str", None) if backend_tok is not None else None
    if callable(to_str):
        try:
            raw_json = to_str()
            if isinstance(raw_json, str) and raw_json:
                hasher.update(b"backend_tokenizer.json\0")
                hasher.update(raw_json.encode("utf-8"))
                hasher.update(b"\0")
                return hasher.hexdigest()
        except Exception:
            pass
    meta = {
        "tokenizer_class": type(tokenizer).__qualname__ if tokenizer is not None else "None",
        "name_or_path": str(getattr(tokenizer, "name_or_path", "") or "") if tokenizer is not None else "",
        "vocab_size": int(vocab_size),
        "eos_token_ids": [int(x) for x in eos_ids],
        "canonical_model_family": canonical_family,
    }
    hasher.update(_pkg.json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return hasher.hexdigest()


def compute_measured_worker_hello(
    *,
    model: Any,
    tokenizer: Any = None,
    resolved_model_path: str | Path | None = None,
    requested_model: str = "",
    explicit_model_family: str | None = None,
    cartridge_model_family: str | None = None,
    load_dtype: Any = None,
    base_intermediate_size_override: int | None = None,
    extended_intermediate_size_override: int | None = None,
    mounted_banks_sha256: str | None = None,
    verified_release=None,
    capabilities: list[str] | tuple[str, ...] | set[str] | None = None,
    allow_mismatch: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build `(measured_hello, compatibility_key_or_none)` strictly matching Rust `MeasuredWorkerHello` (`R2-19`)."""
    import torch

    if model is None:
        raise ValueError("compute_measured_worker_hello requires a loaded non-null model")

    lm = _pkg.unwrap_text_backbone(model)
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", None) or cfg
    layers = list(getattr(lm, "layers", None) or ())
    num_layers = len(layers) if layers else int(getattr(text_cfg, "num_hidden_layers", 0) or 0)

    cfg_inter = int(
        getattr(text_cfg, "intermediate_size", 0)
        or getattr(text_cfg, "moe_intermediate_size", 0)
        or 0
    )
    first_mlp = getattr(layers[0], "mlp", None) if layers else None
    gate_w = getattr(getattr(first_mlp, "gate_proj", None), "weight", None)
    if gate_w is not None and hasattr(gate_w, "shape") and len(gate_w.shape) == 2:
        ext_inter = int(gate_w.shape[0])
        hidden_size = int(gate_w.shape[1])
    else:
        hidden_size = int(getattr(text_cfg, "hidden_size", 0) or 0)
        ext_inter = cfg_inter
    base_inter = (
        int(base_intermediate_size_override)
        if base_intermediate_size_override is not None
        else (cfg_inter or ext_inter)
    )
    if extended_intermediate_size_override is not None:
        ext_inter = int(extended_intermediate_size_override)

    model_type = str(
        getattr(text_cfg, "model_type", None)
        or getattr(cfg, "model_type", None)
        or type(model).__name__
    )
    mt_low = model_type.strip().lower()

    norm_mod = (
        getattr(lm, "norm", None)
        or (getattr(layers[0], "post_attention_layernorm", None) if layers else None)
        or getattr(model, "norm", None)
    )
    norm_cls = type(norm_mod).__name__ if norm_mod is not None else ""
    if "Qwen3_5" in norm_cls or mt_low in ("qwen3_5", "qwen3_5_text"):
        rmsnorm_conv = _pkg.RmsNormWeightConvention.ONE_PLUS_OFFSET.value
    else:
        rmsnorm_conv = _pkg.RmsNormWeightConvention.DIRECT_WEIGHT.value

    rms_eps = float(
        getattr(norm_mod, "eps", None)
        or getattr(norm_mod, "variance_epsilon", None)
        or getattr(text_cfg, "rms_norm_eps", None)
        or 1e-6
    )

    first_gqa_attn = None
    for lyr in layers:
        if not hasattr(lyr, "linear_attn") and first_gqa_attn is None and hasattr(lyr, "self_attn"):
            first_gqa_attn = lyr.self_attn

    num_q_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", 0) or num_q_heads)
    head_dim = int(getattr(text_cfg, "head_dim", 0) or (hidden_size // num_q_heads if num_q_heads > 0 else 0))

    wq = getattr(getattr(first_gqa_attn, "q_proj", None), "weight", None) if first_gqa_attn is not None else None
    if isinstance(wq, torch.Tensor) and wq.ndim == 2:
        q_rows = int(wq.shape[0])
        q_norm_w = getattr(getattr(first_gqa_attn, "q_norm", None), "weight", None)
        if head_dim <= 0 and isinstance(q_norm_w, torch.Tensor):
            head_dim = int(q_norm_w.shape[0])
        wk = getattr(getattr(first_gqa_attn, "k_proj", None), "weight", None)
        if num_kv_heads <= 0 and isinstance(wk, torch.Tensor) and head_dim > 0:
            num_kv_heads = int(wk.shape[0] // head_dim)
        if num_q_heads > 0 and head_dim > 0 and q_rows == 2 * num_q_heads * head_dim:
            query_layout = _pkg.QueryLayout.INTERLEAVED_OUTPUT_GATE.value
        else:
            query_layout = _pkg.QueryLayout.PLAIN.value
            if num_q_heads <= 0 and head_dim > 0:
                num_q_heads = q_rows // head_dim
    else:
        query_layout = (
            _pkg.QueryLayout.INTERLEAVED_OUTPUT_GATE.value
            if mt_low in ("qwen3_5", "qwen3_5_text")
            else _pkg.QueryLayout.PLAIN.value
        )
        if cfg is None and hidden_size > 0 and num_q_heads <= 0:
            num_q_heads = 1
            num_kv_heads = 1
            head_dim = hidden_size

    embed_mod = getattr(lm, "embed_tokens", None) or getattr(model, "embed_tokens", None)
    lm_head_mod = (
        getattr(model, "lm_head", None)
        or getattr(getattr(model, "language_model", None), "lm_head", None)
        or getattr(lm, "lm_head", None)
    )
    embed_w = getattr(embed_mod, "weight", None)
    head_w = getattr(lm_head_mod, "weight", None)
    declared_tie = getattr(text_cfg, "tie_word_embeddings", None)
    if declared_tie is None:
        declared_tie = getattr(cfg, "tie_word_embeddings", None)

    if isinstance(embed_w, torch.Tensor) and isinstance(head_w, torch.Tensor):
        physical_tied = (
            embed_w.data_ptr() == head_w.data_ptr()
            or (embed_w.shape == head_w.shape and bool(torch.equal(embed_w.detach(), head_w.detach())))
        )
        if declared_tie is True and not physical_tied and not allow_mismatch:
            raise RuntimeError(
                "Checkpoint config declares tie_word_embeddings=true, but loaded lm_head.weight differs from embed_tokens.weight"
            )
        tie_word_embeddings = bool(declared_tie) if declared_tie is not None else physical_tied
    else:
        if declared_tie is False and head_w is None and embed_w is not None and not allow_mismatch:
            raise RuntimeError("Checkpoint config declares tie_word_embeddings=false, but lm_head.weight is missing")
        tie_word_embeddings = bool(declared_tie) if declared_tie is not None else False
    vocab_size = int(
        head_w.shape[0]
        if isinstance(head_w, torch.Tensor)
        else (
            embed_w.shape[0]
            if isinstance(embed_w, torch.Tensor)
            else (
                getattr(text_cfg, "vocab_size", 0)
                or (len(tokenizer) if tokenizer is not None and hasattr(tokenizer, "__len__") else 0)
            )
        )
    )

    if (
        not (rms_eps > 0.0 and rms_eps != float("inf"))
        or hidden_size <= 0
        or base_inter <= 0
        or num_layers <= 0
        or num_q_heads <= 0
        or num_kv_heads <= 0
        or head_dim <= 0
        or vocab_size <= 0
        or (num_q_heads % num_kv_heads) != 0
    ):
        raise ValueError(
            f"Invalid measured_hello geometry: d={hidden_size}, ff={base_inter}, L={num_layers}, "
            f"hq={num_q_heads}, hkv={num_kv_heads}, hd={head_dim}, V={vocab_size}, eps={rms_eps}"
        )

    cfg_name = str(getattr(cfg, "_name_or_path", "") or getattr(text_cfg, "_name_or_path", "") or "")
    tok_name = str(getattr(tokenizer, "name_or_path", "") or "") if tokenizer is not None else ""

    sdir: Path | None = None
    for raw_cand in (resolved_model_path, cfg_name, requested_model):
        if raw_cand is None or not str(raw_cand).strip():
            continue
        cs = str(raw_cand).strip()
        cand = _pkg.Path(cs).expanduser()
        if cand.is_dir() and (cand / "config.json").is_file():
            sdir = cand.resolve()
            break
        if cand.is_file() and (cand.parent / "config.json").is_file():
            sdir = cand.parent.resolve()
            break
        cached_snap = _pkg.try_resolve_cached_snapshot_dir(cs)
        if cached_snap is not None:
            sdir = cached_snap
            break

    tok_dir: Path | None = sdir
    if (tok_dir is None or not _pkg.compute_framed_tokenizer_sha256(tok_dir)) and tok_name:
        t_cand = _pkg.Path(tok_name).expanduser()
        if t_cand.is_dir() and _pkg.compute_framed_tokenizer_sha256(t_cand):
            tok_dir = t_cand.resolve()
        else:
            cached_tok = _pkg.try_resolve_cached_snapshot_dir(tok_name)
            if cached_tok is not None and _pkg.compute_framed_tokenizer_sha256(cached_tok):
                tok_dir = cached_tok

    disk_config_sha = _pkg.compute_config_json_sha256(sdir)
    disk_tok_sha = _pkg.compute_framed_tokenizer_sha256(tok_dir)
    try:
        ckpt_compat_sha = _pkg.compute_rust_parity_checkpoint_config_sha256(sdir)
    except Exception:
        ckpt_compat_sha = ""

    eos_ids = _pkg._extract_eos_ids(cfg, text_cfg, tokenizer)
    measured_family = _pkg._infer_measured_canonical_family(
        model_type=model_type,
        num_layers=num_layers,
        hidden_size=hidden_size,
        base_intermediate_size=base_inter,
        num_q_heads=num_q_heads,
        eos_ids=eos_ids,
        cfg_name_or_path=cfg_name,
        resolved_dir=sdir,
    )

    explicit_hint = _pkg._parse_requested_family_hint(explicit_model_family)
    req_hint = _pkg._parse_requested_family_hint(requested_model)
    cart_hint = _pkg._parse_requested_family_hint(cartridge_model_family)

    # R2-19: Never echo a requested family when measured model_type / geometry disagrees!
    if measured_family is not None:
        for src_label, hint in (
            ("--model-family", explicit_hint),
            ("--model-path", req_hint),
            ("cartridge", cart_hint),
        ):
            if hint is not None and hint != measured_family and not allow_mismatch:
                raise ValueError(
                    f"ModelFamilyConflict ({src_label}): declared {hint!r} contradicts measured loaded model {measured_family!r}"
                )
        canonical_family = measured_family
    else:
        # Non-catalog / synthetic test model: still reject explicit Qwen3 <-> Qwen3.5 or Inkling architecture mismatches!
        for src_label, hint in (("--model-family", explicit_hint), ("--model-path", req_hint), ("cartridge", cart_hint)):
            if hint is not None and not allow_mismatch:
                if hint.startswith("Qwen/Qwen3-") and mt_low in ("qwen3_5", "qwen3_5_text", "inkling2", "inkling2_loop", "inkling2_loop_text"):
                    raise ValueError(f"ModelFamilyConflict ({src_label}): {hint!r} vs loaded model_type={model_type!r}")
                if hint.startswith("Qwen/Qwen3.5-") and mt_low in ("qwen3", "inkling2", "inkling2_loop", "inkling2_loop_text"):
                    raise ValueError(f"ModelFamilyConflict ({src_label}): {hint!r} vs loaded model_type={model_type!r}")
                if hint == "thinkingmachines/Inkling-2-Mini" and mt_low in ("qwen3", "qwen3_5", "qwen3_5_text"):
                    raise ValueError(f"ModelFamilyConflict ({src_label}): {hint!r} vs loaded model_type={model_type!r}")
        sdir_hint = None
        if sdir is not None:
            try:
                sdir_hint = _pkg._parse_requested_family_hint(str(sdir))
            except ValueError:
                sdir_hint = None
        canonical_family = (
            explicit_hint
            or cart_hint
            or req_hint
            or sdir_hint
            or f"custom/{mt_low or 'unknown'}"
        )

    if load_dtype == torch.float16:
        dtype_str = "float16"
    elif load_dtype == torch.float32:
        dtype_str = "float32"
    else:
        dtype_str = "bfloat16"

    config_sha = (
        disk_config_sha
        if len(disk_config_sha) == 64
        else _pkg._synthesize_in_memory_config_sha256(
            cfg,
            text_cfg,
            {
                "canonical_model_family": canonical_family,
                "model_type": model_type,
                "hidden_size": hidden_size,
                "intermediate_size": base_inter,
                "extended_intermediate_size": ext_inter,
                "num_hidden_layers": num_layers,
                "num_attention_heads": num_q_heads,
                "num_key_value_heads": num_kv_heads,
                "head_dim": head_dim,
                "vocab_size": vocab_size,
                "rms_norm_eps": rms_eps,
                "rmsnorm_convention": rmsnorm_conv,
                "query_layout": query_layout,
                "tie_word_embeddings": tie_word_embeddings,
            },
        )
    )
    tok_sha = (
        disk_tok_sha
        if len(disk_tok_sha) == 64
        else _pkg._synthesize_in_memory_tokenizer_sha256(
            tokenizer,
            vocab_size=vocab_size,
            eos_ids=eos_ids,
            canonical_family=canonical_family,
        )
    )

    measured_hello: dict[str, Any] = {
        "canonical_model_family": canonical_family,
        "config_sha256": config_sha,
        "tokenizer_sha256": tok_sha,
        "compute_dtype": dtype_str,
        "rmsnorm_convention": rmsnorm_conv,
        "rms_norm_eps": rms_eps,
        "query_layout": query_layout,
        "tie_word_embeddings": tie_word_embeddings,
        "hidden_size": hidden_size,
        "intermediate_size": base_inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
    }
    from .verified_banks import recurrent_host
    resident = recurrent_host(sdir, cfg)
    if resident is not None:
        measured_hello["resident_pin_sha256"] = resident["pin_executable_sha256"]
    if verified_release is not None:
        if mounted_banks_sha256 != verified_release.replay_sha256:
            raise ValueError("Measured bank mount differs from the verified release")
        if verified_release.recurrent_shutter_sha256 is not None:
            if resident is None:
                raise ValueError("Measured shutter requires its installed resident register")
            measured_hello["recurrent_shutter_sha256"] = verified_release.recurrent_shutter_sha256
    if isinstance(mounted_banks_sha256, str) and len(mounted_banks_sha256) == 64:
        measured_hello["mounted_banks_sha256"] = mounted_banks_sha256.lower()
    generation_stops = _pkg._extract_eos_ids(cfg, text_cfg, tokenizer, generation=getattr(model, "generation_config", None))
    if generation_stops:
        measured_hello["eos_token_ids"] = generation_stops
    if capabilities:
        caps_sorted = sorted({str(c).strip() for c in capabilities if str(c).strip()})
        if caps_sorted:
            measured_hello["capabilities"] = caps_sorted

    compat_key: dict[str, Any] | None = None
    if len(ckpt_compat_sha) == 64 and len(disk_tok_sha) == 64 and "/" in canonical_family:
        compat_key = {
            "canonical_model_family": canonical_family,
            "checkpoint_config_sha256": ckpt_compat_sha,
            "tokenizer_sha256": disk_tok_sha,
            "compute_dtype": dtype_str,
        }
    return measured_hello, compat_key
