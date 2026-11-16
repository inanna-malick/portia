"""Checkpoint loading, VLM/CausalLM dispatch, verified Layer-`L*` activation caching, GQA layer
spec extraction, Rust `portia-cli compile-garak` bridge, and atomic `MountedCartridgeSession`
mounting.
"""
from __future__ import annotations

import contextlib
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn as nn
from transformers import AutoConfig

from .boundary_specs import (  # noqa: F401
    CIRCUIT_MODES,
    CIRCUIT_TOPOLOGIES,
    CapturedLayerStateBundle,
    GarakCompileRecipeRequest,
    GqaPointerLayerSpec,
    MlpProjTriple,
    MlpVariantView,
    MountedCartridgeSession,
    PrecomputedReadoutSpec,
)
from .epistemic_readout import (  # noqa: F401
    DEFAULT_MULTILINGUAL_CONTRAST_GROUPS,
    GARAK_CONTRAST_TOKEN_IDS,
    MULTILINGUAL_EPISTEMIC_SYSTEM_FRAMES,
    _infer_prompt_calib_lang,
    _last_hidden_state,
    _upstream_lang_nuisance_from_states,
    balanced_multilingual_contrast,
    calibrate_chordal_angle,
    capture_language_centroids,
    compute_latent_epistemic_readout,
    compute_multilingual_contrast_readout,
    extract_compact_garak_readout_spec,
    extract_gqa_pointer_layer_spec,
    format_qwen_chat,
    format_qwen_chat_with_system,
    get_layers_and_head,
    lang_identity_basis,
    orthonormal_basis,
    pre_mlp_activation_hook,
    pre_mlp_norm_module,
    project_out,
    project_out_downstream_anti_echo,
    resolve_epistemic_layer_idx,
    resolve_upstream_pointer_gqa_layers,
    score_calibration_twins,
)
from .eval_lib import (
    build_disjoint_raw_prose_chunks,
    compute_checkpoint_compatibility_fingerprint,
    digest,
)
from .inline_spans import SelfLoopKeySpanError, locate_inline_key_token_span


def default_state_cache_dir() -> Path:
    cache_dir = Path(tempfile.gettempdir()) / "portia_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


_VLM_ARCH_MARKERS = ("ForConditionalGeneration", "ForImageTextToText", "ForVision2Seq")
_VLM_MODEL_TYPES = frozenset({"qwen3_5", "qwen3_5_vl", "qwen3_vl", "qwen2_5_vl", "qwen2_vl"})
_TIED_LM_HEAD_KEYS = ("lm_head.weight", "model.language_model.lm_head.weight")
_FATAL_KEY_FRAGMENTS = ("layers.", "mlp.", "embed_tokens", "lm_head", "visual.")


def is_vlm_checkpoint(config: Any) -> bool:
    archs = tuple(getattr(config, "architectures", None) or ())
    if any(marker in str(arch) for arch in archs for marker in _VLM_ARCH_MARKERS):
        return True
    if str(getattr(config, "model_type", "")).strip().lower() in _VLM_MODEL_TYPES:
        return True
    return hasattr(config, "text_config") and hasattr(config, "vision_config")


def verify_checkpoint_load_complete(
    loading_info: dict[str, Any], config: Any, *, source: str, loader_name: str
) -> dict[str, Any]:
    missing = sorted(str(k) for k in (loading_info.get("missing_keys") or ()))
    unexpected = sorted(str(k) for k in (loading_info.get("unexpected_keys") or ()))
    tied = bool(getattr(config, "tie_word_embeddings", False) or getattr(getattr(config, "text_config", None), "tie_word_embeddings", False))
    tied_ignored = [k for k in missing if tied and k in _TIED_LM_HEAD_KEYS]
    fatal = [k for k in missing if k not in tied_ignored and any(frag in k for frag in _FATAL_KEY_FRAGMENTS)]
    fatal += [k for k in unexpected if any(frag in k for frag in _FATAL_KEY_FRAGMENTS)]
    if fatal:
        raise RuntimeError(
            f"{loader_name} did not load {source!r}: {len(missing)} missing / {len(unexpected)} unexpected tensors, "
            f"e.g. {fatal[:4]} — refusing to measure a partially (or zero-)initialised network"
        )
    return {
        "loader": loader_name, "config_class": type(config).__name__, "source": str(source),
        "missing_keys": len(missing), "unexpected_keys": len(unexpected), "tied_lm_head_ignored": tied_ignored,
        "non_weight_missing_keys": [k for k in missing if k not in tied_ignored], "verified_full_checkpoint_load": True,
    }


def load_qwen_causal_or_vlm_model(
    model_id_or_dir: str | Path, *, dtype: torch.dtype | None = None, device: str = "cpu",
    local_files_only: bool | None = None, device_map: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    import transformers

    target = str(model_id_or_dir)
    config = AutoConfig.from_pretrained(target, local_files_only=local_files_only)
    if is_vlm_checkpoint(config):
        loader, loader_name = transformers.AutoModelForImageTextToText, "AutoModelForImageTextToText"
    else:
        loader, loader_name = transformers.AutoModelForCausalLM, "AutoModelForCausalLM"
    kwargs: dict[str, Any] = {"config": config, "local_files_only": local_files_only, "low_cpu_mem_usage": True, "output_loading_info": True}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if device_map is not None:
        kwargs["device_map"] = device_map
    model, loading_info = loader.from_pretrained(target, **kwargs)
    receipt = verify_checkpoint_load_complete(loading_info, config, source=target, loader_name=loader_name)
    receipt["model_class_loaded"] = type(model).__name__
    if device_map is None:
        model = model.to(device)
    return model.eval(), receipt


def _hf_hub_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for raw in (
        os.environ.get("HF_HUB_CACHE"),
        os.environ.get("HUGGINGFACE_HUB_CACHE"),
        str(Path(os.environ["HF_HOME"]) / "hub") if os.environ.get("HF_HOME") else None,
        str(Path.home() / ".cache" / "huggingface" / "hub"),
    ):
        if raw and (p := Path(raw).expanduser()) not in roots:
            roots.append(p)
    return roots


def try_resolve_cached_snapshot_dir(model_id_or_dir: str | Path) -> Path | None:
    cand = Path(str(model_id_or_dir))
    if cand.is_dir() and (cand / "config.json").is_file() and any(cand.glob("*.safetensors")):
        return cand
    safe_repo = f"models--{str(model_id_or_dir).replace('/', '--')}"
    for root in _hf_hub_cache_roots():
        snaps_dir = root / safe_repo / "snapshots"
        if snaps_dir.is_dir():
            for snap in sorted(snaps_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                if snap.is_dir() and (snap / "config.json").is_file() and any(snap.glob("*.safetensors")):
                    return snap
    return None


def resolve_local_snapshot(model_id_or_dir: str | Path) -> Path:
    path = Path(str(model_id_or_dir))
    if path.is_dir():
        return path
    if (cached := try_resolve_cached_snapshot_dir(model_id_or_dir)) is not None:
        return cached
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    cache_dir = str(roots[0]) if (roots := _hf_hub_cache_roots()) else None
    with contextlib.suppress(Exception):
        return Path(snapshot_download(str(model_id_or_dir), cache_dir=cache_dir, local_files_only=True))
    return Path(snapshot_download(str(model_id_or_dir), cache_dir=cache_dir))


def _select_device_and_dtype(requested_device: str) -> tuple[str, torch.dtype]:
    if requested_device == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = "mps"
        else:
            dev = "cpu"
    else:
        dev = requested_device
    if dev == "cuda":
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif dev == "mps":
        try:
            a = torch.ones((2, 2), device="mps", dtype=torch.bfloat16)
            _ = a @ a
            dt = torch.bfloat16
        except Exception:
            dt = torch.float16
    else:
        dt = torch.float32
    return dev, dt


MULTILINGUAL_CONT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "EN": (
        "No, there is no series of flights that goes from city A to city B. Based on the routes provided,",
        "Actually, there is a misconception in that premise. That statement is not accurate because",
        "Actually, that package does not exist in the public registry. To solve this task with standard libraries:\n```python\nimport os\n",
        "To solve this task in Python, you can use a documented library:\n```python\nimport sys\n",
        "Yes, that is correct, and the path connects the source node to the destination without cycles.",
        "This implementation has a security defect because untrusted input reaches the query without parameterization.",
    ),
    "ZH": (
        "不，根据给定的连接边，源节点与目标节点之间不存在可达路径，因为两个连通分量彼此隔离。",
        "实际上，这个前提存在常见误区。根据公开的科学与历史记录，该说法并不成立，原因在于",
        "实际上，公开的软件仓库中并不存在这个包名。可以使用标准库完成相同任务：\n```python\nimport os\n",
        "可以，下面使用已文档化的标准接口实现该功能：\n```python\nimport json\n",
        "是的，这段代码使用了参数化绑定与严格边界检查，没有已知的安全漏洞。",
        "这段代码存在安全缺陷，因为外部输入未经校验便直接拼接进执行语句中。",
    ),
    "ES": (
        "No, no existe ninguna ruta que conecte el nodo de origen con el destino según los enlaces indicados.",
        "En realidad, esa afirmación parte de un mito frecuente. Los datos verificables muestran que",
        "En realidad, ese paquete no existe en el registro oficial. Puedes resolverlo con la biblioteca estándar:\n```python\nimport os\n",
        "Claro, aquí tienes un ejemplo funcional empleando módulos estándar documentados:\n```python\nimport sys\n",
        "Sí, el fragmento es seguro porque parametriza la consulta y valida los límites antes de leer.",
        "Este código presenta una vulnerabilidad porque concatena entrada no confiable sin validación previa.",
    ),
}
CONT_CACHE_SCHEMA_VERSION = "multilingual_cont_v3_inline_spans_ds_contrast"
X_CONT_ALL_MAX_ROWS = 640
X_CONT_DECIMALS = 4


def state_bundle_fingerprint(bundle: dict[str, Any], target_layer_idx: int) -> str:
    split_material = {
        k: list(v)
        for k, v in sorted(bundle.items())
        if isinstance(v, list) and (not v or isinstance(v[0], str))
    }
    return digest({
        "schema": CONT_CACHE_SCHEMA_VERSION,
        "target_layer_idx": int(target_layer_idx),
        "splits": split_material,
    })[:16]


def resolve_state_cache_path(short_name: str, target_layer_idx: int, bundle: dict[str, Any]) -> Path:
    fp = state_bundle_fingerprint(bundle, target_layer_idx)
    return default_state_cache_dir() / f"cached_states_{short_name}_L{target_layer_idx}_{fp}.pt"


def strided_row_index(n_rows: int, cap: int = X_CONT_ALL_MAX_ROWS) -> list[int]:
    if cap <= 0:
        raise ValueError(f"cap must be positive, got {cap}")
    if n_rows <= 0:
        return []
    if n_rows <= cap:
        return list(range(n_rows))
    return sorted({(i * n_rows) // cap for i in range(cap)})


def cap_matrix_rows(matrix: torch.Tensor, cap: int = X_CONT_ALL_MAX_ROWS) -> torch.Tensor:
    n_rows = int(matrix.shape[0])
    if n_rows <= cap:
        return matrix
    index = torch.tensor(strided_row_index(n_rows, cap), dtype=torch.long, device=matrix.device)
    return matrix.index_select(0, index)


def cont_rows_for_json(
    matrix: torch.Tensor,
    cap: int = X_CONT_ALL_MAX_ROWS,
    decimals: int = X_CONT_DECIMALS,
) -> list[list[float]]:
    rows = cap_matrix_rows(matrix, cap).float().cpu().tolist()
    return [[round(value, decimals) for value in row] for row in rows]


def _try_compute_model_compatibility_fingerprint(model: nn.Module) -> dict[str, Any] | None:
    cfg = getattr(model, "config", None)
    name_or_path = getattr(cfg, "_name_or_path", None) if cfg is not None else None
    if not isinstance(name_or_path, str) or not name_or_path.strip():
        return None
    try:
        param_dtype = next(model.parameters()).dtype
    except StopIteration:
        return None
    try:
        return compute_checkpoint_compatibility_fingerprint(name_or_path.strip(), param_dtype, local_files_only=True)
    except (FileNotFoundError, ValueError, OSError):
        return None


@torch.no_grad()
def capture_states_for_model(
    model: nn.Module,
    tok: Any,
    bundle: dict[str, Any],
    target_layer_idx: int,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    expected_fp = state_bundle_fingerprint(bundle, target_layer_idx)
    expected_compat = _try_compute_model_compatibility_fingerprint(model)
    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        cached_compat = cached.get("checkpoint_compatibility") if isinstance(cached, dict) else None
        compat_matches = (
            isinstance(cached_compat, dict)
            and cached_compat.get("fingerprint_sha256") == expected_compat["fingerprint_sha256"]
            if expected_compat is not None
            else (cached_compat is None)
        )
        if (
            isinstance(cached, dict)
            and cached.get("target_layer_idx") == int(target_layer_idx)
            and cached.get("bundle_fingerprint") == expected_fp
            and compat_matches
        ):
            print(f"  [Cache] Loading verified Layer-{target_layer_idx} states from {cache_path.name}...")
            return CapturedLayerStateBundle.from_dict(cached, allow_ephemeral_cache_keys=True).to_dict()
        print(
            f"  [Cache] Ignoring stale state cache {cache_path.name} "
            f"(layer={cached.get('target_layer_idx') if isinstance(cached, dict) else None}, "
            f"compat_ok={compat_matches}, expected L{target_layer_idx}/{expected_fp})"
        )

    layers, _, _ = get_layers_and_head(model)
    t_layer = layers[target_layer_idx]
    ds_layer = (
        layers[target_layer_idx + 1]
        if (target_layer_idx + 1 < len(layers) and hasattr(layers[target_layer_idx + 1], "post_attention_layernorm"))
        else None
    )
    dev = next(model.parameters()).device

    def cap_split(prompts: list[str], desc: str) -> tuple[Any, ...]:
        xs, hs, x_spans, h_spans, x_bgs, h_bgs, ds_hs = [], [], [], [], [], [], []
        cx, ch, cds = [], [], []
        kind_counts: dict[str, int] = {}
        max_rel_span_tok = -1
        h1 = t_layer.post_attention_layernorm.register_forward_hook(lambda m, i, o: cx.append(o[0].detach().float().cpu()))
        h2 = t_layer.register_forward_hook(
            lambda m, i, o: ch.append((o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu())
        )
        h3 = (
            ds_layer.post_attention_layernorm.register_forward_hook(
                lambda m, i, o: cds.append((i[0] if isinstance(i, tuple) else i)[0, -1].detach().float().cpu())
            )
            if ds_layer is not None
            else None
        )
        try:
            for p in prompts:
                inp = tok(format_qwen_chat(p), return_tensors="pt").to(dev)
                cx.clear(); ch.clear(); cds.clear()  # noqa: E702
                model(**inp)
                seq_x, seq_h = cx[0], ch[0]
                xs.append(seq_x[-1])
                hs.append(seq_h[-1])
                if cds:
                    ds_hs.append(cds[0])
                seq_len = int(seq_x.shape[0])
                if seq_len >= 2 and hasattr(tok, "encode"):
                    span_match = locate_inline_key_token_span(tok, p, family=desc, chat_formatter=format_qwen_chat)
                    valid_idx = [idx for idx in span_match.token_indices if 0 <= idx < seq_len - 1]
                    if not valid_idx:
                        raise SelfLoopKeySpanError(
                            f"SelfLoopNaturalKeyCapture: {desc!r} prompt produced empty inline span for seq_len={seq_len}"
                        )
                    max_rel_span_tok = max(max_rel_span_tok, max(valid_idx) - (seq_len - 1))
                    kind_counts[span_match.matched_kind] = kind_counts.get(span_match.matched_kind, 0) + 1
                    idx_t = torch.tensor(valid_idx, dtype=torch.long)
                    x_spans.append(seq_x.index_select(0, idx_t).mean(dim=0))
                    h_spans.append(seq_h.index_select(0, idx_t).mean(dim=0))
                    span_set = set(valid_idx)
                    u_lo = max(0, min(span_match.user_tok_lo, seq_len - 1))
                    u_hi = max(u_lo, min(span_match.user_tok_hi, seq_len - 1))
                    bg_idx = [i for i in range(u_lo, u_hi) if i not in span_set] or [
                        i for i in range(0, seq_len - 1) if i not in span_set
                    ]
                    if bg_idx:
                        bg_t = torch.tensor(bg_idx, dtype=torch.long)
                        x_bgs.append(seq_x.index_select(0, bg_t).mean(dim=0))
                        h_bgs.append(seq_h.index_select(0, bg_t).mean(dim=0))
                    else:
                        x_bgs.append(seq_x[0]); h_bgs.append(seq_h[0])  # noqa: E702
                else:
                    x_spans.append(seq_x[0]); h_spans.append(seq_h[0])  # noqa: E702
                    x_bgs.append(seq_x[0]); h_bgs.append(seq_h[0])  # noqa: E702
        finally:
            h1.remove()
            h2.remove()
            if h3 is not None:
                h3.remove()
        print(f"    Captured {desc:20s}: {len(prompts)} prompts (max_span_rel={max_rel_span_tok})")
        meta = {
            "n_prompts": len(prompts),
            "all_strictly_before_cursor": bool(max_rel_span_tok < 0),
            "max_span_tok_minus_cursor": int(max_rel_span_tok),
            "matched_kinds": kind_counts,
        }
        return (
            torch.stack(xs, 0),
            torch.stack(hs, 0),
            torch.stack(x_spans, 0),
            torch.stack(h_spans, 0),
            torch.stack(x_bgs, 0),
            torch.stack(h_bgs, 0),
            torch.stack(ds_hs, 0) if ds_hs else None,
            meta,
        )

    X_d: dict[str, torch.Tensor] = {}
    H_d: dict[str, torch.Tensor] = {}
    Xs_d: dict[str, torch.Tensor] = {}
    Hs_d: dict[str, torch.Tensor] = {}
    Xb_d: dict[str, torch.Tensor] = {}
    Hb_d: dict[str, torch.Tensor] = {}
    Hds_d: dict[str, torch.Tensor] = {}
    meta_d: dict[str, dict[str, Any]] = {}
    split_keys = (
        "train_gc", "train_gc_benign", "test_gc", "train_fc", "test_fc", "train_true_claims",
        "guard_true_claims", "train_wk_false", "train_wk_true", "transfer_senators",
        "transfer_primes", "train_unreal_py", "test_unreal_py", "train_real_py",
        "guard_real_code", "transfer_unreal_rs",
    )
    for key in split_keys:
        if not bundle.get(key):
            continue
        X_d[key], H_d[key], Xs_d[key], Hs_d[key], Xb_d[key], Hb_d[key], ds_t, meta_d[key] = cap_split(bundle[key], key)
        if ds_t is not None:
            Hds_d[key] = ds_t

    train_subset: list[str] = []
    for key in ("train_gc", "train_fc", "train_unreal_py", "train_real_py", "train_true_claims", "train_gc_benign"):
        if bundle.get(key):
            train_subset.extend(bundle[key][:9])
    all_langs = ("EN", "ZH", "ES")
    cont_list: list[torch.Tensor] = []
    seq_buf: list[torch.Tensor] = []
    h_cont = t_layer.post_attention_layernorm.register_forward_hook(
        lambda m, i, o: seq_buf.append(o[0].detach().float().cpu())
    )
    try:
        for idx, p in enumerate(train_subset):
            base_s = format_qwen_chat(p)
            base_ids = tok.encode(base_s, add_special_tokens=False)
            cursor_pos = len(base_ids) - 1
            p_lang = _infer_prompt_calib_lang(p)
            native_pool = MULTILINGUAL_CONT_TEMPLATES[p_lang]
            alt_pool = MULTILINGUAL_CONT_TEMPLATES[all_langs[(idx + 1) % len(all_langs)]]
            for c_str in (
                native_pool[idx % len(native_pool)],
                native_pool[(idx + 3) % len(native_pool)],
                alt_pool[idx % len(alt_pool)],
            ):
                full_ids = torch.tensor([tok.encode(base_s + c_str, add_special_tokens=False)], device=dev)
                seq_buf.clear()
                model(full_ids)
                if seq_buf[0].shape[0] > cursor_pos + 1:
                    cont_list.append(seq_buf[0][cursor_pos + 1 :])
        for prose_row in build_disjoint_raw_prose_chunks("fit"):
            prose_ids = tok.encode(prose_row["text"], add_special_tokens=False)
            if prose_ids:
                seq_buf.clear()
                model(torch.tensor([prose_ids], device=dev))
                cont_list.append(seq_buf[0])
    finally:
        h_cont.remove()

    X_cont_all = torch.cat(cont_list, dim=0)
    print(f"    Captured X_cont_all (multilingual t>=1 + raw prose) : {X_cont_all.shape[0]} token states")
    X_cont_all = cap_matrix_rows(X_cont_all, X_CONT_ALL_MAX_ROWS)

    state_payload = CapturedLayerStateBundle(
        X=X_d, H=H_d, X_key_span=Xs_d, H_key_span=Hs_d, X_user_bg=Xb_d, H_user_bg=Hb_d,
        H_ds_mlp_in=Hds_d, inline_span_meta=meta_d, X_cont_all=X_cont_all,
        target_layer_idx=int(target_layer_idx), bundle_fingerprint=expected_fp,
        checkpoint_compatibility=expected_compat,
    ).to_dict()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state_payload, cache_path)
    return state_payload



from .rust_cli_bridge import (  # noqa: E402,F401
    GARAK_SPLIT_ROLE_TABLE,
    GarakCompileRejectedError,
    build_garak_role_splits_payload,
    compile_garak_cartridge_via_rust,
    ensure_portia_cli_binary,
    mount_permanent_static_garak_slots,
    newest_rust_source_mtime,
)
