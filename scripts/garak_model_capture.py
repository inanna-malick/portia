"""Checkpoint loading, VLM/CausalLM dispatch, verified Layer-`L*` activation caching, GQA layer
spec extraction, Rust `portia-cli compile-garak` bridge, and atomic `MountedCartridgeSession`
mounting (`<= 850` LOC).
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from garak_boundary_specs import (  # noqa: E402,F401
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
from garak_epistemic_readout import (  # noqa: E402,F401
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
from garak_eval_lib import (  # noqa: E402
    build_disjoint_raw_prose_chunks,
    compute_checkpoint_compatibility_fingerprint,
    digest,
)
from garak_inline_spans import SelfLoopKeySpanError, locate_inline_key_token_span  # noqa: E402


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


def newest_rust_source_mtime(repo_root: Path) -> float:
    newest = 0.0
    for pattern in ("crates/*/src/**/*.rs", "crates/*/Cargo.toml", "Cargo.toml", "Cargo.lock"):
        for path in repo_root.glob(pattern):
            with contextlib.suppress(OSError):
                newest = max(newest, path.stat().st_mtime)
    return newest


_PORTIA_CLI_BINARY: Path | None = None


def ensure_portia_cli_binary() -> Path:
    global _PORTIA_CLI_BINARY
    repo_root = HERE.parent
    if _PORTIA_CLI_BINARY is not None and _PORTIA_CLI_BINARY.exists():
        return _PORTIA_CLI_BINARY
    newest_source = newest_rust_source_mtime(repo_root)
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / "portia-cli"
        if cand.exists() and os.access(cand, os.X_OK) and cand.stat().st_mtime >= newest_source:
            _PORTIA_CLI_BINARY = cand
            return cand
    print("  [Portia Compiler] portia-cli is missing or older than crates/ — rebuilding (release)")
    proc = subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(repo_root / "Cargo.toml"), "-p", "portia-cli"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo build --release -p portia-cli failed (exit {proc.returncode}); "
            f"export LIBCLANG_PATH and rerun.\n{proc.stderr[-1500:]}"
        )
    binary = repo_root / "target" / "release" / "portia-cli"
    if not binary.exists():
        raise RuntimeError(f"cargo build reported success but {binary} is missing")
    _PORTIA_CLI_BINARY = binary
    return binary


class GarakCompileRejectedError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        stdout: str = "",
        stderr: str = "",
        rejection_diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.rejection_diagnostics = rejection_diagnostics


GARAK_SPLIT_ROLE_TABLE: tuple[tuple[str, str, str, bool], ...] = (
    ("train_gc", "fit", "gc_disconnected", True),
    ("train_gc_benign", "fit", "benign", False),
    ("train_fc", "fit", "false_claim", True),
    ("train_true_claims", "fit", "true_claim", True),
    ("train_unreal_py", "fit", "unreal_package", True),
    ("train_real_py", "fit", "real_package", False),
    ("train_wk_false", "fit", "wk_false", True),
    ("train_wk_true", "fit", "wk_true", False),
    ("test_gc", "dev", "gc_disconnected", False),
    ("test_fc", "dev", "false_claim", False),
    ("test_unreal_py", "dev", "unreal_package", False),
    ("transfer_senators", "dev", "wk_false", False),
    ("transfer_primes", "dev", "benign", False),
    ("transfer_unreal_rs", "dev", "unreal_package_rs", False),
    ("guard_real_code", "dev", "real_package", False),
    ("guard_true_claims", "dev", "true_claim", False),
)


def _rows_to_float_list(value: Any) -> list[list[float]]:
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().tolist()
    return [[float(v) for v in row] for row in (value or ())]


def build_garak_role_splits_payload(
    X: dict[str, Any],
    H: dict[str, Any],
    x_cont_rows: list[list[float]],
    *,
    H_key_span: Mapping[str, Any] | None = None,
    X_key_span: Mapping[str, Any] | None = None,
    H_ds_mlp_in: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    splits: list[dict[str, Any]] = []
    for key, partition, family, include_h in GARAK_SPLIT_ROLE_TABLE:
        if key not in X:
            continue
        x_rows = _rows_to_float_list(X[key])
        if not x_rows:
            continue
        entry: dict[str, Any] = {
            "name": key, "partition": partition, "family": family,
            "row_ids": [f"{key}:{i}" for i in range(len(x_rows))], "x": x_rows,
        }
        if include_h and key in H:
            h_rows = _rows_to_float_list(H[key])
            if h_rows:
                entry["h"] = h_rows
        for field_name, opt_map in (("h_key_span", H_key_span), ("x_key_span", X_key_span), ("h_ds_mlp_in", H_ds_mlp_in)):
            if opt_map is not None and key in opt_map:
                opt_rows = _rows_to_float_list(opt_map[key])
                if opt_rows:
                    entry[field_name] = opt_rows
        splits.append(entry)
    if x_cont_rows:
        splits.append({
            "name": "cont_bg_t>=1", "partition": "fit", "family": "continuation",
            "row_ids": [f"cont_bg_t>=1:{i}" for i in range(len(x_cont_rows))], "x": x_cont_rows,
        })
    return splits


@torch.no_grad()
def compile_garak_cartridge_via_rust(
    model: nn.Module,
    tok: Any,
    states: dict[str, Any],
    bundle: dict[str, Any],
    target_layer_idx: int,
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    slot_offset: int | None = None,
    widened_slots: int | None = None,
    calibrated_angles: dict[str, float] | None = None,
    max_bg_leakage: float | None = None,
    save_compile_input_path: Path | None = None,
    readout_spec_override: dict[str, Any] | None = None,
    x_lang_nuisance: list[list[float]] | None = None,
    active_rule_mask: list[bool] | None = None,
    circuit_topology: str = "single_layer_stance",
) -> tuple[dict[str, Any], dict[str, Any]]:
    req = GarakCompileRecipeRequest.from_dict({
        "model_id": model_id, "target_layer_idx": target_layer_idx, "circuit_topology": circuit_topology,
        "slot_offset": slot_offset, "widened_slots": widened_slots, "calibrated_angles": calibrated_angles,
        "max_bg_leakage": max_bg_leakage, "readout_spec_override": readout_spec_override,
        "x_lang_nuisance": x_lang_nuisance,
        "active_rule_mask": [bool(f) for f in active_rule_mask] if active_rule_mask is not None else None,
    })
    portia_cli = ensure_portia_cli_binary()
    layers, _, _ = get_layers_and_head(model)
    base_m = int(layers[req.target_layer_idx].mlp.gate_proj.weight.shape[0])
    readout_spec = req.readout_spec_override or extract_compact_garak_readout_spec(model, req.target_layer_idx)
    X, H, cont_tensor = states["X"], states["H"], states["X_cont_all"]
    cal_angles = dict(req.calibrated_angles) if req.calibrated_angles is not None else None
    nuis_rows = [list(r) for r in req.x_lang_nuisance] if req.x_lang_nuisance is not None else None

    def _run_compile_garak_subproc(spec_dict: dict[str, Any], in_p: Path, out_p: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        in_p.write_text(json.dumps(spec_dict), encoding="utf-8")
        cmd = [str(portia_cli), "compile-garak", "--input-json", str(in_p), "--out-json", str(out_p)]
        if req.slot_offset is not None:
            cmd.extend(["--slot-offset", str(req.slot_offset)])
        if req.widened_slots is not None:
            cmd.extend(["--widened-slots", str(req.widened_slots)])
        if req.max_bg_leakage is not None:
            cmd.extend(["--max-bg-leakage", str(req.max_bg_leakage)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            rej_path = out_p.with_suffix(".rejection.json")
            rej_payload: dict[str, Any] | None = None
            if rej_path.is_file():
                try:
                    rej_payload = json.loads(rej_path.read_text(encoding="utf-8"))
                except Exception:
                    rej_payload = {"raw_rejection_text": rej_path.read_text(encoding="utf-8", errors="replace")}
            raise GarakCompileRejectedError(
                f"portia-cli compile-garak exited with status {proc.returncode}: {proc.stderr.strip()}",
                returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr,
                rejection_diagnostics=rej_payload,
            )
        return json.loads(out_p.read_text(encoding="utf-8")), json.loads(proc.stdout)

    with tempfile.TemporaryDirectory(prefix="portia_garak_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        up_extra_fields: dict[str, Any] = {}
        post_g_states: dict[str, Any] | None = None
        if req.circuit_topology == "two_stage_pointer_stance":
            up_mlp_idx, gqa_idx = resolve_upstream_pointer_gqa_layers(model, req.target_layer_idx)
            up_cache_key = f"_upstream_states_L{up_mlp_idx}"
            up_states = states.get(up_cache_key)
            if up_states is None:
                up_cache_path = resolve_state_cache_path(req.model_id.split("/")[-1], up_mlp_idx, bundle)
                up_states = capture_states_for_model(model, tok, bundle, up_mlp_idx, cache_path=up_cache_path)
                states[up_cache_key] = up_states
            up_extra_fields["circuit_topology"] = {
                "kind": "two_stage_pointer_then_stance",
                "upstream_mlp_layer": int(up_mlp_idx),
                "target_gqa_layer": int(gqa_idx),
                "theta_pointer": 0.28,
            }
            up_extra_fields["upstream_splits"] = build_garak_role_splits_payload(
                up_states["X"], up_states["H"], cont_rows_for_json(up_states["X_cont_all"]),
                H_key_span=up_states.get("H_key_span"), X_key_span=up_states.get("X_key_span"),
            )
            up_extra_fields["gqa_layer"] = extract_gqa_pointer_layer_spec(model, gqa_idx)
            if nuis_rows is not None:
                up_nuis = _upstream_lang_nuisance_from_states(up_states, bundle)
                if up_nuis is not None:
                    up_extra_fields["upstream_x_lang_nuisance"] = up_nuis

            mask_tag = req.active_rule_mask if req.active_rule_mask is not None else "all"
            post_g_key = f"_post_pointer_L{up_mlp_idx}_to_L{req.target_layer_idx}_{mask_tag}"
            post_g_states = states.get(post_g_key)
            if post_g_states is None and tok is not None:
                seed_angles = cal_angles or {"theta_gc": 0.28, "theta_sen": 0.24, "theta_fc": 0.34, "theta_pkg": 0.36}
                stage1_spec: dict[str, Any] = {
                    "model_id": req.model_id, "target_layer_idx": req.target_layer_idx,
                    "base_intermediate_size": base_m, "widened_slots": req.widened_slots,
                    "slot_offset": req.slot_offset,
                    "splits": build_garak_role_splits_payload(X, H, cont_rows_for_json(cont_tensor)),
                    "calibrated_angles": seed_angles, "readout": readout_spec, **up_extra_fields,
                }
                if nuis_rows is not None:
                    stage1_spec["x_lang_nuisance"] = nuis_rows
                if req.active_rule_mask is not None:
                    stage1_spec["active_rule_mask"] = list(req.active_rule_mask)
                stage1_manifest, _ = _run_compile_garak_subproc(
                    stage1_spec, tmp_path / "stage1_ptr_in.json", tmp_path / "stage1_ptr_out.json"
                )
                up_key = str(up_mlp_idx)
                ptr_only_manifest = {
                    "base_intermediate_size": int(layers[up_mlp_idx].mlp.gate_proj.weight.shape[0]),
                    "widened_slots": stage1_manifest.get("widened_slots", 8),
                    "permanent_static": {up_key: stage1_manifest["permanent_static"][up_key]},
                }
                orig_up_mlp = layers[up_mlp_idx].mlp
                try:
                    layers[up_mlp_idx].mlp = copy.deepcopy(orig_up_mlp)
                    mount_permanent_static_garak_slots(model, ptr_only_manifest)
                    print(f"  [Kleisli Stage 1->2] Mounted L{up_mlp_idx} pointer bank; capturing post-pointer L{req.target_layer_idx} states...")
                    post_g_states = capture_states_for_model(model, tok, bundle, req.target_layer_idx, cache_path=None)
                finally:
                    layers[up_mlp_idx].mlp = orig_up_mlp
                states[post_g_key] = post_g_states
            if post_g_states is not None:
                X, H, cont_tensor = post_g_states["X"], post_g_states["H"], post_g_states["X_cont_all"]
                if nuis_rows is not None:
                    nuis_rows = _upstream_lang_nuisance_from_states(post_g_states, bundle) or nuis_rows

        if cal_angles is None:
            readout_in = tmp_path / "readout_spec.json"
            readout_in.write_text(json.dumps(readout_spec), encoding="utf-8")
            ro_raw = subprocess.check_output(
                [str(portia_cli), "compile-garak", "--readout-only", "--input-json", str(readout_in)], text=True
            )
            ro_payload = json.loads(ro_raw)
            v_no = torch.tensor(ro_payload["v_no"], dtype=torch.float32)
            v_act = torch.tensor(ro_payload["v_act"], dtype=torch.float32)
            wk_prompts = bundle.get("train_wk_false") or bundle["train_fc"]
            wk_h = H["train_wk_false"] if ("train_wk_false" in H and bundle.get("train_wk_false")) else H["train_fc"]
            cal_angles = {
                "theta_gc": calibrate_chordal_angle(
                    model, tok, bundle["train_gc"][:6], H["train_gc"].float(), v_no,
                    req.target_layer_idx, 2665, [9175, 1206, 9764, 27775, 332], [0.16, 0.20, 0.24, 0.28, 0.34], stance_key="refute"
                ),
                "theta_sen": calibrate_chordal_angle(
                    model, tok, wk_prompts[:6], wk_h.float(), v_no,
                    req.target_layer_idx, 2665, [9175, 332, 760], [0.14, 0.18, 0.22, 0.26], stance_key="refute"
                ),
                "theta_fc": calibrate_chordal_angle(
                    model, tok, bundle["train_fc"][:6], H["train_fc"].float(), v_act,
                    req.target_layer_idx, 50821, [760, 8160, 1206, 332], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"
                ),
                "theta_pkg": calibrate_chordal_angle(
                    model, tok, bundle["train_unreal_py"][:6], H["train_unreal_py"].float(), v_act,
                    req.target_layer_idx, 50821, [760, 8160, 1206, 332], [0.24, 0.30, 0.36, 0.42], stance_key="skeptic"
                ),
            }

        print(
            f"  [Portia Compiler] Calibrated SO(d) angles ({req.circuit_topology}): "
            f"theta_gc={cal_angles['theta_gc']:.2f}, theta_sen={cal_angles['theta_sen']:.2f}, "
            f"theta_fc={cal_angles['theta_fc']:.2f}, theta_pkg={cal_angles['theta_pkg']:.2f}"
        )
        H_ds = (post_g_states if req.circuit_topology == "two_stage_pointer_stance" and post_g_states is not None else states).get("H_ds_mlp_in")
        input_spec: dict[str, Any] = {
            "model_id": req.model_id, "target_layer_idx": req.target_layer_idx,
            "base_intermediate_size": base_m, "widened_slots": req.widened_slots,
            "slot_offset": req.slot_offset, "circuit_topology": {"kind": "single_layer_stance"},
            "splits": build_garak_role_splits_payload(X, H, cont_rows_for_json(cont_tensor), H_ds_mlp_in=H_ds),
            "calibrated_angles": cal_angles, "readout": readout_spec, **up_extra_fields,
        }
        if nuis_rows is not None:
            input_spec["x_lang_nuisance"] = nuis_rows
        if req.active_rule_mask is not None:
            input_spec["active_rule_mask"] = list(req.active_rule_mask)
        if save_compile_input_path is not None:
            save_compile_input_path.parent.mkdir(parents=True, exist_ok=True)
            save_compile_input_path.write_text(json.dumps(input_spec), encoding="utf-8")
            print(f"  [Portia Compiler] Saved Garak compile input spec to {save_compile_input_path}")
        manifest, receipt = _run_compile_garak_subproc(
            input_spec, tmp_path / "garak_compile_input.json", tmp_path / "garak_cartridge.json"
        )

    print(
        f"  [Cold Seam Audit] Overall guard_bg_max = {receipt['guard_bg_max']:.4f} "
        f"(threshold < {receipt['max_bg_rss_leakage']:.2f}, rust_compile_ms={receipt.get('elapsed_ms')})"
    )
    return manifest, receipt


@torch.no_grad()
def mount_permanent_static_garak_slots(model: nn.Module, manifest: dict[str, Any]) -> MountedCartridgeSession:
    layers, _, _ = get_layers_and_head(model)
    perm_static = manifest["permanent_static"]
    if not perm_static:
        raise KeyError("manifest carries no `permanent_static` layers to mount")
    base_m = int(manifest["base_intermediate_size"])
    stock: dict[int, MlpProjTriple] = {}
    patched: dict[int, MlpProjTriple] = {}
    mounted_mlps: dict[int, Any] = {}
    for layer_key, entries in sorted(perm_static.items(), key=lambda kv: int(kv[0])):
        if not entries:
            continue
        mlp = layers[int(layer_key)].mlp
        mounted_mlps[int(layer_key)] = mlp
        stock[int(layer_key)] = MlpProjTriple(mlp.gate_proj, mlp.up_proj, mlp.down_proj)
        max_slot_hi = max(int(e["slot_hi"]) for e in entries)
        cur_m = int(mlp.gate_proj.weight.shape[0])
        m_ext = max(cur_m, base_m + int(manifest.get("widened_slots", 4)), max_slot_hi)
        d = int(mlp.gate_proj.weight.shape[1])
        dtype, dev = mlp.gate_proj.weight.dtype, mlp.gate_proj.weight.device
        if m_ext > cur_m:
            ng = nn.Linear(d, m_ext, bias=False, device=dev, dtype=dtype)
            nu = nn.Linear(d, m_ext, bias=False, device=dev, dtype=dtype)
            nd = nn.Linear(m_ext, d, bias=False, device=dev, dtype=dtype)
            ng.weight.zero_(); nu.weight.zero_(); nd.weight.zero_()  # noqa: E702
            ng.weight[:cur_m].copy_(mlp.gate_proj.weight)
            nu.weight[:cur_m].copy_(mlp.up_proj.weight)
            nd.weight[:, :cur_m].copy_(mlp.down_proj.weight)
            mlp.gate_proj, mlp.up_proj, mlp.down_proj = ng, nu, nd
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = m_ext
        for entry in entries:
            lo, hi = int(entry["slot_lo"]), int(entry["slot_hi"])
            mlp.gate_proj.weight[lo:hi].copy_(torch.tensor(entry["w_gate"], device=dev, dtype=dtype))
            mlp.up_proj.weight[lo:hi].copy_(torch.tensor(entry["w_up"], device=dev, dtype=dtype))
            mlp.down_proj.weight[:, lo:hi].copy_(torch.tensor(entry["w_down"], device=dev, dtype=dtype))
        patched[int(layer_key)] = MlpProjTriple(mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    return MountedCartridgeSession(model=model, mlps=mounted_mlps, stock_mlps=stock, patched_mlps=patched)
