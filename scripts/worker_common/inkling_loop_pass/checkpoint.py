from __future__ import annotations

from .. import inkling_loop_pass as _pkg
from . import (
    Any,
    LinearAttentionAndSlidingWindowAttentionLayer,
    Path,
    Sequence,
    copy,
    importlib,
    os,
    sys,
    torch,
    warnings,
)


def clamp_blas_threads_to_one() -> None:
    """Clamp `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1` to prevent host CPU thread storms."""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env_key] = "1"
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


_WARNED_MISSING_CAUSAL_CONV1D: bool = False


def verify_cuda_causal_conv1d(
    *,
    fail_closed: bool | None = None,
    device: str | torch.device | None = None,
) -> bool:
    """Verify native CUDA `causal_conv1d` extension is active (`fail-closed` on SM >= 8.0 when `auto` or `1`;
    exact PyTorch `F.conv1d` path on Turing SM < 8.0 or CPU without per-call warning spam)."""
    has_wheel = importlib.util.find_spec("causal_conv1d") is not None
    has_fn = False
    if has_wheel:
        try:
            from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

            fn = getattr(m_ink, "causal_conv1d_fn", None)
            mod_name = str(getattr(fn, "__module__", ""))
            has_fn = callable(fn) and (
                mod_name.startswith("causal_conv1d") or bool(getattr(fn, "_portia_dtype_guarded", False))
            )
        except Exception:
            has_fn = False
    if has_wheel and has_fn:
        return True

    if device is not None and str(device).strip():
        dev = torch.device(str(device).strip())
    elif getattr(torch, "cuda", None) and torch.cuda.is_available():
        dev = torch.device("cuda:0")
    else:
        dev = torch.device("cpu")
    sm_major = _pkg._cuda_sm_major(dev) if dev.type == "cuda" else 0

    env_raw = os.environ.get("PORTIA_REQUIRE_CAUSAL_CONV1D", "").strip().lower()
    if fail_closed is not None:
        must_fail = bool(fail_closed)
    elif env_raw in ("1", "true", "yes", "on"):
        must_fail = True
    elif env_raw in ("0", "false", "no", "off"):
        must_fail = False
    else:
        must_fail = dev.type == "cuda" and sm_major >= 8

    msg = (
        "Native CUDA `causal_conv1d` kernel is not installed; `Inkling2Loop` ShortConv on CUDA SM >= 8.0 requires "
        "`causal_conv1d` for production throughput (`PORTIA_REQUIRE_CAUSAL_CONV1D=1|auto|0`)."
    )
    if must_fail:
        raise RuntimeError(msg)
    if dev.type == "cuda" and sm_major >= 8 and not _pkg._WARNED_MISSING_CAUSAL_CONV1D:
        _pkg._WARNED_MISSING_CAUSAL_CONV1D = True
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return False


def load_inkling_text_checkpoint(
    checkpoint_dir: Path | str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    local_files_only: bool | None = None,
    require_causal_conv1d: bool | None = None,
) -> tuple[Any, Any, str | None]:
    """Load text-only `Inkling2LoopForCausalLM` (skipping unused `vision_tower` weights on VLM configs)
    with `accelerate` meta-device GPU dispatch (`device_map={"": resolved_dev}`), sync-free MoE patching,
    BLAS thread clamping (`=1`), CUDA `causal_conv1d` verification, and fast `AutoTokenizer` resolution."""
    _pkg.clamp_blas_threads_to_one()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from transformers.utils.hub import cached_file

    transformers.utils.logging.set_verbosity_error()
    _pkg._set_hf_download_progress(False, transformers)

    requested = str(checkpoint_dir).strip()
    if not requested:
        raise ValueError("checkpoint_dir must be non-empty")

    if device is not None and str(device).strip():
        resolved_dev = str(device).strip()
    else:
        env_dev = os.environ.get("PORTIA_DEVICE", "").strip().lower()
        if env_dev in ("cpu", "mps") or env_dev.startswith("cuda"):
            resolved_dev = env_dev
        else:
            use_cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
            resolved_dev = "cuda:0" if use_cuda else "cpu"

    is_cuda = resolved_dev.startswith("cuda")
    dm_dev = "cuda:0" if resolved_dev == "cuda" else resolved_dev
    if is_cuda:
        _pkg.verify_cuda_causal_conv1d(fail_closed=require_causal_conv1d, device=dm_dev)
        torch.set_float32_matmul_precision("high")

    if dtype is not None:
        eff_dtype: torch.dtype | None = dtype
    elif os.environ.get("PORTIA_DTYPE", "").strip():
        eff_dtype = _pkg._resolve_startup_load_dtype(torch)
    elif is_cuda:
        eff_dtype = torch.bfloat16
    else:
        eff_dtype = None

    cand_path = _pkg.Path(requested)
    attempts: list[tuple[str, bool]] = []
    if cand_path.exists():
        if (cand_path / "snapshots").is_dir():
            snap_dir = _pkg._resolve_hf_repo_cache(cand_path)
            local_target = snap_dir if snap_dir is not None else str(cand_path.resolve())
        elif cand_path.name == "snapshots" and cand_path.is_dir():
            snap_dir = _pkg._resolve_hf_repo_cache(cand_path.parent)
            local_target = snap_dir if snap_dir is not None else str(cand_path.resolve())
        elif cand_path.is_file():
            local_target = str(cand_path.parent.resolve())
        else:
            local_target = str(cand_path.resolve())
        eff_local = True if local_files_only is None else bool(local_files_only)
        attempts.append((local_target, eff_local))
    else:
        resolved_hint: str | None = None
        try:
            ckpt_spec = _pkg.resolve_local_or_hf_checkpoint(requested, allow_remote_download=False)
            resolved_hint = str(ckpt_spec.resolved_dir)
        except FileNotFoundError:
            resolved_hint = None

        if local_files_only is True:
            attempts.append((resolved_hint or requested, True))
        elif local_files_only is False:
            if resolved_hint is not None:
                attempts.append((resolved_hint, True))
            attempts.append((requested, False))
        else:
            attempts.append((resolved_hint or requested, True))
            attempts.append((requested, False))

    last_exc: Exception | None = None
    for idx, (target_id, only_local) in enumerate(attempts):
        is_last_attempt = idx == len(attempts) - 1
        if not only_local:
            sys.stderr.write(
                f"[portia-worker] Downloading {requested} to HuggingFace cache (first-time setup)...\n"
            )
            sys.stderr.flush()
            _pkg._set_hf_download_progress(True, transformers)
        try:
            target_path = _pkg.Path(target_id)
            if target_path.is_dir():
                cfg_dir = target_path.resolve()
            else:
                cfg_file = cached_file(target_id, "config.json", local_files_only=only_local)
                if cfg_file is None:
                    raise FileNotFoundError(f"Unable to resolve config.json for {target_id!r}")
                cfg_dir = _pkg.Path(cfg_file).parent.resolve()

            auto_cfg = AutoConfig.from_pretrained(str(cfg_dir), local_files_only=True)
            loaded_revision: str | None = (
                cfg_dir.name
                if cfg_dir.parent.name == "snapshots"
                else getattr(auto_cfg, "_commit_hash", None)
            )
            is_local_dir = target_path.is_dir()

            model_kwargs: dict[str, Any] = {
                "local_files_only": only_local,
                "low_cpu_mem_usage": True,
            }
            if loaded_revision is not None and not is_local_dir:
                model_kwargs["revision"] = loaded_revision
            if eff_dtype is not None:
                model_kwargs["dtype"] = eff_dtype
            if is_cuda:
                model_kwargs["device_map"] = {"": dm_dev}

            from ..lazy_experts import (
                mount_lazy_compressed_experts,
                should_enable_lazy_experts,
                suppress_eager_inkling_expert_allocation,
            )

            text_cfg = getattr(auto_cfg, "text_config", None)
            is_inkling_loop_arch = (
                text_cfg is not None
                or isinstance(auto_cfg, Inkling2LoopTextConfig)
                or getattr(auto_cfg, "model_type", "") == "inkling2_loop_text"
            )
            eff_target_dev = dm_dev if is_cuda else resolved_dev
            if (
                is_inkling_loop_arch
                and not is_local_dir
                and not any(cfg_dir.glob("*.safetensors"))
                and os.environ.get("PORTIA_LAZY_EXPERTS", "").strip().lower() not in ("0", "false", "no", "off")
            ):
                from huggingface_hub import snapshot_download

                snap_kwargs: dict[str, Any] = {
                    "local_files_only": only_local,
                    "allow_patterns": ["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"],
                }
                if loaded_revision is not None:
                    snap_kwargs["revision"] = loaded_revision
                cfg_dir = _pkg.Path(snapshot_download(str(target_id), **snap_kwargs)).resolve()

            use_lazy_experts = is_inkling_loop_arch and should_enable_lazy_experts(
                cfg_dir, device=eff_target_dev
            )

            def _invoke_loader() -> Any:
                if text_cfg is not None:
                    vlm_key_mapping = {
                        r"^model\.language_model\.embed_tokens\.embed_norm\.": "model.embed_norm.",
                        r"^model\.language_model\.(.*\.(?:convolution|sconv)\.weight_proj)\.weight$": r"model.\1",
                        r"^model\.language_model\.": "model.",
                    }
                    return _pkg._load_causal_lm_checked(
                        Inkling2LoopForCausalLM,
                        str(cfg_dir if use_lazy_experts else target_id),
                        config=text_cfg,
                        key_mapping=vlm_key_mapping,
                        **model_kwargs,
                    )
                if isinstance(auto_cfg, Inkling2LoopTextConfig) or getattr(auto_cfg, "model_type", "") == "inkling2_loop_text":
                    return _pkg._load_causal_lm_checked(
                        Inkling2LoopForCausalLM,
                        str(cfg_dir if use_lazy_experts else target_id),
                        config=auto_cfg,
                        **model_kwargs,
                    )
                return _pkg._load_causal_lm_checked(
                    AutoModelForCausalLM,
                    str(target_id),
                    config=auto_cfg,
                    **model_kwargs,
                )

            if use_lazy_experts:
                with suppress_eager_inkling_expert_allocation():
                    model = _invoke_loader()
                mount_lazy_compressed_experts(
                    model,
                    cfg_dir,
                    device=eff_target_dev,
                    dtype=eff_dtype,
                )
                if not is_cuda:
                    model = model.to(resolved_dev)
            else:
                model = _invoke_loader()
                if not is_cuda:
                    model = model.to(resolved_dev)
            model.eval()
            _pkg.patch_inkling_experts_sync_free(model)
            _pkg.patch_inkling_fast_norms_and_gates(model)

            tok_kwargs: dict[str, Any] = {"local_files_only": only_local}
            if loaded_revision is not None and not is_local_dir:
                tok_kwargs["revision"] = loaded_revision
            tok_source = str(cfg_dir) if cfg_dir.is_dir() else str(target_id)
            tokenizer = AutoTokenizer.from_pretrained(tok_source, **tok_kwargs)
            return model, tokenizer, loaded_revision
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if is_last_attempt:
                raise
        finally:
            if not only_local:
                _pkg._set_hf_download_progress(False, transformers)

    assert last_exc is not None
    raise last_exc


class _BoundedSlidingLayer(LinearAttentionAndSlidingWindowAttentionLayer):
    """Sliding-window + ShortConv cache layer that clones `keys` / `values` to contiguous
    `[B, H_kv, <= sliding_window, D_h]` storage whenever `not record_past and full_keys.shape[-2] > sliding_window`,
    eliminating the `5x` `[32k, D]` prefill `UntypedStorage` retention leak across `40` SWA visits (`A2 P0-5`)."""

    def update(
        self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_key_states, full_value_states = super().update(key_states, value_states, *args, **kwargs)
        if not self.record_past and int(full_key_states.shape[-2]) > int(self.sliding_window):
            self.keys = self.keys.contiguous().clone()
            self.values = self.values.contiguous().clone()
        return full_key_states, full_value_states


def prepare_sync_free_inkling_cache(
    text_config: Any,
    *,
    device: torch.device | str | None = None,
) -> Any:
    """Create a `48`-visit `DynamicCache` with `_BoundedSlidingLayer`, `record_past=False`, and device-resident sliding window."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=text_config)
    _pkg.upgrade_inkling_cache_inplace(cache, text_config, device=device)
    return cache


def upgrade_inkling_cache_inplace(
    cache: Any,
    text_config: Any,
    *,
    device: torch.device | str | None = None,
) -> Any:
    """Ensure `cache.layers` has all `48` loop-pass slots, `_BoundedSlidingLayer` storage cap, `record_past=False`,
    and sync-free `_sliding_window_tensor`."""
    if cache is None or not hasattr(cache, "layers"):
        return cache

    n_layers = int(text_config.num_hidden_layers)
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    loop_passes = int(text_config.loop_num_passes)
    if len(cache.layers) == n_layers and loop_passes > 1:
        loop_cache_layers = cache.layers[loop_start:loop_end]
        cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (loop_passes - 1)]

    dev = torch.device(device) if device is not None else None
    for layer in cache.layers:
        if isinstance(layer, _pkg.LinearAttentionAndSlidingWindowAttentionLayer) and not isinstance(
            layer, _pkg._BoundedSlidingLayer
        ):
            layer.__class__ = _pkg._BoundedSlidingLayer
        if hasattr(layer, "record_past"):
            layer.record_past = False
        if isinstance(layer, _pkg._BoundedSlidingLayer) and getattr(layer, "is_initialized", False) and not layer.record_past:
            keys_t = getattr(layer, "keys", None)
            vals_t = getattr(layer, "values", None)
            if isinstance(keys_t, torch.Tensor) and keys_t.ndim == 4 and keys_t.numel() > 0:
                cap_bytes = (
                    int(keys_t.shape[0])
                    * int(keys_t.shape[1])
                    * int(layer.sliding_window)
                    * int(keys_t.shape[3])
                    * keys_t.element_size()
                )
                if keys_t.untyped_storage().nbytes() > cap_bytes:
                    layer.keys = keys_t.contiguous().clone()
                    if isinstance(vals_t, torch.Tensor):
                        layer.values = vals_t.contiguous().clone()
        if (
            dev is not None
            and hasattr(layer, "_sliding_window_tensor")
            and isinstance(layer._sliding_window_tensor, torch.Tensor)
            and layer._sliding_window_tensor.device != dev
        ):
            layer._sliding_window_tensor = torch.full(
                (),
                int(layer.sliding_window),
                dtype=torch.long,
                device=dev,
            )
    return cache


def _loop_pass_cache_layer_idx(
    pass_idx: int,
    loop_offset: int,
    *,
    n_layers: int,
    loop_start: int,
    loop_layers: int,
) -> int:
    if pass_idx == 0:
        return loop_start + loop_offset
    return n_layers + (pass_idx - 1) * loop_layers + loop_offset


def _clone_inkling_cache_layer(
    src_layer: Any,
    *,
    device: torch.device | None = None,
) -> Any:
    """Deep-clone a single `DynamicCache` loop layer (`keys`, `values`, `conv_states`, `cumulative_length`,
    `_BoundedSlidingLayer` class, `record_past=False`, and `_sliding_window_tensor`) with zero shared storage."""
    if isinstance(src_layer, _pkg.LinearAttentionAndSlidingWindowAttentionLayer) and not isinstance(
        src_layer, _pkg._BoundedSlidingLayer
    ):
        target_cls: type = _pkg._BoundedSlidingLayer
    else:
        target_cls = type(src_layer)

    def _clone_tensor(t: torch.Tensor) -> torch.Tensor:
        detached = t.detach()
        if device is not None and detached.device != device:
            return detached.to(device=device).contiguous().clone()
        return detached.contiguous().clone()

    dst = object.__new__(target_cls)
    for attr_k, attr_v in src_layer.__dict__.items():
        if isinstance(attr_v, torch.Tensor):
            dst.__dict__[attr_k] = _clone_tensor(attr_v)
        elif isinstance(attr_v, dict):
            dst.__dict__[attr_k] = {
                dk: (_clone_tensor(dv) if isinstance(dv, torch.Tensor) else dv)
                for dk, dv in attr_v.items()
            }
        elif isinstance(attr_v, list):
            dst.__dict__[attr_k] = [
                (_clone_tensor(item) if isinstance(item, torch.Tensor) else item)
                for item in attr_v
            ]
        else:
            dst.__dict__[attr_k] = attr_v

    if hasattr(dst, "record_past"):
        dst.record_past = False
    if device is not None:
        if getattr(dst, "device", None) is not None:
            dst.device = device
        if hasattr(dst, "_sliding_window_tensor") and isinstance(dst._sliding_window_tensor, torch.Tensor):
            dst._sliding_window_tensor = torch.full(
                (),
                int(dst.sliding_window),
                dtype=torch.long,
                device=device,
            )
    return dst


def reconcile_inkling_cache_for_loop_passes(
    cache: Any,
    text_config: Any,
    target_loop_passes: int | None = None,
    *,
    device: torch.device | str | None = None,
) -> Any:
    """Reconcile `DynamicCache.layers` across `1 / 3 / 6` `Inkling2Loop` passes without retrograde amnesia."""
    _pkg.upgrade_inkling_cache_inplace(cache, text_config, device=device)
    if target_loop_passes is None or cache is None or not hasattr(cache, "layers"):
        return cache
    if isinstance(target_loop_passes, bool) or int(target_loop_passes) < 1:
        raise ValueError(f"target_loop_passes must be an integer >= 1, got {target_loop_passes!r}")

    target_passes = int(target_loop_passes)
    n_layers = int(text_config.num_hidden_layers)
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    loop_layers = loop_end - loop_start
    base_passes = max(1, int(text_config.loop_num_passes))
    if loop_layers <= 0 or len(cache.layers) < n_layers:
        return cache

    extra_layers = len(cache.layers) - n_layers
    if extra_layers % loop_layers != 0:
        raise ValueError(
            f"DynamicCache has {len(cache.layers)} layers, incompatible with "
            f"num_hidden_layers={n_layers} and loop_layers={loop_layers}"
        )
    current_allocated_passes = 1 + (extra_layers // loop_layers)
    dev = torch.device(device) if device is not None else None

    if target_passes > current_allocated_passes:
        for p in range(current_allocated_passes, target_passes):
            donor_p = p % current_allocated_passes
            for offset in range(loop_layers):
                donor_idx = _loop_pass_cache_layer_idx(
                    donor_p,
                    offset,
                    n_layers=n_layers,
                    loop_start=loop_start,
                    loop_layers=loop_layers,
                )
                cache.layers.append(_clone_inkling_cache_layer(cache.layers[donor_idx], device=dev))
        return cache

    desired_passes = max(base_passes, target_passes)
    desired_len = n_layers + loop_layers * (desired_passes - 1)
    if len(cache.layers) > desired_len:
        del cache.layers[desired_len:]
    return cache


def sync_unvisited_loop_pass_caches(
    cache: Any,
    text_config: Any,
    *,
    source_pass: int = 0,
    target_passes: Sequence[int] = (1, 2),
) -> None:
    """Synchronize newly-appended `keys`, `values`, SWA rings, `cumulative_length`, and `conv_states`
    from `source_pass` into unvisited `target_passes` so `layers[24..47]` stay `seq_len`-aligned after `1`-pass steps."""
    if cache is None or not hasattr(cache, "layers"):
        return
    n_layers = int(text_config.num_hidden_layers)
    loop_start = int(text_config.loop_layer_index_start)
    loop_end = int(text_config.loop_layer_index_end)
    loop_layers = loop_end - loop_start
    if loop_layers <= 0 or len(cache.layers) < n_layers:
        return

    src_p = int(source_pass)
    if src_p < 0 or _loop_pass_cache_layer_idx(
        src_p, loop_layers - 1, n_layers=n_layers, loop_start=loop_start, loop_layers=loop_layers
    ) >= len(cache.layers):
        raise ValueError(f"source_pass={src_p} is outside allocated cache layers ({len(cache.layers)})")

    for tp_raw in target_passes:
        tp = int(tp_raw)
        if tp == src_p or tp < 0:
            continue
        if _loop_pass_cache_layer_idx(
            tp, loop_layers - 1, n_layers=n_layers, loop_start=loop_start, loop_layers=loop_layers
        ) >= len(cache.layers):
            continue

        for offset in range(loop_layers):
            src = cache.layers[
                _loop_pass_cache_layer_idx(
                    src_p, offset, n_layers=n_layers, loop_start=loop_start, loop_layers=loop_layers
                )
            ]
            dst = cache.layers[
                _loop_pass_cache_layer_idx(
                    tp, offset, n_layers=n_layers, loop_start=loop_start, loop_layers=loop_layers
                )
            ]
            src_seq = int(src.get_seq_length())
            dst_seq = int(dst.get_seq_length())
            delta = src_seq - dst_seq

            if getattr(src, "is_initialized", False) and src.keys is not None and src.values is not None:
                tgt_dev = getattr(dst, "device", None) or src.keys.device
                if (
                    not getattr(dst, "is_initialized", False)
                    or dst.keys is None
                    or dst.values is None
                    or dst_seq == 0
                    or delta < 0
                ):
                    dst.keys = src.keys.detach().to(device=tgt_dev).contiguous().clone()
                    dst.values = src.values.detach().to(device=tgt_dev).contiguous().clone()
                    dst.is_initialized = True
                    dst.device = tgt_dev
                    if hasattr(src, "dtype"):
                        dst.dtype = src.dtype
                    if getattr(dst, "is_sliding", False):
                        dst.cumulative_length = int(getattr(src, "cumulative_length", src_seq))
                elif delta > 0:
                    if getattr(dst, "is_sliding", False):
                        src_ring = int(src.keys.shape[-2])
                        max_ring = max(1, int(dst.sliding_window) - 1)
                        if delta >= src_ring or delta >= max_ring:
                            dst.keys = src.keys.detach().to(device=tgt_dev).contiguous().clone()
                            dst.values = src.values.detach().to(device=tgt_dev).contiguous().clone()
                        else:
                            k_tail = src.keys[:, :, -delta:, :].detach().to(device=tgt_dev)
                            v_tail = src.values[:, :, -delta:, :].detach().to(device=tgt_dev)
                            full_k = torch.cat([dst.keys, k_tail], dim=-2)
                            full_v = torch.cat([dst.values, v_tail], dim=-2)
                            if not getattr(dst, "record_past", False) and int(full_k.shape[-2]) > max_ring:
                                dst.keys = full_k[:, :, -max_ring:, :].contiguous().clone()
                                dst.values = full_v[:, :, -max_ring:, :].contiguous().clone()
                            else:
                                dst.keys = full_k.contiguous().clone()
                                dst.values = full_v.contiguous().clone()
                        dst.cumulative_length = int(getattr(src, "cumulative_length", src_seq))
                    else:
                        k_tail = src.keys[:, :, dst_seq:src_seq, :].detach().to(device=tgt_dev).contiguous().clone()
                        v_tail = src.values[:, :, dst_seq:src_seq, :].detach().to(device=tgt_dev).contiguous().clone()
                        dst.keys = torch.cat([dst.keys[:, :, :dst_seq, :], k_tail], dim=-2)
                        dst.values = torch.cat([dst.values[:, :, :dst_seq, :], v_tail], dim=-2)

            if hasattr(src, "conv_states") and hasattr(dst, "conv_states"):
                n_states = int(getattr(src, "number_of_states", len(src.conv_states)))
                for s_idx in range(n_states):
                    s_init = bool(src.is_conv_states_initialized.get(s_idx, False))
                    s_tensor = src.conv_states.get(s_idx)
                    if not s_init or s_tensor is None:
                        continue
                    k_sz = int(src.conv_kernel_size.get(s_idx) or s_tensor.shape[-1])
                    d_init = bool(dst.is_conv_states_initialized.get(s_idx, False))
                    d_tensor = dst.conv_states.get(s_idx)
                    tgt_dev = (
                        d_tensor.device
                        if isinstance(d_tensor, torch.Tensor)
                        else (getattr(dst, "device", None) or s_tensor.device)
                    )
                    dst.is_conv_states_initialized[s_idx] = True
                    dst.has_previous_state[s_idx] = bool(src.has_previous_state.get(s_idx, True))
                    dst.conv_kernel_size[s_idx] = src.conv_kernel_size.get(s_idx, k_sz)
                    if not d_init or d_tensor is None or d_tensor.shape != s_tensor.shape or delta < 0 or delta >= k_sz:
                        if delta != 0 or not d_init or d_tensor is None:
                            if (
                                isinstance(d_tensor, torch.Tensor)
                                and d_tensor.shape == s_tensor.shape
                                and d_tensor.device == tgt_dev
                            ):
                                d_tensor.copy_(s_tensor.detach().to(device=tgt_dev))
                            else:
                                dst.conv_states[s_idx] = s_tensor.detach().to(device=tgt_dev).contiguous().clone()
                    elif delta > 0:
                        merged = torch.cat(
                            [
                                d_tensor[..., delta:],
                                s_tensor[..., -delta:].detach().to(device=tgt_dev, dtype=d_tensor.dtype),
                            ],
                            dim=-1,
                        )
                        d_tensor.copy_(merged)


def apply_1pass_clock4_exit_polarity(vec: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """Delegate to canonical `CLOCK4` Pass-2 exit-polarity latch in `worker_common.inkling_loop_pass`."""
    return _pkg.apply_1pass_clock4_exit_polarity(vec, **kwargs)
