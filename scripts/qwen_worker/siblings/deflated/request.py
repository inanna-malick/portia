"""Validate the sibling request, prefix/lane KV options, grammar spec, and whitening/pin basis."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from worker_common.deflation import compute_sigma_factors
from .. import deflated as _pkg
from .prefix_and_pin import _PinRequestSpec


@dataclass(frozen=True, slots=True)
class _SiblingPlan:
    layers: Any
    prefill_bank: Any
    decode_bank: Any
    dev: torch.device
    d_model: int
    q_turn: dict[str, Any]
    prompt_ids: list[int]
    prefix_kv_slot: str | None
    prefix_spans: list[tuple[str, list[int]]]
    persist_lane_kv_slots: tuple[str | None, ...]
    grammar_spec: Any
    phase: str | None
    pin_spec: _PinRequestSpec
    explicit_pin_requested: bool
    capture_layers: list[int]
    stop_ids: tuple[int, ...]
    stop_set: frozenset[int]
    temperature: float
    top_p: float
    min_p: float
    max_new_tokens: int
    seed_base: int
    k_siblings: int
    total_lanes: int
    lane_is_ref: list[bool]
    include_unperturbed_ref: bool
    capture_residual: bool
    capture_post_eos: bool
    execution_mode: str
    arm: str
    hook_point: str
    gamma: float
    site_layer: int
    stem_lo: int
    stem_hi: int
    mu_bg: torch.Tensor
    keep_mask: torch.Tensor
    q_prior: torch.Tensor
    sigma_inv_sqrt: torch.Tensor | None
    sigma_sqrt: torch.Tensor | None
    sigma_inv_is_identity: bool
    spike_clip: float | None
    rank_tol: float
    explicit_rank_mask: list[bool] | None


def _prepare_siblings(engine: Any, req: dict[str, Any]) -> _SiblingPlan:
    layers = _pkg.unwrap_text_backbone(engine.model).layers
    num_layers = len(layers)
    d_model = int(engine.d_model)
    dev = engine.device

    k_siblings = int(req.get("k_siblings", req.get("num_siblings", 4)))
    if not 1 <= k_siblings <= _pkg.MAX_QWEN_DEFLATED_SIBLINGS:
        raise ValueError(f"k_siblings ({k_siblings}) must lie in 1..={_pkg.MAX_QWEN_DEFLATED_SIBLINGS}")
    include_unperturbed_ref = bool(req.get("include_unperturbed_reference", False))
    default_stem = int(req.get("stem_tokens", 32))
    if not 1 <= default_stem <= _pkg.MAX_QWEN_STEM_TOKENS:
        raise ValueError(f"stem_tokens ({default_stem}) must lie in 1..={_pkg.MAX_QWEN_STEM_TOKENS}")

    raw_arm = req.get("arm")
    if isinstance(raw_arm, str) and raw_arm.strip().lower() == "stock_unperturbed":
        arm, gamma = _pkg.DiscoveryArm.RANDOM.value, 0.0
    else:
        arm, gamma = _pkg.validate_discovery_arm_and_gamma(raw_arm, req.get("gamma"))

    q_turn = req.get("qwen_turn")
    if not isinstance(q_turn, dict):
        raise ValueError("Qwen generate_deflated_siblings requires a 'qwen_turn' object")

    raw_kv_slot = q_turn.get("kv_slot", req.get("kv_slot"))
    if raw_kv_slot is not None and str(raw_kv_slot).strip():
        norm_slot = _pkg._normalize_kv_slot_id(raw_kv_slot)
        slots = getattr(engine, "_kv_slots", None) or {}
        if norm_slot in slots and hasattr(engine, "_assert_slot_not_poisoned"):
            engine._assert_slot_not_poisoned(slots[norm_slot], norm_slot)

    raw_prefix_slot = q_turn.get("prefix_kv_slot", req.get("prefix_kv_slot"))
    prefix_kv_slot = (
        _pkg._normalize_kv_slot_id(raw_prefix_slot)
        if raw_prefix_slot is not None and str(raw_prefix_slot).strip()
        else None
    )

    raw_prefix_spans = q_turn.get("prefix_spans") or req.get("prefix_spans") or []
    if not isinstance(raw_prefix_spans, list):
        raise ValueError("qwen_turn.prefix_spans must be a list of {bank, token_ids} objects")
    prefix_spans: list[tuple[str, list[int]]] = []
    for sp_idx, sp in enumerate(raw_prefix_spans):
        if not isinstance(sp, dict):
            raise ValueError(f"qwen_turn.prefix_spans[{sp_idx}] must be an object")
        sp_bank = str(sp.get("bank") or "Base")
        sp_tids = sp.get("token_ids")
        if not isinstance(sp_tids, list) or not sp_tids:
            raise ValueError(f"qwen_turn.prefix_spans[{sp_idx}].token_ids must be a non-empty list")
        prefix_spans.append((sp_bank, [int(t) for t in sp_tids]))

    raw_prompt_ids = q_turn.get("prompt_token_ids")
    if raw_prompt_ids is None and "prompt_text" in q_turn:
        raw_prompt_ids = engine.tokenizer.encode(str(q_turn["prompt_text"]), add_special_tokens=False)
    if not isinstance(raw_prompt_ids, list) or len(raw_prompt_ids) < 1:
        raise ValueError("qwen_turn.prompt_token_ids must be a non-empty list of token IDs")
    prompt_ids = [int(t) for t in raw_prompt_ids]

    max_new_tokens = int(q_turn.get("max_new_tokens", req.get("max_tokens", 192)))
    if max_new_tokens < 1:
        raise ValueError(f"qwen_turn.max_new_tokens ({max_new_tokens}) must be >= 1")
    temperature = float(q_turn.get("temperature", req.get("temperature", 0.0)))
    if not _pkg.math.isfinite(temperature) or temperature < 0.0:
        raise ValueError(f"qwen_turn.temperature ({temperature}) must be finite and >= 0.0")
    raw_top_p = q_turn.get("top_p", req.get("top_p", 1.0))
    top_p = 1.0 if raw_top_p is None else float(raw_top_p)
    if not _pkg.math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError(f"qwen_turn.top_p ({top_p}) must be finite and in (0.0, 1.0]")
    raw_min_p = q_turn.get("min_p", req.get("min_p", 0.0))
    min_p = 0.0 if raw_min_p is None else float(raw_min_p)
    if not _pkg.math.isfinite(min_p) or not (0.0 <= min_p <= 1.0):
        raise ValueError(f"qwen_turn.min_p ({min_p}) must be finite and in [0.0, 1.0]")

    if req.get("seed_base") is not None:
        seed_base = int(req["seed_base"])
    elif q_turn.get("seed") is not None:
        seed_base = int(q_turn["seed"])
    elif q_turn.get("seed_base") is not None:
        seed_base = int(q_turn["seed_base"])
    elif req.get("seed") is not None:
        seed_base = int(req["seed"])
    else:
        seed_base = 20261126

    stop_ids = tuple(_pkg._resolve_stop_ids(engine, q_turn.get("stop_token_ids")))
    stop_set = frozenset(stop_ids)
    turn_bank = q_turn.get("bank", "Base")
    prefill_bank = q_turn.get("prefill_bank", turn_bank)
    decode_bank = q_turn.get("decode_bank", turn_bank)

    raw_phase = q_turn.get("phase", req.get("phase"))
    phase = str(raw_phase).strip() if raw_phase is not None and str(raw_phase).strip() else None
    if phase is not None and phase not in ("ThinkingBody", "ModeLabel", "PlanBody", "PayloadBody"):
        raise ValueError(f"Unsupported qwen_turn.phase {phase!r}")

    grammar_spec = q_turn.get("grammar_spec", req.get("grammar_spec"))
    if _pkg._is_unconstrained_grammar_spec(grammar_spec):
        grammar_spec = None

    capture_layers = sorted(dict.fromkeys(int(l) for l in (q_turn.get("capture_layers") or [])))
    for lid in capture_layers:
        if not 0 <= lid < num_layers:
            raise ValueError(f"qwen_turn.capture_layers index ({lid}) out of range 0..{num_layers}")
    capture_residual = bool(q_turn.get("capture_residual", False))
    capture_post_eos = bool(
        q_turn.get(
            "record_post_eos_final_forward",
            q_turn.get("capture_post_eos_forward", q_turn.get("capture_post_eos", False)),
        )
    )
    execution_mode = str(q_turn.get("execution_mode", req.get("execution_mode", "batched"))).strip().lower()
    if execution_mode not in ("batched", "serial"):
        raise ValueError(f"Unsupported execution_mode {execution_mode!r}; expected 'batched' or 'serial'")

    req_hook_override = req.get("hook_point") if "hook_point" in req else req.get("feature_tap")
    site_raw = req.get("intervention_site", q_turn.get("intervention_site"))
    site_layer, stem_lo, stem_hi, hook_point = _pkg._parse_intervention_site(
        site_raw,
        default_stem_tokens=default_stem,
        num_layers=num_layers,
        req_hook_override=req_hook_override,
    )

    # Resolve optional whitener / prior basis reference by path or CAS blob SHA (never inline float arrays):
    w_ref = req.get("whitener_ref") or req.get("whitener_spec")
    mu_bg = _pkg.torch.zeros((d_model,), dtype=_pkg.torch.float64, device=dev)
    sigma_inv_sqrt: torch.Tensor | None = None
    sigma_sqrt: torch.Tensor | None = None
    sigma_inv_is_identity = True
    keep_mask = _pkg.build_retained_keep_mask(d_model, device=dev)
    q_prior = _pkg.torch.empty((d_model, 0), dtype=_pkg.torch.float64, device=dev)

    if isinstance(w_ref, dict):
        st_path = w_ref.get("safetensors_path")
        blob_sha = w_ref.get("blob_sha256")
        if (st_path is None or not str(st_path).strip()) and blob_sha is not None and str(blob_sha).strip():
            blob_store = getattr(engine, "blob_store", None)
            if blob_store is None:
                raise ValueError("whitener_ref.blob_sha256 requires an active BlobStore when safetensors_path is omitted")
            st_path = blob_store.require_path(str(blob_sha).strip())
        exp_sha = w_ref.get("sha256") or w_ref.get("artifact_sha256") or blob_sha
        spec_sha16 = w_ref.get("spec_sha16")
        raw_outliers = w_ref.get("outlier_coords")
        raw_retained = w_ref.get("retained_coords")
        has_override_mask = raw_outliers is not None or raw_retained is not None
        if has_override_mask:
            keep_mask = _pkg.build_retained_keep_mask(
                d_model, outlier_coords=raw_outliers, retained_coords=raw_retained, device=dev
            )
        if st_path is not None and str(st_path).strip():
            cached = _pkg.load_deflation_safetensors_cached(
                st_path,
                spec_sha16=spec_sha16,
                expected_sha256=exp_sha,
                d_model=d_model,
            )
            if cached.mu_bg is not None:
                mu_bg = cached.mu_bg.to(device=dev, dtype=_pkg.torch.float64)
            if cached.retained_mask is not None and not has_override_mask:
                keep_mask = cached.retained_mask.to(device=dev, dtype=_pkg.torch.float64)
            if cached.sigma_inv_sqrt is not None:
                sigma_inv_sqrt = cached.sigma_inv_sqrt.to(device=dev, dtype=_pkg.torch.float64)
            if cached.sigma_sqrt is not None:
                sigma_sqrt = cached.sigma_sqrt.to(device=dev, dtype=_pkg.torch.float64)
            sigma_inv_is_identity = cached.sigma_inv_is_identity
            cached_mask = (
                cached.factor_keep_mask.to(device=dev, dtype=_pkg.torch.float64)
                if cached.factor_keep_mask is not None
                else _pkg.build_retained_keep_mask(d_model, device=dev)
            )
            if not sigma_inv_is_identity and not bool(_pkg.torch.equal(keep_mask > 0.5, cached_mask > 0.5)):
                if cached.sigma_inv is not None:
                    prec_src = cached.sigma_inv.to(device=dev, dtype=_pkg.torch.float64)
                    sigma_inv_sqrt, sigma_sqrt, sigma_inv_is_identity = compute_sigma_factors(
                        prec_src, keep_mask=keep_mask
                    )
                elif cached.sigma_inv_sqrt is not None:
                    w0 = cached.sigma_inv_sqrt.to(device=dev, dtype=_pkg.torch.float64)
                    prec_src = (w0 * w0) if w0.ndim == 1 else (w0.T @ w0)
                    sigma_inv_sqrt, sigma_sqrt, sigma_inv_is_identity = compute_sigma_factors(
                        prec_src, keep_mask=keep_mask
                    )
            if int(cached.basis.shape[0]) > 0:
                valid_prior_rows = [
                    cached.basis[i]
                    for i in range(int(cached.basis.shape[0]))
                    if (not cached.rank_valid_mask or cached.rank_valid_mask[i])
                ]
                if valid_prior_rows:
                    q_prior, _ = _pkg.orthonormalize_rows_cgs2(
                        _pkg.torch.stack(valid_prior_rows, dim=0).to(device=dev, dtype=_pkg.torch.float64),
                        keep_mask=keep_mask,
                    )

    spike_clip = req.get("trim_rms_clip", None)
    rank_tol = float(req.get("rank_tol", 1e-8))

    raw_explicit_mask = (
        req.get("rank_valid_mask")
        if req.get("rank_valid_mask") is not None
        else q_turn.get("rank_valid_mask")
    )
    explicit_rank_mask: list[bool] | None = None
    if raw_explicit_mask is not None:
        if not isinstance(raw_explicit_mask, (list, tuple)) or len(raw_explicit_mask) != k_siblings:
            raise ValueError(
                f"rank_valid_mask length ({len(raw_explicit_mask) if isinstance(raw_explicit_mask, (list, tuple)) else 'invalid'}) != k_siblings ({k_siblings})"
            )
        explicit_rank_mask = [bool(x) for x in raw_explicit_mask]

    total_lanes = (1 if include_unperturbed_ref else 0) + k_siblings
    lane_is_ref: list[bool] = [include_unperturbed_ref and (idx == 0) for idx in range(total_lanes)]

    raw_persist = q_turn.get("persist_lane_kv_slots", req.get("persist_lane_kv_slots"))
    persist_lane_kv_slots: tuple[str | None, ...] = ()
    if raw_persist is not None:
        if not isinstance(raw_persist, (list, tuple)) or len(raw_persist) != total_lanes:
            raise ValueError(
                f"persist_lane_kv_slots length must equal total_lanes ({total_lanes})"
            )
        seen_dst: set[str] = set()
        norm_list: list[str | None] = []
        for dst in raw_persist:
            if dst is None or not str(dst).strip():
                norm_list.append(None)
                continue
            nd = _pkg._normalize_kv_slot_id(dst)
            if nd == prefix_kv_slot:
                raise ValueError(f"persist_lane_kv_slots cannot overwrite prefix_kv_slot {nd!r}")
            if nd in seen_dst:
                raise ValueError(f"Duplicate slot {nd!r} in persist_lane_kv_slots")
            seen_dst.add(nd)
            norm_list.append(nd)
        persist_lane_kv_slots = tuple(norm_list)

    explicit_pin_requested = any(
        k in req and req[k] is not None and req[k] is not False
        for k in ("pin_token_indices", "pin_subspace")
    ) or any(
        k in q_turn and q_turn[k] is not None and q_turn[k] is not False
        for k in ("pin_token_indices", "pin_subspace")
    )
    pin_spec = _pkg._resolve_pin_spec(
        req,
        q_turn,
        prefill_bank=prefill_bank,
        decode_bank=decode_bank,
        prefix_spans=prefix_spans,
    )

    return _SiblingPlan(
        layers=layers,
        prefill_bank=prefill_bank,
        decode_bank=decode_bank,
        dev=dev,
        d_model=d_model,
        q_turn=q_turn,
        prompt_ids=prompt_ids,
        prefix_kv_slot=prefix_kv_slot,
        prefix_spans=prefix_spans,
        persist_lane_kv_slots=persist_lane_kv_slots,
        grammar_spec=grammar_spec,
        phase=phase,
        pin_spec=pin_spec,
        explicit_pin_requested=explicit_pin_requested,
        capture_layers=capture_layers,
        stop_ids=stop_ids,
        stop_set=stop_set,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        max_new_tokens=max_new_tokens,
        seed_base=seed_base,
        k_siblings=k_siblings,
        total_lanes=total_lanes,
        lane_is_ref=lane_is_ref,
        include_unperturbed_ref=include_unperturbed_ref,
        capture_residual=capture_residual,
        capture_post_eos=capture_post_eos,
        execution_mode=execution_mode,
        arm=arm,
        hook_point=hook_point,
        gamma=gamma,
        site_layer=site_layer,
        stem_lo=stem_lo,
        stem_hi=stem_hi,
        mu_bg=mu_bg,
        keep_mask=keep_mask,
        q_prior=q_prior,
        sigma_inv_sqrt=sigma_inv_sqrt,
        sigma_sqrt=sigma_sqrt,
        sigma_inv_is_identity=sigma_inv_is_identity,
        spike_clip=spike_clip,
        rank_tol=rank_tol,
        explicit_rank_mask=explicit_rank_mask,
    )
