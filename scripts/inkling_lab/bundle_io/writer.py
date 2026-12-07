from __future__ import annotations

from .. import bundle_io as _pkg
from . import (
    AnchorRecord,
    Any,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    Mapping,
    Path,
    Sequence,
    json,
    pa,
    torch,
)


def _assert_zero_float_vector_columns(
    schema: pa.Schema, filename: str, *, allow_top8_weights: bool = False
) -> None:
    """Enforce `0` `FLOAT[D]` vector columns in Parquet (`exo_v2_3 §1` Non-Negotiable Invariant #2)."""
    for field in schema:
        ftype = field.type
        if pa.types.is_list(ftype) or pa.types.is_large_list(ftype) or pa.types.is_fixed_size_list(ftype):
            val_type = ftype.value_type
            if pa.types.is_floating(val_type):
                if (
                    allow_top8_weights
                    and field.name == "top8_weights"
                    and pa.types.is_fixed_size_list(ftype)
                    and ftype.list_size == _pkg.TOP_K_EXPERTS_FIXED_WIDTH
                ):
                    continue
                raise ValueError(
                    f"Forbidden float-vector column {field.name!r} ({ftype}) in {filename}: "
                    "all hidden-state float vectors must reside in states.safetensors"
                )


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    txt = str(val)
    return txt if txt != "" else None


def _coerce_anchor_dict(rec: AnchorRecord | Mapping[str, Any]) -> dict[str, Any]:
    raw = (
        dict(rec)
        if isinstance(rec, Mapping)
        else {
            "anchor_id": rec.anchor_id,
            "parent_anchor_id": rec.parent_anchor_id,
            "run_id": rec.run_id,
            "task_id": rec.task_id,
            "arm": rec.arm,
            "habitat": rec.habitat,
            "actor_id": rec.actor_id,
            "role_stance": rec.role_stance,
            "turn_seq": rec.turn_seq,
            "anchor_kind": rec.anchor_kind,
            "tok_idx": rec.tok_idx,
            "channel": rec.channel,
            "exit_code": rec.exit_code,
            "mutated": rec.mutated,
            "bounced": rec.bounced,
            "kv_tokens": rec.kv_tokens,
            "orient_entropy_nats": rec.orient_entropy_nats,
            "opcode_margin_logits": rec.opcode_margin_logits,
            "v41_whitened_max_lag4_cos": rec.v41_whitened_max_lag4_cos,
            "h0_pass": rec.h0_pass,
            "payload_preview": rec.payload_preview,
            "obs_preview": rec.obs_preview,
            "actor_path": rec.actor_path,
            "route_score_domain": rec.route_score_domain,
            "emitted_token_id": rec.emitted_token_id,
            "phenomenon_tag": rec.phenomenon_tag,
            "repo_slug": rec.repo_slug,
            "trajectory_role": rec.trajectory_role,
            "capture_provenance": rec.capture_provenance,
        }
    )
    provenance = raw.get("capture_provenance")
    if isinstance(provenance, str):
        provenance = json.loads(provenance)
    aid = int(raw["anchor_id"])
    pid_raw = raw.get("parent_anchor_id")
    pid = None if pid_raw is None else int(pid_raw)
    if pid is not None and pid == aid:
        raise ValueError(f"anchor_id={aid} cannot have self-referential parent_anchor_id={pid}")
    run_id_val = raw.get("run_id")
    if run_id_val is None or str(run_id_val) == "":
        run_id_val = raw.get("episode_id") or "default"
    raw_arm = raw.get("arm")
    arm_raw = "stock" if raw_arm is None or str(raw_arm).strip() == "" else str(raw_arm)
    return {
        "anchor_id": aid,
        "capture_provenance": (json.dumps(provenance, allow_nan=False, sort_keys=True) if provenance is not None else None),
        "parent_anchor_id": pid,
        "run_id": str(run_id_val),
        "task_id": str(raw["task_id"]),
        "arm": _pkg.normalize_arm_name(arm_raw),
        "habitat": str(raw.get("habitat") if raw.get("habitat") is not None else "swe"),
        "actor_id": str(raw.get("actor_id") or "root"),
        "role_stance": str(raw.get("role_stance") or "implementer"),
        "turn_seq": int(raw.get("turn_seq", raw.get("turn_id", 0))),
        "anchor_kind": _pkg.normalize_anchor_kind(str(raw.get("anchor_kind") or "cot_end_handoff")),
        "tok_idx": int(raw.get("tok_idx", 0)),
        "channel": str(raw.get("channel") or "content_text"),
        "exit_code": None if raw.get("exit_code") is None else int(raw["exit_code"]),
        "mutated": None if raw.get("mutated") is None else bool(raw["mutated"]),
        "bounced": bool(raw.get("bounced", False)),
        "kv_tokens": int(raw.get("kv_tokens", 0)),
        "orient_entropy_nats": (
            None if raw.get("orient_entropy_nats") is None else float(raw["orient_entropy_nats"])
        ),
        "opcode_margin_logits": (
            None if raw.get("opcode_margin_logits") is None else float(raw["opcode_margin_logits"])
        ),
        "v41_whitened_max_lag4_cos": (
            None
            if raw.get("v41_whitened_max_lag4_cos") is None
            else float(raw["v41_whitened_max_lag4_cos"])
        ),
        "h0_pass": None if raw.get("h0_pass") is None else bool(raw["h0_pass"]),
        "payload_preview": str(raw.get("payload_preview") or ""),
        "obs_preview": str(raw.get("obs_preview") or ""),
        "actor_path": _pkg._opt_str(raw.get("actor_path")),
        "route_score_domain": _pkg._opt_str(raw.get("route_score_domain")),
        "emitted_token_id": (
            None if raw.get("emitted_token_id") is None else int(raw["emitted_token_id"])
        ),
        "phenomenon_tag": _pkg._opt_str(raw.get("phenomenon_tag")),
        "repo_slug": _pkg.normalize_repo_slug(raw.get("repo_slug")),
        "trajectory_role": _pkg.normalize_trajectory_role(raw.get("trajectory_role")),
    }


def _coerce_bool_presence_mask(
    raw_mask: Sequence[bool] | torch.Tensor | None,
    n_anchors: int,
    has_tensor: bool,
    mask_name: str,
) -> torch.Tensor | None:
    if raw_mask is None:
        return None
    if isinstance(raw_mask, torch.Tensor):
        if raw_mask.dtype != torch.bool or raw_mask.ndim != 1:
            raise ValueError(f"{mask_name} tensor must be 1D torch.bool, got {raw_mask.dtype} {tuple(raw_mask.shape)}")
        mask_t = raw_mask.detach().cpu().contiguous()
    else:
        mask_t = torch.tensor([bool(x) for x in raw_mask], dtype=torch.bool)
    if int(mask_t.shape[0]) != n_anchors:
        raise ValueError(f"{mask_name} length ({int(mask_t.shape[0])}) != n_anchors ({n_anchors})")
    if not has_tensor and bool(mask_t.any().item()):
        raise ValueError(f"{mask_name} has True entries while corresponding tensor is None")
    return mask_t


from .captured_lm_head import merge_slab_captured_lm_head, normalize_captured_lm_head_pair


def _write_unified_bundle_unlocked(
    root_dir: Path,
    *,
    anchors: Sequence[AnchorRecord | Mapping[str, Any]],
    mlp_in: torch.Tensor,
    resid_post: torch.Tensor,
    site_visits: Sequence[int] | torch.Tensor,
    h_final: torch.Tensor | None = None,
    h_final_present: Sequence[bool] | torch.Tensor | None = None,
    final_input_alpha: torch.Tensor | None = None,
    final_input_alpha_present: Sequence[bool] | torch.Tensor | None = None,
    captured_lm_head_token_ids: Sequence[int] | torch.Tensor | None = None,
    captured_lm_head_rows: torch.Tensor | None = None,
    expert_fires: Sequence[ExpertFireRecord | Mapping[str, Any]] = (),
    attn_spans: Sequence[AttnSpanRecord | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, str] | None = None,
) -> BundlePaths:
    norm_anchors = [_pkg._coerce_anchor_dict(a) for a in anchors]
    n_anchors = len(norm_anchors)
    for expected_id, row in enumerate(norm_anchors):
        if row["anchor_id"] != expected_id:
            raise ValueError(
                f"anchors[{expected_id}].anchor_id={row['anchor_id']} must equal contiguous row index {expected_id}"
            )
        pid = row["parent_anchor_id"]
        if pid is not None and not 0 <= pid < n_anchors:
            raise ValueError(
                f"anchor_id={expected_id} has out-of-bounds parent_anchor_id={pid} (n_anchors={n_anchors})"
            )

    if isinstance(site_visits, torch.Tensor):
        sv_tensor = site_visits.detach().cpu().to(torch.int16).contiguous()
    else:
        sv_tensor = torch.tensor([int(v) for v in site_visits], dtype=torch.int16)
    if sv_tensor.ndim != 1:
        raise ValueError(f"site_visits must be 1D, got {tuple(sv_tensor.shape)}")
    sv_list = [int(v) for v in sv_tensor.tolist()]
    n_sites = int(sv_tensor.shape[0])
    if n_sites == 0 and any(
        r["anchor_kind"] in ("k_div", "k_div_pre_cursor") or r["trajectory_role"] != "primary"
        for r in norm_anchors
    ):
        raise ValueError("k_div and counterfactual rows require n_sites >= 1 captured hidden states")

    if mlp_in.ndim != 3 or resid_post.ndim != 3:
        raise ValueError(
            f"mlp_in {tuple(mlp_in.shape)} and resid_post {tuple(resid_post.shape)} must be 3D [N_anchors, n_sites, D]"
        )
    if tuple(mlp_in.shape) != tuple(resid_post.shape):
        raise ValueError(
            f"mlp_in shape {tuple(mlp_in.shape)} != resid_post shape {tuple(resid_post.shape)}"
        )
    if int(mlp_in.shape[0]) != n_anchors or int(mlp_in.shape[1]) != n_sites:
        raise ValueError(
            f"states shape {tuple(mlp_in.shape)} incompatible with (n_anchors={n_anchors}, n_sites={n_sites})"
        )
    hidden_size = int(mlp_in.shape[2])
    if hidden_size < 1:
        raise ValueError("hidden_size D must be >= 1")
    if n_anchors > 0 and (
        not torch.isfinite(mlp_in.float()).all() or not torch.isfinite(resid_post.float()).all()
    ):
        raise ValueError("mlp_in and resid_post must contain strictly finite values")

    hf_mask = _pkg._coerce_bool_presence_mask(
        h_final_present, n_anchors, h_final is not None, "h_final_present"
    )
    hf_tensor: torch.Tensor | None = None
    if h_final is not None:
        if h_final.ndim != 2 or tuple(int(x) for x in h_final.shape) != (n_anchors, hidden_size):
            raise ValueError(
                f"h_final shape {tuple(h_final.shape)} incompatible with (n_anchors={n_anchors}, hidden_size={hidden_size})"
            )
        if n_anchors > 0 and not torch.isfinite(h_final.float()).all():
            raise ValueError("h_final must contain strictly finite values")
        hf_tensor = h_final.detach().cpu().to(torch.bfloat16).contiguous()
        if hf_mask is not None and not bool(hf_mask.all().item()):
            hf_tensor = torch.where(hf_mask.unsqueeze(-1), hf_tensor, torch.zeros_like(hf_tensor))

    alpha_mask = _pkg._coerce_bool_presence_mask(
        final_input_alpha_present, n_anchors, final_input_alpha is not None, "final_input_alpha_present"
    )
    alpha_tensor: torch.Tensor | None = None
    if final_input_alpha is not None:
        if final_input_alpha.ndim not in (1, 2) or int(final_input_alpha.shape[0]) != n_anchors:
            raise ValueError(
                f"final_input_alpha shape {tuple(final_input_alpha.shape)} incompatible with n_anchors={n_anchors}"
            )
        if final_input_alpha.ndim == 2 and int(final_input_alpha.shape[1]) not in (1, 5):
            raise ValueError(
                f"final_input_alpha cols {int(final_input_alpha.shape[1])} must be 1 or 5"
            )
        if n_anchors > 0 and not torch.isfinite(final_input_alpha.float()).all():
            raise ValueError("final_input_alpha must contain strictly finite values")
        alpha_tensor = final_input_alpha.detach().cpu().to(torch.bfloat16).contiguous()
        if alpha_mask is not None and not bool(alpha_mask.all().item()):
            m_view = alpha_mask if alpha_tensor.ndim == 1 else alpha_mask.unsqueeze(-1)
            alpha_tensor = torch.where(m_view, alpha_tensor, torch.zeros_like(alpha_tensor))

    anchors_cols = {
        field.name: [row[field.name] for row in norm_anchors]
        for field in _pkg.ANCHORS_ARROW_SCHEMA
    }
    anchors_table = pa.Table.from_pydict(anchors_cols, schema=_pkg.ANCHORS_ARROW_SCHEMA)
    _pkg._assert_zero_float_vector_columns(anchors_table.schema, _pkg.ANCHORS_FILENAME)

    ef_anchor_ids: list[int] = []
    ef_visits: list[int] = []
    ef_layers: list[int] = []
    ef_top8_ids: list[list[int]] = []
    ef_top8_weights: list[list[float]] = []
    for ef in expert_fires:
        if isinstance(ef, Mapping):
            aid = int(ef["anchor_id"])
            v_idx = int(ef["visit_idx"])
            lyr = int(ef["layer"])
            raw_ids = ef["top8_ids"]
            raw_w = ef["top8_weights"]
        else:
            aid = int(ef.anchor_id)
            v_idx = int(ef.visit_idx)
            lyr = int(ef.layer)
            raw_ids = ef.top8_ids
            raw_w = ef.top8_weights
        if not 0 <= aid < n_anchors:
            raise ValueError(f"expert_fires anchor_id={aid} out of 0..{n_anchors}")
        ids8, w8 = _pkg.pad_or_trim_top8(raw_ids, raw_w)
        ef_anchor_ids.append(aid)
        ef_visits.append(v_idx)
        ef_layers.append(lyr)
        ef_top8_ids.append(ids8)
        ef_top8_weights.append(w8)

    ef_table = pa.Table.from_pydict(
        {
            "anchor_id": ef_anchor_ids,
            "visit_idx": ef_visits,
            "layer": ef_layers,
            "top8_ids": ef_top8_ids,
            "top8_weights": ef_top8_weights,
        },
        schema=_pkg.EXPERT_FIRES_ARROW_SCHEMA,
    )
    _pkg._assert_zero_float_vector_columns(ef_table.schema, _pkg.EXPERT_FIRES_FILENAME, allow_top8_weights=True)

    as_anchor_ids: list[int] = []
    as_visits: list[int] = []
    as_heads: list[int] = []
    as_kinds: list[str] = []
    as_masses: list[float] = []
    for sp in attn_spans:
        if isinstance(sp, Mapping):
            aid = int(sp["anchor_id"])
            v_idx = int(sp["visit_idx"])
            hid = int(sp["head_id"])
            skind = str(sp["span_kind"])
            mass = float(sp["attn_mass"])
        else:
            aid = int(sp.anchor_id)
            v_idx = int(sp.visit_idx)
            hid = int(sp.head_id)
            skind = str(sp.span_kind)
            mass = float(sp.attn_mass)
        if not 0 <= aid < n_anchors:
            raise ValueError(f"attn_spans anchor_id={aid} out of 0..{n_anchors}")
        as_anchor_ids.append(aid)
        as_visits.append(v_idx)
        as_heads.append(hid)
        as_kinds.append(skind)
        as_masses.append(mass)

    as_table = pa.Table.from_pydict(
        {
            "anchor_id": as_anchor_ids,
            "visit_idx": as_visits,
            "head_id": as_heads,
            "span_kind": as_kinds,
            "attn_mass": as_masses,
        },
        schema=_pkg.ATTN_SPANS_ARROW_SCHEMA,
    )
    _pkg._assert_zero_float_vector_columns(as_table.schema, _pkg.ATTN_SPANS_FILENAME)

    meta = {
        "schema_version": _pkg.BUNDLE_SCHEMA_VERSION,
        "n_anchors": str(n_anchors),
        "n_sites": str(n_sites),
        "hidden_size": str(hidden_size),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    parsed_extra_sv = _pkg.parse_metadata_site_visits(meta)
    if parsed_extra_sv is not None and parsed_extra_sv != sv_list:
        raise ValueError(
            f"extra_metadata site_visits {parsed_extra_sv} != site_visits tensor {sv_list}"
        )
    meta["site_visits"] = json.dumps(sv_list)
    meta["visit_steps_json"] = json.dumps(sv_list)

    states_tensors: dict[str, torch.Tensor] = {
        "mlp_in": mlp_in.detach().cpu().to(torch.bfloat16).contiguous(),
        "resid_post": resid_post.detach().cpu().to(torch.bfloat16).contiguous(),
        "site_visits": sv_tensor,
    }
    if hf_tensor is not None:
        states_tensors["h_final"] = hf_tensor
        if hf_mask is not None:
            states_tensors["h_final_present"] = hf_mask
    if alpha_tensor is not None:
        states_tensors["final_input_alpha"] = alpha_tensor
        if alpha_mask is not None:
            states_tensors["final_input_alpha_present"] = alpha_mask
    cap_lm_pair = normalize_captured_lm_head_pair(
        captured_lm_head_token_ids, captured_lm_head_rows, hidden_size
    )
    if cap_lm_pair is not None:
        states_tensors["d1_captured_lm_head_token_ids"] = cap_lm_pair[0]
        states_tensors["d1_captured_lm_head_rows"] = cap_lm_pair[1]

    published = _pkg._publish_generation_unlocked(
        root_dir,
        n_anchors=n_anchors,
        anchors_table=anchors_table,
        ef_table=ef_table,
        as_table=as_table,
        states_tensors=states_tensors,
        states_metadata=meta,
    )
    _pkg.validate_unified_bundle(root_dir)
    return published


def write_unified_bundle(
    bundle_dir: Path | str,
    *,
    anchors: Sequence[AnchorRecord | Mapping[str, Any]],
    mlp_in: torch.Tensor,
    resid_post: torch.Tensor,
    site_visits: Sequence[int] | torch.Tensor,
    h_final: torch.Tensor | None = None,
    h_final_present: Sequence[bool] | torch.Tensor | None = None,
    final_input_alpha: torch.Tensor | None = None,
    final_input_alpha_present: Sequence[bool] | torch.Tensor | None = None,
    captured_lm_head_token_ids: Sequence[int] | torch.Tensor | None = None,
    captured_lm_head_rows: torch.Tensor | None = None,
    expert_fires: Sequence[ExpertFireRecord | Mapping[str, Any]] = (),
    attn_spans: Sequence[AttnSpanRecord | Mapping[str, Any]] = (),
    extra_metadata: Mapping[str, str] | None = None,
) -> BundlePaths:
    """Write `{anchors, expert_fires, attn_spans}.parquet ⋈ states.safetensors` atomically via
    generational `generations/gen_<uuid>` publication + `current` swap under `.d1.lock` (`R-8`)."""
    root_dir = _pkg.Path(bundle_dir)
    with _pkg._acquire_d1_bundle_lock(root_dir):
        return _pkg._write_unified_bundle_unlocked(
            root_dir,
            anchors=anchors,
            mlp_in=mlp_in,
            resid_post=resid_post,
            site_visits=site_visits,
            h_final=h_final,
            h_final_present=h_final_present,
            final_input_alpha=final_input_alpha,
            final_input_alpha_present=final_input_alpha_present,
            captured_lm_head_token_ids=captured_lm_head_token_ids,
            captured_lm_head_rows=captured_lm_head_rows,
            expert_fires=expert_fires,
            attn_spans=attn_spans,
            extra_metadata=extra_metadata,
        )


def append_states_safetensors(
    dest_path: Path | str,
    next_source: Path | str | bytes,
) -> dict[str, Any]:
    """Append `next_source` `states.safetensors` onto `dest_path` atomically with `1:1` parity to
    Rust `append_d1_states_safetensors` (`B10`):
    - Enforces ordered `site_visits` equality across both tensor-backed and metadata-only slabs,
    - Preserves native tensor dtypes (`BF16` or `F32`) and ancillary metadata/tensors,
    - Preserves measured `h_final` / `final_input_alpha` rows across partial appends via `BOOL`
      `h_final_present` / `final_input_alpha_present` masks (`0` whole-column drop).
    """
    from safetensors.torch import load as load_safetensors_bytes

    dest = _pkg.Path(dest_path)
    tmp_next: Path | None = None
    if isinstance(next_source, (bytes, bytearray)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_next = _pkg._tmp_sibling_path(dest)
        tmp_next.write_bytes(bytes(next_source))
        next_file = tmp_next
    else:
        next_file = _pkg.Path(next_source)

    def _read_slab(p: Path) -> tuple[dict[str, torch.Tensor], dict[str, str], list[int]]:
        with _pkg.safe_open(str(p), framework="pt", device="cpu") as sf:
            meta = {str(k): str(v) for k, v in (sf.metadata() or {}).items()}
            keys = set(sf.keys())
            for rk in ("mlp_in", "resid_post"):
                if rk not in keys:
                    raise ValueError(f"{p} missing required tensor {rk!r}")
            t_map = {k: sf.get_tensor(k) for k in sorted(keys)}
            mlp_t = t_map["mlp_in"]
            res_t = t_map["resid_post"]
            if mlp_t.ndim != 3 or tuple(mlp_t.shape) != tuple(res_t.shape):
                raise ValueError(f"{p} mismatched 3D state shapes: {tuple(mlp_t.shape)} vs {tuple(res_t.shape)}")
            if mlp_t.dtype not in (torch.bfloat16, torch.float32) or res_t.dtype != mlp_t.dtype:
                raise ValueError(f"{p} unsupported or mismatched state dtypes: {mlp_t.dtype} vs {res_t.dtype}")
            sv = _pkg.extract_ordered_site_visits(
                sf, expected_n_sites=int(mlp_t.shape[1]), allow_ordinal_fallback=False
            )
            return t_map, meta, sv

    try:
        next_tensors, next_meta, next_sv = _read_slab(next_file)
        next_n, n_sites, hidden_size = (int(x) for x in next_tensors["mlp_in"].shape)
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            out_meta = dict(next_meta)
            out_meta.setdefault("schema_version", _pkg.BUNDLE_SCHEMA_VERSION)
            out_meta["n_anchors"] = str(next_n)
            out_meta["n_sites"] = str(n_sites)
            out_meta["hidden_size"] = str(hidden_size)
            out_meta["site_visits"] = json.dumps(next_sv)
            out_meta["visit_steps_json"] = json.dumps(next_sv)
            out_tensors = dict(next_tensors)
            out_tensors["site_visits"] = torch.tensor(next_sv, dtype=torch.int16)
            _pkg._save_safetensors_atomic(out_tensors, dest, out_meta)
            return {"n_anchors": next_n, "n_sites": n_sites, "hidden_size": hidden_size}

        prior_tensors, prior_meta, prior_sv = _read_slab(dest)
        prior_n, prior_sites, prior_d = (int(x) for x in prior_tensors["mlp_in"].shape)
        if prior_sv != next_sv or prior_sites != n_sites:
            raise ValueError(
                f"Incompatible ordered site_visits across states.safetensors append: prior={prior_sv} vs incoming={next_sv}"
            )
        if prior_d != hidden_size:
            raise ValueError(
                f"Incompatible hidden_size across states.safetensors append: prior={prior_d} vs incoming={hidden_size}"
            )
        if prior_tensors["mlp_in"].dtype != next_tensors["mlp_in"].dtype:
            raise ValueError(
                f"Incompatible state dtype across states.safetensors append: prior={prior_tensors['mlp_in'].dtype} vs incoming={next_tensors['mlp_in'].dtype}"
            )

        total_n = prior_n + next_n
        out_tensors = {
            "mlp_in": torch.cat([prior_tensors["mlp_in"], next_tensors["mlp_in"]], dim=0).contiguous(),
            "resid_post": torch.cat([prior_tensors["resid_post"], next_tensors["resid_post"]], dim=0).contiguous(),
            "site_visits": torch.tensor(prior_sv, dtype=torch.int16),
        }

        def _merge_opt(val_key: str, mask_key: str) -> None:
            p_val = prior_tensors.get(val_key)
            n_val = next_tensors.get(val_key)
            if p_val is None and n_val is None:
                return
            ref = p_val if p_val is not None else n_val
            assert ref is not None
            if p_val is not None and n_val is not None:
                if p_val.dtype != n_val.dtype or tuple(p_val.shape[1:]) != tuple(n_val.shape[1:]):
                    raise ValueError(
                        f"Incompatible {val_key} shape/dtype across append: {p_val.dtype}{tuple(p_val.shape)} vs {n_val.dtype}{tuple(n_val.shape)}"
                    )
            tail_shape = tuple(int(x) for x in ref.shape[1:])
            p_mask = (
                prior_tensors[mask_key].to(torch.bool)
                if mask_key in prior_tensors
                else torch.full((prior_n,), p_val is not None, dtype=torch.bool)
            )
            n_mask = (
                next_tensors[mask_key].to(torch.bool)
                if mask_key in next_tensors
                else torch.full((next_n,), n_val is not None, dtype=torch.bool)
            )
            if int(p_mask.shape[0]) != prior_n or int(n_mask.shape[0]) != next_n:
                raise ValueError(f"Invalid {mask_key} length during append")
            p_eff = (
                p_val
                if p_val is not None
                else torch.zeros((prior_n, *tail_shape), dtype=ref.dtype)
            )
            n_eff = (
                n_val
                if n_val is not None
                else torch.zeros((next_n, *tail_shape), dtype=ref.dtype)
            )
            merged_mask = torch.cat([p_mask, n_mask], dim=0).contiguous()
            out_tensors[val_key] = torch.cat([p_eff, n_eff], dim=0).contiguous()
            if (mask_key in prior_tensors) or (mask_key in next_tensors) or not bool(merged_mask.all().item()):
                out_tensors[mask_key] = merged_mask

        _merge_opt("h_final", "h_final_present")
        _merge_opt("final_input_alpha", "final_input_alpha_present")
        merge_slab_captured_lm_head(prior_tensors, next_tensors, out_tensors, hidden_size)

        handled = {
            "mlp_in",
            "resid_post",
            "site_visits",
            "h_final",
            "h_final_present",
            "final_input_alpha",
            "final_input_alpha_present",
            "d1_captured_lm_head_token_ids",
            "d1_captured_lm_head_rows",
        }
        for anc_k in sorted((set(prior_tensors.keys()) | set(next_tensors.keys())) - handled):
            if anc_k in prior_tensors and anc_k in next_tensors:
                pt = prior_tensors[anc_k]
                nt = next_tensors[anc_k]
                if pt.ndim >= 1 and int(pt.shape[0]) == prior_n and int(nt.shape[0]) == next_n and tuple(pt.shape[1:]) == tuple(nt.shape[1:]) and pt.dtype == nt.dtype:
                    out_tensors[anc_k] = torch.cat([pt, nt], dim=0).contiguous()
                elif pt.dtype == nt.dtype and tuple(pt.shape) == tuple(nt.shape) and torch.equal(pt, nt):
                    out_tensors[anc_k] = pt
                else:
                    raise ValueError(f"Incompatible ancillary tensor {anc_k!r} across append")
            elif anc_k in prior_tensors and prior_n == 0:
                continue
            elif anc_k in next_tensors and prior_n == 0:
                out_tensors[anc_k] = next_tensors[anc_k]
            elif anc_k in prior_tensors and next_n == 0:
                out_tensors[anc_k] = prior_tensors[anc_k]
            else:
                raise ValueError(f"Ancillary tensor {anc_k!r} missing from one non-empty slab during append")

        merged_meta = dict(next_meta)
        merged_meta.update(prior_meta)
        merged_meta["schema_version"] = prior_meta.get("schema_version", _pkg.BUNDLE_SCHEMA_VERSION)
        merged_meta["n_anchors"] = str(total_n)
        merged_meta["n_sites"] = str(n_sites)
        merged_meta["hidden_size"] = str(hidden_size)
        merged_meta["site_visits"] = json.dumps(prior_sv)
        merged_meta["visit_steps_json"] = json.dumps(prior_sv)
        _pkg._save_safetensors_atomic(out_tensors, dest, merged_meta)
        _ = load_safetensors_bytes
        return {"n_anchors": total_n, "n_sites": n_sites, "hidden_size": hidden_size}
    finally:
        if tmp_next is not None:
            try:
                tmp_next.unlink()
            except OSError:
                pass
