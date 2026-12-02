from __future__ import annotations

import hashlib

from .. import capture_runner as _pkg
from . import (
    AnchorRecord,
    Any,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    Mapping,
    Path,
    VisitStepSidecarBank,
    json,
    torch,
)


def run_capture_spec(
    spec: Mapping[str, Any] | Path | str,
    *,
    checkpoint_dir: Path | str | None = None,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    out_dir_override: Path | str | None = None,
    arm: str = "stock",
    run_id: str = "capture_v2_3",
    cartridge_manifest_path: Path | str | None = None,
    active_bank: str = "Base",
) -> BundlePaths:
    """Execute a `CaptureSpecManifest` (`Ticket 1`) and write the unified `Parquet ⋈ states.safetensors` bundle."""
    if isinstance(spec, (_pkg.Path, str)):
        manifest = json.loads(_pkg.Path(spec).read_text(encoding="utf-8"))
    else:
        manifest = dict(spec)

    if model is None or tokenizer is None:
        ckpt = checkpoint_dir or manifest.get("checkpoint_dir")
        if not ckpt:
            raise ValueError("checkpoint_dir or pre-loaded (model, tokenizer) is required for run_capture_spec")
        model, tokenizer = _pkg.load_inkling_model_and_tokenizer(ckpt)

    _pkg.assert_zero_forward_hooks(model, "run_capture_spec")
    arm_norm = _pkg.normalize_arm_name(arm)
    topology = _pkg.INKLING_2_MINI_3PASS
    total_steps = topology.total_visit_steps

    raw_steps = manifest.get("site_steps") or []
    site_steps = (
        [int(s["step"] if isinstance(s, Mapping) else s) for s in raw_steps]
        if raw_steps
        else list(range(total_steps))
    )
    for s in site_steps:
        if not 0 <= s < total_steps:
            raise ValueError(f"site_step {s} out of range 0..{total_steps}")
    _ = [_pkg.visit_step_to_coord(s, topology) for s in site_steps]

    default_kinds = [_pkg.normalize_anchor_kind(k) for k in (manifest.get("anchor_kinds") or [])]
    default_route_domain = manifest.get("route_score_domain", "exo_13")
    base_seed = int(manifest.get("seed") if manifest.get("seed") is not None else 42)
    out_dir = _pkg.Path(out_dir_override) if out_dir_override is not None else _pkg.Path(manifest["out_dir"])

    items = manifest.get("items") or []
    if not items:
        raise ValueError("CaptureSpecManifest.items must be non-empty")

    tm, text_cfg = _pkg.unwrap_inkling_text_model(model)
    d_hidden = int(getattr(text_cfg, "hidden_size", 64))
    base_moe_inter = int(getattr(text_cfg, "moe_intermediate_size", 32))

    eff_sidecar_bank: VisitStepSidecarBank | None = None
    cartridge_path = cartridge_sha = "none"
    raw_cart_path = cartridge_manifest_path or manifest.get("cartridge_manifest_path")
    if raw_cart_path is not None:
        source = _pkg.Path(raw_cart_path).resolve(strict=True)
        cart_bytes = source.read_bytes()
        cartridge_path, cartridge_sha = str(source), hashlib.sha256(cart_bytes).hexdigest()
        raw_cart = json.loads(cart_bytes)
        eff_sidecar_bank = _pkg.VisitStepSidecarBank.from_cartridge_manifest(
            raw_cart,
            d_model=d_hidden,
            base_m=base_moe_inter,
            topology=topology,
            device=next(tm.parameters()).device,
        )
        eff_sidecar_bank.bind_model(model, tm)

    anchors_out: list[AnchorRecord] = []
    ef_out: list[ExpertFireRecord] = []
    as_out: list[AttnSpanRecord] = []
    mlp_chunks: list[torch.Tensor] = []
    res_chunks: list[torch.Tensor] = []

    first_anchor_by_item: dict[str, int] = {}
    anchor_by_item_and_kind: dict[tuple[str, str], int] = {}

    try:
        for item_idx, item in enumerate(items):
            item_id = str(item["item_id"])
            habitat = str(item.get("habitat") or "default")
            role_stance = str(item.get("role_stance") or "implementer")
            role_bank_cand = (
                active_bank
                if active_bank not in ("Base", "auto")
                else f"ExoRole:{role_stance}"
            )
            effort = _pkg.parse_tml_effort(item.get("effort"))
            prompt_ids = _pkg.encode_prompt_for_inkling(
                tokenizer,
                prompt_wire=item.get("prompt_wire"),
                prompt_token_ids=item.get("prompt_token_ids") or (),
                effort=effort,
            )
            max_rollout = int(item["rollout_max_tokens"]) if item.get("rollout_max_tokens") is not None else 0
            sampling = _pkg.rollout_sampling(item.get("sampling") or manifest.get("sampling"), base_seed + item_idx)
            rollout = _pkg.run_zero_hook_rollout(
                model,
                tokenizer,
                prompt_ids,
                max_new_tokens=max_rollout,
                seed=sampling["seed"],
                effort=effort,
                temperature=sampling["temperature"],
                min_p=sampling["min_p"],
                sidecar_bank=eff_sidecar_bank,
                role_bank=role_bank_cand,
            )

            req_kinds = [_pkg.normalize_anchor_kind(k) for k in (item.get("anchor_kinds") or default_kinds)]
            explicit_offs = [int(o) for o in (item.get("anchor_token_offsets") or ())]
            hinge_pairs = _pkg.resolve_five_hinge_anchors(
                rollout.full_token_ids,
                tokenizer,
                req_kinds,
                explicit_offs,
                prompt_len=len(rollout.prompt_token_ids),
                habitat=habitat,
            )
            if not hinge_pairs:
                continue
            spans = _pkg.resolve_semantic_spans(
                rollout.full_token_ids,
                item.get("named_token_spans") or (),
                prompt_len=len(rollout.prompt_token_ids),
            )
            token_banks = (
                _pkg.resolve_phase_banks_for_tokens(
                    rollout.full_token_ids,
                    sidecar_bank=eff_sidecar_bank,
                    role_bank=role_bank_cand,
                )
                if eff_sidecar_bank is not None
                else None
            )
            item_route_domain = item.get("route_score_domain", default_route_domain)

            harvest = _pkg.capture_sequence_48_visits_zero_hooks(
                model,
                rollout.full_token_ids,
                site_steps=site_steps,
                anchor_positions=[pos for _, pos in hinge_pairs],
                named_spans=spans,
                anchor_kinds=[ak for ak, _ in hinge_pairs],
                topology=topology,
                sidecar_bank=eff_sidecar_bank,
                active_bank=active_bank,
                per_token_banks=token_banks,
                route_score_domain=item_route_domain,
            )
            mlp_chunks.append(harvest.mlp_in_anchors)
            res_chunks.append(harvest.resid_post_anchors)

            parent_item_id = item.get("parent_item_id")
            explicit_h0 = item.get("h0_pass")
            h0_val = bool(explicit_h0) if explicit_h0 is not None else (not rollout.cot_truncated)
            bounced_val = bool(item.get("bounced", False))
            preview = (rollout.decoded_assistant_text or (item.get("prompt_wire") or ""))[:160]
            raw_repo_slug = item.get("repo_slug")
            repo_slug_val = str(raw_repo_slug).strip() if raw_repo_slug else None
            raw_traj_role = item.get("trajectory_role")
            if raw_traj_role:
                traj_role_val = str(raw_traj_role).strip()
            elif parent_item_id is not None:
                traj_role_val = f"cf_sibling:{item_idx}"
            else:
                traj_role_val = "primary"

            prev_aid_in_item: int | None = None
            for local_i, (akind, tok_pos) in enumerate(hinge_pairs):
                aid = len(anchors_out)
                if local_i == 0:
                    if parent_item_id is not None and str(parent_item_id) in first_anchor_by_item:
                        pid = anchor_by_item_and_kind.get(
                            (str(parent_item_id), akind),
                            first_anchor_by_item[str(parent_item_id)],
                        )
                    else:
                        pid = None
                    first_anchor_by_item[item_id] = aid
                else:
                    pid = prev_aid_in_item
                prev_aid_in_item = aid
                anchor_by_item_and_kind[(item_id, akind)] = aid

                anchors_out.append(
                    _pkg.AnchorRecord(
                        anchor_id=aid,
                        capture_provenance={
                            "effort_milli": round(effort * 1000),
                            "sampling": sampling,
                            "cartridge_path": cartridge_path, "cartridge_sha256": cartridge_sha,
                        },
                        parent_anchor_id=pid,
                        run_id=run_id,
                        task_id=item_id,
                        arm=arm_norm,
                        habitat=habitat,
                        actor_id=str(item.get("actor_id") or "root"),
                        role_stance=role_stance,
                        turn_seq=int(item.get("turn_seq", 0)),
                        anchor_kind=akind,
                        tok_idx=tok_pos,
                        channel=harvest.channel_by_anchor[local_i],
                        exit_code=None if item.get("exit_code") is None else int(item["exit_code"]),
                        mutated=None if item.get("mutated") is None else bool(item["mutated"]),
                        bounced=bounced_val,
                        kv_tokens=len(rollout.full_token_ids),
                        orient_entropy_nats=harvest.orient_entropy_by_anchor[local_i],
                        opcode_margin_logits=harvest.opcode_margin_by_anchor[local_i],
                        v41_whitened_max_lag4_cos=harvest.v41_lag4_cos_by_anchor[local_i],
                        h0_pass=h0_val,
                        payload_preview=preview,
                        obs_preview=str(item.get("obs_preview") or "")[:160],
                        emitted_token_id=harvest.emitted_token_by_anchor[local_i],
                        repo_slug=repo_slug_val,
                        trajectory_role=traj_role_val,
                    )
                )
                for v_idx, l_idx, ids8, w8 in harvest.expert_fires_by_anchor[local_i]:
                    ef_out.append(
                        _pkg.ExpertFireRecord(
                            anchor_id=aid,
                            visit_idx=v_idx,
                            layer=l_idx,
                            top8_ids=ids8,
                            top8_weights=w8,
                        )
                    )
                for v_idx, h_id, skind, mass in harvest.attn_spans_by_anchor[local_i]:
                    as_out.append(
                        _pkg.AttnSpanRecord(
                            anchor_id=aid,
                            visit_idx=v_idx,
                            head_id=h_id,
                            span_kind=skind,
                            attn_mass=mass,
                        )
                    )
    finally:
        if eff_sidecar_bank is not None:
            eff_sidecar_bank.unbind_model()

    mlp_all = (
        torch.cat(mlp_chunks, dim=0)
        if mlp_chunks
        else torch.empty((0, len(site_steps), d_hidden), dtype=torch.bfloat16)
    )
    res_all = (
        torch.cat(res_chunks, dim=0)
        if res_chunks
        else torch.empty((0, len(site_steps), d_hidden), dtype=torch.bfloat16)
    )
    return _pkg.write_unified_bundle(
        out_dir,
        anchors=anchors_out,
        mlp_in=mlp_all,
        resid_post=res_all,
        site_visits=site_steps,
        expert_fires=ef_out,
        attn_spans=as_out,
        extra_metadata={"ticket": "CaptureSpec", "run_id": run_id},
    )
