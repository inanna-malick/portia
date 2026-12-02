from __future__ import annotations

import hashlib

from .. import patch_eval as _pkg
from ..capture_runner import rollout_sampling
from . import AnchorRecord, Any, AttnSpanRecord, ExpertFireRecord, Mapping, Path, json, torch


def _grade_prompt_rollout_h0(prompt_item: Mapping[str, Any], decoded_text: str, cot_truncated: bool, gen_count: int) -> bool:
    """Deterministic `h0_pass` grader for `PatchEvalTargetSpec::Prompts`."""
    if gen_count <= 0 or cot_truncated:
        return False
    exp_sub = prompt_item.get("expected_substring")
    if exp_sub is not None and str(exp_sub) not in decoded_text:
        return False
    exp_any = prompt_item.get("expected_any_substrings")
    if exp_any and not any(str(s) in decoded_text for s in exp_any):
        return False
    forb = prompt_item.get("forbidden_substring")
    if forb is not None and str(forb) in decoded_text:
        return False
    return True


def _canonical_bundle_arm(arm_name: str, weights_kind: str) -> str:
    low = arm_name.strip().lower()
    if low in _pkg.VALID_ARMS:
        return low
    if weights_kind == "unpatched_stock":
        return "stock"
    if weights_kind == "cartridge_manifest":
        return "exomonad"
    if "sham" in low:
        return "sham"
    return "patch"


def run_patch_eval_spec(
    spec: Mapping[str, Any] | Path | str,
    *,
    checkpoint_dir: Path | str | None = None,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    out_dir_override: Path | str | None = None,
    run_id: str = "patch_eval_v2_3",
) -> dict[str, Any]:
    """Execute a `PatchEvalSpecManifest` (`Ticket 2`) across `stock / sham / patch` arms with `0` hooks."""
    if isinstance(spec, (_pkg.Path, str)):
        manifest = json.loads(_pkg.Path(spec).read_text(encoding="utf-8"))
    else:
        manifest = dict(spec)

    if model is None or tokenizer is None:
        ckpt = checkpoint_dir or manifest.get("checkpoint_dir")
        if not ckpt:
            raise ValueError("checkpoint_dir or pre-loaded (model, tokenizer) is required for run_patch_eval_spec")
        model, tokenizer = _pkg.load_inkling_model_and_tokenizer(ckpt)

    _pkg.assert_zero_forward_hooks(model, "run_patch_eval_spec::entry")

    arms_map = manifest.get("arms") or {}
    if not arms_map:
        raise ValueError("PatchEvalSpecManifest.arms must be non-empty")

    target = manifest.get("tasks_or_prompts") or {}
    target_kind = str(target.get("kind") or "prompts").lower()
    if target_kind != "prompts":
        raise ValueError(
            f"Unsupported PatchEvalTargetSpec kind={target_kind!r} in standalone lab runner; "
            "use kind='prompts' or invoke 'portia-lab gym' for containerized DeepSWE tasks"
        )
    prompts = target.get("prompts") or []
    if not prompts:
        raise ValueError("PatchEvalTargetSpec::Prompts.prompts must be non-empty")

    base_seed = int(manifest["seed"] if manifest.get("seed") is not None else 42)
    req_kinds = [_pkg.normalize_anchor_kind(k) for k in (manifest.get("anchor_kinds") or _pkg.VALID_ANCHOR_KINDS)]
    topology = _pkg.INKLING_2_MINI_3PASS
    raw_steps = manifest.get("site_steps") or []
    site_steps = (
        [int(s["step"] if isinstance(s, Mapping) else s) for s in raw_steps]
        if raw_steps
        else list(range(topology.total_visit_steps))
    )
    _ = [_pkg.visit_step_to_coord(s, topology) for s in site_steps]

    # Order `"stock"` first when present so sibling `"sham"` / `"patch"` anchors link `parent_anchor_id` to `"stock"`:
    ordered_arm_names = sorted(
        arms_map.keys(),
        key=lambda k: (0 if k.strip().lower() == "stock" else 1, k),
    )

    anchors_out: list[AnchorRecord] = []
    ef_out: list[ExpertFireRecord] = []
    as_out: list[AttnSpanRecord] = []
    mlp_chunks: list[torch.Tensor] = []
    res_chunks: list[torch.Tensor] = []

    stock_anchor_by_item_kind: dict[tuple[str, str], int] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    max_restore_err = 0.0
    tm, text_cfg = _pkg.unwrap_inkling_text_model(model)
    d_model = int(getattr(text_cfg, "hidden_size", 64))
    base_moe_inter = int(getattr(text_cfg, "moe_intermediate_size", 32))

    # Capture streaming SHA-256 digests of all parameters & buffers (`0` extra GPU memory!):
    baseline_state_digests = _pkg._snapshot_model_state_digests(model)

    for arm_name in ordered_arm_names:
        arm_spec = arms_map[arm_name] or {}
        w_spec = arm_spec.get("weights") or {"kind": "unpatched_stock"}
        w_kind = str(w_spec.get("kind") or "unpatched_stock").lower()
        arm_col = _pkg._canonical_bundle_arm(arm_name, w_kind)

        cartridge_path = cartridge_sha = "none"

        def _run_arm_prompts(sidecar_bank: Any = None, active_bank: str = "Base") -> tuple[int, int]:
            passed_cnt = 0
            total_cnt = 0
            for p_idx, p_item in enumerate(prompts):
                _pkg.assert_zero_forward_hooks(model, f"run_patch_eval_spec::arm={arm_name}")
                item_id = str(p_item["item_id"])
                habitat = str(p_item.get("habitat") or "default")
                role_stance = str(p_item.get("role_stance") or "implementer")
                role_bank_cand = (
                    active_bank
                    if active_bank not in ("Base", "auto")
                    else f"ExoRole:{role_stance}"
                )
                effort = _pkg.parse_tml_effort(p_item.get("effort"))
                max_new = int(p_item["max_new_tokens"]) if p_item.get("max_new_tokens") is not None else 16
                prompt_ids = _pkg.encode_prompt_for_inkling(
                    tokenizer,
                    prompt_wire=str(p_item["prompt_wire"]),
                    effort=effort,
                )
                sampling = rollout_sampling(p_item.get("sampling") or arm_spec.get("sampling") or manifest.get("sampling"), base_seed + p_idx)
                rollout = _pkg.run_zero_hook_rollout(
                    model,
                    tokenizer,
                    prompt_ids,
                    max_new_tokens=max_new,
                    seed=sampling["seed"],
                    temperature=sampling["temperature"],
                    min_p=sampling["min_p"],
                    effort=effort,
                    sidecar_bank=sidecar_bank,
                    role_bank=role_bank_cand,
                )
                h0_ok = _pkg._grade_prompt_rollout_h0(
                    p_item,
                    rollout.decoded_assistant_text,
                    rollout.cot_truncated,
                    len(rollout.generated_token_ids),
                )
                passed_cnt += int(h0_ok)
                total_cnt += 1

                hinge_pairs = _pkg.resolve_five_hinge_anchors(
                    rollout.full_token_ids,
                    tokenizer,
                    req_kinds,
                    prompt_len=len(rollout.prompt_token_ids),
                    habitat=habitat,
                )
                if not hinge_pairs:
                    continue
                spans = _pkg.resolve_semantic_spans(
                    rollout.full_token_ids,
                    p_item.get("named_token_spans") or (),
                    prompt_len=len(rollout.prompt_token_ids),
                )
                token_banks = (
                    _pkg.resolve_phase_banks_for_tokens(
                        rollout.full_token_ids,
                        sidecar_bank=sidecar_bank,
                        role_bank=role_bank_cand,
                    )
                    if sidecar_bank is not None
                    else None
                )
                p_route_domain = p_item.get(
                    "route_score_domain", manifest.get("route_score_domain", "exo_13")
                )
                harvest = _pkg.capture_sequence_48_visits_zero_hooks(
                    model,
                    rollout.full_token_ids,
                    site_steps=site_steps,
                    anchor_positions=[pos for _, pos in hinge_pairs],
                    named_spans=spans,
                    anchor_kinds=[ak for ak, _ in hinge_pairs],
                    topology=topology,
                    sidecar_bank=sidecar_bank,
                    active_bank=active_bank,
                    per_token_banks=token_banks,
                    route_score_domain=p_route_domain,
                )
                mlp_chunks.append(harvest.mlp_in_anchors)
                res_chunks.append(harvest.resid_post_anchors)
                bounced_val = bool(p_item.get("bounced", False))

                prev_aid_in_seq: int | None = None
                for local_i, (akind, tok_pos) in enumerate(hinge_pairs):
                    aid = len(anchors_out)
                    if arm_col == "stock":
                        pid = prev_aid_in_seq
                        stock_anchor_by_item_kind[(item_id, akind)] = aid
                    else:
                        pid = stock_anchor_by_item_kind.get((item_id, akind), prev_aid_in_seq)
                    prev_aid_in_seq = aid

                    anchors_out.append(
                        _pkg.AnchorRecord(
                            capture_provenance={
                                "effort_milli": round(effort * 1000),
                                "sampling": sampling,
                                "cartridge_path": cartridge_path, "cartridge_sha256": cartridge_sha,
                            },
                            anchor_id=aid,
                            parent_anchor_id=pid,
                            run_id=run_id,
                            task_id=item_id,
                            arm=arm_col,
                            habitat=habitat,
                            actor_id=arm_name,
                            role_stance=role_stance,
                            turn_seq=0,
                            anchor_kind=akind,
                            tok_idx=tok_pos,
                            channel=harvest.channel_by_anchor[local_i],
                            exit_code=0 if h0_ok else 1,
                            mutated=False,
                            bounced=bounced_val,
                            kv_tokens=len(rollout.full_token_ids),
                            orient_entropy_nats=harvest.orient_entropy_by_anchor[local_i],
                            opcode_margin_logits=harvest.opcode_margin_by_anchor[local_i],
                            v41_whitened_max_lag4_cos=harvest.v41_lag4_cos_by_anchor[local_i],
                            h0_pass=h0_ok,
                            payload_preview=rollout.decoded_assistant_text[:160],
                            obs_preview="",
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
            return passed_cnt, total_cnt

        arm_restore_diff = 0.0
        if w_kind == "unpatched_stock":
            p_cnt, t_cnt = _run_arm_prompts()
        elif w_kind == "safetensors_overlay":
            raw_st_path = w_spec.get("safetensors_path") or w_spec.get("path")
            if not raw_st_path:
                raise ValueError(f"safetensors_overlay arm {arm_name!r} missing 'safetensors_path'/'path'")
            st_path = _pkg.Path(raw_st_path)
            is_delta = bool(w_spec.get("is_delta", False))
            guard = _pkg.InMemorySafetensorsOverlayGuard(model, st_path, is_delta=is_delta)
            cartridge_path = str(st_path.resolve(strict=True))
            with st_path.open("rb") as weights:
                cartridge_sha = hashlib.file_digest(weights, "sha256").hexdigest()
            with guard:
                p_cnt, t_cnt = _run_arm_prompts()
            arm_restore_diff = guard.max_restore_abs_diff
            max_restore_err = max(max_restore_err, arm_restore_diff)
        elif w_kind == "cartridge_manifest":
            raw_m_path = w_spec.get("manifest_path") or w_spec.get("path")
            if not raw_m_path:
                raise ValueError(f"cartridge_manifest arm {arm_name!r} missing 'manifest_path'/'path'")
            m_path = _pkg.Path(raw_m_path)
            cart_bytes = m_path.read_bytes()
            cartridge_path, cartridge_sha = str(m_path.resolve()), hashlib.sha256(cart_bytes).hexdigest()
            raw_cart = json.loads(cart_bytes)
            sc_bank = _pkg.VisitStepSidecarBank.from_cartridge_manifest(
                raw_cart,
                d_model=d_model,
                base_m=base_moe_inter,
                topology=topology,
                device=next(tm.parameters()).device,
            )
            sc_bank.bind_model(model, tm)
            try:
                p_cnt, t_cnt = _run_arm_prompts(sidecar_bank=sc_bank, active_bank="auto")
            finally:
                sc_bank.unbind_model()
        else:
            raise ValueError(f"Unsupported PatchEvalArmWeights kind={w_kind!r} on arm {arm_name!r}")

        # Verify all parameters & buffers match pre-run baseline SHA-256 digests (`0` GPU clone!):
        _pkg._verify_model_state_digests(model, baseline_state_digests, f"Post-arm={arm_name!r}")
        _pkg.assert_zero_forward_hooks(model, f"run_patch_eval_spec::post_arm={arm_name}")

        arm_summaries[arm_name] = {
            "arm_column": arm_col,
            "weights_kind": w_kind,
            "num_prompts": t_cnt,
            "h0_passed": p_cnt,
            "h0_pass_rate": (p_cnt / t_cnt) if t_cnt > 0 else 0.0,
            "max_restore_abs_diff": arm_restore_diff,
        }

    resolved_out = (
        _pkg.Path(out_dir_override)
        if out_dir_override is not None
        else (_pkg.Path(manifest["out_dir"]) if manifest.get("out_dir") else None)
    )
    bundle_dict: dict[str, str] | None = None
    if resolved_out is not None:
        mlp_cat = (
            torch.cat(mlp_chunks, dim=0)
            if mlp_chunks
            else torch.empty((0, len(site_steps), d_model), dtype=torch.bfloat16)
        )
        res_cat = (
            torch.cat(res_chunks, dim=0)
            if res_chunks
            else torch.empty((0, len(site_steps), d_model), dtype=torch.bfloat16)
        )
        b_paths = _pkg.write_unified_bundle(
            resolved_out,
            anchors=anchors_out,
            mlp_in=mlp_cat,
            resid_post=res_cat,
            site_visits=site_steps,
            expert_fires=ef_out,
            attn_spans=as_out,
            extra_metadata={"ticket": "PatchEvalSpec", "run_id": run_id},
        )
        bundle_dict = b_paths.to_dict()

    return {
        "ok": True,
        "run_id": run_id,
        "seed": base_seed,
        "zero_hooks_verified": True,
        "max_weight_restore_abs_diff": max_restore_err,
        "arms": arm_summaries,
        "bundle_paths": bundle_dict,
    }
