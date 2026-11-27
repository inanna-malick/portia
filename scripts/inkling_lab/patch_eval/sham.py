from __future__ import annotations

from .. import patch_eval as _pkg
from . import Any, Mapping, Path, math, torch


def _resolve_stock_bf16_for_key(
    key: str,
    patch_raw: torch.Tensor,
    *,
    stock_tensors: Mapping[str, torch.Tensor] | None,
    stock_safetensors_path: Path | None,
    model: torch.nn.Module | None,
) -> tuple[torch.Tensor | None, bool]:
    """Resolve matching `bfloat16` CPU stock reference tensor for `key` (`(stock_bf16, needs_unpad)`)."""
    is_unembed_target = key.endswith(("unembed.weight", "lm_head.weight"))
    if stock_tensors is not None:
        if key in stock_tensors:
            return stock_tensors[key].detach().cpu().to(torch.bfloat16), is_unembed_target
        for cand, swap_w13 in _pkg._candidate_model_keys(key):
            if cand in stock_tensors:
                st = stock_tensors[cand].detach().cpu().float()
                if swap_w13:
                    st = (
                        _pkg.interleave_gate_up_to_w13(st)
                        if "w13_weight" in key
                        else _pkg.deinterleave_w13_to_gate_up(st)
                    )
                return st.to(torch.bfloat16), (is_unembed_target or cand.endswith("lm_head.weight"))

    if stock_safetensors_path is not None:
        with _pkg.safe_open(str(stock_safetensors_path), framework="pt", device="cpu") as sf_st:
            st_keys = set(sf_st.keys())
            if key in st_keys:
                return sf_st.get_tensor(key).to(torch.bfloat16), is_unembed_target
            for cand, swap_w13 in _pkg._candidate_model_keys(key):
                if cand in st_keys:
                    st = sf_st.get_tensor(cand).float()
                    if swap_w13:
                        st = (
                            _pkg.interleave_gate_up_to_w13(st)
                            if "w13_weight" in key
                            else _pkg.deinterleave_w13_to_gate_up(st)
                        )
                    return st.to(torch.bfloat16), (is_unembed_target or cand.endswith("lm_head.weight"))

    if model is not None:
        state_tensors: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            state_tensors[name] = param
        for name, buf in model.named_buffers():
            state_tensors[name] = buf
        for cand, swap_w13 in _pkg._candidate_model_keys(key):
            if cand in state_tensors:
                st = state_tensors[cand].detach().cpu().float()
                if swap_w13:
                    st = (
                        _pkg.interleave_gate_up_to_w13(st)
                        if "w13_weight" in key
                        else _pkg.deinterleave_w13_to_gate_up(st)
                    )
                return st.to(torch.bfloat16), (is_unembed_target or cand.endswith("lm_head.weight"))
            for bk_name, sk_name in (
                (f"{cand}.blocks", f"{cand}.scales"),
                (f"{cand}_blocks", f"{cand}_scales"),
                (cand, f"{cand}_scale"),
            ):
                if bk_name in state_tensors and sk_name in state_tensors:
                    deq = _pkg.dequantize_mxfp8_1x32_torch(state_tensors[bk_name], state_tensors[sk_name])
                    if swap_w13:
                        deq = (
                            _pkg.interleave_gate_up_to_w13(deq)
                            if "w13_weight" in key
                            else _pkg.deinterleave_w13_to_gate_up(deq)
                        )
                    return deq.to(torch.bfloat16), False

        m_full_exp = _pkg._FULL_EXPERT_LAYER_KEY_RE.match(key)
        if m_full_exp is not None:
            layer_idx = int(m_full_exp.group(1))
            proj_kind = m_full_exp.group(2)
            tm, _ = _pkg.unwrap_inkling_text_model(model)
            exp_mod = tm.layers[layer_idx].mlp.experts
            if getattr(exp_mod, "_is_portia_lazy_experts", False):
                is_down = proj_kind in ("down_proj", "w2_weight")
                rows = [
                    (
                        exp_mod.get_expert_down(e, include_overlay=False)
                        if is_down
                        else exp_mod.get_expert_gate_up(e, include_overlay=False)
                    )
                    .detach()
                    .cpu()
                    .float()
                    for e in range(int(exp_mod.num_experts))
                ]
                st3 = torch.stack(rows, dim=0)
                if proj_kind == "w13_weight":
                    st3 = _pkg.interleave_gate_up_to_w13(st3)
                return st3.to(torch.bfloat16), False

        m_exp = _pkg._PER_EXPERT_KEY_RE.match(key)
        if m_exp is not None:
            layer_idx = int(m_exp.group(1))
            expert_idx = int(m_exp.group(2))
            proj_kind = m_exp.group(3)
            tm, _ = _pkg.unwrap_inkling_text_model(model)
            exp_mod = tm.layers[layer_idx].mlp.experts
            if getattr(exp_mod, "_is_portia_lazy_experts", False):
                if proj_kind in ("gate_up_proj", "w13_weight", "gate_proj", "up_proj"):
                    st = exp_mod.get_expert_gate_up(expert_idx, include_overlay=False).detach().cpu().float()
                    if proj_kind in ("gate_proj", "up_proj"):
                        half = int(st.shape[0]) // 2
                        st = st[:half] if proj_kind == "gate_proj" else st[half:]
                    elif proj_kind == "w13_weight":
                        st = _pkg.interleave_gate_up_to_w13(st)
                    return st.to(torch.bfloat16), False
                if proj_kind in ("down_proj", "w2_weight"):
                    st = exp_mod.get_expert_down(expert_idx, include_overlay=False).detach().cpu().float()
                    return st.to(torch.bfloat16), False
            if proj_kind in ("gate_up_proj", "w13_weight", "gate_proj", "up_proj"):
                mxfp8_pair = _pkg.InMemorySafetensorsOverlayGuard._find_mxfp8_buffer_pair_on_experts(
                    exp_mod, is_down=False
                )
                if mxfp8_pair is not None:
                    dst_b, dst_s, is_w13_mod = mxfp8_pair
                    st = _pkg.dequantize_mxfp8_1x32_torch(dst_b[expert_idx], dst_s[expert_idx])
                else:
                    is_w13_mod = hasattr(exp_mod, "w13_weight") and not hasattr(exp_mod, "gate_up_proj")
                    dst_3d = exp_mod.w13_weight if is_w13_mod else exp_mod.gate_up_proj
                    st = dst_3d[expert_idx].detach().cpu().float()
                if proj_kind in ("gate_proj", "up_proj"):
                    if is_w13_mod:
                        st = _pkg.deinterleave_w13_to_gate_up(st)
                    half = int(st.shape[0]) // 2
                    st = st[:half] if proj_kind == "gate_proj" else st[half:]
                elif proj_kind == "w13_weight" and not is_w13_mod:
                    st = _pkg.interleave_gate_up_to_w13(st)
                elif proj_kind == "gate_up_proj" and is_w13_mod:
                    st = _pkg.deinterleave_w13_to_gate_up(st)
                return st.to(torch.bfloat16), False
            if proj_kind in ("down_proj", "w2_weight"):
                mxfp8_pair = _pkg.InMemorySafetensorsOverlayGuard._find_mxfp8_buffer_pair_on_experts(
                    exp_mod, is_down=True
                )
                if mxfp8_pair is not None:
                    dst_b, dst_s, _ = mxfp8_pair
                    st = _pkg.dequantize_mxfp8_1x32_torch(dst_b[expert_idx], dst_s[expert_idx])
                else:
                    dst_3d = (
                        exp_mod.w2_weight
                        if (hasattr(exp_mod, "w2_weight") and not hasattr(exp_mod, "down_proj"))
                        else exp_mod.down_proj
                    )
                    st = dst_3d[expert_idx].detach().cpu().float()
                return st.to(torch.bfloat16), False

    _ = patch_raw
    return None, is_unembed_target


def export_matched_sham(
    patch_safetensors_path: Path | str,
    out_sham_safetensors_path: Path | str,
    *,
    stock_safetensors_path: Path | str | None = None,
    stock_tensors: Mapping[str, torch.Tensor] | None = None,
    model: torch.nn.Module | None = None,
    is_delta: bool = False,
    seed: int = 42,
    num_polish_iters: int = 8,
    max_norm_ratio_err: float = 0.001,
    max_abs_cos: float = 0.0005,
) -> dict[str, Any]:
    """Export a post-cast `bfloat16` matched sham `.safetensors` overlay (`A2 P1-7`).

    Runs an `8`-iteration post-cast BF16 polish strictly on `changed = (stock != patch)` coordinates,
    guaranteeing AFTER `torch.bfloat16` quantization that:
      1. Untouched coordinates (`~changed`) remain bit-exact (`0` delta / `sham == stock`),
      2. `|norm_ratio - 1.0| <= max_norm_ratio_err` (`0.001`), and
      3. `|cos(eff_delta_sham, eff_delta_patch)| <= max_abs_cos` (`0.0005`).
    """
    if num_polish_iters < 1:
        raise ValueError(f"num_polish_iters must be >= 1, got {num_polish_iters}")
    if max_norm_ratio_err <= 0.0 or max_abs_cos <= 0.0:
        raise ValueError("max_norm_ratio_err and max_abs_cos must be > 0")

    patch_path = _pkg.Path(patch_safetensors_path)
    out_path = _pkg.Path(out_sham_safetensors_path)
    stock_path = _pkg.Path(stock_safetensors_path) if stock_safetensors_path is not None else None
    if not patch_path.is_file():
        raise FileNotFoundError(f"Missing patch safetensors: {patch_path}")

    sham_out_tensors: dict[str, torch.Tensor] = {}
    tensor_receipts: dict[str, dict[str, Any]] = {}
    max_nr_err_seen = 0.0
    max_cos_seen = 0.0

    with _pkg.safe_open(str(patch_path), framework="pt", device="cpu") as sf_patch:
        all_keys = sorted(sf_patch.keys())
        for key_idx, key in enumerate(all_keys):
            patch_raw = sf_patch.get_tensor(key)
            if patch_raw.dtype == torch.float8_e4m3fn:
                patch_f32 = _pkg._F8_E4M3FN_LUT[patch_raw.view(torch.uint8).long()]
            else:
                patch_f32 = patch_raw.detach().cpu().float()

            stock_bf16, allow_unpad = _pkg._resolve_stock_bf16_for_key(
                key,
                patch_f32,
                stock_tensors=stock_tensors,
                stock_safetensors_path=stock_path,
                model=model,
            )
            has_explicit_stock = stock_bf16 is not None
            if not is_delta and stock_bf16 is None:
                raise ValueError(
                    f"export_matched_sham with is_delta=False requires stock_tensors, stock_safetensors_path, "
                    f"or model to resolve stock reference for {key!r}"
                )

            if stock_bf16 is not None:
                if (
                    allow_unpad
                    and patch_f32.ndim == 2
                    and stock_bf16.ndim == 2
                    and int(patch_f32.shape[1]) == int(stock_bf16.shape[1])
                    and int(patch_f32.shape[0]) > int(stock_bf16.shape[0])
                ):
                    patch_f32 = patch_f32[: int(stock_bf16.shape[0])]
                if tuple(int(x) for x in patch_f32.shape) != tuple(int(x) for x in stock_bf16.shape):
                    raise ValueError(
                        f"Patch tensor {key!r} shape {tuple(patch_f32.shape)} != stock shape {tuple(stock_bf16.shape)}"
                    )

            if is_delta:
                patch_delta_bf16 = patch_f32.to(torch.bfloat16)
                if has_explicit_stock:
                    assert stock_bf16 is not None
                    st_c_full = stock_bf16
                    patch_eff_full = (st_c_full.float() + patch_delta_bf16.float()).to(torch.bfloat16)
                    changed = st_c_full != patch_eff_full
                    st_changed = st_c_full[changed]
                    d_patch_c = patch_eff_full[changed].double() - st_changed.double()
                else:
                    changed = patch_delta_bf16 != 0
                    st_changed = None
                    d_patch_c = patch_delta_bf16[changed].double()
            else:
                assert stock_bf16 is not None
                patch_full_bf16 = patch_f32.to(torch.bfloat16)
                changed = stock_bf16 != patch_full_bf16
                st_changed = stock_bf16[changed]
                d_patch_c = patch_full_bf16[changed].double() - st_changed.double()

            n_changed = int(changed.sum().item())
            target_norm = float(torch.linalg.vector_norm(d_patch_c).item()) if n_changed > 0 else 0.0

            if n_changed == 0 or target_norm == 0.0:
                sham_tensor = (
                    torch.zeros_like(patch_f32, dtype=torch.bfloat16)
                    if is_delta
                    else stock_bf16.clone()  # type: ignore[union-attr]
                )
                sham_out_tensors[key] = sham_tensor.contiguous()
                tensor_receipts[key] = {
                    "changed_coords": 0,
                    "patch_norm": 0.0,
                    "sham_norm": 0.0,
                    "norm_ratio": 1.0,
                    "cosine_with_patch": 0.0,
                    "untouched_coords_exact": True,
                }
                continue

            if n_changed < 2:
                raise ValueError(
                    f"export_matched_sham requires >= 2 changed coordinates on {key!r}, got {n_changed}"
                )

            u_c = d_patch_c / target_norm

            def _eval_bf16_cand(q_c: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
                if is_delta:
                    if has_explicit_stock:
                        assert st_changed is not None
                        w_eff = (st_changed.float() + q_c.float()).to(torch.bfloat16)
                        d_eff = w_eff.double() - st_changed.double()
                    else:
                        d_eff = q_c.double()
                else:
                    assert st_changed is not None
                    d_eff = q_c.double() - st_changed.double()
                e_norm = float(torch.linalg.vector_norm(d_eff).item())
                if e_norm <= 1e-30:
                    return d_eff, 0.0, 0.0, 1.0
                nr = e_norm / target_norm
                cs = float(torch.dot(d_eff, u_c).item()) / e_norm
                return d_eff, e_norm, nr, cs

            def _quantize_from_continuous(v_cont: torch.Tensor) -> torch.Tensor:
                if is_delta:
                    return v_cont.to(torch.bfloat16)
                assert st_changed is not None
                return (st_changed.double() + v_cont).to(torch.bfloat16)

            gen = torch.Generator(device="cpu").manual_seed(
                (int(seed) + key_idx * 1009) & 0x7FFF_FFFF_FFFF_FFFF
            )
            env_scale = 0.5 * d_patch_c.abs() + 0.5 * (target_norm / math.sqrt(float(n_changed)))
            v_c = torch.zeros_like(d_patch_c)
            for _ in range(8):
                raw_z = torch.randn((n_changed,), generator=gen, dtype=torch.float64) * env_scale
                proj_z = raw_z - torch.dot(raw_z, u_c) * u_c
                zn = float(torch.linalg.vector_norm(proj_z).item())
                if zn > 1e-30:
                    v_c = proj_z * (target_norm / zn)
                    break
            else:
                alt = torch.zeros_like(u_c)
                alt[int(torch.argmin(u_c.abs()).item())] = 1.0
                proj_z = alt - torch.dot(alt, u_c) * u_c
                v_c = proj_z * (target_norm / torch.linalg.vector_norm(proj_z))

            best_q_c: torch.Tensor | None = None
            best_score = float("inf")
            best_stats = (0.0, 0.0, 1.0)

            # 8-iteration post-cast BF16 polish loop (`A2 P1-7`):
            for _it in range(num_polish_iters):
                q_cand = _quantize_from_continuous(v_c)
                d_eff, e_norm, nr, cs = _eval_bf16_cand(q_cand)
                if e_norm <= 1e-30:
                    v_c = v_c * 2.0
                    continue
                score = max(abs(nr - 1.0) / max_norm_ratio_err, abs(cs) / max_abs_cos)
                if score < best_score:
                    best_score = score
                    best_q_c = q_cand.clone()
                    best_stats = (e_norm, nr, cs)
                proj_err = torch.dot(d_eff, u_c)
                v_c = (v_c - 0.85 * proj_err * u_c) * ((target_norm / e_norm) ** 0.85)

            q_final_cand = _quantize_from_continuous(v_c)
            _, e_norm_f, nr_f, cs_f = _eval_bf16_cand(q_final_cand)
            if e_norm_f > 1e-30:
                sc_f = max(abs(nr_f - 1.0) / max_norm_ratio_err, abs(cs_f) / max_abs_cos)
                if sc_f < best_score:
                    best_score = sc_f
                    best_q_c = q_final_cand.clone()
                    best_stats = (e_norm_f, nr_f, cs_f)

            assert best_q_c is not None

            # If small `n_changed` left > 1-ulp BF16 collective rounding residual, apply deterministic 1-ulp BF16 trim:
            if best_score > 1.0:
                pos_inf = torch.tensor(float("inf"), dtype=torch.bfloat16)
                neg_inf = torch.tensor(float("-inf"), dtype=torch.bfloat16)
                probe_k = min(n_changed, 256)
                cur_q = best_q_c.clone()
                cur_d, cur_en, cur_nr, cur_cs = _eval_bf16_cand(cur_q)
                cur_dot = float(torch.dot(cur_d, u_c).item())
                cur_sq = cur_en * cur_en
                for _ulp_step in range(96):
                    if abs(cur_nr - 1.0) <= max_norm_ratio_err and abs(cur_cs) <= max_abs_cos:
                        break
                    improved = False
                    best_step_idx = -1
                    best_step_val = cur_q[0]
                    best_step_score = best_score
                    for idx_c in range(probe_k):
                        orig_val = cur_q[idx_c]
                        old_di = float(cur_d[idx_c].item())
                        ui = float(u_c[idx_c].item())
                        for dir_inf in (pos_inf, neg_inf):
                            cand_val = torch.nextafter(orig_val, dir_inf)
                            if not torch.isfinite(cand_val):
                                continue
                            if is_delta:
                                if has_explicit_stock:
                                    assert st_changed is not None
                                    sti = st_changed[idx_c]
                                    new_di = float(
                                        ((sti.float() + cand_val.float()).to(torch.bfloat16).double() - sti.double()).item()
                                    )
                                else:
                                    new_di = float(cand_val.double().item())
                            else:
                                assert st_changed is not None
                                new_di = float((cand_val.double() - st_changed[idx_c].double()).item())
                            new_sq = max(0.0, cur_sq - old_di * old_di + new_di * new_di)
                            if new_sq <= 1e-60:
                                continue
                            new_en = math.sqrt(new_sq)
                            new_nr = new_en / target_norm
                            new_dot = cur_dot + (new_di - old_di) * ui
                            new_cs = new_dot / new_en
                            cand_sc = max(abs(new_nr - 1.0) / max_norm_ratio_err, abs(new_cs) / max_abs_cos)
                            if cand_sc < best_step_score - 1e-12:
                                best_step_score = cand_sc
                                best_step_idx = idx_c
                                best_step_val = cand_val
                                improved = True
                    if not improved:
                        break
                    cur_q[best_step_idx] = best_step_val
                    cur_d, cur_en, cur_nr, cur_cs = _eval_bf16_cand(cur_q)
                    cur_dot = float(torch.dot(cur_d, u_c).item())
                    cur_sq = cur_en * cur_en
                    best_q_c = cur_q.clone()
                    best_score = best_step_score
                    best_stats = (cur_en, cur_nr, cur_cs)

            if is_delta:
                sham_full = torch.zeros(patch_f32.shape, dtype=torch.bfloat16)
                sham_full[changed] = best_q_c
                untouched_ok = bool((sham_full[~changed] == 0).all().item())
            else:
                assert stock_bf16 is not None
                sham_full = stock_bf16.clone()
                sham_full[changed] = best_q_c
                untouched_ok = bool(torch.equal(sham_full[~changed], stock_bf16[~changed]))

            # Post-cast BF16 H=0 verification from materialized `sham_full`:
            _, final_en, final_nr, final_cs = _eval_bf16_cand(sham_full[changed])
            nr_err = abs(final_nr - 1.0)
            abs_cs = abs(final_cs)
            if not untouched_ok:
                raise RuntimeError(f"export_matched_sham mutated untouched coordinates on {key!r}")
            if nr_err > max_norm_ratio_err or abs_cs > max_abs_cos:
                raise ValueError(
                    f"Post-cast BF16 sham polish failed tolerance on {key!r}: "
                    f"norm_ratio={final_nr:.6f} (|err|={nr_err:.6f} > {max_norm_ratio_err}), "
                    f"cos={final_cs:.6f} (|cos|={abs_cs:.6f} > {max_abs_cos})"
                )

            max_nr_err_seen = max(max_nr_err_seen, nr_err)
            max_cos_seen = max(max_cos_seen, abs_cs)
            sham_out_tensors[key] = sham_full.contiguous()
            tensor_receipts[key] = {
                "changed_coords": n_changed,
                "patch_norm": target_norm,
                "sham_norm": final_en,
                "norm_ratio": final_nr,
                "cosine_with_patch": final_cs,
                "untouched_coords_exact": untouched_ok,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    _pkg.save_file(
        sham_out_tensors,
        str(out_path),
        metadata={
            "kind": "portia-matched-sham-bf16",
            "is_delta": "true" if is_delta else "false",
            "seed": str(seed),
            "num_polish_iters": str(num_polish_iters),
        },
    )
    return {
        "out_safetensors_path": str(out_path),
        "is_delta": bool(is_delta),
        "seed": int(seed),
        "num_polish_iters": int(num_polish_iters),
        "max_norm_ratio_abs_err": max_nr_err_seen,
        "max_abs_cosine": max_cos_seen,
        "tensors": tensor_receipts,
    }
