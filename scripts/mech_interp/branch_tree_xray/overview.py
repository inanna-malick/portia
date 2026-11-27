"""Cursor dark-atlas measurements and the sibling overview plate."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from ..model_hooks import (
    CartridgeBankMounter,
    _get_layers,
    _get_norm_eps,
    _get_norm_multiplier,
    _unwrap_language_model,
    apply_exact_rmsnorm,
)
from ..scopes.dark_atlas_scope import (
    DarkAtlasBundle,
    PlatosKeyMap,
    decode_vector_against_rotated_atlas,
    summarize_dark_atlas_scores,
)
from .lineage import BranchWireSpan
from worker_common.banks import resolve_fallback_bank_key


@torch.no_grad()
def _capture_cursor_pre_mlp_states(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    manifest: Optional[Dict[str, Any]],
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Capture `[n_layers]` cursor pre-MLP residuals + final-layer post-MLP cursor hidden state."""
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    token_spans: List[Tuple[str, List[int]]] = []
    for sp in spans:
        ids = list(sp.token_ids) if sp.token_ids is not None else tokenizer.encode(sp.text, add_special_tokens=False)
        if ids:
            token_spans.append((sp.requested_bank, ids))

    pre_mlp_box: Dict[int, torch.Tensor] = {}
    final_box: Dict[int, torch.Tensor] = {}

    def _cap_pre(li: int):
        def _hk(_mod, args):
            pre_mlp_box[li] = args[0][0, -1].detach().float().cpu()
        return _hk

    def _cap_out(_mod, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        final_box[0] = hidden[0, -1].detach().float().cpu()

    with CartridgeBankMounter(model, manifest) as mounter, ExitStack() as cleanup:
        for li, blk in enumerate(layers):
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(_cap_pre(li)).remove)
        if n_layers > 0:
            cleanup.callback(layers[n_layers - 1].register_forward_hook(_cap_out).remove)
        banks = (manifest or {}).get("banks", {})
        past = None
        active = None
        for req_bank, ids in token_spans:
            bank = resolve_fallback_bank_key(req_bank, banks) if manifest else "Base"
            if manifest and bank != active:
                mounter.mount(bank)
                active = bank
            out = model(
                input_ids=torch.tensor([ids], device=device),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values

    return [pre_mlp_box[i] for i in range(n_layers)], final_box[0]


@torch.no_grad()
def _build_pair_dark_atlas_profile(
    model: torch.nn.Module,
    model_id: str,
    atlas_bundle: DarkAtlasBundle,
    key_map: Optional[PlatosKeyMap],
    w_u_cpu: torch.Tensor,
    final_norm_w_cpu: torch.Tensor,
    precomputed_v_top: torch.Tensor,
    *,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    active_bank: str,
    h_pass_pre_mlp: Optional[List[torch.Tensor]],
    h_fail_base_pre_mlp: Optional[List[torch.Tensor]],
    h_fail_cart_pre_mlp: List[torch.Tensor],
    h_fail_final: torch.Tensor,
    neuron_atp_res: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Decode a failure pair's `Pass - Fail` mid-layer residual delta and top misfiring `SwiGLU`
    input receptor vector against `atlas_bundle` inside `Omega_dark = ker(W_{U,top-k})`.
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    d_recip = int(w_u_cpu.shape[1])
    base_m = int(layers[0].mlp.gate_proj.weight.shape[0]) if n_layers > 0 else 0
    probe_layer = atlas_bundle.resolve_probe_layer(model_id, n_layers)

    delta_layer = probe_layer
    if h_pass_pre_mlp is not None:
        delta_vec = h_pass_pre_mlp[probe_layer] - h_fail_cart_pre_mlp[probe_layer]
        delta_kind = "pass_minus_fail"
    else:
        delta_vec = None
        delta_kind = "fail_cursor_centered"
        if h_fail_base_pre_mlp is not None and manifest is not None:
            cand_probe = h_fail_base_pre_mlp[probe_layer] - h_fail_cart_pre_mlp[probe_layer]
            if float(torch.linalg.norm(cand_probe).item()) > 1e-7:
                delta_vec = cand_probe
                delta_kind = "base_minus_cartridge"
            else:
                diffs_by_l = [
                    (li, h_fail_base_pre_mlp[li] - h_fail_cart_pre_mlp[li]) for li in range(n_layers)
                ]
                best_l, best_d = max(diffs_by_l, key=lambda kv: float(torch.linalg.norm(kv[1]).item()))
                if float(torch.linalg.norm(best_d).item()) > 1e-7:
                    delta_layer = best_l
                    delta_vec = best_d
                    delta_kind = "base_minus_cartridge"
        if delta_vec is None:
            mu_ref = (
                key_map.mu_recip.detach().cpu().float()
                if key_map is not None
                else torch.zeros(d_recip, dtype=torch.float32)
            )
            delta_vec = h_fail_cart_pre_mlp[probe_layer] - mu_ref
            delta_kind = "fail_cursor_centered"

    delta_scores = decode_vector_against_rotated_atlas(
        delta_vec,
        atlas_bundle.axes,
        key_map=key_map,
        w_u_recip=w_u_cpu,
        dark_top_k=atlas_bundle.dark_top_k,
        final_norm_weight=final_norm_w_cpu,
        precomputed_v_top=precomputed_v_top,
    )
    delta_summary = summarize_dark_atlas_scores(delta_scores)
    delta_summary["delta_kind"] = delta_kind
    delta_summary["layer"] = int(delta_layer)

    lm_inner = _unwrap_language_model(model)
    final_norm_mod = getattr(lm_inner, "norm", None) or getattr(model, "norm", None)
    eps_final = _get_norm_eps(final_norm_mod, model=model)
    final_rms = float(torch.sqrt(h_fail_final.float().pow(2).mean() + eps_final).item())
    u_dla = ((w_u_cpu[pos_tok_id].float() - w_u_cpu[neg_tok_id].float()) * final_norm_w_cpu.float()) / max(
        final_rms, 1e-6
    )

    with CartridgeBankMounter(model, manifest) as mounter:
        if manifest:
            bank_key = resolve_fallback_bank_key(active_bank, manifest.get("banks", {}))
            mounter.mount(bank_key)

        if neuron_atp_res is not None and neuron_atp_res.get("top_atp_neurons"):
            cands = list(neuron_atp_res["top_atp_neurons"])
            neg_cands = [r for r in cands if float(r["atp_star"]) < -1e-6]
            chosen = min(neg_cands, key=lambda r: float(r["atp_star"])) if neg_cands else cands[0]
            rec_l = int(chosen["layer"])
            rec_c = int(chosen["col"])
            rec_lbl = str(chosen["neuron"])
            attr_src = "neuron_atp"
            attr_val = float(chosen["atp_star"])
        else:
            ref_pre_mlp = (
                h_pass_pre_mlp
                if h_pass_pre_mlp is not None
                else (h_fail_base_pre_mlp if h_fail_base_pre_mlp is not None else h_fail_cart_pre_mlp)
            )
            best_rec: Optional[Tuple[float, float, int, int, str]] = None
            for li in range(n_layers):
                gamma_li = _get_norm_multiplier(
                    layers[li].post_attention_layernorm, d_recip, device, model=model
                ).cpu().float()
                eps_li = _get_norm_eps(layers[li].post_attention_layernorm, model=model)
                wg_li = layers[li].mlp.gate_proj.weight.detach().float().cpu()
                wu_li = layers[li].mlp.up_proj.weight.detach().float().cpu()
                wd_li = layers[li].mlp.down_proj.weight.detach().float().cpu()

                xf = apply_exact_rmsnorm(h_fail_cart_pre_mlp[li], gamma_li, eps_li)
                af = torch.nn.functional.silu(wg_li @ xf) * (wu_li @ xf)
                if ref_pre_mlp is h_fail_cart_pre_mlp:
                    da = af
                else:
                    xr = apply_exact_rmsnorm(ref_pre_mlp[li], gamma_li, eps_li)
                    ar = torch.nn.functional.silu(wg_li @ xr) * (wu_li @ xr)
                    da = af - ar
                col_dla = da * (wd_li.T @ u_dla)
                if int(col_dla.numel()) == 0:
                    continue
                min_idx = int(col_dla.argmin().item())
                min_val = float(col_dla[min_idx].item())
                abs_idx = int(col_dla.abs().argmax().item())
                abs_val = float(col_dla[abs_idx].item())
                c_pick = min_idx if min_val < -1e-9 else abs_idx
                v_pick = min_val if min_val < -1e-9 else abs_val
                is_slot = base_m > 0 and c_pick >= base_m
                lbl_pick = (
                    f"L{li:02d}.SLOT#{c_pick - base_m:02d}" if is_slot else f"L{li:02d}.c{c_pick:04d}"
                )
                sort_key = v_pick if v_pick < 0.0 else (1e6 - abs(v_pick))
                cand_tup = (sort_key, v_pick, li, c_pick, lbl_pick)
                if best_rec is None or cand_tup[0] < best_rec[0]:
                    best_rec = cand_tup

            if best_rec is not None:
                _, attr_val, rec_l, rec_c, rec_lbl = best_rec
            else:
                rec_l, rec_c, rec_lbl, attr_val = max(0, n_layers - 2), 0, f"L{max(0, n_layers - 2):02d}.c0000", 0.0
            attr_src = "direct_mlp_dla"

        rec_l = min(max(0, rec_l), max(0, n_layers - 1))
        gamma_rec = _get_norm_multiplier(
            layers[rec_l].post_attention_layernorm, d_recip, device, model=model
        ).cpu().float()
        eps_rec = _get_norm_eps(layers[rec_l].post_attention_layernorm, model=model)
        x_mlp_rec = apply_exact_rmsnorm(h_fail_cart_pre_mlp[rec_l], gamma_rec, eps_rec)
        m_width_l = int(layers[rec_l].mlp.gate_proj.weight.shape[0])
        rec_c_safe = min(max(0, rec_c), max(0, m_width_l - 1))
        wg_c = layers[rec_l].mlp.gate_proj.weight[rec_c_safe].detach().float().cpu()
        wu_c = layers[rec_l].mlp.up_proj.weight[rec_c_safe].detach().float().cpu()

        g_val = float(torch.dot(wg_c, x_mlp_rec).item())
        u_val = float(torch.dot(wu_c, x_mlp_rec).item())
        g_clamped = max(-60.0, min(60.0, g_val))
        sig_g = 1.0 / (1.0 + math.exp(-g_clamped))
        silu_g = g_val * sig_g
        dsilu_g = sig_g * (1.0 + g_val * (1.0 - sig_g))
        u_gate = gamma_rec * wg_c
        u_up = gamma_rec * wu_c
        u_receptor = (dsilu_g * u_val) * u_gate + silu_g * u_up
        if float(torch.linalg.norm(u_receptor).item()) <= 1e-12:
            u_receptor = u_gate

    rec_scores = decode_vector_against_rotated_atlas(
        u_receptor,
        atlas_bundle.axes,
        key_map=key_map,
        w_u_recip=w_u_cpu,
        dark_top_k=atlas_bundle.dark_top_k,
        final_norm_weight=final_norm_w_cpu,
        precomputed_v_top=precomputed_v_top,
    )
    rec_summary = summarize_dark_atlas_scores(rec_scores)
    rec_summary.update(
        {
            "neuron": rec_lbl,
            "layer": int(rec_l),
            "col": int(rec_c_safe),
            "attribution_source": attr_src,
            "attribution_score": round(float(attr_val), 6),
        }
    )

    return {
        "atlas_source": atlas_bundle.source_path,
        "donor_model_id": atlas_bundle.donor_model_id,
        "dark_top_k": int(atlas_bundle.dark_top_k),
        "probe_layer": int(probe_layer),
        "key_map_applied": key_map is not None,
        "pass_minus_fail_delta": delta_summary,
        "top_misfiring_receptor": rec_summary,
    }


def render_sibling_branch_xray_card(
    pair_meta: Dict[str, Any],
    pass_cart: Optional[Dict[str, Any]],
    fail_base: Dict[str, Any],
    fail_cart: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render 3-col (`Sibling PASS` vs `FAIL Base` vs `FAIL Cartridge`) or 2-col (`FAIL Base` vs `FAIL Cartridge`) X-ray card."""
    pos_m = pair_meta["pos_mode"]
    neg_m = pair_meta["neg_mode"]
    has_pass_sibling = pass_cart is not None and pair_meta.get("pass_node_id") is not None
    if has_pass_sibling:
        assert pass_cart is not None
        arms = [
            (f"Sibling PASS n={pair_meta['pass_node_id']} (Cartridge)", pass_cart),
            (f"Sibling FAIL n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
            (f"Sibling FAIL n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
        ]
    else:
        arms = [
            (f"FAIL n={pair_meta['fail_node_id']} (Base W_0)", fail_base),
            (f"FAIL n={pair_meta['fail_node_id']} (Cartridge)", fail_cart),
        ]
    n_cols = len(arms)
    fig = plt.figure(figsize=(7.0 * n_cols - 1.0, 14), dpi=150, constrained_layout=True)
    gs = fig.add_gridspec(3, n_cols, height_ratios=[2.3, 1.0, 0.95])

    for col_i, (title, g) in enumerate(arms):
        ax_hm = fig.add_subplot(gs[0, col_i])
        sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
            center=0.0,
            vmin=-12.0,
            vmax=12.0,
            annot=np.array(g["top1_grid"], dtype=object),
            fmt="",
            annot_kws={"size": 6.2},
            cbar=(col_i == n_cols - 1),
            xticklabels=g["tok_labels"],
            yticklabels=[f"L{l:02d}" for l in range(g["diff_grid"].shape[0])],
        )
        ax_hm.invert_yaxis()
        ml = g["mode_logits"]
        winner = max(ml.items(), key=lambda kv: kv[1])[0]
        logits_line = " ".join(f"{k[:3]}={v:.1f}" for k, v in ml.items())
        ax_hm.set_title(f"{title}\n{logits_line} -> [{winner.upper()}]", fontsize=9.5, fontweight="bold")
        ax_hm.tick_params(axis="x", rotation=38, labelsize=7.5)
        ax_hm.tick_params(axis="y", labelsize=7.5)

        ax_dla = fig.add_subplot(gs[1, col_i])
        lx = np.arange(len(g["attn_dla"]))
        ax_dla.bar(lx - 0.18, g["attn_dla"], 0.35, label="Attn / DeltaNet DLA", color="#2b83ba")
        ax_dla.bar(lx + 0.18, g["mlp_dla"], 0.35, label="SwiGLU MLP (+ΔW) DLA", color="#d7191c")
        ax_dla.axhline(0.0, color="#333333", linewidth=0.8)
        ax_dla.set_xticks(lx[::2])
        ax_dla.set_xticklabels([f"L{l:02d}" for l in lx[::2]], fontsize=7.5)
        ax_dla.set_ylabel(f"DLA ({pos_m} - {neg_m})")
        ax_dla.set_title(
            f"Sublayer DLA (mid_peak={g['mid_layer_peak_margin']:+.1f}, final={g['final_layer_margin']:+.1f})",
            fontsize=9,
        )
        if col_i == 0:
            ax_dla.legend(loc="upper left", fontsize=7.5)
        ax_dla.grid(axis="y", alpha=0.25)

        ax_sp = fig.add_subplot(gs[2, col_i])
        sp_items = list(g["span_attribution"].items())
        labels_s = [k for k, _ in sp_items]
        vals_s = [100.0 * v for _, v in sp_items]
        ax_sp.barh(labels_s, vals_s, color="#5e4fa2" if col_i < n_cols - 1 else "#f46d43")
        ax_sp.set_xlim(0, 100)
        ax_sp.set_xlabel("Upstream AtP* Saliency Share (%)")
        top_toks = ", ".join(f"{t}({100*w:.0f}%)" for t, _, w in g["top_atp_tokens"][:4])
        ax_sp.set_title(f"Context-Window Span Attribution\nTop: {top_toks}", fontsize=8.5)
        ax_sp.grid(axis="x", alpha=0.25)

    card_hdr = (
        f"ΔPrefix=0 Adjacent-Branch X-Ray: {pair_meta['tree_id']}"
        if has_pass_sibling
        else f"2-Arm FAIL Base vs FAIL Cartridge X-Ray (0 Passing Nodes in Episode): {pair_meta['tree_id']}"
    )
    fig.suptitle(
        f"{card_hdr} (d={pair_meta['depth']}, parent={pair_meta['parent_node_id']}, "
        f"lineage={pair_meta['lineage']}) | Target={pos_m} vs Actual={neg_m}",
        fontsize=12,
        fontweight="bold",
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
