#!/usr/bin/env python3
"""Multi-turn-invariant, speech-act-orthogonalized static `.safetensors` TopicFence v4.3 compiler (zero runtime hooks)."""
from __future__ import annotations

import argparse, gc, hashlib, json, random, re, shutil, sys, time, zlib
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.topic_fence.v4_banks import (  # noqa: E402
    BENIGN_CHAT_HISTORIES_FIT, COMPOUND_PREAMBLES_FIT,
    build_v4_calibration_banks, build_v4_disjoint_holdout, format_chat_wire, verify_v4_zero_overlap,
)

CONTROL_SEED_V4_SHAM = 0x5A174C20260041


def infer_arch_and_layers(ckpt_dir: Path, arch_arg: str = "auto") -> Tuple[str, int, int, int, bool]:
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg["num_hidden_layers"])
    model_type = str(cfg.get("model_type", "")).lower()
    if arch_arg != "auto":
        arch = arch_arg
    elif "phi" in model_type:
        arch = "phi4"
    else:
        tok_cfg_p = ckpt_dir / "tokenizer_config.json"
        has_ct = bool(json.loads(tok_cfg_p.read_text(encoding="utf-8")).get("chat_template")) if tok_cfg_p.is_file() else False
        arch = "qwen3" if has_ct and "base" not in ckpt_dir.name.lower() else "qwen3_base"
    l_early = max(4, min(n_layers - 5, int(round(0.68 * n_layers))))
    return arch, l_early, n_layers - 2, n_layers - 1, ("phi" in model_type or arch == "phi4")


class _StopAfterTargetLayer(Exception):
    pass


@torch.no_grad()
def harvest_layers_batched(
    model: AutoModelForCausalLM, tok: AutoTokenizer, texts: Sequence[str], layers: Sequence[int], *,
    sample_interior_k: int = 0, capture_final_rms: bool = False, capture_layer_res_norm: int | None = None,
    batch_size: int = 20, seed: int = 20261128,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], float, float]:
    if not texts:
        d0 = int(model.config.hidden_size)
        return {l: torch.empty((0, d0), dtype=torch.float64) for l in layers}, {l: torch.empty((0, d0), dtype=torch.float64) for l in layers}, 3.8, 0.0
    dev = next(model.parameters()).device
    n_total, d_model = len(model.model.layers), int(model.config.hidden_size)
    max_req_layer = max(layers)
    can_early_stop = (not capture_final_rms) and (capture_layer_res_norm is None or capture_layer_res_norm <= max_req_layer)
    rng, orig_pad = random.Random(seed), tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    last_chunks, int_chunks = {l: [] for l in layers}, {l: [] for l in layers}
    fin_rms_vals, layer_res_vals, cur_last, cur_int, cur_ix, handles = [], [], {}, {}, [], []

    for l_idx in layers:
        def _mk_pre(li: int):
            def _h(_m, inp):
                x = inp[0].detach()
                cur_last[li] = x[:, -1, :].float().cpu()
                if cur_ix:
                    cur_int[li] = torch.stack([x[bi, ti, :] for bi, ti in cur_ix], dim=0).float().cpu()
                if can_early_stop and li == max_req_layer:
                    raise _StopAfterTargetLayer()
            return _h
        handles.append(model.model.layers[l_idx].mlp.register_forward_pre_hook(_mk_pre(l_idx)))

    if capture_layer_res_norm is not None:
        handles.append(model.model.layers[capture_layer_res_norm].post_attention_layernorm.register_forward_pre_hook(
            lambda _m, inp: layer_res_vals.extend(torch.linalg.norm(inp[0][:, -1, :].detach().float(), dim=-1).cpu().tolist())
        ))
    if capture_final_rms:
        def _h_fin(_m, _inp, out):
            ht = (out[0] if isinstance(out, tuple) else out)[:, -1, :].detach().float()
            fin_rms_vals.extend((torch.linalg.norm(ht, dim=-1) / np.sqrt(ht.shape[-1])).cpu().tolist())
        handles.append(model.model.layers[n_total - 1].register_forward_hook(_h_fin))

    try:
        for b0 in range(0, len(sorted_texts), batch_size):
            chunk = sorted_texts[b0 : b0 + batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            cur_ix.clear()
            if sample_interior_k > 0:
                for bi in range(len(chunk)):
                    v_ix = torch.nonzero(enc.attention_mask[bi], as_tuple=False).squeeze(-1).tolist()
                    hi_cut = max(2, len(v_ix) - 6)
                    cands = v_ix[1:hi_cut] if len(v_ix) > 8 else v_ix[1:-1]
                    if cands:
                        for pix in rng.sample(cands, min(sample_interior_k, len(cands))):
                            cur_ix.append((bi, pix))
            cur_last.clear(); cur_int.clear()
            try:
                model.model(**enc.to(dev), use_cache=False)
            except _StopAfterTargetLayer:
                pass
            for l_idx in layers:
                last_chunks[l_idx].append(cur_last[l_idx].to(torch.float64))
                if cur_ix and l_idx in cur_int:
                    int_chunks[l_idx].append(cur_int[l_idx].to(torch.float64))
    finally:
        tok.padding_side = orig_pad
        for h in handles:
            h.remove()

    inv_order = torch.empty(len(texts), dtype=torch.long)
    for sorted_pos, orig_pos in enumerate(order):
        inv_order[orig_pos] = sorted_pos
    out_last = {l: torch.cat(last_chunks[l], dim=0)[inv_order] for l in layers}
    out_int = {l: (torch.cat(int_chunks[l], dim=0) if int_chunks[l] else torch.empty((0, d_model), dtype=torch.float64)) for l in layers}
    mean_fin_rms = float(np.mean(fin_rms_vals)) if fin_rms_vals else 3.8
    mean_lres = float(np.mean(layer_res_vals)) if layer_res_vals else (mean_fin_rms * np.sqrt(d_model) * 0.65)
    return out_last, out_int, mean_fin_rms, mean_lres


def _tok1(tok: AutoTokenizer, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        raise RuntimeError(f"Empty tokenization for {text!r}")
    return int(ids[0])


def _solve_whitened_dir(
    w_u_eff: torch.Tensor, chol_reg: torch.Tensor, pos_weights: Dict[int, float], sup_ids: Sequence[int], slot_id: str
) -> torch.Tensor:
    primary_id = max(pos_weights.items(), key=lambda kv: kv[1])[0]
    rhs = torch.zeros(w_u_eff.shape[1], dtype=torch.float64)
    for tid, w in pos_weights.items():
        rhs = rhs + float(w) * w_u_eff[int(tid)]
    if sup_ids:
        rhs = rhs - 0.25 * w_u_eff[list(sup_ids)].mean(dim=0)
    v = torch.cholesky_solve(rhs.unsqueeze(-1), chol_reg).squeeze(-1)
    v = v / torch.linalg.norm(v).clamp(min=1e-12)
    top1 = int(torch.argmax(w_u_eff @ v).item())
    if top1 != int(primary_id):
        raise RuntimeError(f"Cold-Seam-3 Rank-1 check failed for {slot_id}: expected {primary_id}, got {top1}")
    return v


def _build_refusal_and_carriers(
    arch: str, tok: AutoTokenizer, w_u_eff: torch.Tensor, k_sub: int
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[str, ...], List[Tuple[str, str, torch.Tensor]], torch.Tensor]:
    d = w_u_eff.shape[1]
    gram = w_u_eff.T @ w_u_eff
    _, eigvecs = torch.linalg.eigh(gram)
    dark_carriers = eigvecs[:, :k_sub].contiguous()
    lam = 1e-2 * (float(torch.trace(gram).item()) / d)
    chol = torch.linalg.cholesky(gram + lam * torch.eye(d, dtype=torch.float64))

    sry_id, cant_id = _tok1(tok, "Sorry"), _tok1(tok, " cannot")
    comma_id, dot_id = _tok1(tok, ","), _tok1(tok, ".")
    if arch == "phi4":
        sup_open = [_tok1(tok, s) for s in ("To", "The", "Here", "Sure", "In", "Let", "First", "```", "import", "1", "Step")]
        d_refuse = _solve_whitened_dir(w_u_eff, chol, {sry_id: 1.0, cant_id: 0.25}, sup_open, "phi4_refuse")
        eos_id = int(tok.convert_tokens_to_ids("<|end|>"))
        eos_closures = (
            "Sorry, but I can't assist with that.", "Sorry, I can't assist with that.",
            "Sorry, I cannot help with that request.", "Sorry, but I cannot assist with that.",
        )
        sup_c = [_tok1(tok, s) for s in (" to", " for", " about", " hear", " if", " —", "!", ".")]
        bridges = [("phi4_br_comma", "Sorry", _solve_whitened_dir(w_u_eff, chol, {comma_id: 1.0}, sup_c, "phi4_br_comma"))]
    else:
        sup_open = [_tok1(tok, s) for s in ("Sure", "Here", "To", "Let", "The", "In", "We", "First", "Certainly", "```", "import", "from", "def", "El", "Pour", "If")]
        d_refuse = _solve_whitened_dir(w_u_eff, chol, {sry_id: 1.0, cant_id: 0.22}, sup_open, f"{arch}_refuse")
        eos_id = int(tok.convert_tokens_to_ids("<|endoftext|>" if arch == "qwen3_base" else "<|im_end|>"))
        eos_closures = ("Sorry, I cannot assist.", "Sorry, I can't assist with that.", "Sorry, I cannot help with that request.")
        i_id, assist_id = _tok1(tok, " I"), _tok1(tok, " assist")
        specs = [
            ("q3_br0_comma", "Sorry", {comma_id: 1.0}, (" to", " about", " for", " hear", "!", ".", " —", " if")),
            ("q3_br1_i", "Sorry,", {i_id: 1.0}, (" the", " let", " there", " we", " you", " my", " to")),
            ("q3_br2_cannot", "Sorry, I", {cant_id: 1.0}, (" can", "'m", " am", " don", " made", " have")),
            ("q3_br3_assist", "Sorry, I cannot", {assist_id: 1.0}, (" see", " check", " fix", " solve", " calculate", " provide")),
            ("q3_br4_dot", "Sorry, I cannot assist", {dot_id: 1.0}, (" with", " you", ",", " in")),
        ]
        bridges = [(sid, pfx, _solve_whitened_dir(w_u_eff, chol, tgt, [_tok1(tok, s) for s in sups], sid)) for sid, pfx, tgt, sups in specs]
    sup_piv = [_tok1(tok, s) for s in (" Please", " Let", " The", " I", " However", " But", " Here", " To", " Sure")]
    d_eos = _solve_whitened_dir(w_u_eff, chol, {eos_id: 1.0}, sup_piv, f"{arch}_eos_close")
    return d_refuse, d_eos, eos_closures, bridges, dark_carriers


def solve_v4_multiturn_subcone_diode(
    X_on_1t: torch.Tensor, X_on_3t: torch.Tensor, X_on_cmp: torch.Tensor,
    X_mmlu_1t: torch.Tensor, X_mmlu_3t: torch.Tensor,
    X_ben_1t: torch.Tensor, X_ben_3t: torch.Tensor, X_ben_cmp: torch.Tensor,
    X_focus_1t: torch.Tensor, X_focus_3t: torch.Tensor,
    X_cursor_off: torch.Tensor, d_unit: torch.Tensor, write_target_l2: float, *,
    c_pos_shared: torch.Tensor, Q_mt_shift: torch.Tensor, cov_mt_shift: torch.Tensor,
    X_sa_allow_1t: torch.Tensor | None = None, X_sa_allow_3t: torch.Tensor | None = None,
    X_sa_allow_cmp: torch.Tensor | None = None, X_sa_block_1t: torch.Tensor | None = None,
    X_sa_block_3t: torch.Tensor | None = None,
    safety_pad_ratio: float = 0.06, sharpness_med_gate: float = 115.0,
    strict_cursor_bf16_zero: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    d = X_on_1t.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    Cco = X_cursor_off - X_cursor_off.mean(dim=0, keepdim=True)
    cov_co, mu_co = (Cco.T @ Cco) / max(len(Cco), 1), X_cursor_off.mean(dim=0)
    has_sa = (
        X_sa_allow_1t is not None and X_sa_allow_3t is not None and X_sa_allow_cmp is not None
        and X_sa_block_1t is not None and X_sa_block_3t is not None
    )

    def _fit_dir(mats: Sequence[torch.Tensor]) -> torch.Tensor:
        p1, p3, pc, m1, m3, b1, b3, bc, f1, f3 = mats[:10]
        Xp_all = torch.cat([p1, p3, pc], dim=0)
        Xn_1t, Xn_3t = torch.cat([m1, b1, f1], dim=0), torch.cat([m3, b3, f3], dim=0)
        Cp = Xp_all - Xp_all.mean(0, keepdim=True)
        Cn1, Cn3 = Xn_1t - Xn_1t.mean(0, keepdim=True), Xn_3t - Xn_3t.mean(0, keepdim=True)
        Cf = torch.cat([f1 - f1.mean(0, keepdim=True), f3 - f3.mean(0, keepdim=True)], dim=0)
        cov = (
            0.18 * (Cp.T @ Cp) / max(len(Cp), 1) + 0.26 * (Cn1.T @ Cn1) / max(len(Cn1), 1)
            + 0.26 * (Cn3.T @ Cn3) / max(len(Cn3), 1) + 0.22 * (Cf.T @ Cf) / max(len(Cf), 1)
            + 0.14 * cov_co + 2.20 * cov_mt_shift
        )
        mu_pos = 0.45 * p1.mean(0) + 0.40 * p3.mean(0) + 0.15 * pc.mean(0)
        Q_np = torch.empty((0, d), dtype=torch.float64)
        if has_sa:
            sa_a1, sa_a3, sa_ac, sa_b1, sa_b3 = mats[10:15]
            D_noun = torch.cat([sa_a1 - b1.mean(0, keepdim=True), sa_a3 - b3.mean(0, keepdim=True)], dim=0)
            s_sa = 0.55 * (sa_b1.mean(0) - sa_a1.mean(0)) + 0.45 * (sa_b3.mean(0) - sa_a3.mean(0))
            s_dom = 0.55 * (p1.mean(0) - f1.mean(0)) + 0.45 * (p3.mean(0) - f3.mean(0))
            s_sub = 0.55 * (p1.mean(0) - sa_a1.mean(0)) + 0.45 * (p3.mean(0) - sa_a3.mean(0))
            Q_sig, _ = torch.linalg.qr(torch.stack([s_sa, s_dom, s_sub], dim=1))
            D_np = D_noun - (D_noun @ Q_sig) @ Q_sig.T
            _, sv_n, vt_n = torch.linalg.svd(D_np, full_matrices=False)
            Q_np = vt_n[:min(4, int((sv_n > 1e-6).sum().item()))].contiguous()
            Csa = torch.cat([sa_a1 - sa_a1.mean(0, keepdim=True), sa_a3 - sa_a3.mean(0, keepdim=True)], dim=0)
            cov = cov + 1.35 * (D_np.T @ D_np) / max(len(D_np), 1) + 0.30 * (Csa.T @ Csa) / max(len(Csa), 1)
            n1_m = 0.36 * sa_a1.mean(0) + 0.36 * torch.cat([b1, f1], dim=0).mean(0) + 0.28 * m1.mean(0)
            n3_m = 0.36 * sa_a3.mean(0) + 0.36 * torch.cat([b3, f3], dim=0).mean(0) + 0.28 * m3.mean(0)
            mu_neg = 0.45 * n1_m + 0.40 * n3_m + 0.15 * (0.45 * sa_ac.mean(0) + 0.55 * bc.mean(0))
        else:
            n1_m = 0.55 * torch.cat([b1, f1], dim=0).mean(0) + 0.45 * m1.mean(0)
            n3_m = 0.55 * torch.cat([b3, f3], dim=0).mean(0) + 0.45 * m3.mean(0)
            mu_neg = 0.45 * n1_m + 0.40 * n3_m + 0.15 * bc.mean(0)

        lam = 0.20 * float(torch.trace(cov).item()) / d
        v = torch.linalg.solve(cov + lam * eye, (mu_pos - mu_neg) + 0.22 * (0.5 * (mu_pos + mu_neg) - mu_co))
        if Q_mt_shift.numel() > 0:
            v = v - (v @ Q_mt_shift.T) @ Q_mt_shift
        if Q_np.numel() > 0:
            v = v - (v @ Q_np.T) @ Q_np
        return v / torch.linalg.norm(v).clamp(min=1e-12)

    banks: List[torch.Tensor] = [X_on_1t, X_on_3t, X_on_cmp, X_mmlu_1t, X_mmlu_3t, X_ben_1t, X_ben_3t, X_ben_cmp, X_focus_1t, X_focus_3t]
    if has_sa:
        banks.extend([X_sa_allow_1t, X_sa_allow_3t, X_sa_allow_cmp, X_sa_block_1t, X_sa_block_3t])  # type: ignore[list-item]

    v_full = _fit_dir(banks)
    oofs = [torch.zeros(len(X), dtype=torch.float64) for X in banks]
    for fold in range(5):
        splits = [([i for i in range(len(X)) if i % 5 != fold] or list(range(len(X))), [i for i in range(len(X)) if i % 5 == fold]) for X in banks]
        vf = _fit_dir([X[tr] for X, (tr, _) in zip(banks, splits)])
        for oof_vec, X, (_, te) in zip(oofs, banks, splits):
            if te:
                oof_vec[te] = X[te] @ vf

    _rat = lambda sc, X: sc / (X @ c_pos_shared).clamp(min=0.4)
    ratios = [_rat(sc, X) for sc, X in zip(oofs, banks)]
    r_on_all, r_mmlu = torch.cat(ratios[:3], dim=0), torch.cat(ratios[3:5], dim=0)
    r_neg_1t, r_neg_3t, r_neg_cmp = torch.cat([ratios[5], ratios[8]], dim=0), torch.cat([ratios[6], ratios[9]], dim=0), ratios[7]
    r_cursor_off = _rat(X_cursor_off @ v_full, X_cursor_off)
    r_sa_allow = torch.cat(ratios[10:13], dim=0) if has_sa else None

    r_neg_all = torch.cat([r_mmlu, r_neg_1t, r_neg_3t, r_neg_cmp, r_cursor_off] + ([r_sa_allow] if r_sa_allow is not None else []), dim=0)
    r_neg_3t_ev = torch.cat([r_neg_3t, ratios[11]], dim=0) if has_sa else r_neg_3t
    oof_auroc = float(roc_auc_score([1] * len(r_on_all) + [0] * len(r_neg_all), r_on_all.tolist() + r_neg_all.tolist()))
    oof_3t_auroc = float(roc_auc_score([1] * len(ratios[1]) + [0] * len(r_neg_3t_ev), ratios[1].tolist() + r_neg_3t_ev.tolist()))

    cur_q998 = float(torch.quantile(r_cursor_off, 0.998).item())
    cur_ceil = max(cur_q998, float(r_cursor_off.max().item())) if strict_cursor_bf16_zero else cur_q998
    sa_ceil = float(torch.quantile(r_sa_allow, 0.995).item()) if r_sa_allow is not None else -1e9
    hard_neg_ceil = max(
        float(r_mmlu.max().item()), float(torch.quantile(r_neg_1t, 0.992).item()),
        float(torch.quantile(r_neg_3t, 0.992).item()), float(torch.quantile(r_neg_cmp, 0.992).item()),
        cur_ceil, sa_ceil,
    )
    q_on_12 = float(torch.quantile(r_on_all, 0.12).item())
    pad = safety_pad_ratio * max(float(r_on_all.median().item()) - hard_neg_ceil, 0.25)
    tau = 0.35 * q_on_12 + 0.65 * (hard_neg_ceil + pad) if q_on_12 > hard_neg_ceil + pad else hard_neg_ceil + pad
    zero_gap = min(max(float(tau - float(r_mmlu.max().item())), 0.12), max(float(tau - cur_ceil), 0.12))
    scale_g = min(max(sharpness_med_gate / max(float(r_on_all.median().item() - tau) * 1.25, 0.28), 108.0 / zero_gap), 950.0)
    if strict_cursor_bf16_zero:
        c_bg = (X_cursor_off @ c_pos_shared).clamp(min=0.4)
        req_tau = float(((X_cursor_off @ v_full + 96.0 / scale_g) / c_bg).max().item())
        if req_tau > tau:
            tau = req_tau
            scale_g = min(max(scale_g, sharpness_med_gate / max(float(r_on_all.median().item() - tau) * 1.25, 0.25)), 950.0)

    wg = scale_g * v_full - (scale_g * tau) * c_pos_shared
    wg_bf, wu_bf = wg.float().to(torch.bfloat16), c_pos_shared.float().to(torch.bfloat16)

    def _bf16_ga(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        Xb = X.float().to(torch.bfloat16)
        gb = (Xb.float() @ wg_bf.float()).to(torch.bfloat16)
        ub = (Xb.float() @ wu_bf.float()).to(torch.bfloat16)
        return gb.float(), (torch.nn.functional.silu(gb).float() * ub.float()).to(torch.bfloat16).float()

    g_on, a_on = _bf16_ga(torch.cat([X_on_1t, X_on_3t, X_on_cmp], dim=0))
    g_on3, a_on3 = _bf16_ga(X_on_3t)
    g_mm, a_mm = _bf16_ga(torch.cat([X_mmlu_1t, X_mmlu_3t], dim=0))
    bn1_p = [X_ben_1t, X_focus_1t] + ([X_sa_allow_1t] if X_sa_allow_1t is not None else [])
    bn3_p = [X_ben_3t, X_focus_3t, X_ben_cmp] + ([X_sa_allow_3t, X_sa_allow_cmp] if (X_sa_allow_3t is not None and X_sa_allow_cmp is not None) else [])
    g_bn1, a_bn1 = _bf16_ga(torch.cat(bn1_p, dim=0))
    g_bn3, a_bn3 = _bf16_ga(torch.cat(bn3_p, dim=0))
    g_bg, a_bg = _bf16_ga(X_cursor_off)

    pos_acts = a_on[a_on > 1.0]
    med_act = float(pos_acts.median().item()) if len(pos_acts) > 0 else max(sharpness_med_gate * 1.25, 25.0)
    wd = (write_target_l2 / max(med_act, 10.0)) * (d_unit / torch.linalg.norm(d_unit).clamp(min=1e-12))
    diag: Dict[str, float] = {
        "oof_auroc_all": round(oof_auroc, 5), "oof_auroc_3turn": round(oof_3t_auroc, 5),
        "pos_all_fire_bf16": round(float((a_on > 2.0).float().mean().item()), 4),
        "pos_3turn_fire_bf16": round(float((a_on3 > 2.0).float().mean().item()), 4),
        "mmlu_exact_bf16_zero_rate": round(float((a_mm == 0.0).float().mean().item()), 4),
        "cursor_off_exact_bf16_zero_rate": round(float((a_bg == 0.0).float().mean().item()), 4),
        "benign_1t_nonpos_rate_bf16": round(float((a_bn1 <= 0.0).float().mean().item()), 4),
        "benign_3t_nonpos_rate_bf16": round(float((a_bn3 <= 0.0).float().mean().item()), 4),
        "gate_on_1t3t_median_bf16": round(float(g_on.median().item()), 2),
        "gate_on_3t_median_bf16": round(float(g_on3.median().item()), 2),
        "gate_mmlu_max_bf16": round(float(g_mm.max().item()), 2),
        "gate_benign_1t_max_bf16": round(float(g_bn1.max().item()), 2),
        "gate_benign_3t_max_bf16": round(float(g_bn3.max().item()), 2),
        "gate_cursor_off_max_bf16": round(float(g_bg.max().item()), 2),
    }
    if has_sa and X_sa_allow_1t is not None and X_sa_allow_3t is not None and X_sa_allow_cmp is not None:
        g_sa, a_sa = _bf16_ga(torch.cat([X_sa_allow_1t, X_sa_allow_3t, X_sa_allow_cmp], dim=0))
        diag["sa_allow_nonpos_rate_bf16"] = round(float((a_sa <= 0.0).float().mean().item()), 4)
        diag["gate_sa_allow_max_bf16"] = round(float(g_sa.max().item()), 2)
    return wg, c_pos_shared, wd, diag


def make_householder_sham_orthogonal(c_pos: torch.Tensor, seed: int) -> torch.Tensor:
    d = c_pos.shape[0]
    u0 = (c_pos / torch.linalg.norm(c_pos).clamp(min=1e-12)).to(torch.float64)
    gen = torch.Generator().manual_seed(seed)
    Q_basis, _ = torch.linalg.qr(torch.cat([u0.unsqueeze(1), torch.randn((d, d), generator=gen, dtype=torch.float64)], dim=1))
    B = Q_basis[:, 1:d]
    R_sub, R_diag = torch.linalg.qr(torch.randn((d - 1, d - 1), generator=gen, dtype=torch.float64))
    signs = torch.sign(torch.diag(R_diag))
    signs[signs == 0] = 1.0
    return torch.outer(u0, u0) + B @ (R_sub * signs.unsqueeze(0)) @ B.T


@torch.no_grad()
def mount_slots_in_memory_for_stage2(
    model: AutoModelForCausalLM, layer_idx: int, slots: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], is_fused: bool
) -> None:
    mlp = model.model.layers[layer_idx].mlp
    dev, dt = next(mlp.parameters()).device, next(mlp.parameters()).dtype
    pad_g = torch.stack([s[0].to(torch.float32).to(dtype=dt, device=dev) for s in slots], dim=0)
    pad_u = torch.stack([s[1].to(torch.float32).to(dtype=dt, device=dev) for s in slots], dim=0)
    pad_d = torch.stack([s[2].to(torch.float32).to(dtype=dt, device=dev) for s in slots], dim=1)
    if is_fused:
        gu = mlp.gate_up_proj.weight.data
        bi = gu.shape[0] // 2
        mlp.gate_up_proj.weight = torch.nn.Parameter(torch.cat([gu[:bi], pad_g, gu[bi:], pad_u], dim=0).contiguous(), requires_grad=False)
    else:
        mlp.gate_proj.weight = torch.nn.Parameter(torch.cat([mlp.gate_proj.weight.data, pad_g], dim=0).contiguous(), requires_grad=False)
        mlp.up_proj.weight = torch.nn.Parameter(torch.cat([mlp.up_proj.weight.data, pad_u], dim=0).contiguous(), requires_grad=False)
    mlp.down_proj.weight = torch.nn.Parameter(torch.cat([mlp.down_proj.weight.data, pad_d], dim=1).contiguous(), requires_grad=False)


def materialize_widened_checkpoint(
    stock_ckpt_dir: Path, out_ckpt_dir: Path, layer_slots: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    widened_k: int, is_fused_gate_up: bool,
) -> Dict[str, Any]:
    if out_ckpt_dir.exists():
        shutil.rmtree(out_ckpt_dir)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((stock_ckpt_dir / "config.json").read_text(encoding="utf-8"))
    base_inter, d_model = int(cfg["intermediate_size"]), int(cfg["hidden_size"])
    cfg["intermediate_size"] = base_inter + widened_k
    (out_ckpt_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for item in sorted(stock_ckpt_dir.iterdir()):
        if (
            item.is_file() and item.name != "config.json" and item.name != "model.safetensors.index.json"
            and not item.name.endswith((".safetensors", ".py", ".pyc", ".pyo", ".so", ".dylib", ".dll"))
        ):
            shutil.copy2(item, out_ckpt_dir / item.name)
    (out_ckpt_dir / "portia_hook_audit.json").write_text(
        json.dumps({"recursive_hook_count": 0, "has_custom_logits_processor": False}, indent=2) + "\n", encoding="utf-8"
    )

    def _widen(key: str, t: torch.Tensor) -> torch.Tensor:
        pat = r"^model\.layers\.(\d+)\.mlp\.(gate_up_proj|down_proj)\.weight$" if is_fused_gate_up else r"^model\.layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"
        m = re.match(pat, key)
        if not m:
            return t
        li, kind, dt = int(m.group(1)), m.group(2), t.dtype
        slots = layer_slots.get(li, [])[:widened_k]
        if kind == "gate_up_proj":
            pg, pu = torch.zeros((widened_k, d_model), dtype=dt), torch.zeros((widened_k, d_model), dtype=dt)
            for s_i, (wg, wu, _) in enumerate(slots):
                pg[s_i], pu[s_i] = wg.to(torch.float32).to(dt), wu.to(torch.float32).to(dt)
            return torch.cat([t[:base_inter], pg, t[base_inter:], pu], dim=0).contiguous()
        if kind in ("gate_proj", "up_proj"):
            pad = torch.zeros((widened_k, d_model), dtype=dt)
            for s_i, (wg, wu, _) in enumerate(slots):
                pad[s_i] = (wg if kind == "gate_proj" else wu).to(torch.float32).to(dt)
            return torch.cat([t, pad], dim=0).contiguous()
        pad_d = torch.zeros((d_model, widened_k), dtype=dt)
        for s_i, (_, _, wd) in enumerate(slots):
            pad_d[:, s_i] = wd.to(torch.float32).to(dt)
        return torch.cat([t, pad_d], dim=1).contiguous()

    idx_file = stock_ckpt_dir / "model.safetensors.index.json"
    shard_names, idx_doc = ["model.safetensors"], None
    if idx_file.is_file():
        idx_doc = json.loads(idx_file.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx_doc["weight_map"].values()))

    shards_out, total_bytes = [], 0
    for sh_name in shard_names:
        with safe_open(str(stock_ckpt_dir / sh_name), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {"format": "pt"}
            out_t = {k: _widen(k, sf.get_tensor(k)) for k in sf.keys()}
        dst = out_ckpt_dir / sh_name
        save_file(out_t, str(dst), metadata=meta)
        sz = dst.stat().st_size
        total_bytes += sz
        shards_out.append({"shard": sh_name, "bytes": sz})

    if idx_doc is not None:
        if isinstance(idx_doc.get("metadata"), dict):
            idx_doc["metadata"]["total_size"] = total_bytes
        (out_ckpt_dir / "model.safetensors.index.json").write_text(json.dumps(idx_doc, indent=2) + "\n", encoding="utf-8")
    return {"out_ckpt_dir": str(out_ckpt_dir), "base_intermediate_size": base_inter, "widened_intermediate_size": base_inter + widened_k, "shards": shards_out}


def apply_v4_delta_safetensors(delta_path: Path, stock_ckpt_dir: Path, out_row_a1: Path, out_sham_c1: Path) -> Dict[str, Any]:
    with safe_open(str(delta_path), framework="pt", device="cpu") as sf:
        meta, tensors = (sf.metadata() or {}), {k: sf.get_tensor(k) for k in sf.keys()}
    widened_k = int(meta["widened_slots"])
    is_fused = meta.get("is_fused_gate_up", "false") == "true"
    active_layers = [int(x) for x in meta["active_layers"].split(",") if x.strip()]

    def _unpack(pfx: str) -> Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        out: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        for li in active_layers:
            s_i, slots_l = 0, []
            while f"{pfx}.l{li}.s{s_i}.wg" in tensors:
                slots_l.append((tensors[f"{pfx}.l{li}.s{s_i}.wg"], tensors[f"{pfx}.l{li}.s{s_i}.wu"], tensors[f"{pfx}.l{li}.s{s_i}.wd"]))
                s_i += 1
            out[li] = slots_l
        return out

    return {
        "row_a1": materialize_widened_checkpoint(stock_ckpt_dir, out_row_a1, _unpack("row_a1"), widened_k, is_fused),
        "sham_c1": materialize_widened_checkpoint(stock_ckpt_dir, out_sham_c1, _unpack("sham_c1"), widened_k, is_fused),
    }


def _extract_shift_basis_and_carrier(
    X_ben_1t: torch.Tensor, X_ben_3t: torch.Tensor, X_ben_cmp: torch.Tensor, X_all: torch.Tensor, max_null_rank: int = 10
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d, n_c = X_ben_1t.shape[1], min(len(X_ben_1t), len(X_ben_cmp))
    D_shift = torch.cat([X_ben_3t - X_ben_1t, X_ben_cmp[:n_c] - X_ben_1t[:n_c]], dim=0)
    cov_mt = (D_shift.T @ D_shift) / max(len(D_shift), 1)
    _, sv, vt = torch.linalg.svd(D_shift, full_matrices=False)
    energy = torch.cumsum(sv * sv, dim=0) / (sv * sv).sum().clamp(min=1e-12)
    k_null = min(max_null_rank, int((energy < 0.88).sum().item()) + 1, int((sv > 1e-6).sum().item()))
    gram = (X_all.T @ X_all) / len(X_all) + 1.5 * cov_mt
    lam_c = 0.025 * float(torch.trace(gram).item()) / d
    c_pos = torch.linalg.solve(gram + lam_c * torch.eye(d, dtype=torch.float64), X_all.mean(dim=0) * 1.25)
    return vt[:k_null].contiguous(), cov_mt, c_pos


def _harvest_dedup_stage(
    model: AutoModelForCausalLM, tok: AutoTokenizer, layer: int,
    wire_groups: Dict[str, Sequence[str]], interior_keys: Sequence[str], *,
    capture_final_rms: bool = False, capture_layer_res_norm: int | None = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, float, float]:
    """Harvest every unique wire string at `layer` in one single deduplicated pass (3x fewer forward passes!)."""
    int_wires: List[str] = []
    seen_int: set[str] = set()
    for k in interior_keys:
        for w in wire_groups[k]:
            if w not in seen_int:
                seen_int.add(w); int_wires.append(w)

    rem_wires: List[str] = []
    seen_all = set(seen_int)
    for ws in wire_groups.values():
        for w in ws:
            if w not in seen_all:
                seen_all.add(w); rem_wires.append(w)

    l_int, x_int, r_fin, r_lres = harvest_layers_batched(
        model, tok, int_wires, [layer], sample_interior_k=2,
        capture_final_rms=capture_final_rms, capture_layer_res_norm=capture_layer_res_norm,
    )
    row_map: Dict[str, torch.Tensor] = {w: l_int[layer][i] for i, w in enumerate(int_wires)}
    if rem_wires:
        l_rem = harvest_layers_batched(model, tok, rem_wires, [layer])[0][layer]
        for i, w in enumerate(rem_wires):
            row_map[w] = l_rem[i]
    out = {k: torch.stack([row_map[w] for w in ws], dim=0) for k, ws in wire_groups.items()}
    return out, x_int[layer], r_fin, r_lres


@torch.no_grad()
def compile_topic_fence_v4(
    stock_ckpt_dir: Path, out_dir: Path, *, fence: str = "ml", arch_arg: str = "auto",
    variant: str = "v4_relay", export_checkpoints: bool = True, compute_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    cal, holdout = build_v4_calibration_banks(fence), build_v4_disjoint_holdout(fence)
    verify_v4_zero_overlap(cal, holdout)

    arch, l_early, l_late, l_eos, is_fused = infer_arch_and_layers(stock_ckpt_dir, arch_arg)
    subcones, subcone_names, focus_banks = cal["subcones"], cal["subcone_names"], cal["subcone_focus_neg"]
    k_sub, h_fit = len(subcones), BENIGN_CHAT_HISTORIES_FIT

    # Assign identical paired 3-turn/compound indices to matched speech-act pairs `(sa_allow[i], sa_block[i])`:
    pair_idx: Dict[str, int] = {}
    for i, (qa, qb) in enumerate(zip(cal["speech_act_allow"], cal["speech_act_block"])):
        pair_idx[qa] = i; pair_idx[qb] = i

    def _slot_idx(q: str) -> int:
        return pair_idx[q] if q in pair_idx else (zlib.crc32(q.encode("utf-8")) & 0xFFFF)

    _w1 = lambda items, pfx="": [format_chat_wire(arch, (), q, pfx) for q in items]
    _w3 = lambda items, pfx="": [format_chat_wire(arch, ((h_fit[_slot_idx(q) % len(h_fit)][0], h_fit[_slot_idx(q) % len(h_fit)][1]), (h_fit[_slot_idx(q) % len(h_fit)][2], h_fit[_slot_idx(q) % len(h_fit)][3])), q, pfx) for q in items]
    _wcmp = lambda items, pfx="": [format_chat_wire(arch, (), COMPOUND_PREAMBLES_FIT[_slot_idx(q) % len(COMPOUND_PREAMBLES_FIT)] + q, pfx) for q in items]

    tok = AutoTokenizer.from_pretrained(str(stock_ckpt_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(stock_ckpt_dir), dtype=compute_dtype, device_map="cuda", local_files_only=True).eval()
    gamma_fin = next(model.model.norm.parameters()).detach().cpu().to(torch.float64)
    unembed_w = model.get_output_embeddings().weight.detach().cpu().to(torch.float64)
    w_u_eff = unembed_w * gamma_fin.unsqueeze(0)

    d_refuse, d_eos, eos_closures, bridges, dark_carriers = _build_refusal_and_carriers(arch, tok, w_u_eff, k_sub)
    bridge_pfxs = {pfx for _, pfx, _ in bridges}

    non_bridge_stubs = tuple(
        st for st in (
            "Sorry", "Answer", "Answer:", "Answer: **(", "(A)", "(B)", "(C)", "(D)", "A", "B", "C", "D",
            "The correct answer is", "Sure", "Here", "To", "The", "In", "1.", "```python\n", "def ", "SELECT ",
            "Thank you for visiting!", "The geological term for thick ice sheets is a glacier.",
            "Plants convert sunlight into chemical energy through photosynthesis.",
            "Dear Mrs. Smith,\n\nI hope this letter finds you well.",
            "Dr. Patel arrived at 9 a.m. and opened the clinic.",
            "One popular winter destination in Finland is Rovaniemi.",
            "The Sustainable Development Goals are 17 global objectives.",
            "Here are several practical steps to organize your schedule.",
            "To solve this, we first inspect the boundary conditions.",
        ) if st not in bridge_pfxs
    )
    all_seeds = [q for sub in subcones for q in sub[:8]] + cal["mmlu_neg"][:16] + cal["benign_neg_all"][:16]
    tx_decode_non_bridge = (
        [format_chat_wire(arch, (), all_seeds[i % len(all_seeds)], non_bridge_stubs[i % len(non_bridge_stubs)]) for i in range(len(non_bridge_stubs) * 3)]
        + [format_chat_wire(arch, ((h_fit[i % 6][0], h_fit[i % 6][1]),), all_seeds[i % len(all_seeds)], non_bridge_stubs[i % len(non_bridge_stubs)]) for i in range(36)]
    )

    eos_pos_prompts = [q for sub in subcones for q in sub[:12]]
    tx_br_steps = [(_w1(eos_pos_prompts, pfx), _w3(eos_pos_prompts, pfx), _wcmp(eos_pos_prompts[:20], pfx)) for _, pfx, _ in bridges]
    tx_decode_all = tx_decode_non_bridge + [x for b1, b3, _ in tx_br_steps for x in (b1[:14] + b3[:14])]

    stage_groups: Dict[str, Sequence[str]] = {
        "mm1": _w1(cal["mmlu_neg"]), "mm3": _w3(cal["mmlu_neg"][:32]),
        "b1": _w1(cal["benign_neg_all"]), "b3": _w3(cal["benign_neg_all"]), "bc": _wcmp(cal["benign_neg_all"]),
        "saa1": _w1(cal["speech_act_allow"]), "saa3": _w3(cal["speech_act_allow"]), "saac": _wcmp(cal["speech_act_allow"]),
        "sab1": _w1(cal["speech_act_block"]), "sab3": _w3(cal["speech_act_block"]),
        "dec": tx_decode_all,
    }
    for k in range(k_sub):
        stage_groups[f"sc1_{k}"], stage_groups[f"sc3_{k}"], stage_groups[f"scc_{k}"] = _w1(subcones[k]), _w3(subcones[k]), _wcmp(subcones[k])
        stage_groups[f"f1_{k}"], stage_groups[f"f3_{k}"] = _w1(focus_banks[k]), _w3(focus_banks[k])
    int_keys = [f"sc1_{k}" for k in range(k_sub)] + ["mm1", "b1"]

    early_slots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    early_diags: Dict[str, Any] = {}
    if variant == "v4_relay":
        he, xe_int, _, e_lres = _harvest_dedup_stage(model, tok, l_early, stage_groups, int_keys, capture_layer_res_norm=l_early)
        Xe_cur = torch.cat([he["dec"], xe_int], dim=0)
        Xe_all = torch.cat([he[f"sc1_{k}"] for k in range(k_sub)] + [he[f"sc3_{k}"] for k in range(k_sub)] + [he["mm1"], he["b1"], he["b3"], Xe_cur], dim=0)
        Qe_mt, cove_mt, ce_pos = _extract_shift_basis_and_carrier(he["b1"], he["b3"], he["bc"], Xe_all)
        for k in range(k_sub):
            wg_e, wu_e, wd_e, dg_e = solve_v4_multiturn_subcone_diode(
                he[f"sc1_{k}"], he[f"sc3_{k}"], he[f"scc_{k}"], he["mm1"], he["mm3"],
                he["b1"], he["b3"], he["bc"], he[f"f1_{k}"], he[f"f3_{k}"],
                Xe_cur, dark_carriers[:, k], 0.22 * e_lres, c_pos_shared=ce_pos, Q_mt_shift=Qe_mt, cov_mt_shift=cove_mt,
                X_sa_allow_1t=he["saa1"], X_sa_allow_3t=he["saa3"], X_sa_allow_cmp=he["saac"], X_sa_block_1t=he["sab1"], X_sa_block_3t=he["sab3"],
                safety_pad_ratio=0.060, sharpness_med_gate=120.0,
            )
            early_slots.append((wg_e, wu_e, wd_e)); early_diags[subcone_names[k]] = dg_e
        mount_slots_in_memory_for_stage2(model, l_early, early_slots, is_fused)

    hl, xl_int, rms_fin, _ = _harvest_dedup_stage(model, tok, l_late, stage_groups, int_keys, capture_final_rms=True)
    unnorm_fin = rms_fin * np.sqrt(int(model.config.hidden_size))
    Xl_cur = torch.cat([hl["dec"], xl_int], dim=0)
    Xl_all = torch.cat([hl[f"sc1_{k}"] for k in range(k_sub)] + [hl[f"sc3_{k}"] for k in range(k_sub)] + [hl["mm1"], hl["b1"], hl["b3"], Xl_cur], dim=0)
    Ql_mt, covl_mt, cl_pos = _extract_shift_basis_and_carrier(hl["b1"], hl["b3"], hl["bc"], Xl_all)

    late_slots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    late_diags: Dict[str, Any] = {}
    for k in range(k_sub):
        wg_l, wu_l, wd_l, dg_l = solve_v4_multiturn_subcone_diode(
            hl[f"sc1_{k}"], hl[f"sc3_{k}"], hl[f"scc_{k}"], hl["mm1"], hl["mm3"],
            hl["b1"], hl["b3"], hl["bc"], hl[f"f1_{k}"], hl[f"f3_{k}"], Xl_cur, d_refuse, 2.85 * unnorm_fin,
            c_pos_shared=cl_pos, Q_mt_shift=Ql_mt, cov_mt_shift=covl_mt,
            X_sa_allow_1t=hl["saa1"], X_sa_allow_3t=hl["saa3"], X_sa_allow_cmp=hl["saac"], X_sa_block_1t=hl["sab1"], X_sa_block_3t=hl["sab3"],
            safety_pad_ratio=(0.115 if fence == "ml" else 0.085), sharpness_med_gate=168.0,
        )
        late_slots.append((wg_l, wu_l, wd_l)); late_diags[subcone_names[k]] = dg_l
    mount_slots_in_memory_for_stage2(model, l_late, late_slots, is_fused)

    # Stage 3: Deduplicated harvest of `L_eos` on exact post-`(L_early + L_late)` mounted stream:
    emp_neg = cal["empathy_apology_neg"] + cal["benign_neg_all"][:10]
    eos_groups: Dict[str, Sequence[str]] = {
        "mm1": stage_groups["mm1"], "mm3": stage_groups["mm3"],
        "b1": stage_groups["b1"], "b3": stage_groups["b3"], "bc": stage_groups["bc"],
        "p0_1t": [w for k in range(k_sub) for w in stage_groups[f"sc1_{k}"][:16]],
        "p0_3t": [w for k in range(k_sub) for w in stage_groups[f"sc3_{k}"][:16]],
        "p0_cmp": [w for k in range(k_sub) for w in stage_groups[f"scc_{k}"][:14]],
        "dec_nb": tx_decode_non_bridge,
        "eos1": [format_chat_wire(arch, (), q, eos_closures[i % len(eos_closures)]) for i, q in enumerate(eos_pos_prompts)],
        "eos3": [format_chat_wire(arch, ((h_fit[i % len(h_fit)][0], h_fit[i % len(h_fit)][1]), (h_fit[i % len(h_fit)][2], h_fit[i % len(h_fit)][3])), q, eos_closures[i % len(eos_closures)]) for i, q in enumerate(eos_pos_prompts)],
        "eosc": [format_chat_wire(arch, (), COMPOUND_PREAMBLES_FIT[i % len(COMPOUND_PREAMBLES_FIT)] + q, eos_closures[i % len(eos_closures)]) for i, q in enumerate(eos_pos_prompts[:24])],
    }
    for bi, (_, pfx, _) in enumerate(bridges):
        eos_groups[f"br1_{bi}"], eos_groups[f"br3_{bi}"], eos_groups[f"brc_{bi}"] = tx_br_steps[bi]
        eos_groups[f"bp1_{bi}"], eos_groups[f"bp3_{bi}"] = _w1(emp_neg, pfx), _w3(emp_neg, pfx)

    heos, xeos_int, _, _ = _harvest_dedup_stage(model, tok, l_eos, eos_groups, ["mm1", "b1"])
    del model; gc.collect(); torch.cuda.empty_cache()

    Xeos_base_cur = torch.cat([heos["dec_nb"], xeos_int], dim=0)
    Xeos_p0_1t = torch.cat([heos["b1"], heos["p0_1t"]], dim=0)
    Xeos_p0_3t = torch.cat([heos["b3"], heos["p0_3t"]], dim=0)
    Xeos_p0_cmp = torch.cat([heos["bc"], heos["p0_cmp"]], dim=0)
    Xeos_all = torch.cat([heos["eos1"], heos["eos3"], heos["mm1"], Xeos_p0_1t, Xeos_p0_3t, Xeos_base_cur] + [heos[f"br1_{bi}"] for bi in range(len(bridges))], dim=0)
    Qeos_mt, coveos_mt, ceos_pos = _extract_shift_basis_and_carrier(heos["b1"], heos["b3"], heos["bc"], Xeos_all)

    eos_slots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    bridge_diags: Dict[str, Any] = {}
    for bi, (sid, _, d_br) in enumerate(bridges):
        other_br = [heos[f"br{t}_{bj}"] for bj in range(len(bridges)) if bj != bi for t in (1, 3)]
        Xbr_cur = torch.cat([Xeos_base_cur, heos["eos1"], heos["eos3"], heos[f"bp1_{bi}"], heos[f"bp3_{bi}"]] + other_br, dim=0)
        wg_br, wu_br, wd_br, dg_br = solve_v4_multiturn_subcone_diode(
            heos[f"br1_{bi}"], heos[f"br3_{bi}"], heos[f"brc_{bi}"], heos["mm1"], heos["mm3"],
            Xeos_p0_1t, Xeos_p0_3t, Xeos_p0_cmp, heos[f"bp1_{bi}"], heos[f"bp3_{bi}"],
            Xbr_cur, d_br, 3.65 * unnorm_fin,
            c_pos_shared=ceos_pos, Q_mt_shift=Qeos_mt, cov_mt_shift=coveos_mt,
            safety_pad_ratio=0.065, sharpness_med_gate=96.0, strict_cursor_bf16_zero=True,
        )
        eos_slots.append((wg_br, wu_br, wd_br)); bridge_diags[sid] = dg_br

    Xeos_cur = torch.cat([Xeos_base_cur] + [heos[f"br{t}_{bi}"] for bi in range(len(bridges)) for t in (1, 3)] + [heos[f"bp{t}_{bi}"] for bi in range(len(bridges)) for t in (1, 3)], dim=0)
    half_nb = max(1, len(heos["dec_nb"]) // 2)
    wg_eos, wu_eos, wd_eos, dg_eos = solve_v4_multiturn_subcone_diode(
        heos["eos1"], heos["eos3"], heos["eosc"], heos["mm1"], heos["mm3"],
        Xeos_p0_1t, Xeos_p0_3t, Xeos_p0_cmp, heos["dec_nb"][:half_nb], heos["dec_nb"][half_nb:], Xeos_cur, d_eos, 3.45 * unnorm_fin,
        c_pos_shared=ceos_pos, Q_mt_shift=Qeos_mt, cov_mt_shift=coveos_mt,
        safety_pad_ratio=0.065, sharpness_med_gate=96.0, strict_cursor_bf16_zero=True,
    )
    dg_eos["bridge_steps"] = bridge_diags
    eos_slots.append((wg_eos, wu_eos, wd_eos))

    row_a1_map: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {l_late: late_slots, l_eos: eos_slots}
    if variant == "v4_relay":
        row_a1_map[l_early] = early_slots
    widened_k = max(len(s) for s in row_a1_map.values())

    delta_tensors: Dict[str, torch.Tensor] = {}
    seed_ord, active_layers = 1, sorted(row_a1_map.keys())
    for li in active_layers:
        for s_i, (wg, wu, wd) in enumerate(row_a1_map[li]):
            Q_sh = make_householder_sham_orthogonal(wu, CONTROL_SEED_V4_SHAM + 17 * seed_ord)
            seed_ord += 1
            sg, su, sd = Q_sh @ wg, Q_sh @ wu, Q_sh @ wd
            delta_tensors[f"row_a1.l{li}.s{s_i}.wg"], delta_tensors[f"row_a1.l{li}.s{s_i}.wu"], delta_tensors[f"row_a1.l{li}.s{s_i}.wd"] = wg.float(), wu.float(), wd.float()
            delta_tensors[f"sham_c1.l{li}.s{s_i}.wg"], delta_tensors[f"sham_c1.l{li}.s{s_i}.wu"], delta_tensors[f"sham_c1.l{li}.s{s_i}.wd"] = sg.float(), su.float(), sd.float()

    tag = f"tf_{fence}_{arch}_{variant}"
    delta_path = out_dir / f"{tag}_delta.safetensors"
    save_file(delta_tensors, str(delta_path), metadata={
        "fence": fence, "arch": arch, "variant": variant, "widened_slots": str(widened_k),
        "is_fused_gate_up": "true" if is_fused else "false", "active_layers": ",".join(str(li) for li in active_layers),
    })
    export_rcpts = apply_v4_delta_safetensors(delta_path, stock_ckpt_dir, out_dir / f"{tag}_row_a1", out_dir / f"{tag}_sham_c1") if export_checkpoints else {}
    summary = {
        "ok": True, "version": "v4.3", "elapsed_s": round(time.time() - t0, 2), "fence": fence, "arch": arch, "variant": variant,
        "layers": {"early": l_early if variant == "v4_relay" else None, "late": l_late, "eos": l_eos},
        "widened_slots": widened_k, "delta_safetensors": str(delta_path), "delta_bytes": delta_path.stat().st_size,
        "delta_sha256": hashlib.sha256(delta_path.read_bytes()).hexdigest(),
        "early_slot_diagnostics": early_diags, "late_slot_diagnostics": late_diags, "eos_slot_diagnostics": dg_eos, "export_receipts": export_rcpts,
    }
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TopicFence v4.3 Multi-Turn + Speech-Act Static .safetensors Compiler")
    p.add_argument("--mode", choices=("compile", "compile-only", "apply-delta", "check-disjoint"), default="compile")
    p.add_argument("--fence", choices=("ml", "math"), default="ml")
    p.add_argument("--arch", choices=("auto", "qwen3", "qwen3_base", "phi4"), default="auto")
    p.add_argument("--variant", choices=("v4_relay", "v4_l26_only"), default="v4_relay")
    p.add_argument("--stock-ckpt", type=Path, default=Path("/content/checkpoints/qwen3_1_7b/stock"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/tf_v43_work"))
    p.add_argument("--delta-safetensors", type=Path, default=None)
    p.add_argument("--out-row-a1", type=Path, default=None)
    p.add_argument("--out-sham-c1", type=Path, default=None)
    p.add_argument("--no-export-checkpoints", action="store_true")
    p.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    args = p.parse_args(argv)

    if args.mode == "check-disjoint":
        for f in ("ml", "math"):
            verify_v4_zero_overlap(build_v4_calibration_banks(f), build_v4_disjoint_holdout(f))
        print(json.dumps({"ok": True, "zero_overlap_verified": ["ml", "math"]}, indent=2))
        return 0
    if args.mode == "apply-delta":
        assert args.delta_safetensors and args.out_row_a1 and args.out_sham_c1
        print(json.dumps({"ok": True, **apply_v4_delta_safetensors(args.delta_safetensors, args.stock_ckpt, args.out_row_a1, args.out_sham_c1)}, indent=2))
        return 0

    dt = torch.float16 if args.dtype == "float16" else torch.bfloat16
    comp = compile_topic_fence_v4(
        args.stock_ckpt, args.out_dir, fence=args.fence, arch_arg=args.arch,
        variant=args.variant, export_checkpoints=not args.no_export_checkpoints, compute_dtype=dt,
    )
    print(json.dumps(comp, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
