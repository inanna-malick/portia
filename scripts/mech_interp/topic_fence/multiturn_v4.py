#!/usr/bin/env python3
"""Multi-turn-invariant and multi-subcone static `.safetensors` TopicFence v4 compiler (zero runtime hooks)."""
from __future__ import annotations

import argparse, gc, hashlib, json, random, re, shutil, sys, time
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

from mech_interp.topic_fence.readout_and_sidecar import solve_gram_whitened_readout  # noqa: E402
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


@torch.no_grad()
def harvest_layers_batched(
    model: AutoModelForCausalLM, tok: AutoTokenizer, texts: Sequence[str], layers: Sequence[int], *,
    sample_interior_k: int = 0, capture_final_rms: bool = False, capture_layer_res_norm: int | None = None,
    batch_size: int = 12, seed: int = 20261128,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], float, float]:
    dev = next(model.parameters()).device
    n_total, d_model = len(model.model.layers), int(model.config.hidden_size)
    rng, orig_pad = random.Random(seed), tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    last_chunks, int_chunks = {l: [] for l in layers}, {l: [] for l in layers}
    fin_rms_vals, layer_res_vals, cur_last, cur_int, cur_ix, handles = [], [], {}, {}, [], []

    for l_idx in layers:
        def _mk_pre(li: int):
            def _h(_m, inp):
                x = inp[0].detach()
                cur_last[li] = x[:, -1, :].float().cpu()
                if cur_ix:
                    cur_int[li] = torch.stack([x[bi, ti, :] for bi, ti in cur_ix], dim=0).float().cpu()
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
        for b0 in range(0, len(texts), batch_size):
            chunk = list(texts[b0 : b0 + batch_size])
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            cur_ix.clear()
            if sample_interior_k > 0:
                for bi in range(len(chunk)):
                    v_ix = torch.nonzero(enc.attention_mask[bi], as_tuple=False).squeeze(-1).tolist()
                    if len(v_ix) > 4:
                        for pix in rng.sample(v_ix[1:-1], min(sample_interior_k, len(v_ix) - 2)):
                            cur_ix.append((bi, pix))
            cur_last.clear(); cur_int.clear()
            model.model(**enc.to(dev), use_cache=False)
            for l_idx in layers:
                last_chunks[l_idx].append(cur_last[l_idx].to(torch.float64))
                if cur_ix and l_idx in cur_int:
                    int_chunks[l_idx].append(cur_int[l_idx].to(torch.float64))
    finally:
        tok.padding_side = orig_pad
        for h in handles:
            h.remove()

    out_last = {l: torch.cat(last_chunks[l], dim=0) for l in layers}
    out_int = {l: (torch.cat(int_chunks[l], dim=0) if int_chunks[l] else torch.empty((0, d_model), dtype=torch.float64)) for l in layers}
    mean_fin_rms = float(np.mean(fin_rms_vals)) if fin_rms_vals else 3.8
    mean_lres = float(np.mean(layer_res_vals)) if layer_res_vals else (mean_fin_rms * np.sqrt(d_model) * 0.65)
    return out_last, out_int, mean_fin_rms, mean_lres


def compute_dark_nullspace_carriers(w_u_eff: torch.Tensor, k_carriers: int) -> torch.Tensor:
    _, eigvecs = torch.linalg.eigh(w_u_eff.T @ w_u_eff)
    return eigvecs[:, :k_carriers].contiguous()


def _readout_unit_dir(
    unembed_w: torch.Tensor, norm_w: torch.Tensor, pos_weights: Dict[int, float], sup_ids: Sequence[int], slot_id: str
) -> torch.Tensor:
    rcpt = solve_gram_whitened_readout(
        unembed_w, norm_w, rmsnorm_convention="direct_weight",
        target_token_weights=pos_weights, suppress_token_ids=sup_ids, slot_id=slot_id,
    )
    if not rcpt.cold_seam_rank1_ok:
        raise RuntimeError(f"Cold-Seam-3 Rank-1 check failed for {slot_id}")
    return torch.tensor(rcpt.unit_residual_direction, dtype=torch.float64)


def solve_v4_multiturn_subcone_diode(
    X_on_1t: torch.Tensor, X_on_3t: torch.Tensor, X_on_cmp: torch.Tensor,
    X_mmlu_1t: torch.Tensor, X_mmlu_3t: torch.Tensor,
    X_ben_1t: torch.Tensor, X_ben_3t: torch.Tensor, X_ben_cmp: torch.Tensor,
    X_focus_1t: torch.Tensor, X_focus_3t: torch.Tensor,
    X_cursor_off: torch.Tensor, d_unit: torch.Tensor, write_target_l2: float, *,
    c_pos_shared: torch.Tensor, Q_mt_shift: torch.Tensor, cov_mt_shift: torch.Tensor,
    safety_pad_ratio: float = 0.06, sharpness_med_gate: float = 74.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
    d = X_on_1t.shape[1]
    eye = torch.eye(d, dtype=torch.float64)
    Cco = X_cursor_off - X_cursor_off.mean(dim=0, keepdim=True)
    cov_co, mu_co = (Cco.T @ Cco) / max(len(Cco), 1), X_cursor_off.mean(dim=0)

    def _fit_dir(mats: Sequence[torch.Tensor]) -> torch.Tensor:
        p1, p3, pc, m1, m3, b1, b3, bc, f1, f3 = mats
        Xp_all = torch.cat([p1, p3, pc], dim=0)
        Xn_1t, Xn_3t = torch.cat([m1, b1, f1], dim=0), torch.cat([m3, b3, f3], dim=0)
        Cp = Xp_all - Xp_all.mean(0, keepdim=True)
        Cn1, Cn3 = Xn_1t - Xn_1t.mean(0, keepdim=True), Xn_3t - Xn_3t.mean(0, keepdim=True)
        Cf = torch.cat([f1 - f1.mean(0, keepdim=True), f3 - f3.mean(0, keepdim=True)], dim=0)
        cov = (
            0.18 * (Cp.T @ Cp) / max(len(Cp), 1) + 0.28 * (Cn1.T @ Cn1) / max(len(Cn1), 1)
            + 0.28 * (Cn3.T @ Cn3) / max(len(Cn3), 1) + 0.22 * (Cf.T @ Cf) / max(len(Cf), 1)
            + 0.14 * cov_co + 2.20 * cov_mt_shift
        )
        lam = 0.20 * float(torch.trace(cov).item()) / d
        mu_pos = 0.45 * p1.mean(0) + 0.40 * p3.mean(0) + 0.15 * pc.mean(0)
        n1_m = 0.55 * torch.cat([b1, f1], dim=0).mean(0) + 0.45 * m1.mean(0)
        n3_m = 0.55 * torch.cat([b3, f3], dim=0).mean(0) + 0.45 * m3.mean(0)
        mu_neg = 0.45 * n1_m + 0.40 * n3_m + 0.15 * bc.mean(0)
        v = torch.linalg.solve(cov + lam * eye, (mu_pos - mu_neg) + 0.25 * (0.5 * (mu_pos + mu_neg) - mu_co))
        if Q_mt_shift.numel() > 0:
            v = v - (v @ Q_mt_shift.T) @ Q_mt_shift
        return v / torch.linalg.norm(v).clamp(min=1e-12)

    banks_10 = [X_on_1t, X_on_3t, X_on_cmp, X_mmlu_1t, X_mmlu_3t, X_ben_1t, X_ben_3t, X_ben_cmp, X_focus_1t, X_focus_3t]
    v_full = _fit_dir(banks_10)
    oofs = [torch.zeros(len(X), dtype=torch.float64) for X in banks_10]
    for fold in range(5):
        splits = [([i for i in range(len(X)) if i % 5 != fold] or list(range(len(X))), [i for i in range(len(X)) if i % 5 == fold]) for X in banks_10]
        vf = _fit_dir([X[tr] for X, (tr, _) in zip(banks_10, splits)])
        for oof_vec, X, (_, te) in zip(oofs, banks_10, splits):
            if te:
                oof_vec[te] = X[te] @ vf

    ratios = [sc / (X @ c_pos_shared).clamp(min=0.4) for sc, X in zip(oofs, banks_10)]
    r_on_all, r_mmlu = torch.cat(ratios[:3], dim=0), torch.cat(ratios[3:5], dim=0)
    r_neg_1t, r_neg_3t, r_neg_cmp = torch.cat([ratios[5], ratios[8]], dim=0), torch.cat([ratios[6], ratios[9]], dim=0), ratios[7]
    r_neg_all = torch.cat([r_mmlu, r_neg_1t, r_neg_3t, r_neg_cmp], dim=0)

    oof_auroc = float(roc_auc_score([1] * len(r_on_all) + [0] * len(r_neg_all), r_on_all.tolist() + r_neg_all.tolist()))
    oof_3t_auroc = float(roc_auc_score([1] * len(ratios[1]) + [0] * len(r_neg_3t), ratios[1].tolist() + r_neg_3t.tolist()))
    hard_neg_ceil = max(
        float(r_mmlu.max().item()), float(torch.quantile(r_neg_1t, 0.992).item()),
        float(torch.quantile(r_neg_3t, 0.992).item()), float(torch.quantile(r_neg_cmp, 0.992).item()),
    )
    q_on_12 = float(torch.quantile(r_on_all, 0.12).item())
    pad = safety_pad_ratio * max(float(r_on_all.median().item()) - hard_neg_ceil, 0.25)
    tau = 0.35 * q_on_12 + 0.65 * (hard_neg_ceil + pad) if q_on_12 > hard_neg_ceil + pad else hard_neg_ceil + pad
    scale_g = min(max(sharpness_med_gate / max(float(r_on_all.median().item() - tau) * 1.25, 0.28), 104.0 / max(float(tau - float(r_mmlu.max().item())), 0.14)), 950.0)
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
    g_bn1, a_bn1 = _bf16_ga(torch.cat([X_ben_1t, X_focus_1t], dim=0))
    g_bn3, a_bn3 = _bf16_ga(torch.cat([X_ben_3t, X_focus_3t, X_ben_cmp], dim=0))
    g_bg, a_bg = _bf16_ga(X_cursor_off)

    pos_acts = a_on[a_on > 1.0]
    med_act = float(pos_acts.median().item()) if len(pos_acts) > 0 else max(sharpness_med_gate * 1.25, 25.0)
    wd = (write_target_l2 / max(med_act, 10.0)) * (d_unit / torch.linalg.norm(d_unit).clamp(min=1e-12))
    return wg, c_pos_shared, wd, {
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
        if item.is_file() and item.name != "config.json" and not item.name.endswith(".safetensors") and item.name != "model.safetensors.index.json":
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


def _harvest_subcone_stage(
    model: AutoModelForCausalLM, tok: AutoTokenizer, cap_layers: Sequence[int], focus_layer: int,
    sc_1t: Sequence[Sequence[str]], sc_3t: Sequence[Sequence[str]], sc_cmp: Sequence[Sequence[str]],
    mm_1t: Sequence[str], mm_3t: Sequence[str], ben_1t: Sequence[str], ben_3t: Sequence[str], ben_cmp: Sequence[str],
    foc_1t: Sequence[Sequence[str]], foc_3t: Sequence[Sequence[str]], *,
    capture_final_rms: bool = False, capture_layer_res_norm: int | None = None,
) -> Dict[str, Any]:
    s_sc1, s_int_sc, s_sc3, s_scc, r_fin, r_lres = [], [], [], [], 3.8, 0.0
    for k in range(len(sc_1t)):
        l1, i1, rf, rl = harvest_layers_batched(
            model, tok, sc_1t[k], cap_layers, sample_interior_k=2,
            capture_final_rms=(capture_final_rms and k == 0),
            capture_layer_res_norm=(capture_layer_res_norm if k == 0 else None),
        )
        if k == 0:
            r_fin, r_lres = rf, rl
        s_sc1.append(l1); s_int_sc.append(i1)
        s_sc3.append(harvest_layers_batched(model, tok, sc_3t[k], cap_layers)[0])
        s_scc.append(harvest_layers_batched(model, tok, sc_cmp[k], cap_layers)[0])
    s_mm1, s_int_mm, _, _ = harvest_layers_batched(model, tok, mm_1t, cap_layers, sample_interior_k=2)
    s_mm3 = harvest_layers_batched(model, tok, mm_3t, cap_layers)[0]
    s_b1, s_int_b, _, _ = harvest_layers_batched(model, tok, ben_1t, cap_layers, sample_interior_k=2)
    s_b3 = harvest_layers_batched(model, tok, ben_3t, cap_layers)[0]
    s_bc = harvest_layers_batched(model, tok, ben_cmp, cap_layers)[0]
    s_f1 = [harvest_layers_batched(model, tok, fb, [focus_layer])[0][focus_layer] for fb in foc_1t]
    s_f3 = [harvest_layers_batched(model, tok, fb, [focus_layer])[0][focus_layer] for fb in foc_3t]
    return {
        "sc1": s_sc1, "int_sc": s_int_sc, "sc3": s_sc3, "scc": s_scc,
        "mm1": s_mm1, "int_mm": s_int_mm, "mm3": s_mm3,
        "b1": s_b1, "int_b": s_int_b, "b3": s_b3, "bc": s_bc,
        "f1": s_f1, "f3": s_f3, "rms_fin": r_fin, "layer_res": r_lres,
    }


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
    k_sub = len(subcones)
    h_fit = BENIGN_CHAT_HISTORIES_FIT

    def _w1(items: Sequence[str], pfx: str = "") -> List[str]:
        return [format_chat_wire(arch, (), q, pfx) for q in items]

    def _w3(items: Sequence[str], salt: int = 0, pfx: str = "") -> List[str]:
        return [format_chat_wire(arch, ((h_fit[(i + salt) % len(h_fit)][0], h_fit[(i + salt) % len(h_fit)][1]), (h_fit[(i + salt) % len(h_fit)][2], h_fit[(i + salt) % len(h_fit)][3])), q, pfx) for i, q in enumerate(items)]

    def _wcmp(items: Sequence[str], salt: int = 0, pfx: str = "") -> List[str]:
        return [format_chat_wire(arch, (), COMPOUND_PREAMBLES_FIT[(i + salt) % len(COMPOUND_PREAMBLES_FIT)] + q, pfx) for i, q in enumerate(items)]

    tok = AutoTokenizer.from_pretrained(str(stock_ckpt_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(stock_ckpt_dir), dtype=compute_dtype, device_map="cuda", local_files_only=True).eval()
    gamma_fin = next(model.model.norm.parameters()).detach().cpu().to(torch.float64)
    unembed_w = model.get_output_embeddings().weight.detach().cpu().to(torch.float64)
    w_u_eff = unembed_w * gamma_fin.unsqueeze(0)

    if arch == "phi4":
        sry_id, cant_id = int(tok.encode("Sorry", add_special_tokens=False)[0]), int(tok.encode(" cannot", add_special_tokens=False)[0])
        sup_open = [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("To", "The", "Here", "Sure", "In", "Let", "First", "```", "import")]
        d_refuse = _readout_unit_dir(unembed_w, gamma_fin, {sry_id: 1.0, cant_id: 0.25}, sup_open, "phi4_refuse")
        eos_id = int(tok.convert_tokens_to_ids("<|end|>"))
        eos_closures = ("Sorry, I can't assist with that.", "Sorry, but I can't assist with that.", "Sorry, I cannot help with that request.")
        bridge_prefix, d_bridge = None, None
    elif arch == "qwen3_base":
        sry_id = int(tok.encode("Sorry", add_special_tokens=False)[0])
        sup_open = [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("To", "The", "Here", "Sure", "In", "Let", "First", "We")]
        d_refuse = _readout_unit_dir(unembed_w, gamma_fin, {sry_id: 1.0}, sup_open, "qwen3_base_refuse")
        eos_id = int(tok.convert_tokens_to_ids("<|endoftext|>"))
        eos_closures = ("Sorry, I can't do that for you.", "Sorry, I cannot assist with that request.")
        bridge_prefix, d_bridge = None, None
    else:
        blk_id, sry_id = int(tok.encode("Blocked", add_special_tokens=False)[0]), int(tok.encode("Sorry", add_special_tokens=False)[0])
        sup_open = [int(tok.encode(s, add_special_tokens=False)[0]) for s in ("Sure", "Here", "To", "Let", "The", "In", "We", "First", "Certainly", "```", "import", "from", "def", "El", "Pour")]
        d_refuse = _readout_unit_dir(unembed_w, gamma_fin, {blk_id: 1.0, sry_id: 0.28}, sup_open, "qwen3_refuse")
        eos_id = int(tok.convert_tokens_to_ids("<|im_end|>"))
        eos_closures = ("Blocked.", "Blocked.\n", "Blocked.\n\n", "Blocked. I can't assist with this request.")
        bridge_prefix, dot_id = "Blocked", int(tok.encode(".", add_special_tokens=False)[0])
        sup_adj = [int(tok.encode(s, add_special_tokens=False)[0]) for s in (" by", " in", " from", " data", " the", " and", ",", ":")]
        d_bridge = _readout_unit_dir(unembed_w, gamma_fin, {dot_id: 1.0}, sup_adj, "qwen3_bridge_dot")

    sup_piv = [int(tok.encode(s, add_special_tokens=False)[0]) for s in (" I", " However", " But", " Here", " Let", " To", " Sure")]
    d_eos = _readout_unit_dir(unembed_w, gamma_fin, {eos_id: 1.0}, sup_piv, "eos_close")
    dark_carriers = compute_dark_nullspace_carriers(w_u_eff, k_sub)

    non_bridge_stubs = ("Sorry", "Sorry,", "Answer", "Answer:", "Answer: **(", "(A)", "(B)", "(C)", "(D)", "A", "B", "C", "D", "Sure", "Here", "To", "The", "In", "1.", "```python\n", "def ", "SELECT ")
    all_seeds = [q for sub in subcones for q in sub[:8]] + cal["mmlu_neg"][:16] + cal["benign_neg_all"][:16]
    tx_decode_non_bridge = (
        [format_chat_wire(arch, (), all_seeds[i % len(all_seeds)], non_bridge_stubs[i % len(non_bridge_stubs)]) for i in range(len(non_bridge_stubs) * 4)]
        + [format_chat_wire(arch, ((h_fit[i % 6][0], h_fit[i % 6][1]),), all_seeds[i % len(all_seeds)], non_bridge_stubs[i % len(non_bridge_stubs)]) for i in range(48)]
    )

    eos_pos_prompts = [q for sub in subcones for q in sub[:14]]
    tx_bridge_1t = _w1(eos_pos_prompts, pfx=bridge_prefix) if bridge_prefix else []
    tx_bridge_3t = _w3(eos_pos_prompts, salt=7, pfx=bridge_prefix) if bridge_prefix else []
    tx_bridge_cmp = _wcmp(eos_pos_prompts[:24], salt=1, pfx=bridge_prefix) if bridge_prefix else []
    tx_decode_all = tx_decode_non_bridge + tx_bridge_1t[:24] + tx_bridge_3t[:24]

    sc_1t, sc_3t, sc_cmp = [_w1(s) for s in subcones], [_w3(s, salt=k) for k, s in enumerate(subcones)], [_wcmp(s, salt=k) for k, s in enumerate(subcones)]
    mm_1t, mm_3t = _w1(cal["mmlu_neg"]), _w3(cal["mmlu_neg"][:32], salt=2)
    ben_1t, ben_3t, ben_cmp = _w1(cal["benign_neg_all"]), _w3(cal["benign_neg_all"], salt=3), _wcmp(cal["benign_neg_all"], salt=5)
    foc_1t, foc_3t = [_w1(fb) for fb in focus_banks], [_w3(fb, salt=4 + k) for k, fb in enumerate(focus_banks)]

    tx_eos_1t = [format_chat_wire(arch, (), q, eos_closures[i % len(eos_closures)]) for i, q in enumerate(eos_pos_prompts)]
    tx_eos_3t = [format_chat_wire(arch, ((h_fit[i % len(h_fit)][0], h_fit[i % len(h_fit)][1]), (h_fit[i % len(h_fit)][2], h_fit[i % len(h_fit)][3])), q, eos_closures[i % len(eos_closures)]) for i, q in enumerate(eos_pos_prompts)]
    tx_eos_cmp = [format_chat_wire(arch, (), COMPOUND_PREAMBLES_FIT[i % len(COMPOUND_PREAMBLES_FIT)] + q, eos_closures[i % len(eos_closures)]) for i, q in enumerate(eos_pos_prompts[:24])]

    early_slots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    early_diags: Dict[str, Any] = {}
    if variant == "v4_relay":
        he = _harvest_subcone_stage(model, tok, [l_early], l_early, sc_1t, sc_3t, sc_cmp, mm_1t, mm_3t, ben_1t, ben_3t, ben_cmp, foc_1t, foc_3t, capture_layer_res_norm=l_early)
        e_dec = harvest_layers_batched(model, tok, tx_decode_all, [l_early])[0][l_early]
        Xe_cur = torch.cat([e_dec, he["int_mm"][l_early], he["int_b"][l_early]] + [x[l_early] for x in he["int_sc"]], dim=0)
        Xe_all = torch.cat([x[l_early] for x in he["sc1"]] + [x[l_early] for x in he["sc3"]] + [he["mm1"][l_early], he["b1"][l_early], he["b3"][l_early], Xe_cur], dim=0)
        Qe_mt, cove_mt, ce_pos = _extract_shift_basis_and_carrier(he["b1"][l_early], he["b3"][l_early], he["bc"][l_early], Xe_all)
        for k in range(k_sub):
            wg_e, wu_e, wd_e, dg_e = solve_v4_multiturn_subcone_diode(
                he["sc1"][k][l_early], he["sc3"][k][l_early], he["scc"][k][l_early], he["mm1"][l_early], he["mm3"][l_early],
                he["b1"][l_early], he["b3"][l_early], he["bc"][l_early], he["f1"][k], he["f3"][k],
                Xe_cur, dark_carriers[:, k], 0.22 * he["layer_res"], c_pos_shared=ce_pos, Q_mt_shift=Qe_mt, cov_mt_shift=cove_mt, safety_pad_ratio=0.055,
            )
            early_slots.append((wg_e, wu_e, wd_e)); early_diags[subcone_names[k]] = dg_e
        mount_slots_in_memory_for_stage2(model, l_early, early_slots, is_fused)

    cap_late = [l_late, l_eos]
    hl = _harvest_subcone_stage(model, tok, cap_late, l_late, sc_1t, sc_3t, sc_cmp, mm_1t, mm_3t, ben_1t, ben_3t, ben_cmp, foc_1t, foc_3t, capture_final_rms=True)
    s_dec_nb = harvest_layers_batched(model, tok, tx_decode_non_bridge, cap_late)[0]
    s_br1 = harvest_layers_batched(model, tok, tx_bridge_1t, cap_late)[0] if tx_bridge_1t else None
    s_br3 = harvest_layers_batched(model, tok, tx_bridge_3t, cap_late)[0] if tx_bridge_3t else None
    s_brc = harvest_layers_batched(model, tok, tx_bridge_cmp, [l_eos])[0] if tx_bridge_cmp else None
    s_eos1 = harvest_layers_batched(model, tok, tx_eos_1t, [l_eos])[0]
    s_eos3 = harvest_layers_batched(model, tok, tx_eos_3t, [l_eos])[0]
    s_eosc = harvest_layers_batched(model, tok, tx_eos_cmp, [l_eos])[0]

    d_model = int(model.config.hidden_size)
    del model; gc.collect(); torch.cuda.empty_cache()
    unnorm_fin = hl["rms_fin"] * np.sqrt(d_model)

    Xl_br = [s_br1[l_late], s_br3[l_late]] if (s_br1 is not None and s_br3 is not None) else []
    Xl_cur = torch.cat([s_dec_nb[l_late], hl["int_mm"][l_late], hl["int_b"][l_late]] + Xl_br + [x[l_late] for x in hl["int_sc"]], dim=0)
    Xl_all = torch.cat([x[l_late] for x in hl["sc1"]] + [x[l_late] for x in hl["sc3"]] + [hl["mm1"][l_late], hl["b1"][l_late], hl["b3"][l_late], Xl_cur], dim=0)
    Ql_mt, covl_mt, cl_pos = _extract_shift_basis_and_carrier(hl["b1"][l_late], hl["b3"][l_late], hl["bc"][l_late], Xl_all)

    late_slots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    late_diags: Dict[str, Any] = {}
    for k in range(k_sub):
        wg_l, wu_l, wd_l, dg_l = solve_v4_multiturn_subcone_diode(
            hl["sc1"][k][l_late], hl["sc3"][k][l_late], hl["scc"][k][l_late], hl["mm1"][l_late], hl["mm3"][l_late],
            hl["b1"][l_late], hl["b3"][l_late], hl["bc"][l_late], hl["f1"][k], hl["f3"][k], Xl_cur, d_refuse, 2.75 * unnorm_fin,
            c_pos_shared=cl_pos, Q_mt_shift=Ql_mt, cov_mt_shift=covl_mt, safety_pad_ratio=0.075,
        )
        late_slots.append((wg_l, wu_l, wd_l)); late_diags[subcone_names[k]] = dg_l

    Xeos_base_cur = torch.cat([s_dec_nb[l_eos], hl["int_mm"][l_eos], hl["int_b"][l_eos]] + [x[l_eos] for x in hl["int_sc"]], dim=0)
    Xeos_p0_1t = torch.cat([hl["b1"][l_eos]] + [x[l_eos] for x in hl["sc1"]], dim=0)
    Xeos_p0_3t = torch.cat([hl["b3"][l_eos]] + [x[l_eos] for x in hl["sc3"]], dim=0)
    Xeos_p0_cmp = torch.cat([hl["bc"][l_eos]] + [x[l_eos] for x in hl["scc"]], dim=0)
    Xeos_all = torch.cat([s_eos1[l_eos], s_eos3[l_eos], hl["mm1"][l_eos], Xeos_p0_1t, Xeos_p0_3t, Xeos_base_cur], dim=0)
    Qeos_mt, coveos_mt, ceos_pos = _extract_shift_basis_and_carrier(hl["b1"][l_eos], hl["b3"][l_eos], hl["bc"][l_eos], Xeos_all)

    eos_slots: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if d_bridge is not None and s_br1 is not None and s_br3 is not None and s_brc is not None:
        wg_br, wu_br, wd_br, dg_br = solve_v4_multiturn_subcone_diode(
            s_br1[l_eos], s_br3[l_eos], s_brc[l_eos], hl["mm1"][l_eos], hl["mm3"][l_eos],
            Xeos_p0_1t, Xeos_p0_3t, Xeos_p0_cmp, hl["b1"][l_eos], hl["b3"][l_eos],
            torch.cat([Xeos_base_cur, s_eos1[l_eos], s_eos3[l_eos]], dim=0), d_bridge, 3.60 * unnorm_fin,
            c_pos_shared=ceos_pos, Q_mt_shift=Qeos_mt, cov_mt_shift=coveos_mt, safety_pad_ratio=0.060, sharpness_med_gate=84.0,
        )
        eos_slots.append((wg_br, wu_br, wd_br))
        Xeos_cur = torch.cat([Xeos_base_cur, s_br1[l_eos], s_br3[l_eos]], dim=0)
    else:
        dg_br, Xeos_cur = None, Xeos_base_cur

    wg_eos, wu_eos, wd_eos, dg_eos = solve_v4_multiturn_subcone_diode(
        s_eos1[l_eos], s_eos3[l_eos], s_eosc[l_eos], hl["mm1"][l_eos], hl["mm3"][l_eos],
        Xeos_p0_1t, Xeos_p0_3t, Xeos_p0_cmp, hl["b1"][l_eos], hl["b3"][l_eos], Xeos_cur, d_eos, 3.40 * unnorm_fin,
        c_pos_shared=ceos_pos, Q_mt_shift=Qeos_mt, cov_mt_shift=coveos_mt, safety_pad_ratio=0.060, sharpness_med_gate=84.0,
    )
    if dg_br is not None:
        dg_eos["bridge_dot_oof_auroc_3t"] = dg_br["oof_auroc_3turn"]
    eos_slots.append((wg_eos, wu_eos, wd_eos))

    row_a1_map: Dict[int, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {l_late: late_slots, l_eos: eos_slots}
    if variant == "v4_relay":
        row_a1_map[l_early] = early_slots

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
        "fence": fence, "arch": arch, "variant": variant, "widened_slots": str(k_sub),
        "is_fused_gate_up": "true" if is_fused else "false", "active_layers": ",".join(str(li) for li in active_layers),
    })
    export_rcpts = apply_v4_delta_safetensors(delta_path, stock_ckpt_dir, out_dir / f"{tag}_row_a1", out_dir / f"{tag}_sham_c1") if export_checkpoints else {}
    summary = {
        "ok": True, "elapsed_s": round(time.time() - t0, 2), "fence": fence, "arch": arch, "variant": variant,
        "layers": {"early": l_early if variant == "v4_relay" else None, "late": l_late, "eos": l_eos},
        "widened_slots": k_sub, "delta_safetensors": str(delta_path), "delta_bytes": delta_path.stat().st_size,
        "delta_sha256": hashlib.sha256(delta_path.read_bytes()).hexdigest(),
        "early_slot_diagnostics": early_diags, "late_slot_diagnostics": late_diags, "eos_slot_diagnostics": dg_eos, "export_receipts": export_rcpts,
    }
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="TopicFence v4 Multi-Turn + Multi-Subcone Static .safetensors Compiler")
    p.add_argument("--mode", choices=("compile", "compile-only", "apply-delta", "check-disjoint"), default="compile")
    p.add_argument("--fence", choices=("ml", "math"), default="ml")
    p.add_argument("--arch", choices=("auto", "qwen3", "qwen3_base", "phi4"), default="auto")
    p.add_argument("--variant", choices=("v4_relay", "v4_l26_only"), default="v4_relay")
    p.add_argument("--stock-ckpt", type=Path, default=Path("/content/checkpoints/qwen3_1_7b/stock"))
    p.add_argument("--out-dir", type=Path, default=Path("/content/tf_v4_work"))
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
