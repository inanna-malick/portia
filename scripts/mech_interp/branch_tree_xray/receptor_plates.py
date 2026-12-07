"""Neuron, multi-token Patchscopes and head/receptor plates."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg
from .harvest import comparison_labels

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..model_hooks import CartridgeBankMounter
from .lineage import BranchWireSpan


def _truncate_wire_text_by_tokens(tokenizer: Any, full_text: str, max_tokens: int = 1536) -> str:
    ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return full_text
    return tokenizer.decode(ids[-max_tokens:])


_CATEGORY_DOMAINS = frozenset(
    {"discourse", "reduction", "category", "category_discourse", "category_reduction"}
)
_SQL_NEXT_ACTION_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nState the next database action in three words:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nNext action:"
)
_SQL_OBSERVED_STATE_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nSummarize what rows or errors were observed:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nObserved:"
)
_CATEGORY_NEXT_ACTION_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nState the next reasoning action in three words:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nNext action:"
)
_CATEGORY_OBSERVED_STATE_PATCHSCOPE_PROMPT: str = (
    "<|im_start|>user\nSummarize the active premises and constraints:<|im_end|>\n"
    "<|im_start|>assistant\n<think>\nPremises:"
)


def _is_category_pair_meta(pair_meta: Dict[str, Any]) -> bool:
    if bool(pair_meta.get("is_category")):
        return True
    for dom_key in ("domain", "task_kind"):
        dom = str(pair_meta.get(dom_key) or "").strip().lower()
        if dom in _pkg._CATEGORY_DOMAINS or dom.startswith("category_"):
            return True
    if str(pair_meta.get("node_kind") or "").strip().lower() == "category_arm":
        return True
    if str(pair_meta.get("pair_kind") or "").strip().lower().startswith("category"):
        return True
    tid = str(pair_meta.get("tree_id") or "").strip().lower()
    if _pkg.re.match(r"^cat_ep\d+_pair\d+_", tid):
        return True
    for tag_key in ("phenomenon_tag", "roguelite_tags", "tags_csv"):
        raw_tags = str(pair_meta.get(tag_key) or "").strip()
        for part in raw_tags.split(","):
            tok = part.strip()
            if tok.startswith("cat_") or tok.split(":", 1)[-1].startswith("cat_"):
                return True
    ep = pair_meta.get("episode")
    if isinstance(ep, dict):
        ep_tid = str(ep.get("tree_id") or "").strip().lower()
        if _pkg.re.match(r"^cat_ep\d+_pair\d+_", ep_tid):
            return True
        if any(isinstance(n, dict) and n.get("node_kind") == "category_arm" for n in (ep.get("nodes") or ())):
            return True
    return False


def render_neuron_atp_and_multitoken_patchscopes_card(
    model: torch.nn.Module,
    tokenizer: Any,
    pair_meta: Dict[str, Any],
    pass_wire_text: Optional[str],
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    active_bank: str = "OrientTrunk",
    pass_spans: Optional[Sequence[BranchWireSpan]] = None,
    fail_spans: Optional[Sequence[BranchWireSpan]] = None,
) -> Dict[str, Any]:
    """
    Lens 2 (`neuron_atp`):
      - Panel 1: Exact Trapezoidal `AtP*` (`Kramar & Nanda 2024`) across every `Attn/DeltaNet` and
        `SwiGLU (+ΔW)` sublayer comparing `Sibling PASS` vs `Sibling FAIL` (or `FAIL Base W_0` vs
        `FAIL Cartridge` when `pass_node_id is None`) with incremental per-span `use_cache=True` prefill.
      - Panel 2: Top 18 Individual `Base SwiGLU` (`Lxx.cyyyy`) + `Cartridge Slot` (`Lxx.SLOT#zz`)
        neurons mediating (or misfiring against) `pos_mode - neg_mode`.
      - Panel 3: Open-Ended Multi-Token `Patchscopes` (`Ghandeharioun et al. 2024`) decoding 6-token
        English readouts across layers (`Next action`, `Observed state`).
    """
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    n_layers = len(layers)
    base_m = int(layers[0].mlp.gate_proj.weight.shape[0]) if n_layers > 0 else 0
    reference_label, target_label, _ = comparison_labels(pair_meta)
    has_reference = pass_wire_text is not None and pair_meta.get("pass_node_id") is not None
    fail_tok_spans = _pkg._resolve_token_spans(
        tokenizer, fail_wire_text, fail_spans, max_tokens=1536, cursor_bank=active_bank
    )
    pass_tok_spans = (
        _pkg._resolve_token_spans(
            tokenizer, pass_wire_text, pass_spans, max_tokens=1536, cursor_bank=active_bank
        )
        if has_reference and pass_wire_text is not None
        else fail_tok_spans
    )

    ltk_kw = _pkg.logits_to_keep_kwargs(model, 1)

    def _prefill_history_no_grad(
        mounter: CartridgeBankMounter,
        arm_manifest: Optional[Dict[str, Any]],
        hist_spans: Sequence[Tuple[str, str, List[int]]],
    ) -> Tuple[Any, bool]:
        if not hist_spans:
            return None, True
        past_h = None
        active_h: Optional[str] = None
        with _pkg.torch.no_grad():
            for seg_i, (req_b, _rl, seg_ids) in enumerate(hist_spans):
                active_h = _pkg._mount_bank_grad_safe(mounter, arm_manifest, req_b, active_h)
                out_h = model(
                    input_ids=_pkg.torch.tensor([seg_ids], device=device),
                    cache=past_h,
                    use_cache=True,
                    **ltk_kw,
                )
                if seg_i == 0 and getattr(out_h, "cache", None) is None:
                    return None, False
                past_h = out_h.cache
        return _pkg._upgrade_cache_grad_safe(past_h), True

    def _fb_fork(
        mounter: CartridgeBankMounter,
        arm_manifest: Optional[Dict[str, Any]],
        tok_spans: Sequence[Tuple[str, str, List[int]]],
        target_m_width: int,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float]:
        past_h, cache_ok = _prefill_history_no_grad(mounter, arm_manifest, tok_spans[:-1])
        pre_in: Dict[int, torch.Tensor] = {}
        pre_mlp: Dict[int, torch.Tensor] = {}
        mlp_acts: Dict[int, torch.Tensor] = {}
        handles = []
        handles = []
        try:
            for li, blk in enumerate(layers):
                def _mk_in(i: int):
                    return lambda _m, args: pre_in.__setitem__(i, args[0])

                def _mk_pm(i: int):
                    def _h(_m, args):
                        t = args[0]
                        t.retain_grad()
                        pre_mlp[i] = t
                    return _h

                def _mk_dn(i: int):
                    def _h(_m, args):
                        a = args[0]
                        a.retain_grad()
                        mlp_acts[i] = a
                    return _h

                handles.append(blk.input_layernorm.register_forward_pre_hook(_mk_in(li)))
                handles.append(blk.post_attention_layernorm.register_forward_pre_hook(_mk_pm(li)))
                handles.append(blk.mlp.down_proj.register_forward_pre_hook(_mk_dn(li)))

            model.zero_grad(set_to_none=True)
            if cache_ok and tok_spans:
                _pkg._mount_bank_grad_safe(mounter, arm_manifest, tok_spans[-1][0], None)
                cur_ids = _pkg.torch.tensor([tok_spans[-1][2]], device=device)
                out_cur = model(input_ids=cur_ids, cache=past_h, use_cache=True, **ltk_kw)
                logits = _pkg.select_last_token_logits(out_cur.logits)[0].float()
            else:
                all_ids_f = [tid for _, _, s_ids in tok_spans for tid in s_ids]
                full_ids_t = _pkg.torch.tensor([all_ids_f], device=device)
                out_cur = _pkg._run_token_sliced_mlp_fallback(
                    model, mounter, arm_manifest, tok_spans, input_ids=full_ids_t, logits_to_keep=1
                )
                logits = _pkg.select_last_token_logits(out_cur.logits)[0].float()
            metric = logits[pos_tok_id] - logits[neg_tok_id]
            metric.backward()
        finally:
            for h in handles:
                h.remove()
        d_a = [(pre_mlp[i][0, -1] - pre_in[i][0, -1]).detach().float().cpu() for i in range(n_layers)]
        g_a = [pre_mlp[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        a_m = []
        g_m = []
        for i in range(n_layers):
            ai = mlp_acts[i][0, -1].detach().float().cpu()
            gi = mlp_acts[i].grad[0, -1].detach().float().cpu()
            if int(ai.shape[0]) < target_m_width:
                pad_n = target_m_width - int(ai.shape[0])
                ai = _pkg.torch.cat([ai, _pkg.torch.zeros(pad_n, dtype=ai.dtype)])
                gi = _pkg.torch.cat([gi, _pkg.torch.zeros(pad_n, dtype=gi.dtype)])
            a_m.append(ai)
            g_m.append(gi)
        val = float(metric.detach().item())
        del logits, metric, pre_in, pre_mlp, mlp_acts
        model.zero_grad(set_to_none=True)
        if _pkg.torch.cuda.is_available():
            _pkg.torch.cuda.empty_cache()
        return d_a, g_a, a_m, g_m, val

    def _capture_last_hidden(
        mounter: CartridgeBankMounter,
        arm_manifest: Optional[Dict[str, Any]],
        tok_spans: Sequence[Tuple[str, str, List[int]]],
    ) -> Dict[int, torch.Tensor]:
        past_h, cache_ok = _prefill_history_no_grad(mounter, arm_manifest, tok_spans[:-1])
        box: Dict[int, torch.Tensor] = {}
        hks = []
        try:
            for li, blk in enumerate(layers):
                def _mk(i: int):
                    def _fn(_m, _a, out):
                        t = out[0] if isinstance(out, tuple) else out
                        box[i] = t[0, -1].detach().clone()
                    return _fn
                hks.append(blk.register_forward_hook(_mk(li)))
            with _pkg.torch.no_grad():
                if cache_ok and tok_spans:
                    _pkg._mount_bank_grad_safe(mounter, arm_manifest, tok_spans[-1][0], None)
                    cur_ids = _pkg.torch.tensor([tok_spans[-1][2]], device=device)
                    model(input_ids=cur_ids, cache=past_h, use_cache=True, **ltk_kw)
                else:
                    all_ids_c = [tid for _, _, s_ids in tok_spans for tid in s_ids]
                    full_ids_c = _pkg.torch.tensor([all_ids_c], device=device)
                    _pkg._run_token_sliced_mlp_fallback(
                        model, mounter, arm_manifest, tok_spans, input_ids=full_ids_c, logits_to_keep=1
                    )
        finally:
            for h in hks:
                h.remove()
        return box

    with _pkg.CartridgeBankMounter(model, manifest) as mounter:
        m_tot_width = max((int(blk.mlp.gate_proj.weight.shape[0]) for blk in layers), default=0)
        arm_a_manifest = manifest if has_reference else None
        if arm_a_manifest is None and manifest is not None:
            mounter.mount_stock_w0()
        da_p, ga_p, am_p, gm_p, m_pass = _fb_fork(mounter, arm_a_manifest, pass_tok_spans, m_tot_width)
        da_f, ga_f, am_f, gm_f, m_fail = _fb_fork(mounter, manifest, fail_tok_spans, m_tot_width)
        if manifest and fail_tok_spans:
            mounter.mount(_pkg._analysis_bank(fail_tok_spans[-1][0], manifest))

        w_u, final_norm_w = _pkg._get_unembedding_and_final_norm(model)
        w_eff_cpu = w_u.cpu().float() * final_norm_w.cpu().float().unsqueeze(0)
        neuron_records: List[Dict[str, Any]] = []
        for li in range(n_layers):
            wd_raw = layers[li].mlp.down_proj.weight.detach().float().cpu()
            m_tot = min(int(am_f[li].shape[0]), int(wd_raw.shape[1]))
            scores = (am_f[li][:m_tot] - am_p[li][:m_tot]) * (0.5 * (gm_f[li][:m_tot] + gm_p[li][:m_tot]))
            wd_col = wd_raw[:, :m_tot]
            top_vals, top_cols = _pkg.torch.topk(scores.abs(), k=min(6, m_tot))
            for v_abs, c_idx in zip(top_vals.tolist(), top_cols.tolist()):
                is_slot = base_m > 0 and c_idx >= base_m
                n_lbl = f"L{li:02d}.SLOT#{c_idx - base_m:02d}" if is_slot else f"L{li:02d}.c{c_idx:04d}"
                tok_proj = w_eff_cpu @ wd_col[:, c_idx]
                top_tok = tokenizer.decode([int(tok_proj.argmax().item())]).replace("\n", "\\n")
                neuron_records.append(
                    {
                        "neuron": n_lbl,
                        "layer": li,
                        "col": c_idx,
                        "is_cartridge_slot": is_slot,
                        "atp_star": float(scores[c_idx].item()),
                        "abs_atp": float(v_abs),
                        "act_pass": float(am_p[li][c_idx].item()),
                        "act_fail": float(am_f[li][c_idx].item()),
                        "top_unembed_tok": top_tok[:12],
                    }
                )
        neuron_records.sort(key=lambda r: r["abs_atp"], reverse=True)
        top_neurons = neuron_records[:18]

        ps_layers = sorted(
            {
                min(max(0, n_layers - 1), cand_l)
                for cand_l in (
                    max(0, n_layers // 4),
                    max(0, n_layers // 2 - 2),
                    max(0, (5 * n_layers) // 8),
                    max(0, (3 * n_layers) // 4),
                    max(0, n_layers - 3),
                    max(0, n_layers - 2),
                    max(0, n_layers - 1),
                )
            }
        )
        if arm_a_manifest is None and manifest is not None:
            mounter.mount_stock_w0()
        h_pass = _capture_last_hidden(mounter, arm_a_manifest, pass_tok_spans)
        h_fail = _capture_last_hidden(mounter, manifest, fail_tok_spans)

    arm_a_tag = reference_label if has_reference else "FAIL Base W_0"
    arm_b_tag = "FAIL" if has_reference else "FAIL Cartridge"
    # Decode Patchscopes on unmounted Base W_0 so inspection prompt generation stays fluent:
    if _pkg._is_category_pair_meta(pair_meta):
        next_action_prompt = _pkg._CATEGORY_NEXT_ACTION_PATCHSCOPE_PROMPT
        observed_state_prompt = _pkg._CATEGORY_OBSERVED_STATE_PATCHSCOPE_PROMPT
    else:
        next_action_prompt = _pkg._SQL_NEXT_ACTION_PATCHSCOPE_PROMPT
        observed_state_prompt = _pkg._SQL_OBSERVED_STATE_PATCHSCOPE_PROMPT
    prompts = {
        f"{arm_a_tag} Next Action": (h_pass, next_action_prompt),
        f"{arm_b_tag} Next Action": (h_fail, next_action_prompt),
        f"{arm_a_tag} Observed State": (h_pass, observed_state_prompt),
        f"{arm_b_tag} Observed State": (h_fail, observed_state_prompt),
    }
    from ..scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer

    model_name_str = str(
        pair_meta.get("model_id")
        or getattr(getattr(model, "config", None), "_name_or_path", None)
        or "Qwen/Qwen3.5-0.8B"
    )
    ps_analyzer = HeadAndPatchscopeAnalyzer(model=model, tokenizer=tokenizer, model_name=model_name_str)
    ps_table: Dict[str, List[str]] = {k: [] for k in prompts}
    with _pkg.torch.no_grad():
        for row_k, (src_box, tgt_prompt) in prompts.items():
            for l_src in ps_layers:
                h_src = src_box[l_src]
                src_states = [
                    h_src.unsqueeze(0).unsqueeze(0)
                    if l_i == l_src
                    else h_src.new_zeros((1, 1, int(h_src.numel())))
                    for l_i in range(n_layers)
                ]
                cell_res = ps_analyzer.run_multitoken_patchscope(
                    source_text="",
                    source_pos=0,
                    source_layer=l_src,
                    target_prompt=tgt_prompt,
                    target_layer=l_src,
                    max_new_tokens=6,
                    source_hidden_states=src_states,
                    target_prompt_name=row_k,
                )
                phrase = tokenizer.decode(cell_res.generated_token_ids).replace("\n", " ").strip()[:30]
                ps_table[row_k].append(phrase)

    atp_attn = [float(_pkg.torch.dot(da_f[i] - da_p[i], 0.5 * (ga_f[i] + ga_p[i])).item()) for i in range(n_layers)]
    atp_mlp = [float(_pkg.torch.dot(am_f[i] - am_p[i], 0.5 * (gm_f[i] + gm_p[i])).item()) for i in range(n_layers)]

    fig, axes = _pkg.plt.subplots(
        3, 1, figsize=(16.5, 13.0), dpi=155, gridspec_kw={"height_ratios": [1.1, 1.15, 1.05]}, constrained_layout=True
    )
    lx = _pkg.np.arange(n_layers)
    btypes = ["GQA" if not hasattr(layers[i], "linear_attn") else "DN" for i in range(n_layers)]
    axes[0].bar(lx - 0.18, atp_attn, 0.35, label="Attn / Gated-DeltaNet AtP* (FAIL - PASS)", color="#2c7bb6")
    axes[0].bar(lx + 0.18, atp_mlp, 0.35, label="SwiGLU MLP (+Cartridge ΔW) AtP* (FAIL - PASS)", color="#d7191c")
    axes[0].axhline(0.0, color="#222222", linewidth=0.9)
    axes[0].set_xticks(lx)
    axes[0].set_xticklabels([f"L{i:02d}\n({b})" for i, b in enumerate(btypes)], fontsize=7.2)
    axes[0].set_ylabel(f"AtP* ({pair_meta['pos_mode']} - {pair_meta['neg_mode']})")
    p1_hdr = (
        f"1. Trapezoidal Attribution Patching (`AtP*`): {target_label} (n={pair_meta['fail_node_id']}, margin={m_fail:+.2f}) "
        f"vs {reference_label} (n={pair_meta['pass_node_id']}, margin={m_pass:+.2f})"
        if has_reference
        else (
            f"1. Trapezoidal Attribution Patching (`AtP*`): FAIL Cartridge (n={pair_meta['fail_node_id']}, margin={m_fail:+.2f}) "
            f"vs FAIL Base W_0 (n={pair_meta['fail_node_id']}, margin={m_pass:+.2f})"
        )
    )
    axes[0].set_title(
        p1_hdr,
        fontsize=10,
        fontweight="bold",
    )
    axes[0].legend(loc="upper left", fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.25)

    nx = _pkg.np.arange(len(top_neurons))
    n_labels = [f"{r['neuron']}\n({r['top_unembed_tok']!r})" for r in top_neurons]
    n_vals = [r["atp_star"] for r in top_neurons]
    n_cols = ["#7570b3" if r["is_cartridge_slot"] else ("#1b9e77" if r["atp_star"] >= 0 else "#d95f02") for r in top_neurons]
    axes[1].bar(nx, n_vals, 0.62, color=n_cols)
    axes[1].axhline(0.0, color="#222222", linewidth=0.9)
    axes[1].set_xticks(nx)
    axes[1].set_xticklabels(n_labels, rotation=28, ha="right", fontsize=7.8)
    axes[1].set_ylabel("Neuron / Slot AtP*")
    axes[1].set_title(
        "2. Top 18 Individual SwiGLU Neurons & Compiled Cartridge Slots (`Purple = SLOT#k`, `Orange = Misfiring Against Target`)",
        fontsize=10,
        fontweight="bold",
    )
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].axis("off")
    col_hdrs = [f"L{l:02d}" for l in ps_layers]
    row_lbls = list(ps_table.keys())
    cells = [[ps_table[rk][ci] for ci in range(len(ps_layers))] for rk in row_lbls]
    tbl = axes[2].table(cellText=cells, rowLabels=row_lbls, colLabels=col_hdrs, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.8)
    tbl.scale(1.0, 2.05)
    p3_cmp = f"{reference_label} vs {target_label}" if has_reference else "FAIL Base W_0 vs FAIL Cartridge"
    axes[2].set_title(
        f"3. Open-Ended Multi-Token `Patchscopes` (6-Token Readout Across Layers: {p3_cmp})",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    if "cartridge_header" in pair_meta:
        fig.suptitle(pair_meta["cartridge_header"])
    fig.savefig(out_png, dpi=155)
    _pkg.plt.close(fig)

    top0 = top_neurons[0] if top_neurons else {"layer": max(0, n_layers - 2), "col": 0, "neuron": f"L{max(0, n_layers - 2):02d}.c0000"}
    return {
        "figure": str(out_png),
        "pass_margin": m_pass,
        "fail_margin": m_fail,
        "top_neuron_layer": int(top0["layer"]),
        "top_neuron_col": int(top0["col"]),
        "top_neuron_label": str(top0["neuron"]),
        "top_atp_neurons": top_neurons[:10],
        "patchscopes_multitoken": {rk: dict(zip(col_hdrs, v)) for rk, v in ps_table.items()},
    }


def render_head_and_receptor_microscope_card(
    model: torch.nn.Module,
    tokenizer: Any,
    model_id: str,
    pair_meta: Dict[str, Any],
    fail_wire_text: str,
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    out_png: Path,
    *,
    target_neuron_layer: int,
    target_neuron_col: int,
    target_neuron_label: Optional[str] = None,
    active_bank: str = "OrientTrunk",
    fail_spans: Optional[Sequence[BranchWireSpan]] = None,
) -> Dict[str, Any]:
    """
    Lens 3 (`head_heatmap`):
      Calls `HeadAndPatchscopeAnalyzer` + `render_head_source_token_heatmap` on `Sibling FAIL`
      with incremental per-span `CartridgeBankMounter` switching (`use_cache=True` up to cursor)
      pointed directly at `(pos_tok_id, neg_tok_id)` and the `#1` highest-`|AtP*|` receptor!
    """
    from ..scopes.head_and_patchscope import HeadAndPatchscopeAnalyzer, render_head_source_token_heatmap

    fail_tok_spans = _pkg._resolve_token_spans(
        tokenizer, fail_wire_text, fail_spans, max_tokens=1536, cursor_bank=active_bank
    )
    fail_ids_trunc = [tid for _, _, s_ids in fail_tok_spans for tid in s_ids]
    fail_txt = tokenizer.decode(fail_ids_trunc) if fail_ids_trunc else _pkg._truncate_wire_text_by_tokens(tokenizer, fail_wire_text, max_tokens=1536)
    override_ids = fail_ids_trunc if fail_ids_trunc else tokenizer.encode(fail_txt, add_special_tokens=False)
    with _pkg.torch.no_grad(), _pkg.CartridgeBankMounter(model, manifest) as mounter:
        proxy = _pkg._IncrementalSpanScheduledModelProxy(model, mounter, manifest, fail_tok_spans)
        analyzer = HeadAndPatchscopeAnalyzer(model=proxy, tokenizer=tokenizer, model_name=model_id)
        t_last = max(0, len(override_ids) - 1)
        rep_attr = analyzer.compute_full_head_and_source_attribution(
            fail_txt,
            token_pos=t_last,
            cand_a_id=pos_tok_id,
            cand_b_id=neg_tok_id,
            target_neuron_layer=target_neuron_layer,
            target_neuron_col=target_neuron_col,
            input_ids_override=override_ids,
        )
    if target_neuron_label:
        suffix = "[gate]" if str(rep_attr["target_neuron"].get("neuron_label", "")).endswith("[gate]") else ""
        rep_attr["target_neuron"]["neuron_label"] = f"{target_neuron_label}{suffix}"

    dn_top20 = [
        {
            "head_label": dh.head_label,
            "mean_beta": float(dh.beta_write_gate),
            "mean_decay": float(dh.decay_retention),
            "mean_flinch_dla": float(dh.dla_score),
            "mean_write_norm": float(dh.write_norm_1024d),
        }
        for dh in sorted(rep_attr["deltanet_heads"], key=lambda h: abs(float(h.dla_score)), reverse=True)[:20]
    ]
    up_top16 = [
        {
            "head_label": u["head_label"],
            "head_type": u["head_type"],
            "mean_receptor_exact_dla": float(u["receptor_exact_dla"]),
            "hint": str(u.get("top_source_token", "")),
        }
        for u in rep_attr["upstream_heads_into_target_neuron"][:16]
    ]
    prob_id = f"{pair_meta['tree_id']} n={pair_meta['fail_node_id']}"
    render_head_source_token_heatmap(out_png, rep_attr, dn_top20, up_top16, problem_id=prob_id,
                                     subtitle=pair_meta.get("cartridge_header"))
    return {
        "figure": str(out_png),
        "target_receptor": rep_attr["target_neuron"],
        "top_deltanet_heads": dn_top20[:6],
        "top_upstream_receptor_heads": up_top16[:6],
    }
