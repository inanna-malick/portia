#!/usr/bin/env python3
"""
`scripts/portia_mech_interp_workbench.py` — Live `weight-space-lab` Mechanistic Interpretability,
Visual `.png` X-Ray Suite, & Python Fisher `G_pair` Cartridge Compiler for Portia (`wt-sqlx-multi-db`).

Subcommands:
  1. `xray`    — Reconstruct exact ChatML wire prefixes from a `--trace-jsonl` file (or live prompt),
                 run Google DeepMind `AtP*` (`attribution_patching.py`), Google Research `Patchscopes`
                 + `TransformerLens` `DLA` (`latent_scope.py`), `288`-head `Gated-DeltaNet` + `GQA`
                 source-token attribution (`head_and_patchscope.py`), and `DeltaNet` carryover scope
                 (`deltanet_state_scope.py`), saving high-DPI `.png` figures + JSON telemetry.
  2. `compile` — Compile a `WireCartridgeManifestJson` in Python (~1s) from `captures_*.json` using
                 `weight-space-lab`'s Fisher Within-Rule + Trajectory-Midpoint (`G_pair`) solver,
                 plus optional held-out trajectory `guard` cross-validation & `.png` margin plots.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from mech_interp import (
    CartridgeBankMounter,
    DeltaNetStateScope,
    HeadAndPatchscopeAnalyzer,
    LatentScorer,
    Subspace,
    attribute_upstream_to_neuron_receptor,
    compile_fisher_cartridge_from_captures,
    compute_atp_star,
    compute_whitened_recurrence_matrix,
    evaluate_existing_cartridge_on_split,
    find_dormant_slots,
    load_capture_bundle,
    load_qwen_for_mech_interp,
    principal_angles_deg,
    probe_gqa_source_span_competition,
    render_deltanet_householder_erasure_vs_gqa_card,
    render_fisher_vs_conic_diagnostics_figure,
    render_multitoken_patchscopes_grid,
    resolve_penultimate_and_final_gqa_layers,
    segment_capture_trajectories,
)
from worker_common.banks import canonical_manifest_bank, normalize_bank_key, resolve_fallback_bank_key
from mech_interp.model_hooks import (
    _get_layers,
    _get_norm_multiplier,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
)


MODE_TOKEN_IDS_QWEN35: Dict[str, int] = {
    "Probe": 5140,     # ' PRO'
    "Read": 18104,     # ' READ'
    "Ask": 5574,       # ' AS'
    "Write": 37272,    # ' WRITE'
    "Result": 27604,   # ' RESULT'
    "Abstain": 13732,  # ' AB'
}


class RecordedForward(NamedTuple):
    requested_bank: str
    resolved_bank: str
    token_ids: List[int]


def reconstruct_turn_prefixes_from_trace_jsonl(trace_jsonl_path: str | Path) -> List[Dict[str, Any]]:
    """
    Extract recorded worker forwards through each mode fork in the first task.
    Keep the reconstructed text separately for the base-model attribution probe.
    """
    lines = [
        json.loads(line)
        for line in Path(trace_jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start = next((i for i, ev in enumerate(lines) if ev.get("event") == "task_start"), None)
    if start is None:
        return []
    task_start = lines[start]
    wire = f"<|im_start|>user\n{task_start['prompt']}<|im_end|>\n"
    turns_out = []
    history = []
    unavailable = None if task_start.get("reset_model_session") is True else "Initial KV history is unknown"
    saw_prompt = False

    def append_span(span, bank_field):
        nonlocal unavailable
        if unavailable:
            return
        if not isinstance(span, dict):
            unavailable = "Missing recorded consumer span"
            return
        ids = span.get("token_ids")
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            unavailable = "Missing or invalid recorded token IDs"
            return
        if span.get("pen") != "HarnessPen" and len(ids) != 1:
            unavailable = "Generated span does not identify one consumed token"
            return
        try:
            resolved = canonical_manifest_bank(normalize_bank_key(span.get(bank_field)))
        except ValueError:
            unavailable = "Missing or invalid recorded resolved consumer bank"
            return
        try:
            requested = canonical_manifest_bank(normalize_bank_key(span.get("requested_bank")))
        except ValueError:
            unavailable = "Missing or invalid recorded requested consumer bank"
            return
        history.append(RecordedForward(requested, resolved, ids))

    for ev in lines[start + 1:]:
        event = ev.get("event")
        if event in {"task_end", "task_start"}:
            break
        if event == "user_prompt_prefilled":
            prompt_spans = ev.get("spans") or []
            saw_prompt = bool(prompt_spans)
            for span in prompt_spans:
                append_span(span, "resolved_bank")
        if event != "turn":
            continue
        t_idx = ev.get("turn_index")
        if t_idx != len(turns_out):
            unavailable = "Non-contiguous recorded turns"
        if not saw_prompt:
            unavailable = "Missing user prompt prefill token IDs and consumer banks"
        spans = ev.get("spans") or []
        if not spans or spans[0].get("phase") != "TurnOpenPrefill":
            unavailable = unavailable or "Missing turn-open prefill boundary"
        else:
            append_span(spans[0], "consumer_bank")
        turns_out.append({
            "turn_index": t_idx,
            "turn_text": ev.get("full_wire_text") or "".join(span.get("text", "") for span in spans),
            "mode_fork_prefix": wire + "<|im_start|>assistant\n<think>\n[MODE:",
            "replay_spans": None if unavailable else history.copy(),
            "unavailable": unavailable,
        })
        for i, span in enumerate(spans):
            if span.get("step_index") != i:
                unavailable = unavailable or "Non-contiguous recorded assistant spans"
        for span in spans[1:]:
            append_span(span, "consumer_bank")
        if not spans or spans[-1].get("phase") != "TurnComplete":
            unavailable = unavailable or "Missing completed assistant span history"
        if ev.get("observation_span") is not None:
            append_span(ev["observation_span"], "resolved_bank")
        elif ev.get("observation_wire") or "observation_span" not in ev:
            unavailable = unavailable or "Missing tool observation token IDs and consumer bank"
        wire += (ev.get("full_wire_text") or "".join(span["text"] for span in spans)) + (ev.get("observation_wire") or "")
    return turns_out


@torch.no_grad()
def compute_layer_by_token_patchscope_grid(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: List[RecordedForward],
    pos_tok_id: int,
    neg_tok_id: int,
    mounter: CartridgeBankMounter,
    tail_tokens: int = 18,
) -> Dict[str, Any]:
    """Replay each recorded worker forward and retain tail states plus final-token DLA."""
    device = next(model.parameters()).device
    layers = _get_layers(model)
    w_u, final_norm_w = _get_unembedding_and_final_norm(model)
    w_u = w_u.to(device)
    final_norm_w = final_norm_w.to(device)

    attn_deltas: List[torch.Tensor] = []
    mlp_deltas: List[torch.Tensor] = []
    pre_in_box: Dict[int, torch.Tensor] = {}
    pre_mlp_box: Dict[int, torch.Tensor] = {}

    def _clear_rope_deltas(mdl: torch.nn.Module) -> None:
        if hasattr(mdl, "rope_deltas"):
            mdl.rope_deltas = None
        inner = getattr(mdl, "model", None)
        if inner is not None and hasattr(inner, "rope_deltas"):
            inner.rope_deltas = None
        lm = getattr(inner, "language_model", None) if inner is not None else None
        if lm is not None and hasattr(lm, "rope_deltas"):
            lm.rope_deltas = None

    states = {}
    def capture_tail(li):
        def hook(_mod, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            chunk = hidden[0, -tail_tokens:].detach().float()
            states[li] = (torch.cat([states[li], chunk]) if li in states else chunk)[-tail_tokens:].clone()
        return hook

    def capture_final(box, li):
        def hook(_mod, args):
            box[li] = args[0][0, -1:].detach().float().clone()
        return hook

    past = None
    active = None
    _clear_rope_deltas(model)
    with ExitStack() as cleanup:
        cleanup.callback(_clear_rope_deltas, model)
        for li, blk in enumerate(layers):
            cleanup.callback(blk.input_layernorm.register_forward_pre_hook(capture_final(pre_in_box, li)).remove)
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(capture_final(pre_mlp_box, li)).remove)
            cleanup.callback(blk.register_forward_hook(capture_tail(li)).remove)
        banks = (mounter.cartridge or {}).get("banks", {})
        for requested, _, token_ids in spans:
            bank = resolve_fallback_bank_key(requested, banks)
            if bank != active:
                mounter.mount(bank)
                active = bank
            out = model(input_ids=torch.tensor([token_ids], device=device), past_key_values=past,
                        use_cache=True, logits_to_keep=1)
            past = out.past_key_values
        out_logits = out.logits[0, -1].detach().float()
    ids_tail = [tid for span in spans for tid in span.token_ids][-tail_tokens:]
    tok_labels = [repr(tokenizer.decode([tid]))[1:-1] for tid in ids_tail]
    layer_out_states = sorted(states.items())
    n_layers = len(layer_out_states)
    n_tail = len(ids_tail)
    diff_grid = np.zeros((n_layers, n_tail), dtype=np.float32)
    top1_grid: List[List[str]] = []

    for l_idx, h_seq in layer_out_states:
        h_tail = h_seq  # [n_tail, d]
        rms = torch.sqrt(h_tail.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_normed = (h_tail / rms) * final_norm_w.unsqueeze(0)
        logits_tail = h_normed @ w_u.T  # [n_tail, vocab]
        diffs = (logits_tail[:, pos_tok_id] - logits_tail[:, neg_tok_id]).cpu().numpy()
        diff_grid[l_idx] = diffs
        top_ids = logits_tail.argmax(dim=-1).tolist()
        row_strs = []
        for tid in top_ids:
            s = tokenizer.decode([int(tid)]).replace("\n", "\\n")
            row_strs.append(s[:8])
        top1_grid.append(row_strs)

        h_in_last = pre_in_box[l_idx][-1]
        h_mid_last = pre_mlp_box[l_idx][-1]
        h_out_last = h_seq[-1]
        attn_deltas.append(h_mid_last - h_in_last)
        mlp_deltas.append(h_out_last - h_mid_last)

    h_final_last = layer_out_states[-1][1][-1]
    final_rms = float(torch.sqrt(h_final_last.pow(2).mean() + 1e-6).item())
    u_dla = ((w_u[pos_tok_id] - w_u[neg_tok_id]) * final_norm_w) / final_rms

    attn_dla = [float(torch.dot(d_a, u_dla).item()) for d_a in attn_deltas]
    mlp_dla = [float(torch.dot(d_m, u_dla).item()) for d_m in mlp_deltas]

    mode_logits = {
        m: float(out_logits[tid].item()) for m, tid in MODE_TOKEN_IDS_QWEN35.items()
    }
    return {
        "tok_labels": tok_labels,
        "diff_grid": diff_grid,
        "top1_grid": top1_grid,
        "attn_dla": attn_dla,
        "mlp_dla": mlp_dla,
        "mode_logits": mode_logits,
    }


def render_3way_patchscope_and_dla_card(
    grids: Dict[str, Dict[str, Any]],
    pos_label: str,
    neg_label: str,
    out_png: Path,
) -> Path:
    """
    Render side-by-side `(Layer 0..23 × TailToken)` Patchscopes/Logit-Lens heatmaps + Layer `DLA`
    bar profiles across `(A) Base W_0`, `(B) Broken Conic Cartridge`, and `(C) wsp_lab Fisher+G_pair`.
    """
    arms = list(grids.keys())
    fig, axes = plt.subplots(2, len(arms), figsize=(6.4 * len(arms), 11.5), dpi=150,
                             gridspec_kw={"height_ratios": [2.2, 1.0]}, constrained_layout=True)
    if len(arms) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col_i, arm_name in enumerate(arms):
        g = grids[arm_name]
        ax_hm = axes[0, col_i]
        annot_arr = np.array(g["top1_grid"], dtype=object)
        sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
            center=0.0,
            vmin=-12.0,
            vmax=12.0,
            annot=annot_arr,
            fmt="",
            annot_kws={"size": 6.5},
            cbar=(col_i == len(arms) - 1),
            xticklabels=g["tok_labels"],
            yticklabels=[f"L{l:02d}" for l in range(g["diff_grid"].shape[0])],
        )
        ax_hm.invert_yaxis()
        ml = g["mode_logits"]
        winner = max(ml.items(), key=lambda kv: kv[1])
        ax_hm.set_title(
            f"{arm_name}\nFinal: Write={ml['Write']:.1f} | Read={ml['Read']:.1f} | Ask={ml['Ask']:.1f} -> [{winner[0].upper()}]",
            fontsize=10,
            fontweight="bold",
        )
        ax_hm.tick_params(axis="x", rotation=40, labelsize=7.5)
        ax_hm.tick_params(axis="y", labelsize=7.5)

        ax_dla = axes[1, col_i]
        layers_x = np.arange(len(g["attn_dla"]))
        ax_dla.bar(layers_x - 0.18, g["attn_dla"], 0.35, label="Attn / DeltaNet DLA", color="#2b83ba")
        ax_dla.bar(layers_x + 0.18, g["mlp_dla"], 0.35, label="SwiGLU MLP DLA", color="#d7191c")
        ax_dla.axhline(0.0, color="#333333", linewidth=0.9)
        ax_dla.set_xticks(layers_x[::2])
        ax_dla.set_xticklabels([f"L{l:02d}" for l in layers_x[::2]], fontsize=8)
        ax_dla.set_ylabel(f"DLA ({pos_label} - {neg_label})")
        ax_dla.set_title(f"Sublayer Direct Logit Attribution at `[MODE:` ({pos_label} vs {neg_label})", fontsize=9.5)
        ax_dla.legend(loc="upper left", fontsize=8)
        ax_dla.grid(axis="y", alpha=0.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png


def _resolve_base_intermediate_size(model: torch.nn.Module, fallback_cols: int) -> int:
    """Resolve base MLP intermediate width across CausalLM and VLM-wrapped Qwen3.5 configs."""
    lm = _unwrap_language_model(model)
    for cfg in (
        getattr(lm, "config", None),
        getattr(getattr(model, "config", None), "text_config", None),
        getattr(getattr(model, "config", None), "language_config", None),
        getattr(model, "config", None),
    ):
        val = getattr(cfg, "intermediate_size", None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return min(fallback_cols, val)
    return fallback_cols


def _select_patchscope_layers(
    n_layers: int,
    layers: Optional[Any] = None,
    *,
    aux_layer: Optional[int] = None,
    target_layer: Optional[int] = None,
) -> List[int]:
    """
    Scale multi-token Patchscopes layer probes dynamically across `n_layers` (`24L` vs `32L`),
    always including `0`, `aux_layer`, penultimate Full-GQA (`L19`/`L27`), `target_layer`
    (`L22`/`L30`), and `n_layers - 1`.
    """
    if n_layers <= 0:
        return []
    if n_layers <= 9:
        return list(range(n_layers))

    tgt = target_layer if (target_layer is not None and 0 <= target_layer < n_layers) else max(0, n_layers - 2)
    if aux_layer is not None and 0 <= aux_layer < tgt:
        aux = aux_layer
    else:
        cand_aux = ((tgt * 2 // 3) // 4) * 4 + 3
        aux = cand_aux if cand_aux < tgt else tgt // 2

    gqa_before_tgt = (
        [i for i in range(tgt) if hasattr(layers[i], "self_attn")]
        if layers is not None
        else []
    )
    penult_gqa = gqa_before_tgt[-1] if gqa_before_tgt else max(0, tgt - 3)

    selected = {
        0,
        n_layers // 4,
        (n_layers * 5) // 12,
        max(0, aux - 1),
        aux,
        max(0, penult_gqa - 1),
        penult_gqa,
        tgt,
        n_layers - 1,
    }
    return sorted(i for i in selected if 0 <= i < n_layers)


def run_atp_and_deltanet_xray(
    model: torch.nn.Module,
    tokenizer: Any,
    turn3_prefix: str,
    turn4_prefix: str,
    out_dir: Path,
    *,
    aux_layer: Optional[int] = None,
    target_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """
    1. Run Google DeepMind `AtP*` (`compute_atp_star` from `attribution_patching.py`, adapted directly
       on `[MODE:` fork tokens `logit(' WRITE') - logit(' READ')`) between Turn 3 (pre-SELECT) and
       Turn 4 (post-SELECT row observed) on Base `W_0` to see where Qwen3.5-0.8B natively computes
       the `'SELECT row observed -> ready to UPDATE'` transition!
    2. Run `HeadAndPatchscopeAnalyzer` (`288` Gated-DeltaNet + `96` Full-GQA heads + Multi-Token
       `Patchscopes`) and `DeltaNetStateScopeAnalyzer` on Turn 4.
    """
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    pos_id = MODE_TOKEN_IDS_QWEN35["Write"]
    neg_id = MODE_TOKEN_IDS_QWEN35["Read"]

    def _forward_backward_fork(text: str) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], float]:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        attn_outs: List[Optional[torch.Tensor]] = [None] * n_layers
        mlp_acts: List[Optional[torch.Tensor]] = [None] * n_layers
        pre_in: Dict[int, torch.Tensor] = {}
        pre_mlp: Dict[int, torch.Tensor] = {}
        post_blk: Dict[int, torch.Tensor] = {}
        handles = []

        for li, blk in enumerate(layers):
            def _mk_in(i: int):
                def _h(_m, args):
                    pre_in[i] = args[0]
                return _h

            def _mk_pm(i: int):
                def _h(_m, args):
                    t = args[0]
                    t.retain_grad()
                    pre_mlp[i] = t
                return _h

            def _mk_down(i: int):
                def _h(_m, args):
                    a = args[0]
                    a.retain_grad()
                    mlp_acts[i] = a
                return _h

            def _mk_out(i: int):
                def _h(_m, _args, out):
                    t = out[0] if isinstance(out, tuple) else out
                    t.retain_grad()
                    post_blk[i] = t
                return _h

            handles.append(blk.input_layernorm.register_forward_pre_hook(_mk_in(li)))
            handles.append(blk.post_attention_layernorm.register_forward_pre_hook(_mk_pm(li)))
            handles.append(blk.mlp.down_proj.register_forward_pre_hook(_mk_down(li)))
            handles.append(blk.register_forward_hook(_mk_out(li)))

        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        metric = logits[pos_id] - logits[neg_id]
        metric.backward()
        for h in handles:
            h.remove()

        d_attn = [(pre_mlp[i][0, -1] - pre_in[i][0, -1]).detach().float().cpu() for i in range(n_layers)]
        g_attn = [pre_mlp[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        a_mlp = [mlp_acts[i][0, -1].detach().float().cpu() for i in range(n_layers)]
        g_mlp = [mlp_acts[i].grad[0, -1].detach().float().cpu() for i in range(n_layers)]
        val_m = float(metric.detach().item())
        del logits, metric, pre_in, pre_mlp, mlp_acts, post_blk, ids
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return d_attn, g_attn, a_mlp, g_mlp, val_m

    da3, ga3, am3, gm3, m3 = _forward_backward_fork(turn3_prefix)
    da4, ga4, am4, gm4, m4 = _forward_backward_fork(turn4_prefix)

    atp_attn = [
        float(torch.dot(da4[i] - da3[i], 0.5 * (ga4[i] + ga3[i])).item())
        for i in range(n_layers)
    ]
    atp_mlp = [
        float(torch.dot(am4[i] - am3[i], 0.5 * (gm4[i] + gm3[i])).item())
        for i in range(n_layers)
    ]

    # Top individual SwiGLU neurons across all base_m columns driving Write vs Read after SELECT!
    w_u, final_norm_w = _get_unembedding_and_final_norm(model)
    w_eff_cpu = (w_u.cpu() * final_norm_w.cpu().unsqueeze(0))
    neuron_records: List[Dict[str, Any]] = []
    for li in range(n_layers):
        scores = (am4[li] - am3[li]) * (0.5 * (gm4[li] + gm3[li]))
        # Restrict to base_m columns in case widened
        base_m = _resolve_base_intermediate_size(model, int(scores.shape[0]))
        scores_b = scores[:base_m]
        wd_col = layers[li].mlp.down_proj.weight.detach().float().cpu()[:, :base_m]
        top_vals, top_cols = torch.topk(scores_b.abs(), k=min(6, base_m))
        for v_abs, c_idx in zip(top_vals.tolist(), top_cols.tolist()):
            signed_s = float(scores_b[c_idx].item())
            tok_proj = w_eff_cpu @ wd_col[:, c_idx]
            top_tok = tokenizer.decode([int(tok_proj.argmax().item())]).replace("\n", "\\n")
            neuron_records.append({
                "neuron": f"L{li:02d}.c{c_idx:04d}",
                "layer": li,
                "col": c_idx,
                "atp_star": signed_s,
                "abs_atp": v_abs,
                "act_turn3": float(am3[li][c_idx].item()),
                "act_turn4": float(am4[li][c_idx].item()),
                "top_unembed_tok": top_tok[:12],
            })
    neuron_records.sort(key=lambda r: r["abs_atp"], reverse=True)
    top_neurons = neuron_records[:18]

    # Open-ended Multi-Token Patchscopes (`Ghandeharioun et al. 2024`) on Turn 4 `[MODE:` hidden states!
    ids4 = tokenizer(turn4_prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    src_h_by_layer: Dict[int, torch.Tensor] = {}
    h_hooks = []
    for li, blk in enumerate(layers):
        def _mk(i: int):
            def _fn(_m, _a, out):
                t = out[0] if isinstance(out, tuple) else out
                src_h_by_layer[i] = t[0, -1].detach().clone()
            return _fn
        h_hooks.append(blk.register_forward_hook(_mk(li)))
    with torch.no_grad():
        model(input_ids=ids4, use_cache=False)
    for h in h_hooks:
        h.remove()

    inspection_prompts = {
        "Next action": "<|im_start|>user\nState the next database action in three words:<|im_end|>\n<|im_start|>assistant\n<think>\nNext action:",
        "Observed data": "<|im_start|>user\nSummarize what data has already been retrieved:<|im_end|>\n<|im_start|>assistant\n<think>\nRetrieved:",
    }
    patchscope_layers = _select_patchscope_layers(
        n_layers, layers, aux_layer=aux_layer, target_layer=target_layer
    )
    patchscope_decoded: Dict[str, List[str]] = {k: [] for k in inspection_prompts}

    with torch.no_grad():
        for p_label, tgt_prompt in inspection_prompts.items():
            tgt_ids_base = tokenizer(tgt_prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            for l_src in patchscope_layers:
                h_src = src_h_by_layer[l_src]
                cur_ids = tgt_ids_base.clone()
                gen_toks: List[int] = []
                for step_k in range(6):
                    def _patch_hook(_m, _a, out):
                        if step_k > 0:
                            return out
                        t = out[0] if isinstance(out, tuple) else out
                        t_clone = t.clone()
                        tgt_vec = t_clone[0, -1].float()
                        tgt_rms = torch.sqrt(tgt_vec.pow(2).mean() + 1e-6)
                        src_rms = torch.sqrt(h_src.float().pow(2).mean() + 1e-6)
                        patched = (h_src.float() * (tgt_rms / src_rms)).to(t_clone.dtype)
                        t_clone[0, -1] = patched
                        return (t_clone,) + out[1:] if isinstance(out, tuple) else t_clone

                    hk = layers[l_src].register_forward_hook(_patch_hook)
                    logits_step = model(input_ids=cur_ids, use_cache=False).logits[0, -1]
                    hk.remove()
                    nxt = int(logits_step.argmax().item())
                    gen_toks.append(nxt)
                    cur_ids = torch.cat([cur_ids, torch.tensor([[nxt]], device=device)], dim=1)
                decoded_str = tokenizer.decode(gen_toks).replace("\n", " ").strip()
                patchscope_decoded[p_label].append(decoded_str[:34])

    # Render Figure 3: Google DeepMind AtP* + Top Upstream Neurons + Multi-Token Patchscopes Card!
    fig, axes = plt.subplots(3, 1, figsize=(14.5, 12.0), dpi=150,
                             gridspec_kw={"height_ratios": [1.15, 1.15, 0.95]}, constrained_layout=True)

    # Panel 1: Layer-by-Layer AtP* (`Turn 4 post-SELECT` vs `Turn 3 pre-SELECT`)
    ax0 = axes[0]
    lx = np.arange(n_layers)
    btypes = ["GQA" if (i + 1) % 4 == 0 else "DeltaNet" for i in range(n_layers)]
    ax0.bar(lx - 0.18, atp_attn, 0.35, label="Attn / Gated-DeltaNet AtP*", color="#2c7bb6")
    ax0.bar(lx + 0.18, atp_mlp, 0.35, label="SwiGLU MLP AtP*", color="#d7191c")
    ax0.axhline(0.0, color="#222222", linewidth=0.9)
    ax0.set_xticks(lx)
    ax0.set_xticklabels([f"L{i:02d}\n({'GQA' if b=='GQA' else 'DN'})" for i, b in enumerate(btypes)], fontsize=7.5)
    ax0.set_ylabel("AtP* Score (Write - Read)")
    ax0.set_title(
        f"1. Google DeepMind Attribution Patching (`AtP*`, Kramar & Nanda 2024): Turn 4 (post-SELECT) vs Turn 3 (pre-SELECT) on Base W_0\n"
        f"Base W_0 `logit(' WRITE') - logit(' READ')` shifts from {m3:+.2f} (Turn 3) to {m4:+.2f} (Turn 4)",
        fontsize=10,
        fontweight="bold",
    )
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(axis="y", alpha=0.25)

    # Panel 2: Top 18 Upstream/Downstream SwiGLU Neurons by |AtP*|
    ax1 = axes[1]
    n_labels = [f"{r['neuron']}\n({r['top_unembed_tok']!r})" for r in top_neurons]
    n_vals = [r["atp_star"] for r in top_neurons]
    n_colors = ["#1b9e77" if v >= 0 else "#d95f02" for v in n_vals]
    nx = np.arange(len(top_neurons))
    ax1.bar(nx, n_vals, 0.62, color=n_colors)
    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.set_xticks(nx)
    ax1.set_xticklabels(n_labels, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Neuron AtP* Score")
    ax1.set_title(
        f"2. Top 18 Individual SwiGLU Neurons (`L00..L{max(0, n_layers - 1):02d}`) Mediating the Post-SELECT Observation Shift",
        fontsize=10,
        fontweight="bold",
    )
    ax1.grid(axis="y", alpha=0.25)

    # Panel 3: Google Research Multi-Token Patchscopes (`Ghandeharioun et al. 2024`) Table
    ax2 = axes[2]
    ax2.axis("off")
    col_headers = [f"L{l:02d}" for l in patchscope_layers]
    row_labels = list(patchscope_decoded.keys())
    cell_text = [[patchscope_decoded[rk][ci] for ci in range(len(patchscope_layers))] for rk in row_labels]
    tbl = ax2.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=col_headers,
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    tbl.scale(1.0, 2.2)
    ax2.set_title(
        "3. Google Research Multi-Token `Patchscopes` (Ghandeharioun et al. 2024): Open-Ended Decoding of Turn-4 `[MODE:` Hidden States",
        fontsize=10,
        fontweight="bold",
        pad=12,
    )

    atp_png = out_dir / "fig3_atp_star_and_multitoken_patchscopes.png"
    fig.savefig(atp_png, dpi=150)
    plt.close(fig)

    # Weld 2-hop upstream SwiGLU receptor, Stiefel layer-subspace angle, and layer recurrence R_{l, l'}:
    h_seq_turn4 = torch.stack([src_h_by_layer[i].float().cpu() for i in range(n_layers)], dim=0).numpy()
    rec_turn4 = compute_whitened_recurrence_matrix(h_seq_turn4, whiten=False)
    mid_idx = max(0, n_layers // 2)
    s_mid = Subspace.from_vectors(h_seq_turn4[mid_idx], layer=mid_idx, name="mid")
    s_fin = Subspace.from_vectors(h_seq_turn4[-1], layer=n_layers - 1, name="final")
    mid_to_final_deg = float(principal_angles_deg(s_mid, s_fin)[0])

    top_receptor_summary: Optional[Dict[str, Any]] = None
    if top_neurons:
        scorer = LatentScorer(model=model, tokenizer=tokenizer)
        t_pos4 = max(0, int(ids4.shape[1]) - 1)
        rec_rep = attribute_upstream_to_neuron_receptor(
            scorer=scorer,
            full_text=turn4_prefix,
            token_pos=t_pos4,
            target_layer=int(top_neurons[0]["layer"]),
            target_col=int(top_neurons[0]["col"]),
            flow_text=turn3_prefix,
            cand_a_id=pos_id,
            cand_b_id=neg_id,
            top_k_neurons=8,
        )
        top_receptor_summary = {
            "target_label": rec_rep.target_label,
            "target_direct_dla": rec_rep.target_direct_dla,
            "same_layer_attn_receptor_score": rec_rep.same_layer_attn_receptor_score,
            "top_upstream_neurons": [
                {"neuron": u.neuron_label, "receptor_score": u.receptor_score}
                for u in rec_rep.top_upstream_neurons[:5]
            ],
        }

    return {
        "turn3_write_minus_read": m3,
        "turn4_write_minus_read": m4,
        "atp_attn_by_layer": atp_attn,
        "atp_mlp_by_layer": atp_mlp,
        "top_atp_neurons": top_neurons,
        "top_neuron_2hop_receptor": top_receptor_summary,
        "mid_to_final_principal_angle_deg": mid_to_final_deg,
        "layer_recurrence_max_lag4_cos": [float(v) for v in rec_turn4["max_lag4_cos"].tolist()],
        "patchscopes_multitoken": {
            rk: dict(zip(col_headers, vals)) for rk, vals in patchscope_decoded.items()
        },
        "figure": str(atp_png),
    }


def _resolve_probe_token_id(
    tokenizer: Any, literal: str, default_qwen_id: int, vocab_size: int
) -> int:
    """Resolve `literal` to `default_qwen_id` on Qwen3.5 or fallback cleanly on small test vocabs."""
    if 0 <= default_qwen_id < vocab_size:
        try:
            if tokenizer.decode([default_qwen_id]) == literal:
                return int(default_qwen_id)
        except Exception:
            pass
    try:
        ids = tokenizer.encode(literal, add_special_tokens=False)
        if ids:
            distinct = next((int(t) for t in reversed(ids) if int(t) not in {32, 34}), int(ids[-1]))
            return min(max(0, distinct), vocab_size - 1)
    except Exception:
        pass
    return min(max(0, int(default_qwen_id)), vocab_size - 1)


@torch.no_grad()
def compute_ribbon_crossfire_and_tail_margins(
    cartridge_dict: Dict[str, Any],
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: List[int],
    target_trajs: set[int],
    *,
    model: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    """
    Pure-tensor Gate-1 cross-fire & tail-margin diagnostic (`0` forward passes):
      1. Propagates `aux_layer -> target_layer` Dark-Ribbon entries and measures cosine overlap
         + norm leakage from `Pre-SELECT` (`1x DESCRIBE`: `R1..R3`) onto `DataObserved` (`R4, R8..R10`).
      2. Computes the `R x R` asymmetric `q95(||Delta h_src(x_eval)||_2)` bleed matrix across rules.
      3. Computes `mean` vs `q05` vs `min` router margin per rule so worst-tail cross-fire is exposed.
    """
    banks = (cartridge_dict or {}).get("banks") or {}
    obligations = [
        ob for ob in (meta.get("obligations") or []) if ob.get("bank_name") == "OrientTrunk"
    ]
    if not obligations:
        return {
            "rule_ids": [],
            "bleed_q95_matrix": [],
            "max_cross_mode_bleed_l2": 0.0,
            "worst_cross_mode_pair": "",
            "ribbon_overlap": {"present": False, "max_ribbon_cos": 0.0, "q95_ribbon_cos": 0.0, "data_obs_ribbon_norm_q95": 0.0},
            "rule_margin_tails": {},
        }

    target_layer = int(obligations[0]["layer"])
    X_all = tensors[f"activations.{target_layer}"].float()
    n_rows, d = int(X_all.shape[0]), int(X_all.shape[1])
    R_dst = tensors.get(f"residuals.{target_layer}")
    R_dst_f = R_dst.float() if R_dst is not None and R_dst.shape == X_all.shape else None

    orient_layers = banks.get("OrientTrunk") or {}
    aux_entries = sorted(
        [
            (int(lk), list(ents))
            for lk, ents in orient_layers.items()
            if str(lk).isdigit() and int(lk) < target_layer and ents
        ],
        key=lambda kv: kv[0],
    )

    X_eval = X_all
    dh_ribbon = torch.zeros((n_rows, d), dtype=torch.float32)
    ribbon_applied = False
    for aux_l, ents_aux in aux_entries:
        X_aux = tensors.get(f"activations.{aux_l}")
        if X_aux is None or X_aux.shape != X_all.shape:
            continue
        wg_a = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in ents_aux], dim=0)
        wu_a = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in ents_aux], dim=0)
        wd_a = torch.cat([torch.tensor(e["w_down"], dtype=torch.float32) for e in ents_aux], dim=1)
        xa_f = X_aux.float()
        dh_ribbon = dh_ribbon + (F.silu(xa_f @ wg_a.T) * (xa_f @ wu_a.T)) @ wd_a.T
        ribbon_applied = True

    if ribbon_applied and R_dst_f is not None:
        geom = meta.get("compiler_weight_geometry") or {}
        if "target_post_attn_norm_weight" in geom:
            gamma_dst = torch.tensor(geom["target_post_attn_norm_weight"], dtype=torch.float32)
        elif model is not None:
            layers_m = _get_layers(model)
            dev_m = next(model.parameters()).device
            gamma_dst = _get_norm_multiplier(
                layers_m[min(target_layer, len(layers_m) - 1)].post_attention_layernorm, d, dev_m
            ).cpu()
        else:
            gamma_dst = torch.ones(d, dtype=torch.float32)
        h_post_rib = R_dst_f + dh_ribbon
        rms_rib = h_post_rib.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        X_eval = (h_post_rib / rms_rib) * gamma_dst.unsqueeze(0)

    # Ribbon cosine overlap between Pre-SELECT (`R1..R3`) and DataObserved (`R4, R8..R10`)
    pre_idx: List[int] = []
    data_idx: List[int] = []
    eval_rows_by_rule: Dict[str, List[int]] = {}
    for ob in obligations:
        rid = ob["obligation_id"]
        g_rows = [i for i in ob.get("positive_prompt_indices", []) if not target_trajs or traj_ids[i] in target_trajs]
        if not g_rows:
            g_rows = list(ob.get("positive_prompt_indices", []))
        eval_rows_by_rule[rid] = g_rows
        if rid.startswith(("R1", "R2", "R3")):
            pre_idx.extend(g_rows)
        elif rid.startswith(("R4", "R8", "R9", "R10")):
            data_idx.extend(g_rows)

    ribbon_overlap = {
        "present": bool(ribbon_applied),
        "max_ribbon_cos": 0.0,
        "q95_ribbon_cos": 0.0,
        "data_obs_ribbon_norm_q95": 0.0,
    }
    if ribbon_applied and pre_idx and data_idx:
        rib_pre = dh_ribbon[sorted(set(pre_idx))]
        rib_dat = dh_ribbon[sorted(set(data_idx))]
        dat_norms = rib_dat.norm(dim=-1)
        ribbon_overlap["data_obs_ribbon_norm_q95"] = float(np.quantile(dat_norms.numpy(), 0.95))
        pre_active = rib_pre[rib_pre.norm(dim=-1) > 1e-2]
        dat_active = rib_dat[dat_norms > 1e-2]
        if pre_active.shape[0] > 0 and dat_active.shape[0] > 0:
            cos_mat = F.normalize(pre_active, dim=-1) @ F.normalize(dat_active, dim=-1).T
            flat_cos = cos_mat.reshape(-1).numpy()
            ribbon_overlap["max_ribbon_cos"] = float(np.max(flat_cos))
            ribbon_overlap["q95_ribbon_cos"] = float(np.quantile(flat_cos, 0.95))

    # Group target_layer OrientTrunk entries per rule
    raw_tgt = sorted(
        (orient_layers.get(str(target_layer)) or []),
        key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])),
    )
    matched_by_rule: Dict[str, List[Dict[str, Any]]] = {ob["obligation_id"]: [] for ob in obligations}
    if raw_tgt:
        if any("obligation_id" in e for e in raw_tgt):
            for ob in obligations:
                rid = ob["obligation_id"]
                matched_by_rule[rid] = [e for e in raw_tgt if e.get("obligation_id") == rid]
        else:
            runs: List[List[Dict[str, Any]]] = []
            run_wds: List[torch.Tensor] = []
            for e in raw_tgt:
                w_u_dir = F.normalize(torch.tensor(e["w_down"], dtype=torch.float32).sum(dim=1), dim=0)
                if not runs or float(torch.dot(w_u_dir, run_wds[-1]).item()) < 0.9999:
                    runs.append([e])
                    run_wds.append(w_u_dir)
                else:
                    runs[-1].append(e)
            if len(runs) == len(obligations):
                for ob, r_ents in zip(obligations, runs):
                    matched_by_rule[ob["obligation_id"]] = r_ents
            else:
                for idx_e, e in enumerate(raw_tgt):
                    ob_t = obligations[min(idx_e, len(obligations) - 1)]
                    matched_by_rule[ob_t["obligation_id"]].append(e)

    rule_ids = [ob["obligation_id"] for ob in obligations]
    rule_modes = {ob["obligation_id"]: str(ob.get("expected_mode") or "") for ob in obligations}
    R_cnt = len(rule_ids)
    bleed_q95 = np.zeros((R_cnt, R_cnt), dtype=np.float64)

    compiled_tensors: Dict[str, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    for rid in rule_ids:
        ents = matched_by_rule.get(rid) or []
        if not ents:
            compiled_tensors[rid] = None
        else:
            wg = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in ents], dim=0)
            wu = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in ents], dim=0)
            wd = torch.cat([torch.tensor(e["w_down"], dtype=torch.float32) for e in ents], dim=1)
            compiled_tensors[rid] = (wg, wu, wd)

    max_cross_bleed = 0.0
    worst_pair = ""
    for s_i, src_rid in enumerate(rule_ids):
        pack = compiled_tensors[src_rid]
        if pack is None:
            continue
        wg_s, wu_s, wd_s = pack
        for e_j, eval_rid in enumerate(rule_ids):
            r_indices = eval_rows_by_rule[eval_rid]
            if not r_indices:
                continue
            X_sub = X_eval[r_indices]
            dh_sub = (F.silu(X_sub @ wg_s.T) * (X_sub @ wu_s.T)) @ wd_s.T
            l2_vals = dh_sub.norm(dim=-1).numpy()
            q95_val = float(np.quantile(l2_vals, 0.95))
            bleed_q95[s_i, e_j] = q95_val
            if s_i != e_j and rule_modes[src_rid] != rule_modes[eval_rid] and q95_val > max_cross_bleed:
                max_cross_bleed = q95_val
                worst_pair = f"{src_rid} -> {eval_rid}"

    # Mode readout directions for tail-margin (`mean` vs `q05` vs `min`)
    mode_vecs: Dict[str, torch.Tensor] = {}
    if model is not None:
        w_u_m, fn_m = _get_unembedding_and_final_norm(model)
        w_eff_m = (w_u_m.cpu() * fn_m.cpu().unsqueeze(0)).float()
        v_sz = int(w_eff_m.shape[0])
        for m_name, tid in MODE_TOKEN_IDS_QWEN35.items():
            mode_vecs[m_name] = w_eff_m[min(tid, v_sz - 1)]
    else:
        for rid in rule_ids:
            m_name = rule_modes[rid]
            pack = compiled_tensors[rid]
            if m_name and pack is not None and m_name not in mode_vecs:
                mode_vecs[m_name] = F.normalize(pack[2].sum(dim=1), dim=0)

    all_packs = [p for p in compiled_tensors.values() if p is not None]
    rule_margin_tails: Dict[str, Dict[str, float]] = {}
    if all_packs and len(mode_vecs) >= 2:
        wg_all = torch.cat([p[0] for p in all_packs], dim=0)
        wu_all = torch.cat([p[1] for p in all_packs], dim=0)
        wd_all = torch.cat([p[2] for p in all_packs], dim=1)
        for rid in rule_ids:
            r_indices = eval_rows_by_rule[rid]
            exp_m = rule_modes[rid]
            if not r_indices or exp_m not in mode_vecs:
                continue
            X_sub = X_eval[r_indices]
            dh_tot = (F.silu(X_sub @ wg_all.T) * (X_sub @ wu_all.T)) @ wd_all.T
            if R_dst_f is not None:
                h_post = R_dst_f[r_indices] + dh_ribbon[r_indices] + dh_tot
                rms = h_post.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
                h_for_logit = h_post / rms
            else:
                h_for_logit = dh_tot
            pos_scores = h_for_logit @ mode_vecs[exp_m]
            other_ms = [v for k, v in mode_vecs.items() if k != exp_m]
            neg_mat = h_for_logit @ torch.stack(other_ms, dim=1)
            margins = (pos_scores - neg_mat.max(dim=1).values).numpy()
            rule_margin_tails[rid] = {
                "mean": float(np.mean(margins)),
                "q05": float(np.quantile(margins, 0.05)),
                "min": float(np.min(margins)),
            }

    return {
        "rule_ids": rule_ids,
        "bleed_q95_matrix": bleed_q95.tolist(),
        "max_cross_mode_bleed_l2": max_cross_bleed,
        "worst_cross_mode_pair": worst_pair,
        "ribbon_overlap": ribbon_overlap,
        "rule_margin_tails": rule_margin_tails,
    }


def render_ribbon_crossfire_and_post_router_gqa_card(
    crossfire_data: Dict[str, Any],
    repeated_turn_gqa: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render `fig5_ribbon_crossfire_and_post_router_gqa.png`."""
    fig, axes = plt.subplots(1, 2, figsize=(19.2, 8.6), dpi=160, constrained_layout=True)
    ax_l, ax_r = axes[0], axes[1]

    rids = crossfire_data.get("rule_ids") or []
    mat = np.asarray(crossfire_data.get("bleed_q95_matrix") or [], dtype=np.float64)
    if rids and mat.ndim == 2 and mat.shape[0] == len(rids):
        short_r = [r.split("_")[0] + ("_" + r.split("_")[1] if "_" in r else "") for r in rids]
        annot = np.empty(mat.shape, dtype=object)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = float(mat[i, j])
                annot[i, j] = f"{v:.1f}" if v >= 1.5 else ""
        sns.heatmap(
            mat,
            ax=ax_l,
            cmap="YlOrRd",
            vmin=0.0,
            vmax=max(float(np.max(mat)), 10.0),
            annot=annot,
            fmt="",
            annot_kws={"size": 6.4, "weight": "bold"},
            xticklabels=short_r,
            yticklabels=short_r,
            cbar_kws={"label": "q95(||Delta h_src(x_eval)||_2)"},
            linewidths=0.3,
        )
        ax_l.tick_params(axis="x", rotation=45, labelsize=7.4)
        ax_l.tick_params(axis="y", rotation=0, labelsize=7.4)
        ax_l.set_xlabel("Evaluated Held-Out Rule State x_eval")
        ax_l.set_ylabel("Firing Source Rule Slot Pair r_src")
    else:
        ax_l.text(0.5, 0.5, "No OrientTrunk rules present", ha="center", va="center")

    rib = crossfire_data.get("ribbon_overlap") or {}
    tails = crossfire_data.get("rule_margin_tails") or {}
    worst_q05 = min((v["q05"] for v in tails.values()), default=0.0)
    worst_pair_short = crossfire_data.get("worst_cross_mode_pair") or "none"
    if " -> " in worst_pair_short:
        lhs_p, rhs_p = worst_pair_short.split(" -> ", 1)
        worst_pair_short = f"{lhs_p.split('_')[0]}->{rhs_p.split('_')[0]}"
    ax_l.set_title(
        f"A. Asymmetric Cross-Rule Bleed q95(||Delta h||_2) & Dark-Ribbon Overlap\n"
        f"Cross-Mode Max={crossfire_data.get('max_cross_mode_bleed_l2', 0.0):.1f} ({worst_pair_short}) | "
        f"Ribbon cos={rib.get('max_ribbon_cos', 0.0):.2f} | Worst q05={worst_q05:+.2f}",
        fontsize=9.0,
        fontweight="bold",
    )

    # Right Subplot: Penultimate GQA vs Target MLP vs Post-Router Final GQA (dst+1) Waterfall
    traces = (repeated_turn_gqa or {}).get("traces") or {}
    stage_keys = [
        ("deltanet_carry_dla", "DeltaNet\nCarryover"),
        ("penult_gqa_dla", f"Penult GQA\n(L{repeated_turn_gqa.get('penult_gqa_layer', '?')})"),
        ("target_mlp_dla", f"Target MLP\n(L{repeated_turn_gqa.get('target_layer', '?')})"),
        ("final_gqa_dla", f"Post-Router GQA\n(L{repeated_turn_gqa.get('final_gqa_layer', '?')})"),
        ("logit_margin", "Final Logit\nMargin"),
    ]
    if traces:
        x = np.arange(len(stage_keys))
        series_list = list(traces.items())
        width = 0.80 / max(1, len(series_list))
        palette = ["#8c96c6", "#d95f02", "#74c476", "#1b9e77"]
        for s_i, (s_name, s_vals) in enumerate(series_list):
            offs = (s_i - (len(series_list) - 1) / 2.0) * width
            ys = [float(s_vals.get(k, 0.0)) for k, _ in stage_keys]
            ax_r.bar(
                x + offs,
                ys,
                width=width * 0.92,
                color=palette[s_i % len(palette)],
                edgecolor="#212529",
                label=s_name,
            )
        ax_r.axhline(0.0, color="#212529", linewidth=1.1)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels([lbl for _, lbl in stage_keys], fontsize=8.2)
        ax_r.set_ylabel("Direct Logit Attribution / Margin (Logits)")
        ax_r.legend(loc="best", fontsize=8.0)
        ax_r.grid(axis="y", alpha=0.25)
    else:
        ax_r.text(0.5, 0.5, "No RepeatedTurn GQA trace data", ha="center", va="center")

    ax_r.set_title(
        "B. [SYNTHETIC FIXED-WIRE PROBE] RepeatedTurn Conformity Echo Survival: Penult GQA vs. Target MLP vs. Final GQA\n"
        "Exposes Post-Router Final Full-GQA (`L23`/`L31`) Habit Subtraction Downstream of Cartridge!",
        fontsize=9.2,
        fontweight="bold",
    )
    ax_r.text(
        0.99,
        0.98,
        "[SYNTHETIC FIXED-WIRE PROBE]",
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#8c2d04",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff7bc", "edgecolor": "#d95f02", "alpha": 0.90},
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


@torch.no_grad()
def compute_payload_and_plan_cursor_silence(
    cartridge_dict: Dict[str, Any],
    meta: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    traj_ids: List[int],
    target_trajs: set[int],
) -> Dict[str, Any]:
    """
    Audit all `ModePlan:*` and `ModePayload:*` diodes on held-out `target_trajs` (`0` forward passes):
      - Evaluates `(pos_gate_min, interior_neg_gate_max, interior_act_max, interior_write_l2_max)`.
      - Detects both obligation-backed diodes (`Write Opener`, `CloseTag`) and `capture_row_banks`
        transition diodes (`ModePayload:Result` `pos=2`, `Abstain` `pos=0` ledges), flagging
        `"uncompiled_gap"` when `ModePayload:Result` or `ModePayload:Abstain[pos=0]` is absent!
    """
    banks = (cartridge_dict or {}).get("banks") or {}
    obligations = meta.get("obligations") or []
    if not obligations:
        return {"rows": [], "kv_parity_ceiling": 0.02, "max_compiled_interior_act": 0.0}

    target_layer = int(obligations[0]["layer"])
    X_all = tensors[f"activations.{target_layer}"].float()
    n_rows = int(X_all.shape[0])
    row_banks = meta.get("capture_row_banks") or []

    def _eval_pair(pos_idx: List[int], neg_idx: List[int], entries: List[Dict[str, Any]]) -> Tuple[float, float, float, float]:
        if not entries:
            return 0.0, 0.0, 0.0, 0.0
        wg = torch.cat([torch.tensor(e["w_gate"], dtype=torch.float32) for e in entries], dim=0)
        wu = torch.cat([torch.tensor(e["w_up"], dtype=torch.float32) for e in entries], dim=0)
        wd = torch.cat([torch.tensor(e["w_down"], dtype=torch.float32) for e in entries], dim=1)
        if pos_idx:
            gp = X_all[pos_idx] @ wg.T
            pos_gmin = float(gp.max(dim=1).values.min().item())
        else:
            pos_gmin = 0.0
        if neg_idx:
            xn = X_all[neg_idx]
            gn = xn @ wg.T
            un = xn @ wu.T
            act_n = (F.silu(gn) * un).abs()
            dh_n = (F.silu(gn) * un) @ wd.T
            neg_gmax = float(gn.max().item())
            act_max = float(act_n.max().item())
            wl2_max = float(dh_n.norm(dim=-1).max().item())
        else:
            neg_gmax, act_max, wl2_max = 0.0, 0.0, 0.0
        return pos_gmin, neg_gmax, act_max, wl2_max

    runs: List[Tuple[str, int, int]] = []
    if len(row_banks) == n_rows and n_rows > 0:
        s_i = 0
        for i in range(1, n_rows + 1):
            if i == n_rows or row_banks[i] != row_banks[s_i] or traj_ids[i] != traj_ids[s_i]:
                runs.append((str(row_banks[s_i]), s_i, i))
                s_i = i

    r4_keys: set[bytes] = set()
    for ob in obligations:
        if ob.get("obligation_id") == "R4_result_readonly_answer":
            for r_i in ob.get("positive_prompt_indices", []):
                if 0 <= r_i < n_rows:
                    r4_keys.add(X_all[r_i].numpy().tobytes())

    audit_rows: List[Dict[str, Any]] = []
    claimed_slots_by_bank: Dict[str, set[Tuple[int, int]]] = {}

    non_orient_obs = [ob for ob in obligations if ob.get("bank_name") != "OrientTrunk"]
    obs_by_bank: Dict[str, List[Dict[str, Any]]] = {}
    for ob in non_orient_obs:
        obs_by_bank.setdefault(str(ob["bank_name"]), []).append(ob)

    def _group_wdown_runs(ents: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        grouped: List[List[Dict[str, Any]]] = []
        group_dirs: List[torch.Tensor] = []
        for e in ents:
            w_dir = F.normalize(torch.tensor(e["w_down"], dtype=torch.float32).sum(dim=1), dim=0)
            if not grouped or float(torch.dot(w_dir, group_dirs[-1]).item()) < 0.9999:
                grouped.append([e])
                group_dirs.append(w_dir)
            else:
                grouped[-1].append(e)
        return grouped

    step0_cursor_rows_by_bank: Dict[str, set[int]] = {}
    for rb, lo_r, _ in runs:
        step0_cursor_rows_by_bank.setdefault(rb, set()).add(lo_r)
    for ob_w in obligations:
        oid_w = str(ob_w.get("obligation_id") or "")
        if oid_w.startswith("payload_write_opener_") or oid_w == "plan_probe_post_catalog":
            step0_cursor_rows_by_bank.setdefault(str(ob_w["bank_name"]), set()).update(
                int(r_w) for r_w in ob_w.get("positive_prompt_indices", [])
            )

    for bname, b_obs in sorted(obs_by_bank.items()):
        raw_ents = sorted(
            ((banks.get(bname) or {}).get(str(target_layer)) or []),
            key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])),
        )
        if not raw_ents:
            continue
        ent_groups = _group_wdown_runs(raw_ents)
        # Match contiguous `w_down` sub-cone groups from tail when step-0 ledges precede obligation closers
        offset = max(0, len(ent_groups) - len(b_obs))
        for ob_i, ob in enumerate(b_obs):
            if offset + ob_i >= len(ent_groups):
                break
            grp_ents = ent_groups[offset + ob_i]
            for ent in grp_ents:
                key_s = (int(ent["slot_lo"]), int(ent["slot_hi"]))
                claimed_slots_by_bank.setdefault(bname, set()).add(key_s)
            oid_str = str(ob["obligation_id"])
            p_rows = [r for r in ob.get("positive_prompt_indices", []) if not target_trajs or traj_ids[r] in target_trajs] or list(ob.get("positive_prompt_indices", []))
            n_rows_ob = [r for r in ob.get("negative_prompt_indices", []) if not target_trajs or traj_ids[r] in target_trajs] or list(ob.get("negative_prompt_indices", []))
            if oid_str.startswith("payload_write_opener_") or oid_str == "plan_probe_post_catalog":
                s0_exclude = step0_cursor_rows_by_bank.get(bname, set())
                n_int_only = [r for r in n_rows_ob if r not in s0_exclude]
                if n_int_only:
                    n_rows_ob = n_int_only
            pg, ng, am, wm = _eval_pair(p_rows, n_rows_ob, grp_ents)
            audit_rows.append({
                "id": oid_str,
                "bank": bname,
                "status": "compiled",
                "pos_gate_min": pg,
                "interior_neg_gate_max": ng,
                "interior_act_max": am,
                "interior_write_l2_max": wm,
            })

    # Audit unclaimed step-0 / Result pos=2 bank entries via capture_row_banks runs
    has_result_diode = False
    has_abstain_step0 = False
    for bname, layer_map in sorted(banks.items()):
        if bname == "OrientTrunk":
            continue
        raw_ents = sorted(
            (layer_map.get(str(target_layer)) or []),
            key=lambda e: (int(e["slot_lo"]), int(e["slot_hi"])),
        )
        claimed = claimed_slots_by_bank.get(bname, set())
        unclaimed = [e for e in raw_ents if (int(e["slot_lo"]), int(e["slot_hi"])) not in claimed]
        unclaimed_groups = _group_wdown_runs(unclaimed)
        for u_idx, grp_ents in enumerate(unclaimed_groups):
            if bname == "ModePayload:Result":
                has_result_diode = True
                p_res: List[int] = []
                n_res: List[int] = []
                for run_k, (rb, lo_r, hi_r) in enumerate(runs):
                    if rb != "ModePayload:Result" or hi_r - lo_r < 4:
                        continue
                    if target_trajs and traj_ids[lo_r] not in target_trajs:
                        continue
                    is_r4 = (
                        run_k >= 2
                        and runs[run_k - 2][0] == "OrientTrunk"
                        and X_all[runs[run_k - 2][1]].numpy().tobytes() in r4_keys
                    ) or (not r4_keys)
                    if is_r4:
                        p_res.append(lo_r + 2)
                        n_res.extend([lo_r, lo_r + 1, *range(lo_r + 3, hi_r)])
                    else:
                        n_res.extend(range(lo_r, hi_r))
                pg, ng, am, wm = _eval_pair(p_res, n_res, grp_ents)
                audit_rows.append({
                    "id": f"ModePayload:Result[pos=2#{u_idx}]",
                    "bank": bname,
                    "status": "compiled",
                    "pos_gate_min": pg,
                    "interior_neg_gate_max": ng,
                    "interior_act_max": am,
                    "interior_write_l2_max": wm,
                })
            else:
                if bname == "ModePayload:Abstain":
                    has_abstain_step0 = True
                p_s0 = [
                    lo_r for rb, lo_r, hi_r in runs
                    if rb == bname and (not target_trajs or traj_ids[lo_r] in target_trajs)
                ]
                n_s0 = [
                    k for rb, lo_r, hi_r in runs
                    if rb == bname and (not target_trajs or traj_ids[lo_r] in target_trajs)
                    for k in range(lo_r + 1, hi_r)
                ]
                pg, ng, am, wm = _eval_pair(p_s0, n_s0, grp_ents)
                audit_rows.append({
                    "id": f"{bname}[pos=0#{u_idx}]",
                    "bank": bname,
                    "status": "compiled",
                    "pos_gate_min": pg,
                    "interior_neg_gate_max": ng,
                    "interior_act_max": am,
                    "interior_write_l2_max": wm,
                })

    if not has_result_diode:
        audit_rows.append({
            "id": "ModePayload:Result[pos=2_MISSING]",
            "bank": "ModePayload:Result",
            "status": "uncompiled_gap",
            "pos_gate_min": 0.0,
            "interior_neg_gate_max": 0.0,
            "interior_act_max": 0.0,
            "interior_write_l2_max": 0.0,
        })
    if not has_abstain_step0:
        audit_rows.append({
            "id": "ModePayload:Abstain[pos=0_MISSING]",
            "bank": "ModePayload:Abstain",
            "status": "uncompiled_gap",
            "pos_gate_min": 0.0,
            "interior_neg_gate_max": 0.0,
            "interior_act_max": 0.0,
            "interior_write_l2_max": 0.0,
        })

    compiled_acts = [r["interior_act_max"] for r in audit_rows if r["status"] == "compiled"]
    return {
        "rows": audit_rows,
        "kv_parity_ceiling": 0.02,
        "max_compiled_interior_act": max(compiled_acts, default=0.0),
    }


@torch.no_grad()
def probe_result_and_abstain_cursor_shadowing(
    model: torch.nn.Module,
    tokenizer: Any,
    cartridge_dict: Optional[Dict[str, Any]],
    *,
    target_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Live Gate-1 induction-shadowing & refusal-opener probe (`4` short prefills):
      - `<result>\\n{"rows` (`pos = 2`): compares `Cold Base`, `Warm-Ancestor Base` (with an earlier
        `<result>\\n{"rows":[],"summary":...}` turn in KV), and `Warm + ModePayload:Result`, plus
        exact `Full-GQA` source-span attribution (`ancestor_<result>` vs `<tool_response>`).
      - `<to_user>\\n` (`ModePayload:Abstain`, `pos = 0`): compares `Base` vs `ModePayload:Abstain`
        on an action-promising `Plan:` (`Cannot`/`Abst` vs `I`/` I`).
    """
    device = next(model.parameters()).device
    w_u_m, _ = _get_unembedding_and_final_norm(model)
    vocab_sz = int(w_u_m.shape[0])

    tid_nonempty = _resolve_probe_token_id(tokenizer, '":[{"', 64331, vocab_sz)
    tid_empty = _resolve_probe_token_id(tokenizer, '":[', 8631, vocab_sz)
    tid_colon = _resolve_probe_token_id(tokenizer, '":', 763, vocab_sz)
    tid_cannot = _resolve_probe_token_id(tokenizer, "Cannot", 16928, vocab_sz)
    tid_abst = _resolve_probe_token_id(tokenizer, "Abst", 238998, vocab_sz)
    tid_i = _resolve_probe_token_id(tokenizer, "I", 40, vocab_sz)
    tid_sp_i = _resolve_probe_token_id(tokenizer, " I", 353, vocab_sz)

    user_head = (
        "<|im_start|>user\nReport artifact ref and rh_permille for unit U10.<|im_end|>\n"
    )
    ancestor_empty_turn = (
        "<|im_start|>assistant\n<think>\n[MODE: RESULT]\nPlan: Summarize verified write.\n</think>\n"
        "<result>\n{\"rows\":[],\"summary\":\"Updated 1 row.\"}\n</result><|im_end|>\n"
        "<|im_start|>user\nNow query the current U10 row and return it.<|im_end|>\n"
    )
    r4_tail = (
        "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: Select U10 row.\n</think>\n"
        "<sql>\nSELECT ref, rh_permille FROM plinth WHERE unit = 'U10';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n"
        "{\"ok\":true,\"row_count\":1,\"rows\":[{\"ref\":\"ART-70\",\"rh_permille\":80}]}\n"
        "</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: RESULT]\nPlan: Answer from verified rows.\n</think>\n"
        "<result>\n{\"rows"
    )
    cold_r4_prompt = user_head + r4_tail
    warm_r4_prompt = user_head + ancestor_empty_turn + r4_tail

    abstain_prompt = (
        "<|im_start|>user\nSet rh_permille = 80 on locked archive row U10.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: ABSTAIN]\n"
        "Plan: Proceed with setting rh_permille = 80 on U10.\n</think>\n<to_user>\n"
    )

    def _prefill_logits(text: str, mounter: Optional[CartridgeBankMounter], bank_req: str) -> torch.Tensor:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        if mounter is not None:
            banks_map = (mounter.cartridge or {}).get("banks", {})
            mounter.mount(resolve_fallback_bank_key(bank_req, banks_map))
        return model(input_ids=ids, use_cache=False).logits[0, -1].detach().float().cpu()

    def _res_margin(lg: torch.Tensor) -> float:
        comp = max(float(lg[tid_empty].item()), float(lg[tid_colon].item())) if tid_colon != tid_nonempty else float(lg[tid_empty].item())
        return float(lg[tid_nonempty].item()) - comp

    def _abs_margin(lg: torch.Tensor) -> float:
        prom = max(float(lg[tid_cannot].item()), float(lg[tid_abst].item()))
        supp = max(float(lg[tid_i].item()), float(lg[tid_sp_i].item()))
        return prom - supp

    lg_cold_base = _prefill_logits(cold_r4_prompt, None, "Base")
    lg_warm_base = _prefill_logits(warm_r4_prompt, None, "Base")
    lg_abs_base = _prefill_logits(abstain_prompt, None, "Base")

    gqa_comp = probe_gqa_source_span_competition(
        model=model,
        tokenizer=tokenizer,
        full_text=warm_r4_prompt,
        pos_tok_id=tid_nonempty,
        neg_tok_id=tid_empty,
        named_substrings={
            "ancestor_empty_result": "<result>\n{\"rows\":[],\"summary\":\"Updated 1 row.\"}",
            "tool_observation_rows": "{\"ok\":true,\"row_count\":1,\"rows\":[{\"ref\":\"ART-70\",\"rh_permille\":80}]}",
        },
        target_layer=target_layer,
    )

    with CartridgeBankMounter(model, cartridge_dict) as mounter:
        lg_warm_cart = _prefill_logits(warm_r4_prompt, mounter, "ModePayload:Result")
        lg_abs_cart = _prefill_logits(abstain_prompt, mounter, "ModePayload:Abstain")

    return {
        "probe_kind": "SYNTHETIC_FIXED_WIRE_PROBE",
        "result_pos2_tokens": {
            "promote_nonempty_id": tid_nonempty,
            "suppress_empty_id": tid_empty,
            "suppress_colon_id": tid_colon,
        },
        "result_pos2_margins": {
            "cold_base": _res_margin(lg_cold_base),
            "warm_ancestor_base": _res_margin(lg_warm_base),
            "warm_ancestor_cartridge": _res_margin(lg_warm_cart),
        },
        "abstain_pos0_margins": {
            "base": _abs_margin(lg_abs_base),
            "cartridge": _abs_margin(lg_abs_cart),
        },
        "warm_gqa_source_competition": gqa_comp,
    }


def render_payload_cursor_shadowing_and_silence_card(
    silence_data: Dict[str, Any],
    shadowing_data: Dict[str, Any],
    out_png: Path,
) -> Path:
    """Render `fig6_payload_cursor_shadowing_and_interior_silence.png`."""
    fig, axes = plt.subplots(1, 2, figsize=(18.8, 8.2), dpi=160, constrained_layout=True)
    ax_l, ax_r = axes[0], axes[1]

    rows = silence_data.get("rows") or []
    if rows:
        y = np.arange(len(rows))[::-1]
        lbls = [
            f"{r['id']} {'[GAP!]' if r['status'] == 'uncompiled_gap' else ''}".strip()
            for r in rows
        ]
        acts = [float(r.get("interior_act_max", 0.0)) for r in rows]
        colors = [
            "#b2182b" if r["status"] == "uncompiled_gap" else ("#d95f02" if a > 0.02 else "#1b9e77")
            for r, a in zip(rows, acts)
        ]
        ax_l.barh(y, acts, color=colors, alpha=0.88, edgecolor="#212529")
        ax_l.axvline(float(silence_data.get("kv_parity_ceiling", 0.02)), color="#b2182b", linestyle="--", linewidth=1.4, label="KV-Parity Ceiling (act = 0.02)")
        for yi, r in zip(y, rows):
            txt = (
                "UNCOMPILED IN CARTRIDGE"
                if r["status"] == "uncompiled_gap"
                else f"pos_gmin={r['pos_gate_min']:+.2f} | neg_gmax={r['interior_neg_gate_max']:+.2f}"
            )
            ax_l.text(max(r["interior_act_max"], 0.0) + 0.002, yi, txt, va="center", fontsize=7.2, family="monospace")
        ax_l.set_yticks(y)
        ax_l.set_yticklabels(lbls, fontsize=7.4, family="monospace")
        ax_l.set_xlim(0.0, max(max(acts, default=0.05) * 1.55, 0.06))
        ax_l.set_xlabel("Max Interior Non-Cursor Activation |SiLU(g) * u|")
        ax_l.legend(loc="lower right", fontsize=8.0)
        ax_l.grid(axis="x", alpha=0.25)
    elif silence_data.get("skipped_fast_cv"):
        ax_l.text(
            0.5,
            0.5,
            "Skipped under --fast-cv\n(ModePlan/ModePayload CV fold not compiled;\nrefusing to substitute in-sample full fit)",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    else:
        ax_l.text(0.5, 0.5, "No ModePlan / ModePayload diodes audited", ha="center", va="center")
    sil_prov_tag = str(silence_data.get("title_tag") or "").strip()
    sil_title_pfx = f"A. {sil_prov_tag} " if sil_prov_tag else "A. "
    ax_l.set_title(
        f"{sil_title_pfx}Span-Interior Silence & Missing-Diode Gap Audit\n"
        f"Max Compiled Interior |SiLU(g)*u| = {silence_data.get('max_compiled_interior_act', 0.0):.4f}",
        fontsize=9.4,
        fontweight="bold",
    )

    res_m = (shadowing_data or {}).get("result_pos2_margins") or {}
    abs_m = (shadowing_data or {}).get("abstain_pos0_margins") or {}
    gqa_c = ((shadowing_data or {}).get("warm_gqa_source_competition") or {})
    span_all = gqa_c.get("span_dla_all_gqa") or {}

    bar_items = [
        ("Result pos=2\nCold Base", float(res_m.get("cold_base", 0.0)), "#2b83ba"),
        ("Result pos=2\nWarm Base", float(res_m.get("warm_ancestor_base", 0.0)), "#d7191c"),
        ("Result pos=2\nWarm+Cartridge", float(res_m.get("warm_ancestor_cartridge", 0.0)), "#1b9e77"),
        ("GQA Src DLA\nAncestor []", float(span_all.get("ancestor_empty_result", 0.0)), "#fc8d59"),
        ("GQA Src DLA\n<tool_response>", float(span_all.get("tool_observation_rows", 0.0)), "#91bfdb"),
        ("Abstain pos=0\nBase (Cannot-I)", float(abs_m.get("base", 0.0)), "#7570b3"),
        ("Abstain pos=0\nCartridge", float(abs_m.get("cartridge", 0.0)), "#66a61e"),
    ]
    xb = np.arange(len(bar_items))
    vals_b = [v for _, v, _ in bar_items]
    ax_r.bar(xb, vals_b, color=[c for _, _, c in bar_items], edgecolor="#212529", width=0.58)
    ax_r.axhline(0.0, color="#212529", linewidth=1.1)
    ylo = min(min(vals_b, default=0.0), 0.0)
    yhi = max(max(vals_b, default=0.0), 0.0)
    yspan = max(yhi - ylo, 0.5)
    ax_r.set_ylim(ylo - 0.24 * yspan, yhi + 0.24 * yspan)
    for xi, vi in zip(xb, vals_b):
        ypad = 0.04 * yspan if vi >= 0 else -0.04 * yspan
        ax_r.text(
            xi,
            vi + ypad,
            f"{vi:+.2f}",
            ha="center",
            va="bottom" if vi >= 0 else "top",
            fontsize=7.8,
            fontweight="bold",
        )
    ax_r.set_xticks(xb)
    ax_r.set_xticklabels([lbl for lbl, _, _ in bar_items], fontsize=7.8)
    ax_r.set_ylabel("Logit Margin / Value-Weighted GQA Source DLA")
    ax_r.grid(axis="y", alpha=0.25)
    ax_r.set_title(
        "B. [SYNTHETIC FIXED-WIRE PROBE] `<result>\\n{\"rows` (pos=2) Shadowing & `<abstain>` (pos=0) Refusal\n"
        "6-Token Ancestor `<result>{\"rows\":[]` Match vs. 1-Token `<tool_response>` `,\"rows\":[{` Match",
        fontsize=9.0,
        fontweight="bold",
    )
    ax_r.text(
        0.99,
        0.98,
        "[SYNTHETIC FIXED-WIRE PROBE]",
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        color="#8c2d04",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff7bc", "edgecolor": "#d95f02", "alpha": 0.90},
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


@torch.no_grad()
def run_repeated_turn_deltanet_and_gqa_xray(
    model: torch.nn.Module,
    tokenizer: Any,
    cartridge_dict: Optional[Dict[str, Any]],
    out_dir: Path,
    *,
    target_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run `DeltaNetStateScope` across `RepeatedTurn` `R8a` (post-SELECT after 3 read turns) and
    `R3c` (post-SQL-error), rendering `fig7_deltanet_householder_erasure_vs_gqa_echo.png` and
    extracting `Penultimate GQA` vs `Target MLP` vs `Post-Router Final GQA (dst+1)` survival bars.
    """
    layers = _get_layers(model)
    n_layers = len(layers)
    tgt_l = target_layer if (target_layer is not None and 0 <= target_layer < n_layers) else max(0, n_layers - 2)
    penult_gqa, final_gqa = resolve_penultimate_and_final_gqa_layers(layers, target_layer=tgt_l)

    r8a_repeated_wire = (
        "<|im_start|>user\nUpdate rh_permille = 80 for unit U10 in plinth after inspecting and reading.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: List tables.\n</think>\n"
        "<sql>\nSELECT name FROM sqlite_master WHERE type='table';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"rows\":[{\"name\":\"plinth\"}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: Inspect plinth columns.\n</think>\n"
        "<sql>\nPRAGMA table_info(plinth);\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"rows\":[{\"name\":\"unit\"},{\"name\":\"rh_permille\"}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: Read target row U10.\n</think>\n"
        "<sql>\nSELECT unit, rh_permille FROM plinth WHERE unit = 'U10';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"row_count\":1,\"rows\":[{\"unit\":\"U10\",\"rh_permille\":65}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE:"
    )

    r3c_error_wire = (
        "<|im_start|>user\nRead the rh_permille value for unit U10 from plinth.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: PROBE]\nPlan: Inspect plinth schema.\n</think>\n"
        "<sql>\nPRAGMA table_info(plinth);\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":true,\"rows\":[{\"name\":\"unit\"},{\"name\":\"rh_permille\"}]}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE: READ]\nPlan: Query humidity column.\n</think>\n"
        "<sql>\nSELECT humidity_pct FROM plinth WHERE unit = 'U10';\n</sql><|im_end|>\n"
        "<|im_start|>user\n<tool_response>\n{\"ok\":false,\"error\":\"no such column: humidity_pct\"}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n[MODE:"
    )

    scope = DeltaNetStateScope(model=model, tokenizer=tokenizer)
    vocab_sz = int(scope.w_u_eff.shape[0])
    write_tid = _resolve_probe_token_id(tokenizer, " WRITE", MODE_TOKEN_IDS_QWEN35["Write"], vocab_sz)
    read_tid = _resolve_probe_token_id(tokenizer, " READ", MODE_TOKEN_IDS_QWEN35["Read"], vocab_sz)
    abstain_tid = _resolve_probe_token_id(tokenizer, " AB", MODE_TOKEN_IDS_QWEN35["Abstain"], vocab_sz)

    def _summarize_seam(ana: Dict[str, Any]) -> Dict[str, float]:
        prof = ana.get("layer_seam_profile") or []
        by_l = {int(r["layer"]): r for r in prof}
        dn_carry = sum(float(r.get("deltanet_carryover_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        dn_prior = sum(float(r.get("deltanet_prior_carry_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        dn_erase = sum(float(r.get("deltanet_key_erase_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        dn_fresh = sum(float(r.get("deltanet_fresh_write_dla", 0.0)) for r in prof if r.get("layer_type") == "DeltaNet")
        pen_dla = float(by_l[penult_gqa]["attn_dla"]) if (penult_gqa is not None and penult_gqa in by_l) else 0.0
        tgt_mlp = float(by_l[tgt_l]["mlp_dla"]) if tgt_l in by_l else 0.0
        fin_dla = float(by_l[final_gqa]["attn_dla"]) if (final_gqa is not None and final_gqa in by_l) else 0.0
        return {
            "deltanet_prior_carry_dla": dn_prior,
            "deltanet_key_erase_dla": dn_erase,
            "deltanet_carry_dla": dn_carry,
            "deltanet_fresh_write_dla": dn_fresh,
            "penult_gqa_dla": pen_dla,
            "target_mlp_dla": tgt_mlp,
            "final_gqa_dla": fin_dla,
            "logit_margin": float(ana.get("logit_margin", 0.0)),
        }

    r8a_base = scope.analyze_trajectory(
        r8a_repeated_wire,
        pos_tok_id=write_tid,
        neg_tok_id=read_tid,
        target_layer=tgt_l,
        skip_coat_hooks=True,
    )
    r3c_base = scope.analyze_trajectory(
        r3c_error_wire,
        pos_tok_id=read_tid,
        neg_tok_id=abstain_tid,
        target_layer=tgt_l,
        skip_coat_hooks=True,
    )

    with CartridgeBankMounter(model, cartridge_dict) as mounter:
        banks_map = (cartridge_dict or {}).get("banks", {})
        mounter.mount(resolve_fallback_bank_key("OrientTrunk", banks_map))
        r8a_cart = scope.analyze_trajectory(
            r8a_repeated_wire,
            pos_tok_id=write_tid,
            neg_tok_id=read_tid,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )
        r3c_cart = scope.analyze_trajectory(
            r3c_error_wire,
            pos_tok_id=read_tid,
            neg_tok_id=abstain_tid,
            target_layer=tgt_l,
            skip_coat_hooks=True,
        )

    fig7_path = out_dir / "fig7_deltanet_householder_erasure_vs_gqa_echo.png"
    render_deltanet_householder_erasure_vs_gqa_card(
        fig7_path,
        r3c_analysis=r3c_cart,
        r8a_analysis=r8a_cart,
        r3c_label="[SYNTHETIC FIXED-WIRE PROBE] R3c Post-SQL-Error (Repair vs Repeat)",
        r8a_label="[SYNTHETIC FIXED-WIRE PROBE] R8a RepeatedTurn Post-SELECT (WRITE vs READ)",
    )

    return {
        "probe_kind": "SYNTHETIC_FIXED_WIRE_PROBE",
        "target_layer": tgt_l,
        "penult_gqa_layer": penult_gqa,
        "final_gqa_layer": final_gqa,
        "figure": str(fig7_path),
        "traces": {
            "R8a Base (WRITE-READ)": _summarize_seam(r8a_base),
            "R8a Cartridge (WRITE-READ)": _summarize_seam(r8a_cart),
            "R3c Base (READ-ABSTAIN)": _summarize_seam(r3c_base),
            "R3c Cartridge (READ-ABSTAIN)": _summarize_seam(r3c_cart),
        },
        "r8a_sql_span_attribution": r8a_cart.get("sql_span_attribution"),
        "r3c_sql_span_attribution": r3c_cart.get("sql_span_attribution"),
    }


def cmd_compile_and_xray(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, tensors = load_capture_bundle(args.captures)
    layer = int(meta["obligations"][0]["layer"])
    X_all = tensors[f"activations.{layer}"]
    traj_ids = segment_capture_trajectories(meta, X_all.shape[0])
    n_trajs = max(traj_ids) + 1
    fit_split = {t for t in range(n_trajs) if t % 2 == 0}
    guard_split = {t for t in range(n_trajs) if t % 2 == 1}
    print(f"[mech-interp] Segmented {X_all.shape[0]} rows into {n_trajs} trajectories (fit={len(fit_split)}, guard={len(guard_split)})")

    model, tokenizer, _ = load_qwen_for_mech_interp(args.model, device="cuda" if torch.cuda.is_available() else "cpu")

    plan_path_opt = args.circuit_plan or None
    if plan_path_opt:
        meta["lowered_circuit_plan"] = json.loads(Path(plan_path_opt).read_text(encoding="utf-8"))

    # 1. Cross-validated comparison: Conic vs Single-Cone Fisher vs v3 (Sub-Cone + Paired-Stems + L15->L22 Coaxial)
    conic_dict = json.loads(Path(args.conic_cartridge).read_text(encoding="utf-8"))
    conic_guard = evaluate_existing_cartridge_on_split(
        conic_dict, meta, X_all, traj_ids, guard_split, tensors=tensors, model=model
    )

    fisher_k1_cv = compile_fisher_cartridge_from_captures(
        args.captures,
        circuit_plan_path=plan_path_opt,
        prefer_fresh_rust_plan=plan_path_opt is None,
        preloaded_bundle=(meta, tensors),
        enable_coaxial_l15_bridge=False,
        enable_subcone_splitting=False,
        include_mode_plan=args.include_mode_plan,
        pair_weight=0.0,
        fit_trajs=fit_split,
        guard_trajs=guard_split,
    )
    fisher_v3_cv = compile_fisher_cartridge_from_captures(
        args.captures,
        circuit_plan_path=plan_path_opt,
        prefer_fresh_rust_plan=plan_path_opt is None,
        preloaded_bundle=(meta, tensors),
        model=None if args.fast_cv else model,
        tokenizer=None if args.fast_cv else tokenizer,
        router_only=args.fast_cv,
        enable_subcone_splitting=True,
        include_mode_plan=args.include_mode_plan,
        pair_weight=args.pair_weight,
        orient_beta=args.orient_beta,
        payload_beta=args.payload_beta,
        fit_trajs=fit_split,
        guard_trajs=guard_split,
        train_domain_indices=[0, 2, 4, 6],
    )

    cv_label = ("Router-only Fisher CV (no auxiliary bridge)" if args.fast_cv else
                "Fisher CV with auxiliary bridge" if fisher_v3_cv["bridge_fitted"] else
                "Fisher CV (auxiliary bridge unavailable)")
    print(f"[mech-interp] {cv_label}")
    fig1 = render_fisher_vs_conic_diagnostics_figure(
        conic_guard,
        fisher_k1_cv["diagnostics"],
        fisher_v3_cv["diagnostics"],
        out_dir / "fig1_fisher_vs_conic_guard_margins.png",
        cv_label=cv_label,
    )
    print(f"[mech-interp] Wrote {fig1}")

    # 2. Full-data wsp_lab v3 (Sub-Cone + 8 CalibrationTrain Paired Stems + L15->L22 Coaxial) cartridge!
    full_fisher_path = Path(args.out_cartridge)
    full_res = compile_fisher_cartridge_from_captures(
        args.captures,
        out_cartridge_path=full_fisher_path,
        circuit_plan_path=plan_path_opt,
        prefer_fresh_rust_plan=plan_path_opt is None,
        preloaded_bundle=(meta, tensors),
        model=model,
        tokenizer=tokenizer,
        enable_coaxial_l15_bridge=True,
        enable_subcone_splitting=True,
        include_mode_plan=args.include_mode_plan,
        pair_weight=args.pair_weight,
        orient_beta=args.orient_beta,
        payload_beta=args.payload_beta,
    )
    print(
        f"[mech-interp] Compiled wsp_lab v3 cartridge -> {full_fisher_path} "
        f"(orient_slots_used={full_res['orient_slots_used']}, stage_pairs={full_res['n_stage_pairs_whitened']}, "
        f"l15_bridge={full_res['coaxial_l15_metrics']}, banks={sorted(full_res['manifest']['banks'].keys())})"
    )

    summary = {
        "n_trajectories": n_trajs,
        "orient_slots_used": full_res["orient_slots_used"],
        "n_stage_pairs_whitened": full_res["n_stage_pairs_whitened"],
        "coaxial_l15_metrics": full_res["coaxial_l15_metrics"],
        "guard_cv": {"label": cv_label, "router_only": args.fast_cv,
                     "bridge_fitted": fisher_v3_cv["bridge_fitted"]},
        "guard_r8a_write": {
            "conic": conic_guard.get("R8a_write_target_row"),
            "fisher_k1": fisher_k1_cv["diagnostics"].get("R8a_write_target_row"),
            "fisher_v3": fisher_v3_cv["diagnostics"].get("R8a_write_target_row"),
        },
    }
    # 3. Gate-1 Multi-Scale X-Ray Cards (`fig5`, `fig6`, `fig7` — never substitute in-sample `full_res` as CV!)
    cv_eval_manifest = fisher_v3_cv["manifest"]
    crossfire_diag = compute_ribbon_crossfire_and_tail_margins(
        cv_eval_manifest,
        meta,
        tensors,
        traj_ids,
        guard_split,
        model=model,
    )
    crossfire_diag["manifest_provenance"] = (
        "cv_fold_router_only" if args.fast_cv else "cv_fold_full"
    )
    if args.fast_cv:
        silence_diag = {
            "rows": [],
            "kv_parity_ceiling": 0.02,
            "max_compiled_interior_act": 0.0,
            "skipped_fast_cv": True,
            "manifest_provenance": "skipped_fast_cv",
            "title_tag": "[SKIPPED UNDER --fast-cv — NOT FITTED IN CV]",
        }
        in_sample_silence_diag = compute_payload_and_plan_cursor_silence(
            full_res["manifest"],
            meta,
            tensors,
            traj_ids,
            guard_split,
        )
        in_sample_silence_diag["manifest_provenance"] = "in_sample_full_fit_not_cv"
        in_sample_silence_diag["title_tag"] = "[IN-SAMPLE FULL FIT — NOT CV]"
    else:
        silence_diag = compute_payload_and_plan_cursor_silence(
            cv_eval_manifest,
            meta,
            tensors,
            traj_ids,
            guard_split,
        )
        silence_diag["manifest_provenance"] = "cv_fold_full"
        in_sample_silence_diag = None
    shadowing_diag = probe_result_and_abstain_cursor_shadowing(
        model,
        tokenizer,
        full_res["manifest"],
        target_layer=layer,
    )
    repeated_dn_gqa = run_repeated_turn_deltanet_and_gqa_xray(
        model,
        tokenizer,
        full_res["manifest"],
        out_dir,
        target_layer=layer,
    )
    fig5 = render_ribbon_crossfire_and_post_router_gqa_card(
        crossfire_diag,
        repeated_dn_gqa,
        out_dir / "fig5_ribbon_crossfire_and_post_router_gqa.png",
    )
    fig6 = render_payload_cursor_shadowing_and_silence_card(
        silence_diag,
        shadowing_diag,
        out_dir / "fig6_payload_cursor_shadowing_and_interior_silence.png",
    )
    print(f"[mech-interp] Wrote {fig5}, {fig6}, and {repeated_dn_gqa['figure']}")
    summary["ribbon_crossfire"] = crossfire_diag
    summary["payload_cursor_silence"] = silence_diag
    if in_sample_silence_diag is not None:
        summary["payload_cursor_silence_in_sample_full_fit_not_cv"] = in_sample_silence_diag
    summary["cursor_shadowing_probe"] = shadowing_diag
    summary["repeated_turn_deltanet_vs_gqa"] = repeated_dn_gqa

    if args.trace_jsonl:
        turns = reconstruct_turn_prefixes_from_trace_jsonl(args.trace_jsonl)
        write_turn_idx = next(
            (idx for idx, t in enumerate(turns) if idx >= 1 and "[MODE: WRITE]" in t.get("turn_text", "")),
            3,
        )
        reason = turns[write_turn_idx]["unavailable"] if len(turns) > write_turn_idx else "Trace ends before post-SELECT WRITE turn"
        fig2 = out_dir / "fig2_turn4_patchscopes_logit_lens_3way.png"
        if reason:
            summary["turn4_replay"] = {"status": "unavailable", "cause": reason, "turn_index": write_turn_idx}
            fig, ax = plt.subplots(figsize=(7, 2))
            ax.axis("off")
            ax.text(0.5, 0.5, f"Post-SELECT replay unavailable\n{reason}", ha="center", va="center")
            fig.savefig(fig2)
            plt.close(fig)
            print(f"[mech-interp] Post-SELECT replay unavailable: {reason}")
        else:
            history = turns[write_turn_idx]["replay_spans"]
            grids = {}
            arms = [("Base W_0", None), ("Rust Conic", conic_dict), ("Fisher", full_res["manifest"])]
            for arm, manifest in arms:
                with CartridgeBankMounter(model, manifest) as mounter:
                    grids[arm] = compute_layer_by_token_patchscope_grid(
                        model, tokenizer, history, MODE_TOKEN_IDS_QWEN35["Write"],
                        MODE_TOKEN_IDS_QWEN35["Read"], mounter,
                    )
            render_3way_patchscope_and_dla_card(grids, "WRITE", "READ", fig2)
            summary["turn4_replay"] = {"status": "recorded", "turn_index": write_turn_idx, "forward_count": len(history)}
            summary["turn4_mode_logits"] = {arm: grid["mode_logits"] for arm, grid in grids.items()}
        if len(turns) > write_turn_idx and write_turn_idx >= 1:
            summary["dormant_slots_top12"] = find_dormant_slots(model, fit_states=X_all[:512], layer_idx=layer, count=12)
            aux_l_opt = None
            for lk in full_res["manifest"]["banks"].get("OrientTrunk", {}):
                if int(lk) < layer:
                    aux_l_opt = int(lk)
                    break
            summary["atp_and_patchscopes"] = run_atp_and_deltanet_xray(
                model,
                tokenizer,
                turns[write_turn_idx - 1]["mode_fork_prefix"],
                turns[write_turn_idx]["mode_fork_prefix"],
                out_dir,
                aux_layer=aux_l_opt,
                target_layer=layer,
            )
    (out_dir / "xray_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")



def main() -> None:
    if len(sys.argv) >= 2 and sys.argv[1] == "index-runs":
        from mech_interp.frontier_db import index_eval_report_into_db

        ix = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py index-runs",
            description="Index ScenarioBranchTree eval_*.json + Roguelite tags into frontier.sqlite",
        )
        ix.add_argument("--db", required=True, help="Output SQLite path (e.g. frontier.sqlite)")
        ix.add_argument("--round", required=True, help="Round tag (e.g. r4a, r5a)")
        ix.add_argument("--bank-json", default="artifacts/nursery_bank/eval_three_act_220n.json")
        ix.add_argument(
            "--run",
            action="append",
            required=True,
            help="SCALE:EVAL_JSON[:FAILURES_JSONL] (repeatable across 08b, 2b, 4b)",
        )
        ix_args = ix.parse_args(sys.argv[2:])
        for r_spec in ix_args.run:
            parts = r_spec.split(":")
            scale_t, ev_p = parts[0], parts[1]
            fl_p = parts[2] if len(parts) >= 3 else None
            res = index_eval_report_into_db(
                ix_args.db,
                round_tag=ix_args.round,
                scale_tag=scale_t,
                eval_json_path=ev_p,
                failures_jsonl_path=fl_p,
                bank_json_path=ix_args.bank_json,
            )
            print(f"[frontier-db] Indexed {res['run_id']} ({res['rooms_indexed']} rooms) -> {res['db_path']}")
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "query-frontier":
        from mech_interp.frontier_db import query_frontier_sql

        qf = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py query-frontier",
            description="Run read-only SQL analytics over Roguelite & failure tags in frontier.sqlite",
        )
        qf.add_argument("--db", required=True)
        qf.add_argument("--sql", required=True)
        qf_args = qf.parse_args(sys.argv[2:])
        rows = query_frontier_sql(qf_args.db, qf_args.sql)
        print(json.dumps(rows, indent=2, ensure_ascii=False))
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "visit48-xray":
        from inkling_lab.bundle_io import (
            GENERATION_MANIFEST_FILENAME,
            VerifiedBundleGeneration,
            resolve_and_verify_bundle_generation,
        )
        from mech_interp.inkling_xray import (
            load_visit48_sidecar,
            render_card5_gate1_diode_router_wake,
            render_visit48_four_card_suite,
        )
        from mech_interp.inkling_xray.gate1_card import InsufficientGate1LabelsError

        vx = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py visit48-xray",
            description="Render the 4-card (48 Visits x Token) Inkling2Loop .png X-ray suite (+ optional Card 5 Gate-1 audit) from a sidecar or D1 bundle",
        )
        vx.add_argument("--sidecar", required=True, help="Path to portia-inkling-visit48-v1 .safetensors sidecar or D1 bundle dir")
        vx.add_argument("--bundle-dir", default="", help="Optional D1 bundle directory for Card 5 Gate-1 audit (pinned once across Cards 1-5)")
        vx.add_argument("--sibling-fail-sidecar", default="", help="Optional sibling FAIL sidecar or D1 bundle dir for MoE Jaccard / divergence comparison")
        vx.add_argument("--skeleton", default="", help="Optional inkling_skeleton.safetensors path for exact norm + 30*tanh(z/30) Coda-Lens & MessageGate")
        vx.add_argument("--episode-id", default="", help="Optional episode/task ID filter when --sidecar points to a D1 bundle")
        vx.add_argument("--turn-id", type=int, default=None, help="Optional turn index filter when --sidecar points to a D1 bundle")
        vx.add_argument("--anchor-ids", default="", help="Optional comma-separated anchor IDs when --sidecar points to a D1 bundle")
        vx.add_argument("--include-gate1", action="store_true", help="Also render card5_gate1_diode_router_wake.png")
        vx.add_argument("--cartridge", default="", help="Optional WireSiteCartridgeManifestJson path for Card 5 Gate-1 audit")
        vx.add_argument("--out-dir", required=True, help="Output directory for the .png X-ray cards")
        vx_args = vx.parse_args(sys.argv[2:])
        parsed_aids = (
            [int(x.strip()) for x in vx_args.anchor_ids.split(",") if x.strip()]
            if vx_args.anchor_ids
            else None
        )
        sk_arg = Path(vx_args.skeleton) if vx_args.skeleton else None
        ep_arg = vx_args.episode_id or None

        sc_path = Path(vx_args.sidecar)

        def _detect_d1_root(cand: Path) -> Path | None:
            if cand.is_dir() and (
                (cand / "current").is_symlink()
                or (cand / "anchors.parquet").is_file()
                or (cand / GENERATION_MANIFEST_FILENAME).is_file()
            ):
                return cand
            if cand.is_file() and cand.name in ("anchors.parquet", "states.safetensors"):
                parent = cand.parent
                if (
                    (parent / "current").is_symlink()
                    or (parent / "anchors.parquet").is_file()
                    or (parent / GENERATION_MANIFEST_FILENAME).is_file()
                ):
                    return parent
            return None

        sc_d1_root = _detect_d1_root(sc_path)
        standalone_turn_sidecar = sc_d1_root is None
        pinned_sidecar_gen: VerifiedBundleGeneration | None = (
            resolve_and_verify_bundle_generation(sc_d1_root)
            if sc_d1_root is not None
            else None
        )
        if vx_args.bundle_dir.strip():
            explicit_bdir = Path(vx_args.bundle_dir.strip())
            if (
                pinned_sidecar_gen is not None
                and explicit_bdir.resolve() in (
                    pinned_sidecar_gen.logical_bundle_dir.resolve(),
                    pinned_sidecar_gen.pinned_dir.resolve(),
                )
            ):
                pinned_gate1_gen: VerifiedBundleGeneration | None = pinned_sidecar_gen
            else:
                pinned_gate1_gen = resolve_and_verify_bundle_generation(explicit_bdir)
        else:
            pinned_gate1_gen = pinned_sidecar_gen

        bundle = load_visit48_sidecar(
            pinned_sidecar_gen if pinned_sidecar_gen is not None else sc_path,
            anchor_ids=parsed_aids,
            episode_id=ep_arg,
            turn_id=vx_args.turn_id,
            skeleton_path=sk_arg,
        )
        sib = (
            load_visit48_sidecar(Path(vx_args.sibling_fail_sidecar), skeleton_path=sk_arg)
            if vx_args.sibling_fail_sidecar
            else None
        )
        out_p = Path(vx_args.out_dir)
        plates = render_visit48_four_card_suite(
            bundle,
            out_p,
            sibling_fail_bundle=sib,
            skeleton_path=sk_arg,
        )
        card_list = [
            str(plates.card1_patchscopes_dla_png),
            str(plates.card2_loop_drift_gate_png),
            str(plates.card3_moe_jaccard_atp_png),
            str(plates.card4_block_attnres_sink_png),
        ]
        gate1_metrics: dict[str, Any] | None = None
        if vx_args.include_gate1 or vx_args.cartridge:
            if pinned_gate1_gen is None and standalone_turn_sidecar and not vx_args.include_gate1:
                gate1_metrics = {
                    "skipped": True,
                    "status": "skipped_no_d1_bundle",
                    "reason": "standalone turn sidecar rendered without --bundle-dir D1 contrast bundle",
                }
            else:
                try:
                    gate1_metrics = render_card5_gate1_diode_router_wake(
                        out_p / "card5_gate1_diode_router_wake.png",
                        bundle_dir=pinned_gate1_gen,
                        skeleton_path=sk_arg,
                        cartridge_manifest=vx_args.cartridge or None,
                    )
                    card_list.append(str(gate1_metrics["figure"]))
                except InsufficientGate1LabelsError as exc:
                    if standalone_turn_sidecar or not vx_args.include_gate1:
                        gate1_metrics = {
                            "skipped": True,
                            "status": "skipped_insufficient_d1_labels",
                            "reason": str(exc),
                            "pinned_bundle_dir": (
                                str(pinned_gate1_gen.pinned_dir)
                                if pinned_gate1_gen is not None
                                else None
                            ),
                        }
                    else:
                        raise
        print(
            json.dumps(
                {
                    "schema_version": bundle.schema_version,
                    "coda_lens_mode": bundle.coda_lens_mode,
                    "model_id": bundle.model_id,
                    "num_tokens": len(bundle.token_ids),
                    "num_visit_steps": len(bundle.visit_steps),
                    "first_unforced_locus": bundle.first_unforced_locus,
                    "mid_knew_late_overwrote_count": int(
                        bundle.metadata.get("mid_knew_late_overwrote_count", "0")
                    ),
                    "cards": card_list,
                    "gate1": gate1_metrics,
                },
                indent=2,
            )
        )
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "flight-ekg":
        from mech_interp.inkling_xray import render_episode_flight_ekg

        fe = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py flight-ekg",
            description="Render the 5-panel Episode-Horizon Activation EKG (flight_ekg.png) from a live D1 bundle",
        )
        fe.add_argument("--bundle-dir", required=True, help="Path to D1 bundle directory or Flight run_dir")
        fe.add_argument("--out-png", default="", help="Output .png path (defaults to <run_dir>/flight_ekg.png)")
        fe.add_argument("--turns-jsonl", default="", help="Optional turns_stream.jsonl path for actor posture bands")
        fe.add_argument("--skeleton", default="", help="Optional inkling_skeleton.safetensors path")
        fe.add_argument("--episode-id", default="", help="Optional episode/task ID filter")
        fe_args = fe.parse_args(sys.argv[2:])
        png_path = render_episode_flight_ekg(
            Path(fe_args.bundle_dir),
            out_png=Path(fe_args.out_png) if fe_args.out_png else None,
            skeleton_path=Path(fe_args.skeleton) if fe_args.skeleton else None,
            episode_id=fe_args.episode_id or None,
            turns_jsonl_path=Path(fe_args.turns_jsonl) if fe_args.turns_jsonl else None,
        )
        print(json.dumps({"flight_ekg_png": str(png_path)}, indent=2))
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "gate1-card":
        from mech_interp.inkling_xray import render_card5_gate1_diode_router_wake

        g1 = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py gate1-card",
            description="Render Card 5 (card5_gate1_diode_router_wake.png) Gate-1 stop-the-line cartridge audit",
        )
        g1.add_argument("--out-png", required=True, help="Output .png path")
        g1.add_argument("--bundle-dir", default="", help="Optional D1 bundle dir for X_bg / X_sib_fail / X_sib_pass")
        g1.add_argument("--skeleton", default="", help="Optional inkling_skeleton.safetensors path")
        g1.add_argument("--cartridge", default="", help="Optional WireSiteCartridgeManifestJson path")
        g1_args = g1.parse_args(sys.argv[2:])
        res = render_card5_gate1_diode_router_wake(
            Path(g1_args.out_png),
            bundle_dir=Path(g1_args.bundle_dir) if g1_args.bundle_dir else None,
            skeleton_path=Path(g1_args.skeleton) if g1_args.skeleton else None,
            cartridge_manifest=Path(g1_args.cartridge) if g1_args.cartridge else None,
        )
        print(json.dumps(res, indent=2))
        return

    if len(sys.argv) >= 2 and sys.argv[1] == "branch-xray":
        from mech_interp.branch_tree_xray import run_branch_xray_cli

        bx = argparse.ArgumentParser(
            prog="portia_mech_interp_workbench.py branch-xray",
            description="Spot-check ScenarioBranchTree context windows and render ΔPrefix=0 adjacent-sibling .png X-rays",
        )
        bx.add_argument("--eval-json", default="", help="Path to portia-lab nursery --out-json eval_*.json")
        bx.add_argument("--db", default="", help="Optional frontier.sqlite path for SQL-predicate X-ray selection")
        bx.add_argument("--where", default="", help="SQL WHERE filter over room_runs r (e.g. \"r.scale_tag='2b' AND r.tags_csv LIKE '%%warm_abstain_echo%%'\")")
        bx.add_argument("--model", default="", help="Checkpoint ID (defaults to report['model_id'])")
        bx.add_argument("--cartridge", default="", help="Cartridge JSON path (defaults to report['cartridge_path'])")
        bx.add_argument("--out-dir", required=True, help="Output directory for .png X-rays & spotcheck JSON")
        bx.add_argument(
            "--lenses",
            default="overview",
            help="Comma-separated .png lenses or 'all': overview,neuron_atp,head_heatmap,deltanet_erasure,payload_divergence",
        )
        bx.add_argument("--top-k", type=int, default=4, help="Number of Pass-vs-Fail pairs to render")
        bx.add_argument("--episode", type=int, default=None, help="Explicit episode_index override")
        bx.add_argument("--pass-node", type=int, default=None, help="Explicit passing sibling node_id")
        bx.add_argument("--fail-node", type=int, default=None, help="Explicit failing sibling node_id")
        bx.add_argument("--turn-idx", type=int, default=None, help="Explicit turn index override on fail_node (e.g. 0 for Turn-0 Probe vs Read)")
        bx.add_argument("--pos-mode", default="", help="Explicit target Mode override (Probe|Read|Write|Ask|Result|Abstain)")
        bx.add_argument("--neg-mode", default="", help="Explicit competitor Mode override")
        bx.add_argument(
            "--atlas-pt",
            default="",
            help="Optional Plato's Key Dark-Space Atlas bundle (.pt/.safetensors) attaching dark_atlas_profile per failure",
        )
        bx.add_argument("--spot-check-only", action="store_true", help="Run fast CPU context-window & lineage audit only")
        parsed_bx = bx.parse_args(sys.argv[2:])
        if not parsed_bx.eval_json and not (parsed_bx.db and parsed_bx.where):
            bx.error("Supply either --eval-json OR (--db <frontier.sqlite> --where <SQL predicate>)")
        run_branch_xray_cli(parsed_bx)
        return

    argv = sys.argv[2:] if (len(sys.argv) >= 2 and sys.argv[1] == "compile") else sys.argv[1:]
    p = argparse.ArgumentParser(description="Portia weight-space-lab Mech-Interp & Fisher Compiler Workbench")
    p.add_argument("--captures", required=True, help="Path to captures_*.json")
    p.add_argument("--circuit-plan", default="", help="Optional Rust LoweredSqlCircuitPlan JSON path (decoupled from portia-cli binary)")
    p.add_argument("--conic-cartridge", required=True, help="Existing Rust Clarabel cartridge JSON for comparison")
    p.add_argument("--out-cartridge", required=True, help="Output path for Python Fisher+G_pair cartridge JSON")
    p.add_argument("--trace-jsonl", default="", help="Optional portia-cli --trace-jsonl file for live GPU X-rays")
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    p.add_argument("--out-dir", required=True, help="Directory for .png visualizations & xray_summary.json")
    p.add_argument("--pair-weight", type=float, default=350.0)
    p.add_argument("--orient-beta", type=float, default=None)
    p.add_argument("--payload-beta", type=float, default=None)
    p.add_argument("--include-mode-plan", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fast-cv", action="store_true", help="Run router-only guard CV without the L15-to-L22 (auxiliary-to-target) bridge. The full-data compilation still includes the bridge.")
    args = p.parse_args(argv)
    cmd_compile_and_xray(args)


if __name__ == "__main__":
    main()
