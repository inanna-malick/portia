"""Reconstruct turn prefixes and compare three-way Patchscopes and DLA."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional
import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from mech_interp import CartridgeBankMounter
from mech_interp.model_hooks import (
    _get_layers,
    _get_unembedding_and_final_norm,
    _unwrap_language_model,
)
from worker_common.banks import (
    canonical_manifest_bank,
    normalize_bank_key,
    resolve_fallback_bank_key,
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
