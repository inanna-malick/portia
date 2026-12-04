"""Reconstruct turn prefixes and compare three-way Patchscopes and DLA."""
from __future__ import annotations

from .. import workbench as _pkg

from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

import torch

from mech_interp import CartridgeBankMounter
from portia_schemas.nursery_report import SETTLED_TURN_OPEN_MODE_FRAMING
from portia_schemas.sql_modes import MODE_WIRE, resolve_mode_token_ids


class RecordedForward(NamedTuple):
    requested_bank: str
    resolved_bank: str
    token_ids: List[int]


def _recorded_forward(span, bank_field):
    if not isinstance(span, dict) or not isinstance(span.get("text"), str):
        raise ValueError("Missing recorded consumer span text")
    ids = span.get("token_ids")
    collapsed = "AssistantCollapsedSpan" in span.get("kind", {})
    if (not isinstance(ids, list) or any(type(t) is not int or not 0 <= t < 2**32 for t in ids)
            or (not ids and (not collapsed or span["text"]))):
        raise ValueError("Missing or invalid recorded token IDs")
    pen = span.get("pen")
    if pen not in ("HarnessPen", "RouterPen", "PayloadPen"):
        raise ValueError("Missing or invalid recorded pen")
    if not collapsed and pen != "HarnessPen" and span.get("phase") != "ThinkingBody" and len(ids) != 1:
        raise ValueError("Generated span does not identify one consumed token")
    try:
        resolved = _pkg.canonical_manifest_bank(span.get(bank_field))
    except ValueError as error:
        raise ValueError("Missing or invalid recorded resolved consumer bank") from error
    try:
        requested = _pkg.canonical_manifest_bank(span.get("requested_bank"))
    except ValueError as error:
        raise ValueError("Missing or invalid recorded requested consumer bank") from error
    if resolved not in ("Base", requested):
        raise ValueError("Recorded requested and resolved consumer banks disagree")
    return RecordedForward(requested, resolved, ids)


def _recorded_mode_cursor(event, spans):
    if not isinstance(spans, list) or any(
        not isinstance(s, dict) or type(s.get("step_index")) is not int or s["step_index"] != i
        or not isinstance(s.get("text"), str) for i, s in enumerate(spans)
    ):
        raise ValueError("Non-contiguous or malformed recorded assistant spans")
    session = event.get("session_event")
    mode = session.get("mode") if isinstance(session, dict) else None
    if not isinstance(mode, str) or mode not in MODE_WIRE:
        raise ValueError("Missing or invalid recorded SQL mode decision")
    phases = [s.get("phase") for s in spans]
    try:
        cursor = phases.index("ModeLabel")
    except ValueError as error:
        raise ValueError("Missing recorded ModeLabel cursor") from error
    if (cursor < 3 or phases[0] != "TurnOpenPrefill" or phases[cursor - 1] != "PostThinkingPrefill"
            or any(phase != "ThinkingBody" for phase in phases[1:cursor - 1])
            or spans[0].get("pen") != "HarnessPen" or spans[cursor - 1].get("pen") != "HarnessPen"):
        raise ValueError("Missing or inconsistent physical pre-label cursor")

    after = cursor
    while after < len(phases) and phases[after] == "ModeLabel":
        span = spans[after]
        _recorded_forward(span, "consumer_bank")
        if span["pen"] != "RouterPen" or span.get("producer_bank") != spans[after - 1].get("consumer_bank"):
            raise ValueError("Invalid recorded mode-decision pen or producer bank")
        after += 1
    label, bracket, tail = "".join(s["text"] for s in spans[cursor:after]).partition("]")
    if "ModeLabel" in phases[after:] or not bracket or "]" in tail or label not in (MODE_WIRE[mode], " " + MODE_WIRE[mode]):
        raise ValueError("Recorded mode decision disagrees with ModeLabel spans")
    return mode, cursor


def _recorded_settled_turn(event, mode, active_tail):
    settled = event.get("settled_spans")
    if not isinstance(settled, list) or len(settled) != 5:
        raise ValueError("Missing five recorded settled assistant spans")
    banks = ("Base", "OrientTrunk", f"ModePlan:{mode}", f"ModePayload:{mode}", "Base")
    pens = ("HarnessPen", "RouterPen", "PayloadPen", "PayloadPen", "HarnessPen")
    for i, (span, bank, pen) in enumerate(zip(settled, banks, pens, strict=True)):
        if (not isinstance(span, dict) or span.get("kind") != {
            "AssistantCollapsedSpan": {"turn_index": event["turn_index"], "collapsed_index": i},
        } or span.get("requested_bank") != bank or span.get("pen") != pen):
            raise ValueError("Invalid recorded settled assistant schedule")
    if (settled[0].get("text") != SETTLED_TURN_OPEN_MODE_FRAMING or not settled[0].get("token_ids")
            or active_tail[-1].get("phase") != "TurnComplete"):
        raise ValueError("Missing settled opener or completed assistant span history")
    # Comparing the flattened physical tokens also checks the healed boundary without manufacturing a BPE split.
    def token_banks(spans, bank_field):
        return [(f.requested_bank, f.resolved_bank, tid)
                for span in spans for f in (_recorded_forward(span, bank_field),) for tid in f.token_ids]

    if (token_banks(settled[1:], "resolved_bank") != token_banks(active_tail, "consumer_bank")
            or "".join(s["text"] for s in settled[1:]) != "".join(s["text"] for s in active_tail)):
        raise ValueError("Recorded settled assistant tail differs from acknowledged active tokens")
    return settled


def reconstruct_turn_prefixes_from_trace_jsonl(trace_jsonl_path: str | Path) -> List[Dict[str, Any]]:
    """Replay only first-task cursor histories whose Rust trace includes the decision and exact forwards."""
    lines = [
        _pkg.json.loads(line)
        for line in Path(trace_jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    start = next((i for i, ev in enumerate(lines) if ev.get("event") == "task_start"), None)
    if start is None:
        return []
    turns = []
    history = []
    wire = []
    history_error = None if lines[start].get("reset_model_session") is True else "Initial KV history is unknown"
    saw_prompt = False

    def append(span, bank_field):
        forward = _recorded_forward(span, bank_field)
        if forward.token_ids:
            history.append(forward)
        wire.append(span["text"])

    for ev in lines[start + 1:]:
        event = ev.get("event")
        if event in {"task_end", "task_start"}:
            break
        if event == "user_prompt_prefilled" and not history_error:
            try:
                prompt_spans = ev.get("spans")
                if saw_prompt or turns or not isinstance(prompt_spans, list) or not prompt_spans:
                    raise ValueError("Missing or out-of-order user prompt prefill")
                for i, span in enumerate(prompt_spans):
                    append(span, "resolved_bank")
                    kind = span.get("kind")
                    if (not isinstance(kind, dict) or span["pen"] != "HarnessPen"
                            or span.get("producer_bank") is not None
                            or ("EnvironmentSocket" in kind and (i != 0 or history[-1][:2] != ("Base", "Base")))):
                        raise ValueError("Invalid recorded user prompt or cold Base socket")
                saw_prompt = True
            except ValueError as error:
                history_error = str(error)
        if event != "turn":
            continue
        turn_index = ev.get("turn_index")
        if type(turn_index) is not int or turn_index != len(turns):
            history_error = history_error or "Non-contiguous recorded turns"
        if not saw_prompt:
            history_error = history_error or "Missing user prompt prefill token IDs and consumer banks"
        spans = ev.get("spans")
        mode, cursor, decision_error = None, None, None
        try:
            mode, cursor = _recorded_mode_cursor(ev, spans)
        except ValueError as error:
            decision_error = str(error)
        unavailable = history_error or decision_error
        fork = None
        if not unavailable:
            try:
                fork = [_recorded_forward(span, "consumer_bank") for span in spans[:cursor]]
            except ValueError as error:
                unavailable = str(error)
        turns.append({
            "turn_index": turn_index,
            "mode": mode,
            "decision_error": decision_error,
            "mode_fork_prefix": None if unavailable else "".join([*wire, *(s["text"] for s in spans[:cursor])]),
            "replay_spans": None if unavailable else history + fork,
            "unavailable": unavailable,
        })
        if unavailable:
            history_error = unavailable
            continue
        try:
            for span in _recorded_settled_turn(ev, mode, spans[cursor:]):
                append(span, "resolved_bank")
            if ev.get("observation_span") is not None:
                append(ev["observation_span"], "resolved_bank")
            elif ev.get("observation_wire") or "observation_span" not in ev:
                raise ValueError("Missing tool observation token IDs and consumer bank")
        except ValueError as error:
            history_error = str(error)
    return turns


def select_recorded_write_turn(turns):
    """Find the first measured Write. An unknown earlier decision cannot be skipped."""
    for turn in turns:
        if turn["decision_error"]:
            return turn, turn["decision_error"]
        if turn["mode"] == "Write":
            return turn, turn["unavailable"]
    return None, "Trace contains no recorded Write decision"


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
    layers = _pkg._get_layers(model)
    w_u, final_norm_w = _pkg._get_unembedding_and_final_norm(model)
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
            states[li] = (_pkg.torch.cat([states[li], chunk]) if li in states else chunk)[-tail_tokens:].clone()
        return hook

    def capture_final(box, li):
        def hook(_mod, args):
            box[li] = args[0][0, -1:].detach().float().clone()
        return hook

    past = None
    active = None
    _clear_rope_deltas(model)
    with _pkg.ExitStack() as cleanup:
        cleanup.callback(_clear_rope_deltas, model)
        for li, blk in enumerate(layers):
            cleanup.callback(blk.input_layernorm.register_forward_pre_hook(capture_final(pre_in_box, li)).remove)
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(capture_final(pre_mlp_box, li)).remove)
            cleanup.callback(blk.register_forward_hook(capture_tail(li)).remove)
        banks = (mounter.cartridge or {}).get("banks", {})
        for requested, _, token_ids in spans:
            bank = _pkg.resolve_fallback_bank_key(requested, banks)
            if bank != active:
                mounter.mount(bank)
                active = bank
            out = model(input_ids=_pkg.torch.tensor([token_ids], device=device), cache=past,
                        use_cache=True, logits_to_keep=1)
            past = out.cache
        out_logits = out.logits[0, -1].detach().float()
    ids_tail = [tid for span in spans for tid in span.token_ids][-tail_tokens:]
    tok_labels = [repr(tokenizer.decode([tid]))[1:-1] for tid in ids_tail]
    layer_out_states = sorted(states.items())
    n_layers = len(layer_out_states)
    n_tail = len(ids_tail)
    diff_grid = _pkg.np.zeros((n_layers, n_tail), dtype=_pkg.np.float32)
    top1_grid: List[List[str]] = []

    for l_idx, h_seq in layer_out_states:
        h_tail = h_seq  # [n_tail, d]
        rms = _pkg.torch.sqrt(h_tail.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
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
    final_rms = float(_pkg.torch.sqrt(h_final_last.pow(2).mean() + 1e-6).item())
    u_dla = ((w_u[pos_tok_id] - w_u[neg_tok_id]) * final_norm_w) / final_rms

    attn_dla = [float(_pkg.torch.dot(d_a, u_dla).item()) for d_a in attn_deltas]
    mlp_dla = [float(_pkg.torch.dot(d_m, u_dla).item()) for d_m in mlp_deltas]

    mode_logits = {
        m: float(out_logits[tid].item()) for m, tid in resolve_mode_token_ids(tokenizer, out_logits.shape[-1], require_all=True).items()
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
    fig, axes = _pkg.plt.subplots(2, len(arms), figsize=(6.4 * len(arms), 11.5), dpi=150,
                             gridspec_kw={"height_ratios": [2.2, 1.0]}, constrained_layout=True)
    if len(arms) == 1:
        axes = _pkg.np.array([[axes[0]], [axes[1]]])

    for col_i, arm_name in enumerate(arms):
        g = grids[arm_name]
        ax_hm = axes[0, col_i]
        annot_arr = _pkg.np.array(g["top1_grid"], dtype=object)
        _pkg.sns.heatmap(
            g["diff_grid"],
            ax=ax_hm,
            cmap="RdBu_r",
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
        layers_x = _pkg.np.arange(len(g["attn_dla"]))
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
    _pkg.plt.close(fig)
    return out_png


def _resolve_base_intermediate_size(model: torch.nn.Module, fallback_cols: int) -> int:
    """Resolve base MLP intermediate width across CausalLM and VLM-wrapped Qwen3.5 configs."""
    lm = _pkg._unwrap_language_model(model)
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
