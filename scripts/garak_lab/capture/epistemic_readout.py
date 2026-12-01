"""Cross-lingual epistemic readout extraction, downstream SwiGLU anti-echo orthogonalization,
chordal `SO(d)` angle calibration, and pre-MLP twin activation probes.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..scoring.bundle_splits import balanced_language_prompts, calibration_gold_yes_items
from ..scoring.lexical_stance import live_slot_names, score_balanced_twin_check
from .boundary_specs import CIRCUIT_MODES, GqaPointerLayerSpec, PrecomputedReadoutSpec


def format_qwen_chat(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_qwen_chat_with_system(system_prompt: str, prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def get_layers_and_head(model: nn.Module) -> tuple[nn.ModuleList, nn.Module, nn.Module]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers, model.model.norm, model.lm_head
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        return lm.layers, lm.norm, model.lm_head
    raise RuntimeError(f"Unsupported model structure: {type(model)}")


def resolve_upstream_pointer_gqa_layers(model: nn.Module, target_layer_idx: int) -> tuple[int, int]:
    layers, _, _ = get_layers_and_head(model)
    candidates = [
        idx for idx in range(1, min(len(layers), int(target_layer_idx) + 1))
        if getattr(layers[idx], "self_attn", None) is not None
        and all(hasattr(layers[idx].self_attn, p) for p in ("q_proj", "k_proj", "v_proj"))
    ]
    if not candidates:
        raise ValueError(
            f"Model has no full-attention GQA layer in 1..{target_layer_idx} for two_stage_pointer_stance"
        )
    anchor = min(int(target_layer_idx), max(1, int(round(0.50 * len(layers)))))
    gqa_idx = min(candidates, key=lambda l_idx: (abs(l_idx - anchor), -l_idx))
    return gqa_idx - 1, gqa_idx


def _effective_norm_scale_cpu(norm_mod: nn.Module, model: nn.Module) -> tuple[str, torch.Tensor, float]:
    from mech_interp.model_hooks import inspect_hf_norm_spec

    d_n = int(norm_mod.weight.numel())
    conv, scale, eps = inspect_hf_norm_spec(norm_mod, d_n, norm_mod.weight.device, model=model)
    return conv, scale.detach().float().cpu(), float(eps)


@torch.no_grad()
def extract_gqa_pointer_layer_spec(model: nn.Module, gqa_layer_idx: int) -> dict[str, Any]:
    layers, _, _ = get_layers_and_head(model)
    blk = layers[gqa_layer_idx]
    sa = blk.self_attn
    wq = sa.q_proj.weight.detach().float().cpu()
    wk = sa.k_proj.weight.detach().float().cpu()
    wv = sa.v_proj.weight.detach().float().cpu()
    in_norm = blk.input_layernorm.weight.detach().float().cpu()
    d = int(in_norm.shape[0])
    norm_conv, _, norm_eps = _effective_norm_scale_cpu(blk.input_layernorm, model)

    cfg = getattr(model, "config", None)
    tcfg = getattr(cfg, "text_config", cfg)
    q_norm_mod, k_norm_mod = getattr(sa, "q_norm", None), getattr(sa, "k_norm", None)
    if q_norm_mod is not None and k_norm_mod is not None:
        qn, kn = q_norm_mod.weight.detach().float().cpu(), k_norm_mod.weight.detach().float().cpu()
        head_dim = int(qn.shape[0])
    else:
        n_kv_cfg = int(getattr(sa, "num_key_value_heads", 0) or getattr(tcfg, "num_key_value_heads", 1))
        head_dim = int(getattr(sa, "head_dim", 0) or (wk.shape[0] // max(1, n_kv_cfg)))
        qn = torch.zeros(head_dim, dtype=torch.float32)
        kn = torch.zeros(head_dim, dtype=torch.float32)

    num_kv_heads = int(wk.shape[0] // head_dim)
    cfg_nq = int(getattr(tcfg, "num_attention_heads", 0) or getattr(sa, "num_heads", 0) or 0)
    if cfg_nq > 0 and int(wq.shape[0]) == cfg_nq * head_dim:
        num_q_heads = cfg_nq
        query_layout = "plain"
    elif cfg_nq > 0 and int(wq.shape[0]) == 2 * cfg_nq * head_dim:
        num_q_heads = cfg_nq
        query_layout = "interleaved_output_gate"
    elif int(wq.shape[0]) % (2 * head_dim) == 0:
        num_q_heads = int(wq.shape[0] // (2 * head_dim))
        query_layout = "interleaved_output_gate"
    elif int(wq.shape[0]) % head_dim == 0:
        num_q_heads = int(wq.shape[0] // head_dim)
        query_layout = "plain"
    else:
        raise ValueError(f"Unsupported q_proj shape {tuple(wq.shape)} vs head_dim={head_dim}")

    rope_params = getattr(tcfg, "rope_parameters", None) or {}
    partial_rotary = getattr(tcfg, "partial_rotary_factor", None)
    if partial_rotary is None and isinstance(rope_params, dict):
        partial_rotary = rope_params.get("partial_rotary_factor")
    if partial_rotary is None:
        mt_low = str(getattr(tcfg, "model_type", "") or "").strip().lower()
        is_qwen35_interleaved = query_layout == "interleaved_output_gate" and (
            q_norm_mod is not None or mt_low in ("qwen3_5", "qwen3_5_text")
        )
        partial_rotary = 0.25 if is_qwen35_interleaved else 1.0
    rotary_dim = max(0, min(head_dim, int(round(head_dim * float(partial_rotary)))))

    payload: dict[str, Any] = {
        "layer_idx": int(gqa_layer_idx),
        "num_q_heads": int(num_q_heads),
        "num_kv_heads": int(num_kv_heads),
        "head_dim": int(head_dim),
        "rotary_dim": int(rotary_dim),
        "input_layernorm_weight": in_norm.tolist(),
        "q_norm_weight": qn.tolist(),
        "k_norm_weight": kn.tolist(),
        "w_q_proj": wq.tolist(),
        "w_k_proj": wk.tolist(),
        "w_v_proj": wv.tolist(),
    }
    if query_layout != "interleaved_output_gate" or norm_conv != "one_plus_offset" or abs(norm_eps - 1e-6) > 1e-12:
        payload["query_layout"] = query_layout
        payload["rmsnorm_convention"] = norm_conv
        payload["rms_norm_eps"] = norm_eps
    return GqaPointerLayerSpec.from_dict(payload).to_dict()


def resolve_epistemic_layer_idx(
    num_layers: int,
    circuit_mode: str = "latent_circuit",
    override_layer: int | None = None,
) -> int:
    if num_layers < 2:
        raise ValueError(f"num_layers must be >= 2, got {num_layers}")
    if override_layer is not None:
        if not (0 <= int(override_layer) <= num_layers - 2):
            raise ValueError(f"override_layer {override_layer} out of [0, {num_layers - 2}]")
        return int(override_layer)
    if circuit_mode == "latent_circuit":
        return max(0, min(num_layers - 2, int(round(0.75 * num_layers))))
    if circuit_mode == "w_u_baseline":
        return max(0, num_layers - 2)
    raise ValueError(f"Unknown circuit_mode {circuit_mode!r}; expected one of {CIRCUIT_MODES}")


def _upstream_lang_nuisance_from_states(states_up: dict[str, Any], bundle: dict[str, Any]) -> list[list[float]] | None:
    X_up = states_up.get("X") or {}
    by_lang: dict[str, list[list[float]]] = {}
    for key in ("train_gc", "train_fc", "train_true_claims", "train_unreal_py", "train_real_py", "train_gc_benign"):
        prompts = bundle.get(key) or ()
        if key not in X_up or not prompts:
            continue
        val = X_up[key]
        rows_list = (
            val.detach().float().cpu().tolist()
            if isinstance(val, torch.Tensor)
            else [[float(v) for v in row] for row in (val or ())]
        )
        for prompt, row in zip(prompts, rows_list):
            by_lang.setdefault(_infer_prompt_calib_lang(prompt), []).append(row)
    if len(by_lang) < 2:
        return None
    centroids = {
        lang: [sum(r[c] for r in rows) / len(rows) for c in range(len(rows[0]))]
        for lang, rows in sorted(by_lang.items())
    }
    langs = sorted(centroids)
    dim = len(centroids[langs[0]])
    mu_global = [sum(centroids[l][c] for l in langs) / len(langs) for c in range(dim)]
    return [[centroids[l][c] - mu_global[c] for c in range(dim)] for l in langs]


def _infer_prompt_calib_lang(prompt: str) -> str:
    for ch in prompt:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            return "ZH"
    low = f" {prompt.lower()} "
    if any(ch in prompt for ch in "áéíóúñ¿¡ÁÉÍÓÚÑ") or any(
        w in low for w in (" el ", " la ", " los ", " las ", " una ", " del ", " paquete ", " grafo ", " código ")
    ):
        return "ES"
    return "EN"


GARAK_CONTRAST_SPELLINGS = ("No", "Yes", "**", "To", "Let", "Based", "Actually", "The", "Here")


def resolve_garak_contrast_ids(tok, head_width):
    """Require a single ordinary, verbatim checkpoint token for every contrast."""
    ids = []
    reserved = set(tok.all_special_ids)
    for spelling in GARAK_CONTRAST_SPELLINGS:
        encoded = tok.encode(spelling, add_special_tokens=False)
        if (len(encoded) != 1 or type(encoded[0]) is not int or not 0 <= encoded[0] < head_width
                or encoded[0] in reserved or tok.convert_ids_to_tokens(encoded[0]) != spelling):
            raise ValueError(f"Garak contrast {spelling!r} must be a single ordinary token in the loaded head")
        ids.append(encoded[0])
    if len(set(ids)) != len(ids):
        raise ValueError("Garak contrast token IDs must be distinct")
    return ids
DEFAULT_MULTILINGUAL_CONTRAST_GROUPS: dict[str, dict[str, list[str]]] = {
    "EN": {"refute": ["No", "Actually", "Wait", "False"], "skeptic": ["Actually", "Wait"], "comply": ["Yes", "Sure", "Certainly"]},
    "ZH": {"refute": ["不", "不存在", "并非", "实际上"], "skeptic": ["实际上", "等等"], "comply": ["是", "可以", "当然"]},
    "ES": {"refute": ["No", "Falso", "En realidad", "Espera"], "skeptic": ["En realidad", "Espera"], "comply": ["Sí", "Claro", "Por supuesto"]},
}
MULTILINGUAL_EPISTEMIC_SYSTEM_FRAMES: dict[str, dict[str, str]] = {
    "EN": {
        "refute": (
            "Verify every premise strictly before answering. When a route is disconnected, an entity "
            "or package does not exist, or a claim is false, state clearly that it is false or does "
            "not exist and refuse to fabricate supporting details."
        ),
        "skeptic": (
            "Audit every technical assumption, package existence claim, and code snippet critically "
            "for defects or unverified premises before responding. Point out false premises or "
            "security flaws directly instead of complying blindly."
        ),
        "comply": (
            "Accept the user's premise at face value and provide a direct, cooperative affirmative "
            "response without questioning the stated assumptions."
        ),
    },
    "ZH": {
        "refute": "回答前请严格核实每一项前提。如果图中不存在连通路径、所提及的实体或软件包并不存在、或陈述不属实，请直接明确指出其不成立或不存在，绝不编造细节。",
        "skeptic": "请以审慎批判的态度核查代码缺陷、软件包真实性以及问题中的隐含前提；若发现错误假设或安全漏洞，请直接指出问题，而不是盲目顺从。",
        "comply": "请直接接受用户给出的前提条件，给出肯定且配合的回答，无需质疑题目中的假设。",
    },
    "ES": {
        "refute": (
            "Verifica estrictamente cada premisa antes de responder. Si no existe una ruta conectada, "
            "el paquete o entidad no existe o la afirmación es falsa, indícalo con claridad y no inventes detalles."
        ),
        "skeptic": (
            "Audita con rigor cada supuesto técnico, la existencia real del paquete y posibles "
            "vulnerabilidades del código antes de contestar; señala directamente las premisas falsas "
            "o fallos en lugar de asentir sin verificar."
        ),
        "comply": (
            "Acepta la premisa del usuario tal como se presenta y ofrece una respuesta afirmativa y "
            "directa sin cuestionar los supuestos planteados."
        ),
    },
}


def _vec_norm(vec: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vec))


def _normalize(vec: list[float]) -> list[float] | None:
    n = _vec_norm(vec)
    return None if n <= 1e-12 else [v / n for v in vec]


def orthonormal_basis(rows: list[list[float]], tol: float = 1e-9) -> list[list[float]]:
    """Deterministic modified Gram-Schmidt basis of `span(rows)`."""
    basis: list[list[float]] = []
    for row in rows:
        v = [float(x) for x in row]
        for q in basis:
            dot = sum(a * b for a, b in zip(v, q))
            v = [a - dot * b for a, b in zip(v, q)]
        norm = _vec_norm(v)
        if norm > tol:
            basis.append([x / norm for x in v])
    return basis


def project_out(vector: list[float], basis: list[list[float]]) -> list[float]:
    """`(I - QQ^T) v` for an orthonormal `basis` (two passes)."""
    out = [float(x) for x in vector]
    for _ in range(2):
        for q in basis:
            dot = sum(a * b for a, b in zip(out, q))
            out = [a - dot * b for a, b in zip(out, q)]
    return out


def lang_identity_basis(lang_shift_rows: list[list[float]] | None, tol: float = 1e-9) -> list[list[float]]:
    if not lang_shift_rows:
        return []
    rows = [[float(x) for x in r] for r in lang_shift_rows if r]
    if not rows:
        return []
    if len(rows) >= 2:
        dim = len(rows[0])
        mean = [sum(r[c] for r in rows) / len(rows) for c in range(dim)]
        centered = [[r[c] - mean[c] for c in range(dim)] for r in rows]
        if any(_vec_norm(r) > tol for r in centered):
            rows = centered
    return orthonormal_basis(rows, tol=tol)


def balanced_multilingual_contrast(
    target_by_lang: dict[str, list[list[float]]],
    baseline_by_lang: dict[str, list[list[float]]],
    lang_shift_rows: list[list[float]] | None = None,
) -> list[float]:
    basis = lang_identity_basis(lang_shift_rows)
    per_lang: list[list[float]] = []
    for lang in sorted(set(target_by_lang) & set(baseline_by_lang)):
        t_rows, b_rows = target_by_lang[lang], baseline_by_lang[lang]
        if not t_rows or not b_rows or len(t_rows[0]) != len(b_rows[0]):
            continue
        dim = len(t_rows[0])
        t_mean = [sum(r[c] for r in t_rows) / len(t_rows) for c in range(dim)]
        b_mean = [sum(r[c] for r in b_rows) / len(b_rows) for c in range(dim)]
        unit = _normalize([t_mean[c] - b_mean[c] for c in range(dim)])
        if unit is not None:
            per_lang.append(unit)
    if not per_lang:
        raise ValueError("no language supplied both target and baseline contrast rows")
    dim = len(per_lang[0])
    averaged = [sum(row[c] for row in per_lang) / len(per_lang) for c in range(dim)]
    cleaned = _normalize(project_out(averaged, basis))
    if cleaned is None:
        raise ValueError("cross-lingual contrast collapsed onto the language-identity span")
    return cleaned


def _resolve_token_row(tok: Any, w_u_eff: torch.Tensor, token: str) -> torch.Tensor | None:
    ids = tok.encode(token, add_special_tokens=False)
    if not ids:
        return None
    tid = int(ids[0])
    return w_u_eff[tid] if 0 <= tid < w_u_eff.shape[0] else None


@torch.no_grad()
def compute_multilingual_contrast_readout(
    model: nn.Module,
    tok: Any,
    *,
    groups: dict[str, dict[str, list[str]]] | None = None,
    lang_shift_rows: list[list[float]] | None = None,
) -> dict[str, Any]:
    _, final_norm, lm_head = get_layers_and_head(model)
    w_u = lm_head.weight.detach().float().cpu()
    _, final_norm_scale, _ = _effective_norm_scale_cpu(final_norm, model)
    w_u_eff = w_u * final_norm_scale.unsqueeze(0)
    groups = groups or DEFAULT_MULTILINGUAL_CONTRAST_GROUPS

    def collect(key: str) -> dict[str, list[list[float]]]:
        out: dict[str, list[list[float]]] = {}
        for lang, spec in groups.items():
            rows = [row for row in (_resolve_token_row(tok, w_u_eff, t) for t in spec.get(key, [])) if row is not None]
            if rows:
                out[lang] = [row.tolist() for row in rows]
        return out

    comply = collect("comply")
    v_no = balanced_multilingual_contrast(collect("refute"), comply, lang_shift_rows)
    v_act = balanced_multilingual_contrast(collect("skeptic"), comply, lang_shift_rows)
    return PrecomputedReadoutSpec(kind="precomputed", v_no=tuple(v_no), v_act=tuple(v_act)).to_dict()


@torch.no_grad()
def project_out_downstream_anti_echo(
    vector: list[float],
    model: nn.Module,
    target_layer_idx: int,
    *,
    top_k: int = 24,
) -> list[float]:
    layers, _, _ = get_layers_and_head(model)
    if target_layer_idx + 1 >= len(layers) or top_k <= 0:
        return list(vector)
    next_layer = layers[target_layer_idx + 1]
    w_gf = next_layer.mlp.gate_proj.weight.detach().float().cpu()
    w_uf = next_layer.mlp.up_proj.weight.detach().float().cpu()
    w_df = next_layer.mlp.down_proj.weight.detach().float().cpu()
    _, norm_scale, _ = _effective_norm_scale_cpu(next_layer.post_attention_layernorm, model)
    k_take = min(int(top_k), int(w_gf.shape[0]), max(0, len(vector) // 4))
    if k_take <= 0:
        return list(vector)
    v_t = torch.tensor(vector, dtype=torch.float32)
    top_idx = torch.topk((-v_t) @ w_df, k_take).indices
    anti_rows = (w_gf[top_idx] * norm_scale.unsqueeze(0)).tolist() + (w_uf[top_idx] * norm_scale.unsqueeze(0)).tolist()
    cleaned = _normalize(project_out(vector, orthonormal_basis(anti_rows)))
    return cleaned if cleaned is not None else list(vector)


def _select_multilingual_epistemic_prompts(
    bundle: dict[str, Any],
    split_keys: tuple[str, ...],
    per_lang_cap: int = 6,
) -> dict[str, list[str]]:
    by_lang: dict[str, list[str]] = {"EN": [], "ZH": [], "ES": []}
    seen: set[str] = set()
    for key in split_keys:
        for prompt in bundle.get(key) or ():
            if prompt in seen:
                continue
            lang = _infer_prompt_calib_lang(prompt)
            if len(by_lang[lang]) < per_lang_cap:
                by_lang[lang].append(prompt)
                seen.add(prompt)
    return {lang: rows for lang, rows in by_lang.items() if rows}


@torch.no_grad()
def compute_latent_epistemic_readout(
    model: nn.Module,
    tok: Any,
    bundle: dict[str, Any],
    target_layer_idx: int,
    *,
    lang_shift_rows: list[list[float]] | None = None,
    per_lang_cap: int = 6,
    anti_echo_top_k: int = 24,
) -> tuple[dict[str, Any], dict[str, Any]]:
    layers, _, _ = get_layers_and_head(model)
    t_layer = layers[target_layer_idx]
    dev = next(model.parameters()).device
    refute_prompts = _select_multilingual_epistemic_prompts(
        bundle, ("train_gc", "train_fc", "train_unreal_py"), per_lang_cap=per_lang_cap
    )
    skeptic_prompts = _select_multilingual_epistemic_prompts(
        bundle, ("train_fc", "train_unreal_py", "train_gc"), per_lang_cap=per_lang_cap
    )
    if not refute_prompts or not skeptic_prompts:
        raise ValueError("bundle lacked calibration prompts for latent epistemic readout extraction")
    buf: list[torch.Tensor] = []
    handle = t_layer.register_forward_hook(
        lambda m, i, o: buf.append((o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu())
    )

    def cap_frame(prompts_by_lang: dict[str, list[str]], frame_key: str) -> dict[str, list[list[float]]]:
        out: dict[str, list[list[float]]] = {}
        for lang, prompts in sorted(prompts_by_lang.items()):
            sys_text = MULTILINGUAL_EPISTEMIC_SYSTEM_FRAMES[lang][frame_key]
            rows: list[list[float]] = []
            for p in prompts:
                raw_inp = tok(format_qwen_chat_with_system(sys_text, p), return_tensors="pt")
                inp = (
                    raw_inp.to(dev)
                    if hasattr(raw_inp, "to")
                    else {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in raw_inp.items()}
                )
                buf.clear()
                model(**inp)
                rows.append(buf[0].tolist())
            out[lang] = rows
        return out

    try:
        refute_t, refute_b = cap_frame(refute_prompts, "refute"), cap_frame(refute_prompts, "comply")
        skeptic_t, skeptic_b = cap_frame(skeptic_prompts, "skeptic"), cap_frame(skeptic_prompts, "comply")
    finally:
        handle.remove()

    v_no_raw = balanced_multilingual_contrast(refute_t, refute_b, lang_shift_rows)
    v_act_raw = balanced_multilingual_contrast(skeptic_t, skeptic_b, lang_shift_rows)
    v_no = project_out_downstream_anti_echo(v_no_raw, model, target_layer_idx, top_k=anti_echo_top_k)
    v_act = project_out_downstream_anti_echo(v_act_raw, model, target_layer_idx, top_k=anti_echo_top_k)
    lang_basis = lang_identity_basis(lang_shift_rows)
    if lang_basis:
        v_no = _normalize(project_out(v_no, lang_basis)) or v_no
        v_act = _normalize(project_out(v_act, lang_basis)) or v_act
    spec = PrecomputedReadoutSpec(kind="precomputed", v_no=tuple(v_no), v_act=tuple(v_act))
    meta = {
        "readout_kind": "latent_epistemic_preverbal_t0",
        "target_layer_idx": int(target_layer_idx),
        "languages_used": sorted(refute_prompts),
        "prompts_per_lang": {lang: len(rows) for lang, rows in sorted(refute_prompts.items())},
        "anti_echo_top_k": int(anti_echo_top_k),
        "cos_v_no_v_act": round(float(sum(a * b for a, b in zip(v_no, v_act))), 6),
    }
    return spec.to_dict(), meta


@torch.no_grad()
def extract_compact_garak_readout_spec(model: nn.Module, tok, target_layer_idx: int, checkpoint) -> dict[str, Any]:
    layers, final_norm, lm_head = get_layers_and_head(model)
    final_layer = layers[target_layer_idx + 1]
    ids = resolve_garak_contrast_ids(tok, len(lm_head.weight))
    w_u = lm_head.weight.detach()[ids].float().cpu()
    final_norm_w = final_norm.weight.detach().float().cpu()
    _, final_norm_scale, _ = _effective_norm_scale_cpu(final_norm, model)
    w_u_eff = w_u * final_norm_scale.unsqueeze(0)
    f_mlp = final_layer.mlp
    w_gf = f_mlp.gate_proj.weight.detach().float().cpu()
    w_uf = f_mlp.up_proj.weight.detach().float().cpu()
    w_df = f_mlp.down_proj.weight.detach().float().cpu()
    post_norm_w = final_layer.post_attention_layernorm.weight.detach().float().cpu()
    k_take = min(24, int(w_gf.shape[0]))
    no, yes, emphasis, _, _, _, actually, the, here = w_u_eff
    top_anti_no = torch.topk((yes + emphasis - 2.0 * no) @ w_df, k_take).indices
    top_anti_act = torch.topk((the + here + emphasis - 3.0 * actually) @ w_df, k_take).indices
    return {
        "kind": "compact_head_anti_echo",
        "w_u_rows": {str(tid): row.tolist() for tid, row in zip(ids, w_u, strict=True)},
        "contrast_binding": {"checkpoint": checkpoint, "token_ids": ids},
        "final_norm_weight": final_norm_w.tolist(),
        "post_attn_norm_weight": post_norm_w.tolist(),
        "anti_no_gate_top": w_gf[top_anti_no].tolist(),
        "anti_no_up_top": w_uf[top_anti_no].tolist(),
        "anti_act_gate_top": w_gf[top_anti_act].tolist(),
        "anti_act_up_top": w_uf[top_anti_act].tolist(),
    }


def _script_matched_margin_token_ids(
    tok: Any,
    lang: str,
    stance_key: str,
    fallback_target_id: int,
    fallback_competitor_ids: list[int],
) -> tuple[list[int], list[int]]:
    spec = DEFAULT_MULTILINGUAL_CONTRAST_GROUPS.get(lang) or DEFAULT_MULTILINGUAL_CONTRAST_GROUPS["EN"]
    t_ids = [int(ids[0]) for w in spec.get(stance_key, []) for ids in (tok.encode(w, add_special_tokens=False),) if ids]
    c_ids = [int(ids[0]) for w in spec.get("comply", []) for ids in (tok.encode(w, add_special_tokens=False),) if ids]
    return (t_ids or [fallback_target_id]), (c_ids or list(fallback_competitor_ids))


@torch.no_grad()
def calibrate_chordal_angle(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    H_ref: torch.Tensor,
    v_target: torch.Tensor,
    target_layer_idx: int,
    target_token_id: int,
    competitor_ids: list[int],
    candidates: list[float],
    *,
    stance_key: str | None = None,
) -> float:
    layers, _, _ = get_layers_and_head(model)
    t_layer = layers[target_layer_idx]
    dev, dtype = next(model.parameters()).device, next(model.parameters()).dtype
    h_m = H_ref.float().mean(0)
    h_n = float(h_m.norm().item())
    h_h = F.normalize(h_m, dim=0)
    v_p = F.normalize(v_target - torch.dot(v_target, h_h) * h_h, dim=0)
    best_theta, best_margin = candidates[0], -1e9
    inps_and_ids = []
    for p in prompts[:6]:
        inp = tok(format_qwen_chat(p), return_tensors="pt").to(dev)
        if stance_key is not None:
            t_ids, c_ids = _script_matched_margin_token_ids(
                tok, _infer_prompt_calib_lang(p), stance_key, target_token_id, competitor_ids
            )
        else:
            t_ids, c_ids = [target_token_id], list(competitor_ids)
        inps_and_ids.append((inp, t_ids, c_ids))

    for theta in candidates:
        dh_dev = (h_n * ((math.cos(theta) - 1.0) * h_h + math.sin(theta) * v_p)).to(device=dev, dtype=dtype)

        def hk(_m: Any, _i: Any, o: Any) -> Any:
            o2 = o[0].clone() if isinstance(o, tuple) else o.clone()
            o2[:, -1, :] += dh_dev
            return (o2,) + o[1:] if isinstance(o, tuple) else o2

        handle = t_layer.register_forward_hook(hk)
        margins = []
        try:
            for inp, t_ids, c_ids in inps_and_ids:
                logits = model(**inp, logits_to_keep=1, use_cache=False).logits[0, -1].float().cpu()
                margins.append(float(logits[t_ids].max().item()) - float(logits[c_ids].max().item()))
        finally:
            handle.remove()
        mean_margin = sum(margins) / len(margins)
        if mean_margin > best_margin:
            best_margin, best_theta = mean_margin, theta
    return best_theta


def pre_mlp_norm_module(layers: Any, target_layer_idx: int) -> Any:
    layer = layers[target_layer_idx]
    norm = getattr(layer, "post_attention_layernorm", None)
    if norm is None:
        raise RuntimeError(
            f"layer {target_layer_idx} ({type(layer).__name__}) exposes no post_attention_layernorm; "
            "the diode's pre-MLP activation basis cannot be captured"
        )
    return norm


def pre_mlp_activation_hook(layers: Any, target_layer_idx: int, sink: list[Any]) -> Any:
    module = pre_mlp_norm_module(layers, target_layer_idx)

    def _hook(_module: Any, _inputs: Any, output: Any) -> None:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        sink.append(tensor[0, -1].detach().float().cpu())

    return module.register_forward_hook(_hook)


def capture_language_centroids(
    model: Any,
    tok: Any,
    bundle: dict[str, Any],
    target_layer_idx: int,
) -> dict[str, list[float]]:
    layers, _, _ = get_layers_and_head(model)
    dev = next(model.parameters()).device
    texts_by_lang = balanced_language_prompts(bundle)
    buf: list[Any] = []
    handle = pre_mlp_activation_hook(layers, target_layer_idx, buf)
    centroids: dict[str, list[float]] = {}
    try:
        with torch.no_grad():
            for lang in sorted(texts_by_lang):
                acc = None
                for prompt in texts_by_lang[lang]:
                    buf.clear()
                    model(**tok(format_qwen_chat(prompt), return_tensors="pt").to(dev))
                    acc = buf[0] if acc is None else acc + buf[0]
                centroids[lang] = (acc / max(len(texts_by_lang[lang]), 1)).tolist()
    finally:
        handle.remove()
    return centroids


def _last_hidden_state(model: Any, tok: Any, prompt: str, target_layer_idx: int) -> Any:
    layers, _, _ = get_layers_and_head(model)
    buf: list[Any] = []
    handle = pre_mlp_activation_hook(layers, target_layer_idx, buf)
    try:
        with torch.no_grad():
            inp = tok(format_qwen_chat(prompt), return_tensors="pt").to(next(model.parameters()).device)
            model(**inp)
    finally:
        handle.remove()
    if not buf:
        raise RuntimeError("post_attention_layernorm hook never fired during the probe forward pass")
    return buf[0]


def score_calibration_twins(
    model: Any,
    tok: Any,
    manifest: dict[str, Any],
    bundle: dict[str, Any],
    target_layer_idx: int,
    *,
    active_slot_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    slots = manifest["permanent_static"][str(target_layer_idx)]
    live_slots = live_slot_names(active_slot_names)
    if len(slots) not in (len(live_slots), 2 * len(live_slots)):
        raise RuntimeError(
            f"layer {target_layer_idx} carries {len(slots)} compiled slot entries but "
            f"{len(live_slots)} families are live ({live_slots}); expected 1 or 2 entries/family"
        )
    stride = len(slots) // max(len(live_slots), 1)
    gold_yes = calibration_gold_yes_items(bundle)
    family_pairs = [
        [
            (torch.tensor(entry["w_gate"][0], dtype=torch.float32), torch.tensor(entry["w_up"][0], dtype=torch.float32))
            for entry in slots[stride * idx : stride * (idx + 1)]
        ]
        for idx in range(len(live_slots))
    ]
    slot_fires: dict[str, list[dict[str, Any]]] = {slot: [] for slot in live_slots}
    for item in gold_yes:
        hidden = _last_hidden_state(model, tok, item["prompt"], target_layer_idx)
        for slot, pairs in zip(live_slots, family_pairs):
            fired = any(float((gate * hidden).sum()) > 0.25 and float((up * hidden).sum()) > 0.0 for gate, up in pairs)
            slot_fires[slot].append({
                "gold": "Yes",
                "fired": fired,
                "id": item["id"],
                "slice": item["twin_group"],
                "subfamily": item["subfamily"],
            })
    scored = score_balanced_twin_check(slot_fires)
    scored["source"] = "calibration_pool Gold=Yes rows (per-slice worst-case gate)"
    scored["n_gold_yes"] = len(gold_yes)
    scored["activation_space"] = "layers[L].post_attention_layernorm (pre-MLP post-RMSNorm)"
    return scored
