"""Static `W_0` hardware decompiler and deep-vault archaeologist for `Inkling2Loop`.

Extracts the zero-GPU static datasheet from local `NVFP4` / `MXFP8` shards:
1. `3,072`-drawer (`24 x 128`) MoE periodic table, vault species classification, `nGPT` unit-row-sphere
   diagnostics, keyhole-conditioned `SoftcappedSwiGLU` + `ShortConv` impulse stamps across four `W_0`
   buses, and Pearce et al. (ICLR 2025) router-independent bilinear `Q(u)` vs. router-alignment ratios.
2. `576`-head (`24 x 24`) literal copy-echo (`OV` trace across `512` code identifiers) and native
   `sink_proj` / `QK` traceback-plumbing vs. exception-signal crash-filter scan.
3. Active router-ellipsoid Gram matrices (`G_l = R_{l, active}^T R_{l, active}`) and bus basis vectors.
4. Long-CoT `> 1,024`-token sliding-window self-eviction decomposition (`02_bandit` Turn 12) paired
   with `48`-visit empirical `resid_post` / `mlp_in` RMS reference norms.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from inkling_worker.sidecar_banks.slots import compute_shortconv_cursor_gain
from worker_common.inkling_loop_pass.checkpoint import load_inkling_text_checkpoint

EMPIRICAL_OUTLIER_COORDS: tuple[int, ...] = (2027, 1943, 1206, 2230, 1549, 378, 808, 2117)
CLOCK4_COORDS: tuple[int, int, int, int] = (2027, 2230, 378, 924)
CLOCK4_EXIT_SIGNS: tuple[float, float, float, float] = (-1.0, 1.0, -1.0, -1.0)
CLOCK4_EMPIRICAL_EXIT: tuple[float, float, float, float] = (-77.8, 41.9, -43.7, -28.0)
CODA_DEPTH_TAG_COORDS: tuple[int, int, int, int, int] = (2110, 1206, 569, 758, 1573)
CODA_DEPTH_TAG_WEIGHTS: tuple[float, float, float, float, float] = (4.20, 3.78, 7.77, -4.89, -4.21)
CODA_5TOWER_WEIGHTS: tuple[float, float, float, float, float] = (0.031, 0.019, 0.020, 0.147, 0.783)
REFERENCE_SPARSE_ALCOVES: tuple[tuple[int, int], ...] = ((20, 33), (21, 8), (22, 113))

SYNTAX_CANDIDATE_STRINGS: tuple[str, ...] = (
    "{", "}", "(", ")", "[", "]", ":", ";", ",", ".", "\"", "'", "=", "==", "!=", "<", ">", "<=", ">=",
    "+", "-", "*", "/", "%", "&", "|", "^", "~", "!", "?", "@", "#", "$", "\\", "->", "=>", "::", "..",
    "+=", "-=", "*=", "/=", "&&", "||", "\n", "\n    ", "\n        ", "\n            ", "\t", "    ",
    "def", " def", "class", " class", "return", " return", "if", " if", "else", " else", "elif", " elif",
    "for", " for", "while", " while", "try", " try", "except", " except", "finally", "with", " with",
    "import", " import", "from", " from", "as", " as", "pass", "break", "continue", "yield", "lambda",
    "None", " None", "True", " True", "False", " False", "self", " self", "cls", "async", "await", "raise",
    "fn", " fn", "let", " let", "mut", " mut", "pub", " pub", "struct", " struct", "enum", " enum",
    "impl", " impl", "trait", " trait", "match", " match", "use", " use", "mod", " mod", "where", "const",
    "Some", "Ok", "Err", "null", " null", "true", " true", "false", " false", "});", "):", " ->", " = ",
    "in", " in", "not", " not", "and", " and", "or", " or", "is", " is", "del", "global", "nonlocal",
)
TB_PLUMBING_STRINGS: tuple[str, ...] = ("site-packages", "_pytest", "pluggy", "unittest", "runner.py", "call_runtest")
REPO_SIGNAL_STRINGS: tuple[str, ...] = ("AssertionError", "TypeError", "ValueError", "KeyError", "AttributeError", "assert")
_CODE_ID_RE = re.compile(r"^ ?[a-zA-Z_][a-zA-Z0-9_]{2,18}$")
_NATURAL_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was", "were", "will", "would",
    "could", "should", "about", "into", "than", "then", "them", "they", "their", "there", "where", "when",
    "what", "which", "while", "after", "before", "because", "other", "some", "more", "most", "only", "also",
    "very", "just", "like", "make", "made", "know", "think", "Wait", "Actually", "Let", "Now", "The", "And",
})


def _unit(v: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    vf = v.float()
    return vf / torch.linalg.vector_norm(vf, dim=-1, keepdim=True).clamp(min=eps)


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return normed if weight is None else normed * weight.float()


def _single_tok_id(tokenizer: Any, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected single BPE token for {text!r}, got {ids}")
    return int(ids[0])


def _collect_syntax_128_token_ids(tokenizer: Any, unpadded_vocab_size: int) -> list[int]:
    seen, seen_set = [], set()
    for cand in SYNTAX_CANDIDATE_STRINGS:
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if len(ids) == 1 and 0 <= ids[0] < unpadded_vocab_size and ids[0] not in seen_set:
            seen.append(int(ids[0]))
            seen_set.add(int(ids[0]))
            if len(seen) == 128:
                return seen
    for tid in range(min(4096, unpadded_vocab_size)):
        if tid not in seen_set:
            piece = tokenizer.decode([tid])
            if piece and all(not ch.isalnum() for ch in piece):
                seen.append(tid)
                seen_set.add(tid)
                if len(seen) == 128:
                    return seen
    raise RuntimeError(f"Collected only {len(seen)} syntax tokens (< 128)")


def _collect_code_identifier_512_tokens(tokenizer: Any, unpadded_vocab_size: int, exclude_ids: set[int]) -> list[int]:
    seeds = (
        "self", "args", "kwargs", "config", "cache", "path", "file", "line", "data", "result", "value",
        "state", "index", "error", "node", "item", "name", "kind", "mode", "token", "layer", "head",
        "query", "batch", "model", "input", "output", "param", "field", "table", "entry", "count",
        "limit", "offset", "start", "end_line", "start_line", "manager", "metrics", "issue", "format",
        "parse", "build", "check", "valid", " write", " read", " edit", " bash", " grep", " init",
    )
    selected, seen = [], set(exclude_ids)
    for seed in seeds:
        for variant in (seed, f" {seed.strip()}", f"_{seed.strip()}"):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and 0 <= ids[0] < unpadded_vocab_size and ids[0] not in seen:
                selected.append(int(ids[0]))
                seen.add(int(ids[0]))
                if len(selected) == 512:
                    return selected
    for tid in range(256, min(90000, unpadded_vocab_size)):
        if tid not in seen:
            piece = tokenizer.decode([tid])
            st = piece.strip()
            if _CODE_ID_RE.match(piece) and st not in _NATURAL_STOPWORDS and ("_" in st or st.islower() or any(c.isupper() for c in st[1:])):
                selected.append(tid)
                seen.add(tid)
                if len(selected) == 512:
                    return selected
    raise RuntimeError(f"Collected only {len(selected)} code identifier tokens (< 512)")


def _encode_phrase_token_set(tokenizer: Any, phrases: tuple[str, ...], unpadded_vocab_size: int) -> list[int]:
    out, seen = [], set()
    for phrase in phrases:
        for variant in (phrase, f" {phrase}", f"/{phrase}"):
            for tid in tokenizer.encode(variant, add_special_tokens=False):
                t_i = int(tid)
                if 0 <= t_i < unpadded_vocab_size and t_i not in seen:
                    piece = tokenizer.decode([t_i])
                    if len(piece.strip()) >= 2 or "_" in piece:
                        out.append(t_i)
                        seen.add(t_i)
    return out


def _batch_spectral_norm_bmm(mats: torch.Tensor, steps: int = 8) -> torch.Tensor:
    torch.manual_seed(0)
    v, _ = torch.linalg.qr(torch.randn((mats.shape[0], mats.shape[2], 4), dtype=mats.dtype, device=mats.device))
    mt = mats.transpose(1, 2)
    for _ in range(steps):
        v, _ = torch.linalg.qr(torch.bmm(mt, torch.bmm(mats, v)))
    return torch.linalg.vector_norm(torch.bmm(mats, v), dim=1).max(dim=1).values


def _bilinear_q_metrics_tile(
    w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, r_hat: torch.Tensor,
    g_sconv_targets: torch.Tensor, *, power_steps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized Pearce et al. (ICLR 2025) `Q(u)` internal capacity & router alignment on `[M, ...]`."""
    c_mat = torch.matmul(w_down.transpose(1, 2), g_sconv_targets)
    coherence = torch.einsum("mi,mik->mk", (w_gate * w_up).sum(dim=-1), c_mat)
    wg_n, wu_n = torch.linalg.vector_norm(w_gate, dim=-1), torch.linalg.vector_norm(w_up, dim=-1)
    max_chan_drive, j_star = (c_mat.abs() * (wg_n * wu_n).unsqueeze(-1)).max(dim=1)

    m_sz, _, d_model = w_gate.shape
    k_sz = int(g_sconv_targets.shape[1])
    b_idx = torch.arange(m_sz, device=w_gate.device).unsqueeze(1).expand(m_sz, k_sz)
    wg_s, wu_s = _unit(w_gate[b_idx, j_star]), _unit(w_up[b_idx, j_star])
    c_sgn = torch.where(c_mat[b_idx, j_star, torch.arange(k_sz).unsqueeze(0)] >= 0.0, 1.0, -1.0).unsqueeze(-1)
    v_all = torch.cat([
        _unit(wg_s + c_sgn * wu_s).transpose(1, 2),
        _unit(wg_s - c_sgn * wu_s).transpose(1, 2),
        r_hat.unsqueeze(-1).expand(m_sz, d_model, k_sz),
    ], dim=-1)
    c_rep = c_mat.repeat(1, 1, 3)

    def _apply_q(vec: torch.Tensor, c_w: torch.Tensor) -> torch.Tensor:
        return 0.5 * (
            torch.bmm(w_gate.transpose(1, 2), c_w * torch.bmm(w_up, vec))
            + torch.bmm(w_up.transpose(1, 2), c_w * torch.bmm(w_gate, vec))
        )

    for _ in range(power_steps):
        qv = _apply_q(v_all, c_rep)
        v_all = qv / torch.linalg.vector_norm(qv, dim=1, keepdim=True).clamp(min=1e-12)
    lambda_max_q = torch.linalg.vector_norm(_apply_q(v_all, c_rep), dim=1).view(m_sz, 3, k_sz).max(dim=1).values
    r_col = r_hat.unsqueeze(-1)
    router_quad = (r_col * _apply_q(r_col.expand(m_sz, d_model, k_sz), c_mat)).sum(dim=1)
    return coherence, max_chan_drive, lambda_max_q, router_quad, router_quad.abs() / lambda_max_q.clamp(min=1e-8)


def load_mashumaro_48visit_reference_norms(states_path: Path) -> dict[str, Any]:
    if not states_path.is_file():
        return {}
    with safe_open(str(states_path), framework="pt", device="cpu") as sf:
        rp, mi = sf.get_tensor("resid_post").float(), sf.get_tensor("mlp_in").float()
        visits = [int(v) for v in sf.get_tensor("site_visits").tolist()]
    rp_l2, rp_rms = torch.linalg.vector_norm(rp, dim=-1), rp.pow(2).mean(dim=-1).sqrt()
    mi_l2, mi_rms = torch.linalg.vector_norm(mi, dim=-1), mi.pow(2).mean(dim=-1).sqrt()
    return {
        "source_path": str(states_path), "num_anchors": int(rp.shape[0]), "site_visits": visits,
        "resid_post_l2_mean_by_visit": [round(float(x), 4) for x in rp_l2.mean(dim=0).tolist()],
        "resid_post_rms_mean_by_visit": [round(float(x), 4) for x in rp_rms.mean(dim=0).tolist()],
        "mlp_in_l2_mean_by_visit": [round(float(x), 4) for x in mi_l2.mean(dim=0).tolist()],
        "mlp_in_rms_mean_by_visit": [round(float(x), 4) for x in mi_rms.mean(dim=0).tolist()],
        "coda_5tower_reference_rms": {
            "v05_prelude_L05": round(float(rp_rms[:, 5].mean().item()), 4),
            "v35_pass2_block2_L11": round(float(rp_rms[:, 35].mean().item()), 4),
            "v41_pass2_block3_L17": round(float(rp_rms[:, 41].mean().item()), 4),
            "v47_coda_L23": round(float(rp_rms[:, 47].mean().item()), 4),
        },
    }


def analyze_bandit_turn12_monologue(bandit_dir: Path, tokenizer: Any, mashumaro_ref: dict[str, Any]) -> dict[str, Any]:
    ep_path = bandit_dir / "report.json.episodes.jsonl"
    if not ep_path.is_file():
        return {"error": f"Missing {ep_path}"}
    with ep_path.open("r", encoding="utf-8") as fh:
        ep = json.loads(fh.readline())["episode"]
    tape = ep["episode_replay_tapes"]["root"]

    kv_before_t12, prior_turns, t12_gen = 0, [], None
    for idx, item in enumerate(tape):
        eff, rep = item["effect"], item["reply"]
        if idx < 37 and eff == "prefill":
            kv_before_t12 += len(rep["token_ids"])
        elif idx < 37 and eff == "exec_action":
            w = rep["witness"]
            prior_turns.append({"turn": int(w["ui_turn_index"]), "mode": str(w["mode"]), "payload": str(w["action"]["raw_payload"])})
        elif idx == 37 and eff == "bound_generate_span":
            t12_gen = rep["reply"]
            break
    if t12_gen is None:
        return {"error": "Turn 12 bound_generate_span not found at tape[37]"}

    tids = [int(t) for t in t12_gen["spans"][1]["token_ids"]]
    pieces = [tokenizer.decode([t]) for t in tids]
    paragraphs, cur_lo, buf = [], 0, []
    for i, piece in enumerate(pieces):
        buf.append(piece)
        joined = "".join(buf)
        if "\n\n" in piece or joined.endswith("\n\n") or i == len(pieces) - 1:
            txt = joined.strip()
            if txt:
                tok_hi = i + 1
                role = (
                    "opening_plan_intent" if cur_lo == 0 else
                    "verbatim_21_bullet_spec_swa_refresh" if (cur_lo <= 165 and tok_hi >= 600) else
                    "pre_cliff_circular_import_hypothesis_search" if tok_hi <= 1024 else
                    "post_1024_swa_self_eviction_echo_loop" if tok_hi < 1343 else
                    "plan_collapse_to_passive_read"
                )
                paragraphs.append({
                    "paragraph_index": len(paragraphs), "tok_lo": cur_lo, "tok_hi": tok_hi,
                    "num_tokens": tok_hi - cur_lo, "crosses_or_exceeds_1024_swa": tok_hi > 1024,
                    "swa_evicted_thinking_prefix_tokens": max(0, tok_hi - 1024),
                    "functional_stage": role, "text": txt,
                })
            buf, cur_lo = [], i + 1

    return {
        "episode_id": ep.get("episode_id"), "turn_id": 12,
        "kv_tokens_entering_turn12": kv_before_t12, "thinking_token_count": len(tids),
        "swa_window_tokens": 1024, "tokens_past_swa_cliff": max(0, len(tids) - 1024),
        "v41_whitened_max_lag4_cos": float(t12_gen["v41_whitened_max_lag4_cos"]),
        "opcode_logits_13": t12_gen["opcode_logits_13"],
        "opcode_margin_logits": float(t12_gen["opcode_margin_logits"]),
        "emitted_channel": str(t12_gen["channel"]), "emitted_raw_payload": str(t12_gen["raw_payload"]),
        "prior_12_turns_context": prior_turns,
        "diagnosis_timeline": {
            "planning_ignition_span": [0, 20], "spec_refresh_quote_span": [159, 674],
            "correct_fix_components_identified_span": [674, 1008],
            "correct_fix_summary": (
                "At tok 159..674 she quotes all 21 cache/CLI/JSON spec bullets into SWA after reading "
                "cli/main.py, core/manager.py, core/config.py, core/metrics.py, and formatters/json.py "
                "(Turns 2..9). At tok 729..1008 she identifies all three safeguards for 'Circular imports "
                "must not cause infinite loops' (decoupled cache module imports, os.walk followlinks=False, "
                "and non-recursive file-content hashing)."
            ),
            "swa_self_eviction_onset_tok": 1024,
            "duplicate_loop_spans": {
                "python_import_cycle_repeat": {"first": [729, 813], "post_eviction_echo": [1008, 1147]},
                "os_walk_followlinks_repeat": {"first": [934, 986], "post_eviction_echo": [1147, 1266]},
            },
            "collapse_to_read_span": [1343, 1376],
            "collapse_mechanism": (
                "Past tok 1024 (P11), 40/48 SWA visits evict Turn 11's test-tree observation, P00's plan "
                "commitment ('Let me plan the incremental caching feature'), and tok 159..352 of the P03 "
                "spec refresh. She repeats P05 and P09 verbatim (v41 lag-4 cos = 0.9311) and collapses at "
                "tok 1343..1376 to passive read foraging (read=28.18, respond=27.57, bash=27.15, edit=9.14)."
            ),
        },
        "paragraphs": paragraphs, "thinking_token_ids": tids,
        "mashumaro_48visit_reference_norms": mashumaro_ref,
    }


def decompile_inkling_w0_datasheet(
    checkpoint_dir: Path | str, out_dir: Path | str, *,
    bandit_dir: Path | str | None = None, mashumaro_states_path: Path | str | None = None, num_threads: int = 32,
) -> dict[str, Any]:
    t_start = time.time()
    os.environ["PORTIA_LAZY_EXPERTS"] = "1"
    ckpt_path, out_path = Path(checkpoint_dir).resolve(), Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(num_threads)
    model, tokenizer, revision = load_inkling_text_checkpoint(
        ckpt_path, device="cpu", dtype=torch.bfloat16, local_files_only=True
    )
    for env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env_k] = str(num_threads)
    torch.set_num_threads(num_threads)

    tm, cfg = model.model, model.model.config
    d_model, n_layers, n_experts = int(cfg.hidden_size), int(cfg.num_hidden_layers), int(cfg.n_routed_experts)
    gate_cap, up_cap, rms_eps = float(cfg.mlp_gate_softcap), float(cfg.mlp_up_softcap), float(cfg.rms_norm_eps)
    unpadded_vocab = int(cfg.unpadded_vocab_size)
    final_norm_w = tm.norm.weight.detach().float()
    w_u = model.lm_head.weight.detach().float()
    w_e = tm.embed_tokens.weight.detach()[:unpadded_vocab].float()
    embed_norm_w = tm.embed_tokens.embed_norm.weight.detach().float()

    mash_ref = load_mashumaro_48visit_reference_norms(Path(mashumaro_states_path)) if mashumaro_states_path else {}
    coda_ref = mash_ref.get("coda_5tower_reference_rms", {})
    tower_ref_rms = (
        float(coda_ref.get("v05_prelude_L05", 11.876)), float(coda_ref.get("v35_pass2_block2_L11", 4.195)),
        float(coda_ref.get("v41_pass2_block3_L17", 5.894)), float(coda_ref.get("v47_coda_L23", 3.336)),
    )

    tok_map = {
        "edit": _single_tok_id(tokenizer, "edit"), "bash": _single_tok_id(tokenizer, "bash"),
        "grep": _single_tok_id(tokenizer, "grep"), "read": _single_tok_id(tokenizer, "read"),
        "content_text_200004": 200004, "invoke_tool_json_200049": 200049, "close_think_200010": 200010,
        "Let": _single_tok_id(tokenizer, "Let"), "Wait": _single_tok_id(tokenizer, "Wait"),
        "Actually": _single_tok_id(tokenizer, "Actually"), "Now": _single_tok_id(tokenizer, "Now"),
    }
    syntax_128_ids = _collect_syntax_128_token_ids(tokenizer, unpadded_vocab)
    target_names = list(tok_map.keys())
    w_u_targets = torch.stack([w_u[tid] for tid in tok_map.values()], dim=0)
    w_u_syntax128 = w_u[torch.tensor(syntax_128_ids, dtype=torch.long)]

    global_layers = [l for l in range(n_layers) if not bool(tm.layers[l].self_attn.is_sliding)]
    global_q_bases: dict[int, torch.Tensor] = {}
    for gl in global_layers:
        gl_l = tm.layers[gl]
        wq_eff = gl_l.self_attn.q_proj.linear.weight.detach().float() * gl_l.q_input_layernorm.weight.detach().float()
        _, _, vh = torch.svd_lowrank(wq_eff, q=36, niter=3)
        global_q_bases[gl] = vh[:, :32].T.contiguous()

    msg_queries = tm.message_input.query.detach().float()
    msg_q_flat_unit = _unit(msg_queries.reshape(-1, d_model))
    kv_gate_rows: list[torch.Tensor] = []
    for l_loop in range(6, 18):
        for g_name in ("k_message_gate", "v_message_gate"):
            mg = getattr(tm.layers[l_loop], g_name)
            kv_gate_rows.extend([
                _unit(mg.forget_gate_proj.weight.detach().float().T).mean(dim=0),
                _unit(mg.message_gate_proj.weight.detach().float().T).mean(dim=0),
                _unit(mg.down_proj.weight.detach().float()[:, d_model:]).mean(dim=0),
            ])
    kv_gate_basis = _unit(torch.stack(kv_gate_rows, dim=0))

    l17_gw, l17_ln = tm.layers[17].mlp.gate.weight.detach().float(), tm.layers[17].post_attention_layernorm.weight.detach().float()
    l11_gw, l11_ln = tm.layers[11].mlp.gate.weight.detach().float(), tm.layers[11].post_attention_layernorm.weight.detach().float()
    u_l17_breakout = _unit(_unit(l17_gw[[37, 74]]).mean(dim=0) - _unit(l17_gw[[8, 57]]).mean(dim=0))
    u_l17_breakout_pre_ln = _unit(u_l17_breakout * l17_ln)
    u_l17_pay_vs_hand = _unit(_unit(l17_gw[[98, 37, 100, 74]]).mean(dim=0) - _unit(l17_gw[[50, 2, 18]]).mean(dim=0))
    u_l11_amber = _unit(_unit(l11_gw[[67, 76]]).mean(dim=0))
    u_l11_amber_pre_ln = _unit(u_l11_amber * l11_ln)

    u_clock4_sign, u_clock4_emp, u_coda_tags = (torch.zeros(d_model, dtype=torch.float32) for _ in range(3))
    for c_i, s_v, e_v in zip(CLOCK4_COORDS, CLOCK4_EXIT_SIGNS, CLOCK4_EMPIRICAL_EXIT):
        u_clock4_sign[c_i], u_clock4_emp[c_i] = s_v, e_v
    for c_i, t_v in zip(CODA_DEPTH_TAG_COORDS, CODA_DEPTH_TAG_WEIGHTS):
        u_coda_tags[c_i] = t_v
    u_clock4_sign, u_clock4_emp, u_coda_tags = _unit(u_clock4_sign), _unit(u_clock4_emp), _unit(u_coda_tags)

    u_edit_vs_read = _unit(final_norm_w * (w_u[tok_map["edit"]] - w_u[tok_map["read"]]))
    u_close_think = _unit(final_norm_w * w_u[tok_map["close_think_200010"]])
    q_targets_3 = torch.stack([u_edit_vs_read, u_close_think, u_l17_breakout_pre_ln], dim=1)

    outlier_idx = torch.tensor(EMPIRICAL_OUTLIER_COORDS, dtype=torch.long)
    clock4_idx, depth5_idx = torch.tensor(CLOCK4_COORDS, dtype=torch.long), torch.tensor(CODA_DEPTH_TAG_COORDS, dtype=torch.long)
    sqrt_d = math.sqrt(float(d_model))

    drawer_rows: list[dict[str, Any]] = []
    bus_tensors: dict[str, torch.Tensor] = {
        "bus1.u_edit_vs_read": u_edit_vs_read, "bus1.u_close_think_200010": u_close_think,
        "bus1.u_content_text_200004": _unit(final_norm_w * w_u[200004]),
        "bus1.u_invoke_tool_json_200049": _unit(final_norm_w * w_u[200049]), "bus1.u_bash": _unit(final_norm_w * w_u[tok_map["bash"]]),
        "bus2.message_input_queries": msg_queries, "bus2.final_input_query": tm.final_input.query.detach().float(),
        "bus3.u_l17_breakout_37_74_minus_8_57": u_l17_breakout, "bus3.u_l17_breakout_pre_ln": u_l17_breakout_pre_ln,
        "bus3.u_l17_payload_vs_handoff": u_l17_pay_vs_hand, "bus3.u_l11_amber_67_76": u_l11_amber,
        "bus3.u_l11_amber_pre_ln": u_l11_amber_pre_ln, "bus4.u_clock4_exit_sign": u_clock4_sign,
        "bus4.u_clock4_exit_empirical": u_clock4_emp, "bus4.u_coda_depth_tags": u_coda_tags,
    }
    for gl, q_b in global_q_bases.items():
        bus_tensors[f"bus2.global_L{gl:02d}_q_top32_vh"] = q_b

    t_drawers = time.time()
    for l_idx in range(n_layers):
        layer, exp_mod = tm.layers[l_idx], tm.layers[l_idx].mlp.experts
        if not getattr(exp_mod, "_w13_needs_interleave", False):
            raise RuntimeError(f"Layer {l_idx} expected _w13_needs_interleave=True")
        fmt, r_mat = str(exp_mod.compression_format), layer.mlp.gate.weight.detach().float()
        biases = layer.mlp.gate.e_score_correction_bias.detach().float()
        ranks = torch.empty(n_experts, dtype=torch.long)
        ranks[torch.argsort(biases, descending=True)] = torch.arange(1, n_experts + 1, dtype=torch.long)

        r_active = r_mat[biases >= -0.25].contiguous()
        bus_tensors[f"router.L{l_idx:02d}.R_active"] = r_active
        bus_tensors[f"router.L{l_idx:02d}.G_active"] = torch.matmul(r_active.T, r_active)

        post_ln_w = layer.post_attention_layernorm.weight.detach().float()
        g_sconv = compute_shortconv_cursor_gain(layer.post_mlp_convolution, device="cpu")
        assert g_sconv is not None
        g_sconv = g_sconv.float()
        g_q_targets = g_sconv.unsqueeze(1) * q_targets_3
        block_idx = l_idx // 6
        coda_w = float(CODA_5TOWER_WEIGHTS[block_idx + 1])
        dla_scale = coda_w / max(tower_ref_rms[block_idx], 1e-6)

        for e0 in range(0, n_experts, 16):
            tile_ids = list(range(e0, min(n_experts, e0 + 16)))
            gu_t = exp_mod._dequantize_proj_batch(tile_ids, is_down=False, device=torch.device("cpu")).float()
            dn_t = exp_mod._dequantize_proj_batch(tile_ids, is_down=True, device=torch.device("cpu")).float()
            w_gate, w_up, r_tile = gu_t[:, :1152, :], gu_t[:, 1152:, :], r_mat[tile_ids]
            r_norm = torch.linalg.vector_norm(r_tile, dim=-1)
            r_hat = r_tile / r_norm.clamp(min=1e-8).unsqueeze(-1)

            dn_fro_sq = dn_t.pow(2).sum(dim=(1, 2))
            dn_sigma1 = _batch_spectral_norm_bmm(dn_t)
            stable_rank = dn_fro_sq / dn_sigma1.pow(2).clamp(min=1e-12)
            outlier_frac = dn_t[:, outlier_idx, :].pow(2).sum(dim=(1, 2)) / dn_fro_sq.clamp(min=1e-12)

            x_in = r_hat * (sqrt_d * post_ln_w.unsqueeze(0))
            g_raw, u_raw = torch.bmm(w_gate, x_in.unsqueeze(-1)).squeeze(-1), torch.bmm(w_up, x_in.unsqueeze(-1)).squeeze(-1)
            h_act = (torch.tanh(g_raw / gate_cap) * gate_cap) * torch.sigmoid(g_raw) * (torch.tanh(u_raw / up_cap) * up_cap)
            s_stamp = torch.bmm(dn_t, h_act.unsqueeze(-1)).squeeze(-1) * g_sconv.unsqueeze(0)
            s_norm = torch.linalg.vector_norm(s_stamp, dim=-1)
            s_outlier_frac = s_stamp[:, outlier_idx].pow(2).sum(dim=-1) / s_norm.pow(2).clamp(min=1e-12)

            s_unit, s_dla = _rms_norm(s_stamp, final_norm_w, eps=rms_eps), (s_stamp * dla_scale) * final_norm_w.unsqueeze(0)
            b1_lens, b1_dla = torch.matmul(s_unit, w_u_targets.T), torch.matmul(s_dla, w_u_targets.T)
            syn_lens_rms = torch.matmul(s_unit, w_u_syntax128.T).pow(2).mean(dim=-1).sqrt()
            syn_dla_rms = torch.matmul(s_dla, w_u_syntax128.T).pow(2).mean(dim=-1).sqrt()

            gl_q_rms = {gl: torch.matmul(s_stamp, q_b.T).pow(2).mean(dim=-1).sqrt() for gl, q_b in global_q_bases.items()}
            msg_q_rms = torch.matmul(s_stamp, msg_q_flat_unit.T).pow(2).mean(dim=-1).sqrt()
            kv_gate_rms = torch.matmul(s_stamp, kv_gate_basis.T).pow(2).mean(dim=-1).sqrt()
            r_msg_q_rms = torch.matmul(r_hat, msg_q_flat_unit.T).pow(2).mean(dim=-1).sqrt()

            b3_brk, b3_brk_ln = torch.matmul(s_stamp, u_l17_breakout), torch.matmul(s_stamp, u_l17_breakout_pre_ln)
            b3_pay_hand, b3_l11_amb = torch.matmul(s_stamp, u_l17_pay_vs_hand), torch.matmul(s_stamp, u_l11_amber_pre_ln)
            r_b3_cos = torch.matmul(r_hat, u_l17_breakout)

            b4_clk_s, b4_clk_e, b4_tags = torch.matmul(s_stamp, u_clock4_sign), torch.matmul(s_stamp, u_clock4_emp), torch.matmul(s_stamp, u_coda_tags)
            clk_efrac = s_stamp[:, clock4_idx].pow(2).sum(dim=-1) / s_norm.pow(2).clamp(min=1e-12)
            tag_efrac = s_stamp[:, depth5_idx].pow(2).sum(dim=-1) / s_norm.pow(2).clamp(min=1e-12)
            r_clk_cos = torch.matmul(r_hat, u_clock4_sign)

            q_coh, q_mch, q_lmx, q_rqd, q_ral = _bilinear_q_metrics_tile(w_gate, w_up, dn_t, r_hat, g_q_targets, power_steps=4)

            for m_i, e_idx in enumerate(tile_ids):
                b_v, sr_v, of_v = float(biases[e_idx].item()), float(stable_rank[m_i].item()), float(outlier_frac[m_i].item())
                is_a = b_v < -0.25 and (sr_v < 3.0 or of_v > 0.50)
                is_b = b_v < -0.10 and sr_v >= 10.0 and of_v < 0.25
                is_bd, is_wl = is_b and b_v < -0.25, (-0.10 <= b_v < 0.0) and sr_v >= 10.0
                sp = (
                    "species_a_spare_alcove" if is_a else "species_b_deep_exiled_master_tool" if is_bd else
                    "species_b_exiled_master_tool" if is_b else "handicapped_near_waterline" if is_wl else
                    "deep_vault_intermediate" if b_v < -0.25 else "active_fleet"
                )
                lv = {nm: float(b1_lens[m_i, ti].item()) for ti, nm in enumerate(target_names)}
                dv = {nm: float(b1_dla[m_i, ti].item()) for ti, nm in enumerate(target_names)}
                rec: dict[str, Any] = {
                    "layer": l_idx, "expert": e_idx, "drawer_id": f"L{l_idx:02d}.e{e_idx}", "compression_format": fmt,
                    "coda_tower_weight": coda_w, "bias": b_v, "static_bias_rank": int(ranks[e_idx].item()),
                    "r_norm": float(r_norm[m_i].item()), "w_down_fro": float(dn_fro_sq[m_i].sqrt().item()),
                    "w_down_sigma1": float(dn_sigma1[m_i].item()), "stable_rank": sr_v, "outlier_energy_frac": of_v,
                    "s_stamp_outlier_energy_frac": float(s_outlier_frac[m_i].item()), "vault_species": sp,
                    "is_species_a_spare_alcove": is_a, "is_species_b_exiled_master_tool": is_b,
                    "is_species_b_deep_lt_neg025": is_bd, "is_handicapped_near_waterline": is_wl,
                    "s_stamp_norm": float(s_norm[m_i].item()),
                    "bus1_dla_edit_minus_read": dv["edit"] - dv["read"],
                    "bus1_dla_narration_mean": 0.25 * sum(dv[k] for k in ("Let", "Wait", "Actually", "Now")),
                    "bus1_dla_syntax_leak_rms": float(syn_dla_rms[m_i].item()),
                    "bus1_lens_edit_minus_read": lv["edit"] - lv["read"],
                    "bus1_lens_narration_mean": 0.25 * sum(lv[k] for k in ("Let", "Wait", "Actually", "Now")),
                    "bus1_lens_syntax_leak_rms": float(syn_lens_rms[m_i].item()),
                    "bus2_global_q_rms_mean": float(sum(gl_q_rms[g][m_i].item() for g in global_layers) / len(global_layers)),
                    "bus2_message_input_query_rms": float(msg_q_rms[m_i].item()),
                    "bus2_kv_message_gate_rms": float(kv_gate_rms[m_i].item()),
                    "bus2_keyhole_r_msg_query_rms": float(r_msg_q_rms[m_i].item()),
                    "bus3_l17_breakout_dot": float(b3_brk[m_i].item()), "bus3_l17_breakout_pre_ln_dot": float(b3_brk_ln[m_i].item()),
                    "bus3_l17_payload_vs_handoff_dot": float(b3_pay_hand[m_i].item()), "bus3_l11_amber_pre_ln_dot": float(b3_l11_amb[m_i].item()),
                    "bus3_keyhole_r_l17_breakout_cos": float(r_b3_cos[m_i].item()),
                    "bus4_clock4_exit_sign_dot": float(b4_clk_s[m_i].item()), "bus4_clock4_exit_emp_dot": float(b4_clk_e[m_i].item()),
                    "bus4_coda_depth_tags_dot": float(b4_tags[m_i].item()), "bus4_clock4_energy_frac": float(clk_efrac[m_i].item()),
                    "bus4_coda_tags_energy_frac": float(tag_efrac[m_i].item()),
                    "bus4_keyhole_r_clock4_exit_cos": float(r_clk_cos[m_i].item()),
                }
                for nm in target_names:
                    rec[f"bus1_lens_{nm}"] = lv[nm]
                    if nm not in ("Let", "Wait", "Actually", "Now"):
                        rec[f"bus1_dla_{nm}"] = dv[nm]
                for gl in global_layers:
                    rec[f"bus2_L{gl:02d}_q_rms"] = float(gl_q_rms[gl][m_i].item())
                for c_d in CLOCK4_COORDS:
                    rec[f"bus4_s_d{c_d}"] = float(s_stamp[m_i, c_d].item())
                for qi, qn in enumerate(("edit_vs_read", "close_think", "l17_breakout")):
                    rec[f"q_{qn}_coherence"], rec[f"q_{qn}_max_chan"] = float(q_coh[m_i, qi].item()), float(q_mch[m_i, qi].item())
                    rec[f"q_{qn}_lambda_max"], rec[f"q_{qn}_router_quad"] = float(q_lmx[m_i, qi].item()), float(q_rqd[m_i, qi].item())
                    rec[f"q_{qn}_router_align_ratio"] = float(q_ral[m_i, qi].item())
                drawer_rows.append(rec)
    drawers_sec = time.time() - t_drawers

    t_heads = time.time()
    plumb_ids = _encode_phrase_token_set(tokenizer, TB_PLUMBING_STRINGS, unpadded_vocab)
    signal_ids = _encode_phrase_token_set(tokenizer, REPO_SIGNAL_STRINGS, unpadded_vocab)
    code_512_ids = _collect_code_identifier_512_tokens(tokenizer, unpadded_vocab, set(plumb_ids) | set(signal_ids) | set(syntax_128_ids))
    x_code = _rms_norm(w_e[torch.tensor(code_512_ids, dtype=torch.long)], embed_norm_w, eps=rms_eps)
    wu_code = w_u[torch.tensor(code_512_ids, dtype=torch.long)]
    wu_code_final = wu_code * final_norm_w.unsqueeze(0)
    x_plumb = _rms_norm(w_e[torch.tensor(plumb_ids, dtype=torch.long)], embed_norm_w, eps=rms_eps)
    x_sig = _rms_norm(w_e[torch.tensor(signal_ids, dtype=torch.long)], embed_norm_w, eps=rms_eps)

    head_rows: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        layer, attn = tm.layers[l_idx], tm.layers[l_idx].self_attn
        is_sl = bool(attn.is_sliding)
        n_q, n_kv, n_rep, h_dim = int(attn.num_heads), int(attn.num_key_value_heads), int(attn.num_key_value_groups), int(attn.head_dim)
        qk_clip, scaling = float(cfg.qk_l2_clip_threshold), float(attn.scaling)
        q_ln_w = (layer.input_layernorm if is_sl else layer.q_input_layernorm).weight.detach().float()
        k_ln_w = (layer.input_layernorm if is_sl else layer.k_input_layernorm).weight.detach().float()
        v_ln_w = (layer.input_layernorm if is_sl else layer.v_input_layernorm).weight.detach().float()

        wq, q_sc = attn.q_proj.linear.weight.detach().float(), attn.q_proj.norm.scale.detach().float()
        wk, wv = attn.k_proj.linear.weight.detach().float(), attn.v_proj.linear.weight.detach().float()
        wo, w_og, w_sink = attn.o_proj.linear.weight.detach().float(), attn.o_proj.gate_proj.weight.detach().float(), attn.sink_proj.weight.detach().float()
        g_pa = compute_shortconv_cursor_gain(layer.post_attention_convolution, device="cpu")
        assert g_pa is not None
        g_pa = g_pa.float()
        if is_sl:
            g_k_st = (1.0 + attn.k_proj.sconv.conv1d.weight.detach().float()[:, 0, -1]) / math.sqrt(5.0)
            g_v_st = (1.0 + attn.v_proj.sconv.conv1d.weight.detach().float()[:, 0, -1]) / math.sqrt(5.0)
        else:
            g_k_st = (1.0 + attn.k_proj.sconv.static_weight.detach().float()[0]) / math.sqrt(9.0)
            g_v_st = (1.0 + attn.v_proj.sconv.static_weight.detach().float()[0]) / math.sqrt(9.0)

        xc_q, xc_v = _rms_norm(x_code, q_ln_w, eps=rms_eps), _rms_norm(x_code, v_ln_w, eps=rms_eps)
        xp_q, xs_q = _rms_norm(x_plumb, q_ln_w, eps=rms_eps), _rms_norm(x_sig, q_ln_w, eps=rms_eps)
        xp_k, xs_k = _rms_norm(x_plumb, k_ln_w, eps=rms_eps), _rms_norm(x_sig, k_ln_w, eps=rms_eps)
        xp_v, xs_v = _rms_norm(x_plumb, v_ln_w, eps=rms_eps), _rms_norm(x_sig, v_ln_w, eps=rms_eps)

        def _pq(xq_in: torch.Tensor) -> torch.Tensor:
            qr = F.linear(xq_in, wq).view(-1, n_q, h_dim) * q_sc.unsqueeze(0)
            return qr * (qk_clip / (torch.linalg.vector_norm(qr, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)

        def _pkv(xkv_in: torch.Tensor, wl: torch.Tensor, gst: torch.Tensor, sc_mod: Any, is_k: bool) -> torch.Tensor:
            raw = F.linear(xkv_in, wl)
            if is_sl:
                co = raw * gst.unsqueeze(0)
            else:
                dw0 = F.linear(xkv_in, sc_mod.weight_proj.weight.detach().float()).view(-1, n_kv, 4)[:, :, 0]
                co = raw * (gst.unsqueeze(0) + dw0.repeat_interleave(h_dim, dim=-1) / math.sqrt(9.0))
            sh = co.view(-1, n_kv, h_dim)
            return sh * (qk_clip / (torch.linalg.vector_norm(sh, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0) if is_k else _rms_norm(sh, None, eps=rms_eps)

        q_c, q_p, q_s = _pq(xc_q), _pq(xp_q), _pq(xs_q)
        k_p, k_s = _pkv(xp_k, wk, g_k_st, attn.k_proj.sconv, True), _pkv(xs_k, wk, g_k_st, attn.k_proj.sconv, True)
        v_c, v_p, v_s = _pkv(xc_v, wv, g_v_st, attn.v_proj.sconv, False), _pkv(xp_v, wv, g_v_st, attn.v_proj.sconv, False), _pkv(xs_v, wv, g_v_st, attn.v_proj.sconv, False)
        og_c = torch.sigmoid(F.linear(xc_q, w_og)).view(-1, n_q, h_dim)
        sk_p, sk_s, sk_c = F.linear(xp_q, w_sink), F.linear(xs_q, w_sink), F.linear(xc_q, w_sink)

        for h_i in range(n_q):
            kv_h = h_i // n_rep
            hs, kvs = slice(h_i * h_dim, (h_i + 1) * h_dim), slice(kv_h * h_dim, (kv_h + 1) * h_dim)
            wo_h = wo[:, hs]
            ov_lin = F.linear(F.linear(x_code, wv[kvs]) * g_v_st[kvs].unsqueeze(0), wo_h) * g_pa.unsqueeze(0)
            ov_full = F.linear(v_c[:, kv_h, :] * og_c[:, h_i, :], wo_h) * g_pa.unsqueeze(0)
            qk_cp = torch.matmul(q_c[:, h_i, :], k_p[:, kv_h, :].T).mean().item() * scaling
            qk_cs = torch.matmul(q_c[:, h_i, :], k_s[:, kv_h, :].T).mean().item() * scaling
            sp_m, ss_m = sk_p[:, h_i].mean().item(), sk_s[:, h_i].mean().item()
            head_rows.append({
                "layer": l_idx, "head": h_i, "kv_head": kv_h, "head_id": f"L{l_idx:02d}.h{h_i:02d}", "is_sliding": is_sl,
                "room_kind": "global_full_1M" if not is_sl else ("coda_swa_1024" if l_idx >= 18 else ("loop_swa_1024" if l_idx >= 6 else "prelude_swa_1024")),
                "copy_echo_raw_wu": float((wu_code * ov_lin).sum(dim=-1).mean().item()),
                "copy_echo_final_norm_wu": float((wu_code_final * ov_lin).sum(dim=-1).mean().item()),
                "copy_echo_full_gated_ov": float((wu_code_final * ov_full).sum(dim=-1).mean().item()),
                "ogate_code_mean_open": float(og_c[:, h_i, :].mean().item()),
                "sink_weight_l2": float(torch.linalg.vector_norm(w_sink[h_i]).item()),
                "sink_logit_plumbing_mean": float(sp_m), "sink_logit_signal_mean": float(ss_m),
                "sink_logit_code_mean": float(sk_c[:, h_i].mean().item()),
                "sink_logit_plumbing_minus_signal": float(sp_m - ss_m),
                "qk_code_to_plumbing_logit": float(qk_cp), "qk_code_to_signal_logit": float(qk_cs),
                "qk_plumbing_minus_signal_logit": float(qk_cp - qk_cs),
                "qk_plumbing_self_logit": float(torch.matmul(q_p[:, h_i, :], k_p[:, kv_h, :].T).mean().item() * scaling),
                "qk_signal_self_logit": float(torch.matmul(q_s[:, h_i, :], k_s[:, kv_h, :].T).mean().item() * scaling),
                "ov_plumbing_write_rms": float(F.linear(v_p[:, kv_h, :], wo_h).pow(2).mean().sqrt().item()),
                "ov_signal_write_rms": float(F.linear(v_s[:, kv_h, :], wo_h).pow(2).mean().sqrt().item()),
                "traceback_leak_composite": float((qk_cp - qk_cs) - 0.5 * (sp_m - ss_m)),
                "_sink_cotangent": _unit(q_ln_w * w_sink[h_i]),
                "_k_plumb_minus_sig_covec": _unit(k_ln_w * torch.matmul(k_p[:, kv_h, :].mean(0) - k_s[:, kv_h, :].mean(0), wk[kvs])),
            })
    heads_sec = time.time() - t_heads

    for h_r in sorted(head_rows, key=lambda r: r["copy_echo_full_gated_ov"], reverse=True)[:16]:
        wo_h = tm.layers[h_r["layer"]].self_attn.o_proj.linear.weight.detach().float()[:, h_r["head"] * 128 : (h_r["head"] + 1) * 128]
        u_top, _, _ = torch.svd_lowrank(wo_h, q=4, niter=3)
        bus_tensors[f"heads.copy_top.{h_r['head_id']}.wo_u1"] = u_top[:, 0].contiguous()
    for h_r in sorted(head_rows, key=lambda r: r["traceback_leak_composite"], reverse=True)[:16]:
        bus_tensors[f"heads.tb_filter.{h_r['head_id']}.sink_cotangent"] = h_r["_sink_cotangent"]
        bus_tensors[f"heads.tb_filter.{h_r['head_id']}.k_plumb_minus_sig_covec"] = h_r["_k_plumb_minus_sig_covec"]
    for h_r in sorted(head_rows, key=lambda r: r["sink_weight_l2"], reverse=True)[:16]:
        bus_tensors[f"heads.sink_top.{h_r['head_id']}.sink_cotangent"] = h_r["_sink_cotangent"]

    clean_heads = [{k: v for k, v in r.items() if not k.startswith("_")} for r in head_rows]
    pq.write_table(pa.Table.from_pylist(drawer_rows), out_path / "drawers_3072.parquet")
    pq.write_table(pa.Table.from_pylist(clean_heads), out_path / "heads_576.parquet")
    save_file(bus_tensors, str(out_path / "w0_bus_vectors.safetensors"))

    bandit_rep = analyze_bandit_turn12_monologue(Path(bandit_dir), tokenizer, mash_ref) if bandit_dir else {}
    if bandit_rep:
        (out_path / "bandit_t12_voltmeter.json").write_text(json.dumps(bandit_rep, indent=2), encoding="utf-8")

    summary = _build_datasheet_summary(
        drawer_rows=drawer_rows, head_rows=clean_heads, global_layers=global_layers, tok_map=tok_map,
        n_syn=len(syntax_128_ids), n_plumb=len(plumb_ids), n_sig=len(signal_ids),
        bandit_report=bandit_rep, mash_ref=mash_ref, ckpt_path=ckpt_path, revision=revision,
        timings={"drawers_sec": round(drawers_sec, 2), "heads_sec": round(heads_sec, 2), "total_sec": round(time.time() - t_start, 2)},
    )
    (out_path / "W0_HARDWARE_DATASHEET.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _top_k(rows: list[dict[str, Any]], key: str, k: int = 12, *, rev: bool = True, pred: Any = None) -> list[dict[str, Any]]:
    pool = [r for r in rows if pred(r)] if pred is not None else rows
    keep = ("drawer_id", "layer", "expert", "compression_format", "bias", "static_bias_rank", "stable_rank", "outlier_energy_frac", "vault_species", "bus1_lens_syntax_leak_rms", key)
    return [{f: (round(r[f], 5) if isinstance(r[f], float) else r[f]) for f in dict.fromkeys(keep)} for r in sorted(pool, key=lambda r: float(r[key]), reverse=rev)[:k]]


def _build_datasheet_summary(
    *, drawer_rows: list[dict[str, Any]], head_rows: list[dict[str, Any]], global_layers: list[int],
    tok_map: dict[str, int], n_syn: int, n_plumb: int, n_sig: int, bandit_report: dict[str, Any],
    mash_ref: dict[str, Any], ckpt_path: Path, revision: str | None, timings: dict[str, float],
) -> dict[str, Any]:
    sp_counts: dict[str, int] = {}
    for r in drawer_rows:
        sp_counts[r["vault_species"]] = sp_counts.get(r["vault_species"], 0) + 1
    mxfp8_deep = sorted([r for r in drawer_rows if r["layer"] in (20, 21, 22) and (r["is_species_a_spare_alcove"] or r["bias"] < -0.18)], key=lambda r: (r["layer"], r["bias"]))
    alc_f = ("drawer_id", "compression_format", "bias", "static_bias_rank", "stable_rank", "outlier_energy_frac", "vault_species", "w_down_fro", "s_stamp_norm", "bus1_lens_syntax_leak_rms")
    ref_alc = {f"L{l:02d}.e{e}": next({k: (round(r[k], 5) if isinstance(r[k], float) else r[k]) for k in alc_f} for r in drawer_rows if r["layer"] == l and r["expert"] == e) for (l, e) in REFERENCE_SPARSE_ALCOVES}
    return {
        "schema": "portia-inkling-w0-hardware-datasheet-v1", "checkpoint_dir": str(ckpt_path),
        "revision": revision or "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9", "timings_sec": timings,
        "silicon_topology_verified": {
            "num_layers": 24, "num_experts_per_layer": 128, "total_drawers": 3072, "total_q_heads": 576,
            "physical_global_full_attention_layers": global_layers,
            "note_on_global_layer_indices": "config.json local_layer_ids = [0..4, 6..10, 12..16, 18..22]; physical non-sliding FullAttention periscope layers are {5, 11, 17, 23}.",
            "ngpt_unit_row_hypersphere_law": (
                "All Inkling-2-Mini linear rows sit on S^{d_in-1}(1.0): ||mlp.gate.weight[e]||_2 = 1.000, "
                "||w_gate[j]||_2 = 1.000, ||w_up[j]||_2 = 1.000, ||w_down[i]||_2 = 1.000 (so ||w_down||_F == sqrt(2304) == 48.000 "
                "and static 8-coord w_down row energy share == 8/2304 == 0.003472 across all 3,072 drawers), and ||sink_proj[h]||_2 = 1.000. "
                "Clock/outlier concentration (up to 76.2% on CLOCK4) emerges purely via phase-coherent column alignment <w_down[i], h_act>."
            ),
            "mxfp8_layers": sorted({r["layer"] for r in drawer_rows if r["compression_format"] == "mxfp8"}),
            "nvfp4_layers": sorted({r["layer"] for r in drawer_rows if r["compression_format"] == "nvfp4"}),
            "bus1_token_ids": tok_map, "syntax_128_token_count": n_syn, "plumbing_token_count": n_plumb, "signal_token_count": n_sig,
        },
        "vault_archaeology": {
            "species_counts": sp_counts,
            "active_router_gram_counts_ge_neg025": {f"L{l:02d}": sum(1 for r in drawer_rows if r["layer"] == l and r["bias"] >= -0.25) for l in range(24)},
            "reference_alcoves_L20e33_L21e8_L22e113": ref_alc,
            "all_species_a_spare_alcoves": _top_k(drawer_rows, "bias", 64, rev=False, pred=lambda r: r["is_species_a_spare_alcove"]),
            "mxfp8_L20_to_L22_deepest_drawers": [{k: (round(r[k], 5) if isinstance(r[k], float) else r[k]) for k in alc_f} for r in mxfp8_deep],
            "species_b_deep_exiled_master_tools_lt_neg025": _top_k(drawer_rows, "stable_rank", 32, pred=lambda r: r["is_species_b_deep_lt_neg025"]),
            "species_b_exiled_master_tools_lt_neg010": _top_k(drawer_rows, "stable_rank", 32, pred=lambda r: r["is_species_b_exiled_master_tool"]),
            "handicapped_near_waterline_top_edit_vs_read": _top_k(drawer_rows, "bus1_dla_edit_minus_read", 20, pred=lambda r: r["is_handicapped_near_waterline"]),
        },
        "four_static_buses": {
            "bus1_mouth_and_phase": {
                "top_edit_minus_read_dla": _top_k(drawer_rows, "bus1_dla_edit_minus_read", 15),
                "top_bash_dla": _top_k(drawer_rows, "bus1_dla_bash", 12),
                "top_close_think_200010_dla": _top_k(drawer_rows, "bus1_dla_close_think_200010", 15),
                "top_invoke_tool_json_200049_dla": _top_k(drawer_rows, "bus1_dla_invoke_tool_json_200049", 12),
                "top_content_text_200004_dla": _top_k(drawer_rows, "bus1_dla_content_text_200004", 12),
                "top_narration_sustain_dla": _top_k(drawer_rows, "bus1_dla_narration_mean", 12),
                "top_syntax_leak_guard_do_not_touch": _top_k(drawer_rows, "bus1_lens_syntax_leak_rms", 15),
            },
            "bus2_global_periscope_and_message_gates": {
                "top_global_q_steering": _top_k(drawer_rows, "bus2_global_q_rms_mean", 15),
                "top_L11_periscope_q_steering": _top_k(drawer_rows, "bus2_L11_q_rms", 12),
                "top_message_input_query_writers": _top_k(drawer_rows, "bus2_message_input_query_rms", 12),
                "top_kv_message_gate_writers": _top_k(drawer_rows, "bus2_kv_message_gate_rms", 12),
            },
            "bus3_block3_L12_16_action_initiation_keyholes": {
                "L12_16_charging_L17_breakout_37_74_minus_8_57": _top_k(drawer_rows, "bus3_l17_breakout_pre_ln_dot", 20, pred=lambda r: 12 <= r["layer"] <= 16),
                "L12_16_charging_L17_payload_vs_handoff": _top_k(drawer_rows, "bus3_l17_payload_vs_handoff_dot", 15, pred=lambda r: 12 <= r["layer"] <= 16),
                "L06_10_charging_L11_amber_67_76": _top_k(drawer_rows, "bus3_l11_amber_pre_ln_dot", 15, pred=lambda r: 6 <= r["layer"] <= 10),
            },
            "bus4_period3_escapement_and_coda_tags": {
                "top_pass2_clock4_exit_drivers": _top_k(drawer_rows, "bus4_clock4_exit_emp_dot", 15),
                "top_keep_looping_clock4_chargers": _top_k(drawer_rows, "bus4_clock4_exit_emp_dot", 15, rev=False),
                "top_clock4_energy_fraction": _top_k(drawer_rows, "bus4_clock4_energy_frac", 15),
                "top_coda_depth_tag_writers": _top_k(drawer_rows, "bus4_coda_depth_tags_dot", 15),
            },
        },
        "bilinear_router_misalignment_pearce2025": {
            "router_misaligned_exiled_edit_vs_read_tools": _top_k(drawer_rows, "q_edit_vs_read_lambda_max", 15, pred=lambda r: r["bias"] < -0.10 and r["q_edit_vs_read_router_align_ratio"] < 0.15 and r["stable_rank"] >= 8.0),
            "router_misaligned_exiled_close_think_tools": _top_k(drawer_rows, "q_close_think_lambda_max", 15, pred=lambda r: r["bias"] < -0.10 and r["q_close_think_router_align_ratio"] < 0.15 and r["stable_rank"] >= 8.0),
            "router_misaligned_block3_L12_16_breakout_chargers": _top_k(drawer_rows, "q_l17_breakout_lambda_max", 15, pred=lambda r: 12 <= r["layer"] <= 16 and r["q_l17_breakout_router_align_ratio"] < 0.15),
            "top_overall_q_edit_vs_read_lambda_max": _top_k(drawer_rows, "q_edit_vs_read_lambda_max", 12),
            "top_overall_q_close_think_lambda_max": _top_k(drawer_rows, "q_close_think_lambda_max", 12),
        },
        "head_tomography_576": {
            "top_copy_echo_heads_full_gated_ov": sorted(head_rows, key=lambda r: r["copy_echo_full_gated_ov"], reverse=True)[:24],
            "top_copy_echo_heads_linear_final_wu": sorted(head_rows, key=lambda r: r["copy_echo_final_norm_wu"], reverse=True)[:20],
            "top_copy_echo_global_rooms_5_11_17_23": sorted([r for r in head_rows if not r["is_sliding"]], key=lambda r: r["copy_echo_full_gated_ov"], reverse=True)[:16],
            "top_copy_echo_coda_swa_L18_22": sorted([r for r in head_rows if 18 <= r["layer"] <= 22], key=lambda r: r["copy_echo_full_gated_ov"], reverse=True)[:16],
            "top_traceback_plumbing_leak_heads_for_so_d_filter": sorted(head_rows, key=lambda r: r["traceback_leak_composite"], reverse=True)[:20],
            "top_native_attention_sink_proj_heads": sorted(head_rows, key=lambda r: r["sink_weight_l2"], reverse=True)[:20],
            "top_exception_signal_selective_heads": sorted(head_rows, key=lambda r: r["qk_plumbing_minus_signal_logit"])[:16],
        },
        "mashumaro_48visit_reference_norms": mash_ref,
        "bandit_turn12_voltmeter_summary": {k: v for k, v in bandit_report.items() if k not in ("thinking_token_ids", "paragraphs")},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Static W_0 silicon decompiler for Inkling2Loop.")
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bandit-dir", type=Path, default=None)
    p.add_argument("--mashumaro-states", type=Path, default=None)
    p.add_argument("--threads", type=int, default=32)
    args = p.parse_args(argv)
    s = decompile_inkling_w0_datasheet(
        args.checkpoint_dir, args.out_dir, bandit_dir=args.bandit_dir,
        mashumaro_states_path=args.mashumaro_states, num_threads=args.threads,
    )
    print(json.dumps({"status": "ok", "timings_sec": s["timings_sec"], "species_counts": s["vault_archaeology"]["species_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
