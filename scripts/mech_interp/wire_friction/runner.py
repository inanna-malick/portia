"""Multi-format transcript loader, single-pass forward profiler, & CLI (`runner.py`)."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from portia_schemas.sql_modes import MODE_LABEL_PATTERN, MODE_WIRE

from .. import wire_friction as _pkg
from .plates import WireFrictionWarning, build_warnings_for_episode

_CHATML_BLOCK_RE = re.compile(
    r"<\|im_start\|>(?P<role>system|user|assistant)\n(?P<body>.*?)<\|im_end\|>\n?",
    re.DOTALL,
)
_LEADING_FRAMING_RE = re.compile(
    rf"^(?:\s|<\|im_start\|>|assistant|<think>.*?</think>|\[MODE: (?:{MODE_LABEL_PATTERN})\]|Plan:[^\n]*\n|<sql>|<result>|<to_user>)+",
    re.DOTALL,
)
_TRAILING_FRAMING_RE = re.compile(r"(?:\s|</sql>|</result>|</to_user>|<\|im_end\|>)+$", re.DOTALL)


@dataclass
class TranscriptSpan:
    span_id: str
    label: str
    kind: str  # "prompt" | "observation" | "action" | "context" | "terminal_commit"
    text: str
    tok_lo: int = 0
    tok_hi: int = 0
    target_token: Optional[str] = None
    foil_token: Optional[str] = None
    def to_dict(self) -> Dict[str, Any]: return asdict(self)

@dataclass
class DecisionCursorSpec:
    cursor_id: str
    span_id: str
    cursor_tok_idx: int
    target_tok_id: int
    foil_tok_id: int
    target_token: str
    foil_token: str
    evaluate_washout: bool = True

@dataclass
class TranscriptEpisode:
    episode_id: str
    spans: List[TranscriptSpan] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _is_tool_response_body(body: str) -> bool:
    body = body.strip()
    return body.startswith("<tool_response>") and body.endswith("</tool_response>")


def _normalize_span_kind(raw_kind: str, text: str = "") -> str:
    k = str(raw_kind or "").strip().lower()
    if k in ("prompt", "user", "user_prompt", "goal", "question", "task"):
        return "prompt"
    if k in ("observation", "obs", "tool_obs", "tool_response", "probe_obs", "read_obs", "write_obs", "schema", "rows"):
        return "observation"
    if k in ("terminal_commit", "commit_cursor"):
        return "terminal_commit"
    if k in ("action", "assistant", "payload", "generated", "sql", "result", "edit", "patch", "plan", "orient", "cursor", "decision"):
        return "action"
    if k in ("context", "system", "tool_decl", "tools", "framing", "ancestor"):
        return "context"
    block = _CHATML_BLOCK_RE.fullmatch(text)
    if block:
        return "observation" if block.group("role") == "user" and _is_tool_response_body(block.group("body")) else "context"
    return "observation" if _is_tool_response_body(text) else "context"


def _segment_chatml_wire_into_spans(wire_text: str, ep_prefix: str = "ep0") -> List[TranscriptSpan]:
    matches = list(_CHATML_BLOCK_RE.finditer(wire_text))
    if not matches:
        return [TranscriptSpan(f"{ep_prefix}_s0", "wire_body", "action", wire_text)]
    spans: List[TranscriptSpan] = []
    obs_idx = 0
    act_idx = 0
    for m in matches:
        role, full_chunk, body = m.group("role"), m.group(0), m.group("body")
        if role == "system":
            spans.append(TranscriptSpan(f"{ep_prefix}_sys", "system_header", "context", full_chunk))
        elif role == "user":
            if _is_tool_response_body(body):
                spans.append(TranscriptSpan(f"{ep_prefix}_obs{obs_idx}", f"tool_obs_{obs_idx}", "observation", full_chunk))
                obs_idx += 1
            elif not any(s.kind == "prompt" for s in spans):
                spans.append(TranscriptSpan(f"{ep_prefix}_prompt", "user_prompt", "prompt", full_chunk))
            else:
                spans.append(TranscriptSpan(f"{ep_prefix}_user{obs_idx}", f"user_turn_{obs_idx}", "context", full_chunk))
        else:
            spans.append(TranscriptSpan(f"{ep_prefix}_act{act_idx}", f"assistant_turn_{act_idx}", "action", full_chunk))
            act_idx += 1
    return spans


def _read_raw_records(transcript_path: Path) -> List[Dict[str, Any]]:
    raw_bytes = transcript_path.read_bytes()
    if transcript_path.name.endswith(".zst"):
        from wsm_notebooks.release_assets import decompress_zstd_bytes
        text = decompress_zstd_bytes(raw_bytes).decode("utf-8")
    else:
        text = raw_bytes.decode("utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        return [r for r in json.loads(stripped) if isinstance(r, dict)]
    try:
        lines = [json.loads(ln) for ln in stripped.splitlines() if ln.strip()]
        if len(lines) == 1 and isinstance(lines[0], dict) and isinstance(lines[0].get("episodes"), list):
            return [r for r in lines[0]["episodes"] if isinstance(r, dict)]
        return [r for r in lines if isinstance(r, dict)]
    except json.JSONDecodeError:
        obj = json.loads(stripped)
        if isinstance(obj, dict) and isinstance(obj.get("episodes"), list):
            return [r for r in obj["episodes"] if isinstance(r, dict)]
        return [obj] if isinstance(obj, dict) else []


def load_episodes_from_transcript(transcript_path: str | Path, *, max_episodes: int = 4) -> List[TranscriptEpisode]:
    """Parse multi-turn episodes from generic `spans` JSONL, `portia-sql` transcripts, or `portia-exo` `turns.jsonl`."""
    path = Path(transcript_path)
    records = _read_raw_records(path)
    if not records:
        raise ValueError(f"Transcript {path} contained 0 JSON records")

    # 1. `portia-cli --trace-jsonl` event stream
    if any(r.get("event") in ("task_start", "turn", "user_prompt_prefilled") for r in records):
        episodes: List[TranscriptEpisode] = []
        cur_ep: Optional[TranscriptEpisode] = None
        turn_i = 0
        for rec in records:
            ev = rec.get("event")
            if ev == "task_start":
                if cur_ep and cur_ep.spans:
                    episodes.append(cur_ep)
                    if len(episodes) >= max_episodes:
                        break
                eid = str(rec.get("task_id") or f"trace_ep{len(episodes)}")
                cur_ep = TranscriptEpisode(eid, [TranscriptSpan("prompt", "user_prompt", "prompt", f"<|im_start|>user\n{rec.get('prompt', '')}<|im_end|>\n")])
                turn_i = 0
            elif ev == "turn" and cur_ep is not None:
                act_txt = str(rec.get("full_wire_text") or "".join(s.get("text", "") for s in (rec.get("spans") or [])))
                if act_txt:
                    cur_ep.spans.append(TranscriptSpan(f"turn{turn_i}_act", f"turn_{turn_i}_action", "action", act_txt))
                obs_txt = str(rec.get("observation_wire") or (rec["observation_span"].get("text", "") if isinstance(rec.get("observation_span"), dict) else ""))
                if obs_txt:
                    cur_ep.spans.append(TranscriptSpan(f"turn{turn_i}_obs", f"turn_{turn_i}_obs", "observation", obs_txt))
                turn_i += 1
        if cur_ep and cur_ep.spans and len(episodes) < max_episodes:
            episodes.append(cur_ep)
        return episodes

    # 2. Generic `[{"spans": [{"label", "kind", "text", ...}]}]`
    if any(isinstance(r.get("spans"), list) for r in records):
        episodes = []
        for idx, rec in enumerate(records[:max_episodes]):
            eid = str(rec.get("episode_id") or rec.get("item_id") or rec.get("id") or f"ep_{idx}")
            sp_list = []
            for s_i, sp in enumerate(rec.get("spans") or []):
                if not isinstance(sp, dict) or not sp.get("text"):
                    continue
                txt = str(sp["text"])
                lbl = str(sp.get("label") or sp.get("span_id") or f"span_{s_i}")
                sid = str(sp.get("span_id") or lbl)
                sp_list.append(TranscriptSpan(sid, lbl, _normalize_span_kind(str(sp.get("kind") or "context"), txt), txt, target_token=sp.get("target_token"), foil_token=sp.get("foil_token")))
            if sp_list:
                episodes.append(TranscriptEpisode(eid, sp_list, metadata={k: v for k, v in rec.items() if k != "spans"}))
        return episodes

    # 3. `portia-exo` `turns.jsonl` / `turns_stream.jsonl` / `.episodes.jsonl`
    if any("channel" in r or "actor_turn_records" in r or ("status" in r and "episode" in r) for r in records):
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for idx, rec in enumerate(records):
            pkt = rec.get("episode") if isinstance(rec.get("episode"), dict) else rec
            if isinstance(pkt.get("actor_turn_records"), list):
                eid = str(pkt.get("episode_id") or pkt.get("attempt_id") or pkt.get("task_id") or f"exo_{idx}")
                grouped.setdefault(eid, []).extend([t for t in pkt["actor_turn_records"] if isinstance(t, dict)])
            else:
                eid = str(rec.get("episode_id") or rec.get("attempt_id") or rec.get("task_id") or "exo_ep0")
                grouped.setdefault(eid, []).append(rec)
        episodes = []
        for eid, turn_rows in list(grouped.items())[:max_episodes]:
            sp_list, prompt_added = [], False
            for t_i, tr in enumerate(turn_rows):
                if not prompt_added and tr.get("prompt"):
                    sp_list.append(TranscriptSpan("prompt", "task_prompt", "prompt", str(tr["prompt"]) + "\n"))
                    prompt_added = True
                ch = str(tr.get("channel") or "action")
                pay = str(tr.get("payload") or tr.get("payload_preview") or tr.get("action_text") or "")
                if pay:
                    sp_list.append(TranscriptSpan(f"t{t_i}_{ch}", f"turn{t_i}:{ch}", "action", pay + "\n"))
                obs = str(tr.get("observation") or tr.get("obs_preview") or tr.get("tool_output") or "")
                if obs:
                    sp_list.append(TranscriptSpan(f"t{t_i}_obs", f"turn{t_i}:obs", "observation", obs + "\n"))
            if sp_list:
                episodes.append(TranscriptEpisode(eid, sp_list))
        if episodes:
            return episodes

    # 4. `portia-sql` `eval_transcript_*.jsonl` (`CustodyTranscriptRow`, `nodes`/`turns`, or ChatML `wire_text`)
    episodes = []
    for idx, rec in enumerate(records[:max_episodes]):
        eid = str(rec.get("item_id") or rec.get("tree_id") or rec.get("episode_id") or f"sql_ep_{idx}")
        if isinstance(rec.get("nodes"), list) and rec["nodes"]:
            node = rec["nodes"][-1]
            sp_list = []
            up = str(node.get("user_prompt") or rec.get("user_prompt") or "")
            if up:
                sp_list.append(TranscriptSpan("prompt", "user_prompt", "prompt", f"<|im_start|>user\n{up}<|im_end|>\n"))
            for t_i, tr in enumerate(node.get("turns") or node.get("turn_events") or []):
                pay = str(tr.get("payload") or tr.get("sql") or tr.get("wire_text") or "")
                mode = str(tr.get("mode") or "Read")
                label = MODE_WIRE.get(mode, mode)
                if pay:
                    sp_list.append(TranscriptSpan(f"t{t_i}_{mode.lower()}", f"turn{t_i}:{label}", "action", pay + "\n"))
                obs = str(tr.get("observation") or tr.get("observation_wire") or "")
                if obs:
                    sp_list.append(TranscriptSpan(f"t{t_i}_obs", f"turn{t_i}:obs", "observation", obs + "\n"))
            if sp_list:
                episodes.append(TranscriptEpisode(eid, sp_list))
                continue
        wire = str(rec.get("wire_text") or "")
        if not wire and (rec.get("prompt_text") or rec.get("prompt") or rec.get("response_text")):
            p_txt = str(rec.get("prompt_text") or rec.get("prompt") or "")
            r_txt = str(rec.get("response_text") or "")
            if "<|im_start|>" in (p_txt + r_txt):
                wire = p_txt + r_txt
            else:
                sp_pair = ([TranscriptSpan("prompt", "prompt", "prompt", p_txt)] if p_txt else []) + (
                    [TranscriptSpan("response", "response", "action", r_txt)] if r_txt else []
                )
                if sp_pair:
                    episodes.append(TranscriptEpisode(eid, sp_pair))
                    continue
        if wire:
            episodes.append(TranscriptEpisode(eid, _segment_chatml_wire_into_spans(wire, eid)))
    return episodes


def _resolve_tok_id(tokenizer: Any, spec: str, vocab_sz: int) -> int:
    s = str(spec).strip()
    if s.startswith("tok:") and s[4:].isdigit():
        return max(0, min(int(s[4:]), vocab_sz - 1))
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if isinstance(vocab, dict) and s in vocab:
        return max(0, min(int(vocab[s]), vocab_sz - 1))
    for cand in (s, f" {s}"):
        ids = tokenizer.encode(cand, add_special_tokens=False)
        if ids:
            return max(0, min(int(ids[0]), vocab_sz - 1))
    return 0

def _payload_tok_bounds(sp: TranscriptSpan, tokenizer: Any, span_ids: Sequence[int]) -> Tuple[int, int]:
    if not span_ids:
        return sp.tok_lo, sp.tok_hi
    m_pre = _LEADING_FRAMING_RE.match(sp.text)
    char_lo = m_pre.end() if (m_pre and 0 < m_pre.end() < len(sp.text)) else 0
    m_post = _TRAILING_FRAMING_RE.search(sp.text, char_lo)
    char_hi = m_post.start() if (m_post and m_post.start() > char_lo) else len(sp.text)
    lo_off = len(tokenizer.encode(sp.text[:char_lo], add_special_tokens=False)) if char_lo > 0 else 0
    if char_hi < len(sp.text):
        tail_ids = tokenizer.encode(sp.text[char_hi:], add_special_tokens=False)
        hi_off = max(lo_off + 1, len(span_ids) - len(tail_ids))
    else:
        hi_off = len(span_ids)
    lo_off = max(0, min(lo_off, len(span_ids) - 1))
    hi_off = max(lo_off + 1, min(hi_off, len(span_ids)))
    return sp.tok_lo + lo_off, sp.tok_lo + hi_off


def profile_episode_wire_friction(
    model: torch.nn.Module,
    tokenizer: Any,
    episode: TranscriptEpisode,
    *,
    swa_window: Optional[int] = None,
    explicit_target_token: Optional[str] = None,
    explicit_foil_token: Optional[str] = None,
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    """Run one forward+backward pass (`batch_size=1`) and execute all 5 `H = 0` friction detectors."""
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    lm = _pkg._unwrap_language_model(model)
    cfg = _pkg._resolve_language_config(model)
    final_norm_mod = getattr(lm, "norm", None) or getattr(getattr(model, "model", None), "norm", None) or getattr(model, "norm", None)
    embed_mod = _pkg._locate_embed_and_lm_head(model)[0]
    w_u, gamma_final = _pkg._get_unembedding_and_final_norm(model)
    vocab_sz = int(w_u.shape[0])

    tok_ids_all: List[int] = []
    span_token_lists: List[Tuple[TranscriptSpan, List[int]]] = []
    for sp in episode.spans:
        ids = tokenizer.encode(sp.text, add_special_tokens=False)
        if not ids:
            continue
        if len(tok_ids_all) + len(ids) > max_tokens:
            ids = ids[: max(0, max_tokens - len(tok_ids_all))]
            if not ids:
                break
        sp_copy = TranscriptSpan(sp.span_id, sp.label, sp.kind, sp.text, len(tok_ids_all), len(tok_ids_all) + len(ids), sp.target_token, sp.foil_token)
        tok_ids_all.extend(int(t) for t in ids)
        span_token_lists.append((sp_copy, [int(t) for t in ids]))

    if len(tok_ids_all) < 2:
        raise ValueError(f"Episode {episode.episode_id!r} has fewer than 2 tokens after tokenization")

    spans = [sp for sp, _ in span_token_lists]
    T = len(tok_ids_all)
    decoded_tokens = [tokenizer.decode([tid]) for tid in tok_ids_all]
    deltanet_layer_mods = [(i, b.linear_attn) for i, b in enumerate(layers) if hasattr(b, "linear_attn")]
    full_gqa_layers = [i for i, b in enumerate(layers) if hasattr(b, "self_attn") and not hasattr(b, "linear_attn")]

    dn_inputs_by_layer: Dict[int, torch.Tensor] = {}
    sa_inputs_by_layer: Dict[int, Tuple[torch.Tensor, Any]] = {}
    raw_layer_outputs: List[Optional[torch.Tensor]] = [None] * len(layers)

    handles = []
    input_tensor = torch.tensor([tok_ids_all], dtype=torch.long, device=device)
    try:
        for l_idx, blk in enumerate(layers):
            if hasattr(blk, "linear_attn"):
                def _make_dn_pre(li: int):
                    def _pre(_mod, args, kwargs):
                        dn_inputs_by_layer[li] = (args[0] if args else kwargs["hidden_states"]).detach().cpu()
                    return _pre
                handles.append(blk.linear_attn.register_forward_pre_hook(_make_dn_pre(l_idx), with_kwargs=True))
            elif hasattr(blk, "self_attn"):
                def _make_sa_pre(li: int):
                    def _pre(_mod, args, kwargs):
                        h_in = args[0] if args else kwargs["hidden_states"]
                        pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
                        pos_det = (pos_emb[0].detach().cpu(), pos_emb[1].detach().cpu()) if isinstance(pos_emb, tuple) and len(pos_emb) >= 2 else None
                        sa_inputs_by_layer[li] = (h_in.detach().cpu(), pos_det)
                    return _pre
                handles.append(blk.self_attn.register_forward_pre_hook(_make_sa_pre(l_idx), with_kwargs=True))

            def _make_blk_out(li: int):
                def _post(_mod, _args, output):
                    raw_layer_outputs[li] = (output[0] if isinstance(output, tuple) else output).detach().cpu()
                return _post
            handles.append(blk.register_forward_hook(_make_blk_out(l_idx)))

        with torch.no_grad():
            out_ng = model(input_ids=input_tensor, use_cache=False)
            all_logits_det = out_ng.logits[0].detach().float().cpu()
            del out_ng
    finally:
        for h in handles:
            h.remove()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    first_obs_lo = min((sp.tok_lo for sp in spans if sp.kind == "observation"), default=0)
    payload_bounds_map: Dict[str, Tuple[int, int]] = {}
    cursor_specs: List[DecisionCursorSpec] = []
    for sp, s_ids in [(sp, ids) for sp, ids in span_token_lists if sp.kind in ("action", "terminal_commit")]:
        pay_lo, pay_hi = _payload_tok_bounds(sp, tokenizer, s_ids)
        payload_bounds_map[sp.span_id] = (pay_lo, pay_hi)
        t_cursor = min(T - 1, max(1, pay_lo)) - 1
        row_l = all_logits_det[t_cursor]
        t_over, f_over = sp.target_token or explicit_target_token, sp.foil_token or explicit_foil_token
        has_exp = bool(t_over and f_over)
        if has_exp:
            tgt_id, foil_id = _resolve_tok_id(tokenizer, str(t_over), vocab_sz), _resolve_tok_id(tokenizer, str(f_over), vocab_sz)
            if foil_id == tgt_id:
                foil_id = (tgt_id + 1) % vocab_sz
        else:
            top2 = torch.topk(row_l, k=min(2, vocab_sz)).indices.tolist()
            tgt_id, foil_id = int(top2[0]), (int(top2[1]) if len(top2) > 1 else (int(top2[0]) + 1) % vocab_sz)
        non_syn = sum(1 for tid in tok_ids_all[pay_lo:pay_hi] if decoded_tokens[pay_lo].strip() or tokenizer.decode([tid]).strip())
        eval_wo = has_exp or (sp.kind == "action" and (pay_hi - pay_lo) >= 2 and sp.tok_lo >= first_obs_lo and non_syn >= 2)
        cursor_specs.append(DecisionCursorSpec(f"cur_{sp.span_id}", sp.span_id, t_cursor, tgt_id, foil_id, tokenizer.decode([tgt_id]), tokenizer.decode([foil_id]), eval_wo))

    if not cursor_specs:
        t_cursor = T - 2 if T >= 2 else 0
        row_l = all_logits_det[t_cursor]
        if explicit_target_token and explicit_foil_token:
            tgt_id, foil_id = _resolve_tok_id(tokenizer, explicit_target_token, vocab_sz), _resolve_tok_id(tokenizer, explicit_foil_token, vocab_sz)
        else:
            top2 = torch.topk(row_l, k=min(2, vocab_sz)).indices.tolist()
            tgt_id, foil_id = int(top2[0]), (int(top2[1]) if len(top2) > 1 else 0)
        cursor_specs.append(DecisionCursorSpec("cur_tail", spans[-1].span_id, t_cursor, tgt_id, foil_id, tokenizer.decode([tgt_id]), tokenizer.decode([foil_id]), True))

    # Low-VRAM checkpointed AtP* backward pass (avoids materializing [1, T, V] logits under autograd)
    orig_fwds = [blk.forward for blk in layers]
    try:
        if device.type == "cuda":
            from torch.utils.checkpoint import checkpoint as _ckpt
            for blk, fn_orig in zip(layers, orig_fwds):
                blk.forward = (lambda f: (lambda *a, **kw: _ckpt(f, *a, use_reentrant=False, **kw)))(fn_orig)
        with torch.enable_grad():
            emb_det = embed_mod(input_tensor).detach()
            emb_var = emb_det.clone().requires_grad_(True)
            lm_out = lm(inputs_embeds=emb_var, use_cache=False)
            h_last = lm_out.last_hidden_state if hasattr(lm_out, "last_hidden_state") else lm_out[0]
            w_u_dev = w_u.to(device=device, dtype=torch.float32)
            m_total = torch.stack([torch.dot(h_last[0, c.cursor_tok_idx].float(), w_u_dev[c.target_tok_id] - w_u_dev[c.foil_tok_id]) for c in cursor_specs]).sum()
            m_total.backward()
            grad_e = emb_var.grad[0].detach().float()
            e_base = emb_det[0].float()
            token_atp_scores = (grad_e * (e_base - e_base.mean(dim=0, keepdim=True))).abs().sum(dim=-1).detach().cpu()
            del lm_out, h_last, w_u_dev, m_total, emb_var
            model.zero_grad(set_to_none=True)
    finally:
        for blk, fn_orig in zip(layers, orig_fwds):
            blk.forward = fn_orig
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // n_heads))
    kv_groups = max(1, n_heads // n_kv_heads)
    token_gqa_scores = torch.zeros(T, dtype=torch.float32)
    cursor_gqa_token_mass: Dict[int, torch.Tensor] = {}
    fallback_gqa_keys: List[torch.Tensor] = []

    with torch.no_grad():
        if not deltanet_layer_mods and full_gqa_layers:
            for l_gqa in full_gqa_layers[: min(4, len(full_gqa_layers))]:
                if l_gqa in sa_inputs_by_layer:
                    x_sa, _ = sa_inputs_by_layer[l_gqa]
                    sa_mod = layers[l_gqa].self_attn
                    k_proj = sa_mod.k_proj(x_sa.to(device)).view(1, T, n_kv_heads, head_dim)
                    k_norm = sa_mod.k_norm(k_proj) if getattr(sa_mod, "k_norm", None) is not None else k_proj
                    fallback_gqa_keys.append(k_norm[0].detach().float().cpu())

        sampled_gqa = full_gqa_layers[-min(3, len(full_gqa_layers)) :] if full_gqa_layers else []
        for c in cursor_specs:
            t_c = int(c.cursor_tok_idx)
            if t_c in cursor_gqa_token_mass:
                continue
            mass_c = torch.zeros(T, dtype=torch.float32)
            for l_gqa in sampled_gqa:
                if l_gqa not in sa_inputs_by_layer:
                    continue
                x_sa, pos_emb = sa_inputs_by_layer[l_gqa]
                pos_sub = (pos_emb[0][:, : t_c + 1, :].to(device), pos_emb[1][:, : t_c + 1, :].to(device)) if pos_emb is not None else None
                rec = _pkg.reconstruct_gqa_layer_head_writes(layers[l_gqa].self_attn, x_sa[:, : t_c + 1, :].to(device), pos_sub, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim, t=t_c, device=device)
                v_norms = torch.linalg.norm(rec["v_states"], dim=-1)
                for h_i in range(n_heads):
                    mass_c[: t_c + 1] += (rec["probs_per_head"][h_i] * v_norms[:, h_i // kv_groups]).detach().cpu()
            cursor_gqa_token_mass[t_c] = mass_c
            token_gqa_scores += mass_c

        action_los = [sp.tok_lo for sp in spans if sp.kind == "action"]
        max_cursor_gate = max(action_los) if action_los else max(c.cursor_tok_idx for c in cursor_specs)
        dead_weight_res = _pkg.compute_dead_weight_flamegraph(
            spans=spans, total_tokens=T, token_atp_scores=token_atp_scores,
            token_gqa_scores=token_gqa_scores, decoded_tokens=decoded_tokens, max_cursor_tok_idx=max_cursor_gate,
        )
        span_saliency_share = {dw.span_id: dw.saliency_pct / 100.0 for dw in dead_weight_res}
        eff_swa = swa_window if swa_window is not None else (int(getattr(cfg, "sliding_window")) if isinstance(getattr(cfg, "sliding_window", None), int) and int(getattr(cfg, "sliding_window")) > 0 else None)
        cache_thrash_res = _pkg.analyze_episode_cache_thrash(
            spans=spans, decoded_tokens=decoded_tokens, deltanet_layer_mods=deltanet_layer_mods,
            dn_inputs_by_layer=dn_inputs_by_layer, fallback_gqa_keys=fallback_gqa_keys,
        )
        swa_res = _pkg.compute_swa_eviction_casualties(
            spans=spans, decision_cursors=[(c.span_id, c.cursor_tok_idx) for c in cursor_specs],
            cursor_gqa_token_mass=cursor_gqa_token_mass, span_saliency_share=span_saliency_share, swa_window=eff_swa,
        )
        valid_layer_outs = [h for h in raw_layer_outputs if h is not None]
        washout_cursors = [c for c in cursor_specs if c.evaluate_washout] or cursor_specs[:1]
        washout_res = [
            _pkg.evaluate_decision_cursor_washout(
                cursor_id=c.cursor_id, span_id=c.span_id, cursor_tok_idx=c.cursor_tok_idx,
                target_tok_id=c.target_tok_id, foil_tok_id=c.foil_tok_id, target_token=c.target_token,
                foil_token=c.foil_token, raw_layer_outputs=valid_layer_outs, final_norm_mod=final_norm_mod,
                w_u=w_u, gamma_final=gamma_final, model=model, full_gqa_layers=full_gqa_layers,
                sa_inputs_by_layer=sa_inputs_by_layer, decoded_tokens=decoded_tokens, spans=spans,
            )
            for c in washout_cursors
        ]
        motor_res, causal_res = [], []
        for sp in spans:
            if sp.kind not in ("action", "terminal_commit"):
                continue
            pay_lo, pay_hi = payload_bounds_map.get(sp.span_id, (sp.tok_lo, sp.tok_hi))
            mt = _pkg.analyze_action_span_motor_tax(
                span_id=sp.span_id, label=sp.label, kind=sp.kind, tok_lo=pay_lo, tok_hi=pay_hi,
                token_ids=tok_ids_all, decoded_tokens=decoded_tokens, all_logits=all_logits_det,
            )
            motor_res.append(mt)
            sem_pairs = [
                (decoded_tokens[pay_lo + off], ent_b)
                for off, (is_syn, ent_b) in enumerate(zip(mt.token_is_syntax, mt.token_entropy_bits))
                if not is_syn and any(ch.isalnum() for ch in decoded_tokens[pay_lo + off])
            ]
            causal_res.append(_pkg.analyze_span_causal_order(
                span_id=sp.span_id, label=sp.label, kind=sp.kind,
                semantic_tokens=[p[0] for p in sem_pairs], semantic_entropies_bits=[p[1] for p in sem_pairs],
            ))

    warnings = build_warnings_for_episode(episode.episode_id, cache_thrash_res, swa_res, dead_weight_res, washout_res, motor_res, causal_res)
    return {
        "episode_id": episode.episode_id, "total_tokens": T, "swa_window_effective": eff_swa,
        "spans": [sp.to_dict() for sp in spans], "cache_thrash": [r.to_dict() for r in cache_thrash_res],
        "swa_evictions": [r.to_dict() for r in swa_res], "dead_weight": [r.to_dict() for r in dead_weight_res],
        "washout": [r.to_dict() for r in washout_res], "motor_tax": [r.to_dict() for r in motor_res],
        "causal_order": [r.to_dict() for r in causal_res], "warnings": warnings,
    }


def profile_transcript_wire_friction(
    model: torch.nn.Module, tokenizer: Any, transcript_path: str | Path, *,
    out_dir: str | Path, model_id: str = "unknown", swa_window: Optional[int] = None,
    target_token: Optional[str] = None, foil_token: Optional[str] = None,
    max_episodes: int = 4, max_tokens: int = 4096,
) -> Dict[str, Any]:
    """Profile up to `max_episodes` from `transcript_path` and emit `wire_friction_report.json` + `.png`."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes_from_transcript(transcript_path, max_episodes=max_episodes)
    layers = _pkg._get_layers(model)
    dn_layers = [i for i, b in enumerate(layers) if hasattr(b, "linear_attn")]
    gqa_layers = [i for i, b in enumerate(layers) if not hasattr(b, "linear_attn")]
    cfg = _pkg._resolve_language_config(model)
    auto_swa = swa_window if swa_window is not None else getattr(cfg, "sliding_window", None)

    ep_reports, all_warnings = [], []
    for ep in episodes:
        ep_res = profile_episode_wire_friction(
            model, tokenizer, ep, swa_window=swa_window,
            explicit_target_token=target_token, explicit_foil_token=foil_token, max_tokens=max_tokens,
        )
        all_warnings.extend(ep_res.pop("warnings"))
        ep_reports.append(ep_res)

    all_warnings.sort(key=lambda w: (0 if w.severity == "HIGH" else 1, -w.rank_score))
    public_warnings = [w.to_public_dict() for w in all_warnings]
    thrash_vals = [float(r["deltanet_thrash_ratio"]) for ep in ep_reports for r in ep["cache_thrash"] if r.get("deltanet_thrash_ratio") is not None]
    col_vals = [float(r["key_collision_density"]) for ep in ep_reports for r in ep["cache_thrash"]]
    bloat_vals = [float(r["effective_bloat_ratio"]) for ep in ep_reports for r in ep["dead_weight"] if r.get("has_downstream_cursor")]
    syn_nll_vals = [float(r["syntax_nll_bits_pct"]) for ep in ep_reports for r in ep["motor_tax"]]
    inv_vals = [float(r["inversion_ratio"]) for ep in ep_reports for r in ep["causal_order"]]

    report: Dict[str, Any] = {
        "schema_version": "portia-wire-friction-v1",
        "model_id": model_id,
        "transcript_path": str(Path(transcript_path)),
        "num_episodes_profiled": len(ep_reports),
        "architecture": {
            "topology": "hybrid_deltanet_gqa" if dn_layers else "pure_gqa",
            "num_layers": len(layers),
            "deltanet_layers": dn_layers,
            "full_gqa_layers": gqa_layers,
            "swa_window": int(auto_swa) if isinstance(auto_swa, int) and auto_swa > 0 else None,
        },
        "summary": {
            "total_tokens": sum(int(ep["total_tokens"]) for ep in ep_reports),
            "total_warnings": len(public_warnings),
            "high_warning_count": sum(1 for w in public_warnings if w["severity"] == "HIGH"),
            "med_warning_count": sum(1 for w in public_warnings if w["severity"] == "MED"),
            "max_deltanet_thrash_ratio": round(max(thrash_vals, default=0.0), 4),
            "max_key_collision_density": round(max(col_vals, default=0.0), 4),
            "max_bloat_ratio": round(max(bloat_vals, default=0.0), 4),
            "max_syntax_nll_bits_pct": round(max(syn_nll_vals, default=0.0), 4),
            "max_causal_inversion_ratio": round(max(inv_vals, default=0.0), 4),
        },
        "warnings": public_warnings,
        "episodes": ep_reports,
    }
    png_path = _pkg.render_wire_friction_flamegraph_card(report, out_p / "wire_friction_flamegraph.png")
    report["figure_path"] = str(png_path)
    json_path = out_p / "wire_friction_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_json_path"] = str(json_path)
    return report


def build_wire_friction_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="portia_mech_interp_workbench.py wire-friction",
        description="Automated Cognitive Wire-Friction Flamegraph & Cachegrind Profiler for (Weights x Wire)",
    )
    ap.add_argument("--transcript", required=True, help="Path to episode transcript (.jsonl / .json / .jsonl.zst)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base", help="HuggingFace model ID or local snapshot path")
    ap.add_argument("--out-dir", required=True, help="Output directory for wire_friction_report.json & wire_friction_flamegraph.png")
    ap.add_argument("--swa-window", type=int, default=None, help="Optional sliding-window attention horizon W (auto-detected if omitted)")
    ap.add_argument("--target-token", default="", help="Optional explicit target token for decision washout probes")
    ap.add_argument("--foil-token", default="", help="Optional explicit foil token for decision washout probes")
    ap.add_argument("--max-episodes", type=int, default=4, help="Maximum episodes to profile from transcript")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Maximum tokens per episode")
    ap.add_argument("--device", default="", help="Device override (default: cuda if available else cpu)")
    return ap


def run_wire_friction_cli(args: argparse.Namespace) -> Dict[str, Any]:
    dev = args.device.strip() if getattr(args, "device", "") else ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = _pkg.load_qwen_for_mech_interp(args.model, device=dev)
    report = profile_transcript_wire_friction(
        model, tokenizer, args.transcript, out_dir=args.out_dir, model_id=args.model,
        swa_window=args.swa_window, target_token=args.target_token or None, foil_token=args.foil_token or None,
        max_episodes=args.max_episodes, max_tokens=args.max_tokens,
    )
    print(json.dumps({"report_json": report["report_json_path"], "flamegraph_png": report["figure_path"], "summary": report["summary"], "warnings": report["warnings"]}, indent=2, ensure_ascii=False))
    return report
