"""Replay exact bank schedules and collect differentiable span attribution."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg

from typing import Any, Dict, List, Optional, Sequence, Tuple
from functools import lru_cache
import re

import torch

from ..model_hooks import CartridgeBankMounter
from .lineage import BranchWireSpan
from worker_common import _GPT2_UNICODE_TO_BYTE
from worker_common.banks import resolve_declared_bank
from worker_common.utf8_stream import IncrementalUtf8Decoder


_TURN_BLOCK_RE = re.compile(
    r"<\|im_start\|>user\n(?P<user_body>.*?)<\|im_end\|>\n"
    r"|<\|im_start\|>assistant\n<think>\n(?P<pt_think>(?:(?!</think>|<\|im_(?:start|end)\|>).)*)</think>"
    r"(?P<pt_header>(?P<pt_opener>\n{1,2}\[MODE:)(?:(?P<pt_cursor>\Z)|\s*(?P<pt_mode>[A-Z]+)\]))"
    r"(?:(?P<pt_payload>\n<(?P<pt_tag>sql|result|to_user)>\n(?:(?!<\|im_end\|>).)*?\n)"
    r"(?P<pt_close></(?P=pt_tag)><\|im_end\|>\n))?"
    r"|<\|im_start\|>assistant\n<think>\n\[MODE:\s*(?P<mode>[A-Z]+)\]"
    r"(?P<plan>\nPlan:[^\n]*\n)?"
    r"(?P<payload></think>\n<(?P<tag>sql|result|to_user)>\n.*?\n)?"
    r"(?P<close></(?:sql|result|to_user)><\|im_end\|>\n)?",
    re.DOTALL,
)


def _segment_wire_text_into_spans(
    wire_text: str, *, cursor_bank: str = "OrientTrunk"
) -> List[BranchWireSpan]:
    """Reconstruct `[t_0, t_e)` `BranchWireSpan` boundaries from raw Qwen ChatML wire text."""
    if not wire_text:
        return []
    spans: List[BranchWireSpan] = []
    pos = 0
    for m in _pkg._TURN_BLOCK_RE.finditer(wire_text):
        if m.start() > pos:
            rem_pre = wire_text[pos : m.start()]
            spans.append(_pkg.BranchWireSpan("Base", "Base", rem_pre, "other_framing"))
        if m.group("user_body") is not None:
            full_u = m.group(0)
            body = m.group("user_body")
            if body.lstrip().startswith("<tool_response>"):
                spans.append(_pkg.BranchWireSpan("Prefill:ToolObs", "Prefill:ToolObs", full_u, "tool_obs"))
            else:
                role = "user_prompt" if not any(s.span_role == "user_prompt" for s in spans) else "ancestor_room"
                spans.append(_pkg.BranchWireSpan("Prefill:User", "Prefill:User", full_u, role))
        elif m.group("pt_think") is not None:
            think_txt = f"{_pkg.POST_THINK_TURN_OPEN_PREFILL}{m.group('pt_think')}</think>"
            spans.append(_pkg.BranchWireSpan("ThinkingStance", "ThinkingStance", think_txt, "think"))
            if m.group("pt_cursor") is not None:
                spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, m.group("pt_opener"), "cursor"))
                pos = m.end()
                continue
            raw_pt = m.group("pt_mode").capitalize()
            canon_pt = _pkg.MODE_CANONICAL.get(raw_pt.lower(), raw_pt)
            orient_pt = m.group("pt_header")
            spans.append(_pkg.BranchWireSpan("OrientTrunk", "OrientTrunk", orient_pt, "orient"))
            if m.group("pt_payload"):
                pyb = f"ModePayload:{canon_pt}"
                spans.append(_pkg.BranchWireSpan(pyb, pyb, m.group("pt_payload"), "payload"))
            if m.group("pt_close"):
                spans.append(_pkg.BranchWireSpan("Base", "Base", m.group("pt_close"), "close"))
        else:
            raw_m = (m.group("mode") or "").capitalize()
            canon = _pkg.MODE_CANONICAL.get(raw_m.lower(), raw_m)
            orient_txt = f"{_pkg.TURN_OPEN_PREFILL} {m.group('mode')}]"
            spans.append(_pkg.BranchWireSpan("OrientTrunk", "OrientTrunk", orient_txt, "orient"))
            if m.group("plan"):
                pb = f"ModePlan:{canon}"
                spans.append(_pkg.BranchWireSpan(pb, pb, m.group("plan"), "plan"))
            if m.group("payload"):
                pyb = f"ModePayload:{canon}"
                spans.append(_pkg.BranchWireSpan(pyb, pyb, m.group("payload"), "payload"))
            if m.group("close"):
                spans.append(_pkg.BranchWireSpan("Base", "Base", m.group("close"), "close"))
        pos = m.end()
    if pos < len(wire_text):
        tail = wire_text[pos:]
        if tail.startswith(_pkg.TURN_OPEN_PREFILL) and cursor_bank != "OrientTrunk":
            head_len = tail.find("\n</think>\n")
            if head_len > 0:
                nl_plan = tail.find("\nPlan:")
                if 0 < nl_plan < head_len:
                    m_hdr = tail[:nl_plan]
                    m_match = _pkg.re.match(r"<\|im_start\|>assistant\n<think>\n\[MODE:\s*([A-Z]+)\]", m_hdr)
                    c_m = _pkg.MODE_CANONICAL.get(m_match.group(1).lower(), m_match.group(1).capitalize()) if m_match else "Read"
                    spans.append(_pkg.BranchWireSpan("OrientTrunk", "OrientTrunk", m_hdr, "orient"))
                    spans.append(_pkg.BranchWireSpan(f"ModePlan:{c_m}", f"ModePlan:{c_m}", tail[nl_plan : head_len + 1], "plan"))
                    spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, tail[head_len + 1 :], "cursor"))
                else:
                    spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, tail, "cursor"))
            else:
                spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, tail, "cursor"))
        elif tail.startswith(_pkg.POST_THINK_TURN_OPEN_PREFILL) and not tail.startswith(_pkg.TURN_OPEN_PREFILL) and "</think>" in tail:
            think_end = tail.find("</think>") + len("</think>")
            spans.append(_pkg.BranchWireSpan("ThinkingStance", "ThinkingStance", tail[:think_end], "think"))
            after_think = tail[think_end:]
            if after_think:
                m_pt = _pkg.re.match(r"(\n{1,2}\[MODE:\s*([A-Z]+)\])(\n<(?:sql|result|to_user)>\n.*)$", after_think, re.DOTALL)
                if m_pt and cursor_bank != "OrientTrunk":
                    spans.append(_pkg.BranchWireSpan("OrientTrunk", "OrientTrunk", m_pt.group(1), "orient"))
                    spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, m_pt.group(3), "cursor"))
                else:
                    spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, after_think, "cursor"))
        else:
            spans.append(_pkg.BranchWireSpan(cursor_bank, cursor_bank, tail, "cursor"))
    return spans or [_pkg.BranchWireSpan(cursor_bank, cursor_bank, wire_text, "cursor")]


def _slice_tail_token_spans(
    token_spans: Sequence[Tuple[str, str, List[int]]], max_tokens: int
) -> List[Tuple[str, str, List[int]]]:
    """Keep up to the last `max_tokens` tokens while preserving exact per-span boundaries."""
    if max_tokens <= 0 or not token_spans:
        return list(token_spans)
    rem = max_tokens
    kept_rev: List[Tuple[str, str, List[int]]] = []
    for req_bank, role, ids in reversed(token_spans):
        if rem <= 0:
            break
        if len(ids) <= rem:
            kept_rev.append((req_bank, role, list(ids)))
            rem -= len(ids)
        else:
            kept_rev.append((req_bank, role, list(ids[-rem:])))
            rem = 0
    kept_rev.reverse()
    return kept_rev


def _checkpoint_pieces(tokenizer):
    added = {v: k.encode() for k, v in tokenizer.get_added_vocab().items()}

    @lru_cache(maxsize=None)
    def piece(token):
        if token in added:
            return added[token]
        raw = tokenizer.convert_ids_to_tokens(token)
        if isinstance(raw, bytes):
            return raw
        if isinstance(raw, str) and raw and all(c in _GPT2_UNICODE_TO_BYTE for c in raw):
            return bytes(_GPT2_UNICODE_TO_BYTE[c] for c in raw)
        raise ValueError(f"checkpoint lacks a byte-level piece for recorded SQL token {token}")
    return piece


def _resolve_token_spans(
    tokenizer: Any,
    wire_text: str,
    spans: Optional[Sequence[BranchWireSpan]],
    *,
    max_tokens: int,
    cursor_bank: str = "OrientTrunk",
) -> List[Tuple[str, str, List[int]]]:
    raw_spans = list(spans) if spans else _pkg._segment_wire_text_into_spans(wire_text, cursor_bank=cursor_bank)
    tok_spans: List[Tuple[str, str, List[int]]] = []
    decoder = IncrementalUtf8Decoder()
    piece = None

    previous_phase = None
    for sp in raw_spans:
        ids = list(sp.token_ids) if sp.token_ids is not None else tokenizer.encode(sp.text, add_special_tokens=False)
        phase = sp.recorded_phase or ("EnvironmentSocket" if sp.span_role == "env_socket" else None)
        if phase != previous_phase and decoder.getstate()[0]:
            raise ValueError("invalid unfinished UTF-8 scalar at recorded SQL span boundary")
        if phase is not None:
            if (sp.token_ids is None or any(type(t) is not int or not 0 <= t < len(tokenizer) for t in ids)
                    or not ids and (sp.text or phase == "EnvironmentSocket")):
                raise ValueError("recorded SQL span has missing or out-of-range checkpoint IDs")
            if phase == "EnvironmentSocket":
                decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            else:
                if piece is None:
                    piece = _checkpoint_pieces(tokenizer)
                decoded = decoder.decode(b"".join(map(piece, ids)))
            if decoded != sp.text:
                raise ValueError("recorded SQL span bytes disagree with the checkpoint token IDs")
        previous_phase = phase
        if ids:
            tok_spans.append((sp.requested_bank, sp.span_role, ids))
    if decoder.getstate()[0] and raw_spans[-1].span_role != "payload_divergence_cursor":
        raise ValueError("unfinished UTF-8 scalar at recorded SQL fork")
    if tok_spans and cursor_bank and tok_spans[-1][0] != cursor_bank and spans is None:
        rb, rl, rids = tok_spans[-1]
        del rb
        tok_spans[-1] = (cursor_bank, rl, rids)
    return _pkg._slice_tail_token_spans(tok_spans, max_tokens)


def _upgrade_cache_grad_safe(pkv: Any) -> Any:
    """Make `DynamicCache` linear-attention recurrent updates out-of-place for `autograd.backward`."""
    if pkv is None:
        return None
    if hasattr(pkv, "activate_past_recording"):
        pkv.activate_past_recording()
    for ly in getattr(pkv, "layers", []):
        if hasattr(ly, "record_past"):
            ly.record_past = True
        if hasattr(ly, "update_recurrent_state"):
            def _upd_rec(self_ly: Any, rec: torch.Tensor, state_idx: int = 0, **_kw: Any) -> torch.Tensor:
                if not self_ly.is_recurrent_states_initialized[state_idx]:
                    self_ly.recurrent_states[state_idx] = rec.clone()
                    self_ly.is_recurrent_states_initialized[state_idx] = True
                else:
                    self_ly.recurrent_states[state_idx] = rec
                return self_ly.recurrent_states[state_idx]

            ly.update_recurrent_state = _pkg.types.MethodType(_upd_rec, ly)
    return pkv


def _make_grad_safe_dynamic_cache(model: torch.nn.Module) -> Any:
    try:
        from transformers import DynamicCache
        from ..scopes.head_and_patchscope import _resolve_language_config

        cfg = _resolve_language_config(model)
        return _pkg._upgrade_cache_grad_safe(DynamicCache(config=cfg))
    except Exception:
        return None


def _analysis_bank(requested, manifest):
    if not manifest:
        return "Base"
    banks = manifest.get("banks", {})
    release = manifest.get("bank_release")
    if release is not None:
        return resolve_declared_bank(requested, banks, release["steered_banks"], release["declared_base_passthrough_banks"])
    return _pkg.resolve_fallback_bank_key(requested, banks)


def _mount_bank_grad_safe(
    mounter: CartridgeBankMounter,
    manifest: Optional[Dict[str, Any]],
    req_bank: str,
    active_bank: Optional[str],
) -> str:
    bank = _analysis_bank(req_bank, manifest)
    if manifest and bank != active_bank:
        if _pkg.torch.is_grad_enabled():
            for blk in mounter.layers:
                mlp = blk.mlp
                for attr in ("gate_proj", "up_proj", "down_proj"):
                    proj = getattr(mlp, attr)
                    proj.weight = _pkg.torch.nn.Parameter(proj.weight.detach().clone(), requires_grad=False)
        mounter.mount(bank)
    return bank


def _run_token_sliced_mlp_fallback(
    model: torch.nn.Module,
    mounter: CartridgeBankMounter,
    manifest: Optional[Dict[str, Any]],
    token_spans: Sequence[Tuple[str, str, List[int]]],
    *,
    inputs_embeds: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    output_hidden_states: bool = False,
    logits_to_keep: Optional[int] = None,
) -> Any:
    """Fallback for toy test models whose `forward()` returns `past_key_values=None`."""
    if not manifest or len(token_spans) <= 1:
        if manifest and token_spans:
            _pkg._mount_bank_grad_safe(mounter, manifest, token_spans[-1][0], None)
        kw: Dict[str, Any] = {"use_cache": False}
        if output_hidden_states:
            kw["output_hidden_states"] = True
        if logits_to_keep is not None:
            kw["logits_to_keep"] = logits_to_keep
        if inputs_embeds is not None:
            return model(inputs_embeds=inputs_embeds, **kw)
        return model(input_ids=input_ids, **kw)

    ranges: List[Tuple[int, int, str]] = []
    cur = 0
    for req_b, _rl, s_ids in token_spans:
        nxt = cur + len(s_ids)
        ranges.append((cur, nxt, _analysis_bank(req_b, manifest)))
        cur = nxt

    layers = _pkg._get_layers(model)
    orig_forwards = [blk.mlp.forward for blk in layers]
    try:
        for li, blk in enumerate(layers):
            mlp_mod = blk.mlp
            orig_fn = orig_forwards[li]

            def _make_sliced_mlp(m_mod: Any, fn_orig: Any) -> Any:
                def _sliced_fwd(x: torch.Tensor) -> torch.Tensor:
                    if x.shape[1] != cur:
                        return fn_orig(x)
                    pieces: List[torch.Tensor] = []
                    active_b: Optional[str] = None
                    for lo_s, hi_s, b_s in ranges:
                        active_b = _pkg._mount_bank_grad_safe(mounter, manifest, b_s, active_b)
                        pieces.append(fn_orig(x[:, lo_s:hi_s, :]))
                    return _pkg.torch.cat(pieces, dim=1)

                return _sliced_fwd

            mlp_mod.forward = _make_sliced_mlp(mlp_mod, orig_fn)

        kw_f: Dict[str, Any] = {"use_cache": False}
        if output_hidden_states:
            kw_f["output_hidden_states"] = True
        if logits_to_keep is not None:
            kw_f["logits_to_keep"] = logits_to_keep
        if inputs_embeds is not None:
            out = model(inputs_embeds=inputs_embeds, **kw_f)
        else:
            out = model(input_ids=input_ids, **kw_f)
    finally:
        for blk, orig_fn in zip(layers, orig_forwards):
            blk.mlp.forward = orig_fn
        _pkg._mount_bank_grad_safe(mounter, manifest, token_spans[-1][0], None)
    return out


class _IncrementalSpanScheduledModelProxy:
    """
    Transparent model proxy for `HeadAndPatchscopeAnalyzer` and `DeltaNetStateScope`:
    prefills historical turns/spans incrementally with per-span `CartridgeBankMounter` switching
    (`use_cache=True` up to and including the target cursor span), concatenates exact per-span
    sublayer trajectories, and replays registered analyzer hooks without mutating `scopes/`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        mounter: CartridgeBankMounter,
        manifest: Optional[Dict[str, Any]],
        token_spans: Sequence[Tuple[str, str, List[int]]],
    ) -> None:
        self._model = model
        self._mounter = mounter
        self._manifest = manifest
        self._token_spans = list(token_spans)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        output_hidden_states = bool(kwargs.get("output_hidden_states", False))
        if input_ids is None or not self._manifest or len(self._token_spans) <= 1:
            if self._manifest and self._token_spans:
                self._mounter.mount(
                    _analysis_bank(self._token_spans[-1][0], self._manifest)
                )
            return self._model(*args, **kwargs)

        seq_len = int(input_ids.shape[1])
        span_total = sum(len(ids) for _, _, ids in self._token_spans)
        spans_use = (
            _pkg._slice_tail_token_spans(self._token_spans, seq_len)
            if span_total >= seq_len
            else list(self._token_spans)
        )
        if sum(len(ids) for _, _, ids in spans_use) != seq_len:
            return _pkg._run_token_sliced_mlp_fallback(
                self._model,
                self._mounter,
                self._manifest,
                spans_use,
                input_ids=input_ids,
                output_hidden_states=output_hidden_states,
            )

        layers = _pkg._get_layers(self._model)
        lm = getattr(getattr(self._model, "model", self._model), "language_model", getattr(self._model, "model", self._model))
        final_norm = getattr(lm, "norm", None) or getattr(self._model, "norm", None)

        watched_mods: List[torch.nn.Module] = []
        for blk in layers:
            attn_m = blk.linear_attn if hasattr(blk, "linear_attn") else blk.self_attn
            watched_mods.extend([attn_m, blk.post_attention_layernorm, blk.mlp])
            if hasattr(blk, "linear_attn") and hasattr(blk.linear_attn, "out_proj"):
                watched_mods.append(blk.linear_attn.out_proj)
        if final_norm is not None:
            watched_mods.append(final_norm)

        stashed: List[Tuple[torch.nn.Module, Dict[Any, Any], Dict[Any, Any], Dict[Any, Any]]] = []
        for mod in watched_mods:
            pre_h = dict(mod._forward_pre_hooks)
            pre_kw = dict(getattr(mod, "_forward_pre_hooks_with_kwargs", {}))
            fwd_h = dict(mod._forward_hooks)
            stashed.append((mod, pre_h, pre_kw, fwd_h))
            mod._forward_pre_hooks.clear()
            if hasattr(mod, "_forward_pre_hooks_with_kwargs"):
                mod._forward_pre_hooks_with_kwargs.clear()
            mod._forward_hooks.clear()

        rec_pre_in: Dict[int, List[torch.Tensor]] = {id(m): [] for m in watched_mods}
        rec_pos_emb: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        rec_fwd_out: Dict[int, List[torch.Tensor]] = {id(m): [] for m in watched_mods}
        temp_handles = []

        try:
            for mod in watched_mods:
                mid = id(mod)

                def _mk_pre(m_id: int) -> Any:
                    def _pre(_m: Any, a: Any, kw: Any) -> None:
                        h_in = a[0] if len(a) > 0 else kw["hidden_states"]
                        rec_pre_in[m_id].append(h_in.detach())
                        pe = kw.get("position_embeddings", a[1] if len(a) > 1 else None)
                        if isinstance(pe, tuple) and len(pe) == 2 and isinstance(pe[0], _pkg.torch.Tensor):
                            rec_pos_emb.setdefault(m_id, []).append((pe[0].detach(), pe[1].detach()))

                    return _pre

                def _mk_fwd(m_id: int) -> Any:
                    def _fwd(_m: Any, _a: Any, out: Any) -> None:
                        t_out = out[0] if isinstance(out, tuple) else out
                        rec_fwd_out[m_id].append(t_out.detach())

                    return _fwd

                temp_handles.append(mod.register_forward_pre_hook(_mk_pre(mid), with_kwargs=True))
                temp_handles.append(mod.register_forward_hook(_mk_fwd(mid)))

            past = None
            active_b: Optional[str] = None
            hs_chunks: List[Tuple[torch.Tensor, ...]] = []
            logits_chunks: List[torch.Tensor] = []
            offset = 0
            fallback_needed = False

            for seg_i, (req_b, _rl, seg_ids) in enumerate(spans_use):
                seg_len = len(seg_ids)
                active_b = _pkg._mount_bank_grad_safe(self._mounter, self._manifest, req_b, active_b)
                out_s = self._model(
                    input_ids=input_ids[:, offset : offset + seg_len],
                    past_key_values=past,
                    use_cache=True,
                    output_hidden_states=output_hidden_states,
                )
                if seg_i == 0 and len(spans_use) > 1 and getattr(out_s, "past_key_values", None) is None:
                    fallback_needed = True
                    break
                past = out_s.past_key_values
                if output_hidden_states and getattr(out_s, "hidden_states", None) is not None:
                    hs_chunks.append(tuple(h.detach() for h in out_s.hidden_states))
                logits_chunks.append(out_s.logits.detach())
                offset += seg_len
        finally:
            for h in temp_handles:
                h.remove()
            for mod, pre_h, pre_kw, fwd_h in stashed:
                mod._forward_pre_hooks.update(pre_h)
                if hasattr(mod, "_forward_pre_hooks_with_kwargs"):
                    mod._forward_pre_hooks_with_kwargs.update(pre_kw)
                mod._forward_hooks.update(fwd_h)

        if fallback_needed:
            return _pkg._run_token_sliced_mlp_fallback(
                self._model,
                self._mounter,
                self._manifest,
                spans_use,
                input_ids=input_ids,
                output_hidden_states=output_hidden_states,
            )

        # Ensure target cursor span's bank remains mounted for post-forward receptor weight reads:
        _pkg._mount_bank_grad_safe(self._mounter, self._manifest, spans_use[-1][0], active_b)

        for mod, pre_h, pre_kw, fwd_h in stashed:
            mid = id(mod)
            if not rec_pre_in[mid]:
                continue
            full_in = _pkg.torch.cat(rec_pre_in[mid], dim=1)
            kw_rep: Dict[str, Any] = {}
            if mid in rec_pos_emb and len(rec_pos_emb[mid]) == len(rec_pre_in[mid]):
                cos_all = _pkg.torch.cat([p[0] for p in rec_pos_emb[mid]], dim=1)
                sin_all = _pkg.torch.cat([p[1] for p in rec_pos_emb[mid]], dim=1)
                kw_rep["position_embeddings"] = (cos_all, sin_all)
            for hid, h_fn in pre_h.items():
                if pre_kw.get(hid, False):
                    h_fn(mod, (full_in,), dict(kw_rep))
                else:
                    h_fn(mod, (full_in,))
            if rec_fwd_out[mid]:
                full_out = _pkg.torch.cat(rec_fwd_out[mid], dim=1)
                for _hid, h_fn in fwd_h.items():
                    h_fn(mod, (full_in,), full_out)

        full_hs = (
            tuple(_pkg.torch.cat([ch[l_i] for ch in hs_chunks], dim=1) for l_i in range(len(hs_chunks[0])))
            if (output_hidden_states and hs_chunks)
            else None
        )
        full_logits = _pkg.torch.cat(logits_chunks, dim=1)
        return _pkg.SimpleNamespace(logits=full_logits, hidden_states=full_hs, past_key_values=past)


def _compute_branch_forward_and_span_atp(
    model: torch.nn.Module,
    tokenizer: Any,
    spans: Sequence[BranchWireSpan],
    pos_tok_id: int,
    neg_tok_id: int,
    manifest: Optional[Dict[str, Any]],
    *,
    tail_tokens: int = 16,
    retain_cursor_states: bool = False,
) -> Dict[str, Any]:
    """
    Run incremental `CartridgeBankMounter` forward pass across `spans` to get `(Layer × Token)`
    Patchscopes + `Attn/DeltaNet` vs `MLP` `DLA`, PLUS 1-backward `AtP*` (`|grad ⊙ embed|`)
    attribution aggregated across semantic context-window regions (`Ancestor History`, `User Prompt`,
    `Probe Schema`, `<tool_response> Rows`, `Current Plan:`).
    """
    device = next(model.parameters()).device
    layers = _pkg._get_layers(model)
    w_u, final_norm_w = _pkg._get_unembedding_and_final_norm(model)
    w_u = w_u.to(device)
    final_norm_w = final_norm_w.to(device)

    token_spans = _resolve_token_spans(tokenizer, "", spans, max_tokens=0)
    all_ids = [token for _, _, ids in token_spans for token in ids]
    role_by_tok = [role for _, role, ids in token_spans for _ in ids]

    # 1. Exact incremental KV + bank-mounted Patchscopes & DLA:
    states: Dict[int, torch.Tensor] = {}
    pre_in_box: Dict[int, torch.Tensor] = {}
    pre_mlp_box: Dict[int, torch.Tensor] = {}

    def capture_tail(li: int):
        def hook(_mod, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            chunk = hidden[0, -tail_tokens:].detach().float()
            states[li] = (_pkg.torch.cat([states[li], chunk]) if li in states else chunk)[-tail_tokens:].clone()
        return hook

    def capture_final(box: Dict[int, torch.Tensor], li: int):
        def hook(_mod, args):
            box[li] = args[0][0, -1:].detach().float().clone()
        return hook

    with _pkg.torch.no_grad(), _pkg.CartridgeBankMounter(model, manifest) as mounter, _pkg.ExitStack() as cleanup:
        for li, blk in enumerate(layers):
            cleanup.callback(blk.input_layernorm.register_forward_pre_hook(capture_final(pre_in_box, li)).remove)
            cleanup.callback(blk.post_attention_layernorm.register_forward_pre_hook(capture_final(pre_mlp_box, li)).remove)
            cleanup.callback(blk.register_forward_hook(capture_tail(li)).remove)
        past = None
        active = None
        for req_bank, _role, ids in token_spans:
            bank = _analysis_bank(req_bank, manifest)
            if manifest and bank != active:
                mounter.mount(bank)
                active = bank
            out = model(
                input_ids=_pkg.torch.tensor([ids], device=device),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
        out_logits = out.logits[0, -1].detach().float()

    ids_tail = all_ids[-tail_tokens:]
    tok_labels = [repr(tokenizer.decode([tid]))[1:-1][:10] for tid in ids_tail]
    n_layers = len(layers)
    n_tail = len(ids_tail)
    diff_grid = _pkg.np.zeros((n_layers, n_tail), dtype=_pkg.np.float32)
    top1_grid: List[List[str]] = []
    attn_deltas: List[torch.Tensor] = []
    mlp_deltas: List[torch.Tensor] = []

    lm_inner = _pkg._unwrap_language_model(model)
    final_norm_mod = getattr(lm_inner, "norm", None) or getattr(model, "norm", None)
    eps_final = _pkg._get_norm_eps(final_norm_mod, model=model)

    for l_idx in range(n_layers):
        h_seq = states[l_idx]
        rms = _pkg.torch.sqrt(h_seq.pow(2).mean(dim=-1, keepdim=True) + eps_final)
        logits_tail = ((h_seq / rms) * final_norm_w.unsqueeze(0)) @ w_u.T
        diff_grid[l_idx] = (logits_tail[:, pos_tok_id] - logits_tail[:, neg_tok_id]).cpu().numpy()
        top1_grid.append(
            [tokenizer.decode([int(t)]).replace("\n", "\\n")[:8] for t in logits_tail.argmax(dim=-1).tolist()]
        )
        attn_deltas.append(pre_mlp_box[l_idx][-1] - pre_in_box[l_idx][-1])
        mlp_deltas.append(h_seq[-1] - pre_mlp_box[l_idx][-1])

    h_final = states[n_layers - 1][-1]
    final_rms = float(_pkg.torch.sqrt(h_final.pow(2).mean() + eps_final).item())
    u_dla = ((w_u[pos_tok_id] - w_u[neg_tok_id]) * final_norm_w) / final_rms
    attn_dla = [float(_pkg.torch.dot(da, u_dla).item()) for da in attn_deltas]
    mlp_dla = [float(_pkg.torch.dot(dm, u_dla).item()) for dm in mlp_deltas]
    vocab_len = int(out_logits.shape[0])
    resolved_modes = _pkg.resolve_mode_token_ids(tokenizer, vocab_len)
    mode_logits = {
        m: float(out_logits[tid].item())
        for m, tid in resolved_modes.items()
        if 0 <= tid < vocab_len
    }
    if pos_tok_id not in resolved_modes.values() or neg_tok_id not in resolved_modes.values():
        pos_lbl = repr(tokenizer.decode([pos_tok_id]))[1:-1][:6] or f"t{pos_tok_id}"
        neg_lbl = repr(tokenizer.decode([neg_tok_id]))[1:-1][:6] or f"t{neg_tok_id}"
        mode_logits = {
            pos_lbl: float(out_logits[pos_tok_id].item()),
            neg_lbl: float(out_logits[neg_tok_id].item()),
        }
    elif not mode_logits:
        mode_logits = {m: 0.0 for m in ("Probe", "Read", "Ask", "Write", "Result", "Abstain")}

    # 2. First-order `AtP*` (`|grad ⊙ embed|`) over upstream context-window spans (bounded to last 2048 tokens):
    max_atp_toks = 2048
    atp_token_spans = _pkg._slice_tail_token_spans(token_spans, max_atp_toks)
    atp_ids = all_ids[-max_atp_toks:]
    atp_roles = role_by_tok[-max_atp_toks:]
    span_buckets = {
        "Ancestor Rooms": 0.0,
        "User Prompt": 0.0,
        "Schema Probe": 0.0,
        "DB Rows (<tool_response>)": 0.0,
        "Prior/Current Plan:": 0.0,
        "Other Framing": 0.0,
    }
    top_atp_tokens: List[Tuple[str, str, float]] = []
    try:
        emb_layer = model.get_input_embeddings()
        with _pkg.CartridgeBankMounter(model, manifest) as mounter:
            inp = _pkg.torch.tensor([atp_ids], device=device)
            embeds = emb_layer(inp).detach().clone().requires_grad_(True)
            if len(atp_token_spans) <= 1 or not manifest:
                if manifest and atp_token_spans:
                    _pkg._mount_bank_grad_safe(mounter, manifest, atp_token_spans[-1][0], None)
                out_g = model(inputs_embeds=embeds, use_cache=False, logits_to_keep=1)
            else:
                past_g = _pkg._make_grad_safe_dynamic_cache(model)
                active_g: Optional[str] = None
                offset_g = 0
                out_g = None
                for seg_i, (req_b, _rl, seg_ids) in enumerate(atp_token_spans):
                    seg_len = len(seg_ids)
                    active_g = _pkg._mount_bank_grad_safe(mounter, manifest, req_b, active_g)
                    out_step = model(
                        inputs_embeds=embeds[:, offset_g : offset_g + seg_len, :],
                        past_key_values=past_g,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    if seg_i == 0 and getattr(out_step, "past_key_values", None) is None:
                        out_g = _pkg._run_token_sliced_mlp_fallback(
                            model,
                            mounter,
                            manifest,
                            atp_token_spans,
                            inputs_embeds=embeds,
                            logits_to_keep=1,
                        )
                        break
                    past_g = _pkg._upgrade_cache_grad_safe(out_step.past_key_values)
                    out_g = out_step
                    offset_g += seg_len
            margin_obj = out_g.logits[0, -1, pos_tok_id].float() - out_g.logits[0, -1, neg_tok_id].float()
            margin_obj.backward()
            tok_scores = (embeds.grad[0].float() * embeds.detach()[0].float()).norm(dim=-1).cpu().numpy()
        tot_s = float(tok_scores.sum()) + 1e-8
        for idx_t, (sc, rl) in enumerate(zip(tok_scores, atp_roles)):
            frac = float(sc) / tot_s
            if rl.startswith("ancestor_room"):
                span_buckets["Ancestor Rooms"] += frac
            elif rl == "user_prompt":
                span_buckets["User Prompt"] += frac
            elif "probe_obs" in rl:
                span_buckets["Schema Probe"] += frac
            elif "read_obs" in rl or "write_obs" in rl:
                span_buckets["DB Rows (<tool_response>)"] += frac
            elif "plan" in rl:
                span_buckets["Prior/Current Plan:"] += frac
            else:
                span_buckets["Other Framing"] += frac
        top_idx = _pkg.np.argsort(-tok_scores)[:8]
        for ti in top_idx:
            top_atp_tokens.append(
                (repr(tokenizer.decode([atp_ids[int(ti)]]))[1:-1], atp_roles[int(ti)], float(tok_scores[int(ti)] / tot_s))
            )
        span_atp_error: Optional[str] = None
    except Exception as exc:
        import warnings

        span_atp_error = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            f"branch_tree_xray span AtP* backward failed ({span_atp_error})",
            RuntimeWarning,
            stacklevel=2,
        )
    model.zero_grad(set_to_none=True)

    mid_lo = min(max(0, n_layers // 2 - 2), max(0, n_layers - 1))
    mid_hi = max(mid_lo, min(max(0, n_layers - 2), n_layers // 2 + 2))
    mid_peak = float(diff_grid[mid_lo : mid_hi + 1, -1].max()) if n_layers > 0 else 0.0
    final_diff = float(diff_grid[-1, -1])

    out_payload: Dict[str, Any] = {
        "tok_labels": tok_labels,
        "diff_grid": diff_grid,
        "top1_grid": top1_grid,
        "attn_dla": attn_dla,
        "mlp_dla": mlp_dla,
        "mode_logits": mode_logits,
        "span_attribution": span_buckets,
        "top_atp_tokens": top_atp_tokens,
        "mid_layer_peak_margin": mid_peak,
        "final_layer_margin": final_diff,
        "mid_knew_late_overwrote": bool(mid_peak > 1.0 and final_diff < 0.0),
    }
    if span_atp_error is not None:
        out_payload["span_atp_error"] = span_atp_error
    if retain_cursor_states:
        out_payload["cursor_pre_mlp_by_layer"] = [
            pre_mlp_box[l_idx][-1].detach().float().cpu() for l_idx in range(n_layers)
        ]
        out_payload["cursor_final_h"] = h_final.detach().float().cpu()
    return out_payload
