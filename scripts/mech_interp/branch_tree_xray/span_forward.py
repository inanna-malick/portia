"""Resolve cursor tokens and replay bank-scheduled spans through model hooks."""
from __future__ import annotations

from .. import branch_tree_xray as _pkg

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
from functools import lru_cache
import re

import torch

from ..model_hooks import CartridgeBankMounter
from worker_common import _GPT2_UNICODE_TO_BYTE
from worker_common.banks import resolve_declared_bank
from worker_common.utf8_stream import IncrementalUtf8Decoder


class BranchWireSpan(NamedTuple):
    requested_bank: str
    resolved_bank: str
    text: str
    span_role: str  # e.g. "ancestor_room", "user_prompt", "probe_obs", "read_obs", "write_obs", "orient", "plan", "payload"
    token_ids: Optional[Tuple[int, ...]] = None
    recorded_phase: Optional[str] = None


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
    thinking_close = None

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
                    thinking_close = tokenizer.get_added_vocab().get("</think>")
                if phase == "ThinkingBody" and thinking_close in ids:
                    if ids[-1] != thinking_close or thinking_close in ids[:-1]:
                        raise ValueError("recorded SQL thinking tokens follow the native close")
                    decoded = decoder.decode(b"".join(map(piece, ids[:-1])))
                    decoder.reset()
                    decoded += decoder.decode(piece(thinking_close))
                else:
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


def resolve_mode_token_ids(tokenizer: Any, vocab_len: int) -> Dict[str, int]:
    """Resolve `[MODE: <MODE>]` continuation token IDs dynamically across `Qwen3`, `Qwen3.5`, and mock vocabs."""
    resolved: Dict[str, int] = {}
    canonical_modes = ("Probe", "Read", "Ask", "Write", "Result", "Abstain")
    for mode_name in canonical_modes:
        tid_cand: Optional[int] = None
        upper_m = mode_name.upper()
        for probe in (f" {upper_m}]", f" {upper_m}", f" {mode_name}", mode_name):
            enc = tokenizer.encode(probe, add_special_tokens=False)
            if enc and 0 <= int(enc[0]) < vocab_len:
                dec = tokenizer.decode([int(enc[0])]).strip()
                if len(dec) >= 2 and (
                    upper_m.startswith(dec.upper()) or dec.lower().startswith(mode_name[:3].lower())
                ):
                    tid_cand = int(enc[0])
                    break
        default_tid = _pkg.MODE_TOKEN_IDS_QWEN35.get(mode_name)
        if tid_cand is None and default_tid is not None and 0 <= default_tid < vocab_len and vocab_len <= 1024:
            tid_cand = int(default_tid)
        if tid_cand is None:
            enc_fallback = tokenizer.encode(f" {upper_m}", add_special_tokens=False) or tokenizer.encode(
                mode_name, add_special_tokens=False
            )
            if enc_fallback and 0 <= int(enc_fallback[0]) < vocab_len:
                tid_cand = int(enc_fallback[0])
        if tid_cand is not None:
            resolved[mode_name] = tid_cand
    return resolved


def resolve_target_token_id(
    tokenizer: Any,
    target: str | int,
    vocab_len: int,
    *,
    cursor_is_mode_fork: bool = False,
    leading_space: bool = False,
) -> int:
    """Resolve a mode name, category answer/route token string, `'tok:<id>'`, or integer token ID dynamically."""
    if isinstance(target, int) and not isinstance(target, bool):
        if 0 <= target < vocab_len:
            return int(target)
        raise ValueError(f"Target token ID {target} out of range for vocab_len={vocab_len}")

    raw = str(target)
    stripped = raw.strip()
    if stripped.startswith("tok:") and stripped[4:].isdigit():
        tid_explicit = int(stripped[4:])
        if 0 <= tid_explicit < vocab_len:
            return tid_explicit
        raise ValueError(f"Explicit token ID {tid_explicit} out of range for vocab_len={vocab_len}")

    if cursor_is_mode_fork:
        canon_m = _pkg.MODE_CANONICAL.get(stripped.lower())
        if canon_m is not None:
            modes_map = _pkg.resolve_mode_token_ids(tokenizer, vocab_len)
            if canon_m in modes_map:
                return int(modes_map[canon_m])

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if isinstance(vocab, dict):
        if raw in vocab and 0 <= int(vocab[raw]) < vocab_len:
            return int(vocab[raw])
        if stripped.startswith("<") and stripped.endswith(">") and stripped in vocab and 0 <= int(vocab[stripped]) < vocab_len:
            return int(vocab[stripped])

    probes = (f" {stripped}", stripped, raw) if leading_space else (raw, stripped, f" {stripped}")
    for cand in probes:
        if not cand:
            continue
        enc = tokenizer.encode(cand, add_special_tokens=False)
        if enc and 0 <= int(enc[0]) < vocab_len:
            return int(enc[0])

    modes_fallback = _pkg.resolve_mode_token_ids(tokenizer, vocab_len)
    if stripped.capitalize() in modes_fallback:
        return int(modes_fallback[stripped.capitalize()])
    raise ValueError(f"Cannot resolve target token {target!r} within vocab_len={vocab_len}")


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
