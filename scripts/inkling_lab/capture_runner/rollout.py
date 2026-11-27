from __future__ import annotations

from .. import capture_runner as _pkg
from . import (
    Any,
    BASE_BANK,
    INKLING_2_MINI_3PASS,
    RecurrentLoopTopology,
    Sequence,
    dataclass,
    torch,
)


class PhaseBankTracker:
    """Stateful `tml_v0` cursor phase tracker matching `StepBatcher` identically:
    - `<|content_thinking|>` .. thinking body -> `ExoRole:*` / `OrientTrunk`
    - `<|end_message|>` (closing thinking), `<|message_model|>` (after `<|end_message|>`),
      and `ModeLabel` (`200039..200057`) -> `OrientTrunk` (`handoff_bank`)
    - Payload tokens `0..N-1` after `ModeLabel` -> `ExoPayload:<op>`
    - `<|content_text|>` / plain text / prompt envelopes / closing `<|end_message|>` -> `Base`
    """

    def __init__(
        self,
        sidecar_bank: Any = None,
        *,
        role_bank: str | None = None,
        allow_exo_role_fallback: bool = True,
    ) -> None:
        self.sidecar_bank = sidecar_bank
        self.phase: str = "other"
        self.tool_op: str | None = None
        self.thinking_bank: str = _pkg.BASE_BANK
        self.handoff_bank: str = _pkg.BASE_BANK

        if sidecar_bank is not None and getattr(sidecar_bank, "is_mounted", False):
            orient_ok = bool(sidecar_bank.has_active_sidecar(_pkg.ORIENT_TRUNK_BANK))
            chosen_think = _pkg.BASE_BANK
            if role_bank is not None and role_bank != _pkg.BASE_BANK and sidecar_bank.has_active_sidecar(role_bank):
                chosen_think = str(sidecar_bank.resolve_bank_key(role_bank))
            elif orient_ok:
                chosen_think = _pkg.ORIENT_TRUNK_BANK
            elif allow_exo_role_fallback:
                avail = [str(c) for c in getattr(sidecar_bank, "available_banks", ())]
                preferred_roles = ("ExoRole:implementer", "ExoRole:coordinator")
                for pref in preferred_roles:
                    if pref in avail and sidecar_bank.has_active_sidecar(pref):
                        chosen_think = str(sidecar_bank.resolve_bank_key(pref))
                        break
                if chosen_think == _pkg.BASE_BANK:
                    for cand in avail:
                        if cand.startswith("ExoRole:") and sidecar_bank.has_active_sidecar(cand):
                            chosen_think = str(sidecar_bank.resolve_bank_key(cand))
                            break
            self.thinking_bank = chosen_think
            self.handoff_bank = _pkg.ORIENT_TRUNK_BANK if orient_ok else chosen_think

    def step_token(self, token_id: int) -> str:
        tid = int(token_id)
        sb = self.sidecar_bank
        mounted = sb is not None and bool(getattr(sb, "is_mounted", False))

        if tid == _pkg.TOK_CONTENT_THINKING:
            self.phase = "thinking"
            self.tool_op = None
            return self.thinking_bank if mounted else "Base"

        if tid == _pkg.TOK_END_MESSAGE:
            was_thinking = self.phase == "thinking"
            self.phase = "after_thinking_end" if was_thinking else "after_end_message"
            self.tool_op = None
            if not mounted:
                return "Base"
            return self.handoff_bank if was_thinking else "Base"

        if tid == _pkg.TOK_MESSAGE_MODEL:
            after_end = self.phase in ("after_thinking_end", "after_end_message")
            self.phase = "model_open"
            self.tool_op = None
            if not mounted:
                return "Base"
            return self.handoff_bank if after_end else "Base"

        if tid in (
            _pkg.TOK_MESSAGE_USER,
            _pkg.TOK_MESSAGE_SYSTEM,
            _pkg.TOK_MESSAGE_TOOL,
            _pkg.TOK_MESSAGE_PARENT,
            _pkg.TOK_MESSAGE_CHILD,
        ):
            self.phase = "other"
            self.tool_op = None
            return "Base"

        if tid == _pkg.TOK_CONTENT_TEXT:
            self.phase = "text"
            self.tool_op = None
            return "Base"

        if tid in _pkg._ID_TO_EXO_OP:
            op_name = _pkg._ID_TO_EXO_OP[tid]
            self.phase = "tool"
            self.tool_op = op_name
            return self.handoff_bank if mounted else "Base"

        if tid == _pkg.TOK_INVOKE_TOOL_JSON:
            self.phase = "tool"
            self.tool_op = "json"
            return self.handoff_bank if mounted else "Base"

        if not mounted:
            return "Base"
        if self.phase == "thinking":
            return self.thinking_bank
        if self.phase == "tool" and self.tool_op is not None:
            return str(sb.resolve_bank_key(f"ExoPayload:{self.tool_op}"))
        return "Base"


def resolve_phase_banks_for_tokens(
    token_ids: Sequence[int],
    *,
    sidecar_bank: Any = None,
    role_bank: str | None = None,
    allow_exo_role_fallback: bool = True,
) -> list[str]:
    """Compute per-token phase-aware sidecar bank schedule across a `tml_v0` token sequence."""
    tracker = _pkg.PhaseBankTracker(
        sidecar_bank,
        role_bank=role_bank,
        allow_exo_role_fallback=allow_exo_role_fallback,
    )
    return [tracker.step_token(int(t)) for t in token_ids]


def _coalesce_bank_spans(per_token_banks: Sequence[str]) -> list[tuple[str, int, int]]:
    if not per_token_banks:
        return []
    spans: list[tuple[str, int, int]] = []
    cur_b = str(per_token_banks[0])
    lo = 0
    for idx in range(1, len(per_token_banks)):
        b = str(per_token_banks[idx])
        if b != cur_b:
            spans.append((cur_b, lo, idx))
            cur_b = b
            lo = idx
    spans.append((cur_b, lo, len(per_token_banks)))
    return spans


def _apply_sidecar_spans(
    sidecar_bank: Any,
    v_step: int,
    post_mlp: torch.Tensor,
    z_pre: torch.Tensor,
    bank_spans: Sequence[tuple[str, int, int]],
) -> torch.Tensor:
    if sidecar_bank is None or not bank_spans:
        return post_mlp
    if len(bank_spans) == 1:
        b_only, _, _ = bank_spans[0]
        if sidecar_bank.has_active_sidecar(b_only):
            return sidecar_bank.apply_visit_step(b_only, v_step, post_mlp, pre_mlp_input=z_pre)
        return post_mlp
    if not any(sidecar_bank.has_active_sidecar(b) for b, _, _ in bank_spans):
        return post_mlp
    patched = post_mlp.clone()
    for b_key, lo, hi in bank_spans:
        if hi > lo and sidecar_bank.has_active_sidecar(b_key):
            patched[:, lo:hi, :] = sidecar_bank.apply_visit_step(
                b_key,
                v_step,
                patched[:, lo:hi, :],
                pre_mlp_input=z_pre[:, lo:hi, :],
            )
    return patched


def _forward_48_visits_with_sidecar(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    cache: Any = None,
    use_cache: bool = True,
    logits_to_keep: int = 0,
    slice_final_to_keep: bool = False,
    sidecar_bank: Any = None,
    active_bank: str = BASE_BANK,
    per_token_banks: Sequence[str] | None = None,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
    prefill_chunk_size: int = 2048,
) -> torch.Tensor:
    """Execute one `0`-hook `48`-visit forward step (`[1, S] -> [1, T_out, V_raw]` softcapped logits)
    via `worker_common.inkling_loop_pass.run_48_visit_pass`, applying `sidecar_bank` post-`post_mlp_convolution`."""
    s_len = int(input_ids.shape[1])
    bank_spans = (
        _pkg._coalesce_bank_spans(per_token_banks)
        if per_token_banks is not None
        else [(active_bank, 0, s_len)]
    )
    any_active = sidecar_bank is not None and any(
        sidecar_bank.has_active_sidecar(b) for b, _, _ in bank_spans
    )
    embed_overlay_fn = getattr(sidecar_bank, "embed_overlay_fn", None) if sidecar_bank is not None else None
    unembed_overlay_fn = getattr(sidecar_bank, "unembed_overlay_fn", None) if sidecar_bank is not None else None
    has_vocab_overlay = embed_overlay_fn is not None or unembed_overlay_fn is not None

    chunk_sz = int(prefill_chunk_size) if prefill_chunk_size is not None else 0
    if (any_active or has_vocab_overlay) and (use_cache or cache is not None) and chunk_sz > 0 and s_len > chunk_sz:
        backbone = _pkg.unwrap_inkling_text_backbone(model)
        if cache is None:
            cache = _pkg.create_inkling_loop_cache(backbone.text_config, device=input_ids.device)
        keep_from = max(0, s_len - logits_to_keep) if logits_to_keep > 0 else 0
        lhs_tail: list[torch.Tensor] = []
        for c_lo in range(0, s_len, chunk_sz):
            c_hi = min(s_len, c_lo + chunk_sz)
            c_banks = (
                per_token_banks[c_lo:c_hi]
                if per_token_banks is not None
                else [active_bank] * (c_hi - c_lo)
            )
            c_spans = _pkg._coalesce_bank_spans(c_banks)
            c_active = sidecar_bank is not None and any(
                sidecar_bank.has_active_sidecar(b) for b, _, _ in c_spans
            )
            c_hook = (
                (lambda v_step, _l_idx, pm, zp, sp=c_spans: _pkg._apply_sidecar_spans(sidecar_bank, v_step, pm, zp, sp))
                if c_active
                else None
            )
            c_out = _pkg.run_48_visit_pass(
                backbone,
                input_ids[:, c_lo:c_hi],
                cache=cache,
                use_cache=True,
                logits_to_keep=0,
                return_logits=False,
                post_mlp_hook=c_hook,
                embed_overlay_fn=embed_overlay_fn,
                topology=topology,
                prefill_chunk_size=0,
            )
            if c_hi > keep_from:
                lhs_tail.append(c_out.last_hidden_state)
        cat_lhs = torch.cat(lhs_tail, dim=1)
        sliced = cat_lhs[:, -logits_to_keep:, :] if logits_to_keep > 0 else cat_lhs
        t_proj = int(sliced.shape[1])
        if t_proj <= chunk_sz:
            return backbone.project_logits(sliced, unembed_overlay_fn=unembed_overlay_fn)
        return torch.cat(
            [
                backbone.project_logits(
                    sliced[:, p_lo : p_lo + chunk_sz, :],
                    unembed_overlay_fn=unembed_overlay_fn,
                )
                for p_lo in range(0, t_proj, chunk_sz)
            ],
            dim=1,
        )

    post_hook = (
        (lambda v_step, _l_idx, pm, zp: _pkg._apply_sidecar_spans(sidecar_bank, v_step, pm, zp, bank_spans))
        if any_active
        else None
    )
    out = _pkg.run_48_visit_pass(
        model,
        input_ids,
        cache=cache,
        use_cache=use_cache,
        logits_to_keep=logits_to_keep,
        slice_final_to_keep=slice_final_to_keep,
        return_logits=True,
        post_mlp_hook=post_hook,
        embed_overlay_fn=embed_overlay_fn,
        unembed_overlay_fn=unembed_overlay_fn,
        topology=topology,
        prefill_chunk_size=prefill_chunk_size,
    )
    assert out.logits is not None
    return out.logits


@dataclass(slots=True)
class RolloutResult:
    """Output of a `0`-hook free autoregressive rollout."""

    prompt_token_ids: list[int]
    generated_token_ids: list[int]
    full_token_ids: list[int]
    cot_truncated: bool
    decoded_assistant_text: str


def run_zero_hook_rollout(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt_token_ids: Sequence[int],
    *,
    max_new_tokens: int,
    seed: int = 42,
    effort: float = 0.99,
    temperature: float = 1.0,
    min_p: float = 0.02,
    sidecar_bank: Any = None,
    role_bank: str | None = None,
    allow_exo_role_fallback: bool = True,
) -> RolloutResult:
    """Run autoregressive rollout with **`0` forward hooks** attached to `model`, applying
    phase-aware `sidecar_bank` slots (`ExoRole:*`/`OrientTrunk` -> `ExoPayload:<op>` -> `Base`) when mounted."""
    _pkg.assert_zero_forward_hooks(model, "run_zero_hook_rollout::entry")
    prompt_ids = [int(t) for t in prompt_token_ids]
    if not prompt_ids:
        raise ValueError("prompt_token_ids must be non-empty")

    if max_new_tokens <= 0:
        return _pkg.RolloutResult(
            prompt_token_ids=prompt_ids,
            generated_token_ids=[],
            full_token_ids=list(prompt_ids),
            cot_truncated=False,
            decoded_assistant_text="",
        )

    tm, cfg = _pkg.unwrap_inkling_text_model(model)
    dev = next(tm.parameters()).device
    unpadded_vocab = int(getattr(cfg, "unpadded_vocab_size", getattr(cfg, "vocab_size", 200_058)))
    has_tml_tokens = unpadded_vocab >= 200_058

    prefix_ids = list(prompt_ids)
    generated: list[int] = []
    if has_tml_tokens and prefix_ids[-1] == _pkg.TOK_END_MESSAGE:
        opener = [_pkg.TOK_MESSAGE_MODEL, _pkg.TOK_CONTENT_THINKING] if effort > 0.0 else [_pkg.TOK_MESSAGE_MODEL, _pkg.TOK_CONTENT_TEXT]
        generated.extend(opener)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)

    cache = _pkg.create_inkling_loop_cache(cfg)
    seq_so_far = prefix_ids + generated
    budget_rem = max(0, int(max_new_tokens) - len(generated))
    tracker = _pkg.PhaseBankTracker(
        sidecar_bank,
        role_bank=role_bank,
        allow_exo_role_fallback=allow_exo_role_fallback,
    )
    prefill_banks = [tracker.step_token(t) for t in seq_so_far]

    with torch.no_grad():
        inp = torch.tensor([seq_so_far], dtype=torch.long, device=dev)
        prefill_logits = _pkg._forward_48_visits_with_sidecar(
            model,
            inp,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
            sidecar_bank=sidecar_bank,
            per_token_banks=prefill_banks,
        )
        last_logits = prefill_logits[0, -1, :]

        eos_id = getattr(cfg, "eos_token_id", _pkg.TOK_MODEL_END_SAMPLING if has_tml_tokens else None)
        if isinstance(eos_id, (list, tuple)):
            eos_set = {int(x) for x in eos_id}
        elif eos_id is not None:
            eos_set = {int(eos_id)}
        else:
            eos_set = set()
        if has_tml_tokens:
            eos_set.add(_pkg.TOK_MODEL_END_SAMPLING)

        model_open_specials = (
            _pkg.TOK_CONTENT_TEXT,
            _pkg.TOK_INVOKE_TOOL_JSON,
            *_pkg._ID_TO_EXO_OP.keys(),
            _pkg.TOK_END_MESSAGE,
        )
        for _ in range(budget_rem):
            if tracker.phase == "after_thinking_end":
                legal_specials: Sequence[int] = (_pkg.TOK_MESSAGE_MODEL, _pkg.TOK_END_MESSAGE)
            elif tracker.phase == "model_open":
                legal_specials = model_open_specials
            elif tracker.phase == "after_end_message":
                legal_specials = (_pkg.TOK_MODEL_END_SAMPLING, _pkg.TOK_MESSAGE_MODEL, _pkg.TOK_END_MESSAGE)
            else:
                legal_specials = (_pkg.TOK_END_MESSAGE,)
            nxt = _pkg._sample_next_token_seeded(
                last_logits,
                gen,
                temperature=temperature,
                min_p=min_p,
                unpadded_limit=unpadded_vocab,
                legal_special_token_ids=legal_specials,
            )
            generated.append(nxt)
            if nxt in eos_set:
                break
            step_bank = tracker.step_token(nxt)
            step_in = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            step_logits = _pkg._forward_48_visits_with_sidecar(
                model,
                step_in,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
                sidecar_bank=sidecar_bank,
                active_bank=step_bank,
            )
            last_logits = step_logits[0, -1, :]

    _pkg.assert_zero_forward_hooks(model, "run_zero_hook_rollout::exit")

    cot_truncated = False
    if has_tml_tokens and _pkg.TOK_CONTENT_THINKING in generated:
        think_pos = generated.index(_pkg.TOK_CONTENT_THINKING)
        if _pkg.TOK_END_MESSAGE not in generated[think_pos + 1 :]:
            cot_truncated = True

    natural_gen = [t for t in generated if t < 199_998]
    decoded_text = tokenizer.decode(natural_gen, skip_special_tokens=True) if natural_gen else ""
    return _pkg.RolloutResult(
        prompt_token_ids=prompt_ids,
        generated_token_ids=generated,
        full_token_ids=prefix_ids + generated,
        cot_truncated=cot_truncated,
        decoded_assistant_text=decoded_text,
    )
