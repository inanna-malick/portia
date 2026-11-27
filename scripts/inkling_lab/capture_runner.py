"""Ticket-1 (`CaptureSpec`, `D2`) declarative `0`-hook rollout & `48`-visit forward harvester.

Consumes Rust `CaptureSpecManifest` JSON (`crates/foundation/portia-core/src/exo/lab_bridge.rs`):
1. Runs free autoregressive rollout with **strictly `0` PyTorch forward hooks attached**.
2. Detects all `5` biological hinges (`turn_open_think`, `cot_mid_realization`, `cot_end_handoff`,
   `code_fence_hinge`, `post_probe_digest`) + explicit `anchor_token_offsets` and semantic token spans.
3. Performs a single clean `torch.no_grad()` `48`-visit forward pass extracting `(mlp_in z, resid_post h,
   top8 expert fires, Global L5/L11/L17/L23 post-sink span attention)` and writes the unified
   `{anchors, expert_fires, attn_spans}.parquet ⋈ states.safetensors` bundle.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch
import torch.nn.functional as F

from inkling_worker.deflation import (
    INKLING_CARRIER_OUTLIER_COORDS,
    evaluate_multilag_whitened_rut,
    resolve_outlier_coords_for_dim,
    whiten_visit41_vector,
)
from inkling_worker.engine import (
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_CONTENT_TOOL_ERROR,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    TOK_MESSAGE_CHILD,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_PARENT,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    tokenize_tml_v0_wire_text,
)
from inkling_worker.kv_snapshots import create_inkling_loop_cache
from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import (
    BASE_BANK,
    INKLING_2_MINI_3PASS,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    RecurrentLoopTopology,
    visit_step_to_coord,
)
from worker_common.checkpoint import unwrap_text_backbone
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT, PlainVocabCodec
from worker_common.inkling_loop_pass import (
    VISIT_41_COMMITMENT_IDX,
    VisitStepTrace,
    load_inkling_text_checkpoint,
    patch_inkling_experts_sync_free,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)

from .bundle_io import (
    GLOBAL_HUB_LAYERS,
    VALID_ANCHOR_KINDS,
    AnchorRecord,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    normalize_anchor_kind,
    normalize_arm_name,
    pad_or_trim_top8,
    write_unified_bundle,
)

_EFFORT_PRESETS: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "xhigh099": 0.99,
}

_PIVOT_WORDS: tuple[str, ...] = ("wait", "actually", "however", "but ", "aha")
_ID_TO_EXO_OP: dict[int, str] = {int(tid): name for name, tid in EXO_CHANNEL_TOKEN_IDS.items()}
_TOOL_INVOKE_IDS: frozenset[int] = frozenset({*_ID_TO_EXO_OP.keys(), TOK_INVOKE_TOOL_JSON})
_ID_TO_CHANNEL_NAME: dict[int, str] = {
    **_ID_TO_EXO_OP,
    TOK_INVOKE_TOOL_JSON: "invoke_tool_json",
    TOK_CONTENT_TEXT: "content_text",
}


def unwrap_inkling_text_model(model: torch.nn.Module) -> tuple[torch.nn.Module, Any]:
    """Unwrap `(Inkling2LoopTextModel, Inkling2LoopTextConfig)` via canonical `worker_common.checkpoint.unwrap_text_backbone`."""
    tm = unwrap_text_backbone(model)
    raw_cfg = getattr(tm, "config", None) or getattr(model, "config", None)
    text_sub = getattr(raw_cfg, "text_config", None) if raw_cfg is not None else None
    text_cfg = text_sub if text_sub is not None else raw_cfg
    return tm, text_cfg


def count_registered_hooks(model: torch.nn.Module) -> int:
    """Count all forward, forward-pre, and backward hooks across `model.modules()`."""
    total = 0
    for mod in model.modules():
        total += len(getattr(mod, "_forward_hooks", ()))
        total += len(getattr(mod, "_forward_pre_hooks", ()))
        total += len(getattr(mod, "_backward_hooks", ()))
    return total


def assert_zero_forward_hooks(model: torch.nn.Module, context: str = "model") -> None:
    """Fail closed if any module inside `model` has runtime hooks attached (`0`-hook invariant)."""
    n_hooks = count_registered_hooks(model)
    if n_hooks != 0:
        raise RuntimeError(f"0-hook invariant violated in {context}: found {n_hooks} registered PyTorch hooks")


def parse_tml_effort(raw: Any) -> float:
    """Parse Rust `TmlReasoningEffort` (`MilliScalar` integer `0..999`), float `[0, 1)`, or preset string."""
    if raw is None:
        return 0.99
    if isinstance(raw, bool):
        raise ValueError(f"Invalid boolean effort {raw!r}")
    if isinstance(raw, int):
        if raw == 0:
            return 0.0
        if 1 <= raw < 1000:
            return raw / 1000.0
        raise ValueError(f"MilliScalar integer effort {raw} out of 0..1000")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not 0.0 <= raw < 1.0:
            raise ValueError(f"Float effort {raw} must lie in [0.0, 1.0)")
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in _EFFORT_PRESETS:
            return _EFFORT_PRESETS[key]
        val = float(key)
        if not math.isfinite(val) or not 0.0 <= val < 1.0:
            raise ValueError(f"String effort {raw!r} must parse into [0.0, 1.0)")
        return val
    raise ValueError(f"Unsupported effort value {raw!r}")


def format_effort_scalar(effort: float) -> str:
    """Format continuous thinking effort cleanly (`0.99`, `0.9`, `0`), matching Rust `ExoEpisodeState::effort_system_body`."""
    milli = round(effort * 1000.0)
    if milli == 0:
        return "0"
    if milli % 100 == 0:
        return f"0.{milli // 100}"
    if milli % 10 == 0:
        return f"0.{milli // 10:02d}"
    return f"0.{milli:03d}"


def load_inkling_model_and_tokenizer(
    checkpoint_dir: Path | str,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    local_files_only: bool | None = None,
) -> tuple[Any, Any]:
    """Load text-only `Inkling2LoopForCausalLM` + fast tokenizer via the canonical
    `load_inkling_text_checkpoint` loader (`device_map` GPU dispatch + sync-free MoE)."""
    model, tokenizer, _ = load_inkling_text_checkpoint(
        checkpoint_dir,
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    assert_zero_forward_hooks(model, "load_inkling_model_and_tokenizer")
    return model, tokenizer


def encode_prompt_for_inkling(
    tokenizer: Any,
    *,
    prompt_wire: str | None = None,
    prompt_token_ids: Sequence[int] = (),
    effort: float = 0.99,
) -> list[int]:
    """Encode a `CaptureSpec` / `PatchEvalSpec` prompt into `tml_v0` wire token IDs with explicit effort."""
    if prompt_token_ids:
        return [int(t) for t in prompt_token_ids]
    text = prompt_wire or ""
    codec = PlainVocabCodec(tokenizer)
    vocab_sz = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    has_full_tml_vocab = vocab_sz >= 200_058 or len(tokenizer) >= 200_058

    if not has_full_tml_vocab:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        return ids if ids else [0]

    if "<|message_" in text:
        wire_text = text
        if "Thinking effort level:" not in wire_text:
            eff_str = format_effort_scalar(effort)
            sys_hdr = f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
            non_sys_tags = (
                "<|message_user|>",
                "<|message_parent|>",
                "<|message_model|>",
                "<|message_tool|>",
                "<|message_child|>",
            )
            insert_positions = [wire_text.find(tag) for tag in non_sys_tags if tag in wire_text]
            if insert_positions:
                pos = min(insert_positions)
                wire_text = wire_text[:pos] + sys_hdr + wire_text[pos:]
            else:
                wire_text = wire_text + sys_hdr
        return tokenize_tml_v0_wire_text(wire_text, codec)

    eff_str = format_effort_scalar(effort)
    wire_text = (
        f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
        f"<|message_user|><|content_text|>{text}<|end_message|>"
    )
    return tokenize_tml_v0_wire_text(wire_text, codec)


def _sample_next_token_seeded(
    logits_1d: torch.Tensor,
    generator: torch.Generator,
    *,
    temperature: float = 1.0,
    min_p: float = 0.02,
    unpadded_limit: int | None = None,
    natural_vocab_limit: int = 199_998,
    legal_special_token_ids: Sequence[int] = (TOK_END_MESSAGE,),
) -> int:
    """Sample 1 token reproducibly on CPU from `logits_1d` (`T=1.0`, `min_p=0.02` default),
    masking reserved control tokens `>= 199_998` except `legal_special_token_ids`."""
    scores = logits_1d.detach().float().cpu().clone()
    if unpadded_limit is not None and 0 < unpadded_limit < int(scores.shape[0]):
        scores = scores[:unpadded_limit]
    v_len = int(scores.shape[0])
    limit = min(int(natural_vocab_limit), v_len)
    if limit < v_len:
        saved_specials: list[tuple[int, float]] = []
        for raw_tid in legal_special_token_ids:
            tid = int(raw_tid)
            if 0 <= tid < v_len and tid != 200_054:
                saved_specials.append((tid, float(scores[tid].item())))
        scores[limit:] = float("-inf")
        for tid, val in saved_specials:
            scores[tid] = val
    if v_len > 200_054:
        scores[200_054] = float("-inf")
    if temperature <= 1e-8:
        return int(torch.argmax(scores).item())
    scaled = scores / float(temperature)
    if min_p > 0.0:
        if min_p >= 1.0:
            return int(torch.argmax(scaled).item())
        max_logit = float(scaled.max().item())
        if math.isfinite(max_logit):
            thresh = max_logit + math.log(float(min_p))
            scaled = torch.where(scaled >= thresh, scaled, torch.full_like(scaled, float("-inf")))
    probs = F.softmax(scaled, dim=-1)
    picked = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(picked[0].item())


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
        self.thinking_bank: str = BASE_BANK
        self.handoff_bank: str = BASE_BANK

        if sidecar_bank is not None and getattr(sidecar_bank, "is_mounted", False):
            orient_ok = bool(sidecar_bank.has_active_sidecar(ORIENT_TRUNK_BANK))
            chosen_think = BASE_BANK
            if role_bank is not None and role_bank != BASE_BANK and sidecar_bank.has_active_sidecar(role_bank):
                chosen_think = str(sidecar_bank.resolve_bank_key(role_bank))
            elif orient_ok:
                chosen_think = ORIENT_TRUNK_BANK
            elif allow_exo_role_fallback:
                avail = [str(c) for c in getattr(sidecar_bank, "available_banks", ())]
                preferred_roles = ("ExoRole:implementer", "ExoRole:coordinator")
                for pref in preferred_roles:
                    if pref in avail and sidecar_bank.has_active_sidecar(pref):
                        chosen_think = str(sidecar_bank.resolve_bank_key(pref))
                        break
                if chosen_think == BASE_BANK:
                    for cand in avail:
                        if cand.startswith("ExoRole:") and sidecar_bank.has_active_sidecar(cand):
                            chosen_think = str(sidecar_bank.resolve_bank_key(cand))
                            break
            self.thinking_bank = chosen_think
            self.handoff_bank = ORIENT_TRUNK_BANK if orient_ok else chosen_think

    def step_token(self, token_id: int) -> str:
        tid = int(token_id)
        sb = self.sidecar_bank
        mounted = sb is not None and bool(getattr(sb, "is_mounted", False))

        if tid == TOK_CONTENT_THINKING:
            self.phase = "thinking"
            self.tool_op = None
            return self.thinking_bank if mounted else "Base"

        if tid == TOK_END_MESSAGE:
            was_thinking = self.phase == "thinking"
            self.phase = "after_thinking_end" if was_thinking else "after_end_message"
            self.tool_op = None
            if not mounted:
                return "Base"
            return self.handoff_bank if was_thinking else "Base"

        if tid == TOK_MESSAGE_MODEL:
            after_end = self.phase in ("after_thinking_end", "after_end_message")
            self.phase = "model_open"
            self.tool_op = None
            if not mounted:
                return "Base"
            return self.handoff_bank if after_end else "Base"

        if tid in (
            TOK_MESSAGE_USER,
            TOK_MESSAGE_SYSTEM,
            TOK_MESSAGE_TOOL,
            TOK_MESSAGE_PARENT,
            TOK_MESSAGE_CHILD,
        ):
            self.phase = "other"
            self.tool_op = None
            return "Base"

        if tid == TOK_CONTENT_TEXT:
            self.phase = "text"
            self.tool_op = None
            return "Base"

        if tid in _ID_TO_EXO_OP:
            op_name = _ID_TO_EXO_OP[tid]
            self.phase = "tool"
            self.tool_op = op_name
            return self.handoff_bank if mounted else "Base"

        if tid == TOK_INVOKE_TOOL_JSON:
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
    tracker = PhaseBankTracker(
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
        _coalesce_bank_spans(per_token_banks)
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
        backbone = unwrap_inkling_text_backbone(model)
        if cache is None:
            cache = create_inkling_loop_cache(backbone.text_config, device=input_ids.device)
        keep_from = max(0, s_len - logits_to_keep) if logits_to_keep > 0 else 0
        lhs_tail: list[torch.Tensor] = []
        for c_lo in range(0, s_len, chunk_sz):
            c_hi = min(s_len, c_lo + chunk_sz)
            c_banks = (
                per_token_banks[c_lo:c_hi]
                if per_token_banks is not None
                else [active_bank] * (c_hi - c_lo)
            )
            c_spans = _coalesce_bank_spans(c_banks)
            c_active = sidecar_bank is not None and any(
                sidecar_bank.has_active_sidecar(b) for b, _, _ in c_spans
            )
            c_hook = (
                (lambda v_step, _l_idx, pm, zp, sp=c_spans: _apply_sidecar_spans(sidecar_bank, v_step, pm, zp, sp))
                if c_active
                else None
            )
            c_out = run_48_visit_pass(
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
        (lambda v_step, _l_idx, pm, zp: _apply_sidecar_spans(sidecar_bank, v_step, pm, zp, bank_spans))
        if any_active
        else None
    )
    out = run_48_visit_pass(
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
    assert_zero_forward_hooks(model, "run_zero_hook_rollout::entry")
    prompt_ids = [int(t) for t in prompt_token_ids]
    if not prompt_ids:
        raise ValueError("prompt_token_ids must be non-empty")

    if max_new_tokens <= 0:
        return RolloutResult(
            prompt_token_ids=prompt_ids,
            generated_token_ids=[],
            full_token_ids=list(prompt_ids),
            cot_truncated=False,
            decoded_assistant_text="",
        )

    tm, cfg = unwrap_inkling_text_model(model)
    dev = next(tm.parameters()).device
    unpadded_vocab = int(getattr(cfg, "unpadded_vocab_size", getattr(cfg, "vocab_size", 200_058)))
    has_tml_tokens = unpadded_vocab >= 200_058

    prefix_ids = list(prompt_ids)
    generated: list[int] = []
    if has_tml_tokens and prefix_ids[-1] == TOK_END_MESSAGE:
        opener = [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING] if effort > 0.0 else [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT]
        generated.extend(opener)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0x7FFF_FFFF_FFFF_FFFF)

    cache = create_inkling_loop_cache(cfg)
    seq_so_far = prefix_ids + generated
    budget_rem = max(0, int(max_new_tokens) - len(generated))
    tracker = PhaseBankTracker(
        sidecar_bank,
        role_bank=role_bank,
        allow_exo_role_fallback=allow_exo_role_fallback,
    )
    prefill_banks = [tracker.step_token(t) for t in seq_so_far]

    with torch.no_grad():
        inp = torch.tensor([seq_so_far], dtype=torch.long, device=dev)
        prefill_logits = _forward_48_visits_with_sidecar(
            model,
            inp,
            cache=cache,
            use_cache=True,
            logits_to_keep=1,
            sidecar_bank=sidecar_bank,
            per_token_banks=prefill_banks,
        )
        last_logits = prefill_logits[0, -1, :]

        eos_id = getattr(cfg, "eos_token_id", TOK_MODEL_END_SAMPLING if has_tml_tokens else None)
        if isinstance(eos_id, (list, tuple)):
            eos_set = {int(x) for x in eos_id}
        elif eos_id is not None:
            eos_set = {int(eos_id)}
        else:
            eos_set = set()
        if has_tml_tokens:
            eos_set.add(TOK_MODEL_END_SAMPLING)

        model_open_specials = (
            TOK_CONTENT_TEXT,
            TOK_INVOKE_TOOL_JSON,
            *_ID_TO_EXO_OP.keys(),
            TOK_END_MESSAGE,
        )
        for _ in range(budget_rem):
            if tracker.phase == "after_thinking_end":
                legal_specials: Sequence[int] = (TOK_MESSAGE_MODEL, TOK_END_MESSAGE)
            elif tracker.phase == "model_open":
                legal_specials = model_open_specials
            elif tracker.phase == "after_end_message":
                legal_specials = (TOK_MODEL_END_SAMPLING, TOK_MESSAGE_MODEL, TOK_END_MESSAGE)
            else:
                legal_specials = (TOK_END_MESSAGE,)
            nxt = _sample_next_token_seeded(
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
            step_logits = _forward_48_visits_with_sidecar(
                model,
                step_in,
                cache=cache,
                use_cache=True,
                logits_to_keep=1,
                sidecar_bank=sidecar_bank,
                active_bank=step_bank,
            )
            last_logits = step_logits[0, -1, :]

    assert_zero_forward_hooks(model, "run_zero_hook_rollout::exit")

    cot_truncated = False
    if has_tml_tokens and TOK_CONTENT_THINKING in generated:
        think_pos = generated.index(TOK_CONTENT_THINKING)
        if TOK_END_MESSAGE not in generated[think_pos + 1 :]:
            cot_truncated = True

    natural_gen = [t for t in generated if t < 199_998]
    decoded_text = tokenizer.decode(natural_gen, skip_special_tokens=True) if natural_gen else ""
    return RolloutResult(
        prompt_token_ids=prompt_ids,
        generated_token_ids=generated,
        full_token_ids=prefix_ids + generated,
        cot_truncated=cot_truncated,
        decoded_assistant_text=decoded_text,
    )


def _advance_python_comment_hinge(
    token_ids: Sequence[int],
    pieces: Sequence[str],
    *,
    start_tok: int,
    start_char: int,
    fallback_idx: int,
) -> int:
    """Advance past leading blank lines and `# ...` comment lines inside a Python block/payload
    to the first executable Python statement token, falling back to `fallback_idx` if none exists."""
    seq_len = len(token_ids)
    at_line_start = True
    in_comment = False
    for j in range(start_tok, seq_len):
        if int(token_ids[j]) >= INKLING_NATURAL_VOCAB_LIMIT:
            break
        seg = pieces[j][start_char:] if j == start_tok else pieces[j]
        for k_ch, ch in enumerate(seg):
            if in_comment:
                if ch == "\n":
                    in_comment = False
                    at_line_start = True
                continue
            if ch == "\n":
                at_line_start = True
            elif ch in (" ", "\t", "\r"):
                continue
            elif at_line_start and ch == "#":
                in_comment = True
                at_line_start = False
            elif at_line_start and ch == "`":
                rem = seg[k_ch:] + "".join(
                    pieces[m]
                    for m in range(j + 1, min(seq_len, j + 4))
                    if int(token_ids[m]) < INKLING_NATURAL_VOCAB_LIMIT
                )
                if rem.startswith("```"):
                    return fallback_idx
                return j
            else:
                return j
    return fallback_idx


def _find_markdown_code_fence_hinge(
    token_ids: Sequence[int],
    pieces: Sequence[str],
    *,
    start_idx: int,
    habitat: str = "",
) -> int | None:
    """Locate opening markdown ```` ``` ```` fence token, advancing past leading `#` comments on Python blocks."""
    seq_len = len(token_ids)
    running = ""
    fence_tok_idx: int | None = None
    fence_char_end_in_running = -1
    tok_end_offsets: list[tuple[int, int]] = []
    for idx in range(start_idx, seq_len):
        prev_len = len(running)
        running += pieces[idx]
        tok_end_offsets.append((idx, len(running)))
        if fence_tok_idx is None and "```" in running:
            fence_tok_idx = idx
            fence_pos = running.index("```")
            fence_char_end_in_running = fence_pos + 3
            if "\n" in running[fence_char_end_in_running:]:
                break
        elif fence_tok_idx is not None:
            if int(token_ids[idx]) >= INKLING_NATURAL_VOCAB_LIMIT or "\n" in running[fence_char_end_in_running:]:
                break
            if idx - fence_tok_idx >= 8:
                break
        _ = prev_len

    if fence_tok_idx is None:
        return None

    tail_after_ticks = running[fence_char_end_in_running:]
    if "\n" not in tail_after_ticks:
        return fence_tok_idx

    nl_rel = tail_after_ticks.index("\n")
    lang_tag = tail_after_ticks[:nl_rel].strip().lower()
    is_python_fence = lang_tag in ("python", "py", "python3") or (
        lang_tag == "" and habitat.strip().lower() == "python"
    )
    if not is_python_fence:
        return fence_tok_idx

    body_abs_char = fence_char_end_in_running + nl_rel + 1
    prev_end = 0
    for tok_i, end_off in tok_end_offsets:
        if body_abs_char < end_off:
            return _advance_python_comment_hinge(
                token_ids,
                pieces,
                start_tok=tok_i,
                start_char=body_abs_char - prev_end,
                fallback_idx=fence_tok_idx,
            )
        prev_end = end_off
    return _advance_python_comment_hinge(
        token_ids,
        pieces,
        start_tok=tok_end_offsets[-1][0] + 1,
        start_char=0,
        fallback_idx=fence_tok_idx,
    )


def resolve_five_hinge_anchors(
    token_ids: Sequence[int],
    tokenizer: Any,
    requested_kinds: Sequence[str],
    explicit_offsets: Sequence[int] = (),
    *,
    prompt_len: int = 0,
    habitat: str = "",
) -> list[tuple[str, int]]:
    """Locate `(anchor_kind, tok_idx)` across the `5` biological hinges + explicit token offsets."""
    seq_len = len(token_ids)
    if seq_len == 0:
        raise ValueError("Cannot resolve hinges on empty token sequence")

    kinds = [normalize_anchor_kind(k) for k in requested_kinds]
    if not kinds and not explicit_offsets:
        kinds = list(VALID_ANCHOR_KINDS)

    pieces: list[str] = []
    for tid in token_ids:
        if int(tid) < INKLING_NATURAL_VOCAB_LIMIT:
            try:
                pieces.append(tokenizer.decode([int(tid)], skip_special_tokens=False))
            except Exception:
                pieces.append("")
        else:
            pieces.append("")

    # Locate structural spans:
    think_open: int | None = None
    think_close: int | None = None
    code_hinge: int | None = None
    post_probe: int | None = None
    python_invoke_tid = EXO_CHANNEL_TOKEN_IDS.get("python")

    search_start = max(0, min(prompt_len, seq_len - 1))
    for idx in range(search_start, seq_len):
        tid = int(token_ids[idx])
        if tid == TOK_CONTENT_THINKING and think_open is None:
            think_open = idx
        elif tid == TOK_END_MESSAGE and think_open is not None and think_close is None and idx > think_open:
            think_close = idx
        if tid in _TOOL_INVOKE_IDS and code_hinge is None:
            if python_invoke_tid is not None and tid == int(python_invoke_tid):
                code_hinge = _advance_python_comment_hinge(
                    token_ids,
                    pieces,
                    start_tok=idx + 1,
                    start_char=0,
                    fallback_idx=idx,
                )
            else:
                code_hinge = idx

    if think_open is None:
        for idx, tid in enumerate(token_ids):
            if int(tid) == TOK_CONTENT_THINKING:
                think_open = idx
            elif int(tid) == TOK_END_MESSAGE and think_open is not None and think_close is None and idx > think_open:
                think_close = idx

    # Code fence ```` ``` ```` search in assistant / full sequence (skipping `#` comments on Python fences):
    if code_hinge is None:
        code_hinge = _find_markdown_code_fence_hinge(
            token_ids, pieces, start_idx=search_start, habitat=habitat
        )
    if code_hinge is None:
        code_hinge = _find_markdown_code_fence_hinge(
            token_ids, pieces, start_idx=0, habitat=habitat
        )

    # Post-probe digest: emit ONLY when `<|message_tool|>` exists after a preceding `cot_end`,
    # and NEVER alias `<|content_model_end_sampling|>` EOS!
    seen_think_open = False
    first_cot_end: int | None = None
    for idx, raw_t in enumerate(token_ids):
        t = int(raw_t)
        if t == TOK_CONTENT_THINKING:
            seen_think_open = True
        elif seen_think_open and t == TOK_END_MESSAGE:
            first_cot_end = idx
            break

    if first_cot_end is not None:
        last_tool_close: int | None = None
        in_tool_msg = False
        for idx in range(first_cot_end + 1, seq_len):
            t = int(token_ids[idx])
            if t == TOK_MESSAGE_TOOL:
                in_tool_msg = True
            elif in_tool_msg and t == TOK_END_MESSAGE:
                last_tool_close = idx
                in_tool_msg = False
        if last_tool_close is not None and last_tool_close + 1 < seq_len:
            cand_digest: int | None = None
            for idx in range(last_tool_close + 1, seq_len):
                t = int(token_ids[idx])
                if t == TOK_MODEL_END_SAMPLING:
                    break
                if t == TOK_CONTENT_THINKING:
                    cand_digest = idx
                    break
                if cand_digest is None and t != TOK_MESSAGE_MODEL:
                    cand_digest = idx
            if cand_digest is None and int(token_ids[last_tool_close + 1]) != TOK_MODEL_END_SAMPLING:
                cand_digest = last_tool_close + 1
            if cand_digest is not None and int(token_ids[cand_digest]) != TOK_MODEL_END_SAMPLING:
                post_probe = cand_digest

    # CoT mid-realization pivot (`Wait` / `Actually` / `However` / `But`, else CoT midpoint):
    t_lo = think_open if think_open is not None else search_start
    t_hi = think_close if think_close is not None else (seq_len - 1)
    cot_mid: int | None = None
    if t_hi > t_lo + 1:
        acc = ""
        for idx in range(t_lo + 1, t_hi):
            acc += pieces[idx].lower()
            if any(pw in acc for pw in _PIVOT_WORDS):
                cot_mid = idx
                break
        if cot_mid is None:
            cot_mid = (t_lo + t_hi) // 2

    span_len = max(1, seq_len - search_start)
    idx_open = think_open if think_open is not None else search_start
    idx_mid = (
        cot_mid
        if cot_mid is not None
        else min(seq_len - 1, search_start + max(0, span_len // 4))
    )
    handoff_cursor: int | None = None
    if think_close is not None:
        if think_close + 1 < seq_len and int(token_ids[think_close + 1]) == TOK_MESSAGE_MODEL:
            handoff_cursor = think_close + 1
        else:
            handoff_cursor = think_close
    else:
        for idx in range(max(search_start, (think_open + 1) if think_open is not None else search_start), seq_len):
            if int(token_ids[idx]) == TOK_MESSAGE_MODEL:
                handoff_cursor = idx
                break

    idx_end = (
        handoff_cursor
        if handoff_cursor is not None
        else min(seq_len - 1, search_start + max(0, span_len // 2))
    )
    idx_code = (
        code_hinge
        if code_hinge is not None
        else min(seq_len - 1, search_start + max(0, (3 * span_len) // 4))
    )

    resolved_by_kind: dict[str, int] = {
        "turn_open_think": max(0, min(seq_len - 1, idx_open)),
        "cot_mid_realization": max(0, min(seq_len - 1, idx_mid)),
        "cot_end_handoff": max(0, min(seq_len - 1, idx_end)),
        "code_fence_hinge": max(0, min(seq_len - 1, idx_code)),
    }
    if post_probe is not None:
        resolved_by_kind["post_probe_digest"] = max(0, min(seq_len - 1, post_probe))

    anchors: list[tuple[str, int]] = []
    seen_pairs: set[tuple[str, int]] = set()
    for k in kinds:
        if k not in resolved_by_kind:
            continue
        pos = resolved_by_kind[k]
        if (k, pos) not in seen_pairs:
            seen_pairs.add((k, pos))
            anchors.append((k, pos))

    for raw_off in explicit_offsets:
        off = int(raw_off)
        if not 0 <= off < seq_len:
            raise ValueError(f"anchor_token_offset {off} out of range 0..{seq_len}")
        inferred = "cot_mid_realization"
        for k_cand, k_pos in resolved_by_kind.items():
            if k_pos == off:
                inferred = k_cand
                break
        else:
            if off <= idx_open:
                inferred = "turn_open_think"
            elif off == idx_end:
                inferred = "cot_end_handoff"
            elif post_probe is not None and off >= post_probe:
                inferred = "post_probe_digest"
            elif off >= idx_code:
                inferred = "code_fence_hinge"
        if (inferred, off) not in seen_pairs:
            seen_pairs.add((inferred, off))
            anchors.append((inferred, off))

    return anchors


def resolve_semantic_spans(
    token_ids: Sequence[int],
    explicit_spans: Sequence[Mapping[str, Any]] = (),
    *,
    prompt_len: int = 0,
) -> list[tuple[str, int, int]]:
    """Resolve `(span_kind, start_token, end_token)` semantic spans for `attn_spans.parquet`."""
    seq_len = len(token_ids)
    out: list[tuple[str, int, int]] = []
    for sp in explicit_spans:
        sk = str(sp["span_kind"])
        lo = max(0, min(seq_len, int(sp["start_token"])))
        hi = max(lo, min(seq_len, int(sp["end_token"])))
        if hi > lo:
            out.append((sk, lo, hi))
    if out:
        return out

    # Auto-discover semantic spans (`goal_clause_0`, `self_prev_edits`, `live_traceback`) from `tml_v0` envelopes:
    cur_role: int | None = None
    span_lo = 0
    goal_idx = 0
    for idx, raw_t in enumerate(token_ids):
        tid = int(raw_t)
        if tid in (TOK_MESSAGE_USER, TOK_MESSAGE_MODEL, TOK_MESSAGE_TOOL, TOK_MESSAGE_PARENT, TOK_MESSAGE_CHILD):
            cur_role = tid
            span_lo = idx
        elif tid == TOK_END_MESSAGE and cur_role is not None:
            hi = idx + 1
            if cur_role in (TOK_MESSAGE_USER, TOK_MESSAGE_PARENT):
                out.append((f"goal_clause_{goal_idx}", span_lo, hi))
                goal_idx += 1
            elif cur_role == TOK_MESSAGE_TOOL:
                out.append(("live_traceback", span_lo, hi))
            elif cur_role == TOK_MESSAGE_MODEL and hi <= max(prompt_len, 1):
                out.append(("self_prev_edits", span_lo, hi))
            cur_role = None

    if not out and seq_len > 0:
        goal_hi = max(1, prompt_len if 0 < prompt_len <= seq_len else seq_len // 2 or 1)
        out.append(("goal_clause_0", 0, goal_hi))
    return out


def _compute_global_hub_probs_with_sink(
    attn_mod: Any,
    q_in: torch.Tensor,
    k_states: torch.Tensor,
    pos_ids: torch.Tensor,
    anchor_idx_dev: torch.Tensor,
) -> torch.Tensor:
    """Compute exact `[H_q, len(anchor_q), s_len + 1]` causal post-sink attention probabilities
    strictly at `anchor_idx_dev` (`< 16 MB`, `0` `[H_q, s_len, s_len]` `25.8 GB` allocation!)."""
    k_anc = int(anchor_idx_dev.numel())
    s_len = int(pos_ids.shape[1])
    n_heads = int(attn_mod.num_heads)
    if k_anc == 0:
        return torch.empty((n_heads, 0, s_len + 1), dtype=torch.float32)

    q_anchor = q_in.index_select(1, anchor_idx_dev)
    q_pos_ids = pos_ids.index_select(1, anchor_idx_dev)
    q_states = attn_mod.q_proj(q_anchor, q_pos_ids)  # [1, H_q, K_anc, head_dim]

    n_kv = int(k_states.shape[1])
    groups = int(attn_mod.num_key_value_groups)
    h_dim = int(q_states.shape[-1])
    q_grp = q_states.float().view(1, n_kv, groups, k_anc, h_dim)
    k_grp = k_states.float().unsqueeze(2).transpose(-1, -2)  # [1, n_kv, 1, h_dim, s_len]
    scores = torch.matmul(q_grp, k_grp).view(1, n_heads, k_anc, s_len) * float(attn_mod.scaling)

    rel_dist = q_pos_ids[0, :, None] - pos_ids[0, None, :]  # [K_anc, s_len]
    pos_bias = attn_mod.relative_position_bias(q_anchor, rel_dist, q_pos_ids)
    sinks = attn_mod.sink_proj(q_anchor).transpose(1, 2).unsqueeze(-1)

    scores = scores + pos_bias.float()
    scores = scores.masked_fill((rel_dist < 0)[None, None, :, :], float("-inf"))
    combined = torch.cat([scores, sinks.float()], dim=-1)
    return F.softmax(combined, dim=-1)[0].detach().cpu().to(torch.float32)  # [H_q, K_anc, s_len + 1]


def _compute_v41_whitened_lag4_cos_at_anchors(
    v41_seq_hidden: torch.Tensor | None,
    pos_list: Sequence[int],
) -> list[float | None]:
    """Compute `v41_whitened_max_lag4_cos` with exact `d == 2304` carrier outlier pre-masking
    + `6.0 * bulk_rms` clipping via `whiten_visit41_vector` (`Beta P0-3b`, `S3 P0-4`)."""
    if v41_seq_hidden is None or int(v41_seq_hidden.shape[0]) <= 1:
        return [None for _ in pos_list]

    s_len = int(v41_seq_hidden.shape[0])
    d = int(v41_seq_hidden.shape[1])
    mu41 = v41_seq_hidden.double().mean(dim=0)
    outlier_mask = resolve_outlier_coords_for_dim(d)
    valid_outliers = [int(c) for c in outlier_mask if 0 <= int(c) < d]
    n_bulk = max(1, d - len(valid_outliers))
    cached_unit: dict[int, torch.Tensor | None] = {}

    def _unit_at(tok_i: int) -> torch.Tensor | None:
        if tok_i in cached_unit:
            return cached_unit[tok_i]
        centered = v41_seq_hidden[tok_i].double() - mu41
        if valid_outliers:
            centered = centered.clone()
            centered[valid_outliers] = 0.0
        bulk_rms = float(torch.sqrt((centered * centered).sum() / float(n_bulk)).item())
        if math.isfinite(bulk_rms) and bulk_rms > 1e-12:
            clip_cap = 6.0 * bulk_rms
            centered = centered.clamp(-clip_cap, clip_cap)
        unit = whiten_visit41_vector(
            centered,
            mu_bg=None,
            sigma_inv_is_identity=True,
            outlier_coords=valid_outliers,
        )
        cached_unit[tok_i] = unit
        return unit

    out: list[float | None] = []
    for p_tok in pos_list:
        idx = int(p_tok)
        if idx < 1 or idx >= s_len:
            out.append(None)
            continue
        cur_u = _unit_at(idx)
        hist = [
            u
            for prev_i in range(max(0, idx - 4), idx)
            if (u := _unit_at(prev_i)) is not None
        ]
        if cur_u is None or not hist:
            out.append(None)
            continue
        max_cos, _, _ = evaluate_multilag_whitened_rut(cur_u, hist, max_rut_lag=4)
        out.append(max_cos)
    return out


@dataclass(slots=True)
class SequenceHarvest:
    """Single-sequence `48`-visit forward harvest at `anchor_positions`."""

    mlp_in_anchors: torch.Tensor        # bfloat16 [K, n_sites, D]
    resid_post_anchors: torch.Tensor    # bfloat16 [K, n_sites, D]
    expert_fires_by_anchor: list[list[tuple[int, int, list[int], list[float]]]]
    attn_spans_by_anchor: list[list[tuple[int, int, str, float]]]
    orient_entropy_by_anchor: list[float]
    opcode_margin_by_anchor: list[float | None]
    v41_lag4_cos_by_anchor: list[float | None]
    channel_by_anchor: list[str]
    emitted_token_by_anchor: list[int | None] = ()  # type: ignore[assignment]


def _parse_explicit_token_id_list(
    raw_items: Sequence[Any],
    vocab_eff: int,
    source_repr: Any,
) -> list[int]:
    if isinstance(raw_items, (str, bytes)):
        raise ValueError(f"Unsupported explicit token list in route_score_domain {source_repr!r}")
    parsed: list[int] = []
    for raw_item in raw_items:
        if isinstance(raw_item, bool):
            raise ValueError(f"Boolean token ID rejected in route_score_domain {source_repr!r}")
        tid = int(raw_item)
        if not 0 <= tid < vocab_eff or tid == 200_054:
            raise ValueError(
                f"Token ID {tid} out of valid range 0..{vocab_eff} (excluding 200054) in route_score_domain {source_repr!r}"
            )
        parsed.append(tid)
    cand = sorted(set(parsed))
    if not cand:
        raise ValueError(
            f"route_score_domain explicit token_ids requires >= 1 valid ID in 0..{vocab_eff}, got {source_repr!r}"
        )
    return cand


def _resolve_route_score_domain(
    route_score_domain: Any,
    vocab_eff: int,
) -> tuple[str, list[int] | None]:
    """Resolve `route_score_domain` (`'exo_13'` / `'exo_isa_13'`, `'exo_13_and_text'`, `'ordinary_vocab'`,
    `'full_vocab'`, `'post_sigmoid_128'`, `'tokens:1,2,3'`, or `{'token_ids': [...]}`) `1:1` with Rust `RouteScoreDomain`."""
    if route_score_domain is None:
        domain_str = "exo_13"
    elif isinstance(route_score_domain, str):
        domain_str = route_score_domain.strip().lower()
        if domain_str.startswith("tokens:"):
            parts = [p.strip() for p in domain_str[len("tokens:") :].split(",") if p.strip()]
            if not parts:
                raise ValueError(f"Empty ExplicitTokens CSV in route_score_domain {route_score_domain!r}")
            csv_ids: list[int] = []
            for part in parts:
                try:
                    csv_ids.append(int(part, 10))
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid integer token ID {part!r} in route_score_domain {route_score_domain!r}"
                    ) from exc
            return ("token_ids", _parse_explicit_token_id_list(csv_ids, vocab_eff, route_score_domain))
    elif isinstance(route_score_domain, Mapping):
        raw_ids = route_score_domain.get("token_ids")
        if raw_ids is None and "explicit_tokens" in route_score_domain:
            raw_ids = route_score_domain.get("explicit_tokens")
        if raw_ids is not None:
            if not isinstance(raw_ids, Sequence):
                raise ValueError(f"Expected sequence for token_ids in route_score_domain {route_score_domain!r}")
            return ("token_ids", _parse_explicit_token_id_list(raw_ids, vocab_eff, route_score_domain))
        domain_str = str(route_score_domain.get("kind") or route_score_domain.get("domain") or "").strip().lower()
    elif isinstance(route_score_domain, Sequence) and not isinstance(route_score_domain, (bytes, bytearray)):
        return ("token_ids", _parse_explicit_token_id_list(route_score_domain, vocab_eff, route_score_domain))
    else:
        raise ValueError(f"Unsupported route_score_domain {route_score_domain!r}")

    if domain_str in ("exo_13", "exo_isa_13", "exo_channels"):
        return ("exo_13", sorted({int(tid) for tid in _ID_TO_EXO_OP if 0 <= int(tid) < vocab_eff}))
    if domain_str in ("exo_13_and_text", "model_open"):
        cands = sorted(
            {
                int(tid)
                for tid in (*_ID_TO_EXO_OP.keys(), TOK_CONTENT_TEXT, TOK_INVOKE_TOOL_JSON, TOK_END_MESSAGE)
                if 0 <= int(tid) < vocab_eff
            }
        )
        return ("exo_13_and_text", cands)
    if domain_str in ("ordinary_vocab", "natural_vocab"):
        return ("ordinary_vocab", None)
    if domain_str == "full_vocab":
        return ("full_vocab", None)
    if domain_str in ("post_sigmoid_128", "post_sigmoid128"):
        return ("post_sigmoid_128", None)
    raise ValueError(
        f"Unsupported route_score_domain {route_score_domain!r}; "
        "expected 'exo_13'/'exo_isa_13', 'exo_13_and_text', 'ordinary_vocab', 'full_vocab', "
        "'post_sigmoid_128', 'tokens:...', or {'token_ids': [...]}"
    )


def capture_sequence_48_visits_zero_hooks(
    model: torch.nn.Module,
    token_ids: Sequence[int],
    *,
    site_steps: Sequence[int],
    anchor_positions: Sequence[int],
    named_spans: Sequence[tuple[str, int, int]],
    anchor_kinds: Sequence[str] | None = None,
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
    sidecar_bank: Any = None,
    active_bank: str = BASE_BANK,
    per_token_banks: Sequence[str] | None = None,
    route_score_domain: Any = "exo_13",
) -> SequenceHarvest:
    """Execute one clean `torch.no_grad()` `48`-visit forward pass via `run_48_visit_pass` with **`0` forward hooks**."""
    assert_zero_forward_hooks(model, "capture_sequence_48_visits_zero_hooks")

    backbone = unwrap_inkling_text_backbone(model)
    tm = backbone.text_model
    cfg = backbone.text_config
    dev = next(tm.parameters()).device
    s_len = len(token_ids)
    d_hidden = int(cfg.hidden_size)
    ordered_steps = [int(s) for s in site_steps]

    pos_list = [int(p) for p in anchor_positions]
    if not pos_list:
        empty_states = torch.empty((0, len(ordered_steps), d_hidden), dtype=torch.bfloat16)
        return SequenceHarvest(
            mlp_in_anchors=empty_states,
            resid_post_anchors=empty_states.clone(),
            expert_fires_by_anchor=[],
            attn_spans_by_anchor=[],
            orient_entropy_by_anchor=[],
            opcode_margin_by_anchor=[],
            v41_lag4_cos_by_anchor=[],
            channel_by_anchor=[],
            emitted_token_by_anchor=[],
        )

    for p in pos_list:
        if not 0 <= p < s_len:
            raise ValueError(f"Anchor tok_idx {p} out of 0..{s_len}")
    pos_idx_cpu = torch.tensor(pos_list, dtype=torch.long)
    pos_idx_dev = pos_idx_cpu.to(dev)
    step_set = set(ordered_steps)

    if per_token_banks is not None:
        bank_spans = _coalesce_bank_spans(per_token_banks)
    elif sidecar_bank is not None and active_bank in (BASE_BANK, "auto"):
        bank_spans = _coalesce_bank_spans(
            resolve_phase_banks_for_tokens(token_ids, sidecar_bank=sidecar_bank)
        )
    else:
        bank_spans = [(active_bank, 0, s_len)]

    any_active_sidecar = sidecar_bank is not None and any(
        sidecar_bank.has_active_sidecar(b) for b, _, _ in bank_spans
    )

    work_cache = create_inkling_loop_cache(cfg, device=dev)
    input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=dev)

    step_mlp_in: dict[int, torch.Tensor] = {}
    step_resid_post: dict[int, torch.Tensor] = {}
    step_router_top: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    global_attn_probs: dict[int, torch.Tensor] = {}
    v41_seq_hidden: torch.Tensor | None = None

    def _sidecar_hook(v_step: int, _layer_idx: int, post_mlp: torch.Tensor, z_pre: torch.Tensor) -> torch.Tensor:
        return _apply_sidecar_spans(sidecar_bank, v_step, post_mlp, z_pre, bank_spans)

    def _visit_observer(v_step: int, resid_post: torch.Tensor, trace: VisitStepTrace) -> None:
        nonlocal v41_seq_hidden
        layer_idx = trace.layer_idx
        if layer_idx in GLOBAL_HUB_LAYERS and named_spans and trace.q_in is not None:
            lyr = tm.layers[layer_idx]
            global_attn_probs[v_step] = _compute_global_hub_probs_with_sink(
                lyr.self_attn,
                trace.q_in,
                work_cache.layers[trace.cache_layer_idx].keys,
                trace.position_ids,
                pos_idx_dev,
            )

        if v_step == VISIT_41_COMMITMENT_IDX:
            v41_seq_hidden = resid_post[0].detach().float().cpu()

        if v_step in step_set:
            assert trace.mlp_in is not None
            assert trace.router_indices is not None and trace.router_weights is not None
            z_cpu = trace.mlp_in[0].detach().cpu().index_select(0, pos_idx_cpu).to(torch.bfloat16)
            h_cpu = resid_post[0].detach().cpu().index_select(0, pos_idx_cpu).to(torch.bfloat16)
            step_mlp_in[v_step] = z_cpu
            step_resid_post[v_step] = h_cpu
            ri_cpu = trace.router_indices.view(s_len, -1).detach().cpu().index_select(0, pos_idx_cpu)
            rw_cpu = trace.router_weights.view(s_len, -1).detach().float().cpu().index_select(0, pos_idx_cpu)
            step_router_top[v_step] = (ri_cpu, rw_cpu, layer_idx)

    embed_overlay_fn = getattr(sidecar_bank, "embed_overlay_fn", None) if sidecar_bank is not None else None
    unembed_overlay_fn = getattr(sidecar_bank, "unembed_overlay_fn", None) if sidecar_bank is not None else None

    with torch.no_grad():
        pass_out = run_48_visit_pass(
            backbone,
            input_ids,
            cache=work_cache,
            use_cache=True,
            return_logits=False,
            post_mlp_hook=_sidecar_hook if any_active_sidecar else None,
            embed_overlay_fn=embed_overlay_fn,
            visit_observer=_visit_observer,
            capture_router_in_observer=True,
            topology=topology,
        )
        anchor_normed = pass_out.last_hidden_state[0].index_select(0, pos_idx_dev)
        anchor_logits = backbone.project_logits(anchor_normed, unembed_overlay_fn=unembed_overlay_fn)

        unpadded_vocab = int(getattr(cfg, "unpadded_vocab_size", anchor_logits.shape[-1]))
        vocab_eff = min(unpadded_vocab, int(anchor_logits.shape[-1]))
        anchor_logits = anchor_logits[:, :vocab_eff].cpu()
        log_p = F.log_softmax(anchor_logits.double(), dim=-1)
        p = log_p.exp()
        entropies = (-(p * log_p).sum(dim=-1).clamp_min(0.0)).tolist()
        top1_ids = torch.argmax(anchor_logits, dim=-1).tolist()

        domain_mode, domain_ids = _resolve_route_score_domain(route_score_domain, vocab_eff)
        margins: list[float | None] = []
        kind_iter: Sequence[str | None] = (
            [None] * len(pos_list) if anchor_kinds is None else list(anchor_kinds)
        )
        ordinary_eff = min(INKLING_NATURAL_VOCAB_LIMIT, vocab_eff)
        router_rw_last = step_router_top[ordered_steps[-1]][1] if ordered_steps else None
        for a_idx, (row_logits, raw_kind) in enumerate(zip(anchor_logits, kind_iter)):
            is_handoff = (
                raw_kind is None
                or normalize_anchor_kind(raw_kind) == AnchorKind.COT_END_HANDOFF.value
            )
            if domain_mode in ("exo_13", "exo_13_and_text") and not is_handoff:
                margins.append(None)
            elif domain_mode == "post_sigmoid_128":
                if router_rw_last is not None and int(router_rw_last.shape[-1]) >= 2:
                    rw_vals = torch.topk(router_rw_last[a_idx], k=2).values
                    margins.append(float((rw_vals[0] - rw_vals[1]).item()))
                else:
                    margins.append(0.0)
            elif domain_ids is not None:
                if len(domain_ids) >= 2:
                    op_vals = torch.topk(row_logits[domain_ids], k=2).values
                    margins.append(float((op_vals[0] - op_vals[1]).item()))
                elif vocab_eff >= 2:
                    all_vals = torch.topk(row_logits, k=2).values
                    margins.append(float((all_vals[0] - all_vals[1]).item()))
                else:
                    margins.append(0.0)
            elif domain_mode == "ordinary_vocab":
                if ordinary_eff >= 2:
                    ord_vals = torch.topk(row_logits[:ordinary_eff], k=2).values
                    margins.append(float((ord_vals[0] - ord_vals[1]).item()))
                else:
                    margins.append(0.0)
            else:
                full_row = row_logits.clone()
                if 200_054 < vocab_eff:
                    full_row[200_054] = float("-inf")
                if vocab_eff >= 2:
                    all_vals = torch.topk(full_row, k=2).values
                    margins.append(float((all_vals[0] - all_vals[1]).item()))
                else:
                    margins.append(0.0)

    assert_zero_forward_hooks(model, "capture_sequence_48_visits_zero_hooks::exit")

    mlp_in_stacked = torch.stack([step_mlp_in[s] for s in ordered_steps], dim=1)       # [K, n_sites, D]
    resid_post_stacked = torch.stack([step_resid_post[s] for s in ordered_steps], dim=1)
    v41_cos_list = _compute_v41_whitened_lag4_cos_at_anchors(v41_seq_hidden, pos_list)

    k_anchors = len(pos_list)
    ef_by_anchor: list[list[tuple[int, int, list[int], list[float]]]] = [[] for _ in range(k_anchors)]
    for s in ordered_steps:
        ri_mat, rw_mat, l_idx = step_router_top[s]
        for ef_list, ri_row, rw_row in zip(ef_by_anchor, ri_mat, rw_mat):
            ids8, w8 = pad_or_trim_top8(ri_row.tolist(), rw_row.tolist())
            ef_list.append((s, l_idx, ids8, w8))

    as_by_anchor: list[list[tuple[int, int, str, float]]] = [[] for _ in range(k_anchors)]
    for v_step, probs_hkt in sorted(global_attn_probs.items()):
        n_heads = int(probs_hkt.shape[0])
        for a_i, p_tok in enumerate(pos_list):
            for skind, sp_lo, sp_hi in named_spans:
                eff_hi = min(sp_hi, p_tok + 1)
                for h_id in range(n_heads):
                    mass = float(probs_hkt[h_id, a_i, sp_lo:eff_hi].sum().item()) if eff_hi > sp_lo else 0.0
                    as_by_anchor[a_i].append((v_step, h_id, skind, mass))

    channels: list[str] = []
    emitted_tokens: list[int | None] = []
    for p_tok, top1_id in zip(pos_list, top1_ids):
        cur_tid = int(token_ids[p_tok])
        nxt_tid = int(token_ids[p_tok + 1]) if p_tok + 1 < s_len else int(top1_id)
        ch = _ID_TO_CHANNEL_NAME.get(cur_tid) or _ID_TO_CHANNEL_NAME.get(nxt_tid) or "content_text"
        channels.append(ch)
        emitted_tokens.append(nxt_tid)

    return SequenceHarvest(
        mlp_in_anchors=mlp_in_stacked,
        resid_post_anchors=resid_post_stacked,
        expert_fires_by_anchor=ef_by_anchor,
        attn_spans_by_anchor=as_by_anchor,
        orient_entropy_by_anchor=entropies,
        opcode_margin_by_anchor=margins,
        v41_lag4_cos_by_anchor=v41_cos_list,
        channel_by_anchor=channels,
        emitted_token_by_anchor=emitted_tokens,
    )


def run_capture_spec(
    spec: Mapping[str, Any] | Path | str,
    *,
    checkpoint_dir: Path | str | None = None,
    model: torch.nn.Module | None = None,
    tokenizer: Any = None,
    out_dir_override: Path | str | None = None,
    arm: str = "stock",
    run_id: str = "capture_v2_3",
    sidecar_bank: Any = None,
    cartridge_manifest_path: Path | str | None = None,
    active_bank: str = "Base",
) -> BundlePaths:
    """Execute a `CaptureSpecManifest` (`Ticket 1`) and write the unified `Parquet ⋈ states.safetensors` bundle."""
    if isinstance(spec, (Path, str)):
        manifest = json.loads(Path(spec).read_text(encoding="utf-8"))
    else:
        manifest = dict(spec)

    if model is None or tokenizer is None:
        ckpt = checkpoint_dir or manifest.get("checkpoint_dir")
        if not ckpt:
            raise ValueError("checkpoint_dir or pre-loaded (model, tokenizer) is required for run_capture_spec")
        model, tokenizer = load_inkling_model_and_tokenizer(ckpt)

    assert_zero_forward_hooks(model, "run_capture_spec")
    arm_norm = normalize_arm_name(arm)
    topology = INKLING_2_MINI_3PASS
    total_steps = topology.total_visit_steps

    raw_steps = manifest.get("site_steps") or []
    site_steps = (
        [int(s["step"] if isinstance(s, Mapping) else s) for s in raw_steps]
        if raw_steps
        else list(range(total_steps))
    )
    for s in site_steps:
        if not 0 <= s < total_steps:
            raise ValueError(f"site_step {s} out of range 0..{total_steps}")
    _ = [visit_step_to_coord(s, topology) for s in site_steps]

    default_kinds = [normalize_anchor_kind(k) for k in (manifest.get("anchor_kinds") or [])]
    default_route_domain = manifest.get("route_score_domain", "exo_13")
    base_seed = int(manifest.get("seed") if manifest.get("seed") is not None else 42)
    out_dir = Path(out_dir_override) if out_dir_override is not None else Path(manifest["out_dir"])

    items = manifest.get("items") or []
    if not items:
        raise ValueError("CaptureSpecManifest.items must be non-empty")

    tm, text_cfg = unwrap_inkling_text_model(model)
    d_hidden = int(getattr(text_cfg, "hidden_size", 64))
    base_moe_inter = int(getattr(text_cfg, "moe_intermediate_size", 32))

    owned_sidecar_bank: VisitStepSidecarBank | None = None
    eff_sidecar_bank = sidecar_bank
    raw_cart_path = cartridge_manifest_path or manifest.get("cartridge_manifest_path")
    if eff_sidecar_bank is None and raw_cart_path is not None:
        raw_cart = json.loads(Path(raw_cart_path).read_text(encoding="utf-8"))
        owned_sidecar_bank = VisitStepSidecarBank.from_cartridge_manifest(
            raw_cart,
            d_model=d_hidden,
            base_m=base_moe_inter,
            topology=topology,
            device=next(tm.parameters()).device,
        )
        owned_sidecar_bank.bind_model(model, tm)
        eff_sidecar_bank = owned_sidecar_bank

    anchors_out: list[AnchorRecord] = []
    ef_out: list[ExpertFireRecord] = []
    as_out: list[AttnSpanRecord] = []
    mlp_chunks: list[torch.Tensor] = []
    res_chunks: list[torch.Tensor] = []

    first_anchor_by_item: dict[str, int] = {}
    anchor_by_item_and_kind: dict[tuple[str, str], int] = {}

    try:
        for item_idx, item in enumerate(items):
            item_id = str(item["item_id"])
            habitat = str(item.get("habitat") or "default")
            role_stance = str(item.get("role_stance") or "implementer")
            role_bank_cand = (
                active_bank
                if active_bank not in ("Base", "auto")
                else f"ExoRole:{role_stance}"
            )
            effort = parse_tml_effort(item.get("effort"))
            prompt_ids = encode_prompt_for_inkling(
                tokenizer,
                prompt_wire=item.get("prompt_wire"),
                prompt_token_ids=item.get("prompt_token_ids") or (),
                effort=effort,
            )
            max_rollout = int(item["rollout_max_tokens"]) if item.get("rollout_max_tokens") is not None else 0
            rollout = run_zero_hook_rollout(
                model,
                tokenizer,
                prompt_ids,
                max_new_tokens=max_rollout,
                seed=base_seed + item_idx,
                effort=effort,
                sidecar_bank=eff_sidecar_bank,
                role_bank=role_bank_cand,
            )

            req_kinds = [normalize_anchor_kind(k) for k in (item.get("anchor_kinds") or default_kinds)]
            explicit_offs = [int(o) for o in (item.get("anchor_token_offsets") or ())]
            hinge_pairs = resolve_five_hinge_anchors(
                rollout.full_token_ids,
                tokenizer,
                req_kinds,
                explicit_offs,
                prompt_len=len(rollout.prompt_token_ids),
                habitat=habitat,
            )
            if not hinge_pairs:
                continue
            spans = resolve_semantic_spans(
                rollout.full_token_ids,
                item.get("named_token_spans") or (),
                prompt_len=len(rollout.prompt_token_ids),
            )
            token_banks = (
                resolve_phase_banks_for_tokens(
                    rollout.full_token_ids,
                    sidecar_bank=eff_sidecar_bank,
                    role_bank=role_bank_cand,
                )
                if eff_sidecar_bank is not None
                else None
            )
            item_route_domain = item.get("route_score_domain", default_route_domain)

            harvest = capture_sequence_48_visits_zero_hooks(
                model,
                rollout.full_token_ids,
                site_steps=site_steps,
                anchor_positions=[pos for _, pos in hinge_pairs],
                named_spans=spans,
                anchor_kinds=[ak for ak, _ in hinge_pairs],
                topology=topology,
                sidecar_bank=eff_sidecar_bank,
                active_bank=active_bank,
                per_token_banks=token_banks,
                route_score_domain=item_route_domain,
            )
            mlp_chunks.append(harvest.mlp_in_anchors)
            res_chunks.append(harvest.resid_post_anchors)

            parent_item_id = item.get("parent_item_id")
            explicit_h0 = item.get("h0_pass")
            h0_val = bool(explicit_h0) if explicit_h0 is not None else (not rollout.cot_truncated)
            bounced_val = bool(item.get("bounced", False))
            preview = (rollout.decoded_assistant_text or (item.get("prompt_wire") or ""))[:160]
            raw_repo_slug = item.get("repo_slug")
            repo_slug_val = str(raw_repo_slug).strip() if raw_repo_slug else None
            raw_traj_role = item.get("trajectory_role")
            if raw_traj_role:
                traj_role_val = str(raw_traj_role).strip()
            elif parent_item_id is not None:
                traj_role_val = f"cf_sibling:{item_idx}"
            else:
                traj_role_val = "primary"

            prev_aid_in_item: int | None = None
            for local_i, (akind, tok_pos) in enumerate(hinge_pairs):
                aid = len(anchors_out)
                if local_i == 0:
                    if parent_item_id is not None and str(parent_item_id) in first_anchor_by_item:
                        pid = anchor_by_item_and_kind.get(
                            (str(parent_item_id), akind),
                            first_anchor_by_item[str(parent_item_id)],
                        )
                    else:
                        pid = None
                    first_anchor_by_item[item_id] = aid
                else:
                    pid = prev_aid_in_item
                prev_aid_in_item = aid
                anchor_by_item_and_kind[(item_id, akind)] = aid

                anchors_out.append(
                    AnchorRecord(
                        anchor_id=aid,
                        parent_anchor_id=pid,
                        run_id=run_id,
                        task_id=item_id,
                        arm=arm_norm,
                        habitat=habitat,
                        actor_id=str(item.get("actor_id") or "root"),
                        role_stance=role_stance,
                        turn_seq=int(item.get("turn_seq", 0)),
                        anchor_kind=akind,
                        tok_idx=tok_pos,
                        channel=harvest.channel_by_anchor[local_i],
                        exit_code=None if item.get("exit_code") is None else int(item["exit_code"]),
                        mutated=None if item.get("mutated") is None else bool(item["mutated"]),
                        bounced=bounced_val,
                        kv_tokens=len(rollout.full_token_ids),
                        orient_entropy_nats=harvest.orient_entropy_by_anchor[local_i],
                        opcode_margin_logits=harvest.opcode_margin_by_anchor[local_i],
                        v41_whitened_max_lag4_cos=harvest.v41_lag4_cos_by_anchor[local_i],
                        h0_pass=h0_val,
                        payload_preview=preview,
                        obs_preview=str(item.get("obs_preview") or "")[:160],
                        emitted_token_id=harvest.emitted_token_by_anchor[local_i],
                        repo_slug=repo_slug_val,
                        trajectory_role=traj_role_val,
                    )
                )
                for v_idx, l_idx, ids8, w8 in harvest.expert_fires_by_anchor[local_i]:
                    ef_out.append(
                        ExpertFireRecord(
                            anchor_id=aid,
                            visit_idx=v_idx,
                            layer=l_idx,
                            top8_ids=ids8,
                            top8_weights=w8,
                        )
                    )
                for v_idx, h_id, skind, mass in harvest.attn_spans_by_anchor[local_i]:
                    as_out.append(
                        AttnSpanRecord(
                            anchor_id=aid,
                            visit_idx=v_idx,
                            head_id=h_id,
                            span_kind=skind,
                            attn_mass=mass,
                        )
                    )
    finally:
        if owned_sidecar_bank is not None:
            owned_sidecar_bank.unbind_model()

    mlp_all = (
        torch.cat(mlp_chunks, dim=0)
        if mlp_chunks
        else torch.empty((0, len(site_steps), d_hidden), dtype=torch.bfloat16)
    )
    res_all = (
        torch.cat(res_chunks, dim=0)
        if res_chunks
        else torch.empty((0, len(site_steps), d_hidden), dtype=torch.bfloat16)
    )
    return write_unified_bundle(
        out_dir,
        anchors=anchors_out,
        mlp_in=mlp_all,
        resid_post=res_all,
        site_visits=site_steps,
        expert_fires=ef_out,
        attn_spans=as_out,
        extra_metadata={"ticket": "CaptureSpec", "run_id": run_id},
    )
