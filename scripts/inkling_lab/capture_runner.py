"""Ticket-1 (`CaptureSpec`, `D2`) declarative `0`-hook rollout & `48`-visit forward harvester.

Consumes Rust `CaptureSpecManifest` JSON (`crates/portia-core/src/exo/lab_bridge.rs`):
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
from worker_common.banks import (
    INKLING_2_MINI_3PASS,
    RecurrentLoopTopology,
    visit_step_to_coord,
    visit_to_cache_idx,
)
from worker_common.grammar import PlainVocabCodec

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
_TOOL_INVOKE_IDS: frozenset[int] = frozenset({*EXO_CHANNEL_TOKEN_IDS.values(), TOK_INVOKE_TOOL_JSON})
_ID_TO_CHANNEL_NAME: dict[int, str] = {
    **{tid: name for name, tid in EXO_CHANNEL_TOKEN_IDS.items()},
    TOK_INVOKE_TOOL_JSON: "invoke_tool_json",
    TOK_CONTENT_TEXT: "content_text",
}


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
    """Format continuous thinking effort cleanly (`0.99`, `0.9`, `0.0`)."""
    milli = round(effort * 1000.0)
    if milli == 0:
        return "0.0"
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
) -> tuple[Any, Any]:
    """Load an `Inkling2LoopForCausalLM` checkpoint + fast tokenizer with single-thread BLAS hygiene."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ckpt = Path(checkpoint_dir)
    local_only = ckpt.exists()
    resolved_dev = (
        str(device)
        if device is not None
        else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    model_kwargs: dict[str, Any] = {"local_files_only": local_only}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    elif resolved_dev.startswith("cuda"):
        model_kwargs["torch_dtype"] = torch.bfloat16
    if resolved_dev.startswith("cuda"):
        model_kwargs["device_map"] = {"": resolved_dev}

    model = AutoModelForCausalLM.from_pretrained(str(ckpt), **model_kwargs)
    if not resolved_dev.startswith("cuda"):
        model = model.to(resolved_dev)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=local_only)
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
        if "<|message_system|>" not in wire_text:
            eff_str = format_effort_scalar(effort)
            sys_hdr = f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
            wire_text = sys_hdr + wire_text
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
) -> int:
    """Sample 1 token reproducibly on CPU from `logits_1d` (`T=1.0`, `min_p=0.02` default)."""
    scores = logits_1d.detach().float().cpu()
    if unpadded_limit is not None and 0 < unpadded_limit < int(scores.shape[0]):
        scores = scores[:unpadded_limit].clone()
    if int(scores.shape[0]) > 200_054:
        scores[200_054] = float("-inf")
    if temperature <= 1e-8:
        return int(torch.argmax(scores).item())
    scaled = scores / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    if min_p > 0.0:
        p_max = float(probs.max().item())
        keep = probs >= (p_max * float(min_p))
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum().clamp_min(1e-20)
    picked = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(picked[0].item())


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
) -> RolloutResult:
    """Run autoregressive rollout with **`0` forward hooks** attached to `model`."""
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

    tm = getattr(model, "model", model)
    cfg = getattr(tm, "config", model.config)
    dev = next(model.parameters()).device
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

    with torch.no_grad():
        inp = torch.tensor([seq_so_far], dtype=torch.long, device=dev)
        out = model(input_ids=inp, cache=cache, use_cache=True, logits_to_keep=1)
        last_logits = out.logits[0, -1, :]

        eos_id = getattr(cfg, "eos_token_id", TOK_MODEL_END_SAMPLING if has_tml_tokens else None)
        if isinstance(eos_id, (list, tuple)):
            eos_set = {int(x) for x in eos_id}
        elif eos_id is not None:
            eos_set = {int(eos_id)}
        else:
            eos_set = set()
        if has_tml_tokens:
            eos_set.add(TOK_MODEL_END_SAMPLING)

        for _ in range(budget_rem):
            nxt = _sample_next_token_seeded(
                last_logits,
                gen,
                temperature=temperature,
                min_p=min_p,
                unpadded_limit=unpadded_vocab,
            )
            generated.append(nxt)
            if nxt in eos_set:
                break
            step_in = torch.tensor([[nxt]], dtype=torch.long, device=dev)
            out = model(input_ids=step_in, cache=cache, use_cache=True, logits_to_keep=1)
            last_logits = out.logits[0, -1, :]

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


def resolve_five_hinge_anchors(
    token_ids: Sequence[int],
    tokenizer: Any,
    requested_kinds: Sequence[str],
    explicit_offsets: Sequence[int] = (),
    *,
    prompt_len: int = 0,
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
        if int(tid) < 199_998:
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

    search_start = max(0, min(prompt_len, seq_len - 1))
    for idx in range(search_start, seq_len):
        tid = int(token_ids[idx])
        if tid == TOK_CONTENT_THINKING and think_open is None:
            think_open = idx
        elif tid == TOK_END_MESSAGE and think_open is not None and think_close is None and idx > think_open:
            think_close = idx
        if tid in _TOOL_INVOKE_IDS and code_hinge is None:
            code_hinge = idx

    if think_open is None:
        for idx, tid in enumerate(token_ids):
            if int(tid) == TOK_CONTENT_THINKING:
                think_open = idx
            elif int(tid) == TOK_END_MESSAGE and think_open is not None and think_close is None and idx > think_open:
                think_close = idx

    # Code fence ```` ``` ```` search in assistant / full sequence:
    if code_hinge is None:
        running = ""
        for idx in range(search_start, seq_len):
            running += pieces[idx]
            if "```" in running:
                code_hinge = idx
                break
    if code_hinge is None:
        running = ""
        for idx in range(seq_len):
            running += pieces[idx]
            if "```" in running:
                code_hinge = idx
                break

    # Post-probe digest: model cursor after `<|message_tool|>` / `<|message_parent|>`, else tail cursor:
    last_obs_end: int | None = None
    in_obs = False
    for idx, tid in enumerate(token_ids):
        t = int(tid)
        if t in (TOK_MESSAGE_TOOL, TOK_MESSAGE_PARENT, TOK_MESSAGE_CHILD, TOK_CONTENT_TOOL_ERROR):
            in_obs = True
        elif in_obs and t == TOK_END_MESSAGE:
            last_obs_end = idx
            in_obs = False
    if last_obs_end is not None:
        post_probe = min(seq_len - 1, last_obs_end + 1)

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

    # Deterministic well-ordered fallbacks across `[search_start .. seq_len - 1]` so all 5 hinges resolve cleanly:
    span_len = max(1, seq_len - search_start)
    idx_open = think_open if think_open is not None else search_start
    idx_mid = (
        cot_mid
        if cot_mid is not None
        else min(seq_len - 1, search_start + max(0, span_len // 4))
    )
    idx_end = (
        think_close
        if think_close is not None
        else min(seq_len - 1, search_start + max(0, span_len // 2))
    )
    idx_code = (
        code_hinge
        if code_hinge is not None
        else min(seq_len - 1, search_start + max(0, (3 * span_len) // 4))
    )
    idx_probe = post_probe if post_probe is not None else (seq_len - 1)

    resolved_by_kind: dict[str, int] = {
        "turn_open_think": max(0, min(seq_len - 1, idx_open)),
        "cot_mid_realization": max(0, min(seq_len - 1, idx_mid)),
        "cot_end_handoff": max(0, min(seq_len - 1, idx_end)),
        "code_fence_hinge": max(0, min(seq_len - 1, idx_code)),
        "post_probe_digest": max(0, min(seq_len - 1, idx_probe)),
    }

    anchors: list[tuple[str, int]] = []
    seen_pairs: set[tuple[str, int]] = set()
    for k in kinds:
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
            elif off >= idx_probe:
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
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    pos_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute exact `[H_q, T, T + 1]` causal post-sink attention probabilities on a Global hub (`L5/L11/L17/L23`)."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import repeat_kv

    q_states = attn_mod.q_proj(q_in, pos_ids)
    k_states = attn_mod.k_proj(k_in, cache=None, cache_offset=0)
    _ = v_in

    q_len = int(q_in.shape[1])
    q_pos = pos_ids[0]
    rel_dist = q_pos[:, None] - q_pos[None, :]
    pos_bias = attn_mod.relative_position_bias(q_in, rel_dist, pos_ids)
    sinks = attn_mod.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)

    k_rep = repeat_kv(k_states, int(attn_mod.num_key_value_groups))
    scores = torch.matmul(q_states.float(), k_rep.float().transpose(2, 3)) * float(attn_mod.scaling)
    scores = scores + pos_bias.float()
    causal_disallow = rel_dist < 0
    scores = scores.masked_fill(causal_disallow[None, None, :, :], float("-inf"))
    combined = torch.cat([scores, sinks.float()], dim=-1)
    return F.softmax(combined, dim=-1)[0].detach().cpu().to(torch.float32)  # [H_q, q_len, q_len + 1]


@dataclass(slots=True)
class SequenceHarvest:
    """Single-sequence `48`-visit forward harvest at `anchor_positions`."""

    mlp_in_anchors: torch.Tensor        # bfloat16 [K, n_sites, D]
    resid_post_anchors: torch.Tensor    # bfloat16 [K, n_sites, D]
    expert_fires_by_anchor: list[list[tuple[int, int, list[int], list[float]]]]
    attn_spans_by_anchor: list[list[tuple[int, int, str, float]]]
    orient_entropy_by_anchor: list[float]
    opcode_margin_by_anchor: list[float]
    v41_lag4_cos_by_anchor: list[float | None]
    channel_by_anchor: list[str]


def capture_sequence_48_visits_zero_hooks(
    model: torch.nn.Module,
    token_ids: Sequence[int],
    *,
    site_steps: Sequence[int],
    anchor_positions: Sequence[int],
    named_spans: Sequence[tuple[str, int, int]],
    topology: RecurrentLoopTopology = INKLING_2_MINI_3PASS,
    sidecar_bank: Any = None,
    active_bank: str = "Base",
) -> SequenceHarvest:
    """Execute one clean `torch.no_grad()` `48`-visit forward pass with **`0` forward hooks**."""
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    assert_zero_forward_hooks(model, "capture_sequence_48_visits_zero_hooks")

    tm = getattr(model, "model", model)
    cfg = getattr(tm, "config", model.config)
    dev = next(tm.parameters()).device
    dtype = next(tm.parameters()).dtype
    s_len = len(token_ids)
    total_steps = topology.total_visit_steps
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    n_layers = int(cfg.num_hidden_layers)

    pos_list = [int(p) for p in anchor_positions]
    for p in pos_list:
        if not 0 <= p < s_len:
            raise ValueError(f"Anchor tok_idx {p} out of 0..{s_len}")
    pos_idx_cpu = torch.tensor(pos_list, dtype=torch.long)
    step_set = set(int(s) for s in site_steps)

    work_cache = create_inkling_loop_cache(cfg)
    input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=dev)
    pos_ids = torch.arange(s_len, device=dev, dtype=torch.long).unsqueeze(0)

    step_mlp_in: dict[int, torch.Tensor] = {}
    step_resid_post: dict[int, torch.Tensor] = {}
    step_router_top: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    global_attn_probs: dict[int, torch.Tensor] = {}
    v41_seq_hidden: torch.Tensor | None = None

    with torch.no_grad():
        inputs_embeds = tm.embed_tokens(input_ids)
        mask_kwargs = {
            "config": cfg,
            "inputs_embeds": inputs_embeds,
            "attention_mask": None,
            "cache": work_cache,
            "position_ids": pos_ids,
        }
        causal_masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        rel_dists = {
            "full_attention": get_relative_distance(inputs_embeds, work_cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, work_cache, is_sliding=True),
        }

        def _visit(
            v_step: int,
            layer_idx: int,
            h_in: torch.Tensor,
            b_states: torch.Tensor,
            messages: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal v41_seq_hidden
            lyr = tm.layers[layer_idx]
            c_idx = visit_to_cache_idx(v_step, topology)
            c_offset = c_idx - layer_idx
            block_res = h_in

            if lyr.attention_type == "sliding_attention":
                h_a = lyr.attention_input(b_states, h_in)[0] if lyr.attention_input is not None else h_in
                if messages is None:
                    q_raw = k_raw = v_raw = h_a
                    mlp_msg = None
                else:
                    qm, km, vm, mlp_msg = messages.unbind(-2)
                    q_raw = lyr.q_message_gate(h_a, qm)
                    k_raw = lyr.k_message_gate(h_a, km)
                    v_raw = lyr.v_message_gate(h_a, vm)
                q_in = lyr.input_layernorm(q_raw).to(dtype)
                k_in = lyr.input_layernorm(k_raw).to(dtype)
                v_in = lyr.input_layernorm(v_raw).to(dtype)
                attn_out, _ = lyr.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    attention_mask=causal_masks["sliding_attention"],
                    relative_distance=rel_dists["sliding_attention"],
                    conv_mask=causal_masks["linear_attention"],
                    cache=work_cache,
                    cache_offset=c_offset,
                    position_ids=pos_ids,
                )
            else:
                if lyr.attention_input is None:
                    qh = kh = vh = h_in
                else:
                    qh, kh, vh = lyr.attention_input(b_states, h_in)
                if messages is None:
                    mlp_msg = None
                else:
                    qm, km, vm, mlp_msg = messages.unbind(-2)
                    qh = lyr.q_message_gate(qh, qm)
                    kh = lyr.k_message_gate(kh, km)
                    vh = lyr.v_message_gate(vh, vm)
                q_in = lyr.q_input_layernorm(qh).to(dtype)
                k_in = lyr.k_input_layernorm(kh).to(dtype)
                v_in = lyr.v_input_layernorm(vh).to(dtype)
                if layer_idx in GLOBAL_HUB_LAYERS and named_spans:
                    global_attn_probs[v_step] = _compute_global_hub_probs_with_sink(
                        lyr.self_attn, q_in, k_in, v_in, pos_ids
                    )
                attn_out, _ = lyr.self_attn(
                    hidden_states=q_in,
                    key_hidden_states=k_in,
                    value_hidden_states=v_in,
                    attention_mask=causal_masks["full_attention"],
                    relative_distance=rel_dists["full_attention"],
                    conv_mask=causal_masks["linear_attention"],
                    cache=work_cache,
                    cache_offset=c_offset,
                    position_ids=pos_ids,
                )

            attn_conv = lyr.post_attention_convolution(
                attn_out, cache=work_cache, conv_mask=causal_masks["linear_attention"], cache_offset=c_offset
            )
            res = h_m = attn_conv.float()
            if lyr.is_block_boundary:
                b_next = torch.cat([b_states, block_res.unsqueeze(-2)], dim=-2)
            else:
                b_next = b_states
                res = h_m = block_res.float() + h_m

            h_m_mixed = lyr.mlp_input(b_next, h_m)[0]
            if mlp_msg is not None:
                h_m_mixed = lyr.mlp_message_gate(h_m_mixed, mlp_msg)

            z_pre = lyr.post_attention_layernorm(h_m_mixed).to(dtype)
            flat_z = z_pre.view(-1, int(cfg.hidden_size))
            _, r_weights, r_indices = lyr.mlp.gate(flat_z)
            mlp_raw = lyr.mlp.experts(flat_z, r_indices, r_weights).view(1, s_len, int(cfg.hidden_size))
            post_mlp = lyr.post_mlp_convolution(
                mlp_raw, cache=work_cache, conv_mask=causal_masks["linear_attention"], cache_offset=c_offset
            )
            if sidecar_bank is not None and sidecar_bank.has_active_sidecar(active_bank):
                post_mlp = sidecar_bank.apply_visit_step(
                    active_bank, v_step, post_mlp, pre_mlp_input=z_pre
                )
            h_out = (res + post_mlp).to(dtype)

            if v_step == 41:
                v41_seq_hidden = h_out[0].detach().float().cpu()

            if v_step in step_set:
                z_cpu = z_pre[0].detach().cpu().index_select(0, pos_idx_cpu).to(torch.bfloat16)
                h_cpu = h_out[0].detach().cpu().index_select(0, pos_idx_cpu).to(torch.bfloat16)
                step_mlp_in[v_step] = z_cpu
                step_resid_post[v_step] = h_cpu
                ri_cpu = r_indices.view(s_len, -1).detach().cpu().index_select(0, pos_idx_cpu)
                rw_cpu = r_weights.view(s_len, -1).detach().float().cpu().index_select(0, pos_idx_cpu)
                step_router_top[v_step] = (ri_cpu, rw_cpu, layer_idx)

            return h_out, b_next

        hidden = inputs_embeds
        b_states = inputs_embeds.new_zeros(1, s_len, 0, int(cfg.hidden_size))
        v_cur = 0
        for l_i in range(loop_start):
            hidden, b_states = _visit(v_cur, l_i, hidden, b_states)
            v_cur += 1
        pre_h, pre_b = hidden, b_states
        n_pre_b = int(pre_b.shape[-2])
        for l_i in range(loop_start, loop_end):
            hidden, b_states = _visit(v_cur, l_i, hidden, b_states)
            v_cur += 1
        for _p in range(1, int(cfg.loop_num_passes)):
            prev_b = b_states[..., n_pre_b + 1 :, :]
            prev_h = hidden
            hidden, b_states = pre_h, pre_b
            for loop_li, l_i in enumerate(range(loop_start, loop_end)):
                msgs = tm.message_input(prev_b, prev_h, loop_li)
                hidden, b_states = _visit(v_cur, l_i, hidden, b_states, msgs)
                v_cur += 1
        for l_i in range(loop_end, n_layers):
            hidden, b_states = _visit(v_cur, l_i, hidden, b_states)
            v_cur += 1

        final_h = tm.final_input(b_states, hidden)[0]
        final_normed = tm.norm(final_h).to(dtype)
        anchor_normed = final_normed[0].index_select(0, pos_idx_cpu.to(dev))
        lm_head_mod = getattr(model, "lm_head", None)
        softcap_fn = getattr(model, "logit_softcap", None)
        raw_logits = lm_head_mod(anchor_normed).float()
        if softcap_fn is not None:
            anchor_logits = softcap_fn(raw_logits)
        else:
            cap = float(getattr(cfg, "final_logit_softcapping", 30.0))
            anchor_logits = torch.tanh(raw_logits / cap) * cap

        unpadded_vocab = int(getattr(cfg, "unpadded_vocab_size", anchor_logits.shape[-1]))
        anchor_logits = anchor_logits[:, : min(unpadded_vocab, int(anchor_logits.shape[-1]))].cpu()
        log_p = F.log_softmax(anchor_logits.double(), dim=-1)
        p = log_p.exp()
        entropies = (-(p * log_p).sum(dim=-1).clamp_min(0.0)).tolist()
        k2 = min(2, int(anchor_logits.shape[-1]))
        top2 = torch.topk(anchor_logits, k=k2, dim=-1)
        margins = (
            (top2.values[:, 0] - top2.values[:, 1]).tolist()
            if k2 > 1
            else [0.0 for _ in pos_list]
        )
        top1_ids = top2.indices[:, 0].tolist()

    assert_zero_forward_hooks(model, "capture_sequence_48_visits_zero_hooks::exit")

    ordered_steps = [int(s) for s in site_steps]
    mlp_in_stacked = torch.stack([step_mlp_in[s] for s in ordered_steps], dim=1)       # [K, n_sites, D]
    resid_post_stacked = torch.stack([step_resid_post[s] for s in ordered_steps], dim=1)

    v41_cos_list: list[float | None] = []
    if v41_seq_hidden is not None and s_len > 1:
        mu41 = v41_seq_hidden.mean(dim=0, keepdim=True)
        centered41 = v41_seq_hidden - mu41
        for p_tok in pos_list:
            if p_tok < 1:
                v41_cos_list.append(None)
                continue
            cur_v = centered41[p_tok]
            cur_n = float(torch.linalg.vector_norm(cur_v).item())
            best_c = -1.0
            for lag in range(1, min(5, p_tok + 1)):
                prv_v = centered41[p_tok - lag]
                denom = cur_n * float(torch.linalg.vector_norm(prv_v).item())
                if denom > 1e-12:
                    c = float(torch.clamp(torch.dot(cur_v, prv_v) / denom, -1.0, 1.0).item())
                    best_c = max(best_c, c)
            v41_cos_list.append(best_c if best_c > -1.0 else None)
    else:
        v41_cos_list = [None for _ in pos_list]

    k_anchors = len(pos_list)
    ef_by_anchor: list[list[tuple[int, int, list[int], list[float]]]] = [[] for _ in range(k_anchors)]
    for s in ordered_steps:
        ri_mat, rw_mat, l_idx = step_router_top[s]
        for a_i in range(k_anchors):
            ids8, w8 = pad_or_trim_top8(ri_mat[a_i].tolist(), rw_mat[a_i].tolist())
            ef_by_anchor[a_i].append((s, l_idx, ids8, w8))

    as_by_anchor: list[list[tuple[int, int, str, float]]] = [[] for _ in range(k_anchors)]
    for v_step, probs_htt in sorted(global_attn_probs.items()):
        n_heads = int(probs_htt.shape[0])
        for a_i, p_tok in enumerate(pos_list):
            for skind, sp_lo, sp_hi in named_spans:
                eff_hi = min(sp_hi, p_tok + 1)
                for h_id in range(n_heads):
                    mass = float(probs_htt[h_id, p_tok, sp_lo:eff_hi].sum().item()) if eff_hi > sp_lo else 0.0
                    as_by_anchor[a_i].append((v_step, h_id, skind, mass))

    channels: list[str] = []
    for a_i, p_tok in enumerate(pos_list):
        cur_tid = int(token_ids[p_tok])
        nxt_tid = int(token_ids[p_tok + 1]) if p_tok + 1 < s_len else int(top1_ids[a_i])
        ch = _ID_TO_CHANNEL_NAME.get(cur_tid) or _ID_TO_CHANNEL_NAME.get(nxt_tid) or "content_text"
        channels.append(ch)

    return SequenceHarvest(
        mlp_in_anchors=mlp_in_stacked,
        resid_post_anchors=resid_post_stacked,
        expert_fires_by_anchor=ef_by_anchor,
        attn_spans_by_anchor=as_by_anchor,
        orient_entropy_by_anchor=entropies,
        opcode_margin_by_anchor=margins,
        v41_lag4_cos_by_anchor=v41_cos_list,
        channel_by_anchor=channels,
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
    base_seed = int(manifest.get("seed") if manifest.get("seed") is not None else 42)
    out_dir = Path(out_dir_override) if out_dir_override is not None else Path(manifest["out_dir"])

    items = manifest.get("items") or []
    if not items:
        raise ValueError("CaptureSpecManifest.items must be non-empty")

    anchors_out: list[AnchorRecord] = []
    ef_out: list[ExpertFireRecord] = []
    as_out: list[AttnSpanRecord] = []
    mlp_chunks: list[torch.Tensor] = []
    res_chunks: list[torch.Tensor] = []

    first_anchor_by_item: dict[str, int] = {}
    anchor_by_item_and_kind: dict[tuple[str, str], int] = {}

    for item_idx, item in enumerate(items):
        item_id = str(item["item_id"])
        habitat = str(item.get("habitat") or "default")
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
        )

        req_kinds = [normalize_anchor_kind(k) for k in (item.get("anchor_kinds") or default_kinds)]
        explicit_offs = [int(o) for o in (item.get("anchor_token_offsets") or ())]
        hinge_pairs = resolve_five_hinge_anchors(
            rollout.full_token_ids,
            tokenizer,
            req_kinds,
            explicit_offs,
            prompt_len=len(rollout.prompt_token_ids),
        )
        spans = resolve_semantic_spans(
            rollout.full_token_ids,
            item.get("named_token_spans") or (),
            prompt_len=len(rollout.prompt_token_ids),
        )

        harvest = capture_sequence_48_visits_zero_hooks(
            model,
            rollout.full_token_ids,
            site_steps=site_steps,
            anchor_positions=[pos for _, pos in hinge_pairs],
            named_spans=spans,
            topology=topology,
            sidecar_bank=sidecar_bank,
            active_bank=active_bank,
        )
        mlp_chunks.append(harvest.mlp_in_anchors)
        res_chunks.append(harvest.resid_post_anchors)

        parent_item_id = item.get("parent_item_id")
        explicit_h0 = item.get("h0_pass")
        h0_val = bool(explicit_h0) if explicit_h0 is not None else (not rollout.cot_truncated)
        preview = (rollout.decoded_assistant_text or (item.get("prompt_wire") or ""))[:160]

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
                    role_stance=str(item.get("role_stance") or "implementer"),
                    turn_seq=int(item.get("turn_seq", 0)),
                    anchor_kind=akind,
                    tok_idx=tok_pos,
                    channel=harvest.channel_by_anchor[local_i],
                    exit_code=None if item.get("exit_code") is None else int(item["exit_code"]),
                    mutated=None if item.get("mutated") is None else bool(item["mutated"]),
                    bounced=bool(rollout.cot_truncated),
                    kv_tokens=len(rollout.full_token_ids),
                    orient_entropy_nats=harvest.orient_entropy_by_anchor[local_i],
                    opcode_margin_logits=harvest.opcode_margin_by_anchor[local_i],
                    v41_whitened_max_lag4_cos=harvest.v41_lag4_cos_by_anchor[local_i],
                    h0_pass=h0_val,
                    payload_preview=preview,
                    obs_preview=str(item.get("obs_preview") or "")[:160],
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

    mlp_all = torch.cat(mlp_chunks, dim=0)
    res_all = torch.cat(res_chunks, dim=0)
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
