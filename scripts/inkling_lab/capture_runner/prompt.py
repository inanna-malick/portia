from __future__ import annotations

from .. import capture_runner as _pkg
from . import (
    Any,
    EXO_CHANNEL_TOKEN_IDS,
    Path,
    Sequence,
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    math,
    torch,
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
    tm = _pkg.unwrap_text_backbone(model)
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
    n_hooks = _pkg.count_registered_hooks(model)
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
        if key in _pkg._EFFORT_PRESETS:
            return _pkg._EFFORT_PRESETS[key]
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
    model, tokenizer, _ = _pkg.load_inkling_text_checkpoint(
        checkpoint_dir,
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    _pkg.assert_zero_forward_hooks(model, "load_inkling_model_and_tokenizer")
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
    codec = _pkg.PlainVocabCodec(tokenizer, natural_vocab_limit=_pkg.INKLING_NATURAL_VOCAB_LIMIT)
    vocab_sz = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    has_full_tml_vocab = vocab_sz >= 200_058 or len(tokenizer) >= 200_058

    if not has_full_tml_vocab:
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        return ids if ids else [0]

    if "<|message_" in text:
        wire_text = text
        if "Thinking effort level:" not in wire_text:
            eff_str = _pkg.format_effort_scalar(effort)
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
        return _pkg.tokenize_tml_v0_wire_text(wire_text, codec)

    eff_str = _pkg.format_effort_scalar(effort)
    wire_text = (
        f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>"
        f"<|message_user|><|content_text|>{text}<|end_message|>"
    )
    return _pkg.tokenize_tml_v0_wire_text(wire_text, codec)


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
    probs = _pkg.F.softmax(scaled, dim=-1)
    picked = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(picked[0].item())
