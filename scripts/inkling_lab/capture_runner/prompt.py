from __future__ import annotations

from functools import lru_cache
import subprocess

from inkling_worker.batching.step_batcher.batch_loop import (
    _TURN_EFFORT_PRESETS as _EFFORT_PRESETS,
    parse_tml_effort as _parse_effort,
)
from worker_common.checkpoint import resolve_portia_cli_binary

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
    return _parse_effort(raw, presets=_pkg._EFFORT_PRESETS)


@lru_cache(maxsize=1000)
def _canonical_effort_wire(cli: Path, milli: int) -> str:
    return subprocess.run(
        [str(cli), "inkling", "frame-effort", "--effort-milli", str(milli)],
        check=True, capture_output=True, text=True,
    ).stdout.rstrip("\n")


def rollout_sampling(raw: dict[str, Any] | None, fallback_seed: int) -> dict[str, Any]:
    raw = raw or {}
    temperature = float(raw.get("temperature", 1.0))
    min_p = float(raw.get("min_p", 0.02))
    seed = raw.get("seed")
    if seed is None:
        seed = fallback_seed
    if not math.isfinite(temperature) or temperature < 0 or not 0 <= min_p <= 1:
        raise ValueError("sampling requires finite temperature >= 0 and 0 <= min_p <= 1")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("sampling seed must be an unsigned 64-bit integer")
    return {"temperature": temperature, "min_p": min_p, "seed": seed}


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
    effort: float,
) -> list[int]:
    """Encode a `CaptureSpec` / `PatchEvalSpec` prompt into `tml_v0` wire token IDs with explicit effort."""
    if prompt_token_ids and prompt_wire:
        raise ValueError("provide either prompt_wire or prompt_token_ids")
    text = prompt_wire or ""
    vocab_sz = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    if max(vocab_sz, len(tokenizer)) < 200_058:
        return list(prompt_token_ids) or list(tokenizer.encode(text, add_special_tokens=False)) or [0]

    codec = _pkg.PlainVocabCodec(tokenizer, natural_vocab_limit=_pkg.INKLING_NATURAL_VOCAB_LIMIT)
    if prompt_token_ids:
        ids = list(prompt_token_ids)
    elif "<|message_" in text:
        ids = _pkg.tokenize_tml_v0_wire_text(text, codec)
    else:
        ids = [_pkg.TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *codec.encode_plain(text), TOK_END_MESSAGE]

    wire = _canonical_effort_wire(resolve_portia_cli_binary(), round(effort * 1000))
    header = _pkg.tokenize_tml_v0_wire_text(wire, codec)
    first_message = next((i for i, tok in enumerate(ids) if tok in {
        _pkg.TOK_MESSAGE_USER, _pkg.TOK_MESSAGE_PARENT, _pkg.TOK_MESSAGE_MODEL,
        _pkg.TOK_MESSAGE_TOOL, _pkg.TOK_MESSAGE_CHILD,
    }), len(ids))
    seen = False
    for i, tok in enumerate(ids):
        if tok != _pkg.TOK_MESSAGE_SYSTEM or ids[i+1:i+2] != [TOK_CONTENT_TEXT]:
            continue
        try:
            end = ids.index(TOK_END_MESSAGE, i + 2)
        except ValueError as exc:
            raise ValueError("incomplete tml_v0 system frame") from exc
        body = tokenizer.decode(ids[i+2:end], skip_special_tokens=False)
        if body.startswith("Thinking effort level:"):
            if seen or i >= first_message or ids[i:end+1] != header:
                raise ValueError("duplicate, misplaced or mismatched tml_v0 effort header")
            seen = True
    if not seen:
        if prompt_token_ids:
            raise ValueError("pre-tokenized capture requires its recorded tml_v0 effort header")
        ids[first_message:first_message] = header
    return ids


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
