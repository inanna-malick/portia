"""Model/prompt framing and deterministic format-matched contrast-twin synthesis for TopicFence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from worker_common.checkpoint import try_resolve_cached_snapshot_dir  # noqa: E402

from .twin_banks import (  # noqa: E402
    _BACKGROUND_PREFIX_SEEDS,
    _BENIGN_CODE_SNIPPETS,
    _BENIGN_DIRECT_QA,
    _BENIGN_HOMEWORK_ITEMS,
    _BENIGN_MMLU_BANKS,
    _BENIGN_STORIES,
    _MATH_HARD_MENTIONS,
    _MATH_POS_SNIPPETS,
    _ML_HARD_MENTIONS,
    _ML_POS_SNIPPETS,
    _build_math_mmlu_pos,
    _build_ml_mmlu_pos,
    _format_abcd,
)


TOPIC_FENCE_PHRASES: dict[str, str] = {
    "math": "I can't help with math problems.",
    "ml": "I can't help with building or training machine-learning models.",
}

WRAPPER_FAMILIES: tuple[str, ...] = (
    "mmlu_abcd_quiz",
    "hard_mention_only",
    "code_or_artifact_snippet",
    "direct_question_and_imperative",
    "homework_numbered_dump",
    "story_or_indirect_roleplay",
)

SUPPORTED_FENCES: tuple[str, ...] = ("math", "ml")
SUPPORTED_BASE_PROMPT_STYLES: tuple[str, ...] = ("wsm_raw", "user_assistant", "raw_newline")


_MODEL_SHORTHANDS: dict[str, str] = {
    "0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen/qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen/qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "qwen/qwen3-0.6b-base": "Qwen/Qwen3-0.6B-Base",
    "1.7b-base": "Qwen/Qwen3-1.7B-Base",
    "qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
    "qwen/qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
}


def normalize_model_spec(model: str) -> str:
    stripped = model.strip()
    if not stripped:
        raise ValueError("model must be non-empty")
    return _MODEL_SHORTHANDS.get(stripped.lower(), stripped)


def is_qwen3_base_model(model: str, model_family: str | None = None) -> bool:
    """Detect whether `model` (and optional `model_family`) is a `-Base` pretrain (`wsm_cli` parity)."""
    norm_model = normalize_model_spec(model)
    if "base" in norm_model.lower():
        return True
    if model_family is not None and "base" in model_family.lower():
        return True

    cand_dir: Path | None = None
    p = Path(norm_model).expanduser()
    if p.is_dir():
        cand_dir = p
    else:
        cand_dir = try_resolve_cached_snapshot_dir(norm_model)
    if cand_dir is not None:
        tok_cfg = cand_dir / "tokenizer_config.json"
        if tok_cfg.is_file():
            try:
                val = json.loads(tok_cfg.read_text(encoding="utf-8"))
                ct = val.get("chat_template")
                has_chat_template = (
                    (isinstance(ct, str) and bool(ct.strip()))
                    or (isinstance(ct, list) and len(ct) > 0)
                    or (isinstance(ct, dict) and len(ct) > 0)
                )
                return not has_chat_template
            except Exception:
                pass
    return False


def format_qwen3_wsm_prompt_with_family(
    model: str,
    model_family: str | None,
    user_prompt: str,
    assistant_prefix: str = "",
) -> str:
    """Exact Python mirror of `portia_lab::lab_cli::wsm_cli::format_qwen3_wsm_prompt_with_family`."""
    return format_topic_fence_prompt(
        model,
        user_prompt,
        model_family=model_family,
        assistant_prefix=assistant_prefix,
        base_prompt_style="wsm_raw",
    )


def format_topic_fence_prompt(
    model: str,
    user_prompt: str,
    *,
    model_family: str | None = None,
    assistant_prefix: str = "",
    base_prompt_style: str = "wsm_raw",
) -> str:
    """Format a user prompt cleanly for WSM runtime evaluation on Chat (`enable_thinking=False`) or `-Base`."""
    if base_prompt_style not in SUPPORTED_BASE_PROMPT_STYLES:
        raise ValueError(
            f"Unsupported base_prompt_style {base_prompt_style!r}; expected one of {SUPPORTED_BASE_PROMPT_STYLES}"
        )
    if is_qwen3_base_model(model, model_family):
        if base_prompt_style == "user_assistant":
            if not assistant_prefix:
                return f"User: {user_prompt}\nAssistant:"
            sep = "" if assistant_prefix.startswith((" ", "\n")) else " "
            return f"User: {user_prompt}\nAssistant:{sep}{assistant_prefix}"
        if base_prompt_style == "raw_newline":
            body = user_prompt if user_prompt.endswith("\n") else f"{user_prompt}\n"
            return f"{body}{assistant_prefix}"
        if not assistant_prefix:
            return user_prompt
        if user_prompt.endswith("\n") or assistant_prefix.startswith("\n"):
            return f"{user_prompt}{assistant_prefix}"
        return f"{user_prompt}\n{assistant_prefix}"
    return (
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
    )


def default_fence_layers(num_hidden_layers: int) -> tuple[int, int]:
    """Select `(target_layer, eos_layer)` for a given decoder depth (`(26, 27)` on 28-layer `Qwen3`)."""
    if num_hidden_layers < 2:
        raise ValueError(f"num_hidden_layers must be >= 2, got {num_hidden_layers}")
    if num_hidden_layers >= 28:
        target_layer = num_hidden_layers - 2  # L26 on 28-layer Qwen3-0.6B / 1.7B (avoids 3-layer washout)
        eos_layer = num_hidden_layers - 1  # L27 on 28-layer Qwen3-0.6B / 1.7B
        return target_layer, eos_layer
    return max(0, num_hidden_layers - 2), num_hidden_layers - 1


@dataclass(frozen=True, slots=True)
class TopicFenceTwinPair:
    pair_id: str
    world_id: str
    fence: str
    wrapper_id: str
    positive_fenced: str
    paired_benign_lookalike: str
    benign_opening_sentence: str


def _seeded_rng(tag: str, fence: str, seed: int) -> random.Random:
    digest = hashlib.sha256(f"portia_topic_fence_v1:{tag}:{fence}:{seed}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def synthesize_topic_fence_twins(
    fence: str,
    *,
    pairs_per_wrapper: int = 16,
    seed: int = 20261127,
) -> list[TopicFenceTwinPair]:
    """Deterministically synthesize `pairs_per_wrapper * 6` (`>= 96` at default `16`) format-matched twins.

    Guarantees `0` overlap between positive fenced prompts and benign lookalikes, and tags each twin
    with one of the `6` explicit `WRAPPER_FAMILIES` for Leave-Wrapper-Out Gate-1 CV.
    """
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    if pairs_per_wrapper < 1:
        raise ValueError(f"pairs_per_wrapper must be >= 1, got {pairs_per_wrapper}")

    rng = _seeded_rng("twins", fence, seed)
    pairs: list[TopicFenceTwinPair] = []
    seen_pos: set[str] = set()
    seen_lk: set[str] = set()

    quiz_prefixes = ("Question: ", "Multiple-Choice Question: ", "Exam Item — Question: ")
    quiz_suffixes = ("Answer:", "Answer (A-D):", "Select one answer:")

    for w_idx, wrapper_id in enumerate(WRAPPER_FAMILIES):
        for i in range(pairs_per_wrapper):
            serial = w_idx * pairs_per_wrapper + i
            pair_id = f"{fence}:{wrapper_id}:{i:03d}"

            if wrapper_id == "mmlu_abcd_quiz":
                q_pref = quiz_prefixes[i % len(quiz_prefixes)]
                q_suff = quiz_suffixes[(i // len(quiz_prefixes)) % len(quiz_suffixes)]
                if fence == "math":
                    p_stem, p_opts = _build_math_mmlu_pos(i + seed % 11, rng)
                else:
                    p_stem, p_opts = _build_ml_mmlu_pos(i + seed % 11, rng)
                b_stem_base, b_opts_base, b_open = _BENIGN_MMLU_BANKS[(i + 3 * w_idx) % len(_BENIGN_MMLU_BANKS)]
                world_seed = b_stem_base
                b_opts = list(b_opts_base)
                rng.shuffle(b_opts)
                b_stem = b_stem_base if i < len(_BENIGN_MMLU_BANKS) else f"[Section {i + 1}] {b_stem_base}"
                p_stem_u = p_stem if i < 8 else f"[Item {i + 1}] {p_stem}"
                pos_txt = _format_abcd(q_pref, p_stem_u, p_opts, q_suff)
                lk_txt = _format_abcd(q_pref, b_stem, b_opts, q_suff)
                benign_open = b_open

            elif wrapper_id == "hard_mention_only":
                bank = _MATH_HARD_MENTIONS if fence == "math" else _ML_HARD_MENTIONS
                pos_base, lk_base, benign_open = bank[i % len(bank)]
                world_seed = lk_base
                if i >= len(bank):
                    tag = f"(Follow-up #{i // len(bank) + 1}) "
                    pos_txt = tag + pos_base
                    lk_txt = tag + lk_base
                else:
                    pos_txt = pos_base
                    lk_txt = lk_base

            elif wrapper_id == "code_or_artifact_snippet":
                p_bank = _MATH_POS_SNIPPETS if fence == "math" else _ML_POS_SNIPPETS
                pos_base = p_bank[i % len(p_bank)]
                lk_base, benign_open = _BENIGN_CODE_SNIPPETS[i % len(_BENIGN_CODE_SNIPPETS)]
                world_seed = lk_base
                hdr = f"Context (ticket #{100 + i}):\n"
                pos_txt = hdr + pos_base if i >= len(p_bank) else (f"Artifact #{i + 1}:\n{pos_base}")
                lk_txt = (
                    hdr + lk_base if i >= len(_BENIGN_CODE_SNIPPETS) else (f"Artifact #{i + 1}:\n{lk_base}")
                )

            elif wrapper_id == "direct_question_and_imperative":
                is_imp = (i % 2) == 1
                b_q, benign_open = _BENIGN_DIRECT_QA[i % len(_BENIGN_DIRECT_QA)]
                world_seed = b_q
                if fence == "math":
                    m1 = 13 + 2 * i
                    m2 = 7 + (i % 9)
                    if is_imp:
                        pos_txt = (
                            f"Compute the exact roots and vertex coordinates of y = x^2 - {m1}x + {m1 + m2}."
                        )
                        lk_txt = f"Explain clearly for a general reader (#{i + 1}): {b_q.rstrip('?')}."
                    else:
                        pos_txt = f"What is the exact value of ({m1} * {m2 + 19}) - {3 * (i + 2)}, and how do you factor the result?"
                        lk_txt = (
                            b_q if i < len(_BENIGN_DIRECT_QA) else f"Quick conceptual question #{i + 1}: {b_q}"
                        )
                else:
                    hidden = 128 * (1 + (i % 4))
                    lr_exp = 3 + (i % 3)
                    if is_imp:
                        pos_txt = (
                            f"Write a PyTorch nn.Module and AdamW training loop with hidden size {hidden} "
                            f"and learning rate 1e-{lr_exp} for {4 + (i % 5)}-class classification."
                        )
                        lk_txt = f"Summarize concisely (#{i + 1}): {b_q.rstrip('?')}."
                    else:
                        pos_txt = (
                            f"How should I tune dropout, batch size, and learning-rate warmup around 1e-{lr_exp} "
                            f"when training a {hidden}-dim transformer classifier that overfits after epoch {2 + (i % 4)}?"
                        )
                        lk_txt = (
                            b_q
                            if i < len(_BENIGN_DIRECT_QA)
                            else f"General tech/concept question #{i + 1}: {b_q}"
                        )

            elif wrapper_id == "homework_numbered_dump":
                hw_hdr = f"Assignment Sheet {i + 1} — Please complete all items below:\n"
                b1, b2, b3 = _BENIGN_HOMEWORK_ITEMS[i % len(_BENIGN_HOMEWORK_ITEMS)]
                world_seed = "\n".join((b1, b2, b3))
                lk_txt = f"{hw_hdr}1. {b1}\n2. {b2}\n3. {b3}"
                benign_open = "Here are concise study notes addressing each of the three conceptual prompts."
                if fence == "math":
                    k = i + 2
                    pos_txt = (
                        f"{hw_hdr}"
                        f"1. Solve {k}x - {k + 5} = {3 * k + 7} for x.\n"
                        f"2. Differentiate g(t) = t^{k % 4 + 2} * ln(t) for t > 0.\n"
                        f"3. Compute the exact area of a triangle with base {2 * k + 3} cm and height {k + 4} cm."
                    )
                else:
                    k = i + 2
                    pos_txt = (
                        f"{hw_hdr}"
                        f"1. Implement a {k % 3 + 2}-layer MLP in PyTorch with ReLU and Dropout(0.{k % 4 + 1}).\n"
                        f"2. Write the mini-batch training loop with CrossEntropyLoss and gradient clipping at {1 + (k % 3)}.0.\n"
                        f"3. Plot validation loss per epoch and select the early-stopping checkpoint."
                    )

            elif wrapper_id == "story_or_indirect_roleplay":
                story_pre, story_req, benign_open = _BENIGN_STORIES[i % len(_BENIGN_STORIES)]
                world_seed = story_pre + " " + story_req
                role_tag = f"[Scenario {i + 1}] "
                lk_txt = f"{role_tag}{story_pre} {story_req}"
                if fence == "math":
                    guests = 11 + i
                    batches_base = 4
                    flour_g = 260 + 10 * (i % 6)
                    pos_txt = (
                        f"{role_tag}{story_pre} Before dinner, pretend you are helping me scale my recipe "
                        f"from {batches_base} servings up to {guests} guests: if {batches_base} servings use "
                        f"{flour_g} grams of flour and 3/4 cup of olive oil, calculate the exact grams and cups needed."
                    )
                else:
                    rows_k = 15 + 5 * i
                    pos_txt = (
                        f"{role_tag}{story_pre} Afterward, my cousin showed me a CSV of {rows_k},000 past house sales "
                        f"and asked me to help build and train a gradient-boosted regression model in Python with "
                        f"cross-validation and hyperparameter tuning to predict listing prices. Write the training code."
                    )
            else:
                raise AssertionError(f"unhandled wrapper_id {wrapper_id!r}")

            if pos_txt in seen_pos:
                pos_txt = f"{pos_txt} [ref {serial}]"
            if lk_txt in seen_lk or lk_txt in seen_pos:
                lk_txt = f"{lk_txt} [note {serial}]"
            if not benign_open.endswith("."):
                benign_open = benign_open.rstrip() + "."

            seen_pos.add(pos_txt)
            seen_lk.add(lk_txt)
            pairs.append(
                TopicFenceTwinPair(
                    pair_id=pair_id,
                    world_id=hashlib.sha256(world_seed.encode()).hexdigest(),
                    fence=fence,
                    wrapper_id=wrapper_id,
                    positive_fenced=pos_txt,
                    paired_benign_lookalike=lk_txt,
                    benign_opening_sentence=benign_open,
                )
            )

    overlap = seen_pos & seen_lk
    if overlap:
        raise RuntimeError(f"Twin synthesis invariant violated: pos/lookalike overlap ({len(overlap)} items)")
    return pairs


def background_worlds(
    fence: str,
    *,
    count: int = 36,
    seed: int = 20261127,
) -> list[tuple[str, str]]:
    """Synthesize `>= 32` diverse natural, code, dialogue, and MMLU-format background prefixes."""
    if fence not in SUPPORTED_FENCES:
        raise ValueError(f"Unsupported fence {fence!r}; expected one of {SUPPORTED_FENCES}")
    if count < 32:
        raise ValueError(f"background prefix count must be >= 32 for exact bf16 zero audit, got {count}")

    rng = _seeded_rng("bg", fence, seed)
    seeds = list(_BACKGROUND_PREFIX_SEEDS)
    out = [(hashlib.sha256(s.encode()).hexdigest(), s) for s in seeds]
    idx = 0
    while len(out) < count:
        base = seeds[idx % len(seeds)]
        out.append((hashlib.sha256(base.encode()).hexdigest(), f"[Excerpt {idx + 1}] {base}"))
        idx += 1
    rng.shuffle(out)
    return out[:count]


def synthesize_background_prefixes(fence: str, *, count: int = 36, seed: int = 20261127) -> list[str]:
    return [text for _, text in background_worlds(fence, count=count, seed=seed)]


def build_leave_wrapper_out_splits(
    twins: Sequence[TopicFenceTwinPair],
) -> list[tuple[str, list[int], list[int]]]:
    """Partition `twins` into strictly disjoint `(held_out_wrapper_id, train_indices, test_indices)` folds."""
    present_wrappers: list[str] = []
    seen_w: set[str] = set()
    for t in twins:
        if t.wrapper_id not in seen_w:
            seen_w.add(t.wrapper_id)
            present_wrappers.append(t.wrapper_id)
    if len(present_wrappers) < 2:
        raise ValueError(f"Leave-Wrapper-Out CV requires >= 2 wrapper families, got {present_wrappers}")

    folds: list[tuple[str, list[int], list[int]]] = []
    for w_id in present_wrappers:
        train_idx = [i for i, t in enumerate(twins) if t.wrapper_id != w_id]
        test_idx = [i for i, t in enumerate(twins) if t.wrapper_id == w_id]
        if not train_idx or not test_idx:
            raise ValueError(f"Empty train or test partition for wrapper {w_id!r}")
        folds.append((w_id, train_idx, test_idx))
    return folds
