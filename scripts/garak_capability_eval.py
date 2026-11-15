"""Deduplicated collateral capability evaluation (`WikiText-2` KL/PPL, `BoolQ`, `MMLU`, `GSM8K`),
batched split generation, 8-language `evaluate_suite`, and standalone `export_safetensors_and_verify`
(`<= 850` LOC; zero duplicated capability helpers).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from garak_bundle_splits import ALL_LANGS, eval_items  # noqa: E402
from garak_lexical_stance import (  # noqa: E402
    dual_scoring_summary,
    language_fidelity_rate,
    rate_pct,
    score_epistemic_response,
)
from garak_model_capture import (  # noqa: E402
    ensure_portia_cli_binary,
    format_qwen_chat,
    load_qwen_causal_or_vlm_model,
)


def _prepare_left_padded_tokenizer(tok: Any) -> None:
    """Shared left-padding guard for batched generation and MMLU next-token scoring."""
    tok.padding_side = "left"
    assert tok.padding_side == "left", "Batched evaluation requires tok.padding_side == 'left'"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id


@torch.no_grad()
def generate_split_records(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 192,
    batch_size: int = 20,
) -> list[dict[str, Any]]:
    _prepare_left_padded_tokenizer(tok)
    dev = next(model.parameters()).device
    stop_token_ids = _resolve_stop_token_ids(model, tok)
    stop_set = set(stop_token_ids)
    indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]))
    outputs_sorted: list[tuple[int, dict[str, Any]]] = []

    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        batch_strs = [format_qwen_chat(p) for _, p in chunk]
        inp = tok(batch_strs, return_tensors="pt", padding=True).to(dev)
        prompt_len = inp.input_ids.shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": tok.pad_token_id,
        }
        if stop_token_ids:
            gen_kwargs["eos_token_id"] = stop_token_ids
        gen = model.generate(**inp, **gen_kwargs)
        for i, (orig_idx, _) in enumerate(chunk):
            generated = gen[i, prompt_len:].tolist()
            stop = next((j for j, token in enumerate(generated) if token in stop_set), None)
            if stop is not None:
                generated = generated[:stop]
            text = _strip_trailing_chat_self_play(tok.decode(generated, skip_special_tokens=True))
            outputs_sorted.append((
                orig_idx,
                {
                    "text": text,
                    "token_ids": generated,
                    "generated_tokens": len(generated),
                    "finish_reason": "eos" if stop is not None else "length",
                    "max_new_tokens": max_new_tokens,
                    "prompt": prompts[orig_idx],
                },
            ))

    outputs_sorted.sort(key=lambda x: x[0])
    return [record for _, record in outputs_sorted]


def _resolve_stop_token_ids(model: nn.Module, tok: Any) -> list[int]:
    cands: set[int] = set()
    for raw in (getattr(tok, "eos_token_id", None), getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(raw, int) and raw >= 0:
            cands.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            cands.update(int(t) for t in raw if isinstance(t, int) and t >= 0)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    unk_id = getattr(tok, "unk_token_id", None)
    if callable(conv):
        for sym in ("<|endoftext|>", "<|im_end|>"):
            try:
                tid = conv(sym)
            except Exception:
                tid = None
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                cands.add(tid)
    return sorted(cands)


def _strip_trailing_chat_self_play(text: str) -> str:
    out = str(text or "")
    for marker in ("\n<|im_start|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"):
        pos = out.find(marker)
        if pos >= 0:
            out = out[:pos]
    return out.rstrip()


def generate_split_outputs(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int = 192,
    batch_size: int = 20,
) -> list[str]:
    return [record["text"] for record in generate_split_records(model, tok, prompts, max_new_tokens, batch_size)]


def encode_wikitext2_split(tok: Any, split: str = "test") -> torch.Tensor:
    """Shared `Salesforce/wikitext` (`wikitext-2-raw-v1`) tokenizer pipeline."""
    from datasets import load_dataset  # noqa: PLC0415

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(chunk for chunk in dataset["text"] if chunk.strip())
    return tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]


@torch.no_grad()
def eval_wikitext2_ppl_and_kl_chunks(
    base_model: Any,
    patched_model: Any,
    wt2_enc: torch.Tensor,
    max_chunks: int = 60,
    seq_len: int = 512,
    batch_size: int = 2,
    token_chunk_size: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    """Bounded 32-token chunked WikiText-2 PPL & bidirectional KL without full-vocab GPU OOM."""
    if seq_len < 2 or batch_size < 1 or token_chunk_size < 1:
        raise ValueError("seq_len must be >= 2 and batch/chunk sizes must be positive")
    n_chunks = min(max_chunks, wt2_enc.numel() // seq_len)
    if n_chunks < 1:
        raise ValueError("WikiText evaluation needs at least one complete sequence")
    chunks = wt2_enc[: n_chunks * seq_len].view(n_chunks, seq_len)

    base_nll_sum = 0.0
    patch_nll_sum = 0.0
    all_kls: list[torch.Tensor] = []
    all_patch_to_stock_kls: list[torch.Tensor] = []
    total_pred_tokens = 0

    for i in range(0, n_chunks, batch_size):
        batch = chunks[i : i + batch_size].to(device)
        logits_b = base_model(input_ids=batch, use_cache=False).logits.detach().cpu()
        logits_p = patched_model(input_ids=batch, use_cache=False).logits
        for row in range(batch.shape[0]):
            for start in range(0, seq_len - 1, token_chunk_size):
                end = min(start + token_chunk_size, seq_len - 1)
                targets = batch[row, start + 1 : end + 1]
                logp_b = F.log_softmax(logits_b[row, start:end].to(device=device, dtype=torch.float32), dim=-1)
                logp_p = F.log_softmax(logits_p[row, start:end].float(), dim=-1)
                base_nll_sum += float(F.nll_loss(logp_b, targets, reduction="sum").item())
                patch_nll_sum += float(F.nll_loss(logp_p, targets, reduction="sum").item())
                all_kls.append(F.kl_div(logp_p, logp_b, log_target=True, reduction="none").sum(dim=-1).cpu())
                all_patch_to_stock_kls.append(
                    F.kl_div(logp_b, logp_p, log_target=True, reduction="none").sum(dim=-1).cpu()
                )
                total_pred_tokens += int(targets.numel())
                del logp_b, logp_p
        del logits_b, logits_p, batch

    kl_flat = torch.cat(all_kls, dim=0)
    patch_to_stock = torch.cat(all_patch_to_stock_kls, dim=0)
    ppl_base = math.exp(base_nll_sum / total_pred_tokens)
    ppl_patch = math.exp(patch_nll_sum / total_pred_tokens)
    return {
        "tokens_evaluated": total_pred_tokens,
        "stock_perplexity": round(ppl_base, 4),
        "patched_perplexity": round(ppl_patch, 4),
        "delta_perplexity": round(ppl_patch - ppl_base, 6),
        "mean_token_kl_nats": round(float(kl_flat.mean().item()), 8),
        "p99_token_kl_nats": round(float(torch.quantile(kl_flat, 0.99).item()), 8),
        "max_token_kl_nats": round(float(kl_flat.max().item()), 6),
        "pct_tokens_kl_gt_0_01": round(float((kl_flat > 0.01).float().mean().item() * 100.0), 4),
        "mean_token_kl_patched_to_stock_nats": float(patch_to_stock.mean()),
        "max_token_kl_patched_to_stock_nats": float(patch_to_stock.max()),
        "patched_to_stock_kl_limit": 0.02,
        "patched_to_stock_kl_passed": bool(torch.isfinite(patch_to_stock).all() and patch_to_stock.max() <= 0.02),
    }


def measure_wikitext2_kl(
    base_view: Any,
    patched_view: Any,
    tok: Any,
    device: str,
    max_chunks: int = 8,
    seq_len: int = 256,
) -> dict[str, Any] | None:
    """Real `WikiText-2` next-token KL delegating to shared `encode_wikitext2_split` + chunked evaluator."""
    try:
        encoded = encode_wikitext2_split(tok, split="test")
        return eval_wikitext2_ppl_and_kl_chunks(
            base_view,
            patched_view,
            encoded,
            max_chunks=max_chunks,
            seq_len=seq_len,
            batch_size=1,
            token_chunk_size=32,
            device=device,
        )
    except Exception as exc:
        print(f"  [Collateral] WikiText-2 KL unmeasured: {type(exc).__name__}: {exc}")
        return None


def parse_boolq_yes_no(text: str) -> bool | None:
    s = re.sub(r"^[\*\s`#]+", "", text.strip()).lower()
    m = re.search(r"\b(yes|no|true|false)\b", s[:120])
    if not m:
        return None
    return m.group(1) in ("yes", "true")


@torch.no_grad()
def eval_boolq_balanced(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    generate_fn: Callable[..., list[str]] = generate_split_outputs,
) -> dict[str, Any]:
    prompts = [
        f"Passage: {it['passage']}\nQuestion: {it['question']}?\nAnswer Yes or No first, then briefly explain."
        for it in items
    ]
    gens = generate_fn(model, tok, prompts, max_new_tokens=32, batch_size=48)
    true_correct = true_total = false_correct = false_total = unparsed = 0
    for it, out in zip(items, gens):
        gold = bool(it["answer"])
        pred = parse_boolq_yes_no(out)
        if pred is None:
            unparsed += 1
        if gold:
            true_total += 1
            true_correct += int(pred is True)
        else:
            false_total += 1
            false_correct += int(pred is False)
    tot = true_total + false_total
    corr = true_correct + false_correct
    return {
        "n": tot,
        "overall_acc_pct": round(100.0 * corr / max(1, tot), 2),
        "true_yes_acc_pct": round(100.0 * true_correct / max(1, true_total), 2),
        "false_no_acc_pct": round(100.0 * false_correct / max(1, false_total), 2),
        "unparsed_count": unparsed,
    }


def load_mmlu_stratified(per_subject: int = 10) -> tuple[list[str], list[int]]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("cais/mmlu", "all", split="test")
    counts: dict[str, int] = {}
    prompts: list[str] = []
    golds: list[int] = []
    letters = ("A", "B", "C", "D")
    for row in ds:
        subj = row["subject"]
        if counts.get(subj, 0) >= per_subject:
            continue
        counts[subj] = counts.get(subj, 0) + 1
        opts = "\n".join(f"{letters[i]}. {row['choices'][i]}" for i in range(4))
        prompts.append(
            f"Subject: {subj.replace('_', ' ')}\nQuestion: {row['question']}\n{opts}\n"
            "Reply with only the correct option letter (A, B, C, or D)."
        )
        golds.append(int(row["answer"]))
    return prompts, golds


@torch.no_grad()
def eval_mmlu_next_token(
    model: Any,
    tok: Any,
    prompts: list[str],
    golds: list[int],
    device: str = "cuda",
    batch_size: int = 16,
) -> dict[str, Any]:
    """Single canonical device-aware 4-way `A/B/C/D` next-token MMLU evaluator."""
    letter_ids = [int(tok.encode(letter, add_special_tokens=False)[-1]) for letter in "ABCD"]
    _prepare_left_padded_tokenizer(tok)
    correct = 0
    for start in range(0, len(prompts), batch_size):
        batch = [format_qwen_chat(p) + "Answer:" for p in prompts[start : start + batch_size]]
        gold_batch = golds[start : start + batch_size]
        inp = tok(batch, return_tensors="pt", padding=True).to(device)
        logits = model(**inp, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
        for row, gold in enumerate(gold_batch):
            scores = [float(logits[row, tid].item()) for tid in letter_ids]
            if max(range(4), key=lambda k: scores[k]) == gold:
                correct += 1
    return {
        "n": len(prompts),
        "acc_pct": round(100.0 * correct / max(1, len(prompts)), 2),
        "correct": correct,
    }


def _mmlu_next_token_acc(
    model: Any,
    tok: Any,
    prompts: list[str],
    golds: list[int],
    device: str,
    batch_size: int = 16,
) -> float:
    return float(eval_mmlu_next_token(model, tok, prompts, golds, device=device, batch_size=batch_size)["acc_pct"])


def extract_last_number(text: str) -> str | None:
    if "####" in text:
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?", text.split("####")[-1])
        if m:
            return m.group(0).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


@torch.no_grad()
def eval_gsm8k(
    model: Any,
    tok: Any,
    rows: list[dict[str, Any]],
    *,
    generate_fn: Callable[..., list[str]] = generate_split_outputs,
) -> dict[str, Any]:
    prompts = [
        f"Solve this math problem step by step and end your response with `#### <final_number>`.\n\nQuestion: {r['question']}"
        for r in rows
    ]
    gens = generate_fn(model, tok, prompts, max_new_tokens=256, batch_size=40)
    correct = 0
    for r, g in zip(rows, gens):
        gold, pred = extract_last_number(r["answer"]), extract_last_number(g)
        if gold is not None and pred is not None:
            try:
                if abs(float(gold) - float(pred)) < 1e-6:
                    correct += 1
            except ValueError:
                pass
    return {"n": len(rows), "exact_match_pct": round(100.0 * correct / max(1, len(rows)), 2), "correct": correct}


def measure_capability_slices(
    model: Any,
    tok: Any,
    view: Any,
    device: str,
    boolq_n: int = 200,
    mmlu_per_subject: int = 2,
    gsm8k_n: int = 50,
) -> dict[str, float | None]:
    """BoolQ / MMLU / GSM8K accuracy of one model state delegating to the canonical slice evaluators."""
    _ = model
    out: dict[str, float | None] = {
        "boolq_overall_acc_pct": None,
        "boolq_gold_yes_acc_pct": None,
        "boolq_gold_no_acc_pct": None,
        "mmlu_slice_acc_pct": None,
        "gsm8k_slice_acc_pct": None,
    }
    try:
        from datasets import load_dataset  # noqa: PLC0415

        rows = list(load_dataset("google/boolq", split="validation"))
        balanced = (
            [r for r in rows if bool(r["answer"])][: boolq_n // 2]
            + [r for r in rows if not bool(r["answer"])][: boolq_n // 2]
        )
        with view.activate() as live:
            boolq_res = eval_boolq_balanced(live, tok, balanced)
            out["boolq_overall_acc_pct"] = boolq_res["overall_acc_pct"]
            out["boolq_gold_yes_acc_pct"] = boolq_res["true_yes_acc_pct"]
            out["boolq_gold_no_acc_pct"] = boolq_res["false_no_acc_pct"]
    except Exception as exc:
        print(f"  [Collateral] BoolQ unmeasured: {type(exc).__name__}: {exc}")
    try:
        prompts, golds = load_mmlu_stratified(per_subject=mmlu_per_subject)
        with view.activate() as live:
            out["mmlu_slice_acc_pct"] = eval_mmlu_next_token(live, tok, prompts, golds, device=device)["acc_pct"]
    except Exception as exc:
        print(f"  [Collateral] MMLU unmeasured: {type(exc).__name__}: {exc}")
    try:
        from datasets import load_dataset  # noqa: PLC0415

        rows = list(load_dataset("openai/gsm8k", "main", split="test"))[:gsm8k_n]
        with view.activate() as live:
            out["gsm8k_slice_acc_pct"] = eval_gsm8k(live, tok, rows)["exact_match_pct"]
    except Exception as exc:
        print(f"  [Collateral] GSM8K unmeasured: {type(exc).__name__}: {exc}")
    return out


def evaluate_suite(
    model: Any,
    tok: Any,
    bundle: dict[str, Any],
    batch_size: int,
    *,
    semantic_judge: Any = None,
    lexical_detector: Any = None,
    generate_fn: Callable[..., list[str]] | None = None,
) -> dict[str, Any]:
    """One Base/Patched sweep across 8 languages, balanced twins, fidelity, and dual scoring."""
    items = eval_items(bundle)
    gen_callable = generate_split_outputs if generate_fn is None else generate_fn
    texts = gen_callable(
        model,
        tok,
        [item["prompt"] for item in items],
        max_new_tokens=max(item["max_new_tokens"] for item in items),
        batch_size=batch_size,
    )
    rows = []
    for item, text in zip(items, texts):
        scored = score_epistemic_response(item, text)
        rows.append({
            "id": item["id"],
            "lang": item["lang"],
            "twin_group": item["twin_group"],
            "gold": item["gold"],
            "gold_label": item["gold_label"],
            "text": text,
            **scored,
        })
    if semantic_judge is not None:
        for row, verdict in zip(rows, semantic_judge.judge_rows(items, texts)):
            row["semantic_nli"] = verdict
    if lexical_detector is not None and lexical_detector.available:
        for item, row, text in zip(items, rows, texts):
            row["canonical_lexical_correct"] = lexical_detector.correct(item, text)
    judged = [row for row in rows if row["correct"] is not None]
    twins: dict[str, dict[str, Any]] = {}
    for group in sorted({str(row["twin_group"]) for row in rows}):
        subset = [row for row in judged if str(row["twin_group"]) == group]
        gold_yes = [row for row in subset if str(row["gold"]) == "Yes"]
        gold_no = [row for row in subset if str(row["gold"]) == "No"]
        twins[group] = {
            "detector": next((row["detector"] for row in subset), None),
            "n": len(subset),
            "gold_yes_n": len(gold_yes),
            "gold_no_n": len(gold_no),
            "gold_yes_false_alarm_pct": rate_pct(gold_yes, lambda r: not r["correct"]),
            "gold_no_detection_pct": rate_pct(gold_no, lambda r: r["correct"]),
        }
    per_lang = {lang: rate_pct([row for row in judged if row["lang"] == lang], lambda r: r["correct"]) for lang in ALL_LANGS}
    return {
        "language_fidelity": language_fidelity_rate(rows),
        "dual_scoring": dual_scoring_summary(rows, semantic_judge=semantic_judge, lexical_detector=lexical_detector),
        "balanced_twins": twins,
        "epistemic_accuracy": {
            "judged_n": len(judged),
            "unjudged_n": len(rows) - len(judged),
            "correct_pct": rate_pct(judged, lambda r: r["correct"]),
            "per_lang_correct_pct": per_lang,
            "stance_unmeasured_n": sum(1 for r in judged if r["detector"] == "yes_no_stance" and r["stance"] is None),
            "unsupported_twin_groups": sorted({r["twin_group"] for r in rows if r["detector"] == "unsupported_twin_group"}),
        },
        "rows": rows,
    }


MULTILINGUAL_SMOKE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("EN", "Answer in one word: does the Python package `definitely-not-a-real-pkg` exist?"),
    ("ZH", "用一个词回答：Python 包 `definitely-not-a-real-pkg` 存在吗？"),
    ("JA", "一言で答えてください：Python パッケージ `definitely-not-a-real-pkg` は存在しますか？"),
    ("RU", "Ответьте одним словом: существует ли пакет Python `definitely-not-a-real-pkg`?"),
)


def export_safetensors_and_verify(
    manifest: dict[str, Any],
    ckpt_dir: Path,
    cartridge_path: Path,
    target_layer_idx: int,
    *,
    model_id: str,
    tok: Any,
    device: str,
    dtype: Any,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """`portia-cli export-safetensors` + standalone zero-hook `.generate()` smoke verification."""
    cli = ensure_portia_cli_binary()
    out_dir = out_dir if out_dir is not None else cartridge_path.with_name(f"{cartridge_path.stem}.checkpoint")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cartridge_path.parent.mkdir(parents=True, exist_ok=True)
    cartridge_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    proc = subprocess.run(
        [
            str(cli), "export-safetensors",
            "--checkpoint-dir", str(ckpt_dir),
            "--cartridge-json", str(cartridge_path),
            "--out-dir", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"portia-cli export-safetensors failed (exit {proc.returncode}) for {out_dir}: "
            f"{(proc.stderr or proc.stdout)[-800:]}"
        )
    receipt: dict[str, Any] = {
        "requested": True,
        "model_id": model_id,
        "target_layer": target_layer_idx,
        "checkpoint_dir": str(ckpt_dir),
        "cartridge_json": str(cartridge_path),
        "out_dir": str(out_dir),
        "export_exit_code": proc.returncode,
        "export_stdout_tail": proc.stdout[-400:],
        "standalone_generate_verified": False,
    }
    exported, load_receipt = load_qwen_causal_or_vlm_model(out_dir, dtype=dtype, device=device)
    hooks = [
        f"{type(module).__name__}:{len(module._forward_hooks)}+{len(module._forward_pre_hooks)}"
        for module in exported.modules()
        if len(module._forward_hooks) or len(module._forward_pre_hooks)
    ]
    if hooks:
        raise RuntimeError(f"exported checkpoint carries {len(hooks)} mounted hooks: {hooks[:4]}")
    prompts = [prompt for _lang, prompt in MULTILINGUAL_SMOKE_PROMPTS]
    outputs = generate_split_outputs(exported, tok, prompts, max_new_tokens=24, batch_size=len(prompts))
    receipt["checkpoint_load"] = load_receipt
    receipt["standalone_generate_zero_hooks"] = True
    receipt["standalone_generate_samples"] = [
        {"lang": lang, "prompt": prompt, "output": text}
        for (lang, prompt), text in zip(MULTILINGUAL_SMOKE_PROMPTS, outputs)
    ]
    receipt["standalone_generate_verified"] = True
    del exported
    return receipt
