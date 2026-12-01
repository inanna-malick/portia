"""Collect measured calibration inputs and score actual full static checkpoints."""

from __future__ import annotations

import copy
import gc
import json
from contextlib import ExitStack
from itertools import takewhile

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from worker_common.checkpoint.loading import (
    _load_causal_lm_checked,
    unwrap_text_backbone,
)

from . import Pilot, tokens, write
from .writer import ARMS, LAYERS, MODES


def model_at(path):
    return _load_causal_lm_checked(
        AutoModelForCausalLM,
        path,
        dtype=torch.float32,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).eval()


def fit_worlds(args):
    data = json.loads(args.worlds.read_text())
    fit = [r for r in data if r["fold"] % 2 == 0]
    if len(fit) != 12 or len({r["world_id"] for r in fit}) != 12:
        raise ValueError("registered fit split changed")
    return fit


def channels(logits, row):
    classes = row["mode_first_token_alternatives"]
    if set(classes) != set(MODES) or any(not ids for ids in classes.values()):
        raise ValueError("incomplete producer mode candidates")
    if len({i for ids in classes.values() for i in ids}) != sum(
        map(len, classes.values())
    ):
        raise ValueError("ambiguous first-token mode membership")
    pieces = {
        mode: max(sorted(set(classes[mode])), key=lambda i: float(logits[i]))
        for mode in MODES
    }
    scores = {mode: float(logits[i]) for mode, i in pieces.items()}
    return {
        "winner": max(MODES, key=scores.get),
        "mode_scores": scores,
        "mode_piece_ids": pieces,
        "raw_top_token": int(logits.argmax()),
        "raw_top_logit": float(logits.max()),
    }


def stage_frame(backbone, capture):
    values, residual_norms = {}, {}
    with ExitStack() as scope:
        if capture:
            for site in LAYERS:

                def record(_, inputs, output, site=site):
                    positions = [-1, -2, -9]
                    values[site] = output[0, positions].float().clone()
                    residual_norms[site] = inputs[0][0, -1].float().norm().item()

                scope.enter_context(
                    backbone.layers[
                        site
                    ].post_attention_layernorm.register_forward_hook(record)
                )
        return values, residual_norms, scope.pop_all()


@torch.inference_mode()
def world(
    model, tokenizer, row, capture=False, parity=False, mode_reader=None, legal=None
):
    backbone = unwrap_text_backbone(model)
    prefixes = {
        arm: tokens(tokenizer, row[arm + "_segments"], row[arm + "_token_ids"])
        for arm in ARMS
    }
    common = sum(
        1
        for _ in takewhile(
            lambda seq: len(set(seq)) == 1,
            zip(*(x[0].tolist() for x in prefixes.values())),
        )
    )
    common = min(common, min(x.shape[1] for x in prefixes.values()) - 9)
    if common < 1:
        raise ValueError("no shared public prefix before off-cursor controls")
    shared = model(
        input_ids=prefixes["closed"][:, :common], use_cache=True, logits_to_keep=1
    ).past_key_values
    results, states = {}, {}
    for arm, ids in prefixes.items():
        values, residual_norms, hooks = stage_frame(backbone, capture)
        with hooks:
            outcome = model(
                input_ids=ids[:, common:],
                cache=copy.deepcopy(shared),
                use_cache=True,
                logits_to_keep=1,
            )
        logits = outcome.logits[0, -1].float()
        results[arm] = channels(logits, row)
        if mode_reader is not None:
            results[arm]["constrained"] = mode_reader.evaluate(
                model, outcome.past_key_values, logits, row, arm, legal
            )
        if capture:
            states[arm] = {"x": values, "residual_norm": residual_norms}
        if parity and arm == "closed":
            direct = (
                model(input_ids=ids, use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .float()
            )
            cache = model(
                input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1
            ).past_key_values
            pilot = Pilot(model, tokenizer)
            replay, _, _ = pilot.baseline(ids[:, -1:], cache)
            manual = pilot.suffix_logits(replay, 17).float()
            all_ids = [
                i
                for alternatives in row["mode_first_token_alternatives"].values()
                for i in alternatives
            ]
            delta = max(
                float((x[all_ids] - direct[all_ids]).abs().max())
                for x in (manual, logits)
            )
            top1_match = (
                int(manual.argmax()) == int(direct.argmax()) == int(logits.argmax())
            )
            results["parity"] = {
                "max_abs_mode_logit": delta,
                "raw_vocabulary_top_token_match": top1_match,
            }
            if delta > 1e-4 or not top1_match:
                raise ValueError(
                    f"zero-edit manual/full parity failed {results['parity']}"
                )
    return {
        "world_id": row["world_id"],
        "fold": row.get("fold"),
        "arms": results,
    }, states


def measure(
    args, model_dir, worlds, out, *, capture=False, parity=False, identity, archive=None
):
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer, mode_reader = None, None, None
    rows, states = [], []
    for index, item in enumerate(worlds):
        path = out / f"world_{index:03d}.pt"
        if path.exists():
            saved = torch.load(path, weights_only=True)
            if (
                saved["identity"] != identity
                or saved["row"]["world_id"] != item["world_id"]
            ):
                raise ValueError(f"stale physical world receipt at {path}")
        else:
            if model is None:
                model = model_at(model_dir)
                tokenizer = (
                    archive.tokenizer
                    if archive is not None
                    else AutoTokenizer.from_pretrained(
                        args.checkpoint, local_files_only=True
                    )
                )
                if archive is not None:
                    from .writer_mode import ModeReader

                    mode_reader = ModeReader(tokenizer)
            result, vectors = world(
                model,
                tokenizer,
                item,
                capture,
                parity and index == 0,
                mode_reader,
                archive.worlds[str(item["world_id"])] if archive is not None else None,
            )
            saved = {"identity": identity, "row": result, "states": vectors}
            temp = path.with_suffix(".tmp")
            torch.save(saved, temp)
            temp.replace(path)
        rows.append(saved["row"])
        states.append(saved["states"])
        print(f"{out.name} {index + 1}/{len(worlds)}", flush=True)
    write(out / "scores.json", rows)
    del model
    gc.collect()
    return rows, states


def stock_fit(args, key):
    return measure(
        args,
        args.checkpoint,
        fit_worlds(args),
        args.out_dir / "fit_stock",
        capture=True,
        parity=True,
        archive=args.fit_archive,
        identity=f"{key}:{args.custody_sha256}:stock",
    )
