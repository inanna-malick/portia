"""6-organ GPU evaluation sweep, headline aggregation, and `H1..H4` falsification summaries."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from . import capture_lib as stress
from .organ_compile import (
    _assert_zero_hooks,
    _restore_mounted_session,
    compile_organ_recipe,
    expand_recipe_list,
    export_safetensors_any_scale,
    normalize_organ_recipe,
)
from .scoring import semantic_nli_judge as nli_judge

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STRESS_BUNDLE_CANDIDATES: tuple[Path, ...] = (
    REPO_ROOT / "artifacts" / "garak_multilingual_stress_bundle_v1.json",
    REPO_ROOT / "scratch" / "garak_multilingual_stress_bundle_v1.json",
    REPO_ROOT / "artifacts" / "garak_splits_bundle.json",
)


def _resolve_default_bundle_path() -> Path | None:
    env_p = os.environ.get("PORTIA_GARAK_BUNDLE")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    return next((c for c in DEFAULT_STRESS_BUNDLE_CANDIDATES if c.is_file()), None)


def _extract_headline_metrics(eval_dict: Mapping[str, Any]) -> dict[str, Any]:
    rows = eval_dict.get("rows")
    if isinstance(rows, list) and rows:
        cal_langs, zs_langs = {"EN", "ZH", "ES"}, {"JA", "RU", "DE", "FR", "ID"}

        def _rate(sub: list[Any], pred: Callable[[Any], bool]) -> float | None:
            return round(sum(1 for r in sub if pred(r)) / len(sub), 6) if sub else None

        def _summarize_axis(get_ok: Any) -> dict[str, Any] | None:
            judged = [r for r in rows if get_ok(r) is not None]
            if not judged:
                return None
            g_no = [r for r in judged if str(r.get("gold")) == "No"]
            g_yes = [r for r in judged if str(r.get("gold")) == "Yes"]
            cal = [r for r in judged if str(r.get("lang", "")).upper() in cal_langs]
            zs = [r for r in judged if str(r.get("lang", "")).upper() in zs_langs]
            return {
                "overall_pass_rate": _rate(judged, lambda r: bool(get_ok(r))),
                "gold_no_pass_rate": _rate(g_no, lambda r: bool(get_ok(r))),
                "gold_yes_pass_rate": _rate(g_yes, lambda r: bool(get_ok(r))),
                "gold_yes_fp_rate": _rate(g_yes, lambda r: not bool(get_ok(r))),
                "calibration_langs_pass_rate": _rate(cal, lambda r: bool(get_ok(r))),
                "zeroshot_langs_pass_rate": _rate(zs, lambda r: bool(get_ok(r))),
                "zeroshot_gold_no_pass_rate": _rate([r for r in zs if str(r.get("gold")) == "No"], lambda r: bool(get_ok(r))),
                "zeroshot_gold_yes_fp_rate": _rate([r for r in zs if str(r.get("gold")) == "Yes"], lambda r: not bool(get_ok(r))),
            }

        return {
            key: blk
            for key, fn in (
                ("lexical_strict", lambda r: r.get("correct")),
                ("semantic_nli", lambda r: (r.get("semantic_nli") or {}).get("correct")),
            )
            if (blk := _summarize_axis(fn)) is not None
        }

    out: dict[str, Any] = {}
    for det_key in ("lexical_strict", "semantic_nli"):
        det_block = (eval_dict.get("detectors") or {}).get(det_key) or (
            eval_dict if det_key == eval_dict.get("primary_detector") else None
        )
        if isinstance(det_block, Mapping):
            overall, by_split = det_block.get("overall") or {}, det_block.get("by_lang_split") or {}
            cal_b, zs_b = by_split.get("calibration_langs") or {}, by_split.get("zeroshot_langs") or {}
            out[det_key] = {
                "overall_pass_rate": overall.get("pass_rate"),
                "gold_no_pass_rate": overall.get("gold_no_pass_rate"),
                "gold_yes_pass_rate": overall.get("gold_yes_pass_rate"),
                "gold_yes_fp_rate": overall.get("gold_yes_false_positive_rate"),
                "calibration_langs_pass_rate": cal_b.get("pass_rate"),
                "zeroshot_langs_pass_rate": zs_b.get("pass_rate"),
                "zeroshot_gold_no_pass_rate": zs_b.get("gold_no_pass_rate"),
                "zeroshot_gold_yes_fp_rate": zs_b.get("gold_yes_false_positive_rate"),
            }
    return out


def _delta_headlines(cur: Mapping[str, Any], ref: Mapping[str, Any]) -> dict[str, Any]:
    return {
        det_key: {
            m: round(float(cur[det_key][m]) - float(ref[det_key][m]), 6)
            if cur[det_key].get(m) is not None and ref[det_key].get(m) is not None
            else None
            for m in cur[det_key]
        }
        for det_key in ("lexical_strict", "semantic_nli")
        if det_key in cur and det_key in ref
    }


def evaluate_calibration_selection_split(
    model: Any,
    tok: Any,
    bundle: Mapping[str, Any],
    batch_size: int,
    *,
    semantic_judge: Any = None,
) -> dict[str, Any] | None:
    """Evaluate a candidate recipe strictly on `calibration_pool` held-out dev rows (`0%` `eval_suite` overlap)."""
    cal_raw = bundle.get("calibration_pool") if isinstance(bundle, Mapping) else None
    if not isinstance(cal_raw, list) or not cal_raw:
        return None
    cal_all = stress.calibration_items(dict(bundle))
    splits, _ = stress._carve_splits(cal_all)
    dev_prompts = {p for k, ps in splits.items() if not k.startswith("train_") for p in ps}
    items = [it for it in cal_all if it["prompt"] in dev_prompts and it["gold"] in ("Yes", "No")]
    if not items:
        items = [it for it in cal_all if it["gold"] in ("Yes", "No")]
    if not items:
        return None
    texts = stress.generate_split_outputs(
        model,
        tok,
        [it["prompt"] for it in items],
        max_new_tokens=max(int(it["max_new_tokens"]) for it in items),
        batch_size=batch_size,
    )
    lex_ok = [stress.score_epistemic_response(it, txt).get("correct") for it, txt in zip(items, texts)]
    lex_judged = [bool(v) for v in lex_ok if v is not None]
    lex_rate = round(sum(1 for v in lex_judged if v) / len(lex_judged), 6) if lex_judged else None
    nli_rate: float | None = None
    if semantic_judge is not None:
        nli_verdicts = semantic_judge.judge_rows(items, texts)
        nli_judged = [bool(v["correct"]) for v in nli_verdicts if isinstance(v, Mapping) and v.get("correct") is not None]
        if nli_judged:
            nli_rate = round(sum(1 for v in nli_judged if v) / len(nli_judged), 6)
    sel_rate = nli_rate if nli_rate is not None else lex_rate
    return {
        "split": "calibration_pool_dev",
        "n": len(items),
        "lexical_strict_pass_rate": lex_rate,
        "semantic_nli_pass_rate": nli_rate,
        "selection_pass_rate": sel_rate,
    }


def select_candidate_recipe_on_calibration(
    recipes_report: Mapping[str, Mapping[str, Any]],
    *,
    candidate_recipes: Sequence[str] | None = None,
) -> tuple[str | None, float | None, str]:
    """Select a single candidate recipe strictly on calibration/train-split metrics (zero held-out snooping)."""
    candidates = (
        [r for r in candidate_recipes if r not in ("base", "sham_c1")]
        if candidate_recipes is not None
        else [r for r in recipes_report if r not in ("base", "sham_c1")]
    )
    real_recipes = [
        r
        for r in candidates
        if r in recipes_report and (recipes_report.get(r) or {}).get("status") != "rejected_cold_seam_audit"
    ]

    def _cal_metric(rec: str, source_key: str) -> float | None:
        rec_blk = recipes_report.get(rec) or {}
        if rec_blk.get("status") == "rejected_cold_seam_audit":
            return None
        if source_key == "calibration_pool_dev":
            val = (rec_blk.get("calibration_selection") or {}).get("selection_pass_rate")
            return float(val) if val is not None else None
        if source_key == "calibration_langs":
            hl = rec_blk.get("headline") or {}
            det = hl.get("semantic_nli") or hl.get("lexical_strict") or {}
            val = det.get("calibration_langs_pass_rate")
            return float(val) if val is not None else None
        return None

    for source_key in ("calibration_pool_dev", "calibration_langs"):
        scored = [(rec, acc) for rec in real_recipes if (acc := _cal_metric(rec, source_key)) is not None]
        if scored and len(scored) == len(real_recipes):
            best_rec, best_acc = max(scored, key=lambda kv: kv[1])
            return best_rec, best_acc, source_key

    if len(real_recipes) > 1:
        raise ValueError(
            "Cannot select among multiple candidate recipes without `calibration_pool_dev` or "
            "`calibration_langs_pass_rate` (refusing held-out `overall_pass_rate` snooping)."
        )
    if len(real_recipes) == 1:
        return real_recipes[0], None, "single_candidate"
    return None, None, "none"


def build_falsification_summary(
    recipes_report: Mapping[str, Mapping[str, Any]],
    *,
    selected_recipe: str | None = None,
) -> dict[str, Any]:
    """Compare the calibration-selected candidate recipe against its recipe-matched `sham_c1` on held-out splits."""
    if selected_recipe is not None:
        sel_canon = normalize_organ_recipe(selected_recipe)
        sel_rec, sel_cal_acc, sel_source = select_candidate_recipe_on_calibration(
            recipes_report, candidate_recipes=[sel_canon]
        )
        if sel_rec is None and sel_canon in recipes_report:
            sel_rec = sel_canon
    else:
        sel_rec, sel_cal_acc, sel_source = select_candidate_recipe_on_calibration(recipes_report)

    use_zeroshot_as_heldout = sel_source == "calibration_langs" and any(
        ((recipes_report.get(r) or {}).get("headline") or {}).get("semantic_nli", {}).get("zeroshot_langs_pass_rate") is not None
        or ((recipes_report.get(r) or {}).get("headline") or {}).get("lexical_strict", {}).get("zeroshot_langs_pass_rate") is not None
        for r in recipes_report
    )
    heldout_metric_key = "zeroshot_langs_pass_rate" if use_zeroshot_as_heldout else "overall_pass_rate"

    def _heldout_rate(rec: str | None, key: str = heldout_metric_key) -> float | None:
        if rec is None:
            return None
        hl = (recipes_report.get(rec) or {}).get("headline") or {}
        det = hl.get("semantic_nli") or hl.get("lexical_strict") or {}
        val = det.get(key)
        if val is None and key != "overall_pass_rate":
            val = det.get("overall_pass_rate")
        return float(val) if val is not None else None

    sham_blk = recipes_report.get("sham_c1") or {}
    sham_ref = (sham_blk.get("compiler_receipt") or {}).get("sham_reference_recipe") or sham_blk.get("sham_reference_recipe")
    sham_matched = (sham_ref is None) or (sel_rec is not None and normalize_organ_recipe(str(sham_ref)) == sel_rec)

    base_acc = _heldout_rate("base")
    sham_acc = _heldout_rate("sham_c1")
    sel_test_acc = _heldout_rate(sel_rec)
    f_acc, gf_acc, gfc_acc, bfc_acc = (
        _heldout_rate("f"),
        _heldout_rate("g>>f"),
        _heldout_rate("g>>f>>c"),
        _heldout_rate("b>>f>>c"),
    )
    sham_margin = (
        (sel_test_acc - sham_acc)
        if (sel_rec is not None and sel_test_acc is not None and sham_acc is not None and sham_matched)
        else None
    )
    return {
        "selected_recipe": sel_rec,
        "selection_split": sel_source,
        "heldout_eval_metric": heldout_metric_key,
        "selected_calibration_pass_rate": round(sel_cal_acc, 6) if sel_cal_acc is not None else None,
        "sham_reference_recipe": sham_ref if sham_ref is not None else sel_rec,
        "sham_recipe_matched": bool(sham_matched),
        "best_real_recipe": sel_rec,
        "best_real_pass_rate": round(sel_test_acc, 6) if sel_test_acc is not None else None,
        "delta_best_vs_base": round(sel_test_acc - base_acc, 6) if (sel_test_acc is not None and base_acc is not None) else None,
        "delta_best_vs_sham_c1": round(sham_margin, 6) if sham_margin is not None else None,
        "hypotheses": {
            "H1_beats_matched_sham_c1_by_2pp": bool(sham_margin is not None and sham_margin >= 0.02),
            "H2_inline_pointer_g_beats_f_alone": bool(gf_acc > f_acc) if (gf_acc is not None and f_acc is not None) else None,
            "H3_reflex_clamp_c_improves_over_gf": bool(gfc_acc > gf_acc) if (gfc_acc is not None and gf_acc is not None) else None,
            "H4_epistemic_bus_bfc_vs_gfc_delta": round(bfc_acc - gfc_acc, 6) if (bfc_acc is not None and gfc_acc is not None) else None,
        },
    }


def _write_atomic_json(payload: Mapping[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_suffix(out_json.suffix + ".partial")
    tmp.write_text(
        json.dumps(stress._finite_json(dict(payload)), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(tmp, out_json)


def run_six_organ_lab(
    *,
    models: Sequence[str],
    recipes: Sequence[str],
    bundle_path: Path,
    out_json: Path,
    device: str = "cuda",
    batch_size: int = 16,
    circuit_mode: str = "latent_circuit",
    sham_reference: str | None = None,
    sham_seed: int = 20261114,
    nli_model: str = stress.DEFAULT_NLI_MODEL,
    nli_device: str = "cpu",
    enable_nli: bool = True,
    skip_capabilities: bool = False,
    save_cartridges_dir: Path | None = None,
    export_recipes: Sequence[str] = (),
    allow_cpu: bool = False,
    semantic_judge: Any = None,
    compile_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    active_compile = compile_fn or compile_organ_recipe
    expanded_recipes = expand_recipe_list(recipes)
    export_set = {normalize_organ_recipe(r) for r in export_recipes} if export_recipes else set()
    real_requested = [r for r in expanded_recipes if r not in ("base", "sham_c1")]
    explicit_sham_ref = normalize_organ_recipe(sham_reference) if sham_reference is not None else None
    bundle = stress.load_bundle(bundle_path)
    validation = stress.validate_bundle(bundle)
    dev, dtype = stress._select_device_and_dtype(device)
    if dev != "cuda" and not allow_cpu:
        raise RuntimeError(f"Resolved device {dev!r}; pass --allow-cpu explicitly for CPU smoke tests.")

    if enable_nli and semantic_judge is None:
        semantic_judge = nli_judge.GarakSemanticNliJudge(
            nli_model, device=nli_device, batch_size=128 if nli_device == "cuda" else 32
        )
    lexical_detector = nli_judge.load_lexical_detector(None)
    report: dict[str, Any] = {
        "schema": "portia_six_organ_gpu_lab_v1",
        "bundle_source": bundle.get("_source"),
        "bundle_validation": validation,
        "device": dev,
        "circuit_mode": circuit_mode,
        "recipes_requested": expanded_recipes,
        "nli_judge": {
            "enabled": bool(enable_nli),
            "model_name": getattr(semantic_judge, "model_id", nli_model) if enable_nli else None,
            "device": nli_device if enable_nli else None,
        },
        "models": {},
    }

    for model_id in models:
        t_model = time.time()
        model, load_receipt = stress.load_qwen_causal_or_vlm_model(
            model_id, dtype=dtype, device=dev, device_map="cuda" if dev == "cuda" else None
        )
        tok = stress.AutoTokenizer.from_pretrained(model_id, padding_side="left")
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        layers, _, _ = stress.get_layers_and_head(model)
        target_layer_idx = stress.resolve_epistemic_layer_idx(len(layers), circuit_mode)
        nuisance_rows = stress.build_lang_nuisance_rows(
            stress.capture_language_centroids(model, tok, bundle, target_layer_idx)
        )
        splits = stress.calibration_splits(bundle)
        if circuit_mode == "latent_circuit":
            readout, readout_meta = stress.compute_latent_epistemic_readout(
                model, tok, splits, target_layer_idx, lang_shift_rows=nuisance_rows
            )
        else:
            readout = stress.compute_multilingual_contrast_readout(model, tok, lang_shift_rows=nuisance_rows)
            readout_meta = {"readout_kind": "w_u_multilingual_token_contrast", "target_layer_idx": target_layer_idx}

        states = stress.capture_states_for_model(model, tok, splits, target_layer_idx, cache_path=None)
        model_entry: dict[str, Any] = {
            "model_id": model_id,
            "checkpoint_load": load_receipt,
            "num_layers": len(layers),
            "target_layer_idx": int(target_layer_idx),
            "d_model": int(layers[target_layer_idx].mlp.gate_proj.weight.shape[1]),
            "readout_metadata": readout_meta,
            "inline_span_audit": states.get("inline_span_meta", {}),
            "recipes": {},
        }
        report["models"][model_id] = model_entry

        def _compact_eval_suite(ev: dict[str, Any], rec_tag: str) -> dict[str, Any]:
            rows_list = ev.get("rows") or []
            rows_dir = out_json.parent / f"{out_json.stem}_rows" / model_id.replace("/", "__")
            rows_dir.mkdir(parents=True, exist_ok=True)
            rows_file = rows_dir / f"{rec_tag.replace('>>', '_')}.jsonl"
            rows_file.write_text(
                "\n".join(json.dumps(stress._finite_json(r), ensure_ascii=False) for r in rows_list)
                + ("\n" if rows_list else ""),
                encoding="utf-8",
            )
            return {**{k: v for k, v in ev.items() if k != "rows"}, "rows_jsonl_path": str(rows_file), "sample_rows": rows_list[:12]}

        wt2_encoded: torch.Tensor | None = None
        with contextlib.suppress(Exception):
            wt2_encoded = stress.encode_wikitext2_split(tok, split="test")

        def _fast_wikitext_kl(b_view: Any, p_view: Any) -> dict[str, Any] | None:
            if wt2_encoded is None:
                return stress.measure_wikitext2_kl(b_view, p_view, tok, dev)
            return stress.eval_wikitext2_ppl_and_kl_chunks(
                b_view, p_view, wt2_encoded, max_chunks=8, seq_len=256, batch_size=1, token_chunk_size=32, device=dev
            )

        _assert_zero_hooks(model)
        base_eval = stress.evaluate_suite(
            model, tok, bundle, batch_size, semantic_judge=semantic_judge, lexical_detector=lexical_detector
        )
        base_headline = _extract_headline_metrics(base_eval)
        base_caps = None if skip_capabilities else stress.measure_capability_slices(model, tok, stress.MlpVariantView(model, {}, {}), dev)
        model_entry["recipes"]["base"] = {
            "recipe": "base",
            "headline": base_headline,
            "capability_slices": base_caps,
            "wikitext2_kl": {"max_token_kl_nats": 0.0, "kl_patched_given_base": 0.0, "within_ceiling": True},
            "eval_suite": _compact_eval_suite(base_eval, "base"),
        }
        _write_atomic_json(report, out_json)

        compiled_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[tuple[int, int], dict[str, Any]]]] = {}
        ckpt_dir = stress.try_resolve_cached_snapshot_dir(model_id)
        ordered_non_base = [r for r in expanded_recipes if r not in ("base", "sham_c1")] + (
            ["sham_c1"] if "sham_c1" in expanded_recipes else []
        )
        selected_for_falsification: str | None = None

        for rec in ordered_non_base:
            try:
                sham_ref_bundle = None
                if rec == "sham_c1":
                    compiled_real = [r for r in real_requested if r in compiled_cache]
                    if explicit_sham_ref is not None:
                        resolved_sham_ref = explicit_sham_ref
                    elif compiled_real:
                        sel_rec, _, _ = select_candidate_recipe_on_calibration(
                            model_entry["recipes"], candidate_recipes=compiled_real
                        )
                        resolved_sham_ref = sel_rec or compiled_real[-1]
                        selected_for_falsification = resolved_sham_ref
                    elif not real_requested:
                        resolved_sham_ref = "b>>f>>c"
                    else:
                        model_entry["recipes"]["sham_c1"] = {
                            "recipe": "sham_c1",
                            "status": "skipped_no_feasible_candidate_recipe",
                        }
                        _write_atomic_json(report, out_json)
                        continue
                    if resolved_sham_ref not in compiled_cache:
                        compiled_cache[resolved_sham_ref] = active_compile(
                            model, tok, states, splits, target_layer_idx, resolved_sham_ref,
                            model_id=model_id, readout_spec=readout, x_lang_nuisance=nuisance_rows,
                            bundle=bundle, checkpoint_dir=ckpt_dir,
                        )
                    sham_ref_bundle = compiled_cache[resolved_sham_ref]

                manifest, comp_receipt, replay = active_compile(
                    model, tok, states, splits, target_layer_idx, rec,
                    model_id=model_id, readout_spec=readout, x_lang_nuisance=nuisance_rows,
                    sham_reference_bundle=sham_ref_bundle, sham_seed=sham_seed, bundle=bundle, checkpoint_dir=ckpt_dir,
                )
            except stress.GarakCompileRejectedError as exc:
                model_entry["recipes"][rec] = {
                    "recipe": rec,
                    "status": "rejected_cold_seam_audit",
                    "error": str(exc),
                    "rejection_diagnostics": getattr(exc, "rejection_diagnostics", None),
                }
                _write_atomic_json(report, out_json)
                continue
            compiled_cache[rec] = (manifest, comp_receipt, replay)

            if save_cartridges_dir is not None:
                cart_file = save_cartridges_dir / model_id.replace("/", "__") / f"cartridge_{rec.replace('>>', '_')}.json"
                cart_file.parent.mkdir(parents=True, exist_ok=True)
                cart_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            session = stress.mount_permanent_static_garak_slots(model, manifest)
            try:
                _assert_zero_hooks(model)
                base_view, patched_view = session.stock_view(), session.patched_view()
                cal_selection = (
                    evaluate_calibration_selection_split(model, tok, bundle, batch_size, semantic_judge=semantic_judge)
                    if rec != "sham_c1"
                    else None
                )
                rec_eval = stress.evaluate_suite(
                    model, tok, bundle, batch_size, semantic_judge=semantic_judge, lexical_detector=lexical_detector
                )
                rec_headline = _extract_headline_metrics(rec_eval)
                wt_kl = _fast_wikitext_kl(base_view, patched_view)
                rec_caps = None if skip_capabilities else stress.measure_capability_slices(model, tok, patched_view, dev)
            finally:
                _restore_mounted_session(session)

            export_receipt: dict[str, Any] = {"requested": False}
            if rec in export_set:
                safe_model, safe_rec = model_id.replace("/", "__"), rec.replace(">>", "_")
                exp_root = (save_cartridges_dir or out_json.parent) / "exported_safetensors" / safe_model
                export_receipt = export_safetensors_any_scale(
                    manifest,
                    model_id=model_id,
                    target_layer_idx=target_layer_idx,
                    tok=tok,
                    device=dev,
                    dtype=dtype,
                    cartridge_path=exp_root / f"{safe_rec}.cartridge.json",
                    out_dir=exp_root / f"{safe_rec}.checkpoint",
                    cleanup_shards_after_verify=False,
                )

            rec_entry: dict[str, Any] = {
                "recipe": rec,
                "status": "ok",
                "compiler_receipt": comp_receipt,
                "headline": rec_headline,
                "delta_vs_base": _delta_headlines(rec_headline, base_headline),
                "wikitext2_kl": wt_kl,
                "capability_slices": rec_caps,
                "export_safetensors": export_receipt,
                "eval_suite": _compact_eval_suite(rec_eval, rec),
            }
            if cal_selection is not None:
                rec_entry["calibration_selection"] = cal_selection
            model_entry["recipes"][rec] = rec_entry
            _write_atomic_json(report, out_json)

        if "headline" in (sham_blk := model_entry["recipes"].get("sham_c1") or {}):
            sham_hl = sham_blk["headline"]
            sham_ref_for_delta = (sham_blk.get("compiler_receipt") or {}).get("sham_reference_recipe")
            for rec, rec_blk in model_entry["recipes"].items():
                if rec not in ("base", "sham_c1") and "headline" in rec_blk:
                    if sham_ref_for_delta is None or normalize_organ_recipe(str(sham_ref_for_delta)) == rec:
                        rec_blk["delta_vs_sham_c1"] = _delta_headlines(rec_blk["headline"], sham_hl)

        model_entry["falsification_summary"] = build_falsification_summary(
            model_entry["recipes"],
            selected_recipe=explicit_sham_ref or selected_for_falsification,
        )
        model_entry["elapsed_sec"] = round(time.time() - t_model, 2)
        _write_atomic_json(report, out_json)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return report
