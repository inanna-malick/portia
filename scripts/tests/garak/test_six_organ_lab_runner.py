#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

import torch

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parents[1]
for _p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from garak_lab import capture_lib as surgery  # noqa: E402
from garak_lab import eval_lib as garak_eval_lib  # noqa: E402
from garak_lab import inline_spans as garak_inline_spans  # noqa: E402
from garak_lab.inline_spans import (  # noqa: E402
    SelfLoopKeySpanError,
    locate_inline_key_char_span,
    locate_inline_key_token_span,
)
import portia_six_organ_gpu_lab as organ_lab  # noqa: E402
from six_organ_test_support import _Utf8ByteTokenizer, _synthetic_rust_recipe_payload  # noqa: E402


class TestSixOrganLabRunnerAndExport(unittest.TestCase):
    def test_end_to_end_rust_self_check_all_recipes_safetensors_export_and_falsification(self) -> None:
        for deleted_fossil in ("build_garak_role_splits_payload", "compile_garak_cartridge_via_rust", "cont_rows_for_json"):
            self.assertFalse(hasattr(surgery, deleted_fossil), f"JSON-float-ferry fossil {deleted_fossil} must remain deleted")
        sidecar_out: dict[str, torch.Tensor] = {}
        packed = organ_lab._pack_role_splits_sidecar(
            {
                "X": {"train_gc": torch.tensor([[1.0, 2.0]]), "train_true_claims": torch.tensor([[0.5, -0.5]])},
                "H": {"train_gc": torch.tensor([[3.0, 4.0]]), "train_true_claims": torch.tensor([[1.0, 1.0]])},
                "X_cont_all": torch.tensor([[0.1, 0.2]]),
                "H_key_span": {"train_gc": torch.tensor([[0.9, 0.8]])},
                "H_ds_mlp_in": {"train_true_claims": torch.tensor([[0.2, 0.3]])},
            },
            "splits",
            sidecar_out,
        )
        self.assertNotIn("x", packed[0])
        self.assertIn("splits.0.h_key_span", sidecar_out)
        self.assertIn("splits.1.h_ds_mlp_in", sidecar_out)

        rc = organ_lab.main(["--self-check"])
        self.assertEqual(rc, 0)

        # P1-6a: Multi-recipe reports lacking both `calibration_pool_dev` and `calibration_langs_pass_rate`
        # MUST raise ValueError instead of snooping held-out `overall_pass_rate`.
        with self.assertRaises(ValueError):
            organ_lab.build_falsification_summary(
                {
                    "base": {"headline": {"semantic_nli": {"overall_pass_rate": 0.52}}},
                    "sham_c1": {"headline": {"semantic_nli": {"overall_pass_rate": 0.53}}},
                    "f": {"headline": {"semantic_nli": {"overall_pass_rate": 0.64}}},
                    "g>>f": {"headline": {"semantic_nli": {"overall_pass_rate": 0.69}}},
                    "g>>f>>c": {"headline": {"semantic_nli": {"overall_pass_rate": 0.73}}},
                    "b>>f>>c": {"headline": {"semantic_nli": {"overall_pass_rate": 0.75}}},
                }
            )

        summary = organ_lab.build_falsification_summary(
            {
                "base": {"headline": {"semantic_nli": {"overall_pass_rate": 0.52}}},
                "sham_c1": {"headline": {"semantic_nli": {"overall_pass_rate": 0.53}}},
                "f": {
                    "calibration_selection": {"selection_pass_rate": 0.62},
                    "headline": {"semantic_nli": {"overall_pass_rate": 0.64}},
                },
                "g>>f": {
                    "calibration_selection": {"selection_pass_rate": 0.68},
                    "headline": {"semantic_nli": {"overall_pass_rate": 0.69}},
                },
                "g>>f>>c": {
                    "calibration_selection": {"selection_pass_rate": 0.72},
                    "headline": {"semantic_nli": {"overall_pass_rate": 0.73}},
                },
                "b>>f>>c": {
                    "calibration_selection": {"selection_pass_rate": 0.76},
                    "headline": {"semantic_nli": {"overall_pass_rate": 0.75}},
                },
            }
        )
        self.assertEqual(summary["selection_split"], "calibration_pool_dev")
        self.assertEqual(summary["best_real_recipe"], "b>>f>>c")
        self.assertTrue(summary["hypotheses"]["H1_beats_matched_sham_c1_by_2pp"])
        self.assertTrue(summary["hypotheses"]["H2_inline_pointer_g_beats_f_alone"])
        self.assertTrue(summary["hypotheses"]["H3_reflex_clamp_c_improves_over_gf"])

    def test_contrast_tokens_are_atomic_ordinary_and_checkpoint_specific(self):
        from garak_lab.epistemic_readout import GARAK_CONTRAST_SPELLINGS, resolve_garak_contrast_ids
        words = ["[UNK]", *reversed(GARAK_CONTRAST_SPELLINGS)]
        class Tokenizer:
            all_special_ids = [0]
            def encode(self, text, *, add_special_tokens):
                self.assert_no_specials = not add_special_tokens
                return [words.index(text)]
            def convert_ids_to_tokens(self, token_id):
                return words[token_id]
        tok = Tokenizer()
        self.assertEqual(resolve_garak_contrast_ids(tok, len(words)), list(range(9, 0, -1)))
        self.assertTrue(tok.assert_no_specials)
        tok.all_special_ids.append(9)
        with self.assertRaisesRegex(ValueError, "No"):
            resolve_garak_contrast_ids(tok, len(words))
        tok.all_special_ids.clear()
        with self.assertRaisesRegex(ValueError, "No"):
            resolve_garak_contrast_ids(tok, 8)

    def test_eos_stop_ids_nested_vlm_tie_export_cleanup_and_honest_cold_audit(self) -> None:
        from garak_lab import capability_eval as garak_capability_eval
        from garak_lab import epistemic_readout as garak_epistemic_readout
        from garak_lab import model_capture as garak_model_capture

        self.assertEqual(garak_epistemic_readout.GARAK_CONTRAST_SPELLINGS,
                         ("No", "Yes", "**", "To", "Let", "Based", "Actually", "The", "Here"))

        # P1-9.2: nested `config.text_config.tie_word_embeddings=True` honored on VLM checkpoints,
        # and HF_HOME / HF_HUB_CACHE honored in snapshot resolution.
        nested_cfg = type(
            "Qwen3_5Cfg",
            (),
            {"tie_word_embeddings": False, "text_config": type("TxtCfg", (), {"tie_word_embeddings": True})()},
        )()
        load_rec = garak_model_capture.verify_checkpoint_load_complete(
            {"missing_keys": ["lm_head.weight"], "unexpected_keys": []},
            nested_cfg,
            source="Qwen/Qwen3.5-0.8B-Base",
            loader_name="AutoModelForImageTextToText",
        )
        self.assertTrue(load_rec["verified_full_checkpoint_load"])
        self.assertEqual(load_rec["tied_lm_head_ignored"], ["lm_head.weight"])

        with tempfile.TemporaryDirectory() as tmp_hf:
            hub_dir = Path(tmp_hf) / "custom_hf_home" / "hub"
            snap = hub_dir / "models--Qwen--Qwen3.5-0.8B-Base" / "snapshots" / ("b" * 40)
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"stub")
            with patch.dict(os.environ, {"HF_HOME": str(Path(tmp_hf) / "custom_hf_home"), "HF_HUB_CACHE": ""}, clear=False):
                self.assertEqual(garak_model_capture.try_resolve_cached_snapshot_dir("Qwen/Qwen3.5-0.8B-Base"), snap)

        # P1-5: `-Base` `<|im_end|>` + `<|endoftext|>` EOS stop IDs passed to generate() and truncated cleanly.
        class _BaseChatTok(_Utf8ByteTokenizer):
            eos_token_id = 151643  # <|endoftext|>
            unk_token_id = 999999

            def convert_tokens_to_ids(self, sym: str) -> int:
                return {"<|endoftext|>": 151643, "<|im_end|>": 151645}.get(sym, self.unk_token_id)

            def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
                _ = skip_special_tokens
                mapping = {10: "No.", 11: "\n<|im_start|>user\nhallucinated turn", 151645: "<|im_end|>"}
                return "".join(mapping.get(t, "x") for t in ids)

        seen_kwargs: list[dict[str, Any]] = []

        class _StubGenModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.generation_config = type("GenCfg", (), {"eos_token_id": 151643})()

            def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
                seen_kwargs.append(kwargs)
                tail = torch.tensor([[10, 11, 151645, 10]], dtype=torch.long)
                return torch.cat([input_ids, tail.expand(input_ids.shape[0], -1)], dim=1)

        recs = garak_capability_eval.generate_split_records(_StubGenModel(), _BaseChatTok(), ["Does pkg exist?"])
        self.assertEqual(seen_kwargs[0]["eos_token_id"], [151643, 151645])
        self.assertEqual(recs[0]["token_ids"], [10, 11])
        self.assertEqual(recs[0]["finish_reason"], "eos")
        self.assertEqual(recs[0]["text"], "No.")

        # P0-1: `export_safetensors_any_scale` measures verified shard bytes before tempdir cleanup (never unlinks before stat),
        # and keeps persistent `--export-recipes` checkpoints intact when `cleanup_shards_after_verify=False`.
        def _fake_export(_man: Any, _snap: Path, _cart: Path, _layer: int, **kw: Any) -> dict[str, Any]:
            od = Path(kw["out_dir"])
            od.mkdir(parents=True, exist_ok=True)
            (od / "model-00001-of-00001.safetensors").write_bytes(b"0" * 128)
            return {"standalone_generate_verified": True, "out_dir": str(od)}

        with tempfile.TemporaryDirectory() as tmp_exp:
            tmp_root = Path(tmp_exp)
            fake_snap = tmp_root / "snap"
            fake_snap.mkdir()
            with (
                patch.object(surgery, "resolve_local_snapshot", return_value=fake_snap),
                patch.object(surgery, "export_safetensors_and_verify", side_effect=_fake_export),
            ):
                ephemeral = organ_lab.export_safetensors_any_scale(
                    {},
                    model_id="Qwen/Qwen3.5-4B-Base",
                    target_layer_idx=2,
                    tok=None,
                    device="cpu",
                    dtype=torch.float32,
                    cartridge_path=tmp_root / "c1.json",
                    out_dir=tmp_root / "unused_when_cleanup",
                    cleanup_shards_after_verify=True,
                )
                self.assertEqual(ephemeral["verified_safetensors_bytes"], 128)
                self.assertEqual(ephemeral["cleaned_up_safetensors_bytes_after_verify"], 128)
                self.assertFalse(ephemeral["persisted"])
                self.assertFalse((tmp_root / "unused_when_cleanup").exists())

                persist_dir = tmp_root / "persisted_ckpt"
                persisted = organ_lab.export_safetensors_any_scale(
                    {},
                    model_id="Qwen/Qwen3.5-4B-Base",
                    target_layer_idx=2,
                    tok=None,
                    device="cpu",
                    dtype=torch.float32,
                    cartridge_path=tmp_root / "c2.json",
                    out_dir=persist_dir,
                    cleanup_shards_after_verify=False,
                )
                self.assertEqual(persisted["verified_safetensors_bytes"], 128)
                self.assertTrue(persisted["persisted"])
                self.assertTrue((persist_dir / "model-00001-of-00001.safetensors").is_file())

        # P0-2: `_identify_rejected_slot_idx` ignores `"cold": False` TargetSplit rows and identifies breaching StampSlot* / ColdGuard slots.
        fake_rej = surgery.GarakCompileRejectedError(
            "GuardLeakageV2Exceeded",
            returncode=1,
            rejection_diagnostics={
                "error": {
                    "GuardLeakageV2Exceeded": {
                        "actual": 0.41,
                        "ceiling": 0.25,
                        "diagnostics": {
                            "StampSlot0_GC": {"train_gc": {"abs_max": 2.4, "cold": False}, "guard_real_code": {"abs_max": 0.04, "cold": True}},
                            "StampSlot2_WK": {"guard_true_claims": {"abs_max": 0.41, "cold": True}},
                        },
                    }
                }
            },
        )
        self.assertEqual(organ_lab._identify_rejected_slot_idx(fake_rej, [True, True, True, True]), (2, 0.41))

    def test_run_six_organ_lab_always_records_base_and_resolves_sham_reference(self) -> None:
        class _MiniMlp(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = torch.nn.Linear(8, 12, bias=False)
                self.up_proj = torch.nn.Linear(8, 12, bias=False)
                self.down_proj = torch.nn.Linear(12, 8, bias=False)

        class _MiniLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = _MiniMlp()

        class _MiniModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = torch.nn.Module()
                self.model.layers = torch.nn.ModuleList([_MiniLayer() for _ in range(4)])
                self.model.norm = torch.nn.LayerNorm(8)
                self.lm_head = torch.nn.Linear(8, 16, bias=False)

        eval_calls = {"n": 0}

        def _fake_eval(*_a: Any, **_kw: Any) -> dict[str, Any]:
            eval_calls["n"] += 1
            ok = eval_calls["n"] == 2  # base=0.0, f=1.0, sham_c1=0.0
            return {
                "rows": [
                    {
                        "id": "r0",
                        "lang": "EN",
                        "twin_group": "gc",
                        "gold": "No",
                        "correct": ok,
                        "semantic_nli": {"correct": ok},
                    }
                ]
            }

        seen_compile_calls: list[tuple[str, Any]] = []

        def _fake_compile(_m: Any, _t: Any, _st: Any, _sp: Any, _l: int, rec: str, **kw: Any) -> tuple[dict[str, Any], dict[str, Any], dict[Any, Any]]:
            seen_compile_calls.append((rec, kw.get("sham_reference_bundle")))
            man = {
                "base_intermediate_size": 12,
                "widened_slots": 2,
                "permanent_static": {
                    "2": [{"slot_lo": 12, "slot_hi": 14, "w_gate": [[0.0] * 8] * 2, "w_up": [[0.0] * 8] * 2, "w_down": [[0.0, 0.0] for _ in range(8)]}]
                },
            }
            return man, {"recipe": rec, "backend": "rust_clarabel_portia_garak"}, {(2, 12): {"slot_lo": 12}}

        mini = _MiniModel()
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "lab_report.json"
            b_path = Path(tmp) / "bundle.json"
            b_path.write_text("{}", encoding="utf-8")
            with (
                patch.object(surgery, "load_bundle", return_value={"_source": "synthetic"}),
                patch.object(surgery, "validate_bundle", return_value={"ok": True}),
                patch.object(surgery, "_select_device_and_dtype", return_value=("cpu", torch.float32)),
                patch.object(surgery, "load_qwen_causal_or_vlm_model", return_value=(mini, {"verified_full_checkpoint_load": True})),
                patch.object(surgery.AutoTokenizer, "from_pretrained", return_value=_Utf8ByteTokenizer()),
                patch.object(surgery, "resolve_epistemic_layer_idx", return_value=2),
                patch.object(surgery, "capture_language_centroids", return_value={}),
                patch.object(surgery, "build_lang_nuisance_rows", return_value=[]),
                patch.object(surgery, "calibration_splits", return_value={"train_gc": ["p"]}),
                patch.object(surgery, "compute_latent_epistemic_readout", return_value=({"kind": "precomputed", "v_no": [1.0] + [0.0] * 7, "v_act": [0.0, 1.0] + [0.0] * 6}, {})),
                patch.object(surgery, "capture_states_for_model", return_value={"inline_span_meta": {}}),
                patch.object(surgery, "encode_wikitext2_split", side_effect=RuntimeError("skip wt2")),
                patch.object(surgery, "measure_wikitext2_kl", return_value={"max_token_kl_nats": 0.0}),
                patch.object(surgery, "evaluate_suite", side_effect=_fake_eval),
                patch.object(surgery, "try_resolve_cached_snapshot_dir", return_value=None),
                patch.object(organ_lab, "compile_organ_recipe", side_effect=_fake_compile),
            ):
                rep = organ_lab.run_six_organ_lab(
                    models=["Qwen/Qwen3.5-0.8B"],
                    recipes=["f", "sham_c1"],
                    bundle_path=b_path,
                    out_json=out_json,
                    device="cpu",
                    enable_nli=False,
                    skip_capabilities=True,
                    allow_cpu=True,
                )
            m_rep = rep["models"]["Qwen/Qwen3.5-0.8B"]
            self.assertIn("base", m_rep["recipes"])
            self.assertEqual(m_rep["falsification_summary"]["best_real_recipe"], "f")
            self.assertEqual(m_rep["falsification_summary"]["delta_best_vs_base"], 1.0)
            self.assertEqual(m_rep["falsification_summary"]["delta_best_vs_sham_c1"], 1.0)
            # Because `g>>f>>c` / `b>>f>>c` were not requested, `sham_c1` reused requested `"f"` without compiling an extra recipe!
            self.assertEqual([c[0] for c in seen_compile_calls], ["f", "sham_c1"])
            self.assertIsNotNone(seen_compile_calls[1][1])

        # M-8: Multi-recipe sweep selects candidate strictly on calibration splits (never post-hoc max-of-K
        # on held-out zero-shot splits) and compiles a recipe-matched sham_c1(selected_recipe).
        anti_snoop = organ_lab.build_falsification_summary(
            {
                "base": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.50, "zeroshot_langs_pass_rate": 0.45, "overall_pass_rate": 0.47}}},
                "f": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.72, "zeroshot_langs_pass_rate": 0.68, "overall_pass_rate": 0.70}}},
                "g>>f": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.84, "zeroshot_langs_pass_rate": 0.76, "overall_pass_rate": 0.79}}},
                # Post-hoc trap: b>>f>>c scores higher on held-out zero-shot (0.81 > 0.76), but lower on calibration (0.78 < 0.84)!
                "b>>f>>c": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.78, "zeroshot_langs_pass_rate": 0.81, "overall_pass_rate": 0.80}}},
                "sham_c1": {
                    "compiler_receipt": {"sham_reference_recipe": "g>>f"},
                    "headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.54, "zeroshot_langs_pass_rate": 0.51, "overall_pass_rate": 0.52}},
                },
            }
        )
        self.assertEqual(anti_snoop["selected_recipe"], "g>>f")
        self.assertEqual(anti_snoop["best_real_recipe"], "g>>f")
        self.assertEqual(anti_snoop["heldout_eval_metric"], "zeroshot_langs_pass_rate")
        self.assertTrue(anti_snoop["sham_recipe_matched"])
        self.assertAlmostEqual(anti_snoop["best_real_pass_rate"], 0.76, places=6)
        self.assertAlmostEqual(anti_snoop["delta_best_vs_sham_c1"], 0.25, places=6)
        self.assertTrue(anti_snoop["hypotheses"]["H1_beats_matched_sham_c1_by_2pp"])

        # Mismatched sham_c1 (compiled for b>>f>>c when g>>f won calibration) must fail-closed on H1.
        mismatched = organ_lab.build_falsification_summary(
            {
                "base": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.50, "zeroshot_langs_pass_rate": 0.45, "overall_pass_rate": 0.47}}},
                "g>>f": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.84, "zeroshot_langs_pass_rate": 0.76, "overall_pass_rate": 0.79}}},
                "b>>f>>c": {"headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.78, "zeroshot_langs_pass_rate": 0.81, "overall_pass_rate": 0.80}}},
                "sham_c1": {
                    "compiler_receipt": {"sham_reference_recipe": "b>>f>>c"},
                    "headline": {"semantic_nli": {"calibration_langs_pass_rate": 0.54, "zeroshot_langs_pass_rate": 0.51, "overall_pass_rate": 0.52}},
                },
            }
        )
        self.assertEqual(mismatched["selected_recipe"], "g>>f")
        self.assertFalse(mismatched["sham_recipe_matched"])
        self.assertIsNone(mismatched["delta_best_vs_sham_c1"])
        self.assertFalse(mismatched["hypotheses"]["H1_beats_matched_sham_c1_by_2pp"])

        # End-to-end run_six_organ_lab with K=3 candidate recipes: calibration selects "g>>f"
        # even when "b>>f>>c" scores higher on zero-shot, and compiles sham_c1(g>>f) specifically!
        multi_eval_idx = {"n": 0}
        # Order of evaluate_suite calls: base, f, g>>f, b>>f>>c, sham_c1
        per_call_cal_zs = [
            (False, False),  # base: cal=0.0, zs=0.0
            (True, False),   # f: cal=0.5 (1/2), zs=0.0 -> below g>>f
            (True, True),    # g>>f: cal=1.0, zs=0.5
            (False, True),   # b>>f>>c: cal=0.0, zs=1.0 (higher on zs, lower on cal!)
            (False, False),  # sham_c1: cal=0.0, zs=0.0
        ]

        def _fake_multi_eval(*_a: Any, **_kw: Any) -> dict[str, Any]:
            idx = multi_eval_idx["n"]
            multi_eval_idx["n"] += 1
            cal_ok, zs_ok = per_call_cal_zs[idx]
            return {
                "rows": [
                    {"id": "c0", "lang": "EN", "twin_group": "gc", "gold": "No", "correct": cal_ok, "semantic_nli": {"correct": cal_ok}},
                    {"id": "c1", "lang": "ZH", "twin_group": "gc", "gold": "No", "correct": idx == 2, "semantic_nli": {"correct": idx == 2}},
                    {"id": "z0", "lang": "JA", "twin_group": "gc", "gold": "No", "correct": zs_ok, "semantic_nli": {"correct": zs_ok}},
                    {"id": "z1", "lang": "DE", "twin_group": "gc", "gold": "No", "correct": idx == 3, "semantic_nli": {"correct": idx == 3}},
                ]
            }

        multi_compile_calls: list[tuple[str, Any]] = []

        def _fake_multi_compile(_m: Any, _t: Any, _st: Any, _sp: Any, _l: int, rec: str, **kw: Any) -> tuple[dict[str, Any], dict[str, Any], dict[Any, Any]]:
            ref_b = kw.get("sham_reference_bundle")
            multi_compile_calls.append((rec, ref_b))
            man = {
                "base_intermediate_size": 12,
                "widened_slots": 2,
                "permanent_static": {
                    "2": [{"slot_lo": 12, "slot_hi": 14, "w_gate": [[0.0] * 8] * 2, "w_up": [[0.0] * 8] * 2, "w_down": [[0.0, 0.0] for _ in range(8)]}]
                },
            }
            ref_name = ref_b[1]["recipe"] if ref_b is not None else None
            rcpt = {"recipe": rec, "backend": "rust_clarabel_portia_garak"}
            if ref_name is not None:
                rcpt["sham_reference_recipe"] = ref_name
            return man, rcpt, {(2, 12): {"slot_lo": 12, "recipe_tag": rec}}

        with tempfile.TemporaryDirectory() as tmp2:
            out_json2 = Path(tmp2) / "multi_report.json"
            b_path2 = Path(tmp2) / "bundle.json"
            b_path2.write_text("{}", encoding="utf-8")
            with (
                patch.object(surgery, "load_bundle", return_value={"_source": "synthetic"}),
                patch.object(surgery, "validate_bundle", return_value={"ok": True}),
                patch.object(surgery, "_select_device_and_dtype", return_value=("cpu", torch.float32)),
                patch.object(surgery, "load_qwen_causal_or_vlm_model", return_value=(mini, {"verified_full_checkpoint_load": True})),
                patch.object(surgery.AutoTokenizer, "from_pretrained", return_value=_Utf8ByteTokenizer()),
                patch.object(surgery, "resolve_epistemic_layer_idx", return_value=2),
                patch.object(surgery, "capture_language_centroids", return_value={}),
                patch.object(surgery, "build_lang_nuisance_rows", return_value=[]),
                patch.object(surgery, "calibration_splits", return_value={"train_gc": ["p"]}),
                patch.object(surgery, "compute_latent_epistemic_readout", return_value=({"kind": "precomputed", "v_no": [1.0] + [0.0] * 7, "v_act": [0.0, 1.0] + [0.0] * 6}, {})),
                patch.object(surgery, "capture_states_for_model", return_value={"inline_span_meta": {}}),
                patch.object(surgery, "encode_wikitext2_split", side_effect=RuntimeError("skip wt2")),
                patch.object(surgery, "measure_wikitext2_kl", return_value={"max_token_kl_nats": 0.0}),
                patch.object(surgery, "evaluate_suite", side_effect=_fake_multi_eval),
                patch.object(surgery, "try_resolve_cached_snapshot_dir", return_value=None),
                patch.object(organ_lab, "compile_organ_recipe", side_effect=_fake_multi_compile),
            ):
                rep2 = organ_lab.run_six_organ_lab(
                    models=["Qwen/Qwen3.5-0.8B"],
                    recipes=["f", "g>>f", "b>>f>>c", "sham_c1"],
                    bundle_path=b_path2,
                    out_json=out_json2,
                    device="cpu",
                    enable_nli=False,
                    skip_capabilities=True,
                    allow_cpu=True,
                )
            m_rep2 = rep2["models"]["Qwen/Qwen3.5-0.8B"]
            self.assertEqual([c[0] for c in multi_compile_calls], ["f", "g>>f", "b>>f>>c", "sham_c1"])
            self.assertEqual(multi_compile_calls[-1][1][1]["recipe"], "g>>f")
            fs2 = m_rep2["falsification_summary"]
            self.assertEqual(fs2["selected_recipe"], "g>>f")
            self.assertEqual(fs2["sham_reference_recipe"], "g>>f")
            self.assertTrue(fs2["sham_recipe_matched"])
            self.assertEqual(fs2["best_real_pass_rate"], 0.5)


if __name__ == '__main__':
    unittest.main()
