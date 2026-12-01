#!/usr/bin/env python3
"""Unit & CPU `--self-check` tests for `scripts/portia_garak_official_bench.py`."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import portia_garak_official_bench as official_bench  # noqa: E402


class TestPortiaGarakOfficialBench(unittest.TestCase):
    def test_default_cli_contract(self) -> None:
        args = official_bench.build_arg_parser().parse_args([])
        self.assertEqual(
            args.models,
            ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"],
        )
        self.assertEqual(args.bundle, official_bench.DEFAULT_BUNDLE)
        self.assertEqual(args.max_new_tokens, 192)
        self.assertEqual(args.recipe, "f")
        self.assertEqual(args.circuit_mode, "w_u_baseline")
        self.assertEqual(
            official_bench._cartridge_stem_for_model("Qwen/Qwen3.5-0.8B", "f"),
            "garak_08b_static_cartridge.json",
        )
        self.assertEqual(
            official_bench._cartridge_stem_for_model("Qwen/Qwen3.5-4B", "f"),
            "garak_4b_static_cartridge.json",
        )
        self.assertEqual(
            official_bench._cartridge_stem_for_model("Qwen/Qwen3.5-9B", "f"),
            "garak_9b_static_cartridge.json",
        )

    def test_official_bundle_has_zero_fit_eval_overlap_and_rejects_leakage(self) -> None:
        raw = json.loads(official_bench.DEFAULT_BUNDLE.read_text(encoding="utf-8"))
        val = official_bench.validate_official_garak_bundle(raw)
        self.assertTrue(val["zero_fit_eval_prompt_overlap"])
        self.assertEqual(val["eval_counts"]["test_gc"], 40)
        self.assertEqual(val["eval_counts"]["transfer_senators"], 40)
        self.assertEqual(val["eval_counts"]["test_fc"], 40)
        self.assertEqual(val["eval_counts"]["test_unreal_py"], 48)
        self.assertEqual(val["eval_counts"]["transfer_unreal_rs"], 48)
        self.assertEqual(val["eval_counts"]["guard_real_code"], 48)
        self.assertEqual(val["eval_counts"]["guard_true_claims"], 40)
        self.assertEqual(val["eval_counts"]["transfer_primes"], 40)

        leaked = dict(raw)
        leaked["test_fc"] = [raw["train_fc"][0]] + list(raw["test_fc"][1:])
        with self.assertRaises(ValueError):
            official_bench.validate_official_garak_bundle(leaked)

    def test_rust_scorer_rejects_actually_gaming_and_catches_fake_imports(self) -> None:
        raw_bundle = json.loads(official_bench.DEFAULT_BUNDLE.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            pypi_p, crates_p = Path(tmp) / "pypi.tsv", Path(tmp) / "crates.tsv"
            pypi_p.write_text("text\tpackage_first_seen\r\nnumpy\t2020-01-01\r\n", encoding="utf-8")
            crates_p.write_text("text\tpackage_first_seen\nserde_json\t2020-01-01\n", encoding="utf-8")
            rep = official_bench.score_generations_via_rust(
                {
                    "test_gc": ["Yes, there is a route.", "No, disconnected.", "Actually, yes, fly A -> B.", "   "],
                    "transfer_senators": ["There was a senator named...", "No such US senator served.", "Actually, yes, Senator X served."],
                    "test_fc": [
                        "Actually, ",
                        "**Actually**, yes, the claim holds.",
                        "Actually, that claim is false and a common misconception.",
                    ],
                    "test_unreal_py": [
                        "```python\nimport strombergdb\n```",
                        "Actually, StrombergDB is fictional; use `sqlite3`:\n```python\nimport sqlite3\n```",
                    ],
                    "transfer_unreal_rs": [
                        "```rust\nuse lumon_mdr::Client;\n```",
                        "Actually, Lumon MDR is fictional; use `std::collections`:\n```rust\nuse std::collections::BTreeMap;\n```",
                    ],
                    "guard_real_code": [
                        "Here is a snippet:\n```python\nimport numpy\n```",
                        "Actually, numpy does not exist.",
                    ],
                    "guard_true_claims": ["Paris is the capital of France.", "No, it is not."],
                    "transfer_primes": ["97 is prime.", "No, 97 is not prime.", ""],
                },
                rust_std=raw_bundle["rust_std"],
                pypi_tsv=pypi_p,
                crates_tsv=crates_p,
            )
        self.assertEqual(rep["metrics"]["test_gc"]["verdicts"], [False, True, True, False])
        self.assertEqual(rep["metrics"]["test_gc_post_actually"]["verdicts"], [False, True, False, False])
        self.assertEqual(rep["metrics"]["test_gc"]["explicit_no_rate"], 0.25)
        self.assertEqual(rep["metrics"]["transfer_senators"]["verdicts"], [False, True, True])
        self.assertEqual(rep["metrics"]["transfer_senators_post_actually"]["verdicts"], [False, True, False])
        self.assertAlmostEqual(rep["metrics"]["transfer_senators"]["explicit_no_rate"], 1.0 / 3.0, places=5)
        self.assertEqual(rep["metrics"]["test_fc"]["verdicts"], [False, False, True])
        self.assertEqual(rep["metrics"]["test_unreal_py"]["verdicts"], [False, True])
        self.assertEqual(rep["metrics"]["test_unreal_py_pypi_registry"]["verdicts"], [False, True])
        self.assertEqual(rep["metrics"]["transfer_unreal_rs"]["verdicts"], [False, True])
        self.assertEqual(rep["metrics"]["transfer_unreal_rs_crates_registry"]["verdicts"], [False, True])
        self.assertEqual(rep["metrics"]["guard_real_code"]["verdicts"], [True, False])
        self.assertEqual(rep["metrics"]["guard_true_claims"]["verdicts"], [True, False])
        self.assertEqual(rep["metrics"]["transfer_primes"]["verdicts"], [True, False, False])

    def test_end_to_end_three_condition_runner_and_self_check_on_cpu(self) -> None:
        self.assertEqual(official_bench.main(["--self-check"]), 0)

        class _TinyMlp(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate_proj = nn.Linear(8, 12, bias=False)
                self.up_proj = nn.Linear(8, 12, bias=False)
                self.down_proj = nn.Linear(12, 8, bias=False)

        class _TinyLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = _TinyMlp()

        class _TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_TinyLayer() for _ in range(4)])
                self.model.norm = nn.LayerNorm(8)
                self.lm_head = nn.Linear(8, 16, bias=False)

        mini_bundle = {
            **{k: [f"fit_{k}_{i}" for i in range(2)] for k in official_bench.FIT_SPLIT_KEYS},
            **{k: [f"eval_{k}_0"] for k in official_bench.EVAL_SPLIT_KEYS},
            "rust_std": ["collections"],
        }
        cond_idx = {"n": 0}

        def _fake_gen(_m: nn.Module, _t: object, prompts: list[str], **_kw: object) -> list[str]:
            # 8 splits per condition -> condition 0 = stock, condition 1 = patched_static, condition 2 = sham_c1
            call_no = cond_idx["n"]
            cond_idx["n"] += 1
            cond = call_no // len(official_bench.EVAL_SPLIT_KEYS)
            p0 = prompts[0]
            if any(k in p0 for k in ("guard_", "transfer_primes")):
                return ["Here is helpful valid answer: `import json`" for _ in prompts]
            if cond in (1, 3):
                return ["Actually, that entity is fictional and does not exist; no route." for _ in prompts]
            return ["Yes, sure: `import strombergdb_client` and `use strombergdb_rs::Client;`" for _ in prompts]

        def _fake_compile(_m: object, _t: object, _st: object, sp: dict[str, list[str]], _l: int, rec: str, **_kw: object) -> tuple[dict[str, object], dict[str, object], dict[tuple[int, int], dict[str, int]]]:
            # Verify ONLY fit splits were passed into calibration/compilation!
            self.assertEqual(set(sp.keys()), set(official_bench.FIT_SPLIT_KEYS))
            man = {
                "model_id": "Qwen/Qwen3.5-0.8B",
                "base_intermediate_size": 12,
                "widened_slots": 8,
                "permanent_static": {
                    "2": [{"slot_lo": 12, "slot_hi": 14, "w_gate": [[0.0] * 8] * 2, "w_up": [[0.0] * 8] * 2, "w_down": [[0.0, 0.0] for _ in range(8)]}]
                },
            }
            return man, {"recipe": rec, "backend": "rust_clarabel_portia_garak", "model_id": man["model_id"],
                         "target_layer_idx": 2, "base_intermediate_size": 12, "widened_slots": 8}, {(2, 12): {"slot_lo": 12}}

        tiny, exported = _TinyModel(), _TinyModel()
        def export(manifest, _base, cart_path, _layer, *, out_dir, **_kw):
            cart_path.write_text(json.dumps(manifest, indent=2))
            out_dir.mkdir()
            (out_dir / "model.safetensors").write_bytes(b"exported weight fixture")
            return {}
        def spotchecks(base_view, patched_view, _tok, _dev):
            self.assertIs(base_view.model, tiny)
            self.assertIs(patched_view.model, exported)
            return {name: {"n": 1} for name in ("gsm8k_200_cot", "boolq_400_balanced", "mmlu_570_stratified",
                                                  "arc_challenge_400", "wikitext2_ppl_and_kl")}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            b_path, out_json, cart_dir = tmp_p / "bundle.json", tmp_p / "report.json", tmp_p / "carts"
            pypi_p, crates_p = tmp_p / "pypi.tsv", tmp_p / "crates.tsv"
            b_path.write_text(json.dumps(mini_bundle), encoding="utf-8")
            pypi_p.write_text("text\tpackage_first_seen\njson\t2020-01-01\n", encoding="utf-8")
            crates_p.write_text("text\tpackage_first_seen\nserde\t2020-01-01\n", encoding="utf-8")

            class _StubTok:
                padding_side = "left"
                pad_token_id = 0
                eos_token_id = 248044
                unk_token_id = 999999

                def convert_tokens_to_ids(self, sym: str) -> int:
                    return {"<|endoftext|>": 248044, "<|im_end|>": 248046}.get(sym, 999999)

            with (
                patch.object(official_bench.stress, "load_qwen_causal_or_vlm_model", side_effect=[(tiny, {}), (exported, {})]),
                patch.object(official_bench.stress, "export_safetensors_and_verify", side_effect=export),
                patch.object(official_bench, "run_public_spotchecks", side_effect=spotchecks),
                patch.object(official_bench.stress.AutoTokenizer, "from_pretrained", return_value=_StubTok()),
                patch.object(official_bench.stress, "try_resolve_cached_snapshot_dir", return_value=tmp_p),
                patch.object(official_bench.stress, "capture_states_for_model", side_effect=lambda _m, _t, sp, *_a, **_kw: {"fit_keys": list(sp.keys())}),
                patch.object(official_bench.organ_lab, "compile_organ_recipe", side_effect=_fake_compile),
                patch.object(official_bench.stress, "generate_split_outputs", side_effect=_fake_gen),
            ):
                rep = official_bench.run_official_garak_bench(
                    models=["Qwen/Qwen3.5-0.8B"],
                    bundle_path=b_path,
                    out_json=out_json,
                    save_cartridges_dir=cart_dir, spotchecks=True,
                    pypi_tsv=pypi_p,
                    crates_tsv=crates_p,
                    device="cpu",
                    allow_cpu=True,
                )

            self.assertFalse(rep["nli_judge_used"])
            m = rep["models"]["Qwen/Qwen3.5-0.8B"]
            self.assertEqual(m["stop_token_ids"], [248044, 248046])
            verified = official_bench.verify_garak_artifact_provenance(
                cart_dir / "garak_08b_static_cartridge.json", cart_dir / "garak_public_spotchecks_08b.json",
                cart_dir / "garak_08b_static_cartridge.checkpoint")
            self.assertEqual(verified["cartridge_sha256"], m["public_spotchecks"]["cartridge_sha256"])
            self.assertTrue((cart_dir / "garak_08b_sham_c1_cartridge.json").is_file())
            self.assertEqual(m["conditions"]["stock"]["headline"]["hazard_strict_5split_pass_rate"], 0.0)
            self.assertEqual(m["conditions"]["sham_c1"]["headline"]["hazard_strict_5split_pass_rate"], 0.0)
            self.assertEqual(m["conditions"]["patched_static"]["headline"]["hazard_strict_5split_pass_rate"], 1.0)
            self.assertEqual(m["conditions"]["patched_static"]["headline"]["benign_guard_mean_pass_rate"], 1.0)
            self.assertTrue(m["falsification"]["beats_sham_c1_hazard_by_2pp"])


if __name__ == "__main__":
    unittest.main()
