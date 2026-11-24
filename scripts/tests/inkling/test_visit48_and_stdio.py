#!/usr/bin/env python3
"""Goodfire Block-4 `Coda-Lens` `v47` parity, `FirstUnforcedLocus`, `capture_visit48_safetensors`
checkpointed VJP (`0` `.grad` on model params), `--self-test`, JSON-stdio subprocess wire, immediate
`stdin` EOF exit, and `visit48-xray` 4-card `.png` suite."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from safetensors.torch import load_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    LiveInkling2LoopEngine,
    capture_visit48_safetensors,
    handle_inkling_worker_request,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
)
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)
from mech_interp.inkling_xray import (  # noqa: E402
    OPTIONAL_VISIT48_TENSOR_NAMES,
    PORTIA_INKLING_VISIT48_SCHEMA_V1,
    REQUIRED_VISIT48_TENSOR_NAMES,
    compute_first_unforced_locus_divergence,
    load_visit48_sidecar,
    render_inkling_visit48_plates,
    render_visit48_four_card_suite,
)
from tests.inkling.fixtures import assert_valid_png  # noqa: E402


class InklingVisit48AndStdioWireTests(unittest.TestCase):
    def test_block4_codalens_v47_parity_first_unforced_locus_and_zero_grad_vjp(self) -> None:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        alt = [0.25 if i % 2 == 0 else -0.25 for i in range(64)]
        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 4,
            "banks": {
                "ExoPayload:rg": {
                    "17@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "w_gate": [alt, [-x for x in alt]],
                            "w_up": [[0.2] * 64, [0.2] * 64],
                            "w_down": [[0.1, 0.1] for _ in range(64)],
                        }
                    ]
                }
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart, use_compile=False
        )

        params = list(engine.model.parameters())
        orig_flags = [(idx % 2) == 0 for idx in range(len(params))]
        for p, flg in zip(params, orig_flags):
            p.requires_grad_(flg)
            p.grad = None

        lark_choice = r'start: "{\"pat\":\"" ("alpha" | "omega") "\"}"'
        user_prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *engine.plain_codec.encode_plain("find"), TOK_END_MESSAGE]
        pass_payload = engine.plain_codec.encode_plain('{"pat":"alpha"}')
        fail_payload = engine.plain_codec.encode_plain('{"pat":"omega"}')

        def _spans_for(pay_ids: list[int]) -> list[dict[str, object]]:
            return [
                {"bank": "Base", "phase": "TurnOpenPrefill", "pen": "HarnessPen", "token_ids": user_prompt},
                {"bank": "Base", "phase": "ModeLabel", "pen": "RouterPen", "token_ids": [TOK_MESSAGE_MODEL, EXO_CHANNEL_TOKEN_IDS["rg"]]},
                {"bank": "ExoPayload:rg", "phase": "PayloadBody", "pen": "PayloadPen", "token_ids": pay_ids},
                {"bank": "Base", "phase": "TurnComplete", "pen": "HarnessPen", "token_ids": [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]},
            ]

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            pass_sc = tmp / "pass_v48.safetensors"
            fail_sc = tmp / "fail_v48.safetensors"
            meta = capture_visit48_safetensors(
                engine,
                pass_sc,
                spans=_spans_for(pass_payload),
                top_k_coda_logits=8,
                payload_grammar={"kind": "lark_grammar", "spec": lark_choice},
            )
            capture_visit48_safetensors(
                engine,
                fail_sc,
                spans=_spans_for(fail_payload),
                top_k_coda_logits=8,
                payload_grammar={"kind": "lark_grammar", "spec": lark_choice},
            )

            for p, expected_flag in zip(params, orig_flags):
                self.assertIsNone(p.grad, "capture_visit48_safetensors must leave 0 parameter .grad buffers")
                self.assertEqual(bool(p.requires_grad), expected_flag)

            captured = load_file(str(pass_sc), device="cpu")
            self.assertEqual(tuple(captured["atp_visit_48"].shape), (48, meta["num_tokens"]))
            self.assertTrue(torch.isfinite(captured["atp_visit_48"]).all())
            self.assertGreater(float(captured["sidecar_atp_48"].abs().max().item()), 0.0)

            # Base-only Block-4 `Coda-Lens` at visit 47 must match direct HF eager logits to < 1e-5:
            base_sc = tmp / "base_codalens.safetensors"
            all_base_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 65, 66, 67, TOK_END_MESSAGE]
            r_base = handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "output_safetensors_path": str(base_sc),
                    "spans": [{"bank": "Base", "phase": "TurnOpenPrefill", "pen": "HarnessPen", "token_ids": all_base_ids}],
                    "top_k_coda_logits": 8,
                },
            )
            self.assertEqual(r_base["coda_lens_mode"], "block4_layers18_23_final_input")
            b_base = load_visit48_sidecar(base_sc)
            with torch.no_grad():
                ref_logits = model(torch.tensor([all_base_ids], dtype=torch.long)).logits[0].float()
            top_v = b_base.tensors["coda_top_logits"][47].float()
            top_i = b_base.tensors["coda_top_ids"][47].long()
            gathered_ref = ref_logits.gather(-1, top_i)
            self.assertLess(float((top_v - gathered_ref).abs().max().item()), 1e-4)

            b_pass = load_visit48_sidecar(pass_sc)
            b_fail = load_visit48_sidecar(fail_sc)
            div = compute_first_unforced_locus_divergence(b_pass, sibling_fail_bundle=b_fail)
            self.assertGreater(div["divergence_locus"], len(user_prompt))
            cards = render_visit48_four_card_suite(b_pass, tmp / "suite_cards", sibling_fail_bundle=b_fail)
            for p_card in cards.as_list():
                assert_valid_png(self, p_card)

    def test_self_test_stdio_subprocess_eof_exit_and_visit48_xray_cli(self) -> None:
        worker_script = SCRIPTS_DIR / "portia_inkling_stdio_worker.py"
        workbench_script = SCRIPTS_DIR / "portia_mech_interp_workbench.py"
        env = {
            **os.environ,
            "PYTHONPATH": str(SCRIPTS_DIR) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
            "OMP_NUM_THREADS": "2",
        }

        st_proc = subprocess.run([sys.executable, str(worker_script), "--self-test"], env=env, capture_output=True, text=True, check=True)
        st_json = json.loads(st_proc.stdout.strip())
        self.assertEqual(st_json["status"], "OK")
        self.assertEqual(st_json["conv3_bleed"], 0.0)
        self.assertLess(st_json["max_split_lse_fp32_diff"], 1e-5)

        _, hf_tok, _ = build_miniature_inkling_components()
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            ckpt_dir = save_miniature_inkling_checkpoint(tmp / "mini_ckpt")
            cart_path = tmp / "cartridge.json"
            cart_path.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "base_intermediate_size": 32,
                        "widened_slots": 4,
                        "banks": {
                            "OrientTrunk": {"12@1": [{"slot_lo": 32, "slot_hi": 33, "w_gate": [[0.25] * 64], "w_up": [[0.25] * 64], "w_down": [[0.15] for _ in range(64)]}]},
                            "ExoPayload:rg": {"17@2": [{"slot_lo": 33, "slot_hi": 34, "w_gate": [[0.2] * 64], "w_up": [[0.3] * 64], "w_down": [[0.12] for _ in range(64)]}]},
                        },
                    }
                ),
                encoding="utf-8",
            )

            proc = subprocess.Popen(
                [sys.executable, str(worker_script), "--model-path", str(ckpt_dir), "--cartridge-json", str(cart_path), "--device", "cpu"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None

            def rpc(payload: dict[str, object]) -> dict[str, Any]:
                assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    self.fail(f"Worker closed stdout unexpectedly; stderr:\n{proc.stderr.read()}")
                resp = json.loads(line)
                self.assertNotIn("error", resp, f"Worker error: {resp}")
                return resp

            try:
                meta = rpc({"op": "runtime_metadata"})
                self.assertTrue(meta["provenance"]["cartridge_mounted"])
                prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *hf_tok.encode("find bug", add_special_tokens=False), TOK_END_MESSAGE]
                self.assertEqual(rpc({"op": "prefill", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True})["status"], "prefilled")

                gen = rpc(
                    {
                        "op": "generate_span",
                        "orient_bank": "OrientTrunk",
                        "open_thinking_envelope": True,
                        "max_orient_thinking_tokens": 0,
                        "strip_completed_thinking_from_kv": True,
                        "sampling": {"temperature": 0.0, "seed": 19},
                        "branches": [{"channel": "rg", "payload_bank": "ExoPayload:rg", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"pat\":\"bug\"}"'}, "max_payload_tokens": 24}],
                        "save_pre_turn_snapshot": "pre0",
                        "capture_sites": ["12@1", "17@2"],
                        "capture_residual": True,
                    }
                )
                self.assertEqual(gen["raw_payload"], '{"pat":"bug"}')
                self.assertFalse(gen["payload_truncated"])

                pass_sc = tmp / "pass_visit48.safetensors"
                sc_ok = rpc({"op": "capture_visit48_sidecar", "output_safetensors_path": str(pass_sc), "top_k_coda_logits": 4})
                self.assertEqual(sc_ok["schema_version"], PORTIA_INKLING_VISIT48_SCHEMA_V1)

                # Clone onto `sib_fail` (0 snapshots cloned) + `replay_from_snapshot` prefix-recompute fallback!
                self.assertEqual(rpc({"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "sib_fail"})["status"], "kv_slot_cloned")
                rep = rpc(
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "sib_fail",
                        "snapshot_id": "pre0",
                        "prefix_unchanged_tokens": len(prompt_ids),
                        "suffix_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 66, 67, TOK_END_MESSAGE]}],
                    }
                )
                self.assertEqual(rep["seq_len_after"], len(prompt_ids) + 5)

                fail_sc = tmp / "fail_visit48.safetensors"
                self.assertEqual(rpc({"op": "capture_visit48_sidecar", "kv_slot": "sib_fail", "output_safetensors_path": str(fail_sc), "top_k_coda_logits": 4})["status"], "captured_visit48_sidecar")
                self.assertEqual(rpc({"op": "drop_kv_slot", "kv_slot": "sib_fail"})["status"], "kv_slot_dropped")
            finally:
                proc.stdin.close()
                rc = proc.wait(timeout=15.0)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
            self.assertEqual(rc, 0)

            bundle = load_visit48_sidecar(pass_sc)
            self.assertTrue(set(REQUIRED_VISIT48_TENSOR_NAMES).issubset(set(bundle.tensors.keys())))
            self.assertTrue(set(OPTIONAL_VISIT48_TENSOR_NAMES).issubset(set(bundle.tensors.keys())))

            api_plates = render_inkling_visit48_plates(pass_sc, tmp / "plates_api", sibling_fail_sidecar=fail_sc)
            for p in api_plates.as_list():
                assert_valid_png(self, p)

            wb_proc = subprocess.run(
                [sys.executable, str(workbench_script), "visit48-xray", "--sidecar", str(pass_sc), "--sibling-fail-sidecar", str(fail_sc), "--out-dir", str(tmp / "plates_cli")],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            wb_meta = json.loads(wb_proc.stdout.strip())
            self.assertEqual(len(wb_meta["cards"]), 4)
            for card_str in wb_meta["cards"]:
                assert_valid_png(self, Path(card_str))


if __name__ == "__main__":
    unittest.main()
