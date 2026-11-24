#!/usr/bin/env python3
"""Oracles 4 & 5: `TurnBoundarySnapshot` `hypothesis` invariants, JSON-stdio subprocess wire, and `visit48-xray`."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from hypothesis import Phase, given, settings
from hypothesis import strategies as st
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.engine import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_SYSTEM,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
    strip_completed_thinking_spans,
)
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)
from mech_interp.inkling_xray import (  # noqa: E402
    OPTIONAL_VISIT48_TENSOR_NAMES,
    PORTIA_INKLING_VISIT48_SCHEMA_V1,
    REQUIRED_VISIT48_TENSOR_NAMES,
    load_visit48_sidecar,
    render_inkling_visit48_plates,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_cache_ring_and_conv_bounds(test: unittest.TestCase, cache: object, *, swa_limit: int = 8) -> None:
    layers = getattr(cache, "layers")
    test.assertEqual(len(layers), 48)
    for idx, layer in enumerate(layers):
        test.assertFalse(bool(getattr(layer, "record_past", False)), f"layer {idx} has record_past=True")
        if getattr(layer, "is_sliding", False) and layer.is_initialized and layer.keys is not None:
            test.assertLessEqual(int(layer.keys.shape[-2]), swa_limit)
            test.assertLessEqual(int(layer.values.shape[-2]), swa_limit)
        for s_idx in range(4):
            ct = layer.conv_states.get(s_idx)
            if ct is not None:
                test.assertLessEqual(int(ct.shape[-1]), 4)


def _assert_valid_png(test: unittest.TestCase, path: Path) -> tuple[int, int]:
    test.assertTrue(path.is_file(), f"Missing X-ray plate {path}")
    raw = path.read_bytes()
    test.assertGreater(len(raw), 1024)
    test.assertEqual(raw[:8], PNG_MAGIC)
    test.assertEqual(raw[12:16], b"IHDR")
    width, height = struct.unpack(">II", raw[16:24])
    test.assertGreater(width, 200)
    test.assertGreater(height, 200)
    return width, height


class InklingSnapshotsProtocolAndXRayOracleTests(unittest.TestCase):
    @settings(max_examples=8, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
    @given(
        user_body=st.lists(st.integers(min_value=35, max_value=115), min_size=4, max_size=14),
        think_budget=st.integers(min_value=0, max_value=3),
        strip_thinking=st.booleans(),
        folded_summary=st.lists(st.integers(min_value=40, max_value=100), min_size=2, max_size=6),
    )
    def test_oracle_4_turn_boundary_snapshot_thinking_strip_and_interior_fold_parity(
        self,
        user_body: list[int],
        think_budget: int,
        strip_thinking: bool,
        folded_summary: list[int],
    ) -> None:
        """Oracle 4 (`hypothesis`): Prove 0.0 snapshot boundary restore and < 1e-6 stripped/folded replay parity."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 4,
            "banks": {
                "ExoRole:implementer": {
                    "6": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [[0.2] * 64],
                            "w_up": [[0.2] * 64],
                            "w_down": [[0.1] for _ in range(64)],
                        }
                    ]
                },
                "OrientTrunk": {
                    "12@1": [
                        {
                            "slot_lo": 33,
                            "slot_hi": 34,
                            "w_gate": [[0.25] * 64],
                            "w_up": [[0.25] * 64],
                            "w_down": [[0.12] for _ in range(64)],
                        }
                    ]
                },
                "ExoPayload:rg": {
                    "17@2": [
                        {
                            "slot_lo": 34,
                            "slot_hi": 35,
                            "w_gate": [[0.2] * 64],
                            "w_up": [[0.3] * 64],
                            "w_down": [[0.1] for _ in range(64)],
                        }
                    ]
                },
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )

        eff_sys = [
            TOK_MESSAGE_SYSTEM,
            TOK_CONTENT_TEXT,
            *engine.plain_codec.encode_plain("Thinking effort level: 0.9"),
            TOK_END_MESSAGE,
        ]
        turn0_user = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *user_body, TOK_END_MESSAGE]
        prefix_seq = [*eff_sys, *turn0_user]

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "Base", "token_batches": [prefix_seq], "reset_kv": True},
        )
        boundary_logits_t0 = engine._current_slot().last_logits.clone()
        _assert_cache_ring_and_conv_bounds(self, engine._current_slot().cache, swa_limit=8)

        rg_lark = r'start: "{\"q\":\"x\"}"'
        gen = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "role_stance_bank": "ExoRole:implementer",
                "orient_bank": "OrientTrunk",
                "open_thinking_envelope": True,
                "max_orient_thinking_tokens": think_budget,
                "strip_completed_thinking_from_kv": strip_thinking,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 23},
                "branches": [
                    {
                        "channel": "rg",
                        "plan_gear_shift": None,
                        "payload_bank": "ExoPayload:rg",
                        "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                        "max_payload_tokens": 24,
                    },
                    {
                        "channel": "respond",
                        "plan_gear_shift": None,
                        "payload_bank": "Base",
                        "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "ok"'},
                        "max_payload_tokens": 12,
                    },
                ],
                "save_pre_turn_snapshot": "snap_t0",
                "save_post_turn_snapshot": "snap_t1",
            },
        )
        self.assertEqual(gen["status"], "generated_span")
        _assert_cache_ring_and_conv_bounds(self, engine._current_slot().cache, swa_limit=8)

        spans = gen["spans"]
        for i, sp in enumerate(spans):
            self.assertEqual(sp["step_index"], i)
            self.assertGreater(len(sp["token_ids"]), 0)
        self.assertEqual(spans[0]["phase"], "TurnOpenPrefill")
        self.assertEqual(spans[0]["token_ids"], [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING])

        mode_span = next(sp for sp in spans if sp["phase"] == "ModeLabel")
        if gen["channel"] == "rg":
            self.assertEqual(mode_span["token_ids"], [EXO_CHANNEL_TOKEN_IDS["rg"]])
            self.assertEqual(gen["raw_payload"], '{"q":"x"}')
        else:
            self.assertEqual(gen["channel"], "respond")
            self.assertEqual(mode_span["token_ids"], [EXO_CHANNEL_TOKEN_IDS["respond"]])
            self.assertEqual(gen["raw_payload"], "ok")

        self.assertEqual(spans[-2]["phase"], "PayloadBody")
        self.assertEqual(spans[-2]["consumer_bank"], "Base")
        self.assertEqual(spans[-2]["token_ids"], [TOK_END_MESSAGE])
        self.assertEqual(spans[-1]["phase"], "TurnComplete")
        self.assertIsNone(spans[-1]["producer_bank"])
        self.assertEqual(spans[-1]["consumer_bank"], "Base")
        self.assertEqual(spans[-1]["token_ids"], [TOK_MODEL_END_SAMPLING])

        post_gen_logits = engine._current_slot().last_logits.clone()
        effective_spans = (
            strip_completed_thinking_spans(spans, "OrientTrunk")
            if (strip_thinking and not gen["thinking_truncated"])
            else spans
        )

        engine.select_kv_slot("fresh_verify")
        engine.reset_session()
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "fresh_verify", "bank": "Base", "token_batches": [prefix_seq], "reset_kv": True},
        )
        coalesced_turn: list[tuple[str, list[int]]] = []
        for sp in effective_spans:
            b = sp["consumer_bank"]
            tids = list(sp["token_ids"])
            if coalesced_turn and coalesced_turn[-1][0] == b:
                coalesced_turn[-1][1].extend(tids)
            else:
                coalesced_turn.append((b, tids))
        for b_name, tids in coalesced_turn:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "fresh_verify", "bank": b_name, "token_batches": [tids]},
            )
        fresh_logits = engine._kv_slots["fresh_verify"].last_logits
        self.assertLess(float((post_gen_logits - fresh_logits).abs().max().item()), 1e-6)

        rep0 = handle_inkling_worker_request(
            engine,
            {
                "op": "replay_from_snapshot",
                "kv_slot": "default",
                "snapshot_id": "snap_t0",
                "prefix_unchanged_tokens": len(prefix_seq),
                "suffix_spans": [],
            },
        )
        self.assertEqual(rep0["seq_len_after"], len(prefix_seq))
        self.assertTrue(torch.equal(engine._kv_slots["default"].last_logits, boundary_logits_t0))

        folded_spans = [
            {
                "bank": "Base",
                "pen": "HarnessPen",
                "token_ids": [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *folded_summary, TOK_END_MESSAGE],
            },
            {
                "bank": "OrientTrunk",
                "pen": "HarnessPen",
                "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT],
            },
        ]
        rep_fold = handle_inkling_worker_request(
            engine,
            {
                "op": "replay_from_snapshot",
                "kv_slot": "default",
                "snapshot_id": "snap_t0",
                "prefix_unchanged_tokens": len(prefix_seq),
                "suffix_spans": folded_spans,
            },
        )
        _assert_cache_ring_and_conv_bounds(self, engine._kv_slots["default"].cache, swa_limit=8)
        expected_len = len(prefix_seq) + sum(len(s["token_ids"]) for s in folded_spans)
        self.assertEqual(rep_fold["seq_len_after"], expected_len)

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "fresh_verify", "bank": "Base", "token_batches": [prefix_seq], "reset_kv": True},
        )
        for sp in folded_spans:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "fresh_verify", "bank": sp["bank"], "token_batches": [sp["token_ids"]]},
            )
        fold_diff = float(
            (engine._kv_slots["default"].last_logits - engine._kv_slots["fresh_verify"].last_logits).abs().max().item()
        )
        self.assertLess(fold_diff, 1e-6)

    def test_oracle_5_json_stdio_subprocess_wire_and_visit48_xray_four_card_pngs(self) -> None:
        """Oracle 5: Drive `--self-test`, live JSON-stdio subprocess wire, and `visit48-xray` 4-card `.png` suite."""
        worker_script = SCRIPTS_DIR / "portia_inkling_stdio_worker.py"
        workbench_script = SCRIPTS_DIR / "portia_mech_interp_workbench.py"
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SCRIPTS_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["OMP_NUM_THREADS"] = "2"

        st_proc = subprocess.run(
            [sys.executable, str(worker_script), "--self-test"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        st_json = json.loads(st_proc.stdout.strip())
        self.assertEqual(st_json["status"], "OK")
        self.assertEqual(st_json["conv3_bleed"], 0.0)
        self.assertLess(st_json["max_split_lse_fp32_diff"], 1e-5)

        _, hf_tok, _ = build_miniature_inkling_components()
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            ckpt_dir = save_miniature_inkling_checkpoint(tmp / "mini_inkling_ckpt")
            cart_path = tmp / "cartridge.json"
            cart_path.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "base_intermediate_size": 32,
                        "widened_slots": 4,
                        "banks": {
                            "OrientTrunk": {
                                "12@1": [
                                    {
                                        "slot_lo": 32,
                                        "slot_hi": 33,
                                        "w_gate": [[0.25] * 64],
                                        "w_up": [[0.25] * 64],
                                        "w_down": [[0.15] for _ in range(64)],
                                    }
                                ]
                            },
                            "ExoPayload:rg": {
                                "17@2": [
                                    {
                                        "slot_lo": 33,
                                        "slot_hi": 34,
                                        "w_gate": [[0.2] * 64],
                                        "w_up": [[0.3] * 64],
                                        "w_down": [[0.12] for _ in range(64)],
                                    }
                                ]
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(worker_script),
                    "--model-path",
                    str(ckpt_dir),
                    "--cartridge-json",
                    str(cart_path),
                    "--device",
                    "cpu",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None

            def rpc(payload: dict[str, object]) -> dict[str, object]:
                assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                proc.stdin.write(json.dumps(payload) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    err_out = proc.stderr.read()
                    self.fail(f"Worker closed stdout unexpectedly; stderr:\n{err_out}")
                resp = json.loads(line)
                self.assertNotIn("error", resp, f"Worker error: {resp}")
                return resp

            try:
                meta = rpc({"op": "runtime_metadata"})
                self.assertEqual(meta["status"], "runtime_metadata")
                self.assertTrue(meta["provenance"]["cartridge_mounted"])
                self.assertEqual(meta["available_banks"], ["ExoPayload:rg", "OrientTrunk"])
                self.assertEqual(rpc({"op": "reset_task_state"})["status"], "prefilled")

                prompt_ids = [
                    TOK_MESSAGE_USER,
                    TOK_CONTENT_TEXT,
                    *hf_tok.encode("find bug", add_special_tokens=False),
                    TOK_END_MESSAGE,
                ]
                pre = rpc({"op": "prefill", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True})
                self.assertEqual(pre["status"], "prefilled")

                gen = rpc(
                    {
                        "op": "generate_span",
                        "role_stance_bank": "Base",
                        "orient_bank": "OrientTrunk",
                        "open_thinking_envelope": True,
                        "max_orient_thinking_tokens": 0,
                        "strip_completed_thinking_from_kv": True,
                        "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 19},
                        "branches": [
                            {
                                "channel": "rg",
                                "plan_gear_shift": None,
                                "payload_bank": "ExoPayload:rg",
                                "payload_grammar": {
                                    "kind": "lark_grammar",
                                    "spec": r'start: "{\"pat\":\"bug\"}"',
                                },
                                "max_payload_tokens": 24,
                            }
                        ],
                        "save_pre_turn_snapshot": "pre0",
                        "save_post_turn_snapshot": "post0",
                        "capture_sites": ["12@1", "17@2"],
                        "capture_residual": True,
                    }
                )
                self.assertEqual(gen["status"], "generated_span")
                self.assertEqual(gen["raw_payload"], '{"pat":"bug"}')
                self.assertIn("12@1", gen["captured_sites"])
                self.assertIn("17@2", gen["captured_sites"])

                pass_sc = tmp / "pass_visit48.safetensors"
                sc_ok = rpc(
                    {
                        "op": "capture_visit48_sidecar",
                        "output_safetensors_path": str(pass_sc),
                        "top_k_coda_logits": 4,
                    }
                )
                self.assertEqual(sc_ok["schema_version"], PORTIA_INKLING_VISIT48_SCHEMA_V1)
                self.assertEqual(sc_ok["coda_lens_mode"], "block4_layers18_23_final_input")

                self.assertEqual(
                    rpc({"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "sib_fail"})["status"],
                    "kv_slot_cloned",
                )
                rep = rpc(
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "sib_fail",
                        "snapshot_id": "pre0",
                        "prefix_unchanged_tokens": len(prompt_ids),
                        "suffix_spans": [
                            {
                                "bank": "Base",
                                "pen": "HarnessPen",
                                "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 66, 67, TOK_END_MESSAGE],
                            }
                        ],
                    }
                )
                self.assertEqual(rep["status"], "replayed_from_snapshot")
                self.assertEqual(rep["seq_len_after"], len(prompt_ids) + 5)

                fail_sc = tmp / "fail_visit48.safetensors"
                sc_fail = rpc(
                    {
                        "op": "capture_visit48_sidecar",
                        "kv_slot": "sib_fail",
                        "output_safetensors_path": str(fail_sc),
                        "top_k_coda_logits": 4,
                    }
                )
                self.assertEqual(sc_fail["status"], "captured_visit48_sidecar")
                self.assertEqual(rpc({"op": "drop_kv_slot", "kv_slot": "sib_fail"})["status"], "kv_slot_dropped")
            finally:
                proc.stdin.close()
                proc.wait(timeout=15)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()

            self.assertEqual(proc.returncode, 0)

            bundle = load_visit48_sidecar(pass_sc)
            self.assertTrue(set(REQUIRED_VISIT48_TENSOR_NAMES).issubset(set(bundle.tensors.keys())))
            self.assertTrue(set(OPTIONAL_VISIT48_TENSOR_NAMES).issubset(set(bundle.tensors.keys())))

            api_out = tmp / "plates_api"
            api_plates = render_inkling_visit48_plates(pass_sc, api_out, sibling_fail_sidecar=fail_sc)
            for p in api_plates.as_list():
                _assert_valid_png(self, p)

            cli_out = tmp / "plates_cli"
            wb_proc = subprocess.run(
                [
                    sys.executable,
                    str(workbench_script),
                    "visit48-xray",
                    "--sidecar",
                    str(pass_sc),
                    "--sibling-fail-sidecar",
                    str(fail_sc),
                    "--out-dir",
                    str(cli_out),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            wb_meta = json.loads(wb_proc.stdout.strip())
            self.assertEqual(wb_meta["num_visit_steps"], 48)
            self.assertEqual(wb_meta["coda_lens_mode"], "block4_layers18_23_final_input")
            self.assertEqual(len(wb_meta["cards"]), 4)
            for card_str in wb_meta["cards"]:
                _assert_valid_png(self, Path(card_str))


if __name__ == "__main__":
    unittest.main()
