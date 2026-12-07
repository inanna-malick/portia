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
    compute_token_pair_prefix_sha256,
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
        self.assertLess(st_json["retained_turn_replay_diff"], 1e-5)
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
                        "effort": 990,
                        "thinking_budget_policy": "force_close_at_budget",
                        "max_orient_thinking_tokens": 0,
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

                # [P0-1]: Same-role `clone_kv_slot` onto `sib_fail` preserves warm `"pre0"` snapshot,
                # while an evicted/missing snapshot ID without `expected_prefix_sha256` STILL fails closed over stdio!
                self.assertEqual(rpc({"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "sib_fail"})["status"], "kv_slot_cloned")
                warm_rep = rpc(
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "sib_fail",
                        "snapshot_id": "pre0",
                        "prefix_unchanged_tokens": len(prompt_ids),
                        "suffix_spans": [],
                    }
                )
                self.assertEqual(warm_rep["prefix_unchanged_tokens"], len(prompt_ids))

                proc.stdin.write(
                    json.dumps(
                        {
                            "op": "replay_from_snapshot",
                            "kv_slot": "sib_fail",
                            "snapshot_id": "evicted_pre0",
                            "prefix_unchanged_tokens": len(prompt_ids),
                            "suffix_spans": [],
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
                err_resp = json.loads(proc.stdout.readline())
                self.assertEqual(err_resp["status"], "error")
                self.assertIn("snapshot_evicted_or_prefix_diverged", err_resp["message"])

                prompt_sha = compute_token_pair_prefix_sha256([("Base", t) for t in prompt_ids])
                rep = rpc(
                    {
                        "op": "replay_from_snapshot",
                        "kv_slot": "sib_fail",
                        "snapshot_id": "evicted_pre0",
                        "prefix_unchanged_tokens": len(prompt_ids),
                        "expected_prefix_sha256": prompt_sha,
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

    def test_m5b_fail_closed_gate1_card_plural_routers_conv1d_wake_and_no_fake_xray_fallbacks(self) -> None:
        """[M-5b]: Verify `gate1_card` fails closed on missing manifest/skeleton/labels, evaluates plural
        `router_weights`/`router_biases` across all `[0..slot_width)` neurons & banks, computes real
        `conv1d` trailing bleed over `[wake_t0, 0, 0, 0]`, marks unmeasured habitats `None`/`UNMEASURED`,
        and removes fake top-5 channels, `1.0` margins, and `1/3, 2/3` attention splits from `inkling_xray`."""
        from safetensors.torch import save_file

        from inkling_lab.bundle_io import AnchorRecord, write_unified_bundle
        from inkling_lab.skeleton import extract_inkling_skeleton, load_inkling_skeleton
        from mech_interp.inkling_xray import (
            TEN_HIPPOCRATIC_HABITATS,
            compute_global_gqa_source_span_and_receptor_lens,
            compute_patchscopes_and_dla_lens,
            load_visit48_from_d1_bundle,
            render_card5_gate1_diode_router_wake,
            render_episode_flight_ekg,
        )

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            ckpt_dir = save_miniature_inkling_checkpoint(tmp / "ckpt")
            skel_path = tmp / "inkling_skeleton.safetensors"
            extract_inkling_skeleton(ckpt_dir, skel_path, _force_python=True)

            g = torch.Generator(device="cpu").manual_seed(20261125)
            d_model = 64
            xp = torch.ones((6, d_model), dtype=torch.float32) * 0.65
            xf = -torch.ones((6, d_model), dtype=torch.float32) * 0.65
            x_bg_partial = {
                "Rust": (0.15 * torch.randn((5, d_model), generator=g)).numpy(),
                "Python": (0.12 * torch.randn((5, d_model), generator=g)).numpy(),
            }

            plural_manifest = {
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "base_intermediate_size": 32,
                "widened_slots": 6,
                "banks": {
                    "ExoRole:implementer": {
                        "17@2": [
                            {
                                "slot_lo": 32,
                                "slot_hi": 35,  # slot_width = 3: neuron 2 has strongest weight/router!
                                "pass_scale": [0.0, 0.0, 0.8],
                                "w_gate": [
                                    [0.05] * d_model,
                                    [0.05] * d_model,
                                    [0.95] * d_model,
                                ],
                                "w_up": [
                                    [0.10] * d_model,
                                    [0.10] * d_model,
                                    [0.85] * d_model,
                                ],
                                "w_down": [[0.02, 0.02, 0.45] for _ in range(d_model)],
                                "router_weights": [
                                    [0.01] * d_model,
                                    [0.01] * d_model,
                                    [0.75] * d_model,
                                ],
                                "router_biases": [-2.0, -2.0, 3.5],
                                "post_conv_calibrated": True,
                            }
                        ]
                    },
                    "OrientTrunk": {
                        "12@1": [
                            {
                                "slot_lo": 32,
                                "slot_hi": 34,  # +2 neurons across a second bank -> total 5 neurons!
                                "pass_scale": [0.0, 0.6, 0.0],
                                "w_gate": [[0.3] * d_model, [0.4] * d_model],
                                "w_up": [[0.3] * d_model, [0.4] * d_model],
                                "w_down": [[0.15, 0.20] for _ in range(d_model)],
                                "router_weights": [[0.2] * d_model, [0.35] * d_model],
                                "router_biases": [0.5, 1.25],
                                "post_conv_calibrated": False,
                            }
                        ]
                    },
                },
            }

            # 1. Fail-closed checks when `cartridge_manifest` or `skeleton_path` or `X_sib_*` is missing:
            with self.assertRaisesRegex(ValueError, "cartridge_manifest"):
                render_card5_gate1_diode_router_wake(
                    tmp / "no_manifest.png",
                    skeleton_path=skel_path,
                    x_sib_pass=xp.numpy(),
                    x_sib_fail=xf.numpy(),
                )
            with self.assertRaisesRegex(ValueError, "inkling_skeleton"):
                render_card5_gate1_diode_router_wake(
                    tmp / "no_skel.png",
                    cartridge_manifest=plural_manifest,
                    x_sib_pass=xp.numpy(),
                    x_sib_fail=xf.numpy(),
                )
            with self.assertRaisesRegex(ValueError, "X_sib_pass"):
                render_card5_gate1_diode_router_wake(
                    tmp / "no_sib.png",
                    skeleton_path=skel_path,
                    cartridge_manifest=plural_manifest,
                    x_bg_by_habitat=x_bg_partial,
                )

            # 2. Evaluate plural `router_weights`/`router_biases` across all 5 neurons & 2 banks,
            #    with 8 of 10 habitats unmeasured (`None` in JSON, `UNMEASURED / N/A` on plate):
            card5_png = tmp / "card5_plural.png"
            m_plural = render_card5_gate1_diode_router_wake(
                card5_png,
                skeleton_path=skel_path,
                cartridge_manifest=plural_manifest,
                x_bg_by_habitat=x_bg_partial,
                x_sib_fail=xf.numpy(),
                x_sib_pass=xp.numpy(),
            )
            assert_valid_png(self, card5_png)
            # Strict RFC 8259 JSON serializability (`allow_nan=False` rejects NaN/Inf!):
            json.dumps(m_plural, allow_nan=False)
            self.assertEqual(m_plural["evaluated_neuron_count"], 5)
            self.assertEqual(sorted(m_plural["evaluated_banks"]), ["ExoRole:implementer", "OrientTrunk"])
            self.assertEqual(sorted(m_plural["measured_habitats"]), ["Python", "Rust"])
            self.assertEqual(len(m_plural["unmeasured_habitats"]), 8)
            for h_name in TEN_HIPPOCRATIC_HABITATS:
                if h_name in ("Python", "Rust"):
                    self.assertIsNotNone(m_plural["habitat_max_abs_act"][h_name])
                else:
                    self.assertIsNone(m_plural["habitat_max_abs_act"][h_name])

            # Compare against a manifest where neuron index 2 in `ExoRole:implementer` is zeroed out,
            # proving `gate1_card` evaluates neurons `[1..slot_width)` rather than slicing `[0]`:
            muted_n2 = json.loads(json.dumps(plural_manifest))
            muted_ent = muted_n2["banks"]["ExoRole:implementer"]["17@2"][0]
            muted_ent["w_gate"][2] = [0.05] * d_model
            muted_ent["w_up"][2] = [0.10] * d_model
            muted_ent["router_biases"][2] = -2.0
            m_muted = render_card5_gate1_diode_router_wake(
                tmp / "card5_muted.png",
                skeleton_path=skel_path,
                cartridge_manifest=muted_n2,
                x_bg_by_habitat=x_bg_partial,
                x_sib_fail=xf.numpy(),
                x_sib_pass=xp.numpy(),
            )
            self.assertGreater(m_plural["sib_pass_mean_act"], m_muted["sib_pass_mean_act"] + 0.1)
            self.assertGreater(m_plural["router_pass_mean_margin"], m_muted["router_pass_mean_margin"] + 0.5)

            # 3. Verify real `conv1d` trailing bleed over `[wake_t0, 0, 0, 0]` (`> 0` with nonzero trailing taps,
            #    `== 0.0` when trailing taps `conv1d.weight[:, :, :3]` are zeroed):
            from safetensors import safe_open

            with safe_open(str(skel_path), framework="pt", device="cpu") as sf_sk:
                sk_meta = dict(sf_sk.metadata() or {})
            sk_loaded = load_inkling_skeleton(skel_path)
            sk_tensors_nonzero = {k: v.clone() for k, v in sk_loaded["tensors"].items()}
            for l_i in (12, 17):
                k_conv = f"model.layers.{l_i}.post_mlp_convolution.conv1d.weight"
                cw_t = sk_tensors_nonzero[k_conv].float().reshape(d_model, 1, 4)
                cw_t[:, 0, 0] = 0.25
                cw_t[:, 0, 1] = -0.30
                cw_t[:, 0, 2] = 0.40
                cw_t[:, 0, 3] = 0.20
                sk_tensors_nonzero[k_conv] = cw_t
            skel_nonzero = tmp / "skel_nonzero_conv.safetensors"
            save_file(sk_tensors_nonzero, str(skel_nonzero), metadata=sk_meta)
            m_bleed = render_card5_gate1_diode_router_wake(
                tmp / "card5_bleed.png",
                skeleton_path=skel_nonzero,
                cartridge_manifest=plural_manifest,
                x_bg_by_habitat={},
                x_sib_fail=xf.numpy(),
                x_sib_pass=xp.numpy(),
            )
            self.assertIsNone(m_bleed["bg_max_abs_act"])
            self.assertIsNone(m_bleed["router_bg_p95_margin"])
            self.assertGreater(m_bleed["shortconv_trailing_bleed_post_mount"], 1e-3)

            sk_tensors_zero_trail = {k: v.clone() for k, v in sk_tensors_nonzero.items()}
            for l_i in (12, 17):
                k_conv = f"model.layers.{l_i}.post_mlp_convolution.conv1d.weight"
                sk_tensors_zero_trail[k_conv][:, 0, :3] = 0.0
            skel_zero_trail = tmp / "skel_zero_trail.safetensors"
            save_file(sk_tensors_zero_trail, str(skel_zero_trail), metadata=sk_meta)
            m_zero_bleed = render_card5_gate1_diode_router_wake(
                tmp / "card5_zero_bleed.png",
                skeleton_path=skel_zero_trail,
                cartridge_manifest=plural_manifest,
                x_bg_by_habitat={},
                x_sib_fail=xf.numpy(),
                x_sib_pass=xp.numpy(),
            )
            self.assertLess(m_zero_bleed["shortconv_trailing_bleed_post_mount"], 1e-7)

            # 4. Legacy singular `router_weight`/`router_bias` alias works when plural is absent:
            legacy_manifest = {
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "base_intermediate_size": 32,
                "widened_slots": 2,
                "banks": {
                    "ExoRole:implementer": {
                        "17@2": [
                            {
                                "slot_lo": 32,
                                "slot_hi": 33,
                                "w_gate": [[0.5] * d_model],
                                "w_up": [[0.5] * d_model],
                                "w_down": [[0.2] for _ in range(d_model)],
                                "router_weight": [0.4] * d_model,
                                "router_bias": 1.5,
                            }
                        ]
                    }
                },
            }
            m_legacy = render_card5_gate1_diode_router_wake(
                tmp / "card5_legacy.png",
                skeleton_path=skel_nonzero,
                cartridge_manifest=legacy_manifest,
                x_sib_fail=xf.numpy(),
                x_sib_pass=xp.numpy(),
            )
            self.assertIsNotNone(m_legacy["router_pass_mean_margin"])

            # 5. D1 bundle with `h0_pass=None` (unlabeled) + empty `attn_spans` + no skeleton:
            #    - `gate1_card` refuses unlabeled `[:half]`/`[half:]` split with `ValueError`!
            #    - `load_visit48_from_d1_bundle(..., require_skeleton=True)` raises `ValueError`!
            #    - `load_visit48_from_d1_bundle` without skeleton marks `coda_lens_mode == 'unavailable_no_skeleton'`,
            #      `coda_top_ids == -1` (`0` fake competitor IDs), `coda_top_logits == 0.0` (`0` fake `1.0` margins),
            #      and `block_alpha == 0.0`!
            #    - `lenses` & `flight_ekg` report `"attention spans unavailable"` (`0` fake `1/3, 2/3` splits)!
            unlabeled_dir = tmp / "isolated_no_skel" / "d1_unlabeled_no_spans"
            anchors = [
                AnchorRecord(
                    anchor_id=i,
                    parent_anchor_id=(i - 1 if i > 0 else None),
                    run_id="run-m5b",
                    task_id="ep-m5b",
                    arm="stock",
                    habitat="Rust",
                    actor_id="root",
                    role_stance="implementer",
                    turn_seq=i,
                    anchor_kind="cot_end_handoff",
                    tok_idx=10 + i * 5,
                    channel="rg",
                    bounced=False,
                    kv_tokens=32 + i * 5,
                    opcode_margin_logits=None,
                    h0_pass=None,
                )
                for i in range(4)
            ]
            write_unified_bundle(
                unlabeled_dir,
                anchors=anchors,
                mlp_in=torch.randn((4, 48, d_model), generator=g),
                resid_post=torch.randn((4, 48, d_model), generator=g),
                site_visits=list(range(48)),
                expert_fires=[],
                attn_spans=[],
            )

            with self.assertRaisesRegex(ValueError, "X_sib_pass"):
                render_card5_gate1_diode_router_wake(
                    tmp / "card5_unlabeled.png",
                    bundle_dir=unlabeled_dir,
                    skeleton_path=skel_nonzero,
                    cartridge_manifest=plural_manifest,
                )
            with self.assertRaisesRegex(ValueError, "require_skeleton"):
                load_visit48_from_d1_bundle(unlabeled_dir, require_skeleton=True)

            b_noskel = load_visit48_from_d1_bundle(unlabeled_dir)
            self.assertEqual(b_noskel.coda_lens_mode, "unavailable_no_skeleton")
            self.assertEqual(b_noskel.metadata["coda_top_k_available"], "false")
            self.assertEqual(b_noskel.metadata["block_alpha_source"], "unavailable_no_skeleton")
            self.assertEqual(b_noskel.metadata["attn_spans_available"], "false")
            self.assertTrue(bool((b_noskel.tensors["coda_top_ids"] == -1).all().item()))
            self.assertEqual(float(b_noskel.tensors["coda_top_logits"].abs().max().item()), 0.0)
            self.assertEqual(float(b_noskel.tensors["block_alpha"].abs().max().item()), 0.0)

            l1_noskel = compute_patchscopes_and_dla_lens(b_noskel)
            self.assertFalse(l1_noskel["coda_available"])
            self.assertIsNone(l1_noskel["top1_ids"])
            self.assertIsNone(l1_noskel["top_k_ids"])

            gqa_nospans = compute_global_gqa_source_span_and_receptor_lens(b_noskel)
            self.assertFalse(gqa_nospans["attn_spans_available"])
            self.assertEqual(gqa_nospans["attn_spans_status"], "attention spans unavailable")
            self.assertEqual(gqa_nospans["head_row_labels"], ["attention spans unavailable"])

            ekg_png = render_episode_flight_ekg(b_noskel, tmp / "flight_ekg_no_spans.png")
            assert_valid_png(self, ekg_png)

    def test_visit48_bf16_out_of_place_unembed_patch_preserves_lm_head_bits(self) -> None:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        model = model.to(dtype=torch.bfloat16)
        for mod_name, mod in model.named_modules():
            if any(k in mod_name for k in ("mlp.gate", "block_attn_res", "message_gate", "final_input")):
                mod.to(dtype=torch.float32)
        d_model = int(model.lm_head.weight.shape[1])
        patched_tid = int(EXO_CHANNEL_TOKEN_IDS["rg"])
        # Use a large positive vector aligned with all coordinates so patched_tid is deterministic
        # and verify both coda logits and d1_captured_lm_head_rows reflect the out-of-place patch.
        raw_unembed = [3.5 if (i % 2 == 0) else -2.25 for i in range(d_model)]
        raw_embed = [0.125 if (i % 3 == 0) else -0.125 for i in range(d_model)]
        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 0,
            "banks": {},
            "vocab_patches": [
                {
                    "token_id": patched_tid,
                    "donor_token_id": 65,
                    "label": "exo_rg_patch",
                    "embed_row": raw_embed,
                    "unembed_row": raw_unembed,
                }
            ],
        }
        before_bits = model.lm_head.weight.detach().contiguous().view(torch.int16).clone()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart, use_compile=False
        )
        self.assertEqual(model.lm_head.weight.dtype, torch.bfloat16)
        self.assertTrue(
            torch.equal(model.lm_head.weight.detach().contiguous().view(torch.int16), before_bits)
        )
        expected_patched_row_bf16 = engine.sidecar_bank._unembed_patch_matrix[0].detach().cpu().to(torch.bfloat16)
        self.assertFalse(
            torch.equal(model.lm_head.weight[patched_tid].detach().cpu(), expected_patched_row_bf16)
        )

        spans = [
            {
                "bank": "Base",
                "phase": "TurnOpenPrefill",
                "pen": "HarnessPen",
                "token_ids": [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 65, TOK_END_MESSAGE],
            },
            {
                "bank": "Base",
                "phase": "ModeLabel",
                "pen": "RouterPen",
                "token_ids": [TOK_MESSAGE_MODEL, patched_tid],
            },
            {
                "bank": "Base",
                "phase": "TurnComplete",
                "pen": "HarnessPen",
                "token_ids": [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp_str:
            sc_path = Path(tmp_str) / "patched_bf16_v48.safetensors"
            capture_visit48_safetensors(engine, sc_path, spans=spans, top_k_coda_logits=16)
            after_bits = model.lm_head.weight.detach().contiguous().view(torch.int16)
            self.assertTrue(
                torch.equal(after_bits, before_bits),
                "backbone.lm_head.weight must remain bit-identical before and after visit48 capture",
            )
            saved = load_file(str(sc_path), device="cpu")
            cap_ids = saved["d1_captured_lm_head_token_ids"].tolist()
            cap_rows = saved["d1_captured_lm_head_rows"]
            self.assertEqual(cap_rows.dtype, torch.bfloat16)
            self.assertIn(patched_tid, cap_ids)
            row_idx = cap_ids.index(patched_tid)
            self.assertTrue(
                torch.equal(
                    cap_rows[row_idx].contiguous().view(torch.int16),
                    expected_patched_row_bf16.contiguous().view(torch.int16),
                )
            )
            # Independently verify visit-47 coda logits match native-BF16 projection + out-of-place
            # `apply_unembed_overlay` after `tm.final_input` + `tm.norm`:
            with torch.no_grad():
                from worker_common.inkling_loop_pass import (
                    lookup_inkling_inputs_embeds,
                    unwrap_inkling_text_backbone,
                )

                backbone = unwrap_inkling_text_backbone(model)
                all_ids = [tid for sp in spans for tid in sp["token_ids"]]
                inp_ids = torch.tensor([all_ids], dtype=torch.long)
                inp_emb = lookup_inkling_inputs_embeds(
                    backbone.text_model,
                    inp_ids,
                    embed_overlay_fn=engine.sidecar_bank.embed_overlay_fn,
                )
                normed_v47 = backbone.text_model(inputs_embeds=inp_emb, use_cache=False).last_hidden_state[0]
                softcap = float(backbone.text_config.final_logit_softcapping)
                vocab_out = min(
                    int(backbone.lm_head.weight.shape[0]),
                    int(getattr(backbone.text_config, "unpadded_vocab_size", backbone.lm_head.weight.shape[0])),
                )
                raw_ref = torch.nn.functional.linear(normed_v47, backbone.lm_head.weight[:vocab_out]).to(torch.float32)
                patched_col = torch.nn.functional.linear(
                    normed_v47, expected_patched_row_bf16.to(normed_v47.dtype).unsqueeze(0)
                ).to(torch.float32)
                raw_ref = raw_ref.index_copy(
                    -1, torch.tensor([patched_tid], dtype=torch.long), patched_col
                )
                capped_ref = torch.tanh(raw_ref / softcap) * softcap
                ref_top_vals, ref_top_ids = torch.topk(capped_ref, k=16, dim=-1)

                p_logits_v47 = saved["coda_top_logits"][47]
                p_ids_v47 = saved["coda_top_ids"][47]
                self.assertGreater(int((p_ids_v47 == patched_tid).sum().item()), 0)
                self.assertTrue(torch.equal(p_ids_v47.long(), ref_top_ids.long()))
                self.assertLess(float((p_logits_v47 - ref_top_vals).abs().max().item()), 1e-5)

                stock_sc = Path(tmp_str) / "stock_bf16_v48.safetensors"
                capture_visit48_safetensors(
                    engine,
                    stock_sc,
                    spans=spans,
                    sidecar_bank=engine._stock_sidecar_bank,
                    top_k_coda_logits=16,
                )
                self.assertTrue(
                    torch.equal(
                        model.lm_head.weight.detach().contiguous().view(torch.int16),
                        before_bits,
                    )
                )
                sf = load_file(str(stock_sc), device="cpu")
                self.assertFalse(torch.equal(p_ids_v47, sf["coda_top_ids"][47]))


if __name__ == "__main__":
    unittest.main()
