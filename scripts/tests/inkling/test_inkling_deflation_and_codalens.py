#!/usr/bin/env python3
"""Station U4 Oracles: Zero-Graph-Break `SidecarMoEWrapper` (`0-D` `pass_scale`), `vocab_patches`,
Zener Diodes, `ShortConv` Precompensation, `Visit-41` `SymmetricQrDeflator`, & Block-4 `Coda-Lens`."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    LiveInkling2LoopEngine,
    SidecarMoEWrapper,
    Visit41DeflationStepper,
    apply_qr_deflation,
    calibrate_conformal_threshold,
    compute_shortconv_cursor_gain,
    fit_conformal_fisher_gate,
    fit_ledoit_wolf,
    fit_symmetric_qr_deflator,
    handle_inkling_worker_request,
    precompensate_w_down_for_shortconv,
    project_vocab_rows_to_inkling_hypersphere,
    qr_deflation_spectral_norm,
    shannon_entropy_weighted_kl,
    softcapped_gate_zener,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from mech_interp.inkling_xray import (  # noqa: E402
    compute_first_unforced_locus_divergence,
    load_visit48_sidecar,
    render_visit48_four_card_suite,
)
from worker_common.checkpoint import unwrap_inkling_text_model  # noqa: E402


class InklingDeflationSidecarAndCodaLensTests(unittest.TestCase):
    def test_sidecar_moe_wrapper_zero_dynamo_recompiles_vocab_patches_zener_and_shortconv_gain(self) -> None:
        """Prove `0-D` `pass_scale` has `Δunique_graphs == 0`, reversible `vocab_patches`, and Zener bounds."""
        import torch._dynamo.utils as dynamo_utils

        # 1. `SoftcappedSwiGLU(4.0, 25.0)` Zener diode bounds `[-0.270, +4.0]`:
        grid = torch.linspace(-250.0, 250.0, steps=4097, dtype=torch.float32)
        z_vals = softcapped_gate_zener(grid, gate_cap=4.0)
        self.assertGreaterEqual(float(z_vals.min().item()), -0.270001)
        self.assertLessEqual(float(z_vals.max().item()), 4.000001)

        # 2. `project_vocab_rows_to_inkling_hypersphere` (`embed -> S^{D-1}(sqrt(D))`, `unembed -> S^{D-1}(1)`):
        raw_in = torch.randn(64, dtype=torch.float32)
        raw_out = torch.randn(64, dtype=torch.float32)
        proj_in, proj_out = project_vocab_rows_to_inkling_hypersphere(raw_in, raw_out, d_model=64)
        assert proj_in is not None and proj_out is not None
        self.assertAlmostEqual(float(proj_in.norm().item()), math.sqrt(64.0), places=4)
        self.assertAlmostEqual(float(proj_out.norm().item()), 1.0, places=5)

        # `(1 + w_conv[:, 3]) / sqrt(5)` `ShortConv` cursor precompensation:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        sconv_mod = tm.layers[12].post_mlp_convolution
        gain = compute_shortconv_cursor_gain(sconv_mod)
        assert gain is not None
        w_cursor = sconv_mod.conv1d.weight.detach().float().reshape(64, 4)[:, 3]
        expected_gain = (1.0 + w_cursor) / math.sqrt(5.0)
        self.assertTrue(torch.allclose(gain, expected_gain, atol=1e-6))
        w_d = torch.ones((64, 2), dtype=torch.float32)
        w_pre = precompensate_w_down_for_shortconv(w_d, sconv_mod)
        self.assertTrue(torch.allclose(w_pre * gain.unsqueeze(-1), w_d, atol=1e-6))

        # 3. `SidecarMoEWrapper` `0-D` `pass_scale_buf[pass_idx]` under `torch.compile`:
        wrapper = SidecarMoEWrapper(
            64,
            4,
            base_mlp=tm.layers[12].mlp,
            post_mlp_conv=sconv_mod,
            device="cpu",
            use_compile=True,
        )
        wg = torch.full((2, 64), 0.35, dtype=torch.float32)
        wu = torch.full((2, 64), 0.35, dtype=torch.float32)
        wd = torch.full((64, 2), 0.20, dtype=torch.float32)
        wrapper.register_bank_slots("ExoRole:coordinator", w_gate=wg, w_up=wu, w_down=wd, pass_scale=[1.0, 1.0, 0.0])
        wrapper.register_bank_slots("OrientTrunk", w_gate=wg, w_up=wu, w_down=wd, pass_scale=[0.0, 0.0, 1.0])

        x = torch.randn(1, 3, 64, dtype=torch.float32)
        wrapper.swap_bank("ExoRole:coordinator")
        out_t0 = wrapper(x, pass_idx=0)
        warm_graphs = int(dynamo_utils.counters["stats"]["unique_graphs"])

        out_t1 = wrapper(x, pass_idx=1)
        out_t2 = wrapper(x, pass_idx=2)
        wrapper.swap_bank("OrientTrunk")
        out_r0 = wrapper(x, pass_idx=0)
        out_r2 = wrapper(x, pass_idx=2)
        wrapper.swap_bank("Base")
        out_base = wrapper(x, pass_idx=0)
        end_graphs = int(dynamo_utils.counters["stats"]["unique_graphs"])

        self.assertEqual(end_graphs - warm_graphs, 0)
        self.assertTrue(torch.allclose(out_t0, out_t1, atol=1e-6))
        self.assertTrue(torch.allclose(out_t2, out_base, atol=1e-6))
        self.assertTrue(torch.allclose(out_r0, out_base, atol=1e-6))
        self.assertGreater(float((out_r2 - out_base).abs().max().item()), 1e-4)

        # 4. Reversible `vocab_patches` mount & bit-exact unmount restore on `LiveInkling2LoopEngine`:
        orig_in_rg = tm.embed_tokens.weight[EXO_CHANNEL_TOKEN_IDS["rg"]].detach().clone()
        orig_out_rg = model.lm_head.weight[EXO_CHANNEL_TOKEN_IDS["rg"]].detach().clone()
        e_patch, u_patch = project_vocab_rows_to_inkling_hypersphere([0.5] * 64, [-0.5] * 64, d_model=64)
        assert e_patch is not None and u_patch is not None
        cart_vocab = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 2,
            "vocab_patches": [
                {
                    "label": "rg",
                    "token_id": EXO_CHANNEL_TOKEN_IDS["rg"],
                    "token_str": "<|content_invoke_tool_rg|>",
                    "embed_row": e_patch.tolist(),
                    "unembed_row": u_patch.tolist(),
                }
            ],
            "banks": {},
        }
        eng_v = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_vocab, use_compile=False
        )
        patched_in_norm = float(tm.embed_tokens.weight[EXO_CHANNEL_TOKEN_IDS["rg"]].float().norm().item())
        patched_out_norm = float(model.lm_head.weight[EXO_CHANNEL_TOKEN_IDS["rg"]].float().norm().item())
        self.assertAlmostEqual(patched_in_norm, math.sqrt(64.0), places=4)
        self.assertAlmostEqual(patched_out_norm, 1.0, places=5)
        eng_v.close()
        self.assertTrue(torch.equal(tm.embed_tokens.weight[EXO_CHANNEL_TOKEN_IDS["rg"]], orig_in_rg))
        self.assertTrue(torch.equal(model.lm_head.weight[EXO_CHANNEL_TOKEN_IDS["rg"]], orig_out_rg))

    def test_visit41_symmetric_qr_deflator_spectral_norm_conformal_fpr_and_rut_breaker(self) -> None:
        """Verify `||I - gamma Q_k Q_k^T||_2 == 1.0`, Vovk conformal FPR, and `cos > 0.98` rut deflation."""
        rng = np.random.default_rng(2026)
        x_bg = torch.tensor(rng.normal(0.0, 1.0, size=(96, 32)), dtype=torch.float64)
        x_test_bg = torch.tensor(rng.normal(0.0, 1.0, size=(240, 32)), dtype=torch.float64)
        rut_dir = torch.zeros((32,), dtype=torch.float64)
        rut_dir[0] = 4.5
        rut_dir[1] = -3.5
        x_pos = torch.tensor(rng.normal(0.0, 0.5, size=(48, 32)), dtype=torch.float64) + rut_dir

        whitener = fit_ledoit_wolf(x_bg)
        self.assertEqual(whitener.sigma_inv.shape, (32, 32))
        q_k = fit_symmetric_qr_deflator(x_pos[:4], whitener.mu_bg, whitener.sigma_inv)
        self.assertEqual(q_k.shape, (32, 4))

        gram_err = float((q_k.T @ q_k - torch.eye(4, dtype=torch.float64)).abs().max().item())
        self.assertLess(gram_err, 1e-10)
        for gamma in (0.5, 1.0, 1.5, 2.0):
            spec_norm = qr_deflation_spectral_norm(32, q_k, gamma=gamma)
            self.assertAlmostEqual(spec_norm, 1.0, places=10)

        # Verify pure un-whitened branch deflation annihilates projection onto `Q_raw` at `gamma = 1.0`:
        q_raw = fit_symmetric_qr_deflator(x_pos[:4], whitener.mu_bg, None)
        sample_h = x_pos[:4].float()
        deflated_h = apply_qr_deflation(sample_h, whitener.mu_bg, q_raw, gamma=1.0)
        residual_on_q = float(((deflated_h.double() - whitener.mu_bg) @ q_raw).abs().max().item())
        self.assertLess(residual_on_q, 1e-5)

        # Verify Vovk conformal Fisher gate empirical FPR on exchangeable background split:
        w, bias, gate_spec = fit_conformal_fisher_gate(x_pos, x_bg, whitener=whitener, alpha=0.05)
        self.assertLessEqual(gate_spec.certified_fpr_bound, 0.050001)
        bg_margins = (x_test_bg @ w) + bias
        emp_fpr = float((bg_margins > 0.0).double().mean().item())
        self.assertLessEqual(emp_fpr, 0.12)
        cal_spec = calibrate_conformal_threshold(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), alpha=0.05)
        self.assertEqual(cal_spec.threshold, 3.0)

        # Verify `shannon_entropy_weighted_kl`:
        l_ref = torch.randn(8, 64, dtype=torch.float32)
        self.assertAlmostEqual(float(shannon_entropy_weighted_kl(l_ref, l_ref).item()), 0.0, places=6)
        self.assertGreater(float(shannon_entropy_weighted_kl(l_ref, l_ref + 0.8).item()), 0.0)

        # Verify `Visit41DeflationStepper` at `visit_step == 41` (`17@2`) breaks `cos > 0.98` ruts + protects outliers:
        stepper = Visit41DeflationStepper(
            mu_bg=torch.zeros(16, dtype=torch.float64),
            q_k=torch.empty((16, 0), dtype=torch.float64),
            gamma=1.0,
            max_tokens=16,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            outlier_coords=(0, 1),
        )
        stepper.arm()
        h_rut = torch.ones((1, 1, 16), dtype=torch.float32)
        h_rut[0, 0, 0] = 20.0
        h_rut[0, 0, 1] = -15.0
        untouched = stepper.step_visit(40, h_rut, active_thinking=True)
        self.assertTrue(torch.equal(untouched, h_rut))
        _ = stepper.step_visit(41, h_rut, active_thinking=True)
        out_t1 = stepper.step_visit(41, h_rut, active_thinking=True)
        self.assertEqual(stepper.rut_events, 1)
        self.assertEqual(float(out_t1[0, 0, 0].item()), 20.0)
        self.assertEqual(float(out_t1[0, 0, 1].item()), -15.0)
        self.assertLess(float(out_t1[0, 0, 2:].norm().item()), 1e-4)

    def test_goodfire_block4_codalens_exact_v47_parity_and_first_unforced_locus_xray(self) -> None:
        """Prove `v47` Block-4 `Coda-Lens` == model logits (`< 1e-5`) and `FirstUnforcedLocus` (`B_choice`)."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 2,
            "banks": {
                "ExoPayload:rg": {
                    "12@1": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "pass_scale": [0.0, 1.0, 0.0],
                            "w_gate": [[0.4] * 64],
                            "w_up": [[0.4] * 64],
                            "w_down": [[0.25] for _ in range(64)],
                        }
                    ]
                }
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart, use_compile=False
        )

        lark_choice = r'start: "{\"pat\":\"" ("alpha" | "omega") "\"}"'
        pass_payload = engine.plain_codec.encode_plain('{"pat":"alpha"}')
        fail_payload = engine.plain_codec.encode_plain('{"pat":"omega"}')
        user_prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *engine.plain_codec.encode_plain("find"), TOK_END_MESSAGE]

        pass_spans = [
            {"bank": "Base", "phase": "TurnOpenPrefill", "pen": "HarnessPen", "token_ids": user_prompt},
            {
                "bank": "Base",
                "phase": "ModeLabel",
                "pen": "RouterPen",
                "token_ids": [TOK_MESSAGE_MODEL, EXO_CHANNEL_TOKEN_IDS["rg"]],
            },
            {"bank": "ExoPayload:rg", "phase": "PayloadBody", "pen": "PayloadPen", "token_ids": pass_payload},
            {"bank": "Base", "phase": "TurnComplete", "pen": "HarnessPen", "token_ids": [TOK_END_MESSAGE]},
        ]
        fail_spans = [
            pass_spans[0],
            pass_spans[1],
            {"bank": "ExoPayload:rg", "phase": "PayloadBody", "pen": "PayloadPen", "token_ids": fail_payload},
            pass_spans[3],
        ]

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            pass_sc = tmp / "pass_codalens.safetensors"
            fail_sc = tmp / "fail_codalens.safetensors"

            engine.reset_session()
            r_pass = handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "output_safetensors_path": str(pass_sc),
                    "spans": pass_spans,
                    "top_k_coda_logits": 8,
                    "payload_grammar": {"kind": "lark_grammar", "spec": lark_choice},
                },
            )
            handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "output_safetensors_path": str(fail_sc),
                    "spans": fail_spans,
                    "top_k_coda_logits": 8,
                    "payload_grammar": {"kind": "lark_grammar", "spec": lark_choice},
                },
            )
            self.assertEqual(r_pass["coda_lens_mode"], "block4_layers18_23_final_input")

            b_pass = load_visit48_sidecar(pass_sc)
            b_fail = load_visit48_sidecar(fail_sc)

            base_only_sc = tmp / "base_codalens.safetensors"
            all_base_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 65, 66, 67, TOK_END_MESSAGE]
            handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "output_safetensors_path": str(base_only_sc),
                    "spans": [{"bank": "Base", "token_ids": all_base_ids}],
                    "top_k_coda_logits": 8,
                },
            )
            b_base = load_visit48_sidecar(base_only_sc)
            with torch.no_grad():
                ref_logits = model(input_ids=torch.tensor([all_base_ids], dtype=torch.long)).logits[
                    0, :, :200_058
                ].float()
                ref_top_vals, ref_top_ids = torch.topk(ref_logits, k=8, dim=-1)
            v47_diff = float((b_base.tensors["coda_top_logits"][-1] - ref_top_vals).abs().max().item())
            self.assertLess(v47_diff, 1e-5)
            self.assertTrue(torch.equal(b_base.tensors["coda_top_ids"][-1].long(), ref_top_ids))

            loop3 = b_pass.tensors["msg_gate_loop3"]
            self.assertEqual(float(loop3[0].abs().max().item()), 0.0)
            self.assertGreater(float(loop3[1].abs().max().item()), 0.0)
            self.assertGreater(float(loop3[2].abs().max().item()), 0.0)
            beta23 = b_pass.tensors["msg_beta23"]
            loop_beta_sum = beta23[18:42].sum(dim=-1)
            self.assertTrue(torch.allclose(loop_beta_sum, torch.ones_like(loop_beta_sum), atol=1e-5))

            div = compute_first_unforced_locus_divergence(b_pass, sibling_fail_bundle=b_fail)
            payload_offset = len(user_prompt) + 2
            expected_locus = payload_offset + len(engine.plain_codec.encode_plain('{"pat":"'))
            self.assertEqual(div["divergence_locus"], expected_locus)
            self.assertEqual(b_pass.token_pieces[expected_locus], "a")
            self.assertEqual(b_fail.token_pieces[expected_locus], "o")

            plates = render_visit48_four_card_suite(b_pass, tmp / "xray_cards", sibling_fail_bundle=b_fail)
            for card_p in plates.as_list():
                self.assertTrue(card_p.is_file())
                self.assertGreater(card_p.stat().st_size, 8192)


if __name__ == "__main__":
    unittest.main()
