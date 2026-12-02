#!/usr/bin/env python3
"""`Visit-41` QR deflation, `.safetensors` LRU, `d=2304` carrier masking & period-`2..4` rut breaking,
`SharedPrefixRadixBranchCache` Split-LSE, `generate_deflated_siblings` (including Delta #1 non-fatal
per-sibling `payload_truncated`, Beat-3 `arm_visit41_deflator`, & `pre_plan_channel`), and unified CUDA
`sync_debug_mode('error')` zero-stall verification."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
from unittest import mock
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    INKLING_CARRIER_OUTLIER_COORDS,
    LiveInkling2LoopEngine,
    apply_qr_deflation,
    calibrate_conformal_threshold,
    clear_deflation_safetensors_cache,
    deflation_safetensors_cache_keys,
    evaluate_multilag_whitened_rut,
    fit_conformal_fisher_gate,
    fit_ledoit_wolf,
    fit_symmetric_qr_deflator,
    handle_inkling_worker_request,
    load_deflation_safetensors_cached,
    patch_inkling_experts_sync_free,
    qr_deflation_spectral_norm,
    save_deflation_safetensors,
    shannon_entropy_weighted_kl,
    whiten_visit41_vector,
)
from inkling_worker.batching import (  # noqa: E402
    DEFAULT_DEFLATOR_STEM_TOKENS,
    BatchStepCursor,
    GpuVisit41DeflationStepper,
    SharedPrefixRadixBranchCache,
    clear_turn_anchor_states_cache,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from tests.inkling.fixtures import (  # noqa: E402
    build_bf16_mini_model,
    fresh_mini_engine,
    verify_option_c_pen_schedule,
)
from worker_common.inkling_loop_pass import run_48_visit_pass  # noqa: E402


class InklingDeflationAndRadixSiblingsTests(unittest.TestCase):
    def tearDown(self) -> None:
        clear_deflation_safetensors_cache()
        clear_turn_anchor_states_cache(flush_dirty=False)

    def test_qr_deflator_conformal_gate_carrier_whitening_safetensors_lru_and_rut_breaker(self) -> None:
        rng = np.random.default_rng(2026)
        x_bg = torch.tensor(rng.normal(0.0, 1.0, size=(96, 32)), dtype=torch.float64)
        x_test_bg = torch.tensor(rng.normal(0.0, 1.0, size=(240, 32)), dtype=torch.float64)
        rut_dir = torch.zeros((32,), dtype=torch.float64)
        rut_dir[0], rut_dir[1] = 4.5, -3.5
        x_pos = torch.tensor(rng.normal(0.0, 0.5, size=(48, 32)), dtype=torch.float64) + rut_dir

        whitener = fit_ledoit_wolf(x_bg)
        q_k = fit_symmetric_qr_deflator(x_pos[:4], whitener.mu_bg, whitener.sigma_inv)
        self.assertLess(float((q_k.T @ q_k - torch.eye(4, dtype=torch.float64)).abs().max().item()), 1e-10)
        for gamma in (0.5, 1.0, 1.5, 2.0):
            self.assertAlmostEqual(qr_deflation_spectral_norm(32, q_k, gamma=gamma), 1.0, places=10)

        q_raw = fit_symmetric_qr_deflator(x_pos[:4], whitener.mu_bg, None)
        deflated_h = apply_qr_deflation(x_pos[:4].float(), whitener.mu_bg, q_raw, gamma=1.0)
        self.assertLess(float(((deflated_h.double() - whitener.mu_bg) @ q_raw).abs().max().item()), 1e-5)

        w, bias, gate_spec = fit_conformal_fisher_gate(x_pos, x_bg, whitener=whitener, alpha=0.05)
        self.assertLessEqual(gate_spec.certified_fpr_bound, 0.050001)
        self.assertLessEqual(float(((x_test_bg @ w) + bias > 0.0).double().mean().item()), 0.12)
        self.assertEqual(calibrate_conformal_threshold(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), alpha=0.05).threshold, 3.0)

        l_ref = torch.randn(6, 64, dtype=torch.float32)
        self.assertAlmostEqual(float(shannon_entropy_weighted_kl(l_ref, l_ref).item()), 0.0, places=6)
        self.assertGreater(float(shannon_entropy_weighted_kl(l_ref, l_ref + 0.8).item()), 0.0)

        # `[k, D]` orientation guard + `d=2304` carrier outliers + `6.0 * bulk_rms` Rust parity:
        g = torch.Generator(device="cpu").manual_seed(77)
        q_64 = fit_symmetric_qr_deflator(torch.randn((3, 64), generator=g, dtype=torch.float64), torch.zeros(64, dtype=torch.float64))
        with tempfile.TemporaryDirectory() as tmp_str:
            st_p = Path(tmp_str) / "basis.safetensors"
            with self.assertRaisesRegex(ValueError, "q_k.T"):
                save_deflation_safetensors(st_p, q_64, d_model=64)
            sha16 = save_deflation_safetensors(st_p, q_64.T, d_model=64)
            self.assertTrue(torch.allclose(load_deflation_safetensors_cached(st_p, spec_sha16=sha16, d_model=64).basis, q_64.T, atol=1e-6))

        v_2304 = torch.randn((2304,), generator=g, dtype=torch.float64)
        for c in INKLING_CARRIER_OUTLIER_COORDS:
            v_2304[c] = 500.0
        v_2304[100] = 32.4
        ref = v_2304.clone()
        for c in INKLING_CARRIER_OUTLIER_COORDS:
            ref[c] = 0.0
        sq_sorted = sorted(float(x * x) for x in ref.tolist())
        trimmed_n = max(1, 2304 - max(1, 2304 // 32))
        cap = 6.0 * math.sqrt(sum(sq_sorted[:trimmed_n]) / float(trimmed_n))
        ref = torch.clamp(ref, min=-cap, max=cap)
        ref = ref / torch.linalg.vector_norm(ref)
        got = whiten_visit41_vector(v_2304)
        assert got is not None
        self.assertLess(float((got - ref).abs().max().item()), 1e-12)

        # Period-2 and period-4 lag rut detection at D=2304:
        stepper = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((2304,), dtype=torch.float64),
            q_k=torch.empty((2304, 0), dtype=torch.float64),
            gamma=1.0,
            max_tokens=16,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            max_rut_lag=4,
            device="cpu",
        )
        stepper.arm()

        def _vec2304(idx: int) -> torch.Tensor:
            t = torch.zeros((1, 1, 2304), dtype=torch.float32)
            for c in INKLING_CARRIER_OUTLIER_COORDS:
                t[0, 0, c] = -250.0
            t[0, 0, idx] = 5.0
            return t

        s0, s1, s2, s3 = _vec2304(20), _vec2304(21), _vec2304(22), _vec2304(23)
        _ = stepper.step_visit(41, s0)
        _ = stepper.step_visit(41, s1)
        out_p2 = stepper.step_visit(41, s0)
        self.assertEqual(stepper.rut_events, 1)
        self.assertLess(abs(float(out_p2[0, 0, 20].item())), 1e-4)
        cos4, lag4, _ = evaluate_multilag_whitened_rut(
            whiten_visit41_vector(s0),  # type: ignore[arg-type]
            [x for x in (whiten_visit41_vector(s0), whiten_visit41_vector(s1), whiten_visit41_vector(s2), whiten_visit41_vector(s3)) if x is not None],
            max_rut_lag=4,
            rut_cosine_threshold=0.98,
        )
        self.assertEqual(lag4, 4)
        self.assertAlmostEqual(float(cos4 or 0.0), 1.0, places=6)

        # `.safetensors` `spec_sha16` LRU cache hit after unlink + Crack-1 `stem_tokens=32` budget + multi-turn rut:
        _, _, engine = fresh_mini_engine()
        self.assertEqual(DEFAULT_DEFLATOR_STEM_TOKENS, 32)
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        rg_lark = r'start: "{\"pat\":\"fn\"}"'
        with tempfile.TemporaryDirectory() as tmp_str:
            st_basis = Path(tmp_str) / "deflate.safetensors"
            basis_rows = torch.randn((2, 64), generator=g, dtype=torch.float32)
            save_file({"basis": basis_rows, "mu_bg": torch.zeros((64,), dtype=torch.float32)}, str(st_basis))
            handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "lru_a", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True})
            out_a = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "lru_a",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 38,
                    "sampling": {"temperature": 0.0, "seed": 7},
                    "visit41_deflator": {"gamma": 1.0, "safetensors_path": str(st_basis), "spec_sha16": "cafebabe12345678", "rut_cosine_threshold": None},
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 16}],
                },
            )
            self.assertIn("cafebabe12345678", deflation_safetensors_cache_keys())
            self.assertEqual(int(engine.last_visit41_telemetry["steps_applied"]), 32)
            st_basis.unlink()
            handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "lru_b", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True})
            out_b = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "lru_b",
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 38,
                    "sampling": {"temperature": 0.0, "seed": 7},
                    "visit41_deflator": {"gamma": 1.0, "safetensors_path": str(st_basis), "spec_sha16": "cafebabe12345678", "rut_cosine_threshold": None},
                    "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}, "max_payload_tokens": 16}],
                },
            )
            self.assertEqual(out_a["spans"], out_b["spans"])

        # Multi-turn ping-pong (`edit -> bash -> edit`) auto-deflation:
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "rut_ep", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True})
        handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "rut_ep",
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "seed": 5},
                "save_pre_turn_snapshot": "pre_edit",
                "branches": [{"channel": "edit", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"f\":\"a\"}"'}}],
            },
        )
        t0_logits = engine._kv_slots["rut_ep"].last_logits.clone()
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "rut_ep", "bank": "Base", "token_batches": [[TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 85, 86, TOK_END_MESSAGE]]})
        handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "rut_ep",
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "seed": 5},
                "branches": [{"channel": "bash", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"c\":\"ls\"}"'}}],
            },
        )
        saved_hist = list(engine._kv_slots["rut_ep"].visit41_turn_history)
        handle_inkling_worker_request(
            engine,
            {"op": "replay_from_snapshot", "kv_slot": "rut_ep", "snapshot_id": "pre_edit", "prefix_unchanged_tokens": len(prompt_ids), "suffix_spans": []},
        )
        engine._kv_slots["rut_ep"].visit41_turn_history = saved_hist
        t2 = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "rut_ep",
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "max_orient_thinking_tokens": 3,
                "sampling": {"temperature": 0.0, "seed": 5},
                "branches": [{"channel": "edit", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"f\":\"a\"}"'}}],
            },
        )
        self.assertGreaterEqual(float(t2["v41_whitened_max_lag4_cos"]), 0.98)
        self.assertGreaterEqual(int(engine.last_visit41_telemetry["rut_events"]), 1)
        self.assertGreater(float((engine._kv_slots["rut_ep"].last_logits - t0_logits).abs().max().item()), 1e-5)

    def test_shared_prefix_radix_cache_split_lse_and_crop_sibling_tip(self) -> None:
        model, _, _ = build_miniature_inkling_components()
        g = torch.Generator(device="cpu").manual_seed(909)
        prompt_ids = torch.randint(5, 180, (1, 20), generator=g, dtype=torch.long)
        sib_seqs = torch.randint(5, 180, (4, 8), generator=g, dtype=torch.long)

        with patch_inkling_experts_sync_free(model), torch.no_grad():
            ref_caches = []
            for _ in range(4):
                out_p = run_48_visit_pass(model, prompt_ids, use_cache=True)
                ref_caches.append(out_p.cache)

            radix_cache, _ = SharedPrefixRadixBranchCache.prefill_and_create(
                model, prompt_ids, k_siblings=4, max_delta_tokens=16
            )
            init_ptrs = radix_cache.global_prefix_kv_ptrs()
            radix_cache.set_batched_siblings_mode()
            for step_i in range(8):
                refs = [
                    run_48_visit_pass(model, sib_seqs[k : k + 1, step_i : step_i + 1], cache=ref_caches[k], use_cache=True, logits_to_keep=1).logits[0, 0, :].float()
                    for k in range(4)
                ]
                out_b = run_48_visit_pass(
                    model,
                    sib_seqs[:, step_i : step_i + 1],
                    cache=radix_cache,
                    use_cache=True,
                    logits_to_keep=1,
                    layer_executor=radix_cache.execute_layer_visit,
                ).logits[:, 0, :].float()
                self.assertLess(float((out_b - torch.stack(refs, dim=0)).abs().max().item()), 1e-5)
            self.assertEqual(radix_cache.global_prefix_kv_ptrs(), init_ptrs)

            # `crop_sibling_tip(0, 2)` restores exact sibling parity:
            radix_crop, _ = SharedPrefixRadixBranchCache.prefill_and_create(model, prompt_ids, k_siblings=2, max_delta_tokens=16)
            radix_crop.set_batched_siblings_mode()
            for tok_v in (41, 42, 43):
                _ = run_48_visit_pass(
                    model, torch.tensor([[tok_v], [tok_v]], dtype=torch.long), cache=radix_crop, use_cache=True, logits_to_keep=1, layer_executor=radix_crop.execute_layer_visit
                )
            radix_crop.set_single_sibling_mode(0)
            for look_t in (91, 92):
                _ = run_48_visit_pass(
                    model, torch.tensor([[look_t]], dtype=torch.long), cache=radix_crop, use_cache=True, logits_to_keep=1, layer_executor=radix_crop.execute_layer_visit
                )
            self.assertEqual(radix_crop.crop_sibling_tip(0, 2), 3)
            radix_crop.set_batched_siblings_mode()
            probe = run_48_visit_pass(
                model, torch.tensor([[77], [77]], dtype=torch.long), cache=radix_crop, use_cache=True, logits_to_keep=1, layer_executor=radix_crop.execute_layer_visit
            ).logits
            assert probe is not None
            self.assertLess(float((probe[0] - probe[1]).abs().max().item()), 1e-6)

    def test_deflated_siblings_orthogonality_delta1_partial_truncation_and_beat3_resample(self) -> None:
        """Verify `generate_deflated_siblings` CGS2 orthogonality, prior `whitener_spec`,
        **Delta #1** (1 sibling hitting `max_payload_tokens` under `.lark` returns `payload_truncated: True`
        without aborting the other `K - 1` siblings!), Beat-3 `arm_visit41_deflator`, and `pre_plan_channel`."""
        _, _, engine = fresh_mini_engine()
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, 44, TOK_END_MESSAGE]
        short_rg_lark = r'start: "{\"q\":\"ok\"}"'
        verbose_edit_lark = r'start: "{\"file\":\"very_long_module_name_that_exceeds_four_tokens.py\",\"replace\":\"1234567890\"}"'

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            basis_path = tmp_dir / "sib_basis.safetensors"
            states_path = tmp_dir / "sib_states.safetensors"
            handle_inkling_worker_request(
                engine, {"op": "prefill", "kv_slot": "sib_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
            )
            slot = engine._kv_slots["sib_slot"]
            orig_logits = slot.last_logits.clone()

            # Force sibling 0 onto `edit` (with `max_payload_tokens=2` -> `payload_truncated=True`, PLUS
            # `plan_gear_shift.arm_visit41_deflator=True`), sibling 1 onto `edit` Beat-2 -> `rg` Beat-3
            # (`pre_plan_channel='edit'`, `payload_truncated=False`), and sibling 2 onto `rg` (`payload_truncated=False`)!
            tok_edit = EXO_CHANNEL_TOKEN_IDS["edit"]
            tok_rg = EXO_CHANNEL_TOKEN_IDS["rg"]
            orig_sample = engine._sample_from_logits
            branch_decisions = iter([
                tok_edit,  # Beat-2 sib 0 -> edit
                tok_edit,  # Beat-2 sib 1 -> edit
                tok_rg,    # Beat-2 sib 2 -> rg (no plan gear)
                tok_edit,  # Post-Beat-3 re-sample sib 0 -> stays edit (truncates at 2 payload tokens!)
                tok_rg,    # Post-Beat-3 re-sample sib 1 -> pivots edit -> rg!
            ])

            # These lanes exercise a completed orientation and a post-plan opcode
            # pivot. Choose distinct printable pieces under the real thinking mask
            # so the five-token budget cannot end halfway through a UTF-8 character.
            letters = [engine.plain_codec.encode_plain(c)[0] for c in "abcdefgh"]

            thinking_draws: dict[int, int] = {}

            def _sib_branch_sample(logits_1d: torch.Tensor, **kwargs: object) -> int:
                if torch.isfinite(logits_1d[tok_edit]) and torch.isfinite(logits_1d[tok_rg]) and not torch.isfinite(logits_1d[40]):
                    return next(branch_decisions)
                if torch.isfinite(logits_1d[letters]).all():
                    lane = kwargs["generator"].initial_seed()
                    thinking_draws[lane] = thinking_draws.get(lane, 0) + 1
                    if thinking_draws[lane] == 5:
                        return TOK_END_MESSAGE
                    return letters[orig_sample(logits_1d[letters], **kwargs)]
                return orig_sample(logits_1d, **kwargs)

            with mock.patch.object(engine, "_sample_from_logits", side_effect=_sib_branch_sample):
                reply = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_deflated_siblings",
                        "kv_slot": "sib_slot",
                        "k_siblings": 3,
                        "stem_tokens": 4,
                        "gamma": 1.0,
                        "seed_base": 9001,
                        "basis_safetensors_out": str(basis_path),
                        "base_turn": {
                            "save_pre_turn_snapshot": "pre_sib_snap",
                            "role_stance_bank": "Base",
                            "orient_bank": "OrientTrunk",
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 5,
                            "sampling": {"temperature": 1.0, "min_p": 0.02},
                            "capture_sites": ["17@2"],
                            "capture_residual": True,
                            "clause_token_spans": [[0, len(prompt_ids)]],
                            "capture_anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                            "states_safetensors_out": str(states_path),
                            "branches": [
                                {
                                    "channel": "edit",
                                    "plan_gear_shift": {
                                        "plan_bank": "ExoPlan:edit",
                                        "section_header_markdown": "\n## Edit Plan\n",
                                        "max_plan_tokens": 3,
                                        "arm_visit41_deflator": True,
                                    },
                                    "payload_bank": "ExoPayload:edit",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": verbose_edit_lark},
                                    "max_payload_tokens": 2,
                                },
                                {
                                    "channel": "rg",
                                    "plan_gear_shift": None,
                                    "payload_bank": "ExoPayload:rg",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": short_rg_lark},
                                    "max_payload_tokens": 24,
                                },
                            ],
                        },
                    },
                )

            self.assertEqual(reply["status"], "generated_deflated_siblings")
            self.assertEqual(len(reply["siblings"]), 3)
            self.assertEqual(reply["basis_rank"], 3)
            self.assertLess(float(reply["max_pairwise_whitened_abs_cos"]), 1e-6)
            self.assertTrue(torch.equal(slot.last_logits, orig_logits))

            q_rows = load_deflation_safetensors_cached(basis_path, d_model=engine.d_model).basis
            self.assertLess(float((q_rows @ q_rows.T - torch.eye(3, dtype=torch.float64)).abs().max().item()), 1e-6)

            sib0, sib1, sib2 = reply["siblings"]
            # Sibling 0: truncated payload (`max_payload_tokens=2`) returned non-fatally!
            self.assertEqual(sib0["channel"], "edit")
            self.assertTrue(sib0["payload_truncated"])
            self.assertNotIn("pre_plan_channel", sib0)

            # Sibling 1: pivoted `edit -> rg` after Beat-3 plan and completed cleanly!
            self.assertEqual(sib1["channel"], "rg")
            self.assertEqual(sib1["pre_plan_channel"], "edit")
            self.assertFalse(sib1["payload_truncated"])
            self.assertEqual(json.loads(sib1["raw_payload"]), {"q": "ok"})

            # Sibling 2: direct `rg` workhorse completed cleanly!
            self.assertEqual(sib2["channel"], "rg")
            self.assertFalse(sib2["payload_truncated"])
            self.assertEqual(json.loads(sib2["raw_payload"]), {"q": "ok"})

            for idx_s, sib in enumerate(reply["siblings"]):
                verify_option_c_pen_schedule(sib["spans"])
                span_sum = sum(len(sp["token_ids"]) for sp in sib["spans"])
                self.assertEqual(
                    sib["seq_len_after"] - len(prompt_ids),
                    span_sum,
                    f"sibling {idx_s} violated KV/span conservation",
                )
                self.assertEqual(sib["spans"][0]["token_ids"], [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING])
                self.assertEqual(
                    "".join(sp["text"] for sp in sib["spans"] if sp["phase"] == "ThinkingBody"),
                    sib["orient_thinking_md"],
                )
                self.assertGreater(sib["l23_clause_attn_mass"][0], 0.0)

    def test_unified_cuda_sync_debug_mode_error_zero_host_stalls(self) -> None:
        """Unified CUDA `sync_debug_mode('error')` gate covering `StepBatcher` (with GPU-resident
        `clause_mass_acc`, `anchor_site_steps`, router `SidecarMoEWrapper`, & `GpuVisit41DeflationStepper`),
        `engine._forward_tokens`, and `SharedPrefixRadixBranchCache`."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dev = torch.device("cuda")
        base_model, hf_tok, ll_tok = build_miniature_inkling_components()
        model = build_bf16_mini_model(base_model, device=dev)

        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "widened_slots": 2,
            "base_intermediate_size": 32,
            "banks": {
                "ExoRole:implementer": {
                    "17@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [[0.05] * 64],
                            "w_up": [[0.05] * 64],
                            "w_down": [[0.05] for _ in range(64)],
                            "router_weights": [[0.2] * 64],
                            "router_biases": [1.5],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
                "OrientTrunk": {
                    "17@2": [
                        {
                            "slot_lo": 33,
                            "slot_hi": 34,
                            "w_gate": [[0.03] * 64],
                            "w_up": [[0.03] * 64],
                            "w_down": [[0.03] for _ in range(64)],
                            "post_conv_calibrated": False,
                        }
                    ]
                },
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart, use_compile=False
        )
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, TOK_END_MESSAGE]
        for s_name in ("cuda_a", "cuda_b"):
            handle_inkling_worker_request(
                engine, {"op": "prefill", "kv_slot": s_name, "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
            )

        q_orth, _ = torch.linalg.qr(torch.randn((64, 2), dtype=torch.float64, device=dev))
        stepper_a = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((64,), dtype=torch.float64, device=dev),
            q_k=q_orth.contiguous(),
            gamma=1.0,
            max_tokens=8,
            stem_tokens=8,
            device=dev,
            armed=True,
            assume_orthonormal_q=True,
        )
        stepper_b = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((64,), dtype=torch.float64, device=dev),
            q_k=torch.empty((64, 0), dtype=torch.float64, device=dev),
            gamma=1.0,
            max_tokens=8,
            stem_tokens=8,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            prior_turn_history=[torch.randn((64,), dtype=torch.float64)],
            device=dev,
            armed=False,
        )
        slot_a = engine._kv_slots["cuda_a"]
        slot_b = engine._kv_slots["cuda_b"]
        clause_acc_gpu = torch.zeros((1,), dtype=torch.float64, device=dev)
        radix = SharedPrefixRadixBranchCache.from_prefilled_cache(
            slot_a.cache, engine.text_config, k_siblings=2, max_delta_tokens=8, device=dev, kv_dtype=torch.bfloat16, topology=engine.topology
        )
        radix_tok = torch.tensor([[48], [49]], dtype=torch.long, device=dev)

        # Warm cuBLAS/ATen kernels once before enabling strict sync_debug_mode("error"):
        _ = engine.step_batcher.step_decode_batch(
            [
                BatchStepCursor(
                    slot=slot_a,
                    token_id=TOK_MESSAGE_MODEL,
                    resolved_bank="ExoRole:implementer",
                    active_thinking=True,
                    deflator=stepper_a,
                    clause_token_spans=[(0, 4)],
                    clause_mass_acc=clause_acc_gpu,
                    anchor_site_steps=[5, 41, 47],
                ),
                BatchStepCursor(
                    slot=slot_b,
                    token_id=TOK_MESSAGE_MODEL,
                    resolved_bank="OrientTrunk",
                    active_thinking=True,
                    deflator=stepper_b,
                ),
            ]
        )
        _ = engine._forward_tokens(
            "ExoRole:implementer", [TOK_CONTENT_THINKING], slot=slot_a, slot_id="cuda_a", anchor_site_steps=[41], anchor_out={"_keep_on_device": True}
        )
        radix.set_batched_siblings_mode()
        with torch.no_grad():
            _ = run_48_visit_pass(
                model, radix_tok, cache=radix, use_cache=True, logits_to_keep=1, layer_executor=radix.execute_layer_visit, build_hf_masks=False, topology=engine.topology
            )
        torch.cuda.synchronize()

        torch.cuda.set_sync_debug_mode("error")
        try:
            batch_out = engine.step_batcher.step_decode_batch(
                [
                    BatchStepCursor(
                        slot=slot_a,
                        token_id=45,
                        resolved_bank="ExoRole:implementer",
                        active_thinking=True,
                        deflator=stepper_a,
                        clause_token_spans=[(0, 4)],
                        clause_mass_acc=clause_acc_gpu,
                        anchor_site_steps=[5, 41, 47],
                    ),
                    BatchStepCursor(
                        slot=slot_b,
                        token_id=46,
                        resolved_bank="OrientTrunk",
                        active_thinking=True,
                        deflator=stepper_b,
                    ),
                ]
            )
            anc_out: dict[str, object] = {"_keep_on_device": True}
            _ = engine._forward_tokens(
                "ExoRole:implementer",
                [47],
                slot=slot_a,
                slot_id="cuda_a",
                active_thinking=True,
                deflator=stepper_b,
                clause_token_spans=[(0, 4)],
                clause_mass_acc=clause_acc_gpu,
                anchor_site_steps=[41],
                anchor_out=anc_out,
            )
            with torch.no_grad():
                radix_out = run_48_visit_pass(
                    model, radix_tok, cache=radix, use_cache=True, logits_to_keep=1, layer_executor=radix.execute_layer_visit, build_hf_masks=False, topology=engine.topology
                )
        finally:
            torch.cuda.set_sync_debug_mode(0)

        torch.cuda.synchronize()
        self.assertTrue(bool(torch.isfinite(batch_out[0].logits_1d).all().item()))
        self.assertIsNotNone(batch_out[0].anchor_mlp_in_bf16)
        self.assertGreater(float(clause_acc_gpu.item()), 0.0)
        assert radix_out.logits is not None
        self.assertTrue(bool(torch.isfinite(radix_out.logits).all().item()))

    def test_p1_1_d2304_r4_outlier_orthonormality_projector_idempotence_and_p2_1_blob_unpin(self) -> None:
        from inkling_worker.batching import BlobStore
        from inkling_worker.deflation import EMPIRICAL_OUTLIER_COORDS

        d_model = 2304
        r = 4
        outlier_idx = list(EMPIRICAL_OUTLIER_COORDS)
        self.assertEqual(len(outlier_idx), 8)

        g = torch.Generator(device="cpu").manual_seed(20261125)
        raw_cols = torch.randn((d_model, r), generator=g, dtype=torch.float64)
        for col_i in range(r):
            for k_i, c_idx in enumerate(outlier_idx):
                raw_cols[c_idx, col_i] = (35.0 + 12.0 * col_i) * (-1.0 if (col_i + k_i) % 2 else 1.0)
        # Orthonormalize BEFORE zeroing outlier coords to reproduce the exact P1-1 failure condition:
        q_unmasked, _ = torch.linalg.qr(raw_cols, mode="reduced")
        self.assertLess(
            float((q_unmasked.T @ q_unmasked - torch.eye(r, dtype=torch.float64)).abs().max().item()),
            1e-12,
        )

        mu_bg = torch.randn((d_model,), generator=g, dtype=torch.float64) * 0.2
        diag_inv_sq = torch.linspace(0.6, 2.2, steps=d_model, dtype=torch.float64)
        x_probe = torch.randn((3, 2, d_model), generator=g, dtype=torch.float32) * 2.5
        for c_idx in outlier_idx:
            x_probe[..., c_idx] = 275.0

        def _verify_stepper_invariants(stepper: GpuVisit41DeflationStepper) -> None:
            self.assertEqual(tuple(stepper.q_eff.shape), (d_model, r))
            self.assertTrue(
                torch.equal(
                    stepper.q_eff[outlier_idx, :],
                    torch.zeros((len(outlier_idx), r), dtype=torch.float64, device=stepper.device),
                )
            )
            gram_err = float((stepper.q_eff.T @ stepper.q_eff - torch.eye(r, dtype=torch.float64)).abs().max().item())
            self.assertLess(gram_err, 1e-10)
            for gamma_val in (0.5, 1.0, 1.5, 2.0):
                self.assertLessEqual(qr_deflation_spectral_norm(d_model, stepper.q_eff, gamma=gamma_val), 1.0 + 1e-10)

            # Verify exact `P^2 == P` in fp64 (`_deflate_subtensor_gpu`) and fp32 (`step_visit`):
            x64 = x_probe.double()
            p1_64 = stepper._deflate_subtensor_gpu(x64)
            p2_64 = stepper._deflate_subtensor_gpu(p1_64)
            self.assertLess(float((p2_64 - p1_64).abs().max().item()), 1e-11)

            stepper.reset()
            stepper.arm(reset_window_budget=True)
            p1_32 = stepper.step_visit(41, x_probe)
            stepper.reset()
            stepper.arm(reset_window_budget=True)
            p2_32 = stepper.step_visit(41, p1_32)
            self.assertLess(float((p2_32 - p1_32).abs().max().item()), 1e-5)
            # Outlier coordinates on `x_probe` must pass through completely untouched:
            self.assertTrue(torch.equal(p1_32[..., outlier_idx], x_probe[..., outlier_idx]))

        # 1. `__init__(..., assume_orthonormal_q=True)` at `d_model = 2304, r = 4`:
        stepper_init = GpuVisit41DeflationStepper(
            mu_bg=mu_bg,
            q_k=q_unmasked,
            gamma=1.0,
            max_tokens=16,
            rut_cosine_threshold=None,
            sigma_inv_sqrt=diag_inv_sq,
            assume_orthonormal_q=True,
            device="cpu",
        )
        _verify_stepper_invariants(stepper_init)

        # 2. `reset(q_eff=...)` with another unmasked 4-column basis:
        raw_cols_2 = torch.randn((d_model, r), generator=g, dtype=torch.float64)
        for col_i in range(r):
            for c_idx in outlier_idx:
                raw_cols_2[c_idx, col_i] = 50.0 * (col_i + 1)
        q_unmasked_2, _ = torch.linalg.qr(raw_cols_2, mode="reduced")
        stepper_init.reset(q_eff=q_unmasked_2)
        _verify_stepper_invariants(stepper_init)

        # 3. `from_wire_spec` + `P2-1` transient `BlobStore` pin release:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_p = Path(tmp_str)
            st_file = tmp_p / "d2304_basis.safetensors"
            save_file(
                {
                    "basis": q_unmasked[:, :2].T.to(torch.float32).contiguous(),
                    "mu_bg": mu_bg.to(torch.float32).contiguous(),
                    "sigma_inv_sqrt": diag_inv_sq.to(torch.float32).contiguous(),
                },
                str(st_file),
            )
            st_bytes = st_file.read_bytes()
            store = BlobStore(
                tmp_p / "blobs",
                max_total_bytes=len(st_bytes) + 64,
                min_retain_age_s=0.0,
            )
            blob_sha, _ = store.put_bytes(st_bytes)
            self.assertFalse(store.is_pinned(blob_sha))

            stepper_wire = GpuVisit41DeflationStepper.from_wire_spec(
                {
                    "gamma": 1.0,
                    "safetensors_blob_sha256": blob_sha,
                    "prior_whitened_vectors": q_unmasked[:, 2:].T.tolist(),
                    "rut_cosine_threshold": None,
                },
                d_model=d_model,
                device="cpu",
                blob_store=store,
            )
            assert stepper_wire is not None
            _verify_stepper_invariants(stepper_wire)

            # `P2-1`: `from_wire_spec` MUST NOT leave `blob_sha` permanently pinned in `BlobStore`,
            # so subsequent blob ingestion can LRU-evict `blob_sha` under `max_total_bytes`:
            self.assertFalse(store.is_pinned(blob_sha))
            filler_sha, _ = store.put_bytes(b"z" * len(st_bytes))
            self.assertIsNotNone(store.head(filler_sha))
            self.assertIsNone(store.head(blob_sha))

            # Caller-owned pre-existing pin MUST be respected across `from_wire_spec`:
            prepinned_sha, _ = store.put_bytes(st_bytes)
            store.pin(prepinned_sha)
            _ = GpuVisit41DeflationStepper.from_wire_spec(
                {"gamma": 1.0, "safetensors_blob_sha256": prepinned_sha, "rut_cosine_threshold": None},
                d_model=d_model,
                device="cpu",
                blob_store=store,
            )
            self.assertTrue(store.is_pinned(prepinned_sha))

    def test_b1_b2_b4_sibling_slot_commit_cold_replay_parity_and_48_visit_k_div_cursors(self) -> None:
        """[B1/B2/B4]: Verify `target_kv_slots` materialization, `replay_deflated_turn` exact KV/logit/history
        parity across `deflated`/`random`/`sham_deflate` (`gamma=0.0`), 48-visit `k_div_pre_cursor` + `k_div_post_cursor`
        + distinct `baseline_k_div_cursors`, `goal_clause_0` alignment, and `anchor_token_indices`."""
        from tests.inkling.fixtures import max_cache_and_conv_diff
        from worker_common.banks import visit_step_to_coord

        _, _, engine = fresh_mini_engine()
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, TOK_END_MESSAGE]
        rg_lark = r'start: "{\"q\":\"" ("aa" | "bb") "\"}"'
        all_48_sites = [
            visit_step_to_coord(v_i, engine.topology).to_canonical_wire_key()
            for v_i in range(engine.topology.total_visit_steps)
        ]
        self.assertEqual(len(all_48_sites), 48)

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "b1_parent", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
        )
        base_out = handle_inkling_worker_request(
            engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "b1_parent",
                "dst_kv_slot": "b1_base_run",
            },
        )
        self.assertIn("prefix_sha256", base_out)
        baseline_turn = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "b1_base_run",
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "max_orient_thinking_tokens": 3,
                "clause_token_spans": [[0, len(prompt_ids)]],
                "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                "anchor_site_steps": [5, 41, 47],
                "sampling": {"temperature": 0.9, "seed": 100},
                "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
            },
        )
        self.assertTrue(any(r["span_kind"] == "goal_clause_0" for r in baseline_turn["attn_spans"]))
        self.assertIn("cot_end_handoff", baseline_turn["anchor_token_indices"])
        self.assertEqual(
            baseline_turn["anchor_emitted_token_ids"]["cot_end_handoff"],
            EXO_CHANNEL_TOKEN_IDS["rg"],
        )
        baseline_replay_spans = [
            {"bank": sp["consumer_bank"], "token_ids": sp["token_ids"]}
            for sp in baseline_turn["spans"]
        ]

        for arm_name, gamma_val in (("deflated", 1.0), ("random", 0.0), ("sham_deflate", 0.0)):
            targets = [f"b1_{arm_name}_0", f"b1_{arm_name}_1"]
            rep = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_deflated_siblings",
                    "kv_slot": "b1_parent",
                    "request": {
                        "k_siblings": 2,
                        "stem_tokens": 3,
                        "arm": arm_name,
                        "gamma": gamma_val,
                        "seed_base": 500,
                        "target_kv_slots": targets,
                        "baseline_turn_spans": baseline_replay_spans,
                        "base_turn": {
                            "kv_slot": "b1_parent",
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 3,
                            "capture_sites": all_48_sites,
                            "capture_residual": True,
                            "clause_token_spans": [[0, len(prompt_ids)]],
                            "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                            "anchor_site_steps": list(range(48)),
                            "sampling": {"temperature": 0.9, "seed": 500},
                            "branches": [{"channel": "rg", "payload_bank": "Base", "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark}}],
                        },
                    },
                },
            )
            self.assertEqual(rep["discovery_arm"], arm_name)
            for lane_i, sib in enumerate(rep["siblings"]):
                self.assertEqual(sib["effective_seed"], 500 + lane_i)
                self.assertEqual(sib["discovery_arm"], arm_name)
                self.assertEqual(sib["committed_kv_slot"], targets[lane_i])
                interv = sib["deflated_intervention"]
                self.assertEqual(interv["arm"], arm_name)
                self.assertEqual(interv["lane_index"], lane_i)
                self.assertEqual(interv["effective_seed"], 500 + lane_i)

                # Cold replay from `b1_parent` MUST reproduce the committed sibling slot's KV + ShortConv + logits!
                cold_slot = f"b1_cold_{arm_name}_{lane_i}"
                handle_inkling_worker_request(
                    engine, {"op": "clone_kv_slot", "src_kv_slot": "b1_parent", "dst_kv_slot": cold_slot}
                )
                sib_replay_spans: list[dict[str, object]] = []
                for sp in sib["spans"]:
                    tids = list(sp["token_ids"])
                    if sp["pen"] in ("HarnessPen", "RouterPen"):
                        sib_replay_spans.append({"bank": sp["consumer_bank"], "token_ids": tids})
                    else:
                        prod = sp.get("producer_bank") or sp["consumer_bank"]
                        if tids and tids[-1] == TOK_END_MESSAGE and prod != sp["consumer_bank"]:
                            if len(tids) > 1:
                                sib_replay_spans.append({"bank": prod, "token_ids": tids[:-1]})
                            sib_replay_spans.append({"bank": sp["consumer_bank"], "token_ids": [TOK_END_MESSAGE]})
                        else:
                            sib_replay_spans.append({"bank": prod, "token_ids": tids})
                r_cold = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "replay_deflated_turn",
                        "kv_slot": cold_slot,
                        "spans": sib_replay_spans,
                        "intervention": interv,
                    },
                )
                self.assertEqual(r_cold["seq_len_after"], sib["seq_len_after"])
                warm_st = engine._kv_slots[targets[lane_i]]
                cold_st = engine._kv_slots[cold_slot]
                max_kv, max_conv = max_cache_and_conv_diff(warm_st.cache, cold_st.cache)
                self.assertLess(max_kv, 1e-5)
                self.assertLess(max_conv, 1e-5)
                self.assertLess(
                    float((warm_st.last_logits - cold_st.last_logits).abs().max().item()),
                    1e-4,
                )

                if "k_div_offset" in sib:
                    k_div = sib["k_div_offset"]
                    post_cur = sib["k_div_post_cursor"]
                    self.assertEqual(post_cur["turn_token_offset"], k_div)
                    self.assertEqual(len(post_cur["captured_sites"]), 48)
                    if k_div > 0:
                        pre_cur = sib["k_div_pre_cursor"]
                        self.assertEqual(pre_cur["turn_token_offset"], k_div - 1)
                        self.assertEqual(len(pre_cur["captured_sites"]), 48)
                        base_offs = {c["turn_token_offset"] for c in rep["baseline_k_div_cursors"]}
                        self.assertIn(k_div - 1, base_offs)
                        self.assertIn(k_div, base_offs)

    def test_visit41_dynamic_rut_breaker_sparse_hits_past_step_80_and_100_without_zero_col_saturation(self) -> None:
        """Verify `GpuVisit41DeflationStepper` never consumes `_dyn_rut_q_buf` columns on non-rut
        tokens, so sparse rut hits at step 80 and step 105 (across `> 100` steps) still deflate
        cleanly without zero-column saturation, and `> 64` distinct rut hits wrap while preserving `Q_d^T Q_d == I`."""
        d_model = 160
        prior_rut = torch.zeros((d_model,), dtype=torch.float64)
        prior_rut[140] = 1.0

        def _basis_tok(coord: int) -> torch.Tensor:
            t = torch.zeros((1, 1, d_model), dtype=torch.float32)
            t[0, 0, coord] = 4.0
            return t

        # 1. `armed=True`: both intra-turn (step 80) and prior-turn (step 105) sparse ruts deflate cleanly:
        stepper = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((d_model,), dtype=torch.float64),
            q_k=torch.empty((d_model, 0), dtype=torch.float64),
            gamma=1.0,
            max_tokens=128,
            stem_tokens=128,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            max_rut_lag=4,
            prior_turn_history=[prior_rut],
            device="cpu",
            armed=True,
        )

        # Steps 0..79: 80 distinct orthogonal coordinates -> 0 rut hits, 0 dynamic columns used!
        for step_i in range(80):
            out_i = stepper.step_visit(41, _basis_tok(step_i))
            self.assertAlmostEqual(float(out_i[0, 0, step_i].item()), 4.0, places=5)
        self.assertEqual(stepper.rut_events, 0)
        self.assertEqual(stepper.dyn_rut_cols_used, 0)

        # Step 80: repeat coordinate 78 (intra-turn lag-2 rut hit!) -> must deflate cleanly!
        out_80 = stepper.step_visit(41, _basis_tok(78))
        self.assertEqual(stepper.rut_events, 1)
        self.assertEqual(stepper.dyn_rut_cols_used, 1)
        self.assertLess(abs(float(out_80[0, 0, 78].item())), 1e-4)

        # Steps 81..104: 24 more distinct non-rut steps -> column count stays at 1!
        for step_i in range(81, 105):
            _ = stepper.step_visit(41, _basis_tok(step_i))
        self.assertEqual(stepper.dyn_rut_cols_used, 1)

        # Step 105: trigger prior-turn rut (`coord = 140`) -> 2nd dynamic basis column appended & deflated!
        out_105 = stepper.step_visit(41, _basis_tok(140))
        self.assertEqual(stepper.rut_events, 2)
        self.assertEqual(stepper.dyn_rut_cols_used, 2)
        self.assertLess(abs(float(out_105[0, 0, 140].item())), 1e-4)

        # Steps 106..119: finish > 100-step window cleanly:
        for step_i in range(106, 120):
            _ = stepper.step_visit(41, _basis_tok(step_i))
        self.assertEqual(stepper.dyn_rut_cols_used, 2)
        q_used = stepper._dyn_rut_q_buf[:, :2]
        self.assertLess(float((q_used.T @ q_used - torch.eye(2, dtype=torch.float64)).abs().max().item()), 1e-12)

        # 2. `armed=False`: 90 non-rut steps consume 0 columns, and cross-turn `prior_rut` hit at step 90 wakes & deflates:
        cross_stepper = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((d_model,), dtype=torch.float64),
            q_k=torch.empty((d_model, 0), dtype=torch.float64),
            gamma=1.0,
            max_tokens=128,
            stem_tokens=128,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            max_rut_lag=4,
            prior_turn_history=[prior_rut],
            device="cpu",
            armed=False,
        )
        for step_i in range(90):
            _ = cross_stepper.step_visit(41, _basis_tok(step_i))
        self.assertEqual(cross_stepper.dyn_rut_cols_used, 0)
        self.assertEqual(cross_stepper.steps_applied, 0)
        out_cross_90 = cross_stepper.step_visit(41, _basis_tok(140))
        self.assertEqual(cross_stepper.dyn_rut_cols_used, 1)
        self.assertEqual(cross_stepper.steps_applied, 1)
        self.assertLess(abs(float(out_cross_90[0, 0, 140].item())), 1e-4)

        # 3. Ring wrap-around check: > 64 distinct orthogonal intra-turn rut hits maintain `Q_d^T Q_d == I_64`:
        ring_stepper = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((d_model,), dtype=torch.float64),
            q_k=torch.empty((d_model, 0), dtype=torch.float64),
            gamma=1.0,
            max_tokens=200,
            stem_tokens=200,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            max_rut_lag=4,
            device="cpu",
            armed=True,
        )
        for k_idx in range(68):
            tok = torch.zeros((1, 1, d_model), dtype=torch.float32)
            tok[0, 0, k_idx] = 3.0
            _ = ring_stepper.step_visit(41, tok)
            out_rep = ring_stepper.step_visit(41, tok)
            self.assertLess(abs(float(out_rep[0, 0, k_idx].item())), 1e-4)
        self.assertEqual(ring_stepper.dyn_rut_cols_used, 64)
        q_full = ring_stepper._dyn_rut_q_buf
        self.assertLess(float((q_full.T @ q_full - torch.eye(64, dtype=torch.float64)).abs().max().item()), 1e-11)


if __name__ == "__main__":
    unittest.main()
