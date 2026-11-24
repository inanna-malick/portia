#!/usr/bin/env python3
"""End-to-end Station G3a wire-weld, Crack-1 `stem_tokens=32`, HTTP `/v1/rpc`, and CUDA zero-sync tests."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from urllib import request as urllib_request

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch

torch.set_num_threads(2)

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.attention_kernels import (  # noqa: E402
    ExpertsSyncFreePatchHandle,
    inkling_experts_bmm_forward,
    inkling_experts_grouped_mm_forward,
    patch_inkling_experts_sync_free,
)
from inkling_worker.batching import (  # noqa: E402
    DEFAULT_DEFLATOR_STEM_TOKENS,
    BatchStepCursor,
    GpuVisit41DeflationStepper,
    InklingHttpDaemon,
    clear_turn_anchor_states_cache,
)
from inkling_worker.deflation import (  # noqa: E402
    clear_deflation_safetensors_cache,
    load_deflation_safetensors_cached,
)
from inkling_worker.engine import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from worker_common import (  # noqa: E402
    BASE_BANK,
    INKLING_2_MINI_HIDDEN_SIZE,
    ORIENT_TRUNK_BANK,
    AnchorKind,
    SpliceRegime,
)
from worker_common import inkling_loop_pass as loop_pass_mod  # noqa: E402


def _verify_option_c_pen_schedule_py(spans: list[dict[str, object]]) -> None:
    """Strict Python mirror of `InklingExoIsaProtocol::verify_pen_schedule`."""
    assert spans, "empty span schedule"
    legal_next: dict[str | None, set[str]] = {
        None: {"TurnOpenPrefill"},
        "TurnOpenPrefill": {"ThinkingBody", "PostModePrefill", "PostThinkingPrefill", "ModeLabel"},
        "ThinkingBody": {"ThinkingBody", "PostModePrefill", "PlanBody", "PostThinkingPrefill"},
        "PostModePrefill": {"PlanBody", "PostThinkingPrefill"},
        "PlanBody": {"PlanBody", "PostThinkingPrefill"},
        "PostThinkingPrefill": {"ModeLabel"},
        "ModeLabel": {"PostPlanPrefill", "PayloadBody"},
        "PostPlanPrefill": {"PayloadBody"},
        "PayloadBody": {"PayloadBody", "TurnComplete"},
    }
    prev_phase: str | None = None
    for idx, sp in enumerate(spans):
        assert sp["step_index"] == idx, f"non-contiguous step_index at {idx}: {sp}"
        phase = str(sp["phase"])
        allowed = legal_next.get(prev_phase, set())
        assert phase in allowed, f"illegal transition {prev_phase} -> {phase} at step {idx}"
        tids = list(sp["token_ids"])  # type: ignore[arg-type]
        assert tids, f"empty token_ids at step {idx}: {sp}"
        if phase == "ModeLabel":
            assert sp["pen"] == "RouterPen"
            assert len(tids) == 1 and int(tids[0]) in set(EXO_CHANNEL_TOKEN_IDS.values())
        elif phase in ("TurnOpenPrefill", "PostModePrefill", "PostThinkingPrefill", "PostPlanPrefill", "TurnComplete"):
            assert sp["pen"] == "HarnessPen"
            assert sp["producer_bank"] is None
        else:
            assert sp["pen"] == "PayloadPen"
            assert sp["producer_bank"] is not None
        prev_phase = phase
    assert prev_phase == "TurnComplete", f"final span must be TurnComplete, got {prev_phase}"


class TestG3aDeflatedSiblingsWireWeld(unittest.TestCase):
    def tearDown(self) -> None:
        clear_deflation_safetensors_cache()
        clear_turn_anchor_states_cache(flush_dirty=False)

    def test_reexports_and_canonical_enums(self) -> None:
        self.assertIs(patch_inkling_experts_sync_free, loop_pass_mod.patch_inkling_experts_sync_free)
        self.assertIs(inkling_experts_bmm_forward, loop_pass_mod.inkling_experts_bmm_forward)
        self.assertIs(inkling_experts_grouped_mm_forward, loop_pass_mod.inkling_experts_grouped_mm_forward)
        self.assertIs(ExpertsSyncFreePatchHandle, loop_pass_mod.ExpertsSyncFreePatchHandle)
        self.assertEqual(BASE_BANK, "Base")
        self.assertEqual(ORIENT_TRUNK_BANK, "OrientTrunk")
        self.assertEqual(INKLING_2_MINI_HIDDEN_SIZE, 2304)
        self.assertEqual(DEFAULT_DEFLATOR_STEM_TOKENS, 32)
        self.assertEqual(AnchorKind.TURN_OPEN_THINK.value, "turn_open_think")
        self.assertEqual(SpliceRegime.INTERIOR_COLLARED_SPLICE.value, "interior_collared_splice")

    def test_generate_deflated_siblings_wire_contract_orthogonality_and_intact_prefix(self) -> None:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, 44, TOK_END_MESSAGE]
        rg_lark = r'start: "{\"pattern\":\"" /[a-z]{2,4}/ "\"}"'
        fork_lark = r'start: "{\"subtasks\":[\"" /[a-z]{2,4}/ "\"]}"'

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            basis_path = tmp_dir / "sib_basis.safetensors"
            states_path = tmp_dir / "sib_states.safetensors"

            handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": "sib_slot",
                    "bank": "Base",
                    "token_batches": [prompt_ids],
                    "reset_kv": True,
                },
            )
            slot = engine._kv_slots["sib_slot"]
            orig_seq_len = int(slot.cache.get_seq_length())
            orig_logits = slot.last_logits.clone()
            orig_tokens = list(slot.session_token_ids)

            reply = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_deflated_siblings",
                    "kv_slot": "sib_slot",
                    "k_siblings": 4,
                    "stem_tokens": 5,
                    "gamma": 1.0,
                    "seed_base": 9001,
                    "basis_safetensors_out": str(basis_path),
                    "base_turn": {
                        "save_pre_turn_snapshot": "pre_sib_snap",
                        "role_stance_bank": "Base",
                        "orient_bank": "OrientTrunk",
                        "max_orient_thinking_tokens": 8,
                        "sampling": {"temperature": 1.0, "min_p": 0.02},
                        "capture_sites": ["17@2"],
                        "capture_residual": True,
                        "clause_token_spans": [[0, len(prompt_ids)]],
                        "capture_anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "states_safetensors_out": str(states_path),
                        "branches": [
                            {
                                "channel": "rg",
                                "plan_gear_shift": None,
                                "payload_bank": "ExoPayload:rg",
                                "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                "max_payload_tokens": 24,
                            },
                            {
                                "channel": "fork",
                                "plan_gear_shift": {
                                    "plan_bank": "ExoPlan:fork",
                                    "section_header_markdown": "## Fork Plan\n",
                                    "max_plan_tokens": 4,
                                    "arm_visit41_deflator": False,
                                },
                                "payload_bank": "ExoPayload:fork",
                                "payload_grammar": {"kind": "lark_grammar", "spec": fork_lark},
                                "max_payload_tokens": 28,
                            },
                        ],
                    },
                },
            )

            self.assertEqual(reply["status"], "generated_deflated_siblings")
            self.assertEqual(len(reply["siblings"]), 4)
            self.assertEqual(len(reply["stem_token_counts"]), 4)
            self.assertTrue(all(0 <= c <= 5 for c in reply["stem_token_counts"]))
            self.assertEqual(reply["basis_rank"], 4)
            self.assertEqual(reply["shared_prefix_seq_len"], len(prompt_ids))
            self.assertLess(float(reply["max_pairwise_whitened_abs_cos"]), 1e-6)
            self.assertEqual(Path(reply["basis_safetensors_path"]), basis_path)
            self.assertTrue(basis_path.is_file())
            self.assertTrue(states_path.is_file())

            # Base slot must remain completely untouched at its pre-turn prefix state:
            self.assertEqual(int(slot.cache.get_seq_length()), orig_seq_len)
            self.assertTrue(torch.equal(slot.last_logits, orig_logits))
            self.assertEqual(slot.session_token_ids, orig_tokens)
            self.assertIn("pre_sib_snap", slot.snapshots)

            # Saved basis must be [4, D=64] and orthonormal (`||Q^T Q - I|| < 1e-6`):
            cached_basis = load_deflation_safetensors_cached(basis_path, d_model=engine.d_model)
            q_rows = cached_basis.basis  # [4, D]
            self.assertEqual(tuple(q_rows.shape), (4, engine.d_model))
            gram_err = float((q_rows @ q_rows.T - torch.eye(4, dtype=torch.float64)).abs().max().item())
            self.assertLess(gram_err, 1e-6)

            for sib in reply["siblings"]:
                _verify_option_c_pen_schedule_py(sib["spans"])
                total_span_toks = sum(len(sp["token_ids"]) for sp in sib["spans"])
                self.assertEqual(sib["seq_len_after"], len(prompt_ids) + total_span_toks)
                parsed_json = json.loads(sib["raw_payload"])
                self.assertIsInstance(parsed_json, dict)
                self.assertIn("17@2", sib["captured_sites"])
                cap_17_2 = sib["captured_sites"]["17@2"]
                self.assertIn("pre_mlp", cap_17_2)
                self.assertIn("residual", cap_17_2)
                self.assertEqual(len(cap_17_2["residual"]), engine.d_model)
                self.assertNotEqual(cap_17_2["residual"], cap_17_2["pre_mlp"])
                self.assertEqual(len(sib["l23_clause_attn_mass"]), 1)
                self.assertGreater(sib["l23_clause_attn_mass"][0], 0.0)
                self.assertIn("visit41_anchor_id", sib)

            # Verify `whitener_spec` with prior vectors still enforces `basis_rank <= k_siblings`:
            prior_2 = q_rows[:2].tolist()
            basis_path_2 = tmp_dir / "sib_basis_with_prior.safetensors"
            reply_prior = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_deflated_siblings",
                    "request": {
                        "kv_slot": "sib_slot",
                        "k_siblings": 3,
                        "stem_tokens": 4,
                        "gamma": 1.0,
                        "seed_base": 42,
                        "whitener_spec": {
                            "gamma": 1.0,
                            "prior_whitened_vectors": prior_2,
                        },
                        "basis_safetensors_out": str(basis_path_2),
                        "base_turn": {
                            "max_orient_thinking_tokens": 5,
                            "sampling": {"temperature": 0.0, "min_p": 0.02},
                            "branches": [
                                {
                                    "channel": "rg",
                                    "plan_gear_shift": None,
                                    "payload_bank": "ExoPayload:rg",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                    "max_payload_tokens": 24,
                                }
                            ],
                        },
                    },
                },
            )
            self.assertLessEqual(reply_prior["basis_rank"], 3)
            self.assertEqual(reply_prior["basis_rank"], 3)
            # Even at temperature=0.0 (greedy), Visit-41 deflation on `<|content_thinking|>` deflects siblings:
            sib_thinks = [s["orient_thinking_md"] for s in reply_prior["siblings"]]
            self.assertGreater(len(set(sib_thinks)), 1)
            q_new = load_deflation_safetensors_cached(basis_path_2, d_model=engine.d_model).basis
            self.assertEqual(tuple(q_new.shape), (3, engine.d_model))
            cross_cos = float((q_new @ q_rows[:2].T).abs().max().item())
            self.assertLess(cross_cos, 1e-6)

    def test_crack1_default_stem_32_budget_and_detached_rollback_snapshot(self) -> None:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 50, 51, 52, TOK_END_MESSAGE]
        rg_lark = r'start: "{\"pattern\":\"bar\"}"'

        handle_inkling_worker_request(
            engine,
            {
                "op": "prefill",
                "kv_slot": "crack1_slot",
                "bank": "Base",
                "token_batches": [prompt_ids],
                "reset_kv": True,
            },
        )
        slot = engine._kv_slots["crack1_slot"]
        # Save a user snapshot under the legacy internal key to verify zero collision:
        slot.snapshots.save_snapshot("__internal_pre_thinking_rollback__", slot)

        q_dir = torch.zeros((1, engine.d_model), dtype=torch.float64)
        q_dir[0, 3] = 1.0

        out = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "crack1_slot",
                "max_orient_thinking_tokens": 44,
                "strip_completed_thinking_from_kv": True,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 11},
                "visit41_deflator": {
                    "gamma": 1.0,
                    "prior_whitened_vectors": q_dir.tolist(),
                    "rut_cosine_threshold": None,
                },
                "branches": [
                    {
                        "channel": "rg",
                        "plan_gear_shift": None,
                        "payload_bank": "ExoPayload:rg",
                        "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                        "max_payload_tokens": 20,
                    }
                ],
            },
        )
        self.assertEqual(out["status"], "generated_span")
        # Default stem budget is 32 (not 16,900!), so active Visit-41 projections stop at 32:
        self.assertEqual(int(engine.last_visit41_telemetry["steps_applied"]), 32)
        # Passive intra-turn lag-4 whitened cosine tracking stayed active across all 44 thinking tokens:
        intra_cos = engine.last_visit41_telemetry["intra_turn_max_lag4_cos"]
        self.assertIsNotNone(intra_cos)
        self.assertTrue(math.isfinite(float(intra_cos)))
        # User snapshot with legacy internal name was preserved untouched:
        self.assertIn("__internal_pre_thinking_rollback__", slot.snapshots)
        self.assertIsNone(slot._pre_thinking_rollback_snap)

    def test_http_daemon_v1_rpc_generate_deflated_siblings_and_active_slot_paging_shield(self) -> None:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 61, 62, 63, TOK_END_MESSAGE]
        rg_lark = r'start: "{\"pattern\":\"ok\"}"'

        daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, coalesce_window_s=0.0)
        daemon.start_background()
        try:
            base_url = f"http://127.0.0.1:{daemon.port}"

            # 1. GET /v1/health:
            with urllib_request.urlopen(f"{base_url}/v1/health", timeout=10.0) as h_resp:
                health = json.loads(h_resp.read().decode("utf-8"))
            self.assertEqual(health["status"], "ok")

            def _post(path: str, body: dict[str, object]) -> dict[str, object]:
                data = json.dumps(body).encode("utf-8")
                req = urllib_request.Request(
                    f"{base_url}{path}",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib_request.urlopen(req, timeout=30.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            _post(
                "/v1/rpc",
                {
                    "op": "prefill",
                    "kv_slot": "http_sib_slot",
                    "bank": "Base",
                    "token_batches": [prompt_ids],
                    "reset_kv": True,
                },
            )
            _post(
                "/v1/rpc",
                {
                    "op": "prefill",
                    "kv_slot": "idle_slot",
                    "bank": "Base",
                    "token_batches": [prompt_ids],
                    "reset_kv": True,
                },
            )

            # Simulate `http_sib_slot` being marked active in `_active_slot_ids` during a concurrent `page_inactive_slots`:
            with daemon._sched_cond:
                daemon._active_slot_ids.add("http_sib_slot")
            try:
                page_resp = _post("/v1/rpc", {"op": "page_inactive_slots", "active_kv_slots": []})
                self.assertIn("http_sib_slot", page_resp["resident_gpu_slots"])  # type: ignore[operator]
                self.assertIn("idle_slot", page_resp["paged_to_cpu_slots"])  # type: ignore[operator]
            finally:
                daemon._release_slots(["http_sib_slot"])

            sib_resp = _post(
                "/v1/rpc",
                {
                    "jsonrpc": "2.0",
                    "id": 77,
                    "method": "generate_deflated_siblings",
                    "params": {
                        "kv_slot": "http_sib_slot",
                        "k_siblings": 2,
                        "stem_tokens": 3,
                        "gamma": 1.0,
                        "seed_base": 123,
                        "base_turn": {
                            "max_orient_thinking_tokens": 4,
                            "sampling": {"temperature": 1.0, "min_p": 0.02},
                            "branches": [
                                {
                                    "channel": "rg",
                                    "plan_gear_shift": None,
                                    "payload_bank": "ExoPayload:rg",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                                    "max_payload_tokens": 20,
                                }
                            ],
                        },
                    },
                },
            )
            res = sib_resp["result"]  # type: ignore[index]
            assert isinstance(res, dict)
            self.assertEqual(res["status"], "generated_deflated_siblings")
            self.assertEqual(len(res["siblings"]), 2)
            self.assertEqual(res["shared_prefix_seq_len"], len(prompt_ids))
        finally:
            daemon.close()

    def test_step_batcher_and_engine_cuda_sync_debug_mode_error_zero_stalls(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        dev = torch.device("cuda")
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        model = model.to(device=dev, dtype=torch.bfloat16).eval()
        strict_fp32 = tuple(getattr(model, "_keep_in_fp32_modules_strict", ()))
        for name, param in model.named_parameters():
            if any(k in name for k in strict_fp32):
                param.data = param.data.float()

        cartridge_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "widened_slots": 1,
            "base_intermediate_size": 32,
            "header": {"hidden_dim": 64, "base_intermediate_size": 32},
            "banks": {
                "ExoRole:implementer": {
                    "17@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [[0.05] * 64],
                            "w_up": [[0.05] * 64],
                            "w_down": [[0.05] for _ in range(64)],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
                "OrientTrunk": {
                    "17@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [[0.03] * 64],
                            "w_up": [[0.03] * 64],
                            "w_down": [[0.03] for _ in range(64)],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
            },
            "permanent_static": {},
            "vocab_patches": [],
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model,
            hf_tok,
            ll_tokenizer=ll_tok,
            cartridge_bundle=cartridge_bundle,
            use_compile=False,
        )
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, TOK_END_MESSAGE]
        for s_name in ("cuda_a", "cuda_b"):
            handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": s_name,
                    "bank": "Base",
                    "token_batches": [prompt_ids],
                    "reset_kv": True,
                },
            )

        q_orth, _ = torch.linalg.qr(torch.randn((64, 2), dtype=torch.float64, device=dev))
        stepper_static = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((64,), dtype=torch.float64, device=dev),
            q_k=q_orth.contiguous(),
            gamma=1.0,
            max_tokens=8,
            stem_tokens=8,
            device=dev,
            armed=True,
            assume_orthonormal_q=True,
        )
        prior_hist = [torch.randn((64,), dtype=torch.float64) for _ in range(2)]
        stepper_rut = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((64,), dtype=torch.float64, device=dev),
            q_k=torch.empty((64, 0), dtype=torch.float64, device=dev),
            gamma=1.0,
            max_tokens=8,
            stem_tokens=8,
            rut_cosine_threshold=0.98,
            auto_deflate_on_rut=True,
            prior_turn_history=prior_hist,
            device=dev,
            armed=False,
        )

        slot_a = engine._kv_slots["cuda_a"]
        slot_b = engine._kv_slots["cuda_b"]

        # Warm up 1 step outside sync_debug_mode("error") so PyTorch/cuBLAS caches initialize:
        _ = engine.step_batcher.step_decode_batch(
            [
                BatchStepCursor(
                    slot=slot_a,
                    token_id=TOK_MESSAGE_MODEL,
                    resolved_bank="ExoRole:implementer",
                    active_thinking=True,
                    deflator=stepper_static,
                ),
                BatchStepCursor(
                    slot=slot_b,
                    token_id=TOK_MESSAGE_MODEL,
                    resolved_bank="OrientTrunk",
                    active_thinking=True,
                    deflator=stepper_rut,
                ),
            ]
        )
        engine.select_kv_slot("cuda_a")
        _ = engine._forward_tokens("ExoRole:implementer", [TOK_CONTENT_THINKING], slot=slot_a)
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
                        deflator=stepper_static,
                    ),
                    BatchStepCursor(
                        slot=slot_b,
                        token_id=46,
                        resolved_bank="OrientTrunk",
                        active_thinking=True,
                        deflator=stepper_rut,
                    ),
                ]
            )
            _ = engine._forward_tokens(
                "ExoRole:implementer",
                [47],
                slot=slot_a,
                active_thinking=True,
                deflator=stepper_rut,
            )
        finally:
            torch.cuda.set_sync_debug_mode(0)

        torch.cuda.synchronize()
        self.assertEqual(len(batch_out), 2)
        self.assertTrue(bool(torch.isfinite(batch_out[0].logits_1d).all().item()))
        self.assertTrue(bool(torch.isfinite(batch_out[1].logits_1d).all().item()))


if __name__ == "__main__":
    unittest.main()
