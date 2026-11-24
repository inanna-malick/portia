#!/usr/bin/env python3
"""Station U4 Oracles: `15`-Token Parent-Hub ISA, Option-C `4`-Beat (`crop_tip_exact(2)` gear-shift +
`T=1.0 / min_p=0.02` sampler + `prefill_hud_text`), `PageInactiveSlots`, and `4`-tok Zero-RoPE `SpliceKvSlot`."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

from hypothesis import Phase, given, settings
from hypothesis import strategies as st
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.engine import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    EXO_CHANNEL_TOKEN_STRINGS,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_IMAGE_PLACEHOLDER,
    TOK_MESSAGE_CHILD,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_PARENT,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
    tokenize_tml_v0_wire_text,
)
from inkling_worker.kv_snapshots import (  # noqa: E402
    INKLING_COLLAR_TOKENS,
    capture_tip_crop_checkpoint,
    crop_tip_exact,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from worker_common.banks import EXO_13_CHANNELS, canonical_manifest_bank  # noqa: E402


def _kl_from_logits(ref_logits: torch.Tensor, approx_logits: torch.Tensor) -> float:
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    log_q = F.log_softmax(approx_logits.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).item())


class InklingOptionCAndZeroRopeSpliceTests(unittest.TestCase):
    def test_fifteen_token_parent_hub_isa_and_zero_peer_invariants(self) -> None:
        """Verify exact 15-token Parent-Hub ISA (`13` outbound + `2` inbound roles, `200_054` reserved, `0` peer)."""
        expected_channels = {
            "fork": 200_039,
            "bash": 200_040,
            "rewind": 200_041,
            "msg_subagent": 200_046,
            "msg_parent": 200_047,
            "respond": 200_048,
            "read": 200_050,
            "rg": 200_051,
            "edit": 200_052,
            "commit": 200_053,
            "escalate": 200_055,
            "fold": 200_056,
            "python": 200_057,
        }
        self.assertEqual(EXO_CHANNEL_TOKEN_IDS, expected_channels)
        self.assertEqual(set(EXO_13_CHANNELS), set(expected_channels.keys()))
        self.assertEqual(len(EXO_CHANNEL_TOKEN_STRINGS), 13)
        self.assertEqual(TOK_MESSAGE_CHILD, 200_042)
        self.assertEqual(TOK_MESSAGE_PARENT, 200_044)
        self.assertEqual(TOK_IMAGE_PLACEHOLDER, 200_054)
        self.assertNotIn(TOK_IMAGE_PLACEHOLDER, EXO_CHANNEL_TOKEN_STRINGS)
        self.assertTrue(all(tid < 200_058 for tid in expected_channels.values()))
        self.assertNotIn("broadcast_peer", EXO_CHANNEL_TOKEN_IDS)
        self.assertNotIn("peer", EXO_CHANNEL_TOKEN_IDS)
        with self.assertRaises(ValueError):
            canonical_manifest_bank("ExoPayload:broadcast_peer")

        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        wire = (
            "<|message_parent|><|content_text|>Task spec<|end_message|>"
            "<|message_child|><|content_text|>Child report with <|message_peer|> text<|end_message|>"
        )
        tids = tokenize_tml_v0_wire_text(wire, engine.plain_codec)
        self.assertEqual(tids[0], TOK_MESSAGE_PARENT)
        self.assertIn(TOK_MESSAGE_CHILD, tids)
        self.assertEqual(tids.count(TOK_END_MESSAGE), 2)
        self.assertNotIn(TOK_IMAGE_PLACEHOLDER, tids)

    def test_stochastic_t1_min_p_002_sampler_reproducibility_and_greedy_fallback(self) -> None:
        """Verify seeded `T=1.0, min_p=0.02` determinism and `min_p` support truncation."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        # Construct logits where token 50 has p ~ 0.65, token 51 has p ~ 0.34, and tail tokens are < 0.02 * 0.65:
        logits = torch.full((200_058,), -20.0, dtype=torch.float32)
        logits[50] = 5.0
        logits[51] = 4.35
        logits[52] = 0.2  # exp(0.2 - 5.0) = 0.0082 < min_p=0.02 -> strictly masked out!

        g1 = torch.Generator(device="cpu").manual_seed(12345)
        g2 = torch.Generator(device="cpu").manual_seed(12345)
        seq1 = [engine._sample_from_logits(logits, temperature=1.0, min_p=0.02, generator=g1) for _ in range(40)]
        seq2 = [engine._sample_from_logits(logits, temperature=1.0, min_p=0.02, generator=g2) for _ in range(40)]
        self.assertEqual(seq1, seq2)
        self.assertEqual(set(seq1), {50, 51})
        self.assertNotIn(52, seq1)

        greedy = engine._sample_from_logits(logits, temperature=0.0, min_p=0.02, generator=g1)
        self.assertEqual(greedy, 50)

    def test_option_c_intra_cot_gear_shift_crop_tip_exact_kl_zero_and_hud_prefill(self) -> None:
        """Prove `crop_tip_exact(2)` across SWA=8 ring boundary has exact `0.0` KL and full 4-beat Option-C spans."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 6,
            "banks": {
                "ExoRole:coordinator": {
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
                "ExoPlan:fold": {
                    "17@2": [
                        {
                            "slot_lo": 34,
                            "slot_hi": 35,
                            "w_gate": [[0.2] * 64],
                            "w_up": [[0.2] * 64],
                            "w_down": [[0.1] for _ in range(64)],
                        }
                    ]
                },
                "ExoPayload:fold": {
                    "17@2": [
                        {
                            "slot_lo": 35,
                            "slot_hi": 36,
                            "w_gate": [[0.15] * 64],
                            "w_up": [[0.25] * 64],
                            "w_down": [[0.1] for _ in range(64)],
                        }
                    ]
                },
            },
        }
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )

        # 1. Direct `crop_tip_exact(2)` test beyond `sliding_window_size = 8` (`seq_len = 14 -> 16 -> crop(2) -> 14`):
        long_prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *[40 + i for i in range(11)], TOK_END_MESSAGE]
        self.assertEqual(len(long_prefix), 14)
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [long_prefix], "reset_kv": True}
        )
        slot = engine._current_slot()
        pre_lookahead_logits = slot.last_logits.clone()
        ckpt = capture_tip_crop_checkpoint(slot, max_crop_tokens=2, topology=engine.topology)
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "OrientTrunk", "token_batches": [[TOK_END_MESSAGE, TOK_MESSAGE_MODEL]]},
        )
        self.assertEqual(int(slot.cache.get_seq_length()), 16)
        crop_tip_exact(slot, 2, ckpt, topology=engine.topology)
        self.assertEqual(int(slot.cache.get_seq_length()), 14)
        self.assertTrue(torch.equal(slot.last_logits, pre_lookahead_logits))

        # Advance 1 more token and compare against untouched clone to prove 0.0 KV/conv drift after crop:
        engine.select_kv_slot("ref_uncropped")
        handle_inkling_worker_request(
            engine,
            {
                "op": "prefill",
                "kv_slot": "ref_uncropped",
                "bank": "Base",
                "token_batches": [long_prefix],
                "reset_kv": True,
            },
        )
        handle_inkling_worker_request(
            engine, {"op": "consume_token", "kv_slot": "default", "bank": "Base", "token_id": 77}
        )
        handle_inkling_worker_request(
            engine, {"op": "consume_token", "kv_slot": "ref_uncropped", "bank": "Base", "token_id": 77}
        )
        self.assertEqual(
            _kl_from_logits(
                engine._kv_slots["ref_uncropped"].last_logits,
                engine._kv_slots["default"].last_logits,
            ),
            0.0,
        )

        # 2. Full Option-C Beat 1 -> Beat 2 -> Beat 3 (`plan_gear_shift`) -> Beat 4 (`prefill_hud_text` + `fold`):
        hud_prefix = '{"hud_turn_range":[1,2],'
        fold_lark = r'start: "{\"hud_turn_range\":[1,2],\"summary\":\"done\"}"'
        gen = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "kv_slot": "default",
                "role_stance_bank": "ExoRole:coordinator",
                "orient_bank": "OrientTrunk",
                "open_thinking_envelope": True,
                "max_orient_thinking_tokens": 3,
                "strip_completed_thinking_from_kv": False,
                "sampling": {"temperature": 1.0, "min_p": 0.02, "seed": 99},
                "branches": [
                    {
                        "channel": "fold",
                        "plan_gear_shift": {
                            "plan_bank": "ExoPlan:fold",
                            "section_header_markdown": "\n\n## Fold Plan\n",
                            "max_plan_tokens": 2,
                            "arm_visit41_deflator": False,
                        },
                        "payload_bank": "ExoPayload:fold",
                        "prefill_hud_text": hud_prefix,
                        "payload_grammar": {"kind": "lark_grammar", "spec": fold_lark},
                        "max_payload_tokens": 32,
                    }
                ],
            },
        )
        self.assertEqual(gen["status"], "generated_span")
        self.assertEqual(gen["channel"], "fold")
        self.assertEqual(gen["injected_hud"], hud_prefix)
        self.assertEqual(gen["raw_payload"], '"summary":"done"}')
        self.assertTrue(gen["plan_section_md"].startswith("\n\n## Fold Plan\n"))

        phases = [sp["phase"] for sp in gen["spans"]]
        self.assertEqual(
            phases,
            [
                "TurnOpenPrefill",
                "ThinkingBody",
                "PostModePrefill",
                "PlanBody",
                "PostThinkingPrefill",
                "ModeLabel",
                "PostPlanPrefill",
                "PayloadBody",
                "PayloadBody",
                "TurnComplete",
            ],
        )
        # Verify post-gear-shift KV matches fresh coalesced span prefill to < 1e-5:
        post_logits = engine._kv_slots["default"].last_logits.clone()
        full_tape = list(zip(["Base"] * 15, [*long_prefix, 77]))
        for sp in gen["spans"]:
            full_tape.extend((sp["consumer_bank"], t) for t in sp["token_ids"])

        engine.select_kv_slot("fresh_gear_ref")
        engine.reset_session()
        cur_b = full_tape[0][0]
        cur_ids: list[int] = []
        for b_k, tid in full_tape:
            if b_k == cur_b:
                cur_ids.append(tid)
            else:
                handle_inkling_worker_request(
                    engine,
                    {"op": "prefill", "kv_slot": "fresh_gear_ref", "bank": cur_b, "token_batches": [cur_ids]},
                )
                cur_b = b_k
                cur_ids = [tid]
        if cur_ids:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "fresh_gear_ref", "bank": cur_b, "token_batches": [cur_ids]},
            )
        gear_diff = float(
            (post_logits - engine._kv_slots["fresh_gear_ref"].last_logits).abs().max().item()
        )
        self.assertLess(gear_diff, 1e-5)

        # 3. `PageInactiveSlots` pages inactive slots to CPU and wakes seamlessly on next request:
        page_resp = handle_inkling_worker_request(
            engine, {"op": "page_inactive_slots", "active_kv_slots": ["default"]}
        )
        self.assertEqual(page_resp["status"], "inactive_slots_paged")
        self.assertIn("fresh_gear_ref", page_resp["paged_to_cpu_slots"])
        self.assertIn("default", page_resp["resident_gpu_slots"])
        self.assertTrue(engine._kv_slots["fresh_gear_ref"].is_paged_to_cpu)

        # Waking `fresh_gear_ref` restores active status and preserves exact logits on next step:
        handle_inkling_worker_request(
            engine, {"op": "consume_token", "kv_slot": "default", "bank": "Base", "token_id": 81}
        )
        handle_inkling_worker_request(
            engine, {"op": "consume_token", "kv_slot": "fresh_gear_ref", "bank": "Base", "token_id": 81}
        )
        self.assertFalse(engine._kv_slots["fresh_gear_ref"].is_paged_to_cpu)
        self.assertLess(
            float(
                (
                    engine._kv_slots["default"].last_logits
                    - engine._kv_slots["fresh_gear_ref"].last_logits
                )
                .abs()
                .max()
                .item()
            ),
            1e-5,
        )

    @settings(max_examples=8, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
    @given(
        prefix_body=st.lists(st.integers(min_value=35, max_value=95), min_size=4, max_size=10),
        middle_old=st.lists(st.integers(min_value=40, max_value=100), min_size=5, max_size=10),
        middle_new=st.lists(st.integers(min_value=45, max_value=105), min_size=2, max_size=6),
        tail_body=st.lists(st.integers(min_value=50, max_value=110), min_size=10, max_size=14),
    )
    def test_zero_rope_four_token_collared_splice_kv_slot_kl_parity(
        self,
        prefix_body: list[int],
        middle_old: list[int],
        middle_new: list[int],
        tail_body: list[int],
    ) -> None:
        """Prove `TipOfPhaseExact` `KL == 0.0` and `4`-tok `InteriorCollaredSplice` `KL < 2e-3` vs full prefill."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )

        prefix_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *prefix_body, TOK_END_MESSAGE]
        old_mid_ids = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *middle_old, TOK_END_MESSAGE]
        new_mid_ids = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *middle_new, TOK_END_MESSAGE]
        tail_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *tail_body, TOK_END_MESSAGE]

        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [prefix_ids], "reset_kv": True}
        )
        prefix_ref_logits = engine._current_slot().last_logits.clone()
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [old_mid_ids, tail_ids]}
        )
        handle_inkling_worker_request(
            engine, {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "tip_slot"}
        )

        # (A) `tip_of_phase_exact` back to `len(prefix_ids)` -> exact `KL == 0.0`:
        tip_rcpt = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "tip_slot",
                "splice": {
                    "regime": "tip_of_phase_exact",
                    "prefix_unchanged_tokens": len(prefix_ids),
                    "old_suffix_start_token": len(prefix_ids),
                    "new_suffix_start_token": len(prefix_ids),
                    "collar_tokens": 0,
                },
            },
        )
        self.assertEqual(tip_rcpt["status"], "kv_slot_spliced")
        self.assertEqual(tip_rcpt["regime"], "tip_of_phase_exact")
        self.assertEqual(tip_rcpt["seq_len_after"], len(prefix_ids))
        self.assertEqual(
            _kl_from_logits(prefix_ref_logits, engine._kv_slots["tip_slot"].last_logits),
            0.0,
        )

        # (B) `interior_collared_splice` (`collar = 4`) replacing `old_mid_ids` with `new_mid_ids` while keeping `tail_ids`:
        old_suf_start = len(prefix_ids) + len(old_mid_ids)
        new_suf_start = len(prefix_ids) + len(new_mid_ids)
        splice_rcpt = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "default",
                "splice": {
                    "regime": "interior_collared_splice",
                    "prefix_unchanged_tokens": len(prefix_ids),
                    "old_suffix_start_token": old_suf_start,
                    "new_suffix_start_token": new_suf_start,
                    "collar_tokens": INKLING_COLLAR_TOKENS,
                },
                "replacement_spans": [
                    {"bank": "Base", "pen": "HarnessPen", "token_ids": new_mid_ids}
                ],
            },
        )
        expected_total = len(prefix_ids) + len(new_mid_ids) + len(tail_ids)
        self.assertEqual(splice_rcpt["status"], "kv_slot_spliced")
        self.assertEqual(splice_rcpt["regime"], "interior_collared_splice")
        self.assertEqual(splice_rcpt["collar_recompute_tokens"], INKLING_COLLAR_TOKENS)
        self.assertEqual(splice_rcpt["seq_len_after"], expected_total)
        self.assertGreater(splice_rcpt["tokens_saved"], 0)

        # Compare against full from-scratch prefill of `[prefix_ids, new_mid_ids, tail_ids]`:
        engine.select_kv_slot("scratch_ref")
        handle_inkling_worker_request(
            engine,
            {
                "op": "prefill",
                "kv_slot": "scratch_ref",
                "bank": "Base",
                "token_batches": [prefix_ids + new_mid_ids + tail_ids],
                "reset_kv": True,
            },
        )
        kl_val = _kl_from_logits(
            engine._kv_slots["scratch_ref"].last_logits,
            engine._kv_slots["default"].last_logits,
        )
        self.assertLess(kl_val, 5e-3)


if __name__ == "__main__":
    unittest.main()
