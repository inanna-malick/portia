#!/usr/bin/env python3
"""Option-C 4-beat ISA, thinking/payload truncation and token conservation, Beat-3 post-plan opcode
re-sample (`pre_plan_channel`), `TurnBoundarySnapshotStore` (`pin_memory=False`, `4`/`2` caps, evicted
replay fallback), causal-SWA `splice_kv_slot`, cross-role `clone_kv_slot`, and job-scoped `page_inactive_slots`."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest import mock
import unittest

from hypothesis import Phase, given, settings
from hypothesis import strategies as st
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.batching.http_daemon import InklingHttpDaemon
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
    TOK_MESSAGE_SYSTEM,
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
    compute_token_pair_prefix_sha256,
    crop_tip_exact,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from tests.inkling.fixtures import (  # noqa: E402
    assert_all_snapshot_tensors_on_cpu,
    assert_cache_ring_and_conv_bounds,
    fresh_mini_engine,
    http_post_json,
    kl_from_logits,
    max_cache_and_conv_diff,
    verify_option_c_pen_schedule,
)
from worker_common.banks import EXO_13_CHANNELS, canonical_manifest_bank  # noqa: E402
from worker_common.grammar import GrammarCache  # noqa: E402


class InklingOptionCSnapshotsAndSlotsTests(unittest.TestCase):
    def test_settled_thinking_budget_abort_rolls_back_only_its_lane(self) -> None:
        _, _, engine = fresh_mini_engine()
        prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 45, 46, 47, TOK_END_MESSAGE]
        token = engine.plain_codec.encode_plain("x")[0]
        hdr = "\n\n## Read Plan\n"
        branch = {
            "channel": "read", "payload_grammar": {"LarkGrammar": 'start: "ok"'},
            "max_payload_tokens": 4,
            "plan_gear_shift": {"plan_bank": "Base", "section_header_markdown": hdr, "max_plan_tokens": 2},
        }
        specs = []
        for seed in range(4):
            slot = str(seed)
            handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": slot, "bank": "Base",
                                                   "token_batches": [prefix], "reset_kv": True})
            specs.append({"kv_slot": slot, "effort": 900, "branches": [branch],
                          "max_orient_thinking_tokens": 1, "sampling": {"seed": seed}})
        missing_effort = dict(specs[0])
        del missing_effort["effort"]
        with self.assertRaisesRegex(ValueError, "requires explicit effort"):
            handle_inkling_worker_request(engine, {"op": "generate_span", **missing_effort})
        self.assertEqual(engine._kv_slots["0"].session_token_ids, prefix)
        specs[2]["thinking_budget_policy"] = "force_close_at_budget"
        # Lanes 0 and 2 sample an accepting plain token on the last orient draw.
        # Lane 1 closes orient naturally then exhausts its plan. Lane 3 is the reference.
        draws = {0: [token], 1: [TOK_END_MESSAGE, token, token], 2: [token]}
        def choose(logits, *, generator, **kwargs):
            queue = draws[generator.initial_seed()]
            picked = queue.pop(0) if queue else TOK_END_MESSAGE
            self.assertTrue(torch.isfinite(logits[picked]))
            return picked

        with mock.patch.object(engine, "_sample_from_logits", side_effect=choose):
            result = handle_inkling_worker_request(engine, {"op": "generate_span_batch", "specs": specs[:3]})
        self.assertEqual(result["status"], "generated_span_batch_partial")
        orient, plan, good = result["outcomes"]
        self.assertEqual(orient, {"outcome": "thinking_budget_aborted", "slot_id": "0", "phase": "ThinkingBody", "budget": 1})
        self.assertEqual(plan, {"outcome": "thinking_budget_aborted", "slot_id": "1", "phase": "PlanBody", "budget": 2})
        ref = engine._kv_slots["3"]
        for slot in ["0", "1"]:
            recovered = engine._kv_slots[slot]
            self.assertEqual(recovered.session_token_ids, prefix)
            self.assertEqual(max_cache_and_conv_diff(recovered.cache, ref.cache), (0.0, 0.0))
            self.assertTrue(torch.equal(recovered.last_logits, ref.last_logits))
        self.assertEqual(good["outcome"], "committed")
        self.assertEqual(good["output"]["raw_payload"], "ok")
        self.assertTrue(good["output"]["thinking_budget_forced"])
        self.assertNotIn("plan_section_md", good["output"])

        daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, coalesce_window_s=0.0)
        daemon.start_background()
        try:
            draws[0] = [token]
            with mock.patch.object(engine, "_sample_from_logits", side_effect=choose):
                failed = http_post_json(daemon.url, {"op": "generate_span", **specs[0]})
                self.assertEqual(failed["status"], "thinking_budget_aborted")
                self.assertEqual(engine._kv_slots["0"].session_token_ids, prefix)
                draws[0] = [token]
                retry = http_post_json(daemon.url, {
                    "op": "generate_span", **specs[0], "thinking_budget_policy": "force_close_at_budget",
                })
                self.assertEqual(retry["status"], "generated_span")
                self.assertTrue(retry["thinking_budget_forced"])
        finally:
            daemon.close()

    def test_markdown_mask_in_scalar_and_batched_orient_and_plan(self) -> None:
        from inkling_worker.batching.step_batcher.lookahead import MARKDOWN_DOC_LARK

        _, _, engine = fresh_mini_engine()
        encode = engine.plain_codec.encode_plain
        for text in ["", "free prose", "# a\n## [key] section", "```rs\n# inside code\n```", "a\nNext: read"]:
            matcher = engine.grammar_cache.acquire_matcher(MARKDOWN_DOC_LARK)
            self.assertTrue(matcher.consume_tokens(encode(text)), text)
            self.assertTrue(matcher.is_accepting(), text)
        for text in ["## ", "####### bad", "```rs\nopen", "a\x00b"]:
            matcher = engine.grammar_cache.acquire_matcher(MARKDOWN_DOC_LARK)
            self.assertFalse(matcher.consume_tokens(encode(text)) and matcher.is_accepting(), text)

        header = "\n\n## Read Plan\n"
        branch = {"channel": "read", "payload_bank": "Base",
                  "payload_grammar": {"LarkGrammar": 'start: "ok"'}, "max_payload_tokens": 4,
                  "plan_gear_shift": {"plan_bank": "Base", "section_header_markdown": header,
                                      "arm_visit41_deflator": False, "max_plan_tokens": 6}}
        # The raw model scores are immaterial. Assert against the *masked* logits
        # the worker hands to its sampler, then choose a legal requested token.
        plan = "## B"
        control = encode("\x00")[0]
        for batched in [False, True]:
            lane_text = {31: "# A", 47: "x", 61: "#"} if batched else {31: "# A"}
            specs, samples = [], {}
            for seed, orient in lane_text.items():
                slot = f"md_{batched}_{seed}"
                handle_inkling_worker_request(engine, {"op": "prefill", "bank": "Base", "kv_slot": slot,
                    "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, TOK_END_MESSAGE]], "reset_kv": True})
                specs.append({"kv_slot": slot, "effort": 990, "thinking_budget_policy": "force_close_at_budget", "max_orient_thinking_tokens": 1 if orient == "#" else 6, "branches": [branch],
                              "open_thinking_envelope": True, "sampling": {"temperature": 0.0, "seed": seed}})
                samples[seed] = []
                for body in ([orient] if orient == "#" else [orient, plan]):
                    for pos, token in enumerate(encode(body)):
                        prefix = body[:pos]
                        complete = not prefix.startswith("#") or bool(prefix.strip("# "))
                        samples[seed].append((token, complete))
                    if orient != "#":
                        samples[seed].append((TOK_END_MESSAGE, True))

            def choose(logits, *, generator, **kwargs):
                queue = samples[generator.initial_seed()]
                if not queue:  # payload's literal was fast-forwarded
                    self.assertTrue(torch.isfinite(logits[TOK_END_MESSAGE]))
                    return TOK_END_MESSAGE
                token, end_allowed = queue.pop(0)
                self.assertEqual(bool(torch.isfinite(logits[TOK_END_MESSAGE])), end_allowed)
                self.assertFalse(torch.isfinite(logits[control]))
                self.assertFalse(torch.isfinite(logits[EXO_CHANNEL_TOKEN_IDS["read"]]))
                self.assertTrue(torch.isfinite(logits[token]))
                return token

            with mock.patch.object(engine, "_sample_from_logits", side_effect=choose):
                if batched:
                    outputs = handle_inkling_worker_request(engine, {"op": "generate_span_batch", "specs": specs})["outputs"]
                else:
                    outputs = [handle_inkling_worker_request(engine, {"op": "generate_span", **specs[0]})]
            self.assertTrue(all(not q for q in samples.values()))
            for out, orient in zip(outputs, lane_text.values(), strict=True):
                self.assertEqual(out["orient_thinking_md"], orient)
                self.assertEqual(out.get("plan_section_md"), None if orient == "#" else header + plan)
                self.assertEqual(out["raw_payload"], "ok")
                self.assertEqual(out["thinking_truncated"], orient == "#")
                verify_option_c_pen_schedule(out["spans"])

    def test_isa_sampler_single_sync_empty_guard_crop_tip_and_ff_endoftext_strip(self) -> None:
        self.assertEqual(len(EXO_CHANNEL_TOKEN_STRINGS), 13)
        self.assertEqual(set(EXO_13_CHANNELS), set(EXO_CHANNEL_TOKEN_IDS.keys()))
        self.assertEqual(TOK_MESSAGE_CHILD, 200_042)
        self.assertEqual(TOK_MESSAGE_PARENT, 200_044)
        self.assertEqual(TOK_IMAGE_PLACEHOLDER, 200_054)
        self.assertNotIn("broadcast_peer", EXO_CHANNEL_TOKEN_IDS)
        with self.assertRaises(ValueError):
            canonical_manifest_bank("ExoPayload:broadcast_peer")

        _, _, engine = fresh_mini_engine()
        wire = "<|message_parent|><|content_text|>Task<|end_message|><|message_child|><|content_text|>Ok <|message_peer|><|end_message|>"
        tids = tokenize_tml_v0_wire_text(wire, engine.plain_codec)
        self.assertEqual(tids[0], TOK_MESSAGE_PARENT)
        self.assertIn(TOK_MESSAGE_CHILD, tids)
        self.assertNotIn(TOK_IMAGE_PLACEHOLDER, tids)

        logits = torch.full((200_058,), -20.0, dtype=torch.float32)
        logits[50], logits[51], logits[52] = 5.0, 4.35, 0.2
        g1 = torch.Generator(device="cpu").manual_seed(12345)
        g2 = torch.Generator(device="cpu").manual_seed(12345)
        seq1 = [engine._sample_from_logits(logits, temperature=1.0, min_p=0.02, generator=g1) for _ in range(32)]
        seq2 = [engine._sample_from_logits(logits, temperature=1.0, min_p=0.02, generator=g2) for _ in range(32)]
        self.assertEqual(seq1, seq2)
        self.assertEqual(set(seq1), {50, 51})
        self.assertEqual(engine._sample_from_logits(logits, temperature=0.0, min_p=0.02, generator=g1), 50)

        # Single-sync `empty_error` guard must safely reject all-`-inf` logits at both T=0.0 and T=1.0:
        all_neg_inf = torch.full((200_058,), float("-inf"), dtype=torch.float32)
        for temp in (0.0, 1.0):
            with self.assertRaisesRegex(RuntimeError, "No legal payload"):
                engine._sample_from_logits(
                    all_neg_inf,
                    temperature=temp,
                    min_p=0.02,
                    empty_error="No legal payload tokens remain under payload_grammar",
                )

        # `crop_tip_exact(2)` across SWA=8 ring boundary (`14 -> 16 -> crop(2) -> 14`):
        long_prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *[40 + i for i in range(11)], TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [long_prefix], "reset_kv": True}
        )
        slot = engine._current_slot()
        ckpt = capture_tip_crop_checkpoint(slot, max_crop_tokens=2, topology=engine.topology)
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "OrientTrunk", "token_batches": [[TOK_END_MESSAGE, TOK_MESSAGE_MODEL]]}
        )
        crop_tip_exact(slot, 2, ckpt, topology=engine.topology)
        handle_inkling_worker_request(
            engine, {"op": "prefill", "kv_slot": "ref_uncropped", "bank": "Base", "token_batches": [long_prefix], "reset_kv": True}
        )
        handle_inkling_worker_request(engine, {"op": "consume_token", "kv_slot": "default", "bank": "Base", "token_id": 77})
        handle_inkling_worker_request(engine, {"op": "consume_token", "kv_slot": "ref_uncropped", "bank": "Base", "token_id": 77})
        self.assertEqual(kl_from_logits(engine._kv_slots["ref_uncropped"].last_logits, slot.last_logits), 0.0)

        # Alpha #3: `matcher.compute_ff_tokens()` appending `<|endoftext|>` (`>= natural_vocab_limit`) tail
        # must strip `<|endoftext|>` and still fast-forward the forced prefix tokens in one chunk:
        real_matcher = engine.grammar_cache.acquire_matcher({"kind": "lark_grammar", "spec": r'start: "{\"ok\":1}"'})
        assert real_matcher is not None
        real_ff = [int(t) for t in real_matcher.compute_ff_tokens() if int(t) < engine.natural_vocab_limit]
        self.assertGreater(len(real_ff), 1)
        wrapped_matcher = mock.MagicMock(wraps=real_matcher)
        ff_calls = 0

        def _ff_with_eot() -> list[int]:
            nonlocal ff_calls
            ff_calls += 1
            return [*real_ff, 200_000] if ff_calls == 1 else []

        wrapped_matcher.compute_ff_tokens = _ff_with_eot
        with mock.patch.object(GrammarCache, "acquire_matcher", return_value=wrapped_matcher):
            ff_resp = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "open_thinking_envelope": False,
                    "sampling": {"temperature": 0.0, "seed": 3},
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "branches": [
                        {
                            "channel": "rg",
                            "payload_bank": "Base",
                            "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"ok\":1}"'},
                            "max_payload_tokens": 24,
                        }
                    ],
                },
            )
        self.assertEqual(ff_resp["raw_payload"], '{"ok":1}')
        self.assertFalse(ff_resp["payload_truncated"])
        wrapped_matcher.consume_tokens.assert_called_once_with(real_ff)

    def test_thinking_and_payload_truncation_preserve_turn_tokens(self) -> None:
        """Exercise all four truncation combinations and the orient limit across a completed plan."""
        model, _, engine = fresh_mini_engine()
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, 44, TOK_END_MESSAGE]
        long_lark = r'start: "{\"alpha\":\"abcdefghij\",\"beta\":\"klmnopqrst\"}"'

        text_token, = engine.plain_codec.encode_plain("A")
        orig_end_row = model.lm_head.weight[TOK_END_MESSAGE].detach().clone()
        orig_tok_row = model.lm_head.weight[text_token].detach().clone()
        try:
            for force_think_trunc in (False, True):
                for force_pay_trunc in (False, True):
                    with self.subTest(
                        thinking_truncated=force_think_trunc,
                        payload_truncated=force_pay_trunc,
                    ):
                        handle_inkling_worker_request(
                            engine,
                            {
                                "op": "prefill",
                                "kv_slot": "rc1_slot",
                                "bank": "Base",
                                "token_batches": [prompt_ids],
                                "reset_kv": True,
                            },
                        )
                        seq_before = int(engine._kv_slots["rc1_slot"].cache.get_seq_length())
                        with torch.no_grad():
                            if force_think_trunc:
                                model.lm_head.weight[TOK_END_MESSAGE].fill_(-100.0)
                                model.lm_head.weight[text_token].fill_(50.0)
                            else:
                                model.lm_head.weight[TOK_END_MESSAGE].fill_(50.0)
                                model.lm_head.weight[text_token].copy_(orig_tok_row)

                        out = handle_inkling_worker_request(
                            engine,
                            {
                                "op": "generate_span",
                                "kv_slot": "rc1_slot",
                                "role_stance_bank": "Base",
                                "orient_bank": "OrientTrunk",
                                "open_thinking_envelope": True,
                                "effort": 990,
                                "thinking_budget_policy": "force_close_at_budget",
                                "max_orient_thinking_tokens": 3,
                                "sampling": {"temperature": 0.0, "seed": 11},
                                "branches": [
                                    {
                                        "channel": "rg",
                                        "plan_gear_shift": None,
                                        "payload_bank": "ExoPayload:rg",
                                        "payload_grammar": {"kind": "lark_grammar", "spec": long_lark},
                                        "max_payload_tokens": 2 if force_pay_trunc else 64,
                                    }
                                ],
                            },
                        )
                        self.assertEqual(out["status"], "generated_span")
                        self.assertEqual(out["thinking_truncated"], force_think_trunc)
                        self.assertEqual(out["payload_truncated"], force_pay_trunc)
                        verify_option_c_pen_schedule(out["spans"])

                        slot = engine._kv_slots["rc1_slot"]
                        turn_ids = [tid for sp in out["spans"] for tid in sp["token_ids"]]
                        self.assertEqual(out["seq_len_after"] - seq_before, len(turn_ids))
                        self.assertEqual(slot.session_token_ids, prompt_ids + turn_ids)
                        self.assertEqual(out["spans"][0]["token_ids"], [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING])
                        thinking_spans = [sp for sp in out["spans"] if sp["phase"] == "ThinkingBody"]
                        self.assertEqual("".join(sp["text"] for sp in thinking_spans), out["orient_thinking_md"])
                        thinking_width = sum(len(sp["token_ids"]) for sp in thinking_spans)
                        self.assertEqual(thinking_width == 3, force_think_trunc)
                        if force_pay_trunc:
                            self.assertEqual(
                                out["spans"][-1]["token_ids"],
                                [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING],
                            )

            # Even an accepting orient prefix at its cap must skip a tentative plan.
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "alpha3_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True},
            )
            call_idx = 0
            orig_sample = engine._sample_from_logits

            def _scripted_sample(logits_1d: torch.Tensor, **kwargs: object) -> int:
                nonlocal call_idx
                call_idx += 1
                # Calls 1..2: Beat-1 orient tokens != TOK_END_MESSAGE -> orient_truncated = True
                if call_idx in (1, 2):
                    return text_token
                # The payload literal fast-forwards after the forced handoff.
                if call_idx == 3:
                    return TOK_END_MESSAGE
                return orig_sample(logits_1d, **kwargs)

            with torch.no_grad():
                model.lm_head.weight[TOK_END_MESSAGE].copy_(orig_end_row)
                model.lm_head.weight[text_token].copy_(orig_tok_row)
            with mock.patch.object(engine, "_sample_from_logits", side_effect=_scripted_sample):
                out_a3 = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": "alpha3_slot",
                        "open_thinking_envelope": True,
                        "effort": 990,
                        "thinking_budget_policy": "force_close_at_budget",
                        "max_orient_thinking_tokens": 2,
                        "sampling": {"temperature": 0.0, "seed": 7},
                        "branches": [
                            {
                                "channel": "fold",
                                "plan_gear_shift": {
                                    "plan_bank": "ExoPlan:fold",
                                    "section_header_markdown": "\n## Fold Plan\n",
                                    "max_plan_tokens": 4,
                                    "arm_visit41_deflator": False,
                                },
                                "payload_bank": "ExoPayload:fold",
                                "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"s\":1}"'},
                                "max_payload_tokens": 24,
                            }
                        ],
                    },
                )
            self.assertTrue(out_a3["thinking_budget_forced"])
            self.assertNotIn("plan_section_md", out_a3)
            self.assertEqual([sp["phase"] for sp in out_a3["spans"] if sp["thinking_budget_forced"]], ["PostThinkingPrefill"])
            self.assertEqual(
                [sp["token_ids"] for sp in out_a3["spans"] if sp["phase"] == "ThinkingBody"],
                [[text_token, text_token]],
            )
        finally:
            with torch.no_grad():
                model.lm_head.weight[TOK_END_MESSAGE].copy_(orig_end_row)
                model.lm_head.weight[text_token].copy_(orig_tok_row)

    def test_root_cause_2_post_plan_opcode_resample_pivot_and_pre_plan_channel(self) -> None:
        """Root Cause 2: When Beat-2 tentatively picks `edit` (`plan_gear_shift != None`) and Beat-3
        plan thoughts shift post-plan `slot.last_logits` to favor `read`, Beat-3 re-samples `chosen_branch = read`,
        executes Beat-4 under `read`'s grammar/bank, emits `pre_plan_channel = 'edit'`, and preserves `< 1e-5` KV parity."""
        alt = [0.35 if i % 2 == 0 else -0.35 for i in range(64)]
        cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 4,
            "banks": {
                "ExoPlan:edit": {
                    "17@2": [{"slot_lo": 32, "slot_hi": 33, "w_gate": [alt], "w_up": [[0.3] * 64], "w_down": [[0.15] for _ in range(64)]}]
                },
                "ExoPayload:read": {
                    "17@2": [{"slot_lo": 33, "slot_hi": 34, "w_gate": [[-x for x in alt]], "w_up": [[0.3] * 64], "w_down": [[0.12] for _ in range(64)]}]
                },
            },
        }
        model, _, engine = fresh_mini_engine(cartridge_bundle=cart)
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 45, 46, 47, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine, {"op": "prefill", "kv_slot": "pivot_slot", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
        )

        tok_edit = EXO_CHANNEL_TOKEN_IDS["edit"]
        tok_read = EXO_CHANNEL_TOKEN_IDS["read"]
        orig_sample = engine._sample_from_logits
        branch_sample_count = 0

        def _pivot_sample(logits_1d: torch.Tensor, **kwargs: object) -> int:
            nonlocal branch_sample_count
            if torch.isfinite(logits_1d[tok_edit]) and torch.isfinite(logits_1d[tok_read]) and not torch.isfinite(logits_1d[40]):
                branch_sample_count += 1
                # Beat 2 tentative opcode = edit; post-Beat-3 re-sampled opcode = read!
                return tok_edit if branch_sample_count == 1 else tok_read
            if branch_sample_count == 0:
                return TOK_END_MESSAGE
            return orig_sample(logits_1d, **kwargs)

        with mock.patch.object(engine, "_sample_from_logits", side_effect=_pivot_sample):
            out = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "pivot_slot",
                    "role_stance_bank": "Base",
                    "orient_bank": "OrientTrunk",
                    "open_thinking_envelope": True,
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "max_orient_thinking_tokens": 2,
                    "sampling": {"temperature": 0.0, "seed": 29},
                    "branches": [
                        {
                            "channel": "edit",
                            "plan_gear_shift": {
                                "plan_bank": "ExoPlan:edit",
                                "section_header_markdown": "\n\n## Edit Plan\n",
                                "max_plan_tokens": 2,
                                "arm_visit41_deflator": False,
                            },
                            "payload_bank": "ExoPayload:edit",
                            "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"edit_target\":\"x.rs\"}"'},
                            "max_payload_tokens": 24,
                        },
                        {
                            "channel": "read",
                            "plan_gear_shift": None,
                            "payload_bank": "ExoPayload:read",
                            "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"read_path\":\"lib.rs\"}"'},
                            "max_payload_tokens": 24,
                        },
                    ],
                },
            )

        self.assertEqual(branch_sample_count, 2)
        self.assertEqual(out["channel"], "read")
        self.assertEqual(out["pre_plan_channel"], "edit")
        self.assertEqual(out["raw_payload"], '{"read_path":"lib.rs"}')
        self.assertTrue(out["plan_section_md"].startswith("\n\n## Edit Plan\n"))
        verify_option_c_pen_schedule(out["spans"])

        mode_sp = next(sp for sp in out["spans"] if sp["phase"] == "ModeLabel")
        self.assertEqual(mode_sp["token_ids"], [tok_read])
        plan_hdr_sp = next(sp for sp in out["spans"] if sp["phase"] == "PostModePrefill")
        self.assertEqual(plan_hdr_sp["consumer_bank"], "ExoPlan:edit")
        pay_sp = next(sp for sp in out["spans"] if sp["phase"] == "PayloadBody")
        self.assertEqual(pay_sp["consumer_bank"], "ExoPayload:read")

        # Verify post-turn KV matches fresh coalesced span prefill to < 1e-5:
        handle_inkling_worker_request(
            engine, {"op": "prefill", "kv_slot": "pivot_ref", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
        )
        for sp in out["spans"]:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "pivot_ref", "bank": sp["consumer_bank"], "token_batches": [sp["token_ids"]]},
            )
        diff = float((engine._kv_slots["pivot_slot"].last_logits - engine._kv_slots["pivot_ref"].last_logits).abs().max().item())
        self.assertLess(diff, 1e-5)

    def test_alpha1_snapshot_caps_pageable_cpu_and_beta1_evicted_replay_fallback(self) -> None:
        """Alpha #1 + Beta #1 + Oracle 4: Verify `pin_memory=False` (`0` pinned tensors), `max_snapshots=4` /
        `auto_snapshots=2`, `0` child snapshot cloning, `< 1e-6` snapshot replay parity, and graceful
        `replay_from_snapshot` prefix-recompute fallback when an older snapshot was LRU-evicted after `> 6` turns."""
        _, _, engine = fresh_mini_engine()
        slot = engine._kv_slots["default"]
        self.assertEqual(slot.snapshots.max_snapshots, 4)
        self.assertEqual(slot.auto_snapshots.max_snapshots, 2)
        self.assertFalse(slot.snapshots.pin_memory)
        self.assertFalse(slot.auto_snapshots.pin_memory)

        eff_sys = [TOK_MESSAGE_SYSTEM, TOK_CONTENT_TEXT, *engine.plain_codec.encode_plain("Thinking effort level: 0.9"), TOK_END_MESSAGE]
        p0 = [*eff_sys, TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, TOK_END_MESSAGE]
        handle_inkling_worker_request(engine, {"op": "prefill", "bank": "Base", "token_batches": [p0], "reset_kv": True})
        snap_t0 = slot.snapshots.save_snapshot("snap_turn_0", slot)
        ref_logits_t0 = slot.last_logits.detach().clone()
        self.assertGreater(assert_all_snapshot_tensors_on_cpu(snap_t0), 48)
        assert_cache_ring_and_conv_bounds(self, slot.cache, swa_limit=8)

        # [P0-1]: Same-role `clone_kv_slot` / `clone_kv_slot_with_role` retains compatible prefix
        # snapshots (`snap.seq_len <= len(fresh_child.session_token_ids)`) on CPU RAM while omitting
        # incompatible future/diverged snapshots:
        incompat_snap = slot.snapshots.capture_detached_snapshot(slot, omit_kv=True)
        incompat_snap.snapshot_id = "snap_future_incompat"
        incompat_snap.seq_len = len(p0) + 5
        incompat_snap.session_token_ids = (*p0, 91, 92, 93, 94, 95)
        incompat_snap.session_token_banks = tuple(["Base"] * (len(p0) + 5))
        slot.snapshots._snapshots["snap_future_incompat"] = incompat_snap

        handle_inkling_worker_request(
            engine, {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "child_fork"}
        )
        self.assertIn("snap_turn_0", engine._kv_slots["child_fork"].snapshots)
        self.assertNotIn("snap_future_incompat", engine._kv_slots["child_fork"].snapshots)
        self.assertGreaterEqual(len(engine._kv_slots["child_fork"].auto_snapshots), 1)
        self.assertGreater(
            assert_all_snapshot_tensors_on_cpu(engine._kv_slots["child_fork"].snapshots.get("snap_turn_0")),
            48,
        )
        del slot.snapshots._snapshots["snap_future_incompat"]

        # Advance 6 more turns saving `snap_turn_1 .. snap_turn_6` so `snap_turn_0` is evicted from `max_snapshots=4` on parent,
        # while `child_fork` STILL holds its warm `"snap_turn_0"` copy!
        for turn_i in range(1, 7):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "bank": "Base", "token_batches": [[50 + turn_i, 60 + turn_i, TOK_END_MESSAGE]], "reset_kv": False},
            )
            slot.snapshots.save_snapshot(f"snap_turn_{turn_i}", slot)
        self.assertLessEqual(len(slot.snapshots), 4)
        self.assertLessEqual(len(slot.auto_snapshots), 2)
        self.assertNotIn("snap_turn_0", slot.snapshots)
        self.assertIn("snap_turn_0", engine._kv_slots["child_fork"].snapshots)
        child_warm_rep = handle_inkling_worker_request(
            engine,
            {
                "op": "replay_from_snapshot",
                "kv_slot": "child_fork",
                "snapshot_id": "snap_turn_0",
                "prefix_unchanged_tokens": len(p0),
                "suffix_spans": [],
            },
        )
        self.assertEqual(child_warm_rep["prefix_unchanged_tokens"], len(p0))
        self.assertLess(
            float((engine._kv_slots["child_fork"].last_logits - ref_logits_t0).abs().max().item()),
            1e-6,
        )

        # [R-2b]: Unverified `replay_from_snapshot` to evicted `"snap_turn_0"` (no `expected_prefix_sha256`)
        # MUST raise `snapshot_evicted_or_prefix_diverged` rather than trusting `len(session_token_ids)` alone!
        suffix_tokens = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 71, 72, TOK_END_MESSAGE]
        with self.assertRaisesRegex(ValueError, "snapshot_evicted_or_prefix_diverged"):
            handle_inkling_worker_request(
                engine,
                {
                    "op": "replay_from_snapshot",
                    "kv_slot": "default",
                    "snapshot_id": "snap_turn_0",
                    "prefix_unchanged_tokens": len(p0),
                    "suffix_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": suffix_tokens}],
                },
            )

        # With matching `expected_prefix_sha256`, evicted `"snap_turn_0"` recomputes cleanly (`KL == 0.0`):
        p0_sha = compute_token_pair_prefix_sha256([("Base", t) for t in p0])
        rep = handle_inkling_worker_request(
            engine,
            {
                "op": "replay_from_snapshot",
                "kv_slot": "default",
                "snapshot_id": "snap_turn_0",
                "prefix_unchanged_tokens": len(p0),
                "expected_prefix_sha256": p0_sha,
                "suffix_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": suffix_tokens}],
            },
        )
        self.assertEqual(rep["status"], "replayed_from_snapshot")
        self.assertEqual(rep["prefix_unchanged_tokens"], len(p0))
        self.assertEqual(rep["seq_len_after"], len(p0) + len(suffix_tokens))

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "clean_ref", "bank": "Base", "token_batches": [[*p0, *suffix_tokens]], "reset_kv": True},
        )
        self.assertLess(
            float((slot.last_logits - engine._kv_slots["clean_ref"].last_logits).abs().max().item()),
            1e-6,
        )

        # Exact restore to `len(p0)` with matching `expected_prefix_sha256` and empty `suffix_spans` recovers `ref_logits_t0`:
        handle_inkling_worker_request(
            engine,
            {
                "op": "replay_from_snapshot",
                "kv_slot": "default",
                "snapshot_id": "snap_turn_0",
                "prefix_unchanged_tokens": len(p0),
                "expected_prefix_sha256": p0_sha,
                "suffix_spans": [],
            },
        )
        self.assertLess(float((slot.last_logits - ref_logits_t0).abs().max().item()), 1e-6)

    @settings(max_examples=6, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
    @given(
        prefix_body=st.lists(st.integers(min_value=35, max_value=95), min_size=4, max_size=8),
        middle_old=st.lists(st.integers(min_value=40, max_value=100), min_size=4, max_size=8),
        middle_new=st.lists(st.integers(min_value=45, max_value=105), min_size=2, max_size=6),
        tail_body=st.lists(st.integers(min_value=50, max_value=110), min_size=10, max_size=40),
    )
    def test_splice_kv_slot_tip_replacement_spans_and_causal_swa_cone_isolation(
        self,
        prefix_body: list[int],
        middle_old: list[int],
        middle_new: list[int],
        tail_body: list[int],
    ) -> None:
        """Verify `tip_of_phase_exact` forwards non-empty `replacement_spans` (`KL == 0.0` & exact
        `seq_len_after`) and `interior_collared_splice` gates `old_swa_tail` reuse on `4 * sliding_window_size`."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(model, hf_tok, ll_tokenizer=ll_tok, use_compile=False)

        prefix_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *prefix_body, TOK_END_MESSAGE]
        old_mid_ids = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *middle_old, TOK_END_MESSAGE]
        new_mid_ids = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *middle_new, TOK_END_MESSAGE]
        tail_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *tail_body, TOK_END_MESSAGE]

        handle_inkling_worker_request(engine, {"op": "prefill", "bank": "Base", "token_batches": [prefix_ids], "reset_kv": True})
        handle_inkling_worker_request(engine, {"op": "prefill", "bank": "Base", "token_batches": [old_mid_ids, tail_ids]})
        handle_inkling_worker_request(engine, {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": "tip_slot"})

        # (A) `tip_of_phase_exact` WITH non-empty `replacement_spans` (e.g. `Fold` `keep_last_turns(0)` + summary):
        tip_rcpt = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "tip_slot",
                "splice": {
                    "regime": "tip_of_phase_exact",
                    "prefix_unchanged_tokens": len(prefix_ids),
                    "old_suffix_start_token": len(prefix_ids) + len(old_mid_ids) + len(tail_ids),
                    "new_suffix_start_token": len(prefix_ids) + len(new_mid_ids),
                    "collar_tokens": 0,
                },
                "replacement_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": new_mid_ids}],
            },
        )
        self.assertEqual(tip_rcpt["seq_len_after"], len(prefix_ids) + len(new_mid_ids))
        self.assertEqual(len(engine._kv_slots["tip_slot"].session_token_ids), len(prefix_ids) + len(new_mid_ids))
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "tip_ref", "bank": "Base", "token_batches": [prefix_ids + new_mid_ids], "reset_kv": True},
        )
        self.assertLess(
            kl_from_logits(engine._kv_slots["tip_ref"].last_logits, engine._kv_slots["tip_slot"].last_logits),
            1e-6,
        )

        # (B) `interior_collared_splice` (`collar = 4`) across both short (`<= 4*W`) and long (`> 4*W`) tails:
        splice_rcpt = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "default",
                "splice": {
                    "regime": "interior_collared_splice",
                    "prefix_unchanged_tokens": len(prefix_ids),
                    "old_suffix_start_token": len(prefix_ids) + len(old_mid_ids),
                    "new_suffix_start_token": len(prefix_ids) + len(new_mid_ids),
                    "collar_tokens": INKLING_COLLAR_TOKENS,
                },
                "replacement_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": new_mid_ids}],
            },
        )
        expected_total = len(prefix_ids) + len(new_mid_ids) + len(tail_ids)
        self.assertEqual(splice_rcpt["seq_len_after"], expected_total)
        self.assertGreater(splice_rcpt["tokens_saved"], 0)
        if len(tail_ids) <= 4 * int(engine.text_config.sliding_window_size):
            self.assertEqual(splice_rcpt["tokens_saved"], len(prefix_ids))

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "scratch_ref", "bank": "Base", "token_batches": [prefix_ids + new_mid_ids + tail_ids], "reset_kv": True},
        )
        self.assertLess(
            kl_from_logits(engine._kv_slots["scratch_ref"].last_logits, engine._kv_slots["default"].last_logits),
            1e-5,
        )

    def test_gamma3_cross_role_clone_identical_weights_skip_and_beta2_job_scoped_paging(self) -> None:
        """Gamma #3 + Beta #2: Verify `clone_kv_slot` skips reprefill (`reprefilled == False`) when
        switching `ExoRole:*` banks with identical/empty weights even when `reprefill_spans` is passed,
        reprefills (`reprefilled == True`, `< 1e-6` diff) when weights differ, and `page_inactive_slots`
        isolates `<job_prefix>_` slots under `--jobs > 1`."""
        alt_pos = [0.6 if j % 2 == 0 else -0.6 for j in range(64)]
        alt_neg = [-x for x in alt_pos]
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 6,
            "banks": {
                "ExoRole:coordinator": {
                    "11": [{"slot_lo": 32, "slot_hi": 34, "w_gate": [alt_pos, alt_neg], "w_up": [[0.5] * 64] * 2, "w_down": [[0.35, 0.35] for _ in range(64)]}]
                },
                "ExoRole:reviewer": {
                    "11": [{"slot_lo": 32, "slot_hi": 34, "w_gate": [alt_pos, alt_neg], "w_up": [[0.5] * 64] * 2, "w_down": [[0.35, 0.35] for _ in range(64)]}]
                },
                "ExoRole:implementer": {
                    "14": [{"slot_lo": 34, "slot_hi": 36, "w_gate": [alt_pos, alt_neg], "w_up": [[0.5] * 64] * 2, "w_down": [[-0.35, -0.35] for _ in range(64)]}]
                },
            },
        }
        _, _, engine = fresh_mini_engine(cartridge_bundle=cart_bundle)
        sys_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, TOK_END_MESSAGE]
        role_ids = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 50, 51, 52, TOK_END_MESSAGE]
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "job0_root", "bank": "Base", "token_batches": [sys_ids], "reset_kv": True})
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "job0_root", "bank": "ExoRole:coordinator", "token_batches": [role_ids]})

        # Gamma #3: `ExoRole:coordinator -> ExoRole:reviewer` have identical weights AND `reprefill_spans`
        # matches `session_token_ids` (`boot_cached_clone_child` pattern) -> fast O(1) clone (`reprefilled == False`)!
        c_ident = handle_inkling_worker_request(
            engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "job0_root",
                "dst_kv_slot": "job0_reviewer",
                "dst_role_bank": "ExoRole:reviewer",
                "reprefill_spans": [
                    {"bank": "Base", "pen": "HarnessPen", "token_ids": sys_ids},
                    {"bank": "ExoRole:coordinator", "pen": "PayloadPen", "token_ids": role_ids},
                ],
            },
        )
        self.assertFalse(c_ident["reprefilled"])
        self.assertEqual(engine._kv_slots["job0_reviewer"].role_bank, "ExoRole:reviewer")
        self.assertTrue(torch.equal(engine._kv_slots["job0_root"].last_logits, engine._kv_slots["job0_reviewer"].last_logits))

        # Distinct weights `ExoRole:coordinator -> ExoRole:implementer`: `reprefilled == True` & `< 1e-6` KV coherence:
        c_diff = handle_inkling_worker_request(
            engine,
            {
                "op": "clone_kv_slot",
                "src_kv_slot": "job0_root",
                "dst_kv_slot": "job1_impl",
                "dst_role_bank": "ExoRole:implementer",
                "reprefill_spans": [
                    {"bank": "Base", "pen": "HarnessPen", "token_ids": sys_ids},
                    {"bank": "ExoRole:coordinator", "pen": "PayloadPen", "token_ids": role_ids},
                ],
            },
        )
        self.assertTrue(c_diff["reprefilled"])
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "fresh_impl", "bank": "Base", "token_batches": [sys_ids], "reset_kv": True})
        handle_inkling_worker_request(engine, {"op": "prefill", "kv_slot": "fresh_impl", "bank": "ExoRole:implementer", "token_batches": [role_ids]})
        kv_d, conv_d = max_cache_and_conv_diff(engine._kv_slots["job1_impl"].cache, engine._kv_slots["fresh_impl"].cache)
        self.assertLess(kv_d, 1e-6)
        self.assertLess(conv_d, 1e-6)

        # Beta #2: Job 0 calling `page_inactive_slots(["job0_root"])` pages ONLY `job0_reviewer`,
        # leaving sibling job `"job1_impl"` untouched and resident on GPU!
        paged = handle_inkling_worker_request(
            engine,
            {"op": "page_inactive_slots", "active_kv_slots": ["job0_root"]},
        )
        self.assertEqual(paged["paged_to_cpu_slots"], ["job0_reviewer"])
        self.assertIn("job0_root", paged["resident_gpu_slots"])
        self.assertIn("job1_impl", paged["resident_gpu_slots"])
        self.assertTrue(engine._kv_slots["job0_reviewer"].is_paged_to_cpu)
        self.assertFalse(engine._kv_slots["job1_impl"].is_paged_to_cpu)

    def test_r2b_prefix_sha256_verification_and_post_fold_evicted_snapshot_rejection(self) -> None:
        """[R-2b]: Verify canonical `<bank>\\t<tid>\\n` SHA-256 framing, live snapshot SHA-256 verification,
        and fail-closed rejection after an interior `Fold` (`splice_kv_slot`) + snapshot LRU eviction."""
        import hashlib

        self.assertEqual(
            compute_token_pair_prefix_sha256([]),
            hashlib.sha256(b"").hexdigest(),
        )
        self.assertEqual(
            compute_token_pair_prefix_sha256([("Base", 200_002), ("ExoRole:implementer", 200_001)]),
            hashlib.sha256(b"Base\t200002\nExoRole:implementer\t200001\n").hexdigest(),
        )

        _, _, engine = fresh_mini_engine()
        slot = engine._kv_slots["default"]
        head_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, TOK_END_MESSAGE]
        pre_fold_mid = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 51, 52, 53, 54, TOK_END_MESSAGE]
        tail_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 61, 62, 63, 64, TOK_END_MESSAGE]

        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [head_ids, pre_fold_mid, tail_ids], "reset_kv": True}
        )
        pre_fold_total = len(head_ids) + len(pre_fold_mid) + len(tail_ids)
        pre_fold_sha = compute_token_pair_prefix_sha256(
            [("Base", t) for t in [*head_ids, *pre_fold_mid, *tail_ids]]
        )
        slot.snapshots.save_snapshot("snap_pre_fold", slot)

        # 1. Stored snapshot with wrong `expected_prefix_sha256` raises `snapshot_prefix_sha256_mismatch` before mutating slot:
        wrong_sha = "a" * 64
        logits_before = slot.last_logits.detach().clone()
        with self.assertRaisesRegex(ValueError, "snapshot_prefix_sha256_mismatch"):
            engine.replay_from_snapshot(
                {
                    "snapshot_id": "snap_pre_fold",
                    "prefix_unchanged_tokens": pre_fold_total,
                    "expected_prefix_sha256": wrong_sha,
                    "suffix_spans": [],
                }
            )
        self.assertTrue(torch.equal(slot.last_logits, logits_before))

        # 2. Stored snapshot with matching `expected_prefix_sha256` succeeds cleanly:
        ok_rep = engine.replay_from_snapshot(
            {
                "snapshot_id": "snap_pre_fold",
                "prefix_unchanged_tokens": pre_fold_total,
                "expected_prefix_sha256": pre_fold_sha,
                "suffix_spans": [],
            }
        )
        self.assertEqual(ok_rep["prefix_unchanged_tokens"], pre_fold_total)

        # 3. Execute interior `Fold` (`splice_kv_slot` replacing `pre_fold_mid` with shorter `folded_mid`),
        #    then grow `> pre_fold_total` across 5 turns so `"snap_pre_fold"` is evicted from `max_snapshots=4`:
        folded_mid = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 91, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "splice": {
                    "regime": "interior_collared_splice",
                    "prefix_unchanged_tokens": len(head_ids),
                    "old_suffix_start_token": len(head_ids) + len(pre_fold_mid),
                    "new_suffix_start_token": len(head_ids) + len(folded_mid),
                    "collar_tokens": 4,
                },
                "replacement_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": folded_mid}],
            },
        )
        for i in range(1, 6):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "bank": "Base", "token_batches": [[70 + i, 80 + i, 90 + i, TOK_END_MESSAGE]]},
            )
            slot.snapshots.save_snapshot(f"post_fold_{i}", slot)

        self.assertNotIn("snap_pre_fold", slot.snapshots)
        self.assertGreaterEqual(len(slot.session_token_ids), pre_fold_total)

        # Both `expected_prefix_sha256=None` AND `expected_prefix_sha256=pre_fold_sha` MUST reject cleanly!
        with self.assertRaisesRegex(ValueError, "snapshot_evicted_or_missing"):
            engine.replay_from_snapshot(
                {
                    "snapshot_id": "snap_pre_fold",
                    "prefix_unchanged_tokens": pre_fold_total,
                    "suffix_spans": [],
                }
            )
        with self.assertRaisesRegex(ValueError, "snapshot_evicted_or_prefix_diverged"):
            engine.replay_from_snapshot(
                {
                    "snapshot_id": "snap_pre_fold",
                    "prefix_unchanged_tokens": pre_fold_total,
                    "expected_prefix_sha256": pre_fold_sha,
                    "suffix_spans": [],
                }
            )

    def test_collar4_interior_fold_with_rust_collared_replacement_spans_and_sha256_replay(self) -> None:
        """Verify real `ExoChannel::Fold` (`snapshot_cursor.rs` slicing `replacement_spans` from
        `recompute_from = prefix_unchanged - 4`) never duplicates the 4 collar tokens across turn
        pruning, `FoldedSection` shrinking, or `PinnedFileExcerpt` expansion, preserves exact 4-tap
        `ShortConv` + KV (`KL < 1e-6`), and passes subsequent `ReplayFromSnapshot` SHA-256 checks."""
        _, _, engine = fresh_mini_engine()
        prefix_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, 44, TOK_END_MESSAGE]
        old_mid_ids = [
            TOK_MESSAGE_TOOL,
            TOK_CONTENT_TEXT,
            51,
            52,
            53,
            54,
            TOK_END_MESSAGE,
            TOK_MESSAGE_TOOL,
            TOK_CONTENT_TEXT,
            55,
            56,
            57,
            TOK_END_MESSAGE,
        ]
        tail_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 61, 62, 63, 64, TOK_END_MESSAGE]

        cases = [
            # (a) FoldedSection shorter than pruned turns:
            ("folded_section", [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 91, 92, TOK_END_MESSAGE]),
            # (b) Pure turn deletion (`new_mid == []`, `new_suffix_start == prefix_unchanged`):
            ("pure_prune", []),
            # (c) PinnedFileExcerpt longer than old middle:
            ("pinned_expand", [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *range(101, 118), TOK_END_MESSAGE]),
        ]
        for label, new_mid_ids in cases:
            with self.subTest(case=label):
                slot_name = f"fold_{label}"
                ref_name = f"ref_{label}"
                handle_inkling_worker_request(
                    engine,
                    {
                        "op": "prefill",
                        "kv_slot": slot_name,
                        "bank": "Base",
                        "token_batches": [prefix_ids, old_mid_ids, tail_ids],
                        "reset_kv": True,
                    },
                )
                collar = min(INKLING_COLLAR_TOKENS, len(prefix_ids))
                # Exact Rust `snapshot_cursor.rs:488-499` collared payload:
                # `[prefix[-collar:]] + new_mid + kept_tail`
                rust_collared_rep = [*prefix_ids[-collar:], *new_mid_ids, *tail_ids]
                expected_after = [*prefix_ids, *new_mid_ids, *tail_ids]
                snap_id = f"snap_after_{label}"
                rcpt = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "splice_kv_slot",
                        "kv_slot": slot_name,
                        "splice": {
                            "regime": "interior_collared_splice",
                            "prefix_unchanged_tokens": len(prefix_ids),
                            "old_suffix_start_token": len(prefix_ids) + len(old_mid_ids),
                            "new_suffix_start_token": len(prefix_ids) + len(new_mid_ids),
                            "collar_tokens": collar,
                        },
                        "replacement_spans": [
                            {"bank": "Base", "pen": "HarnessPen", "token_ids": rust_collared_rep}
                        ],
                        "save_post_splice_snapshot": snap_id,
                    },
                )
                slot = engine._kv_slots[slot_name]
                self.assertEqual(rcpt["seq_len_after"], len(expected_after))
                self.assertEqual(slot.session_token_ids, expected_after)

                # Verify exact ShortConv + KV + logit parity against cold full-prefix prefill:
                handle_inkling_worker_request(
                    engine,
                    {
                        "op": "prefill",
                        "kv_slot": ref_name,
                        "bank": "Base",
                        "token_batches": [expected_after],
                        "reset_kv": True,
                    },
                )
                ref_slot = engine._kv_slots[ref_name]
                kv_d, conv_d = max_cache_and_conv_diff(slot.cache, ref_slot.cache)
                self.assertLess(kv_d, 1e-5)
                self.assertLess(conv_d, 1e-5)
                self.assertLess(kl_from_logits(ref_slot.last_logits, slot.last_logits), 1e-5)

                # Verify subsequent ReplayFromSnapshot SHA-256 parity (both stored & evicted):
                expected_sha = compute_token_pair_prefix_sha256([("Base", t) for t in expected_after])
                extra_suffix = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 121, 122, TOK_END_MESSAGE]
                rep_stored = engine.replay_from_snapshot(
                    {
                        "snapshot_id": snap_id,
                        "prefix_unchanged_tokens": len(expected_after),
                        "expected_prefix_sha256": expected_sha,
                        "suffix_spans": [{"bank": "Base", "token_ids": extra_suffix}],
                    },
                    kv_slot=slot_name,
                )
                self.assertEqual(rep_stored["seq_len_after"], len(expected_after) + len(extra_suffix))

                slot.snapshots.clear()
                rep_evicted = engine.replay_from_snapshot(
                    {
                        "snapshot_id": snap_id,
                        "prefix_unchanged_tokens": len(expected_after),
                        "expected_prefix_sha256": expected_sha,
                        "suffix_spans": [],
                    },
                    kv_slot=slot_name,
                )
                self.assertEqual(rep_evicted["seq_len_after"], len(expected_after))

    def test_seeded_think_and_guided_replay_actuation_and_grammar_guards(self) -> None:
        import tempfile

        _, _, engine = fresh_mini_engine()
        encode = engine.plain_codec.encode_plain
        prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE]
        branch_read = {
            "channel": "read",
            "payload_bank": "Base",
            "payload_grammar": {"LarkGrammar": 'start: "src/lib.rs"'},
            "max_payload_tokens": 16,
        }
        branch_commit = {
            "channel": "commit",
            "payload_bank": "Base",
            "payload_grammar": {"LarkGrammar": 'start: "verify: pytest"'},
            "max_payload_tokens": 16,
            "plan_gear_shift": {
                "plan_bank": "Base",
                "section_header_markdown": "\n\n## Commit Plan\n",
                "max_plan_tokens": 24,
                "arm_visit41_deflator": False,
            },
        }

        # 1. SeededThink fast-forwards open Markdown code fence across stem_token_ids, preserves
        #    UTF-8 decoding, rejects early close inside unclosed fence, and completes autonomously:
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "inj_seed", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
        )
        stem_md = "## [lcp] Inspecting\n```python\nx = 1\n"
        stem_ids = encode(stem_md)
        close_fence_ids = encode("```\n")
        sample_queue = list(close_fence_ids) + [TOK_END_MESSAGE]

        def choose_seeded(logits, **kwargs):
            if sample_queue:
                nxt = sample_queue.pop(0)
                if nxt == close_fence_ids[0]:
                    # Unclosed code fence from seeded stem MUST mask out TOK_END_MESSAGE!
                    self.assertFalse(torch.isfinite(logits[TOK_END_MESSAGE]))
                self.assertTrue(torch.isfinite(logits[nxt]))
                return nxt
            if torch.isfinite(logits[EXO_CHANNEL_TOKEN_IDS["read"]]):
                return EXO_CHANNEL_TOKEN_IDS["read"]
            return TOK_END_MESSAGE

        with mock.patch.object(engine, "_sample_from_logits", side_effect=choose_seeded):
            res_seed = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "inj_seed",
                    "effort": 990,
                    "max_orient_thinking_tokens": len(stem_ids) + len(close_fence_ids) + 4,
                    "branches": [branch_read],
                    "turn_actuation": {
                        "mode": "seeded_think",
                        "stem_markdown": stem_md,
                        "stem_token_ids": stem_ids,
                    },
                },
            )
        self.assertEqual(res_seed["status"], "generated_span")
        self.assertEqual(res_seed["turn_origin"], "seeded_think")
        self.assertEqual(res_seed["channel"], "read")
        self.assertEqual(res_seed["orient_thinking_md"], stem_md + "```\n")
        self.assertEqual(res_seed["raw_payload"], "src/lib.rs")
        verify_option_c_pen_schedule(res_seed["spans"])

        # SeededThink budget violation fails closed before mutating slot KV:
        seq_before_bad = len(engine._kv_slots["inj_seed"].session_token_ids)
        with self.assertRaisesRegex(ValueError, "must be < max_orient_thinking_tokens"):
            handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "inj_seed",
                    "effort": 990,
                    "max_orient_thinking_tokens": len(stem_ids),
                    "branches": [branch_read],
                    "turn_actuation": {
                        "mode": "seeded_think",
                        "stem_markdown": stem_md,
                        "stem_token_ids": stem_ids,
                    },
                },
            )
        self.assertEqual(len(engine._kv_slots["inj_seed"].session_token_ids), seq_before_bad)

        # 2. GuidedReplay forwards complete thinking + plan + opcode + payload through KV, captures
        #    on-prefix D1 states + opcode_logits_13, and rejects incomplete Markdown or bad payloads:
        with tempfile.TemporaryDirectory() as tmpdir:
            st_out = str(Path(tmpdir) / "states.safetensors")
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "inj_guided", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
            )
            with self.assertRaisesRegex(ValueError, "incomplete construct at end"):
                handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": "inj_guided",
                        "effort": 990,
                        "max_orient_thinking_tokens": 64,
                        "branches": [branch_read],
                        "turn_actuation": {
                            "mode": "guided_replay",
                            "orient_thinking_md": "```python\nunclosed\n",
                            "channel": "read",
                            "raw_payload": "src/lib.rs",
                        },
                    },
                )
            self.assertEqual(engine._kv_slots["inj_guided"].session_token_ids, prefix)

            res_guided = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "inj_guided",
                    "effort": 990,
                    "max_orient_thinking_tokens": 64,
                    "branches": [branch_read, branch_commit],
                    "capture_anchor_kinds": ["cot_end_handoff"],
                    "states_safetensors_out": st_out,
                    "turn_actuation": {
                        "mode": "guided_replay",
                        "orient_thinking_md": "Ready to seal commit.\n",
                        "plan_body_md": "Run pytest check.\n",
                        "channel": "commit",
                        "raw_payload": "verify: pytest",
                    },
                },
            )
            self.assertEqual(res_guided["status"], "generated_span")
            self.assertEqual(res_guided["turn_origin"], "guided_replay")
            self.assertEqual(res_guided["channel"], "commit")
            self.assertEqual(res_guided["plan_section_md"], "\n\n## Commit Plan\nRun pytest check.\n")
            self.assertEqual(res_guided["raw_payload"], "verify: pytest")
            self.assertIn("commit", res_guided["opcode_logits_13"])
            self.assertEqual(res_guided["captured_anchor_kinds"], ["cot_end_handoff"])
            self.assertTrue(Path(st_out).is_file())
            verify_option_c_pen_schedule(res_guided["spans"])

    def test_adaptive_prefill_chunking_and_same_prefix_clone_auto_page(self) -> None:
        _, _, engine = fresh_mini_engine()
        dummy_slot = engine._new_slot_state()
        self.assertEqual(engine._effective_prefill_chunk_tokens(dummy_slot), 512)
        with mock.patch.object(dummy_slot, "cache", mock.Mock(get_seq_length=mock.Mock(return_value=2048))):
            self.assertEqual(engine._effective_prefill_chunk_tokens(dummy_slot), 128)
        with mock.patch.object(dummy_slot, "cache", mock.Mock(get_seq_length=mock.Mock(return_value=8192))):
            self.assertEqual(engine._effective_prefill_chunk_tokens(dummy_slot), 64)

        prefix_2050 = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *([42, 43, 44, 45] * 512)]
        tail_300 = [46 + (i % 16) for i in range(300)]

        engine.prefill_chunk_tokens = 4096
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "ref_unchunked", "bank": "Base", "token_batches": [prefix_2050, tail_300], "reset_kv": True},
        )

        engine.prefill_chunk_tokens = 512
        yield_lengths: list[int] = []
        engine._inter_chunk_yield_hook = lambda sid: yield_lengths.append(
            int(engine._kv_slots[sid].cache.get_seq_length())
        )
        try:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "adapt_chunk", "bank": "Base", "token_batches": [prefix_2050], "reset_kv": True},
            )
            self.assertEqual(yield_lengths, [512, 1024, 1536, 2048])
            yield_lengths.clear()
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "adapt_chunk", "bank": "Base", "token_batches": [tail_300]},
            )
            self.assertEqual(yield_lengths, [2050 + 128, 2050 + 256])
        finally:
            engine._inter_chunk_yield_hook = None

        slot_adapt = engine._kv_slots["adapt_chunk"]
        slot_ref = engine._kv_slots["ref_unchunked"]
        self.assertEqual(slot_adapt.cache.get_seq_length(), 2350)
        self.assertEqual(slot_ref.cache.get_seq_length(), 2350)
        self.assertTrue(torch.allclose(slot_adapt.last_logits, slot_ref.last_logits, atol=1e-5, rtol=1e-5))
        kv_d, conv_d = max_cache_and_conv_diff(slot_adapt.cache, slot_ref.cache)
        self.assertLess(kv_d, 1e-5)
        self.assertLess(conv_d, 1e-5)

        short_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine, {"op": "prefill", "kv_slot": "p0_root", "bank": "Base", "token_batches": [short_ids], "reset_kv": True}
        )
        handle_inkling_worker_request(
            engine, {"op": "prefill", "kv_slot": "p1_other", "bank": "Base", "token_batches": [short_ids], "reset_kv": True}
        )
        with mock.patch.object(engine, "device", torch.device("cuda")):
            engine.clone_kv_slot_with_role("p0_root", "p0_b1")
            self.assertFalse(engine._kv_slots["p0_root"].is_paged_to_cpu)
            self.assertFalse(engine._kv_slots["p0_b1"].is_paged_to_cpu)

            engine.clone_kv_slot_with_role("p0_root", "p0_b2")
            self.assertFalse(engine._kv_slots["p0_root"].is_paged_to_cpu)
            self.assertTrue(engine._kv_slots["p0_b1"].is_paged_to_cpu)
            self.assertFalse(engine._kv_slots["p0_b2"].is_paged_to_cpu)
            self.assertFalse(engine._kv_slots["p1_other"].is_paged_to_cpu)

            engine.clone_kv_slot_with_role("p0_root", "p0_b3")
            self.assertTrue(engine._kv_slots["p0_b2"].is_paged_to_cpu)
            self.assertFalse(engine._kv_slots["p0_b3"].is_paged_to_cpu)

    def test_single_moving_watermark_pin_bound_and_overlapping_swa_tail_zero_token0_fallback(self) -> None:
        from inkling_worker.kv_snapshots import TurnBoundarySnapshotStore, _is_watermark_snapshot_id

        self.assertTrue(_is_watermark_snapshot_id("watermark_pre_t0"))
        self.assertTrue(_is_watermark_snapshot_id("root_watermark_pre_t3"))
        self.assertTrue(_is_watermark_snapshot_id("root_watermark_fold_t7"))
        self.assertFalse(_is_watermark_snapshot_id("root_pre_t3"))
        self.assertFalse(_is_watermark_snapshot_id("commit_t1"))

        _, _, engine = fresh_mini_engine()

        # 1. Verify `<= 1` pinned watermark across 12+ turns while preserving `commit*` pins:
        store = TurnBoundarySnapshotStore(max_snapshots=4, topology=engine.topology)
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_unit", "bank": "Base", "token_batches": [[41, 42, 43, 44]], "reset_kv": True},
        )
        wm_unit_slot = engine._kv_slots["wm_unit"]
        store.save_snapshot("commit_sealed_t0", wm_unit_slot)
        for t in range(12):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "wm_unit", "bank": "Base", "token_batches": [[50 + (t % 20), 60 + (t % 20)]]},
            )
            if t in (0, 1, 5, 9):
                store.save_snapshot(f"root_watermark_pre_t{t}", wm_unit_slot)
            else:
                store.save_snapshot(f"root_pre_t{t}", wm_unit_slot)
            pinned = store.pinned_snapshot_ids()
            wm_pinned = [sid for sid in pinned if _is_watermark_snapshot_id(sid)]
            self.assertEqual(len(wm_pinned), 1, f"turn {t}: expected exactly 1 pinned watermark, got {pinned}")
            self.assertIn("commit_sealed_t0", pinned)
            self.assertLessEqual(len(store), 4)

        # 2. Verify overlapping SWA `tail_pairs` reads across two batch-decay folds save the single
        #    watermark at `new_suffix_start` (right BEFORE `tail_pairs`) with `0` token-`0` fallbacks:
        header_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, 44, 45, 46, TOK_END_MESSAGE]
        read_a_act = [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 50, 51, TOK_END_MESSAGE]
        read_a_raw = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *range(60, 80), TOK_END_MESSAGE]
        read_a_skel = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 60, 79, TOK_END_MESSAGE]

        read_b_act = [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 52, 53, TOK_END_MESSAGE]
        read_b_raw = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *range(80, 100), TOK_END_MESSAGE]
        read_b_skel = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 80, 99, TOK_END_MESSAGE]

        turn3_act = [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 54, 55, TOK_END_MESSAGE]
        turn3_obs = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 101, 102, TOK_END_MESSAGE]

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_live", "bank": "Base", "token_batches": [header_ids], "reset_kv": True},
        )
        slot = engine._kv_slots["wm_live"]
        # Turn 1 pre-turn watermark saved right before `read_a`:
        slot.snapshots.save_snapshot("wm_live_watermark_pre_t1", slot)
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_live", "bank": "Base", "token_batches": [read_a_act, read_a_raw]},
        )
        # Push 6 non-watermark pre-turn snapshots + `read_b` + `turn3_act` to overflow `max_snapshots=4`
        # and evict `auto_snapshots` (`max_snapshots=2`), proving only the pinned watermark rescues prefix:
        slot.snapshots.save_snapshot("wm_live_pre_t2", slot)
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_live", "bank": "Base", "token_batches": [read_b_act, read_b_raw]},
        )
        for extra_t in range(3, 8):
            slot.snapshots.save_snapshot(f"wm_live_pre_t{extra_t}", slot)
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_live", "bank": "Base", "token_batches": [turn3_act]},
        )
        slot.auto_snapshots.clear()
        self.assertEqual(
            [sid for sid in slot.snapshots.pinned_snapshot_ids() if _is_watermark_snapshot_id(sid)],
            ["wm_live_watermark_pre_t1"],
        )

        # Cycle 1 batch fold: decay `read_a_raw -> read_a_skel`, keep `[read_b_act, read_b_raw]` in SWA tail,
        # AND prefill `turn3_obs` in the same `splice_kv_slot` RPC!
        prefix_1 = len(header_ids) + len(read_a_act)
        old_suffix_1 = prefix_1 + len(read_a_raw)
        new_suffix_1 = prefix_1 + len(read_a_skel)
        collar_1 = min(INKLING_COLLAR_TOKENS, prefix_1)
        after_1 = [*header_ids, *read_a_act, *read_a_skel, *read_b_act, *read_b_raw, *turn3_act, *turn3_obs]
        rep_1 = after_1[prefix_1 - collar_1 :]

        rcpt_1 = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "wm_live",
                "splice": {
                    "regime": "interior_collared_splice",
                    "prefix_unchanged_tokens": prefix_1,
                    "old_suffix_start_token": old_suffix_1,
                    "new_suffix_start_token": new_suffix_1,
                    "collar_tokens": collar_1,
                },
                "replacement_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": rep_1}],
                "save_post_splice_snapshot": "wm_live_watermark_fold_t3",
            },
        )
        self.assertEqual(rcpt_1["seq_len_after"], len(after_1))
        self.assertEqual(rcpt_1["tokens_saved"], len(header_ids), "Cycle 1 must restore pinned watermark with 0 token-0 fallback")
        self.assertEqual(slot.session_token_ids, after_1)
        # Watermark MUST be saved at `new_suffix_1` (`__pre_tail`, right BEFORE `read_b_act`!) as the sole
        # pinned watermark, while `wm_live_watermark_fold_t3` itself sits unpinned at `len(after_1)` (`seq_len_after`):
        self.assertEqual(
            [sid for sid in slot.snapshots.pinned_snapshot_ids() if _is_watermark_snapshot_id(sid)],
            ["wm_live_watermark_fold_t3__pre_tail"],
        )
        wm_snap_1 = slot.snapshots.get("wm_live_watermark_fold_t3__pre_tail")
        assert wm_snap_1 is not None
        self.assertEqual(wm_snap_1.seq_len, new_suffix_1)
        self.assertEqual(list(wm_snap_1.session_token_ids), after_1[:new_suffix_1])
        post_fold_1 = slot.snapshots.get("wm_live_watermark_fold_t3")
        assert post_fold_1 is not None
        self.assertFalse(post_fold_1.pinned)
        self.assertEqual(post_fold_1.seq_len, len(after_1))

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_ref_1", "bank": "Base", "token_batches": [after_1], "reset_kv": True},
        )
        kv_d1, conv_d1 = max_cache_and_conv_diff(slot.cache, engine._kv_slots["wm_ref_1"].cache)
        self.assertLess(kv_d1, 1e-5)
        self.assertLess(conv_d1, 1e-5)
        self.assertLess(kl_from_logits(engine._kv_slots["wm_ref_1"].last_logits, slot.last_logits), 1e-5)

        # Cycle 2: advance 6 more turns (`read_c` enters SWA while `read_b` ages out of SWA), clear `auto_snapshots`
        # and churn `slot.snapshots` with unpinned `pre_t*` handles, then fold `read_b_raw -> read_b_skel`:
        read_c_act = [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 56, 57, TOK_END_MESSAGE]
        read_c_raw = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *range(105, 120), TOK_END_MESSAGE]
        turn9_act = [TOK_MESSAGE_MODEL, TOK_CONTENT_TEXT, 58, 59, TOK_END_MESSAGE]
        turn9_obs = [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, 121, 122, TOK_END_MESSAGE]

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_live", "bank": "Base", "token_batches": [read_c_act, read_c_raw, turn9_act]},
        )
        for extra_t in range(10, 16):
            slot.snapshots.save_snapshot(f"wm_live_pre_t{extra_t}", slot)
        slot.auto_snapshots.clear()

        prefix_2 = new_suffix_1 + len(read_b_act)
        old_suffix_2 = prefix_2 + len(read_b_raw)
        new_suffix_2 = prefix_2 + len(read_b_skel)
        collar_2 = min(INKLING_COLLAR_TOKENS, prefix_2)
        after_2 = [
            *header_ids,
            *read_a_act,
            *read_a_skel,
            *read_b_act,
            *read_b_skel,
            *turn3_act,
            *turn3_obs,
            *read_c_act,
            *read_c_raw,
            *turn9_act,
            *turn9_obs,
        ]
        rep_2 = after_2[prefix_2 - collar_2 :]

        rcpt_2 = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "wm_live",
                "splice": {
                    "regime": "interior_collared_splice",
                    "prefix_unchanged_tokens": prefix_2,
                    "old_suffix_start_token": old_suffix_2,
                    "new_suffix_start_token": new_suffix_2,
                    "collar_tokens": collar_2,
                },
                "replacement_spans": [{"bank": "Base", "pen": "HarnessPen", "token_ids": rep_2}],
                "save_post_splice_snapshot": "wm_live_watermark_fold_t9",
            },
        )
        self.assertEqual(rcpt_2["seq_len_after"], len(after_2))
        self.assertEqual(
            rcpt_2["tokens_saved"],
            new_suffix_1,
            "Cycle 2 must restore wm_live_watermark_fold_t3 at new_suffix_1 with 0 token-0 fallback",
        )
        self.assertEqual(
            [sid for sid in slot.snapshots.pinned_snapshot_ids() if _is_watermark_snapshot_id(sid)],
            ["wm_live_watermark_fold_t9__pre_tail"],
        )
        wm_snap_2 = slot.snapshots.get("wm_live_watermark_fold_t9__pre_tail")
        assert wm_snap_2 is not None
        self.assertEqual(wm_snap_2.seq_len, new_suffix_2)
        post_fold_2 = slot.snapshots.get("wm_live_watermark_fold_t9")
        assert post_fold_2 is not None
        self.assertFalse(post_fold_2.pinned)
        self.assertEqual(post_fold_2.seq_len, len(after_2))

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "wm_ref_2", "bank": "Base", "token_batches": [after_2], "reset_kv": True},
        )
        kv_d2, conv_d2 = max_cache_and_conv_diff(slot.cache, engine._kv_slots["wm_ref_2"].cache)
        self.assertLess(kv_d2, 1e-5)
        self.assertLess(conv_d2, 1e-5)
        self.assertLess(kl_from_logits(engine._kv_slots["wm_ref_2"].last_logits, slot.last_logits), 1e-5)

    def test_ok_but_be_sure_hairsprings_read_echopraxia_and_wrapup_verify(self) -> None:
        from inkling_worker.batching.tml_native_tools import (
            ENV_SPRING_READ_ECHOPRAXIA,
            ENV_SPRING_WRAPUP_VERIFY,
            count_consecutive_trailing_reads,
            has_unverified_wrapup_tool_history,
            resolve_read_echopraxia_spring,
            resolve_tool_header_token_ids,
            resolve_wrapup_verify_spring,
        )
        from inkling_worker.engine import TOK_CONTENT_TOOL_ERROR, TOK_INVOKE_TOOL_JSON

        _, _, engine = fresh_mini_engine()
        enc = engine.plain_codec.encode_plain

        def tool_obs(name: str, body: str = "ok", *, error: bool = False) -> list[int]:
            tag = TOK_CONTENT_TOOL_ERROR if error else TOK_CONTENT_TEXT
            hdr = resolve_tool_header_token_ids(engine, name) if name else []
            return [TOK_MESSAGE_TOOL, *hdr, tag, *enc(body), TOK_END_MESSAGE]

        def model_tool_turn(name: str, args_json: str = "{}") -> list[int]:
            hdr = resolve_tool_header_token_ids(engine, name)
            return [
                TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, *enc("check"), TOK_END_MESSAGE,
                TOK_MESSAGE_MODEL, *hdr, TOK_INVOKE_TOOL_JSON, *enc(args_json), TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING,
            ]

        user_msg = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *enc("fix bug"), TOK_END_MESSAGE]
        one_read_tape = [*user_msg, *model_tool_turn("read"), *tool_obs("read", "line 1")]
        two_reads_tape = [*one_read_tape, *model_tool_turn("read"), *tool_obs("read", "line 2")]
        broken_streak_tape = [*two_reads_tape, *model_tool_turn("grep"), *tool_obs("grep", "hit")]
        user_reset_tape = [*two_reads_tape, *user_msg]

        self.assertEqual(count_consecutive_trailing_reads(engine, one_read_tape), 1)
        self.assertEqual(count_consecutive_trailing_reads(engine, two_reads_tape), 2)
        self.assertEqual(count_consecutive_trailing_reads(engine, broken_streak_tape), 0)
        self.assertEqual(count_consecutive_trailing_reads(engine, user_reset_tape), 0)

        # Config parsing & defaults OFF:
        self.assertIsNone(resolve_read_echopraxia_spring({}))
        self.assertIsNone(resolve_wrapup_verify_spring({}))
        with mock.patch.dict("os.environ", {ENV_SPRING_READ_ECHOPRAXIA: "1", ENV_SPRING_WRAPUP_VERIFY: "1"}):
            r_cfg = resolve_read_echopraxia_spring({})
            w_cfg = resolve_wrapup_verify_spring({})
            assert r_cfg is not None and w_cfg is not None
            self.assertEqual((r_cfg.tension, r_cfg.horizon_tokens, r_cfg.min_reads), (4.0, 35, 2))
            self.assertEqual(w_cfg.tension, 4.5)
            # Explicit per-request False overrides env:
            self.assertIsNone(resolve_read_echopraxia_spring({"hairsprings": {"read_echopraxia": False}}))
            self.assertIsNone(resolve_wrapup_verify_spring({"hairsprings": {"wrapup_verify": False}}))
        with mock.patch.dict("os.environ", {ENV_SPRING_READ_ECHOPRAXIA: "3.0:10:3", ENV_SPRING_WRAPUP_VERIFY: "2.25"}):
            r_cfg2 = resolve_read_echopraxia_spring({})
            w_cfg2 = resolve_wrapup_verify_spring({})
            assert r_cfg2 is not None and w_cfg2 is not None
            self.assertEqual((r_cfg2.tension, r_cfg2.horizon_tokens, r_cfg2.min_reads), (3.0, 10, 3))
            self.assertEqual(w_cfg2.tension, 2.25)
        for bad_t in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                resolve_read_echopraxia_spring({"hairsprings": {"read_echopraxia": {"tension": bad_t}}})
            with self.assertRaises(ValueError):
                resolve_wrapup_verify_spring({"hairsprings": {"wrapup_verify": {"tension": bad_t}}})

        # Wrapup history scanner state machine:
        self.assertFalse(has_unverified_wrapup_tool_history(engine, two_reads_tape))
        unverified_edit_tape = [*two_reads_tape, *model_tool_turn("edit"), *tool_obs("edit", "applied")]
        self.assertTrue(has_unverified_wrapup_tool_history(engine, unverified_edit_tape))
        edit_then_read_tape = [*unverified_edit_tape, *model_tool_turn("read"), *tool_obs("read", "re-read")]
        self.assertTrue(has_unverified_wrapup_tool_history(engine, edit_then_read_tape))
        verified_bash_tape = [*edit_then_read_tape, *model_tool_turn("bash"), *tool_obs("bash", "PASS")]
        self.assertFalse(has_unverified_wrapup_tool_history(engine, verified_bash_tape))
        trailing_err_tape = [*verified_bash_tape, *model_tool_turn("bash"), *tool_obs("bash", "ERR", error=True)]
        self.assertTrue(has_unverified_wrapup_tool_history(engine, trailing_err_tape))
        self.assertFalse(has_unverified_wrapup_tool_history(engine, [*unverified_edit_tape, *user_msg]))
        self.assertFalse(has_unverified_wrapup_tool_history(engine, [*trailing_err_tape, *user_msg]))

        # Live generate_span verification for Spring 1 (off by default, proportional decay, finite passthrough):
        tools_branches = [
            {"channel": ch, "payload_bank": "Base", "payload_grammar": {"LarkGrammar": 'start: "{}"'}, "max_payload_tokens": 8}
            for ch in ("bash", "read", "edit", "rg", "respond")
        ]
        think_tok = enc("a")[0]
        bash_tok = resolve_tool_header_token_ids(engine, "bash")[0]
        body_tok = enc("{}")[0]

        def run_orient_probe(tape: list[int], hairsprings: dict[str, object] | None, end_margin: float) -> tuple[list[float], str]:
            handle_inkling_worker_request(
                engine, {"op": "prefill", "kv_slot": "hs_s1", "bank": "Base", "token_batches": [tape], "reset_kv": True}
            )
            observed_deltas: list[float] = []
            orient_done = False

            def sampler(logits: torch.Tensor, **kwargs: object) -> int:
                nonlocal orient_done
                if not orient_done:
                    raw_end = float(engine._kv_slots["hs_s1"].last_logits[TOK_END_MESSAGE].item())
                    observed_deltas.append(float(logits[TOK_END_MESSAGE].item()) - raw_end)
                    eff_end = end_margin + observed_deltas[-1]
                    if eff_end > 0.0 or len(observed_deltas) >= 5:
                        orient_done = True
                    return TOK_END_MESSAGE if eff_end > 0.0 else think_tok
                if torch.isfinite(logits[TOK_CONTENT_TEXT]):
                    return TOK_CONTENT_TEXT
                if torch.isfinite(logits[TOK_END_MESSAGE]):
                    return TOK_END_MESSAGE
                return TOK_MODEL_END_SAMPLING

            req: dict[str, object] = {
                "op": "generate_span",
                "kv_slot": "hs_s1",
                "wire_profile": "TmlNativeTools",
                "effort": 990,
                "max_orient_thinking_tokens": 5,
                "thinking_budget_policy": "force_close_at_budget",
                "branches": tools_branches,
                "sampling": {"temperature": 0.0, "seed": 7},
            }
            if hairsprings is not None:
                req["hairsprings"] = hairsprings
            with mock.patch.object(engine, "_sample_from_logits", side_effect=sampler):
                out = handle_inkling_worker_request(engine, req)
            return observed_deltas, str(out["orient_thinking_md"])

        # 1a. Default OFF -> exact 0.000 logit delta even after 2 consecutive reads:
        d_off, md_off = run_orient_probe(two_reads_tape, None, end_margin=1.5)
        self.assertEqual(d_off, [0.0])
        self.assertEqual(md_off, "")

        # 1b. Spring 1 ON (tension=4.0, horizon=4, min_reads=2) -> decays [-4.0, -3.0, -2.0, -1.0] then 0.0 past horizon:
        hs_s1 = {"read_echopraxia": {"tension": 4.0, "horizon_tokens": 4, "min_reads": 2}}
        d_s1, md_s1 = run_orient_probe(two_reads_tape, hs_s1, end_margin=0.5)
        self.assertEqual(len(d_s1), 5)
        for got, exp in zip(d_s1, [-4.0, -3.0, -2.0, -1.0, 0.0], strict=True):
            self.assertAlmostEqual(got, exp, places=5)
        self.assertEqual(len(md_s1), 4)

        # 1c. High-conviction (+12.0) passthrough closes immediately on step 0 despite -4.0 finite spring:
        d_hi, md_hi = run_orient_probe(two_reads_tape, hs_s1, end_margin=12.0)
        self.assertEqual(len(d_hi), 1)
        self.assertAlmostEqual(d_hi[0], -4.0, places=5)
        self.assertEqual(md_hi, "")

        # 1d. Only 1 trailing read -> inactive (0.000 delta):
        d_one, _ = run_orient_probe(one_read_tape, hs_s1, end_margin=1.5)
        self.assertEqual(d_one, [0.0])

        # Live generate_span verification for Spring 2 (wrapup_verify):
        def run_wrapup_probe(tape: list[int], hairsprings: dict[str, object] | None, respond_margin: float) -> tuple[float, str]:
            handle_inkling_worker_request(
                engine, {"op": "prefill", "kv_slot": "hs_s2", "bank": "Base", "token_batches": [tape], "reset_kv": True}
            )
            opener_delta: list[float] = []
            stage = 0

            def sampler(logits: torch.Tensor, **kwargs: object) -> int:
                nonlocal stage
                if stage == 0:
                    stage = 1
                    raw_txt = float(engine._kv_slots["hs_s2"].last_logits[TOK_CONTENT_TEXT].item())
                    delta = float(logits[TOK_CONTENT_TEXT].item()) - raw_txt
                    opener_delta.append(delta)
                    return TOK_CONTENT_TEXT if (respond_margin + delta) > 0.0 else bash_tok
                if stage == 1 and torch.isfinite(logits[TOK_INVOKE_TOOL_JSON]) and not torch.isfinite(logits[TOK_END_MESSAGE]):
                    stage = 2
                    return TOK_INVOKE_TOOL_JSON
                if stage in (1, 2) and torch.isfinite(logits[TOK_END_MESSAGE]):
                    if stage < 3:
                        stage = 3
                        return body_tok
                    return TOK_END_MESSAGE
                return TOK_MODEL_END_SAMPLING

            req: dict[str, object] = {
                "op": "generate_span",
                "kv_slot": "hs_s2",
                "wire_profile": "TmlNativeTools",
                "open_thinking_envelope": False,
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "branches": tools_branches,
                "sampling": {"temperature": 0.0, "seed": 11},
            }
            if hairsprings is not None:
                req["hairsprings"] = hairsprings
            with mock.patch.object(engine, "_sample_from_logits", side_effect=sampler):
                out = handle_inkling_worker_request(engine, req)
            return opener_delta[0], str(out["channel"])

        # 2a. Off by default -> 0.000 delta even with unverified edit:
        delta_off, ch_off = run_wrapup_probe(unverified_edit_tape, None, respond_margin=1.0)
        self.assertEqual((delta_off, ch_off), (0.0, "respond"))

        # 2b. Spring 2 ON (4.5 logits): +1.0 premature wrapup pivots to bash, +12.0 high-conviction still responds:
        hs_s2: dict[str, object] = {"wrapup_verify": True}
        delta_piv, ch_piv = run_wrapup_probe(unverified_edit_tape, hs_s2, respond_margin=1.0)
        self.assertAlmostEqual(delta_piv, -4.5, places=5)
        self.assertEqual(ch_piv, "bash")

        delta_doc, ch_doc = run_wrapup_probe(unverified_edit_tape, hs_s2, respond_margin=12.0)
        self.assertAlmostEqual(delta_doc, -4.5, places=5)
        self.assertEqual(ch_doc, "respond")

        # 2c. Trailing tool error triggers -4.5; bash verification clears back to 0.000:
        delta_err, ch_err = run_wrapup_probe(trailing_err_tape, hs_s2, respond_margin=1.0)
        self.assertAlmostEqual(delta_err, -4.5, places=5)
        self.assertEqual(ch_err, "bash")

        delta_clr, ch_clr = run_wrapup_probe(verified_bash_tape, hs_s2, respond_margin=1.0)
        self.assertEqual((delta_clr, ch_clr), (0.0, "respond"))


if __name__ == "__main__":
    unittest.main()
