#!/usr/bin/env python3
"""Oracles 1, 2, & 3 + `worker_common` invariants for the 48-visit `Inkling2Loop` worker (`ADR-03`, `ADR-10`)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

from hypothesis import Phase, given, settings
from hypothesis import strategies as st
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
)
from inkling_worker.kv_snapshots import create_inkling_loop_cache  # noqa: E402
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from worker_common.banks import (  # noqa: E402
    INKLING_2_MINI_3PASS,
    LoopSiteKey,
    canonical_manifest_bank,
    coord_to_visit_step,
    normalize_bank_key,
    parse_canonical_site_key,
    visit_step_to_coord,
    visit_to_cache_idx,
)
from worker_common.grammar import (  # noqa: E402
    INKLING_NATURAL_VOCAB_LIMIT,
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    PlainVocabCodec,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder  # noqa: E402


def _max_cache_and_conv_diff(cache_a: object, cache_b: object) -> tuple[float, float]:
    max_kv = 0.0
    max_conv = 0.0
    layers_a = getattr(cache_a, "layers")
    layers_b = getattr(cache_b, "layers")
    assert len(layers_a) == len(layers_b) == 48
    for idx in range(48):
        la = layers_a[idx]
        lb = layers_b[idx]
        assert bool(la.is_initialized) == bool(lb.is_initialized)
        if getattr(la, "is_sliding", False):
            assert int(la.cumulative_length) == int(lb.cumulative_length)
        if la.is_initialized and la.keys is not None:
            max_kv = max(max_kv, float((la.keys - lb.keys).abs().max().item()))
            max_kv = max(max_kv, float((la.values - lb.values).abs().max().item()))
        for s_idx in range(4):
            ca = la.conv_states.get(s_idx)
            cb = lb.conv_states.get(s_idx)
            if ca is None and cb is None:
                continue
            assert ca is not None and cb is not None
            max_conv = max(max_conv, float((ca - cb).abs().max().item()))
    return max_kv, max_conv


class WorkerCommonAndCoordinateTests(unittest.TestCase):
    def test_visit48_bijection_and_cache_idx_routing(self) -> None:
        topo = INKLING_2_MINI_3PASS
        seen_coords: set[LoopSiteKey] = set()
        seen_cache_indices: set[int] = set()
        for v_step in range(48):
            coord = visit_step_to_coord(v_step, topo)
            self.assertEqual(coord_to_visit_step(coord, topo), v_step)
            key = coord.to_canonical_wire_key()
            self.assertEqual(parse_canonical_site_key(key, topo), coord)
            seen_coords.add(coord)
            c_idx = visit_to_cache_idx(v_step, topo)
            seen_cache_indices.add(c_idx)
            if v_step < 18:
                self.assertEqual(c_idx, v_step)
            elif v_step < 42:
                self.assertEqual(c_idx, 24 + (v_step - 18))
            else:
                self.assertEqual(c_idx, 18 + (v_step - 42))

        self.assertEqual(len(seen_coords), 48)
        self.assertEqual(seen_cache_indices, set(range(48)))
        self.assertEqual(coord_to_visit_step(parse_canonical_site_key("22"), topo), 46)
        self.assertEqual(coord_to_visit_step(parse_canonical_site_key("17@2"), topo), 41)

        for bad_key in ("", "17@0", "05", "12@01", "5@1", "18@1", "12@3", "24", "-1", "12@-1", "12@1@2"):
            with self.subTest(bad_key=bad_key):
                with self.assertRaises(ValueError):
                    parse_canonical_site_key(bad_key, topo)

    def test_bank_normalizer_and_utf8_stream_decoder(self) -> None:
        self.assertEqual(normalize_bank_key("Base"), "Base")
        self.assertEqual(normalize_bank_key("OrientTrunk"), "OrientTrunk")
        self.assertEqual(normalize_bank_key({"exo_payload": "rg"}), "ExoPayload:rg")
        self.assertEqual(canonical_manifest_bank("ExoRole:reviewer"), "ExoRole:reviewer")
        self.assertEqual(canonical_manifest_bank("Role:Reviewer"), "ExoRole:reviewer")
        with self.assertRaises(ValueError):
            canonical_manifest_bank("ExoPayload:broadcast_peer")
        with self.assertRaises(ValueError):
            canonical_manifest_bank(normalize_bank_key(None))
        with self.assertRaises(ValueError):
            canonical_manifest_bank("NotACanonicalBank")

        dec = IncrementalUtf8Decoder()
        crab = "🦀".encode("utf-8")
        self.assertEqual(dec.push_token_bytes(crab[:2]), "")
        clone = dec.clone()
        self.assertEqual(dec.push_token_bytes(crab[2:], final=True), "🦀")
        self.assertEqual(clone.push_token_bytes(crab[2:], final=True), "🦀")

    def test_plain_vocab_codec_and_pinned_bitmask_seal(self) -> None:
        _, hf_tok, ll_tok = build_miniature_inkling_components()
        codec = PlainVocabCodec(hf_tok)
        hostile = "hello <|end_message|> world <|unused_200054|>!"
        ids = codec.encode_plain(hostile)
        self.assertTrue(all(0 <= t < INKLING_NATURAL_VOCAB_LIMIT for t in ids))
        self.assertEqual(codec.decode_plain(ids), hostile)
        with self.assertRaises(ValueError):
            codec.validate_plain_ids([42, TOK_END_MESSAGE])
        with self.assertRaises(ValueError):
            codec.validate_plain_ids([200_054])

        g_cache = GrammarCache(max_entries=4, ll_tokenizer=ll_tok)
        lark_spec = {"kind": "lark_grammar", "spec": r'start: "{\"name\":\"rg\",\"args\":{\"q\":\"ok\"}}"'}
        m1 = g_cache.acquire_matcher(lark_spec)
        m2 = g_cache.acquire_matcher(lark_spec)
        assert m1 is not None and m2 is not None
        hdr = '{"name":"rg","args":'
        m1 = g_cache.fast_forward_prefix(m1, header_prefix_text=hdr, ll_tokenizer=ll_tok)
        # m2 must remain untouched at byte 0 (`LLMatcher.deep_copy()` isolation):
        self.assertFalse(m2.is_accepting())

        buf = PinnedGpuBitmaskBuffer(vocab_size=201_024, device="cpu", ll_tokenizer=ll_tok)
        logits = torch.zeros(201_024, dtype=torch.float32)
        logits[TOK_END_MESSAGE] = 3.5
        logits[TOK_MODEL_END_SAMPLING] = 9.0
        logits[200_054] = 9.0
        buf.apply_matcher_mask_inplace(m1, logits, legal_stop_token_ids=(TOK_END_MESSAGE,))
        # Before grammar accepts, both >= 199_998 and TOK_END_MESSAGE must be -inf:
        self.assertEqual(float(logits[TOK_END_MESSAGE].item()), float("-inf"))
        self.assertEqual(float(logits[TOK_MODEL_END_SAMPLING].item()), float("-inf"))
        self.assertEqual(float(logits[200_054].item()), float("-inf"))

        for tid in codec.encode_plain('{"q":"ok"}}'):
            self.assertTrue(m1.consume_token(tid))
        self.assertTrue(m1.is_accepting())

        logits2 = torch.zeros(201_024, dtype=torch.float32)
        logits2[TOK_END_MESSAGE] = 4.25
        logits2[TOK_MODEL_END_SAMPLING] = 8.0
        logits2[200_054] = 8.0
        buf.apply_matcher_mask_inplace(m1, logits2, legal_stop_token_ids=(TOK_END_MESSAGE,))
        # Once accepting, TOK_END_MESSAGE (200_010) is preserved while 200_006 and 200_054 stay sealed:
        self.assertEqual(float(logits2[TOK_END_MESSAGE].item()), 4.25)
        self.assertEqual(float(logits2[TOK_MODEL_END_SAMPLING].item()), float("-inf"))
        self.assertEqual(float(logits2[200_054].item()), float("-inf"))


class InklingKernelsAndSidecarsOracleTests(unittest.TestCase):
    def test_oracle_1_split_lse_fp32_parity_across_swa_and_rel_extent(self) -> None:
        """Oracle 1: Sweep [3, 8, 9, 19, 27] across prefill, sample+consume, and generate_span (`< 1e-5`)."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=True
        )

        tape = [
            TOK_MESSAGE_USER,
            TOK_CONTENT_TEXT,
            *[40 + ((i * 7) % 80) for i in range(24)],
            TOK_END_MESSAGE,
        ]
        self.assertEqual(len(tape), 27)
        checkpoints = (3, 8, 9, 19, 27)

        ref_cache = create_inkling_loop_cache(engine.text_config)
        # Prefill first 2 tokens, then step token-by-token through 3..27 using sample_token + consume_token:
        with torch.no_grad():
            ref_logits = model(
                input_ids=torch.tensor([tape[:2]], dtype=torch.long),
                cache=ref_cache,
                use_cache=True,
                logits_to_keep=1,
            ).logits[0, -1, :]
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [tape[:2]], "reset_kv": True}
        )
        self.assertEqual(float((engine._current_slot().last_logits - ref_logits).abs().max().item()), 0.0)

        max_logit_diff = 0.0
        max_kv_diff = 0.0
        max_conv_diff = 0.0
        for idx in range(2, len(tape)):
            tid = tape[idx]
            if idx in (3, 8, 19):
                samp = handle_inkling_worker_request(
                    engine, {"op": "sample_token", "bank": "Base", "temperature": 0.0}
                )
                self.assertIn("token_id", samp)
            with torch.no_grad():
                ref_step = model(
                    input_ids=torch.tensor([[tid]], dtype=torch.long),
                    cache=ref_cache,
                    use_cache=True,
                ).logits[0, -1, :]
            handle_inkling_worker_request(
                engine, {"op": "consume_token", "bank": "Base", "token_id": tid}
            )
            cur_len = idx + 1
            if cur_len in checkpoints:
                ldiff = float((engine._current_slot().last_logits - ref_step).abs().max().item())
                kv_d, cv_d = _max_cache_and_conv_diff(engine._current_slot().cache, ref_cache)
                max_logit_diff = max(max_logit_diff, ldiff)
                max_kv_diff = max(max_kv_diff, kv_d)
                max_conv_diff = max(max_conv_diff, cv_d)

        self.assertLess(max_logit_diff, 1e-5)
        self.assertLess(max_kv_diff, 1e-5)
        self.assertLess(max_conv_diff, 1e-5)

        # Also verify Option-C generate_span (unstripped) produces < 1e-5 parity vs HF eager on the exact emitted token tape:
        rg_lark = r'start: "{\"pat\":\"a\"}"'
        gen = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "role_stance_bank": "ExoRole:implementer",
                "orient_bank": "OrientTrunk",
                "open_thinking_envelope": False,
                "max_orient_thinking_tokens": 0,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 17},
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
        )
        emitted_turn_tokens = [t for sp in gen["spans"] for t in sp["token_ids"]]
        with torch.no_grad():
            for t in emitted_turn_tokens:
                ref_end = model(
                    input_ids=torch.tensor([[t]], dtype=torch.long),
                    cache=ref_cache,
                    use_cache=True,
                ).logits[0, -1, :]
        gen_diff = float((engine._current_slot().last_logits - ref_end).abs().max().item())
        gen_kv_diff, gen_conv_diff = _max_cache_and_conv_diff(engine._current_slot().cache, ref_cache)
        self.assertLess(gen_diff, 1e-5)
        self.assertLess(gen_kv_diff, 1e-5)
        self.assertLess(gen_conv_diff, 1e-5)

    def test_oracle_2_zero_steady_state_dynamo_recompiles_across_seq_lengths(self) -> None:
        """Oracle 2: Warm compiled sub-blocks and sweep S in [2, 7, 8, 9, 15, 25] with delta unique_graphs == 0."""
        import torch._dynamo.utils as dynamo_utils

        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=True
        )

        # Warm the B_pad = 1 decode graphs across near-only (S <= 8) and far+near Split-LSE (S > 8):
        warm_tokens = [35 + (i % 40) for i in range(11)]
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [warm_tokens[:2]], "reset_kv": True}
        )
        for tid in warm_tokens[2:]:
            handle_inkling_worker_request(engine, {"op": "consume_token", "bank": "Base", "token_id": tid})

        warm_graphs = int(dynamo_utils.counters["stats"]["unique_graphs"])
        self.assertGreater(warm_graphs, 0)

        # Now reset and sweep S in [2, 7, 8, 9, 15, 25]:
        sweep_seq = [50 + ((i * 5) % 60) for i in range(25)]
        handle_inkling_worker_request(
            engine, {"op": "prefill", "bank": "Base", "token_batches": [sweep_seq[:1]], "reset_kv": True}
        )
        observed_at_targets: list[int] = []
        for s_len in range(2, 26):
            handle_inkling_worker_request(
                engine, {"op": "consume_token", "bank": "Base", "token_id": sweep_seq[s_len - 1]}
            )
            if s_len in (2, 7, 8, 9, 15, 25):
                observed_at_targets.append(int(dynamo_utils.counters["stats"]["unique_graphs"]))

        end_graphs = int(dynamo_utils.counters["stats"]["unique_graphs"])
        self.assertEqual(end_graphs - warm_graphs, 0)
        self.assertEqual(observed_at_targets, [warm_graphs] * 6)

    @settings(max_examples=8, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
    @given(
        prefix_tokens=st.lists(st.integers(min_value=30, max_value=120), min_size=2, max_size=8),
        probe_tok=st.integers(min_value=30, max_value=120),
        next_base_tok=st.integers(min_value=30, max_value=120),
        amp_v0=st.floats(min_value=0.6, max_value=1.2, allow_nan=False, allow_infinity=False),
        amp_v1=st.floats(min_value=-1.2, max_value=-0.6, allow_nan=False, allow_infinity=False),
        amp_v2=st.floats(min_value=1.4, max_value=2.0, allow_nan=False, allow_infinity=False),
    )
    def test_oracle_3_sidecar_visit_non_interference_and_coldseam4_zero_conv_bleed(
        self,
        prefix_tokens: list[int],
        probe_tok: int,
        next_base_tok: int,
        amp_v0: float,
        amp_v1: float,
        amp_v2: float,
    ) -> None:
        """Oracle 3 (`hypothesis`): Mount '12' (v0), '12@1' (v1), '12@2' (v2) + coda '23'; prove ColdSeam4."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        unpatched = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=None, use_compile=False
        )
        # Span two complementary slots (one +gate/+up, one -gate/+up) so SoftcappedSwiGLU fires strictly > 0
        # regardless of input vector sign!
        alt_pos = [0.8 if j % 2 == 0 else -0.8 for j in range(64)]
        alt_neg = [-x for x in alt_pos]
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 8,
            "banks": {
                "ExoPayload:read": {
                    "12": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[1.0] * 64, [1.0] * 64],
                            "w_down": [[amp_v0 if r % 3 == 0 else 0.0, amp_v0 if r % 3 == 0 else 0.0] for r in range(64)],
                        }
                    ]
                },
                "OrientTrunk": {
                    "12@1": [
                        {
                            "slot_lo": 34,
                            "slot_hi": 36,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[1.0] * 64, [1.0] * 64],
                            "w_down": [[amp_v1 if r % 3 == 1 else 0.0, amp_v1 if r % 3 == 1 else 0.0] for r in range(64)],
                        }
                    ]
                },
                "ExoPayload:edit": {
                    "12@2": [
                        {
                            "slot_lo": 36,
                            "slot_hi": 38,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[1.0] * 64, [1.0] * 64],
                            "w_down": [[amp_v2 if r % 3 == 2 else 0.0, amp_v2 if r % 3 == 2 else 0.0] for r in range(64)],
                        }
                    ]
                },
                "ExoPayload:rg": {
                    "23": [
                        {
                            "slot_lo": 38,
                            "slot_hi": 40,
                            "w_gate": [alt_pos, alt_neg],
                            "w_up": [[1.0] * 64, [1.0] * 64],
                            "w_down": [[0.9, 0.9] for _ in range(64)],
                        }
                    ]
                },
            },
        }
        patched = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )

        # (a) "Base" has 0.0 bitwise diff vs unpatched W_0 across both chunk prefill and 1-token steps:
        handle_inkling_worker_request(
            unpatched, {"op": "prefill", "bank": "Base", "token_batches": [prefix_tokens], "reset_kv": True}
        )
        handle_inkling_worker_request(
            patched, {"op": "prefill", "bank": "Base", "token_batches": [prefix_tokens], "reset_kv": True}
        )
        self.assertTrue(
            torch.equal(unpatched._current_slot().last_logits, patched._current_slot().last_logits)
        )

        for slot_name in ("v_base", "v0_12", "v1_12", "v2_12", "coda_23"):
            handle_inkling_worker_request(
                patched, {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": slot_name}
            )

        handle_inkling_worker_request(
            unpatched, {"op": "consume_token", "bank": "Base", "token_id": probe_tok}
        )
        r_base = handle_inkling_worker_request(
            patched,
            {
                "op": "consume_token",
                "kv_slot": "v_base",
                "bank": "Base",
                "token_id": probe_tok,
                "capture_sites": ["12", "12@1", "12@2"],
                "capture_residual": True,
            },
        )
        self.assertTrue(
            torch.equal(unpatched._current_slot().last_logits, patched._kv_slots["v_base"].last_logits)
        )

        # (b) Step "12" (v0=12), "12@1" (v1=24), "12@2" (v2=36) and verify v0 != v1 != v2 & upstream Δh == 0.0:
        r_v0 = handle_inkling_worker_request(
            patched,
            {
                "op": "consume_token",
                "kv_slot": "v0_12",
                "bank": "ExoPayload:read",
                "token_id": probe_tok,
                "capture_sites": ["12", "12@1", "12@2"],
                "capture_residual": True,
            },
        )
        r_v1 = handle_inkling_worker_request(
            patched,
            {
                "op": "consume_token",
                "kv_slot": "v1_12",
                "bank": "OrientTrunk",
                "token_id": probe_tok,
                "capture_sites": ["12", "12@1", "12@2"],
                "capture_residual": True,
            },
        )
        r_v2 = handle_inkling_worker_request(
            patched,
            {
                "op": "consume_token",
                "kv_slot": "v2_12",
                "bank": "ExoPayload:edit",
                "token_id": probe_tok,
                "capture_sites": ["12", "12@1", "12@2"],
                "capture_residual": True,
            },
        )

        # Mounting "12@1" (visit 24) MUST leave visit 12 ("12") Δh == 0.0 exact AND conv_states[3] at 12@1 == 0.0:
        self.assertEqual(r_v1["captured_sites"]["12"], r_base["captured_sites"]["12"])
        # Mounting "12@2" (visit 36) MUST leave both visit 12 ("12") and visit 24 ("12@1") Δh == 0.0 exact:
        self.assertEqual(r_v2["captured_sites"]["12"], r_base["captured_sites"]["12"])
        self.assertEqual(r_v2["captured_sites"]["12@1"], r_base["captured_sites"]["12@1"])
        # Meanwhile "12" (visit 12) shifts downstream visit 24 ("12@1"):
        self.assertNotEqual(r_v0["captured_sites"]["12@1"], r_base["captured_sites"]["12@1"])

        log_base = patched._kv_slots["v_base"].last_logits
        log_v0 = patched._kv_slots["v0_12"].last_logits
        log_v1 = patched._kv_slots["v1_12"].last_logits
        log_v2 = patched._kv_slots["v2_12"].last_logits
        # v0 ("12") propagates through 2 low-rank message_gate resets (pass0 -> pass1 -> pass2 -> coda),
        # whereas "Base" diff is 0.0 bitwise exact; v0, v1, v2 all produce distinct non-zero logit shifts:
        self.assertGreater(float((log_v0 - log_base).abs().max().item()), 1e-7)
        self.assertGreater(float((log_v1 - log_base).abs().max().item()), 1e-6)
        self.assertGreater(float((log_v2 - log_base).abs().max().item()), 1e-5)
        self.assertGreater(float((log_v0 - log_v1).abs().max().item()), 1e-6)
        self.assertGreater(float((log_v1 - log_v2).abs().max().item()), 1e-5)
        self.assertGreater(float((log_v0 - log_v2).abs().max().item()), 1e-5)

        c_idx_12 = visit_to_cache_idx(12, patched.topology)
        c_idx_24 = visit_to_cache_idx(24, patched.topology)
        c_idx_36 = visit_to_cache_idx(36, patched.topology)
        self.assertTrue(
            torch.equal(
                patched._kv_slots["v1_12"].cache.layers[c_idx_12].conv_states[3],
                patched._kv_slots["v_base"].cache.layers[c_idx_12].conv_states[3],
            )
        )
        self.assertTrue(
            torch.equal(
                patched._kv_slots["v1_12"].cache.layers[c_idx_24].conv_states[3],
                patched._kv_slots["v_base"].cache.layers[c_idx_24].conv_states[3],
            )
        )
        self.assertTrue(
            torch.equal(
                patched._kv_slots["v2_12"].cache.layers[c_idx_36].conv_states[3],
                patched._kv_slots["v_base"].cache.layers[c_idx_36].conv_states[3],
            )
        )

        # (c) Exact subsequent-"Base" zero-contamination proof at coda visit "23" (v_step=47):
        # Stepping probe_tok on "ExoPayload:rg" ("23") moves logits at probe_tok, yet leaves all 48 KV
        # and all 192 conv_states (including conv_states[3] at layer 23) 0.0 bitwise identical to "Base",
        # so stepping next_base_tok on "Base" yields 0.0 bitwise diff on both conv_states[3] and logits!
        handle_inkling_worker_request(
            patched,
            {"op": "consume_token", "kv_slot": "coda_23", "bank": "ExoPayload:rg", "token_id": probe_tok},
        )
        self.assertGreater(
            float((patched._kv_slots["coda_23"].last_logits - log_base).abs().max().item()),
            1e-4,
        )
        handle_inkling_worker_request(
            patched,
            {"op": "consume_token", "kv_slot": "v_base", "bank": "Base", "token_id": next_base_tok},
        )
        handle_inkling_worker_request(
            patched,
            {"op": "consume_token", "kv_slot": "coda_23", "bank": "Base", "token_id": next_base_tok},
        )
        kv_bleed, conv_bleed = _max_cache_and_conv_diff(
            patched._kv_slots["coda_23"].cache,
            patched._kv_slots["v_base"].cache,
        )
        self.assertEqual(kv_bleed, 0.0)
        self.assertEqual(conv_bleed, 0.0)
        self.assertTrue(
            torch.equal(
                patched._kv_slots["coda_23"].last_logits,
                patched._kv_slots["v_base"].last_logits,
            )
        )


if __name__ == "__main__":
    unittest.main()
