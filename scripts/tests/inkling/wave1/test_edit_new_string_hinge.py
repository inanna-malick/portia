#!/usr/bin/env python3
"""Tests for Track 1.2 deterministic `H = 0` `"new_string": "` 10-token JSON entry-hinge gate."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
from unittest import mock
import unittest

import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[3]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
    compute_token_pair_prefix_sha256,
    handle_inkling_worker_request,
)
from inkling_worker.engine.edit_hinge import (  # noqa: E402
    EDIT_PAYLOAD_BANK,
    EditHingePhase,
    EditNewStringHingeTracker,
    NEW_STRING_HINGE_MAX_TOKENS,
)
from tests.inkling.fixtures import fresh_mini_engine, max_cache_and_conv_diff  # noqa: E402


def _make_edit_hinge_cartridge(d_model: int = 64) -> dict[str, Any]:
    tangent = [0.0] * d_model
    tangent[0] = 0.6
    tangent[1] = -0.8
    return {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 32,
        "widened_slots": 2,
        "banks": {
            "OrientTrunk": {
                "12@1": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "w_gate": [[0.21] * d_model],
                        "w_up": [[0.24] * d_model],
                        "w_down": [[0.12] for _ in range(d_model)],
                    }
                ]
            },
            "ExoPayload:edit": {
                "17@2": [
                    {
                        "slot_lo": 33,
                        "slot_hi": 34,
                        "w_gate": [[-0.27 if i % 2 else 0.27 for i in range(d_model)]],
                        "w_up": [[0.31] * d_model],
                        "w_down": [[0.15] for _ in range(d_model)],
                    }
                ]
            },
        },
        "inkling_brakes": {
            "phase_brakes": {
                "ExoPayload:edit": {
                    "antitilts": [
                        {
                            "layer_index": 23,
                            "valve_mode": "output_gate_only",
                            "geodesic_heads": [
                                {"head": 0, "tangent_dir": tangent, "o_gate_angle_deg": 4.5}
                            ],
                        }
                    ]
                }
            }
        },
    }


class EditNewStringHingeUnitTests(unittest.TestCase):
    def test_top_level_and_wrapped_args_hinge_phases_and_escape_traps(self) -> None:
        """Verify:
        1. `file_path`/`path` + `old_string` -> `"Base"`
        2. Escaped `"\\"new_string\\": \\"trap\\""` and `\\\\\\"` inside `old_string` (including BPE-split
           `\\` + `"`) -> stays `"Base"` (`0` false triggers)
        3. First `10` tokens inside real `"new_string": "` value -> `"ExoPayload:edit"`
        4. Token `10+` of `"new_string"` body and closing `}` -> `"Base"`.
        """
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                tracker = EditNewStringHingeTracker()
                if wrapped:
                    prefix_chunks = [
                        b'{"name": "edit", "args": {',
                        b'"path": "crates/core/lib.rs", ',
                        b'"old_string": "let trap = ',
                        b"\\",  # BPE boundary splitting `\"` right before `"new_string"` trap!
                        b'"new_string\\": \\"trap\\";\\\\',
                        b"\\",
                        b'"still_inside_old_string\\";", ',
                        b'"replace_all": false, ',
                        b'"new_string": "',
                    ]
                else:
                    prefix_chunks = [
                        b'{"file_path": "src/main.py", ',
                        b'"old_string": "cfg = {\\"args\\": {\\"',
                        b'new_string\\": \\"trap\\"}}", ',
                        b'"new_string": "',
                    ]

                for chunk in prefix_chunks:
                    bank = tracker.step_token_bytes(chunk)
                    self.assertEqual(bank, "Base", f"unexpected trigger on prefix chunk {chunk!r}")
                    self.assertEqual(tracker.phase, EditHingePhase.BEFORE_NEW_STRING)
                    self.assertEqual(tracker.new_string_val_tokens, 0)

                # First 10 value tokens inside real `"new_string"` (including split escapes & UTF-8 bytes):
                hinge_10 = [
                    b"fn ",
                    b"solve",
                    b"() -> ",
                    b"&'static ",
                    b"str {\n    ",
                    b"\\",
                    b'"ok\\"',
                    b"\xc3",
                    b"\xa9",
                    b"\n",
                ]
                self.assertEqual(len(hinge_10), NEW_STRING_HINGE_MAX_TOKENS)
                for idx, tok_b in enumerate(hinge_10):
                    bank = tracker.step_token_bytes(tok_b)
                    self.assertEqual(bank, EDIT_PAYLOAD_BANK, f"hinge token {idx} ({tok_b!r}) must mount edit bank")
                    self.assertEqual(tracker.phase, EditHingePhase.NEW_STRING_HINGE)
                    self.assertEqual(tracker.new_string_val_tokens, idx + 1)

                # Token 10+ of `"new_string"` body and closing JSON delimiters -> `"Base"`:
                tail_chunks = [
                    b"    CrossFileStruct",
                    b"::global_identifier_4000_toks_back()",
                    b"\n}",
                    b'"}}\n' if wrapped else b'"}',
                ]
                for idx_t, tok_b in enumerate(tail_chunks):
                    bank = tracker.step_token_bytes(tok_b)
                    self.assertEqual(bank, "Base", f"tail token {10 + idx_t} ({tok_b!r}) must revert to Base")
                    self.assertEqual(tracker.phase, EditHingePhase.NEW_STRING_BODY)

    def test_straddled_open_quote_and_short_new_string_close_cleanly(self) -> None:
        # 1. Single BPE token straddling `": "first` counts as value token 0 -> `"ExoPayload:edit"`,
        #    and closing `"` after only 2 value tokens immediately restores `"Base"` on `, "replace_all": true}`.
        tracker = EditNewStringHingeTracker()
        self.assertEqual(tracker.step_token_bytes(b'{"file_path":"a.rs","old_string":"x","new_string'), "Base")
        self.assertEqual(tracker.step_token_bytes(b'": "first'), EDIT_PAYLOAD_BANK)
        self.assertEqual(tracker.new_string_val_tokens, 1)
        self.assertEqual(tracker.step_token_bytes(b'_second"'), EDIT_PAYLOAD_BANK)
        self.assertEqual(tracker.new_string_val_tokens, 2)
        self.assertEqual(tracker.step_token_bytes(b', "replace_all": true}'), "Base")
        self.assertEqual(tracker.phase, EditHingePhase.NEW_STRING_BODY)

        # 2. Empty `"new_string": ""` has 0 value bytes and stays `"Base"` throughout.
        empty_tracker = EditNewStringHingeTracker()
        banks = empty_tracker.classify_token_bytes_stream(
            [b'{"file_path":"a.rs","old_string":"dead_code","new_string":', b'""', b"}"]
        )
        self.assertEqual(banks, ["Base", "Base", "Base"])
        self.assertEqual(empty_tracker.new_string_val_tokens, 0)

    def test_live_decode_guided_replay_snapshot_replay_siblings_and_raw_bank_parity(self) -> None:
        """Verify physical `"Base" -> "ExoPayload:edit"(10) -> "Base"` actuation and bit-exact KV/logit
        parity across live `tml-native-tools` generation, `GuidedReplay`, cold `ReplayFromSnapshot`,
        single-stream `consume_token`, and `generate_deflated_siblings`, while preserving raw non-JSON
        `"ExoPayload:edit"` unit-test semantics.
        """
        cart = _make_edit_hinge_cartridge(d_model=64)
        _, _, engine = fresh_mini_engine(cartridge_bundle=cart)
        try:
            encode = engine.plain_codec.encode_plain
            prefix = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *encode("fix"), TOK_END_MESSAGE]

            # 0. Raw non-JSON synthetic token & prompt forwards on `"ExoPayload:edit"` remain un-modulated:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "raw_base", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "raw_edit", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
            )
            engine.consume_token("Base", 61, slot_id="raw_base")
            engine.consume_token("ExoPayload:edit", 61, slot_id="raw_edit")
            raw_diff = float(
                (engine._kv_slots["raw_edit"].last_logits - engine._kv_slots["raw_base"].last_logits).abs().max().item()
            )
            self.assertGreater(raw_diff, 1e-5, "raw non-JSON consume_token('ExoPayload:edit', 61) must actuate bank")

            # Build a `tml-native-tools` `edit` JSON payload with an escaped `"new_string"` trap inside
            # `old_string` and a 12-char (12-token in miniature ByteLevel vocab: 10 hinge + 2 body) `new_string`:
            payload_obj = {
                "name": "edit",
                "args": {
                    "path": "a.rs",
                    "old_string": '"new_string":"x"',
                    "new_string": "0123456789AB",
                },
            }
            payload_text = json.dumps(payload_obj, separators=(",", ":"))
            payload_ids = encode(payload_text)
            cot_text = "fix"
            cot_ids = encode(cot_text)
            hdr_ids = encode("edit")

            # Verify token-level physical bank schedule produced by `EditNewStringHingeTracker`:
            ref_tracker = EditNewStringHingeTracker()
            expected_phys_banks = [
                ref_tracker.step_token_bytes(engine._raw_token_bytes(t)) for t in payload_ids
            ]
            self.assertEqual(expected_phys_banks.count(EDIT_PAYLOAD_BANK), 10)
            hinge_indices = [i for i, b in enumerate(expected_phys_banks) if b == EDIT_PAYLOAD_BANK]
            self.assertEqual(hinge_indices, list(range(hinge_indices[0], hinge_indices[0] + 10)))
            hinge_decoded = "".join(
                engine._raw_token_bytes(payload_ids[i]).decode("utf-8") for i in hinge_indices
            )
            self.assertEqual(hinge_decoded, "0123456789")

            # 1. Ground-truth manual slot (`slot_manual_ref`) forwarding physical banks explicitly,
            #    vs un-gated control slot (`slot_all_edit_ctrl`) forwarding all payload tokens on `ExoPayload:edit`:
            for sid in ("slot_manual_ref", "slot_all_edit_ctrl", "slot_live", "slot_guided", "slot_consume"):
                handle_inkling_worker_request(
                    engine,
                    {"op": "prefill", "kv_slot": sid, "bank": "Base", "token_batches": [prefix], "reset_kv": True},
                )

            open_ids = [TOK_MESSAGE_MODEL, * encode("<|unused_pad|>")[:0]]
            from inkling_worker.engine import TOK_CONTENT_THINKING

            turn_prefix_spans = [
                ("Base", [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, *cot_ids]),
                ("OrientTrunk", [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, *hdr_ids, TOK_INVOKE_TOOL_JSON]),
            ]
            for sid in ("slot_manual_ref", "slot_all_edit_ctrl"):
                for b_k, tids in turn_prefix_spans:
                    engine._forward_tokens(b_k, tids, slot_id=sid, _bypass_edit_hinge=True)
            for tid, phys_b in zip(payload_ids, expected_phys_banks, strict=True):
                engine._forward_tokens(phys_b, [tid], slot_id="slot_manual_ref", _bypass_edit_hinge=True)
            engine._forward_tokens(
                "Base", [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING], slot_id="slot_manual_ref", _bypass_edit_hinge=True
            )

            engine._forward_tokens("ExoPayload:edit", payload_ids, slot_id="slot_all_edit_ctrl", _bypass_edit_hinge=True)
            engine._forward_tokens(
                "Base", [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING], slot_id="slot_all_edit_ctrl", _bypass_edit_hinge=True
            )

            ctrl_kv_diff, _ = max_cache_and_conv_diff(
                engine._kv_slots["slot_manual_ref"].cache,
                engine._kv_slots["slot_all_edit_ctrl"].cache,
            )
            self.assertGreater(ctrl_kv_diff, 1e-4, "10-token hinge KV must differ from un-gated full-payload edit bank")

            # 2. Live `generate_span` under `wire_profile="tml-native-tools"`:
            branches = [
                {
                    "channel": ch,
                    "payload_bank": f"ExoPayload:{ch}",
                    "payload_grammar": "Unconstrained",
                    "max_payload_tokens": 256,
                    "plan_gear_shift": None,
                }
                for ch in ("bash", "read", "edit", "rg", "respond")
            ]
            live_draws = [
                *cot_ids,
                TOK_END_MESSAGE,
                *hdr_ids,
                TOK_INVOKE_TOOL_JSON,
                *payload_ids,
                TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING,
            ]
            with mock.patch.object(
                engine,
                "_sample_from_logits",
                side_effect=lambda logits, _d=live_draws, **kw: _d.pop(0),
            ):
                out_live = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_span",
                        "kv_slot": "slot_live",
                        "wire_profile": "tml-native-tools",
                        "role_stance_bank": "ExoRole:implementer",
                        "orient_bank": "OrientTrunk",
                        "effort": "0.99",
                        "branches": branches,
                    },
                )
            self.assertEqual(live_draws, [])
            self.assertEqual(out_live["channel"], "edit")
            self.assertEqual(out_live["raw_payload"], payload_text)

            # Logical `PenSpanRecord` and `session_token_banks` stay `"ExoPayload:edit"` (`0` protocol churn):
            pay_spans = [sp for sp in out_live["spans"] if sp["phase"] == "PayloadBody"]
            self.assertEqual(pay_spans[0]["producer_bank"], EDIT_PAYLOAD_BANK)
            self.assertEqual(pay_spans[0]["consumer_bank"], EDIT_PAYLOAD_BANK)
            self.assertEqual(pay_spans[-1]["consumer_bank"], "Base")
            flat_banks = [sp["consumer_bank"] for sp in out_live["spans"] for _ in sp["token_ids"]]
            st_live = engine._kv_slots["slot_live"]
            self.assertEqual(st_live.session_token_banks[len(prefix) :], flat_banks)

            kv_live, conv_live = max_cache_and_conv_diff(
                engine._kv_slots["slot_manual_ref"].cache, st_live.cache
            )
            logit_live = float(
                (engine._kv_slots["slot_manual_ref"].last_logits - st_live.last_logits).abs().max().item()
            )
            self.assertLess(kv_live, 1e-5)
            self.assertLess(conv_live, 1e-5)
            self.assertLess(logit_live, 1e-5)

            # 3. `GuidedReplay` parity (`decode_tml_native_bash_guided_replay` -> `_forward_tokens`):
            out_guided = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "kv_slot": "slot_guided",
                    "wire_profile": "tml-native-tools",
                    "role_stance_bank": "ExoRole:implementer",
                    "orient_bank": "OrientTrunk",
                    "effort": "0.99",
                    "branches": branches,
                    "turn_actuation": {
                        "mode": "guided_replay",
                        "channel": "edit",
                        "orient_thinking_md": cot_text,
                        "raw_payload": payload_text,
                    },
                },
            )
            self.assertEqual(out_guided["turn_origin"], "guided_replay")
            st_guided = engine._kv_slots["slot_guided"]
            self.assertEqual(st_guided.session_token_banks, st_live.session_token_banks)
            kv_guided, conv_guided = max_cache_and_conv_diff(st_live.cache, st_guided.cache)
            logit_guided = float((st_live.last_logits - st_guided.last_logits).abs().max().item())
            self.assertLess(kv_guided, 1e-5)
            self.assertLess(conv_guided, 1e-5)
            self.assertLess(logit_guided, 1e-5)

            # 4. Single-stream `consume_token` parity after `TOK_INVOKE_TOOL_JSON`:
            for b_k, tids in turn_prefix_spans:
                for t_id in tids:
                    engine.consume_token(b_k, t_id, slot_id="slot_consume")
            for t_id in payload_ids:
                engine.consume_token(EDIT_PAYLOAD_BANK, t_id, slot_id="slot_consume")
            for t_id in (TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING):
                engine.consume_token("Base", t_id, slot_id="slot_consume")
            st_consume = engine._kv_slots["slot_consume"]
            self.assertEqual(st_consume.session_token_banks, st_live.session_token_banks)
            kv_cons, conv_cons = max_cache_and_conv_diff(st_live.cache, st_consume.cache)
            logit_cons = float((st_live.last_logits - st_consume.last_logits).abs().max().item())
            self.assertLess(kv_cons, 1e-5)
            self.assertLess(conv_cons, 1e-5)
            self.assertLess(logit_cons, 1e-5)

            # 5. Cold `ReplayFromSnapshot` parity (evicted snapshot recomputing from logical spans):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "slot_snap_replay", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
            )
            prefix_pairs = list(
                zip(
                    engine._kv_slots["slot_snap_replay"].session_token_banks,
                    engine._kv_slots["slot_snap_replay"].session_token_ids,
                )
            )
            exp_sha = compute_token_pair_prefix_sha256(
                prefix_pairs, getattr(engine.sidecar_bank, "verified_release", None)
            )
            engine._kv_slots["slot_snap_replay"].snapshots.clear()
            engine._kv_slots["slot_snap_replay"].auto_snapshots.clear()
            # Also force full cold recompute from `0` by poisoning + recovering or clearing cache:
            engine._kv_slots["slot_snap_replay"].cache = None
            full_spans = [
                {"bank": "Base", "token_ids": prefix},
                *(
                    {"bank": sp["consumer_bank"], "token_ids": sp["token_ids"]}
                    for sp in out_live["spans"]
                ),
            ]
            empty_sha = compute_token_pair_prefix_sha256(
                [], getattr(engine.sidecar_bank, "verified_release", None)
            )
            handle_inkling_worker_request(
                engine,
                {
                    "op": "replay_from_snapshot",
                    "kv_slot": "slot_snap_replay",
                    "snapshot_id": "evicted_pre_turn",
                    "prefix_unchanged_tokens": 0,
                    "expected_prefix_sha256": empty_sha,
                    "suffix_spans": full_spans,
                },
            )
            st_snap = engine._kv_slots["slot_snap_replay"]
            self.assertEqual(st_snap.session_token_banks, st_live.session_token_banks)
            kv_snap, conv_snap = max_cache_and_conv_diff(st_live.cache, st_snap.cache)
            logit_snap = float((st_live.last_logits - st_snap.last_logits).abs().max().item())
            self.assertLess(kv_snap, 1e-5)
            self.assertLess(conv_snap, 1e-5)
            self.assertLess(logit_snap, 1e-5)

            # 6. Batched `generate_deflated_siblings` under `wire_profile="tml-native-tools"` (`gamma=0` sham):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "slot_sib_src", "bank": "Base", "token_batches": [prefix], "reset_kv": True},
            )
            sib_draws = [
                *cot_ids,
                TOK_END_MESSAGE,
                *hdr_ids,
                TOK_INVOKE_TOOL_JSON,
                *payload_ids,
                TOK_END_MESSAGE,
                TOK_MODEL_END_SAMPLING,
            ]
            with mock.patch.object(
                engine,
                "_sample_from_logits",
                side_effect=lambda logits, _d=sib_draws, **kw: _d.pop(0),
            ):
                out_sib = handle_inkling_worker_request(
                    engine,
                    {
                        "op": "generate_deflated_siblings",
                        "kv_slot": "slot_sib_src",
                        "k_siblings": 1,
                        "stem_tokens": 2,
                        "arm": "sham_deflate",
                        "gamma": 0.0,
                        "target_kv_slots": ["slot_sib_dst"],
                        "base_turn": {
                            "wire_profile": "tml-native-tools",
                            "role_stance_bank": "ExoRole:implementer",
                            "orient_bank": "OrientTrunk",
                            "effort": "0.99",
                            "branches": branches,
                        },
                    },
                )
            self.assertEqual(sib_draws, [])
            self.assertEqual(out_sib["siblings"][0]["channel"], "edit")
            st_sib = engine._kv_slots["slot_sib_dst"]
            self.assertEqual(st_sib.session_token_banks, st_live.session_token_banks)
            kv_sib, conv_sib = max_cache_and_conv_diff(st_live.cache, st_sib.cache)
            logit_sib = float((st_live.last_logits - st_sib.last_logits).abs().max().item())
            self.assertLess(kv_sib, 1e-5)
            self.assertLess(conv_sib, 1e-5)
            self.assertLess(logit_sib, 1e-5)
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
