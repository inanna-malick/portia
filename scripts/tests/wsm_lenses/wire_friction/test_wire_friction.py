#!/usr/bin/env python3
"""Fast CPU unit tests (< 5s) for all 5 `H = 0` Cognitive Wire-Friction Detectors,
multi-format transcript loaders (`portia-sql`, `portia-exo`, generic `spans`),
4-panel `.png` Flamegraph Card, and CLI workbench dispatch.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

SCRIPTS_DIR = Path(__file__).resolve().parents[3]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from mech_interp.wire_friction import (  # noqa: E402
    TranscriptSpan,
    analyze_action_span_motor_tax,
    analyze_span_causal_order,
    classify_action_token_is_structural,
    classify_layerwise_margin_curve,
    compute_dead_weight_flamegraph,
    compute_intra_span_key_collision_density,
    compute_span_deltanet_thrash_from_projections,
    compute_swa_eviction_casualties,
    load_episodes_from_transcript,
    profile_transcript_wire_friction,
)


class _ToyWordTokenizer:
    def __init__(self) -> None:
        vocab_tokens = [
            "<pad>", "<eos>", "<|im_start|>", "<|im_end|>", "user", "assistant",
            "<tool_response>", "</tool_response>", "<think>", "</think>", "<sql>", "</sql>",
            "<result>", "</result>", "\n", " ", "{", "}", "[", "]", '"', ":", ",", '"},{',
            '\\"', "\\n", "SELECT", "FROM", "WHERE", "RETURN", "incidents", "id", "bps",
            "cid", "notnull", "has_default", "pk", "0", "1", "101", "500", "rows", "columns",
        ]
        self._vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
        self._inv = {idx: tok for idx, tok in enumerate(vocab_tokens)}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        out: list[int] = []
        i = 0
        # Greedy longest-piece match over toy vocabulary, fallback to deterministic hash bucket
        sorted_keys = sorted(self._vocab.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for k in sorted_keys:
                if k and text.startswith(k, i):
                    out.append(self._vocab[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                out.append(28 + (ord(ch) % 14))
                i += 1
        return out or [15]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return "".join(self._inv.get(int(idx), "x") for idx in ids)


class WireFrictionDetectorTests(unittest.TestCase):
    def test_detector1_deltanet_thrash_and_key_collision_vs_orthogonal_table(self) -> None:
        torch.manual_seed(7)
        T, H, d_k, d_v = 48, 4, 32, 16
        # Partition R^32 into two orthogonal subspaces so Span A [0, 24) repeats 6 keys 4x
        # while Span B [24, 48) writes 24 mutually orthogonal keys in the complementary subspace.
        q_full, _ = torch.linalg.qr(torch.randn(H, d_k, d_k))  # [H, 32, 32] orthonormal columns
        base_keys = q_full[:, :, :6].permute(2, 0, 1).contiguous()   # [6, H, 32]
        k_thrash = base_keys.repeat(4, 1, 1) + 0.01 * torch.randn(24, H, d_k)
        k_clean = q_full[:, :, 6:30].permute(2, 0, 1).contiguous()  # [24, H, 32]

        k_all = torch.cat([k_thrash, k_clean], dim=0)
        v_all = torch.randn(T, H, d_v)
        alpha = torch.full((T, H), 0.99)
        beta = torch.full((T, H), 0.85)

        res = compute_span_deltanet_thrash_from_projections(
            k_all, v_all, alpha, beta, [("json_rows", 0, 24), ("psql_rows", 24, 48)]
        )
        col_json, _ = compute_intra_span_key_collision_density(k_all, 0, 24)
        col_psql, _ = compute_intra_span_key_collision_density(k_all, 24, 48)

        self.assertGreater(res["json_rows"]["thrash_ratio"], 3.0)
        self.assertLess(res["psql_rows"]["thrash_ratio"], 1.0)
        self.assertGreater(res["json_rows"]["thrash_ratio"], 4.0 * res["psql_rows"]["thrash_ratio"])
        self.assertGreaterEqual(col_json, 0.24)
        self.assertEqual(col_psql, 0.0)

    def test_detector1b_swa_eviction_casualty_ranks_bloated_middle_span_first(self) -> None:
        spans = [
            TranscriptSpan("goal_file", "goal_file", "prompt", "x", tok_lo=0, tok_hi=40),
            TranscriptSpan("bloated_pytest", "bloated_pytest", "observation", "x", tok_lo=40, tok_hi=240),
            TranscriptSpan("surgical_read", "surgical_read", "observation", "x", tok_lo=240, tok_hi=290),
            TranscriptSpan("edit_cursor", "edit_cursor", "action", "x", tok_lo=290, tok_hi=310),
        ]
        # Cursor at t=290 with SWA window W=128 -> `goal_file` [0, 40) is >128 tokens old!
        mass = torch.zeros(310, dtype=torch.float32)
        mass[5:35] = 2.0    # High Global-GQA mass on evicted `goal_file`
        mass[40:240] = 0.01  # Near-zero mass on 200-token `bloated_pytest`
        mass[240:290] = 1.2  # Strong mass on `surgical_read`

        saliency_share = {
            "goal_file": 0.45,
            "bloated_pytest": 0.02,
            "surgical_read": 0.53,
        }
        casualties = compute_swa_eviction_casualties(
            spans=spans,
            decision_cursors=[("edit_cursor", 290)],
            cursor_gqa_token_mass={290: mass},
            span_saliency_share=saliency_share,
            swa_window=128,
        )
        self.assertEqual(len(casualties), 1)
        rec = casualties[0]
        self.assertEqual(rec.casualty_span_id, "goal_file")
        self.assertEqual(rec.top_blocker_span_id, "bloated_pytest")
        # EvictionBlame(bloated_pytest) = 200 * (1 - 0.02) = 196.0 >> EvictionBlame(surgical_read) = 50 * 0.47 = 23.5
        self.assertAlmostEqual(rec.top_blocker_blame, 196.0, places=3)
        self.assertGreater(rec.top_blocker_blame, rec.ranked_eviction_blame[1]["eviction_blame"] * 5.0)

    def test_detector2_dead_weight_bloat_catches_pragma_boilerplate_and_spares_ddl(self) -> None:
        spans = [
            TranscriptSpan("prompt", "prompt", "prompt", "p", tok_lo=0, tok_hi=20),
            TranscriptSpan("dead_pragma", "dead_pragma", "observation", "d", tok_lo=20, tok_hi=70),
            TranscriptSpan("live_ddl", "live_ddl", "observation", "l", tok_lo=70, tok_hi=90),
            TranscriptSpan("sql_act", "sql_act", "action", "a", tok_lo=90, tok_hi=100),
        ]
        atp = torch.zeros(100, dtype=torch.float32)
        gqa = torch.zeros(100, dtype=torch.float32)
        atp[1:20] = 1.5
        gqa[1:20] = 1.5
        # `dead_pragma` [20, 70) = 50% of tokens, near-zero saliency -> BloatRatio >> 5.0
        atp[20:70] = 0.002
        gqa[20:70] = 0.002
        # `live_ddl` [70, 90) = 20% of tokens, high saliency -> BloatRatio < 1.0
        atp[70:90] = 3.0
        gqa[70:90] = 3.0
        decoded = ["tok"] * 20 + ['"notnull"', ":", "1", '"has_default"', ":", "0"] * 8 + ["{", "}"] + ["CREATE"] * 30

        res = compute_dead_weight_flamegraph(
            spans=spans,
            total_tokens=100,
            token_atp_scores=atp,
            token_gqa_scores=gqa,
            decoded_tokens=decoded,
            max_cursor_tok_idx=90,
        )
        by_id = {r.span_id: r for r in res}
        self.assertTrue(by_id["dead_pragma"].flagged_dead_weight)
        self.assertGreaterEqual(by_id["dead_pragma"].effective_bloat_ratio, 5.0)
        self.assertFalse(by_id["live_ddl"].flagged_dead_weight)
        self.assertFalse(by_id["sql_act"].flagged_dead_weight)

    def test_detector3_washout_vs_missing_affordance_classifier(self) -> None:
        missing = classify_layerwise_margin_curve(
            cursor_id="c0",
            span_id="sql_filter",
            cursor_tok_idx=12,
            target_token="enterprise",
            target_tok_id=10,
            foil_token="gold",
            foil_tok_id=11,
            layer_margins=[-0.4, 0.1, 0.35, 0.55, 0.42, 0.20],
        )
        self.assertEqual(missing.classification, "MISSING_WIRE_AFFORDANCE")

        late_heads = [
            {"head_label": "L05.H02", "layer": 5, "head_idx": 2, "head_dla": -1.9, "top_attended_span_id": "json_rows", "top_source_tokens": []},
            {"head_label": "L04.H01", "layer": 4, "head_idx": 1, "head_dla": -1.1, "top_attended_span_id": "json_rows", "top_source_tokens": []},
            {"head_label": "L05.H00", "layer": 5, "head_idx": 0, "head_dla": -0.6, "top_attended_span_id": "pragma_obs", "top_source_tokens": []},
            {"head_label": "L01.H03", "layer": 1, "head_idx": 3, "head_dla": -2.5, "top_attended_span_id": "early_ignored", "top_source_tokens": []},
        ]
        washout = classify_layerwise_margin_curve(
            cursor_id="c1",
            span_id="sql_join",
            cursor_tok_idx=44,
            target_token="child_id",
            target_tok_id=20,
            foil_token="*",
            foil_tok_id=21,
            layer_margins=[0.5, 2.2, 5.4, 4.8, 2.6, 1.1],
            late_gqa_head_candidates=late_heads,
        )
        self.assertEqual(washout.classification, "LATE_CLUTTER_WASHOUT")
        self.assertAlmostEqual(washout.washout_drop, 4.3, places=4)
        self.assertEqual([h["head_label"] for h in washout.overwriting_gqa_heads], ["L05.H02", "L04.H01", "L05.H00"])

        clean = classify_layerwise_margin_curve(
            cursor_id="c2",
            span_id="sql_clean",
            cursor_tok_idx=30,
            target_token="SELECT",
            target_tok_id=26,
            foil_token="WITH",
            foil_tok_id=27,
            layer_margins=[0.8, 2.1, 4.0, 5.2, 5.8],
        )
        self.assertEqual(clean.classification, "CLEAN_RESOLUTION")

    def test_detector4_and_detector5_motor_tax_and_causal_inversion(self) -> None:
        self.assertTrue(classify_action_token_is_structural('{"'))
        self.assertTrue(classify_action_token_is_structural('\\"'))
        self.assertTrue(classify_action_token_is_structural("</result>"))
        self.assertFalse(classify_action_token_is_structural("SELECT", has_json_enclosure=False))
        self.assertFalse(classify_action_token_is_structural(",", has_json_enclosure=False))

        # Build synthetic logits [12, 8] where JSON/escape tokens have flat high-entropy rows (3 bits)
        # and semantic tokens have sharp low-entropy rows.
        decoded = ["PROMPT", "{", '"', "rows", '"', ":", "[", '"', '\\"', "ok", '\\"', "]", "}"]
        tok_ids = [0, 1, 2, 3, 2, 4, 5, 2, 6, 7, 6, 5, 1]
        logits = torch.zeros((len(tok_ids), 8), dtype=torch.float32)
        for pos in range(1, len(tok_ids)):
            is_syn = classify_action_token_is_structural(decoded[pos], has_json_enclosure=True)
            if not is_syn:
                logits[pos - 1, tok_ids[pos]] = 8.0  # near-zero NLL & entropy on semantic tokens

        mt = analyze_action_span_motor_tax(
            span_id="cursive_res",
            label="cursive_res",
            kind="action",
            tok_lo=1,
            tok_hi=len(tok_ids),
            token_ids=tok_ids,
            decoded_tokens=decoded,
            all_logits=logits,
        )
        self.assertTrue(mt.flagged_motor_tax)
        self.assertGreater(mt.syntax_token_pct, 70.0)
        self.assertGreater(mt.syntax_nll_bits_pct, 90.0)
        self.assertAlmostEqual(mt.peak_syntax_entropy_bits, math.log2(8.0), places=3)

        # Detector 5: Front-loaded semantic entropy >> late semantic entropy (>= 2.0x)
        inv = analyze_span_causal_order(
            span_id="blind_select",
            label="blind_select",
            kind="action",
            semantic_tokens=["col_guess_1", "col_guess_2", "col_guess_3", "col_guess_4", "FROM", "known_table", "WHERE", "active"],
            semantic_entropies_bits=[3.2, 2.8, 2.7, 2.5, 0.3, 0.4, 0.35, 0.25],
        )
        self.assertTrue(inv.flagged_causal_inversion)
        self.assertGreater(inv.inversion_ratio, 6.0)

        balanced = analyze_span_causal_order(
            span_id="scoped_select",
            label="scoped_select",
            kind="action",
            semantic_tokens=["tables", "incidents", "SELECT", "id", "bps", "FROM", "incidents", "WHERE"],
            semantic_entropies_bits=[0.35, 0.40, 0.30, 0.45, 0.35, 0.25, 0.30, 0.28],
        )
        self.assertFalse(balanced.flagged_causal_inversion)

    def test_socket_and_quoted_tool_marker_are_not_observations(self) -> None:
        from portia_schemas.nursery_report import sql_socket_envelope

        socket = sql_socket_envelope("sqlite3", "read-only", "colleague session")
        prompt = "<|im_start|>user\nQuote <tool_response>rows</tool_response> literally.<|im_end|>\n"
        observation = "<|im_start|>user\n<tool_response>rows</tool_response><|im_end|>\n"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wire.json"
            path.write_text(json.dumps({"wire_text": socket + prompt + observation}))
            self.assertEqual([s.kind for s in load_episodes_from_transcript(path)[0].spans],
                             ["context", "prompt", "observation"])
            path.write_text(json.dumps({"spans": [
                {"kind": "unknown", "text": socket},
                {"kind": "unknown", "text": prompt},
                {"kind": "unknown", "text": observation},
                {"kind": "unknown", "text": "<tool_response>rows</tool_response>"},
                {"kind": "observation", "text": "plain raw body"},
            ]}))
            self.assertEqual([s.kind for s in load_episodes_from_transcript(path)[0].spans],
                             ["context", "context", "observation", "observation", "observation"])

    def test_multi_format_transcript_loaders_and_e2e_cpu_flamegraph(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 1. Generic spans JSONL
            gen_jl = tmp_p / "generic.jsonl"
            gen_jl.write_text(
                json.dumps({
                    "episode_id": "ep_gen",
                    "spans": [
                        {"label": "prompt", "kind": "prompt", "text": "Inspect incidents\n"},
                        {"label": "pragma_obs", "kind": "observation", "text": '{"cid":0,"notnull":1,"has_default":0,"pk":1}{"cid":1,"notnull":1,"has_default":0,"pk":0}'},
                        {"label": "result_json", "kind": "action", "text": '{"columns":["id"],"rows":[{"id":101},{"id":500}]}'},
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            # 2. portia-exo turns.jsonl
            exo_jl = tmp_p / "turns.jsonl"
            exo_jl.write_text(
                "\n".join([
                    json.dumps({"episode_id": "exo_1", "turn_id": 0, "prompt": "Fix bug", "channel": "read", "payload": "src/lib.rs", "obs_preview": "fn main() {}"}),
                    json.dumps({"episode_id": "exo_1", "turn_id": 1, "channel": "edit", "payload": '{"old":"a\\nb","new":"c\\nd"}', "obs_preview": "ok"}),
                ]) + "\n",
                encoding="utf-8",
            )
            # 3. portia-sql ChatML eval_transcript.jsonl
            sql_jl = tmp_p / "eval_transcript_sample.jsonl"
            sql_jl.write_text(
                json.dumps({
                    "item_id": "sql_1",
                    "wire_text": (
                        "<|im_start|>user\nCount incidents<|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n[MODE: Read]\nPlan: query\n</think>\n<sql>\nSELECT id FROM incidents\n</sql><|im_end|>\n"
                        "<|im_start|>user\n<tool_response>\nid\n101\n</tool_response><|im_end|>\n"
                        "<|im_start|>assistant\n<think>\n[MODE: Result]\nPlan: done\n</think>\n<result>\nRETURN\n</result><|im_end|>\n"
                    ),
                }) + "\n",
                encoding="utf-8",
            )

            self.assertEqual(len(load_episodes_from_transcript(gen_jl)[0].spans), 3)
            self.assertEqual(len(load_episodes_from_transcript(exo_jl)[0].spans), 5)
            self.assertEqual(len(load_episodes_from_transcript(sql_jl)[0].spans), 4)

            # Tiny 2-layer CPU Qwen3 model end-to-end report + 4-panel .png generation (< 1s)
            torch.manual_seed(11)
            cfg = Qwen3Config(
                vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=256,
            )
            toy_model = Qwen3ForCausalLM(cfg).eval()
            toy_tok = _ToyWordTokenizer()

            out_dir = tmp_p / "out_card"
            rep = profile_transcript_wire_friction(
                toy_model,
                toy_tok,
                gen_jl,
                out_dir=out_dir,
                model_id="toy-qwen3-cpu",
                swa_window=16,
            )
            self.assertEqual(rep["schema_version"], "portia-wire-friction-v1")
            self.assertTrue(Path(rep["figure_path"]).is_file())
            self.assertGreater(Path(rep["figure_path"]).stat().st_size, 10_000)
            self.assertTrue(Path(rep["report_json_path"]).is_file())
            self.assertGreaterEqual(len(rep["warnings"]), 1)

            # Verify zero residual hooks left on model after profiling
            for mod in toy_model.modules():
                self.assertEqual(len(mod._forward_hooks), 0)
                self.assertEqual(len(mod._forward_pre_hooks), 0)

            # Verify CLI workbench dispatch works through both public patch paths
            import portia_mech_interp_workbench as entrypoint
            from mech_interp import workbench

            argv = ["wb", "wire-friction", "--transcript", str(gen_jl), "--out-dir", str(out_dir)]
            for mod_name, caller in [("portia_mech_interp_workbench", workbench), ("mech_interp.workbench", entrypoint)]:
                with patch.object(sys, "argv", argv), patch(mod_name + ".cmd_wire_friction") as cmd_mock:
                    caller.main()
                    cmd_mock.assert_called_once()
                    self.assertEqual(cmd_mock.call_args.args[0].transcript, str(gen_jl))


if __name__ == "__main__":
    unittest.main()
