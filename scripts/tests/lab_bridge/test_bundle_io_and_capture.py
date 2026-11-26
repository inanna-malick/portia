"""Tests for `D1` `bundle_io` (`DuckDB (Parquet) ⋈ Mmap .safetensors`) and `D2` Ticket-1 `CaptureSpec`."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.torch import save_file
import torch

from inkling_lab import (
    ANCHORS_ARROW_SCHEMA,
    ATTN_SPANS_ARROW_SCHEMA,
    EXPERT_FIRES_ARROW_SCHEMA,
    VALID_ANCHOR_KINDS,
    AnchorRecord,
    AttnSpanRecord,
    ExpertFireRecord,
    count_registered_hooks,
    load_inkling_model_and_tokenizer,
    open_bundle_duckdb,
    parse_tml_effort,
    query_anchor_tensors,
    run_capture_spec,
    unwrap_inkling_text_model,
    validate_unified_bundle,
    write_unified_bundle,
)
from inkling_lab.__main__ import main as inkling_lab_main
from inkling_lab.capture_runner import (
    _compute_global_hub_probs_with_sink,
    _compute_v41_whitened_lag4_cos_at_anchors,
)
from inkling_worker.deflation import INKLING_CARRIER_OUTLIER_COORDS
from inkling_worker.self_test import (
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)


class BundleIoAndCaptureSuite(unittest.TestCase):
    def test_effort_milli_scalar_and_preset_parsing(self) -> None:
        self.assertAlmostEqual(parse_tml_effort(990), 0.99)
        self.assertAlmostEqual(parse_tml_effort(900), 0.90)
        self.assertAlmostEqual(parse_tml_effort(0), 0.0)
        self.assertAlmostEqual(parse_tml_effort("high"), 0.90)
        self.assertAlmostEqual(parse_tml_effort("xhigh"), 0.99)
        self.assertAlmostEqual(parse_tml_effort(0.7), 0.70)
        with self.assertRaises(ValueError):
            parse_tml_effort(1000)

    def test_parquet_float_vector_column_rejected_and_mmap_query_under_20ms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "bundle"
            anchors = [
                AnchorRecord(
                    anchor_id=0,
                    parent_anchor_id=None,
                    run_id="r1",
                    task_id="t1",
                    arm="stock",
                    habitat="Python",
                    anchor_kind="turn_open_think",
                    tok_idx=4,
                    h0_pass=True,
                ),
                AnchorRecord(
                    anchor_id=1,
                    parent_anchor_id=0,
                    run_id="r1",
                    task_id="t1_pass",
                    arm="patch",
                    habitat="Python",
                    anchor_kind="cot_end_handoff",
                    tok_idx=9,
                    h0_pass=True,
                ),
                AnchorRecord(
                    anchor_id=2,
                    parent_anchor_id=0,
                    run_id="r1",
                    task_id="t1_fail",
                    arm="sham",
                    habitat="Python",
                    anchor_kind="cot_end_handoff",
                    tok_idx=9,
                    h0_pass=False,
                ),
            ]
            mlp_in = torch.randn(3, 4, 64, dtype=torch.float32)
            resid_post = torch.randn(3, 4, 64, dtype=torch.float32)
            paths = write_unified_bundle(
                bdir,
                anchors=anchors,
                mlp_in=mlp_in,
                resid_post=resid_post,
                site_visits=[5, 17, 41, 47],
                expert_fires=[
                    ExpertFireRecord(
                        anchor_id=1,
                        visit_idx=47,
                        layer=23,
                        top8_ids=[4, 39],
                        top8_weights=[5.0, 3.0],
                    )
                ],
                attn_spans=[
                    AttnSpanRecord(
                        anchor_id=1,
                        visit_idx=47,
                        head_id=0,
                        span_kind="goal_clause_0",
                        attn_mass=0.625,
                    )
                ],
            )

            self.assertEqual(pq.read_schema(paths.anchors_parquet), ANCHORS_ARROW_SCHEMA)
            self.assertEqual(pq.read_schema(paths.expert_fires_parquet), EXPERT_FIRES_ARROW_SCHEMA)
            self.assertEqual(pq.read_schema(paths.attn_spans_parquet), ATTN_SPANS_ARROW_SCHEMA)

            res = query_anchor_tensors(
                bdir,
                sql_where="parent_anchor_id = 0",
                einops_pattern="n s d -> n s d",
            )
            self.assertLess(res.elapsed_ms, 20.0)
            self.assertEqual(res.anchor_ids.tolist(), [1, 2])
            self.assertEqual(res.mlp_in.dtype, torch.bfloat16)
            self.assertEqual(tuple(res.mlp_in.shape), (2, 4, 64))
            self.assertTrue(
                torch.allclose(res.mlp_in[0], mlp_in[1].to(torch.bfloat16), atol=0.0, rtol=0.0)
            )

            flat_res = query_anchor_tensors(
                bdir,
                sql_where="anchor_id = 1",
                einops_pattern="n s d -> (n s) d",
            )
            self.assertEqual(tuple(flat_res["resid_post"].shape), (4, 64))

            # Thread-safe concurrent `query_anchor_tensors` across 4 worker threads (`Beta P2-4a`):
            def _worker_q(aid: int) -> list[int]:
                r = query_anchor_tensors(bdir, sql_where=f"anchor_id = {aid}")
                return r.anchor_ids.tolist()

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_worker_q, idx % 3) for idx in range(12)]
                for idx, fut in enumerate(futs):
                    self.assertEqual(fut.result(), [idx % 3])

            # Injecting a forbidden float-vector column into `anchors.parquet` must fail validation:
            bad_tbl = pq.read_table(paths.anchors_parquet).append_column(
                pa.field("hidden_vec", pa.list_(pa.float32())),
                pa.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], type=pa.list_(pa.float32())),
            )
            pq.write_table(bad_tbl, paths.anchors_parquet)
            with self.assertRaisesRegex(ValueError, "Forbidden float-vector column"):
                validate_unified_bundle(bdir)

    def test_capture_spec_five_hinge_harvest_duckdb_parent_join_and_cli_entry(self) -> None:
        model, tokenizer, _ = build_miniature_inkling_components()
        self.assertEqual(count_registered_hooks(model), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle_dir = tmp_path / "cap_bundle"
            spec = {
                "items": [
                    {
                        "item_id": "probe_root",
                        "habitat": "Rust",
                        "prompt_wire": "Write a ring buffer ```rust\npub struct Ring;",
                        "named_token_spans": [
                            {"span_kind": "goal_clause_0", "start_token": 0, "end_token": 10},
                            {"span_kind": "self_prev_edits", "start_token": 10, "end_token": 16},
                        ],
                        "anchor_kinds": list(VALID_ANCHOR_KINDS),
                        "rollout_max_tokens": 8,
                        "effort": 990,
                        "h0_pass": True,
                    },
                    {
                        "item_id": "probe_sibling_pass",
                        "parent_item_id": "probe_root",
                        "habitat": "Rust",
                        "prompt_wire": "Write a ring buffer ```rust\npub struct Ring;",
                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "rollout_max_tokens": 6,
                        "effort": 900,
                        "h0_pass": True,
                    },
                    {
                        "item_id": "probe_sibling_fail",
                        "parent_item_id": "probe_root",
                        "habitat": "Rust",
                        "prompt_wire": "Write a ring buffer ```rust\npub struct Ring;",
                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "rollout_max_tokens": 6,
                        "effort": 900,
                        "h0_pass": False,
                        "bounced": True,
                    },
                    {
                        "item_id": "probe_multi_turn_tool",
                        "habitat": "Rust",
                        "prompt_wire": (
                            "<|message_user|><|content_text|>Check ring buffer```rust\npub struct Ring;```<|end_message|>"
                            "<|message_model|><|content_thinking|>Let me run tests first.<|end_message|>"
                            "<|message_tool|><|content_text|>cargo test: ok<|end_message|>"
                        ),
                        "anchor_kinds": list(VALID_ANCHOR_KINDS),
                        "rollout_max_tokens": 6,
                        "effort": 990,
                        "h0_pass": True,
                    },
                ],
                "out_dir": str(bundle_dir),
                "seed": 17,
            }

            paths = run_capture_spec(spec, model=model, tokenizer=tokenizer)
            self.assertEqual(count_registered_hooks(model), 0)
            stats = validate_unified_bundle(paths.bundle_dir)
            self.assertEqual(stats["n_sites"], 48)
            self.assertEqual(stats["hidden_size"], 64)
            self.assertGreaterEqual(stats["n_anchors"], 13)
            self.assertGreater(stats["n_expert_fires"], 0)
            self.assertGreater(stats["n_attn_spans"], 0)

            con = open_bundle_duckdb(paths.bundle_dir)
            try:
                # 1a. `probe_root` has NO `<|message_tool|>` after `cot_end` -> strictly omits `post_probe_digest` (never aliases EOS!):
                harvested_root = {
                    r[0]
                    for r in con.execute(
                        "SELECT DISTINCT anchor_kind FROM anchors WHERE task_id = 'probe_root'"
                    ).fetchall()
                }
                self.assertEqual(harvested_root, set(VALID_ANCHOR_KINDS) - {"post_probe_digest"})

                # 1b. `probe_multi_turn_tool` HAS `<|message_tool|>` after `cot_end` -> harvests all 5 hinges!
                harvested_tool = {
                    r[0]
                    for r in con.execute(
                        "SELECT DISTINCT anchor_kind FROM anchors WHERE task_id = 'probe_multi_turn_tool'"
                    ).fetchall()
                }
                self.assertEqual(harvested_tool, set(VALID_ANCHOR_KINDS))

                # 1c. Verify `opcode_margin_logits` populated on `cot_end_handoff` and `bounced` matches explicit metadata:
                handoff_margins = con.execute(
                    "SELECT opcode_margin_logits FROM anchors WHERE anchor_kind = 'cot_end_handoff'"
                ).fetchall()
                self.assertTrue(all(r[0] is not None for r in handoff_margins))
                root_bounced = con.execute(
                    "SELECT DISTINCT bounced FROM anchors WHERE task_id = 'probe_root'"
                ).fetchall()
                self.assertEqual(root_bounced, [(False,)])
                fail_bounced = con.execute(
                    "SELECT DISTINCT bounced FROM anchors WHERE task_id = 'probe_sibling_fail'"
                ).fetchall()
                self.assertEqual(fail_bounced, [(True,)])

                # 2. Verify 1-line DuckDB sibling Pass-vs-Fail `parent_anchor_id` self-join:
                sib_pairs = con.execute(
                    """
                    SELECT p.anchor_id, f.anchor_id, p.parent_anchor_id
                    FROM anchors p
                    JOIN anchors f
                      ON p.parent_anchor_id = f.parent_anchor_id
                     AND p.anchor_kind = f.anchor_kind
                     AND p.anchor_id != f.anchor_id
                    WHERE p.h0_pass = TRUE AND f.h0_pass = FALSE
                    """
                ).fetchall()
                self.assertEqual(len(sib_pairs), 1)

                # 3. Verify `WITH RECURSIVE` causal chain over `probe_root`'s 5 hinges:
                max_depth = con.execute(
                    """
                    WITH RECURSIVE tree AS (
                        SELECT anchor_id, parent_anchor_id, 1 AS depth
                        FROM anchors
                        WHERE task_id = 'probe_root' AND parent_anchor_id IS NULL
                        UNION ALL
                        SELECT c.anchor_id, c.parent_anchor_id, t.depth + 1
                        FROM anchors c
                        JOIN tree t ON c.parent_anchor_id = t.anchor_id
                        WHERE c.task_id = 'probe_root'
                    )
                    SELECT MAX(depth) FROM tree
                    """
                ).fetchone()[0]
                self.assertGreaterEqual(int(max_depth), 4)

                # 4. Verify Global-hub span attention (`L5=5, L11={11,23,35}, L17={17,29,41}, L23=47`):
                hub_visits = {
                    int(r[0])
                    for r in con.execute("SELECT DISTINCT visit_idx FROM attn_spans").fetchall()
                }
                self.assertEqual(hub_visits, {5, 11, 17, 23, 29, 35, 41, 47})
            finally:
                con.close()

            # 5. Slice `mlp_in` (`z`) for the Pass-vs-Fail sibling pair via `query_anchor_tensors`:
            pass_id, fail_id, _ = sib_pairs[0]
            sliced = query_anchor_tensors(
                paths.bundle_dir,
                sql_where=f"anchor_id IN ({int(pass_id)}, {int(fail_id)})",
            )
            self.assertEqual(tuple(sliced["mlp_in"].shape), (2, 48, 64))
            self.assertEqual(sliced["mlp_in"].dtype, torch.bfloat16)

            # 6. Also exercise `python -m inkling_lab capture --spec <json>` CLI entrypoint:
            ckpt_dir = save_miniature_inkling_checkpoint(tmp_path / "mini_ckpt")
            cli_out_dir = tmp_path / "cli_cap_bundle"
            spec_file = tmp_path / "capture_spec.json"
            cli_spec = {
                "items": [
                    {
                        "item_id": "cli_item",
                        "habitat": "SQL",
                        "prompt_wire": "SELECT 1;",
                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                        "rollout_max_tokens": 4,
                        "effort": 900,
                    }
                ],
                "out_dir": str(cli_out_dir),
                "site_steps": [5, 41, 47],
                "seed": 7,
            }
            spec_file.write_text(json.dumps(cli_spec), encoding="utf-8")
            rc = inkling_lab_main(
                [
                    "capture",
                    "--checkpoint-dir",
                    str(ckpt_dir),
                    "--spec",
                    str(spec_file),
                ]
            )
            self.assertEqual(rc, 0)
            cli_stats = validate_unified_bundle(cli_out_dir)
            self.assertEqual(cli_stats["n_sites"], 3)

    def test_anchor_only_global_hub_attention_and_d2304_outlier_masked_whitened_lag4_cos(self) -> None:
        model, _, _ = build_miniature_inkling_components()
        tm, cfg = unwrap_inkling_text_model(model)
        lyr5 = tm.layers[5]
        s_len = 24
        anchor_q = [3, 11, 23]
        with torch.no_grad():
            qh = torch.randn(1, s_len, cfg.hidden_size)
            kh = torch.randn(1, s_len, cfg.hidden_size)
            qi = lyr5.q_input_layernorm(qh)
            ki = lyr5.k_input_layernorm(kh)
            pos_ids = torch.arange(s_len, dtype=torch.long).unsqueeze(0)
            k_states = lyr5.self_attn.k_proj(ki)
            sparse_probs = _compute_global_hub_probs_with_sink(
                lyr5.self_attn,
                qi,
                k_states,
                pos_ids,
                torch.tensor(anchor_q, dtype=torch.long),
            )
            full_probs = _compute_global_hub_probs_with_sink(
                lyr5.self_attn,
                qi,
                k_states,
                pos_ids,
                torch.arange(s_len, dtype=torch.long),
            )
            self.assertEqual(
                tuple(sparse_probs.shape), (cfg.num_attention_heads, len(anchor_q), s_len + 1)
            )
            self.assertLess(sparse_probs.numel() * sparse_probs.element_size(), 16 * 1024 * 1024)
            self.assertTrue(torch.allclose(sparse_probs, full_probs[:, anchor_q, :], atol=1e-6))

        # Verify `D = 2304` (`> 2230`) outlier-masked + `6.0 * bulk_rms` clipped whitening (`Beta P0-3b`):
        torch.manual_seed(7)
        bulk = torch.randn(12, 2304, dtype=torch.float32) * 0.2
        # Make step 11 repeat step 7 in the bulk, EXCEPT opposite-sign `5e4` spikes on `INKLING_CARRIER_OUTLIER_COORDS`:
        bulk[11] = bulk[7].clone()
        for oc in INKLING_CARRIER_OUTLIER_COORDS:
            bulk[7, oc] = 5e4
            bulk[11, oc] = -5e4
        # Without outlier masking, cos(step 11, step 7) would be ~ -1.0; with `whiten_visit41_vector`, ~ +1.0!
        vals = _compute_v41_whitened_lag4_cos_at_anchors(bulk, [0, 11])
        self.assertIsNone(vals[0])
        self.assertIsNotNone(vals[1])
        assert vals[1] is not None
        self.assertGreater(vals[1], 0.95)

    def test_vlm_inkling2_loop_for_conditional_generation_unwrap_and_text_only_load(self) -> None:
        from transformers.models.inkling2_loop import (
            Inkling2LoopConfig,
            Inkling2LoopForCausalLM,
            Inkling2LoopForConditionalGeneration,
            Inkling2LoopTextConfig,
        )

        _, tokenizer, _ = build_miniature_inkling_components()
        t_cfg = Inkling2LoopTextConfig(
            vocab_size=512,
            unpadded_vocab_size=500,
            hidden_size=64,
            num_hidden_layers=24,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=8,
            d_rel=8,
            rel_extent=8,
            moe_intermediate_size=32,
            n_routed_experts=8,
            num_experts_per_tok=2,
            loop_layer_index_start=6,
            loop_layer_index_end=18,
            loop_num_passes=3,
            loop_gate_rank=16,
            n_layers_per_attn_res_block=6,
            eos_token_id=490,
        )
        v_cfg = {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "text_hidden_size": 64,
        }
        vlm_cfg = Inkling2LoopConfig(text_config=t_cfg, vision_config=v_cfg)
        vlm = Inkling2LoopForConditionalGeneration(vlm_cfg).eval()

        tm, unwrapped_cfg = unwrap_inkling_text_model(vlm)
        self.assertIs(tm, vlm.model.language_model)
        self.assertEqual(int(unwrapped_cfg.hidden_size), 64)
        self.assertEqual(int(unwrapped_cfg.num_hidden_layers), 24)

        with tempfile.TemporaryDirectory() as tmp:
            vlm_dir = Path(tmp) / "vlm_ckpt"
            vlm_dir.mkdir(parents=True, exist_ok=True)
            vlm_cfg.save_pretrained(str(vlm_dir))
            tokenizer.save_pretrained(str(vlm_dir))
            save_file(
                {k: v.detach().contiguous() for k, v in vlm.state_dict().items()},
                str(vlm_dir / "model.safetensors"),
            )

            loaded_model, _ = load_inkling_model_and_tokenizer(vlm_dir, device="cpu", dtype=torch.float32)
            self.assertIsInstance(loaded_model, Inkling2LoopForCausalLM)
            self.assertFalse(any("vision" in n or "visual" in n for n, _ in loaded_model.named_parameters()))
            ltm, lcfg = unwrap_inkling_text_model(loaded_model)
            self.assertEqual(int(lcfg.hidden_size), 64)
            self.assertEqual(len(ltm.layers), 24)

    def test_cot_end_handoff_at_message_model_effort_conditioning_and_control_masking(self) -> None:
        from inkling_lab.capture_runner import (
            _sample_next_token_seeded,
            encode_prompt_for_inkling,
            format_effort_scalar,
            resolve_five_hinge_anchors,
        )
        from inkling_worker.engine import (
            EXO_CHANNEL_TOKEN_IDS,
            TOK_CONTENT_TEXT,
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MESSAGE_SYSTEM,
            TOK_MESSAGE_USER,
        )

        _, tokenizer, _ = build_miniature_inkling_components()

        # 1. `format_effort_scalar(0.0) == "0"` and `encode_prompt_for_inkling` injects mandatory effort
        #    even when `<|message_system|>` (`tool_declare`) is already present without `"Thinking effort level:"`:
        self.assertEqual(format_effort_scalar(0.0), "0")
        self.assertEqual(format_effort_scalar(0.99), "0.99")
        tool_decl_wire = (
            "<|message_system|><|content_xml|>tool_declare<tools/><|end_message|>"
            "<|message_user|><|content_text|>Fix parser<|end_message|>"
        )
        encoded_decl = encode_prompt_for_inkling(tokenizer, prompt_wire=tool_decl_wire, effort=0.0)
        self.assertGreaterEqual(encoded_decl.count(TOK_MESSAGE_SYSTEM), 2)
        natural_decoded = tokenizer.decode([t for t in encoded_decl if t < 199_998], skip_special_tokens=False)
        self.assertIn("Thinking effort level: 0", natural_decoded)

        # 2. `cot_end_handoff` anchors at `TOK_MESSAGE_MODEL` (`200001`), NOT 1 token early at `TOK_END_MESSAGE`:
        edit_tok = EXO_CHANNEL_TOKEN_IDS["edit"]
        seq = [
            TOK_MESSAGE_USER,
            TOK_CONTENT_TEXT,
            10,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_CONTENT_THINKING,
            11,
            12,
            TOK_END_MESSAGE,      # idx 8
            TOK_MESSAGE_MODEL,    # idx 9 (predicts `edit_tok`!)
            edit_tok,             # idx 10
            13,
            TOK_END_MESSAGE,
        ]
        hinges = dict(
            resolve_five_hinge_anchors(
                seq,
                tokenizer,
                ["turn_open_think", "cot_end_handoff", "code_fence_hinge"],
                prompt_len=4,
            )
        )
        self.assertEqual(hinges["turn_open_think"], 5)
        self.assertEqual(hinges["cot_end_handoff"], 9)
        self.assertEqual(seq[hinges["cot_end_handoff"]], TOK_MESSAGE_MODEL)
        self.assertEqual(hinges["code_fence_hinge"], 10)

        # 3. `_sample_next_token_seeded` masks control tokens `>= 199_998` except `TOK_END_MESSAGE`:
        logits = torch.full((200_058,), -50.0, dtype=torch.float32)
        logits[200_000] = 100.0  # `<|message_user|>` control token spike must be masked!
        logits[200_050] = 100.0  # `<|content_invoke_*|>` spike must be masked in free body!
        logits[42] = 5.0         # highest legal natural BPE token
        gen = torch.Generator(device="cpu").manual_seed(1)
        picked = _sample_next_token_seeded(logits, gen, temperature=0.0, unpadded_limit=200_058)
        self.assertEqual(picked, 42)
        logits[TOK_END_MESSAGE] = 20.0
        picked_stop = _sample_next_token_seeded(logits, gen, temperature=0.0, unpadded_limit=200_058)
        self.assertEqual(picked_stop, TOK_END_MESSAGE)

    def test_capture_cli_cartridge_active_bank_route_score_domain_and_python_comment_hinge(self) -> None:
        from inkling_lab.capture_runner import resolve_five_hinge_anchors
        from inkling_worker.engine import (
            EXO_CHANNEL_TOKEN_IDS,
            TOK_CONTENT_TEXT,
            TOK_CONTENT_THINKING,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_MESSAGE_USER,
        )

        model, tokenizer, _ = build_miniature_inkling_components()

        # 1. `#`-comment-skipping `python` `code_fence_hinge` (both ```` ```python ```` and `<|invoke_python|>`):
        enc = lambda s: list(tokenizer.encode(s, add_special_tokens=False))
        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *enc("Write helper"), TOK_END_MESSAGE]
        fence_hdr = enc("Here is the code:\n```python\n")
        lead_comments = enc("# Step 1: check empty\n  # Step 2: loop\n\n")
        exec_stmt = enc("def helper(xs):\n    return xs\n```")
        think_ids = enc("Plan.")
        seq_md = [
            *prompt_ids,
            TOK_MESSAGE_MODEL,
            TOK_CONTENT_THINKING,
            *think_ids,
            TOK_END_MESSAGE,
            TOK_MESSAGE_MODEL,
            TOK_CONTENT_TEXT,
            *fence_hdr,
            *lead_comments,
            *exec_stmt,
            TOK_END_MESSAGE,
        ]
        expected_md_hinge = len(prompt_ids) + 5 + len(think_ids) + len(fence_hdr) + len(lead_comments)
        hinges_md = dict(
            resolve_five_hinge_anchors(
                seq_md,
                tokenizer,
                ["code_fence_hinge"],
                prompt_len=len(prompt_ids),
                habitat="Python",
            )
        )
        self.assertEqual(hinges_md["code_fence_hinge"], expected_md_hinge)

        py_op = int(EXO_CHANNEL_TOKEN_IDS["python"])
        seq_tool = [
            *prompt_ids,
            TOK_MESSAGE_MODEL,
            py_op,
            *lead_comments,
            *enc("import os\n"),
            TOK_END_MESSAGE,
        ]
        expected_tool_hinge = len(prompt_ids) + 2 + len(lead_comments)
        hinges_tool = dict(
            resolve_five_hinge_anchors(
                seq_tool,
                tokenizer,
                ["code_fence_hinge"],
                prompt_len=len(prompt_ids),
                habitat="Python",
            )
        )
        self.assertEqual(hinges_tool["code_fence_hinge"], expected_tool_hinge)

        # 2. `route_score_domain` + `inkling_lab capture --cartridge-json --active-bank` CLI flags:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ckpt_dir = save_miniature_inkling_checkpoint(tmp_path / "cap_cart_ckpt")
            cart_file = tmp_path / "cartridge.json"
            cart_file.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "widened_slots": 1,
                        "base_intermediate_size": 32,
                        "header": {"hidden_dim": 64, "base_intermediate_size": 32},
                        "banks": {
                            "OrientTrunk": {
                                "23": [
                                    {
                                        "slot_lo": 32,
                                        "slot_hi": 33,
                                        "w_gate": [[0.4] * 64],
                                        "w_up": [[0.4] * 64],
                                        "w_down": [[0.25] for _ in range(64)],
                                        "post_conv_calibrated": True,
                                    }
                                ]
                            }
                        },
                        "permanent_static": {},
                        "vocab_patches": [],
                    }
                ),
                encoding="utf-8",
            )
            out_bundle = tmp_path / "cart_cli_bundle"
            spec_path = tmp_path / "spec_domain.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "route_score_domain": "ordinary_vocab",
                        "items": [
                            {
                                "item_id": "py_item",
                                "habitat": "Python",
                                "prompt_wire": "def f(x): return x",
                                "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                                "rollout_max_tokens": 3,
                                "effort": 900,
                            }
                        ],
                        "out_dir": str(out_bundle),
                        "site_steps": [5, 41, 47],
                        "seed": 11,
                    }
                ),
                encoding="utf-8",
            )
            rc = inkling_lab_main(
                [
                    "capture",
                    "--checkpoint-dir",
                    str(ckpt_dir),
                    "--spec",
                    str(spec_path),
                    "--cartridge-json",
                    str(cart_file),
                    "--active-bank",
                    "OrientTrunk",
                ]
            )
            self.assertEqual(rc, 0)
            con = open_bundle_duckdb(out_bundle)
            try:
                margins = con.execute("SELECT opcode_margin_logits FROM anchors").fetchall()
                self.assertEqual(len(margins), 2)
                self.assertTrue(all(r[0] is not None and r[0] >= 0.0 for r in margins))
            finally:
                con.close()

            with self.assertRaisesRegex(ValueError, "route_score_domain"):
                run_capture_spec(
                    {
                        "route_score_domain": "bogus_domain",
                        "items": [{"item_id": "bad", "prompt_wire": "x", "rollout_max_tokens": 1}],
                        "out_dir": str(tmp_path / "bad_out"),
                        "site_steps": [47],
                    },
                    model=model,
                    tokenizer=tokenizer,
                )

    def test_p0_1b_append_to_unified_bundle_preserves_episode1_prestreamed_states_and_fails_closed(self) -> None:
        from safetensors import safe_open
        from inkling_lab import append_to_unified_bundle

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "ep1_prestreamed"
            bdir.mkdir(parents=True, exist_ok=True)
            site_visits = torch.tensor([5, 17, 41, 47], dtype=torch.int16)
            g = torch.Generator(device="cpu").manual_seed(20261125)
            expected_mlp = (torch.randn((3, 4, 64), generator=g, dtype=torch.float32) * 3.5 + 0.75).to(torch.bfloat16)
            expected_res = (torch.randn((3, 4, 64), generator=g, dtype=torch.float32) * 2.5 - 0.50).to(torch.bfloat16)
            self.assertGreater(float(expected_mlp.abs().max().item()), 0.5)
            self.assertGreater(float(expected_res.abs().max().item()), 0.5)

            save_file(
                {
                    "mlp_in": expected_mlp.contiguous(),
                    "resid_post": expected_res.contiguous(),
                    "site_visits": site_visits,
                },
                str(bdir / "states.safetensors"),
                metadata={
                    "schema_version": "portia-inkling-d1-bundle-v1",
                    "n_anchors": "3",
                    "n_sites": "4",
                    "hidden_size": "64",
                },
            )

            ep1_anchors = [
                AnchorRecord(
                    anchor_id=idx,
                    parent_anchor_id=None if idx == 0 else 0,
                    run_id="ep1_run",
                    task_id="ep1_task",
                    turn_seq=idx,
                    arm="stock",
                    habitat="Python",
                    anchor_kind="turn_open_think" if idx == 0 else "cot_end_handoff",
                    tok_idx=4 + idx * 3,
                    h0_pass=True,
                )
                for idx in range(3)
            ]
            paths = append_to_unified_bundle(
                bdir,
                anchors=ep1_anchors,
                mlp_in=None,
                resid_post=None,
            )
            stats = validate_unified_bundle(paths.bundle_dir)
            self.assertEqual(stats["n_anchors"], 3)
            with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                self.assertNotEqual(meta.get("state_provenance"), "metadata_or_partial_states")
                loaded_mlp = sf.get_tensor("mlp_in")
                loaded_res = sf.get_tensor("resid_post")
                self.assertEqual(loaded_mlp.dtype, torch.bfloat16)
                self.assertEqual(loaded_res.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(loaded_mlp.view(torch.uint16), expected_mlp.view(torch.uint16)))
                self.assertTrue(torch.equal(loaded_res.view(torch.uint16), expected_res.view(torch.uint16)))

            # Episode-2 pre-streamed extension (`n_existing == 3`, `states.safetensors` grown to `5` rows before Parquet flush):
            ep2_mlp = (torch.randn((2, 4, 64), generator=g, dtype=torch.float32) * 1.8 + 0.25).to(torch.bfloat16)
            ep2_res = (torch.randn((2, 4, 64), generator=g, dtype=torch.float32) * 1.4 - 0.35).to(torch.bfloat16)
            combined_mlp = torch.cat([expected_mlp, ep2_mlp], dim=0).contiguous()
            combined_res = torch.cat([expected_res, ep2_res], dim=0).contiguous()
            save_file(
                {
                    "mlp_in": combined_mlp,
                    "resid_post": combined_res,
                    "site_visits": site_visits,
                },
                str(bdir / "states.safetensors"),
                metadata={
                    "schema_version": "portia-inkling-d1-bundle-v1",
                    "n_anchors": "5",
                    "n_sites": "4",
                    "hidden_size": "64",
                },
            )
            ep2_anchors = [
                AnchorRecord(
                    anchor_id=3 + idx,
                    parent_anchor_id=None,
                    run_id="ep2_run",
                    task_id="ep2_task",
                    turn_seq=idx,
                    arm="patch",
                    habitat="Rust",
                    anchor_kind="cot_end_handoff",
                    tok_idx=6 + idx * 4,
                    h0_pass=False,
                )
                for idx in range(2)
            ]
            append_to_unified_bundle(bdir, anchors=ep2_anchors, mlp_in=None, resid_post=None)
            with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
                self.assertTrue(
                    torch.equal(sf.get_tensor("mlp_in").view(torch.uint16), combined_mlp.view(torch.uint16))
                )
                self.assertTrue(
                    torch.equal(sf.get_tensor("resid_post").view(torch.uint16), combined_res.view(torch.uint16))
                )

            # Mismatched pre-streamed row count (`2` state rows vs `0` existing and `3` target anchors) MUST fail closed!
            bdir_mismatch = Path(tmp) / "ep1_mismatch"
            bdir_mismatch.mkdir(parents=True, exist_ok=True)
            save_file(
                {
                    "mlp_in": expected_mlp[:2].contiguous(),
                    "resid_post": expected_res[:2].contiguous(),
                    "site_visits": site_visits,
                },
                str(bdir_mismatch / "states.safetensors"),
            )
            with self.assertRaisesRegex(ValueError, "matches neither existing anchor count"):
                append_to_unified_bundle(
                    bdir_mismatch,
                    anchors=ep1_anchors,
                    mlp_in=None,
                    resid_post=None,
                )

    def test_r8_m2_m3_generational_publication_zero_pad_ban_and_primary_only_backfill(self) -> None:
        import hashlib
        from inkling_lab import (
            GENERATION_MANIFEST_FILENAME,
            LEGACY_26_ANCHORS_ARROW_SCHEMA,
            append_to_unified_bundle,
            backfill_episode_h0_pass,
            resolve_bundle_read_paths,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "gen_bundle"
            g = torch.Generator(device="cpu").manual_seed(99)
            init_mlp = torch.randn((1, 2, 16), generator=g, dtype=torch.float32)
            init_res = torch.randn((1, 2, 16), generator=g, dtype=torch.float32)

            # 1. Initial generational write stamps 28-col schema (`repo_slug`, `trajectory_role`),
            #    seals `generations/gen_<uuid>/generation_manifest.json`, swaps `current`, and hardlinks root:
            write_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="r1",
                        task_id="happy-dom-101",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="cot_end_handoff",
                        h0_pass=None,
                        repo_slug="happy-dom",
                        trajectory_role="primary",
                    )
                ],
                mlp_in=init_mlp,
                resid_post=init_res,
                site_visits=[41, 47],
            )
            cur_link = bdir / "current"
            self.assertTrue(cur_link.is_symlink() and cur_link.is_dir())
            gen1_dir = cur_link.resolve()
            read_p1 = resolve_bundle_read_paths(bdir)
            for p_member in (
                read_p1.anchors_parquet,
                read_p1.expert_fires_parquet,
                read_p1.attn_spans_parquet,
                read_p1.states_safetensors,
            ):
                self.assertNotIn("current", p_member.parts)
                self.assertEqual(p_member.parent, gen1_dir)
            manifest1 = json.loads((gen1_dir / GENERATION_MANIFEST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(manifest1["n_anchors"], 1)
            for fname, expected_sha in manifest1["files"].items():
                actual_sha = hashlib.sha256((gen1_dir / fname).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha)
                self.assertEqual((bdir / fname).stat().st_ino, (gen1_dir / fname).stat().st_ino)

            # 2. [M-3] Appending a new anchor row with `mlp_in=None` MUST fail closed (ban zero-padding!):
            with self.assertRaisesRegex(ValueError, "zero-padding BF16 states is forbidden"):
                append_to_unified_bundle(
                    bdir,
                    anchors=[
                        AnchorRecord(
                            anchor_id=1,
                            parent_anchor_id=0,
                            run_id="r1",
                            task_id="happy-dom-101",
                            arm="stock",
                            habitat="swe",
                            anchor_kind="k_div",
                            trajectory_role="cf_sibling:0",
                            h0_pass=True,
                        )
                    ],
                    mlp_in=None,
                    resid_post=None,
                )

            # Pure metadata upsert onto existing `anchor_id=0` with `mlp_in=None` MUST still succeed:
            append_to_unified_bundle(
                bdir,
                anchors=[
                    {
                        "anchor_id": 0,
                        "run_id": "r1",
                        "task_id": "happy-dom-101",
                        "arm": "stock",
                        "actor_id": "root",
                        "turn_seq": 0,
                        "anchor_kind": "cot_end_handoff",
                        "trajectory_role": "primary",
                        "obs_preview": "upserted_meta",
                    }
                ],
                mlp_in=None,
                resid_post=None,
            )

            # 3. Append counterfactual baseline + sibling rows WITH real states:
            sib_mlp = torch.randn((3, 2, 16), generator=g, dtype=torch.float32)
            sib_res = torch.randn((3, 2, 16), generator=g, dtype=torch.float32)
            append_to_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=1,
                        parent_anchor_id=0,
                        run_id="r1",
                        task_id="happy-dom-101",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="k_div_pre_cursor",
                        trajectory_role="cf_baseline",
                        emitted_token_id=120,
                        h0_pass=False,
                    ),
                    AnchorRecord(
                        anchor_id=2,
                        parent_anchor_id=1,
                        run_id="r1",
                        task_id="happy-dom-101",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="k_div",
                        trajectory_role="cf_sibling:0",
                        emitted_token_id=200050,
                        h0_pass=True,
                    ),
                    AnchorRecord(
                        anchor_id=3,
                        parent_anchor_id=1,
                        run_id="r1",
                        task_id="happy-dom-101",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="k_div",
                        trajectory_role="cf_sibling:1",
                        emitted_token_id=200049,
                        h0_pass=False,
                    ),
                ],
                mlp_in=sib_mlp,
                resid_post=sib_res,
            )

            # 4. [M-3] `backfill_episode_h0_pass` updates ONLY `trajectory_role == 'primary'`,
            #    preserving counterfactual sibling `True` / `False` verdicts untouched:
            updated = backfill_episode_h0_pass(
                bdir, h0_pass=False, task_id="happy-dom-101", run_id="r1"
            )
            self.assertEqual(updated, 1)
            con = open_bundle_duckdb(bdir)
            try:
                verdicts = con.execute(
                    "SELECT anchor_id, trajectory_role, h0_pass, repo_slug FROM anchors ORDER BY anchor_id"
                ).fetchall()
                self.assertEqual(
                    verdicts,
                    [
                        (0, "primary", False, "happy-dom"),
                        (1, "cf_baseline", False, None),
                        (2, "cf_sibling:0", True, None),
                        (3, "cf_sibling:1", False, None),
                    ],
                )
            finally:
                con.close()

            # 5. Legacy 26-column Parquet compatibility: reading/upserting upgrades `trajectory_role` -> `'primary'`:
            leg_dir = Path(tmp) / "legacy26"
            leg_dir.mkdir(parents=True, exist_ok=True)
            leg_cols = {
                f.name: [verdicts_val]
                for f, verdicts_val in zip(
                    LEGACY_26_ANCHORS_ARROW_SCHEMA,
                    [
                        0, None, "leg_r", "bandit-cache-1", "stock", "swe", "root", "implementer",
                        0, "cot_end_handoff", 4, "edit", None, False, False, 32,
                        None, None, None, None, "p", "o", None, None, None, None,
                    ],
                )
            }
            pq.write_table(
                pa.Table.from_pydict(leg_cols, schema=LEGACY_26_ANCHORS_ARROW_SCHEMA),
                leg_dir / "anchors.parquet",
            )
            pq.write_table(
                pa.Table.from_pydict(
                    {"anchor_id": [], "visit_idx": [], "layer": [], "top8_ids": [], "top8_weights": []},
                    schema=EXPERT_FIRES_ARROW_SCHEMA,
                ),
                leg_dir / "expert_fires.parquet",
            )
            pq.write_table(
                pa.Table.from_pydict(
                    {"anchor_id": [], "visit_idx": [], "head_id": [], "span_kind": [], "attn_mass": []},
                    schema=ATTN_SPANS_ARROW_SCHEMA,
                ),
                leg_dir / "attn_spans.parquet",
            )
            save_file(
                {
                    "mlp_in": init_mlp.to(torch.bfloat16).contiguous(),
                    "resid_post": init_res.to(torch.bfloat16).contiguous(),
                    "site_visits": torch.tensor([41, 47], dtype=torch.int16),
                },
                str(leg_dir / "states.safetensors"),
                metadata={"schema_version": "portia-exo-bundle-v2.3", "n_anchors": "1", "n_sites": "2", "hidden_size": "16"},
            )
            self.assertEqual(validate_unified_bundle(leg_dir)["n_anchors"], 1)
            self.assertEqual(backfill_episode_h0_pass(leg_dir, h0_pass=True), 1)

    def test_q4c_python_two_pass_streaming_skeleton_byte_parity(self) -> None:
        import struct
        from safetensors import safe_open
        from inkling_lab.skeleton import SKELETON_STREAM_CHUNK_BYTES, extract_inkling_skeleton

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            d = 1536
            n_exp = 128
            (ckpt_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "inkling2_loop",
                        "hidden_size": d,
                        "num_hidden_layers": 2,
                        "n_routed_experts": n_exp,
                        "moe_intermediate_size": 768,
                        "vocab_size": 128,
                        "unpadded_vocab_size": 128,
                    }
                ),
                encoding="utf-8",
            )
            g = torch.Generator(device="cpu").manual_seed(7)
            shard_tensors: dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": torch.randn((128, d), generator=g).to(torch.bfloat16),
                "lm_head.weight": torch.randn((128, d), generator=g).to(torch.bfloat16),
                "model.norm.weight": torch.ones(d, dtype=torch.bfloat16),
                "model.final_input.query": torch.randn(d, generator=g, dtype=torch.float32),
            }
            for l_idx in range(2):
                # 128 * 1536 * 2 = 393,216 B > 256 KiB chunk boundary:
                shard_tensors[f"model.layers.{l_idx}.mlp.gate.weight"] = torch.randn(
                    (n_exp, d), generator=g
                ).to(torch.bfloat16)
                shard_tensors[f"model.layers.{l_idx}.mlp.gate.e_score_correction_bias"] = torch.zeros(
                    n_exp, dtype=torch.float32
                )
                shard_tensors[f"model.layers.{l_idx}.post_mlp_convolution.weight"] = torch.randn(
                    (d, 4), generator=g
                ).to(torch.bfloat16)
                shard_tensors[f"model.layers.{l_idx}.mlp.experts.w13_weight"] = torch.randn(
                    (4, 16, d), generator=g
                ).to(torch.bfloat16)

            save_file(shard_tensors, str(ckpt_dir / "model.safetensors"))
            out_skel = Path(tmp) / "out" / "skeleton.safetensors"
            rec = extract_inkling_skeleton(ckpt_dir, out_skel, _force_python=True)
            self.assertGreater(rec.skeleton_bytes, SKELETON_STREAM_CHUNK_BYTES * 2)
            self.assertEqual([p.name for p in out_skel.parent.iterdir()], ["skeleton.safetensors"])

            streamed_raw = out_skel.read_bytes()
            (s_hlen,) = struct.unpack("<Q", streamed_raw[:8])
            self.assertEqual(s_hlen % 8, 0)

            ref_path = Path(tmp) / "ref.safetensors"
            with safe_open(str(out_skel), framework="pt", device="cpu") as sf:
                meta = dict(sf.metadata() or {})
                t_dict = {k: sf.get_tensor(k) for k in sf.keys()}
            save_file(t_dict, str(ref_path), metadata=meta)
            ref_raw = ref_path.read_bytes()
            (r_hlen,) = struct.unpack("<Q", ref_raw[:8])
            self.assertEqual(s_hlen, r_hlen)
            self.assertEqual(streamed_raw[8 + s_hlen :], ref_raw[8 + r_hlen :])

    def test_bundle_io_preserves_h_final_and_never_zero_pads_partial_append(self) -> None:
        from safetensors import safe_open

        from inkling_lab.bundle_io import (
            AnchorRecord,
            append_to_unified_bundle,
            resolve_bundle_read_paths,
            validate_unified_bundle,
            write_unified_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "hf_bundle"
            g = torch.Generator().manual_seed(20261125)
            d = 16
            mlp0 = torch.randn((2, 1, d), generator=g, dtype=torch.float32)
            res0 = torch.randn((2, 1, d), generator=g, dtype=torch.float32)
            hf0 = torch.full((2, d), 1.5, dtype=torch.float32)
            write_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="r1",
                        task_id="bandit-incremental-cache-control",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="turn_open_think",
                        h0_pass=True,
                    ),
                    AnchorRecord(
                        anchor_id=1,
                        parent_anchor_id=0,
                        run_id="r1",
                        task_id="bandit-incremental-cache-control",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="cot_end_handoff",
                        h0_pass=True,
                    ),
                ],
                mlp_in=mlp0,
                resid_post=res0,
                site_visits=[41],
                h_final=hf0,
            )

            # 1. Appending with `h_final` provided preserves concatenated `[3, d]` `h_final`:
            mlp1 = torch.randn((1, 1, d), generator=g, dtype=torch.float32)
            res1 = torch.randn((1, 1, d), generator=g, dtype=torch.float32)
            hf1 = torch.full((1, d), -2.25, dtype=torch.float32)
            append_to_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=2,
                        parent_anchor_id=None,
                        run_id="r2",
                        task_id="happy-dom-101",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="cot_end_handoff",
                        h0_pass=False,
                    )
                ],
                mlp_in=mlp1,
                resid_post=res1,
                h_final=hf1,
            )
            validate_unified_bundle(bdir)
            st_path = resolve_bundle_read_paths(bdir).states_safetensors
            with safe_open(str(st_path), framework="pt", device="cpu") as sf:
                self.assertIn("h_final", set(sf.keys()))
                hf_merged = sf.get_tensor("h_final").float()
                self.assertEqual(tuple(hf_merged.shape), (3, d))
                self.assertTrue(torch.allclose(hf_merged[:2], torch.full((2, d), 1.5)))
                self.assertTrue(torch.allclose(hf_merged[2:], torch.full((1, d), -2.25)))

            # 2. Appending a new row with `h_final=None` drops partial `h_final` cleanly (never BF16 zero-pads!):
            mlp2 = torch.randn((1, 1, d), generator=g, dtype=torch.float32)
            res2 = torch.randn((1, 1, d), generator=g, dtype=torch.float32)
            append_to_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=3,
                        parent_anchor_id=1,
                        run_id="r1",
                        task_id="bandit-incremental-cache-control",
                        arm="stock",
                        habitat="swe",
                        anchor_kind="k_div",
                        trajectory_role="cf_sibling:0",
                        emitted_token_id=200050,
                        h0_pass=False,
                    )
                ],
                mlp_in=mlp2,
                resid_post=res2,
                h_final=None,
            )
            validate_unified_bundle(bdir)
            st_path2 = resolve_bundle_read_paths(bdir).states_safetensors
            with safe_open(str(st_path2), framework="pt", device="cpu") as sf2:
                self.assertNotIn("h_final", set(sf2.keys()))

    def test_r2_15_pinned_generation_rotation_immunity_and_lock_table_evacuation(self) -> None:
        from inkling_lab.bundle_io import (
            _INPROC_LOCKS,
            AnchorRecord,
            AttnSpanRecord,
            ExpertFireRecord,
            load_bundle,
            query_anchor_tensors,
            resolve_bundle_paths,
            validate_bundle_dir,
            write_unified_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "rot_bundle"
            d = 16

            def _make_gen(h0_flag: bool, fill_val: float) -> tuple[list[AnchorRecord], torch.Tensor, torch.Tensor]:
                rows = [
                    AnchorRecord(
                        anchor_id=i,
                        parent_anchor_id=None if i == 0 else 0,
                        run_id="rot_run",
                        task_id=f"rot_task_{i}",
                        arm="patch",
                        habitat="swe",
                        turn_seq=i,
                        anchor_kind="cot_end_handoff",
                        h0_pass=h0_flag,
                    )
                    for i in range(4)
                ]
                mlp = torch.full((4, 2, d), fill_val, dtype=torch.float32)
                res = -mlp.clone()
                return rows, mlp, res

            a1, mlp1, res1 = _make_gen(False, 12.5)
            write_unified_bundle(
                bdir,
                anchors=a1,
                mlp_in=mlp1,
                resid_post=res1,
                site_visits=[41, 47],
                expert_fires=[ExpertFireRecord(0, 47, 23, [4], [2.0])],
                attn_spans=[AttnSpanRecord(0, 47, 0, "goal_clause_0", 0.5)],
            )
            pinned1 = resolve_bundle_paths(bdir)
            for member in (
                pinned1.anchors_parquet,
                pinned1.expert_fires_parquet,
                pinned1.attn_spans_parquet,
                pinned1.states_safetensors,
            ):
                self.assertNotIn("current", member.parts)

            # Rotate `current` to Generation 2 (`n_anchors = 4` with mutated `h0_pass` & `states`)
            # BEFORE reading through pinned Generation-1 paths:
            a2, mlp2, res2 = _make_gen(True, 88.0)
            write_unified_bundle(
                bdir,
                anchors=a2,
                mlp_in=mlp2,
                resid_post=res2,
                site_visits=[41, 47],
                expert_fires=[ExpertFireRecord(0, 47, 23, [19], [4.5])],
                attn_spans=[AttnSpanRecord(0, 47, 0, "goal_clause_0", 0.9)],
            )

            gen1_dir = pinned1.anchors_parquet.parent
            validate_bundle_dir(gen1_dir)
            loaded1 = load_bundle(gen1_dir)
            self.assertEqual(loaded1.anchors_table.column("h0_pass").to_pylist(), [False] * 4)
            self.assertTrue(
                torch.allclose(loaded1.states["mlp_in"].float(), torch.full((4, 2, d), 12.5))
            )
            q1 = query_anchor_tensors(gen1_dir)
            self.assertLess(q1.elapsed_ms, 20.0)
            self.assertTrue(torch.allclose(q1.mlp_in.float(), torch.full((4, 2, d), 12.5)))

            loaded2 = load_bundle(bdir)
            self.assertEqual(loaded2.anchors_table.column("h0_pass").to_pylist(), [True] * 4)
            self.assertTrue(
                torch.allclose(loaded2.states["mlp_in"].float(), torch.full((4, 2, d), 88.0))
            )

            for i in range(30):
                td = Path(tmp) / f"transient_lock_{i}"
                write_unified_bundle(
                    td,
                    anchors=a1[:1],
                    mlp_in=mlp1[:1],
                    resid_post=res1[:1],
                    site_visits=[41, 47],
                )
            self.assertEqual(len(_INPROC_LOCKS), 0)

    def test_r2_15_tampered_member_sha256_and_equal_row_swap_fail_closed(self) -> None:
        import shutil
        from inkling_lab.bundle_io import (
            GENERATION_MANIFEST_FILENAME,
            AnchorRecord,
            load_bundle,
            query_anchor_tensors,
            resolve_bundle_paths,
            validate_bundle_dir,
            write_unified_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            d = 16

            def _write_three_rows(target: Path, tag: str, fill_val: float) -> None:
                rows = [
                    AnchorRecord(
                        anchor_id=i,
                        parent_anchor_id=None if i == 0 else 0,
                        run_id=tag,
                        task_id=f"{tag}_{i}",
                        arm="stock",
                        habitat="swe",
                        turn_seq=i,
                        anchor_kind="cot_end_handoff",
                        h0_pass=(i % 2 == 0),
                    )
                    for i in range(3)
                ]
                mlp = torch.full((3, 1, d), fill_val, dtype=torch.float32)
                write_unified_bundle(
                    target,
                    anchors=rows,
                    mlp_in=mlp,
                    resid_post=-mlp,
                    site_visits=[41],
                )

            # 1. Flip 1 byte in `states.safetensors` without updating `generation_manifest.json`:
            bdir_flip = Path(tmp) / "flip_bundle"
            _write_three_rows(bdir_flip, "g_flip", 3.5)
            p_flip = resolve_bundle_paths(bdir_flip)
            raw_bytes = bytearray(p_flip.states_safetensors.read_bytes())
            raw_bytes[-1] ^= 0x01
            p_flip.states_safetensors.write_bytes(bytes(raw_bytes))

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_bundle_dir(bdir_flip)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_bundle(bdir_flip)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                query_anchor_tensors(bdir_flip)

            # 2. Swap `anchors.parquet` between two equal-row-count (`n_anchors = 3`) generations:
            bdir_a = Path(tmp) / "swap_a"
            bdir_b = Path(tmp) / "swap_b"
            _write_three_rows(bdir_a, "gen_a", 1.0)
            _write_three_rows(bdir_b, "gen_b", 2.0)
            pa_paths = resolve_bundle_paths(bdir_a)
            pb_paths = resolve_bundle_paths(bdir_b)
            shutil.copyfile(pb_paths.anchors_parquet, pa_paths.anchors_parquet)

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                validate_bundle_dir(bdir_a)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_bundle(bdir_a)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                query_anchor_tensors(bdir_a)

            # 3. Missing `generation_manifest.json` inside `generations/gen_<uuid>` fails closed:
            bdir_no_man = Path(tmp) / "missing_manifest"
            _write_three_rows(bdir_no_man, "gen_m", 5.0)
            pm = resolve_bundle_paths(bdir_no_man)
            (pm.anchors_parquet.parent / GENERATION_MANIFEST_FILENAME).unlink()
            with self.assertRaisesRegex(ValueError, "CorruptBundleManifest"):
                validate_bundle_dir(bdir_no_man)
            with self.assertRaisesRegex(ValueError, "CorruptBundleManifest"):
                load_bundle(bdir_no_man)


if __name__ == "__main__":
    unittest.main()
