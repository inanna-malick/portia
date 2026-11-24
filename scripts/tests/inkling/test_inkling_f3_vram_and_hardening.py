#!/usr/bin/env python3
"""H200 Worker VRAM & Speed Hardening Oracles:
1. `TurnBoundarySnapshotStore` CPU offload (`0` GPU snapshot retention, `12`/`4` caps, `< 1e-6` restore).
2. `visit48_capture` per-visit checkpointed VJP (`0` `.grad` on model params, sequential Coda cache).
3. Streaming `O(N)` `states.safetensors` append (`0` `load_file` re-reads) & `<= 16`-tok `L23` clause chunks.
4. `torch.compile` `24`-layer `0`-recompile parameter detach, `causal-conv1d` `(fp32, bf16)` dtype guard,
   multimodal `Inkling2LoopConfig` -> text-only `Inkling2LoopForCausalLM` load, & immediate `stdin` EOF exit.
5. `LLTokenizer` `special >= 199_998` strip (literal `"<|end_message|>"` inside `.lark` JSON) & unpatched
   `<|unused_200050|>` `ExoChannel` guard.
6. Deflation `[k, D]` `save_deflation_safetensors` guard, `d > 2230` + `6.0 * bulk_rms` whitening parity,
   & truncated-payload `TurnComplete([200_010, 200_006], HarnessPen)` single-pen parity.
7. Zero-sync `patch_inkling_experts_sync_free` (`bmm` + `_grouped_mm`) `< 1e-6` `fp32` / `< 2e-4` `bf16` parity.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock
import unittest

from safetensors.torch import load_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    INKLING_CARRIER_OUTLIER_COORDS,
    LiveInkling2LoopEngine,
    capture_visit48_safetensors,
    clear_deflation_safetensors_cache,
    fit_symmetric_qr_deflator,
    handle_inkling_worker_request,
    inkling_experts_bmm_forward,
    inkling_experts_grouped_mm_forward,
    load_deflation_safetensors_cached,
    patch_inkling_experts_sync_free,
    save_deflation_safetensors,
    whiten_visit41_vector,
)
from inkling_worker.attention_kernels import InklingCompiledDecodeKernels  # noqa: E402
from inkling_worker.batching import (  # noqa: E402
    append_turn_anchor_states_safetensors,
    clear_turn_anchor_states_cache,
    compute_l23_post_sink_clause_mass_step,
    flush_turn_anchor_states_safetensors,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
)
from inkling_worker.kv_snapshots import create_inkling_loop_cache  # noqa: E402
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)
from worker_common.banks import visit_to_cache_idx  # noqa: E402
from worker_common.checkpoint import unwrap_inkling_text_model  # noqa: E402
from worker_common.grammar import INKLING_NATURAL_VOCAB_LIMIT, GrammarCache, build_ll_tokenizer  # noqa: E402


def _assert_all_snapshot_tensors_on_cpu(snap: object) -> int:
    count = 0
    for k, v, _, _ in getattr(snap, "swa_rings").values():
        for t in (k, v):
            if isinstance(t, torch.Tensor):
                assert t.device.type == "cpu", f"Expected CPU swa_ring tensor, got {t.device}"
                count += 1
    for states_by_idx in getattr(snap, "conv_states").values():
        for t, _, _, _ in states_by_idx.values():
            if isinstance(t, torch.Tensor):
                assert t.device.type == "cpu", f"Expected CPU conv_state tensor, got {t.device}"
                count += 1
    for k, v, _ in getattr(snap, "global_kv_views").values():
        for t in (k, v):
            if isinstance(t, torch.Tensor):
                assert t.device.type == "cpu", f"Expected CPU global_kv tensor, got {t.device}"
                count += 1
    ll = getattr(snap, "last_logits")
    if isinstance(ll, torch.Tensor):
        assert ll.device.type == "cpu", f"Expected CPU last_logits, got {ll.device}"
        count += 1
    for vh in getattr(snap, "visit41_turn_history"):
        if isinstance(vh, torch.Tensor):
            assert vh.device.type == "cpu", f"Expected CPU visit41_turn_history, got {vh.device}"
            count += 1
    return count


class InklingF3VramAndHardeningTests(unittest.TestCase):
    def test_f3_snapshot_store_cpu_offload_caps_and_exact_restore(self) -> None:
        """Verify `max_snapshots=12` / `auto_snapshots=4`, `0` non-CPU snapshot tensors, and `< 1e-6` restore."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        slot = engine._kv_slots["default"]
        self.assertEqual(slot.snapshots.max_snapshots, 12)
        self.assertEqual(slot.auto_snapshots.max_snapshots, 4)

        p0 = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 40, 41, 42, 43, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "Base", "token_batches": [p0], "reset_kv": True},
        )
        snap_p0 = slot.snapshots.save_snapshot("turn_0", slot)
        ref_logits_p0 = slot.last_logits.detach().clone()
        n_checked = _assert_all_snapshot_tensors_on_cpu(snap_p0)
        self.assertGreater(n_checked, 48)

        # Mutate live cache via more prefill batches (exceeding `auto_snapshots=4` cap) and verify LRU bound:
        for step_i in range(6):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "bank": "Base", "token_batches": [[50 + step_i, 60 + step_i]], "reset_kv": False},
            )
        self.assertLessEqual(len(slot.auto_snapshots), 4)
        for auto_snap in slot.auto_snapshots._snapshots.values():
            _assert_all_snapshot_tensors_on_cpu(auto_snap)

        # Page out + page back in and confirm snapshots never move off CPU:
        engine.page_inactive_slots([])
        engine._ensure_slot_resident(slot)
        _assert_all_snapshot_tensors_on_cpu(slot.snapshots.get("turn_0"))
        cloned_store = slot.snapshots.clone_store()
        _assert_all_snapshot_tensors_on_cpu(cloned_store.get("turn_0"))

        # Restore `turn_0` and prove `< 1e-6` exact continuation parity:
        restored_len = slot.snapshots.restore_snapshot("turn_0", slot)
        self.assertEqual(restored_len, len(p0))
        self.assertLess(float((slot.last_logits - ref_logits_p0).abs().max().item()), 1e-6)

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "Base", "token_batches": [[71, 72]], "reset_kv": False},
        )
        logits_after_restore = slot.last_logits.detach().clone()

        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "clean_ref", "bank": "Base", "token_batches": [[*p0, 71, 72]], "reset_kv": True},
        )
        logits_clean = engine._kv_slots["clean_ref"].last_logits.detach().clone()
        self.assertLess(float((logits_after_restore - logits_clean).abs().max().item()), 1e-6)

    def test_f3_visit48_checkpointed_vjp_zero_param_grads_and_coda_integrity(self) -> None:
        """Prove `capture_visit48_safetensors` leaves `0` `.grad` tensors on `engine.model.parameters()`,
        restores original `requires_grad` flags, and exports finite `atp_visit_48` + `sidecar_atp_48`."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        alt = [0.25 if i % 2 == 0 else -0.25 for i in range(64)]
        cart_bundle = {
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
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )

        params = list(engine.model.parameters())
        orig_flags: list[bool] = []
        for idx, p in enumerate(params):
            flag = (idx % 2) == 0
            p.requires_grad_(flag)
            p.grad = None
            orig_flags.append(flag)

        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *range(40, 58), TOK_END_MESSAGE]
        payload_ids = engine.plain_codec.encode_plain('{"q":"abc"}')
        spans = [
            {"bank": "Base", "phase": "UserPrompt", "pen": "HarnessPen", "token_ids": prompt_ids},
            {"bank": "OrientTrunk", "phase": "TurnOpenPrefill", "pen": "HarnessPen", "token_ids": [TOK_MESSAGE_MODEL]},
            {"bank": "OrientTrunk", "phase": "ModeLabel", "pen": "RouterPen", "token_ids": [EXO_CHANNEL_TOKEN_IDS["rg"]]},
            {"bank": "ExoPayload:rg", "phase": "PayloadBody", "pen": "PayloadPen", "token_ids": payload_ids},
            {"bank": "Base", "phase": "TurnComplete", "pen": "HarnessPen", "token_ids": [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING]},
        ]
        rg_lark = r'start: "{\"q\":\"" ("abc" | "xyz") "\"}"'

        with tempfile.TemporaryDirectory() as tmp_str:
            out_st = Path(tmp_str) / "visit48.safetensors"
            meta = capture_visit48_safetensors(
                engine,
                out_st,
                spans=spans,
                top_k_coda_logits=8,
                payload_grammar={"kind": "lark_grammar", "spec": rg_lark},
            )
            self.assertGreater(meta["num_tokens"], 20)
            for p, expected_flag in zip(params, orig_flags):
                self.assertIsNone(p.grad, "capture_visit48_safetensors must allocate zero parameter .grad buffers")
                self.assertEqual(bool(p.requires_grad), expected_flag)

            captured = load_file(str(out_st), device="cpu")
            self.assertEqual(tuple(captured["atp_visit_48"].shape), (48, meta["num_tokens"]))
            self.assertTrue(torch.isfinite(captured["atp_visit_48"]).all())
            self.assertGreater(float(captured["atp_visit_48"].abs().max().item()), 0.0)
            self.assertTrue(torch.isfinite(captured["sidecar_atp_48"]).all())
            self.assertGreater(float(captured["sidecar_atp_48"].abs().max().item()), 0.0)
            self.assertEqual(tuple(captured["coda_top_logits"].shape), (48, meta["num_tokens"], 8))
            self.assertTrue(torch.isfinite(captured["coda_top_logits"].float()).all())
            self.assertTrue(torch.isfinite(captured["l23_clause_attn"]).all())

    def test_f3_linear_states_safetensors_append_and_chunked_l23_clause_mass(self) -> None:
        """Prove `append_turn_anchor_states_safetensors` performs `0` `load_file` re-reads on repeat
        turns and `compute_l23_post_sink_clause_mass_step` matches unchunked `< 1e-6` across `q_len=37`."""
        clear_turn_anchor_states_cache(flush_dirty=False)
        with tempfile.TemporaryDirectory() as tmp_str:
            st_path = Path(tmp_str) / "states.safetensors"
            g = torch.Generator(device="cpu").manual_seed(42)
            expected_z: list[torch.Tensor] = []
            expected_h: list[torch.Tensor] = []
            site_steps = [5, 17, 41, 47]

            with mock.patch("safetensors.torch.load_file", side_effect=AssertionError("load_file must not be called")):
                for turn_i in range(5):
                    z_rows = [torch.randn((4, 64), generator=g, dtype=torch.bfloat16) for _ in range(2)]
                    h_rows = [torch.randn((4, 64), generator=g, dtype=torch.bfloat16) for _ in range(2)]
                    expected_z.extend(z_rows)
                    expected_h.extend(h_rows)
                    aid = append_turn_anchor_states_safetensors(
                        st_path,
                        z_rows,
                        h_rows,
                        site_steps,
                        flush=(turn_i % 2 == 1),
                    )
                    self.assertEqual(aid, turn_i * 2)
                flush_turn_anchor_states_safetensors(st_path)

            # Simulate cold-process reopen via `clear_turn_anchor_states_cache`:
            clear_turn_anchor_states_cache(flush_dirty=False)
            z_tail = [torch.randn((4, 64), generator=g, dtype=torch.bfloat16)]
            h_tail = [torch.randn((4, 64), generator=g, dtype=torch.bfloat16)]
            expected_z.extend(z_tail)
            expected_h.extend(h_tail)
            tail_aid = append_turn_anchor_states_safetensors(st_path, z_tail, h_tail, site_steps, flush=True)
            self.assertEqual(tail_aid, 10)

            loaded = load_file(str(st_path), device="cpu")
            self.assertTrue(torch.equal(loaded["mlp_in"], torch.stack(expected_z, dim=0)))
            self.assertTrue(torch.equal(loaded["resid_post"], torch.stack(expected_h, dim=0)))
            self.assertEqual(loaded["site_visits"].tolist(), site_steps)

        # Verify `compute_l23_post_sink_clause_mass_step` query-chunking parity (`chunk=7` vs `chunk=128`):
        model, _, _ = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        l23_attn = tm.layers[23].self_attn
        q_in = torch.randn((1, 37, 64), dtype=torch.float32)
        pos_ids = torch.arange(10, 47, dtype=torch.long).unsqueeze(0)
        full_k = torch.randn((1, 2, 47, 16), dtype=torch.float32)
        spans = [(0, 10), (10, 28), (0, 28)]
        acc_chunked = [0.0, 0.0, 0.0]
        acc_full = [0.0, 0.0, 0.0]
        with torch.no_grad():
            compute_l23_post_sink_clause_mass_step(
                l23_attn, q_in, pos_ids, full_k, spans, acc_chunked, query_chunk_tokens=7
            )
            compute_l23_post_sink_clause_mass_step(
                l23_attn, q_in, pos_ids, full_k, spans, acc_full, query_chunk_tokens=128
            )
        for c_val, f_val in zip(acc_chunked, acc_full):
            rel_err = abs(c_val - f_val) / max(1.0, abs(f_val))
            self.assertLess(rel_err, 1e-6)

    def test_f3_dynamo_24_layer_zero_recompiles_causal_conv1d_dtype_text_load_and_eof_exit(self) -> None:
        """Verify `0` `torch.compile` recompiles across `24` `nn.Parameter` layers, `causal-conv1d`
        `(fp32, bf16)` dtype guard, multimodal->text-only `Inkling2LoopForCausalLM` load, & `stdin` EOF exit."""
        import torch._dynamo as dynamo
        import torch._dynamo.utils as dynamo_utils
        from transformers.models.inkling2_loop import (
            Inkling2LoopConfig,
            Inkling2LoopForConditionalGeneration,
            Inkling2LoopTextConfig,
            modeling_inkling2_loop as mil,
        )

        # 1. `24`-layer `InklingCompiledDecodeKernels` `.detach()` guard check:
        model, _, _ = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        kernels = InklingCompiledDecodeKernels(tm.config, use_compile=True)
        self.assertGreaterEqual(int(dynamo.config.cache_size_limit), 128)
        cache = create_inkling_loop_cache(tm.config)
        pos = torch.tensor([[0]], dtype=torch.long)
        x1 = torch.randn((1, 1, 64), dtype=torch.float32)

        before_graphs = int(dynamo_utils.counters["stats"]["unique_graphs"])
        with torch.no_grad():
            for l_idx in range(24):
                lyr = tm.layers[l_idx]
                c_idx = visit_to_cache_idx(l_idx if l_idx < 6 else (l_idx + 24 if l_idx >= 18 else l_idx), engine_topo := LiveInkling2LoopEngine.from_model_and_tokenizer(model, build_miniature_inkling_components()[1], ll_tokenizer=build_miniature_inkling_components()[2], use_compile=False).topology)
                a_out = kernels.forward_layer_attn_and_post_conv_1tok(lyr, x1, x1, x1, pos, cache, c_idx)
                _ = kernels.forward_post_mlp_conv_1tok(lyr, a_out, cache, c_idx)
        after_first_all24 = int(dynamo_utils.counters["stats"]["unique_graphs"])
        # Without `.detach()`, 24 distinct `nn.Parameter` layers trigger >= 48 unique graphs; with `.detach()`, <= 8!
        self.assertLessEqual(after_first_all24 - before_graphs, 8)

        pos2 = torch.tensor([[1]], dtype=torch.long)
        with torch.no_grad():
            for l_idx in range(24):
                lyr = tm.layers[l_idx]
                c_idx = visit_to_cache_idx(l_idx if l_idx < 6 else (l_idx + 24 if l_idx >= 18 else l_idx), engine_topo)
                a_out = kernels.forward_layer_attn_and_post_conv_1tok(lyr, x1, x1, x1, pos2, cache, c_idx)
                _ = kernels.forward_post_mlp_conv_1tok(lyr, a_out, cache, c_idx)
        after_second_all24 = int(dynamo_utils.counters["stats"]["unique_graphs"])
        self.assertEqual(after_second_all24 - after_first_all24, 0)

        # 2. `causal-conv1d` `(fp32 hidden_states, bf16 conv1d.weight)` mixed-dtype guard:
        sconv = copy.deepcopy(tm.layers[0].post_mlp_convolution)
        sconv.conv1d.weight.data = sconv.conv1d.weight.data.to(dtype=torch.bfloat16)
        orig_fn = mil.causal_conv1d_fn

        def _strict_dtype_conv1d_fn(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, **kw: object) -> torch.Tensor:
            if x.dtype != weight.dtype:
                raise TypeError(f"Mixed dtype in causal_conv1d_fn: x={x.dtype} vs weight={weight.dtype}")
            if bias is not None and bias.dtype != weight.dtype:
                raise TypeError(f"Mixed bias dtype in causal_conv1d_fn: bias={bias.dtype} vs weight={weight.dtype}")
            return orig_fn(x.float(), weight.float(), bias.float() if bias is not None else None, **kw).to(weight.dtype)

        with mock.patch.object(mil, "causal_conv1d_fn", _strict_dtype_conv1d_fn):
            fp32_in = torch.randn((1, 5, 64), dtype=torch.float32)
            out_guarded = sconv(fp32_in)
            self.assertEqual(out_guarded.dtype, torch.float32)
            self.assertEqual(tuple(out_guarded.shape), (1, 5, 64))

        # 3. Multimodal `Inkling2LoopConfig` checkpoint -> text-only `Inkling2LoopForCausalLM` load:
        tcfg = Inkling2LoopTextConfig(
            vocab_size=201_024,
            unpadded_vocab_size=200_058,
            hidden_size=64,
            num_hidden_layers=6,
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
            n_routed_experts=4,
            num_experts_per_tok=2,
            loop_layer_index_start=2,
            loop_layer_index_end=4,
            loop_num_passes=2,
            loop_gate_rank=8,
            n_layers_per_attn_res_block=2,
            eos_token_id=TOK_MODEL_END_SAMPLING,
        )
        mcfg = Inkling2LoopConfig(
            text_config=tcfg,
            vision_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "patch_size": 14,
                "image_size": 28,
                "text_hidden_size": 64,
            },
        )
        m_full = Inkling2LoopForConditionalGeneration(mcfg).eval().float()
        _, mini_tok, _ = build_miniature_inkling_components()

        with tempfile.TemporaryDirectory() as tmp_str:
            mm_dir = Path(tmp_str) / "mm_ckpt"
            m_full.save_pretrained(mm_dir)
            mini_tok.save_pretrained(mm_dir)
            (mm_dir / "portia_model_provenance.json").write_text(
                json.dumps({"model_family": "thinkingmachines/Inkling-2-Mini"}) + "\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"PORTIA_DTYPE": "fp32"}):
                mm_eng = LiveInkling2LoopEngine(str(mm_dir), device="cpu", use_compile=False)
            self.assertEqual(type(mm_eng.model).__name__, "Inkling2LoopForCausalLM")
            self.assertFalse(hasattr(mm_eng.model, "vision_tower"))
            self.assertFalse(hasattr(mm_eng.text_model, "vision_tower"))
            test_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
            with torch.no_grad():
                diff_mm = float((m_full(test_ids).logits - mm_eng.model(test_ids).logits).abs().max().item())
            self.assertLess(diff_mm, 1e-5)
            mm_eng.close()

            # 4. Immediate `stdin` EOF subprocess exit:
            mini_dir = save_miniature_inkling_checkpoint(Path(tmp_str) / "stdio_ckpt")
            worker_script = SCRIPTS_DIR / "portia_inkling_stdio_worker.py"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SCRIPTS_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["OMP_NUM_THREADS"] = "2"
            proc = subprocess.Popen(
                [sys.executable, str(worker_script), "--model-path", str(mini_dir), "--device", "cpu", "--stdio"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"op": "runtime_metadata"}) + "\n")
            proc.stdin.flush()
            resp_line = json.loads(proc.stdout.readline())
            self.assertEqual(resp_line["status"], "runtime_metadata")
            proc.stdin.close()
            rc = proc.wait(timeout=10.0)
            proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            self.assertEqual(rc, 0)

    def test_f3_ll_tokenizer_special_strip_and_unpatched_exo_isa_guard(self) -> None:
        """Prove `LLTokenizer` strips `special >= 199_998` so literal `'<|end_message|>'` inside JSON
        `.lark` schemas fast-forwards into plain BPE `< 199_998`, and unpatched `<|unused_200050|>` fails closed."""
        model, hf_tok, _ = build_miniature_inkling_components()
        ll_tok = build_ll_tokenizer(hf_tok)
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )

        # 1. Literal `"<|end_message|>"` and `"<|unused|>"` inside JSON `.lark` + `LiteralSet`:
        p_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
        )
        special_json_lark = r'start: "{\"stop_lit\":\"<|end_message|>\",\"u\":\"<|unused|>\"}"'
        resp = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "max_orient_thinking_tokens": 0,
                "open_thinking_envelope": False,
                "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 5},
                "branches": [
                    {
                        "channel": "edit",
                        "plan_gear_shift": None,
                        "payload_bank": "Base",
                        "payload_grammar": {"kind": "lark_grammar", "spec": special_json_lark},
                        "max_payload_tokens": 64,
                    }
                ],
            },
        )
        self.assertEqual(resp["raw_payload"], '{"stop_lit":"<|end_message|>","u":"<|unused|>"}')
        payload_body_spans = [
            sp for sp in resp["spans"] if sp["phase"] == "PayloadBody" and sp["token_ids"] != [TOK_END_MESSAGE]
        ]
        self.assertEqual(len(payload_body_spans), 1)
        self.assertTrue(all(0 <= tid < INKLING_NATURAL_VOCAB_LIMIT for tid in payload_body_spans[0]["token_ids"]))

        gc_cache = GrammarCache(ll_tokenizer=ll_tok, tokenizer=hf_tok)
        lit_matcher = gc_cache.acquire_matcher({"kind": "literal_set", "spec": ["<|end_message|>"]})
        ff_lit = [int(t) for t in lit_matcher.compute_ff_tokens()]
        self.assertTrue(ff_lit and all(0 <= t < INKLING_NATURAL_VOCAB_LIMIT for t in ff_lit))

        # 2. Unpatched `<|unused_200050|>` tokenizer guard without `vocab_patches`:
        unpatched_tok = mock.MagicMock(wraps=hf_tok)
        unpatched_tok.convert_ids_to_tokens = lambda tid: (
            "<|unused_200050|>" if int(tid) == 200_050 else hf_tok.convert_ids_to_tokens(tid)
        )
        unpatched_eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, unpatched_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        handle_inkling_worker_request(
            unpatched_eng,
            {"op": "prefill", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
        )
        with self.assertRaisesRegex(RuntimeError, "unused_200050"):
            unpatched_eng.generate_span(
                {
                    "open_thinking_envelope": False,
                    "branches": [
                        {
                            "channel": "rg",
                            "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{}"'},
                            "max_payload_tokens": 8,
                        }
                    ],
                }
            )
        # Stock `python` (`200_057`) is outside `200_039..200_056` and allowed; explicit override also works:
        ok_py = unpatched_eng.generate_span(
            {
                "open_thinking_envelope": False,
                "branches": [
                    {
                        "channel": "python",
                        "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "1"'},
                        "max_payload_tokens": 8,
                    }
                ],
            }
        )
        self.assertEqual(ok_py["channel"], "python")
        ok_override = unpatched_eng.generate_span(
            {
                "open_thinking_envelope": False,
                "allow_unpatched_exo_isa": True,
                "branches": [
                    {
                        "channel": "rg",
                        "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{}"'},
                        "max_payload_tokens": 8,
                    }
                ],
            }
        )
        self.assertEqual(ok_override["channel"], "rg")

    def test_f3_deflation_orientation_whitening_clip_and_truncated_turn_complete(self) -> None:
        """Verify `save_deflation_safetensors` `[k, D]` orientation check, `d > 2230` + `6.0 * bulk_rms`
        whitening parity with Rust `trace_deck.rs`, and truncated-payload `TurnComplete` single-pen span."""
        clear_deflation_safetensors_cache()
        g = torch.Generator(device="cpu").manual_seed(77)
        branches = torch.randn((3, 64), generator=g, dtype=torch.float64)
        mu_bg = torch.randn((64,), generator=g, dtype=torch.float64) * 0.1
        q_k = fit_symmetric_qr_deflator(branches, mu_bg)
        self.assertEqual(tuple(q_k.shape), (64, 3))

        with tempfile.TemporaryDirectory() as tmp_str:
            st_path = Path(tmp_str) / "basis.safetensors"
            with self.assertRaisesRegex(ValueError, "q_k.T"):
                save_deflation_safetensors(st_path, q_k, d_model=64, mu_bg=mu_bg)
            with self.assertRaisesRegex(ValueError, "q_k.T"):
                save_deflation_safetensors(st_path, q_k)

            sha16 = save_deflation_safetensors(st_path, q_k.T, d_model=64, mu_bg=mu_bg)
            self.assertEqual(len(sha16), 16)
            cached = load_deflation_safetensors_cached(st_path, spec_sha16=sha16, d_model=64)
            self.assertEqual(tuple(cached.basis.shape), (3, 64))
            self.assertTrue(torch.allclose(cached.basis, q_k.T, atol=1e-6))

        # `d <= 2230` (`d = 512`) must NOT zero coord `378`:
        v_small = torch.zeros((512,), dtype=torch.float64)
        v_small[378] = 4.0
        w_small = whiten_visit41_vector(v_small)
        assert w_small is not None
        self.assertAlmostEqual(float(w_small[378].item()), 1.0, places=6)

        # `d = 2304 > 2230`: zero `INKLING_CARRIER_OUTLIER_COORDS` AND clip `+32.4` spike to `6.0 * bulk_rms`!
        v_2304 = torch.randn((2304,), generator=g, dtype=torch.float64)
        for c in INKLING_CARRIER_OUTLIER_COORDS:
            v_2304[c] = 500.0
        v_2304[100] = 32.4  # Unlisted carrier spike > 6.0 * bulk_rms!

        # Exact Rust `trace_deck.rs:644-670` reference calculation:
        ref = v_2304.clone()
        for c in INKLING_CARRIER_OUTLIER_COORDS:
            ref[c] = 0.0
        sq_sorted = sorted(float(x * x) for x in ref.tolist())
        trimmed_count = max(1, 2304 - max(1, 2304 // 32))
        bulk_rms = math.sqrt(sum(sq_sorted[:trimmed_count]) / float(trimmed_count))
        cap = 6.0 * bulk_rms
        ref = torch.clamp(ref, min=-cap, max=cap)
        ref = ref / torch.linalg.vector_norm(ref)

        got = whiten_visit41_vector(v_2304)
        assert got is not None
        self.assertLess(float((got - ref).abs().max().item()), 1e-12)

        # Truncated unconstrained payload (`not closed_with_end_msg`) must emit `TurnComplete([200010, 200006])`:
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        p_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "bank": "Base", "token_batches": [p_ids], "reset_kv": True},
        )
        # Seal `TOK_END_MESSAGE` row in `lm_head` to `-1e4` so greedy unconstrained payload truncates at `max_payload_tokens=3`:
        with torch.no_grad():
            orig_end_row = engine.model.lm_head.weight[TOK_END_MESSAGE].detach().clone()
            engine.model.lm_head.weight[TOK_END_MESSAGE].fill_(-100.0)
        try:
            trunc_out = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span",
                    "open_thinking_envelope": False,
                    "sampling": {"temperature": 0.0},
                    "branches": [
                        {
                            "channel": "python",
                            "plan_gear_shift": None,
                            "payload_bank": "Base",
                            "payload_grammar": "Unconstrained",
                            "max_payload_tokens": 3,
                        }
                    ],
                },
            )
        finally:
            with torch.no_grad():
                engine.model.lm_head.weight[TOK_END_MESSAGE].copy_(orig_end_row)

        spans = trunc_out["spans"]
        self.assertEqual(spans[-1]["phase"], "TurnComplete")
        self.assertEqual(spans[-1]["pen"], "HarnessPen")
        self.assertIsNone(spans[-1]["producer_bank"])
        self.assertEqual(spans[-1]["consumer_bank"], "Base")
        self.assertEqual(spans[-1]["text"], "<|end_message|><|content_model_end_sampling|>")
        self.assertEqual(spans[-1]["token_ids"], [TOK_END_MESSAGE, TOK_MODEL_END_SAMPLING])
        for sp in spans[:-1]:
            self.assertNotEqual(sp["token_ids"], [TOK_END_MESSAGE])

    def test_f3_experts_sync_free_bmm_and_grouped_mm_parity_and_unpatch(self) -> None:
        """Prove `< 1e-6` `fp32` and `< 2e-4` `bf16` parity between stock `Inkling2LoopExperts.forward`
        and both `inkling_experts_bmm_forward` and `inkling_experts_grouped_mm_forward` (including
        zero-count experts and `idx == num_experts` padding sentinels)."""
        model, _, _ = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        experts_fp32 = copy.deepcopy(tm.layers[0].mlp.experts).eval().float()
        # Unwrap `@use_experts_implementation` to compare directly against TML's exact eager `Inkling2LoopExperts.forward`:
        stock_cls_forward = getattr(type(experts_fp32).forward, "__wrapped__", type(experts_fp32).forward)

        g = torch.Generator(device="cpu").manual_seed(2026)
        n_exp = int(experts_fp32.num_experts)

        for n_tok in (1, 4, 11):
            x_f32 = torch.randn((n_tok, 64), generator=g, dtype=torch.float32)
            raw_idx = torch.randint(0, n_exp, (n_tok, 2), generator=g, dtype=torch.long)
            if n_tok >= 4:
                # Inject a padding sentinel `idx == n_exp` and leave some experts with 0 hits:
                raw_idx[1, 1] = n_exp
            raw_wts = torch.softmax(torch.randn((n_tok, 2), generator=g, dtype=torch.float32), dim=-1)

            with torch.no_grad():
                ref_f32 = stock_cls_forward(experts_fp32, x_f32, raw_idx, raw_wts)
                bmm_f32 = inkling_experts_bmm_forward(experts_fp32, x_f32, raw_idx, raw_wts)
                gmm_f32 = inkling_experts_grouped_mm_forward(experts_fp32, x_f32, raw_idx, raw_wts)
            self.assertLess(float((ref_f32 - bmm_f32).abs().max().item()), 1e-6)
            self.assertLess(float((ref_f32 - gmm_f32).abs().max().item()), 1e-6)

            experts_bf16 = copy.deepcopy(experts_fp32).to(dtype=torch.bfloat16)
            x_bf16 = x_f32.to(dtype=torch.bfloat16)
            wts_bf16 = raw_wts.to(dtype=torch.bfloat16)
            with torch.no_grad():
                ref_bf16 = stock_cls_forward(experts_bf16, x_bf16, raw_idx, wts_bf16)
                bmm_bf16 = inkling_experts_bmm_forward(experts_bf16, x_bf16, raw_idx, wts_bf16)
                gmm_bf16 = inkling_experts_grouped_mm_forward(experts_bf16, x_bf16, raw_idx, wts_bf16)
            self.assertLess(float((ref_bf16.float() - bmm_bf16.float()).abs().max().item()), 2e-4)
            self.assertLess(float((ref_bf16.float() - gmm_bf16.float()).abs().max().item()), 2e-4)

        fresh_model, _, _ = build_miniature_inkling_components(seed=18, vocab_full=False, build_ll_tok=False)
        fresh_tm = unwrap_inkling_text_model(fresh_model)
        self.assertFalse(getattr(fresh_tm.layers[0].mlp.experts, "_portia_sync_free_patched", False))
        handle = patch_inkling_experts_sync_free(fresh_tm)
        self.assertEqual(handle.num_patched_layers, 24)
        self.assertEqual(patch_inkling_experts_sync_free(fresh_tm).num_patched_layers, 0)
        self.assertTrue(getattr(fresh_tm.layers[0].mlp.experts, "_portia_sync_free_patched", False))
        handle.unpatch()
        self.assertFalse(getattr(fresh_tm.layers[0].mlp.experts, "_portia_sync_free_patched", False))


if __name__ == "__main__":
    unittest.main()
