#!/usr/bin/env python3
"""Attention/MoE kernel, `48`-visit loop pass, `SidecarMoEWrapper`, joint `128 + R` Top-8 router,
and bare-layer `"16"` + `"16@1"` pass-scale non-collision tests."""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock
import unittest

from hypothesis import Phase, given, settings
from hypothesis import strategies as st
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_lab import count_registered_hooks  # noqa: E402
from inkling_worker import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    LiveInkling2LoopEngine,
    SidecarMoEWrapper,
    VisitStepSidecarBank,
    compute_router_scale_batch,
    compute_shortconv_cursor_gain,
    handle_inkling_worker_request,
    inkling_experts_bmm_forward,
    inkling_experts_grouped_mm_forward,
    patch_inkling_experts_sync_free,
    precompensate_w_down_for_shortconv,
    project_vocab_rows_to_inkling_hypersphere,
    softcapped_gate_zener,
)
from inkling_worker.attention_kernels import (  # noqa: E402
    ExpertsSyncFreePatchHandle,
    InklingCompiledDecodeKernels,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
)
from inkling_worker.kv_snapshots import create_inkling_loop_cache  # noqa: E402
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)
from tests.inkling.fixtures import max_cache_and_conv_diff  # noqa: E402
from worker_common import inkling_loop_pass as loop_pass_mod  # noqa: E402
from worker_common.banks import (  # noqa: E402
    INKLING_2_MINI_3PASS,
    LoopSiteKey,
    canonical_manifest_bank,
    coord_to_visit_step,
    parse_canonical_site_key,
    visit_step_to_coord,
    visit_to_cache_idx,
)
from worker_common.checkpoint import unwrap_inkling_text_model  # noqa: E402
from worker_common.grammar import (  # noqa: E402
    INKLING_ENDOFTEXT_ID,
    INKLING_NATURAL_VOCAB_LIMIT,
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    PlainVocabCodec,
    build_ll_tokenizer,
)
from worker_common.inkling_loop_pass import (  # noqa: E402
    load_inkling_text_checkpoint,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)
from worker_common.utf8_stream import IncrementalUtf8Decoder  # noqa: E402


class _MockVlmCfg:
    def __init__(self, text_config: object) -> None:
        self.text_config = text_config


class _MockVlmInner:
    def __init__(self, language_model: object) -> None:
        self.language_model = language_model


class _MockVlmWrapper(torch.nn.Module):
    def __init__(self, causal_lm: torch.nn.Module) -> None:
        super().__init__()
        self.model = _MockVlmInner(causal_lm.model)  # type: ignore[arg-type]
        self.lm_head = causal_lm.lm_head  # type: ignore[assignment]
        self.config = _MockVlmCfg(causal_lm.config)


class InklingKernelsAndSidecarsTests(unittest.TestCase):
    def test_visit48_bijection_codecs_bitmask_and_unpatched_exo_guard(self) -> None:
        topo = INKLING_2_MINI_3PASS
        seen_coords: set[LoopSiteKey] = set()
        seen_cache_indices: set[int] = set()
        for v_step in range(48):
            coord = visit_step_to_coord(v_step, topo)
            self.assertEqual(coord_to_visit_step(coord, topo), v_step)
            key = coord.to_canonical_wire_key()
            self.assertEqual(parse_canonical_site_key(key, topo), coord)
            seen_coords.add(coord)
            seen_cache_indices.add(visit_to_cache_idx(v_step, topo))
        self.assertEqual(len(seen_coords), 48)
        self.assertEqual(seen_cache_indices, set(range(48)))
        self.assertEqual(coord_to_visit_step(parse_canonical_site_key("22"), topo), 46)
        self.assertEqual(coord_to_visit_step(parse_canonical_site_key("17@2"), topo), 41)
        for bad_key in ("", "17@0", "05", "12@01", "5@1", "18@1", "12@3", "24", "-1", "12@-1", "12@1@2"):
            with self.assertRaises(ValueError):
                parse_canonical_site_key(bad_key, topo)

        self.assertIs(patch_inkling_experts_sync_free, loop_pass_mod.patch_inkling_experts_sync_free)
        self.assertIs(ExpertsSyncFreePatchHandle, loop_pass_mod.ExpertsSyncFreePatchHandle)
        self.assertEqual(canonical_manifest_bank("ExoPayload:rg"), "ExoPayload:rg")
        for alias in ({"exo_payload": "rg"}, "Role:Reviewer"):
            with self.assertRaisesRegex(ValueError, "Unsupported cartridge bank"):
                canonical_manifest_bank(alias)
        for bad_bank in ("ExoPayload:broadcast_peer", "NotACanonicalBank"):
            with self.assertRaises(ValueError):
                canonical_manifest_bank(bad_bank)

        dec = IncrementalUtf8Decoder()
        crab = "🦀".encode("utf-8")
        self.assertEqual(dec.push_token_bytes(crab[:2]), "")
        clone = dec.clone()
        self.assertEqual(dec.push_token_bytes(crab[2:], final=True), "🦀")
        self.assertEqual(clone.push_token_bytes(crab[2:], final=True), "🦀")

        model, hf_tok, _ = build_miniature_inkling_components()
        ll_tok = build_ll_tokenizer(hf_tok, natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT, keep_eos_token_id=INKLING_ENDOFTEXT_ID)
        codec = PlainVocabCodec(hf_tok, natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT)
        hostile = "hello <|end_message|> world <|unused_200054|>!"
        ids = codec.encode_plain(hostile)
        self.assertTrue(all(0 <= t < INKLING_NATURAL_VOCAB_LIMIT for t in ids))
        self.assertEqual(codec.decode_plain(ids), hostile)
        with self.assertRaises(ValueError):
            codec.validate_plain_ids([42, TOK_END_MESSAGE])

        g_cache = GrammarCache(natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT, max_entries=4, ll_tokenizer=ll_tok, tokenizer=hf_tok)
        lark_spec = {"kind": "lark_grammar", "spec": r'start: "{\"name\":\"rg\",\"args\":{\"q\":\"ok\"}}"'}
        m1 = g_cache.acquire_matcher(lark_spec)
        m2 = g_cache.acquire_matcher(lark_spec)
        assert m1 is not None and m2 is not None
        m1 = g_cache.fast_forward_prefix(m1, header_prefix_text='{"name":"rg","args":', ll_tokenizer=ll_tok)
        self.assertFalse(m2.is_accepting())

        buf = PinnedGpuBitmaskBuffer(natural_vocab_limit=INKLING_NATURAL_VOCAB_LIMIT, vocab_size=201_024, device="cpu", ll_tokenizer=ll_tok)
        logits = torch.zeros(201_024, dtype=torch.float32)
        logits[TOK_END_MESSAGE] = 3.5
        logits[TOK_MODEL_END_SAMPLING] = 9.0
        buf.apply_matcher_mask_inplace(m1, logits, legal_stop_token_ids=(TOK_END_MESSAGE,))
        self.assertEqual(float(logits[TOK_END_MESSAGE].item()), float("-inf"))
        for tid in codec.encode_plain('{"q":"ok"}}'):
            self.assertTrue(m1.consume_token(tid))
        self.assertTrue(m1.is_accepting())
        logits2 = torch.zeros(201_024, dtype=torch.float32)
        logits2[TOK_END_MESSAGE] = 4.25
        logits2[TOK_MODEL_END_SAMPLING] = 8.0
        buf.apply_matcher_mask_inplace(m1, logits2, legal_stop_token_ids=(TOK_END_MESSAGE,))
        self.assertEqual(float(logits2[TOK_END_MESSAGE].item()), 4.25)
        self.assertEqual(float(logits2[TOK_MODEL_END_SAMPLING].item()), float("-inf"))

        # Literal `"<|end_message|>"` inside JSON `.lark` + unpatched `<|unused_200050|>` guard:
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(model, hf_tok, ll_tokenizer=ll_tok, use_compile=False)
        p_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE]
        handle_inkling_worker_request(engine, {"op": "prefill", "bank": "Base", "token_batches": [p_ids], "reset_kv": True})
        resp = handle_inkling_worker_request(
            engine,
            {
                "op": "generate_span",
                "open_thinking_envelope": False,
                "sampling": {"temperature": 0.0, "seed": 5},
                "effort": 990,
                "thinking_budget_policy": "force_close_at_budget",
                "branches": [
                    {
                        "channel": "edit",
                        "payload_bank": "Base",
                        "payload_grammar": {
                            "kind": "lark_grammar",
                            "spec": r'start: "{\"stop_lit\":\"<|end_message|>\",\"u\":\"<|unused|>\"}"',
                        },
                        "max_payload_tokens": 64,
                    }
                ],
            },
        )
        self.assertEqual(resp["raw_payload"], '{"stop_lit":"<|end_message|>","u":"<|unused|>"}')

        unpatched_tok = mock.MagicMock(wraps=hf_tok)
        unpatched_tok.convert_ids_to_tokens = lambda tid: (
            "<|unused_200050|>" if int(tid) == 200_050 else hf_tok.convert_ids_to_tokens(tid)
        )
        unpatched_eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, unpatched_tok, ll_tokenizer=ll_tok, use_compile=False
        )
        handle_inkling_worker_request(
            unpatched_eng, {"op": "prefill", "bank": "Base", "token_batches": [p_ids], "reset_kv": True}
        )
        with self.assertRaisesRegex(RuntimeError, "unused_200050"):
            unpatched_eng.generate_span(
                {
                    "open_thinking_envelope": False,
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "branches": [{"channel": "rg", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{}"'}}],
                }
            )
        self.assertEqual(
            unpatched_eng.generate_span(
                {
                    "open_thinking_envelope": False,
                    "allow_unpatched_exo_isa": True,
                    "effort": 990,
                    "thinking_budget_policy": "force_close_at_budget",
                    "branches": [{"channel": "rg", "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{}"'}}],
                }
            )["channel"],
            "rg",
        )

    def test_loop_pass_split_lse_dynamo_recompiles_and_checkpoint_loading(self) -> None:
        import torch._dynamo as dynamo
        import torch._dynamo.utils as dynamo_utils
        from transformers.models.inkling2_loop import (
            Inkling2LoopConfig,
            Inkling2LoopForConditionalGeneration,
            Inkling2LoopTextConfig,
            modeling_inkling2_loop as mil,
        )

        model, hf_tok, ll_tok = build_miniature_inkling_components()
        tm_a, head_a, _ = unwrap_inkling_text_backbone(model)
        tm_b, head_b, _ = unwrap_inkling_text_backbone(_MockVlmWrapper(model))
        self.assertIs(tm_a, tm_b)
        self.assertIs(head_a, head_b)

        prompt_t = torch.randint(4, 150, (1, 20), dtype=torch.long)
        with torch.no_grad():
            hf_out = model(input_ids=prompt_t, use_cache=True)
            visits: list[int] = []
            loop_out = run_48_visit_pass(
                model,
                prompt_t,
                use_cache=True,
                capture_coda_norm_input=True,
                visit_observer=lambda v_i, _h, _tr: visits.append(v_i),
            )
            assert loop_out.logits is not None
            self.assertEqual(visits, list(range(48)))
            self.assertIsNotNone(loop_out.coda_block4_norm_input)
            self.assertLess(float((hf_out.logits - loop_out.logits).abs().max().item()), 1e-6)

        # Split-LSE (`0` repeat_interleave) + Dynamo zero steady-state recompiles across SWA=8 & rel_extent:
        engine = LiveInkling2LoopEngine.from_model_and_tokenizer(model, hf_tok, ll_tokenizer=ll_tok, use_compile=True)
        self.assertGreaterEqual(int(dynamo.config.cache_size_limit), 128)
        tape = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, *[40 + ((i * 7) % 80) for i in range(24)], TOK_END_MESSAGE]
        ref_cache = create_inkling_loop_cache(engine.text_config)
        with torch.no_grad():
            ref_logits = model(input_ids=torch.tensor([tape[:2]], dtype=torch.long), cache=ref_cache, use_cache=True, logits_to_keep=1).logits[0, -1, :]
        handle_inkling_worker_request(engine, {"op": "prefill", "bank": "Base", "token_batches": [tape[:2]], "reset_kv": True})
        self.assertEqual(float((engine._current_slot().last_logits - ref_logits).abs().max().item()), 0.0)

        warm_graphs: int | None = None
        for idx in range(2, len(tape)):
            tid = tape[idx]
            with torch.no_grad():
                ref_step = model(input_ids=torch.tensor([[tid]], dtype=torch.long), cache=ref_cache, use_cache=True).logits[0, -1, :]
            handle_inkling_worker_request(engine, {"op": "consume_token", "bank": "Base", "token_id": tid})
            cur_len = idx + 1
            if cur_len == 11:
                warm_graphs = int(dynamo_utils.counters["stats"]["unique_graphs"])
            if cur_len in (3, 8, 9, 19, 27):
                self.assertLess(float((engine._current_slot().last_logits - ref_step).abs().max().item()), 1e-5)
                kv_d, cv_d = max_cache_and_conv_diff(engine._current_slot().cache, ref_cache)
                self.assertLess(kv_d, 1e-5)
                self.assertLess(cv_d, 1e-5)
        assert warm_graphs is not None
        self.assertEqual(int(dynamo_utils.counters["stats"]["unique_graphs"]) - warm_graphs, 0)

        # `24`-layer `.detach()` check + `causal-conv1d` `(fp32, bf16)` mixed-dtype guard:
        tm = unwrap_inkling_text_model(model)
        kernels = InklingCompiledDecodeKernels(tm.config, use_compile=True)
        c_tmp = create_inkling_loop_cache(tm.config)
        x1 = torch.randn((1, 1, 64), dtype=torch.float32)
        with torch.no_grad():
            for pos_val in (0, 1):
                if pos_val == 1:
                    g_mid = int(dynamo_utils.counters["stats"]["unique_graphs"])
                pos = torch.tensor([[pos_val]], dtype=torch.long)
                for l_idx in range(24):
                    c_idx = visit_to_cache_idx(l_idx if l_idx < 6 else (l_idx + 24 if l_idx >= 18 else l_idx), engine.topology)
                    a_out = kernels.forward_layer_attn_and_post_conv_1tok(tm.layers[l_idx], x1, x1, x1, pos, c_tmp, c_idx)
                    _ = kernels.forward_post_mlp_conv_1tok(tm.layers[l_idx], a_out, c_tmp, c_idx)
        self.assertEqual(int(dynamo_utils.counters["stats"]["unique_graphs"]) - g_mid, 0)

        sconv = copy.deepcopy(tm.layers[0].post_mlp_convolution)
        sconv.conv1d.weight.data = sconv.conv1d.weight.data.to(dtype=torch.bfloat16)
        orig_fn = mil.causal_conv1d_fn

        def _strict_conv1d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, **kw: object) -> torch.Tensor:
            if x.dtype != weight.dtype or (bias is not None and bias.dtype != weight.dtype):
                raise TypeError("Mixed dtype in causal_conv1d_fn")
            return orig_fn(x.float(), weight.float(), bias.float() if bias is not None else None, **kw).to(weight.dtype)

        with mock.patch.object(mil, "causal_conv1d_fn", _strict_conv1d):
            out_g = sconv(torch.randn((1, 5, 64), dtype=torch.float32))
            self.assertEqual(out_g.dtype, torch.float32)

        # Multimodal checkpoint -> text-only CausalLM & zero-hook local loader:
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
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_p = Path(tmp_str)
            mm_dir = tmp_p / "mm_ckpt"
            m_full.save_pretrained(mm_dir)
            hf_tok.save_pretrained(mm_dir)
            (mm_dir / "portia_model_provenance.json").write_text(
                json.dumps({"model_family": "thinkingmachines/Inkling-2-Mini"}) + "\n", encoding="utf-8"
            )
            with mock.patch.dict(os.environ, {"PORTIA_DTYPE": "fp32"}):
                mm_eng = LiveInkling2LoopEngine(str(mm_dir), device="cpu", use_compile=False)
            self.assertEqual(type(mm_eng.model).__name__, "Inkling2LoopForCausalLM")
            self.assertFalse(hasattr(mm_eng.model, "vision_tower"))
            t_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
            with torch.no_grad():
                self.assertLess(float((m_full(t_ids).logits - mm_eng.model(t_ids).logits).abs().max().item()), 1e-5)
            mm_eng.close()

            mini_ckpt = save_miniature_inkling_checkpoint(tmp_p / "plain_ckpt")
            loaded_m, loaded_tok, rev = load_inkling_text_checkpoint(mini_ckpt, device="cpu", local_files_only=True)
            self.assertIsNone(rev)
            self.assertEqual(count_registered_hooks(loaded_m), 0)
            self.assertGreaterEqual(len(loaded_tok), 200_058)

    def test_experts_sync_free_bmm_and_grouped_mm_parity_and_unpatch(self) -> None:
        model, _, _ = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        experts_fp32 = copy.deepcopy(tm.layers[0].mlp.experts).eval().float()
        stock_cls_forward = getattr(type(experts_fp32).forward, "__wrapped__", type(experts_fp32).forward)
        g = torch.Generator(device="cpu").manual_seed(2026)
        n_exp = int(experts_fp32.num_experts)

        for n_tok in (1, 4, 11):
            x_f32 = torch.randn((n_tok, 64), generator=g, dtype=torch.float32)
            raw_idx = torch.randint(0, n_exp, (n_tok, 2), generator=g, dtype=torch.long)
            if n_tok >= 4:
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
        handle = patch_inkling_experts_sync_free(fresh_tm)
        self.assertEqual(handle.num_patched_layers, 24)
        self.assertEqual(patch_inkling_experts_sync_free(fresh_tm).num_patched_layers, 0)
        handle.unpatch()
        self.assertFalse(getattr(fresh_tm.layers[0].mlp.experts, "_portia_sync_free_patched", False))

    @settings(max_examples=6, deadline=None, phases=(Phase.explicit, Phase.reuse, Phase.generate))
    @given(
        prefix_tokens=st.lists(st.integers(min_value=30, max_value=120), min_size=2, max_size=7),
        probe_tok=st.integers(min_value=30, max_value=120),
        next_base_tok=st.integers(min_value=30, max_value=120),
    )
    def test_coldseam4_visit_non_interference_and_sidecar_zener_vocab_patches(
        self,
        prefix_tokens: list[int],
        probe_tok: int,
        next_base_tok: int,
    ) -> None:
        import torch._dynamo.utils as dynamo_utils

        grid = torch.linspace(-250.0, 250.0, steps=1025, dtype=torch.float32)
        z_vals = softcapped_gate_zener(grid, gate_cap=4.0)
        self.assertGreaterEqual(float(z_vals.min().item()), -0.270001)
        self.assertLessEqual(float(z_vals.max().item()), 4.000001)

        model, hf_tok, ll_tok = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        sconv_mod = tm.layers[12].post_mlp_convolution
        gain = compute_shortconv_cursor_gain(sconv_mod)
        assert gain is not None
        w_d = torch.ones((64, 2), dtype=torch.float32)
        self.assertTrue(torch.allclose(precompensate_w_down_for_shortconv(w_d, sconv_mod) * gain.unsqueeze(-1), w_d, atol=1e-6))

        wrapper = SidecarMoEWrapper(64, 4, base_mlp=tm.layers[12].mlp, post_mlp_conv=sconv_mod, device="cpu", use_compile=True)
        wg = torch.full((2, 64), 0.35, dtype=torch.float32)
        wu = torch.full((2, 64), 0.35, dtype=torch.float32)
        wd = torch.full((64, 2), 0.20, dtype=torch.float32)
        wrapper.register_bank_slots("ExoRole:coordinator", w_gate=wg, w_up=wu, w_down=wd, pass_scale=[1.0, 1.0, 0.0])
        wrapper.register_bank_slots("OrientTrunk", w_gate=wg, w_up=wu, w_down=wd, pass_scale=[0.0, 0.0, 1.0])
        x = torch.randn(1, 2, 64, dtype=torch.float32)
        wrapper.swap_bank("ExoRole:coordinator")
        _ = wrapper(x, pass_idx=0)
        warm_g = int(dynamo_utils.counters["stats"]["unique_graphs"])
        _ = wrapper(x, pass_idx=1)
        out_inactive = wrapper(x, pass_idx=2)
        wrapper.swap_bank("Base")
        out_base = wrapper(x, pass_idx=0)
        self.assertEqual(int(dynamo_utils.counters["stats"]["unique_graphs"]) - warm_g, 0)
        self.assertTrue(torch.allclose(out_inactive, out_base, atol=1e-6))

        # ColdSeam4 visit non-interference + zero conv_states[3] bleed:
        alt_pos = [0.8 if j % 2 == 0 else -0.8 for j in range(64)]
        alt_neg = [-x for x in alt_pos]
        cart_bundle = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 6,
            "banks": {
                "ExoPayload:read": {
                    "12": [{"slot_lo": 32, "slot_hi": 34, "w_gate": [alt_pos, alt_neg], "w_up": [[1.0] * 64] * 2, "w_down": [[0.8, 0.8] for _ in range(64)]}]
                },
                "OrientTrunk": {
                    "12@1": [{"slot_lo": 34, "slot_hi": 36, "w_gate": [alt_pos, alt_neg], "w_up": [[1.0] * 64] * 2, "w_down": [[-0.8, -0.8] for _ in range(64)]}]
                },
            },
        }
        unpatched = LiveInkling2LoopEngine.from_model_and_tokenizer(model, hf_tok, ll_tokenizer=ll_tok, use_compile=False)
        patched = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=cart_bundle, use_compile=False
        )
        handle_inkling_worker_request(unpatched, {"op": "prefill", "bank": "Base", "token_batches": [prefix_tokens], "reset_kv": True})
        handle_inkling_worker_request(patched, {"op": "prefill", "bank": "Base", "token_batches": [prefix_tokens], "reset_kv": True})
        self.assertTrue(torch.equal(unpatched._current_slot().last_logits, patched._current_slot().last_logits))
        for s_name in ("v_base", "v0_12", "v1_12"):
            handle_inkling_worker_request(patched, {"op": "clone_kv_slot", "src_kv_slot": "default", "dst_kv_slot": s_name})
        r_base = handle_inkling_worker_request(
            patched, {"op": "consume_token", "kv_slot": "v_base", "bank": "Base", "token_id": probe_tok, "capture_sites": ["12", "12@1"], "capture_residual": True}
        )
        r_v1 = handle_inkling_worker_request(
            patched, {"op": "consume_token", "kv_slot": "v1_12", "bank": "OrientTrunk", "token_id": probe_tok, "capture_sites": ["12", "12@1"], "capture_residual": True}
        )
        self.assertEqual(r_base["captured_sites"]["12"]["residual"], r_v1["captured_sites"]["12"]["residual"])
        self.assertNotEqual(r_base["captured_sites"]["12@1"]["residual"], r_v1["captured_sites"]["12@1"]["residual"])
        c_idx_24 = visit_to_cache_idx(24, patched.topology)
        self.assertEqual(
            float((patched._kv_slots["v1_12"].cache.layers[c_idx_24].conv_states[3] - patched._kv_slots["v_base"].cache.layers[c_idx_24].conv_states[3]).abs().max().item()),
            0.0,
        )
        _ = next_base_tok

        # Reversible `vocab_patches`:
        orig_in = tm.embed_tokens.weight[EXO_CHANNEL_TOKEN_IDS["rg"]].detach().clone()
        orig_out = model.lm_head.weight[EXO_CHANNEL_TOKEN_IDS["rg"]].detach().clone()
        e_p, u_p = project_vocab_rows_to_inkling_hypersphere([0.5] * 64, [-0.5] * 64, d_model=64)
        assert e_p is not None and u_p is not None
        eng_v = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model,
            hf_tok,
            ll_tokenizer=ll_tok,
            cartridge_bundle={
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "base_intermediate_size": 32,
                "widened_slots": 2,
                "vocab_patches": [
                    {
                        "label": "rg",
                        "token_id": EXO_CHANNEL_TOKEN_IDS["rg"],
                        "token_str": "<|content_invoke_tool_rg|>",
                        "embed_row": e_p.tolist(),
                        "unembed_row": u_p.tolist(),
                    }
                ],
                "banks": {},
            },
            use_compile=False,
        )
        eng_v.close()
        self.assertTrue(torch.equal(tm.embed_tokens.weight[EXO_CHANNEL_TOKEN_IDS["rg"]], orig_in))
        self.assertTrue(torch.equal(model.lm_head.weight[EXO_CHANNEL_TOKEN_IDS["rg"]], orig_out))

    def test_gamma1_bare_loop_key_pass_scale_zero_collision_and_inactive_short_circuit(self) -> None:
        """Gamma #1: Bare `"16"` (`pass_scale=[1,0,0]`) + `"16@1"` (`pass_scale=[0,1,0]`) must mount
        disjointly at `v_step=16` and `v_step=28` (`0` duplicate slot collision, `0` entry at `v_step=40`)
        and `SoftcappedSwiGLUSidecar.apply` must short-circuit with `0` linear/router GEMMs on `0.0` passes."""
        topo = INKLING_2_MINI_3PASS
        alt = [0.5 if i % 2 == 0 else -0.5 for i in range(64)]
        manifest = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 4,
            "banks": {
                "OrientTrunk": {
                    "16": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [1.0, 0.0, 0.0],
                            "w_gate": [alt, [-x for x in alt]],
                            "w_up": [[0.4] * 64, [0.4] * 64],
                            "w_down": [[0.2, 0.2] for _ in range(64)],
                        }
                    ],
                    "16@1": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.0, 1.0, 0.0],
                            "w_gate": [alt, [-x for x in alt]],
                            "w_up": [[0.6] * 64, [0.6] * 64],
                            "w_down": [[-0.3, -0.3] for _ in range(64)],
                        }
                    ],
                }
            },
        }
        bank = VisitStepSidecarBank.from_cartridge_manifest(manifest, d_model=64, base_m=32, topology=topo)
        smap = bank._by_bank["OrientTrunk"]
        self.assertEqual(sorted(smap.keys()), [16, 28])
        self.assertNotIn(40, smap)
        self.assertEqual(int(smap[16].w_gate.shape[0]), 2)
        self.assertEqual(int(smap[28].w_gate.shape[0]), 2)
        self.assertEqual(smap[16].active_passes, (True, False, False))
        self.assertEqual(smap[28].active_passes, (False, True, False))

        # Prove `apply(..., pass_idx=1)` on `smap[16]` returns identical tensor object with 0 F.linear calls:
        post_h = torch.randn(1, 2, 64, dtype=torch.float32)
        pre_z = torch.randn(1, 2, 64, dtype=torch.float32)
        with mock.patch("torch.nn.functional.linear", side_effect=AssertionError("inactive pass must not run GEMM")):
            out_short = smap[16].apply(post_h, pre_mlp_input=pre_z, pass_idx=1)
        self.assertIs(out_short, post_h)

    def test_gamma2_joint_128_plus_r_top_k_router_and_step_batcher_router_wrapper_parity(self) -> None:
        """Gamma #2: Joint `E + R` Top-`k` competition caps total sidecar scale `<= routed_scaling_factor`
        when multiple sidecar slots win, and `ContinuousStepBatcher` uses `SidecarMoEWrapper` (`_can_use_layer_wrappers=True`)
        with exact `< 1e-6` parity against `apply_visit_step` for router-gated + mixed-calibration cartridges."""
        model, hf_tok, ll_tok = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        base_mlp = tm.layers[12].mlp
        base_gate = base_mlp.gate
        routed_scale = float(getattr(base_gate, "routed_scaling_factor", 1.0))

        # Construct 4 sidecar slots whose router logits (+25.0) strongly beat all base experts:
        r_w = torch.zeros((4, 64), dtype=torch.float32)
        r_b = torch.full((4,), 25.0, dtype=torch.float32)
        x_probe = torch.ones((2, 3, 64), dtype=torch.float32)
        scales = compute_router_scale_batch(x_probe, base_mlp, r_w, r_b)
        self.assertEqual(tuple(scales.shape), (2, 3, 4))
        summed = scales.sum(dim=-1)
        self.assertTrue(torch.all(summed <= routed_scale + 1e-5), f"Joint Top-k sum exceeded {routed_scale}: {summed}")
        self.assertTrue(torch.allclose(summed, torch.full_like(summed, routed_scale), atol=1e-4))

        # `active_slot_mask=[True, False]`: masked-out slot 1 (even with +25.0 bias) gets 0.0 and steals 0 Top-k mass:
        partial_scales = compute_router_scale_batch(
            x_probe,
            base_mlp,
            r_w[:2],
            torch.tensor([25.0, 25.0], dtype=torch.float32),
            active_slot_mask=torch.tensor([True, False]),
        )
        self.assertGreater(float(partial_scales[..., 0].min().item()), 0.1)
        self.assertEqual(float(partial_scales[..., 1].abs().max().item()), 0.0)

        # Mount cartridge with BOTH `router_weight`/`router_bias` AND mixed `post_conv_calibrated` slots,
        # and prove `StepBatcher` enables `_can_use_layer_wrappers` and matches `apply_visit_step` to `< 1e-6`:
        alt = [0.45 if i % 2 == 0 else -0.45 for i in range(64)]
        routed_cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 4,
            "banks": {
                "ExoPayload:rg": {
                    "12@1": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "pass_scale": [0.0, 1.0, 0.0],
                            "w_gate": [alt],
                            "w_up": [[0.4] * 64],
                            "w_down": [[0.25] for _ in range(64)],
                            "router_weights": [[0.3] * 64],
                            "router_biases": [4.0],
                            "post_conv_calibrated": False,
                        },
                        {
                            "slot_lo": 33,
                            "slot_hi": 34,
                            "pass_scale": [0.0, 1.0, 0.0],
                            "w_gate": [[-x for x in alt]],
                            "w_up": [[0.35] * 64],
                            "w_down": [[0.18] for _ in range(64)],
                            "post_conv_calibrated": True,
                        },
                    ]
                }
            },
        }
        eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=routed_cart, use_compile=False
        )
        self.assertTrue(eng.step_batcher._can_use_layer_wrappers)
        self.assertIn(12, eng.step_batcher._layer_wrappers)

        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        for s_name in ("routed_direct", "routed_batch"):
            handle_inkling_worker_request(
                eng, {"op": "prefill", "kv_slot": s_name, "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
            )
        handle_inkling_worker_request(
            eng, {"op": "consume_token", "kv_slot": "routed_direct", "bank": "ExoPayload:rg", "token_id": 55}
        )
        from inkling_worker.batching.step_batcher import BatchStepCursor

        step_res = eng.step_batcher.step_decode_batch(
            [BatchStepCursor(slot=eng._kv_slots["routed_batch"], token_id=55, resolved_bank="ExoPayload:rg")]
        )[0]
        diff = float((eng._kv_slots["routed_direct"].last_logits - step_res.logits_1d).abs().max().item())
        self.assertLess(diff, 1e-6)

    def test_p1_3_permanent_static_disjoint_slots_concat_at_same_visit_step(self) -> None:
        from worker_common.banks import INKLING_2_MINI_3PASS, LoopSiteKey, coord_to_visit_step

        d_model = 64
        g = torch.Generator(device="cpu").manual_seed(20261125)
        wg_1 = torch.randn((1, d_model), generator=g, dtype=torch.float32) * 0.35
        wu_1 = torch.randn((1, d_model), generator=g, dtype=torch.float32) * 0.35
        wd_1 = torch.randn((d_model, 1), generator=g, dtype=torch.float32) * 0.25
        wg_2 = torch.randn((2, d_model), generator=g, dtype=torch.float32) * 0.30
        wu_2 = torch.randn((2, d_model), generator=g, dtype=torch.float32) * 0.30
        wd_2 = torch.randn((d_model, 2), generator=g, dtype=torch.float32) * 0.20

        entry_1 = {
            "slot_lo": 32,
            "slot_hi": 33,
            "pass_scale": [1.0, 0.5, 1.0],
            "w_gate": wg_1.tolist(),
            "w_up": wu_1.tolist(),
            "w_down": wd_1.tolist(),
            "post_conv_calibrated": True,
        }
        entry_2 = {
            "slot_lo": 33,
            "slot_hi": 35,
            "pass_scale": [0.25, 1.0, 0.75],
            "w_gate": wg_2.tolist(),
            "w_up": wu_2.tolist(),
            "w_down": wd_2.tolist(),
            "post_conv_calibrated": True,
        }

        def _make_perm_bank(entries: list[dict[str, object]]) -> VisitStepSidecarBank:
            return VisitStepSidecarBank.from_cartridge_manifest(
                {
                    "model_id": "thinkingmachines/Inkling-2-Mini",
                    "base_intermediate_size": 32,
                    "widened_slots": 4,
                    "banks": {},
                    "permanent_static": {"17@2": entries},
                },
                d_model=d_model,
                base_m=32,
            )

        sb_1 = _make_perm_bank([entry_1])
        sb_2 = _make_perm_bank([entry_2])
        sb_both = _make_perm_bank([entry_1, entry_2])

        v_step = coord_to_visit_step(LoopSiteKey(layer=17, visit=2), INKLING_2_MINI_3PASS)
        self.assertEqual(tuple(sb_both._permanent_static[v_step].w_gate.shape), (3, d_model))
        self.assertEqual(tuple(sb_both._permanent_static[v_step].w_down.shape), (d_model, 3))

        z_pre = torch.randn((2, 4, d_model), generator=g, dtype=torch.float32)
        h_post = torch.randn((2, 4, d_model), generator=g, dtype=torch.float32)
        out_1 = sb_1.apply_visit_step("Base", v_step, h_post, pre_mlp_input=z_pre)
        out_2 = sb_2.apply_visit_step("Base", v_step, h_post, pre_mlp_input=z_pre)
        out_both = sb_both.apply_visit_step("Base", v_step, h_post, pre_mlp_input=z_pre)

        delta_1 = out_1 - h_post
        delta_2 = out_2 - h_post
        delta_both = out_both - h_post
        self.assertGreater(float(delta_1.abs().max().item()), 1e-3)
        self.assertGreater(float(delta_2.abs().max().item()), 1e-3)
        self.assertLess(float((delta_both - (delta_1 + delta_2)).abs().max().item()), 5e-6)

    def test_r3_fractional_pass_scale_no_squaring_same_weights_per_pass_and_multi_overlay_parity(self) -> None:
        """[R-3]: Verify `SoftcappedSwiGLUSidecar` materializes `[3, width]` `slot_pass_scales`
        unconditionally, `SidecarMoEWrapper` has zero `pass_scale_buf` (`0.5 -> 0.5`, never `0.25`),
        shared weights with distinct per-pass scales (`16@0` vs `16@2`) or calibration never collapse,
        and `max|apply_visit_step - SidecarMoEWrapper| < 1e-6` across fractional `(0.35, 0.70, 0.50)`,
        routed + unrouted slots, and multi-sidecar overlays."""
        from inkling_worker.batching.step_batcher import BatchStepCursor
        from inkling_worker.sidecar_banks import SoftcappedSwiGLUSidecar

        model, hf_tok, ll_tok = build_miniature_inkling_components()
        tm = unwrap_inkling_text_model(model)
        d_model = 64
        g = torch.Generator(device="cpu").manual_seed(20261125)

        # 1. Direct constructor materializes `[3, width]` `slot_pass_scales` unconditionally:
        wg_dir = torch.randn((3, d_model), generator=g, dtype=torch.float32) * 0.4
        wu_dir = torch.randn((3, d_model), generator=g, dtype=torch.float32) * 0.4
        wd_dir = torch.randn((d_model, 3), generator=g, dtype=torch.float32) * 0.3
        sc_direct = SoftcappedSwiGLUSidecar(
            visit_step=16,
            w_gate=wg_dir,
            w_up=wu_dir,
            w_down=wd_dir,
            pass_scale=(0.35, 0.70, 0.50),
        )
        self.assertIsNotNone(sc_direct.slot_pass_scales)
        assert sc_direct.slot_pass_scales is not None
        self.assertEqual(tuple(sc_direct.slot_pass_scales.shape), (3, 3))
        self.assertTrue(torch.allclose(sc_direct.slot_pass_scales[:, 0], torch.tensor([0.35, 0.70, 0.50])))

        # 2. Prove `0.5 -> 0.5` linear scaling (never `0.25` squaring) + `< 1e-6` `apply_visit_step` == `SidecarMoEWrapper`:
        rw_2 = torch.randn((2, d_model), generator=g, dtype=torch.float32) * 0.35
        rb_2 = torch.tensor([3.5, 2.5], dtype=torch.float32)
        wg_shared = torch.randn((2, d_model), generator=g, dtype=torch.float32) * 0.35
        wu_shared = torch.randn((2, d_model), generator=g, dtype=torch.float32) * 0.35
        wd_shared = torch.randn((d_model, 2), generator=g, dtype=torch.float32) * 0.12

        def _make_manifest(scale_vec: list[float], *, routed: bool, post_cal: bool) -> dict[str, object]:
            ent: dict[str, object] = {
                "slot_lo": 32,
                "slot_hi": 34,
                "pass_scale": scale_vec,
                "w_gate": wg_shared.tolist(),
                "w_up": wu_shared.tolist(),
                "w_down": wd_shared.tolist(),
                "post_conv_calibrated": post_cal,
            }
            if routed:
                ent["router_weights"] = rw_2.tolist()
                ent["router_biases"] = rb_2.tolist()
            return {
                "model_id": "thinkingmachines/Inkling-2-Mini",
                "base_intermediate_size": 32,
                "widened_slots": 8,
                "banks": {"ExoPayload:rg": {"14": [ent]}},
            }

        x_probe = torch.randn((3, 1, d_model), generator=g, dtype=torch.float32)
        h_zero = torch.zeros_like(x_probe)
        for routed in (False, True):
            for post_cal in (False, True):
                sb_unit = VisitStepSidecarBank.from_cartridge_manifest(
                    _make_manifest([1.0, 1.0, 1.0], routed=routed, post_cal=post_cal),
                    d_model=d_model,
                    base_m=32,
                )
                sb_frac = VisitStepSidecarBank.from_cartridge_manifest(
                    _make_manifest([0.35, 0.70, 0.50], routed=routed, post_cal=post_cal),
                    d_model=d_model,
                    base_m=32,
                )
                sb_unit.bind_model(model, tm)
                sb_frac.bind_model(model, tm)
                wrap_frac = sb_frac.build_layer_moe_wrapper(
                    14,
                    d_model=d_model,
                    max_slots=4,
                    base_mlp=tm.layers[14].mlp,
                    post_mlp_conv=tm.layers[14].post_mlp_convolution,
                    device="cpu",
                    use_compile=False,
                )
                self.assertFalse(hasattr(wrap_frac, "pass_scale_buf"))
                wrap_frac.swap_bank("ExoPayload:rg")

                for p_idx, expected_mult in enumerate((0.35, 0.70, 0.50)):
                    vs = coord_to_visit_step(LoopSiteKey(layer=14, visit=p_idx))
                    d_unit = sb_unit.apply_visit_step("ExoPayload:rg", vs, h_zero, pre_mlp_input=x_probe)
                    d_visit = sb_frac.apply_visit_step("ExoPayload:rg", vs, h_zero, pre_mlp_input=x_probe)
                    d_wrap = wrap_frac.forward_sidecar_delta(x_probe, pass_idx=p_idx, pre_conv=False)
                    self.assertGreater(float(d_unit.abs().max().item()), 1e-3)
                    self.assertLess(
                        float((d_visit - expected_mult * d_unit).abs().max().item()),
                        1e-6,
                        f"Linear pass_scale violated (routed={routed}, post_cal={post_cal}, p={p_idx})",
                    )
                    self.assertLess(
                        float((d_visit - d_wrap).abs().max().item()),
                        1e-6,
                        f"apply_visit_step != SidecarMoEWrapper (routed={routed}, post_cal={post_cal}, p={p_idx})",
                    )

        # 3. `same_weights` non-collapse across `16@0`, `16@1`, `16@2` sharing identical weights
        #    with distinct per-pass scales AND distinct `post_conv_calibrated` flags, plus multi-sidecar overlays:
        distinct_pass_cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 8,
            "banks": {
                "ExoPayload:edit": {
                    # Identical weights across all 3 passes of layer 16, but distinct per-pass scales (0.35 vs 0.70 vs 0.50)
                    # and distinct `post_conv_calibrated` on 16@2:
                    "16": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.35, 0.0, 0.0],
                            "w_gate": wg_shared.tolist(),
                            "w_up": wu_shared.tolist(),
                            "w_down": wd_shared.tolist(),
                            "router_weights": rw_2.tolist(),
                            "router_biases": rb_2.tolist(),
                            "post_conv_calibrated": False,
                        }
                    ],
                    "16@1": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.0, 0.70, 0.0],
                            "w_gate": wg_shared.tolist(),
                            "w_up": wu_shared.tolist(),
                            "w_down": wd_shared.tolist(),
                            "router_weights": rw_2.tolist(),
                            "router_biases": rb_2.tolist(),
                            "post_conv_calibrated": False,
                        }
                    ],
                    "16@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.0, 0.0, 0.50],
                            "w_gate": wg_shared.tolist(),
                            "w_up": wu_shared.tolist(),
                            "w_down": wd_shared.tolist(),
                            "router_weights": rw_2.tolist(),
                            "router_biases": rb_2.tolist(),
                            "post_conv_calibrated": True,
                        }
                    ],
                },
                "OrientTrunk": {
                    "12": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.35, 0.70, 0.50],
                            "w_gate": wg_shared.tolist(),
                            "w_up": wu_shared.tolist(),
                            "w_down": wd_shared.tolist(),
                            "post_conv_calibrated": False,
                        }
                    ]
                },
            },
        }
        overlay_alt_cart = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": 32,
            "widened_slots": 8,
            "banks": {
                "ExoPayload:edit": {
                    "16@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 34,
                            "pass_scale": [0.0, 0.0, 0.65],
                            "w_gate": (-wg_shared).tolist(),
                            "w_up": wu_shared.tolist(),
                            "w_down": wd_shared.tolist(),
                            "post_conv_calibrated": True,
                        }
                    ]
                }
            },
        }

        eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=distinct_pass_cart, use_compile=False
        )
        self.assertTrue(eng.step_batcher._can_use_layer_wrappers)
        self.assertIn(16, eng.step_batcher._layer_wrappers)
        self.assertIn(12, eng.step_batcher._layer_wrappers)

        alt_sb = VisitStepSidecarBank.from_cartridge_manifest(overlay_alt_cart, d_model=d_model, base_m=32)
        alt_sb.bind_model(model, tm)

        prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        for s_name in ("ref_edit", "bat_edit", "ref_orient", "bat_orient", "ref_ov", "bat_ov"):
            handle_inkling_worker_request(
                eng, {"op": "prefill", "kv_slot": s_name, "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
            )
        eng._kv_slots["ref_ov"].sidecar_override = alt_sb
        eng._kv_slots["bat_ov"].sidecar_override = alt_sb

        eng.consume_token("ExoPayload:edit", 57, slot_id="ref_edit")
        eng.consume_token("OrientTrunk", 58, slot_id="ref_orient")
        eng.consume_token("ExoPayload:edit", 59, slot_id="ref_ov", sidecar_bank=alt_sb)

        # Pure default-bank batch (exercises `SidecarMoEWrapper` directly on layers 12 and 16):
        res_default = eng.step_batcher.step_decode_batch(
            [
                BatchStepCursor(slot=eng._kv_slots["bat_edit"], token_id=57, resolved_bank="ExoPayload:edit"),
                BatchStepCursor(slot=eng._kv_slots["bat_orient"], token_id=58, resolved_bank="OrientTrunk"),
            ]
        )
        self.assertLess(
            float((eng._kv_slots["ref_edit"].last_logits - res_default[0].logits_1d).abs().max().item()),
            1e-6,
        )
        self.assertLess(
            float((eng._kv_slots["ref_orient"].last_logits - res_default[1].logits_1d).abs().max().item()),
            1e-6,
        )

        # Mixed multi-sidecar overlay batch (`default_sb` + custom `alt_sb` in one batch):
        handle_inkling_worker_request(
            eng, {"op": "prefill", "kv_slot": "bat_edit_mix", "bank": "Base", "token_batches": [prompt_ids], "reset_kv": True}
        )
        res_mixed = eng.step_batcher.step_decode_batch(
            [
                BatchStepCursor(
                    slot=eng._kv_slots["bat_edit_mix"],
                    token_id=57,
                    resolved_bank="ExoPayload:edit",
                    sidecar_bank=eng.sidecar_bank,
                ),
                BatchStepCursor(
                    slot=eng._kv_slots["bat_ov"],
                    token_id=59,
                    resolved_bank="ExoPayload:edit",
                    sidecar_bank=alt_sb,
                ),
            ]
        )
        self.assertLess(
            float((eng._kv_slots["ref_edit"].last_logits - res_mixed[0].logits_1d).abs().max().item()),
            1e-6,
        )
        self.assertLess(
            float((eng._kv_slots["ref_ov"].last_logits - res_mixed[1].logits_1d).abs().max().item()),
            1e-6,
        )
        eng.close()

    def test_swa_ring_attention_retains_most_recent_w_tail_when_exceeding_window(self) -> None:
        """Verify `SwaRingAttention.forward_decode_step` slices `-w:` (retaining the most recent `w`
        KV positions and dropping expired prefix positions) across `raw_len == w + 1` and `raw_len > w + 1`."""
        from inkling_worker.attention_kernels import SwaRingAttention

        g = torch.Generator(device="cpu").manual_seed(20261128)
        w = 4
        swa = SwaRingAttention(window_tokens=w, use_compile=False)
        q = torch.randn((2, 4, 1, 16), generator=g, dtype=torch.float32)
        sink_logit = torch.full((2, 4, 1, 1), -8.0, dtype=torch.float32)
        near_bias = torch.linspace(-0.3, 0.4, steps=w, dtype=torch.float32).view(1, 1, 1, w).expand(2, 4, 1, w)

        for raw_len in (w + 1, w + 2, w + 5):
            with self.subTest(raw_len=raw_len):
                k_full = torch.randn((2, 2, raw_len, 16), generator=g, dtype=torch.float32)
                v_full = torch.randn((2, 2, raw_len, 16), generator=g, dtype=torch.float32)
                out_full = swa.forward_decode_step(
                    q, k_full, v_full, sink_logit, near_bias, valid_kv_len=raw_len
                )
                out_tail_ref = swa.forward_decode_step(
                    q, k_full[:, :, -w:, :], v_full[:, :, -w:, :], sink_logit, near_bias, valid_kv_len=w
                )
                self.assertTrue(torch.allclose(out_full, out_tail_ref, atol=1e-6))

                # Evicted prefix positions `[0 : raw_len - w]` MUST have exact 0.0 influence:
                v_mut_prefix = v_full.clone()
                v_mut_prefix[:, :, : raw_len - w, :] += 500.0
                out_mut_prefix = swa.forward_decode_step(
                    q, k_full, v_mut_prefix, sink_logit, near_bias, valid_kv_len=raw_len
                )
                self.assertEqual(float((out_full - out_mut_prefix).abs().max().item()), 0.0)

                # Newest tail position `[-1]` MUST actively contribute:
                v_mut_newest = v_full.clone()
                v_mut_newest[:, :, -1:, :] += 25.0
                out_mut_newest = swa.forward_decode_step(
                    q, k_full, v_mut_newest, sink_logit, near_bias, valid_kv_len=raw_len
                )
                self.assertGreater(float((out_full - out_mut_newest).abs().max().item()), 1e-2)


if __name__ == "__main__":
    unittest.main()
