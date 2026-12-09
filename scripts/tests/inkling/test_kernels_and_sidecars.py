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

    def test_fast_rms_norm_message_gate_cache_invalidation_and_swa_zero_sink_reuse(self) -> None:
        """[Witness vs Control]: Verify C++ `F.rms_norm`, fused `MessageGate` (including in-place
        `forget_gate_proj.weight.data.add_(0.1)` and parameter swap invalidation, exact `float32` return dtype,
        and activation autograd preservation), `InklingCompiledDecodeKernels` detached weight-pack caching,
        and `SwaRingAttention` steady-state `zero_sink_kv` reuse (`0` `torch.zeros` calls)."""
        from transformers.models.inkling2_loop import Inkling2LoopTextConfig, modeling_inkling2_loop as mil
        from inkling_worker.attention_kernels import SwaRingAttention, _ZERO_SINK_KV_CACHE
        from worker_common.inkling_loop_pass import (
            FastNormsAndGatesPatchHandle,
            patch_inkling_fast_norms_and_gates,
        )

        g = torch.Generator(device="cpu").manual_seed(20261208)
        cfg = Inkling2LoopTextConfig(
            hidden_size=128,
            loop_gate_rank=16,
            moe_intermediate_size=96,
            n_routed_experts=4,
            num_experts_per_tok=2,
        )

        # 1. Weighted & Unweighted RMSNorm parity across FP32, BF16, and mixed (FP32 x, BF16 weight) + mutation:
        for x_dt in (torch.float32, torch.bfloat16):
            x = torch.randn((2, 5, 128), generator=g, dtype=x_dt)
            u_ctrl = mil.Inkling2LoopUnweightedRMSNorm(eps=1e-6)
            u_wit = copy.deepcopy(u_ctrl)
            h_u = patch_inkling_fast_norms_and_gates(u_wit)
            self.assertIsInstance(h_u, FastNormsAndGatesPatchHandle)
            self.assertEqual(h_u.num_patched_modules, 1)
            self.assertEqual(float((u_wit(x).float() - u_ctrl(x).float()).abs().max().item()), 0.0)
            h_u.unpatch()

            for w_dt in (torch.float32, torch.bfloat16):
                r_ctrl = mil.Inkling2LoopRMSNorm(128, eps=1e-6)
                r_ctrl.weight.data = torch.randn((128,), generator=g, dtype=w_dt)
                r_wit = copy.deepcopy(r_ctrl)
                with patch_inkling_fast_norms_and_gates(r_wit):
                    self.assertEqual(float((r_wit(x).float() - r_ctrl(x).float()).abs().max().item()), 0.0)
                    r_ctrl.weight.data.add_(0.15)
                    r_wit.weight.data.add_(0.15)
                    self.assertEqual(float((r_wit(x).float() - r_ctrl(x).float()).abs().max().item()), 0.0)

        # 2. Fused MessageGate parity, float32 output dtype, in-place `.weight.data.add_(0.1)`, param swap, & autograd:
        mg_ctrl = mil.Inkling2LoopMessageGate(cfg).eval()
        mg_ctrl.down_proj.weight.data = mg_ctrl.down_proj.weight.data.to(torch.bfloat16)
        mg_wit = copy.deepcopy(mg_ctrl)
        mg_handle = patch_inkling_fast_norms_and_gates(mg_wit)
        # Patched MessageGate + its internal UnweightedRMSNorm:
        self.assertGreaterEqual(mg_handle.num_patched_modules, 1)

        for in_dt in (torch.float32, torch.bfloat16):
            h_in = torch.randn((2, 3, 128), generator=g, dtype=in_dt)
            m_in = torch.randn((2, 3, 128), generator=g, dtype=in_dt)
            with torch.no_grad():
                out_ctrl = mg_ctrl(h_in, m_in)
                out_wit = mg_wit(h_in, m_in)
            self.assertEqual(out_wit.dtype, torch.float32)
            self.assertLess(float((out_wit - out_ctrl).abs().max().item()), 1e-6)

        # Mutate `forget_gate_proj.weight.data.add_(0.1)` in-place (note: `.data.add_` leaves `_version` == 0!):
        h_probe = torch.randn((1, 2, 128), generator=g, dtype=torch.bfloat16)
        m_probe = torch.randn((1, 2, 128), generator=g, dtype=torch.bfloat16)
        with torch.no_grad():
            before_mut = mg_wit(h_probe, m_probe).clone()
            mg_ctrl.forget_gate_proj.weight.data.add_(0.1)
            mg_wit.forget_gate_proj.weight.data.add_(0.1)
            after_f_wit = mg_wit(h_probe, m_probe)
            after_f_ctrl = mg_ctrl(h_probe, m_probe)
            self.assertGreater(float((after_f_wit - before_mut).abs().max().item()), 1e-3)
            self.assertLess(float((after_f_wit - after_f_ctrl).abs().max().item()), 1e-6)

            # Mutate `message_gate_proj.weight.data.add_(-0.12)` in-place as well:
            mg_ctrl.message_gate_proj.weight.data.add_(-0.12)
            mg_wit.message_gate_proj.weight.data.add_(-0.12)
            after_m_wit = mg_wit(h_probe, m_probe)
            after_m_ctrl = mg_ctrl(h_probe, m_probe)
            self.assertGreater(float((after_m_wit - after_f_wit).abs().max().item()), 1e-3)
            self.assertLess(float((after_m_wit - after_m_ctrl).abs().max().item()), 1e-6)

            # Replace `forget_gate_proj.weight` with a brand-new `nn.Parameter` (`data_ptr()` changes):
            new_fw = torch.randn_like(mg_ctrl.forget_gate_proj.weight)
            mg_ctrl.forget_gate_proj.weight = torch.nn.Parameter(new_fw.clone())
            mg_wit.forget_gate_proj.weight = torch.nn.Parameter(new_fw.clone())
            after_swap_wit = mg_wit(h_probe, m_probe)
            after_swap_ctrl = mg_ctrl(h_probe, m_probe)
            self.assertLess(float((after_swap_wit - after_swap_ctrl).abs().max().item()), 1e-6)

        # Verify activation autograd (`visit48_capture` backward compatibility):
        h_g1 = h_probe.float().detach().requires_grad_(True)
        m_g1 = m_probe.float().detach().requires_grad_(True)
        h_g2 = h_probe.float().detach().requires_grad_(True)
        m_g2 = m_probe.float().detach().requires_grad_(True)
        mg_ctrl(h_g1, m_g1).sum().backward()
        mg_wit(h_g2, m_g2).sum().backward()
        assert h_g1.grad is not None and h_g2.grad is not None and m_g1.grad is not None and m_g2.grad is not None
        self.assertLess(float((h_g1.grad - h_g2.grad).abs().max().item()), 1e-6)
        self.assertLess(float((m_g1.grad - m_g2.grad).abs().max().item()), 1e-6)
        mg_handle.unpatch()
        self.assertFalse(hasattr(mg_wit, "_portia_combined_fg_cache"))

        # 3. `SwaRingAttention` steady-state (`b_orig == b_pad`, `eff_len == w`) zero-sink cache (`0` `torch.zeros`):
        w = 8
        swa = SwaRingAttention(window_tokens=w, use_compile=False)
        q_s = torch.randn((2, 4, 1, 16), generator=g, dtype=torch.bfloat16)
        k_s = torch.randn((2, 2, w + 3, 16), generator=g, dtype=torch.bfloat16)
        v_s = torch.randn((2, 2, w + 3, 16), generator=g, dtype=torch.bfloat16)
        sink_s = torch.randn((2, 4, 1, 1), generator=g, dtype=torch.float32)
        rb_s = torch.randn((2, 4, 1, w), generator=g, dtype=torch.float32)
        _ = swa.forward_decode_step(q_s, k_s, v_s, sink_s, rb_s, valid_kv_len=w + 3)
        self.assertIn((q_s.device, 2, 2, 16), _ZERO_SINK_KV_CACHE)
        with mock.patch.object(torch, "zeros", side_effect=AssertionError("unexpected torch.zeros in SWA steady state")):
            out_steady = swa.forward_decode_step(q_s, k_s, v_s, sink_s, rb_s, valid_kv_len=w + 3)
        self.assertEqual(out_steady.dtype, torch.bfloat16)

        # 4. `InklingCompiledDecodeKernels` detached weight-pack caching + mutation/replacement invalidation:
        model, _, _ = build_miniature_inkling_components(seed=31, vocab_full=False, build_ll_tok=False)
        tm = unwrap_inkling_text_model(model)
        dk = InklingCompiledDecodeKernels(tm.config, use_compile=False)
        c_dk = create_inkling_loop_cache(tm.config)
        lyr0 = tm.layers[0]
        x_1t = torch.randn((1, 1, 64), generator=g, dtype=torch.float32)
        pos0 = torch.tensor([[0]], dtype=torch.long)
        _ = dk.forward_layer_attn_and_post_conv_1tok(lyr0, x_1t, x_1t, x_1t, pos0, c_dk, 0)
        _ = dk.forward_post_mlp_conv_1tok(lyr0, x_1t, c_dk, 0)
        pack_a = dk._get_layer_pack(lyr0)
        self.assertIs(dk._get_layer_pack(lyr0), pack_a)
        # Replacing `.data` with a fresh tensor invalidates and rebuilds `_LayerDecodeWeightPack`:
        lyr0.post_mlp_convolution.conv1d.weight.data = lyr0.post_mlp_convolution.conv1d.weight.data.clone() + 0.05
        pack_b = dk._get_layer_pack(lyr0)
        self.assertIsNot(pack_b, pack_a)

    def test_triton_interpret_softcapped_swiglu_message_gate_and_short_conv_1tok_parity(self) -> None:
        """[Witness vs Control]: Clean subprocess with `TRITON_INTERPRET=1` active prior to `import triton`
        verifies 1-pass `@triton.jit` `_softcapped_swiglu_kernel`, `_dual_rms_norm_cat_kernel`,
        `_message_gate_mix_kernel`, and `_short_conv_1tok_kernel` across FP32 & BF16, out-of-place & in-place
        `conv_states[3]`, `0` `.tolist()` / `.item()` host syncs, and full `48`-visit loop parity."""
        import subprocess
        import textwrap
        from worker_common.inkling_loop_pass import HAS_TRITON

        if not HAS_TRITON:
            self.skipTest("triton is not installed")

        child_code = textwrap.dedent(
            """
            import copy
            import os
            from unittest.mock import patch
            import torch
            from transformers.models.inkling2_loop import Inkling2LoopTextConfig, modeling_inkling2_loop as mil

            from inkling_worker.attention_kernels import (
                InklingCompiledDecodeKernels,
                _short_conv_step_raw,
                triton_short_conv_1tok,
            )
            from inkling_worker.kv_snapshots import create_inkling_loop_cache
            from inkling_worker.self_test import build_miniature_inkling_components
            from worker_common.inkling_loop_pass import (
                can_use_triton_fast_kernels,
                patch_inkling_experts_sync_free,
                patch_inkling_fast_norms_and_gates,
                run_48_visit_pass,
                triton_dual_rms_norm_cat,
                triton_message_gate_mix,
                triton_softcapped_swiglu,
            )

            assert can_use_triton_fast_kernels(torch.device("cpu")) is True
            gen = torch.Generator(device="cpu").manual_seed(20261208)

            # 1. Fused Triton `_softcapped_swiglu_kernel` across FP32 (rtol=1e-6, atol=1e-6) & BF16 + 0 host syncs:
            c1, c2 = 4.0, 25.0
            for dt in (torch.float32, torch.bfloat16):
                for i_cols in (64, 300):
                    gu = (torch.randn((5, 2 * i_cols), generator=gen, dtype=torch.float32) * 3.5).to(dt)
                    g_ref, u_ref = gu.chunk(2, dim=-1)
                    gf, uf = g_ref.float(), u_ref.float()
                    ctrl = ((torch.tanh(gf / c1) * c1) * torch.sigmoid(gf) * (torch.tanh(uf / c2) * c2)).to(dt)
                    with (
                        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("forbidden .tolist()")),
                        patch.object(torch.Tensor, "item", side_effect=AssertionError("forbidden .item()")),
                    ):
                        wit = triton_softcapped_swiglu(gu, c1, c2)
                    assert wit.dtype == dt and wit.shape == ctrl.shape
                    if dt == torch.float32:
                        torch.testing.assert_close(wit, ctrl, rtol=1e-6, atol=2e-6)
                    else:
                        torch.testing.assert_close(wit.float(), ctrl.float(), rtol=1e-2, atol=2e-2)

            # 2. Fused Triton `MessageGate` (`_dual_rms_norm_cat_kernel` + `_message_gate_mix_kernel`) + weight mutation:
            cfg = Inkling2LoopTextConfig(hidden_size=160, loop_gate_rank=16)
            mg_ctrl = mil.Inkling2LoopMessageGate(cfg).eval()
            mg_ctrl.down_proj.weight.data = mg_ctrl.down_proj.weight.data.to(torch.bfloat16)
            mg_wit = copy.deepcopy(mg_ctrl)
            patch_inkling_fast_norms_and_gates(mg_wit)
            for dt in (torch.float32, torch.bfloat16):
                h = torch.randn((2, 3, 160), generator=gen, dtype=dt)
                m = torch.randn((2, 3, 160), generator=gen, dtype=dt)
                with torch.no_grad():
                    ref_mg = mg_ctrl(h, m)
                    with (
                        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("forbidden .tolist()")),
                        patch.object(torch.Tensor, "item", side_effect=AssertionError("forbidden .item()")),
                    ):
                        out_mg = mg_wit(h, m)
                assert out_mg.dtype == torch.float32
                diff_mg = float((out_mg - ref_mg).abs().max().item())
                assert diff_mg < 1e-4, f"message_gate triton dt={dt} diff={diff_mg}"

            # Mutate `forget_gate_proj.weight.data.add_(0.1)` under Triton path too:
            with torch.no_grad():
                mg_ctrl.forget_gate_proj.weight.data.add_(0.1)
                mg_wit.forget_gate_proj.weight.data.add_(0.1)
                h2 = torch.randn((1, 2, 160), generator=gen, dtype=torch.bfloat16)
                m2 = torch.randn((1, 2, 160), generator=gen, dtype=torch.bfloat16)
                assert float((mg_wit(h2, m2) - mg_ctrl(h2, m2)).abs().max().item()) < 1e-4

            # 3. Direct 1-launch Triton `_short_conv_1tok_kernel` (out-of-place, in-place, bias/no-bias, FP32 & BF16):
            for dt, tol in ((torch.float32, 1e-6), (torch.bfloat16, 0.0)):
                for has_b in (False, True):
                    for inplace in (False, True):
                        x_c = torch.randn((3, 1, 300), generator=gen, dtype=dt)
                        prev_c = torch.randn((3, 300, 4), generator=gen, dtype=torch.float32)
                        w_c = torch.randn((300, 4), generator=gen, dtype=dt)
                        b_c = torch.randn((300,), generator=gen, dtype=dt) if has_b else None
                        c_out, c_nxt = _short_conv_step_raw(x_c, prev_c.clone(), w_c, b_c)
                        st_buf = prev_c.clone() if inplace else None
                        with (
                            patch.object(torch.Tensor, "tolist", side_effect=AssertionError("forbidden .tolist()")),
                            patch.object(torch.Tensor, "item", side_effect=AssertionError("forbidden .item()")),
                        ):
                            w_out, w_nxt = triton_short_conv_1tok(
                                x_c, st_buf if inplace else prev_c, w_c, b_c, out_state=st_buf
                            )
                        assert w_out.dtype == dt
                        assert float((w_out.float() - c_out.float()).abs().max().item()) <= tol
                        assert float((w_nxt - c_nxt).abs().max().item()) == 0.0

            # 4. Verify `forward_post_mlp_conv_1tok` dispatches Triton directly (`0` `_get_compiled` calls!)
            #    and full `48`-visit patched model matches unpatched control:
            ctrl_m, _, _ = build_miniature_inkling_components(seed=44, vocab_full=False, build_ll_tok=False)
            wit_m = copy.deepcopy(ctrl_m)
            patch_inkling_experts_sync_free(wit_m)
            patch_inkling_fast_norms_and_gates(wit_m)
            toks = torch.tensor([[10, 21, 32, 43, 54]], dtype=torch.long)
            with torch.no_grad():
                ctrl_logits = run_48_visit_pass(ctrl_m, toks).logits
                wit_logits = run_48_visit_pass(wit_m, toks).logits
            assert ctrl_logits is not None and wit_logits is not None
            assert float((wit_logits - ctrl_logits).abs().max().item()) < 1e-5

            import inkling_worker.attention_kernels as ak_mod
            tm = wit_m.model
            dk_ctrl = InklingCompiledDecodeKernels(tm.config, use_compile=False)
            dk_wit = InklingCompiledDecodeKernels(tm.config, use_compile=True)
            c_ctrl = create_inkling_loop_cache(tm.config)
            c_wit = create_inkling_loop_cache(tm.config)
            for step in range(3):
                m_step = torch.randn((2, 1, 64), generator=gen, dtype=torch.bfloat16)
                with patch.dict(os.environ, {"PORTIA_TRITON_FAST_KERNELS_CPU_INTERPRET": "0"}):
                    o_ctrl = dk_ctrl.forward_post_mlp_conv_1tok(tm.layers[0], m_step, c_ctrl, 0)
                with patch.object(
                    ak_mod, "_get_compiled", side_effect=AssertionError("unexpected Dynamo _get_compiled in post_mlp_conv")
                ):
                    o_wit = dk_wit.forward_post_mlp_conv_1tok(tm.layers[0], m_step, c_wit, 0)
                assert float((o_wit.float() - o_ctrl.float()).abs().max().item()) == 0.0
                assert float((c_wit.layers[0].conv_states[3] - c_ctrl.layers[0].conv_states[3]).abs().max().item()) == 0.0

            print("TRITON_FAST_NORMS_GATES_CONV_OK")
            """
        )

        env = dict(os.environ)
        env["PYTHONPATH"] = str(SCRIPTS_DIR) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        env["TRITON_INTERPRET"] = "1"
        env["PORTIA_TRITON_FAST_KERNELS_CPU_INTERPRET"] = "1"
        env["PORTIA_REQUIRE_CAUSAL_CONV1D"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", child_code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        self.assertIn("TRITON_FAST_NORMS_GATES_CONV_OK", proc.stdout)

    def test_silent_gearbox_1_3_6_kv_coupler_and_1pass_clock4_exit_latch(self) -> None:
        """[Brick 2A]: Verify `3 -> 6 -> 3` Period-3 phase-matched `DynamicCache` upshift/downshift
        (`48 -> 84 -> 48` layers with `0` retrograde amnesia across Global, `_BoundedSlidingLayer`, and
        `4`-tap `ShortConv` states), `1`-pass reflex forward with `sync_unvisited_passes=True` preserving
        multi-pass history while splicing newly-appended columns, and `CLOCK4` Pass-2 exit-polarity latch."""
        from inkling_worker.kv_snapshots import TurnBoundarySnapshotStore
        from worker_common.banks import RecurrentLoopTopology
        from worker_common.inkling_loop_pass import (
            CLOCK4_COORDS,
            PASS2_EXIT_CLOCK4_POLARITY,
            PASS2_EXIT_REFERENCE_RMS,
            _BoundedSlidingLayer,
            apply_1pass_clock4_exit_polarity,
            prepare_sync_free_inkling_cache,
            reconcile_inkling_cache_for_loop_passes,
        )
        from worker_common.inkling_loop_pass import checkpoint as ckpt_mod

        # 1. `apply_1pass_clock4_exit_polarity`: 2304-D polarity, ballast release, 1-homogeneity, put_put, & d_model <= 2230 no-op:
        g = torch.Generator(device="cpu").manual_seed(20261209)
        for small_d in (32, 64, 2230):
            v_small = torch.randn((2, 3, small_d), generator=g, dtype=torch.float32)
            self.assertIs(apply_1pass_clock4_exit_polarity(v_small), v_small)
            self.assertIs(ckpt_mod.apply_1pass_clock4_exit_polarity(v_small), v_small)

        v_2304 = torch.randn((1, 2, 2304), generator=g, dtype=torch.float32)
        nonclock_mask = torch.ones((2304,), dtype=torch.bool)
        for c_idx in CLOCK4_COORDS:
            nonclock_mask[c_idx] = False
        target_nc_rms = (
            (2304.0 * (PASS2_EXIT_REFERENCE_RMS**2) - sum(p * p for p in PASS2_EXIT_CLOCK4_POLARITY)) / 2300.0
        ) ** 0.5
        nc_cur = v_2304[..., nonclock_mask].pow(2).mean(dim=-1, keepdim=True).sqrt()
        v_2304[..., nonclock_mask] = v_2304[..., nonclock_mask] * (target_nc_rms / nc_cur)
        v_2304[..., 2027] = 178.0
        v_2304[..., 2230] = -110.0
        v_2304[..., 378] = 90.0
        v_2304[..., 924] = 45.0

        rms_before = v_2304.pow(2).mean(dim=-1).sqrt()
        v_latched = apply_1pass_clock4_exit_polarity(v_2304)
        rms_after = v_latched.pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.all(rms_after < rms_before))
        self.assertTrue(torch.allclose(rms_after, torch.full_like(rms_after, PASS2_EXIT_REFERENCE_RMS), atol=1e-3))
        for c_idx, exp_val in zip(CLOCK4_COORDS, PASS2_EXIT_CLOCK4_POLARITY):
            self.assertTrue(
                torch.allclose(v_latched[..., c_idx], torch.full_like(v_latched[..., c_idx], exp_val), atol=1e-3)
            )
        # Idempotence (`put_put`), 1-homogeneity, and BF16 dtype preservation:
        self.assertTrue(torch.allclose(apply_1pass_clock4_exit_polarity(v_latched), v_latched, atol=1e-5))
        self.assertTrue(
            torch.allclose(apply_1pass_clock4_exit_polarity(2.75 * v_2304), 2.75 * v_latched, atol=1e-4)
        )
        self.assertEqual(apply_1pass_clock4_exit_polarity(v_2304.to(torch.bfloat16)).dtype, torch.bfloat16)

        # 2. `3 -> 6` mid-episode `DynamicCache` upshift (`48 -> 84`), `6`-pass forward, and `6 -> 3` downshift (`84 -> 48`):
        model, _, _ = build_miniature_inkling_components(seed=77, vocab_full=False, build_ll_tok=False)
        tm = unwrap_inkling_text_model(model)
        cfg = tm.config  # 24 layers (6 prelude, 12 loop x 3 passes, 6 coda), sliding_window=8
        topo_1 = RecurrentLoopTopology(6, 12, 1, 6)
        topo_3 = RecurrentLoopTopology(6, 12, 3, 6)
        topo_6 = RecurrentLoopTopology(6, 12, 6, 6)

        cache = prepare_sync_free_inkling_cache(cfg, device="cpu")
        self.assertEqual(len(cache.layers), 48)
        prefix_14 = torch.randint(10, 120, (1, 14), generator=g, dtype=torch.long)  # 14 > sliding_window (8)
        with torch.no_grad():
            out_3p = run_48_visit_pass(model, prefix_14, cache=cache, use_cache=True, topology=topo_3)
        self.assertIsNotNone(out_3p.logits)
        self.assertEqual([lyr.get_seq_length() for lyr in cache.layers], [14] * 48)
        # Confirm Pass 0 (`6..17`), Pass 1 (`24..35`), and Pass 2 (`36..47`) hold distinct multi-pass KV:
        self.assertFalse(torch.equal(cache.layers[11].keys, cache.layers[29].keys))
        self.assertFalse(torch.equal(cache.layers[29].keys, cache.layers[41].keys))

        reconcile_inkling_cache_for_loop_passes(cache, cfg, 6, device="cpu")
        self.assertEqual(len(cache.layers), 84)
        self.assertEqual([lyr.get_seq_length() for lyr in cache.layers], [14] * 84)
        # Verify Period-3 phase-matched donors (`Pass 3 <- 0`, `Pass 4 <- 1`, `Pass 5 <- 2`) & zero shared storage:
        for new_p, donor_base in ((3, 6), (4, 24), (5, 36)):
            new_base = 24 + (new_p - 1) * 12
            for offset in range(12):
                donor_lyr = cache.layers[donor_base + offset]
                cloned_lyr = cache.layers[new_base + offset]
                self.assertFalse(cloned_lyr.record_past)
                if getattr(donor_lyr, "is_sliding", False):
                    self.assertIsInstance(cloned_lyr, _BoundedSlidingLayer)
                    self.assertEqual(cloned_lyr.cumulative_length, 14)
                self.assertTrue(torch.equal(cloned_lyr.keys, donor_lyr.keys))
                self.assertTrue(torch.equal(cloned_lyr.values, donor_lyr.values))
                self.assertNotEqual(cloned_lyr.keys.data_ptr(), donor_lyr.keys.data_ptr())
                self.assertNotEqual(cloned_lyr.values.data_ptr(), donor_lyr.values.data_ptr())
                for s_idx in range(4):
                    self.assertTrue(torch.equal(cloned_lyr.conv_states[s_idx], donor_lyr.conv_states[s_idx]))
                    self.assertNotEqual(
                        cloned_lyr.conv_states[s_idx].data_ptr(), donor_lyr.conv_states[s_idx].data_ptr()
                    )

        # Run a `6`-pass (`84`-visit) step via explicit `topology=topo_6`:
        visits_6p: list[int] = []
        cache_slots_6p: list[int] = []
        step_2tok = torch.tensor([[51, 62]], dtype=torch.long)
        with torch.no_grad():
            out_6p = run_48_visit_pass(
                model,
                step_2tok,
                cache=cache,
                use_cache=True,
                topology=topo_6,
                visit_observer=lambda v_i, _h, tr: (visits_6p.append(v_i), cache_slots_6p.append(tr.cache_layer_idx)),
            )
        assert out_6p.logits is not None
        self.assertTrue(torch.isfinite(out_6p.logits).all())
        self.assertEqual(visits_6p, list(range(84)))
        self.assertEqual(set(cache_slots_6p), set(range(84)))
        self.assertEqual([lyr.get_seq_length() for lyr in cache.layers], [16] * 84)

        # Downshift `6 -> 3` back to `48`-layer cruise and verify `TurnBoundarySnapshotStore` compatibility:
        with torch.no_grad():
            out_down = run_48_visit_pass(
                model, torch.tensor([[73]], dtype=torch.long), cache=cache, use_cache=True, topology=topo_3
            )
        assert out_down.logits is not None
        self.assertEqual(len(cache.layers), 48)
        self.assertEqual([lyr.get_seq_length() for lyr in cache.layers], [17] * 48)
        snap_store = TurnBoundarySnapshotStore(topology=topo_3)
        snap = snap_store.save_snapshot("after_6_to_3", cache, omit_kv=False)
        self.assertEqual(snap.seq_len, 17)

        # 3. `1`-pass reflex forward on warm `48`-layer cache: `sync_unvisited_passes` + `CLOCK4` exit latch:
        # First verify unsynced control leaves `layers[24..47]` at `17` while `layers[0..23]` advance to `18`:
        cache_unsynced = copy.deepcopy(cache)
        with torch.no_grad():
            _ = run_48_visit_pass(
                model,
                torch.tensor([[81]], dtype=torch.long),
                cache=cache_unsynced,
                use_cache=True,
                topology=topo_1,
                sync_unvisited_passes=False,
            )
        self.assertEqual(len(cache_unsynced.layers), 48)
        self.assertEqual([lyr.get_seq_length() for lyr in cache_unsynced.layers[:24]], [18] * 24)
        self.assertEqual([lyr.get_seq_length() for lyr in cache_unsynced.layers[24:]], [17] * 24)

        # Snapshot pre-step Pass-1/Pass-2 Global KV (`29=L11@1`, `41=L11@2`, `47=L17@2`), SWA ring (`24=L06@1`), and ShortConv:
        p1_l11_k_pre = cache.layers[29].keys.detach().clone()
        p2_l11_k_pre = cache.layers[41].keys.detach().clone()
        p2_l17_k_pre = cache.layers[47].keys.detach().clone()
        p1_swa_k_pre = cache.layers[24].keys.detach().clone()
        p1_conv3_pre = cache.layers[24].conv_states[3].detach().clone()

        # Patch `CLOCK4_COORDS` to `(0, 1, 2, 3)` on the `64`-D miniature model to verify live `L17 -> L18` Coda latch:
        unlatched_traces: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        latched_traces: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        cache_unlatched = copy.deepcopy(cache)

        with mock.patch.object(loop_pass_mod, "CLOCK4_COORDS", (0, 1, 2, 3)), torch.no_grad():
            out_1p_unlatched = run_48_visit_pass(
                model,
                torch.tensor([[84]], dtype=torch.long),
                cache=cache_unlatched,
                use_cache=True,
                topology=topo_1,
                apply_1pass_clock_exit_latch=False,
                sync_unvisited_passes=True,
                visit_observer=lambda v_i, h, tr: (
                    unlatched_traces.__setitem__(
                        v_i, (h.detach().clone(), tr.block_states_before.detach().clone(), tr.block_states_after.detach().clone())
                    )
                    if v_i in (17, 18)
                    else None
                ),
            )
            visits_1p: list[int] = []
            out_1p_latched = run_48_visit_pass(
                model,
                torch.tensor([[84]], dtype=torch.long),
                cache=cache,
                use_cache=True,
                topology=topo_1,
                apply_1pass_clock_exit_latch=True,
                sync_unvisited_passes=True,
                visit_observer=lambda v_i, h, tr: (
                    visits_1p.append(v_i),
                    latched_traces.__setitem__(
                        v_i, (h.detach().clone(), tr.block_states_before.detach().clone(), tr.block_states_after.detach().clone())
                    )
                    if v_i in (17, 18)
                    else None,
                ),
            )

        assert out_1p_unlatched.logits is not None and out_1p_latched.logits is not None
        self.assertEqual(visits_1p, list(range(24)))
        self.assertEqual(len(cache.layers), 48)
        self.assertEqual([lyr.get_seq_length() for lyr in cache.layers], [18] * 48)
        self.assertFalse(torch.allclose(out_1p_latched.logits, out_1p_unlatched.logits))

        # Verify historical Pass-1/Pass-2 KV preserved on `[0:17]` and trailing `[17:18]` spliced from Pass 0:
        self.assertTrue(torch.equal(cache.layers[29].keys[:, :, :17, :], p1_l11_k_pre))
        self.assertTrue(torch.equal(cache.layers[41].keys[:, :, :17, :], p2_l11_k_pre))
        self.assertTrue(torch.equal(cache.layers[47].keys[:, :, :17, :], p2_l17_k_pre))
        self.assertTrue(torch.equal(cache.layers[29].keys[:, :, 17:18, :], cache.layers[11].keys[:, :, 17:18, :]))
        self.assertTrue(torch.equal(cache.layers[41].keys[:, :, 17:18, :], cache.layers[11].keys[:, :, 17:18, :]))
        self.assertTrue(torch.equal(cache.layers[47].keys[:, :, 17:18, :], cache.layers[17].keys[:, :, 17:18, :]))
        self.assertTrue(torch.equal(cache.layers[24].keys[:, :, :-1, :], p1_swa_k_pre[:, :, 1:, :]))
        self.assertTrue(torch.equal(cache.layers[24].keys[:, :, -1:, :], cache.layers[6].keys[:, :, -1:, :]))
        self.assertTrue(torch.equal(cache.layers[24].conv_states[3][..., :-1], p1_conv3_pre[..., 1:]))
        self.assertTrue(torch.equal(cache.layers[24].conv_states[3][..., -1:], cache.layers[6].conv_states[3][..., -1:]))

        # Verify `L17` (`visit 17`) exit hidden state AND `Tower 2` (`v11`) + `Tower 3` (`v17`) entering Coda `L18` (`visit 18`)
        # carry Pass-2 exit `CLOCK4` signs `(-, +, -, -)`, while Prelude Towers `0` (`v_emb`) and `1` (`v05`) are unperturbed:
        h17_latched, _, b17_after = latched_traces[17]
        _, b18_before, b18_after = latched_traces[18]
        _, b18_before_unlatched, _ = unlatched_traces[18]
        self.assertTrue(torch.equal(b18_before[..., :2, :], b18_before_unlatched[..., :2, :]))
        for vec_checked in (h17_latched, b17_after[..., 2, :], b18_after[..., 2, :], b18_after[..., 3, :]):
            self.assertLess(float(vec_checked[0, 0, 0].item()), 0.0)
            self.assertGreater(float(vec_checked[0, 0, 1].item()), 0.0)
            self.assertLess(float(vec_checked[0, 0, 2].item()), 0.0)
            self.assertLess(float(vec_checked[0, 0, 3].item()), 0.0)

        # Resume `3`-pass cruise after `1`-pass step (plus chunked `1`-pass prefill propagation check):
        with torch.no_grad():
            out_resume_3p = run_48_visit_pass(
                model, torch.tensor([[91, 92]], dtype=torch.long), cache=cache, use_cache=True, topology=topo_3
            )
            chunk_cache = prepare_sync_free_inkling_cache(cfg, device="cpu")
            out_chunk_1p = run_48_visit_pass(
                model,
                torch.randint(10, 100, (1, 9), generator=g, dtype=torch.long),
                cache=chunk_cache,
                use_cache=True,
                topology=topo_1,
                prefill_chunk_size=4,
                apply_1pass_clock_exit_latch=True,
                sync_unvisited_passes=True,
            )
        assert out_resume_3p.logits is not None and out_chunk_1p.logits is not None
        self.assertTrue(torch.isfinite(out_resume_3p.logits).all())
        self.assertEqual([lyr.get_seq_length() for lyr in cache.layers], [20] * 48)
        self.assertEqual([lyr.get_seq_length() for lyr in chunk_cache.layers], [9] * 48)

    def test_multilayer_swa_antitilts_and_connate_router_nudges_preserve_stock_experts(self) -> None:
        from inkling_worker.sidecar_banks.brakes import bind_brakes

        model, _, _ = build_miniature_inkling_components(build_ll_tok=False)
        d = int(model.config.hidden_size)
        stock_state = {
            k: v.detach().clone()
            for k, v in list(model.named_parameters()) + list(model.named_buffers())
        }
        toks = torch.tensor([[12, 23, 34, 45, 56, 67]], dtype=torch.long)
        with torch.no_grad():
            stock_logits = run_48_visit_pass(model, toks).logits
        assert stock_logits is not None

        # 1. Legacy single-layer `antitilt` keeps strict L23 & {1, 3, 9, 12, 13} check:
        attn23 = model.model.layers[23].self_attn
        legacy_heads = [h for h in (1, 3, 9, 12, 13) if h < attn23.num_heads]
        legacy_spec = {
            "alcoves": [],
            "antitilt": {
                "layer_index": 23,
                "sink_proj_rows": {str(h): [0.05] * d for h in legacy_heads},
                "o_gate_proj_rows": {
                    str(h * attn23.head_dim + k): [-0.04] * d
                    for h in legacy_heads
                    for k in range(attn23.head_dim)
                },
            },
        }
        legacy_braked = bind_brakes(model, legacy_spec)
        with torch.no_grad():
            legacy_logits = run_48_visit_pass(legacy_braked, toks).logits
        assert legacy_logits is not None
        self.assertGreater(float((legacy_logits - stock_logits).abs().max().item()), 1e-6)
        with self.assertRaisesRegex(ValueError, "antitilt requires L23"):
            bind_brakes(model, {"alcoves": [], "antitilt": {**legacy_spec["antitilt"], "layer_index": 17}})

        # 2. Multi-layer `antitilts` across all four SWA block-exit layers {5, 11, 17, 23} with arbitrary head subsets:
        tilts = []
        for l_idx, chosen_heads in ((5, (0,)), (11, (1, 2)), (17, (3,)), (23, (0, 3))):
            attn_l = model.model.layers[l_idx].self_attn
            tilts.append(
                {
                    "layer_index": l_idx,
                    "sink_proj_rows": {str(h): [0.07 * (h + 1)] * d for h in chosen_heads},
                    "o_gate_proj_rows": {
                        str(h * attn_l.head_dim + k): [-0.06] * d
                        for h in chosen_heads
                        for k in range(attn_l.head_dim)
                    },
                }
            )
        multi_braked = bind_brakes(model, {"antitilts": tilts})
        with torch.no_grad():
            multi_logits = run_48_visit_pass(multi_braked, toks).logits
        assert multi_logits is not None
        self.assertGreater(float((multi_logits - stock_logits).abs().max().item()), 1e-5)

        for bad_spec in (
            {"antitilts": [{**tilts[0], "layer_index": 4}]},
            {"antitilts": [{**tilts[0], "layer_index": 18}]},
            {"antitilts": [{"layer_index": 5, "sink_proj_rows": {}, "o_gate_proj_rows": {}}]},
            {"antitilts": [{"layer_index": 5, "sink_proj_rows": {"0": [0.0] * d}, "o_gate_proj_rows": {}}]},
            {"antitilts": [tilts[0], tilts[0]]},
            {"antitilt": legacy_spec["antitilt"], "antitilts": [tilts[-1]]},
        ):
            with self.assertRaises(ValueError):
                bind_brakes(model, bad_spec)

        # 3. `router_nudges` un-starves dormant native expert on cloned `e_score_correction_bias`
        #    while keeping `mlp.experts` 100% untouched (no `_FurnishedExperts` replacement!):
        with torch.no_grad():
            model.model.layers[17].mlp.gate.e_score_correction_bias[6] = -1.25
            stock_state["model.layers.17.mlp.gate.e_score_correction_bias"] = (
                model.model.layers[17].mlp.gate.e_score_correction_bias.detach().clone()
            )
            base_after_starve = run_48_visit_pass(model, toks).logits
        assert base_after_starve is not None

        nudged_braked = bind_brakes(
            model,
            {
                "antitilts": [tilts[2]],  # L17 antitilt + L17 router_nudges compose on same layer!
                "router_nudges": [
                    {"layer_index": 17, "expert_index": 6, "bias_delta": 1.75},
                    {"layer_index": 17, "expert_index": 2, "bias_delta": -0.5},
                    {"layer_index": 0, "expert_index": 1, "bias_delta": 0.25},
                ],
            },
        )
        nudged_l17 = nudged_braked.text_model.layers[17]
        self.assertIs(nudged_l17.mlp.experts, model.model.layers[17].mlp.experts)
        self.assertIn("e_score_correction_bias", nudged_l17.mlp.gate._buffers)
        self.assertNotIn("e_score_correction_bias", nudged_l17.mlp.gate._parameters)
        self.assertAlmostEqual(
            float(nudged_l17.mlp.gate.e_score_correction_bias[6].item()),
            -1.25 + 1.75,
            places=6,
        )
        self.assertIsNot(nudged_l17.self_attn.sink_proj, model.model.layers[17].self_attn.sink_proj)

        only_nudge_braked = bind_brakes(
            model, {"router_nudges": [{"layer_index": 17, "expert_index": 6, "bias_delta": 1.75}]}
        )
        with torch.no_grad():
            nudged_logits = run_48_visit_pass(only_nudge_braked, toks).logits
        assert nudged_logits is not None
        self.assertGreater(float((nudged_logits - base_after_starve).abs().max().item()), 1e-6)

        for bad_nudge in (
            {"layer_index": 24, "expert_index": 0, "bias_delta": 0.1},
            {"layer_index": -1, "expert_index": 0, "bias_delta": 0.1},
            {"layer_index": 0, "expert_index": 99, "bias_delta": 0.1},
            {"layer_index": 0, "expert_index": 0, "bias_delta": 2.01},
            {"layer_index": 0, "expert_index": 0, "bias_delta": -2.5},
            {"layer_index": 0, "expert_index": 0, "bias_delta": float("nan")},
            {"layer_index": 0, "expert_index": 0, "bias_delta": True},
        ):
            with self.assertRaises(ValueError):
                bind_brakes(model, {"router_nudges": [bad_nudge]})
        with self.assertRaises(ValueError):
            bind_brakes(
                model,
                {
                    "router_nudges": [
                        {"layer_index": 0, "expert_index": 1, "bias_delta": 0.2},
                        {"layer_index": 0, "expert_index": 1, "bias_delta": 0.2},
                    ]
                },
            )

        # Zero drift on stock model parameters and buffers:
        for k, v in list(model.named_parameters()) + list(model.named_buffers()):
            self.assertTrue(torch.equal(v, stock_state[k]), f"stock drift in {k}")

        # Verify `VisitStepSidecarBank.from_cartridge_manifest` accepts `router_nudges`-only manifests:
        sb_nudge = VisitStepSidecarBank.from_cartridge_manifest(
            {
                "schema_version": "portia-cartridge-manifest-v1",
                "header": {"model_family": "thinkingmachines/Inkling-2-Mini", "hidden_dim": d},
                "widened_slots": 0,
                "vocab_patches": [],
                "banks": {},
                "permanent_static": {},
                "inkling_brakes": {"router_nudges": [{"layer_index": 17, "expert_index": 6, "bias_delta": 0.06}]},
            },
            d_model=d,
            base_m=int(model.config.intermediate_size),
        )
        self.assertIsNotNone(sb_nudge._brakes)

    def test_decoupled_valves_router_repoints_deep_vault_alcoves_and_phase_brakes(self) -> None:
        from inkling_worker.batching.step_batcher import BatchStepCursor, _SiblingTurn
        from inkling_worker.sidecar_banks.brakes import _FurnishedExperts, bind_brakes

        model, hf_tok, ll_tok = build_miniature_inkling_components(build_ll_tok=True)
        d = int(model.config.hidden_size)
        base_m = int(model.config.intermediate_size)
        num_exp = int(model.model.layers[20].mlp.gate.weight.shape[0])

        with torch.no_grad():
            model.model.layers[20].mlp.gate.e_score_correction_bias[1] = -0.25  # exact boundary <= -0.25 (admitted)
            model.model.layers[21].mlp.gate.e_score_correction_bias[2] = -0.60  # deep vault <= -0.25 (admitted)
            model.model.layers[22].mlp.gate.e_score_correction_bias[3] = -0.45  # deep vault <= -0.25 (admitted)
            model.model.layers[20].mlp.gate.e_score_correction_bias[4] = -0.24  # > -0.25 live expert (rejected!)
            model.model.layers[19].mlp.gate.e_score_correction_bias[1] = -0.80  # L19 outside L20..22 (rejected!)
            model.model.layers[23].mlp.gate.e_score_correction_bias[1] = -0.80  # L23 outside L20..22 (rejected!)

        stock_state = {
            k: v.detach().clone()
            for k, v in list(model.named_parameters()) + list(model.named_buffers())
        }
        toks = torch.tensor([[14, 25, 36, 47, 58]], dtype=torch.long)
        with torch.no_grad():
            stock_logits = run_48_visit_pass(model, toks).logits
        assert stock_logits is not None

        # 1a. Decoupled Dual Attention Valves (`SinkOnly` on L02/L05/L07/L11, `OutputGateOnly` on L17/L23):
        attn2 = model.model.layers[2].self_attn
        attn5 = model.model.layers[5].self_attn
        attn7 = model.model.layers[7].self_attn
        attn23 = model.model.layers[23].self_attn
        sink_only_braked = bind_brakes(
            model,
            {
                "antitilts": [
                    {
                        "layer_index": 2,
                        "valve_mode": "sink_only",
                        "sink_proj_rows": {"0": [0.21] * d},
                    },
                    {
                        "layer_index": 5,
                        "valve_mode": "sink_only",
                        "sink_proj_rows": {"0": [0.18] * d, "2": [-0.14] * d},
                    },
                    {
                        "layer_index": 7,
                        "sink_proj_rows": {"1": [-0.17] * d},
                    },
                    {
                        "layer_index": 11,
                        "sink_proj_rows": {"1": [0.15] * d},
                        "o_gate_proj_rows": None,
                    },
                ]
            },
        )
        self.assertIsNot(sink_only_braked.text_model.layers[2].self_attn.sink_proj, attn2.sink_proj)
        self.assertIs(sink_only_braked.text_model.layers[2].self_attn.o_proj, attn2.o_proj)
        self.assertIs(sink_only_braked.text_model.layers[2].self_attn.o_proj.gate_proj, attn2.o_proj.gate_proj)
        self.assertIsNot(sink_only_braked.text_model.layers[7].self_attn.sink_proj, attn7.sink_proj)
        self.assertIs(sink_only_braked.text_model.layers[7].self_attn.o_proj.gate_proj, attn7.o_proj.gate_proj)
        self.assertIsNot(sink_only_braked.text_model.layers[5].self_attn.sink_proj, attn5.sink_proj)
        self.assertIs(sink_only_braked.text_model.layers[5].self_attn.o_proj, attn5.o_proj)
        self.assertIs(sink_only_braked.text_model.layers[5].self_attn.o_proj.gate_proj, attn5.o_proj.gate_proj)
        with torch.no_grad():
            sink_only_logits = run_48_visit_pass(sink_only_braked, toks).logits
            l2_only_logits = run_48_visit_pass(
                bind_brakes(
                    model,
                    {"antitilts": [{"layer_index": 2, "valve_mode": "sink_only", "sink_proj_rows": {"0": [0.21] * d}}]},
                ),
                toks,
            ).logits
        assert sink_only_logits is not None and l2_only_logits is not None
        self.assertGreater(float((sink_only_logits - stock_logits).abs().max().item()), 1e-6)
        self.assertGreater(float((l2_only_logits - stock_logits).abs().max().item()), 1e-6)

        gate_only_rows_23 = {
            str(h * attn23.head_dim + k): [-0.16] * d
            for h in (1, 3)
            if h < attn23.num_heads
            for k in range(attn23.head_dim)
        }
        gate_only_braked = bind_brakes(
            model,
            {
                "antitilts": [
                    {
                        "layer_index": 23,
                        "valve_mode": "output_gate_only",
                        "o_gate_proj_rows": gate_only_rows_23,
                    },
                    {
                        "layer_index": 17,
                        "sink_proj_rows": None,
                        "o_gate_proj_rows": {
                            str(0 * attn23.head_dim + k): [-0.11] * d for k in range(attn23.head_dim)
                        },
                    },
                ]
            },
        )
        self.assertIs(gate_only_braked.text_model.layers[23].self_attn.sink_proj, attn23.sink_proj)
        self.assertIsNot(gate_only_braked.text_model.layers[23].self_attn.o_proj.gate_proj, attn23.o_proj.gate_proj)
        with torch.no_grad():
            gate_only_logits = run_48_visit_pass(gate_only_braked, toks).logits
        assert gate_only_logits is not None
        self.assertGreater(float((gate_only_logits - stock_logits).abs().max().item()), 1e-6)

        # 1b. Geodesic SO(d) `geodesic_heads` (`sink_only` on L02, `output_gate_only` on L23, unit sphere & norm-preserving):
        tangent_vec = [math.sin(0.37 * (i + 1)) for i in range(d)]
        geo_braked = bind_brakes(
            model,
            {
                "antitilts": [
                    {
                        "layer_index": 2,
                        "valve_mode": "sink_only",
                        "geodesic_heads": [
                            {
                                "head": 0,
                                "tangent_dir": tangent_vec,
                                "sink_angle_deg": 2.4,
                                "enforce_unit_sphere": True,
                            },
                            {
                                "head": 1,
                                "tangent_dir": tangent_vec,
                                "sink_angle_deg": 2.1,
                                "enforce_unit_sphere": False,
                            },
                        ],
                    },
                    {
                        "layer_index": 23,
                        "valve_mode": "output_gate_only",
                        "geodesic_heads": [
                            {
                                "head": 1,
                                "tangent_dir": tangent_vec,
                                "o_gate_angle_deg": 2.7,
                                "enforce_unit_sphere": True,
                            }
                        ],
                    },
                ]
            },
        )
        geo_l2_attn = geo_braked.text_model.layers[2].self_attn
        geo_l23_attn = geo_braked.text_model.layers[23].self_attn
        self.assertIs(geo_l2_attn.o_proj.gate_proj, attn2.o_proj.gate_proj)
        self.assertIs(geo_l23_attn.sink_proj, attn23.sink_proj)
        l2_h0_norm = float(torch.linalg.vector_norm(geo_l2_attn.sink_proj.weight[0].double()).item())
        self.assertAlmostEqual(l2_h0_norm, 1.0, places=6)
        orig_h1_norm = float(torch.linalg.vector_norm(attn2.sink_proj.weight[1].double()).item())
        l2_h1_norm = float(torch.linalg.vector_norm(geo_l2_attn.sink_proj.weight[1].double()).item())
        self.assertAlmostEqual(l2_h1_norm, orig_h1_norm, places=5)
        t_unit = torch.tensor(tangent_vec, dtype=torch.float64)
        t_unit = t_unit / torch.linalg.vector_norm(t_unit)
        # Verify +tangent_dir alignment increased on L02 sink_proj[0] and -tangent_dir alignment increased on L23 gate_proj:
        orig_s0_hat = attn2.sink_proj.weight[0].double() / torch.linalg.vector_norm(attn2.sink_proj.weight[0].double())
        new_s0_hat = geo_l2_attn.sink_proj.weight[0].double()
        self.assertGreater(float(torch.dot(new_s0_hat, t_unit).item()), float(torch.dot(orig_s0_hat, t_unit).item()))
        lo_23, hi_23 = 1 * attn23.head_dim, 2 * attn23.head_dim
        gate_norms_23 = torch.linalg.vector_norm(geo_l23_attn.o_proj.gate_proj.weight[lo_23:hi_23].double(), dim=-1)
        self.assertTrue(torch.allclose(gate_norms_23, torch.ones_like(gate_norms_23), atol=1e-6))
        orig_g0_hat = attn23.o_proj.gate_proj.weight[lo_23].double() / torch.linalg.vector_norm(
            attn23.o_proj.gate_proj.weight[lo_23].double()
        )
        self.assertLess(
            float(torch.dot(geo_l23_attn.o_proj.gate_proj.weight[lo_23].double(), t_unit).item()),
            float(torch.dot(orig_g0_hat, t_unit).item()),
        )
        with torch.no_grad():
            geo_logits = run_48_visit_pass(geo_braked, toks).logits
        assert geo_logits is not None
        self.assertGreater(float((geo_logits - stock_logits).abs().max().item()), 1e-6)

        for bad_valve in (
            {"layer_index": 5},
            {"layer_index": 5, "sink_proj_rows": None, "o_gate_proj_rows": None},
            {"layer_index": 5, "sink_proj_rows": {}, "o_gate_proj_rows": None},
            {"layer_index": 5, "sink_proj_rows": None, "o_gate_proj_rows": {}},
            {"layer_index": 5, "valve_mode": "unknown_mode", "sink_proj_rows": {"0": [0.1] * d}},
            {"layer_index": 5, "valve_mode": "output_gate_only", "sink_proj_rows": {"0": [0.1] * d}},
            {"layer_index": 5, "valve_mode": "coupled_both", "sink_proj_rows": {"0": [0.1] * d}},
            {
                "layer_index": 23,
                "valve_mode": "sink_only",
                "sink_proj_rows": {"1": [0.1] * d},
                "o_gate_proj_rows": gate_only_rows_23,
            },
            {
                "layer_index": 23,
                "valve_mode": "output_gate_only",
                "o_gate_proj_rows": {"0": [-0.1] * d},  # incomplete head_dim block
            },
            {"layer_index": 2, "geodesic_heads": []},
            {
                "layer_index": 2,
                "geodesic_heads": [{"head": 0, "tangent_dir": [0.0] * d, "sink_angle_deg": 2.0}],
            },
            {
                "layer_index": 2,
                "geodesic_heads": [{"head": 0, "tangent_dir": tangent_vec, "sink_angle_deg": 2.0, "o_gate_angle_deg": 2.0}],
            },
            {
                "layer_index": 2,
                "valve_mode": "output_gate_only",
                "geodesic_heads": [{"head": 0, "tangent_dir": tangent_vec, "sink_angle_deg": 2.0}],
            },
        ):
            with self.assertRaises(ValueError):
                bind_brakes(model, {"antitilts": [bad_valve]})

        # 2. Full-Precision Jump-Table `router_repoints` (`L00..L23`, `0` `_FurnishedExperts` wrapper):
        repoint_braked = bind_brakes(
            model,
            {
                "router_repoints": [
                    {"layer_index": 0, "expert_index": 1, "router_row": [0.22] * d},
                    {
                        "layer_index": 23,
                        "expert_index": min(5, num_exp - 1),
                        "router_row": [-0.19] * d,
                        "router_bias": -4.5,
                    },
                ]
            },
        )
        self.assertIs(repoint_braked.text_model.layers[0].mlp.experts, model.model.layers[0].mlp.experts)
        self.assertIs(repoint_braked.text_model.layers[23].mlp.experts, model.model.layers[23].mlp.experts)
        self.assertNotIsInstance(repoint_braked.text_model.layers[0].mlp.experts, _FurnishedExperts)
        self.assertIs(
            repoint_braked.text_model.layers[0].mlp.gate.e_score_correction_bias,
            model.model.layers[0].mlp.gate.e_score_correction_bias,
        )
        self.assertAlmostEqual(
            float(repoint_braked.text_model.layers[23].mlp.gate.e_score_correction_bias[min(5, num_exp - 1)].item()),
            -4.5,
            places=5,
        )
        with torch.no_grad():
            repoint_logits = run_48_visit_pass(repoint_braked, toks).logits
        assert repoint_logits is not None
        self.assertGreater(float((repoint_logits - stock_logits).abs().max().item()), 1e-6)

        for bad_repoint_spec in (
            {"router_repoints": [{"layer_index": 24, "expert_index": 0, "router_row": [0.1] * d}]},
            {"router_repoints": [{"layer_index": -1, "expert_index": 0, "router_row": [0.1] * d}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": num_exp, "router_row": [0.1] * d}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": 0, "router_row": [0.1] * (d - 1)}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": 0, "router_row": [float("nan")] * d}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": 0, "router_row": [True] * d}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": 0, "router_row": [0.1] * d, "router_bias": True}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": 0, "router_row": [0.1] * d, "router_bias": 10.1}]},
            {"router_repoints": [{"layer_index": 0, "expert_index": 0, "router_row": [0.1] * d, "router_bias": float("inf")}]},
            {
                "router_repoints": [
                    {"layer_index": 3, "expert_index": 1, "router_row": [0.1] * d},
                    {"layer_index": 3, "expert_index": 1, "router_row": [0.2] * d},
                ]
            },
            {
                "router_nudges": [{"layer_index": 3, "expert_index": 1, "bias_delta": 0.2}],
                "router_repoints": [{"layer_index": 3, "expert_index": 1, "router_row": [0.1] * d}],
            },
        ):
            with self.assertRaises(ValueError):
                bind_brakes(model, bad_repoint_spec)

        # 3. Certified Deep-Vault `MXFP8` Alcoves (`L20..22`, stock `bias <= -0.25`) vs Rejected Live/L19/L23:
        alc_payload = {"SingleSlot": {"w_gate": [0.12] * d, "w_up": [0.15] * d, "w_down": [0.05] * d}}
        vault_braked = bind_brakes(
            model,
            {
                "alcoves": [
                    {"layer_index": 18, "expert_index": 4, "router_row": [0.2] * d, "router_bias": -0.1, "payload": alc_payload},
                    {"layer_index": 20, "expert_index": 1, "router_row": [0.2] * d, "router_bias": -0.05, "payload": alc_payload},
                    {"layer_index": 21, "expert_index": 2, "router_row": [0.2] * d, "router_bias": 0.0, "payload": alc_payload},
                    {"layer_index": 22, "expert_index": 3, "router_row": [0.2] * d, "router_bias": 0.05, "payload": alc_payload},
                ]
            },
        )
        for l_v in (18, 20, 21, 22):
            self.assertIsInstance(vault_braked.text_model.layers[l_v].mlp.experts, _FurnishedExperts)
        with torch.no_grad():
            vault_logits = run_48_visit_pass(vault_braked, toks).logits
        assert vault_logits is not None
        self.assertGreater(float((vault_logits - stock_logits).abs().max().item()), 1e-6)

        for bad_alcove_habitat in ((20, 4), (19, 1), (23, 1)):
            with self.assertRaisesRegex(ValueError, "unsupported quiet alcove"):
                bind_brakes(
                    model,
                    {
                        "alcoves": [
                            {
                                "layer_index": bad_alcove_habitat[0],
                                "expert_index": bad_alcove_habitat[1],
                                "router_row": [0.2] * d,
                                "router_bias": 0.0,
                                "payload": alc_payload,
                            }
                        ]
                    },
                )
        with self.assertRaises(ValueError):
            bind_brakes(
                model,
                {
                    "alcoves": [
                        {"layer_index": 20, "expert_index": 1, "router_row": [0.2] * d, "router_bias": 0.0, "payload": alc_payload}
                    ],
                    "router_repoints": [{"layer_index": 20, "expert_index": 1, "router_row": [0.1] * d}],
                },
            )

        # 4. Zero-Copy Per-Phase Brake Views (`phase_brakes`) across bank, decode, batch_loop, and radix:
        with self.assertRaisesRegex(ValueError, "Base"):
            VisitStepSidecarBank.from_cartridge_manifest(
                {
                    "model_id": "thinkingmachines/Inkling-2-Mini",
                    "base_intermediate_size": base_m,
                    "widened_slots": 0,
                    "inkling_brakes": {
                        "phase_brakes": {
                            "Base": {"router_nudges": [{"layer_index": 0, "expert_index": 0, "bias_delta": 0.1}]}
                        }
                    },
                },
                d_model=d,
                base_m=base_m,
            )

        phase_cartridge = {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "base_intermediate_size": base_m,
            "widened_slots": 0,
            "inkling_brakes": {
                "router_nudges": [{"layer_index": 12, "expert_index": 0, "bias_delta": 0.85}],
                "phase_brakes": {
                    "Prefill:ToolObsError": {
                        "antitilts": [
                            {
                                "layer_index": 2,
                                "valve_mode": "sink_only",
                                "geodesic_heads": [
                                    {"head": 0, "tangent_dir": tangent_vec, "sink_angle_deg": 2.5}
                                ],
                            }
                        ]
                    },
                    "OrientTrunk": {
                        "router_repoints": [
                            {"layer_index": 17, "expert_index": 2, "router_row": [0.31] * d, "router_bias": 0.75}
                        ]
                    },
                    "ExoPayload:edit": {
                        "antitilts": [
                            {
                                "layer_index": 23,
                                "valve_mode": "output_gate_only",
                                "geodesic_heads": [
                                    {"head": 1, "tangent_dir": tangent_vec, "o_gate_angle_deg": 2.6}
                                ],
                            }
                        ]
                    },
                    "ModePayload:Write": {
                        "alcoves": [
                            {
                                "layer_index": 20,
                                "expert_index": 1,
                                "router_row": [0.28] * d,
                                "router_bias": 0.25,
                                "payload": alc_payload,
                            }
                        ]
                    },
                },
            },
        }

        eng = LiveInkling2LoopEngine.from_model_and_tokenizer(
            model, hf_tok, ll_tokenizer=ll_tok, cartridge_bundle=phase_cartridge, use_compile=False
        )
        try:
            sb = eng.sidecar_bank
            for b_expect in ("Prefill:ToolObsError", "OrientTrunk", "ExoPayload:edit", "ModePayload:Write"):
                self.assertEqual(sb.resolve_bank_key(b_expect), b_expect)
                self.assertIn(b_expect, sb.available_banks)
            self.assertEqual(sb.resolve_bank_key("Prefill:User"), "Base")
            self.assertTrue(sb.banks_have_identical_weights("Base", "Prefill:User"))

            # v1 phase_brakes backward-compat: spec_tester/reviewer fall back to mounted ExoRole:implementer
            v1_role_pb = copy.deepcopy(phase_cartridge)
            v1_role_pb["inkling_brakes"]["phase_brakes"]["ExoRole:implementer"] = {
                "router_nudges": [{"layer_index": 11, "expert_index": 1, "bias_delta": 0.024}]
            }
            sb_v1_unbound = VisitStepSidecarBank.from_cartridge_manifest(
                v1_role_pb, d_model=d, base_m=32
            )
            for rk in ("ExoRole:implementer", "ExoRole:spec_tester", "ExoRole:reviewer"):
                self.assertEqual(sb_v1_unbound.resolve_bank_key(rk), "ExoRole:implementer")
            self.assertEqual(sb_v1_unbound.resolve_bank_key("ExoRole:coordinator"), "Base")
            sb_v1_unbound.bind_model(model)
            try:
                for rk in ("ExoRole:implementer", "ExoRole:spec_tester", "ExoRole:reviewer"):
                    self.assertEqual(sb_v1_unbound.resolve_bank_key(rk), "ExoRole:implementer")
                self.assertTrue(
                    sb_v1_unbound.banks_have_identical_weights("ExoRole:implementer", "ExoRole:spec_tester")
                )
            finally:
                sb_v1_unbound.unbind_model()

            phase_keys = ("Base", "Prefill:ToolObsError", "OrientTrunk", "ExoPayload:edit", "ModePayload:Write")
            eff_models = [sb.effective_model(model, bank=bk) for bk in phase_keys]
            self.assertIs(sb.effective_model(model), eff_models[0])
            self.assertEqual(len({id(m) for m in eff_models}), len(phase_keys))
            for i, bk_a in enumerate(phase_keys):
                for j, bk_b in enumerate(phase_keys):
                    self.assertEqual(sb.banks_have_identical_weights(bk_a, bk_b), i == j)

            base_b0 = float(stock_state["model.layers.12.mlp.gate.e_score_correction_bias"][0].item())
            for eff_m in eff_models:
                self.assertAlmostEqual(
                    float(eff_m.text_model.layers[12].mlp.gate.e_score_correction_bias[0].item()),
                    base_b0 + 0.85,
                    places=5,
                )

            prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 31, 32, 33, TOK_END_MESSAGE]
            prompt_t = torch.tensor([prompt_ids], dtype=torch.long)
            prefill_logits_by_phase: dict[str, torch.Tensor] = {}
            consume_logits_by_phase: dict[str, torch.Tensor] = {}
            for bk in phase_keys:
                s_ref = f"ref_{bk}"
                s_bat = f"bat_{bk}"
                eng.prefill(bk, token_batches=[prompt_ids], slot_id=s_ref, reset_kv=True)
                with torch.no_grad():
                    direct_pf = run_48_visit_pass(sb.effective_model(model, bank=bk), prompt_t).logits
                assert direct_pf is not None
                pf_l = eng._kv_slots[s_ref].last_logits
                assert pf_l is not None
                self.assertLess(float((pf_l - direct_pf[0, -1].float()).abs().max().item()), 1e-5)
                prefill_logits_by_phase[bk] = pf_l.clone()

                eng.prefill("Base", token_batches=[prompt_ids], slot_id=s_bat, reset_kv=True)
                eng.prefill("Base", token_batches=[prompt_ids], slot_id=s_ref, reset_kv=True)
                eng.consume_token(bk, 61, slot_id=s_ref)
                c_l = eng._kv_slots[s_ref].last_logits
                assert c_l is not None
                consume_logits_by_phase[bk] = c_l.clone()

            for bk_other in ("Prefill:ToolObsError", "OrientTrunk", "ExoPayload:edit", "ModePayload:Write"):
                self.assertGreater(
                    float((prefill_logits_by_phase[bk_other] - prefill_logits_by_phase["Base"]).abs().max().item()),
                    1e-6,
                )
                self.assertGreater(
                    float((consume_logits_by_phase[bk_other] - consume_logits_by_phase["Base"]).abs().max().item()),
                    1e-6,
                )

            bat_results = eng.step_batcher.step_decode_batch(
                [
                    BatchStepCursor(slot=eng._kv_slots[f"bat_{bk}"], token_id=61, resolved_bank=bk)
                    for bk in phase_keys
                ]
            )
            for idx_b, bk in enumerate(phase_keys):
                self.assertLess(
                    float((bat_results[idx_b].logits_1d - consume_logits_by_phase[bk]).abs().max().item()),
                    1e-5,
                )

            eng.prefill("Base", token_batches=[prompt_ids], slot_id="radix_base", reset_kv=True)
            turn = _SiblingTurn()
            turn.batcher = eng.step_batcher
            turn.req = {
                "k_siblings": 2,
                "stem_tokens": 4,
                "effort": 0.5,
                "base_turn": {
                    "kv_slot": "radix_base",
                    "effort": 0.5,
                    "allow_unpatched_exo_isa": True,
                    "branches": [
                        {"channel": "edit", "payload_bank": "ExoPayload:edit"},
                        {"channel": "read", "payload_bank": "ExoPayload:read"},
                    ],
                },
            }
            turn.default_kv_slot = "radix_base"
            turn.prepare()
            turn.open_radix()
            turn._step_radix_1tok([0, 1], [61, 61], ["OrientTrunk", "ExoPayload:edit"])
            self.assertLess(
                float((turn.cur_logits[0] - consume_logits_by_phase["OrientTrunk"]).abs().max().item()),
                1e-5,
            )
            self.assertLess(
                float((turn.cur_logits[1] - consume_logits_by_phase["ExoPayload:edit"]).abs().max().item()),
                1e-5,
            )
        finally:
            eng.close()

        for k, v in list(model.named_parameters()) + list(model.named_buffers()):
            self.assertTrue(torch.equal(v, stock_state[k]), f"stock drift in {k}")


if __name__ == "__main__":
    unittest.main()
