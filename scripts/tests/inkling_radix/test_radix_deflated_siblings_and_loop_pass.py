#!/usr/bin/env python3
"""CPU + CUDA parity, orthogonality, and `sync_debug_mode("error")` zero-stall tests for:
- `worker_common.inkling_loop_pass` (`unwrap_inkling_text_backbone`, `patch_inkling_experts_sync_free`, `run_48_visit_pass`)
- `inkling_worker.batching.gpu_deflator` (`GpuVisit41DeflationStepper`, `append_cgs2_orthonormal_column`, `save_deflation_basis_safetensors`)
- `inkling_worker.batching.radix_siblings` (`SharedPrefixRadixBranchCache`, `run_deflated_siblings_two_stage`)
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch

torch.set_num_threads(2)
from transformers.models.inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopTextConfig,
)

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.batching.gpu_deflator import (  # noqa: E402
    GpuVisit41DeflationStepper,
    append_cgs2_orthonormal_column,
    save_deflation_basis_safetensors,
)
from inkling_worker.batching.radix_siblings import (  # noqa: E402
    SharedPrefixRadixBranchCache,
    run_deflated_siblings_two_stage,
    sample_sibling_token,
)
from inkling_worker.deflation import (  # noqa: E402
    clear_deflation_safetensors_cache,
    load_deflation_safetensors_cached,
    whiten_visit41_vector,
)
from worker_common.banks import INKLING_2_MINI_GLOBAL_VISITS, visit_to_cache_idx  # noqa: E402
from worker_common.inkling_loop_pass import (  # noqa: E402
    VISIT_41_COMMITMENT_IDX,
    inkling_experts_bmm_forward,
    inkling_experts_grouped_mm_forward,
    patch_inkling_experts_sync_free,
    prepare_sync_free_inkling_cache,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)


def _build_mini_inkling_causal_lm(
    *,
    seed: int = 2026,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Inkling2LoopForCausalLM:
    """Build deterministic 24-layer / 48-visit mini `Inkling2LoopForCausalLM` with `sliding_window=16`."""
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=512,
        unpadded_vocab_size=500,
        hidden_size=64,
        num_hidden_layers=24,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=8,
        swa_num_attention_heads=8,
        swa_num_key_value_heads=2,
        swa_head_dim=8,
        sliding_window_size=16,
        d_rel=8,
        rel_extent=16,
        moe_intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        loop_num_passes=3,
        loop_gate_rank=16,
        n_layers_per_attn_res_block=6,
        eos_token_id=490,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "static_weight" in name or name.endswith(".query"):
                torch.nn.init.normal_(param, mean=0.0, std=0.04)

    model = model.to(device=device, dtype=dtype).eval()
    if dtype != torch.float32:
        strict_fp32 = tuple(getattr(model, "_keep_in_fp32_modules_strict", ()))
        for name, param in model.named_parameters():
            if any(key in name for key in strict_fp32):
                param.data = param.data.float()
        for name, buf in model.named_buffers():
            if buf.is_floating_point() and any(key in name for key in strict_fp32):
                buf.data = buf.data.float()
    return model


def _test_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


class _MockVlmWrapper(torch.nn.Module):
    """Lightweight VLM-layout wrapper (`model.language_model`, `model.lm_head`, `model.config.text_config`)."""

    def __init__(self, causal_lm: Inkling2LoopForCausalLM) -> None:
        super().__init__()
        self.language_model = causal_lm.model
        self.lm_head = causal_lm.lm_head
        self.logit_softcap = causal_lm.logit_softcap

        class _VlmCfg:
            def __init__(self, text_config: Inkling2LoopTextConfig) -> None:
                self.text_config = text_config

        self.config = _VlmCfg(causal_lm.config)


class TestRadixDeflatedSiblingsAndLoopPass(unittest.TestCase):
    def test_run_48_visit_pass_matches_hf_forward_prefill_and_decode(self) -> None:
        for dev in _test_devices():
            with self.subTest(device=dev):
                model = _build_mini_inkling_causal_lm(seed=31, device=dev, dtype=torch.float32)

                # Verify unwrap_inkling_text_backbone on CausalLM, TextModel, and VLM wrapper:
                tm_a, head_a, cfg_a = unwrap_inkling_text_backbone(model)
                self.assertIs(tm_a, model.model)
                self.assertIs(head_a, model.lm_head)
                self.assertIs(cfg_a, model.config)

                vlm_wrap = _MockVlmWrapper(model)
                tm_b, head_b, cfg_b = unwrap_inkling_text_backbone(vlm_wrap)
                self.assertIs(tm_b, model.model)
                self.assertIs(head_b, model.lm_head)
                self.assertIs(cfg_b, model.config)

                tm_c, head_c, cfg_c = unwrap_inkling_text_backbone(model.model)
                self.assertIs(tm_c, model.model)
                self.assertIsNone(head_c)
                self.assertIs(cfg_c, model.config)

                gen = torch.Generator(device="cpu").manual_seed(101)
                prompt_ids = torch.randint(4, 420, (1, 36), generator=gen).to(device=dev, dtype=torch.long)
                decode_steps = torch.randint(4, 420, (8, 1), generator=gen).to(device=dev, dtype=torch.long)

                with torch.no_grad():
                    hf_out = model(input_ids=prompt_ids, use_cache=True)
                    hf_cache = hf_out.cache
                    observed_visits: list[int] = []

                    loop_out = run_48_visit_pass(
                        model,
                        prompt_ids,
                        use_cache=True,
                        capture_coda_norm_input=True,
                        visit_observer=lambda v_idx, _h, _tr: observed_visits.append(v_idx),
                    )

                    assert loop_out.logits is not None
                    self.assertEqual(observed_visits, list(range(48)))
                    self.assertIsNotNone(loop_out.coda_block4_norm_input)
                    prefill_diff = float((hf_out.logits - loop_out.logits).abs().max().item())
                    self.assertLess(prefill_diff, 1e-6, msg=f"Prefill diff {prefill_diff} on {dev}")

                    loop_cache = loop_out.cache
                    max_decode_diff = 0.0
                    for step_idx in range(8):
                        tok = decode_steps[step_idx : step_idx + 1]  # [1, 1]
                        hf_step = model(input_ids=tok, cache=hf_cache, use_cache=True)
                        loop_step = run_48_visit_pass(
                            model,
                            tok,
                            cache=loop_cache,
                            use_cache=True,
                        )
                        assert loop_step.logits is not None
                        step_diff = float((hf_step.logits - loop_step.logits).abs().max().item())
                        max_decode_diff = max(max_decode_diff, step_diff)

                    self.assertLess(max_decode_diff, 1e-6, msg=f"Decode diff {max_decode_diff} on {dev}")

    def test_sync_free_experts_bmm_and_grouped_mm_parity(self) -> None:
        for dev in _test_devices():
            for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-4)):
                with self.subTest(device=dev, dtype=str(dtype)):
                    model = _build_mini_inkling_causal_lm(seed=42, device=dev, dtype=dtype)
                    layer0 = model.model.layers[0]
                    experts = layer0.mlp.experts
                    router = layer0.mlp.gate

                    orig_gu_ptr = experts.gate_up_proj.data_ptr()
                    orig_dn_ptr = experts.down_proj.data_ptr()

                    for n_tokens in (1, 4, 32):
                        g = torch.Generator(device="cpu").manual_seed(500 + n_tokens)
                        x = torch.randn((n_tokens, 64), generator=g, dtype=torch.float32).to(device=dev, dtype=dtype)
                        with torch.no_grad():
                            _, top_w, top_idx = router(x)
                            ref = experts(x, top_idx, top_w)
                            out_bmm = inkling_experts_bmm_forward(experts, x, top_idx, top_w)
                            out_gmm = inkling_experts_grouped_mm_forward(experts, x, top_idx, top_w)

                        diff_bmm = float((ref.float() - out_bmm.float()).abs().max().item())
                        diff_gmm = float((ref.float() - out_gmm.float()).abs().max().item())
                        self.assertLess(diff_bmm, tol, msg=f"bmm diff {diff_bmm} at N={n_tokens} {dev} {dtype}")
                        self.assertLess(diff_gmm, tol, msg=f"grouped_mm diff {diff_gmm} at N={n_tokens} {dev} {dtype}")
                        if dtype == torch.float32 and n_tokens == 1:
                            self.assertLess(diff_bmm, 1e-6)

                        self.assertEqual(experts.gate_up_proj.data_ptr(), orig_gu_ptr)
                        self.assertEqual(experts.down_proj.data_ptr(), orig_dn_ptr)

                    # Verify patch_inkling_experts_sync_free + reversible unpatch()
                    inp_seq = torch.randint(5, 300, (1, 12), device=dev, dtype=torch.long)
                    with torch.no_grad():
                        stock_logits = run_48_visit_pass(model, inp_seq).logits
                        assert stock_logits is not None

                        for mode in ("bmm", "grouped_mm", "auto"):
                            handle = patch_inkling_experts_sync_free(model, mode=mode)
                            self.assertTrue(handle.is_patched)
                            self.assertEqual(handle.num_patched_layers, 24)
                            patched_logits = run_48_visit_pass(model, inp_seq).logits
                            assert patched_logits is not None
                            handle.unpatch()
                            self.assertFalse(handle.is_patched)
                            self.assertNotIn("forward", experts.__dict__)

                            e2e_tol = 1e-4 if dtype == torch.float32 else 2e-2
                            e2e_diff = float((stock_logits - patched_logits).abs().max().item())
                            self.assertLess(e2e_diff, e2e_tol, msg=f"mode={mode} e2e_diff={e2e_diff}")

    def test_shared_prefix_radix_cache_split_lse_matches_full_cloned_kv(self) -> None:
        def _quantize_cache_kv_updates_to_bf16(cache_obj: object) -> object:
            for lyr in getattr(cache_obj, "layers"):
                orig_upd = lyr.update

                def _make_upd(fn):
                    def _upd(k: torch.Tensor, v: torch.Tensor, *args, **kwargs):
                        return fn(k.bfloat16().to(k.dtype), v.bfloat16().to(v.dtype), *args, **kwargs)

                    return _upd

                lyr.update = _make_upd(orig_upd)
            return cache_obj

        k_siblings = 4
        prefix_len = 36
        decode_len = 10

        for dev in _test_devices():
            for kv_dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-4)):
                with self.subTest(device=dev, kv_dtype=str(kv_dtype)):
                    model = _build_mini_inkling_causal_lm(seed=77, device=dev, dtype=torch.float32)
                    g = torch.Generator(device="cpu").manual_seed(909)
                    prompt_ids = torch.randint(5, 400, (1, prefix_len), generator=g).to(device=dev, dtype=torch.long)
                    sibling_seqs = torch.randint(5, 400, (k_siblings, decode_len), generator=g).to(
                        device=dev, dtype=torch.long
                    )

                    with patch_inkling_experts_sync_free(model), torch.no_grad():
                        # 1. Reference: 4 independent full-KV DynamicCache runs matching kv_dtype
                        ref_logits_steps: list[torch.Tensor] = []
                        ref_caches = []
                        base_for_radix = prepare_sync_free_inkling_cache(model.config, device=dev)
                        if kv_dtype == torch.bfloat16:
                            _quantize_cache_kv_updates_to_bf16(base_for_radix)
                        _ = run_48_visit_pass(model, prompt_ids, cache=base_for_radix, use_cache=True)

                        for _ in range(k_siblings):
                            rc = prepare_sync_free_inkling_cache(model.config, device=dev)
                            if kv_dtype == torch.bfloat16:
                                _quantize_cache_kv_updates_to_bf16(rc)
                            _ = run_48_visit_pass(model, prompt_ids, cache=rc, use_cache=True)
                            ref_caches.append(rc)

                        for step_i in range(decode_len):
                            step_refs = []
                            for k in range(k_siblings):
                                tok_k = sibling_seqs[k : k + 1, step_i : step_i + 1]
                                out_k = run_48_visit_pass(
                                    model,
                                    tok_k,
                                    cache=ref_caches[k],
                                    use_cache=True,
                                    logits_to_keep=1,
                                )
                                assert out_k.logits is not None
                                step_refs.append(out_k.logits[0, 0, :].float())
                            ref_logits_steps.append(torch.stack(step_refs, dim=0))  # [K, V]

                        # 2. SharedPrefixRadixBranchCache: Batched [B = 4, 1, D] Split-LSE execution
                        if kv_dtype == torch.float32:
                            radix_cache, _ = SharedPrefixRadixBranchCache.prefill_and_create(
                                model,
                                prompt_ids,
                                k_siblings=k_siblings,
                                max_delta_tokens=decode_len + 4,
                            )
                        else:
                            radix_cache = SharedPrefixRadixBranchCache.from_prefilled_cache(
                                base_for_radix,
                                model.config,
                                k_siblings=k_siblings,
                                max_delta_tokens=decode_len + 4,
                                device=dev,
                                kv_dtype=torch.bfloat16,
                            )

                        initial_ptrs = radix_cache.global_prefix_kv_ptrs()
                        expected_global_cache_indices = {visit_to_cache_idx(v) for v in INKLING_2_MINI_GLOBAL_VISITS}
                        self.assertEqual(set(initial_ptrs.keys()), expected_global_cache_indices)
                        for c_idx in expected_global_cache_indices:
                            pk = radix_cache.global_slots[c_idx].prefix_k
                            self.assertEqual(tuple(pk.shape), (1, 2, prefix_len, 8))
                            self.assertEqual(pk.dtype, kv_dtype)

                        radix_cache.set_batched_siblings_mode()
                        max_step_diff = 0.0
                        for step_i in range(decode_len):
                            batch_tok = sibling_seqs[:, step_i : step_i + 1]  # [4, 1]
                            out_b = run_48_visit_pass(
                                model,
                                batch_tok,
                                cache=radix_cache,
                                use_cache=True,
                                logits_to_keep=1,
                                layer_executor=radix_cache.execute_layer_visit,
                            )
                            assert out_b.logits is not None
                            step_diff = float((out_b.logits[:, 0, :].float() - ref_logits_steps[step_i]).abs().max().item())
                            max_step_diff = max(max_step_diff, step_diff)

                        self.assertLess(max_step_diff, tol, msg=f"Radix batched Split-LSE diff {max_step_diff} on {dev} {kv_dtype}")
                        self.assertEqual(radix_cache.global_prefix_kv_ptrs(), initial_ptrs)

                        # 3. Verify crop_sibling_tip(k_idx=0, n_crop=2) exactness in fp32:
                        if kv_dtype == torch.float32:
                            radix_crop, _ = SharedPrefixRadixBranchCache.prefill_and_create(
                                model,
                                prompt_ids,
                                k_siblings=2,
                                max_delta_tokens=16,
                            )
                            shared_4 = sibling_seqs[0, :4]
                            radix_crop.set_batched_siblings_mode()
                            for s_i in range(4):
                                t_pair = shared_4[s_i].view(1, 1).expand(2, 1)
                                _ = run_48_visit_pass(
                                    model,
                                    t_pair,
                                    cache=radix_crop,
                                    use_cache=True,
                                    logits_to_keep=1,
                                    layer_executor=radix_crop.execute_layer_visit,
                                )
                            radix_crop.set_single_sibling_mode(0)
                            for look_tok in (311, 312):
                                _ = run_48_visit_pass(
                                    model,
                                    torch.tensor([[look_tok]], device=dev, dtype=torch.long),
                                    cache=radix_crop,
                                    use_cache=True,
                                    logits_to_keep=1,
                                    layer_executor=radix_crop.execute_layer_visit,
                                )
                            new_len_0 = radix_crop.crop_sibling_tip(0, 2)
                            self.assertEqual(new_len_0, 4)

                            radix_crop.set_batched_siblings_mode()
                            probe_out = run_48_visit_pass(
                                model,
                                torch.tensor([[277], [277]], device=dev, dtype=torch.long),
                                cache=radix_crop,
                                use_cache=True,
                                logits_to_keep=1,
                                layer_executor=radix_crop.execute_layer_visit,
                            )
                            assert probe_out.logits is not None
                            crop_diff = float((probe_out.logits[0] - probe_out.logits[1]).abs().max().item())
                            self.assertLess(crop_diff, 1e-6)

            # 4. Also verify full bfloat16 model weights + bfloat16 activations + immutable bfloat16 prefix_k:
            with self.subTest(device=dev, full_bf16_model=True):
                bf16_model = _build_mini_inkling_causal_lm(seed=77, device=dev, dtype=torch.bfloat16)
                g = torch.Generator(device="cpu").manual_seed(909)
                prompt_ids = torch.randint(5, 400, (1, prefix_len), generator=g).to(device=dev, dtype=torch.long)
                sibling_seqs = torch.randint(5, 400, (k_siblings, decode_len), generator=g).to(device=dev, dtype=torch.long)
                with patch_inkling_experts_sync_free(bf16_model), torch.no_grad():
                    bf_radix_b4, _ = SharedPrefixRadixBranchCache.prefill_and_create(
                        bf16_model, prompt_ids, k_siblings=k_siblings, max_delta_tokens=decode_len + 4
                    )
                    bf_radix_b1, _ = SharedPrefixRadixBranchCache.prefill_and_create(
                        bf16_model, prompt_ids, k_siblings=k_siblings, max_delta_tokens=decode_len + 4
                    )
                    bf_ptrs = bf_radix_b4.global_prefix_kv_ptrs()
                    bf_radix_b4.set_batched_siblings_mode()
                    for step_i in range(decode_len):
                        o4 = run_48_visit_pass(
                            bf16_model,
                            sibling_seqs[:, step_i : step_i + 1],
                            cache=bf_radix_b4,
                            use_cache=True,
                            logits_to_keep=1,
                            layer_executor=bf_radix_b4.execute_layer_visit,
                        ).logits[:, 0, :].float()
                        o1_rows = []
                        for k in range(k_siblings):
                            bf_radix_b1.set_single_sibling_mode(k)
                            o1_k = run_48_visit_pass(
                                bf16_model,
                                sibling_seqs[k : k + 1, step_i : step_i + 1],
                                cache=bf_radix_b1,
                                use_cache=True,
                                logits_to_keep=1,
                                layer_executor=bf_radix_b1.execute_layer_visit,
                            ).logits[0, 0, :].float()
                            o1_rows.append(o1_k)
                        o1 = torch.stack(o1_rows, dim=0)
                        if dev == "cpu":
                            self.assertLess(float((o4 - o1).abs().max().item()), 1e-4)
                        else:
                            cos = torch.nn.functional.cosine_similarity(o4, o1, dim=-1).min().item()
                            self.assertGreater(cos, 0.9999)
                    self.assertEqual(bf_radix_b4.global_prefix_kv_ptrs(), bf_ptrs)

    def test_two_stage_deflated_siblings_parity_and_orthogonality(self) -> None:
        k_siblings = 4
        stem_tokens = 6
        max_new_tokens = 16
        seed_base = 4400

        for dev in _test_devices():
            with self.subTest(device=dev):
                model = _build_mini_inkling_causal_lm(seed=123, device=dev, dtype=torch.float32)
                g = torch.Generator(device="cpu").manual_seed(777)
                prompt_ids = torch.randint(5, 380, (1, 36), generator=g).to(device=dev, dtype=torch.long)

                with tempfile.TemporaryDirectory() as tmpdir:
                    st_out = Path(tmpdir) / "deflated_q.safetensors"
                    two_stage = run_deflated_siblings_two_stage(
                        model,
                        prompt_ids,
                        k_siblings=k_siblings,
                        stem_tokens=stem_tokens,
                        max_new_tokens=max_new_tokens,
                        gamma=1.0,
                        temperature=1.0,
                        min_p=0.02,
                        seed_base=seed_base,
                        stop_token_ids=set(),
                        basis_safetensors_out=st_out,
                    )

                    self.assertTrue(st_out.is_file())
                    clear_deflation_safetensors_cache()
                    loaded = load_deflation_safetensors_cached(st_out, d_model=64)
                    self.assertEqual(tuple(loaded.basis.shape), (int(two_stage.Q.shape[1]), 64))
                    roundtrip_diff = float((loaded.basis.T - two_stage.Q.cpu()).abs().max().item())
                    self.assertLess(roundtrip_diff, 1e-6)

                    # Verify Q orthonormal basis property: ||Q^T Q - I||_max < 1e-6
                    q_mat = two_stage.Q
                    self.assertEqual(int(q_mat.shape[0]), 64)
                    self.assertEqual(int(q_mat.shape[1]), k_siblings)
                    eye = torch.eye(int(q_mat.shape[1]), dtype=torch.float64, device=q_mat.device)
                    orth_err = float((q_mat.T @ q_mat - eye).abs().max().item())
                    self.assertLess(orth_err, 1e-6)

                    # Verify Q[:, 0] comes strictly from Visit-41 (`17@2`) resid_post[0..stem_tokens]
                    with patch_inkling_experts_sync_free(model), torch.no_grad():
                        obs_v41_rows: list[torch.Tensor] = []
                        obs_cache = prepare_sync_free_inkling_cache(model.config, device=dev)
                        _ = run_48_visit_pass(model, prompt_ids, cache=obs_cache, use_cache=True)
                        for s_i in range(stem_tokens):
                            t_id = two_stage.token_trajectories[0][s_i]
                            _ = run_48_visit_pass(
                                model,
                                torch.tensor([[t_id]], device=dev, dtype=torch.long),
                                cache=obs_cache,
                                use_cache=True,
                                visit_observer=lambda v_idx, r_post, _tr: (
                                    obs_v41_rows.append(r_post[0, -1].detach().clone())
                                    if v_idx == VISIT_41_COMMITMENT_IDX
                                    else None
                                ),
                            )
                        self.assertEqual(len(obs_v41_rows), stem_tokens)
                        whitened_rows = []
                        for r_vec in obs_v41_rows:
                            w_v = whiten_visit41_vector(r_vec)
                            assert w_v is not None
                            whitened_rows.append(w_v)
                        expected_q0 = torch.stack(whitened_rows, dim=0).mean(dim=0)
                        expected_q0 = expected_q0 / torch.linalg.vector_norm(expected_q0)
                        q0_diff = float((two_stage.Q[:, 0].cpu() - expected_q0.cpu()).abs().max().item())
                        self.assertLess(q0_diff, 1e-6)

                    # Compare against 4 completely separate serial single-sibling rollouts with the same Q_{<k}:
                    serial_trajs: list[list[int]] = []
                    serial_final_logits: list[torch.Tensor] = []
                    serial_lag4: list[float | None] = []
                    mu_zero = torch.zeros((64,), dtype=torch.float64, device=dev)

                    with patch_inkling_experts_sync_free(model), torch.no_grad():
                        q_serial = torch.empty((64, 0), dtype=torch.float64, device=dev)
                        for k in range(k_siblings):
                            s_cache = prepare_sync_free_inkling_cache(model.config, device=dev)
                            p_out = run_48_visit_pass(
                                model, prompt_ids, cache=s_cache, use_cache=True, logits_to_keep=1
                            )
                            assert p_out.logits is not None
                            cur_l = p_out.logits[0, -1, :].float()

                            gen_k = torch.Generator(device="cpu").manual_seed(seed_base + k)
                            stepper_k = GpuVisit41DeflationStepper(
                                mu_bg=mu_zero,
                                q_k=q_serial,
                                gamma=1.0,
                                max_tokens=stem_tokens,
                                stem_tokens=stem_tokens,
                                device=dev,
                                armed=True,
                                assume_orthonormal_q=True,
                            )
                            traj_k: list[int] = []
                            for step_i in range(max_new_tokens):
                                tok_id = sample_sibling_token(
                                    cur_l,
                                    gen_k,
                                    unpadded_vocab_size=model.config.unpadded_vocab_size,
                                    temperature=1.0,
                                    min_p=0.02,
                                    sibling_idx=k,
                                    step_idx=step_i,
                                )
                                traj_k.append(tok_id)
                                hook_fn = (
                                    stepper_k.visit41_hook
                                    if step_i < stem_tokens
                                    else (
                                        lambda r_post, v_idx, _st=stepper_k: (
                                            _st.observe_passive_turn_vector(r_post) or r_post
                                            if v_idx == VISIT_41_COMMITMENT_IDX
                                            else r_post
                                        )
                                    )
                                )
                                s_out = run_48_visit_pass(
                                    model,
                                    torch.tensor([[tok_id]], device=dev, dtype=torch.long),
                                    cache=s_cache,
                                    use_cache=True,
                                    logits_to_keep=1,
                                    visit41_resid_post_hook=hook_fn,
                                )
                                assert s_out.logits is not None
                                cur_l = s_out.logits[0, -1, :].float()

                            v_k = stepper_k.harvest_commitment_unit_vector()
                            q_serial = append_cgs2_orthonormal_column(q_serial, v_k)
                            serial_trajs.append(traj_k)
                            serial_final_logits.append(cur_l[: model.config.unpadded_vocab_size])
                            serial_lag4.append(stepper_k.read_turn_summary_cpu().v41_whitened_max_lag4_cos)

                    self.assertEqual(two_stage.token_trajectories, serial_trajs)
                    serial_logits_mat = torch.stack(serial_final_logits, dim=0)
                    final_logits_diff = float((two_stage.final_logits - serial_logits_mat).abs().max().item())
                    self.assertLess(final_logits_diff, 1e-5, msg=f"Two-stage vs serial final logits diff {final_logits_diff}")

                    for k in range(k_siblings):
                        self.assertIsNotNone(two_stage.v41_whitened_max_lag4_cos[k])
                        assert two_stage.v41_whitened_max_lag4_cos[k] is not None
                        assert serial_lag4[k] is not None
                        self.assertAlmostEqual(
                            two_stage.v41_whitened_max_lag4_cos[k],
                            serial_lag4[k],
                            places=5,
                        )

                    # Verify deflection of Sib 1..3 away from Sib 0's Visit-41 commitment vector q_0:
                    undeflated = run_deflated_siblings_two_stage(
                        model,
                        prompt_ids,
                        k_siblings=2,
                        stem_tokens=stem_tokens,
                        max_new_tokens=stem_tokens,
                        gamma=0.0,
                        temperature=1.0,
                        min_p=0.02,
                        seed_base=seed_base,
                        stop_token_ids=set(),
                    )
                    q0 = two_stage.Q[:, 0]
                    undef_sib1_cos = float(torch.dot(undeflated.commitment_vectors[1], q0).abs().item())
                    self.assertGreater(undef_sib1_cos, 0.05)

                    for sib_i in range(1, k_siblings):
                        cos_i_q0 = float(torch.dot(two_stage.commitment_vectors[sib_i], q0).abs().item())
                        self.assertLess(cos_i_q0, 1e-6)
                        self.assertLess(cos_i_q0, 0.25 * undef_sib1_cos)
                    self.assertLess(two_stage.max_pairwise_whitened_abs_cos, 1e-6)

    def test_cuda_sync_debug_mode_error_zero_host_stalls(self) -> None:
        self.assertTrue(torch.cuda.is_available(), "CUDA GPU is required for zero-stall sync_debug_mode('error') verification")
        dev = torch.device("cuda")
        model = _build_mini_inkling_causal_lm(seed=515, device=dev, dtype=torch.bfloat16)

        prompt_ids = torch.randint(5, 350, (1, 36), device=dev, dtype=torch.long)
        tok_1 = torch.randint(5, 350, (1, 1), device=dev, dtype=torch.long)
        tok_4 = torch.randint(5, 350, (4, 1), device=dev, dtype=torch.long)

        mu_bg = torch.zeros((64,), dtype=torch.float64, device=dev)
        q_init = torch.randn((64, 2), dtype=torch.float64, device=dev)
        q_orth, _ = torch.linalg.qr(q_init)
        q_orth = q_orth.contiguous()

        with patch_inkling_experts_sync_free(model), torch.no_grad():
            radix_cache, _ = SharedPrefixRadixBranchCache.prefill_and_create(
                model,
                prompt_ids,
                k_siblings=4,
                max_delta_tokens=16,
            )
            stepper_single = GpuVisit41DeflationStepper(
                mu_bg=mu_bg,
                q_k=q_orth,
                gamma=1.0,
                max_tokens=8,
                stem_tokens=8,
                device=dev,
                armed=True,
                assume_orthonormal_q=True,
            )
            steppers_batch = [
                GpuVisit41DeflationStepper(
                    mu_bg=mu_bg,
                    q_k=q_orth,
                    gamma=1.0,
                    max_tokens=8,
                    stem_tokens=8,
                    device=dev,
                    armed=True,
                    assume_orthonormal_q=True,
                )
                for _ in range(4)
            ]

            # Warm up 1 step outside sync_debug_mode("error") so cuBLAS / PyTorch kernel caches initialize:
            dyn_cache = prepare_sync_free_inkling_cache(model.config, device=dev)
            _ = run_48_visit_pass(model, prompt_ids, cache=dyn_cache, use_cache=True, logits_to_keep=1)
            _ = run_48_visit_pass(
                model,
                tok_1,
                cache=dyn_cache,
                use_cache=True,
                logits_to_keep=1,
                visit41_resid_post_hook=stepper_single.visit41_hook,
            )
            radix_cache.set_single_sibling_mode(0)
            _ = run_48_visit_pass(
                model,
                tok_1,
                cache=radix_cache,
                use_cache=True,
                logits_to_keep=1,
                layer_executor=radix_cache.execute_layer_visit,
                visit41_resid_post_hook=stepper_single.visit41_hook,
            )
            radix_cache.set_batched_siblings_mode()
            _ = run_48_visit_pass(
                model,
                tok_4,
                cache=radix_cache,
                use_cache=True,
                logits_to_keep=1,
                layer_executor=radix_cache.execute_layer_visit,
            )

            fresh_prefill_cache = prepare_sync_free_inkling_cache(model.config, device=dev)
            torch.cuda.synchronize()

            torch.cuda.set_sync_debug_mode("error")
            try:
                # 1. Fresh prefill + cached decode on standard DynamicCache + sync-free MoE + GPU deflator:
                _ = run_48_visit_pass(
                    model,
                    prompt_ids,
                    cache=fresh_prefill_cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                out_dyn = run_48_visit_pass(
                    model,
                    tok_1,
                    cache=dyn_cache,
                    use_cache=True,
                    logits_to_keep=1,
                    visit41_resid_post_hook=stepper_single.visit41_hook,
                )

                # 2. SharedPrefixRadixBranchCache Single-Sibling Mode (bsz = 1) + active GPU deflator + commitment harvest:
                radix_cache.set_single_sibling_mode(1)
                out_radix_1 = run_48_visit_pass(
                    model,
                    tok_1,
                    cache=radix_cache,
                    use_cache=True,
                    logits_to_keep=1,
                    layer_executor=radix_cache.execute_layer_visit,
                    visit41_resid_post_hook=stepper_single.visit41_hook,
                )
                commit_vec = stepper_single.harvest_commitment_unit_vector()
                _ = radix_cache.crop_sibling_tip(1, 1)

                # 3. SharedPrefixRadixBranchCache Batched All-Siblings Mode (bsz = 4) + passive GPU lag-4 tracking:
                radix_cache.set_batched_siblings_mode()

                def _batch_passive_hook(resid_post: torch.Tensor, v_idx: int) -> torch.Tensor:
                    if v_idx == VISIT_41_COMMITMENT_IDX:
                        for b_i in range(4):
                            steppers_batch[b_i].observe_passive_turn_vector(resid_post[b_i : b_i + 1])
                    return resid_post

                out_radix_4 = run_48_visit_pass(
                    model,
                    tok_4,
                    cache=radix_cache,
                    use_cache=True,
                    logits_to_keep=1,
                    layer_executor=radix_cache.execute_layer_visit,
                    visit41_resid_post_hook=_batch_passive_hook,
                )
            finally:
                torch.cuda.set_sync_debug_mode(0)

            torch.cuda.synchronize()
            assert out_dyn.logits is not None
            assert out_radix_1.logits is not None
            assert out_radix_4.logits is not None
            self.assertEqual(tuple(commit_vec.shape), (64,))
            self.assertTrue(bool(torch.isfinite(out_radix_4.logits).all().item()))


if __name__ == "__main__":
    unittest.main()
