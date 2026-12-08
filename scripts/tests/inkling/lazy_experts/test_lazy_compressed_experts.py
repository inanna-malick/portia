"""Deterministic unit tests for `MmapLazyCompressedExperts`, `load_inkling_text_checkpoint` lazy dispatch,
`SidecarMoEWrapper` + `InMemorySafetensorsOverlayGuard` compatibility, `verify_cuda_causal_conv1d` SM gating,
and `deploy/inkling_worker/verify_env.py`."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest
import warnings

from safetensors.torch import save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[3]
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_lab.patch_eval import InMemorySafetensorsOverlayGuard, _resolve_stock_bf16_for_key  # noqa: E402
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402
from inkling_worker.sidecar_banks import SidecarMoEWrapper  # noqa: E402
from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig  # noqa: E402
from worker_common.inkling_loop_pass import (  # noqa: E402
    load_inkling_text_checkpoint,
    run_48_visit_pass,
    verify_cuda_causal_conv1d,
)
from worker_common.lazy_experts import (  # noqa: E402
    LazyExpertLruCache,
    MmapLazyCompressedExperts,
    MmapShardHandlePool,
    clamp_pinned_lazy_expert_cache_bytes,
    resolve_lazy_expert_cache_bytes,
    should_pin_compressed_experts_on_gpu,
)


def _write_synthetic_tml_checkpoint(
    ckpt_dir: Path,
    *,
    n_routed_experts: int = 8,
    num_experts_per_tok: int = 2,
) -> Inkling2LoopTextConfig:
    """Write a miniature `model.llm.*` `.safetensors` checkpoint containing both `NVFP4` (`L0`, `L1`)
    and `MXFP8` (`L2`) compressed routed-expert weights plus non-dyadic `amax` / `denominator`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261124)

    tcfg = Inkling2LoopTextConfig(
        vocab_size=256,
        eos_token_id=199,
        hidden_size=64,
        intermediate_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        loop_layer_index_start=1,
        loop_layer_index_end=2,
        loop_num_passes=2,
        n_layers_per_attn_res_block=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        sliding_window=16,
    )
    torch.manual_seed(20261124)
    ref = Inkling2LoopForCausalLM(tcfg).to(torch.bfloat16).eval()

    sd: dict[str, torch.Tensor] = {}
    for k, v in ref.state_dict().items():
        if ".mlp.experts." in k:
            continue
        rk = k
        if rk == "lm_head.weight":
            rk = "model.llm.unembed.weight"
        elif rk == "model.embed_tokens.weight":
            rk = "model.llm.embed.weight"
        elif rk == "model.embed_norm.weight":
            rk = "model.llm.embed_norm.weight"
        elif rk == "model.norm.weight":
            rk = "model.llm.norm.weight"
        elif rk.startswith("model.layers."):
            rk = "model.llm." + rk[len("model.") :]
            rk = rk.replace(".conv1d.weight", ".weight")
        sd[rk] = v.detach().contiguous()

    n_exp, inter, d_model = int(n_routed_experts), 32, 64
    for l_idx in (0, 1):
        pfx = f"model.llm.layers.{l_idx}.mlp.experts"
        sd[f"{pfx}.w13_weight"] = torch.randint(
            0, 256, (n_exp, 2 * inter, d_model // 2), generator=gen, dtype=torch.uint8
        )
        sd[f"{pfx}.w13_weight_scale"] = (
            torch.randn((n_exp, 2 * inter, d_model // 16), generator=gen).clamp(-3.5, 3.5) * 0.25
        ).to(torch.float8_e4m3fn)
        sd[f"{pfx}.w13_weight_amax"] = torch.linspace(0.731, 2.419, n_exp, dtype=torch.float32)
        sd[f"{pfx}.w13_weight_outer_scale_denominator"] = torch.tensor([2687.1235], dtype=torch.float32)

        sd[f"{pfx}.w2_weight"] = torch.randint(
            0, 256, (n_exp, d_model, inter // 2), generator=gen, dtype=torch.uint8
        )
        sd[f"{pfx}.w2_weight_scale"] = (
            torch.randn((n_exp, d_model, inter // 16), generator=gen).clamp(-3.5, 3.5) * 0.25
        ).to(torch.float8_e4m3fn)
        sd[f"{pfx}.w2_weight_amax"] = torch.linspace(0.517, 1.893, n_exp, dtype=torch.float32)
        sd[f"{pfx}.w2_weight_outer_scale_denominator"] = torch.tensor([2687.1235], dtype=torch.float32)

    pfx2 = "model.llm.layers.2.mlp.experts"
    sd[f"{pfx2}.w13_weight"] = (
        torch.randn((n_exp, 2 * inter, d_model), generator=gen).clamp(-4.0, 4.0)
    ).to(torch.float8_e4m3fn)
    sd[f"{pfx2}.w13_weight_scale"] = torch.randint(
        123, 128, (n_exp, 2 * inter, d_model // 32), generator=gen, dtype=torch.uint8
    )
    sd[f"{pfx2}.w2_weight"] = (
        torch.randn((n_exp, d_model, inter), generator=gen).clamp(-4.0, 4.0)
    ).to(torch.float8_e4m3fn)
    sd[f"{pfx2}.w2_weight_scale"] = torch.randint(
        123, 128, (n_exp, d_model, inter // 32), generator=gen, dtype=torch.uint8
    )

    cfg_dict = {
        "model_type": "inkling2_loop",
        "text_config": tcfg.to_dict(),
        "vision_config": {"text_hidden_size": 64},
    }
    shard_name = "model-00001-of-00001.safetensors"
    (ckpt_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    save_file(sd, str(ckpt_dir / shard_name), metadata={"format": "pt"})
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in sd}}),
        encoding="utf-8",
    )

    _, hf_tok, _ = build_miniature_inkling_components()
    hf_tok.save_pretrained(str(ckpt_dir))
    return tcfg


class TestMmapLazyCompressedExperts(unittest.TestCase):
    def _run_parity_and_overlay_on_device(self, dev_str: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir)

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "0",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                eager_model, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device=dev_str,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )

            # Force a tiny cache budget (`0.02 MiB` = `20 KiB`, ~1.7 experts of size 12 KiB) so LRU
            # eviction AND cache hits both execute during multi-token prefill & decode!
            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "0.02",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                lazy_model, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device=dev_str,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )

            try:
                for l_idx in range(3):
                    lazy_exp = lazy_model.model.layers[l_idx].mlp.experts
                    eager_exp = eager_model.model.layers[l_idx].mlp.experts
                    self.assertIsInstance(lazy_exp, MmapLazyCompressedExperts)
                    expected_fmt = "nvfp4" if l_idx in (0, 1) else "mxfp8"
                    self.assertEqual(lazy_exp.compression_format, expected_fmt)
                    for e_idx in range(8):
                        gu_diff = float(
                            (lazy_exp.get_expert_gate_up(e_idx).float() - eager_exp.gate_up_proj[e_idx].float())
                            .abs()
                            .max()
                            .item()
                        )
                        dn_diff = float(
                            (lazy_exp.get_expert_down(e_idx).float() - eager_exp.down_proj[e_idx].float())
                            .abs()
                            .max()
                            .item()
                        )
                        self.assertEqual(gu_diff, 0.0, f"layer={l_idx} expert={e_idx} gate_up diff={gu_diff}")
                        self.assertEqual(dn_diff, 0.0, f"layer={l_idx} expert={e_idx} down diff={dn_diff}")

                dev = torch.device(dev_str)
                # 20 tokens > _BMM_TOKEN_CHUNK (16), exercising chunked BMM / grouped_mm + KV decode:
                prefill_ids = torch.tensor(
                    [[5, 11, 23, 41, 67, 89, 102, 134, 150, 171, 19, 37, 52, 74, 96, 118, 141, 163, 185, 201]],
                    dtype=torch.long,
                    device=dev,
                )
                decode_ids = torch.tensor([[44]], dtype=torch.long, device=dev)

                with torch.no_grad():
                    e_pre = run_48_visit_pass(eager_model, prefill_ids, use_cache=True)
                    l_pre = run_48_visit_pass(lazy_model, prefill_ids, use_cache=True)
                    assert e_pre.logits is not None and l_pre.logits is not None
                    pre_diff = float((e_pre.logits.float() - l_pre.logits.float()).abs().max().item())
                    self.assertEqual(pre_diff, 0.0)

                    e_dec = run_48_visit_pass(eager_model, decode_ids, cache=e_pre.cache, use_cache=True)
                    l_dec = run_48_visit_pass(lazy_model, decode_ids, cache=l_pre.cache, use_cache=True)
                    assert e_dec.logits is not None and l_dec.logits is not None
                    dec_diff = float((e_dec.logits.float() - l_dec.logits.float()).abs().max().item())
                    self.assertEqual(dec_diff, 0.0)

                lru = lazy_model._portia_lazy_lru_cache
                self.assertGreater(lru.evictions, 0)
                self.assertGreater(lru.hits, 0)

                # Verify `SidecarMoEWrapper` (joint 128 + R router competition + Zener diodes) parity:
                g_side = torch.Generator(device="cpu").manual_seed(99)
                wg = torch.randn((4, 64), generator=g_side, dtype=torch.float32) * 0.1
                wu = torch.randn((4, 64), generator=g_side, dtype=torch.float32) * 0.1
                wd = torch.randn((64, 4), generator=g_side, dtype=torch.float32) * 0.1
                rw = torch.randn((4, 64), generator=g_side, dtype=torch.float32) * 0.1
                rb = torch.zeros((4,), dtype=torch.float32)

                side_e = SidecarMoEWrapper(
                    64,
                    4,
                    base_mlp=eager_model.model.layers[2].mlp,
                    post_mlp_conv=eager_model.model.layers[2].post_mlp_convolution,
                    device=dev,
                    use_compile=False,
                )
                side_l = SidecarMoEWrapper(
                    64,
                    4,
                    base_mlp=lazy_model.model.layers[2].mlp,
                    post_mlp_conv=lazy_model.model.layers[2].post_mlp_convolution,
                    device=dev,
                    use_compile=False,
                )
                for sw in (side_e, side_l):
                    sw.register_bank_slots(
                        "ExoPlan:edit",
                        w_gate=wg,
                        w_up=wu,
                        w_down=wd,
                        router_weights=rw,
                        router_biases=rb,
                    )
                    sw.swap_bank("ExoPlan:edit")

                x_in = torch.randn((2, 5, 64), generator=g_side, dtype=torch.float32).to(
                    device=dev, dtype=torch.bfloat16
                )
                with torch.no_grad():
                    out_se = side_e(x_in, pass_idx=1)
                    out_sl = side_l(x_in, pass_idx=1)
                self.assertEqual(float((out_se.float() - out_sl.float()).abs().max().item()), 0.0)

                # Verify `InMemorySafetensorsOverlayGuard` (`alcove` per-expert 2D + full-layer 3D delta)
                # matches eager bit-for-bit AND restores lazy state bit-exactly on exit:
                ov_path = Path(td) / "alcove_delta.safetensors"
                ov_tensors = {
                    "model.layers.2.mlp.experts.0.gate_up_proj": torch.full(
                        (64, 64), 0.125, dtype=torch.bfloat16
                    ),
                    "model.layers.0.mlp.experts.down_proj": torch.full(
                        (8, 64, 32), -0.0625, dtype=torch.bfloat16
                    ),
                }
                save_file(ov_tensors, str(ov_path), metadata={"format": "pt"})

                st_ref, _ = _resolve_stock_bf16_for_key(
                    "model.layers.2.mlp.experts.0.gate_up_proj",
                    ov_tensors["model.layers.2.mlp.experts.0.gate_up_proj"],
                    stock_tensors=None,
                    stock_safetensors_path=None,
                    model=lazy_model,
                )
                self.assertIsNotNone(st_ref)
                assert st_ref is not None
                self.assertEqual(
                    float(
                        (
                            st_ref.float()
                            - eager_model.model.layers[2].mlp.experts.gate_up_proj[0].detach().cpu().float()
                        )
                        .abs()
                        .max()
                        .item()
                    ),
                    0.0,
                )

                with (
                    InMemorySafetensorsOverlayGuard(eager_model, ov_path, is_delta=True) as g_e,
                    InMemorySafetensorsOverlayGuard(lazy_model, ov_path, is_delta=True) as g_l,
                    torch.no_grad(),
                ):
                    ov_e = run_48_visit_pass(eager_model, prefill_ids[:, :6]).logits
                    ov_l = run_48_visit_pass(lazy_model, prefill_ids[:, :6]).logits
                    assert ov_e is not None and ov_l is not None
                    self.assertEqual(float((ov_e.float() - ov_l.float()).abs().max().item()), 0.0)
                    # Confirm overlay actually changed output relative to stock:
                    self.assertGreater(
                        float((ov_l.float() - l_pre.logits[:, :6].float()).abs().max().item()),
                        0.0,
                    )

                self.assertTrue(g_e.bit_exact_restored)
                self.assertTrue(g_l.bit_exact_restored)
                self.assertEqual(g_l.max_restore_abs_diff, 0.0)

                with torch.no_grad():
                    restored_l = run_48_visit_pass(lazy_model, prefill_ids).logits
                    assert restored_l is not None and l_pre.logits is not None
                    self.assertEqual(float((restored_l.float() - l_pre.logits.float()).abs().max().item()), 0.0)
            finally:
                pool = getattr(lazy_model, "_portia_lazy_shard_pool", None)
                if pool is not None:
                    pool.close()

    def test_cpu_nvfp4_and_mxfp8_bit_exact_parity_and_overlays(self) -> None:
        self._run_parity_and_overlay_on_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_nvfp4_and_mxfp8_bit_exact_parity_and_overlays(self) -> None:
        self._run_parity_and_overlay_on_device("cuda:0")

    def test_causal_conv1d_auto_sm_gating_and_verify_env_no_jj(self) -> None:
        with (
            patch("importlib.util.find_spec", return_value=None),
            patch("worker_common.inkling_loop_pass._cuda_sm_major", return_value=7),
            patch.dict(os.environ, {"PORTIA_REQUIRE_CAUSAL_CONV1D": "auto"}),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            ok = verify_cuda_causal_conv1d(fail_closed=None, device="cuda:0")
            self.assertFalse(ok)
            self.assertEqual(len(caught), 0)

        with (
            patch("importlib.util.find_spec", return_value=None),
            patch("worker_common.inkling_loop_pass._cuda_sm_major", return_value=8),
            patch.dict(os.environ, {"PORTIA_REQUIRE_CAUSAL_CONV1D": "auto"}),
        ):
            with self.assertRaises(RuntimeError):
                verify_cuda_causal_conv1d(fail_closed=None, device="cuda:0")

        verify_env_path = REPO_ROOT / "deploy" / "inkling_worker" / "verify_env.py"
        spec = importlib.util.spec_from_file_location("portia_deploy_verify_env", verify_env_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fake_conv1d = type(sys)("causal_conv1d")
        with (
            patch.dict(
                sys.modules,
                {"causal_conv1d": fake_conv1d},
            ),
            patch.dict(
                os.environ,
                {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            ),
            patch(
                "shutil.which",
                side_effect=lambda b: f"/usr/bin/{b}" if b in ("sshd", "tini") else None,
            ),
        ):
            rep = mod.verify(check_cuda=False)
            self.assertTrue(rep["ok"])
            self.assertNotIn("jj", rep)

    def test_q4d_unaliased_per_expert_storage_on_multi_miss_gather_and_lru_put(self) -> None:
        """[Q-4d]: Verify multi-miss `_gather_unique_experts` and `LazyExpertLruCache.put` never retain
        aliased batch `untyped_storage` blocks across cached experts."""
        big_gu = torch.randn((16, 64, 64), dtype=torch.bfloat16)
        big_dn = torch.randn((16, 64, 32), dtype=torch.bfloat16)
        single_gu_bytes = 64 * 64 * 2
        single_dn_bytes = 64 * 32 * 2
        pair_bytes = single_gu_bytes + single_dn_bytes

        direct_lru = LazyExpertLruCache(max_bytes=pair_bytes * 4)
        direct_lru.put(0, 3, big_gu[3], big_dn[3])
        cached_pair = direct_lru.get(0, 3)
        self.assertIsNotNone(cached_pair)
        assert cached_pair is not None
        c_gu, c_dn = cached_pair
        self.assertEqual(int(c_gu.untyped_storage().nbytes()), int(c_gu.numel() * c_gu.element_size()))
        self.assertEqual(int(c_dn.untyped_storage().nbytes()), int(c_dn.numel() * c_dn.element_size()))
        self.assertNotEqual(int(c_gu.untyped_storage().data_ptr()), int(big_gu.untyped_storage().data_ptr()))
        self.assertNotEqual(int(c_dn.untyped_storage().data_ptr()), int(big_dn.untyped_storage().data_ptr()))
        self.assertEqual(direct_lru.used_bytes, pair_bytes)

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_q4d"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir)

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "8",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                lazy_model, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )
            try:
                lru: LazyExpertLruCache = lazy_model._portia_lazy_lru_cache
                lru.clear()
                for l_idx in (0, 2):  # Exercise both NVFP4 (L0) and MXFP8 (L2)
                    lazy_exp: MmapLazyCompressedExperts = lazy_model.model.layers[l_idx].mlp.experts
                    lazy_exp._gather_unique_experts([0, 1, 2, 3, 4, 5], torch.device("cpu"))
                    gu_ptrs: set[int] = set()
                    dn_ptrs: set[int] = set()
                    for e_id in range(6):
                        hit = lru.get(l_idx, e_id)
                        self.assertIsNotNone(hit)
                        assert hit is not None
                        gu_e, dn_e = hit
                        self.assertEqual(
                            int(gu_e.untyped_storage().nbytes()),
                            int(gu_e.numel() * gu_e.element_size()),
                        )
                        self.assertEqual(
                            int(dn_e.untyped_storage().nbytes()),
                            int(dn_e.numel() * dn_e.element_size()),
                        )
                        gu_ptrs.add(int(gu_e.untyped_storage().data_ptr()))
                        dn_ptrs.add(int(dn_e.untyped_storage().data_ptr()))
                    self.assertEqual(len(gu_ptrs), 6)
                    self.assertEqual(len(dn_ptrs), 6)

                # Evict 5 of 6 experts from layer 0 and verify exact single-expert byte accounting:
                for e_id in range(5):
                    lru.invalidate(0, e_id)
                for e_id in range(6):
                    lru.invalidate(2, e_id)
                self.assertEqual(len(lru), 1)
                self.assertEqual(lru.used_bytes, pair_bytes)
            finally:
                pool = getattr(lazy_model, "_portia_lazy_shard_pool", None)
                if pool is not None:
                    pool.close()

    def test_hf_cache_symlinked_config_json_resolves_snapshot_dir_not_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hub = Path(td) / "models--thinkingmachines--Inkling-2-Mini"
            blobs_dir = hub / "blobs"
            refs_dir = hub / "refs"
            snap_dir = hub / "snapshots" / ("a" * 40)
            blobs_dir.mkdir(parents=True)
            refs_dir.mkdir(parents=True)
            snap_dir.mkdir(parents=True)
            (refs_dir / "main").write_text("a" * 40, encoding="utf-8")
            _write_synthetic_tml_checkpoint(snap_dir)
            cfg_real = blobs_dir / ("b" * 64)
            (snap_dir / "config.json").replace(cfg_real)
            (snap_dir / "config.json").symlink_to(Path("../../blobs") / cfg_real.name)

            with (
                patch.dict(
                    os.environ,
                    {
                        "HF_HUB_CACHE": td,
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "8",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
                patch(
                    "worker_common.inkling_loop_pass.resolve_local_or_hf_checkpoint",
                    side_effect=FileNotFoundError("not resolved via pre-hint"),
                ),
                patch(
                    "transformers.utils.hub.cached_file",
                    return_value=str(snap_dir / "config.json"),
                ),
            ):
                mdl, _, rev = load_inkling_text_checkpoint(
                    "thinkingmachines/Inkling-2-Mini",
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )
                try:
                    self.assertEqual(rev, "a" * 40)
                finally:
                    pool = getattr(mdl, "_portia_lazy_shard_pool", None)
                    if pool is not None:
                        pool.close()

    def _run_pinned_parity_overlays_and_tiling_on_device(self, dev_str: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_pinned_24exp"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            # 24 routed experts (> 16 tile size) exercises tiled `_dequantize_proj_batch` on both NVFP4 and MXFP8.
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=24, num_experts_per_tok=4)

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "0",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                eager_model, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device=dev_str,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "0",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "0.02",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                control_mmap, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device=dev_str,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )

            pin_env = "1" if dev_str.startswith("cuda") else "force"
            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": pin_env,
                    "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                witness_pinned, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device=dev_str,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )

            try:
                dev = torch.device(dev_str)
                tiled_batch_ids = [23, 0, 19, 4, 17, 2, 21, 8, 15, 1, 22, 6, 18, 3, 20, 9, 16, 11, 14, 7, 12]
                self.assertGreater(len(tiled_batch_ids), 16)

                for l_idx in range(3):
                    ctrl_exp: MmapLazyCompressedExperts = control_mmap.model.layers[l_idx].mlp.experts
                    wit_exp: MmapLazyCompressedExperts = witness_pinned.model.layers[l_idx].mlp.experts
                    eager_exp = eager_model.model.layers[l_idx].mlp.experts
                    self.assertFalse(ctrl_exp.is_pinned)
                    self.assertEqual(ctrl_exp.pinned_bytes, 0)
                    self.assertTrue(wit_exp.is_pinned)
                    self.assertGreater(wit_exp.pinned_bytes, 0)

                    # 1a. Per-expert BF16 parity across all 24 experts (NVFP4 L0/L1 + MXFP8 L2):
                    for e_idx in range(24):
                        w_gu = wit_exp.get_expert_gate_up(e_idx).float()
                        c_gu = ctrl_exp.get_expert_gate_up(e_idx).float()
                        e_gu = eager_exp.gate_up_proj[e_idx].float()
                        self.assertEqual(float((w_gu - c_gu).abs().max().item()), 0.0)
                        self.assertEqual(float((w_gu - e_gu).abs().max().item()), 0.0)

                        w_dn = wit_exp.get_expert_down(e_idx).float()
                        c_dn = ctrl_exp.get_expert_down(e_idx).float()
                        e_dn = eager_exp.down_proj[e_idx].float()
                        self.assertEqual(float((w_dn - c_dn).abs().max().item()), 0.0)
                        self.assertEqual(float((w_dn - e_dn).abs().max().item()), 0.0)

                    # 1b. Tiled >16-expert batch dequantization & `_gather_unique_experts` parity:
                    ctrl_tile_gu = ctrl_exp._dequantize_proj_batch(tiled_batch_ids, is_down=False, device=dev)
                    wit_tile_gu = wit_exp._dequantize_proj_batch(tiled_batch_ids, is_down=False, device=dev)
                    self.assertEqual(float((wit_tile_gu.float() - ctrl_tile_gu.float()).abs().max().item()), 0.0)

                    ctrl_tile_dn = ctrl_exp._dequantize_proj_batch(tiled_batch_ids, is_down=True, device=dev)
                    wit_tile_dn = wit_exp._dequantize_proj_batch(tiled_batch_ids, is_down=True, device=dev)
                    self.assertEqual(float((wit_tile_dn.float() - ctrl_tile_dn.float()).abs().max().item()), 0.0)

                    ctrl_exp._cache.clear()
                    wit_exp._cache.clear()
                    sorted_20 = list(range(20))
                    c_ug, c_ud = ctrl_exp._gather_unique_experts(sorted_20, dev)
                    w_ug, w_ud = wit_exp._gather_unique_experts(sorted_20, dev)
                    self.assertEqual(float((w_ug.float() - c_ug.float()).abs().max().item()), 0.0)
                    self.assertEqual(float((w_ud.float() - c_ud.float()).abs().max().item()), 0.0)

                # 1c. Multi-token 48-visit prefill (>16 active experts per layer) + KV decode parity:
                prefill_ids = torch.tensor(
                    [[5, 11, 23, 41, 67, 89, 102, 134, 150, 171, 19, 37, 52, 74, 96, 118, 141, 163, 185, 201]],
                    dtype=torch.long,
                    device=dev,
                )
                decode_ids = torch.tensor([[44]], dtype=torch.long, device=dev)

                with torch.no_grad():
                    e_pre = run_48_visit_pass(eager_model, prefill_ids, use_cache=True)
                    c_pre = run_48_visit_pass(control_mmap, prefill_ids, use_cache=True)
                    w_pre = run_48_visit_pass(witness_pinned, prefill_ids, use_cache=True)
                    assert e_pre.logits is not None and c_pre.logits is not None and w_pre.logits is not None
                    self.assertEqual(float((w_pre.logits.float() - c_pre.logits.float()).abs().max().item()), 0.0)
                    self.assertEqual(float((w_pre.logits.float() - e_pre.logits.float()).abs().max().item()), 0.0)

                    c_dec = run_48_visit_pass(control_mmap, decode_ids, cache=c_pre.cache, use_cache=True)
                    w_dec = run_48_visit_pass(witness_pinned, decode_ids, cache=w_pre.cache, use_cache=True)
                    assert c_dec.logits is not None and w_dec.logits is not None
                    self.assertEqual(float((w_dec.logits.float() - c_dec.logits.float()).abs().max().item()), 0.0)

                # 1d. Direct `set_expert_*_overlay` (partial + full pair) and `clear_overlays` parity:
                g_ov = torch.Generator(device="cpu").manual_seed(777)
                ov_gu_l0 = torch.randn((64, 64), generator=g_ov, dtype=torch.bfloat16, device="cpu").to(dev)
                ov_dn_l2 = torch.randn((64, 32), generator=g_ov, dtype=torch.bfloat16, device="cpu").to(dev)
                ov_gu_l2 = torch.randn((64, 64), generator=g_ov, dtype=torch.bfloat16, device="cpu").to(dev)

                for mdl in (control_mmap, witness_pinned):
                    mdl.model.layers[0].mlp.experts.set_expert_gate_up_overlay(0, ov_gu_l0)
                    for e_hit in range(24):
                        mdl.model.layers[2].mlp.experts.set_expert_gate_up_overlay(e_hit, ov_gu_l2)
                    mdl.model.layers[2].mlp.experts.set_expert_down_overlay(1, ov_dn_l2)

                with torch.no_grad():
                    c_ov_direct = run_48_visit_pass(control_mmap, prefill_ids[:, :8]).logits
                    w_ov_direct = run_48_visit_pass(witness_pinned, prefill_ids[:, :8]).logits
                    assert c_ov_direct is not None and w_ov_direct is not None
                    self.assertEqual(float((w_ov_direct.float() - c_ov_direct.float()).abs().max().item()), 0.0)
                    self.assertGreater(
                        float((w_ov_direct.float() - w_pre.logits[:, :8].float()).abs().max().item()),
                        0.0,
                    )

                for mdl in (control_mmap, witness_pinned):
                    mdl.model.layers[0].mlp.experts.clear_overlays()
                    mdl.model.layers[2].mlp.experts.clear_overlays()

                with torch.no_grad():
                    w_cleared = run_48_visit_pass(witness_pinned, prefill_ids).logits
                    assert w_cleared is not None and w_pre.logits is not None
                    self.assertEqual(float((w_cleared.float() - w_pre.logits.float()).abs().max().item()), 0.0)

                # 1e. `InMemorySafetensorsOverlayGuard` 2D + 3D delta overlay parity & bit-exact restore:
                ov_path = Path(td) / "pinned_alcove_delta.safetensors"
                save_file(
                    {
                        "model.layers.2.mlp.experts.0.gate_up_proj": torch.full(
                            (64, 64), 0.125, dtype=torch.bfloat16
                        ),
                        "model.layers.0.mlp.experts.down_proj": torch.full(
                            (24, 64, 32), -0.0625, dtype=torch.bfloat16
                        ),
                        "model.layers.2.mlp.experts.down_proj": torch.full(
                            (24, 64, 32), 0.25, dtype=torch.bfloat16
                        ),
                    },
                    str(ov_path),
                    metadata={"format": "pt"},
                )
                with (
                    InMemorySafetensorsOverlayGuard(eager_model, ov_path, is_delta=True) as g_e,
                    InMemorySafetensorsOverlayGuard(control_mmap, ov_path, is_delta=True) as g_c,
                    InMemorySafetensorsOverlayGuard(witness_pinned, ov_path, is_delta=True) as g_w,
                    torch.no_grad(),
                ):
                    e_guard = run_48_visit_pass(eager_model, prefill_ids[:, :6]).logits
                    c_guard = run_48_visit_pass(control_mmap, prefill_ids[:, :6]).logits
                    w_guard = run_48_visit_pass(witness_pinned, prefill_ids[:, :6]).logits
                    assert e_guard is not None and c_guard is not None and w_guard is not None
                    self.assertEqual(float((w_guard.float() - c_guard.float()).abs().max().item()), 0.0)
                    self.assertEqual(float((w_guard.float() - e_guard.float()).abs().max().item()), 0.0)
                    self.assertGreater(
                        float((w_guard.float() - w_pre.logits[:, :6].float()).abs().max().item()),
                        0.0,
                    )
                self.assertTrue(g_e.bit_exact_restored)
                self.assertTrue(g_c.bit_exact_restored)
                self.assertTrue(g_w.bit_exact_restored)
                self.assertEqual(g_w.max_restore_abs_diff, 0.0)
            finally:
                for mdl in (control_mmap, witness_pinned):
                    pool = getattr(mdl, "_portia_lazy_shard_pool", None)
                    if pool is not None:
                        pool.close()

    def test_cpu_pinned_compressed_slabs_bit_exact_parity_overlays_and_tiling(self) -> None:
        self._run_pinned_parity_overlays_and_tiling_on_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_pinned_compressed_slabs_bit_exact_parity_overlays_and_tiling(self) -> None:
        self._run_pinned_parity_overlays_and_tiling_on_device("cuda:0")

    def test_pinned_forward_makes_zero_get_slice_calls(self) -> None:
        """[Witness vs Control]: With `PORTIA_EXPERT_GPU_CACHE_MB=0` (every forward dequantizes live),
        unpinned `[Control]` invokes `get_slice` during forward passes while pinned `[Witness]` makes
        `0` `get_slice` calls across mount, prefill, decode, and overlay cycles."""
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_zero_slice"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=18, num_experts_per_tok=4)

            orig_get_slice = MmapShardHandlePool.get_slice
            slice_calls = 0

            def _counting_get_slice(pool_self: MmapShardHandlePool, shard_path: Path, key: str):
                nonlocal slice_calls
                slice_calls += 1
                return orig_get_slice(pool_self, shard_path, key)

            tokens = torch.tensor([[3, 9, 15, 27, 42, 68, 91, 120, 144, 188]], dtype=torch.long)

            with (
                patch.object(MmapShardHandlePool, "get_slice", _counting_get_slice),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "0",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                ctrl_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )
                try:
                    slice_calls = 0
                    with torch.no_grad():
                        ctrl_out = run_48_visit_pass(ctrl_mdl, tokens, use_cache=True)
                    self.assertGreater(slice_calls, 0)
                finally:
                    ctrl_mdl._portia_lazy_shard_pool.close()

            slice_calls = 0
            with (
                patch.object(MmapShardHandlePool, "get_slice", _counting_get_slice),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "1",
                        "PORTIA_PIN_COMPRESSED_ALLOW_CPU": "1",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                wit_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )
                try:
                    self.assertEqual(slice_calls, 0)
                    wit_pool: MmapShardHandlePool = wit_mdl._portia_lazy_shard_pool
                    with (
                        patch.object(
                            wit_pool,
                            "get_slice",
                            side_effect=AssertionError("unexpected get_slice on pinned compressed layer"),
                        ),
                        torch.no_grad(),
                    ):
                        wit_out = run_48_visit_pass(wit_mdl, tokens, use_cache=True)
                        wit_dec = run_48_visit_pass(
                            wit_mdl,
                            torch.tensor([[55]], dtype=torch.long),
                            cache=wit_out.cache,
                            use_cache=True,
                        )
                        assert wit_dec.logits is not None
                    self.assertEqual(slice_calls, 0)
                    assert ctrl_out.logits is not None and wit_out.logits is not None
                    self.assertEqual(
                        float((wit_out.logits.float() - ctrl_out.logits.float()).abs().max().item()),
                        0.0,
                    )
                finally:
                    wit_mdl._portia_lazy_shard_pool.close()

    def test_sub32g_vram_headroom_clamp_and_mid_load_graceful_fallback(self) -> None:
        """Verify `should_pin_compressed_experts_on_gpu` `11.5 GiB` threshold, `< 32 GiB` post-pin
        `4.5 GiB` free-VRAM LRU clamp, and `> 2.5 GiB` per-layer dynamic fallback guard."""
        gib = 1024**3

        # 1. `should_pin_compressed_experts_on_gpu` gating on mocked CUDA `mem_get_info`:
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(18.5 * gib), int(22.5 * gib))),
        ):
            for truthy in ("1", "true", "YES", "on"):
                with patch.dict(os.environ, {"PORTIA_PIN_COMPRESSED_GPU": truthy}):
                    self.assertTrue(should_pin_compressed_experts_on_gpu("cuda:0"))
            for falsy in ("0", "false", "NO", "off", ""):
                with patch.dict(os.environ, {"PORTIA_PIN_COMPRESSED_GPU": falsy}):
                    self.assertFalse(should_pin_compressed_experts_on_gpu("cuda:0"))

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(11.2 * gib), int(16.0 * gib))),
            patch.dict(os.environ, {"PORTIA_PIN_COMPRESSED_GPU": "1"}),
        ):
            self.assertFalse(should_pin_compressed_experts_on_gpu("cuda:0"))

        # 2. `< 32 GiB` L4 `4.5 GiB` free-VRAM headroom clamp vs `>= 32 GiB` A100 unclamped:
        req_4g = 4 * gib
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(6.5 * gib), int(22.5 * gib))),
            patch.dict(os.environ, {"PORTIA_EXPERT_GPU_CACHE_MB": "4096"}),
        ):
            self.assertEqual(clamp_pinned_lazy_expert_cache_bytes(req_4g, "cuda:0"), 2 * gib)
            self.assertEqual(resolve_lazy_expert_cache_bytes("cuda:0", pinned_on_gpu=True), 2 * gib)

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(4.2 * gib), int(22.5 * gib))),
        ):
            self.assertEqual(clamp_pinned_lazy_expert_cache_bytes(req_4g, "cuda:0"), 0)

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(6.5 * gib), 40 * gib)),
        ):
            self.assertEqual(clamp_pinned_lazy_expert_cache_bytes(req_4g, "cuda:0"), req_4g)

        # 3. End-to-end `mount_lazy_compressed_experts`: post-pin L4 LRU shrink AND mid-load `<= 2.5 GiB` fallback:
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_vram_guards"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir)

            with patch.dict(
                os.environ,
                {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"},
            ):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )

            # 3a. Simulated `22.5 GiB` L4 where free VRAM is `18.5 GiB` pre-pin and `6.25 GiB` post-pin:
            l4_trace = iter(
                [
                    (int(18.5 * gib), int(22.5 * gib)),  # initial `should_pin_compressed_experts_on_gpu`
                    (int(18.0 * gib), int(22.5 * gib)),  # L0 guard (> 2.5 GiB -> pins)
                    (int(12.0 * gib), int(22.5 * gib)),  # L1 guard (> 2.5 GiB -> pins)
                    (int(8.0 * gib), int(22.5 * gib)),   # L2 guard (> 2.5 GiB -> pins)
                    (int(6.25 * gib), int(22.5 * gib)),  # post-pin `clamp_pinned_lazy_expert_cache_bytes`
                ]
            )
            with (
                patch("worker_common.lazy_experts._query_device_vram_bytes", side_effect=lambda _d: next(l4_trace)),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "1",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "4096",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                clamped_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )
            try:
                self.assertTrue(all(clamped_mdl.model.layers[i].mlp.experts.is_pinned for i in range(3)))
                self.assertEqual(
                    clamped_mdl._portia_lazy_lru_cache.max_bytes,
                    int(6.25 * gib) - int(4.5 * gib),
                )
            finally:
                clamped_mdl._portia_lazy_shard_pool.close()

            # 3b. Simulated mid-load VRAM drop below `2.5 GiB` before L2: L0 & L1 pin, L2 stays on CPU mmap!
            low_vram_trace = iter(
                [
                    (int(14.0 * gib), int(22.5 * gib)),  # initial check (>= 11.5 GiB)
                    (int(13.5 * gib), int(22.5 * gib)),  # L0 (> 2.5 GiB -> pins)
                    (int(9.0 * gib), int(22.5 * gib)),   # L1 (> 2.5 GiB -> pins)
                    (int(2.4 * gib), int(22.5 * gib)),   # L2 (<= 2.5 GiB -> graceful mmap fallback!)
                    (int(2.4 * gib), int(22.5 * gib)),   # post-pin clamp (2.4 - 4.5 -> 0 LRU budget)
                ]
            )
            with (
                patch(
                    "worker_common.lazy_experts._query_device_vram_bytes",
                    side_effect=lambda _d: next(low_vram_trace),
                ),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "1",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "4096",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                mixed_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir,
                    device="cpu",
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    require_causal_conv1d=False,
                )
            try:
                self.assertTrue(mixed_mdl.model.layers[0].mlp.experts.is_pinned)
                self.assertTrue(mixed_mdl.model.layers[1].mlp.experts.is_pinned)
                self.assertFalse(mixed_mdl.model.layers[2].mlp.experts.is_pinned)
                self.assertEqual(mixed_mdl._portia_lazy_lru_cache.max_bytes, 0)

                toks = torch.tensor([[4, 12, 29, 55, 88, 131]], dtype=torch.long)
                with torch.no_grad():
                    e_out = run_48_visit_pass(eager_mdl, toks).logits
                    m_out = run_48_visit_pass(mixed_mdl, toks).logits
                    assert e_out is not None and m_out is not None
                    self.assertEqual(float((m_out.float() - e_out.float()).abs().max().item()), 0.0)
            finally:
                mixed_mdl._portia_lazy_shard_pool.close()


if __name__ == "__main__":
    unittest.main()
