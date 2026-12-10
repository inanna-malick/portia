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
from types import SimpleNamespace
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
from inkling_worker.attention_kernels import _install_inkling_causal_conv1d_dtype_guard  # noqa: E402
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
    resolve_pin_vram_floor_bytes,
    should_cache_unpinned_slabs_on_cpu,
    should_enable_lazy_experts,
    should_pin_compressed_experts_on_gpu,
)


def _write_synthetic_tml_checkpoint(
    ckpt_dir: Path,
    *,
    n_routed_experts: int = 8,
    num_experts_per_tok: int = 2,
    num_hidden_layers: int = 3,
    loop_layer_index_start: int = 1,
    loop_layer_index_end: int = 2,
    nvfp4_layers: tuple[int, ...] = (0, 1),
    mxfp8_layers: tuple[int, ...] = (2,),
) -> Inkling2LoopTextConfig:
    """Write a miniature `model.llm.*` `.safetensors` checkpoint containing both `NVFP4`
    and `MXFP8` compressed routed-expert weights plus non-dyadic `amax` / `denominator`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261124)

    tcfg = Inkling2LoopTextConfig(
        vocab_size=256,
        eos_token_id=199,
        hidden_size=64,
        intermediate_size=32,
        moe_intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        loop_layer_index_start=loop_layer_index_start,
        loop_layer_index_end=loop_layer_index_end,
        loop_num_passes=2,
        n_layers_per_attn_res_block=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=n_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        sliding_window=16,
        layer_types=["hybrid_sliding"] * int(num_hidden_layers),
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
    for l_idx in nvfp4_layers:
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

    for l_idx in mxfp8_layers:
        pfx2 = f"model.llm.layers.{l_idx}.mlp.experts"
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
                    "PORTIA_PIN_VRAM_FLOOR_MB": "512",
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
                        "PORTIA_CACHE_UNPINNED_SLABS_CPU": "0",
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
        """Verify `should_pin_compressed_experts_on_gpu` `6.0 GiB` (`floor + 1.5 GiB`) threshold, `< 32 GiB` post-pin
        `4.5 GiB` free-VRAM LRU clamp, and `> 4.5 GiB` per-layer dynamic fallback guard."""
        gib = 1024**3

        # 1. `should_pin_compressed_experts_on_gpu` gating on mocked CUDA `mem_get_info`:
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(18.5 * gib), int(22.5 * gib))),
        ):
            for truthy in ("1", "true", "YES", "on", "auto"):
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
            self.assertTrue(should_pin_compressed_experts_on_gpu("cuda:0"))

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(int(5.8 * gib), int(16.0 * gib))),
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

    def test_pinned_zero_host_syncs_zero_lru_and_overlay_bit_exact_parity(self) -> None:
        """[Witness vs Control]: Pinned `MmapLazyCompressedExperts.forward` executes BOTH `n_tokens=1`
        fast decode `bmm` AND `n_tokens=20` multi-tile (`36` experts across `16`-expert tiles) `_grouped_mm`
        prefill (plus token-chunked `bmm` fallback) WITH and WITHOUT cartridge overlays using `0` `.tolist()` /
        `.item()` host syncs, `0` BF16 LRU bytes, and `0.0` BF16 bit-drift."""
        import builtins

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_zero_sync_36exp"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=36, num_experts_per_tok=4)

            with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "0",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "16",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                ctrl_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "force",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "16",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                wit_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            try:
                wit_lru: LazyExpertLruCache = wit_mdl._portia_lazy_lru_cache
                self.assertGreater(wit_lru.max_bytes, 0)
                self.assertEqual(wit_lru.used_bytes, 0)

                g = torch.Generator(device="cpu").manual_seed(20261208)
                x_dec = torch.randn((1, 64), generator=g, dtype=torch.bfloat16)
                idx_dec = torch.tensor([[2, 19, 34, 7]], dtype=torch.long)
                w_dec = torch.softmax(torch.randn((1, 4), generator=g, dtype=torch.float32), dim=-1).to(torch.bfloat16)

                x_pre = torch.randn((20, 64), generator=g, dtype=torch.bfloat16)
                # Ensure all 36 experts across tiles [0..16), [16..32), [32..36) plus out-of-range sentinel (-1) are hit:
                idx_pre = (torch.arange(80, dtype=torch.long) % 36).reshape(20, 4)
                idx_pre[19, 3] = -1
                w_pre = torch.softmax(torch.randn((20, 4), generator=g, dtype=torch.float32), dim=-1).to(torch.bfloat16)

                ov_gu = torch.randn((64, 64), generator=g, dtype=torch.bfloat16)
                ov_dn = torch.randn((64, 32), generator=g, dtype=torch.bfloat16)

                # Control check: unpinned forward DOES rely on `.tolist()`, confirming our host-sync trap fires.
                with (
                    patch.object(torch.Tensor, "tolist", side_effect=AssertionError("forbidden .tolist() host sync")),
                    patch.object(torch.Tensor, "item", side_effect=AssertionError("forbidden .item() host sync")),
                    self.assertRaises(AssertionError),
                    torch.no_grad(),
                ):
                    ctrl_mdl.model.layers[0].mlp.experts.forward(x_dec, idx_dec, w_dec)

                for overlay_phase in (False, True):
                    for l_idx in (0, 2):  # L0 = NVFP4, L2 = MXFP8
                        eager_exp = eager_mdl.model.layers[l_idx].mlp.experts
                        ctrl_exp: MmapLazyCompressedExperts = ctrl_mdl.model.layers[l_idx].mlp.experts
                        wit_exp: MmapLazyCompressedExperts = wit_mdl.model.layers[l_idx].mlp.experts
                        self.assertTrue(wit_exp.is_pinned)

                        if overlay_phase:
                            for e_hit in (2, 19, 34):
                                ctrl_exp.set_expert_gate_up_overlay(e_hit, ov_gu)
                                wit_exp.set_expert_gate_up_overlay(e_hit, ov_gu)
                                eager_exp.gate_up_proj.data[e_hit].copy_(ov_gu)
                            ctrl_exp.set_expert_down_overlay(19, ov_dn)
                            wit_exp.set_expert_down_overlay(19, ov_dn)
                            eager_exp.down_proj.data[19].copy_(ov_dn)

                        with torch.no_grad():
                            c_dec = ctrl_exp.forward(x_dec, idx_dec, w_dec)
                            e_dec = eager_exp(x_dec, idx_dec, w_dec)
                            c_pre = ctrl_exp.forward(x_pre, idx_pre, w_pre)
                            e_pre = eager_exp(x_pre, idx_pre, w_pre)

                            with (
                                patch.object(
                                    torch.Tensor,
                                    "tolist",
                                    side_effect=AssertionError("forbidden .tolist() host sync"),
                                ),
                                patch.object(
                                    torch.Tensor,
                                    "item",
                                    side_effect=AssertionError("forbidden .item() host sync"),
                                ),
                            ):
                                w_out_dec = wit_exp.forward(x_dec, idx_dec, w_dec)
                                w_out_pre = wit_exp.forward(x_pre, idx_pre, w_pre)
                                real_hasattr = builtins.hasattr
                                with patch(
                                    "builtins.hasattr",
                                    side_effect=lambda obj, name: (
                                        False if (obj is torch and name == "_grouped_mm") else real_hasattr(obj, name)
                                    ),
                                ):
                                    w_out_pre_bmm = wit_exp.forward(x_pre, idx_pre, w_pre)

                        self.assertEqual(wit_lru.used_bytes, 0)
                        self.assertEqual(wit_lru.hits, 0)
                        self.assertEqual(wit_lru.misses, 0)
                        self.assertEqual(float((w_out_dec.float() - c_dec.float()).abs().max().item()), 0.0)
                        self.assertEqual(float((w_out_dec.float() - e_dec.float()).abs().max().item()), 0.0)
                        self.assertEqual(float((w_out_pre.float() - c_pre.float()).abs().max().item()), 0.0)
                        self.assertEqual(float((w_out_pre.float() - e_pre.float()).abs().max().item()), 0.0)
                        self.assertEqual(float((w_out_pre_bmm.float() - c_pre.float()).abs().max().item()), 0.0)
            finally:
                for mdl in (ctrl_mdl, wit_mdl):
                    pool = getattr(mdl, "_portia_lazy_shard_pool", None)
                    if pool is not None:
                        pool.close()

    def test_loop_first_pinning_priority_core_loop_before_prelude_before_mxfp8(self) -> None:
        """[Witness vs Control]: On a `6`-layer checkpoint (`L0..L1` prelude `nvfp4`, `L2..L3` core loop `nvfp4`,
        `L4..L5` coda `mxfp8`, `loop_layer_index_start=2, loop_layer_index_end=4`) where free VRAM drops
        `<= 4.5 GiB` after `3` layers, `mount_lazy_compressed_experts` pins `L2, L3` (Core Loop) and `L0`
        (`nvfp4` Prelude at `5.2 GiB > 4.5 GiB`) while `L1` and `L4, L5` (`mxfp8` Coda) stay on mmap with `0.0` BF16 bit-drift."""
        gib = 1024**3
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_6layer_priority"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(
                ckpt_dir,
                n_routed_experts=12,
                num_experts_per_tok=4,
                num_hidden_layers=6,
                loop_layer_index_start=2,
                loop_layer_index_end=4,
                nvfp4_layers=(0, 1, 2, 3),
                mxfp8_layers=(4, 5),
            )

            with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            vram_trace = iter(
                [
                    (int(16.0 * gib), int(22.5 * gib)),  # initial `should_pin_compressed_experts_on_gpu`
                    (int(14.0 * gib), int(22.5 * gib)),  # 1st attempt: L2 (Core Loop, > 4.5 GiB -> pins)
                    (int(10.0 * gib), int(22.5 * gib)),  # 2nd attempt: L3 (Core Loop, > 4.5 GiB -> pins)
                    (int(5.2 * gib), int(22.5 * gib)),   # 3rd attempt: L0 (Prelude nvfp4, 5.2 > 4.5 GiB -> pins)
                    (int(4.5 * gib), int(22.5 * gib)),   # 4th attempt: L1 (<= 4.5 GiB -> mmap fallback)
                    (int(4.4 * gib), int(22.5 * gib)),   # 5th attempt: L4 (mxfp8 Coda, <= 4.5 GiB -> mmap fallback)
                    (int(4.4 * gib), int(22.5 * gib)),   # 6th attempt: L5 (mxfp8 Coda, <= 4.5 GiB -> mmap fallback)
                    (int(4.4 * gib), int(22.5 * gib)),   # post-pin `clamp_pinned_lazy_expert_cache_bytes` -> 0
                ]
            )
            attempted_order: list[int] = []
            orig_try_pin = MmapLazyCompressedExperts._try_pin_compressed_slabs

            def _recording_try_pin(exp_self: MmapLazyCompressedExperts) -> bool:
                attempted_order.append(exp_self.layer_idx)
                return orig_try_pin(exp_self)

            with (
                patch("worker_common.lazy_experts._query_device_vram_bytes", side_effect=lambda _d: next(vram_trace)),
                patch.object(MmapLazyCompressedExperts, "_try_pin_compressed_slabs", _recording_try_pin),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "1",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                prio_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            try:
                self.assertEqual(attempted_order, [2, 3, 0, 1, 4, 5])
                pinned_flags = [prio_mdl.model.layers[i].mlp.experts.is_pinned for i in range(6)]
                self.assertEqual(pinned_flags, [True, False, True, True, False, False])
                self.assertEqual(prio_mdl._portia_lazy_lru_cache.max_bytes, 0)

                toks = torch.tensor([[7, 19, 38, 64, 105, 142, 177, 211]], dtype=torch.long)
                dec_tok = torch.tensor([[93]], dtype=torch.long)
                with torch.no_grad():
                    e_pre = run_48_visit_pass(eager_mdl, toks, use_cache=True)
                    p_pre = run_48_visit_pass(prio_mdl, toks, use_cache=True)
                    assert e_pre.logits is not None and p_pre.logits is not None
                    self.assertEqual(float((p_pre.logits.float() - e_pre.logits.float()).abs().max().item()), 0.0)

                    e_dec = run_48_visit_pass(eager_mdl, dec_tok, cache=e_pre.cache, use_cache=True)
                    p_dec = run_48_visit_pass(prio_mdl, dec_tok, cache=p_pre.cache, use_cache=True)
                    assert e_dec.logits is not None and p_dec.logits is not None
                    self.assertEqual(float((p_dec.logits.float() - e_dec.logits.float()).abs().max().item()), 0.0)
            finally:
                prio_mdl._portia_lazy_shard_pool.close()

    def test_62gib_eager_threshold_should_enable_lazy_experts(self) -> None:
        """Verify `PORTIA_LAZY_EXPERTS=auto` mounts lazy experts on `< 62 GiB` cards (`22/40/48 GiB`)
        and runs eager BF16 on `>= 62 GiB` cards (`62/80 GiB`)."""
        gib = 1024**3
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_threshold"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir)

            for total_gib, expected in ((22, True), (40, True), (48, True), (61, True), (62, False), (80, False)):
                props = SimpleNamespace(total_memory=int(total_gib * gib))
                with (
                    patch("torch.cuda.is_available", return_value=True),
                    patch("torch.cuda.current_device", return_value=0),
                    patch("torch.cuda.get_device_properties", return_value=props),
                    patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "auto"}),
                ):
                    self.assertIs(
                        should_enable_lazy_experts(ckpt_dir, device="cuda:0"),
                        expected,
                        f"total_gib={total_gib}",
                    )

            props_80 = SimpleNamespace(total_memory=int(80 * gib))
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.get_device_properties", return_value=props_80),
                patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "1"}),
            ):
                self.assertTrue(should_enable_lazy_experts(ckpt_dir, device="cuda:0"))

            props_40 = SimpleNamespace(total_memory=int(40 * gib))
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.get_device_properties", return_value=props_40),
                patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0"}),
            ):
                self.assertFalse(should_enable_lazy_experts(ckpt_dir, device="cuda:0"))

    def test_guarded_causal_conv1d_update_cuda_decode_bypasses_cudnn_conv1d_fallback(self) -> None:
        """[Witness vs Control]: When `hidden_states.is_cuda` is `True`, `seq_len == 1`, and native
        `causal_conv1d` is absent, `_guarded_causal_conv1d_update` computes the exact 4-tap depthwise
        inner product without calling `transformers`'s `F.conv1d` fallback."""
        from transformers.models.inkling2_loop import modeling_inkling2_loop as m_ink

        _install_inkling_causal_conv1d_dtype_guard()
        guarded_fn = m_ink.causal_conv1d_update

        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self) -> bool:  # type: ignore[override]
                return True

        g = torch.Generator(device="cpu").manual_seed(4242)
        x_bf16 = torch.randn((2, 16, 1), generator=g, dtype=torch.bfloat16)
        st_bf16 = torch.randn((2, 16, 3), generator=g, dtype=torch.bfloat16)
        weight = torch.randn((16, 4), generator=g, dtype=torch.bfloat16)
        bias = torch.randn((16,), generator=g, dtype=torch.bfloat16)

        st_ctrl = st_bf16.clone()
        ctrl_out = guarded_fn(x_bf16.clone(), st_ctrl, weight, bias, activation="silu")

        # Exercise both matching BF16 `conv_state` and mixed FP32 `conv_state`:
        for st_init in (st_bf16.clone(), st_bf16.float().clone()):
            x_wit = torch.Tensor._make_subclass(_FakeCudaTensor, x_bf16.clone())
            with (
                patch("importlib.util.find_spec", return_value=None),
                patch.object(
                    m_ink.F,
                    "conv1d",
                    side_effect=AssertionError("unexpected F.conv1d launch on 1-token CUDA decode"),
                ),
            ):
                wit_out = guarded_fn(x_wit, st_init, weight, bias, activation="silu")

            self.assertEqual(wit_out.dtype, torch.bfloat16)
            self.assertEqual(float((torch.Tensor(wit_out).float() - ctrl_out.float()).abs().max().item()), 0.0)
            self.assertEqual(float((st_init.to(torch.bfloat16).float() - st_ctrl.float()).abs().max().item()), 0.0)

    def test_triton_gather_dequant_nvfp4_mxfp8_and_forward_overlays_zero_bit_drift(self) -> None:
        """[Witness vs Control]: Clean subprocess with `TRITON_INTERPRET=1` active prior to `import triton`
        verifies `max_abs_diff == 0.0` across `triton_gather_dequant_nvfp4` (`interleave=True` & `False`),
        `triton_gather_dequant_mxfp8` (`interleave=True` & `False`), and full `MmapLazyCompressedExperts.forward`
        (`PORTIA_TRITON_CPU_INTERPRET=1`) with overlays while bypassing `_index_select_dim0` and `_decode_compressed_slabs`."""
        import subprocess
        import textwrap
        from worker_common.inkling_loop_pass.triton_dequant import HAS_TRITON

        if not HAS_TRITON:
            self.skipTest("triton is not installed")

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_triton_interp"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=8, num_experts_per_tok=2)

            child_code = textwrap.dedent(
                """
                import os
                from pathlib import Path
                import sys
                from unittest.mock import patch
                import torch

                from worker_common import lazy_experts as le
                from worker_common.inkling_loop_pass import load_inkling_text_checkpoint
                from worker_common.inkling_loop_pass.triton_dequant import (
                    can_use_triton_gather_dequant,
                    triton_gather_dequant_mxfp8,
                    triton_gather_dequant_nvfp4,
                )

                ckpt_dir = Path(sys.argv[1])
                cpu_dev = torch.device("cpu")
                assert can_use_triton_gather_dequant(cpu_dev, torch.bfloat16) is True
                with patch.dict(os.environ, {"PORTIA_TRITON_CPU_INTERPRET": "0"}):
                    assert can_use_triton_gather_dequant(cpu_dev, torch.bfloat16) is False

                gen = torch.Generator(device="cpu").manual_seed(20261208)
                dt = torch.bfloat16
                e2m1_16 = torch.tensor(le.E2M1_VALUES, dtype=torch.float32)
                fp8_256 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dt).float().contiguous()
                exp2_256 = torch.exp2(torch.arange(256, dtype=torch.uint8).to(dt).float() - 127.0).contiguous()
                byte = torch.arange(256)
                byte_lut = torch.stack((e2m1_16[byte & 0xF], e2m1_16[byte >> 4]), dim=-1)

                # 1. Direct NVFP4 (BLOCK_HALF=16 & multi-block BLOCK_HALF=128 w/ tail) across interleave=False & True:
                for c_half in (24, 136):
                    n_exp, rows, cols = 6, 4, 2 * c_half
                    w4 = torch.randint(0, 256, (n_exp, rows, c_half), generator=gen, dtype=torch.uint8)
                    s4 = (torch.randn((n_exp, rows, c_half // 8), generator=gen).clamp(-3.5, 3.5) * 0.25).to(
                        torch.float8_e4m3fn
                    )
                    amax = torch.linspace(0.613, 2.771, n_exp, dtype=torch.float32)
                    denom = torch.tensor([2687.1235], dtype=torch.float32)
                    factor = (amax.to(dt).float() / denom.to(dt).float()).contiguous()
                    idx = torch.tensor([5, 0, 3], dtype=torch.int64)
                    for interleave in (False, True):
                        wit4 = triton_gather_dequant_nvfp4(
                            w4, s4.view(torch.uint8), factor, e2m1_16, fp8_256, idx,
                            out_dtype=dt, interleave=interleave,
                        )
                        w4_sub = w4.index_select(0, idx).long()
                        s4_sub = le._index_select_dim0(s4, idx).to(dt).float()
                        fac_sub = factor.index_select(0, idx)
                        ctrl4 = (
                            byte_lut[w4_sub].view(*s4_sub.shape, 16)
                            * s4_sub[..., None]
                            * fac_sub[:, None, None, None]
                        ).reshape(idx.numel(), rows, cols).to(dt)
                        if interleave:
                            ctrl4 = le._deinterleave_w13_dim1(ctrl4)
                        diff4 = float((wit4.float() - ctrl4.float()).abs().max().item())
                        assert diff4 == 0.0, f"nvfp4 c_half={c_half} interleave={interleave} diff={diff4}"

                # 2. Direct MXFP8 (BLOCK_C=32 & multi-block BLOCK_C=256 w/ tail) across interleave=False & True:
                for cols in (64, 288):
                    n_exp, rows = 6, 4
                    w8 = torch.randn((n_exp, rows, cols), generator=gen).clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
                    s8 = torch.randint(121, 131, (n_exp, rows, cols // 32), generator=gen, dtype=torch.uint8)
                    idx = torch.tensor([4, 1, 5], dtype=torch.int64)
                    for interleave in (False, True):
                        wit8 = triton_gather_dequant_mxfp8(
                            w8.view(torch.uint8), s8, fp8_256, exp2_256, idx,
                            out_dtype=dt, interleave=interleave,
                        )
                        w8_sub = le._index_select_dim0(w8, idx).to(dt).float()
                        s8_sub = s8.index_select(0, idx).to(dt).float()
                        ctrl8 = (w8_sub.view(*s8_sub.shape, 32) * torch.exp2(s8_sub - 127)[..., None]).reshape(
                            idx.numel(), rows, cols
                        ).to(dt)
                        if interleave:
                            ctrl8 = le._deinterleave_w13_dim1(ctrl8)
                        diff8 = float((wit8.float() - ctrl8.float()).abs().max().item())
                        assert diff8 == 0.0, f"mxfp8 cols={cols} interleave={interleave} diff={diff8}"

                # 3. Full MmapLazyCompressedExperts.forward [Witness (Triton) vs Control (PyTorch) vs Eager] + overlays:
                with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0"}):
                    eager_mdl, _, _ = load_inkling_text_checkpoint(
                        ckpt_dir, device="cpu", dtype=dt, local_files_only=True, require_causal_conv1d=False
                    )
                with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "1", "PORTIA_PIN_COMPRESSED_GPU": "force"}):
                    lazy_mdl, _, _ = load_inkling_text_checkpoint(
                        ckpt_dir, device="cpu", dtype=dt, local_files_only=True, require_causal_conv1d=False
                    )

                x_toks = torch.randn((2, 64), generator=gen, dtype=dt)
                idx_toks = torch.tensor([[7, 2], [5, 0]], dtype=torch.long)
                w_toks = torch.softmax(torch.randn((2, 2), generator=gen, dtype=torch.float32), dim=-1).to(dt)
                ov_gu = torch.randn((64, 64), generator=gen, dtype=dt)
                ov_dn = torch.randn((64, 32), generator=gen, dtype=dt)

                for l_idx in (0, 2):  # L0 = NVFP4, L2 = MXFP8
                    e_exp = eager_mdl.model.layers[l_idx].mlp.experts
                    l_exp = lazy_mdl.model.layers[l_idx].mlp.experts
                    assert l_exp.is_pinned
                    # Overlay expert 2 (gate_up) and expert 5 (down), leaving experts 7 & 0 on pure Triton dequant:
                    l_exp.set_expert_gate_up_overlay(2, ov_gu)
                    e_exp.gate_up_proj.data[2].copy_(ov_gu)
                    l_exp.set_expert_down_overlay(5, ov_dn)
                    e_exp.down_proj.data[5].copy_(ov_dn)

                    with torch.no_grad():
                        with patch.dict(os.environ, {"PORTIA_TRITON_CPU_INTERPRET": "0"}):
                            ctrl_out = l_exp.forward(x_toks, idx_toks, w_toks)
                        eag_out = e_exp(x_toks, idx_toks, w_toks)

                        with (
                            patch.dict(os.environ, {"PORTIA_TRITON_CPU_INTERPRET": "1"}),
                            patch.object(
                                le,
                                "_index_select_dim0",
                                side_effect=AssertionError("unexpected _index_select_dim0 on Triton path"),
                            ),
                            patch.object(
                                le.MmapLazyCompressedExperts,
                                "_decode_compressed_slabs",
                                side_effect=AssertionError("unexpected _decode_compressed_slabs on Triton path"),
                            ),
                        ):
                            wit_out = l_exp.forward(x_toks, idx_toks, w_toks)

                    assert float((wit_out.float() - ctrl_out.float()).abs().max().item()) == 0.0
                    assert float((wit_out.float() - eag_out.float()).abs().max().item()) == 0.0

                lazy_mdl._portia_lazy_shard_pool.close()
                print("TRITON_GATHER_DEQUANT_PARITY_OK")
                """
            )

            env = dict(os.environ)
            env["PYTHONPATH"] = str(SCRIPTS_DIR) + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
            env["TRITON_INTERPRET"] = "1"
            env["PORTIA_TRITON_CPU_INTERPRET"] = "1"
            env["PORTIA_REQUIRE_CAUSAL_CONV1D"] = "0"
            proc = subprocess.run(
                [sys.executable, "-c", child_code, str(ckpt_dir)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            self.assertIn("TRITON_GATHER_DEQUANT_PARITY_OK", proc.stdout)

    def test_t4_15gib_auto_pins_core_loop_and_respects_vram_floor_mb(self) -> None:
        """[Fix 1]: On a `15 GiB` T4 (`~11.26 GiB` free VRAM post-trunk), `PORTIA_PIN_COMPRESSED_GPU=1|auto`
        automatically pins Core Loop slabs down to `PORTIA_PIN_VRAM_FLOOR_MB` (`4.5 GiB` default) and clamps
        the residual LRU safely instead of falling off the `11.5 GiB -> 7.77 GiB` LRU cliff."""
        gib = 1024**3
        mib = 1024**2

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PORTIA_PIN_VRAM_FLOOR_MB", None)
            self.assertEqual(resolve_pin_vram_floor_bytes(), int(4.5 * gib))
        with patch.dict(os.environ, {"PORTIA_PIN_VRAM_FLOOR_MB": "3584"}):
            self.assertEqual(resolve_pin_vram_floor_bytes(), 3584 * mib)
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.mem_get_info", return_value=(int(5.1 * gib), int(15.0 * gib))),
                patch.dict(os.environ, {"PORTIA_PIN_COMPRESSED_GPU": "auto"}),
            ):
                # floor (3.5 GiB) + 1.5 GiB = 5.0 GiB <= 5.1 GiB -> True
                self.assertTrue(should_pin_compressed_experts_on_gpu("cuda:0"))
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.mem_get_info", return_value=(int(4.8 * gib), int(15.0 * gib))),
                patch.dict(os.environ, {"PORTIA_PIN_COMPRESSED_GPU": "auto"}),
            ):
                self.assertFalse(should_pin_compressed_experts_on_gpu("cuda:0"))
                self.assertEqual(clamp_pinned_lazy_expert_cache_bytes(8 * gib, "cuda:0"), int(4.8 * gib) - 3584 * mib)

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_t4_15g"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(
                ckpt_dir,
                n_routed_experts=12,
                num_experts_per_tok=4,
                num_hidden_layers=6,
                loop_layer_index_start=2,
                loop_layer_index_end=4,
                nvfp4_layers=(0, 1, 2, 3),
                mxfp8_layers=(4, 5),
            )
            with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            # Simulated `14.58 GiB` / `15 GiB` T4 (`11.26 GiB` free post-trunk; default `7.77 GiB` requested LRU):
            t4_default_floor_trace = iter(
                [
                    (int(11.26 * gib), int(14.58 * gib)),  # initial `should_pin_compressed_experts_on_gpu` (>= 6.0 GiB)
                    (int(11.26 * gib), int(14.58 * gib)),  # L2 (Core Loop, > 4.5 GiB -> pins)
                    (int(5.60 * gib), int(14.58 * gib)),   # L3 (Core Loop, > 4.5 GiB -> pins)
                    (int(4.50 * gib), int(14.58 * gib)),   # L0 (<= 4.5 GiB floor -> stays unpinned)
                    (int(4.50 * gib), int(14.58 * gib)),   # L1 (<= 4.5 GiB floor -> stays unpinned)
                    (int(4.50 * gib), int(14.58 * gib)),   # L4 (<= 4.5 GiB floor -> stays unpinned)
                    (int(4.50 * gib), int(14.58 * gib)),   # L5 (<= 4.5 GiB floor -> stays unpinned)
                    (int(4.75 * gib), int(14.58 * gib)),   # post-pin clamp (4.75 - 4.50 = 0.25 GiB instead of 7.77 GiB!)
                ]
            )
            with (
                patch("worker_common.lazy_experts._query_device_vram_bytes", side_effect=lambda _d: next(t4_default_floor_trace)),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "auto",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "7956",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                os.environ.pop("PORTIA_PIN_VRAM_FLOOR_MB", None)
                t4_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )
            try:
                self.assertEqual([t4_mdl.model.layers[i].mlp.experts.is_pinned for i in range(6)], [False, False, True, True, False, False])
                self.assertEqual(t4_mdl._portia_lazy_lru_cache.max_bytes, int(4.75 * gib) - int(4.5 * gib))
                toks = torch.tensor([[8, 17, 33, 61, 95, 140]], dtype=torch.long)
                with torch.no_grad():
                    e_out = run_48_visit_pass(eager_mdl, toks).logits
                    t_out = run_48_visit_pass(t4_mdl, toks).logits
                    assert e_out is not None and t_out is not None
                    self.assertEqual(float((t_out.float() - e_out.float()).abs().max().item()), 0.0)
            finally:
                t4_mdl._portia_lazy_shard_pool.close()

            # Lowering `PORTIA_PIN_VRAM_FLOOR_MB=3584` (3.5 GiB) lets L0 also pin at 4.50 GiB (> 3.5 GiB):
            t4_custom_floor_trace = iter(
                [
                    (int(11.26 * gib), int(14.58 * gib)),
                    (int(11.26 * gib), int(14.58 * gib)),  # L2 (> 3.5 GiB -> pins)
                    (int(5.60 * gib), int(14.58 * gib)),   # L3 (> 3.5 GiB -> pins)
                    (int(4.50 * gib), int(14.58 * gib)),   # L0 (4.50 > 3.5 GiB -> pins!)
                    (int(3.50 * gib), int(14.58 * gib)),   # L1 (<= 3.5 GiB -> unpinned)
                    (int(3.50 * gib), int(14.58 * gib)),   # L4 (<= 3.5 GiB -> unpinned)
                    (int(3.50 * gib), int(14.58 * gib)),   # L5 (<= 3.5 GiB -> unpinned)
                    (int(3.50 * gib), int(14.58 * gib)),   # post-pin clamp -> 0
                ]
            )
            with (
                patch("worker_common.lazy_experts._query_device_vram_bytes", side_effect=lambda _d: next(t4_custom_floor_trace)),
                patch.dict(
                    os.environ,
                    {
                        "PORTIA_LAZY_EXPERTS": "1",
                        "PORTIA_PIN_COMPRESSED_GPU": "auto",
                        "PORTIA_PIN_VRAM_FLOOR_MB": "3584",
                        "PORTIA_EXPERT_GPU_CACHE_MB": "7956",
                        "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                    },
                ),
            ):
                t4_low_floor_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )
            try:
                self.assertEqual([t4_low_floor_mdl.model.layers[i].mlp.experts.is_pinned for i in range(6)], [True, False, True, True, False, False])
                self.assertEqual(t4_low_floor_mdl._portia_lazy_lru_cache.max_bytes, 0)
            finally:
                t4_low_floor_mdl._portia_lazy_shard_pool.close()

    def test_unpinned_cpu_compressed_slab_cache_single_index_select_and_pin_cleanup(self) -> None:
        """[Fix 2]: Unpinned compressed (`nvfp4`/`mxfp8`) layers lazily cache compact CPU slabs by default
        (`PORTIA_CACHE_UNPINNED_SLABS_CPU=1`), gather expert tiles via single `_index_select_dim0` calls with
        `0` `PySafeSlice` `get_slice` calls and `0.0` BF16 bit-drift, and release `_cpu_*` slabs if later pinned."""
        from worker_common import lazy_experts as le

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PORTIA_CACHE_UNPINNED_SLABS_CPU", None)
            self.assertTrue(should_cache_unpinned_slabs_on_cpu())
        with patch.dict(os.environ, {"PORTIA_CACHE_UNPINNED_SLABS_CPU": "0"}):
            self.assertFalse(should_cache_unpinned_slabs_on_cpu())

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_cpu_slab_cache"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=24, num_experts_per_tok=4)

            with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "0",
                    "PORTIA_CACHE_UNPINNED_SLABS_CPU": "0",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                ctrl_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "0",
                    "PORTIA_CACHE_UNPINNED_SLABS_CPU": "1",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                wit_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            try:
                # Slabs start lazily unpopulated at mount time:
                for l_idx in range(3):
                    exp_w: MmapLazyCompressedExperts = wit_mdl.model.layers[l_idx].mlp.experts
                    self.assertFalse(exp_w.is_pinned)
                    self.assertIsNone(exp_w._cpu_w13)
                    self.assertIsNone(exp_w._cpu_w2)

                orig_get_tensor = MmapShardHandlePool.get_tensor
                orig_idx_sel = le._index_select_dim0
                get_tensor_calls = 0
                idx_sel_calls = 0

                def _count_get_tensor(pool_self: MmapShardHandlePool, shard_path: Path, key: str) -> torch.Tensor:
                    nonlocal get_tensor_calls
                    get_tensor_calls += 1
                    return orig_get_tensor(pool_self, shard_path, key)

                def _count_idx_sel(slab: torch.Tensor, idx_t: torch.Tensor) -> torch.Tensor:
                    nonlocal idx_sel_calls
                    idx_sel_calls += 1
                    return orig_idx_sel(slab, idx_t)

                toks = torch.tensor([[3, 14, 29, 51, 77, 104, 139, 168, 195, 221, 12, 66]], dtype=torch.long)
                dec = torch.tensor([[81]], dtype=torch.long)

                with torch.no_grad():
                    with patch.dict(os.environ, {"PORTIA_CACHE_UNPINNED_SLABS_CPU": "0"}):
                        c_pre = run_48_visit_pass(ctrl_mdl, toks, use_cache=True)
                        c_dec = run_48_visit_pass(ctrl_mdl, dec, cache=c_pre.cache, use_cache=True)
                    e_pre = run_48_visit_pass(eager_mdl, toks, use_cache=True)
                    e_dec = run_48_visit_pass(eager_mdl, dec, cache=e_pre.cache, use_cache=True)

                    wit_pool: MmapShardHandlePool = wit_mdl._portia_lazy_shard_pool
                    with (
                        patch.dict(os.environ, {"PORTIA_CACHE_UNPINNED_SLABS_CPU": "1"}),
                        patch.object(wit_pool, "get_slice", side_effect=AssertionError("unexpected get_slice with CPU slab cache")),
                        patch.object(MmapShardHandlePool, "get_tensor", _count_get_tensor),
                        patch.object(le, "_index_select_dim0", _count_idx_sel),
                    ):
                        w_pre = run_48_visit_pass(wit_mdl, toks, use_cache=True)
                        tensor_loads_after_pre = get_tensor_calls
                        # 3 layers * 4 compressed slabs (w13, w13_scale, w2, w2_scale) = 12 one-time get_tensor calls:
                        self.assertEqual(tensor_loads_after_pre, 12)
                        self.assertGreater(idx_sel_calls, 0)
                        w_dec = run_48_visit_pass(wit_mdl, dec, cache=w_pre.cache, use_cache=True)
                        # Decode reuses cached CPU slabs with 0 additional get_tensor loads:
                        self.assertEqual(get_tensor_calls, 12)

                assert w_pre.logits is not None and c_pre.logits is not None and e_pre.logits is not None
                assert w_dec.logits is not None and c_dec.logits is not None and e_dec.logits is not None
                self.assertEqual(float((w_pre.logits.float() - c_pre.logits.float()).abs().max().item()), 0.0)
                self.assertEqual(float((w_pre.logits.float() - e_pre.logits.float()).abs().max().item()), 0.0)
                self.assertEqual(float((w_dec.logits.float() - c_dec.logits.float()).abs().max().item()), 0.0)
                self.assertEqual(float((w_dec.logits.float() - e_dec.logits.float()).abs().max().item()), 0.0)

                # Pinning a previously CPU-slab-cached layer clears `_cpu_*` slabs immediately:
                for l_idx in (0, 2):
                    exp_w = wit_mdl.model.layers[l_idx].mlp.experts
                    self.assertIsNotNone(exp_w._cpu_w13)
                    self.assertIsNotNone(exp_w._cpu_w13_scale)
                    self.assertIsNotNone(exp_w._cpu_w2)
                    self.assertIsNotNone(exp_w._cpu_w2_scale)
                    self.assertTrue(exp_w._try_pin_compressed_slabs())
                    self.assertTrue(exp_w.is_pinned)
                    self.assertIsNone(exp_w._cpu_w13)
                    self.assertIsNone(exp_w._cpu_w13_scale)
                    self.assertIsNone(exp_w._cpu_w2)
                    self.assertIsNone(exp_w._cpu_w2_scale)
            finally:
                ctrl_mdl._portia_lazy_shard_pool.close()
                wit_mdl._portia_lazy_shard_pool.close()

    def test_wide_prefill_miss_storm_streams_16_expert_tiles_with_zero_lru_thrash(self) -> None:
        """[Fix 3]: When an unpinned layer forward misses `M > 16` unique experts whose total dequantized bytes
        exceed `self._cache.max_bytes` (or `max_bytes <= 0`), `forward` evaluates `16`-expert streaming chunks
        with `0` `LazyExpertLruCache.put` calls, `0` evictions of warm cached experts, and `0.0` BF16 bit-drift
        across both `_grouped_mm` and per-expert `torch.mm` (SM 7.5 T4) paths."""
        import builtins

        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_wide_miss_36exp"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=36, num_experts_per_tok=4)

            with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "0",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "1",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                lazy_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            try:
                lru: LazyExpertLruCache = lazy_mdl._portia_lazy_lru_cache
                exp0: MmapLazyCompressedExperts = lazy_mdl.model.layers[0].mlp.experts
                single_bytes = exp0._single_expert_dequant_bytes()
                self.assertEqual(single_bytes, 3 * 64 * 32 * 2)

                g = torch.Generator(device="cpu").manual_seed(20261209)
                x_wide = torch.randn((20, 64), generator=g, dtype=torch.bfloat16)
                idx_wide = (torch.arange(80, dtype=torch.long) % 36).reshape(20, 4)
                idx_wide[17, 2] = -1  # exercise out-of-range sentinel handling
                w_wide = torch.softmax(torch.randn((20, 4), generator=g, dtype=torch.float32), dim=-1).to(torch.bfloat16)
                ov_gu = torch.randn((64, 64), generator=g, dtype=torch.bfloat16)
                ov_dn = torch.randn((64, 32), generator=g, dtype=torch.bfloat16)

                for l_idx in (0, 2):  # L0 = NVFP4, L2 = MXFP8
                    e_exp = eager_mdl.model.layers[l_idx].mlp.experts
                    l_exp: MmapLazyCompressedExperts = lazy_mdl.model.layers[l_idx].mlp.experts

                    # Budget holds 8 experts (96 KiB), whereas wide prefill misses 32 experts (> 16 and > 8):
                    lru.clear()
                    lru.set_max_bytes(8 * single_bytes)
                    lru.hits = lru.misses = lru.evictions = 0

                    # Pre-warm 4 hot experts (0..3) via a narrow 1-token decode forward (4 <= 16 -> populates LRU):
                    x_warm = x_wide[:1]
                    idx_warm = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
                    w_warm = w_wide[:1]
                    with torch.no_grad():
                        warm_lazy = l_exp.forward(x_warm, idx_warm, w_warm)
                        warm_eager = e_exp(x_warm, idx_warm, w_warm)
                    self.assertEqual(float((warm_lazy.float() - warm_eager.float()).abs().max().item()), 0.0)
                    self.assertEqual(len(lru), 4)
                    self.assertEqual(lru.evictions, 0)

                    # Mount partial overlay (expert 5 gate_up) + full overlay (expert 20 gate_up & down):
                    l_exp.set_expert_gate_up_overlay(5, ov_gu)
                    e_exp.gate_up_proj.data[5].copy_(ov_gu)
                    l_exp.set_expert_gate_up_overlay(20, ov_gu)
                    l_exp.set_expert_down_overlay(20, ov_dn)
                    e_exp.gate_up_proj.data[20].copy_(ov_gu)
                    e_exp.down_proj.data[20].copy_(ov_dn)

                    real_hasattr = builtins.hasattr
                    with (
                        patch.object(
                            LazyExpertLruCache,
                            "put",
                            side_effect=AssertionError("unexpected LRU put during wide-prefill miss storm"),
                        ),
                        torch.no_grad(),
                    ):
                        eager_out = e_exp(x_wide, idx_wide, w_wide)
                        gmm_out = l_exp.forward(x_wide, idx_wide, w_wide)
                        with patch(
                            "builtins.hasattr",
                            side_effect=lambda obj, name: (
                                False if (obj is torch and name == "_grouped_mm") else real_hasattr(obj, name)
                            ),
                        ):
                            mm_out = l_exp.forward(x_wide, idx_wide, w_wide)

                        # Warm 4 experts survived two 36-expert wide-prefill storms with 0 evictions:
                        self.assertEqual(lru.evictions, 0)
                        self.assertEqual(len(lru), 4)
                        self.assertGreaterEqual(lru.hits, 8)

                        # Also verify `max_bytes == 0` wide-miss streaming bypass:
                        lru.set_max_bytes(0)
                        zero_cap_out = l_exp.forward(x_wide, idx_wide, w_wide)

                    self.assertEqual(float((gmm_out.float() - eager_out.float()).abs().max().item()), 0.0)
                    self.assertEqual(float((mm_out.float() - eager_out.float()).abs().max().item()), 0.0)
                    self.assertEqual(float((zero_cap_out.float() - eager_out.float()).abs().max().item()), 0.0)
            finally:
                lazy_mdl._portia_lazy_shard_pool.close()

    def test_pinned_batched_decode_b3_to_b16_uses_bmm_slice_without_full_expert_sweep(self) -> None:
        """Regression for `n_tokens <= _BMM_TOKEN_CHUNK` (`B = 4, 8, 16` with `top_k = 8`):
        pinned decode batches must take `_forward_pinned_bmm_slice` (`0` full-layer `_accumulate_grouped_mm_tile`
        sweeps across all experts) while wide prefills (`n_tokens = 20 > 16`) still use tiled `_grouped_mm`."""
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td) / "ckpt_bmm_batch8"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=36, num_experts_per_tok=8)

            with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                eager_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )
            with patch.dict(
                os.environ,
                {
                    "PORTIA_LAZY_EXPERTS": "1",
                    "PORTIA_PIN_COMPRESSED_GPU": "force",
                    "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                    "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                },
            ):
                pinned_mdl, _, _ = load_inkling_text_checkpoint(
                    ckpt_dir, device="cpu", dtype=torch.bfloat16, local_files_only=True, require_causal_conv1d=False
                )

            try:
                p_exp: MmapLazyCompressedExperts = pinned_mdl.model.layers[0].mlp.experts
                e_exp = eager_mdl.model.layers[0].mlp.experts
                self.assertTrue(p_exp.is_pinned)

                for b_toks in (4, 8, 16):
                    x_b = torch.randn(b_toks, p_exp.hidden_dim, dtype=torch.bfloat16)
                    idx_b = torch.randint(0, 36, (b_toks, 8), dtype=torch.long)
                    w_b = torch.softmax(torch.randn(b_toks, 8), dim=-1).to(torch.bfloat16)
                    with (
                        patch.object(
                            MmapLazyCompressedExperts,
                            "_accumulate_grouped_mm_tile",
                            side_effect=AssertionError(f"unexpected full-expert tile sweep at B={b_toks}"),
                        ),
                        torch.no_grad(),
                    ):
                        out_p = p_exp.forward(x_b, idx_b, w_b)
                        out_e = e_exp(x_b, idx_b, w_b)
                    self.assertEqual(float((out_p.float() - out_e.float()).abs().max().item()), 0.0)
            finally:
                pinned_mdl._portia_lazy_shard_pool.close()

    def test_triton_fused_in_sram_nvfp4_and_mxfp8_moe_zero_dequant_dram_and_parity(self) -> None:
        """[Witness vs Control]: Under `PORTIA_TRITON_CPU_INTERPRET=1` (`TRITON_INTERPRET=1`), verify:
        1. Direct `fused_{nvfp4,mxfp8}_{gate_up_swiglu,down_proj}` parity (`atol=1e-2, rtol=1e-2` in BF16 and
           `< 1e-5` in FP32) across `INTERLEAVE=True` & `False`, multi-tile `K` (`D=288`) & `I` (`I=288`) tails,
           `B = 1, 4, 8`, `-1` invalid expert sentinels, softcapped `(4.0, 25.0)` SwiGLU, and uncapped `SiLU` (`None`).
        2. Pinned `MmapLazyCompressedExperts.forward` without overlays executes the fused in-SRAM path with
           `0` calls to `_dequantize_proj_tensor` (`0` BF16 weight tensors materialized in DRAM), falls back cleanly
           when overlays are active, and resumes `0`-DRAM-dequant execution once `clear_overlays()` runs."""
        import subprocess
        import torch.nn.functional as F
        from worker_common.inkling_loop_pass import (
            HAS_TRITON,
            can_use_triton_fused_moe,
            fused_mxfp8_down_proj,
            fused_mxfp8_gate_up_swiglu,
            fused_nvfp4_down_proj,
            fused_nvfp4_gate_up_swiglu,
            patch_inkling_fast_norms_and_gates,
        )
        from worker_common.inkling_loop_pass.triton_dequant import triton as _triton_mod
        from worker_common import lazy_experts as le

        if not HAS_TRITON:
            self.skipTest("triton is not installed")

        # Triton 3.9 decorates `@triton.jit` stdlib helpers (`tl.cdiv`, `_triton_tanh_f32`) as `InterpretedFunction`
        # only when `TRITON_INTERPRET=1` is set prior to `import triton`; re-enter cleanly if unset in parent runner.
        if not bool(getattr(getattr(_triton_mod, "knobs", None), "runtime", None) and _triton_mod.knobs.runtime.interpret):
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SCRIPTS_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["TRITON_INTERPRET"] = "1"
            env["PORTIA_TRITON_CPU_INTERPRET"] = "1"
            env["PORTIA_REQUIRE_CAUSAL_CONV1D"] = "0"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "tests.inkling.lazy_experts.test_lazy_compressed_experts.TestMmapLazyCompressedExperts."
                    "test_triton_fused_in_sram_nvfp4_and_mxfp8_moe_zero_dequant_dram_and_parity",
                ],
                cwd=str(SCRIPTS_DIR),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            return

        cpu_dev = torch.device("cpu")
        with patch.dict(os.environ, {"PORTIA_TRITON_CPU_INTERPRET": "0"}):
            self.assertFalse(can_use_triton_fused_moe(cpu_dev, torch.bfloat16))

        with patch.dict(os.environ, {"PORTIA_TRITON_CPU_INTERPRET": "1", "TRITON_INTERPRET": "1"}):
            self.assertTrue(can_use_triton_fused_moe(cpu_dev, torch.bfloat16))
            self.assertTrue(can_use_triton_fused_moe(cpu_dev, torch.float32))

            gen = torch.Generator(device="cpu").manual_seed(20261209)
            e2m1_16 = torch.tensor(le.E2M1_VALUES, dtype=torch.float32)
            byte_codes = torch.arange(256)
            e2m1_byte_lut = torch.stack((e2m1_16[byte_codes & 0xF], e2m1_16[byte_codes >> 4]), dim=-1)

            def _py_deq_nvfp4(
                w_u8: torch.Tensor, s_f8: torch.Tensor, fac: torch.Tensor, idx: torch.Tensor, dt: torch.dtype, inter: bool
            ) -> torch.Tensor:
                m_sz, rows, c_h = int(idx.numel()), int(w_u8.shape[1]), int(w_u8.shape[2])
                w_sub = w_u8.index_select(0, idx).long()
                s_sub = le._index_select_dim0(s_f8, idx).to(dt).float()
                f_sub = fac.index_select(0, idx)
                out = (e2m1_byte_lut[w_sub].view(*s_sub.shape, 16) * s_sub[..., None] * f_sub[:, None, None, None]).reshape(
                    m_sz, rows, 2 * c_h
                ).to(dt)
                return le._deinterleave_w13_dim1(out) if inter else out

            def _py_deq_mxfp8(
                w_f8: torch.Tensor, s_u8: torch.Tensor, idx: torch.Tensor, dt: torch.dtype, inter: bool
            ) -> torch.Tensor:
                m_sz, rows, cols = int(idx.numel()), int(w_f8.shape[1]), int(w_f8.shape[2])
                w_sub = le._index_select_dim0(w_f8, idx).to(dt).float()
                s_sub = s_u8.index_select(0, idx).to(dt).float()
                out = (w_sub.view(*s_sub.shape, 32) * torch.exp2(s_sub - 127.0)[..., None]).reshape(m_sz, rows, cols).to(dt)
                return le._deinterleave_w13_dim1(out) if inter else out

            # 1. Direct kernel verification across FP32 (< 1e-5) & BF16 (<= 1e-2), INTERLEAVE={False, True},
            #    softcapped (4.0, 25.0) & standard SiLU (None, None), B={1, 4, 8}, and multi-tile K (D=288) & I (I=288):
            cases = [
                (64, 32, 1, 2, (4.0, 25.0)),
                (64, 32, 4, 2, (4.0, 25.0)),
                (64, 32, 8, 2, (4.0, 25.0)),
                (64, 32, 4, 2, (None, None)),
                (288, 32, 1, 2, (4.0, 25.0)),
                (32, 288, 1, 2, (4.0, 25.0)),
            ]
            n_exp = 8
            for dt in (torch.float32, torch.bfloat16):
                fp8_256 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(dt).float().contiguous()
                exp2_256 = torch.exp2(torch.arange(256, dtype=torch.uint8).to(dt).float() - 127.0).contiguous()

                for d_dim, i_dim, b_toks, top_k, (g_cap, u_cap) in cases:
                    x_in = torch.randn((b_toks, d_dim), generator=gen, dtype=dt) * 0.5
                    raw_idx = torch.randint(0, n_exp, (b_toks, top_k), generator=gen, dtype=torch.long)
                    raw_idx[0, -1] = -1
                    if b_toks >= 4:
                        raw_idx[b_toks - 1, 0] = -1
                    flat_idx = raw_idx.reshape(-1)
                    valid = (flat_idx >= 0) & (flat_idx < n_exp)
                    safe_idx = flat_idx.clamp(0, n_exp - 1)
                    top_w = torch.softmax(torch.randn((b_toks, top_k), generator=gen, dtype=torch.float32), dim=-1).to(dt)
                    scaled_w = (top_w.reshape(-1).float() * valid.float()).contiguous()

                    w13_4 = torch.randint(0, 256, (n_exp, 2 * i_dim, d_dim // 2), generator=gen, dtype=torch.uint8)
                    s13_4 = (torch.randn((n_exp, 2 * i_dim, d_dim // 16), generator=gen).clamp(-3.0, 3.0) * 0.25).to(
                        torch.float8_e4m3fn
                    )
                    fac13 = (
                        torch.linspace(0.65, 2.15, n_exp, dtype=torch.float32).to(dt).float()
                        / torch.tensor([2687.1235], dtype=torch.float32).to(dt).float()
                    ).contiguous()
                    w2_4 = torch.randint(0, 256, (n_exp, d_dim, i_dim // 2), generator=gen, dtype=torch.uint8)
                    s2_4 = (torch.randn((n_exp, d_dim, i_dim // 16), generator=gen).clamp(-3.0, 3.0) * 0.25).to(
                        torch.float8_e4m3fn
                    )
                    fac2 = (
                        torch.linspace(0.55, 1.95, n_exp, dtype=torch.float32).to(dt).float()
                        / torch.tensor([2687.1235], dtype=torch.float32).to(dt).float()
                    ).contiguous()

                    w13_8 = (torch.randn((n_exp, 2 * i_dim, d_dim), generator=gen).clamp(-3.0, 3.0) * 0.25).to(
                        torch.float8_e4m3fn
                    )
                    s13_8 = torch.randint(123, 128, (n_exp, 2 * i_dim, d_dim // 32), generator=gen, dtype=torch.uint8)
                    w2_8 = (torch.randn((n_exp, d_dim, i_dim), generator=gen).clamp(-3.0, 3.0) * 0.25).to(
                        torch.float8_e4m3fn
                    )
                    s2_8 = torch.randint(123, 128, (n_exp, d_dim, i_dim // 32), generator=gen, dtype=torch.uint8)

                    x_rep = x_in.unsqueeze(1).expand(b_toks, top_k, d_dim).reshape(b_toks * top_k, 1, d_dim)

                    def _ref_bmm(gu_w: torch.Tensor, dn_w: torch.Tensor) -> torch.Tensor:
                        gu = torch.bmm(x_rep, gu_w.transpose(1, 2)).squeeze(1)
                        g, u = gu.chunk(2, dim=-1)
                        gf, uf = g.float(), u.float()
                        if g_cap is not None and u_cap is not None:
                            act_ref = ((torch.tanh(gf / g_cap) * g_cap) * torch.sigmoid(gf) * (torch.tanh(uf / u_cap) * u_cap)).to(dt)
                        else:
                            act_ref = (F.silu(gf) * uf).to(dt)
                        dn = torch.bmm(act_ref.unsqueeze(1), dn_w.transpose(1, 2)).squeeze(1)
                        return (dn.float() * scaled_w.unsqueeze(1)).view(b_toks, top_k, d_dim).sum(dim=1).to(dt)

                    dn_ref4 = _py_deq_nvfp4(w2_4, s2_4, fac2, safe_idx, dt, False)
                    dn_ref8 = _py_deq_mxfp8(w2_8, s2_8, safe_idx, dt, False)
                    for interleave in (False, True):
                        ref4 = _ref_bmm(_py_deq_nvfp4(w13_4, s13_4, fac13, safe_idx, dt, interleave), dn_ref4)
                        act4 = fused_nvfp4_gate_up_swiglu(
                            x_in, safe_idx, valid, w13_4, s13_4, fac13, e2m1_16, fp8_256,
                            top_k=top_k, interleave=interleave, gate_cap=g_cap, up_cap=u_cap, compute_dtype=dt,
                        )
                        self.assertEqual(float(act4[~valid].float().abs().max().item()), 0.0)
                        dw4 = fused_nvfp4_down_proj(
                            act4, safe_idx, valid, scaled_w, w2_4, s2_4, fac2, e2m1_16, fp8_256
                        )
                        self.assertEqual(float(dw4[~valid].abs().max().item()), 0.0)
                        wit4 = dw4.view(b_toks, top_k, d_dim).sum(dim=1).to(dt)

                        ref8 = _ref_bmm(_py_deq_mxfp8(w13_8, s13_8, safe_idx, dt, interleave), dn_ref8)
                        act8 = fused_mxfp8_gate_up_swiglu(
                            x_in, safe_idx, valid, w13_8, s13_8, fp8_256, exp2_256,
                            top_k=top_k, interleave=interleave, gate_cap=g_cap, up_cap=u_cap, compute_dtype=dt,
                        )
                        self.assertEqual(float(act8[~valid].float().abs().max().item()), 0.0)
                        dw8 = fused_mxfp8_down_proj(
                            act8, safe_idx, valid, scaled_w, w2_8, s2_8, fp8_256, exp2_256
                        )
                        self.assertEqual(float(dw8[~valid].abs().max().item()), 0.0)
                        wit8 = dw8.view(b_toks, top_k, d_dim).sum(dim=1).to(dt)

                        if dt == torch.float32:
                            self.assertLess(float((wit4 - ref4).abs().max().item()), 1e-5)
                            self.assertLess(float((wit8 - ref8).abs().max().item()), 1e-5)
                        else:
                            torch.testing.assert_close(wit4, ref4, atol=1e-2, rtol=1e-2)
                            torch.testing.assert_close(wit8, ref8, atol=1e-2, rtol=1e-2)

            # 2. End-to-end MmapLazyCompressedExperts.forward: 0 `_dequantize_proj_tensor` calls without overlays,
            #    parity vs eager `Inkling2LoopDequantizeExperts` & unfused bmm across B = 1, 4, 8 in BF16 & FP32,
            #    and clean fallback when overlays are mounted:
            with tempfile.TemporaryDirectory() as td:
                ckpt_dir = Path(td) / "ckpt_fused_moe"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                _write_synthetic_tml_checkpoint(ckpt_dir, n_routed_experts=12, num_experts_per_tok=2)

                for dt in (torch.bfloat16, torch.float32):
                    with patch.dict(os.environ, {"PORTIA_LAZY_EXPERTS": "0", "PORTIA_REQUIRE_CAUSAL_CONV1D": "0"}):
                        eager_mdl, _, _ = load_inkling_text_checkpoint(
                            ckpt_dir, device="cpu", dtype=dt, local_files_only=True, require_causal_conv1d=False
                        )
                    with patch.dict(
                        os.environ,
                        {
                            "PORTIA_LAZY_EXPERTS": "1",
                            "PORTIA_PIN_COMPRESSED_GPU": "force",
                            "PORTIA_EXPERT_GPU_CACHE_MB": "0",
                            "PORTIA_REQUIRE_CAUSAL_CONV1D": "0",
                        },
                    ):
                        pinned_mdl, _, _ = load_inkling_text_checkpoint(
                            ckpt_dir, device="cpu", dtype=dt, local_files_only=True, require_causal_conv1d=False
                        )

                    fast_handle = patch_inkling_fast_norms_and_gates(pinned_mdl)
                    try:
                        for l_idx in (0, 2):  # L0 = NVFP4, L2 = MXFP8
                            e_exp = eager_mdl.model.layers[l_idx].mlp.experts
                            p_exp: MmapLazyCompressedExperts = pinned_mdl.model.layers[l_idx].mlp.experts
                            self.assertTrue(p_exp.is_pinned)

                            for b_toks in (1, 4, 8):
                                x_b = torch.randn((b_toks, p_exp.hidden_dim), generator=gen, dtype=dt) * 0.5
                                idx_b = torch.randint(0, 12, (b_toks, 2), generator=gen, dtype=torch.long)
                                idx_b[0, 1] = -1
                                w_b = torch.softmax(
                                    torch.randn((b_toks, 2), generator=gen, dtype=torch.float32), dim=-1
                                ).to(dt)

                                with torch.no_grad():
                                    e_out = e_exp(x_b, idx_b, w_b)
                                    with patch.dict(os.environ, {"PORTIA_TRITON_CPU_INTERPRET": "0"}):
                                        unfused_out = p_exp.forward(x_b, idx_b, w_b)

                                    dequant_calls = 0
                                    orig_deq = MmapLazyCompressedExperts._dequantize_proj_tensor

                                    def _spy_deq(self_e: MmapLazyCompressedExperts, *a: object, **kw: object) -> torch.Tensor:
                                        nonlocal dequant_calls
                                        dequant_calls += 1
                                        return orig_deq(self_e, *a, **kw)  # type: ignore[arg-type]

                                    with patch.object(MmapLazyCompressedExperts, "_dequantize_proj_tensor", _spy_deq):
                                        fused_out = p_exp.forward(x_b, idx_b, w_b)
                                    self.assertEqual(dequant_calls, 0, f"expected 0 DRAM dequant calls for layer {l_idx} B={b_toks}")

                                if dt == torch.float32:
                                    self.assertLess(float((fused_out - e_out).abs().max().item()), 1e-5)
                                    self.assertLess(float((fused_out - unfused_out).abs().max().item()), 1e-5)
                                else:
                                    torch.testing.assert_close(fused_out, e_out, atol=1e-2, rtol=1e-2)
                                    torch.testing.assert_close(fused_out, unfused_out, atol=1e-2, rtol=1e-2)

                            # Mounting an overlay falls back cleanly to `_dequantize_proj_tensor + torch.bmm`,
                            # and `clear_overlays()` immediately restores 0-DRAM-dequant fused execution:
                            ov_gu = torch.randn((64, 64), generator=gen, dtype=dt)
                            x_ov = torch.randn((1, 64), generator=gen, dtype=dt)
                            idx_ov = torch.tensor([[7, -1]], dtype=torch.long)
                            w_ov = torch.softmax(torch.randn((1, 2), generator=gen, dtype=torch.float32), dim=-1).to(dt)
                            p_exp.set_expert_gate_up_overlay(7, ov_gu)
                            e_exp.gate_up_proj.data[7].copy_(ov_gu)
                            with torch.no_grad():
                                ov_deq_calls = 0
                                orig_deq2 = MmapLazyCompressedExperts._dequantize_proj_tensor

                                def _spy_deq2(self_e: MmapLazyCompressedExperts, *a: object, **kw: object) -> torch.Tensor:
                                    nonlocal ov_deq_calls
                                    ov_deq_calls += 1
                                    return orig_deq2(self_e, *a, **kw)  # type: ignore[arg-type]

                                with patch.object(MmapLazyCompressedExperts, "_dequantize_proj_tensor", _spy_deq2):
                                    p_ov_out = p_exp.forward(x_ov, idx_ov, w_ov)
                                    e_ov_out = e_exp(x_ov, idx_ov, w_ov)
                                    self.assertEqual(ov_deq_calls, 2)
                                    self.assertEqual(float((p_ov_out.float() - e_ov_out.float()).abs().max().item()), 0.0)

                                    p_exp.clear_overlays()
                                    ov_deq_calls = 0
                                    _ = p_exp.forward(x_ov, idx_ov, w_ov)
                                    self.assertEqual(ov_deq_calls, 0)
                    finally:
                        fast_handle.unpatch()
                        pinned_mdl._portia_lazy_shard_pool.close()


if __name__ == "__main__":
    unittest.main()
