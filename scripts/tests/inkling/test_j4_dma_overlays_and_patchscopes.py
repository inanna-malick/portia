#!/usr/bin/env python3
"""Comprehensive J4 regression suite covering:
- `S2-2B` `[B_max, ceil(V/32)]` `PinnedGpuBitmaskBuffer` DMA ring, dtype/stopped guards, `GrammarCache` lock, & `D-10` NUL EOS
- `A2 P0-5` `_BoundedSlidingLayer` contiguous `[B, H_kv, W, D_h]` storage bound & `causal_conv1d` fail-closed guard
- `S3 P0-4` exact `Sigma_bg^-1`-orthogonal projector idempotence (`P^2 == P`), `d == 2304` pre-masking, & unified `lag4` cos
- `O(1)` `omit_kv=True` `.narrow` Global KV snapshots, pinned `Commit` checkpoints, & `D-05` `KL_H == 0.0` interior splice
- `S2-2E` explicit slot isolation, UTF-8 reset on rejection, `/lease/heartbeat`, soft-drain, `409` active-slot guard, & `BlobStore` pins
- Non-mutating per-slot `Stock`/`Sham`/`Patch` overlays, partial `ExoRole:*` `"Base"` fallback, `B_pad=(1,2,4,8,16)`, `effort=0`, D1 anchor telemetry, exact `sech^2(z/30)` DLA Jacobian, `< 1s` `probe_patchscopes_passes`, `0` upward `qwen_worker` imports, & `<= 8` `.py`/dir.
"""
from __future__ import annotations

import ast
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest import mock
import unittest

import httpx
from safetensors import safe_open
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    VisitStepSidecarBank,
    apply_qr_deflation,
    fit_ledoit_wolf,
    fit_symmetric_qr_deflator,
    handle_inkling_worker_request,
)
from inkling_worker.attention_kernels import pad_batch_bucket  # noqa: E402
from inkling_worker.batching import (  # noqa: E402
    BlobStore,
    GpuVisit41DeflationStepper,
    InklingHttpDaemon,
)
from inkling_worker.batching.blob_store import LARGE_DISK_BLOB_MAX_TOTAL_BYTES  # noqa: E402
import inkling_worker.batching.radix_siblings as radix_mod  # noqa: E402
import inkling_worker.deflation as deflation_mod  # noqa: E402
from inkling_worker.deflation import (  # noqa: E402
    EMPIRICAL_OUTLIER_COORDS,
    resolve_outlier_coords_for_dim,
)
from inkling_worker.engine import (  # noqa: E402
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL,
    TOK_MESSAGE_TOOL,
    TOK_MESSAGE_USER,
)
from inkling_worker.kv_snapshots import (  # noqa: E402
    TurnBoundarySnapshotStore,
    create_inkling_loop_cache,
)
from tests.inkling.fixtures import (  # noqa: E402
    fresh_mini_engine,
    kl_from_logits,
    max_cache_and_conv_diff,
    put_blob_checked,
    sample_cartridge_manifest,
)
from worker_common.grammar import (  # noqa: E402
    GrammarCache,
    PinnedGpuBitmaskBuffer,
    SYNTHETIC_LLG_EOS_TOKEN,
    _strip_reserved_special_tokens_json,
    build_ll_tokenizer,
)
import worker_common.inkling_loop_pass as loop_pass_mod  # noqa: E402
from worker_common.inkling_loop_pass import (  # noqa: E402
    _BoundedSlidingLayer,
    prepare_sync_free_inkling_cache,
    run_48_visit_pass,
    unwrap_inkling_text_backbone,
)


class InklingJ4DmaOverlaysAndPatchscopesTests(unittest.TestCase):
    def test_s2_2b_bitmask_dma_ring_dtype_stopped_guards_and_d10_nul_eos(self) -> None:
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

        _, hf_tok, engine = fresh_mini_engine()
        cache = GrammarCache(natural_vocab_limit=engine.natural_vocab_limit, max_entries=16, tokenizer=hf_tok, ll_tokenizer=engine.ll_tokenizer)

        # 1. Thread-safe concurrent `GrammarCache.acquire_matcher`:
        specs = [f'start: "tok_{i}"' for i in range(8)]

        def _acquire_and_check(idx: int) -> bool:
            m = cache.acquire_matcher(specs[idx % len(specs)])
            return m is not None and not m.is_error()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_acquire_and_check, range(32)))
        self.assertTrue(all(results))

        # 2. Multi-slot `[B_max, ceil(V/32)]` `PinnedGpuBitmaskBuffer` isolation + `bf16` + `is_stopped()` guards:
        raw_vocab_sz = int(engine.text_config.vocab_size)
        ring = PinnedGpuBitmaskBuffer(
            natural_vocab_limit=engine.natural_vocab_limit,
            vocab_size=raw_vocab_sz,
            device=engine.device,
            ll_tokenizer=engine.ll_tokenizer,
            max_slots=4,
        )
        m_alpha = cache.acquire_matcher('start: "a"')
        m_beta = cache.acquire_matcher('start: "b"')
        logits_0 = torch.zeros((raw_vocab_sz,), dtype=torch.float32, device=engine.device)
        logits_1_bf16 = torch.zeros((raw_vocab_sz,), dtype=torch.bfloat16, device=engine.device)
        ring.apply_matcher_mask_inplace(m_alpha, logits_0, slot_idx=0)
        row0_snapshot = ring._cpu_mask[0].clone()
        ring.apply_matcher_mask_inplace(m_beta, logits_1_bf16, slot_idx=1)
        # Filling `slot_idx=1` MUST NOT mutate `slot_idx=0`'s pinned row:
        self.assertTrue(torch.equal(ring._cpu_mask[0], row0_snapshot))
        self.assertFalse(torch.equal(ring._cpu_mask[0], ring._cpu_mask[1]))
        self.assertEqual(logits_1_bf16.dtype, torch.bfloat16)

        # Exhaust `m_alpha` to stopped/accepting state and verify `is_stopped()` empty-stop guard:
        tok_a = cache._resolve_ll_tokenizer().tokenize_bytes(b"a")
        self.assertTrue(m_alpha.consume_tokens(tok_a))
        if hasattr(m_alpha, "consume_token") and cache._resolve_ll_tokenizer().eos_token is not None:
            _ = m_alpha.consume_token(int(cache._resolve_ll_tokenizer().eos_token))
        logits_stopped = torch.ones((raw_vocab_sz,), dtype=torch.float32, device=engine.device)
        ring.apply_matcher_mask_inplace(
            m_alpha,
            logits_stopped,
            legal_stop_token_ids=(TOK_END_MESSAGE,),
            slot_idx=2,
        )
        self.assertEqual(float(logits_stopped[TOK_END_MESSAGE].item()), 1.0)
        if m_alpha.is_stopped():
            self.assertTrue(bool(torch.isneginf(logits_stopped[:199_998]).all().item()))

        # 3. `D-10` & `A2 P1-6`: NUL-guarded synthetic EOS, `< limit` hole filling, & dangling merge pruning:
        # Leave ID `4` as a deliberate hole `< limit` and include a merge referencing `>= limit`:
        vocab_holey = {"a": 0, "b": 1, "<": 2, "|": 3, "endoftext": 5, ">": 6}
        for idx, ch in enumerate('{"x":}', start=7):
            vocab_holey.setdefault(ch, idx)
        vocab_holey["ab"] = 14
        vocab_holey["<|reserved_hi|>"] = 20
        vocab_holey["<|endoftext|>"] = 21
        vocab_holey["a<|reserved_hi|>"] = 22
        tk = Tokenizer(
            models.BPE(
                vocab=vocab_holey,
                merges=[("a", "b"), ("a", "<|reserved_hi|>")],
            )
        )
        tk.pre_tokenizer = pre_tokenizers.ByteLevel()
        tk.decoder = decoders.ByteLevel()
        tk.add_special_tokens(
            [
                AddedToken("<|reserved_hi|>", special=True),
                AddedToken("<|endoftext|>", special=True),
            ]
        )
        sanitized_str = _strip_reserved_special_tokens_json(
            tk.to_str(),
            natural_vocab_limit=18,
            keep_eos_token_id=21,
        )
        sanitized_obj = json.loads(sanitized_str)
        v_map = sanitized_obj["model"]["vocab"]
        self.assertNotIn("<|endoftext|>", v_map)
        self.assertNotIn("<|reserved_hi|>", v_map)
        self.assertNotIn("a<|reserved_hi|>", v_map)
        self.assertEqual(v_map[SYNTHETIC_LLG_EOS_TOKEN], 21)
        # Hole at ID 4 (`< 18`) and holes `18..20` must be densely filled so IDs never shift:
        id_set = set(v_map.values())
        self.assertEqual(id_set, set(range(22)))
        # Dangling merge `("a", "<|reserved_hi|>")` must be pruned while `("a", "b")` survives:
        for mg in sanitized_obj["model"]["merges"]:
            parts = mg if isinstance(mg, list) else str(mg).split(" ")
            self.assertNotIn("<|reserved_hi|>", parts)

        # Literal `"<|endoftext|>"` inside a `.lark` grammar over `engine.ll_tokenizer` must NOT prematurely stop:
        lit_matcher = cache.acquire_matcher(r'start: "{\"marker\":\"<|endoftext|>\"}"')
        lit_codec_ids = engine.plain_codec.encode_plain('{"marker":"<|endoftext|>"}')
        self.assertTrue(lit_matcher.consume_tokens(lit_codec_ids))
        self.assertFalse(lit_matcher.is_error())
        self.assertTrue(lit_matcher.is_accepting())

    def test_a2_p0_5_bounded_sliding_layer_storage_cap_and_causal_conv1d_guard(self) -> None:
        _, _, engine = fresh_mini_engine()
        backbone = unwrap_inkling_text_backbone(engine.model)
        swa_w = int(backbone.text_config.sliding_window)
        self.assertEqual(swa_w, 8)

        cache = prepare_sync_free_inkling_cache(backbone.text_config, device=engine.device)
        long_seq = torch.randint(10, 120, (1, 40), dtype=torch.long, device=engine.device)
        with torch.no_grad():
            _ = run_48_visit_pass(
                backbone,
                long_seq,
                cache=cache,
                use_cache=True,
                prefill_chunk_size=0,
            )

        swa_checked = 0
        for layer in cache.layers:
            if getattr(layer, "is_sliding", False):
                self.assertIsInstance(layer, _BoundedSlidingLayer)
                self.assertFalse(layer.record_past)
                self.assertEqual(int(layer.keys.shape[-2]), swa_w - 1)
                expected_bytes = layer.keys.numel() * layer.keys.element_size()
                self.assertEqual(layer.keys.untyped_storage().size(), expected_bytes)
                self.assertEqual(layer.values.untyped_storage().size(), expected_bytes)
                swa_checked += 1
        self.assertEqual(swa_checked, 40)

        # Verify `PORTIA_REQUIRE_CAUSAL_CONV1D=1` fails closed when CUDA `causal_conv1d_fn` is absent:
        with (
            mock.patch("importlib.util.find_spec", return_value=None),
            mock.patch.dict(os.environ, {"PORTIA_REQUIRE_CAUSAL_CONV1D": "1"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "causal_conv1d"):
                loop_pass_mod.verify_cuda_causal_conv1d()

    def test_s3_p0_4_exact_sigma_bg_projector_idempotence_d2304_premask_and_deleted_v1(self) -> None:
        # 1. Dead v1 prototypes must remain deleted:
        self.assertFalse(hasattr(deflation_mod, "Visit41DeflationStepper"))
        self.assertFalse(hasattr(radix_mod, "run_deflated_siblings_two_stage"))

        # 2. Exact `d == 2304` outlier coord check (NOT `2230 < d`!):
        self.assertEqual(resolve_outlier_coords_for_dim(64), ())
        self.assertEqual(resolve_outlier_coords_for_dim(2250), ())
        self.assertEqual(resolve_outlier_coords_for_dim(2304), EMPIRICAL_OUTLIER_COORDS)

        # 3. Non-isotropic `Sigma_bg != I` projector idempotence (`P^2 == P` at `gamma = 1.0`) & `Sigma_bg^-1` orthogonality:
        g = torch.Generator(device="cpu").manual_seed(202611)
        a_factor = torch.randn((32, 32), generator=g, dtype=torch.float64) * 0.6 + torch.eye(32, dtype=torch.float64) * 1.5
        x_bg = torch.randn((160, 32), generator=g, dtype=torch.float64) @ a_factor
        whitener = fit_ledoit_wolf(x_bg)
        self.assertIsNotNone(whitener.sigma_inv_sqrt)
        self.assertIsNotNone(whitener.sigma_sqrt)

        x_pos = torch.randn((12, 32), generator=g, dtype=torch.float64) + 2.5
        q_k = fit_symmetric_qr_deflator(x_pos[:3], whitener.mu_bg, whitener.sigma_inv)

        x_probe = (torch.randn((8, 32), generator=g, dtype=torch.float32) * 2.0)
        p1 = apply_qr_deflation(
            x_probe,
            whitener.mu_bg,
            q_k,
            gamma=1.0,
            sigma_inv_sqrt=whitener.sigma_inv_sqrt,
            sigma_sqrt=whitener.sigma_sqrt,
        )
        p2 = apply_qr_deflation(
            p1,
            whitener.mu_bg,
            q_k,
            gamma=1.0,
            sigma_inv_sqrt=whitener.sigma_inv_sqrt,
            sigma_sqrt=whitener.sigma_sqrt,
        )
        self.assertLess(float((p1 - p2).abs().max().item()), 1e-5)

        # Verify `(p1 - mu_bg)` is strictly `Sigma_bg^-1`-orthogonal to `Sigma_bg^{1/2} Q`:
        span_unwhitened = whitener.sigma_sqrt @ q_k  # [32, 3]
        metric_ip = (p1.double() - whitener.mu_bg) @ whitener.sigma_inv @ span_unwhitened
        self.assertLess(float(metric_ip.abs().max().item()), 1e-5)

        # Verify `GpuVisit41DeflationStepper` matches `apply_qr_deflation` & preserves `d == 2304` outliers:
        stepper_32 = GpuVisit41DeflationStepper(
            mu_bg=whitener.mu_bg,
            q_k=q_k,
            gamma=1.0,
            max_tokens=16,
            rut_cosine_threshold=None,
            sigma_inv_sqrt=whitener.sigma_inv_sqrt,
            sigma_sqrt=whitener.sigma_sqrt,
            sigma_inv_is_identity=False,
            assume_orthonormal_q=True,
            device="cpu",
        )
        s_out = stepper_32.step_visit(41, x_probe[:1].unsqueeze(1)).squeeze(1)
        self.assertLess(float((s_out - p1[:1]).abs().max().item()), 1e-5)

        diag_inv_sq = torch.linspace(0.5, 2.5, steps=2304, dtype=torch.float64)
        q_2304 = torch.zeros((2304, 1), dtype=torch.float64)
        q_2304[10, 0] = 1.0
        stepper_2304 = GpuVisit41DeflationStepper(
            mu_bg=torch.zeros((2304,), dtype=torch.float64),
            q_k=q_2304,
            gamma=1.0,
            max_tokens=8,
            rut_cosine_threshold=None,
            sigma_inv_sqrt=diag_inv_sq,
            sigma_inv_is_identity=False,
            device="cpu",
        )
        h_2304 = torch.ones((1, 1, 2304), dtype=torch.float32) * 3.0
        for oc in EMPIRICAL_OUTLIER_COORDS:
            h_2304[0, 0, oc] = -777.0
        out_2304 = stepper_2304.step_visit(41, h_2304)
        for oc in EMPIRICAL_OUTLIER_COORDS:
            self.assertAlmostEqual(float(out_2304[0, 0, oc].item()), -777.0, places=4)
        self.assertLess(abs(float(out_2304[0, 0, 10].item())), 1e-5)

    def test_omit_kv_o1_snapshots_pinned_commit_checkpoints_and_d05_interior_splice_zero_kl(self) -> None:
        _, _, engine = fresh_mini_engine()
        prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 31, 32, 33, 34, 35, 36, 37, 38, TOK_END_MESSAGE]
        handle_inkling_worker_request(
            engine,
            {"op": "prefill", "kv_slot": "snap_s", "bank": "Base", "token_batches": [prompt], "reset_kv": True},
        )
        slot = engine._kv_slots["snap_s"]
        store = slot.snapshots
        assert isinstance(store, TurnBoundarySnapshotStore)

        # 1. Save pinned `"commit_0"` snapshot with `omit_kv=True` (`0` Global K/V tensors copied to CPU!):
        snap_commit = store.save_snapshot("commit_0", slot, omit_kv=True)
        self.assertTrue(snap_commit.omit_kv)
        self.assertTrue(snap_commit.pinned)
        slot.compiled_overlay_sha = "compiled-overlay-a"
        saved_overlay = store.save_snapshot("overlay", slot, omit_kv=True)
        cloned = store.clone_store().get("overlay")
        self.assertEqual(cloned.compiled_overlay_sha, saved_overlay.compiled_overlay_sha)
        self.assertTrue(store.can_restore_in_place(cloned, slot))
        self.assertFalse(store.can_restore_in_place(snap_commit, slot))
        slot.compiled_overlay_sha = None
        self.assertFalse(store.can_restore_in_place(cloned, slot))
        self.assertTrue(all(k is None and v is None for k, v, _ in snap_commit.global_kv_views.values()))

        ref_cache_clone = create_inkling_loop_cache(engine.text_config, device=engine.device)
        with torch.no_grad():
            ref_out = run_48_visit_pass(
                unwrap_inkling_text_backbone(engine.model),
                torch.tensor([prompt], dtype=torch.long, device=engine.device),
                cache=ref_cache_clone,
                use_cache=True,
            )

        # Push `6` unpinned snapshots (`> max_snapshots = 4`): pinned `"commit_0"` MUST NOT be evicted!
        for turn_i in range(6):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "snap_s", "bank": "Base", "token_batches": [[40 + turn_i]], "reset_kv": False},
            )
            store.save_snapshot(f"ephemeral_{turn_i}", slot, omit_kv=True)
        self.assertIsNotNone(store.get("commit_0"))
        self.assertIsNone(store.get("ephemeral_0"))

        # Restore `"commit_0"` in `O(1)` via `.narrow(-2, 0, snap.seq_len)` without copying Global KV from CPU:
        self.assertTrue(store.can_restore_in_place(snap_commit, slot))
        restored_len = store.restore_snapshot("commit_0", slot)
        self.assertEqual(restored_len, len(prompt))
        kv_diff, conv_diff = max_cache_and_conv_diff(slot.cache, ref_cache_clone)
        self.assertEqual(kv_diff, 0.0)
        self.assertEqual(conv_diff, 0.0)
        assert snap_commit.last_logits is not None and ref_out.logits is not None
        self.assertLess(kl_from_logits(ref_out.logits[0, -1].cpu(), snap_commit.last_logits), 1e-6)
        self.assertEqual(kl_from_logits(slot.last_logits.cpu(), snap_commit.last_logits), 0.0)

        # 2. `D-05` (`Plate 14C`): `interior_collared_splice` with long tail (`24` tokens `> 3 * W`) achieves `KL_H == 0.0`!
        prefix_span = {"bank": "Base", "token_ids": [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 50, 51, 52, 53, TOK_END_MESSAGE]}
        old_mid = {"bank": "Base", "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, 60, 61, 62, TOK_END_MESSAGE]}
        new_mid = {"bank": "Base", "token_ids": [TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING, 91, 92, TOK_END_MESSAGE]}
        long_tail = {
            "bank": "Base",
            "token_ids": [TOK_MESSAGE_TOOL, TOK_CONTENT_TEXT, *range(70, 92), TOK_END_MESSAGE],
        }
        handle_inkling_worker_request(
            engine,
            {
                "op": "prefill",
                "kv_slot": "splice_src",
                "bank": "Base",
                "token_batches": [prefix_span["token_ids"]],
                "reset_kv": True,
                "save_snapshot_id": "pfx_snap",
            },
        )
        handle_inkling_worker_request(
            engine,
            {
                "op": "prefill",
                "kv_slot": "splice_src",
                "bank": "Base",
                "token_batches": [old_mid["token_ids"], long_tail["token_ids"]],
                "reset_kv": False,
            },
        )
        sp_resp = handle_inkling_worker_request(
            engine,
            {
                "op": "splice_kv_slot",
                "kv_slot": "splice_src",
                "regime": "interior_collared_splice",
                "prefix_unchanged_tokens": len(prefix_span["token_ids"]),
                "old_suffix_start_token": len(prefix_span["token_ids"]) + len(old_mid["token_ids"]),
                "new_suffix_start_token": len(prefix_span["token_ids"]) + len(new_mid["token_ids"]),
                "replacement_spans": [new_mid],
            },
        )
        self.assertEqual(sp_resp["status"], "kv_slot_spliced")
        self.assertNotIn("reused_swa_len", sp_resp)

        handle_inkling_worker_request(
            engine,
            {
                "op": "prefill",
                "kv_slot": "splice_oracle",
                "bank": "Base",
                "token_batches": [prefix_span["token_ids"], new_mid["token_ids"], long_tail["token_ids"]],
                "reset_kv": True,
            },
        )
        dst_slot = engine._kv_slots["splice_src"]
        ora_slot = engine._kv_slots["splice_oracle"]
        self.assertLess(kl_from_logits(ora_slot.last_logits, dst_slot.last_logits), 1e-6)
        kv_d, cv_d = max_cache_and_conv_diff(dst_slot.cache, ora_slot.cache)
        self.assertLess(kv_d, 1e-5)
        self.assertLess(cv_d, 1e-5)

    def test_s2_2e_slot_isolation_utf8_reset_and_http_lease_heartbeat_soft_drain_blob_pins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)

            # 1. `S2-2E`: Explicit per-slot `top_competitor_token_ids` & UTF-8 decoder reset on rejection:
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "job0", "bank": "Base", "token_batches": [[31, 32, 33]], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "job1", "bank": "Base", "token_batches": [[81, 82, 83]], "reset_kv": True},
            )
            raw_v = int(engine.text_config.vocab_size)
            engine._kv_slots["job0"].last_logits = torch.zeros((raw_v,), dtype=torch.float32, device=engine.device)
            engine._kv_slots["job0"].last_logits[42] = 50.0
            engine._kv_slots["job1"].last_logits = torch.zeros((raw_v,), dtype=torch.float32, device=engine.device)
            engine._kv_slots["job1"].last_logits[99] = 50.0
            self.assertEqual(engine.top_competitor_token_ids(1, slot_id="job0"), [42])
            self.assertEqual(engine.top_competitor_token_ids(1, slot_id="job1"), [99])

            slot0 = engine._kv_slots["job0"]
            slot0.active_ll_matcher = engine.grammar_cache.acquire_matcher('start: "a"')
            _ = slot0.utf8_decoder.push_token_bytes(b"\xf0\x9f", final=False)
            self.assertTrue(bool(slot0.utf8_decoder._pending))
            bad_natural_tok = engine.plain_codec.encode_plain("b")[0]
            with self.assertRaises(ValueError):
                engine.consume_token("Base", bad_natural_tok, slot_id="job0")
            self.assertEqual(bytes(slot0.utf8_decoder._pending), b"")

            # 2. `BlobStore` `64 GiB` large-disk default cap & active SHA-256 pinning against LRU eviction:
            fake_du = namedtuple("usage", ["total", "used", "free"])(250 * 1000**3, 10 * 1000**3, 240 * 1000**3)
            with mock.patch.object(shutil, "disk_usage", return_value=fake_du):
                large_store = BlobStore(tmp_path / "large_blobs")
                self.assertEqual(large_store.max_total_bytes, LARGE_DISK_BLOB_MAX_TOTAL_BYTES)

            small_store = BlobStore(tmp_path / "pin_blobs", max_total_bytes=60, min_retain_age_s=0.0)
            sha_pinned, _ = small_store.put_bytes(b"p" * 25)
            small_store.pin(sha_pinned)
            time.sleep(0.01)
            sha_unpinned, _ = small_store.put_bytes(b"u" * 25)
            time.sleep(0.01)
            sha_newest, _ = small_store.put_bytes(b"n" * 25)
            self.assertIsNotNone(small_store.head(sha_pinned))
            self.assertIsNone(small_store.head(sha_unpinned))
            self.assertIsNotNone(small_store.head(sha_newest))

            # 3. `GET /health` does NOT extend idle timer; `POST /lease/heartbeat` DOES; active KV slots block `409` & soft-drain:
            engine.drop_kv_slot("job0")
            engine.drop_kv_slot("job1")

            # Populate warm `"ep_live"` BEFORE starting watchdog so soft-drain holds shutdown while `"ep_live"` exists!
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "ep_live", "bank": "Base", "token_batches": [[31, 32]], "reset_kv": True},
            )
            daemon = InklingHttpDaemon(
                engine,
                host="127.0.0.1",
                port=0,
                blob_dir=blob_dir,
                coalesce_window_s=0.0,
                idle_shutdown_secs=0.15,
            )
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                with httpx.Client(base_url=base_url, timeout=30.0) as client:
                    # Wait past `idle_shutdown_secs = 0.15s`: soft-drain must advertise `"draining": True` WITHOUT killing pod!
                    time.sleep(0.35)
                    t_before_health = daemon._last_activity_monotonic
                    h1 = client.get("/health").json()
                    self.assertEqual(daemon._last_activity_monotonic, t_before_health)
                    self.assertTrue(h1["draining"])
                    self.assertEqual(h1["non_empty_kv_slots"], 1)
                    self.assertIsNone(daemon.watchdog_triggered_reason)

                    # Non-empty episode slot MUST block destructive `reload_cartridge_bundle` & `/lab/hippocratic` with 409:
                    self.assertEqual(
                        client.post("/rpc", json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None}).status_code,
                        409,
                    )
                    self.assertEqual(
                        client.post("/lab/hippocratic", json={"prompts_per_habitat": 1}).status_code,
                        409,
                    )

                    # `POST /lease/heartbeat` clears `draining` and refreshes `_last_activity_monotonic`:
                    hb = client.post("/lease/heartbeat").json()
                    self.assertEqual(hb["status"], "ok")
                    self.assertFalse(hb["draining"])
                    self.assertGreater(daemon._last_activity_monotonic, t_before_health)

                    # Drop `"ep_live"` and let idle watchdog complete clean drain:
                    client.post("/rpc", json={"op": "drop_kv_slot", "kv_slot": "ep_live"})
                    deadline = time.monotonic() + 2.0
                    while daemon.watchdog_triggered_reason is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertEqual(daemon.watchdog_triggered_reason, "idle_shutdown_secs")
            finally:
                daemon.close()

    def test_non_mutating_per_slot_overlays_d07_b_pad_16_effort0_anchors_dla_patchscopes_and_layout(self) -> None:
        # 1. `pad_batch_bucket` `(1, 2, 4, 8, 16)`:
        self.assertEqual([pad_batch_bucket(n) for n in (1, 2, 3, 4, 5, 8, 9, 16)], [1, 2, 4, 4, 8, 8, 16, 16])

        # 2. Partial `ExoRole:*` manifest falls back cleanly to `"Base"` for unpopulated `ExoRoleStance`s
        #    (`recipe/compile.rs:331-353`) while rejecting bogus role typos:
        role_manifest = sample_cartridge_manifest(64)
        role_manifest["banks"]["ExoRole:implementer"] = role_manifest["banks"]["OrientTrunk"]
        sb_role = VisitStepSidecarBank.from_cartridge_manifest(role_manifest, d_model=64, base_m=32)
        self.assertEqual(sb_role.resolve_bank_key("ExoRole:implementer"), "ExoRole:implementer")
        self.assertEqual(sb_role.resolve_bank_key("ExoRole:reviewer"), "Base")
        self.assertEqual(sb_role.resolve_bank_key("ExoRole:spec_tester"), "Base")
        self.assertEqual(sb_role.resolve_bank_key("ExoRole:coordinator"), "Base")
        with self.assertRaisesRegex(ValueError, "^Unsupported cartridge bank 'ExoRole:not_a_real_role'$"):
            sb_role.resolve_bank_key("ExoRole:not_a_real_role")
        _, _, partial_role_eng = fresh_mini_engine(cartridge_bundle=role_manifest)
        p_fork = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
        partial_role_eng.prefill("ExoRole:implementer", token_batches=[p_fork], slot_id="src_impl", reset_kv=True)
        fork_rep = partial_role_eng.clone_kv_slot_with_role(
            "src_impl", "dst_unpop_rev", dst_role_bank="ExoRole:reviewer"
        )
        self.assertTrue(fork_rep["reprefilled"])
        self.assertEqual(partial_role_eng._kv_slots["dst_unpop_rev"].role_bank, "Base")
        partial_role_eng.prefill("Base", token_batches=[p_fork], slot_id="ref_base_rev", reset_kv=True)
        self.assertTrue(
            torch.allclose(
                partial_role_eng._kv_slots["dst_unpop_rev"].last_logits,
                partial_role_eng._kv_slots["ref_base_rev"].last_logits,
                atol=1e-6,
            )
        )
        partial_role_eng.close()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            model, _, engine = fresh_mini_engine(blob_dir=blob_dir)
            orig_embed = model.model.embed_tokens.weight.detach().clone()
            orig_lm = model.lm_head.weight.detach().clone()

            # Build two distinct cartridge overlays (`sham` pushing `rg`, `patch` pushing `read`):
            tok_read = int(EXO_CHANNEL_TOKEN_IDS["read"])
            tok_rg = int(EXO_CHANNEL_TOKEN_IDS["rg"])
            sham_cart = sample_cartridge_manifest(64)
            sham_cart["vocab_patches"] = [
                {
                    "token_id": tok_rg,
                    "label": "invoke_rg",
                    "token_str": "<|invoke_rg|>",
                    "embed_row": [1.0 / 8.0] * 64,
                    "unembed_row": [12.0] * 64,
                }
            ]
            patch_cart = sample_cartridge_manifest(64)
            patch_cart["vocab_patches"] = [
                {
                    "token_id": tok_read,
                    "label": "invoke_read",
                    "token_str": "<|invoke_read|>",
                    "embed_row": [-1.0 / 8.0] * 64,
                    "unembed_row": [12.0] * 64,
                }
            ]
            assert engine.blob_store is not None
            sham_sha, _ = engine.blob_store.put_bytes(json.dumps(sham_cart).encode("utf-8"))
            patch_sha, _ = engine.blob_store.put_bytes(json.dumps(patch_cart).encode("utf-8"))

            prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
            for s_name, ov_val in (
                ("slot_stock", "stock"),
                ("slot_sham", sham_sha),
                ("slot_patch", patch_sha),
            ):
                handle_inkling_worker_request(
                    engine,
                    {
                        "op": "prefill",
                        "kv_slot": s_name,
                        "bank": "Base",
                        "cartridge_overlay": ov_val,
                        "token_batches": [prompt],
                        "reset_kv": True,
                    },
                )

            # 3. Run `Stock`, `Sham`, and `Patch` side-by-side in ONE `generate_span_batch` call + `effort=0` + D1 anchors:
            rg_lark = r'start: "{\"q\":\"x\"}"'
            branch_defs = [
                {
                    "channel": "rg",
                    "payload_bank": "ExoPayload:rg",
                    "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                    "max_payload_tokens": 12,
                },
                {
                    "channel": "read",
                    "payload_bank": "Base",
                    "payload_grammar": {"kind": "lark_grammar", "spec": rg_lark},
                    "max_payload_tokens": 12,
                },
            ]
            batch_resp = handle_inkling_worker_request(
                engine,
                {
                    "op": "generate_span_batch",
                    "specs": [
                        {
                            "kv_slot": "slot_stock",
                            "cartridge_blob_sha256": "stock",
                            "role_stance_bank": "ExoRole:implementer",
                            "orient_bank": "OrientTrunk",
                            "open_thinking_envelope": True,
                            "effort": 0,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 4,
                            "sampling": {"temperature": 0.0, "seed": 7},
                            "has_prior_tool_obs": True,
                            "emit_states_blob": True,
                            "anchor_kinds": ["turn_open_think", "cot_mid_realization", "cot_end_handoff", "post_probe_digest"],
                            "anchor_site_steps": [5, 41, 47],
                            "branches": branch_defs,
                        },
                        {
                            "kv_slot": "slot_sham",
                            "cartridge_blob_sha256": sham_sha,
                            "role_stance_bank": "OrientTrunk",
                            "orient_bank": "OrientTrunk",
                            "open_thinking_envelope": True,
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 3,
                            "sampling": {"temperature": 0.0, "seed": 7},
                            "emit_states_blob": True,
                            "anchor_kinds": ["turn_open_think", "cot_end_handoff", "code_fence_hinge"],
                            "anchor_site_steps": [5, 41, 47],
                            "branches": branch_defs,
                        },
                        {
                            "kv_slot": "slot_patch",
                            "cartridge_blob_sha256": patch_sha,
                            "role_stance_bank": "OrientTrunk",
                            "orient_bank": "OrientTrunk",
                            "open_thinking_envelope": True,
                            "effort": 990,
                            "thinking_budget_policy": "force_close_at_budget",
                            "max_orient_thinking_tokens": 3,
                            "sampling": {"temperature": 0.0, "seed": 7},
                            "emit_states_blob": True,
                            "anchor_kinds": ["turn_open_think", "cot_end_handoff", "code_fence_hinge"],
                            "anchor_site_steps": [5, 41, 47],
                            "branches": branch_defs,
                        },
                    ],
                },
            )
            results = batch_resp["outputs"]
            self.assertEqual(len(results), 3)

            # Base `embed_tokens.weight` & `lm_head.weight` MUST remain 100% bit-exact (`max|W - W_0| == 0.0`)!
            self.assertTrue(torch.equal(model.model.embed_tokens.weight, orig_embed))
            self.assertTrue(torch.equal(model.lm_head.weight, orig_lm))

            # Branch 0 (`effort = 0`): `open_thinking_envelope == False` (`0` thinking tokens,
            # `turn_open_think` / `cot_mid_realization` / `post_probe_digest` NOT aliased in `anchor_mask`)!
            r_stock = results[0]
            self.assertEqual(r_stock["orient_thinking_md"], "")
            self.assertEqual(r_stock["anchor_valid_mask"], [False, False, True, False])
            self.assertFalse(r_stock["anchor_mask"]["turn_open_think"])
            self.assertFalse(r_stock["anchor_mask"]["cot_mid_realization"])
            self.assertFalse(r_stock["anchor_mask"]["post_probe_digest"])
            self.assertTrue(r_stock["anchor_mask"]["cot_end_handoff"])
            self.assertNotIn(TOK_CONTENT_THINKING, [t for sp in r_stock["spans"] for t in sp["token_ids"]])

            # Branches 1 & 2 (`sham` vs `patch` overlays): distinct `opcode_logits_13` & populated D1 expert/head telemetry!
            r_sham, r_patch = results[1], results[2]
            self.assertNotEqual(r_sham["opcode_logits_13"], r_patch["opcode_logits_13"])
            self.assertGreater(len(r_patch["top8_expert_fires"]), 0)
            self.assertGreater(len(r_patch["attn_spans"]), 0)
            self.assertIsNotNone(r_patch["opcode_margin_logits"])

            # 4. Exact `dla_visit_48` (`final_input` + `sech^2(z/30)`) & `< 1s` `probe_patchscopes_passes`:
            sidecar_path = tmp_path / "v48.safetensors"
            sc_out = handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "kv_slot": "slot_patch",
                    "output_safetensors_path": str(sidecar_path),
                    "probe_token_id": tok_read,
                    "foil_token_id": tok_rg,
                },
            )
            self.assertEqual(sc_out["status"], "captured_visit48_sidecar")
            with safe_open(str(sidecar_path), framework="pt", device="cpu") as sf:
                self.assertIn("dla_visit_48", sf.keys())
                self.assertTrue(torch.isfinite(sf.get_tensor("dla_visit_48")).all())

            t0 = time.perf_counter()
            ps_out = handle_inkling_worker_request(
                engine,
                {
                    "op": "probe_patchscopes_passes",
                    "kv_slot": "slot_patch",
                    "source_cursor": -1,
                    "max_new_tokens": 8,
                    "temperature": 0.0,
                },
            )
            elapsed_ps = time.perf_counter() - t0
            self.assertEqual(ps_out["status"], "probed_patchscopes_passes")
            self.assertLess(elapsed_ps, 1.0 if engine.device.type == "cuda" else 5.0)
            self.assertEqual([p["source_visit"] for p in ps_out["passes"]], [17, 29, 41])
            for p_entry in ps_out["passes"]:
                self.assertEqual(len(p_entry["token_ids"]), 8)

            # 4b. `reset_session()` MUST clear per-slot `overlay_key`, `sidecar_override`, and
            #     `use_stock_overlay` (and unpin stale SHA overlays) so overlays never leak across episodes!
            slot_stock_state = engine._kv_slots["slot_stock"]
            slot_patch_state = engine._kv_slots["slot_patch"]
            self.assertEqual(slot_stock_state.overlay_key, "stock")
            self.assertIsNotNone(slot_stock_state.sidecar_override)
            self.assertTrue(slot_stock_state.use_stock_overlay)
            self.assertEqual(slot_patch_state.overlay_key, patch_sha)
            self.assertIsNotNone(slot_patch_state.sidecar_override)
            self.assertFalse(slot_patch_state.use_stock_overlay)

            engine.resolve_slot_sidecar_bank(
                slot_id="slot_patch", req={"use_stock_overlay": True}
            )
            self.assertEqual(slot_patch_state.overlay_key, "stock")
            self.assertIs(slot_patch_state.sidecar_override, engine._stock_sidecar_bank)
            self.assertTrue(slot_patch_state.use_stock_overlay)

            engine.resolve_slot_sidecar_bank(
                slot_id="slot_patch", req={"cartridge_blob_sha256": patch_sha}
            )
            self.assertEqual(slot_patch_state.overlay_key, patch_sha)
            self.assertIsNotNone(slot_patch_state.sidecar_override)
            self.assertFalse(slot_patch_state.use_stock_overlay)

            for reset_slot_id in ("slot_stock", "slot_sham", "slot_patch"):
                rst_out = handle_inkling_worker_request(
                    engine,
                    {"op": "reset_session", "kv_slot": reset_slot_id},
                )
                self.assertEqual(rst_out["status"], "prefilled")
                st_after = engine._kv_slots[reset_slot_id]
                self.assertIsNone(st_after.overlay_key)
                self.assertIsNone(st_after.sidecar_override)
                self.assertFalse(st_after.use_stock_overlay)
                self.assertIs(
                    engine.resolve_slot_sidecar_bank(slot_id=reset_slot_id, req={}),
                    engine.sidecar_bank,
                )

        # 5. Architectural boundary guards: `0` upward `qwen_worker` imports, `0` `Python -> cargo build`
        #    reverse-DAG subprocesses in production scripts, & `<= 8` `.py` files per directory!
        for prod_py in [
            *SCRIPTS_DIR.glob("*.py"),
            *(p for pkg in ("worker_common", "inkling_worker", "inkling_lab", "qwen_worker", "garak_lab") for p in (SCRIPTS_DIR / pkg).rglob("*.py")),
        ]:
            src_txt = prod_py.read_text(encoding="utf-8")
            tree_prod = ast.parse(src_txt, filename=str(prod_py))
            for node in ast.walk(tree_prod):
                if isinstance(node, ast.List) and len(node.elts) >= 2:
                    lit_strs = [
                        elt.value
                        for elt in node.elts[:2]
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
                    self.assertNotEqual(
                        lit_strs,
                        ["cargo", "build"],
                        f"Forbidden reverse-DAG `cargo build` subprocess in {prod_py}",
                    )
        for root_pkg in ("worker_common", "inkling_worker"):
            for py_file in (SCRIPTS_DIR / root_pkg).rglob("*.py"):
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(
                                alias.name == "qwen_worker" or alias.name.startswith("qwen_worker."),
                                f"Forbidden upward import {alias.name!r} in {py_file}",
                            )
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(
                            node.module == "qwen_worker" or node.module.startswith("qwen_worker."),
                            f"Forbidden upward import from {node.module!r} in {py_file}",
                        )

        j4_scoped_dirs = [
            SCRIPTS_DIR,
            *[
                p
                for pkg in ("worker_common", "inkling_worker", "qwen_worker", "garak_lab", "inkling_lab", "tests")
                for p in [SCRIPTS_DIR / pkg, *(SCRIPTS_DIR / pkg).rglob("*")]
                if p.is_dir() and p.name != "__pycache__"
            ],
        ]
        for dpath in j4_scoped_dirs:
            py_files = [f.name for f in dpath.glob("*.py")]
            self.assertLessEqual(
                len(py_files),
                8,
                f"Directory {dpath.relative_to(SCRIPTS_DIR)} has {len(py_files)} > 8 .py files: {sorted(py_files)}",
            )

    def test_p1_5_cross_role_clone_overlays_lru_eviction_pin_release_and_p2_3a_visit48_banks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)
            assert engine.blob_store is not None

            alt = [0.4 if i % 2 == 0 else -0.4 for i in range(64)]
            role_overlay = sample_cartridge_manifest(64)
            role_overlay["widened_slots"] = 4
            role_overlay["banks"] = {
                "OrientTrunk": role_overlay["banks"]["OrientTrunk"],
                "ExoPayload:rg": role_overlay["banks"]["ExoPayload:rg"],
                "ExoRole:implementer": {
                    "17@2": [
                        {
                            "slot_lo": 32,
                            "slot_hi": 33,
                            "w_gate": [alt],
                            "w_up": [[0.45] * 64],
                            "w_down": [[0.35] for _ in range(64)],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
                "ExoRole:reviewer": {
                    "17@2": [
                        {
                            "slot_lo": 33,
                            "slot_hi": 34,
                            "w_gate": [[-x for x in alt]],
                            "w_up": [[0.45] * 64],
                            "w_down": [[-0.35] for _ in range(64)],
                            "post_conv_calibrated": True,
                        }
                    ]
                },
            }
            role_ov_sha, _ = engine.blob_store.put_bytes(json.dumps(role_overlay).encode("utf-8"))

            # 1a. Base `engine.sidecar_bank` has NO role banks, while `"src_ov"` mounts `role_ov_sha`:
            #     Cross-role `clone_kv_slot_with_role("src_ov", "dst_rev", dst_role_bank="ExoRole:reviewer")`
            #     MUST detect distinct weights via `src.sidecar_override`, copy overlay fields BEFORE
            #     `_forward_tokens`, and match fresh `"ExoRole:reviewer"` prefill under `role_ov_sha`!
            prompt = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]
            engine.select_kv_slot("src_ov")
            ov_bank = engine.resolve_slot_sidecar_bank(
                slot_id="src_ov", req={"cartridge_blob_sha256": role_ov_sha}
            )
            engine.prefill("ExoRole:implementer", token_batches=[prompt], slot_id="src_ov", reset_kv=True)
            self.assertTrue(engine.blob_store.is_pinned(role_ov_sha))

            clone_out = engine.clone_kv_slot_with_role(
                "src_ov", "dst_rev", dst_role_bank="ExoRole:reviewer"
            )
            self.assertTrue(clone_out["reprefilled"])
            dst_rev_slot = engine._kv_slots["dst_rev"]
            self.assertEqual(dst_rev_slot.overlay_key, role_ov_sha)
            self.assertIs(dst_rev_slot.sidecar_override, ov_bank)
            self.assertFalse(dst_rev_slot.use_stock_overlay)
            self.assertEqual(dst_rev_slot.role_bank, "ExoRole:reviewer")

            engine.select_kv_slot("ref_rev")
            engine.resolve_slot_sidecar_bank(
                slot_id="ref_rev", req={"cartridge_blob_sha256": role_ov_sha}
            )
            engine.prefill("ExoRole:reviewer", token_batches=[prompt], slot_id="ref_rev", reset_kv=True)
            engine.select_kv_slot("ref_base")
            engine.prefill("Base", token_batches=[prompt], slot_id="ref_base", reset_kv=True)
            assert dst_rev_slot.last_logits is not None
            ref_rev_logits = engine._kv_slots["ref_rev"].last_logits
            ref_base_logits = engine._kv_slots["ref_base"].last_logits
            assert ref_rev_logits is not None and ref_base_logits is not None
            self.assertLess(float((dst_rev_slot.last_logits - ref_rev_logits).abs().max().item()), 1e-5)
            self.assertGreater(float((dst_rev_slot.last_logits - ref_base_logits).abs().max().item()), 1e-3)

            # 1b. `P2-3a`: `capture_visit48_sidecar` with `spans=None` coalesces `slot.session_token_banks`
            #     instead of hardcoding `"Base"`!
            engine.select_kv_slot("v48_mixed")
            engine.resolve_slot_sidecar_bank(
                slot_id="v48_mixed", req={"cartridge_blob_sha256": role_ov_sha}
            )
            span1_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41]
            span2_ids = [TOK_END_MESSAGE, TOK_MESSAGE_MODEL, TOK_CONTENT_THINKING]
            engine.prefill("ExoRole:implementer", token_batches=[span1_ids], slot_id="v48_mixed", reset_kv=True)
            engine.prefill("ExoPayload:rg", token_batches=[span2_ids], slot_id="v48_mixed", reset_kv=False)

            engine.select_kv_slot("v48_explicit_fresh")
            engine.resolve_slot_sidecar_bank(
                slot_id="v48_explicit_fresh", req={"cartridge_blob_sha256": role_ov_sha}
            )

            sc_auto = tmp_path / "v48_auto.safetensors"
            sc_explicit = tmp_path / "v48_explicit.safetensors"
            handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "kv_slot": "v48_mixed",
                    "output_safetensors_path": str(sc_auto),
                },
            )
            handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "kv_slot": "v48_explicit_fresh",
                    "output_safetensors_path": str(sc_explicit),
                    "spans": [
                        {"bank": "ExoRole:implementer", "token_ids": span1_ids},
                        {"bank": "ExoPayload:rg", "token_ids": span2_ids},
                    ],
                },
            )
            with (
                safe_open(str(sc_auto), framework="pt", device="cpu") as sf_a,
                safe_open(str(sc_explicit), framework="pt", device="cpu") as sf_e,
            ):
                norm_a = sf_a.get_tensor("sidecar_norm_48")
                norm_e = sf_e.get_tensor("sidecar_norm_48")
                dla_a = sf_a.get_tensor("dla_visit_48")
                dla_e = sf_e.get_tensor("dla_visit_48")
                # Both spans (`0:3` under `ExoRole:implementer`, `3:6` under `ExoPayload:rg`) MUST fire sidecar norms > 0:
                self.assertGreater(float(norm_a[:, :3].abs().max().item()), 1e-4)
                self.assertGreater(float(norm_a[:, 3:].abs().max().item()), 1e-4)
                self.assertLess(float((norm_a - norm_e).abs().max().item()), 1e-5)
                self.assertLess(float((dla_a - dla_e).abs().max().item()), 1e-5)

            # 1c. Now mount `role_ov_sha` as the engine's global `sidecar_bank` (`_clear_all_kv_slots_to_default`
            #     must clear `"slot_overlays"` pins!) and verify `use_stock_overlay=True` across `clone_kv_slot_with_role`:
            engine.reload_cartridge_bundle(role_ov_sha)
            self.assertEqual(engine.blob_store._category_pins.get("slot_overlays", set()), set())
            engine.select_kv_slot("src_stock")
            engine.resolve_slot_sidecar_bank(slot_id="src_stock", req={"use_stock_overlay": True})
            engine.prefill("ExoRole:implementer", token_batches=[prompt], slot_id="src_stock", reset_kv=True)
            stock_clone_out = engine.clone_kv_slot_with_role(
                "src_stock",
                "dst_stock_rev",
                dst_role_bank="ExoRole:reviewer",
                reprefill_spans=[{"bank": "ExoRole:reviewer", "token_ids": prompt + [44]}],
            )
            self.assertTrue(stock_clone_out["reprefilled"])
            dst_stock_slot = engine._kv_slots["dst_stock_rev"]
            self.assertEqual(dst_stock_slot.overlay_key, "stock")
            self.assertIs(dst_stock_slot.sidecar_override, engine._stock_sidecar_bank)
            self.assertTrue(dst_stock_slot.use_stock_overlay)

            engine.select_kv_slot("ref_stock_ext")
            engine.resolve_slot_sidecar_bank(slot_id="ref_stock_ext", req={"use_stock_overlay": True})
            engine.prefill("Base", token_batches=[prompt + [44]], slot_id="ref_stock_ext", reset_kv=True)
            assert dst_stock_slot.last_logits is not None
            assert engine._kv_slots["ref_stock_ext"].last_logits is not None
            self.assertLess(
                float((dst_stock_slot.last_logits - engine._kv_slots["ref_stock_ext"].last_logits).abs().max().item()),
                1e-5,
            )

            # 2. LRU eviction (`> 16` overlays in `_overlay_banks_by_sha`) MUST NOT `unbind_model()` on a
            #    live slot's `sidecar_override`, and `drop_kv_slot` / `drop_kv_slots_prefix` MUST release pins!
            tok_rg = int(EXO_CHANNEL_TOKEN_IDS["rg"])
            shas_18: list[str] = []
            for i in range(18):
                c_i = sample_cartridge_manifest(64)
                c_i["vocab_patches"] = [
                    {
                        "token_id": tok_rg,
                        "label": f"rg_{i}",
                        "token_str": "<|invoke_rg|>",
                        "embed_row": [float(i + 1) / 32.0] * 64,
                        "unembed_row": [float(i + 1)] * 64,
                    }
                ]
                sha_i, _ = engine.blob_store.put_bytes(json.dumps(c_i).encode("utf-8"))
                shas_18.append(sha_i)

            engine.select_kv_slot("live_pinned_0")
            bank_0 = engine.resolve_slot_sidecar_bank(
                slot_id="live_pinned_0", req={"cartridge_blob_sha256": shas_18[0]}
            )
            self.assertIsNotNone(bank_0._embed_patch_matrix)
            self.assertTrue(engine.blob_store.is_pinned(shas_18[0]))

            for i in range(1, 18):
                engine.select_kv_slot("scratch_lru")
                _ = engine.resolve_slot_sidecar_bank(
                    slot_id="scratch_lru", req={"cartridge_blob_sha256": shas_18[i]}
                )

            # `shas_18[0]` has been evicted from the 16-entry `_overlay_banks_by_sha` LRU,
            # YET `"live_pinned_0"` still holds `bank_0` -> `bank_0` stays bound and `shas_18[0]` stays pinned!
            self.assertNotIn(shas_18[0], engine._overlay_banks_by_sha)
            self.assertIsNotNone(bank_0._embed_patch_matrix)
            self.assertTrue(engine.blob_store.is_pinned(shas_18[0]))
            for i in range(1, 17):
                self.assertFalse(engine.blob_store.is_pinned(shas_18[i]))
            self.assertTrue(engine.blob_store.is_pinned(shas_18[17]))

            # Dropping `"scratch_lru"` unpins `shas_18[17]`; dropping `"live_pinned_0"` unpins `shas_18[0]` AND unbinds `bank_0`:
            self.assertTrue(engine.drop_kv_slot("scratch_lru"))
            self.assertFalse(engine.blob_store.is_pinned(shas_18[17]))
            self.assertTrue(engine.drop_kv_slot("live_pinned_0"))
            self.assertFalse(engine.blob_store.is_pinned(shas_18[0]))
            self.assertIsNone(bank_0._embed_patch_matrix)

            # `drop_kv_slots_prefix` also releases all overlay pins on dropped slots:
            for idx_p, s_id in enumerate(("batch42/a", "batch42/b")):
                engine.select_kv_slot(s_id)
                engine.resolve_slot_sidecar_bank(
                    slot_id=s_id, req={"cartridge_blob_sha256": shas_18[idx_p + 1]}
                )
                self.assertTrue(engine.blob_store.is_pinned(shas_18[idx_p + 1]))
            dropped = engine.drop_kv_slots_prefix("batch42/")
            self.assertEqual(dropped, ["batch42/a", "batch42/b"])
            self.assertFalse(engine.blob_store.is_pinned(shas_18[1]))
            self.assertFalse(engine.blob_store.is_pinned(shas_18[2]))

    def test_r2_20_fresh_slot_overlay_binding_blobstore_pin_and_visit48_sidecar(self) -> None:
        """Generation binds slot overlays. Visit48 can inspect an arm without binding its weights."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "tight_blobs"
            _, _, engine = fresh_mini_engine(blob_dir=blob_dir)

            # Configure a tight-cap `BlobStore` (`min_retain_age_s=0.0`) so unpinned blobs are evicted immediately:
            ov_manifest = sample_cartridge_manifest(64)
            ov_manifest["widened_slots"] = 4
            strong_gate = [1.25 if i % 2 == 0 else -1.25 for i in range(64)]
            ov_manifest["banks"]["OrientTrunk"] = {
                "17@2": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "w_gate": [strong_gate],
                        "w_up": [[1.5] * 64],
                        "w_down": [[1.1] for _ in range(64)],
                        "post_conv_calibrated": True,
                    }
                ]
            }
            ov_manifest["vocab_patches"] = [
                {
                    "token_id": 77,
                    "label": "target_77",
                    "token_str": "t77",
                    "embed_row": [0.75] * 64,
                    "unembed_row": [18.0] * 64,
                }
            ]
            ov_bytes = json.dumps(ov_manifest).encode("utf-8")
            tight_store = BlobStore(
                blob_dir,
                max_total_bytes=len(ov_bytes) * 2 + 128,
                min_retain_age_s=0.0,
            )
            engine.blob_store = tight_store

            ov_sha, _ = tight_store.put_bytes(ov_bytes)
            unpinned_sha, _ = tight_store.put_bytes(b"u" * len(ov_bytes))

            prompt_ids = [TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, TOK_END_MESSAGE]
            self.assertNotIn("brand_new_prefill", engine._kv_slots)

            # 1. `prefill` on brand-new unseen `kv_slot` with `cartridge_overlay = ov_sha`:
            pre_resp = handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": "brand_new_prefill",
                    "bank": "OrientTrunk",
                    "token_batches": [prompt_ids],
                    "reset_kv": True,
                    "cartridge_overlay": ov_sha,
                },
            )
            self.assertEqual(pre_resp["status"], "prefilled")
            slot_pre = engine._kv_slots["brand_new_prefill"]
            self.assertEqual(slot_pre.overlay_key, ov_sha)
            self.assertIsNotNone(slot_pre.sidecar_override)
            self.assertTrue(tight_store.is_pinned(ov_sha))

            # Trigger tight-cap `BlobStore` LRU eviction with filler blobs: `unpinned_sha` evicts while `ov_sha` stays pinned!
            for filler_i in range(4):
                tight_store.put_bytes(f"filler-{filler_i}-".encode("utf-8") * (len(ov_bytes) // 8 + 16))
            self.assertIsNone(tight_store.head(unpinned_sha))
            self.assertIsNotNone(tight_store.head(ov_sha))

            # Subsequent calls on `"brand_new_prefill"` OMITTING `cartridge_overlay` retain `ov_sha`
            # (compare against a clean stock slot `"stock_ctrl"` on identical tokens):
            handle_inkling_worker_request(
                engine,
                {"op": "prefill", "kv_slot": "stock_ctrl", "bank": "OrientTrunk", "token_batches": [prompt_ids], "reset_kv": True},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "consume_token", "kv_slot": "brand_new_prefill", "bank": "OrientTrunk", "token_id": 43},
            )
            handle_inkling_worker_request(
                engine,
                {"op": "consume_token", "kv_slot": "stock_ctrl", "bank": "OrientTrunk", "token_id": 43},
            )
            self.assertFalse(
                torch.allclose(
                    engine._kv_slots["brand_new_prefill"].last_logits,
                    engine._kv_slots["stock_ctrl"].last_logits,
                ),
                "Fresh-slot overlay was lost on subsequent overlay-omitted consume_token!",
            )
            samp_ov = handle_inkling_worker_request(
                engine,
                {
                    "op": "sample_token",
                    "kv_slot": "brand_new_prefill",
                    "bank": "OrientTrunk",
                    "allowed_token_ids": [77, 78],
                    "temperature": 0.0,
                },
            )
            self.assertEqual(samp_ov["status"], "sampled_token")
            self.assertEqual(engine._kv_slots["brand_new_prefill"].overlay_key, ov_sha)

            # 2. `consume_token` on a brand-new unseen `kv_slot` with `cartridge_overlay = ov_sha`:
            self.assertNotIn("brand_new_consume", engine._kv_slots)
            cons_fresh = handle_inkling_worker_request(
                engine,
                {
                    "op": "consume_token",
                    "kv_slot": "brand_new_consume",
                    "bank": "OrientTrunk",
                    "token_id": 77,
                    "cartridge_overlay": ov_sha,
                },
            )
            self.assertEqual(cons_fresh["status"], "consumed_token")
            self.assertEqual(engine._kv_slots["brand_new_consume"].overlay_key, ov_sha)
            self.assertIsNotNone(engine._kv_slots["brand_new_consume"].sidecar_override)

            # 3. `capture_visit48_sidecar` on brand-new unseen `kv_slot` honors `cartridge_overlay` & `use_stock_overlay`:
            v48_ov_path = tmp_path / "v48_ov.safetensors"
            v48_stock_path = tmp_path / "v48_stock.safetensors"
            self.assertNotIn("brand_new_v48_ov", engine._kv_slots)
            r_v48_ov = handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "kv_slot": "brand_new_v48_ov",
                    "output_safetensors_path": str(v48_ov_path),
                    "spans": [{"bank": "OrientTrunk", "token_ids": [41, 77]}],
                    "cartridge_overlay": ov_sha,
                },
            )
            self.assertEqual(r_v48_ov["status"], "captured_visit48_sidecar")
            self.assertNotIn("brand_new_v48_ov", engine._kv_slots)
            active_id = engine._active_kv_slot_id
            cache_len = slot_pre.cache_seq_len()
            for request, error in [
                ({"use_stock_overlay": True}, "requires output"),
                ({"use_stock_overlay": True, "spans": [{"bank": "Base", "token_ids": [42]}],
                  "output_safetensors_path": str(tmp_path / "cross_arm.safetensors")}, "same overlay"),
            ]:
                with self.assertRaisesRegex(ValueError, error):
                    engine.capture_visit48_sidecar(request, kv_slot="brand_new_prefill")
                self.assertEqual(engine._active_kv_slot_id, active_id)
                self.assertEqual(slot_pre.overlay_key, ov_sha)
                self.assertEqual(slot_pre.cache_seq_len(), cache_len)
                self.assertTrue(tight_store.is_pinned(ov_sha))

            # Mount `ov_sha` globally, then run `capture_visit48_sidecar` on brand-new `"brand_new_v48_stock"`
            # with `use_stock_overlay=True` — its DLA tensor MUST differ from the `ov_sha` run!
            engine.drop_kv_slots_prefix("brand_new_")
            engine.drop_kv_slot("stock_ctrl")
            engine.reload_cartridge_bundle(ov_sha)
            r_v48_stock = handle_inkling_worker_request(
                engine,
                {
                    "op": "capture_visit48_sidecar",
                    "kv_slot": "brand_new_v48_stock",
                    "output_safetensors_path": str(v48_stock_path),
                    "spans": [{"bank": "OrientTrunk", "token_ids": [41, 77]}],
                    "use_stock_overlay": True,
                },
            )
            self.assertEqual(r_v48_stock["status"], "captured_visit48_sidecar")
            self.assertNotIn("brand_new_v48_stock", engine._kv_slots)
            with (
                safe_open(str(v48_ov_path), framework="pt", device="cpu") as sf_ov,
                safe_open(str(v48_stock_path), framework="pt", device="cpu") as sf_st,
            ):
                self.assertFalse(
                    torch.allclose(sf_ov.get_tensor("dla_visit_48"), sf_st.get_tensor("dla_visit_48")),
                    "capture_visit48_sidecar ignored per-slot cartridge_overlay / use_stock_overlay!",
                )

            # 4. B5 regression: ordinary `prefill`/`consume_token` rebind without `reset_kv` marks warm cache
            #    `__mixed__` (or retains original `compiled_overlay_sha` on empty-batch rebind) and is rejected
            #    before warm diagnostic reads; failed `reload_cartridge_bundle` bind restores previous arm!
            handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": "b5_mixed",
                    "bank": "OrientTrunk",
                    "cartridge_overlay": ov_sha,
                    "token_batches": [[41, 42]],
                    "reset_kv": True,
                },
            )
            self.assertEqual(engine._kv_slots["b5_mixed"].compiled_overlay_sha, ov_sha)
            # Rebind pointer via empty-batch prefill (`reset_kv=False`) under stock:
            handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": "b5_mixed",
                    "bank": "Base",
                    "use_stock_overlay": True,
                    "token_batches": [],
                    "reset_kv": False,
                },
            )
            with self.assertRaisesRegex(ValueError, "compiled_overlay_sha"):
                engine.capture_visit48_sidecar(
                    {
                        "use_stock_overlay": True,
                        "spans": [{"bank": "Base", "token_ids": [43]}],
                        "output_safetensors_path": str(tmp_path / "b5_rebind.safetensors"),
                    },
                    kv_slot="b5_mixed",
                )
            with self.assertRaisesRegex(ValueError, "compiled_overlay_sha"):
                engine.probe_patchscopes_passes(
                    {"use_stock_overlay": True, "source_cursor": -1, "max_new_tokens": 2},
                    kv_slot="b5_mixed",
                )
            # Forward additional token under stock (`reset_kv=False`) -> `__mixed__` rejected under BOTH stock & ov_sha:
            handle_inkling_worker_request(
                engine,
                {
                    "op": "consume_token",
                    "kv_slot": "b5_mixed",
                    "bank": "Base",
                    "token_id": 44,
                    "use_stock_overlay": True,
                },
            )
            self.assertEqual(engine._kv_slots["b5_mixed"].compiled_overlay_sha, "__mixed__")
            for probe_ov in ({"use_stock_overlay": True}, {"cartridge_overlay": ov_sha}):
                with self.assertRaisesRegex(ValueError, "__mixed__"):
                    engine.probe_patchscopes_passes(
                        {**probe_ov, "source_cursor": -1, "max_new_tokens": 2},
                        kv_slot="b5_mixed",
                    )

            # Transactional `reload_cartridge_bundle` on `bind_model` failure:
            engine.drop_kv_slot("b5_mixed")
            prev_bank = engine.sidecar_bank
            prev_sha = engine.runtime_provenance["cartridge_sha256"]
            alt_cart = sample_cartridge_manifest(64)
            first_site_entries = next(iter(alt_cart["banks"]["OrientTrunk"].values()))
            first_site_entries[0]["slot_lo"] = int(first_site_entries[0]["slot_lo"])
            alt_cart["_test_nonce"] = "b5_alt_bundle"
            alt_sha, _ = tight_store.put_bytes(json.dumps(alt_cart).encode("utf-8"))
            orig_bind = prev_bank.__class__.bind_model

            def _fail_new_bind(self_sb: object, *args: object, **kwargs: object) -> object:
                if self_sb is not prev_bank:
                    raise RuntimeError("simulated bind_model failure")
                return orig_bind(self_sb, *args, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(prev_bank.__class__, "bind_model", new=_fail_new_bind):
                with self.assertRaisesRegex(RuntimeError, "simulated bind_model failure"):
                    engine.reload_cartridge_bundle(alt_sha)
            self.assertIs(engine.sidecar_bank, prev_bank)
            self.assertEqual(engine.runtime_provenance["cartridge_sha256"], prev_sha)
            self.assertTrue(tight_store.is_pinned(ov_sha))


if __name__ == "__main__":
    unittest.main()
