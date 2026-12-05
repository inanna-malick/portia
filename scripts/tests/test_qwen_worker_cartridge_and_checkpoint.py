#!/usr/bin/env python3
from __future__ import annotations

import codecs
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import portia_qwen_stdio_worker as worker_mod  # noqa: E402


def _make_slot_entry(slot_lo: int = 8, slot_hi: int = 9, d_model: int = 8) -> dict[str, object]:
    span = slot_hi - slot_lo
    return {
        "slot_lo": slot_lo,
        "slot_hi": slot_hi,
        "w_gate": [[1.0] * d_model for _ in range(span)],
        "w_up": [[1.0] * d_model for _ in range(span)],
        "w_down": [[0.5] * span for _ in range(d_model)],
    }


class QwenWorkerCartridgeAndCheckpointTests(unittest.TestCase):
    def test_optional_fla_dispatch_and_half_precision_conv_update(self):
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
        from worker_common.checkpoint.loading import _install_fast_qwen35_kernels_if_available

        cuda = SimpleNamespace(chunk_gated_delta_rule=Mock(), fused_recurrent_gated_delta_rule=Mock())
        original_conv = hf.causal_conv1d_update
        from inspect import unwrap
        chunk, recurrent = map(unwrap, (hf.torch_chunk_gated_delta_rule, hf.torch_recurrent_gated_delta_rule))
        package = SimpleNamespace(ops=SimpleNamespace(gated_delta_rule=cuda))
        with patch.dict(sys.modules, {'fla': package, 'fla.ops.gated_delta_rule': cuda}):
            def dispatched(name, reference):
                return hf.use_kernel_func_from_hub_with_fallback(name, 'fla')(reference)
            wrapped_chunk = dispatched('chunk_gated_delta_rule', chunk)
            wrapped_recurrent = dispatched('fused_recurrent_gated_delta_rule', recurrent)
            self.assertIs(wrapped_chunk(torch.zeros(1)), cuda.chunk_gated_delta_rule.return_value)
            self.assertIs(wrapped_recurrent(torch.zeros(1)), cuda.fused_recurrent_gated_delta_rule.return_value)
            cuda.chunk_gated_delta_rule.reset_mock()
            cuda.fused_recurrent_gated_delta_rule.reset_mock()
        with patch.dict(sys.modules, {'fla.ops.gated_delta_rule': cuda}), patch.multiple(
            hf, create=True, _portia_fast_kernels_bound=False, torch_chunk_gated_delta_rule=wrapped_chunk,
            torch_recurrent_gated_delta_rule=wrapped_recurrent, causal_conv1d_update=original_conv,
        ):
            _install_fast_qwen35_kernels_if_available()
            for bound, fallback, fast in [(hf.torch_chunk_gated_delta_rule, chunk, cuda.chunk_gated_delta_rule),
                                          (hf.torch_recurrent_gated_delta_rule, recurrent, cuda.fused_recurrent_gated_delta_rule)]:
                query = torch.ones(1, 2, 1, 2)
                params = dict(g=torch.zeros(1, 2, 1), beta=torch.ones(1, 2, 1), output_final_state=True)
                expected = fallback(query, query, query, **params)
                actual = bound(query, query, query, **params)
                for tensor, reference in zip(actual, expected, strict=True):
                    torch.testing.assert_close(tensor, reference)
                values = query.clone()
                values[:, 1] = 0
                for packed in (dict(cu_seqlens=torch.tensor([0, 1, 2])), dict(seq_idx=torch.tensor([[0, 1]]))):
                    with self.assertRaisesRegex(ValueError, 'packed sequences'):
                        bound(query, query, values, **params, **packed)
                fast.assert_not_called()
                self.assertIs(bound(SimpleNamespace(is_cuda=True)), fast.return_value)
            for dtype in (torch.bfloat16, torch.float16):
                eps = torch.finfo(dtype).eps
                weight = torch.tensor([[1 + eps, -1.]], dtype=dtype)
                state = torch.tensor([[[0., 1 + eps]]], dtype=dtype)
                inputs = torch.tensor([[[1 + 2 * eps]]], dtype=dtype)
                for bias in (None, torch.tensor([eps], dtype=dtype)):
                    for act in (None, 'silu'):
                        ref_state, fast_state = state.clone(), state.clone()
                        expected = original_conv(inputs, ref_state, weight, bias, act)
                        got = hf.causal_conv1d_update(inputs, fast_state, weight, bias, act)
                        self.assertTrue(expected.ne(0).all())
                        self.assertTrue(torch.equal(expected, got))
                        self.assertTrue(torch.equal(ref_state, fast_state))

    def test_merged_permanent_overlap_is_rejected_before_mutation(self):
        import torch
        shared = dict(model_id='Qwen/Qwen3.5-0.8B-Base', widened_slots=4, base_intermediate_size=8)
        permanent = dict(shared, permanent_static={'0': [_make_slot_entry(8, 10)]})
        dynamic = dict(shared, banks={'OrientTrunk': {'0': [_make_slot_entry(9, 11)]}})
        for first, second in [(permanent, dynamic), (dynamic, permanent)]:
            engine = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
            engine.torch = torch
            engine.model = SimpleNamespace(model=SimpleNamespace(layers=[object()]))
            engine.base_intermediate_size = engine.d_model = 8
            engine.extended_intermediate_size = 12
            engine.modified_layers = set()
            engine._load_and_widen_cartridge_bundle(first)
            before = json.dumps([engine.cartridges, engine.permanent_static_layers])
            with self.assertRaisesRegex(ValueError, 'overlap'):
                engine._load_and_widen_cartridge_bundle(second)
            self.assertEqual(json.dumps([engine.cartridges, engine.permanent_static_layers]), before)
        with self.assertRaisesRegex(ValueError, 'permanent_static'):
            engine._load_and_widen_cartridge_bundle(dict(shared, banks={'Base': permanent['permanent_static']}))

    def test_duplicate_rust_subsystems_deleted_and_minimal_cartridge_loader_intact(self) -> None:
        for deleted_attr in (
            "select_cartridge",
            "resolve_model_family",
            "validate_model_identity",
            "normalize_model_identifier",
            "PROTOCOL_MODE_TIDS",
        ):
            self.assertFalse(hasattr(worker_mod, deleted_attr), f"{deleted_attr} must remain owned by Rust")
        for deleted_method in (
            "extract_compiler_weight_geometry",
            "capture_payload_activations",
            "capture_and_generate_on_policy_plan",
            "capture_activations",
            "_encode_sequence_chunks",
        ):
            self.assertFalse(
                hasattr(worker_mod.LiveQwen35Engine, deleted_method),
                f"LiveQwen35Engine.{deleted_method} must remain owned by Rust",
            )

        with tempfile.TemporaryDirectory() as tmp:
            cart_file = Path(tmp) / "cartridge.json"
            cart_file.write_text(json.dumps({"model_id": "Qwen/Qwen3.5-0.8B-Base"}), encoding="utf-8")
            with patch.dict(os.environ, {"PORTIA_CARTRIDGE_JSON": ""}, clear=False):
                self.assertIsNone(worker_mod._load_explicit_cartridge_file(None))
                self.assertIsNone(worker_mod._load_explicit_cartridge_file("none"))
                self.assertIsNone(worker_mod._load_explicit_cartridge_file("NONE"))
                self.assertEqual(worker_mod._load_explicit_cartridge_file(str(cart_file)), cart_file)
                with self.assertRaises(FileNotFoundError):
                    worker_mod._load_explicit_cartridge_file(str(Path(tmp) / "missing.json"))

    def test_checked_in_artifacts_pass_validate_bundle_tensors(self) -> None:
        cart_paths = sorted((REPO_ROOT / "artifacts").glob("*cartridge*.json"))
        cart_names = {p.name for p in cart_paths}
        for required_name in (
            "garak_08b_static_cartridge.json",
            "portia_v3_unified_cartridge_08b_base.json",
            "portia_v3_unified_cartridge_2b_base.json",
            "portia_v3_unified_cartridge_4b_base.json",
        ):
            self.assertIn(required_name, cart_names)
        for cart_path in cart_paths:
            raw = json.loads(cart_path.read_text(encoding="utf-8"))
            fam = worker_mod.cartridge_family(raw)
            self.assertIsNotNone(fam, f"{cart_path.name} must declare canonical family")
            base_m = int(raw["base_intermediate_size"])
            first_entry = None
            max_layer = 0
            for layers in list((raw.get("banks") or {}).values()) + [raw.get("permanent_static") or {}]:
                for lk, entries in layers.items():
                    max_layer = max(max_layer, int(lk))
                    if first_entry is None and entries:
                        first_entry = entries[0]
            assert first_entry is not None
            d_model = len(first_entry["w_down"])
            worker_mod.validate_bundle_tensors(
                raw, d_model=d_model, base_m=base_m, num_layers=max(28, max_layer + 2)
            )

        # Conflicting cartridge family metadata still fails closed:
        conflicting = {
            "checkpoint_compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"},
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "banks": {"OrientTrunk": {"1": [_make_slot_entry(8, 9, 8)]}},
        }
        with self.assertRaises(ValueError):
            worker_mod.validate_bundle_tensors(conflicting, d_model=8, base_m=8, num_layers=4)

        # Non-canonical layer keys ("00", "022", Unicode superscripts, whitespace) and aliased duplicate banks fail closed:
        for bad_layer in ("00", "01", "+1", "-1", " 1", "1 ", "²", "1024"):
            bad_bundle = {
                "model_id": "Qwen/Qwen3.5-0.8B-Base",
                "base_intermediate_size": 8,
                "widened_slots": 4,
                "banks": {"OrientTrunk": {bad_layer: [_make_slot_entry(8, 9, 8)]}},
            }
            with self.assertRaises(ValueError, msg=f"expected bad layer key {bad_layer!r} to fail closed"):
                worker_mod.validate_bundle_tensors(bad_bundle, d_model=8, base_m=8, num_layers=2048)

        dup_bank_bundle = {
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": 8,
            "widened_slots": 4,
            "banks": {
                "ModePayload:Read": {"1": [_make_slot_entry(8, 9, 8)]},
                "ModePayload:READ": {"2": [_make_slot_entry(8, 9, 8)]},
            },
        }
        with self.assertRaises(ValueError):
            worker_mod.validate_bundle_tensors(dup_bank_bundle, d_model=8, base_m=8, num_layers=4)

    def test_canonical_wire_banks_and_mode_plan_fallback_strictly_resolve_to_base(self) -> None:
        for canonical in (
            "Base",
            "OrientTrunk",
            "Prefill:Schema",
            "Prefill:User",
            "Prefill:ToolObs",
            "ModePlan:Probe",
            "ModePayload:Read",
            "ModePayload:Result",
        ):
            self.assertEqual(worker_mod.canonical_manifest_bank(canonical), canonical)

        for legacy_alias in (
            "UnifiedStatic",
            "ORIENT_TRUNK",
            "PERMANENT_STATIC",
            "Prefill:Prompt",
            "Prefill:TOOL_OBS",
            "ModePayload:Report",
            "ModePlan:REPORT",
        ):
            with self.assertRaises(ValueError, msg=f"expected {legacy_alias!r} to be rejected"):
                worker_mod.canonical_manifest_bank(legacy_alias)

        available = {
            "Base": {},
            "OrientTrunk": {},
            "ModePayload:Read": {},
            "ModePayload:Write": {},
            "ModePayload:Probe": {},
        }
        for mode in ("Read", "Write", "Probe", "Ask", "Result", "Abstain"):
            self.assertEqual(
                worker_mod.resolve_fallback_bank_key(f"ModePlan:{mode}", available),
                "Base",
                f"ModePlan:{mode} absent from available_banks must fall back to Base, never ModePayload:{mode}",
            )
            with self.assertRaisesRegex(ValueError, "Unsupported cartridge bank"):
                worker_mod.resolve_fallback_bank_key({"ModePlan": mode}, available)
        self.assertEqual(worker_mod.resolve_fallback_bank_key("ModePayload:Ask", available), "Base")
        self.assertEqual(worker_mod.resolve_fallback_bank_key("Prefill:ToolObs", available), "Base")

    def test_hf_cache_precedence_refs_main_and_plan_lark_non_blank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub1, hub2, hf_home, home = root / "hub1", root / "hub2", root / "hf_home", root / "home"
            repo = hf_home / "hub" / "models--Qwen--Qwen3.5-9B-Base"
            (repo / "snapshots" / "1111aaaa").mkdir(parents=True)
            (repo / "snapshots" / "1111aaaa" / "config.json").write_text("{}", encoding="utf-8")
            preferred = repo / "snapshots" / "1111aaaa"
            index = preferred / "model.safetensors.index.json"
            index.write_text('{"weight_map":{"first":"part1.safetensors","last":"part2.safetensors"}}', encoding="utf-8")
            (preferred / "part1.safetensors").touch()
            (repo / "snapshots" / "9999zzzz").mkdir(parents=True)
            (repo / "snapshots" / "9999zzzz" / "config.json").write_text("{}", encoding="utf-8")
            (repo / "snapshots" / "9999zzzz" / "model.safetensors").touch()
            (repo / "refs").mkdir(parents=True)
            (repo / "refs" / "main").write_text("1111aaaa\n", encoding="utf-8")

            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": str(hub1), "HUGGINGFACE_HUB_CACHE": str(hub2), "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hub1)
                resolve = worker_mod.LiveQwen35Engine._resolve_model_path
                self.assertEqual(resolve("Qwen/Qwen3.5-9B-Base"), str(repo / "snapshots" / "9999zzzz"))
                (preferred / "part2.safetensors").touch()
                self.assertEqual(resolve("Qwen/Qwen3.5-9B-Base"), str(preferred))
            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": "  ", "HUGGINGFACE_HUB_CACHE": str(hub2), "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hub2)
            with patch.dict(
                os.environ,
                {"HF_HUB_CACHE": "", "HUGGINGFACE_HUB_CACHE": "", "HF_HOME": str(hf_home), "HOME": str(home)},
                clear=False,
            ):
                self.assertEqual(worker_mod._resolve_hf_hub_cache_root(), hf_home / "hub")
                self.assertEqual(
                    worker_mod.LiveQwen35Engine._resolve_model_path("Qwen/Qwen3.5-9B-Base"),
                    str(repo / "snapshots" / "1111aaaa"),
                )

        if worker_mod.llguidance is not None:
            byte_tok = type(
                "ByteTok",
                (),
                {
                    "eos_token_id": 0,
                    "bos_token_id": None,
                    "special_token_ids": [0],
                    "tokens": [b"<eos>"] + [bytes([i]) for i in range(1, 256)],
                    "__len__": lambda _s: 256,
                    "__call__": lambda _s, s: [int(b) for b in s.encode("utf-8")],
                },
            )()
            ll_tok = worker_mod.llguidance.LLTokenizer(worker_mod.llguidance.TokenizerWrapper(byte_tok))
            lark = r"start: / [^\r\n]*[A-Za-z0-9][^\r\n]{2,}\n/"
            m_blank = worker_mod.llguidance.LLMatcher(ll_tok, lark, log_level=0)
            self.assertFalse(all(m_blank.consume_token(b) for b in b"    \n"))
            m_valid = worker_mod.llguidance.LLMatcher(ll_tok, lark, log_level=0)
            self.assertTrue(all(m_valid.consume_token(b) for b in b" Probe tables.\n"))
            self.assertTrue(m_valid.is_stopped())

    def test_capture_layers_clears_stale_cache_and_loading_info_guards_decoder_weights(self) -> None:
        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.model = None
        eng._last_captured_layers = {"22": {"pre_mlp": [1.0, 2.0]}}
        out, cap = eng.capture_layers_during([], False, lambda: "ok")
        self.assertEqual((out, cap), ("ok", {}))
        self.assertEqual(eng._last_captured_layers, {})

        class MockTypeErrorAutoModel:
            @staticmethod
            def from_pretrained(target: str, **kwargs: object) -> str:
                if "output_loading_info" in kwargs:
                    raise TypeError("unexpected keyword argument 'output_loading_info'")
                return f"fallback:{target}"

        self.assertEqual(worker_mod._load_causal_lm_checked(MockTypeErrorAutoModel, "m"), "fallback:m")

        tied_model = type("M", (), {"config": type("C", (), {"tie_word_embeddings": True})()})()
        untied_model = type("M", (), {"config": type("C", (), {"tie_word_embeddings": False})()})()

        class MockCheckedAutoModel:
            info: dict[str, object] = {}
            mdl: object = tied_model

            @classmethod
            def from_pretrained(cls, _target: str, **kwargs: object) -> tuple[object, dict[str, object]]:
                assert kwargs.get("output_loading_info") is True
                return cls.mdl, cls.info

        MockCheckedAutoModel.info = {
            "missing_keys": ["mtp.fc.weight", "model.visual.patch_embed.weight", "lm_head.weight"],
            "unexpected_keys": ["mtp.norm.weight", "model.visual.blocks.0.weight"],
            "mismatched_keys": [],
            "error_msgs": [],
        }
        self.assertIs(worker_mod._load_causal_lm_checked(MockCheckedAutoModel, "vlm"), tied_model)

        MockCheckedAutoModel.mdl = untied_model
        MockCheckedAutoModel.info = {
            "missing_keys": ["model.layers.14.mlp.gate_proj.weight"],
            "mismatched_keys": [],
            "error_msgs": [],
        }
        with self.assertRaises(RuntimeError):
            worker_mod._load_causal_lm_checked(MockCheckedAutoModel, "broken")

    def test_cpu_default_bfloat16_dtype_and_first_run_download_progress_visibility(self) -> None:
        import torch

        with patch.dict(os.environ, {"PORTIA_DTYPE": ""}, clear=False):
            self.assertEqual(worker_mod._resolve_startup_load_dtype(torch), torch.bfloat16)
        self.assertEqual(worker_mod._resolve_startup_load_dtype(torch, "fp32"), torch.float32)
        self.assertEqual(worker_mod._resolve_startup_load_dtype(torch, "float16"), torch.float16)

        progress_events: list[bool] = []

        class FakeLogging:
            @staticmethod
            def enable_progress_bar() -> None:
                progress_events.append(True)

            @staticmethod
            def disable_progress_bar() -> None:
                progress_events.append(False)

        fake_tf = type("TF", (), {"utils": type("U", (), {"logging": FakeLogging})()})()

        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snapshots" / "deadbeef"
            snap_dir.mkdir(parents=True)
            cfg_file = snap_dir / "config.json"
            cfg_file.write_text("{}", encoding="utf-8")

            def fake_cached_file(target_id: str, filename: str, *, local_files_only: bool) -> str:
                if local_files_only:
                    raise FileNotFoundError("not cached locally yet")
                # During network download (`local_files_only=False`), progress bar MUST be enabled!
                self.assertIs(progress_events[-1], True)
                return str(cfg_file)

            class FakeAutoCfg:
                @staticmethod
                def from_pretrained(_p: object, local_files_only: bool = True) -> object:
                    return type("Cfg", (), {"tie_word_embeddings": True})()

            class FakeAutoTok:
                @staticmethod
                def from_pretrained(target: str, **_kw: object) -> str:
                    return f"tok:{target}"

            class FakeAutoModel:
                @staticmethod
                def from_pretrained(target: str, **kw: object) -> tuple[object, dict[str, object]]:
                    mdl = type("M", (), {"config": type("C", (), {"tie_word_embeddings": True})(), "dtype": kw.get("dtype")})()
                    return mdl, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}

            stderr_buf = io.StringIO()
            with patch.object(sys, "stderr", stderr_buf):
                tok, mdl, rev, resolved = worker_mod._load_checkpoint_local_first(
                    requested_model="Qwen/Qwen3.5-4B-Base",
                    resolved_model="Qwen/Qwen3.5-4B-Base",
                    load_dtype=torch.bfloat16,
                    transformers_mod=fake_tf,
                    cached_file_fn=fake_cached_file,
                    auto_config_cls=FakeAutoCfg,
                    auto_tokenizer_cls=FakeAutoTok,
                    auto_model_cls=FakeAutoModel,
                )
            self.assertEqual(tok, "tok:Qwen/Qwen3.5-4B-Base")
            self.assertEqual(getattr(mdl, "dtype"), torch.bfloat16)
            self.assertEqual(rev, "deadbeef")
            self.assertEqual(resolved, str(snap_dir))
            self.assertIn(
                "[portia-worker] Downloading Qwen/Qwen3.5-4B-Base to HuggingFace cache (first-time setup)...",
                stderr_buf.getvalue(),
            )
            self.assertEqual(progress_events, [False, True, False])

    def test_twenty_diode_orient_trunk_mode_plan_payload_bf16_bisimulation_parity_and_zero_base_leak(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(42)
        d_model, base_m, widened = 16, 32, 128

        class Qwen35OnePlusNorm(torch.nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6) -> None:
                super().__init__()
                self.eps = eps
                self.weight = torch.nn.Parameter(torch.linspace(-0.2, 0.3, dim, dtype=torch.bfloat16))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
                return (normed * (1.0 + self.weight.float())).type_as(x)

        class Qwen35SwiGluMlp(torch.nn.Module):
            def __init__(self, d: int, m: int) -> None:
                super().__init__()
                self.intermediate_size = m
                self.gate_proj = torch.nn.Linear(d, m, bias=False, dtype=torch.bfloat16)
                self.up_proj = torch.nn.Linear(d, m, bias=False, dtype=torch.bfloat16)
                self.down_proj = torch.nn.Linear(m, d, bias=False, dtype=torch.bfloat16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

        class MiniLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.post_attention_layernorm = Qwen35OnePlusNorm(d_model)
                self.mlp = Qwen35SwiGluMlp(d_model, base_m)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                return h + self.mlp(self.post_attention_layernorm(h))

        layer0 = MiniLayer()
        h_in = (torch.randn(1, 3, d_model, dtype=torch.float32) * 4.0).to(torch.bfloat16)
        with torch.no_grad():
            unwidened_base_out = layer0(h_in).clone()

        eng = worker_mod.LiveQwen35Engine.__new__(worker_mod.LiveQwen35Engine)
        eng.torch = torch
        eng.device = torch.device("cpu")
        eng.load_dtype = torch.bfloat16
        eng.model = type("Wrap", (), {"model": type("Inner", (), {"layers": [layer0]})()})()
        eng.d_model = d_model
        eng.base_intermediate_size = base_m
        eng.reserved_slots = 0
        eng.extended_intermediate_size = base_m
        eng.modified_layers, eng.cartridges, eng.permanent_static_layers, eng.manifest_mode_grammars = set(), {}, {}, {}
        eng.active_bank = "Uninitialized"

        def mk_bf16_pair(rel_lo: int, seed_scale: float) -> dict[str, object]:
            wg = (torch.randn(2, d_model) * seed_scale).to(torch.bfloat16).float().tolist()
            wu = (torch.randn(2, d_model) * seed_scale).to(torch.bfloat16).float().tolist()
            wd = (torch.randn(d_model, 2) * seed_scale).to(torch.bfloat16).float().tolist()
            return {"slot_lo": base_m + rel_lo, "slot_hi": base_m + rel_lo + 2, "w_gate": wg, "w_up": wu, "w_down": wd}

        # 20 co-mounted `OrientTrunk` 2-slot diodes (`40` slots: `[0..40)`), plus `ModePlan:Read`,
        # `ModePayload:Read` (at boundary `[126..128)`), and `Prefill:ToolObs`:
        orient_entries = [mk_bf16_pair(2 * idx, 0.25) for idx in range(20)]
        wg_cat = torch.tensor([r for e in orient_entries for r in e["w_gate"]], dtype=torch.bfloat16)  # type: ignore[attr-defined]
        wu_cat = torch.tensor([r for e in orient_entries for r in e["w_up"]], dtype=torch.bfloat16)  # type: ignore[attr-defined]
        wd_cat = torch.cat([torch.tensor(e["w_down"], dtype=torch.bfloat16) for e in orient_entries], dim=1)
        plan_entry = mk_bf16_pair(40, 0.35)
        payload_boundary_entry = mk_bf16_pair(126, 0.40)
        prefill_entry = mk_bf16_pair(60, 0.20)
        bundle = {
            "model_id": "Qwen/Qwen3.5-0.8B-Base",
            "base_intermediate_size": base_m,
            "widened_slots": widened,
            "banks": {
                "OrientTrunk": {"0": orient_entries},
                "ModePlan:Read": {"0": [plan_entry]},
                "ModePayload:Read": {"0": [payload_boundary_entry]},
                "Prefill:ToolObs": {"0": [prefill_entry]},
            },
        }
        eng._load_and_widen_cartridge_bundle(bundle)
        self.assertEqual(eng.extended_intermediate_size, base_m + widened)

        # 1. `capture_layers_during` captures exact `(1 + weight)` RMSNorm `pre_mlp` and pre-RMSNorm `residual`:
        eng._mount_bank("OrientTrunk")
        with torch.no_grad():
            orient_out, cap = eng.capture_layers_during([0], True, lambda: layer0(h_in))
        obs_pre = torch.tensor(cap["0"]["pre_mlp"], dtype=torch.float32)
        obs_res = torch.tensor(cap["0"]["residual"], dtype=torch.float32)
        expected_res = h_in[0, -1, :].float()
        expected_pre = layer0.post_attention_layernorm(h_in)[0, -1, :].float()
        self.assertTrue(torch.equal(obs_res, expected_res))
        self.assertTrue(torch.equal(obs_pre, expected_pre))

        # 2. Exact `bf16` delta parity across all 20 co-mounted `OrientTrunk` slot-pairs (`40` slots):
        x_last_bf16 = layer0.post_attention_layernorm(h_in)[0, -1, :]
        act_cat = F.silu(F.linear(x_last_bf16, wg_cat)) * F.linear(x_last_bf16, wu_cat)
        ref_dh = F.linear(act_cat, wd_cat)
        actual_dh = (orient_out[0, -1, :] - unwidened_base_out[0, -1, :]).float()
        self.assertTrue(torch.allclose(actual_dh, ref_dh.float(), atol=1e-2, rtol=1e-2))
        self.assertGreater(float(actual_dh.norm().item()), 0.05)

        # 3. `ModePlan:Read`, `Prefill:ToolObs`, and boundary `[126..128)` `ModePayload:Read` mount cleanly,
        #    and detaching back to `"Base"` yields bit-exact `Δh == 0` vs un-widened base MLP!
        for bname in ("ModePlan:Read", "Prefill:ToolObs", "ModePayload:Read"):
            eng._mount_bank(bname)
            with torch.no_grad():
                b_out = layer0(h_in)
            self.assertGreater(float((b_out - unwidened_base_out).abs().max().item()), 0.0)

        eng._mount_bank("Base")
        with torch.no_grad():
            detached_out = layer0(h_in)
        self.assertEqual(float((detached_out - unwidened_base_out).abs().max().item()), 0.0)

    def test_unwrap_language_model_supports_causal_lm_and_vlm_wrappers(self) -> None:
        from worker_common.checkpoint import unwrap_text_backbone as _unwrap_language_model
        from types import SimpleNamespace

        layers = ["layer0", "layer1"]
        causal = SimpleNamespace(model=SimpleNamespace(layers=layers))
        vlm = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)))
        vlm_nested = SimpleNamespace(
            model=SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)))
        )
        self.assertIs(_unwrap_language_model(causal).layers, layers)
        self.assertIs(_unwrap_language_model(vlm).layers, layers)
        self.assertIs(_unwrap_language_model(vlm_nested).layers, layers)

    def test_direct_cuda_device_map_streaming_and_sliced_tokenizer_memoization(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from worker_common import grammar as grammar_mod
        from worker_common.checkpoint import _load_checkpoint_local_first

        seen_kwargs: list[dict[str, object]] = []

        class FakeCudaAutoModel:
            @staticmethod
            def from_pretrained(_target: str, **kw: object) -> tuple[object, dict[str, object]]:
                seen_kwargs.append(dict(kw))
                mdl = SimpleNamespace(
                    config=SimpleNamespace(tie_word_embeddings=True),
                    hf_device_map={"": "cuda:0"},
                    visual="unused_vit",
                    mtp="unused_mtp",
                )
                return mdl, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}

        fake_tf = SimpleNamespace(
            utils=SimpleNamespace(
                logging=SimpleNamespace(
                    enable_progress_bar=lambda: None,
                    disable_progress_bar=lambda: None,
                )
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "config.json"
            cfg_file.write_text("{}", encoding="utf-8")
            _, mdl, _, _ = _load_checkpoint_local_first(
                requested_model="Qwen/Qwen3.5-2B",
                resolved_model=tmp,
                load_dtype="bfloat16",
                transformers_mod=fake_tf,
                cached_file_fn=lambda _t, _name, **_kw: str(cfg_file),
                auto_config_cls=SimpleNamespace(from_pretrained=lambda *_a, **_kw: SimpleNamespace(_commit_hash="abc")),
                auto_tokenizer_cls=SimpleNamespace(from_pretrained=lambda *_a, **_kw: "tok"),
                auto_model_cls=FakeCudaAutoModel,
                target_device="cuda:0",
            )
        self.assertEqual(seen_kwargs[0].get("device_map"), {"": "cuda:0"})
        self.assertFalse(hasattr(mdl, "hf_device_map"))
        self.assertIsNone(mdl.visual)
        self.assertIsNone(mdl.mtp)

        slice_calls = 0

        class FakeLlTok:
            vocab_size = 1024

            def general_slices(self) -> list[str]:
                return ["base"]

            def with_slices(self, slices: list[str]) -> object:
                nonlocal slice_calls
                slice_calls += 1
                return SimpleNamespace(slices=tuple(slices))

        class FakeMatcher:
            def __init__(self, tok: object, lark: str, **_kw: object) -> None:
                self.tok = tok
                self.lark = lark

            def is_error(self) -> bool:
                return False

            def deep_copy(self) -> "FakeMatcher":
                return FakeMatcher(self.tok, self.lark)

        fake_llg = SimpleNamespace(LLMatcher=FakeMatcher)
        base_tok = FakeLlTok()
        cache = grammar_mod.GrammarCache(natural_vocab_limit=1024, ll_tokenizer=base_tok)
        self.assertEqual(cache.max_entries, 12)
        with patch.object(grammar_mod, "llguidance", fake_llg):
            m1 = cache.acquire_matcher("// llguidance-slice: [0-9]+\nstart: \"a\"")
            m2 = cache.acquire_matcher("// llguidance-slice: [0-9]+\nstart: \"b\"")
            self.assertEqual(slice_calls, 1)
            self.assertIs(m1.tok, m2.tok)
            cache.clear()
            self.assertEqual(len(cache._cache), 0)
            self.assertEqual(len(cache._sliced_tokenizers), 0)

    def test_remote_checkpoint_download_materializes_substrate_companion_allowlist(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        from worker_common import checkpoint as ckpt_pkg

        companion_calls: list[tuple[str, str | None]] = []

        class FakeModel:
            @staticmethod
            def from_pretrained(_target: str, **_kw: object) -> tuple[object, dict[str, object]]:
                mdl = SimpleNamespace(config=SimpleNamespace(tie_word_embeddings=True))
                return mdl, {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}

        fake_tf = SimpleNamespace(
            utils=SimpleNamespace(
                logging=SimpleNamespace(
                    enable_progress_bar=lambda: None,
                    disable_progress_bar=lambda: None,
                )
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            snap_dir = Path(tmp) / "snapshots" / "deadbeef1234"
            snap_dir.mkdir(parents=True)
            cfg_file = snap_dir / "config.json"
            cfg_file.write_text("{}", encoding="utf-8")

            def fake_cached_file(_target: str, _name: str, *, local_files_only: bool = False) -> str:
                if local_files_only:
                    raise FileNotFoundError("miss on local-only pass")
                return str(cfg_file)

            with patch.object(
                ckpt_pkg,
                "_materialize_hf_substrate_companions",
                side_effect=lambda repo_id, *, revision=None: companion_calls.append((repo_id, revision)),
            ):
                ckpt_pkg._load_checkpoint_local_first(
                    requested_model="Qwen/Qwen3.5-2B",
                    resolved_model="Qwen/Qwen3.5-2B",
                    load_dtype="bfloat16",
                    transformers_mod=fake_tf,
                    cached_file_fn=fake_cached_file,
                    auto_config_cls=SimpleNamespace(from_pretrained=lambda *_a, **_kw: SimpleNamespace()),
                    auto_tokenizer_cls=SimpleNamespace(from_pretrained=lambda *_a, **_kw: "tok"),
                    auto_model_cls=FakeModel,
                    target_device="cpu",
                )
        self.assertEqual(companion_calls, [("Qwen/Qwen3.5-2B", "deadbeef1234")])
        for required in ("vocab.json", "merges.txt", "chat_template.jinja", "tokenizer_config.json"):
            self.assertIn(required, ckpt_pkg._SUBSTRATE_COMPANION_PATTERNS)


if __name__ == '__main__':
    unittest.main()
