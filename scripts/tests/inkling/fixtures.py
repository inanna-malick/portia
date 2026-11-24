"""Shared miniature model, cache-comparison, HTTP, CAS, and Option-C schedule helpers for Inkling tests."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any
import unittest
import urllib.request

import httpx
import torch
import torch.nn.functional as F

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_worker.engine import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    LiveInkling2LoopEngine,
)
from inkling_worker.self_test import build_miniature_inkling_components  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def fresh_mini_engine(
    blob_dir: Path | None = None,
    *,
    cartridge_bundle: dict[str, Any] | None = None,
    use_compile: bool = False,
) -> tuple[Any, Any, LiveInkling2LoopEngine]:
    base_model, hf_tok, ll_tok = build_miniature_inkling_components()
    model = copy.deepcopy(base_model).eval()
    engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
        model,
        hf_tok,
        ll_tokenizer=ll_tok,
        cartridge_bundle=cartridge_bundle,
        use_compile=use_compile,
        blob_dir=blob_dir,
    )
    return model, hf_tok, engine


def build_bf16_mini_model(base_model: Any, *, device: torch.device | str = "cpu") -> Any:
    bf16_model = copy.deepcopy(base_model).to(device=device, dtype=torch.bfloat16).eval()
    fp32_patterns = tuple(getattr(type(bf16_model), "_keep_in_fp32_modules_strict", ()) or ())
    for name, param in bf16_model.named_parameters():
        if any(pat in name for pat in fp32_patterns):
            param.data = param.data.to(dtype=torch.float32)
    for name, buf in bf16_model.named_buffers():
        if any(pat in name for pat in fp32_patterns) and buf.is_floating_point():
            buf.data = buf.data.to(dtype=torch.float32)
    return bf16_model


def sample_cartridge_manifest(d_model: int = 64) -> dict[str, Any]:
    tok_read = int(EXO_CHANNEL_TOKEN_IDS["read"])
    norm_embed = [1.0 / (d_model**0.5)] * d_model
    norm_unembed = [1.0] * d_model
    return {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "base_intermediate_size": 32,
        "widened_slots": 4,
        "vocab_patches": [
            {
                "token_id": tok_read,
                "label": "invoke_read",
                "token_str": "<|invoke_read|>",
                "embed_row": norm_embed,
                "unembed_row": norm_unembed,
            }
        ],
        "banks": {
            "OrientTrunk": {
                "12@1": [
                    {
                        "slot_lo": 32,
                        "slot_hi": 33,
                        "pass_scale": [0.0, 0.0, 1.0],
                        "w_gate": [[0.25] * d_model],
                        "w_up": [[0.25] * d_model],
                        "w_down": [[0.15] for _ in range(d_model)],
                    }
                ]
            },
            "ExoPayload:rg": {
                "17@2": [
                    {
                        "slot_lo": 33,
                        "slot_hi": 34,
                        "w_gate": [[0.20] * d_model],
                        "w_up": [[0.30] * d_model],
                        "w_down": [[0.10] for _ in range(d_model)],
                    }
                ]
            },
        },
    }


def max_cache_and_conv_diff(cache_a: object, cache_b: object) -> tuple[float, float]:
    max_kv = 0.0
    max_conv = 0.0
    layers_a = getattr(cache_a, "layers")
    layers_b = getattr(cache_b, "layers")
    assert len(layers_a) == len(layers_b) == 48
    for idx in range(48):
        la = layers_a[idx]
        lb = layers_b[idx]
        assert bool(la.is_initialized) == bool(lb.is_initialized)
        if getattr(la, "is_sliding", False):
            assert int(la.cumulative_length) == int(lb.cumulative_length)
        if la.is_initialized and la.keys is not None:
            max_kv = max(max_kv, float((la.keys.float() - lb.keys.float()).abs().max().item()))
            max_kv = max(max_kv, float((la.values.float() - lb.values.float()).abs().max().item()))
        for s_idx in range(4):
            ca = la.conv_states.get(s_idx)
            cb = lb.conv_states.get(s_idx)
            if ca is None and cb is None:
                continue
            assert ca is not None and cb is not None
            max_conv = max(max_conv, float((ca.float() - cb.float()).abs().max().item()))
    return max_kv, max_conv


def kl_from_logits(ref_logits: torch.Tensor, approx_logits: torch.Tensor) -> float:
    log_p = F.log_softmax(ref_logits.float(), dim=-1)
    log_q = F.log_softmax(approx_logits.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).item())


def assert_all_snapshot_tensors_on_cpu(snap: object) -> int:
    count = 0
    for k, v, _, _ in getattr(snap, "swa_rings").values():
        for t in (k, v):
            if isinstance(t, torch.Tensor):
                assert t.device.type == "cpu", f"Expected CPU swa_ring tensor, got {t.device}"
                assert not t.is_pinned(), "Snapshot tensor must use pageable CPU memory (pin_memory=False)"
                count += 1
    for states_by_idx in getattr(snap, "conv_states").values():
        for t, _, _, _ in states_by_idx.values():
            if isinstance(t, torch.Tensor):
                assert t.device.type == "cpu", f"Expected CPU conv_state tensor, got {t.device}"
                assert not t.is_pinned(), "Snapshot conv_state must use pageable CPU memory (pin_memory=False)"
                count += 1
    for k, v, _ in getattr(snap, "global_kv_views").values():
        for t in (k, v):
            if isinstance(t, torch.Tensor):
                assert t.device.type == "cpu", f"Expected CPU global_kv tensor, got {t.device}"
                assert not t.is_pinned(), "Snapshot global_kv must use pageable CPU memory (pin_memory=False)"
                count += 1
    ll = getattr(snap, "last_logits")
    if isinstance(ll, torch.Tensor):
        assert ll.device.type == "cpu", f"Expected CPU last_logits, got {ll.device}"
        assert not ll.is_pinned(), "Snapshot last_logits must use pageable CPU memory (pin_memory=False)"
        count += 1
    for vh in getattr(snap, "visit41_turn_history"):
        if isinstance(vh, torch.Tensor):
            assert vh.device.type == "cpu", f"Expected CPU visit41_turn_history, got {vh.device}"
            count += 1
    return count


def assert_cache_ring_and_conv_bounds(test: unittest.TestCase, cache: object, *, swa_limit: int = 8) -> None:
    layers = getattr(cache, "layers")
    test.assertEqual(len(layers), 48)
    for idx, layer in enumerate(layers):
        test.assertFalse(bool(getattr(layer, "record_past", False)), f"layer {idx} has record_past=True")
        if getattr(layer, "is_sliding", False) and layer.is_initialized and layer.keys is not None:
            test.assertLessEqual(int(layer.keys.shape[-2]), swa_limit)
            test.assertLessEqual(int(layer.values.shape[-2]), swa_limit)
        for s_idx in range(4):
            ct = layer.conv_states.get(s_idx)
            if ct is not None:
                test.assertLessEqual(int(ct.shape[-1]), 4)


def verify_option_c_pen_schedule(spans: list[dict[str, Any]]) -> None:
    """Strict Python mirror of `InklingExoIsaProtocol::verify_pen_schedule`."""
    assert spans, "empty span schedule"
    legal_next: dict[str | None, set[str]] = {
        None: {"TurnOpenPrefill"},
        "TurnOpenPrefill": {"ThinkingBody", "PostModePrefill", "PostThinkingPrefill", "ModeLabel"},
        "ThinkingBody": {"ThinkingBody", "PostModePrefill", "PlanBody", "PostThinkingPrefill"},
        "PostModePrefill": {"PlanBody", "PostThinkingPrefill"},
        "PlanBody": {"PlanBody", "PostThinkingPrefill"},
        "PostThinkingPrefill": {"ModeLabel"},
        "ModeLabel": {"PostPlanPrefill", "PayloadBody", "TurnComplete"},
        "PostPlanPrefill": {"PayloadBody", "TurnComplete"},
        "PayloadBody": {"PayloadBody", "TurnComplete"},
    }
    prev_phase: str | None = None
    for idx, sp in enumerate(spans):
        assert sp["step_index"] == idx, f"non-contiguous step_index at {idx}: {sp}"
        phase = str(sp["phase"])
        allowed = legal_next.get(prev_phase, set())
        assert phase in allowed, f"illegal transition {prev_phase} -> {phase} at step {idx}"
        tids = list(sp["token_ids"])
        assert tids, f"empty token_ids at step {idx}: {sp}"
        if phase == "ModeLabel":
            assert sp["pen"] == "RouterPen"
            assert len(tids) == 1 and int(tids[0]) in set(EXO_CHANNEL_TOKEN_IDS.values())
        elif phase in ("TurnOpenPrefill", "PostModePrefill", "PostThinkingPrefill", "PostPlanPrefill", "TurnComplete"):
            assert sp["pen"] == "HarnessPen"
            assert sp["producer_bank"] is None
        else:
            assert sp["pen"] == "PayloadPen"
            assert sp["producer_bank"] is not None
        prev_phase = phase
    assert prev_phase == "TurnComplete", f"final span must be TurnComplete, got {prev_phase}"


def assert_valid_png(test: unittest.TestCase, path: Path) -> tuple[int, int]:
    test.assertTrue(path.is_file(), f"Missing X-ray plate {path}")
    raw = path.read_bytes()
    test.assertGreater(len(raw), 1024)
    test.assertEqual(raw[:8], PNG_MAGIC)
    test.assertEqual(raw[12:16], b"IHDR")
    width, height = struct.unpack(">II", raw[16:24])
    test.assertGreater(width, 200)
    test.assertGreater(height, 200)
    return width, height


def http_post_json(url: str, payload: object) -> Any:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def put_blob_checked(client: httpx.Client, payload: bytes) -> str:
    sha = hashlib.sha256(payload).hexdigest()
    resp = client.put(f"/blobs/{sha}", content=payload)
    assert resp.status_code == 200, f"PUT /blobs/{sha} failed: {resp.status_code} {resp.text}"
    body = resp.json()
    assert body["status"] == "ok" and body["sha256"] == sha and body["size_bytes"] == len(payload)
    return sha
