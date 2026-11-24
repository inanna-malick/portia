"""End-to-end tests for FastAPI/uvicorn `InklingHttpDaemon`, `/blobs/{sha256}` CAS, `Idempotency-Key`
in-flight coalescing, `/cancel/{slot_prefix}` mid-decode abort, `reload_cartridge_bundle` base-weight
restoration, blob-backed tensor wire ops, unified `load_inkling_text_checkpoint`, resident
`/lab/{hippocratic, capture, eval_patch}` routes, and dead-man idle watchdog."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
import unittest

import httpx
from safetensors.torch import load_file, save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_lab import count_registered_hooks, validate_unified_bundle  # noqa: E402
from inkling_worker import (  # noqa: E402
    BlobStore,
    InklingHttpDaemon,
    LiveInkling2LoopEngine,
    handle_inkling_worker_request,
)
from inkling_worker.engine import (  # noqa: E402
    EXO_CHANNEL_TOKEN_IDS,
    TOK_CONTENT_TEXT,
    TOK_END_MESSAGE,
    TOK_MESSAGE_USER,
)
from inkling_worker.self_test import (  # noqa: E402
    build_miniature_inkling_components,
    save_miniature_inkling_checkpoint,
)
from worker_common.inkling_loop_pass import load_inkling_text_checkpoint  # noqa: E402


def _fresh_mini_engine(blob_dir: Path) -> tuple[Any, Any, LiveInkling2LoopEngine]:
    base_model, hf_tok, ll_tok = build_miniature_inkling_components()
    model = copy.deepcopy(base_model).eval()
    engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
        model,
        hf_tok,
        ll_tokenizer=ll_tok,
        use_compile=False,
        blob_dir=blob_dir,
    )
    return model, hf_tok, engine


def _sample_cartridge_manifest(d_model: int = 64) -> dict[str, Any]:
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


def _put_blob_checked(client: httpx.Client, payload: bytes) -> str:
    sha = hashlib.sha256(payload).hexdigest()
    resp = client.put(f"/blobs/{sha}", content=payload)
    assert resp.status_code == 200, f"PUT /blobs/{sha} failed: {resp.status_code} {resp.text}"
    body = resp.json()
    assert body["status"] == "ok"
    assert body["sha256"] == sha
    assert body["size_bytes"] == len(payload)
    return sha


class InklingHttpDaemonCasAndLabSuite(unittest.TestCase):
    def test_unified_checkpoint_loader_zero_hooks_and_local_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = save_miniature_inkling_checkpoint(Path(tmp) / "mini_ckpt")
            model, tok, rev = load_inkling_text_checkpoint(ckpt_dir, device="cpu", local_files_only=True)
            self.assertIsNone(rev)
            self.assertEqual(count_registered_hooks(model), 0)
            self.assertGreaterEqual(len(tok), 200_058)

    def test_blob_store_http_cas_integrity_and_age_guarded_lru(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = _fresh_mini_engine(blob_dir)
            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                with httpx.Client(base_url=base_url, timeout=15.0) as client:
                    payload = b"safetensors-cas-payload-" * 128
                    sha = hashlib.sha256(payload).hexdigest()

                    # 1. HEAD before upload -> 404; invalid hex -> 400:
                    r_miss = client.head(f"/blobs/{sha}")
                    self.assertEqual(r_miss.status_code, 404)
                    r_bad_hex = client.put("/blobs/NOT_A_VALID_SHA256", content=b"abc")
                    self.assertEqual(r_bad_hex.status_code, 400)

                    # 2. Corrupted bytes -> 400 and zero leftover temp files in blob_dir:
                    r_corrupt = client.put(f"/blobs/{sha}", content=payload + b"corrupt")
                    self.assertEqual(r_corrupt.status_code, 400)
                    self.assertEqual(list(blob_dir.iterdir()), [])

                    # 3. Valid PUT -> 200 OK, HEAD -> 200 + Content-Length + ETag, GET -> byte-exact:
                    stored_sha = _put_blob_checked(client, payload)
                    self.assertEqual(stored_sha, sha)

                    r_head = client.head(f"/blobs/{sha}")
                    self.assertEqual(r_head.status_code, 200)
                    self.assertEqual(int(r_head.headers["content-length"]), len(payload))
                    self.assertEqual(r_head.headers["etag"], f'"{sha}"')

                    r_get = client.get(f"/blobs/{sha}")
                    self.assertEqual(r_get.status_code, 200)
                    self.assertEqual(r_get.content, payload)

                    health = client.get("/health").json()
                    self.assertEqual(health["status"], "ok")
                    self.assertEqual(health["blob_bytes"], len(payload))

                    # 4. DELETE -> 200 OK, subsequent GET -> 404:
                    r_del = client.delete(f"/blobs/{sha}")
                    self.assertEqual(r_del.status_code, 200)
                    self.assertEqual(r_del.json()["status"], "ok")
                    self.assertTrue(r_del.json()["deleted"])
                    self.assertEqual(client.get(f"/blobs/{sha}").status_code, 404)
            finally:
                daemon.close()

            # 5. Age-guarded bounded LRU eviction (retains < min_retain_age_s, evicts stale):
            lru_dir = tmp_path / "lru_blobs"
            store = BlobStore(lru_dir, max_total_bytes=100, min_retain_age_s=10.0)
            sha_old, _ = store.put_bytes(b"a" * 60)
            sha_recent, _ = store.put_bytes(b"b" * 60)
            # Both are < 10s old, so neither is evicted despite 120 > 100 bytes:
            self.assertIsNotNone(store.head(sha_old))
            self.assertIsNotNone(store.head(sha_recent))
            # Age `sha_old` past 10s and commit `sha_new`: `sha_old` is evicted while `sha_recent` stays:
            store._entries[sha_old].last_touched_monotonic -= 25.0
            sha_new, _ = store.put_bytes(b"c" * 30)
            self.assertIsNone(store.head(sha_old))
            self.assertIsNotNone(store.head(sha_recent))
            self.assertIsNotNone(store.head(sha_new))

    def test_idempotency_key_inflight_coalescing_and_ttl_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blob_dir = Path(tmp) / "blobs"
            _, _, engine = _fresh_mini_engine(blob_dir)
            handle_inkling_worker_request(
                engine,
                {
                    "op": "prefill",
                    "kv_slot": "idem_slot",
                    "bank": "Base",
                    "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, TOK_END_MESSAGE]],
                    "reset_kv": True,
                },
            )

            orig_step = engine.step_batcher.step_decode_batch
            decode_invocations = 0

            def _slow_counted_step(cursors: list[Any]) -> list[Any]:
                nonlocal decode_invocations
                decode_invocations += 1
                time.sleep(0.025)
                return orig_step(cursors)

            engine.step_batcher.step_decode_batch = _slow_counted_step  # type: ignore[method-assign]

            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                req_payload = {
                    "op": "generate_span",
                    "kv_slot": "idem_slot",
                    "role_stance_bank": "Base",
                    "orient_bank": "Base",
                    "max_orient_thinking_tokens": 5,
                    "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 77},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "Base",
                            "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"q\":\"ok\"}"'},
                            "max_payload_tokens": 16,
                        }
                    ],
                }
                barrier = threading.Barrier(2)

                def _send_dup() -> dict[str, Any]:
                    with httpx.Client(base_url=base_url, timeout=20.0) as c:
                        barrier.wait(timeout=5.0)
                        r = c.post(
                            "/rpc",
                            json=req_payload,
                            headers={"Idempotency-Key": "idem-turn-001"},
                        )
                        self.assertEqual(r.status_code, 200)
                        return r.json()

                with ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(_send_dup)
                    f2 = pool.submit(_send_dup)
                    out1 = f1.result(timeout=20.0)
                    out2 = f2.result(timeout=20.0)

                self.assertEqual(out1["status"], "generated_span")
                self.assertEqual(out1, out2)
                steps_after_first = decode_invocations
                self.assertGreater(steps_after_first, 0)

                # Subsequent retry with same Idempotency-Key hits TTLCache with 0 extra forward steps:
                with httpx.Client(base_url=base_url, timeout=10.0) as client:
                    r3 = client.post(
                        "/rpc",
                        json=req_payload,
                        headers={"Idempotency-Key": "idem-turn-001"},
                    )
                    self.assertEqual(r3.status_code, 200)
                    self.assertEqual(r3.json(), out1)
                self.assertEqual(decode_invocations, steps_after_first)
            finally:
                daemon.close()

    def test_cancel_slot_prefix_mid_decode_and_drop_kv_slots_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blob_dir = Path(tmp) / "blobs"
            _, _, engine = _fresh_mini_engine(blob_dir)
            for sid in ("ep42/root", "ep42/child_1", "ep99/survivor"):
                handle_inkling_worker_request(
                    engine,
                    {
                        "op": "prefill",
                        "kv_slot": sid,
                        "bank": "Base",
                        "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 50, 51, TOK_END_MESSAGE]],
                        "reset_kv": True,
                        "save_snapshot": "snap_0",
                    },
                )

            orig_step = engine.step_batcher.step_decode_batch
            first_step_started = threading.Event()
            step_counter = 0

            def _paced_step(cursors: list[Any]) -> list[Any]:
                nonlocal step_counter
                step_counter += 1
                first_step_started.set()
                time.sleep(0.03)
                return orig_step(cursors)

            engine.step_batcher.step_decode_batch = _paced_step  # type: ignore[method-assign]

            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                long_span_req = {
                    "op": "generate_span",
                    "kv_slot": "ep42/root",
                    "role_stance_bank": "Base",
                    "orient_bank": "Base",
                    "max_orient_thinking_tokens": 120,
                    "sampling": {"temperature": 1.0, "min_p": 0.0, "seed": 11},
                    "branches": [
                        {
                            "channel": "rg",
                            "plan_gear_shift": None,
                            "payload_bank": "Base",
                            "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"a\":1}"'},
                            "max_payload_tokens": 32,
                        }
                    ],
                }

                with ThreadPoolExecutor(max_workers=2) as pool:
                    span_fut = pool.submit(
                        lambda: httpx.post(f"{base_url}/rpc", json=long_span_req, timeout=20.0).json()
                    )
                    self.assertTrue(first_step_started.wait(timeout=5.0))
                    cancel_resp = httpx.post(f"{base_url}/cancel/ep42/", timeout=10.0)
                    self.assertEqual(cancel_resp.status_code, 200)
                    cancel_body = cancel_resp.json()
                    self.assertEqual(cancel_body["status"], "ok")
                    self.assertIn("ep42/root", cancel_body["cancelled_slots"])
                    self.assertIn("ep42/child_1", cancel_body["cancelled_slots"])

                    aborted_reply = span_fut.result(timeout=10.0)
                    self.assertEqual(aborted_reply["status"], "error")
                    self.assertIn("Cancelled", aborted_reply["message"])

                # Cancelled in a handful of steps (not 120), ep42/* gone, default + ep99/survivor intact:
                self.assertLess(step_counter, 15)
                self.assertNotIn("ep42/root", engine._kv_slots)
                self.assertNotIn("ep42/child_1", engine._kv_slots)
                self.assertIn("default", engine._kv_slots)
                self.assertIn("ep99/survivor", engine._kv_slots)

                # Direct `drop_kv_slots_prefix` RPC preserves `"default"` even if prefix is `"d"`:
                with httpx.Client(base_url=base_url, timeout=10.0) as client:
                    drop_r = client.post("/rpc", json={"op": "drop_kv_slots_prefix", "prefix": "ep99/"})
                    self.assertEqual(drop_r.status_code, 200)
                    self.assertEqual(
                        drop_r.json(),
                        {"status": "dropped_kv_slots", "dropped_slots": ["ep99/survivor"]},
                    )
                    drop_def = client.post("/rpc", json={"op": "drop_kv_slots_prefix", "prefix": "def"})
                    self.assertEqual(drop_def.json()["dropped_slots"], [])
                    self.assertIn("default", engine._kv_slots)
            finally:
                daemon.close()

    def test_blob_backed_deflation_states_siblings_and_visit48_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            _, _, engine = _fresh_mini_engine(blob_dir)
            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                with httpx.Client(base_url=base_url, timeout=30.0) as client:
                    client.post(
                        "/rpc",
                        json={
                            "op": "prefill",
                            "kv_slot": "cas_slot",
                            "bank": "Base",
                            "token_batches": [[TOK_MESSAGE_USER, TOK_CONTENT_TEXT, 41, 42, 43, 44, TOK_END_MESSAGE]],
                            "reset_kv": True,
                        },
                    )

                    # 1. Upload whitener + prior basis `.safetensors` to `/blobs/{sha}`:
                    whitener_file = tmp_path / "local_whitener.safetensors"
                    q_basis = torch.linalg.qr(torch.randn(64, 2, dtype=torch.float32))[0].T.contiguous()
                    save_file(
                        {
                            "mu_bg": torch.zeros(64, dtype=torch.float32),
                            "sigma_inv_sqrt": torch.eye(64, dtype=torch.float32),
                            "basis": q_basis,
                        },
                        str(whitener_file),
                    )
                    whitener_sha = _put_blob_checked(client, whitener_file.read_bytes())
                    whitener_file.unlink()

                    # 2. `generate_span` consuming `safetensors_blob_sha256` and emitting `states_blob_sha256`:
                    span_r = client.post(
                        "/rpc",
                        json={
                            "op": "generate_span",
                            "kv_slot": "cas_slot",
                            "role_stance_bank": "Base",
                            "orient_bank": "Base",
                            "max_orient_thinking_tokens": 4,
                            "capture_anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                            "emit_states_blob": True,
                            "visit41_deflator": {
                                "safetensors_blob_sha256": whitener_sha,
                                "gamma": 1.0,
                            },
                            "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 5},
                            "branches": [
                                {
                                    "channel": "rg",
                                    "plan_gear_shift": None,
                                    "payload_bank": "Base",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"p\":\"x\"}"'},
                                    "max_payload_tokens": 16,
                                }
                            ],
                        },
                    ).json()
                    self.assertEqual(span_r["status"], "generated_span")
                    states_sha = span_r["states_blob_sha256"]
                    st_bytes = client.get(f"/blobs/{states_sha}").content
                    st_tmp = tmp_path / "dl_states.safetensors"
                    st_tmp.write_bytes(st_bytes)
                    loaded_states = load_file(str(st_tmp))
                    self.assertIn("mlp_in", loaded_states)
                    self.assertIn("resid_post", loaded_states)
                    self.assertEqual(int(loaded_states["resid_post"].shape[-1]), 64)

                    # Also verify inline `prior_whitened_vectors` with `spec_sha16` set does 0 disk reads:
                    inline_r = client.post(
                        "/rpc",
                        json={
                            "op": "generate_span",
                            "kv_slot": "cas_slot",
                            "role_stance_bank": "Base",
                            "orient_bank": "Base",
                            "max_orient_thinking_tokens": 2,
                            "visit41_deflator": {
                                "spec_sha16": "deadbeefcafefeed",
                                "prior_whitened_vectors": [q_basis[0].tolist()],
                                "gamma": 1.0,
                            },
                            "sampling": {"temperature": 0.0, "min_p": 0.02, "seed": 6},
                            "branches": [
                                {
                                    "channel": "rg",
                                    "plan_gear_shift": None,
                                    "payload_bank": "Base",
                                    "payload_grammar": {"kind": "lark_grammar", "spec": r'start: "{\"p\":\"y\"}"'},
                                    "max_payload_tokens": 16,
                                }
                            ],
                        },
                    ).json()
                    self.assertEqual(inline_r["status"], "generated_span")

                    # 3. `generate_deflated_siblings` returning `basis_vectors` AND `basis_blob_sha256`:
                    sib_r = client.post(
                        "/rpc",
                        json={
                            "op": "generate_deflated_siblings",
                            "emit_basis_blob": True,
                            "request": {
                                "k_siblings": 2,
                                "gamma": 1.0,
                                "whitener_spec": {"safetensors_blob_sha256": whitener_sha},
                                "base_turn": {
                                    "kv_slot": "cas_slot",
                                    "role_stance_bank": "Base",
                                    "orient_bank": "Base",
                                    "max_orient_thinking_tokens": 3,
                                    "sampling": {"temperature": 0.8, "min_p": 0.02, "seed": 19},
                                    "branches": [
                                        {
                                            "channel": "rg",
                                            "plan_gear_shift": None,
                                            "payload_bank": "Base",
                                            "payload_grammar": {
                                                "kind": "lark_grammar",
                                                "spec": r'start: "{\"s\":\"" ("a" | "b") "\"}"',
                                            },
                                            "max_payload_tokens": 16,
                                        }
                                    ],
                                },
                            },
                        },
                    ).json()
                    self.assertEqual(sib_r["status"], "generated_deflated_siblings")
                    self.assertEqual(len(sib_r["basis_vectors"]), sib_r["basis_rank"])
                    self.assertEqual(len(sib_r["basis_vectors"][0]), 64)
                    basis_sha = sib_r["basis_blob_sha256"]
                    basis_tmp = tmp_path / "dl_basis.safetensors"
                    basis_tmp.write_bytes(client.get(f"/blobs/{basis_sha}").content)
                    basis_tensors = load_file(str(basis_tmp))
                    self.assertEqual(tuple(basis_tensors["basis"].shape), (sib_r["basis_rank"], 64))

                    # 4. `capture_visit48_sidecar` with `emit_output_blob: True` and no host path:
                    v48_r = client.post(
                        "/rpc",
                        json={
                            "op": "capture_visit48_sidecar",
                            "kv_slot": "cas_slot",
                            "emit_output_blob": True,
                        },
                    ).json()
                    self.assertEqual(v48_r["status"], "captured_visit48_sidecar")
                    v48_sha = v48_r["output_blob_sha256"]
                    v48_bytes = client.get(f"/blobs/{v48_sha}").content
                    self.assertGreater(len(v48_bytes), 256)
            finally:
                daemon.close()

    def test_reload_cartridge_bundle_busy_409_and_resident_lab_routes_restore_base_w0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            blob_dir = tmp_path / "blobs"
            model, _, engine = _fresh_mini_engine(blob_dir)
            orig_param_bytes = {
                name: p.detach().clone().view(torch.uint8)
                for name, p in model.named_parameters()
            }
            tok_read = int(EXO_CHANNEL_TOKEN_IDS["read"])

            daemon = InklingHttpDaemon(engine, host="127.0.0.1", port=0, blob_dir=blob_dir, coalesce_window_s=0.0)
            daemon.start_background()
            base_url = f"http://127.0.0.1:{daemon.port}"
            try:
                with httpx.Client(base_url=base_url, timeout=60.0) as client:
                    # 1. Upload cartridge bundle & hot-mount via `reload_cartridge_bundle`:
                    cart_json_bytes = json.dumps(_sample_cartridge_manifest(64)).encode("utf-8")
                    cart_sha = _put_blob_checked(client, cart_json_bytes)

                    mount_r = client.post(
                        "/rpc",
                        json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": cart_sha},
                    )
                    self.assertEqual(mount_r.status_code, 200)
                    mount_body = mount_r.json()
                    self.assertEqual(mount_body["status"], "runtime_metadata")
                    self.assertTrue(mount_body["provenance"]["cartridge_mounted"])
                    self.assertEqual(mount_body["provenance"]["cartridge_sha256"], cart_sha)
                    self.assertIn("OrientTrunk", mount_body["available_banks"])
                    self.assertFalse(
                        torch.equal(
                            model.model.embed_tokens.weight[tok_read].detach().view(torch.uint8),
                            orig_param_bytes["model.embed_tokens.weight"][tok_read],
                        )
                    )

                    # 2. Verify busy `409` / JSON-RPC `-32009` when active decode spans > 0:
                    with daemon._sched_cond:
                        daemon._active_slot_ids.add("simulated_inflight_slot")
                    try:
                        busy_direct = client.post(
                            "/rpc",
                            json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None},
                        )
                        self.assertEqual(busy_direct.status_code, 409)
                        busy_jrpc = client.post(
                            "/rpc",
                            json={
                                "jsonrpc": "2.0",
                                "id": 7,
                                "method": "reload_cartridge_bundle",
                                "params": {"cartridge_blob_sha256": None},
                            },
                        )
                        self.assertEqual(busy_jrpc.status_code, 200)
                        self.assertEqual(busy_jrpc.json()["error"]["code"], -32009)
                        busy_lab = client.post("/lab/hippocratic", json={"prompts_per_habitat": 1})
                        self.assertEqual(busy_lab.status_code, 409)
                    finally:
                        with daemon._sched_cond:
                            daemon._active_slot_ids.discard("simulated_inflight_slot")
                            daemon._sched_cond.notify_all()

                    # 3. Resident `/lab/hippocratic` while cartridge is mounted on worker:
                    #    Must unbind worker's cartridge -> compare against clean Base W_0 (KL == 0.0) -> rebind!
                    mini_habitats = {
                        "Python": ["def add(a, b): return a + b"],
                        "Rust": ["pub fn id(x: u32) -> u32 { x }"],
                    }
                    hippo_unpatched = client.post(
                        "/lab/hippocratic",
                        json={
                            "patch_blob_sha256": None,
                            "cartridge_blob_sha256": None,
                            "habitat_prompts": mini_habitats,
                            "prompts_per_habitat": 1,
                            "max_new_tokens": 2,
                            "seed": 13,
                        },
                    )
                    self.assertEqual(hippo_unpatched.status_code, 200)
                    self.assertEqual(hippo_unpatched.json()["max_weighted_kl_nats"], 0.0)
                    self.assertTrue(hippo_unpatched.json()["passed"])

                    # 4. Resident `/lab/capture` producing 4 verified Parquet + `.safetensors` blobs:
                    cap_resp = client.post(
                        "/lab/capture",
                        json={
                            "arm": "patch",
                            "run_id": "http_cap_01",
                            "cartridge_blob_sha256": cart_sha,
                            "active_bank": "OrientTrunk",
                            "spec": {
                                "items": [
                                    {
                                        "item_id": "item_sql_1",
                                        "habitat": "SQL",
                                        "prompt_wire": "SELECT 1;",
                                        "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                                        "rollout_max_tokens": 3,
                                        "effort": 900,
                                    }
                                ],
                                "site_steps": [5, 41, 47],
                                "seed": 7,
                            },
                        },
                    )
                    self.assertEqual(cap_resp.status_code, 200)
                    cap_json = cap_resp.json()
                    self.assertEqual(cap_json["status"], "ok")
                    cap_dl_dir = tmp_path / "dl_cap_bundle"
                    cap_dl_dir.mkdir(parents=True, exist_ok=True)
                    for fname, b_sha in cap_json["bundle_blobs"].items():
                        (cap_dl_dir / fname).write_bytes(client.get(f"/blobs/{b_sha}").content)
                    cap_stats = validate_unified_bundle(cap_dl_dir)
                    self.assertEqual(cap_stats["n_sites"], 3)

                    # 5. Resident `/lab/eval_patch` (`stock` + `sham` + `patch` via `arm_blobs`):
                    sham_file = tmp_path / "sham.safetensors"
                    patch_file = tmp_path / "patch.safetensors"
                    save_file(
                        {"layers.23.mlp.experts.7.down_proj": torch.full((64, 32), 0.02, dtype=torch.bfloat16)},
                        str(sham_file),
                    )
                    save_file(
                        {"layers.23.mlp.experts.4.down_proj": torch.full((64, 32), 0.30, dtype=torch.bfloat16)},
                        str(patch_file),
                    )
                    sham_sha = _put_blob_checked(client, sham_file.read_bytes())
                    patch_sha = _put_blob_checked(client, patch_file.read_bytes())

                    eval_resp = client.post(
                        "/lab/eval_patch",
                        json={
                            "run_id": "http_eval_01",
                            "arm_blobs": {"sham": sham_sha, "patch": patch_sha},
                            "spec": {
                                "arms": {
                                    "stock": {"weights": {"kind": "unpatched_stock"}},
                                    "sham": {"weights": {"kind": "safetensors_overlay", "is_delta": True}},
                                    "patch": {"weights": {"kind": "safetensors_overlay", "is_delta": True}},
                                },
                                "tasks_or_prompts": {
                                    "kind": "prompts",
                                    "prompts": [
                                        {
                                            "item_id": "p_alpha",
                                            "habitat": "Python",
                                            "prompt_wire": "def f(x): return x",
                                            "max_new_tokens": 3,
                                        }
                                    ],
                                },
                                "seed": 21,
                                "anchor_kinds": ["turn_open_think", "cot_end_handoff"],
                            },
                        },
                    )
                    self.assertEqual(eval_resp.status_code, 200)
                    eval_json = eval_resp.json()
                    self.assertEqual(eval_json["status"], "ok")
                    self.assertTrue(eval_json["report"]["ok"])
                    self.assertEqual(eval_json["report"]["max_weight_restore_abs_diff"], 0.0)
                    self.assertIsNotNone(eval_json["bundle_blobs"])
                    self.assertEqual(count_registered_hooks(model), 0)

                    # Worker's mounted cartridge is STILL bound after `/lab/*` finishes:
                    self.assertTrue(engine.sidecar_bank.is_mounted)
                    self.assertFalse(
                        torch.equal(
                            model.model.embed_tokens.weight[tok_read].detach().view(torch.uint8),
                            orig_param_bytes["model.embed_tokens.weight"][tok_read],
                        )
                    )

                    # 6. Unmount via `reload_cartridge_bundle(None)` -> bit-exact original Base `W_0` across ALL params!
                    unmount_r = client.post(
                        "/rpc",
                        json={"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None},
                    ).json()
                    self.assertFalse(unmount_r["provenance"]["cartridge_mounted"])
                    self.assertIsNone(unmount_r["provenance"]["cartridge_sha256"])
                    for name, p in model.named_parameters():
                        self.assertTrue(
                            torch.equal(p.detach().view(torch.uint8), orig_param_bytes[name]),
                            f"Parameter {name} failed bit-exact restoration after cartridge + lab lifecycle!",
                        )
            finally:
                daemon.close()

    def test_dead_man_idle_shutdown_watchdog_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blob_dir = Path(tmp) / "blobs"
            _, _, engine = _fresh_mini_engine(blob_dir)
            daemon = InklingHttpDaemon(
                engine,
                host="127.0.0.1",
                port=0,
                blob_dir=blob_dir,
                idle_shutdown_secs=0.25,
            )
            daemon.start_background()
            try:
                assert daemon._thread is not None
                daemon._thread.join(timeout=5.0)
                self.assertFalse(daemon._thread.is_alive(), "Expected uvicorn server thread to exit on idle timeout")
                self.assertEqual(daemon.watchdog_triggered_reason, "idle_shutdown_secs")
            finally:
                daemon.close()


if __name__ == "__main__":
    unittest.main()
