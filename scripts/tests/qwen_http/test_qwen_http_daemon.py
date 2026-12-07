"""Resident Qwen transactions against a real, local hybrid checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import runpy
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

from qwen_worker import engine as engine_module
from qwen_worker.engine import LiveQwen35Engine
from qwen_worker.http_daemon import QwenHttpDaemon
from qwen_worker.protocol import handle_worker_request


class QwenHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.enterClassContext(patch.dict(os.environ, {
            "HF_HUB_OFFLINE": "1", "PORTIA_DEVICE": "cpu", "PORTIA_DTYPE": "bf16",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        }))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.checkpoint = cls.root / "model"
        source = Path(__file__).resolve().parents[3] / "crates/worlds/portia-lab/tests/fixtures/oracle_capture/phase_banks.py"
        manifest = cls.root / "banks.json"
        runpy.run_path(str(source))["write_fixture"](cls.checkpoint, manifest)
        bundle = json.loads(manifest.read_text())
        cls.bundles = [
            json.dumps({**bundle, "banks": {"ThinkingStance": weights}}).encode()
            for weights in bundle["banks"].values()
        ]

    def setUp(self):
        self.loader = self.enterContext(patch.object(
            engine_module, "_load_checkpoint_local_first", wraps=engine_module._load_checkpoint_local_first,
        ))
        self.start_daemon(0)
        self.addCleanup(self.stop)

    def start_daemon(self, port):
        self.engine = self.stock()
        self.daemon = QwenHttpDaemon(self.engine, host="127.0.0.1", port=port, blob_dir=self.root / "blobs")
        self.thread = threading.Thread(target=self.daemon.serve_forever, daemon=True)
        self.thread.start()
        self.epoch = self.request("/rpc", {"op": "runtime_metadata"})[1]["mount_epoch"]

    def stop(self):
        self.daemon.request_shutdown()
        self.thread.join(30)
        self.daemon.close()
        self.assertFalse(self.thread.is_alive())

    def stock(self):
        return LiveQwen35Engine(str(self.checkpoint), model_family="Qwen/Qwen3.5-0.8B")

    def request(self, route, payload=None, *, method=None, headers=None):
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode() if payload is not None else None
        req = Request(self.daemon.url + route, data=data, method=method, headers={
            "Content-Type": "application/octet-stream" if isinstance(payload, bytes) else "application/json",
            **(headers or {}),
        })
        try:
            response = urlopen(req, timeout=60)
        except HTTPError as exc:
            response = exc
        with response:
            raw = response.read()
            return response.status, json.loads(raw) if raw else None

    def guarded(self, route, payload, *, headers=None):
        return self.request(route, payload, headers={
            "X-Portia-Bank-Release": "unreleased", "X-Portia-Mount-Epoch": str(self.epoch),
            **(headers or {}),
        })

    def rpc(self, op, **kwargs):
        code, body = self.guarded("/rpc", {"op": op, **kwargs})
        self.assertEqual(code, 200, body)
        self.assertNotEqual(body["status"], "error", body)
        if op == "reload_cartridge_bundle":
            self.epoch = body["mount_epoch"]
        return body

    def prefill(self, slot, **kwargs):
        return self.rpc("prefill", kv_slot=slot, token_batches=[[26]], **kwargs)

    def probe(self, engine, rpc, bank):
        token, = engine.tokenizer.encode(";", add_special_tokens=False)
        rpc("prefill", reset_kv=True, token_batches=[[token]], bank=bank)
        slot = engine._kv_slots["default"]
        logits = slot.last_logits.detach().clone()
        cache = slot.past_key_values
        states = []
        for index, layer in enumerate(cache.layers):
            pair = (layer.keys, layer.values) if hasattr(layer, "keys") else (
                cache.get_conv_state(index), cache.get_recurrent_state(index))
            states.extend(t.detach().clone() for t in pair)
        sampled = rpc("sample_token", bank=bank, temperature=0)
        raw = rpc("generate_raw_tokens", prompt_token_ids=[token], bank=bank, temperature=0, max_new_tokens=2)
        return logits, states, sampled, raw

    def test_hot_mount_switch_and_unmount_keep_checkpoint_load_count_one_and_exact_w0(self):
        cold = self.stock()
        baseline = self.probe(cold, lambda op, **kw: handle_worker_request(cold, {"op": op, **kw}), "Base")
        hello = handle_worker_request(cold, {"op": "hello"})["provenance"]["measured_hello"]
        digests = []
        missing = "0" * 64
        self.assertEqual(self.request("/blobs/" + missing, b"invalid", method="PUT")[0], 400)
        self.assertEqual(self.request("/blobs/" + missing, method="HEAD")[0], 404)
        self.assertEqual(self.guarded("/rpc", {"op": "reload_cartridge_bundle",
                                              "cartridge_blob_sha256": missing})[0], 404)
        for payload in self.bundles:
            digest = hashlib.sha256(payload).hexdigest()
            self.assertIn(self.request("/blobs/" + digest, payload, method="PUT")[0], (200, 201))
            digests.append(digest)
        sequence = [(None, None), (digests[0], "A"), (digests[1], "B"), (None, None)]
        for index, (digest, expected) in enumerate(sequence):
            if index:
                self.rpc("reload_cartridge_bundle", cartridge_blob_sha256=digest, reset_slots=True)
            health = self.request("/health")[1]
            self.assertEqual((health["checkpoint_load_count"], health["worker_pid"]), (1, os.getpid()))
            self.assertEqual(health["provenance"]["checkpoint_load_count"], 1)
            self.assertEqual(health["non_empty_kv_slots"], 0)
            self.assertEqual(health["provenance"]["cartridge_sha256"], digest)
            self.assertEqual(self.loader.call_count, 2)  # Resident and independent cold oracle.
            bank = "ThinkingStance" if expected else "Base"
            logits, states, sampled, raw = self.probe(self.engine, self.rpc, bank)
            if expected:
                target, = self.engine.tokenizer.encode(expected)
                self.assertEqual((sampled["token_id"], raw["emitted_token_ids"][0]), (target, target))
                self.assertFalse(torch.equal(logits, baseline[0]))
            else:
                self.assertEqual(health["provenance"]["measured_hello"], hello)
                self.assertTrue(torch.equal(logits, baseline[0]))
                for actual, cold_state in zip(states, baseline[1], strict=True):
                    self.assertTrue(torch.equal(actual, cold_state))
                self.assertEqual((sampled, raw), baseline[2:])

    def test_restarted_stock_daemon_rejects_old_guard_on_same_url(self):
        url, port, previous = self.daemon.url, self.daemon.port, self.epoch
        self.prefill("reused")
        self.stop()
        self.start_daemon(port)
        self.assertEqual(self.daemon.url, url)
        self.prefill("reused")
        status, reply = self.guarded("/rpc", {"op": "consume_token", "kv_slot": "reused", "token_id": 24},
                                     headers={"X-Portia-Mount-Epoch": str(previous)})
        self.assertEqual((status, reply.get("error_kind")), (409, "stale_mount_epoch"))
        self.assertNotEqual(self.epoch, previous)
        self.assertEqual(self.engine._kv_slots["reused"].session_token_ids, [26])
        self.rpc("consume_token", kv_slot="reused", token_id=24)
        self.assertEqual(self.engine._kv_slots["reused"].session_token_ids, [26, 24])

    def test_mount_epoch_blocks_unreleased_replay_and_stock_aba(self):
        header = "X-Portia-Mount-Epoch"
        release = {"X-Portia-Bank-Release": "unreleased"}
        stock_epoch = self.epoch
        digests = []
        for data in self.bundles:
            digest = hashlib.sha256(data).hexdigest()
            self.assertEqual(self.request("/blobs/" + digest, data, method="PUT")[0], 200)
            digests.append(digest)

        previous_switch = None
        for index, digest in enumerate([*digests, None], start=1):
            before = self.epoch
            headers = {**release, header: str(before), "Idempotency-Key": f"mount-{index}"}
            switch = {"op": "reload_cartridge_bundle", "cartridge_blob_sha256": digest}
            status, mounted = self.request("/rpc", switch, headers=headers)
            self.assertEqual(status, 200, mounted)
            self.epoch = mounted["mount_epoch"]
            self.assertEqual(self.epoch, before + 1)
            self.assertEqual(self.request("/rpc", switch, headers=headers), (200, mounted))
            if previous_switch is not None:
                old_switch, old_headers = previous_switch
                code, err = self.request("/rpc", old_switch, headers=old_headers)
                self.assertEqual((code, err["error_kind"]), (409, "stale_mount_epoch"))
            previous_switch = switch, headers
            self.assertIsNone(mounted["provenance"].get("bank_release"))
            self.prefill("reused")
            mutate = {"op": "consume_token", "kv_slot": "reused", "token_id": 25}
            for stale in (None, "bad", "-1", str(2**64), str(stock_epoch), str(before)):
                stale_headers = release if stale is None else {**release, header: stale}
                for route, payload in [
                    ("/rpc", mutate), ("/rpc", switch), ("/cancel-slots", {"slot_ids": ["reused"]}),
                    ("/cancel/reu", {}),
                ]:
                    with self.subTest(mount=index, stale=stale, route=route):
                        status, error = self.request(route, payload, headers=stale_headers)
                        self.assertEqual((status, error.get("error_kind")), (409, "stale_mount_epoch"), error)
            health = self.request("/health")[1]
            self.assertEqual((health["mount_epoch"], health["provenance"]["cartridge_sha256"]), (self.epoch, digest))
            self.assertEqual(self.engine._kv_slots["reused"].session_token_ids, [26])
            self.rpc("drop_kv_slot", kv_slot="reused")
            self.assertEqual(self.rpc("runtime_metadata")["mount_epoch"], self.epoch)

    def test_epoch_header_busy_guard_and_slot_isolation(self):
        self.prefill("keep")
        self.prefill("drop/2")
        self.prefill("drop/1")
        body = self.guarded("/rpc", {"op": "consume_token", "kv_slot": "keep", "token_id": 24},
                            headers={"X-Portia-Bank-Release": "obsolete"})[1]
        self.assertEqual(body["status"], "error")
        self.assertEqual(self.engine._kv_slots["keep"].session_token_ids, [26])
        self.daemon._last_activity_monotonic = 0.0
        self.daemon.draining = True
        heartbeat = {"lease_id": "owner", "active_slots": ["keep", "drop/1"]}
        self.assertEqual(self.request("/lease/heartbeat", heartbeat)[1],
                         {"status": "ok", "lease_id": "owner", "refreshed_slots": 2})
        self.assertGreater(self.daemon._last_activity_monotonic, 0.0)
        self.assertFalse(self.daemon.draining)
        bad = self.guarded("/rpc", {"op": "prefill", "kv_slot": "fault", "token_batches": [[999999]]},
                           headers={"X-Portia-Bank-Release": "unreleased"})[1]
        self.assertEqual((bad["error_kind"], bad["kv_slot"]), ("slot_poisoned", "fault"))
        self.assertEqual(self.rpc("drop_kv_slots_prefix", prefix="drop/"),
                         {"status": "dropped_kv_slots", "dropped_slots": ["drop/1", "drop/2"]})
        self.assertEqual(self.guarded("/cancel-slots", {"slot_ids": ["fault"]})[0], 200)
        self.assertNotIn("fault", self.engine._kv_slots)
        self.rpc("consume_token", kv_slot="keep", token_id=24)
        self.assertEqual(self.engine._kv_slots["keep"].session_token_ids, [26, 24])
        # Idle switch succeeds even while a non-default warm slot ("keep") and tombstones exist,
        # resetting warm slots and clearing tombstones atomically with the mount_epoch bump:
        self.daemon.dispatch.table.tombstones.add(lambda slot: slot == "keep")
        before_epoch = self.epoch
        switched = self.rpc("reload_cartridge_bundle", cartridge_blob_sha256=None, reset_slots=True)
        self.assertEqual(switched["mount_epoch"], before_epoch + 1)
        self.assertEqual(len(self.daemon.dispatch.table.tombstones), 0)
        self.assertNotIn("keep", self.engine._kv_slots)
        self.assertEqual(self.request("/health")[1]["non_empty_kv_slots"], 0)

    def gated_forward(self):
        entered, release = threading.Event(), threading.Event()
        def block(_module, _args):
            entered.set()
            if not release.wait(30):
                raise RuntimeError("test did not release the model forward")
        hook = self.engine.model.register_forward_pre_hook(block)
        self.addCleanup(hook.remove)
        return entered, release

    def test_inflight_reload_rejects_and_cancel_unwinds_one_slot(self):
        entered, release = self.gated_forward()
        with ThreadPoolExecutor(2) as pool:
            pending = pool.submit(self.rpc, "frontier_slot_batch", requests=[
                {"op": "prefill", "kv_slot": name, "token_batches": [[26]]}
                for name in ("target", "sibling")
            ])
            try:
                self.assertTrue(entered.wait(30), "prefill did not enter the model")
                code, err = self.guarded("/rpc", {"op": "reload_cartridge_bundle", "cartridge_blob_sha256": None})
                self.assertEqual((code, err["error_kind"]), (409, "DaemonBusyError"))
                matched = threading.Event()
                cancel = self.daemon.dispatch.cancel
                def observe_cancel(predicate, *args):
                    def observe(slot):
                        hit = predicate(slot)
                        if hit:
                            matched.set()
                        return hit
                    return cancel(observe, *args)
                with patch.object(self.daemon.dispatch, "cancel", side_effect=observe_cancel):
                    cancelled = pool.submit(self.guarded, "/cancel-slots", {"slot_ids": ["target"]})
                    self.assertTrue(matched.wait(30), "cancellation did not find the active slot")
            finally:
                release.set()
            self.assertEqual(cancelled.result()[1]["cancelled_slots"], ["target"])
            target, sibling = pending.result()["outcomes"]
            self.assertEqual(target["response"]["error_kind"], "slot_poisoned")
            self.assertEqual(sibling["response"]["status"], "prefilled")
        self.assertNotIn("target", self.engine._kv_slots)
        self.rpc("consume_token", kv_slot="sibling", token_id=24)
        self.assertEqual(self.engine._kv_slots["sibling"].session_token_ids, [26, 24])

    def test_idempotent_consume_advances_kv_once(self):
        self.prefill("once")
        entered, release = self.gated_forward()
        headers = {"X-Portia-Bank-Release": "unreleased", "Idempotency-Key": "consume-once"}
        payload = {"op": "consume_token", "kv_slot": "once", "token_id": 24}
        with ThreadPoolExecutor(2) as pool:
            submit = lambda: pool.submit(self.guarded, "/rpc", payload, headers=headers)
            first = submit()
            try:
                self.assertTrue(entered.wait(30), "consume did not enter the model")
                joined = threading.Event()
                future = self.daemon.dispatch.pending["consume-once"][1]
                attach = future.add_done_callback
                def observe_join(callback):
                    joined.set()
                    return attach(callback)
                with patch.object(future, "add_done_callback", side_effect=observe_join):
                    duplicate = submit()
                    self.assertTrue(joined.wait(30), "duplicate did not coalesce with the in-flight forward")
            finally:
                release.set()
            reply = first.result()
            self.assertEqual(reply, duplicate.result())
        self.assertEqual(reply[0], 200, reply)
        self.assertEqual(reply, self.guarded("/rpc", payload, headers=headers))
        self.assertEqual(self.engine._kv_slots["once"].session_token_ids, [26, 24])
        self.rpc("drop_kv_slot", kv_slot="once")
        self.rpc("reload_cartridge_bundle", cartridge_blob_sha256=None, reset_slots=True)
        self.prefill("once")
        self.assertEqual(reply, self.guarded("/rpc", payload, headers=headers))
        self.assertEqual(self.engine._kv_slots["once"].session_token_ids, [26, 24])

    def test_frontier_slot_batch_over_http_matches_scalar_slots(self):
        for op, kind in [("prefill", "prefill"), ("generate_raw_tokens", "raw"), ("sample_token", "constrained")]:
            rows = []
            for i in range(4):
                slot = f"batch/{i}"
                args = {"prefill": {"token_batches": [[26 + i]]},
                        "generate_raw_tokens": {"prefix_slot_id": slot, "max_new_tokens": 2, "temperature": 0},
                        "sample_token": {"allowed_token_ids": [24, 26], "temperature": 0, "capture_layers": [0]}}[op]
                rows.append({"op": op, "kv_slot": slot, **args})
            batch = self.rpc("frontier_slot_batch", requests=rows)
            self.assertEqual(batch["actual_max_batch_size_by_operation"][kind], 4, batch)
            for row, outcome in zip(rows, batch["outcomes"], strict=True):
                name = row["kv_slot"]
                scalar = name.replace("batch/", "scalar/")
                args = {**row, "kv_slot": scalar}
                if "prefix_slot_id" in args:
                    args["prefix_slot_id"] = scalar
                self.assertEqual(outcome["kv_slot"], name)
                self.assertEqual(self.rpc(**args), outcome["response"])
                actual, expected = (self.engine._kv_slots[key] for key in (name, scalar))
                fingerprint = expected.resident_prefix_sha256(None)
                self.assertIsNotNone(fingerprint)
                self.assertEqual(actual.resident_prefix_sha256(None), fingerprint)
                self.assertTrue(torch.equal(actual.last_logits, expected.last_logits))

    def test_mixed_raw_frontier_preserves_http_snapshot_and_discarded_slots(self):
        self.prefill("snapshot")
        lanes = [f"target/{i}" for i in range(8)]
        self.rpc("frontier_slot_batch", requests=[
            {"op": "prefill", "kv_slot": lane, "token_batches": [[24]]} for lane in lanes
        ])
        slots = self.engine._kv_slots
        before = {lane: slots[lane].resident_prefix_sha256(None) for lane in ["snapshot", *lanes]}
        self.assertNotIn(None, before.values())
        rows = [
            {"op": "generate_raw_tokens", "kv_slot": lane, "prefix_slot_id": "snapshot",
             "append_token_ids": [24], "max_new_tokens": 3, "temperature": 0,
             "allowed_vocab_bounds": [26, 27], "phase": "ThinkingBody",
             **({"kv_persistence": "discard_ephemeral"} if i % 2 else {})}
            for i, lane in enumerate(lanes)
        ]
        code, error = self.guarded("/rpc", {"op": "frontier_slot_batch", "requests": rows},
                                   headers={"X-Portia-Mount-Epoch": str(self.epoch - 1)})
        self.assertEqual((code, error.get("error_kind")), (409, "stale_mount_epoch"))
        self.assertEqual({lane: slots[lane].resident_prefix_sha256(None) for lane in before}, before)

        batch = self.rpc("frontier_slot_batch", requests=rows)
        self.assertEqual(batch["actual_max_batch_size_by_operation"]["raw"], 8)
        self.assertEqual(slots["snapshot"].resident_prefix_sha256(None), before["snapshot"])
        for i, (lane, outcome) in enumerate(zip(lanes, batch["outcomes"], strict=True)):
            self.assertEqual(outcome["kv_slot"], lane)
            response = outcome["response"]
            self.assertEqual(response["emitted_token_ids"], [26, 26, 26])
            self.assertEqual(response["seq_len_after"], 1 if i % 2 else 5)
            if i % 2:
                self.assertEqual(slots[lane].resident_prefix_sha256(None), before[lane])
            else:
                self.assertEqual(slots[lane].session_token_ids, [26, 24, 26, 26, 26])

    def test_slots_for_deflated_siblings_tracks_prefix_and_persisted_lanes(self) -> None:
        from qwen_worker.http_daemon.dispatch import slots_for

        req = {
            "op": "generate_deflated_siblings",
            "qwen_turn": {
                "prefix_kv_slot": "room_root",
                "persist_lane_kv_slots": ["sib_lane_0", "sib_lane_1", "sib_lane_2", None],
            },
        }
        self.assertEqual(
            slots_for(req),
            ["default", "room_root", "sib_lane_0", "sib_lane_1", "sib_lane_2"],
        )

    def test_idle_hot_swap_stock_to_pure_k1_recurrent_span_gate_and_back_with_warm_slots(self) -> None:
        tcfg = getattr(self.engine.model.config, "text_config", self.engine.model.config)
        layer_types = list(getattr(tcfg, "layer_types", []))
        lin_layer = next(i for i, kind in enumerate(layer_types) if kind == "linear_attention")
        n_v_heads = int(tcfg.linear_num_value_heads)
        base_m = int(tcfg.intermediate_size)
        pure_k1_manifest = json.dumps({
            "model_id": "Qwen/Qwen3.5-0.8B",
            "base_intermediate_size": base_m,
            "widened_slots": 0,
            "banks": {},
            "recurrent_span_gates": {
                "ThinkingStance": {
                    str(lin_layer): {
                        "in_proj_a_bias": [-6.0] * n_v_heads,
                        "in_proj_b_bias": [-4.0] * n_v_heads,
                    }
                },
                "Prefill:ToolObsError": {
                    str(lin_layer): {
                        "in_proj_a_bias": [4.0] * n_v_heads,
                        "in_proj_b_bias": [2.0] * n_v_heads,
                    }
                },
            },
        }).encode("utf-8")
        k1_sha = hashlib.sha256(pure_k1_manifest).hexdigest()
        self.assertIn(self.request("/blobs/" + k1_sha, pure_k1_manifest, method="PUT")[0], (200, 201))

        # Warm multiple non-default generation slots and leave a tombstone while idle:
        self.prefill("warm/parent")
        self.rpc(
            "generate_raw_tokens",
            kv_slot="warm/gen",
            prefix_slot_id="warm/parent",
            append_token_ids=[24],
            max_new_tokens=2,
            temperature=0,
        )
        self.daemon.dispatch.table.tombstones.add(lambda s: s.startswith("warm/"))
        self.assertGreater(len(self.daemon.dispatch.warm - {"default"}), 0)

        # Stock -> pure k=1 RecurrentSpanGate hot-swap succeeds without 409 DaemonBusyError:
        epoch0 = self.epoch
        mounted_meta = self.rpc("reload_cartridge_bundle", cartridge_blob_sha256=k1_sha, reset_slots=True)
        self.assertEqual(mounted_meta["mount_epoch"], epoch0 + 1)
        self.assertTrue(mounted_meta["provenance"]["cartridge_mounted"])
        self.assertEqual(mounted_meta["provenance"]["cartridge_sha256"], k1_sha)
        self.assertEqual(mounted_meta["available_banks"], ["Prefill:ToolObsError", "ThinkingStance"])
        self.assertEqual(len(self.daemon.dispatch.table.tombstones), 0)
        self.assertEqual(self.daemon.dispatch.warm - {"default"}, set())

        # Warm another generation slot on the k=1 cartridge, then hot-swap back to Stock:
        self.prefill("k1/gen", bank="ThinkingStance")
        unmounted_meta = self.rpc("reload_cartridge_bundle", cartridge_blob_sha256=None, reset_slots=True)
        self.assertEqual(unmounted_meta["mount_epoch"], epoch0 + 2)
        self.assertFalse(unmounted_meta["provenance"]["cartridge_mounted"])
        self.assertIsNone(unmounted_meta["provenance"]["cartridge_sha256"])
        self.assertEqual(unmounted_meta["available_banks"], [])
        self.assertEqual(self.daemon.dispatch.warm - {"default"}, set())
