"""Admission and bookkeeping independent of checkpoint size or wall clock timing."""
import asyncio
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from qwen_worker.http_daemon import QwenHttpDaemon


class NamedLookups(dict):
    def __iter__(self):
        raise AssertionError("forward scanned every resident slot")

    def items(self):
        raise AssertionError("forward scanned every resident slot")


class DaemonLifecycle(unittest.TestCase):
    def setUp(self):
        warm = SimpleNamespace(session_token_ids=[1], past_key_values=None)
        self.engine = SimpleNamespace(_kv_slots={"parent": warm}, checkpoint_load_count=1)
        self.enterContext(patch("qwen_worker.http_daemon.dispatch.handle_worker_request",
                                side_effect=self.worker))
        self.daemon = QwenHttpDaemon(self.engine, port=0, blob_dir=self.enterContext(TemporaryDirectory()))
        self.addCleanup(self.daemon.close)
        self.headers = {"X-Portia-Mount-Epoch": str(self.daemon.health()["mount_epoch"]), "X-Portia-Bank-Release": "unreleased"}

    def worker(self, engine, row):
        if row["op"] == "runtime_metadata":
            return {"status": "runtime_metadata", "provenance": {}, "executable_ready": True}
        if row["op"] == "drop_kv_slot":
            engine._kv_slots.pop(row["kv_slot"])
            return {"status": "kv_slot_dropped"}
        for lane in row.get("requests", [row]):
            engine._kv_slots[lane["kv_slot"]] = SimpleNamespace(session_token_ids=[2], past_key_values=None)
        return {"status": "ok"}

    def test_reload_requires_an_explicit_target_before_unmount(self):
        self.engine._kv_slots.clear()
        dispatch = self.daemon.dispatch
        dispatch.refresh_slots()
        self.engine.reload_cartridge = Mock()
        for op, field in (("reload_cartridge_bundle", "cartridge_blob_sha256"),
                          ("reload_cartridge", "cartridge_path")):
            epoch = dispatch.mount_epoch
            code, error = dispatch.submit({"op": op}, None, "unreleased", str(epoch)).result()
            self.assertEqual(error["status"], "error", (code, error))
            self.assertIn(field, error["message"])
            self.engine.reload_cartridge.assert_not_called()
            self.assertEqual(dispatch.mount_epoch, epoch)
            _, mounted = dispatch.submit({"op": op, field: None}, None, "unreleased", str(epoch)).result()
            self.assertEqual(mounted["mount_epoch"], epoch + 1)
            self.engine.reload_cartridge.assert_called_once()
            self.engine.reload_cartridge.reset_mock()

    def test_scalar_and_frontier_touch_only_the_reserved_slots(self):
        slots = self.engine._kv_slots = NamedLookups(self.engine._kv_slots)
        dispatch = self.daemon.dispatch

        def run(row):
            code, reply = dispatch.submit(row, None, "unreleased", self.headers["X-Portia-Mount-Epoch"]).result()
            self.assertEqual(code, 200)
            self.assertNotEqual(reply["status"], "error", reply)
            self.assertEqual(self.daemon.health()["active_kv_slots"], len(slots))

        run({"op": "prefill", "kv_slot": "a"})
        run({"op": "frontier_slot_batch", "requests": [{"op": "consume_token", "kv_slot": s} for s in ("a", "b")]})
        self.assertEqual(dispatch.warm, {"parent", "a", "b"})
        run({"op": "drop_kv_slot", "kv_slot": "a"})
        self.assertEqual(dispatch.warm, {"parent", "b"})

    def test_idle_drain_requires_heartbeat_and_wall_deadline_exits_with_warm_slots(self):
        async def exercise():
            transport = httpx.ASGITransport(app=self.daemon.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                self.daemon.idle_shutdown_secs = 1
                self.daemon._last_activity_monotonic = 0
                with patch("asyncio.sleep", new=AsyncMock(side_effect=[None, asyncio.CancelledError])):
                    with self.assertRaises(asyncio.CancelledError):
                        await self.daemon.watchdog()
                self.assertTrue(self.daemon.health()["draining"])
                row = {"op": "prefill", "kv_slot": "child"}
                rejected = await client.post("/rpc", json=row, headers=self.headers)
                self.assertEqual(rejected.status_code, 409)
                self.assertNotIn("child", self.engine._kv_slots)
                heartbeat = await client.post("/lease/heartbeat", json={"active_slots": ["parent"]})
                self.assertEqual(heartbeat.status_code, 200)
                self.assertFalse(self.daemon.health()["draining"])
                self.assertEqual((await client.post("/rpc", json=row, headers=self.headers)).status_code, 200)
                self.daemon.max_wall_secs = 1
                self.daemon.started = 0
                with patch("asyncio.sleep", new=AsyncMock()):
                    await self.daemon.watchdog()
                self.assertTrue(self.daemon.server.should_exit)
                self.assertEqual(self.daemon.health()["non_empty_kv_slots"], 2)
                await client.post("/lease/heartbeat", json={})
                self.assertTrue(self.daemon.health()["draining"])
                self.assertEqual((await client.post("/rpc", json=row, headers=self.headers)).status_code, 409)
        asyncio.run(exercise())

    def test_streamed_blob_and_json_limits_over_loopback(self):
        from hashlib import sha256
        from itertools import repeat
        from threading import Thread
        from qwen_worker.http_daemon import routes

        self.assertEqual(routes.MAX_BLOB_BYTES, 256 * 1024**2)
        self.assertEqual(routes.MAX_HTTP_BODY_BYTES, 16 * 1024**2)
        thread = Thread(target=self.daemon.serve_forever)
        thread.start()
        self.addCleanup(thread.join, 10)
        self.addCleanup(self.daemon.request_shutdown)
        chunk = b" " * 65536
        count = 257
        digest = sha256()
        for part in repeat(chunk, count):
            digest.update(part)
        route = "/blobs/" + digest.hexdigest()
        size = len(chunk) * count
        with httpx.Client(base_url=self.daemon.url, trust_env=False) as client:
            put = client.put(route, content=repeat(chunk, count))
            self.assertEqual(put.status_code, 200, put.text)
            self.assertEqual(put.json()["size_bytes"], size)
            head = client.head(route)
            self.assertEqual(head.status_code, 200)
            self.assertEqual(int(head.headers["content-length"]), size)
            self.assertEqual(client.post("/rpc", content=repeat(chunk, count)).status_code, 413)
            payload = b"hello"
            small = "/blobs/" + sha256(payload).hexdigest()
            with patch.object(routes, "MAX_BLOB_BYTES", 4):
                for body in (payload, iter([payload[:3], payload[3:]])):
                    self.assertEqual(client.put(small, content=body).status_code, 413)
            self.daemon.blob_store.max_total_bytes = size + 4
            self.assertEqual(client.put(small, content=payload).status_code, 413)
            self.assertEqual(client.head(small).status_code, 404)
            self.assertEqual(client.head(route).status_code, 200)
            self.assertEqual(list(self.daemon.blob_store.blob_dir.iterdir()),
                             [self.daemon.blob_store.blob_dir / digest.hexdigest()])

    def test_reply_eviction_and_pending_capacity_preserve_retry_identity(self):
        from threading import Event
        from qwen_worker.http_daemon.replies import ReplyExpiredError, RetryCapacityError, RetryReplies

        dispatch = self.daemon.dispatch
        epoch = self.headers["X-Portia-Mount-Epoch"]
        dispatch.completed = RetryReplies(max_keys=2, max_bytes=34)
        row = {"op": "consume_token", "kv_slot": "a"}
        entered, finish = Event(), Event()
        def forward(engine, request):
            entered.set()
            self.assertTrue(finish.wait(5))
            return {"status": "ok", "n": request.get("n")}
        with patch("qwen_worker.http_daemon.dispatch.handle_worker_request", side_effect=forward) as run, \
             patch("qwen_worker.http_daemon.dispatch.MAX_PENDING_RPC", 1):
            pending = dispatch.submit(row, "first", "unreleased", epoch)
            try:
                self.assertTrue(entered.wait(5))
                self.assertIs(dispatch.submit(row, "first", "unreleased", epoch), pending)
                with self.assertRaises(RetryCapacityError):
                    dispatch.submit(row, "second", "unreleased", epoch)
            finally:
                finish.set()
            self.assertEqual(pending.result()[0], 200)
            dispatch.submit(row, "second", "unreleased", epoch).result()
            self.assertEqual(dispatch.submit(row, "second", "unreleased", epoch).result()[0], 200)
            with self.assertRaises(ReplyExpiredError):
                dispatch.submit(row, "first", "unreleased", epoch)
            with self.assertRaises(RetryCapacityError):
                dispatch.submit(row, "third", "unreleased", epoch)
            self.assertEqual(run.call_count, 2)
            dispatch.submit({"op": "runtime_metadata"}, "read", None, None).result()
            self.assertEqual(len(dispatch.completed.identities), 2)

    def test_cancelled_quota_reservation_releases_staged_bytes(self):
        import hashlib
        store = self.daemon.blob_store
        store.max_total_bytes = 5
        digest = hashlib.sha256(b"hello").hexdigest()
        async def exercise():
            entered = asyncio.Event()
            async def stalled():
                yield b"hell"
                entered.set()
                await asyncio.Event().wait()
            async def entire(payload=b"hello"):
                yield payload
            upload = asyncio.create_task(store.put_stream(digest, stalled(), strict_quota=True))
            await entered.wait()
            from worker_common.http_common.blob_store import BlobQuotaError
            with self.assertRaises(BlobQuotaError):
                await store.put_stream(hashlib.sha256(b"world").hexdigest(), entire(b"world"), strict_quota=True)
            upload.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await upload
            self.assertEqual(list(store.blob_dir.iterdir()), [])
            self.assertEqual(await store.put_stream(digest, entire(), strict_quota=True), 5)
        asyncio.run(exercise())

    def test_full_store_verifies_stalled_duplicates_without_allocating_disk(self):
        import hashlib
        from worker_common.http_common.blob_store import BlobNotFoundError, BlobQuotaError

        store = self.daemon.blob_store
        store.max_total_bytes = 5
        digest, _ = store.put_bytes(b"hello")
        async def exercise():
            release = asyncio.Event()
            async def stalled(ready):
                yield b"hello"
                ready.set()
                await release.wait()
            async def one(value):
                yield value
            events = [asyncio.Event() for _ in range(3)]
            uploads = [asyncio.create_task(store.put_stream(digest, stalled(event), strict_quota=True))
                       for event in events]
            await asyncio.gather(*(event.wait() for event in events))
            try:
                self.assertEqual(list(store.blob_dir.iterdir()), [store.blob_dir / digest])
                other = hashlib.sha256(b"x").hexdigest()
                with self.assertRaises(BlobQuotaError):
                    await store.put_stream(other, one(b"x"), strict_quota=True)
                self.assertEqual(store.total_bytes, 5)
            finally:
                release.set()
            self.assertEqual(await asyncio.gather(*uploads), [5, 5, 5])
            ready = asyncio.Event()
            release.clear()
            retry = asyncio.create_task(store.put_stream(digest, stalled(ready), strict_quota=True))
            await ready.wait()
            store.delete(digest)
            release.set()
            with self.assertRaises(BlobNotFoundError):
                await retry
            self.assertEqual(list(store.blob_dir.iterdir()), [])
        asyncio.run(exercise())

    def test_idempotency_serialization_guard_cancel_error_dict_and_blob_startup_cleanup(self):
        import os as _os
        from pathlib import Path
        from worker_common.http_common.blob_store import BlobStore

        dispatch = self.daemon.dispatch
        epoch = self.headers["X-Portia-Mount-Epoch"]
        calls = 0

        def non_serializable_worker(_engine, _req):
            nonlocal calls
            calls += 1
            return {"status": "ok", "bad": float("nan")}

        with patch("qwen_worker.http_daemon.dispatch.handle_worker_request", side_effect=non_serializable_worker):
            req = {"op": "consume_token", "kv_slot": "a"}
            code1, err1 = dispatch.submit(req, "nan-key", "unreleased", epoch).result()
            code2, err2 = dispatch.submit(req, "nan-key", "unreleased", epoch).result()
        self.assertEqual(calls, 1)
        self.assertEqual((code1, err1["error_kind"]), (200, "request_error"))
        self.assertEqual((code1, err1), (code2, err2))

        # `_merge_cancelled` surfaces error dicts lacking `"outcomes"` instead of raising `KeyError`.
        from qwen_worker.http_daemon.dispatch import _merge_cancelled

        batch_req = {"op": "frontier_slot_batch", "requests": [{"op": "prefill", "kv_slot": "a"}]}
        err_dict = {"status": "error", "error_kind": "request_error", "message": "bad batch"}
        self.assertEqual(_merge_cancelled(batch_req, err_dict, {"a"}), err_dict)
        self.assertEqual(_merge_cancelled(batch_req, err_dict, {"a"}, survivor_only=True), err_dict)

        # `BlobStore` cleans aged stale `.put_*`, `.stage_*`, and `.xdev_*` temp files on startup while preserving fresh in-flight uploads.
        with TemporaryDirectory() as tmp:
            import time as _time
            bdir = Path(tmp)
            old_ts = _time.time() - 3600.0
            for stale in (".put_deadbeef.tmp", ".stage_123.tmp", ".xdev_abc.tmp"):
                p = bdir / stale
                p.write_bytes(b"partial")
                _os.utime(p, (old_ts, old_ts))
            inflight = bdir / ".put_inflight.tmp"
            inflight.write_bytes(b"active")
            fsynced: list[int] = []
            with patch.object(_os, "fsync", side_effect=lambda fd: fsynced.append(fd)):
                fresh = BlobStore(bdir)
                self.assertEqual(list(bdir.iterdir()), [inflight])
                inflight.unlink()
                sha, sz = fresh.put_bytes(b"durable")
            self.assertEqual(sz, 7)
            self.assertTrue(fsynced)
            self.assertEqual(list(bdir.iterdir()), [bdir / sha])

        # `QwenHttpDaemon.close()` passes `cancel_futures=True` to `executor.shutdown`.
        with patch.object(self.daemon.dispatch.executor, "shutdown", wraps=self.daemon.dispatch.executor.shutdown) as shut:
            self.daemon.close()
            shut.assert_called_with(cancel_futures=True)
