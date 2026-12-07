"""Socket ownership, liveness and checkpoint residency for the Qwen HTTP worker."""
import asyncio
import json
import os
import socket
import sys
import time

import uvicorn
from worker_common.http_common.blob_store import BlobStore
from .dispatch import Dispatch
from .routes import build_app


class QwenHttpDaemon:
    def __init__(self, engine, *, host="127.0.0.1", port=18881, blob_dir=None,
                 idle_shutdown_secs=0.0, max_wall_secs=0.0):
        self.engine = engine
        self.host = host
        self.blob_store = BlobStore(blob_dir)
        self.dispatch = Dispatch(engine, self.blob_store)
        self.started = self._last_activity_monotonic = time.monotonic()
        self.idle_shutdown_secs = idle_shutdown_secs
        self.max_wall_secs = max_wall_secs
        self.inflight = 0
        self.draining = False
        self.app = build_app(self)
        self.server = uvicorn.Server(uvicorn.Config(self.app, log_level="error", access_log=False))
        self.socket = socket.create_server((host, port))
        self.port = self.socket.getsockname()[1]
        self.url = f"http://{host}:{self.port}"

    def touch(self):
        self._last_activity_monotonic = time.monotonic()

    def wall_expired(self):
        return self.max_wall_secs > 0 and time.monotonic() - self.started >= self.max_wall_secs

    def health(self):
        with self.dispatch.table.lock:
            meta = self.dispatch.metadata
            return dict(meta, status="ok", draining=self.draining, worker_pid=os.getpid(),
                        checkpoint_load_count=self.engine.checkpoint_load_count,
                        frontier_max_batch_size=meta.get("frontier_max_batch_size"),
                        active_kv_slots=self.dispatch.active_count, non_empty_kv_slots=len(self.dispatch.warm),
                        inflight_requests=self.inflight, blob_store_bytes=self.blob_store.total_bytes,
                        executable_ready=not getattr(self.engine, "_worker_poisoned", False)
                        and bool(meta.get("executable_ready")))

    async def watchdog(self):
        deadlines = [d for d in (self.max_wall_secs, self.idle_shutdown_secs) if d > 0]
        if not deadlines:
            return
        while True:
            await asyncio.sleep(min(1, max(0.05, min(deadlines) / 4)))
            if self.wall_expired():
                # Uvicorn closes admission and waits for accepted HTTP exchanges. The
                # executor is joined before the owner closes the resident engine.
                self.draining = True
                self.request_shutdown()
                return
            idle = time.monotonic() - self._last_activity_monotonic
            with self.dispatch.table.lock:
                if self.inflight or self.dispatch.table.leases or self.dispatch.table.tombstones:
                    continue
                if self.idle_shutdown_secs > 0 and idle >= self.idle_shutdown_secs:
                    self.draining = True
                if self.draining and not self.dispatch.warm:
                    self.request_shutdown()
                    return

    def serve_forever(self):
        self.server.run(sockets=[self.socket])

    def request_shutdown(self):
        self.server.should_exit = True

    def close(self):
        self.request_shutdown()
        self.socket.close()
        self.dispatch.executor.shutdown(cancel_futures=True)


def serve_http_daemon(engine, **kwargs):
    daemon = QwenHttpDaemon(engine, **kwargs)
    try:
        print(json.dumps({"status": "http_daemon_listening", "host": daemon.host, "port": daemon.port,
                          "url": daemon.url, "blob_dir": str(daemon.blob_store.blob_dir),
                          "worker_pid": os.getpid()}), file=sys.stderr, flush=True)
        daemon.serve_forever()
    finally:
        daemon.close()
    return 0
