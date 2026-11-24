"""Resident loopback HTTP JSON-RPC 2.0 + `/rpc` daemon (`--http-port <PORT>`, e.g. `:18880`)
with vLLM-style cross-episode `[B, 1, D]` continuous batching across concurrent `generate_span`
requests and per-tick interleaved RPC dispatch (`D4`)."""
from __future__ import annotations

from collections import deque
from collections.abc import Generator
from concurrent.futures import Future
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import signal
import sys
import threading
import time
from typing import Any

from qwen_worker.kv_slot import _normalize_kv_slot_id

from .step_batcher import BatchStepCursor, BatchStepResult

DEFAULT_INKLING_HTTP_PORT: int = 18880
MAX_HTTP_BODY_BYTES: int = 16 * 1024 * 1024


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


@dataclass(slots=True)
class _QueuedSpanRequest:
    req: dict[str, Any]
    slot_id: str
    future: Future[dict[str, Any]]


@dataclass(slots=True)
class _ActiveSpanCoroutine:
    item: _QueuedSpanRequest
    coro: Generator[BatchStepCursor, BatchStepResult, dict[str, Any]]
    demand: BatchStepCursor


def _resolve_deflated_siblings_slot(req: dict[str, Any]) -> str:
    inner = req["request"] if isinstance(req.get("request"), dict) else req
    base_turn = inner.get("base_turn") if isinstance(inner.get("base_turn"), dict) else {}
    raw_slot = (
        base_turn.get("kv_slot")
        if base_turn.get("kv_slot") is not None
        else (inner.get("kv_slot") if inner.get("kv_slot") is not None else req.get("kv_slot"))
    )
    return _normalize_kv_slot_id(raw_slot)


def _touched_slots_for_non_span_op(req: dict[str, Any]) -> set[str]:
    op = req.get("op")
    if op == "runtime_metadata":
        return set()
    if op == "generate_deflated_siblings":
        return {_resolve_deflated_siblings_slot(req)}
    if op == "clone_kv_slot":
        slots = {_normalize_kv_slot_id(req.get("src_kv_slot"))}
        raw_dst = req.get("dst_kv_slot")
        if raw_dst is not None and str(raw_dst).strip():
            slots.add(_normalize_kv_slot_id(raw_dst))
        return slots
    if op in (
        "reset_session",
        "reset_task_state",
        "begin_task",
        "prefill",
        "sample_token",
        "consume_token",
        "replay_from_snapshot",
        "splice_kv_slot",
        "capture_visit48_sidecar",
        "drop_kv_slot",
    ):
        return {_normalize_kv_slot_id(req.get("kv_slot"))}
    return set()


def _dispatch_jsonrpc_or_worker_payload(
    engine: Any,
    lock: threading.Lock,
    handler_fn: Any,
    payload: Any,
    *,
    daemon: InklingHttpDaemon | None = None,
) -> tuple[int, Any]:
    """Dispatch either a JSON-RPC 2.0 envelope/batch or a direct dumb-tensor `{op: ...}` object."""
    if isinstance(payload, list):
        if not payload:
            return int(HTTPStatus.BAD_REQUEST), {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Empty JSON-RPC batch"},
            }
        batch_out = []
        for entry in payload:
            _, item_resp = _dispatch_jsonrpc_or_worker_payload(
                engine, lock, handler_fn, entry, daemon=daemon
            )
            if item_resp is not None:
                batch_out.append(item_resp)
        return int(HTTPStatus.OK), batch_out

    if not isinstance(payload, dict):
        return int(HTTPStatus.BAD_REQUEST), {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Request body must be a JSON object"},
        }

    is_jsonrpc = ("jsonrpc" in payload) or ("method" in payload and "op" not in payload)
    if is_jsonrpc:
        req_id = payload.get("id")
        method = str(payload.get("method", "")).strip()
        if not method:
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Missing JSON-RPC 'method'"},
            }
        raw_params = payload.get("params")
        if raw_params is None:
            worker_req: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            worker_req = dict(raw_params)
        else:
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "JSON-RPC 'params' must be an object"},
            }
        if "op" not in worker_req and method not in ("rpc", "worker.rpc", "inkling.rpc"):
            worker_req["op"] = method

        try:
            if daemon is not None:
                result = daemon.execute_worker_request(worker_req)
            else:
                with lock:
                    result = handler_fn(engine, worker_req)
        except Exception as exc:  # noqa: BLE001
            return int(HTTPStatus.OK), {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }
        if "id" not in payload:
            return int(HTTPStatus.NO_CONTENT), None
        return int(HTTPStatus.OK), {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": result,
        }

    try:
        if daemon is not None:
            resp = daemon.execute_worker_request(payload)
        else:
            with lock:
                resp = handler_fn(engine, payload)
    except Exception as exc:  # noqa: BLE001
        resp = {"status": "error", "message": str(exc)}
    return int(HTTPStatus.OK), resp


class InklingHttpDaemon:
    """Thread-safe stdlib `ThreadingHTTPServer` wrapper around `LiveInkling2LoopEngine` with
    cross-episode continuous decode batching (`[B, 1, D]`)."""

    def __init__(
        self,
        engine: Any,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_INKLING_HTTP_PORT,
        coalesce_window_s: float = 0.008,
        coalesce_target_batch: int = 8,
    ) -> None:
        from ..engine import handle_inkling_worker_request

        self.engine = engine
        self.host = str(host)
        self.requested_port = int(port)
        self.lock = threading.Lock()
        self._handler_fn = handle_inkling_worker_request
        self.coalesce_window_s = max(0.0, float(coalesce_window_s))
        self.coalesce_target_batch = max(1, int(coalesce_target_batch))

        self._sched_cond = threading.Condition()
        self._pending_spans: deque[_QueuedSpanRequest] = deque()
        self._active_slot_ids: set[str] = set()
        self._stop_scheduler = False
        self._max_scheduler_batch_size = 0
        daemon_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status_code: int, body_obj: Any) -> None:
                if body_obj is None:
                    self.send_response(status_code)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                encoded = (json.dumps(body_obj) + "\n").encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                if self.close_connection:
                    self.send_header("Connection", "close")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/health", "/v1/health", "/rpc", "/v1/rpc"):
                    with daemon_ref.lock:
                        avail = sorted(
                            b for b in getattr(daemon_ref.engine, "available_banks", []) if b != "Base"
                        )
                        prov = dict(getattr(daemon_ref.engine, "runtime_provenance", {}))
                    self._send_json(
                        int(HTTPStatus.OK),
                        {
                            "status": "ok",
                            "provenance": prov,
                            "available_banks": avail,
                        },
                    )
                    return
                self._send_json(
                    int(HTTPStatus.NOT_FOUND),
                    {"status": "error", "message": f"Unknown endpoint {path!r}"},
                )

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path not in ("/", "/rpc", "/v1/rpc", "/jsonrpc"):
                    self._send_json(
                        int(HTTPStatus.NOT_FOUND),
                        {"status": "error", "message": f"Unknown endpoint {path!r}"},
                    )
                    return
                raw_len = self.headers.get("Content-Length")
                try:
                    n_bytes = int(raw_len) if raw_len is not None else 0
                except ValueError:
                    self.close_connection = True
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {"status": "error", "message": "Invalid Content-Length"},
                    )
                    return
                if n_bytes < 0:
                    self.close_connection = True
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {"status": "error", "message": "Negative Content-Length"},
                    )
                    return
                if n_bytes > MAX_HTTP_BODY_BYTES:
                    self.close_connection = True
                    self._send_json(
                        int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                        {
                            "status": "error",
                            "message": (
                                f"Request body ({n_bytes} bytes) exceeds 16 MiB limit ({MAX_HTTP_BODY_BYTES} bytes)"
                            ),
                        },
                    )
                    return

                raw_body = self.rfile.read(n_bytes)
                try:
                    parsed = json.loads(raw_body.decode("utf-8"))
                except Exception as exc:  # noqa: BLE001
                    self._send_json(
                        int(HTTPStatus.BAD_REQUEST),
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        },
                    )
                    return

                code, resp_obj = _dispatch_jsonrpc_or_worker_payload(
                    daemon_ref.engine,
                    daemon_ref.lock,
                    daemon_ref._handler_fn,
                    parsed,
                    daemon=daemon_ref,
                )
                self._send_json(code, resp_obj)

        self._server = _ReusableThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread: threading.Thread | None = None
        self._sched_thread = threading.Thread(
            target=self._scheduler_loop,
            name="inkling-http-continuous-batcher",
            daemon=True,
        )
        self._sched_thread.start()

    @property
    def port(self) -> int:
        return int(self._server.server_port)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/rpc"

    @property
    def max_observed_batch_size(self) -> int:
        sb_max = int(getattr(getattr(self.engine, "step_batcher", None), "max_observed_batch_size", 0))
        return max(self._max_scheduler_batch_size, sb_max)

    def _can_schedule_continuously(self) -> bool:
        sb = getattr(self.engine, "step_batcher", None)
        return (
            sb is not None
            and hasattr(sb, "_drive_option_c_turn_coroutine")
            and hasattr(sb, "step_decode_batch")
        )

    def _enqueue_span(self, req: dict[str, Any], *, default_slot: str = "default") -> Future[dict[str, Any]]:
        raw_s = req.get("kv_slot")
        slot_id = _normalize_kv_slot_id(raw_s if raw_s is not None else default_slot)
        fut: Future[dict[str, Any]] = Future()
        with self._sched_cond:
            if self._stop_scheduler:
                raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
            self._pending_spans.append(_QueuedSpanRequest(req=dict(req), slot_id=slot_id, future=fut))
            self._sched_cond.notify_all()
        return fut

    def execute_worker_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute a worker `{op: ...}` payload, co-batching concurrent `generate_span` / `generate_span_batch`
        requests across `[B, 1, D]` decode ticks while interleaving short slot ops per token step."""
        op = req.get("op")
        if op == "generate_span" and self._can_schedule_continuously():
            return self._enqueue_span(req).result()

        if op == "generate_span_batch" and self._can_schedule_continuously():
            specs = req.get("specs")
            default_slot = _normalize_kv_slot_id(req.get("kv_slot"))
            if not isinstance(specs, list):
                raise ValueError("generate_span_batch requires a list of ExoIsaTurnRequestSpec objects")
            if not specs:
                return {"status": "generated_span_batch", "outputs": []}
            seen_slots: set[str] = set()
            q_items: list[_QueuedSpanRequest] = []
            for idx, spec in enumerate(specs):
                if not isinstance(spec, dict):
                    raise ValueError(f"generate_span_batch specs[{idx}] must be a JSON object")
                raw_s = spec.get("kv_slot")
                sid = _normalize_kv_slot_id(raw_s if raw_s is not None else default_slot)
                if sid in seen_slots:
                    raise ValueError(
                        f"generate_span_batch requires distinct kv_slot IDs across specs; duplicate {sid!r}"
                    )
                seen_slots.add(sid)
                q_items.append(_QueuedSpanRequest(req=dict(spec), slot_id=sid, future=Future()))
            with self._sched_cond:
                if self._stop_scheduler:
                    raise RuntimeError("InklingHttpDaemon continuous-batching scheduler is shutting down")
                self._pending_spans.extend(q_items)
                self._sched_cond.notify_all()
            outputs: list[dict[str, Any]] = []
            for qi in q_items:
                res = qi.future.result()
                outputs.append({k: v for k, v in res.items() if k != "status"})
            return {"status": "generated_span_batch", "outputs": outputs}

        if op == "generate_deflated_siblings":
            sib_slot_id = _resolve_deflated_siblings_slot(req)
            with self._sched_cond:
                while sib_slot_id in self._active_slot_ids and not self._stop_scheduler:
                    self._sched_cond.wait(timeout=0.05)
                self._active_slot_ids.add(sib_slot_id)
            try:
                with self.lock:
                    return self._handler_fn(self.engine, req)
            finally:
                self._release_slots([sib_slot_id])

        touched = _touched_slots_for_non_span_op(req)
        effective_req = req
        with self._sched_cond:
            while touched and (touched & self._active_slot_ids) and not self._stop_scheduler:
                self._sched_cond.wait(timeout=0.05)
            if op == "page_inactive_slots" and self._active_slot_ids:
                raw_active = req.get("active_kv_slots")
                if isinstance(raw_active, list):
                    effective_req = dict(req)
                    effective_req["active_kv_slots"] = [*raw_active, *sorted(self._active_slot_ids)]

        with self.lock:
            return self._handler_fn(self.engine, effective_req)

    def _pop_admissible_pending_locked(self) -> list[_QueuedSpanRequest]:
        admitted: list[_QueuedSpanRequest] = []
        deferred: deque[_QueuedSpanRequest] = deque()
        while self._pending_spans:
            item = self._pending_spans.popleft()
            if item.slot_id in self._active_slot_ids:
                deferred.append(item)
            else:
                self._active_slot_ids.add(item.slot_id)
                admitted.append(item)
        self._pending_spans = deferred
        return admitted

    def _release_slots(self, slot_ids: list[str]) -> None:
        if not slot_ids:
            return
        with self._sched_cond:
            for sid in slot_ids:
                self._active_slot_ids.discard(sid)
            self._sched_cond.notify_all()

    def _scheduler_loop(self) -> None:
        active_coros: list[_ActiveSpanCoroutine] = []
        while True:
            with self._sched_cond:
                while not active_coros and not self._pending_spans and not self._stop_scheduler:
                    self._sched_cond.wait()
                if self._stop_scheduler and not active_coros and not self._pending_spans:
                    break
                if (
                    not active_coros
                    and self.coalesce_window_s > 0.0
                    and 0 < len(self._pending_spans) < self.coalesce_target_batch
                    and not self._stop_scheduler
                ):
                    deadline = time.monotonic() + self.coalesce_window_s
                    while (
                        len(self._pending_spans) < self.coalesce_target_batch
                        and not self._stop_scheduler
                    ):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._sched_cond.wait(timeout=rem)
                newly_admitted = self._pop_admissible_pending_locked()

            if newly_admitted:
                early_released: list[str] = []
                with self.lock:
                    sb = self.engine.step_batcher
                    for item in newly_admitted:
                        try:
                            coro = sb._drive_option_c_turn_coroutine(item.req, item.slot_id)
                            first_demand = next(coro)
                            active_coros.append(
                                _ActiveSpanCoroutine(item=item, coro=coro, demand=first_demand)
                            )
                        except StopIteration as stop:
                            item.future.set_result({"status": "generated_span", **stop.value})
                            early_released.append(item.slot_id)
                        except Exception as exc:  # noqa: BLE001
                            item.future.set_exception(exc)
                            early_released.append(item.slot_id)
                self._release_slots(early_released)

            if not active_coros:
                continue

            b_cur = len(active_coros)
            if b_cur > self._max_scheduler_batch_size:
                self._max_scheduler_batch_size = b_cur

            finished_slots: list[str] = []
            next_active: list[_ActiveSpanCoroutine] = []
            with self.lock:
                sb = self.engine.step_batcher
                demands = [ac.demand for ac in active_coros]
                try:
                    step_results = sb.step_decode_batch(demands)
                except Exception as exc:  # noqa: BLE001
                    for ac in active_coros:
                        if not ac.item.future.done():
                            ac.item.future.set_exception(exc)
                        finished_slots.append(ac.item.slot_id)
                    active_coros = []
                    self._release_slots(finished_slots)
                    continue

                for ac, step_res in zip(active_coros, step_results):
                    try:
                        next_demand = ac.coro.send(step_res)
                        ac.demand = next_demand
                        next_active.append(ac)
                    except StopIteration as stop:
                        ac.item.future.set_result({"status": "generated_span", **stop.value})
                        finished_slots.append(ac.item.slot_id)
                    except Exception as exc:  # noqa: BLE001
                        ac.item.future.set_exception(exc)
                        finished_slots.append(ac.item.slot_id)
            active_coros = next_active
            self._release_slots(finished_slots)

    def start_background(self) -> InklingHttpDaemon:
        if self._thread is not None and self._thread.is_alive():
            return self
        t = threading.Thread(target=self._server.serve_forever, name="inkling-http-daemon", daemon=True)
        t.start()
        self._thread = t
        return self

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._thread = None
        with self._sched_cond:
            self._stop_scheduler = True
            while self._pending_spans:
                abandoned = self._pending_spans.popleft()
                if not abandoned.future.done():
                    abandoned.future.set_exception(RuntimeError("InklingHttpDaemon closed"))
            self._sched_cond.notify_all()
        if self._sched_thread.is_alive():
            self._sched_thread.join(timeout=5.0)

    def shutdown(self) -> None:
        self.close()


def run_inkling_http_daemon(
    engine: Any,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_INKLING_HTTP_PORT,
) -> int:
    """Run blocking `:18880` resident HTTP JSON-RPC daemon until `SIGINT`/`SIGTERM`."""
    daemon = InklingHttpDaemon(engine, host=host, port=port)
    banner = {
        "status": "http_daemon_listening",
        "host": daemon.host,
        "port": daemon.port,
        "url": daemon.url,
    }
    sys.stderr.write(json.dumps(banner) + "\n")
    sys.stderr.flush()

    stop_once = threading.Event()

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        if not stop_once.is_set():
            stop_once.set()
            threading.Thread(target=daemon._server.shutdown, daemon=True).start()

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _request_shutdown)
    signal.signal(signal.SIGTERM, _request_shutdown)
    try:
        daemon.serve_forever()
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        daemon.close()
        engine.close()
    return 0
