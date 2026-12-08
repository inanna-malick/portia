from __future__ import annotations

from .. import http_daemon as _pkg
from . import Any, AsyncIterator, FastAPI, JSONResponse, Request, Response, asyncio, json


class _HttpRoutes:
    def _build_fastapi_app(self) -> FastAPI:
        daemon_ref = self

        @_pkg.asynccontextmanager
        async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
            wd_task = asyncio.create_task(daemon_ref._watchdog_loop())
            try:
                yield
            finally:
                wd_task.cancel()
                with _pkg.suppress(asyncio.CancelledError):
                    await wd_task

        app = _pkg.FastAPI(title="portia-inkling-worker", lifespan=_lifespan, docs_url=None, redoc_url=None)

        @app.get("/")
        @app.get("/health")
        @app.get("/v1/health")
        @app.get("/rpc")
        @app.get("/v1/rpc")
        async def get_health() -> JSONResponse:
            payload = await asyncio.to_thread(daemon_ref._build_health_payload)
            return _pkg.JSONResponse(payload, status_code=int(_pkg.HTTPStatus.OK))

        @app.post("/lease/heartbeat")
        @app.post("/v1/lease/heartbeat")
        async def post_lease_heartbeat() -> JSONResponse:
            payload = await asyncio.to_thread(daemon_ref.touch_heartbeat)
            return _pkg.JSONResponse(payload, status_code=int(_pkg.HTTPStatus.OK))

        @app.head("/blobs/{sha256}")
        async def head_blob(sha256: str) -> Response:
            daemon_ref.touch_activity()
            try:
                hit = daemon_ref.blob_store.head(sha256)
            except ValueError as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            if hit is None:
                return _pkg.Response(
                    status_code=int(_pkg.HTTPStatus.NOT_FOUND),
                    media_type="application/json",
                )
            _, size_bytes = hit
            return _pkg.Response(
                status_code=int(_pkg.HTTPStatus.OK),
                headers={"Content-Length": str(size_bytes), "ETag": f'"{sha256}"'},
            )

        @app.put("/blobs/{sha256}")
        async def put_blob(sha256: str, request: Request) -> JSONResponse:
            daemon_ref.touch_activity()
            try:
                _pkg.validate_sha256_hex(sha256)
                size_bytes = await daemon_ref.blob_store.put_stream(sha256, request.stream())
            except (ValueError, _pkg.BlobDigestMismatchError) as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            daemon_ref.touch_activity()
            return _pkg.JSONResponse(
                {"status": "ok", "sha256": sha256, "size_bytes": size_bytes},
                status_code=int(_pkg.HTTPStatus.OK),
            )

        @app.get("/blobs/{sha256}")
        async def get_blob(sha256: str) -> Response:
            daemon_ref.touch_activity()
            try:
                path = daemon_ref.blob_store.require_path(sha256)
            except ValueError as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            except _pkg.BlobNotFoundError as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.NOT_FOUND),
                )
            return _pkg.FileResponse(
                path,
                media_type="application/octet-stream",
                headers={"ETag": f'"{sha256}"'},
            )

        @app.delete("/blobs/{sha256}")
        async def delete_blob(sha256: str) -> JSONResponse:
            daemon_ref.touch_activity()
            try:
                deleted = daemon_ref.blob_store.delete(sha256)
            except ValueError as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            return _pkg.JSONResponse(
                {
                    "status": "ok",
                    "deleted": deleted,
                    "sha256": sha256,
                },
                status_code=int(_pkg.HTTPStatus.OK),
            )

        @app.post("/cancel-slots")
        @app.post("/v1/cancel-slots")
        async def post_cancel_exact_slots(request: Request) -> JSONResponse:
            daemon_ref.touch_activity()
            try:
                body = await request.json()
            except Exception as exc:  # noqa: BLE001
                return _pkg.JSONResponse(
                    {"status": "error", "message": f"Invalid JSON body: {exc}"},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            raw_slots = body.get("slot_ids") if isinstance(body, dict) else None
            if not isinstance(raw_slots, list) or not any(isinstance(s, str) and s.strip() for s in raw_slots):
                return _pkg.JSONResponse(
                    {"status": "error", "message": "slot_ids must be a non-empty list of slot strings"},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            try:
                cancelled_slots = await asyncio.to_thread(daemon_ref._cancel_exact_slots_sync, raw_slots)
            except ValueError as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            except TimeoutError as exc:
                daemon_ref.touch_activity()
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.GATEWAY_TIMEOUT),
                )
            daemon_ref.touch_activity()
            return _pkg.JSONResponse(
                {
                    "status": "ok",
                    "cancelled_slots": cancelled_slots,
                },
                status_code=int(_pkg.HTTPStatus.OK),
            )

        @app.post("/cancel/{slot_prefix:path}")
        async def post_cancel_slot_prefix(slot_prefix: str) -> JSONResponse:
            daemon_ref.touch_activity()
            if not slot_prefix.strip():
                return _pkg.JSONResponse(
                    {"status": "error", "message": "slot_prefix must be non-empty"},
                    status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                )
            try:
                cancelled_slots = await asyncio.to_thread(daemon_ref._cancel_prefix_sync, slot_prefix)
            except TimeoutError as exc:
                daemon_ref.touch_activity()
                return _pkg.JSONResponse(
                    {"status": "error", "message": str(exc)},
                    status_code=int(_pkg.HTTPStatus.GATEWAY_TIMEOUT),
                )
            daemon_ref.touch_activity()
            return _pkg.JSONResponse(
                {
                    "status": "ok",
                    "cancelled_prefix": slot_prefix,
                    "cancelled_slots": cancelled_slots,
                },
                status_code=int(_pkg.HTTPStatus.OK),
            )

        @app.post("/rpc")
        @app.post("/v1/rpc")
        async def post_rpc(request: Request) -> Response:
            daemon_ref.touch_activity()
            raw_cl = request.headers.get("content-length")
            if raw_cl is not None:
                try:
                    cl_val = int(raw_cl)
                except ValueError:
                    return _pkg.JSONResponse(
                        {"status": "error", "message": "Invalid Content-Length"},
                        status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                        headers={"Connection": "close"},
                    )
                if cl_val < 0:
                    return _pkg.JSONResponse(
                        {"status": "error", "message": "Negative Content-Length"},
                        status_code=int(_pkg.HTTPStatus.BAD_REQUEST),
                        headers={"Connection": "close"},
                    )
                if cl_val > _pkg.MAX_HTTP_BODY_BYTES:
                    return _pkg.JSONResponse(
                        {
                            "status": "error",
                            "message": (
                                f"Request body ({cl_val} bytes) exceeds 16 MiB limit ({_pkg.MAX_HTTP_BODY_BYTES} bytes)"
                            ),
                        },
                        status_code=int(_pkg.HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                        headers={"Connection": "close"},
                    )

            chunks: list[bytes] = []
            read_total = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                read_total += len(chunk)
                if read_total > _pkg.MAX_HTTP_BODY_BYTES:
                    return _pkg.JSONResponse(
                        {
                            "status": "error",
                            "message": (
                                f"Request body ({read_total} bytes) exceeds 16 MiB limit ({_pkg.MAX_HTTP_BODY_BYTES} bytes)"
                            ),
                        },
                        status_code=int(_pkg.HTTPStatus.REQUEST_ENTITY_TOO_LARGE),
                        headers={"Connection": "close"},
                    )
                chunks.append(bytes(chunk))
            raw_body = b"".join(chunks)

            try:
                parsed = json.loads(raw_body)
            except ValueError as exc:
                return _pkg.JSONResponse(
                    {"status": "error", "message": f"Invalid worker JSON: {exc}"},
                    status_code=_pkg.HTTPStatus.BAD_REQUEST,
                )
            if not isinstance(parsed, dict) or not isinstance(parsed.get("op"), str) or not parsed["op"]:
                return _pkg.JSONResponse(
                    {"status": "error", "message": "Expected a worker object with a non-empty op string"},
                    status_code=_pkg.HTTPStatus.BAD_REQUEST,
                )

            # Admission rechecks the handshake binding under the scheduler or device lock.
            parsed["_expected_bank_release"] = request.headers.get("X-Portia-Bank-Release")
            req_key = (
                request.headers.get("Idempotency-Key")
                or request.headers.get("X-Portia-Request-Id")
                or ""
            ).strip()

            if req_key and req_key in daemon_ref._completed_replies:
                cached_code, cached_obj = daemon_ref._completed_replies[req_key]
                return _pkg.JSONResponse(cached_obj, status_code=cached_code)

            if req_key and req_key in daemon_ref._inflight_requests:
                inflight_fut = daemon_ref._inflight_requests[req_key]
                code, resp_obj = await asyncio.shield(inflight_fut)
                return _pkg.JSONResponse(resp_obj, status_code=code)

            loop = asyncio.get_running_loop()
            own_fut: asyncio.Future[tuple[int, Any]] | None = None
            if req_key:
                own_fut = loop.create_future()
                daemon_ref._inflight_requests[req_key] = own_fut

            daemon_ref._http_inflight_count += 1
            try:
                code, resp_obj = await asyncio.to_thread(daemon_ref._dispatch_worker_http, parsed)
                if req_key and code == _pkg.HTTPStatus.OK and resp_obj.get("status") != "error":
                    daemon_ref._completed_replies[req_key] = (code, resp_obj)
                if own_fut is not None and not own_fut.done():
                    own_fut.set_result((code, resp_obj))
            except BaseException as exc:
                if own_fut is not None and not own_fut.done():
                    own_fut.set_exception(exc)
                raise
            finally:
                daemon_ref._http_inflight_count = max(0, daemon_ref._http_inflight_count - 1)
                if req_key:
                    daemon_ref._inflight_requests.pop(req_key, None)
                daemon_ref.touch_activity()

            return _pkg.JSONResponse(resp_obj, status_code=code)

        _pkg.mount_lab_routes(app, self)
        return app

    def _dispatch_worker_http(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            return _pkg.HTTPStatus.OK, self.execute_worker_request(payload)
        except _pkg.DaemonBusyError as exc:
            return _pkg.HTTPStatus.CONFLICT, {"status": "error", "message": str(exc)}
        except _pkg.BlobNotFoundError as exc:
            return _pkg.HTTPStatus.NOT_FOUND, {"status": "error", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return _pkg.HTTPStatus.OK, {"status": "error", "message": str(exc)}
