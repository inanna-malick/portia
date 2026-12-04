"""HTTP bindings for the resident Qwen protocol."""
import asyncio
import json
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from worker_common.http_common.blob_store import BlobNotFoundError, BlobQuotaError, validate_sha256_hex

MAX_BLOB_BYTES = 256 * 1024 * 1024
MAX_HTTP_BODY_BYTES = 16 * 1024 * 1024


class BodyTooLarge(ValueError):
    pass


async def body_chunks(request, limit=MAX_HTTP_BODY_BYTES):
    if int(request.headers.get("content-length", 0)) > limit:
        raise BodyTooLarge(f"request body exceeds {limit // (1024 * 1024)} MiB limit")
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise BodyTooLarge(f"request body exceeds {limit // (1024 * 1024)} MiB limit")
        yield chunk


async def json_object(request):
    data = json.loads(b"".join([chunk async for chunk in body_chunks(request)]))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def build_app(daemon):
    @asynccontextmanager
    async def lifespan(app):
        watchdog = asyncio.create_task(daemon.watchdog())
        try:
            yield
        finally:
            watchdog.cancel()
            with suppress(asyncio.CancelledError):
                await watchdog

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(BlobNotFoundError)
    @app.exception_handler(ValueError)
    async def invalid_request(request, exc):
        code = 404 if isinstance(exc, BlobNotFoundError) else 400
        if isinstance(exc, (BlobQuotaError, BodyTooLarge)):
            code = 413
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=code)

    @app.middleware("http")
    async def activity(request, call_next):
        if request.method == "GET" and request.url.path in {"/", "/health", "/v1/health", "/rpc", "/v1/rpc"}:
            return await call_next(request)
        daemon.touch()
        daemon.inflight += 1
        try:
            return await call_next(request)
        finally:
            daemon.inflight -= 1
            daemon.touch()

    @app.get("/")
    @app.get("/rpc")
    @app.get("/v1/rpc")
    @app.get("/health")
    @app.get("/v1/health")
    async def health():
        return daemon.health()

    @app.post("/lease/heartbeat")
    @app.post("/v1/lease/heartbeat")
    async def heartbeat(request: Request):
        body = await json_object(request)
        slots = body.get("active_slots", [])
        lease_id = body.get("lease_id")
        if lease_id is not None and not isinstance(lease_id, str):
            raise ValueError("lease_id must be a string or null")
        if not isinstance(slots, list) or any(not isinstance(s, str) for s in slots):
            raise ValueError("active_slots must be a list of strings")
        if not daemon.wall_expired():
            daemon.draining = False
        return {"status": "ok", "lease_id": lease_id, "refreshed_slots": len(slots)}

    @app.api_route("/blobs/{sha256}", methods=["GET", "HEAD", "PUT", "DELETE"])
    async def blob(sha256: str, request: Request):
        validate_sha256_hex(sha256)
        store = daemon.blob_store
        if request.method == "PUT":
            size = await store.put_stream(sha256, body_chunks(request, MAX_BLOB_BYTES), strict_quota=True)
            return {"status": "ok", "sha256": sha256, "size_bytes": size}
        if request.method == "DELETE":
            return {"status": "ok", "sha256": sha256, "deleted": store.delete(sha256)}
        hit = store.head(sha256)
        if hit is None:
            raise BlobNotFoundError(f"blob {sha256} not found")
        path, size = hit
        headers = {"ETag": f'"{sha256}"', "Content-Length": str(size)}
        if request.method == "HEAD":
            return Response(headers=headers)
        return FileResponse(path, media_type="application/octet-stream", headers=headers)

    async def submit(request, operation, *args, **kwargs):
        release = request.headers.get("X-Portia-Bank-Release")
        epoch = request.headers.get("X-Portia-Mount-Epoch")
        try:
            future = operation(*args, release, epoch, **kwargs)
            return await asyncio.shield(asyncio.wrap_future(future))
        except Exception as exc:
            code, result = daemon.dispatch.error(exc)
            return JSONResponse(result, status_code=code)

    @app.post("/cancel-slots")
    @app.post("/v1/cancel-slots")
    async def cancel_exact(request: Request):
        body = await json_object(request)
        slots = body.get("slot_ids")
        if not isinstance(slots, list) or not slots or any(not isinstance(s, str) or not s.strip() for s in slots):
            raise ValueError("slot_ids must be a nonempty list of slot names")
        names = {s.strip() for s in slots}
        dropped = await submit(request, daemon.dispatch.cancel, names.__contains__)
        if isinstance(dropped, Response):
            return dropped
        return {"status": "ok", "cancelled_slots": dropped}

    @app.post("/cancel/{prefix:path}")
    async def cancel_prefix(prefix: str, request: Request):
        prefix = prefix.strip()
        if not prefix:
            raise ValueError("slot prefix must be nonempty")
        def matches(slot):
            return slot.startswith(prefix) and (slot != "default" or prefix == slot)
        dropped = await submit(request, daemon.dispatch.cancel, matches)
        if isinstance(dropped, Response):
            return dropped
        return {"status": "ok", "cancelled_prefix": prefix, "cancelled_slots": dropped}

    @app.post("/rpc")
    @app.post("/v1/rpc")
    async def rpc(request: Request):
        req = await json_object(request)
        if not isinstance(req.get("op"), str) or not req["op"]:
            raise ValueError("expected a nonempty worker op")
        key = request.headers.get("Idempotency-Key") or request.headers.get("X-Portia-Request-Id")
        reply = await submit(request, daemon.dispatch.submit, req, key, draining=daemon.draining or daemon.wall_expired())
        if isinstance(reply, Response):
            return reply
        code, result = reply
        return JSONResponse(result, status_code=code)

    return app
