from __future__ import annotations

from .. import http_daemon as _pkg
from . import Any, DEFAULT_INKLING_HTTP_PORT, Path, json, signal, sys, threading


def run_inkling_http_daemon(
    engine: Any,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_INKLING_HTTP_PORT,
    blob_dir: Path | str | None = None,
    idle_shutdown_secs: float = 0.0,
    max_wall_secs: float = 0.0,
) -> int:
    """Run blocking `:18880` resident `FastAPI` + `uvicorn` daemon until `SIGINT`/`SIGTERM` or watchdog exit."""
    daemon = _pkg.InklingHttpDaemon(
        engine,
        host=host,
        port=port,
        blob_dir=blob_dir,
        idle_shutdown_secs=idle_shutdown_secs,
        max_wall_secs=max_wall_secs,
    )
    banner = {
        "status": "http_daemon_listening",
        "host": daemon.host,
        "port": daemon.port,
        "url": daemon.url,
        "blob_dir": str(daemon.blob_store.blob_dir),
    }
    sys.stderr.write(json.dumps(banner) + "\n")
    sys.stderr.flush()

    stop_once = threading.Event()

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        if not stop_once.is_set():
            stop_once.set()
            daemon.request_shutdown()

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


__all__ = [
    "DEFAULT_INKLING_HTTP_PORT",
    "DaemonBusyError",
    "IDEMPOTENCY_CACHE_MAXSIZE",
    "IDEMPOTENCY_TTL_SECS",
    "InklingHttpDaemon",
    "MAX_HTTP_BODY_BYTES",
    "run_inkling_http_daemon",
]
