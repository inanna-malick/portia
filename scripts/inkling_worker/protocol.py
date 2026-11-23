"""JSON-line protocol dispatcher for `portia_inkling_stdio_worker.py` (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`)."""
from __future__ import annotations

from typing import Any

TOK_MESSAGE_USER: int = 200_000
TOK_MESSAGE_MODEL: int = 200_001
TOK_MESSAGE_SYSTEM: int = 200_002
TOK_MESSAGE_TOOL: int = 200_003
TOK_CONTENT_TEXT: int = 200_004
TOK_CONTENT_IMAGE: int = 200_005
TOK_MODEL_END_SAMPLING: int = 200_006
TOK_CONTENT_THINKING: int = 200_008
TOK_END_MESSAGE: int = 200_010
TOK_CONTENT_TOOL_ERROR: int = 200_022
TOK_CONTENT_XML: int = 200_024
TOK_INVOKE_TOOL_JSON: int = 200_049
TOK_IMAGE_PLACEHOLDER: int = 200_054
TOK_INVOKE_TOOL_TEXT: int = 200_057


def handle_inkling_worker_request(engine: Any, req: dict[str, Any]) -> dict[str, Any]:
    """Dispatch `runtime_metadata`, `prefill`, `generate_span`, `replay_from_snapshot`, and `capture_visit48_sidecar`."""
    raise NotImplementedError("@scaffold: Station 4")
