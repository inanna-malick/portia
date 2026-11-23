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
    """Dispatch `Inkling` dumb-tensor JSON-over-stdio ops (`ADR-01`, `ADR-06`, `ADR-08`, `ADR-10`).

    Supported `op`s:
    - `runtime_metadata`
    - `reset_session`
    - `begin_task` (alias `reset_task_state`)
    - `prefill` (including `token_batches` chunked replay)
    - `generate_span`
    - `replay_from_snapshot`
    - `capture_visit48_sidecar`
    - `clone_kv_slot`
    - `drop_kv_slot`

    `generate_span` must emit `spans` matching `InklingTmlV0Protocol::verify_pen_schedule`:
    1. `TurnOpenPrefill` (`HarnessPen`, `OrientTrunk` or `Base`)
    2. Optional `ThinkingBody` (`PayloadPen`, `Role:*` or `Base`) + `PostThinkingPrefill` (`HarnessPen`)
    3. `ModeLabel` (`RouterPen`, `OrientTrunk` or `Base`) across `header_token_ids`
    4. `PayloadBody` (`PayloadPen`, `ExoPayload:<tool>` or `Base`) across `payload_token_ids`
    5. `TurnComplete` (`HarnessPen`, `Base`) across `<|end_message|><|model_end_sampling|>` (`200010, 200006`)
    """
    raise NotImplementedError("@scaffold: Station 4")
