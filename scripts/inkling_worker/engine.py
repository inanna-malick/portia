"""`LiveInkling2LoopEngine` driving 1-RTT `GenerateSpan` with two-stage `RoutedSpanBranch` switching (`ADR-06`, `ADR-08`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RoutedBranchSpec:
    branch_id: str
    route: str
    header_token_ids: tuple[int, ...]
    payload_bank: str
    grammar_spec: dict[str, Any]
    max_payload_tokens: int
    header_prefix_text: str = ""


class LiveInkling2LoopEngine:
    """`48`-visit `Inkling2LoopForCausalLM` dumb-tensor worker engine (`ADR-06`, `ADR-08`, `ADR-10`)."""

    def __init__(
        self,
        model_path: str = "thinkingmachines/Inkling-2-Mini",
        cartridge_json: str | None = None,
        *,
        model_family: str | None = None,
        allow_cartridge_model_mismatch: bool = False,
    ) -> None:
        raise NotImplementedError("@scaffold: Station 4")

    def generate_span(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Decode optional `<|content_thinking|>`, route `1–2` header tokens under `OrientTrunk`, switch to `(payload_bank, grammar_spec)`, and strip thinking via snapshot rollback (`ΔKV == 0.0`)."""
        raise NotImplementedError("@scaffold: Station 4")

    def replay_from_snapshot(self, req: dict[str, Any], *, kv_slot: str = "default") -> dict[str, Any]:
        """Restore `snapshot_id` and chunk-prefill `suffix_spans` (`ADR-08`)."""
        raise NotImplementedError("@scaffold: Station 4")

    def close(self) -> None:
        return None


InklingStdioWorker = LiveInkling2LoopEngine
