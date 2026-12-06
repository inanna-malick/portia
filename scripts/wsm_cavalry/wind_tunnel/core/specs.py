"""Domain-independent constants, path resolvers, `u64` seed parser, and preflight smoke specs (`core.specs`)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ... import wind_tunnel as _pkg

DEFAULT_REMOTE_ROOT: str = "/content/portia_wind_tunnel"
HTTP_DAEMON_HOST: str = "127.0.0.1"
VALID_WORKER_TRANSPORTS: tuple[str, str] = ("resident-http", "stdio")


def resolve_repo_root() -> Path:
    """Resolve the repository root relative to this module with zero hardcoded host paths."""
    return _pkg.Path(__file__).resolve().parents[4]


def resolve_scripts_dir(repo_root: Path | None = None) -> Path:
    """Resolve the `scripts/` directory relative to `repo_root`."""
    root = _pkg.Path(repo_root).resolve() if repo_root is not None else _pkg.resolve_repo_root()
    return root / "scripts"


def parse_u64_seed(raw: str | int, label: str = "seed") -> tuple[int, str]:
    """Parse a decimal or `0x`-prefixed integer into `(u64_int, canonical_seed_tag)`."""
    if isinstance(raw, int) and not isinstance(raw, bool):
        val, tag = raw, str(raw)
    else:
        txt = str(raw).strip()
        if not txt:
            raise ValueError(f"Empty {label} value")
        cleaned = txt.replace("_", "")
        try:
            val = int(cleaned, 0)
        except ValueError as exc:
            raise ValueError(f"Invalid {label} {raw!r}; expected decimal or 0x-hex u64 integer") from exc
        tag = f"0x{val:x}" if cleaned.lower().startswith("0x") else str(val)
    if not (0 <= val < (1 << 64)):
        raise ValueError(f"{label} {raw!r} out of u64 range [0, 2^64)")
    return val, tag


@dataclass(frozen=True)
class PreflightSmokeSpec:
    """Optional `< 30s` compile preflight check against silent stage or receiver-group omissions."""

    expected_stages: tuple[str, ...] = ()
    forbid_any_omitted_stage: bool = False
    forbid_any_omitted_group: bool = False

    def __post_init__(self) -> None:
        stages = tuple(str(s).strip() for s in self.expected_stages if str(s).strip())
        object.__setattr__(self, "expected_stages", stages)
        object.__setattr__(self, "forbid_any_omitted_stage", bool(self.forbid_any_omitted_stage))
        object.__setattr__(self, "forbid_any_omitted_group", bool(self.forbid_any_omitted_group))

    @property
    def enabled(self) -> bool:
        return bool(self.expected_stages) or self.forbid_any_omitted_stage or self.forbid_any_omitted_group

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_stages": list(self.expected_stages),
            "forbid_any_omitted_stage": self.forbid_any_omitted_stage,
            "forbid_any_omitted_group": self.forbid_any_omitted_group,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreflightSmokeSpec:
        return cls(
            expected_stages=tuple(data.get("expected_stages") or ()),
            forbid_any_omitted_stage=bool(data.get("forbid_any_omitted_stage", False)),
            forbid_any_omitted_group=bool(data.get("forbid_any_omitted_group", False)),
        )
