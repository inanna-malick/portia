"""Typed specifications for `inkling_exo` `2`-GPU Colab SSH tunnel runs (`gym`, `visit48-xray`, & Hippocratic preflight)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ... import wind_tunnel as _pkg
from ...fleet import MAX_CONCURRENT_COLAB_SESSIONS, SingleAccountPolicyError, normalize_gpu_tier
from ..core.specs import DEFAULT_REMOTE_ROOT

INKLING_MODELS: dict[str, str] = {
    "mini": "thinkingmachines/Inkling-2-Mini",
    "small": "thinkingmachines/Inkling-2-Small",
}
INKLING_SUITES: tuple[str, ...] = ("canary5", "dev30")
# `MmapLazyCompressedExperts` keeps `26.4B Inkling-2-Mini` compressed at `14.59 GiB` (`0.0` BF16 bit-drift),
# so it runs cleanly on `22.5 GiB` Colab `L4` as well as `40 GB` `A100` / `H100`!
INKLING_DEFAULT_GPU_TIERS: tuple[str, ...] = ("A100", "H100", "L4")
INKLING_DEFAULT_SESSION_NAMES: tuple[str, str] = ("portia-inkling-gpu0", "portia-inkling-gpu1")
DEFAULT_CONCURRENCY_PER_GPU: int = 4
RECOMMENDED_CONCURRENCY_RANGE: tuple[int, int] = (4, 5)


@dataclass(frozen=True)
class HippocraticPreflightSpec:
    """`10`-habitat Hippocratic preflight gate (`KL_H <= 1e-3` nats + `0/113` DeepSWE firewall)."""

    enabled: bool = True
    habitats_count: int = 10
    prompts_per_habitat: int = 2
    max_new_tokens: int = 16
    kl_budget_nats: float = 1e-3
    effort: float = 0.99
    seed: int = 42
    patch_safetensors: str | None = None
    is_delta: bool = False

    def __post_init__(self) -> None:
        if int(self.habitats_count) != 10:
            raise ValueError(
                f"HippocraticPreflightSpec.habitats_count must equal 10 (canonical 10-habitat suite), got {self.habitats_count!r}"
            )
        if int(self.prompts_per_habitat) < 1:
            raise ValueError("HippocraticPreflightSpec.prompts_per_habitat must be >= 1")
        if int(self.max_new_tokens) < 1:
            raise ValueError("HippocraticPreflightSpec.max_new_tokens must be >= 1")
        if float(self.kl_budget_nats) <= 0.0:
            raise ValueError("HippocraticPreflightSpec.kl_budget_nats must be > 0")
        if not (0.0 <= float(self.effort) < 1.0):
            raise ValueError(f"HippocraticPreflightSpec.effort must lie in [0.0, 1.0), got {self.effort!r}")
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "habitats_count", int(self.habitats_count))
        object.__setattr__(self, "prompts_per_habitat", int(self.prompts_per_habitat))
        object.__setattr__(self, "max_new_tokens", int(self.max_new_tokens))
        object.__setattr__(self, "kl_budget_nats", float(self.kl_budget_nats))
        object.__setattr__(self, "effort", float(self.effort))
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "is_delta", bool(self.is_delta))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HippocraticPreflightSpec:
        return cls(
            enabled=bool(data.get("enabled", True)),
            habitats_count=int(data.get("habitats_count", 10)),
            prompts_per_habitat=int(data.get("prompts_per_habitat", 2)),
            max_new_tokens=int(data.get("max_new_tokens", 16)),
            kl_budget_nats=float(data.get("kl_budget_nats", 1e-3)),
            effort=float(data.get("effort", 0.99)),
            seed=int(data.get("seed", 42)),
            patch_safetensors=data.get("patch_safetensors"),
            is_delta=bool(data.get("is_delta", False)),
        )


@dataclass(frozen=True)
class InklingTunnelRunSpec:
    """`2`-GPU `ColabTunnelPool` + `ContinuousStepBatcher` (`concurrency=4..5` per GPU) specification
    driving local containerized `portia-lab gym`, `visit48-xray`, and `10`-habitat Hippocratic preflight.
    """

    model_tag: str = "mini"
    model_id: str = INKLING_MODELS["mini"]
    suite: str = "canary5"
    manifest_json: str | None = None
    patch_eval_spec: str | None = None
    cartridge_path: str | None = None
    session_names: tuple[str, ...] = INKLING_DEFAULT_SESSION_NAMES
    gpu_tiers: tuple[str, ...] = INKLING_DEFAULT_GPU_TIERS
    base_local_port: int = 18880
    remote_port: int = 18880
    concurrency_per_gpu: int = DEFAULT_CONCURRENCY_PER_GPU
    warmup_batches: str = "1,2,4,5"
    effort: str = "xhigh"
    wire_profile: str = "legacy-json"
    max_turns: int = 40
    agent_timeout_secs: int | None = None
    exo_bins_dir: str | None = None
    docker_host: str | None = None
    tokenizer_json: str | None = None
    remote_workspace_root: str = DEFAULT_REMOTE_ROOT
    hippocratic_preflight: HippocraticPreflightSpec = field(default_factory=HippocraticPreflightSpec)
    with_visit48_xray: bool = False
    skeleton_safetensors: str | None = None
    resume: bool = False
    teardown_on_exit: bool = True

    def __post_init__(self) -> None:
        mtag = str(self.model_tag).strip()
        mid = str(self.model_id).strip()
        suite_s = str(self.suite).strip()
        if not mtag or not mid or not suite_s:
            raise ValueError("InklingTunnelRunSpec requires non-empty model_tag, model_id, and suite")
        if self.manifest_json and self.patch_eval_spec:
            raise ValueError("Specify at most one of manifest_json or patch_eval_spec")
        names = tuple(str(s).strip() for s in self.session_names if str(s).strip())
        if not 1 <= len(names) <= MAX_CONCURRENT_COLAB_SESSIONS:
            raise SingleAccountPolicyError(
                f"InklingTunnelRunSpec.session_names length ({len(names)}) must lie in 1..={MAX_CONCURRENT_COLAB_SESSIONS}"
            )
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate session names in InklingTunnelRunSpec: {names!r}")
        if not self.gpu_tiers:
            raise ValueError("InklingTunnelRunSpec.gpu_tiers must be non-empty")
        tiers = tuple(normalize_gpu_tier(t) for t in self.gpu_tiers)
        conc = int(self.concurrency_per_gpu)
        if conc < 1:
            raise ValueError(f"concurrency_per_gpu must be >= 1, got {conc}")
        if int(self.max_turns) < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        if not (1 <= int(self.base_local_port) <= 65535 and 1 <= int(self.remote_port) <= 65535):
            raise ValueError("base_local_port and remote_port must lie in 1..=65535")
        if not isinstance(self.hippocratic_preflight, HippocraticPreflightSpec):
            object.__setattr__(
                self, "hippocratic_preflight", HippocraticPreflightSpec.from_dict(self.hippocratic_preflight)
            )
        object.__setattr__(self, "model_tag", mtag)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "suite", suite_s)
        object.__setattr__(self, "session_names", names)
        object.__setattr__(self, "gpu_tiers", tiers)
        object.__setattr__(self, "base_local_port", int(self.base_local_port))
        object.__setattr__(self, "remote_port", int(self.remote_port))
        object.__setattr__(self, "concurrency_per_gpu", conc)
        object.__setattr__(self, "max_turns", int(self.max_turns))
        object.__setattr__(self, "with_visit48_xray", bool(self.with_visit48_xray))
        object.__setattr__(self, "resume", bool(self.resume))
        object.__setattr__(self, "teardown_on_exit", bool(self.teardown_on_exit))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["session_names"] = list(self.session_names)
        out["gpu_tiers"] = list(self.gpu_tiers)
        out["hippocratic_preflight"] = self.hippocratic_preflight.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InklingTunnelRunSpec:
        raw_hip = data.get("hippocratic_preflight")
        mtag = str(data.get("model_tag", "mini"))
        return cls(
            model_tag=mtag,
            model_id=str(data.get("model_id") or INKLING_MODELS.get(mtag, INKLING_MODELS["mini"])),
            suite=str(data.get("suite", "canary5")),
            manifest_json=data.get("manifest_json"),
            patch_eval_spec=data.get("patch_eval_spec"),
            cartridge_path=data.get("cartridge_path"),
            session_names=tuple(data.get("session_names") or INKLING_DEFAULT_SESSION_NAMES),
            gpu_tiers=tuple(data.get("gpu_tiers") or INKLING_DEFAULT_GPU_TIERS),
            base_local_port=int(data.get("base_local_port", 18880)),
            remote_port=int(data.get("remote_port", 18880)),
            concurrency_per_gpu=int(data.get("concurrency_per_gpu", DEFAULT_CONCURRENCY_PER_GPU)),
            warmup_batches=str(data.get("warmup_batches", "1,2,4,5")),
            effort=str(data.get("effort", "xhigh")),
            wire_profile=str(data.get("wire_profile", "legacy-json")),
            max_turns=int(data.get("max_turns", 40)),
            agent_timeout_secs=(
                int(data["agent_timeout_secs"]) if data.get("agent_timeout_secs") is not None else None
            ),
            exo_bins_dir=data.get("exo_bins_dir"),
            docker_host=data.get("docker_host"),
            tokenizer_json=data.get("tokenizer_json"),
            remote_workspace_root=str(data.get("remote_workspace_root", DEFAULT_REMOTE_ROOT)),
            hippocratic_preflight=(
                HippocraticPreflightSpec.from_dict(raw_hip)
                if isinstance(raw_hip, Mapping)
                else HippocraticPreflightSpec()
            ),
            with_visit48_xray=bool(data.get("with_visit48_xray", False)),
            skeleton_safetensors=data.get("skeleton_safetensors"),
            resume=bool(data.get("resume", False)),
            teardown_on_exit=bool(data.get("teardown_on_exit", True)),
        )

    def to_json(self, *, indent: int = 2) -> str:
        return _pkg.json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, raw_json: str) -> InklingTunnelRunSpec:
        return cls.from_dict(_pkg.json.loads(raw_json))
