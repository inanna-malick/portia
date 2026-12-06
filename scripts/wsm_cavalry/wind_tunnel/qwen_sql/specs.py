"""Qwen SQL Wind-Tunnel specifications (`POST_MODELS`, `EVAL_SUITES`, `CompileRungSpec`, `HostPipelineSpec`)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from ... import wind_tunnel as _pkg
from ..core.specs import DEFAULT_REMOTE_ROOT, PreflightSmokeSpec

HTTP_DAEMON_PORTS: dict[str, int] = {"08b_post": 18880, "2b_post": 18881, "4b_post": 18882}
POST_MODELS: dict[str, str] = {
    "08b_post": "Qwen/Qwen3.5-0.8B",
    "2b_post": "Qwen/Qwen3.5-2B",
    "4b_post": "Qwen/Qwen3.5-4B",
}

MIN_FREE_VRAM_MIB_FOR_4B: int = 32768
MIN_FREE_VRAM_MIB_FOR_COMPILE: int = 14336
MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B: int = 12288

EVAL_SUITES: dict[str, tuple[str, str | None]] = {
    "dev12_luna": ("eval_development_12n.json", "luna"),
    "controls15": ("eval_controls_15n.json", None),
    "transfer36": ("eval_transfer_colleague_36n.json", "luna"),
    "standard216": ("eval_standard_216n.json", "luna"),
}
VALID_CHANNELS: tuple[str, str] = ("colleague", "subagent")
PROC_EVAL_ACTS: tuple[str, ...] = ("development", "controls", "transfer", "standard", "early", "main", "xhard")
VALID_DIALECTS: tuple[str, str] = ("sqlite", "postgres")
VALID_CANARY_MODES: tuple[str, str, str] = ("none", "gate", "before-full")
DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS: int = 512


@dataclass(frozen=True)
class CompileRungSpec:
    """Staged `portia-cli compile` rung specification."""

    rung_tag: str
    enable_stages: tuple[str, ...] = ()
    disable_stages: tuple[str, ...] = ()
    compilation_mode: str = "wind-tunnel-rapid"
    fit_device: str = "cuda"
    emit_scorecard: bool = True
    fit_knobs_rel_path: str | None = None
    preflight_smoke: PreflightSmokeSpec | None = None

    def __post_init__(self) -> None:
        tag = str(self.rung_tag).strip()
        if not tag:
            raise ValueError("CompileRungSpec.rung_tag must be non-empty")
        object.__setattr__(self, "rung_tag", tag)
        object.__setattr__(self, "enable_stages", tuple(str(s).strip() for s in self.enable_stages if str(s).strip()))
        object.__setattr__(self, "disable_stages", tuple(str(s).strip() for s in self.disable_stages if str(s).strip()))
        if not str(self.compilation_mode).strip():
            raise ValueError("CompileRungSpec.compilation_mode must be non-empty")
        if self.preflight_smoke is not None and not isinstance(self.preflight_smoke, PreflightSmokeSpec):
            object.__setattr__(self, "preflight_smoke", PreflightSmokeSpec.from_dict(self.preflight_smoke))
        if self.preflight_smoke is not None and self.preflight_smoke.enabled and not self.emit_scorecard:
            raise ValueError("CompileRungSpec with active preflight_smoke requires emit_scorecard=True")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["enable_stages"] = list(self.enable_stages)
        out["disable_stages"] = list(self.disable_stages)
        out["preflight_smoke"] = self.preflight_smoke.to_dict() if self.preflight_smoke is not None else None
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompileRungSpec:
        raw_smoke = data.get("preflight_smoke")
        return cls(
            rung_tag=str(data["rung_tag"]),
            enable_stages=tuple(data.get("enable_stages") or ()),
            disable_stages=tuple(data.get("disable_stages") or ()),
            compilation_mode=str(data.get("compilation_mode", "wind-tunnel-rapid")),
            fit_device=str(data.get("fit_device", "cuda")),
            emit_scorecard=bool(data.get("emit_scorecard", True)),
            fit_knobs_rel_path=data.get("fit_knobs_rel_path"),
            preflight_smoke=PreflightSmokeSpec.from_dict(raw_smoke) if isinstance(raw_smoke, Mapping) else None,
        )


@dataclass(frozen=True)
class EvalSuiteRunSpec:
    """Static scenario-bank or procedural `u64`-seeded evaluation suite specification."""

    raw_spec: str
    kind: str
    bank_file: str | None = None
    prompt_surface: str | None = None
    act: str | None = None
    episodes: int | None = None
    seed: int | None = None
    seed_tag: str | None = None
    channel: str = "colleague"
    canary_mode: str = "none"
    canary_min_pass: int | None = None
    canary_max_forced_closes: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("static", "procedural"):
            raise ValueError(f"EvalSuiteRunSpec.kind must be 'static' or 'procedural', got {self.kind!r}")
        if self.channel not in _pkg.VALID_CHANNELS:
            raise ValueError(f"Invalid channel {self.channel!r}; expected one of {_pkg.VALID_CHANNELS}")
        if self.canary_mode not in _pkg.VALID_CANARY_MODES:
            raise ValueError(f"Invalid canary_mode {self.canary_mode!r}; expected {_pkg.VALID_CANARY_MODES}")
        if self.kind == "static":
            if not self.bank_file:
                raise ValueError("Static EvalSuiteRunSpec requires bank_file")
        else:
            if self.act not in _pkg.PROC_EVAL_ACTS:
                raise ValueError(f"Invalid procedural act {self.act!r}; expected one of {_pkg.PROC_EVAL_ACTS}")
            if self.episodes is not None and int(self.episodes) <= 0:
                raise ValueError(f"Procedural episodes must be >= 1, got {self.episodes!r}")
            if self.seed is None:
                raise ValueError("Procedural EvalSuiteRunSpec requires seed")
            val, computed_tag = _pkg.parse_u64_seed(self.seed, label="EvalSuiteRunSpec.seed")
            object.__setattr__(self, "seed", val)
            if not self.seed_tag:
                object.__setattr__(self, "seed_tag", computed_tag)

    @property
    def slug(self) -> str:
        if self.kind == "static":
            return self.raw_spec
        ep_seg = f"_{self.episodes}ep" if self.episodes is not None else ""
        ch_seg = f"_{self.channel}" if self.channel != "colleague" else ""
        return f"proc_{self.act}{ep_seg}{ch_seg}_s{self.seed_tag}"

    @property
    def canary_enabled(self) -> bool:
        return self.canary_mode in ("gate", "before-full")

    @classmethod
    def parse(
        cls,
        raw: str,
        *,
        channel: str = "colleague",
        canary_mode: str = "none",
        canary_min_pass: int | None = None,
        canary_max_forced_closes: int | None = None,
    ) -> EvalSuiteRunSpec:
        spec = str(raw).strip()
        if spec in _pkg.EVAL_SUITES:
            bank_file, prompt_surface = _pkg.EVAL_SUITES[spec]
            return cls(
                raw_spec=spec,
                kind="static",
                bank_file=bank_file,
                prompt_surface=prompt_surface,
                channel=channel,
                canary_mode=canary_mode,
                canary_min_pass=canary_min_pass,
                canary_max_forced_closes=canary_max_forced_closes,
            )
        if spec.startswith("proc:"):
            parts = spec.split(":")
            if len(parts) == 3:
                _, act_raw, seed_raw = parts
                episodes: int | None = None
            elif len(parts) == 4:
                _, act_raw, ep_raw, seed_raw = parts
                episodes = int(ep_raw.strip())
            else:
                raise ValueError(f"Invalid procedural suite {spec!r}; expected 'proc:<act>[:<episodes>]:<seed>'")
            seed_val, seed_tag = _pkg.parse_u64_seed(seed_raw, label=f"seed in {spec!r}")
            return cls(
                raw_spec=spec,
                kind="procedural",
                act=act_raw.strip().lower(),
                episodes=episodes,
                seed=seed_val,
                seed_tag=seed_tag,
                channel=channel,
                canary_mode=canary_mode,
                canary_min_pass=canary_min_pass,
                canary_max_forced_closes=canary_max_forced_closes,
            )
        raise ValueError(
            f"Unknown eval suite {spec!r}; expected one of {sorted(_pkg.EVAL_SUITES)} or 'proc:<act>[:<episodes>]:<seed>'"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvalSuiteRunSpec:
        return cls(
            raw_spec=str(data["raw_spec"]),
            kind=str(data["kind"]),
            bank_file=data.get("bank_file"),
            prompt_surface=data.get("prompt_surface"),
            act=data.get("act"),
            episodes=int(data["episodes"]) if data.get("episodes") is not None else None,
            seed=int(data["seed"]) if data.get("seed") is not None else None,
            seed_tag=data.get("seed_tag"),
            channel=str(data.get("channel", "colleague")),
            canary_mode=str(data.get("canary_mode", "none")),
            canary_min_pass=int(data["canary_min_pass"]) if data.get("canary_min_pass") is not None else None,
            canary_max_forced_closes=(
                int(data["canary_max_forced_closes"]) if data.get("canary_max_forced_closes") is not None else None
            ),
        )


@dataclass(frozen=True)
class HostPipelineSpec:
    """Complete GPU-host Qwen SQL Wind-Tunnel pipeline specification (`harvest -> compile -> eval -> xray`)."""

    scale_tag: str
    model_id: str
    workspace_root: str = DEFAULT_REMOTE_ROOT
    arm_prefix: str = "wt_stock"
    dialect: str = "sqlite"
    decode_preset: str = "wind-tunnel-rapid"
    worker_transport: str = "resident-http"
    worker_sharing: str = "auto"
    jobs: int | None = None
    keep_daemons: bool = True
    harvest_cal_bank: str | None = None
    harvest_cal_worlds: int | None = None
    harvest_cal_seed: int | None = None
    harvest_cal_seed_tag: str | None = None
    harvest_cal_channel: str = "colleague"
    calibration_thinking_tokens: int | None = None
    with_on_policy_rollout: bool = False
    rebind_source_rel_path: str | None = None
    crystal_tapes_rel_path: str | None = None
    harvest_only: bool = False
    include_stock_baseline: bool = False
    compile_rungs: tuple[CompileRungSpec, ...] = ()
    eval_suites: tuple[EvalSuiteRunSpec, ...] = ()
    with_xray: bool = False
    xray_top_k: int = 2
    force: bool = False
    model_path_override: str | None = None

    def __post_init__(self) -> None:
        if not str(self.scale_tag).strip() or not str(self.model_id).strip() or not str(self.workspace_root).strip():
            raise ValueError("HostPipelineSpec requires non-empty scale_tag, model_id, and workspace_root")
        if self.dialect not in _pkg.VALID_DIALECTS:
            raise ValueError(f"Unsupported dialect {self.dialect!r}; expected one of {_pkg.VALID_DIALECTS}")
        if self.worker_transport not in _pkg.VALID_WORKER_TRANSPORTS:
            raise ValueError(f"Unsupported worker_transport {self.worker_transport!r}")
        if self.harvest_cal_bank and self.harvest_cal_worlds is not None:
            raise ValueError("Specify at most one of harvest_cal_bank or harvest_cal_worlds")
        if self.harvest_cal_worlds is not None and int(self.harvest_cal_worlds) <= 0:
            raise ValueError("harvest_cal_worlds must be >= 1 when specified")
        if self.harvest_cal_seed is not None:
            val, stag = _pkg.parse_u64_seed(self.harvest_cal_seed, label="harvest_cal_seed")
            object.__setattr__(self, "harvest_cal_seed", val)
            if not self.harvest_cal_seed_tag:
                object.__setattr__(self, "harvest_cal_seed_tag", stag)
        if self.harvest_cal_channel not in _pkg.VALID_CHANNELS:
            raise ValueError(f"Invalid harvest_cal_channel {self.harvest_cal_channel!r}")
        if self.rebind_source_rel_path is not None:
            rel = str(self.rebind_source_rel_path).strip()
            if not rel or _pkg.Path(rel).is_absolute() or ".." in _pkg.Path(rel).parts:
                raise ValueError(f"Invalid rebind_source_rel_path {self.rebind_source_rel_path!r}")
            object.__setattr__(self, "rebind_source_rel_path", rel)
        if self.rebind_source_rel_path and (
            self.has_harvest or self.harvest_cal_seed is not None or self.with_on_policy_rollout
        ):
            raise ValueError("rebind_source_rel_path is mutually exclusive with harvest_cal_* options")
        if self.crystal_tapes_rel_path is not None:
            crel = str(self.crystal_tapes_rel_path).strip()
            if not crel or _pkg.Path(crel).is_absolute() or ".." in _pkg.Path(crel).parts:
                raise ValueError(f"Invalid crystal_tapes_rel_path {self.crystal_tapes_rel_path!r}")
            object.__setattr__(self, "crystal_tapes_rel_path", crel)
        if self.crystal_tapes_rel_path and (self.has_harvest or self.rebind_source_rel_path):
            raise ValueError("crystal_tapes_rel_path is mutually exclusive with harvest and rebind_source_rel_path")
        if self.compile_rungs and not self.has_capture_input:
            raise ValueError(
                "compile_rungs require harvest_cal_bank, harvest_cal_worlds, rebind_source_rel_path, or crystal_tapes_rel_path"
            )
        object.__setattr__(self, "include_stock_baseline", bool(self.include_stock_baseline))
        object.__setattr__(self, "compile_rungs", tuple(self.compile_rungs))
        object.__setattr__(self, "eval_suites", tuple(self.eval_suites))

    @property
    def has_harvest(self) -> bool:
        return bool(self.harvest_cal_bank) or self.harvest_cal_worlds is not None

    @property
    def has_capture_input(self) -> bool:
        return self.has_harvest or bool(self.rebind_source_rel_path) or bool(self.crystal_tapes_rel_path)

    def calibration_stem(self) -> str | None:
        if self.harvest_cal_bank:
            base = _pkg.Path(self.harvest_cal_bank).stem
            return base if self.dialect == "sqlite" else f"{base}_{self.dialect}"
        if self.harvest_cal_worlds is not None:
            stag = self.harvest_cal_seed_tag or str(self.harvest_cal_seed or 0)
            return f"proc_cal_{self.harvest_cal_worlds}w_{self.harvest_cal_channel}_s{stag}"
        return None

    def required_static_banks(self) -> tuple[str, ...]:
        banks: list[str] = [self.harvest_cal_bank] if self.harvest_cal_bank else []
        if not self.harvest_only:
            banks.extend(s.bank_file for s in self.eval_suites if s.kind == "static" and s.bank_file)
        return tuple(dict.fromkeys(banks))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["compile_rungs"] = [r.to_dict() for r in self.compile_rungs]
        out["eval_suites"] = [s.to_dict() for s in self.eval_suites]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HostPipelineSpec:
        cal_think = data.get("calibration_thinking_tokens")
        return cls(
            scale_tag=str(data["scale_tag"]),
            model_id=str(data["model_id"]),
            workspace_root=str(data.get("workspace_root", _pkg.DEFAULT_REMOTE_ROOT)),
            arm_prefix=str(data.get("arm_prefix", "wt_stock")),
            dialect=str(data.get("dialect", "sqlite")),
            decode_preset=str(data.get("decode_preset", "wind-tunnel-rapid")),
            worker_transport=str(data.get("worker_transport", "resident-http")),
            worker_sharing=str(data.get("worker_sharing", "auto")),
            jobs=int(data["jobs"]) if data.get("jobs") is not None else None,
            keep_daemons=bool(data.get("keep_daemons", True)),
            harvest_cal_bank=data.get("harvest_cal_bank"),
            harvest_cal_worlds=int(data["harvest_cal_worlds"]) if data.get("harvest_cal_worlds") is not None else None,
            harvest_cal_seed=data.get("harvest_cal_seed"),
            harvest_cal_seed_tag=data.get("harvest_cal_seed_tag"),
            harvest_cal_channel=str(data.get("harvest_cal_channel", "colleague")),
            calibration_thinking_tokens=int(cal_think) if cal_think is not None else None,
            with_on_policy_rollout=bool(data.get("with_on_policy_rollout", False)),
            rebind_source_rel_path=data.get("rebind_source_rel_path"),
            crystal_tapes_rel_path=data.get("crystal_tapes_rel_path"),
            harvest_only=bool(data.get("harvest_only", False)),
            include_stock_baseline=bool(data.get("include_stock_baseline", False)),
            compile_rungs=tuple(CompileRungSpec.from_dict(r) for r in (data.get("compile_rungs") or ())),
            eval_suites=tuple(EvalSuiteRunSpec.from_dict(s) for s in (data.get("eval_suites") or ())),
            with_xray=bool(data.get("with_xray", False)),
            xray_top_k=int(data.get("xray_top_k", 2)),
            force=bool(data.get("force", False)),
            model_path_override=data.get("model_path_override"),
        )

    def to_json(self, *, indent: int = 2) -> str:
        return _pkg.json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, raw_json: str) -> HostPipelineSpec:
        return cls.from_dict(_pkg.json.loads(raw_json))
