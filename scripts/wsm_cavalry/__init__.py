"""Phase 2 Single-Account (`<= 2` L4 Sessions) Colab Cavalry Orchestrator (`scripts.wsm_cavalry`).

Uses PEP 562 lazy submodule attribute resolution so `python3 -m scripts.wsm_cavalry.bench_driver`
executes cleanly with zero `runpy` pre-import `RuntimeWarning`s while preserving top-level exports.
"""
from __future__ import annotations

import importlib
from typing import Any

_FLEET_EXPORTS: frozenset[str] = frozenset(
    {
        "DEFAULT_REMOTE_CUSTODY_VAULT",
        "DEFAULT_REMOTE_PORTIA_DIR",
        "DEFAULT_REMOTE_RELAY_DIR",
        "DEFAULT_SESSION_NAMES",
        "MAX_CONCURRENT_COLAB_SESSIONS",
        "NIXOS_CA_BUNDLE",
        "SSH_STREAM_THRESHOLD_BYTES",
        "SUPPORTED_AUTH_MODES",
        "SUPPORTED_COLAB_GPU_TIERS",
        "BinaryRelayArtifact",
        "ColabAccountSlot",
        "ColabCavalryError",
        "ColabCavalryPool",
        "ColabCommandError",
        "ColabProvisionError",
        "ColabWorkerLease",
        "CommandResult",
        "SingleAccountPolicyError",
        "build_colab_subprocess_env",
        "default_session_names",
        "fan_out_binary_relay_to_workers",
        "hydrate_worker_from_binary_relay",
        "normalize_auth_mode",
        "normalize_gpu_tier",
        "resolve_colab_binary",
        "stage_binary_relay_from_builder",
        "verify_local_binary_relay_tarball",
    }
)

_BENCH_DRIVER_EXPORTS: frozenset[str] = frozenset(
    {
        "ALLOWED_AGGREGATE_REPORT_KEYS",
        "FORBIDDEN_RAW_TEXT_KEYS",
        "WSM_ARMS",
        "WSM_MODEL_HOSTS",
        "WSM_SUITES",
        "ArmExecutionRecord",
        "BatchedRawTokenItem",
        "BenchmarkCampaignConfig",
        "BenchmarkJobSpec",
        "CustodyFirewallViolationError",
        "build_benchmark_jobs",
        "build_custody_eval_argv",
        "build_remote_row_a2_batch_script",
        "dispatch_cavalry_campaign",
        "invoke_generate_raw_tokens_batch",
        "model_host_slug",
        "validate_downloaded_aggregate_report",
    }
)

_WIND_TUNNEL_EXPORTS: frozenset[str] = frozenset(
    {
        "COMPACT_ARCHIVE_DIRS",
        "CompileRungSpec",
        "DaemonSupervisionError",
        "DaemonSupervisor",
        "EvalSuiteRunSpec",
        "HTTP_DAEMON_PORTS",
        "HostPipelineSpec",
        "HostRunnerError",
        "MIN_FREE_VRAM_MIB_FOR_4B",
        "MIN_FREE_VRAM_MIB_FOR_COMPILE",
        "POST_MODELS",
        "PreflightOmissionError",
        "PreflightSmokeSpec",
        "execute_remote_wind_tunnel",
        "pack_compact_results_archive",
        "probe_daemon_health",
        "query_free_vram_mib",
        "resolve_cached_hf_snapshot",
        "resolve_rebind_source_capture",
        "run_host_pipeline",
        "stage_portable_bundle_tarball",
        "sync_bundle_and_banks_to_lease",
        "teardown_colab_pool",
        "verify_no_expected_omissions",
        "verify_worker_proc_cmdline",
    }
)

__all__ = sorted(_FLEET_EXPORTS | _BENCH_DRIVER_EXPORTS | _WIND_TUNNEL_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _FLEET_EXPORTS:
        mod = importlib.import_module(".fleet", __name__)
        return getattr(mod, name)
    if name in _BENCH_DRIVER_EXPORTS:
        mod = importlib.import_module(".bench_driver", __name__)
        return getattr(mod, name)
    if name in _WIND_TUNNEL_EXPORTS:
        mod = importlib.import_module(".wind_tunnel", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
