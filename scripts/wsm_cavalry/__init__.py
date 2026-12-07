"""Unified Colab Cavalry Orchestrator (`scripts.wsm_cavalry`) across Qwen SQL, WSM, and Inkling Exo.

Uses PEP 562 lazy submodule attribute resolution so `python3 -m scripts.wsm_cavalry.bench_driver`
and `python3 -m wsm_cavalry.wind_tunnel` execute cleanly with zero `runpy` pre-import `RuntimeWarning`s.
"""
from __future__ import annotations

import importlib
from typing import Any

_FLEET_EXPORTS: frozenset[str] = frozenset(
    {
        "AF_UNIX_SUN_PATH_LIMIT",
        "DEFAULT_COLAB_ASSIGN_ENV",
        "DEFAULT_IDLE_FUSE_S",
        "DEFAULT_POLL_INTERVAL_S",
        "DEFAULT_REMOTE_CUSTODY_VAULT",
        "DEFAULT_REMOTE_PORTIA_DIR",
        "DEFAULT_REMOTE_RELAY_DIR",
        "DEFAULT_SESSION_NAMES",
        "DEFAULT_STALL_WARN_S",
        "DEFAULT_SYNC_INTERVAL_S",
        "DEFAULT_TUNNEL_BASE_LOCAL_PORT",
        "DEFAULT_TUNNEL_GPU_TIERS",
        "DEFAULT_TUNNEL_REMOTE_PORT",
        "DEFAULT_WARN_AFTER_S",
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
        "ColabTunnelError",
        "ColabTunnelPool",
        "ColabWorkerLease",
        "CommandResult",
        "SingleAccountPolicyError",
        "TunnelledWorkerEndpoint",
        "bootstrap_pueue",
        "build_colab_subprocess_env",
        "build_rsync_ssh_transport",
        "build_ssh_mux_options",
        "build_ssh_proxy_command",
        "build_ssh_tunnel_argv",
        "classify_pueue_task",
        "close_ssh_control_master",
        "default_session_names",
        "ensure_control_socket_path",
        "fan_out_binary_relay_to_workers",
        "hydrate_worker_from_binary_relay",
        "normalize_auth_mode",
        "normalize_gpu_tier",
        "parse_active_assignments_count",
        "resolve_colab_binary",
        "run_gpu_stage",
        "stage_binary_relay_from_builder",
        "sync_outbox",
        "tunnel_session_names",
        "verify_local_binary_relay_tarball",
        "wait_stage",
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
        "HippocraticPreflightSpec",
        "HostPipelineSpec",
        "HostRunnerError",
        "INKLING_DEFAULT_GPU_TIERS",
        "INKLING_DEFAULT_SESSION_NAMES",
        "INKLING_HTTP_BACKEND",
        "INKLING_MODELS",
        "INKLING_SUITES",
        "InklingTunnelRunSpec",
        "MIN_FREE_VRAM_MIB_FOR_4B",
        "MIN_FREE_VRAM_MIB_FOR_COMPILE",
        "POST_MODELS",
        "PreflightOmissionError",
        "PreflightSmokeSpec",
        "QWEN_HTTP_BACKEND",
        "WORKER_BACKENDS",
        "WorkerBackendSpec",
        "execute_inkling_tunnel_run",
        "execute_remote_wind_tunnel",
        "pack_compact_results_archive",
        "post_daemon_heartbeat",
        "probe_daemon_health",
        "query_free_vram_mib",
        "resolve_cached_hf_snapshot",
        "resolve_rebind_source_capture",
        "run_host_pipeline",
        "stage_portable_bundle_tarball",
        "sync_bundle_and_banks_to_lease",
        "sync_bundle_and_overlay_to_lease",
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
