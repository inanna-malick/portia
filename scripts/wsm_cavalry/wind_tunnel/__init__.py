"""Star-DAG GPU Wind-Tunnel orchestrator (`scripts.wsm_cavalry.wind_tunnel`: `core ⊥ qwen_sql ⊥ inkling_exo`).

Separates generic GPU-host / bundle-sync machinery (`core`) from domain profiles (`qwen_sql` and `inkling_exo`)
while preserving 100% backward-compatible top-level exports and CLI entrypoints.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request


def index_eval_report_into_db(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazily resolve `mech_interp.frontier_db.index_eval_report_into_db` when indexing reports locally."""
    scripts_dir = str(resolve_scripts_dir())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from mech_interp.frontier_db import index_eval_report_into_db as _impl

    return _impl(*args, **kwargs)


from .core import (
    COMPACT_ARCHIVE_DIRS,
    DEFAULT_REMOTE_ROOT,
    HTTP_DAEMON_HOST,
    INKLING_HTTP_BACKEND,
    QWEN_HTTP_BACKEND,
    VALID_WORKER_TRANSPORTS,
    WORKER_BACKENDS,
    DaemonSupervisionError,
    DaemonSupervisor,
    HostRunnerError,
    PreflightOmissionError,
    PreflightSmokeSpec,
    WorkerBackendSpec,
    _extract_and_verify_compact_archive,
    _proc_matches_model_path,
    _run_host_argv,
    _sha256_file,
    _snapshot_download,
    extract_and_verify_compact_archive,
    pack_compact_results_archive,
    parse_u64_seed,
    post_daemon_heartbeat,
    probe_daemon_health,
    query_free_vram_mib,
    resolve_cached_hf_snapshot,
    resolve_repo_root,
    resolve_scripts_dir,
    stage_portable_bundle_tarball,
    sync_bundle_and_banks_to_lease,
    sync_bundle_and_overlay_to_lease,
    teardown_colab_pool,
    verify_no_expected_omissions,
    verify_worker_proc_cmdline,
)
from .qwen_sql import (
    DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS,
    EVAL_SUITES,
    HTTP_DAEMON_PORTS,
    MIN_FREE_VRAM_MIB_FOR_4B,
    MIN_FREE_VRAM_MIB_FOR_COMPILE,
    MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B,
    POST_MODELS,
    PROC_EVAL_ACTS,
    VALID_CANARY_MODES,
    VALID_CHANNELS,
    VALID_DIALECTS,
    CompileRungSpec,
    EvalSuiteRunSpec,
    HostPipelineSpec,
    execute_remote_wind_tunnel,
    resolve_rebind_source_capture,
    run_host_pipeline,
)
from .inkling_exo import (
    DEFAULT_CONCURRENCY_PER_GPU,
    INKLING_DEFAULT_GPU_TIERS,
    INKLING_DEFAULT_SESSION_NAMES,
    INKLING_MODELS,
    INKLING_SUITES,
    RECOMMENDED_CONCURRENCY_RANGE,
    HippocraticPreflightSpec,
    InklingTunnelRunSpec,
    build_local_gym_argv,
    build_visit48_xray_argv,
    execute_inkling_tunnel_run,
    run_remote_hippocratic_preflight,
)
from .cli import build_arg_parser, main

__all__ = [
    "COMPACT_ARCHIVE_DIRS",
    "CompileRungSpec",
    "DEFAULT_CONCURRENCY_PER_GPU",
    "DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS",
    "DEFAULT_REMOTE_ROOT",
    "DaemonSupervisionError",
    "DaemonSupervisor",
    "EVAL_SUITES",
    "EvalSuiteRunSpec",
    "HTTP_DAEMON_HOST",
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
    "MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B",
    "POST_MODELS",
    "PROC_EVAL_ACTS",
    "PreflightOmissionError",
    "PreflightSmokeSpec",
    "QWEN_HTTP_BACKEND",
    "RECOMMENDED_CONCURRENCY_RANGE",
    "VALID_CANARY_MODES",
    "VALID_CHANNELS",
    "VALID_DIALECTS",
    "VALID_WORKER_TRANSPORTS",
    "WORKER_BACKENDS",
    "WorkerBackendSpec",
    "build_arg_parser",
    "build_local_gym_argv",
    "build_visit48_xray_argv",
    "execute_inkling_tunnel_run",
    "execute_remote_wind_tunnel",
    "extract_and_verify_compact_archive",
    "index_eval_report_into_db",
    "main",
    "pack_compact_results_archive",
    "parse_u64_seed",
    "post_daemon_heartbeat",
    "probe_daemon_health",
    "query_free_vram_mib",
    "resolve_cached_hf_snapshot",
    "resolve_rebind_source_capture",
    "resolve_repo_root",
    "resolve_scripts_dir",
    "run_host_pipeline",
    "run_remote_hippocratic_preflight",
    "stage_portable_bundle_tarball",
    "sync_bundle_and_banks_to_lease",
    "sync_bundle_and_overlay_to_lease",
    "teardown_colab_pool",
    "verify_no_expected_omissions",
    "verify_worker_proc_cmdline",
]
