"""Two-layer GPU Wind-Tunnel orchestrator (`scripts.wsm_cavalry.wind_tunnel`).

Separates host-side execution (`daemon_supervisor` + `host_runner`, zero `colab` imports,
`shell=False` everywhere, `/proc/<pid>/cmdline` verification, `< 30s` preflight omission checks,
and compact archive packing) from remote Colab session transport (`remote_driver` over
`wsm_cavalry.fleet` leases with `0.00/hr` `--teardown-on-exit` guarantees).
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


from .specs import (
    DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS,
    DEFAULT_REMOTE_ROOT,
    EVAL_SUITES,
    HTTP_DAEMON_HOST,
    HTTP_DAEMON_PORTS,
    MIN_FREE_VRAM_MIB_FOR_4B,
    MIN_FREE_VRAM_MIB_FOR_COMPILE,
    MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B,
    POST_MODELS,
    PROC_EVAL_ACTS,
    VALID_CANARY_MODES,
    VALID_CHANNELS,
    VALID_DIALECTS,
    VALID_WORKER_TRANSPORTS,
    CompileRungSpec,
    EvalSuiteRunSpec,
    HostPipelineSpec,
    PreflightSmokeSpec,
    parse_u64_seed,
    resolve_repo_root,
    resolve_scripts_dir,
)

from .daemon_supervisor import (
    DaemonSupervisionError,
    DaemonSupervisor,
    probe_daemon_health,
    query_free_vram_mib,
    verify_worker_proc_cmdline,
)

from .host_runner import (
    COMPACT_ARCHIVE_DIRS,
    HostRunnerError,
    PreflightOmissionError,
    _run_host_argv,
    _sha256_file,
    _snapshot_download,
    pack_compact_results_archive,
    resolve_cached_hf_snapshot,
    run_host_pipeline,
    verify_no_expected_omissions,
)

from .remote_driver import (
    _extract_and_verify_compact_archive,
    execute_remote_wind_tunnel,
    resolve_rebind_source_capture,
    stage_portable_bundle_tarball,
    sync_bundle_and_banks_to_lease,
    teardown_colab_pool,
)

from .cli import build_arg_parser, main

__all__ = [
    "COMPACT_ARCHIVE_DIRS",
    "CompileRungSpec",
    "DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS",
    "DEFAULT_REMOTE_ROOT",
    "DaemonSupervisionError",
    "DaemonSupervisor",
    "EVAL_SUITES",
    "EvalSuiteRunSpec",
    "HTTP_DAEMON_HOST",
    "HTTP_DAEMON_PORTS",
    "HostPipelineSpec",
    "HostRunnerError",
    "MIN_FREE_VRAM_MIB_FOR_4B",
    "MIN_FREE_VRAM_MIB_FOR_COMPILE",
    "MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B",
    "POST_MODELS",
    "PROC_EVAL_ACTS",
    "PreflightOmissionError",
    "PreflightSmokeSpec",
    "VALID_CANARY_MODES",
    "VALID_CHANNELS",
    "VALID_DIALECTS",
    "VALID_WORKER_TRANSPORTS",
    "build_arg_parser",
    "execute_remote_wind_tunnel",
    "index_eval_report_into_db",
    "main",
    "pack_compact_results_archive",
    "parse_u64_seed",
    "probe_daemon_health",
    "query_free_vram_mib",
    "resolve_cached_hf_snapshot",
    "resolve_rebind_source_capture",
    "resolve_repo_root",
    "resolve_scripts_dir",
    "run_host_pipeline",
    "stage_portable_bundle_tarball",
    "sync_bundle_and_banks_to_lease",
    "teardown_colab_pool",
    "verify_no_expected_omissions",
    "verify_worker_proc_cmdline",
]
