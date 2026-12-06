"""Generic Star-DAG core for GPU Wind-Tunnel supervision, preflight, archive packing, and bundle sync (`core`).

Independent of domain profiles (`qwen_sql` and `inkling_exo`).
"""
from __future__ import annotations

from .specs import (
    DEFAULT_REMOTE_ROOT,
    HTTP_DAEMON_HOST,
    VALID_WORKER_TRANSPORTS,
    PreflightSmokeSpec,
    parse_u64_seed,
    resolve_repo_root,
    resolve_scripts_dir,
)
from .daemon_supervisor import (
    INKLING_HTTP_BACKEND,
    QWEN_HTTP_BACKEND,
    WORKER_BACKENDS,
    DaemonSupervisionError,
    DaemonSupervisor,
    WorkerBackendSpec,
    _proc_matches_model_path,
    post_daemon_heartbeat,
    probe_daemon_health,
    query_free_vram_mib,
    verify_worker_proc_cmdline,
)
from .host_common import (
    COMPACT_ARCHIVE_DIRS,
    HostRunnerError,
    PreflightOmissionError,
    _run_host_argv,
    _sha256_file,
    _snapshot_download,
    pack_compact_results_archive,
    resolve_cached_hf_snapshot,
    verify_no_expected_omissions,
)
from .bundle_sync import (
    _extract_and_verify_compact_archive,
    _tar_directory,
    extract_and_verify_compact_archive,
    stage_portable_bundle_tarball,
    sync_bundle_and_banks_to_lease,
    sync_bundle_and_overlay_to_lease,
    teardown_colab_pool,
)

__all__ = [
    "COMPACT_ARCHIVE_DIRS",
    "DEFAULT_REMOTE_ROOT",
    "DaemonSupervisionError",
    "DaemonSupervisor",
    "HTTP_DAEMON_HOST",
    "HostRunnerError",
    "INKLING_HTTP_BACKEND",
    "PreflightOmissionError",
    "PreflightSmokeSpec",
    "QWEN_HTTP_BACKEND",
    "VALID_WORKER_TRANSPORTS",
    "WORKER_BACKENDS",
    "WorkerBackendSpec",
    "_extract_and_verify_compact_archive",
    "_proc_matches_model_path",
    "_run_host_argv",
    "_sha256_file",
    "_snapshot_download",
    "_tar_directory",
    "extract_and_verify_compact_archive",
    "pack_compact_results_archive",
    "parse_u64_seed",
    "post_daemon_heartbeat",
    "probe_daemon_health",
    "query_free_vram_mib",
    "resolve_cached_hf_snapshot",
    "resolve_repo_root",
    "resolve_scripts_dir",
    "stage_portable_bundle_tarball",
    "sync_bundle_and_banks_to_lease",
    "sync_bundle_and_overlay_to_lease",
    "teardown_colab_pool",
    "verify_no_expected_omissions",
    "verify_worker_proc_cmdline",
]
