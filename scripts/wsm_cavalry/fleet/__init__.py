"""Single-account, multi-session (`<= 2`) Google Colab GPU fleet manager and binary relay (`scripts.wsm_cavalry.fleet`).

Wraps `~/.local/bin/colab` with:
- Automatic NixOS `SSL_CERT_FILE=/etc/ssl/certs/ca-bundle.crt` injection when `/etc/ssl/certs/ca-bundle.crt` exists,
- Strict OpSec / ToS single-account enforcement (`MAX_CONCURRENT_COLAB_SESSIONS = 2`, e.g. `wsm-l4` + `wsm-l4-2` on
  the single ambient ADC identity; multi-account credential multiplexing from one IP is rejected fail-closed),
- Per-session `--config <session>.sessions.json` isolation so concurrent CLI invocations never clobber local state,
- Validated GPU tier selection (`T4`, `L4`, `G4`, `H100`, `A100`) and ordered quota fallback (e.g. `["A100", "L4"]`),
- Context-manager and `atexit` fail-safe teardown (`keep_warm=False` stops sessions on exit/exception; `keep_warm=True` preserves warm nodes),
- Byte-exact `colab ssh -- tar -xzf -` binary streaming for `> 10 MB` payloads (bypassing Jupyter `/api/contents/` HTTP `500` on `96 MB` `portia-lab` binaries) for `< 25s` Node-0 (`wsm-l4`) -> Node-1 (`wsm-l4-2`) fan-out.
"""
from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from typing import Any

from .commands import (
    AF_UNIX_SUN_PATH_LIMIT,
    NIXOS_CA_BUNDLE,
    SUPPORTED_COLAB_GPU_TIERS,
    SUPPORTED_AUTH_MODES,
    MAX_CONCURRENT_COLAB_SESSIONS,
    DEFAULT_SESSION_NAMES,
    SSH_STREAM_THRESHOLD_BYTES,
    DEFAULT_REMOTE_PORTIA_DIR,
    DEFAULT_REMOTE_RELAY_DIR,
    DEFAULT_REMOTE_CUSTODY_VAULT,
    ColabCavalryError,
    SingleAccountPolicyError,
    ColabCommandError,
    ColabProvisionError,
    CommandResult,
    CommandRunner,
    build_rsync_ssh_transport,
    build_ssh_mux_options,
    build_ssh_proxy_command,
    close_ssh_control_master,
    default_session_names,
    _default_subprocess_runner,
    _invoke_runner,
    ensure_control_socket_path,
    resolve_colab_binary,
    normalize_gpu_tier,
    normalize_auth_mode,
    build_colab_subprocess_env,
    _sha256_file,
    _CONFIG_LOCKS_GUARD,
    _CONFIG_FILE_LOCKS,
    _get_config_lock,
)

from .lease import (
    ColabAccountSlot,
    ColabWorkerLease,
)

from .relay import (
    BinaryRelayArtifact,
    stage_binary_relay_from_builder,
    verify_local_binary_relay_tarball,
    hydrate_worker_from_binary_relay,
    fan_out_binary_relay_to_workers,
)

from .pool import ColabCavalryPool
from .pueue_lane import (
    DEFAULT_IDLE_FUSE_S,
    DEFAULT_POLL_INTERVAL_S,
    DEFAULT_STALL_WARN_S,
    DEFAULT_SYNC_INTERVAL_S,
    DEFAULT_WARN_AFTER_S,
    bootstrap_pueue,
    classify_pueue_task,
    run_gpu_stage,
    sync_outbox,
    wait_stage,
)
from .tunnel import (
    DEFAULT_COLAB_ASSIGN_ENV,
    DEFAULT_TUNNEL_BASE_LOCAL_PORT,
    DEFAULT_TUNNEL_GPU_TIERS,
    DEFAULT_TUNNEL_REMOTE_PORT,
    ColabTunnelError,
    ColabTunnelPool,
    TunnelledWorkerEndpoint,
    build_remote_daemon_argv,
    build_ssh_tunnel_argv,
    is_transient_assign_error,
    parse_active_assignments_count,
    post_tunnel_heartbeat,
    probe_local_tunnel_health,
    tunnel_session_names,
)

__all__ = [
    "AF_UNIX_SUN_PATH_LIMIT", "BinaryRelayArtifact", "ColabAccountSlot", "ColabCavalryError", "ColabCavalryPool",
    "ColabCommandError", "ColabProvisionError", "ColabTunnelError", "ColabTunnelPool",
    "ColabWorkerLease", "CommandResult", "CommandRunner", "DEFAULT_COLAB_ASSIGN_ENV",
    "DEFAULT_IDLE_FUSE_S", "DEFAULT_POLL_INTERVAL_S", "DEFAULT_REMOTE_CUSTODY_VAULT",
    "DEFAULT_REMOTE_PORTIA_DIR", "DEFAULT_REMOTE_RELAY_DIR", "DEFAULT_SESSION_NAMES",
    "DEFAULT_STALL_WARN_S", "DEFAULT_SYNC_INTERVAL_S", "DEFAULT_TUNNEL_BASE_LOCAL_PORT",
    "DEFAULT_TUNNEL_GPU_TIERS", "DEFAULT_TUNNEL_REMOTE_PORT", "DEFAULT_WARN_AFTER_S",
    "MAX_CONCURRENT_COLAB_SESSIONS", "NIXOS_CA_BUNDLE", "SSH_STREAM_THRESHOLD_BYTES",
    "SUPPORTED_AUTH_MODES", "SUPPORTED_COLAB_GPU_TIERS", "SingleAccountPolicyError",
    "TunnelledWorkerEndpoint", "bootstrap_pueue", "build_colab_subprocess_env",
    "build_remote_daemon_argv", "build_rsync_ssh_transport", "build_ssh_mux_options",
    "build_ssh_proxy_command", "build_ssh_tunnel_argv", "classify_pueue_task",
    "close_ssh_control_master", "default_session_names", "ensure_control_socket_path",
    "fan_out_binary_relay_to_workers", "hydrate_worker_from_binary_relay",
    "is_transient_assign_error", "normalize_auth_mode", "normalize_gpu_tier",
    "parse_active_assignments_count", "post_tunnel_heartbeat", "probe_local_tunnel_health",
    "resolve_colab_binary", "run_gpu_stage", "stage_binary_relay_from_builder", "sync_outbox",
    "tunnel_session_names", "verify_local_binary_relay_tarball", "wait_stage",
]
