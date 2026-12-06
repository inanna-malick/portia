"""Layer 2 `inkling_exo` runner driving local containerized `portia-lab gym`, `visit48-xray`, & Hippocratic preflight."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...fleet import ColabTunnelPool, ColabWorkerLease, TunnelledWorkerEndpoint
from .specs import InklingTunnelRunSpec


def run_remote_hippocratic_preflight(
    lease: ColabWorkerLease,
    spec: InklingTunnelRunSpec,
    *,
    local_out_dir: Path,
) -> dict[str, Any]:
    """@scaffold (Brick 3): Run `python3 -m inkling_lab hippocratic` (`10` habitats, `0/113` DeepSWE firewall)."""
    raise NotImplementedError("@scaffold: implement run_remote_hippocratic_preflight in Brick 3")


def build_local_gym_argv(
    spec: InklingTunnelRunSpec,
    *,
    endpoint: TunnelledWorkerEndpoint,
    portia_lab_bin: Path,
    shard_out_dir: Path,
    manifest_override: Path | None = None,
) -> list[str]:
    """@scaffold (Brick 3): Construct `shell=False` `portia-lab gym --worker-url ... --jobs <4..5>` argv."""
    raise NotImplementedError("@scaffold: implement build_local_gym_argv in Brick 3")


def build_visit48_xray_argv(
    spec: InklingTunnelRunSpec,
    *,
    sidecar_or_bundle: Path,
    out_dir: Path,
    scripts_dir: Path | None = None,
) -> list[str]:
    """@scaffold (Brick 3): Construct `portia_mech_interp_workbench.py visit48-xray` argv."""
    raise NotImplementedError("@scaffold: implement build_visit48_xray_argv in Brick 3")


def execute_inkling_tunnel_run(
    spec: InklingTunnelRunSpec,
    *,
    local_out_dir: Path | str,
    state_dir: Path | str | None = None,
    wheelhouse_bundle: Path | str | None = None,
    scripts_only: bool = True,
    portable_bins_dir: Path | str | None = None,
    portia_lab_bin: Path | str | None = None,
    pool: ColabTunnelPool | None = None,
) -> dict[str, Any]:
    """@scaffold (Brick 3): Provision `ColabTunnelPool` (`gpu0 -> gpu1`), run `10`-habitat Hippocratic preflight,
    drive local containerized `portia-lab gym` (`concurrency=4..5` per GPU) + optional `visit48-xray`, & enforce `0.00/hr` teardown.
    """
    raise NotImplementedError("@scaffold: implement execute_inkling_tunnel_run in Brick 3")
