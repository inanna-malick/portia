"""Inkling Exo Star-DAG profile (`inkling_exo`): `2`-GPU `ColabTunnelPool` specs, Hippocratic preflight, & `gym` runner.

Depends only on `wind_tunnel.core` and `wsm_cavalry.fleet` (`0` `qwen_sql` imports).
"""
from __future__ import annotations

from .specs import (
    DEFAULT_CONCURRENCY_PER_GPU,
    INKLING_DEFAULT_GPU_TIERS,
    INKLING_DEFAULT_SESSION_NAMES,
    INKLING_MODELS,
    INKLING_SUITES,
    RECOMMENDED_CONCURRENCY_RANGE,
    HippocraticPreflightSpec,
    InklingTunnelRunSpec,
)
from .runner import (
    build_local_gym_argv,
    build_visit48_xray_argv,
    execute_inkling_tunnel_run,
    run_remote_hippocratic_preflight,
)

__all__ = [
    "DEFAULT_CONCURRENCY_PER_GPU",
    "HippocraticPreflightSpec",
    "INKLING_DEFAULT_GPU_TIERS",
    "INKLING_DEFAULT_SESSION_NAMES",
    "INKLING_MODELS",
    "INKLING_SUITES",
    "InklingTunnelRunSpec",
    "RECOMMENDED_CONCURRENCY_RANGE",
    "build_local_gym_argv",
    "build_visit48_xray_argv",
    "execute_inkling_tunnel_run",
    "run_remote_hippocratic_preflight",
]
