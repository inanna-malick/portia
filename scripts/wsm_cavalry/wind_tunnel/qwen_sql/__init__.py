"""Qwen SQL Star-DAG profile (`qwen_sql`): specs, GPU-host pipeline runner, and remote Colab driver.

Depends only on `wind_tunnel.core` and `wsm_cavalry.fleet` (`0` `inkling_exo` imports).
"""
from __future__ import annotations

from .specs import (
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
)
from .host_runner import run_host_pipeline
from .remote_driver import execute_remote_wind_tunnel, resolve_rebind_source_capture

__all__ = [
    "CompileRungSpec",
    "DEFAULT_PROCEDURAL_CAL_THINKING_TOKENS",
    "EVAL_SUITES",
    "EvalSuiteRunSpec",
    "HTTP_DAEMON_PORTS",
    "HostPipelineSpec",
    "MIN_FREE_VRAM_MIB_FOR_4B",
    "MIN_FREE_VRAM_MIB_FOR_COMPILE",
    "MIN_FREE_VRAM_MIB_FOR_SMALL_WITH_4B",
    "POST_MODELS",
    "PROC_EVAL_ACTS",
    "VALID_CANARY_MODES",
    "VALID_CHANNELS",
    "VALID_DIALECTS",
    "execute_remote_wind_tunnel",
    "resolve_rebind_source_capture",
    "run_host_pipeline",
]
