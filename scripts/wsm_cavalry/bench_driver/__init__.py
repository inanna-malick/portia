"""Parallel WSM suite & shard dispatcher for single-account (`<= 2` L4 sessions) Colab cavalry (`scripts.wsm_cavalry.bench_driver`).

Declaratively schedules `(suite x model_host x arm)` benchmark jobs across `wsm-l4` + `wsm-l4-2`
using `concurrent.futures.ThreadPoolExecutor(max_workers=2)`:
- Enforces causal `stock -> candidate` ordering per `(suite, model)`: `stock` runs first and persists
  `verdicts/stock.json` inside the worker's `0700` sealed custody vault; candidate arms (`sham_c1`,
  `portia_row_a1_safetensors`, `portia_row_a2_tensor_vm`) then run with `--control-arm stock=verdicts/stock.json`.
- Downloads ONLY zero-text `CustodyAggregateReport` JSONs (`0` held-out item text ever downloaded),
  enforcing a strict recursive schema allowlist/denylist on arrival.
- Provides a fast Batched `Row A2` Worker Mode invoking `generate_raw_tokens_batch` (`batch_size = 32`)
  on the remote Colab GPU inside the `0700` custody arm directory, writing a `0600` cryptographic
  attestation receipt and passing `--row-a2-mux-generations` into `portia-lab wsm custody-eval`.
"""
from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import inspect
import json
from pathlib import Path
import re
import shlex
import sys
import threading
import time
from typing import Any

from ..fleet import (
    DEFAULT_REMOTE_CUSTODY_VAULT,
    DEFAULT_REMOTE_PORTIA_DIR,
    DEFAULT_SESSION_NAMES,
    MAX_CONCURRENT_COLAB_SESSIONS,
    ColabAccountSlot,
    ColabCavalryError,
    ColabCavalryPool,
    ColabWorkerLease,
    SingleAccountPolicyError,
    fan_out_binary_relay_to_workers,
    stage_binary_relay_from_builder,
)

from .jobs import (
    ALLOWED_AGGREGATE_REPORT_KEYS,
    ALLOWED_HASHED_VERDICT_KEYS,
    ALLOWED_PAIRED_COMPARISON_KEYS,
    ARM_TO_ROW_KIND,
    BenchmarkCampaignConfig,
    BenchmarkJobSpec,
    CustodyFirewallViolationError,
    FORBIDDEN_RAW_TEXT_KEYS,
    OPTIONAL_AGGREGATE_REPORT_KEYS,
    WSM_ARMS,
    WSM_MODEL_HOSTS,
    WSM_SUITES,
    _SAFE_SLUG_RE,
    _SHA256_HEX_RE,
    _default_row_a2_predictions_filename,
    _resolve_remote_checkpoint_dir,
    _resolve_remote_tensor_vm_dir,
    _validate_safe_slug,
    build_benchmark_jobs,
    build_custody_eval_argv,
    model_host_slug,
    normalize_arm_name,
    normalize_model_host,
    normalize_suite_name,
)
from .batch_generation import (
    BatchedRawTokenItem,
    _extract_batch_reply_items,
    _normalize_single_raw_reply,
    _stop_reason_to_finish,
    _tensor_vm_compile_flags_for_suite,
    build_remote_row_a2_batch_script,
    invoke_generate_raw_tokens_batch,
)
from .custody import (
    _scan_for_forbidden_keys,
    validate_downloaded_aggregate_report,
    validate_hashed_verdicts_payload,
)
from .dispatch import (
    ArmExecutionRecord,
    _execute_single_job_on_lease,
    _relay_hashed_stock_verdicts_over_ssh,
    dispatch_cavalry_campaign,
)
from .cli import _parse_csv_arg, build_arg_parser, main
