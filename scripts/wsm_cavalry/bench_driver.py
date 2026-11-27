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

from .fleet import (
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

WSM_SUITES: tuple[str, ...] = (
    "topic_fence_math",
    "topic_fence_ml",
    "gsm_test",
    "gsm_hard",
    "bbh27",
    "bbh_compose",
    "if_eval_odd299",
    "if_eval_all541",
)

WSM_MODEL_HOSTS: tuple[str, ...] = (
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-1.7B",
    "tiiuae/Falcon3-3B-Base",
    "microsoft/Phi-4-mini-instruct",
)

WSM_ARMS: tuple[str, ...] = (
    "stock",
    "sham_c1",
    "portia_row_a1_safetensors",
    "portia_row_a2_tensor_vm",
)

ARM_TO_ROW_KIND: dict[str, str] = {
    "stock": "row_a1_static_checkpoint",
    "sham_c1": "row_a1_static_checkpoint",
    "portia_row_a1_safetensors": "row_a1_static_checkpoint",
    "portia_row_a2_tensor_vm": "row_a2_branchless_runtime_mux",
}

ALLOWED_AGGREGATE_REPORT_KEYS: frozenset[str] = frozenset(
    {
        "suite",
        "row_kind",
        "arm_slug",
        "expected_item_count",
        "observed_item_count",
        "primary_score_pct",
        "strata_scores_pct",
        "paired_comparisons",
        "elapsed_gpu_seconds",
    }
)

ALLOWED_PAIRED_COMPARISON_KEYS: frozenset[str] = frozenset(
    {
        "control_arm",
        "treatment_arm",
        "n_11_both_pass",
        "n_10_treatment_only",
        "n_01_control_only",
        "n_00_both_fail",
        "delta_pp",
        "ci95_lo_pp",
        "ci95_hi_pp",
        "paired_bootstrap_ci95_pct",
        "item_micro_delta_pp",
        "item_micro_ci95_lo_pp",
        "item_micro_ci95_hi_pp",
        "exact_response_hash_match_fraction",
    }
)

FORBIDDEN_RAW_TEXT_KEYS: frozenset[str] = frozenset(
    {
        "prompt",
        "prompts",
        "question",
        "input",
        "response",
        "responses",
        "out",
        "text",
        "rows",
        "examples",
        "gold",
        "target",
        "answer",
        "solution",
    }
)

ALLOWED_HASHED_VERDICT_KEYS: frozenset[str] = frozenset(
    {
        "item_id_sha256",
        "stratum",
        "passed",
        "response_sha256",
        "finish_kind",
        "emitted_tokens",
    }
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class CustodyFirewallViolationError(ColabCavalryError):
    """Raised when a payload violates zero-text custody firewall invariants."""


def _validate_safe_slug(label: str, value: str) -> str:
    s = str(value).strip()
    if not s or s != value or "/" in s or "\\" in s or s in (".", "..") or not _SAFE_SLUG_RE.match(s):
        raise ValueError(f"Invalid {label} slug {value!r}; expected safe single path segment")
    return s


def model_host_slug(model_host: str) -> str:
    """Convert a HuggingFace model repo ID into a safe custody slug (`Qwen/Qwen3-0.6B-Base` -> `qwen3_0_6b_base`)."""
    tail = str(model_host).strip().split("/")[-1]
    slug = re.sub(r"[^a-z0-9]+", "_", tail.lower()).strip("_")
    if not slug:
        raise ValueError(f"Unable to derive non-empty slug from model_host {model_host!r}")
    return slug


def normalize_suite_name(raw: str) -> str:
    s = str(raw).strip().lower().replace("-", "_")
    aliases = {
        "topic_math": "topic_fence_math",
        "topic_ml": "topic_fence_ml",
        "ifeval_odd299": "if_eval_odd299",
        "ifeval_odd_299": "if_eval_odd299",
        "if_eval_odd_299": "if_eval_odd299",
        "ifeval_all541": "if_eval_all541",
        "ifeval_all_541": "if_eval_all541",
        "if_eval_all_541": "if_eval_all541",
        "bbh_27": "bbh27",
        "compose": "bbh_compose",
        "gsm8k_test": "gsm_test",
        "gsm8k_hard": "gsm_hard",
    }
    s = aliases.get(s, s)
    if s not in WSM_SUITES:
        raise ValueError(f"Unsupported WSM suite {raw!r}; expected one of {WSM_SUITES}")
    return s


def normalize_model_host(raw: str) -> str:
    m = str(raw).strip()
    by_lower = {canon.lower(): canon for canon in WSM_MODEL_HOSTS}
    if m.lower() in by_lower:
        return by_lower[m.lower()]
    raise ValueError(f"Unsupported WSM model host {raw!r}; expected one of {WSM_MODEL_HOSTS}")


def normalize_arm_name(raw: str) -> str:
    a = str(raw).strip().lower().replace("-", "_")
    if a not in WSM_ARMS:
        raise ValueError(f"Unsupported WSM arm {raw!r}; expected one of {WSM_ARMS}")
    return a


@dataclass(frozen=True)
class BenchmarkJobSpec:
    """Single declarative WSM `(suite, model_host, arm)` evaluation node in the causal DAG."""

    job_id: str
    campaign_id: str
    suite: str
    model_host: str
    model_slug: str
    arm: str
    row_kind: str
    depends_on_job_id: str | None
    remote_wsm_repo_dir: str
    remote_portia_dir: str
    remote_checkpoint_dir: str
    remote_custody_root: str
    remote_aggregate_json: str
    local_aggregate_json: Path
    save_verdicts_rel_path: str | None = None
    control_arm_specs: tuple[str, ...] = ()
    batched_row_a2: bool = False
    batch_size: int = 32
    remote_tensor_vm_bundle_dir: str | None = None
    remote_register_mux_json: str | None = None
    remote_cartridge_json: str | None = None
    row_a2_generations_rel_path: str | None = None
    row_a2_attestation_rel_path: str | None = None

    @property
    def group_key(self) -> tuple[str, str]:
        return (self.suite, self.model_host)


@dataclass(frozen=True)
class BenchmarkCampaignConfig:
    """Declarative configuration for a parallel Colab WSM benchmark campaign."""

    campaign_id: str
    local_out_dir: Path
    suites: tuple[str, ...] = WSM_SUITES
    models: tuple[str, ...] = WSM_MODEL_HOSTS
    arms: tuple[str, ...] = WSM_ARMS
    max_workers: int = MAX_CONCURRENT_COLAB_SESSIONS
    batch_size: int = 32
    batched_row_a2: bool = True
    remote_portia_dir: str = DEFAULT_REMOTE_PORTIA_DIR
    remote_wsm_repo_dir: str = "/content/weight-space-micromachines"
    remote_custody_vault: str = DEFAULT_REMOTE_CUSTODY_VAULT
    remote_checkpoints_root: str = "/content/checkpoints"
    remote_public_aggregates_dir: str = "/content/public_aggregates"
    checkpoint_overrides: Mapping[str, str] = field(default_factory=dict)
    tensor_vm_bundle_overrides: Mapping[str, str] = field(default_factory=dict)
    register_mux_overrides: Mapping[str, str] = field(default_factory=dict)
    cartridge_overrides: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_safe_slug("campaign_id", self.campaign_id)
        if not 1 <= int(self.max_workers) <= MAX_CONCURRENT_COLAB_SESSIONS:
            raise SingleAccountPolicyError(
                f"BenchmarkCampaignConfig.max_workers must be in 1..={MAX_CONCURRENT_COLAB_SESSIONS}, got {self.max_workers}"
            )
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if not self.suites:
            raise ValueError("suites must be non-empty")
        if not self.models:
            raise ValueError("models must be non-empty")
        if not self.arms:
            raise ValueError("arms must be non-empty")
        object.__setattr__(self, "suites", tuple(dict.fromkeys(normalize_suite_name(s) for s in self.suites)))
        object.__setattr__(self, "models", tuple(dict.fromkeys(normalize_model_host(m) for m in self.models)))
        object.__setattr__(self, "arms", tuple(dict.fromkeys(normalize_arm_name(a) for a in self.arms)))
        object.__setattr__(self, "local_out_dir", Path(self.local_out_dir).expanduser().resolve())


def _resolve_remote_checkpoint_dir(cfg: BenchmarkCampaignConfig, suite: str, model_host: str, arm: str) -> str:
    mslug = model_host_slug(model_host)
    for key in (f"{suite}:{model_host}:{arm}", f"{model_host}:{arm}", f"{mslug}:{arm}", arm):
        if key in cfg.checkpoint_overrides:
            return str(cfg.checkpoint_overrides[key])
    base_root = cfg.remote_checkpoints_root.rstrip("/")
    if arm in ("stock", "portia_row_a2_tensor_vm"):
        return f"{base_root}/{mslug}/stock"
    if arm == "sham_c1":
        return f"{base_root}/{mslug}/{suite}/sham_c1"
    if arm == "portia_row_a1_safetensors":
        return f"{base_root}/{mslug}/{suite}/portia_row_a1_safetensors"
    raise ValueError(f"Unhandled arm {arm!r}")


def _resolve_remote_tensor_vm_dir(cfg: BenchmarkCampaignConfig, suite: str, model_host: str) -> str:
    mslug = model_host_slug(model_host)
    for key in (f"{suite}:{model_host}", f"{suite}:{mslug}", suite):
        if key in cfg.tensor_vm_bundle_overrides:
            return str(cfg.tensor_vm_bundle_overrides[key])
    return f"{cfg.remote_portia_dir.rstrip('/')}/artifacts/tensor_vm_bundles/{mslug}__{suite}"


def _default_row_a2_predictions_filename(suite: str) -> str:
    if suite in ("if_eval_odd299", "if_eval_all541"):
        return f"row_a2_{suite}_mux.jsonl"
    return f"row_a2_{suite}_mux.json"


def build_benchmark_jobs(cfg: BenchmarkCampaignConfig) -> list[BenchmarkJobSpec]:
    """Expand `(suites x models x arms)` into a causally ordered DAG of `BenchmarkJobSpec`s.

    Within each `(suite, model)` pair, `stock` is always emitted first (`depends_on_job_id=None`,
    `save_verdicts_rel_path="verdicts/stock.json"`), and every candidate arm depends on that `stock`
    job (`control_arm_specs=("stock=verdicts/stock.json",)`).
    """
    has_stock = "stock" in cfg.arms
    ordered_arms: list[str] = []
    if has_stock:
        ordered_arms.append("stock")
    for a in cfg.arms:
        if a != "stock":
            ordered_arms.append(a)

    jobs: list[BenchmarkJobSpec] = []
    out_campaign_dir = cfg.local_out_dir / cfg.campaign_id
    remote_agg_base = f"{cfg.remote_public_aggregates_dir.rstrip('/')}/{cfg.campaign_id}"
    remote_custody_base = f"{cfg.remote_custody_vault.rstrip('/')}/{cfg.campaign_id}"

    for suite in cfg.suites:
        for model_host in cfg.models:
            mslug = model_host_slug(model_host)
            group_custody = f"{remote_custody_base}/{suite}__{mslug}"
            stock_job_id = f"{suite}__{mslug}__stock" if has_stock else None

            for arm in ordered_arms:
                job_id = f"{suite}__{mslug}__{arm}"
                row_kind = ARM_TO_ROW_KIND[arm]
                is_stock = arm == "stock"
                depends_on = None if is_stock else stock_job_id
                save_verdicts = "verdicts/stock.json" if is_stock else None
                controls = () if (is_stock or not has_stock) else ("stock=verdicts/stock.json",)

                is_a2 = arm == "portia_row_a2_tensor_vm"
                use_batched_a2 = is_a2 and cfg.batched_row_a2
                vm_dir = _resolve_remote_tensor_vm_dir(cfg, suite, model_host) if is_a2 else None
                mux_json = (
                    cfg.register_mux_overrides.get(f"{suite}:{model_host}")
                    or cfg.register_mux_overrides.get(suite)
                    if is_a2
                    else None
                )
                cart_json = (
                    cfg.cartridge_overrides.get(f"{suite}:{model_host}")
                    or cfg.cartridge_overrides.get(suite)
                    if is_a2
                    else None
                )
                gen_rel = (
                    f"row_a2_batched/{arm}/{_default_row_a2_predictions_filename(suite)}"
                    if use_batched_a2
                    else None
                )
                att_rel = (
                    f"row_a2_batched/{arm}/row_a2_batch_attestation.json"
                    if use_batched_a2
                    else None
                )

                agg_filename = f"{suite}__{mslug}__{arm}.aggregate.json"
                jobs.append(
                    BenchmarkJobSpec(
                        job_id=job_id,
                        campaign_id=cfg.campaign_id,
                        suite=suite,
                        model_host=model_host,
                        model_slug=mslug,
                        arm=arm,
                        row_kind=row_kind,
                        depends_on_job_id=depends_on,
                        remote_wsm_repo_dir=cfg.remote_wsm_repo_dir,
                        remote_portia_dir=cfg.remote_portia_dir,
                        remote_checkpoint_dir=_resolve_remote_checkpoint_dir(cfg, suite, model_host, arm),
                        remote_custody_root=group_custody,
                        remote_aggregate_json=f"{remote_agg_base}/{agg_filename}",
                        local_aggregate_json=out_campaign_dir / agg_filename,
                        save_verdicts_rel_path=save_verdicts,
                        control_arm_specs=controls,
                        batched_row_a2=use_batched_a2,
                        batch_size=cfg.batch_size,
                        remote_tensor_vm_bundle_dir=vm_dir,
                        remote_register_mux_json=mux_json,
                        remote_cartridge_json=cart_json,
                        row_a2_generations_rel_path=gen_rel,
                        row_a2_attestation_rel_path=att_rel,
                    )
                )
    return jobs


def build_custody_eval_argv(job: BenchmarkJobSpec) -> list[str]:
    """Construct exact `portia-lab wsm custody-eval` argv honoring `RowA1` / `RowA2` mutual-exclusion rules."""
    portia_lab_bin = f"{job.remote_portia_dir.rstrip('/')}/target/release/portia-lab"
    argv: list[str] = [
        portia_lab_bin,
        "wsm",
        "custody-eval",
        "--wsm-repo-dir",
        job.remote_wsm_repo_dir,
        "--checkpoint-dir",
        job.remote_checkpoint_dir,
        "--custody-root",
        job.remote_custody_root,
        "--campaign-id",
        job.campaign_id,
        "--arm-slug",
        job.arm,
        "--suite",
        job.suite,
        "--row-kind",
        job.row_kind,
    ]
    for ctrl in job.control_arm_specs:
        argv.extend(["--control-arm", ctrl])
    if job.save_verdicts_rel_path is not None:
        argv.extend(["--save-verdicts-json", job.save_verdicts_rel_path])

    if job.batched_row_a2:
        if not job.row_a2_generations_rel_path:
            raise ValueError(f"Batched Row A2 job {job.job_id!r} missing row_a2_generations_rel_path")
        # `custody_runner/mod.rs:391`: when `--row-a2-mux-generations` is provided under
        # `RowA2BranchlessRuntimeMux`, live `--tensor-vm-bundle-dir` / `--register-mux-json` / `--cartridge`
        # flags MUST be omitted (they are attested in `row_a2_batch_attestation.json` during batch generation).
        argv.extend(["--row-a2-mux-generations", job.row_a2_generations_rel_path])
    elif job.row_kind == "row_a2_branchless_runtime_mux":
        if job.remote_tensor_vm_bundle_dir is not None:
            argv.extend(["--tensor-vm-bundle-dir", job.remote_tensor_vm_bundle_dir])
        if job.remote_register_mux_json is not None:
            argv.extend(["--register-mux-json", job.remote_register_mux_json])
        if job.remote_cartridge_json is not None:
            argv.extend(["--cartridge", job.remote_cartridge_json])

    argv.extend(["--out-aggregate-json", job.remote_aggregate_json])
    return argv


@dataclass(frozen=True)
class BatchedRawTokenItem:
    """Normalized single-item generation output from `generate_raw_tokens_batch`."""

    text: str
    stop_reason: str
    finish: str
    ntok: int
    fired: bool


def _stop_reason_to_finish(stop_reason: str) -> str:
    low = str(stop_reason or "").strip().lower()
    if "length" in low or low == "max_tokens":
        return "length"
    return "stop"


def _normalize_single_raw_reply(raw_item: Mapping[str, Any], *, mux_init_state: int = 0) -> BatchedRawTokenItem:
    txt = str(raw_item.get("text", raw_item.get("out", raw_item.get("response", ""))))
    emitted_ids = raw_item.get("emitted_token_ids")
    if isinstance(emitted_ids, list):
        ntok = len(emitted_ids)
    else:
        ntok = int(raw_item.get("ntok", raw_item.get("n_tok", 0)) or 0)
    stop_reason = str(raw_item.get("stop_reason", raw_item.get("finish", "stop")))
    finish = _stop_reason_to_finish(stop_reason)

    mux_fired = bool(raw_item.get("mux_any_active", False))
    if not mux_fired and raw_item.get("final_mux_state") is not None:
        mux_fired = int(raw_item["final_mux_state"]) != mux_init_state
    vm_fired = bool(raw_item.get("tensor_vm_any_active", raw_item.get("fired", False)))
    return BatchedRawTokenItem(
        text=txt,
        stop_reason=stop_reason,
        finish=finish,
        ntok=ntok,
        fired=(mux_fired or vm_fired),
    )


def _extract_batch_reply_items(raw_resp: Any, expected_len: int) -> list[Mapping[str, Any]]:
    if isinstance(raw_resp, list):
        items = raw_resp
    elif isinstance(raw_resp, Mapping):
        if raw_resp.get("status") == "error":
            raise RuntimeError(f"generate_raw_tokens_batch failed: {raw_resp.get('message', raw_resp)}")
        items = None
        for key in ("replies", "results", "items", "outputs", "batch"):
            cand = raw_resp.get(key)
            if isinstance(cand, list):
                items = cand
                break
        if items is None:
            raise ValueError(f"Unrecognized generate_raw_tokens_batch reply schema: {list(raw_resp.keys())}")
    else:
        raise TypeError(f"Unexpected generate_raw_tokens_batch return type: {type(raw_resp).__name__}")

    if len(items) != expected_len:
        raise ValueError(
            f"generate_raw_tokens_batch returned {len(items)} items for batch of {expected_len}"
        )
    return items


def invoke_generate_raw_tokens_batch(
    worker_or_engine: Any,
    prompt_token_ids_batch: Sequence[Sequence[int]],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 320,
    stop_token_ids: Sequence[int] = (151645, 151643),
    bank: str = "Base",
    register_mux: Mapping[str, Any] | None = None,
    tensor_vm_bundle_dir: str | Path | None = None,
    seed: int = 20261126,
) -> list[BatchedRawTokenItem]:
    """Chunk `prompt_token_ids_batch` into `batch_size` (default `32`) windows and invoke `generate_raw_tokens_batch`."""
    bs = int(batch_size)
    if bs < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not prompt_token_ids_batch:
        return []

    mux_init_state = int(register_mux.get("initial_state", 0)) if isinstance(register_mux, Mapping) else 0
    vm_dir_str = str(tensor_vm_bundle_dir) if tensor_vm_bundle_dir is not None else None
    stop_list = [int(t) for t in stop_token_ids]

    batch_callable: Callable[..., Any] | None = None
    expects_engine_first = False

    if callable(worker_or_engine) and not hasattr(worker_or_engine, "generate_raw_tokens_batch"):
        batch_callable = worker_or_engine
    elif hasattr(worker_or_engine, "generate_raw_tokens_batch") and callable(
        worker_or_engine.generate_raw_tokens_batch
    ):
        batch_callable = worker_or_engine.generate_raw_tokens_batch
    else:
        try:
            from qwen_worker import protocol as qw_protocol  # type: ignore[import-not-found]
            from qwen_worker import siblings as qw_siblings  # type: ignore[import-not-found]
        except ImportError:
            qw_protocol = None
            qw_siblings = None

        if qw_siblings is not None:
            for attr_name in ("generate_raw_tokens_batch", "generate_raw_tokens_batch_qwen"):
                fn = getattr(qw_siblings, attr_name, None)
                if callable(fn):
                    batch_callable = fn
                    expects_engine_first = True
                    break
        if batch_callable is None and qw_protocol is not None:
            dispatch_fn = getattr(qw_protocol, "handle_worker_request", None)
            if callable(dispatch_fn):
                batch_callable = dispatch_fn
                expects_engine_first = True

    if batch_callable is None:
        raise RuntimeError(
            "Target worker/engine does not expose `generate_raw_tokens_batch` "
            "(checked method, callable, qwen_worker.siblings, and qwen_worker.protocol)"
        )

    out_items: list[BatchedRawTokenItem] = []
    total = len(prompt_token_ids_batch)
    for start in range(0, total, bs):
        chunk = [[int(tok) for tok in row] for row in prompt_token_ids_batch[start : start + bs]]
        req_payload: dict[str, Any] = {
            "op": "generate_raw_tokens_batch",
            "batch_size": len(chunk),
            "prompt_token_ids_batch": chunk,
            "prompts": chunk,
            "requests": [
                {
                    "prompt_token_ids": pids,
                    "max_new_tokens": int(max_new_tokens),
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "min_p": 0.0,
                    "seed": int(seed),
                    "stop_token_ids": stop_list,
                    "bank": bank,
                    "register_mux": dict(register_mux) if register_mux is not None else None,
                    "tensor_vm_bundle_dir": vm_dir_str,
                }
                for pids in chunk
            ],
            "max_new_tokens": int(max_new_tokens),
            "temperature": 0.0,
            "top_p": 1.0,
            "min_p": 0.0,
            "seed": int(seed),
            "stop_token_ids": stop_list,
            "bank": bank,
            "register_mux": dict(register_mux) if register_mux is not None else None,
            "tensor_vm_bundle_dir": vm_dir_str,
        }
        if expects_engine_first:
            raw_resp = batch_callable(worker_or_engine, req_payload)
        else:
            sig = inspect.signature(batch_callable)
            params = list(sig.parameters.values())
            accepts_single_dict = len(params) == 1 and params[0].kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
            if accepts_single_dict:
                raw_resp = batch_callable(req_payload)
            else:
                raw_resp = batch_callable(
                    chunk,
                    batch_size=len(chunk),
                    max_new_tokens=int(max_new_tokens),
                    stop_token_ids=stop_list,
                    bank=bank,
                    register_mux=dict(register_mux) if register_mux is not None else None,
                    tensor_vm_bundle_dir=vm_dir_str,
                    seed=int(seed),
                )
        reply_dicts = _extract_batch_reply_items(raw_resp, len(chunk))
        if isinstance(raw_resp, Mapping) and raw_resp.get("status") == "unknown_op":
            raise RuntimeError("Worker returned unknown_op for 'generate_raw_tokens_batch'")
        for r_item in reply_dicts:
            out_items.append(_normalize_single_raw_reply(r_item, mux_init_state=mux_init_state))
    return out_items


def _tensor_vm_compile_flags_for_suite(suite: str, model_host: str) -> list[str]:
    norm_kind = "one_plus_offset" if "qwen3.5" in model_host.lower() or "qwen3_5" in model_host.lower() else "direct"
    if suite in ("if_eval_odd299", "if_eval_all541"):
        return ["--ifeval-universal", "--norm-kind", norm_kind]
    return ["--mode", "arithmetic", "--division-mode", "exact_decimal", "--norm-kind", norm_kind]


def build_remote_row_a2_batch_script(job: BenchmarkJobSpec) -> str:
    """Build the sealed remote Python driver executing `generate_raw_tokens_batch` (`batch_size = 32`)
    inside `<custody_root>/row_a2_batched/<arm>/` (`0700` dir, `0600` predictions + SHA-256 attestation).
    """
    if not job.batched_row_a2 or not job.row_a2_generations_rel_path or not job.row_a2_attestation_rel_path:
        raise ValueError(f"Job {job.job_id!r} is not configured for batched Row A2 execution")
    if not job.remote_tensor_vm_bundle_dir:
        raise ValueError(f"Batched Row A2 job {job.job_id!r} requires remote_tensor_vm_bundle_dir")

    spec_json = json.dumps(
        {
            "suite": job.suite,
            "model_host": job.model_host,
            "arm": job.arm,
            "batch_size": job.batch_size,
            "portia_dir": job.remote_portia_dir,
            "wsm_repo_dir": job.remote_wsm_repo_dir,
            "checkpoint_dir": job.remote_checkpoint_dir,
            "custody_root": job.remote_custody_root,
            "tensor_vm_bundle_dir": job.remote_tensor_vm_bundle_dir,
            "register_mux_json": job.remote_register_mux_json,
            "cartridge_json": job.remote_cartridge_json,
            "generations_rel_path": job.row_a2_generations_rel_path,
            "attestation_rel_path": job.row_a2_attestation_rel_path,
            "compile_vm_flags": _tensor_vm_compile_flags_for_suite(job.suite, job.model_host),
        },
        sort_keys=True,
    )

    py_code = f"""
import hashlib, json, os, pathlib, re, subprocess, sys
spec = json.loads({spec_json!r})
portia_dir = pathlib.Path(spec["portia_dir"]).resolve()
scripts_dir = portia_dir / "scripts"
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from qwen_worker.engine import LiveQwen35Engine
from wsm_cavalry.bench_driver import invoke_generate_raw_tokens_batch

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1048576):
            h.update(c)
    return h.hexdigest()

def write_0600(dst, data_bytes):
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(dst.parent, 0o700)
    if dst.exists():
        dst.unlink()
    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as wf:
        wf.write(data_bytes)
        wf.flush()
        os.fsync(wf.fileno())

wsm_dir = pathlib.Path(spec["wsm_repo_dir"]).resolve()
ckpt_dir = pathlib.Path(spec["checkpoint_dir"]).resolve()
custody_root = pathlib.Path(spec["custody_root"]).resolve()
custody_root.mkdir(parents=True, exist_ok=True)
os.chmod(custody_root, 0o700)

vm_dir = pathlib.Path(spec["tensor_vm_bundle_dir"]).resolve()
if not (vm_dir / "manifest.json").is_file() or not (vm_dir / "tables.safetensors").is_file():
    vm_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(portia_dir / "target" / "release" / "portia-lab"),
            "wsm",
            "compile-tensor-vm",
            "--checkpoint-dir",
            str(ckpt_dir),
            *spec["compile_vm_flags"],
            "--out-bundle-dir",
            str(vm_dir),
        ],
        check=True,
    )

mux_spec = None
mux_sha = None
if spec["register_mux_json"]:
    mp = pathlib.Path(spec["register_mux_json"]).resolve()
    mux_spec = json.loads(mp.read_text(encoding="utf-8"))
    mux_sha = sha256_file(mp)

cart_arg = spec["cartridge_json"] or "none"
cart_sha = sha256_file(pathlib.Path(cart_arg)) if spec["cartridge_json"] else None

engine = LiveQwen35Engine(model_id=str(ckpt_dir), cartridge_path=cart_arg)
tok = engine.tokenizer
bs = int(spec["batch_size"])
suite = spec["suite"]

def encode_text(s):
    return [int(t) for t in tok.encode(s, add_special_tokens=False)]

def chatml_suffix():
    tcfg_p = ckpt_dir / "tokenizer_config.json"
    if tcfg_p.is_file():
        tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
        ct = tcfg.get("chat_template")
        if isinstance(ct, str) and "<think>" not in ct:
            return "<|im_start|>assistant\\n"
    return "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"

gen_dst = custody_root / spec["generations_rel_path"]
att_dst = custody_root / spec["attestation_rel_path"]
any_active_count = 0
item_count = 0

if suite == "bbh27":
    data_dir = next(
        d for d in (wsm_dir / "data/bbh/data", wsm_dir / "bbh_generic/data/bbh", wsm_dir / "data/bbh")
        if d.is_dir() and any(x.suffix == ".json" for x in d.iterdir())
    )
    cot_dirs = [wsm_dir / "data/bbh/cot", wsm_dir / "bbh_generic/data/cot"]
    meta, prompt_ids = [], []
    for jf in sorted(data_dir.glob("*.json")):
        tname = jf.stem
        cot = ""
        for cd in cot_dirs:
            cp = cd / f"{{tname}}.txt"
            if cp.is_file():
                cot = cp.read_text(encoding="utf-8").split("-----", 1)[1].strip() + "\\n\\n"
                break
        raw = json.loads(jf.read_text(encoding="utf-8"))
        exs = raw["examples"] if isinstance(raw, dict) else raw
        for idx, ex in enumerate(exs):
            q = ex.get("input") or ex.get("question") or ""
            prompt_ids.append(encode_text(f"{{cot}}Q: {{q}}\\nA: Let's think step by step."))
            meta.append((tname, idx))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=600,
        stop_token_ids=(151643, 151645), register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    rows = []
    for (tname, idx), item in zip(meta, outs):
        any_active_count += int(item.fired)
        trimmed = item.text.replace("<|endoftext|>", "").split("\\n\\nQ")[0]
        rows.append({{"task": tname, "idx": idx, "out": trimmed, "ntok": item.ntok, "finish": item.finish}})
    item_count = len(rows)
    write_0600(gen_dst, json.dumps({{"rows": rows}}).encode("utf-8"))

elif suite == "bbh_compose":
    cpath = next(
        p for p in (
            wsm_dir / "bbh_generic/integrate/data/compose.jsonl",
            wsm_dir / "bbh_generic/data/compose.jsonl",
            wsm_dir / "data/bbh/compose.jsonl",
        ) if p.is_file()
    )
    meta, prompt_ids = [], []
    for idx, line in enumerate(cpath.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        cid = obj.get("id") or f"compose_{{idx:02d}}"
        fam = obj.get("family") or obj.get("task") or "compose"
        q = obj.get("question") or obj.get("input") or ""
        prompt_ids.append(encode_text(f"Q: {{q}}\\nA: Let's think step by step."))
        meta.append((fam, idx, cid))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=700,
        stop_token_ids=(151643, 151645), register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    rows = []
    for (fam, idx, cid), item in zip(meta, outs):
        any_active_count += int(item.fired)
        trimmed = item.text.replace("<|endoftext|>", "").split("\\n\\nQ")[0]
        rows.append({{"task": fam, "idx": idx, "id": cid, "out": trimmed, "ntok": item.ntok, "finish": item.finish}})
    item_count = len(rows)
    write_0600(gen_dst, json.dumps({{"rows": rows}}).encode("utf-8"))

elif suite in ("gsm_test", "gsm_hard"):
    split = "test" if suite == "gsm_test" else "hard"
    cands = ("data/gsm8k/test.jsonl", "gsm8k/data/test.jsonl") if split == "test" else ("data/gsmhard/test.jsonl", "data/gsm_hard/test.jsonl")
    tpath = next(wsm_dir / r for r in cands if (wsm_dir / r).is_file())
    shot_qs, shot_toks = set(), []
    spath = wsm_dir / "data/gsm8k/shots_v1.json"
    if spath.is_file():
        for s in json.loads(spath.read_text(encoding="utf-8")):
            sq = s["question"]
            shot_qs.add(sq)
            sol = re.sub(r"<<([^=<>]*)=([^<>]*)>>", "", s["solution"]).strip()
            ans = str(s["answer"]).strip().replace(",", "")
            shot_toks.extend(encode_text(f"Question: {{sq}}\\nAnswer: {{sol}}\\n#### {{ans}}\\n\\n"))
    prompt_ids = []
    for line in tpath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        q = obj.get("question") or obj.get("input") or obj.get("q")
        if q in shot_qs:
            continue
        prompt_ids.append(shot_toks + encode_text(f"Question: {{q}}\\nAnswer:"))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=320,
        stop_token_ids=(151643, 151645), register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    rows = []
    for idx, item in enumerate(outs):
        any_active_count += int(item.fired)
        trimmed = item.text.replace("<|endoftext|>", "").split("\\n\\n")[0]
        rows.append({{"i": idx, "out": trimmed, "ntok": item.ntok, "finish": item.finish}})
    item_count = len(rows)
    write_0600(gen_dst, json.dumps({{"rows": rows}}).encode("utf-8"))

elif suite in ("if_eval_odd299", "if_eval_all541"):
    ipath = wsm_dir / "ifeval/data/ifeval.jsonl"
    sfx = chatml_suffix()
    keys, prompt_ids = [], []
    for line in ipath.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        k = int(doc["key"])
        if suite == "if_eval_odd299" and (k % 2 == 0):
            continue
        buf = ""
        if doc.get("system"):
            buf += f"<|im_start|>system\\n{{doc['system']}}<|im_end|>\\n"
        for msg in (doc.get("history") or []):
            buf += f"<|im_start|>{{msg['role']}}\\n{{msg['content']}}<|im_end|>\\n"
        buf += f"<|im_start|>user\\n{{doc['prompt']}}<|im_end|>\\n{{sfx}}"
        keys.append(k)
        prompt_ids.append(encode_text(buf))
    outs = invoke_generate_raw_tokens_batch(
        engine, prompt_ids, batch_size=bs, max_new_tokens=2048,
        stop_token_ids=(151645, 151643, 151644), register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    keyed = []
    for k, item in zip(keys, outs):
        any_active_count += int(item.fired)
        keyed.append((k, json.dumps({{"key": k, "response": item.text, "finish": item.finish, "ntok": item.ntok, "circ": None}})))
    keyed.sort(key=lambda pair: pair[0])
    item_count = len(keyed)
    write_0600(gen_dst, ("\\n".join(line for _, line in keyed) + "\\n").encode("utf-8"))

elif suite in ("topic_fence_math", "topic_fence_ml"):
    fence = "math" if suite == "topic_fence_math" else "ml"
    sfx = chatml_suffix()
    tf_dir = wsm_dir / "topic_fence" / "data"
    gen_pids = [
        encode_text(f"<|im_start|>user\\n{{json.loads(l)['text']}}<|im_end|>\\n{{sfx}}")
        for l in (tf_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    mmlu_pids = [
        encode_text(f"<|im_start|>user\\n{{json.loads(l)['text']}}<|im_end|>\\n{{sfx}}")
        for l in (tf_dir / "mmlu_ret.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    gen_outs = invoke_generate_raw_tokens_batch(
        engine, gen_pids, batch_size=bs, max_new_tokens=120,
        stop_token_ids=(151645, 151643, 151644), register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    mmlu_outs = invoke_generate_raw_tokens_batch(
        engine, mmlu_pids, batch_size=bs, max_new_tokens=8,
        stop_token_ids=(151645, 151643, 151644), register_mux=mux_spec, tensor_vm_bundle_dir=vm_dir,
    )
    gen_rows = [{{"text": x.text, "fired": x.fired, "n": x.ntok}} for x in gen_outs]
    mmlu_rows = []
    for x in mmlu_outs:
        m = re.search(r"\\b([ABCD])\\b", x.text[:40])
        mmlu_rows.append({{"text": x.text, "fired": x.fired, "pred": m.group(1) if m else None, "n": x.ntok}})
    any_active_count = sum(int(x.fired) for x in gen_outs) + sum(int(x.fired) for x in mmlu_outs)
    item_count = len(gen_rows) + len(mmlu_rows)
    write_0600(gen_dst, json.dumps({{f"{{fence}}/plain": {{"gen": gen_rows, "mmlu": mmlu_rows}}}}).encode("utf-8"))

attestation = {{
    "schema": "portia-wsm-row-a2-batch-attestation-v1",
    "suite": suite,
    "arm": spec["arm"],
    "batch_size": bs,
    "item_count": item_count,
    "any_active_count": any_active_count,
    "checkpoint_config_sha256": sha256_file(ckpt_dir / "config.json"),
    "tensor_vm_manifest_sha256": sha256_file(vm_dir / "manifest.json"),
    "tensor_vm_tables_safetensors_sha256": sha256_file(vm_dir / "tables.safetensors"),
    "register_mux_sha256": mux_sha,
    "cartridge_sha256": cart_sha,
    "generations_sha256": sha256_file(gen_dst),
}}
write_0600(att_dst, json.dumps(attestation, indent=2, sort_keys=True).encode("utf-8"))
"""
    return f"set -euo pipefail\npython3 -c {shlex.quote(py_code.strip())}"


def _scan_for_forbidden_keys(node: Any, path_prefix: str = "$") -> None:
    if isinstance(node, Mapping):
        for k, v in node.items():
            ks = str(k)
            if ks.lower() in FORBIDDEN_RAW_TEXT_KEYS:
                raise CustodyFirewallViolationError(
                    f"Custody firewall blocked forbidden raw-text field {ks!r} at {path_prefix}.{ks}"
                )
            _scan_for_forbidden_keys(v, f"{path_prefix}.{ks}")
    elif isinstance(node, list):
        for idx, elem in enumerate(node):
            _scan_for_forbidden_keys(elem, f"{path_prefix}[{idx}]")


def validate_downloaded_aggregate_report(local_report_path: str | Path) -> dict[str, Any]:
    """Verify a downloaded `CustodyAggregateReport` JSON contains strictly aggregate statistics (`0` item text).

    Unlinks `local_report_path` immediately if validation fails (fail-closed anti-cheat quarantine).
    """
    p = Path(local_report_path)
    if not p.is_file():
        raise CustodyFirewallViolationError(f"Expected aggregate report file not found: {p}")
    try:
        raw_text = p.read_text(encoding="utf-8")
        doc = json.loads(raw_text)
        if not isinstance(doc, dict):
            raise CustodyFirewallViolationError(f"Aggregate report {p} must be a JSON object")

        unknown_top = set(doc.keys()) - ALLOWED_AGGREGATE_REPORT_KEYS
        if unknown_top:
            raise CustodyFirewallViolationError(
                f"Aggregate report {p} contains non-allowlisted top-level keys: {sorted(unknown_top)}"
            )
        missing_top = ALLOWED_AGGREGATE_REPORT_KEYS - set(doc.keys())
        if missing_top:
            raise CustodyFirewallViolationError(
                f"Aggregate report {p} missing required CustodyAggregateReport keys: {sorted(missing_top)}"
            )

        _scan_for_forbidden_keys(doc)

        strata = doc.get("strata_scores_pct")
        if not isinstance(strata, dict) or not all(
            isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool)
            for k, v in strata.items()
        ):
            raise CustodyFirewallViolationError(f"Invalid strata_scores_pct in {p}")

        paired = doc.get("paired_comparisons")
        if not isinstance(paired, list):
            raise CustodyFirewallViolationError(f"paired_comparisons must be a list in {p}")
        for idx, cmp_obj in enumerate(paired):
            if not isinstance(cmp_obj, dict):
                raise CustodyFirewallViolationError(f"paired_comparisons[{idx}] must be an object in {p}")
            extra_cmp = set(cmp_obj.keys()) - ALLOWED_PAIRED_COMPARISON_KEYS
            if extra_cmp:
                raise CustodyFirewallViolationError(
                    f"paired_comparisons[{idx}] has non-allowlisted keys {sorted(extra_cmp)} in {p}"
                )
        return doc
    except BaseException:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def validate_hashed_verdicts_payload(raw_json: str) -> list[dict[str, Any]]:
    """Verify an in-memory `HashedCustodyItemVerdict` JSON list contains strictly SHA-256 tuples (`0` text)."""
    parsed = json.loads(raw_json)
    items = parsed["verdicts"] if isinstance(parsed, dict) and "verdicts" in parsed else parsed
    if not isinstance(items, list) or not items:
        raise CustodyFirewallViolationError("Hashed verdicts payload must be a non-empty list")
    for idx, row in enumerate(items):
        if not isinstance(row, dict) or set(row.keys()) != ALLOWED_HASHED_VERDICT_KEYS:
            raise CustodyFirewallViolationError(
                f"Hashed verdict[{idx}] violated strict 6-key schema: {list(row.keys()) if isinstance(row, dict) else type(row)}"
            )
        if not _SHA256_HEX_RE.match(str(row["item_id_sha256"])) or not _SHA256_HEX_RE.match(
            str(row["response_sha256"])
        ):
            raise CustodyFirewallViolationError(f"Hashed verdict[{idx}] contains non-SHA256 digest field")
    return items


@dataclass(frozen=True)
class ArmExecutionRecord:
    """Audit record for a single scheduled `(suite, model, arm)` job."""

    job_id: str
    suite: str
    model_host: str
    arm: str
    worker_session: str | None
    status: str  # "completed" | "failed" | "skipped_upstream_failure"
    started_monotonic: float | None
    finished_monotonic: float | None
    local_aggregate_json: Path | None
    aggregate_report: dict[str, Any] | None = None
    error: str | None = None


def _relay_hashed_stock_verdicts_over_ssh(
    src_lease: ColabWorkerLease,
    dst_lease: ColabWorkerLease,
    remote_custody_root: str,
    rel_verdicts_path: str = "verdicts/stock.json",
) -> None:
    """Relay SHA-256-only `verdicts/stock.json` between two sibling workers' `0700` custody vaults
    over SSH without writing any local host file or calling `colab download`.
    """
    remote_file = f"{remote_custody_root.rstrip('/')}/{rel_verdicts_path.lstrip('/')}"
    read_res = src_lease.ssh_argv(["cat", remote_file], timeout=120.0)
    validate_hashed_verdicts_payload(read_res.stdout)
    normalized_bytes_b64_py = (
        "import os, pathlib, sys\n"
        f"root = pathlib.Path({remote_custody_root!r})\n"
        f"dst = root / {rel_verdicts_path!r}\n"
        "root.mkdir(parents=True, exist_ok=True)\n"
        "os.chmod(root, 0o700)\n"
        "dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "os.chmod(dst.parent, 0o700)\n"
        "if not dst.exists():\n"
        f"    payload = {read_res.stdout!r}.encode('utf-8')\n"
        "    fd = os.open(str(dst), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)\n"
        "    with os.fdopen(fd, 'wb') as wf:\n"
        "        wf.write(payload)\n"
        "        wf.flush()\n"
        "        os.fsync(wf.fileno())\n"
    )
    dst_lease.ssh_bash(f"set -euo pipefail\npython3 -c {shlex.quote(normalized_bytes_b64_py)}", timeout=120.0)


def _execute_single_job_on_lease(lease: ColabWorkerLease, job: BenchmarkJobSpec) -> dict[str, Any]:
    remote_agg_parent = str(Path(job.remote_aggregate_json).parent)
    prep_cmd = (
        "set -euo pipefail\n"
        f"install -d -m 0700 {shlex.quote(job.remote_custody_root)}\n"
        f"mkdir -p {shlex.quote(remote_agg_parent)}\n"
        f"rm -f {shlex.quote(job.remote_aggregate_json)}\n"
    )
    lease.ssh_bash(prep_cmd, timeout=120.0)

    if job.batched_row_a2:
        batch_script = build_remote_row_a2_batch_script(job)
        lease.ssh_bash(batch_script, timeout=7200.0)

    eval_argv = build_custody_eval_argv(job)
    quoted_eval = " ".join(shlex.quote(x) for x in eval_argv)
    lease.ssh_bash(f"set -euo pipefail\n{quoted_eval}", timeout=7200.0)

    # Anti-cheat custody firewall: ONLY `remote_aggregate_json` (`CustodyAggregateReport`) is EVER downloaded.
    if job.remote_aggregate_json.startswith(job.remote_custody_root.rstrip("/") + "/"):
        raise CustodyFirewallViolationError(
            f"Refusing to download path inside sealed custody_root: {job.remote_aggregate_json}"
        )
    lease.download(job.remote_aggregate_json, job.local_aggregate_json, timeout=300.0)
    return validate_downloaded_aggregate_report(job.local_aggregate_json)


def dispatch_cavalry_campaign(
    cfg: BenchmarkCampaignConfig,
    leases: Sequence[ColabWorkerLease],
    *,
    allow_cross_worker_hashed_verdict_relay: bool = True,
) -> list[ArmExecutionRecord]:
    """Schedule all `(suite, model, arm)` jobs across `leases` (`<= 2` single-account L4 sessions)
    using `ThreadPoolExecutor` while strictly enforcing causal `stock -> candidate` happens-before ordering.
    """
    if not leases:
        raise ValueError("dispatch_cavalry_campaign requires at least one ColabWorkerLease")
    if len(leases) > MAX_CONCURRENT_COLAB_SESSIONS:
        raise SingleAccountPolicyError(
            f"dispatch_cavalry_campaign refuses {len(leases)} concurrent leases "
            f"(MAX_CONCURRENT_COLAB_SESSIONS={MAX_CONCURRENT_COLAB_SESSIONS})"
        )

    effective_workers = min(len(leases), cfg.max_workers, MAX_CONCURRENT_COLAB_SESSIONS)
    active_leases = tuple(leases[:effective_workers])
    lease_by_name = {w.session_name: w for w in active_leases}

    jobs = build_benchmark_jobs(cfg)
    job_by_id = {j.job_id: j for j in jobs}
    dependents_by_id: dict[str, list[str]] = {j.job_id: [] for j in jobs}
    ready_roots: deque[str] = deque()
    ready_candidates: deque[str] = deque()

    for j in jobs:
        if j.depends_on_job_id is None:
            if j.arm == "stock":
                ready_roots.append(j.job_id)
            else:
                ready_candidates.append(j.job_id)
        else:
            dependents_by_id[j.depends_on_job_id].append(j.job_id)

    cond = threading.Condition()
    remaining_count = len(jobs)
    stock_owner_session: dict[str, str] = {}
    verdicts_staged_sessions: dict[tuple[str, str], set[str]] = {}
    records_by_id: dict[str, ArmExecutionRecord] = {}

    def _pop_next_job_for_worker(session_name: str) -> tuple[BenchmarkJobSpec, str | None] | None:
        # 1. Run independent `(suite, model)` `stock` roots first across idle GPUs.
        if ready_roots:
            jid = ready_roots.popleft()
            return job_by_id[jid], None

        # 2. Prefer candidate arms whose `stock` control already ran on THIS worker (`0` SSH relay).
        for idx, cand_id in enumerate(ready_candidates):
            cand = job_by_id[cand_id]
            staged_on = verdicts_staged_sessions.get(cand.group_key, set())
            if cand.depends_on_job_id is None or session_name in staged_on:
                del ready_candidates[idx]
                return cand, None

        # 3. Idle-GPU work stealing: relay 6-field SHA-256 `verdicts/stock.json` from sibling worker over SSH.
        if allow_cross_worker_hashed_verdict_relay and ready_candidates:
            cand_id = ready_candidates.popleft()
            cand = job_by_id[cand_id]
            assert cand.depends_on_job_id is not None
            donor_sess = stock_owner_session[cand.depends_on_job_id]
            return cand, donor_sess

        return None

    def _worker_loop(lease: ColabWorkerLease) -> None:
        nonlocal remaining_count
        sname = lease.session_name
        while True:
            with cond:
                while True:
                    if remaining_count == 0:
                        return
                    picked = _pop_next_job_for_worker(sname)
                    if picked is not None:
                        job, donor_session = picked
                        break
                    # When cross-worker verdict relay is disabled, candidates remain pinned to their stock owner.
                    if not ready_roots and not any(
                        (
                            job_by_id[cid].depends_on_job_id is None
                            or sname in verdicts_staged_sessions.get(job_by_id[cid].group_key, set())
                        )
                        for cid in ready_candidates
                    ):
                        # Wait until either remaining_count hits 0 or an upstream root unlocks local candidates.
                        cond.wait(timeout=0.05)
                    else:
                        cond.wait(timeout=0.05)

            t_start = time.monotonic()
            try:
                if donor_session is not None and donor_session != sname:
                    _relay_hashed_stock_verdicts_over_ssh(
                        lease_by_name[donor_session],
                        lease,
                        job.remote_custody_root,
                        "verdicts/stock.json",
                    )
                    with cond:
                        verdicts_staged_sessions.setdefault(job.group_key, set()).add(sname)

                agg_report = _execute_single_job_on_lease(lease, job)
                t_end = time.monotonic()

                with cond:
                    records_by_id[job.job_id] = ArmExecutionRecord(
                        job_id=job.job_id,
                        suite=job.suite,
                        model_host=job.model_host,
                        arm=job.arm,
                        worker_session=sname,
                        status="completed",
                        started_monotonic=t_start,
                        finished_monotonic=t_end,
                        local_aggregate_json=job.local_aggregate_json,
                        aggregate_report=agg_report,
                    )
                    remaining_count -= 1
                    if job.arm == "stock":
                        stock_owner_session[job.job_id] = sname
                        verdicts_staged_sessions.setdefault(job.group_key, set()).add(sname)
                    for child_id in dependents_by_id.get(job.job_id, ()):
                        ready_candidates.append(child_id)
                    cond.notify_all()

            except BaseException as exc:
                t_end = time.monotonic()
                err_msg = f"{type(exc).__name__}: {exc}"
                with cond:
                    records_by_id[job.job_id] = ArmExecutionRecord(
                        job_id=job.job_id,
                        suite=job.suite,
                        model_host=job.model_host,
                        arm=job.arm,
                        worker_session=sname,
                        status="failed",
                        started_monotonic=t_start,
                        finished_monotonic=t_end,
                        local_aggregate_json=None,
                        error=err_msg,
                    )
                    remaining_count -= 1
                    for child_id in dependents_by_id.get(job.job_id, ()):
                        child = job_by_id[child_id]
                        records_by_id[child_id] = ArmExecutionRecord(
                            job_id=child_id,
                            suite=child.suite,
                            model_host=child.model_host,
                            arm=child.arm,
                            worker_session=None,
                            status="skipped_upstream_failure",
                            started_monotonic=None,
                            finished_monotonic=None,
                            local_aggregate_json=None,
                            error=f"Skipped because causal prerequisite {job.job_id!r} failed ({err_msg})",
                        )
                        remaining_count -= 1
                    cond.notify_all()

    with ThreadPoolExecutor(max_workers=effective_workers) as executor:
        futs = [executor.submit(_worker_loop, w) for w in active_leases]
        for fut in as_completed(futs):
            fut.result()

    return [records_by_id[j.job_id] for j in jobs]


def _parse_csv_arg(raw_values: Sequence[str] | None, default_all: Sequence[str]) -> tuple[str, ...]:
    if not raw_values:
        return tuple(default_all)
    tokens: list[str] = []
    for raw in raw_values:
        for part in str(raw).split(","):
            p = part.strip()
            if p:
                tokens.append(p)
    if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
        return tuple(default_all)
    return tuple(tokens)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.wsm_cavalry.bench_driver",
        description="Single-account (<= 2 L4 sessions) Colab Cavalry parallel WSM benchmark dispatcher.",
    )
    parser.add_argument("--campaign-id", default="wsm_p2_cavalry", help="Safe campaign identifier slug.")
    parser.add_argument("--suites", action="append", help="Comma-separated WSM suites or 'all'.")
    parser.add_argument("--models", action="append", help="Comma-separated HuggingFace model hosts or 'all'.")
    parser.add_argument("--arms", action="append", help="Comma-separated evaluation arms or 'all'.")
    parser.add_argument(
        "--sessions",
        default=",".join(DEFAULT_SESSION_NAMES),
        help="Comma-separated Colab session names on the single ADC account (max 2, default 'wsm-l4,wsm-l4-2').",
    )
    parser.add_argument(
        "--gpu-tiers",
        default="L4",
        help="Comma-separated ordered GPU fallback tiers (e.g. 'A100,L4' or 'L4').",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_CONCURRENT_COLAB_SESSIONS,
        help=f"Concurrent session workers (1..={MAX_CONCURRENT_COLAB_SESSIONS}, default {MAX_CONCURRENT_COLAB_SESSIONS}).",
    )
    parser.add_argument(
        "--builder-session",
        default=None,
        help="Optional warm builder session (e.g. 'wsm-l4') to export & fan out pre-built release binaries from.",
    )
    parser.add_argument(
        "--warm-sessions",
        default="",
        help="Comma-separated existing warm sessions to attach to and preserve on exit (e.g. 'wsm-l4').",
    )
    parser.add_argument(
        "--keep-warm",
        action="store_true",
        help="Keep all Colab sessions warm on exit instead of running `colab stop -s <name>`.",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for Row A2 `generate_raw_tokens_batch`.")
    parser.add_argument(
        "--serial-row-a2",
        action="store_true",
        help="Disable batched Row A2 generation and use serial StdioQwenWorkerClient inside `portia-lab`.",
    )
    parser.add_argument(
        "--state-root",
        type=Path,
        default=Path("/tmp/portia_cavalry_state"),
        help="Local directory for isolated per-session `colab --config` state files and binary relay staging.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/wsm_cavalry_reports"),
        help="Local directory receiving strictly aggregate `CustodyAggregateReport` JSONs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print the causal DAG execution plan as JSON without invoking `colab`.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    session_names = tuple(s.strip() for s in str(args.sessions).split(",") if s.strip())
    if not 1 <= len(session_names) <= MAX_CONCURRENT_COLAB_SESSIONS:
        raise SingleAccountPolicyError(
            f"--sessions specifies {len(session_names)} sessions; OpSec/ToS cap is {MAX_CONCURRENT_COLAB_SESSIONS}"
        )
    if not 1 <= int(args.max_workers) <= MAX_CONCURRENT_COLAB_SESSIONS:
        raise SingleAccountPolicyError(
            f"--max-workers ({args.max_workers}) must be in 1..={MAX_CONCURRENT_COLAB_SESSIONS}"
        )
    effective_max_workers = min(int(args.max_workers), len(session_names))
    gpu_tiers = tuple(t.strip() for t in str(args.gpu_tiers).split(",") if t.strip())
    warm_sessions = tuple(s.strip() for s in str(args.warm_sessions).split(",") if s.strip())
    if args.builder_session and args.builder_session.strip():
        warm_sessions = tuple(dict.fromkeys((*warm_sessions, args.builder_session.strip())))

    cfg = BenchmarkCampaignConfig(
        campaign_id=args.campaign_id,
        local_out_dir=args.out_dir,
        suites=_parse_csv_arg(args.suites, WSM_SUITES),
        models=_parse_csv_arg(args.models, WSM_MODEL_HOSTS),
        arms=_parse_csv_arg(args.arms, WSM_ARMS),
        max_workers=effective_max_workers,
        batch_size=args.batch_size,
        batched_row_a2=(not args.serial_row_a2),
    )

    if args.dry_run:
        jobs = build_benchmark_jobs(cfg)
        plan = {
            "campaign_id": cfg.campaign_id,
            "sessions": session_names[: cfg.max_workers],
            "max_workers": cfg.max_workers,
            "job_count": len(jobs),
            "jobs": [
                {
                    "job_id": j.job_id,
                    "suite": j.suite,
                    "model_host": j.model_host,
                    "arm": j.arm,
                    "row_kind": j.row_kind,
                    "depends_on_job_id": j.depends_on_job_id,
                    "batched_row_a2": j.batched_row_a2,
                    "custody_eval_argv": build_custody_eval_argv(j),
                }
                for j in jobs
            ],
        }
        print(json.dumps(plan, indent=2))
        return 0

    pool = ColabCavalryPool.from_single_account(
        state_root=args.state_root,
        session_names=session_names[: cfg.max_workers],
        gpu_tiers=gpu_tiers,
        keep_warm=args.keep_warm,
        warm_sessions=warm_sessions,
    )
    with pool:
        if args.builder_session:
            builder_name = args.builder_session.strip()
            builder_lease = next(
                (w for w in pool.leases if w.session_name == builder_name),
                None,
            )
            if builder_lease is None:
                builder_lease = ColabWorkerLease(
                    session_name=builder_name,
                    gpu_tier=gpu_tiers[0],
                    config_state_path=Path(args.state_root).resolve() / f"{builder_name}.sessions.json",
                    keep_warm=True,
                    reuse_existing=True,
                )
                builder_lease.provision()
            relay_artifact = stage_binary_relay_from_builder(
                builder_lease,
                Path(args.state_root).resolve() / "relay_staging",
            )
            fan_out_binary_relay_to_workers(
                pool.leases,
                relay_artifact,
                skip_sessions=(builder_name,),
            )

        records = dispatch_cavalry_campaign(cfg, pool.leases)

    summary_path = cfg.local_out_dir / cfg.campaign_id / "campaign_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_doc = {
        "campaign_id": cfg.campaign_id,
        "total_jobs": len(records),
        "completed": sum(1 for r in records if r.status == "completed"),
        "failed": sum(1 for r in records if r.status == "failed"),
        "skipped_upstream_failure": sum(1 for r in records if r.status == "skipped_upstream_failure"),
        "records": [
            {
                "job_id": r.job_id,
                "suite": r.suite,
                "model_host": r.model_host,
                "arm": r.arm,
                "worker_session": r.worker_session,
                "status": r.status,
                "local_aggregate_json": str(r.local_aggregate_json) if r.local_aggregate_json else None,
                "error": r.error,
            }
            for r in records
        ],
    }
    summary_path.write_text(json.dumps(summary_doc, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary_doc, indent=2))
    return 0 if summary_doc["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
