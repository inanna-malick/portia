from __future__ import annotations

from .. import bench_driver as _pkg
from . import (
    ColabCavalryError,
    DEFAULT_REMOTE_CUSTODY_VAULT,
    DEFAULT_REMOTE_PORTIA_DIR,
    MAX_CONCURRENT_COLAB_SESSIONS,
    Mapping,
    Path,
    dataclass,
    field,
    re,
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

OPTIONAL_AGGREGATE_REPORT_KEYS: frozenset[str] = frozenset(
    {
        "unattested_external_import",
        "dataset_sha256",
        "transcript_sha256",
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
    if not s or s != value or "/" in s or "\\" in s or s in (".", "..") or not _pkg._SAFE_SLUG_RE.match(s):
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
    if s not in _pkg.WSM_SUITES:
        raise ValueError(f"Unsupported WSM suite {raw!r}; expected one of {_pkg.WSM_SUITES}")
    return s


def normalize_model_host(raw: str) -> str:
    m = str(raw).strip()
    by_lower = {canon.lower(): canon for canon in _pkg.WSM_MODEL_HOSTS}
    if m.lower() in by_lower:
        return by_lower[m.lower()]
    raise ValueError(f"Unsupported WSM model host {raw!r}; expected one of {_pkg.WSM_MODEL_HOSTS}")


def normalize_arm_name(raw: str) -> str:
    a = str(raw).strip().lower().replace("-", "_")
    if a not in _pkg.WSM_ARMS:
        raise ValueError(f"Unsupported WSM arm {raw!r}; expected one of {_pkg.WSM_ARMS}")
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
        _pkg._validate_safe_slug("campaign_id", self.campaign_id)
        if not 1 <= int(self.max_workers) <= _pkg.MAX_CONCURRENT_COLAB_SESSIONS:
            raise _pkg.SingleAccountPolicyError(
                f"BenchmarkCampaignConfig.max_workers must be in 1..={_pkg.MAX_CONCURRENT_COLAB_SESSIONS}, got {self.max_workers}"
            )
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if not self.suites:
            raise ValueError("suites must be non-empty")
        if not self.models:
            raise ValueError("models must be non-empty")
        if not self.arms:
            raise ValueError("arms must be non-empty")
        object.__setattr__(self, "suites", tuple(dict.fromkeys(_pkg.normalize_suite_name(s) for s in self.suites)))
        object.__setattr__(self, "models", tuple(dict.fromkeys(_pkg.normalize_model_host(m) for m in self.models)))
        object.__setattr__(self, "arms", tuple(dict.fromkeys(_pkg.normalize_arm_name(a) for a in self.arms)))
        object.__setattr__(self, "local_out_dir", _pkg.Path(self.local_out_dir).expanduser().resolve())


def _resolve_remote_checkpoint_dir(cfg: BenchmarkCampaignConfig, suite: str, model_host: str, arm: str) -> str:
    mslug = _pkg.model_host_slug(model_host)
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
    mslug = _pkg.model_host_slug(model_host)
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
            mslug = _pkg.model_host_slug(model_host)
            group_custody = f"{remote_custody_base}/{suite}__{mslug}"
            stock_job_id = f"{suite}__{mslug}__stock" if has_stock else None

            for arm in ordered_arms:
                job_id = f"{suite}__{mslug}__{arm}"
                row_kind = _pkg.ARM_TO_ROW_KIND[arm]
                is_stock = arm == "stock"
                depends_on = None if is_stock else stock_job_id
                save_verdicts = "verdicts/stock.json" if is_stock else None
                controls = () if (is_stock or not has_stock) else ("stock=verdicts/stock.json",)

                is_a2 = arm == "portia_row_a2_tensor_vm"
                use_batched_a2 = is_a2 and cfg.batched_row_a2
                vm_dir = _pkg._resolve_remote_tensor_vm_dir(cfg, suite, model_host) if is_a2 else None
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
                    f"row_a2_batched/{arm}/{_pkg._default_row_a2_predictions_filename(suite)}"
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
                    _pkg.BenchmarkJobSpec(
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
                        remote_checkpoint_dir=_pkg._resolve_remote_checkpoint_dir(cfg, suite, model_host, arm),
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
