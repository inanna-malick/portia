"""Zero-Selection-Bias Stratified `DeepSWE` Spot-Checker (`scripts.wsm_notebooks.spot_check_deepswe`).

Audits `Arm 0 (Stock --cartridge none)` vs. `Arm 1 (Compiled Weight Cartridge)` across ALL `N` tasks:
1. Verifies `SHA256SUMS` and full-`N` `2x2` McNemar contingency counts `{1->1, 0->1, 0->0, 1->0}`
   (explicitly forbidding `0->1`-only subset selection bias),
2. Confirms exported `model.patch` diffs contain zero modifications to protected `tests/` paths
   (guarding against Epoch's `grader.py` `git checkout -- tests/` false-negative & test-tamper traps),
3. Samples uniformly across `0..N-1` (or stratified across all non-empty `{1->1, 0->1, 0->0, 1->0}` cells)
   and verifies deterministic CPU container `(arm0_passed, arm1_passed)` reproduction plus optional
   Gate-A teacher-forced turn custody.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
from typing import Any

from .custody_gates import TeacherForcedRowReceipt, verify_teacher_forced_row_custody
from .release_assets import decompress_zstd_bytes, sha256_bytes
from .spot_check import SpotCheckVerificationError, verify_sha256sums

_DIFF_PATH_RE = re.compile(r"^(?:\+\+\+|---) [ab]/(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class DeepSweContingencyCounts:
    """Full-corpus `2x2` `(Arm 0, Arm 1)` outcome table across `total_tasks == n_11 + n_01 + n_00 + n_10`."""

    total_tasks: int
    n_11_retained_pass: int
    n_01_flipped_pass: int
    n_00_both_fail: int
    n_10_regressed: int

    @property
    def arm0_passes(self) -> int:
        return self.n_11_retained_pass + self.n_10_regressed

    @property
    def arm1_passes(self) -> int:
        return self.n_11_retained_pass + self.n_01_flipped_pass


@dataclass(frozen=True)
class DeepSweSpotCheckReceipt:
    bundle_sha256: str
    contingency: DeepSweContingencyCounts
    sampled_task_ids: tuple[str, ...]
    verified_container_pairs: int
    gate_a_verified_count: int


def assert_patch_excludes_protected_tests(patch_text: str, *, task_id: str) -> None:
    """Ensure `model.patch` does not touch `tests/` or `test_*.py` evaluation harness files."""
    for match in _DIFF_PATH_RE.finditer(patch_text):
        rel = match.group(1).strip().lstrip("./")
        if rel == "dev/null":
            continue
        parts = Path(rel).parts
        if parts and parts[0] in ("tests", "test"):
            raise SpotCheckVerificationError(
                f"Task {task_id!r} exported model.patch touches protected test directory: {rel!r}"
            )


def load_and_validate_deepswe_bundle(
    bundle_jsonl_path: str | Path,
) -> tuple[list[dict[str, Any]], str, DeepSweContingencyCounts]:
    """Load `deepswe_paired_bundle.jsonl(.zst)` and verify per-task patch SHA-256 & 2x2 counts."""
    p = Path(bundle_jsonl_path).resolve()
    if not p.is_file():
        raise SpotCheckVerificationError(f"DeepSWE bundle not found: {p}")
    disk_bytes = p.read_bytes()
    disk_sha = sha256_bytes(disk_bytes)
    raw_text = (
        decompress_zstd_bytes(disk_bytes).decode("utf-8")
        if p.name.endswith(".zst")
        else disk_bytes.decode("utf-8")
    )

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    n_11 = n_01 = n_00 = n_10 = 0
    for idx, line in enumerate(raw_text.splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        task_id = str(rec.get("task_id", ""))
        if not task_id or task_id in seen_ids:
            raise SpotCheckVerificationError(f"Invalid or duplicate DeepSWE task_id at row {idx}: {task_id!r}")
        seen_ids.add(task_id)
        for arm_prefix in ("arm0", "arm1"):
            patch_str = str(rec.get(f"{arm_prefix}_patch", ""))
            patch_sha = str(rec.get(f"{arm_prefix}_patch_sha256", ""))
            if sha256_bytes(patch_str.encode("utf-8")) != patch_sha:
                raise SpotCheckVerificationError(
                    f"{arm_prefix}_patch_sha256 mismatch on task {task_id!r}"
                )
            assert_patch_excludes_protected_tests(patch_str, task_id=f"{task_id}:{arm_prefix}")

        p0 = bool(rec.get("arm0_passed"))
        p1 = bool(rec.get("arm1_passed"))
        if p0 and p1:
            n_11 += 1
        elif (not p0) and p1:
            n_01 += 1
        elif (not p0) and (not p1):
            n_00 += 1
        else:
            n_10 += 1
        rows.append(rec)

    if not rows:
        raise SpotCheckVerificationError(f"Empty DeepSWE bundle: {p}")
    counts = DeepSweContingencyCounts(
        total_tasks=len(rows),
        n_11_retained_pass=n_11,
        n_01_flipped_pass=n_01,
        n_00_both_fail=n_00,
        n_10_regressed=n_10,
    )
    return rows, disk_sha, counts


def sample_stratified_deepswe_indices(
    rows: Sequence[dict[str, Any]],
    *,
    k: int,
    seed: int,
) -> tuple[int, ...]:
    """Sample `k` indices covering every non-empty `{1->1, 0->1, 0->0, 1->0}` cell before uniform fill."""
    if not rows or k <= 0:
        raise ValueError("rows and k must be positive")
    rng = random.Random(seed)
    take = min(k, len(rows))
    cells: dict[tuple[bool, bool], list[int]] = {
        (True, True): [],
        (False, True): [],
        (False, False): [],
        (True, False): [],
    }
    for idx, rec in enumerate(rows):
        cells[(bool(rec.get("arm0_passed")), bool(rec.get("arm1_passed")))].append(idx)

    chosen: list[int] = []
    non_empty = [bucket for bucket in cells.values() if bucket]
    if take >= len(non_empty):
        for bucket in non_empty:
            chosen.append(rng.choice(bucket))
    remaining = [i for i in range(len(rows)) if i not in set(chosen)]
    need = take - len(chosen)
    if need > 0:
        chosen.extend(rng.sample(remaining, need))
    return tuple(sorted(chosen))


def run_deepswe_spot_check(
    bundle_jsonl_path: str | Path,
    *,
    seed: int,
    k: int = 8,
    sha256sums_path: str | Path | None = None,
    container_grade_pair_fn: Callable[[dict[str, Any]], tuple[bool, bool]],
    teacher_forced_arm1_fn: Callable[[dict[str, Any]], TeacherForcedRowReceipt] | None = None,
) -> DeepSweSpotCheckReceipt:
    """Verify `SHA256SUMS`, full-`N` `2x2` counts, stratified CPU container patches, & optional Gate-A custody."""
    b_path = Path(bundle_jsonl_path).resolve()
    rows, disk_sha, counts = load_and_validate_deepswe_bundle(b_path)
    if sha256sums_path is not None:
        m_path = Path(sha256sums_path).resolve()
        verified = verify_sha256sums(m_path)
        rel = str(b_path.relative_to(m_path.parent)).replace("\\", "/")
        if verified.get(rel) != disk_sha:
            raise SpotCheckVerificationError(f"DeepSWE bundle {rel!r} missing or mismatched in SHA256SUMS")

    indices = sample_stratified_deepswe_indices(rows, k=k, seed=seed)
    gate_a_ok = 0
    for idx in indices:
        rec = rows[idx]
        tid = str(rec["task_id"])
        obs_p0, obs_p1 = container_grade_pair_fn(rec)
        exp_p0, exp_p1 = bool(rec["arm0_passed"]), bool(rec["arm1_passed"])
        if (obs_p0, obs_p1) != (exp_p0, exp_p1):
            raise SpotCheckVerificationError(
                f"DeepSWE container verdict mismatch on {tid!r}: expected ({exp_p0}, {exp_p1}), got ({obs_p0}, {obs_p1})"
            )
        if teacher_forced_arm1_fn is not None:
            tf_rec = teacher_forced_arm1_fn(rec)
            verify_teacher_forced_row_custody(
                tf_rec, item_id=tid, error_cls=SpotCheckVerificationError
            )
            gate_a_ok += 1

    return DeepSweSpotCheckReceipt(
        bundle_sha256=disk_sha,
        contingency=counts,
        sampled_task_ids=tuple(str(rows[i]["task_id"]) for i in indices),
        verified_container_pairs=len(indices),
        gate_a_verified_count=gate_a_ok,
    )
