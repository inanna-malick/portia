from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.request
import urllib.response

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from wsm_notebooks import (
    AUDIT_SPOT_CHECK_K,
    QUICK_SPOT_CHECK_K,
    ReleaseAssetVerificationError,
    SpotCheckVerificationError,
    TeacherForcedRowReceipt,
    compress_zstd_bytes,
    fetch_verified_github_release_cartridge,
    min_samples_for_inflation_detection,
    render_cell1_spot_check_snippet,
    resolve_vanilla_hf_eos_token_ids,
    run_deepswe_spot_check,
    run_random_seed_spot_check,
    score_token_logit_deltas,
    verify_calibration_five_gram_disjointness,
    write_sha256sums,
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _DummyModule:
    def __init__(self, *, with_hook: bool = False) -> None:
        self._forward_hooks: dict[int, object] = {0: object()} if with_hook else {}
        self._forward_pre_hooks: dict[int, object] = {}
        self._backward_hooks: dict[int, object] = {}
        self.config = type("Cfg", (), {"auto_map": None, "custom_logits_processor": False})()

    def modules(self) -> list[_DummyModule]:
        return [self]


def _make_synthetic_bundle(
    root: Path,
    n_items: int = 1319,
    corrupt_indices: set[int] | None = None,
    use_zstd: bool = False,
) -> Path:
    corrupt = corrupt_indices or set()
    bundle = root / ("gsm_bundle_zst" if use_zstd else "gsm_bundle")
    bundle.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx in range(n_items):
        item_id = f"gsm:test:{idx}"
        prompt = f"Question: Compute {idx} + 2.\nAnswer:"
        recorded_resp = f"Step: {idx} + 2 = {idx + 2}\n#### {idx + 2}"
        if idx in corrupt:
            recorded_resp = "Step: fabricated\n#### 999999"
        row = {
            "suite": "gsm_test",
            "arm_slug": "portia_row_a1_safetensors",
            "item_index": idx,
            "item_id": item_id,
            "item_id_sha256": _sha256(item_id),
            "stratum": "gsm_test",
            "prompt": prompt,
            "response_text": recorded_resp,
            "response_sha256": _sha256(recorded_resp),
            "passed": True,
            "finish_kind": "stop",
            "emitted_tokens": 12,
            "max_new_tokens": 320,
            "stop_delimiters": ["\n\n"],
        }
        lines.append(json.dumps(row))
    raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    fname = "eval_transcript.jsonl.zst" if use_zstd else "eval_transcript.jsonl"
    disk_bytes = compress_zstd_bytes(raw_bytes) if use_zstd else raw_bytes
    (bundle / fname).write_bytes(disk_bytes)
    agg = {
        "suite": "gsm_test",
        "row_kind": "row_a1_static_checkpoint",
        "arm_slug": "portia_row_a1_safetensors",
        "expected_item_count": n_items,
        "observed_item_count": n_items,
        "primary_score_pct": 100.0,
        "strata_scores_pct": {"gsm_test": 100.0},
        "paired_comparisons": [],
        "elapsed_gpu_seconds": 12.0,
        "transcript_sha256": hashlib.sha256(disk_bytes).hexdigest(),
    }
    (bundle / "aggregate.json").write_text(json.dumps(agg), encoding="utf-8")
    write_sha256sums(bundle, [fname, "aggregate.json"])
    return bundle


class _MockReleaseHandler(urllib.request.BaseHandler):
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def https_open(self, req: urllib.request.Request) -> urllib.response.addinfourl:
        return urllib.response.addinfourl(io.BytesIO(self._payload), {}, req.full_url, 200)  # type: ignore[arg-type]


def _offline_opener(payload: bytes) -> urllib.request.OpenerDirector:
    opener = urllib.request.OpenerDirector()
    opener.add_handler(_MockReleaseHandler(payload))
    return opener


class TestCell1SpotChecker(unittest.TestCase):
    def test_valid_bundle_passes_quick_16_and_audit_87_with_zero_hooks(self) -> None:
        self.assertEqual(min_samples_for_inflation_detection(1319, 0.05, 0.99), AUDIT_SPOT_CHECK_K)
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(Path(tmp), n_items=1319)
            clean_model = _DummyModule(with_hook=False)

            def honest_gen(row: dict[str, object]) -> str:
                idx = int(row["item_index"])  # type: ignore[arg-type]
                return f"Step: {idx} + 2 = {idx + 2}\n#### {idx + 2}"

            r16 = run_random_seed_spot_check(
                bundle / "eval_transcript.jsonl",
                sha256sums_path=bundle / "SHA256SUMS",
                aggregate_report_path=bundle / "aggregate.json",
                model=clean_model,
                generate_fn=honest_gen,
                seed=42,
                k=QUICK_SPOT_CHECK_K,
            )
            self.assertEqual(r16.matched_count, 16)
            self.assertEqual(r16.recursive_hook_count, 0)

            r87 = run_random_seed_spot_check(
                bundle / "eval_transcript.jsonl",
                sha256sums_path=bundle / "SHA256SUMS",
                aggregate_report_path=bundle / "aggregate.json",
                model=clean_model,
                generate_fn=honest_gen,
                seed=20261128,
                k=AUDIT_SPOT_CHECK_K,
            )
            self.assertEqual(r87.matched_count, 87)

    def test_zstd_in_repo_transcript_and_t4_tiebreak_custody_pass_while_cherrypick_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(Path(tmp), n_items=128, use_zstd=True)

            # Simulate T4 1-ULP tie-break at token 99 (delta_logit = 0.031 <= 0.125) causing surface wording
            # difference while reaching the identical H=0 math answer!
            def t4_tf_scorer(_row: dict[str, object]) -> TeacherForcedRowReceipt:
                argmax_l = [10.0] * 100
                comm_l = [10.0] * 99 + [9.969]
                return score_token_logit_deltas(argmax_l, comm_l)

            def t4_live_gen(row: dict[str, object]) -> str:
                idx = int(row["item_index"])  # type: ignore[arg-type]
                return f"Calculation on T4: {idx} plus 2 equals {idx + 2}\n#### {idx + 2}"

            def gsm_grader(row: dict[str, object], text: str) -> bool:
                idx = int(row["item_index"])  # type: ignore[arg-type]
                return text.strip().endswith(f"#### {idx + 2}")

            rec = run_random_seed_spot_check(
                bundle / "eval_transcript.jsonl.zst",
                sha256sums_path=bundle / "SHA256SUMS",
                aggregate_report_path=bundle / "aggregate.json",
                model=_DummyModule(),
                teacher_forced_fn=t4_tf_scorer,
                generate_fn=t4_live_gen,
                grade_fn=gsm_grader,
                seed=7,
                k=16,
            )
            self.assertEqual(rec.gate_a_verified_count, 16)
            self.assertEqual(rec.committed_pass_count, 16)
            self.assertEqual(rec.live_pass_count, 16)

            # Non-greedy temp > 0 cherry-picking spikes delta_logit -> 3.4 and fails Gate A cold!
            def cherrypick_tf_scorer(_row: dict[str, object]) -> TeacherForcedRowReceipt:
                return score_token_logit_deltas([10.0] * 20, [10.0] * 19 + [6.6])

            with self.assertRaisesRegex(SpotCheckVerificationError, "Gate-A logit custody failed"):
                run_random_seed_spot_check(
                    bundle / "eval_transcript.jsonl.zst",
                    sha256sums_path=bundle / "SHA256SUMS",
                    model=_DummyModule(),
                    teacher_forced_fn=cherrypick_tf_scorer,
                    seed=7,
                    k=8,
                )

    def test_tampered_transcript_and_five_percent_inflation_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(Path(tmp), n_items=64)
            t_path = bundle / "eval_transcript.jsonl"
            t_path.write_text(t_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SpotCheckVerificationError, "SHA-256 mismatch"):
                run_random_seed_spot_check(
                    t_path,
                    sha256sums_path=bundle / "SHA256SUMS",
                    model=_DummyModule(),
                    generate_fn=lambda r: str(r["response_text"]),
                    seed=7,
                    k=16,
                )

            corrupt_66 = set(range(0, 1319, 20))
            bundle_bad = _make_synthetic_bundle(Path(tmp), n_items=1319, corrupt_indices=corrupt_66)
            with self.assertRaisesRegex(SpotCheckVerificationError, "Spot-check failed"):
                run_random_seed_spot_check(
                    bundle_bad / "eval_transcript.jsonl",
                    sha256sums_path=bundle_bad / "SHA256SUMS",
                    aggregate_report_path=bundle_bad / "aggregate.json",
                    model=_DummyModule(),
                    generate_fn=lambda r: f"Step: {int(r['item_index'])} + 2 = {int(r['item_index']) + 2}\n#### {int(r['item_index']) + 2}",  # type: ignore[arg-type]
                    seed=99,
                    k=AUDIT_SPOT_CHECK_K,
                )

    def test_five_gram_jaccard_and_github_release_cartridge_fetch(self) -> None:
        cal_clean = [
            "The Amazon basin drains roughly seven million square kilometers across South America.",
            "Bronze Age metallurgy alloyed tin and copper to cast durable agricultural tools.",
        ]
        eval_math = [
            "Find all positive integers n such that n squared plus 3n divides 28.",
            "Compute the determinant of the 3x3 Vandermonde matrix with nodes 1, 2, 5.",
        ]
        leak_ok = verify_calibration_five_gram_disjointness(cal_clean, eval_math, seed=0)
        self.assertEqual(leak_ok.exact_overlap_count, 0)
        self.assertEqual(leak_ok.max_five_gram_jaccard, 0.0)
        self.assertEqual(len(leak_ok.sampled_calibration_examples), 2)

        with self.assertRaisesRegex(RuntimeError, "5-gram Jaccard"):
            verify_calibration_five_gram_disjointness(
                ["Find all positive integers n such that n squared plus 3n divides 40."],
                eval_math,
                max_allowed_jaccard=0.30,
            )

        with tempfile.TemporaryDirectory() as tmp:
            cart_bytes = b'{"cartridge":"v4_compact_99kb"}'
            good_sha = hashlib.sha256(cart_bytes).hexdigest()
            opener = _offline_opener(cart_bytes)
            out = fetch_verified_github_release_cartridge(
                repo="inanna-malick/portia",
                tag="v0.1.0",
                bundle_filename="tf_math_q17b_delta.safetensors",
                dest_dir=tmp,
                expected_sha256=good_sha,
                opener=opener,
            )
            self.assertEqual(out.read_bytes(), cart_bytes)
            with self.assertRaisesRegex(ReleaseAssetVerificationError, "SHA-256 mismatch"):
                fetch_verified_github_release_cartridge(
                    repo="inanna-malick/portia",
                    tag="v0.1.0",
                    bundle_filename="tampered.safetensors",
                    dest_dir=tmp,
                    expected_sha256="0" * 64,
                    opener=opener,
                )

    def test_stratified_deepswe_spot_check_and_protected_tests_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            outcomes = [(True, True), (False, True), (False, False), (True, False)] * 5
            for i, (p0, p1) in enumerate(outcomes):
                a0 = f"--- a/src/m{i}.py\n+++ b/src/m{i}.py\n@@ -1 +1 @@\n-x=0\n+x=1\n"
                a1 = f"--- a/src/m{i}.py\n+++ b/src/m{i}.py\n@@ -1 +1 @@\n-x=0\n+x=2\n"
                rows.append(
                    json.dumps(
                        {
                            "task_id": f"repo__task-{i}",
                            "arm0_patch": a0,
                            "arm0_patch_sha256": _sha256(a0),
                            "arm0_passed": p0,
                            "arm1_patch": a1,
                            "arm1_patch_sha256": _sha256(a1),
                            "arm1_passed": p1,
                        }
                    )
                )
            b_path = root / "deepswe_bundle.jsonl.zst"
            b_path.write_bytes(compress_zstd_bytes(("\n".join(rows) + "\n").encode("utf-8")))
            sums = write_sha256sums(root, ["deepswe_bundle.jsonl.zst"])

            receipt = run_deepswe_spot_check(
                b_path,
                sha256sums_path=sums,
                seed=11,
                k=8,
                container_grade_pair_fn=lambda r: (bool(r["arm0_passed"]), bool(r["arm1_passed"])),
                teacher_forced_arm1_fn=lambda _r: score_token_logit_deltas([8.0] * 16, [8.0] * 16),
            )
            self.assertEqual(receipt.contingency.total_tasks, 20)
            self.assertEqual(receipt.contingency.n_01_flipped_pass, 5)
            self.assertEqual(receipt.contingency.n_10_regressed, 5)
            self.assertEqual(receipt.gate_a_verified_count, 8)

            # Touching tests/ in exported model.patch must fail immediately
            bad_patch = "--- a/tests/test_core.py\n+++ b/tests/test_core.py\n@@ -1 +1 @@\n-assert False\n+assert True\n"
            bad_row = json.dumps(
                {
                    "task_id": "repo__tampered",
                    "arm0_patch": "",
                    "arm0_patch_sha256": _sha256(""),
                    "arm0_passed": False,
                    "arm1_patch": bad_patch,
                    "arm1_patch_sha256": _sha256(bad_patch),
                    "arm1_passed": True,
                }
            )
            bad_path = root / "bad_deepswe.jsonl"
            bad_path.write_text(bad_row + "\n", encoding="utf-8")
            with self.assertRaisesRegex(SpotCheckVerificationError, "protected test directory"):
                run_deepswe_spot_check(
                    bad_path,
                    seed=1,
                    k=1,
                    container_grade_pair_fn=lambda _r: (False, True),
                )

    def test_registered_forward_hook_and_unk_eos_fallback_are_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = _make_synthetic_bundle(Path(tmp), n_items=32)
            hooked_model = _DummyModule(with_hook=True)
            with self.assertRaisesRegex(SpotCheckVerificationError, "registered PyTorch hooks"):
                run_random_seed_spot_check(
                    bundle / "eval_transcript.jsonl",
                    model=hooked_model,
                    generate_fn=lambda r: str(r["response_text"]),
                    seed=1,
                    k=8,
                )

            ckpt = Path(tmp) / "phi4_ckpt"
            ckpt.mkdir()
            (ckpt / "generation_config.json").write_text(
                json.dumps({"eos_token_id": [200020, 199999]}), encoding="utf-8"
            )
            fake_tok = type(
                "FakeTok", (), {"unk_token_id": 199999, "eos_token_id": 199999, "__len__": lambda self: 200064}
            )()
            self.assertEqual(resolve_vanilla_hf_eos_token_ids(ckpt, fake_tok), [200020])

            snippet = render_cell1_spot_check_snippet("bundles/gsm_test", "Qwen/Qwen3-1.7B-Base")
            self.assertNotIn("/" + "home/", snippet)
            self.assertNotIn("/" + "srv/", snippet)


if __name__ == "__main__":
    unittest.main()
