from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from wsm_notebooks import (
    AUDIT_SPOT_CHECK_K,
    QUICK_SPOT_CHECK_K,
    SpotCheckVerificationError,
    min_samples_for_inflation_detection,
    render_cell1_spot_check_snippet,
    resolve_vanilla_hf_eos_token_ids,
    run_random_seed_spot_check,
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


def _make_synthetic_bundle(root: Path, n_items: int = 1319, corrupt_indices: set[int] | None = None) -> Path:
    corrupt = corrupt_indices or set()
    bundle = root / "gsm_bundle"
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
    transcript_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    (bundle / "eval_transcript.jsonl").write_bytes(transcript_bytes)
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
        "transcript_sha256": hashlib.sha256(transcript_bytes).hexdigest(),
    }
    (bundle / "aggregate.json").write_text(json.dumps(agg), encoding="utf-8")
    write_sha256sums(bundle, ["eval_transcript.jsonl", "aggregate.json"])
    return bundle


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

    def test_tampered_transcript_fails_sha256sums(self) -> None:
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

    def test_five_percent_inflated_transcript_caught_by_k87_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corrupt_66 = set(range(0, 1319, 20))  # 66 / 1319 == 5.004%
            bundle = _make_synthetic_bundle(Path(tmp), n_items=1319, corrupt_indices=corrupt_66)

            def true_model_gen(row: dict[str, object]) -> str:
                idx = int(row["item_index"])  # type: ignore[arg-type]
                return f"Step: {idx} + 2 = {idx + 2}\n#### {idx + 2}"

            with self.assertRaisesRegex(SpotCheckVerificationError, "Spot-check failed"):
                run_random_seed_spot_check(
                    bundle / "eval_transcript.jsonl",
                    sha256sums_path=bundle / "SHA256SUMS",
                    aggregate_report_path=bundle / "aggregate.json",
                    model=_DummyModule(),
                    generate_fn=true_model_gen,
                    seed=99,
                    k=AUDIT_SPOT_CHECK_K,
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
            fake_tok = type("FakeTok", (), {"unk_token_id": 199999, "eos_token_id": 199999, "__len__": lambda self: 200064})()
            self.assertEqual(resolve_vanilla_hf_eos_token_ids(ckpt, fake_tok), [200020])

            snippet = render_cell1_spot_check_snippet("bundles/gsm_test", "Qwen/Qwen3-1.7B-Base")
            self.assertNotIn("/" + "home/", snippet)
            self.assertNotIn("/" + "srv/", snippet)


if __name__ == "__main__":
    unittest.main()
