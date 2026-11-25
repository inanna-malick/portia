#!/usr/bin/env python3
"""Fast (<2s) SHA-256 provenance and structural integrity test for `docs/eval_data/three_act_220n/`."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = REPO_ROOT / "docs" / "eval_data" / "three_act_220n"
MANIFEST_PATH = ARCHIVE_DIR / "manifest_and_per_node_verdicts.json"


def _sha256_hex(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestThreeAct220NodeArchive(unittest.TestCase):
    def test_shipped_2b_and_4b_cartridges_match_manifest_sha256_and_220_verdicts(self) -> None:
        self.assertTrue(MANIFEST_PATH.is_file(), f"Missing {MANIFEST_PATH}")
        self.assertLess(MANIFEST_PATH.stat().st_size, 200_000)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

        self.assertEqual(manifest["schema"], "portia_three_act_220n_archive_v1")
        self.assertEqual(manifest["seed"], 254679215116566)
        self.assertEqual(manifest["episodes"], 36)
        self.assertEqual(manifest["nodes"], 220)
        self.assertEqual(len(manifest["per_node_verdicts"]), 220)

        m_2b = manifest["models"]["2B"]
        m_4b = manifest["models"]["4B"]
        m_08b = manifest["models"]["0.8B"]

        # Exact byte-for-byte SHA-256 verification of shipped 2B and 4B cartridges
        sha_2b = _sha256_hex(REPO_ROOT / m_2b["shipped_cartridge_relpath"])
        sha_4b = _sha256_hex(REPO_ROOT / m_4b["shipped_cartridge_relpath"])
        sha_08b = _sha256_hex(REPO_ROOT / m_08b["shipped_cartridge_relpath"])

        self.assertTrue(sha_2b.startswith("0cc3c645"))
        self.assertEqual(sha_2b, m_2b["evaluated_cartridge_sha256"])
        self.assertEqual(sha_2b, m_2b["shipped_cartridge_sha256"])
        self.assertTrue(m_2b["shipped_matches_evaluated_cartridge"])

        self.assertTrue(sha_4b.startswith("9cfd696f"))
        self.assertEqual(sha_4b, m_4b["evaluated_cartridge_sha256"])
        self.assertEqual(sha_4b, m_4b["shipped_cartridge_sha256"])
        self.assertTrue(m_4b["shipped_matches_evaluated_cartridge"])

        self.assertTrue(m_08b["evaluated_cartridge_sha256"].startswith("7220e336"))
        self.assertTrue(sha_08b.startswith("60f1c0ce"))
        self.assertEqual(sha_08b, m_08b["shipped_cartridge_sha256"])
        self.assertFalse(m_08b["shipped_matches_evaluated_cartridge"])
        self.assertIn("08b_r2", m_08b["provenance_note"])

        # Re-sum per-node verdicts and verify exact match to headline counts
        rows = manifest["per_node_verdicts"]
        self.assertEqual(sum(1 for r in rows if r["08b"]["base_pass"]), 6)
        self.assertEqual(sum(1 for r in rows if r["08b"]["patched_pass"]), 38)
        self.assertEqual(sum(1 for r in rows if r["2b"]["base_pass"]), 3)
        self.assertEqual(sum(1 for r in rows if r["2b"]["patched_pass"]), 61)
        self.assertEqual(sum(1 for r in rows if r["4b"]["base_pass"]), 0)
        self.assertEqual(sum(1 for r in rows if r["4b"]["patched_pass"]), 93)

        for key in ("0.8B", "2B", "4B"):
            m = manifest["models"][key]
            self.assertTrue((REPO_ROOT / m["archived_base_markdown"]).is_file())
            self.assertTrue((REPO_ROOT / m["archived_patched_markdown"]).is_file())


if __name__ == "__main__":
    unittest.main()
