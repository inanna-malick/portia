"""Offline unit tests for the 300-shell Luna multilingual word-problem bank and validator."""

from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from .lexicon import SCHEMA_VERSION, build_shell_specs, verify_and_build_noun_triples
from .validate_and_prompt import validate_shell_template


class LunaWordShellsSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.specs = build_shell_specs(cls.repo_root)
        bank_path = (
            cls.repo_root
            / "crates/worlds/portia-worlds-extra/src/category/reduction/word_shells/luna_word_shells_v1.json"
        )
        cls.bank = json.loads(bank_path.read_text(encoding="utf-8"))

    def test_noun_triples_disjoint_from_examples_lexicon_and_gsm8k(self) -> None:
        fit_triples, dev_triples = verify_and_build_noun_triples(self.repo_root)
        self.assertEqual(len(fit_triples), 200)
        self.assertEqual(len(dev_triples), 100)
        fit_flat = {w for row in fit_triples for w in row}
        dev_flat = {w for row in dev_triples for w in row}
        self.assertTrue(fit_flat.isdisjoint(dev_flat))

    def test_embedded_300_shells_pass_all_structural_and_multilingual_invariants(self) -> None:
        self.assertEqual(self.bank["schema_version"], SCHEMA_VERSION)
        self.assertEqual(self.bank["total_shells"], 300)
        shells = self.bank["shells"]
        self.assertEqual(len(shells), 300)

        spec_by_id = {sp["shell_id"]: sp for sp in self.specs}
        seen_templates: set[str] = set()
        for row in shells:
            sid = row["shell_id"]
            self.assertIn(sid, spec_by_id)
            errs = validate_shell_template(spec_by_id[sid], row["template"])
            self.assertEqual(errs, [], f"Shell {sid} failed validation: {errs}")
            norm = row["template"].strip().lower()
            self.assertNotIn(norm, seen_templates, f"Duplicate template on {sid}")
            seen_templates.add(norm)

        self.assertEqual(
            Counter(r["partition"] for r in shells),
            {"calibration_fit": 200, "internal_dev": 100},
        )
        self.assertEqual(
            Counter(r["language"] for r in shells),
            {"en": 120, "es": 40, "fr": 35, "de": 35, "ja": 35, "zh": 35},
        )

    def test_validator_catches_foreign_markers_missing_equal_division_and_ordinals(self) -> None:
        fr_div = {
            "shell_id": "test_fr",
            "partition": "internal_dev",
            "language": "fr",
            "framing": "classic_school_problem",
            "dag_shape": "mul_add_div",
            "has_distractor": False,
            "noun_triple": ["pyxides", "crinoids", "templates"],
        }
        self.assertTrue(
            validate_shell_template(
                fr_div,
                "Problema: {A} pyxides ont {B} crinoïdes par pyxide plus {C}, répartis également en {D} cartons. Combien ?",
            )
        )
        self.assertTrue(
            validate_shell_template(
                fr_div,
                "Problème : {A} pyxides ont {B} crinoïdes par pyxide plus {C}, mis dans {D} cartons identiques. Combien ?",
            )
        )
        self.assertEqual(
            validate_shell_template(
                fr_div,
                "Problème : {A} pyxides ont {B} crinoïdes par pyxide plus {C}, répartis également dans {D} cartons. Combien par carton ?",
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
