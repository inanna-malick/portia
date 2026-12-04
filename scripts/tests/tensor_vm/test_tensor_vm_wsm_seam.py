"""Verify the WSM operator publishes the same tables as the Rust parity exporter."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tokenizers import Tokenizer, models

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.tensor_vm import export_parity_fixtures  # noqa: E402
from tests.tensor_vm.qwen_vocabulary import _qwen_1digit_vocab_pieces  # noqa: E402


class TestTensorVmWsmSeam(unittest.TestCase):
    def test_wsm_compiler_publishes_the_tables_used_for_python_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "parity_fixtures"
            export_parity_fixtures(arithmetic=reference)
            manifest = json.loads((reference / "arith_exact__qwen_1digit" / "manifest.json").read_text())
            pieces = _qwen_1digit_vocab_pieces()
            tokenizer = Tokenizer(models.WordLevel({piece: i for i, (piece, _) in enumerate(pieces)}))
            tokenizer.add_special_tokens([piece for piece, special in pieces if special])
            tokenizer.save(str(root / "tokenizer.json"))
            config = root / "config.json"
            config.write_text(json.dumps(manifest["config"]))
            binary = os.environ.get("PORTIA_WSM_BIN")
            command = [binary] if binary else ["cargo", "run", "--quiet", "-p", "portia-wsm", "--"]
            subprocess.run(
                [
                    *command, "compile-tensor-vm", "--tokenizer-json", root / "tokenizer.json",
                    "--config-json", config, "--out-bundle-dir", root / "bundle",
                ],
                check=True,
                cwd=REPO_ROOT,
            )
            tables = (root / "bundle/tables.safetensors").read_bytes()
            self.assertEqual(hashlib.sha256(tables).hexdigest(), manifest["tables_safetensors_sha256"])
