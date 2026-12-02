"""Release admission, exact placement custody and replay at the Python worker boundary."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from inkling_worker.batching.http_daemon.dispatch import _RequestDispatch
from inkling_worker.kv_snapshots import compute_token_pair_prefix_sha256
from inkling_worker.sidecar_banks import VisitStepSidecarBank
from worker_common.banks import bind_replay_prefix, require_dynamic_mountable
from worker_common.checkpoint.verified_banks import inspect_bank_release, inspect_recorded_qwen_banks


class VerifiedBankReleaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.checkpoint = Path(self.tmp.name)
        self.path = self.checkpoint / "bank.json"
        self.release = {
            "protocol": "inkling_exo", "mode": "release_sealed", "compute_dtype": "bfloat16",
            "steered_banks": [], "declared_base_passthrough_banks": ["Base", "OrientTrunk"],
            "replay_sha256": "e" * 64,
        }
        self.raw = {"bank_release": self.release, "compilation": {"mode": "release_sealed"},
                    "widened_slots": 0, "base_intermediate_size": 8, "banks": {}}

    def test_resident_register_requires_a_verified_shutter_at_every_mount(self):
        from worker_common.checkpoint.verified_banks import require_recurrent_release
        host = {"pin_executable_sha256": "c" * 64, "slots": [{"address": 0}]}
        config = self.checkpoint / "config.json"
        config.write_text(json.dumps({"portia_recurrent_host": host}))
        for raw in (None, {}, self.raw):
            with self.assertRaises(ValueError):
                require_recurrent_release(raw, self.checkpoint)
        self.release.update(installed_substrate={"recurrent_host": host}, recurrent_shutters={"request_sha256": "d" * 64})
        self.assertEqual(require_recurrent_release(self.raw, self.checkpoint), host)
        with self.assertRaises(ValueError):
            require_recurrent_release(self.raw, self.checkpoint, SimpleNamespace(portia_recurrent_host={"pin_executable_sha256": "0"*64}))
        config.write_text("{}")
        with self.assertRaises(ValueError):
            require_recurrent_release(self.raw, self.checkpoint)

    def stage(self):
        data = json.dumps(self.raw).encode()
        self.path.write_bytes(data)
        self.sha = hashlib.sha256(data).hexdigest()
        return {"bank_release_sha256": self.release["replay_sha256"], "provenance": {"cartridge_sha256": self.sha}}

    def inspect(self, fingerprint):
        result = SimpleNamespace(returncode=0, stdout=json.dumps(fingerprint), stderr="")
        with patch("worker_common.checkpoint.verified_banks.resolve_portia_cli_binary", return_value="cli"), \
             patch("worker_common.checkpoint.verified_banks.subprocess.run", return_value=result) as run:
            witness = inspect_bank_release(self.raw, self.checkpoint, self.path, self.sha, inkling=True, compute_dtype="bfloat16")
            self.args = run.call_args.args[0]
        return witness

    def test_proof_covers_the_exact_dynamic_candidate_and_replay(self):
        self.raw["placement_study"] = "static_writer"
        fp = self.stage()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "operator-pinned"):
                self.inspect(fp)
        proof_sha = "a" * 64
        proof = {"use": "verified_placement", "candidate_sha256": self.sha, "confirmation_sha256": proof_sha,
                 "mount": {"kind": "dynamic_banks", "banks": [], "replay_sha256": self.release["replay_sha256"]}}
        fp["placement_custody"] = proof
        with patch.dict(os.environ, {"PORTIA_PLACEMENT_EVIDENCE_PATH": "confirmation", "PORTIA_PLACEMENT_EVIDENCE_SHA256": proof_sha}, clear=True):
            witness = self.inspect(fp)
            self.assertEqual(self.args[-4:], ["--placement-evidence", "confirmation", "--placement-evidence-sha256", proof_sha])
            self.assertEqual("Base", witness.resolve("OrientTrunk", {}))
            with self.assertRaises(ValueError):
                witness.resolve("ThinkingStance", {})
            with self.assertRaisesRegex(ValueError, "different manifest"):
                require_dynamic_mountable(dict(self.raw), witness)
            for field, bad in (("kind", "permanent_static"), ("replay_sha256", "d" * 64), ("banks", ["OrientTrunk"])):
                with patch.dict(proof["mount"], {field: bad}), self.assertRaisesRegex(ValueError, "Physical confirmation"):
                    self.inspect(fp)

    def test_stale_cli_and_in_memory_replacement_fail_closed(self):
        fp = self.stage()
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.inspect({"provenance": fp["provenance"]})
        self.raw["widened_slots"] = 1
        with self.assertRaisesRegex(ValueError, "In-memory"):
            self.inspect(fp)

    def test_wind_tunnel_and_remote_release_identity(self):
        self.release["mode"] = self.raw["compilation"]["mode"] = "wind_tunnel_rapid"
        fp = self.stage()
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "explicit diagnostic"):
            self.inspect(fp)
        with patch.dict(os.environ, {"PORTIA_ALLOW_WIND_TUNNEL": "1"}, clear=True):
            witness = self.inspect(fp)
        self.assertFalse("--placement-evidence" in self.args)
        self.release["mode"] = self.raw["compilation"]["mode"] = "release_sealed"
        witness = self.inspect(self.stage())
        # The Rust fingerprint is stubbed here to isolate worker protocol behavior.
        bank = VisitStepSidecarBank.from_cartridge_manifest(self.raw, d_model=1, base_m=8, verified_release=witness)
        self.assertTrue(bank.is_mounted)
        self.assertEqual(bank.resolve_bank_key("OrientTrunk"), "Base")
        pairs = [("Base", 7), ("Base", 9)]
        raw_digest = hashlib.sha256(b"Base\t7\nBase\t9\n").hexdigest()
        self.assertEqual(compute_token_pair_prefix_sha256(pairs, witness), bind_replay_prefix(raw_digest, witness))
        self.assertNotEqual(compute_token_pair_prefix_sha256(pairs, witness), compute_token_pair_prefix_sha256(pairs[::-1], witness))
        daemon = _RequestDispatch()
        daemon.engine = SimpleNamespace(sidecar_bank=bank)
        daemon._verify_bank_release({"op": "prefill", "_expected_bank_release": witness.replay_sha256})
        with self.assertRaisesRegex(ValueError, "client handshake"):
            daemon._verify_bank_release({"op": "prefill", "_expected_bank_release": "unreleased"})
        daemon.engine.sidecar_bank = None
        with self.assertRaisesRegex(ValueError, "no longer"):
            daemon._verify_bank_release({"op": "prefill", "_expected_bank_release": witness.replay_sha256})

    def test_recorded_rapid_source_can_be_inspected_with_live_mounts_disabled(self):
        self.release["mode"] = self.raw["compilation"]["mode"] = "wind_tunnel_rapid"
        self.release["protocol"] = "qwen_post_think_direct"
        fp = self.stage()
        result = SimpleNamespace(returncode=0, stdout=json.dumps(fp), stderr="")
        with patch.dict(os.environ, {}, clear=True), \
             patch("worker_common.checkpoint.verified_banks.resolve_portia_cli_binary", return_value="cli"), \
             patch("worker_common.checkpoint.verified_banks.subprocess.run", return_value=result):
            with self.assertRaisesRegex(ValueError, "explicit diagnostic"):
                inspect_bank_release(self.raw, self.checkpoint, self.path, self.sha, compute_dtype="bfloat16")
            config = {"hidden_size": 2, "intermediate_size": 8, "num_hidden_layers": 1}
            def inspect(mounted):
                return inspect_recorded_qwen_banks(self.raw, self.checkpoint, self.path, self.sha, mounted, "bfloat16", config)

            resolve = inspect(self.release["replay_sha256"])
            self.assertEqual(resolve("OrientTrunk"), "Base")
            with self.assertRaisesRegex(ValueError, "unreachable"):
                resolve("ThinkingStance")
            with self.assertRaisesRegex(ValueError, "mounted bank digest"):
                inspect("b" * 64)
            result.stdout = json.dumps({**fp, "bank_release_sha256": "a" * 64})
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                inspect(self.release["replay_sha256"])
