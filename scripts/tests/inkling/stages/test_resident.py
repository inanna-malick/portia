"""Real 128-expert top-8 StageCapture observations and transient physical mounting."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class ResidentTests(unittest.TestCase):
    def test_quiet_expert_mount_captures_exact_stock_restore_and_margin_gradient(self):
        from inkling_lab.stage_worker import StageCapture
        from inkling_worker.self_test import save_miniature_inkling_checkpoint

        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"PORTIA_DTYPE": "float32"}):
            checkpoint = save_miniature_inkling_checkpoint(Path(tmp), release_proof=True)
            session = StageCapture(checkpoint, "cpu")
            self.addCleanup(session.engine.close)
            cfg = session.engine.text_config
            self.assertEqual((cfg.n_routed_experts, cfg.num_experts_per_tok), (128, 8))
            row = {"id": "read", "visit_step": 46, "cursor_offset": 4,
                   "spans": [{"bank": "Base", "token_ids": [200000, 51, 200010, 200001, 44]}],
                   "preferred_token_id": 125, "competitor_token_id": 60}
            req = {"checkpoint_sha256": session.sha256, "histories": [row], "predecessor_manifest": None}
            stock = session.capture(req)
            d = cfg.hidden_size
            router = stock["observations"][0]
            self.assertEqual(len(set(router["router_top8"])), 8)
            threshold = sorted(router["router_scores"])[-8]
            self.assertTrue(all(router["router_scores"][idx] >= threshold for idx in router["router_top8"]))
            # A negative correction bias and the measured receiver direction place
            # the furnished expert in the top eight on this particular cursor.
            expert = {"layer_index": 22, "expert_index": 113,
                      "router_row": [0.3 * v for v in router["mlp_in"]], "router_bias": -0.05,
                      "payload": {"SingleSlot": {"w_gate": [0.1] * d, "w_up": [0.1] * d, "w_down": [0.02] * d}}}
            manifest = {"model_id": "thinkingmachines/Inkling-2-Mini", "base_intermediate_size": 8,
                        "widened_slots": 0, "inkling_brakes": {"alcoves": [expert]}}
            modified = session.capture({**req, "predecessor_manifest": manifest})
            self.assertNotEqual(modified["observations"][0]["margin"], stock["observations"][0]["margin"])
            self.assertTrue(any(abs(g) > 1e-6 for g in modified["observations"][0]["margin_cotangent"]))
            self.assertEqual(modified["max_weight_drift"], 0.0)
            self.assertEqual(modified["model_loads"], 1)
            # All five native L23 copy heads must also mount without writing stock rows.
            attn = session.engine.text_model.layers[23].self_attn
            heads = (1, 3, 9, 12, 13)
            tilt = {"layer_index": 23, "sink_proj_rows": {str(h): [0.05] * d for h in heads},
                    "o_gate_proj_rows": {str(h * attn.head_dim + k): [-0.08] * d
                                         for h in heads for k in range(attn.head_dim)}}
            antitilt = {**manifest, "inkling_brakes": {"alcoves": [], "antitilt": tilt}}
            dampened = session.capture({**req, "predecessor_manifest": antitilt})
            self.assertNotEqual(dampened["observations"][0]["margin"], stock["observations"][0]["margin"])
            self.assertEqual(dampened["max_weight_drift"], 0.0)
            self.assertEqual(stock, session.capture(req))
            session.engine.prefill_chunk_tokens = 2
            chunked = session.capture(req)["observations"][0]
            self.assertAlmostEqual(chunked["margin"], stock["observations"][0]["margin"], places=5)
            with self.assertRaisesRegex(ValueError, "identity"):
                session.capture({**req, "checkpoint_sha256": "0" * 64})
