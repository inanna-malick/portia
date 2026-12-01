"""Compare signed stage-forward rows with the stock Qwen sibling generator's physical observations."""
import copy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_receivers
from mech_interp.circuit_gpu_fitter.stage_forward.intervention import load_bases, read_deflation_bases
from portia_schemas._json import Field
from qwen_worker.siblings import deflated
from qwen_worker.protocol import handle_worker_request
from tests.circuit_gpu_fitter.test_stage_forward import history, receiver
from tests.wsm_deflation.test_qwen_siblings_and_causal_swap import _build_engine


class SiblingInterventionReplay(unittest.TestCase):
    def test_measured_rank_prefix_matches_physical_sibling_at_stem_and_later_cursor(self):
        with TemporaryDirectory() as tmp:
            basis_path = Path(tmp) / "basis.safetensors"
            torch.manual_seed(771)
            cfg = Qwen3_5TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                    num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                                    linear_value_head_dim=8, linear_conv_kernel_dim=4,
                                    layer_types=["linear_attention", "full_attention"])
            model = Qwen3_5ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
            engine = _build_engine(model, "Qwen/Qwen3.5-0.8B-Base", widen=0)
            prompt = [2, 5, 7, 9]
            site = dict(layer=0, stem_lo=0, stem_hi=2, hook_point="pre_mlp_normalized")
            request = dict(op="generate_deflated_siblings", arm="deflated", k_siblings=3, gamma=1.0,
                           include_unperturbed_reference=True, execution_mode="serial",
                           rank_valid_mask=[True, False, True], intervention_site=site,
                           basis_safetensors_out=str(basis_path),
                           qwen_turn=dict(prompt_token_ids=prompt, max_new_tokens=5, temperature=0.7, seed=17,
                                          stop_token_ids=[], bank="Base", capture_layers=[0, 1], capture_residual=True))
            # The public sibling reply retains pair summaries. Observe its already measured
            # per-token rows before reduction so out-of-window cursor parity is testable.
            with patch.object(deflated, "_siblings_reply", wraps=deflated._siblings_reply) as reply:
                generated = handle_worker_request(engine, request)
            lanes = reply.call_args.args[-1]
            self.assertEqual(generated["rank_valid_mask"], [True, False, True])
            digest = sha256(basis_path.read_bytes()).hexdigest()
            family = engine.runtime_provenance["measured_hello"]["canonical_model_family"]
            op = {"histories": [], "deflation_bases": {digest: str(basis_path)}}
            expected = []
            for i, lane in enumerate(generated["qwen_siblings"]):
                for cursor in (0, 1, 3):
                    tokens = prompt + lane["emitted_token_ids"][:cursor]
                    h = history(f"lane-{i}-cursor-{cursor}", [("Base", tokens)])
                    if lane.get("is_unperturbed_reference"):
                        h["intervention"] = {"reference_prompt_tokens": len(prompt)}
                    else:
                        h["intervention"] = dict(prompt_tokens=len(prompt), preceding_siblings=i-1,
                                                 basis_sha256=digest, site=site)
                    op["histories"].append(h)
                    values = lanes.lane_prompt_end_layers[i] if cursor == 0 else lanes.lane_consumed_layers[i][cursor - 1]
                    expected.append(values)
            read_deflation_bases(Field(op))
            ref_only = {"histories": [op["histories"][0]]}
            read_deflation_bases(Field(ref_only))
            for bad_ref in ({"reference_prompt_tokens": 0}, {"reference_prompt_tokens": len(prompt) + 1},
                            {"reference_prompt_tokens": len(prompt), "preceding_siblings": 0}):
                with self.assertRaises(ValueError):
                    read_deflation_bases(Field({"histories": [{**op["histories"][0], "intervention": bad_ref}]}))
            bases = load_bases(op, cfg.hidden_size)
            fields = [receiver(f"{layer}.{kind}", layer, hook, list(range(len(expected))))
                      for layer in (0, 1) for kind, hook in
                      (("pre_mlp", "pre_mlp_normalized"), ("residual", "residual_after_attention"),
                       ("post_mlp_residual", "resid_post"))]
            observed, rows = capture_receivers(model, lambda _bank: "Base", fields, op["histories"], bases=bases, family=family)
            self.assertEqual(observed, op["histories"])
            for name, value in rows.items():
                layer, kind = name.split(".")
                for i, physical in enumerate(expected):
                    actual = torch.tensor(physical[layer][kind], dtype=torch.float64)
                    torch.testing.assert_close(value[i], actual, rtol=0, atol=0,
                                               msg=lambda msg: f"{name} row {i}: {msg}")
            # Reference and a projected sibling share the complete prompt at cursor zero.
            self.assertGreater((rows["0.pre_mlp"][0] - rows["0.pre_mlp"][6]).abs().max().item(), 0.25)

            single = [receiver("post", 1, "resid_post", [0])]
            registered = op["histories"][-1]
            for name, mutation in (
                ("wrong prompt", lambda h: h["spans"][0]["token_ids"].__setitem__(0, 12)),
                ("wrong layer", lambda h: h["intervention"]["site"].update(layer=1)),
                ("wrong window", lambda h: h["intervention"]["site"].update(stem_hi=3)),
                ("absent lane", lambda h: h["intervention"].update(preceding_siblings=3)),
            ):
                h = copy.deepcopy(registered)
                mutation(h)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "metadata|sibling count"):
                    capture_receivers(model, lambda bank: bank, single, [h], bases=bases, family=family)

            # A cached digest cannot hide changed bytes at its declared path.
            with safe_open(basis_path, framework="pt") as stored:
                metadata = stored.metadata()
            tensors = load_file(basis_path)
            tensors["rank_valid_mask"][0] = 0
            save_file(tensors, basis_path, metadata=metadata)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_bases(op, cfg.hidden_size)
            redigested = sha256(basis_path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "rank mask"):
                load_bases({"deflation_bases": {redigested: str(basis_path)}}, cfg.hidden_size)
