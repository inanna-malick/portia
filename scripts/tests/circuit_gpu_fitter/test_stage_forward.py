"""Numerical stage observations on stock HF blocks using the public stage-forward entry point."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mech_interp.circuit_gpu_fitter.stage_forward import _fingerprint, _observed_mount, _read_request, measure_stage
from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_receivers
from worker_common.banks import compute_mounted_qwen_banks_sha256
from worker_common.checkpoint import (compute_framed_tokenizer_sha256, compute_installed_substrate_sha256,
                                      compute_rust_parity_checkpoint_config_sha256)


def history(name, banks):
    return {"world_id": name, "pack": "fixture", "fold": "guard", "role": "positive",
            "spans": [{"requested_bank": b, "bank": "Base", "token_ids": tokens} for b, tokens in banks]}


def receiver(name, layer, hook, indices):
    return {"tensor": name, "layer": layer, "hook": hook, "history_indices": indices}


class PhysicalProjectionTests(unittest.TestCase):
    def test_switched_bf16_dot_matches_physical_mount_without_splitting_decoder_batch(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP
        from mech_interp.circuit_gpu_fitter.stage_forward.batch import capture_receivers_batched
        from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                block = torch.nn.Module()
                block.mlp = Qwen3MLP(Qwen3Config(hidden_size=2, intermediate_size=3))
                self.layers = torch.nn.ModuleList([block])
                self.shapes = []

            def forward(self, input_ids, **_kwargs):
                self.shapes.append(tuple(input_ids.shape))
                ones = torch.ones_like(input_ids)
                hidden = torch.stack((ones, torch.zeros_like(ones)), dim=-1).bfloat16()
                return SimpleNamespace(last_hidden_state=self.layers[0].mlp(hidden))

        model = torch.nn.Module()
        decoder = model.base_model = Decoder().bfloat16().eval()
        model.lm_head = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16).eval()
        mlp = decoder.layers[0].mlp
        with torch.inference_mode():
            model.lm_head.weight.copy_(torch.eye(2))
            # silu(8) rounds to 8 and the up value 1/8 makes the active slots exactly 1.
            mlp.gate_proj.weight.zero_()
            mlp.gate_proj.weight[:2, 0] = 8
            mlp.up_proj.weight.zero_()
            mlp.up_proj.weight[:2, 0] = 1 / 8
            mlp.down_proj.weight.zero_()
            mlp.down_proj.weight[0, :2] = torch.tensor([256, 1])

            base, edit = "Base", "ThinkingStance"

            def activate(bank):
                mlp.gate_proj.weight[2, 0] = 8 if bank == edit else 0
                mlp.up_proj.weight[2, 0] = 1 / 8 if bank == edit else 0
                mlp.down_proj.weight[0, 2] = -256 if bank == edit else 0
                return bank

            switch = StageBankSwitch(activate, lambda bank: bank, {0: (2,)})
            first = [(base, [3, 4]), (edit, [5])]
            for timelines, expected in (
                ([first, [(base, [6]), (edit, [7])], first], [1, 1, 1]),
                ([first, [(edit, [6]), (base, [7])], first], [1, 256, 1]),
            ):
                with self.subTest(expected=expected):
                    histories = [history(str(i), spans) for i, spans in enumerate(timelines)]
                    reference = []
                    for spans in timelines:
                        for bank, ids in spans:
                            activate(bank)
                            out = decoder(torch.tensor([ids])).last_hidden_state
                        reference.append(out[0, -1, 0].item())
                    self.assertEqual(reference, expected)
                    decoder.shapes.clear()
                    observed, rows = [None] * len(histories), {}
                    indices = list(range(len(histories)))
                    contrast = {"tensor": "margin", "promote": [0], "suppress": [1]}
                    self.assertTrue(capture_receivers_batched(
                        model, decoder.layers, None, switch, indices, histories,
                        {i: () for i in indices}, {i: (contrast,) for i in indices},
                        None, 8, observed, rows,
                    ))
                    self.assertEqual([rows[i, "margin"].item() for i in indices], reference)
                    self.assertEqual(decoder.shapes, [(2, 3)])  # one duplicate timeline, two physical rows
                    self.assertEqual(
                        [[(s["bank"], s["token_ids"]) for s in h["spans"]] for h in observed], timelines,
                    )
                    self.assertEqual(mlp.down_proj.weight[0].tolist(), [256, 1, 0])


class PairedPlacementTests(unittest.TestCase):
    def test_paired_reader_uses_its_native_hook_and_cannot_average_away_a_guard_reversal(self):
        from mech_interp.circuit_gpu_fitter.stage_forward.placement import _readability

        histories, residual, pairs = [], [], []
        for fold, world, delta in [("fit", "f0", (2., 0.)), ("fit", "f0", (4., 0.)),
                                   ("fit", "f1", (1., 2.)), ("guard", "g0", (4., 0.)),
                                   ("guard", "g0", (-1., 0.))]:
            pairs.append((len(histories), len(histories) + 1))
            for role, row in [("positive", delta), ("negative", (0., 0.))]:
                histories.append({"fold": fold, "world_id": world, "pack": "p", "role": role})
                residual.append(row)

        def capture(fields):
            self.assertEqual(fields, [receiver("residual", 3, "residual_after_attention", list(range(len(histories))))])
            return histories, {"residual": torch.tensor(residual, dtype=torch.bfloat16)}

        _, observed = _readability(capture, histories, 3, pairs)
        self.assertEqual(observed["kind"], "paired_readability")
        self.assertAlmostEqual(observed["worlds"]["f0"]["positive_projection"], 6 / 5**0.5)
        self.assertAlmostEqual(observed["worlds"]["g0"]["positive_projection"], -2 / 5**0.5)
        with self.assertRaisesRegex(ValueError, "incomplete or duplicate"):
            _readability(capture, histories, 3, pairs[:-1])


class ShutterAnchorTests(unittest.TestCase):
    def test_first_and_last_tokens_share_a_prime_and_reads_preserve_the_continuation(self):
        from contextlib import nullcontext
        from mech_interp.circuit_gpu_fitter.stage_forward import shutter

        class Cache:
            def __init__(self, dtype):
                self.cells = torch.tensor([[[[0.]], [[9.]]]], dtype=dtype)

            def get_recurrent_state(self, layer):
                assert layer == 0
                return self.cells

        class Model:
            device = torch.device("cpu")
            config = SimpleNamespace(linear_value_head_dim=1)

            def __init__(self, dtype):
                self.proj = SimpleNamespace(weight=torch.tensor([[1., 1.], [-2., 1.]], dtype=dtype))
                self.layers = [SimpleNamespace(linear_attn=SimpleNamespace(out_proj=self.proj))]
                self.calls = []

            def get_input_embeddings(self):
                return self.proj

            get_output_embeddings = get_input_embeddings

            def eval(self):
                return self

            def switch(self, bank):
                self.bank = bank

            def __call__(self, input_ids, cache, **kwargs):
                cache = cache or Cache(self.proj.weight.dtype)
                token = input_ids.item()
                active = bool(self.proj.weight[0, 0])
                self.calls.append((self.bank, token, active))
                direction = -1 if self.bank in ("Prefill:User", "ModePayload:Result") else 1
                cache.cells[0, 0, 0, 0] += direction * token
                if self.bank == "Prefill:User":
                    cache.cells[0, 1, 0, 0] += 1 if token == 14 else -1
                logits = self.proj.weight @ cache.cells.flatten()
                return SimpleNamespace(cache=cache, logits=logits.reshape(1, 1, 2))

        def span(bank, *tokens):
            return {"bank": bank, "tokens": tokens}

        host = {"slots": [{"slot": "r", "layer": 0, "value_head": 0, "address": 0}],
                "protected_siblings": [{"id": "s", "layer": 0, "value_head": 1, "address": 0}]}
        case = {"slot": "r", "bank": "OrientTrunk", "prime_open": [span("Base", 10)],
                "prime_clear": [span("Base", 0)], "latch": [1], "clear": [2], "read": [3, 4]}
        trial = {"case": 0, "operator": [span("Prefill:User", 14, 2)], "tool": [span("Prefill:ToolObs", 6)],
                 "terminals": {"Result": {"before_payload": [span("OrientTrunk", 2)],
                                          "payload_and_seal": [span("ModePayload:Result", 30), span("Base", 15)]}}}
        float_model, bf16_model = Model(torch.float32), Model(torch.bfloat16)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, obj in {"config": {"portia_recurrent_host": host}, "manifest": {}, "request": {"cases": [case]},
                              "timing": {"timing": [], "turn_anchors": [trial]}}.items():
                (root / f"{name}.json").write_text(json.dumps(obj))
            with mock.patch.object(shutter.Qwen3_5ForCausalLM, "from_pretrained",
                                   side_effect=[(float_model, {}), (bf16_model, {})]), \
                    mock.patch.object(shutter, "checked_stage_mount",
                                      side_effect=lambda model, manifest: nullcontext((model.switch, None))):
                shutter.run(root, root / "manifest.json", root / "request.json", root / "timing.json", root / "raw")
            _, raw = map(json.loads, (root / "raw").read_text().splitlines())

        self.assertEqual(set(raw), {"case", "first_tokens", "operator", "tool", "terminals"})
        self.assertEqual(set(raw["first_tokens"]), {"operator", "tool"})
        # The terminal traverses 10 -> 12 -> -18 -> -3. Only per-token ablation sees the interior maximum.
        for arm, value, peak, sibling in (
                (raw["first_tokens"]["operator"], -4., 4., 10.), (raw["operator"], -6., 6., 9.),
                (raw["tool"], 16., 16., 9.), (raw["terminals"]["Result"], -3., 18., 9.)):
            self.assertEqual(arm, {"state": {"before": [12. if arm is raw["terminals"]["Result"] else 10.], "after": [value], "siblings_before": [[9.]],
                                              "siblings_after": [[sibling]]},
                                   "muted_logits": [peak, 2 * peak], "read_effect": [value + 7, -2 * (value + 7)]})
        self.assertEqual(raw["first_tokens"]["tool"], raw["tool"])
        self.assertEqual(float_model.calls.count(("Prefill:ToolObs", 6, True)), 1)
        self.assertEqual(bf16_model.calls.count(("Prefill:ToolObs", 6, True)), 1)
        self.assertEqual(bf16_model.calls.count(("Prefill:ToolObs", 6, False)), 1)
        # Two case read controls, two operator cuts, one tool cut and one terminal cut.
        self.assertEqual(bf16_model.calls.count(("OrientTrunk", 4, True)), 6)
        self.assertEqual(bf16_model.calls.count(("OrientTrunk", 4, False)), 6)


class StageForwardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ckpt = self.root / "checkpoint"
        torch.manual_seed(19)
        config = Qwen3Config(vocab_size=24, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=8, tie_word_embeddings=False)
        self.model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
        self.model.save_pretrained(self.ckpt)
        (self.ckpt / "tokenizer.json").write_text("{}")
        self.source_sha = compute_installed_substrate_sha256(self.ckpt)
        self.histories = [
            history("a", [("ThinkingStance", [2, 3]), ("Base", [4])]),
            history("b", [("Base", [2, 3, 4])]),
            history("c", [("Base", [4])]),
        ]
        self.inputs = [receiver(f"receiver.{i}", 1, hook, [0, 1, 2]) for i, hook in enumerate(
            ["pre_mlp_normalized", "residual_after_attention", "resid_pre", "resid_post"])]
        self.manifest = {"base_intermediate_size": 32, "widened_slots": 2,
                         "banks": {"ThinkingStance": {"0": [{
                             "slot_lo": 32, "slot_hi": 33,
                             "w_gate": [[1.] * 16], "w_up": [[1.] * 16], "w_down": [[12.]] + [[0.]] * 15,
                         }]}}, "permanent_static": {}, "mode_grammars": {}}

    def request(self, installed, executable):
        measured = compute_rust_parity_checkpoint_config_sha256(self.ckpt)
        routing = {"protocol": "qwen_post_think_direct", "steered_banks": ["ThinkingStance"],
                   "declared_base_passthrough_banks": ["Base", "OrientTrunk", "Prefill:User", "Prefill:Schema",
                       "Prefill:ToolObs", *[f"Mode{phase}:{mode}" for phase in ("Plan", "Payload")
                                           for mode in ("Probe", "Read", "Write", "Ask", "Result", "Abstain")]]}
        return {"schema_version": "portia-stage-forward-v2", "pass": "deployed", "stage_index": 0,
                "plan_sha256": "d" * 64, "allocation_sha256": "a" * 64, "checkpoint_config_sha256": measured,
                "installed_substrate_sha256": installed,
                "placement": {"kind": "routed", "bank_routing_plan": routing},
                "mount": {"kind": "overlay", "groups": [0], "executable_sha256": executable,
                          "manifest": self.manifest, "realization": {"kind": "runtime"}},
                "checkpoint": {"revision": "fixture", "compatibility": {"canonical_model_family": "Qwen/Qwen3-0.6B-Base",
                                "compute_dtype": "bfloat16", "tokenizer_sha256": compute_framed_tokenizer_sha256(self.ckpt),
                                "checkpoint_config_sha256": measured}},
                "histories": self.histories, "inputs": self.inputs,
                "logit_contrasts": [{"tensor": "readout", "promote": [3, 5, 7], "suppress": [4, 6],
                                     "history_indices": [2, 0, 1, 0]}]}

    @staticmethod
    def executable(manifest):
        # The opt-in integration below checks actual canonical Rust readback.
        return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()

    def assert_mount(self, response, request_path, expected):
        self.assertEqual(set(response), {"schema_version", "request_sha256", "mount", "histories", "sidecar", "bank_arithmetic"})
        self.assertEqual(response["schema_version"], "portia-stage-forward-result-v2")
        self.assertEqual(response["bank_arithmetic"], "physical_single_rounding_v1")
        self.assertEqual(response["request_sha256"], hashlib.sha256(request_path.read_bytes()).hexdigest())
        self.assertEqual(response["mount"], expected)

    def assert_observations(self, response, *, switched=True):
        projected = json.loads(json.dumps(self.histories))
        if switched:
            projected[0]["spans"][0]["bank"] = "ThinkingStance"
        self.assertEqual(response["histories"], projected)
        sidecar = self.root / response["sidecar"]["path"]
        self.assertEqual(hashlib.sha256(sidecar.read_bytes()).hexdigest(), response["sidecar"]["sha256"])
        rows = load_file(sidecar)
        readout = rows.pop("readout")
        self.assertEqual(readout.shape, (4, 1))
        self.assertEqual(readout.dtype, torch.float64)
        self.assertEqual(set(rows), {f["tensor"] for f in self.inputs})
        for states in rows.values():
            self.assertEqual(states.shape, (3, 16))
            self.assertEqual(states.dtype, torch.float64)
        # Reconstruct unmasked logits from the observed final block of the patched model.
        with torch.inference_mode():
            logits = torch.stack([self.model.lm_head(self.model.model.norm(r.to(torch.bfloat16))).double()
                                  for r in rows["receiver.3"]])
        expected = logits[:, [3, 5, 7]].mean(1) - logits[:, [4, 6]].mean(1)
        torch.testing.assert_close(readout[:, 0], expected[[2, 0, 1, 0]], rtol=0, atol=0)
        # All three end on the same token and bank. Prior mixed-bank KV changes its receiver.
        self.assertEqual(torch.equal(rows["receiver.1"][0], rows["receiver.1"][1]), not switched)
        self.assertFalse(torch.equal(rows["receiver.1"][1], rows["receiver.1"][2]))
        norm = self.model.model.layers[1].post_attention_layernorm
        torch.testing.assert_close(norm(rows["receiver.1"].bfloat16()).double(), rows["receiver.0"], atol=0, rtol=0)

    def test_hidden_receivers_skip_only_unrequested_logits(self):
        from mech_interp.sql_organs.operational_replay import replay_token_spans

        model = self.model.eval()
        contrasts = [{"tensor": "margin", "history_indices": [0, 0], "promote": [3], "suppress": [4]}]
        def capture(contrasts):
            return capture_receivers(model, lambda _: "Base", self.inputs, self.histories, logit_contrasts=contrasts)

        def full_replay(model, spans, mount, observed, *, logits_at):
            return replay_token_spans(model, spans, mount, observed)

        calls = []
        handle = model.lm_head.register_forward_hook(lambda m, args, output: calls.append(args[0].shape))
        try:
            with mock.patch("mech_interp.circuit_gpu_fitter.stage_forward.hooks.replay_token_spans", full_replay):
                history, expected = capture(contrasts)
            self.assertEqual(len(calls), 4)
            calls.clear()
            mixed_history, mixed = capture(contrasts)
            self.assertEqual(len(calls), 1)
            calls.clear()
            hidden_history, hidden = capture(())
            self.assertEqual(len(calls), 0)
            # A wrapper with custom forward hooks must retain those per-span calls.
            wrapper = model.register_forward_pre_hook(lambda m, args: None)
            try:
                capture(())
            finally:
                wrapper.remove()
            self.assertEqual(len(calls), 4)
        finally:
            handle.remove()
        self.assertEqual(mixed_history, history)
        self.assertEqual(hidden_history, history)
        self.assertEqual(set(mixed), set(expected))
        self.assertEqual(set(hidden), set(expected) - {"margin"})
        for key, tensor in expected.items():
            torch.testing.assert_close(mixed[key], tensor, rtol=0, atol=0)
            if key in hidden:
                torch.testing.assert_close(hidden[key], tensor, rtol=0, atol=0)

    def test_other_model_wrappers_retain_their_full_forward(self):
        from mech_interp.sql_organs.operational_replay import replay_token_spans

        class Wrapped(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.inner = model

            def forward(self, **kwargs):
                return self.inner(**kwargs)

        model = Wrapped(self.model).eval()
        seen = []
        replay_token_spans(model, [(None, "Base", [2, 3]), (None, "Base", [4])],
                           lambda bank: bank, lambda _, bank, ids, out: seen.append(out.logits.shape),
                           logits_at=())
        self.assertEqual(seen, [(1, 1, 24), (1, 1, 24)])

    def test_measured_history_and_bf16_hooks_survive_pinned_local_reload(self):
        executable = self.executable(self.manifest)
        req = self.request(self.source_sha, executable)
        src, dest = self.root / "request.json", self.root / "result.json"
        src.write_text(json.dumps(req))
        with mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint", side_effect=self.executable):
            result = measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
            self.assert_mount(result, src, {"kind": "overlay", "groups": [0],
                                          "executable_sha256": executable, "installed_substrate_sha256": self.source_sha})
            self.assert_observations(result)
            before = dest.read_bytes()
            req["histories"][0]["spans"][0]["bank"] = "ThinkingStance"
            src.write_text(json.dumps(req))
            with self.assertRaisesRegex(ValueError, "stock worker resolver"):
                measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
            req["histories"][0]["spans"][0]["bank"] = "Base"
            req["inputs"][0]["hook"] = "recurrent_input_after_layer_norm"
            src.write_text(json.dumps(req))
            with self.assertRaisesRegex(ValueError, "no recurrent attention"):
                measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
            self.assertEqual(dest.read_bytes(), before)
        req["inputs"][0]["history_indices"] = [len(self.histories)]
        src.write_text(json.dumps(req))
        with self.assertRaisesRegex(ValueError, "integer"):
            _read_request(src)

    def test_resident_fit_and_forward_reuse_stock_and_restore_phase_edits(self):
        from mech_interp.circuit_gpu_fitter import worker
        from mech_interp.circuit_gpu_fitter.__main__ import serve_stages
        source = self.source_sha
        overlay = self.request(source, self.executable(self.manifest))
        stock = {**overlay, "mount": {"kind": "substrate"}}
        sidecar = self.root / "probes.safetensors"
        save_file({"ids": torch.tensor([2, 3, 4]), "offsets": torch.tensor([0, 3]),
                   "forbidden": torch.zeros(1, 16)}, sidecar)
        fit = {
            "schema_version": "portia-circuit-fit-request-v1",
            "compilation_mode": "wind_tunnel_rapid",
            "plan_sha256": overlay["plan_sha256"],
            "installed_substrate_sha256": source,
            "checkpoint": overlay["checkpoint"],
            "capture": {"path": str(sidecar), "sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest(),
                        "logical_sha256": "b" * 64},
            "stages": [{
                "key": "probe", "layer": 0,
                "kernel": {"kind": "laminar_transport", "dst_layer": 1, "channels": 1, "probe_rank": 1},
                "inputs": {"probe_ids": "ids", "probe_offsets": "offsets", "forbidden": "forbidden"},
                "outputs": {k: k for k in ("basis", "transported", "singular_gains")},
                "selectors": {"fit_positive": [0], "guard_positive": [], "fit_negative": [],
                              "guard_negative": [], "fit_background": [], "guard_background": []},
            }],
        }
        frames = []
        expected = []
        for name, request in [("before", stock), ("projected", overlay), ("fit", fit), ("after", stock)]:
            path, response = self.root / f"{name}.json", self.root / f"{name}.out"
            path.write_text(json.dumps(request))
            frames.append(json.dumps({"op": "fit" if name == "fit" else "stage_forward",
                                      "request": str(path), "response": str(response)}))
            expected.append({"request_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        acks = io.StringIO()
        with (mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint", side_effect=self.executable) as verify,
              mock.patch.object(worker, "compute_installed_substrate_sha256", wraps=compute_installed_substrate_sha256) as scan,
              mock.patch.object(worker, "_load_local_model", wraps=worker._load_local_model) as load):
            serve_stages(self.ckpt, "cpu", frames, acks)
            self.assertEqual(load.call_count, 1)
            scan.assert_called_once_with(self.ckpt)
            self.assertEqual(verify.call_count, 2)
        self.assertEqual([json.loads(line) for line in acks.getvalue().splitlines()], expected)
        def read(name):
            return json.loads((self.root / f"{name}.out").read_bytes())
        self.assertEqual(read("before"), read("after"))
        self.assertNotEqual(read("projected")["sidecar"], read("before")["sidecar"])
        self.assertEqual(set(read("fit")["measurements"]), {"probe"})

    def test_verified_acquisition_is_independent_of_the_stage_mount(self):
        src, dest = self.root / "request.json", self.root / "result.json"
        req = self.request(self.source_sha, "a" * 64)
        req["mount"] = {"kind": "substrate"}
        req["histories"] = deepcopy(self.histories)
        # The real rollout switched banks on this span. Its replacement predecessor is stock.
        req["histories"][0]["spans"][0]["bank"] = "ThinkingStance"
        raw = json.dumps(self.manifest, indent=1) + "\n"
        digest = compute_mounted_qwen_banks_sha256(self.manifest["banks"], {}, torch_mod=torch, compute_dtype=torch.bfloat16)
        mounted = {"kind": "mounted", "manifest_json": raw, "manifest_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                   "installed_substrate_sha256": req["installed_substrate_sha256"], "mounted_banks_sha256": digest}
        src.write_text(json.dumps({**req, "acquisition": mounted}))
        result = measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
        self.assert_mount(result, src, {"kind": "substrate", "installed_substrate_sha256": self.source_sha})
        self.assert_observations(result, switched=False)
        for origin in [
            {**mounted, "manifest_json": raw.rstrip()},
            {**mounted, "mounted_banks_sha256": "c" * 64},
            {**mounted, "installed_substrate_sha256": "c" * 64},
            {"kind": "stock", "installed_substrate_sha256": self.source_sha},
        ]:
            with self.subTest(origin=origin["kind"]):
                src.write_text(json.dumps({**req, "acquisition": origin}))
                with self.assertRaisesRegex(ValueError, "acquisition"):
                    _read_request(src, self.ckpt)

        # Permanent rows still identify an acquisition even when every recorded bank is Base.
        static = deepcopy(self.manifest)
        static["permanent_static"] = static["banks"].pop("ThinkingStance")
        measured = compute_mounted_qwen_banks_sha256({}, static["permanent_static"], torch_mod=torch, compute_dtype=torch.bfloat16)
        self.assertNotEqual(measured, digest)
        # A single entry in the historical manifest was normalized to a list by the live loader.
        static["permanent_static"]["0"] = static["permanent_static"]["0"][0]
        static["banks"]["ModePayload:Read"] = {}
        mounted["mounted_banks_sha256"] = measured
        raw = json.dumps(static)
        src.write_text(json.dumps({**req, "histories": self.histories, "acquisition": {
            **mounted, "manifest_json": raw, "manifest_sha256": hashlib.sha256(raw.encode()).hexdigest()}}))
        _read_request(src, self.ckpt)
        # A release receipt cannot be downgraded to legacy fallback when its material is absent.
        static["compilation"] = {}
        raw = json.dumps(static)
        src.write_text(json.dumps({**req, "histories": self.histories, "acquisition": {
            **mounted, "manifest_json": raw, "manifest_sha256": hashlib.sha256(raw.encode()).hexdigest()}}))
        with self.assertRaisesRegex(ValueError, "bank release"):
            _read_request(src, self.ckpt)

    def test_substrate_and_permanent_runtime_rows_keep_their_physical_mounts(self):
        src, dest = self.root / "request.json", self.root / "result.json"
        req = self.request(self.source_sha, "a" * 64)
        routed = req["placement"]
        permanent = {"kind": "permanent_static"}
        static = deepcopy(self.manifest)
        static["permanent_static"] = static["banks"].pop("ThinkingStance")
        overlay = {**req["mount"], "manifest": static, "executable_sha256": self.executable(static)}
        stock = {"kind": "substrate"}
        cases = [(routed, stock), (permanent, stock), (permanent, overlay)]
        observations = []
        with mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint", side_effect=self.executable):
            for placement, mount in cases:
                with self.subTest(placement=placement["kind"], mount=mount["kind"]):
                    src.write_text(json.dumps({**req, "mount": mount, "placement": placement}))
                    result = measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
                    expected = {"kind": mount["kind"], "installed_substrate_sha256": self.source_sha}
                    if mount["kind"] == "overlay":
                        expected.update(groups=mount["groups"], executable_sha256=mount["executable_sha256"])
                    self.assert_mount(result, src, expected)
                    self.assert_observations(result, switched=False)
                    observations.append(load_file(self.root / result["sidecar"]["path"])["receiver.1"])
        torch.testing.assert_close(observations[0], observations[1], atol=0, rtol=0)
        self.assertFalse(torch.equal(observations[1], observations[2]))

    def test_rejects_incoherent_mount_or_placement_before_model_load(self):
        req = self.request("b" * 64, "a" * 64)
        overlay = req["mount"]
        src = self.root / "request.json"
        for replacement in [
            {"schema_version": "portia-stage-forward-v1"},
            {"manifest": self.manifest}, {"mounted_groups": [0]}, {"executable_sha256": "a" * 64},
            {"installed_native_checkpoint": None}, {"bank_routing_plan": None},
            {"mount": {"kind": "substrate", "executable_sha256": None}},
            {"mount": {"kind": "substrate", "manifest": self.manifest}},
            {"mount": {**overlay, "groups": []}},
            {"mount": {**overlay, "groups": [1, 0]}},
            {"mount": {**overlay, "groups": [0, 0]}},
            {"mount": {**overlay, "executable_sha256": None}},
            {"mount": {**overlay, "manifest": None}},
            {"mount": {**overlay, "realization": {"kind": "runtime", "path": str(self.ckpt)}}},
            {"placement": {"kind": "routed"}},
            {"placement": {"kind": "permanent_static", "bank_routing_plan": req["placement"]["bank_routing_plan"]}},
        ]:
            with self.subTest(replacement=replacement):
                src.write_text(json.dumps({**req, **replacement}))
                with self.assertRaises(ValueError):
                    _read_request(src)

    def test_native_overlay_binds_the_installed_checkpoint_before_loading_it(self):
        # Native instruction semantics are verified by the source-to-export Rust
        # fingerprint. This test probes the wire discriminator and worker boundary.
        req = self.request(self.source_sha, "a" * 64)
        src, dest = self.root / "request.json", self.root / "result.json"
        installed = self.root / "native"
        installed.mkdir()
        (installed / "config.json").write_text("{}")
        (installed / "tokenizer.json").write_text("{}")
        (installed / "model.safetensors").write_bytes(b"native fixture")
        port = lambda label, token: {"kind": "layer0_lexical", "tokens": {label: token}}
        readout = {"kind": "physical_vector", "direction": [1.] + [0.] * 15}
        slots = [{"id": f"clipboard#local:{i + 1}", "latch": port(f"open{i}", 5 + i),
                  "discharge": port(f"clear{i}", 7 + i), "read": port("read", 4),
                  "readout": readout} for i in range(2)]
        decl = {"layer": 0, "rail_init": "direct_native", "slots": slots, "span_close": port("end", 3)}
        manifest = {**self.manifest, "pin_intents": [decl]}
        mount = {**req["mount"], "manifest": manifest, "realization": {
            "kind": "installed_native", "path": str(installed), "installed_substrate_sha256": "c" * 64,
        }}
        for bad in [
            {**mount, "realization": {"kind": "runtime"}},
            {**mount, "manifest": self.manifest},
            {**mount, "realization": {**mount["realization"], "path": "native"}},
            {**mount, "realization": {**mount["realization"], "installed_substrate_sha256": "short"}},
        ]:
            with self.subTest(mount=bad):
                src.write_text(json.dumps({**req, "mount": bad}))
                with self.assertRaises(ValueError):
                    _read_request(src)
        src.write_text(json.dumps({**req, "mount": mount}))
        _, _, parsed, _ = _read_request(src)
        config_sha = hashlib.sha256((self.ckpt / "config.json").read_bytes()).hexdigest()
        checked = {"source_substrate_sha256": self.source_sha, "source_config_sha256": config_sha,
                   "checkpoint_config_sha256": hashlib.sha256((installed / "config.json").read_bytes()).hexdigest(),
                   "installed_substrate_sha256": "c" * 64, "executable_sha256": "a" * 64}
        self.assertEqual(_observed_mount(checked, parsed, req["installed_substrate_sha256"], self.ckpt),
                         {"kind": "overlay", "groups": [0], "executable_sha256": "a" * 64,
                          "installed_substrate_sha256": "c" * 64})
        # A runtime fingerprint proves only the source. Reusing it for this
        # otherwise well-formed native request must fail before HF model loading.
        wrong = {**checked, "installed_substrate_sha256": self.source_sha, "checkpoint_config_sha256": config_sha}
        with (mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._fingerprint", return_value=wrong) as measured,
              mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint", return_value="a" * 64),
              mock.patch("mech_interp.circuit_gpu_fitter.worker._load_local_model") as load):
            with self.assertRaises(ValueError):
                measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
            measured.assert_called_once_with(self.ckpt, manifest, installed)
            load.assert_not_called()
        self.assertFalse(dest.exists())

    def test_changed_live_fingerprint_cannot_publish_observations(self):
        executable = self.executable(self.manifest)
        src, dest = self.root / "request.json", self.root / "result.json"
        req = self.request(self.source_sha, executable)
        src.write_text(json.dumps(req))
        dest.write_bytes(b"previous measured response")
        with mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint",
                        side_effect=[executable, "f" * 64]) as verify:
            with self.assertRaisesRegex(ValueError, "mounted stage executable"):
                measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu")
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(dest.read_bytes(), b"previous measured response")
        self.assertEqual(list(self.root.glob("*.stage.safetensors")), [])

    def test_mutation_after_a_warm_forward_does_not_publish_response_or_rows(self):
        from mech_interp.circuit_gpu_fitter import stage_forward, worker

        resident = worker.ResidentCheckpoint()
        req = self.request(self.source_sha, self.executable(self.manifest))
        req["mount"] = {"kind": "substrate"}
        src, dest = self.root / "request.json", self.root / "result.json"
        src.write_text(json.dumps(req))
        warm = measure_stage(src, self.root / "warm.json", checkpoint_path=self.ckpt, device="cpu", resident=resident)
        sidecar = self.root / warm["sidecar"]["path"]
        sidecar.unlink()
        shard = self.ckpt / "model.safetensors"
        before = shard.stat()
        save_rows = stage_forward.save

        def mutate(*args, **kwargs):
            encoded = save_rows(*args, **kwargs)
            with shard.open("r+b") as f:
                f.seek(-1, os.SEEK_END)
                byte = f.read(1)
                f.seek(-1, os.SEEK_END)
                f.write(bytes([byte[0] ^ 1]))
            os.utime(shard, ns=(before.st_atime_ns, before.st_mtime_ns))
            return encoded

        with mock.patch.object(stage_forward, "save", side_effect=mutate):
            with self.assertRaisesRegex(ValueError, "changed during stage measurement"):
                measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu", resident=resident)
        self.assertFalse(dest.exists())
        self.assertFalse(sidecar.exists())
        with self.assertRaisesRegex(ValueError, "complete installed checkpoint differs"):
            measure_stage(src, dest, checkpoint_path=self.ckpt, device="cpu", resident=resident)

    def test_logit_contrast_rejects_invalid_tokens_and_output_keys(self):
        req = self.request("0" * 64, "1" * 64)
        op = req["logit_contrasts"][0]
        src = self.root / "contrast.json"
        for changes in ({"promote": []}, {"suppress": []}, {"promote": [3, 3]},
                        {"suppress": [3, 9]}, {"suppress": [-1]}, {"tensor": self.inputs[0]["tensor"]}):
            with self.subTest(changes=changes):
                src.write_text(json.dumps({**req, "logit_contrasts": [{**op, **changes}]}))
                with self.assertRaises(ValueError):
                    _read_request(src)
        out_of_range = [{**op, "promote": [int(self.model.config.vocab_size)]}]
        with self.assertRaisesRegex(ValueError, "outside checkpoint logits"):
            capture_receivers(self.model, lambda bank: "Base", [], self.histories, logit_contrasts=out_of_range)

    def test_recurrent_receiver_is_actual_input_of_hybrid_gated_delta(self):
        cfg = Qwen3_5TextConfig(vocab_size=24, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                num_attention_heads=2, num_key_value_heads=2, head_dim=8,
                                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                                linear_value_head_dim=8, linear_conv_kernel_dim=4,
                                layer_types=["linear_attention", "full_attention"])
        model = Qwen3_5ForCausalLM(cfg).eval()
        fields = [receiver("recurrent", 0, "recurrent_input_after_layer_norm", [0])]
        _, rows = capture_receivers(model, lambda _bank: "Base", fields, [self.histories[0]])
        expected = model.model.layers[0].input_layernorm(model.get_input_embeddings()(torch.tensor([4]))).double()
        torch.testing.assert_close(rows["recurrent"], expected, atol=0, rtol=0)

    @staticmethod
    def _max_bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
        ai = a.to(torch.bfloat16).view(torch.int16).int()
        bi = b.to(torch.bfloat16).view(torch.int16).int()
        ai = torch.where(ai < 0, 0x8000 - ai, ai)
        bi = torch.where(bi < 0, 0x8000 - bi, bi)
        return int((ai - bi).abs().max().item())

    def test_hybrid_qwen35_padding_cursor_exactness(self):
        lengths = [1, 3, 6, 11, 65]
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                torch.manual_seed(41)
                cfg = Qwen3_5TextConfig(
                    vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                    linear_value_head_dim=8, linear_conv_kernel_dim=4,
                    layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
                )
                model = Qwen3_5ForCausalLM(cfg).to(dtype=dtype).eval()
                with torch.no_grad():
                    for blk in model.model.layers:
                        if hasattr(blk, "linear_attn"):
                            blk.linear_attn.dt_bias.uniform_(-1.5, 1.5)
                            blk.linear_attn.A_log.uniform_(-2.5, 0.5)
                            blk.linear_attn.conv1d.weight.normal_(0.0, 0.25)

                seqs = [torch.randint(1, 31, (ln,)).tolist() for ln in lengths]
                bsz, t_max = len(seqs), max(lengths)
                inp_r = torch.zeros((bsz, t_max), dtype=torch.long)
                mask_r = torch.zeros((bsz, t_max), dtype=torch.long)
                inp_l = torch.zeros((bsz, t_max), dtype=torch.long)
                mask_l = torch.zeros((bsz, t_max), dtype=torch.long)
                for b, seq in enumerate(seqs):
                    ln = len(seq)
                    inp_r[b, :ln] = torch.tensor(seq, dtype=torch.long)
                    mask_r[b, :ln] = 1
                    inp_l[b, t_max - ln :] = torch.tensor(seq, dtype=torch.long)
                    mask_l[b, t_max - ln :] = 1
                pos_r = torch.arange(t_max, dtype=torch.long).unsqueeze(0).expand(bsz, t_max)
                pos_l = (mask_l.cumsum(-1) - 1).clamp(min=0)

                with torch.inference_mode():
                    ref = [model.base_model(input_ids=torch.tensor([s]), use_cache=False).last_hidden_state[0, -1]
                           for s in seqs]
                    out_r = model.base_model(input_ids=inp_r, attention_mask=mask_r, position_ids=pos_r,
                                             use_cache=False).last_hidden_state
                    out_l = model.base_model(input_ids=inp_l, attention_mask=mask_l, position_ids=pos_l,
                                             use_cache=False).last_hidden_state

                for b, seq in enumerate(seqs):
                    cur_r = out_r[b, len(seq) - 1]
                    cur_l = out_l[b, -1]
                    if dtype == torch.float32:
                        self.assertLess((cur_r - ref[b]).abs().max().item(), 1e-5)
                        self.assertLess((cur_l - ref[b]).abs().max().item(), 1e-5)
                    else:
                        self.assertLessEqual(self._max_bf16_ulp(cur_r, ref[b]), 1)
                        self.assertLessEqual(self._max_bf16_ulp(cur_l, ref[b]), 1)

                # With non-zero causal conv1d bias, right-padding stays causally invariant on [0..len_b).
                if dtype == torch.float32:
                    with torch.no_grad():
                        conv = model.model.layers[0].linear_attn.conv1d
                        conv.bias = torch.nn.Parameter(torch.full((conv.weight.shape[0],), 0.5, dtype=dtype))
                    with torch.inference_mode():
                        ref_bias = [model.base_model(input_ids=torch.tensor([s]), use_cache=False).last_hidden_state[0, -1]
                                    for s in seqs]
                        out_r_bias = model.base_model(input_ids=inp_r, attention_mask=mask_r, position_ids=pos_r,
                                                      use_cache=False).last_hidden_state
                    for b, seq in enumerate(seqs):
                        self.assertLess((out_r_bias[b, len(seq) - 1] - ref_bias[b]).abs().max().item(), 1e-5)

    def test_batched_qwen35_multi_bank_capture_and_placement_match_b1(self):
        from mech_interp.circuit_gpu_fitter.stage_forward.placement import measure_probe
        from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch
        from mech_interp.model_hooks import CartridgeBankMounter
        from portia_schemas._json import Field

        def quant(t: torch.Tensor, dtype: torch.dtype):
            return (0.2 * t).to(dtype).float().tolist()

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=str(dtype)):
                torch.manual_seed(73)
                cfg = Qwen3_5TextConfig(
                    vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                    num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                    linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                    linear_value_head_dim=8, linear_conv_kernel_dim=4,
                    layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
                )
                model = Qwen3_5ForCausalLM(cfg).to(dtype=dtype).eval()
                with torch.no_grad():
                    for blk in model.model.layers:
                        if hasattr(blk, "linear_attn"):
                            blk.linear_attn.dt_bias.uniform_(-1.0, 1.0)
                            blk.linear_attn.A_log.uniform_(-2.0, 0.5)
                            blk.linear_attn.conv1d.weight.normal_(0.0, 0.2)

                cart = {
                    "base_intermediate_size": 32,
                    "widened_slots": 4,
                    "permanent_static": {
                        "0": [{"slot_lo": 32, "slot_hi": 33,
                               "w_gate": quant(torch.randn(1, 16), dtype),
                               "w_up": quant(torch.randn(1, 16), dtype),
                               "w_down": quant(torch.randn(16, 1), dtype)}],
                    },
                    "banks": {
                        "ThinkingStance": {
                            "0": [{"slot_lo": 33, "slot_hi": 35,
                                   "w_gate": quant(torch.randn(2, 16), dtype),
                                   "w_up": quant(torch.randn(2, 16), dtype),
                                   "w_down": quant(torch.randn(16, 2), dtype)}],
                            "2": [{"slot_lo": 33, "slot_hi": 34,
                                   "w_gate": quant(torch.randn(1, 16), dtype),
                                   "w_up": quant(torch.randn(1, 16), dtype),
                                   "w_down": quant(torch.randn(16, 1), dtype)}],
                        },
                        "OrientTrunk": {
                            "1": [{"slot_lo": 33, "slot_hi": 35,
                                   "w_gate": quant(torch.randn(2, 16), dtype),
                                   "w_up": quant(torch.randn(2, 16), dtype),
                                   "w_down": quant(torch.randn(16, 2), dtype)}],
                            "2": [{"slot_lo": 33, "slot_hi": 34,
                                   "w_gate": quant(torch.randn(1, 16), dtype),
                                   "w_up": quant(torch.randn(1, 16), dtype),
                                   "w_down": quant(torch.randn(16, 1), dtype)}],
                        },
                        "ModePayload:Read": {
                            "3": [{"slot_lo": 34, "slot_hi": 36,
                                   "w_gate": quant(torch.randn(2, 16), dtype),
                                   "w_up": quant(torch.randn(2, 16), dtype),
                                   "w_down": quant(torch.randn(16, 2), dtype)}],
                        },
                    },
                }

                histories = []
                for w_idx in range(6):
                    fold = "fit" if w_idx < 3 else "guard"
                    wid = f"world_{w_idx}"
                    for r_idx, role in enumerate(("positive", "negative")):
                        k = 2 * w_idx + r_idx
                        spans = [
                            {"requested_bank": "Base", "bank": "Base",
                             "token_ids": [1 + (k % 7), 2 + (k % 5), 3][: 1 + (k % 3)]},
                            {"requested_bank": "ThinkingStance", "bank": "Base",
                             "token_ids": [8 + r_idx, 10 + w_idx, 17, 19][: 1 + ((k + 2) % 4)]},
                            {"requested_bank": "OrientTrunk", "bank": "Base",
                             "token_ids": [21 + r_idx, 23 + (k % 4)][: 1 + (k % 2)]},
                        ]
                        if k % 3 == 0:
                            spans.append({"requested_bank": "ModePayload:Read", "bank": "Base",
                                          "token_ids": [27, 28 + r_idx][: 1 + r_idx]})
                        histories.append({"world_id": wid, "pack": "fixture", "fold": fold,
                                          "role": role, "spans": spans})

                # Include duplicate schedules with distinct world metadata to exercise deduplication.
                dup_histories = [
                    *histories,
                    {**deepcopy(histories[0]), "world_id": "dup_a", "fold": "guard"},
                    {**deepcopy(histories[5]), "world_id": "dup_b", "fold": "guard"},
                ]
                total_n = len(dup_histories)
                fields = [
                    receiver("rec0", 0, "recurrent_input_after_layer_norm", list(range(total_n))),
                    receiver("mlp1", 1, "pre_mlp_normalized", list(range(total_n))),
                    receiver("att1", 1, "residual_after_attention", list(range(total_n))),
                    receiver("pre2", 2, "resid_pre", list(range(total_n))),
                    receiver("pst3", 3, "resid_post", list(range(total_n))),
                ]
                contrasts = [{"tensor": "margin", "promote": [4, 6], "suppress": [5, 7],
                              "history_indices": [total_n - 1, 0, 3, 7, 0]}]

                with CartridgeBankMounter(model, cart) as mounter:
                    def mount(bank: str) -> str:
                        mounter.mount(bank)
                        return bank

                    activate = StageBankSwitch.projected(mount, lambda bank: bank, cart)
                    with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "1"}):
                        obs_b1, mat_b1 = capture_receivers(model, activate, fields, dup_histories,
                                                           logit_contrasts=contrasts)

                    # Also cross-check against the unbatched KV-cache replay fallback (`not forkable_text_model`).
                    noop = model.register_forward_pre_hook(lambda _m, _a: None)
                    try:
                        obs_kv, mat_kv = capture_receivers(model, activate, fields, dup_histories,
                                                           logit_contrasts=contrasts)
                    finally:
                        noop.remove()

                    decoder_cls = type(model.base_model)
                    orig_decoder_fwd = decoder_cls.forward
                    batch_shapes: list[tuple[int, int]] = []

                    def spy_decoder_fwd(self_dec, *args, **kwargs):
                        ids = args[0] if args else kwargs["input_ids"]
                        batch_shapes.append(tuple(ids.shape))
                        return orig_decoder_fwd(self_dec, *args, **kwargs)

                    with (mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "8"}),
                          mock.patch.object(decoder_cls, "forward", spy_decoder_fwd)):
                        obs_b8, mat_b8 = capture_receivers(model, activate, fields, dup_histories,
                                                           logit_contrasts=contrasts)

                    # 14 histories with 2 exact schedule duplicates -> 12 unique schedules -> [8, T] + [4, T].
                    self.assertEqual([b for b, _ in batch_shapes], [8, 4])
                    self.assertEqual(obs_b8, obs_b1)
                    self.assertEqual(obs_b8, obs_kv)
                    self.assertEqual(set(mat_b8), set(mat_b1))
                    for name in mat_b1:
                        if dtype == torch.float32:
                            self.assertLess((mat_b8[name] - mat_b1[name]).abs().max().item(), 1e-5, name)
                            self.assertLess((mat_b8[name] - mat_kv[name]).abs().max().item(), 1e-5, name)
                        else:
                            self.assertLessEqual(self._max_bf16_ulp(mat_b8[name], mat_b1[name]), 1, name)
                            self.assertLess((mat_b8[name] - mat_kv[name]).abs().max().item(), 1e-2, name)

                    fwd = {"pass": "predecessors", "histories": histories,
                           "checkpoint": {"compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"}}}
                    mount_obs = {"groups": [0], "executable_sha256": "a" * 64}
                    read_env = Field({
                        "schema_version": "portia-stage-placement-probe-v1",
                        "probe": {"rule": "r_sensor", "site": "2", "role": "readability",
                                  "allocation_sha256": "b" * 64, "predecessor_groups": [0]},
                        "forward": fwd,
                        "history_indices": list(range(len(histories))),
                    })
                    pos_ordinals = [i for i, h in enumerate(histories) if h["role"] == "positive"]
                    act_env = Field({
                        "schema_version": "portia-stage-placement-probe-v1",
                        "probe": {"rule": "r_motor", "site": "1", "role": "actuator_transmission",
                                  "allocation_sha256": "c" * 64, "predecessor_groups": [0]},
                        "forward": fwd,
                        "history_indices": pos_ordinals,
                        "contrast": {"promote": 4, "suppress": 5},
                    })

                    with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "1"}):
                        robs1, rmeas1 = measure_probe(read_env, model, activate, fwd, {}, mount_obs)
                        aobs1, ameas1 = measure_probe(act_env, model, activate, fwd, {}, mount_obs)

                    act_shapes: list[tuple[int, int]] = []

                    def spy_act_fwd(self_dec, *args, **kwargs):
                        ids = args[0] if args else kwargs["input_ids"]
                        act_shapes.append(tuple(ids.shape))
                        return orig_decoder_fwd(self_dec, *args, **kwargs)

                    with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "8"}):
                        robs8, rmeas8 = measure_probe(read_env, model, activate, fwd, {}, mount_obs)
                        with mock.patch.object(decoder_cls, "forward", spy_act_fwd):
                            aobs8, ameas8 = measure_probe(act_env, model, activate, fwd, {}, mount_obs)

                    # 6 positive histories at B=8 -> 1 batch per arm * 3 arms ("stock", "turn", "sham") = 3 forwards.
                    self.assertEqual([b for b, _ in act_shapes], [6, 6, 6])
                    self.assertEqual(robs8, robs1)
                    self.assertEqual(aobs8, aobs1)
                    self.assertEqual(ameas8["measurement"]["readout_sha256"], ameas1["measurement"]["readout_sha256"])
                    self.assertEqual(ameas8["measurement"]["motor_executable_sha256"],
                                     ameas1["measurement"]["motor_executable_sha256"])

                    for w, w1 in rmeas1["measurement"]["worlds"].items():
                        w8 = rmeas8["measurement"]["worlds"][w]
                        for key in ("positive_projection", "negative_projection"):
                            if dtype == torch.float32:
                                self.assertLess(abs(w8[key] - w1[key]), 1e-5)
                            else:
                                u = self._max_bf16_ulp(torch.tensor(w8[key]), torch.tensor(w1[key]))
                                self.assertLessEqual(u, 1)

                    for w, w1 in ameas1["measurement"]["worlds"].items():
                        w8 = ameas8["measurement"]["worlds"][w]
                        for key in ("stock_margin", "turn_margin", "sham_margin"):
                            if dtype == torch.float32:
                                self.assertLess(abs(w8[key] - w1[key]), 1e-5)
                            else:
                                u = self._max_bf16_ulp(torch.tensor(w8[key]), torch.tensor(w1[key]))
                                self.assertLessEqual(u, 1)

    def test_batched_fallbacks_preserve_interventions_cache_and_batch_size_validation(self):
        from mech_interp.circuit_gpu_fitter.stage_forward.hooks import observed_prefix

        intervened = {**deepcopy(self.histories[0]), "intervention": {"reference_prompt_tokens": 2}}
        mixed_histories = [intervened, deepcopy(self.histories[1]), deepcopy(self.histories[2])]
        fields = [receiver("pst", 1, "resid_post", [0, 1, 2])]
        with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "1"}):
            obs1, mat1 = capture_receivers(self.model, lambda _: "Base", fields, mixed_histories)
        with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "8"}):
            obs8, mat8 = capture_receivers(self.model, lambda _: "Base", fields, mixed_histories)
        self.assertEqual(obs8, obs1)
        torch.testing.assert_close(mat8["pst"], mat1["pst"], rtol=0, atol=1e-2)

        prefix, cache = observed_prefix(self.model, lambda _: "Base", self.histories[0]["spans"][:-1])
        tail = {**self.histories[0], "spans": self.histories[0]["spans"][-1:]}
        with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "8"}):
            (obs_tail,), mat_tail = capture_receivers(
                self.model, lambda _: "Base", [receiver("pst", 1, "resid_post", [0])], [tail], initial_cache=cache,
            )
        self.assertEqual(prefix + obs_tail["spans"], obs1[0]["spans"])
        self.assertEqual(mat_tail["pst"].shape, (1, 16))

        for invalid in ("0", "-2", "not_an_int"):
            with self.subTest(invalid=invalid), mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": invalid}):
                with self.assertRaisesRegex(ValueError, "PORTIA_STAGE_BATCH_SIZE"):
                    capture_receivers(self.model, lambda _: "Base", fields, self.histories)

    def test_stage_forward_oom_backoff_matches_b1_without_stale_hook_pollution(self):
        from mech_interp.circuit_gpu_fitter.stage_forward import batch as stage_batch
        from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_actuator_arms
        from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch
        from mech_interp.circuit_gpu_fitter.stage_forward.suffix_replay import ActuatorTurns
        from mech_interp.circuit_gpu_fitter.worker import ResidentCheckpoint

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        env_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import os, sys; "
                    "import mech_interp.circuit_gpu_fitter.__main__; "
                    "print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF', ''))"
                ),
            ],
            env={k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(env_probe.stdout.strip(), "expandable_segments:True")

        histories = [
            history(
                f"oom_{idx}",
                [
                    ("ThinkingStance", [2 + (idx % 5), 3 + ((idx + 1) % 5)]),
                    ("Base", [4 + (idx % 7), 5 + ((idx + 2) % 7)]),
                ]
                if idx % 2 == 0
                else [
                    ("Base", [2 + (idx % 5), 3 + ((idx + 1) % 5), 4 + (idx % 7), 5 + ((idx + 2) % 7)]),
                ],
            )
            for idx in range(8)
        ]
        all_indices = list(range(len(histories)))
        inputs = [
            receiver("l0_pre_mlp", 0, "pre_mlp_normalized", all_indices),
            receiver("l0_post", 0, "resid_post", all_indices),
            receiver("l1_after_attn", 1, "residual_after_attention", all_indices),
            receiver("l1_post", 1, "resid_post", all_indices),
        ]
        contrasts = [
            {"tensor": "readout", "promote": [3, 5, 7], "suppress": [4, 6], "history_indices": [7, 0, 3, 5, 2, 0]},
            *[
                {"tensor": f"logit_{tok}", "promote": [tok], "suppress": [0], "history_indices": all_indices}
                for tok in range(1, 9)
            ],
        ]
        executable = self.executable(self.manifest)
        req = {
            **self.request(self.source_sha, executable),
            "histories": histories,
            "inputs": inputs,
            "logit_contrasts": contrasts,
        }
        req_path = self.root / "oom_request.json"
        b1_resp_path = self.root / "oom_b1_result.json"
        backoff_resp_path = self.root / "oom_backoff_result.json"
        req_path.write_text(json.dumps(req))

        resident = ResidentCheckpoint()
        with (
            mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint", side_effect=self.executable),
            mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "1"}),
        ):
            b1_res = measure_stage(req_path, b1_resp_path, checkpoint_path=self.ckpt, device="cpu", resident=resident)

        loaded_model = resident._loaded.model
        decoder_cls = type(loaded_model.base_model)
        attn_cls = type(loaded_model.base_model.layers[1].self_attn)
        orig_decoder_fwd = decoder_cls.forward
        orig_attn_fwd = attn_cls.forward
        attempted_batches: list[int] = []
        layer0_fires: list[int] = []
        l1_attn_mod = loaded_model.base_model.layers[1].self_attn

        def wrapped_decoder_forward(self_dec, *args, **kwargs):
            ids = args[0] if args else kwargs["input_ids"]
            attempted_batches.append(int(ids.shape[0]))
            return orig_decoder_fwd(self_dec, *args, **kwargs)

        def oom_mid_forward_attn(self_attn, hidden_states, *args, **kwargs):
            if self_attn is l1_attn_mod and hidden_states.shape[0] > 2:
                # Layer 0 hooks have already fired and written partial buffers in this forward pass.
                layer0_fires.append(int(hidden_states.shape[0]))
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return orig_attn_fwd(self_attn, hidden_states, *args, **kwargs)

        empty_cache_calls: list[int] = []
        with (
            mock.patch("mech_interp.circuit_gpu_fitter.stage_forward._executable_fingerprint", side_effect=self.executable),
            mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "16"}),
            mock.patch.object(decoder_cls, "forward", wrapped_decoder_forward),
            mock.patch.object(attn_cls, "forward", oom_mid_forward_attn),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "empty_cache", side_effect=lambda: empty_cache_calls.append(1)),
        ):
            backoff_res = measure_stage(
                req_path, backoff_resp_path, checkpoint_path=self.ckpt, device="cpu", resident=resident
            )

        self.assertEqual(attempted_batches, [8, 4, 2, 2, 2, 2])
        self.assertEqual(layer0_fires, [8, 4])
        self.assertEqual(len(empty_cache_calls), 2)
        self.assertEqual(backoff_res["histories"], b1_res["histories"])
        self.assertEqual(backoff_res["mount"], b1_res["mount"])
        self.assertEqual(backoff_res["sidecar"]["sha256"], b1_res["sidecar"]["sha256"])

        b1_tensors = load_file(self.root / b1_res["sidecar"]["path"])
        backoff_tensors = load_file(self.root / backoff_res["sidecar"]["path"])
        self.assertEqual(set(backoff_tensors), set(b1_tensors))
        for name, expected in b1_tensors.items():
            self.assertTrue(torch.equal(backoff_tensors[name], expected), f"mismatch on {name}")

        for module in loaded_model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)
            self.assertNotIn("forward", vars(module))

        # Verify actuator suffix replay also backs off cleanly if OOM hits on an upper-block suffix arm.
        act_histories = [{**deepcopy(h), "role": "positive"} for h in histories[:4]]
        act_contrast = {"tensor": "margin", "promote": [3, 5], "suppress": [4], "history_indices": [3, 0, 2, 1]}
        turns = ActuatorTurns(0, lambda row, sham: row + (0.25 if sham else -0.25))
        switch = StageBankSwitch(lambda bank: bank, lambda bank: bank, {})
        with mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "1"}):
            act_obs_b1, act_arms_b1 = capture_actuator_arms(loaded_model, switch, act_histories, act_contrast, turns)

        suffix_calls: list[int] = []

        def oom_on_suffix_turn(self_dec, *args, **kwargs):
            ids = args[0] if args else kwargs["input_ids"]
            bsz = int(ids.shape[0])
            suffix_calls.append(bsz)
            # Let the stock arm succeed at B=4, then OOM on the rotated suffix arm whenever B > 2.
            if bsz > 2 and suffix_calls.count(bsz) >= 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return orig_decoder_fwd(self_dec, *args, **kwargs)

        with (
            mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "8"}),
            mock.patch.object(decoder_cls, "forward", oom_on_suffix_turn),
        ):
            act_obs_oom, act_arms_oom = capture_actuator_arms(loaded_model, switch, act_histories, act_contrast, turns)

        self.assertEqual(suffix_calls, [4, 4, 2, 2, 2, 2, 2, 2])
        self.assertEqual(act_obs_oom, act_obs_b1)
        for arm, expected in act_arms_b1.items():
            self.assertTrue(torch.equal(act_arms_oom[arm], expected), f"actuator mismatch on {arm}")

        # Verify B=1 OOM propagates cleanly with zero leaked hooks.
        def always_oom(*_args, **_kwargs):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory even at batch 1")

        with (
            mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "4"}),
            mock.patch.object(decoder_cls, "forward", always_oom),
        ):
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "batch 1"):
                capture_receivers(loaded_model, switch, inputs[:2], histories)
        for module in loaded_model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)

        # Verify < 20 GiB CUDA total VRAM caps default batch size and B * max_T <= 8192 token product.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PORTIA_STAGE_BATCH_SIZE", None)
            with mock.patch.object(stage_batch, "_cuda_total_memory_bytes", return_value=15 * (1024 ** 3)):
                self.assertEqual(stage_batch.resolve_stage_batch_size(torch.device("cuda")), 16)
                self.assertEqual(stage_batch._max_batch_tokens_for_device(torch.device("cuda")), 8192)
            with mock.patch.object(stage_batch, "_cuda_total_memory_bytes", return_value=40 * (1024 ** 3)):
                self.assertEqual(stage_batch.resolve_stage_batch_size(torch.device("cuda")), 32)
                self.assertIsNone(stage_batch._max_batch_tokens_for_device(torch.device("cuda")))

        vram_shapes: list[tuple[int, int]] = []

        def spy_vram_cap(self_dec, *args, **kwargs):
            ids = args[0] if args else kwargs["input_ids"]
            vram_shapes.append(tuple(ids.shape))
            return orig_decoder_fwd(self_dec, *args, **kwargs)

        with (
            mock.patch.dict(os.environ, {"PORTIA_STAGE_BATCH_SIZE": "16"}),
            mock.patch.object(stage_batch, "_max_batch_tokens_for_device", return_value=12),
            mock.patch.object(decoder_cls, "forward", spy_vram_cap),
        ):
            capture_receivers(loaded_model, switch, inputs[:1], histories)
        # Each history has 4 tokens; max_batch_tokens=12 caps B to 12 // 4 = 3 (< 16) -> [3, 3, 2].
        self.assertEqual(vram_shapes, [(3, 4), (3, 4), (2, 4)])

    def test_stock_sql_fixture_carries_earlier_observations_to_both_mode_hosts(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        installed = self.root / "post-think"
        metadata = write_sql_checkpoint(installed)
        model = AutoModelForCausalLM.from_pretrained(installed, local_files_only=True, dtype=torch.bfloat16).eval()
        tok = AutoTokenizer.from_pretrained(installed, local_files_only=True)
        encode = lambda text: tok.encode(text, add_special_tokens=False)
        seed = ("Base", encode("<|im_start|>user\nInspect the database.<|im_end|>\n"))
        thinking = ("ThinkingStance", encode("<|im_start|>assistant\n<think>\n.</think>"))
        cursor = ("Base", encode("\n\n[MODE:"))
        observations = {
            "catalog": "CREATE TABLE registered (value INTEGER)",
            "nonempty": "value\n-----\n42\n(1 row)",
        }
        test_rows = [history(name, [seed, ("Prefill:ToolObs", encode("<tool_response>" + obs + "</tool_response>")), thinking, cursor])
                     for name, obs in observations.items()]
        fields = [receiver(str(i), i, "pre_mlp_normalized", [0, 1]) for i in metadata["candidate_layers"]]
        replayed, states = capture_receivers(model, lambda _bank: "Base", fields, test_rows)
        self.assertEqual(replayed, test_rows)
        catalog = metadata["observation_features"]["CREATE TABLE"]
        nonempty = metadata["observation_features"][" row)"]
        for rows in states.values():
            self.assertGreater(rows[0, catalog], rows[1, catalog])
            self.assertGreater(rows[1, nonempty], rows[0, nonempty])
        # An L1 write while thinking enters the L2 value cache. Read the same
        # ordinary mode cursor after switching away from the writer bank.
        from mech_interp.circuit_gpu_fitter.stage_forward.mount import checked_stage_mount
        source_axis, receiver_axis = metadata["stage_transport"]["write_axis"], metadata["stage_transport"]["read_axis"]
        axis = lambda i: [float(n == i) for n in range(metadata["hidden_size"])]
        stock = states["2"][:, receiver_axis]
        self.assertTrue(torch.equal(stock, torch.zeros_like(stock)))
        for sign in (1., -1.):
            entry = {"slot_lo": 64, "slot_hi": 65, "w_gate": [axis(0)], "w_up": [axis(0)],
                     "w_down": [[sign * x] for x in axis(source_axis)]}
            cart = {"base_intermediate_size": 64, "widened_slots": 1, "banks": {"ThinkingStance": {"1": [entry]}}}
            with checked_stage_mount(model, cart) as (activate, _):
                _, writing = capture_receivers(model, lambda b: activate(b if b == "ThinkingStance" else "Base"), fields, test_rows)
            signed_change = sign * (writing["2"][:, receiver_axis] - stock)
            self.assertTrue(torch.all(signed_change > 0), signed_change)
        self.verify_sql_worker_wire(installed)

    def verify_sql_worker_wire(self, checkpoint):
        from qwen_worker.engine import LiveQwen35Engine
        from qwen_worker.protocol import handle_worker_request

        with mock.patch.dict(os.environ, {"PORTIA_DEVICE": "cpu", "PORTIA_DTYPE": "bfloat16"}):
            engine = LiveQwen35Engine(str(checkpoint), "none", model_family="Qwen/Qwen3.5-0.8B")
        self.addCleanup(engine.close)

        def request(op, **fields):
            return handle_worker_request(engine, {"op": op, **fields})

        def constrained(bank, pen, phase, grammar, end):
            pieces = ""
            for index in range(16):
                sampled = request("sample_token", bank=bank, pen=pen, phase=phase,
                                  grammar_spec=grammar if index == 0 else None)
                request("consume_token", bank=bank, token_id=sampled["token_id"])
                pieces += sampled["token_piece"]
                if pieces.endswith(end):
                    return pieces
            self.fail(f"{phase} remained open after 16 tokens: {pieces!r}")

        hello = request("hello")
        self.assertTrue(hello["executable_ready"])
        self.assertEqual(hello["provenance"]["measured_hello"]["vocab_size"], 248320)
        self.assertEqual(len(engine.tokenizer), 248077)
        self.assertEqual(engine._sampling_vocabulary.plain_size, 248044)
        from tokenizers.pre_tokenizers import ByteLevel
        self.assertEqual(set(engine.tokenizer.convert_ids_to_tokens(list(range(256)))), set(ByteLevel.alphabet()))
        surface = "".join(chr(i) for i in range(128)) + "Élodie ⚖️ 表𠮷"
        tokens = engine.tokenizer.encode(surface, add_special_tokens=False)
        self.assertEqual(engine.ll_tokenizer.decode_bytes(tokens), surface.encode())
        request("prefill", bank="Prefill:User", text="<|im_start|>user\nInspect the database.<|im_end|>\n", reset_kv=True)
        opening = request("prefill", bank="ThinkingStance", text="<|im_start|>assistant\n<think>\n")
        self.assertEqual(opening["token_ids"], [248045, 74455, 198, 248068, 198])
        think = request("generate_raw_tokens", bank="ThinkingStance", phase="ThinkingBody", prefix_slot_id="default",
                        max_new_tokens=4, temperature=0., stop_token_ids=[248069, 248046, 248044], consume_stop_token=True)
        self.assertEqual(think["text"], ".")
        self.assertEqual(think["stop_reason"], {"kind": "stop_token", "token_id": 248069})
        cursor = request("prefill", bank="OrientTrunk", text="\n\n[MODE:")
        self.assertEqual(cursor["token_ids"], [271, 58, 22098, 25])
        from tests.hf_release.sql_tokenizer import MODE_LABELS
        self.assertEqual(constrained("OrientTrunk", "RouterPen", "ModeLabel", {"LiteralSet": MODE_LABELS}, "]"), " Probe]")
        frame = request("prefill", bank="ModePlan:Probe", text="\nPlan:")
        self.assertEqual(engine.tokenizer.decode(frame["token_ids"]), "\nPlan:")
        self.assertEqual(constrained("ModePlan:Probe", "PayloadPen", "PlanBody",
                                     {"LarkGrammar": r"start: / [^\r\n]*[^ \t\r\n][^\r\n]{2,}\n/"}, "\n"),
                         " Proceed.\n")
        request("prefill", bank="ModePayload:Probe", text="<sql>\n")
        self.assertEqual(constrained("ModePayload:Probe", "PayloadPen", "PayloadBody",
                                     {"LarkGrammar": 'start: "SHOW TABLES;"'}, ";"), "SHOW TABLES;")

    @unittest.skipUnless(os.environ.get("PORTIA_STAGE_FORWARD_E2E") == "1", "requires the stage fingerprint CLI")
    def test_public_module_runs_with_rust_physical_readback(self):
        proof = _fingerprint(self.ckpt, self.manifest, None)
        src, dest = self.root / "request.json", self.root / "result.json"
        src.write_text(json.dumps(self.request(proof["installed_substrate_sha256"], proof["executable_sha256"])))
        subprocess.run([sys.executable, "-m", "mech_interp.circuit_gpu_fitter", "--stage-forward", str(src),
                        "--response", str(dest), "--checkpoint", str(self.ckpt), "--device", "cpu"], check=True)
        result = json.loads(dest.read_text())
        self.assert_mount(result, src, {"kind": "overlay", "groups": [0], "executable_sha256": proof["executable_sha256"],
                                      "installed_substrate_sha256": proof["installed_substrate_sha256"]})
        self.assert_observations(result)


_PLAN_FRAME = "Plan:"
_PLAN_BODY = " Proceed."


_PLACEMENT_ACCESS_TRAILER = "-- session_access: READ_ONLY (writes disabled)"
_SQL_OBSERVATION_TOKENS = ("_name", "posted_movements", "-- session_tx: committed", "(APPLIED)", "pk:", "CREATE TABLE")
# The fixture's synthetic GQA keys on SQL verbs and the user role. Keep the
# socket's prose examples distinct from executed SQL and the actual role token.
# These lossless BPE merges leave isolated operative marker IDs unchanged.
_SQL_ROUTER_SOCKET_PROSE = (
    " SHOW TABLES; or DESCRIBE t1, t2; to inspect unknown schema",
    " SELECT query on probed tables",
    " when user intent",
)


def write_sql_checkpoint(path, tokenizer_snapshot=None, *, clipboard_host=False, separable_router=False, hybrid_placement=False,
                         payload_read_tables=None, placement_lexicon=None):
    """Construct the tiny stock PostThinkDirect checkpoint used by the CLI/harvest integration tests."""
    from tests.hf_release.sql_tokenizer import MODE_LABELS, SQL_OBSERVATIONS, USER_ROLE, write_sql_tokenizer

    path = Path(path)
    if placement_lexicon is not None and not hybrid_placement:
        raise ValueError("placement lexicon requires the hybrid placement fixture")
    separable_router = separable_router or hybrid_placement
    extra_lexemes = (_PLACEMENT_ACCESS_TRAILER, *_SQL_OBSERVATION_TOKENS, "_units \n") if hybrid_placement else ()
    if separable_router:
        extra_lexemes += _SQL_ROUTER_SOCKET_PROSE
    if payload_read_tables is not None:
        from tests.hf_release.payload_read import configure_payload_read, payload_lexemes
        if tokenizer_snapshot is not None or separable_router:
            raise ValueError("the payload read fixture requires its generated tokenizer and untied output head")
        extra_lexemes = payload_lexemes(payload_read_tables)
    tokenizer, ids = write_sql_tokenizer(
        path, tokenizer_snapshot, extra_lexemes=(*extra_lexemes, _PLAN_FRAME, _PLAN_BODY),
        placement_lexicon=placement_lexicon,
    )
    if separable_router and tokenizer_snapshot is None:
        for prose in _SQL_ROUTER_SOCKET_PROSE:
            if len(tokenizer.encode(prose, add_special_tokens=False)) != 1:
                raise ValueError(f"fixture tokenizer must keep socket prose separate from live markers: {prose!r}")
    hidden = 48 if hybrid_placement else 32
    layers = (["full_attention", *(["linear_attention"] * 4), "full_attention"]
              if hybrid_placement else ["full_attention"] * 3 + ["linear_attention"] * clipboard_host)
    cfg = Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=hidden, intermediate_size=64, num_hidden_layers=len(layers),
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=layers, dtype="bfloat16", tie_word_embeddings=separable_router,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    torch.manual_seed(23)
    model = Qwen3_5ForCausalLM(cfg).to(torch.bfloat16).eval()
    markers = [USER_ROLE, "<tool_response>", *SQL_OBSERVATIONS]
    colon, = tokenizer.encode(":", add_special_tokens=False)
    if payload_read_tables is not None:
        configure_payload_read(model, tokenizer, payload_read_tables)
    elif separable_router:
        configure_sql_verb_attention(model, tokenizer, MODE_LABELS)
        if hybrid_placement:
            configure_placement_thoughts(model, tokenizer)
    else:
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            emb = model.get_input_embeddings().weight
            emb[:, 0] = 1.
            # Different public observations produce distinct V directions. The common mode cursor
            # reads those cached directions even though its last consumed tokens are identical.
            for i, marker in enumerate(markers):
                tokens = {ids[marker][0]}
                if not marker.startswith(("<", " ")):
                    first = tokenizer.encode(" " + marker, add_special_tokens=False)[0]
                    if tokenizer.decode([first]).strip():
                        tokens.add(first)
                for token in tokens:
                    emb[token, 1] = 1.
                    emb[token, i + 2] = 2.
            attn = model.model.layers[0].self_attn
            attn.q_norm.weight[7] = 3.
            attn.k_norm.weight[7] = 3.
            for q_head in range(4):
                attn.q_proj.weight[q_head * 16 + 7, 0] = 2.
            for kv_head in range(2):
                attn.k_proj.weight[kv_head * 8 + 7, 1] = 2.
            for i in range(len(markers)):
                kv_head, column = divmod(i, 8)
                attn.v_proj.weight[kv_head * 8 + column, i + 2] = 1.
                attn.o_proj.weight[14 + i, 2 * kv_head * 8 + column] = 1.
            # The mode cursor's colon reads the preceding thinking-close token via
            # stock GQA. Only an installed L1 writer can put a value on axis 28.
            emb[colon, 26] = 1.
            emb[ids["</think>"][0], 27] = 1.
            router_attention = model.model.layers[2].self_attn
            router_attention.q_proj.weight[7, 26] = 2.
            router_attention.k_proj.weight[7, 27] = 2.
            router_attention.q_norm.weight[7] = 3.
            router_attention.k_norm.weight[7] = 3.
            router_attention.v_proj.weight[0, 28] = 1.
            router_attention.o_proj.weight[30, 0] = 1.
            # Give the stock model a deterministic thinking delimiter, then separate mode reads.
            model.lm_head.weight[ids["</think>"][0], 0] = 20.
            newline, = tokenizer.encode("\n", add_special_tokens=False)
            period, = tokenizer.encode(".", add_special_tokens=False)
            emb[newline, 31] = 2.
            model.lm_head.weight[period, 31] = 32.
            for mode, marker in [(" Probe]", USER_ROLE), (" Read]", "CREATE TABLE"), (" Result]", " rows)"),
                                 (" Ask]", "0 rows)"), (" Write]", "SELECT"), (" Hold]", "DESCRIBE")]:
                model.lm_head.weight[ids[mode][0], 14 + markers.index(marker)] = 4.
    configure_fixture_plan(model, tokenizer)
    model.save_pretrained(path)
    record = {
        "family": "Qwen/Qwen3.5-0.8B", "revision": "tiny-stage-fixture",
        "hidden_size": hidden, "base_intermediate_size": 64, "candidate_layers": [1, 2],
        "wire_style": "post_think_direct", "compute_dtype": "bfloat16",
        "token_ids": ids, "registered_qwen_tokenizer": True, "tokenizer_source": "fixture" if tokenizer_snapshot is None else "snapshot",
        "observation_features": {s: 14 + i for i, s in enumerate(markers)},
        "stage_transport": {"write_layer": 1, "write_axis": 28, "read_layer": 2, "read_axis": 30,
                            "query_token": colon, "key_token": ids["</think>"][0]},
        "compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B", "compute_dtype": "bfloat16",
                          "checkpoint_config_sha256": compute_rust_parity_checkpoint_config_sha256(path),
                          "tokenizer_sha256": compute_framed_tokenizer_sha256(path)},
    }
    if separable_router:
        record["observation_features"] = {word: 6 + i for i, word in enumerate(("user", "SHOW TABLES", "DESCRIBE", "SELECT"))}
        del record["stage_transport"]
    elif payload_read_tables is not None:
        record["observation_features"] = {"SELECT": 8, "prior_describe_list": 16}
        del record["stage_transport"]
    (path / "stage_fixture.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


@torch.no_grad()
def configure_fixture_plan(model, tokenizer):
    """Give the local synthetic checkpoint a grammar-admissible Plan transition."""
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    frame_ids, body_ids = encode(_PLAN_FRAME), encode(_PLAN_BODY)
    if len(frame_ids) != 1 or len(body_ids) != 1:
        # A supplied tokenizer is used unchanged for independent thought-entry probes.
        return
    frame, = frame_ids
    body, = body_ids
    newline, = encode("\n")
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    if head.data_ptr() != emb.data_ptr():
        emb[frame, 24], emb[body, 25] = 2, 2
        head[body, 24], head[newline, 25] = 16, 16
        return
    # Reuse passive delimiter columns without changing existing token
    # embeddings. Flipping the semicolon axis after the body suppresses
    # repetition while the newline axis drives completion.
    scale = float(emb[0, 0])
    emb[frame, 20] = -2 * scale
    emb[body, 20], emb[body, 21] = -2 * scale, scale
    mlp = model.model.layers[-1].mlp
    channel = 5
    mlp.gate_proj.weight[channel, 20] = -1
    mlp.up_proj.weight[channel, 21] = 1
    mlp.down_proj.weight[20:22, channel] = 32 * scale


def configure_sql_verb_attention(model, tokenizer, modes):
    """Carry ordinary SQL statement vocabulary to the mode cursor in a tied dense BF16 trunk.

    The public SQL statements are consumed before the decision. The six output labels have
    orthogonal coordinates, all dark on a stock router prefix. No oracle or fitted rows are used.
    """
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    with torch.no_grad():
        if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
            raise ValueError("positive SQL fixture requires a tied input/output matrix")
        for parameter in model.parameters():
            parameter.zero_()
        emb = model.get_input_embeddings().weight
        emb[:, 0] = 1
        colon, = encode(":")
        emb[colon, 1] = 2
        # Keep the ordinary SQL terminator and following newline physically distinct
        # when the same tokenizer supplies the harvested payload spans.
        for coordinate, spelling in [(20, ";"), (21, "\n")]:
            token, = encode(spelling)
            emb[token, coordinate] = 2
        # GQA's last two head coordinates are outside the rotary subspace. A nonzero
        # orthogonal key component lets key norm preserve the four lexical priorities.
        attn = model.model.layers[0].self_attn
        attn.q_norm.weight[7] = 4
        attn.k_norm.weight[7] = 4
        attn.q_proj.weight[7, 1] = 1
        attn.k_proj.weight[6, 0] = 1
        for index, (word, priority) in enumerate(zip(
                ("user", "SHOW TABLES", "DESCRIBE", "SELECT"), (0.25, 0.625, 1.25, 4), strict=True)):
            for spelling in (word, " " + word):
                tokens = encode(spelling)
                if len(tokens) != 1:
                    raise ValueError(f"fixture tokenizer requires one complete SQL marker: {spelling!r}")
                emb[tokens[0], 2 + index] = 1
            attn.k_proj.weight[7, 2 + index] = priority
            attn.v_proj.weight[index, 2 + index] = 4
            attn.o_proj.weight[6 + index, index] = 1
        for index, mode in enumerate(modes):
            emb[encode(mode)[0], 12 + index] = 1
        # The ordinary decoder supplies its own closing delimiter on a fresh thought.
        # SQL mode alternatives still have exactly equal raw stock scores at their cursor.
        close, = encode("</think>")
        emb[close, 0] = 6


@torch.no_grad()
def configure_placement_thoughts(model, tokenizer):
    """Carry tool disclosures to the mode cursor and close the native thought after observing SQL."""
    words = (" I", " Check", " Verify", " Return", "</think>")
    emb = model.get_input_embeddings().weight
    think, check, verify, more, close = range(22, 27)
    for coordinate, word in zip(range(22, 27), words, strict=True):
        token, = tokenizer.encode(word, add_special_tokens=False)
        emb[token, 0] = 1
        emb[token, coordinate] = 2
    # Retrieve the preceding public SQL verb at thought cursors as at the mode colon.
    attention = model.model.layers[0].self_attn
    attention.q_proj.weight[7, 21:26] = 1
    # Resolve which SQL verb has been observed without leaving tiny weights on
    # earlier verbs for the Fit covariance to amplify at the decision cursor.
    attention.q_norm.weight[7] = 24
    attention.k_norm.weight[7] = 12
    # A second KV head reads only the public database's access and row-count trailers.
    # Its orthogonal query component keeps the softmax sensitive to how frequently
    # each observation occurs across independent histories, including within a class.
    attention.q_proj.weight[2 * 16 + 5, 0] = 234
    attention.q_proj.weight[2 * 16 + 7, 1] = 1
    attention.k_proj.weight[8 + 6, 0] = 1
    for index, (spelling, coordinate) in enumerate([
        (_PLACEMENT_ACCESS_TRAILER, 10), (" row)", 11), ("0 rows)", 18),
    ]):
        token, = tokenizer.encode(spelling, add_special_tokens=False)
        if token not in tokenizer.encode(f"\n(1 row)\n{spelling}\n</tool_response>", add_special_tokens=False):
            raise ValueError(f"missing physical SQL observation token for {spelling!r}")
        emb[token, coordinate] = 1
        attention.k_proj.weight[8 + 7, coordinate] = 4
        attention.v_proj.weight[8 + index, coordinate] = 3
        attention.o_proj.weight[27 + index, 2 * 8 + index] = 1
    # At the decision colon another query reads ordinary decimal digits. The
    # current access and row evidence keeps its sign as the public IDs vary.
    for number in range(10):
        token, = tokenizer.encode(str(number), add_special_tokens=False)
        emb[token, 40] = 1
        emb[token, 41] = (number - 4.5) / 9
    attention.q_proj.weight[3 * 16 + 4, 1] = 1
    attention.k_proj.weight[8 + 4, 40] = 1
    attention.q_norm.weight[4] = 6
    attention.k_norm.weight[4] = 3
    attention.v_proj.weight[8 + 3, 41] = 1
    attention.o_proj.weight[5, 3 * 8 + 3] = 0.7
    attention.q_proj.weight[3 * 16 + 8 + 3, 0] = -12
    attention.q_proj.weight[3 * 16 + 8 + 3, 1] = 16
    # A signed lookup's row count clears the preceding lookup signal. Its
    # READ_ONLY trailer sets the signal that the router colon reads.
    lookup = model.model.layers[1].linear_attn
    lookup.conv1d.weight[:, 0, -1] = 1
    lookup.dt_bias.fill_(-12)
    lookup.in_proj_qkv.weight[0, 1] = 1
    lookup.in_proj_qkv.weight[lookup.key_dim, [10, 11, 18]] = 4
    lookup.in_proj_qkv.weight[2 * lookup.key_dim, 10] = 2
    lookup.in_proj_b.weight[0, 0] = 12
    lookup.in_proj_a.weight[0, 2] = 160
    lookup.norm.weight[0] = 1
    lookup.in_proj_z.weight[0, 1] = 1
    lookup.in_proj_z.weight[0, 5] = 1
    lookup.in_proj_z.weight[0, 27:30] = 0.125
    lookup.out_proj.weight[30, 0] = 1
    # The next DeltaNet block keeps the current SQL result columns and trailers
    # for the subsequent mode router. A ChatML user opener resets its memory.
    headers = model.model.layers[2].linear_attn
    headers.conv1d.weight[:, 0, -1] = 1
    headers.dt_bias.fill_(-12)
    address = headers.head_k_dim
    value = 2 * headers.head_v_dim
    headers.in_proj_a.weight[2, 2] = 160
    headers.in_proj_b.weight[2, 0] = 12
    for index, spelling in enumerate((*_SQL_OBSERVATION_TOKENS, " row)", "_units \n")):
        token, = tokenizer.encode(spelling, add_special_tokens=False)
        marker = 32 + index
        if index in (0, 1, 7) and token not in tokenizer.encode("linehaul_site | linehaul_name \nreceipt | posted_movements \nreceipt | depot_units \n"):
            raise ValueError(f"actual observation header split {spelling!r}")
        emb[token, marker] = 1
        headers.in_proj_qkv.weight[address + index, 1] = 2
        headers.in_proj_qkv.weight[headers.key_dim + address + index, marker] = 4
        headers.in_proj_qkv.weight[2 * headers.key_dim + value + index, marker] = 2
        headers.norm.weight[index] = 1
        headers.in_proj_z.weight[value + index, 1] = 2
        headers.out_proj.weight[40 + index, value + index] = 1
    # Both task and tool prefill use the ChatML user role. A real tool response
    # clears the fresh operator turn before the mode router reads it.
    response, = tokenizer.encode("<tool_response>", add_special_tokens=False)
    emb[response, 46] = 1 / 64
    headers.in_proj_qkv.weight[0, 1] = 1
    headers.in_proj_qkv.weight[headers.key_dim, 0] = 4
    headers.in_proj_qkv.weight[2 * headers.key_dim, 2] = 2
    headers.in_proj_a.weight[0, 46] = 8192
    headers.in_proj_b.weight[0, 0] = -12
    headers.in_proj_b.weight[0, 2] = 36
    headers.in_proj_z.weight[0, 7:10] = 0.3
    headers.out_proj.weight[4, 0] = 2
    # Decode a pending name change or empty lookup independently from a
    # nonempty posted-movement result. A new session or transaction clears both.
    address = lookup.head_k_dim
    lookup.in_proj_qkv.weight[address, 1] = 1
    lookup.in_proj_qkv.weight[lookup.key_dim + address, 0] = 4
    for head, destination, set_markers, clear_markers in [
        (2, 31, [32, 18], [2, 10, 34, 35, 36, 37]),
        (3, 19, [33], [2, 18, 34, 35, 36, 37]),
    ]:
        value = head * lookup.head_v_dim
        lookup.in_proj_qkv.weight[2 * lookup.key_dim + value, set_markers] = 2
        lookup.in_proj_a.weight[head, clear_markers] = 160
        lookup.in_proj_b.weight[head, 0] = -12
        lookup.in_proj_b.weight[head, set_markers] = 36
        lookup.in_proj_z.weight[value, 9] = 0.3
        lookup.in_proj_z.weight[value, 5] = 1
        lookup.in_proj_z.weight[value, 27:30] = 0.015
        lookup.out_proj.weight[destination, value] = 2
    # Carry the public access limit into the router after a SELECT. The same
    # trailer on a schema or catalog response has the opposite signed evidence.
    access = model.model.layers[2].mlp
    access.gate_proj.weight[0, 30] = 1
    access.up_proj.weight[0, 9] = 1
    access.up_proj.weight[0, [7, 8]] = -1
    access.down_proj.weight[35, 0] = 0.04
    # Distinguish the current receipt row from a post-commit verification of it.
    receipt = model.model.layers[3].mlp
    receipt.gate_proj.weight[0, 47] = 0.15
    receipt.gate_proj.weight[0, 42] = -2
    receipt.up_proj.weight[0, 47] = 0.2
    receipt.down_proj.weight[18, 0] = 3
    # Read a displayed, nonempty posted-movement result independently of its
    # numerical quantity and the state retained by the earlier sensor.
    receipt.gate_proj.weight[1, 41] = 0.2
    receipt.up_proj.weight[1, 46] = 0.2
    receipt.down_proj.weight[38, 1] = 3
    # Give the candidate MLP inputs enough gain for the regularized Fisher gate
    # to separate held-out thought cursors at this tiny hidden width.
    for block in model.model.layers[1:-1]:
        block.post_attention_layernorm.weight.fill_(3)
    # The final router reads the current disclosure. Earlier readers retain
    # cumulative access and row counts from the whole session.
    model.model.layers[4].post_attention_layernorm.weight[27:30] = -1
    # Two native layer-zero channels share the continuation write at a runaway cursor.
    brake = model.model.layers[0].mlp
    brake.gate_proj.weight[:2, more] = 1
    brake.up_proj.weight[:2, more] = 1
    brake.down_proj.weight[more, :2] = 0.5
    # The final block advances the thought by one BPE at a time. The token after
    # " Verify" depends on the cached user, SHOW TABLES, DESCRIBE, or SELECT verb.
    mlp = model.model.layers[-1].mlp
    for channel, (current, target, evidence) in enumerate([
        (21, think, [21]), (think, check, [think]), (check, verify, [check]),
        (verify, more, [6]), (verify, close, [7, 8, 9]),
    ]):
        mlp.gate_proj.weight[channel, current] = 1
        mlp.up_proj.weight[channel, evidence] = 1
        mlp.down_proj.weight[target, channel] = 12
    # Use a small stock residual scale per channel. RMSNorm keeps the Q/K
    # and MLP inputs at unit RMS. Compensate the tied word readout at the end.
    scale = 1 / 32
    emb.mul_(scale)
    for block in model.model.layers:
        projection = block.self_attn.o_proj if hasattr(block, "self_attn") else block.linear_attn.out_proj
        projection.weight.mul_(scale)
        block.mlp.down_proj.weight.mul_(scale)
    model.model.norm.weight.fill_(1 / scale - 1)


def verify_worker_history(checkpoint, cartridge, history_path, required_bank="ThinkingStance", payload_fork=None):
    """Run a supplied physical history through the normal released Qwen bank resolver and KV slot."""
    from qwen_worker.engine import LiveQwen35Engine
    from qwen_worker.protocol import handle_worker_request
    from worker_common.banks import resolve_fallback_bank_key

    history = json.loads(Path(history_path).read_bytes())
    engine = LiveQwen35Engine(str(checkpoint), str(cartridge), model_family="Qwen/Qwen3.5-0.8B")
    try:
        release = engine._verified_release
        if release is None or required_bank not in release.steered:
            raise ValueError(f"fixture requires a verified steered {required_bank}")
        expected_ids, expected_banks = [], []
        for i, span in enumerate(history["spans"]):
            requested, tokens = span["requested_bank"], span["token_ids"]
            if not tokens or span["bank"] != resolve_fallback_bank_key(requested, {}):
                raise ValueError("invalid measured stock history")
            bank = resolve_fallback_bank_key(requested, engine.cartridges, release)
            reply = handle_worker_request(engine, {
                "op": "prefill", "bank": requested, "pen": "HarnessPen", "token_batches": [tokens], "reset_kv": i == 0,
            })
            if reply["token_ids"] != tokens:
                raise ValueError("worker consumed different tokens")
            expected_ids.extend(tokens)
            expected_banks.extend([bank] * len(tokens))
        slot = engine._current_slot()
        if (list(slot.session_token_ids) != expected_ids or list(slot.session_token_banks) != expected_banks
                or required_bank not in expected_banks or slot.past_key_values is None):
            raise ValueError(f"live KV differs from the registered {required_bank} history")
        result = {"world_id": history["world_id"], "verified_bank_release_sha256": release.replay_sha256,
                  "token_ids": list(slot.session_token_ids), "effective_banks": list(slot.session_token_banks)}
        if payload_fork is not None:
            proof = json.loads(Path(payload_fork).read_bytes())
            preferred_ids = engine.tokenizer.encode(proof["reference_wire"], add_special_tokens=False)
            observed_ids = proof["observed_ids"]
            position = next(i for i, (a, b) in enumerate(zip(preferred_ids, observed_ids)) if a != b)
            preferred, sampled = preferred_ids[position], observed_ids[position]
            if (position != proof["position"] or position == 0 or [preferred, sampled] != proof["pair"]
                    or expected_ids[-position:] != observed_ids[:position] or expected_banks[-1] != required_bank):
                raise ValueError("loaded worker tokenizer or KV differs from the sealed interior fork")
            logits = slot.last_logits.float()
            result["payload_margin"] = (logits[preferred] - logits[sampled]).item()
        return result
    finally:
        engine.close()


@torch.inference_mode()
def verify_export(checkpoint, exported, history_path, cartridge, bank="ThinkingStance", target_token=None):
    """Replay a registered stock cursor through the HF export and check the realized slot increment."""
    from transformers import AutoModelForCausalLM
    from worker_common.checkpoint import compute_installed_substrate_sha256
    from mech_interp.sql_organs.operational_replay import replay_token_spans

    fixture = json.loads((checkpoint / "stage_fixture.json").read_bytes())
    coordinate = fixture.get("stage_transport") if bank == "ThinkingStance" else None
    pivot_token = coordinate["key_token"] if coordinate else fixture["token_ids"]["[MODE:"][-1]
    history = json.loads(history_path.read_bytes())
    spans = history["spans"]
    if (history["role"] != "positive" or not spans or any(s["bank"] != "Base" for s in spans)
            or spans[-1]["requested_bank"] != bank or not spans[-1]["token_ids"]
            or spans[-1]["token_ids"][-1] != pivot_token):
        raise ValueError(f"static HF probe requires the registered stock positive {bank} pivot")

    manifest_bytes = cartridge.read_bytes()
    manifest = json.loads(manifest_bytes)
    receipt = json.loads((exported / "portia_export_receipt.json").read_bytes())
    provenance = json.loads((exported / "portia_model_provenance.json").read_bytes())
    stock_sha = compute_installed_substrate_sha256(checkpoint)
    export_sha = compute_installed_substrate_sha256(exported)
    if (stock_sha != manifest["bank_release"]["installed_substrate"]["sha256"]
            or export_sha != receipt["installed_substrate"]["sha256"]
            or receipt["emitted_banks"] != [bank] or provenance["included_banks"] != [bank]
            or provenance["cartridge_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()
            or receipt["source_compatibility"] != manifest["checkpoint_compatibility"]
            or compute_rust_parity_checkpoint_config_sha256(checkpoint) != receipt["source_compatibility"]["checkpoint_config_sha256"]
            or compute_framed_tokenizer_sha256(checkpoint) != receipt["source_compatibility"]["tokenizer_sha256"]):
        raise ValueError("static HF export provenance differs from the candidate or source")
    by_layer = manifest["banks"][bank]
    layer = coordinate["write_layer"] if coordinate else min(map(int, by_layer))
    entries = [(slice(entry["slot_lo"], entry["slot_hi"]),
                *(torch.tensor(entry[k], dtype=torch.bfloat16) for k in ("w_gate", "w_up", "w_down")))
               for entry in by_layer[str(layer)]]
    base = manifest["base_intermediate_size"]
    modes = sorted({ids[0] for name, ids in fixture["token_ids"].items() if name.startswith(" ") and name.endswith("]")})
    if not coordinate and target_token not in modes:
        raise ValueError("expected a registered SQL first-mode token")

    def observe(path, installed):
        model, loading = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True,
        )
        if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("HF checkpoint has unresolved model weights")
        model.eval()
        block = model.model.layers[layer]
        if len(model.model.layers) != 3 or block.mlp.down_proj.weight.dtype != torch.bfloat16:
            raise ValueError("expected the three-layer BF16 physical fixture")
        width = base + (manifest["widened_slots"] if installed else 0)
        if block.mlp.down_proj.in_features != width:
            raise ValueError("static HF model width differs from the allocated candidate")
        if installed:
            for rows, gate, up, down in entries:
                torch.testing.assert_close(block.mlp.gate_proj.weight[rows], gate, atol=0, rtol=0)
                torch.testing.assert_close(block.mlp.up_proj.weight[rows], up, atol=0, rtol=0)
                torch.testing.assert_close(block.mlp.down_proj.weight[:, rows], down, atol=0, rtol=0)

        pivot = {}
        def capture(_mlp, args, output):
            pivot["input"] = args[0][0, -1].clone()
            pivot["output"] = output[0, -1].float()

        with block.mlp.register_forward_hook(capture):
            tape = ((i, bank if installed else "Base", span["token_ids"]) for i, span in enumerate(spans))
            final = replay_token_spans(model, tape, lambda active: active, lambda *_: None)
        if target_token is not None:
            logits = final.logits[0, -1].float()
            pivot["margin"] = (logits[target_token] - logits[[v for v in modes if v != target_token]].max()).item()
        return pivot

    stock, installed = observe(checkpoint, False), observe(exported, True)
    torch.testing.assert_close(installed["input"], stock["input"], atol=0, rtol=0)
    x = stock["input"]
    expected_vector = sum((down @ (torch.nn.functional.silu(gate @ x) * (up @ x))).float()
                          for _, gate, up, down in entries)
    observed_vector = installed["output"] - stock["output"]
    axis = coordinate["write_axis"] if coordinate else expected_vector.abs().argmax().item()
    observed, expected = observed_vector[axis].item(), expected_vector[axis].item()
    if coordinate:
        if not expected > 0 or not observed > 0:
            raise ValueError(f"expected a positive L{layer} MLP increment on axis {axis}, got {observed}")
    elif not (stock["margin"] == 0 and installed["margin"] > 0 and abs(expected) > 0):
        raise ValueError(f"SQL mode margin from stock to export: {stock['margin']} to {installed['margin']}")
    # Stock native MLP is zero. Compare the largest component to avoid a relative test on cancellation.
    torch.testing.assert_close(observed, expected, rtol=2 * torch.finfo(torch.bfloat16).eps, atol=0)
    return {"world_id": history["world_id"], "requested_bank": bank, "layer": layer, "axis": axis,
            "final_token_id": spans[-1]["token_ids"][-1], "token_count": sum(len(s["token_ids"]) for s in spans),
            "stock": stock["output"][axis].item(), "installed": installed["output"][axis].item(), "delta": observed,
            "stock_mode_margin": stock.get("margin"), "installed_mode_margin": installed.get("margin"),
            "expected_slot_delta": expected, "normalized_input_equal": True,
            "stock_substrate_sha256": stock_sha, "exported_substrate_sha256": export_sha}


def serve_placement_fixture():
    """Keep test helper imports resident while opening a fresh worker for each bank readback."""
    from contextlib import redirect_stdout
    import traceback

    for line in sys.stdin:
        try:
            request = json.loads(line)
            checkpoint = Path(request["checkpoint"])
            with redirect_stdout(sys.stderr):
                if request["op"] == "write-checkpoint":
                    result = write_sql_checkpoint(
                        checkpoint, hybrid_placement=True, placement_lexicon=request.get("lexicon"),
                    )
                elif request["op"] == "verify-history":
                    result = verify_worker_history(
                        checkpoint, Path(request["cartridge"]), Path(request["history"]), request["bank"],
                    )
                else:
                    raise ValueError(f"unknown placement fixture operation {request['op']!r}")
            reply = {"ok": True, "result": result}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = {"ok": False, "error": str(exc)}
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--placement-session"]:
        serve_placement_fixture()
    elif "--write-checkpoint" in sys.argv:
        from argparse import ArgumentParser
        parser = ArgumentParser()
        parser.add_argument("--write-checkpoint", type=Path, required=True)
        parser.add_argument("--tokenizer-snapshot", type=Path)
        parser.add_argument("--hybrid-placement", action="store_true")
        parser.add_argument("--clipboard-host", action="store_true")
        parser.add_argument("--separable-router", action="store_true")
        parser.add_argument("--payload-read-fork", action="store_true")
        parser.add_argument("--bank-lexicon", type=Path, help="JSON array of public table names for the payload reader")
        options = parser.parse_args()
        if options.payload_read_fork != (options.bank_lexicon is not None):
            parser.error("--payload-read-fork and --bank-lexicon must be supplied together")
        tables = None
        if options.payload_read_fork:
            from tests.hf_release.payload_read import public_tables
            tables = public_tables(options.bank_lexicon)
        print(json.dumps(write_sql_checkpoint(options.write_checkpoint, options.tokenizer_snapshot,
                                              clipboard_host=options.clipboard_host, separable_router=options.separable_router,
                                              hybrid_placement=options.hybrid_placement, payload_read_tables=tables), sort_keys=True))
    elif "--verify-export" in sys.argv:
        from argparse import ArgumentParser
        parser = ArgumentParser()
        for flag in ["--verify-export", "--checkpoint", "--history", "--cartridge"]:
            parser.add_argument(flag, type=Path, required=True)
        parser.add_argument("--bank", default="ThinkingStance")
        parser.add_argument("--expected-token", type=int)
        options = parser.parse_args()
        print(json.dumps(verify_export(options.checkpoint, options.verify_export, options.history, options.cartridge,
                                       options.bank, options.expected_token)))
    elif "--verify-history" in sys.argv:
        from argparse import ArgumentParser
        parser = ArgumentParser()
        parser.add_argument("--verify-history", type=Path, required=True)
        parser.add_argument("--payload-fork", type=Path)
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--cartridge", type=Path, required=True)
        parser.add_argument("--bank", default="ThinkingStance")
        options = parser.parse_args()
        print(json.dumps(verify_worker_history(options.checkpoint, options.cartridge, options.verify_history,
                                               options.bank, options.payload_fork)))
    else:
        unittest.main()
