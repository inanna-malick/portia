"""Synthetic physical row readback through both stage mounting entry points."""
from copy import deepcopy
import hashlib
import struct
import unittest
from unittest.mock import patch

import torch
from torch import nn

from mech_interp.circuit_gpu_fitter.stage_forward import _projected_resolver
from mech_interp.circuit_gpu_fitter.stage_forward.mount import checked_exported_stage_mount, checked_stage_mount
from mech_interp.model_hooks import CartridgeBankMounter
from portia_schemas._json import Field
from worker_common.banks import copy_qwen_mlp_slot_entries


def model_at(width, dtype=torch.float32):
    model = nn.Module()
    block = nn.Module()
    block.mlp = nn.Module()
    block.mlp.gate_proj = nn.Linear(2, width, bias=False, dtype=dtype)
    block.mlp.up_proj = nn.Linear(2, width, bias=False, dtype=dtype)
    block.mlp.down_proj = nn.Linear(width, 2, bias=False, dtype=dtype)
    model.layers = nn.ModuleList([block])
    with torch.no_grad():
        for value in model.parameters():
            value.zero_()
    return model


def entry(slot, scale):
    return {"slot_lo": slot, "slot_hi": slot + 1, "w_gate": [[scale, 0.]], "w_up": [[0., scale]],
            "w_down": [[scale], [-scale]]}


def manifest():
    # Model rows start at zero. Write each selected source triplet in Rust's per-slot order.
    source = hashlib.sha256(b"portia-native-base-triplet-v1\0" + struct.pack("<QQQ", 0, 2, 2))
    for index in (2, 0):
        source.update(struct.pack("<Q6H", index, 0, 0, 0, 0, 0, 0))
    return {
        "base_intermediate_size": 3,
        "widened_slots": 3,
        "permanent_static": {"0": [entry(3, 2.)]},
        "banks": {"OrientTrunk": {"0": [entry(4, 3.)]}, "ModePayload:Result": {"0": [entry(4, 4.)]}},
        "native_slot_replacements": [{
            "layer_index": 0, "slot_indices": [2, 0], "gate_rows": [7., 8., 9., 10.],
            "up_rows": [11., 12., 13., 14.], "down_cols": [15., 16., 17., 18.],
            "expected_base_triplet_sha256": source.hexdigest(),
        }],
    }


class StageMount(unittest.TestCase):
    def test_empty_projected_bank_routes_to_stock(self):
        plan = {"protocol": "qwen_post_think_direct", "steered_banks": ["ThinkingStance"],
                "declared_base_passthrough_banks": ["Base", "OrientTrunk"]}
        cart = {"banks": {"ThinkingStance": {"1": []}, "OrientTrunk": {}}}
        for placement in ({"kind": "permanent_static"}, {"kind": "routed", "bank_routing_plan": plan}):
            resolve = _projected_resolver(cart, Field(placement))
            self.assertEqual(resolve("ThinkingStance"), "Base")
            self.assertEqual(resolve("OrientTrunk"), "Base")

    def test_every_bank_and_noncontiguous_native_slots_read_back_and_restore(self):
        model = model_at(3)
        cart = manifest()
        with checked_stage_mount(model, cart) as (activate, readback):
            self.assertEqual(readback, cart)
            self.assertIsNot(readback, cart)
            mlp = model.layers[0].mlp
            self.assertEqual(mlp.down_proj.weight[:, 2].tolist(), [15., 17.])
            self.assertEqual(mlp.down_proj.weight[:, 0].tolist(), [16., 18.])
            for name, expected in [("OrientTrunk", 3.), ("ModePayload:Result", 4.), ("ModePlan:Ask", 0.)]:
                self.assertEqual(activate(name), name)
                self.assertEqual(mlp.gate_proj.weight[4].tolist(), [expected, 0.])
                self.assertEqual(mlp.gate_proj.weight[3].tolist(), [2., 0.])
            with self.assertRaises(ValueError):
                activate("unknown")
        self.assertEqual(model.layers[0].mlp.gate_proj.weight.shape, (3, 2))
        self.assertTrue(all(not x.count_nonzero() for x in model.parameters()))
        with checked_stage_mount(model, None) as (activate, readback):
            self.assertIsNone(readback)
            self.assertEqual(activate("OrientTrunk"), "OrientTrunk")

    def test_rejects_corrupted_or_unsupported_projection(self):
        for mutation, message in [
            (lambda doc: doc["native_slot_replacements"][0].update(expected_base_triplet_sha256="f"*64), "triplet digest"),
            (lambda doc: doc["native_slot_replacements"][0]["gate_rows"].__setitem__(0, 7.01), "coefficients"),
            (lambda doc: doc["banks"]["OrientTrunk"]["0"].__setitem__(0, entry(3, 1.)), "overlap"),
            (lambda doc: doc.update(pin_intents=[{}]), "verified exported checkpoint"),
            (lambda doc: doc.update(vocab_patches=[{}]), "vocabulary"),
        ]:
            with self.subTest(expected=message):
                model = model_at(3, torch.bfloat16)
                cart = manifest()
                mutation(cart)
                with self.assertRaisesRegex(ValueError, message), checked_stage_mount(model, cart):
                    self.fail("invalid stage projection yielded to replay")
                self.assertEqual(model.layers[0].mlp.gate_proj.weight.shape, (3, 2))
                self.assertTrue(all(not x.count_nonzero() for x in model.parameters()))

        model = model_at(3)
        original_mount = CartridgeBankMounter.mount
        def faulty_mount(mounter, bank):
            original_mount(mounter, bank)
            if bank == "OrientTrunk":
                mounter.layers[0].mlp.down_proj.weight[1, 5] = 1.
        with patch.object(CartridgeBankMounter, "mount", faulty_mount):
            with self.assertRaisesRegex(ValueError, "unallocated widened row"), checked_stage_mount(model, manifest()):
                self.fail("ambient write escaped the bank readback")
        self.assertTrue(all(not x.count_nonzero() for x in model.parameters()))

    def test_exported_native_static_stays_installed_across_bank_overlays(self):
        model = model_at(6)
        mlp = model.layers[0].mlp
        cart = manifest()
        native, = cart["native_slot_replacements"]
        slots = native["slot_indices"]
        with torch.no_grad():
            copy_qwen_mlp_slot_entries(mlp, cart["permanent_static"]["0"], torch_mod=torch)
            mlp.gate_proj.weight[slots] = torch.tensor(native["gate_rows"]).reshape(2, 2)
            mlp.up_proj.weight[slots] = torch.tensor(native["up_rows"]).reshape(2, 2)
            mlp.down_proj.weight[:, slots] = torch.tensor(native["down_cols"]).reshape(2, 2)
        before = deepcopy(model.state_dict())
        with self.assertRaisesRegex(RuntimeError, "end capture"):
            with checked_exported_stage_mount(model, cart) as (activate, readback):
                self.assertEqual(readback, cart)
                self.assertEqual(activate("OrientTrunk"), "OrientTrunk")
                self.assertEqual(mlp.gate_proj.weight[4].tolist(), [3., 0.])
                raise RuntimeError("end capture")
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)
        for slot, message in [(4, "unallocated widened row"), (3, "coefficients"), (0, "coefficients")]:
            with self.subTest(slot=slot), torch.no_grad():
                model.load_state_dict(before)
                mlp.up_proj.weight[slot, 0] = 123.
                with self.assertRaisesRegex(ValueError, message), checked_exported_stage_mount(model, cart):
                    self.fail("corrupt exported baseline yielded to replay")


class NativeStageMux(unittest.TestCase):
    """The same native and widened rows execute on scalar and mixed stage paths."""

    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def _checkpoint_and_cart(self, dtype):
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        with torch.random.fork_rng(), torch.no_grad():
            torch.manual_seed(101)
            config = Qwen3_5TextConfig(
                vocab_size=32, hidden_size=16, intermediate_size=24,
                num_hidden_layers=2, layer_types=["linear_attention", "full_attention"],
                num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
                linear_value_head_dim=8, linear_conv_kernel_dim=4,
            )
            model = Qwen3_5ForCausalLM(config).to(dtype=dtype).eval()
            for weight in model.parameters():
                if weight.ndim >= 2:
                    weight.normal_(0.0, 0.17)
            mlp = model.model.layers[0].mlp
            d = config.hidden_size
            slots = (3, 7)
            gate = mlp.gate_proj.weight[list(slots)]
            up = mlp.up_proj.weight[list(slots)]
            down = mlp.down_proj.weight[:, list(slots)]
            source = hashlib.sha256(b"portia-native-base-triplet-v1\0" + struct.pack("<QQQ", 0, d, len(slots)))
            for slot, g, u, w in zip(slots, gate, up, down.T, strict=True):
                source.update(struct.pack("<Q", slot))
                for coef in (g, u, w):
                    bits = torch.where(coef == 0, 0., coef).to(torch.bfloat16)
                    source.update(bits.contiguous().view(torch.uint16).numpy().astype("<u2", copy=False).tobytes())

            def rounded(t):
                return t.to(dtype).float().tolist()

            def widened(slot, sign):
                return {
                    "slot_lo": slot, "slot_hi": slot + 1,
                    "w_gate": rounded(0.21 * torch.randn(1, d)),
                    "w_up": rounded(0.19 * torch.randn(1, d)),
                    "w_down": rounded(sign * 0.15 * torch.randn(d, 1)),
                }

            new_gate = gate.flip((1,))
            new_up = -up
            new_down = -down
            # Fully remove one nonzero original down write. The other slot
            # replaces gate, up, and down with signed coefficient changes.
            new_down[:, 0] = 0.
            native = {
                "layer_index": 0, "slot_indices": list(slots),
                "gate_rows": rounded(new_gate.flatten()), "up_rows": rounded(new_up.flatten()),
                "down_cols": rounded(new_down.flatten()), "expected_base_triplet_sha256": source.hexdigest(),
            }
            cart = {
                "base_intermediate_size": 24, "widened_slots": 2,
                "banks": {
                    "ThinkingStance": {"0": [widened(24, 1)]},
                    "OrientTrunk": {"0": [widened(24, -1)]},
                },
                "permanent_static": {"0": [widened(25, 1)]},
                "native_slot_replacements": [native],
            }
        return model, cart

    @staticmethod
    def _histories():
        def row(world, fold, ids, banks):
            return {
                "world_id": world, "fold": fold, "pack": "test", "role": "positive",
                "spans": [{"bank": "Base", "requested_bank": bank, "token_ids": tokens}
                          for tokens, bank in zip(ids, banks, strict=True)],
            }
        a = row("a", "fit", [[3, 5], [7]], ["Base", "ThinkingStance"])
        b = row("b", "guard", [[11], [13, 15], [17, 19]], ["ThinkingStance", "OrientTrunk", "Base"])
        c = {**deepcopy(a), "world_id": "c", "fold": "guard"}
        return [a, b, c]

    def _stage_and_placement(self, model, switch, *, atol, rtol):
        from mech_interp.circuit_gpu_fitter.stage_forward.batch import _resolve_bank_mux
        from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_receivers
        from mech_interp.circuit_gpu_fitter.stage_forward.placement import measure_probe

        histories = self._histories()
        indices = list(range(len(histories)))
        fields = [
            {"tensor": "post_l0", "layer": 0, "hook": "resid_post", "history_indices": indices},
            {"tensor": "pre_mlp_l1", "layer": 1, "hook": "pre_mlp_normalized", "history_indices": indices},
        ]
        contrasts = [{"tensor": "margin", "promote": [3, 4], "suppress": [5], "history_indices": indices}]
        forward = {
            "pass": "predecessors", "histories": histories,
            "checkpoint": {"compatibility": {"canonical_model_family": "Qwen/Qwen3.5-0.8B"}},
        }
        mount = {"groups": [0], "executable_sha256": "a" * 64}
        request = Field({
            "schema_version": "portia-stage-placement-probe-v1",
            "probe": {"rule": "motor", "site": "0", "role": "actuator_transmission",
                      "allocation_sha256": "b" * 64, "predecessor_groups": [0]},
            "forward": forward, "history_indices": indices, "contrast": {"promote": 3, "suppress": 5},
        })

        with patch("mech_interp.circuit_gpu_fitter.stage_forward.hooks.capture_receivers_batched", return_value=False):
            expected_stage, expected_rows = capture_receivers(model, switch, fields, histories, logit_contrasts=contrasts)
            expected_probe, expected_placement = measure_probe(request, model, switch, forward, {}, mount)

        shapes = []
        decoder = type(model.base_model)
        original = decoder.forward

        def measured(dec, *args, **kwargs):
            shapes.append(tuple(kwargs["input_ids"].shape))
            return original(dec, *args, **kwargs)

        with patch.object(decoder, "forward", measured), patch.dict("os.environ", {"PORTIA_STAGE_BATCH_SIZE": "8"}):
            observed_stage, rows = capture_receivers(model, switch, fields, histories, logit_contrasts=contrasts)
            self.assertEqual(shapes, [(2, 5)])  # Three registrations, only two distinct schedules.
            shapes.clear()
            observed_probe, placement = measure_probe(request, model, switch, forward, {}, mount)
            self.assertEqual(shapes, [(2, 5)] * 3)  # Stock, turn, sham, each deduplicated.

        self.assertEqual(observed_stage, expected_stage)
        self.assertEqual(observed_probe, expected_probe)
        for key in expected_rows:
            torch.testing.assert_close(rows[key], expected_rows[key], atol=atol, rtol=rtol)
            self.assertTrue(torch.equal(rows[key][0], rows[key][2]))
        self.assertEqual(placement["probe"], expected_placement["probe"])
        self.assertEqual(placement["upstream_executable_sha256"], expected_placement["upstream_executable_sha256"])
        metric, expected = placement["measurement"], expected_placement["measurement"]
        self.assertEqual({k: v for k, v in metric.items() if k != "worlds"},
                         {k: v for k, v in expected.items() if k != "worlds"})
        self.assertEqual(metric["worlds"]["a"], metric["worlds"]["c"])
        for world, reference in expected["worlds"].items():
            for arm, value in reference.items():
                self.assertAlmostEqual(metric["worlds"][world][arm], value, delta=atol + abs(value) * rtol)
        return _resolve_bank_mux(model.model.layers, switch, ["Base", "ThinkingStance", "OrientTrunk"])

    def test_checked_permanent_native_replacement_and_banked_widening_share_real_batches(self):
        from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch

        model, cart = self._checkpoint_and_cart(torch.float32)
        before = deepcopy(model.state_dict())
        with checked_stage_mount(model, cart) as (activate, readback):
            switch = StageBankSwitch.projected(activate, lambda bank: bank, cart)
            plan = self._stage_and_placement(model, switch, atol=1e-5, rtol=2e-5)
            self.assertEqual(plan.mux_bank_names, ("ThinkingStance", "OrientTrunk"))
            # Native replacement is physically present in Base and both banks.
            self.assertEqual(readback, cart)
            self.assertTrue(all(spec.base is None for spec in plan.layer_bank_specs[0]))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_changed_native_slot_write_is_subtracted_and_replaced_per_position(self):
        from mech_interp.circuit_gpu_fitter.stage_forward.batch import _stage_batched_mux_scope
        from mech_interp.circuit_gpu_fitter.stage_forward.mount import StageBankSwitch

        for dtype, atol, rtol in ((torch.float32, 1e-5, 2e-5), (torch.bfloat16, 0.012, 0.016)):
            with self.subTest(dtype=dtype):
                model, edited = self._checkpoint_and_cart(dtype)
                original = {**edited, "native_slot_replacements": []}
                with CartridgeBankMounter(model, original) as mounter, torch.no_grad():
                    def activate(bank):
                        mounter.mount_cartridge(edited if bank == "ThinkingStance" else original, bank)
                        return bank

                    switch = StageBankSwitch.projected(activate, lambda bank: bank, edited)
                    plan = self._stage_and_placement(model, switch, atol=atol, rtol=rtol)
                    edits = plan.layer_bank_specs[0]
                    self.assertIsNotNone(edits[0].base)
                    self.assertEqual(edits[0].bank.gate.shape[0], 3)  # Two occupied, one widened.
                    self.assertEqual(edits[0].base.gate.shape[0], 2)
                    self.assertEqual(edits[0].base.down[:, 0].count_nonzero().item(), 16)
                    self.assertEqual(edits[0].bank.down[:, 0].count_nonzero().item(), 0)
                    self.assertIsNone(edits[1].base)

                    # Inactive (including left-pad) coordinates get original
                    # MLP output exactly, regardless of adjacent bank flags.
                    mlp = model.model.layers[0].mlp
                    hidden = model.base_model.embed_tokens(torch.tensor([[0, 0, 3, 5], [7, 11, 13, 15]]))
                    base = mlp(hidden)
                    activate("ThinkingStance")
                    think = mlp(hidden)
                    activate("OrientTrunk")
                    orient = mlp(hidden)
                    activate("Base")
                    flags = torch.zeros(2, 4, 2, dtype=torch.bool)
                    flags[0, 2:, 0] = True
                    flags[1, :2, 1] = True
                    with _stage_batched_mux_scope(model.model.layers, plan, [(flags, frozenset({0, 1}))]):
                        result = mlp(hidden)
                    self.assertEqual(result.dtype, dtype)
                    self.assertTrue(torch.equal(result[~flags.any(dim=-1)], base[~flags.any(dim=-1)]))
                    torch.testing.assert_close(result[flags[..., 0]], think[flags[..., 0]], atol=atol, rtol=rtol)
                    torch.testing.assert_close(result[flags[..., 1]], orient[flags[..., 1]], atol=atol, rtol=rtol)
