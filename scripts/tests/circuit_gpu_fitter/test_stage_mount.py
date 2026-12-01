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
