"""The physical mux restores only reserved slices of each down projection."""
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

from qwen_worker.frontier.banks import mount_position_banks
from qwen_worker.frontier.cache import FrontierForward, forward_slot_batch
from scripts.tests.frontier.test_hybrid_cache import BASE, READ, THINK, engine


class TestPhysicalMux(unittest.TestCase):
    def test_mixed_forward_never_clones_full_down_and_restores_after_error(self):
        eng = engine(torch.bfloat16)
        layers = eng.model.model.layers
        mlp = layers[1].mlp
        before = [p.detach().clone() for p in mlp.parameters()]
        down_before = mlp.down_proj.weight.detach().clone()
        down_storage = mlp.down_proj.weight.untyped_storage().data_ptr()
        cloned_shapes = []
        original_clone = torch.Tensor.clone

        def observe(tensor, *args, **kwargs):
            if tensor.untyped_storage().data_ptr() == down_storage:
                cloned_shapes.append(tuple(tensor.shape))
            return original_clone(tensor, *args, **kwargs)

        def fail_after_install(*_args):
            self.assertFalse(torch.equal(mlp.down_proj.weight, down_before))
            raise RuntimeError("probe")

        with patch.object(torch.Tensor, "clone", observe):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with ExitStack() as cleanup:
                    hook = mlp.down_proj.register_forward_pre_hook(fail_after_install)
                    cleanup.callback(hook.remove)
                    mount_position_banks(eng, eng.model.model, [[BASE], [THINK], [READ]], 1, cleanup)
                    with torch.no_grad():
                        mlp(torch.randn(3, 1, 16, dtype=torch.bfloat16))
        self.assertTrue(cloned_shapes)
        self.assertTrue(all(shape == (16, 1) for shape in cloned_shapes), cloned_shapes)
        for original, restored in zip(before, mlp.parameters(), strict=True):
            self.assertTrue(torch.equal(original, restored))
        self.assertNotIn("forward", mlp.__dict__)
        self.assertFalse(eng._in_mux_scope)

    def test_failed_down_projection_restore_poisons_live_worker(self):
        eng = engine(torch.bfloat16)
        mlp = eng.model.model.layers[1].mlp
        weight = mlp.down_proj.weight
        base_tail = weight[:, 31:].detach().clone()
        down_storage = weight.untyped_storage().data_ptr()
        original_copy = torch.Tensor.copy_

        def fail_restore(tensor, source, *args, **kwargs):
            if (tensor.untyped_storage().data_ptr() == down_storage
                    and tensor.shape == base_tail.shape and torch.equal(source, base_tail)):
                raise RuntimeError("failed physical restore")
            return original_copy(tensor, source, *args, **kwargs)

        lanes = [FrontierForward(None, None, 0, [3], [bank]) for bank in (BASE, THINK)]
        with patch.object(torch.Tensor, "copy_", fail_restore):
            with self.assertRaisesRegex(RuntimeError, "failed physical restore"):
                forward_slot_batch(eng, lanes)
        self.assertTrue(eng._worker_poisoned)
        self.assertNotIn("forward", vars(mlp))
        self.assertFalse(eng._in_mux_scope)
