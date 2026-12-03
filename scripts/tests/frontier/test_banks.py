"""The physical mux restores only reserved slices of each down projection."""
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import torch

from qwen_worker.frontier.banks import mount_position_banks
from scripts.tests.frontier.test_hybrid_cache import BASE, READ, THINK, engine


class TestPhysicalMux(unittest.TestCase):
    def test_mixed_forward_never_clones_full_down_and_restores_after_error(self):
        eng = engine(torch.bfloat16)
        layers = eng.model.model.layers
        mlp = layers[1].mlp
        before = mlp.down_proj.weight.detach().clone()
        down_storage = mlp.down_proj.weight.untyped_storage().data_ptr()
        cloned_shapes = []
        original_clone = torch.Tensor.clone

        def observe(tensor, *args, **kwargs):
            if tensor.untyped_storage().data_ptr() == down_storage:
                cloned_shapes.append(tuple(tensor.shape))
            return original_clone(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "clone", observe):
            with self.assertRaisesRegex(RuntimeError, "probe"):
                with ExitStack() as cleanup:
                    mount_position_banks(eng, eng.model.model, [[BASE], [THINK], [READ]], 1, cleanup)
                    with torch.no_grad():
                        mlp(torch.randn(3, 1, 16, dtype=torch.bfloat16))
                    raise RuntimeError("probe")
        self.assertTrue(cloned_shapes)
        self.assertTrue(all(shape == (16, 1) for shape in cloned_shapes), cloned_shapes)
        self.assertTrue(torch.equal(mlp.down_proj.weight, before))
        self.assertNotIn("forward", mlp.__dict__)
        self.assertFalse(eng._in_mux_scope)
