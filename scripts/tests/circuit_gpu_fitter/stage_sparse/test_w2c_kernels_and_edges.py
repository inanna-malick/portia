"""Unit tests for Wave-2 Brick W2-C: Fitter Bugs #2 & #8, Edge-1 VRAM micro_probe, Edge-2 PutPut replay, and Edge-3 @jaxtyped 2-slot kernels."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from mech_interp.circuit_gpu_fitter.__main__ import serve_stages
from mech_interp.circuit_gpu_fitter.fisher import (
    eval_swiglu_gated,
    heterodyne_2port,
    nullsafe_deficit_pedal,
    ov_cotangent_pullback,
    ran_intersection_svd,
    skew_judo_2slot,
)
from mech_interp.circuit_gpu_fitter.fisher.induction import _chord_vector_in_nullspace
from mech_interp.circuit_gpu_fitter.stage_forward import _projected_resolver
from mech_interp.circuit_gpu_fitter.stage_forward.batch import capture_receivers_batched
from mech_interp.circuit_gpu_fitter.stage_forward.hooks import capture_actuator_arms, forkable_text_model
from mech_interp.circuit_gpu_fitter.stage_forward.mount import (
    StageBankSwitch,
    apply_layer_a_dense_deltas,
    checked_stage_mount,
)
from mech_interp.circuit_gpu_fitter.stage_forward.suffix_replay import ActuatorTurns, supports_actuator_suffix
from mech_interp.circuit_gpu_fitter.worker import ResidentCheckpoint, fit_request
from portia_schemas._json import Field


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _selectors(pos, neg=(), bg=(), gp=(), gn=(), gb=()):
    return {
        f"{fold}_{role}": list(indices)
        for fold, parts in (("fit", (pos, neg, bg)), ("guard", (gp, gn, gb)))
        for role, indices in zip(("positive", "negative", "background"), parts, strict=True)
    }


def _tiny_qwen3_model(d: int = 16, inter: int = 24, n_layers: int = 2, vocab: int = 32, *, softcap: float | None = None):
    torch.manual_seed(20261207)
    cfg = Qwen3Config(
        hidden_size=d,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d // 4,
        vocab_size=vocab,
        tie_word_embeddings=False,
    )
    if softcap is not None:
        cfg.mlp_gate_softcap = softcap
        cfg.mlp_up_softcap = 25.0
    return Qwen3ForCausalLM(cfg).eval()


class _FakeDeltaNetBlock(nn.Module):
    def __init__(self, d: int, inter: int, n_v_heads: int = 2):
        super().__init__()
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_a = nn.Linear(d, n_v_heads, bias=False)
        self.linear_attn.in_proj_b = nn.Linear(d, n_v_heads, bias=False)
        self.linear_attn.v_proj = nn.Linear(d, d, bias=False)
        self.linear_attn.out_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.config = SimpleNamespace(hidden_act="silu")
        self.mlp.gate_proj = nn.Linear(d, inter, bias=False)
        self.mlp.up_proj = nn.Linear(d, inter, bias=False)
        self.mlp.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # Stateful recurrent accumulation across time tokens T modulated by sigmoid(in_proj_b(x))
        bsz, seq_len, d = hidden.shape
        a_logit = self.linear_attn.in_proj_a(hidden)
        b_logit = self.linear_attn.in_proj_b(hidden)
        decay = torch.sigmoid(a_logit).mean(dim=-1, keepdim=True)
        write_beta = torch.sigmoid(b_logit).mean(dim=-1, keepdim=True)
        v_tok = self.linear_attn.v_proj(hidden)
        state = torch.zeros((bsz, d), dtype=hidden.dtype, device=hidden.device)
        outs = []
        for t in range(seq_len):
            state = decay[:, t] * state + write_beta[:, t] * v_tok[:, t]
            outs.append(self.linear_attn.out_proj(state))
        post_attn = hidden + torch.stack(outs, dim=1)
        normed = self.post_attention_layernorm(post_attn)
        mlp_out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(normed)) * self.mlp.up_proj(normed))
        return post_attn + mlp_out


class _FakeHybridDecoder(nn.Module):
    def __init__(self, d: int = 8, inter: int = 12, vocab: int = 16):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=d)
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_FakeDeltaNetBlock(d, inter), _FakeDeltaNetBlock(d, inter)])

    def forward(self, input_ids: torch.Tensor, **_kwargs):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h)
        return SimpleNamespace(last_hidden_state=h)


class _FakeHybridModel(nn.Module):
    def __init__(self, d: int = 8, inter: int = 12, vocab: int = 16):
        super().__init__()
        torch.manual_seed(404)
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=d)
        self.base_model = _FakeHybridDecoder(d, inter, vocab)
        self.layers = self.base_model.layers
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self):
        return self.base_model.embed

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, **kwargs):
        out = self.base_model(input_ids, **kwargs)
        return SimpleNamespace(last_hidden_state=out.last_hidden_state, logits=self.lm_head(out.last_hidden_state))


class W2CBugsAndEdgesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ckpt_meta = {
            "revision": "cpu",
            "compatibility": {
                "canonical_model_family": "fixture",
                "checkpoint_config_sha256": "4" * 64,
                "tokenizer_sha256": "5" * 64,
                "compute_dtype": "bfloat16",
            },
        }

    def _mock_resident(self, model: nn.Module, substrate_sha: str = "a" * 64) -> tuple[ResidentCheckpoint, Path]:
        ckpt_dir = self.root / "ckpt"
        ckpt_dir.mkdir(exist_ok=True)
        (ckpt_dir / "config.json").write_text('{"intermediate_size": 24}')
        (ckpt_dir / "tokenizer.json").write_text("{}")
        save_file({"dummy": torch.ones(2)}, ckpt_dir / "model.safetensors")
        resident = ResidentCheckpoint()
        return resident, ckpt_dir

    def test_bug2_recurrent_shutter_request_json_accepted_and_protected(self):
        capture_path = self.root / "capture.safetensors"
        shutter_path = self.root / "shutter_request.json"
        shutter_path.write_text(json.dumps({"cases": [{"slot": 0, "bank": "ThinkingStance"}]}))
        rows = torch.tensor([[3.0, 0.5, 0.0, 0.0], [3.5, 0.2, 0.0, 0.0], [-3.0, 0.2, 0.0, 0.0], [0.0, -2.0, 0.0, 0.0]])
        save_file({"x": rows, "r": rows * 2.0, "t": torch.tensor([0.0, 0.0, 1.0, 0.0])}, capture_path)

        req_doc = {
            "schema_version": "portia-circuit-fit-request-v1",
            "compilation_mode": "wind_tunnel_rapid",
            "plan_sha256": "1" * 64,
            "installed_substrate_sha256": "2" * 64,
            "recurrent_shutter_request": {"path": str(shutter_path), "sha256": _sha256_file(shutter_path)},
            "checkpoint": self.ckpt_meta,
            "capture": {"path": str(capture_path), "sha256": _sha256_file(capture_path), "logical_sha256": "3" * 64},
            "stages": [
                {
                    "key": "s0",
                    "layer": 0,
                    "kernel": {"kind": "fisher_diode", "slots": 2, "write_scale": 0.25},
                    "inputs": {"activations": "x", "residuals": "r", "target": "t"},
                    "outputs": {"gate": "g0", "up": "u0", "down": "d0"},
                    "selectors": _selectors([0, 1], [2], [3]),
                }
            ],
        }
        req_path = self.root / "req.json"
        resp_path = self.root / "resp.json"
        req_path.write_text(json.dumps(req_doc))

        # Output aliasing against recurrent_shutter_request must fail closed.
        with self.assertRaisesRegex(ValueError, "aliases"):
            fit_request(req_path, shutter_path, device="cpu")

        # Valid JSON shutter request succeeds without attempting safetensors.safe_open on shutter_path.
        receipt = fit_request(req_path, resp_path, device="cpu")
        self.assertIn("s0", receipt["measurements"])

        # Corrupted shutter SHA must fail closed.
        shutter_path.write_text('{"cases": []}')
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            fit_request(req_path, resp_path, device="cpu")

    def test_bug8_model_loaded_for_protect_wu_top_and_gate_softcap_parity(self):
        from worker_common.checkpoint import compute_installed_substrate_sha256

        d = 16
        soft_model = _tiny_qwen3_model(d=d, inter=24, n_layers=2, vocab=40, softcap=4.0)
        resident, ckpt_dir = self._mock_resident(soft_model)
        sub_sha = compute_installed_substrate_sha256(ckpt_dir)

        torch.manual_seed(808)
        x_rows = torch.randn(6, d)
        x_rows[0:2, 0] = 4.0
        x_rows[2:4, 0] = -4.0
        r_rows = torch.randn(6, d) * 3.0
        wu_weight = soft_model.lm_head.weight.detach().double()
        _, _, vh = torch.linalg.svd(wu_weight, full_matrices=False)
        wu_top2 = vh[:2]
        # Contaminate target heavily along top W_U singular vector.
        target = (5.0 * wu_top2[0] + vh[5]).float()

        capture_path = self.root / "cap8.safetensors"
        save_file({"x": x_rows, "r": r_rows, "t": target}, capture_path)
        req_doc = {
            "schema_version": "portia-circuit-fit-request-v1",
            "compilation_mode": "release_sealed",
            "plan_sha256": "8" * 64,
            "installed_substrate_sha256": sub_sha,
            "checkpoint": self.ckpt_meta,
            "capture": {"path": str(capture_path), "sha256": _sha256_file(capture_path), "logical_sha256": "9" * 64},
            "stages": [
                {
                    "key": "soft_sod",
                    "layer": 1,
                    "kernel": {
                        "kind": "fisher_diode",
                        "slots": 2,
                        "angle_rad": 0.14,
                        "rot_sod": True,
                        "protect_w_u_top": 2,
                    },
                    "inputs": {"activations": "x", "residuals": "r", "target": "t"},
                    "outputs": {"gate": "g", "up": "u", "down": "d"},
                    "selectors": _selectors([0, 1], [2, 3], [4, 5]),
                }
            ],
        }
        req_path = self.root / "req8.json"
        resp_path = self.root / "resp8.json"
        req_path.write_text(json.dumps(req_doc))

        with (
            patch("mech_interp.circuit_gpu_fitter.worker._load_model", return_value=soft_model),
            patch("mech_interp.circuit_gpu_fitter.worker._verify_checkpoint_identity"),
        ):
            receipt = fit_request(req_path, resp_path, checkpoint_path=ckpt_dir, device="cpu", resident=resident)

        coefs = load_file(self.root / receipt["coefficients"]["path"])
        gate, up, down = coefs["g"].double(), coefs["u"].double(), coefs["d"].double()
        self.assertEqual(tuple(down.shape), (2, d))
        self.assertLessEqual((wu_top2 @ down.T).norm().item(), 1e-6)

        # Verify SO(d) norm conservation was calibrated against gate_softcap=4.0, NOT uncapped F.silu!
        pos_x = x_rows[0:2].double()
        soft_acts = eval_swiglu_gated(pos_x @ gate.T, pos_x @ up.T, gate_softcap=4.0, up_softcap=25.0)
        mean_h = r_rows[0:2].double().mean(dim=0)
        mean_delta_soft = (soft_acts @ down).mean(dim=0)
        self.assertLessEqual(abs((mean_h + mean_delta_soft).norm().item() - mean_h.norm().item()), 1e-5)

        uncapped_acts = F.silu(pos_x @ gate.T) * (pos_x @ up.T)
        mean_delta_uncapped = (uncapped_acts @ down).mean(dim=0)
        self.assertGreater(abs((mean_h + mean_delta_uncapped).norm().item() - mean_h.norm().item()), 1e-3)

    def test_edge1_zero_disk_ferry_micro_probe_rpc_and_inline_fit(self):
        from worker_common.checkpoint import compute_installed_substrate_sha256

        d = 16
        model = _tiny_qwen3_model(d=d, inter=24, n_layers=2, vocab=32)
        resident, ckpt_dir = self._mock_resident(model)
        sub_sha = compute_installed_substrate_sha256(ckpt_dir)

        probe_spec = {
            "output_prefix": "fork",
            "layers": [0, 1],
            "hook": "pre_mlp_normalized",
            "capture_residuals": True,
            "capture_final_norm": True,
            "vocab_token_ids": [3, 7],
            "w_u_top_k": 3,
            "layer_outputs": {"1": {"activations": "l1_x", "residuals": "l1_r"}},
            "stems": [
                {"stem_id": f"guild_{g}_{label}", "spans": [{"bank": "Base", "token_ids": [1, 2 + g, tok]}]}
                for g in range(4)
                for label, tok in (("pos", 10 + g), ("neg", 20 + g))
            ],
        }
        probe_req_path = self.root / "probe_req.json"
        probe_resp_path = self.root / "probe_resp.json"
        probe_req_path.write_text(
            json.dumps(
                {
                    "schema_version": "portia-micro-probe-request-v1",
                    "installed_substrate_sha256": sub_sha,
                    "checkpoint": self.ckpt_meta,
                    "micro_probe": probe_spec,
                }
            )
        )

        # Follow up immediately with an ov_cotangent_pullback fit consuming VRAM probe tensors with ZERO capture.safetensors!
        fit_req_path = self.root / "vram_fit_req.json"
        fit_resp_path = self.root / "vram_fit_resp.json"
        probe_sha = _sha256_file(probe_req_path)
        fit_req_path.write_text(
            json.dumps(
                {
                    "schema_version": "portia-circuit-fit-request-v1",
                    "compilation_mode": "wind_tunnel_rapid",
                    "plan_sha256": "c" * 64,
                    "installed_substrate_sha256": sub_sha,
                    "vram_probe_sha256": probe_sha,
                    "checkpoint": self.ckpt_meta,
                    "stages": [
                        {
                            "key": "ov_pull",
                            "layer": 1,
                            "kernel": {
                                "kind": "ov_cotangent_pullback",
                                "attn_layer": 1,
                                "heads": [],
                                "include_residual_identity": False,
                            },
                            "inputs": {
                                "cotangent_dst": "fork.w_u_slice",
                                "pre_attn_residuals": "l1_r",
                                "w_u_top_basis": "fork.w_u_top_basis",
                            },
                            "outputs": {"pulled_cotangent": "pulled_cot"},
                            "selectors": _selectors([0, 2, 4, 6]),
                        }
                    ],
                }
            )
        )

        frames = [
            json.dumps({"op": "micro_probe", "request": str(probe_req_path), "response": str(probe_resp_path)}) + "\n",
            json.dumps({"op": "fit", "request": str(fit_req_path), "response": str(fit_resp_path)}) + "\n",
        ]
        acks = io.StringIO()
        with (
            patch("mech_interp.circuit_gpu_fitter.worker._load_model", return_value=model),
            patch("mech_interp.circuit_gpu_fitter.worker._verify_checkpoint_identity"),
        ):
            serve_stages(ckpt_dir, "cpu", frames, acks)

        # Verify 0 .stage.safetensors sidecars were written by micro_probe, FP64 W_U cache is preserved, and fit succeeded in VRAM!
        self.assertEqual(list(self.root.glob("*.stage.safetensors")), [])
        from mech_interp.circuit_gpu_fitter.stage_forward.micro_probe import execute_micro_probe_vram, parse_micro_probe_spec

        wu_cache: dict[int, torch.Tensor] = {}
        probe_tensors, _ = execute_micro_probe_vram(
            model, parse_micro_probe_spec(Field(probe_spec)), device=torch.device("cpu"), cached_w_u_top=wu_cache
        )
        self.assertEqual(wu_cache[3].dtype, torch.float64)
        self.assertEqual(probe_tensors["fork.w_u_top_basis"].dtype, torch.float32)
        probe_receipt = json.loads(probe_resp_path.read_bytes())
        self.assertEqual(probe_receipt["tensor_shapes"]["fork.activations"], [2, 8, d])
        self.assertEqual(probe_receipt["tensor_shapes"]["fork.w_u_slice"], [2, d])
        fit_receipt = json.loads(fit_resp_path.read_bytes())
        coefs = load_file(self.root / fit_receipt["coefficients"]["path"])
        self.assertEqual(tuple(coefs["pulled_cot"].shape), (2, d))

    def test_edge2_recurrent_span_gates_putput_and_layer_a_dense_deltas(self):
        model = _FakeHybridModel(d=8, inter=12, vocab=16).eval()
        gate_only_manifest = {
            "base_intermediate_size": 12,
            "widened_slots": 0,
            "banks": {},
            "recurrent_span_gates": {
                "ThinkingStance": {
                    "0": {"in_proj_a_bias": [4.0, 4.0], "in_proj_b_bias": [-14.0, -14.0]},
                }
            },
        }
        placement_field = Field(
            {
                "kind": "routed",
                "bank_routing_plan": {
                    "protocol": "qwen_post_think_direct",
                    "steered_banks": ["ThinkingStance"],
                    "declared_base_passthrough_banks": ["Base", "OrientTrunk"],
                },
            }
        )
        resolver = _projected_resolver(gate_only_manifest, placement_field)
        # Gate-only bank MUST resolve to ThinkingStance, NOT collapse to Base!
        self.assertEqual(resolver("ThinkingStance"), "ThinkingStance")
        self.assertEqual(resolver("OrientTrunk"), "Base")

        histories = [
            {
                "world_id": "w0",
                "pack": "p",
                "fold": "fit",
                "role": "positive",
                "spans": [
                    {"requested_bank": "Base", "bank": "Base", "token_ids": [1, 2]},
                    {"requested_bank": "ThinkingStance", "bank": "ThinkingStance", "token_ids": [3, 4, 5]},
                ],
            }
        ]
        # Measure stock un-gated layer-1 pre_mlp_normalized vs upstream RecurrentSpanGate replay.
        stock_switch = StageBankSwitch(lambda b: b, lambda b: "Base", {})
        obs_stock, rows_stock = [None], {}
        self.assertTrue(
            capture_receivers_batched(
                model,
                model.layers,
                lambda ls, l, _k, cb: ls[l].post_attention_layernorm.register_forward_hook(lambda _m, _a, o: cb(o)),
                stock_switch,
                [0],
                histories,
                {0: {(1, "pre_mlp_normalized")}},
                {0: ()},
                None,
                4,
                obs_stock,
                rows_stock,
            )
        )

        with checked_stage_mount(model, gate_only_manifest) as (activate, _readback):
            # forkable_text_model invariants: 0 hooks & 0 custom forwards attached inside checked_stage_mount!
            for proj in (model.layers[0].linear_attn.in_proj_a, model.layers[0].linear_attn.in_proj_b):
                self.assertNotIn("forward", vars(proj))
                self.assertIsNone(proj.bias)
            mounted = StageBankSwitch.projected(activate, resolver, gate_only_manifest, layers=model.layers)
            self.assertTrue(mounted.has_recurrent_gates)
            self.assertFalse(supports_actuator_suffix(model, model.layers, 1, has_recurrent_gates=mounted.has_recurrent_gates))
            self.assertIsNone(
                capture_actuator_arms(model, mounted, histories, {"tensor": "m", "promote": [1], "suppress": [2]}, ActuatorTurns(1, lambda x, _s: x))
            )

            obs_gated, rows_gated = [None], {}
            self.assertTrue(
                capture_receivers_batched(
                    model,
                    model.layers,
                    lambda ls, l, _k, cb: ls[l].post_attention_layernorm.register_forward_hook(lambda _m, _a, o: cb(o)),
                    mounted,
                    [0],
                    histories,
                    {0: {(1, "pre_mlp_normalized")}},
                    {0: ()},
                    None,
                    4,
                    obs_gated,
                    rows_gated,
                )
            )

        diff_norm = (rows_gated[0, (1, "pre_mlp_normalized")] - rows_stock[0, (1, "pre_mlp_normalized")]).norm().item()
        self.assertGreater(diff_norm, 1e-3)

        # Layer-A low-rank dense delta: forkable_text_model == True, DGKS right-nullspace projection, bit-exact restore!
        qwen = _tiny_qwen3_model(d=16, inter=24, n_layers=2, vocab=32)
        orig_o = qwen.model.layers[0].self_attn.o_proj.weight.detach().clone()
        q_prot = torch.zeros((2, 16), dtype=torch.float64)
        q_prot[0, 0] = 1.0
        q_prot[1, 1] = 1.0
        delta_spec = (
            {
                "tensor_name": "model.layers.0.self_attn.o_proj.weight",
                "rows": 16,
                "cols": 16,
                "source": {
                    "low_rank_factors": {
                        "rank": 2,
                        "left_rows_by_rank": [0.5] * 32,
                        "right_rank_by_cols": [0.4] * 32,
                    }
                },
                "protected_input_subspace": q_prot.tolist(),
            },
        )
        with apply_layer_a_dense_deltas(qwen, delta_spec):
            self.assertTrue(forkable_text_model(qwen))
            live_o = qwen.model.layers[0].self_attn.o_proj.weight.detach()
            self.assertFalse(torch.equal(live_o, orig_o))
            leak = ((live_o.double() - orig_o.double()) @ q_prot.T).norm().item()
            self.assertLessEqual(leak, 1e-6)
        self.assertTrue(torch.equal(qwen.model.layers[0].self_attn.o_proj.weight.detach(), orig_o))

    def test_edge3_all_five_jaxtyped_kernels_end_to_end_on_2slot_wire(self):
        torch.manual_seed(202612)
        d = 16
        q_raw, _ = torch.linalg.qr(torch.randn(d, 3, dtype=torch.float64), mode="reduced")
        wu_top = q_raw.T.contiguous().float()  # [3, d]

        # 1. ran_intersection_svd across 4 guilds (Rust, C, SQL, Math)
        shared_dark = torch.randn(d, dtype=torch.float64)
        shared_dark = shared_dark - q_raw @ (q_raw.T @ shared_dark)
        shared_dark = shared_dark / shared_dark.norm()
        acts_g, gids, wids_g = [], [], []
        pos_idx_g, neg_idx_g = [], []
        for g in range(4):
            syntax_nuisance = torch.zeros(d, dtype=torch.float64)
            syntax_nuisance[4 + g] = 4.0  # large guild-private axis
            for rep in range(3):
                p_row = (1.8 * shared_dark + syntax_nuisance + 3.0 * q_raw[:, 0] + 0.05 * torch.randn(d, dtype=torch.float64)).float()
                n_row = (-1.8 * shared_dark + syntax_nuisance + 3.0 * q_raw[:, 0] + 0.05 * torch.randn(d, dtype=torch.float64)).float()
                pos_idx_g.append(len(acts_g))
                acts_g.append(p_row)
                gids.append(g)
                wids_g.append(float(g * 10 + rep))
                neg_idx_g.append(len(acts_g))
                acts_g.append(n_row)
                gids.append(g)
                wids_g.append(float(g * 10 + rep))

        # 2. ov_cotangent_pullback exact FD check on tiny Qwen3
        qwen = _tiny_qwen3_model(d=d, inter=24, n_layers=2, vocab=32)
        cot_dst = torch.randn(d)
        r_pre = torch.randn(4, d)
        pulled_cot, _ = ov_cotangent_pullback(qwen, cot_dst, attn_layer=1, pre_attn_residuals=r_pre[:1])
        blk1 = qwen.model.layers[1]
        attn1 = blk1.self_attn
        hd = d // 4
        grp = 2

        def _ov_sum(r_vec: torch.Tensor) -> torch.Tensor:
            r64 = r_vec.double()
            _, sc, ep = (1.0, blk1.input_layernorm.weight.detach().double(), blk1.input_layernorm.variance_epsilon)
            normed = (r64 * torch.rsqrt(r64.square().mean() + ep)) * sc
            acc = torch.zeros(d, dtype=torch.float64)
            wv = attn1.v_proj.weight.detach().double()
            wo = attn1.o_proj.weight.detach().double()
            for h in range(4):
                v_h = wv[(h // grp) * hd : (h // grp + 1) * hd] @ normed
                acc = acc + (wo[:, h * hd : (h + 1) * hd] @ v_h)
            return acc

        delta_r = torch.randn(d, dtype=torch.float64)
        eps_fd = 1e-5
        fd_directional = float((cot_dst.double() @ ((_ov_sum(r_pre[0].double() + eps_fd * delta_r) - _ov_sum(r_pre[0].double() - eps_fd * delta_r)) / (2.0 * eps_fd))).item())
        analytic_directional = float((pulled_cot.double() @ delta_r).item())
        self.assertAlmostEqual(fd_directional, analytic_directional, places=4)

        # 2b. ov_cotangent_pullback exact FD check on real Qwen3_5ForCausalLM GatedDeltaNet (`in_proj_qkv` trailing v_dim slice)
        qwen35_cfg = Qwen3_5TextConfig(
            hidden_size=d,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=d // 4,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=2,
            vocab_size=32,
            tie_word_embeddings=False,
        )
        qwen35 = Qwen3_5ForCausalLM(qwen35_cfg).eval()
        lin_blk = qwen35.model.layers[0]
        self.assertTrue(hasattr(lin_blk.linear_attn, "in_proj_qkv"))
        self.assertFalse(hasattr(lin_blk.linear_attn, "in_proj_qkvz"))
        self.assertFalse(hasattr(lin_blk.linear_attn, "v_proj"))
        pulled_q35, q35_metrics = ov_cotangent_pullback(
            qwen35, cot_dst, attn_layer=0, pre_attn_residuals=r_pre[:1], q_forb=wu_top
        )
        self.assertEqual(q35_metrics["ov_selected_heads"], 1.0)
        self.assertLessEqual((wu_top.double() @ pulled_q35.double()).norm().item(), 1e-6)
        pulled_q35_unproj, _ = ov_cotangent_pullback(qwen35, cot_dst, attn_layer=0, pre_attn_residuals=r_pre[:1])

        def _q35_lin_ov(r_vec: torch.Tensor) -> torch.Tensor:
            normed = lin_blk.input_layernorm(r_vec.float()).double()
            out_w = lin_blk.linear_attn.out_proj.weight.detach().double()
            v_dim = int(out_w.shape[1])
            wv_slice = lin_blk.linear_attn.in_proj_qkv.weight.detach().double()[-v_dim:, :]
            return out_w @ (wv_slice @ normed)

        fd_q35 = float(
            (
                cot_dst.double()
                @ ((_q35_lin_ov(r_pre[0].double() + eps_fd * delta_r) - _q35_lin_ov(r_pre[0].double() - eps_fd * delta_r)) / (2.0 * eps_fd))
            ).item()
        )
        analytic_q35 = float((pulled_q35_unproj.double() @ delta_r).item())
        self.assertAlmostEqual(fd_q35, analytic_q35, places=3)

        # 3. nullsafe_deficit_pedal: monotonic deficit write + |X_off w_up| <= 0.02 + off-gate <= -7.8 + [2, d] wire
        u_clean = shared_dark
        v_clean = torch.randn(d, dtype=torch.float64)
        v_clean = v_clean - q_raw @ (q_raw.T @ v_clean) - (u_clean @ v_clean) * u_clean
        v_clean = v_clean / v_clean.norm()
        m_axis = torch.randn(d, dtype=torch.float64)
        m_axis = m_axis - q_raw @ (q_raw.T @ m_axis) - (u_clean @ m_axis) * u_clean - (v_clean @ m_axis) * v_clean
        m_axis = m_axis / m_axis.norm()

        y_margins = torch.tensor([-1.5, 0.2, 2.8, 3.8], dtype=torch.float32)  # tau=2.5 -> row 0 deep deficit, row 3 settled
        x_pos_p = torch.stack(
            [(3.2 * u_clean + float(y_val) * m_axis + 0.02 * torch.randn(d, dtype=torch.float64)).float() for y_val in y_margins]
        )
        x_neg_p = torch.stack([(-3.0 * u_clean + 1.5 * v_clean + 0.05 * torch.randn(d, dtype=torch.float64)).float() for _ in range(4)])
        x_bg_p = torch.stack([(2.5 * q_raw[:, 1] + 0.05 * torch.randn(d, dtype=torch.float64)).float() for _ in range(4)])
        res_pos_p = torch.stack([(4.0 * v_clean + 2.0 * q_raw[:, 0]).float() for _ in range(4)])

        wg_p, wu_p, wd_p, pm = nullsafe_deficit_pedal(
            x_pos_p, y_margins, x_neg_p, x_bg_p, res_pos_p, u_clean.float(),
            angle_rad=0.14, tau=2.5, delta_sat=2.0, q_forb=wu_top,
        )
        self.assertEqual((tuple(wg_p.shape), tuple(wu_p.shape), tuple(wd_p.shape)), ((2, d), (2, d), (2, d)))
        x_off_all = torch.cat([x_neg_p, x_bg_p], dim=0).double()
        self.assertLessEqual(torch.maximum(x_off_all @ wg_p[0].double(), x_off_all @ wg_p[1].double()).max().item(), -7.8 + 1e-4)
        self.assertLessEqual((x_off_all @ wu_p[0].double()).abs().max().item(), 0.02 + 1e-4)
        self.assertLessEqual((wu_top.double() @ wd_p.double().T).norm().item(), 1e-6)
        pos_writes_p = (F.silu(x_pos_p.double() @ wg_p.double().T) * (x_pos_p.double() @ wu_p.double().T)) @ wd_p.double()
        # Deep deficit row 0 writes strongly along u_clean; settled row 3 (y=3.5 > tau=2.5) writes ~0!
        self.assertGreater((pos_writes_p[0] @ u_clean).item(), 0.15)
        self.assertLess((pos_writes_p[3].norm()).item(), 0.05)

        # 3b. nullsafe_deficit_pedal under gate_softcap=4.0, up_softcap=25.0: monotonic single-Zener saturation (no deep-deficit collapse!)
        wg_sc, wu_sc, wd_sc, _ = nullsafe_deficit_pedal(
            x_pos_p, y_margins, x_neg_p, x_bg_p, res_pos_p, u_clean.float(),
            angle_rad=0.14, tau=2.5, delta_sat=2.0, q_forb=wu_top,
            gate_softcap=4.0, up_softcap=25.0,
        )
        self.assertTrue(torch.equal(wg_sc[0], wg_sc[1]))
        self.assertLessEqual((x_off_all @ wg_sc[0].double()).max().item(), -7.8 + 1e-4)
        self.assertLessEqual((x_pos_p[2:].double() @ wg_sc[0].double()).max().item(), -7.8 + 1e-4)
        self.assertLessEqual((x_off_all @ wu_sc[0].double()).abs().max().item(), 0.02 + 1e-4)
        self.assertLessEqual((wu_top.double() @ wd_sc.double().T).norm().item(), 1e-6)
        target_chord = _chord_vector_in_nullspace(res_pos_p, u_clean.float(), 0.14, q_forb=wu_top.double())
        chord_unit = target_chord / target_chord.norm()
        acts_sc = eval_swiglu_gated(
            x_pos_p.double() @ wg_sc.double().T,
            x_pos_p.double() @ wu_sc.double().T,
            gate_softcap=4.0,
            up_softcap=25.0,
        )
        writes_sc = acts_sc @ wd_sc.double()
        proj_sc = writes_sc @ chord_unit
        # Deep deficit (y=-1.5) and saturated deficit (y=0.2) both preserve ~100% target chord amplitude on noisy rows (0 collapse!)
        self.assertAlmostEqual(proj_sc[0].item(), target_chord.norm().item(), delta=0.03 * target_chord.norm().item())
        self.assertAlmostEqual(proj_sc[1].item(), target_chord.norm().item(), delta=0.03 * target_chord.norm().item())
        self.assertLess(writes_sc[2:].norm(dim=-1).max().item(), 5e-3)
        # Strict monotonicity across iso-carrier deficit sweep y = [-1.5, 0.2, 1.0, 2.8, 3.8]: deep >= mild > ramp > settled ~0!
        x_sweep = torch.stack([(3.2 * u_clean + y_v * m_axis).float() for y_v in (-1.5, 0.2, 1.0, 2.8, 3.8)])
        writes_sw = (
            eval_swiglu_gated(
                x_sweep.double() @ wg_sc.double().T,
                x_sweep.double() @ wu_sc.double().T,
                gate_softcap=4.0,
                up_softcap=25.0,
            )
            @ wd_sc.double()
        )
        proj_sw = writes_sw @ chord_unit
        self.assertGreaterEqual(proj_sw[0].item(), proj_sw[1].item())
        self.assertAlmostEqual(proj_sw[0].item(), target_chord.norm().item(), delta=0.02 * target_chord.norm().item())
        self.assertGreater(proj_sw[2].item(), 0.15 * target_chord.norm().item())
        self.assertLess(proj_sw[2].item(), 0.90 * target_chord.norm().item())
        self.assertLess(writes_sw[3:].norm(dim=-1).max().item(), 5e-3)

        # 4. skew_judo_2slot: rotates protector u_clean -> scout v_clean with plane norm conservation
        res_judo = torch.stack([(5.0 * u_clean + 2.0 * q_raw[:, 0]).float() for _ in range(4)])
        wg_j, wu_j, wd_j, jm = skew_judo_2slot(
            x_pos_p, res_judo, x_neg_p, x_bg_p, u_clean.float(), v_clean.float(),
            angle_rad=0.18, q_forb=wu_top,
        )
        self.assertEqual(tuple(wd_j.shape), (2, d))
        self.assertLessEqual((wu_top.double() @ wd_j.double().T).norm().item(), 1e-6)
        judo_deltas = (F.silu(x_pos_p.double() @ wg_j.double().T) * (x_pos_p.double() @ wu_j.double().T)) @ wd_j.double()
        self.assertGreater((judo_deltas @ v_clean).mean().item(), 0.5)
        self.assertLess(jm["judo_plane_rel_norm_err"], 0.02)

        # 5. heterodyne_2port through full fit_request wire (`port_ab_mask` 0b11, 0b10, 0b01, 0b00)
        axis_a = u_clean
        axis_b = v_clean
        c_base = m_axis * 2.0  # shared baseline orthogonal to axis_a and axis_b
        x_ab = torch.stack([(c_base + 3.0 * axis_a + 3.0 * axis_b + 0.03 * torch.randn(d, dtype=torch.float64)).float() for _ in range(3)])
        x_a0 = torch.stack([(c_base + 3.0 * axis_a + 0.03 * torch.randn(d, dtype=torch.float64)).float() for _ in range(3)])
        x_0b = torch.stack([(c_base + 3.0 * axis_b + 0.03 * torch.randn(d, dtype=torch.float64)).float() for _ in range(3)])
        x_00 = torch.stack([(c_base + 0.03 * torch.randn(d, dtype=torch.float64)).float() for _ in range(3)])
        x_het = torch.cat([x_ab, x_a0, x_0b, x_00], dim=0)
        r_het = torch.stack([(5.0 * axis_b + 0.2 * torch.randn(d, dtype=torch.float64)).float() for _ in range(12)])
        ab_mask = torch.tensor([3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0], dtype=torch.int64)
        worlds_het = torch.arange(12, dtype=torch.float64)
        weights_het = torch.ones(12, dtype=torch.float64)

        cap_e3 = self.root / "cap_e3.safetensors"
        save_file(
            {
                "gx": torch.stack(acts_g),
                "gid": torch.tensor(gids, dtype=torch.int64),
                "gw": torch.tensor(wids_g, dtype=torch.float64),
                "wu": wu_top,
                "hx": x_het,
                "hr": r_het,
                "hmask": ab_mask,
                "hw": worlds_het,
                "hm": weights_het,
            },
            cap_e3,
        )
        req_e3 = self.root / "req_e3.json"
        resp_e3 = self.root / "resp_e3.json"
        req_e3.write_text(
            json.dumps(
                {
                    "schema_version": "portia-circuit-fit-request-v1",
                    "compilation_mode": "release_sealed",
                    "plan_sha256": "e" * 64,
                    "checkpoint": self.ckpt_meta,
                    "capture": {"path": str(cap_e3), "sha256": _sha256_file(cap_e3), "logical_sha256": "f" * 64},
                    "stages": [
                        {
                            "key": "ran4",
                            "layer": 0,
                            "kernel": {
                                "kind": "ran_intersection_svd",
                                "subspace_rank_per_guild": 3,
                                "output_rank": 1,
                                "min_worst_guild_cos": 0.5,
                                "protect_w_u_top": True,
                            },
                            "inputs": {"activations": "gx", "guild_ids": "gid", "world_ids": "gw", "w_u_top_basis": "wu"},
                            "outputs": {"dark_subspace": "ran_axis", "guild_cosines": "ran_cos"},
                            "selectors": _selectors(pos_idx_g, neg_idx_g),
                        },
                        {
                            "key": "het2",
                            "layer": 1,
                            "kernel": {
                                "kind": "heterodyne_2port",
                                "slots": 2,
                                "angle_rad": 0.12,
                                "g_pos": 4.2,
                                "g_neg": -8.6,
                                "max_l2_leak": 0.25,
                                "gate_softcap": None,
                                "up_softcap": None,
                            },
                            "inputs": {
                                "activations": "hx",
                                "port_ab_mask": "hmask",
                                "residuals": "hr",
                                "target": "ran_axis",
                                "world_ids": "hw",
                                "row_weights": "hm",
                                "w_u_top_basis": "wu",
                            },
                            "outputs": {"gate": "hg", "up": "hu", "down": "hd"},
                            "selectors": _selectors([0, 1, 2], [3, 4, 5, 6, 7, 8], [9, 10, 11]),
                        },
                    ],
                }
            )
        )
        res_e3 = fit_request(req_e3, resp_e3, device="cpu")
        c_e3 = load_file(self.root / res_e3["coefficients"]["path"])
        self.assertGreater(abs(float((c_e3["ran_axis"][0].double() @ shared_dark).item())), 0.98)
        self.assertLessEqual((wu_top.double() @ c_e3["ran_axis"].double().T).norm().item(), 1e-6)

        hg, hu, hd_out = c_e3["hg"].bfloat16(), c_e3["hu"].bfloat16(), c_e3["hd"].bfloat16()
        self.assertEqual(tuple(hd_out.shape), (2, d))
        self.assertLessEqual(res_e3["measurements"]["het2"]["port_gate_up_abs_cos"], 1e-5)
        x_bf16 = x_het.bfloat16()
        writes_bf16 = ((F.silu(x_bf16 @ hg.T) * (x_bf16 @ hu.T)).bfloat16() @ hd_out).float()
        # Fires ONLY on 0b11 (rows 0..3); silent (< 0.08) on 0b10 (3..6), 0b01 (6..9), and 0b00 (9..12)!
        self.assertGreater(writes_bf16[:3].norm(dim=-1).min().item(), 0.25)
        self.assertLess(writes_bf16[3:].norm(dim=-1).max().item(), 0.08)


if __name__ == "__main__":
    unittest.main()
