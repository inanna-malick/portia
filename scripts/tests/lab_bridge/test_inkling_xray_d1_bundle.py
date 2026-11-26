"""Tests for direct `D1` `Parquet ⋈ states.safetensors` -> `Visit48SidecarBundle` loader and `4`-card `.png` X-rays."""
from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
import unittest

from safetensors.torch import save_file
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[2]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from inkling_lab.bundle_io import (  # noqa: E402
    AnchorRecord,
    AttnSpanRecord,
    BundlePaths,
    ExpertFireRecord,
    write_unified_bundle,
)
from mech_interp.inkling_xray import (  # noqa: E402
    PORTIA_INKLING_VISIT48_SCHEMA_V1,
    REQUIRED_VISIT48_TENSOR_NAMES,
    load_visit48_from_d1_bundle,
    load_visit48_sidecar,
    render_visit48_four_card_suite,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def synthesize_realistic_d1_bundle(bundle_dir: Path) -> BundlePaths:
    """Synthesize a `48`-visit `D1` `Parquet ⋈ states.safetensors` bundle with Pass and Fail sibling trajectories."""
    g = torch.Generator(device="cpu")
    g.manual_seed(20261124)

    n_visits = 48
    d_hidden = 64
    hinge_specs = [
        # Pass trajectory (`task-d1-pass`, anchors 0..4 across turns 0..1)
        (0, None, "task-d1-pass", "patch", 0, "turn_open_think", 4, "rg", True, 1.8),
        (1, 0, "task-d1-pass", "patch", 0, "cot_mid_realization", 11, "rg", True, 2.4),
        (2, 1, "task-d1-pass", "patch", 0, "cot_end_handoff", 19, "rg", True, 3.6),
        (3, 2, "task-d1-pass", "patch", 1, "code_fence_hinge", 28, "edit", True, 4.1),
        (4, 3, "task-d1-pass", "patch", 1, "post_probe_digest", 37, "respond", True, 5.2),
        # Sibling fail trajectory (`task-d1-fail`, anchors 5..7)
        (5, 0, "task-d1-fail", "stock", 0, "cot_mid_realization", 11, "bash", False, 0.7),
        (6, 5, "task-d1-fail", "stock", 0, "cot_end_handoff", 19, "bash", False, 0.5),
        (7, 6, "task-d1-fail", "stock", 1, "post_probe_digest", 35, "respond", False, 0.3),
    ]
    n_anchors = len(hinge_specs)

    anchors = [
        AnchorRecord(
            anchor_id=aid,
            parent_anchor_id=pid,
            run_id="run-g1",
            task_id=tid,
            arm=arm,
            habitat="Rust",
            actor_id="root",
            role_stance="implementer",
            turn_seq=tseq,
            anchor_kind=kind,
            tok_idx=tok_i,
            channel=ch,
            bounced=not h0_ok,
            kv_tokens=64 + tok_i,
            orient_entropy_nats=1.2 if h0_ok else 2.6,
            opcode_margin_logits=margin,
            v41_whitened_max_lag4_cos=0.35 if h0_ok else 0.991,
            h0_pass=h0_ok,
            payload_preview=f"{ch}_payload_{aid}",
            obs_preview="ok" if h0_ok else "integration_unverified",
        )
        for (aid, pid, tid, arm, tseq, kind, tok_i, ch, h0_ok, margin) in hinge_specs
    ]

    # Build structured multi-pass hidden trajectories (`[N_anchors, 48, 64]`) with outlier channels:
    mlp_in = torch.zeros((n_anchors, n_visits, d_hidden), dtype=torch.float32)
    resid_post = torch.zeros((n_anchors, n_visits, d_hidden), dtype=torch.float32)
    target_dirs = torch.randn((n_anchors, d_hidden), generator=g)
    target_dirs = target_dirs / target_dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    for a_i in range(n_anchors):
        cur = 0.35 * torch.randn((d_hidden,), generator=g)
        sign = 1.0 if a_i < 5 else -0.75
        for v_i in range(n_visits):
            pass_gain = 0.08 if v_i < 6 else (0.12 if v_i < 18 else (0.18 if v_i < 30 else (0.24 if v_i < 42 else 0.32)))
            attn_step = 0.06 * torch.randn((d_hidden,), generator=g) + (0.4 * pass_gain * sign) * target_dirs[a_i]
            z_vec = cur + attn_step
            mlp_step = 0.05 * torch.randn((d_hidden,), generator=g) + (0.6 * pass_gain * sign) * target_dirs[a_i]
            cur = z_vec + mlp_step
            # Inject realistic RMS outlier coordinates on dims 3 and 19:
            cur[3] += 1.8 * (1.0 + v_i / 48.0)
            cur[19] -= 1.4 * (1.0 + (a_i % 3) * 0.25)
            mlp_in[a_i, v_i] = z_vec
            resid_post[a_i, v_i] = cur

    expert_fires: list[ExpertFireRecord] = []
    for a_i in range(n_anchors):
        base_exp = 4 if a_i < 5 else 71
        for v_i in range(n_visits):
            layer_idx = v_i if v_i < 6 else (6 + (v_i - 6) % 12 if v_i < 42 else 18 + (v_i - 42))
            pass_shift = 0 if v_i < 18 else (1 if v_i < 30 else (2 if v_i < 42 else 3))
            # Include < 8 experts on half the visits to exercise `255 -> -1` padding translation!
            if v_i % 2 == 0:
                ids = [(base_exp + pass_shift + k * 7 + a_i) % 128 for k in range(6)]
                weights = [0.34, 0.22, 0.16, 0.12, 0.09, 0.07]
            else:
                ids = [(base_exp + pass_shift + k * 5 + a_i) % 128 for k in range(8)]
                weights = [0.28, 0.19, 0.15, 0.12, 0.09, 0.07, 0.06, 0.04]
            expert_fires.append(
                ExpertFireRecord(
                    anchor_id=a_i,
                    visit_idx=v_i,
                    layer=layer_idx,
                    top8_ids=ids,
                    top8_weights=weights,
                )
            )

    attn_spans: list[AttnSpanRecord] = []
    for a_i in range(n_anchors):
        is_pass = a_i < 5
        for hub_visit in (5, 11, 17, 23, 29, 35, 41, 47):
            for head_id in range(4):
                goal_mass = (0.38 if is_pass else 0.04) - 0.03 * head_id
                prev_mass = 0.21 + 0.02 * (a_i % 3)
                tb_mass = 0.14 + 0.02 * head_id
                attn_spans.extend(
                    [
                        AttnSpanRecord(a_i, hub_visit, head_id, "goal_clause_0", max(0.01, goal_mass)),
                        AttnSpanRecord(a_i, hub_visit, head_id, "self_prev_edits", prev_mass),
                        AttnSpanRecord(a_i, hub_visit, head_id, "live_traceback", tb_mass),
                    ]
                )

    # One explicitly measured zero on head 2. Other sink cells have no observation.
    attn_spans.append(AttnSpanRecord(0, 47, 2, "sink", 0.0))
    return write_unified_bundle(
        bundle_dir,
        anchors=anchors,
        mlp_in=mlp_in,
        resid_post=resid_post,
        site_visits=list(range(n_visits)),
        expert_fires=expert_fires,
        attn_spans=attn_spans,
        extra_metadata={"model_id": "thinkingmachines/Inkling-2-Mini"},
    )


def _assert_valid_png(test: unittest.TestCase, path: Path) -> tuple[int, int]:
    test.assertTrue(path.is_file(), f"Expected PNG plate {path}")
    raw = path.read_bytes()
    test.assertGreater(len(raw), 4_096)
    test.assertEqual(raw[:8], PNG_MAGIC)
    test.assertEqual(raw[12:16], b"IHDR")
    width, height = struct.unpack(">II", raw[16:24])
    test.assertGreater(width, 400)
    test.assertGreater(height, 400)
    return width, height


class InklingXRayD1BundleSuite(unittest.TestCase):
    def test_d1_bundle_auto_dispatch_filters_and_four_card_png_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bdir = tmp / "d1_bundle"
            paths = synthesize_realistic_d1_bundle(bdir)

            # 1. Auto-dispatch via directory, `anchors.parquet`, and `states.safetensors`:
            from_dir = load_visit48_sidecar(bdir)
            from_anchors = load_visit48_sidecar(paths.anchors_parquet)
            from_states = load_visit48_sidecar(paths.states_safetensors)

            self.assertEqual(from_dir.schema_version, PORTIA_INKLING_VISIT48_SCHEMA_V1)
            self.assertTrue(set(REQUIRED_VISIT48_TENSOR_NAMES).issubset(set(from_dir.tensors.keys())))
            self.assertEqual(len(from_dir.visit_steps), 48)
            self.assertEqual(len(from_dir.token_ids), 8)
            self.assertEqual(from_dir.metadata["z_pre_mlp_source"], "states.mlp_in")
            self.assertEqual(from_anchors.token_pieces, from_dir.token_pieces)
            self.assertEqual(from_states.visit_steps, from_dir.visit_steps)

            # Verify `PAD_EXPERT_ID_U8 = 255` was translated to `-1` sentinel in `router_topk_idx`:
            r_idx = from_dir.tensors["router_topk_idx"]
            self.assertTrue(bool((r_idx == -1).any().item()))
            self.assertFalse(bool((r_idx == 255).any().item()))

            from mech_interp.inkling_xray.lenses import compute_block_attn_res_and_sink_lens

            lens = compute_block_attn_res_and_sink_lens(from_dir)
            self.assertIsNone(lens["l23_token_attn_mean"])
            sink = torch.as_tensor(lens["l23_sink_by_head_token"])
            self.assertEqual(float(sink[2, 0]), 0.0)
            self.assertTrue(torch.isnan(sink[1]).all())
            self.assertTrue(torch.isnan(torch.as_tensor(lens["l23_span_mean"][1:, 3])).all())
            self.assertTrue(torch.isfinite(torch.as_tensor(lens["l23_span_mean"][:, :3])).all())

            # 2. Episode / turn / explicit `anchor_ids` slicing:
            pass_bundle = load_visit48_from_d1_bundle(bdir, episode_id="task-d1-pass")
            fail_bundle = load_visit48_from_d1_bundle(bdir, episode_id="task-d1-fail")
            turn1_bundle = load_visit48_from_d1_bundle(
                bdir, episode_id="task-d1-pass", turn_id=1
            )
            custom_bundle = load_visit48_from_d1_bundle(bdir, anchor_ids=[4, 2, 0], top_k_coda=6)

            self.assertEqual(len(pass_bundle.token_ids), 5)
            self.assertEqual(len(fail_bundle.token_ids), 3)
            self.assertEqual(len(turn1_bundle.token_ids), 2)
            self.assertEqual(json_ids := custom_bundle.metadata["selected_anchor_ids_json"], "[4, 2, 0]")
            self.assertEqual(tuple(custom_bundle.tensors["coda_top_logits"].shape), (48, 3, 6))
            _ = json_ids

            # 3. Render all 4 `.png` X-ray plates directly from `bundle_dir` AND differential Pass-vs-Fail:
            single_out = tmp / "plates_single"
            plates_single = render_visit48_four_card_suite(bdir, single_out)
            self.assertEqual(len(plates_single.as_list()), 4)
            for png_path in plates_single.as_list():
                _assert_valid_png(self, png_path)

            diff_out = tmp / "plates_diff"
            plates_diff = render_visit48_four_card_suite(
                pass_bundle, diff_out, sibling_fail_bundle=fail_bundle
            )
            for png_path in plates_diff.as_list():
                _assert_valid_png(self, png_path)

    def test_post_visit_only_d1_bundle_falls_back_z_pre_mlp_to_hidden_48(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            bdir = tmp / "post_only_bundle"
            paths = synthesize_realistic_d1_bundle(bdir)

            # A historical flat capture has no generation manifest. Keep the sealed fixture intact.
            import shutil
            legacy_dir = tmp / "legacy_flat"
            legacy_dir.mkdir()
            for member in (paths.anchors_parquet, paths.expert_fires_parquet, paths.attn_spans_parquet):
                shutil.copyfile(member, legacy_dir / member.name)
            from safetensors import safe_open

            with safe_open(str(paths.states_safetensors), framework="pt", device="cpu") as sf:
                resid = sf.get_tensor("resid_post")
                sv = sf.get_tensor("site_visits")
                meta = dict(sf.metadata() or {})
            save_file({"resid_post": resid, "site_visits": sv}, str(legacy_dir / "states.safetensors"), metadata=meta)

            loaded = load_visit48_sidecar(legacy_dir)
            self.assertEqual(loaded.metadata["z_pre_mlp_source"], "approximated_from_hidden_48")
            self.assertTrue(
                torch.equal(loaded.tensors["z_pre_mlp_48"], loaded.tensors["hidden_48"])
            )

            out_dir = tmp / "plates_fallback"
            plates = render_visit48_four_card_suite(loaded, out_dir)
            for png_path in plates.as_list():
                _assert_valid_png(self, png_path)


if __name__ == "__main__":
    unittest.main()
