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

    def test_astra_b4_and_b11_single_pin_no_visit_substitution_router_observed_and_standalone_xray(self) -> None:
        import json
        import os
        import subprocess
        from inkling_lab.bundle_io import resolve_and_verify_bundle_generation
        from inkling_lab.skeleton import extract_inkling_skeleton
        from inkling_worker.self_test import save_miniature_inkling_checkpoint
        from mech_interp.inkling_xray import (
            render_card5_gate1_diode_router_wake,
            render_episode_flight_ekg,
        )
        from mech_interp.inkling_xray.lenses import compute_block_attn_res_and_sink_lens

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            d_model = 64
            ckpt_dir = save_miniature_inkling_checkpoint(tmp / "ckpt")
            skel_path = tmp / "inkling_skeleton.safetensors"
            extract_inkling_skeleton(ckpt_dir, skel_path, _force_python=True)

            # 1. B4 + `:350`: Legacy metadata-only `"site_visits": "[47, 5]"` + empty `expert_fires` + `clause_0`:
            #    - Must preserve `[47, 5]` order (not `[0, 1]`),
            #    - Must set `router_observed == False` across all cells,
            #    - Must map `clause_0` into GoalClause column 0,
            #    - `flight_ekg` must NOT crash or substitute Visit 5 for missing Visit 41!
            no_v41_dir = tmp / "no_v41_bundle"
            write_unified_bundle(
                no_v41_dir,
                anchors=[
                    AnchorRecord(0, None, "r1", "t_pass", "patch", "Rust", h0_pass=True),
                    AnchorRecord(1, 0, "r1", "t_fail", "stock", "Rust", h0_pass=False),
                ],
                mlp_in=torch.randn((2, 2, d_model), dtype=torch.float32),
                resid_post=torch.randn((2, 2, d_model), dtype=torch.float32),
                site_visits=[47, 5],
                expert_fires=[],
                attn_spans=[AttnSpanRecord(0, 47, 0, "clause_0", 0.44)],
            )
            b_nov41 = load_visit48_from_d1_bundle(no_v41_dir)
            self.assertEqual(b_nov41.visit_steps, (47, 5))
            self.assertFalse(bool(b_nov41.tensors["router_observed"].any().item()))
            self.assertEqual(b_nov41.metadata["router_observed_any"], "false")
            l4_nov41 = compute_block_attn_res_and_sink_lens(b_nov41)
            self.assertAlmostEqual(float(l4_nov41["l23_span_mean"][0, 0]), 0.44, places=4)
            ekg_png = render_episode_flight_ekg(b_nov41, out_png=tmp / "nov41_ekg.png")
            _assert_valid_png(self, ekg_png)

            # Legacy flat file with metadata `"site_visits": "[41, 47]"` and NO `site_visits` tensor:
            legacy_meta_only = tmp / "legacy_meta_sv"
            legacy_meta_only.mkdir()
            pinned_nov41 = resolve_and_verify_bundle_generation(no_v41_dir)
            for pq_f in (
                pinned_nov41.paths.anchors_parquet,
                pinned_nov41.paths.expert_fires_parquet,
                pinned_nov41.paths.attn_spans_parquet,
            ):
                (legacy_meta_only / pq_f.name).write_bytes(pq_f.read_bytes())
            save_file(
                {
                    "mlp_in": torch.ones((2, 2, d_model), dtype=torch.bfloat16),
                    "resid_post": torch.ones((2, 2, d_model), dtype=torch.bfloat16),
                },
                str(legacy_meta_only / "states.safetensors"),
                metadata={"site_visits": "[41, 47]"},
            )
            loaded_meta_sv = load_visit48_from_d1_bundle(legacy_meta_only)
            self.assertEqual(loaded_meta_sv.visit_steps, (41, 47))

            # 2. B4 (`gate1_card.py`): Missing earlier L17 passes (`17` `visit_step=17` and `17@1` `visit_step=29`)
            #    MUST NOT substitute Visit 41!
            only_v41_dir = tmp / "only_v41_bundle"
            write_unified_bundle(
                only_v41_dir,
                anchors=[
                    AnchorRecord(0, None, "r1", "t_pass", "patch", "Rust", anchor_kind="turn_open_think", h0_pass=True),
                    AnchorRecord(1, 0, "r1", "t_fail", "stock", "Rust", anchor_kind="cot_end_handoff", h0_pass=False),
                ],
                mlp_in=torch.ones((2, 1, d_model), dtype=torch.float32),
                resid_post=torch.ones((2, 1, d_model), dtype=torch.float32),
                site_visits=[41],
            )
            for site_wire, expected_vs, p_scale in (
                ("17", 17, [1.0, 0.0, 0.0]),
                ("17@1", 29, [0.0, 1.0, 0.0]),
            ):
                cart_l17_early = {
                    "model_id": "thinkingmachines/Inkling-2-Mini",
                    "base_intermediate_size": 32,
                    "widened_slots": 1,
                    "banks": {
                        "OrientTrunk": {
                            site_wire: [
                                {
                                    "slot_lo": 32,
                                    "slot_hi": 33,
                                    "pass_scale": p_scale,
                                    "w_gate": [[0.4] * d_model],
                                    "w_up": [[0.4] * d_model],
                                    "w_down": [[0.2] for _ in range(d_model)],
                                }
                            ]
                        }
                    },
                }
                with self.assertRaisesRegex(ValueError, f"missing visit_step={expected_vs}"):
                    render_card5_gate1_diode_router_wake(
                        tmp / f"card5_bad_l17_{expected_vs}.png",
                        bundle_dir=only_v41_dir,
                        skeleton_path=skel_path,
                        cartridge_manifest=cart_l17_early,
                    )

            # 3. B11 (`visit48-xray`): Standalone turn `.safetensors` sidecar + `--cartridge` WITHOUT labeled D1 rows
            #    preserves Cards 1-4 (`exit 0`), while passing `--bundle-dir` with labeled D1 rows renders all 5 cards!
            cart_41_path = tmp / "cart_41.json"
            cart_41_path.write_text(
                json.dumps(
                    {
                        "model_id": "thinkingmachines/Inkling-2-Mini",
                        "base_intermediate_size": 32,
                        "widened_slots": 1,
                        "banks": {
                            "OrientTrunk": {
                                "17@2": [
                                    {
                                        "slot_lo": 32,
                                        "slot_hi": 33,
                                        "pass_scale": [0.0, 0.0, 1.0],
                                        "w_gate": [[0.4] * d_model],
                                        "w_up": [[0.4] * d_model],
                                        "w_down": [[0.2] for _ in range(d_model)],
                                    }
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            standalone_sc = tmp / "turn_xray" / "turn0.safetensors"
            standalone_sc.parent.mkdir(parents=True, exist_ok=True)
            n_v, n_t = 48, 3
            save_file(
                {
                    "hidden_48": torch.randn((n_v, n_t, d_model), dtype=torch.float32),
                    "z_pre_mlp_48": torch.randn((n_v, n_t, d_model), dtype=torch.float32),
                    "coda_top_logits": torch.randn((n_v, n_t, 5), dtype=torch.float32),
                    "coda_top_ids": torch.zeros((n_v, n_t, 5), dtype=torch.int32),
                    "dla_attn_48": torch.zeros((n_v, n_t), dtype=torch.float32),
                    "dla_mlp_48": torch.zeros((n_v, n_t), dtype=torch.float32),
                    "atp_visit_48": torch.zeros((n_v, n_t), dtype=torch.float32),
                    "msg_gate_norms": torch.zeros((n_v, n_t, 4), dtype=torch.float32),
                    "router_topk_idx": torch.zeros((n_v, n_t, 8), dtype=torch.int32),
                    "router_tau8_48": torch.full((n_v, n_t, 8), 0.125, dtype=torch.float32),
                    "block_alpha": torch.full((n_v, n_t, 5), 0.2, dtype=torch.float32),
                    "l23_clause_attn": torch.full((4, n_t, n_t + 1), 0.25, dtype=torch.float32),
                },
                str(standalone_sc),
                metadata={
                    "schema_version": PORTIA_INKLING_VISIT48_SCHEMA_V1,
                    "model_id": "thinkingmachines/Inkling-2-Mini",
                    "token_ids_json": "[10, 11, 12]",
                    "token_pieces_json": '["a", "b", "c"]',
                    "visit_steps_json": json.dumps(list(range(48))),
                },
            )
            wb_script = SCRIPTS_DIR / "portia_mech_interp_workbench.py"
            env = {**os.environ, "PYTHONPATH": str(SCRIPTS_DIR), "CUDA_VISIBLE_DEVICES": ""}
            proc_preserve = subprocess.run(
                [
                    sys.executable,
                    str(wb_script),
                    "visit48-xray",
                    "--sidecar",
                    str(standalone_sc),
                    "--skeleton",
                    str(skel_path),
                    "--cartridge",
                    str(cart_41_path),
                    "--out-dir",
                    str(tmp / "out_preserve4"),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            meta_preserve = json.loads(proc_preserve.stdout.strip())
            self.assertEqual(len(meta_preserve["cards"]), 4)
            self.assertTrue(meta_preserve["gate1"]["skipped"])

            proc_with_d1 = subprocess.run(
                [
                    sys.executable,
                    str(wb_script),
                    "visit48-xray",
                    "--sidecar",
                    str(standalone_sc),
                    "--bundle-dir",
                    str(only_v41_dir),
                    "--skeleton",
                    str(skel_path),
                    "--cartridge",
                    str(cart_41_path),
                    "--out-dir",
                    str(tmp / "out_all5"),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            meta_all5 = json.loads(proc_with_d1.stdout.strip())
            self.assertEqual(len(meta_all5["cards"]), 5)
            for p_str in meta_all5["cards"]:
                _assert_valid_png(self, Path(p_str))


class CartridgeProvenanceTests(unittest.TestCase):
    def test_counterfactual_flight_requires_warm_prefix_turn_tokens_and_all_visits(self):
        from types import SimpleNamespace
        from mech_interp.inkling_xray.provenance import verify_flight_cursor

        checkpoint = {"global_step": 1, "prefix_token_ids_sha256": "a" * 64, "emitted_tokens": [200008, 204]}
        state = {"turn_checkpoints": [checkpoint]}
        measured = SimpleNamespace(metadata={"prefix_token_ids_sha256": "a" * 64},
                                   token_ids=(200008, 204), visit_steps=tuple(range(48)))
        verify_flight_cursor(state, 1, measured)
        for wrong in ({"metadata": {"prefix_token_ids_sha256": "b" * 64}},
                      {"token_ids": (200008,)}, {"visit_steps": (41, 47)}):
            with self.assertRaisesRegex(ValueError, "recorded flight cursor"):
                verify_flight_cursor(state, 1, SimpleNamespace(**(vars(measured) | wrong)))
        with self.assertRaisesRegex(ValueError, "recorded turn prefix"):
            verify_flight_cursor(state, 2, measured)

    def test_verified_relocation_and_counterfactual_require_measured_bytes(self):
        import hashlib
        from mech_interp.inkling_xray.provenance import CaptureIdentity
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "relocated.json"
            path.write_text('{"banks": {}}')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            recorded = CaptureIdentity(str(Path(temp) / "moved.json"), digest)
            _, matched = recorded.bind(recorded, relocation=str(path))
            self.assertEqual(matched["comparison_mode"], "matched")
            path.write_text('{"other": 1}')
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                recorded.bind(recorded, relocation=str(path))
            stock = CaptureIdentity("none", "none")
            with self.assertRaisesRegex(ValueError, "measured sidecar"):
                recorded.bind(recorded, counterfactual="none")
            _, substituted = recorded.bind(stock, counterfactual="none")
            self.assertEqual(substituted["source_cartridge_sha256"], digest)
            self.assertEqual(substituted["analyzed_cartridge_sha256"], "none")
            self.assertEqual(substituted["comparison_mode"], "counterfactual")
            legacy = CaptureIdentity(str(path), None)
            self.assertEqual(legacy.bind(legacy)[1]["comparison_mode"], "legacy_unverified")

    def test_real_visit48_relocation_and_stock_counterfactual_plates(self):
        import json
        import os
        import subprocess
        from inkling_worker import LiveInkling2LoopEngine, capture_visit48_safetensors
        from inkling_worker.self_test import build_miniature_inkling_components

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def capture(name, manifest):
                model, tok, ll_tok = build_miniature_inkling_components(release_proof=True)
                engine = LiveInkling2LoopEngine.from_model_and_tokenizer(
                    model, tok, ll_tokenizer=ll_tok, cartridge_bundle=manifest,
                    blob_dir=root / name, use_compile=False,
                )
                target = root / (name + ".safetensors")
                capture_visit48_safetensors(engine, target, spans=[
                    {"consumer_bank": "ExoPayload:rg", "token_ids": [101, 102]}
                ], top_k_coda_logits=2)
                return target, engine.runtime_provenance.get("cartridge_path")

            slot = {"slot_lo": 8, "slot_hi": 9, "w_gate": [[0.2] * 64],
                    "w_up": [[0.3] * 64], "w_down": [[0.1] for _ in range(64)]}
            patched, source = capture("patched", {"model_id": "thinkingmachines/Inkling-2-Mini",
                                     "base_intermediate_size": 8, "widened_slots": 1,
                                     "banks": {"ExoPayload:rg": {"23": [slot]}}})
            stock, _ = capture("stock", None)
            relocated = root / "relocated.json"
            Path(source).rename(relocated)
            for name, measured, options in [
                ("matched", patched, ["--cartridge", str(relocated)]),
                ("counterfactual", stock, ["--recorded-sidecar", str(patched), "--counterfactual-cartridge", "none"]),
            ]:
                out = root / name
                cmd = [sys.executable, str(SCRIPTS_DIR / "portia_mech_interp_workbench.py"), "visit48-xray",
                       "--sidecar", str(measured), "--out-dir", str(out), *options]
                run = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(SCRIPTS_DIR)})
                self.assertEqual(run.returncode, 0, run.stderr)
                data = json.loads(run.stdout)
                self.assertEqual(data["comparison_mode"], name)
                self.assertEqual(json.loads((out / "inkling_xray_summary.json").read_bytes())["comparison_mode"], name)
                self.assertTrue(all(Path(path).read_bytes().startswith(PNG_MAGIC) for path in data["cards"]))

    def test_content_thinking_is_canonical_inkling_token(self):
        import re
        from mech_interp.inkling_xray.sidecar_schema import CHANNEL_ISA_TOKEN_IDS
        rust = SCRIPTS_DIR.parent / "crates/foundation/portia-core/src/exo/tml_v0.rs"
        value = re.search(r"const TOK_CONTENT_THINKING: u32 = ([0-9_]+)", rust.read_text()).group(1)
        self.assertEqual(CHANNEL_ISA_TOKEN_IDS["content_thinking"], int(value))

    def test_d1_coda_lens_augments_lexical_33131_bash_against_200004(self) -> None:
        from inkling_lab.skeleton import PORTIA_INKLING_SKELETON_SCHEMA_V1

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir = root / "bundle"
            d_hidden = 16
            skel_st = root / "inkling_skeleton.safetensors"

            h = torch.zeros((1, 48, d_hidden), dtype=torch.float32)
            h[:, :, 0] = 4.0
            write_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="r1",
                        task_id="t1",
                        arm="stock",
                        habitat="swe",
                        turn_seq=0,
                        anchor_kind="cot_end_handoff",
                        tok_idx=12,
                        channel="bash",
                        emitted_token_id=33_131,
                        h0_pass=True,
                    )
                ],
                mlp_in=h.clone(),
                resid_post=h,
                site_visits=list(range(48)),
            )

            spec_ids = torch.tensor([200_004, 200_040], dtype=torch.int32)
            spec_w = torch.zeros((2, d_hidden), dtype=torch.float32)
            spec_w[0, 0] = 0.5
            spec_w[1, 0] = -3.0
            lex_ids = torch.tensor([33_131], dtype=torch.int32)
            lex_w = torch.zeros((1, d_hidden), dtype=torch.float32)
            lex_w[0, 0] = 2.0
            save_file(
                {
                    "model.norm.weight": torch.ones((d_hidden,), dtype=torch.float32),
                    "vocab.special_token_ids": spec_ids,
                    "vocab.special_lm_head_rows": spec_w,
                    "vocab.lexical_token_ids": lex_ids,
                    "vocab.lexical_lm_head_rows": lex_w,
                },
                str(skel_st),
                metadata={
                    "schema_version": PORTIA_INKLING_SKELETON_SCHEMA_V1,
                    "config_json": '{"hidden_size": 16}',
                },
            )

            bundle = load_visit48_from_d1_bundle(bdir, skeleton_path=skel_st)
            self.assertEqual(bundle.token_ids, (33_131,))
            self.assertEqual(int(bundle.tensors["coda_top_ids"][-1, 0, 0].item()), 33_131)
            self.assertEqual(int(bundle.tensors["coda_top_ids"][-1, 0, 1].item()), 200_004)

    def test_d1_captured_lm_head_rows_roundtrip_out_of_skeleton_tokens_and_fail_closed_when_missing(self) -> None:
        from inkling_lab.skeleton import PORTIA_INKLING_SKELETON_SCHEMA_V1

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d_hidden = 16
            skel_st = root / "inkling_skeleton.safetensors"

            # Skeleton carries ONLY `200_004` + `200_040` + lexical `33_131` (omitting `cd`=`41_111`, `echo`=`45_678`, `sed`=`49_999`):
            spec_ids = torch.tensor([200_004, 200_040], dtype=torch.int32)
            spec_w = torch.zeros((2, d_hidden), dtype=torch.float32)
            spec_w[0, 0] = -1.0
            spec_w[1, 0] = -2.0
            lex_ids = torch.tensor([33_131], dtype=torch.int32)
            lex_w = torch.zeros((1, d_hidden), dtype=torch.float32)
            lex_w[0, 0] = 0.25
            save_file(
                {
                    "model.norm.weight": torch.ones((d_hidden,), dtype=torch.float32),
                    "vocab.special_token_ids": spec_ids,
                    "vocab.special_lm_head_rows": spec_w,
                    "vocab.lexical_token_ids": lex_ids,
                    "vocab.lexical_lm_head_rows": lex_w,
                },
                str(skel_st),
                metadata={
                    "schema_version": PORTIA_INKLING_SKELETON_SCHEMA_V1,
                    "config_json": '{"hidden_size": 16}',
                },
            )

            cd_tid, echo_tid, sed_tid = 41_111, 45_678, 49_999
            h = torch.zeros((2, 48, d_hidden), dtype=torch.float32)
            # Anchor 0 (`command_head`, `cd`): aligns along dim 1:
            h[0, :, 1] = 4.0
            # Anchor 1 (`subcommand_head`, `echo`): mid visits align along dim 2 (`echo`), final visit flips to dim 3 (`sed`):
            h[1, :30, 2] = 4.0
            h[1, 30:, 3] = 4.0

            anchors = [
                AnchorRecord(
                    anchor_id=0,
                    parent_anchor_id=None,
                    run_id="r1",
                    task_id="t1",
                    arm="stock",
                    habitat="swe",
                    turn_seq=0,
                    anchor_kind="command_head",
                    tok_idx=15,
                    channel="bash",
                    emitted_token_id=cd_tid,
                    h0_pass=True,
                ),
                AnchorRecord(
                    anchor_id=1,
                    parent_anchor_id=0,
                    run_id="r1",
                    task_id="t1",
                    arm="stock",
                    habitat="swe",
                    turn_seq=0,
                    anchor_kind="subcommand_head",
                    tok_idx=21,
                    channel="bash",
                    emitted_token_id=echo_tid,
                    h0_pass=False,
                ),
            ]

            # 1. WITHOUT `d1_captured_lm_head_{token_ids,rows}`, missing out-of-skeleton `ch_tid` MUST fail closed
            #    and NEVER silently substitute `top_pos[-1, col_i, 0]` (`33_131`):
            bdir_missing = root / "bundle_missing_captured"
            write_unified_bundle(
                bdir_missing,
                anchors=anchors,
                mlp_in=h.clone(),
                resid_post=h.clone(),
                site_visits=list(range(48)),
            )
            with self.assertRaisesRegex(ValueError, "refusing silent top-1 fallback"):
                load_visit48_from_d1_bundle(bdir_missing, skeleton_path=skel_st)

            # 2. WITH `d1_captured_lm_head_{token_ids,rows}`, out-of-skeleton `cd` / `echo` / `sed` round-trip
            #    with exact `30 * tanh(z / 30)` Coda-Lens margins, `"cmd"`/`"subcmd"` badges, and `mid_knew_late_overwrote`:
            cap_ids = torch.tensor([33_131, cd_tid, echo_tid, sed_tid], dtype=torch.int32)
            cap_rows = torch.zeros((4, d_hidden), dtype=torch.bfloat16)
            cap_rows[0, 0] = 0.25  # deduplicated against skeleton lexical `33_131`
            cap_rows[1, 1] = 2.5   # `cd`
            cap_rows[2, 2] = 2.0   # `echo`
            cap_rows[3, 3] = 3.0   # `sed` (late competitor beating `echo` at `v >= 30`)

            bdir_ok = root / "bundle_with_captured"
            write_unified_bundle(
                bdir_ok,
                anchors=anchors,
                mlp_in=h.clone(),
                resid_post=h.clone(),
                site_visits=list(range(48)),
                captured_lm_head_token_ids=cap_ids,
                captured_lm_head_rows=cap_rows,
            )
            loaded = load_visit48_from_d1_bundle(bdir_ok, skeleton_path=skel_st, top_k_coda=4)
            self.assertEqual(loaded.token_pieces, ("t0:cmd@15", "t0:subcmd@21"))
            self.assertEqual(loaded.token_ids, (cd_tid, echo_tid))
            self.assertEqual(int(loaded.tensors["coda_top_ids"][-1, 0, 0].item()), cd_tid)
            self.assertEqual(int(loaded.tensors["coda_top_ids"][17, 1, 0].item()), echo_tid)
            self.assertEqual(int(loaded.tensors["coda_top_ids"][-1, 1, 0].item()), sed_tid)
            self.assertEqual(loaded.tensors["mid_knew_late_overwrote"].tolist(), [0, 1])

            # Verify exact `30 * tanh((4.0 * 2.5) / 30)` Coda-Lens logit on `cd` (`||h||_rms == 1.0` since 1 of 16 dims is 4.0):
            expected_cd_logit = float(30.0 * torch.tanh(torch.tensor(10.0 / 30.0)).item())
            self.assertAlmostEqual(
                float(loaded.tensors["coda_top_logits"][-1, 0, 0].item()),
                expected_cd_logit,
                places=3,
            )


class Visit42Patchscopes5TowerAndEditHingeTests(unittest.TestCase):
    def test_5tower_block_attn_res_unshifted_fallback_descending_router_and_clause_split(self) -> None:
        from inkling_lab.skeleton import PORTIA_INKLING_SKELETON_SCHEMA_V1
        from mech_interp.inkling_xray import (
            compute_block_attn_res_and_sink_lens,
            render_episode_flight_ekg,
            replay_offline_final_input_5tower,
        )

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            d_hidden = 16
            skel_path = tmp / "inkling_skeleton.safetensors"

            # Orthogonal tower directions on dims 0..4 so each canonical tower's weight is uniquely identifiable:
            q_final = torch.zeros((1, d_hidden), dtype=torch.float32)
            q_final[0, 0] = 2.0  # Slot 0: v_emb
            q_final[0, 1] = 1.5  # Slot 1: v05
            q_final[0, 2] = 1.0  # Slot 2: v35
            q_final[0, 3] = 2.5  # Slot 3: v41
            q_final[0, 4] = 3.0  # Slot 4: v47
            q_l08 = torch.zeros((1, d_hidden), dtype=torch.float32)
            q_l08[0, 1] = 2.0

            spec_ids = torch.tensor([200_004, 200_040], dtype=torch.int32)
            spec_w = torch.zeros((2, d_hidden), dtype=torch.float32)
            spec_w[0, 4] = -1.0
            spec_w[1, 4] = 2.0
            sk_tensors = {
                "model.norm.weight": torch.ones((d_hidden,), dtype=torch.float32),
                "model.final_input.query": q_final,
                "model.final_input.norm.weight": torch.ones((d_hidden,), dtype=torch.float32),
                "model.layers.8.mlp_input.query": q_l08,
                "model.layers.8.mlp_input.norm.weight": torch.ones((d_hidden,), dtype=torch.float32),
                "vocab.special_token_ids": spec_ids,
                "vocab.special_lm_head_rows": spec_w,
            }
            save_file(
                sk_tensors,
                str(skel_path),
                metadata={
                    "schema_version": PORTIA_INKLING_SKELETON_SCHEMA_V1,
                    "config_json": '{"hidden_size": 16}',
                },
            )

            h = torch.zeros((1, 48, d_hidden), dtype=torch.float32)
            h[0, 5, 1] = 4.0   # v05 -> dim 1
            h[0, 11, 2] = 4.0  # v11 -> dim 2 (must NOT leak into Pass-1 Block-2 v20!)
            h[0, 35, 2] = 4.0  # v35 -> dim 2
            h[0, 41, 3] = 4.0  # v41 -> dim 3
            h[0, 47, 4] = 4.0  # v47 -> dim 4
            v_emb = torch.zeros((1, d_hidden), dtype=torch.float32)
            v_emb[0, 0] = 4.0  # v_emb -> dim 0

            # Ascending-by-ID `expert_fires` at v41 where low-ID `e4` has small weight `0.24` and `e98` has `1.61`:
            ef_records = [
                ExpertFireRecord(
                    anchor_id=0,
                    visit_idx=41,
                    layer=17,
                    top8_ids=[4, 15, 35, 98, 255, 255, 255, 255],
                    top8_weights=[0.24, 0.31, 0.42, 1.61, 0.0, 0.0, 0.0, 0.0],
                )
            ]
            # 4 prompt clauses (`clauses 0..1` = 0.07 Task Spec vs `clauses 2..3` = 0.81 Harness Boilerplate):
            attn_records = [
                AttnSpanRecord(0, 47, 0, "goal_clause_0", 0.04),
                AttnSpanRecord(0, 47, 0, "goal_clause_1", 0.03),
                AttnSpanRecord(0, 47, 0, "goal_clause_2", 0.45),
                AttnSpanRecord(0, 47, 0, "goal_clause_3", 0.36),
                AttnSpanRecord(0, 47, 0, "self_prev_edits", 0.05),
                AttnSpanRecord(0, 47, 0, "live_traceback", 0.04),
                AttnSpanRecord(0, 47, 0, "sink", 0.03),
            ]
            bdir = tmp / "b_5tower"
            write_unified_bundle(
                bdir,
                anchors=[
                    AnchorRecord(
                        anchor_id=0,
                        parent_anchor_id=None,
                        run_id="r1",
                        task_id="t1",
                        arm="stock",
                        habitat="swe",
                        turn_seq=0,
                        anchor_kind="cot_end_handoff",
                        tok_idx=9,
                        channel="bash",
                        emitted_token_id=200_040,
                        h0_pass=True,
                    )
                ],
                mlp_in=h.clone(),
                resid_post=h.clone(),
                site_visits=list(range(48)),
                expert_fires=ef_records,
                attn_spans=attn_records,
            )

            # (a) Legacy 4-tower fallback (`v_emb=None`): Slot 0 is 0.0, Slots 1..4 stay un-shifted!
            b_4t = load_visit48_from_d1_bundle(bdir, skeleton_path=skel_path)
            alpha_4t = b_4t.tensors["block_alpha"][-1, 0]
            self.assertEqual(float(alpha_4t[0].item()), 0.0)
            self.assertAlmostEqual(float(alpha_4t.sum().item()), 1.0, places=5)
            self.assertTrue(float(alpha_4t[4]) > float(alpha_4t[3]) > float(alpha_4t[1]) > float(alpha_4t[2]) > 0.0)
            # At `v20` (`L08` Pass-1 Block 2), Slot 2 & Slot 3 must be exact `0.0` (Pass-1 reset `block_states` to `[v_emb, v05]`):
            self.assertEqual(float(b_4t.tensors["block_alpha"][20, 0, 2].item()), 0.0)
            self.assertEqual(float(b_4t.tensors["block_alpha"][20, 0, 3].item()), 0.0)

            # (b) Full 5-tower (`v_emb` supplied): Slot 0 (`v_emb`) active without shifting Slots 1..4:
            b_5t = load_visit48_from_d1_bundle(bdir, skeleton_path=skel_path, v_emb=v_emb)
            alpha_5t = b_5t.tensors["block_alpha"][-1, 0]
            self.assertAlmostEqual(float(alpha_5t.sum().item()), 1.0, places=5)
            self.assertTrue(float(alpha_5t[4]) > float(alpha_5t[3]) > float(alpha_5t[0]) > float(alpha_5t[1]) > float(alpha_5t[2]) > 0.0)

            rep5 = replay_offline_final_input_5tower(
                h.transpose(0, 1), sk_tensors, v_emb=v_emb, lm_head_weight=spec_w
            )
            self.assertTrue(torch.allclose(rep5["alpha_5"][0], alpha_5t, atol=1e-5))
            self.assertGreater(float(rep5["logits"][0, 1] - rep5["logits"][0, 0]), 0.0)

            # (c) Descending `top8_weights` router sort (`e98 @ 1.61` first, NOT `e4 @ 0.24`):
            self.assertEqual(b_5t.tensors["router_topk_idx"][41, 0, :4].tolist(), [98, 35, 15, 4])
            self.assertEqual(b_5t.tensors["router_topk_idx"][41, 0, 4:].tolist(), [-1, -1, -1, -1])
            self.assertAlmostEqual(float(b_5t.tensors["router_tau8_48"][41, 0, 0].item()), 1.61, places=5)

            # (d) Task Spec (`clauses 0..1` = 0.07) separated from Harness Boilerplate (`clauses 2+` = 0.81):
            l4 = compute_block_attn_res_and_sink_lens(b_5t)
            self.assertAlmostEqual(float(l4["l23_span_mean"][0, 0]), 0.07, places=5)
            self.assertAlmostEqual(float(l4["l23_harness_mean"][0]), 0.81, places=5)
            ekg_png = render_episode_flight_ekg(b_5t, tmp / "ekg_5tower.png")
            _assert_valid_png(self, ekg_png)

    def test_visit42_patchscopes_clock4_flip_tower23_bundle_4tok_collar_and_choir_batch(self) -> None:
        from inkling_worker.self_test import build_miniature_inkling_components
        from inkling_worker.visit48_capture import (
            CLOCK4_COORDS,
            DEFAULT_CHOIR_PROMPTS,
            PASS2_EXIT_CLOCK4_POLARITY,
            PASS2_EXIT_REFERENCE_RMS,
            make_coda_patchscope_layer_executor,
            normalize_clock_tensor_for_coda_entry,
            run_bicameral_coda_interview,
        )
        from worker_common.inkling_loop_pass import RecurrentLoopTopology, run_48_visit_pass

        # 1. `CLOCK4` Pass-2 exit polarity normalization (`2304`-D): exact polarity, 1-homogeneity, idempotence, & ballast drop:
        g = torch.Generator(device="cpu").manual_seed(42)
        v_beat1 = torch.randn((2304,), generator=g)
        nonclock_mask = torch.ones((2304,), dtype=torch.bool)
        for c in CLOCK4_COORDS:
            nonclock_mask[c] = False
        target_nc_rms = ((2304.0 * (PASS2_EXIT_REFERENCE_RMS**2) - sum(p * p for p in PASS2_EXIT_CLOCK4_POLARITY)) / 2300.0) ** 0.5
        v_beat1[nonclock_mask] *= target_nc_rms / float(v_beat1[nonclock_mask].pow(2).mean().sqrt().item())
        v_beat1[2027], v_beat1[2230], v_beat1[378], v_beat1[924] = 178.0, -110.0, 90.0, 45.0

        rms_before = float(v_beat1.pow(2).mean().sqrt().item())
        v_flipped = normalize_clock_tensor_for_coda_entry(v_beat1)
        rms_after = float(v_flipped.pow(2).mean().sqrt().item())
        self.assertLess(rms_after, rms_before)
        self.assertAlmostEqual(rms_after, PASS2_EXIT_REFERENCE_RMS, places=3)
        for coord, expected_val in zip(CLOCK4_COORDS, PASS2_EXIT_CLOCK4_POLARITY):
            self.assertAlmostEqual(float(v_flipped[coord].item()), expected_val, places=3)
        # Idempotence (`put_put`) and 1-homogeneity:
        self.assertTrue(torch.allclose(normalize_clock_tensor_for_coda_entry(v_flipped), v_flipped, atol=1e-5))
        self.assertTrue(
            torch.allclose(normalize_clock_tensor_for_coda_entry(2.5 * v_beat1), 2.5 * v_flipped, atol=1e-4)
        )

        # 2. Pre-`L18` (`v42`) `Tower 2` + `Tower 3` `block_states` patching across a `4`-token `ShortConv` collar:
        model, tok, _ = build_miniature_inkling_components()
        topo = RecurrentLoopTopology.from_text_config(model.config)
        d_m = int(model.config.hidden_size)
        coda_v = topo.prelude_layers + topo.loop_passes * topo.loop_layers
        self.assertEqual(coda_v, 42)

        t3_probe = torch.full((2, d_m), 3.25, dtype=torch.float32)
        t2_probe = torch.full((2, d_m), -1.75, dtype=torch.float32)
        collar_span = [2, 3, 4, 5]
        exec_fn = make_coda_patchscope_layer_executor(
            target_visits=42,
            tower3_vectors=t3_probe,
            tower2_vectors=t2_probe,
            span_positions=collar_span,
            coda_entry_visit=42,
        )
        observed_b42: dict[str, torch.Tensor] = {}

        def _obs(v_idx: int, _resid: torch.Tensor, trace: object) -> None:
            if v_idx == 42:
                observed_b42["after"] = getattr(trace, "block_states_after").detach().clone()

        inp = torch.tensor([[11, 12, 13, 13, 13, 13, 14, 15]] * 2, dtype=torch.long)
        _ = run_48_visit_pass(
            model,
            inp,
            use_cache=False,
            return_logits=True,
            layer_executor=exec_fn,
            visit_observer=_obs,
            build_hf_masks=True,
            topology=topo,
        )
        b_after = observed_b42["after"].float()  # [B=2, S=8, 4, D] = [v_emb, v05, Tower2(v35), Tower3(v41)]
        self.assertEqual(int(b_after.shape[-2]), 4)
        self.assertTrue(torch.allclose(b_after[:, collar_span, 3, :], t3_probe.unsqueeze(1).expand(2, 4, d_m), atol=1e-5))
        self.assertTrue(torch.allclose(b_after[:, collar_span, 2, :], t2_probe.unsqueeze(1).expand(2, 4, d_m), atol=1e-5))
        # Non-collar tokens remain unperturbed:
        self.assertFalse(torch.allclose(b_after[:, 0, 3, :], t3_probe[:, :]))

        # 3. Batched `[B = len(prompts)]` `run_bicameral_coda_interview` across `(11, 17, 23, 29, 35, 41)`:
        fake_hidden = torch.randn((48, 5, d_m), generator=g)
        choir = run_bicameral_coda_interview(
            model,
            tok,
            fake_hidden,
            visits=(11, 17, 23, 29, 35, 41),
            prompts=DEFAULT_CHOIR_PROMPTS[:3],
            max_new_tokens=3,
        )
        self.assertEqual(choir["target_patch_visit"], 42)
        self.assertEqual(choir["collar_width"], 4)
        self.assertEqual(choir["batch_size_per_visit"], 3)
        for v_id in (11, 17, 23, 29, 35, 41):
            rows_v = choir["interviews_by_visit"][v_id]
            self.assertEqual(len(rows_v), 3)
            for row_p in rows_v:
                self.assertEqual(len(row_p["collar_positions"]), 4)
                self.assertEqual(len(row_p["token_ids"]), 3)
                self.assertEqual(row_p["clock_normalized"], v_id < 41)
                self.assertTrue(row_p["tower2_patched"])

    def test_coordinate_free_wt_and_intra_edit_echopraxia_hinge_extractor(self) -> None:
        from mech_interp.inkling_xray import extract_intra_edit_echopraxia_hinge

        # Include a thinking mention of "old_string"/"new_string" + escaped quotes inside JSON `old_string` -> `new_string`:
        pieces = [
            "<|content_thinking|>",
            'Check "old_string" and "new_string" carefully.',
            "<|end_thinking|>",
            "<|invoke_edit|>",
            '{"file_path":"a.py","old_string":"',
            'msg = \\"v1\\"',
            "\\nreturn ",
            "x + 1",
            '", "new_string',
            '": "',
            'msg = \\"v1\\"',
            "\\nreturn ",
            "x * 2",
            '"}',
        ]
        tids = [200_008, 101, 200_009, 200_052, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111]
        n_t, d_m = len(tids), 2304
        states = torch.ones((48, n_t, d_m), dtype=torch.float32) * 0.2

        # Inject huge CLOCK4 outlier flips on framing token 4 (`{"file_path":...`) with 0 semantic loop rotation:
        for c_clk in (2027, 2230, 378, 924):
            states[17, :, c_clk] = 175.0
            states[41, :, c_clk] = -78.0

        # Give `old_string` token 7 (`"x + 1"`) moderate loop work + entropy, and `new_string` token 12 (`"x * 2"`) peak synthesis work:
        states[17, 7, :512] = 1.0
        states[41, 7, :256] = 1.0
        states[41, 7, 256:512] = -0.5

        states[17, 12, :512] = 1.0
        states[41, 12, :512] = -1.0  # orthogonal/anti-aligned semantic synthesis rotation

        entropies = torch.tensor(
            [0.0, 0.4, 0.0, 0.0, 0.0, 0.2, 0.1, 1.1, 0.0, 0.0, 0.15, 0.1, 2.4, 0.0],
            dtype=torch.float32,
        )
        hinge = extract_intra_edit_echopraxia_hinge(
            tids, pieces, states, v47_entropies=entropies, top_k_new_string=3
        )
        old_peak, delim_hinge, new_top = hinge

        self.assertTrue(hinge.is_edit_payload)
        # Framing token 4 has `w_t == 0.0`, and scrubbed loop_work ignores the `+175 -> -78` CLOCK4 flip:
        self.assertEqual(float(hinge.w_t[4].item()), 0.0)
        self.assertAlmostEqual(float(hinge.loop_work_v17_v41[4].item()), 0.0, places=5)
        # Exact hinge coordinates across `old_string` (`5..7`), delimiter `", "new_string": "` (`8..9` -> hinge `9`), and `new_string` (`10..12` -> peak `12`):
        self.assertEqual(hinge.old_string_token_indices, (5, 6, 7))
        self.assertEqual(hinge.delimiter_token_indices, (8, 9))
        self.assertEqual(hinge.new_string_token_indices, (10, 11, 12))
        self.assertEqual(old_peak, 7)
        self.assertEqual(delim_hinge, 9)
        self.assertEqual(new_top[0], 12)
        self.assertGreater(float(hinge.w_t[12].item()), float(hinge.w_t[7].item()))


if __name__ == "__main__":
    unittest.main()
