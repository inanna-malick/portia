"""Gate-1 regressions: rare interior negatives and fit-only sidecar geometry."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.tests.mech_interp.fixtures.plan import as_sql_plan
from unittest.mock import patch

from safetensors.torch import save_file
import torch

from mech_interp.fisher_compiler import (
    OracleFitPolicy,
    _solve_two_factor_span_diode, _unwrap_sql_circuit_plan, _verify_preloaded_bundle_provenance,
    build_orient_stage_tables, compile_fisher_cartridge_from_captures, compute_trajectory_pair_midpoint_gram,
    fit_sibling_pair_g_pair_whitener, load_capture_bundle, resolve_lowered_circuit_plan,
    segment_capture_episodes, segment_capture_trajectories,
)
from mech_interp.fisher_compiler.capture import cold_capture_episodes
from portia_schemas import CaptureMetadata
from mech_interp.fisher_compiler.router import _guarded_carry_gate, _stage_carry_deltas
from mech_interp.sql_organs.diagnostics_and_rails import assess_rails, measure_interior_silence
from tests.lab_bridge.test_rust_circuit_plan_seam import _synthetic_capture_bundle


def _ranked_capture(meta, modes):
    # Tiny vocabulary models independent of the checkpoint, as in these synthetic activation fixtures.
    words = {mode: i + 1 for i, mode in enumerate(("Probe", "Read", "Ask", "Write", "Result", "Abstain"))}
    meta["router_mode_first_tokens"] = {str(token): mode for mode, token in words.items()}
    for record in meta["oracle_decisions"]:
        expected = modes[record["rule"]]
        agrees = record["model_agrees"]
        record.update(expected_mode=expected, model_mode=expected if agrees else None)
        if agrees is None:
            record.update(raw_top_token_ids=[], observed_choice={"kind": "missing_ranking"})
        elif agrees:
            record.update(raw_top_token_ids=[words[expected]], observed_choice={"kind": "mode", "value": expected})
        else:
            record.update(raw_top_token_ids=[42], observed_choice={"kind": "other_token", "value": 42})
    for ob in meta["obligations"]:
        if ob["bank_name"] == "OrientTrunk":
            ob["expected_mode"] = modes[ob["obligation_id"]]


class CompilerSeams(unittest.TestCase):
    def test_stage_pairs_use_physical_turns_and_all_sources_of_a_shared_canonical_cursor(self):
        probe, read, write = "R1_probe_catalog_initial", "R3b_read_candidates", "R8a_write_target_row"
        turns = [
            # Two cold turns on the same physical trajectory, followed by two warm siblings.
            (0, 1, "cold", read, 0, True), (0, 1, "cold", probe, 4, True),
            (0, 2, "warm", read, 0, False), (0, 3, "warm", write, 12, True),
            # Another cold root in the same fold, plus a held-out warm trajectory with both sibling stages.
            (0, 4, "cold", read, 0, True),
            (1, 5, "warm", read, 20, True), (1, 5, "warm", write, 24, True),
        ]
        decisions = [
            dict(router_row=4*i, capture_row_count=4, positive_router_row=canonical, world_id=world,
                 trajectory_id=f"{trajectory:064x}", entry=entry, rule=rule, warranted=True, model_agrees=agrees,
                 episode_index=world, tree_id=f"tree-{world}", node_id=trajectory, variant="canonical_primary")
            for i, (world, trajectory, entry, rule, canonical, agrees) in enumerate(turns)
        ]
        worlds = [world for world, *_ in turns for _ in range(4)]
        banks = ["OrientTrunk", "OrientTrunk", "ModePlan:Read", "ModePayload:Read"] * len(turns)
        obligations = [
            dict(obligation_id=rule, bank_name="OrientTrunk", positive_prompt_indices=positive,
                 background_prompt_indices=[1, 21])
            for rule, positive in ((probe, [4]), (read, [0, 20]), (write, [12, 24]))
        ]
        meta = dict(oracle_decisions=decisions, row_trajectory_ids=worlds, capture_row_banks=banks,
                    obligations=obligations)
        _ranked_capture(meta, {probe: "Probe", read: "Read", write: "Write"})
        activations = torch.arange(len(worlds), dtype=torch.float32).view(-1, 1)
        # Raw auxiliary-layer values can differ for equal canonical target-layer vectors.
        for receipts in (decisions, [{k: v for k, v in d.items() if k != "capture_row_count"} for d in decisions]):
            capture = dict(meta, oracle_decisions=receipts)
            episodes = segment_capture_episodes(capture, len(worlds), worlds)
            self.assertEqual(episodes, [0]*8 + [1]*4 + [2]*4 + [3]*4 + [4]*8)
            self.assertEqual(cold_capture_episodes(capture, worlds, episodes), {0, 3})
            raw, stages, bg = build_orient_stage_tables(capture, activations, worlds, {0})
            self.assertEqual(raw[read].flatten().tolist(), [0.])
            self.assertEqual(bg.flatten().tolist(), [1.])
            self.assertEqual({k: {r: v.item() for r, v in s.items()} for k, s in stages.items()},
                             {0: {read: 0., probe: 4.}, 1: {read: 8.}, 2: {write: 12.}, 3: {read: 16.}})
            self.assertEqual(compute_trajectory_pair_midpoint_gram(stages, 1, [])[1], 0)
        selected, _, _ = OracleFitPolicy(exclude_warranted_disagreements=True).select(meta, {}, worlds, {0})
        _, retained, _ = build_orient_stage_tables(selected, activations, worlds, {0})
        self.assertEqual(set(retained), {0, 2, 3})
        self.assertEqual(meta["oracle_decisions"][2]["positive_router_row"], 0)
        missing_receipts = {k: v for k, v in meta.items() if k != "oracle_decisions"}
        with self.assertRaisesRegex(ValueError, "oracle_decisions"):
            segment_capture_episodes(dict(missing_receipts, calibration_worlds=[]), len(worlds), worlds)

        for changed in (dict(capture_row_count=3), dict(capture_row_count=None), dict(router_row=1),
                        dict(world_id=1), dict(trajectory_id="bad"), dict(positive_router_row=2)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                segment_capture_episodes(dict(meta, oracle_decisions=[decisions[0] | changed, *decisions[1:]]),
                                         len(worlds), worlds)
        for changes in (dict(entry="warm"), dict(node_id=2), dict(trajectory_id=decisions[-1]["trajectory_id"]),
                        dict(trajectory_id="f"*64)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "physical trajectory coordinates"):
                segment_capture_episodes(dict(meta, oracle_decisions=[decisions[0] | changes, *decisions[1:]]),
                                         len(worlds), worlds)

    def test_midpoint_gram_requires_both_stages_on_two_real_fit_trajectories(self):
        read, write = "R3b_read", "R8a_write"
        worlds = [0, 0, 1, 1]
        activations = torch.tensor([[1.], [3.], [5.], [7.]])
        obligations = [
            dict(bank_name="OrientTrunk", obligation_id=rule, positive_prompt_indices=rows)
            for rule, rows in ((read, [0, 2]), (write, [1, 3]))
        ]
        for same_room, expected_pairs in ((False, 0), (True, 1)):
            decisions = []
            for i, world in enumerate(worlds):
                room = 1 if same_room else i % 2 + 1
                decisions.append(dict(router_row=i, capture_row_count=1, positive_router_row=i, world_id=world,
                                      trajectory_id=f"{4 * world + room:064x}", tree_id=f"tree-{world}",
                                      episode_index=world, node_id=room, variant="canonical_primary",
                                      entry="warm", rule=(read, write)[i % 2], warranted=True))
            meta = dict(row_trajectory_ids=worlds, oracle_decisions=decisions, obligations=obligations)
            for fit, count in (({0, 1}, expected_pairs), ({0}, 0)):
                _, stages, _ = build_orient_stage_tables(meta, activations, worlds, fit)
                gram, used = compute_trajectory_pair_midpoint_gram(stages, 1, [])
                self.assertEqual(used, count)
                self.assertEqual(gram.item(), 4. if count else 0.)

    def test_oracle_fit_rejects_modified_router_rankings_and_missing_evidence(self):
        from copy import deepcopy
        rule = "R1_probe_catalog_initial"
        source = dict(row_trajectory_ids=[1], oracle_decisions=[
            dict(rule=rule, warranted=True, model_agrees=False, router_row=0, world_id=1,
                 trajectory_id="1"*64, positive_router_row=0)
        ], obligations=[dict(obligation_id=rule, bank_name="OrientTrunk", positive_prompt_indices=[0])])
        _ranked_capture(source, {rule: "Probe"})
        policy = OracleFitPolicy(min_fit_worlds_per_rule=1)
        for field, value in [("raw_top_token_ids", []), ("raw_top_token_ids", [41]),
                             ("model_agrees", None), ("model_mode", "Read"),
                             ("observed_choice", {"kind": "missing_ranking"})]:
            subject = deepcopy(source)
            subject["oracle_decisions"][0][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "ranking"):
                policy.select(subject, {}, [1], {1})

    def test_oracle_fit_counts_supported_trajectories_and_preserves_guard_and_shared_positives(self):
        worlds = [0, 0, 0, 0, 1, 0]
        rule = 'R6_ask_ambiguous_candidates'
        other = 'R8a_write_target_row'
        def decision(row, canonical, agrees, trajectory, label=rule):
            return dict(router_row=row, positive_router_row=canonical, model_agrees=agrees, warranted=True,
                        world_id=worlds[row], trajectory_id=f'{trajectory:064x}', rule=label)
        decisions = [
            decision(0, 0, False, 1), decision(1, 0, True, 2), decision(2, 2, False, 3),
            decision(3, 0, None, 2), decision(4, 4, False, 4), decision(5, 5, True, 5, other),
        ]
        obligation = dict(obligation_id=rule, bank_name='OrientTrunk', positive_prompt_indices=[0, 2, 4],
                          negative_prompt_indices=[5], background_prompt_indices=[])
        meta = dict(oracle_decisions=decisions, row_trajectory_ids=worlds,
                    obligations=[obligation, dict(obligation, obligation_id=other, positive_prompt_indices=[5])],
                    sibling_pairs=dict(router_rows=[[0, 5], [1, 5]], world_ids=[0, 0]))
        _ranked_capture(meta, {rule: "Ask", other: "Write"})
        tensors = {'sibling_pairs.post_pos_mean.22': torch.eye(2), 'sibling_pairs.post_neg_mean.22': torch.zeros(2, 2)}
        policy = OracleFitPolicy(exclude_warranted_disagreements=True, min_fit_worlds_per_rule=1,
                                 min_fit_trajectories_per_rule=1)
        selected, excluded, report = policy.select(meta, tensors, worlds, {0})
        self.assertEqual(report['rules'][rule], dict(fit_positive_rows=1, fit_worlds=1, fit_trajectories=1))
        self.assertEqual(excluded, {0})
        self.assertEqual(selected['obligations'][0]['positive_prompt_indices'], [0, 4])
        self.assertEqual(selected['obligations'][0]['negative_prompt_indices'], [5])
        self.assertEqual(meta['obligations'][0]['positive_prompt_indices'], [0, 2, 4])
        _, used = fit_sibling_pair_g_pair_whitener(tensors, 22, 2, meta=selected, fit_trajs={0}, excluded_pairs=excluded)
        self.assertEqual(used, 1)
        for strict in (OracleFitPolicy(min_fit_worlds_per_rule=2),
                       OracleFitPolicy(exclude_warranted_disagreements=True, min_fit_trajectories_per_rule=2)):
            with self.assertRaisesRegex(ValueError, rule + ': insufficient fit support'):
                strict.select(meta, tensors, worlds, {0})
        for changed in (dict(oracle_decisions=decisions[:-1]),
                        dict(oracle_decisions=[dict(decisions[0], world_id=1), *decisions[1:]]),
                        dict(oracle_decisions=[dict(decisions[0], positive_router_row=4), *decisions[1:]]),
                        dict(capture_row_banks=['ModePayload:Read'] * len(worlds)),
                        dict(sibling_pairs=dict(router_rows=[[0, 4], [1, 5]], world_ids=[0, 0]))):
            with self.assertRaises(ValueError):
                policy.select(meta | changed, tensors, worlds, {0})
        old = {key: value for key, value in meta.items() if key != 'oracle_decisions'}
        self.assertIs(OracleFitPolicy().select(old, tensors, worlds, {0})[0], old)
        with self.assertRaisesRegex(ValueError, 'oracle_decisions'):
            policy.select(old, tensors, worlds, {0})

    def test_compiler_reports_only_fit_worlds_for_opt_in_oracle_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            data = _synthetic_capture_bundle(Path(tmp), 32, 'Qwen/Qwen3.5-2B-Base', 6144)
            # Rows following the final recorded router cursor are its prefill/plan span.
            data['row_trajectory_ids'][6:] = [1] * 6
            data['oracle_decisions'] = [
                dict(router_row=i, positive_router_row=i, capture_row_count=7 if i == 5 else 1,
                     entry="cold", world_id=data['row_trajectory_ids'][i],
                     episode_index=i, tree_id=f"tree-{i}", node_id=0, variant="canonical_primary",
                     trajectory_id=f'{i:064x}', rule=ob['obligation_id'], warranted=True, model_agrees=None)
                for ob in data['obligations'] if ob['bank_name'] == 'OrientTrunk'
                for i in ob['positive_prompt_indices']
            ]
            _ranked_capture(data, {ob["obligation_id"]: ob["expected_mode"] for ob in data["obligations"] if ob["bank_name"] == "OrientTrunk"})
            capture.write_text(json.dumps(data))
            policy = OracleFitPolicy(min_fit_trajectories_per_rule=1, min_fit_worlds_per_rule=1)
            result = compile_fisher_cartridge_from_captures(capture, oracle_fit=policy, guard_trajs={1}, router_only=True)
            self.assertEqual(result['oracle_fit_support']['rules']['R1_probe_catalog_initial'],
                             dict(fit_worlds=1, fit_trajectories=1, fit_positive_rows=1))

    def test_diagnostic_capture_is_readable_but_never_compiled_even_if_preloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            sidecar = Path(tmp) / 'capture.safetensors'
            save_file({'activations.22': torch.ones(2, 2)}, sidecar)
            capture.write_text(json.dumps(dict(status='diagnostic_activations', activations_safetensors=sidecar.name)))
            bundle = load_capture_bundle(capture)
            self.assertEqual(bundle[0]['status'], 'diagnostic_activations')
            for preload in (bundle, None):
                with self.subTest(preloaded=preload is not None), self.assertRaisesRegex(ValueError, 'diagnostic_activations'):
                    compile_fisher_cartridge_from_captures(capture, preloaded_bundle=preload)

    def test_opener_offsets_are_validated_before_grouping_and_require_guard_positives(self):
        bank, opener = 'ModePayload:Write', 'payload_write_opener_update'
        entry = dict(w_gate=[[0.]], w_up=[[0.]], w_down=[[1.]], obligation_id=opener)
        obligation = dict(bank_name=bank, layer=0, obligation_id=opener, positive_prompt_indices=[0], negative_prompt_indices=[2])
        other = dict(obligation, obligation_id='other')
        plan = dict(shared_induction_ledges=[dict(bank_name=bank, name=opener)])
        def audit(offsets, obligation):
            manifest = dict(banks={bank: {'0': [dict(entry, slot_lo=index, slot_hi=index + 1, cursor_offset=offset)
                                                for index, offset in enumerate(offsets)]}})
            meta = dict(obligations=[obligation], capture_row_banks=[bank] * 3)
            silence = measure_interior_silence(manifest, meta, {'activations.0': torch.zeros(3, 1)}, [0, 1, 1], {1},
                                 dict(fork_token_offset=1), None, plan=plan)
            return manifest, silence
        for metadata in (obligation, other):
            for invalid in (False, 0.0):
                for offsets in ((0, invalid), (invalid, 0)):
                    with self.subTest(metadata=metadata, offsets=offsets), self.assertRaisesRegex(ValueError, opener + '.*cursor_offset'):
                        audit(offsets, metadata)
        manifest, silence = audit([0], obligation)
        row, = [row for row in silence['rows'] if row['id'] == opener]
        self.assertEqual((row['status'], row['positive_rows_checked']), ('missing_guard_positive', 0))
        guard = dict(dtype='bfloat16', total_columns_checked=1, banks=manifest['banks'], unhooked_forward_verified=True, recursive_hook_count_after=0)
        failures = assess_rails(manifest, guard, {}, silence, {})['failures']
        self.assertTrue(any(opener in failure and 'recapture' in failure and 'guard world' in failure for failure in failures))
        _, silence = audit([0], dict(obligation, positive_prompt_indices=[1]))
        self.assertTrue(any(row['id'] == opener and row['status'] == 'compiled' for row in silence['rows']))

    def test_revise_carry_rank_loss_keeps_centroid_and_negative_guard(self):
        carry = torch.eye(2)
        gate = torch.tensor([1., 2.])
        def project(basis, negatives=()):
            return _guarded_carry_gate('R8b_write_after_operator_revise', gate, carry[1:], negatives, basis)
        torch.testing.assert_close(project(carry), torch.tensor([0., 2.]))
        eye_dir = torch.tensor([1., -.4])
        self.assertGreater(gate @ eye_dir, 0.)
        self.assertLess(project(carry) @ eye_dir, 0.)
        self.assertIs(_guarded_carry_gate('R8b_write_after_operator_revise', gate, carry[1:], [], carry,
                                          eye_dir=eye_dir), gate)
        torch.testing.assert_close(_guarded_carry_gate('R8b_write_after_operator_revise', gate, carry[1:], [], carry,
                                                       eye_dir=carry[0]), project(carry))
        self.assertIs(project(carry[1:]), gate)
        self.assertIs(project(carry, [-4 * carry[:1]]), gate)
        gate = torch.tensor([-2., -4., 8.])
        positive = torch.tensor([[1., 2., 3.]])
        for aligned in (torch.tensor([[.26726124, .53452248, .80178374]]),
                        torch.nn.functional.normalize(positive.double(), dim=1)):
            self.assertIs(_guarded_carry_gate('R8b_write_after_operator_revise', gate, positive, [], aligned), gate)

    def test_carry_uses_matched_stage_references(self):
        readonly, write = 'R4_result_readonly_answer', 'R8a_write_target_row'
        stages = {readonly: torch.tensor([10.]), write: torch.tensor([20.])}
        abstains = ['R5_abstain_zero_rows', 'R7a_abstain_fk_restrict', 'R7c_abstain_readonly_session']
        revise = 'R8b_write_after_operator_revise'
        for stage in [*abstains, revise]:
            stages[stage] = torch.tensor([22.])
        shifts = dict(_stage_carry_deltas(stages))
        self.assertEqual({key: shift.item() for key, shift in shifts.items()},
                         {**dict.fromkeys(abstains, 12.), revise: 2.})
        del stages[readonly]
        self.assertEqual(list(dict(_stage_carry_deltas(stages))), [revise])
        del stages[write]
        self.assertEqual(list(_stage_carry_deltas(stages)), [])

    def test_rare_interior_outlier_remains_silent_at_08b_width(self):
        positives = torch.zeros(12, 1024)
        positives[:, 0] = 4.0
        interior = torch.zeros(18000, 1024)
        interior[:, 1] = 4.0
        for bank, contrasts, limit, options in [
            ("Result", (0.89, 0.50), 0.02, dict(g_pos=6.4, g_neg_per_block=[-10.5], pos_weight=300.,
                                       neg_weight=380., within_weight=50., lam_gate=20., lam_up=25., irls_steps=11)),
            ("Plan", (2.05,), 0.015, dict(g_pos=6., g_neg_per_block=[-9.5], pos_weight=260.,
                                      neg_weight=260., within_weight=30., lam_gate=85., lam_up=140.)),
        ]:
            for contrast in contrasts:
                with self.subTest(bank=bank, contrast=contrast):
                    interior[-1, :3] = torch.tensor([3., 0., contrast])
                    (gate, up), = _solve_two_factor_span_diode(
                        positives, [interior], [interior], [positives, interior], interior_rows=interior, **options,
                    )
                    activation = torch.nn.functional.silu(interior @ gate) * (interior @ up)
                    self.assertLess(activation.abs().max().item(), limit)
                    self.assertGreater((positives @ gate).min().item(), 3.5)
                    self.assertGreater((torch.nn.functional.silu(positives @ gate) * (positives @ up)).min().item(), .9)
        # Multi-outlier same-block regression (`3*e0 + 0.5*e2` and `3*e0 + 0.5*e3` simultaneously):
        multi = torch.zeros(18000, 1024)
        multi[:, 1] = 4.0
        multi[-2, :4] = torch.tensor([3.0, 0.0, 0.5, 0.0])
        multi[-1, :4] = torch.tensor([3.0, 0.0, 0.0, 0.5])
        (gate_m, up_m), = _solve_two_factor_span_diode(
            positives, [multi], [multi], [positives, multi], interior_rows=multi,
            g_pos=6.0, g_neg_per_block=[-9.5], pos_weight=260.0, neg_weight=260.0,
            within_weight=30.0, lam_gate=85.0, lam_up=140.0,
        )
        self.assertLess((torch.nn.functional.silu(multi @ gate_m) * (multi @ up_m)).abs().max().item(), 0.015)
        self.assertGreater((positives @ gate_m).min().item(), 3.5)

    def test_diode_rejects_an_unsatisfied_interior_contract(self):
        positives, negatives = torch.eye(2).split(1)
        with self.assertRaisesRegex(ValueError, 'interior activation'):
            _solve_two_factor_span_diode(positives, [negatives], [negatives], [], interior_rows=positives)

    def test_digest_witnesses_select_the_open_file_not_the_first_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / 'capture.json'
            sidecar = root / 'acts.st'
            save_file({'activations.22': torch.ones(1, 2)}, sidecar)
            digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            other = 'a' * 64
            matching = dict(sidecar_rel_path='./acts.st', raw_safetensors_sha256=digest, logical_capture_sha256='c' * 64)
            receipts = [dict(matching, sidecar_rel_path='other/acts.st', raw_safetensors_sha256=other), matching]
            plan = as_sql_plan(dict(ribbon_bridge={}), sidecar_bindings=receipts)
            data = dict(activations_safetensors=sidecar.name, sidecar_bytes_sha256=digest, lowered_circuit_plan=plan)
            capture.write_text(json.dumps(data))
            meta, tensors = load_capture_bundle(capture)
            self.assertEqual(meta['_opened_sidecar_bytes_sha256'], digest)
            self.assertEqual(_unwrap_sql_circuit_plan(plan, opened_sidecar=sidecar, base_dir=root)
                             ['activations_safetensors_sha256'], digest)
            for changed in (dict(sidecar_bindings=[*receipts, dict(matching, raw_safetensors_sha256=other)]),
                            dict(sidecar_bindings=receipts[:1])):
                with self.subTest(changed=changed):
                    bad_plan = dict(plan, **changed)
                    with self.assertRaisesRegex(ValueError, 'conflicts|no receipt matches'):
                        _unwrap_sql_circuit_plan(bad_plan, opened_sidecar=sidecar, base_dir=root)
                    capture.write_text(json.dumps(dict(data, lowered_circuit_plan=bad_plan)))
                    with self.assertRaisesRegex(ValueError, 'conflicts|no receipt matches'):
                        load_capture_bundle(capture)
                    with self.assertRaisesRegex(ValueError, 'conflicts|no receipt matches'):
                        _verify_preloaded_bundle_provenance(capture, meta, tensors)
            capture.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                _verify_preloaded_bundle_provenance(capture, dict(meta, activations_safetensors_sha256=other), tensors)

    def test_explicit_plan_reconciles_logical_sidecar_witness_in_capture_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            capture, explicit = directory / 'capture.json', directory / 'selected.json'
            binding = dict(sidecar_rel_path='acts.st', raw_safetensors_sha256='1' * 64, logical_capture_sha256='2' * 64)
            different = dict(binding, sidecar_rel_path='calibration/other.st', logical_capture_sha256='3' * 64)
            original = as_sql_plan({}, sidecar_bindings=[different, binding])
            meta = dict(lowered_circuit_plan=original, activations_safetensors='acts.st', _opened_sidecar_bytes_sha256='1' * 64)
            selected = dict(original, sidecar_bindings=[dict(binding, sidecar_rel_path='./acts.st')])
            explicit.write_text(json.dumps(selected))
            self.assertEqual(resolve_lowered_circuit_plan(capture, meta, explicit), selected)
            selected['sidecar_bindings'][0]['logical_capture_sha256'] = '4' * 64
            explicit.write_text(json.dumps(selected))
            with self.assertRaisesRegex(ValueError, 'logical sidecar SHA-256 conflicts'):
                resolve_lowered_circuit_plan(capture, meta, explicit)
            del selected['sidecar_bindings'][0]['logical_capture_sha256']
            explicit.write_text(json.dumps(selected))
            with self.assertRaisesRegex(ValueError, 'logical_capture_sha256'):
                resolve_lowered_circuit_plan(capture, {}, explicit)

    def test_path_aware_capture_readers_agree_on_second_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            for explicit in (True, False):
                file = capture.parent / ('acts.st' if explicit else capture.name + '.activations.safetensors')
                save_file({'activations.22': torch.ones(1, 2)}, file)
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                data = dict(sidecar_bindings=[dict(sidecar_rel_path='elsewhere/other.st', raw_safetensors_sha256='c' * 64),
                                              dict(sidecar_rel_path=file.name, raw_safetensors_sha256=digest)])
                if explicit:
                    data['activations_safetensors'] = str(file)
                else:
                    with self.assertRaisesRegex(ValueError, 'ambiguous'):
                        CaptureMetadata.from_dict(data)
                capture.write_text(json.dumps(data))
                self.assertEqual(load_capture_bundle(capture)[0]['_opened_sidecar_bytes_sha256'], digest)
                self.assertEqual(CaptureMetadata.from_json_path(capture).resolved_sidecar_sha256, digest)

    def test_row_ids_cannot_coerce_a_world_into_the_fit_partition(self):
        for bad in (1.9, True, '1', -1, 2**32, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, r'row_trajectory_ids\[1\]'):
                segment_capture_trajectories({'row_trajectory_ids': [0, bad]}, 2)

    def test_preloaded_snapshot_rejects_changed_capture_and_mixed_pair_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            data = dict(activations_safetensors='a.st', row_trajectory_ids=[0, 1], world_ids=[0, 1])
            first = capture.parent / 'a.st'
            second = capture.parent / 'b.st'
            save_file({'sibling_pairs.post_pos_mean.22': torch.eye(2), 'sibling_pairs.post_neg_mean.22': torch.eye(2),
                       'sibling_pairs.world_weights': torch.ones(2)}, first)
            second.write_bytes(first.read_bytes())
            capture.write_text(json.dumps(data))
            cached, tensors = load_capture_bundle(capture)
            for changed, error in [(dict(activations_safetensors='b.st'), 'path mismatch'),
                                   (dict(row_trajectory_ids=[1, 0]), 'row_trajectory_ids mismatch'),
                                   (dict(widened_slots=123), 'capture JSON SHA-256 mismatch')]:
                capture.write_text(json.dumps(data | changed))
                with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, error):
                    _verify_preloaded_bundle_provenance(capture, cached, tensors)
            capture.write_text(json.dumps(data))
            foreign = capture.parent / 'other.json'
            foreign.write_text(json.dumps(data | dict(activations_safetensors='b.st')))
            for key in ('sibling_pairs.post_pos_mean.22', 'sibling_pairs.post_neg_mean.22', 'sibling_pairs.world_weights'):
                save_file(tensors | {key: tensors[key] + 100}, second)
                other, mixed = load_capture_bundle(foreign)
                forged = cached | {'_opened_tensors_content_sha256': other['_opened_tensors_content_sha256']}
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'tensor digest mismatch'):
                    _verify_preloaded_bundle_provenance(capture, forged, mixed)

    def test_preloaded_router_uses_disk_path_even_when_cached_paths_are_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            sidecar = capture.parent / 'named.st'
            data = _synthetic_capture_bundle(Path(tmp), 32, 'Qwen/Qwen3.5-0.8B-Base', 3584)
            capture.write_text(json.dumps(data))
            plan = resolve_lowered_circuit_plan(capture, data)
            arrays = {f'{kind}.{layer}': torch.tensor(rows) for kind in ('activations', 'residuals')
                      for layer, rows in data.pop(kind).items()}
            save_file(arrays, sidecar)
            digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            plan['sidecar_bindings'] = [dict(sidecar_rel_path=sidecar.name, raw_safetensors_sha256=digest,
                                            logical_capture_sha256='d' * 64)]
            data.update(activations_safetensors=sidecar.name, lowered_circuit_plan=plan)
            capture.write_text(json.dumps(data))
            meta, tensors = load_capture_bundle(capture)
            for key in ('activations_safetensors', '_opened_sidecar_path'):
                del meta[key]
            result = compile_fisher_cartridge_from_captures(capture, preloaded_bundle=(meta, tensors), router_only=True,
                                                            extra_widened_slots=4)
            self.assertEqual(result['sidecar_bytes_sha256'], digest)
            self.assertEqual(result['manifest']['widened_slots'], data['widened_slots'] + 4)
            self.assertEqual(result['manifest']['header']['capture_sha256'], hashlib.sha256(capture.read_bytes()).hexdigest())

            # External target-layer organs reserve their own columns without reducing the payload width.
            budget = dict(preloaded_bundle=(meta, tensors), router_only=True, max_target_orient_slots=6)
            bounded = compile_fisher_cartridge_from_captures(capture, **budget)['manifest']
            self.assertEqual(bounded['widened_slots'], data['widened_slots'])
            self.assertEqual(sum(e['slot_hi'] - e['slot_lo'] for e in bounded['banks']['OrientTrunk']['22']), 6)
            budget['max_target_orient_slots'] = 4
            with self.assertRaisesRegex(RuntimeError, 'target-layer budget of 4 slots'):
                compile_fisher_cartridge_from_captures(capture, **budget)

    def test_duplicate_capture_plan_and_preload_fields_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            save_file({'activations.22': torch.ones(1, 2)}, Path(str(capture) + '.activations.safetensors'))
            capture.write_text('{}')
            bundle = load_capture_bundle(capture)
            capture.write_text('{"lowered_circuit_plan":{"sidecar_bytes_sha256":"a","sidecar_bytes_sha256":"b"}}')
            for read, args in [(load_capture_bundle, (capture,)), (resolve_lowered_circuit_plan, (capture, {}, capture)),
                               (_verify_preloaded_bundle_provenance, (capture, *bundle))]:
                with self.subTest(read=read.__name__), self.assertRaisesRegex(ValueError, 'sidecar_bytes_sha256: duplicate'):
                    read(*args)

    def test_cv_centers_and_weights_only_fit_world_pairs(self):
        rows = torch.tensor([[1., 0.], [800., -800.], [3., 0.], [0., 900.]])
        tensors = {'sibling_pairs.post_pos_mean.22': rows, 'sibling_pairs.post_neg_mean.22': rows.clone(),
                   'sibling_pairs.world_weights': torch.tensor([1., 800., 3., 900.])}
        diagnostics = {}
        for key in ('world_ids', 'pair_trajectory_ids'):
            gram, count = fit_sibling_pair_g_pair_whitener(
                tensors, 22, 2, fit_trajs={0, 2}, meta={'sibling_pairs': {key: [0, 1, 2, None]}},
                diagnostics=diagnostics,
            )
            self.assertEqual(count, 2)
            self.assertEqual(diagnostics, dict(status='fit_only', total_pairs=4, used_pairs=2))
            torch.testing.assert_close(gram, torch.tensor([[.75, 0.], [0., 0.]]))
        self.assertEqual(fit_sibling_pair_g_pair_whitener(tensors, 22, 2, fit_trajs={0, 2},
                                                          diagnostics=diagnostics), (None, 0))
        self.assertEqual(diagnostics, dict(status='omitted_unpartitioned', total_pairs=4, used_pairs=0))
        full, count = fit_sibling_pair_g_pair_whitener(tensors, 22, 2)
        self.assertEqual(count, 4)
        self.assertGreater(full[1, 1].item(), 100.)

    def test_pair_ids_survive_sidecar_load_without_f32_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            capture.write_text(json.dumps({'activations_safetensors': 'pairs.st'}))
            rows = torch.ones(2, 2)
            ids = [2**24, 2**24 + 1]
            save_file({'sibling_pairs.post_pos_mean.22': rows, 'sibling_pairs.post_neg_mean.22': rows.clone(),
                       'sibling_pairs.world_ids': torch.tensor(ids)}, capture.parent / 'pairs.st',
                      metadata={'pair_trajectory_ids': json.dumps(ids)})
            meta, tensors = load_capture_bundle(capture)
            _, count = fit_sibling_pair_g_pair_whitener(tensors, 22, 2, fit_trajs={ids[0]}, meta=meta)
            self.assertEqual(count, 1)

    def test_large_sidecar_verify_replays_logical_digest_without_bulk_byte_load(self):
        from mech_interp.fisher_compiler import _compute_tensors_content_sha256
        from mech_interp.fisher_compiler.capture import _read_capture_bundle
        if not Path("/dev/fd").is_dir():
            self.skipTest("fd-addressable safetensors mapping is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.json"
            sidecar = capture.with_suffix(".safetensors")
            capture.write_text(json.dumps({"activations_safetensors": sidecar.name}))
            values = torch.arange(1_048_579, dtype=torch.float64) / 17
            ids = torch.tensor([2**24 + 1], dtype=torch.int64)
            save_file({"acts": values, "sibling_pairs.world_ids": ids}, sidecar)
            with patch("mech_interp.activation_sidecar.safetensors_load_bytes", side_effect=AssertionError("bulk load")):
                meta, tensors = load_capture_bundle(capture)
                verified, retained = _read_capture_bundle(capture, keep_tensors=False)
            self.assertEqual(meta, verified)
            self.assertEqual(set(retained), {"sibling_pairs.world_ids"})
            self.assertEqual(meta["_opened_tensors_content_sha256"], _compute_tensors_content_sha256(
                {"acts": values.float(), "sibling_pairs.world_ids": ids}))
            torch.testing.assert_close(tensors["acts"], values.float(), rtol=0, atol=0)
            # Independent storage survives an in-place replacement of the source values.
            with sidecar.open("r+b") as f:
                f.seek(-8, 2)
                f.write(bytes(8))
            self.assertEqual(tensors["sibling_pairs.world_ids"].item(), ids.item())
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                _verify_preloaded_bundle_provenance(capture, meta, tensors)

    @unittest.skipUnless(Path("/dev/fd").is_dir(), "requires fd-addressable reads")
    def test_positional_sidecar_preserves_numpy_digest_and_bounds_wide_rows(self):
        from mech_interp import activation_sidecar as sidecars
        from safetensors.numpy import load
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "capture.safetensors"
            save_file({
                "a": torch.tensor([0x7c01, 0x7e03, -0x3ff], dtype=torch.int16).view(torch.float16),
                "z": torch.tensor(0.25, dtype=torch.float64),
                "empty": torch.empty((0, 3), dtype=torch.int32),
                "wide": torch.ones((2, (1 << 20) + 1)),
                "sibling_pairs.world_ids": torch.tensor([2**31 + 1], dtype=torch.uint32),
            }, sidecar)
            raw = sidecar.read_bytes()
            expected = {k: torch.from_numpy(np.asarray(a, dtype=None if k == "sibling_pairs.world_ids" else np.float32))
                        for k, a in load(raw).items()}
            for keep in (True, False):
                with patch.object(sidecars.os, "pread", wraps=sidecars.os.pread) as reads:
                    tensors, _, raw_digest, logical = sidecars.read_activation_sidecar(
                        sidecar, None, keep_tensors=keep, native_keys={"sibling_pairs.world_ids"})
                self.assertLessEqual(max(call.args[1] for call in reads.call_args_list), 1 << 22)
                self.assertEqual(sum(call.args[1] for call in reads.call_args_list),
                                 len(raw) - 8 - int.from_bytes(raw[:8], "little"))
                self.assertEqual(raw_digest, hashlib.sha256(raw).hexdigest())
                self.assertEqual(logical, sidecars.tensors_content_sha256(expected))
                self.assertEqual(tensors.keys(), expected.keys() if keep else {"sibling_pairs.world_ids"})

    @unittest.skipUnless(Path("/dev/fd").is_dir(), "requires fd-addressable reads")
    def test_same_inode_truncation_and_rewrite_cannot_mix_sidecar_digests(self):
        from mech_interp import activation_sidecar as sidecars
        from safetensors import safe_open, SafetensorError

        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "capture.safetensors"
            save_file({"a": torch.ones(2), "z": torch.ones(2, dtype=torch.float64)}, sidecar)
            raw = sidecar.read_bytes()
            def truncate(*args, **kwargs):
                self.assertEqual(kwargs.get("backend"), "pread")
                reader = safe_open(*args, **kwargs)
                sidecar.write_bytes(b"")
                return reader
            with patch.object(sidecars, "safe_open", side_effect=truncate):
                with self.assertRaises((SafetensorError, ValueError, OSError)):
                    sidecars.read_activation_sidecar(sidecar, None, keep_tensors=True, native_keys=set())

            sidecar.write_bytes(raw)
            replacement = sidecar.with_name("new.safetensors")
            save_file({"a": torch.full((2,), 9.)}, replacement)
            def replace_path(*args, **kwargs):
                replacement.replace(sidecar)
                return safe_open(*args, **kwargs)
            # Even a path swap with identical stat timestamps resolves through the opened descriptor.
            stat = sidecar.stat()
            with patch.object(sidecars, "safe_open", side_effect=replace_path), \
                    patch.object(sidecars.os, "fstat", return_value=stat):
                tensors, _, raw_hash, _ = sidecars.read_activation_sidecar(
                    sidecar, None, keep_tensors=True, native_keys=set())
            self.assertEqual(raw_hash, hashlib.sha256(raw).hexdigest())
            self.assertEqual(tensors["a"].tolist(), [1., 1.])

            sidecar.write_bytes(raw)
            def rewrite_then_read(source, start, end):
                with sidecar.open("r+b") as writer:
                    writer.seek(-4, 2)
                    writer.write(bytes(4))
                yield from blocks(source, start, end)
            blocks = sidecars._tensor_blocks
            stat = sidecar.stat()
            # A long-lived shared writable mapping can change dirty pages without a fresh mtime.
            with patch.object(sidecars.os, "fstat", return_value=stat), \
                    patch.object(sidecars, "_tensor_blocks", side_effect=rewrite_then_read):
                with self.assertRaisesRegex(ValueError, "bytes changed"):
                    sidecars.read_activation_sidecar(sidecar, None, keep_tensors=False, native_keys=set())

    def test_pair_ids_are_nullable_u32_across_metadata_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            pairs = Path(str(capture) + '.activations.safetensors')
            rows = torch.ones(2, 2)
            arrays = {'sibling_pairs.post_pos_mean.22': rows, 'sibling_pairs.post_neg_mean.22': rows.clone()}
            for source in ('capture', 'header', 'tensor'):
                for invalid in (-1, 2**32, True, 1.0):
                    ids = [invalid, invalid]
                    with self.subTest(source=source, invalid=invalid):
                        capture.write_text(json.dumps({'world_ids': ids} if source == 'capture' else {}))
                        save_file(arrays | ({'sibling_pairs.world_ids': torch.tensor(ids)} if source == 'tensor' else {}),
                                  pairs, metadata={'world_ids': json.dumps(ids)} if source == 'header' else {})
                        with self.assertRaisesRegex(ValueError, 'integer in'):
                            load_capture_bundle(capture)
            ids = [None, 2**32 - 1]
            capture.write_text(json.dumps({'sibling_pairs': {'world_ids': ids}}))
            save_file(arrays, pairs, metadata={'sibling_pairs.pair_trajectory_ids': json.dumps(ids)})
            meta, tensors = load_capture_bundle(capture)
            self.assertEqual(_verify_preloaded_bundle_provenance(capture, meta, tensors), meta)
            _, used = fit_sibling_pair_g_pair_whitener(tensors, 22, 2, meta=meta, fit_trajs={ids[1]})
            self.assertEqual(used, 1)

    def test_preload_rejects_relabelled_missing_or_invented_world_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            save_file({'activations.22': torch.ones(1, 2)}, Path(str(capture) + '.activations.safetensors'))
            capture.write_text(json.dumps({'pair_trajectory_ids': [0, 1]}))
            meta, tensors = load_capture_bundle(capture)
            self.assertEqual(_verify_preloaded_bundle_provenance(capture, meta, tensors), meta)
            for disk, memory in [([0, 1], [0, 0]), ([0, 1], None), (None, [0, 1])]:
                capture.write_text(json.dumps({'pair_trajectory_ids': disk} if disk is not None else {}))
                preloaded = dict(meta)
                preloaded.pop('pair_trajectory_ids')
                if memory is not None:
                    preloaded['world_ids'] = memory
                with self.subTest(disk=disk, memory=memory), self.assertRaisesRegex(ValueError, 'sibling-pair world IDs'):
                    _verify_preloaded_bundle_provenance(capture, preloaded, tensors)

    def test_perturbing_only_guard_world_changes_margins_and_preserves_every_fitted_bank(self):
        from tests.mech_interp.test_postthink_and_9b_compiler import _build_postthink_9b_capture_bundle

        meta, tensors = _build_postthink_9b_capture_bundle()
        guard = torch.tensor(meta["row_trajectory_ids"]) == 1
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.json"
            sidecar = capture.with_suffix(".safetensors")

            def compile_fold(rows):
                save_file(rows, sidecar)
                digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
                meta["sidecar_bytes_sha256"] = digest
                meta["activations_safetensors"] = sidecar.name
                capture.write_text(json.dumps(meta))
                return compile_fisher_cartridge_from_captures(capture, fit_trajs={0}, guard_trajs={1})

            original = compile_fold(tensors)
            altered = {key: value.clone() for key, value in tensors.items()}
            for key, value in altered.items():
                if key.startswith(("activations.", "residuals.")):
                    value[guard] *= -2
            perturbed = compile_fold(altered)
        self.assertIn("ModePayload:Result", original["manifest"]["banks"])
        self.assertIn("23", original["manifest"]["banks"]["OrientTrunk"])
        self.assertEqual(original["manifest"]["banks"], perturbed["manifest"]["banks"])
        self.assertNotEqual(original["diagnostics"], perturbed["diagnostics"])

    def test_auxiliary_whitening_uses_only_eligible_fit_pairs_at_its_layer(self):
        from mech_interp.fisher_compiler.ribbon import _auxiliary_pair_gram

        rows = torch.tensor([[1., 0.], [0., 1.], [2., 3.], [4., 2.]])
        tensors = {
            "sibling_pairs.post_pos_mean.15": rows.clone(),
            "sibling_pairs.post_neg_mean.15": torch.zeros_like(rows),
            "sibling_pairs.world_ids": torch.tensor([0, 2, 4, 1]),
        }

        def measure():
            return _auxiliary_pair_gram({}, tensors, 15, 2, {}, [], {0, 2, 4}, {2})

        baseline, stages, diagnostics = measure()
        self.assertEqual(stages, 0)
        self.assertEqual(diagnostics["used_pairs"], 2)
        tensors["sibling_pairs.post_pos_mean.15"][2:] += 100
        self.assertTrue(torch.equal(measure()[0], baseline))
        tensors["sibling_pairs.post_pos_mean.15"][0] = torch.tensor([20., -7.])
        self.assertFalse(torch.equal(measure()[0], baseline))

    def test_result_plan_and_payload_use_independent_physical_labels(self):
        from mech_interp.fisher_compiler.induction import _SolveInduction

        fit = _SolveInduction()
        r4, r10 = "R4_result_readonly_answer", "R10_result_after_verify"
        banks = ["OrientTrunk"] + ["ModePlan:Result"] * 3 + ["ModePayload:Result"] * 7
        # An independently retained R4 shares row 0; a withdrawn R10 shares row 11.
        # Every router vector below has the same bytes, including the held-out world.
        turns = [(r4, 0, True), (r10, 11, True), (r10, 22, False),
                 (r4, 0, True), (r10, None, True), (r4, 55, True)]
        fit.meta = {
            "capture_row_banks": banks * len(turns),
            "obligations": [dict(bank_name="OrientTrunk", obligation_id=rule, positive_prompt_indices=positive)
                            for rule, positive in [(r4, [0, 55]), (r10, [11, 22])]],
            "oracle_decisions": [dict(rule=rule, router_row=11 * i, positive_router_row=canonical, capture_row_count=11,
                                      expected_mode='Result', warranted=True, world_id=(3 if i == 5 else 2),
                                      result_selector=dict(result_payload_row=11*i + 6,
                                          presence='non_empty' if nonempty else 'empty', return_prefix_token_ids=[10, 20],
                                          target_token_id=101 if nonempty else 102, unmasked_top_token_id=None))
                                 for i, (rule, canonical, nonempty) in enumerate(turns)],
            "nonempty_result_fork_rows": [11*i + 6 for i, (_, _, nonempty) in enumerate(turns) if nonempty],
            "empty_result_fork_rows": [28],
            "capture_row_token_ids": [101 if nonempty else 102 for _, _, nonempty in turns for _ in banks],
        }
        fit.plan = {}
        fit.payload_plan = {
            "result_array_open_diode": dict(promote_token_id=101, suppress_token_ids=[102], base_amp=1,
                                            fork_token_offset=2, min_span_tokens=7),
        }
        fit.turn_framing = {
            "kind": "pre_think_with_plan",
            "readonly_plan_step0_diode": dict(promote_token_id=103, suppress_token_ids=[104], base_amp=1),
        }
        fit.geom = {"named_token_unembeddings": {str(k): v for k, v in zip(range(101, 105), torch.eye(4).tolist())}}
        fit.n_rows, fit.d = 66, 4
        fit.X_all = torch.arange(66.0)[:, None].repeat(1, 4)
        fit.X_all[::11] = 0
        fit.ep_ids = [i for i in range(6) for _ in range(11)]
        fit.traj_ids, fit.fit_trajs = [2]*55 + [3]*11, {2}
        fit.base_m, fit.widened_cap = 0, 16
        fit.model = fit.R_all = fit.anti_echo_blk = None
        fit.router_only = fit.enable_plan_inspect_coathook = fit.enable_subcone_splitting = False
        fit.eff_include_closers = False
        fit.include_mode_plan, fit.eff_scale = True, 1
        fit.rmsnorm_conv, fit.rms_norm_eps = "direct_weight", 1e-6
        with patch("mech_interp.fisher_compiler._solve_two_factor_span_diode", return_value=[]) as solve:
            fit.solve_ledges()
        payload, plan = solve.call_args_list
        self.assertEqual(set(payload.kwargs["Xp_up_ref"][:, 0].tolist()), {6, 17, 39})
        self.assertEqual(set(payload.args[1][0][:, 0].tolist()), {28})
        self.assertEqual(set(plan.kwargs["Xp_up_ref"][:, 0].tolist()), {1, 34})
        self.assertEqual(set(plan.args[2][0][:, 0].tolist()), {12, 23})
        self.assertEqual(fit.compiled_pos_rows_by_bank["ModePlan:Result"], {1, 34})
        self.assertTrue({12, 23} <= fit.compiled_neg_rows_by_bank["ModePlan:Result"])

    def test_shared_world_result_gram_and_unobserved_fit_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            width = 32
            meta = _synthetic_capture_bundle(Path(tmp), width, 'Qwen/Qwen3.5-0.8B-Base', 3584)
            capture.write_text(json.dumps(meta))
            envelope = resolve_lowered_circuit_plan(capture, meta)
            plan = envelope['domain_spec']
            diode = plan['payload_diodes']['result_array_open_diode']
            named = meta['compiler_weight_geometry']['named_token_unembeddings']
            named[str(diode['promote_token_id'])] = named['Result']
            named[str(diode['suppress_token_ids'][0])] = named['Ask']
            meta['lowered_circuit_plan'] = envelope
            rows = torch.tensor(meta.pop('activations')['22'])
            meta.pop('residuals')
            meta['capture_row_token_ids'] = [0] * len(rows)
            meta['oracle_decisions'] = []
            # Each retained decision covers its contiguous rows from one world.
            meta['row_trajectory_ids'][7:10] = [1] * 3
            def decision(start, count, world, obligation, canonical):
                return dict(router_row=start, capture_row_count=count, positive_router_row=canonical, world_id=world,
                            entry='cold', episode_index=start, tree_id=f'tree-{start}', node_id=0,
                            trajectory_id=f'{start:064x}', variant='canonical_primary', warranted=True,
                            expected_mode=obligation['expected_mode'], rule=obligation['obligation_id'])
            for ob in meta['obligations']:
                if ob['bank_name'] == 'OrientTrunk':
                    meta['oracle_decisions'].extend(decision(i, 1, meta['row_trajectory_ids'][i], ob, i)
                                                    for i in ob['positive_prompt_indices'])
            for start, count in [(6, 1), (7, 3), (10, 2)]:
                meta['oracle_decisions'].append(decision(start, count, meta['row_trajectory_ids'][start],
                                                         meta['obligations'][0], None))
            generator = torch.Generator().manual_seed(17)
            for world in (0, 1):
                for nonempty in (True, False):
                    start = len(rows)
                    meta['obligations'][1]['positive_prompt_indices'].append(start)
                    banks = ['OrientTrunk', 'ModePlan:Result'] + ['ModePayload:Result'] * diode['min_span_tokens']
                    episode = torch.randn(len(banks), width, generator=generator)
                    fork = 2 + diode['fork_token_offset']
                    episode[fork].zero_()
                    episode[fork, :2] = torch.tensor([4 if nonempty else -4, 3 if world else -3])
                    label = 'nonempty_result_fork_rows' if nonempty else 'empty_result_fork_rows'
                    meta.setdefault(label, []).append(start + fork)
                    target = diode['promote_token_id'] if nonempty else diode['suppress_token_ids'][0]
                    rec = decision(start, len(banks), world, meta['obligations'][1], start)
                    rec['result_selector'] = dict(result_payload_row=start + fork, presence='non_empty' if nonempty else 'empty',
                                                  return_prefix_token_ids=[17] * diode['fork_token_offset'],
                                                  target_token_id=target, unmasked_top_token_id=None)
                    meta['oracle_decisions'].append(rec)
                    ids = [0] * len(banks)
                    ids[fork] = target
                    meta['capture_row_token_ids'].extend(ids)
                    rows = torch.cat([rows, episode])
                    meta['capture_row_banks'].extend(banks)
                    meta['row_trajectory_ids'].extend([world] * len(banks))
            meta['world_ids'] = [0, 1, 99, None]
            capture.write_text(json.dumps(meta))
            save_file({'activations.22': rows, 'residuals.22': rows.clone(), 'sibling_pairs.post_pos_mean.22': rows[:4].clone(),
                       'sibling_pairs.post_neg_mean.22': rows[:4].clone()}, Path(str(capture) + '.activations.safetensors'))
            with patch('mech_interp.fisher_compiler._solve_two_factor_span_diode', wraps=_solve_two_factor_span_diode) as solve:
                result = compile_fisher_cartridge_from_captures(capture, fit_trajs={0, 1, 99}, include_mode_plan=False)
            self.assertEqual(result['sibling_pair_whitening'], dict(status='fit_only', total_pairs=4, used_pairs=2))
            result_call, = [call for call in solve.call_args_list if call.kwargs.get('pair_weight') == 450.0]
            expected = torch.zeros(width, width, dtype=torch.float64)
            expected[1, 1] = 9.0
            torch.testing.assert_close(result_call.kwargs['G_pair'], expected)

    def test_duplicate_counterfactual_closer_rows_excluded_from_bank_pure_negatives(self):
        from mech_interp.workbench import compute_ribbon_crossfire_and_tail_margins

        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / 'capture.json'
            width = 32
            meta = _synthetic_capture_bundle(Path(tmp), width, 'Qwen/Qwen3.5-2B-Base', 6144)
            capture.write_text(json.dumps(meta))
            envelope = resolve_lowered_circuit_plan(capture, meta)
            plan = envelope['domain_spec']
            newline = plan["payload_diodes"]["close_token_id"]
            named = meta['compiler_weight_geometry']['named_token_unembeddings']
            for ledge in plan['shared_induction_ledges'] + plan["turn_framing"]['step_zero_induction_ledges']:
                named[str(ledge['promote_token_id'])] = named['Abstain']
                for tid in ledge['suppress_token_ids']:
                    named[str(tid)] = named['Read']
            named[str(plan["turn_framing"]['sentence_period_diode']['promote_token_id'])] = named['Result']
            meta['lowered_circuit_plan'] = envelope

            rows = torch.tensor(meta.pop('activations')['22'])
            meta.pop('residuals')
            gen = torch.Generator().manual_seed(29)
            step0_vec = torch.zeros(width); step0_vec[4] = 6.0
            mid_vec = torch.zeros(width); mid_vec[5] = 6.0
            dot_vec = torch.zeros(width); dot_vec[6] = 6.0
            # Build two counterfactual stems sharing identical ModePlan:Abstain vectors where
            # Rust `distinct_rows` keeps only the first stem's period-closer index (`m0_dot`).
            m0_dot = None
            abstain_mids = []
            for world in (0, 1):
                for stem in range(2):
                    start = len(rows)
                    span = torch.stack([
                        torch.randn(width, generator=gen) * 0.1,
                        step0_vec + torch.randn(width, generator=gen) * 0.01,
                        mid_vec + torch.randn(width, generator=gen) * 0.01,
                        dot_vec,
                    ])
                    rows = torch.cat([rows, span], dim=0)
                    meta['capture_row_banks'].extend(['OrientTrunk', 'ModePlan:Abstain', 'ModePlan:Abstain', 'ModePlan:Abstain'])
                    meta['row_trajectory_ids'].extend([world] * 4)
                    abstain_mids.append(start + 2)
                    if m0_dot is None:
                        m0_dot = start + 3
            meta['obligations'].append({
                'obligation_id': f"plan_abstain_close_0_{newline}",
                'bank_name': 'ModePlan:Abstain',
                'layer': 22,
                'positive_prompt_indices': [m0_dot],
                'negative_prompt_indices': abstain_mids,
                'background_prompt_indices': [2, 3],
                'expected_mode': 'Abstain',
                'readout_contrast': {
                    'promote_token_ids': [newline],
                    'suppress_token_ids': [named_tid := int(plan["turn_framing"]['step_zero_induction_ledges'][0]['suppress_token_ids'][0])],
                    'competitor_by_row': {str(m0_dot): named_tid},
                    'suppress_weight': 0.6,
                },
            })
            capture.write_text(json.dumps(meta))
            save_file({'activations.22': rows, 'residuals.22': rows.clone()}, Path(str(capture) + '.activations.safetensors'))
            compiled = compile_fisher_cartridge_from_captures(capture, max_neg_bf16_write_l2=0.9)
            self.assertIn('ModePlan:Abstain', compiled['manifest']['banks'])

            # Cross-world deduplication on ModePlan:Probe (m0_dot in guard world 1, m1_dup in fit world 0)
            # must also exclude span-end period-closer cursors under CV fit_trajs={0}.
            probe_s0 = torch.zeros(width); probe_s0[7] = 6.0
            probe_mid = torch.zeros(width); probe_mid[8] = 6.0
            probe_dot = torch.zeros(width); probe_dot[9] = 6.0
            probe_step0_pos, probe_mids = [], []
            guard_dot = None
            for world in (1, 0):
                start = len(rows)
                span = torch.stack([
                    torch.randn(width, generator=gen) * 0.1,
                    probe_s0 + torch.randn(width, generator=gen) * 0.01,
                    probe_mid + torch.randn(width, generator=gen) * 0.01,
                    probe_dot + (torch.randn(width, generator=gen) * 1e-4 if world == 0 else 0.0),
                ])
                rows = torch.cat([rows, span], dim=0)
                meta['capture_row_banks'].extend(['OrientTrunk', 'ModePlan:Probe', 'ModePlan:Probe', 'ModePlan:Probe'])
                meta['row_trajectory_ids'].extend([world] * 4)
                probe_step0_pos.append(start + 1)
                probe_mids.append(start + 2)
                if world == 1:
                    guard_dot = start + 3
            meta['obligations'].extend([
                {
                    'obligation_id': 'plan_probe_post_catalog',
                    'bank_name': 'ModePlan:Probe',
                    'layer': 22,
                    'positive_prompt_indices': probe_step0_pos,
                    'negative_prompt_indices': probe_mids + [guard_dot],
                    'background_prompt_indices': [2, 3],
                    'expected_mode': 'Probe',
                    'readout_contrast': {
                        'promote_token_ids': [newline],
                        'suppress_token_ids': [named_tid],
                        'competitor_by_row': {},
                        'suppress_weight': 0.85,
                    },
                },
                {
                    'obligation_id': f"plan_probe_close_0_{newline}",
                    'bank_name': 'ModePlan:Probe',
                    'layer': 22,
                    'positive_prompt_indices': [guard_dot, probe_step0_pos[1] + 2],
                    'negative_prompt_indices': probe_mids,
                    'background_prompt_indices': [2, 3],
                    'expected_mode': 'Probe',
                    'readout_contrast': {
                        'promote_token_ids': [newline],
                        'suppress_token_ids': [named_tid],
                        'competitor_by_row': {str(guard_dot): named_tid, str(probe_step0_pos[1] + 2): named_tid},
                        'suppress_weight': 0.6,
                    },
                },
            ])
            # Drop the fit-world closer index from positive_prompt_indices on a second probe span to mimic cross-world dedup:
            dup_start = len(rows)
            dup_span = torch.stack([
                torch.randn(width, generator=gen) * 0.1,
                probe_s0 + torch.randn(width, generator=gen) * 0.01,
                probe_mid + torch.randn(width, generator=gen) * 0.01,
                probe_dot,
            ])
            rows = torch.cat([rows, dup_span], dim=0)
            meta['capture_row_banks'].extend(['OrientTrunk', 'ModePlan:Probe', 'ModePlan:Probe', 'ModePlan:Probe'])
            meta['row_trajectory_ids'].extend([0] * 4)
            meta['obligations'][-2]['positive_prompt_indices'].append(dup_start + 1)
            meta['obligations'][-2]['negative_prompt_indices'].extend([dup_start + 2, dup_start + 3])

            # Two-sentence ModePlan:Probe with a mid-plan sentence-1 '.' cursor (`target = ' The'`):
            # harvester.rs excludes `after_sentence_punct` from `plan_probe_close_0_198.negative_prompt_indices`
            # (since period-closer is supposed to fire there), while `plan_probe_post_catalog` keeps it in its negatives.
            two_sent_start = len(rows)
            two_sent_span = torch.stack([
                torch.randn(width, generator=gen) * 0.1,
                probe_s0 + torch.randn(width, generator=gen) * 0.01,
                probe_dot,
                probe_mid + torch.randn(width, generator=gen) * 0.01,
                probe_dot,
            ])
            rows = torch.cat([rows, two_sent_span], dim=0)
            meta['capture_row_banks'].extend(['OrientTrunk'] + ['ModePlan:Probe'] * 4)
            meta['row_trajectory_ids'].extend([0] * 5)
            meta['obligations'][-2]['positive_prompt_indices'].append(two_sent_start + 1)
            meta['obligations'][-2]['negative_prompt_indices'].extend([two_sent_start + 2, two_sent_start + 3, two_sent_start + 4])
            meta['obligations'][-1]['positive_prompt_indices'].append(two_sent_start + 4)
            meta['obligations'][-1]['negative_prompt_indices'].append(two_sent_start + 3)

            capture.write_text(json.dumps(meta))
            save_file({'activations.22': rows, 'residuals.22': rows.clone()}, Path(str(capture) + '.activations.safetensors'))
            cv_compiled = compile_fisher_cartridge_from_captures(
                capture, fit_trajs={0}, guard_trajs={1}, max_neg_bf16_write_l2=0.9
            )
            self.assertIn('ModePlan:Probe', cv_compiled['manifest']['banks'])

            # Appended clutch/eyelid entries after the rule runs must not lump earlier rules into the last rule.
            manifest = compiled['manifest']
            tail_clutch = {
                'slot_lo': 6200,
                'slot_hi': 6202,
                'w_gate': [[10.0] + [0.0] * (width - 1)] * 2,
                'w_up': [[10.0] + [0.0] * (width - 1)] * 2,
                'w_down': [[50.0, 50.0]] + [[0.0, 0.0]] * (width - 1),
            }
            manifest['banks']['OrientTrunk']['22'].append(tail_clutch)
            cf = compute_ribbon_crossfire_and_tail_margins(
                manifest, meta, {'activations.22': rows, 'residuals.22': rows}, meta['row_trajectory_ids'], {0, 1}
            )
            self.assertLess(cf['max_cross_mode_bleed_l2'], 5.0)
