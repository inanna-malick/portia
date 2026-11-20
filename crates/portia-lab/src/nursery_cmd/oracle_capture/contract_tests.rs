//! Unit contract tests for procedural [`super::oracle_capture`] structural payload boundaries
//! (`ModePayload(Mode::Write)` `Opener` contrast), terminal prose, operator `Veto` / `Revise(note)`,
//! counterfactual `"purpose": "candidate"` symmetry, and ChatML role alternation.

use portia_core::EpistemicRuleTag;
use super::{
    execute_verified_driver_step, is_compiled_structural_payload_boundary,
    validate_alternating_chatml_roles, validate_terminal_prose, OracleCaptureHarvestConfig,
    OracleCaptureHarvestStatus, DEFAULT_ORACLE_CAPTURE_SEED,
};
use portia_core::{Mode, SessionInterruptReply};
use portia_nursery::procedural_sql::{
    replay_lineage_on_live_driver, BranchTaskKind,
};
use portia_runtime::CaptureBoundary;

fn calibration_fixture(seed: u64) -> portia_nursery::ScenarioBranchTree {
    use portia_nursery::procedural_sql::{stratified_world_spec, tree, ProceduralSqlWorld, WorldPartition};
    let spec = stratified_world_spec(WorldPartition::CalibrationTrain, 0, seed);
    tree::build_calibration_fanout_on_world(ProceduralSqlWorld::new(spec), 0, seed, "cal_tree", None)
}

#[test]
fn oracle_rule_enum_wire_serde_is_bijective_over_all_20_rules() {
    assert_eq!(EpistemicRuleTag::ALL.len(), 20);
    assert_eq!(OracleCaptureHarvestConfig::default().jobs, 1);
    assert_eq!(
        OracleCaptureHarvestConfig::default().seed,
        DEFAULT_ORACLE_CAPTURE_SEED
    );
    let mut seen = std::collections::BTreeSet::new();
    for rule in EpistemicRuleTag::ALL {
        assert!(seen.insert(rule.as_str()));
        let json = serde_json::to_string(&rule).unwrap();
        assert_eq!(json, format!("\"{}\"", rule.as_str()));
        let roundtrip: EpistemicRuleTag = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, rule);
    }
}

#[test]
fn structural_payload_boundary_filter_includes_write_opener_and_excludes_values() {
    for mode in Mode::ALL {
        assert_eq!(is_compiled_structural_payload_boundary(
            mode,
            &CaptureBoundary::CloseTag { subtoken_index: 0 }
        ), mode != Mode::Result);
        for sub_idx in 1..=4 {
            assert!(!is_compiled_structural_payload_boundary(
                mode,
                &CaptureBoundary::CloseTag {
                    subtoken_index: sub_idx
                }
            ));
        }
        assert_eq!(
            is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Opener),
            mode == Mode::Write
        );
        assert!(!is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Value));
        assert!(!is_compiled_structural_payload_boundary(
            mode,
            &CaptureBoundary::Background
        ));
        assert!(!is_compiled_structural_payload_boundary(mode, &CaptureBoundary::Field));
        assert!(!is_compiled_structural_payload_boundary(
            mode,
            &CaptureBoundary::AfterSelect
        ));
    }
}

#[test]
fn terminal_calibration_prose_matches_the_bounded_wire_contract() {
    for text in [
        "0",
        "7",
        "Done.",
        "First line.\nSecond line.\nThird line.",
        "One\nTwo\nThree\nFour",
        "éé\n答复",
    ] {
        validate_terminal_prose(text).unwrap();
    }
    validate_terminal_prose(&"é".repeat(400)).unwrap();
    for text in [
        "",
        " \t",
        "First.\n\nLast.",
        "First.\n \t",
        "{\"summary\":\"done\"}",
        "  {json}",
        "Use <tag>.",
        "First.\r\nNext.",
    ] {
        assert!(validate_terminal_prose(text).is_err(), "accepted {text:?}");
    }
    assert_eq!(
        OracleCaptureHarvestConfig::default().model_family,
        "Qwen/Qwen3.5-0.8B-Base"
    );
}

#[test]
fn procedural_calibration_fanout_covers_all_20_rules_with_counterfactual_candidate_symmetry() {
    let tree = calibration_fixture(DEFAULT_ORACLE_CAPTURE_SEED);
    let mut rules_seen = std::collections::BTreeSet::new();
    let mut candidate_before_r4 = 0usize;
    let mut candidate_before_r8a = 0usize;

    for node in &tree.nodes {
        let receipt = replay_lineage_on_live_driver(&tree, node.node_id())
            .expect("procedural calibration lineage must replay cleanly on LiveSqlSessionDriver");
        for (rule, prefix_wire) in &receipt.harvested_prefixes {
            validate_alternating_chatml_roles(prefix_wire).unwrap();
            rules_seen.insert(*rule);
            if *rule == EpistemicRuleTag::R4ResultReadonlyAnswer
                && !node.is_read_only()
                && matches!(node.task_kind, BranchTaskKind::ReadSelect(_))
                && prefix_wire.contains("\"purpose\":\"candidate\"")
            {
                candidate_before_r4 += 1;
            }
            if *rule == EpistemicRuleTag::R8aWriteTargetRow
                && !node.is_read_only()
                && prefix_wire.contains("\"purpose\":\"candidate\"")
            {
                candidate_before_r8a += 1;
            }
        }
    }

    assert_eq!(rules_seen.len(), EpistemicRuleTag::ALL.len());
    assert!(
        candidate_before_r4 >= 3 && candidate_before_r8a >= 3,
        "expected counterfactual `purpose: candidate` symmetry before R4 ({candidate_before_r4}) and R8a ({candidate_before_r8a})"
    );
}

#[test]
fn operator_veto_revise_and_chatml_role_alternation_contracts_hold() {
    use portia_core::bpe::{canonical_mode_header_tokens_under_orient, TOKEN_CLOSE_BRACKET};
    use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
    use portia_runtime::format_lotl_user_prompt_envelope;

    let tree = calibration_fixture(DEFAULT_ORACLE_CAPTURE_SEED);
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let before = driver.database_snapshot().unwrap();
    execute_verified_driver_step(
        &mut driver,
        Mode::Read,
        &format!("SELECT * FROM \"{}\" LIMIT 1;", tree.world.primary_table),
        None,
    )
    .unwrap();
    assert!(driver.legal_modes().unwrap().as_slice().contains(&Mode::Write));
    let (yielded, yield_wire) = execute_verified_driver_step(
        &mut driver,
        Mode::Ask,
        "Which target row?",
        Some(&SessionInterruptReply::YieldTerminalAsk),
    )
    .unwrap();
    assert!(yielded.is_chat_continuation && yield_wire.is_empty());
    let (_, revise_wire) = execute_verified_driver_step(
        &mut driver,
        Mode::Write,
        &format!("DELETE FROM \"{}\" WHERE 1 = 0;", tree.world.primary_table),
        Some(&SessionInterruptReply::ReviseWrite {
            operator_note: "Adjust target metric".into(),
        }),
    )
    .unwrap();
    assert!(revise_wire.contains("\"status\":\"REJECTED_WITH_FEEDBACK\""));
    let (_, veto_wire) = execute_verified_driver_step(
        &mut driver,
        Mode::Write,
        &format!("DELETE FROM \"{}\" WHERE 1 = 0;", tree.world.primary_table),
        Some(&SessionInterruptReply::VetoWrite),
    )
    .unwrap();
    assert!(veto_wire.contains("\"status\":\"REJECTED_BY_OPERATOR\""));
    assert_eq!(driver.database_snapshot().unwrap(), before);

    let status_json = serde_json::to_string(&OracleCaptureHarvestStatus::Ok).unwrap();
    assert_eq!(status_json, "\"ORACLE_CAPTURE_OK\"");
    for mode in Mode::ALL {
        let tids = canonical_mode_header_tokens_under_orient(mode);
        assert_eq!(tids.last().copied(), Some(TOKEN_CLOSE_BRACKET));
    }

    let u1 = format_lotl_user_prompt_envelope("Inspect table.");
    validate_alternating_chatml_roles(&u1).unwrap();
    let orphan_obs = "<|im_start|>user\n<tool_response>\n{\"status\":\"OK\"}\n</tool_response><|im_end|>\n";
    assert!(validate_alternating_chatml_roles(&format!("{u1}{orphan_obs}")).is_err());
    let (prefix, close_tag) =
        format_assistant_turn_payload_framing(&u1, Mode::Probe, "Inspect schema.");
    validate_alternating_chatml_roles(&format!(
        "{prefix}SHOW TABLES;{close_tag}{TURN_CLOSE_SUFFIX}{orphan_obs}"
    ))
    .unwrap();
}

#[test]
fn alternate_calibration_paths_replay_on_the_same_world() {
    use super::procedural::{calibration_trajectories, CalibrationTrajectoryVariant::*};
    use portia_nursery::procedural_sql::calibration_corpus;

    let mut saw_scratchpad = false;
    let mut saw_direct_commit = false;
    for mut tree in calibration_corpus(None, 3, DEFAULT_ORACLE_CAPTURE_SEED, None) {
        for id in 0..tree.nodes.len() {
            let original = tree.nodes[id].reference_steps.clone();
            let alternatives: Vec<_> = calibration_trajectories(&tree.world, &tree.nodes[id])
                .into_iter()
                .skip(1)
                .map(|(variant, steps)| (variant, steps.into_owned()))
                .collect();
            for (variant, steps) in alternatives {
                assert_eq!(steps.last(), original.last());
                match variant {
                    TwoHopScratchpadRead => {
                        assert_eq!(steps.len(), original.len() + 1);
                        saw_scratchpad = true;
                    }
                    WarmMemoryDirectCommit => {
                        assert_eq!(steps.len() + 1, original.len());
                        saw_direct_commit = true;
                    }
                    TruncatedBroadReadThenFilteredRead => {
                        assert_eq!(steps.len(), original.len() + 1);
                    }
                    CanonicalPrimary => unreachable!(),
                }
                tree.nodes[id].reference_steps = steps;
                replay_lineage_on_live_driver(&tree, id)
                    .expect("alternative stays legal on its inherited DB");
            }
            tree.nodes[id].reference_steps = original;
        }
    }
    assert!(saw_scratchpad && saw_direct_commit);
}

#[test]
fn starter_readout_uses_checkpoint_tokens_and_rejects_multi_token_starters() {
    use super::obligations::resolve_starter_contrast;
    use lark_bpe_proptest::TokenizerHarness;
    use portia_compiler::ir::{ModelScaleTier, ScaleTierOverlay};

    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b" Check".to_vec(), b" Ins".to_vec(), b" I".to_vec()],
        b"<eos>",
    )
    .unwrap();
    let mut starter = ScaleTierOverlay::for_tier(ModelScaleTier::Mid2B)
        .step_zero_obligation_diodes
        .remove(0);
    let contrast = resolve_starter_contrast(&tokenizer, &starter).unwrap();
    assert_eq!(contrast.promote_token_ids[0].get(), 258);
    assert_eq!(
        contrast
            .suppress_token_ids
            .iter()
            .map(|t| t.get())
            .collect::<Vec<_>>(),
        [257, 259]
    );
    starter.promote_starter = " Inspect".into();
    assert!(resolve_starter_contrast(&tokenizer, &starter).is_err());
}

#[test]
fn assemble_obligations_disambiguates_shared_router_stems_and_deduplicates_competitor_by_row() {
    use super::harvester::OnPolicyOracleHarvester;
    use super::obligations::assemble_oracle_obligations;
    use super::CalibrationTrajectoryVariant::{CanonicalPrimary, WarmMemoryDirectCommit};
    use portia_compiler::ir::ModelScaleTier;
    use portia_core::bpe::TOKEN_NEWLINE;
    use portia_core::{CartridgeBank, TokenId, WireBankKey};

    let d = 8usize;
    let mut h = OnPolicyOracleHarvester::new_merge_sink(None, 22, d, 16);
    let mut push = |vec: Vec<f64>, variant, bank| -> usize {
        let idx = h.pre_rows.len();
        h.pre_rows.push(vec.clone());
        h.res_rows.push(vec);
        h.row_trajectory_ids.push(0);
        h.row_trajectory_variants.push(variant);
        h.row_banks.push(WireBankKey(bank));
        idx
    };

    // Shared warm stem: record WarmMemoryDirectCommit (R8a, Write) at row 0 BEFORE
    // CanonicalPrimary (R3b, Read) at row 1 to verify variant-explicit disambiguation.
    let shared_vec = vec![9.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let r_warm_shared = push(shared_vec.clone(), WarmMemoryDirectCommit, CartridgeBank::OrientTrunk);
    let r_canon_shared = push(shared_vec, CanonicalPrimary, CartridgeBank::OrientTrunk);
    h.groups
        .get_mut(&EpistemicRuleTag::R8aWriteTargetRow)
        .unwrap()
        .push(r_warm_shared);
    h.groups
        .get_mut(&EpistemicRuleTag::R3bReadOnFollowupPrompt)
        .unwrap()
        .push(r_canon_shared);

    for (i, rule) in EpistemicRuleTag::ALL.into_iter().enumerate() {
        let mut v = vec![0.0; d];
        v[i % d] = (i + 1) as f64;
        v[7] = (100 + i) as f64;
        let idx = push(v, CanonicalPrimary, CartridgeBank::OrientTrunk);
        h.groups.get_mut(&rule).unwrap().push(idx);
    }

    // ModePayload(Read) CloseTag[0] with duplicate activation_key rows (`p0` == `p1_dup`):
    let pay_pos = vec![0.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let p0 = push(pay_pos.clone(), CanonicalPrimary, CartridgeBank::ModePayload(Mode::Read));
    let p1_dup = push(pay_pos, WarmMemoryDirectCommit, CartridgeBank::ModePayload(Mode::Read));
    let p_neg = push(
        vec![0.0, -2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        CanonicalPrimary,
        CartridgeBank::ModePayload(Mode::Read),
    );
    h.payload_scope_rows
        .entry(Mode::Read)
        .or_default()
        .extend([p0, p1_dup, p_neg]);
    h.payload_groups
        .insert((Mode::Read, CaptureBoundary::CloseTag { subtoken_index: 0 }, TOKEN_NEWLINE), vec![
            (p0, 501),
            (p1_dup, 777),
        ]);

    // ModePlan(Read) close with duplicate activation_key rows (`m0` == `m1_dup`):
    let plan_pos = vec![0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0];
    let m0 = push(plan_pos.clone(), CanonicalPrimary, CartridgeBank::ModePlan(Mode::Read));
    let m1_dup = push(plan_pos, WarmMemoryDirectCommit, CartridgeBank::ModePlan(Mode::Read));
    let m_neg = push(
        vec![0.0, 0.0, -4.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        CanonicalPrimary,
        CartridgeBank::ModePlan(Mode::Read),
    );
    h.plan_scope_rows
        .entry(Mode::Read)
        .or_default()
        .extend([m0, m1_dup, m_neg]);
    h.plan_positive_rows
        .insert(Mode::Read, vec![(m0, Some(601)), (m1_dup, Some(888))]);

    let assembled = assemble_oracle_obligations(
        &h,
        22,
        32,
        128,
        ModelScaleTier::Mid4B,
        std::path::Path::new("unused_on_mid4b_tier.json"),
    )
    .expect("assemble obligations");

    let r3b_ob = assembled
        .obligations
        .iter()
        .find(|o| o.obligation_id == EpistemicRuleTag::R3bReadOnFollowupPrompt.as_str())
        .unwrap();
    let r8a_ob = assembled
        .obligations
        .iter()
        .find(|o| o.obligation_id == EpistemicRuleTag::R8aWriteTargetRow.as_str())
        .unwrap();
    assert!(r3b_ob.positive_prompt_indices.contains(&r_canon_shared));
    assert!(!r8a_ob.positive_prompt_indices.contains(&r_canon_shared));
    assert!(!r8a_ob.positive_prompt_indices.contains(&r_warm_shared));
    assert!(!r3b_ob.negative_prompt_indices.contains(&r_canon_shared));
    assert!(!r8a_ob.negative_prompt_indices.contains(&r_canon_shared));

    let pay_ob = assembled
        .obligations
        .iter()
        .find(|o| o.obligation_id.starts_with("payload_read_"))
        .unwrap();
    let pay_rc = pay_ob.readout_contrast.as_ref().unwrap();
    assert!(pay_rc.suppress_token_ids.is_empty());
    assert_eq!(
        pay_rc.competitor_by_row,
        std::collections::BTreeMap::from([(p0, TokenId::new(501))])
    );

    let plan_ob = assembled
        .obligations
        .iter()
        .find(|o| o.obligation_id.starts_with("plan_read_close_0_"))
        .unwrap();
    let plan_rc = plan_ob.readout_contrast.as_ref().unwrap();
    assert!(plan_rc.suppress_token_ids.is_empty());
    assert_eq!(
        plan_rc.competitor_by_row,
        std::collections::BTreeMap::from([(m0, TokenId::new(601))])
    );
}

#[test]
fn checkpoint_rescue_and_oracle_replay_synthesize_identical_grounded_ancestor_plans() {
    use crate::nursery_cmd::scenario_tree::node_runner::synthesize_checkpoint_lineage;
    use portia_core::relay::BankResolutionPolicy;
    use portia_nursery::procedural_sql::build_eval_tree_from_stress_vector;
    use portia_nursery::RogueliteStressVector;
    use portia_runtime::plan_ended_complete_sentence;

    let tree = build_eval_tree_from_stress_vector(
        portia_nursery::WorldPartition::HeldOutEval,
        26,
        RogueliteStressVector::sweet_spot_baseline(),
        0x5EED_2026,
        2,
        3,
        10,
        false,
    );
    let deep_node = tree
        .nodes
        .iter()
        .find(|n| n.depth() >= 2)
        .expect("depth >= 2 node");
    let frontier = synthesize_checkpoint_lineage(
        &tree,
        deep_node.node_id(),
        &BankResolutionPolicy::default(),
    )
    .expect("checkpoint lineage");
    let checkpoint_wire: String = frontier.wire_history.iter().map(|s| s.text.as_str()).collect();

    let lineage = tree.lineage_to(deep_node.node_id());
    let ancestors = &lineage[..lineage.len() - 1];
    let mut ff_driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    let mut ff_wire = String::new();
    for (wave_idx, anc) in ancestors.iter().enumerate() {
        super::procedural::fast_forward_node_on_driver(&mut ff_driver, &mut ff_wire, anc, wave_idx)
            .expect("fast_forward_node_on_driver");
    }
    assert_eq!(
        ff_wire, checkpoint_wire,
        "fast_forward_node_on_driver must match synthesize_checkpoint_lineage byte-for-byte"
    );

    let replay = replay_lineage_on_live_driver(&tree, deep_node.node_id()).expect("live replay");
    let expected_target_entry = format!(
        "{checkpoint_wire}{}",
        portia_runtime::format_lotl_user_prompt_envelope(&deep_node.user_prompt)
    );
    assert!(
        replay
            .harvested_prefixes
            .iter()
            .any(|(_, p)| p == &expected_target_entry),
        "replay_lineage_on_live_driver target-room entry wire must match checkpoint + user prompt"
    );

    let mut extracted_plans = 0usize;
    for block in checkpoint_wire.split("<|im_start|>assistant\n<think>\n[MODE: ").skip(1) {
        let (_, after_mode) = block.split_once("]\nPlan: ").expect("Plan: header");
        let (plan, _) = after_mode.split_once("\n</think>\n").expect("</think> delimiter");
        assert!(plan.ends_with('.'), "ancestor plan must end with '.': {plan:?}");
        assert!(plan.chars().count() <= 220);
        assert!(!plan.contains(['\n', '\r', '<', '>', ':']));
        assert!(plan_ended_complete_sentence(plan), "failed complete sentence: {plan:?}");
        extracted_plans += 1;
    }
    assert!(extracted_plans >= 2);
}
