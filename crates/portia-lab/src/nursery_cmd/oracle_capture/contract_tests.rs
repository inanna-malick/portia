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
