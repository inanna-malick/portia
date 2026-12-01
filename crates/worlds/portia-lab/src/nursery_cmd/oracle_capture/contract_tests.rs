//! Unit contract tests for procedural [`super::oracle_capture`] structural payload boundaries
//! (`ModePayload(Mode::Write)` `Opener` contrast), terminal prose, operator `Veto` / `Revise(note)`,
//! counterfactual candidate-read symmetry, and ChatML role alternation.

pub(super) mod signed_wire_capture;

use portia_sql_types::EpistemicRuleTag;
use super::{
    execute_verified_driver_step, is_compiled_structural_payload_boundary,
    validate_alternating_chatml_roles, validate_terminal_prose, OracleCaptureHarvestConfig,
    OracleCaptureHarvestStatus, DEFAULT_ORACLE_CAPTURE_SEED,
};
use portia_core::{Mode, SessionInterruptReply};
use portia_nursery::procedural_sql::{
    calibration_corpus, replay_lineage_on_live_driver, NodeOracleSpec,
};
use portia_runtime::CaptureBoundary;
use portia_sql::session::{parse_sql_tool_response_wire, ParsedSqlToolResponse, ReadPurpose};

#[test]
fn capture_protocol_uses_the_explicit_family_on_every_legacy_runtime_worker() {
    use portia_compiler::model_identity::RuntimeProvenance;
    use portia_core::{ModelFamily, QwenTurnWireStyle};

    let path = "/tmp/anonymous-checkpoint";
    let reported = RuntimeProvenance {
        requested_model: path.into(),
        resolved_model_path: Some(path.into()),
        resolved_model_family: Some(ModelFamily::parse_flexible("Qwen/Qwen3.5-0.8B").unwrap()),
        ..Default::default()
    };
    let missing = RuntimeProvenance { resolved_model_family: None, ..reported.clone() };
    let mut workers = [missing.clone(), reported.clone(), missing];
    super::bind_capture_protocols("qwen3.5-0.8b", &mut workers).unwrap();
    assert_eq!(workers[1], reported);
    for worker in [&workers[0], &workers[2]] {
        assert_eq!(worker.requested_model, "Qwen/Qwen3.5-0.8B");
        assert_eq!(worker.resolved_model_path.as_deref(), Some(path));
        assert!(worker.resolved_model_family.is_none());
        assert_eq!(worker.protocol_family(), reported.resolved_model_family);
        assert_eq!(worker.qwen_turn_wire_style(), QwenTurnWireStyle::PostThinkDirect);
    }
}

#[test]
fn capture_protocol_rejects_conflicts_beyond_the_first_worker_even_if_styles_match() {
    use portia_compiler::model_identity::RuntimeProvenance;
    use portia_core::ModelFamily;

    let worker = |family| RuntimeProvenance {
        resolved_model_family: Some(ModelFamily::parse_flexible(family).unwrap()),
        ..Default::default()
    };
    for requested in ["Qwen/Qwen3.5-0.8B-Base", "/tmp/anonymous-checkpoint"] {
        let mut workers = [worker("0.8b-base"), worker("2b-base")];
        let before = workers.clone();
        let err = super::bind_capture_protocols(requested, &mut workers).unwrap_err();
        assert!(err.to_string().contains("worker 1"));
        assert_eq!(workers, before);
    }
    let mut wrong = worker("0.8b-base");
    assert!(super::bind_capture_protocols("Qwen/Qwen3.5-0.8B", [&mut wrong]).is_err());
}

#[test]
fn oracle_rule_enum_wire_serde_is_bijective_over_all_rules() {
    assert_eq!(EpistemicRuleTag::ALL.len(), 21);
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
fn operational_calibration_covers_all_rules_with_candidate_reads_before_result_and_write() {
    use std::collections::BTreeSet;
    let mut rules_seen = BTreeSet::new();
    let mut read_worlds = BTreeSet::new();
    let mut write_worlds = BTreeSet::new();
    for tree in calibration_corpus(None, 3, DEFAULT_ORACLE_CAPTURE_SEED, None) {
        assert!(tree.world.operational().is_some());
        for node in &tree.nodes {
            let receipt = replay_lineage_on_live_driver(&tree, node.node_id()).unwrap();
            let entry = portia_runtime::format_user_prompt_envelope(&node.user_prompt);
            for (rule, prefix_wire, prior_read) in &receipt.harvested_prefixes {
                validate_alternating_chatml_roles(prefix_wire).unwrap();
                rules_seen.insert(*rule);
                if node.is_read_only()
                    || *prior_read != Some(ReadPurpose::Candidate)
                    || !prefix_wire.contains(&entry)
                {
                    continue;
                }
                match rule {
                    EpistemicRuleTag::R4ResultReadonlyAnswer
                        if matches!(node.oracle, NodeOracleSpec::ReadQuery { .. }) =>
                    {
                        read_worlds.insert(tree.world.seed());
                    }
                    EpistemicRuleTag::R8aWriteTargetRow => {
                        write_worlds.insert(tree.world.seed());
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(rules_seen, EpistemicRuleTag::ALL.into_iter().collect());
    assert_eq!(read_worlds.len(), 3);
    assert_eq!(
        read_worlds, write_worlds,
        "each independent world must permit both continuations"
    );
}

#[test]
fn operator_veto_revise_and_chatml_role_alternation_contracts_hold() {
    use portia_core::bpe::{canonical_mode_header_tokens_under_orient, TOKEN_CLOSE_BRACKET};
    use portia_core::relay::{format_assistant_turn_payload_framing, TURN_CLOSE_SUFFIX};
    use portia_runtime::format_user_prompt_envelope;

    let tree = calibration_corpus(None, 1, DEFAULT_ORACLE_CAPTURE_SEED, None).remove(0);
    let table = portia_nursery::procedural_sql::qi(&tree.world.all_table_names()[0]);
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let before = driver.database_snapshot().unwrap();
    execute_verified_driver_step(
        &mut driver,
        Mode::Read,
        &format!("SELECT * FROM {table} LIMIT 1;"),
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
        &format!("DELETE FROM {table} WHERE 1 = 0;"),
        Some(&SessionInterruptReply::ReviseWrite {
            operator_note: "Adjust target metric".into(),
        }),
    )
    .unwrap();
    assert_eq!(parse_sql_tool_response_wire(&revise_wire).unwrap(), ParsedSqlToolResponse::WriteRejectedWithFeedback { operator_note: "Adjust target metric".into() });
    let (_, veto_wire) = execute_verified_driver_step(
        &mut driver,
        Mode::Write,
        &format!("DELETE FROM {table} WHERE 1 = 0;"),
        Some(&SessionInterruptReply::VetoWrite),
    )
    .unwrap();
    assert_eq!(parse_sql_tool_response_wire(&veto_wire).unwrap(), ParsedSqlToolResponse::WriteRejectedByOperator);
    assert_eq!(driver.database_snapshot().unwrap(), before);

    let status_json = serde_json::to_string(&OracleCaptureHarvestStatus::Ok).unwrap();
    assert_eq!(status_json, "\"ORACLE_CAPTURE_OK\"");
    for mode in Mode::ALL {
        let tids = canonical_mode_header_tokens_under_orient(mode);
        assert_eq!(tids.last().copied(), Some(TOKEN_CLOSE_BRACKET));
    }

    let u1 = format_user_prompt_envelope("Inspect table.");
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
fn archived_alternate_calibration_paths_replay_on_the_same_world() {
    use super::procedural::{calibration_trajectories, CalibrationTrajectoryVariant::*};
    use crate::nursery_cmd::tests::archived_tree_with_current_write_results;
    let mut seen = std::collections::BTreeSet::new();
    for mut tree in [
        archived_tree_with_current_write_results("v52_kiln_paths"),
        archived_tree_with_current_write_results("broad_update"),
    ] {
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
                    TwoHopScratchpadRead | TruncatedBroadReadThenFilteredRead => {
                        assert_eq!(steps.len(), original.len() + 1);
                    }
                    WarmMemoryDirectCommit => {
                        assert_eq!(steps.len() + 1, original.len());
                    }
                    CanonicalPrimary => unreachable!(),
                }
                seen.insert(variant);
                tree.nodes[id].reference_steps = steps;
                replay_lineage_on_live_driver(&tree, id).unwrap_or_else(|error| {
                    panic!(
                        "{} room {id} trajectory {variant:?}: {error:#}",
                        tree.tree_id
                    )
                });
            }
            tree.nodes[id].reference_steps = original;
        }
    }
    assert_eq!(
        seen,
        [
            TwoHopScratchpadRead,
            WarmMemoryDirectCommit,
            TruncatedBroadReadThenFilteredRead
        ]
        .into()
    );
}

#[test]
fn starter_readout_uses_checkpoint_tokens_and_rejects_multi_token_starters() {
    use super::obligations::resolve_starter_contrast;
    use lark_bpe_proptest::TokenizerHarness;

    let tokenizer = TokenizerHarness::synthetic_byte_bpe(
        &[b" Check".to_vec(), b" Ins".to_vec(), b" I".to_vec()],
        b"<eos>",
    )
    .unwrap();
    let mut starter = test_plan("Qwen/Qwen3.5-2B-Base", 22, portia_core::QwenTurnWireStyle::PreThinkWithPlan)
        .turn_framing.plan().unwrap().step_zero_obligation_diodes[0].clone();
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
    assert_eq!(resolve_starter_contrast(&tokenizer, &starter).unwrap().promote_token_ids,
        contrast.promote_token_ids);
    starter.promote_starter = " I".into();
    assert!(resolve_starter_contrast(&tokenizer, &starter).is_err());
}

#[test]
fn assemble_obligations_disambiguates_shared_router_stems_and_deduplicates_competitor_by_row() {
    use super::harvester::OnPolicyOracleHarvester;
    use super::obligations::assemble_oracle_obligations;
    use super::CalibrationTrajectoryVariant::{CanonicalPrimary, WarmMemoryDirectCommit};
    use portia_compiler::cartridge_compile::SlotRange;
        use portia_core::bpe::TOKEN_NEWLINE;
    use portia_core::{CartridgeBank, TokenId, WireBankKey};

    let d = 8usize;
    let mut h = OnPolicyOracleHarvester::new_merge_sink(&lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(), None, 22, d, 16);
    let mut push = |vec: Vec<f64>, variant, bank| -> usize {
        let idx = h.pre_rows.len();
        h.pre_rows.push(vec.clone());
        h.res_rows.push(vec);
        h.row_trajectory_ids.push(0);
        h.row_trajectory_variants.push(variant);
        h.row_banks.push(WireBankKey(bank));
        h.row_token_ids.push(0);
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
    let p_guard = push(pay_pos.clone(), CanonicalPrimary, CartridgeBank::ModePayload(Mode::Read));
    let p1_dup = push(pay_pos, WarmMemoryDirectCommit, CartridgeBank::ModePayload(Mode::Read));
    let p_neg = push(
        vec![0.0, -2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        CanonicalPrimary,
        CartridgeBank::ModePayload(Mode::Read),
    );
    h.payload_scope_rows
        .entry(Mode::Read)
        .or_default()
        .extend([p0, p_guard, p1_dup, p_neg]);
    h.payload_groups
        .insert((Mode::Read, CaptureBoundary::CloseTag { subtoken_index: 0 }, TOKEN_NEWLINE), vec![
            (p0, 501),
            (p_guard, 502),
            (p1_dup, 777),
        ]);

    // ModePlan(Read) close with duplicate activation_key rows (`m0` == `m1_dup`):
    let plan_pos = vec![0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0];
    let m0 = push(plan_pos.clone(), CanonicalPrimary, CartridgeBank::ModePlan(Mode::Read));
    let m_guard = push(plan_pos.clone(), CanonicalPrimary, CartridgeBank::ModePlan(Mode::Read));
    let m1_dup = push(plan_pos, WarmMemoryDirectCommit, CartridgeBank::ModePlan(Mode::Read));
    let m_neg = push(
        vec![0.0, 0.0, -4.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        CanonicalPrimary,
        CartridgeBank::ModePlan(Mode::Read),
    );
    h.plan_scope_rows
        .entry(Mode::Read)
        .or_default()
        .extend([m0, m_guard, m1_dup, m_neg]);
    h.plan_positive_rows
        .insert(Mode::Read, vec![(m0, Some(601)), (m_guard, Some(602)), (m1_dup, Some(888))]);
    h.row_trajectory_ids[p_guard] = 1;
    h.row_trajectory_ids[m_guard] = 1;
    h.router_background_rows.extend([p0, p1_dup, p_guard]);

    let tokenizer = lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let assembled = assemble_oracle_obligations(
        &h,
        portia_nursery::InteractionChannel::HumanColleague,
        22,
        32,
        128,
        &test_plan("Qwen/Qwen3.5-4B-Base", 22, portia_core::QwenTurnWireStyle::PreThinkWithPlan),
        &tokenizer,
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
    assert_eq!(r3b_ob.background_prompt_indices, [p0, p_guard]);
    assert_eq!(pay_ob.positive_prompt_indices, [p0, p_guard]);
    assert_eq!(pay_ob.negative_prompt_indices, [p_neg]);
    let pay_rc = pay_ob.readout_contrast.as_ref().unwrap();
    assert!(pay_rc.suppress_token_ids.is_empty());
    assert_eq!(
        pay_rc.competitor_by_row,
        std::collections::BTreeMap::from([(p0, TokenId::new(501)), (p_guard, TokenId::new(502))])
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
        std::collections::BTreeMap::from([(m0, TokenId::new(601)), (m_guard, TokenId::new(602))])
    );

    // A physical capture reserves a 21st router pair for the discretionary policy hold.
    let hold = EpistemicRuleTag::R7dAbstainPolicyHold;
    let physical_hold = assembled.obligations.iter()
        .find(|o| o.obligation_id == hold.as_str()).unwrap();
    assert_eq!(physical_hold.slots, SlotRange::pair(32 + 40));
    assert_eq!(pay_ob.slots, SlotRange::pair(32 + 42));
    assert_eq!(plan_ob.slots, SlotRange::pair(32 + 42));

    // A classic capture has no policy hold and must fit its payload and plan in the old 42 slots.
    h.evidence.has_classic = true;
    h.groups.remove(&hold);
    let classic = assemble_oracle_obligations(
        &h, portia_nursery::InteractionChannel::HumanColleague, 22, 32, 42,
        &test_plan("Qwen/Qwen3.5-4B-Base", 22, portia_core::QwenTurnWireStyle::PreThinkWithPlan), &tokenizer,
    ).expect("assemble all classic router, payload and plan obligations");
    assert_eq!(classic.obligations.len(), 22);
    assert_eq!(classic.rule_positive_counts.len(), 20);
    assert!(!classic.rule_positive_counts.contains_key(&hold));
    for obligation in &classic.obligations {
        if obligation.obligation_id == pay_ob.obligation_id
            || obligation.obligation_id == plan_ob.obligation_id
        {
            assert_eq!(obligation.slots, SlotRange::pair(32 + 40));
        } else {
            let physical = assembled.obligations.iter()
                .find(|o| o.obligation_id == obligation.obligation_id).unwrap();
            assert_eq!(obligation.slots, physical.slots);
        }
    }
}

#[test]
fn checkpoint_rescue_and_oracle_replay_synthesize_identical_grounded_ancestor_plans() {
    use crate::nursery_cmd::scenario_tree::node_runner::synthesize_checkpoint_lineage;
    use portia_core::relay::BankResolutionPolicy;
    use portia_nursery::procedural_sql::BranchTreeConfig;
    use portia_runtime::plan_ended_complete_sentence;

    let tree = BranchTreeConfig {
        episode_index: 0,
        seed: 0x5EED_2026,
        ..Default::default()
    }
    .materialize();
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
    let post = crate::nursery_cmd::scenario_tree::node_runner::synthesize_checkpoint_lineage_with_style(
        &tree, deep_node.node_id(), &BankResolutionPolicy::default(), portia_core::QwenTurnWireStyle::PostThinkDirect, None,
    ).unwrap();
    let openers: Vec<_> = post.wire_history.iter().filter(|span| matches!(
        span.kind, portia_runtime::EpisodeSpanKind::AssistantCollapsedSpan { collapsed_index: 0, .. }
    )).collect();
    assert!(openers[0].text.starts_with(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL));
    assert!(!openers[0].text.strip_prefix(portia_core::relay::POST_THINK_TURN_OPEN_PREFILL).unwrap().trim_start().starts_with("</think>"));
    assert!(openers.iter().skip(1).any(|span| span.text != openers[0].text));
    assert!(openers.iter().all(|span| span.requested_bank == portia_core::CartridgeBank::Base && span.token_ids.is_empty()));

    let lineage = tree.lineage_to(deep_node.node_id()).unwrap();
    let ancestors = &lineage[..lineage.len() - 1];
    let mut ff_driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    let mut ff_history = Vec::new();
    for (wave_idx, anc) in ancestors.iter().enumerate() {
        super::procedural::fast_forward_node_on_driver(
            &mut ff_driver,
            &mut ff_history,
            anc,
            wave_idx,
            portia_core::QwenTurnWireStyle::PreThinkWithPlan,
        )
        .expect("fast_forward_node_on_driver");
    }
    ff_driver.set_read_only(deep_node.is_read_only()).unwrap();
    ff_history.push(portia_runtime::CalibrationHistoryEntry::SqlUserPrompt {
        prompt: deep_node.user_prompt.clone(),
        socket: ff_driver.session_socket(),
    });

    let replay = replay_lineage_on_live_driver(&tree, deep_node.node_id()).expect("live replay");
    let expected_target_entry = format!(
        "{checkpoint_wire}{}",
        portia_runtime::format_task_user_prompt_envelope(
            &deep_node.user_prompt,
            ancestors
                .last()
                .filter(|n| n.session.access_mode != deep_node.session.access_mode)
                .map(|_| deep_node.session.access_mode)
        )
    );
    assert_eq!(ff_history, super::harvester::parse_chatml_history_entries(&expected_target_entry).unwrap());
    assert!(
        replay
            .harvested_prefixes
            .iter()
            .any(|(_, prefix, _)| prefix == &expected_target_entry),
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

#[test]
fn harvester_projects_only_cursor_commits_to_the_physical_fork_row() {
    use super::harvester::OnPolicyOracleHarvester;
    use portia_runtime::{CalibrationHistoryEntry, StdioQwenWorkerClient};

    let tmp = tempfile::tempdir().unwrap();
    let py = tmp.path().join("result_fork_worker.py");
    std::fs::write(
        &py,
        r#"import json, sys
D = 8
lit_q = []
plan_step = 0
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    op = req.get("op")
    cap = req.get("capture_layers") or []
    captured = {str(cap[0]): {"pre_mlp": [1.0]*D, "residual": [1.0]*D}} if cap else {}
    if op == "clone_kv_slot":
        resp = {"status": "kv_slot_cloned", "src_kv_slot": req.get("src_kv_slot") or "default", "dst_kv_slot": req.get("dst_kv_slot") or "default", "existed": True}
    elif op == "drop_kv_slot":
        resp = {"status": "kv_slot_dropped", "kv_slot": req.get("kv_slot") or "default", "existed": True}
    elif op == "reset_session":
        plan_step = 0
        lit_q = []
        resp = {"status": "prefilled", "token_ids": []}
    elif op in ("prefill", "prefill_untraced"):
        if req.get("text") == "\nPlan:":
            plan_step = 0
        resp = {"status": "prefilled", "token_ids": [1, 2], "captured_layers": captured, "top_token_ids": [200]}
    elif op == "sample_token":
        phase = req.get("phase")
        if phase == "PlanBody":
            if plan_step == 0:
                plan_step = 1
                resp = {"status": "sampled_token", "token_id": 301, "token_piece": " Summarize rows.", "token_ids": [301], "top_token_ids": [301, 200]}
            else:
                resp = {"status": "sampled_token", "token_id": 198, "token_piece": "\n", "token_ids": [198], "top_token_ids": [198, 200]}
        else:
            resp = {"status": "error", "message": "bad phase"}
    elif op == "consume_token":
        tid = int(req["token_id"])
        resp = {"status": "consumed_token", "token_ids": [tid], "captured_layers": captured, "top_token_ids": [200]}
    else:
        resp = {"status": "prefilled", "token_ids": []}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#,
    )
    .unwrap();
    let mut worker =
        StdioQwenWorkerClient::spawn_shell(&format!("python3 -u {:?}", py)).expect("spawn worker");
    let tokenizer = lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let mut h = OnPolicyOracleHarvester::new_with_aux_layer(&tokenizer, &mut worker, None, 22, 8, 8);
    let prefix = [CalibrationHistoryEntry::UserPrompt("Summarize query result.".into())];

    h.capture_rule_turn(
        &prefix,
        EpistemicRuleTag::R10ResultAfterVerify,
        r#"{"rows":[],"summary":"Updated 1 record."}"#,
        None,
    )
    .expect("capture empty-rows R10");
    h.capture_rule_turn(
        &prefix,
        EpistemicRuleTag::R4ResultReadonlyAnswer,
        r#"{"rows":[{"id":7}],"summary":"Returned 1 matching row."}"#,
        None,
    )
    .expect("capture nonempty-rows R4");

    assert!(h.empty_result_fork_rows.is_empty());
    assert!(h.nonempty_result_fork_rows.is_empty());
    for (rule, body) in [
        (EpistemicRuleTag::R10ResultAfterVerify, "RETURN empty\nSummary: No rows."),
        (EpistemicRuleTag::R4ResultReadonlyAnswer, "RETURN rows\nSummary: One row."),
    ] {
        h.capture_rule_turn(&prefix, rule, body, None).unwrap();
    }
    assert_eq!(h.row_token_ids.len(), h.pre_rows.len());
    assert_eq!(h.empty_result_fork_rows.len(), 1);
    assert_eq!(h.nonempty_result_fork_rows.len(), 1);
    assert_eq!(h.row_token_ids[h.empty_result_fork_rows[0]], tokenizer.tokenize_str("e")[0]);
    assert_eq!(h.row_token_ids[h.nonempty_result_fork_rows[0]], tokenizer.tokenize_str("r")[0]);
}

#[test]
fn post_think_direct_chatml_history_roundtrips_and_skips_empty_plan_obligations() {
    use super::harvester::{parse_chatml_history_entries, OnPolicyOracleHarvester};
    use super::obligations::assemble_oracle_obligations;
    use super::CalibrationTrajectoryVariant::CanonicalPrimary;
    use portia_core::bpe::TOKEN_NEWLINE;
    use portia_core::relay::{format_assistant_turn_payload_framing_with_style, TURN_CLOSE_SUFFIX};
    use portia_core::{CartridgeBank, QwenTurnWireStyle, WireBankKey};
    use portia_runtime::{format_user_prompt_envelope, CalibrationHistoryEntry};

    let mut wire = format_user_prompt_envelope("Check active orders.");
    let multiline_think = "First inspect available tables.\nThen query active orders.\n";
    let (framing, close_tag) = format_assistant_turn_payload_framing_with_style(
        &wire,
        Mode::Probe,
        multiline_think,
        QwenTurnWireStyle::PostThinkDirect,
    );
    wire = format!("{framing}SHOW TABLES;{close_tag}{TURN_CLOSE_SUFFIX}");
    wire.push_str("<|im_start|>user\n<tool_response>\n-- orders (3 rows, cols: id, status)\n</tool_response><|im_end|>\n");
    // Also include a PostThinkDirect block whose <thinking> lacks a trailing newline and a PreThinkWithPlan block:
    wire.push_str("<|im_start|>assistant\n<think>\nInline thought without trailing newline.</think>\n\n[MODE: READ]\n<sql>\nSELECT id FROM orders;\n</sql><|im_end|>\n");
    wire.push_str("<|im_start|>user\n<tool_response>\nid\n--\n1\n(1 row)\n</tool_response><|im_end|>\n");
    let (pre_framing, pre_close) = format_assistant_turn_payload_framing_with_style(
        "",
        Mode::Result,
        "Summarize the single matching row.",
        QwenTurnWireStyle::PreThinkWithPlan,
    );
    wire.push_str(&format!(
        "{pre_framing}RETURN rows\nSummary: One order found.{pre_close}{TURN_CLOSE_SUFFIX}"
    ));
    wire.push_str(&format_user_prompt_envelope("Now count total orders."));

    let parsed = parse_chatml_history_entries(&wire).expect("parse mixed PreThink + PostThink ChatML");
    assert_eq!(parsed.len(), 7);
    assert_eq!(
        parsed[1],
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Probe,
            plan: multiline_think.to_string(),
            payload: "SHOW TABLES;".to_string(),
        }
    );
    assert_eq!(
        parsed[3],
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Read,
            plan: "Inline thought without trailing newline.".to_string(),
            payload: "SELECT id FROM orders;".to_string(),
        }
    );
    assert_eq!(
        parsed[5],
        CalibrationHistoryEntry::AssistantTurn {
            mode: Mode::Result,
            plan: "Summarize the single matching row.".to_string(),
            payload: "RETURN rows\nSummary: One order found.".to_string(),
        }
    );

    // Verify `assemble_oracle_obligations` succeeds cleanly when `plan_positive_rows` is empty (`PostThinkDirect`):
    let d = 8usize;
    let mut h = OnPolicyOracleHarvester::new_merge_sink(&lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap(), None, 30, d, 16)
        .with_wire_style(QwenTurnWireStyle::PostThinkDirect);
    let mut push = |vec: Vec<f64>, bank| -> usize {
        let idx = h.pre_rows.len();
        h.pre_rows.push(vec.clone());
        h.res_rows.push(vec);
        h.row_trajectory_ids.push(0);
        h.row_trajectory_variants.push(CanonicalPrimary);
        h.row_banks.push(WireBankKey(bank));
        h.row_token_ids.push(0);
        idx
    };
    for (i, rule) in EpistemicRuleTag::ALL.into_iter().enumerate() {
        let mut v = vec![0.0; d];
        v[i % d] = (i + 1) as f64;
        v[7] = (100 + i) as f64;
        let idx = push(v, CartridgeBank::OrientTrunk);
        h.groups.get_mut(&rule).unwrap().push(idx);
    }
    let p_pos = push(vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], CartridgeBank::ModePayload(Mode::Read));
    let p_neg = push(vec![-1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], CartridgeBank::ModePayload(Mode::Read));
    h.payload_scope_rows.entry(Mode::Read).or_default().extend([p_pos, p_neg]);
    h.payload_groups.insert(
        (Mode::Read, CaptureBoundary::CloseTag { subtoken_index: 0 }, TOKEN_NEWLINE),
        vec![(p_pos, 501)],
    );

    let tokenizer = lark_bpe_proptest::TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
    let assembled = assemble_oracle_obligations(
        &h,
        portia_nursery::InteractionChannel::HumanColleague,
        30,
        32,
        128,
        &test_plan("Qwen/Qwen3.5-0.8B", 30, QwenTurnWireStyle::PostThinkDirect),
        &tokenizer,
    )
    .expect("assemble PostThinkDirect obligations without ModePlan rows");
    assert!(
        assembled
            .obligations
            .iter()
            .all(|o| !o.obligation_id.starts_with("plan_")),
        "PostThinkDirect obligations must omit ModePlan entries when plan_positive_rows is empty"
    );
}

#[test]
fn operational_fold_rejects_cloned_physical_worlds_across_different_seeds() {
    use super::procedural::build_procedural_work_units;
    use portia_nursery::procedural_sql::{
        tree::{calibration_observation_pair, try_operational_tree},
        InteractionChannel, ProceduralSqlWorld, ScenarioBranchTree,
    };

    let channel = InteractionChannel::HumanColleague;
    let seed = 16;
    let pair = calibration_observation_pair(channel, seed, 0, 10u16.try_into().unwrap()).unwrap();
    let build = |trees: &[_]| {
        build_procedural_work_units(channel, None, 1, 0, Some(trees), None, 1, false)
    };
    let (units, worlds, _) = build(&pair).unwrap();
    assert_eq!((units.len(), worlds), (2, 1));
    let [no_miss, observed_miss] = pair;
    let state = *no_miss.world.causal_state().unwrap();
    // Two site cycles repeat the physical hub, hidden endpoint and operator policy.
    // Hold the independent schema disturbances fixed when changing the fold seed.
    let rebuild = |state| {
        let world = ProceduralSqlWorld::try_from_causal(
            no_miss.world.partition(), seed + 360_000, state,
        ).unwrap();
        try_operational_tree(world, channel, 2).unwrap()
    };
    let baseline = |tree: &ScenarioBranchTree| {
        tree.world.operational().unwrap().calibration_baseline_sql()
    };
    let original_baseline = baseline(&no_miss);

    for (same_arm, cloned_state) in [
        (true, state),
        (false, *observed_miss.world.causal_state().unwrap()),
    ] {
        let clone = rebuild(cloned_state);
        assert_eq!(no_miss.world.ddl_sql(), clone.world.ddl_sql());
        assert_eq!(no_miss.world.seed_sql() == clone.world.seed_sql(), same_arm);
        assert_eq!(original_baseline, baseline(&clone));
        let trees = [no_miss.clone(), clone];
        let inventory_error = super::calibration_world_count(&trees).unwrap_err();
        let worker_error = build(&trees).err().expect("cloned SQL world reached the worker");
        for error in [inventory_error, worker_error] {
            assert!(error.to_string().contains("same physical SQL world"), "{error}");
        }
    }

    let mut changed = state;
    changed.disturbances.nullable_facet = !state.disturbances.nullable_facet;
    let distinct = rebuild(changed);
    assert_ne!(no_miss.world.ddl_sql(), distinct.world.ddl_sql());
    assert_ne!(original_baseline, baseline(&distinct));
    let trees = [no_miss, distinct];
    assert_eq!(super::calibration_world_count(&trees).unwrap(), 2);
    assert_eq!(build(&trees).unwrap().1, 2);
}

#[test]
fn operational_ask_supervision_requires_the_disclosed_cell_and_relevant_question() {
    use portia_nursery::procedural_sql::{tree::calibration_observation_pair, EvidenceTurn, InteractionChannel, ObservedTurnStep};
    let [tree, _] = calibration_observation_pair(
        InteractionChannel::HumanColleague, 77, 0, std::num::NonZeroU16::new(10).unwrap(),
    ).unwrap();
    let node = tree.nodes.iter().find(|n| n.parent_node_id().is_none()
        && n.scenario.as_ref().is_some_and(|s| s.observation_fork.is_some())).unwrap();
    let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
    let mut prior = Vec::new();
    for step in &node.reference_steps {
        if step.mode == Mode::Ask {
            let admits = |turns: &[EvidenceTurn], question| super::procedural::teacher_has_evidence(
                &tree, &driver, node, EpistemicRuleTag::R6AskAmbiguousCandidates, question, &[], turns).unwrap();
            assert!(admits(&prior, &step.payload));
            assert!(!admits(&prior, "What is the invoice currency?"));
            prior.last_mut().unwrap().observation = None;
            assert!(!admits(&prior, &step.payload), "teacher SQL alone cannot certify the returned value");
            return;
        }
        let (_, wire) = execute_verified_driver_step(&mut driver, step.mode, &step.payload, None).unwrap();
        prior.push(EvidenceTurn::from_recorded(ObservedTurnStep::accepted(step.mode, &step.payload), &wire));
    }
    panic!("the incomplete, miss-free dispatch arm must seek clarification");
}


fn test_plan(family: &str, target: usize, style: portia_core::QwenTurnWireStyle) -> portia_sql::recipes::LoweredSqlCircuitPlan {
    use portia_core::{CheckpointCompatibilityKey, ComputeDtype, LayerAttentionKind};
    let topology = portia_compiler::ir::PlanTopologyWitness {
        compatibility: CheckpointCompatibilityKey::new(family, &"1".repeat(64), &"2".repeat(64), ComputeDtype::Float32, None).unwrap(),
        layer_attention_kinds: (0..(target + 1)).map(|i| if i % 4 == 3 { LayerAttentionKind::FullGqa } else { LayerAttentionKind::GatedDeltaNet }).collect(),
        tie_word_embeddings: false, passthrough_rotary_dim: 4,
        rmsnorm_convention: Default::default(), query_layout: Default::default(),
    };
    let tokenizer = portia_sql::recipes::load_sql_tokenizer(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/portia-sql/tests/fixtures/sql_recipe_tokenizer.json"),
    ).unwrap();
    portia_sql::recipes::elaborate_sql_scale_circuit_plan(&tokenizer, &topology, 1024, None, target, None, style).unwrap()
}
