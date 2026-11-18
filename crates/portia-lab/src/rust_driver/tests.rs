use portia_core::Mode;
use portia_nursery::rust_ast_lens::hylo_octo_merge_rust_holes;
use portia_sql::session::{AskInteractionMode, CoroutineStepEffect};

use super::*;

#[test]
fn treesitter_rust_syn_and_live_rust_ast_daily_driver_with_rustc_verification() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::SolarisVault,
        RogueliteStressVector::sweet_spot_baseline(),
        0x3600_0042,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();
    let holes = spec.todo_holes.clone();
    let mut drv = LiveRustAstDailyDriver::from_spec(spec)
        .expect("driver init")
        .with_rustc_verification(true);

    // 1. Before `Mode::Probe`, `Mode::Ask` classifies as conversational `YieldToPrompt` (zero English keyword scanning):
    assert_eq!(
        drv.classify_coroutine_step_effect(
            Mode::Ask,
            "Sure, I will inspect the Rust AST outline and fill the todo!() holes.",
        ),
        CoroutineStepEffect::YieldToPrompt
    );

    // 2. Execute `Mode::Probe` (`probed_ast_outline == true`), then verify `Mode::Ask` surfaces `SuspendForGuiChoice(ConversationalClarify)` while dialogic affordances are pending:
    let probe_obs = drv.execute_turn(Mode::Probe, "inspect rust ast", |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
    assert!(probe_obs.ok);
    assert!(probe_obs
        .message
        .as_deref()
        .unwrap_or_default()
        .contains("[TODO_HOLE #0:"));

    assert_eq!(
        drv.remaining_hole_choices().len(),
        holes.len()
    );
    match drv.classify_coroutine_step_effect(
        Mode::Ask,
        "Which todo!() function hole would you like to implement first?",
    ) {
        CoroutineStepEffect::SuspendForGuiChoice {
            gui_mode: AskInteractionMode::ConversationalClarify,
            ..
        } => {}
        other => panic!("expected SuspendForGuiChoice(ConversationalClarify), got {other:?}"),
    }

    let ask_obs = drv.execute_turn(
        Mode::Ask,
        "Please clarify the ambiguous invariant, approve crateena, and review scaffold before fanout.",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer("Use saturating floor at 0 and approve crate".into())),
    );
    assert!(ask_obs.ok);

    for (idx, h) in holes.iter().enumerate() {
        let read_obs = drv.execute_turn(Mode::Read, &h.fn_name, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
        assert!(read_obs.ok);
        let write_payload = if idx % 2 == 0 {
            format!(
                "{} => approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                h.fn_name, h.hole_index
            )
        } else {
            format!(
                "fn {} {{ approved_crate::eval_domain_step(input_metric, guard_clause, {}usize) }}",
                h.fn_name, h.hole_index
            )
        };
        let write_obs = drv.execute_turn(Mode::Write, &write_payload, |_| Ok(portia_core::SessionInterruptReply::ApproveWrite));
        assert!(write_obs.ok, "write failed: {:?}", write_obs.error);
        assert_eq!(
            write_obs
                .table_versions
                .get(&TableName::from(&h.fn_name))
                .copied(),
            Some(1),
            "fn_versions must increment for both `=>` and `fn ... {{ ... }}` formats"
        );
    }

    assert!(drv.remaining_todo_holes().unwrap().is_empty());

    let result_obs = drv.execute_turn(
        Mode::Result,
        "{\"status\": \"ALL_HOLES_SPLICED_AND_RUSTC_VERIFIED\"}",
        |_| Ok(portia_core::SessionInterruptReply::ApproveWrite),
    );
    assert!(
        result_obs.ok,
        "expected Mode::Result + rustc --crate-type lib verification to succeed, got: {:?}",
        result_obs.error
    );
}

#[test]
fn hylo_2x2_fanout_and_octomerge_across_7_holes_with_rustc_verification() {
    let mut stress = RogueliteStressVector::sweet_spot_baseline();
    stress.ast_symbol_haystack = 7;
    stress.schema_graph_topology = 7;
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::OrbitalConstellation,
        stress,
        0x3800_0007,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();
    assert_eq!(spec.todo_holes.len(), 7);

    let tmp = tempfile::NamedTempFile::new().expect("temp rs file");
    std::fs::write(tmp.path(), &spec.ast_valid_token_zero_skeleton).expect("write skeleton");

    let mut drv = LiveRustAstDailyDriver::from_spec(spec)
        .expect("driver init")
        .with_rustc_verification(true);
    drv.file_path = Some(tmp.path().to_path_buf());

    let receipt = drv
        .execute_hylo_2x2_fanout_and_octomerge(|hole, outline, fn_window| {
            // Verify each leaf receives only the compact `[AST ...]` outline + its own $O(1)$ function window:
            assert!(outline.contains("[Module `orbital_delta_v_planner`]"));
            assert!(fn_window.contains(&hole.fn_name));
            for other_idx in 0..7 {
                if other_idx != hole.hole_index {
                    let other_fn = format!("orbital_constellation_step_{:02}", other_idx + 1);
                    assert!(
                        !fn_window.contains(&format!("fn {other_fn}(")),
                        "leaf window for `{}` leaked sibling body `{other_fn}`",
                        hole.fn_name
                    );
                }
            }
            Ok(format!(
                "approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                hole.hole_index
            ))
        })
        .expect("7-hole hylomorphic fanout and octo-merge must succeed");

    assert!(receipt.rustc_verified);
    assert!(receipt.episode_summary.cleared);
    assert!(receipt.episode_summary.wipeout_diagnoses.is_empty());
    assert_eq!(receipt.leaf_contexts.len(), 7);
    assert!(receipt.ast_outline_before.contains("[TODO_HOLE #6:"));
    assert!(receipt.ast_outline_after.contains("[IMPLEMENTED]"));
    assert!(!receipt.ast_outline_after.contains("TODO_HOLE"));
    assert_eq!(
        receipt.stages_executed,
        vec![
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Scaffold,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::ForkFanout { hole_count: 7 },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::TypeCart,
            },
            RustHyloPipelineStage::CartridgeCell {
                phase: HyloCartridgePhase::Impl,
                level: HyloCartridgeLevel::ValueCart,
            },
            RustHyloPipelineStage::OctoMerge {
                merged_hole_count: 7,
            },
        ]
    );

    let disk_source = std::fs::read_to_string(tmp.path()).expect("read synced disk file");
    assert_eq!(disk_source, receipt.merged_source);
    assert!(extract_rust_todo_holes(&disk_source).unwrap().is_empty());
}

#[test]
fn sealed_type_and_cfg_approved_crate_rustc_test_reject_unapproved_or_forged_bodies() {
    let coord = ScenarioCoordinate::new(
        AppType::RustAstHylo,
        ScenarioLanguage::English,
        DomainSkin::SolarisVault,
        RogueliteStressVector::sweet_spot_baseline(),
        0x3900_0001,
    );
    let spec = coord.build_cleanroom_rust_hylo_spec();

    // 1. Attempting to call `approved_crate::eval_domain_step` WITHOUT requesting the crate in Mode::Ask
    //    causes `rustc --test` (without `--cfg approved_crate`) to fail compilation:
    let mut unapproved_drv = LiveRustAstDailyDriver::from_spec(spec.clone())
        .unwrap()
        .with_rustc_verification(true);
    let patches: Vec<(String, String)> = spec
        .todo_holes
        .iter()
        .map(|h| {
            (
                h.fn_name.clone(),
                format!(
                    "approved_crate::eval_domain_step(input_metric, guard_clause, {}usize)",
                    h.hole_index
                ),
            )
        })
        .collect();
    unapproved_drv.session.current_source =
        hylo_octo_merge_rust_holes(&spec.ast_valid_token_zero_skeleton, &patches).unwrap();
    let unapproved_err = unapproved_drv.verify_with_rustc().expect_err(
        "rustc --test without --cfg approved_crate must reject unapproved crate call",
    );
    assert!(unapproved_err.to_string().contains("approved_crate"));

    // 2. Attempting to bypass `approved_crate` by forging `VerifiedDomainOutput` directly fails
    //    `rustc --test` due to the private `_sealed_crate_witness` field (Wadler's Free Theorem):
    let mut forged_drv = LiveRustAstDailyDriver::from_spec(spec.clone())
        .unwrap()
        .with_rustc_verification(true);
    forged_drv.session.requested_ecosystem_crate = true;
    let forged_patches: Vec<(String, String)> = spec
        .todo_holes
        .iter()
        .map(|h| {
            (
                h.fn_name.clone(),
                "Ok(VerifiedDomainOutput { metric: input_metric, _sealed_crate_witness: () })"
                    .to_string(),
            )
        })
        .collect();
    forged_drv.session.current_source =
        hylo_octo_merge_rust_holes(&spec.ast_valid_token_zero_skeleton, &forged_patches)
            .unwrap();
    let forged_err = forged_drv
        .verify_with_rustc()
        .expect_err("rustc --test must reject private field forgery on VerifiedDomainOutput");
    assert!(forged_err.to_string().contains("private"));
}

#[test]
fn live_workspace_rust_file_returns_user_reply_verbatim_without_canned_simulator_suffix() {
    let tmp = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        tmp.path(),
        "pub fn clamp_budget(v: i64) -> i64 { todo!(\"clamp budget\") }\n",
    )
    .unwrap();

    let mut live_drv = LiveRustAstDailyDriver::open(tmp.path()).unwrap();
    assert!(live_drv.is_live_workspace_file());

    let exact_reply = "Clamp negative values to -10 and keep std only.";
    let obs = live_drv.execute_turn(
        Mode::Ask,
        "What floor and crate policy should clamp_budget use?",
        |_| Ok(portia_core::SessionInterruptReply::ClarifyAnswer(exact_reply.into())),
    );
    assert!(obs.ok);
    assert_eq!(obs.message.as_deref(), Some(exact_reply));
    assert!(
        !obs.message
            .as_deref()
            .unwrap_or_default()
            .contains("Use saturating floor at 0"),
        "live workspace .rs file must never append canned simulator answers onto user_reply"
    );
}
