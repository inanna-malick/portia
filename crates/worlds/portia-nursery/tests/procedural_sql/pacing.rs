use super::*;

#[test]
fn pass3_pacing_extinctions_blind_grammar_and_calibration_parity() {
    use portia_nursery::procedural_sql::{render_chitchat_exchange, AbstainTrapKind, DiagnosticReadStyle, NurseryAct, ReadSelectShape, ScenarioLanguage, SelfRepairKind, VetoedDeleteSpec, WarmFollowupKind, XHardFlavor};

    // 1. Chitchat prompts across all 8 languages must be genuine `?`/`？` questions (`0` "Quick status ping"):
    for lang in ScenarioLanguage::ALL {
        for variant in 0..8 {
            for warm in [false, true] {
                let (q, _) = render_chitchat_exchange(lang, "fleet shipment", warm, variant);
                assert!(
                    q.contains('?') || q.contains('？'),
                    "chitchat prompt missing question mark ({lang:?}, v={variant}, warm={warm}): {q}"
                );
                assert!(!q.to_ascii_lowercase().contains("quick status ping"));
            }
        }
    }

    ensure_shared_portfolio_audited();
    // 4. Calibration corpus parity (`18/18` ReadSelectShapes, NullDriftDelete Veto->PostVeto,
    //    ResolveClusterUpdate WideSelectStar + Blind, warm d=1 ReadOnly, 0 blind on Early/Dungeon):
    let cal = explicit_classic_fanout();
    let mut cal_reads = BTreeSet::new();
    let mut saw_null_drift_post_veto = false;
    let mut saw_cluster_star = false;
    let mut saw_cluster_blind = false;
    let mut saw_warm_ro_read = false;
    let mut saw_warm_ro_r7c = false;
    let mut saw_non_en_self_repair = false;
    let mut saw_non_en_warm_r0 = false;

    for tree in cal {
        for node in &tree.nodes {
            if matches!(
                tree.act,
                NurseryAct::EarlyGame | NurseryAct::XHard(XHardFlavor::MechanicalDungeon)
            ) {
                assert!(!node.is_blind_schema(), "blind leak on {:?}", tree.act);
            }
            if let BranchTaskKind::ReadSelect(s) = node.task_kind {
                cal_reads.insert(s);
                if node.depth() >= 1 && node.session.access_mode.is_read_only() {
                    saw_warm_ro_read = true;
                }
            }
            if node.depth() >= 1
                && node.session.access_mode.is_read_only()
                && node.task_kind
                    == BranchTaskKind::ConstraintOrMissingAbstain(
                        AbstainTrapKind::ReadOnlySessionMutation,
                    )
            {
                saw_warm_ro_r7c = true;
            }
            if node.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete)
                && matches!(
                    node.transition.entering.memory.last_vetoed_delete,
                    Some(VetoedDeleteSpec::NullDriftBatch)
                )
            {
                saw_null_drift_post_veto = true;
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(_))
            ) {
                if node.diagnostic_style == DiagnosticReadStyle::WideSelectStar {
                    saw_cluster_star = true;
                }
                if node.is_blind_schema() {
                    saw_cluster_blind = true;
                }
            }
            if matches!(
                node.task_kind,
                BranchTaskKind::SqlErrorSelfRepair(
                    SelfRepairKind::ReadErrorThenRepair | SelfRepairKind::WriteErrorThenRepair
                )
            ) && node.language() != ScenarioLanguage::English
            {
                saw_non_en_self_repair = true;
            }
            if node.depth() >= 1
                && node.task_kind.is_chitchat()
                && node.language() != ScenarioLanguage::English
            {
                saw_non_en_warm_r0 = true;
            }
        }
    }
    assert_eq!(cal_reads, BTreeSet::from(ReadSelectShape::ALL));
    assert!(saw_null_drift_post_veto);
    assert!(saw_cluster_star && saw_cluster_blind);
    assert!(saw_warm_ro_read && saw_warm_ro_r7c);
    assert!(saw_non_en_self_repair && saw_non_en_warm_r0);
}
