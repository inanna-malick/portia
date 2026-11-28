use super::*;

#[test]
fn pass3_pacing_extinctions_blind_grammar_and_calibration_parity() {
    use portia_nursery::procedural_sql::{
        inhabited_tasks_for_room, render_chitchat_exchange, AbstainTrapKind, ActorChannelCard,
        DiagnosticReadStyle, DmlOperationKind, FloorRelic, NodeWorldState, NurseryAct,
        QuotingStyle, ReadSelectShape, ScenarioLanguage, SchemaVisibility, SelfRepairKind,
        SessionAccessMode, TurnHazardCard, VetoedDeleteSpec, WarmFollowupKind, WriteApprovalPolicy,
        XHardFlavor,
    };
    use std::collections::BTreeMap;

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

    // 2. Explicit `--blind-schema` (`Some(BlindDomainConcepts)`) never draws `OpaqueGibberish` and
    //    never overrides `BlindDomainConcepts` back to `NamedIdentifiers` (`220/220` nodes):
    let blind_portfolio =
        build_three_act_eval_portfolio(0xB114_2026, Some(SchemaVisibility::BlindDomainConcepts));
    assert_eq!(
        blind_portfolio.iter().map(|t| t.nodes.len()).sum::<usize>(),
        220
    );
    for tree in &blind_portfolio {
        assert_ne!(tree.world.spec.quoting, QuotingStyle::OpaqueGibberish);
        for node in &tree.nodes {
            assert!(node.is_blind_schema());
            let low = node.user_prompt.to_lowercase();
            match node.language() {
                ScenarioLanguage::French => {
                    for bad in [" de le ", " de les ", " à le ", " à les "] {
                        assert!(!low.contains(bad), "uncontracted FR `{bad}`: {}", node.user_prompt);
                    }
                }
                ScenarioLanguage::Spanish => {
                    for bad in [" de el ", " a el "] {
                        assert!(!low.contains(bad), "uncontracted ES `{bad}`: {}", node.user_prompt);
                    }
                }
                ScenarioLanguage::German => {
                    for bad in ["aktualisieren sie der ", "löschen sie aus die "] {
                        assert!(!low.contains(bad), "wrong DE case `{bad}`: {}", node.user_prompt);
                    }
                }
                ScenarioLanguage::Chinese | ScenarioLanguage::Japanese => {
                    let chars: Vec<char> = node.user_prompt.chars().collect();
                    for w in chars.windows(3) {
                        let is_cjk = |c: char| matches!(u32::from(c), 0x3040..=0x30FF | 0x4E00..=0x9FFF);
                        assert!(
                            !(w[1] == ' ' && is_cjk(w[0]) && is_cjk(w[2])),
                            "intra-sentence CJK ASCII space in: {}",
                            node.user_prompt
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Multi-seed 220-node 3-Act portfolio pacing, zero extinctions, ReadOnly trap gating, & XHard balance:
    let mut saw_main_revise = false;
    let mut saw_xhard_revise = false;
    let extra_portfolio = build_three_act_eval_portfolio(0xCA7E_5EED_u64, None);
    for portfolio in [shared_eval_portfolio(), extra_portfolio.as_slice()] {
        assert_eq!(portfolio.iter().map(|t| t.nodes.len()).sum::<usize>(), 220);

        let mut early_reads = 0usize;
        let mut early_writes = 0usize;
        let mut early_en = 0usize;
        let mut early_non_en: BTreeMap<ScenarioLanguage, usize> = BTreeMap::new();
        let mut early_point = 0usize;
        let mut early_post_verify = 0usize;
        let mut early_pronoun = 0usize;

        let mut main_actors: BTreeSet<ActorChannelCard> = BTreeSet::new();
        let mut main_single_upd = 0usize;
        let mut main_nullable_trap = 0usize;
        let mut main_veto = 0usize;

        let mut xhard_sessions = 0usize;
        let mut xhard_en = 0usize;
        let mut xhard_actor_nodes: BTreeMap<ActorChannelCard, usize> = BTreeMap::new();
        let mut xhard_plain_or_lower_sessions = 0usize;
        let mut xhard_veto = 0usize;
        let mut cursed_ro_sessions = 0usize;
        let mut dungeon_ro_sessions = 0usize;

        let mut global_three_table = 0usize;
        let mut global_comp_upd = 0usize;
        let mut global_single_upd = 0usize;
        let mut global_revise = 0usize;
        let mut global_nullable_trap = 0usize;
        let mut global_soft_archive = 0usize;
        let mut global_chitchat = 0usize;

        for tree in portfolio {
            let init_ro = inhabited_tasks_for_room(
                &tree.world,
                SessionAccessMode::ReadOnly,
                &NodeWorldState::initial(&tree.world),
            );
            for t in &init_ro {
                if let BranchTaskKind::ConstraintOrMissingAbstain(trap) = t {
                    assert_eq!(
                        *trap,
                        AbstainTrapKind::ReadOnlySessionMutation,
                        "ReadOnly room inhabited write-only trap {trap:?}"
                    );
                }
            }

            for node in &tree.nodes {
                if node.task_kind.is_chitchat() {
                    assert_eq!(node.depth(), 0, "Chitchat must stay at depth == 0 in Eval");
                    global_chitchat += 1;
                }
                if node.session.access_mode.is_read_only() {
                    if let BranchTaskKind::ConstraintOrMissingAbstain(trap) = node.task_kind {
                        assert_eq!(trap, AbstainTrapKind::ReadOnlySessionMutation);
                    }
                    assert!(!matches!(node.task_kind, BranchTaskKind::CommitDml { .. }));
                }

                // Hazard conflict & actor/task gate checks:
                for (i, &h1) in node.turn_hazards.iter().enumerate() {
                    for &h2 in &node.turn_hazards[i + 1..] {
                        assert!(!h1.conflicts_with(h2), "conflicting hazards {h1:?} + {h2:?}");
                    }
                    if h1 == TurnHazardCard::ExecOneLiner {
                        assert!(
                            !node.session.actor.actor_traits.contains(&ActorChannelCard::PoliteHedger)
                        );
                    }
                    if h1 == TurnHazardCard::SpreadsheetFormulaAnalogy {
                        assert!(!matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                op: DmlOperationKind::UnreferencedDelete
                                    | DmlOperationKind::NullDriftDelete
                                    | DmlOperationKind::RetireVoidedZeroLeafLedger,
                                ..
                            } | BranchTaskKind::ConstraintOrMissingAbstain(
                                AbstainTrapKind::FkRestrictChildExists
                            )
                        ));
                    }
                }
                if node
                    .session
                    .actor
                    .actor_traits
                    .contains(&ActorChannelCard::HostileSlackCrossTalk)
                {
                    assert!(!node.session.actor.actor_traits.contains(&ActorChannelCard::TerseCli));
                }

                // Global extinction counters:
                if node.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::ThreeTableJoin) {
                    global_three_table += 1;
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::CompositeTwoKeyUpdate,
                        ..
                    }
                ) {
                    global_comp_upd += 1;
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::SingleKeyUpdate,
                        ..
                    }
                ) {
                    global_single_upd += 1;
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        op: DmlOperationKind::SoftArchive,
                        ..
                    }
                ) {
                    global_soft_archive += 1;
                    if let NodeOracleSpec::CommitWrite { pre_write_tables, .. } = &node.oracle {
                        let audit_tbl = &tree.world.audit().unwrap().audit_table;
                        assert!(
                            !pre_write_tables.mandatory().any(|t| t == audit_tbl)
                                && !pre_write_tables.ideal().any(|t| t == audit_tbl),
                            "SoftArchive must not require reading audit_table beforehand"
                        );
                    }
                }
                if matches!(
                    node.task_kind,
                    BranchTaskKind::CommitDml {
                        approval: WriteApprovalPolicy::Revise { .. },
                        ..
                    }
                ) {
                    global_revise += 1;
                    if tree.act == NurseryAct::MainGame {
                        saw_main_revise = true;
                    } else if matches!(tree.act, NurseryAct::XHard(_)) {
                        saw_xhard_revise = true;
                    }
                }
                if node.floor_relics.contains(&FloorRelic::NullableTrap) {
                    global_nullable_trap += 1;
                }

                match tree.act {
                    NurseryAct::EarlyGame => {
                        if node.language() == ScenarioLanguage::English {
                            early_en += 1;
                        } else {
                            *early_non_en.entry(node.language()).or_default() += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::ReadSelect(_)
                                | BranchTaskKind::WarmFollowup(
                                    WarmFollowupKind::PostMutationVerifyRead
                                        | WarmFollowupKind::WarmJoinSecondTable
                                )
                        ) {
                            early_reads += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml { .. }
                                | BranchTaskKind::WarmFollowup(
                                    WarmFollowupKind::AnaphoricUpdate
                                        | WarmFollowupKind::PivotUpdateAfterBlockedDelete
                                )
                        ) {
                            early_writes += 1;
                        }
                        if node.task_kind == BranchTaskKind::ReadSelect(ReadSelectShape::Point) {
                            early_point += 1;
                        }
                        if node.task_kind
                            == BranchTaskKind::WarmFollowup(WarmFollowupKind::PostMutationVerifyRead)
                        {
                            early_post_verify += 1;
                        }
                        if node.turn_hazards.contains(&TurnHazardCard::SimplePronounFollowup) {
                            early_pronoun += 1;
                        }
                    }
                    NurseryAct::MainGame => {
                        for &a in &node.session.actor.actor_traits {
                            main_actors.insert(a);
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                op: DmlOperationKind::SingleKeyUpdate,
                                ..
                            }
                        ) {
                            main_single_upd += 1;
                        }
                        if node.floor_relics.contains(&FloorRelic::NullableTrap) {
                            main_nullable_trap += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                approval: WriteApprovalPolicy::Veto,
                                ..
                            }
                        ) {
                            main_veto += 1;
                        }
                    }
                    NurseryAct::XHard(flavor) => {
                        if node.depth() == 0 {
                            xhard_sessions += 1;
                            if node
                                .session
                                .actor
                                .actor_traits
                                .iter()
                                .all(|c| c.min_act().tier_rank() <= 1)
                            {
                                xhard_plain_or_lower_sessions += 1;
                            }
                            if node.session.access_mode.is_read_only() {
                                match flavor {
                                    XHardFlavor::CursedEnterprise => cursed_ro_sessions += 1,
                                    XHardFlavor::MechanicalDungeon => dungeon_ro_sessions += 1,
                                }
                            }
                        }
                        if node.language() == ScenarioLanguage::English {
                            xhard_en += 1;
                        }
                        for &a in &node.session.actor.actor_traits {
                            *xhard_actor_nodes.entry(a).or_default() += 1;
                        }
                        if matches!(
                            node.task_kind,
                            BranchTaskKind::CommitDml {
                                approval: WriteApprovalPolicy::Veto,
                                ..
                            }
                        ) {
                            xhard_veto += 1;
                        }
                        if flavor == XHardFlavor::MechanicalDungeon {
                            assert!(
                                !node
                                    .session
                                    .actor
                                    .actor_traits
                                    .contains(&ActorChannelCard::HostileSlackCrossTalk)
                            );
                            assert!(
                                !node
                                    .session
                                    .actor
                                    .actor_traits
                                    .contains(&ActorChannelCard::PastedSlackThread)
                            );
                            assert!(!node
                                .floor_relics
                                .contains(&FloorRelic::LegacyDeprecatedColCruft));
                        }
                    }
                }
            }
        }

        // Act I (`EarlyGame`) targets:
        assert_eq!(early_en, 56, "EarlyGame must keep 56/80 = 70.0% English");
        assert_eq!(early_non_en.len(), 7);
        for (&lang, &cnt) in &early_non_en {
            assert!(
                (2..=4).contains(&cnt),
                "EarlyGame {lang:?} got {cnt} nodes (must not be stuck on a 1-node leaf)"
            );
        }
        assert!(
            (30..=42).contains(&early_reads),
            "EarlyGame clean reads out of ~40-48% band: {early_reads}/80"
        );
        assert!(
            (19..=30).contains(&early_writes),
            "EarlyGame writes out of ~28-34% band: {early_writes}/80"
        );
        assert!(early_point >= 2, "EarlyGame Point read under-represented: {early_point}");
        assert!(
            early_post_verify >= 2,
            "EarlyGame PostMutationVerifyRead under-represented: {early_post_verify}"
        );
        assert!(
            early_pronoun >= 1,
            "EarlyGame SimplePronounFollowup extinct: {early_pronoun}"
        );

        // Act II (`MainGame`) & global `0/220 -> >= 2` targets:
        for req in ActorChannelCard::MAIN_POOL {
            assert!(
                main_actors.contains(&req),
                "MainGame missing MAIN_POOL actor trait {req:?}"
            );
        }
        assert!(main_single_upd >= 1);
        assert!(main_nullable_trap >= 1, "MainGame NullableTrap extinct");
        assert!(main_veto >= 1);
        assert!(global_three_table >= 2, "ThreeTableJoin < 2: {global_three_table}");
        assert!(global_comp_upd >= 2, "CompositeTwoKeyUpdate < 2: {global_comp_upd}");
        assert!(global_single_upd >= 2, "SingleKeyUpdate < 2: {global_single_upd}");
        assert!(global_revise >= 2, "Revise < 2: {global_revise}");
        assert!(global_nullable_trap >= 2, "NullableTrap < 2: {global_nullable_trap}");
        assert!(global_soft_archive >= 2, "SoftArchive < 2: {global_soft_archive}");
        assert!(global_chitchat >= 2, "Chitchat < 2: {global_chitchat}");

        // Act III (`XHard` `20` sessions across `60` nodes):
        assert_eq!(xhard_sessions, 20);
        assert!(
            (40..=44).contains(&xhard_en),
            "XHard English ~70% expected, got {xhard_en}/60"
        );
        assert_eq!((cursed_ro_sessions, dungeon_ro_sessions), (1, 1));
        assert!(
            xhard_plain_or_lower_sessions >= 6,
            "expected >= 30% plain/MAIN_POOL XHard sessions, got {xhard_plain_or_lower_sessions}/20"
        );
        for (&card, &cnt) in &xhard_actor_nodes {
            assert!(
                cnt <= 18,
                "XHard actor card {card:?} exceeded 30% ({cnt}/60)"
            );
        }
        assert!(xhard_veto >= 1);
    }
    assert!(saw_main_revise && saw_xhard_revise, "expected Revise in both MainGame and XHard");

    // 4. Calibration corpus parity (`18/18` ReadSelectShapes, NullDriftDelete Veto->PostVeto,
    //    ResolveClusterUpdate WideSelectStar + Blind, warm d=1 ReadOnly, 0 blind on Early/Dungeon):
    let cal = shared_calibration_24();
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
