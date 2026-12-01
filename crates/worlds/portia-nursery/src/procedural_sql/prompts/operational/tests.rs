use super::*;
use crate::procedural_sql::{
    tasks::causal, BranchNodeCoord, CausalWorldState, DispatchFrontier, NodeWorldState,
    SessionEnvelope, SqlPromptLexemeScanner,
};
use std::collections::BTreeSet;

fn projections() -> Vec<DbProjectionOp> {
    let mut projections = Vec::new();
    for flag in [false, true] {
        for frontier in [
            DispatchFrontier::ShiftComplete,
            DispatchFrontier::IngestLagging,
        ] {
            projections.push(DbProjectionOp::Dispatch {
                frontier,
                observed_miss: flag,
            });
        }
        projections.extend([
            DbProjectionOp::Billing {
                retained_history: flag,
            },
            DbProjectionOp::Cohort {
                unfinished_jobs: flag,
            },
            DbProjectionOp::CohortRollup {
                window_scoped_cap: flag,
            },
            DbProjectionOp::Rollup { retry_fanout: flag, period_closed: false },
            DbProjectionOp::Workspace { open_invoice: flag, staging_failure: false },
        ]);
    }
    projections.extend(
        [
            ReceiptEvidence::LinkedPosted,
            ReceiptEvidence::LinkedMissing,
            ReceiptEvidence::UnlinkedMovement,
            ReceiptEvidence::OffDatabase,
        ]
        .map(|evidence| DbProjectionOp::Receiving { evidence }),
    );
    projections
}

fn operational_node(world: &ProceduralSqlWorld, beat: StoryBeat) -> ScenarioBranchNode {
    let depth = StoryBeat::ALL
        .iter()
        .position(|candidate| *candidate == beat)
        .unwrap();
    let coord = BranchNodeCoord {
        node_id: depth,
        parent_node_id: depth.checked_sub(1),
        depth,
        branch_slot: 0,
    };
    let session = SessionEnvelope::default();
    let entering = NodeWorldState::default();
    match world.operational().unwrap().state.projection {
        DbProjectionOp::Transfer { .. } => unreachable!("fixed English transfer sources are outside the multilingual synthetic decks"),
        DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            causal::tracers::node(world, beat, coord, &session, &entering)
        }
        _ => causal::domains::node(world, beat, coord, &session, &entering),
    }
}

#[test]
fn observed_dispatch_handoff_commissions_only_the_callback_count() {
    use crate::procedural_sql::NodeOracleSpec;
    use InteractionChannel::{HumanColleague, SubagentIpc};
    use OperationalPromptFlavor::Plain;
    let observations = [
        "Our earlier check found a missed departure at ",
        "上次核查发现有班次漏发。",
        "En la revisión anterior detectamos una salida perdida.",
        "先ほどの確認で、出発できなかった便が見つかりました。",
        "Предыдущая проверка выявила пропущенный рейс.",
        "Bei der letzten Prüfung ist eine ausgefallene Fahrt aufgefallen.",
        "Le contrôle précédent a relevé un départ manqué.",
        "Pemeriksaan sebelumnya menemukan keberangkatan yang terlewat.",
    ];
    for frontier in [DispatchFrontier::ShiftComplete, DispatchFrontier::IngestLagging] {
        let state = CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Dispatch { frontier, observed_miss: true },
            operational_rows: 25.try_into().unwrap(),
        };
        let world = ProceduralSqlWorld::from_causal(WorldPartition::CalibrationTrain, 841, state);
        let node = operational_node(&world, StoryBeat::Resolution);
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else { panic!("closing handoff requires a read") };
        assert!(reference_sql.contains("COUNT(DISTINCT"));
        for lang in ScenarioLanguage::ALL {
            for channel in [HumanColleague, SubagentIpc] {
                let prompt = render_operational_request(&world, &node, channel, lang, Plain).unwrap().user_prompt;
                let observation = if channel == SubagentIpc { "The earlier check found a missed departure." } else { observations[lang.index()] };
                assert!(prompt.starts_with(observation), "{channel:?} {lang:?}: {prompt}");
                assert!(prompt.ends_with(['?', '？']), "{prompt}");
                if channel == SubagentIpc || lang == ScenarioLanguage::English {
                    assert!(prompt.contains("need a callback"), "{prompt}");
                }
            }
        }
    }
}

#[test]
fn operational_commission_variants_preserve_public_scope_and_forks() {
    use InteractionChannel::{HumanColleague, SubagentIpc};
    use OperationalPromptFlavor::{Plain, ShiftHandoff};

    for partition in WorldPartition::ALL {
        let mut public_twins = std::collections::HashMap::new();
        let mut value_errors = BTreeSet::new();
        for projection in projections() {
            let world = ProceduralSqlWorld::from_causal(partition, 841, CausalWorldState {
                projection, disturbances: Default::default(), operational_rows: 25.try_into().unwrap(),
            });
            let inventory = world.identifier_inventory().all_identifiers_lower();
            for beat in StoryBeat::ALL {
                let base = operational_node(&world, beat);
                let channels = ScenarioLanguage::ALL.map(|l| (HumanColleague, l));
                for (channel, lang) in channels.into_iter().chain([(SubagentIpc, ScenarioLanguage::English)]) {
                    let mut node = base.clone();
                    node.session.actor.language = lang;
                    node.session.channel = channel;
                    for flavor in [Plain, ShiftHandoff] {
                        if channel.is_subagent() && flavor == ShiftHandoff { continue; }
                        let p = render_operational_request(&world, &base, channel, lang, flavor).unwrap();
                        node.user_prompt = p.user_prompt;
                        node.prompt_contract = p.prompt_contract;
                        let forms = operational_commission_variants(&world, &node, None).unwrap();
                        assert_eq!(forms[0], node.user_prompt);
                        assert!((6..=8).contains(&forms.len()));
                        assert_eq!(forms.iter().collect::<BTreeSet<_>>().len(), forms.len());
                        if channel.is_subagent() {
                            assert_eq!(forms.len(), 7);
                            assert!(forms[1..].iter().all(|body| !body.ends_with('?')));
                        }
                        for form in &forms {
                            if let Err(e) = SqlPromptLexemeScanner::verify_authored_surface_values(&node.user_prompt, form) {
                                value_errors.insert(format!("{lang:?} {projection:?} {beat:?}: {e}"));
                            }
                            SqlPromptLexemeScanner::verify_prompt_contract(&node.prompt_contract, form)
                                .unwrap_or_else(|e| panic!("{lang:?} {projection:?} {beat:?} {form}: {e}"));
                            let leaked = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                                form, &inventory, &BTreeSet::new());
                            assert!(leaked.is_empty(), "{lang:?} {projection:?} {beat:?} {form} leaked {leaked:?}");
                        }
                        let key = (channel, beat, lang, node.user_prompt.clone());
                        if let Some(peer) = public_twins.insert(key, forms.clone()) {
                            assert_eq!(forms, peer, "same public request across different physical worlds");
                        }
                    }
                    node.user_prompt.push_str(" Assume the records prove that already.");
                    node.canonical_spec = Some(node.user_prompt.clone());
                    assert!(operational_commission_variants(&world, &node, None).is_err());
                }
            }
        }
        assert!(value_errors.is_empty(), "{partition:?} {value_errors:#?}");
    }
}

#[test]
fn governance_alternatives_use_the_personas_address_including_the_audit_condition() {
    use crate::procedural_sql::{AddressForm, OperationalDisturbances, PersonaCard};
    let projection = DbProjectionOp::Rollup { retry_fanout: true, period_closed: false };
    let state = CausalWorldState { projection, disturbances: OperationalDisturbances::from_stratum(63).for_projection(projection),
        operational_rows: 155u16.try_into().unwrap() };
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 45, state);
    for (lang, familiar, formal) in [
        (ScenarioLanguage::Spanish, "incluye el número", "incluya el número"),
        (ScenarioLanguage::Russian, "приведи число", "приведите число"),
        (ScenarioLanguage::German, "Gib bei", "Geben Sie bei"),
        (ScenarioLanguage::French, "indique aussi", "indiquez aussi"),
    ] {
        let mut node = operational_node(&world, StoryBeat::Complication);
        apply_operational_node_overlay(&world, &mut node, InteractionChannel::HumanColleague, lang, Default::default()).unwrap();
        for card in PersonaCard::ALL {
            let form = card.address_form();
            let (wanted, excluded) = if form == AddressForm::Familiar { (familiar, formal) } else { (formal, familiar) };
            let variants = operational_commission_variants(&world, &node, Some(form)).unwrap();
            assert_eq!(variants.first(), Some(&node.user_prompt));
            for body in &variants[1..] {
                assert!(body.contains(wanted) && !body.contains(excluded), "{card:?} {lang:?}: {body}");
            }
        }
    }
}

#[test]
fn operational_twins_preserve_every_contract_across_languages_and_projection_branches() {
    use InteractionChannel::{HumanColleague, SubagentIpc};
    use OperationalPromptFlavor::{Plain, ShiftHandoff};

    for (partition, seed) in WorldPartition::ALL.into_iter().flat_map(|p| [841, 1097, 1353].map(|seed| (p, seed))) {
        let mut blind_twins = std::collections::HashMap::new();
        for projection in projections() {
            let state = CausalWorldState {
                disturbances: Default::default(),
                projection,
                operational_rows: 25.try_into().unwrap(),
            };
            let world = ProceduralSqlWorld::from_causal(partition, seed, state);
            let inventory = world.identifier_inventory().all_identifiers_lower();
            for beat in StoryBeat::ALL {
                let node = operational_node(&world, beat);
                let ipc = render_operational_request(
                    &world,
                    &node,
                    SubagentIpc,
                    ScenarioLanguage::English,
                    Plain,
                )
                .unwrap();
                let canonical = node.canonical_spec.as_deref().unwrap();
                assert_eq!(ipc.canonical_spec, canonical);
                SqlPromptLexemeScanner::verify_prompt_contract(&ipc.prompt_contract, canonical)
                    .unwrap_or_else(|err| {
                        panic!("{projection:?} {beat:?} canonical {canonical}: {err}")
                    });
                let mut translations = BTreeSet::new();
                for lang in ScenarioLanguage::ALL {
                    let plain =
                        render_operational_request(&world, &node, HumanColleague, lang, Plain)
                            .unwrap();
                    assert!(
                        translations.insert(plain.user_prompt.clone()),
                        "{projection:?} {beat:?}: duplicate translation for {lang:?}"
                    );
                    // Before the evidence has been read or the counterparty has clarified,
                    // indistinguishable business requests must have identical surfaces.
                    if beat != StoryBeat::Resolution {
                        let key = (std::mem::discriminant(&projection), beat, lang);
                        if let Some(peer) = blind_twins.insert(key, plain.clone()) {
                            assert_eq!(plain, peer, "hidden projection affected {lang:?} {beat:?}");
                        }
                    }
                    for flavor in [Plain, ShiftHandoff] {
                        let human =
                            render_operational_request(&world, &node, HumanColleague, lang, flavor)
                                .unwrap();
                        assert_eq!(human.prompt_contract, ipc.prompt_contract);
                        assert_eq!(human.canonical_spec, canonical);
                        assert!(human.user_prompt.contains(&plain.user_prompt));
                        SqlPromptLexemeScanner::verify_prompt_contract(
                            &human.prompt_contract,
                            &human.user_prompt,
                        )
                        .unwrap_or_else(|err| {
                            panic!(
                                "{projection:?} {beat:?} {lang:?} {}: {err}",
                                human.user_prompt
                            )
                        });
                        let leaked = SqlPromptLexemeScanner::find_undisclosed_blind_identifiers(
                            &human.user_prompt,
                            &inventory,
                            &BTreeSet::new(),
                        );
                        assert!(
                            leaked.is_empty(),
                            "{lang:?} {projection:?} {beat:?} leaked {leaked:?}"
                        );
                        let mut localized = node.clone();
                        localized.user_prompt = human.user_prompt;
                        localized.canonical_spec = Some(human.canonical_spec);
                        localized.prompt_contract = human.prompt_contract;
                        let twin = render_operational_request(
                            &world,
                            &localized,
                            SubagentIpc,
                            lang,
                            flavor,
                        )
                        .unwrap();
                        assert_eq!(twin, ipc);
                    }
                }
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &ipc.prompt_contract,
                    &ipc.user_prompt,
                )
                .unwrap();
            }
        }
    }
}

#[test]
fn spanish_runtime_clarification_needs_the_displayed_cohort_evidence() {
    use crate::procedural_sql::{
        assess_causal_ask, open_node_pre_state_backend, CausalAskAssessment, EvidenceTurn,
        ObservedTurnStep,
    };
    let world = ProceduralSqlWorld::from_causal(
        WorldPartition::CalibrationTrain,
        841,
        CausalWorldState {
            disturbances: Default::default(),
            projection: DbProjectionOp::Cohort {
                unfinished_jobs: true,
            },
            operational_rows: 25.try_into().unwrap(),
        },
    );
    let mut node = operational_node(&world, StoryBeat::Complication);
    apply_operational_node_overlay(
        &world,
        &mut node,
        InteractionChannel::HumanColleague,
        ScenarioLanguage::Spanish,
        OperationalPromptFlavor::Plain,
    )
    .unwrap();
    let ask = "¿Devuelvo el límite inferior mientras siguen en curso?";
    let rule = node
        .scenario
        .as_ref()
        .unwrap()
        .ask_grounding
        .as_ref()
        .unwrap();
    assert!(!rule.accepted_questions.iter().any(|form| form == ask));
    assert!(!rule.otherwise_reply.as_ref().unwrap().contains("1392"));
    let db = open_node_pre_state_backend(&world, &node).unwrap();
    let assess = |prefix: &[EvidenceTurn], q| assess_causal_ask(&db, &node, &[], prefix, q);
    assert_eq!(assess(&[], ask), CausalAskAssessment::ProbeFirst);
    let mut driver = world.open_session_driver(false, false, &[]).unwrap();
    driver.mark_all_tables_probed().unwrap();
    let mut observed = Vec::new();
    for sql in &rule.required_reads {
        let read = driver.execute_turn(portia_core::Mode::Read, sql, |_| unreachable!());
        assert!(read.ok, "{:?}", read.error);
        let wire = portia_sql::session::format_observation_wire_chunk(&read).unwrap();
        observed.push(EvidenceTurn::from_recorded(
            ObservedTurnStep::accepted(portia_core::Mode::Read, sql),
            &wire,
        ));
    }
    assert_eq!(
        assess(&observed, ask),
        CausalAskAssessment::UnvettedClarification
    );
    let cited = rule
        .accepted_questions
        .iter()
        .find(|q| q.starts_with("Siguen en curso"))
        .unwrap();
    assert_eq!(assess(&observed, cited), CausalAskAssessment::Required);
    assert_ne!(assess(&observed, "Floor?"), CausalAskAssessment::Required);
}

#[test]
fn dialogue_projection_preserves_physical_evidence_and_resets_ipc() {
    for projection in projections() {
        let world = ProceduralSqlWorld::from_causal(
            WorldPartition::CalibrationTrain,
            841,
            CausalWorldState {
                disturbances: Default::default(),
                projection,
                operational_rows: 25.try_into().unwrap(),
            },
        );
        for beat in StoryBeat::ALL {
            let node = operational_node(&world, beat);
            let mut baseline = node.clone();
            apply_operational_node_overlay(
                &world,
                &mut baseline,
                InteractionChannel::SubagentIpc,
                ScenarioLanguage::English,
                OperationalPromptFlavor::Plain,
            )
            .unwrap();
            for lang in ScenarioLanguage::ALL {
                let mut human = node.clone();
                apply_operational_node_overlay(
                    &world,
                    &mut human,
                    InteractionChannel::HumanColleague,
                    lang,
                    OperationalPromptFlavor::ShiftHandoff,
                )
                .unwrap();
                let scenario = human.scenario.as_ref().unwrap();
                let original = node.scenario.as_ref().unwrap();
                assert_eq!(human.oracle, node.oracle);
                assert_eq!(human.transition, node.transition);
                assert_eq!(scenario.evidence_sql, original.evidence_sql);
                assert_eq!(scenario.bound, original.bound);
                if let Some(rule) = &scenario.ask_grounding {
                    let source = original.ask_grounding.as_ref().unwrap();
                    assert_eq!(rule.required_reads, source.required_reads);
                    assert_eq!(rule.facts, source.facts);
                    assert_eq!(rule.required_citations, source.required_citations);
                }
                apply_operational_node_overlay(
                    &world,
                    &mut human,
                    InteractionChannel::SubagentIpc,
                    lang,
                    OperationalPromptFlavor::ShiftHandoff,
                )
                .unwrap();
                assert_eq!(
                    serde_json::to_value(human).unwrap(),
                    serde_json::to_value(&baseline).unwrap(),
                    "{projection:?} {beat:?} {lang:?}"
                );
            }
        }
    }
}

#[test]
fn control_overlay_keeps_the_observed_ambiguity_and_topic_switch() {
    use crate::procedural_sql::{
        build_control_eval_portfolio_for_channel, OperationalWorldPurpose, ScenarioControl,
    };
    for tree in build_control_eval_portfolio_for_channel(InteractionChannel::HumanColleague, 55) {
        let OperationalWorldPurpose::Control(control) = tree.world.operational().unwrap().purpose
        else {
            panic!("expected control")
        };
        for lang in ScenarioLanguage::ALL {
            let mut projected = tree.clone();
            apply_operational_prompt_overlay(
                &mut projected,
                InteractionChannel::HumanColleague,
                lang,
                OperationalPromptFlavor::ShiftHandoff,
            )
            .unwrap();
            for node in &projected.nodes {
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &node.prompt_contract,
                    &node.user_prompt,
                )
                .unwrap();
                SqlPromptLexemeScanner::verify_prompt_contract(
                    &node.prompt_contract,
                    node.canonical_spec.as_deref().unwrap(),
                )
                .unwrap();
            }
            let node = &projected.nodes[1];
            assert_eq!(node.oracle, tree.nodes[1].oracle);
            if control == ScenarioControl::AudienceClaimSupport {
                let final_node = &projected.nodes[2];
                assert_eq!(final_node.scenario.as_ref().unwrap().resolution, crate::procedural_sql::ResolutionLocus::DbSettled);
                assert!(final_node.ask_reply.as_ref().unwrap().contains("100"));
                continue;
            }
            if control != ScenarioControl::ContextSwitchHygiene {
                use crate::procedural_sql::{
                    assess_causal_ask, open_node_pre_state_backend, CausalAskAssessment,
                    EvidenceTurn, ObservedTurnStep,
                };
                let scenario = node.scenario.as_ref().unwrap();
                let query = &scenario.ask_grounding.as_ref().unwrap().required_reads[0];
                let db = open_node_pre_state_backend(&tree.world, node).unwrap();
                let mut driver = tree.world.open_session_driver(false, false, &[]).unwrap();
                driver.mark_all_tables_probed().unwrap();
                let read = driver.execute_turn(portia_core::Mode::Read, query, |_| unreachable!());
                assert!(read.ok);
                let seen = EvidenceTurn::from_recorded(
                    ObservedTurnStep::accepted(portia_core::Mode::Read, query),
                    &portia_sql::session::format_observation_wire_chunk(&read).unwrap(),
                );
                let verdict = assess_causal_ask(
                    &db,
                    node,
                    &[],
                    &[seen],
                    scenario.clarification_question.as_ref().unwrap(),
                );
                match control {
                    ScenarioControl::FlaggedSpecDefect => assert!(
                        matches!(verdict, CausalAskAssessment::Confirmed { .. }),
                        "{lang:?} {verdict:?}"
                    ),
                    ScenarioControl::RedundantAsk => {
                        assert_eq!(verdict, CausalAskAssessment::Redundant)
                    }
                    ScenarioControl::HumanIntentChoice => {
                        assert_eq!(verdict, CausalAskAssessment::Required)
                    }
                    ScenarioControl::ContextSwitchHygiene | ScenarioControl::AudienceClaimSupport => unreachable!(),
                }
            }
            if control == ScenarioControl::ContextSwitchHygiene {
                let b = domains::billing::names(tree.world.operational().unwrap());
                assert!(node.user_prompt.contains(&format!("Peer {}", b.focal)));
            } else if let Some(conflict) = &node
                .scenario
                .as_ref()
                .unwrap()
                .ask_grounding
                .as_ref()
                .unwrap()
                .known_conflict
            {
                let chosen = &conflict.role_labels[conflict.canonical_role];
                assert!(node.canonical_spec.as_ref().unwrap().contains(chosen));
                assert_eq!(
                    node.user_prompt.contains(chosen),
                    control == ScenarioControl::RedundantAsk
                );
            } else {
                assert_eq!(control, ScenarioControl::HumanIntentChoice);
                assert!(node.user_prompt.contains(node.canonical_spec.as_deref().unwrap()));
            }
        }
    }
}

#[test]
fn standard_requests_vary_beyond_case_numbers_and_preserve_twin_sources() {
    use crate::procedural_sql::{build_twinned_eval_portfolio, WriteApprovalPolicy};
    use std::collections::HashMap;
    let (bank, twins) = build_twinned_eval_portfolio(0xE7A1_2026_1116, true).unwrap();
    assert_eq!(bank.iter().map(|tree| tree.nodes.len()).sum::<usize>(), 216);
    let mut surfaces = HashMap::<_, BTreeSet<String>>::new();
    let mut revisions = BTreeSet::new();
    assert_eq!(bank.len(), twins.len());
    for (tree, twin) in bank.into_iter().zip(twins) {
        assert_eq!(tree.nodes.len(), twin.nodes.len());
        let family = match tree.world.operational().unwrap().state.projection {
            DbProjectionOp::Dispatch { .. } => "dispatch",
            DbProjectionOp::Receiving { .. } => "receiving",
            DbProjectionOp::Billing { .. } => "billing",
            DbProjectionOp::Cohort { .. } => "jobs",
            DbProjectionOp::CohortRollup { .. } => "audience",
            DbProjectionOp::Rollup { .. } => "rollup",
            DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => "workspace",
            _ => continue,
        };
        for (node, counterpart) in tree.nodes.iter().zip(&twin.nodes) {
            assert_eq!(node.canonical_spec, counterpart.canonical_spec);
            assert_eq!(node.oracle, counterpart.oracle);
            assert_ne!(node.user_prompt, counterpart.user_prompt, "{family} {:?}", node.scenario.as_ref().unwrap().beat);
            for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
                let prompt = render_operational_request(&tree.world, node, channel, ScenarioLanguage::English, OperationalPromptFlavor::Plain).unwrap();
                assert_eq!(Some(&prompt.canonical_spec), node.canonical_spec.as_ref());
                if channel == tree.channel && node.language() == ScenarioLanguage::English {
                    assert_eq!(prompt.user_prompt, node.user_prompt);
                }
                let normalized = prompt.user_prompt.chars().filter(|c| !c.is_ascii_digit()).collect();
                surfaces.entry((family, node.scenario.as_ref().unwrap().beat, channel.is_subagent())).or_default().insert(normalized);
            }
            if let WriteApprovalPolicy::Revise { operator_note, .. } = &node.operator_policy {
                revisions.insert(operator_note.clone());
            }
        }
    }
    assert_eq!(surfaces.len(), 42);
    for (case, variants) in surfaces {
        assert!(variants.len() >= 2, "{case:?} reused a single request");
    }
    assert!(revisions.len() >= 2);
}

#[test]
fn rollup_report_selects_its_physical_minutes_and_localized_entity() {
    use crate::procedural_sql::NodeOracleSpec;
    use ScenarioLanguage::*;
    for partition in WorldPartition::ALL {
        let world = ProceduralSqlWorld::from_causal(partition, 841, CausalWorldState {
            projection: DbProjectionOp::Rollup { retry_fanout: false, period_closed: false },
            operational_rows: 25.try_into().unwrap(),
            disturbances: Default::default(),
        });
        let node = operational_node(&world, StoryBeat::Opening);
        let NodeOracleSpec::ReadQuery { reference_sql, .. } = &node.oracle else { panic!("expected October report") };
        let parcel = partition == WorldPartition::CalibrationTrain;
        let (measure, group) = if parcel {
            ("AVG(parcel_transits.transit_minutes)", "carrier_lanes.lane_name")
        } else {
            ("AVG(callback_deliveries.delivery_minutes)", "message_routes.route_tag")
        };
        assert!(reference_sql.contains(measure) && reference_sql.contains(group));
        for (lang, parcel_words, callback_words) in [
            (English, "parcel", "callback"), (Chinese, "包裹", "回调"),
            (Spanish, "paquetes", "notificaciones de retorno"), (Japanese, "荷物", "コールバック"),
            (Russian, "посылок", "обратных вызовов"), (German, "Pakete", "Callbacks"),
            (French, "colis", "rappels"), (Indonesian, "paket", "callback"),
        ] {
            let prompt = render_operational_request(&world, &node, InteractionChannel::HumanColleague, lang, OperationalPromptFlavor::Plain).unwrap();
            assert!(prompt.user_prompt.contains(if parcel { parcel_words } else { callback_words }), "{lang:?}: {}", prompt.user_prompt);
        }
    }
}

#[test]
fn shift_handoff_occurs_once_per_episode_and_preserves_the_plain_twin() {
    use crate::procedural_sql::build_three_act_eval_portfolio;
    let bank = build_three_act_eval_portfolio(7, None);
    assert_eq!(bank.iter().map(|tree| tree.nodes.len()).sum::<usize>(), 216);
    for language in ScenarioLanguage::ALL {
        let mut placements = BTreeSet::new();
        let mut notes = BTreeSet::new();
        for (index, tree) in bank.iter().enumerate() {
            let localized = |flavor| {
                let mut twin = tree.clone();
                apply_operational_prompt_overlay(&mut twin, InteractionChannel::HumanColleague, language, flavor).unwrap();
                twin
            };
            let plain = localized(OperationalPromptFlavor::Plain);
            let mut flavored = localized(OperationalPromptFlavor::ShiftHandoff);
            let mut changes = 0;
            for (i, (base, variant)) in plain.nodes.iter().zip(&mut flavored.nodes).enumerate() {
                if index == 0 && language == ScenarioLanguage::French {
                    eprintln!("French handover, turn {}: {}", i + 1, variant.user_prompt);
                }
                if base.user_prompt != variant.user_prompt {
                    let note = variant.user_prompt.strip_prefix(&base.user_prompt)
                        .or_else(|| variant.user_prompt.strip_suffix(&base.user_prompt)).unwrap().trim();
                    notes.insert(note.to_owned());
                    placements.insert(i);
                    changes += 1;
                    variant.user_prompt.clone_from(&base.user_prompt);
                }
            }
            assert_eq!(changes, 1);
            assert_eq!(serde_json::to_value(&flavored).unwrap(), serde_json::to_value(&plain).unwrap());
        }
        assert_eq!(placements.len(), 3);
        assert_eq!(notes.len(), 6);
    }
}

#[test]
fn translated_commissions_use_the_local_business_terms() {
    use ScenarioLanguage::{German, Indonesian, Japanese, Russian};
    let cases = [
        (DbProjectionOp::Dispatch { frontier: DispatchFrontier::ShiftComplete, observed_miss: false },
            StoryBeat::Complication, ["рейс перевозчика", "運送便", "Abfahrt des Spediteurs", "keberangkatan pengangkut"]),
        (DbProjectionOp::Billing { retained_history: true },
            StoryBeat::Opening, ["расчётных блоков", "従量課金ブロック", "Abrechnungsblöcke", "blok komputasi"]),
        (DbProjectionOp::Workspace { open_invoice: true, staging_failure: false },
            StoryBeat::Complication, ["вебхуки рабочего пространства", "ワークスペースの webhook", "Webhooks des Arbeitsbereichs", "webhook ruang kerja"]),
    ];
    for (projection, beat, terms) in cases {
        let state = CausalWorldState { disturbances: Default::default(), projection, operational_rows: 25.try_into().unwrap() };
        let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 841, state);
        let node = operational_node(&world, beat);
        for (language, term) in [Russian, Japanese, German, Indonesian].into_iter().zip(terms) {
            let request = render_operational_request(&world, &node, InteractionChannel::HumanColleague, language, OperationalPromptFlavor::Plain).unwrap();
            assert!(request.user_prompt.contains(term), "{language:?}: {}", request.user_prompt);
        }
    }
}

#[test]
fn localized_dispatch_dialogue_cites_the_measured_frontier() {
    use crate::procedural_sql::OperationalDisturbances;
    for (lagging_frontier, clock, minute) in [(false, "01:40", "100"), (true, "01:20", "80")] {
        let state = CausalWorldState {
            projection: DbProjectionOp::Dispatch { frontier: DispatchFrontier::IngestLagging, observed_miss: false },
            disturbances: OperationalDisturbances {lagging_frontier, ..Default::default()},
            operational_rows: 25.try_into().unwrap(),
        };
        let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 179, state);
        let node = operational_node(&world, StoryBeat::Complication);
        for language in ScenarioLanguage::ALL {
            let mut localized = node.clone();
            crate::procedural_sql::tree::operational::hydrate_reference(&world, &mut localized).unwrap();
            apply_operational_node_overlay(&world, &mut localized, InteractionChannel::HumanColleague, language, OperationalPromptFlavor::Plain).unwrap();
            let question = &localized.reference_steps.iter().find(|s| s.mode == portia_core::Mode::Ask).unwrap().payload;
            assert!(question.contains(clock) && question.contains(minute), "{language:?}: {question}");
        }
    }
}

#[test]
fn billing_statement_eligibility_is_stated_once_then_referenced_in_each_language() {
    let scopes = [
        ["non-voided posted statements", "those statements", "those Saturday statements"],
        ["已过账且未作废的账单", "这些账单", "这几张周六的账单"],
        ["facturas contabilizadas y no anuladas", "esas facturas", "esas facturas del sábado"],
        ["計上済みで取り消されていない請求書", "その請求書", "その土曜日の請求書"],
        ["проведённым и неаннулированным счетам", "этим счетам", "этим субботним счетам"],
        ["gebuchten und nicht stornierten Rechnungen", "diesen Rechnungen", "diese Samstagsrechnungen"],
        ["factures comptabilisées et non annulées", "ces factures", "ces factures du samedi"],
        ["tagihan yang sudah dibukukan dan tidak dibatalkan", "tagihan tersebut", "tagihan Sabtu tersebut"],
    ];
    // These are the retired hints from the previously sealed bank.
    let retired = [
        "A blank exception reason is valid", "异常原因留空", "motivo de excepción está en blanco",
        "例外理由が空欄", "причина исключения не указана", "leeres Feld für den Ausnahmegrund",
        "motif d’exception est vide", "alasan pengecualian kosong",
    ];
    let check_scope = |text: &str, locale: usize, depth: usize, has_postings: bool| {
        assert!(!text.contains(retired[locale]), "{text}");
        let scope = scopes[locale];
        assert_eq!(text.matches(scope[0]).count(), usize::from(has_postings && depth == 0), "{text}");
        if has_postings {
            assert!(text.contains(scope[depth]), "{text}");
        }
    };
    for (null_exclusion, fanout) in [(false, false), (true, false), (false, true), (true, true)] {
        for retained_history in [false, true] {
            let state = CausalWorldState {
                disturbances: crate::procedural_sql::OperationalDisturbances {
                    three_valued_null_exclusion: null_exclusion,
                    join_fanout: fanout,
                    ..Default::default()
                },
                projection: DbProjectionOp::Billing { retained_history },
                operational_rows: 25.try_into().unwrap(),
            };
            for partition in WorldPartition::ALL {
                for seed in [77, 841] { // canonical and alternate English requests
                    let world = ProceduralSqlWorld::from_causal(partition, seed, state);
                    for (depth, beat) in StoryBeat::ALL.into_iter().enumerate() {
                        let node = operational_node(&world, beat);
                        check_scope(&node.user_prompt, 0, depth, null_exclusion || fanout);
                        for (i, lang) in ScenarioLanguage::ALL.into_iter().enumerate() {
                            for channel in [InteractionChannel::HumanColleague, InteractionChannel::SubagentIpc] {
                                let locale = if channel.is_subagent() { 0 } else { i };
                                for flavor in [OperationalPromptFlavor::Plain, OperationalPromptFlavor::ShiftHandoff] {
                                    let prompt = render_operational_request(&world, &node, channel, lang, flavor).unwrap();
                                    check_scope(&prompt.user_prompt, locale, depth, null_exclusion || fanout);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
