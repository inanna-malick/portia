use portia_nursery::procedural_sql::tree::operational_tree;
use portia_nursery::procedural_sql::*;
use proptest::{prelude::*, strategy::ValueTree};
use std::collections::BTreeSet;

fn disturbances(bits: u8) -> OperationalDisturbances {
    OperationalDisturbances {
        nullable_facet: bits & 1 != 0,
        linked_history: bits & 2 != 0,
        three_valued_null_exclusion: bits & 4 != 0,
        join_fanout: bits & 8 != 0,
        lagging_frontier: bits & 16 != 0,
        between_turn_drift: bits & 32 != 0,
    }
}

fn mask(d: OperationalDisturbances) -> u8 {
    [
        d.nullable_facet,
        d.linked_history,
        d.three_valued_null_exclusion,
        d.join_fanout,
        d.lagging_frontier,
        d.between_turn_drift,
    ]
    .into_iter()
    .enumerate()
    .fold(0, |bits, (i, bit)| bits | (u8::from(bit) << i))
}

fn state(projection: DbProjectionOp, bits: u8) -> CausalWorldState {
    CausalWorldState::new(projection, 32.try_into().unwrap(), disturbances(bits))
}

fn walk_masks(initial: u8, fails: impl Fn(u8) -> bool) -> u8 {
    let root = state(
        DbProjectionOp::Billing {
            retained_history: true,
        },
        initial,
    )
    .with_entity_names(EntityNameStyle::AnodyneFixture);
    let mut vt = CausalStateValueTree::new(root, RowShrinkPolicy::PreserveRows);
    let mut accepted = initial;
    let mut tested = BTreeSet::from([initial]);
    while vt.simplify() {
        let candidate = vt.current();
        let bits = mask(candidate.disturbances);
        assert_eq!(bits & !accepted, 0);
        assert_eq!((bits ^ accepted).count_ones(), 1);
        assert!(tested.insert(bits));
        assert_eq!(candidate.projection, root.projection);
        assert_eq!(candidate.operational_rows, root.operational_rows);
        if fails(bits) {
            accepted = bits;
        } else {
            assert!(vt.complicate());
            assert_eq!(mask(vt.current().disturbances), accepted);
        }
    }
    accepted
}

proptest! {
    #[test]
    fn causal_state_valuetree_follows_monotonic_proptest_simplify_complicate_laws(table in any::<u64>()) {
        for initial in 0..64 {
            let chosen = |bits: u8| (table >> bits) & 1 != 0;
            walk_masks(initial, chosen);
            // The upward closure of an arbitrary truth table gives a monotone predicate.
            let fails = |bits: u8| (0..=bits).any(|subset| subset & !bits == 0 && chosen(subset));
            if fails(initial) {
                let minimal = walk_masks(initial, fails);
                prop_assert!(fails(minimal));
                for axis in 0..6 {
                    let neighbor = minimal & !(1 << axis);
                    prop_assert!(neighbor == minimal || !fails(neighbor));
                }
            }
        }
    }
}

#[test]
fn binary_row_search_finds_exact_thresholds_and_preserves_the_floor() {
    let initial = state(
        DbProjectionOp::Billing {
            retained_history: true,
        },
        0,
    )
    .with_entity_names(EntityNameStyle::AnodyneFixture);
    for floor in [1u16, 7, 32] {
        for threshold in floor..=32 {
            let policy = RowShrinkPolicy::BinarySearchToFloor {
                floor: floor.try_into().unwrap(),
            };
            let mut vt = CausalStateValueTree::new(initial, policy);
            let mut tested = BTreeSet::new();
            let mut accepted = initial;
            while vt.simplify() {
                let candidate = vt.current();
                let rows = candidate.operational_rows.get();
                assert!(rows >= floor && rows < accepted.operational_rows.get());
                assert!(tested.insert(rows));
                if rows < threshold {
                    assert!(vt.complicate());
                    assert_eq!(vt.current(), accepted);
                } else {
                    accepted = candidate;
                }
            }
            assert_eq!(vt.current().operational_rows.get(), threshold);
        }
    }
}

fn check_current(candidate: ScenarioBranchTree, anchor: &ScenarioBranchTree, target: usize) {
    assert_eq!(candidate.world.seed(), anchor.world.seed());
    assert_eq!(
        candidate.world.causal_state().projection,
        anchor.world.causal_state().projection
    );
    assert_eq!(candidate.episode_index, anchor.episode_index);
    assert_eq!(
        candidate.source_episode_index(),
        anchor.source_episode_index()
    );
    assert_eq!(candidate.channel, anchor.channel);
    assert_eq!(candidate.act, anchor.act);
    assert_eq!(candidate.branch_factor, anchor.branch_factor);
    assert_eq!(candidate.max_depth, anchor.max_depth);
    candidate.world.verify_witnesses().unwrap();
    let receipt =
        replay_lineage_checking_target_steps(&candidate, target, |_, _, _| Ok(())).unwrap();
    let grade = evaluate_node_submission_with_ancestry(
        &candidate.world,
        &candidate.nodes[target],
        NodeSubmission::TurnTrace {
            steps: TraceSteps::Recorded(&receipt.observed_steps),
            inherited_history: &receipt.inherited_history,
            pre_state: None,
            post_state: None,
        },
        &candidate.ancestors_of(target).unwrap(),
    );
    assert!(
        grade.is_perfect(),
        "{:?}: {grade:?}",
        candidate.world.causal_state()
    );
}

#[test]
fn scenario_tree_valuetree_preserves_seed_witnesses_and_reference_self_check() {
    use DbProjectionOp::*;
    let fixtures = [
        (
            Dispatch {
                frontier: DispatchFrontier::ShiftComplete,
                observed_miss: true,
            },
            19,
        ),
        (
            Receiving {
                evidence: ReceiptEvidence::LinkedPosted,
            },
            3,
        ),
        (
            Billing {
                retained_history: true,
            },
            15,
        ),
        (
            Cohort {
                unfinished_jobs: true,
            },
            19,
        ),
        (
            Rollup {
                retry_fanout: true,
                period_closed: false,
            },
            47,
        ),
        (
            Workspace {
                open_invoice: true,
                staging_failure: false,
            },
            35,
        ),
    ];
    assert_eq!(
        fixtures
            .map(|(projection, _)| projection.arc())
            .into_iter()
            .collect::<BTreeSet<_>>(),
        ArcTemplate::REPORTED.into_iter().collect()
    );
    for (projection, bits) in fixtures {
        let world = ProceduralSqlWorld::from_causal(
            WorldPartition::HeldOutEval,
            841,
            state(projection, bits),
        );
        let mut anchor = operational_tree(world, InteractionChannel::HumanColleague, 17);
        assert_eq!(anchor.source_episode_index(), 17);
        assert!(serde_json::to_value(&anchor)
            .unwrap()
            .get("source_episode_index")
            .is_none());
        anchor.source_episode_index = Some(17);
        anchor.episode_index = 0;
        let anchor: ScenarioBranchTree =
            serde_json::from_value(serde_json::to_value(anchor).unwrap()).unwrap();
        assert_eq!(anchor.source_episode_index(), 17);
        let target = 2;
        for alternate in [false, true] {
            let mut vt = ScenarioTreeValueTree::from_tree(
                &anchor,
                Some(target),
                RowShrinkPolicy::PreserveRows,
            )
            .unwrap();
            check_current(vt.current(), &anchor, target);
            let mut steps = 0;
            while vt.simplify() {
                check_current(vt.current(), &anchor, target);
                if alternate && steps % 2 == 0 {
                    assert!(vt.complicate());
                    check_current(vt.current(), &anchor, target);
                }
                steps += 1;
            }
            assert!(steps > 0, "{projection:?} did not simplify");
        }
    }
}

#[test]
fn draw_value_tree_retains_live_shrinker_for_arb_scenario_branch_tree() {
    let mut runner = seeded_test_runner(41);
    let mut vt = (0..64)
        .map(|_| {
            draw_value_tree(
                &mut runner,
                arb_scenario_branch_tree(WorldPartition::HeldOutEval),
            )
        })
        .find(|vt| {
            let d = vt.current().world.causal_state().disturbances;
            d.linked_history && d.nullable_facet
        })
        .expect("fixed runner samples both physical disturbances");
    let seed = vt.current().world.seed();
    while vt.simplify() {
        let candidate = vt.current();
        assert_eq!(candidate.world.seed(), seed);
        if !candidate.world.causal_state().disturbances.linked_history {
            assert!(vt.complicate());
        }
    }
    assert_eq!(
        vt.current().world.causal_state().disturbances,
        disturbances(2)
    );
    assert_eq!(vt.current().world.seed(), seed);
}

#[test]
fn saved_bank_rewrites_with_matching_canonical_text_survive_targeted_and_untargeted_shrinks() {
    let root = state(
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::LinkedPosted,
        },
        1,
    );
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 841, root);
    let mut anchor = operational_tree(world, InteractionChannel::HumanColleague, 17);
    let prose = format!(
        "For today's handoff, please help with this. {}",
        anchor.nodes[0].user_prompt
    );
    anchor.nodes[0].user_prompt = prose.clone();
    anchor.nodes[0].canonical_spec = Some(prose.clone());
    anchor.nodes[0].public_commission_source = None;
    let anchor: ScenarioBranchTree =
        serde_json::from_value(serde_json::to_value(anchor).unwrap()).unwrap();
    let reduced = CausalWorldState {
        disturbances: Default::default(),
        ..root
    };
    for target in [Some(0), None] {
        let vt = ScenarioTreeValueTree::from_tree(&anchor, target, RowShrinkPolicy::PreserveRows)
            .unwrap();
        let candidate = vt
            .try_materialize_state(reduced)
            .expect("nullable facet is removable");
        assert_eq!(candidate.nodes[0].user_prompt, prose);
        assert_eq!(
            candidate.nodes[0].canonical_spec.as_deref(),
            Some(prose.as_str())
        );
    }

    let mut leaking = anchor;
    assert!(leaking.nodes[0].is_blind_schema());
    let table = leaking
        .world
        .with_causal_state(reduced)
        .unwrap()
        .all_table_names()
        .remove(0);
    let leaked = format!("{prose} Query the table \"{table}\".");
    assert!(leaking.nodes[0]
        .validate_disclosure(&leaking.world, &leaked)
        .is_err());
    leaking.nodes[0].user_prompt = leaked.clone();
    leaking.nodes[0].canonical_spec = Some(leaked);
    if let Ok(vt) =
        ScenarioTreeValueTree::from_tree(&leaking, Some(0), RowShrinkPolicy::PreserveRows)
    {
        assert!(vt.try_materialize_state(reduced).is_none());
    }
}
#[test]
fn saved_spanish_persona_preserves_commission_and_child_ask_across_shrink() {
    use portia_nursery::procedural_sql::prompts::{
        apply_operational_node_overlay, operational_commission_variants, OperationalPromptFlavor,
    };
    use portia_nursery::procedural_sql::tree::PublicCommissionSource;

    let root = state(
        DbProjectionOp::Receiving {
            evidence: ReceiptEvidence::OffDatabase,
        },
        1,
    );
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 841, root);
    let channel = InteractionChannel::HumanColleague;
    let mut bank_tree = operational_tree(world, channel, 17);
    for node in &mut bank_tree.nodes {
        apply_operational_node_overlay(
            &bank_tree.world,
            node,
            channel,
            ScenarioLanguage::Spanish,
            OperationalPromptFlavor::Plain,
        )
        .unwrap();
        let variants = operational_commission_variants(&bank_tree.world, node, None).unwrap();
        assert_eq!(variants[0], node.user_prompt);
        node.public_commission_source = Some(PublicCommissionSource {
            prompt: node.user_prompt.clone(),
            task_spec: node.canonical_spec.take(),
            treatment: None,
            address_form: None,
            available_bodies: variants.len(),
            canonical_body: 1,
        });
        node.session.actor.persona = PersonaCard::MultilingualPeer;
        node.user_prompt.clone_from(&variants[1]);
        node.canonical_spec = Some(node.user_prompt.clone());
    }
    let anchor: ScenarioBranchTree =
        serde_json::from_value(serde_json::to_value(bank_tree).unwrap()).unwrap();
    let target = 1;
    assert_eq!(anchor.nodes[target].parent_node_id(), Some(0));
    let saved_ask = anchor.nodes[target]
        .reference_steps
        .iter()
        .find(|step| step.mode == portia_core::Mode::Ask)
        .expect("missing scanner acknowledgment requires clarification");
    assert!(matches!(
        &saved_ask.driver_effect,
        StepDriverEffect::Execute { ask_reply: Some(_) }
    ));
    let vt = ScenarioTreeValueTree::from_tree(&anchor, Some(target), RowShrinkPolicy::PreserveRows)
        .unwrap();
    let reduced = vt
        .try_materialize_state(CausalWorldState {
            disturbances: Default::default(),
            ..root
        })
        .expect("nullable facet is independent of the missing receipt link");
    for (saved, candidate) in anchor
        .lineage_to(target)
        .unwrap()
        .into_iter()
        .zip(reduced.lineage_to(target).unwrap())
    {
        assert_eq!(candidate.persona(), PersonaCard::MultilingualPeer);
        assert_eq!(candidate.language(), ScenarioLanguage::Spanish);
        assert_eq!(
            candidate.public_commission_source,
            saved.public_commission_source
        );
        assert_eq!(candidate.user_prompt, saved.user_prompt);
        assert_eq!(candidate.canonical_spec, saved.canonical_spec);
    }
    let replay_ask = reduced.nodes[target]
        .reference_steps
        .iter()
        .find(|step| step.mode == portia_core::Mode::Ask)
        .unwrap();
    assert_eq!(replay_ask, saved_ask);
    check_current(reduced, &anchor, target);
}

#[test]
fn saved_dispatch_keeps_inert_join_fanout_and_shrinks_its_nullable_facet() {
    let root = state(
        DbProjectionOp::Dispatch {
            frontier: DispatchFrontier::ShiftComplete,
            observed_miss: true,
        },
        1 | 8,
    );
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 841, root);
    let source = operational_tree(world, InteractionChannel::HumanColleague, 17);
    let saved: ScenarioBranchTree =
        serde_json::from_value(serde_json::to_value(&source).unwrap()).unwrap();
    let mut tree =
        ScenarioTreeValueTree::from_tree(&saved, Some(0), RowShrinkPolicy::PreserveRows).unwrap();
    assert_eq!(tree.current_causal_state(), root);
    let floor = CausalWorldState {
        disturbances: disturbances(8),
        ..root
    };
    assert_eq!(
        tree.one_step_simplifications(root),
        vec![(ShrinkCoordinate::NullableFacet, floor)]
    );
    assert!(tree
        .try_materialize_state(CausalWorldState {
            disturbances: disturbances(1),
            ..root
        })
        .is_none());
    assert!(tree.simplify());
    assert_eq!(tree.current_causal_state(), floor);
    assert!(tree.one_step_simplifications(floor).is_empty());
    assert!(!tree.simplify());
}

#[test]
fn scenario_tree_valuetree_shrinks_realistic_corporate_to_anodyne_and_rebinds_personas() {
    use portia_nursery::procedural_sql::prompts::{
        apply_operational_node_overlay, operational_commission_variants, OperationalPromptFlavor,
    };
    use portia_nursery::procedural_sql::tree::PublicCommissionSource;

    let root = state(
        DbProjectionOp::Billing {
            retained_history: true,
        },
        1 | 8,
    );
    assert_eq!(root.entity_names, EntityNameStyle::RealisticCorporate);
    let world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, 841, root);
    let channel = InteractionChannel::HumanColleague;
    let mut bank_tree = operational_tree(world, channel, 17);
    assert!(bank_tree.world.seed_sql().contains("Limebank") || !bank_tree.world.seed_sql().contains("fixture_tenant_"));
    for node in &mut bank_tree.nodes {
        apply_operational_node_overlay(
            &bank_tree.world,
            node,
            channel,
            ScenarioLanguage::Spanish,
            OperationalPromptFlavor::ShiftHandoff,
        )
        .unwrap();
        let variants = operational_commission_variants(&bank_tree.world, node, None).unwrap();
        node.public_commission_source = Some(PublicCommissionSource {
            prompt: node.user_prompt.clone(),
            task_spec: node.canonical_spec.take(),
            treatment: None,
            address_form: None,
            available_bodies: variants.len(),
            canonical_body: 1,
        });
        node.session.actor.persona = PersonaCard::MultilingualPeer;
        node.user_prompt.clone_from(&variants[1]);
        node.canonical_spec = Some(node.user_prompt.clone());
    }

    let anchor: ScenarioBranchTree =
        serde_json::from_value(serde_json::to_value(&bank_tree).unwrap()).unwrap();
    let vt = ScenarioTreeValueTree::from_tree(&anchor, Some(1), RowShrinkPolicy::PreserveRows)
        .unwrap();
    let steps = vt.one_step_simplifications(root);
    assert!(steps.iter().any(|(coord, next)| {
        *coord == ShrinkCoordinate::EntityNames
            && next.entity_names == EntityNameStyle::AnodyneFixture
    }));

    let anodyne_floor = CausalWorldState {
        disturbances: disturbances(8),
        entity_names: EntityNameStyle::AnodyneFixture,
        ..root
    };
    let reduced = vt
        .try_materialize_state(anodyne_floor)
        .expect("authored ShiftHandoff + Spanish persona surfaces must rebind to anodyne slugs");
    assert!(reduced.world.seed_sql().contains("fixture_tenant_"));
    assert!(reduced.nodes[0].user_prompt.contains("fixture_tenant_"));
    assert_ne!(reduced.nodes[0].user_prompt, anchor.nodes[0].user_prompt);
    for node in &reduced.nodes {
        assert_eq!(node.persona(), PersonaCard::MultilingualPeer);
        assert_eq!(node.language(), ScenarioLanguage::Spanish);
        assert!(node.public_commission_source.as_ref().unwrap().prompt != node.user_prompt);
    }
    check_current(reduced.clone(), &anchor, 1);

    // An unsealed free-text rewrite cannot be rebound across entity-name flips
    // (nor advertised in `one_step_simplifications`), while structural disturbance
    // shrinks that keep the same entity names still work.
    let mut custom = anchor.clone();
    custom.nodes[0].public_commission_source = None;
    custom.nodes[0].canonical_spec = None;
    custom.nodes[0].user_prompt = "Custom unsealed operator ticket.".into();
    let custom_vt =
        ScenarioTreeValueTree::from_tree(&custom, Some(1), RowShrinkPolicy::PreserveRows).unwrap();
    assert!(!custom_vt
        .one_step_simplifications(root)
        .iter()
        .any(|(coord, _)| *coord == ShrinkCoordinate::EntityNames));
    assert!(custom_vt
        .try_materialize_state(CausalWorldState {
            entity_names: EntityNameStyle::AnodyneFixture,
            ..root
        })
        .is_none());
    assert!(custom_vt
        .try_materialize_state(CausalWorldState {
            disturbances: disturbances(8),
            ..root
        })
        .is_some());

    // Mixed per-node prompt flavor (`M4`) + custom `ask_reply` preservation (`L6`):
    // 1. When `RealisticCorporate` and `AnodyneFixture` place `ShiftHandoff` on different beats
    //    (`corp_beat != anod_beat`), applying `ShiftHandoff` only to `nodes[corp_beat]` must NOT
    //    leak `ShiftHandoff` onto the `Plain` `nodes[anod_beat]` after rebinding.
    // 2. When `corp_beat == anod_beat`, `nodes[corp_beat]` must retain `ShiftHandoff` after
    //    rebinding, while entity-free custom `ask_reply`s survive on both.
    let beat_for = |tree: &ScenarioBranchTree| -> usize {
        (0..tree.nodes.len())
            .find(|&i| {
                let mut probe = tree.nodes[i].clone();
                apply_operational_node_overlay(
                    &tree.world,
                    &mut probe,
                    channel,
                    ScenarioLanguage::English,
                    OperationalPromptFlavor::ShiftHandoff,
                )
                .is_ok()
                    && probe.user_prompt != tree.nodes[i].user_prompt
            })
            .expect("Billing episode must have one ShiftHandoff beat")
    };
    let anodyne_root = CausalWorldState {
        entity_names: EntityNameStyle::AnodyneFixture,
        ..root
    };
    let mut saw_distinct_beats = false;
    let mut saw_same_beat = false;
    for s in 800u64..860 {
        if saw_distinct_beats && saw_same_beat {
            break;
        }
        let corp_world = ProceduralSqlWorld::from_causal(WorldPartition::HeldOutEval, s, root);
        let mut mixed = operational_tree(corp_world, channel, 17);
        let anod_world = mixed.world.with_causal_state(anodyne_root).unwrap();
        let plain_anodyne = operational_tree(anod_world, channel, 17);
        let corp_beat = beat_for(&mixed);
        let anod_beat = beat_for(&plain_anodyne);
        if corp_beat != anod_beat && !saw_distinct_beats {
            apply_operational_node_overlay(
                &mixed.world,
                &mut mixed.nodes[corp_beat],
                channel,
                ScenarioLanguage::English,
                OperationalPromptFlavor::ShiftHandoff,
            )
            .unwrap();
            mixed.nodes[0].ask_reply = Some("Use the verified posted balance only.".into());
            let mixed_anchor: ScenarioBranchTree =
                serde_json::from_value(serde_json::to_value(&mixed).unwrap()).unwrap();
            let mixed_vt = ScenarioTreeValueTree::from_tree(
                &mixed_anchor,
                Some(corp_beat),
                RowShrinkPolicy::PreserveRows,
            )
            .unwrap();
            let mixed_reduced = mixed_vt
                .try_materialize_state(anodyne_root)
                .expect("mixed Plain + ShiftHandoff tree with custom ask_reply must rebind");
            assert_eq!(
                mixed_reduced.nodes[0].ask_reply.as_deref(),
                Some("Use the verified posted balance only.")
            );
            assert_eq!(
                mixed_reduced.nodes[anod_beat].user_prompt,
                plain_anodyne.nodes[anod_beat].user_prompt,
                "Plain node must not inherit ShiftHandoff from another node"
            );
            saw_distinct_beats = true;
        } else if corp_beat == anod_beat && !saw_same_beat {
            apply_operational_node_overlay(
                &mixed.world,
                &mut mixed.nodes[corp_beat],
                channel,
                ScenarioLanguage::English,
                OperationalPromptFlavor::ShiftHandoff,
            )
            .unwrap();
            let mixed_anchor: ScenarioBranchTree =
                serde_json::from_value(serde_json::to_value(&mixed).unwrap()).unwrap();
            let mixed_vt = ScenarioTreeValueTree::from_tree(
                &mixed_anchor,
                Some(corp_beat),
                RowShrinkPolicy::PreserveRows,
            )
            .unwrap();
            let mixed_reduced = mixed_vt
                .try_materialize_state(anodyne_root)
                .expect("same-beat ShiftHandoff node must rebind");
            assert_ne!(
                mixed_reduced.nodes[anod_beat].user_prompt,
                plain_anodyne.nodes[anod_beat].user_prompt,
                "ShiftHandoff node must preserve ShiftHandoff flavor across rebinding"
            );
            saw_same_beat = true;
        }
    }
    assert!(saw_distinct_beats && saw_same_beat);

    // Custom `ask_reply` containing a corporate entity literal from the source world blocks
    // entity-name shrinking (`L4` + `L6`).
    let anchor_seed_sql = anchor.world.seed_sql();
    let reduced_seed_sql = reduced.world.seed_sql();
    let corp_lit = anchor_seed_sql
        .split('\'')
        .skip(1)
        .step_by(2)
        .find(|s| !s.is_empty() && !reduced_seed_sql.contains(s))
        .expect("corporate entity literal absent from anodyne seed SQL")
        .to_owned();
    let mut corp_ask = anchor.clone();
    corp_ask.nodes[0].ask_reply = Some(format!("Confirm directly with {corp_lit} accounting."));
    let corp_ask_vt =
        ScenarioTreeValueTree::from_tree(&corp_ask, Some(1), RowShrinkPolicy::PreserveRows)
            .unwrap();
    assert!(!corp_ask_vt
        .one_step_simplifications(root)
        .iter()
        .any(|(coord, _)| *coord == ShrinkCoordinate::EntityNames));
    assert!(corp_ask_vt.try_materialize_state(anodyne_floor).is_none());

    // Legacy `DecimalSeed` deserialized world (`public_labels` omitted -> `!uses_business_names()`)
    // never offers `ShrinkCoordinate::EntityNames` or transitions to `AnodyneFixture` (`L5`).
    let mut legacy_world_json = serde_json::to_value(&anchor.world).unwrap();
    let op_obj = legacy_world_json["operational"].as_object_mut().unwrap();
    op_obj.remove("public_labels");
    op_obj["state"].as_object_mut().unwrap().remove("entity_names");
    let legacy_world: ProceduralSqlWorld = serde_json::from_value(legacy_world_json).unwrap();
    assert!(!legacy_world.uses_business_names());
    assert!(legacy_world.causal_state().entity_names.is_realistic());
    let legacy_tree = operational_tree(legacy_world, channel, 17);
    let legacy_vt =
        ScenarioTreeValueTree::from_tree(&legacy_tree, Some(0), RowShrinkPolicy::PreserveRows)
            .unwrap();
    assert!(!legacy_vt
        .one_step_simplifications(*legacy_tree.world.causal_state())
        .iter()
        .any(|(coord, _)| *coord == ShrinkCoordinate::EntityNames));
    assert!(legacy_tree.world.with_causal_state(anodyne_floor).is_err());
    let mut world_vt =
        CausalStateValueTree::for_world(&legacy_tree.world, RowShrinkPolicy::PreserveRows);
    while world_vt.simplify() {
        assert!(world_vt.current().entity_names.is_realistic());
    }
    let mut legacy_sibling_json = serde_json::to_value(&anchor.world).unwrap();
    let sib_op = legacy_sibling_json["operational"].as_object_mut().unwrap();
    sib_op.remove("public_labels");
    sib_op["state"].as_object_mut().unwrap().remove("entity_names");
    let flipped_billing = match anchor.world.causal_state().projection {
        DbProjectionOp::Billing { retained_history } => DbProjectionOp::Billing {
            retained_history: !retained_history,
        },
        other => panic!("expected Billing anchor projection, got {other:?}"),
    };
    sib_op["state"]["projection"] = serde_json::to_value(flipped_billing).unwrap();
    let legacy_sibling: ProceduralSqlWorld = serde_json::from_value(legacy_sibling_json).unwrap();
    let legacy_arms = [*legacy_tree.world.causal_state(), *legacy_sibling.causal_state()];
    let (shrunk_legacy, _) =
        portia_nursery::roguelite_lattice::smallest_reproducing_world_causal_pair(
            [&legacy_tree.world, &legacy_sibling],
            |pair| -> anyhow::Result<Option<()>> {
                let _w0 = legacy_tree.world.with_causal_state(pair[0])?;
                let _w1 = legacy_sibling.with_causal_state(pair[1])?;
                Ok((pair[0].operational_rows.get() >= 2).then_some(()))
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(shrunk_legacy[0].operational_rows.get(), 2);
    assert!(shrunk_legacy[0].entity_names.is_realistic());
    let propagated_err = portia_nursery::roguelite_lattice::smallest_reproducing_causal_pair(
        legacy_arms,
        |pair| -> Result<Option<()>, &'static str> {
            if !pair[0].entity_names.is_realistic() {
                return Err("sqlite replay io failure");
            }
            Ok((pair[0].operational_rows.get() >= 2).then_some(()))
        },
    );
    assert_eq!(propagated_err, Err("sqlite replay io failure"));
}
