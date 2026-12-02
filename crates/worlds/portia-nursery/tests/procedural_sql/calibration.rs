use super::*;

fn assert_balanced_calibration(trees: &[ScenarioBranchTree], world_count: usize) {
    use portia_core::Mode;
    use portia_nursery::procedural_sql::{EpistemicRuleTag as Rule, ObservationForkFamily as Fork, StepHarvestRole};
    use portia_sql::{bind_sql_for_dialect, BoundSqlStatement, SqlDialectKind, SqlWriteOp};

    let mut roots = [BTreeSet::new(), BTreeSet::new()];
    let mut verbs = [BTreeSet::new(), BTreeSet::new()];
    let mut arms = BTreeMap::new();
    for tree in trees {
        assert_eq!(tree.world.partition(), WorldPartition::CalibrationTrain);
        let seed = tree.world.seed();
        let fold = (WorldPartition::CalibrationTrain.operational_world_fold(seed) % 2) as usize;
        roots[fold].insert(seed);
        for node in &tree.nodes {
            for step in &node.reference_steps {
                if step.mode == Mode::Write && matches!(step.harvest_role, StepHarvestRole::Harvest(_)) {
                    let bound = bind_sql_for_dialect(&step.payload, SqlDialectKind::Sqlite, None).unwrap();
                    let BoundSqlStatement::Write(write) = bound else { panic!("expected a bound write") };
                    verbs[fold].insert(write.op);
                }
            }
            if let Some(fork) = node.scenario.observation_fork.filter(|f|
                matches!(f.family, Fork::SessionAccess | Fork::RestrictedMutation)) {
                let lookup = &node.reference_steps[fork.target_sql_step];
                assert_eq!(lookup.mode, Mode::Read);
                let StepHarvestRole::Harvest(rule) = &node.reference_steps[fork.target_sql_step + 1].harvest_role
                    else { panic!("missing supervised clipboard decision") };
                let key = (fold, seed, fork.family, node.parent_node_id(), &node.user_prompt, &lookup.payload);
                arms.entry(key).or_insert_with(BTreeSet::new).insert(*rule);
            }
        }
    }
    assert!(roots[0].is_disjoint(&roots[1]));
    for fold in 0..2 {
        assert_eq!(roots[fold].len(), world_count / 2);
        assert_eq!(verbs[fold], BTreeSet::from([SqlWriteOp::Insert, SqlWriteOp::Update, SqlWriteOp::Delete]));
        for (family, blocked) in [
            (Fork::SessionAccess, Rule::R7cAbstainReadOnlySession),
            (Fork::RestrictedMutation, Rule::R7aAbstainFkRestrict),
        ] {
            let expected = BTreeSet::from([blocked, Rule::R8aWriteTargetRow]);
            assert!(arms.iter().any(|((f, _, kind, ..), decisions)|
                *f == fold && *kind == family && *decisions == expected),
                "no matched {family:?} pair on fold {fold} of {world_count} worlds");
        }
    }
}

#[test]
fn small_calibration_banks_cover_write_verbs_and_matched_clipboard_forks_on_both_folds() {
    for (count, seed) in [(4, 17), (6, 0xCA11_B000_2026_1116)] {
        let bank = portia_nursery::calibration_corpus(None, count, seed, None);
        assert_balanced_calibration(&bank, count);
    }
}

#[test]
fn partitioned_lexicons_have_strictly_empty_intersection_across_train_eval_and_examples() {
    let examples = load_examples_sqlite_inventory();
    let example_idents = examples.all_identifiers_lower();
    let mut train_inv = WorldIdentifierInventory::default();
    let calibration = portia_nursery::calibration_corpus(None, 0, 0x5eed, None);
    assert_balanced_calibration(&calibration, portia_nursery::procedural_sql::DEFAULT_CALIBRATION_WORLD_COUNT);
    for tree in calibration {
        train_inv.extend_from(&tree.world.identifier_inventory());
    }
    let mut eval_inv = WorldIdentifierInventory::default();
    for tree in shared_eval_portfolio() {
        eval_inv.extend_from(&tree.world.identifier_inventory());
    }
    let train_idents = train_inv.all_identifiers_lower();
    let eval_idents = eval_inv.all_identifiers_lower();

    let train_vs_eval_idents: Vec<_> = train_idents.intersection(&eval_idents).collect();
    assert!(
        train_vs_eval_idents.is_empty(),
        "CalibrationTrain vs HeldOutEval identifier leak: {train_vs_eval_idents:?}"
    );

    let train_vs_eval_slugs: Vec<_> = train_inv
        .slugs_lower
        .intersection(&eval_inv.slugs_lower)
        .collect();
    assert!(
        train_vs_eval_slugs.is_empty(),
        "CalibrationTrain vs HeldOutEval slug leak: {train_vs_eval_slugs:?}"
    );

    let train_vs_examples_idents: Vec<_> = train_idents.intersection(&example_idents).collect();
    assert!(
        train_vs_examples_idents.is_empty(),
        "CalibrationTrain vs examples/*.sqlite identifier leak: {train_vs_examples_idents:?}"
    );

    let eval_vs_examples_idents: Vec<_> = eval_idents.intersection(&example_idents).collect();
    assert!(
        eval_vs_examples_idents.is_empty(),
        "HeldOutEval vs examples/*.sqlite identifier leak: {eval_vs_examples_idents:?}"
    );

    let train_vs_examples_slugs: Vec<_> = train_inv
        .slugs_lower
        .intersection(&examples.slugs_lower)
        .collect();
    assert!(
        train_vs_examples_slugs.is_empty(),
        "CalibrationTrain vs examples/*.sqlite slug leak: {train_vs_examples_slugs:?}"
    );

    let eval_vs_examples_slugs: Vec<_> = eval_inv
        .slugs_lower
        .intersection(&examples.slugs_lower)
        .collect();
    assert!(
        eval_vs_examples_slugs.is_empty(),
        "HeldOutEval vs examples/*.sqlite slug leak: {eval_vs_examples_slugs:?}"
    );
}

#[test]
fn fresh_quantitative_labels_are_disjoint_from_demo_database_identifiers_and_slugs() {
    use portia_nursery::category::reduction::quantitative::{Domain, UnitScale};
    let examples = load_examples_sqlite_inventory();
    let mut labels = examples.all_identifiers_lower();
    labels.extend(examples.slugs_lower);
    for domain in Domain::FRESH {
        for name in domain.entity_slugs().into_iter().chain([
            domain.symbol(UnitScale::Native), domain.symbol(UnitScale::Subdivision),
        ]) {
            assert!(
                !labels.contains(&name.to_lowercase()),
                "Fresh {domain:?} label {name:?} occurs in the demo databases"
            );
        }
    }
}
