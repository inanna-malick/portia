use super::*;

#[test]
fn partitioned_lexicons_have_strictly_empty_intersection_across_train_eval_and_examples() {
    const {
        assert!(TRAIN_DOMAIN_COUNT >= 24);
        assert!(EVAL_DOMAIN_COUNT >= 36);
    }
    assert!(
        domains_for_archetype(WorldPartition::CalibrationTrain, SchemaArchetype::CanonicalApp)
            .len()
            >= 6
    );
    assert!(
        domains_for_archetype(
            WorldPartition::CalibrationTrain,
            SchemaArchetype::NicheSoftwareOps
        )
        .len()
            >= 10
    );
    assert!(
        domains_for_archetype(
            WorldPartition::CalibrationTrain,
            SchemaArchetype::WildGuildAndPhysical
        )
        .len()
            >= 8
    );
    assert!(
        domains_for_archetype(WorldPartition::HeldOutEval, SchemaArchetype::CanonicalApp).len()
            >= 9
    );
    assert!(
        domains_for_archetype(
            WorldPartition::HeldOutEval,
            SchemaArchetype::NicheSoftwareOps
        )
        .len()
            >= 14
    );
    assert!(
        domains_for_archetype(
            WorldPartition::HeldOutEval,
            SchemaArchetype::WildGuildAndPhysical
        )
        .len()
            >= 13
    );

    let examples = load_examples_sqlite_inventory();
    let example_idents = examples.all_identifiers_lower();

    let mut train_inv = WorldIdentifierInventory::default();
    let mut eval_inv = WorldIdentifierInventory::default();

    for domain in 0..TRAIN_DOMAIN_COUNT {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 12, 0), (12, 18, 4), (20, 26, 6)]
                                .iter()
                                .enumerate()
                        {
                            let seed = 0x1234_5678_9ABC_DEF0_u64
                                .wrapping_add((domain * 97 + idx * 13) as u64);
                            let w_train = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                                WorldPartition::CalibrationTrain,
                                domain,
                                tables,
                                cols,
                                decoys,
                                pk,
                                quoting,
                                nullable_real,
                                topology,
                                seed,
                            ));
                            if quoting == QuotingStyle::CleanSnakeCase && cols <= 16 && decoys == 0 {
                                assert!(w_train.decoy_columns().is_empty());
                                for col in &w_train.primary_facet_cols {
                                    assert!(
                                        !col.starts_with("cal_") && !col.contains("_0"),
                                        "expected natural un-numbered CleanSnakeCase column, got {col}"
                                    );
                                }
                            }
                            train_inv.extend_from(&w_train.identifier_inventory());
                        }
                    }
                }
            }
        }
    }

    for domain in 0..EVAL_DOMAIN_COUNT {
        for &pk in &PkStorageKind::ALL {
            for &quoting in &QuotingStyle::ALL {
                for &nullable_real in &[false, true] {
                    for &topology in &RelationalTopology::ALL {
                        for (idx, &(tables, cols, decoys)) in
                            [(1, 5, 0), (3, 12, 0), (12, 18, 4), (20, 26, 6)]
                                .iter()
                                .enumerate()
                        {
                            let seed = 0x1234_5678_9ABC_DEF0_u64
                                .wrapping_add((domain * 97 + idx * 13) as u64);
                            let w_eval = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                                WorldPartition::HeldOutEval,
                                domain,
                                tables,
                                cols,
                                decoys,
                                pk,
                                quoting,
                                nullable_real,
                                topology,
                                seed,
                            ));
                            if quoting == QuotingStyle::CleanSnakeCase && cols <= 16 && decoys == 0 {
                                assert!(w_eval.decoy_columns().is_empty());
                                for col in &w_eval.primary_facet_cols {
                                    assert!(
                                        !col.starts_with("eval_") && !col.contains("_0"),
                                        "expected natural un-numbered CleanSnakeCase column, got {col}"
                                    );
                                }
                            }
                            eval_inv.extend_from(&w_eval.identifier_inventory());
                        }
                    }
                }
            }
        }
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
