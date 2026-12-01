use super::*;

#[test]
fn partitioned_lexicons_have_strictly_empty_intersection_across_train_eval_and_examples() {
    let examples = load_examples_sqlite_inventory();
    let example_idents = examples.all_identifiers_lower();
    let mut train_inv = WorldIdentifierInventory::default();
    for tree in portia_nursery::calibration_corpus(None, 24, 0x5eed, None) {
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
