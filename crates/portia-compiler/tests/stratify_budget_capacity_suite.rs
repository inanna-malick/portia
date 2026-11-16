//! Stratified prototype **capacity** invariants: `class_balanced_quotas` /
//! `stratified_centroid_prototypes` may never return more rows than the caller's budget.
//!
//! The documented capacity laws that justify "the `-8.0` background cone stays feasible and the
//! orthonormal row-space reduction stays available" (`n_on + n_neg <= 0.625 d`, `m_cand * 3 <= 2 d`)
//! only follow if the compression stage actually honours its budget. Reserving one prototype per
//! stratum does not, once the stratum count exceeds the budget.

use portia_compiler::numerics::stratify::stratified_centroid_prototypes;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::solvers::conic::scale::class_balanced_quotas;

#[test]
fn test_class_balanced_quotas_never_overshoot_the_budget() {
    // `6` strata against `budget = 4`: one reserved prototype each would return `6` prototypes.
    let mut strata: Vec<usize> = Vec::new();
    for class in 0..6usize {
        strata.extend(std::iter::repeat_n(class, 1 + class));
    }
    let quotas = class_balanced_quotas(&strata, 4);
    let total: usize = quotas.iter().map(|&(_, q)| q).sum();
    assert_eq!(total, 4, "quotas must cap at the budget, got {quotas:?}");
    assert_eq!(quotas.len(), 4);
    // The retained strata are the four largest, deterministically id-sorted.
    assert_eq!(
        quotas.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
        vec![2, 3, 4, 5]
    );
}

#[test]
fn test_stratified_prototypes_never_overshoot_the_budget() {
    // `8` strata x `5` rows against `budget = 4` must compress to exactly `4` rows.
    let mut wide: Vec<usize> = Vec::new();
    for class in 0..8usize {
        wide.extend(std::iter::repeat_n(class, 5));
    }
    let mat = StateMatrix::from_rows(
        "eight_strata",
        &(0..wide.len())
            .map(|i| vec![1.0 + i as f64, (i % 3) as f64])
            .collect::<Vec<_>>(),
    )
    .expect("eight strata rows");

    let proto = stratified_centroid_prototypes("overshoot", &mat, &wide, 4).expect("compressed");
    assert_eq!(proto.matrix.nrows(), 4, "budget overshoot survived compression");
    assert_eq!(proto.strata.len(), 4);
    assert_eq!(proto.quotas.len(), 4);
    assert!(proto.compression_ratio > 1.0);

    // The cap must not disturb either escape hatch: `budget == 0` is the documented "no
    // compression" form and a budget that already fits keeps every stratum row-for-row.
    assert_eq!(
        stratified_centroid_prototypes("nocompress", &mat, &wide, 0)
            .expect("identity")
            .matrix
            .nrows(),
        mat.nrows()
    );
    let fitting = stratified_centroid_prototypes("fits", &mat, &wide, 40).expect("identity");
    assert_eq!(fitting.matrix.nrows(), mat.nrows());
    let fits = class_balanced_quotas(&wide, 40);
    assert_eq!(fits.iter().map(|&(_, q)| q).sum::<usize>(), 40);
    assert_eq!(fits.len(), 8, "no stratum may be dropped when it fits");
}
