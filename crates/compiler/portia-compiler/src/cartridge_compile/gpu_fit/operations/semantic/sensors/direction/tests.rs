use super::*;
use crate::lowering::CaptureBankSpan;
use portia_core::CartridgeBank;

fn histories() -> Vec<CaptureHistory> {
    ["a", "a", "b", "guard"]
        .into_iter()
        .enumerate()
        .flat_map(|(i, world)| {
            [EvidenceRole::Positive, EvidenceRole::Negative]
                .into_iter()
                .enumerate()
                .map(move |(j, role)| CaptureHistory {
                    world_id: world.into(),
                    pack: "sql".into(),
                    role,
                    fold: if world == "guard" {
                        EvidenceFold::Guard
                    } else {
                        EvidenceFold::Fit
                    },
                    intervention: None,
                    spans: vec![CaptureBankSpan {
                        requested_bank: CartridgeBank::OrientTrunk,
                        bank: CartridgeBank::Base,
                        token_ids: vec![10 + i as u32 * 2 + j as u32],
                    }],
                })
        })
        .collect()
}

fn sample(
    tapes: &[CaptureHistory],
    rows: &[[f64; 2]],
    fixed: Option<&[f64]>,
) -> Result<Measurement> {
    let observations: Vec<_> = tapes
        .iter()
        .zip(rows)
        .map(|(h, r)| (h, r.as_slice()))
        .rev()
        .collect();
    measure(
        &BTreeSet::from([[0, 1], [2, 3], [4, 5], [6, 7]]),
        &PhysicalFitHistories { tapes: tapes.to_vec(), ..Default::default() },
        &observations,
        fixed,
    )
}

#[test]
fn signed_sensor_balances_worlds_and_checks_every_guard_on_the_fixed_axis() {
    let t = histories();
    let mut rows = [
        [4., 2.],
        [2., 2.],
        [7., 4.],
        [5., 4.],
        [6., 8.],
        [6., 4.],
        [100., 2.],
        [3., 2.],
    ];
    let fit = sample(&t, &rows, None).unwrap();
    assert_eq!(fit.fit_mean, [1., 2.]);
    assert_eq!(fit.fit_norm, 5f64.sqrt());
    assert_eq!(fit.axis, [1. / 5f64.sqrt(), 2. / 5f64.sqrt()]);
    assert_eq!(fit.projections.len(), 4);
    assert!(fit.projections.last().unwrap()[3] > 0.);
    rows[6] = [3., 900.];
    let changed = sample(&t, &rows, None).unwrap();
    assert_eq!(fit.axis, changed.axis);
    assert_ne!(fit.sources, changed.sources);
    rows[6] = [2., 2.];
    assert!(sample(&t, &rows, None)
        .unwrap_err()
        .to_string()
        .contains("reverses"));
    rows[6] = [4., 2.];
    // An altered deployed group cannot compensate for reversed guard response by refitting the axis.
    assert!(sample(&t, &rows, Some(&[-1., 0.]))
        .unwrap_err()
        .to_string()
        .contains("reverses"));
}

#[test]
fn sensor_rejects_cross_world_guards_and_reused_or_reversed_histories() {
    let rows = [[1., 1.]; 8];
    for (index, mutation) in [(0, "fold"), (1, "world"), (2, "role"), (3, "prefix")] {
        let mut t = histories();
        match mutation {
            "fold" => {
                t[0].fold = EvidenceFold::Guard;
                t[1].fold = EvidenceFold::Guard;
            }
            "world" => t[1].world_id = "another".into(),
            "role" => t[2].role = EvidenceRole::Negative,
            _ => t[3].spans = t[2].spans.clone(),
        }
        assert!(sample(&t, &rows, None).is_err(), "bad case {index}");
    }
    let t = histories();
    let observed: Vec<_> = t
        .iter()
        .zip(&rows)
        .map(|(h, r)| (h, r.as_slice()))
        .collect();
    assert!(
        measure(&BTreeSet::from([[0, 1], [6, 7]]), &PhysicalFitHistories { tapes: t.clone(), ..Default::default() }, &observed[1..], None)
            .unwrap_err()
            .to_string()
            .contains("absent")
    );
}
