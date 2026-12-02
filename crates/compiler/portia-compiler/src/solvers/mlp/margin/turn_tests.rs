//! Check the deployed BF16 turn against independently supplied residuals and signed logits.
use super::*;
use crate::numerics::StateMatrix;
use crate::wire::MarginAssistAudit;

const MARGINS: [f64; 5] = [-1.5, -1.25, -0.5, 0.5, 1.];
const AXIS: [f64; 4] = [0., 0., 0., 1.];

#[test]
fn registered_floor_drives_only_deficient_measured_pivots() {
    use crate::cartridge_compile::gpu_fit::{EvidenceFold, EvidenceRole};
    use crate::lowering::{CaptureHistory, StagePass};

    let history = |i, fold, role| CaptureHistory {
        world_id: format!("margin-{i}"),
        pack: "margin".into(),
        fold,
        role,
        spans: vec![],
        intervention: None,
    };
    let logits = [0.5, 5., 0.5, 5.];
    let pivots = (0..4)
        .map(|i| {
            history(
                i,
                if i < 2 {
                    EvidenceFold::Fit
                } else {
                    EvidenceFold::Guard
                },
                EvidenceRole::Positive,
            )
        })
        .collect::<Vec<_>>();
    let holds = [
        history(4, EvidenceFold::Fit, EvidenceRole::Negative),
        history(5, EvidenceFold::Guard, EvidenceRole::Negative),
    ];
    let off = matrix(&[[1., 0., 0., 0.]; 2]);
    let cap = RuleCaptureData::standard_positive(
        matrix(&logits.map(|m| [1., m, 1., 0.])),
        matrix(&[[1., 0., 0., 0.]; 4]),
        off.clone(),
        Default::default(),
    );
    let measured = observed::MarginRows::from_capture(
        StagePass::Predecessors,
        &cap,
        &logits,
        &pivots,
        &holds,
        1.,
    )
    .unwrap();
    let env = measured
        .fit(&super::tests::test_rail(), vec![1., 0., 0., 0.])
        .unwrap();
    assert_eq!((env.target_margin, env.saturation_deficit), (1., 0.5));
    let (slots, audit, _) = env
        .compile(&cap, &off, Some(&logits), &AXIS, 4f64.to_radians(), 8, 0)
        .unwrap();
    assert_eq!((audit.deficient_pivots, audit.clear_pivots), (2, 2));
    assert_eq!(audit.saturated_turns.unwrap().pivots.get(), 2);
    for (i, &margin) in logits.iter().enumerate() {
        let write = slots.eval_delta_h(cap.on_cursor_pre_mlp.row(i)).unwrap();
        assert_eq!(write[3] > 0.05, margin < 1.);
    }
    // The guard prediction crosses +1 even though its error is within the
    // 0.01-logit tolerance for this saturation deficit.
    let held_logits = [0.5, 5., 0.998, 5.];
    let wrong_side = RuleCaptureData::standard_positive(
        matrix(&[0.5, 5., 1.002, 5.].map(|m| [1., m, 1., 0.])),
        matrix(&[[1., 0., 0., 0.]; 4]),
        off,
        Default::default(),
    );
    let guard = observed::MarginRows::from_capture(
        StagePass::Predecessors,
        &wrong_side,
        &held_logits,
        &pivots,
        &holds,
        1.,
    )
    .unwrap();
    assert!(guard.verify(&env).is_err());
    let mut substituted = env;
    substituted.target_margin = 0.;
    assert!(measured.verify(&substituted).is_err());
}

fn matrix(rows: &[[f64; 4]]) -> StateMatrix {
    StateMatrix::from_rows(
        "margin turn fixture",
        &rows.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .unwrap()
}

fn compile_turns(residuals: &[[f64; 4]; 5]) -> Result<MarginAssistAudit, V2CompilerError> {
    let env = MarginAssistCapture {
        native_margin_readout: vec![0., 1., 0., 0.],
        unit_bias_readout: vec![1., 0., 0., 0.],
        commitment_readout: vec![0., 0., 1., 0.],
        homogeneous_rail: None,
        fit_scale: None,
        target_margin: 0.,
        saturation_deficit: 1.,
    };
    let gates = matrix(&MARGINS.map(|m| [1., m, 1., 0.]));
    let released = matrix(&[[1., -1.5, 0., 0.], [1., 0.5, 0., 0.]]);
    let cap = RuleCaptureData::standard_positive(
        gates,
        matrix(residuals),
        released.clone(),
        Default::default(),
    );
    let (_, audit, _) = env.compile(
        &cap,
        &released,
        Some(&MARGINS),
        &AXIS,
        4.0_f64.to_radians(),
        8,
        0,
    )?;
    Ok(audit)
}

// The four-degree actuator is calibrated at unit radius. Redistribute the
// compensating radius change over clear controls so the mean stays exactly one.
fn orthogonal(saturated_radius: f64, partial_radius: f64) -> [[f64; 4]; 5] {
    let clear_radius = (4. - saturated_radius - partial_radius) / 2.;
    [
        [1., 0., 0., 0.],
        [0., saturated_radius, 0., 0.],
        [0., 0., partial_radius, 0.],
        [clear_radius, 0., 0., 0.],
        [0., clear_radius, 0., 0.],
    ]
}

#[test]
fn reports_actual_bf16_saturated_and_partial_turns() {
    let audit = compile_turns(&orthogonal(1., 1.)).unwrap();
    let observed = audit.saturated_turns.unwrap();
    assert_eq!(observed.pivots.get(), 2);
    assert_eq!(
        (
            audit.deficient_pivots,
            audit.clear_pivots,
            audit.released_rows
        ),
        (3, 2, 2)
    );
    assert!((audit.requested_microturn_degrees - 4.).abs() < 1e-12);

    // At the unit pivots the two active hinges subtract to exactly one unit.
    // The independently rounded orthogonal increment gives atan(delta/radius).
    let increment = bf16::from_f64(4.0_f64.to_radians().tan()).to_f64();
    let saturated = increment.atan().to_degrees();
    assert!((saturated - 4.).abs() > 1e-3);
    for measured in [observed.min_degrees, observed.max_degrees] {
        assert!(
            (measured - saturated).abs() < 1e-9,
            "{measured} vs {saturated}"
        );
    }
    let half = (increment / 2.).atan().to_degrees();
    assert!((audit.max_unsaturated_turn_degrees - half).abs() < 1e-9);
    let requested_half = (4.0_f64.to_radians().tan() / 2.).atan().to_degrees();
    assert!(
        (audit.max_unsaturated_overshoot_degrees - (half - requested_half).max(0.)).abs() < 1e-9
    );

    // A modestly shorter partial residual stays within its allowed turn while
    // recording a positive deviation from the registered four-degree curve.
    let shorter = compile_turns(&orthogonal(1., 0.875)).unwrap();
    let measured_half = (increment / 2. / 0.875).atan().to_degrees();
    assert!(measured_half > requested_half);
    assert!(
        (shorter.max_unsaturated_overshoot_degrees - (measured_half - requested_half)).abs() < 1e-9
    );
}

#[test]
fn rejects_a_parallel_saturated_delta_with_zero_physical_turn() {
    let mut residuals = orthogonal(1., 1.);
    residuals[1] = AXIS;
    let err = compile_turns(&residuals).unwrap_err().to_string();
    assert!(err.contains("saturated margin pivot 1 rotated"), "{err}");
}

#[test]
fn checks_each_saturated_pivot_against_its_own_radius() {
    for radius in [2., 0.5] {
        let err = compile_turns(&orthogonal(radius, 1.))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("saturated margin pivot 1 rotated"),
            "radius {radius}: {err}"
        );
    }
}

#[test]
fn rejects_an_unsaturated_turn_that_overshoots_its_measured_deficit() {
    // The applied turn is about 3.2 degrees, below the global maximum but too
    // large for a half-deficit cursor. The saturated controls remain near four.
    let err = compile_turns(&orthogonal(1., 0.625))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("unsaturated margin pivot") && err.contains("overshot"),
        "{err}"
    );
}
