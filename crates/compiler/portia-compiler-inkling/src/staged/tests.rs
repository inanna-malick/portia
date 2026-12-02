use super::*;
use crate::InklingCompilerError;
use portia_arch::wire::fitting::{FitDisposition, FitOmission};
use serde_json::json;
use std::collections::BTreeSet;

fn fixture() -> StageCapture {
    let stage = |bank: &str, visit, history: &[&str]| {
        let rows=["fit","guard"].map(|fold|json!({
            "id":fold,"repo":fold,"episode":format!("ep-{fold}"),"fold":fold,
            "pivot":"k_div_pre_cursor","preferred_token_id":101,"competitor_token_id":100,
            "spans":history.iter().enumerate().map(|(i,b)|json!({"token_ids":[i as u32+1],"bank":b})).collect::<Vec<_>>()
        }));
        json!({"target":bank,"visit_step":visit,"histories":rows})
    };
    serde_json::from_value(json!({"checkpoint_sha256":"a".repeat(64),"stages":[
        stage("ExoPayload:read",47,&["ExoRole:implementer","ExoPayload:read"]),
        stage("ExoRole:implementer",10,&["ExoRole:implementer"]),
        {"target":"ExoPlan:fork","visit_step":34,"histories":[]}
    ]}))
    .unwrap()
}
fn selection(enable: &[&str], disable: &[&str]) -> StageSelection {
    let set = |v: &[&str]| {
        v.iter()
            .map(|s| s.parse().unwrap())
            .collect::<BTreeSet<_>>()
    };
    StageSelection::WindTunnelRapid {
        enable: set(enable),
        disable: set(disable),
        knobs: None,
    }
}

#[test]
fn parse_targets_and_close_dependencies_before_capture() {
    for target in [
        "ExoRole(implementer)",
        "ExoPlan:fold",
        "ExoPayload:python",
        "VocabIsa",
        "QuietAlcoves",
        "L23Antitilt",
    ] {
        let t: InklingTarget = target.parse().unwrap();
        assert_eq!(t.to_string().parse::<InklingTarget>().unwrap(), t);
    }
    for invalid in [
        "ExoPlan:python",
        "OrientTrunk",
        "ExoPayload(result)",
        "ExoRole(foo)",
        "Base",
    ] {
        assert!(invalid.parse::<InklingTarget>().is_err());
    }
    let capture = fixture();
    assert!(capture.validate().is_ok());
    let sel = selection(&["ExoPayload:read"], &[]);
    assert_eq!(sel.selected(&capture).unwrap().len(), 2);
    assert!(selection(&["ExoPayload:read"], &["ExoRole:implementer"])
        .selected(&capture)
        .is_err());
}

#[test]
fn reject_shared_folds_and_missing_release_brakes() {
    let mut c = fixture();
    assert!(c.verify_release_recipe().is_err());
    c.stages[0].histories[1].repo = "fit".into();
    assert!(c.validate().is_err());
    c.stages[0].histories[1].repo = "guard".into();
    c.stages[0].histories[1].episode = "ep-fit".into();
    assert!(c.validate().is_err());
}

struct AnalyticalDriver {
    calls: usize,
}
impl InklingStageDriver for AnalyticalDriver {
    fn forward(&mut self, r: &ForwardRequest<'_>) -> Result<ForwardResponse, InklingCompilerError> {
        self.calls += 1;
        let rows = r
            .histories
            .iter()
            .map(|history| {
                let mut x = vec![0.2, 1., 0.5];
                let gradients = vec![1., 0.8, 0.6];
                let mut z = 0.;
                for span in history.spans {
                    if let Some(m) = r.predecessor_manifest {
                        if let Some(sites) = m.banks.get(&portia_core::WireBankKey(span.bank)) {
                            for entry in sites.values().flatten() {
                                let dot = |w: &[f32]| {
                                    x.iter()
                                        .zip(w)
                                        .map(|(&v, &a)| v * f64::from(a))
                                        .sum::<f64>()
                                };
                                let act = crate::softcapped_swiglu(
                                    dot(&entry.w_gate[0]),
                                    dot(&entry.w_up[0]),
                                    4.,
                                    25.,
                                );
                                for (d, v) in x.iter_mut().enumerate() {
                                    let dh = f64::from(entry.w_down[d][0]) * act;
                                    *v += dh;
                                    z += gradients[d] * dh;
                                }
                            }
                        }
                    }
                }
                let margin = 30.0_f64 * (z / 30.0_f64).tanh();
                StageObservation {
                    id: history.id.to_owned(),
                    mlp_in: x.clone(),
                    resid_post: x.clone(),
                    h_final: x,
                    margin_cotangent: gradients,
                    preferred_logit: margin,
                    competitor_logit: 0.,
                    margin,
                    logits: Vec::new(),
                    l23_attention_input: None,
                    router_scores: None,
                    router_top8: None,
                }
            })
            .collect();
        Ok(ForwardResponse {
            checkpoint_sha256: r.checkpoint_sha256.into(),
            observations: rows,
            worker_pid: 7,
            model_loads: 1,
            max_weight_drift: 0.,
        })
    }
}
#[test]
fn fitted_receivers_replay_through_predecessor_and_typed_omissions() {
    let mut driver = AnalyticalDriver { calls: 0 };
    let result = compile_staged(&fixture(), &selection(&[], &[]), 4, None, &mut driver).unwrap();
    let receipt = result.manifest.compilation.as_ref().unwrap();
    assert_eq!(
        receipt.stages["ExoPlan:fork@34"],
        FitDisposition::Omitted {
            reason: FitOmission::NoFitPositive
        }
    );
    assert_eq!(result.receipt.stages.len(), 2);
    assert!(result.receipt.stages[0].predecessor_sha256.is_none());
    let payload = &result.receipt.stages[1];
    assert!(payload.predecessor_sha256.is_some());
    assert!(payload.guard[0].deployed_margin > payload.guard[0].stock_margin);
    assert!(driver.calls >= 5);
    result.manifest.verify_schema_integrity().unwrap();
}

#[test]
fn gate1_uses_independent_background_repositories_and_off_cursor_gains() {
    let mut capture = fixture();
    let mut stage = capture.stages.remove(1);
    let mut background = stage.histories[1].clone();
    background.pivot = Pivot::OffCursor;
    background.spans[0].bank = portia_core::CartridgeBank::Base;
    for i in 0..199 {
        let mut row = background.clone();
        row.id = format!("control-{i}");
        row.repo = row.id.clone();
        stage.histories.push(row);
    }
    capture.stages = vec![stage];
    let mode = StageSelection::WindTunnelRapid {
        enable: BTreeSet::new(),
        disable: BTreeSet::new(),
        knobs: Some(InklingFitKnobs {
            target_margin: 0.5,
            conformal_alpha: 0.005,
        }),
    };
    let run = |c: &StageCapture| {
        compile_staged(c, &mode, 4, None, &mut AnalyticalDriver { calls: 0 }).unwrap()
    };
    let evidence = run(&capture).receipt.stages.remove(0);
    assert!(evidence.gate1_certified);
    assert!(
        matches!(evidence.calibration["margin_gain"],crate::ConformalGuardAudit::Calibrated{ref threshold} if threshold.n_bg==199)
    );
    for h in &mut capture.stages[0].histories[2..] {
        h.repo = "shared-control-repo".into();
    }
    let evidence = run(&capture).receipt.stages.remove(0);
    assert!(!evidence.gate1_certified);
    assert!(matches!(
        evidence.calibration["margin_gain"],
        crate::ConformalGuardAudit::InsufficientSupport {
            background_repos: 1,
            ..
        }
    ));
    capture.stages[0].histories[2].spans[0].bank = capture.stages[0].target.bank().unwrap();
    let result = compile_staged(&capture, &mode, 4, None, &mut AnalyticalDriver { calls: 0 });
    assert!(result
        .err()
        .unwrap()
        .to_string()
        .contains("off-cursor leakage"));
}

#[test]
fn payload_hinges_consume_a_single_starter() {
    let mut capture = fixture();
    capture.stages[0].histories[0]
        .spans
        .last_mut()
        .unwrap()
        .token_ids
        .push(5);
    assert!(capture
        .validate()
        .unwrap_err()
        .to_string()
        .contains("one-token"));
}
