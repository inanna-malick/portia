#[path = "../../../../tests/support/native_fixture.rs"]
mod native_fixture;
use native_fixture::realize_fixture;
use crate::cartridge_compile as native_api;
use super::*;
use portia_core::domain::epistemic::{EpistemicCoords, Identifiability, Resolvability, Visibility};
use serde_json::json;
use std::collections::BTreeMap;

struct Witness;
impl EpistemicEvidence for Witness {
    fn epistemic_reading(&self) -> EpistemicReading {
        EpistemicReading {
            coords: EpistemicCoords {
                visibility: Visibility::EvidenceObserved,
                identifiability: Identifiability::PointSettled,
                resolvability: Resolvability::ToolReachable,
            },
            habits: [CognitiveHabit::IsolateDistractors].into(),
        }
    }
}

pub(crate) fn fixture(d: usize) -> (ContrastiveStanceCapture, SidecarRowMatrices) {
    let habit = CognitiveHabit::IsolateDistractors;
    let mut capture = ContrastiveStanceCapture {
        habit,
        checkpoint_revision: "sha-r".into(),
        layer_idx: 2,
        hook_point: LayerHookPoint::PreMlpNormalized,
        within_domain_ridge: 0.1,
        guard_population: BTreeMap::new(),
        pairs: Vec::new(),
    };
    let mut raw = Vec::new();
    let mut gates = Vec::new();
    let mut clear = Vec::new();
    for domain in [StanceDomain::Sql, StanceDomain::Math] {
        for (i, x) in [-12., 12., 8.].into_iter().enumerate() {
            let split = if i == 2 {
                SiblingObservationSplit::DevGuard
            } else {
                SiblingObservationSplit::CalibrationFit
            };
            let world = format!("{domain:?}-{i}");
            let prompt = format!("world {world}");
            let (pair, a, b) = StancePair::measure(
                domain,
                world,
                split,
                habit,
                &prompt,
                "compile-only scaffold",
                |arm| {
                    let mut h = vec![0.; d];
                    h[0] = 20.;
                    h[1] = x;
                    if arm == prompt {
                        Ok((
                            BoundaryGrade::Fail(Witness),
                            CapturedLayerState {
                                pre_mlp: h.clone(),
                                residual: Some(h),
                            },
                        ))
                    } else {
                        h[1] += 5.;
                        h[2] += 2.;
                        Ok((
                            BoundaryGrade::Pass(Witness),
                            CapturedLayerState {
                                pre_mlp: h.clone(),
                                residual: Some(h),
                            },
                        ))
                    }
                },
            )
            .unwrap()
            .unwrap();
            if split == SiblingObservationSplit::DevGuard {
                capture
                    .guard_population
                    .entry(domain)
                    .or_default()
                    .insert(pair.world_id.clone());
            }
            capture.pairs.push(pair);
            gates.push(a.pre_mlp);
            raw.push(a.residual.unwrap());
            clear.push(b.residual.unwrap());
        }
    }
    for domain in [StanceDomain::Sql, StanceDomain::Math] {
        let world = format!("{domain:?}-protected");
        let task = format!("world {world}");
        let mut row = vec![0.; d];
        row[3] = 20.;
        let (pair, _, _) = StancePair::measure(
            domain,
            world,
            SiblingObservationSplit::DevGuard,
            habit,
            &task,
            "compile-only scaffold",
            |_| {
                Ok((
                    BoundaryGrade::Pass(Witness),
                    CapturedLayerState {
                        pre_mlp: row.clone(),
                        residual: Some(row.clone()),
                    },
                ))
            },
        )
        .unwrap()
        .unwrap();
        capture
            .guard_population
            .entry(domain)
            .or_default()
            .insert(pair.world_id.clone());
        capture.pairs.push(pair);
        gates.push(row.clone());
        raw.push(row.clone());
        clear.push(row);
    }
    let [g, a, b] = capture.tensor_keys();
    (capture, [(g, gates), (a, raw), (b, clear)].into())
}

#[test]
fn domain_whitener_solves_signed_generalized_eigensystem_and_rejects_leakage() {
    for d in [4, 32] {
        let (capture, mut matrices) = fixture(d);
        let fit = capture.fit(&matrices, "sha-r", 2).unwrap();
        assert_eq!(fit.raw_fit_rows.len(), 4);
        assert!(fit.direction[2] > 0.999 && fit.direction[1] > 0.);
        let within = [0.1, 288.1, 0.1, 0.1];
        let shift = [0., 5., 2., 0.];
        for i in 0..4 {
            assert!(
                (shift[i] * dot_f64(&shift, &fit.direction[..4])
                    - fit.eigenvalue * within[i] * fit.direction[i])
                    .abs()
                    < 1e-8
            );
        }
        let mut duplicate = capture.clone();
        duplicate.pairs[2].world_id = duplicate.pairs[0].world_id.clone();
        assert!(duplicate.fit(&matrices, "sha-r", 2).is_err());
        assert_eq!(fit.guard_outcomes[&StanceDomain::Math].unchanged_pass, 1);
        assert_eq!(fit.guard_outcomes[&StanceDomain::Sql].rescued, 1);
        assert_eq!(fit.protected_gate_rows.len(), 2);
        let mut missing = capture.clone();
        missing
            .guard_population
            .entry(StanceDomain::Math)
            .or_default()
            .insert("omitted".into());
        assert!(missing.fit(&matrices, "sha-r", 2).is_err());
        let mut regressed = capture.clone();
        regressed.pairs[6].scaffolded.verdict = StanceVerdict::Fail;
        assert!(regressed.fit(&matrices, "sha-r", 2).is_err());
        let mut no_rescues = capture.clone();
        for p in &mut no_rescues.pairs {
            if p.split == SiblingObservationSplit::DevGuard && p.raw.verdict == StanceVerdict::Fail {
                p.scaffolded.verdict = StanceVerdict::Fail;
            }
        }
        assert_eq!(no_rescues.guard_outcomes()[&StanceDomain::Math].unchanged_fail, 1);
        assert!(no_rescues.fit(&matrices, "sha-r", 2).is_err());
        let mut no_guards = capture.clone();
        no_guards
            .pairs
            .iter_mut()
            .for_each(|p| p.split = SiblingObservationSplit::CalibrationFit);
        assert!(no_guards.fit(&matrices, "sha-r", 2).is_err());
        let mut coding = capture.clone();
        let mut coding_matrices = matrices.clone();
        for i in [2, 6] {
            let mut p = coding.pairs[i].clone();
            p.domain = StanceDomain::Coding;
            coding
                .guard_population
                .entry(StanceDomain::Coding)
                .or_default()
                .insert(p.world_id.clone());
            coding.pairs.push(p);
            for rows in coding_matrices.values_mut() {
                rows.push(rows[i].clone());
            }
        }
        assert_eq!(
            coding.fit(&coding_matrices, "sha-r", 2).unwrap().direction,
            fit.direction
        );
        coding.pairs.last_mut().unwrap().split = SiblingObservationSplit::CalibrationFit;
        assert!(coding.fit(&coding_matrices, "sha-r", 2).is_err());
        let mut no_sql = capture.clone();
        for p in &mut no_sql.pairs {
            p.domain = StanceDomain::Math;
        }
        assert!(no_sql.fit(&matrices, "sha-r", 2).is_err());
        let mut bad_grade = capture.clone();
        bad_grade.pairs[0].scaffolded.verdict = StanceVerdict::Fail;
        assert!(bad_grade.fit(&matrices, "sha-r", 2).is_err());
        assert!(capture.fit(&matrices, "other", 2).is_err());
        let [_, a, b] = capture.tensor_keys();
        matrices.get_mut(&b).unwrap()[2][2] = -100.;
        assert!(capture.fit(&matrices, "sha-r", 2).is_err());
        for i in 3..6 {
            let alt = matrices[&a][i][3] + 2.;
            matrices.get_mut(&b).unwrap()[i][3] = alt;
            matrices.get_mut(&b).unwrap()[i][1] = matrices[&a][i][1];
            matrices.get_mut(&b).unwrap()[i][2] = matrices[&a][i][2];
        }
        assert!(capture
            .fit(&matrices, "sha-r", 2)
            .unwrap_err()
            .to_string()
            .contains("concordant"));
    }
}

#[test]
fn offline_pair_compiles_to_a_static_slot_without_scaffold_text() {

    use crate::numerics::activation_sidecar::write_f64_row_matrices_sidecar;
    let (capture, mut matrices) = fixture(16);
    matrices.insert(
        "negative_activations".into(),
        vec![{
            let mut x = vec![0.; 16];
            x[3] = 20.;
            x
        }],
    );
    matrices.insert("geometry.norm_weight".into(), vec![vec![1.; 16]]);
    let tmp = tempfile::tempdir().unwrap();
    let sidecar = tmp.path().join("captures.safetensors");
    write_f64_row_matrices_sidecar(
        &sidecar,
        &matrices
            .iter()
            .map(|(k, v)| (k.clone(), v.as_slice()))
            .collect::<BTreeMap<_, _>>(),
    )
    .unwrap();
    let input = tmp.path().join("input.json");
    let out = tmp.path().join("bundle.json");
    let spec = json!({
        "schema_version": crate::ir::lowered_plan::CIRCUIT_PLAN_V2_SCHEMA_VERSION,
        "placement":{"placement_kind":"static_hf_safetensors","static_mode":{"static_mode":"widened_mlp","widened_slots":1}},
        "domain_spec":{"domain":"category_discourse","require_exact_bf16_zero":false},
        "model_family":"Qwen/Qwen3-0.6B-Base", "checkpoint_revision":"sha-r", "base_intermediate_size":64,"widened_slots":1,
        "activations_safetensors":"captures.safetensors", "allow_synthetic_fixture_targets":true,
        "slot_obligations":[{"obligation_id":"stance","layer_idx":2,"contrastive_stance":capture}]
    });
    std::fs::write(&input, serde_json::to_vec(&spec).unwrap()).unwrap();
    realize_fixture(&input, true, &out).unwrap();
    let text = std::fs::read_to_string(&out).unwrap();
    let manifest: crate::wire::WireCartridgeManifestJson = serde_json::from_str(&text).unwrap();
    assert_eq!(manifest.permanent_static.len(), 1);
    assert!(manifest.banks.is_empty());
    assert!(!text.contains("compile-only scaffold") && !text.contains("prompt_sha256"));

    use crate::cartridge_compile::category_v2::stance_capture::{
        StanceCollector, StanceProbeConfig,
    };
    let [gate, raw, clear] = capture.tensor_keys();
    for (domain, name) in [
        (StanceDomain::Sql, "sql.json"),
        (StanceDomain::Math, "math.json"),
    ] {
        let mut producer = StanceCollector::new(
            StanceProbeConfig {
                habit: capture.habit,
                scaffold: "compile-only scaffold".into(),
                within_domain_ridge: capture.within_domain_ridge,
                out_json: tmp.path().join(name),
            },
            domain,
            capture.checkpoint_revision.clone(),
            capture.layer_idx,
        )
        .unwrap();
        for (i, p) in capture
            .pairs
            .iter()
            .enumerate()
            .filter(|(_, p)| p.domain == domain)
        {
            let task = format!("world {}", p.world_id);
            assert!(producer
                .observe(p.world_id.clone(), p.split, &task, |text| {
                    let (grade, residual) = if text == task {
                        (
                            if p.raw.verdict == StanceVerdict::Pass {
                                BoundaryGrade::Pass(Witness)
                            } else {
                                BoundaryGrade::Fail(Witness)
                            },
                            &matrices[&raw][i],
                        )
                    } else {
                        (BoundaryGrade::Pass(Witness), &matrices[&clear][i])
                    };
                    Ok((
                        grade,
                        CapturedLayerState {
                            pre_mlp: matrices[&gate][i].clone(),
                            residual: Some(residual.clone()),
                        },
                    ))
                })
                .unwrap());
        }
        producer.finish().unwrap();
        assert!(!std::fs::read_to_string(tmp.path().join(name))
            .unwrap()
            .contains("compile-only scaffold"));
    }
    let mut files = spec;
    files["slot_obligations"][0]["contrastive_stance"] =
        json!({"math":"math.json","sql":"sql.json"});
    let geometry: BTreeMap<_, _> = matrices
        .iter()
        .filter(|(k, _)| !k.starts_with("stance."))
        .map(|(k, v)| (k.clone(), v.as_slice()))
        .collect();
    write_f64_row_matrices_sidecar(&sidecar, &geometry).unwrap();
    std::fs::write(&input, serde_json::to_vec(&files).unwrap()).unwrap();
    realize_fixture(&input, true, &out).unwrap();
    let compiled: crate::wire::WireCartridgeManifestJson =
        serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(manifest.permanent_static, compiled.permanent_static);
    let source = tmp.path().join("sql.json");
    let mut sql: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&source).unwrap()).unwrap();
    sql["sidecar"]["logical_capture_sha256"] = json!("0".repeat(64));
    std::fs::write(source, serde_json::to_vec(&sql).unwrap()).unwrap();
    assert!(realize_fixture(&input, true, &out).is_err());
}
