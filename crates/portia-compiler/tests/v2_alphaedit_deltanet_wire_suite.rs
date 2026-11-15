//! `AlphaEdit+` SOC Slack, `DeltaNet` Zero-`\beta` Scrubber, & `WireCartridgeManifestJson` Wire Roundtrip.

use portia_compiler::concolic::ConcolicMapElitesArchive;
use portia_compiler::ir::{HostSpan, Locus, Organ};
use portia_compiler::lowering::{
    compile_circuit, CaptureRegistry, ModelGeometryTables, RuleCaptureData,
};
use portia_compiler::numerics::sod::ChordalAngleRad;
use portia_compiler::numerics::subspace::OrthonormalSubspace;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::solvers::clarabel_ternary::{compile_coupled_ternary_pair, CursorPolarity};
use portia_compiler::solvers::deltanet_scrub::{
    compile_deltanet_head_partition_scrubber, DeltaNetGateLayer,
};
use portia_compiler::solvers::V2SolverConfig;
use portia_compiler::wire::WireCartridgeManifestJson;
use portia_core::{CartridgeBank, GrammarCartridgeSpec, LayerIndex, Mode, NonEmptyLiterals};

#[test]
fn test_alphaedit_plus_slack_and_deltanet_zero_beta_and_v1_wire_roundtrip() {
    let d = 48;
    let mut q_conflict_row = vec![0.0; d];
    q_conflict_row[0] = 1.0;
    let q_preserve = OrthonormalSubspace::from_row_space_svd(
        "conflict",
        &StateMatrix::from_rows("q", &[q_conflict_row]).unwrap(),
        1e-6,
        1,
    )
    .unwrap();

    let mut xp = vec![0.0; d];
    xp[0] = 3.0;
    xp[4] = 2.0;
    let mut xn = vec![0.0; d];
    xn[0] = -3.0;
    xn[4] = 2.0;
    let on_m = StateMatrix::from_rows("on", &[xp.clone()]).unwrap();
    let off_m = StateMatrix::from_rows("off", &[xn]).unwrap();
    let mut h = vec![0.0; d];
    h[2] = 10.0;
    let res_m = StateMatrix::from_rows("res", &[h]).unwrap();
    let mut tdir = vec![0.0; d];
    tdir[3] = 1.0;

    let strict_res = compile_coupled_ternary_pair(
        "conflict_rule",
        0,
        1,
        &on_m,
        &[CursorPolarity::PlusOne],
        &res_m,
        &off_m,
        &tdir,
        ChordalAngleRad::new(0.25),
        Some(&q_preserve),
        None,
        &V2SolverConfig::default(),
    );
    assert!(
        strict_res.is_err(),
        "StrictZeroCone must reject pure conflict"
    );

    let slack_cfg = V2SolverConfig::dynamic_span_with_slack(4.5);
    let slack_res = compile_coupled_ternary_pair(
        "conflict_rule",
        0,
        1,
        &on_m,
        &[CursorPolarity::PlusOne],
        &res_m,
        &off_m,
        &tdir,
        ChordalAngleRad::new(0.25),
        Some(&q_preserve),
        None,
        &slack_cfg,
    )
    .expect("AlphaEdit+ BoundedSocSlack must solve cleanly");
    assert!(slack_res.preserve_leak_gate_bf16 <= 4.55);

    let mut wa = vec![vec![0.0; d]; 4];
    let mut wb = vec![vec![0.0; d]; 4];
    for h_i in 0..4 {
        wa[h_i][10 + h_i] = 1.5;
        wb[h_i][20 + h_i] = 1.5;
    }
    let dn = DeltaNetGateLayer {
        layer_idx: 18,
        hidden_dim: d,
        num_heads: 4,
        input_norm_scale: vec![1.0; d],
        w_a_proj: StateMatrix::from_rows("wa", &wa).unwrap(),
        w_b_proj: StateMatrix::from_rows("wb", &wb).unwrap(),
        a_log: None,
        dt_bias: None,
        w_z_head_means: None,
    };
    let scrub = compile_deltanet_head_partition_scrubber(
        "scrub_test",
        0,
        1,
        &dn,
        &[0, 1],
        &[2],
        ChordalAngleRad::new(0.35),
        &on_m,
        &[CursorPolarity::PlusOne],
        &res_m,
        &off_m,
        None,
        None,
        &slack_cfg,
    )
    .unwrap();
    assert!(scrub.min_flush_head_da > 0.25);
    assert!(scrub.max_lock_head_da < -0.10);
    assert!(scrub.max_beta_crosstalk < 5e-2);

    let probe_high = Locus::new();
    let read_low = Locus::new();
    let fork_organ = Organ::ResidualRotation {
        layer: LayerIndex::new(22),
        target_dir: tdir,
        angle: ChordalAngleRad::new(0.3),
    };
    let r_high = probe_high
        .drives(fork_organ.clone())
        .mounted_on(
            HostSpan::dynamic_bank(CartridgeBank::OrientTrunk).with_mode_grammar(
                Mode::Probe,
                GrammarCartridgeSpec::LiteralSet(NonEmptyLiterals::from_nonempty(
                    " PROBE".to_string(),
                    std::iter::empty(),
                )),
            ),
        )
        .named("probe_high");
    let mut xp2 = vec![0.0; d];
    xp2[1] = 3.0;
    let r_low = read_low
        .drives(fork_organ)
        .mounted_on(HostSpan::dynamic_bank(CartridgeBank::OrientTrunk))
        .named("read_low");

    let program_circuit = r_high.inhibits(r_low);
    let mut reg = CaptureRegistry::new();
    reg.bind_locus_slice(
        probe_high,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            on_m.clone(),
            res_m.clone(),
            off_m.clone(),
            V2SolverConfig::default(),
        ),
    );
    reg.bind_locus_slice(
        read_low,
        LayerIndex::new(22),
        RuleCaptureData::standard_positive(
            StateMatrix::from_rows("on2", &[xp2]).unwrap(),
            res_m,
            off_m,
            V2SolverConfig::default(),
        ),
    );

    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3.5-0.8B-Base".to_string(),
        base_intermediate_size: 3584,
        widened_slot_capacity: 64,
        ..Default::default()
    };
    let compiled = compile_circuit(&program_circuit, &reg, &geom).unwrap();
    assert_eq!(compiled.allocated[0].rel_slot_lo, 0);
    assert_eq!(compiled.allocated[1].rel_slot_lo, 2);
    assert!(compiled.manifest.mode_grammars.contains_key(&Mode::Probe));

    let orient_key = portia_core::WireBankKey(portia_core::CartridgeBank::OrientTrunk);
    let low_entry = &compiled.manifest.banks[&orient_key][&LayerIndex::new(22)][1];
    let g_low_on_high: f64 = low_entry.w_gate[0]
        .iter()
        .zip(&xp)
        .map(|(&w, &x)| (w as f64) * x)
        .sum();
    assert!(g_low_on_high <= -8.0 + 1e-2);

    let json_str = serde_json::to_string(&compiled.manifest).unwrap();
    let parsed = WireCartridgeManifestJson::from_json_str(&json_str).unwrap();
    for entries in parsed.banks[&orient_key].values() {
        for e in entries {
            e.verify_dimensions(d).unwrap();
        }
    }

    let lens = &compiled.concolic_lenses["probe_high"];
    let mut archive = ConcolicMapElitesArchive::new();
    let mut near_break = vec![0.0; d];
    near_break[0] = -0.2;
    near_break[5] = 1.0;
    assert!(archive.observe(lens, 0.5, "adversarial_mutation_1", &near_break));
    assert!(archive.elites_sorted_by_break_proximity()[0].cliff_margin < 0.0);
}

#[test]
fn deltanet_scrub_target_hat_is_the_pre_quantization_intent_not_the_compiled_w_down() {
    use portia_compiler::numerics::l2_norm;

    let d = 48usize;
    let mut wa = vec![vec![0.0; d]; 4];
    let mut wb = vec![vec![0.0; d]; 4];
    for h_i in 0..4 {
        wa[h_i][10 + h_i] = 1.5;
        wb[h_i][20 + h_i] = 1.5;
    }
    let dn = DeltaNetGateLayer {
        layer_idx: 18,
        hidden_dim: d,
        num_heads: 4,
        input_norm_scale: vec![1.0; d],
        w_a_proj: StateMatrix::from_rows("wa", &wa).unwrap(),
        w_b_proj: StateMatrix::from_rows("wb", &wb).unwrap(),
        a_log: Some(vec![0.0, 0.8, 0.2, 0.1]),
        dt_bias: Some(vec![0.1, 0.3, 0.0, 0.0]),
        w_z_head_means: None,
    };
    let mut xp = vec![0.0; d];
    xp[0] = 3.0;
    xp[10] = 2.0;
    let mut xn = vec![0.0; d];
    xn[0] = -3.0;
    xn[20] = 2.0;
    let mut h_res = vec![0.0; d];
    h_res[2] = 10.0;
    let on_m = StateMatrix::from_rows("on", &[xp]).unwrap();
    let off_m = StateMatrix::from_rows("off", &[xn]).unwrap();
    let res_m = StateMatrix::from_rows("res", &[h_res]).unwrap();
    let cfg = V2SolverConfig::default();

    let scrub = |theta: f64| {
        compile_deltanet_head_partition_scrubber(
            "scrub_probe",
            0,
            1,
            &dn,
            &[0, 1],
            &[2],
            ChordalAngleRad::new(theta),
            &on_m,
            &[CursorPolarity::PlusOne],
            &res_m,
            &off_m,
            None,
            None,
            &cfg,
        )
        .expect("scrubber solves")
    };
    let (small, large) = (scrub(0.22), scrub(0.44));

    assert_eq!(small.target_hat, large.target_hat);
    assert!((l2_norm(&small.target_hat) - 1.0).abs() < 1e-9);
    let wd = |s: &portia_compiler::solvers::deltanet_scrub::CompiledDeltaNetScrubPair| -> f64 {
        let col: Vec<f64> = s
            .pair
            .tangential_slot
            .w_down
            .iter()
            .map(|v| v.to_f64())
            .collect();
        l2_norm(&col)
    };
    assert!(
        wd(&large) > 1.5 * wd(&small),
        "the compiled leg must carry the impulse scale the intent does not"
    );
}
