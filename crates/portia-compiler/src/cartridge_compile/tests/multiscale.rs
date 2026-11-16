//! Cross-scale (`d = 2048` / `2560`) end-to-end `compile` + independent wire-bisimulation
//! re-verification (`cartridge_compile::scale_tests_multiscale`).

use crate::cartridge_compile::*;
use crate::lowering::compile_circuit;
use crate::wire::WireCartridgeManifestJson;

const MULTISCALE_TRUNKS: [(usize, usize); 2] = [(2048, 6144), (2560, 9216)];

#[test]
fn compile_multiscale_episode_reverifies_from_the_written_manifest() {
    for (d, base_inter) in MULTISCALE_TRUNKS {
        let tmp = tempfile::tempdir().unwrap();
        let mut spec = super::scale::episode_spec(d, 40);
        spec.base_intermediate_size = Some(base_inter);
        let in_path = super::scale::write_spec(tmp.path(), "multiscale.json", &spec);
        let out_path = tmp.path().join("multiscale_out.json");

        let (cartridge, prov) = compile_cartridge_for_tables_with_bindings(
            &in_path,
            None,
            None,
            CompileSessionMutability::ReadWrite,
            &SchemaColumnBindings::default(),
            TargetReadoutPolicy::ProductionCheckpointOnly,
            &out_path,
        )
        .unwrap_or_else(|e| panic!("d = {d} episode must compile: {e}"));

        assert!(prov.bisim.bisimulation_holds(), "d = {d} bisimulation failed");
        assert_eq!(prov.hidden_dim, d);
        assert_eq!(cartridge.base_intermediate_size, base_inter);
        assert!(prov.bisim.min_positive_gate_pre_silu >= 3.0);
        assert!(prov.bisim.max_negative_gate_pre_silu <= -7.95);
        assert!(prov.bisim.max_negative_swiglu_leak_l2 < 0.25);
        assert!(prov.bisim.min_positive_chordal_cosine > 0.0);
        assert!(prov.bisim.mode_decode.checked() > 0, "d = {d} decoded nothing");
        assert_eq!(
            prov.bisim.mode_decode.matches(),
            prov.bisim.mode_decode.checked()
        );

        let emitted =
            WireCartridgeManifestJson::from_json_str(&std::fs::read_to_string(&out_path).unwrap())
                .expect("written manifest must round-trip");
        let stamp = emitted.bisimulation_receipt.as_ref().unwrap().clone();
        let prep = crate::cartridge_compile::regime::prepare_compile_inputs(
            &in_path,
            None,
            None,
            CompileSessionMutability::ReadWrite,
            &SchemaColumnBindings::default(),
            TargetReadoutPolicy::ProductionCheckpointOnly,
        )
        .expect("prepare inputs");
        let mut lowered =
            crate::cartridge_compile::elaborate::elaborate_circuit_and_geometry(&prep).expect("lower geometry");
        let compiled =
            compile_circuit(&lowered.circuit, &lowered.registry, &lowered.geom).expect("recompile");
        let obs = crate::cartridge_compile::pipeline::bisimulation_obligations_from_compile(
            &prep,
            &mut lowered,
            &compiled.allocated,
            &compiled.resolved_target_dirs,
            &emitted,
        )
        .expect("obligations");
        let rerun = verify_wire_cartridge_bisimulation(&emitted, &prep.capture, &obs)
            .expect("independent wire re-verification");

        assert!(rerun.bisimulation_holds(), "d = {d} re-verification failed");
        assert_eq!(rerun.positive_rows_checked, stamp.positive_rows_checked);
        assert_eq!(rerun.negative_rows_checked, stamp.negative_rows_checked);
        assert_eq!(rerun.mode_decode.checked(), stamp.mode_decode.checked());
        assert_eq!(rerun.mode_decode.matches(), stamp.mode_decode.matches());
        assert!(
            (rerun.min_positive_chordal_cosine - stamp.min_positive_chordal_cosine).abs() < 1e-12,
            "d = {d} min_positive_chordal_cosine drift: rerun={} vs stamp={}",
            rerun.min_positive_chordal_cosine,
            stamp.min_positive_chordal_cosine
        );
    }
}

#[test]
fn compile_fails_closed_when_a_wide_capture_omits_base_intermediate_size() {
    let tmp = tempfile::tempdir().unwrap();
    let bindings = SchemaColumnBindings::default();

    let mut wide = super::scale::episode_spec(2048, 8);
    wide.base_intermediate_size = None;
    let wide_path = super::scale::write_spec(tmp.path(), "wide_no_base_inter.json", &wide);
    let err = compile_cartridge_for_tables_with_bindings(
        &wide_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        &bindings,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &tmp.path().join("wide_out.json"),
    )
    .expect_err("omitted base_intermediate_size at d = 2048 must fail closed");
    assert!(
        err.to_string().contains("base_intermediate_size"),
        "unexpected error: {err}"
    );

    let mut narrow = super::scale::episode_spec(1024, 8);
    narrow.base_intermediate_size = None;
    let narrow_path = super::scale::write_spec(tmp.path(), "narrow_no_base_inter.json", &narrow);
    let (cartridge, prov) = compile_cartridge_for_tables_with_bindings(
        &narrow_path,
        None,
        None,
        CompileSessionMutability::ReadWrite,
        &bindings,
        TargetReadoutPolicy::ProductionCheckpointOnly,
        &tmp.path().join("narrow_out.json"),
    )
    .expect("d = 1024 may use the 0.8B default tables");
    assert_eq!(cartridge.base_intermediate_size, 3584);
    assert!(prov.bisim.bisimulation_holds());
}
