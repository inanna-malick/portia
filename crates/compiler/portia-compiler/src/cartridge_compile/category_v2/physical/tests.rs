use crate::{
    ir::{regalloc::allocate_neural_registers, Locus, Organ},
    lowering::{
        compile_circuit, realize_allocated_native_groups, CaptureRegistry, LocusCapture,
        ModelGeometryTables,
    },
    numerics::{sod::ChordalAngleRad, StateMatrix},
    solvers::mlp::margin::MarginAssistCapture,
};
use portia_core::LayerIndex;
use std::collections::BTreeSet;

fn matrix(rows: &[[f64; 4]]) -> StateMatrix {
    StateMatrix::from_rows(
        "mixed native assembly",
        &rows.iter().map(|row| row.to_vec()).collect::<Vec<_>>(),
    )
    .unwrap()
}

#[test]
fn mixed_native_selection_keeps_displaced_margin_slots_and_excludes_fisher() {
    let layer = LayerIndex::new(1);
    let fisher = Locus::new();
    let margin = Locus::new();
    let angle = ChordalAngleRad::new(4.0_f64.to_radians());
    let target = vec![0., 0., 0., 1.];
    let circuit = fisher
        .rotates_to(layer, target.clone(), angle)
        .named("fisher")
        .and(
            margin
                .drives(Organ::MarginAssist {
                    layer,
                    target_dir: target,
                    angle,
                })
                .named("margin"),
        );
    let geom = ModelGeometryTables {
        model_id: "Qwen/Qwen3-0.6B-Base".into(),
        base_intermediate_size: 8,
        widened_slot_capacity: 4,
        ..Default::default()
    };
    let plan = allocate_neural_registers(&circuit, geom.widened_slot_capacity).unwrap();
    let [fisher_group, margin_group] = plan.coalesced_groups.as_slice() else {
        panic!("expected two independently allocated groups")
    };
    assert_eq!(fisher_group.trigger, fisher.into());
    assert_eq!(margin_group.trigger, margin.into());
    assert!(fisher_group.group_id < margin_group.group_id);
    assert_eq!((fisher_group.rel_slot_lo, fisher_group.rel_slot_hi), (0, 2));
    assert_eq!((margin_group.rel_slot_lo, margin_group.rel_slot_hi), (2, 4));

    let mut capture = CaptureRegistry::new();
    capture.bind_locus(
        margin,
        LocusCapture::new(
            layer,
            matrix(&[[1., 0., 1., 0.], [1., 0.5, 1., 0.], [1., 1.5, 1., 0.]]),
            matrix(&[[1., 0., 0., 0.]; 3]),
            matrix(&[[1., 0., 0., 0.], [1., 2., 0., 0.]]),
            Default::default(),
        ),
    );
    capture.bind_margin_assist(
        margin.into(),
        layer,
        MarginAssistCapture {
            fit_scale: None,
            homogeneous_rail: None,
            native_margin_readout: vec![0., 1., 0., 0.],
            unit_bias_readout: vec![1., 0., 0., 0.],
            commitment_readout: vec![0., 0., 1., 0.],
            target_margin: 1.,
            saturation_deficit: 1.,
        },
    );

    // The selected native arm has no Fisher capture. Its hardware slots still
    // come from the full allocation and leave the Fisher pair at [8, 10) free.
    let select =
        |id| realize_allocated_native_groups(&plan, &BTreeSet::from([id]), &capture, &geom);
    let native = select(margin_group.group_id).unwrap().manifest;
    let [entry] = native.permanent_static[&layer].as_slice() else {
        panic!("expected exactly one native write")
    };
    assert_eq!((entry.slot_lo, entry.slot_hi), (10, 12));
    assert!(native.banks.is_empty());
    let wrong = select(fisher_group.group_id).unwrap_err();
    assert!(
        wrong.to_string().contains("not a native physical organ"),
        "{wrong}"
    );
    let unknown = select(plan.coalesced_groups.len()).unwrap_err();
    assert!(
        unknown.to_string().contains("unknown native group"),
        "{unknown}"
    );

    capture.bind_locus(
        fisher,
        LocusCapture::new(
            layer,
            matrix(&[[4.5, 0., 0., 0.]]),
            matrix(&[[0., 0., 20., 0.]]),
            matrix(&[[0., 3.5, 0., 0.]]),
            Default::default(),
        ),
    );
    let full = compile_circuit(&circuit, &capture, &geom).unwrap().manifest;
    let [first, second] = full.permanent_static[&layer].as_slice() else {
        panic!("expected Fisher and MarginAssist in full assembly")
    };
    assert_eq!((first.slot_lo, first.slot_hi), (8, 10));
    assert_eq!(second, entry);
}
