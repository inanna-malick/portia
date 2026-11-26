use std::collections::BTreeSet;
use std::path::PathBuf;

use portia_nursery::category::{
    export_calibration_fit_bank, generate_discourse_twin_pair, generate_discourse_world,
    generate_reduction_twin_pair, generate_reduction_world, partition_stem_inventory,
    CategoryDomainKind, CategoryError, CategoryPartition, CategoryWorldSpec, ChoiceTape,
    DagNodeId, DiscourseTwinRecipe, LatentRootId, PartitionOverlapReport,
    PrimaryCategoryRenderer, ReductionTwinRecipe, TypedStageLink, WorldRenderer,
};

#[test]
fn three_way_partition_lexicons_are_pairwise_disjoint_and_disjoint_from_examples() {
    let fit = partition_stem_inventory(CategoryPartition::CalibrationFit);
    let dev = partition_stem_inventory(CategoryPartition::InternalDev);
    let fresh = partition_stem_inventory(CategoryPartition::InternalFresh);

    assert!(
        fit.is_disjoint(&dev),
        "CalibrationFit and InternalDev share stems: {:?}",
        fit.intersection(&dev).collect::<Vec<_>>()
    );
    assert!(
        fit.is_disjoint(&fresh),
        "CalibrationFit and InternalFresh share stems: {:?}",
        fit.intersection(&fresh).collect::<Vec<_>>()
    );
    assert!(
        dev.is_disjoint(&fresh),
        "InternalDev and InternalFresh share stems: {:?}",
        dev.intersection(&fresh).collect::<Vec<_>>()
    );

    // Also verify zero collision with `examples/*.sqlite` file stems.
    let examples_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    if let Ok(entries) = std::fs::read_dir(examples_dir) {
        for entry in entries.flatten() {
            if let Some(stem) = entry.path().file_stem().and_then(|s| s.to_str()) {
                let lower = stem.to_ascii_lowercase();
                for part in CategoryPartition::ALL {
                    let inv = partition_stem_inventory(part);
                    assert!(
                        !inv.contains(&lower),
                        "partition {part} stem collided with example DB {lower}"
                    );
                }
            }
        }
    }
}

#[test]
fn empirical_rendered_corpora_have_zero_prompt_or_entity_overlap_across_splits() {
    let renderer = PrimaryCategoryRenderer;

    let harvest = |partition: CategoryPartition| -> (Vec<String>, BTreeSet<String>) {
        let mut prompts = Vec::new();
        let mut entities = BTreeSet::new();
        for i in 0u64..24 {
            let d_root =
                LatentRootId::new(partition, CategoryDomainKind::Discourse, 10_000 + i, i);
            let d_recipe =
                DiscourseTwinRecipe::ALL[(i as usize) % DiscourseTwinRecipe::ALL.len()];
            let d_pair = generate_discourse_twin_pair(d_root, d_recipe);
            let mut lt = d_pair.left_tape.sub_tape(1);
            let mut rt = d_pair.right_tape.sub_tape(2);
            let dp = renderer.render_twin(&d_pair, &mut lt, &mut rt);
            prompts.push(dp.left.user_prompt);
            prompts.push(dp.right.user_prompt);
            if let CategoryWorldSpec::Discourse(l) = &d_pair.left {
                for e in l.referenced_entities() {
                    entities.insert(e.surface_ident);
                }
            }

            let r_root =
                LatentRootId::new(partition, CategoryDomainKind::Reduction, 20_000 + i, i);
            let r_recipe =
                ReductionTwinRecipe::ALL[(i as usize) % ReductionTwinRecipe::ALL.len()];
            let r_pair = generate_reduction_twin_pair(r_root, r_recipe);
            let mut rlt = r_pair.left_tape.sub_tape(3);
            let mut rrt = r_pair.right_tape.sub_tape(4);
            let rp = renderer.render_twin(&r_pair, &mut rlt, &mut rrt);
            prompts.push(rp.left.user_prompt);
            prompts.push(rp.right.user_prompt);
            if let CategoryWorldSpec::Reduction(l) = &r_pair.left {
                for e in l.referenced_entities() {
                    entities.insert(e.surface_ident);
                }
            }
        }
        (prompts, entities)
    };

    let (fit_prompts, fit_ents) = harvest(CategoryPartition::CalibrationFit);
    let (dev_prompts, dev_ents) = harvest(CategoryPartition::InternalDev);
    let (fresh_prompts, fresh_ents) = harvest(CategoryPartition::InternalFresh);

    let fit_vs_dev = PartitionOverlapReport::compute(
        CategoryPartition::CalibrationFit,
        &fit_prompts,
        &fit_ents,
        CategoryPartition::InternalDev,
        &dev_prompts,
        &dev_ents,
    );
    assert_eq!(fit_vs_dev.exact_prompt_collisions, 0);
    assert!(fit_vs_dev.shared_entity_idents.is_empty());

    let fit_vs_fresh = PartitionOverlapReport::compute(
        CategoryPartition::CalibrationFit,
        &fit_prompts,
        &fit_ents,
        CategoryPartition::InternalFresh,
        &fresh_prompts,
        &fresh_ents,
    );
    assert_eq!(fit_vs_fresh.exact_prompt_collisions, 0);
    assert!(fit_vs_fresh.shared_entity_idents.is_empty());

    let dev_vs_fresh = PartitionOverlapReport::compute(
        CategoryPartition::InternalDev,
        &dev_prompts,
        &dev_ents,
        CategoryPartition::InternalFresh,
        &fresh_prompts,
        &fresh_ents,
    );
    assert_eq!(dev_vs_fresh.exact_prompt_collisions, 0);
    assert!(dev_vs_fresh.shared_entity_idents.is_empty());
}

#[test]
fn internal_fresh_and_multistage_composition_fail_closed_in_fit_exports() {
    let renderer = PrimaryCategoryRenderer;

    // 1. InternalFresh world rejected by PrimaryCategoryRenderer::render_fit_or_dev_world and export_calibration_fit_bank.
    let fresh_root = LatentRootId::new(
        CategoryPartition::InternalFresh,
        CategoryDomainKind::Discourse,
        555,
        0,
    );
    let mut fresh_tape = ChoiceTape::new(fresh_root);
    let fresh_world =
        CategoryWorldSpec::Discourse(Box::new(generate_discourse_world(&mut fresh_tape)));

    let mut r_tape = fresh_tape.sub_tape(9);
    let render_err = renderer
        .render_fit_or_dev_world(&fresh_world, &mut r_tape)
        .expect_err("InternalFresh must fail closed in fit renderer");
    assert_eq!(
        render_err,
        CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh
        }
    );

    let bank_err = export_calibration_fit_bank(
        CategoryPartition::InternalFresh,
        555,
        vec![(fresh_world.clone(), fresh_tape.clone())],
        Vec::new(),
    )
    .expect_err("InternalFresh bank export must fail closed");
    assert_eq!(
        bank_err,
        CategoryError::InternalFreshForbiddenInFitExport {
            partition: CategoryPartition::InternalFresh
        }
    );

    // Cross-partition smuggling into a CalibrationFit bank also fails closed!
    let smuggle_err = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        555,
        vec![(fresh_world, fresh_tape)],
        Vec::new(),
    )
    .expect_err("Partition smuggling must fail closed");
    assert_eq!(
        smuggle_err,
        CategoryError::PartitionMismatch {
            expected: CategoryPartition::CalibrationFit,
            found: CategoryPartition::InternalFresh
        }
    );

    // 2. Multi-stage composition (`upstream_stage.is_some()`) is forbidden in CalibrationFit & InternalDev (Rule 14).
    let fit_root_1 = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        101,
        1,
    );
    let mut fit_tape_1 = ChoiceTape::new(fit_root_1);
    let stage_1 = generate_reduction_world(&mut fit_tape_1);

    let fit_root_2 = LatentRootId::new(
        CategoryPartition::CalibrationFit,
        CategoryDomainKind::Reduction,
        102,
        2,
    );
    let mut fit_tape_2 = ChoiceTape::new(fit_root_2);
    let mut stage_2 = generate_reduction_world(&mut fit_tape_2);
    stage_2.upstream_stage = Some(TypedStageLink {
        upstream_spec: Box::new(stage_1),
        injected_leaf_node: DagNodeId(0),
    });

    let comp_err = export_calibration_fit_bank(
        CategoryPartition::CalibrationFit,
        102,
        vec![(CategoryWorldSpec::Reduction(Box::new(stage_2)), fit_tape_2)],
        Vec::new(),
    )
    .expect_err("Multi-tool composition in CalibrationFit must fail closed");
    assert!(matches!(
        comp_err,
        CategoryError::MultiToolCompositionForbiddenInFitDev { .. }
    ));
}
