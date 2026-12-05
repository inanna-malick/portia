//! Physical conditional brakes and their concurrently installed Fisher neighbor.
mod publication;
mod source;
use crate::{
    discovery::DownstreamSwigluBlock,
    ir::{regalloc::allocate_neural_registers, Circuit, HostSpan, Locus, Organ},
    lowering::{
        project_stage_manifest, realize_native_stage_groups, FrozenFitBatch, ModelGeometryTables,
    },
    numerics::sod::ChordalAngleRad,
    wire::WireCartridgeManifestJson,
};
use anyhow::{ensure, Result};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy, WireBankKey};
use source::{matrix, Observations};
use std::{collections::BTreeSet, fs};

const BANK: CartridgeBank = CartridgeBank::ThinkingStance;
const NAMES: [&str; 4] = [
    "cold_uninspected_headwind",
    "distractor_carryover_headwind",
    "release_runaway_thought",
    "fisher",
];
const REVISION: &str = "conditional-four-leaf-v1";
const FAMILY: &str = "Qwen/Qwen3-0.6B";

fn entries_by_group(m: &WireCartridgeManifestJson) -> Vec<crate::wire::WireSlotEntryJson> {
    let mut entries = m.banks[&WireBankKey(BANK)][&LayerIndex::new(0)].clone();
    entries.sort_unstable_by_key(|e| e.slot_lo);
    entries
}

#[test]
fn three_conditional_brakes_keep_their_own_signed_effect_beside_a_fisher_receiver() -> Result<()> {
    let mut fixture = tempfile::Builder::new();
    fixture.prefix("four-conditional-");
    let tmp = if let Some(parent) = std::env::var_os("PORTIA_KEEP_STAGE_FIXTURES_IN") {
        let tmp = fixture.disable_cleanup(true).tempdir_in(parent)?;
        eprintln!(
            "retained four-group checkpoint and capture at {}",
            tmp.path().display()
        );
        tmp
    } else {
        fixture.tempdir()?
    };
    let dir = tmp.path();
    let stock = Observations::measure(dir, None)?;
    ensure!(stock.readback.is_none());
    let layer = LayerIndex::new(0);
    let triggers = [Locus::new(), Locus::new(), Locus::new(), Locus::new()];
    let twins = [Locus::new(), Locus::new(), Locus::new()];
    let mut leaves = (0..3)
        .map(|i| {
            triggers[i]
                .drives(Organ::DampHeadwind {
                    layer,
                    passed_twin: twins[i],
                    wrong_minus_right: stock.axes[i].clone(),
                    max_channels: 2,
                    epsilon_bg: 0.01,
                })
                .named(NAMES[i])
        })
        .collect::<Vec<_>>();
    // These two budgets both demand equality on BF16 inputs. Their distinct
    // declared bounds schedule the numerical receiver before the native batch.
    for brake in &mut leaves {
        let Circuit::Wire(leaf) = brake else {
            anyhow::bail!("expected a single brake")
        };
        leaf.receiver_input_bound = f64::MIN_POSITIVE.try_into().unwrap();
    }
    leaves.push(
        triggers[3]
            .rotates_to(
                layer,
                stock.axes[3].clone(),
                ChordalAngleRad::new(f64::to_radians(4.)),
            )
            .named(NAMES[3]),
    );
    let circuit = Circuit::all(leaves).mounted_on(HostSpan::new(MountPolicy::DynamicBank(BANK)));
    let allocation = allocate_neural_registers(&circuit, 8)?;
    let mut archive = stock.capture(&circuit, &allocation, &triggers, &twins, dir, None)?;
    let native = &stock.native;
    let mut geom = ModelGeometryTables {
        model_id: FAMILY.into(),
        base_intermediate_size: stock.base_intermediate_size,
        widened_slot_capacity: 8,
        ..Default::default()
    };
    geom.downstream_mlps.insert(
        layer.get(),
        DownstreamSwigluBlock::try_new(
            layer.get(),
            native.norm.clone(),
            matrix(&native.gate)?,
            matrix(&native.up)?,
            matrix(&native.down_cols)?,
        )?,
    );
    let brakes = BTreeSet::from([0, 1, 2]);
    let number = BTreeSet::from([3]);
    let stages = circuit.capture_plan()?.stages;
    assert_eq!(stages.len(), 2);
    assert_eq!(stages[0].receiver_groups, number);
    assert_eq!(stages[1].receiver_groups, brakes);
    let fisher = source::fit_fisher(dir, &stock, &circuit, &allocation, &archive)?;
    let registered = archive
        .stage_observation(
            &circuit,
            &allocation,
            0,
            crate::lowering::StagePass::Predecessors,
            dir,
            &archive.plan_sha256,
            &archive.checkpoint_config_sha256,
        )?
        .0
        .registry;
    let native =
        realize_native_stage_groups(&allocation, &[(&brakes, &registered)], &geom)?.manifest;
    let mut audits = native
        .bisimulation_receipt
        .as_ref()
        .unwrap()
        .headwind_audits
        .clone();
    assert_eq!(audits.len(), 3);
    for (i, a) in audits.iter().enumerate() {
        assert!(
            matches!(a.target, crate::wire::HeadwindTarget::Conditional { mount: MountPolicy::DynamicBank(BANK),slot_lo } if slot_lo.get() == stock.base_intermediate_size+2*i)
        );
    }
    let all = BTreeSet::from([0, 1, 2, 3]);
    let preview = super::verify::project_registered_groups(&fisher, &allocation, &all, |id| {
        if number.contains(&id) {
            Ok((0, &fisher))
        } else {
            Ok((1, &native))
        }
    })?
    .unwrap();
    let positions: Vec<_> = preview.banks[&WireBankKey(BANK)][&layer]
        .iter()
        .map(|e| e.slot_lo)
        .collect();
    assert_eq!(positions, [22, 16, 18, 20]);
    // A single measured batch may already use a non-ascending physical order.
    // Subset projection must preserve the source order even across skipped slots.
    let mut descending = native.clone();
    descending.bisimulation_receipt = None;
    let bank = WireBankKey(BANK);
    descending
        .banks
        .get_mut(&bank)
        .unwrap()
        .get_mut(&layer)
        .unwrap()
        .reverse();
    let partial =
        project_stage_manifest(&descending, &allocation, &BTreeSet::from([0, 2]))?.unwrap();
    assert_eq!(
        partial.banks[&bank][&layer]
            .iter()
            .map(|e| e.slot_lo)
            .collect::<Vec<_>>(),
        [20, 16]
    );
    let reversed_sha = descending.physical_executable_sha256()?;
    let reversed = FrozenFitBatch {
        receiver_groups: brakes.clone(),
        executable_sha256: reversed_sha.clone(),
    };
    let refit = super::verify::project_frozen_batches(
        &descending,
        &allocation,
        std::slice::from_ref(&reversed),
    )?;
    assert_eq!(refit.physical_executable_sha256()?, reversed_sha);
    assert!(super::verify::project_frozen_batches(&native, &allocation, &[reversed]).is_err());
    let mut overlap = allocation.clone();
    overlap.coalesced_groups[1].rel_slot_lo = overlap.coalesced_groups[0].rel_slot_lo;
    overlap.coalesced_groups[1].rel_slot_hi = overlap.coalesced_groups[0].rel_slot_hi;
    let colliding = super::verify::project_registered_groups(
        &native,
        &overlap,
        &BTreeSet::from([0, 1]),
        |id| Ok((id, &native)),
    );
    assert!(colliding
        .unwrap_err()
        .to_string()
        .contains("same physical slot range"));
    let fit_batches = vec![
        FrozenFitBatch {
            receiver_groups: number,
            executable_sha256: fisher.physical_executable_sha256()?,
        },
        FrozenFitBatch {
            receiver_groups: brakes,
            executable_sha256: native.physical_executable_sha256()?,
        },
    ];
    let file = dir.join("all-realized.json");
    fs::write(&file, serde_json::to_vec(&preview)?)?;
    let mounted = Observations::measure(dir, Some(&file))?;
    let sha = project_stage_manifest(&preview, &allocation, &all)?
        .unwrap()
        .physical_executable_sha256()?;
    ensure!(
        mounted.readback.as_ref() == Some(&preview)
            && sha
                == mounted
                    .readback
                    .as_ref()
                    .unwrap()
                    .physical_executable_sha256()?
    );
    archive = mounted.capture(
        &circuit,
        &allocation,
        &triggers,
        &twins,
        dir,
        Some((archive, sha.as_str())),
    )?;
    archive.fit_batches = fit_batches;
    archive.frozen_executable_sha256 = Some(sha.clone());
    let frozen = archive.measure(
        &circuit,
        &allocation,
        &preview,
        dir,
        &archive.plan_sha256,
        &archive.checkpoint_config_sha256,
    )?;
    let complete: Vec<_> = preview.banks[&WireBankKey(BANK)][&layer].iter().collect();
    let entries = entries_by_group(&preview);
    for i in 0..3 {
        let actual = archive
            .stage_observation(
                &circuit,
                &allocation,
                i,
                crate::lowering::StagePass::Deployed,
                dir,
                &archive.plan_sha256,
                &archive.checkpoint_config_sha256,
            )?
            .0;
        assert_eq!(actual.replay.executable_sha256.as_ref(), Some(&sha));
        let capture = &actual.registry.headwind[&(triggers[i].into(), layer)];
        let interval = entries[i].slot_lo..entries[i].slot_hi;
        crate::solvers::mlp::headwind::verify_conditional_guard(
            capture,
            &geom.downstream_mlps[&layer.get()],
            &stock.axes[i],
            geom.w_u_top_basis.as_ref(),
            &mut audits[i],
            interval,
            &complete,
        )?;
        assert!(audits[i].min_guard_differential_push > 0. && audits[i].max_background_l2 <= 0.01);
    }
    for (i, &[pos, neg]) in stock.readout_tokens.iter().enumerate() {
        let contrast = |r: &source::Row| r.logits[pos] - r.logits[neg];
        let shift = |kind| {
            stock
                .pick(
                    i,
                    crate::cartridge_compile::gpu_fit::EvidenceFold::Guard,
                    kind,
                )
                .into_iter()
                .zip(mounted.pick(
                    i,
                    crate::cartridge_compile::gpu_fit::EvidenceFold::Guard,
                    kind,
                ))
                .map(|(s, m)| {
                    assert_eq!(s.tokens, m.tokens);
                    assert_eq!(s.residual, m.residual);
                    (
                        contrast(m) - contrast(s),
                        s.mlp_output
                            .iter()
                            .zip(&m.mlp_output)
                            .map(|(x, y)| (x - y).powi(2))
                            .sum::<f64>()
                            .sqrt(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let mut worst = f64::INFINITY;
        for ((failed, _), (passed, _)) in shift(source::Kind::Failed)
            .into_iter()
            .zip(shift(source::Kind::Passed))
        {
            ensure!(
                if i < 3 {
                    passed > failed
                } else {
                    failed > passed
                },
                "measured held-out output head lost its signed duty {i}: {failed} {passed}"
            );
            worst = worst.min(if i < 3 {
                passed - failed
            } else {
                failed - passed
            });
        }
        let mut background: f64 = 0.;
        for (_, drift) in shift(source::Kind::Background) {
            background = background.max(drift);
            ensure!(drift <= 0.01, "measured background drift {i}: {drift}");
        }
        eprintln!(
            "{} held-out signed logit gain {worst}, maximum background MLP drift {background}",
            NAMES[i]
        );
    }
    // A neighbor may cancel a working brake. Alternatively it may be the sole
    // source of an apparent pass while the selected brake has no effect at all.
    let mut erase = entries[0].clone();
    for d in erase.w_down.iter_mut().flatten() {
        *d = 0.;
    }
    let mut opposite = entries[0].clone();
    for d in opposite.w_down.iter_mut().flatten() {
        *d = -*d;
    }
    let mut neighbor = entries[0].clone();
    neighbor.slot_lo = entries[3].slot_lo;
    neighbor.slot_hi = entries[3].slot_hi;
    opposite.slot_lo = neighbor.slot_lo;
    opposite.slot_hi = neighbor.slot_hi;
    let actual = archive
        .stage_observation(
            &circuit,
            &allocation,
            0,
            crate::lowering::StagePass::Deployed,
            dir,
            &archive.plan_sha256,
            &archive.checkpoint_config_sha256,
        )?
        .0;
    let capture = &actual.registry.headwind[&(triggers[0].into(), layer)];
    let check_effect = |rows: &[&crate::wire::WireSlotEntryJson]| {
        crate::solvers::mlp::headwind::verify_guard(
            capture,
            &stock.axes[0],
            geom.w_u_top_basis.as_ref(),
            &mut audits[0].clone(),
            |x| {
                crate::solvers::mlp::actuation::MlpProjectionRow::from_native(
                    &geom.downstream_mlps[&layer.get()],
                    x,
                )?
                .delta(rows.iter().copied())
            },
        )
    };
    assert!(check_effect(&[&entries[0]]).is_ok());
    assert!(check_effect(&[&entries[0], &opposite]).is_err());
    assert!(check_effect(&[&erase, &neighbor]).is_ok());
    assert!(check_effect(&[&erase]).is_err());
    for falsifier in [
        [&entries[0], &entries[1], &entries[2], &opposite],
        [&erase, &entries[1], &entries[2], &neighbor],
    ] {
        let mut audit = audits[0].clone();
        let stale = audit.clone();
        let error = crate::solvers::mlp::headwind::verify_conditional_guard(
            capture,
            &geom.downstream_mlps[&layer.get()],
            &stock.axes[0],
            geom.w_u_top_basis.as_ref(),
            &mut audit,
            entries[0].slot_lo..entries[0].slot_hi,
            &falsifier,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("no differential damping"),
            "{error}"
        );
        assert_eq!(audit, stale);
    }
    let release = publication::exercise(
        dir,
        &stock,
        &circuit,
        &allocation,
        &archive,
        &preview,
        &frozen,
    )?;
    publication::check_fisher(&stock, &mounted, &release)
}
