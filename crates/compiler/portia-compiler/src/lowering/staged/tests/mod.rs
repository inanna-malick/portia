//! Physical conditional brakes and their concurrently installed Fisher neighbor.
mod source;
use crate::{
    discovery::DownstreamSwigluBlock,
    ir::{regalloc::allocate_neural_registers, Circuit, HostSpan, Locus, Organ},
    lowering::{project_stage_manifest, realize_native_stage_groups, ModelGeometryTables},
    numerics::sod::ChordalAngleRad,
    wire::{WireCartridgeManifestJson, WireSlotEntryJson},
};
use anyhow::{ensure, Result};
use portia_core::{CartridgeBank, LayerIndex, MountPolicy, WireBankKey};
use source::{matrix, Observations};
use std::{collections::BTreeSet, fs};

const BANK: CartridgeBank = CartridgeBank::ThinkingStance;
const NAMES: [&str; 4] = [
    "cold_uninspected_headwind",
    "warm_prior_thought_headwind",
    "release_runaway_thought",
    "fisher",
];
const REVISION: &str = "conditional-four-leaf-v1";
const FAMILY: &str = "Qwen/Qwen3-0.6B";

/// Evaluate the actual held-out response under selected BF16 coefficients at this layer.
fn guarded(
    entries: &[&WireSlotEntryJson],
    axis: &[f64],
    o: &Observations,
    duty: usize,
) -> Result<(f64, f64)> {
    use crate::cartridge_compile::gpu_fit::EvidenceFold::Guard;
    use source::Kind::*;
    let delta = |x: &[f64]| -> Result<Vec<f64>> {
        let mut total = vec![0.; x.len()];
        for e in entries {
            for (v, c) in total.iter_mut().zip(e.eval_delta_h(x)?) {
                *v += c;
            }
        }
        Ok(total)
    };
    let mut signed = f64::INFINITY;
    for (bad, good) in o
        .pick(duty, Guard, Failed)
        .into_iter()
        .zip(o.pick(duty, Guard, Passed))
    {
        ensure!(bad.world_id == good.world_id);
        let f = delta(&bad.pre_mlp)?;
        let p = delta(&good.pre_mlp)?;
        signed = signed.min(
            axis.iter()
                .zip(p.iter().zip(f))
                .map(|(a, (p, f))| a * (p - f))
                .sum(),
        );
    }
    let mut benign = 0.0_f64;
    for r in o.pick(duty, Guard, Background) {
        benign = benign.max(delta(&r.pre_mlp)?.iter().map(|x| x * x).sum::<f64>().sqrt());
    }
    Ok((signed, benign))
}

#[test]
fn three_conditional_brakes_keep_their_own_signed_effect_beside_a_fisher_receiver() -> Result<()> {
    let tmp = tempfile::tempdir()?;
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
    let checkpoint = dir.join("stock");
    let (mut archive, pre) = stock.capture(
        &circuit,
        &allocation,
        &triggers,
        &twins,
        &checkpoint,
        dir,
        None,
        None,
    )?;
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
    let ids = BTreeSet::from([0, 1, 2]);
    let entries = |m: &WireCartridgeManifestJson| m.banks[&WireBankKey(BANK)][&layer].clone();
    let mut preview = WireCartridgeManifestJson {
        base_intermediate_size: stock.base_intermediate_size,
        widened_slots: 8,
        model_id: Some(FAMILY.into()),
        ..Default::default()
    };
    let mut rows = Vec::new();
    let mut audits = Vec::new();
    for id in &ids {
        let scope = BTreeSet::from([*id]);
        let source = archive
            .stage_observation(
                &circuit,
                &allocation,
                *id,
                crate::lowering::StagePass::Predecessors,
                dir,
                &archive.plan_sha256,
                &archive.checkpoint_config_sha256,
            )?
            .0
            .registry;
        let isolated =
            realize_native_stage_groups(&allocation, &[(&scope, &source)], &geom)?.manifest;
        let audit = isolated
            .bisimulation_receipt
            .as_ref()
            .unwrap()
            .headwind_audits[0]
            .clone();
        assert!(!audit.native_projection);
        audits.push(audit);
        let isolated = entries(&isolated);
        assert_eq!(isolated.len(), 1);
        assert_eq!(isolated[0].slot_lo, stock.base_intermediate_size + 2 * id);
        rows.extend(isolated);
    }
    // Exact numerical fitting enters via the same Fisher worker used by normal compilation.
    let fisher = source::fit_fisher(dir, &stock, &circuit, &allocation, &archive)?;
    rows.push(fisher);
    preview
        .banks
        .entry(WireBankKey(BANK))
        .or_default()
        .insert(layer, rows);
    let file = dir.join("all-realized.json");
    fs::write(&file, serde_json::to_vec(&preview)?)?;
    let mounted = Observations::measure(dir, Some(&file))?;
    let all = BTreeSet::from([0, 1, 2, 3]);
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
    mounted.capture(
        &circuit,
        &allocation,
        &triggers,
        &twins,
        &checkpoint,
        dir,
        Some(&sha),
        Some(&mut archive),
    )?;
    archive.measure(
        &circuit,
        &allocation,
        &preview,
        dir,
        &archive.plan_sha256,
        &archive.checkpoint_config_sha256,
    )?;
    let entries = &preview.banks[&WireBankKey(BANK)][&layer];
    let complete: Vec<_> = entries.iter().collect();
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
            &stock.axes[i],
            &mut audits[i],
            interval,
            &complete,
        )?;
        for values in [
            guarded(&[&entries[i]], &stock.axes[i], &mounted, i)?,
            guarded(&complete, &stock.axes[i], &mounted, i)?,
        ] {
            ensure!(values.0 > 0. && values.1 <= 0.01, "brake {i}: {values:?}");
        }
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
    let own = guarded(&[&entries[0]], &stock.axes[0], &mounted, 0)?.0;
    assert!(own > 0.);
    assert!(guarded(&[&entries[0], &opposite], &stock.axes[0], &mounted, 0)?.0 <= 0.);
    assert!(guarded(&[&erase, &neighbor], &stock.axes[0], &mounted, 0)?.0 > 0.);
    assert_eq!(guarded(&[&erase], &stock.axes[0], &mounted, 0)?.0, 0.);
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
    for falsifier in [
        [&entries[0], &entries[1], &entries[2], &opposite],
        [&erase, &entries[1], &entries[2], &neighbor],
    ] {
        let mut audit = audits[0].clone();
        let stale = audit.clone();
        let error = crate::solvers::mlp::headwind::verify_conditional_guard(
            capture,
            &stock.axes[0],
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
    let all_native = realize_native_stage_groups(&allocation, &[(&ids, &pre)], &geom);
    let reason = all_native.unwrap_err();
    assert!(
        reason
            .to_string()
            .contains("duplicate headwind collateral audit"),
        "{reason}"
    );
    let mut stale = archive.clone();
    let wrong = project_stage_manifest(&preview, &allocation, &BTreeSet::from([3]))?
        .unwrap()
        .physical_executable_sha256()?;
    for s in &mut stale.stages {
        s.deployed.as_mut().unwrap().executable_sha256 = Some(wrong.clone());
    }
    let error = stale
        .measure(
            &circuit,
            &allocation,
            &preview,
            dir,
            &archive.plan_sha256,
            &archive.checkpoint_config_sha256,
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("different staged executable"),
        "{error}"
    );
    for (name, observed) in [("legitimate", &archive), ("stale", &stale)] {
        let out = dir.join(format!("{name}-release.json"));
        let error =
            source::release(dir, &stock, &circuit, &allocation, observed, &out).unwrap_err();
        assert!(
            format!("{error:#}").contains("duplicate headwind collateral audit"),
            "{name}: {error:#}"
        );
        assert!(!out.exists());
    }
    Ok(())
}
