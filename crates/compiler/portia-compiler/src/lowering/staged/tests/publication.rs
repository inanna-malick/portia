//! Drive normal sealed publication from the four-leaf fit and frozen physical traversal.
use super::{
    source::{numerical, prepare, Kind, Observations},
    BANK,
};
use crate::{
    cartridge_compile::{
        category_v2::{realize_native_groups, NativeRealization},
        gpu_fit::{publish_fit, EvidenceFold, FitRequest, PreparedFit},
    },
    ir::{regalloc::RegisterAllocationPlan, Circuit},
    lowering::{
        project_stage_manifest, HeadwindGuard, ReceiverInput, StageEvidenceArchive,
        StageInterferenceReport,
    },
    wire::{fitting::CompilationMode, WireCartridgeManifestJson, WireSlotEntryJson},
};
use anyhow::{ensure, Context, Result};
use portia_arch::wire::HeadwindTarget;
use portia_core::{CartridgeBank, LayerIndex, MountPolicy, PhysicalSlotIndex, WireBankKey};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

/// A numerical response can be rehashed even after replacing its three Fisher tensors.
/// Keep the authentic request and independently bound native readbacks for verification.
fn reissued_response(
    base: &Path,
    dir: &Path,
    request: &FitRequest,
    row: &WireSlotEntryJson,
) -> Result<PathBuf> {
    use safetensors::{
        tensor::{serialize, TensorView},
        Dtype, SafeTensors,
    };
    let mut response: serde_json::Value = serde_json::from_slice(&fs::read(base)?)?;
    let original = fs::read(
        base.parent().unwrap().join(
            response["coefficients"]["path"]
                .as_str()
                .context("missing coefficient path")?,
        ),
    )?;
    let original = SafeTensors::deserialize(&original)?;
    let [stage] = request.stages.as_slice() else {
        anyhow::bail!("expected one Fisher result")
    };
    let transpose: Vec<Vec<f32>> = (0..row.w_gate.len())
        .map(|slot| row.w_down.iter().map(|h| h[slot]).collect())
        .collect();
    let mut buffers = Vec::new();
    for (role, table) in [
        ("gate", &row.w_gate),
        ("up", &row.w_up),
        ("down", &transpose),
    ] {
        let name = stage.outputs[role].as_str();
        let target = original.tensor(name)?;
        ensure!(
            target.dtype() == Dtype::F32 && target.shape() == [table.len(), table[0].len()],
            "incompatible physical coefficient"
        );
        buffers.push((
            name,
            target.shape().to_owned(),
            table
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ));
    }
    ensure!(buffers.len() == original.names().len());
    let views = buffers
        .iter()
        .map(|(key, shape, bytes)| Ok((*key, TensorView::new(Dtype::F32, shape.clone(), bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    let coefficients = serialize(views, None)?;
    fs::create_dir(dir)?;
    fs::write(dir.join("coefficients.safetensors"), &coefficients)?;
    response["coefficients"] = serde_json::json!({"path":"coefficients.safetensors","sha256":format!("{:x}",Sha256::digest(&coefficients))});
    let result = dir.join("response.json");
    fs::write(&result, serde_json::to_vec(&response)?)?;
    Ok(result)
}

pub(super) fn exercise(
    dir: &Path,
    stock: &Observations,
    circuit: &Circuit,
    alloc: &RegisterAllocationPlan,
    archive: &StageEvidenceArchive,
    preview: &WireCartridgeManifestJson,
    frozen: &StageInterferenceReport,
) -> Result<WireCartridgeManifestJson> {
    let prep = || prepare(dir, stock, circuit, alloc, archive, true);
    let (input, prepared) = prep()?;
    let installed = dir.join("stock");
    let native = realize_native_groups(&input, &prepared, &prepared.native_groups, &installed)?;
    let (request, response) = numerical(dir, &prepared)?;
    let entries = super::entries_by_group(preview);
    let mut opposing = entries[0].clone();
    for v in opposing.w_down.iter_mut().flatten() {
        *v = -*v;
    }
    let cancel = reissued_response(
        &response,
        &dir.join("opposing-coefficients"),
        &prepared.request,
        &opposing,
    )?;
    let borrow = reissued_response(
        &response,
        &dir.join("borrowed-coefficients"),
        &prepared.request,
        &entries[0],
    )?;
    let publish = |prepared: PreparedFit,
                   native: &NativeRealization,
                   response: &Path,
                   report: &StageInterferenceReport,
                   out: &Path| {
        publish_fit(
            prepared,
            Some((&request, response)),
            Some(&installed),
            Some(native),
            Some(report),
            out,
        )
    };
    let target = dir.join("sealed.json");
    let release = publish(prepared, &native, &response, frozen, &target)?;
    let disk = WireCartridgeManifestJson::from_json_str(&fs::read_to_string(&target)?)?;
    assert_eq!(release, disk);
    let receipt = release
        .compilation
        .as_ref()
        .context("absent sealed compilation")?;
    assert_eq!(receipt.mode, CompilationMode::ReleaseSealed);
    assert_eq!(receipt.interference.as_ref(), Some(frozen));
    assert_eq!(
        receipt.executable_sha256,
        preview.physical_executable_sha256()?
    );
    assert_eq!(
        receipt.executable_sha256,
        release.physical_executable_sha256()?
    );
    assert_eq!(receipt.plan_sha256, archive.plan_sha256);
    assert_eq!(
        receipt.required_packs,
        BTreeSet::from(super::NAMES.map(String::from))
    );
    for (duty, name) in super::NAMES.iter().enumerate() {
        let enrolled = |fold| {
            stock
                .pick(duty, fold, Kind::Failed)
                .iter()
                .map(|r| r.world_id.clone())
                .collect::<BTreeSet<_>>()
        };
        assert_eq!(receipt.packs[*name].fit, enrolled(EvidenceFold::Fit));
        assert_eq!(receipt.packs[*name].guard, enrolled(EvidenceFold::Guard));
    }
    let expected_worlds = |fold| {
        stock
            .rows
            .iter()
            .filter(|row| row.fold == fold && row.kind == Kind::Failed)
            .map(|row| row.world_id.clone())
            .collect::<BTreeSet<_>>()
    };
    let worlds = receipt.worlds();
    assert_eq!(worlds.fit, expected_worlds(EvidenceFold::Fit));
    assert_eq!(worlds.guard, expected_worlds(EvidenceFold::Guard));
    assert_eq!((worlds.fit.len(), worlds.guard.len()), (12, 12));
    assert_eq!(
        receipt.interference.as_ref().unwrap().allocation_sha256,
        archive.allocation_sha256
    );
    let audits = &release
        .bisimulation_receipt
        .as_ref()
        .unwrap()
        .headwind_audits;
    assert_eq!(audits.len(), 3);
    for (index, entry) in entries[..3].iter().enumerate() {
        let target = HeadwindTarget::Conditional {
            mount: MountPolicy::DynamicBank(BANK),
            slot_lo: PhysicalSlotIndex::new(entry.slot_lo),
        };
        let a = audits
            .iter()
            .find(|a| a.layer == 0 && a.target == target)
            .context("wrong conditional receipt interval")?;
        assert_eq!(a.executable_sha256, frozen.executable_sha256);
        assert!(a.min_guard_differential_push > 0. && a.max_background_l2 <= a.epsilon_bg);
        let seal = a
            .replay
            .as_ref()
            .context("missing conditional deployment proof")?;
        let g = alloc
            .coalesced_groups
            .iter()
            .find(|g| {
                g.mount_policy == MountPolicy::DynamicBank(BANK)
                    && g.host_mlp_layer == 0
                    && preview.base_intermediate_size + g.rel_slot_lo == entry.slot_lo
            })
            .unwrap();
        assert_eq!(seal.group_id, g.group_id);
        let stage = frozen
            .stages
            .iter()
            .find(|s| s.receiver_groups.contains(&g.group_id))
            .unwrap();
        assert_eq!(seal.deployed_inputs_sha256, stage.deployed_inputs_sha256);
        let original = native
            .headwind_sources()
            .find(|a| a.target == target)
            .unwrap();
        assert_eq!(seal.native_executable_sha256, original.executable_sha256);
        assert_eq!(seal.native_evidence_sha256, original.evidence_sha256);
        assert_eq!(a.guard_twin_count, 3, "duty {index}");
        assert_eq!(a.guard_background_count, 3);
    }
    let bank = release
        .bank_release
        .as_ref()
        .context("missing verified bank release")?;
    assert_eq!(bank.replay_sha256.len(), 64);
    disk.verify_dynamic_bank_release()?;
    let mut counterfeit = disk.clone();
    counterfeit
        .bisimulation_receipt
        .as_mut()
        .unwrap()
        .headwind_audits[0]
        .min_guard_differential_push += 0.75;
    assert_eq!(
        counterfeit.physical_executable_sha256()?,
        receipt.executable_sha256
    );
    assert!(
        counterfeit.verify_dynamic_bank_release().is_err(),
        "bank still accepts changed collateral under its original digest"
    );
    // Keep every untampered source/response/report in place. A rejected publication
    // must leave its entire freshly created output directory empty.
    let reject = |name: &str,
                  p: PreparedFit,
                  n: &NativeRealization,
                  r: &Path,
                  report: &StageInterferenceReport|
     -> Result<()> {
        let outdir = dir.join(name);
        fs::create_dir(&outdir)?;
        let error = publish(p, n, r, report, &outdir.join("release.json"))
            .expect_err("published an unmeasured release");
        eprintln!("sealed negative {name}: {error:#}");
        ensure!(
            fs::read_dir(&outdir)?.next().is_none(),
            "{name}: exposed a partial artifact"
        );
        Ok(())
    };
    let change_audits = |edit: &dyn Fn(&mut [portia_arch::wire::HeadwindAudit])| {
        let mut altered = native.clone();
        edit(
            &mut altered
                .manifest
                .bisimulation_receipt
                .as_mut()
                .unwrap()
                .headwind_audits,
        );
        altered
    };
    let false_metric = change_audits(&|a| a[0].min_guard_differential_push += 0.75);
    reject(
        "invented-guard",
        prep()?.1,
        &false_metric,
        &response,
        frozen,
    )?;
    let repeated = change_audits(&|a| a[0].target = a[1].target);
    reject("repeated-interval", prep()?.1, &repeated, &response, frozen)?;
    let swapped = change_audits(&|a| {
        let (first, rest) = a.split_at_mut(1);
        std::mem::swap(&mut first[0].target, &mut rest[0].target);
    });
    reject("swapped-intervals", prep()?.1, &swapped, &response, frozen)?;
    let wrong_bank = change_audits(&|a| {
        a[0].target = HeadwindTarget::Conditional {
            mount: MountPolicy::DynamicBank(CartridgeBank::OrientTrunk),
            slot_lo: PhysicalSlotIndex::new(entries[0].slot_lo),
        }
    });
    reject("wrong-bank", prep()?.1, &wrong_bank, &response, frozen)?;
    let mut missing = prep()?.1;
    for s in &mut missing.stage_replay.as_mut().unwrap().stages {
        s.deployed = None;
    }
    reject("missing-deployment", missing, &native, &response, frozen)?;
    let mut missing = prep()?.1;
    missing.stage_replay = None;
    reject("missing-archive", missing, &native, &response, frozen)?;
    let mut stale = prep()?.1;
    let old = project_stage_manifest(preview, alloc, &BTreeSet::from([3]))?
        .unwrap()
        .physical_executable_sha256()?;
    assert_ne!(old, frozen.executable_sha256);
    for s in &mut stale.stage_replay.as_mut().unwrap().stages {
        s.deployed.as_mut().unwrap().executable_sha256 = Some(old.clone());
    }
    reject("stale-projection", stale, &native, &response, frozen)?;
    let mut mislabel = prep()?.1;
    let observed = mislabel.stage_replay.as_mut().unwrap();
    let ss = circuit.capture_plan()?.stages;
    let (s, i) = ss
        .iter()
        .enumerate()
        .find_map(|(s, stage)| {
            stage
                .receiver_inputs(alloc)
                .iter()
                .position(|r| {
                    matches!(r, ReceiverInput::HeadwindGuard(_, _, HeadwindGuard::Failed))
                })
                .map(|i| (s, i))
        })
        .unwrap();
    let indices = &observed.stages[s].deployed.as_ref().unwrap().inputs[i].history_indices;
    let wrong = observed.histories[indices[1]].world_id.clone();
    assert_ne!(wrong, observed.histories[indices[0]].world_id);
    observed.histories[indices[0]].world_id = wrong;
    reject(
        "relabeled-held-out-world",
        mislabel,
        &native,
        &response,
        frozen,
    )?;
    let mut duplicate = prep()?.1;
    duplicate.stage_replay.as_mut().unwrap().fit_batches[1]
        .receiver_groups
        .insert(3);
    reject(
        "duplicate-fitted-group",
        duplicate,
        &native,
        &response,
        frozen,
    )?;
    let mut omitted = prep()?.1;
    omitted.stage_replay.as_mut().unwrap().fit_batches.remove(0);
    reject("omitted-fitted-group", omitted, &native, &response, frozen)?;
    let mut false_batch = prep()?.1;
    false_batch.stage_replay.as_mut().unwrap().fit_batches[1].executable_sha256 = old.clone();
    reject("wrong-batch-hash", false_batch, &native, &response, frozen)?;
    let mut reordered = prep()?.1;
    reordered
        .stage_replay
        .as_mut()
        .unwrap()
        .fit_batches
        .reverse();
    reject(
        "permuted-batch-order",
        reordered,
        &native,
        &response,
        frozen,
    )?;
    let mut altered_hash = prep()?.1;
    altered_hash
        .stage_replay
        .as_mut()
        .unwrap()
        .frozen_executable_sha256 = Some(old.clone());
    reject(
        "stale-frozen-batch-executable",
        altered_hash,
        &native,
        &response,
        frozen,
    )?;
    let mut changed = frozen.clone();
    changed.executable_sha256 = old;
    reject(
        "stale-frozen-report",
        prep()?.1,
        &native,
        &response,
        &changed,
    )?;
    reject("cancel-via-fisher", prep()?.1, &native, &cancel, frozen)?;
    let mut dead = native.clone();
    let target = dead
        .manifest
        .banks
        .get_mut(&WireBankKey(BANK))
        .unwrap()
        .get_mut(&LayerIndex::new(0))
        .unwrap()
        .iter_mut()
        .find(|e| e.slot_lo == entries[0].slot_lo)
        .unwrap();
    for v in target.w_down.iter_mut().flatten() {
        *v = 0.;
    }
    reject("borrow-from-fisher", prep()?.1, &dead, &borrow, frozen)?;
    Ok(release)
}

/// In this checkpoint the Fisher actuator owns exactly one output coordinate. Its
/// three bank neighbors have no writes there, so a stock/mounted difference on
/// that coordinate isolates its measured contribution on each real history.
pub(super) fn check_fisher(
    stock: &Observations,
    mounted: &Observations,
    release: &WireCartridgeManifestJson,
) -> Result<()> {
    let entries = super::entries_by_group(release);
    let axis = &stock.axes[3];
    let nonzero: Vec<_> = axis
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.0)
        .collect();
    let [(wire, 1.0)] = nonzero.as_slice() else {
        anyhow::bail!("fixture readout must select one positive wire");
    };
    ensure!(entries[..3]
        .iter()
        .all(|entry| entry.w_down[*wire].iter().all(|&v| v == 0.0)));
    ensure!(entries[3]
        .w_down
        .iter()
        .enumerate()
        .all(|(i, r)| i == *wire || r.iter().all(|&v| v == 0.0)));
    let key = super::NAMES[3];
    let metrics = &release.compilation.as_ref().unwrap().measurements[key];
    for bound in ["guard_owned_lower_signed_write", "guard_lower_signed_write"] {
        let mut forged = release.clone();
        let values = forged
            .compilation
            .as_mut()
            .unwrap()
            .measurements
            .get_mut(key)
            .unwrap();
        *values
            .get_mut(bound)
            .with_context(|| format!("missing Fisher measurement {bound}"))? += 0.75;
        assert_eq!(
            release.physical_executable_sha256()?,
            forged.physical_executable_sha256()?
        );
        assert!(
            forged.verify_dynamic_bank_release().is_err(),
            "original bank digest accepted a forged Fisher {bound}"
        );
    }
    for (kind, role, metric) in [
        (Kind::Failed, "on", "lower_signed_write"),
        (Kind::Passed, "off", "upper_off_l2"),
        (Kind::Background, "background", "max_background_l2"),
    ] {
        let worlds = stock.pick(3, EvidenceFold::Guard, kind);
        let enrolled = worlds.iter().map(|r| &r.world_id).collect::<BTreeSet<_>>();
        assert_eq!(
            metrics[&format!("guard_{role}_worlds")],
            enrolled.len() as f64
        );
        let on = kind == Kind::Failed;
        let initial = if on { f64::INFINITY } else { 0.0 };
        let mut whole = initial;
        let mut owned = initial;
        for (before, after) in worlds
            .into_iter()
            .zip(mounted.pick(3, EvidenceFold::Guard, kind))
        {
            assert_eq!(before.world_id, after.world_id);
            assert_eq!(before.tokens, after.tokens);
            let shift = after.mlp_output[*wire] - before.mlp_output[*wire];
            if on {
                whole = whole.min(shift);
                owned = owned.min(shift);
            } else {
                let norm = after
                    .mlp_output
                    .iter()
                    .zip(&before.mlp_output)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    .sqrt();
                whole = whole.max(norm);
                owned = owned.max(shift.abs());
            }
        }
        for (key, observed) in [
            (format!("guard_{metric}"), whole),
            (format!("guard_owned_{metric}"), owned),
        ] {
            let actual = metrics
                .get(&key)
                .with_context(|| format!("missing Fisher measurement {key}"))?;
            ensure!(
                (actual - observed).abs() <= 1e-12,
                "{key} committed {actual}, physical BF16 stock/mount measured {observed}"
            );
        }
    }
    Ok(())
}
