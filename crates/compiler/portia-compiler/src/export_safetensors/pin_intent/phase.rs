//! Deterministic switched SwiGLU producer for an allocated bank-presence signal.
use super::super::{
    export_cartridge_to_safetensors_dir_with_receipt, ExportSafetensorsOptions, WorkerLaunchOptions,
};
use super::transport;
use anyhow::{ensure, Context, Result};
use half::bf16;
use portia_arch::{
    model_identity::{resolve_model_family, EffectiveTokenizer},
    wire::{
        deployment::InstalledSubstrate, OmegaDarkFrame, RailConsumerWitness,
        WireCartridgeManifestJson, WireSlotEntryJson,
    },
};
use portia_core::LayerIndex;
use safetensors_surgeon::{read_checkpoint_tensor_f64, Qwen35GeometryWitness};
use std::{ops::Range, path::Path};

/// The allocator supplies absolute installed MLP offsets. Both compute and
/// readback use the same BF16 coefficients as a live bank mount.
pub fn phase_carrier_entry(
    installed: &Path,
    placement: Range<usize>,
    frame: &OmegaDarkFrame,
    probe_count: usize,
    amplitude: f32,
) -> Result<WireSlotEntryJson> {
    let geometry = Qwen35GeometryWitness::read(installed)?;
    let base = geometry.intermediate_size();
    let hidden = geometry.hidden_size();
    ensure!(
        placement.start >= base
            && placement
                .end
                .checked_sub(base)
                .is_some_and(|used| used <= portia_core::TOTAL_RESERVED_SLOTS)
            && probe_count.checked_mul(2) == placement.end.checked_sub(placement.start),
        "bank phase carrier exceeds its allocated SwiGLU footprint"
    );
    let names = ["model.", "model.language_model.", "model.llm."]
        .map(|p| format!("{p}layers.0.post_attention_layernorm.weight"));
    let (_, gamma) = read_checkpoint_tensor_f64(installed, &names)?;
    let gamma: Vec<_> = gamma.into_iter().map(|x| x as f32).collect();
    ensure!(
        gamma.len() == hidden,
        "bank phase producer has wrong layer-0 norm width"
    );
    let emitter = frame.bootstrap_slots(&gamma, probe_count, amplitude)?;
    let matrix = |v: &[f32], cols: usize| {
        v.chunks_exact(cols)
            .map(|row| {
                row.iter()
                    .copied()
                    .map(|x| bf16::from_f32(x).to_f32())
                    .collect()
            })
            .collect()
    };
    Ok(WireSlotEntryJson {
        slot_lo: placement.start,
        slot_hi: placement.end,
        w_gate: matrix(&emitter.gate_rows, hidden),
        w_up: matrix(&emitter.up_rows, hidden),
        w_down: matrix(&emitter.down_cols, placement.len()),
        ..Default::default()
    })
}

/// Materialize only the declared carrier over the original installed checkpoint.
/// Existing destination directories are never replaced. The independent verifier
/// calls the same exporter into a private directory and compares all loaded bytes.
pub fn materialize_phase_carrier_preview(
    installed: &Path,
    output: &Path,
    placement: Range<usize>,
    frame: &OmegaDarkFrame,
    probe_count: usize,
    amplitude: f32,
    widened_slots: usize,
) -> Result<InstalledSubstrate> {
    let base = Qwen35GeometryWitness::read(installed)?.intermediate_size();
    ensure!(
        widened_slots <= portia_core::TOTAL_RESERVED_SLOTS
            && placement
                .end
                .checked_sub(base)
                .is_some_and(|tail| tail <= widened_slots),
        "phase preview width must cover its allocated carrier"
    );
    let entry = phase_carrier_entry(installed, placement, frame, probe_count, amplitude)?;
    let model_id =
        resolve_model_family(&installed.to_string_lossy(), None)?.map(|family| family.to_string());
    let mut expected = WireCartridgeManifestJson {
        base_intermediate_size: base,
        widened_slots,
        model_id: model_id.clone(),
        ..Default::default()
    };
    expected
        .permanent_static
        .insert(LayerIndex::new(0), vec![entry]);
    let private = tempfile::tempdir()?;
    let manifest = private.path().join("phase-probe.json");
    std::fs::write(&manifest, serde_json::to_vec(&expected)?)?;
    let options = ExportSafetensorsOptions {
        static_only: true,
        launch_options: WorkerLaunchOptions {
            model_family: model_id,
            ..Default::default()
        },
        ..Default::default()
    };
    export_cartridge_to_safetensors_dir_with_receipt(
        installed,
        &manifest,
        output,
        &[],
        false,
        &options,
    )?
    .installed_substrate
    .context("phase preview exporter omitted its installed identity")
}

/// Replay the carrier-only static probe export independently and verify its
/// registered stock consumer activations and full-vocabulary disarmed outputs.
/// Final bank sealing additionally verifies the actual co-mounted executable.
pub fn verify_phase_carrier(
    installed: &Path,
    candidate: &Path,
    evidence_dir: &Path,
    witness: &RailConsumerWitness,
    target_layer: LayerIndex,
    placement: Range<usize>,
    installed_slot: Option<portia_arch::ir_id::ClipboardSlotId>,
) -> Result<()> {
    ensure!(
        witness.guard.admits(installed_slot),
        "carrier guard excludes a different native register"
    );
    let baseline = InstalledSubstrate::read(installed)?;
    let probe = InstalledSubstrate::read(candidate)?;
    ensure!(
        baseline == witness.baseline
            && probe == witness.producer
            && witness.producer_slot_lo == placement.start
            && placement.end.checked_sub(placement.start) == witness.probe_count.checked_mul(2),
        "phase measurements do not bind the installed substrate and allocated bank rows"
    );
    let geometry = Qwen35GeometryWitness::read(candidate)?;
    let width = geometry
        .intermediate_size()
        .checked_sub(baseline.base_intermediate_size)
        .context("phase preview narrows installed MLP")?;
    let private = tempfile::tempdir()?;
    let expected = materialize_phase_carrier_preview(
        installed,
        &private.path().join("probe"),
        placement,
        &witness.frame,
        witness.probe_count,
        witness.amplitude,
        width,
    )?;
    ensure!(
        expected == probe,
        "stock phase candidate differs from independent allocated-row export"
    );
    let receiver = transport::receiver_rows(
        candidate,
        evidence_dir,
        witness,
        target_layer.get(),
        &geometry,
        EffectiveTokenizer::read(installed)?.effective_vocab_size(),
    )?;
    receiver.verify_transported_presence()?;
    Ok(())
}

/// Stored in config.json so the installed-substrate fingerprint includes the
/// physical read window. The final stock consumer and guard observation remains
/// separate from this preview, just as for an ordinary layer-0 producer.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReferenceRailExit {
    last_consumer: usize,
    teardown_layer: usize,
    precursor_sha256: String,
    calibration_sha256: String,
}

pub fn check_consumer_window(checkpoint: &Path, layer: usize) -> Result<()> {
    let config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(checkpoint.join("config.json"))?)?;
    if let Some(value) = config.get("portia_reference_rail_exit") {
        let exit: ReferenceRailExit = serde_json::from_value(value.clone())?;
        ensure!(
            layer <= exit.last_consumer && exit.last_consumer < exit.teardown_layer,
            "reference consumer is outside its installed interior read window"
        );
    }
    Ok(())
}

/// Build the optional final Delta head after the last declared interior consumer.
/// The registered source must be exactly reproducible from the baseline and
/// declared layer-0 projection. Measurements of the uncompensated source only
/// calibrate the reader; publication still relies on the final stock output grid.
pub fn materialize_reference_rail_teardown(
    plan: &portia_arch::wire::RailCapturePlan,
    relative: &Path,
    calibration_file: &Path,
    widened_slots: usize,
) -> Result<InstalledSubstrate> {
    use portia_tensor_vm::in_weight::RamHeadWeights;
    use safetensors_surgeon::{
        stage_checkpoint_patch_no_clobber, OutputStrategy, Qwen35AttentionPayload,
        Qwen35HybridWidenPlan, Qwen35LayerType,
    };
    let base = relative.join(&plan.baseline_checkpoint);
    let output = relative.join(&plan.producer_checkpoint);
    let witness: RailConsumerWitness =
        serde_json::from_reader(std::fs::File::open(calibration_file)?)?;
    ensure!(
        plan.guard.admits(None)
            && witness.guard.admits(None)
            && plan.frame == witness.frame
            && plan.probe_count == witness.probe_count
            && plan.amplitude == witness.amplitude
            && plan.producer_slot_lo == witness.producer_slot_lo
            && plan.consumer_prefixes == witness.consumer_prefixes
            && InstalledSubstrate::read(&base)? == witness.baseline,
        "teardown calibration disagrees with the reference rail or stock baseline"
    );
    let private = tempfile::tempdir()?;
    let uncorrected = private.path().join("uncorrected");
    let width = plan
        .probe_count
        .checked_mul(2)
        .context("invalid rail width")?;
    let hi = plan
        .producer_slot_lo
        .checked_add(width)
        .context("invalid rail offset")?;
    let identity = materialize_phase_carrier_preview(
        &base,
        &uncorrected,
        plan.producer_slot_lo..hi,
        &plan.frame,
        plan.probe_count,
        plan.amplitude,
        widened_slots,
    )?;
    ensure!(
        identity == witness.producer,
        "registered uncompensated checkpoint differs from the emitted layer-0 precursor"
    );
    let g = Qwen35GeometryWitness::read(&uncorrected)?;
    let layer = g
        .layer_types()
        .enumerate()
        .filter(|(_, t)| *t == Qwen35LayerType::LinearAttention)
        .map(|(i, _)| i)
        .last()
        .context("reference teardown requires a native Delta layer")?;
    ensure!(
        plan.layer > 0
            && plan.layer < layer
            && g.layer_type(plan.layer) == Some(Qwen35LayerType::LinearAttention),
        "reference teardown must follow the last interior consumer"
    );
    let dir = calibration_file.parent().unwrap_or(Path::new("."));
    let vocab = EffectiveTokenizer::read(&uncorrected)?.effective_vocab_size();
    let reader = transport::exit_reader(&uncorrected, dir, &witness, layer, &g, vocab)?;
    let names = ["model.", "model.language_model.", "model.llm."]
        .map(|p| format!("{p}layers.{layer}.linear_attn.norm.weight"));
    let (shape, gains) = read_checkpoint_tensor_f64(&uncorrected, &names)?;
    ensure!(
        shape == [g.linear_value_head_dim()],
        "invalid native teardown gain"
    );
    let mut head = RamHeadWeights::new(&g, 1)?;
    head.teardown_rail(&reader, &plan.frame.rail, plan.amplitude, gains[0] as f32)?;
    let mut hybrid =
        Qwen35HybridWidenPlan::zero_widen_identity(1, 0, 0, OutputStrategy::CopyUnmodifiedShards);
    hybrid
        .attention_payloads
        .insert(layer, Qwen35AttentionPayload::Delta(head.into_payload()?));
    let patch = hybrid.into_patch_plan(&uncorrected)?;
    // The precursor is temporary. A published checkpoint must own all of its
    // unmodified backing files (including cross-device targets).
    let staged = stage_checkpoint_patch_no_clobber(&uncorrected, &output, &patch)?;
    let config_path = staged.stage_dir().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(&config_path)?)?;
    ensure!(
        config.get("portia_reference_rail_exit").is_none(),
        "reference teardown is already installed"
    );
    config["portia_reference_rail_exit"] = serde_json::to_value(ReferenceRailExit {
        last_consumer: plan.layer,
        teardown_layer: layer,
        precursor_sha256: identity.sha256,
        calibration_sha256: witness.capture_sha256,
    })?;
    std::fs::write(&config_path, serde_json::to_vec_pretty(&config)?)?;
    staged.verify_open_fds_and_reload_headers()?;
    let result = InstalledSubstrate::read(staged.stage_dir())?;
    staged.publish_no_clobber()?;
    Ok(result)
}
