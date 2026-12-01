//! Single-PID live-worker `bf16` silent-prefix & restored-input verification (`Brick 2C5` / `2D5`).

use super::manifest_and_sidecar::{
    classify_dtype_qualification, parse_gate_manifest, resolve_bf16_gate_checkpoint_dir,
    run_static_export_physical_gate_for_manifest, sidecar_bf16_logits_bytes_equal,
    sidecar_bf16_max_abs_diff, try_resolve_local_bf16_gate_checkpoint_dir,
    verified_optional_mlp_input_row_l2_diff, verify_sidecar_logits_against_reply,
    MixedGateMount, ReplyDtypeAccumulator, StaticExportPhysicalGateInput,
};
use super::{
    Bf16SilenceBankSummary, Bf16SilenceGateReport, Bf16SilenceGateThresholds,
    Bf16SilenceLayerSummary, NativeOverlayMountReceipt, MIN_LIVE_BF16_SILENCE_PREFIXES,
};
use anyhow::{ensure, Context, Result};
use portia_arch::model_identity::{ResolvedStopProfile, RoleBoundaryRequirement};
use portia_core::relay::protocol::{InspectBf16ForwardReply, InspectBf16ForwardRequest};
use portia_core::{CartridgeBank, LayerIndex};
use portia_runtime::{StdioQwenWorkerClient, WorkerTransport};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// Inputs to the live BF16 gate, sampled from the loaded tokenizer or supplied by a caller.
pub enum Bf16BackgroundPrefixes<'a> {
    Deterministic { count: usize },
    Explicit(&'a [Vec<u32>]),
}

fn worker_profile(
    worker: &mut StdioQwenWorkerClient,
    model_hint: Option<&str>,
) -> Result<ResolvedStopProfile> {
    let model = model_hint
        .unwrap_or(&worker.provenance.requested_model)
        .to_owned();
    let (profile, _) = crate::wsm_cli::worker_tokenizer(
        worker,
        &model,
        false,
        RoleBoundaryRequirement::StopTokensOnly,
    )?;
    Ok(profile)
}

pub(super) fn sidecar_vocab_width(worker: &mut StdioQwenWorkerClient) -> Result<Option<usize>> {
    let has_snapshot = worker
        .provenance
        .resolved_model_path
        .as_ref()
        .is_some_and(|p| Path::new(p).join("tokenizer.json").is_file());
    if has_snapshot
        || worker.provenance.effective_tokenizer_sha256.is_some()
        || worker.measured_hello().is_some()
    {
        Ok(Some(worker_profile(worker, None)?.effective_vocab_size()))
    } else {
        // An explicit-prefix diagnostic transport can exercise sidecar consistency without a checkpoint.
        Ok(None)
    }
}

/// Run the live-worker `bf16` silent-prefix & restored-input (`record_sidecar_out` ->
/// `restore_sidecar_path`) gate on a single worker PID (`0` subprocess respawn), requiring
/// qualified `"bfloat16"` worker compute dtype (`allow_fp16_dev == false`).
pub fn run_live_worker_bf16_silence_gate(
    worker: &mut StdioQwenWorkerClient,
    cartridge_path: &Path,
    inspect_layers: &[usize],
    prefix_token_batches: &[Vec<u32>],
    thresholds: &Bf16SilenceGateThresholds,
) -> Result<Bf16SilenceGateReport> {
    run_live_worker_bf16_silence_gate_with_options(
        worker,
        cartridge_path,
        inspect_layers,
        prefix_token_batches,
        thresholds,
        false,
    )
}

/// Run the live-worker `bf16` silent-prefix & restored-input gate across **all** edited layers
/// (`permanent_static ∪ banks ∪ native_slot_replacements ∪ inspect_layers`) and **all** target
/// banks, verifying worker `compute_dtype` (`--allow-fp16-dev` stamps `"diagnostic_fp16"`).
pub fn run_live_worker_bf16_silence_gate_with_options(
    worker: &mut StdioQwenWorkerClient,
    cartridge_path: &Path,
    inspect_layers: &[usize],
    prefix_token_batches: &[Vec<u32>],
    thresholds: &Bf16SilenceGateThresholds,
    allow_fp16_dev: bool,
) -> Result<Bf16SilenceGateReport> {
    run_live_worker_bf16_silence_gate_with_exported_checkpoint(
        worker,
        cartridge_path,
        inspect_layers,
        Bf16BackgroundPrefixes::Explicit(prefix_token_batches),
        thresholds,
        allow_fp16_dev,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_live_worker_bf16_silence_gate_with_exported_checkpoint(
    worker: &mut StdioQwenWorkerClient,
    cartridge_path: &Path,
    inspect_layers: &[usize],
    prefixes: Bf16BackgroundPrefixes<'_>,
    thresholds: &Bf16SilenceGateThresholds,
    allow_fp16_dev: bool,
    model_hint: Option<&str>,
    model_family_hint: Option<&str>,
    exported_checkpoint_dir: Option<&Path>,
) -> Result<Bf16SilenceGateReport> {
    let sampled;
    let (prefix_token_batches, effective_vocab) = match prefixes {
        Bf16BackgroundPrefixes::Deterministic { count } => {
            let profile = worker_profile(worker, model_hint)?;
            sampled = super::default_live_bf16_background_prefixes(count, &profile)?;
            (sampled.as_slice(), Some(profile.effective_vocab_size()))
        }
        Bf16BackgroundPrefixes::Explicit(batches) => (batches, sidecar_vocab_width(worker)?),
    };
    ensure!(
        prefix_token_batches.len() >= MIN_LIVE_BF16_SILENCE_PREFIXES,
        "run_live_worker_bf16_silence_gate requires >= {} background token prefixes, got {}",
        MIN_LIVE_BF16_SILENCE_PREFIXES,
        prefix_token_batches.len()
    );
    ensure!(
        prefix_token_batches.iter().all(|b| !b.is_empty()),
        "run_live_worker_bf16_silence_gate requires non-empty token prefix batches"
    );

    if let Some(width) = effective_vocab {
        ensure!(
            prefix_token_batches.iter().flatten().all(|&id| (id as usize) < width),
            "BF16 prefix contains a token outside the effective tokenizer ({width} rows)"
        );
    }

    let parsed = parse_gate_manifest(cartridge_path)?;
    let cartridge_sha256 = parsed.sha256.clone();
    let swept_banks = parsed.swept_banks.clone();
    let mut layer_union: BTreeSet<usize> = parsed.layers.iter().copied().collect();
    layer_union.extend(inspect_layers.iter().copied());
    if layer_union.is_empty() {
        layer_union.insert(0);
    }
    let effective_layers: Vec<usize> = layer_union.into_iter().collect();

    let mut dtype_acc = ReplyDtypeAccumulator::new();

    let initial_pid = worker.worker_pid();
    let stock_reload = worker
        .reload_cartridge_in_place(None, None)
        .context("failed unmounting worker to stock 'none' in place")?;
    ensure!(
        stock_reload.worker_pid == initial_pid,
        "worker PID changed during stock in-place reload: expected {initial_pid}, got {}",
        stock_reload.worker_pid
    );
    ensure!(
        !stock_reload.cartridge_mounted,
        "expected cartridge_mounted=false after reloading 'none'"
    );

    let sidecar_tmp = tempfile::tempdir().context("failed creating bf16 sidecar tempdir")?;
    let mut stock_replies = Vec::with_capacity(prefix_token_batches.len());
    let mut stock_sidecars = Vec::with_capacity(prefix_token_batches.len());

    for (idx, batch) in prefix_token_batches.iter().enumerate() {
        let sidecar_path = sidecar_tmp
            .path()
            .join(format!("stock_p{idx:04}.safetensors"));
        let reply = WorkerTransport::inspect_bf16_forward(
            worker,
            InspectBf16ForwardRequest {
                token_ids: batch.clone(),
                inspect_layers: effective_layers.clone(),
                bank: CartridgeBank::Base,
                restore_layer_inputs: BTreeMap::new(),
                restore_sidecar_path: None,
                record_sidecar_out: Some(sidecar_path.clone()),
                return_layer_inputs_inline: false,
                top_k_logits: 16,
            },
        )
        .with_context(|| format!("stock inspect_bf16_forward failed on prefix {idx}"))?;
        dtype_acc.observe(&reply);
        ensure!(
            sidecar_path.is_file(),
            "stock inspect_bf16_forward did not emit required sidecar file {} on prefix {idx}",
            sidecar_path.display()
        );
        verify_sidecar_logits_against_reply(&sidecar_path, batch.len(), effective_vocab, &reply)
            .with_context(|| {
                format!("stock bf16 `logits` sidecar failed validation on prefix {idx}")
            })?;
        let _ = sidecar_bf16_max_abs_diff(&sidecar_path, &sidecar_path, "logits", batch.len())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "stock bf16 `logits` sidecar {} is invalid, non-2D, or contains non-finite values on prefix {idx}",
                    sidecar_path.display()
                )
            })?;
        for &layer in &effective_layers {
            let lk = LayerIndex::new(layer);
            let stock_l = reply.layers.get(&lk).ok_or_else(|| {
                anyhow::anyhow!(
                    "stock inspect_bf16_forward reply missing required edited/inspected layer {layer} on prefix {idx}"
                )
            })?;
            ensure!(
                stock_l.down_write_l2.is_finite() && stock_l.exact_zero_fraction.is_finite(),
                "non-finite stock layer inspection telemetry at layer {layer} on prefix {idx}"
            );
            let _ = verified_optional_mlp_input_row_l2_diff(
                &sidecar_path,
                &sidecar_path,
                &format!("mlp_input.{layer}"),
                batch.len(),
            )?;
        }
        stock_replies.push(reply);
        stock_sidecars.push(sidecar_path);
    }

    let new_layer_map = || -> BTreeMap<usize, Bf16SilenceLayerSummary> {
        effective_layers
            .iter()
            .copied()
            .map(|layer| {
                (
                    layer,
                    Bf16SilenceLayerSummary {
                        layer,
                        max_stock_down_write_l2: 0.0,
                        max_restored_direct_slot_down_write_l2: 0.0,
                        max_end_to_end_slot_down_write_l2: 0.0,
                        max_upstream_mediated_drift_l2: 0.0,
                        max_appended_slot_gate: None,
                        min_exact_zero_fraction: 1.0,
                    },
                )
            })
            .collect()
    };

    let mut global_layer_acc = new_layer_map();
    let mut max_direct_slot_down_write_l2 = 0.0_f64;
    let mut max_end_to_end_slot_down_write_l2 = 0.0_f64;
    let mut max_upstream_mediated_drift_l2 = 0.0_f64;
    let mut max_abs_logit_diff = 0.0_f64;
    let mut min_argmax_match_fraction = 1.0_f64;
    let mut min_sha_match_fraction = 1.0_f64;
    let mut all_banks_hold = true;
    let mut all_banks_bit_identical = true;
    let mut per_bank = Vec::with_capacity(swept_banks.len());
    let mut mounted_sidecars_by_bank: BTreeMap<CartridgeBank, Vec<PathBuf>> = BTreeMap::new();
    let mut mounted_replies_by_bank: BTreeMap<CartridgeBank, Vec<InspectBf16ForwardReply>> =
        BTreeMap::new();

    let family = model_family_hint.or(parsed.manifest.model_family()?);
    let mixed = if parsed.has_widened_mlp_slots
        && (parsed.has_native_slot_replacements
            || parsed.has_projected_dense_edits
            || parsed.has_vocab_patches)
    {
        let stock = resolve_bf16_gate_checkpoint_dir(worker, model_hint, &parsed.manifest)?;
        Some(MixedGateMount::prepare(
            &parsed,
            cartridge_path,
            &stock,
            sidecar_tmp.path(),
            family,
        )?)
    } else {
        None
    };
    let mut native_overlay_mount = None;
    if parsed.has_widened_mlp_slots {
        let mut installed_worker;
        let (worker, path, sha) = if let Some(prepared) = &mixed {
            installed_worker = StdioQwenWorkerClient::spawn_default_with_options(
                &prepared.checkpoint.to_string_lossy(),
                &portia_core::CartridgeRequestSpec::UnpatchedBase,
                &portia_arch::model_identity::WorkerLaunchOptions {
                    model_family: family.map(str::to_owned),
                    ..Default::default()
                },
            )
            .context("spawning worker on the physically installed native substrate")?;
            native_overlay_mount = Some(NativeOverlayMountReceipt {
                worker_pid: installed_worker.worker_pid(),
                installed_sha256: prepared.installed_sha256.clone(),
                overlay_sha256: prepared.overlay_sha256.clone(),
            });
            (
                &mut installed_worker,
                prepared.overlay.as_path(),
                prepared.overlay_sha256.as_str(),
            )
        } else {
            (&mut *worker, cartridge_path, cartridge_sha256.as_str())
        };
        let pid = worker.worker_pid();
        let active_reload = worker
            .reload_cartridge_in_place(Some(path), Some(sha))
            .with_context(|| format!("mounting live overlay {}", path.display()))?;
        ensure!(
            active_reload.worker_pid == pid && active_reload.cartridge_mounted,
            "worker did not mount the requested overlay in place (expected PID {pid})"
        );

        let n_f64 = prefix_token_batches.len() as f64;
        for (bank_ord, &bank) in swept_banks.iter().enumerate() {
            let mut bank_layer_acc = new_layer_map();
            let mut bank_direct_l2 = 0.0_f64;
            let mut bank_e2e_l2 = 0.0_f64;
            let mut bank_drift_l2 = 0.0_f64;
            let mut bank_logit_diff = 0.0_f64;
            let mut bank_argmax_matches = 0usize;
            let mut bank_sha_matches = 0usize;
            let mut bank_sidecars = Vec::with_capacity(prefix_token_batches.len());
            let mut bank_replies = Vec::with_capacity(prefix_token_batches.len());

            for (idx, batch) in prefix_token_batches.iter().enumerate() {
                let stock_reply = &stock_replies[idx];
                let stock_sidecar = &stock_sidecars[idx];
                let active_sidecar = sidecar_tmp
                    .path()
                    .join(format!("active_b{bank_ord:02}_p{idx:04}.safetensors"));

                let restored_reply = WorkerTransport::inspect_bf16_forward(
                    worker,
                    InspectBf16ForwardRequest {
                        token_ids: batch.clone(),
                        inspect_layers: effective_layers.clone(),
                        bank,
                        restore_layer_inputs: BTreeMap::new(),
                        restore_sidecar_path: Some(stock_sidecar.clone()),
                        record_sidecar_out: None,
                        return_layer_inputs_inline: false,
                        top_k_logits: 16,
                    },
                )
                .with_context(|| {
                    format!(
                        "restored-input inspect_bf16_forward failed on bank {} prefix {idx}",
                        bank.wire_key()
                    )
                })?;
                dtype_acc.observe(&restored_reply);

                let active_reply = WorkerTransport::inspect_bf16_forward(
                    worker,
                    InspectBf16ForwardRequest {
                        token_ids: batch.clone(),
                        inspect_layers: effective_layers.clone(),
                        bank,
                        restore_layer_inputs: BTreeMap::new(),
                        restore_sidecar_path: None,
                        record_sidecar_out: Some(active_sidecar.clone()),
                        return_layer_inputs_inline: false,
                        top_k_logits: 16,
                    },
                )
                .with_context(|| {
                    format!(
                        "active inspect_bf16_forward failed on bank {} prefix {idx}",
                        bank.wire_key()
                    )
                })?;
                dtype_acc.observe(&active_reply);

                ensure!(
                    stock_sidecar.is_file() && active_sidecar.is_file(),
                    "missing required bf16 sidecar file(s) on bank {} prefix {idx}: stock={} (is_file={}), active={} (is_file={})",
                    bank.wire_key(),
                    stock_sidecar.display(),
                    stock_sidecar.is_file(),
                    active_sidecar.display(),
                    active_sidecar.is_file()
                );

                verify_sidecar_logits_against_reply(
                    &active_sidecar,
                    batch.len(),
                    effective_vocab,
                    &active_reply,
                )
                .with_context(|| {
                    format!(
                        "active bf16 `logits` sidecar failed validation on bank {} prefix {idx}",
                        bank.wire_key()
                    )
                })?;

                if active_reply.argmax_token_id == stock_reply.argmax_token_id {
                    bank_argmax_matches += 1;
                }

                let prefix_logit_diff = sidecar_bf16_max_abs_diff(
                    stock_sidecar,
                    &active_sidecar,
                    "logits",
                    batch.len(),
                )
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "failed computing exact finite 2D `[seq, vocab]` bf16 `logits` max_abs_diff between sidecars {} and {} on bank {} prefix {idx}",
                        stock_sidecar.display(),
                        active_sidecar.display(),
                        bank.wire_key()
                    )
                })?;
                bank_logit_diff = bank_logit_diff.max(prefix_logit_diff);
                let sidecar_bytes_eq =
                    sidecar_bf16_logits_bytes_equal(stock_sidecar, &active_sidecar, batch.len())
                        .unwrap_or(false);
                if prefix_logit_diff == 0.0
                    && sidecar_bytes_eq
                    && !stock_reply.full_logits_sha256.is_empty()
                    && active_reply.full_logits_sha256 == stock_reply.full_logits_sha256
                {
                    bank_sha_matches += 1;
                }

                for &layer in &effective_layers {
                    let lk = LayerIndex::new(layer);
                    let stock_l = stock_reply.layers.get(&lk).ok_or_else(|| {
                        anyhow::anyhow!(
                            "stock inspect_bf16_forward reply missing required layer {layer} on prefix {idx}"
                        )
                    })?;
                    let restored_l = restored_reply.layers.get(&lk).ok_or_else(|| {
                        anyhow::anyhow!(
                            "restored inspect_bf16_forward reply missing required layer {layer} on bank {} prefix {idx}",
                            bank.wire_key()
                        )
                    })?;
                    let active_l = active_reply.layers.get(&lk).ok_or_else(|| {
                        anyhow::anyhow!(
                            "active inspect_bf16_forward reply missing required layer {layer} on bank {} prefix {idx}",
                            bank.wire_key()
                        )
                    })?;
                    ensure!(
                        restored_l.down_write_l2.is_finite()
                            && active_l.down_write_l2.is_finite()
                            && active_l.exact_zero_fraction.is_finite()
                            && restored_l
                                .appended_slot_down_write_l2
                                .is_none_or(f64::is_finite)
                            && active_l
                                .appended_slot_down_write_l2
                                .is_none_or(f64::is_finite)
                            && active_l.appended_slot_gate_max.is_none_or(f64::is_finite),
                        "non-finite bf16 layer inspection scalar on bank {} layer {layer} prefix {idx}",
                        bank.wire_key()
                    );

                    let stock_write = stock_l.down_write_l2;
                    let direct_write = restored_l
                        .appended_slot_down_write_l2
                        .unwrap_or(0.0)
                        .max((restored_l.down_write_l2 - stock_write).abs());
                    let end_to_end_write = active_l
                        .appended_slot_down_write_l2
                        .unwrap_or(0.0)
                        .max((active_l.down_write_l2 - stock_write).abs());
                    let sidecar_drift_opt = verified_optional_mlp_input_row_l2_diff(
                        stock_sidecar,
                        &active_sidecar,
                        &format!("mlp_input.{layer}"),
                        batch.len(),
                    )?;
                    let mediated_drift = sidecar_drift_opt
                        .unwrap_or_else(|| (end_to_end_write - direct_write).abs())
                        .max((end_to_end_write - direct_write).abs());

                    bank_direct_l2 = bank_direct_l2.max(direct_write);
                    bank_e2e_l2 = bank_e2e_l2.max(end_to_end_write);
                    bank_drift_l2 = bank_drift_l2.max(mediated_drift);

                    for acc_map in [&mut bank_layer_acc, &mut global_layer_acc] {
                        if let Some(acc) = acc_map.get_mut(&layer) {
                            acc.max_stock_down_write_l2 =
                                acc.max_stock_down_write_l2.max(stock_write);
                            acc.max_restored_direct_slot_down_write_l2 =
                                acc.max_restored_direct_slot_down_write_l2.max(direct_write);
                            acc.max_end_to_end_slot_down_write_l2 =
                                acc.max_end_to_end_slot_down_write_l2.max(end_to_end_write);
                            acc.max_upstream_mediated_drift_l2 =
                                acc.max_upstream_mediated_drift_l2.max(mediated_drift);
                            acc.min_exact_zero_fraction =
                                acc.min_exact_zero_fraction.min(active_l.exact_zero_fraction);
                            if let Some(g) = active_l.appended_slot_gate_max {
                                acc.max_appended_slot_gate =
                                    Some(acc.max_appended_slot_gate.map_or(g, |prev| prev.max(g)));
                            }
                        }
                    }
                }
                bank_sidecars.push(active_sidecar);
                bank_replies.push(active_reply);
            }

            mounted_sidecars_by_bank.insert(bank, bank_sidecars);
            mounted_replies_by_bank.insert(bank, bank_replies);

            let bank_argmax_frac = (bank_argmax_matches as f64) / n_f64;
            let bank_sha_frac = (bank_sha_matches as f64) / n_f64;
            let bank_bit_identical =
                bank_logit_diff == 0.0 && bank_sha_matches == prefix_token_batches.len();
            let bank_holds = bank_direct_l2 <= thresholds.max_direct_slot_down_write_l2
                && bank_e2e_l2 <= thresholds.max_end_to_end_slot_down_write_l2
                && bank_logit_diff <= thresholds.max_abs_logit_diff
                && bank_argmax_frac >= thresholds.min_argmax_match_fraction;

            max_direct_slot_down_write_l2 = max_direct_slot_down_write_l2.max(bank_direct_l2);
            max_end_to_end_slot_down_write_l2 =
                max_end_to_end_slot_down_write_l2.max(bank_e2e_l2);
            max_upstream_mediated_drift_l2 = max_upstream_mediated_drift_l2.max(bank_drift_l2);
            max_abs_logit_diff = max_abs_logit_diff.max(bank_logit_diff);
            min_argmax_match_fraction = min_argmax_match_fraction.min(bank_argmax_frac);
            min_sha_match_fraction = min_sha_match_fraction.min(bank_sha_frac);
            all_banks_hold &= bank_holds;
            all_banks_bit_identical &= bank_bit_identical;

            per_bank.push(Bf16SilenceBankSummary {
                bank,
                max_direct_slot_down_write_l2: bank_direct_l2,
                max_end_to_end_slot_down_write_l2: bank_e2e_l2,
                max_upstream_mediated_drift_l2: bank_drift_l2,
                max_abs_logit_diff: bank_logit_diff,
                argmax_match_fraction: bank_argmax_frac,
                exact_logits_sha256_match_fraction: bank_sha_frac,
                per_layer: bank_layer_acc.into_values().collect(),
                bit_identical_all_positions: bank_bit_identical,
                tolerance_gate_holds: bank_holds,
                bank_holds,
            });
        }
    } else {
        for stock_reply in &stock_replies {
            for &layer in &effective_layers {
                if let Some(stock_l) = stock_reply.layers.get(&LayerIndex::new(layer)) {
                    if let Some(acc) = global_layer_acc.get_mut(&layer) {
                        acc.max_stock_down_write_l2 =
                            acc.max_stock_down_write_l2.max(stock_l.down_write_l2);
                    }
                }
            }
        }
    }

    let local_ckpt_dir_opt = try_resolve_local_bf16_gate_checkpoint_dir(worker, model_hint);
    let should_exercise_deployed_export = exported_checkpoint_dir.is_some()
        || parsed.needs_static_physical_gate()
        || local_ckpt_dir_opt.is_some();
    let mut exercised_deployed_export = false;
    let mut exported_vs_mounted_max_abs_logit_diff: Option<f64> = None;

    if should_exercise_deployed_export {
        let stock_ckpt_dir = match local_ckpt_dir_opt {
            Some(p) => p,
            None => resolve_bf16_gate_checkpoint_dir(worker, model_hint, &parsed.manifest)?,
        };
        let physical_banks = run_static_export_physical_gate_for_manifest(
            &StaticExportPhysicalGateInput {
                stock_ckpt_dir: &stock_ckpt_dir,
                explicit_exported_dir: exported_checkpoint_dir,
                mixed_mount: mixed.as_ref(),
                cartridge_path,
                parsed: &parsed,
                model_family_hint,
                prefix_token_batches,
                effective_layers: &effective_layers,
                stock_replies: &stock_replies,
                stock_sidecars: &stock_sidecars,
                mounted_sidecars_by_bank: &mounted_sidecars_by_bank,
                mounted_replies_by_bank: &mounted_replies_by_bank,
            },
            &mut dtype_acc,
        )?;
        exercised_deployed_export = true;
        for (bank, phys_eval) in physical_banks {
            let mounted_diff = phys_eval.exported_vs_mounted_max_abs_logit_diff;
            if let Some(diff) = mounted_diff {
                exported_vs_mounted_max_abs_logit_diff = Some(
                    exported_vs_mounted_max_abs_logit_diff
                        .map_or(diff, |previous| previous.max(diff)),
                );
            }

            let phys_rep = phys_eval.report;
            let phys_sha_frac = phys_eval.exact_logits_sha256_match_fraction;

            let phys_direct_l2 = phys_rep
                .active_vs_zero_widen
                .restored_input_direct_delta_l2
                .max(phys_rep.zero_widen_vs_stock.restored_input_direct_delta_l2);
            let phys_drift_l2 = phys_rep
                .active_vs_zero_widen
                .upstream_drift_mediated_l2
                .max(phys_rep.zero_widen_vs_stock.upstream_drift_mediated_l2);
            let phys_e2e_l2 = phys_direct_l2.max(phys_drift_l2);
            let phys_logit_diff = phys_rep
                .active_vs_zero_widen
                .max_abs_logit_diff_vs_control
                .max(phys_rep.zero_widen_vs_stock.max_abs_logit_diff_vs_control)
                .max(mounted_diff.unwrap_or(0.0));
            let phys_argmax_frac = phys_rep
                .active_vs_zero_widen
                .argmax_match_fraction
                .min(phys_rep.zero_widen_vs_stock.argmax_match_fraction);
            let phys_bit_identical =
                phys_rep.bit_identical_all_positions && phys_eval.exported_vs_mounted_bit_identical;

            let phys_thresholds_ok = phys_rep.gate_holds
                && phys_direct_l2 <= thresholds.max_direct_slot_down_write_l2
                && phys_e2e_l2 <= thresholds.max_end_to_end_slot_down_write_l2
                && phys_logit_diff <= thresholds.max_abs_logit_diff
                && phys_argmax_frac >= thresholds.min_argmax_match_fraction;

            max_direct_slot_down_write_l2 = max_direct_slot_down_write_l2.max(phys_direct_l2);
            max_end_to_end_slot_down_write_l2 = max_end_to_end_slot_down_write_l2.max(phys_e2e_l2);
            max_upstream_mediated_drift_l2 = max_upstream_mediated_drift_l2.max(phys_drift_l2);
            max_abs_logit_diff = max_abs_logit_diff.max(phys_logit_diff);
            min_argmax_match_fraction = min_argmax_match_fraction.min(phys_argmax_frac);
            min_sha_match_fraction = min_sha_match_fraction.min(phys_sha_frac);
            all_banks_hold &= phys_thresholds_ok;
            all_banks_bit_identical &= phys_bit_identical;

            if let Some(b) = per_bank.iter_mut().find(|b| b.bank == bank) {
                b.max_direct_slot_down_write_l2 =
                    b.max_direct_slot_down_write_l2.max(phys_direct_l2);
                b.max_end_to_end_slot_down_write_l2 =
                    b.max_end_to_end_slot_down_write_l2.max(phys_e2e_l2);
                b.max_upstream_mediated_drift_l2 =
                    b.max_upstream_mediated_drift_l2.max(phys_drift_l2);
                b.max_abs_logit_diff = b.max_abs_logit_diff.max(phys_logit_diff);
                b.argmax_match_fraction = b.argmax_match_fraction.min(phys_argmax_frac);
                b.exact_logits_sha256_match_fraction =
                    b.exact_logits_sha256_match_fraction.min(phys_sha_frac);
                b.bit_identical_all_positions &= phys_bit_identical;
                b.tolerance_gate_holds &= phys_thresholds_ok;
                b.bank_holds &= phys_thresholds_ok;
            } else {
                // The physical arm measures all layers together; no layer-specific value was observed.
                per_bank.push(Bf16SilenceBankSummary {
                    bank,
                    max_direct_slot_down_write_l2: phys_direct_l2,
                    max_end_to_end_slot_down_write_l2: phys_e2e_l2,
                    max_upstream_mediated_drift_l2: phys_drift_l2,
                    max_abs_logit_diff: phys_logit_diff,
                    argmax_match_fraction: phys_argmax_frac,
                    exact_logits_sha256_match_fraction: phys_sha_frac,
                    per_layer: Vec::new(),
                    bit_identical_all_positions: phys_bit_identical,
                    tolerance_gate_holds: phys_thresholds_ok,
                    bank_holds: phys_thresholds_ok,
                });
            }
        }
    }

    let obs = dtype_acc.finish();
    let qual = classify_dtype_qualification(
        obs.observed_dtype.as_deref(),
        obs.observed_native_bf16,
        allow_fp16_dev,
    );
    let compute_dtype = obs.observed_dtype.unwrap_or_else(|| "missing".to_string());
    let active_bank = per_bank
        .iter()
        .find(|b| !b.bank_holds)
        .or_else(|| per_bank.first())
        .map_or(CartridgeBank::Base, |b| b.bank);
    let tolerance_gate_holds = all_banks_hold;
    let bit_identical_all_positions = all_banks_bit_identical
        && max_abs_logit_diff == 0.0
        && (min_sha_match_fraction - 1.0).abs() == 0.0;
    let gate_holds = tolerance_gate_holds && qual.dtype_ok;
    let production_bf16_qualified = gate_holds
        && compute_dtype == "bfloat16"
        && obs.observed_native_bf16 == Some(true)
        && qual.qualification_tier == "qualified_bf16";

    Ok(Bf16SilenceGateReport {
        worker_pid: initial_pid,
        native_overlay_mount,
        cartridge_sha256,
        active_bank,
        swept_banks,
        per_bank,
        compute_dtype,
        qualification_tier: qual.qualification_tier,
        prefixes_checked: prefix_token_batches.len(),
        inspect_layers: effective_layers,
        max_direct_slot_down_write_l2,
        max_end_to_end_slot_down_write_l2,
        max_upstream_mediated_drift_l2,
        max_abs_logit_diff,
        argmax_match_fraction: min_argmax_match_fraction,
        exact_logits_sha256_match_fraction: min_sha_match_fraction,
        per_layer: if parsed.has_widened_mlp_slots { global_layer_acc.into_values().collect() } else { Vec::new() },
        thresholds: thresholds.clone(),
        exercised_deployed_export,
        exported_vs_mounted_max_abs_logit_diff,
        bit_identical_all_positions,
        tolerance_gate_holds,
        production_bf16_qualified,
        gate_holds,
    })
}
