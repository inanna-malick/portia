//! Builder, provenance fingerprint, and plain `JSON-RPC 2.0` session server subcommands.

mod placement;
mod scorecard;
mod fit;
pub use fit::pin_projection::verify_stage_forward;

use crate::compile::{
    compile_model_source, plan_for_model,
};
use crate::model_identity::{
    compute_snapshot_compatibility_key, inspect_cartridge,
    InspectedCartridge, RuntimeProvenance, WorkerLaunchOptions,
};
use crate::{compile_garak, export_safetensors};
use anyhow::{bail, Context, Result};
use portia_compiler::wire::{WireCartridgeManifestJson, WireSiteCartridgeManifestJson};
use portia_core::relay::{verify_single_pen_schedule, PenSpanRecord};
use portia_core::{
    CartridgeRequestSpec, CheckpointCompatibilityKey, ComputeDtype, LayerIndex, LoopSiteCoord, WireBankKey,
};
use portia_rpc::{run_rpc_stdio_server, serve_unix_socket};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Parse a CLI `--include-bank` argument via [`WireBankKey`]'s `FromStr` implementation.
pub fn parse_wire_bank_key_cli(raw: &str) -> std::result::Result<WireBankKey, String> {
    raw.parse::<WireBankKey>().map_err(|e| e.to_string())
}

/// Mutually-exclusive bank-export mode for `portia-cli export-safetensors`
/// (`|Type| == |ValidStates|`; rejects contradictory `--static-only --include-bank ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportBankSelection {
    All,
    StaticOnly,
    DynamicSubset(BTreeSet<WireBankKey>),
}

impl ExportBankSelection {
    pub fn try_from_cli(static_only: bool, include_banks: &[WireBankKey]) -> Result<Self> {
        if static_only && !include_banks.is_empty() {
            bail!("conflicting export flags: `--static-only` cannot be combined with `--include-bank`");
        }
        if static_only {
            Ok(Self::StaticOnly)
        } else if include_banks.is_empty() {
            Ok(Self::All)
        } else {
            Ok(Self::DynamicSubset(include_banks.iter().copied().collect()))
        }
    }

    pub fn try_from_raw_flags(static_only: bool, raw_include_banks: &[String]) -> Result<Self> {
        let parsed: Vec<WireBankKey> = raw_include_banks
            .iter()
            .map(|s| s.parse::<WireBankKey>().map_err(anyhow::Error::from))
            .collect::<Result<_>>()?;
        Self::try_from_cli(static_only, &parsed)
    }

    #[must_use]
    pub const fn is_static_only(&self) -> bool {
        matches!(self, Self::StaticOnly)
    }

    #[must_use]
    pub fn include_bank_wire_keys(&self) -> Vec<String> {
        match self {
            Self::All | Self::StaticOnly => Vec::new(),
            Self::DynamicSubset(banks) => banks.iter().map(ToString::to_string).collect(),
        }
    }
}

/// Discriminated cartridge manifest topology kind emitted by [`run_fingerprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CartridgeManifestTopologyKind {
    UnpatchedBase,
    Layer,
    Site,
}

/// Cartridge provenance & topology summary produced by [`run_fingerprint`] via [`inspect_cartridge`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeFingerprintSummary {
    pub manifest_kind: CartridgeManifestTopologyKind,
    pub provenance: RuntimeProvenance,
    pub base_intermediate_size: usize,
    pub widened_slots: usize,
    pub banks: Vec<String>,
    pub coordinates: Vec<String>,
    pub permanent_static_coordinates: Vec<String>,
    pub vocab_patches_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_custody: Option<portia_compiler::export_safetensors::receipt::PlacementCustody>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_release_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_shutter_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_compatibility: Option<CheckpointCompatibilityKey>,
}

/// Output of [`run_fingerprint`] across local checkpoint snapshots and 2D/site cartridge manifests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FingerprintReceipt {
    Snapshot(CheckpointCompatibilityKey),
    Cartridge(Box<CartridgeFingerprintSummary>),
}

/// Parse `--dtype` CLI strings (`bfloat16`/`bf16`, `float16`/`fp16`, `float32`/`fp32`) into [`ComputeDtype`].
pub fn parse_fingerprint_dtype(raw: &str) -> Result<ComputeDtype> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "bfloat16" | "bf16" => Ok(ComputeDtype::Bfloat16),
        "float16" | "fp16" => Ok(ComputeDtype::Float16),
        "float32" | "fp32" => Ok(ComputeDtype::Float32),
        other => bail!(
            "unsupported --dtype {other:?}; expected bfloat16/bf16, float16/fp16, or float32/fp32"
        ),
    }
}

#[derive(Debug, clap::Args)]
pub struct CompileArgs {
    #[command(flatten)]
    pub fitting: fit::FitArgs,
    /// Capture JSON. Omit only with both --emit-circuit-plan and --model.
    #[arg(long, required_unless_present = "model")]
    pub input_json: Option<PathBuf>,
    /// Model ID, scale alias, or local snapshot for a standalone SQL plan.
    #[arg(long, conflicts_with = "input_json", requires = "emit_circuit_plan")]
    pub model: Option<String>,
    /// Verify recipe token IDs and starter text against this tokenizer.json.
    #[arg(long, value_name = "PATH", requires = "emit_circuit_plan")]
    pub tokenizer: Option<PathBuf>,
    #[arg(long, value_name = "DB_TARGET")]
    pub db: Option<String>,
    #[arg(long)]
    pub read_only: bool,
    /// Emit the Rust recipe for the captured domain or requested SQL model.
    #[arg(long)]
    pub emit_circuit_plan: bool,
    /// Enumerate physical probe sites and causal predecessor allocations before fitting.
    #[arg(long, requires="input_json", conflicts_with_all=["emit_circuit_plan","emit_fit_request","fit_response"])]
    pub emit_placement_request: bool,
    /// Resolve a RailCapturePlan against the original and producer-installed checkpoints.
    #[arg(long,requires="input_json",conflicts_with_all=["emit_placement_request","emit_circuit_plan","compilation_mode"])]
    pub emit_rail_capture_request: bool,
    /// Create the capture plan's absent producer checkpoint with this many allocated SwiGLU slots.
    #[arg(long, requires = "emit_rail_capture_request")]
    pub materialize_rail_preview_width: Option<std::num::NonZeroUsize>,
    /// Calibrate a final private DeltaNet head on this uncompensated last-layer capture.
    #[arg(long, requires = "materialize_rail_preview_width")]
    pub rail_teardown_calibration: Option<PathBuf>,
    /// Resolve a RailFramePlan and its coactive physical addresses against the tied checkpoint.
    #[arg(long,requires="input_json",conflicts_with_all=["emit_rail_capture_request","emit_placement_request","emit_circuit_plan","compilation_mode"])]
    pub emit_rail_frame_request: bool,
    /// Re-elaborate the current SQL recipe for the captured sites against the original checkpoint.
    #[arg(long, requires_all = ["emit_circuit_plan", "input_json"])]
    pub refresh_sql_recipe: bool,
    /// Optional output directory for single-pass M+K static Layer-A `.safetensors` trunk patches
    /// (`AddProjectedDense2D` `LowRankFactors`) emitted alongside `--out-json`.
    #[arg(
        long,
        value_name = "DIR",
        conflicts_with_all = [
            "emit_circuit_plan",
            "emit_placement_request",
            "emit_fit_request",
            "emit_rail_capture_request",
            "emit_rail_frame_request"
        ]
    )]
    pub out_trunk_dir: Option<PathBuf>,
    /// Output path (UTF-8, also included in the JSON receipt).
    #[arg(long, value_hint = clap::ValueHint::FilePath)]
    pub out_json: String,
}

pub fn compile_subcommand(args: &CompileArgs) -> Result<()> {
    let t0 = std::time::Instant::now();
    let input = args.input_json.as_deref();
    let out_json = Path::new(&args.out_json);
    if args.emit_rail_capture_request || args.emit_rail_frame_request {
        let input=input.context("rail request requires a capture plan")?;
        let base=input.parent().unwrap_or(Path::new("."));
        let plan=serde_json::from_reader(std::fs::File::open(input)?)?;
        let request=if args.emit_rail_frame_request {
            serde_json::to_value(portia_compiler::export_safetensors::prepare_rail_frame(&serde_json::from_value(plan)?,base)?)?
        } else {
            let plan: portia_compiler::wire::RailCapturePlan = serde_json::from_value(plan)?;
            if let Some(width) = args.materialize_rail_preview_width {
                let hi = plan.probe_count.checked_mul(2)
                    .and_then(|n| plan.producer_slot_lo.checked_add(n))
                    .context("rail preview slot range overflows")?;
                if let Some(calibration) = &args.rail_teardown_calibration {
                    portia_compiler::export_safetensors::materialize_reference_rail_teardown(&plan,base,calibration,width.get())?;
                } else {
                    portia_compiler::export_safetensors::materialize_phase_carrier_preview(
                        &base.join(&plan.baseline_checkpoint), &base.join(&plan.producer_checkpoint),
                        plan.producer_slot_lo..hi, &plan.frame, plan.probe_count, plan.amplitude, width.get(),
                    )?;
                }
            }
            serde_json::to_value(portia_compiler::export_safetensors::prepare_rail_capture(&plan,base)?)?
        };
        let parent=out_json.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let out=tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer_pretty(out.as_file(),&request)?;
        out.as_file().sync_all()?;
        out.persist_noclobber(out_json)?;
        return Ok(());
    }
    let model = args.model.as_deref();
    anyhow::ensure!(
        model.is_none() || (args.emit_circuit_plan && input.is_none()),
        "--model requires --emit-circuit-plan and cannot be combined with --input-json"
    );
    if args.emit_circuit_plan {
        if let Some(path) = input {
            if let Some(capture) = portia_compiler::cartridge_compile::category_v2::topic_fence::read_capture(path)? {
                anyhow::ensure!(args.tokenizer.is_none() && !args.refresh_sql_recipe,"TopicFence reads the capture-bound checkpoint geometry");
                return capture.emit_plan(path,out_json);
            }
        }
        let source = model.map(compile_model_source).transpose()?;
        let tokenizer = match (
            &args.tokenizer,
            source.as_ref().and_then(|s| s.local_checkpoint_dir()),
        ) {
            (Some(path), _) => Some(path.clone()),
            (None, Some(snapshot)) => {
                let path = snapshot.as_path().join("tokenizer.json");
                match std::fs::symlink_metadata(&path) {
                    Ok(_) => Some(path),
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                    Err(err) => {
                        return Err(err).with_context(|| format!("checking {}", path.display()))
                    }
                }
            }
            (None, None) => None,
        };
        let plan_source = match input {
            Some(path) => portia_sql_recipes::SqlPlanSource::Capture(path),
            None => portia_sql_recipes::SqlPlanSource::Model(source.as_ref().context("--model is required without --input-json")?),
        };
        portia_sql_recipes::check_plan_destination(out_json, plan_source, tokenizer.as_deref())?;
        let (plan, checkpoint_tokenizer) = match plan_source {
            portia_sql_recipes::SqlPlanSource::Capture(path) => portia_sql_recipes::sql_circuit_plan_from_capture_json(path, tokenizer.as_deref(),
                if args.refresh_sql_recipe { portia_sql_recipes::CaptureRecipeSelection::Refresh }
                else { portia_sql_recipes::CaptureRecipeSelection::Recorded })?,
            portia_sql_recipes::SqlPlanSource::Model(model) => {
                let (plan, path) = plan_for_model(model, tokenizer.as_deref())?;
                (plan, portia_sql_recipes::SqlPlanTokenizer::checkpoint(path))
            }
        };
        if let Some(explicit) = tokenizer.as_deref().filter(|path| *path != checkpoint_tokenizer.path()) {
            portia_sql_recipes::verify_sql_plan_tokenizer(&plan, explicit)
                .with_context(|| format!("verifying SQL recipe with {}", explicit.display()))?;
        }
        portia_sql_recipes::publish_sql_circuit_plan(
            &plan,
            out_json,
            plan_source,
            &checkpoint_tokenizer,
        )?;
        if let Some(path) = tokenizer {
            eprintln!("Verified SQL recipe token IDs with {}", path.display());
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "out_json": out_json,
                "schema_version": portia_compiler::ir::CIRCUIT_PLAN_V2_SCHEMA_VERSION,
                "scale_tier": plan.scale_tier,
                "d_model": plan.d_model,
                "width_scale": plan.width_scale,
                "aux_layer": plan.aux_layer,
                "target_layer": plan.target_layer,
                "causal_stage_count": plan.causal_stage_count,
                "elapsed_ms": elapsed_ms,
            }))?
        );
        return Ok(());
    }
    let input_json = input
        .context("--input-json is required unless --emit-circuit-plan and --model are supplied")?;
    if args.emit_placement_request { return placement::emit(input_json,out_json); }
    crate::compile::validate_target_database(args.db.as_deref().map(Path::new))?;
    fit::compile(input_json,out_json,&args.fitting,args.fitting.compilation_mode.unwrap_or(fit::FitMode::ReleaseSealed),args.read_only)?;
    if let Some(trunk_dir) = &args.out_trunk_dir {
        let mut dense_specs =
            portia_compiler::export_safetensors::parse_projected_dense_edits_from_json_file(input_json)?;
        if dense_specs.is_empty() && out_json.is_file() {
            dense_specs =
                portia_compiler::export_safetensors::parse_projected_dense_edits_from_json_file(out_json)?;
        }
        if !dense_specs.is_empty() {
            let ckpt = args
                .fitting
                .installed_checkpoint
                .as_deref()
                .context("--out-trunk-dir with projected_dense_edits requires --installed-checkpoint")?;
            let _ = portia_compiler::export_safetensors::export_projected_dense_trunk_patch(
                ckpt,
                trunk_dir,
                &dense_specs,
                false,
            )?;
        }
    }
    Ok(())
}

pub fn compile_garak_subcommand(
    input_json: &Path,
    out_json: Option<&Path>,
    slot_offset: Option<usize>,
    widened_slots: Option<usize>,
    max_bg_leakage: Option<f64>,
    readout_only: bool,
) -> Result<()> {
    compile_garak::run_compile_garak_subcommand(
        input_json,
        out_json,
        &compile_garak::CompileGarakCliOverrides {
            slot_offset,
            widened_slots,
            max_bg_leakage,
        },
        readout_only,
        std::io::stdout().lock(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn export_safetensors_subcommand(
    checkpoint_dir: &Path,
    cartridge_json: Option<&Path>,
    out_dir: &Path,
    bank_selection: ExportBankSelection,
    copy_unmodified_shards: bool,
    placement_diagnostic: bool,
    placement_evidence: Option<PathBuf>,
    placement_evidence_sha256: Option<String>,
    patch_exo_tokenizer: bool,
    skeleton_safetensors: Option<PathBuf>,
    pad_experts_to_multiple: Option<usize>,
    zero_widen_slots: Option<usize>,
    native_slot_replace: bool,
    model_family: Option<String>,
    allow_cartridge_model_mismatch: bool,
) -> Result<()> {
    if let Some(widened_slots) = zero_widen_slots {
        let nz = std::num::NonZeroUsize::new(widened_slots)
            .ok_or_else(|| anyhow::anyhow!("--zero-widen-slots must be >= 1"))?;
        let receipt = export_safetensors::export_zero_widen_checkpoint_with_family(
            checkpoint_dir,
            out_dir,
            nz,
            copy_unmodified_shards,
            model_family.as_deref(),
        )?;
        println!("{}", serde_json::to_string_pretty(&receipt)?);
        return Ok(());
    }
    let cart_path = match CartridgeRequestSpec::from_optional_cli_path(cartridge_json) {
        CartridgeRequestSpec::ExplicitFile(path) => path,
        CartridgeRequestSpec::UnpatchedBase => bail!("export requires a cartridge manifest"),
        CartridgeRequestSpec::AutoDefaultForModel => bail!("--cartridge-json is required unless --zero-widen-slots is passed"),
    };
    let include_banks = bank_selection.include_bank_wire_keys();
    let options = export_safetensors::ExportSafetensorsOptions {
        placement_evidence: match (placement_diagnostic, placement_evidence, placement_evidence_sha256) {
            (true, None, None) => export_safetensors::PlacementExportUse::Diagnostic,
            (false, Some(result), Some(expected_sha256)) => export_safetensors::PlacementExportUse::Verify{result,expected_sha256},
            (false, None, None) => export_safetensors::PlacementExportUse::RequireEvidence,
            _ => bail!("a release requires an evidence file and its independently recorded digest"),
        },
        static_only: bank_selection.is_static_only(),
        patch_exo_tokenizer,
        skeleton_safetensors,
        pad_experts_to_multiple,
        placement: if native_slot_replace {
            Some(export_safetensors::QwenExportPlacement::NativeSlotReplace)
        } else {
            None
        },
        launch_options: WorkerLaunchOptions {
            model_family,
            allow_cartridge_model_mismatch,
            trace_jsonl: None,
        },
        // 3D `Inkling2Loop` MoE exports compose the recipe compiler here, so `portia-compiler`
        // links no `Arrow`/`Parquet`.
        inkling_planner: Some(std::sync::Arc::new(
            portia_compiler_inkling::NativeInkling3dExportPlanner,
        )),
        ..Default::default()
    };
    let receipt = export_safetensors::export_cartridge_to_safetensors_dir_with_receipt(
        checkpoint_dir,
        &cart_path,
        out_dir,
        &include_banks,
        copy_unmodified_shards,
        &options,
    )?;
    println!("{}", serde_json::to_string_pretty(&receipt.patch_receipt)?);
    Ok(())
}

pub fn verify_schedule_subcommand(schedule_json: &Path) -> Result<()> {
    let raw = std::fs::read_to_string(schedule_json)?;
    let spans: Vec<PenSpanRecord> = serde_json::from_str(&raw)?;
    verify_single_pen_schedule(&spans, portia_sql_types::lexer::sql_has_unclosed_quote)?;
    println!("{{\"ok\":true,\"verified_spans\":{}}}", spans.len());
    Ok(())
}

fn inspect_manifest_directly(
    cart_path: Option<&Path>,
    allow_cartridge_model_mismatch: bool,
) -> Result<InspectedCartridge> {
    let mut provenance = RuntimeProvenance {
        model_mismatch_override: allow_cartridge_model_mismatch,
        ..Default::default()
    };
    let Some(cart_path) = cart_path else {
        return Ok(InspectedCartridge::UnpatchedBase { provenance });
    };
    let bytes = std::fs::read(cart_path)
        .with_context(|| format!("reading cartridge {}", cart_path.display()))?;
    let raw_str = std::str::from_utf8(&bytes)
        .with_context(|| format!("cartridge {} is not valid UTF-8", cart_path.display()))?;
    provenance.cartridge_path = Some(cart_path.display().to_string());
    provenance.cartridge_sha256 = Some(hex::encode(Sha256::digest(&bytes)));

    match WireCartridgeManifestJson::from_json_str(raw_str) {
        Ok(manifest) => {
            provenance.cartridge_model_family =
                crate::model_identity::parse_recorded_model_family(manifest.model_family()?)?;
            provenance.checkpoint_revision = manifest
                .header
                .as_ref()
                .and_then(|h| h.checkpoint_revision.clone());
            Ok(InspectedCartridge::Layer {
                provenance,
                manifest: Box::new(manifest),
            })
        }
        Err(layer_err) => match WireSiteCartridgeManifestJson::from_json_str(raw_str) {
            Ok(manifest) => {
                provenance.cartridge_model_family =
                    crate::model_identity::parse_recorded_model_family(manifest.model_family()?)?;
                provenance.checkpoint_revision = manifest
                    .header
                    .as_ref()
                    .and_then(|h| h.checkpoint_revision.clone());
                Ok(InspectedCartridge::Site {
                    provenance,
                    manifest: Box::new(manifest),
                })
            }
            Err(_) => Err(layer_err)
                .with_context(|| format!("invalid cartridge manifest at {}", cart_path.display())),
        },
    }
}

/// Inspect either a local model checkpoint directory ([`compute_snapshot_compatibility_key`]) or a
/// 2D `Layer` / `"17@2"` `Site` cartridge manifest ([`inspect_cartridge`]).
pub fn run_fingerprint(
    model: Option<&Path>,
    cartridge: Option<&Path>,
    dtype: &str,
    model_family: Option<&str>,
    allow_cartridge_model_mismatch: bool,
) -> Result<FingerprintReceipt> {
    fingerprint_with_evidence(model, cartridge, dtype, model_family, allow_cartridge_model_mismatch, None)
}

fn fingerprint_with_evidence(
    model: Option<&Path>,
    cartridge: Option<&Path>,
    dtype: &str,
    model_family: Option<&str>,
    allow_cartridge_model_mismatch: bool,
    proof: Option<(&Path, &str)>,
) -> Result<FingerprintReceipt> {
    if proof.is_some() {
        anyhow::ensure!(model.is_some_and(Path::is_dir) && cartridge.is_some_and(Path::is_file) && !allow_cartridge_model_mismatch,
            "dynamic placement evidence requires an installed local checkpoint and explicit candidate");
    }
    let compute_dtype = parse_fingerprint_dtype(dtype)?;
    let model_looks_like_cartridge = model.is_some_and(|p| {
        p.is_file()
            || p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            || p.to_str().is_some_and(CartridgeRequestSpec::is_unpatched_sentinel)
    });

    if let Some(cart_path) = cartridge.or_else(|| model.filter(|_| model_looks_like_cartridge)) {
        let explicit_model = if cartridge.is_some() { model } else { None };
        let selection = CartridgeRequestSpec::from_optional_cli_path(Some(cart_path));
        let manifest = match &selection {
            CartridgeRequestSpec::ExplicitFile(path) => Some(path.as_path()),
            CartridgeRequestSpec::AutoDefaultForModel | CartridgeRequestSpec::UnpatchedBase => None,
        };
        let inspected = match (explicit_model, model_family) {
            (Some(m), fam) => {
                let launch_opts = WorkerLaunchOptions {
                    model_family: fam.map(str::to_string),
                    allow_cartridge_model_mismatch,
                    trace_jsonl: None,
                };
                portia_compiler::model_identity::inspect_cartridge_for_dtype(&m.to_string_lossy(), manifest, &launch_opts, compute_dtype)?
            }
            (None, Some(fam)) => {
                let launch_opts = WorkerLaunchOptions {
                    model_family: Some(fam.to_string()),
                    allow_cartridge_model_mismatch,
                    trace_jsonl: None,
                };
                inspect_cartridge(fam, manifest, &launch_opts)?
            }
            (None, None) => inspect_manifest_directly(manifest, allow_cartridge_model_mismatch)?,
        };
        let placement_custody = if let Some((proof_path, sha)) = proof {
            use portia_compiler::export_safetensors::receipt::verify_dynamic_placement;
            let local = explicit_model.context("dynamic placement requires a local checkpoint")?;
            Some(match &inspected {
                InspectedCartridge::Layer { provenance, manifest } => verify_dynamic_placement(proof_path, sha, manifest, local, provenance)?,
                InspectedCartridge::Site { provenance, manifest } => verify_dynamic_placement(proof_path, sha, manifest, local, provenance)?,
                InspectedCartridge::UnpatchedBase { .. } => bail!("placement proof requires an installed candidate"),
            })
        } else { None };
        let installed_release = explicit_model
            .filter(|model| model.is_dir())
            .and(inspected.bank_release());
        let bank_release_sha256 = installed_release.map(|release| release.replay_sha256.clone());
        let recurrent_shutter_sha256 = installed_release
            .map(|release| release.recurrent_shutter_sha256())
            .transpose()?
            .flatten();
        let summary = match inspected {
            InspectedCartridge::UnpatchedBase { provenance } => CartridgeFingerprintSummary {
                manifest_kind: CartridgeManifestTopologyKind::UnpatchedBase,
                placement_custody,
                bank_release_sha256: None,
                recurrent_shutter_sha256: None,
                checkpoint_compatibility: provenance.compatibility_key.as_deref().cloned(),
                provenance,
                base_intermediate_size: 0,
                widened_slots: 0,
                banks: Vec::new(),
                coordinates: Vec::new(),
                permanent_static_coordinates: Vec::new(),
                vocab_patches_count: 0,
            },
            InspectedCartridge::Layer {
                provenance,
                manifest,
            } => {
                let banks: BTreeSet<WireBankKey> = manifest.banks.keys().copied().collect();
                let mut coords: BTreeSet<LayerIndex> = BTreeSet::new();
                for layer_map in manifest.banks.values() {
                    coords.extend(layer_map.keys().copied());
                }
                let static_coords: BTreeSet<LayerIndex> =
                    manifest.permanent_static.keys().copied().collect();
                CartridgeFingerprintSummary {
                    manifest_kind: CartridgeManifestTopologyKind::Layer,
                    placement_custody,
                    recurrent_shutter_sha256,
                    bank_release_sha256,
                    provenance,
                    base_intermediate_size: manifest.base_intermediate_size,
                    widened_slots: manifest.widened_slots,
                    banks: banks.into_iter().map(|b| b.to_string()).collect(),
                    coordinates: coords.into_iter().map(|l| l.to_string()).collect(),
                    permanent_static_coordinates: static_coords
                        .into_iter()
                        .map(|l| l.to_string())
                        .collect(),
                    vocab_patches_count: manifest.vocab_patches.len(),
                    checkpoint_compatibility: manifest.checkpoint_compatibility,
                }
            }
            InspectedCartridge::Site {
                provenance,
                manifest,
            } => {
                let banks: BTreeSet<WireBankKey> = manifest.banks.keys().copied().collect();
                let mut coords: BTreeSet<LoopSiteCoord> = BTreeSet::new();
                for site_map in manifest.banks.values() {
                    coords.extend(site_map.keys().copied());
                }
                let static_coords: BTreeSet<LoopSiteCoord> =
                    manifest.permanent_static.keys().copied().collect();
                CartridgeFingerprintSummary {
                    manifest_kind: CartridgeManifestTopologyKind::Site,
                    placement_custody,
                    recurrent_shutter_sha256,
                    bank_release_sha256,
                    provenance,
                    base_intermediate_size: manifest.base_intermediate_size,
                    widened_slots: manifest.widened_slots,
                    banks: banks.into_iter().map(|b| b.to_string()).collect(),
                    coordinates: coords.into_iter().map(|s| s.to_string()).collect(),
                    permanent_static_coordinates: static_coords
                        .into_iter()
                        .map(|s| s.to_string())
                        .collect(),
                    vocab_patches_count: manifest.vocab_patches.len(),
                    checkpoint_compatibility: manifest.checkpoint_compatibility,
                }
            }
        };
        return Ok(FingerprintReceipt::Cartridge(Box::new(summary)));
    }

    let Some(model_dir) = model else {
        bail!("`fingerprint` requires `--model <DIR>` or `--cartridge <MANIFEST.json>`");
    };
    let key = compute_snapshot_compatibility_key(model_dir, model_family, compute_dtype, None)?;
    Ok(FingerprintReceipt::Snapshot(key))
}

/// Keep the ordinary fingerprint verifier and its independently measured shard hashes
/// resident on a private parent-child stream. The request can supply paths, never digests
/// for installed weights.
pub fn fingerprint_worker(model: &Path, dtype: &str) -> Result<()> {
    use portia_compiler::wire::deployment::{verify_resident_shard_stamps, with_resident_shard_cache};
    use std::io::{self, BufRead, Write};

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        cartridge: PathBuf,
        proof: Option<(PathBuf, String)>,
    }

    anyhow::ensure!(model.is_dir(), "fingerprint worker requires an installed checkpoint");
    parse_fingerprint_dtype(dtype)?;
    let mut output = io::stdout().lock();
    with_resident_shard_cache(|| {
        for line in io::stdin().lock().lines() {
            let line = line?;
            let reply = (|| -> Result<FingerprintReceipt> {
                let req: Request = serde_json::from_str(&line)?;
                verify_resident_shard_stamps()?;
                let receipt = fingerprint_with_evidence(
                    Some(model), Some(&req.cartridge), dtype, None, false,
                    req.proof.as_ref().map(|(path, sha)| (path.as_path(), sha.as_str())),
                );
                verify_resident_shard_stamps()?;
                receipt
            })().map_err(|err| format!("{err:#}"));
            serde_json::to_writer(&mut output, &reply)?;
            writeln!(output)?;
            output.flush()?;
        }
        Ok(())
    })
}

pub fn fingerprint_subcommand(
    model: Option<&Path>,
    cartridge: Option<&Path>,
    dtype: &str,
    model_family: Option<&str>,
    allow_cartridge_model_mismatch: bool,
    topology: bool,
    proof: Option<(&Path, &str)>,
) -> Result<()> {
    let receipt = fingerprint_with_evidence(
        model,
        cartridge,
        dtype,
        model_family,
        allow_cartridge_model_mismatch,
        proof,
    )?;
    if topology {
        let FingerprintReceipt::Snapshot(key) = receipt else {
            bail!("topology requires a local checkpoint");
        };
        let path = model.context("topology requires a local checkpoint")?;
        let cfg = portia_compiler::QwenCheckpointConfig::from_checkpoint_dir(path)?;
        let witness = portia_compiler::ir::PlanTopologyWitness::from_checkpoint_config(key, &cfg);
        println!("{}", serde_json::to_string(&witness)?);
    } else {
        println!("{}", serde_json::to_string(&receipt)?);
    }
    Ok(())
}

pub fn rpc_subcommand(
    stdio: bool,
    unix_socket: Option<PathBuf>,
    default_model: String,
    resolved_default_model: Option<portia_core::ModelSourceSpec>,
    default_cartridge: Option<PathBuf>,
    worker: super::WorkerOverrideFlags,
) -> Result<()> {
    if stdio && unix_socket.is_some() {
        bail!("--stdio and --unix-socket are mutually exclusive");
    }
    let cwd =
        std::env::current_dir().context("failed resolving current working directory for rpc")?;
    let model = match resolved_default_model {
        Some(model) => model,
        None => super::session_init::client_model_source(&default_model, &cwd)?,
    };
    let args = worker
        .into_daemon_spawn_config(Some(model), default_cartridge.as_deref(), &cwd)?
        .try_into()?;
    if let Some(sock_path) = unix_socket {
        serve_unix_socket(&sock_path, args)
    } else {
        run_rpc_stdio_server(args)
    }
}
