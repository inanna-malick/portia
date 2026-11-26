//! Bounded-memory (`< 12 MiB` RSS, zero Python/PyTorch) streaming `.safetensors` checkpoint
//! exporter powered by [`safetensors_surgeon`].
//!
//! Seamlessly exports both:
//! - **2D feed-forward `Qwen3` & `Qwen3.5` checkpoints** via [`MlpWidenPlan`] (`ActiveWiden` /
//!   `ZeroWidenIdentity`), [`NativeMlpSlotReplacePlan`] (`NativeSlotReplace`),
//!   [`TensorEdit::AddProjectedDense2D`], and `tie_word_embeddings`-verified `vocab_patches`
//!   (with `151659..=151664` FIM-row preservation on `Qwen3`), and
//! - **3D `Inkling-2-Mini` (`Inkling2Loop`) MoE checkpoints** via [`safetensors_surgeon::InklingMoEWidenPlan`]
//!   (`128 -> 128 + K` `MXFP8 1x32` / `NVFP4` / `BF16` routed experts, `/ g_i` `ShortConv` cursor
//!   precompensation, Modula-verified `15`-token `vocab_patches`, and optional zero-resize `tokenizer.json` patching).
//!
//! Every export stages shards, tokenizer rewrites, provenance, and receipts inside a sibling staging
//! directory before open-FD SHA-256 + header reload verification and no-clobber atomic publication (`R2-16`).

mod hf_config;
pub mod receipt;

pub use receipt::{
    EmittedTensorTargetReceipt, ExportSafetensorsReceipt, ProjectedDenseEditSpec,
    QwenExportPlacement, PORTIA_EXPORT_RECEIPT_SCHEMA_V1,
};

use crate::inkling::recipe::build_inkling_export_plan_filtered_internal;
use crate::inkling::{
    build_inkling_export_plan_from_skeleton, canonical_exo_isa_tokenizer_rewrite_specs,
    empirical_outlier_coords_for_dim, extract_inkling_skeleton, HydratedInklingSkeleton,
    ShortConvWeights, SCONV_KERNEL_SIZE,
};
use crate::model_identity::{
    compute_snapshot_compatibility_key, inspect_cartridge, is_inkling2_model_type,
    InspectedCartridge, RuntimeProvenance, WorkerLaunchOptions,
};
use crate::numerics::checkpoint::io::resolve_checkpoint_layout;
use crate::numerics::checkpoint::qwen_config::Qwen35CheckpointConfig;
use crate::numerics::checkpoint::tool_tokens::compute_qwen3_fim_rows_sha256;
use crate::numerics::StateMatrix;
use crate::wire::{WireSiteCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, Context, Result};
use hf_config::{
    inspect_hf_config, stamp_entry_into_layer_buffers, validate_checkpoint_identity,
    write_exported_model_provenance, HfMlpConfigSummary, LayerAppendBuffers,
};
use portia_core::bpe::QWEN3_FIM_PROTECTED_IDS;
use portia_core::{ComputeDtype, OutputHeadBinding};
use safetensors_surgeon::inkling::patch_inkling_tokenizer_dir;
use safetensors_surgeon::{
    load_checkpoint_headers, read_checkpoint_tensor_f64, stage_checkpoint_patch_no_clobber,
    CheckpointPatchPlan, LayerMlpAppendSpec, LayerNativeMlpReplaceSpec, MlpWidenPlan,
    NativeMlpSlotReplacePlan, OutputStrategy, PatchReceipt, TensorEdit,
};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct ScopedTempFile(PathBuf);

impl ScopedTempFile {
    fn new(stem: &str) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "portia_{stem}_{}_{nanos}_{seq}.safetensors",
            std::process::id()
        ));
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScopedTempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Options controlling `export-safetensors` provenance, placement mode, dense subspace projection,
/// dynamic-bank selection, and `Inkling` 3D export.
#[derive(Debug, Clone, Default)]
pub struct ExportSafetensorsOptions {
    /// Allow exporting only `permanent_static` (or `vocab_patches`) even when the cartridge declares dynamic `banks`.
    pub static_only: bool,
    /// Rewrite the `14` `Exo` ISA special tokens in `<out_dir>/tokenizer.json` & `tokenizer_config.json` (`0` resize).
    pub patch_exo_tokenizer: bool,
    /// Optional `inkling_skeleton.safetensors` path supplying `ShortConv` & `BlockAttnRes` reader queries on `Inkling2Loop` exports.
    pub skeleton_safetensors: Option<PathBuf>,
    /// Optional alignment multiple (`e.g. 8`) for appended `Inkling2Loop` routed experts.
    pub pad_experts_to_multiple: Option<usize>,
    /// Worker/model provenance override options (`allow_cartridge_model_mismatch` or `model_family`).
    pub launch_options: WorkerLaunchOptions,
    /// Optional explicit Qwen placement regime (`ActiveWiden`, `ZeroWidenIdentity`, or `NativeSlotReplace`).
    pub placement: Option<QwenExportPlacement>,
    /// Optional right-orthogonal subspace-projected 2D dense edits (`Delta = Delta_raw - (Delta_raw Q) Q^T`).
    pub projected_dense_edits: Vec<ProjectedDenseEditSpec>,
    /// Optional native-width (`tensor_byte_delta == 0`) SwiGLU slot replacements for `QwenExportPlacement::NativeSlotReplace`.
    pub native_slot_edits: Vec<LayerNativeMlpReplaceSpec>,
}

fn describe_tensor_edit(edit: &TensorEdit) -> &'static str {
    match edit {
        TensorEdit::AddDense2D { .. } => "add_dense_2d",
        TensorEdit::AddProjectedDense2D { .. } => "add_projected_dense_2d",
        TensorEdit::ReplaceRows2D { .. } => "replace_rows_2d",
        TensorEdit::ReplaceCols2D { .. } => "replace_cols_2d",
        TensorEdit::ReplaceMatrix2D { .. } => "replace_matrix_2d",
        TensorEdit::ReplaceVec1D { .. } => "replace_vec_1d",
        TensorEdit::ReplaceExperts3D { .. } => "replace_experts_3d",
        TensorEdit::AppendRows2D { .. } => "append_rows_2d",
        TensorEdit::AppendCols2D { .. } => "append_cols_2d",
        TensorEdit::AppendVec1D { .. } => "append_vec_1d",
        TensorEdit::AppendExperts3D { .. } => "append_experts_3d",
    }
}

fn collect_physical_targets(plan: &CheckpointPatchPlan) -> Vec<EmittedTensorTargetReceipt> {
    plan.edits()
        .iter()
        .map(|(name, edit)| EmittedTensorTargetReceipt {
            tensor_name: name.clone(),
            edit_kind: describe_tensor_edit(edit).to_string(),
        })
        .collect()
}

fn write_export_receipt_in_stage(
    stage_dir: &Path,
    receipt: &ExportSafetensorsReceipt,
) -> Result<()> {
    use std::io::Write;
    let path = stage_dir.join("portia_export_receipt.json");
    let payload = serde_json::to_vec_pretty(receipt)?;
    let mut file = std::fs::File::create(&path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    file.write_all(&payload)
        .with_context(|| format!("failed to write {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("failed to fsync {}", path.display()))?;
    Ok(())
}

/// Export a pure `M -> M + widened_slots` zero-padded identity checkpoint (`zero-widen` control)
/// without requiring a cartridge manifest, verified and published atomically under `R2-16`.
pub fn export_zero_widen_checkpoint(
    checkpoint_dir: &Path,
    out_dir: &Path,
    widened_slots: NonZeroUsize,
    copy_unmodified_shards: bool,
) -> Result<ExportSafetensorsReceipt> {
    export_zero_widen_checkpoint_with_family(
        checkpoint_dir,
        out_dir,
        widened_slots,
        copy_unmodified_shards,
        None,
    )
}

/// Export a pure `M -> M + widened_slots` zero-padded identity checkpoint (`zero-widen` control)
/// with an optional explicit canonical `model_family` override for uncached local snapshots.
pub fn export_zero_widen_checkpoint_with_family(
    checkpoint_dir: &Path,
    out_dir: &Path,
    widened_slots: NonZeroUsize,
    copy_unmodified_shards: bool,
    explicit_family: Option<&str>,
) -> Result<ExportSafetensorsReceipt> {
    let hf = inspect_hf_config(checkpoint_dir)?;
    if hf.model_type.as_deref().is_some_and(is_inkling2_model_type) {
        bail!("export_zero_widen_checkpoint applies to 2D Qwen feed-forward checkpoints, not 3D MoE");
    }
    let strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };
    let plan = MlpWidenPlan::zero_widen_identity(
        hf.layer_prefix,
        hf.num_layers,
        hf.hidden_size,
        hf.intermediate_size,
        widened_slots,
        strategy,
    )
    .into_patch_plan()
    .context("MlpWidenPlan::zero_widen_identity validation failed")?;

    let source_compatibility = compute_snapshot_compatibility_key(
        checkpoint_dir,
        explicit_family,
        ComputeDtype::Bfloat16,
        None,
    )
    .ok();
    let prov = RuntimeProvenance {
        requested_model: checkpoint_dir.display().to_string(),
        resolved_model_family: source_compatibility
            .as_ref()
            .map(|k| k.canonical_model_family().to_string()),
        ..Default::default()
    };
    let physical_targets = collect_physical_targets(&plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed")?;
    write_exported_model_provenance(staged.stage_dir(), &prov, widened_slots.get(), &[])?;
    let mut export_receipt = ExportSafetensorsReceipt {
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: "zero_widen_identity".to_string(),
        emitted_banks: Vec::new(),
        source_compatibility,
        patch_receipt: staged.patch_receipt().clone(),
        physical_targets,
        qwen3_fim_rows_sha256_before: None,
        qwen3_fim_rows_sha256_after: None,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber checkpoint publication failed")?;
    Ok(export_receipt)
}

/// Stream-patch `checkpoint_dir` into `out_dir` with `< 12 MiB` bounded working memory.
pub fn export_cartridge_to_safetensors_dir(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_options(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        &ExportSafetensorsOptions::default(),
    )
}

/// Stream-patch `checkpoint_dir` into `out_dir` with explicit [`ExportSafetensorsOptions`].
pub fn export_cartridge_to_safetensors_dir_with_options(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<PatchReceipt> {
    export_cartridge_to_safetensors_dir_with_receipt(
        checkpoint_dir,
        cartridge_json,
        out_dir,
        include_banks,
        copy_unmodified_shards,
        options,
    )
    .map(|r| r.patch_receipt)
}

fn load_partial_checkpoint_sconv_and_queries(
    checkpoint_dir: &Path,
    hidden_size: usize,
) -> Result<(BTreeMap<usize, ShortConvWeights>, BTreeMap<usize, StateMatrix>)> {
    let mut sconv_by_layer = BTreeMap::new();
    for l in 0..64usize {
        let cand_keys = [
            format!("model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            format!("model.language_model.layers.{l}.post_mlp_convolution.conv1d.weight"),
            format!("model.llm.layers.{l}.mlp_sconv.weight"),
        ];
        if let Ok((_, vals)) = read_checkpoint_tensor_f64(checkpoint_dir, &cand_keys) {
            if vals.len() == hidden_size * SCONV_KERNEL_SIZE {
                let kmat = StateMatrix::try_new(
                    "export::post_mlp_sconv",
                    hidden_size,
                    SCONV_KERNEL_SIZE,
                    vals,
                )?;
                sconv_by_layer.insert(l, ShortConvWeights::from_kernel_d_by_4(&kmat)?);
            }
        }
    }

    let mut prot_by_layer = BTreeMap::new();
    let fin_q_cands = [
        "model.final_input.query",
        "model.language_model.final_input.query",
        "model.llm.attn_res.output_query",
    ];
    if let Ok((_, q_vals)) = read_checkpoint_tensor_f64(checkpoint_dir, &fin_q_cands) {
        if q_vals.len() == hidden_size {
            let q_mat = StateMatrix::try_new("export::final_q", 1, hidden_size, q_vals)?;
            for &l in sconv_by_layer.keys() {
                prot_by_layer.insert(l, q_mat.clone());
            }
        }
    }
    Ok((sconv_by_layer, prot_by_layer))
}

#[allow(clippy::too_many_arguments)]
fn export_inkling_3d_cartridge(
    checkpoint_dir: &Path,
    cart: &WireSiteCartridgeManifestJson,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
    hf: &HfMlpConfigSummary,
    prov: &RuntimeProvenance,
) -> Result<ExportSafetensorsReceipt> {
    if let Some(ref p) = options.placement {
        bail!(
            "QwenExportPlacement ({}) applies to 2D Qwen checkpoints, not 3D Inkling MoE",
            p.as_str()
        );
    }
    if !options.projected_dense_edits.is_empty() {
        bail!("projected_dense_edits are not supported on 3D Inkling MoE exports");
    }
    if !options.native_slot_edits.is_empty() {
        bail!("native_slot_edits apply to 2D Qwen checkpoints, not 3D Inkling MoE");
    }
    if options.static_only && !include_banks.is_empty() {
        bail!(
            "cannot specify --include-bank {:?} when static_only=true",
            include_banks
        );
    }

    let is_vocab_only = cart.widened_slots == 0
        && cart.banks.is_empty()
        && cart.permanent_static.is_empty()
        && !cart.vocab_patches.is_empty();
    if !is_vocab_only && cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint moe_intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }
    validate_checkpoint_identity(cart, hf)?;

    let mut seen_inkling_vocab = std::collections::BTreeSet::new();
    for vp in &cart.vocab_patches {
        if !seen_inkling_vocab.insert(vp.token_id) {
            bail!(
                "duplicate vocab_patches token_id={} (entry {:?}) in cartridge manifest",
                vp.token_id,
                vp.label
            );
        }
    }

    if !cart.banks.is_empty() && include_banks.is_empty() && !options.static_only {
        let available: Vec<String> = cart
            .banks
            .keys()
            .map(|k| k.0.wire_key().to_string())
            .collect();
        bail!(
            "cartridge declares dynamic banks {available:?}; pass explicit --include-bank or set static_only=true"
        );
    }

    let mut emitted_banks = Vec::new();
    if cart.permanent_static.values().any(|v| !v.is_empty()) {
        emitted_banks.push("permanent_static".to_string());
    }
    if !options.static_only {
        for raw_bank in include_banks {
            let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
                .map(portia_core::WireBankKey)
                .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
            let bank_map = cart.banks.get(&bank).ok_or_else(|| {
                anyhow::anyhow!("requested --include-bank {raw_bank:?} not found in cartridge")
            })?;
            if bank_map.values().all(Vec::is_empty) {
                bail!("requested --include-bank {raw_bank:?} contains zero slot entries");
            }
            let canonical = bank.0.wire_key().to_string();
            if !emitted_banks.contains(&canonical) {
                emitted_banks.push(canonical);
            }
        }
    }
    if !cart.vocab_patches.is_empty() {
        emitted_banks.push("vocab_patches".to_string());
    }

    let include_filter = (!include_banks.is_empty()).then_some(include_banks);
    let any_post_conv = cart
        .permanent_static
        .values()
        .flatten()
        .chain(
            cart.banks
                .iter()
                .filter(|(bk, _)| {
                    !options.static_only
                        && include_filter
                            .is_none_or(|ibs| ibs.iter().any(|b| b == bk.0.wire_key()))
                })
                .flat_map(|(_, sm)| sm.values().flatten()),
        )
        .any(|e| e.post_conv_calibrated);

    let export_plan = if let Some(ref skel_path) = options.skeleton_safetensors {
        let skel = HydratedInklingSkeleton::from_safetensors_path(skel_path)
            .with_context(|| format!("failed hydrating skeleton {}", skel_path.display()))?;
        build_inkling_export_plan_from_skeleton(
            cart,
            &skel,
            include_filter,
            options.static_only,
            options.pad_experts_to_multiple,
        )
        .context("build_inkling_export_plan_from_skeleton failed")?
    } else if any_post_conv {
        let tmp_skel = ScopedTempFile::new("auto_skeleton");
        let full_skel_opt = extract_inkling_skeleton(checkpoint_dir, tmp_skel.path())
            .ok()
            .and_then(|_| HydratedInklingSkeleton::from_safetensors_path(tmp_skel.path()).ok());
        if let Some(skel) = full_skel_opt {
            build_inkling_export_plan_from_skeleton(
                cart,
                &skel,
                include_filter,
                options.static_only,
                options.pad_experts_to_multiple,
            )
            .context("build_inkling_export_plan_from_skeleton failed")?
        } else {
            let (sconv_map, prot_map) =
                load_partial_checkpoint_sconv_and_queries(checkpoint_dir, hf.hidden_size)?;
            build_inkling_export_plan_filtered_internal(
                cart,
                (!sconv_map.is_empty()).then_some(&sconv_map),
                (!prot_map.is_empty()).then_some(&prot_map),
                empirical_outlier_coords_for_dim(hf.hidden_size),
                options.pad_experts_to_multiple,
                include_filter,
                options.static_only,
                Some(hf.hidden_size),
            )
            .context("build_inkling_export_plan_with_shortconv failed")?
        }
    } else {
        build_inkling_export_plan_filtered_internal(
            cart,
            None,
            None,
            empirical_outlier_coords_for_dim(hf.hidden_size),
            options.pad_experts_to_multiple,
            include_filter,
            options.static_only,
            Some(hf.hidden_size),
        )
        .context("build_inkling_export_plan failed")?
    };

    let widen_plan = export_plan
        .to_surgeon_widen_plan(copy_unmodified_shards)
        .context("lowering InklingCheckpointExportPlan to InklingMoEWidenPlan failed")?;
    let added_experts = widen_plan.added_experts;
    let patch_plan = widen_plan
        .into_patch_plan(checkpoint_dir)
        .context("safetensors-surgeon InklingMoEWidenPlan::into_patch_plan failed")?;

    let physical_targets = collect_physical_targets(&patch_plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed on Inkling checkpoint")?;

    if options.patch_exo_tokenizer {
        let specs = canonical_exo_isa_tokenizer_rewrite_specs()
            .context("building canonical Exo ISA tokenizer rewrite specs failed")?;
        patch_inkling_tokenizer_dir(staged.stage_dir(), staged.stage_dir(), &specs)
            .context("patch_inkling_tokenizer_dir on staged Inkling checkpoint failed")?;
    }

    write_exported_model_provenance(staged.stage_dir(), prov, added_experts, &emitted_banks)?;
    let mut export_receipt = ExportSafetensorsReceipt {
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: "inkling_moe_3d".to_string(),
        emitted_banks,
        source_compatibility: prov.compatibility_key.as_deref().cloned(),
        patch_receipt: staged.patch_receipt().clone(),
        physical_targets,
        qwen3_fim_rows_sha256_before: None,
        qwen3_fim_rows_sha256_after: None,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed on Inkling checkpoint")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber publication failed on Inkling checkpoint")?;
    Ok(export_receipt)
}

/// Stream-patch `checkpoint_dir` into `out_dir` under `R2-16` staged no-clobber publication,
/// returning the full [`ExportSafetensorsReceipt`] persisted at `<out_dir>/portia_export_receipt.json`.
pub fn export_cartridge_to_safetensors_dir_with_receipt(
    checkpoint_dir: &Path,
    cartridge_json: &Path,
    out_dir: &Path,
    include_banks: &[String],
    copy_unmodified_shards: bool,
    options: &ExportSafetensorsOptions,
) -> Result<ExportSafetensorsReceipt> {
    let inspected = inspect_cartridge(
        &checkpoint_dir.to_string_lossy(),
        cartridge_json,
        &options.launch_options,
    )
    .context("checkpoint <-> cartridge provenance verification failed before safetensors export")?;
    let hf = inspect_hf_config(checkpoint_dir)?;

    if hf.model_type.as_deref().is_some_and(is_inkling2_model_type) {
        let (prov, site_cart) = match inspected {
            InspectedCartridge::UnpatchedBase { .. } => {
                bail!("cannot export unpatched base sentinel `none` to safetensors")
            }
            InspectedCartridge::Site {
                provenance,
                manifest,
            } => (provenance, *manifest),
            InspectedCartridge::Layer {
                provenance,
                manifest,
            } => (provenance, WireSiteCartridgeManifestJson::from(&*manifest)),
        };
        return export_inkling_3d_cartridge(
            checkpoint_dir,
            &site_cart,
            out_dir,
            include_banks,
            copy_unmodified_shards,
            options,
            &hf,
            &prov,
        );
    }

    let (prov, cart) = match inspected {
        InspectedCartridge::UnpatchedBase { .. } => {
            bail!("cannot export unpatched base sentinel `none` to safetensors")
        }
        InspectedCartridge::Site { .. } => {
            bail!(
                "recurrent loop-visit WireSiteCartridgeManifestJson in {} cannot export onto a 2D feed-forward checkpoint",
                cartridge_json.display()
            )
        }
        InspectedCartridge::Layer {
            provenance,
            manifest,
        } => (provenance, *manifest),
    };

    validate_checkpoint_identity(&cart, &hf)?;
    if cart.base_intermediate_size != 0 && cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }

    if options.static_only && !include_banks.is_empty() {
        bail!(
            "cannot specify --include-bank {:?} when static_only=true",
            include_banks
        );
    }

    let mut validated_banks = Vec::with_capacity(include_banks.len());
    for raw_bank in include_banks {
        let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
            .map(portia_core::WireBankKey)
            .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
        let bank_map = cart.banks.get(&bank).ok_or_else(|| {
            anyhow::anyhow!("requested --include-bank {raw_bank:?} not found in cartridge")
        })?;
        if bank_map.values().all(Vec::is_empty) {
            bail!("requested --include-bank {raw_bank:?} contains zero slot entries (R2-16)");
        }
        validated_banks.push((bank, bank_map));
    }

    let placement = options.placement.clone().unwrap_or(
        if !options.native_slot_edits.is_empty() {
            QwenExportPlacement::NativeSlotReplace
        } else {
            QwenExportPlacement::ActiveWiden {
                widened_slots: cart.widened_slots,
            }
        },
    );
    if !options.native_slot_edits.is_empty()
        && !matches!(placement, QwenExportPlacement::NativeSlotReplace)
    {
        bail!(
            "native_slot_edits requires QwenExportPlacement::NativeSlotReplace, got {}",
            placement.as_str()
        );
    }

    let strategy = if copy_unmodified_shards {
        OutputStrategy::CopyUnmodifiedShards
    } else {
        OutputStrategy::HardlinkUnmodifiedShards
    };

    let mut emitted_banks: Vec<String> = Vec::new();
    let mut by_layer: BTreeMap<usize, Vec<&WireSlotEntryJson>> = BTreeMap::new();
    if matches!(placement, QwenExportPlacement::ActiveWiden { .. }) {
        if !cart.banks.is_empty() && include_banks.is_empty() && !options.static_only {
            let available: Vec<String> = cart
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            bail!(
                "cartridge declares dynamic banks {available:?}; pass explicit --include-bank or set static_only=true"
            );
        }
        for (lk, entries) in &cart.permanent_static {
            if !entries.is_empty() {
                by_layer.entry(lk.get()).or_default().extend(entries.iter());
            }
        }
        if !by_layer.is_empty() {
            emitted_banks.push("permanent_static".to_string());
        }
        if !options.static_only {
            for (bank, bank_map) in validated_banks {
                for (lk, entries) in bank_map {
                    if !entries.is_empty() {
                        by_layer.entry(lk.get()).or_default().extend(entries.iter());
                    }
                }
                let canonical = bank.0.wire_key().to_string();
                if !emitted_banks.contains(&canonical) {
                    emitted_banks.push(canonical);
                }
            }
        }
    } else {
        if !include_banks.is_empty() {
            bail!(
                "--include-bank {:?} cannot be emitted under placement `{}`",
                include_banks,
                placement.as_str()
            );
        }
        if !cart.banks.is_empty() && !options.static_only {
            let available: Vec<String> = cart
                .banks
                .keys()
                .map(|k| k.0.wire_key().to_string())
                .collect();
            bail!(
                "cartridge declares dynamic banks {available:?} which cannot be emitted under placement `{}`; set static_only=true or use ActiveWiden",
                placement.as_str()
            );
        }
        if cart.permanent_static.values().any(|v| !v.is_empty()) {
            bail!(
                "cartridge declares permanent_static widened slot entries which cannot be emitted under placement `{}`",
                placement.as_str()
            );
        }
    }

    let has_aux_edits =
        !options.projected_dense_edits.is_empty() || !cart.vocab_patches.is_empty();
    let (mut plan, exported_widened_slots) = match &placement {
        QwenExportPlacement::ZeroWidenIdentity { widened_slots } => {
            let Some(added_nz) = NonZeroUsize::new(*widened_slots) else {
                bail!("ZeroWidenIdentity widened_slots must be > 0");
            };
            let p = MlpWidenPlan::zero_widen_identity(
                hf.layer_prefix.clone(),
                hf.num_layers,
                hf.hidden_size,
                hf.intermediate_size,
                added_nz,
                strategy,
            )
            .into_patch_plan()
            .context("safetensors-surgeon MlpWidenPlan::zero_widen_identity failed")?;
            (p, *widened_slots)
        }
        QwenExportPlacement::NativeSlotReplace => {
            if options.native_slot_edits.is_empty() && !has_aux_edits {
                bail!(
                    "NativeSlotReplace requires non-empty native_slot_edits, projected_dense_edits, or vocab_patches"
                );
            }
            let p = if options.native_slot_edits.is_empty() {
                let mut empty_p = CheckpointPatchPlan::default();
                empty_p.output_strategy = strategy;
                empty_p
            } else {
                NativeMlpSlotReplacePlan {
                    layer_prefix: hf.layer_prefix.clone(),
                    num_layers: hf.num_layers,
                    hidden_size: hf.hidden_size,
                    base_intermediate_size: hf.intermediate_size,
                    target_layers: options.native_slot_edits.clone(),
                    output_strategy: strategy,
                }
                .into_patch_plan()
                .context("safetensors-surgeon NativeMlpSlotReplacePlan failed")?
            };
            (p, 0usize)
        }
        QwenExportPlacement::ActiveWiden { widened_slots } => {
            let added_slots = *widened_slots;
            if added_slots == 0 {
                if !by_layer.is_empty() || !has_aux_edits {
                    bail!("cartridge widened_slots must be > 0 for ActiveWiden safetensors export");
                }
                let mut empty_p = CheckpointPatchPlan::default();
                empty_p.output_strategy = strategy;
                (empty_p, 0usize)
            } else {
                if by_layer.is_empty() && !has_aux_edits {
                    bail!("no slot entries found in permanent_static or requested --include-bank set");
                }
                let mut target_layers = Vec::with_capacity(by_layer.len());
                for (layer_index, entries) in by_layer {
                    let len = added_slots * hf.hidden_size;
                    let mut bufs = LayerAppendBuffers {
                        occupied: vec![false; added_slots],
                        gate_rows: vec![0.0_f32; len],
                        up_rows: vec![0.0_f32; len],
                        down_cols: vec![0.0_f32; len],
                    };
                    for e in entries {
                        stamp_entry_into_layer_buffers(e, &hf, added_slots, &mut bufs)?;
                    }
                    target_layers.push(LayerMlpAppendSpec {
                        layer_index,
                        gate_rows: bufs.gate_rows,
                        up_rows: bufs.up_rows,
                        down_cols: bufs.down_cols,
                    });
                }
                let p = MlpWidenPlan {
                    layer_prefix: hf.layer_prefix.clone(),
                    num_layers: hf.num_layers,
                    hidden_size: hf.hidden_size,
                    base_intermediate_size: hf.intermediate_size,
                    added_slots,
                    target_layers,
                    layer_scope: safetensors_surgeon::MlpWideningScope::UniformAllLayers,
                    output_strategy: strategy,
                }
                .into_patch_plan()
                .context("safetensors-surgeon MlpWidenPlan validation failed")?;
                (p, added_slots)
            }
        }
    };

    for proj in &options.projected_dense_edits {
        if proj.protected_input_subspace.hidden_dim() != proj.cols {
            bail!(
                "ProjectedDenseEditSpec on {:?}: protected_input_subspace dim ({}) != cols ({})",
                proj.tensor_name,
                proj.protected_input_subspace.hidden_dim(),
                proj.cols
            );
        }
        let (q_rank, basis_rows) = proj.basis_rows_flat();
        plan.expected_shapes
            .insert(proj.tensor_name.clone(), (proj.rows, proj.cols));
        plan.insert_edit(
            proj.tensor_name.clone(),
            TensorEdit::AddProjectedDense2D {
                rows: proj.rows,
                cols: proj.cols,
                source: proj.source.clone(),
                protected_input_basis_rows: basis_rows,
                q_rank,
            },
        )
        .with_context(|| format!("scheduling projected dense edit on {:?}", proj.tensor_name))?;
    }

    let dense_targets_vocab = options.projected_dense_edits.iter().any(|p| {
        let t = p.tensor_name.as_str();
        t == "lm_head.weight"
            || t.ends_with(".lm_head.weight")
            || t.ends_with("embed_tokens.weight")
    });
    let is_qwen3_export = hf
        .model_type
        .as_deref()
        .is_some_and(crate::numerics::checkpoint::qwen_config::is_qwen3_dense_model_type);

    let mut qwen3_vocab_layout_and_fim_before = None;
    if !cart.vocab_patches.is_empty()
        || dense_targets_vocab
        || (is_qwen3_export && !options.projected_dense_edits.is_empty())
    {
        let qwen_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(checkpoint_dir)
            .context("parsing Qwen config.json for vocab/FIM verification")?;
        let layout = resolve_checkpoint_layout(checkpoint_dir, &qwen_cfg)
            .context("resolving checkpoint head binding for vocab/FIM verification")?;

        if qwen_cfg.is_qwen3_dense() {
            for vp in &cart.vocab_patches {
                if QWEN3_FIM_PROTECTED_IDS.contains(&vp.token_id) {
                    bail!(
                        "vocab_patches entry {:?} targets protected Qwen3 FIM token_id={} in 151659..=151664",
                        vp.label,
                        vp.token_id
                    );
                }
            }
            let fim_before = compute_qwen3_fim_rows_sha256(checkpoint_dir, &layout)
                .context("computing pre-export Qwen3 FIM rows SHA-256")?;
            qwen3_vocab_layout_and_fim_before = Some((layout.clone(), fim_before));
        }

        if !cart.vocab_patches.is_empty() {
            let headers = load_checkpoint_headers(checkpoint_dir)
                .context("loading checkpoint headers for vocab_patches export")?;
            let mut seen_patch_tokens = std::collections::BTreeSet::new();
            let mut embed_rows = BTreeMap::new();
            let mut untied_head_rows = BTreeMap::new();
            for vp in &cart.vocab_patches {
                if !seen_patch_tokens.insert(vp.token_id) {
                    bail!(
                        "duplicate vocab_patches token_id={} (entry {:?}) in cartridge manifest",
                        vp.token_id,
                        vp.label
                    );
                }
                let row_idx = vp.token_id as usize;
                match layout.output_head_binding {
                    OutputHeadBinding::TiedToEmbed => {
                        if let Some(ref u_row) = vp.unembed_row {
                            if u_row != &vp.embed_row {
                                bail!(
                                    "vocab_patches entry {:?} (token_id={}) specifies distinct embed_row vs unembed_row on a tie_word_embeddings=true checkpoint",
                                    vp.label,
                                    vp.token_id
                                );
                            }
                        }
                        embed_rows.insert(row_idx, vp.embed_row.clone());
                    }
                    OutputHeadBinding::Untied => {
                        embed_rows.insert(row_idx, vp.embed_row.clone());
                        let head_vec = vp
                            .unembed_row
                            .clone()
                            .unwrap_or_else(|| vp.embed_row.clone());
                        untied_head_rows.insert(row_idx, head_vec);
                    }
                }
            }

            plan.insert_edit(
                layout.embed_tensor_key.clone(),
                TensorEdit::ReplaceRows2D {
                    rows_by_index: embed_rows.clone(),
                },
            )
            .context("scheduling embed_tokens vocab_patches")?;

            match layout.output_head_binding {
                OutputHeadBinding::TiedToEmbed => {
                    for dup_key in [
                        "lm_head.weight",
                        "model.language_model.lm_head.weight",
                        "model.lm_head.weight",
                    ] {
                        if dup_key != layout.embed_tensor_key && headers.contains_key(dup_key) {
                            plan.insert_edit(
                                dup_key.to_string(),
                                TensorEdit::ReplaceRows2D {
                                    rows_by_index: embed_rows.clone(),
                                },
                            )
                            .context("mirroring tied vocab_patches onto duplicate lm_head.weight")?;
                        }
                    }
                }
                OutputHeadBinding::Untied => {
                    plan.insert_edit(
                        layout.output_head_tensor_key.clone(),
                        TensorEdit::ReplaceRows2D {
                            rows_by_index: untied_head_rows,
                        },
                    )
                    .context("scheduling untied lm_head vocab_patches")?;
                }
            }
            emitted_banks.push("vocab_patches".to_string());
        }
    }

    let physical_targets = collect_physical_targets(&plan);
    let staged = stage_checkpoint_patch_no_clobber(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon stage_checkpoint_patch_no_clobber failed")?;

    let (fim_before_opt, fim_after_opt) = if let Some((ref layout, ref fim_before)) =
        qwen3_vocab_layout_and_fim_before
    {
        let fim_after = compute_qwen3_fim_rows_sha256(staged.stage_dir(), layout)
            .context("computing post-stage Qwen3 FIM rows SHA-256")?;
        if &fim_after != fim_before {
            bail!(
                "R2-16 Qwen3 protected FIM rows (151659..=151664) mutated during export ({fim_before} -> {fim_after})"
            );
        }
        (Some(fim_before.clone()), Some(fim_after))
    } else {
        (None, None)
    };

    write_exported_model_provenance(
        staged.stage_dir(),
        &prov,
        exported_widened_slots,
        &emitted_banks,
    )?;
    let mut export_receipt = ExportSafetensorsReceipt {
        schema_version: PORTIA_EXPORT_RECEIPT_SCHEMA_V1.to_string(),
        placement_kind: placement.as_str().to_string(),
        emitted_banks,
        source_compatibility: prov.compatibility_key.as_deref().cloned(),
        patch_receipt: staged.patch_receipt().clone(),
        physical_targets,
        qwen3_fim_rows_sha256_before: fim_before_opt,
        qwen3_fim_rows_sha256_after: fim_after_opt,
    };
    write_export_receipt_in_stage(staged.stage_dir(), &export_receipt)?;
    staged
        .verify_open_fds_and_reload_headers()
        .context("R2-16 open-FD & header reload verification failed")?;
    export_receipt.patch_receipt = staged
        .publish_no_clobber()
        .context("R2-16 no-clobber publication failed")?;
    Ok(export_receipt)
}
