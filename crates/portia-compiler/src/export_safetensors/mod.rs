//! Bounded-memory (`< 12 MiB` RSS, zero Python/PyTorch) streaming `.safetensors` checkpoint
//! exporter powered by [`safetensors_surgeon`].
//!
//! Seamlessly exports both:
//! - **2D feed-forward `Qwen3.5` checkpoints** via [`MlpWidenPlan`] (`M -> M + K` SwiGLU slots), and
//! - **3D `Inkling-2-Mini` (`Inkling2Loop`) MoE checkpoints** via [`safetensors_surgeon::InklingMoEWidenPlan`]
//!   (`128 -> 128 + K` `MXFP8 1x32` / `NVFP4` / `BF16` routed experts, `/ g_i` `ShortConv` cursor
//!   precompensation, Modula-verified `15`-token `vocab_patches`, and optional zero-resize `tokenizer.json` patching).

mod hf_config;

use crate::inkling::recipe::build_inkling_export_plan_filtered_internal;
use crate::inkling::{
    build_inkling_export_plan_from_skeleton, canonical_exo_isa_tokenizer_rewrite_specs,
    empirical_outlier_coords_for_dim, extract_inkling_skeleton, HydratedInklingSkeleton,
    ShortConvWeights, SCONV_KERNEL_SIZE,
};
use crate::model_identity::{
    inspect_cartridge, is_inkling2_model_type, InspectedCartridge, WorkerLaunchOptions,
};
use crate::numerics::StateMatrix;
use crate::wire::{WireSiteCartridgeManifestJson, WireSlotEntryJson};
use anyhow::{bail, Context, Result};
use hf_config::{
    inspect_hf_config, stamp_entry_into_layer_buffers, validate_checkpoint_identity,
    write_exported_model_provenance, HfMlpConfigSummary, LayerAppendBuffers,
};
use safetensors_surgeon::inkling::patch_inkling_tokenizer_dir;
use safetensors_surgeon::{
    apply_checkpoint_patch, read_checkpoint_tensor_f64, LayerMlpAppendSpec, MlpWidenPlan,
    OutputStrategy, PatchReceipt,
};
use std::collections::BTreeMap;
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

/// Options controlling `export-safetensors` provenance, dynamic-bank selection, and `Inkling` 3D export.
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
    prov: &crate::model_identity::RuntimeProvenance,
) -> Result<PatchReceipt> {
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

    let receipt = apply_checkpoint_patch(checkpoint_dir, out_dir, &patch_plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed on Inkling checkpoint")?;

    if options.patch_exo_tokenizer {
        let specs = canonical_exo_isa_tokenizer_rewrite_specs()
            .context("building canonical Exo ISA tokenizer rewrite specs failed")?;
        patch_inkling_tokenizer_dir(out_dir, out_dir, &specs)
            .context("patch_inkling_tokenizer_dir on exported Inkling checkpoint failed")?;
    }

    write_exported_model_provenance(out_dir, prov, added_experts, include_banks)?;
    Ok(receipt)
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

    if cart.base_intermediate_size != hf.intermediate_size {
        bail!(
            "cartridge base_intermediate_size ({}) != checkpoint intermediate_size ({})",
            cart.base_intermediate_size,
            hf.intermediate_size
        );
    }
    validate_checkpoint_identity(&cart, &hf)?;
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
    let added_slots = cart.widened_slots;
    if added_slots == 0 {
        bail!("cartridge widened_slots must be > 0 for safetensors export");
    }

    let mut by_layer: BTreeMap<usize, Vec<&WireSlotEntryJson>> = BTreeMap::new();
    for (lk, entries) in &cart.permanent_static {
        by_layer.entry(lk.get()).or_default().extend(entries.iter());
    }
    if !options.static_only {
        for raw_bank in include_banks {
            let bank = portia_core::CartridgeBank::from_wire_key(raw_bank)
                .map(portia_core::WireBankKey)
                .ok_or_else(|| anyhow::anyhow!("invalid --include-bank wire key {raw_bank:?}"))?;
            let bank_map = cart.banks.get(&bank).ok_or_else(|| {
                anyhow::anyhow!("requested --include-bank {bank:?} not found in cartridge")
            })?;
            for (lk, entries) in bank_map {
                by_layer.entry(lk.get()).or_default().extend(entries.iter());
            }
        }
    }
    if by_layer.is_empty() {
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

    let plan = MlpWidenPlan {
        layer_prefix: hf.layer_prefix,
        num_layers: hf.num_layers,
        hidden_size: hf.hidden_size,
        base_intermediate_size: hf.intermediate_size,
        added_slots,
        target_layers,
        layer_scope: safetensors_surgeon::MlpWideningScope::UniformAllLayers,
        output_strategy: if copy_unmodified_shards {
            OutputStrategy::CopyUnmodifiedShards
        } else {
            OutputStrategy::HardlinkUnmodifiedShards
        },
    }
    .into_patch_plan()
    .context("safetensors-surgeon MlpWidenPlan validation failed")?;

    let receipt = apply_checkpoint_patch(checkpoint_dir, out_dir, &plan)
        .context("safetensors-surgeon apply_checkpoint_patch failed")?;

    write_exported_model_provenance(out_dir, &prov, added_slots, include_banks)?;
    Ok(receipt)
}
