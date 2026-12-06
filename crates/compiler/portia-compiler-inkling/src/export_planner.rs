//! Bridge from the solver-free [`portia_arch::inkling::Inkling3dExportPlanner`] contract to this
//! crate's recipe compiler.
//!
//! `portia-compiler`'s 3D `.safetensors` exporter needs measurement-backed geometry (skeleton, or
//! per-layer `ShortConv` cursor gains and `BlockAttnRes` reader queries read straight out of the
//! checkpoint) to lower a cartridge into a `safetensors-surgeon` `InklingMoEWidenPlan`. Those reads
//! are pure `fp64` `.safetensors` surgery, so they live here, next to the recipe compiler that
//! consumes them, and the exporter reaches them through the trait only. The top-level caller
//! (`portia-cli`) constructs [`NativeInkling3dExportPlanner`] and hands it over as
//! `ExportSafetensorsOptions::inkling_planner`.

use crate::SCONV_KERNEL_SIZE;
use crate::jacobian::ShortConvWeights;
use crate::recipe::{
    ExportBankSelection, InklingExportGeometry, InklingExportOptions, build_inkling_export_plan,
};
use crate::skeleton::{HydratedInklingSkeleton, extract_inkling_skeleton};
use crate::vocab_isa::canonical_exo_isa_tokenizer_rewrite_specs;
use portia_arch::inkling::Inkling3dExportPlanner;
use portia_arch::wire::WireSiteCartridgeManifestJson;
use portia_core::WireBankKey;
use portia_numerics::StateMatrix;
use safetensors_surgeon::read_checkpoint_tensor_f64;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Native [`Inkling3dExportPlanner`]: the recipe compiler in this crate, exposed behind the
/// arch-level trait so `portia-compiler` never links `Arrow`/`Parquet`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeInkling3dExportPlanner;

impl Inkling3dExportPlanner for NativeInkling3dExportPlanner {
    fn build_widen_plan(
        &self,
        checkpoint_dir: &Path,
        cart: &WireSiteCartridgeManifestJson,
        selected_banks: &BTreeSet<WireBankKey>,
        hidden_size: usize,
        skeleton_safetensors: Option<&Path>,
        pad_experts_to_multiple: Option<usize>,
        copy_unmodified_shards: bool,
    ) -> anyhow::Result<safetensors_surgeon::InklingMoEWidenPlan> {
        // Only a post-convolution write needs measured cursor gains, so an uncalibrated cartridge
        // exports without touching the checkpoint geometry at all.
        let any_post_conv = cart
            .permanent_static
            .values()
            .flatten()
            .chain(
                selected_banks
                    .iter()
                    .flat_map(|bank| cart.banks.get(bank).into_iter().flat_map(|m| m.values()))
                    .flatten(),
            )
            .any(|entry| entry.post_conv_calibrated);

        let skeleton = if let Some(path) = skeleton_safetensors {
            Some(
                HydratedInklingSkeleton::from_safetensors_path(path)
                    .map_err(anyhow::Error::from)?,
            )
        } else if any_post_conv {
            let tmp = ScopedTempFile::new("planner_skeleton");
            extract_inkling_skeleton(checkpoint_dir, tmp.path())
                .ok()
                .and_then(|_| HydratedInklingSkeleton::from_safetensors_path(tmp.path()).ok())
        } else {
            None
        };

        let partial;
        let geometry = match &skeleton {
            Some(skel) => InklingExportGeometry::Skeleton(skel),
            None if any_post_conv => {
                partial = load_partial_checkpoint_sconv_and_queries(checkpoint_dir, hidden_size)?;
                InklingExportGeometry::Checkpoint {
                    shortconv: &partial.0,
                    reader_queries: &partial.1,
                }
            }
            None => InklingExportGeometry::Precalibrated,
        };
        let export_plan = build_inkling_export_plan(
            cart,
            InklingExportOptions {
                geometry,
                banks: ExportBankSelection::Selected(selected_banks),
                pad_to_multiple: pad_experts_to_multiple,
            },
        )
        .map_err(anyhow::Error::from)?;

        export_plan
            .to_surgeon_widen_plan(copy_unmodified_shards)
            .map_err(anyhow::Error::from)
    }

    fn exo_isa_tokenizer_rewrites(
        &self,
    ) -> anyhow::Result<Vec<safetensors_surgeon::inkling::SpecialTokenRewriteSpec>> {
        canonical_exo_isa_tokenizer_rewrite_specs().map_err(anyhow::Error::from)
    }
}

/// Read the per-layer `post_mlp_convolution` kernels and `final_input` reader query directly from a
/// partially compiled checkpoint (`0` full hydration), tolerating either layout spelling.
fn load_partial_checkpoint_sconv_and_queries(
    checkpoint_dir: &Path,
    hidden_size: usize,
) -> anyhow::Result<(
    BTreeMap<usize, ShortConvWeights>,
    BTreeMap<usize, StateMatrix>,
)> {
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

/// Best-effort auto-extracted skeleton path, removed on drop so exports leave no residue.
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
