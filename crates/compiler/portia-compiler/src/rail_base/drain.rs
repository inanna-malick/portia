//! `Edge 5`: `M + K` Dual Lowering (`AddProjectedDense2D` `.safetensors` $\times$
//! [`Sealed<WireCartridgeManifestJson>`]) via stock [`frunk_core::hlist::HFoldLeftable`]
//! (`Poly(DrainStep)`) with **`0` custom `HCons` / `HNil` traits** and **`0` duplicate `Sealed`**.

use super::{InterventionSlot, InterventionSpec, RailBase};
use crate::error::V2CompilerError;
use crate::export_safetensors::ProjectedDenseEditSpec;
use crate::numerics::checkpoint::io::{
    resolve_checkpoint_layout, EMBED_TENSOR_CANDIDATES, LM_HEAD_TENSOR_CANDIDATES,
    is_vocab_or_head_tensor_name,
};
use crate::numerics::checkpoint::qwen_config::Qwen35CheckpointConfig;
use crate::wire::fitting::CompilationMode;
use crate::wire::sealed::{
    seal_verified_manifest, PublishedCartridge, RapidUnsealed, SealGuardEvidence, Sealed,
};
use crate::wire::WireCartridgeManifestJson;
use frunk_core::hlist::HFoldLeftable;
use frunk_core::traits::{Func, Poly};
use portia_core::OutputHeadBinding;
use safetensors_surgeon::{
    load_checkpoint_headers, CheckpointPatchPlan, OutputStrategy, TensorEdit,
};
use std::path::Path;

/// Left-fold accumulator carried across `IntH` by [`Poly`]`(`[`DrainStep`]`)`.
pub type DrainAcc =
    Result<(Vec<ProjectedDenseEditSpec>, WireCartridgeManifestJson), V2CompilerError>;

/// Open per-leaf drain contract (`0` `HCons`/`HNil` recursion; new leaves implement only this).
pub trait DrainableIntervention: InterventionSpec {
    fn drain_staged(
        staged: Self::Staged,
        dense_out: &mut Vec<ProjectedDenseEditSpec>,
        manifest_out: &mut WireCartridgeManifestJson,
    ) -> Result<(), V2CompilerError>;
}

/// Polymorphic [`frunk_core::traits::Func`] step passed as `Poly(DrainStep)` to [`HFoldLeftable::foldl`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DrainStep;

impl<V: DrainableIntervention> Func<(DrainAcc, InterventionSlot<V>)> for DrainStep {
    type Output = DrainAcc;

    #[inline]
    fn call((acc, slot): (DrainAcc, InterventionSlot<V>)) -> Self::Output {
        let (mut dense_out, mut manifest_out) = acc?;
        V::drain_staged(slot.staged, &mut dense_out, &mut manifest_out)?;
        Ok((dense_out, manifest_out))
    }
}

/// Lower drained `Layer A` [`ProjectedDenseEditSpec`]s (`DenseDeltaSource2D::LowRankFactors`) into a
/// [`safetensors_surgeon::CheckpointPatchPlan`] (`TensorEdit::AddProjectedDense2D`), enforcing
/// `B2` `tie_word_embeddings` mirroring whenever `checkpoint_dir` is provided.
pub fn build_projected_dense_patch_plan(
    dense_specs: &[ProjectedDenseEditSpec],
    checkpoint_dir: Option<&Path>,
    strategy: OutputStrategy,
) -> Result<CheckpointPatchPlan, V2CompilerError> {
    let mut plan = CheckpointPatchPlan::default();
    plan.output_strategy = strategy;

    for proj in dense_specs {
        if proj.rows == 0 || proj.cols == 0 {
            return Err(V2CompilerError::InvalidConfig {
                context: "build_projected_dense_patch_plan",
                reason: format!(
                    "ProjectedDenseEditSpec {:?} requires positive rows and cols",
                    proj.tensor_name
                ),
            });
        }
        if proj.protected_input_subspace.hidden_dim() != proj.cols {
            return Err(V2CompilerError::DimensionMismatch {
                context: "build_projected_dense_patch_plan(protected_input_subspace)",
                expected: proj.cols,
                actual: proj.protected_input_subspace.hidden_dim(),
            });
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
        .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
    }

    if let Some(ckpt_dir) = checkpoint_dir {
        let targets_vocab = dense_specs
            .iter()
            .any(|p| is_vocab_or_head_tensor_name(&p.tensor_name));
        if targets_vocab {
            let qwen_cfg = Qwen35CheckpointConfig::from_checkpoint_dir(ckpt_dir)
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
            let layout = resolve_checkpoint_layout(ckpt_dir, &qwen_cfg)
                .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
            if layout.output_head_binding == OutputHeadBinding::TiedToEmbed {
                let headers = load_checkpoint_headers(ckpt_dir)
                    .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
                let embed_key = layout.embed_tensor_key.as_str();
                let embed_proj = dense_specs.iter().find(|p| p.tensor_name == embed_key);
                for p in dense_specs {
                    if is_vocab_or_head_tensor_name(&p.tensor_name) && p.tensor_name != embed_key {
                        let Some(ep) = embed_proj else {
                            return Err(V2CompilerError::WireIntegrity(format!(
                                "B2: tie_word_embeddings=true forbids one-sided projected dense edit on {:?} without `{embed_key}`",
                                p.tensor_name
                            )));
                        };
                        if p.rows != ep.rows
                            || p.cols != ep.cols
                            || p.source != ep.source
                            || p.protected_input_subspace != ep.protected_input_subspace
                        {
                            return Err(V2CompilerError::WireIntegrity(format!(
                                "B2: tie_word_embeddings=true forbids divergent projected dense edits between `{embed_key}` and {:?}",
                                p.tensor_name
                            )));
                        }
                    }
                }
                if let Some(ep) = embed_proj {
                    let (q_rank, basis_rows) = ep.basis_rows_flat();
                    for dup_key in EMBED_TENSOR_CANDIDATES
                        .into_iter()
                        .chain(LM_HEAD_TENSOR_CANDIDATES)
                    {
                        if dup_key != embed_key
                            && headers.contains_key(dup_key)
                            && !dense_specs.iter().any(|p| p.tensor_name == dup_key)
                        {
                            plan.expected_shapes
                                .insert(dup_key.to_string(), (ep.rows, ep.cols));
                            plan.insert_edit(
                                dup_key.to_string(),
                                TensorEdit::AddProjectedDense2D {
                                    rows: ep.rows,
                                    cols: ep.cols,
                                    source: ep.source.clone(),
                                    protected_input_basis_rows: basis_rows.clone(),
                                    q_rank,
                                },
                            )
                            .map_err(|e| V2CompilerError::WireIntegrity(e.to_string()))?;
                        }
                    }
                }
            }
        }
    }

    Ok(plan)
}

impl<Rt, InH, SigH, IntH> RailBase<Rt, InH, SigH, IntH>
where
    IntH: HFoldLeftable<Poly<DrainStep>, DrainAcc, Output = DrainAcc>,
{
    /// Drain all staged `Layer A` (`PermanentDenseDelta`) and `Layer B` (`RecurrentSpanGate`,
    /// `SwiGlu2SlotPedal`) interventions without sealing (useful for intermediate inspection).
    pub fn drain_raw_dual_lowering(
        self,
        base_manifest: WireCartridgeManifestJson,
        checkpoint_dir: Option<&Path>,
        strategy: OutputStrategy,
    ) -> Result<(Option<CheckpointPatchPlan>, WireCartridgeManifestJson), V2CompilerError> {
        let (dense_specs, mut manifest) = self
            .interventions
            .foldl(Poly(DrainStep), Ok((Vec::new(), base_manifest)))?;
        manifest.seal_physical_executable()?;
        let patch_plan = (!dense_specs.is_empty())
            .then(|| build_projected_dense_patch_plan(&dense_specs, checkpoint_dir, strategy))
            .transpose()?;
        Ok((patch_plan, manifest))
    }

    /// `Edge 5`: Drain `RailBase` into `(Option<CheckpointPatchPlan>, Sealed<WireCartridgeManifestJson>)`
    /// using `W2-B1`'s [`seal_verified_manifest`] (`0` duplicate `Sealed` wrapper).
    pub fn drain_sealed_dual_lowering(
        self,
        base_manifest: WireCartridgeManifestJson,
        checkpoint_dir: Option<&Path>,
        strategy: OutputStrategy,
        guard: &SealGuardEvidence,
    ) -> Result<(Option<CheckpointPatchPlan>, Sealed<WireCartridgeManifestJson>), V2CompilerError>
    {
        let (patch_plan, mut manifest) =
            self.drain_raw_dual_lowering(base_manifest, checkpoint_dir, strategy)?;
        if manifest.compilation.is_some() {
            let exec_sha = manifest.physical_executable_sha256()?;
            if let Some(comp) = &mut manifest.compilation {
                comp.executable_sha256 = exec_sha;
            }
        }
        let sealed = seal_verified_manifest(manifest, guard)?;
        Ok((patch_plan, sealed))
    }

    /// Mode-polymorphic `Edge 5` drain returning [`PublishedCartridge::ReleaseSealed`] (`Sealed`)
    /// or [`PublishedCartridge::WindTunnelRapid`] (`RapidUnsealed`).
    pub fn drain_published_dual_lowering(
        self,
        mode: CompilationMode,
        base_manifest: WireCartridgeManifestJson,
        checkpoint_dir: Option<&Path>,
        strategy: OutputStrategy,
        guard: Option<&SealGuardEvidence>,
    ) -> Result<
        (
            Option<CheckpointPatchPlan>,
            PublishedCartridge<WireCartridgeManifestJson>,
        ),
        V2CompilerError,
    > {
        let (patch_plan, mut manifest) =
            self.drain_raw_dual_lowering(base_manifest, checkpoint_dir, strategy)?;
        if manifest.compilation.is_some() {
            let exec_sha = manifest.physical_executable_sha256()?;
            if let Some(comp) = &mut manifest.compilation {
                comp.executable_sha256 = exec_sha;
            }
        }
        let published = match mode {
            CompilationMode::ReleaseSealed => {
                let owned_ev;
                let ev = match guard {
                    Some(g) => g,
                    None => {
                        owned_ev =
                            crate::cartridge_compile::gpu_fit::publish::build_release_seal_evidence(
                                &manifest,
                            )?;
                        &owned_ev
                    }
                };
                PublishedCartridge::ReleaseSealed(seal_verified_manifest(manifest, ev)?)
            }
            CompilationMode::WindTunnelRapid => {
                PublishedCartridge::WindTunnelRapid(RapidUnsealed::try_new(manifest)?)
            }
        };
        Ok((patch_plan, published))
    }
}
