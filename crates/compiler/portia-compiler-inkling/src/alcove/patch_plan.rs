use super::*;

/// Assemble a zero-widening [`InklingAlcovePatchPlan`] from compiled native alcoves (such as
/// `RUNG1_MXFP8_QUIET_ALCOVES` `L20.e33`, `L21.e8`, `L22.e113`) and optional
/// Modula-projected `15`-token ISA `vocab_patches`.
pub fn build_inkling_alcove_patch_plan(
    hidden_size: usize,
    alcoves: Vec<InklingDormantAlcoveSpec>,
    vocab_patches: &[WireVocabChannelPatchJson],
) -> Result<InklingAlcovePatchPlan, InklingCompilerError> {
    build_inkling_alcove_patch_plan_with_l23_antitilt(hidden_size, alcoves, vocab_patches, None)
}

/// Assemble a zero-widening [`InklingAlcovePatchPlan`] combining native MoE alcoves, Modula-projected
/// `vocab_patches`, and optional `CW-2/CW-3` [`L23AttentionGeodesicPatchSpec`], rejecting `4`-bit
/// `NVFP4` (`L0..19`) alcove targets up front.
pub fn build_inkling_alcove_patch_plan_with_l23_antitilt(
    hidden_size: usize,
    alcoves: Vec<InklingDormantAlcoveSpec>,
    vocab_patches: &[WireVocabChannelPatchJson],
    l23_attention_patch: Option<L23AttentionGeodesicPatchSpec>,
) -> Result<InklingAlcovePatchPlan, InklingCompilerError> {
    if hidden_size == 0 {
        return Err(InklingCompilerError::InvalidSpec {
            context: "build_inkling_alcove_patch_plan",
            reason: "hidden_size must be > 0".to_string(),
        });
    }
    let has_l23 = l23_attention_patch.as_ref().is_some_and(|p| !p.is_empty());
    if alcoves.is_empty() && vocab_patches.is_empty() && !has_l23 {
        return Err(InklingCompilerError::EmptyInput {
            context: "build_inkling_alcove_patch_plan",
        });
    }
    for alcove in &alcoves {
        if is_nvfp4_expert_layer(alcove.layer_index.get()) {
            return Err(InklingCompilerError::InvalidSpec {
                context: "build_inkling_alcove_patch_plan::nvfp4_guard",
                reason: format!(
                    "alcove L{}.e{} targets packed 4-bit NVFP4 layer (< {INKLING_MXFP8_EXPERT_START_LAYER}); alcove surgery requires MXFP8 Coda layers L20..22 or explicit BF16 L23",
                    alcove.layer_index, alcove.expert_index
                ),
            });
        }
    }
    let mut surgeon_vocab = Vec::with_capacity(vocab_patches.len());
    for vp in vocab_patches {
        let token_id =
            safetensors_surgeon::ExoPatchableTokenId::try_new(vp.token_id).map_err(|e| {
                InklingCompilerError::VocabBounds {
                    reason: e.to_string(),
                }
            })?;
        let spec = VocabRowPatchSpec {
            token_id,
            embed_row: vp.embed_row.clone(),
            unembed_row: vp.unembed_row.clone(),
        };
        verify_modula_vocab_patch_norms(&spec, hidden_size, 1e-4).map_err(|e| {
            InklingCompilerError::VocabBounds {
                reason: e.to_string(),
            }
        })?;
        surgeon_vocab.push(spec);
    }
    let mut plan = InklingAlcovePatchPlan::new(hidden_size);
    plan.alcoves = alcoves;
    plan.vocab_patches = surgeon_vocab;
    plan.l23_attention_patch = l23_attention_patch;
    Ok(plan)
}
