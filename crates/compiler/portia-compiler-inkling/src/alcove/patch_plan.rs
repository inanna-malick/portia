use super::*;

/// Assemble a zero-widening [`InklingAlcovePatchPlan`] from compiled native alcoves (such as
/// `UPSTREAM_QUIET_ALCOVES` `L20.e33`, `L21.e8`, `L22.e113`, `L18.{e4, e78}`) and optional
/// Modula-projected `15`-token ISA `vocab_patches`.
pub fn build_inkling_alcove_patch_plan(
    hidden_size: usize,
    alcoves: Vec<InklingDormantAlcoveSpec>,
    vocab_patches: &[WireVocabChannelPatchJson],
) -> Result<InklingAlcovePatchPlan, InklingCompilerError> {
    build_inkling_alcove_patch_plan_with_l23_antitilt(hidden_size, alcoves, vocab_patches, None)
}

/// Assemble a zero-widening [`InklingAlcovePatchPlan`] combining native MoE alcoves, Modula-projected
/// `vocab_patches`, and optional `CW-2/CW-3` [`L23AttentionGeodesicPatchSpec`].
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
