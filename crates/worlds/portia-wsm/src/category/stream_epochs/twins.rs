use super::*;

/// Canonical renderer ID resolved directly from the active `WorldRenderer` implementation.
#[must_use]
pub fn active_renderer_id(use_independent_renderer: bool) -> &'static str {
    if use_independent_renderer {
        IndependentAuthorRenderer.renderer_id()
    } else {
        PrimaryCategoryRenderer.renderer_id()
    }
}

/// Canonical renderer ID honoring `world_source` (`portia-luna-word-shell-v1` on Luna shells).
#[must_use]
pub fn active_renderer_id_for_source(
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
) -> &'static str {
    match world_source {
        WsmWorldSource::Category => active_renderer_id(config.effective_use_independent_renderer()),
        WsmWorldSource::LunaWordShells => LUNA_WORD_SHELL_RENDERER_ID,
    }
}

pub(super) fn render_twin_for_source(
    pair: &TwinPair,
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
) -> RenderedTwinPrompts {
    if world_source == WsmWorldSource::LunaWordShells {
        let lt = pair.left_tape.reset_for_replay();
        return generate_word_shell_twin_from_tapes(lt, Some(&pair.right_tape.forced_overrides))
            .expect("valid Luna WordShellTwinPair replay for failure record")
            .rendered_prompts();
    }
    let mut left_tape = pair.left_tape.reset_for_replay();
    let mut right_tape = pair.right_tape.reset_for_replay();
    if config.effective_use_independent_renderer() {
        IndependentAuthorRenderer.render_twin(pair, &mut left_tape, &mut right_tape)
    } else {
        PrimaryCategoryRenderer.render_twin(pair, &mut left_tape, &mut right_tape)
    }
}

/// Synthesize a single `TwinPair` for `pair_idx`, stepping `domain = pair_idx % 2` and
/// `recipe_idx = (pair_idx / 2) % N` when `config.domain` is `None`.
#[must_use]
pub fn generate_stream_twin_pair(config: &EpochStreamConfig, pair_idx: usize) -> TwinPair {
    generate_stream_twin_pair_with_source(
        config,
        WsmWorldSource::Category,
        WordShellMagnitudeProfile::Mixed,
        pair_idx,
    )
}

/// Synthesize a single `TwinPair` for `pair_idx` honoring `world_source` and `magnitude_band`.
#[must_use]
pub fn generate_stream_twin_pair_with_source(
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
    magnitude_band: WordShellMagnitudeProfile,
    pair_idx: usize,
) -> TwinPair {
    if world_source == WsmWorldSource::LunaWordShells {
        let root_id = LatentRootId {
            partition: config.partition,
            domain: CategoryDomainKind::Reduction,
            root_seed: config.seed,
            root_index: pair_idx as u64,
        };
        return generate_word_shell_twin_in_profile(root_id, pair_idx, magnitude_band)
            .expect("valid CalibrationFit/InternalDev Luna WordShellTwinPair")
            .to_category_twin_pair();
    }
    let (domain, recipe_step) = match config.domain {
        Some(fixed_domain) => (fixed_domain, pair_idx),
        None => (
            if pair_idx.is_multiple_of(2) {
                CategoryDomainKind::Discourse
            } else {
                CategoryDomainKind::Reduction
            },
            pair_idx / 2,
        ),
    };
    let root_id = LatentRootId {
        partition: config.partition,
        domain,
        root_seed: config.seed,
        root_index: pair_idx as u64,
    };
    match domain {
        CategoryDomainKind::Discourse => {
            let recipe = DiscourseTwinRecipe::ALL[recipe_step % DiscourseTwinRecipe::ALL.len()];
            generate_discourse_twin_pair(root_id, recipe)
        }
        CategoryDomainKind::Reduction => {
            let recipe = ReductionTwinRecipe::ALL[recipe_step % ReductionTwinRecipe::ALL.len()];
            generate_reduction_twin_pair(root_id, recipe)
        }
    }
}
