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

pub(super) fn domain_and_recipe_step(
    config: &EpochStreamConfig,
    source: WsmWorldSource,
    pair_idx: usize,
) -> (CategoryDomainKind, usize) {
    if source == WsmWorldSource::LunaWordShells {
        return (CategoryDomainKind::Reduction, pair_idx);
    }
    match config.domain {
        Some(fixed_domain) => (fixed_domain, pair_idx),
        None => (
            if pair_idx.is_multiple_of(2) {
                CategoryDomainKind::Discourse
            } else {
                CategoryDomainKind::Reduction
            },
            pair_idx / 2,
        ),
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
    .pair
}

/// Synthesize a single `TwinPair` for `pair_idx` honoring `world_source` and `magnitude_band`.
#[must_use]
pub fn generate_stream_twin_pair_with_source(
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
    magnitude_band: WordShellMagnitudeProfile,
    pair_idx: usize,
) -> StreamTwin {
    let (domain, recipe_step) = domain_and_recipe_step(config, world_source, pair_idx);
    if world_source == WsmWorldSource::LunaWordShells {
        let root_id = LatentRootId {
            partition: config.partition,
            domain,
            root_seed: config.seed,
            root_index: pair_idx as u64,
        };
        let word_pair = generate_word_shell_twin_in_profile(root_id, pair_idx, magnitude_band)
            .expect("valid CalibrationFit/InternalDev Luna WordShellTwinPair");
        return StreamTwin {
            pair: word_pair.to_category_twin_pair(),
            rendered: word_pair.rendered_prompts(),
        };
    }
    let root_id = LatentRootId {
        partition: config.partition,
        domain,
        root_seed: config.seed,
        root_index: pair_idx as u64,
    };
    let pair = match domain {
        CategoryDomainKind::Discourse => {
            let recipe = DiscourseTwinRecipe::ALL[recipe_step % DiscourseTwinRecipe::ALL.len()];
            generate_discourse_twin_pair(root_id, recipe)
        }
        CategoryDomainKind::Reduction => {
            let recipe = ReductionTwinRecipe::ALL[recipe_step % ReductionTwinRecipe::ALL.len()];
            generate_reduction_twin_pair(root_id, recipe)
        }
    };
    let mut left = pair.left_tape.reset_for_replay();
    let mut right = pair.right_tape.reset_for_replay();
    let rendered = if config.effective_use_independent_renderer() {
        IndependentAuthorRenderer.render_twin(&pair, &mut left, &mut right)
    } else {
        PrimaryCategoryRenderer.render_twin(&pair, &mut left, &mut right)
    };
    StreamTwin { pair, rendered }
}
