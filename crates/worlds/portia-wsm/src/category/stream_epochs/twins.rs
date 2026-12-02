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

/// Canonical renderer ID honoring `world_source` and its generator version.
#[must_use]
pub fn active_renderer_id_for_source(
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
) -> &'static str {
    match StreamRenderer::for_stream(world_source, config) {
        StreamRenderer::CategoryPrimary => PrimaryCategoryRenderer.renderer_id(),
        StreamRenderer::CategoryIndependent => IndependentAuthorRenderer.renderer_id(),
        StreamRenderer::Quantitative => QUANTITATIVE_RENDERER_ID,
    }
}

pub(super) fn domain_and_recipe_step(
    config: &EpochStreamConfig,
    source: WsmWorldSource,
    pair_idx: usize,
) -> (CategoryDomainKind, usize) {
    if source == WsmWorldSource::Quantitative {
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
        MagnitudeProfile::Mixed,
        pair_idx,
    )
    .expect("Category generation covers all partitions")
    .pair
}

/// Synthesize a single twin and render both sides from the selected generator.
pub fn generate_stream_twin_pair_with_source(
    config: &EpochStreamConfig,
    world_source: WsmWorldSource,
    magnitude_band: MagnitudeProfile,
    pair_idx: usize,
) -> Result<StreamTwin> {
    world_source.validate_stream(config)?;
    let (domain, recipe_step) = domain_and_recipe_step(config, world_source, pair_idx);
    let root_id = LatentRootId {
        partition: config.partition,
        domain,
        root_seed: config.seed,
        root_index: pair_idx as u64,
    };
    if world_source == WsmWorldSource::Quantitative {
        let (pair, rendered) = generate_quantitative_twin(root_id, pair_idx, magnitude_band)?;
        return Ok(StreamTwin { pair, rendered });
    }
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
    Ok(StreamTwin { pair, rendered })
}
