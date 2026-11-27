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

pub(super) fn render_twin_with_active_renderer(
    pair: &TwinPair,
    use_independent_renderer: bool,
) -> RenderedTwinPrompts {
    let mut left_tape = pair.left_tape.reset_for_replay();
    let mut right_tape = pair.right_tape.reset_for_replay();
    if use_independent_renderer {
        IndependentAuthorRenderer.render_twin(pair, &mut left_tape, &mut right_tape)
    } else {
        PrimaryCategoryRenderer.render_twin(pair, &mut left_tape, &mut right_tape)
    }
}

/// Synthesize a single `TwinPair` for `pair_idx`, stepping `domain = pair_idx % 2` and
/// `recipe_idx = (pair_idx / 2) % N` when `config.domain` is `None` so `12` consecutive pairs
/// (`24` worlds) visit all `6` `DiscourseTwinRecipe`s and all `6` `ReductionTwinRecipe`s uniformly.
#[must_use]
pub fn generate_stream_twin_pair(config: &EpochStreamConfig, pair_idx: usize) -> TwinPair {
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
