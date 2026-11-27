//! Mutually-blinded second-author `WorldRenderer` (`IndependentAuthorRenderer`, `Brick 2B4`).
//!
//! Renders pure semantic `DiscourseWorldSpec` and `ReductionWorldSpec` ASTs into fresh natural-English
//! and adversarial-structure prompts (`0` shared templates with `portia-nursery`'s primary renderer)
//! and fails closed if invoked on `CategoryPartition::CalibrationFit`.

use portia_nursery::category::{
    CategoryPartition, CategoryWorldSpec, ChoiceTape, DiscourseWorldSpec, ReductionWorldSpec,
    RenderedPrompt, RenderedTwinPrompts, TwinPair, WorldRenderer,
};

pub const INDEPENDENT_AUTHOR_RENDERER_ID: &str = "w4b_independent_author_v1";

/// Mutually-blinded second-author renderer reserved strictly for `InternalDev` and `InternalFresh` evaluation.
#[derive(Debug, Clone, Default)]
pub struct IndependentAuthorRenderer;

impl IndependentAuthorRenderer {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Reject `CalibrationFit` worlds so independent-author phrasing never enters fitting.
    pub fn ensure_non_fit_partition(partition: CategoryPartition) -> Result<(), String> {
        if matches!(partition, CategoryPartition::CalibrationFit) {
            Err("IndependentAuthorRenderer cannot render CalibrationFit worlds".to_string())
        } else {
            Ok(())
        }
    }
}

impl WorldRenderer for IndependentAuthorRenderer {
    fn renderer_id(&self) -> &'static str {
        INDEPENDENT_AUTHOR_RENDERER_ID
    }

    fn render_discourse(
        &self,
        spec: &DiscourseWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        crate::nursery_cmd::category::discourse_frames::render_independent_discourse(spec, tape)
    }

    fn render_reduction(
        &self,
        spec: &ReductionWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        crate::nursery_cmd::category::reduction_frames::render_independent_reduction(spec, tape)
    }

    fn render_world(
        &self,
        world: &CategoryWorldSpec,
        tape: &mut ChoiceTape,
    ) -> RenderedPrompt {
        match world {
            CategoryWorldSpec::Discourse(s) => self.render_discourse(s, tape),
            CategoryWorldSpec::Reduction(s) => self.render_reduction(s, tape),
        }
    }

    fn render_twin(
        &self,
        pair: &TwinPair,
        left_tape: &mut ChoiceTape,
        right_tape: &mut ChoiceTape,
    ) -> RenderedTwinPrompts {
        RenderedTwinPrompts {
            pair_id: pair.pair_id.clone(),
            renderer_id: INDEPENDENT_AUTHOR_RENDERER_ID.to_string(),
            left: self.render_world(&pair.left, left_tape),
            right: self.render_world(&pair.right, right_tape),
        }
    }
}
