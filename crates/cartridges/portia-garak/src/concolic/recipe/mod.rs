//! Unified 6-Organ `portia-garak` Recipe Synthesis (`EpistemicBus`, `GQA` Head Selection,
//! $\mathfrak{so}(d)$ Stiefel Coalescer, Per-Stage Generators, & Top-Level Recipe Compiler).

mod bus;
mod compile;
pub mod geom;
mod sod;
mod stages;

pub use compile::compile_garak_organ_recipe;
pub use geom::{
    deltanet_layer_from_spec, deltanet_layer_from_spec_with_convention, downstream_block_from_spec,
    downstream_block_from_spec_with_convention, gqa_layer_from_spec,
    gqa_layer_from_spec_with_convention, select_gqa_copy_and_distractor_heads,
};
pub use sod::{coalesce_stiefel_generators, MAX_COALESCED_ANGLE_RAD};
