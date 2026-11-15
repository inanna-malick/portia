//! Unified 6-Organ `portia-garak` Recipe Synthesis (`EpistemicBus`, `GQA` Head Selection,
//! $\mathfrak{so}(d)$ Stiefel Coalescer, Per-Stage Generators, & Top-Level Recipe Compiler).

mod bus;
mod compile;
mod geom;
mod sod;
mod stages;

pub use compile::compile_garak_organ_recipe;
pub use geom::select_gqa_copy_and_distractor_heads;
pub use sod::{coalesce_stiefel_generators, MAX_COALESCED_ANGLE_RAD};
