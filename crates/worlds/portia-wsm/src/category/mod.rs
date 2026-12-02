//! Category I (`DiscourseWorld`) & Category II (`ReductionWorld`) `portia-lab` evaluation,
//! mutually-blinded second-author prompt renderer (`IndependentAuthorRenderer`), and unbounded
//! live per-epoch DSL hot-reload stream (`nursery_cmd::category`).

pub mod discourse_frames;
pub mod reduction_frames;
pub mod renderer_w4b;
pub mod stream_epochs;

pub use renderer_w4b::{IndependentAuthorRenderer, INDEPENDENT_AUTHOR_RENDERER_ID};
pub use stream_epochs::{
    run_unbounded_category_epoch_stream, run_unbounded_category_epoch_stream_with_source,
    EpochAnchorDeltaSummary, EpochManifest, EpochStreamConfig, EpochTransitionRecord,
    StreamCartridge, StreamRenderer, WsmWorldSource, EPOCH_MANIFEST_SCHEMA_VERSION,
};
