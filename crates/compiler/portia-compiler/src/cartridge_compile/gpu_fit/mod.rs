//! Rust lowering and verification boundary for the synchronous numerical fitter.
mod backend;
pub use backend::FitterBackend;
mod grammar;
pub use grammar::{compile_grammar, NativeGrammarProgram};
pub(crate) mod fisher_geometry;
mod types;
pub use types::*;
impl FitEvidence {
    pub fn is_empty(&self) -> bool {
        self.phase_carriers.is_empty() && self.native_source.is_none() && self.physical_histories.is_empty() && self.operands.is_none()
            && self.recurrent_shutter_request.is_none()
            && self.stages.is_empty()
            && self.receiver_rails.is_empty()
            && self.margin_floors.is_empty()
            && self.stage_replay.is_none()
            && self.installed_substrate_sha256.is_none()
            && self.paired_midpoints.is_empty() && self.post_think_readouts.is_empty()
    }
}
mod prepare;
pub use prepare::{FitKnobs, LeafKnobs, OperationKnobs, prepare_fit, prepare_fit_at_with_knobs, prepare_fit_at,prepare_fit_with_native, FitSelection, FitSource};
pub use prepare::{VerifiedActivationSidecar, VerifiedFitSource};
pub(crate) mod publish;
pub(super) use publish::join_observations;
pub use operations::semantic::precursor::{check_pin_projection, materialize_pin_precursor, CheckedPinProjection, PinProjectionSource, PinProjectionRecord, PIN_PROJECTION_RECORD};
pub use publish::{
    publish_fit, publish_fit_classified, publish_fit_for_outputs, realize_fitted_coefficients,
    write_json, FitMeasurements, FittedCandidate,
};

mod operands;
mod operations;

use operations::{relational,transport};

