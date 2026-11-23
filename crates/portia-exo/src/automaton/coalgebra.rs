//! Pure prompt-free (`∀prompt` Free Theorem) `legal_tools` & `advance` coalgebra equations
//! (`ADR-07`: `0` I/O, `user_prompt` structurally absent).

use super::{ExoEpistemicState, ExoTransitionEvent, LegalExoToolSet};
use crate::error::HarnessInternalError;

/// Compute the admissible Wave-1 tools for `state` (`ADR-07`):
/// - Seals `Commit` when `posture == Clean` or `access_mode == ReadOnly`,
/// - Seals `Rewind` when `sealed_checkpoints_available == 0`,
/// - Seals `Fold` when `collapsible_turns == 0 || consecutive_folds >= 1`,
/// - Seals `Respond` (and `<|content_text|>`) in `ReadWrite` until `posture == VerifiedDiff`.
#[must_use]
pub fn legal_tools(_state: &ExoEpistemicState) -> LegalExoToolSet {
    todo!("@scaffold: Station 2")
}

/// Pure causal state transition advancing `state` across `event`.
pub fn advance(
    _state: ExoEpistemicState,
    _event: &ExoTransitionEvent,
) -> Result<ExoEpistemicState, HarnessInternalError> {
    todo!("@scaffold: Station 2")
}
