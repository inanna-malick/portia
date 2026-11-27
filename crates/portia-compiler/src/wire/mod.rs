//! Compiler helpers for the shared runtime manifest format.

pub use portia_arch::wire::*;
use crate::error::V2CompilerError;
use portia_core::{Mode, MountPolicy, PenOwner};

/// Parse a raw bank / mount policy wire key into `(normalized_wire_key, MountPolicy, PenOwner)`.
pub fn parse_mount_policy_and_pen(
    raw_bank: &str,
) -> Result<(String, MountPolicy, PenOwner), V2CompilerError> {
    let (mount_policy, pen_owner) = MountPolicy::from_wire_key(raw_bank).ok_or_else(|| {
        V2CompilerError::WireIntegrity(format!(
            "unsupported bank_name {raw_bank:?}; expected \"OrientTrunk\", \"UnifiedStatic\", \"Base\", \"ExoRole:<stance>\", \"ModePayload:<Mode>\", \"ModePlan:<Mode>\", \"ExoPayload:<op>\", \"ExoPlan:<op>\", or \"Prefill:<Seg>\""
        ))
    })?;
    Ok((mount_policy.wire_key().to_string(), mount_policy, pen_owner))
}

/// Deterministic synthetic coordinate readout vector used only when `--allow-synthetic-fixture-targets` is set in tests.
pub fn canonical_mode_readout_vector(mode: Mode, d: usize) -> Result<Vec<f64>, V2CompilerError> {
    if d < 8 {
        return Err(V2CompilerError::DimensionMismatch {
            context: "canonical_mode_readout_vector",
            expected: 8,
            actual: d,
        });
    }
    let mut v = vec![0.0; d];
    let idx = match mode {
        Mode::Probe => 1,
        Mode::Read => 2,
        Mode::Ask => 3,
        Mode::Write => 4,
        Mode::Result => 5,
        Mode::Abstain => 6,
    };
    v[idx] = 1.0;
    Ok(v)
}
