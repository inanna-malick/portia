//! Sealed scalar/typed sub-receipts and authoritative acceptance law for
//! [`crate::wire::WireBisimulationReceipt`].

use crate::error::V2CompilerError;
use crate::wire::WireBisimulationReceipt;
use serde::de::{self, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::num::NonZeroUsize;

/// Private-field witness guaranteeing `1 <= checked` and `matches <= checked`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VerifiedModeDecodes {
    checked: NonZeroUsize,
    matches: usize,
}

impl VerifiedModeDecodes {
    /// Positive denominator (`>= 1`) of rows on which mode decoding was evaluated.
    #[inline]
    #[must_use]
    pub const fn checked(self) -> usize {
        self.checked.get()
    }

    /// Numerator (`<= checked`) of rows whose composed output decoded to the expected mode.
    #[inline]
    #[must_use]
    pub const fn matches(self) -> usize {
        self.matches
    }
}

/// Numerator/denominator of a mode-decode audit.
///
/// `matches <= checked` holds **by construction** (smart constructor [`Self::new`] + sealed
/// [`VerifiedModeDecodes`]), so `matches > checked` is unrepresentable outside this module; the
/// `0/0` "never claimed" pair is [`Self::Unchecked`]. On the wire all forms keep the flat
/// `{"decoded_mode_matches": n, "mode_decode_checked": m}` pair unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum ModeDecodeAudit {
    /// The verifier never claimed to decode a mode on this cartridge (`0 / 0`).
    #[default]
    Unchecked,
    /// `v.matches()` of `v.checked()` (`checked >= 1`, `matches <= checked`) decodes matched.
    Decoded(VerifiedModeDecodes),
    /// Legacy artifacts that recorded a numerator but **no** denominator (`N / 0`, `N >= 1`).
    LegacyUndenominated { matches: NonZeroUsize },
}

impl ModeDecodeAudit {
    /// Total smart constructor: rejects the impossible `matches > checked > 0` pair, folds `0/0` into
    /// [`Self::Unchecked`], and maps the legacy `N/0` shape onto [`Self::LegacyUndenominated`].
    pub fn new(checked: usize, matches: usize) -> Result<Self, V2CompilerError> {
        match (NonZeroUsize::new(checked), NonZeroUsize::new(matches)) {
            (None, None) => Ok(Self::Unchecked),
            // Legacy `N / 0` form: the numerator is a claim, the denominator was never recorded.
            (None, Some(matches)) => Ok(Self::LegacyUndenominated { matches }),
            (Some(checked), _) if matches > checked.get() => {
                Err(V2CompilerError::WireIntegrity(format!(
                    "mode-decode audit claims {matches} matches of {checked} rows checked"
                )))
            }
            (Some(checked), _) => Ok(Self::Decoded(VerifiedModeDecodes { checked, matches })),
        }
    }

    /// Denominator: rows on which a mode decode was actually tested (`0` when [`Self::Unchecked`]).
    #[must_use]
    pub const fn checked(self) -> usize {
        match self {
            Self::Unchecked | Self::LegacyUndenominated { .. } => 0,
            Self::Decoded(v) => v.checked(),
        }
    }

    /// Numerator: rows whose composed output decoded to the expected mode.
    #[must_use]
    pub const fn matches(self) -> usize {
        match self {
            Self::Unchecked => 0,
            Self::Decoded(v) => v.matches(),
            Self::LegacyUndenominated { matches } => matches.get(),
        }
    }

    /// Whether a genuine decode with a recorded denominator was claimed (`checked >= 1`).
    #[must_use]
    pub const fn is_checked(self) -> bool {
        matches!(self, Self::Decoded(_))
    }

    /// Whether every claimed decode matched (`false` when nothing was claimed).
    #[must_use]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Decoded(v) if v.matches() == v.checked())
    }
}

impl Serialize for ModeDecodeAudit {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("decoded_mode_matches", &self.matches())?;
        map.serialize_entry("mode_decode_checked", &self.checked())?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for ModeDecodeAudit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct AuditVisitor;

        impl<'de> Visitor<'de> for AuditVisitor {
            type Value = ModeDecodeAudit;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("the flat {decoded_mode_matches, mode_decode_checked} pair")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ModeDecodeAudit, A::Error> {
                let (mut matches, mut checked) = (0usize, 0usize);
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "decoded_mode_matches" => matches = map.next_value()?,
                        "mode_decode_checked" => checked = map.next_value()?,
                        _ => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                ModeDecodeAudit::new(checked, matches).map_err(de::Error::custom)
            }
        }

        deserializer.deserialize_map(AuditVisitor)
    }
}

/// Provenance of the residuals a compiled cartridge's anti-echo legs were fitted against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResidualSource {
    #[serde(rename = "observed_residuals")]
    ObservedResiduals,
    #[serde(rename = "scaled_pre_mlp_7.25x_fallback")]
    ScaledPreMlp725xFallback,
    #[serde(rename = "solver_post_fit_gate_and_push_audit")]
    SolverPostFitGateAndPushAudit,
    #[serde(rename = "intra_phase_kronecker_cursor_4color_asid")]
    IntraPhaseKroneckerCursor4ColorAsid,
}

/// Decomposed acceptance verdict computed from a [`WireBisimulationReceipt`]'s raw measurements
/// and every attached organ sub-audit (`epistemic_bridges`, `deltanet_controls`, `reflex_clamps`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReceiptAcceptanceSummary {
    pub rows_ok: bool,
    pub gates_ok: bool,
    pub leak_ok: bool,
    pub mode_decode_ok: bool,
    pub epistemic_bridges_ok: bool,
    pub deltanet_controls_ok: bool,
    pub reflex_clamps_ok: bool,
}

impl ReceiptAcceptanceSummary {
    /// Whether all attached organ sub-audits (`EpistemicBridge`, `DeltaNetControl`, `ReflexClamp`) passed.
    #[inline]
    #[must_use]
    pub const fn organs_passed(self) -> bool {
        self.epistemic_bridges_ok && self.deltanet_controls_ok && self.reflex_clamps_ok
    }

    /// Authoritative conjunction governing `WireBisimulationReceipt::bisimulation_holds`.
    #[inline]
    #[must_use]
    pub const fn all_passed(self) -> bool {
        self.rows_ok
            && self.gates_ok
            && self.leak_ok
            && self.mode_decode_ok
            && self.organs_passed()
    }
}

pub(crate) fn compute_receipt_acceptance(r: &WireBisimulationReceipt) -> ReceiptAcceptanceSummary {
    let rows_ok = r.positive_rows_checked > 0 && r.negative_rows_checked > 0;
    let finite_gates = r.min_positive_gate_pre_silu.is_finite()
        && r.max_negative_gate_pre_silu.is_finite()
        && r.min_positive_chordal_cosine.is_finite();
    let gates_ok = finite_gates
        && match r.residual_source {
            ResidualSource::ObservedResiduals | ResidualSource::ScaledPreMlp725xFallback => {
                r.min_positive_gate_pre_silu > 0.0
                    && r.max_negative_gate_pre_silu <= -6.0
                    && r.min_positive_chordal_cosine > 0.0
            }
            ResidualSource::SolverPostFitGateAndPushAudit => {
                r.min_positive_gate_pre_silu >= 0.5
                    && r.max_negative_gate_pre_silu <= -7.95
                    && r.min_positive_chordal_cosine >= 0.5
            }
            ResidualSource::IntraPhaseKroneckerCursor4ColorAsid => {
                r.min_positive_gate_pre_silu > 0.5
                    && r.max_negative_gate_pre_silu <= -6.0 + 1e-3
                    && r.min_positive_chordal_cosine > 0.5
            }
        };
    let leak_ok =
        r.max_negative_swiglu_leak_l2.is_finite() && r.max_negative_swiglu_leak_l2 < 0.25;
    let mode_decode_ok = match r.mode_decode {
        ModeDecodeAudit::Unchecked | ModeDecodeAudit::LegacyUndenominated { .. } => true,
        ModeDecodeAudit::Decoded(v) => v.matches() == v.checked(),
    };
    ReceiptAcceptanceSummary {
        rows_ok,
        gates_ok,
        leak_ok,
        mode_decode_ok,
        epistemic_bridges_ok: r.epistemic_bridges.iter().all(|a| a.passed && a.check_passed()),
        deltanet_controls_ok: r.deltanet_controls.iter().all(|a| a.passed && a.check_passed()),
        reflex_clamps_ok: r.reflex_clamps.iter().all(|a| a.passed && a.check_passed()),
    }
}
