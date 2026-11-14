//! Boundary classification of the two `CompileCartridgeInputSpec` option-bags
//! (`compile_v2::sources`).
//!
//! `obligations` × `row_states` × `regime_json` and
//! `geometry` × `mode_target_vectors` × `allow_synthetic_fixture_targets` used to be inspected
//! independently at five sites — including one `unreachable!()` that turned a missing capture field
//! into a panic. Each is now classified exactly once, into the only states that exist.

use crate::compile::{
    CompileCartridgeInputSpec, CompilerWeightGeometrySpec, PipeSlotObligationSpec,
};
use anyhow::{bail, Context, Result};
use portia_core::pocket_dsl::PocketObsState;
use portia_core::MountPolicy;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The only three worlds a capture can put the obligation resolver in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObligationSource {
    /// Obligations pre-baked in the capture JSON, used verbatim.
    #[serde(rename = "input_json")]
    Explicit,
    /// Rebound from `row_states` against the specialized `RegimeExpr` (keeps non-`OrientTrunk`
    /// pre-baked obligations).
    #[serde(rename = "rebound_from_regime_over_input_row_states")]
    ReboundFromRowStates,
    /// Synthesized purely from `row_states` + regime.
    #[serde(rename = "derived_from_regime_over_input_row_states")]
    DerivedFromRowStates,
}

impl ObligationSource {
    /// Classify `(obligations, row_states, regime_json)` once, with no unreachable arm.
    pub fn classify(
        spec: &CompileCartridgeInputSpec,
        regime_json: Option<&Path>,
        input_json: &Path,
    ) -> Result<Self> {
        match (spec.obligations.is_some(), spec.row_states.is_some()) {
            (false, false) => bail!(
                "External capture {input_json:?} omits both `obligations` and `row_states`"
            ),
            (true, false) if regime_json.is_some() => bail!(
                "--regime-json cannot rebind pre-baked `obligations` in {input_json:?} without `row_states`"
            ),
            (true, true) if regime_json.is_some() => Ok(Self::ReboundFromRowStates),
            (true, _) => Ok(Self::Explicit),
            (false, true) => Ok(Self::DerivedFromRowStates),
        }
    }

    /// Whether the obligations came from the capture JSON (`Explicit` / `Rebound`).
    #[must_use]
    pub const fn is_preexisting(self) -> bool {
        matches!(self, Self::Explicit | Self::ReboundFromRowStates)
    }

    /// The `row_states` this source rebinds, if it rebinds any.
    #[must_use]
    pub fn row_states(self, spec: &CompileCartridgeInputSpec) -> Option<&Vec<Option<PocketObsState>>> {
        match self {
            Self::Explicit => None,
            Self::ReboundFromRowStates | Self::DerivedFromRowStates => spec.row_states.as_ref(),
        }
    }
}

impl std::fmt::Display for ObligationSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Explicit => "input_json",
            Self::ReboundFromRowStates => "rebound_from_regime_over_input_row_states",
            Self::DerivedFromRowStates => "derived_from_regime_over_input_row_states",
        };
        f.write_str(s)
    }
}

/// Where the readout / gate target vectors come from.
///
/// Replaces `(allow_synthetic, Option<geometry>, Option<mode_target_vectors>)`, one of whose eight
/// states — "no geometry, no vectors, synthetic not allowed" — was illegal but representable.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetSource {
    /// Real checkpoint geometry, with any `mode_target_vectors` already merged into `mode_targets`.
    Geometry {
        geometry: Box<CompilerWeightGeometrySpec>,
        mode_targets: BTreeMap<String, Vec<f64>>,
        /// Whether the caller supplied `mode_target_vectors` overrides (they win over the derived
        /// readout directions).
        overrides_present: bool,
    },
    /// Caller-supplied per-mode vectors only (no checkpoint geometry).
    ExplicitVectors(BTreeMap<String, Vec<f64>>),
    /// Synthetic fixture coordinates; only reachable when `--allow-synthetic-fixture-targets` is on.
    SyntheticFixture,
}

impl TargetSource {
    /// Resolve once at the boundary; the illegal combination becomes an error here, not a later bail.
    pub fn resolve(
        spec: &CompileCartridgeInputSpec,
        allow_synthetic: bool,
        input_json: &Path,
    ) -> Result<Self> {
        let Some(geometry) = spec.compiler_weight_geometry.clone() else {
            return match spec.mode_target_vectors.clone() {
                Some(vectors) if !vectors.is_empty() => Ok(Self::ExplicitVectors(vectors)),
                _ if allow_synthetic => Ok(Self::SyntheticFixture),
                _ => bail!(
                    "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors` in {input_json:?}"
                ),
            };
        };
        // Strip the static anti-echo heuristic during raw unembedding extraction so contextual
        // chordal-secant `DownstreamSwigluBlock` discovery operates directly on `pos_residuals`.
        let mut raw_geometry = geometry;
        raw_geometry.downstream_mlp_anti_echo = None;
        let derived = raw_geometry
            .derive_mode_readout_targets()
            .context("failed to derive natural BPE mode readout targets")?;
        let mut mode_targets: BTreeMap<String, Vec<f64>> = derived
            .into_iter()
            .map(|(m, v)| (m.as_str().to_string(), v))
            .collect();
        let overrides_present = spec.mode_target_vectors.is_some();
        if let Some(ref ov) = spec.mode_target_vectors {
            for (k, v) in ov {
                mode_targets.insert(k.clone(), v.clone());
            }
        }
        Ok(Self::Geometry {
            geometry: Box::new(raw_geometry),
            mode_targets,
            overrides_present,
        })
    }

    /// The checkpoint geometry (anti-echo already stripped), when the capture carried one.
    #[must_use]
    pub fn geometry(&self) -> Option<&CompilerWeightGeometrySpec> {
        match self {
            Self::Geometry { geometry, .. } => Some(geometry.as_ref()),
            Self::ExplicitVectors(_) | Self::SyntheticFixture => None,
        }
    }

    /// The merged per-mode target vectors, when there are any.
    #[must_use]
    pub const fn mode_targets(&self) -> Option<&BTreeMap<String, Vec<f64>>> {
        match self {
            Self::Geometry { mode_targets, .. } => Some(mode_targets),
            Self::ExplicitVectors(vectors) => Some(vectors),
            Self::SyntheticFixture => None,
        }
    }

    /// Whether explicit `mode_target_vectors` overrides are in force.
    #[must_use]
    pub const fn overrides_present(&self) -> bool {
        match self {
            Self::Geometry {
                overrides_present, ..
            } => *overrides_present,
            Self::ExplicitVectors(_) => true,
            Self::SyntheticFixture => false,
        }
    }

    /// Whether the capture can support `readout_contrast` obligations (needs real unembeddings).
    #[must_use]
    pub fn supports_readout_contrast(&self) -> bool {
        self.geometry().is_some()
    }
}

/// Whether a mount policy addresses the router (`OrientTrunk`) bank.
#[must_use]
pub fn is_orient_trunk(policy: MountPolicy) -> bool {
    matches!(
        policy,
        MountPolicy::DynamicBank(portia_core::CartridgeBank::OrientTrunk)
    )
}

/// Keep obligations whose mount policy is not `OrientTrunk` (rebound rules own that bank).
pub(crate) fn retain_non_orient_trunk(obligations: &mut Vec<PipeSlotObligationSpec>) {
    obligations.retain(|ob| !is_orient_trunk(ob.mount.policy()));
}
