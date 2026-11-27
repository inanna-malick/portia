//! Boundary classification of `CompileCartridgeInputSpec` obligation and target sources
//! (`cartridge_compile::prepare::sources`).

use crate::cartridge_compile::{
    CompileCartridgeInputSpec, CompilerWeightGeometrySpec, TargetReadoutPolicy,
};
use anyhow::{bail, Context, Result};
use portia_core::{Mode, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Origin of the [`crate::cartridge_compile::PipeSlotObligationSpec`] list compiled into an `ir::Circuit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObligationSource {
    /// Explicit obligations supplied directly in the capture JSON.
    #[serde(rename = "input_json")]
    Explicit,
}

impl ObligationSource {
    /// Validate that `spec` carries a non-empty `obligations` list.
    pub fn classify(spec: &CompileCartridgeInputSpec, input_json: &Path) -> Result<Self> {
        match spec.obligations.as_deref() {
            Some(obs) if !obs.is_empty() => Ok(Self::Explicit),
            Some(_) => bail!("capture {input_json:?} carries an empty `obligations` array"),
            None => bail!("capture {input_json:?} omits required `obligations`"),
        }
    }
}

impl std::fmt::Display for ObligationSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Explicit => f.write_str("input_json"),
        }
    }
}

/// Where the readout / gate target vectors come from.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetSource {
    /// Real checkpoint geometry, with any `mode_target_vectors` already merged into `mode_targets`.
    Geometry {
        geometry: Box<CompilerWeightGeometrySpec>,
        mode_targets: BTreeMap<Mode, Vec<f64>>,
        overrides_present: bool,
    },
    /// Caller-supplied per-mode vectors only (no checkpoint geometry).
    ExplicitVectors(BTreeMap<Mode, Vec<f64>>),
    /// Synthetic fixture coordinates; only reachable under [`TargetReadoutPolicy::AllowSyntheticFixtures`].
    SyntheticFixture,
}

impl TargetSource {
    /// Resolve once at the boundary; invalid production combinations fail closed here.
    pub fn resolve(
        spec: &CompileCartridgeInputSpec,
        target_policy: TargetReadoutPolicy,
        input_json: &Path,
    ) -> Result<Self> {
        let Some(geometry) = spec.compiler_weight_geometry.clone() else {
            return match spec.mode_target_vectors.clone() {
                Some(vectors) if !vectors.is_empty() => Ok(Self::ExplicitVectors(vectors)),
                _ if target_policy.allows_synthetic() => Ok(Self::SyntheticFixture),
                _ => bail!(
                    "Production compile requires `compiler_weight_geometry` or explicit `mode_target_vectors` in {input_json:?}"
                ),
            };
        };
        let mut mode_targets = geometry
            .derive_mode_readout_targets()
            .context("failed to derive natural BPE mode readout targets")?;
        let overrides_present = spec.mode_target_vectors.is_some();
        if let Some(ref ov) = spec.mode_target_vectors {
            for (&mode, v) in ov {
                mode_targets.insert(mode, v.clone());
            }
        }
        Ok(Self::Geometry {
            geometry: Box::new(geometry),
            mode_targets,
            overrides_present,
        })
    }

    #[must_use]
    pub fn geometry(&self) -> Option<&CompilerWeightGeometrySpec> {
        match self {
            Self::Geometry { geometry, .. } => Some(geometry.as_ref()),
            Self::ExplicitVectors(_) | Self::SyntheticFixture => None,
        }
    }

    #[must_use]
    pub const fn mode_targets(&self) -> Option<&BTreeMap<Mode, Vec<f64>>> {
        match self {
            Self::Geometry { mode_targets, .. } => Some(mode_targets),
            Self::ExplicitVectors(vectors) => Some(vectors),
            Self::SyntheticFixture => None,
        }
    }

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
