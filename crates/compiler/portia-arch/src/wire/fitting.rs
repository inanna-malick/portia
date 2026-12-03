//! Deployment-independent record of the exact fitting request, captured worlds and executable.
mod native_origin;
mod selection;
pub use native_origin::NativeOrigin;
pub use selection::{AutomaticProducer, RapidSelectionReceipt};
use crate::error::V2CompilerError;
use portia_core::provenance::is_valid_sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompilationMode {
    WindTunnelRapid,
    ReleaseSealed,
}

/// Producer-assigned, domain-separated IDs of physical worlds. Counterfactual arms share one ID.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldFolds {
    pub fit: BTreeSet<String>,
    pub guard: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitOmission {
    OperatorDisabled,
    NoFitPositive,
    NoFitNegative,
    NoGuardPositive,
    NoGuardNegative,
    InsufficientSupport {
        fit_histories: usize,
        fit_worlds: usize,
        guard_histories: usize,
        guard_worlds: usize,
    },
    MissingMeasurements,
    DegenerateReadout,
    NoFitCompetitor,
    UpstreamUnavailable,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum FitDisposition {
    GrammarOnly { grammar_sha256: String },
    Fitted { worlds: WorldFolds },
    Omitted { reason: FitOmission },
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericalFitTransaction {
    pub request_sha256: String,
    pub response_sha256: String,
    pub coefficients_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompilationReceipt {
    /// Completed fit that was physically installed before measuring the overlay.
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub native_origin:Option<Box<NativeOrigin>>,
    pub mode: CompilationMode,
    pub plan_sha256: String,
    pub capture_sha256: String,
    /// Hash of normalized operator fit controls for a Rapid refit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_knobs_sha256: Option<String>,
    /// Explicit Rapid selectors and the physical producers included to satisfy them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rapid_selection: Option<RapidSelectionReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical: Option<NumericalFitTransaction>,
    pub executable_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interference: Option<crate::wire::stage_replay::StageInterferenceReport>,
    /// Rust-recomputed physical response of derived numerical operations, keyed by authored rule.
    #[serde(default,skip_serializing_if="BTreeMap::is_empty")]
    pub measurements: BTreeMap<String,BTreeMap<String,f64>>,
    pub required_packs: BTreeSet<String>,
    pub packs: BTreeMap<String, WorldFolds>,
    pub stages: BTreeMap<String, FitDisposition>,
}

impl CompilationReceipt {
    pub const fn mode(&self) -> CompilationMode {
        self.mode
    }

    pub fn worlds(&self) -> WorldFolds {
        let mut all = WorldFolds::default();
        for worlds in self.packs.values() {
            all.fit.extend(worlds.fit.iter().cloned());
            all.guard.extend(worlds.guard.iter().cloned());
        }
        all
    }

    pub fn validate(&self) -> Result<(), V2CompilerError> {
        let invalid = |reason: &str| V2CompilerError::InvalidConfig {
            context: "CompilationReceipt",
            reason: reason.to_owned(),
        };
        if [
            &self.plan_sha256,
            &self.capture_sha256,
            &self.executable_sha256,
        ]
        .iter()
        .any(|s| !is_valid_sha256_hex(s))
        {
            return Err(invalid(
                "malformed plan, capture, request, response, coefficient or executable digest",
            ));
        }
        if self.fit_knobs_sha256.as_ref().is_some_and(|sha|
            self.mode != CompilationMode::WindTunnelRapid || !is_valid_sha256_hex(sha))
        {
            return Err(invalid("fit controls require a Rapid receipt and a valid digest"));
        }
        let pure_grammar = self.stages.len() == 1
            && matches!(
                self.stages.values().next(),
                Some(FitDisposition::GrammarOnly { .. })
            );
        match &self.numerical {
            None if pure_grammar
                && self.mode == CompilationMode::ReleaseSealed
                && self.interference.is_none() => {}
            None if !pure_grammar && self.interference.as_ref().is_some_and(|p|p.executable_sha256==self.executable_sha256 && !p.stages.is_empty()) => {},
            Some(artifacts)
                if !pure_grammar
                    && [
                        &artifacts.request_sha256,
                        &artifacts.response_sha256,
                        &artifacts.coefficients_sha256,
                    ]
                    .into_iter()
                    .all(|sha| is_valid_sha256_hex(sha)) => {}
            _ => {
                return Err(invalid(
                    "numerical artifacts must match the actual compilation disposition",
                ))
            }
        }
        if let Some(prior)=&self.native_origin {
            prior.validate_for_overlay(&prior.installed_substrate_sha256,&prior.host,self)?;
        }
        if self.measurements.iter().any(|(k,m)|!matches!(self.stages.get(k),Some(FitDisposition::Fitted{..}))||m.is_empty()||m.values().any(|v|!v.is_finite())){
            return Err(invalid("physical measurement belongs to an absent stage or is nonfinite"));
        }
        if let Some(selection) = &self.rapid_selection {
            if self.mode != CompilationMode::WindTunnelRapid {
                return Err(invalid("only Rapid fits can carry operator ablations"));
            }
            let proof = self.interference.as_ref().ok_or_else(|| invalid("Rapid selectors require a measured physical schedule"))?;
            selection.validate(proof).map_err(invalid)?;
        }
        if let Some(proof) = &self.interference {
            if self.mode == CompilationMode::ReleaseSealed && !proof.omitted_groups.is_empty() {
                return Err(invalid("a sealed compilation requires the full physical stage schedule"));
            }
            proof
                .verify(&self.executable_sha256, &proof.allocation_sha256)
                .map_err(|msg| invalid(&msg))?;
        }
        Self::validate_coverage(self.mode, &self.required_packs, &self.packs, &self.stages)
    }

    pub fn validate_coverage(
        mode: CompilationMode,
        required_packs: &BTreeSet<String>,
        packs: &BTreeMap<String, WorldFolds>,
        stages: &BTreeMap<String, FitDisposition>,
    ) -> Result<(), V2CompilerError> {
        let invalid = |reason: &str| V2CompilerError::InvalidConfig {
            context: "CompilationReceipt",
            reason: reason.into(),
        };
        let mut all = WorldFolds::default();
        for (pack, worlds) in packs {
            all.fit.extend(worlds.fit.iter().cloned());
            all.guard.extend(worlds.guard.iter().cloned());
            if pack.is_empty() || worlds.fit.iter().chain(&worlds.guard).any(String::is_empty) {
                return Err(invalid("missing pack or physical world identity"));
            }
        }
        let pure_grammar = stages.len() == 1
            && matches!(
                stages.values().next(),
                Some(FitDisposition::GrammarOnly { .. })
            );
        if (!pure_grammar && all.fit.is_empty())
            || !all.fit.is_disjoint(&all.guard)
            || stages.is_empty()
        {
            return Err(invalid(
                "fit requires independently identified, disjoint physical folds and stages",
            ));
        }
        let sealed = mode == CompilationMode::ReleaseSealed;
        if sealed
            && !pure_grammar
            && (all.fit.len() < 12
                || all.guard.len() < 12
                || required_packs.is_empty()
                || required_packs.iter().any(|p| {
                    packs
                        .get(p)
                        .is_none_or(|w| w.fit.is_empty() || w.guard.is_empty())
                }))
        {
            return Err(invalid("release requires twelve distinct fit and twelve distinct guard worlds and both folds in each declared pack"));
        }
        let mut fitted = false;
        for (key, outcome) in stages {
            if key.is_empty() {
                return Err(invalid("empty stage key"));
            }
            match outcome {
                FitDisposition::GrammarOnly { grammar_sha256 } => {
                    if !pure_grammar
                        || !is_valid_sha256_hex(grammar_sha256)
                        || !packs.is_empty()
                        || !required_packs.is_empty()
                    {
                        return Err(invalid("grammar-only publication requires its authenticated grammar and zero tensor-fit claims"));
                    }
                    fitted = true;
                }
                FitDisposition::Fitted { worlds } => {
                    if worlds.fit.is_empty()
                        || !worlds.fit.is_subset(&all.fit)
                        || !worlds.guard.is_subset(&all.guard)
                        || (sealed && worlds.guard.is_empty())
                    {
                        return Err(invalid(
                            "stage evidence does not belong to its declared physical folds",
                        ));
                    }
                    fitted = true;
                }
                FitDisposition::Omitted { .. } if sealed => {
                    return Err(invalid("release cannot omit a declared stage"))
                }
                FitDisposition::Omitted { .. } => {}
            }
        }
        if !fitted {
            return Err(invalid("no inhabited stage to publish"));
        }
        Ok(())
    }
}
