use super::{invalid, InklingCompilerError, StageCapture};
use portia_arch::wire::fitting::CompilationMode;
use portia_core::{exo::ExoChannel, CartridgeBank, ExoRoleStance};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fmt, str::FromStr};

/// Exo channels with a staged plan bank on the Inkling wire.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
pub struct PlanChannel(ExoChannel);
impl PlanChannel {
    pub fn new(ch: ExoChannel) -> Option<Self> {
        match ch {
            ExoChannel::Fork
            | ExoChannel::Fold
            | ExoChannel::Rewind
            | ExoChannel::Commit
            | ExoChannel::MsgParent
            | ExoChannel::MsgSubagent => Some(Self(ch)),
            ExoChannel::Bash
            | ExoChannel::Respond
            | ExoChannel::Read
            | ExoChannel::Rg
            | ExoChannel::Edit
            | ExoChannel::Escalate
            | ExoChannel::Python => None,
        }
    }
}
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum InklingTarget {
    Role(ExoRoleStance),
    Plan(PlanChannel),
    Payload(ExoChannel),
    VocabIsa,
    QuietAlcoves,
    L23Antitilt,
}

impl InklingTarget {
    pub fn bank(self) -> Option<CartridgeBank> {
        match self {
            Self::Role(r) => Some(CartridgeBank::ExoRole(r)),
            Self::Plan(op) => Some(op.0.plan_bank()),
            Self::Payload(op) => Some(CartridgeBank::ExoPayload(op)),
            Self::VocabIsa | Self::QuietAlcoves | Self::L23Antitilt => None,
        }
    }
}
impl fmt::Display for InklingTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VocabIsa => f.write_str("VocabIsa"),
            Self::QuietAlcoves => f.write_str("QuietAlcoves"),
            Self::L23Antitilt => f.write_str("L23Antitilt"),
            Self::Role(r) => write!(f, "ExoRole:{}", r.as_str()),
            Self::Plan(op) => write!(f, "ExoPlan:{}", op.0.as_str()),
            Self::Payload(op) => write!(f, "ExoPayload:{}", op.as_str()),
        }
    }
}
impl From<InklingTarget> for String {
    fn from(v: InklingTarget) -> String {
        v.to_string()
    }
}
impl TryFrom<String> for InklingTarget {
    type Error = InklingCompilerError;
    fn try_from(v: String) -> Result<Self, Self::Error> {
        v.parse()
    }
}
impl FromStr for InklingTarget {
    type Err = InklingCompilerError;
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "VocabIsa" => return Ok(Self::VocabIsa),
            "QuietAlcoves" => return Ok(Self::QuietAlcoves),
            "L23Antitilt" => return Ok(Self::L23Antitilt),
            _ => {}
        }
        let (family, name) = raw
            .split_once(':')
            .or_else(|| raw.strip_suffix(')')?.split_once('('))
            .ok_or_else(|| invalid(format!("unknown Inkling target {raw:?}")))?;
        let op = ExoChannel::ALL.into_iter().find(|op| op.as_str() == name);
        match family {
            "ExoRole" => ExoRoleStance::from_label(name).map(Self::Role),
            "ExoPayload" => op.map(Self::Payload),
            "ExoPlan" => op.and_then(PlanChannel::new).map(Self::Plan),
            _ => None,
        }
        .ok_or_else(|| invalid(format!("unknown Inkling target {raw:?}")))
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct InklingFitKnobs {
    pub target_margin: f64,
    pub conformal_alpha: f64,
}
impl Default for InklingFitKnobs {
    fn default() -> Self {
        Self {
            target_margin: 0.5,
            conformal_alpha: crate::DEFAULT_CONFORMAL_ALPHA,
        }
    }
}

pub enum StageSelection {
    ReleaseSealed,
    WindTunnelRapid {
        enable: BTreeSet<InklingTarget>,
        disable: BTreeSet<InklingTarget>,
        knobs: Option<InklingFitKnobs>,
    },
}
impl StageSelection {
    pub fn mode(&self) -> CompilationMode {
        match self {
            Self::ReleaseSealed => CompilationMode::ReleaseSealed,
            Self::WindTunnelRapid { .. } => CompilationMode::WindTunnelRapid,
        }
    }
    pub fn knobs(&self) -> InklingFitKnobs {
        match self {
            Self::ReleaseSealed => InklingFitKnobs::default(),
            Self::WindTunnelRapid { knobs, .. } => knobs.unwrap_or_default(),
        }
    }
    pub(super) fn selected(
        &self,
        capture: &StageCapture,
    ) -> Result<BTreeSet<InklingTarget>, InklingCompilerError> {
        let all: BTreeSet<_> = capture.stages.iter().map(|s| s.target).collect();
        let Self::WindTunnelRapid {
            enable, disable, ..
        } = self
        else {
            return Ok(all);
        };
        if !enable.is_disjoint(disable) || !enable.is_subset(&all) || !disable.is_subset(&all) {
            return Err(invalid(
                "conflicting selectors or target absent from recipe",
            ));
        }
        let mut selected: BTreeSet<_> = if enable.is_empty() {
            all.difference(disable).copied().collect()
        } else {
            enable.clone()
        };
        loop {
            let prior = selected.len();
            for stage in &capture.stages {
                if selected.contains(&stage.target) {
                    let deps = capture.dependencies(stage);
                    if !deps.is_disjoint(disable) {
                        return Err(invalid(format!(
                            "{} depends on a disabled hard producer",
                            stage.target
                        )));
                    }
                    selected.extend(deps);
                }
            }
            if prior == selected.len() {
                break;
            }
        }
        Ok(selected)
    }
}
