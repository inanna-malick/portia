//! Strongly-typed flight selectors, worker transport endpoints, cartridge mount requests,
//! deflation basis / sidecar output modes, patch salvage origins, and coalgebra yield policies
//! (`|Type| == |ValidStates|`, parsed once at CLI/wire doors).

use crate::coords::GlobalStep;
use crate::CoreProtocolError;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Mutually-exclusive source for `Visit-41` whitening / deflation basis vectors, making
/// simultaneous `(inline + local_path + cas_blob)` combinations unrepresentable.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum DeflationBasisSource {
    #[default]
    HistoryOnly,
    InlineVectors {
        vectors: Vec<Vec<f32>>,
    },
    LocalSafetensors {
        spec_sha16: String,
        path: PathBuf,
    },
    CasBlob {
        spec_sha16: String,
        blob_sha256: String,
    },
}

/// Mutually-exclusive sidecar `.safetensors` output destination, preventing remote HTTP runs
/// from writing unreachable pod-local paths instead of content-addressed `/blobs/{sha256}`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SidecarExportTarget {
    #[default]
    Disabled,
    LocalPath(PathBuf),
    CasBlob,
}

/// Parsed CLI/RPC cartridge selection (`--cartridge none` vs `--cartridge <path>` vs model default),
/// eliminating sentinel `"none"` `Path` checks inside interior functions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", content = "path", rename_all = "snake_case")]
pub enum CartridgeRequestSpec {
    #[default]
    AutoDefaultForModel,
    UnpatchedBase,
    ExplicitFile(PathBuf),
}

impl CartridgeRequestSpec {
    #[must_use]
    pub fn is_unpatched_sentinel(raw: &str) -> bool {
        matches!(raw.trim().to_ascii_lowercase().as_str(), "none" | "stock")
    }

    #[must_use]
    pub fn from_optional_cli_path(raw: Option<&Path>) -> Self {
        match raw {
            None => Self::AutoDefaultForModel,
            Some(p) => {
                if p.to_str().is_some_and(Self::is_unpatched_sentinel) {
                    Self::UnpatchedBase
                } else {
                    Self::ExplicitFile(p.to_path_buf())
                }
            }
        }
    }

    #[must_use]
    pub fn from_optional_str(raw: Option<&str>) -> Self {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None => Self::AutoDefaultForModel,
            Some(s) if Self::is_unpatched_sentinel(s) => Self::UnpatchedBase,
            Some(s) => Self::ExplicitFile(PathBuf::from(s)),
        }
    }

    /// Anchor any `ExplicitFile(rel)` against the client's `base_dir` (`cwd`) so RPC/worker wires
    /// never resolve relative cartridge paths against a long-lived daemon's working directory.
    pub fn anchor_client_path(self, base_dir: &Path) -> Result<Self, CoreProtocolError> {
        match self {
            Self::AutoDefaultForModel | Self::UnpatchedBase => Ok(self),
            Self::ExplicitFile(p) => {
                let canon =
                    crate::provenance::CanonicalClientPath::from_client_path_with_base(&p, base_dir)
                        .map_err(|e| CoreProtocolError::BoundaryViolation(e.to_string()))?;
                Ok(Self::ExplicitFile(canon.into_path_buf()))
            }
        }
    }

    /// Enforce that any `ExplicitFile` crossing an RPC boundary is already a [`crate::provenance::CanonicalClientPath`].
    pub fn require_wire_canonical(&self) -> Result<(), CoreProtocolError> {
        match self {
            Self::AutoDefaultForModel | Self::UnpatchedBase => Ok(()),
            Self::ExplicitFile(p) => crate::provenance::CanonicalClientPath::try_new(p.clone())
                .map(|_| ())
                .map_err(|e| CoreProtocolError::BoundaryViolation(e.to_string())),
        }
    }

    /// Render one external CLI argument. Prefix literal sentinel filenames to keep them files.
    #[must_use]
    pub fn cli_arg(&self) -> Option<std::ffi::OsString> {
        match self {
            Self::AutoDefaultForModel => None,
            Self::UnpatchedBase => Some("none".into()),
            Self::ExplicitFile(path) if path.to_str().is_some_and(Self::is_unpatched_sentinel) => {
                Some(Path::new(".").join(path).into_os_string())
            }
            Self::ExplicitFile(path) => Some(path.as_os_str().to_owned()),
        }
    }

    /// Read historic path/null selections in persisted flight and gym configurations.
    pub fn deserialize_persisted<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stored {
            Tagged(CartridgeRequestSpec),
            Legacy(Option<PathBuf>),
        }
        Ok(match Stored::deserialize(d)? {
            Stored::Tagged(request) => request,
            Stored::Legacy(path) => Self::from_optional_cli_path(path.as_deref()),
        })
    }

}

/// Total, single-axis worker transport specification parsed once from `(--worker-url, --worker-cmd)`,
/// rejecting simultaneous conflicting flags and normalizing HTTP-in-`--worker-cmd` at the CLI door.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "transport", content = "endpoint", rename_all = "snake_case")]
pub enum WorkerEndpointSpec {
    #[default]
    ManagedLocalStdio,
    CustomShellStdio(String),
    ResidentHttp(String),
}

impl WorkerEndpointSpec {
    pub fn try_from_cli(
        worker_url: Option<&str>,
        worker_cmd: Option<&str>,
    ) -> Result<Self, CoreProtocolError> {
        let url_clean = worker_url.map(str::trim).filter(|s| !s.is_empty());
        let cmd_clean = worker_cmd.map(str::trim).filter(|s| !s.is_empty());
        match (url_clean, cmd_clean) {
            (Some(_), Some(_)) => Err(CoreProtocolError::BoundaryViolation(
                "conflicting worker flags: pass either --worker-url or --worker-cmd, not both"
                    .to_string(),
            )),
            (Some(url), None) => {
                if !(url.starts_with("http://") || url.starts_with("https://")) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "--worker-url must start with http:// or https://, got {url:?}"
                    )));
                }
                Ok(Self::ResidentHttp(url.to_string()))
            }
            (None, Some(cmd)) => {
                if cmd.starts_with("http://") || cmd.starts_with("https://") {
                    Ok(Self::ResidentHttp(cmd.to_string()))
                } else {
                    Ok(Self::CustomShellStdio(cmd.to_string()))
                }
            }
            (None, None) => Ok(Self::ManagedLocalStdio),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_http(&self) -> bool {
        matches!(self, Self::ResidentHttp(_))
    }
}

/// Unambiguous turn coordinate selector for `portia-lab flight {turn, fork, deflate, xray}`,
/// separating monotonic `GlobalStep` (`4`, `t4`, `s4`) from actor-scoped `(actor_id, turn_id)` (`impl+a:t2`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum FlightTurnSelector {
    GlobalStep(GlobalStep),
    ActorTurn { actor_id: String, turn_index: u32 },
}

impl FromStr for FlightTurnSelector {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(
                "empty FlightTurnSelector".to_string(),
            ));
        }
        if let Some((left, right)) = trimmed.rsplit_once(':') {
            if left != "step" {
                let actor = left.trim();
                let digits = right.trim().strip_prefix('t').unwrap_or(right.trim());
                if !actor.is_empty() {
                    let idx = digits.parse::<u32>().map_err(|_| {
                        CoreProtocolError::BoundaryViolation(format!(
                            "invalid turn index in selector {raw:?}"
                        ))
                    })?;
                    return Ok(Self::ActorTurn {
                        actor_id: actor.to_string(),
                        turn_index: idx,
                    });
                }
            }
        }
        let digits = trimmed
            .strip_prefix("step:")
            .or_else(|| trimmed.strip_prefix('t'))
            .or_else(|| trimmed.strip_prefix('s'))
            .unwrap_or(trimmed);
        let step = digits.parse::<u32>().map_err(|_| {
            CoreProtocolError::BoundaryViolation(format!(
                "invalid FlightTurnSelector {raw:?}; expected <step>, t<step>, or <actor>:t<turn>"
            ))
        })?;
        Ok(Self::GlobalStep(GlobalStep::new(step)))
    }
}

impl fmt::Display for FlightTurnSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GlobalStep(s) => write!(f, "t{s}"),
            Self::ActorTurn {
                actor_id,
                turn_index,
            } => write!(f, "{actor_id}:t{turn_index}"),
        }
    }
}

/// Parsed `--at <bisect | tN | actor:tN>` selector for `portia-lab flight deflate`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "mode", content = "selector", rename_all = "snake_case")]
pub enum DeflateSelector {
    MilestoneBisect,
    ExplicitTurn(FlightTurnSelector),
}

impl FromStr for DeflateSelector {
    type Err = CoreProtocolError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        if raw.trim().eq_ignore_ascii_case("bisect") {
            Ok(Self::MilestoneBisect)
        } else {
            raw.parse::<FlightTurnSelector>().map(Self::ExplicitTurn)
        }
    }
}

impl fmt::Display for DeflateSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MilestoneBisect => f.write_str("bisect"),
            Self::ExplicitTurn(sel) => fmt::Display::fmt(sel, f),
        }
    }
}

/// Self-documenting outcome of resolving a [`DeflateSelector`] (replacing `(u32, Option<usize>)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "resolution", rename_all = "snake_case")]
pub enum DeflateTurnResolution {
    ExplicitTurn {
        step: GlobalStep,
    },
    BisectedFirstFailure {
        step: GlobalStep,
        probes_executed: usize,
    },
    BisectedTailFallback {
        step: GlobalStep,
        probes_executed: usize,
    },
}

impl DeflateTurnResolution {
    #[inline]
    #[must_use]
    pub const fn step(self) -> GlobalStep {
        match self {
            Self::ExplicitTurn { step }
            | Self::BisectedFirstFailure { step, .. }
            | Self::BisectedTailFallback { step, .. } => step,
        }
    }

    #[inline]
    #[must_use]
    pub const fn bisected_probes(self) -> Option<usize> {
        match self {
            Self::ExplicitTurn { .. } => None,
            Self::BisectedFirstFailure {
                probes_executed, ..
            }
            | Self::BisectedTailFallback {
                probes_executed, ..
            } => Some(probes_executed),
        }
    }
}

/// Explicit provenance of an exported unified Git patch, replacing `(Vec<u8>, bool)` tuples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "origin", rename_all = "snake_case")]
pub enum PatchExportOrigin {
    /// Clean finalized root `jj` `@` commit diffed against `base_git_rev`.
    FinalizedRootCommit,
    /// Uncommitted working-tree diff salvaged against `base_git_rev` index.
    WorkingTreeFallback,
}

impl PatchExportOrigin {
    #[inline]
    #[must_use]
    pub const fn salvaged_via_fallback(self) -> bool {
        !matches!(self, Self::FinalizedRootCommit)
    }
}

/// Complete exported workspace patch payload shared between host `portia-exo` and
/// `/opt/exo/bin/portia-exo-guest export-clean-patch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedWorkspacePatch {
    pub unified_diff: Vec<u8>,
    pub origin: PatchExportOrigin,
}

/// Three-valued post-execution turn-yield override in `EpisodeExecCont` (replacing `Option<bool>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PostExecYieldPolicy {
    #[default]
    ClassifyFromEnv,
    ForceYield,
    ForceContinue,
}
