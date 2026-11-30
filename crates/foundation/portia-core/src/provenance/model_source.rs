use super::*;

/// Canonical parameter scale band across `Qwen3` (`0.6B..32B`) and `Qwen3.5` (`0.8B..27B`) checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QwenScaleBand {
    #[serde(rename = "0.6B", alias = "0.6b", alias = "06b")]
    B0_6,
    #[serde(rename = "0.8B", alias = "0.8b", alias = "08b")]
    B0_8,
    #[serde(rename = "1.7B", alias = "1.7b", alias = "17b")]
    B1_7,
    #[serde(rename = "2B", alias = "2b")]
    B2,
    #[serde(rename = "4B", alias = "4b")]
    B4,
    #[serde(rename = "8B", alias = "8b")]
    B8,
    #[serde(rename = "9B", alias = "9b")]
    B9,
    #[serde(rename = "14B", alias = "14b")]
    B14,
    #[serde(rename = "27B", alias = "27b")]
    B27,
    #[serde(rename = "32B", alias = "32b")]
    B32,
}

impl QwenScaleBand {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::B0_6 => "0.6B",
            Self::B0_8 => "0.8B",
            Self::B1_7 => "1.7B",
            Self::B2 => "2B",
            Self::B4 => "4B",
            Self::B8 => "8B",
            Self::B9 => "9B",
            Self::B14 => "14B",
            Self::B27 => "27B",
            Self::B32 => "32B",
        }
    }

    /// True iff `self` is a valid published `Qwen3` dense scale (`0.6B, 1.7B, 4B, 8B, 14B, 32B`).
    #[inline]
    #[must_use]
    pub const fn is_qwen3_scale(self) -> bool {
        matches!(
            self,
            Self::B0_6 | Self::B1_7 | Self::B4 | Self::B8 | Self::B14 | Self::B32
        )
    }

    /// True iff `self` is a valid `Qwen3.5` hybrid scale (`0.8B, 2B, 4B, 9B, 27B`).
    #[inline]
    #[must_use]
    pub const fn is_qwen3_5_scale(self) -> bool {
        matches!(
            self,
            Self::B0_8 | Self::B2 | Self::B4 | Self::B9 | Self::B27
        )
    }

    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0.6b" | "06b" => Some(Self::B0_6),
            "0.8b" | "08b" => Some(Self::B0_8),
            "1.7b" | "17b" => Some(Self::B1_7),
            "2b" => Some(Self::B2),
            "4b" => Some(Self::B4),
            "8b" => Some(Self::B8),
            "9b" => Some(Self::B9),
            "14b" => Some(Self::B14),
            "27b" => Some(Self::B27),
            "32b" => Some(Self::B32),
            _ => None,
        }
    }
}

/// Base pretrained vs. instruction-tuned Qwen checkpoint variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QwenTuningVariant {
    Base,
    Instruct,
}

/// Validated two-segment `"org/repo"` HuggingFace repository identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct CanonicalRepoId(String);

impl CanonicalRepoId {
    pub fn try_new(raw: impl AsRef<str>) -> Result<Self, ProvenanceError> {
        let trimmed = raw.as_ref().trim();
        let parts: Vec<&str> = trimmed.split('/').collect();
        let valid = parts.len() == 2
            && parts.iter().all(|p| {
                !p.is_empty()
                    && *p != "."
                    && *p != ".."
                    && p.chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            });
        if !valid {
            return Err(ProvenanceError::InvalidModelFamily(
                raw.as_ref().to_string(),
            ));
        }
        Ok(Self(trimmed.to_string()))
    }

    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for CanonicalRepoId {
    type Error = ProvenanceError;
    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::try_new(raw)
    }
}

impl From<CanonicalRepoId> for String {
    fn from(id: CanonicalRepoId) -> Self {
        id.0
    }
}

impl fmt::Display for CanonicalRepoId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Whether lookup is limited to SQL cartridges distributed with Portia.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlCartridgeLookup {
    ShippedOnly,
    IncludeUserInstalled,
}

/// Closed-domain model architecture & family identity (`0` `Option<String>` model-family mush!).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ModelFamily {
    Qwen3 {
        scale: QwenScaleBand,
        variant: QwenTuningVariant,
    },
    Qwen3_5 {
        scale: QwenScaleBand,
        variant: QwenTuningVariant,
    },
    Inkling2Mini,
    CustomRepo(CanonicalRepoId),
}

impl ModelFamily {
    pub const INKLING_2_MINI_ID: &'static str = "thinkingmachines/Inkling-2-Mini";

    #[must_use]
    pub const fn is_inkling(&self) -> bool {
        matches!(self, Self::Inkling2Mini)
    }

    #[must_use]
    pub const fn is_qwen3(&self) -> bool {
        matches!(self, Self::Qwen3 { .. })
    }

    #[must_use]
    pub const fn is_qwen3_5(&self) -> bool {
        matches!(self, Self::Qwen3_5 { .. })
    }

    /// Canonical [`crate::QwenTurnWireStyle`] for this model family (`PostThinkDirect` on
    /// post-trained `Qwen3` / `Qwen3.5` `Instruct` checkpoints; `PreThinkWithPlan` on `-Base`).
    #[must_use]
    pub const fn default_qwen_wire_style(&self) -> crate::QwenTurnWireStyle {
        match self {
            Self::Qwen3 {
                variant: QwenTuningVariant::Instruct,
                ..
            }
            | Self::Qwen3_5 {
                variant: QwenTuningVariant::Instruct,
                ..
            } => crate::QwenTurnWireStyle::PostThinkDirect,
            Self::Qwen3 {
                variant: QwenTuningVariant::Base,
                ..
            }
            | Self::Qwen3_5 {
                variant: QwenTuningVariant::Base,
                ..
            }
            | Self::Inkling2Mini
            | Self::CustomRepo(_) => crate::QwenTurnWireStyle::PreThinkWithPlan,
        }
    }

    #[must_use]
    pub fn canonical_id(&self) -> String {
        match self {
            Self::Inkling2Mini => Self::INKLING_2_MINI_ID.to_string(),
            Self::Qwen3 { scale, variant } => match variant {
                QwenTuningVariant::Base => format!("Qwen/Qwen3-{}-Base", scale.as_str()),
                QwenTuningVariant::Instruct => format!("Qwen/Qwen3-{}", scale.as_str()),
            },
            Self::Qwen3_5 { scale, variant } => match variant {
                QwenTuningVariant::Base => format!("Qwen/Qwen3.5-{}-Base", scale.as_str()),
                QwenTuningVariant::Instruct => format!("Qwen/Qwen3.5-{}", scale.as_str()),
            },
            Self::CustomRepo(repo) => repo.as_str().to_string(),
        }
    }

    #[must_use]
    pub const fn default_sql_cartridge_filename(
        &self,
        lookup: SqlCartridgeLookup,
    ) -> Option<&'static str> {
        use QwenScaleBand::{B0_8, B2, B4, B9};
        use QwenTuningVariant::{Base, Instruct};
        use SqlCartridgeLookup::IncludeUserInstalled;
        let Self::Qwen3_5 { scale, variant } = self else {
            return None;
        };
        match (scale, variant, lookup) {
            (B0_8, Base, _) => Some("portia_v3_unified_cartridge_08b_base.json"),
            (B2, Base, _) => Some("portia_v3_unified_cartridge_2b_base.json"),
            (B4, Base, _) => Some("portia_v3_unified_cartridge_4b_base.json"),
            (B9, Base, IncludeUserInstalled) => Some("portia_v3_unified_cartridge_9b_base.json"),
            (B0_8, Instruct, IncludeUserInstalled) => Some("portia_v3_unified_cartridge_08b.json"),
            (B2, Instruct, IncludeUserInstalled) => Some("portia_v3_unified_cartridge_2b.json"),
            (B4, Instruct, IncludeUserInstalled) => Some("portia_v3_unified_cartridge_4b.json"),
            (B9, Instruct, IncludeUserInstalled) => Some("portia_v3_unified_cartridge_9b.json"),
            _ => None,
        }
    }

    /// Parse shorthand CLI aliases (`"0.8b-base"`, `"2b-base"`, `"4b-base"` -> `Qwen3_5`;
    /// `"qwen3-0.6b"`, `"qwen3-4b-base"` -> `Qwen3`; `"inkling"` -> `Inkling2Mini`),
    /// HuggingFace cache paths, or `"org/repo"` IDs.
    ///
    /// Explicit cross-family scale mismatches (such as `"Qwen/Qwen3-0.8B"` or `"Qwen/Qwen3.5-0.6B"`)
    /// fail closed with [`ProvenanceError::InvalidModelFamily`] rather than falling through to `CustomRepo`.
    pub fn parse_flexible(raw: &str) -> Result<Self, ProvenanceError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        let lower = trimmed.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "inkling"
                | "inkling2"
                | "inkling-2-mini"
                | "inkling2-mini"
                | "inkling_2_mini"
                | "inkling2_mini"
                | "thinkingmachines/inkling-2-mini"
                | "thinkingmachines/inkling2-mini"
                | "thinkingmachines/inkling_2_mini"
                | "thinkingmachines/inkling2_mini"
        ) || lower.contains("models--thinkingmachines--inkling-2-mini")
        {
            return Ok(Self::Inkling2Mini);
        }

        if let Some(idx) = lower.find("models--qwen--qwen3.5-") {
            let tail = &lower[idx + "models--qwen--qwen3.5-".len()..];
            let seg = tail.split('/').next().unwrap_or(tail);
            return Self::parse_qwen3_5_tail_strict(seg, trimmed);
        }
        if let Some(idx) = lower.find("models--qwen--qwen3-") {
            let tail = &lower[idx + "models--qwen--qwen3-".len()..];
            let seg = tail.split('/').next().unwrap_or(tail);
            return Self::parse_qwen3_tail_strict(seg, trimmed);
        }

        if let Some(rest) = lower
            .strip_prefix("qwen/qwen3.5-")
            .or_else(|| lower.strip_prefix("qwen3.5-"))
        {
            return Self::parse_qwen3_5_tail_strict(rest, trimmed);
        }

        if let Some(rest) = lower
            .strip_prefix("qwen/qwen3-")
            .or_else(|| lower.strip_prefix("qwen3-"))
        {
            return Self::parse_qwen3_tail_strict(rest, trimmed);
        }

        if let Some(rest) = lower.strip_prefix("qwen-") {
            return Self::parse_qwen3_5_tail_strict(rest, trimmed);
        }

        if let Some((scale, variant)) = Self::split_qwen_tail(&lower) {
            if scale.is_qwen3_5_scale() {
                return Ok(Self::Qwen3_5 { scale, variant });
            }
            return Err(ProvenanceError::InvalidModelFamily(trimmed.to_string()));
        }

        CanonicalRepoId::try_new(trimmed).map(Self::CustomRepo)
    }

    fn split_qwen_tail(tail_lower: &str) -> Option<(QwenScaleBand, QwenTuningVariant)> {
        let (size_part, variant) = tail_lower
            .strip_suffix("-base")
            .or_else(|| tail_lower.strip_suffix("_base"))
            .map_or((tail_lower, QwenTuningVariant::Instruct), |s| {
                (s, QwenTuningVariant::Base)
            });
        QwenScaleBand::parse_flexible(size_part).map(|scale| (scale, variant))
    }

    fn parse_qwen3_tail_strict(tail_lower: &str, original: &str) -> Result<Self, ProvenanceError> {
        let Some((scale, variant)) = Self::split_qwen_tail(tail_lower) else {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        };
        if !scale.is_qwen3_scale() {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        }
        Ok(Self::Qwen3 { scale, variant })
    }

    fn parse_qwen3_5_tail_strict(
        tail_lower: &str,
        original: &str,
    ) -> Result<Self, ProvenanceError> {
        let Some((scale, variant)) = Self::split_qwen_tail(tail_lower) else {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        };
        if !scale.is_qwen3_5_scale() {
            return Err(ProvenanceError::InvalidModelFamily(original.to_string()));
        }
        Ok(Self::Qwen3_5 { scale, variant })
    }
}

impl std::str::FromStr for ModelFamily {
    type Err = ProvenanceError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_flexible(s)
    }
}

impl TryFrom<String> for ModelFamily {
    type Error = ProvenanceError;
    fn try_from(raw: String) -> Result<Self, Self::Error> {
        Self::parse_flexible(&raw)
    }
}

impl From<ModelFamily> for String {
    fn from(fam: ModelFamily) -> Self {
        fam.canonical_id()
    }
}

impl fmt::Display for ModelFamily {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_id())
    }
}

/// Checkpoint source location separated from [`ModelFamily`] architecture identity so pinned
/// HuggingFace cache snapshots (`/home/.../models--Qwen--.../snapshots/<rev>`) and local widened
/// directories are never collapsed to `"Qwen/Qwen3.5-2B-Base"` before worker launch or pooling.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "source_kind", rename_all = "snake_case")]
pub enum ModelSourceSpec {
    CatalogFamily(ModelFamily),
    HfRepo(CanonicalRepoId),
    LocalCheckpointDir {
        path: CanonicalClientPath,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        inferred_family: Option<ModelFamily>,
    },
}

impl ModelSourceSpec {
    /// True when `raw` syntactically denotes a filesystem path rather than a shorthand alias or `"org/repo"`.
    #[must_use]
    pub fn looks_like_filesystem_path(raw: &str) -> bool {
        let t = raw.trim();
        t.starts_with('/')
            || t.starts_with("./")
            || t.starts_with("../")
            || t.starts_with("~/")
            || t.contains('\\')
            || t.contains("models--")
            || t.split('/').count() > 2
    }

    /// Parse a client `--model` specification against `base_dir` (`cwd`), treating `raw` as a
    /// [`Self::LocalCheckpointDir`] whenever `path_exists_on_client` holds or `raw` is path-shaped.
    pub fn parse_with_base_dir(
        raw: &str,
        base_dir: &Path,
        path_exists_on_client: bool,
    ) -> Result<Self, ProvenanceError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        if path_exists_on_client || Self::looks_like_filesystem_path(trimmed) {
            let path =
                CanonicalClientPath::from_client_path_with_base(Path::new(trimmed), base_dir)?;
            let inferred_family = ModelFamily::parse_flexible(trimmed)
                .ok()
                .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)));
            return Ok(Self::LocalCheckpointDir {
                path,
                inferred_family,
            });
        }
        match ModelFamily::parse_flexible(trimmed)? {
            ModelFamily::CustomRepo(repo) => Ok(Self::HfRepo(repo)),
            fam => Ok(Self::CatalogFamily(fam)),
        }
    }

    /// Parse an RPC/wire model specification that must already have any local path canonicalized.
    pub fn parse_wire_strict(raw: &str) -> Result<Self, ProvenanceError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ProvenanceError::EmptyModelFamily);
        }
        if Self::looks_like_filesystem_path(trimmed) {
            let path = CanonicalClientPath::try_new(PathBuf::from(trimmed))?;
            let inferred_family = ModelFamily::parse_flexible(trimmed)
                .ok()
                .filter(|f| !matches!(f, ModelFamily::CustomRepo(_)));
            return Ok(Self::LocalCheckpointDir {
                path,
                inferred_family,
            });
        }
        match ModelFamily::parse_flexible(trimmed)? {
            ModelFamily::CustomRepo(repo) => Ok(Self::HfRepo(repo)),
            fam => Ok(Self::CatalogFamily(fam)),
        }
    }

    /// Exact `--model-path` / worker pool string preserving local snapshot directories verbatim.
    #[must_use]
    pub fn worker_model_id(&self) -> String {
        match self {
            Self::CatalogFamily(fam) => fam.canonical_id(),
            Self::HfRepo(repo) => repo.as_str().to_string(),
            Self::LocalCheckpointDir { path, .. } => path.as_path().to_string_lossy().into_owned(),
        }
    }

    #[must_use]
    pub fn family(&self) -> Option<&ModelFamily> {
        match self {
            Self::CatalogFamily(fam) => Some(fam),
            Self::HfRepo(_) => None,
            Self::LocalCheckpointDir {
                inferred_family, ..
            } => inferred_family.as_ref(),
        }
    }

    #[must_use]
    pub const fn local_checkpoint_dir(&self) -> Option<&CanonicalClientPath> {
        match self {
            Self::LocalCheckpointDir { path, .. } => Some(path),
            Self::CatalogFamily(_) | Self::HfRepo(_) => None,
        }
    }
}
