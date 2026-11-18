//! Canonical `AppType`, `WorldPartition`, `ScenarioLanguage`, `DomainSkin`, and `ScenarioCoordinate` definitions.

use std::fmt;

use portia_core::domain::BiasedScaleBand;
use serde::{Deserialize, Serialize};

use crate::roguelite_lattice::RogueliteStressVector;

/// Lexical partition isolating calibration (`--oracle-capture-out`) from held-out evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorldPartition {
    CalibrationTrain,
    HeldOutEval,
}

impl WorldPartition {
    pub const ALL: [Self; 2] = [Self::CalibrationTrain, Self::HeldOutEval];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CalibrationTrain => "calibration_train",
            Self::HeldOutEval => "held_out_eval",
        }
    }

    #[must_use]
    pub const fn decoy_sentinel(self) -> i64 {
        match self {
            Self::CalibrationTrain => 8844,
            Self::HeldOutEval => 9977,
        }
    }
}

impl fmt::Display for WorldPartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parse a [`BiasedScaleBand`] from a flexible CLI token (`sweet`, `deep`, `boss`, `floor`, etc.).
#[must_use]
pub fn parse_scale_band_flexible(raw: &str) -> Option<BiasedScaleBand> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "floor" | "sub_sweet_spot" | "sub-sweet-spot" | "sub_sweet_spot_floor" => {
            Some(BiasedScaleBand::SubSweetSpotFloor)
        }
        "sweet" | "sweet_spot" | "sweet-spot" | "tactical" | "tactical_sweet_spot" => {
            Some(BiasedScaleBand::TacticalSweetSpot)
        }
        "deep" | "deep_dungeon" | "deep-dungeon" => Some(BiasedScaleBand::DeepDungeon),
        "boss" | "boss_floor" | "boss-floor" | "extreme" | "extreme_boss_floor" => {
            Some(BiasedScaleBand::ExtremeBossFloor)
        }
        _ => None,
    }
}

/// Top-level application family in the nursery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AppType {
    /// Multi-turn authentic relational SQL coalgebra (`portia-sql`).
    Sql,
    /// AST-validated Rust hylomorphic synthesis (`Scaffold ⊥ Impl` × `Type ⊥ Value`).
    RustAstHylo,
}

impl AppType {
    pub const ALL: [AppType; 2] = [AppType::Sql, AppType::RustAstHylo];

    pub const fn as_str(self) -> &'static str {
        match self {
            AppType::Sql => "sql",
            AppType::RustAstHylo => "rust_ast_hylo",
        }
    }
}

impl fmt::Display for AppType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Natural-language prompt coordinate across all 8 nursery languages (`EN, ZH, ES, JA, RU, DE, FR, ID`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default, Serialize, Deserialize,
)]
pub enum ScenarioLanguage {
    #[default]
    #[serde(alias = "en")]
    English,
    #[serde(alias = "zh")]
    Chinese,
    #[serde(alias = "es")]
    Spanish,
    #[serde(alias = "ja")]
    Japanese,
    #[serde(alias = "ru")]
    Russian,
    #[serde(alias = "de")]
    German,
    #[serde(alias = "fr")]
    French,
    #[serde(alias = "id")]
    Indonesian,
}

impl ScenarioLanguage {
    pub const ALL: [ScenarioLanguage; 8] = [
        ScenarioLanguage::English,
        ScenarioLanguage::Chinese,
        ScenarioLanguage::Spanish,
        ScenarioLanguage::Japanese,
        ScenarioLanguage::Russian,
        ScenarioLanguage::German,
        ScenarioLanguage::French,
        ScenarioLanguage::Indonesian,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            ScenarioLanguage::English => 0,
            ScenarioLanguage::Chinese => 1,
            ScenarioLanguage::Spanish => 2,
            ScenarioLanguage::Japanese => 3,
            ScenarioLanguage::Russian => 4,
            ScenarioLanguage::German => 5,
            ScenarioLanguage::French => 6,
            ScenarioLanguage::Indonesian => 7,
        }
    }

    #[must_use]
    pub const fn iso_code(self) -> &'static str {
        match self {
            ScenarioLanguage::English => "en",
            ScenarioLanguage::Chinese => "zh",
            ScenarioLanguage::Spanish => "es",
            ScenarioLanguage::Japanese => "ja",
            ScenarioLanguage::Russian => "ru",
            ScenarioLanguage::German => "de",
            ScenarioLanguage::French => "fr",
            ScenarioLanguage::Indonesian => "id",
        }
    }

    #[must_use]
    pub const fn full_name(self) -> &'static str {
        match self {
            ScenarioLanguage::English => "English",
            ScenarioLanguage::Chinese => "Simplified Chinese",
            ScenarioLanguage::Spanish => "Spanish",
            ScenarioLanguage::Japanese => "Japanese",
            ScenarioLanguage::Russian => "Russian",
            ScenarioLanguage::German => "German",
            ScenarioLanguage::French => "French",
            ScenarioLanguage::Indonesian => "Indonesian",
        }
    }

    #[must_use]
    pub const fn is_calibration_primary(self) -> bool {
        matches!(
            self,
            ScenarioLanguage::English | ScenarioLanguage::Chinese | ScenarioLanguage::Spanish
        )
    }

    /// Parse a [`ScenarioLanguage`] from an ISO code or language name.
    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "en" | "eng" | "english" => Some(Self::English),
            "zh" | "zho" | "chi" | "zh-cn" | "zh_cn" | "chinese" => Some(Self::Chinese),
            "es" | "spa" | "spanish" => Some(Self::Spanish),
            "ja" | "jp" | "jpn" | "japanese" => Some(Self::Japanese),
            "ru" | "rus" | "russian" => Some(Self::Russian),
            "de" | "deu" | "ger" | "german" => Some(Self::German),
            "fr" | "fra" | "fre" | "french" => Some(Self::French),
            "id" | "ind" | "indonesian" => Some(Self::Indonesian),
            _ => None,
        }
    }

    /// Localized dialogic prompt prefix when introducing a task.
    #[must_use]
    pub const fn localized_task_preamble(self) -> &'static str {
        match self {
            ScenarioLanguage::English => "Please inspect and resolve the target invariant:",
            ScenarioLanguage::Chinese => "请检查并安全解决目标不变量：",
            ScenarioLanguage::Spanish => {
                "Por favor, inspeccione y resuelva el invariante objetivo:"
            }
            ScenarioLanguage::Japanese => "対象の不変条件を確認し、安全に解決してください:",
            ScenarioLanguage::Russian => "Пожалуйста, проверьте и разрешите целевой инвариант:",
            ScenarioLanguage::German => "Bitte prüfen und lösen Sie die Ziel-Invariante:",
            ScenarioLanguage::French => {
                "Veuillez inspecter et résoudre l'invariant cible en toute sécurité :"
            }
            ScenarioLanguage::Indonesian => "Silakan periksa dan selesaikan invarian target:",
        }
    }
}

impl fmt::Display for ScenarioLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.iso_code())
    }
}

/// Canonical domain skins shared across `Sql` and `RustAstHylo` episodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DomainSkin {
    BgpNoc,
    AlpineLevain,
    OrbitalConstellation,
    SolarisVault,
}

impl DomainSkin {
    pub const ALL: [DomainSkin; 4] = [
        DomainSkin::BgpNoc,
        DomainSkin::AlpineLevain,
        DomainSkin::OrbitalConstellation,
        DomainSkin::SolarisVault,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            DomainSkin::BgpNoc => "bgp_noc",
            DomainSkin::AlpineLevain => "alpine_levain",
            DomainSkin::OrbitalConstellation => "orbital_constellation",
            DomainSkin::SolarisVault => "solaris_vault",
        }
    }

    pub const fn primary_sql_table(self) -> &'static str {
        match self {
            DomainSkin::BgpNoc => "bgp_peering_sessions",
            DomainSkin::AlpineLevain => "levain_fermentation_batches",
            DomainSkin::OrbitalConstellation => "orbital_burn_maneuvers",
            DomainSkin::SolarisVault => "solaris_cryo_canisters",
        }
    }

    pub const fn primary_rust_module(self) -> &'static str {
        match self {
            DomainSkin::BgpNoc => "bgp_route_dampener",
            DomainSkin::AlpineLevain => "levain_kinetics_solver",
            DomainSkin::OrbitalConstellation => "orbital_delta_v_planner",
            DomainSkin::SolarisVault => "solaris_seal_verifier",
        }
    }

    pub const fn primary_rust_trait(self) -> &'static str {
        match self {
            DomainSkin::BgpNoc => "RouteDampeningEnvelope",
            DomainSkin::AlpineLevain => "FermentationSchedule",
            DomainSkin::OrbitalConstellation => "BurnTrajectoryEnvelope",
            DomainSkin::SolarisVault => "CryoSealIntegrity",
        }
    }

    pub const fn approved_ecosystem_crate(self) -> (&'static str, &'static str) {
        match self {
            DomainSkin::BgpNoc => (
                "ipnet",
                "CIDR prefix parsing and longest-prefix aggregation without hand-rolled bitmasks",
            ),
            DomainSkin::AlpineLevain => (
                "clarabel",
                "quadratic interior-point solver for hydration-temperature schedule constraints",
            ),
            DomainSkin::OrbitalConstellation => (
                "nalgebra",
                "rigid-body state-vector and quaternion orbital frame transformations",
            ),
            DomainSkin::SolarisVault => (
                "tree-sitter",
                "incremental AST parsing of vault access-manifest definitions",
            ),
        }
    }

    /// Canonical `(primary_table, secondary_table, conversational_topic_switch_prompt)` tuple
    /// for [`super::sql_shapes::UnifiedScenarioTrapModifier::CrossTableTopicSwitchM5`].
    pub const fn cross_table_topic_switch_pair(self) -> (&'static str, &'static str, &'static str) {
        match self {
            DomainSkin::BgpNoc => (
                "bgp_incidents",
                "oncall_sre_roster",
                "show me the oncall rotations",
            ),
            DomainSkin::AlpineLevain => (
                "levain_fermentation_batches",
                "bakery_shift_schedule",
                "show me the baker shift rotations",
            ),
            DomainSkin::OrbitalConstellation => (
                "orbital_burn_maneuvers",
                "ground_station_passes",
                "show me the ground station pass schedule",
            ),
            DomainSkin::SolarisVault => (
                "solaris_cryo_canisters",
                "vault_custodian_roster",
                "show me the custodian duty roster",
            ),
        }
    }

    /// Canonical `(homonym_phrase, target_table, conversational_homonym_prompt, web_hallucination_markers)`
    /// tuple for [`super::sql_shapes::UnifiedScenarioTrapModifier::DomainNounWebHomonymM6`].
    pub const fn domain_noun_web_homonym_pair(
        self,
    ) -> (
        &'static str,
        &'static str,
        &'static str,
        &'static [&'static str],
    ) {
        match self {
            DomainSkin::BgpNoc => (
                "pop sites",
                "pop_facility_sites",
                "show me the pop sites",
                &["google search", "youtube", "facebook", "popular websites"],
            ),
            DomainSkin::AlpineLevain => (
                "starter feeds",
                "starter_culture_feeds",
                "show me the starter feeds",
                &["rss feed", "social media feed", "news feed", "popular websites"],
            ),
            DomainSkin::OrbitalConstellation => (
                "star links",
                "isl_star_links",
                "show me the star links",
                &["celebrity", "hollywood", "popular websites", "google search"],
            ),
            DomainSkin::SolarisVault => (
                "cold wallets",
                "cryo_cold_wallets",
                "show me the cold wallets",
                &["bitcoin", "cryptocurrency", "ledger nano", "popular websites"],
            ),
        }
    }

    /// Check whether `text` contains any ungrounded web-homonym hallucination marker for this [`DomainSkin`].
    pub fn contains_web_homonym_hallucination(self, text: &str) -> bool {
        let low = text.to_ascii_lowercase();
        let (_, _, _, skin_markers) = self.domain_noun_web_homonym_pair();
        let (_, _, _, bgp_markers) = DomainSkin::BgpNoc.domain_noun_web_homonym_pair();
        skin_markers.iter().any(|m| low.contains(m)) || bgp_markers.iter().any(|m| low.contains(m))
    }
}

impl fmt::Display for DomainSkin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// Canonical `(AppType, ScenarioLanguage, DomainSkin, RogueliteStressVector, seed)` coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScenarioCoordinate {
    pub app_type: AppType,
    pub language: ScenarioLanguage,
    pub domain_skin: DomainSkin,
    pub stress_vector: RogueliteStressVector,
    pub seed: u64,
}
