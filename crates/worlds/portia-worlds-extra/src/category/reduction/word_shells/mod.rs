//! Parameterized `Luna` multilingual word-problem shell bank (`300` cached templates across `6`
//! languages × `5` rhetorical framings × `6` typed algebraic DAG shapes), strictly partitioned
//! across `CalibrationFit` (`200`) and `InternalDev` (`100`) with zero runtime I/O or subprocesses.
//!
//! Separates the pure algebraic skeleton (`PremiseDag` over `ReductionAlgebra::ExactRational` +
//! `ChoiceTape`-drawn `1`-digit `GSM8K` to `7`-digit `GSM-Hard` operands) from the natural-language
//! story skin (`{A}`, `{B}`, `{C}`, optional `{D}`, optional red-herring `{U}`), preserving the
//! prompt-free `StandardCategoryGrader` (`∀prompt` Free Theorem).

pub mod high_mag_shells;
pub mod instantiate;
pub mod lexicon_tables;
pub mod slots;
pub mod twins;
pub mod validate;

use std::fmt;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::category::tape::CategoryPartition;

pub use high_mag_shells::embedded_high_magnitude_word_shell_bank;
pub use instantiate::{
    instantiate_word_problem, instantiate_word_problem_with_shell,
    lower_word_problem_to_reduction_world, synthesize_reference_word_problem_observation,
};
pub use lexicon_tables::{CJK_NUMERAL_CHARACTERS, GSM8K_CLICHE_STEMS};
pub use slots::{
    arb_word_problem_instance, arb_word_problem_instance_in_band, draw_slot_values_for_shape,
    InstantiatedWordProblem,
};
pub use twins::{
    arb_word_shell_twin_pair, generate_word_shell_twin_from_tapes,
    generate_word_shell_twin_in_profile, generate_word_shell_twin_pair, WordShellTwinKind,
    WordShellTwinPair, WordShellTwinRecipe,
};
pub use validate::{validate_word_problem_shell, validate_word_problem_shell_bank};

pub const LUNA_WORD_SHELL_BANK_SCHEMA_VERSION: &str = "portia-luna-word-shells-v1";
pub const LUNA_WORD_SHELL_RENDERER_ID: &str = "portia-luna-word-shell-v1";

const EMBEDDED_LUNA_WORD_SHELLS_JSON: &str = include_str!("luna_word_shells_v1.json");

static EMBEDDED_WORD_SHELL_BANK: OnceLock<WordProblemShellBank> = OnceLock::new();

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WordShellError {
    #[error(
        "partition {partition} is forbidden in Luna word-problem shells (strictly CalibrationFit or InternalDev; InternalFresh is sealed)"
    )]
    ForbiddenPartition { partition: CategoryPartition },

    #[error("unsupported WordProblemShellBank schema_version {found:?} (expected {expected:?})")]
    UnsupportedSchemaVersion { expected: String, found: String },

    #[error("word-problem bank count mismatch: declared {declared}, found {actual}")]
    ShellCountMismatch { declared: usize, actual: usize },

    #[error("duplicate shell_id {shell_id:?} in word-problem bank")]
    DuplicateShellId { shell_id: String },

    #[error("duplicate normalized template on shell {shell_id:?}")]
    DuplicateTemplate { shell_id: String },

    #[error("shell {shell_id:?} failed structural/lexical validation: {detail}")]
    InvalidShell { shell_id: String, detail: String },

    #[error("cross-partition or reserved lexicon stem collision on {stem:?}: {detail}")]
    LexiconCollision { stem: String, detail: String },

    #[error("invalid slot values for {dag_shape:?} (has_distractor={has_distractor}): {detail}")]
    InvalidSlotValues {
        dag_shape: WordProblemDagShape,
        has_distractor: bool,
        detail: String,
    },

    #[error("no matching Luna word-problem shell for filter: {detail}")]
    NoMatchingShell { detail: String },

    #[error("failed parsing embedded Luna word-problem shell JSON: {detail}")]
    BankJsonParse { detail: String },
}

/// Six natural languages supported by the parameterized `Luna` word-problem bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordShellLanguage {
    En,
    Es,
    Fr,
    De,
    Ja,
    Zh,
}

impl WordShellLanguage {
    pub const ALL: [Self; 6] = [Self::En, Self::Es, Self::Fr, Self::De, Self::Ja, Self::Zh];

    #[must_use]
    pub const fn iso_code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Es => "es",
            Self::Fr => "fr",
            Self::De => "de",
            Self::Ja => "ja",
            Self::Zh => "zh",
        }
    }

    #[must_use]
    pub const fn full_name(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::Es => "Spanish",
            Self::Fr => "French",
            Self::De => "German",
            Self::Ja => "Japanese",
            Self::Zh => "Mandarin",
        }
    }
}

impl fmt::Display for WordShellLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.iso_code())
    }
}

/// Five rhetorical framings across which word-problem story skins vary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordProblemFraming {
    ConversationalChat,
    ShopkeeperLedger,
    CraftLabNotebook,
    ClassicSchoolProblem,
    NoisyNarrativeRedHerring,
}

impl WordProblemFraming {
    pub const ALL: [Self; 5] = [
        Self::ConversationalChat,
        Self::ShopkeeperLedger,
        Self::CraftLabNotebook,
        Self::ClassicSchoolProblem,
        Self::NoisyNarrativeRedHerring,
    ];

    pub const CLEAN_FRAMINGS: [Self; 4] = [
        Self::ConversationalChat,
        Self::ShopkeeperLedger,
        Self::CraftLabNotebook,
        Self::ClassicSchoolProblem,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::ConversationalChat => "conversational_chat",
            Self::ShopkeeperLedger => "shopkeeper_ledger",
            Self::CraftLabNotebook => "craft_lab_notebook",
            Self::ClassicSchoolProblem => "classic_school_problem",
            Self::NoisyNarrativeRedHerring => "noisy_narrative_red_herring",
        }
    }

    #[must_use]
    pub const fn requires_distractor(self) -> bool {
        matches!(self, Self::NoisyNarrativeRedHerring)
    }
}

impl fmt::Display for WordProblemFraming {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// Six typed algebraic computation DAG topologies decoupling arithmetic structure from prose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordProblemDagShape {
    /// `(A * B) + C`
    MulAdd,
    /// `(A * B) - C` with `A * B > C`
    MulSub,
    /// `(A * B) + (C * D)`
    TwoTermSum,
    /// `(A - B) * C` with `A > B`
    DiffMul,
    /// `((A * B) + C) / D` with exact integer quotient `((A * B) + C) % D == 0`
    MulAddDiv,
    /// `A - B - C` with `A > B + C`
    ChainSub,
}

impl WordProblemDagShape {
    pub const ALL: [Self; 6] = [
        Self::MulAdd,
        Self::MulSub,
        Self::TwoTermSum,
        Self::DiffMul,
        Self::MulAddDiv,
        Self::ChainSub,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::MulAdd => "mul_add",
            Self::MulSub => "mul_sub",
            Self::TwoTermSum => "two_term_sum",
            Self::DiffMul => "diff_mul",
            Self::MulAddDiv => "mul_add_div",
            Self::ChainSub => "chain_sub",
        }
    }

    #[must_use]
    pub const fn formula_str(self) -> &'static str {
        match self {
            Self::MulAdd => "(A * B) + C",
            Self::MulSub => "(A * B) - C",
            Self::TwoTermSum => "(A * B) + (C * D)",
            Self::DiffMul => "(A - B) * C",
            Self::MulAddDiv => "((A * B) + C) / D",
            Self::ChainSub => "A - B - C",
        }
    }

    #[must_use]
    pub const fn requires_slot_d(self) -> bool {
        matches!(self, Self::TwoTermSum | Self::MulAddDiv)
    }

    #[must_use]
    pub const fn required_core_slots(self) -> &'static [&'static str] {
        match self {
            Self::MulAdd | Self::MulSub | Self::DiffMul | Self::ChainSub => &["A", "B", "C"],
            Self::TwoTermSum | Self::MulAddDiv => &["A", "B", "C", "D"],
        }
    }

    /// Evaluate the exact integer result of this DAG shape using wider `i128` intermediates,
    /// returning `None` if `D` is missing/extra, any positivity invariant is violated, or
    /// `MulAddDiv` is not exact.
    #[must_use]
    pub fn evaluate_exact(self, a: i64, b: i64, c: i64, d: Option<i64>) -> Option<i64> {
        if a < 1 || b < 1 || c < 1 {
            return None;
        }
        if self.requires_slot_d() != d.is_some() {
            return None;
        }
        let ai = i128::from(a);
        let bi = i128::from(b);
        let ci = i128::from(c);

        let res: i128 = match self {
            Self::MulAdd => ai.checked_mul(bi)?.checked_add(ci)?,
            Self::MulSub => {
                let prod = ai.checked_mul(bi)?;
                if prod <= ci {
                    return None;
                }
                prod.checked_sub(ci)?
            }
            Self::TwoTermSum => {
                let dv = i128::from(d?);
                if dv < 1 {
                    return None;
                }
                let left = ai.checked_mul(bi)?;
                let right = ci.checked_mul(dv)?;
                left.checked_add(right)?
            }
            Self::DiffMul => {
                if ai <= bi {
                    return None;
                }
                ai.checked_sub(bi)?.checked_mul(ci)?
            }
            Self::MulAddDiv => {
                let dv = i128::from(d?);
                if dv < 1 {
                    return None;
                }
                let numer = ai.checked_mul(bi)?.checked_add(ci)?;
                if numer <= 0 || numer % dv != 0 {
                    return None;
                }
                numer / dv
            }
            Self::ChainSub => {
                let sum_bc = bi.checked_add(ci)?;
                if ai <= sum_bc {
                    return None;
                }
                ai.checked_sub(bi)?.checked_sub(ci)?
            }
        };
        i64::try_from(res).ok()
    }
}

impl fmt::Display for WordProblemDagShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

/// Operand magnitude regime spanning `1`-digit (`GSM8K`-scale) through `7`-digit (`GSM-Hard`-scale).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordProblemMagnitudeBand {
    Gsm8kOneDigit,
    Gsm8kTwoDigit,
    MidThreeDigit,
    MidFourDigit,
    GsmHardFiveDigit,
    GsmHardSixDigit,
    GsmHardSevenDigit,
}

impl WordProblemMagnitudeBand {
    pub const ALL: [Self; 7] = [
        Self::Gsm8kOneDigit,
        Self::Gsm8kTwoDigit,
        Self::MidThreeDigit,
        Self::MidFourDigit,
        Self::GsmHardFiveDigit,
        Self::GsmHardSixDigit,
        Self::GsmHardSevenDigit,
    ];

    pub const GSM8K_SMALL: [Self; 2] = [Self::Gsm8kOneDigit, Self::Gsm8kTwoDigit];

    pub const GSM_HARD_LARGE: [Self; 3] = [
        Self::GsmHardFiveDigit,
        Self::GsmHardSixDigit,
        Self::GsmHardSevenDigit,
    ];

    /// Whether this band lies in the `5..7`-digit `GSM-Hard` regime (`>= 10^4`) where realistic
    /// high-magnitude technical/scientific ontologies apply.
    #[must_use]
    pub const fn is_high_magnitude(self) -> bool {
        matches!(
            self,
            Self::GsmHardFiveDigit | Self::GsmHardSixDigit | Self::GsmHardSevenDigit
        )
    }

    #[must_use]
    pub const fn digit_count(self) -> u8 {
        match self {
            Self::Gsm8kOneDigit => 1,
            Self::Gsm8kTwoDigit => 2,
            Self::MidThreeDigit => 3,
            Self::MidFourDigit => 4,
            Self::GsmHardFiveDigit => 5,
            Self::GsmHardSixDigit => 6,
            Self::GsmHardSevenDigit => 7,
        }
    }

    /// Inclusive `(min, max)` bounds for plural-safe positive integer slots (`min >= 2`).
    #[must_use]
    pub const fn inclusive_bounds(self) -> (i64, i64) {
        match self {
            Self::Gsm8kOneDigit => (2, 9),
            Self::Gsm8kTwoDigit => (10, 99),
            Self::MidThreeDigit => (100, 999),
            Self::MidFourDigit => (1_000, 9_999),
            Self::GsmHardFiveDigit => (10_000, 99_999),
            Self::GsmHardSixDigit => (100_000, 999_999),
            Self::GsmHardSevenDigit => (1_000_000, 9_999_999),
        }
    }
}

/// CLI-selectable operand magnitude band profile for `Luna` word-problem exports, harvests, and
/// `InternalDev` evaluation (`--magnitude-band standard | gsm-hard | mixed`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordShellMagnitudeProfile {
    /// 1-2 digit `GSM8K`-scale operands (`Gsm8kOneDigit`, `Gsm8kTwoDigit`).
    Standard,
    /// 5-7 digit `GSM-Hard` operands (`GsmHardFiveDigit`, `GsmHardSixDigit`, `GsmHardSevenDigit`).
    GsmHard,
    /// Full 1..7 digit span including `MagnitudePanic` twins (`WordProblemMagnitudeBand::ALL`).
    #[default]
    Mixed,
}

impl WordShellMagnitudeProfile {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::GsmHard => "gsm-hard",
            Self::Mixed => "mixed",
        }
    }

    #[must_use]
    pub fn from_cli_slug(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "standard" | "gsm" | "gsm8k" => Some(Self::Standard),
            "gsm-hard" | "hard" => Some(Self::GsmHard),
            "mixed" | "all" => Some(Self::Mixed),
            _ => None,
        }
    }
}

impl fmt::Display for WordShellMagnitudeProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Concrete integer bindings for `{A}`, `{B}`, `{C}`, optional `{D}`, and optional distractor `{U}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct WordProblemSlotValues {
    pub a: i64,
    pub b: i64,
    pub c: i64,
    pub d: Option<i64>,
    pub u_distractor: Option<i64>,
}

impl WordProblemSlotValues {
    /// Return `true` if any two populated operand/distractor slots share the exact same integer
    /// (preventing identical-number inhibition twins such as `"1793815 ... 1793815"`).
    #[must_use]
    pub fn has_duplicate_operands(&self) -> bool {
        let mut active = [0i64; 5];
        active[0] = self.a;
        active[1] = self.b;
        active[2] = self.c;
        let mut len = 3usize;
        if let Some(dv) = self.d {
            active[len] = dv;
            len += 1;
        }
        if let Some(uv) = self.u_distractor {
            active[len] = uv;
            len += 1;
        }
        for i in 0..len {
            for j in (i + 1)..len {
                if active[i] == active[j] {
                    return true;
                }
            }
        }
        false
    }

    /// Validate positivity, pairwise slot distinctness, `{D}` / `{U}` presence, and exact DAG
    /// invariants, returning the exact integer solution when valid.
    pub fn validate_for(
        &self,
        dag_shape: WordProblemDagShape,
        has_distractor: bool,
    ) -> Result<i64, WordShellError> {
        if self.a < 2 || self.b < 2 || self.c < 2 {
            return Err(WordShellError::InvalidSlotValues {
                dag_shape,
                has_distractor,
                detail: format!(
                    "core slots A={}, B={}, C={} must all be >= 2 for plural-safe instantiation",
                    self.a, self.b, self.c
                ),
            });
        }
        if self.has_duplicate_operands() {
            return Err(WordShellError::InvalidSlotValues {
                dag_shape,
                has_distractor,
                detail: format!(
                    "duplicate operand slot values are forbidden: {:?}",
                    self
                ),
            });
        }
        if let Some(dv) = self.d {
            if dv < 2 {
                return Err(WordShellError::InvalidSlotValues {
                    dag_shape,
                    has_distractor,
                    detail: format!("slot D={dv} must be >= 2"),
                });
            }
        }
        if dag_shape.requires_slot_d() != self.d.is_some() {
            return Err(WordShellError::InvalidSlotValues {
                dag_shape,
                has_distractor,
                detail: format!(
                    "slot D presence ({:?}) mismatches {:?}",
                    self.d, dag_shape
                ),
            });
        }
        if has_distractor != self.u_distractor.is_some() {
            return Err(WordShellError::InvalidSlotValues {
                dag_shape,
                has_distractor,
                detail: format!(
                    "distractor U presence ({:?}) mismatches has_distractor={has_distractor}",
                    self.u_distractor
                ),
            });
        }
        if let Some(uv) = self.u_distractor {
            if uv < 2 {
                return Err(WordShellError::InvalidSlotValues {
                    dag_shape,
                    has_distractor,
                    detail: format!("distractor slot U={uv} must be >= 2"),
                });
            }
        }
        dag_shape
            .evaluate_exact(self.a, self.b, self.c, self.d)
            .ok_or_else(|| WordShellError::InvalidSlotValues {
                dag_shape,
                has_distractor,
                detail: format!(
                    "algebraic positivity or exact-division constraint violated for {:?}",
                    self
                ),
            })
    }
}

/// Single verified parameterized `Luna` word-problem shell.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordProblemShell {
    pub shell_id: String,
    pub partition: CategoryPartition,
    pub language: WordShellLanguage,
    pub framing: WordProblemFraming,
    pub dag_shape: WordProblemDagShape,
    pub has_distractor: bool,
    pub noun_triple: [String; 3],
    pub template: String,
}

impl WordProblemShell {
    /// Substitute `{A}`, `{B}`, `{C}`, optional `{D}`, and optional `{U}` with plain Arabic
    /// integer literals after verifying `slots` against `self.dag_shape` and `self.has_distractor`.
    pub fn render(&self, slots: &WordProblemSlotValues) -> Result<String, WordShellError> {
        let _ = slots.validate_for(self.dag_shape, self.has_distractor)?;
        let mut out = self
            .template
            .replace("{A}", &slots.a.to_string())
            .replace("{B}", &slots.b.to_string())
            .replace("{C}", &slots.c.to_string());
        if let Some(dv) = slots.d {
            out = out.replace("{D}", &dv.to_string());
        }
        if let Some(uv) = slots.u_distractor {
            out = out.replace("{U}", &uv.to_string());
        }
        Ok(out)
    }
}

/// Cached `300`-shell `Luna` multilingual word-problem bank (`200` `CalibrationFit` + `100` `InternalDev`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordProblemShellBank {
    pub schema_version: String,
    pub generator_model: String,
    pub total_shells: usize,
    pub shells: Vec<WordProblemShell>,
}

impl WordProblemShellBank {
    /// Parse and validate a `WordProblemShellBank` from raw JSON without performing I/O.
    pub fn from_json_str(raw: &str) -> Result<Self, WordShellError> {
        let bank: Self =
            serde_json::from_str(raw).map_err(|err| WordShellError::BankJsonParse {
                detail: err.to_string(),
            })?;
        validate_word_problem_shell_bank(&bank)?;
        Ok(bank)
    }

    /// Access the compile-time embedded, structurally validated `300`-shell `Luna` bank (`0` I/O).
    #[must_use]
    pub fn embedded() -> &'static Self {
        EMBEDDED_WORD_SHELL_BANK.get_or_init(|| {
            Self::from_json_str(EMBEDDED_LUNA_WORD_SHELLS_JSON)
                .expect("embedded luna_word_shells_v1.json must pass strict validation")
        })
    }

    /// Access the compile-time validated `360`-shell high-magnitude (`GSM-Hard` `10^4..10^7`)
    /// technical & scientific ontology bank (`datagrams`, `kilobytes`, `nanoseconds`, `microcents`,
    /// `photoelectrons`, `picoseconds`, `femtojoules`, `millicredits`, `terabits`, `millivolts`).
    #[must_use]
    pub fn embedded_high_magnitude() -> &'static Self {
        embedded_high_magnitude_word_shell_bank()
    }

    /// Select the scale-matched ontology bank for `band`: realistic technical/scientific telemetry
    /// shells on `5..7`-digit `GSM-Hard` bands, and physical workshop/ledger shells on `1..4`-digit bands.
    #[must_use]
    pub fn for_magnitude_band(band: WordProblemMagnitudeBand) -> &'static Self {
        if band.is_high_magnitude() {
            Self::embedded_high_magnitude()
        } else {
            Self::embedded()
        }
    }

    /// Return all shells belonging to `partition`, rejecting `InternalFresh` fail-closed.
    pub fn shells_for_partition(
        &self,
        partition: CategoryPartition,
    ) -> Result<Vec<&WordProblemShell>, WordShellError> {
        if !partition.permits_primary_fit_or_dev_render() {
            return Err(WordShellError::ForbiddenPartition { partition });
        }
        Ok(self
            .shells
            .iter()
            .filter(|s| s.partition == partition)
            .collect())
    }

    /// Filter shells by partition and optional `(language, framing, dag_shape, has_distractor)`.
    pub fn shells_matching(
        &self,
        partition: CategoryPartition,
        language: Option<WordShellLanguage>,
        framing: Option<WordProblemFraming>,
        dag_shape: Option<WordProblemDagShape>,
        has_distractor: Option<bool>,
    ) -> Result<Vec<&WordProblemShell>, WordShellError> {
        if !partition.permits_primary_fit_or_dev_render() {
            return Err(WordShellError::ForbiddenPartition { partition });
        }
        Ok(self
            .shells
            .iter()
            .filter(|s| {
                s.partition == partition
                    && language.is_none_or(|l| s.language == l)
                    && framing.is_none_or(|f| s.framing == f)
                    && dag_shape.is_none_or(|d| s.dag_shape == d)
                    && has_distractor.is_none_or(|hd| s.has_distractor == hd)
            })
            .collect())
    }

    #[must_use]
    pub fn shell_by_id(&self, shell_id: &str) -> Option<&WordProblemShell> {
        self.shells
            .iter()
            .find(|s| s.shell_id == shell_id)
            .or_else(|| {
                Self::embedded_high_magnitude()
                    .shells
                    .iter()
                    .find(|s| s.shell_id == shell_id)
            })
    }
}
