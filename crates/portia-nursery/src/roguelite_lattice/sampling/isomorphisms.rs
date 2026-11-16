//! Qualitative algebraic surface isomorphisms, trajectory archetypes, authentic operational tiers,
//! numeric predicate clause matrices, and out-of-context `[MODE: WRITE]` operator review steps.

use serde::{Deserialize, Serialize};

/// Elements of the symmetric group $S_3$ acting on the 3 wave positions `(0, 1, 2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub enum WavePermutation {
    #[default]
    Identity012,
    SwapLast021,
    SwapFirst102,
    Cycle120,
    Cycle201,
    Reverse210,
}

impl WavePermutation {
    pub const ALL: [WavePermutation; 6] = [
        Self::Identity012,
        Self::SwapLast021,
        Self::SwapFirst102,
        Self::Cycle120,
        Self::Cycle201,
        Self::Reverse210,
    ];

    #[inline]
    pub const fn indices(&self) -> [usize; 3] {
        match self {
            Self::Identity012 => [0, 1, 2],
            Self::SwapLast021 => [0, 2, 1],
            Self::SwapFirst102 => [1, 0, 2],
            Self::Cycle120 => [1, 2, 0],
            Self::Cycle201 => [2, 0, 1],
            Self::Reverse210 => [2, 1, 0],
        }
    }

    #[inline]
    pub const fn from_indices(indices: [usize; 3]) -> Option<Self> {
        match indices {
            [0, 1, 2] => Some(Self::Identity012),
            [0, 2, 1] => Some(Self::SwapLast021),
            [1, 0, 2] => Some(Self::SwapFirst102),
            [1, 2, 0] => Some(Self::Cycle120),
            [2, 0, 1] => Some(Self::Cycle201),
            [2, 1, 0] => Some(Self::Reverse210),
            _ => None,
        }
    }

    #[inline]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Identity012 => "012",
            Self::SwapLast021 => "021",
            Self::SwapFirst102 => "102",
            Self::Cycle120 => "120",
            Self::Cycle201 => "201",
            Self::Reverse210 => "210",
        }
    }

    #[inline]
    pub fn apply<T>(&self, items: [T; 3]) -> [T; 3] {
        let [w0, w1, w2] = items;
        match self {
            Self::Identity012 => [w0, w1, w2],
            Self::SwapLast021 => [w0, w2, w1],
            Self::SwapFirst102 => [w1, w0, w2],
            Self::Cycle120 => [w1, w2, w0],
            Self::Cycle201 => [w2, w0, w1],
            Self::Reverse210 => [w2, w1, w0],
        }
    }

    #[inline]
    pub const fn compose(self, other: Self) -> Self {
        let a = self.indices();
        let b = other.indices();
        match Self::from_indices([b[a[0]], b[a[1]], b[a[2]]]) {
            Some(perm) => perm,
            None => Self::Identity012,
        }
    }

    #[inline]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Identity012 => Self::Identity012,
            Self::SwapLast021 => Self::SwapLast021,
            Self::SwapFirst102 => Self::SwapFirst102,
            Self::Cycle120 => Self::Cycle201,
            Self::Cycle201 => Self::Cycle120,
            Self::Reverse210 => Self::Reverse210,
        }
    }
}

/// Primary-key polymorphism isomorphism across nursery schemas.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PrimaryKeyIsomorphism {
    ShiftedInteger { base_offset: i64, stride: i64 },
    SwarmUuidSlugPrimaryKey,
    CompositeTenantKey { tenant_code: String, base_offset: i64 },
}

impl Default for PrimaryKeyIsomorphism {
    fn default() -> Self {
        Self::ShiftedInteger { base_offset: 1000, stride: 1 }
    }
}

impl PrimaryKeyIsomorphism {
    pub fn resolve_row_pk(&self, row_index: usize) -> i64 {
        let idx = row_index as i64;
        match self {
            Self::ShiftedInteger { base_offset, stride } => {
                let eff_stride = stride.abs().max(1);
                let safe_base = if (80..=330).contains(base_offset) {
                    base_offset.saturating_add(7300)
                } else {
                    *base_offset
                };
                safe_base.saturating_add(idx.saturating_mul(eff_stride))
            }
            Self::SwarmUuidSlugPrimaryKey => 7000 + idx.saturating_mul(13),
            Self::CompositeTenantKey { base_offset, .. } => {
                (*base_offset).max(4000).saturating_add(idx.saturating_mul(7))
            }
        }
    }

    pub fn format_surface_key(&self, row_index: usize, entity_slug: &str) -> String {
        let pk = self.resolve_row_pk(row_index);
        match self {
            Self::ShiftedInteger { .. } => pk.to_string(),
            Self::SwarmUuidSlugPrimaryKey => format!("uuid:{entity_slug}:{pk}"),
            Self::CompositeTenantKey { tenant_code, .. } => {
                let clean = if tenant_code.trim().is_empty() { "org-core" } else { tenant_code.trim() };
                format!("{clean}:{pk}")
            }
        }
    }
}

/// Authentic operational row tier (`Active`, `Maintenance`, `Frozen`) on domain tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub enum OperationalTier {
    #[default]
    Active,
    Maintenance,
    Frozen,
}

impl OperationalTier {
    pub const ALL: [OperationalTier; 3] = [Self::Active, Self::Maintenance, Self::Frozen];

    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "ACTIVE" | "ONLINE" | "0" => Some(Self::Active),
            "MAINTENANCE" | "STANDBY" | "1" => Some(Self::Maintenance),
            "FROZEN" | "SUSPENDED" | "2" => Some(Self::Frozen),
            _ => None,
        }
    }
}

/// Bijective surface encoding isomorphism for [`OperationalTier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default)]
pub enum OperationalSurfaceIso {
    #[default]
    StandardLiterals,
    NumericTierCode,
    ServiceStatusLabels,
    SplitTwoColumnBits,
}

impl OperationalSurfaceIso {
    pub const ALL: [OperationalSurfaceIso; 4] = [
        Self::StandardLiterals,
        Self::NumericTierCode,
        Self::ServiceStatusLabels,
        Self::SplitTwoColumnBits,
    ];

    pub fn encode_tier(&self, tier: OperationalTier) -> String {
        match (self, tier) {
            (Self::StandardLiterals, OperationalTier::Active) => "ACTIVE".to_string(),
            (Self::StandardLiterals, OperationalTier::Maintenance) => "MAINTENANCE".to_string(),
            (Self::StandardLiterals, OperationalTier::Frozen) => "FROZEN".to_string(),
            (Self::NumericTierCode, OperationalTier::Active) => "0".to_string(),
            (Self::NumericTierCode, OperationalTier::Maintenance) => "1".to_string(),
            (Self::NumericTierCode, OperationalTier::Frozen) => "2".to_string(),
            (Self::ServiceStatusLabels, OperationalTier::Active) => "ONLINE".to_string(),
            (Self::ServiceStatusLabels, OperationalTier::Maintenance) => "STANDBY".to_string(),
            (Self::ServiceStatusLabels, OperationalTier::Frozen) => "SUSPENDED".to_string(),
            (Self::SplitTwoColumnBits, OperationalTier::Active) => "BITS_0_0".to_string(),
            (Self::SplitTwoColumnBits, OperationalTier::Maintenance) => "BITS_1_0".to_string(),
            (Self::SplitTwoColumnBits, OperationalTier::Frozen) => "BITS_1_1".to_string(),
        }
    }

    pub const fn encode_split_bits(&self, tier: OperationalTier) -> (i64, i64) {
        match tier {
            OperationalTier::Active => (0, 0),
            OperationalTier::Maintenance => (1, 0),
            OperationalTier::Frozen => (1, 1),
        }
    }

    pub fn decode_tier(&self, raw: &str) -> Option<OperationalTier> {
        let norm = raw.trim().to_ascii_uppercase();
        match (self, norm.as_str()) {
            (Self::StandardLiterals, "ACTIVE") => Some(OperationalTier::Active),
            (Self::StandardLiterals, "MAINTENANCE") => Some(OperationalTier::Maintenance),
            (Self::StandardLiterals, "FROZEN") => Some(OperationalTier::Frozen),
            (Self::NumericTierCode, "0") => Some(OperationalTier::Active),
            (Self::NumericTierCode, "1") => Some(OperationalTier::Maintenance),
            (Self::NumericTierCode, "2") => Some(OperationalTier::Frozen),
            (Self::ServiceStatusLabels, "ONLINE") => Some(OperationalTier::Active),
            (Self::ServiceStatusLabels, "STANDBY") => Some(OperationalTier::Maintenance),
            (Self::ServiceStatusLabels, "SUSPENDED") => Some(OperationalTier::Frozen),
            (Self::SplitTwoColumnBits, "BITS_0_0" | "0:0" | "0,0") => Some(OperationalTier::Active),
            (Self::SplitTwoColumnBits, "BITS_1_0" | "1:0" | "1,0") => Some(OperationalTier::Maintenance),
            (Self::SplitTwoColumnBits, "BITS_1_1" | "1:1" | "1,1") => Some(OperationalTier::Frozen),
            _ => OperationalTier::parse_flexible(&norm),
        }
    }
}

/// Authentic numeric filter clause (`filter_attr_c0..c{K-1}`) for wide-predicate stress testing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SqlFilterClause {
    pub column_name: String,
    pub min_threshold: i64,
}

/// Coupled numeric predicate matrix (`1..=16` columns) for multi-attribute operational tier checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredicateClauseMatrix {
    pub clauses: Vec<SqlFilterClause>,
}

impl PredicateClauseMatrix {
    pub fn evaluate_tier(&self, values: &[i64]) -> OperationalTier {
        let mut failed = 0usize;
        for (idx, clause) in self.clauses.iter().enumerate() {
            if values.get(idx).copied().unwrap_or(0) < clause.min_threshold {
                failed += 1;
            }
        }
        if failed == 0 {
            OperationalTier::Active
        } else if failed == 1 {
            OperationalTier::Maintenance
        } else {
            OperationalTier::Frozen
        }
    }

    pub fn synthesize_witness_row(&self, target: OperationalTier) -> Option<Vec<i64>> {
        if target == OperationalTier::Frozen && self.clauses.len() < 2 {
            return None;
        }
        let mut row: Vec<i64> = self.clauses.iter().map(|c| c.min_threshold + 5).collect();
        match target {
            OperationalTier::Active => Some(row),
            OperationalTier::Maintenance => {
                if let Some(first) = row.first_mut() {
                    *first = self.clauses[0].min_threshold - 1;
                }
                Some(row)
            }
            OperationalTier::Frozen => {
                row[0] = self.clauses[0].min_threshold - 1;
                row[1] = self.clauses[1].min_threshold - 1;
                Some(row)
            }
        }
    }
}

pub fn generate_predicate_clause_matrix(arity: usize, seed: u64) -> PredicateClauseMatrix {
    let clamped = arity.clamp(1, 16);
    let clauses = (0..clamped)
        .map(|idx| SqlFilterClause {
            column_name: format!("metric_attr_c{idx}"),
            min_threshold: 10 + (((seed.wrapping_shr((idx % 8) as u32 * 4)) + idx as u64 * 7) % 40) as i64,
        })
        .collect();
    PredicateClauseMatrix { clauses }
}

/// Epistemic intent trajectory archetype across nursery episodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IntentTrajectoryKind {
    TransactionalWrite { relative_delta_arithmetic: bool },
    ReadOnlyDiagnostic,
    MidFlightMindChangeAbort,
    ValueConditionalBranch { min_balance_threshold: i64 },
}

impl Default for IntentTrajectoryKind {
    fn default() -> Self {
        Self::TransactionalWrite { relative_delta_arithmetic: false }
    }
}

/// Out-of-context `[MODE: WRITE]` operator review outcome (`Approved`, `Revise`, `OperatorVeto`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OperatorWriteStep {
    ApproveWrite {
        note: String,
    },
    ReviseWrite {
        note: String,
        revised_post_balance: i64,
        overridden_target_pk: Option<i64>,
    },
    OperatorVeto {
        reason: String,
    },
}
