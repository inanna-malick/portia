//! Versioned, label-keyed `ChoiceTape` and strict three-way partition tags
//! (`CalibrationFit ⊥ InternalDev ⊥ InternalFresh`).

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const CATEGORY_TAPE_SCHEMA_VERSION: u32 = 2;
pub const CATEGORY_GENERATOR_VERSION: u32 = 1;

/// Three-way split firewall isolating circuit fitting (`CalibrationFit`), internal model
/// selection / diagnostics (`InternalDev`), and frozen evaluation (`InternalFresh`).
/// Category streams use their independent-author renderer on Fresh. Quantitative
/// streams hold out the domain vocabulary and conversion factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CategoryPartition {
    CalibrationFit,
    InternalDev,
    InternalFresh,
}

impl CategoryPartition {
    pub const ALL: [Self; 3] = [Self::CalibrationFit, Self::InternalDev, Self::InternalFresh];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CalibrationFit => "calibration_fit",
            Self::InternalDev => "internal_dev",
            Self::InternalFresh => "internal_fresh",
        }
    }

    /// Strict fitting firewall (`Astra B17`): only `CalibrationFit` is allowed in fitting banks.
    #[must_use]
    pub const fn is_allowed_for_fit(self) -> bool {
        matches!(self, Self::CalibrationFit)
    }

    /// Separate `InternalDev` predicate for internal development / model-selection evaluation banks.
    #[must_use]
    pub const fn is_allowed_for_dev_eval(self) -> bool {
        matches!(self, Self::InternalDev)
    }

    /// Primary `W4A` renderer & Rule-14 single-stage boundary (`CalibrationFit` or `InternalDev`,
    /// strictly excluding `InternalFresh`).
    #[must_use]
    pub const fn permits_primary_fit_or_dev_render(self) -> bool {
        matches!(self, Self::CalibrationFit | Self::InternalDev)
    }

    /// Fail-closed check: only `CalibrationFit` worlds may enter fitting or calibration exports.
    #[must_use]
    pub const fn permits_calibration_or_fit_export(self) -> bool {
        self.is_allowed_for_fit()
    }

    #[must_use]
    pub const fn domain_salt(self) -> u64 {
        match self {
            Self::CalibrationFit => 0xCA11_B4A7_1001_5EED,
            Self::InternalDev => 0xDE70_2202_88AA_CC11,
            Self::InternalFresh => 0xF4E5_3303_77BB_DD22,
        }
    }
}

impl fmt::Display for CategoryPartition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Top-level computational category identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CategoryDomainKind {
    Discourse,
    Reduction,
}

impl CategoryDomainKind {
    pub const ALL: [Self; 2] = [Self::Discourse, Self::Reduction];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discourse => "discourse",
            Self::Reduction => "reduction",
        }
    }

    #[must_use]
    pub const fn salt(self) -> u64 {
        match self {
            Self::Discourse => 0xD15C_005E_A11A_0001,
            Self::Reduction => 0x4ED0_C710_B22B_0002,
        }
    }
}

impl fmt::Display for CategoryDomainKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Partition-pinned latent root identity inherited by all twins and stage descendants.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LatentRootId {
    pub partition: CategoryPartition,
    pub domain: CategoryDomainKind,
    pub root_seed: u64,
    pub root_index: u64,
}

impl LatentRootId {
    #[must_use]
    pub const fn new(
        partition: CategoryPartition,
        domain: CategoryDomainKind,
        root_seed: u64,
        root_index: u64,
    ) -> Self {
        Self {
            partition,
            domain,
            root_seed,
            root_index,
        }
    }

    /// Domain-separated cryptographic SHA-256 root tape state (`Astra B17`), preventing linear/modular
    /// cross-partition `(seed_fit, seed_dev)` collisions such as `(0, 242703031592776516)`.
    #[must_use]
    pub fn root_digest_sha256(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"portia-choice-tape-v2\0");
        hasher.update(self.partition.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(self.domain.as_str().as_bytes());
        hasher.update(b"\0");
        hasher.update(self.root_seed.to_le_bytes());
        hasher.update(self.root_index.to_le_bytes());
        hasher.finalize().into()
    }

    #[must_use]
    pub fn mix_root_entropy(&self) -> u64 {
        let digest = self.root_digest_sha256();
        let mut first8 = [0u8; 8];
        first8.copy_from_slice(&digest[..8]);
        u64::from_le_bytes(first8)
    }
}

/// Shrinking phase tag recorded for every choice on a [`ChoiceTape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShrinkStage {
    FixedSemantic,
    Container,
    Leaf,
}

/// Declared finite domain bound for a recorded choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ChoiceDomain {
    Index { upper_exclusive: u64 },
    InclusiveRange { min: i64, max: i64 },
    Bool,
    PermutationSlot { remaining: u32 },
}

impl ChoiceDomain {
    #[must_use]
    pub fn clamp_value(self, raw: i64) -> i64 {
        match self {
            Self::Index { upper_exclusive } => {
                if upper_exclusive <= 1 {
                    0
                } else {
                    let max_idx = (upper_exclusive - 1).min(i64::MAX as u64) as i64;
                    raw.clamp(0, max_idx)
                }
            }
            Self::InclusiveRange { min, max } => {
                let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
                raw.clamp(lo, hi)
            }
            Self::Bool => i64::from(raw != 0),
            Self::PermutationSlot { remaining } => {
                if remaining <= 1 {
                    0
                } else {
                    raw.clamp(0, i64::from(remaining - 1))
                }
            }
        }
    }

    /// Baseline target toward which the two-phase shrinker simplifies values.
    #[must_use]
    pub const fn shrink_floor(self) -> i64 {
        match self {
            Self::Index { .. } | Self::Bool | Self::PermutationSlot { .. } => 0,
            Self::InclusiveRange { min, max } => {
                if min <= 0 && 0 <= max {
                    0
                } else if min > 0 {
                    min
                } else {
                    max
                }
            }
        }
    }
}

/// Single choice entry recorded during world generation or surface rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceRecord {
    pub node_path: String,
    pub occurrence: u32,
    pub stage: ShrinkStage,
    pub domain_bound: ChoiceDomain,
    pub chosen_value: i64,
}

impl ChoiceRecord {
    #[must_use]
    pub fn override_key(&self) -> String {
        ChoiceTape::canonical_override_key(&self.node_path, self.occurrence)
    }
}

/// Deterministic, replayable choice tape keyed by hierarchical `(node_path, occurrence)` labels.
///
/// Shrinking or overriding a `Container` count leaves downstream `Leaf` and `render/*` choices
/// invariant because unforced draws hash `(root_entropy, node_path, occurrence)` independently
/// rather than advancing a single flat PRNG cursor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChoiceTape {
    pub schema_version: u32,
    pub generator_version: u32,
    pub root_id: LatentRootId,
    #[serde(default)]
    pub forced_overrides: BTreeMap<String, i64>,
    pub records: Vec<ChoiceRecord>,
    #[serde(skip)]
    pub occurrence_counters: BTreeMap<String, u32>,
}

impl ChoiceTape {
    #[must_use]
    pub fn new(root_id: LatentRootId) -> Self {
        Self {
            schema_version: CATEGORY_TAPE_SCHEMA_VERSION,
            generator_version: CATEGORY_GENERATOR_VERSION,
            root_id,
            forced_overrides: BTreeMap::new(),
            records: Vec::new(),
            occurrence_counters: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_overrides(root_id: LatentRootId, forced_overrides: BTreeMap<String, i64>) -> Self {
        Self {
            schema_version: CATEGORY_TAPE_SCHEMA_VERSION,
            generator_version: CATEGORY_GENERATOR_VERSION,
            root_id,
            forced_overrides,
            records: Vec::new(),
            occurrence_counters: BTreeMap::new(),
        }
    }

    /// Fork an isolated sub-tape (e.g. for shared focal-span rendering across a `ScopeFlip` twin)
    /// while preserving partition identity and matching `sub/*` overrides.
    #[must_use]
    pub fn sub_tape(&self, salt: u64) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"portia-choice-tape-sub-v2\0");
        hasher.update(self.root_id.root_digest_sha256());
        hasher.update(salt.to_le_bytes());
        let digest: [u8; 32] = hasher.finalize().into();
        let mut seed_bytes = [0u8; 8];
        seed_bytes.copy_from_slice(&digest[..8]);
        let mut child_root = self.root_id.clone();
        child_root.root_seed = u64::from_le_bytes(seed_bytes);
        let sub_overrides = self
            .forced_overrides
            .iter()
            .filter(|(k, _)| k.starts_with("sub/"))
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        Self::with_overrides(child_root, sub_overrides)
    }

    /// Return a fresh replay copy retaining `root_id` and `forced_overrides` with cleared history.
    #[must_use]
    pub fn reset_for_replay(&self) -> Self {
        Self::with_overrides(self.root_id.clone(), self.forced_overrides.clone())
    }

    /// Convert all currently recorded choices into explicit `forced_overrides` for replay/mutation.
    #[must_use]
    pub fn snapshot_overrides(&self) -> BTreeMap<String, i64> {
        let mut map = self.forced_overrides.clone();
        for rec in &self.records {
            map.insert(rec.override_key(), rec.chosen_value);
        }
        map
    }

    #[must_use]
    pub fn canonical_override_key(node_path: &str, occurrence: u32) -> String {
        if occurrence == 0 {
            node_path.to_owned()
        } else {
            format!("{node_path}#{occurrence}")
        }
    }

    fn draw_raw(&mut self, stage: ShrinkStage, node_path: &str, domain_bound: ChoiceDomain) -> i64 {
        let occ = {
            let entry = self
                .occurrence_counters
                .entry(node_path.to_owned())
                .or_insert(0);
            let current = *entry;
            *entry = current.saturating_add(1);
            current
        };
        let key = Self::canonical_override_key(node_path, occ);
        let chosen_value = if let Some(&forced) = self.forced_overrides.get(&key) {
            domain_bound.clamp_value(forced)
        } else {
            let mut hasher = Sha256::new();
            hasher.update(b"portia-choice-tape-draw-v2\0");
            hasher.update(self.root_id.root_digest_sha256());
            hasher.update(key.as_bytes());
            let digest: [u8; 32] = hasher.finalize().into();
            let mut h_bytes = [0u8; 8];
            h_bytes.copy_from_slice(&digest[..8]);
            let h = u64::from_le_bytes(h_bytes);
            match domain_bound {
                ChoiceDomain::Index { upper_exclusive } => {
                    if upper_exclusive <= 1 {
                        0
                    } else {
                        (h % upper_exclusive) as i64
                    }
                }
                ChoiceDomain::InclusiveRange { min, max } => {
                    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
                    let span = (hi as i128 - lo as i128 + 1) as u128;
                    let offset = (u128::from(h) % span) as i128;
                    (lo as i128 + offset) as i64
                }
                ChoiceDomain::Bool => (h & 1) as i64,
                ChoiceDomain::PermutationSlot { remaining } => {
                    if remaining <= 1 {
                        0
                    } else {
                        (h % u64::from(remaining)) as i64
                    }
                }
            }
        };
        self.records.push(ChoiceRecord {
            node_path: node_path.to_owned(),
            occurrence: occ,
            stage,
            domain_bound,
            chosen_value,
        });
        chosen_value
    }

    pub fn choose_index(
        &mut self,
        stage: ShrinkStage,
        node_path: &str,
        upper_exclusive: u64,
    ) -> usize {
        let bound = upper_exclusive.max(1);
        self.draw_raw(
            stage,
            node_path,
            ChoiceDomain::Index {
                upper_exclusive: bound,
            },
        ) as usize
    }

    pub fn choose_range(&mut self, stage: ShrinkStage, node_path: &str, min: i64, max: i64) -> i64 {
        self.draw_raw(stage, node_path, ChoiceDomain::InclusiveRange { min, max })
    }

    pub fn choose_bool(&mut self, stage: ShrinkStage, node_path: &str) -> bool {
        self.draw_raw(stage, node_path, ChoiceDomain::Bool) != 0
    }

    pub fn choose_permutation(
        &mut self,
        stage: ShrinkStage,
        node_path: &str,
        len: usize,
    ) -> Vec<usize> {
        let mut pool: Vec<usize> = (0..len).collect();
        let mut out = Vec::with_capacity(len);
        for step in 0..len {
            let rem = (len - step) as u32;
            let pick = self.draw_raw(
                stage,
                node_path,
                ChoiceDomain::PermutationSlot { remaining: rem },
            ) as usize;
            out.push(pool.remove(pick));
        }
        out
    }
}

/// SplitMix64 bijection used across `portia-nursery` for platform-independent hashing.
#[must_use]
pub const fn mix64(seed: u64, salt: u64) -> u64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(salt.wrapping_mul(0xD1B5_4A32_D192_ED03));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[must_use]
pub const fn fnv1a64(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    let mut idx = 0;
    while idx < bytes.len() {
        hash ^= bytes[idx] as u64;
        hash = hash.wrapping_mul(0x0100_0000_01B3);
        idx += 1;
    }
    hash
}
