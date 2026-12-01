use super::*;

/// Protocol-preserving wire union for `"op": "generate_deflated_siblings"`:
/// - `"base_turn"` dispatches to [`ExoDeflatedSiblingsRequest`] (`Inkling`, 100% byte-identical),
/// - `"qwen_turn"` dispatches to [`QwenDeflatedSiblingsRequest`] (`Qwen`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum DeflatedSiblingsWireRequest {
    Inkling(ExoDeflatedSiblingsRequest),
    Qwen(QwenDeflatedSiblingsRequest),
}

impl DeflatedSiblingsWireRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        match self {
            Self::Inkling(req) => req.validate(),
            Self::Qwen(req) => req.validate(),
        }
    }

    #[must_use]
    pub fn explicit_kv_slot(&self) -> Option<&KvSlotId> {
        match self {
            Self::Inkling(req) => req.base_turn.kv_slot.as_ref(),
            Self::Qwen(req) => req.qwen_turn.kv_slot.as_ref(),
        }
    }
}

impl Serialize for DeflatedSiblingsWireRequest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Inkling(req) => req.serialize(serializer),
            Self::Qwen(req) => req.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for DeflatedSiblingsWireRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = Value::deserialize(deserializer)?;
        let Some(obj) = val.as_object() else {
            return Err(de::Error::custom(
                "generate_deflated_siblings payload must be a JSON object",
            ));
        };
        if obj.contains_key("qwen_turn") {
            serde_json::from_value::<QwenDeflatedSiblingsRequest>(val)
                .map(Self::Qwen)
                .map_err(de::Error::custom)
        } else {
            serde_json::from_value::<ExoDeflatedSiblingsRequest>(val)
                .map(Self::Inkling)
                .map_err(de::Error::custom)
        }
    }
}

/// Protocol-preserving wire union for `"status": "generated_deflated_siblings"`:
/// - `"qwen_siblings"` dispatches to [`QwenDeflatedSiblingsReply`],
/// - `"siblings"` dispatches to [`ExoDeflatedSiblingsReply`].
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum DeflatedSiblingsWireReply {
    Inkling(ExoDeflatedSiblingsReply),
    Qwen(QwenDeflatedSiblingsReply),
}

impl Serialize for DeflatedSiblingsWireReply {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Inkling(rep) => rep.serialize(serializer),
            Self::Qwen(rep) => rep.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for DeflatedSiblingsWireReply {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let val = Value::deserialize(deserializer)?;
        let Some(obj) = val.as_object() else {
            return Err(de::Error::custom(
                "generated_deflated_siblings reply must be a JSON object",
            ));
        };
        if obj.contains_key("qwen_siblings") {
            serde_json::from_value::<QwenDeflatedSiblingsReply>(val)
                .map(Self::Qwen)
                .map_err(de::Error::custom)
        } else {
            serde_json::from_value::<ExoDeflatedSiblingsReply>(val)
                .map(Self::Inkling)
                .map_err(de::Error::custom)
        }
    }
}

/// Wire-serializable specification for branchless register-gated runtime weight-bank
/// multiplexing inside `generate_raw_tokens` (`Row A2`, `0` host string branching).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchlessBankMuxWireSpec {
    pub num_states: usize,
    pub bank_names: Vec<String>,
    pub vocab_size: usize,
    pub num_token_classes: usize,
    /// Sparse non-zero `token_id -> token_class` map (all omitted IDs in `0..vocab_size` map to class `0`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sparse_token_classes: BTreeMap<u32, u16>,
    /// Optional dense `[vocab_size]` class table (when non-empty, overrides `sparse_token_classes`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dense_token_class_of_vocab: Vec<u16>,
    /// Flattened `[num_states, num_token_classes]` next-state index table.
    pub transition_table: Vec<usize>,
    /// Flattened `[num_states, bank_names.len()]` binary `0/1` bank-enable matrix.
    pub state_bank_enable: Vec<u8>,
    #[serde(default)]
    pub initial_state: usize,
}

impl BranchlessBankMuxWireSpec {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if self.num_states == 0 || self.num_token_classes == 0 || self.vocab_size == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec requires num_states, num_token_classes, and vocab_size >= 1"
                    .to_string(),
            ));
        }
        if self.bank_names.is_empty() || self.bank_names.iter().any(|b| b.trim().is_empty()) {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec requires non-empty bank_names".to_string(),
            ));
        }
        if !self.dense_token_class_of_vocab.is_empty()
            && self.dense_token_class_of_vocab.len() != self.vocab_size
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "BranchlessBankMuxWireSpec.dense_token_class_of_vocab len ({}) != vocab_size ({})",
                self.dense_token_class_of_vocab.len(),
                self.vocab_size
            )));
        }
        for (&tok, &cls) in &self.sparse_token_classes {
            if usize::try_from(tok).map_or(true, |t| t >= self.vocab_size)
                || usize::from(cls) >= self.num_token_classes
            {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "BranchlessBankMuxWireSpec sparse entry ({tok} -> {cls}) out of bounds"
                )));
            }
        }
        for &cls in &self.dense_token_class_of_vocab {
            if usize::from(cls) >= self.num_token_classes {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "BranchlessBankMuxWireSpec dense token class {cls} >= num_token_classes ({})",
                    self.num_token_classes
                )));
            }
        }
        let expected_trans = self
            .num_states
            .checked_mul(self.num_token_classes)
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "BranchlessBankMuxWireSpec transition_table size overflow".to_string(),
                )
            })?;
        if self.transition_table.len() != expected_trans
            || self.transition_table.iter().any(|&ns| ns >= self.num_states)
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec invalid transition_table dimensions or state index".to_string(),
            ));
        }
        let expected_enables = self
            .num_states
            .checked_mul(self.bank_names.len())
            .ok_or_else(|| {
                CoreProtocolError::BoundaryViolation(
                    "BranchlessBankMuxWireSpec state_bank_enable size overflow".to_string(),
                )
            })?;
        if self.state_bank_enable.len() != expected_enables || self.state_bank_enable.iter().any(|&en| en > 1)
        {
            return Err(CoreProtocolError::BoundaryViolation(
                "BranchlessBankMuxWireSpec invalid state_bank_enable dimensions or non-binary flag"
                    .to_string(),
            ));
        }
        if self.initial_state >= self.num_states {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "BranchlessBankMuxWireSpec.initial_state ({}) >= num_states ({})",
                self.initial_state, self.num_states
            )));
        }
        Ok(())
    }
}

/// In-place warm cartridge hot-reload request (`"op": "reload_cartridge"`), preserving the live
/// worker PID and base-model GPU VRAM allocation across streaming epochs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadCartridgeRequest {
    /// Path to the new `WireCartridgeManifestJson` file, or `None` to unmount to stock `Base`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_recurrent_shutter_sha256: Option<String>,
}

/// Reply payload for `"op": "reload_cartridge"` (`"status": "reloaded_cartridge"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReloadCartridgeReply {
    pub worker_pid: u32,
    pub cartridge_mounted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cartridge_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounted_banks_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recurrent_shutter_sha256: Option<String>,
    #[serde(default)]
    pub available_banks: Vec<String>,
    #[serde(default)]
    pub has_permanent_static: bool,
}
