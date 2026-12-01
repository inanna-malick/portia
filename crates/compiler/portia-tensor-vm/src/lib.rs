//! Declarative Tensor-Register Virtual Machine (`portia_tensor_vm`).
//!
//! Compiles arbitrary HuggingFace BPE vocabularies, multi-limb `Base-1000` fixed-point arithmetic,
//! symbolic `BBH` stack evaluators (`Boolean`, `Dyck`, `SequenceSort`), and synchronous `IFEval`
//! Mealy counter/constraint automata into compact fixed `.safetensors` lookup tables executed
//! branchlessly on CPU/GPU without runtime host synchronization or string decoding.

#![forbid(unsafe_code)]
#![deny(clippy::wildcard_enum_match_arm)]

pub mod alu;
pub mod automaton;
pub mod bundle;
pub mod in_weight;
pub mod lexer;
pub mod vm;

pub use alu::{
    AluLaneState, Base1000Value, CompiledAluTables, FRAC_LIMBS, INT_LIMBS, MAX_EMIT_TOKENS,
    NUM_LIMBS, STACK_DEPTH, STACK_WIDTH,
};
pub use automaton::{
    CompiledMealyTables, ConstraintSpec, CounterIndex, DynamicLaneConstraints, MealyAutomatonSpec,
    PromptRuleId, BASE_LAYOUT_COUNTERS, LATCH_BAN_ASCII_LOWER, LATCH_BAN_ASCII_UPPER,
    LATCH_BAN_COMMAS, LATCH_JSON_FORMAT, LATCH_NL_PARAGRAPHS_EXACT, LATCH_POSTSCRIPT_PPS,
    LATCH_REQUIRE_POSTSCRIPT, LATCH_STAR_PARAGRAPHS, LATCH_TITLE_DOUBLE_ANGLE, LATCH_TWO_RESPONSES,
    LATCH_WRAP_DOUBLE_QUOTES, MAX_FORBID_WORDS, NUM_AUX_COUNTERS, NUM_IFEVAL_EMIT_ROWS,
    NUM_IFEVAL_TOK_COLS, NUM_LAYOUT_COUNTERS, NUM_PROMPT_RULES, NUM_STRUCT_COUNTERS,
    TOK_BIT_HAS_ASCII_LOWER, TOK_BIT_HAS_ASCII_UPPER, TOK_BIT_HAS_COMMA, TOK_BIT_HAS_FORBIDDEN,
    TOK_BIT_IS_STOP, WORD_HASH_MOD,
};
pub use bundle::{
    compile_tensor_vm_bundle, compile_tensor_vm_from_tokenizer_json, TensorVmBundle,
    TENSOR_VM_SCHEMA_VERSION,
};
pub use lexer::{
    build_falcon_space_glued_vocab, build_phi_multidigit_vocab, build_qwen_single_digit_vocab,
    compile_bpe_chunk_lexer, compile_bpe_chunk_lexer_from_tokenizer_json, CompiledLexerTables,
    DigitEmitTables, MicroOp, MicroOpKind, VocabTokenEntry, EMIT_ROW_WIDTH, MICRO_SLOTS,
    NUM_LEX_ATTRS,
};
pub use vm::{ReferenceTensorVm, TensorVmStepOutput};

use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use thiserror::Error;

/// Exhaustive error type for `tensor_vm` compilation, serialization, and verification.
#[derive(Debug, Error)]
pub enum TensorVmError {
    #[error(transparent)]
    Checkpoint(#[from] safetensors_surgeon::SurgeonError),

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse/serialize error in {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("safetensors error in {context}: {detail}")]
    Safetensors { context: String, detail: String },

    #[error("native IFEval cannot lower reachable instructions {rules:?} (bits {bits:#x}) at prompt state {state}, physical token {token}")]
    UnsupportedNativeIfeval {
        rules: Vec<automaton::PromptRuleId>,
        bits: u64,
        state: usize,
        token: u32,
    },

    #[error("invalid vocabulary specification: {0}")]
    InvalidVocabulary(String),

    #[error("missing required single-character emission token in vocabulary: {0:?}")]
    MissingRequiredEmitToken(String),

    #[error("invalid tensor VM configuration: {0}")]
    InvalidConfig(String),

    #[error("bundle schema or shape mismatch on {tensor}: {detail}")]
    BundleIntegrity { tensor: String, detail: String },
}

/// Primary stack/ALU execution program mounted on the shared `[Batch, StackDepth, Width]` RAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VmMode {
    /// Signed multi-limb `Base-1000` (`24` integer + `6` fractional decimal digits) shunting-yard ALU.
    #[default]
    Arithmetic,
    /// `BBH` boolean formula evaluator (`True`, `False`, `not`, `and`, `or`, nested `(...)`, chained `=`).
    Boolean,
    /// `BBH` Dyck bracket-stack matcher over `()`, `[]`, `{}` (and optional `<>`).
    Dyck,
    /// `BBH` bounded signed integer sequence sorter (`odd-even` transposition network on stack RAM).
    SequenceSort,
    /// Unified single-bundle `BBH-27` mode: defaults to `Arithmetic` and prompt-latches `Boolean` / `Dyck`.
    Auto,
}

impl VmMode {
    #[inline]
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Arithmetic => 0,
            Self::Boolean => 1,
            Self::Dyck => 2,
            Self::SequenceSort => 3,
            Self::Auto => 4,
        }
    }

    pub fn from_code(code: i32) -> Result<Self, TensorVmError> {
        match code {
            0 => Ok(Self::Arithmetic),
            1 => Ok(Self::Boolean),
            2 => Ok(Self::Dyck),
            3 => Ok(Self::SequenceSort),
            4 => Ok(Self::Auto),
            other => Err(TensorVmError::InvalidConfig(format!(
                "unknown VmMode code {other}"
            ))),
        }
    }
}

/// Division semantics for single-slash `/` in [`VmMode::Arithmetic`] (`//` always floor-divides).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DivisionMode {
    /// Fixed-point decimal division scaled to `10^-6` (suppressing trailing `.0` on exact integers).
    #[default]
    ExactDecimal,
    /// Euclidean floor integer division (`floor(a / b)`).
    FloorInteger,
}

impl DivisionMode {
    #[inline]
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::ExactDecimal => 0,
            Self::FloorInteger => 1,
        }
    }

    pub fn from_code(code: i32) -> Result<Self, TensorVmError> {
        match code {
            0 => Ok(Self::ExactDecimal),
            1 => Ok(Self::FloorInteger),
            other => Err(TensorVmError::InvalidConfig(format!(
                "unknown DivisionMode code {other}"
            ))),
        }
    }
}

/// Output readout mode for [`VmMode::Dyck`] when `=` triggers evaluation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DyckOutputKind {
    /// Emit the remaining expected closing bracket sequence from top-of-stack down to bottom.
    #[default]
    CompleteClosing,
    /// Emit `" valid"` iff stack is balanced (`sp == 0` and zero mismatches), else `" invalid"`.
    ValidInvalid,
    /// Emit space-separated closing brackets (`" > ] )"`), matching BBH `dyck_languages` formatting.
    CompleteClosingSpaced,
}

impl DyckOutputKind {
    #[inline]
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::CompleteClosing => 0,
            Self::ValidInvalid => 1,
            Self::CompleteClosingSpaced => 2,
        }
    }

    pub fn from_code(code: i32) -> Result<Self, TensorVmError> {
        match code {
            0 => Ok(Self::CompleteClosing),
            1 => Ok(Self::ValidInvalid),
            2 => Ok(Self::CompleteClosingSpaced),
            other => Err(TensorVmError::InvalidConfig(format!(
                "unknown DyckOutputKind code {other}"
            ))),
        }
    }
}

/// Separator token emitted between sorted items in [`VmMode::SequenceSort`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortSeparator {
    #[default]
    Space,
    CommaSpace,
}

impl SortSeparator {
    #[inline]
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Space => 0,
            Self::CommaSpace => 1,
        }
    }

    pub fn from_code(code: i32) -> Result<Self, TensorVmError> {
        match code {
            0 => Ok(Self::Space),
            1 => Ok(Self::CommaSpace),
            other => Err(TensorVmError::InvalidConfig(format!(
                "unknown SortSeparator code {other}"
            ))),
        }
    }
}

/// Host final `RMSNorm` scaling convention for zero-copy `(norm_weight, lm_head_weight)` residual writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormWeightKind {
    /// Standard `y = x / rms(x) * weight` (`Qwen3`, `Llama`, `Phi`, `SmolLM`, `Falcon`).
    #[default]
    Direct,
    /// Offset `y = x / rms(x) * (1 + weight)` (`Qwen3.5`, `Gemma`).
    OnePlusOffset,
}

impl NormWeightKind {
    #[inline]
    #[must_use]
    pub const fn is_one_plus_offset(self) -> bool {
        match self {
            Self::Direct => false,
            Self::OnePlusOffset => true,
        }
    }
}

/// Declarative compile-time configuration for a [`TensorVmBundle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorVmConfig {
    pub mode: VmMode,
    pub division_mode: DivisionMode,
    pub dyck_output: DyckOutputKind,
    pub sort_separator: SortSeparator,
    pub norm_kind: NormWeightKind,
    pub residual_write_scale: f32,
    pub emit_logit_bias: f32,
    pub constraint_logit_penalty: f32,
    pub mealy: MealyAutomatonSpec,
    pub constraints: ConstraintSpec,
    /// Additional explicit stop token IDs merged with standard ChatML/EOS stop tokens.
    pub extra_stop_token_ids: Vec<u32>,
    /// Step prompt tokens during prefill (`in_assistant == 0` until assistant header or `begin_assistant_turn()`).
    #[serde(default)]
    pub step_prompt_tokens: bool,
    /// Compile and run the single-bundle `IFEval` prompt-phrase rule-latch Mealy matcher.
    #[serde(default)]
    pub enable_ifeval_prompt_latches: bool,
}

impl TensorVmConfig {
    /// Universal single-bundle prompt-latched `IFEval` configuration (`COMPLIANCE.md` exact).
    #[must_use]
    pub fn ifeval_universal(norm_kind: NormWeightKind) -> Self {
        Self {
            norm_kind,
            step_prompt_tokens: true,
            enable_ifeval_prompt_latches: true,
            ..Self::default()
        }
    }

    /// Unified single-bundle `BBH-27` (`Arithmetic` + prompt-latched `Boolean` & `Dyck`) configuration.
    #[must_use]
    pub fn bbh_auto(norm_kind: NormWeightKind) -> Self {
        Self {
            mode: VmMode::Auto,
            dyck_output: DyckOutputKind::CompleteClosingSpaced,
            norm_kind,
            step_prompt_tokens: true,
            ..Self::default()
        }
    }
}

impl Default for TensorVmConfig {
    fn default() -> Self {
        Self {
            mode: VmMode::Arithmetic,
            division_mode: DivisionMode::ExactDecimal,
            dyck_output: DyckOutputKind::CompleteClosing,
            sort_separator: SortSeparator::Space,
            norm_kind: NormWeightKind::Direct,
            residual_write_scale: 64.0,
            emit_logit_bias: 1.0e4,
            constraint_logit_penalty: 1.0e4,
            mealy: MealyAutomatonSpec::default(),
            constraints: ConstraintSpec::default(),
            extra_stop_token_ids: Vec::new(),
            step_prompt_tokens: false,
            enable_ifeval_prompt_latches: false,
        }
    }
}

/// Serializable JSON manifest accompanying `tables.safetensors` inside a [`TensorVmBundle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorVmManifest {
    pub schema_version: String,
    pub vocab_size: usize,
    pub num_lex_attrs: usize,
    pub micro_slots: usize,
    pub stack_depth: usize,
    pub stack_width: usize,
    pub num_limbs: usize,
    pub frac_limbs: usize,
    pub max_emit_tokens: usize,
    pub emit_row_width: usize,
    pub num_layout_states: usize,
    pub num_layout_classes: usize,
    pub num_layout_counters: usize,
    pub num_kw_states: usize,
    pub num_kw_classes: usize,
    pub num_keywords: usize,
    #[serde(default)]
    pub num_struct_states: usize,
    #[serde(default)]
    pub num_struct_classes: usize,
    #[serde(default)]
    pub num_aux_states: usize,
    #[serde(default)]
    pub num_aux_classes: usize,
    #[serde(default)]
    pub num_ifeval_emit_rows: usize,
    #[serde(default)]
    pub num_json_states: usize,
    #[serde(default)]
    pub num_json_classes: usize,
    #[serde(default)]
    pub json_invalid_state: i32,
    #[serde(default)]
    pub num_turn_states: usize,
    #[serde(default)]
    pub num_turn_classes: usize,
    #[serde(default)]
    pub turn_asst_after_imstart_state: i32,
    #[serde(default)]
    pub turn_asst_locked_state: i32,
    #[serde(default)]
    pub num_prompt_int_states: usize,
    #[serde(default)]
    pub num_prompt_int_classes: usize,
    #[serde(default)]
    pub num_prompt_latch_states: usize,
    #[serde(default)]
    pub num_prompt_latch_classes: usize,
    #[serde(default)]
    pub num_prompt_latch_rules: usize,
    pub config: TensorVmConfig,
    pub tables_safetensors_sha256: String,
    pub core_vm_tables_bytes: usize,
    pub total_safetensors_bytes: usize,
}
