use super::*;

/// Whether a raw generation span publishes its final KV and logits to the target slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RawKvPersistence {
    /// Keep the entire acknowledged span available to subsequent in-turn continuations.
    #[default]
    CommitSlot,
    /// Return the generation result without changing the caller's committed slot state.
    DiscardEphemeral,
}

impl RawKvPersistence {
    fn is_commit_slot(&self) -> bool {
        *self == Self::CommitSlot
    }
}

/// Raw unframed Qwen generation request (`"op": "generate_raw_tokens"` — zero `<think>\n[MODE:` framing,
/// zero `.lark` grammar mask). Supports either fresh `prompt_token_ids` or incremental `prefix_slot_id` + `append_token_ids`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRawTokensRequest {
    /// The batched relay thinking fast path shares the single-token thinking vocabulary.
    /// Generic unframed generation omits the phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<crate::relay::RelayPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prompt_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_slot_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub append_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "RawKvPersistence::is_commit_slot")]
    pub kv_persistence: RawKvPersistence,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_one_f64")]
    pub top_p: f64,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register_mux: Option<BranchlessBankMuxWireSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_vm_bundle_dir: Option<PathBuf>,
}

impl Default for GenerateRawTokensRequest {
    fn default() -> Self {
        Self {
            phase: None,
            slot_id: None,
            prompt_token_ids: Vec::new(),
            prefix_slot_id: None,
            append_token_ids: Vec::new(),
            kv_persistence: RawKvPersistence::CommitSlot,
            max_new_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: Vec::new(),
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        }
    }
}

impl GenerateRawTokensRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if self.phase.is_some_and(|phase| phase != crate::relay::RelayPhase::ThinkingBody) {
            return Err(CoreProtocolError::BoundaryViolation(
                "generate_raw_tokens supports only the ThinkingBody relay phase".into(),
            ));
        }
        let has_prompt = !self.prompt_token_ids.is_empty();
        let has_prefix = self
            .prefix_slot_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        if !has_prompt && !has_prefix {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensRequest requires non-empty prompt_token_ids or prefix_slot_id".to_string(),
            ));
        }
        if has_prompt && has_prefix {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensRequest cannot specify both prompt_token_ids and prefix_slot_id"
                    .to_string(),
            ));
        }
        if self.max_new_tokens == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensRequest.max_new_tokens must be >= 1".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensRequest.temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensRequest.top_p ({}) must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensRequest.min_p ({}) must be finite and in 0.0..=1.0",
                self.min_p
            )));
        }
        if let Some(ref mux) = self.register_mux {
            mux.validate()?;
        }
        if let Some(ref p) = self.tensor_vm_bundle_dir {
            if p.to_string_lossy().trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "GenerateRawTokensRequest.tensor_vm_bundle_dir must not be empty or whitespace-only"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Reply payload for `"op": "generate_raw_tokens"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRawTokensReply {
    pub emitted_token_ids: Vec<u32>,
    #[serde(default)]
    pub text: String,
    pub stop_reason: GenerationStopReason,
    #[serde(default)]
    pub seq_len_after: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_mux_state: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_vm_any_active: Option<bool>,
}

/// Batched `[B, ...]` unframed raw generation request (`"op": "generate_raw_tokens_batch"` —
/// left-padded RoPE-exact prefill, lockstep `[B]` `TorchTensorVm`, and `[B, T, num_banks]` `register_mux`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRawTokensBatchRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts_token_ids: Option<Vec<Vec<u32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts_text: Option<Vec<String>>,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default = "default_one_f64")]
    pub top_p: f64,
    #[serde(default)]
    pub min_p: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop_token_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_text_delimiters: Vec<String>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub register_mux: Option<BranchlessBankMuxWireSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_vm_bundle_dir: Option<PathBuf>,
}

impl Default for GenerateRawTokensBatchRequest {
    fn default() -> Self {
        Self {
            prompts_token_ids: None,
            prompts_text: None,
            max_new_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: Vec::new(),
            stop_text_delimiters: Vec::new(),
            bank: CartridgeBank::Base,
            register_mux: None,
            tensor_vm_bundle_dir: None,
        }
    }
}

impl GenerateRawTokensBatchRequest {
    /// Return the validated batch cardinality `B >= 1` (`prompts_token_ids` XOR `prompts_text`).
    pub fn expected_batch_len(&self) -> Result<usize, CoreProtocolError> {
        match (&self.prompts_token_ids, &self.prompts_text) {
            (Some(_), Some(_)) => Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensBatchRequest cannot specify both prompts_token_ids and prompts_text"
                    .to_string(),
            )),
            (None, None) => Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensBatchRequest requires non-empty prompts_token_ids or prompts_text"
                    .to_string(),
            )),
            (Some(rows), None) => {
                if rows.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "GenerateRawTokensBatchRequest.prompts_token_ids must not be empty".to_string(),
                    ));
                }
                for (idx, row) in rows.iter().enumerate() {
                    if row.is_empty() {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "GenerateRawTokensBatchRequest.prompts_token_ids[{idx}] must not be empty"
                        )));
                    }
                }
                Ok(rows.len())
            }
            (None, Some(texts)) => {
                if texts.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(
                        "GenerateRawTokensBatchRequest.prompts_text must not be empty".to_string(),
                    ));
                }
                for (idx, text) in texts.iter().enumerate() {
                    if text.is_empty() {
                        return Err(CoreProtocolError::BoundaryViolation(format!(
                            "GenerateRawTokensBatchRequest.prompts_text[{idx}] must not be empty"
                        )));
                    }
                }
                Ok(texts.len())
            }
        }
    }

    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        let _ = self.expected_batch_len()?;
        if self.max_new_tokens == 0 {
            return Err(CoreProtocolError::BoundaryViolation(
                "GenerateRawTokensBatchRequest.max_new_tokens must be >= 1".to_string(),
            ));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchRequest.temperature ({}) must be finite and >= 0.0",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || !(0.0..=1.0).contains(&self.top_p) || self.top_p == 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchRequest.top_p ({}) must be finite and in (0.0, 1.0]",
                self.top_p
            )));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchRequest.min_p ({}) must be finite and in 0.0..=1.0",
                self.min_p
            )));
        }
        for (idx, delim) in self.stop_text_delimiters.iter().enumerate() {
            if delim.is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "GenerateRawTokensBatchRequest.stop_text_delimiters[{idx}] must not be empty"
                )));
            }
        }
        if let Some(ref mux) = self.register_mux {
            mux.validate()?;
        }
        if let Some(ref p) = self.tensor_vm_bundle_dir {
            if p.to_string_lossy().trim().is_empty() {
                return Err(CoreProtocolError::BoundaryViolation(
                    "GenerateRawTokensBatchRequest.tensor_vm_bundle_dir must not be empty or whitespace-only"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Reply payload for `"op": "generate_raw_tokens_batch"` (`"status": "generated_raw_tokens_batch"`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRawTokensBatchReply {
    pub items: Vec<GenerateRawTokensReply>,
}

impl GenerateRawTokensBatchReply {
    pub fn validate_against(&self, req: &GenerateRawTokensBatchRequest) -> Result<(), CoreProtocolError> {
        let expected_len = req.expected_batch_len()?;
        req.validate()?;
        if self.items.len() != expected_len {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "GenerateRawTokensBatchReply.items.len() ({}) != expected batch size ({expected_len})",
                self.items.len()
            )));
        }
        Ok(())
    }
}

/// Teacher-forced real-kernel `bf16` forward inspection request (`"op": "inspect_bf16_forward"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectBf16ForwardRequest {
    pub token_ids: Vec<u32>,
    pub inspect_layers: Vec<usize>,
    #[serde(default = "default_base_bank")]
    pub bank: CartridgeBank,
    /// Optional per-layer `[seq_len, hidden_size]` stock inputs to restore at selected layers so
    /// callers can isolate direct weight effect `Delta x_0` from upstream drift `W_1(x_1 - x_0)`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty", with = "keyed_by_layer")]
    pub restore_layer_inputs: LayerMap<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restore_sidecar_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record_sidecar_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub return_layer_inputs_inline: bool,
    #[serde(default = "default_top_k_logits_16")]
    pub top_k_logits: usize,
}

impl InspectBf16ForwardRequest {
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if self.token_ids.is_empty() {
            return Err(CoreProtocolError::BoundaryViolation(
                "InspectBf16ForwardRequest.token_ids must not be empty".to_string(),
            ));
        }
        for (lk, mat) in &self.restore_layer_inputs {
            if mat.len() != self.token_ids.len() {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "InspectBf16ForwardRequest.restore_layer_inputs[{lk}] row count ({}) != token_ids.len() ({})",
                    mat.len(),
                    self.token_ids.len()
                )));
            }
            if mat.iter().flat_map(|r| r.iter()).any(|v| !v.is_finite()) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "InspectBf16ForwardRequest.restore_layer_inputs[{lk}] contains non-finite float"
                )));
            }
        }
        Ok(())
    }
}

/// Real-kernel `bf16` SwiGLU telemetry recorded on a single decoder layer during `inspect_bf16_forward`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bf16LayerForwardInspection {
    pub gate_max: f64,
    pub gate_min: f64,
    pub up_l2: f64,
    pub down_write_l2: f64,
    pub exact_zero_fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signed_neg_zero_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appended_slot_gate_max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub appended_slot_down_write_l2: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_inputs_f32: Vec<Vec<f32>>,
}

/// Single `(token_id, logit)` entry in `InspectBf16ForwardReply::next_token_top_logits`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopTokenLogit {
    pub token_id: u32,
    pub logit: f64,
}

/// Reply payload for `"op": "inspect_bf16_forward"`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectBf16ForwardReply {
    #[serde(default, with = "keyed_by_layer")]
    pub layers: LayerMap<Bf16LayerForwardInspection>,
    #[serde(default)]
    pub next_token_top_logits: Vec<TopTokenLogit>,
    #[serde(default, alias = "logits_sha256")]
    pub full_logits_sha256: String,
    #[serde(default, alias = "logit_linf")]
    pub full_logits_linf: f64,
    #[serde(default)]
    pub argmax_token_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_bf16_supported: Option<bool>,
}
