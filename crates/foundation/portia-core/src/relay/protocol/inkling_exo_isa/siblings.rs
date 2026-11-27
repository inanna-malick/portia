use super::*;

/// Hard upper bound (`1..=8`) on deflated sibling branches generated per `GenerateDeflatedSiblings` call.
pub const MAX_DEFLATED_SIBLINGS: usize = 8;

/// Hard upper bound (`1..=256`) on `<|content_thinking|>` commitment stem tokens harvested at `Visit-41`.
pub const MAX_DEFLATED_SIBLING_STEM_TOKENS: usize = 256;

/// Default `SymmetricQrDeflator` projection strength (`1.0`) for two-stage sibling deflation.
pub const DEFAULT_DEFLATED_SIBLING_GAMMA: f64 = 1.0;

const fn default_deflated_sibling_stem_tokens() -> usize {
    DEFAULT_DEFLATED_SIBLING_STEM_TOKENS
}

const fn default_deflated_sibling_gamma() -> f64 {
    DEFAULT_DEFLATED_SIBLING_GAMMA
}

/// Two-stage `GenerateDeflatedSiblings` worker request harvesting orthogonal `Visit-41` (`17@2`
/// `resid_post`) `<|content_thinking|>` stems (`0..stem_tokens`) and completing full Option C turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoDeflatedSiblingsRequest {
    pub base_turn: ExoIsaTurnRequestSpec,
    pub k_siblings: usize,
    #[serde(default = "default_deflated_sibling_stem_tokens")]
    pub stem_tokens: usize,
    #[serde(default = "default_deflated_sibling_gamma")]
    pub gamma: f64,
    #[serde(default, skip_serializing_if = "InklingDiscoveryArm::is_default")]
    pub arm: InklingDiscoveryArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whitener_spec: Option<Visit41DeflationWireSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_out: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub emit_basis_blob: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_base: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_kv_slots: Vec<KvSlotId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_turn_spans: Vec<ReplaySuffixSpan>,
}

impl Default for ExoDeflatedSiblingsRequest {
    fn default() -> Self {
        Self {
            base_turn: ExoIsaTurnRequestSpec::default(),
            k_siblings: 1,
            stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
            gamma: DEFAULT_DEFLATED_SIBLING_GAMMA,
            arm: InklingDiscoveryArm::Deflated,
            whitener_spec: None,
            basis_safetensors_out: None,
            emit_basis_blob: false,
            seed_base: None,
            target_kv_slots: Vec::new(),
            baseline_turn_spans: Vec::new(),
        }
    }
}

impl ExoDeflatedSiblingsRequest {
    /// Validate `k_siblings` (`1..=8`), `stem_tokens` (`1..=256`), arm-appropriate `gamma`,
    /// `target_kv_slots` uniqueness, `base_turn` branch/sampling invariants, and optional `whitener_spec`.
    pub fn validate(&self) -> Result<(), CoreProtocolError> {
        if !(1..=MAX_DEFLATED_SIBLINGS).contains(&self.k_siblings) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.k_siblings ({}) must be in 1..={MAX_DEFLATED_SIBLINGS}",
                self.k_siblings
            )));
        }
        if !(1..=MAX_DEFLATED_SIBLING_STEM_TOKENS).contains(&self.stem_tokens) {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.stem_tokens ({}) must be in 1..={MAX_DEFLATED_SIBLING_STEM_TOKENS}",
                self.stem_tokens
            )));
        }
        if !self.gamma.is_finite() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.gamma ({}) must be finite",
                self.gamma
            )));
        }
        if self.arm.allows_zero_gamma() {
            if self.gamma < 0.0 {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoDeflatedSiblingsRequest.gamma ({}) for control arm {:?} must be >= 0.0",
                    self.gamma, self.arm
                )));
            }
        } else if self.gamma <= 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.gamma ({}) for active arm {:?} must be > 0.0",
                self.gamma, self.arm
            )));
        }
        if !self.target_kv_slots.is_empty() {
            if self.target_kv_slots.len() != self.k_siblings {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoDeflatedSiblingsRequest.target_kv_slots.len() ({}) != k_siblings ({})",
                    self.target_kv_slots.len(),
                    self.k_siblings
                )));
            }
            let mut seen_slots = BTreeSet::new();
            for (idx, sid) in self.target_kv_slots.iter().enumerate() {
                let clean = sid.as_str().trim();
                if clean.is_empty() {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "ExoDeflatedSiblingsRequest.target_kv_slots[{idx}] must be non-empty"
                    )));
                }
                if !seen_slots.insert(clean.to_owned()) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "duplicate target_kv_slot {clean:?} in ExoDeflatedSiblingsRequest"
                    )));
                }
            }
        }
        if !self.base_turn.sampling.temperature.is_finite() || self.base_turn.sampling.temperature < 0.0 {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.base_turn.sampling.temperature ({}) must be finite and >= 0.0",
                self.base_turn.sampling.temperature
            )));
        }
        if !self.base_turn.sampling.min_p.is_finite() || !(0.0..=1.0).contains(&self.base_turn.sampling.min_p)
        {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsRequest.base_turn.sampling.min_p ({}) must be finite and in 0.0..=1.0",
                self.base_turn.sampling.min_p
            )));
        }
        let mut seen_channels = BTreeSet::new();
        for branch in &self.base_turn.branches {
            if !seen_channels.insert(branch.channel) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "duplicate ExoChannel {:?} in ExoDeflatedSiblingsRequest.base_turn.branches",
                    branch.channel
                )));
            }
        }
        if let Some(def) = &self.base_turn.visit41_deflator {
            def.validate("ExoDeflatedSiblingsRequest.base_turn.visit41_deflator")?;
        }
        if let Some(ws) = &self.whitener_spec {
            ws.validate("ExoDeflatedSiblingsRequest.whitener_spec")?;
        }
        Ok(())
    }
}

/// Two-stage `GenerateDeflatedSiblings` worker reply carrying `k_siblings` completed Option C turns,
/// realized stem token counts, orthonormal QR basis rank, and pairwise whitened cosine diagnostics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExoDeflatedSiblingsReply {
    pub siblings: Vec<ExoIsaTurnOutput>,
    pub stem_token_counts: Vec<usize>,
    pub basis_rank: usize,
    pub shared_prefix_seq_len: usize,
    pub max_pairwise_whitened_abs_cos: f32,
    #[serde(default, skip_serializing_if = "InklingDiscoveryArm::is_default")]
    pub discovery_arm: InklingDiscoveryArm,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub basis_vectors: Vec<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_blob_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_k_div_cursors: Vec<ExoCursorSiteCapture>,
}

impl ExoDeflatedSiblingsReply {
    /// Validate reply cardinalities, `basis_rank <= req.k_siblings`, finite whitened cosine bound,
    /// inline `basis_vectors` invariants when present, per-lane intervention witnesses, and every
    /// populated sibling's Option C single-pen schedule against `req`.
    pub fn validate_against(&self, req: &ExoDeflatedSiblingsRequest) -> Result<(), CoreProtocolError> {
        req.validate()?;
        if self.siblings.len() != req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.siblings.len() ({}) != req.k_siblings ({})",
                self.siblings.len(),
                req.k_siblings
            )));
        }
        if self.stem_token_counts.len() != req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.stem_token_counts.len() ({}) != req.k_siblings ({})",
                self.stem_token_counts.len(),
                req.k_siblings
            )));
        }
        if self.basis_rank > req.k_siblings {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.basis_rank ({}) exceeds req.k_siblings ({})",
                self.basis_rank, req.k_siblings
            )));
        }
        if !self.max_pairwise_whitened_abs_cos.is_finite() {
            return Err(CoreProtocolError::BoundaryViolation(format!(
                "ExoDeflatedSiblingsReply.max_pairwise_whitened_abs_cos ({}) must be finite",
                self.max_pairwise_whitened_abs_cos
            )));
        }
        if !self.basis_vectors.is_empty() {
            if self.basis_vectors.len() != self.basis_rank {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoDeflatedSiblingsReply.basis_vectors.len() ({}) != basis_rank ({})",
                    self.basis_vectors.len(),
                    self.basis_rank
                )));
            }
            if self
                .basis_vectors
                .iter()
                .flat_map(|row| row.iter())
                .any(|v| !v.is_finite())
            {
                return Err(CoreProtocolError::BoundaryViolation(
                    "ExoDeflatedSiblingsReply.basis_vectors contains non-finite float".to_string(),
                ));
            }
        }
        if let Some(ref sha) = self.basis_blob_sha256 {
            if !is_valid_lowercase_sha256_hex(sha) {
                return Err(CoreProtocolError::BoundaryViolation(format!(
                    "ExoDeflatedSiblingsReply.basis_blob_sha256 ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                )));
            }
        }
        for (idx, sibling) in self.siblings.iter().enumerate() {
            if let Some(ref sha) = sibling.states_blob_sha256 {
                if !is_valid_lowercase_sha256_hex(sha) {
                    return Err(CoreProtocolError::BoundaryViolation(format!(
                        "ExoIsaTurnOutput.states_blob_sha256 ({sha:?}) must be a 64-char lowercase hex SHA-256 digest"
                    )));
                }
            }
            if let Some(ref interv) = sibling.deflated_intervention {
                interv.validate(&format!(
                    "ExoDeflatedSiblingsReply.siblings[{idx}].deflated_intervention"
                ))?;
            }
            if !sibling.spans.is_empty() {
                InklingExoIsaProtocol::verify_pen_schedule(&sibling.spans)?;
            }
        }
        Ok(())
    }
}
