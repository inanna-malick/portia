//! Content-addressed `.safetensors` `Visit-41` deflation basis sidecars (`D1`) and per-turn
//! streaming / anchor telemetry (`ExoTurnAnchorTelemetry`, `PenSpanWindow`, `ActorTurnStreamRecord`).

use crate::automaton::WorktreePosture;
use crate::error::HarnessInternalError;
use crate::types::{ActorId, TurnId};
use portia_core::exo::{ExoAnchorKind, ExoChannel, Visit41DeflationWireSpec, DEFAULT_MAX_RUT_LAG};
use portia_core::relay::protocol::inkling_exo_isa::{
    ExoWireAttnSpanRow, ExoWireExpertFireRow, InklingDiscoveryArm,
};
use portia_core::relay::protocol::ExoIsaTurnOutput;
use portia_core::relay::RelayPhase;
use portia_core::{CartridgeBank, ExoRoleStance, PenOwner};
use safetensors::tensor::{Dtype, TensorView};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Content-address `basis_rows` (`[k, D]` `f32` matrix) by SHA-256 (`spec_sha16` = first 16 hex
/// chars) and write tensor `"basis"` (`Dtype::F32`, shape `[k, D]`) idempotently to
/// `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` (`D1`).
pub fn persist_deflation_basis_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<(String, PathBuf), HarnessInternalError> {
    let k = basis_rows.len();
    let d = basis_rows.first().map_or(0, Vec::len);
    if k == 0 || d == 0 {
        return Err(HarnessInternalError::SafetensorsSidecar {
            path: vault_dir.display().to_string(),
            detail: format!("cannot persist empty deflation basis of shape [{k}, {d}]"),
        });
    }

    let total_elems = k
        .checked_mul(d)
        .ok_or_else(|| HarnessInternalError::SafetensorsSidecar {
            path: vault_dir.display().to_string(),
            detail: format!("deflation basis shape [{k}, {d}] overflows usize"),
        })?;
    let total_bytes =
        total_elems
            .checked_mul(4)
            .ok_or_else(|| HarnessInternalError::SafetensorsSidecar {
                path: vault_dir.display().to_string(),
                detail: format!("deflation basis byte length overflows for [{k}, {d}]"),
            })?;

    let mut raw_bytes = Vec::with_capacity(total_bytes);
    let mut hasher = Sha256::new();
    hasher.update(b"exo-visit41-basis-f32-v1\0");
    hasher.update((k as u64).to_le_bytes());
    hasher.update((d as u64).to_le_bytes());

    for (r_idx, row) in basis_rows.iter().enumerate() {
        if row.len() != d {
            return Err(HarnessInternalError::SafetensorsSidecar {
                path: vault_dir.display().to_string(),
                detail: format!(
                    "ragged deflation basis row {r_idx}: expected dim {d}, got {}",
                    row.len()
                ),
            });
        }
        for (c_idx, &val) in row.iter().enumerate() {
            if !val.is_finite() {
                return Err(HarnessInternalError::SafetensorsSidecar {
                    path: vault_dir.display().to_string(),
                    detail: format!("non-finite deflation basis element at ({r_idx}, {c_idx})"),
                });
            }
            let canon = if val == 0.0 { 0.0_f32 } else { val };
            raw_bytes.extend_from_slice(&canon.to_le_bytes());
        }
    }
    hasher.update(&raw_bytes);
    let digest_hex = hex::encode(hasher.finalize());
    let spec_sha16 = digest_hex[..16].to_string();

    let specs_dir = vault_dir.join("deflation_specs");
    let target_path = specs_dir.join(format!("{spec_sha16}.safetensors"));
    if target_path.is_file() && std::fs::metadata(&target_path).is_ok_and(|meta| meta.len() > 0) {
        return Ok((spec_sha16, target_path));
    }

    std::fs::create_dir_all(&specs_dir)?;
    let view = TensorView::new(Dtype::F32, vec![k, d], &raw_bytes).map_err(|err| {
        HarnessInternalError::SafetensorsSidecar {
            path: target_path.display().to_string(),
            detail: format!("invalid TensorView [k={k}, d={d}]: {err}"),
        }
    })?;
    let serialized = safetensors::serialize([("basis", view)], None).map_err(|err| {
        HarnessInternalError::SafetensorsSidecar {
            path: target_path.display().to_string(),
            detail: format!("safetensors serialize failed: {err}"),
        }
    })?;

    let tmp_path = specs_dir.join(format!(
        ".{spec_sha16}.{}.{:?}.tmp",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&tmp_path, &serialized)?;
    if let Err(rename_err) = std::fs::rename(&tmp_path, &target_path) {
        let _ = std::fs::remove_file(&tmp_path);
        if !target_path.is_file() {
            return Err(HarnessInternalError::GuestIo(rename_err));
        }
    }
    Ok((spec_sha16, target_path))
}

/// Persist `basis_rows` to `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` and construct a
/// zero-float-ferry [`Visit41DeflationWireSpec`] (`prior_whitened_vectors: Vec::new()`, `D1`).
pub fn build_deflation_wire_spec_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<Visit41DeflationWireSpec, HarnessInternalError> {
    build_deflation_wire_spec_safetensors_with_gamma(vault_dir, basis_rows, 1.0)
}

pub(crate) fn build_deflation_wire_spec_safetensors_with_gamma(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
    gamma: f64,
) -> Result<Visit41DeflationWireSpec, HarnessInternalError> {
    let (spec_sha16, safetensors_path) =
        persist_deflation_basis_safetensors(vault_dir, basis_rows)?;
    Ok(Visit41DeflationWireSpec {
        gamma,
        prior_whitened_vectors: Vec::new(),
        rut_cosine_threshold: Some(0.98),
        spec_sha16: Some(spec_sha16),
        safetensors_path: Some(safetensors_path),
        safetensors_blob_sha256: None,
        max_rut_lag: DEFAULT_MAX_RUT_LAG,
    })
}

/// Live per-anchor router, attention, cursor, and Stage-A discovery telemetry retained from
/// [`ExoIsaTurnOutput`] across `turns_stream.jsonl`, SQLite (`exo_turns`), and `D1` publication (`B1`, `B4`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExoTurnAnchorTelemetry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_basis_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opcode_margin_logits: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_valid: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub captured_anchor_kinds: Vec<ExoAnchorKind>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchor_valid_mask: Vec<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_mask: BTreeMap<ExoAnchorKind, bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_ids_by_kind: BTreeMap<ExoAnchorKind, i64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_token_indices: BTreeMap<ExoAnchorKind, usize>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_emitted_token_ids: BTreeMap<ExoAnchorKind, u32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub anchor_opcode_margins: BTreeMap<ExoAnchorKind, Option<f32>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top8_expert_fires: Vec<ExoWireExpertFireRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attn_spans: Vec<ExoWireAttnSpanRow>,
}

impl ExoTurnAnchorTelemetry {
    #[must_use]
    pub fn from_turn_output(out: &ExoIsaTurnOutput) -> Option<Self> {
        let lane_basis_sha256 = out
            .deflated_intervention
            .as_ref()
            .map(|iv| iv.lane_basis_sha256.clone());
        let discovery_arm = out
            .discovery_arm
            .or_else(|| out.deflated_intervention.as_ref().map(|iv| iv.arm));
        let built = Self {
            discovery_arm,
            lane_basis_sha256,
            opcode_margin_logits: out.opcode_margin_logits,
            visit41_valid: out.visit41_valid,
            captured_anchor_kinds: out.captured_anchor_kinds.clone(),
            anchor_valid_mask: out.anchor_valid_mask.clone(),
            anchor_mask: out.anchor_mask.clone(),
            anchor_ids_by_kind: out.anchor_ids_by_kind.clone(),
            anchor_token_indices: out.anchor_token_indices.clone(),
            anchor_emitted_token_ids: out.anchor_emitted_token_ids.clone(),
            anchor_opcode_margins: out.anchor_opcode_margins.clone(),
            top8_expert_fires: out.top8_expert_fires.clone(),
            attn_spans: out.attn_spans.clone(),
        };
        if built == Self::default() {
            None
        } else {
            Some(built)
        }
    }

    /// Rebase local staged `anchor_id` values in-place using `id_remap` after `D1` merge (`B4`, `B12`).
    pub fn rebase_anchor_ids(&mut self, id_remap: &BTreeMap<i64, i64>) {
        for aid in self.anchor_ids_by_kind.values_mut() {
            if let Some(&global_id) = id_remap.get(aid) {
                *aid = global_id;
            }
        }
        for row in &mut self.top8_expert_fires {
            if let Some(&global_id) = id_remap.get(&row.anchor_id) {
                row.anchor_id = global_id;
            }
        }
        for row in &mut self.attn_spans {
            if let Some(&global_id) = id_remap.get(&row.anchor_id) {
                row.anchor_id = global_id;
            }
        }
    }
}

/// Token-indexed `[token_lo, token_hi)` phase/bank span emitted inside [`ActorTurnStreamRecord`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PenSpanWindow {
    pub step_index: usize,
    pub phase: RelayPhase,
    pub pen: PenOwner,
    pub producer_bank: Option<CartridgeBank>,
    pub consumer_bank: CartridgeBank,
    pub token_lo: usize,
    pub token_hi: usize,
    #[serde(default)]
    pub thinking_budget_forced: bool,
}

// v1 SQLite trace rows use empty text for an unrecorded coordinate. Also accept
// null and omitted fields in historical JSON and preserve every nonempty string.
fn raw_vcs_coordinate<'de, D: serde::Deserializer<'de>>(de: D) -> Result<String, D::Error> {
    Ok(Option::<String>::deserialize(de)?.unwrap_or_default())
}

/// Attempt that exhausted a deliberation budget before a channel was selected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "termination", rename = "thinking_budget_aborted")]
pub struct AbortedActorTurn {
    pub global_step: u32,
    pub actor_id: ActorId,
    pub parent_actor_id: Option<ActorId>,
    pub turn_id: TurnId,
    pub role_stance: ExoRoleStance,
    pub phase: portia_core::exo::ExoThinkingPhase,
    pub budget: usize,
    pub rng_seed: u64,
    pub effort: portia_core::TmlReasoningEffort,
    pub wire_profile: portia_core::exo::ExoWireProfile,
}

const fn legacy_termination() -> portia_core::exo::ExoTurnTerminationKind {
    portia_core::exo::ExoTurnTerminationKind::Clean
}

/// Streaming per-turn telemetry record emitted by [`super::ActorScheduler`] into `turns_stream.jsonl` and
/// SQLite (`exo_turns`) with zero `2,304`-float vectors (`D1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActorTurnStreamRecord {
    pub global_step: u32,
    pub actor_id: ActorId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_actor_id: Option<ActorId>,
    pub turn_id: TurnId,
    pub role_stance: ExoRoleStance,
    pub channel: ExoChannel,
    pub bank_spans: Vec<PenSpanWindow>,
    #[serde(default, deserialize_with = "raw_vcs_coordinate")]
    pub pre_turn_jj_op_id: String,
    #[serde(default, deserialize_with = "raw_vcs_coordinate")]
    pub jj_op_id: String,
    #[serde(default, deserialize_with = "raw_vcs_coordinate")]
    pub jj_commit_id: String,
    pub rng_seed: u64,
    pub posture_after: WorktreePosture,
    pub outcome_ok: bool,
    #[serde(default)]
    pub thinking_budget_forced: bool,
    #[serde(default)]
    pub turn_origin: portia_core::exo::ExoTurnOrigin,
    #[serde(default)]
    pub wire_profile: portia_core::exo::ExoWireProfile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_provenance: Option<portia_core::exo::lab_bridge::D1CaptureProvenance>,
    #[serde(default = "legacy_termination")]
    pub termination: portia_core::exo::ExoTurnTerminationKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deflation_spec_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit41_anchor_id: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v41_whitened_max_lag4_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub l23_clause_attn_mass: Vec<f32>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub opcode_logits_13: BTreeMap<ExoChannel, f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_telemetry: Option<ExoTurnAnchorTelemetry>,
}

/// Sort finite measured `13`-opcode coda logits descending (`(logit_desc, channel_asc)`) and keep top-5 (`M-5a`).
#[must_use]
pub fn top5_opcode_logits_from_map(logits: &BTreeMap<ExoChannel, f32>) -> Vec<(ExoChannel, f32)> {
    let mut finite: Vec<(ExoChannel, f32)> = logits
        .iter()
        .filter_map(|(&ch, &val)| val.is_finite().then_some((ch, val)))
        .collect();
    finite.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    finite.truncate(5);
    finite
}
