//! Pure-Rust Apache Arrow/Parquet (`zstd`) + `safetensors` (`bf16`) `D1` bundle reader, writer,
//! natural-key upserter, `h0_pass` backfiller, generational SHA-256 verifier, and zero-leak
//! lock-table steward (`portia_compiler::inkling::d1_bundle`, `[R2-15]` & `[R2-30c]`).
//!
//! Submodules (`7 <= 8` `.rs` files):
//! - [`lock`]: Zero-`Box::leak` thread-reentrant `Condvar` + `Weak` lock table paired with OS `.d1.lock` `flock`.
//! - [`manifest`]: Single-resolution `current` -> `generations/gen_<uuid>` pinning, `64 KiB` streaming SHA-256
//!   member verification against `generation_manifest.json`, and age+count-gated generation cleanup.
//! - [`parquet_io`]: Arrow schemas, zero-float-vector schema guard, atomic Parquet writer, and open-FD Parquet readers.
//! - [`states_io`]: `D1StatesTensors`, open-FD `HydratedLabStatesBundle` loader, atomic writer, and orphan truncator.
//! - [`publish`]: `validate_d1_bundle_dir`, `load_hydrated_d1_bundle`, `write_d1_bundle`, `append_or_upsert_d1_bundle`,
//!   `merge_episode_d1_bundle_into_root`, and `backfill_d1_h0_pass_parquet`.

pub mod lock;
pub mod manifest;
pub mod parquet_io;
pub mod publish;
pub mod states_io;

#[cfg(test)]
mod tests;

pub use lock::{
    acquire_d1_bundle_lock, inproc_d1_lock_table_entries_under, inproc_d1_lock_table_live_len,
    D1BundleLockGuard,
};
pub use manifest::{
    resolve_d1_bundle_read_paths, verify_d1_generation_manifest, D1BundleValidationReport,
    D1GenerationManifest, D1ManifestVerifyError, D1_BUNDLE_SCHEMA_VERSION,
    D1_GENERATION_MANIFEST_FILENAME, D1_MIN_GENERATION_PRUNE_AGE, D1_MIN_RETAINED_GENERATIONS,
};
pub use parquet_io::{
    d1_anchors_arrow_schema, d1_attn_spans_arrow_schema, d1_expert_fires_arrow_schema,
    pad_or_trim_top8, read_d1_anchors_parquet, read_d1_attn_spans_parquet,
    read_d1_expert_fires_parquet, validate_zero_float_vector_columns,
};
pub use publish::{
    append_or_upsert_d1_bundle, backfill_d1_h0_pass_parquet, load_hydrated_d1_bundle,
    merge_episode_d1_bundle_into_root, validate_d1_bundle_dir, write_d1_bundle,
};
pub use states_io::{
    read_d1_states_safetensors, truncate_d1_states_safetensors_to_anchors, D1StatesTensors,
};

use super::{D1AnchorRecord, InklingCompilerError, INKLING_HIDDEN_SIZE};
use portia_core::coords::{RecurrentLoopTopology, VisitStepIndex};
use portia_core::exo::{
    D1AnchorKind, D1ExperimentArm, EpisodeH0Verdict, ProcessExitState, RepoSlug, RouteScoreDomain,
    TrajectoryRole, WorkspaceMutationState,
};
use portia_core::{
    AnchorId, AnchorParent, ExoRoleStance, ExpertIndex, LayerIndex, TokenId, TokenOffset,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Fixed width for `expert_fires.parquet` router top-k arrays.
pub const D1_TOP_K_EXPERTS_FIXED_WIDTH: usize = 8;

/// Right-padding sentinel for `top8_ids` in `expert_fires.parquet`.
pub const D1_PAD_EXPERT_ID_U8: u8 = 255;

/// Canonical `arm` values accepted in `anchors.parquet`.
pub const D1_VALID_ARMS: [&str; 4] = ["stock", "sham", "patch", "exomonad"];

/// Canonical `anchor_kind` values accepted in `anchors.parquet` (5 decision hinges + 3 Phenomenon Vault kinds).
pub const D1_ALL_BUNDLE_ANCHOR_KINDS: [&str; 8] = [
    "turn_open_think",
    "cot_mid_realization",
    "cot_end_handoff",
    "code_fence_hinge",
    "post_probe_digest",
    "opcode_cursor",
    "k_div_pre_cursor",
    "k_div",
];

static TMP_SEQ_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn generate_generation_uuid_hex() -> String {
    let mut bytes = [0u8; 16];
    let mut filled = false;
    if let Ok(mut urandom) = File::open("/dev/urandom") {
        if urandom.read_exact(&mut bytes).is_ok() {
            filled = true;
        }
    }
    if !filled {
        let mut h = Sha256::new();
        h.update(std::process::id().to_le_bytes());
        h.update(TMP_SEQ_COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        if let Ok(dur) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            h.update(dur.as_nanos().to_le_bytes());
        }
        let digest = h.finalize();
        bytes.copy_from_slice(&digest[..16]);
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut out = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn fsync_dir_best_effort(dir: &Path) {
    if let Ok(f) = File::open(dir) {
        let _ = f.sync_all();
    }
}

pub(crate) fn hardlink_or_copy_atomic(src: &Path, dest: &Path) -> Result<(), InklingCompilerError> {
    let tmp = sibling_tmp_path(dest);
    let _ = std::fs::remove_file(&tmp);
    if std::fs::hard_link(src, &tmp).is_err() {
        std::fs::copy(src, &tmp).map_err(|e| {
            bundle_io_err(
                dest,
                format!("copying {} -> {}: {e}", src.display(), tmp.display()),
            )
        })?;
        if let Ok(f) = OpenOptions::new().write(true).open(&tmp) {
            let _ = f.sync_all();
        }
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        bundle_io_err(
            dest,
            format!("renaming {} -> {}: {e}", tmp.display(), dest.display()),
        )
    })
}

pub(crate) fn bundle_io_err(path: &Path, detail: impl Into<String>) -> InklingCompilerError {
    InklingCompilerError::SkeletonIo {
        path: path.to_path_buf(),
        detail: detail.into(),
    }
}

pub(crate) fn sibling_tmp_path(dest: &Path) -> PathBuf {
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("bundle.artifact");
    let seq = TMP_SEQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tid = format!("{:?}", std::thread::current().id());
    let tid_digits: String = tid.chars().filter(char::is_ascii_alphanumeric).collect();
    dest.with_file_name(format!(
        ".{file_name}.tmp.{}.{tid_digits}.{seq}",
        std::process::id()
    ))
}

/// Normalize `anchor_kind` (`"post_probe_turn"` -> `"post_probe_digest"`) and parse into [`D1AnchorKind`].
pub fn normalize_d1_anchor_kind(raw: &str) -> Result<D1AnchorKind, InklingCompilerError> {
    raw.parse::<D1AnchorKind>()
        .map_err(|_| InklingCompilerError::InvalidSpec {
            context: "normalize_d1_anchor_kind",
            reason: format!(
                "invalid anchor_kind {raw:?}; expected one of {D1_ALL_BUNDLE_ANCHOR_KINDS:?}"
            ),
        })
}

/// Validate strict `arm` taxonomy (`stock | sham | patch | exomonad`) into [`D1ExperimentArm`].
pub fn normalize_d1_arm_name(raw: &str) -> Result<D1ExperimentArm, InklingCompilerError> {
    raw.parse::<D1ExperimentArm>()
        .map_err(|_| InklingCompilerError::InvalidSpec {
            context: "normalize_d1_arm_name",
            reason: format!("invalid arm {raw:?}; expected one of {D1_VALID_ARMS:?}"),
        })
}

pub(crate) fn validate_inkling_visit_and_layer(
    visit_idx: VisitStepIndex,
    layer: Option<LayerIndex>,
    context: &'static str,
) -> Result<(), InklingCompilerError> {
    let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    let max_visits = topo.total_visit_steps();
    if visit_idx.get() >= max_visits {
        return Err(InklingCompilerError::InvalidSpec {
            context,
            reason: format!(
                "visit_idx={} out of 0..{max_visits} INKLING_2_MINI_3PASS bounds",
                visit_idx.get()
            ),
        });
    }
    if let Some(lyr) = layer {
        let max_layers = topo.total_physical_layers();
        if lyr.get() >= max_layers {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!(
                    "layer={} out of 0..{max_layers} INKLING_2_MINI_3PASS bounds",
                    lyr.get()
                ),
            });
        }
    }
    Ok(())
}

pub(crate) fn parse_and_strip_top8_pairs(
    raw_ids: &[u8],
    raw_weights: &[f32],
    context: &'static str,
) -> Result<(Vec<ExpertIndex>, Vec<f32>), InklingCompilerError> {
    if raw_ids.len() != raw_weights.len() {
        return Err(InklingCompilerError::DimensionMismatch {
            context,
            expected: raw_ids.len(),
            actual: raw_weights.len(),
        });
    }
    if raw_ids.len() > D1_TOP_K_EXPERTS_FIXED_WIDTH {
        return Err(InklingCompilerError::InvalidSpec {
            context,
            reason: format!(
                "top8 length {} exceeds fixed width {D1_TOP_K_EXPERTS_FIXED_WIDTH}",
                raw_ids.len()
            ),
        });
    }
    let mut ids = Vec::with_capacity(raw_ids.len());
    let mut weights = Vec::with_capacity(raw_weights.len());
    for (&raw_id, &w) in raw_ids.iter().zip(raw_weights.iter()) {
        if !w.is_finite() {
            return Err(InklingCompilerError::NonFinite { context });
        }
        if raw_id == D1_PAD_EXPERT_ID_U8 {
            continue;
        }
        if raw_id >= ExpertIndex::INKLING_BASE_EXPERT_COUNT {
            return Err(InklingCompilerError::InvalidSpec {
                context,
                reason: format!(
                    "expert_id={raw_id} out of Inkling base range 0..{} (and != {D1_PAD_EXPERT_ID_U8} pad sentinel)",
                    ExpertIndex::INKLING_BASE_EXPERT_COUNT
                ),
            });
        }
        if let Some(eid) = ExpertIndex::from_parquet_u8(raw_id) {
            ids.push(eid);
            weights.push(w);
        }
    }
    Ok((ids, weights))
}

#[derive(Deserialize)]
struct RawD1ExpertFireRecordWire {
    anchor_id: AnchorId,
    visit_idx: VisitStepIndex,
    layer: LayerIndex,
    top8_ids: Vec<u8>,
    top8_weights: Vec<f32>,
}

/// Single `(anchor_id, visit_idx, layer)` router top-8 row in `expert_fires.parquet`.
///
/// JSON/serde [`Deserialize`] strips `255` right-pad sentinels cleanly into `Vec<ExpertIndex>`,
/// rejects out-of-range non-`255` expert indices (`>= 128 && != 255`), rejects non-finite weights,
/// and enforces `visit_idx < 48` & `layer < 24` (`RecurrentLoopTopology::INKLING_2_MINI_3PASS`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct D1ExpertFireRecord {
    pub anchor_id: AnchorId,
    pub visit_idx: VisitStepIndex,
    pub layer: LayerIndex,
    pub top8_ids: Vec<ExpertIndex>,
    pub top8_weights: Vec<f32>,
}

impl<'de> Deserialize<'de> for D1ExpertFireRecord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawD1ExpertFireRecordWire::deserialize(deserializer)?;
        validate_inkling_visit_and_layer(
            raw.visit_idx,
            Some(raw.layer),
            "D1ExpertFireRecord::deserialize",
        )
        .map_err(serde::de::Error::custom)?;
        let (top8_ids, top8_weights) = parse_and_strip_top8_pairs(
            &raw.top8_ids,
            &raw.top8_weights,
            "D1ExpertFireRecord::deserialize",
        )
        .map_err(serde::de::Error::custom)?;
        Ok(Self {
            anchor_id: raw.anchor_id,
            visit_idx: raw.visit_idx,
            layer: raw.layer,
            top8_ids,
            top8_weights,
        })
    }
}

#[derive(Deserialize)]
struct RawD1AttnSpanRecordWire {
    anchor_id: AnchorId,
    visit_idx: VisitStepIndex,
    head_id: u8,
    span_kind: String,
    attn_mass: f32,
}

/// Single `(anchor_id, visit_idx, head_id, span_kind)` Global-hub row in `attn_spans.parquet`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct D1AttnSpanRecord {
    pub anchor_id: AnchorId,
    pub visit_idx: VisitStepIndex,
    pub head_id: u8,
    pub span_kind: String,
    pub attn_mass: f32,
}

impl<'de> Deserialize<'de> for D1AttnSpanRecord {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = RawD1AttnSpanRecordWire::deserialize(deserializer)?;
        validate_inkling_visit_and_layer(raw.visit_idx, None, "D1AttnSpanRecord::deserialize")
            .map_err(serde::de::Error::custom)?;
        if !raw.attn_mass.is_finite() {
            return Err(serde::de::Error::custom(format!(
                "non-finite attn_mass={} in D1AttnSpanRecord",
                raw.attn_mass
            )));
        }
        Ok(Self {
            anchor_id: raw.anchor_id,
            visit_idx: raw.visit_idx,
            head_id: raw.head_id,
            span_kind: raw.span_kind,
            attn_mass: raw.attn_mass,
        })
    }
}

/// Incoming anchor row for [`append_or_upsert_d1_bundle`], preserving optional `requested_anchor_id`
/// and signed `parent_anchor_id` (such as `-1` sentinel parent links) for `id_remap` resolution.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct D1IncomingAnchor {
    pub requested_anchor_id: Option<i64>,
    pub parent_anchor_id: Option<i64>,
    pub run_id: Option<String>,
    pub task_id: Option<String>,
    pub arm: Option<String>,
    pub habitat: Option<String>,
    pub actor_id: Option<String>,
    pub role_stance: Option<String>,
    pub turn_seq: Option<i32>,
    pub anchor_kind: Option<String>,
    pub tok_idx: Option<i32>,
    pub channel: Option<String>,
    pub exit_code: Option<i32>,
    pub mutated: Option<bool>,
    pub bounced: Option<bool>,
    pub kv_tokens: Option<i32>,
    pub orient_entropy_nats: Option<f32>,
    pub opcode_margin_logits: Option<f32>,
    pub v41_whitened_max_lag4_cos: Option<f32>,
    pub h0_pass: Option<bool>,
    pub payload_preview: Option<String>,
    pub obs_preview: Option<String>,
    pub actor_path: Option<String>,
    pub route_score_domain: Option<String>,
    pub emitted_token_id: Option<i32>,
    pub phenomenon_tag: Option<String>,
    pub repo_slug: Option<String>,
    pub trajectory_role: Option<String>,
}

impl TryFrom<&D1AnchorRecord> for D1IncomingAnchor {
    type Error = InklingCompilerError;

    fn try_from(rec: &D1AnchorRecord) -> Result<Self, Self::Error> {
        let turn_seq =
            i32::try_from(rec.turn_seq).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::try_from::turn_seq",
                reason: format!("turn_seq {} overflows Int32", rec.turn_seq),
            })?;
        let tok_idx =
            i32::try_from(rec.tok_idx.get()).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::try_from::tok_idx",
                reason: format!("tok_idx {} overflows Int32", rec.tok_idx),
            })?;
        let kv_tokens =
            i32::try_from(rec.kv_tokens).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::try_from::kv_tokens",
                reason: format!("kv_tokens {} overflows Int32", rec.kv_tokens),
            })?;
        let emitted_token_id = match rec.emitted_token_id {
            Some(t) => Some(i32::try_from(t.get()).map_err(|_| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::try_from::emitted_token_id",
                    reason: format!("emitted_token_id {} overflows Int32", t),
                }
            })?),
            None => None,
        };
        Ok(Self {
            requested_anchor_id: Some(rec.anchor_id.as_i64()),
            parent_anchor_id: rec.parent_anchor_id.to_optional_i64(),
            run_id: Some(rec.run_id.clone()),
            task_id: Some(rec.task_id.clone()),
            arm: Some(rec.arm.as_str().to_string()),
            habitat: Some(rec.habitat.clone()),
            actor_id: Some(rec.actor_id.clone()),
            role_stance: Some(rec.role_stance.as_str().to_string()),
            turn_seq: Some(turn_seq),
            anchor_kind: Some(rec.anchor_kind.as_str().to_string()),
            tok_idx: Some(tok_idx),
            channel: Some(rec.channel.clone()),
            exit_code: rec.exit_code(),
            mutated: rec.mutated(),
            bounced: Some(rec.bounced),
            kv_tokens: Some(kv_tokens),
            orient_entropy_nats: rec.orient_entropy_nats,
            opcode_margin_logits: rec.opcode_margin_logits,
            v41_whitened_max_lag4_cos: rec.v41_whitened_max_lag4_cos,
            h0_pass: rec.effective_h0_pass(),
            payload_preview: Some(rec.payload_preview.clone()),
            obs_preview: Some(rec.obs_preview.clone()),
            actor_path: rec.actor_path.clone(),
            route_score_domain: rec
                .route_score_domain
                .as_ref()
                .map(RouteScoreDomain::to_wire_string),
            emitted_token_id,
            phenomenon_tag: rec.phenomenon_tag.clone(),
            repo_slug: rec.repo_slug.as_ref().map(|s| s.as_str().to_string()),
            trajectory_role: Some(rec.trajectory_role.to_wire_string()),
        })
    }
}

impl D1IncomingAnchor {
    /// Parse a JSON object matching `bundle_io.py:append-json` wire format, failing closed
    /// on out-of-range integers, wrong value types, or non-finite floats.
    pub fn from_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = val
            .as_object()
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::from_json_value",
                reason: "expected JSON object for anchor row".to_string(),
            })?;
        let get_i64 = |k: &'static str| -> Result<Option<i64>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v
                    .as_i64()
                    .map(Some)
                    .ok_or_else(|| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("expected i64 for `{k}`, got {v}"),
                    }),
            }
        };
        let get_i32 = |k: &'static str| -> Result<Option<i32>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let i = v
                        .as_i64()
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: k,
                            reason: format!("expected integer for `{k}`, got {v}"),
                        })?;
                    let c = i32::try_from(i).map_err(|_| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("`{k}` value {i} out of Int32 range"),
                    })?;
                    Ok(Some(c))
                }
            }
        };
        let get_f32 = |k: &'static str| -> Result<Option<f32>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    let f = v
                        .as_f64()
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: k,
                            reason: format!("expected float for `{k}`, got {v}"),
                        })? as f32;
                    if !f.is_finite() {
                        return Err(InklingCompilerError::NonFinite { context: k });
                    }
                    Ok(Some(f))
                }
            }
        };
        let get_bool = |k: &'static str| -> Result<Option<bool>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => v
                    .as_bool()
                    .map(Some)
                    .ok_or_else(|| InklingCompilerError::InvalidSpec {
                        context: k,
                        reason: format!("expected bool for `{k}`, got {v}"),
                    }),
            }
        };
        let get_str = |k: &'static str| -> Result<Option<String>, InklingCompilerError> {
            match obj.get(k) {
                None | Some(serde_json::Value::Null) => Ok(None),
                Some(v) => {
                    v.as_str()
                        .map(|s| Some(s.to_owned()))
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: k,
                            reason: format!("expected string for `{k}`, got {v}"),
                        })
                }
            }
        };
        let get_nonempty_str = |k: &'static str| -> Result<Option<String>, InklingCompilerError> {
            Ok(get_str(k)?.filter(|s| !s.is_empty()))
        };

        let run_id = match get_nonempty_str("run_id")? {
            Some(r) => Some(r),
            None => get_nonempty_str("episode_id")?,
        };
        let turn_seq = match get_i32("turn_seq")? {
            Some(t) => Some(t),
            None => get_i32("turn_id")?,
        };

        Ok(Self {
            requested_anchor_id: get_i64("anchor_id")?,
            parent_anchor_id: get_i64("parent_anchor_id")?,
            run_id,
            task_id: get_str("task_id")?,
            arm: get_str("arm")?,
            habitat: get_str("habitat")?,
            actor_id: get_str("actor_id")?,
            role_stance: get_str("role_stance")?,
            turn_seq,
            anchor_kind: get_str("anchor_kind")?,
            tok_idx: get_i32("tok_idx")?,
            channel: get_str("channel")?,
            exit_code: get_i32("exit_code")?,
            mutated: get_bool("mutated")?,
            bounced: get_bool("bounced")?,
            kv_tokens: get_i32("kv_tokens")?,
            orient_entropy_nats: get_f32("orient_entropy_nats")?,
            opcode_margin_logits: get_f32("opcode_margin_logits")?,
            v41_whitened_max_lag4_cos: get_f32("v41_whitened_max_lag4_cos")?,
            h0_pass: get_bool("h0_pass")?,
            payload_preview: get_str("payload_preview")?,
            obs_preview: get_str("obs_preview")?,
            actor_path: get_nonempty_str("actor_path")?,
            route_score_domain: get_nonempty_str("route_score_domain")?,
            emitted_token_id: get_i32("emitted_token_id")?,
            phenomenon_tag: get_nonempty_str("phenomenon_tag")?,
            repo_slug: get_nonempty_str("repo_slug")?,
            trajectory_role: get_nonempty_str("trajectory_role")?,
        })
    }

    pub(crate) fn apply_upsert_onto(
        &self,
        target: &mut D1AnchorRecord,
    ) -> Result<(), InklingCompilerError> {
        if let Some(pid) = self.parent_anchor_id {
            let p_aid = AnchorId::try_from(pid).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::parent_anchor_id",
                reason: format!("negative parent_anchor_id={pid} after remapping"),
            })?;
            target.parent_anchor_id = AnchorParent::ChildOf(p_aid);
        }
        if let Some(ref v) = self.run_id {
            if !v.is_empty() {
                target.run_id.clone_from(v);
            }
        }
        if let Some(ref v) = self.task_id {
            if !v.is_empty() {
                target.task_id.clone_from(v);
            }
        }
        if let Some(ref v) = self.arm {
            target.arm = normalize_d1_arm_name(v)?;
        }
        if let Some(ref v) = self.habitat {
            if !v.is_empty() {
                target.habitat.clone_from(v);
            }
        }
        if let Some(ref v) = self.actor_id {
            if !v.is_empty() {
                target.actor_id.clone_from(v);
            }
        }
        if let Some(ref v) = self.role_stance {
            if !v.is_empty() {
                target.role_stance = ExoRoleStance::parse_flexible(v).ok_or_else(|| {
                    InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::role_stance",
                        reason: format!("invalid role_stance {v:?}"),
                    }
                })?;
            }
        }
        if let Some(v) = self.turn_seq {
            target.turn_seq = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::turn_seq",
                reason: format!("negative turn_seq={v}"),
            })?;
        }
        if let Some(ref v) = self.anchor_kind {
            if !v.is_empty() {
                target.anchor_kind = normalize_d1_anchor_kind(v)?;
            }
        }
        if let Some(v) = self.tok_idx {
            target.tok_idx =
                TokenOffset::try_from(i64::from(v)).map_err(|_| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::tok_idx",
                    reason: format!("negative tok_idx={v}"),
                })?;
        }
        if let Some(ref v) = self.channel {
            if !v.is_empty() {
                target.channel.clone_from(v);
            }
        }
        if let Some(ec) = self.exit_code {
            target.process_exit = ProcessExitState::Exited(ec);
        }
        if let Some(m) = self.mutated {
            target.tree_mutation = WorkspaceMutationState::from_optional_bool(Some(m));
        }
        if let Some(v) = self.bounced {
            target.bounced = v;
        }
        if let Some(v) = self.kv_tokens {
            target.kv_tokens = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::kv_tokens",
                reason: format!("negative kv_tokens={v}"),
            })?;
        }
        if let Some(v) = self.orient_entropy_nats {
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "D1IncomingAnchor::orient_entropy_nats",
                });
            }
            target.orient_entropy_nats = Some(v);
        }
        if let Some(v) = self.opcode_margin_logits {
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "D1IncomingAnchor::opcode_margin_logits",
                });
            }
            target.opcode_margin_logits = Some(v);
        }
        if let Some(v) = self.v41_whitened_max_lag4_cos {
            if !v.is_finite() {
                return Err(InklingCompilerError::NonFinite {
                    context: "D1IncomingAnchor::v41_whitened_max_lag4_cos",
                });
            }
            target.v41_whitened_max_lag4_cos = Some(v);
        }
        if let Some(v) = self.h0_pass {
            target.set_h0_pass(Some(v));
        }
        if let Some(ref v) = self.payload_preview {
            if !v.is_empty() {
                target.payload_preview.clone_from(v);
            }
        }
        if let Some(ref v) = self.obs_preview {
            if !v.is_empty() {
                target.obs_preview.clone_from(v);
            }
        }
        if let Some(ref v) = self.actor_path {
            if !v.is_empty() {
                target.actor_path = Some(v.clone());
            }
        }
        if let Some(ref v) = self.route_score_domain {
            if !v.is_empty() {
                target.route_score_domain =
                    Some(v.parse::<RouteScoreDomain>().map_err(|e| {
                        InklingCompilerError::InvalidSpec {
                            context: "D1IncomingAnchor::route_score_domain",
                            reason: e.to_string(),
                        }
                    })?);
            }
        }
        if let Some(v) = self.emitted_token_id {
            let tid = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::emitted_token_id",
                reason: format!("negative emitted_token_id={v}"),
            })?;
            target.emitted_token_id = Some(TokenId::new(tid));
        }
        if let Some(ref v) = self.phenomenon_tag {
            if !v.is_empty() {
                target.phenomenon_tag = Some(v.clone());
            }
        }
        if let Some(ref v) = self.repo_slug {
            if !v.trim().is_empty() {
                target.repo_slug = Some(RepoSlug::try_new(v).map_err(|e| {
                    InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::repo_slug",
                        reason: e.to_string(),
                    }
                })?);
            }
        }
        if let Some(ref v) = self.trajectory_role {
            if !v.trim().is_empty() {
                target.trajectory_role = v.parse::<TrajectoryRole>().map_err(|e| {
                    InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::trajectory_role",
                        reason: e.to_string(),
                    }
                })?;
            }
        }
        Ok(())
    }

    pub(crate) fn into_record_with_id(
        self,
        assigned_id: usize,
        id_remap: &HashMap<i64, usize>,
    ) -> Result<D1AnchorRecord, InklingCompilerError> {
        let parent_anchor_id = match self.parent_anchor_id {
            None => AnchorParent::Root,
            Some(raw_pid) => {
                let mapped = if let Some(&remapped) = id_remap.get(&raw_pid) {
                    remapped
                } else {
                    usize::try_from(raw_pid).map_err(|_| InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::parent_anchor_id",
                        reason: format!(
                            "unresolved negative parent_anchor_id={raw_pid} at anchor_id={assigned_id}"
                        ),
                    })?
                };
                if mapped == assigned_id {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "D1IncomingAnchor::parent_anchor_id",
                        reason: format!(
                            "anchor_id={assigned_id} cannot have self-referential parent_anchor_id"
                        ),
                    });
                }
                AnchorParent::ChildOf(AnchorId::new(mapped as u64))
            }
        };
        let run_id = self
            .run_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_string());
        let task_id = self
            .task_id
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::task_id",
                reason: "missing required `task_id` on anchor record".to_string(),
            })?;
        let arm = match self.arm {
            Some(ref raw_arm) => normalize_d1_arm_name(raw_arm)?,
            None => D1ExperimentArm::Stock,
        };
        let habitat = self.habitat.unwrap_or_else(|| "swe".to_string());
        let actor_id = self
            .actor_id
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "root".to_string());
        let role_raw = self
            .role_stance
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "implementer".to_string());
        let role_stance = ExoRoleStance::parse_flexible(&role_raw).ok_or_else(|| {
            InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::role_stance",
                reason: format!("invalid role_stance {role_raw:?}"),
            }
        })?;
        let raw_turn = self.turn_seq.unwrap_or(0);
        let turn_seq =
            u32::try_from(raw_turn).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::turn_seq",
                reason: format!("negative turn_seq={raw_turn}"),
            })?;
        let anchor_kind =
            normalize_d1_anchor_kind(self.anchor_kind.as_deref().unwrap_or("cot_end_handoff"))?;
        let raw_tok = self.tok_idx.unwrap_or(0);
        let tok_idx =
            TokenOffset::try_from(i64::from(raw_tok)).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::tok_idx",
                reason: format!("negative tok_idx={raw_tok}"),
            })?;
        let channel = self
            .channel
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "content_text".to_string());
        let raw_kv = self.kv_tokens.unwrap_or(0);
        let kv_tokens =
            u32::try_from(raw_kv).map_err(|_| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAnchor::kv_tokens",
                reason: format!("negative kv_tokens={raw_kv}"),
            })?;
        for (ctx, val) in [
            (
                "D1IncomingAnchor::orient_entropy_nats",
                self.orient_entropy_nats,
            ),
            (
                "D1IncomingAnchor::opcode_margin_logits",
                self.opcode_margin_logits,
            ),
            (
                "D1IncomingAnchor::v41_whitened_max_lag4_cos",
                self.v41_whitened_max_lag4_cos,
            ),
        ] {
            if let Some(v) = val {
                if !v.is_finite() {
                    return Err(InklingCompilerError::NonFinite { context: ctx });
                }
            }
        }
        let route_score_domain = match self.route_score_domain.filter(|s| !s.trim().is_empty()) {
            Some(s) => Some(s.parse::<RouteScoreDomain>().map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::route_score_domain",
                    reason: e.to_string(),
                }
            })?),
            None => None,
        };
        let emitted_token_id = match self.emitted_token_id {
            Some(v) => {
                let tid = u32::try_from(v).map_err(|_| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::emitted_token_id",
                    reason: format!("negative emitted_token_id={v}"),
                })?;
                Some(TokenId::new(tid))
            }
            None => None,
        };

        let repo_slug = match self.repo_slug.filter(|s| !s.trim().is_empty()) {
            Some(raw_slug) => Some(RepoSlug::try_new(&raw_slug).map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::repo_slug",
                    reason: e.to_string(),
                }
            })?),
            None => None,
        };
        let trajectory_role = match self.trajectory_role.filter(|s| !s.trim().is_empty()) {
            Some(raw_role) => raw_role.parse::<TrajectoryRole>().map_err(|e| {
                InklingCompilerError::InvalidSpec {
                    context: "D1IncomingAnchor::trajectory_role",
                    reason: e.to_string(),
                }
            })?,
            None => TrajectoryRole::PrimaryEpisode,
        };

        Ok(D1AnchorRecord {
            anchor_id: AnchorId::new(assigned_id as u64),
            parent_anchor_id,
            run_id,
            task_id,
            arm,
            habitat,
            actor_id,
            role_stance,
            turn_seq,
            anchor_kind,
            tok_idx,
            channel,
            process_exit: ProcessExitState::from_optional_i32(self.exit_code),
            tree_mutation: WorkspaceMutationState::from_optional_bool(self.mutated),
            episode_verdict: EpisodeH0Verdict::from_optional_bool(self.h0_pass),
            bounced: self.bounced.unwrap_or(false),
            kv_tokens,
            orient_entropy_nats: self.orient_entropy_nats,
            opcode_margin_logits: self.opcode_margin_logits,
            v41_whitened_max_lag4_cos: self.v41_whitened_max_lag4_cos,
            payload_preview: self.payload_preview.unwrap_or_default(),
            obs_preview: self.obs_preview.unwrap_or_default(),
            actor_path: self.actor_path.filter(|s| !s.is_empty()),
            route_score_domain,
            emitted_token_id,
            phenomenon_tag: self.phenomenon_tag.filter(|s| !s.is_empty()),
            repo_slug,
            trajectory_role,
        })
    }
}

/// Incoming `expert_fires` row with signed `anchor_id` before `id_remap` resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct D1IncomingExpertFire {
    pub anchor_id: i64,
    pub visit_idx: VisitStepIndex,
    pub layer: LayerIndex,
    pub top8_ids: Vec<ExpertIndex>,
    pub top8_weights: Vec<f32>,
}

impl D1IncomingExpertFire {
    pub fn from_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = val
            .as_object()
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::from_json_value",
                reason: "expected JSON object for expert_fire".to_string(),
            })?;
        let anchor_id = obj
            .get("anchor_id")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::anchor_id",
                reason: "missing `anchor_id`".to_string(),
            })?;
        let visit_u8 = obj
            .get("visit_idx")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::visit_idx",
                reason: "invalid u8 `visit_idx`".to_string(),
            })?;
        let layer_u8 = obj
            .get("layer")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::layer",
                reason: "invalid u8 `layer`".to_string(),
            })?;
        let visit_idx = VisitStepIndex::new(usize::from(visit_u8));
        let layer = LayerIndex::new(usize::from(layer_u8));
        validate_inkling_visit_and_layer(
            visit_idx,
            Some(layer),
            "D1IncomingExpertFire::from_json_value",
        )?;
        let ids_arr = obj
            .get("top8_ids")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::top8_ids",
                reason: "missing `top8_ids` array".to_string(),
            })?;
        let weights_arr = obj
            .get("top8_weights")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingExpertFire::top8_weights",
                reason: "missing `top8_weights` array".to_string(),
            })?;
        if ids_arr.len() != weights_arr.len() {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1IncomingExpertFire::top8",
                expected: ids_arr.len(),
                actual: weights_arr.len(),
            });
        }
        let mut raw_ids = Vec::with_capacity(ids_arr.len());
        let mut raw_weights = Vec::with_capacity(weights_arr.len());
        for (id_item, w_item) in ids_arr.iter().zip(weights_arr.iter()) {
            let v = id_item
                .as_u64()
                .and_then(|x| u8::try_from(x).ok())
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingExpertFire::top8_ids",
                    reason: format!("expert_id {id_item} out of uint8 range 0..=255"),
                })?;
            let w = w_item
                .as_f64()
                .ok_or_else(|| InklingCompilerError::InvalidSpec {
                    context: "D1IncomingExpertFire::top8_weights",
                    reason: format!("invalid float weight {w_item}"),
                })? as f32;
            raw_ids.push(v);
            raw_weights.push(w);
        }
        let (top8_ids, top8_weights) = parse_and_strip_top8_pairs(
            &raw_ids,
            &raw_weights,
            "D1IncomingExpertFire::from_json_value",
        )?;
        Ok(Self {
            anchor_id,
            visit_idx,
            layer,
            top8_ids,
            top8_weights,
        })
    }
}

/// Incoming `attn_spans` row with signed `anchor_id` before `id_remap` resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct D1IncomingAttnSpan {
    pub anchor_id: i64,
    pub visit_idx: VisitStepIndex,
    pub head_id: u8,
    pub span_kind: String,
    pub attn_mass: f32,
}

impl D1IncomingAttnSpan {
    pub fn from_json_value(val: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = val
            .as_object()
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::from_json_value",
                reason: "expected JSON object for attn_span".to_string(),
            })?;
        let anchor_id = obj
            .get("anchor_id")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::anchor_id",
                reason: "missing `anchor_id`".to_string(),
            })?;
        let visit_u8 = obj
            .get("visit_idx")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::visit_idx",
                reason: "invalid u8 `visit_idx`".to_string(),
            })?;
        let visit_idx = VisitStepIndex::new(usize::from(visit_u8));
        validate_inkling_visit_and_layer(visit_idx, None, "D1IncomingAttnSpan::from_json_value")?;
        let head_id = obj
            .get("head_id")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| u8::try_from(v).ok())
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::head_id",
                reason: "invalid u8 `head_id`".to_string(),
            })?;
        let span_kind = obj
            .get("span_kind")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::span_kind",
                reason: "missing `span_kind`".to_string(),
            })?
            .to_owned();
        let attn_mass = obj
            .get("attn_mass")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1IncomingAttnSpan::attn_mass",
                reason: "missing float `attn_mass`".to_string(),
            })? as f32;
        if !attn_mass.is_finite() {
            return Err(InklingCompilerError::NonFinite {
                context: "D1IncomingAttnSpan::attn_mass",
            });
        }
        Ok(Self {
            anchor_id,
            visit_idx,
            head_id,
            span_kind,
            attn_mass,
        })
    }
}

/// Request payload for [`append_or_upsert_d1_bundle`].
#[derive(Debug, Clone)]
pub struct D1AppendBundleRequest {
    pub anchors: Vec<D1IncomingAnchor>,
    pub expert_fires: Vec<D1IncomingExpertFire>,
    pub attn_spans: Vec<D1IncomingAttnSpan>,
    pub states: Option<D1StatesTensors>,
    pub site_visits: Option<Vec<i16>>,
    pub hidden_size: usize,
    pub upsert_existing_ids: bool,
    pub extra_metadata: BTreeMap<String, String>,
}

impl Default for D1AppendBundleRequest {
    fn default() -> Self {
        Self {
            anchors: Vec::new(),
            expert_fires: Vec::new(),
            attn_spans: Vec::new(),
            states: None,
            site_visits: None,
            hidden_size: INKLING_HIDDEN_SIZE,
            upsert_existing_ids: true,
            extra_metadata: BTreeMap::new(),
        }
    }
}

impl D1AppendBundleRequest {
    /// Parse a JSON request matching `bundle_io.py append-json`.
    pub fn from_json_value(payload: &serde_json::Value) -> Result<Self, InklingCompilerError> {
        let obj = payload
            .as_object()
            .ok_or_else(|| InklingCompilerError::InvalidSpec {
                context: "D1AppendBundleRequest::from_json_value",
                reason: "expected JSON object".to_string(),
            })?;
        let raw_anchors = obj
            .get("anchors")
            .or_else(|| obj.get("rows"))
            .and_then(serde_json::Value::as_array);
        let mut anchors = Vec::new();
        if let Some(arr) = raw_anchors {
            anchors.reserve(arr.len());
            for item in arr {
                anchors.push(D1IncomingAnchor::from_json_value(item)?);
            }
        }
        let mut expert_fires = Vec::new();
        if let Some(arr) = obj.get("expert_fires").and_then(serde_json::Value::as_array) {
            expert_fires.reserve(arr.len());
            for item in arr {
                expert_fires.push(D1IncomingExpertFire::from_json_value(item)?);
            }
        }
        let mut attn_spans = Vec::new();
        if let Some(arr) = obj.get("attn_spans").and_then(serde_json::Value::as_array) {
            attn_spans.reserve(arr.len());
            for item in arr {
                attn_spans.push(D1IncomingAttnSpan::from_json_value(item)?);
            }
        }
        let site_visits = match obj.get("site_visits").and_then(serde_json::Value::as_array) {
            Some(arr) => {
                let max_visits =
                    RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
                let mut sv = Vec::with_capacity(arr.len());
                for v in arr {
                    let s = v
                        .as_i64()
                        .and_then(|x| i16::try_from(x).ok())
                        .ok_or_else(|| InklingCompilerError::InvalidSpec {
                            context: "D1AppendBundleRequest::site_visits",
                            reason: format!("invalid i16 site_visit {v}"),
                        })?;
                    if s < 0 || s >= max_visits {
                        return Err(InklingCompilerError::InvalidSpec {
                            context: "D1AppendBundleRequest::site_visits",
                            reason: format!("site_visit {s} out of 0..{max_visits} bounds"),
                        });
                    }
                    sv.push(s);
                }
                Some(sv)
            }
            None => None,
        };
        let hidden_size = obj
            .get("hidden_size")
            .and_then(serde_json::Value::as_u64)
            .map_or(INKLING_HIDDEN_SIZE, |v| (v as usize).max(1));
        let upsert_existing_ids = obj
            .get("upsert_existing_ids")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);

        Ok(Self {
            anchors,
            expert_fires,
            attn_spans,
            states: None,
            site_visits,
            hidden_size,
            upsert_existing_ids,
            extra_metadata: BTreeMap::new(),
        })
    }
}
