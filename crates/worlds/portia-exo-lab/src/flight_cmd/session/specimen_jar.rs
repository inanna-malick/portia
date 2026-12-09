//! Compact `< 4 KB` pre-hint specimen bookmarking (`<session_dir>/specimen_jar/turn_<NNN>_pre_hint_specimen.json`)
//! captured automatically before `portia-lab flight inject-turn` mutates or advances a flight session.

use super::*;
use crate::lab_cli::write_json_atomic_persist;
use portia_core::exo::{ExoGuidedTurnMode, KvSlotId, SnapshotId};
use portia_exo::{ExoToolOutcome, PlainBpeEncoder, WorktreePosture};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const FLIGHT_PRE_HINT_SPECIMEN_SCHEMA_VERSION: &str = "portia-flight-pre-hint-specimen-v1";
pub const MAX_PRE_HINT_SPECIMEN_BYTES: usize = 4_096;
const DEFAULT_INTERVENTION_PREVIEW_BYTES: usize = 512;
const MAX_DIFF_TOUCHED_PATHS_SAMPLE: usize = 10;
const MAX_TOUCHED_PATH_CHARS: usize = 72;

/// Format a [`SystemTime`] as an RFC-3339 / ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SS.mmmZ`)
/// using Howard Hinnant's civil-from-days algorithm (`0` external calendar crate dependencies).
#[must_use]
pub(crate) fn format_utc_rfc3339(now: SystemTime) -> String {
    let dur = now.duration_since(UNIX_EPOCH).unwrap_or_default();
    let total_secs = dur.as_secs();
    let millis = dur.subsec_millis();
    let days = (total_secs / 86_400) as i64;
    let sod = total_secs % 86_400;
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

fn truncate_utf8_bytes(raw: &str, max_bytes: usize) -> (&str, bool) {
    if raw.len() <= max_bytes {
        return (raw, false);
    }
    let mut end = max_bytes;
    while end > 0 && !raw.is_char_boundary(end) {
        end -= 1;
    }
    (&raw[..end], true)
}

/// Compact workspace mutation summary extracted from existing persisted turn outcomes (`0` tensor dumps).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightPreHintDiffSummary {
    pub tracked_diff_nonempty_vs_base: bool,
    pub verification_passed: bool,
    pub mutation_epoch: u64,
    pub touched_paths_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub touched_paths_sample: Vec<String>,
}

/// Pure un-hinted session cursor snapshot recorded before applying `flight inject-turn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightPreHintCursor {
    pub actor_id: String,
    pub global_step: u32,
    pub actor_turns_elapsed: u32,
    pub prefix_token_count: usize,
    pub prefix_token_ids_sha256: String,
    pub active_kv_slot: KvSlotId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_ref: Option<SnapshotId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_op_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jj_commit_id: Option<String>,
    pub worktree_posture: WorktreePosture,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_outcome_ok: Option<bool>,
    pub diff_summary: FlightPreHintDiffSummary,
}

/// Separate metadata sub-object isolating the instructor's steering intervention from the pure
/// `pre_hint_cursor` state so end-of-wave autopsies can replay the un-hinted prefix cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightInstructorInterventionMeta {
    pub mode: String,
    pub target_actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<ExoChannel>,
    pub payload_sha256: String,
    pub char_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_count: Option<usize>,
    pub preview: String,
    pub preview_truncated: bool,
}

/// `< 4 KB` pre-hint JSON specimen written to `<session_dir>/specimen_jar/turn_<NNN>_pre_hint_specimen.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightPreHintSpecimen {
    pub schema_version: String,
    pub captured_at_utc: String,
    pub session_dir: PathBuf,
    pub flight_id: String,
    pub turn_index: u32,
    pub pre_hint_cursor: FlightPreHintCursor,
    pub instructor_intervention: FlightInstructorInterventionMeta,
}

impl FlightPreHintSpecimen {
    #[must_use]
    pub fn artifact_filename(turn_index: u32) -> String {
        format!("turn_{turn_index:03}_pre_hint_specimen.json")
    }

    #[must_use]
    pub fn artifact_path(session_dir: &Path, turn_index: u32) -> PathBuf {
        session_dir
            .join("specimen_jar")
            .join(Self::artifact_filename(turn_index))
    }
}

/// Build and atomically persist `<session_dir>/specimen_jar/turn_<NNN>_pre_hint_specimen.json`
/// (`< 4 KB` guaranteed) strictly **before** advancing or mutating `state` with `mode`.
pub fn write_pre_hint_specimen_bookmark(
    state: &FlightSessionState,
    target_actor: Option<&portia_exo::ActorId>,
    mode: &ExoGuidedTurnMode,
    bpe_encoder: Option<&dyn PlainBpeEncoder>,
) -> Result<(PathBuf, FlightPreHintSpecimen), GymError> {
    let (resolved_actor, actor_episode, active_kv_slot) =
        state.resolve_runnable_actor_episode(target_actor)?;
    let turn_index = u32::try_from(state.turn_records.len()).unwrap_or(u32::MAX);

    let flat_tape = flatten_token_tape(&actor_episode.context_tree);
    let prefix_token_count = flat_tape.total_tokens;
    let all_token_ids: Vec<u32> = flat_tape
        .spans
        .iter()
        .flat_map(|sp| sp.token_ids.iter().copied())
        .collect();
    let prefix_ids_json = serde_json::to_vec(&all_token_ids)?;
    let prefix_token_ids_sha256 = hex::encode(Sha256::digest(&prefix_ids_json));

    let last_actor_turn_rec = state
        .turn_records
        .iter()
        .rev()
        .find(|r| r.actor_id == *resolved_actor.actor_id());
    let last_any_turn_rec = state.turn_records.last();
    let last_actor_ckpt = state
        .turn_checkpoints
        .iter()
        .rev()
        .find(|c| c.actor_id == resolved_actor.0.as_str());

    let mut last_turn_node = None;
    let mut tracked_diff_nonempty_vs_base = false;
    let mut verification_passed = false;
    let mut touched_set: BTreeSet<String> = BTreeSet::new();
    for child in &actor_episode.context_tree.children {
        if let ContextNode::TurnRecord(tr) = &child.label {
            last_turn_node = Some(tr.as_ref());
            if let ExoToolOutcome::Ok {
                tracked_diff_nonempty_vs_base: diff_nonempty,
                verification_passed: ver_ok,
                touched_paths,
                ..
            } = &tr.outcome
            {
                tracked_diff_nonempty_vs_base = *diff_nonempty;
                if *ver_ok {
                    verification_passed = true;
                }
                for rel in touched_paths {
                    touched_set.insert(rel.as_str().to_string());
                }
            }
        }
    }

    let snapshot_ref = last_actor_ckpt
        .and_then(|c| c.post_turn_snapshot_id.clone())
        .or_else(|| last_turn_node.and_then(|tr| tr.post_turn_snapshot.clone()));

    let jj_op_id = last_any_turn_rec
        .map(|r| r.jj_op_id.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let jj_commit_id = last_any_turn_rec
        .map(|r| r.jj_commit_id.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let (last_tool_name, last_exit_code, last_outcome_ok) = if let Some(tr) = last_turn_node {
        match &tr.outcome {
            ExoToolOutcome::Ok {
                channel, exit_code, ..
            } => (Some(channel.as_str().to_string()), *exit_code, Some(true)),
            ExoToolOutcome::ModelError { channel, .. } => {
                (Some(channel.as_str().to_string()), None, Some(false))
            }
        }
    } else if let Some(rec) = last_actor_turn_rec {
        (
            Some(rec.channel.as_str().to_string()),
            None,
            Some(rec.outcome_ok),
        )
    } else {
        (None, None, None)
    };

    let touched_paths_count = touched_set.len();
    let touched_paths_sample: Vec<String> = touched_set
        .into_iter()
        .take(MAX_DIFF_TOUCHED_PATHS_SAMPLE)
        .map(|p| {
            let (slice, clipped) = truncate_utf8_bytes(&p, MAX_TOUCHED_PATH_CHARS);
            if clipped {
                format!("{slice}...")
            } else {
                p
            }
        })
        .collect();

    let diff_summary = FlightPreHintDiffSummary {
        tracked_diff_nonempty_vs_base,
        verification_passed,
        mutation_epoch: actor_episode.epistemic.mutation_epoch,
        touched_paths_count,
        touched_paths_sample,
    };

    let (mode_label, channel, raw_intervention_text, token_count) = match mode {
        ExoGuidedTurnMode::SeededThink(stem) => {
            let tok_cnt = bpe_encoder
                .and_then(|enc| enc.encode_plain(stem.as_str()).ok())
                .map(|t| t.len());
            (
                "seeded_think".to_string(),
                None,
                stem.as_str().to_string(),
                tok_cnt,
            )
        }
        ExoGuidedTurnMode::GuidedReplay(spec) => {
            let payload_str = match &spec.payload {
                portia_core::exo::ExoGuidedPayloadInput::WireText(s) => s.clone(),
                portia_core::exo::ExoGuidedPayloadInput::StructuredJson(map) => {
                    serde_json::to_string(map).unwrap_or_default()
                }
            };
            let combined = match &spec.plan {
                Some(plan) if !plan.is_empty() => {
                    format!("{}\n{plan}\n{payload_str}", spec.thinking)
                }
                _ if !spec.thinking.is_empty() => format!("{}\n{payload_str}", spec.thinking),
                _ => payload_str,
            };
            let tok_cnt = bpe_encoder
                .and_then(|enc| enc.encode_plain(&combined).ok())
                .map(|t| t.len());
            (
                "guided_replay".to_string(),
                Some(spec.channel),
                combined,
                tok_cnt,
            )
        }
    };

    let payload_sha256 = hex::encode(Sha256::digest(raw_intervention_text.as_bytes()));
    let char_count = raw_intervention_text.chars().count();
    let (preview_slice, preview_truncated) =
        truncate_utf8_bytes(&raw_intervention_text, DEFAULT_INTERVENTION_PREVIEW_BYTES);

    let mut specimen = FlightPreHintSpecimen {
        schema_version: FLIGHT_PRE_HINT_SPECIMEN_SCHEMA_VERSION.to_string(),
        captured_at_utc: format_utc_rfc3339(SystemTime::now()),
        session_dir: state.run_dir.clone(),
        flight_id: state.flight_id.clone(),
        turn_index,
        pre_hint_cursor: FlightPreHintCursor {
            actor_id: resolved_actor.0.as_str().to_string(),
            global_step: turn_index,
            actor_turns_elapsed: actor_episode.epistemic.turns_elapsed,
            prefix_token_count,
            prefix_token_ids_sha256,
            active_kv_slot,
            snapshot_ref,
            jj_op_id,
            jj_commit_id,
            worktree_posture: actor_episode.epistemic.posture,
            last_tool_name,
            last_exit_code,
            last_outcome_ok,
            diff_summary,
        },
        instructor_intervention: FlightInstructorInterventionMeta {
            mode: mode_label,
            target_actor: resolved_actor.0.as_str().to_string(),
            channel,
            payload_sha256,
            char_count,
            token_count,
            preview: preview_slice.to_string(),
            preview_truncated,
        },
    };

    // Enforce strict `< 4 KB` (`< 4096` bytes) serialized size invariant across arbitrary paths/inputs.
    let mut encoded = serde_json::to_vec_pretty(&specimen)?;
    if encoded.len() >= MAX_PRE_HINT_SPECIMEN_BYTES {
        specimen.instructor_intervention.preview =
            truncate_utf8_bytes(&raw_intervention_text, 128).0.to_string();
        specimen.instructor_intervention.preview_truncated = raw_intervention_text.len() > 128;
        specimen.pre_hint_cursor.diff_summary.touched_paths_sample.truncate(3);
        encoded = serde_json::to_vec_pretty(&specimen)?;
    }
    if encoded.len() >= MAX_PRE_HINT_SPECIMEN_BYTES {
        specimen.instructor_intervention.preview.clear();
        specimen.instructor_intervention.preview_truncated = !raw_intervention_text.is_empty();
        specimen.pre_hint_cursor.diff_summary.touched_paths_sample.clear();
        encoded = serde_json::to_vec(&specimen)?;
    }
    if encoded.len() >= MAX_PRE_HINT_SPECIMEN_BYTES {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "pre-hint specimen exceeded {MAX_PRE_HINT_SPECIMEN_BYTES}-byte ceiling ({} bytes)",
                encoded.len()
            ),
        )));
    }

    let jar_dir = state.specimen_jar_dir();
    std::fs::create_dir_all(&jar_dir)?;
    let out_path = FlightPreHintSpecimen::artifact_path(&state.run_dir, turn_index);
    write_json_atomic_persist(&out_path, &specimen)
        .map_err(|e| GymError::Io(std::io::Error::other(e.to_string())))?;
    let persisted_len = std::fs::metadata(&out_path)?.len() as usize;
    if persisted_len >= MAX_PRE_HINT_SPECIMEN_BYTES {
        std::fs::write(&out_path, serde_json::to_vec(&specimen)?)?;
    }

    Ok((out_path, specimen))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn utc_rfc3339_and_utf8_truncation_preserve_exact_boundaries() {
        assert_eq!(format_utc_rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00.000Z");
        let dec_2026 = UNIX_EPOCH + Duration::from_millis(1_796_803_245_123);
        assert_eq!(format_utc_rfc3339(dec_2026), "2026-12-09T08:00:45.123Z");

        let em_dash = "Wait—stepping";
        // '—' is 3 UTF-8 bytes at byte offsets 4..7; slicing at 5 or 6 must back up to 4.
        let (sliced, clipped) = truncate_utf8_bytes(em_dash, 5);
        assert_eq!(sliced, "Wait");
        assert!(clipped);
        assert_eq!(
            FlightPreHintSpecimen::artifact_filename(3),
            "turn_003_pre_hint_specimen.json"
        );
    }
}
