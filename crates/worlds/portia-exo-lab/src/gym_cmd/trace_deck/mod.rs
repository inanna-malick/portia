//! Streaming `turns_stream.jsonl` + `sqlx` SQLite (`exo_episodes`, `exo_turns`) trace deck,
//! `O(log_2 M)` `jj` milestone DAG bisector (`bisect_jj_milestones`), and `t - 1` `Visit-41`
//! QR-deflated sibling miner computing `k_div = first_diff(Pass, Fail)` (`Spec 02 §3`, `§5.1`).

use super::error::GymError;
use lark_bpe_proptest::{FirstUnforcedLocus, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_compiler_inkling::d1_bundle::{
    merge_episode_d1_bundle_into_root, truncate_d1_states_safetensors_to_anchors,
};
use portia_compiler_inkling::{
    append_or_upsert_d1_bundle, backfill_d1_h0_pass_parquet, empirical_outlier_coords_for_dim,
    read_d1_anchors_parquet, read_visit41_basis_safetensors, resolve_d1_bundle_read_paths,
    D1AppendBundleRequest, D1IncomingAnchor, D1IncomingAttnSpan, D1IncomingExpertFire,
    InklingCompilerError, OutlierMaskPolicy,
};
use portia_core::coords::{LoopSiteCoord, VisitIndex, VisitStepIndex};
use portia_core::exo::{
    D1ExperimentArm, ExoAnchorKind, ExoChannel, ExoDeflatedSiblingsRequest, ExoIsaBranchSpec,
    ParquetSafetensorsBundlePaths, ReplaySuffixSpan, SnapshotId, Visit41DeflationWireSpec,
    DEFAULT_DEFLATED_SIBLING_GAMMA, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
    INKLING_NATURAL_VOCAB_LIMIT, MAX_DEFLATED_SIBLINGS, TOK_CONTENT_THINKING, TOK_END_MESSAGE,
    TOK_MESSAGE_MODEL, TOK_MODEL_END_SAMPLING,
};
use portia_core::relay::protocol::inkling_exo_isa::{ExoCursorSiteCapture, InklingDiscoveryArm};
use portia_core::relay::protocol::{
    ExoIsaTurnOutput, ExoIsaTurnRequestSpec, InklingExoIsaProtocol,
};
use portia_core::relay::RelayPhase;
use portia_core::{AnchorId, CoalgebraDomainEnv, ExpertIndex, GrammarCartridgeSpec, LayerIndex};
use portia_exo::sandbox::{execute_exo_tool_call, GuestExecPort, JjSandbox};
use portia_exo::scheduler::{ActorTurnStreamRecord, ExoTurnAnchorTelemetry, PenSpanWindow};
use portia_exo::{
    parse_channel_payload, ActorId, ExoEpisodeState, ExoToolCall, ExoToolOutcome, TurnId,
    WorktreePosture,
};
use portia_runtime::{CaptureRequest, CaptureValues, WorkerFatalError, WorkerTransport};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};
use sqlx::{Row, SqlitePool};
use std::io::Write;
use std::ops::AsyncFnMut;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;

/// Canonical `Visit-41` (`Pass 3 layers.17`, `0`-indexed `layer = 17, visit = 2`, step `41`)
/// `90.6°` commitment switchboard coordinate (`Spec 02 §3.2`).
#[must_use]
pub const fn visit41_site_coord() -> LoopSiteCoord {
    LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2))
}

/// Content-address `basis_rows` (`[k, D]` `f32` matrix) by SHA-256 (`spec_sha16` = first 16 hex
/// chars) and write tensor `"basis"` (`Dtype::F32`, shape `[k, D]`) idempotently to
/// `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` (`D1`).
pub fn persist_deflation_basis_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<(String, PathBuf), GymError> {
    portia_exo::persist_deflation_basis_safetensors(vault_dir, basis_rows).map_err(GymError::from)
}

/// Persist `basis_rows` to `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` and construct a
/// zero-float-ferry [`Visit41DeflationWireSpec`] (`prior_whitened_vectors: Vec::new()`, `D1`).
pub fn build_deflation_wire_spec_safetensors(
    vault_dir: &Path,
    basis_rows: &[Vec<f32>],
) -> Result<Visit41DeflationWireSpec, GymError> {
    portia_exo::build_deflation_wire_spec_safetensors(vault_dir, basis_rows).map_err(GymError::from)
}

/// Load a `[k, D]` `f32` `"basis"` matrix back from a content-addressed `.safetensors` file (`D1`).
pub fn read_deflation_basis_safetensors(path: &Path) -> Result<Vec<Vec<f32>>, GymError> {
    if !path.exists() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("deflation basis safetensors not found: {}", path.display()),
        )
        .into());
    }
    read_visit41_basis_safetensors(path).map_err(|err| match err {
        InklingCompilerError::SkeletonIo { path, detail } => {
            portia_exo::HarnessInternalError::SafetensorsSidecar {
                path: path.display().to_string(),
                detail,
            }
            .into()
        }
        other => portia_exo::HarnessInternalError::SafetensorsSidecar {
            path: path.display().to_string(),
            detail: other.to_string(),
        }
        .into(),
    })
}

/// Episode metadata persisted into `exo_episodes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExoEpisodeRow {
    pub episode_id: String,
    pub task_id: String,
    pub model: String,
    pub suite: String,
    pub base_git_rev: String,
    pub base_seed: u64,
    pub started_unix_ms: i64,
    pub turns_executed: u32,
    pub final_posture: Option<String>,
    pub reward: Option<f64>,
    pub verdict: Option<String>,
}

/// Streaming dual-sink (`turns_stream.jsonl` guarded by `Mutex<BufWriter<File>>` + `sqlx` SQLite
/// `exo_episodes` / `exo_turns`) trace deck (`S2-2H`).
pub struct GymTraceDeck {
    jsonl_writer: Option<std::sync::Mutex<std::io::BufWriter<std::fs::File>>>,
    sqlite_pool: Option<SqlitePool>,
}

impl GymTraceDeck {
    /// Open an optional `turns_stream.jsonl` file and/or `sqlx` SQLite trace database, creating
    /// `exo_episodes` and `exo_turns` tables idempotently.
    pub async fn open(
        jsonl_path: Option<&Path>,
        sqlite_db_path: Option<&Path>,
    ) -> Result<Self, GymError> {
        let jsonl_writer = match jsonl_path {
            None => None,
            Some(jp) => {
                if let Some(parent) = jp.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                let file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(jp)?;
                Some(std::sync::Mutex::new(std::io::BufWriter::new(file)))
            }
        };

        let sqlite_pool = match sqlite_db_path {
            None => None,
            Some(db_path) => {
                if let Some(parent) = db_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    std::fs::create_dir_all(parent)?;
                }
                let url = format!("sqlite://{}", db_path.display());
                let opts = SqliteConnectOptions::from_str(&url)?
                    .create_if_missing(true)
                    .journal_mode(SqliteJournalMode::Wal)
                    .synchronous(SqliteSynchronous::Normal)
                    .busy_timeout(std::time::Duration::from_secs(10));
                let pool = SqlitePoolOptions::new()
                    .max_connections(4)
                    .connect_with(opts)
                    .await?;

                sqlx::query(
                    r#"
                    CREATE TABLE IF NOT EXISTS exo_episodes (
                        episode_id TEXT PRIMARY KEY NOT NULL,
                        task_id TEXT NOT NULL,
                        model TEXT NOT NULL,
                        suite TEXT NOT NULL,
                        base_git_rev TEXT NOT NULL,
                        base_seed INTEGER NOT NULL,
                        started_unix_ms INTEGER NOT NULL,
                        turns_executed INTEGER NOT NULL DEFAULT 0,
                        final_posture TEXT,
                        reward REAL,
                        verdict TEXT
                    );
                    "#,
                )
                .execute(&pool)
                .await?;

                schema::migrate_turns(&pool).await?;

                Some(pool)
            }
        };

        Ok(Self {
            jsonl_writer,
            sqlite_pool,
        })
    }

    #[must_use]
    pub const fn sqlite_pool(&self) -> Option<&SqlitePool> {
        self.sqlite_pool.as_ref()
    }

    /// Register the start of an episode in `exo_episodes` (idempotent when `exo_turns` already
    /// references `episode_id` via `FOREIGN KEY`).
    pub async fn begin_episode(&self, row: &ExoEpisodeRow) -> Result<(), GymError> {
        let Some(pool) = &self.sqlite_pool else {
            return Ok(());
        };
        let seed_i64 = i64::from_ne_bytes(row.base_seed.to_ne_bytes());
        sqlx::query(
            r#"
            INSERT INTO exo_episodes (
                episode_id, task_id, model, suite, base_git_rev, base_seed,
                started_unix_ms, turns_executed, final_posture, reward, verdict
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(episode_id) DO UPDATE SET
                turns_executed = MAX(exo_episodes.turns_executed, excluded.turns_executed),
                final_posture = COALESCE(excluded.final_posture, exo_episodes.final_posture),
                reward = COALESCE(excluded.reward, exo_episodes.reward),
                verdict = COALESCE(excluded.verdict, exo_episodes.verdict)
            "#,
        )
        .bind(&row.episode_id)
        .bind(&row.task_id)
        .bind(&row.model)
        .bind(&row.suite)
        .bind(&row.base_git_rev)
        .bind(seed_i64)
        .bind(row.started_unix_ms)
        .bind(i64::from(row.turns_executed))
        .bind(&row.final_posture)
        .bind(row.reward)
        .bind(&row.verdict)
        .execute(pool)
        .await?;
        Ok(())
    }

    /// Append a single per-turn `(actor_id, turn_id, channel, bank_spans, jj_op_id, rng_seed)`
    /// record to `turns_stream.jsonl` and `exo_turns`.
    pub async fn record_turn(
        &self,
        episode_id: &str,
        rec: &ActorTurnStreamRecord,
    ) -> Result<(), GymError> {
        self.append_stream(episode_id, rec)?;

        if let Some(pool) = &self.sqlite_pool {
            let spans_json = serde_json::to_string(&rec.bank_spans)?;
            let clause_mass_json = serde_json::to_string(&rec.l23_clause_attn_mass)?;
            let opcode_logits_13_json = serde_json::to_string(&rec.opcode_logits_13)?;
            let anchor_telemetry_json = rec
                .anchor_telemetry
                .as_ref()
                .map(serde_json::to_string)
                .transpose()?;
            let role_txt = serde_json::to_value(rec.role_stance)?
                .as_str()
                .unwrap_or("implementer")
                .to_string();
            let posture_txt = serde_json::to_value(rec.posture_after)?
                .as_str()
                .unwrap_or("clean")
                .to_string();
            let rng_seed_txt = rec.rng_seed.to_string();
            let parent_actor_txt = rec.parent_actor_id.as_ref().map(ActorId::as_str);

            sqlx::query(
                r#"
                INSERT OR REPLACE INTO exo_turns (
                    episode_id, global_step, actor_id, parent_actor_id, turn_id, role_stance,
                    channel, bank_spans_json, pre_turn_jj_op_id, jj_op_id, jj_commit_id,
                    rng_seed, posture_after, outcome_ok, deflation_spec_sha16,
                    visit41_anchor_id, v41_whitened_max_lag4_cos, l23_clause_attn_mass_json,
                    opcode_logits_13_json, anchor_telemetry_json, thinking_budget_forced,
                    termination, turn_origin, wire_profile, capture_provenance
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25)
                "#,
            )
            .bind(episode_id)
            .bind(i64::from(rec.global_step))
            .bind(rec.actor_id.as_str())
            .bind(parent_actor_txt)
            .bind(i64::from(rec.turn_id.0))
            .bind(role_txt)
            .bind(rec.channel.as_str())
            .bind(spans_json)
            .bind(&rec.pre_turn_jj_op_id)
            .bind(&rec.jj_op_id)
            .bind(&rec.jj_commit_id)
            .bind(rng_seed_txt)
            .bind(posture_txt)
            .bind(i64::from(u8::from(rec.outcome_ok)))
            .bind(&rec.deflation_spec_sha16)
            .bind(rec.visit41_anchor_id)
            .bind(rec.v41_whitened_max_lag4_cos.map(f64::from))
            .bind(clause_mass_json)
            .bind(opcode_logits_13_json)
            .bind(anchor_telemetry_json)
            .bind(rec.thinking_budget_forced)
            .bind(serde_json::to_value(rec.termination)?.as_str())
            .bind(rec.turn_origin.as_str())
            .bind(serde_json::to_value(rec.wire_profile)?.as_str())
            .bind(rec.capture_provenance.as_ref().map(serde_json::to_string).transpose()?)
            .execute(pool)
            .await?;
        }
        Ok(())
    }

    fn append_stream<T: Serialize>(&self, episode_id: &str, rec: &T) -> Result<(), GymError> {
        if let Some(writer_mtx) = &self.jsonl_writer {
            #[derive(Serialize)]
            struct JsonlEnvelope<'a, T> {
                episode_id: &'a str,
                #[serde(flatten)]
                turn: &'a T,
            }
            let line = serde_json::to_string(&JsonlEnvelope {
                episode_id,
                turn: rec,
            })?;
            let mut guard = writer_mtx
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            writeln!(guard, "{line}")?;
            guard.flush()?;
        }

        Ok(())
    }

    pub(crate) async fn record_abort(&self, episode_id: &str, attempt: &portia_exo::scheduler::AbortedActorTurn) -> Result<(), GymError> {
        self.append_stream(episode_id, attempt)?;
        if let Some(pool) = &self.sqlite_pool {
            sqlx::query("INSERT OR REPLACE INTO exo_turns (episode_id, global_step, actor_id, parent_actor_id, turn_id, role_stance, rng_seed, wire_profile, termination, aborted_attempt_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'thinking_budget_aborted', ?)")
                .bind(episode_id)
                .bind(i64::from(attempt.global_step))
                .bind(attempt.actor_id.as_str())
                .bind(attempt.parent_actor_id.as_ref().map(ActorId::as_str))
                .bind(i64::from(attempt.turn_id.0))
                .bind(serde_json::to_value(attempt.role_stance)?.as_str())
                .bind(attempt.rng_seed.to_string())
                .bind(serde_json::to_value(attempt.wire_profile)?.as_str())
                .bind(serde_json::to_string(attempt)?)
                .execute(pool).await?;
        }
        Ok(())
    }

    /// Update terminal episode posture, turn count, reward, and verdict in `exo_episodes`.
    pub async fn finish_episode(
        &self,
        episode_id: &str,
        turns_executed: u32,
        final_posture: WorktreePosture,
        reward: Option<f64>,
        verdict: Option<&str>,
    ) -> Result<(), GymError> {
        let Some(pool) = &self.sqlite_pool else {
            return Ok(());
        };
        let posture_txt = serde_json::to_value(final_posture)?
            .as_str()
            .unwrap_or("clean")
            .to_string();
        sqlx::query(
            r#"
            UPDATE exo_episodes
            SET turns_executed = ?2, final_posture = ?3, reward = ?4, verdict = ?5
            WHERE episode_id = ?1
            "#,
        )
        .bind(episode_id)
        .bind(i64::from(turns_executed))
        .bind(posture_txt)
        .bind(reward)
        .bind(verdict)
        .execute(pool)
        .await?;
        Ok(())
    }

    /// Rebase per-episode staged `visit41_anchor_id` values in `exo_turns` onto the root `D1`
    /// bundle's contiguous `AnchorId` space (`keyed strictly by (episode_id, global_step)` so
    /// overlapping ID ranges such as `0 -> 2, 2 -> 4` never cascade).
    pub async fn remap_episode_visit41_anchor_ids(
        &self,
        episode_id: &str,
        id_remap: &std::collections::BTreeMap<i64, AnchorId>,
    ) -> Result<(), GymError> {
        let Some(pool) = &self.sqlite_pool else {
            return Ok(());
        };
        if id_remap.is_empty() {
            return Ok(());
        }
        let i64_remap: std::collections::BTreeMap<i64, i64> = id_remap
            .iter()
            .map(|(&loc, &glob)| (loc, glob.as_i64()))
            .collect();
        let rows = sqlx::query(
            r#"
            SELECT global_step, visit41_anchor_id, anchor_telemetry_json
            FROM exo_turns
            WHERE episode_id = ?1 AND (visit41_anchor_id IS NOT NULL OR anchor_telemetry_json IS NOT NULL)
            "#,
        )
        .bind(episode_id)
        .fetch_all(pool)
        .await?;

        let mut updates: Vec<(i64, Option<i64>, Option<String>)> = Vec::new();
        for row in rows {
            let step: i64 = row.get("global_step");
            let local_aid: Option<i64> = row.get("visit41_anchor_id");
            let tel_raw: Option<String> = row.try_get("anchor_telemetry_json").ok().flatten();
            let mut changed = false;
            let next_aid = match local_aid {
                Some(aid) => match id_remap.get(&aid) {
                    Some(&mapped) if mapped.as_i64() != aid => {
                        changed = true;
                        Some(mapped.as_i64())
                    }
                    _ => Some(aid),
                },
                None => None,
            };
            let next_tel = match tel_raw {
                Some(ref raw) if !raw.trim().is_empty() => {
                    if let Ok(mut tel) = serde_json::from_str::<ExoTurnAnchorTelemetry>(raw) {
                        let before = tel.clone();
                        tel.rebase_anchor_ids(&i64_remap);
                        if tel != before {
                            changed = true;
                            Some(serde_json::to_string(&tel)?)
                        } else {
                            Some(raw.clone())
                        }
                    } else {
                        Some(raw.clone())
                    }
                }
                other => other,
            };
            if changed {
                updates.push((step, next_aid, next_tel));
            }
        }
        if updates.is_empty() {
            return Ok(());
        }

        let mut tx = pool.begin().await?;
        for (step, new_aid, new_tel) in updates {
            sqlx::query(
                r#"
                UPDATE exo_turns
                SET visit41_anchor_id = ?3, anchor_telemetry_json = ?4
                WHERE episode_id = ?1 AND global_step = ?2
                "#,
            )
            .bind(episode_id)
            .bind(step)
            .bind(new_aid)
            .bind(new_tel)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    /// Read back all persisted [`ActorTurnStreamRecord`] rows for `episode_id` ordered by `global_step`.
    pub async fn load_episode_turns(
        &self,
        episode_id: &str,
    ) -> Result<Vec<ActorTurnStreamRecord>, GymError> {
        let Some(pool) = &self.sqlite_pool else {
            return Ok(Vec::new());
        };
        let rows = sqlx::query(
            r#"
            SELECT global_step, actor_id, parent_actor_id, turn_id, role_stance, channel,
                   bank_spans_json, pre_turn_jj_op_id, jj_op_id, jj_commit_id,
                   rng_seed, posture_after, outcome_ok, deflation_spec_sha16,
                   visit41_anchor_id, v41_whitened_max_lag4_cos, l23_clause_attn_mass_json,
                   opcode_logits_13_json, anchor_telemetry_json, thinking_budget_forced, turn_origin, termination, wire_profile, capture_provenance
            FROM exo_turns
            WHERE episode_id = ?1 AND channel IS NOT NULL
            ORDER BY global_step ASC
            "#,
        )
        .bind(episode_id)
        .fetch_all(pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let global_step = u32::try_from(row.get::<i64, _>("global_step")).unwrap_or(0);
            let actor_raw: String = row.get("actor_id");
            let actor_id =
                ActorId::new(actor_raw).map_err(portia_exo::HarnessInternalError::from)?;
            let parent_actor_raw: Option<String> = row.get("parent_actor_id");
            let parent_actor_id = match parent_actor_raw {
                Some(raw) if !raw.trim().is_empty() => {
                    Some(ActorId::new(raw).map_err(portia_exo::HarnessInternalError::from)?)
                }
                _ => None,
            };
            let turn_id = TurnId(u32::try_from(row.get::<i64, _>("turn_id")).unwrap_or(0));
            let role_raw: String = row.get("role_stance");
            let role_stance = serde_json::from_value(serde_json::Value::String(role_raw))?;
            let ch_raw: String = row.get("channel");
            let channel = ExoChannel::parse_flexible(&ch_raw).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unknown ExoChannel {ch_raw:?} in exo_turns"),
                )
            })?;
            let spans_raw: String = row.get("bank_spans_json");
            let bank_spans: Vec<PenSpanWindow> = serde_json::from_str(&spans_raw)?;
            let pre_turn_jj_op_id = row.try_get::<Option<String>, _>("pre_turn_jj_op_id")?.unwrap_or_default();
            let jj_op_id = row.try_get::<Option<String>, _>("jj_op_id")?.unwrap_or_default();
            let jj_commit_id = row.try_get::<Option<String>, _>("jj_commit_id")?.unwrap_or_default();
            let rng_seed_str: String = row.get("rng_seed");
            let rng_seed: u64 = rng_seed_str.parse().unwrap_or(0);
            let posture_raw: String = row.get("posture_after");
            let posture_after = serde_json::from_value(serde_json::Value::String(posture_raw))?;
            let outcome_ok = row.get::<i64, _>("outcome_ok") != 0;
            let deflation_spec_sha16: Option<String> = row.get("deflation_spec_sha16");
            let visit41_anchor_id: Option<i64> = row.get("visit41_anchor_id");
            let v41_cos_f64: Option<f64> = row.get("v41_whitened_max_lag4_cos");
            let v41_whitened_max_lag4_cos = v41_cos_f64.map(|x| x as f32);
            let clause_mass_raw: String = row
                .try_get("l23_clause_attn_mass_json")
                .unwrap_or_else(|_| "[]".to_string());
            let l23_clause_attn_mass: Vec<f32> =
                serde_json::from_str(&clause_mass_raw).unwrap_or_default();
            let opcode_logits_raw: String = row
                .try_get("opcode_logits_13_json")
                .unwrap_or_else(|_| "{}".to_string());
            let opcode_logits_13: std::collections::BTreeMap<ExoChannel, f32> =
                serde_json::from_str(&opcode_logits_raw).unwrap_or_default();
            let anchor_telemetry: Option<ExoTurnAnchorTelemetry> = row
                .try_get::<Option<String>, _>("anchor_telemetry_json")
                .ok()
                .flatten()
                .filter(|s| !s.trim().is_empty())
                .and_then(|s| serde_json::from_str(&s).ok());

            let capture_provenance: Option<portia_core::exo::lab_bridge::D1CaptureProvenance> = row
                .try_get::<Option<String>, _>("capture_provenance")?
                .map(|raw| serde_json::from_str(&raw))
                .transpose()?;
            let turn_origin = match row
                .try_get::<Option<String>, _>("turn_origin")
                .ok()
                .flatten()
                .filter(|s| !s.trim().is_empty())
            {
                Some(raw_origin) => raw_origin
                    .parse::<portia_core::exo::ExoTurnOrigin>()
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?,
                None => capture_provenance
                    .as_ref()
                    .map_or(portia_core::exo::ExoTurnOrigin::Stock, |p| p.turn_origin),
            };
            out.push(ActorTurnStreamRecord {
                thinking_budget_forced: row.try_get("thinking_budget_forced")?,
                turn_origin,
                termination: serde_json::from_value(row.try_get::<String, _>("termination")?.into())?,
                wire_profile: serde_json::from_value(row.try_get::<String, _>("wire_profile")?.into())?,
                capture_provenance,
                global_step,
                actor_id,
                parent_actor_id,
                turn_id,
                role_stance,
                channel,
                bank_spans,
                pre_turn_jj_op_id,
                jj_op_id,
                jj_commit_id,
                rng_seed,
                posture_after,
                outcome_ok,
                deflation_spec_sha16,
                visit41_anchor_id,
                v41_whitened_max_lag4_cos,
                l23_clause_attn_mass,
                opcode_logits_13,
                anchor_telemetry,
            });
        }
        Ok(out)
    }
}

mod schema;
mod loci;
pub use loci::{
    append_orthonormal_visit41_direction, append_orthonormal_visit41_direction_whitened,
    bisect_jj_milestones, compute_k_div_first_diff, detect_turn_first_unforced_locus,
    extract_jj_milestones_from_turns, JjBisectOutcome, JjMilestoneNode, RecordedVcsCoordinate, Visit41WhiteningSpec,
};
mod receipts;
use receipts::grade_completed_sibling_turn;
pub use receipts::{MinedSiblingRollout, SiblingMiningReceipt};
mod mining;
pub use mining::{mine_visit41_siblings_at_turn, SiblingDiscovery, SiblingMiningRequest};
mod bundles;
pub use bundles::{
    backfill_episode_h0_pass_parquet, cleanup_episode_staging_bundle_dir,
    episode_staging_bundle_dir, expected_d1_anchor_count_for_turn_records,
    finalize_and_merge_staged_episode_d1_bundle, write_episode_anchors_parquet,
};
use bundles::{d1_int32, extract_captured_sites_row_f32};
mod vault;
pub use vault::append_mined_siblings_to_phenomenon_vault;
mod jsonl;
pub use jsonl::load_turn_records_from_jsonl_file;
