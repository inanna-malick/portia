//! Streaming `turns_stream.jsonl` + `sqlx` SQLite (`exo_episodes`, `exo_turns`) trace deck,
//! `O(log_2 M)` `jj` milestone DAG bisector (`bisect_jj_milestones`), and `t - 1` `Visit-41`
//! QR-deflated sibling miner computing `k_div = first_diff(Pass, Fail)` (`Spec 02 §3`, `§5.1`).

use super::error::GymError;
use lark_bpe_proptest::{FirstUnforcedLocus, GrammarUnderTest, GrammarVerifier, TokenizerHarness};
use portia_compiler::inkling::d1_bundle::{
    merge_episode_d1_bundle_into_root, truncate_d1_states_safetensors_to_anchors,
};
use portia_compiler::inkling::{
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

                sqlx::query(
                    r#"
                    CREATE TABLE IF NOT EXISTS exo_turns (
                        episode_id TEXT NOT NULL,
                        global_step INTEGER NOT NULL,
                        actor_id TEXT NOT NULL,
                        parent_actor_id TEXT,
                        turn_id INTEGER NOT NULL,
                        role_stance TEXT NOT NULL,
                        channel TEXT NOT NULL,
                        bank_spans_json TEXT NOT NULL,
                        pre_turn_jj_op_id TEXT NOT NULL,
                        jj_op_id TEXT NOT NULL,
                        jj_commit_id TEXT NOT NULL,
                        rng_seed TEXT NOT NULL,
                        posture_after TEXT NOT NULL,
                        outcome_ok INTEGER NOT NULL,
                        deflation_spec_sha16 TEXT,
                        visit41_anchor_id INTEGER,
                        v41_whitened_max_lag4_cos REAL,
                        l23_clause_attn_mass_json TEXT NOT NULL DEFAULT '[]',
                        opcode_logits_13_json TEXT NOT NULL DEFAULT '{}',
                        anchor_telemetry_json TEXT,
                        PRIMARY KEY (episode_id, global_step),
                        FOREIGN KEY (episode_id) REFERENCES exo_episodes(episode_id)
                    );
                    "#,
                )
                .execute(&pool)
                .await?;

                for alter_sql in [
                    "ALTER TABLE exo_turns ADD COLUMN parent_actor_id TEXT;",
                    "ALTER TABLE exo_turns ADD COLUMN deflation_spec_sha16 TEXT;",
                    "ALTER TABLE exo_turns ADD COLUMN visit41_anchor_id INTEGER;",
                    "ALTER TABLE exo_turns ADD COLUMN v41_whitened_max_lag4_cos REAL;",
                    "ALTER TABLE exo_turns ADD COLUMN l23_clause_attn_mass_json TEXT NOT NULL DEFAULT '[]';",
                    "ALTER TABLE exo_turns ADD COLUMN opcode_logits_13_json TEXT NOT NULL DEFAULT '{}';",
                    "ALTER TABLE exo_turns ADD COLUMN anchor_telemetry_json TEXT;",
                ] {
                    let _ = sqlx::query(alter_sql).execute(&pool).await;
                }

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
        if let Some(writer_mtx) = &self.jsonl_writer {
            #[derive(Serialize)]
            struct JsonlEnvelope<'a> {
                episode_id: &'a str,
                #[serde(flatten)]
                turn: &'a ActorTurnStreamRecord,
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
                    opcode_logits_13_json, anchor_telemetry_json
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20)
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
            .execute(pool)
            .await?;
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
                   opcode_logits_13_json, anchor_telemetry_json
            FROM exo_turns
            WHERE episode_id = ?1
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
            let actor_id = ActorId::new(actor_raw).map_err(portia_exo::HarnessInternalError::from)?;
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
            let pre_turn_jj_op_id: String = row.get("pre_turn_jj_op_id");
            let jj_op_id: String = row.get("jj_op_id");
            let jj_commit_id: String = row.get("jj_commit_id");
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

            out.push(ActorTurnStreamRecord {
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

/// Milestone node along an episode's `jj` commit / op-log DAG (`Spec 02 §3.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JjMilestoneNode {
    pub milestone_index: usize,
    pub global_step: u32,
    pub actor_id: ActorId,
    pub turn_id: TurnId,
    pub jj_op_id: String,
    pub jj_commit_id: String,
}

/// Result of `O(log_2 M)` `jj` milestone bisection (`Spec 02 §3.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JjBisectOutcome {
    /// Last milestone index where `predicate_holds == true` (`None` if milestone `0` already failed).
    pub last_passing_index: Option<usize>,
    /// First milestone index where `predicate_holds == false` (`None` if all milestones passed).
    pub first_failing_milestone: Option<JjMilestoneNode>,
    /// Total predicate probe executions (`<= ceil(log_2(M)) + 1`).
    pub probes_executed: usize,
}

/// Extract deduplicated `jj` commit milestones in causal execution order from `turn_records`.
#[must_use]
pub fn extract_jj_milestones_from_turns(
    turn_records: &[ActorTurnStreamRecord],
) -> Vec<JjMilestoneNode> {
    let mut milestones: Vec<JjMilestoneNode> = Vec::new();
    for rec in turn_records {
        let same_commit = milestones
            .last()
            .is_some_and(|prev| prev.jj_commit_id == rec.jj_commit_id);
        if !same_commit {
            milestones.push(JjMilestoneNode {
                milestone_index: milestones.len(),
                global_step: rec.global_step,
                actor_id: rec.actor_id.clone(),
                turn_id: rec.turn_id,
                jj_op_id: rec.jj_op_id.clone(),
                jj_commit_id: rec.jj_commit_id.clone(),
            });
        }
    }
    milestones
}

/// Bisect `milestones` in `O(log_2 M)` `jj op restore` hops to isolate the exact first milestone
/// where `holds_at_milestone` flips from `true` to `false`, restoring the original tip `jj_op_id`
/// on exit (`Spec 02 §3.1`).
pub async fn bisect_jj_milestones<P, F>(
    sandbox: &mut JjSandbox<P>,
    milestones: &[JjMilestoneNode],
    mut holds_at_milestone: F,
) -> Result<JjBisectOutcome, GymError>
where
    P: GuestExecPort,
    F: AsyncFnMut(&mut JjSandbox<P>, &JjMilestoneNode) -> Result<bool, GymError>,
{
    if milestones.is_empty() {
        return Ok(JjBisectOutcome {
            last_passing_index: None,
            first_failing_milestone: None,
            probes_executed: 0,
        });
    }

    let tip_digest = sandbox.tracked_tree_digest().await?;
    let mut probes = 0usize;

    let mut eval_idx = async |idx: usize, sb: &mut JjSandbox<P>| -> Result<bool, GymError> {
        let node = &milestones[idx];
        sb.rewind_to_op(&node.jj_op_id).await?;
        probes += 1;
        holds_at_milestone(sb, node).await
    };

    // Check tail milestone first: if even the tail passes, zero regression occurred!
    let last_idx = milestones.len() - 1;
    let tail_ok = eval_idx(last_idx, sandbox).await?;
    if tail_ok {
        sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;
        return Ok(JjBisectOutcome {
            last_passing_index: Some(last_idx),
            first_failing_milestone: None,
            probes_executed: probes,
        });
    }

    // Binary search over `0..last_idx` (`milestones[last_idx]` is already known `false`).
    let mut lo = 0usize;
    let mut hi = last_idx;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if eval_idx(mid, sandbox).await? {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;
    Ok(JjBisectOutcome {
        last_passing_index: lo.checked_sub(1),
        first_failing_milestone: Some(milestones[lo].clone()),
        probes_executed: probes,
    })
}

/// Compute exact first divergence cursor `k_div = first_diff(tokens_pass, tokens_fail)` (`Spec 02 §5.1`).
/// Returns `None` iff both token sequences are identical.
#[must_use]
pub fn compute_k_div_first_diff(tokens_pass: &[u32], tokens_fail: &[u32]) -> Option<usize> {
    let common_prefix = tokens_pass
        .iter()
        .zip(tokens_fail.iter())
        .take_while(|(a, b)| a == b)
        .count();
    if common_prefix == tokens_pass.len() && common_prefix == tokens_fail.len() {
        None
    } else {
        Some(common_prefix)
    }
}

/// Background centering, diagonal precision whitening, `OutlierMaskPolicy` /
/// `INKLING_2_MINI_HIDDEN_SIZE` (`2_304`) empirical outlier zeroing, and carrier-spike clipping
/// configuration applied before `Visit-41` Modified Gram-Schmidt (`Spec 02 §3.2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Visit41WhiteningSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu_bg: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision_scale: Option<Vec<f32>>,
    pub zero_empirical_outliers: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlier_policy: Option<OutlierMaskPolicy>,
    pub carrier_spike_rms_clip: Option<f64>,
}

impl Default for Visit41WhiteningSpec {
    fn default() -> Self {
        Self {
            mu_bg: None,
            precision_scale: None,
            zero_empirical_outliers: true,
            outlier_policy: None,
            carrier_spike_rms_clip: Some(6.0),
        }
    }
}

impl Visit41WhiteningSpec {
    #[must_use]
    pub fn with_background_whitening(mu_bg: Vec<f32>, precision_scale: Vec<f32>) -> Self {
        Self {
            mu_bg: Some(mu_bg),
            precision_scale: Some(precision_scale),
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_outlier_policy(mut self, policy: OutlierMaskPolicy) -> Self {
        self.outlier_policy = Some(policy);
        self
    }
}

/// Center, precision-whiten, zero `EMPIRICAL_OUTLIER_COORDS` (`dim == INKLING_2_MINI_HIDDEN_SIZE`),
/// clip `+32.4` RMS carrier spikes against trimmed bulk RMS, and append `candidate` into an
/// orthonormal `Visit-41` basis (`Q_k`) via two-pass `f64` Modified Gram-Schmidt
/// (`||I - gamma Q_k Q_k^T||_2 == 1.0`).
pub fn append_orthonormal_visit41_direction_whitened(
    basis: &mut Vec<Vec<f32>>,
    candidate: &[f32],
    whitening: &Visit41WhiteningSpec,
) -> bool {
    if candidate.is_empty() || candidate.iter().any(|x| !x.is_finite()) {
        return false;
    }
    let dim = candidate.len();
    let mut v: Vec<f64> = candidate.iter().map(|&x| f64::from(x)).collect();

    if let Some(ref mu) = whitening.mu_bg {
        if mu.len() != dim || mu.iter().any(|x| !x.is_finite()) {
            return false;
        }
        for (vi, &mi) in v.iter_mut().zip(mu.iter()) {
            *vi -= f64::from(mi);
        }
    }

    if let Some(ref scale) = whitening.precision_scale {
        if scale.len() != dim || scale.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return false;
        }
        for (vi, &si) in v.iter_mut().zip(scale.iter()) {
            *vi *= f64::from(si);
        }
    }

    let outlier_coords: &[usize] = match &whitening.outlier_policy {
        Some(policy) => policy.coords_for_dim(dim),
        None if whitening.zero_empirical_outliers => empirical_outlier_coords_for_dim(dim),
        None => &[],
    };
    for &coord in outlier_coords {
        if coord < dim {
            v[coord] = 0.0;
        }
    }

    if let Some(clip_mult) = whitening
        .carrier_spike_rms_clip
        .filter(|&m| m.is_finite() && m > 0.0)
    {
        if dim >= 16 {
            let mut sq_sorted: Vec<f64> = v.iter().map(|&x| x * x).collect();
            sq_sorted.sort_by(|a, b| a.total_cmp(b));
            let trimmed_count = dim.saturating_sub((dim / 32).max(1)).max(1);
            let bulk_mean_sq: f64 =
                sq_sorted[..trimmed_count].iter().sum::<f64>() / (trimmed_count as f64);
            let bulk_rms = bulk_mean_sq.sqrt();
            if bulk_rms > 1e-12 {
                let cap = clip_mult * bulk_rms;
                for vi in &mut v {
                    *vi = vi.clamp(-cap, cap);
                }
            }
        }
    }

    // Two-pass Modified Gram-Schmidt for full numerical orthogonality.
    for _pass in 0..2 {
        for q in basis.iter() {
            if q.len() != dim {
                continue;
            }
            let dot: f64 = q
                .iter()
                .zip(v.iter())
                .map(|(&qi, &vi)| f64::from(qi) * vi)
                .sum();
            for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                *vi -= dot * f64::from(qi);
            }
        }
    }

    let norm_sq: f64 = v.iter().map(|x| x * x).sum();
    if !norm_sq.is_finite() || norm_sq < 1e-12 {
        return false;
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    let unit_vec: Vec<f32> = v.into_iter().map(|x| (x * inv_norm) as f32).collect();
    basis.push(unit_vec);
    true
}

/// Append `candidate` into an orthonormal `Visit-41` basis (`Q_k`) using default carrier-spike
/// filtering (`EMPIRICAL_OUTLIER_COORDS` zeroed when `dim == INKLING_2_MINI_HIDDEN_SIZE` + trimmed
/// bulk-RMS spike clip) and two-pass `f64` Modified Gram-Schmidt (`Spec 02 §3.2`).
pub fn append_orthonormal_visit41_direction(basis: &mut Vec<Vec<f32>>, candidate: &[f32]) -> bool {
    append_orthonormal_visit41_direction_whitened(
        basis,
        candidate,
        &Visit41WhiteningSpec::default(),
    )
}

fn locate_turn_channel_and_payload(tokens: &[u32]) -> Option<(usize, ExoChannel, &[u32])> {
    let ch_pos = tokens
        .iter()
        .rposition(|&t| ExoChannel::from_token_id(t).is_some())?;
    let channel = ExoChannel::from_token_id(tokens[ch_pos])?;
    let after = &tokens[ch_pos + 1..];
    let end_rel = after
        .iter()
        .position(|&t| t == TOK_END_MESSAGE || t == TOK_MODEL_END_SAMPLING)
        .unwrap_or(after.len());
    Some((ch_pos, channel, &after[..end_rel]))
}

fn rebase_payload_unforced_locus(
    loc: FirstUnforcedLocus,
    payload_offset: usize,
    prior_choice_count: usize,
    mut prior_choices: Vec<usize>,
) -> FirstUnforcedLocus {
    let rebased_prefix: Vec<usize> = loc
        .prefix_choice_indices
        .into_iter()
        .map(|idx| payload_offset + idx)
        .collect();
    prior_choices.extend(rebased_prefix);
    FirstUnforcedLocus {
        locus_index: payload_offset + loc.locus_index,
        raw_divergence_index: payload_offset + loc.raw_divergence_index,
        choice_ordinal: prior_choice_count + loc.choice_ordinal,
        byte_offset: loc.byte_offset,
        pass_token_id: loc.pass_token_id,
        fail_token_id: loc.fail_token_id,
        allowed_token_count: loc.allowed_token_count,
        prefix_choice_indices: prior_choices,
    }
}

fn count_turn_prefix_choices(
    tokens: &[u32],
    up_to_exclusive: usize,
    num_branches: usize,
) -> Vec<usize> {
    let limit = up_to_exclusive.min(tokens.len());
    tokens[..limit]
        .iter()
        .enumerate()
        .scan(None, |prev: &mut Option<u32>, (idx, &tok)| {
            let prev_tok = prev.replace(tok);
            let is_forced_framing = (idx == 0 && tok == TOK_MESSAGE_MODEL)
                || (idx == 1 && tok == TOK_CONTENT_THINKING)
                || (tok == TOK_MESSAGE_MODEL && prev_tok == Some(TOK_END_MESSAGE))
                || tok == TOK_MODEL_END_SAMPLING;
            let keep = if is_forced_framing {
                false
            } else if ExoChannel::from_token_id(tok).is_some() {
                num_branches >= 2
            } else {
                true
            };
            Some(keep.then_some(idx))
        })
        .flatten()
        .collect()
}

fn cached_synthetic_byte_harness() -> Option<&'static TokenizerHarness> {
    static BYTE_HARNESS: OnceLock<Option<TokenizerHarness>> = OnceLock::new();
    BYTE_HARNESS
        .get_or_init(|| TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").ok())
        .as_ref()
}

/// Detect the [`FirstUnforcedLocus`] where `turn_tokens` (passing sibling) diverges from
/// `baseline_fail_tokens` across `ThinkingBody`, `ModeLabel`, and Held-Karp `.lark` `PayloadBody`.
#[must_use]
pub fn detect_turn_first_unforced_locus(
    turn_tokens: &[u32],
    baseline_fail_tokens: &[u32],
    branches: &[ExoIsaBranchSpec],
    tokenizer_harness: Option<&TokenizerHarness>,
) -> Option<FirstUnforcedLocus> {
    let k_div = compute_k_div_first_diff(turn_tokens, baseline_fail_tokens)?;
    let pass_parts = locate_turn_channel_and_payload(turn_tokens);
    let fail_parts = locate_turn_channel_and_payload(baseline_fail_tokens);

    if let (Some((ch_idx, pass_ch, pass_payload)), Some((fail_ch_idx, fail_ch, fail_payload))) =
        (pass_parts, fail_parts)
    {
        if ch_idx == fail_ch_idx && pass_ch == fail_ch && k_div > ch_idx {
            let payload_offset = ch_idx + 1;
            let prior_choices = count_turn_prefix_choices(turn_tokens, payload_offset, branches.len());
            let prior_count = prior_choices.len();
            if let Some(branch) = branches.iter().find(|b| b.channel == pass_ch) {
                if let GrammarCartridgeSpec::LarkGrammar(ref grammar_lark) = branch.payload_grammar
                {
                    if let Some(harness) = tokenizer_harness {
                        if let Ok(verifier) = GrammarVerifier::new(
                            harness.clone(),
                            GrammarUnderTest::Lark(grammar_lark.clone()),
                        ) {
                            if let Ok(Some(loc)) =
                                verifier.first_unforced_divergence(pass_payload, fail_payload)
                            {
                                return Some(rebase_payload_unforced_locus(
                                    loc,
                                    payload_offset,
                                    prior_count,
                                    prior_choices,
                                ));
                            }
                        }
                    } else if pass_payload.iter().all(|&t| (1..=256).contains(&t))
                        && fail_payload.iter().all(|&t| (1..=256).contains(&t))
                    {
                        if let Some(byte_harness) = cached_synthetic_byte_harness() {
                            if let Ok(verifier) = GrammarVerifier::new(
                                byte_harness.clone(),
                                GrammarUnderTest::Lark(grammar_lark.clone()),
                            ) {
                                let pass_b0: Vec<u32> =
                                    pass_payload.iter().map(|&t| t - 1).collect();
                                let fail_b0: Vec<u32> =
                                    fail_payload.iter().map(|&t| t - 1).collect();
                                if let Ok(Some(mut loc)) =
                                    verifier.first_unforced_divergence(&pass_b0, &fail_b0)
                                {
                                    loc.pass_token_id = loc.pass_token_id.map(|t| t + 1);
                                    loc.fail_token_id = loc.fail_token_id.map(|t| t + 1);
                                    return Some(rebase_payload_unforced_locus(
                                        loc,
                                        payload_offset,
                                        prior_count,
                                        prior_choices,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut prefix_choices = count_turn_prefix_choices(turn_tokens, k_div, branches.len());
    let pass_tok = turn_tokens.get(k_div).copied();
    let fail_tok = baseline_fail_tokens.get(k_div).copied();
    let allowed_token_count = if pass_tok.is_some_and(|t| ExoChannel::from_token_id(t).is_some()) {
        branches.len()
    } else {
        INKLING_NATURAL_VOCAB_LIMIT as usize
    };
    let choice_ordinal = prefix_choices.len();
    if allowed_token_count >= 2 {
        prefix_choices.push(k_div);
    }
    Some(FirstUnforcedLocus {
        locus_index: k_div,
        raw_divergence_index: k_div,
        choice_ordinal,
        byte_offset: 0,
        pass_token_id: pass_tok,
        fail_token_id: fail_tok,
        allowed_token_count,
        prefix_choice_indices: prefix_choices,
    })
}

/// Single `Visit-41` QR-deflated sibling rollout sampled from `t - 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinedSiblingRollout {
    pub sibling_index: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_basis_sha16: Option<String>,
    pub channel: ExoChannel,
    pub raw_payload: String,
    pub turn_tokens: Vec<u32>,
    /// Local workspace check / `VerifiedDiff` posture outcome (`NOT` a held-out verifier verdict; see [`Self::held_out_h0_pass`]).
    pub passed: bool,
    /// Independent `HeldOutVerifierSpec` verdict on this branch's exported root patch (`None` when only local check ran, `B3`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out_h0_pass: Option<bool>,
    pub k_div_vs_baseline_fail: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_unforced_locus: Option<FirstUnforcedLocus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_pre_cursor: Option<ExoCursorSiteCapture>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_div_post_cursor: Option<ExoCursorSiteCapture>,
    #[serde(
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty",
        with = "portia_core::coords::keyed_by_site"
    )]
    pub captured_sites: portia_core::coords::SiteMap<portia_core::CapturedLayerState>,
}

/// Paired `Pass ⊥ Fail` `t - 1` counterfactual sibling bundle produced by `--mine-siblings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingMiningReceipt {
    pub target_turn_id: TurnId,
    pub restored_pre_turn_jj_op_id: String,
    pub restored_pre_turn_snapshot_id: SnapshotId,
    pub prefix_unchanged_tokens: usize,
    pub baseline_fail_tokens: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery_arm: Option<InklingDiscoveryArm>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub deflation_unavailable_fallback: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_held_out_h0_pass: Option<bool>,
    pub siblings: Vec<MinedSiblingRollout>,
    /// Earliest `k_div = first_diff(Pass, Fail)` across passing siblings (`None` if 0 passed).
    pub best_k_div: Option<usize>,
    /// Earliest `FirstUnforcedLocus` across passing siblings (`None` if 0 passed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_unforced_locus: Option<FirstUnforcedLocus>,
    pub basis_rank: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stem_token_counts: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_pairwise_whitened_abs_cos: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_safetensors_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis_spec_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub baseline_k_div_cursors: Vec<ExoCursorSiteCapture>,
    #[serde(
        default,
        skip_serializing_if = "std::collections::BTreeMap::is_empty",
        with = "portia_core::coords::keyed_by_site"
    )]
    pub baseline_captured_sites: portia_core::coords::SiteMap<portia_core::CapturedLayerState>,
}

#[allow(clippy::too_many_arguments)]
async fn grade_completed_sibling_turn<P, F>(
    sandbox: &mut JjSandbox<P>,
    tip_jj_op_id: &str,
    pre_turn_jj_op_id: &str,
    turn_id: TurnId,
    sib_idx: usize,
    sib_seed: u64,
    bank_policy: &portia_core::relay::BankResolutionPolicy,
    spec: &ExoIsaTurnRequestSpec,
    span_out: ExoIsaTurnOutput,
    baseline_fail_tokens: &[u32],
    tokenizer_harness: Option<&TokenizerHarness>,
    best_k_div: &mut Option<usize>,
    best_unforced_locus: &mut Option<FirstUnforcedLocus>,
    evaluate_sibling: &mut F,
) -> Result<MinedSiblingRollout, GymError>
where
    P: GuestExecPort,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        Option<ExoToolCall>,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    sandbox.rewind_to_op(pre_turn_jj_op_id).await?;

    let eff_seed = span_out
        .effective_seed
        .or_else(|| span_out.deflated_intervention.as_ref().map(|iv| iv.effective_seed))
        .unwrap_or(sib_seed);
    let discovery_arm = span_out
        .discovery_arm
        .or_else(|| span_out.deflated_intervention.as_ref().map(|iv| iv.arm));
    let lane_basis_sha16 = span_out
        .deflated_intervention
        .as_ref()
        .filter(|iv| !iv.lane_basis_vectors.is_empty())
        .map(|iv| iv.lane_basis_sha256.chars().take(16).collect());
    let k_div_pre_cursor = span_out.k_div_pre_cursor.clone();
    let k_div_post_cursor = span_out.k_div_post_cursor.clone();
    let captured_sites = span_out.captured_sites.clone();
    let completed = match InklingExoIsaProtocol::finalize_span_output(bank_policy, spec, span_out) {
        Ok(c) => c,
        Err(core_err) => {
            let _ = sandbox.rewind_to_op(tip_jj_op_id).await;
            return Err(portia_exo::HarnessInternalError::CoreProtocol(core_err).into());
        }
    };

    let turn_tokens: Vec<u32> = completed
        .spans
        .iter()
        .flat_map(|s| s.token_ids.iter().copied())
        .collect();

    let (parsed_call_opt, tool_outcome_opt) =
        match parse_channel_payload(completed.mode, &completed.action.raw_payload) {
            Ok(call) => match execute_exo_tool_call(sandbox, turn_id, &call).await {
                Ok(Ok(ok_out)) => (Some(call), Some(ok_out)),
                Ok(Err(model_err)) => (
                    Some(call),
                    Some(ExoToolOutcome::ModelError {
                        channel: completed.mode,
                        error: model_err,
                    }),
                ),
                Err(harness_err) => {
                    let _ = sandbox.rewind_to_op(tip_jj_op_id).await;
                    return Err(GymError::ExoHarness(harness_err));
                }
            },
            Err(_) => (None, None),
        };

    let passed = match evaluate_sibling(
        sandbox,
        sib_idx,
        completed.mode,
        parsed_call_opt,
        completed.action.raw_payload.clone(),
        tool_outcome_opt,
    )
    .await
    {
        Ok(p) => p,
        Err(eval_err) => {
            let _ = sandbox.rewind_to_op(tip_jj_op_id).await;
            return Err(eval_err);
        }
    };

    let (k_div_vs_baseline_fail, first_unforced_locus) = if passed {
        let kd = compute_k_div_first_diff(&turn_tokens, baseline_fail_tokens);
        if let Some(k_val) = kd {
            *best_k_div = Some(best_k_div.map_or(k_val, |prev| prev.min(k_val)));
        }
        let locus = detect_turn_first_unforced_locus(
            &turn_tokens,
            baseline_fail_tokens,
            &spec.branches,
            tokenizer_harness,
        );
        if let Some(ref loc) = locus {
            let replace_best = best_unforced_locus
                .as_ref()
                .is_none_or(|prev| loc.locus_index < prev.locus_index);
            if replace_best {
                *best_unforced_locus = Some(loc.clone());
            }
        }
        (kd, locus)
    } else {
        (None, None)
    };

    Ok(MinedSiblingRollout {
        sibling_index: sib_idx,
        seed: eff_seed,
        discovery_arm,
        lane_basis_sha16,
        channel: completed.mode,
        raw_payload: completed.action.raw_payload,
        turn_tokens,
        passed,
        held_out_h0_pass: None,
        k_div_vs_baseline_fail,
        first_unforced_locus,
        k_div_pre_cursor,
        k_div_post_cursor,
        captured_sites,
    })
}

/// Rewind `sandbox` to `pre_turn_jj_op_id` AND roll `worker` KV cache back to
/// `(pre_turn_snapshot_id, prefix_unchanged_tokens)` (`ΔPrefix == 0`) before **every** sibling in
/// `0..k_siblings`, sample `Visit-41` QR-deflated rollouts with carrier-spike whitening, evaluate
/// via `evaluate_sibling` (passing `&mut JjSandbox<P>` + parsed `Option<ExoToolCall>` + `Option<ExoToolOutcome>`),
/// and compute both `k_div = first_diff(Pass, Fail)` and [`FirstUnforcedLocus`] (`Spec 02 §3.2`, `§5.1`).
#[allow(clippy::too_many_arguments)]
pub async fn mine_visit41_siblings_at_turn_with_options<P, W, F>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    state_at_t_minus_1: &ExoEpisodeState,
    turn_id: TurnId,
    pre_turn_jj_op_id: &str,
    pre_turn_snapshot_id: &SnapshotId,
    prefix_unchanged_tokens: usize,
    baseline_fail_tokens: &[u32],
    k_siblings: usize,
    base_seed: u64,
    whitening: &Visit41WhiteningSpec,
    tokenizer_harness: Option<&TokenizerHarness>,
    evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        Option<ExoToolCall>,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    mine_visit41_siblings_at_turn_with_vault(
        sandbox,
        worker,
        state_at_t_minus_1,
        turn_id,
        pre_turn_jj_op_id,
        pre_turn_snapshot_id,
        prefix_unchanged_tokens,
        baseline_fail_tokens,
        k_siblings,
        base_seed,
        whitening,
        tokenizer_harness,
        None,
        evaluate_sibling,
    )
    .await
}

/// Variant of [`mine_visit41_siblings_at_turn_with_options`] optionally persisting cumulative
/// `Visit-41` deflation bases to `<vault_dir>/deflation_specs/<spec_sha16>.safetensors` (`D1`).
#[allow(clippy::too_many_arguments)]
pub async fn mine_visit41_siblings_at_turn_with_vault<P, W, F>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    state_at_t_minus_1: &ExoEpisodeState,
    turn_id: TurnId,
    pre_turn_jj_op_id: &str,
    pre_turn_snapshot_id: &SnapshotId,
    prefix_unchanged_tokens: usize,
    baseline_fail_tokens: &[u32],
    k_siblings: usize,
    base_seed: u64,
    whitening: &Visit41WhiteningSpec,
    tokenizer_harness: Option<&TokenizerHarness>,
    deflation_vault_dir: Option<&Path>,
    evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        Option<ExoToolCall>,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    mine_visit41_siblings_at_turn_with_arm(
        sandbox,
        worker,
        state_at_t_minus_1,
        turn_id,
        pre_turn_jj_op_id,
        pre_turn_snapshot_id,
        prefix_unchanged_tokens,
        baseline_fail_tokens,
        Vec::new(),
        k_siblings,
        base_seed,
        InklingDiscoveryArm::Deflated,
        false,
        whitening,
        tokenizer_harness,
        deflation_vault_dir,
        evaluate_sibling,
    )
    .await
}

/// Full Stage-A discovery arm (`deflated | random | sham_deflate`) sibling miner (`B1`, `B2`):
/// - Matches `base_turn.capture_sites` to all `site_visits` of `deflation_vault_dir`'s existing
///   `states.safetensors` (e.g. all `48` visits of a flight vault!),
/// - Sends `baseline_turn_spans` so the worker measures exact physical `[n_sites, D]`
///   `k_div_pre_cursor` (`k_div - 1`) and `k_div_post_cursor` (`k_div`) on both siblings and baseline,
/// - Fails closed on `WorkerFatalError::UnknownOp` when `fail_closed_on_unknown_op` is `true`
///   (and explicitly marks `deflation_unavailable_fallback = true` otherwise).
#[allow(clippy::too_many_arguments)]
pub async fn mine_visit41_siblings_at_turn_with_arm<P, W, F>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    state_at_t_minus_1: &ExoEpisodeState,
    turn_id: TurnId,
    pre_turn_jj_op_id: &str,
    pre_turn_snapshot_id: &SnapshotId,
    prefix_unchanged_tokens: usize,
    baseline_fail_tokens: &[u32],
    baseline_turn_spans: Vec<ReplaySuffixSpan>,
    k_siblings: usize,
    base_seed: u64,
    discovery_arm: InklingDiscoveryArm,
    fail_closed_on_unknown_op: bool,
    whitening: &Visit41WhiteningSpec,
    tokenizer_harness: Option<&TokenizerHarness>,
    deflation_vault_dir: Option<&Path>,
    mut evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: AsyncFnMut(
        &mut JjSandbox<P>,
        usize,
        ExoChannel,
        Option<ExoToolCall>,
        String,
        Option<ExoToolOutcome>,
    ) -> Result<bool, GymError>,
{
    if k_siblings == 0 {
        return Ok(SiblingMiningReceipt {
            target_turn_id: turn_id,
            restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
            restored_pre_turn_snapshot_id: pre_turn_snapshot_id.clone(),
            prefix_unchanged_tokens,
            baseline_fail_tokens: baseline_fail_tokens.to_vec(),
            discovery_arm: Some(discovery_arm),
            deflation_unavailable_fallback: false,
            baseline_held_out_h0_pass: None,
            siblings: Vec::new(),
            best_k_div: None,
            best_unforced_locus: None,
            basis_rank: 0,
            stem_token_counts: Vec::new(),
            max_pairwise_whitened_abs_cos: None,
            basis_safetensors_path: None,
            basis_spec_sha16: None,
            baseline_k_div_cursors: Vec::new(),
            baseline_captured_sites: std::collections::BTreeMap::new(),
        });
    }

    let tip_digest = sandbox.tracked_tree_digest().await?;
    let t_usize = usize::try_from(turn_id.0).unwrap_or(0);
    let base_spec = state_at_t_minus_1
        .open_turn_spec(t_usize)
        .map_err(|e| portia_exo::HarnessInternalError::SchemaLowering {
            detail: e.to_string(),
        })?;

    let v41_site = visit41_site_coord();
    let bank_policy = worker.bank_resolution_policy();
    let mut siblings = Vec::with_capacity(k_siblings);
    let mut best_k_div: Option<usize> = None;
    let mut best_unforced_locus: Option<FirstUnforcedLocus> = None;

    let expected_prefix_sha = portia_exo::compute_token_tape_prefix_sha256(
        &state_at_t_minus_1.context_tree,
        prefix_unchanged_tokens,
    );

    // Restore `pre_turn_snapshot_id` once so `slot` sits at exact `prefix_unchanged_tokens` (`ΔPrefix == 0`),
    // falling back cleanly to `reset_session + prefill_context_tree_spans` if an interior `Fold` evicted/diverged it.
    if worker
        .replay_from_snapshot_with_sha(
            pre_turn_snapshot_id.clone(),
            prefix_unchanged_tokens,
            Some(expected_prefix_sha.clone()),
            Vec::new(),
            None,
        )
        .is_err()
    {
        worker.reset_session()?;
        let _ = crate::flight_cmd::prefill_context_tree_spans(
            worker,
            &state_at_t_minus_1.context_tree,
        )?;
    }

    let mut base_turn = base_spec.clone();
    base_turn.sampling.seed = Some(base_seed);
    // B2: When targeting an existing `D1` vault (such as a `48`-visit flight bundle), capture ALL
    // `site_visits` present in `states.safetensors` so appending divergent siblings never aborts on missing visits!
    if let Some(vault_dir) = deflation_vault_dir {
        let vault_paths = resolve_d1_bundle_read_paths(vault_dir);
        if vault_paths.states_safetensors.is_file()
            && std::fs::metadata(&vault_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
        {
            let existing_st = portia_compiler::inkling::D1StatesTensors::read_from_safetensors_path(
                &vault_paths.states_safetensors,
            )
            .map_err(|e| GymError::ParquetBundleWrite {
                path: vault_paths.states_safetensors.display().to_string(),
                detail: e.to_string(),
            })?;
            for &vs_i16 in &existing_st.site_visits {
                if let Ok(vs_u) = usize::try_from(vs_i16) {
                    if let Some(coord) = portia_core::coords::RecurrentLoopTopology::INKLING_2_MINI_3PASS
                        .step_to_site(VisitStepIndex::new(vs_u))
                    {
                        if !base_turn.capture_sites.contains(&coord) {
                            base_turn.capture_sites.push(coord);
                        }
                    }
                }
            }
        }
    }
    if !base_turn.capture_sites.contains(&v41_site) {
        base_turn.capture_sites.push(v41_site);
    }
    base_turn.capture_residual = true;

    let whitener_spec = match base_turn.visit41_deflator.take() {
        Some(mut ws) => {
            if let Some(vault_dir) = deflation_vault_dir {
                if !ws.prior_whitened_vectors.is_empty() {
                    ws = build_deflation_wire_spec_safetensors(vault_dir, &ws.prior_whitened_vectors)?;
                }
            }
            Some(ws)
        }
        None => None,
    };

    let temp_basis_dir = if deflation_vault_dir.is_none() {
        Some(tempfile::tempdir()?)
    } else {
        None
    };
    let requested_basis_out: Option<PathBuf> = if let Some(vault_dir) = deflation_vault_dir {
        let specs_dir = vault_dir.join("deflation_specs");
        std::fs::create_dir_all(&specs_dir)?;
        Some(specs_dir.join(format!(
            ".mined_siblings_t{}_seed{:016x}.{}.safetensors",
            turn_id.0,
            base_seed,
            std::process::id()
        )))
    } else {
        temp_basis_dir
            .as_ref()
            .map(|td| td.path().join("mined_siblings_basis.safetensors"))
    };

    let eff_gamma = if discovery_arm == InklingDiscoveryArm::Random {
        0.0
    } else {
        DEFAULT_DEFLATED_SIBLING_GAMMA
    };
    let one_rtt_outcome = if k_siblings <= MAX_DEFLATED_SIBLINGS {
        let deflated_req = ExoDeflatedSiblingsRequest {
            base_turn: base_turn.clone(),
            k_siblings,
            stem_tokens: DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
            gamma: eff_gamma,
            arm: discovery_arm,
            whitener_spec,
            basis_safetensors_out: requested_basis_out.clone(),
            emit_basis_blob: false,
            seed_base: Some(base_seed),
            target_kv_slots: Vec::new(),
            baseline_turn_spans,
        };
        match worker.generate_deflated_siblings(deflated_req) {
            Ok(reply) => Some(reply),
            Err(err)
                if !fail_closed_on_unknown_op
                    && discovery_arm == InklingDiscoveryArm::Deflated
                    && err
                        .downcast_ref::<WorkerFatalError>()
                        .is_some_and(|wfe| matches!(wfe, WorkerFatalError::UnknownOp { .. })) =>
            {
                None
            }
            Err(other_err) => {
                if let Some(ref tmp_out) = requested_basis_out {
                    let _ = std::fs::remove_file(tmp_out);
                }
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(other_err.into());
            }
        }
    } else if fail_closed_on_unknown_op {
        if let Some(ref tmp_out) = requested_basis_out {
            let _ = std::fs::remove_file(tmp_out);
        }
        let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
        return Err(portia_runtime::RuntimeError::from(
            portia_core::CoreProtocolError::BoundaryViolation(format!(
                "k_siblings ({k_siblings}) exceeds MAX_DEFLATED_SIBLINGS ({MAX_DEFLATED_SIBLINGS})"
            )),
        )
        .into());
    } else {
        None
    };

    if let Some(reply) = one_rtt_outcome {
        let mut persisted_basis_path: Option<PathBuf> = None;
        let mut persisted_spec_sha16: Option<String> = None;

        let disk_basis_candidate = reply
            .basis_safetensors_path
            .as_ref()
            .or(requested_basis_out.as_ref())
            .filter(|p| p.is_file());

        if let Some(st_path) = disk_basis_candidate {
            let loaded_basis = match read_deflation_basis_safetensors(st_path) {
                Ok(rows) => rows,
                Err(read_err) => {
                    if let Some(ref tmp_out) = requested_basis_out {
                        let _ = std::fs::remove_file(tmp_out);
                    }
                    let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                    return Err(read_err);
                }
            };
            if reply.basis_rank > 0 && loaded_basis.len() != reply.basis_rank {
                if let Some(ref tmp_out) = requested_basis_out {
                    let _ = std::fs::remove_file(tmp_out);
                }
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(portia_exo::HarnessInternalError::SafetensorsSidecar {
                    path: st_path.display().to_string(),
                    detail: format!(
                        "loaded Visit-41 basis row count ({}) != reply.basis_rank ({})",
                        loaded_basis.len(),
                        reply.basis_rank
                    ),
                }
                .into());
            }
            if let Some(vault_dir) = deflation_vault_dir {
                if !loaded_basis.is_empty() {
                    let (sha16, canon_path) =
                        persist_deflation_basis_safetensors(vault_dir, &loaded_basis)?;
                    persisted_spec_sha16 = Some(sha16);
                    persisted_basis_path = Some(canon_path);
                }
            }
        }
        if let Some(ref tmp_out) = requested_basis_out {
            if persisted_basis_path.as_ref() != Some(tmp_out) {
                let _ = std::fs::remove_file(tmp_out);
            }
        }

        for (sib_idx, span_out) in reply.siblings.into_iter().enumerate() {
            let sib_seed = base_seed.wrapping_add(sib_idx as u64);
            let rollout = grade_completed_sibling_turn(
                sandbox,
                &tip_digest.jj_op_id,
                pre_turn_jj_op_id,
                turn_id,
                sib_idx,
                sib_seed,
                &bank_policy,
                &base_turn,
                span_out,
                baseline_fail_tokens,
                tokenizer_harness,
                &mut best_k_div,
                &mut best_unforced_locus,
                &mut evaluate_sibling,
            )
            .await?;
            siblings.push(rollout);
        }

        let baseline_captured_sites = siblings
            .iter()
            .find(|sib| {
                !sib.passed
                    && sib.turn_tokens == baseline_fail_tokens
                    && !sib.captured_sites.is_empty()
            })
            .or_else(|| {
                siblings.iter().find(|sib| {
                    sib.turn_tokens == baseline_fail_tokens && !sib.captured_sites.is_empty()
                })
            })
            .map(|sib| sib.captured_sites.clone())
            .unwrap_or_default();

        sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;
        return Ok(SiblingMiningReceipt {
            target_turn_id: turn_id,
            restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
            restored_pre_turn_snapshot_id: pre_turn_snapshot_id.clone(),
            prefix_unchanged_tokens,
            baseline_fail_tokens: baseline_fail_tokens.to_vec(),
            discovery_arm: Some(reply.discovery_arm),
            deflation_unavailable_fallback: false,
            baseline_held_out_h0_pass: None,
            siblings,
            best_k_div,
            best_unforced_locus,
            basis_rank: reply.basis_rank,
            stem_token_counts: reply.stem_token_counts,
            max_pairwise_whitened_abs_cos: Some(reply.max_pairwise_whitened_abs_cos),
            basis_safetensors_path: persisted_basis_path.or(reply.basis_safetensors_path),
            basis_spec_sha16: persisted_spec_sha16,
            baseline_k_div_cursors: reply.baseline_k_div_cursors,
            baseline_captured_sites,
        });
    }

    if let Some(ref tmp_out) = requested_basis_out {
        let _ = std::fs::remove_file(tmp_out);
    }

    // Legacy unit-test mock fallback (`WorkerFatalError::UnknownOp` only): sequential `generate_span`
    // turns reading `st.residual` (`resid_post`) strictly.
    let capture_req = CaptureRequest {
        layers: Vec::new(),
        sites: base_turn.capture_sites.clone(),
        values: CaptureValues::PreMlpAndResidual,
    };
    let mut qr_basis: Vec<Vec<f32>> = Vec::new();

    for sib_idx in 0..k_siblings {
        if sib_idx > 0
            && worker
                .replay_from_snapshot_with_sha(
                    pre_turn_snapshot_id.clone(),
                    prefix_unchanged_tokens,
                    Some(expected_prefix_sha.clone()),
                    Vec::new(),
                    None,
                )
                .is_err()
        {
            if let Err(reset_err) = worker.reset_session() {
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(reset_err.into());
            }
            if let Err(prefill_err) = crate::flight_cmd::prefill_context_tree_spans(
                worker,
                &state_at_t_minus_1.context_tree,
            ) {
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(prefill_err);
            }
        }

        let mut spec = base_spec.clone();
        let sib_seed = base_seed
            .wrapping_add((u64::from(turn_id.0) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(sib_idx as u64);
        spec.sampling.seed = Some(sib_seed);
        spec.capture_sites.clone_from(&base_turn.capture_sites);
        spec.capture_residual = true;
        for branch in &mut spec.branches {
            if let Some(ref mut gear) = branch.plan_gear_shift {
                gear.arm_visit41_deflator = !qr_basis.is_empty();
            }
        }
        spec.visit41_deflator = if qr_basis.is_empty() {
            None
        } else if let Some(vault_dir) = deflation_vault_dir {
            Some(build_deflation_wire_spec_safetensors(vault_dir, &qr_basis)?)
        } else {
            Some(Visit41DeflationWireSpec {
                gamma: 1.0,
                prior_whitened_vectors: qr_basis.clone(),
                rut_cosine_threshold: Some(0.98),
                ..Visit41DeflationWireSpec::default()
            })
        };

        let span_out = worker.generate_span(spec.clone(), &capture_req)?;
        let raw_dir: Vec<f32> = match span_out.captured_sites.get(&v41_site) {
            None => {
                let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                return Err(GymError::MissingVisit41Capture {
                    turn_id,
                    sibling_index: sib_idx,
                    site: v41_site,
                    detail: "worker returned no captured_sites entry for requested site 17@2"
                        .to_string(),
                });
            }
            Some(st) => {
                let Some(src) = st.residual.as_deref() else {
                    let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                    return Err(GymError::MissingVisit41Capture {
                        turn_id,
                        sibling_index: sib_idx,
                        site: v41_site,
                        detail: "worker returned no Visit-41 residual (`resid_post`) for site 17@2"
                            .to_string(),
                    });
                };
                if src.is_empty() || src.iter().any(|x| !x.is_finite()) {
                    let _ = sandbox.rewind_to_op(&tip_digest.jj_op_id).await;
                    return Err(GymError::MissingVisit41Capture {
                        turn_id,
                        sibling_index: sib_idx,
                        site: v41_site,
                        detail: format!(
                            "captured Visit-41 resid_post vector is empty or non-finite (len={})",
                            src.len()
                        ),
                    });
                }
                src.iter().map(|&x| x as f32).collect()
            }
        };

        let _ = append_orthonormal_visit41_direction_whitened(&mut qr_basis, &raw_dir, whitening);

        let rollout = grade_completed_sibling_turn(
            sandbox,
            &tip_digest.jj_op_id,
            pre_turn_jj_op_id,
            turn_id,
            sib_idx,
            sib_seed,
            &bank_policy,
            &spec,
            span_out,
            baseline_fail_tokens,
            tokenizer_harness,
            &mut best_k_div,
            &mut best_unforced_locus,
            &mut evaluate_sibling,
        )
        .await?;
        siblings.push(rollout);
    }

    let (basis_spec_sha16, basis_safetensors_path) = match deflation_vault_dir {
        Some(vault_dir) if !qr_basis.is_empty() => {
            let (sha16, path) = persist_deflation_basis_safetensors(vault_dir, &qr_basis)?;
            (Some(sha16), Some(path))
        }
        _ => (None, None),
    };

    let baseline_captured_sites = siblings
        .iter()
        .find(|sib| {
            !sib.passed
                && sib.turn_tokens == baseline_fail_tokens
                && !sib.captured_sites.is_empty()
        })
        .or_else(|| {
            siblings
                .iter()
                .find(|sib| sib.turn_tokens == baseline_fail_tokens && !sib.captured_sites.is_empty())
        })
        .map(|sib| sib.captured_sites.clone())
        .unwrap_or_default();

    sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;

    Ok(SiblingMiningReceipt {
        target_turn_id: turn_id,
        restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
        restored_pre_turn_snapshot_id: pre_turn_snapshot_id.clone(),
        prefix_unchanged_tokens,
        baseline_fail_tokens: baseline_fail_tokens.to_vec(),
        discovery_arm: None,
        deflation_unavailable_fallback: true,
        baseline_held_out_h0_pass: None,
        siblings,
        best_k_div,
        best_unforced_locus,
        basis_rank: qr_basis.len(),
        stem_token_counts: Vec::new(),
        max_pairwise_whitened_abs_cos: None,
        basis_safetensors_path,
        basis_spec_sha16,
        baseline_k_div_cursors: Vec::new(),
        baseline_captured_sites,
    })
}

/// Rewind `sandbox` to `pre_turn_jj_op_id` AND roll `worker` KV cache back to
/// `(pre_turn_snapshot_id, prefix_unchanged_tokens)` (`ΔPrefix == 0`) before every sibling in
/// `0..k_siblings`, using default `Visit-41` carrier-spike whitening (`Spec 02 §3.2`, `§5.1`).
#[allow(clippy::too_many_arguments)]
pub async fn mine_visit41_siblings_at_turn<P, W, F>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    state_at_t_minus_1: &ExoEpisodeState,
    turn_id: TurnId,
    pre_turn_jj_op_id: &str,
    pre_turn_snapshot_id: &SnapshotId,
    prefix_unchanged_tokens: usize,
    baseline_fail_tokens: &[u32],
    k_siblings: usize,
    base_seed: u64,
    mut evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: AsyncFnMut(&mut JjSandbox<P>, usize, ExoChannel, String, Option<ExoToolOutcome>) -> Result<bool, GymError>,
{
    mine_visit41_siblings_at_turn_with_options(
        sandbox,
        worker,
        state_at_t_minus_1,
        turn_id,
        pre_turn_jj_op_id,
        pre_turn_snapshot_id,
        prefix_unchanged_tokens,
        baseline_fail_tokens,
        k_siblings,
        base_seed,
        &Visit41WhiteningSpec::default(),
        None,
        async |sb, sib_idx, ch, _call_opt, raw_payload, outcome_opt| {
            evaluate_sibling(sb, sib_idx, ch, raw_payload, outcome_opt).await
        },
    )
    .await
}

/// Resolve the isolated per-episode `D1` staging directory `<root_bundle_dir>/.episodes_staging/<sanitized_episode_id>`
/// used by `portia-lab gym` so concurrent `--jobs >= 2` workers never interleave `states.safetensors`
/// rows ahead of `anchors.parquet`.
#[must_use]
pub fn episode_staging_bundle_dir(root_bundle_dir: &Path, episode_id: &str) -> PathBuf {
    let sanitized: String = episode_id
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe_slug = if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        "episode".to_string()
    } else {
        sanitized
    };
    root_bundle_dir.join(".episodes_staging").join(safe_slug)
}

/// Remove an episode's temporary staging directory and best-effort prune `<root>/.episodes_staging`
/// once the last concurrent episode finishes (`std::fs::remove_dir` is a no-op if non-empty).
pub fn cleanup_episode_staging_bundle_dir(staging_dir: &Path) {
    let _ = std::fs::remove_dir_all(staging_dir);
    if let Some(parent) = staging_dir.parent() {
        if parent.file_name().and_then(|s| s.to_str()) == Some(".episodes_staging") {
            let _ = std::fs::remove_dir(parent);
        }
    }
}

/// Finalize a per-episode staged `D1` bundle (`truncating any orphaned trailing state rows from a
/// timed-out turn`, flushing `anchors.parquet` + `h0_pass`, atomically merging and rebasing `(anchors, states, expert_fires, attn_spans)` into
/// `root_bundle_dir`, rebasing `turn_records[*].visit41_anchor_id` in-place, and removing
/// `staging_dir`).
#[allow(clippy::too_many_arguments)]
pub fn finalize_and_merge_staged_episode_d1_bundle(
    staging_dir: &Path,
    root_bundle_dir: &Path,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    anchor_kinds: &[ExoAnchorKind],
    turn_records: &mut [ActorTurnStreamRecord],
    episode_passed: Option<bool>,
) -> Result<(ParquetSafetensorsBundlePaths, std::collections::BTreeMap<i64, AnchorId>), GymError> {
    let eff_kinds = if anchor_kinds.is_empty() {
        &[ExoAnchorKind::CotEndHandoff][..]
    } else {
        anchor_kinds
    };
    let eff_kinds_len = eff_kinds.len().max(1);

    // B12: If `root_bundle_dir`'s active generation ALREADY contains published `PrimaryEpisode`
    // rows for `episode_id` (e.g. retry after `current` switched before compatibility-copy refresh
    // or SQLite remap completed), reconcile `id_remap` idempotently without duplicating rows!
    let existing_root_read = resolve_d1_bundle_read_paths(root_bundle_dir);
    if existing_root_read.anchors_parquet.is_file() {
        if let Ok(existing_rows) = read_d1_anchors_parquet(&existing_root_read.anchors_parquet) {
            let mut ep_rows: Vec<_> = existing_rows
                .into_iter()
                .filter(|r| {
                    r.run_id == episode_id
                        && r.trajectory_role == portia_core::exo::TrajectoryRole::PrimaryEpisode
                })
                .collect();
            if !ep_rows.is_empty() {
                ep_rows.sort_by_key(|r| r.anchor_id);
                let mut local_ids: Vec<i64> = Vec::new();
                for (idx, rec) in turn_records.iter().enumerate() {
                    if let Some(tel) = rec
                        .anchor_telemetry
                        .as_ref()
                        .filter(|t| !t.captured_anchor_kinds.is_empty())
                    {
                        for (k_off, kind) in tel.captured_anchor_kinds.iter().enumerate() {
                            if let Some(&aid) = tel.anchor_ids_by_kind.get(kind) {
                                local_ids.push(aid);
                            } else if let Some(base) = rec.visit41_anchor_id {
                                local_ids.push(base.saturating_add(i64::try_from(k_off).unwrap_or(0)));
                            }
                        }
                    } else if let Some(base) = rec.visit41_anchor_id {
                        for k_off in 0..eff_kinds_len {
                            local_ids.push(base.saturating_add(i64::try_from(k_off).unwrap_or(0)));
                        }
                    } else if let Ok(aid) = i64::try_from(idx) {
                        local_ids.push(aid);
                    }
                }
                let mut id_remap = std::collections::BTreeMap::new();
                for (loc, row) in local_ids.into_iter().zip(ep_rows.iter()) {
                    id_remap.insert(loc, row.anchor_id);
                }
                if let Some(passed) = episode_passed {
                    let _ = backfill_episode_h0_pass_parquet(
                        root_bundle_dir,
                        Some(task_id),
                        Some(episode_id),
                        passed,
                    )?;
                }
                let i64_remap: std::collections::BTreeMap<i64, i64> = id_remap
                    .iter()
                    .map(|(&l, &g)| (l, g.as_i64()))
                    .collect();
                for rec in turn_records.iter_mut() {
                    if let Some(local_aid) = rec.visit41_anchor_id {
                        if let Some(&global_aid) = id_remap.get(&local_aid) {
                            rec.visit41_anchor_id = Some(global_aid.as_i64());
                        }
                    }
                    if let Some(ref mut tel) = rec.anchor_telemetry {
                        tel.rebase_anchor_ids(&i64_remap);
                    }
                }
                cleanup_episode_staging_bundle_dir(staging_dir);
                return Ok((
                    ParquetSafetensorsBundlePaths::from_bundle_dir(root_bundle_dir),
                    id_remap,
                ));
            }
        }
    }

    let expected_staged_anchors: usize = turn_records
        .iter()
        .map(|rec| {
            if let Some(tel) = rec
                .anchor_telemetry
                .as_ref()
                .filter(|t| !t.captured_anchor_kinds.is_empty())
            {
                tel.captured_anchor_kinds.len()
            } else if rec.visit41_anchor_id.is_some() {
                eff_kinds_len
            } else {
                1
            }
        })
        .sum();

    let staging_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(staging_dir);
    truncate_d1_states_safetensors_to_anchors(
        &staging_paths.states_safetensors,
        expected_staged_anchors,
    )
    .map_err(|e| GymError::ParquetBundleWrite {
        path: staging_paths.states_safetensors.display().to_string(),
        detail: e.to_string(),
    })?;

    write_episode_anchors_parquet(
        staging_dir,
        episode_id,
        task_id,
        arm,
        anchor_kinds,
        turn_records,
        episode_passed,
    )?;
    if let Some(passed) = episode_passed {
        let _ = backfill_episode_h0_pass_parquet(
            staging_dir,
            Some(task_id),
            Some(episode_id),
            passed,
        )?;
    }

    let root_paths = ParquetSafetensorsBundlePaths::from_bundle_dir(root_bundle_dir);
    let (merged_paths, id_remap) =
        merge_episode_d1_bundle_into_root(staging_dir, root_bundle_dir).map_err(|e| {
            GymError::ParquetBundleWrite {
                path: root_paths.anchors_parquet.display().to_string(),
                detail: format!("{e}; retained episode capture at {}", staging_dir.display()),
            }
        })?;

    let i64_remap: std::collections::BTreeMap<i64, i64> = id_remap
        .iter()
        .map(|(&l, &g)| (l, g.as_i64()))
        .collect();
    for rec in turn_records.iter_mut() {
        if let Some(local_aid) = rec.visit41_anchor_id {
            if let Some(&global_aid) = id_remap.get(&local_aid) {
                rec.visit41_anchor_id = Some(global_aid.as_i64());
            }
        }
        if let Some(ref mut tel) = rec.anchor_telemetry {
            tel.rebase_anchor_ids(&i64_remap);
        }
    }
    cleanup_episode_staging_bundle_dir(staging_dir);

    Ok((merged_paths, id_remap))
}

/// Atomically backfill `h0_pass` in `<bundle_dir>/anchors.parquet` in pure Rust (`S3 P1-3`,
/// restricted to `TrajectoryRole::PrimaryEpisode` rows per `M-3`).
pub fn backfill_episode_h0_pass_parquet(
    bundle_dir: &Path,
    task_id: Option<&str>,
    run_id: Option<&str>,
    h0_pass: bool,
) -> Result<usize, GymError> {
    let bundle = portia_compiler::inkling::resolve_d1_bundle_read_paths(bundle_dir);
    if !bundle.anchors_parquet.is_file() {
        return Ok(0);
    }

    backfill_d1_h0_pass_parquet(bundle_dir, task_id, run_id, h0_pass).map_err(|e| {
        GymError::ParquetBundleWrite {
            path: bundle.anchors_parquet.display().to_string(),
            detail: e.to_string(),
        }
    })
}

fn d1_int32(
    bundle_dir: &Path,
    field: &str,
    value: impl TryInto<i32> + std::fmt::Display + Copy,
) -> Result<i32, GymError> {
    value.try_into().map_err(|_| GymError::ParquetBundleWrite {
        path: bundle_dir.display().to_string(),
        detail: format!("{field} value {value} exceeds the D1 Int32 column range"),
    })
}

/// Write or atomically append episode turn anchor metadata into the canonical 4-file `D1` bundle
/// (`anchors.parquet`, `expert_fires.parquet`, `attn_spans.parquet`, `states.safetensors`) in pure Rust.
pub fn write_episode_anchors_parquet(
    bundle_dir: &Path,
    episode_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    anchor_kinds: &[ExoAnchorKind],
    turn_records: &[ActorTurnStreamRecord],
    episode_passed: Option<bool>,
) -> Result<PathBuf, GymError> {
    let repo_slug = portia_core::exo::RepoSlug::infer_from_task_id(task_id);
    let effective_kinds = if anchor_kinds.is_empty() {
        &[ExoAnchorKind::CotEndHandoff][..]
    } else {
        anchor_kinds
    };

    let mut anchors = Vec::with_capacity(turn_records.len() * effective_kinds.len());
    let mut expert_fires = Vec::new();
    let mut attn_spans = Vec::new();
    for (idx, rec) in turn_records.iter().enumerate() {
        let posture = serde_json::to_value(rec.posture_after)?;
        let posture_txt = posture.as_str().unwrap_or("clean");
        let actor_str = rec.actor_id.as_str();
        let actor_path = if actor_str == "root" {
            "/root".to_string()
        } else {
            format!("/root/{actor_str}")
        };
        let handoff_tok_idx = rec
            .bank_spans
            .iter()
            .find(|s| {
                matches!(
                    s.phase,
                    RelayPhase::ModeLabel | RelayPhase::PostThinkingPrefill
                )
            })
            .map_or_else(
                || rec.bank_spans.last().map_or(0, |s| s.token_hi),
                |s| s.token_lo,
            );
        let kv_tokens = rec
            .bank_spans
            .last()
            .map_or(handoff_tok_idx, |s| s.token_hi);
        let mutated = rec.outcome_ok
            && matches!(
                rec.channel,
                ExoChannel::Edit | ExoChannel::Commit | ExoChannel::Rewind
            )
            && rec.jj_op_id != rec.pre_turn_jj_op_id;
        let bounced = !rec.outcome_ok;
        let obs_preview =
            if !rec.outcome_ok && rec.posture_after == WorktreePosture::IntegrationUnverified {
                "integration_unverified".to_string()
            } else if rec.outcome_ok {
                format!("ok:{posture_txt}")
            } else {
                format!("err:{posture_txt}")
            };
        let phenom_tag = if !rec.outcome_ok && rec.channel == ExoChannel::Respond {
            Some("mech:premature_respond_bounce")
        } else if rec.posture_after == WorktreePosture::IntegrationUnverified {
            Some("mech:integration_unverified")
        } else {
            None
        };

        let tel_opt = rec.anchor_telemetry.as_ref();
        let kinds: &[ExoAnchorKind] = if let Some(tel) =
            tel_opt.filter(|t| !t.captured_anchor_kinds.is_empty())
        {
            &tel.captured_anchor_kinds
        } else if rec.visit41_anchor_id.is_some() {
            effective_kinds
        } else {
            &effective_kinds[..1]
        };

        let mut emitted_anchor_ids = std::collections::BTreeSet::new();
        for (k_offset, kind) in kinds.iter().enumerate() {
            let aid = tel_opt
                .and_then(|t| t.anchor_ids_by_kind.get(kind).copied())
                .or_else(|| match rec.visit41_anchor_id {
                    Some(base) => i64::try_from(k_offset)
                        .ok()
                        .and_then(|offset| base.checked_add(offset)),
                    None => i64::try_from(idx).ok(),
                })
                .ok_or_else(|| GymError::ParquetBundleWrite {
                    path: bundle_dir.display().to_string(),
                    detail: "episode anchor ID exceeds the D1 Int64 column range".to_owned(),
                })?;
            emitted_anchor_ids.insert(aid);

            let measured_tok_idx = tel_opt
                .and_then(|t| t.anchor_token_indices.get(kind).copied())
                .unwrap_or(handoff_tok_idx);
            let emitted_token_id = match tel_opt.and_then(|t| t.anchor_emitted_token_ids.get(kind).copied()) {
                Some(tid) => Some(d1_int32(bundle_dir, "emitted_token_id", tid)?),
                None => matches!(kind, ExoAnchorKind::CotEndHandoff)
                    .then(|| d1_int32(bundle_dir, "emitted_token_id", rec.channel.token_id()))
                    .transpose()?,
            };
            let opcode_margin_logits = tel_opt
                .and_then(|t| t.anchor_opcode_margins.get(kind).copied().flatten())
                .or_else(|| {
                    matches!(kind, ExoAnchorKind::CotEndHandoff)
                        .then(|| tel_opt.and_then(|t| t.opcode_margin_logits))
                        .flatten()
                })
                .filter(|m| m.is_finite());

            anchors.push(D1IncomingAnchor {
                requested_anchor_id: Some(aid),
                run_id: Some(episode_id.to_owned()),
                task_id: Some(task_id.to_owned()),
                repo_slug: Some(repo_slug.as_str().to_owned()),
                trajectory_role: Some(
                    portia_core::exo::TrajectoryRole::PrimaryEpisode.to_wire_string(),
                ),
                arm: Some(arm.as_str().to_owned()),
                habitat: Some("swe".to_owned()),
                actor_id: Some(actor_str.to_owned()),
                actor_path: Some(actor_path.clone()),
                role_stance: Some(rec.role_stance.as_str().to_owned()),
                turn_seq: Some(d1_int32(bundle_dir, "turn_seq", rec.global_step)?),
                anchor_kind: Some(kind.as_str().to_owned()),
                tok_idx: Some(d1_int32(bundle_dir, "tok_idx", measured_tok_idx)?),
                channel: Some(rec.channel.as_str().to_owned()),
                mutated: Some(mutated),
                bounced: Some(bounced),
                kv_tokens: Some(d1_int32(bundle_dir, "kv_tokens", kv_tokens)?),
                h0_pass: episode_passed,
                opcode_margin_logits,
                emitted_token_id,
                v41_whitened_max_lag4_cos: rec.v41_whitened_max_lag4_cos,
                obs_preview: Some(obs_preview.clone()),
                payload_preview: Some(format!("turn_id={} posture={posture_txt}", rec.turn_id.0)),
                route_score_domain: Some("exo_isa_13".to_owned()),
                phenomenon_tag: phenom_tag.map(str::to_owned),
                ..D1IncomingAnchor::default()
            });
        }

        // B4: Forward ONLY real worker-measured MoE router choices (`expert_fires`) and per-head
        // attention rows (`attn_spans`) — `0` fabricated Visit-47/head-0 projections!
        if let Some(tel) = tel_opt {
            for ef in &tel.top8_expert_fires {
                if emitted_anchor_ids.contains(&ef.anchor_id)
                    && ef.top8_ids.len() == ef.top8_weights.len()
                    && ef.top8_weights.iter().all(|w| w.is_finite())
                {
                    let parsed_ids: Result<Vec<ExpertIndex>, _> = ef
                        .top8_ids
                        .iter()
                        .map(|&id| ExpertIndex::try_new(id))
                        .collect();
                    let top8_ids = parsed_ids.map_err(|e| GymError::ParquetBundleWrite {
                        path: bundle_dir.display().to_string(),
                        detail: format!("invalid ExpertIndex in top8_expert_fires: {e}"),
                    })?;
                    expert_fires.push(D1IncomingExpertFire {
                        anchor_id: ef.anchor_id,
                        visit_idx: VisitStepIndex::new(usize::from(ef.visit_idx)),
                        layer: LayerIndex::new(usize::from(ef.layer)),
                        top8_ids,
                        top8_weights: ef.top8_weights.to_vec(),
                    });
                }
            }
            for sp in &tel.attn_spans {
                if emitted_anchor_ids.contains(&sp.anchor_id) && sp.attn_mass.is_finite() {
                    attn_spans.push(D1IncomingAttnSpan {
                        anchor_id: sp.anchor_id,
                        visit_idx: VisitStepIndex::new(usize::from(sp.visit_idx)),
                        head_id: sp.head_id,
                        span_kind: sp.span_kind.clone(),
                        attn_mass: sp.attn_mass,
                    });
                }
            }
        }
    }

    let existing = portia_compiler::inkling::resolve_d1_bundle_read_paths(bundle_dir);
    let req = D1AppendBundleRequest {
        anchors,
        expert_fires,
        attn_spans,
        site_visits: (!existing.states_safetensors.is_file()).then(Vec::new),
        ..D1AppendBundleRequest::default()
    };
    let bundle =
        append_or_upsert_d1_bundle(bundle_dir, &req).map_err(|e| GymError::ParquetBundleWrite {
            path: existing.anchors_parquet.display().to_string(),
            detail: e.to_string(),
        })?;
    Ok(bundle.anchors_parquet)
}

fn extract_captured_sites_row_f32(
    captured_sites: &portia_core::coords::SiteMap<portia_core::CapturedLayerState>,
    site_visits: &[i16],
    hidden_size: usize,
    vault_path: &Path,
    label: &str,
) -> Result<(Vec<f32>, Vec<f32>), GymError> {
    use portia_core::coords::{RecurrentLoopTopology, VisitStepIndex};

    if captured_sites.is_empty() {
        return Err(GymError::ParquetBundleWrite {
            path: vault_path.display().to_string(),
            detail: format!(
                "{label} has empty captured_sites; appending Phenomenon Vault rows without real [n_sites, D] states is forbidden"
            ),
        });
    }
    let mut mlp_row = Vec::with_capacity(site_visits.len() * hidden_size);
    let mut res_row = Vec::with_capacity(site_visits.len() * hidden_size);
    for &vs_i16 in site_visits {
        let vs_usize = usize::try_from(vs_i16).map_err(|_| GymError::ParquetBundleWrite {
            path: vault_path.display().to_string(),
            detail: format!("negative site_visit={vs_i16} in Phenomenon Vault"),
        })?;
        let coord = RecurrentLoopTopology::INKLING_2_MINI_3PASS
            .step_to_site(VisitStepIndex::new(vs_usize))
            .ok_or_else(|| GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!("invalid site_visit={vs_usize} for INKLING_2_MINI_3PASS"),
            })?;
        let st = captured_sites
            .get(&coord)
            .ok_or_else(|| GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!("{label} missing captured_sites entry for site {coord} (step {vs_usize})"),
            })?;
        if st.pre_mlp.len() != hidden_size || st.pre_mlp.iter().any(|x| !x.is_finite()) {
            return Err(GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!(
                    "{label} site {coord} pre_mlp length={} (expected {hidden_size}) or non-finite",
                    st.pre_mlp.len()
                ),
            });
        }
        let Some(ref res_vec) = st.residual else {
            return Err(GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!("{label} site {coord} missing residual (`resid_post`) vector"),
            });
        };
        if res_vec.len() != hidden_size || res_vec.iter().any(|x| !x.is_finite()) {
            return Err(GymError::ParquetBundleWrite {
                path: vault_path.display().to_string(),
                detail: format!(
                    "{label} site {coord} residual length={} (expected {hidden_size}) or non-finite",
                    res_vec.len()
                ),
            });
        }
        mlp_row.extend(st.pre_mlp.iter().map(|&v| v as f32));
        res_row.extend(res_vec.iter().map(|&v| v as f32));
    }
    Ok((mlp_row, res_row))
}

/// Append `(Sibling_Pass ⊥ Sibling_Fail)` `k_div_pre_cursor` + `k_div` contrast rows from a
/// [`SiblingMiningReceipt`] into a canonical `D1` Phenomenon Vault (`anchors.parquet` +
/// `states.safetensors`), stamping explicit [`portia_core::exo::TrajectoryRole`] and [`portia_core::exo::RepoSlug`],
/// computing real `first_token_divergence` on `turn_tokens`, and requiring real `[n_sites, D]` state tensors (`M-3`, `M-4`).
#[allow(clippy::too_many_arguments)]
pub fn append_mined_siblings_to_phenomenon_vault(
    vault_dir: &Path,
    run_id: &str,
    task_id: &str,
    arm: D1ExperimentArm,
    parent_anchor_id: Option<i64>,
    phenomenon_tag: Option<&str>,
    mining: &SiblingMiningReceipt,
) -> Result<ParquetSafetensorsBundlePaths, GymError> {
    use portia_compiler::inkling::{
        first_token_divergence, resolve_d1_bundle_read_paths, D1StatesTensors,
    };
    use portia_core::coords::RecurrentLoopTopology;
    use portia_core::exo::{RepoSlug, TrajectoryRole};

    let read_paths = resolve_d1_bundle_read_paths(vault_dir);
    let divergent_siblings: Vec<(&MinedSiblingRollout, usize)> = mining
        .siblings
        .iter()
        .filter_map(|sib| {
            let k_div = first_token_divergence(&sib.turn_tokens, &mining.baseline_fail_tokens)?;
            (k_div < sib.turn_tokens.len() && k_div < mining.baseline_fail_tokens.len())
                .then_some((sib, k_div))
        })
        .collect();

    if divergent_siblings.is_empty() {
        if read_paths.anchors_parquet.is_file() {
            return Ok(ParquetSafetensorsBundlePaths::from_bundle_dir(vault_dir));
        }
        return Err(GymError::ParquetBundleWrite {
            path: read_paths.anchors_parquet.display().to_string(),
            detail: "no mined sibling diverged from baseline_fail_tokens (skipping synthetic k_div fabrication)"
                .to_string(),
        });
    }

    let existing_states = if read_paths.states_safetensors.is_file()
        && std::fs::metadata(&read_paths.states_safetensors).is_ok_and(|m| m.len() > 0)
    {
        Some(
            D1StatesTensors::read_from_safetensors_path(&read_paths.states_safetensors).map_err(
                |e| GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: e.to_string(),
                },
            )?,
        )
    } else {
        None
    };

    let has_measured_cursors = !mining.baseline_k_div_cursors.is_empty()
        || divergent_siblings
            .iter()
            .any(|(sib, _)| sib.k_div_post_cursor.is_some() || sib.k_div_pre_cursor.is_some());

    let (site_visits, hidden_size) = if let Some(ref st) = existing_states {
        (st.site_visits.clone(), st.hidden_size)
    } else {
        let sample_map = if let Some(cur) = mining.baseline_k_div_cursors.first() {
            &cur.captured_sites
        } else if let Some(cur) = divergent_siblings[0].0.k_div_post_cursor.as_ref() {
            &cur.captured_sites
        } else if !mining.baseline_captured_sites.is_empty() {
            &mining.baseline_captured_sites
        } else {
            &divergent_siblings[0].0.captured_sites
        };
        if sample_map.is_empty() {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "cannot initialize Phenomenon Vault without captured_sites on mined siblings"
                    .to_string(),
            });
        }
        let mut sv = Vec::with_capacity(sample_map.len());
        let mut d_opt = None;
        for (&coord, st) in sample_map {
            let step = RecurrentLoopTopology::INKLING_2_MINI_3PASS
                .site_to_step(coord)
                .ok_or_else(|| GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: format!("invalid site {coord} in captured_sites"),
                })?;
            sv.push(i16::try_from(step.get()).unwrap_or(41));
            if d_opt.is_none() {
                d_opt = Some(st.pre_mlp.len());
            }
        }
        sv.sort_unstable();
        let d = d_opt.filter(|&d| d > 0).ok_or_else(|| GymError::ParquetBundleWrite {
            path: read_paths.states_safetensors.display().to_string(),
            detail: "captured_sites pre_mlp has hidden_size == 0".to_string(),
        })?;
        (sv, d)
    };

    // B2: When appending to an existing flight/episode vault (`existing_states.is_some()`), require
    // an exact in-bounds `parent_anchor_id` rather than substituting `global_step` or leaving `None`!
    let existing_parent = if let Some(ref st) = existing_states {
        let Some(pid) = parent_anchor_id else {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "missing parent_anchor_id when appending counterfactual siblings into an existing vault (B2)"
                    .to_string(),
            });
        };
        let pid_u = usize::try_from(pid).map_err(|_| GymError::ParquetBundleWrite {
            path: read_paths.states_safetensors.display().to_string(),
            detail: format!("negative parent_anchor_id={pid} for existing vault"),
        })?;
        if pid_u >= st.n_anchors {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: format!(
                    "parent_anchor_id={pid_u} >= existing states.n_anchors={} (missing parent anchor in vault)",
                    st.n_anchors
                ),
            });
        }
        Some(pid)
    } else {
        None
    };

    let shared = D1IncomingAnchor {
        run_id: Some(run_id.to_owned()),
        task_id: Some(task_id.to_owned()),
        repo_slug: Some(RepoSlug::infer_from_task_id(task_id).as_str().to_owned()),
        arm: Some(arm.as_str().to_owned()),
        habitat: Some("swe".to_owned()),
        actor_id: Some("root".to_owned()),
        actor_path: Some("/root".to_owned()),
        role_stance: Some("implementer".to_owned()),
        turn_seq: Some(d1_int32(vault_dir, "turn_seq", mining.target_turn_id.0)?),
        route_score_domain: Some("exo_isa_13".to_owned()),
        phenomenon_tag: phenomenon_tag.map(str::to_owned),
        ..D1IncomingAnchor::default()
    };
    let token_position = |field, offset| {
        d1_int32(
            vault_dir,
            field,
            mining.prefix_unchanged_tokens.saturating_add(offset),
        )
    };

    let mut anchors = Vec::new();
    let mut batch_mlp_f32 = Vec::new();
    let mut batch_res_f32 = Vec::new();

    if has_measured_cursors {
        // B2 + B3: True measured pre-divergence (`k_div - 1` -> `k_div_pre_cursor`) and post-divergence
        // (`k_div` -> `k_div`) cursor coordinates for BOTH baseline and divergent siblings, with
        // `h0_pass` restricted strictly to verified `HeldOutVerifierSpec` root-patch verdicts!
        let base_map: std::collections::BTreeMap<usize, &ExoCursorSiteCapture> = mining
            .baseline_k_div_cursors
            .iter()
            .map(|c| (c.turn_token_offset, c))
            .collect();

        let mut next_temp_aid: i64 = -1;
        let mut alloc_temp_aid = || -> i64 {
            let cur = next_temp_aid;
            next_temp_aid -= 1;
            cur
        };

        let mut base_post_aid_by_kdiv: std::collections::BTreeMap<usize, i64> =
            std::collections::BTreeMap::new();

        for (sib, k_div) in divergent_siblings {
            let role = TrajectoryRole::CounterfactualSibling {
                sibling_idx: u32::try_from(sib.sibling_index).map_err(|_| {
                    GymError::ParquetBundleWrite {
                        path: vault_dir.display().to_string(),
                        detail: format!("sibling index {} exceeds u32", sib.sibling_index),
                    }
                })?,
            };
            let sib_post = sib.k_div_post_cursor.as_ref().ok_or_else(|| {
                GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: format!(
                        "sibling#{} missing measured k_div_post_cursor at k_div={k_div} (B2)",
                        sib.sibling_index
                    ),
                }
            })?;
            if sib_post.turn_token_offset != k_div || sib_post.token_id != sib.turn_tokens[k_div] {
                return Err(GymError::ParquetBundleWrite {
                    path: read_paths.states_safetensors.display().to_string(),
                    detail: format!(
                        "sibling#{} k_div_post_cursor coordinate mismatch: got (offset={}, token={}), expected ({k_div}, {})",
                        sib.sibling_index,
                        sib_post.turn_token_offset,
                        sib_post.token_id,
                        sib.turn_tokens[k_div]
                    ),
                });
            }
            let sib_pre_opt = if k_div > 0 {
                let pre = sib.k_div_pre_cursor.as_ref().ok_or_else(|| {
                    GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "sibling#{} missing measured k_div_pre_cursor at k_div - 1 = {} (B2)",
                            sib.sibling_index,
                            k_div - 1
                        ),
                    }
                })?;
                if pre.turn_token_offset != k_div - 1 || pre.token_id != sib.turn_tokens[k_div - 1]
                {
                    return Err(GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "sibling#{} k_div_pre_cursor coordinate mismatch at offset {}",
                            sib.sibling_index,
                            k_div - 1
                        ),
                    });
                }
                Some(pre)
            } else {
                None
            };

            let sib_pre_aid_for_distinct_base = alloc_temp_aid();
            let base_post_aid = if let Some(&cached_aid) = base_post_aid_by_kdiv.get(&k_div) {
                cached_aid
            } else {
                let base_post_cap = base_map.get(&k_div).copied().ok_or_else(|| {
                    GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "missing baseline_k_div_cursors entry at k_div={k_div} (refusing to substitute handoff vector, B2)"
                        ),
                    }
                })?;
                if base_post_cap.token_id != mining.baseline_fail_tokens[k_div] {
                    return Err(GymError::ParquetBundleWrite {
                        path: read_paths.states_safetensors.display().to_string(),
                        detail: format!(
                            "baseline k_div={k_div} token mismatch ({} != {})",
                            base_post_cap.token_id, mining.baseline_fail_tokens[k_div]
                        ),
                    });
                }
                let is_first_kdiv = base_post_aid_by_kdiv.is_empty();
                let base_chain_parent = if is_first_kdiv {
                    existing_parent
                } else {
                    Some(sib_pre_aid_for_distinct_base)
                };
                if k_div > 0 {
                    let base_pre_cap = base_map.get(&(k_div - 1)).copied().ok_or_else(|| {
                        GymError::ParquetBundleWrite {
                            path: read_paths.states_safetensors.display().to_string(),
                            detail: format!(
                                "missing baseline_k_div_cursors entry at k_div - 1 = {} (B2)",
                                k_div - 1
                            ),
                        }
                    })?;
                    let (b_pre_mlp, b_pre_res) = extract_captured_sites_row_f32(
                        &base_pre_cap.captured_sites,
                        &site_visits,
                        hidden_size,
                        &read_paths.states_safetensors,
                        &format!("baseline_pre_cursor@{}", k_div - 1),
                    )?;
                    let b_pre_aid = alloc_temp_aid();
                    anchors.push(D1IncomingAnchor {
                        requested_anchor_id: Some(b_pre_aid),
                        parent_anchor_id: base_chain_parent,
                        trajectory_role: Some(TrajectoryRole::CounterfactualBaseline.to_wire_string()),
                        anchor_kind: Some("k_div_pre_cursor".to_owned()),
                        tok_idx: Some(token_position("tok_idx", k_div - 1)?),
                        channel: Some("content_text".to_owned()),
                        mutated: Some(false),
                        bounced: Some(true),
                        kv_tokens: Some(token_position(
                            "kv_tokens",
                            mining.baseline_fail_tokens.len(),
                        )?),
                        h0_pass: mining.baseline_held_out_h0_pass,
                        emitted_token_id: Some(d1_int32(
                            vault_dir,
                            "emitted_token_id",
                            base_pre_cap.token_id,
                        )?),
                        payload_preview: Some(format!(
                            "baseline pre_cursor k_div={k_div} turn_id={}",
                            mining.target_turn_id.0
                        )),
                        obs_preview: Some("baseline_pre_cursor".to_owned()),
                        ..shared.clone()
                    });
                    batch_mlp_f32.extend_from_slice(&b_pre_mlp);
                    batch_res_f32.extend_from_slice(&b_pre_res);
                }

                let (b_post_mlp, b_post_res) = extract_captured_sites_row_f32(
                    &base_post_cap.captured_sites,
                    &site_visits,
                    hidden_size,
                    &read_paths.states_safetensors,
                    &format!("baseline_k_div@{k_div}"),
                )?;
                let b_post_aid = alloc_temp_aid();
                anchors.push(D1IncomingAnchor {
                    requested_anchor_id: Some(b_post_aid),
                    parent_anchor_id: base_chain_parent,
                    trajectory_role: Some(TrajectoryRole::CounterfactualBaseline.to_wire_string()),
                    anchor_kind: Some("k_div".to_owned()),
                    tok_idx: Some(token_position("tok_idx", k_div)?),
                    channel: Some("content_text".to_owned()),
                    mutated: Some(false),
                    bounced: Some(true),
                    kv_tokens: Some(token_position(
                        "kv_tokens",
                        mining.baseline_fail_tokens.len(),
                    )?),
                    h0_pass: mining.baseline_held_out_h0_pass,
                    emitted_token_id: Some(d1_int32(
                        vault_dir,
                        "emitted_token_id",
                        base_post_cap.token_id,
                    )?),
                    payload_preview: Some(format!(
                        "baseline k_div={k_div} turn_id={}",
                        mining.target_turn_id.0
                    )),
                    obs_preview: Some("baseline_k_div".to_owned()),
                    ..shared.clone()
                });
                batch_mlp_f32.extend_from_slice(&b_post_mlp);
                batch_res_f32.extend_from_slice(&b_post_res);
                base_post_aid_by_kdiv.insert(k_div, b_post_aid);
                b_post_aid
            };

            let sib_phenom = Some(
                phenomenon_tag
                    .unwrap_or(if sib.passed {
                        "mech:k_div_sibling_pass"
                    } else {
                        "mech:k_div_sibling_fail"
                    })
                    .to_owned(),
            );
            let sib_obs = Some(format!(
                "sib#{} local_check={} k_div={k_div}",
                sib.sibling_index, sib.passed
            ));

            if let Some(sib_pre) = sib_pre_opt {
                let (s_pre_mlp, s_pre_res) = extract_captured_sites_row_f32(
                    &sib_pre.captured_sites,
                    &site_visits,
                    hidden_size,
                    &read_paths.states_safetensors,
                    &format!("sibling#{}_pre_cursor", sib.sibling_index),
                )?;
                anchors.push(D1IncomingAnchor {
                    requested_anchor_id: Some(sib_pre_aid_for_distinct_base),
                    parent_anchor_id: Some(base_post_aid),
                    trajectory_role: Some(role.to_wire_string()),
                    anchor_kind: Some("k_div_pre_cursor".to_owned()),
                    tok_idx: Some(token_position("tok_idx", k_div - 1)?),
                    channel: Some(sib.channel.as_str().to_owned()),
                    mutated: Some(sib.passed),
                    bounced: Some(!sib.passed),
                    kv_tokens: Some(token_position("kv_tokens", sib.turn_tokens.len())?),
                    h0_pass: sib.held_out_h0_pass,
                    emitted_token_id: Some(d1_int32(
                        vault_dir,
                        "emitted_token_id",
                        sib_pre.token_id,
                    )?),
                    phenomenon_tag: sib_phenom.clone(),
                    payload_preview: Some(sib.raw_payload.chars().take(120).collect()),
                    obs_preview: sib_obs.clone(),
                    ..shared.clone()
                });
                batch_mlp_f32.extend_from_slice(&s_pre_mlp);
                batch_res_f32.extend_from_slice(&s_pre_res);
            }

            let (s_post_mlp, s_post_res) = extract_captured_sites_row_f32(
                &sib_post.captured_sites,
                &site_visits,
                hidden_size,
                &read_paths.states_safetensors,
                &format!("sibling#{}_k_div", sib.sibling_index),
            )?;
            let s_post_req_aid = sib_pre_opt
                .is_none()
                .then_some(sib_pre_aid_for_distinct_base);
            anchors.push(D1IncomingAnchor {
                requested_anchor_id: s_post_req_aid,
                parent_anchor_id: Some(base_post_aid),
                trajectory_role: Some(role.to_wire_string()),
                anchor_kind: Some("k_div".to_owned()),
                tok_idx: Some(token_position("tok_idx", k_div)?),
                channel: Some(sib.channel.as_str().to_owned()),
                mutated: Some(sib.passed),
                bounced: Some(!sib.passed),
                kv_tokens: Some(token_position("kv_tokens", sib.turn_tokens.len())?),
                h0_pass: sib.held_out_h0_pass,
                emitted_token_id: Some(d1_int32(
                    vault_dir,
                    "emitted_token_id",
                    sib_post.token_id,
                )?),
                phenomenon_tag: sib_phenom,
                payload_preview: Some(sib.raw_payload.chars().take(120).collect()),
                obs_preview: sib_obs,
                ..shared.clone()
            });
            batch_mlp_f32.extend_from_slice(&s_post_mlp);
            batch_res_f32.extend_from_slice(&s_post_res);
        }
    } else {
        // Legacy mock fallback (`0` measured `k_div` cursor maps, allowed ONLY when all divergent
        // siblings share a single `k_div` offset rather than duplicating one vector across positions):
        let distinct_k_divs: std::collections::BTreeSet<usize> =
            divergent_siblings.iter().map(|(_, kd)| *kd).collect();
        if distinct_k_divs.len() > 1 {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: format!(
                    "refusing to duplicate unmeasured handoff vector across {} distinct k_div offsets {:?} (provide measured baseline_k_div_cursors & k_div_post_cursor, B2)",
                    distinct_k_divs.len(),
                    distinct_k_divs
                ),
            });
        }
        if existing_states.is_some() && mining.baseline_captured_sites.is_empty() {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "refusing to substitute parent handoff vector for unmeasured k_div cursor in existing vault (B2)"
                    .to_string(),
            });
        }

        let baseline_rows_opt = if !mining.baseline_captured_sites.is_empty() {
            Some(extract_captured_sites_row_f32(
                &mining.baseline_captured_sites,
                &site_visits,
                hidden_size,
                &read_paths.states_safetensors,
                "baseline_captured_sites",
            )?)
        } else if existing_states.is_none()
            && divergent_siblings.iter().any(|(s, _)| s.passed)
            && divergent_siblings.iter().any(|(s, _)| !s.passed)
        {
            None
        } else {
            return Err(GymError::ParquetBundleWrite {
                path: read_paths.states_safetensors.display().to_string(),
                detail: "cannot append counterfactual baseline without measured cursor states (B2)"
                    .to_string(),
            });
        };

        let base_k_div = divergent_siblings[0].1;
        let branch_parent = if let Some((base_mlp, base_res)) = &baseline_rows_opt {
            let requested_anchor_id = Some(-1_i64);
            anchors.push(D1IncomingAnchor {
                requested_anchor_id,
                parent_anchor_id: existing_parent,
                trajectory_role: Some(TrajectoryRole::CounterfactualBaseline.to_wire_string()),
                anchor_kind: Some("k_div".to_owned()),
                tok_idx: Some(token_position("tok_idx", base_k_div)?),
                channel: Some("content_text".to_owned()),
                mutated: Some(false),
                bounced: Some(true),
                kv_tokens: Some(token_position(
                    "kv_tokens",
                    mining.baseline_fail_tokens.len(),
                )?),
                h0_pass: mining.baseline_held_out_h0_pass,
                emitted_token_id: Some(d1_int32(
                    vault_dir,
                    "emitted_token_id",
                    mining.baseline_fail_tokens[base_k_div],
                )?),
                payload_preview: Some(format!(
                    "baseline k_div={base_k_div} turn_id={}",
                    mining.target_turn_id.0
                )),
                obs_preview: Some("baseline_k_div".to_owned()),
                ..shared.clone()
            });
            batch_mlp_f32.extend_from_slice(base_mlp);
            batch_res_f32.extend_from_slice(base_res);
            requested_anchor_id
        } else {
            existing_parent
        };

        for (sib, k_div) in divergent_siblings {
            let (sib_mlp_row, sib_res_row) = extract_captured_sites_row_f32(
                &sib.captured_sites,
                &site_visits,
                hidden_size,
                &read_paths.states_safetensors,
                &format!("sibling#{}", sib.sibling_index),
            )?;
            let role = TrajectoryRole::CounterfactualSibling {
                sibling_idx: u32::try_from(sib.sibling_index).map_err(|_| {
                    GymError::ParquetBundleWrite {
                        path: vault_dir.display().to_string(),
                        detail: format!("sibling index {} exceeds u32", sib.sibling_index),
                    }
                })?,
            };
            anchors.push(D1IncomingAnchor {
                parent_anchor_id: branch_parent,
                trajectory_role: Some(role.to_wire_string()),
                anchor_kind: Some("k_div".to_owned()),
                tok_idx: Some(token_position("tok_idx", k_div)?),
                channel: Some(sib.channel.as_str().to_owned()),
                mutated: Some(sib.passed),
                bounced: Some(!sib.passed),
                kv_tokens: Some(token_position("kv_tokens", sib.turn_tokens.len())?),
                h0_pass: sib.held_out_h0_pass,
                emitted_token_id: Some(d1_int32(
                    vault_dir,
                    "emitted_token_id",
                    sib.turn_tokens[k_div],
                )?),
                phenomenon_tag: Some(
                    phenomenon_tag
                        .unwrap_or(if sib.passed {
                            "mech:k_div_sibling_pass"
                        } else {
                            "mech:k_div_sibling_fail"
                        })
                        .to_owned(),
                ),
                payload_preview: Some(sib.raw_payload.chars().take(120).collect()),
                obs_preview: Some(format!(
                    "sib#{} local_check={} k_div={k_div}",
                    sib.sibling_index, sib.passed
                )),
                ..shared.clone()
            });
            batch_mlp_f32.extend_from_slice(&sib_mlp_row);
            batch_res_f32.extend_from_slice(&sib_res_row);
        }
    }

    let incoming_states = D1StatesTensors::from_f32_slices(
        site_visits,
        anchors.len(),
        hidden_size,
        &batch_mlp_f32,
        &batch_res_f32,
        None,
    )
    .map_err(|e| GymError::ParquetBundleWrite {
        path: read_paths.states_safetensors.display().to_string(),
        detail: e.to_string(),
    })?;

    let req = D1AppendBundleRequest {
        anchors,
        states: Some(incoming_states),
        upsert_existing_ids: false,
        ..D1AppendBundleRequest::default()
    };
    append_or_upsert_d1_bundle(vault_dir, &req).map_err(|e| GymError::ParquetBundleWrite {
        path: read_paths.anchors_parquet.display().to_string(),
        detail: e.to_string(),
    })
}

/// Load [`ActorTurnStreamRecord`]s from a JSONL trace (`turns_stream.jsonl`, `<report>.episodes.jsonl`,
/// or `failures.jsonl`), optionally filtered by `episode_id` or `task_id`.
pub fn load_turn_records_from_jsonl_file(
    jsonl_path: &Path,
    episode_or_task_filter: Option<&str>,
) -> Result<Vec<ActorTurnStreamRecord>, GymError> {
    use std::io::BufRead;
    let file = std::fs::File::open(jsonl_path)?;
    let reader = std::io::BufReader::new(file);
    let mut out = Vec::new();
    let mut matched_episodes = std::collections::BTreeSet::new();
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)?;
        // Shape A: `GymEpisodeLedgerRecord` (`{"status": "completed", "task_id": ..., "episode": {...}}`)
        if let Some(ep_obj) = val.get("episode").filter(|v| v.is_object()) {
            let tid = ep_obj
                .get("task_id")
                .and_then(serde_json::Value::as_str)
                .or_else(|| val.get("task_id").and_then(serde_json::Value::as_str))
                .unwrap_or("");
            let eid = ep_obj
                .get("episode_id")
                .and_then(serde_json::Value::as_str)
                .or_else(|| val.get("episode_id").and_then(serde_json::Value::as_str))
                .unwrap_or("");
            if episode_or_task_filter
                .is_none_or(|f| f.is_empty() || f == eid || f == tid)
            {
                let attempt_key = if eid.is_empty() { tid } else { eid };
                if !attempt_key.is_empty() {
                    matched_episodes.insert(attempt_key.to_owned());
                }
                if let Some(arr) = ep_obj.get("actor_turn_records").and_then(serde_json::Value::as_array) {
                    for item in arr {
                        out.push(serde_json::from_value(item.clone())?);
                    }
                }
            }
            continue;
        }
        // Shape B: `GymEpisodeForensicPacket` (`failures.jsonl`)
        if let Some(arr) = val.get("actor_turn_records").and_then(serde_json::Value::as_array) {
            let tid = val.get("task_id").and_then(serde_json::Value::as_str).unwrap_or("");
            let eid = val.get("episode_id").and_then(serde_json::Value::as_str).unwrap_or("");
            if episode_or_task_filter
                .is_none_or(|f| f.is_empty() || f == eid || f == tid)
            {
                let attempt_key = if eid.is_empty() { tid } else { eid };
                if !attempt_key.is_empty() {
                    matched_episodes.insert(attempt_key.to_owned());
                }
                for item in arr {
                    out.push(serde_json::from_value(item.clone())?);
                }
            }
            continue;
        }
        // Shape C: `JsonlEnvelope` (`turns_stream.jsonl`)
        let eid = val
            .get("episode_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let tid = val
            .get("task_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if episode_or_task_filter
            .is_none_or(|f| f.is_empty() || f == eid || f == tid)
        {
            let attempt_key = if eid.is_empty() {
                tid.to_owned()
            } else {
                eid.to_owned()
            };
            if let Ok(rec) = serde_json::from_value::<ActorTurnStreamRecord>(val) {
                if !attempt_key.is_empty() {
                    matched_episodes.insert(attempt_key);
                }
                out.push(rec);
            }
        }
    }
    if matched_episodes.len() > 1 {
        return Err(GymError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "ambiguous JSONL episode filter {:?} matched multiple attempts {:?}",
                episode_or_task_filter, matched_episodes
            ),
        )));
    }
    out.sort_by_key(|r| r.global_step);
    Ok(out)
}
