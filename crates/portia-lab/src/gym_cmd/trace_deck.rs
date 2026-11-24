//! Streaming `turns_stream.jsonl` + `sqlx` SQLite (`exo_episodes`, `exo_turns`) trace deck,
//! `O(log_2 M)` `jj` milestone DAG bisector (`bisect_jj_milestones`), and `t - 1` `Visit-41`
//! QR-deflated sibling miner computing `k_div = first_diff(Pass, Fail)` (`Spec 02 §3`, `§5.1`).

use super::error::GymError;
use portia_core::coords::{LoopSiteCoord, VisitIndex};
use portia_core::exo::{ExoChannel, Visit41DeflationWireSpec};
use portia_core::relay::protocol::InklingExoIsaProtocol;
use portia_core::{CoalgebraDomainEnv, LayerIndex};
use portia_exo::sandbox::{execute_exo_tool_call, GuestExecPort, JjSandbox};
use portia_exo::scheduler::{ActorTurnStreamRecord, PenSpanWindow};
use portia_exo::{
    parse_channel_payload, ActorId, ExoEpisodeState, ExoToolOutcome, TurnId, WorktreePosture,
};
use portia_runtime::{CaptureRequest, CaptureValues, WorkerTransport};
use serde::{Deserialize, Serialize};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};
use sqlx::{Row, SqlitePool};
use std::future::Future;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Canonical `Visit-41` (`Pass 3 layers.17`, `0`-indexed `layer = 17, visit = 2`, step `41`)
/// `90.6°` commitment switchboard coordinate (`Spec 02 §3.2`).
#[must_use]
pub const fn visit41_site_coord() -> LoopSiteCoord {
    LoopSiteCoord::new(LayerIndex::new(17), VisitIndex::new(2))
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

/// Streaming dual-sink (`turns_stream.jsonl` + `sqlx` SQLite `exo_episodes` / `exo_turns`) trace deck.
pub struct GymTraceDeck {
    jsonl_path: Option<PathBuf>,
    sqlite_pool: Option<SqlitePool>,
}

impl GymTraceDeck {
    /// Open an optional `turns_stream.jsonl` file and/or `sqlx` SQLite trace database, creating
    /// `exo_episodes` and `exo_turns` tables idempotently.
    pub async fn open(
        jsonl_path: Option<&Path>,
        sqlite_db_path: Option<&Path>,
    ) -> Result<Self, GymError> {
        if let Some(jp) = jsonl_path {
            if let Some(parent) = jp.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent)?;
            }
        }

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
                        PRIMARY KEY (episode_id, global_step),
                        FOREIGN KEY (episode_id) REFERENCES exo_episodes(episode_id)
                    );
                    "#,
                )
                .execute(&pool)
                .await?;

                Some(pool)
            }
        };

        Ok(Self {
            jsonl_path: jsonl_path.map(Path::to_path_buf),
            sqlite_pool,
        })
    }

    #[must_use]
    pub const fn sqlite_pool(&self) -> Option<&SqlitePool> {
        self.sqlite_pool.as_ref()
    }

    /// Register the start of an episode in `exo_episodes`.
    pub async fn begin_episode(&self, row: &ExoEpisodeRow) -> Result<(), GymError> {
        let Some(pool) = &self.sqlite_pool else {
            return Ok(());
        };
        let seed_i64 = i64::from_ne_bytes(row.base_seed.to_ne_bytes());
        sqlx::query(
            r#"
            INSERT OR REPLACE INTO exo_episodes (
                episode_id, task_id, model, suite, base_git_rev, base_seed,
                started_unix_ms, turns_executed, final_posture, reward, verdict
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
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
        if let Some(jp) = &self.jsonl_path {
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(jp)?;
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
            writeln!(f, "{line}")?;
            f.flush()?;
        }

        if let Some(pool) = &self.sqlite_pool {
            let spans_json = serde_json::to_string(&rec.bank_spans)?;
            let role_txt = serde_json::to_value(rec.role_stance)?
                .as_str()
                .unwrap_or("implementer")
                .to_string();
            let posture_txt = serde_json::to_value(rec.posture_after)?
                .as_str()
                .unwrap_or("clean")
                .to_string();
            let rng_seed_txt = rec.rng_seed.to_string();

            sqlx::query(
                r#"
                INSERT OR REPLACE INTO exo_turns (
                    episode_id, global_step, actor_id, turn_id, role_stance, channel,
                    bank_spans_json, pre_turn_jj_op_id, jj_op_id, jj_commit_id,
                    rng_seed, posture_after, outcome_ok
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                "#,
            )
            .bind(episode_id)
            .bind(i64::from(rec.global_step))
            .bind(rec.actor_id.as_str())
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
            SELECT global_step, actor_id, turn_id, role_stance, channel,
                   bank_spans_json, pre_turn_jj_op_id, jj_op_id, jj_commit_id,
                   rng_seed, posture_after, outcome_ok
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

            out.push(ActorTurnStreamRecord {
                global_step,
                actor_id,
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
pub async fn bisect_jj_milestones<P, F, Fut>(
    sandbox: &mut JjSandbox<P>,
    milestones: &[JjMilestoneNode],
    mut holds_at_milestone: F,
) -> Result<JjBisectOutcome, GymError>
where
    P: GuestExecPort,
    F: FnMut(&JjMilestoneNode, &Path) -> Fut,
    Fut: Future<Output = Result<bool, GymError>>,
{
    if milestones.is_empty() {
        return Ok(JjBisectOutcome {
            last_passing_index: None,
            first_failing_milestone: None,
            probes_executed: 0,
        });
    }

    let tip_digest = sandbox.tracked_tree_digest().await?;
    let ws_root = sandbox.port().workspace_root().to_path_buf();
    let mut probes = 0usize;

    let mut eval_idx = async |idx: usize, sb: &mut JjSandbox<P>| -> Result<bool, GymError> {
        let node = &milestones[idx];
        sb.rewind_to_op(&node.jj_op_id).await?;
        probes += 1;
        holds_at_milestone(node, &ws_root).await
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

/// Compute exact first divergence cursor `k_div = first_diff(tokens_pass, tokens_fail)` (`Stụd #94`,
/// `Spec 02 §5.1`). Returns `None` iff both token sequences are identical.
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

/// Append `candidate` into an orthonormal `Visit-41` basis (`Q_k`) using `f64` Modified
/// Gram-Schmidt so `||I - gamma Q_k Q_k^T||_2 == 1.0` (`Spec 02 §3.2`).
pub fn append_orthonormal_visit41_direction(basis: &mut Vec<Vec<f32>>, candidate: &[f32]) -> bool {
    if candidate.is_empty() {
        return false;
    }
    let dim = candidate.len();
    let mut v: Vec<f64> = candidate.iter().map(|&x| f64::from(x)).collect();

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

fn fallback_direction_from_tokens(tokens: &[u32], dim: usize) -> Vec<f32> {
    let mut vec = vec![0.0f32; dim.max(8)];
    for (pos, &tok) in tokens.iter().enumerate() {
        let idx = (tok as usize).wrapping_mul(131).wrapping_add(pos * 17) % vec.len();
        let sign = if (tok.wrapping_add(pos as u32)).is_multiple_of(2) {
            1.0f32
        } else {
            -1.0f32
        };
        vec[idx] += sign / ((pos + 1) as f32).sqrt();
    }
    vec
}

/// Single `Visit-41` QR-deflated sibling rollout sampled from `t - 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinedSiblingRollout {
    pub sibling_index: usize,
    pub seed: u64,
    pub channel: ExoChannel,
    pub raw_payload: String,
    pub turn_tokens: Vec<u32>,
    pub passed: bool,
    pub k_div_vs_baseline_fail: Option<usize>,
}

/// Paired `Pass ⊥ Fail` `t - 1` counterfactual sibling bundle produced by `--mine-siblings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SiblingMiningReceipt {
    pub target_turn_id: TurnId,
    pub restored_pre_turn_jj_op_id: String,
    pub baseline_fail_tokens: Vec<u32>,
    pub siblings: Vec<MinedSiblingRollout>,
    /// Earliest `k_div = first_diff(Pass, Fail)` across passing siblings (`None` if 0 passed).
    pub best_k_div: Option<usize>,
    pub basis_rank: usize,
}

/// Rewind `sandbox` to `pre_turn_jj_op_id` (`t - 1`), sample `k_siblings` `Visit-41` QR-deflated
/// sibling turns on `worker`, execute each candidate action on the restored `t - 1` workspace,
/// evaluate via `evaluate_sibling`, and compute exact `k_div = first_diff(Pass, Fail)`
/// (`Spec 02 §3.2`, `§5.1`).
#[allow(clippy::too_many_arguments)]
pub async fn mine_visit41_siblings_at_turn<P, W, F, Fut>(
    sandbox: &mut JjSandbox<P>,
    worker: &mut W,
    state_at_t_minus_1: &ExoEpisodeState,
    turn_id: TurnId,
    pre_turn_jj_op_id: &str,
    baseline_fail_tokens: &[u32],
    k_siblings: usize,
    base_seed: u64,
    mut evaluate_sibling: F,
) -> Result<SiblingMiningReceipt, GymError>
where
    P: GuestExecPort,
    W: WorkerTransport + ?Sized,
    F: FnMut(usize, ExoChannel, String, Option<ExoToolOutcome>, PathBuf) -> Fut,
    Fut: Future<Output = Result<bool, GymError>>,
{
    let tip_digest = sandbox.tracked_tree_digest().await?;
    let ws_root = sandbox.port().workspace_root().to_path_buf();
    let t_usize = usize::try_from(turn_id.0).unwrap_or(0);
    let base_spec = state_at_t_minus_1
        .open_turn_spec(t_usize)
        .map_err(|e| portia_exo::HarnessInternalError::SchemaLowering {
            detail: e.to_string(),
        })?;

    let v41_site = visit41_site_coord();
    let capture_req = CaptureRequest {
        layers: Vec::new(),
        sites: vec![v41_site],
        values: CaptureValues::PreMlpAndResidual,
    };

    let mut qr_basis: Vec<Vec<f32>> = Vec::new();
    let mut siblings = Vec::with_capacity(k_siblings);
    let mut best_k_div: Option<usize> = None;

    for sib_idx in 0..k_siblings {
        sandbox.rewind_to_op(pre_turn_jj_op_id).await?;

        let mut spec = base_spec.clone();
        let sib_seed = base_seed
            .wrapping_add((u64::from(turn_id.0) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(sib_idx as u64);
        spec.sampling.seed = Some(sib_seed);
        spec.capture_sites = vec![v41_site];
        spec.capture_residual = true;
        for branch in &mut spec.branches {
            if let Some(ref mut gear) = branch.plan_gear_shift {
                gear.arm_visit41_deflator = !qr_basis.is_empty();
            }
        }
        spec.visit41_deflator = if qr_basis.is_empty() {
            None
        } else {
            Some(Visit41DeflationWireSpec {
                gamma: 1.0,
                prior_whitened_vectors: qr_basis.clone(),
                rut_cosine_threshold: Some(0.98),
            })
        };

        let span_out = worker.generate_span(spec.clone(), &capture_req)?;
        let captured_vec: Option<Vec<f32>> = span_out.captured_sites.get(&v41_site).map(|st| {
            let src = st.residual.as_deref().unwrap_or(&st.pre_mlp);
            src.iter().map(|&x| x as f32).collect()
        });

        let completed = InklingExoIsaProtocol::finalize_span_output(
            &worker.bank_resolution_policy(),
            &spec,
            span_out,
        )
        .map_err(portia_exo::HarnessInternalError::CoreProtocol)?;

        let turn_tokens: Vec<u32> = completed
            .spans
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();

        let raw_dir =
            captured_vec.unwrap_or_else(|| fallback_direction_from_tokens(&turn_tokens, 32));
        let _ = append_orthonormal_visit41_direction(&mut qr_basis, &raw_dir);

        let tool_outcome_opt = match parse_channel_payload(completed.mode, &completed.action.raw_payload)
        {
            Ok(call) => match execute_exo_tool_call(sandbox, turn_id, &call).await {
                Ok(Ok(ok_out)) => Some(ok_out),
                Ok(Err(model_err)) => Some(ExoToolOutcome::ModelError {
                    channel: completed.mode,
                    error: model_err,
                }),
                Err(_) => None,
            },
            Err(_) => None,
        };

        let passed = evaluate_sibling(
            sib_idx,
            completed.mode,
            completed.action.raw_payload.clone(),
            tool_outcome_opt,
            ws_root.clone(),
        )
        .await?;

        let k_div_vs_baseline_fail = if passed {
            let kd = compute_k_div_first_diff(&turn_tokens, baseline_fail_tokens);
            if let Some(k_val) = kd {
                best_k_div = Some(best_k_div.map_or(k_val, |prev| prev.min(k_val)));
            }
            kd
        } else {
            None
        };

        siblings.push(MinedSiblingRollout {
            sibling_index: sib_idx,
            seed: sib_seed,
            channel: completed.mode,
            raw_payload: completed.action.raw_payload,
            turn_tokens,
            passed,
            k_div_vs_baseline_fail,
        });
    }

    sandbox.rewind_to_op(&tip_digest.jj_op_id).await?;

    Ok(SiblingMiningReceipt {
        target_turn_id: turn_id,
        restored_pre_turn_jj_op_id: pre_turn_jj_op_id.to_string(),
        baseline_fail_tokens: baseline_fail_tokens.to_vec(),
        siblings,
        best_k_div,
        basis_rank: qr_basis.len(),
    })
}
