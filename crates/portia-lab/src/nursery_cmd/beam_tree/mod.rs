//! Collapsed-History 3-Stance SQL Beam-Tree Runner (`gpt-6-luna` + Snapshot Isolation).

pub(in crate::nursery_cmd) use self::helpers::seed_sql_steward_root_database_file;
use self::helpers::BeamFrontierParentState;
use self::node_exec::execute_beam_child_node;
use super::*;

mod helpers;
mod node_exec;

/// Single explored branch node in a multi-turn SQL synthetic-user beam tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchNodeRecord {
    pub node_id: usize,
    pub parent_node_id: Option<usize>,
    pub depth: usize,
    pub stance: UserPragmaticStance,
    pub user_utterance: String,
    pub sqlite_snapshot_path: PathBuf,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ask_exchanges: Vec<SynthUserAskExchange>,
    pub events: Vec<SessionEvent>,
    pub outcome_status: SessionOutcomeStatus,
}

/// Complete receipt emitted by [`run_sql_branching_beam_tree_episode`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchingTreeEpisodeReceipt {
    pub coordinate: ScenarioCoordinate,
    pub config: BranchingBeamConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_domain_description: Option<String>,
    pub total_luna_calls: usize,
    pub nodes: Vec<BranchNodeRecord>,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

impl BranchingTreeEpisodeReceipt {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize BranchingTreeEpisodeReceipt to JSON")
    }
}

/// Aggregate sweep summary across one or more [`BranchingTreeEpisodeReceipt`]s (`--synth-user luna`
/// or `--branch-factor > 1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiveBeamTreeSweepSummary {
    pub total_episodes: usize,
    pub total_explored_nodes: usize,
    pub total_luna_calls: usize,
    pub completed_nodes: usize,
    pub abstained_nodes: usize,
    pub failed_nodes: usize,
    pub config: BranchingBeamConfig,
    pub episode_receipts: Vec<BranchingTreeEpisodeReceipt>,
    pub harvested_counterexamples: Vec<HarvestedCounterexampleState>,
}

impl LiveBeamTreeSweepSummary {
    pub fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self)
            .context("failed to serialize LiveBeamTreeSweepSummary to JSON")
    }
}

/// Run a multi-turn SQL synthetic-user beam-tree episode using a temporary snapshot directory.
pub fn run_sql_branching_beam_tree_episode<U>(
    coordinate: ScenarioCoordinate,
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    config: BranchingBeamConfig,
    dynamic_scenario: Option<(String, Vec<String>)>,
) -> Result<BranchingTreeEpisodeReceipt>
where
    U: ThreeStanceSynthUserEnv + Clone + Send + 'static,
{
    let temp_dir = tempfile::Builder::new()
        .prefix("portia_luna_beam_tree_")
        .tempdir()
        .context("failed to allocate temporary directory for SQL beam-tree snapshots")?;
    run_sql_branching_beam_tree_episode_in_dir(
        coordinate,
        synth_user,
        worker,
        config,
        dynamic_scenario,
        temp_dir.path(),
    )
}

/// Run a multi-turn SQL synthetic-user beam-tree episode storing every node's isolated `.sqlite`
/// file snapshot inside `snapshot_dir` (`root.sqlite`, `node_0000.sqlite`, `node_0001.sqlite`, ...).
pub fn run_sql_branching_beam_tree_episode_in_dir<U>(
    mut coordinate: ScenarioCoordinate,
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    config: BranchingBeamConfig,
    dynamic_scenario: Option<(String, Vec<String>)>,
    snapshot_dir: &Path,
) -> Result<BranchingTreeEpisodeReceipt>
where
    U: ThreeStanceSynthUserEnv + Clone + Send + 'static,
{
    coordinate.app_type = AppType::Sql;
    std::fs::create_dir_all(snapshot_dir).with_context(|| {
        format!(
            "failed creating SQL beam-tree snapshot directory {:?}",
            snapshot_dir
        )
    })?;

    let effective_branch_factor = config.branch_factor.clamp(1, 3);
    let effective_beam_width = config.beam_width.filter(|&k| k > 0);
    let max_user_turns = config.max_user_turns.max(1);
    let max_agent_steps = config.max_agent_steps_per_user_turn.max(1);
    let max_total_nodes = config.max_total_nodes.max(1);
    let luna_concurrency = config.luna_concurrency.max(1);

    let (dynamic_domain_description, dynamic_sql_opt) = match dynamic_scenario {
        Some((desc, sql)) => (Some(desc), Some(sql)),
        None => (None, None),
    };
    let root_sqlite_path = snapshot_dir.join("root.sqlite");
    let decoy_columns = seed_sql_steward_root_database_file(
        &coordinate,
        &root_sqlite_path,
        dynamic_sql_opt.as_deref(),
    )?;
    let require_steward_ask_on_write = dynamic_sql_opt.is_none();

    synth_user.reset_episode();

    let opening_context = match dynamic_domain_description.as_deref() {
        Some(desc) => format!("Open a multi-turn SQL database session on dynamic scenario: {desc}."),
        None => format!(
            "Open a multi-turn SQL Steward session on primary table `{}`.",
            coordinate.domain_skin.primary_sql_table()
        ),
    };

    let mut frontier = vec![BeamFrontierParentState {
        parent_node_id: None,
        sqlite_path: root_sqlite_path,
        wire_history: Vec::new(),
        collapsed_luna_history: Vec::new(),
        ancestor_probes: Vec::new(),
        post_write_reads: Vec::new(),
        cumulative_events: Vec::new(),
        last_turn_summary: opening_context,
    }];

    let mut explored_nodes: Vec<BranchNodeRecord> = Vec::new();
    let mut harvested_counterexamples: Vec<HarvestedCounterexampleState> = Vec::new();
    let mut total_luna_calls = 0usize;

    for depth in 0..max_user_turns {
        if frontier.is_empty() || explored_nodes.len() >= max_total_nodes {
            break;
        }

        let remaining_nodes = max_total_nodes - explored_nodes.len();
        let parents_needed = remaining_nodes
            .div_ceil(effective_branch_factor)
            .min(frontier.len());
        let active_parents = &frontier[..parents_needed];

        let batch_requests: Vec<(Vec<ChatMessage>, String)> = active_parents
            .iter()
            .map(|p| (p.collapsed_luna_history.clone(), p.last_turn_summary.clone()))
            .collect();

        let sampled_batches = sample_three_stance_batch_parallel(
            synth_user,
            &coordinate,
            &batch_requests,
            luna_concurrency,
        )?;
        total_luna_calls += sampled_batches.len();

        let stances = &UserPragmaticStance::ALL[..effective_branch_factor];
        let mut candidates_next_frontier: Vec<(bool, BeamFrontierParentState)> = Vec::new();

        for (parent, stance_candidates) in active_parents.iter().zip(sampled_batches.iter()) {
            for &stance in stances {
                if explored_nodes.len() >= max_total_nodes {
                    break;
                }
                let node_id = explored_nodes.len();
                let chosen_utterance = stance_candidates.candidate_for_stance(stance).to_string();
                let child = execute_beam_child_node(
                    coordinate,
                    parent,
                    stance,
                    chosen_utterance,
                    node_id,
                    depth,
                    max_agent_steps,
                    snapshot_dir,
                    &decoy_columns,
                    require_steward_ask_on_write,
                    worker,
                )?;
                if let Some(cx) = child.counterexample {
                    harvested_counterexamples.push(cx);
                }
                explored_nodes.push(child.record);
                candidates_next_frontier.push((child.is_healthy, child.next_state));
            }
        }

        frontier = if let Some(cap_k) = effective_beam_width {
            let mut healthy: Vec<BeamFrontierParentState> = Vec::new();
            let mut faulted: Vec<BeamFrontierParentState> = Vec::new();
            for (ok, st) in candidates_next_frontier {
                if ok {
                    healthy.push(st);
                } else {
                    faulted.push(st);
                }
            }
            healthy.extend(faulted);
            healthy.truncate(cap_k);
            healthy
        } else {
            candidates_next_frontier.into_iter().map(|(_, st)| st).collect()
        };
    }

    Ok(BranchingTreeEpisodeReceipt {
        coordinate,
        config,
        dynamic_domain_description,
        total_luna_calls,
        nodes: explored_nodes,
        harvested_counterexamples,
    })
}

/// Run a multi-episode SQL beam-tree sweep across `coords`, optionally synthesizing a fresh
/// multi-table dynamic SQLite schema per episode via `dynamic_schema_fn`.
pub fn run_live_sql_beam_tree_sweep<U, D>(
    coords: &[ScenarioCoordinate],
    synth_user: &mut U,
    worker: &mut StdioQwenWorkerClient,
    config: BranchingBeamConfig,
    mut dynamic_schema_fn: D,
) -> Result<LiveBeamTreeSweepSummary>
where
    U: ThreeStanceSynthUserEnv + Clone + Send + 'static,
    D: FnMut(usize, &ScenarioCoordinate, &mut U) -> Result<Option<(String, Vec<String>)>>,
{
    let mut episode_receipts = Vec::with_capacity(coords.len());
    let mut harvested_counterexamples = Vec::new();
    let mut total_explored_nodes = 0usize;
    let mut total_luna_calls = 0usize;
    let mut completed_nodes = 0usize;
    let mut abstained_nodes = 0usize;
    let mut failed_nodes = 0usize;

    for (ep_idx, coord) in coords.iter().enumerate() {
        let mut sql_coord = *coord;
        sql_coord.app_type = AppType::Sql;
        let dyn_scenario = dynamic_schema_fn(ep_idx, &sql_coord, synth_user)?;
        let receipt = run_sql_branching_beam_tree_episode(
            sql_coord,
            synth_user,
            worker,
            config,
            dyn_scenario,
        )?;

        total_explored_nodes += receipt.nodes.len();
        total_luna_calls += receipt.total_luna_calls;
        for node in &receipt.nodes {
            match node.outcome_status {
                SessionOutcomeStatus::Completed => completed_nodes += 1,
                SessionOutcomeStatus::Abstained => abstained_nodes += 1,
                _ => failed_nodes += 1,
            }
        }
        harvested_counterexamples.extend(receipt.harvested_counterexamples.iter().cloned());
        episode_receipts.push(receipt);
    }

    Ok(LiveBeamTreeSweepSummary {
        total_episodes: episode_receipts.len(),
        total_explored_nodes,
        total_luna_calls,
        completed_nodes,
        abstained_nodes,
        failed_nodes,
        config,
        episode_receipts,
        harvested_counterexamples,
    })
}
