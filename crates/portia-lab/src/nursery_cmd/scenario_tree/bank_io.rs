//! Serializable scenario-bank JSON (`NurseryScenarioBankJson`), 3-Act evaluation portfolio
//! construction (`--act`), and `H = 0` live-SQLite verification (`replay_lineage_on_live_driver` +
//! `evaluate_node_submission`) for `--save-bank-json` / `--load-bank-json`.

use super::luna_rewriter::{
    rewrite_scenario_branch_tree, validate_disclosure, validate_rewritten_utterance, SharedRewriteTransport,
};
use crate::nursery_cmd::{NurseryActFilter, MAX_ORACLE_TRAIN_EPISODES};
use anyhow::{bail, ensure, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_nursery::procedural_sql::{
    build_act_eval_suite_excluding_domains_for_channel, build_act_eval_suite_for_channel,
    build_three_act_eval_portfolio_for_channel, calibration_corpus_for_channel,
    evaluate_node_submission, mix64, replay_lineage_on_live_driver, BranchTreeConfig,
    InteractionChannel, NodeSubmission, NurseryAct, ScenarioBranchTree, ScenarioLanguage,
    SchemaVisibility, WorldPartition, XHardFlavor,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Canonical schema tag written into [`NurseryScenarioBankJson::schema_version`].
pub const NURSERY_SCENARIO_BANK_SCHEMA_V3: &str = "portia-nursery-bank-v3";

/// Pre-synthesized (and optionally `Luna`-rewritten) SQLite-verified procedural scenario bank
/// saved via `--save-bank-json` and replayed via `--load-bank-json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NurseryScenarioBankJson {
    pub schema_version: String,
    pub partition: WorldPartition,
    #[serde(default)]
    pub channel: InteractionChannel,
    pub seed: u64,
    pub rewriter_model: Option<String>,
    pub trees: Vec<ScenarioBranchTree>,
    #[serde(default)]
    pub canonical_intents_by_tree: BTreeMap<String, BTreeMap<usize, String>>,
}

impl NurseryScenarioBankJson {
    /// Resolve recorded prose and canonical semantics for precisely the rooms about to run.
    pub(crate) fn prepare_tree(
        &self,
        mut tree: ScenarioBranchTree,
        selected: Option<&BTreeSet<usize>>,
        blind_schema: bool,
        rewriter: Option<&SharedRewriteTransport>,
        concurrency: usize,
        bank_path: Option<&Path>,
    ) -> Result<(ScenarioBranchTree, BTreeMap<usize, String>)> {
        let mut canonical = self
            .canonical_intents_by_tree
            .get(&tree.tree_id)
            .cloned()
            .unwrap_or_default();
        for node in tree
            .nodes
            .iter()
            .filter(|n| selected.is_none_or(|ids| ids.contains(&n.node_id())))
        {
            let nid = node.node_id();
            if let Some(parent) = node.parent_node_id() {
                ensure!(
                    tree.nodes
                        .get(parent)
                        .is_some_and(|p| p.session == node.session),
                    "inconsistent saved session in tree {} node {nid}",
                    tree.tree_id
                );
            }
            if !blind_schema || node.is_blind_schema() {
                validate_disclosure(&tree.world, node, &node.user_prompt).with_context(|| {
                    format!(
                        "invalid saved user prose in tree {} node {nid}",
                        tree.tree_id
                    )
                })?;
                if let Some(intent) = canonical.get(&nid) {
                    validate_disclosure(&tree.world, node, intent).with_context(|| {
                        format!(
                            "invalid saved canonical intent in tree {} node {nid}",
                            tree.tree_id
                        )
                    })?;
                }
            }
        }
        let named: BTreeSet<_> = tree
            .nodes
            .iter()
            .filter(|n| {
                blind_schema
                    && !n.is_blind_schema()
                    && selected.is_none_or(|ids| ids.contains(&n.node_id()))
            })
            .map(|n| n.node_id())
            .collect();
        if let Some(first) = named.first() {
            let rw = rewriter.with_context(|| {
                let target = selected.and_then(BTreeSet::last).unwrap_or(first);
                let filename = bank_path.unwrap_or_else(|| Path::new("bank.json"))
                    .to_string_lossy().replace('\'', "'\\''");
                let build = match self.partition {
                    WorldPartition::CalibrationTrain => format!("--build-calibration-bank --episodes {}", self.trees.len()),
                    WorldPartition::HeldOutEval => "--act three-act".to_owned(),
                };
                let chan_flag = if self.channel.is_subagent() {
                    " --channel subagent"
                } else {
                    ""
                };
                format!(
                    "--blind-schema first encountered named material in tree_id={} node_id={first}, bank seed {}.\nGenerate a new blind bank:\nportia-lab nursery --app sql {build}{chan_flag} --seed {} --blind-schema --synth-user deterministic --bank-only --save-bank-json \"$(mktemp -d)/blind-bank.json\"\nReplay the selected path with a live rewrite:\nportia-lab nursery --load-bank-json '{filename}'{chan_flag} --seed {} --only-episode {} --only-node {target} --blind-schema --synth-user luna --playtest-dir \"$(mktemp -d)\"",
                    tree.tree_id, self.seed, self.seed, self.seed, tree.episode_index,
                )
            })?;
            // Selection includes every ancestor of a scheduled room. Convert whole affected
            // sessions so that their siblings retain consistent discovery and reference traces.
            let roots = named
                .iter()
                .copied()
                .filter(|&nid| tree.nodes[nid].parent_node_id().is_none())
                .collect();
            let originally_named: Vec<_> = tree
                .nodes
                .iter()
                .filter(|n| !n.is_blind_schema())
                .map(|n| n.node_id())
                .collect();
            tree.regenerate_sessions_as_blind(&roots);
            for nid in originally_named {
                if tree.nodes[nid].is_blind_schema() {
                    canonical.remove(&nid);
                }
            }
            let needs_rewrite = if self.rewriter_model.is_some() {
                Some(&named)
            } else {
                selected
            };
            let (tree, rewritten) =
                rewrite_scenario_branch_tree(&tree, needs_rewrite, rw, concurrency)?;
            canonical.extend(rewritten);
            return Ok((tree, canonical));
        }
        if let Some(rw) = rewriter.filter(|_| self.rewriter_model.is_none()) {
            return rewrite_scenario_branch_tree(&tree, selected, rw, concurrency);
        }
        Ok((tree, canonical))
    }
}

/// Build the `WorldPartition::HeldOutEval` scenario-tree suite for a [`NurseryActFilter`]:
/// - `early`: `80` nodes across `16` `EarlyGame` worlds
/// - `main`: `80` nodes across `10` `MainGame` worlds
/// - `xhard`: `60` nodes (`30 CursedEnterprise + 30 MechanicalDungeon`) across `10` `XHard` worlds
/// - `xhard-enterprise`: `30` nodes across `5` `XHard(CursedEnterprise)` worlds
/// - `xhard-dungeon`: `30` nodes across `5` `XHard(MechanicalDungeon)` worlds
/// - `three-act` / `all-acts`: `220` nodes across `36` unseen worlds (`build_three_act_eval_portfolio`)
#[must_use]
pub fn build_act_trees_for_filter(
    act_filter: NurseryActFilter,
    seed: u64,
    blind_schema: bool,
) -> Vec<ScenarioBranchTree> {
    build_act_trees_for_filter_and_channel(
        InteractionChannel::HumanColleague,
        act_filter,
        seed,
        blind_schema,
    )
}

#[must_use]
pub fn build_act_trees_for_filter_and_channel(
    channel: InteractionChannel,
    act_filter: NurseryActFilter,
    seed: u64,
    blind_schema: bool,
) -> Vec<ScenarioBranchTree> {
    let visibility = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
    match act_filter {
        NurseryActFilter::Early => {
            build_act_eval_suite_for_channel(channel, NurseryAct::EarlyGame, 80, seed, visibility)
        }
        NurseryActFilter::Main => {
            build_act_eval_suite_for_channel(channel, NurseryAct::MainGame, 80, seed, visibility)
        }
        NurseryActFilter::XHardEnterprise => build_act_eval_suite_for_channel(
            channel,
            NurseryAct::XHard(XHardFlavor::CursedEnterprise),
            30,
            seed,
            visibility,
        ),
        NurseryActFilter::XHardDungeon => build_act_eval_suite_for_channel(
            channel,
            NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
            30,
            seed,
            visibility,
        ),
        NurseryActFilter::XHard => {
            let empty_exclusions = BTreeSet::new();
            let mut out = build_act_eval_suite_excluding_domains_for_channel(
                channel,
                NurseryAct::XHard(XHardFlavor::CursedEnterprise),
                30,
                seed,
                mix64(seed, 0xCE99_0003),
                visibility,
                &empty_exclusions,
            );
            let base = out.len();
            let dungeon = build_act_eval_suite_excluding_domains_for_channel(
                channel,
                NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
                30,
                seed,
                mix64(seed, 0xAD99_0004),
                visibility,
                &empty_exclusions,
            );
            for (offset, mut tree) in dungeon.into_iter().enumerate() {
                let ep_idx = base + offset;
                tree.episode_index = ep_idx;
                tree.tree_id = format!(
                    "eval_{}_{ep_idx:03}_{}",
                    tree.act.slug(),
                    tree.world.domain_slug
                );
                out.push(tree);
            }
            out
        }
        NurseryActFilter::ThreeAct => {
            build_three_act_eval_portfolio_for_channel(channel, seed, visibility)
        }
    }
}

/// Verify every node in `bank` at `H = 0` via `replay_lineage_on_live_driver` and shadow-SQLite
/// `evaluate_node_submission` (plus `validate_rewritten_utterance` on rewritten prompts).
pub fn verify_scenario_bank_sqlite_h0(bank: &NurseryScenarioBankJson) -> Result<()> {
    ensure!(
        bank.schema_version == NURSERY_SCENARIO_BANK_SCHEMA_V3,
        "unsupported NurseryScenarioBankJson schema_version {:?} (expected {:?})",
        bank.schema_version,
        NURSERY_SCENARIO_BANK_SCHEMA_V3
    );
    ensure!(
        !bank.trees.is_empty(),
        "NurseryScenarioBankJson must contain at least one ScenarioBranchTree"
    );
    if bank.partition == WorldPartition::CalibrationTrain
        && bank.trees.len() > MAX_ORACLE_TRAIN_EPISODES
    {
        bail!(
            "CalibrationTrain bank has {} trees (max allowed is {})",
            bank.trees.len(),
            MAX_ORACLE_TRAIN_EPISODES
        );
    }

    for tree in &bank.trees {
        ensure!(
            tree.world.spec.partition == bank.partition,
            "tree {} partition {:?} does not match bank partition {:?}",
            tree.tree_id,
            tree.world.spec.partition,
            bank.partition
        );
        ensure!(
            tree.channel == bank.channel,
            "tree {} channel {:?} does not match bank channel {:?}",
            tree.tree_id,
            tree.channel,
            bank.channel
        );
        let rewritten_map = bank.canonical_intents_by_tree.get(&tree.tree_id);
        for node in &tree.nodes {
            let nid = node.node_id();
            ensure!(
                node.session.channel == bank.channel,
                "tree {} node {nid} session channel {:?} does not match bank channel {:?}",
                tree.tree_id,
                node.session.channel,
                bank.channel
            );
            if bank.channel.is_subagent() {
                ensure!(
                    !node.task_kind.is_chitchat(),
                    "SubagentIpc bank tree {} node {nid} must not contain Chitchat",
                    tree.tree_id
                );
                ensure!(
                    node.language() == ScenarioLanguage::English,
                    "SubagentIpc bank tree {} node {nid} must use English, got {:?}",
                    tree.tree_id,
                    node.language()
                );
                ensure!(
                    node.session.actor.actor_traits.is_empty(),
                    "SubagentIpc bank tree {} node {nid} must have empty actor_traits",
                    tree.tree_id
                );
                ensure!(
                    node.turn_hazards.is_empty(),
                    "SubagentIpc bank tree {} node {nid} must have empty turn_hazards",
                    tree.tree_id
                );
                ensure!(
                    node.subagent_brief_style.is_some(),
                    "SubagentIpc bank tree {} node {nid} missing subagent_brief_style",
                    tree.tree_id
                );
            }
            let was_rewritten =
                bank.rewriter_model.is_some() || rewritten_map.is_some_and(|m| m.contains_key(&nid));
            validate_disclosure(&tree.world, node, &node.user_prompt)?;
            portia_nursery::procedural_sql::SqlPromptLexemeScanner::verify_prompt_contract(
                &node.prompt_contract,
                &node.user_prompt,
            )
            .map_err(|msg| {
                anyhow::anyhow!(
                    "prompt_contract failed H=0 verification on tree {} node {nid}: {msg}",
                    tree.tree_id
                )
            })?;
            if let Some(canonical) = rewritten_map.and_then(|map| map.get(&nid)) {
                validate_disclosure(&tree.world, node, canonical)?;
            }
            if was_rewritten {
                validate_rewritten_utterance(&tree.world, node, &node.user_prompt).with_context(
                    || {
                        format!(
                            "rewritten prompt failed H=0 validation on tree {} node {nid}",
                            tree.tree_id
                        )
                    },
                )?;
            }
            let replay = replay_lineage_on_live_driver(tree, nid).with_context(|| {
                format!(
                    "live SQLite lineage replay failed on tree {} node {nid} ({})",
                    tree.tree_id,
                    node.task_kind.slug()
                )
            })?;
            let verdict = evaluate_node_submission(
                &tree.world,
                node,
                NodeSubmission::TurnTrace {
                    inherited_history: &replay.inherited_history,
                    steps: replay.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            if !verdict.is_perfect() {
                let detail = verdict.failure_reason().unwrap_or_else(|| {
                    format!(
                        "expected Perfect canonical reference verdict, got {:?} ({})",
                        verdict,
                        verdict.clearance_notes().join("; ")
                    )
                });
                bail!(
                    "shadow-SQLite self-check failed on tree {} node {nid} ({}): {detail}",
                    tree.tree_id,
                    node.task_kind.slug(),
                );
            }
        }
    }
    Ok(())
}

/// Run `H = 0` live-SQLite verification on `bank` and write pretty JSON to `path`.
pub fn save_verified_scenario_bank_json(
    bank: &NurseryScenarioBankJson,
    path: &Path,
) -> Result<()> {
    verify_scenario_bank_sqlite_h0(bank)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating parent directory for {path:?}"))?;
    }
    let json_txt =
        serde_json::to_string_pretty(bank).context("failed serializing NurseryScenarioBankJson")?;
    std::fs::write(path, json_txt)
        .with_context(|| format!("failed writing NurseryScenarioBankJson to {path:?}"))?;
    Ok(())
}

/// Load a [`NurseryScenarioBankJson`] from `path` and verify its schema version and partition tags.
pub fn load_scenario_bank_json(path: &Path) -> Result<NurseryScenarioBankJson> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed reading scenario bank JSON at {path:?}"))?;
    #[derive(Deserialize)]
    struct BankHeader<'a> {
        schema_version: &'a str,
    }
    let header: BankHeader<'_> = serde_json::from_str(&raw)
        .with_context(|| format!("invalid scenario bank header in {path:?}"))?;
    ensure!(
        header.schema_version == NURSERY_SCENARIO_BANK_SCHEMA_V3,
        "unsupported scenario bank version {:?} in {path:?}; regenerate the bank using {}",
        header.schema_version, NURSERY_SCENARIO_BANK_SCHEMA_V3,
    );
    let bank: NurseryScenarioBankJson = serde_json::from_str(&raw)
        .with_context(|| format!("invalid NurseryScenarioBankJson at {path:?}"))?;
    ensure!(
        !bank.trees.is_empty(),
        "loaded NurseryScenarioBankJson at {path:?} contains zero trees"
    );
    for tree in &bank.trees {
        ensure!(
            tree.world.spec.partition == bank.partition,
            "tree {} in {path:?} has partition {:?}, expected {:?}",
            tree.tree_id,
            tree.world.spec.partition,
            bank.partition
        );
        ensure!(
            tree.channel == bank.channel,
            "tree {} in {path:?} has channel {:?}, expected {:?}",
            tree.tree_id,
            tree.channel,
            bank.channel
        );
        for node in &tree.nodes {
            ensure!(
                node.session.channel == bank.channel,
                "tree {} node {} in {path:?} has session channel {:?}, expected {:?}",
                tree.tree_id,
                node.node_id(),
                node.session.channel,
                bank.channel
            );
            use portia_nursery::procedural_sql::{BranchTaskKind, WarmFollowupKind};
            if node.task_kind == BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate) {
                ensure!(node.transition.entering.focused_primary().is_some(),
                    "tree {} anaphoric node {} in {path:?} requires a live primary referent",
                    tree.tree_id, node.node_id());
            }
        }
    }
    Ok(bank)
}

fn rewrite_trees_into_bank(
    partition: WorldPartition,
    channel: InteractionChannel,
    seed: u64,
    base_trees: Vec<ScenarioBranchTree>,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    let mut trees = Vec::with_capacity(base_trees.len());
    let mut canonical_intents_by_tree = BTreeMap::new();
    if let Some(rw) = rewriter {
        use futures::stream::{self, StreamExt, TryStreamExt};
        let tree_par = luna_concurrency.clamp(1, 6);
        let node_par = (luna_concurrency / tree_par).clamp(2, 6);
        let pairs: Vec<(ScenarioBranchTree, BTreeMap<usize, String>)> =
            crate::worker_pool::run_on_lab_runtime(async move {
                stream::iter(base_trees.into_iter().map(|bt| {
                    let rw_cl = rw.clone();
                    async move {
                        tokio::task::spawn_blocking(move || {
                            rewrite_scenario_branch_tree(&bt, None, &rw_cl, node_par)
                        })
                        .await
                        .context("rewrite_trees_into_bank task panicked")?
                    }
                }))
                .buffered(tree_par)
                .try_collect()
                .await
            })?;
        for (rewritten, canonical_map) in pairs {
            if !canonical_map.is_empty() {
                canonical_intents_by_tree.insert(rewritten.tree_id.clone(), canonical_map);
            }
            trees.push(rewritten);
        }
    } else {
        trees = base_trees;
    }
    Ok(NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V3.to_string(),
        partition,
        channel,
        seed,
        rewriter_model: rewriter.map(|rw| rw.model_label().to_string()),
        trees,
        canonical_intents_by_tree,
    })
}

/// Build (and optionally `Luna`-rewrite) a `WorldPartition::CalibrationTrain` scenario bank
/// (`1..=MAX_ORACLE_TRAIN_EPISODES`, using `calibration_corpus` when `scale_band.is_none()`).
pub fn build_calibration_scenario_bank(
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    blind_schema: bool,
) -> Result<NurseryScenarioBankJson> {
    build_calibration_scenario_bank_for_channel(
        InteractionChannel::HumanColleague,
        scale_band,
        episodes,
        seed,
        rewriter,
        luna_concurrency,
        blind_schema,
    )
}

pub fn build_calibration_scenario_bank_for_channel(
    channel: InteractionChannel,
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    blind_schema: bool,
) -> Result<NurseryScenarioBankJson> {
    if episodes == 0 || episodes > MAX_ORACLE_TRAIN_EPISODES {
        bail!(
            "calibration bank requires --episodes in 1..={} (got {})",
            MAX_ORACLE_TRAIN_EPISODES,
            episodes
        );
    }
    let visibility = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
    let base_trees =
        calibration_corpus_for_channel(channel, scale_band, episodes, seed, visibility);
    rewrite_trees_into_bank(
        WorldPartition::CalibrationTrain,
        channel,
        seed,
        base_trees,
        rewriter,
        luna_concurrency,
    )
}

/// Build (and optionally `Luna`-rewrite) a `WorldPartition::HeldOutEval` scenario bank for either
/// a 3-Act portfolio filter (`--act`) or a standard `O(b^d)` branching configuration.
/// Paired canary slice specification for rolling fresh + canary evaluation banks (`E1`):
/// draws `canary_trees` topology-stratified trees from `canary_bank` (rotated by `canary_offset`),
/// excludes their `domain_slug`s from the fresh `seed` draw so `100%` of trees in the bank have
/// pairwise-distinct `HeldOutEval` domains, rewrites only the fresh trees via `Luna`, and
/// preserves byte-exact `user_prompt` + `canonical_intents_by_tree` on the canary trees.
#[derive(Debug, Clone, Copy)]
pub struct CanaryBankSliceSpec<'a> {
    pub canary_bank: &'a NurseryScenarioBankJson,
    pub canary_trees: usize,
    pub canary_offset: usize,
}

fn pick_strided_unique<'a>(
    pool: &[&'a ScenarioBranchTree],
    count: usize,
    offset: usize,
) -> Vec<&'a ScenarioBranchTree> {
    if pool.is_empty() || count == 0 {
        return Vec::new();
    }
    let cap = count.min(pool.len());
    let stride = (pool.len() / cap).max(1);
    let mut picked_indices = BTreeSet::new();
    let mut out = Vec::with_capacity(cap);
    for step in 0..(pool.len() * 2) {
        if out.len() >= cap {
            break;
        }
        let idx = (offset + step * stride) % pool.len();
        if picked_indices.insert(idx) {
            out.push(pool[idx]);
        }
    }
    for (idx, item) in pool.iter().copied().enumerate() {
        if out.len() >= cap {
            break;
        }
        if picked_indices.insert(idx) {
            out.push(item);
        }
    }
    out
}

/// Select `k` topology-stratified canary trees (balanced between single-table and multi-table
/// schemas when both exist, partitioned cleanly across `offset = 0..`).
#[must_use]
pub fn select_stratified_canary_trees(
    matching: &[ScenarioBranchTree],
    k: usize,
    offset: usize,
) -> Vec<ScenarioBranchTree> {
    if matching.is_empty() || k == 0 {
        return Vec::new();
    }
    let cap = k.min(matching.len());
    let single_tbl: Vec<&ScenarioBranchTree> = matching
        .iter()
        .filter(|t| t.world.spec.table_count <= 1)
        .collect();
    let multi_tbl: Vec<&ScenarioBranchTree> = matching
        .iter()
        .filter(|t| t.world.spec.table_count > 1)
        .collect();
    if !single_tbl.is_empty() && !multi_tbl.is_empty() && cap >= 2 {
        let want_single = (cap / 2).min(single_tbl.len());
        let want_multi = (cap - want_single).min(multi_tbl.len());
        let mut chosen = pick_strided_unique(&single_tbl, want_single, offset);
        chosen.extend(pick_strided_unique(&multi_tbl, want_multi, offset));
        let chosen_ids: BTreeSet<&str> = chosen.iter().map(|t| t.tree_id.as_str()).collect();
        if chosen.len() < cap {
            let rest: Vec<&ScenarioBranchTree> = matching
                .iter()
                .filter(|t| !chosen_ids.contains(t.tree_id.as_str()))
                .collect();
            chosen.extend(pick_strided_unique(&rest, cap - chosen.len(), offset));
        }
        chosen.sort_by_key(|t| t.episode_index);
        return chosen.into_iter().cloned().collect();
    }
    let all_refs: Vec<&ScenarioBranchTree> = matching.iter().collect();
    let mut chosen = pick_strided_unique(&all_refs, cap, offset);
    chosen.sort_by_key(|t| t.episode_index);
    chosen.into_iter().cloned().collect()
}

fn act_matches_filter(act: NurseryAct, filter: NurseryActFilter) -> bool {
    match filter {
        NurseryActFilter::Early => act == NurseryAct::EarlyGame,
        NurseryActFilter::Main => act == NurseryAct::MainGame,
        NurseryActFilter::XHardEnterprise => {
            act == NurseryAct::XHard(XHardFlavor::CursedEnterprise)
        }
        NurseryActFilter::XHardDungeon => {
            act == NurseryAct::XHard(XHardFlavor::MechanicalDungeon)
        }
        NurseryActFilter::XHard => matches!(act, NurseryAct::XHard(_)),
        NurseryActFilter::ThreeAct => true,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_eval_scenario_bank(
    act_filter: Option<NurseryActFilter>,
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    only_episode: Option<usize>,
    seed: u64,
    branch_factor: usize,
    max_depth: usize,
    max_total_nodes: usize,
    blind_schema: bool,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    canary: Option<CanaryBankSliceSpec<'_>>,
) -> Result<NurseryScenarioBankJson> {
    build_eval_scenario_bank_for_channel(
        InteractionChannel::HumanColleague,
        act_filter,
        scale_band,
        episodes,
        only_episode,
        seed,
        branch_factor,
        max_depth,
        max_total_nodes,
        blind_schema,
        rewriter,
        luna_concurrency,
        canary,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_eval_scenario_bank_for_channel(
    channel: InteractionChannel,
    act_filter: Option<NurseryActFilter>,
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    only_episode: Option<usize>,
    seed: u64,
    branch_factor: usize,
    max_depth: usize,
    max_total_nodes: usize,
    blind_schema: bool,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    canary: Option<CanaryBankSliceSpec<'_>>,
) -> Result<NurseryScenarioBankJson> {
    if let Some(canary_spec) = canary.filter(|c| c.canary_trees > 0 && only_episode.is_none()) {
        ensure!(
            canary_spec.canary_bank.partition == WorldPartition::HeldOutEval,
            "--canary-bank-json must have partition HeldOutEval (got {:?})",
            canary_spec.canary_bank.partition
        );
        ensure!(
            canary_spec.canary_bank.channel == channel,
            "--canary-bank-json has channel `{}`, which does not match `--channel {}`",
            canary_spec.canary_bank.channel.cli_slug(),
            channel.cli_slug()
        );
        let matching_canary: Vec<ScenarioBranchTree> = canary_spec
            .canary_bank
            .trees
            .iter()
            .filter(|t| act_filter.is_none_or(|f| act_matches_filter(t.act, f)))
            .cloned()
            .collect();
        ensure!(
            !matching_canary.is_empty(),
            "--canary-bank-json contains zero trees matching --act {:?}",
            act_filter
        );
        let selected_canary = select_stratified_canary_trees(
            &matching_canary,
            canary_spec.canary_trees,
            canary_spec.canary_offset,
        );
        let canary_nodes: usize = selected_canary.iter().map(|t| t.nodes.len()).sum();
        let exclude_domains: BTreeSet<String> = selected_canary
            .iter()
            .map(|t| t.world.domain_slug.clone())
            .collect();
        let visibility = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);

        let fresh_base_trees = match act_filter {
            Some(NurseryActFilter::Early) => build_act_eval_suite_excluding_domains_for_channel(
                channel,
                NurseryAct::EarlyGame,
                80usize.saturating_sub(canary_nodes).max(5),
                seed,
                seed,
                visibility,
                &exclude_domains,
            ),
            Some(NurseryActFilter::Main) => build_act_eval_suite_excluding_domains_for_channel(
                channel,
                NurseryAct::MainGame,
                80usize.saturating_sub(canary_nodes).max(8),
                seed,
                seed,
                visibility,
                &exclude_domains,
            ),
            Some(NurseryActFilter::XHardEnterprise) => {
                build_act_eval_suite_excluding_domains_for_channel(
                    channel,
                    NurseryAct::XHard(XHardFlavor::CursedEnterprise),
                    30usize.saturating_sub(canary_nodes).max(6),
                    seed,
                    seed,
                    visibility,
                    &exclude_domains,
                )
            }
            Some(NurseryActFilter::XHardDungeon) => {
                build_act_eval_suite_excluding_domains_for_channel(
                    channel,
                    NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
                    30usize.saturating_sub(canary_nodes).max(6),
                    seed,
                    seed,
                    visibility,
                    &exclude_domains,
                )
            }
            Some(other_act) => bail!(
                "--canary-bank-json requires a single-act filter (`early`, `main`, `xhard-enterprise`, or `xhard-dungeon`), got {other_act:?}"
            ),
            None => {
                let fresh_eps = episodes.saturating_sub(selected_canary.len()).max(1);
                let mut out = Vec::with_capacity(fresh_eps);
                let mut ep_cursor = 0usize;
                while out.len() < fresh_eps {
                    let cand = BranchTreeConfig {
                        partition: WorldPartition::HeldOutEval,
                        channel,
                        scale_band,
                        episode_index: ep_cursor,
                        seed,
                        branch_factor: branch_factor.clamp(1, 4),
                        max_depth: max_depth.clamp(1, 7),
                        max_total_nodes: max_total_nodes.max(1),
                        blind_schema,
                    }
                    .materialize();
                    ep_cursor += 1;
                    if !exclude_domains.contains(&cand.world.domain_slug) || ep_cursor > 64 {
                        let mut reindexed = cand;
                        reindexed.episode_index = out.len();
                        out.push(reindexed);
                    }
                }
                out
            }
        };

        let mut combined = rewrite_trees_into_bank(
            WorldPartition::HeldOutEval,
            channel,
            seed,
            fresh_base_trees,
            rewriter,
            luna_concurrency,
        )?;
        if combined.rewriter_model.is_none() {
            combined.rewriter_model = canary_spec.canary_bank.rewriter_model.clone();
        }
        for mut c_tree in selected_canary {
            let old_tree_id = c_tree.tree_id.clone();
            let new_ep = combined.trees.len();
            c_tree.episode_index = new_ep;
            let new_tree_id = format!(
                "eval_{}_canary_{new_ep:03}_{}",
                c_tree.act.slug(),
                c_tree.world.domain_slug
            );
            if let Some(canon_map) = canary_spec
                .canary_bank
                .canonical_intents_by_tree
                .get(&old_tree_id)
                .cloned()
            {
                combined
                    .canonical_intents_by_tree
                    .insert(new_tree_id.clone(), canon_map);
            } else if blind_schema && rewriter.is_some() {
                let (rewritten_c, canon_map) =
                    rewrite_scenario_branch_tree(&c_tree, None, rewriter.unwrap(), 2)?;
                c_tree = rewritten_c;
                if !canon_map.is_empty() {
                    combined
                        .canonical_intents_by_tree
                        .insert(new_tree_id.clone(), canon_map);
                }
            }
            c_tree.tree_id = new_tree_id;
            combined.trees.push(c_tree);
        }
        return Ok(combined);
    }

    let base_trees = if let Some(act) = act_filter {
        let all = build_act_trees_for_filter_and_channel(channel, act, seed, blind_schema);
        if let Some(ep_idx) = only_episode {
            let filtered: Vec<ScenarioBranchTree> = all
                .into_iter()
                .filter(|t| t.episode_index == ep_idx)
                .collect();
            ensure!(
                !filtered.is_empty(),
                "--only-episode {ep_idx} does not exist in --act {act} suite"
            );
            filtered
        } else {
            all
        }
    } else {
        let indices: Vec<usize> = match only_episode {
            Some(ep_idx) => vec![ep_idx],
            None => (0..episodes.max(1)).collect(),
        };
        indices
            .into_iter()
            .map(|ep_idx| {
                BranchTreeConfig {
                    partition: WorldPartition::HeldOutEval,
                    channel,
                    scale_band,
                    episode_index: ep_idx,
                    seed,
                    branch_factor: branch_factor.clamp(1, 4),
                    max_depth: max_depth.clamp(1, 7),
                    max_total_nodes: max_total_nodes.max(1),
                    blind_schema,
                }
                .materialize()
            })
            .collect()
    };
    rewrite_trees_into_bank(
        WorldPartition::HeldOutEval,
        channel,
        seed,
        base_trees,
        rewriter,
        luna_concurrency,
    )
}

pub use super::regrade::regrade_report_with_bank;
