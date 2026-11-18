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
    build_act_eval_suite, build_calibration_corpus_for_band, build_calibration_corpus_v2,
    build_eval_branching_tree, build_three_act_eval_portfolio, evaluate_node_submission, mix64,
    replay_lineage_on_live_driver, BranchTreeConfig, NodeSubmission, NurseryAct,
    ScenarioBranchTree, SchemaVisibility, WorldPartition, XHardFlavor,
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
                format!(
                    "--blind-schema first encountered named material in tree_id={} node_id={first}, bank seed {}.\nGenerate a new blind bank:\nportia-lab nursery --app sql {build} --seed {} --blind-schema --synth-user deterministic --bank-only --save-bank-json \"$(mktemp -d)/blind-bank.json\"\nReplay the selected path with a live rewrite:\nportia-lab nursery --load-bank-json '{filename}' --seed {} --only-episode {} --only-node {target} --blind-schema --synth-user luna --playtest-dir \"$(mktemp -d)\"",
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
    let visibility = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
    match act_filter {
        NurseryActFilter::Early => build_act_eval_suite(NurseryAct::EarlyGame, 80, seed, visibility),
        NurseryActFilter::Main => build_act_eval_suite(NurseryAct::MainGame, 80, seed, visibility),
        NurseryActFilter::XHardEnterprise => build_act_eval_suite(
            NurseryAct::XHard(XHardFlavor::CursedEnterprise),
            30,
            seed,
            visibility,
        ),
        NurseryActFilter::XHardDungeon => build_act_eval_suite(
            NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
            30,
            seed,
            visibility,
        ),
        NurseryActFilter::XHard => {
            let mut out = build_act_eval_suite(
                NurseryAct::XHard(XHardFlavor::CursedEnterprise),
                30,
                mix64(seed, 0xCE99_0003),
                visibility,
            );
            let base = out.len();
            let dungeon = build_act_eval_suite(
                NurseryAct::XHard(XHardFlavor::MechanicalDungeon),
                30,
                mix64(seed, 0xAD99_0004),
                visibility,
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
        NurseryActFilter::ThreeAct => build_three_act_eval_portfolio(seed, visibility),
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
        let rewritten_map = bank.canonical_intents_by_tree.get(&tree.tree_id);
        for node in &tree.nodes {
            let nid = node.node_id();
            let was_rewritten =
                bank.rewriter_model.is_some() || rewritten_map.is_some_and(|m| m.contains_key(&nid));
            validate_disclosure(&tree.world, node, &node.user_prompt)?;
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
                    steps: replay.observed_steps,
                    pre_sqlite_path: None,
                    post_sqlite_path: None,
                },
            );
            if !verdict.is_pass() {
                bail!(
                    "shadow-SQLite self-check failed on tree {} node {nid} ({}): {}",
                    tree.tree_id,
                    node.task_kind.slug(),
                    verdict.failure_reason().unwrap_or_default()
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
        for node in &tree.nodes {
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
        seed,
        rewriter_model: rewriter.map(|rw| rw.model_label().to_string()),
        trees,
        canonical_intents_by_tree,
    })
}

/// Build (and optionally `Luna`-rewrite) a `WorldPartition::CalibrationTrain` scenario bank
/// (`1..=MAX_ORACLE_TRAIN_EPISODES`, using `build_calibration_corpus_v2` when `scale_band.is_none()`).
pub fn build_calibration_scenario_bank(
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
    let base_trees = match scale_band {
        None => build_calibration_corpus_v2(episodes, seed, visibility),
        Some(band) => build_calibration_corpus_for_band(Some(band), episodes, seed, visibility),
    };
    rewrite_trees_into_bank(
        WorldPartition::CalibrationTrain,
        seed,
        base_trees,
        rewriter,
        luna_concurrency,
    )
}

/// Build (and optionally `Luna`-rewrite) a `WorldPartition::HeldOutEval` scenario bank for either
/// a 3-Act portfolio filter (`--act`) or a standard `O(b^d)` branching configuration.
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
) -> Result<NurseryScenarioBankJson> {
    let base_trees = if let Some(act) = act_filter {
        let all = build_act_trees_for_filter(act, seed, blind_schema);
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
                build_eval_branching_tree(BranchTreeConfig {
                    partition: WorldPartition::HeldOutEval,
                    scale_band,
                    episode_index: ep_idx,
                    seed,
                    branch_factor: branch_factor.clamp(1, 4),
                    max_depth: max_depth.clamp(1, 7),
                    max_total_nodes: max_total_nodes.max(1),
                    blind_schema,
                })
            })
            .collect()
    };
    rewrite_trees_into_bank(
        WorldPartition::HeldOutEval,
        seed,
        base_trees,
        rewriter,
        luna_concurrency,
    )
}

pub use super::regrade::regrade_report_with_bank;
