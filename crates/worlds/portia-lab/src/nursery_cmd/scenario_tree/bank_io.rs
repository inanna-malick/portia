//! Serializable scenario-bank JSON (`NurseryScenarioBankJson`), 3-Act evaluation portfolio
//! construction (`--act`), and `H = 0` live-SQLite verification (`replay_lineage_on_live_driver` +
//! `evaluate_node_submission`) for `--save-bank-json` / `--load-bank-json`.

pub(crate) mod grammar;
mod identity;
mod register;
pub(crate) mod surfaces;
pub(super) use surfaces::author_personas as apply_bank_personas;
pub(super) use surfaces::public_prefixes;
pub use surfaces::{LunaSeal, StoredPromptSurface};
pub use identity::{BankTreeInventory, ScenarioBankIdentity};

use super::luna_rewriter::{
    rewrite_scenario_branch_tree, rewrite_scenario_trees, validate_rewritten_utterance, SharedRewriteTransport,
};
use crate::nursery_cmd::{NurseryActFilter, MAX_ORACLE_TRAIN_EPISODES};
use anyhow::{bail, ensure, Context, Result};
use portia_core::domain::BiasedScaleBand;
use portia_nursery::procedural_sql::{
    build_three_act_eval_portfolio_for_channel, calibration_corpus_for_channel,
    evaluate_node_submission_with_ancestry, replay_lineage_checking_target_steps, BranchTreeConfig,
    EntityNameStyle, InteractionChannel, NodeSubmission, TraceSteps, ScenarioBranchNode, ScenarioBranchTree, ScenarioLanguage,
    SchemaVisibility, WorldPartition,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use tokenizers::utils::parallelism::MaybeParallelSlice;

/// Current published bank format, including the bound partition and coordinate inventory.
pub const NURSERY_SCENARIO_BANK_SCHEMA_V4: &str = "portia-nursery-bank-v4";

pub(crate) use schema_request::BankSchemaRequest;
pub(crate) mod schema_request {
    /// Bank-bound consumers replay the stored actor and reference trajectory. An interactive
    /// playtest can derive a new session because it persists the complete tree it will replay.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum BankSchemaRequest {
        Recorded,
        RequireBlind,
        DeriveBlindPlaytest,
    }

    impl BankSchemaRequest {
        pub(crate) fn for_bound_tree(blind_schema: bool) -> Self {
            if blind_schema { Self::RequireBlind } else { Self::Recorded }
        }
    }
}

/// Public utterance selection applied to operational scenario nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioPromptSurface {
    language: SurfaceLanguage,
    pub flavor: portia_nursery::procedural_sql::prompts::OperationalPromptFlavor,
}

/// Fixed selections retain the spelling used by sealed v4 single-language banks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum SurfaceLanguage {
    #[serde(rename = "multilingual")]
    Multilingual,
    #[serde(untagged)]
    Fixed(ScenarioLanguage),
}

impl Default for SurfaceLanguage {
    fn default() -> Self { Self::Fixed(ScenarioLanguage::English) }
}

impl ScenarioPromptSurface {
    pub(crate) fn parse(language: &str, flavor: portia_nursery::procedural_sql::prompts::OperationalPromptFlavor) -> Result<Self> {
        let language = if language == "multilingual" {
            SurfaceLanguage::Multilingual
        } else {
            SurfaceLanguage::Fixed(ScenarioLanguage::parse_flexible(language)
                .with_context(|| format!("unknown SQL surface language {language:?}"))?)
        };
        Ok(Self { language, flavor })
    }

    pub(super) fn tree_language(self, tree: &ScenarioBranchTree) -> Result<ScenarioLanguage> {
        use portia_nursery::procedural_sql::{ArcTemplate, OperationalWorldPurpose};
        if let SurfaceLanguage::Fixed(language) = self.language { return Ok(language); }
        let world = tree.world.operational();
        ensure!(world.purpose == OperationalWorldPurpose::Standard, "multilingual requires the standard portfolio");
        let families = ArcTemplate::REPORTED;
        let family = families.iter().position(|arc| *arc == world.story_arc()).context("unknown standard family")?;
        let replicate = tree.source_episode_index() / families.len();
        let languages = &ScenarioLanguage::ALL[1..];
        // The six overlapping rotations give 1–2 worlds per family and 10–11 overall per language.
        Ok(languages[(replicate + family * 5) % languages.len()])
    }
}

/// Pre-synthesized (and optionally `Luna`-rewritten) SQLite-verified procedural scenario bank
/// saved via `--save-bank-json` and replayed via `--load-bank-json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(remote = "Self")]
pub struct NurseryScenarioBankJson {
    pub schema_version: String,
    pub partition: WorldPartition,
    #[serde(default)]
    pub channel: InteractionChannel,
    pub seed: u64,
    pub rewriter_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub luna_seal: Option<LunaSeal>,
    #[serde(skip)]
    pub selected_prompt_surface: Option<StoredPromptSurface>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surface: Option<ScenarioPromptSurface>,
    pub trees: Vec<ScenarioBranchTree>,
    #[serde(default)]
    pub canonical_intents_by_tree: BTreeMap<String, BTreeMap<usize, String>>,
}

/// A permission exercise declares the access of the SQLite session opened for this node.
fn validate_session_lineage(tree: &ScenarioBranchTree, node: &ScenarioBranchNode) -> Result<()> {
    use portia_nursery::procedural_sql::{
        AbstainTrapKind, CalibrationExercise, NodeOracleSpec, OperationalWorldPurpose,
    };
    use portia_sql_types::SessionAccessMode;
    let access = match node.scenario.calibration_exercise {
        Some(CalibrationExercise::ReadOnly) => Some(SessionAccessMode::ReadOnly),
        Some(CalibrationExercise::AccessRename { access }) => {
            ensure!(node.parent_node_id().is_some() && node.scenario.observation_fork.is_some_and(|fork|
                fork.family == portia_nursery::procedural_sql::ObservationForkFamily::SessionAccess),
                "permission fork requires a nominated child task");
            Some(access)
        }
        _ => None,
    };
    if let Some(access) = access {
        let role_matches = match access {
            SessionAccessMode::ReadOnly => matches!(node.oracle, NodeOracleSpec::DiagnosticAbstain { trap: AbstainTrapKind::ReadOnlySessionMutation, .. }),
            SessionAccessMode::ReadWrite => matches!(node.oracle, NodeOracleSpec::CommitWrite { .. }),
        };
        ensure!(tree.world.partition() == WorldPartition::CalibrationTrain
            && tree.world.operational().purpose == OperationalWorldPurpose::Calibration
            && node.session.access_mode == access && role_matches,
            "invalid access calibration exercise in tree {} node {}", tree.tree_id, node.node_id());
    }
    if let Some(parent_id) = node.parent_node_id() {
        let parent = tree.nodes.get(parent_id).context("missing session parent")?;
        let mut expected = parent.session.clone();
        if let Some(access) = access {
            expected.access_mode = access;
        }
        ensure!(node.session == expected, "inconsistent saved session in tree {} node {}", tree.tree_id, node.node_id());
    }
    Ok(())
}

impl NurseryScenarioBankJson {
    pub fn select_prompt_surface(&mut self, surface: Option<StoredPromptSurface>) -> Result<()> {
        if surface == Some(StoredPromptSurface::Luna) {
            ensure!(self.luna_seal.is_some(), "bank has no verified Luna prompt surface");
        }
        if surface == Some(StoredPromptSurface::Canonical) && self.rewriter_model.is_some() {
            ensure!(self.trees.iter().all(|t| self.canonical_intents_by_tree.get(&t.tree_id)
                .is_some_and(|m| m.len() == t.nodes.len())), "bank has no complete stored canonical prompt surface");
        }
        self.selected_prompt_surface = surface.or(self.luna_seal.as_ref().map(|_| StoredPromptSurface::Luna));
        Ok(())
    }

    /// Resolve recorded prose and canonical semantics for precisely the rooms about to run.
    pub(crate) fn prepare_tree(
        &self,
        mut tree: ScenarioBranchTree,
        selected: Option<&BTreeSet<usize>>,
        schema: BankSchemaRequest,
        rewriter: Option<&SharedRewriteTransport>,
        concurrency: usize,
        bank_path: Option<&Path>,
    ) -> Result<(ScenarioBranchTree, BTreeMap<usize, String>)> {
        ensure!(rewriter.is_none() || tree.world.operational().transfer_dataset().is_none(),
            "external transfer requests are frozen and cannot be rewritten");
        ensure!(self.luna_seal.is_none() && self.selected_prompt_surface.is_none() || rewriter.is_none(), "sealed surfaces require offline replay");
        let mut canonical = self
            .canonical_intents_by_tree
            .get(&tree.tree_id)
            .cloned()
            .unwrap_or_default();
        if self.selected_prompt_surface == Some(StoredPromptSurface::Canonical) {
            for node in &mut tree.nodes {
                if let Some(prompt) = canonical.get(&node.node_id()) { node.user_prompt.clone_from(prompt); }
            }
        }
        for node in tree
            .nodes
            .iter()
            .filter(|n| selected.is_none_or(|ids| ids.contains(&n.node_id())))
        {
            let nid = node.node_id();
            validate_session_lineage(&tree, node)?;
            if schema == BankSchemaRequest::Recorded || node.is_blind_schema() {
                node.validate_disclosure(&tree.world, &node.user_prompt).with_context(|| {
                    format!(
                        "invalid saved user prose in tree {} node {nid}",
                        tree.tree_id
                    )
                })?;
                if let Some(intent) = canonical.get(&nid) {
                    node.validate_disclosure(&tree.world, intent).with_context(|| {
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
                schema != BankSchemaRequest::Recorded
                    && !n.is_blind_schema()
                    && selected.is_none_or(|ids| ids.contains(&n.node_id()))
            })
            .map(|n| n.node_id())
            .collect();
        if let Some(first) = named.first() {
            let rw = rewriter.filter(|_| schema == BankSchemaRequest::DeriveBlindPlaytest).with_context(|| {
                let target = selected.and_then(BTreeSet::last).unwrap_or(first);
                let filename = bank_path.unwrap_or_else(|| Path::new("bank.json"))
                    .to_string_lossy().replace('\'', "'\\''");
                let build = match self.partition {
                    WorldPartition::CalibrationTrain => {
                        let seeds: BTreeSet<_> = self.trees.iter().map(|t| t.world.seed()).collect();
                        format!("--build-calibration-bank --episodes {}", seeds.len())
                    }
                    WorldPartition::HeldOutEval => "--act three-act".to_owned(),
                };
                let chan_flag = if self.channel.is_subagent() {
                    " --channel subagent"
                } else {
                    ""
                };
                format!(
                    "--blind-schema first encountered named material in tree_id={} node_id={first}, bank seed {}. Bank-bound runs require the stored schema visibility and reference steps.\nGenerate a new blind bank:\nportia-lab nursery --app sql {build}{chan_flag} --seed {} --blind-schema --synth-user deterministic --bank-only --save-bank-json \"$(mktemp -d)/blind-bank.json\"\nDerive an independent interactive playtest with a live rewrite:\nportia-lab nursery --load-bank-json '{filename}'{chan_flag} --seed {} --only-episode {} --only-node {target} --blind-schema --synth-user luna --playtest-dir \"$(mktemp -d)\"",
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
            tree.regenerate_sessions_as_blind(&roots)?;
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

/// Build a selected held-out SQL portfolio. Standard contains six families with
/// twelve complete three-beat worlds per family. Development contains four
/// complete worlds using a distinct seed namespace. Control worlds carry their
/// own persisted purpose and are reported independently.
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
        EntityNameStyle::RealisticCorporate,
    )
}

#[must_use]
pub fn build_act_trees_for_filter_and_channel(
    channel: InteractionChannel,
    act_filter: NurseryActFilter,
    seed: u64,
    blind_schema: bool,
    entity_names: EntityNameStyle,
) -> Vec<ScenarioBranchTree> {
    use portia_nursery::procedural_sql::tree::{
        build_control_eval_portfolio_for_channel, build_development_eval_portfolio_for_channel,
        build_transfer_eval_portfolio_for_channel,
    };
    match act_filter {
        NurseryActFilter::Development => {
            build_development_eval_portfolio_for_channel(channel, seed, entity_names)
        }
        NurseryActFilter::Controls => {
            build_control_eval_portfolio_for_channel(channel, seed, entity_names)
        }
        NurseryActFilter::Transfer => build_transfer_eval_portfolio_for_channel(channel, seed),
        NurseryActFilter::Early
        | NurseryActFilter::Main
        | NurseryActFilter::XHard
        | NurseryActFilter::XHardEnterprise
        | NurseryActFilter::XHardDungeon
        | NurseryActFilter::ThreeAct => {
            let visibility = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
            build_three_act_eval_portfolio_for_channel(channel, seed, visibility, entity_names)
                .into_iter()
                .filter(|tree| act_filter.matches_tree(tree))
                .collect()
        }
    }
}

/// Verify every node in `bank` at `H = 0` via `replay_lineage_on_live_driver` and shadow-SQLite
/// `evaluate_node_submission` (plus `validate_rewritten_utterance` on rewritten prompts).
pub fn verify_scenario_bank_sqlite_h0(bank: &NurseryScenarioBankJson) -> Result<()> {
    verify_scenario_bank_sqlite_h0_with_worlds(bank, &mut BTreeSet::new())
}

pub(super) fn verify_scenario_bank_sqlite_h0_with_worlds(
    bank: &NurseryScenarioBankJson, checked: &mut BTreeSet<Vec<u8>>,
) -> Result<()> {
    ensure!(
        bank.schema_version == NURSERY_SCENARIO_BANK_SCHEMA_V4,
        "unsupported NurseryScenarioBankJson schema_version {:?}",
        bank.schema_version
    );
    ensure!(
        !bank.trees.is_empty(),
        "NurseryScenarioBankJson must contain at least one ScenarioBranchTree"
    );
    if bank.partition == WorldPartition::CalibrationTrain {
        let n = crate::nursery_cmd::oracle_capture::calibration_world_count(&bank.trees)?;
        ensure!(n <= MAX_ORACLE_TRAIN_EPISODES,
            "CalibrationTrain bank has {n} independent worlds (max allowed is {MAX_ORACLE_TRAIN_EPISODES})");
    }

    bank.inventory()?;
    bank.verify_distinct_worlds(checked)?;
    let verify_tree = |stored_tree: &ScenarioBranchTree| -> Result<()> {
        // Validate the signed bank above, then use the same offline surface as the runner.
        let prepared = bank.selected_prompt_surface
            .map(|_| bank.prepare_tree(stored_tree.clone(), None, BankSchemaRequest::Recorded, None, 1, None))
            .transpose()?;
        let tree = prepared.as_ref().map_or(stored_tree, |(tree, _)| tree);
        ensure!(
            tree.world.partition() == bank.partition,
            "tree {} partition {:?} does not match bank partition {:?}",
            tree.tree_id,
            tree.world.partition(),
            bank.partition
        );
        ensure!(
            tree.channel == bank.channel,
            "tree {} channel {:?} does not match bank channel {:?}",
            tree.tree_id,
            tree.channel,
            bank.channel
        );
        verify_tree_sqlite_h0(tree, bank.canonical_intents_by_tree.get(&tree.tree_id), bank.rewriter_model.is_some())
    };

    // Grammar caches and SQLite sessions belong to one tree. Share the tokenizer's
    // Rayon pool across banks and cap memory use at four concurrent ranges per bank.
    // Ordered ranges and find_first retain the serial error when multiple trees fail.
    let tree_count = bank.trees.len();
    let serial = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok()) == Some(1);
    bank.trees
        .maybe_par_chunks_cond(tree_count > 1 && !serial, tree_count.div_ceil(4))
        .map(|trees| trees.iter().try_for_each(verify_tree))
        .find_first(Result::is_err)
        .unwrap_or(Ok(()))
}

/// Check a prepared tree against the same disclosure, grammar and SQLite reference used for publication.
pub(super) fn verify_tree_sqlite_h0(
    tree: &ScenarioBranchTree,
    rewritten_map: Option<&BTreeMap<usize, String>>,
    rewritten: bool,
) -> Result<()> {
    let mut grammar = grammar::ReferenceSqlGrammar::new()?;
    for node in &tree.nodes {
        let nid = node.node_id();
        ensure!(
            node.session.channel == tree.channel,
            "tree {} node {nid} session channel {:?} does not match bank channel {:?}",
            tree.tree_id,
            node.session.channel,
            tree.channel
        );
        if tree.channel.is_subagent() {
            ensure!(
                !matches!(node.oracle, portia_nursery::NodeOracleSpec::ChitchatAsk),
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
        }
        let was_rewritten =
            rewritten || rewritten_map.is_some_and(|m| m.contains_key(&nid));
        node.validate_disclosure(&tree.world, &node.user_prompt)?;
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
            node.validate_disclosure(&tree.world, canonical)?;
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
        let replay = replay_lineage_checking_target_steps(tree, nid, |driver, index, step| {
            grammar.check(driver, step).with_context(|| format!("reference step {index}"))?;
            Ok(())
        }).with_context(|| {
            format!(
                "live SQLite lineage replay failed on tree {} node {nid} ({})",
                tree.tree_id,
                node.task_kind.slug()
            )
        })?;
        let verdict = evaluate_node_submission_with_ancestry(
            &tree.world,
            node,
            NodeSubmission::TurnTrace {
                inherited_history: &replay.inherited_history,
                steps: TraceSteps::Recorded(&replay.observed_steps),
                pre_state: None,
                post_state: None,
            },
            &tree.ancestors_of(nid)?,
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
    Ok(())
}

/// Run `H = 0` live-SQLite verification on `bank` and write pretty JSON to `path`.
pub fn save_verified_scenario_bank_json(
    bank: &NurseryScenarioBankJson,
    path: &Path,
) -> Result<()> {
    save_verified_scenario_bank_with_digest(bank, path).map(drop)
}

pub(super) fn save_verified_scenario_bank_with_digest(
    bank: &NurseryScenarioBankJson,
    path: &Path,
) -> Result<String> {
    verify_scenario_bank_sqlite_h0(bank)?;
    let document = bank.published_document()?;
    let digest = document["bank_content_sha256"].as_str().context("missing published bank SHA-256")?;
    crate::write_json_atomic_persist(path, &document)?;
    Ok(digest.to_owned())
}

/// Keep the stored prompt choices and their original receipts when publishing measured arms.
pub(super) fn boundary_twin_bank(
    source: &NurseryScenarioBankJson,
    arms: Vec<(usize, ScenarioBranchTree)>,
) -> Result<NurseryScenarioBankJson> {
    let originals: BTreeMap<_, _> = source.trees.iter().map(|t| (t.episode_index, t)).collect();
    let mut canonical_intents_by_tree = BTreeMap::new();
    let mut trees = Vec::with_capacity(arms.len());
    for (source_index, mut arm) in arms {
        let original = originals.get(&source_index).context("missing source episode for boundary twin")?;
        ensure!(arm.source_episode_index == Some(original.source_episode_index())
            && arm.world.seed() == original.world.seed(), "boundary twin lost its source episode or seed");
        if let Some(intents) = source.canonical_intents_by_tree.get(&original.tree_id) {
            let mut retained = BTreeMap::new();
            for node in &mut arm.nodes {
                if let Some(intent) = intents.get(&node.node_id()) {
                    retained.insert(node.node_id(), intent.clone());
                    if source.selected_prompt_surface == Some(StoredPromptSurface::Canonical) {
                        // The standalone bank stores both the issued rewrite and its canonical request.
                        let issued = original.nodes.get(node.node_id()).context("unknown source room for boundary twin")?;
                        node.user_prompt.clone_from(&issued.user_prompt);
                    }
                }
            }
            canonical_intents_by_tree.insert(arm.tree_id.clone(), retained);
        }
        trees.push(arm);
    }
    let mut bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: source.partition,
        channel: source.channel,
        seed: source.seed,
        surface: source.surface,
        rewriter_model: source.rewriter_model.clone(),
        selected_prompt_surface: source.selected_prompt_surface,
        luna_seal: None,
        canonical_intents_by_tree,
        trees,
    };
    bank.luna_seal = source.luna_seal.as_ref().map(|seal| seal.for_bank(&bank)).transpose()?;
    Ok(bank)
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
        header.schema_version == NURSERY_SCENARIO_BANK_SCHEMA_V4,
        "unsupported scenario bank version {:?} in {path:?}; regenerate the bank using {}",
        header.schema_version, NURSERY_SCENARIO_BANK_SCHEMA_V4,
    );
    let bank: NurseryScenarioBankJson = serde_json::from_str(&raw)
        .map_err(|err| anyhow::anyhow!("invalid NurseryScenarioBankJson at {path:?}: {err}"))?;
    Ok(bank)
}

pub(super) fn rewrite_trees_into_bank(
    partition: WorldPartition,
    channel: InteractionChannel,
    seed: u64,
    mut base_trees: Vec<ScenarioBranchTree>,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
) -> Result<NurseryScenarioBankJson> {
    let mut trees = Vec::with_capacity(base_trees.len());
    let rewriter = rewriter.filter(|_| !channel.is_subagent());
    if let Some(luna) = rewriter.filter(|rw| rw.is_seal_luna()) {
        return surfaces::seal_luna_bank(partition, channel, seed, base_trees, luna, luna_concurrency);
    }
    if rewriter.is_none() { surfaces::author_personas(&mut base_trees)?; }
    ensure!(rewriter.is_none() || !base_trees.iter().any(|t| t.world.operational().transfer_dataset().is_some()),
        "external transfer accepts its pinned commission or a verified Luna seal");
    let mut canonical_intents_by_tree = BTreeMap::new();
    if let Some(rw) = rewriter {
        for (rewritten, canonical_map) in rewrite_scenario_trees(base_trees, None, rw, luna_concurrency.min(36))? {
            if !canonical_map.is_empty() {
                canonical_intents_by_tree.insert(rewritten.tree_id.clone(), canonical_map);
            }
            trees.push(rewritten);
        }
    } else {
        trees = base_trees;
    }
    Ok(NurseryScenarioBankJson {
        surface: None,
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.to_string(),
        partition,
        channel,
        seed,
        luna_seal: None, selected_prompt_surface: None, rewriter_model: rewriter.map(|rw| rw.model_label().to_string()),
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
        EntityNameStyle::RealisticCorporate,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn build_calibration_scenario_bank_for_channel(
    channel: InteractionChannel,
    scale_band: Option<BiasedScaleBand>,
    episodes: usize,
    seed: u64,
    rewriter: Option<&SharedRewriteTransport>,
    luna_concurrency: usize,
    blind_schema: bool,
    entity_names: EntityNameStyle,
) -> Result<NurseryScenarioBankJson> {
    if episodes == 0 || episodes > MAX_ORACLE_TRAIN_EPISODES {
        bail!(
            "calibration bank requires --episodes in 1..={} (got {})",
            MAX_ORACLE_TRAIN_EPISODES,
            episodes
        );
    }
    let visibility = blind_schema.then_some(SchemaVisibility::BlindDomainConcepts);
    let base_trees = calibration_corpus_for_channel(
        channel,
        scale_band,
        episodes,
        seed,
        visibility,
        entity_names,
    );
    rewrite_trees_into_bank(
        WorldPartition::CalibrationTrain,
        channel,
        seed,
        base_trees,
        rewriter,
        luna_concurrency,
    )
}

/// Replace complete fresh worlds with previously published standard worlds, preserving their requests.
#[derive(Debug, Clone, Copy)]
pub struct CanaryBankSliceSpec<'a> {
    pub canary_bank: &'a NurseryScenarioBankJson,
    pub canary_trees: usize,
    pub canary_offset: usize,
}

/// Rotate complete worlds through the available scenario families in round-robin order.
#[must_use]
pub fn select_stratified_canary_trees(
    matching: &[ScenarioBranchTree], count: usize, offset: usize,
) -> Vec<ScenarioBranchTree> {
    if matching.is_empty() || count == 0 {
        return Vec::new();
    }
    let mut by_family = BTreeMap::new();
    for tree in matching {
        let family = tree.world.operational().story_arc();
        by_family.entry(family).or_insert_with(Vec::new).push(tree);
    }
    let widest = by_family.values().map(Vec::len).max().unwrap_or(0);
    let rotation: Vec<_> = (0..widest).flat_map(|index| {
        by_family.values().filter_map(move |group| group.get(index).copied())
    }).collect();
    let offset = offset % rotation.len();
    rotation[offset..].iter().chain(&rotation[..offset])
        .take(count.min(rotation.len())).map(|tree| (*tree).clone()).collect()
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
        EntityNameStyle::RealisticCorporate,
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
    entity_names: EntityNameStyle,
) -> Result<NurseryScenarioBankJson> {
    let seed = if act_filter == Some(NurseryActFilter::Transfer) { 0 } else { seed };
    ensure!(
        act_filter != Some(NurseryActFilter::Transfer) || entity_names.is_realistic(),
        "external transfer requires realistic-corporate entity names"
    );
    let base_trees = if let Some(act) = act_filter {
        let all = build_act_trees_for_filter_and_channel(
            channel,
            act,
            seed,
            blind_schema,
            entity_names,
        );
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
                    entity_names,
                }
                .materialize()
            })
            .collect()
    };
    if let Some(canary_spec) = canary.filter(|c| c.canary_trees > 0 && only_episode.is_none()) {
        let source = canary_spec.canary_bank;
        ensure!(source.partition == WorldPartition::HeldOutEval,
            "--canary-bank-json must contain held-out evaluation worlds");
        ensure!(source.channel == channel,
            "--canary-bank-json has channel `{}`, which does not match `--channel {}`",
            source.channel.cli_slug(), channel.cli_slug());
        ensure!(matches!(act_filter, None | Some(NurseryActFilter::Early | NurseryActFilter::Main
                | NurseryActFilter::XHardEnterprise | NurseryActFilter::XHardDungeon)),
            "--canary-bank-json requires a single-act filter or a custom set of episodes");
        let matching: Vec<_> = source.trees.iter().filter(|tree| {
            act_filter.is_none_or(|act| act.matches_tree(tree))
                && tree.world.operational().purpose == portia_nursery::procedural_sql::OperationalWorldPurpose::Standard
        }).cloned().collect();
        ensure!(canary_spec.canary_trees <= matching.len() && canary_spec.canary_trees <= base_trees.len(),
            "requested {} canary worlds, with {} matching source worlds and {} target slots",
            canary_spec.canary_trees, matching.len(), base_trees.len());
        let canaries = select_stratified_canary_trees(&matching, canary_spec.canary_trees, canary_spec.canary_offset);
        let mut fresh = base_trees;
        let mut preserved = Vec::with_capacity(canaries.len());
        for mut canary in canaries {
            let world = canary.world.operational();
            let slot = fresh.iter().position(|t| t.world.seed() == world.seed)
                .or_else(|| fresh.iter().position(|t| t.world.operational().story_arc() == world.story_arc()))
                .context("no fresh world of the same family is available for a canary")?;
            let replaced = fresh.remove(slot);
            ensure!(canary.nodes.len() == 3 && replaced.nodes.len() == 3, "canary splicing requires complete three-turn arcs");
            let canonical = source.canonical_intents_by_tree.get(&canary.tree_id).cloned();
            canary.episode_index = replaced.episode_index;
            canary.tree_id = format!("eval_{}_canary_{:03}_{}", canary.act.slug(), canary.episode_index, canary.world.domain_slug());
            preserved.push((canary, canonical));
        }
        let mut bank = rewrite_trees_into_bank(WorldPartition::HeldOutEval, channel, seed, fresh, rewriter, luna_concurrency)?;
        if bank.rewriter_model.is_none() { bank.rewriter_model.clone_from(&source.rewriter_model); }
        for (canary, canonical) in preserved {
            if let Some(intents) = canonical { bank.canonical_intents_by_tree.insert(canary.tree_id.clone(), intents); }
            bank.trees.push(canary);
        }
        bank.trees.sort_by_key(|tree| tree.episode_index);
        return Ok(bank);
    }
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

#[cfg(feature = "test-support")]
pub(crate) mod test_support {
    use super::{BankSchemaRequest, NurseryScenarioBankJson, SharedRewriteTransport};
    use anyhow::Result;
    use portia_nursery::ScenarioBranchTree;
    use std::{collections::{BTreeMap, BTreeSet}, path::Path};

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_bank_tree(
        bank: &NurseryScenarioBankJson,
        tree: ScenarioBranchTree,
        selected: Option<&BTreeSet<usize>>,
        schema: BankSchemaRequest,
        rewriter: Option<&SharedRewriteTransport>,
        concurrency: usize,
        bank_path: Option<&Path>,
    ) -> Result<(ScenarioBranchTree, BTreeMap<usize, String>)> {
        bank.prepare_tree(tree, selected, schema, rewriter, concurrency, bank_path)
    }
}
