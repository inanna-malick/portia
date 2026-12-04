//! Canonical content and coordinates of the immutable bank supplied to a sweep.
use super::{
    NurseryScenarioBankJson, NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
use crate::nursery_cmd::scenario_tree::{ProceduralTreeSweepReport, SourceTreeShape};
use anyhow::{ensure, Context, Result};
use portia_nursery::procedural_sql::{ArcTemplate, BranchNodeCoord, NurseryDialect, OperationalDisturbances, OperationalWorldPurpose, RoomClock, WorldPartition};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankTreeInventory {
    pub episode_index: usize,
    pub domain_slug: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_dataset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<OperationalWorldPurpose>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<ArcTemplate>,
    #[serde(default, skip_serializing_if = "OperationalDisturbances::is_empty")]
    pub disturbances: OperationalDisturbances,
    pub nodes: Vec<BranchNodeCoord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioBankIdentity {
    pub bank_content_sha256: String,
    pub bank_partition: WorldPartition,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bank_surface: Option<super::ScenarioPromptSurface>,
    pub bank_inventory: BTreeMap<String, BankTreeInventory>,
}

fn canonical_digest(value: &mut Value) -> Result<String> {
    // serde_json has preserve_order enabled in this workspace. JSON object insertion
    // order is immaterial, while the sequence of nodes, rows and steps is significant.
    value.sort_all_objects();
    let mut hasher = Sha256::new();
    serde_json::to_writer(&mut hasher, value)?;
    Ok(format!("{:x}", hasher.finalize()))
}

impl NurseryScenarioBankJson {
    pub(in crate::nursery_cmd::scenario_tree) fn verify_distinct_worlds(
        &self,
        checked: &mut BTreeSet<Vec<u8>>,
    ) -> Result<()> {
        for tree in &self.trees {
            let world = tree.world.operational();
            // The complete physical world recipe includes partition, seed, and projection choices.
            if checked.insert(serde_json::to_vec(world)?) {
                tree.world.verify_witnesses().with_context(|| {
                    format!("verifying physical witnesses for tree {}", tree.tree_id)
                })?;
            }
        }
        Ok(())
    }

    fn materialized_value(&self) -> Result<Value> {
        // Invoke the derived material-only serializer. The public Serialize impl
        // adds publication metadata after hashing these fields.
        let mut value = Self::serialize(self, serde_json::value::Serializer)?;
        // Re-publication of a readable v3 input uses the current format.
        value["schema_version"] = NURSERY_SCENARIO_BANK_SCHEMA_V4.into();
        // Operational world descriptors keep the projection recipe and seed.
        // Bind the exact DDL (including empty tables/views) and ordered seed SQL
        // that the live driver would execute under this version of the projector.
        let mut physical = BTreeMap::new();
        for tree in &self.trees {
            let mut hash = Sha256::new();
            serde_json::to_writer(&mut hash, &(tree.world.ddl_sql(), tree.world.seed_sql()))?;
            physical.insert(&tree.tree_id, format!("{:x}", hash.finalize()));
        }
        value["materialized_sql_sha256_by_tree"] = serde_json::to_value(physical)?;
        Ok(value)
    }

    pub(super) fn inventory(&self) -> Result<BTreeMap<String, BankTreeInventory>> {
        ensure!(!self.trees.is_empty(), "scenario bank contains zero trees");
        if let Some(seal) = &self.luna_seal { seal.verify(self)?; }
        super::surfaces::check_calibration_rewrites(self)?;
        if self.trees.iter().any(|t| t.world.operational().transfer_dataset().is_some()) {
            use portia_nursery::procedural_sql::tree::build_transfer_eval_portfolio_for_channel;
            use portia_nursery::{InteractionChannel, ScenarioBranchTree};
            use std::sync::OnceLock;
            static HUMAN: OnceLock<Vec<ScenarioBranchTree>> = OnceLock::new();
            static IPC: OnceLock<Vec<ScenarioBranchTree>> = OnceLock::new();
            let expected = match self.channel {
                InteractionChannel::HumanColleague => &HUMAN,
                InteractionChannel::SubagentIpc => &IPC,
            }.get_or_init(|| build_transfer_eval_portfolio_for_channel(self.channel, 0));
            let mut pinned = expected.clone();
            let mut issued = self.trees.clone();
            if self.luna_seal.is_some() {
                super::surfaces::author_personas(&mut pinned)?;
                for tree in &mut issued {
                    for node in &mut tree.nodes {
                        node.user_prompt.clone_from(&self.canonical_intents_by_tree[&tree.tree_id][&node.node_id()]);
                    }
                }
            } else {
                ensure!(self.rewriter_model.is_none() && self.canonical_intents_by_tree.is_empty(),
                    "external transfer rewrites require verified Luna receipts");
                // Historical canonical transfer archives predate deterministic persona rendering.
                if issued != pinned { super::surfaces::author_personas(&mut pinned)?; }
            }
            ensure!(self.partition == WorldPartition::HeldOutEval && self.seed == 0
                && self.surface.is_none_or(|s| s == Default::default()) && issued == pinned,
                "external transfer bank must reproduce every pinned dataset, case and authored room");
        }
        let mut inventory = BTreeMap::new();
        let mut episode_indices = BTreeSet::new();
        for tree in &self.trees {
            if let Some(surface) = self.surface {
                let language = surface.tree_language(tree)?;
                ensure!(tree.nodes.iter().all(|n| n.language() == language),
                    "tree {} disagrees with the bank surface language", tree.tree_id);
            }
            tree.validate_topology()
                .with_context(|| format!("invalid topology for tree {}", tree.tree_id))?;
            ensure!(
                !tree.nodes.is_empty(),
                "tree {} has zero nodes",
                tree.tree_id
            );
            ensure!(
                tree.world.partition() == self.partition
                    && tree.channel == self.channel
                    && tree
                        .nodes
                        .iter()
                        .all(|node| node.session.channel == self.channel),
                "tree {} disagrees with the bank partition or channel",
                tree.tree_id
            );
            for node in &tree.nodes {
                super::validate_session_lineage(tree, node)?;
                if let Some(source) = &node.public_commission_source {
                    ensure!(source.treatment == super::surfaces::public_treatment(tree) && source.canonical_body < source.available_bodies,
                        "invalid public prompt treatment or canonical body index");
                    super::validate_disclosure(&tree.world,node,&source.prompt)?;
                    if self.luna_seal.is_none() {
                        ensure!(node.canonical_spec.as_deref() == Some(node.user_prompt.as_str()),
                            "authored canonical spec and issued canonical prompt differ");
                    }
                }
            }
            ensure!(
                episode_indices.insert(tree.episode_index),
                "duplicate bank episode index {}",
                tree.episode_index
            );
            ensure!(
                inventory
                    .insert(
                        tree.tree_id.clone(),
                        BankTreeInventory {
                            episode_index: tree.episode_index,
                            domain_slug: tree.world.domain_slug().to_owned(),
                            world_seed: Some(tree.world.seed()),
                            transfer_dataset: tree.world.operational().transfer_dataset().map(|d| d.slug().to_owned()),
                            purpose: Some(tree.world.operational().purpose),
                            family: Some(tree.world.operational().story_arc()),
                            disturbances: tree.world.causal_state().disturbances,
                            nodes: tree.nodes.iter().map(|n| n.coord).collect(),
                        }
                    )
                    .is_none(),
                "duplicate bank tree ID {}",
                tree.tree_id
            );
        }
        for (tree_id, intents) in &self.canonical_intents_by_tree {
            ensure!(
                inventory
                    .get(tree_id)
                    .is_some_and(|tree| intents.keys().all(|id| *id < tree.nodes.len())),
                "canonical intent has an unknown tree or node in {tree_id}"
            );
        }
        Ok(inventory)
    }

    fn identity_of(&self, material: &mut Value) -> Result<ScenarioBankIdentity> {
        Ok(ScenarioBankIdentity {
            bank_inventory: self.inventory()?,
            bank_partition: self.partition,
            bank_surface: self.surface,
            bank_content_sha256: canonical_digest(material)?,
        })
    }

    pub fn content_identity(&self) -> Result<ScenarioBankIdentity> {
        self.identity_of(&mut self.materialized_value()?)
    }

    /// Bind the same published bank to the physical program issued on the selected engine.
    pub fn execution_identity(&self, dialect: NurseryDialect) -> Result<(ScenarioBankIdentity, String)> {
        let identity = self.content_identity()?;
        let realization = self.hash_realization(&identity, dialect)?;
        Ok((identity, realization))
    }

    fn hash_realization(&self, identity: &ScenarioBankIdentity, dialect: NurseryDialect) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(b"portia.sql_nursery_realization.v1\0");
        serde_json::to_writer(&mut hash, &(dialect, &identity.bank_content_sha256))?;
        // The existing bank hash already binds all SQLite DDL and seed SQL. PostgreSQL
        // may use different constraints, views and trigger bodies for the same row state.
        if dialect == NurseryDialect::Postgres {
            serde_json::to_writer(&mut hash, RoomClock::ALGORITHM)?;
            let mut programs = BTreeMap::new();
            let mut trees = BTreeMap::new();
            for tree in &self.trees {
                let recipe = serde_json::to_vec(tree.world.operational())?;
                let digest = match programs.entry(recipe) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let program = tree.world.postgres_materialization_sql()
                            .with_context(|| format!("rendering PostgreSQL realization of {}", tree.tree_id))?;
                        let mut physical = Sha256::new();
                        serde_json::to_writer(&mut physical, &program)?;
                        entry.insert(format!("{:x}", physical.finalize()))
                    }
                };
                // An offline replay also issues the dialect projection of the authored
                // references and predicate mutants. Pin these alongside the seed program.
                let mut references = Sha256::new();
                serde_json::to_writer(&mut references, &tree.for_dialect(dialect)?.nodes)?;
                trees.insert(&tree.tree_id, (digest.clone(), format!("{:x}", references.finalize())));
            }
            serde_json::to_writer(&mut hash, &trees)?;
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    pub(in crate::nursery_cmd::scenario_tree) fn published_document(&self) -> Result<Value> {
        let mut material = self.materialized_value()?;
        let identity = self.identity_of(&mut material)?;
        let Value::Object(mut document) = serde_json::to_value(identity)? else {
            anyhow::bail!("invalid bank identity")
        };
        let Value::Object(payload) = material else {
            anyhow::bail!("invalid materialized bank")
        };
        document.extend(payload);
        Ok(Value::Object(document))
    }
}

impl Serialize for NurseryScenarioBankJson {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.verify_distinct_worlds(&mut BTreeSet::new())
            .map_err(serde::ser::Error::custom)?;
        self.published_document()
            .map_err(serde::ser::Error::custom)?
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for NurseryScenarioBankJson {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = portia_core::exo::tml_v0::deserialize_strict_json_value(deserializer)?;
        let bank = Self::deserialize(&raw).map_err(serde::de::Error::custom)?;
        validate_published_document(raw, &bank).map_err(serde::de::Error::custom)?;
        bank.verify_distinct_worlds(&mut BTreeSet::new())
            .map_err(serde::de::Error::custom)?;
        Ok(bank)
    }
}

// Remove only the publication metadata. Unknown fields in the saved material must
// also invalidate its fingerprint, even when an older typed reader would ignore them.
fn validate_published_document(mut raw: Value, bank: &NurseryScenarioBankJson) -> Result<()> {
    let object = raw.as_object_mut().context("invalid materialized bank")?;
    let metadata = ["bank_content_sha256", "bank_inventory", "bank_partition"];
    ensure!(
        bank.schema_version == NURSERY_SCENARIO_BANK_SCHEMA_V4,
        "unsupported scenario bank version {}",
        bank.schema_version
    );
    let mut header = serde_json::Map::new();
    if let Some(surface) = object.remove("bank_surface") { header.insert("bank_surface".into(), surface); }
    for key in metadata {
        header.insert(
            key.into(),
            object
                .remove(key)
                .context("missing bank identity metadata")?,
        );
    }
    let recorded: ScenarioBankIdentity =
        serde_json::from_value(Value::Object(header)).context("invalid bank identity")?;
    ensure!(
        recorded == bank.content_identity()?,
        "scenario bank content SHA-256, partition or inventory mismatch"
    );
    ensure!(
        canonical_digest(&mut raw)? == recorded.bank_content_sha256,
        "scenario bank contains unrecognized material or a stale content SHA-256"
    );
    Ok(())
}

impl ScenarioBankIdentity {
    pub(in crate::nursery_cmd::scenario_tree) fn source_tree_shape(&self) -> SourceTreeShape {
        let mut shape = SourceTreeShape::default();
        for tree in self.bank_inventory.values() {
            let mut children = BTreeMap::new();
            for node in &tree.nodes {
                shape.depth_levels = shape.depth_levels.max(node.depth.saturating_add(1));
                if let Some(parent) = node.parent_node_id {
                    let count = children.entry(parent).or_insert(0usize);
                    *count += 1;
                    shape.max_children_per_parent = shape.max_children_per_parent.max(*count);
                }
            }
        }
        shape
    }

    pub(in crate::nursery_cmd::scenario_tree) fn verify_report(
        &self,
        report: &ProceduralTreeSweepReport,
        bank: &NurseryScenarioBankJson,
    ) -> Result<()> {
        ensure!(self == &bank.content_identity()?, "report bank content SHA-256, partition or inventory does not match supplied scenario bank");
        match &report.realization_sha256 {
            Some(digest) => ensure!(*digest == bank.hash_realization(self, report.dialect)?,
                "report physical realization differs from the supplied bank or dialect"),
            None => ensure!(report.dialect == NurseryDialect::Sqlite,
                "PostgreSQL report lacks a bank-bound physical realization"),
        }
        if let Some(shape) = report.source_tree_shape {
            ensure!(shape == self.source_tree_shape(), "report source tree shape does not match bank inventory");
        }
        ensure!(
            self.bank_partition != WorldPartition::CalibrationTrain,
            "calibration bank cannot regrade an evaluation report"
        );
        ensure!(
            report.total_episodes == report.episodes.len(),
            "report episode inventory count mismatch"
        );
        let mut visited = BTreeSet::new();
        let material_by_id: BTreeMap<_, _> = bank
            .trees
            .iter()
            .map(|tree| (tree.tree_id.as_str(), tree))
            .collect();
        for ep in &report.episodes {
            let tree = self
                .bank_inventory
                .get(&ep.tree_id)
                .context("report tree absent from bank inventory")?;
            ensure!(
                visited.insert(&ep.tree_id)
                    && ep.episode_index == tree.episode_index
                    && ep.domain_slug == tree.domain_slug,
                "duplicate or mismatched report episode {}",
                ep.tree_id
            );
            ensure!(
                ep.explored_nodes == ep.nodes.len(),
                "report scored node count mismatch for {}",
                ep.tree_id
            );
            let material = material_by_id[ep.tree_id.as_str()];
            ensure!(
                ep.table_count == material.world.table_count()
                    && ep.columns_per_table == material.world.columns_per_table()
                    && ep.schema_trait == material.world.schema_trait_slug(),
                "mismatched report world {}",
                ep.tree_id
            );
            let mut nodes = BTreeSet::new();
            for rec in ep.nodes.iter().chain(&ep.lineage_setup) {
                ensure!(
                    nodes.insert(rec.node_id)
                        && rec.tree_id == ep.tree_id
                        && rec.episode_index == ep.episode_index
                        && tree
                            .nodes
                            .get(rec.node_id)
                            .is_some_and(|coord| coord.depth == rec.depth
                                && coord.parent_node_id == rec.parent_node_id),
                    "duplicate or mismatched report coordinate {} node {}",
                    ep.tree_id,
                    rec.node_id
                );
                // Observed prompts/transcripts may differ from a canonical prompt after a
                // run-time rewrite. The task and world are fixed by the bank.
                let expected = &material.nodes[rec.node_id];
                let clock = match report.dialect {
                    NurseryDialect::Sqlite => None,
                    NurseryDialect::Postgres => Some(RoomClock::for_turn(expected.node_id())?),
                };
                ensure!(rec.trigger_clock == clock,
                    "tree {} node {} trigger clock differs from the bank-bound room", ep.tree_id, rec.node_id);
                let cold = rec.parent_node_id.is_none()
                    || super::super::node_runner::changes_session_access(material, expected);
                if cold && !report.self_check && !rec.turns.is_empty()
                    && (report.dialect == NurseryDialect::Postgres || rec.parent_node_id.is_some()) {
                    ensure!(rec.kv_entry == Some(crate::nursery_cmd::scenario_tree::ParentKvEntry::Cold)
                        && rec.sql_socket_span.is_some(), "live cold entry lacks its socket");
                }
                if let Some(span) = &rec.sql_socket_span {
                    let socket = portia_sql_types::SqlSessionSocket {
                        dialect: report.dialect.sql_dialect(),
                        access: expected.session.access_mode,
                        caller: report.channel,
                    };
                    ensure!((cold || rec.lineage == super::super::LineageContinuity::CheckpointRescued)
                        && rec.kv_entry == Some(super::super::ParentKvEntry::Cold)
                        && matches!(span.kind, portia_runtime::EpisodeSpanKind::EnvironmentSocket { turn_index: 0, socket: observed } if observed == socket)
                        && portia_sql_types::SqlSessionSocket::strip_system_envelope(&span.text) == Some((socket, "")),
                        "report cold socket differs from the bank-bound room or dialect");
                }

                if let Some(surface) = report.prompt_surface {
                    let issued = match surface {
                        super::StoredPromptSurface::Canonical => bank.canonical_intents_by_tree.get(&ep.tree_id)
                            .and_then(|m|m.get(&rec.node_id)).unwrap_or(&expected.user_prompt),
                        super::StoredPromptSurface::Luna => {
                            ensure!(bank.luna_seal.is_some(),"report specifies absent Luna surface");
                            &expected.user_prompt
                        }
                    };
                    if bank.luna_seal.is_some() {
                        ensure!(rec.canonical_intent.as_ref() == bank.canonical_intents_by_tree.get(&ep.tree_id)
                            .and_then(|m|m.get(&rec.node_id)), "report canonical commissioning request differs from bank");
                    }
                    ensure!(issued == &rec.user_prompt, "report issued prompt differs from stored surface");
                } else {
                    ensure!(bank.luna_seal.is_none(),"sealed bank report requires a prompt surface");
                }
                ensure!(
                    expected.task_kind == rec.task_kind
                        && rec.act == material.act
                        && rec.schema_archetype.is_none_or(|old| old == material.schema_archetype),
                    "mismatched report task {} node {}",
                    ep.tree_id,
                    rec.node_id
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{execute_lab_command, LabCli};
    use clap::Parser;

    #[test]
    fn bank_and_clustered_report_preserve_active_disturbances() {
        use crate::nursery_cmd::scenario_tree::scoreboard::StructuralScores;
        use portia_nursery::procedural_sql::{tree::build_development_eval_portfolio_for_channel, ProceduralSqlWorld};
        use portia_nursery::InteractionChannel;

        let channel = InteractionChannel::HumanColleague;
        let mut tree = build_development_eval_portfolio_for_channel(channel, 17).remove(0);
        let world = tree.world.operational();
        let seed = world.seed;
        let mut state = world.state;
        state.disturbances = OperationalDisturbances { linked_history: true, nullable_facet: true, ..Default::default() };
        tree.world = ProceduralSqlWorld::for_purpose(world.purpose, seed, state).unwrap();
        let mut scores = StructuralScores::default();
        scores.record(&tree, &[]);
        assert_eq!(
            scores.operational.unwrap().development.unwrap().by_world_seed[&seed].disturbances,
            BTreeSet::from([state.disturbances])
        );
        let id = tree.tree_id.clone();
        let bank = NurseryScenarioBankJson {
            schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(), partition: WorldPartition::HeldOutEval,
            channel, seed: 17, luna_seal: None, selected_prompt_surface: None, rewriter_model: None, surface: None, canonical_intents_by_tree: BTreeMap::new(),
            trees: vec![tree],
        };
        assert_eq!(bank.inventory().unwrap()[&id].disturbances, state.disturbances);
    }

    #[test]
    fn regrade_cold_postgres_root_requires_lean_socket_even_with_rollout() -> Result<()> {
        use crate::nursery_cmd::{
            build_eval_scenario_bank, run_procedural_nursery_tree_sweep, ProceduralTreeRunConfig,
        };
        use crate::nursery_cmd::scenario_tree::{ParentKvEntry, RecordedSqlRoom};
        use portia_core::{CartridgeBank, PenOwner};
        use portia_runtime::{EpisodeSpanKind, EpisodeWireSpan};
        use portia_sql_types::SqlSessionSocket;

        let bank = build_eval_scenario_bank(None, None, 1, None, 17, 1, 1, 1, false, None, 1, None)?;
        let mut report = run_procedural_nursery_tree_sweep(&ProceduralTreeRunConfig {
            loaded_bank: Some(bank.clone()),
            only_node: Some(0),
            self_check: true,
            ..Default::default()
        })?;
        // Exercise authentication directly. The reference steps provide a nonempty
        // receipt, and the PostgreSQL identity is computed without starting a server.
        let (identity, realization) = bank.execution_identity(NurseryDialect::Postgres)?;
        report.dialect = NurseryDialect::Postgres;
        report.realization_sha256 = Some(realization);
        report.self_check = false;
        let socket = SqlSessionSocket {
            dialect: report.dialect.sql_dialect(),
            access: bank.trees[0].nodes[0].session.access_mode,
            caller: report.channel,
        };
        let root = &mut report.episodes[0].nodes[0];
        assert!(!root.turns.is_empty());
        root.trigger_clock = Some(RoomClock::for_turn(root.node_id)?);
        root.kv_entry = Some(ParentKvEntry::Cold);
        assert!(root.sql_socket_span.is_none());
        root.rollout = Some(RecordedSqlRoom {
            provenance_sha256: "a".repeat(64),
            spans: Vec::new(),
            transcript_sha256: "b".repeat(64),
        });
        let error = identity.verify_report(&report, &bank).unwrap_err();
        assert!(error.to_string().contains("live cold entry lacks its socket"), "{error}");

        let root = &mut report.episodes[0].nodes[0];
        root.rollout = None;
        root.sql_socket_span = Some(EpisodeWireSpan {
            thinking_budget_forced: false,
            kind: EpisodeSpanKind::EnvironmentSocket { turn_index: 0, socket },
            pen: PenOwner::HarnessPen,
            requested_bank: CartridgeBank::Base,
            resolved_bank: CartridgeBank::Base,
            producer_bank: None,
            inferred_mode: None,
            text: socket.system_envelope(),
            token_ids: vec![42],
            captured_layers: Default::default(),
            captured_sites: Default::default(),
        });
        identity.verify_report(&report, &bank)
    }

    #[test]
    #[ignore = "operator conformance across every published SQL bank"]
    fn published_banks_decode_with_their_authored_causal_turns() -> Result<()> {
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../artifacts/nursery_bank");
        let mut count = 0;
        for entry in std::fs::read_dir(directory)? {
            let path = entry?.path();
            if path.extension().is_none_or(|extension| extension != "json") { continue; }
            // The loader authenticates the original serialized material and its typed round trip.
            let bank = super::super::load_scenario_bank_json(&path)?;
            for tree in &bank.trees {
                for node in &tree.nodes {
                    assert_eq!(node.scenario.arc, tree.world.operational().story_arc());
                    count += 1;
                }
            }
        }
        ensure!(count > 0, "published SQL bank inventory has no nodes");
        Ok(())
    }

    #[test]
    fn published_transfer_banks_bind_the_complete_pinned_corpus_and_both_independent_datasets() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("transfer.json");
        let cli = LabCli::try_parse_from(["portia-lab", "nursery", "--act", "transfer", "--seed", "3",
            "--bank-only", "--save-bank-json", path.to_str().unwrap()]).unwrap();
        execute_lab_command(cli.command).unwrap();
        let bank = super::super::load_scenario_bank_json(&path).unwrap();
        let id = bank.content_identity().unwrap();
        assert_eq!(bank.seed, 0);
        assert_eq!(id.bank_inventory.len(), 12);
        assert_eq!(id.bank_inventory.values().map(|t| t.nodes.len()).sum::<usize>(), 36);
        let sources = id.bank_inventory.values().map(|t| (t.world_seed.unwrap(), t.transfer_dataset.as_deref().unwrap())).collect::<BTreeSet<_>>();
        assert_eq!(sources.len(), 2);
        let mut incomplete = bank.clone();
        incomplete.trees.pop();
        assert!(incomplete.content_identity().is_err());
        let mut altered = bank;
        altered.trees[0].nodes[0].user_prompt.push_str(" Changed commissioning request.");
        assert!(altered.content_identity().is_err());
    }
}
