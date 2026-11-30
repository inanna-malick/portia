//! Canonical content and coordinates of the immutable bank supplied to a sweep.
use super::{NurseryScenarioBankJson, NURSERY_SCENARIO_BANK_SCHEMA_V4};
use crate::nursery_cmd::scenario_tree::ProceduralTreeSweepReport;
use anyhow::{ensure, Context, Result};
use portia_nursery::procedural_sql::{BranchNodeCoord, WorldPartition};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BankTreeInventory {
    pub episode_index: usize,
    pub domain_slug: String,
    pub domain_index: usize,
    pub nodes: Vec<BranchNodeCoord>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioBankIdentity {
    pub bank_content_sha256: String,
    pub bank_partition: WorldPartition,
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
    fn materialized_value(&self) -> Result<Value> {
        let mut value = serde_json::to_value(self)?;
        // Re-publication of a readable v3 input uses the current format.
        value["schema_version"] = NURSERY_SCENARIO_BANK_SCHEMA_V4.into();
        Ok(value)
    }

    pub(super) fn inventory(&self) -> Result<BTreeMap<String, BankTreeInventory>> {
        ensure!(!self.trees.is_empty(), "scenario bank contains zero trees");
        let mut inventory = BTreeMap::new();
        let mut episode_indices = BTreeSet::new();
        for tree in &self.trees {
            tree.validate_topology()
                .with_context(|| format!("invalid topology for tree {}", tree.tree_id))?;
            ensure!(
                !tree.nodes.is_empty(),
                "tree {} has zero nodes",
                tree.tree_id
            );
            ensure!(
                tree.world.spec.partition == self.partition
                    && tree.channel == self.channel
                    && tree
                        .nodes
                        .iter()
                        .all(|node| node.session.channel == self.channel),
                "tree {} disagrees with the bank partition or channel",
                tree.tree_id
            );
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
                            domain_slug: tree.world.domain_slug.clone(),
                            domain_index: tree.world.spec.domain_index,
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
            bank_content_sha256: canonical_digest(material)?,
        })
    }

    pub fn content_identity(&self) -> Result<ScenarioBankIdentity> {
        self.identity_of(&mut self.materialized_value()?)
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

// Remove only the publication metadata. Unknown fields in the saved material must
// also invalidate its fingerprint, even when an older typed reader would ignore them.
pub(super) fn validate_published_document(raw: &str, bank: &NurseryScenarioBankJson) -> Result<()> {
    let mut raw_value: Value = serde_json::from_str(raw)?;
    let object = raw_value
        .as_object_mut()
        .context("invalid materialized bank")?;
    let metadata = ["bank_content_sha256", "bank_inventory", "bank_partition"];
    if bank.schema_version != NURSERY_SCENARIO_BANK_SCHEMA_V4 {
        ensure!(
            metadata.iter().all(|key| !object.contains_key(*key)),
            "bank identity metadata requires the current publication format"
        );
        bank.inventory()?;
        // Historical v3 files predate bank seals. Reading their material for a new
        // sweep binds the new report; it cannot establish provenance for an old run.
        return Ok(());
    }
    let recorded: ScenarioBankIdentity =
        serde_json::from_str(raw).context("missing or invalid bank identity")?;
    ensure!(
        recorded == bank.content_identity()?,
        "scenario bank content SHA-256, partition or inventory mismatch"
    );
    for key in metadata {
        object.remove(key);
    }
    ensure!(
        canonical_digest(&mut raw_value)? == recorded.bank_content_sha256,
        "scenario bank contains unrecognized material or a stale content SHA-256"
    );
    Ok(())
}

impl ScenarioBankIdentity {
    pub(in crate::nursery_cmd::scenario_tree) fn verify_report(
        &self,
        report: &ProceduralTreeSweepReport,
        bank: &NurseryScenarioBankJson,
    ) -> Result<()> {
        ensure!(self == &bank.content_identity()?, "report bank content SHA-256, partition or inventory does not match supplied scenario bank");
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
                ep.table_count == material.world.spec.table_count
                    && ep.columns_per_table == material.world.spec.columns_per_table
                    && ep.schema_trait == material.world.spec.schema_trait_slug(),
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
                ensure!(
                    super::super::twinned_bank::same_twin_task(&expected.task_kind, &rec.task_kind)
                        && rec.act == material.act
                        && rec.schema_archetype == material.schema_archetype,
                    "mismatched report task {} node {}",
                    ep.tree_id,
                    rec.node_id
                );
            }
        }
        Ok(())
    }
}
