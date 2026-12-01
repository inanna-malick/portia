//! Joint precursor readback for the key and query sides of a physical relational bridge.
use super::{CaptureHistory, ForwardOperand, StageForwardHook, StageForwardRequest};
use crate::cartridge_compile::gpu_fit::{
    EvidenceRole, EvidenceRow, FitKernel, FitReceiver, PhysicalFitHistories, PlannedKernel,
};
use crate::ir::{
    lowered_plan::SidecarRowMatrices, regalloc::RegisterAllocationPlan, SidecarBindingReceipt,
};
use crate::lowering::StageEvidenceArchive;
use anyhow::{ensure, Context, Result};
use portia_core::{CartridgeBank, MountPolicy};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationalObservation {
    pub executable_sha256: Option<String>,
    pub mounted_groups: BTreeSet<usize>,
    pub request_sha256: String,
    pub installed_substrate_sha256: String,
    pub sidecar: SidecarBindingReceipt,
    pub histories: Vec<CaptureHistory>,
    pub inputs: Vec<ForwardOperand>,
}

pub struct RelationalProbe {
    pub groups: BTreeSet<usize>,
    pub predecessors: BTreeSet<usize>,
    pub histories: Vec<CaptureHistory>,
    pub inputs: Vec<ForwardOperand>,
}

impl RelationalProbe {
    pub fn resolve(
        op: &PlannedKernel,
        allocation: &RegisterAllocationPlan,
        source: &PhysicalFitHistories,
    ) -> Result<Option<Self>> {
        let FitKernel::NopeRelationalBridge {
            gqa_layer, rank, ..
        } = &op.kernel
        else {
            return Ok(None);
        };
        let Some(edges) = source.relational.get(&op.key) else {
            return Ok(None);
        };
        ensure!(
            !edges.is_empty()
                && *rank > 0
                && op.layer.get().checked_add(1) == Some(gqa_layer.get()),
            "{}: invalid relational host or empty registration",
            op.key
        );
        let mut groups = BTreeSet::new();
        let mut key_banks = BTreeSet::new();
        let mut query_banks = BTreeSet::new();
        let mut predecessor = None;
        for r in &op.receivers {
            let mut matches = allocation
                .allocated_wires
                .iter()
                .filter(|w| w.label == r.leaf() || w.wire.leaf_name.as_deref() == Some(r.leaf()));
            let w = matches
                .next()
                .context("missing physical relational endpoint")?;
            ensure!(
                matches.next().is_none() && w.host_mlp_layer == op.layer.get(),
                "{}: ambiguous or displaced relational endpoint",
                op.key
            );
            let MountPolicy::DynamicBank(bank) = w.span.mount else {
                anyhow::bail!("{}: measured endpoint needs a named capture phase", op.key)
            };
            match r {
                FitReceiver::Key { .. } => key_banks.insert(bank),
                FitReceiver::Query { .. } => query_banks.insert(bank),
                _ => anyhow::bail!("unexpected relational receiver"),
            };
            let p = &allocation.coalesced_groups[w.coalesce_group_id].predecessor_groups;
            ensure!(
                predecessor.replace(p).is_none_or(|prev| prev == p),
                "{}: relational endpoints require different upstream executables",
                op.key
            );
            groups.insert(w.coalesce_group_id);
        }
        let key_bank = only_bank(&key_banks)?;
        let query_bank = only_bank(&query_banks)?;
        let mut histories = Vec::<CaptureHistory>::new();
        let mut lookup = BTreeMap::new();
        let mut columns = BTreeMap::<&str, Vec<usize>>::new();
        for e in edges {
            let anchor = source
                .tapes
                .get(e.key)
                .context("unregistered relational key")?;
            ensure!(
                !e.table.is_empty()
                    && !e.column.is_empty()
                    && !e.decoys.is_empty()
                    && e.decoys.iter().copied().collect::<BTreeSet<_>>().len() == e.decoys.len()
                    && !e.decoys.contains(&e.key),
                "relational declaration has no matched unique decoys"
            );
            let mut add = |role: EvidenceRole,
                           bank: Option<CartridgeBank>,
                           index: usize,
                           names: &[&'static str]|
             -> Result<()> {
                let h = source
                    .tapes
                    .get(index)
                    .context("relational cursor outside registered tapes")?;
                ensure!(
                    h.role == role
                        && h.world_id == anchor.world_id
                        && h.pack == anchor.pack
                        && h.fold == anchor.fold
                        && !h.spans.is_empty()
                        && bank
                            .is_none_or(|b| h.spans.last().is_some_and(|s| s.requested_bank == b)),
                    "{}: relational cursor crosses worlds, phases or roles",
                    op.key
                );
                h.verify_effective_banks(&BTreeSet::new())?;
                let id = *lookup.entry(index).or_insert_with(|| {
                    let n = histories.len();
                    histories.push(h.clone());
                    n
                });
                for &name in names {
                    columns.entry(name).or_default().push(id);
                }
                Ok(())
            };
            add(
                EvidenceRole::Positive,
                Some(key_bank),
                e.key,
                &["ddl_positive", "ddl_residuals"],
            )?;
            add(
                EvidenceRole::Positive,
                Some(query_bank),
                e.query,
                &["query_positive", "query_residuals"],
            )?;
            for &d in &e.decoys {
                add(
                    EvidenceRole::Negative,
                    Some(key_bank),
                    d,
                    &["decoys", "decoy_residuals"],
                )?;
            }
            add(
                EvidenceRole::Negative,
                Some(key_bank),
                e.key_off,
                &["ddl_off"],
            )?;
            add(
                EvidenceRole::Negative,
                Some(query_bank),
                e.query_off,
                &["query_off"],
            )?;
            add(
                EvidenceRole::Background,
                None,
                e.background,
                &["background"],
            )?;
        }
        let inputs = columns
            .into_iter()
            .map(|(role, history_indices)| {
                let (layer, hook) = match role {
                    "ddl_residuals" | "query_residuals" | "decoy_residuals" => {
                        (*gqa_layer, StageForwardHook::ResidPre)
                    }
                    _ => (op.layer, StageForwardHook::PreMlpNormalized),
                };
                Ok(ForwardOperand {
                    tensor: op
                        .inputs
                        .get(role)
                        .context("missing authored relational tensor name")?
                        .clone(),
                    layer,
                    hook,
                    history_indices,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            inputs
                .iter()
                .map(|i| &i.tensor)
                .collect::<BTreeSet<_>>()
                .len()
                == inputs.len(),
            "duplicate relational output tensor"
        );
        Ok(Some(Self {
            groups,
            predecessors: predecessor.context("no relational endpoint")?.clone(),
            inputs,
            histories,
        }))
    }

    pub fn select(&self, request: &mut StageForwardRequest<'_>) -> Result<()> {
        ensure!(
            &self.predecessors == request.mounted_groups,
            "joint forward requires the exact physical predecessors"
        );
        request.logit_contrasts.clear();
        request.histories.clone_from(&self.histories);
        request.inputs.clone_from(&self.inputs);
        Ok(())
    }

    pub fn read(
        &self,
        op: &PlannedKernel,
        archive: &StageEvidenceArchive,
        dir: &Path,
        source_sha: &str,
        allocation: &RegisterAllocationPlan,
    ) -> Result<SidecarRowMatrices> {
        let mut observations = archive
            .stages
            .iter()
            .filter_map(|s| s.predecessor.relational.get(&op.key));
        let receipt = observations
            .next()
            .context("missing jointly installed physical relational observation")?;
        ensure!(
            observations.next().is_none(),
            "duplicate physical relational observation"
        );
        let banks = self
            .predecessors
            .iter()
            .filter_map(|&g| match allocation.coalesced_groups[g].mount_policy {
                MountPolicy::DynamicBank(b) => Some(b),
                _ => None,
            })
            .collect();
        ensure!(
            receipt.mounted_groups == self.predecessors
                && receipt.installed_substrate_sha256 == source_sha
                && receipt.inputs == self.inputs
                && receipt.histories.len() == self.histories.len()
                && self
                    .histories
                    .iter()
                    .zip(&receipt.histories)
                    .all(|(a, b)| a.same_requested_cursor(b))
                && portia_core::provenance::is_valid_sha256_hex(&receipt.request_sha256),
            "relational readback crosses physical substrate, hook, cursor or submount"
        );
        for h in &receipt.histories {
            h.verify_effective_banks(&banks)?;
        }
        for g in &self.groups {
            let p = &archive
                .stages
                .iter()
                .find(|s| s.receiver_groups.contains(g))
                .context("missing relational peer stage")?
                .predecessor;
            ensure!(
                p.executable_sha256 == receipt.executable_sha256
                    && self.predecessors.is_empty() == p.executable_sha256.is_none(),
                "relational readback disagrees with realized peer precursor"
            );
        }
        let binding = &receipt.sidecar;
        let rel = Path::new(&binding.sidecar_rel_path);
        ensure!(
            rel.components().all(|c| matches!(c, Component::Normal(_))),
            "invalid relational archive path"
        );
        let path = dir.join(rel).canonicalize()?;
        ensure!(
            path.starts_with(dir.canonicalize()?),
            "relational archive escaped capture directory"
        );
        let (_, tensors) = crate::ir::bind_and_verify_activation_sidecar(
            &path,
            Some(&binding.raw_safetensors_sha256),
            Some(&binding.logical_capture_sha256),
        )?;
        ensure!(
            tensors.len() == self.inputs.len()
                && self.inputs.iter().all(|i| tensors
                    .get(&i.tensor)
                    .is_some_and(|r| r.len() == i.history_indices.len())),
            "relational capture does not match declared hook dimensions"
        );
        Ok(tensors)
    }
}

fn only_bank(banks: &BTreeSet<CartridgeBank>) -> Result<CartridgeBank> {
    ensure!(
        banks.len() == 1,
        "relational channels must name one physical bank per side"
    );
    Ok(*banks.first().unwrap())
}

pub fn labels(role: EvidenceRole, row: usize, history: &CaptureHistory) -> EvidenceRow {
    EvidenceRow {
        world_id: history.world_id.clone(),
        pack: history.pack.clone(),
        fold: history.fold,
        role,
        row,
    }
}
