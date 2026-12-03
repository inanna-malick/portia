//! Bind deferred SQL readouts to the captured output head and final normalization.
use super::sources::is_orient_trunk;
use crate::cartridge_compile::{
    gpu_fit::{EvidenceFold, EvidenceRow, FitEvidence, MeasuredSqlReadout, VerifiedActivationSidecar},
    CompileCartridgeInputSpec, CompilerWeightGeometrySpec, PipeSlotObligationSpec,
    TokenReadoutContrastSpec,
};
use crate::ir::regalloc::AllocatedWireLeaf;
use crate::numerics::checkpoint::{
    io::{
        inspect_exact_safetensor_matrix_2d_shape, load_exact_safetensor_f64,
        resolve_checkpoint_layout,
    },
    qwen_geometry::{mode_readout_starters, named_readout_rows, QwenCheckpointConfig},
};
use crate::wire::fitting::CompilationMode;
use anyhow::{ensure, Context, Result};
use portia_core::{Mode, TokenId};
use std::collections::BTreeMap;
use std::path::Path;

impl CompilerWeightGeometrySpec {
    fn verify_installed_readouts(&self, installed: &Path) -> Result<BTreeMap<Mode, u32>> {
        let cfg = QwenCheckpointConfig::from_checkpoint_dir(installed)?;
        let layout = resolve_checkpoint_layout(installed, &cfg)?;
        let (shape, raw_norm) =
            load_exact_safetensor_f64(installed, &layout.final_norm_tensor_key)?;
        ensure!(
            shape == [cfg.d_model]
                && self.norm_weight == raw_norm
                && self.rmsnorm_convention == cfg.rmsnorm_convention,
            "captured final normalization differs from installed checkpoint"
        );
        let (vocab, width) =
            inspect_exact_safetensor_matrix_2d_shape(installed, &layout.output_head_tensor_key)?;
        ensure!(
            width == cfg.d_model,
            "installed output head has wrong hidden width"
        );
        let ids: Vec<_> = self
            .named_token_unembeddings
            .keys()
            .filter_map(|name| name.parse::<u32>().ok())
            .collect();
        let starters = mode_readout_starters(installed, vocab)?;
        let actual = named_readout_rows(installed, &layout, &starters, vocab, &ids)?;
        for (name, row) in &self.named_token_unembeddings {
            let mode = Mode::ALL
                .into_iter()
                .find(|mode| mode.as_str() == name.trim() || format!("{mode:?}") == *name);
            let canonical = match mode {
                Some(mode) => mode.as_str(),
                None => name.as_str(),
            };
            ensure!(
                actual.get(canonical) == Some(row),
                "captured W_U row {name:?} differs from installed tokenizer/output head"
            );
        }
        Ok(starters)
    }
}

impl CompileCartridgeInputSpec {
    /// Resolve submitted SQL contrasts only from measured W_U. Recheck lexical row
    /// identity and final RMSNorm against the installed checkpoint when supplied.
    pub fn hydrate_fit_readouts(&mut self, input: &Path, installed: Option<&Path>) -> Result<()> {
        self.hydrate_fit_readouts_for(input, installed, CompilationMode::ReleaseSealed, |_| true)
    }

    /// A source capture can record BPE alternatives without a corresponding physical leaf.
    /// Preserve those original observations while fitting only the supplied receiver inventory.
    pub fn hydrate_fit_readouts_for(
        &mut self, input: &Path, installed: Option<&Path>, mode: CompilationMode, authored: impl Fn(&str) -> bool,
    ) -> Result<()> {
        self.hydrate_fit_readouts_inner(input, installed, mode, authored, None)
    }

    /// Hydrate the SQL readout against the same verified rows that the fitter will consume.
    pub fn hydrate_fit_readouts_with_bound_sidecar(
        &mut self, input: &Path, installed: Option<&Path>, mode: CompilationMode, authored: impl Fn(&str) -> bool,
        snapshot: &VerifiedActivationSidecar,
    ) -> Result<()> {
        self.hydrate_fit_readouts_inner(input, installed, mode, authored, Some(snapshot))
    }

    fn hydrate_fit_readouts_inner(
        &mut self, input: &Path, installed: Option<&Path>, mode: CompilationMode, authored: impl Fn(&str) -> bool,
        snapshot: Option<&VerifiedActivationSidecar>,
    ) -> Result<()> {
        self.fit_evidence.validate_payload_readouts()?;
        if self.compiler_weight_geometry.is_none() {
            ensure!(
                self.fit_evidence.physical_histories.payload_readouts.is_empty() && self.fit_evidence.post_think_readouts.is_empty()
                    && !self
                        .obligations
                        .iter()
                        .flatten()
                        .any(|ob| authored(&ob.obligation_id) && ob.readout_contrast.is_some()),
                "submitted SQL contrasts require captured output-head geometry"
            );
            return Ok(());
        }
        if let Some(snapshot) = snapshot {
            super::sidecar_hydration::hydrate_sql_sidecar_from_snapshot(self, input, snapshot)?;
        } else {
            super::sidecar_hydration::hydrate_sql_sidecar_if_present(self, input)?;
        }
        let geometry = self
            .compiler_weight_geometry
            .as_ref()
            .context("missing SQL readout geometry")?;
        let starters = installed
            .map(|path| geometry.verify_installed_readouts(path))
            .transpose()?;
        let modes = geometry.optional_mode_readouts(geometry.rmsnorm_convention)?;
        for leaf in self.fit_evidence.physical_histories.payload_readouts.keys() {
            let direction = self.fit_evidence.payload_direction(leaf, geometry)?;
            let (stage, _) = self.fit_evidence.sql_stage(leaf)?.context("missing registered payload stage")?;
            let key = stage.to_owned();
            ensure!(self.fit_evidence.measured_readouts.insert(key, MeasuredSqlReadout::from_direction(direction, None)).is_none(),
                "duplicate measured payload readout {leaf}");
        }
        for leaf in self.fit_evidence.post_think_readouts.keys() {
            let contrast = self
                .fit_evidence
                .post_think_readout(leaf)?
                .context("missing registered PostThink contrast")?;
            let direction = geometry.try_token_readout(&contrast)?;
            self.fit_evidence.measured_readouts.insert(
                leaf.clone(),
                MeasuredSqlReadout::from_direction(direction, Some(contrast)),
            );
        }
        for ob in self.obligations.iter().flatten().filter(|ob| authored(&ob.obligation_id)) {
            let readout = if let Some(raw) = &ob.readout_contrast {
                match fit_token_contrast(raw, &self.fit_evidence, &ob.obligation_id)? {
                    Some(contrast) => MeasuredSqlReadout::from_direction(
                        geometry.try_token_readout(&contrast)?, Some(contrast),
                    ),
                    None => {
                        ensure!(mode == CompilationMode::WindTunnelRapid,
                            "{}: no fit-world competitor for measured token contrast", ob.obligation_id);
                        MeasuredSqlReadout::NoFitCompetitor
                    }
                }
            } else if let Some(mode) = ob
                .expected_mode
                .filter(|_| is_orient_trunk(ob.mount.policy()))
            {
                let direction = modes
                    .get(&mode)
                    .with_context(|| {
                        format!(
                            "{}: missing captured {mode:?} mode readout",
                            ob.obligation_id
                        )
                    })?
                    .clone();
                let contrast = starters
                    .as_ref()
                    .map(|ids| -> Result<_> {
                        ensure!(
                            modes.keys().eq(ids.keys()),
                            "incomplete named mode readout cohort for installed tokenizer"
                        );
                        let target = ids
                            .get(&mode)
                            .context("missing installed natural mode starter")?;
                        Ok(TokenReadoutContrastSpec {
                            promote_token_ids: vec![TokenId::new(*target)],
                            suppress_token_ids: modes
                                .keys()
                                .filter(|&other| *other != mode)
                                .map(|other| {
                                    ids.get(other)
                                        .copied()
                                        .map(TokenId::new)
                                        .context("missing installed competing mode starter")
                                })
                                .collect::<Result<_>>()?,
                            suppress_weight: 1.,
                            competitor_by_row: BTreeMap::new(),
                        })
                    })
                    .transpose()?;
                MeasuredSqlReadout::from_direction(direction, contrast)
            } else {
                continue;
            };
            ensure!(
                ob.v_target.is_empty() || matches!(readout, MeasuredSqlReadout::NoFitCompetitor)
                    || readout.direction() == Some(ob.v_target.as_slice()),
                "{}: submitted target disagrees with measured W_U contrast",
                ob.obligation_id
            );
            ensure!(
                self.fit_evidence
                    .measured_readouts
                    .insert(
                        ob.obligation_id.clone(),
                        readout
                    )
                    .is_none(),
                "duplicate SQL readout registration for {}",
                ob.obligation_id
            );
        }
        Ok(())
    }
}

fn fit_token_contrast(
    raw: &TokenReadoutContrastSpec,
    evidence: &FitEvidence,
    key: &str,
) -> Result<Option<TokenReadoutContrastSpec>> {
    let mut contrast = raw.clone();
    if !raw.competitor_by_row.is_empty() {
        let (_, rows) = evidence
            .sql_stage(key)?
            .with_context(|| format!("{key}: observed competitors need registered fit rows"))?;
        for row in raw.competitor_by_row.keys() {
            let mut matching = rows.iter().filter(|r| r.row == *row);
            let fold = matching
                .next()
                .with_context(|| format!("{key}: unregistered competitor row {row}"))?
                .fold;
            ensure!(
                matching.all(|r| r.fold == fold),
                "{key}: competitor row crosses fit/guard folds"
            );
            if fold != EvidenceFold::Fit {
                contrast.competitor_by_row.remove(row);
            }
        }
        if contrast.competitor_by_row.is_empty() {
            return Ok(None);
        }
    }
    Ok(Some(contrast))
}

impl FitEvidence {
    /// Resolve the complete evidence address for a SQL obligation. Compact obligation names
    /// require a single source throughout the plan; an explicitly scoped address is exact.
    pub fn sql_stage(&self, key: &str) -> Result<Option<(&str, &[EvidenceRow])>> {
        let mut candidates = self.stages.iter().filter(|(name, _)| {
            name.as_str() == key
                || (!key.contains('/')
                    && name.rsplit_once('/').is_some_and(|(_, leaf)| leaf == key))
        });
        let first = candidates.next();
        ensure!(
            candidates.next().is_none(),
            "{key}: ambiguous scoped SQL evidence"
        );
        Ok(first.map(|(name, rows)| (name.as_str(), rows.as_slice())))
    }

    pub fn measured_sql_readout(
        &self,
        leaf: &AllocatedWireLeaf,
    ) -> Result<Option<&MeasuredSqlReadout>> {
        let full = self.measured_readouts.get(&leaf.label);
        let local = leaf
            .wire
            .leaf_name
            .as_deref()
            .filter(|key| *key != leaf.label)
            .and_then(|key| self.measured_readouts.get(key));
        ensure!(
            full.is_none() || local.is_none(),
            "{}: ambiguous scoped and short readout",
            leaf.label
        );
        Ok(full.or(local))
    }
}

impl PipeSlotObligationSpec {
    pub(crate) fn for_allocated_leaf<'a>(
        obligations: &'a [Self],
        leaf: &AllocatedWireLeaf,
    ) -> Result<Option<&'a Self>> {
        let mut matches = obligations.iter().filter(|ob| {
            ob.obligation_id == leaf.label
                || Some(ob.obligation_id.as_str()) == leaf.wire.leaf_name.as_deref()
        });
        let first = matches.next();
        ensure!(
            matches.next().is_none(),
            "{}: ambiguous SQL obligation",
            leaf.label
        );
        if let Some(ob) = first {
            ensure!(
                ob.layer.get() == leaf.host_mlp_layer && ob.mount.policy() == leaf.span.mount,
                "{}: measured SQL layer or mount differs from allocated receiver",
                leaf.label
            );
        }
        Ok(first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::EvidenceRole;

    #[test]
    fn compact_competitor_uses_only_fit_rows_from_one_scope() {
        let mut e = FitEvidence::default();
        let labels: Vec<_> = [EvidenceFold::Fit, EvidenceFold::Guard]
            .into_iter()
            .enumerate()
            .map(|(row, fold)| EvidenceRow {
                world_id: row.to_string(),
                pack: "original".into(),
                fold,
                role: EvidenceRole::Positive,
                row,
            })
            .collect();
        let raw = TokenReadoutContrastSpec {
            promote_token_ids: vec![TokenId::new(1)],
            suppress_token_ids: vec![],
            competitor_by_row: [(0, TokenId::new(2)), (1, TokenId::new(3))].into(),
            suppress_weight: 1.0,
        };
        e.stages.insert("read/close".into(), labels.clone());
        assert_eq!(
            fit_token_contrast(&raw, &e, "close")
                .unwrap()
                .unwrap()
                .competitor_by_row,
            [(0, TokenId::new(2))].into()
        );
        e.stages.insert("write/close".into(), labels);
        assert!(fit_token_contrast(&raw, &e, "close")
            .unwrap_err()
            .to_string()
            .contains("ambiguous"));
        assert!(fit_token_contrast(&raw, &e, "read/close").is_ok());
    }
}
