//! Pair a semantic correction with the actual sampled token at its installed receiver.
use super::{EvidenceFold, EvidenceRole, FitEvidence};
use crate::cartridge_compile::CompilerWeightGeometrySpec;
use crate::ir::regalloc::AllocatedWireLeaf;
use anyhow::{ensure, Context, Result};
use portia_core::{CartridgeBank, Mode, TokenId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadCorrectionDuty {
    Read,
    Write,
    AskClose,
    ResultClose,
    AbstainClose,
    PlanClose(Mode),
}

impl PayloadCorrectionDuty {
    pub const PAYLOAD: [Self; 5] = [Self::Read, Self::Write, Self::AskClose, Self::ResultClose, Self::AbstainClose];

    pub const fn mode(self) -> Mode {
        match self {
            Self::Read => Mode::Read,
            Self::Write => Mode::Write,
            Self::AskClose => Mode::Ask,
            Self::ResultClose => Mode::Result,
            Self::AbstainClose => Mode::Abstain,
            Self::PlanClose(mode) => mode,
        }
    }

    pub const fn bank(self) -> CartridgeBank {
        match self {
            Self::Read => CartridgeBank::ModePayload(Mode::Read),
            Self::Write => CartridgeBank::ModePayload(Mode::Write),
            Self::AskClose => CartridgeBank::ModePayload(Mode::Ask),
            Self::ResultClose => CartridgeBank::ModePayload(Mode::Result),
            Self::AbstainClose => CartridgeBank::ModePayload(Mode::Abstain),
            Self::PlanClose(mode) => CartridgeBank::ModePlan(mode),
        }
    }

    pub const fn leaf_name(self) -> &'static str {
        match self {
            Self::Read => "payload_read_correction",
            Self::Write => "payload_write_correction",
            Self::AskClose => "payload_ask_warranted_close",
            Self::ResultClose => "payload_result_warranted_close",
            Self::AbstainClose => "payload_abstain_warranted_close",
            Self::PlanClose(Mode::Probe) => "plan_probe_warranted_close",
            Self::PlanClose(Mode::Read) => "plan_read_warranted_close",
            Self::PlanClose(Mode::Ask) => "plan_ask_warranted_close",
            Self::PlanClose(Mode::Write) => "plan_write_warranted_close",
            Self::PlanClose(Mode::Result) => "plan_result_warranted_close",
            Self::PlanClose(Mode::Abstain) => "plan_abstain_warranted_close",
        }
    }

    pub fn from_leaf_name(name: &str) -> Option<Self> {
        Self::PAYLOAD.into_iter().chain(Mode::ALL.into_iter().map(Self::PlanClose))
            .find(|duty| duty.leaf_name() == name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadTokenPair {
    pub preferred: TokenId,
    pub sampled: TokenId,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PayloadForkSource {
    pub report_sha256: String,
    pub bank_sha256: String,
    pub transcript_sha256: String,
    pub pre_action_sqlite_sha256: String,
    pub tree_id: String,
    pub node_id: usize,
    pub turn_index: usize,
    pub mode: Mode,
    pub property: String,
    pub payload_token_index: usize,
    pub payload_byte_offset: usize,
    pub observed_sql_sha256: String,
    pub reference_sql_sha256: String,
    pub grammar_sha256: String,
    pub mask_sha256: String,
    pub allowed_tokens: usize,
    pub pair: PayloadTokenPair,
}

impl FitEvidence {
    /// Resolve historical compact registrations through the same unique SQL stage as their tapes.
    pub(crate) fn payload_pairs_for_wire(&self, wire: &AllocatedWireLeaf) -> Result<Option<&BTreeMap<usize, BTreeSet<PayloadTokenPair>>>> {
        let registered = &self.physical_histories.payload_readouts;
        let scoped = registered.get(&wire.label);
        let Some(local) = wire.wire.leaf_name.as_deref().filter(|&name| name != wire.label) else { return Ok(scoped) };
        let Some(compact) = registered.get(local) else { return Ok(scoped) };
        ensure!(scoped.is_none(), "{}: duplicate compact and scoped payload comparisons", wire.label);
        let (stage, _) = self.sql_stage(local)?.context("compact payload comparisons lack a registered SQL stage")?;
        Ok((stage == local || stage == wire.label).then_some(compact))
    }

    pub(crate) fn payload_guard_omission(&self, wire: &AllocatedWireLeaf, rows: &super::FitSelectors) -> Result<Option<crate::wire::fitting::FitOmission>> {
        use crate::wire::fitting::FitOmission;
        if wire.wire.leaf_name.as_deref().and_then(PayloadCorrectionDuty::from_leaf_name).is_none() { return Ok(None); }
        Ok(if self.payload_pairs_for_wire(wire)?.is_none() { Some(FitOmission::MissingMeasurements) }
        else if self.physical_histories.acquisition.is_none() { Some(FitOmission::UpstreamUnavailable) }
        else if rows.guard_positive.is_empty() { Some(FitOmission::NoGuardPositive) }
        else if rows.guard_negative.is_empty() { Some(FitOmission::NoGuardNegative) }
        else { None })
    }

    pub(crate) fn validate_payload_readouts(&self) -> Result<()> {
        let physical = &self.physical_histories;
        ensure!(physical.payload_readouts.is_empty() || physical.acquisition.is_some(),
            "payload correction requires authenticated acquisition weights: supply the original stock checkpoint or exact mounted source manifest");
        if let Some(source) = &physical.acquisition {
            ensure!(Some(source.substrate_sha256()) == self.installed_substrate_sha256.as_deref(),
                "original acquisition substrate differs from the capture geometry");
        }
        let mut claimed = BTreeSet::new();
        let mut receivers = BTreeSet::new();
        for (key, readouts) in &physical.payload_readouts {
            let (stage, rows) = self.sql_stage(key)?.with_context(|| format!("{key}: payload readout has no registered rows"))?;
            let duty = PayloadCorrectionDuty::from_leaf_name(stage.rsplit('/').next().unwrap_or(stage)).context("unknown payload correction receiver")?;
            ensure!(receivers.insert(stage), "{stage}: multiple payload registrations for one receiver");
            let origins = physical.rows.get(stage).with_context(|| format!("{stage}: payload readout has no physical tape assignments"))?;
            ensure!(!readouts.is_empty() && rows.len() == origins.len(), "{key}: missing or misaligned payload evidence");
            let mut positive = BTreeSet::new();
            let mut seen = BTreeSet::new();
            let mut world_folds = BTreeMap::new();
            for (row, origin) in rows.iter().zip(origins) {
                let id = origin.context("payload correction requires an unbroken physical history")?;
                let h = physical.tapes.get(id).context("payload history index out of range")?;
                if let Some(source) = &physical.acquisition { source.verify_history(h)?; }
                ensure!(h.intervention.is_none() && h.role == row.role && h.fold == row.fold && h.pack == row.pack && h.world_id == row.world_id,
                    "{key}: mismatched physical world, fold, intervention or role");
                ensure!(world_folds.insert(&h.world_id, (h.fold, &h.pack)).is_none_or(|v| v == (h.fold, &h.pack)),
                    "{key}: repeated world across packs or folds");
                ensure!(h.spans.last().is_some_and(|s| s.requested_bank == duty.bank() && !s.token_ids.is_empty()),
                    "{key}: source is outside the registered receiver bank");
                ensure!(seen.insert((&h.world_id, &h.spans)), "{key}: repeated or conflicting supervision at one physical cursor");
                if row.role != EvidenceRole::Positive { continue; }
                positive.insert(id);
                let pairs = readouts.get(&id).context("missing token comparison at a positive payload cursor")?;
                let sources = physical.payload_forks.get(&id).context("missing rollout fork source")?;
                ensure!(!pairs.is_empty() && !sources.is_empty() && sources.iter().map(|s| s.pair).collect::<BTreeSet<_>>() == *pairs,
                    "{key}: registered pairs differ from witnessed alternatives");
                for source in sources {
                    ensure!(source.pair.preferred != source.pair.sampled
                        && duty.mode() == source.mode
                        && !source.tree_id.is_empty() && !source.property.is_empty() && source.allowed_tokens >= 2
                        && source.observed_sql_sha256 != source.reference_sql_sha256
                        && [&source.report_sha256, &source.bank_sha256, &source.transcript_sha256, &source.pre_action_sqlite_sha256,
                            &source.observed_sql_sha256, &source.reference_sql_sha256, &source.grammar_sha256, &source.mask_sha256]
                            .into_iter().all(|s| portia_core::provenance::is_valid_sha256_hex(s))
                        && physical.rollout_reports.get(&source.report_sha256) == Some(&source.bank_sha256),
                        "{key}: unauthenticated or contradictory payload fork");
                }
                ensure!(claimed.insert(id), "{stage}: payload fork already claimed by another receiver");
            }
            ensure!(positive.into_iter().eq(readouts.keys().copied()), "{key}: comparison outside a positive tape");
        }
        ensure!(claimed.into_iter().eq(physical.payload_forks.keys().copied()), "unreferenced payload fork");
        Ok(())
    }

    /// Each physical world contributes equal total mass, independently of the number of clips
    /// or reports. A guard token never participates in selecting the signed output direction.
    pub(crate) fn payload_direction(
        &self, key: &str, geometry: &CompilerWeightGeometrySpec,
    ) -> Result<Option<Vec<f64>>> {
        let histories = &self.physical_histories;
        let mut by_world = BTreeMap::<&str, Vec<&BTreeSet<PayloadTokenPair>>>::new();
        for (&tape, pairs) in &histories.payload_readouts[key] {
            let h = histories.tapes.get(tape).context("payload tape out of range")?;
            if h.fold == EvidenceFold::Fit {
                by_world.entry(&h.world_id).or_default().push(pairs);
            }
        }
        let mut direction = vec![0.; geometry.norm_weight.len()];
        for cursors in by_world.values() {
            for &pairs in cursors {
                let weight = (cursors.len() as f64 * pairs.len() as f64).recip();
                for pair in pairs {
                    let contrast = crate::cartridge_compile::TokenReadoutContrastSpec {
                        promote_token_ids: vec![pair.preferred], suppress_token_ids: vec![pair.sampled],
                        competitor_by_row: BTreeMap::new(), suppress_weight: 1.,
                    };
                    let Some(axis) = geometry.try_token_readout(&contrast)? else {return Ok(None)};
                    for (sum, v) in direction.iter_mut().zip(axis) { *sum += weight * v; }
                }
            }
        }
        let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        ensure!(norm.is_finite(), "{key}: nonfinite paired readout");
        Ok((norm > f64::EPSILON * by_world.len() as f64).then(|| {
            for v in &mut direction { *v /= norm; }
            direction
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge_compile::gpu_fit::EvidenceRow;
    use crate::lowering::{CaptureBankSpan, CaptureHistory};

    fn measured() -> FitEvidence {
        let mut evidence = FitEvidence::default();
        let key = PayloadCorrectionDuty::Read.leaf_name();
        evidence.installed_substrate_sha256 = Some("e".repeat(64));
        evidence.physical_histories.acquisition = Some(super::super::AcquisitionMount::stock("e".repeat(64)).unwrap());
        let h = &mut evidence.physical_histories;
        let sha = |c:char| c.to_string().repeat(64);
        h.rollout_reports.insert(sha('a'),sha('b'));
        for (i, (fold, pref, sampled)) in [(EvidenceFold::Fit,1,2), (EvidenceFold::Guard,3,4)].into_iter().enumerate() {
            let pair = PayloadTokenPair { preferred:TokenId::new(pref), sampled:TokenId::new(sampled) };
            let history = CaptureHistory {
                intervention:None, world_id:format!("world-{i}"), pack:"journal".into(), fold, role: EvidenceRole::Positive,
                spans:vec![CaptureBankSpan { requested_bank:PayloadCorrectionDuty::Read.bank(), bank:CartridgeBank::Base, token_ids:vec![9] }],
            };
            evidence.stages.entry(key.into()).or_default().push(EvidenceRow::from_history(i,&history));
            h.rows.entry(key.into()).or_default().push(Some(i));
            h.tapes.push(history);
            h.payload_readouts.entry(key.into()).or_default().insert(i,[pair].into());
            h.payload_forks.insert(i,[PayloadForkSource {
                report_sha256:sha('a'), bank_sha256:sha('b'), transcript_sha256:sha('c'), pre_action_sqlite_sha256:sha('d'),
                tree_id:format!("tree-{i}"), node_id:0, turn_index:0, mode:Mode::Read, property:"relation".into(),
                payload_token_index:1, payload_byte_offset:6, observed_sql_sha256:sha('1'), reference_sql_sha256:sha('2'),
                grammar_sha256:sha('3'), mask_sha256:sha('4'), allowed_tokens:2, pair,
            }].into());
        }
        evidence
    }

    #[test]
    fn fitted_payload_direction_excludes_the_guard_token_pair() -> Result<()> {
        let evidence = measured();
        evidence.validate_payload_readouts()?;
        let geometry = CompilerWeightGeometrySpec {
            norm_weight:vec![0.,0.],
            named_token_unembeddings:[("1".into(),vec![1.,0.]),("2".into(),vec![0.,0.])].into(),
            ..Default::default()
        };
        assert_eq!(evidence.payload_direction(PayloadCorrectionDuty::Read.leaf_name(),&geometry)?,Some(vec![1.,0.]));
        Ok(())
    }

    #[test]
    fn payload_readout_resolves_the_unique_scoped_stage_for_existing_and_new_captures() -> Result<()> {
        let mut evidence = measured();
        let local = PayloadCorrectionDuty::Read.leaf_name();
        let full = format!("portia_sql_Sub1B/{local}");
        let rows = evidence.stages.remove(local).unwrap();
        let tapes = evidence.physical_histories.rows.remove(local).unwrap();
        evidence.stages.insert(full.clone(), rows.clone());
        evidence.physical_histories.rows.insert(full.clone(), tapes);
        evidence.validate_payload_readouts()?;
        let second = format!("another_scope/{local}");
        evidence.stages.insert(second.clone(), rows);
        assert!(evidence.validate_payload_readouts().unwrap_err().to_string().contains("ambiguous"));
        evidence.stages.remove(&second);
        let pairs = evidence.physical_histories.payload_readouts.remove(local).unwrap();
        evidence.physical_histories.payload_readouts.insert(full, pairs.clone());
        evidence.validate_payload_readouts()?;
        evidence.physical_histories.payload_readouts.insert(local.into(), pairs);
        assert!(evidence.validate_payload_readouts().is_err());
        Ok(())
    }

    #[test]
    fn substituted_payload_pair_and_cross_fold_tape_are_rejected() {
        let mut wrong = measured();
        wrong.physical_histories.payload_forks.get_mut(&1).unwrap().clear();
        assert!(wrong.validate_payload_readouts().is_err());
        let mut crossed = measured();
        crossed.physical_histories.tapes[1].world_id = "world-0".into();
        crossed.stages.get_mut(PayloadCorrectionDuty::Read.leaf_name()).unwrap()[1].world_id = "world-0".into();
        assert!(crossed.validate_payload_readouts().is_err());
    }
}
