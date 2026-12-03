//! Recompute preregistered guard gates from native grades and same-cursor, installed-control measurements.
use anyhow::{ensure, Context, Result};
use portia_arch::{bpe_encoder::HfPlainBpeEncoder, wire::placement::OrganRole};
use portia_core::{
    domain::epistemic::CognitiveHabit, CheckpointCompatibilityKey, LayerHookPoint, Mode,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Registration {
    pub schema: String,
    pub checkpoint_compatibility: CheckpointCompatibilityKey,
    pub checkpoint_revision: String,
    pub worlds_sha256: String,
    pub hook: LayerHookPoint,
    pub stages: BTreeMap<String, RegisteredStage>,
}

#[derive(Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Target {
    Mode { mode: Mode, first_token_id: u32 },
    Habit { habit: CognitiveHabit },
    Token { token_id: u32 },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RegisteredStage {
    pub fit_stage_key: String,
    pub role: OrganRole,
    targets: BTreeSet<Target>,
    min_mean_signed_gain: f64,
    max_background_drift: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GuardWorld {
    background: Control,
    trials: Vec<Trial>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    cursor_sha256: String,
    stock: f64,
    installed: f64,
    stock_outcome: String,
    installed_outcome: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    cursor_sha256: String,
    target: Target,
    stock_margin: f64,
    installed_margin: f64,
    sham_margin: f64,
    ablated_margin: f64,
    grade: Grade,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Grade {
    Mode {
        grammar_sha256: String,
        allowed: BTreeSet<Mode>,
        stock: Mode,
        installed: Mode,
    },
    Habit {
        scorer_sha256: String,
        stock_pass: bool,
        installed_pass: bool,
    },
    Token {
        stock: u32,
        installed: u32,
    },
}

fn hash(value: &str) -> bool {
    portia_core::provenance::is_valid_sha256_hex(value)
}

impl RegisteredStage {
    pub fn verify(
        &self,
        rows: &BTreeMap<String, GuardWorld>,
        tokenizer: &HfPlainBpeEncoder,
        vocab: usize,
    ) -> Result<()> {
        ensure!(
            !self.targets.is_empty()
                && self.min_mean_signed_gain.is_finite()
                && self.min_mean_signed_gain > 0.
                && self.max_background_drift.is_finite()
                && self.max_background_drift >= 0.,
            "missing targets or invalid preregistered placement thresholds"
        );
        for target in &self.targets {
            if let Target::Mode {
                mode,
                first_token_id,
            } = target
            {
                let label = format!(" {}", mode.as_str());
                let header_suffix = format!("{label}]");
                let bracket = tokenizer.encode_checkpoint_wire("]")?;
                let [close] = bracket.as_slice() else {
                    anyhow::bail!("source checkpoint does not have a single closing-bracket BPE");
                };
                let expected = [*first_token_id, *close];
                ensure!(
                    first_token_id != close
                        && expected.iter().all(|&id| (id as usize) < vocab)
                        && tokenizer.encode_checkpoint_wire(&label)? == [*first_token_id]
                        && tokenizer.encode_checkpoint_wire(&header_suffix)? == expected
                        && tokenizer.decode_checkpoint_wire(&expected)? == header_suffix,
                    "registered mode token must match the source checkpoint as one BPE followed by a separate bracket"
                );
            }
        }
        let mut gain = BTreeMap::<&Target, (f64, usize)>::new();
        let mut cursors = BTreeSet::new();
        for sample in rows.values() {
            let b = &sample.background;
            let drift = (b.installed - b.stock).abs();
            ensure!(
                hash(&b.cursor_sha256)
                    && cursors.insert(&b.cursor_sha256)
                    && drift.is_finite()
                    && drift <= self.max_background_drift
                    && !b.stock_outcome.is_empty()
                    && b.stock_outcome == b.installed_outcome,
                "background behavior or margin changed"
            );
            let targets: BTreeSet<_> = sample.trials.iter().map(|trial| &trial.target).collect();
            ensure!(
                targets.len() == sample.trials.len()
                    && targets.iter().copied().eq(self.targets.iter()),
                "missing or duplicate registered target at a guard world"
            );
            for trial in &sample.trials {
                ensure!(
                    hash(&trial.cursor_sha256) && cursors.insert(&trial.cursor_sha256),
                    "physical guard reused a branch cursor"
                );
                let (before, after) = match (&trial.target, &trial.grade) {
                    (
                        Target::Mode { mode, .. },
                        Grade::Mode {
                            grammar_sha256,
                            allowed,
                            stock,
                            installed,
                        },
                    ) => {
                        ensure!(
                            hash(grammar_sha256)
                                && [mode, stock, installed]
                                    .into_iter()
                                    .all(|m| allowed.contains(m)),
                            "completed mode outside the archived pre-action grammar"
                        );
                        (mode == stock, mode == installed)
                    }
                    (
                        Target::Habit { .. },
                        Grade::Habit {
                            scorer_sha256,
                            stock_pass,
                            installed_pass,
                        },
                    ) if hash(scorer_sha256) => (*stock_pass, *installed_pass),
                    (Target::Token { token_id }, Grade::Token { stock, installed }) => {
                        ensure!(
                            [token_id, stock, installed]
                                .into_iter()
                                .all(|id| (*id as usize) < vocab),
                            "guard grade references a token outside the checkpoint vocabulary"
                        );
                        (stock == token_id, installed == token_id)
                    }
                    _ => anyhow::bail!("guard grade does not establish the registered target"),
                };
                ensure!(
                    !before || after,
                    "physical intervention regressed a passed guard"
                );
                let delta = trial.installed_margin - trial.stock_margin;
                let sham = (trial.sham_margin - trial.stock_margin).abs();
                let ablated = (trial.ablated_margin - trial.stock_margin).max(0.);
                ensure!(
                    [
                        trial.stock_margin,
                        trial.sham_margin,
                        trial.ablated_margin,
                        trial.installed_margin,
                        delta,
                        sham,
                        ablated
                    ]
                    .iter()
                    .all(|v| v.is_finite()),
                    "nonfinite placement measurement"
                );
                let score = gain.entry(&trial.target).or_default();
                score.0 += delta - sham.max(ablated) - drift;
                score.1 += usize::from(!before && after);
            }
        }
        for target in &self.targets {
            let (sum, repairs) = gain.get(target).context("unobserved target")?;
            ensure!(sum.is_finite() && *sum / rows.len() as f64 >= self.min_mean_signed_gain && *repairs > 0,
                "physical candidate lacks a completed repair or registered net benefit over controls");
        }
        Ok(())
    }
}
