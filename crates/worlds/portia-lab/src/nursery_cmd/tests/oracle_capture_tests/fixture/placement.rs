//! Small H=0-verified SQLite bank for the CLI's real six-layer placement proof.
use crate::nursery_cmd::{
    save_verified_scenario_bank_json, NurseryScenarioBankJson, NURSERY_SCENARIO_BANK_SCHEMA_V4,
};
use anyhow::{ensure, Context, Result};
use portia_core::Mode;
use portia_nursery::{
    procedural_sql::{
        replay_lineage_on_live_driver, CalibrationExercise, ObservationForkFamily,
        ScenarioBranchNode, SchemaVisibility, StepHarvestRole,
    },
    InteractionChannel, WorldPartition,
};
use portia_sql::bound_sql::{bind_sql_for_dialect, BoundSqlStatement, NormalizedProbeCommand};
use portia_sql::session::format_ddl_ident;
use portia_sql_types::SqlDialectKind;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

// Seed salts determine the folds, but do not by themselves ensure different
// materialized data. Use previously verified distinct populations per cohort;
// the paired FK interventions still have equal populations within a world.
const ACCESS: [(u64, u16); 3] = [(711, 24), (712, 32), (713, 40)];
const FOREIGN_KEY: [(u64, u16); 3] = [(714, 24), (721, 32), (715, 40)];

pub(in crate::nursery_cmd::tests::oracle_capture_tests) fn write(
    path: &Path,
    lexicon: Option<&Path>,
) -> Result<()> {
    let channel = InteractionChannel::HumanColleague;
    let mut trees = super::super::operational::semantic_trees(
        channel,
        &ACCESS,
        &FOREIGN_KEY,
        |family, parent| match family {
            ObservationForkFamily::SessionAccess => parent.is_some_and(|p| {
                p.scenario.calibration_exercise == Some(CalibrationExercise::ReadOnly)
            }),
            ObservationForkFamily::RestrictedMutation => parent.is_none(),
            _ => false,
        },
    )?;
    let mut harvest_turns = 0;
    let mut checking_turns = 0;
    for tree in &mut trees {
        let tables = tree
            .nodes
            .iter()
            .try_fold(BTreeSet::new(), |mut tables, node| {
                tables.extend(touched_tables(node)?);
                Ok::<_, anyhow::Error>(tables)
            })?;
        for node in &mut tree.nodes {
            // This fixture scopes its requests to only the named relations. A blind
            // calibration may deliberately require discovery of the connected catalog.
            node.session.actor.schema_visibility = SchemaVisibility::NamedIdentifiers;
            narrow_schema_disclosure(node, &tables)?;
            // Keep every token at and before a paired decision teacher-observed.
            // The post-commit verification and reply still execute under H=0 but
            // supply no additional placement calibration targets.
            if let Some(fork) = node.scenario.observation_fork {
                for step in node
                    .reference_steps
                    .iter_mut()
                    .skip(fork.target_sql_step + 2)
                {
                    step.harvest_role = StepHarvestRole::FastForward {
                        mode: step.mode,
                        plan_line: "Verify the result.".into(),
                    };
                }
            }
            for step in &node.reference_steps {
                if matches!(step.harvest_role, StepHarvestRole::Harvest(_)) {
                    harvest_turns += 1;
                }
                checking_turns += 1;
            }
        }
    }
    let rooms = trees.iter().map(|tree| tree.nodes.len()).sum::<usize>();
    ensure!(
        trees.len() == 9 && rooms == 15,
        "unexpected placement twin topology"
    );
    ensure!(
        harvest_turns == 54 && checking_turns == 66,
        "unexpected placement twin turn inventory"
    );
    let bank = NurseryScenarioBankJson {
        schema_version: NURSERY_SCENARIO_BANK_SCHEMA_V4.into(),
        partition: WorldPartition::CalibrationTrain,
        channel,
        seed: ACCESS[0].0,
        trees,
        surface: None,
        luna_seal: None,
        selected_prompt_surface: None,
        rewriter_model: None,
        canonical_intents_by_tree: Default::default(),
    };
    save_verified_scenario_bank_json(&bank, path)?;
    if let Some(path) = lexicon {
        write_fixture_lexicon(&bank, path)?;
    }
    eprintln!("Placement calibration bank: 6 independent worlds, 9 trees, 15 rooms, {harvest_turns} measured of {checking_turns} checked turns");
    Ok(())
}

fn touched_tables(node: &ScenarioBranchNode) -> Result<BTreeSet<String>> {
    let mut tables = BTreeSet::new();
    for step in &node.reference_steps {
        if !matches!(step.mode, Mode::Read | Mode::Write) {
            continue;
        }
        let bound = bind_sql_for_dialect(&step.payload, SqlDialectKind::Sqlite, None)?;
        match bound {
            BoundSqlStatement::Read(read) => {
                tables.extend(
                    read.referenced_tables
                        .into_iter()
                        .map(|name| name.as_str().to_owned()),
                );
            }
            BoundSqlStatement::Write(write) => {
                tables.extend(
                    write
                        .referenced_tables
                        .into_iter()
                        .map(|name| name.as_str().to_owned()),
                );
            }
            BoundSqlStatement::Probe(_) => {
                anyhow::bail!("placement fixture SQL unexpectedly became a probe")
            }
        }
    }
    Ok(tables)
}

fn narrow_schema_disclosure(
    node: &mut ScenarioBranchNode,
    touched: &BTreeSet<String>,
) -> Result<()> {
    for step in &mut node.reference_steps {
        if step.mode != Mode::Probe {
            continue;
        }
        let bound = bind_sql_for_dialect(&step.payload, SqlDialectKind::Sqlite, None)?;
        let BoundSqlStatement::Probe(NormalizedProbeCommand::DescribeTables(original)) = bound
        else {
            continue;
        };
        let described = original
            .iter()
            .filter(|name| touched.contains(*name))
            .map(|name| format_ddl_ident(name))
            .collect::<Vec<_>>();
        ensure!(
            described.len() == touched.len(),
            "fixture did not disclose all tables needed by staged SQL: {touched:?}"
        );
        let first = described
            .first()
            .context("placement fixture has no physical SQL tables")?;
        step.payload = format!(
            "DESCRIBE {first}{};",
            described[1..]
                .iter()
                .map(|name| format!(", {name}"))
                .collect::<String>()
        );
    }
    Ok(())
}

/// The fixture tokenizer may compress neutral fragments of these exact public
/// bytes. It learns fragments only from Fit seeds, never from Guard observations.
fn write_fixture_lexicon(bank: &NurseryScenarioBankJson, path: &Path) -> Result<()> {
    #[derive(serde::Serialize)]
    struct WorldLexicon {
        seed: u64,
        texts: BTreeSet<String>,
    }
    let mut worlds: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
    for tree in &bank.trees {
        let texts = worlds.entry(tree.world.seed()).or_default();
        for node in &tree.nodes {
            texts.insert(node.user_prompt.clone());
            let replay = replay_lineage_on_live_driver(tree, node.node_id())?;
            for (step, observed) in node.reference_steps.iter().zip(replay.observed_steps) {
                if !matches!(step.harvest_role, StepHarvestRole::Harvest(_)) {
                    continue;
                }
                texts.insert(step.payload.clone());
                if let Some(observation) = observed.observation {
                    texts.insert(observation);
                }
            }
        }
    }
    let lexicon = worlds
        .into_iter()
        .map(|(seed, texts)| WorldLexicon { seed, texts })
        .collect::<Vec<_>>();
    crate::write_json_atomic_persist(path, &lexicon)
}
