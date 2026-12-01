//! Authenticate the immutable public source before binding it into another commission.
//! The physical generator can establish the original request; only that request is
//! visible to the alternative wording functions.
use super::*;
use crate::procedural_sql::{tree::try_operational_tree, BranchNodeCoord, OperationalSqlWorld};
use anyhow::{ensure, Context};
use std::cell::RefCell;

struct CalibrationSources {
    model: OperationalSqlWorld,
    channel: InteractionChannel,
    sources: Vec<Option<(BranchNodeCoord, ScenarioLanguage, String)>>,
}

thread_local! {
    // Sealing and verifying consume a tree's nodes together. Bound memory to a
    // single training world, independent of how many books the process verifies.
    static TRAINING_SOURCES: RefCell<Option<CalibrationSources>> = const { RefCell::new(None) };
}

pub(super) fn calibration(world: &ProceduralSqlWorld, node: &ScenarioBranchNode) -> Result<()> {
    let model = world
        .operational()
        .context("missing physical calibration world")?;
    let channel = node.session.channel;
    TRAINING_SOURCES.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache
            .as_ref()
            .is_none_or(|known| known.model != *model || known.channel != channel)
        {
            // The episode index labels the tree. Actual training interventions, roles
            // and public commissioning literals depend on this model and channel.
            let tree = try_operational_tree(world.clone(), channel, 0)?;
            let sources = tree
                .nodes
                .into_iter()
                .map(|n| {
                    n.scenario.as_ref()?.calibration_exercise?;
                    Some((n.coord, n.language(), n.user_prompt))
                })
                .collect();
            *cache = Some(CalibrationSources {
                model: model.clone(),
                channel,
                sources,
            });
        }
        let (coord, language, source) = cache
            .as_ref()
            .and_then(|c| c.sources.get(node.node_id()))
            .and_then(Option::as_ref)
            .context("no training commission at that coordinate")?;
        ensure!(
            node.coord == *coord && node.language() == *language && node.user_prompt == *source,
            "public calibration source differs from its physical training commission"
        );
        Ok(())
    })
}

pub(super) fn transfer(world: &ProceduralSqlWorld, node: &ScenarioBranchNode) -> Result<()> {
    use crate::procedural_sql::tasks::causal::transfer;
    let Some(DbProjectionOp::Transfer { fixture, case }) =
        world.causal_state().map(|s| s.projection)
    else {
        anyhow::bail!("missing external case");
    };
    let beat = node
        .scenario
        .as_ref()
        .context("missing transfer beat")?
        .beat;
    let source = if node.session.channel.is_subagent() {
        transfer::ipc_request(fixture, case, beat)
    } else {
        transfer::node(
            world,
            beat,
            node.coord,
            &node.session,
            &node.transition.entering,
        )
        .user_prompt
    };
    ensure!(
        node.language() == ScenarioLanguage::English && source == node.user_prompt,
        "public transfer source differs from its case commission"
    );
    Ok(())
}
