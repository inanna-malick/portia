//! Closed public commission forms for the nursery's auxiliary task families.
//! Each form binds values only from the displayed request, including on a fork.
use super::*;
use crate::procedural_sql::ScenarioControl;
use anyhow::{bail, Result};

/// Bind the displayed fields in one complete authored source. Delimiters are literal
/// sections of the public authoring template; the final delimiter anchors its suffix.
fn fields<'a, const N: usize>(source: &'a str, template: &str) -> Option<[&'a str; N]> {
    let mut literals = template.split("{}");
    let mut rest = source.strip_prefix(literals.next()?)?;
    let mut values = [""; N];
    for (i, value) in values.iter_mut().enumerate() {
        let delimiter = literals.next()?;
        if i + 1 == N {
            *value = rest.strip_suffix(delimiter)?;
            rest = "";
        } else {
            let (field, suffix) = rest.split_once(delimiter)?;
            *value = field;
            rest = suffix;
        }
        if value.is_empty() {
            return None;
        }
    }
    (rest.is_empty() && literals.next().is_none()).then_some(values)
}

// Bind only an exact authoring form. Every alternative is a complete operator request.
macro_rules! forms {
    ($source:expr, [$($original:literal),+], [$($field:ident),*], [$($body:literal),+ $(,)?] $(, $ipc:expr, [$($directive:literal),+ $(,)?])?) => {
        if let Some([$($field),*]) = [$($original),+].iter().find_map(|p| super::fields($source, p)) {
            $(if $ipc { return Some(vec![$source.to_owned(), $(format!($directive)),+]); })?
            return Some(vec![$source.to_owned(), $(format!($body)),+]);
        }
    };
}

mod calibration;
mod controls;
mod custody;
mod directory;
mod transfer;

pub(super) fn variants(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
) -> Result<Option<Vec<String>>> {
    let Some(turn) = &node.scenario else {
        return Ok(None);
    };
    let source = node.user_prompt.as_str();
    let ipc = node.session.channel.is_subagent();
    if matches!(
        world.causal_state().map(|s| s.projection),
        Some(DbProjectionOp::Transfer { .. })
    ) {
        custody::transfer(world, node)?;
        return transfer::catalog(source, ipc)
            .map(Some)
            .ok_or_else(|| anyhow::anyhow!("unknown public transfer request {source:?}"));
    }
    if turn.calibration_exercise.is_some() {
        if world.partition() != WorldPartition::CalibrationTrain {
            bail!("calibration commission outside training partition");
        }
        custody::calibration(world, node)?;
        return calibration::forms(source, ipc)
            .or_else(|| directory::rename(source, ipc))
            .or_else(|| directory::greeting(node.language(), source))
            .map(Some)
            .ok_or_else(|| anyhow::anyhow!("unknown public calibration request {source:?}"));
    }
    let Some(model) = world.operational() else {
        return Ok(None);
    };
    let Some(control) = model.control_script() else {
        return Ok(None);
    };
    if control == ScenarioControl::AudienceClaimSupport
        || (turn.beat == StoryBeat::Opening && control != ScenarioControl::ContextSwitchHygiene)
    {
        return Ok(None);
    }
    controls::variants(world, node, control)
}

#[cfg(test)]
mod tests;
