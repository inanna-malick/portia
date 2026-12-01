//! Alternative public requests. A frame names the business scope or condition and
//! the question states what the colleague wants. Both are independently authored.

use super::*;
use crate::procedural_sql::OperationalSqlWorld;
use anyhow::{ensure, Context, Result};

mod billing;
mod cohorts;
mod governance;
mod logistics;
mod receiving;
mod workspace;

// Each format string is an entire delegation, binding its public domain operands.
macro_rules! directives {
    ($($body:literal),+ $(,)?) => { vec![$(format!($body)),+] };
}
pub(super) use directives;

fn bodies(scopes: [String; 2], questions: [String; 3]) -> Vec<String> {
    scopes
        .into_iter()
        .flat_map(|scope| {
            questions
                .iter()
                .map(move |question| format!("{} {question}", scope.trim_end()))
        })
        .collect()
}

/// Return the immutable localized source followed by equivalent authored bodies.
/// The caller supplies the original public prompt even while verifying a stored rewrite.
pub fn operational_commission_variants(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    address: Option<crate::procedural_sql::AddressForm>,
) -> Result<Vec<String>> {
    if let Some(variants) = super::auxiliary::variants(world, node)? {
        return Ok(variants);
    }
    let model = world
        .operational()
        .context("missing operational commission world")?;
    let beat = node
        .scenario
        .as_ref()
        .context("missing operational commission turn")?
        .beat;
    let l = node.language();
    let channel = node.session.channel;
    let ipc = channel.is_subagent();
    ensure!(
        !ipc || l == ScenarioLanguage::English,
        "IPC commissions require English"
    );
    // Derive the baseline from the same domain node as the evaluation tree.
    // Persisted source and canonical_spec can otherwise corroborate the same wrong date.
    let authority = crate::procedural_sql::tree::operational::domain_node(
        world,
        beat,
        node.coord,
        &node.session,
        &node.transition.entering,
    );
    let plain = render_operational_request(
        world,
        &authority,
        channel,
        l,
        OperationalPromptFlavor::Plain,
    )
    .context("unrecognized public commission")?
    .user_prompt;
    let mut shifted = plain.clone();
    super::apply_shift_handoff(&mut shifted, model, beat, l);
    let include_handoff = !ipc && shifted != plain && shifted == node.user_prompt;
    ensure!(
        node.user_prompt == plain
            || include_handoff
            || (l == ScenarioLanguage::English && authority.user_prompt == node.user_prompt),
        "public source differs from the declared domain commission"
    );
    let mut result = vec![node.user_prompt.clone()];
    let alternatives = match model.state.projection {
        DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } => {
            logistics::variants(model, beat, l, channel)
        }
        DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. } => {
            billing::variants(model, beat, l, channel)
        }
        DbProjectionOp::Cohort { .. } | DbProjectionOp::CohortRollup { .. } => {
            cohorts::variants(model, beat, l, channel)
        }
        DbProjectionOp::Rollup { .. }
        | DbProjectionOp::Workspace { .. }
        | DbProjectionOp::WorkspaceDirectory { .. } => {
            governance::variants(model, beat, l, channel, address)
        }
        DbProjectionOp::Transfer { .. } => anyhow::bail!("missing external commission"),
    };
    for mut body in alternatives {
        if include_handoff {
            super::apply_shift_handoff(&mut body, model, beat, l);
        }
        if !result.contains(&body) {
            result.push(body);
        }
    }
    Ok(result)
}
