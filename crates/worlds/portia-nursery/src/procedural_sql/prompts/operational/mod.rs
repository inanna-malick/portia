//! Render a public operational request independently of evidence hidden in its oracle.

use crate::procedural_sql::schema::causal::{domains, tracers::Tracer};
use crate::procedural_sql::ReceiptEvidence;
use crate::procedural_sql::{
    DbProjectionOp, InteractionChannel, ProceduralSqlWorld, PromptContract, ScenarioBranchNode,
    ScenarioLanguage, SqlLiteralToken, StoryBeat, TargetCardinality, WorldPartition,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationalPromptFlavor {
    #[default]
    Plain,
    ShiftHandoff,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperationalPrompt {
    pub user_prompt: String,
    pub canonical_spec: String,
    pub prompt_contract: PromptContract,
}

// The language order is explicit, independent of deck sampling weights or enum discriminants.
macro_rules! say {
    ($lang:expr; $en:literal, $zh:literal, $es:literal, $ja:literal, $ru:literal, $de:literal, $fr:literal, $id:literal $(,)?) => {
        match $lang {
            ScenarioLanguage::English => format_args!($en).to_string(),
            ScenarioLanguage::Chinese => format_args!($zh).to_string(),
            ScenarioLanguage::Spanish => format_args!($es).to_string(),
            ScenarioLanguage::Japanese => format_args!($ja).to_string(),
            ScenarioLanguage::Russian => format_args!($ru).to_string(),
            ScenarioLanguage::German => format_args!($de).to_string(),
            ScenarioLanguage::French => format_args!($fr).to_string(),
            ScenarioLanguage::Indonesian => format_args!($id).to_string(),
        }
    };
}

mod accounts;
mod cohorts;
mod governance;
mod shipping;

/// Render a twin from the world's public referents and the node's beat. The canonical
/// intent is stable across languages, channels and flavors, including repeated projection.
pub fn render_operational_request(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    flavor: OperationalPromptFlavor,
) -> Option<OperationalPrompt> {
    let model = world.operational()?;
    let turn = node.scenario.as_ref()?;
    let projection = model.state.projection;
    if turn.arc != projection.arc() {
        return None;
    }
    let ipc = channel == InteractionChannel::SubagentIpc;
    let lang = if ipc { ScenarioLanguage::English } else { lang };
    let mut anchors = Vec::new();
    let mut user_prompt = match projection {
        DbProjectionOp::Transfer { .. } if lang == ScenarioLanguage::English => node.canonical_spec.clone()?,
        DbProjectionOp::Transfer { .. } => return None,
        DbProjectionOp::Dispatch {
            frontier,
            observed_miss,
        } => shipping::dispatch(
            &Tracer::from_world(model),
            turn.beat,
            frontier,
            observed_miss,
            lang,
            &mut anchors,
        ),
        DbProjectionOp::Receiving { evidence } => shipping::receiving(
            &Tracer::from_world(model),
            turn.beat,
            evidence,
            lang,
            &mut anchors,
        ),
        DbProjectionOp::BillingRemittance { .. } => accounts::billing(model, turn.beat, true, lang, &mut anchors),
        DbProjectionOp::Billing { retained_history } => {
            accounts::billing(model, turn.beat, retained_history, lang, &mut anchors)
        }
        DbProjectionOp::Cohort { .. } => cohorts::jobs(model, turn.beat, lang, &mut anchors),
        DbProjectionOp::CohortRollup { .. } => {
            cohorts::audience(model, turn.beat, lang, &mut anchors)
        }
        DbProjectionOp::Rollup { .. } => governance::rollup(model, turn.beat, lang, &mut anchors),
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => {
            governance::workspace(model, turn.beat, lang, &mut anchors)
        }
    };
    let canonical_spec = node
        .canonical_spec
        .clone()
        .unwrap_or_else(|| node.user_prompt.clone());
    let mut canonical_surface = false;
    if lang == ScenarioLanguage::English {
        let variant = governance::english_request(model, turn.beat, ipc)
            .or_else(|| accounts::english_request(model, turn.beat, ipc))
            .or_else(|| cohorts::english_request(model, turn.beat, ipc))
            .or_else(|| shipping::english_request(model, turn.beat, ipc));
        if let Some(variant) = variant {
            user_prompt = variant;
        } else if !ipc {
            user_prompt.clone_from(&canonical_spec);
            canonical_surface = true;
        }
    }
    if !canonical_surface && matches!(projection, DbProjectionOp::Rollup { .. })
        && turn.beat == StoryBeat::Complication && model.state.disturbances.linked_history
    {
        governance::append_audit_request(&mut user_prompt, lang, model.state.disturbances.nullable_facet);
    }
    if !ipc && flavor == OperationalPromptFlavor::ShiftHandoff {
        let opener = say!(lang; "One last thing before I hand over.", "交班前我再确认一件事。", "Antes de pasar el relevo, me queda una cosa.", "引き継ぎ前にもう一点お願いします。", "Перед сдачей смены ещё один вопрос.", "Vor der Übergabe hätte ich noch eine Bitte.", "Avant de passer le relais, encore une chose.", "Sebelum serah terima, ada satu hal lagi.");
        user_prompt = format!("{opener} {user_prompt}");
    }
    let mut prompt_contract = node.prompt_contract.clone();
    prompt_contract.target_cardinality = match (projection, turn.beat) {
        (DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. }, StoryBeat::Complication)
        | (DbProjectionOp::Rollup { .. }, StoryBeat::Resolution) => {
            TargetCardinality::AllMatchingRows
        }
        (DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. }, StoryBeat::Resolution)
        | (
            DbProjectionOp::Receiving {
                evidence:
                    ReceiptEvidence::LinkedPosted
                    | ReceiptEvidence::LinkedMissing
                    | ReceiptEvidence::OffDatabase,
            },
            StoryBeat::Resolution,
        ) => TargetCardinality::SingleRow,
        _ => TargetCardinality::ReadProjection,
    };
    for anchor in anchors {
        if !prompt_contract.required_literals.contains(&anchor) {
            prompt_contract.required_literals.push(anchor);
        }
    }
    Some(OperationalPrompt {
        user_prompt,
        canonical_spec,
        prompt_contract,
    })
}

#[cfg(test)]
mod tests;

mod dialogue;
pub use dialogue::{apply_operational_node_overlay, apply_operational_prompt_overlay};
