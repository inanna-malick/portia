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
        apply_shift_handoff(&mut user_prompt, model, turn.beat, lang);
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

/// One shift reference belongs in the conversation. Its placement depends on a public
/// case identifier so two indistinguishable worlds cannot signal different answers.
fn apply_shift_handoff(
    request: &mut String,
    model: &crate::procedural_sql::OperationalSqlWorld,
    beat: StoryBeat,
    lang: ScenarioLanguage,
) {
    use sha2::{Digest, Sha256};
    let case = match model.state.projection {
        DbProjectionOp::Dispatch { .. } | DbProjectionOp::Receiving { .. } =>
            Tracer::from_world(model).tag.to_string(),
        DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. } =>
            domains::billing::names(model).focal,
        DbProjectionOp::Cohort { .. } => domains::jobs::names(model).scope,
        DbProjectionOp::CohortRollup { .. } => domains::audience::names(model).scope,
        DbProjectionOp::Rollup { .. } => domains::rollup::names(model).report.group_noun().to_owned(),
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } =>
            domains::workspace::names(model).name,
        DbProjectionOp::Transfer { .. } => return,
    };
    let choice = Sha256::digest(case.as_bytes())[0];
    let mut placement = StoryBeat::ALL[usize::from(choice % 3)];
    // Date-role controls compare their deliberately precise or ambiguous middle request
    // with its literal source. Put any handoff for that turn at the end of the episode.
    use crate::procedural_sql::{OperationalWorldPurpose, ScenarioControl};
    if matches!(model.purpose, OperationalWorldPurpose::Control(control) if control != ScenarioControl::ContextSwitchHygiene)
        && placement == StoryBeat::Complication
    {
        placement = StoryBeat::Resolution;
    }
    if placement != beat {
        return;
    }
    let alternate = choice & 0x80 != 0;
    let note = match (beat, alternate) {
        (StoryBeat::Opening, false) => say!(lang; "I'm picking up this shift.", "我刚接班。", "Acabo de tomar el relevo.", "今、引き継いだところです。", "Я только что принял смену.", "Ich übernehme gerade die Schicht.", "Je prends la relève.", "Saya baru mulai sif."),
        (StoryBeat::Opening, true) => say!(lang; "I'm going through the handover notes.", "我在看交班记录。", "Estoy repasando las notas del relevo.", "引き継ぎメモを確認しています。", "Разбираю записи предыдущей смены.", "Ich gehe gerade die Übergabenotizen durch.", "Je reprends les notes de passation.", "Saya sedang membaca catatan serah terima."),
        (StoryBeat::Complication, false) => say!(lang; "One follow-up for the next shift.", "还有件事要跟下一班交代。", "Una cosa más para el siguiente turno.", "次の担当への引き継ぎでもう一点。", "Ещё один вопрос для следующей смены.", "Eine Rückfrage für die nächste Schicht.", "Encore une question pour la relève.", "Ada satu pertanyaan lagi untuk sif berikutnya."),
        (StoryBeat::Complication, true) => say!(lang; "I'm still putting the handover together.", "我还在整理交班记录。", "Sigo preparando el relevo.", "引き継ぎの準備をしているところです。", "Я ещё готовлю записи для передачи смены.", "Ich bereite noch die Übergabe vor.", "Je prépare encore la passation.", "Saya masih menyiapkan catatan serah terima."),
        (StoryBeat::Resolution, false) => say!(lang; "I'll leave that with the next shift.", "我会把这件事交接给下一班。", "Se lo pasaré al siguiente turno.", "次の担当にも引き継ぎます。", "Передам это следующей смене.", "Das gebe ich der nächsten Schicht mit.", "Je transmettrai ça à la relève.", "Nanti saya teruskan ke sif berikutnya."),
        (StoryBeat::Resolution, true) => say!(lang; "That's the last item in my handover.", "这是我交班前的最后一项。", "Es el último punto de mi relevo.", "私からの引き継ぎはこれで最後です。", "Это последний пункт в моих записях для смены.", "Das ist der letzte Punkt für meine Übergabe.", "C’est le dernier point de ma passation.", "Ini poin terakhir untuk serah terima sif saya."),
    };
    if beat == StoryBeat::Resolution {
        request.push(' ');
        request.push_str(&note);
    } else {
        *request = format!("{note} {request}");
    }
}

#[cfg(test)]
mod tests;

mod dialogue;
pub use dialogue::{apply_operational_node_overlay, apply_operational_prompt_overlay};
