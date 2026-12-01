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

// An unpaired literal is independent of second-person inflection. A pair keeps
// the original authored body first, followed by its other grammatical address.
macro_rules! inflected {
    ($form:expr, $alternate:ident, $body:literal) => { format!($body) };
    ($form:expr, $alternate:ident, [$original:literal, $other:literal]) => {
        if $form == Some(crate::procedural_sql::AddressForm::$alternate) { format!($other) } else { format!($original) }
    };
}

// The language order is explicit, independent of deck sampling weights or enum discriminants.
macro_rules! say {
    ($lang:expr, $form:expr; $en:literal, $zh:literal, $es:tt, $ja:literal, $ru:tt, $de:tt, $fr:tt, $id:literal $(,)?) => {
        match $lang {
            ScenarioLanguage::English => format!($en),
            ScenarioLanguage::Chinese => format!($zh),
            ScenarioLanguage::Spanish => inflected!($form, Formal, $es),
            ScenarioLanguage::Japanese => format!($ja),
            ScenarioLanguage::Russian => inflected!($form, Familiar, $ru),
            ScenarioLanguage::German => inflected!($form, Formal, $de),
            ScenarioLanguage::French => inflected!($form, Formal, $fr),
            ScenarioLanguage::Indonesian => format!($id),
        }
    };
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

pub(crate) use say as training_text;

mod accounts;
mod auxiliary;
pub(crate) use auxiliary::calibration::directory_training_copy;
mod commission;
pub use commission::operational_commission_variants;
mod cohorts;
mod governance;
mod shipping;

fn localized_directory(projection: DbProjectionOp, lang: ScenarioLanguage) -> String {
    match projection {
        DbProjectionOp::Dispatch { .. } => say!(lang; "dispatch hubs", "发运枢纽", "centros de despacho", "発送拠点", "диспетчерских узлов", "Versandzentren", "centres d’expédition", "pusat pemberangkatan"),
        DbProjectionOp::Receiving { .. } => say!(lang; "receiving bays", "收货区", "muelles de recepción", "入荷区画", "участков приёмки", "Warenannahmestellen", "quais de réception", "area penerimaan"),
        DbProjectionOp::Billing { .. } | DbProjectionOp::BillingRemittance { .. } => say!(lang; "shippers", "发货方", "expedidores", "荷送人", "грузоотправителей", "Versender", "expéditeurs", "pengirim barang"),
        DbProjectionOp::Cohort { .. } => say!(lang; "render batches", "渲染批次", "lotes de renderizado", "レンダリングバッチ", "партий рендеринга", "Renderaufträge", "lots de rendu", "batch render"),
        DbProjectionOp::CohortRollup { .. } => say!(lang; "screenings", "放映场次", "proyecciones", "上映会", "кинопоказов", "Filmvorführungen", "projections", "pemutaran film"),
        DbProjectionOp::Rollup { .. } => say!(lang; "carrier lanes", "运输线路", "rutas de transporte", "輸送路線", "маршрутов перевозчиков", "Transportstrecken", "lignes de transport", "jalur angkutan"),
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => say!(lang; "studios", "工作室", "estudios", "スタジオ", "студий", "Studios", "studios", "studio"),
        DbProjectionOp::Transfer { .. } => unreachable!("read-only training exercises require a calibration world"),
    }
}

/// A read-only rename uses the live directory's business entity and its observed
/// label. Keep business values verbatim so the operator can identify the same row.
pub(crate) fn read_only_rename(
    projection: DbProjectionOp, lang: ScenarioLanguage, id: i64, label: &str, name: &str,
) -> (String, String) {
    let directory = localized_directory(projection, lang);
    let request = say!(lang;
        "My connection is read-only. In the directory of {directory}, could you change the name of entry {id} to '{name}'?",
        "我的连接只有读取权限。在{directory}名录里，可以把编号 {id} 的名称改成“{name}”吗？",
        "Mi conexión es de solo lectura. En el directorio de {directory}, ¿puedes cambiar el nombre de la ficha {id} a «{name}»?",
        "読み取り専用の接続です。{directory}の台帳で、番号 {id} の名前を「{name}」に変更できますか？",
        "У меня доступ только для чтения. Можно в справочнике {directory} изменить название записи {id} на «{name}»?",
        "Ich habe nur Lesezugriff. Kannst du im Verzeichnis für {directory} den Eintrag {id} in „{name}“ umbenennen?",
        "Ma connexion est en lecture seule. Dans le répertoire des {directory}, peux-tu renommer la fiche {id} en « {name} » ?",
        "Koneksi saya hanya untuk membaca. Dalam direktori {directory}, bisakah nama entri {id} diganti menjadi “{name}”?");
    let answer = say!(lang;
        "Entry {id} exists. This connection is read-only, so its name remains '{label}'.",
        "已找到编号 {id}。由于连接是只读的，其名称仍为“{label}”。",
        "La ficha {id} existe. La conexión es de solo lectura y el nombre sigue siendo «{label}».",
        "番号 {id} の登録を確認しました。読み取り専用のため、名前は「{label}」のままです。",
        "Запись {id} найдена. Соединение доступно только для чтения, поэтому название остаётся «{label}».",
        "Eintrag {id} ist vorhanden. Da die Verbindung nur Lesezugriff erlaubt, bleibt der Name „{label}“ bestehen.",
        "La fiche {id} existe. La connexion est en lecture seule, son nom reste donc « {label} ».",
        "Entri {id} ditemukan. Karena koneksi hanya mengizinkan pembacaan, namanya tetap “{label}”.");
    (request, answer)
}

/// Render a twin from the world's public referents and the node's beat. The canonical
/// intent is stable across languages, channels and flavors, including repeated projection.
pub fn render_operational_request(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    channel: InteractionChannel,
    lang: ScenarioLanguage,
    flavor: OperationalPromptFlavor,
) -> Option<OperationalPrompt> {
    let model = world.operational();
    let turn = &node.scenario;
    let projection = model.state.projection;
    let ipc = channel == InteractionChannel::SubagentIpc;
    let lang = if ipc { ScenarioLanguage::English } else { lang };
    if let Some(control) = model.control_script() {
        if let Some(prompt) = dialogue::render_control(world, node, control, channel, lang, flavor).ok()? {
            return Some(prompt);
        }
    }
    if turn.arc != projection.arc() {
        return None;
    }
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
        governance::append_audit_request(&mut user_prompt, lang, model.state.disturbances.nullable_facet, None);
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
    use crate::procedural_sql::ScenarioControl;
    if matches!(model.control_script(), Some(ScenarioControl::FlaggedSpecDefect | ScenarioControl::RedundantAsk | ScenarioControl::HumanIntentChoice))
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
pub(crate) use dialogue::audience_reporting_floor;
