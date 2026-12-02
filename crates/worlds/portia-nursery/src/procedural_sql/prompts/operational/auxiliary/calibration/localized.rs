//! Directory exercises commission physical rows by their registered business numbers.
use super::super::super::{localized_directory, ScenarioLanguage};
use crate::procedural_sql::{CalibrationExercise as E, DbProjectionOp};

pub(crate) struct DirectoryCopy {
    pub request: String,
    pub answer: Option<String>,
    pub question: Option<String>,
    pub retry: Option<String>,
    pub note: Option<String>,
}

pub(crate) fn directory_training_copy(
    projection: DbProjectionOp, lang: ScenarioLanguage, exercise: E, record: i64,
    [id, peer]: [i64; 2], [label, peer_label]: [&str; 2], statement: i64,
) -> Option<DirectoryCopy> {
    let name = format!("{label} East");
    let alternate = format!("{label} West");
    let directory = localized_directory(projection, lang);
    let mut answer = None;
    let mut question = None;
    let mut retry = None;
    let mut note = None;
    let action = match exercise {
        E::RecoverRead | E::FollowupLabel => say!(lang;
            "Return the registered number and name.",
            "请列出登记的编号和名称。",
            "Indica el número y el nombre registrados.",
            "登録番号と登録名を教えてください。",
            "Укажите зарегистрированные номер и название.",
            "Wie lauten die eingetragene Nummer und der Name?",
            "Quels sont le numéro et le nom enregistrés ?",
            "Berikan nomor dan nama yang tercatat."),
        E::RelatedCount => say!(lang;
            "How many associated records refer to this entry?",
            "有多少条关联记录引用这个条目？",
            "¿Cuántos registros asociados hacen referencia a esta ficha?",
            "この項目を参照する関連記録は何件ありますか。",
            "Сколько связанных записей ссылается на эту позицию?",
            "Wie viele zugehörige Datensätze verweisen auf diesen Eintrag?",
            "Combien de dossiers associés renvoient à cette fiche ?",
            "Berapa banyak catatan terkait yang merujuk ke entri ini?"),
        E::RecoverWrite | E::Revise => {
            if exercise == E::Revise { note = Some(say!(lang;
            "Use '{alternate}' as the new name for number {id} instead.",
            "请改用“{alternate}”作为编号 {id} 的新名称。",
            "Usa «{alternate}» como nuevo nombre para la ficha {id}.",
            "番号 {id} の新しい名称は「{alternate}」にしてください。",
            "Вместо этого используйте «{alternate}» как новое название для номера {id}.",
            "Verwenden Sie stattdessen „{alternate}“ als neuen Namen für Nummer {id}.",
            "Utilisez plutôt « {alternate} » comme nouveau nom pour le numéro {id}.",
            "Gunakan “{alternate}” sebagai nama baru untuk nomor {id}.")); }
            say!(lang;
            "Change the registered name to '{name}'.",
            "请将登记名称改为“{name}”。",
            "Cambia el nombre registrado a «{name}».",
            "登録名を「{name}」に変更してください。",
            "Измените зарегистрированное название на «{name}».",
            "Ändern Sie den eingetragenen Namen in „{name}“.",
            "Remplacez le nom enregistré par « {name} ».",
            "Ganti nama yang tercatat menjadi “{name}”.")
        }
        E::Veto => { answer = Some(say!(lang;
            "The operator declined the rename of entry {id}.",
            "操作员拒绝了对编号 {id} 的更名。",
            "Se ha rechazado el cambio de nombre de la ficha {id}.",
            "担当者が番号 {id} の名称変更を拒否しました。",
            "Оператор отклонил переименование записи {id}.",
            "Die Umbenennung des Eintrags {id} wurde abgelehnt.",
            "Le changement de nom de la fiche {id} a été refusé.",
            "Operator menolak penggantian nama entri {id}.")); say!(lang;
            "Propose renaming this entry to '{name}' and show me the change for approval.",
            "请先把更名为“{name}”的方案给我审批。",
            "Propón el cambio de nombre a «{name}» y muéstramelo para aprobarlo.",
            "「{name}」への名称変更案を承認前に見せてください。",
            "Предложите переименование в «{name}» и покажите изменение на утверждение.",
            "Legen Sie mir die Umbenennung in „{name}“ zur Genehmigung vor.",
            "Proposez de renommer cette fiche « {name} » et soumettez le changement à mon accord.",
            "Ajukan penggantian nama menjadi “{name}” dan perlihatkan perubahannya untuk persetujuan saya.") }
        E::MissingRecord { target_key } => { answer = Some(say!(lang;
            "There is no entry numbered {target_key} to rename.",
            "没有编号为 {target_key} 的条目可以更名。",
            "No existe la ficha {target_key} para cambiarle el nombre.",
            "番号 {target_key} の項目がないため、名前を変更できません。",
            "Записи с номером {target_key} для переименования нет.",
            "Es gibt keinen Eintrag mit der Nummer {target_key}, der umbenannt werden könnte.",
            "Aucune fiche ne porte le numéro {target_key} à renommer.",
            "Tidak ada entri bernomor {target_key} yang dapat diganti namanya.")); say!(lang;
            "Rename the entry to '{name}' if its number exists.",
            "如有这个编号，请将名称改为“{name}”。",
            "Si existe ese número, cambia el nombre a «{name}».",
            "この番号が存在する場合は名前を「{name}」に変更してください。",
            "Если этот номер существует, переименуйте запись в «{name}».",
            "Falls diese Nummer existiert, ändern Sie den Namen in „{name}“.",
            "Si ce numéro existe, renommez la fiche « {name} ».",
            "Jika nomor ini ada, ganti namanya menjadi “{name}”.") }
        E::RestrictedParent { target_key } => { answer = Some(say!(lang;
            "Entry {target_key} still has associated records and must be kept.",
            "编号 {target_key} 仍有关联记录，必须保留。",
            "La ficha {target_key} todavía tiene registros asociados y debe conservarse.",
            "番号 {target_key} には関連記録があるため、削除できません。",
            "У записи {target_key} остаются связанные записи, её необходимо сохранить.",
            "Eintrag {target_key} hat noch zugehörige Datensätze und muss erhalten bleiben.",
            "La fiche {target_key} a encore des dossiers associés et doit être conservée.",
            "Entri {target_key} masih mempunyai catatan terkait dan harus dipertahankan.")); say!(lang;
            "Remove the entry only if nothing refers to it. Preserve all associated records.",
            "仅在没有记录引用它时删除此条目，保留所有关联记录。",
            "Elimina la ficha solo si nada la referencia. Conserva todos los registros asociados.",
            "参照元がない場合だけ削除し、関連する記録はすべて残してください。",
            "Удалите запись, только если на неё нет ссылок. Сохраните все связанные записи.",
            "Löschen Sie den Eintrag nur dann, wenn nichts darauf verweist. Alle zugehörigen Datensätze sollen erhalten bleiben.",
            "Supprimez cette fiche uniquement si aucun dossier ne la référence. Conservez tous les dossiers associés.",
            "Hapus entri ini hanya bila tidak ada rujukan. Pertahankan semua catatan terkait.") }
        E::ChooseRecord => {
            question = Some(say!(lang;
            "Do you mean '{label}' ({id}) or '{peer_label}' ({peer})?",
            "您指“{label}”({id}) 还是“{peer_label}”({peer})？",
            "¿Te refieres a «{label}» ({id}) o a «{peer_label}» ({peer})?",
            "「{label}」({id}) と「{peer_label}」({peer}) のどちらですか。",
            "Вы имеете в виду «{label}» ({id}) или «{peer_label}» ({peer})?",
            "Meinen Sie „{label}“ ({id}) oder „{peer_label}“ ({peer})?",
            "Parlez-vous de « {label} » ({id}) ou de « {peer_label} » ({peer}) ?",
            "Apakah maksud Anda “{label}” ({id}) atau “{peer_label}” ({peer})?"));
            answer = Some(say!(lang;
            "Use '{label}', number {id}.",
            "请用“{label}”，编号 {id}。",
            "Usa «{label}», número {id}.",
            "番号 {id} の「{label}」を使ってください。",
            "Используйте «{label}», номер {id}.",
            "Nehmen Sie „{label}“, Nummer {id}.",
            "Utilisez « {label} », numéro {id}.",
            "Gunakan “{label}”, nomor {id}."));
            retry = Some(say!(lang;
            "Which two entries are you comparing?",
            "您在比较哪两个条目？",
            "¿Qué dos fichas estás comparando?",
            "どの二つの項目を比較していますか。",
            "Какие две записи вы сравниваете?",
            "Welche beiden Einträge vergleichen Sie?",
            "Quelles sont les deux fiches comparées ?",
            "Dua entri mana yang sedang Anda bandingkan?"));
            say!(lang;
            "The shortlist consists of {id} and {peer}. I will choose which entry to feature. Return its number and name.",
            "候选编号是 {id} 和 {peer}，由我指定交接使用哪一个。请返回所选编号和名称。",
            "La lista incluye {id} y {peer}. Yo decidiré qué ficha figura en el relevo. Dame su número y nombre.",
            "候補番号は {id} と {peer} です。引き継ぎに使う項目は私が選びます。その番号と名称を教えてください。",
            "В списке номера {id} и {peer}. Я выберу запись для передачи смены. Укажите её номер и название.",
            "Zur Wahl stehen {id} und {peer}. Ich entscheide, welcher Eintrag in die Übergabe kommt. Nennen Sie dessen Nummer und Namen.",
            "La sélection comprend {id} et {peer}. Je choisirai la fiche à transmettre. Donnez son numéro et son nom.",
            "Pilihan nomornya {id} dan {peer}. Saya akan memilih entri untuk serah terima. Berikan nomor dan nama entri pilihan saya.")
        }
        E::AccessRename { .. } => say!(lang;
            "Please rename this entry to '{name}'.",
            "请将此条目重命名为“{name}”。",
            "Cambia el nombre de esta ficha a «{name}».",
            "この項目の名前を「{name}」に変更してください。",
            "Переименуйте эту запись в «{name}».",
            "Bitte diesen Eintrag in „{name}“ umbenennen.",
            "Merci de renommer cette fiche « {name} ».",
            "Tolong ganti nama entri ini menjadi “{name}”."),
        E::StatementRecipient => say!(lang;
            "I am mailing the licensing statement. What recipient name should go on the envelope?",
            "我要邮寄许可结算单。信封上应写哪个收件人？",
            "Voy a enviar el estado de licencias por correo. ¿Qué destinatario pongo en el sobre?",
            "ライセンス明細を郵送します。封筒に記載する宛名を教えてください。",
            "Я отправляю лицензионную выписку по почте. Кого указать получателем на конверте?",
            "Ich versende die Lizenzabrechnung per Post. Welcher Empfänger gehört auf den Umschlag?",
            "J’envoie le relevé de licence par courrier. Quel destinataire dois-je inscrire sur l’enveloppe ?",
            "Saya akan mengirim laporan lisensi melalui pos. Nama penerima mana yang harus ditulis di amplop?"),
        E::Greeting | E::ReadOnly | E::ReconcileReceipt { .. } | E::CorrectAllocatedStatement { .. }
            | E::ReconcileHistoricalCredit | E::LocateRemittance { .. } => return None,
    };
    let scope = match exercise {
        E::ChooseRecord => say!(lang;
            "Directory: {directory}",
            "名录：{directory}",
            "Directorio: {directory}",
            "台帳：{directory}",
            "Справочник: {directory}",
            "Verzeichnis: {directory}",
            "Répertoire : {directory}",
            "Direktori: {directory}"),
        E::StatementRecipient => say!(lang;
            "Licensing statement {statement}",
            "许可结算单 {statement}",
            "Estado de licencias {statement}",
            "ライセンス明細 {statement}",
            "Лицензионная выписка {statement}",
            "Lizenzabrechnung {statement}",
            "Relevé de licence {statement}",
            "Laporan lisensi {statement}"),
        _ => {
            let key = match exercise {
                E::MissingRecord { target_key } | E::RestrictedParent { target_key } => target_key,
                E::RecoverRead | E::FollowupLabel => record,
                _ => id,
            };
            say!(lang;
            "Entry {key} in the directory of {directory}",
            "{directory}名录中的编号 {key}",
            "Ficha {key} del directorio de {directory}",
            "{directory}の台帳、番号 {key}",
            "Запись {key} в справочнике {directory}",
            "Eintrag {key} im Verzeichnis für {directory}",
            "Fiche {key} du répertoire des {directory}",
            "Entri {key} dalam direktori {directory}")
        }
    };
    Some(DirectoryCopy { request: format!("{scope}\n{action}"), answer, question, retry, note })
}

/// Expand the two independently authored clauses of an authenticated training request.
/// The scope includes only the public directory/statement operands.
pub(in crate::procedural_sql::prompts::operational::auxiliary) fn forms(lang: ScenarioLanguage, request: &str, ipc: bool) -> Option<Vec<String>> {
    let (scope, action) = request.split_once('\n')?;
    if ipc {
        // The IPC channel issues English briefs. Keep both public operands intact.
        if lang != ScenarioLanguage::English { return None; }
        use super::super::fields;
        let directives = if let Some([key, directory]) = fields(scope, "Entry {} in the directory of {}") {
            [
                format!("Directory: {directory}\nEntry: {key}\n{action}"),
                format!("{action} Use entry {key} in {directory}."),
                format!("For entry {key} in {directory}: {action}"),
                format!("Work from the {directory} directory, entry {key}. {action}"),
                format!("Requested operation: {action}\nTarget: {directory}, entry {key}."),
                format!("{directory} / {key} — {action}"),
            ]
        } else if let Some([directory]) = fields(scope, "Directory: {}") {
            [
                format!("Use the {directory} directory. {action}"),
                format!("{action} Consult the directory of {directory}."),
                format!("Assignment for the {directory} directory: {action}"),
                format!("Directory task: {action}\nScope: {directory}."),
                format!("Within the directory of {directory}, carry out this request: {action}"),
                format!("{directory} — {action}"),
            ]
        } else if let Some([statement]) = fields(scope, "Licensing statement {}") {
            [
                format!("Statement number: {statement}\n{action}"),
                format!("{action} Use licensing statement {statement}."),
                format!("For licensing statement {statement}: {action}"),
                format!("Work from licensing statement number {statement}. {action}"),
                format!("Dispatch request: {action}\nLicensing statement: {statement}."),
                format!("Licensing / statement {statement} — {action}"),
            ]
        } else {
            return None;
        };
        return Some(std::iter::once(request.to_owned()).chain(directives).collect());
    }
    let subject = say!(lang;
        "Subject: {scope}.",
        "事项：{scope}。",
        "Asunto: {scope}.",
        "対象：{scope}。",
        "Предмет запроса: {scope}.",
        "Betreff: {scope}.",
        "Objet : {scope}.",
        "Perihal: {scope}.");
    let record = say!(lang;
        "The request concerns this record: {scope}.",
        "这项请求涉及以下记录：{scope}。",
        "La solicitud se refiere a este registro: {scope}.",
        "依頼の対象はこちらです：{scope}。",
        "Запрос относится к следующей записи: {scope}.",
        "Die Anfrage betrifft folgenden Vorgang: {scope}.",
        "La demande concerne ce dossier : {scope}.",
        "Permintaan ini berkaitan dengan catatan berikut: {scope}.");
    let reference = say!(lang;
        "This is the reference for my request: {scope}.",
        "我的请求所指的记录是：{scope}。",
        "Esta es la referencia de mi solicitud: {scope}.",
        "依頼の参照先は次のとおりです：{scope}。",
        "Вот ссылка на запись для моего запроса: {scope}.",
        "Meine Anfrage bezieht sich auf diese Angabe: {scope}.",
        "Voici la référence de ma demande : {scope}.",
        "Berikut rujukan untuk permintaan saya: {scope}.");
    Some(vec![request.into(), format!("{action} {subject}"), format!("{record} {action}"),
        format!("{action} {record}"), format!("{reference} {action}"), format!("{action} {reference}")])
}
