use super::*;

#[derive(Clone, Copy)]
enum Request {
    Effective,
    Date,
    Both,
    Focal,
    Switch,
    Reconcile,
}

fn public_request(language: ScenarioLanguage, source: &str) -> Option<(Request, &str)> {
    use Request::*;
    // The IPC renderer can publish either of these bodies independently of the colleague surface.
    for (request, template) in [
        (Date, "Return the date of the {}-cent rate correction."),
        (
            Both,
            "Report both dates for the {}-cent correction, effective date first.",
        ),
    ] {
        if let Some([value]) = super::fields(source, template) {
            return Some((request, value));
        }
    }
    let templates = match language {
        ScenarioLanguage::English => [
            "What was the effective date of the rate correction to {} cents?",
            "What was the date of the rate correction to {} cents?",
            "For the audit record, give me both dates on that correction to {} cents, effective date first.",
            "How much did {} pay for Saturday, October 31, in cents?",
            "Switching tickets. How much did {} pay for the same Saturday, in cents?",
            "Please put both subscribers on the reconciliation, one line per subscriber for October 31, sorted by name.",
        ],
        ScenarioLanguage::Chinese => [
            "{}分的费率更正，其生效日期是哪一天？",
            "{}分的费率更正是哪一天？",
            "审计记录需要这次{}分更正的两个日期，请先列生效日期。",
            "{}为10月31日周六支付了多少分？",
            "换一张工单。同一个周六，{}支付了多少分？",
            "请把两位订户都列入10月31日的对账清单，每位一行，按姓名排序。",
        ],
        ScenarioLanguage::Spanish => [
            "¿Cuál fue la fecha de vigencia de la corrección de tarifa de {} céntimos?",
            "¿Cuál fue la fecha de la corrección de tarifa de {} céntimos?",
            "Para el registro de auditoría, dame ambas fechas de la corrección de {} céntimos, primero la de vigencia.",
            "¿Cuánto pagó {} por el sábado 31 de octubre, en céntimos?",
            "Cambio de trámite. ¿Cuánto pagó {} por ese mismo sábado, en céntimos?",
            "Incluye a ambos abonados en la conciliación del 31 de octubre, una fila por abonado y en orden alfabético.",
        ],
        ScenarioLanguage::Japanese => [
            "{}セントの料金訂正の適用開始日はいつですか？",
            "{}セントの料金訂正の日付はいつですか？",
            "監査用に、{}セントの訂正に関する両方の日付を適用開始日から順に示してください。",
            "10月31日土曜日分の{}の支払額は何セントですか？",
            "別件です。同じ土曜日分の{}の支払額は何セントですか？",
            "10月31日の照合には両方の契約者を含め、契約者ごとに1行、名前順にしてください。",
        ],
        ScenarioLanguage::Russian => [
            "Исправление тарифа в {} центов: какая у него дата вступления в силу?",
            "Какова дата исправления тарифа в {} центов?",
            "Для аудита укажите обе даты коррекции тарифа в {} центов, сначала дату вступления в силу.",
            "Сколько центов заплатил {} за субботу, 31 октября?",
            "Перейдём к другой заявке. Сколько центов заплатил {} за ту же субботу?",
            "Включите обоих абонентов в сверку за 31 октября: по одной строке на абонента, в порядке имён.",
        ],
        ScenarioLanguage::German => [
            "Was war das Gültigkeitsdatum der Tarifkorrektur auf {} Cent?",
            "Welches Datum hat die Tarifkorrektur auf {} Cent?",
            "Für die Prüfung brauche ich beide Daten der Korrektur auf {} Cent, das Gültigkeitsdatum zuerst.",
            "Wie viel hat {} für Samstag, den 31. Oktober, in Cent bezahlt?",
            "Wechsel zum nächsten Ticket. Wie viel hat {} für denselben Samstag in Cent bezahlt?",
            "Nimm beide Abonnenten in die Abrechnung für den 31. Oktober auf, je eine Zeile und nach Namen sortiert.",
        ],
        ScenarioLanguage::French => [
            "Quelle est la date d’effet de la correction du tarif à {} centimes ?",
            "Quelle est la date de la correction du tarif à {} centimes ?",
            "Pour l’audit, donne les deux dates de la correction à {} centimes, en commençant par la date d’effet.",
            "Combien {} a-t-il payé pour le samedi 31 octobre, en centimes ?",
            "Passons à un autre dossier. Combien {} a-t-il payé pour ce même samedi, en centimes ?",
            "Pour le rapprochement du 31 octobre, indique les deux abonnés, une ligne par abonné, par ordre de nom.",
        ],
        ScenarioLanguage::Indonesian => [
            "Kapan tanggal berlaku koreksi tarif {} sen?",
            "Kapan tanggal koreksi tarif {} sen?",
            "Untuk audit, berikan kedua tanggal koreksi {} sen, dimulai dengan tanggal berlaku.",
            "Berapa sen yang dibayar {} untuk Sabtu, 31 Oktober?",
            "Beralih ke tiket lain. Berapa sen yang dibayar {} untuk Sabtu yang sama?",
            "Sertakan kedua pelanggan dalam rekonsiliasi 31 Oktober, satu baris per pelanggan, diurutkan menurut nama.",
        ],
    };
    [Effective, Date, Both, Focal, Switch, Reconcile]
        .into_iter()
        .zip(templates)
        .find_map(|(request, template)| {
            if matches!(request, Reconcile) {
                return (source == template).then_some((request, ""));
            }
            super::fields(source, template).map(|[value]| (request, value))
        })
}

fn alternative_bodies(language: ScenarioLanguage, request: Request, value: &str) -> Vec<String> {
    use Request::*;
    match language {
        ScenarioLanguage::English => match request {
            Effective | Date => {
                let date = if matches!(request, Effective) { "effective date" } else { "date" };
                vec![
                    format!("Which {date} goes with the rate correction to {value} cents?"),
                    format!("I’m looking up the rate correction to {value} cents. Give me its {date}."),
                    format!("Find the {date} of the correction that put the rate at {value} cents."),
                    format!("For the corrected rate of {value} cents, what {date} belongs on the ticket?"),
                    format!("Please read back the {date} for the rate correction to {value} cents."),
                ]
            }
            Both => vec![
                format!("Give both dates for the rate correction to {value} cents. Put the effective date first."),
                format!("I need the effective date followed by the other date for the correction to {value} cents."),
                format!("Which two dates go with the correction to {value} cents? Start with its effective date."),
                format!("For the audit, list both dates from the correction to {value} cents in effective-date-first order."),
                format!("Start with the effective date and then give the other date for the rate corrected to {value} cents."),
            ],
            Focal => vec![
                format!("For Saturday, October 31, give me the amount {value} paid in cents."),
                format!("What payment did {value} make for Saturday, October 31? Express it in cents."),
                format!("I need {value}’s Saturday, October 31 payment, measured in cents."),
                format!("Check the payment for Saturday, October 31 from {value} and report the amount in cents."),
                format!("How many cents were paid by {value} for Saturday, October 31?"),
            ],
            Switch => vec![
                format!("Take the next ticket, for {value}. How many cents did this subscriber pay for the same Saturday?"),
                format!("Now I need the same Saturday’s payment in cents for {value} on a different ticket."),
                format!("On a separate ticket, look up what {value} paid for that Saturday. Give the amount in cents."),
                format!("Move to {value}’s ticket. What was the payment in cents for that same Saturday?"),
                format!("For this new ticket, report the amount paid in cents by {value} for the same Saturday."),
            ],
            Reconcile => [
                "For October 31, reconcile both subscribers and put each on a separate line in name order.",
                "I need an October 31 reconciliation with both subscribers listed by name, one line apiece.",
                "List the two subscribers together for October 31, sorted by name with one reconciliation line for each.",
                "Give me one line per subscriber for the October 31 reconciliation. Include both and sort by name.",
                "Prepare the October 31 reconciliation for both subscribers in name order, placing each on its own line.",
            ].into_iter().map(str::to_owned).collect(),
        },
        ScenarioLanguage::Chinese => {
            let (scope, wanted) = match request {
                Effective => (format!("{value}分的费率更正"), "其生效日期"),
                Date => (format!("{value}分的费率更正"), "其日期"),
                Both => (format!("{value}分的费率更正"), "两个日期，生效日期在前"),
                Focal => (format!("{value}在10月31日周六的付款"), "以分为单位的实付金额"),
                Switch => (format!("另一张工单上{value}在同一个周六的付款"), "以分为单位的实付金额"),
                Reconcile => ("两位订户10月31日的对账".to_owned(), "每位一行，按姓名排序的清单"),
            };
            vec![
                format!("请查一下{scope}，告诉我{wanted}。"),
                format!("关于{scope}，我需要{wanted}。"),
                format!("能提供{scope}的以下信息吗？我想要{wanted}。"),
                format!("我需要的是{wanted}，范围是{scope}。"),
                format!("这次要核对{scope}。请列出{wanted}。"),
            ]
        }
        ScenarioLanguage::Spanish => {
            let (scope, wanted) = match request {
                Effective => (format!("la corrección de tarifa de {value} céntimos"), "la fecha de vigencia"),
                Date => (format!("la corrección de tarifa de {value} céntimos"), "la fecha"),
                Both => (format!("la corrección de tarifa de {value} céntimos"), "ambas fechas, primero la de vigencia"),
                Focal => (format!("el pago de {value} por el sábado 31 de octubre"), "el importe pagado en céntimos"),
                Switch => (format!("el nuevo trámite de {value} por ese mismo sábado"), "el importe pagado en céntimos"),
                Reconcile => ("la conciliación de ambos abonados del 31 de octubre".to_owned(), "una fila por abonado, por orden alfabético"),
            };
            vec![
                format!("Para {scope}, dame {wanted}."),
                format!("Necesito {wanted} para {scope}."),
                format!("¿Puedes indicarme {wanted} para {scope}?"),
                format!("Revisa {scope} y entrégame {wanted}."),
                format!("Mi consulta se refiere a {scope}. Quisiera recibir {wanted}."),
            ]
        }
        ScenarioLanguage::Japanese => {
            let (scope, wanted) = match request {
                Effective => (format!("{value}セントの料金訂正"), "適用開始日"),
                Date => (format!("{value}セントの料金訂正"), "日付"),
                Both => (format!("{value}セントの料金訂正"), "両方の日付（適用開始日が先）"),
                Focal => (format!("10月31日土曜日分の{value}の支払い"), "セント単位の支払額"),
                Switch => (format!("別件の同じ土曜日分の{value}の支払い"), "セント単位の支払額"),
                Reconcile => ("両方の契約者を対象にした10月31日の照合".to_owned(), "契約者ごとに1行の名前順の一覧"),
            };
            vec![
                format!("{scope}について、{wanted}を教えてください。"),
                format!("確認したいのは{scope}です。必要なのは{wanted}です。"),
                format!("{scope}を確認して、{wanted}を提示してもらえますか？"),
                format!("{wanted}をお願いします。対象は{scope}です。"),
                format!("{scope}に関して、報告に{wanted}を記載してください。"),
            ]
        }
        ScenarioLanguage::Russian => {
            let (scope, wanted) = match request {
                Effective => (format!("коррекция тарифа в {value} центов"), "дату вступления в силу"),
                Date => (format!("коррекция тарифа в {value} центов"), "дату"),
                Both => (format!("коррекция тарифа в {value} центов"), "обе даты, сначала дату вступления в силу"),
                Focal => (format!("платёж {value} за субботу, 31 октября"), "уплаченную сумму в центах"),
                Switch => (format!("новая заявка по оплате {value} за ту же субботу"), "уплаченную сумму в центах"),
                Reconcile => ("сверка обоих абонентов за 31 октября".to_owned(), "список в порядке имён, по одной строке на абонента"),
            };
            vec![
                format!("Тема запроса — {scope}. Укажите {wanted}."),
                format!("Меня интересует {scope}. Прошу дать {wanted}."),
                format!("Можно получить {wanted}? Предмет проверки — {scope}."),
                format!("В ответе приведите {wanted}. Запрос касается следующего: {scope}."),
                format!("Проверьте следующие сведения: {scope}. Сообщите {wanted}."),
            ]
        }
        ScenarioLanguage::German => {
            let (scope, wanted) = match request {
                Effective => (format!("die Tarifkorrektur auf {value} Cent"), "das Gültigkeitsdatum"),
                Date => (format!("die Tarifkorrektur auf {value} Cent"), "das Datum"),
                Both => (format!("die Tarifkorrektur auf {value} Cent"), "beide Daten, das Gültigkeitsdatum zuerst"),
                Focal => (format!("die Zahlung von {value} für Samstag, den 31. Oktober"), "den bezahlten Betrag in Cent"),
                Switch => (format!("das neue Ticket zur Zahlung von {value} für denselben Samstag"), "den bezahlten Betrag in Cent"),
                Reconcile => ("die Abrechnung beider Abonnenten für den 31. Oktober".to_owned(), "eine nach Namen sortierte Liste mit einer Zeile je Abonnent"),
            };
            vec![
                format!("Für {scope} brauche ich {wanted}."),
                format!("Kannst du mir {wanted} für {scope} geben?"),
                format!("Bitte prüfe {scope} und nenne mir {wanted}."),
                format!("Es geht um {scope}. Gib mir bitte {wanted}."),
                format!("Ich brauche {wanted}. Beziehe dich dabei auf {scope}."),
            ]
        }
        ScenarioLanguage::French => {
            let (scope, wanted) = match request {
                Effective => (format!("la correction du tarif à {value} centimes"), "la date d’effet"),
                Date => (format!("la correction du tarif à {value} centimes"), "la date"),
                Both => (format!("la correction du tarif à {value} centimes"), "les deux dates, en commençant par la date d’effet"),
                Focal => (format!("le paiement de {value} pour le samedi 31 octobre"), "le montant payé en centimes"),
                Switch => (format!("le nouveau dossier sur le paiement de {value} pour ce même samedi"), "le montant payé en centimes"),
                Reconcile => ("le rapprochement des deux abonnés pour le 31 octobre".to_owned(), "une ligne par abonné, par ordre de nom"),
            };
            vec![
                format!("Pour {scope}, donne-moi {wanted}."),
                format!("J’ai besoin du renseignement suivant pour {scope} : {wanted}."),
                format!("Peux-tu me donner {wanted} pour {scope} ?"),
                format!("Vérifie {scope} et indique-moi {wanted}."),
                format!("Ma demande porte sur {scope}. Je souhaite recevoir {wanted}."),
            ]
        }
        ScenarioLanguage::Indonesian => {
            let (scope, wanted) = match request {
                Effective => (format!("koreksi tarif {value} sen"), "tanggal berlaku"),
                Date => (format!("koreksi tarif {value} sen"), "tanggal koreksi"),
                Both => (format!("koreksi tarif {value} sen"), "kedua tanggal, dimulai dengan tanggal berlaku"),
                Focal => (format!("pembayaran {value} untuk Sabtu, 31 Oktober"), "jumlah yang dibayar dalam sen"),
                Switch => (format!("tiket baru untuk pembayaran {value} pada Sabtu yang sama"), "jumlah yang dibayar dalam sen"),
                Reconcile => ("rekonsiliasi kedua pelanggan untuk 31 Oktober".to_owned(), "satu baris per pelanggan yang diurutkan menurut nama"),
            };
            vec![
                format!("Untuk {scope}, berikan {wanted}."),
                format!("Saya membutuhkan {wanted} untuk {scope}."),
                format!("Bisakah Anda menyampaikan {wanted} untuk {scope}?"),
                format!("Periksa {scope} lalu laporkan {wanted}."),
                format!("Permintaan ini menyangkut {scope}. Mohon cantumkan {wanted}."),
            ]
        }
    }
}

fn ipc_directives(request: Request, value: &str) -> Vec<String> {
    use Request::*;
    match request {
        Effective | Date => {
            let role = if matches!(request, Effective) { "effective date" } else { "date" };
            vec![
                format!("Retrieve the {role} of the rate correction to {value} cents."),
                format!("Identify the correction setting the rate to {value} cents. Return its {role}."),
                format!("Report the {role} associated with the corrected rate of {value} cents."),
                format!("Locate the rate correction to {value} cents and output the corresponding {role}."),
                format!("Resolve the rate correction to {value} cents to its {role}."),
                format!("Read the {role} from the correction that changed the rate to {value} cents."),
            ]
        }
        Both => vec![
            format!("Retrieve both dates of the correction to {value} cents. Order the effective date first."),
            format!("For the correction setting the rate to {value} cents, output the effective date followed by the other date."),
            format!("Return the date pair for the correction to {value} cents, beginning with its effective date."),
            format!("List both dates associated with the {value} cents correction in effective-date-first order."),
            format!("Resolve the rate correction to {value} cents and report both dates, effective date first."),
            format!("Read the pair of dates for the {value} cents rate correction. Place its effective date ahead of the other date."),
        ],
        Focal => vec![
            format!("Return {value}’s payment amount in cents for Saturday, October 31."),
            format!("Retrieve the payment by {value} for Saturday, October 31. Output cents."),
            format!("Report cents paid by {value} for Saturday, October 31."),
            format!("Resolve the Saturday, October 31 payment for {value} to an amount in cents."),
            format!("Identify the amount paid for Saturday, October 31 by {value} and express it in cents."),
            format!("Calculate cents paid by {value} for Saturday, October 31."),
        ],
        Switch => vec![
            format!("Switch tickets to {value}. Return payment in cents for the same Saturday."),
            format!("For the new ticket, report the cents {value} paid for that same Saturday."),
            format!("Resolve the separate ticket for {value} using the same Saturday. Output amount paid in cents."),
            format!("On the next ticket, retrieve {value}’s payment for the same Saturday and return cents."),
            format!("Change the ticket scope to {value} and report the payment in cents for the same Saturday."),
            format!("Move the inquiry to the new ticket for {value}. Return cents paid for that same Saturday."),
        ],
        Reconcile => [
            "Reconcile both subscribers for October 31. Sort by name and return one line per subscriber.",
            "Produce the October 31 reconciliation for both subscribers, one line each in name order.",
            "Return one reconciliation line per subscriber for October 31. Include both subscribers and order by name.",
            "List both subscribers in the October 31 reconciliation, sorted by name with a separate line for each.",
            "For October 31, deliver both subscribers’ reconciliation in ascending name order, one line per subscriber.",
            "Generate a separate October 31 reconciliation line for each of the two subscribers, ordered by name.",
        ].into_iter().map(str::to_owned).collect(),
    }
}

pub(super) fn variants(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    control: ScenarioControl,
) -> Result<Option<Vec<String>>> {
    use anyhow::Context;
    let language = node.language();
    let source = node.user_prompt.as_str();
    let mut envelope = String::from("{}");
    if node.session.channel.is_subagent() {
        anyhow::ensure!(
            language == ScenarioLanguage::English,
            "IPC control commissions are authored in English"
        );
    } else {
        super::super::apply_shift_handoff(
            &mut envelope,
            world.operational().context("missing control world")?,
            node.scenario.as_ref().context("missing control beat")?.beat,
            language,
        );
    }
    let (before, after) = envelope.split_once("{}").expect("handoff preserves body");
    let (before, bare, after) = source
        .strip_prefix(before)
        .and_then(|s| s.strip_suffix(after))
        .map(|s| (before, s, after))
        .unwrap_or(("", source, ""));
    let authored = super::super::dialogue::render_control(
        world,
        node,
        control,
        node.session.channel,
        language,
        OperationalPromptFlavor::Plain,
    )?
    .context("no public control at this beat")?;
    anyhow::ensure!(
        bare == authored.user_prompt,
        "public control source differs from its localized commission"
    );
    let (request, value) = public_request(language, bare)
        .with_context(|| format!("unknown public control request {source:?}"))?;
    let mut forms = vec![source.to_owned()];
    let bodies = if node.session.channel.is_subagent() {
        ipc_directives(request, value)
    } else {
        alternative_bodies(language, request, value)
    };
    forms.extend(
        bodies
            .into_iter()
            .map(|body| format!("{before}{body}{after}")),
    );
    Ok(Some(forms))
}
