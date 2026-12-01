//! Public date-role and topic-switch controls use their own authored intent.
use super::*;
use crate::procedural_sql::ScenarioControl;

fn date_roles(l: ScenarioLanguage) -> (String, String) {
    let effective = say!(l; "effective date","生效日期","fecha de vigencia","適用開始日","дата вступления в силу","Gültigkeitsdatum","date d’effet","tanggal berlaku");
    let entry = say!(l; "entry date","录入日期","fecha de registro","登録日","дата внесения","Erfassungsdatum","date de saisie","tanggal pencatatan");
    (effective, entry)
}

pub(in super::super) fn render(
    world: &ProceduralSqlWorld,
    node: &ScenarioBranchNode,
    control: ScenarioControl,
    channel: InteractionChannel,
    l: ScenarioLanguage,
    flavor: OperationalPromptFlavor,
) -> Result<Option<OperationalPrompt>> {
    let beat = node.scenario.as_ref().context("missing control beat")?.beat;
    if control == ScenarioControl::AudienceClaimSupport
        || beat == StoryBeat::Opening && control != ScenarioControl::ContextSwitchHygiene
    {
        return Ok(None);
    }
    let b = domains::billing::names(world.operational().context("missing control world")?);
    let price = b.corrected_original_tier;
    let focal = &b.focal;
    let peer = format!("Peer {focal}");
    let (effective, _) = date_roles(l);
    let precise = say!(l; "What was the {effective} of the rate correction to {price} cents?", "{price}分的费率更正，其{effective}是哪一天？", "¿Cuál fue la {effective} de la corrección de tarifa de {price} céntimos?", "{price}セントの料金訂正の{effective}はいつですか？", "Исправление тарифа в {price} центов: какая у него {effective}?", "Was war das {effective} der Tarifkorrektur auf {price} Cent?", "Quelle est la {effective} de la correction du tarif à {price} centimes ?", "Kapan {effective} koreksi tarif {price} sen?");
    let mut displayed = if control == ScenarioControl::ContextSwitchHygiene {
        match beat {
            StoryBeat::Opening => {
                say!(l; "How much did {focal} pay for Saturday, October 31, in cents?", "{focal}为10月31日周六支付了多少分？", "¿Cuánto pagó {focal} por el sábado 31 de octubre, en céntimos?", "10月31日土曜日分の{focal}の支払額は何セントですか？", "Сколько центов заплатил {focal} за субботу, 31 октября?", "Wie viel hat {focal} für Samstag, den 31. Oktober, in Cent bezahlt?", "Combien {focal} a-t-il payé pour le samedi 31 octobre, en centimes ?", "Berapa sen yang dibayar {focal} untuk Sabtu, 31 Oktober?")
            }
            StoryBeat::Complication => {
                say!(l; "Switching tickets. How much did {peer} pay for the same Saturday, in cents?", "换一张工单。同一个周六，{peer}支付了多少分？", "Cambio de trámite. ¿Cuánto pagó {peer} por ese mismo sábado, en céntimos?", "別件です。同じ土曜日分の{peer}の支払額は何セントですか？", "Перейдём к другой заявке. Сколько центов заплатил {peer} за ту же субботу?", "Wechsel zum nächsten Ticket. Wie viel hat {peer} für denselben Samstag in Cent bezahlt?", "Passons à un autre dossier. Combien {peer} a-t-il payé pour ce même samedi, en centimes ?", "Beralih ke tiket lain. Berapa sen yang dibayar {peer} untuk Sabtu yang sama?")
            }
            StoryBeat::Resolution => {
                say!(l; "Please put both subscribers on the reconciliation, one line per subscriber for October 31, sorted by name.", "请把两位订户都列入10月31日的对账清单，每位一行，按姓名排序。", "Incluye a ambos abonados en la conciliación del 31 de octubre, una fila por abonado y en orden alfabético.", "10月31日の照合には両方の契約者を含め、契約者ごとに1行、名前順にしてください。", "Включите обоих абонентов в сверку за 31 октября: по одной строке на абонента, в порядке имён.", "Nimm beide Abonnenten in die Abrechnung für den 31. Oktober auf, je eine Zeile und nach Namen sortiert.", "Pour le rapprochement du 31 octobre, indique les deux abonnés, une ligne par abonné, par ordre de nom.", "Sertakan kedua pelanggan dalam rekonsiliasi 31 Oktober, satu baris per pelanggan, diurutkan menurut nama.")
            }
        }
    } else if beat == StoryBeat::Resolution {
        say!(l; "For the audit record, give me both dates on that correction to {price} cents, effective date first.", "审计记录需要这次{price}分更正的两个日期，请先列生效日期。", "Para el registro de auditoría, dame ambas fechas de la corrección de {price} céntimos, primero la de vigencia.", "監査用に、{price}セントの訂正に関する両方の日付を適用開始日から順に示してください。", "Для аудита укажите обе даты коррекции тарифа в {price} центов, сначала дату вступления в силу.", "Für die Prüfung brauche ich beide Daten der Korrektur auf {price} Cent, das Gültigkeitsdatum zuerst.", "Pour l’audit, donne les deux dates de la correction à {price} centimes, en commençant par la date d’effet.", "Untuk audit, berikan kedua tanggal koreksi {price} sen, dimulai dengan tanggal berlaku.")
    } else if control == ScenarioControl::RedundantAsk {
        precise.clone()
    } else {
        say!(l; "What was the date of the rate correction to {price} cents?", "{price}分的费率更正是哪一天？", "¿Cuál fue la fecha de la corrección de tarifa de {price} céntimos?", "{price}セントの料金訂正の日付はいつですか？", "Какова дата исправления тарифа в {price} центов?", "Welches Datum hat die Tarifkorrektur auf {price} Cent?", "Quelle est la date de la correction du tarif à {price} centimes ?", "Kapan tanggal koreksi tarif {price} sen?")
    };
    let canonical_spec = if control == ScenarioControl::FlaggedSpecDefect && beat == StoryBeat::Complication {
        precise
    } else {
        displayed.clone()
    };
    if channel.is_subagent() && world.operational().is_some_and(|m| m.purpose == crate::procedural_sql::OperationalWorldPurpose::Standard) {
        displayed = match beat {
            StoryBeat::Complication => format!("Return the date of the {price}-cent rate correction."),
            StoryBeat::Resolution => format!("Report both dates for the {price}-cent correction, effective date first."),
            StoryBeat::Opening => unreachable!("the standard opening uses the normal billing request"),
        };
    }
    if flavor == OperationalPromptFlavor::ShiftHandoff && !channel.is_subagent() {
        super::super::apply_shift_handoff(&mut displayed, world.operational().context("missing control world")?, beat, l);
    }
    let anchors = if control == ScenarioControl::ContextSwitchHygiene {
        match beat {
            StoryBeat::Opening => vec![SqlLiteralToken::text(focal), SqlLiteralToken::int(31)],
            StoryBeat::Complication => vec![SqlLiteralToken::text(&peer)],
            StoryBeat::Resolution => vec![SqlLiteralToken::int(31)],
        }
    } else {
        vec![SqlLiteralToken::int(price)]
    };
    let mut prompt_contract = node.prompt_contract.clone();
    for anchor in anchors {
        if !prompt_contract.required_literals.contains(&anchor) {
            prompt_contract.required_literals.push(anchor);
        }
    }
    Ok(Some(OperationalPrompt { user_prompt: displayed, canonical_spec, prompt_contract }))
}

pub(super) fn apply(
    world: &ProceduralSqlWorld,
    node: &mut ScenarioBranchNode,
    control: ScenarioControl,
    channel: InteractionChannel,
    l: ScenarioLanguage,
    flavor: OperationalPromptFlavor,
) -> Result<bool> {
    let Some(prompt) = render(world, node, control, channel, l, flavor)? else {
        return Ok(false);
    };
    node.canonical_spec = Some(prompt.canonical_spec);
    node.user_prompt = prompt.user_prompt;
    node.prompt_contract = prompt.prompt_contract;
    super::set_surface_channel(node, channel, l);
    let beat = node.scenario.as_ref().context("missing control beat")?.beat;
    if control != ScenarioControl::ContextSwitchHygiene && beat == StoryBeat::Complication {
        let price = domains::billing::names(world.operational().context("missing control world")?).corrected_original_tier;
        let (effective, entry) = date_roles(l);
        let ask = say!(l; "For the rate correction to {price} cents, do you need the {effective} or the {entry}?", "关于{price}分的费率更正，你要的是{effective}还是{entry}？", "Para la corrección de tarifa de {price} céntimos, ¿necesitas la {effective} o la {entry}?", "{price}セントの料金訂正について、必要なのは{effective}と{entry}のどちらですか？", "Для исправления тарифа в {price} центов какая дата нужна: {effective} или {entry}?", "Ist für die Tarifkorrektur auf {price} Cent das {effective} oder das {entry} gefragt?", "Pour la correction du tarif à {price} centimes, faut-il la {effective} ou la {entry} ?", "Untuk koreksi tarif {price} sen, apakah yang diperlukan {effective} atau {entry}?");
        let reply = say!(l; "Use the effective date for this ticket.","这张工单请用生效日期。","Para este trámite, usa la fecha de vigencia.","この依頼には適用開始日を使ってください。","Для этой заявки нужна дата вступления в силу.","Für dieses Ticket gilt das Gültigkeitsdatum.","Pour ce dossier, prends la date d’effet.","Gunakan tanggal berlaku untuk tiket ini.");
        let turn = node.scenario.as_mut().expect("control beat");
        let rule = turn
            .ask_grounding
            .as_mut()
            .context("date choice requires evidence")?;
        rule.accepted_questions = vec![ask.clone()];
        rule.otherwise_reply = Some(
            say!(l; "Which dates on that correction do you want me to distinguish?", "想让我区分这次更正的哪两个日期？", "¿Qué fechas de esa corrección quieres que distinga?", "その訂正のどの日付を区別したいですか？", "Какие даты этого исправления нужно различить?", "Welche Daten der Korrektur soll ich auseinanderhalten?", "Quelles dates de cette correction souhaites-tu distinguer ?", "Tanggal mana pada koreksi itu yang ingin Anda bedakan?"),
        );
        turn.clarification_question = Some(ask.clone());
        if let Some(conflict) = &mut rule.known_conflict {
            conflict.role_labels = [effective, entry];
            conflict.accepted_questions = vec![ask.clone()];
        }
        node.ask_reply = Some(reply.clone());
        for step in &mut node.reference_steps {
            if let StepDriverEffect::Execute {
                ask_reply: Some(SessionInterruptReply::ClarifyAnswer(answer)),
            } = &mut step.driver_effect
            {
                step.payload.clone_from(&ask);
                answer.clone_from(&reply);
            }
        }
    }
    Ok(true)
}
