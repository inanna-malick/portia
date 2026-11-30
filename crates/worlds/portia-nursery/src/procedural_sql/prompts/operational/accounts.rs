use super::*;
use crate::procedural_sql::OperationalSqlWorld;

pub(super) fn billing(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    retained: bool,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    match beat {
        StoryBeat::Opening => {
            let name = domains::billing::names(model).focal;
            anchors.extend([SqlLiteralToken::text(&name), SqlLiteralToken::int(31)]);
            match model.partition {
                WorldPartition::CalibrationTrain => say!(l;
                    "How many pallets did {name} ship on Saturday, October 31, and what was the total charge in cents?",
                    "{name} 在10月31日星期六发了多少托盘？总运费是多少分？",
                    "El sábado 31 de octubre, ¿cuántos palés envió {name} y cuánto se le cobró en total, en céntimos?",
                    "10月31日土曜日に {name} が発送したのは何パレットで、請求総額は何セントでしたか？",
                    "Сколько палет отправил {name} в субботу, 31 октября, и сколько всего центов ему начислили?",
                    "Wie viele Paletten hat {name} am Samstag, dem 31. Oktober, verschickt und wie hoch war die Gesamtrechnung in Cent?",
                    "Combien de palettes {name} a-t-il expédiées samedi 31 octobre et quel a été le montant total facturé en centimes ?",
                    "Pada Sabtu, 31 Oktober, berapa palet yang dikirim {name} dan berapa total tagihannya dalam sen?"),
                WorldPartition::HeldOutEval => say!(l;
                    "How many metered blocks did {name} use on Saturday, October 31, and what was the total charge in cents?",
                    "{name} 在10月31日星期六用了多少个计费块？一共收了多少分？",
                    "El sábado 31 de octubre, ¿cuántos bloques de cómputo consumió {name} y cuántos céntimos se le cobraron en total?",
                    "10月31日土曜日に {name} が使用した従量課金ブロック数と請求総額をセントで教えてください。",
                    "Сколько расчётных блоков использовал {name} в субботу, 31 октября, и сколько всего центов было начислено?",
                    "Wie viele Abrechnungsblöcke hat {name} am Samstag, dem 31. Oktober, verbraucht und wie hoch war die Rechnung insgesamt in Cent?",
                    "Combien de blocs de calcul {name} a-t-il consommés samedi 31 octobre et combien de centimes lui a-t-on facturés au total ?",
                    "Pada Sabtu, 31 Oktober, berapa blok komputasi yang dipakai {name} dan berapa total tagihannya dalam sen?"),
            }
        }
        StoryBeat::Complication => {
            anchors.push(SqlLiteralToken::int(2));
            say!(l; "For that customer's Saturday service, which tier applied and what were the unit prices known when invoiced and on Monday, November 2?",
                "这位客户周六用的是什么档位？开票时和11月2日周一记录的单价分别是多少？",
                "Para el servicio del sábado, ¿qué tarifa tenía ese cliente y qué precios unitarios constaban al facturar y el lunes 2 de noviembre?",
                "その顧客の土曜日の利用に適用された料金区分と、請求時点および11月2日月曜日の時点で分かっていた単価を教えてください。",
                "Какой тариф действовал для этого клиента в субботу и какая цена за единицу была известна на дату счёта и на понедельник, 2 ноября?",
                "Welche Tarifstufe galt für diesen Kunden am Samstag? Welche Stückpreise waren bei Rechnungsstellung und am Montag, dem 2. November, bekannt?",
                "Quel tarif s’appliquait à ce client pour samedi et quels prix unitaires connaissait-on à la date de facturation, puis lundi 2 novembre ?",
                "Untuk layanan pelanggan itu pada Sabtu, golongan tarif apa yang berlaku dan berapa harga satuan yang diketahui saat penagihan serta pada Senin, 2 November?")
        }
        StoryBeat::Resolution if retained => say!(l;
            "Including all of Saturday's bills for that customer, how much credit is due in cents using the correction on file by Monday?",
            "按截至周一登记的更正算上这位客户周六的所有账单，应退多少分？",
            "Con la corrección registrada hasta el lunes, ¿cuántos céntimos hay que abonar a ese cliente por todas sus facturas del sábado?",
            "月曜日までに記録された訂正を使うと、その顧客の土曜日の請求全体に対する返金額は何セントですか？",
            "Сколько центов нужно вернуть этому клиенту по всем субботним счетам с учётом исправления, внесённого к понедельнику?",
            "Wie viele Cent müssen wir diesem Kunden für sämtliche Samstagsrechnungen gutschreiben, wenn wir die bis Montag erfasste Korrektur anwenden?",
            "Avec la correction enregistrée au plus tard lundi, combien de centimes faut-il créditer à ce client pour l’ensemble de ses factures du samedi ?",
            "Dengan koreksi yang tercatat hingga Senin, berapa sen yang harus dikreditkan kepada pelanggan itu untuk semua tagihan Sabtu?"),
        StoryBeat::Resolution => say!(l;
            "For each possible tier, give that customer's Saturday credit in cents using corrections recorded by Monday.",
            "按周一之前（含周一）入账的更正，分别算出每种可能档位下，这位客户周六的账单应退多少分。",
            "Para cada tarifa posible, calcula en céntimos el abono del sábado de ese cliente con las correcciones registradas hasta el lunes inclusive.",
            "月曜日までに記録された訂正を使い、どの料金区分だったかによってその顧客の土曜日の返金額が何セントになるか示してください。",
            "Посчитайте для каждого возможного тарифа, сколько центов вернуть этому клиенту за субботу с учётом исправлений, внесённых по понедельник включительно.",
            "Nenne je möglicher Tarifstufe die Samstagsgutschrift dieses Kunden in Cent anhand der bis einschließlich Montag erfassten Korrekturen.",
            "Pour chaque tarif possible, calcule en centimes l’avoir du samedi de ce client avec les corrections enregistrées jusqu’à lundi inclus.",
            "Untuk tiap kemungkinan golongan tarif, hitung kredit Sabtu pelanggan itu dalam sen berdasarkan koreksi yang tercatat sampai dengan Senin."),
    }
}

pub(super) fn english_request(model: &OperationalSqlWorld, beat: StoryBeat, ipc: bool) -> Option<String> {
    let DbProjectionOp::Billing { retained_history } = model.state.projection else { return None };
    if (model.seed >> 8).is_multiple_of(2) { return None }
    let b = domains::billing::names(model);
    let (name, unit, customer) = (b.focal, b.unit, b.customer);
    Some(match beat {
        StoryBeat::Opening if ipc => format!("Reconcile {name}'s October 31 billing: total {unit}s and total charge in cents for Saturday."),
        StoryBeat::Complication if ipc => format!("Identify the {customer}'s Saturday tier. Compare its unit price at invoice issue with the price known by Monday, November 2."),
        StoryBeat::Resolution if ipc && retained_history => format!("Calculate the Saturday credit in cents for all of the {customer}'s bills using corrections on record by Monday."),
        StoryBeat::Resolution if ipc => format!("Price the {customer}'s Saturday credit under each possible tier. Return cents per tier using corrections recorded by Monday."),
        StoryBeat::Opening => format!("I'm checking Saturday's bill for {name}. For October 31, what quantity of {unit}s was billed, and how many cents were charged in total?"),
        StoryBeat::Complication => format!("I want to compare Saturday's pricing at two points in time. Which tier covered that {customer} on Saturday? Show its unit price as known when the invoice went out, alongside the price on record by Monday, November 2."),
        StoryBeat::Resolution if retained_history => format!("Apply Monday's pricing correction on paper to all of that {customer}'s Saturday bills. What credit, in cents, does that come to?"),
        StoryBeat::Resolution => format!("What would that {customer}'s Saturday credit come to under each possible tier? Give the amounts in cents using the corrections on record by Monday."),
    })
}
