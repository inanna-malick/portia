use super::*;
use crate::procedural_sql::OperationalSqlWorld;

pub(super) fn billing(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    retained: bool,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    let b = domains::billing::names(model);
    match beat {
        StoryBeat::Opening => anchors.extend([SqlLiteralToken::text(&b.focal), SqlLiteralToken::int(31)]),
        StoryBeat::Complication => anchors.push(SqlLiteralToken::int(2)),
        StoryBeat::Resolution => {}
    }
    if domains::billing::posting_columns(model).is_some() {
        return posted_request(model.partition, &b.focal, beat, retained, l);
    }
    let name = b.focal;
    match beat {
        StoryBeat::Opening => {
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

fn posted_request(
    partition: WorldPartition,
    name: &str,
    beat: StoryBeat,
    retained: bool,
    l: ScenarioLanguage,
) -> String {
    match beat {
        StoryBeat::Opening => {
            let units = match partition {
                WorldPartition::CalibrationTrain => say!(l; "pallets", "托盘数", "palés", "パレット数", "палет", "Paletten", "palettes", "palet"),
                WorldPartition::HeldOutEval => say!(l; "metered blocks", "计费块数", "bloques de cómputo", "従量課金ブロック数", "расчётных блоков", "Abrechnungsblöcke", "blocs de calcul", "blok komputasi"),
            };
            say!(l;
                "Using the non-voided posted statements for Saturday, October 31, how many {units} was {name} billed for and what was the total charge in cents?",
                "按已过账且未作废的账单，{name} 在10月31日星期六的{units}是多少？合计收费多少分？",
                "Según las facturas contabilizadas y no anuladas, ¿cuántos {units} se facturaron a {name} por el sábado 31 de octubre y por cuántos céntimos en total?",
                "計上済みで取り消されていない請求書を見ると、10月31日土曜日の {name} の{units}はいくつで、請求総額は何セントですか？",
                "Сколько {units} выставили клиенту {name} за субботу, 31 октября, по проведённым и неаннулированным счетам? Какова общая сумма в центах?",
                "Wie viele {units} wurden {name} für Samstag, den 31. Oktober, auf den gebuchten und nicht stornierten Rechnungen berechnet, und wie hoch war die Gesamtsumme in Cent?",
                "D’après les factures comptabilisées et non annulées, la facturation de {name} pour samedi 31 octobre représente combien de {units} et quel montant total en centimes ?",
                "Menurut tagihan yang sudah dibukukan dan tidak dibatalkan, berapa {units} yang ditagihkan kepada {name} untuk Sabtu, 31 Oktober, dan berapa totalnya dalam sen?")
        }
        StoryBeat::Complication => say!(l;
            "For the service on those statements, which tier applied on Saturday? What was its unit price when invoiced and as of Monday, November 2?",
            "这些账单上的周六服务适用哪个档位？开票时和11月2日周一记录的单价分别是多少？",
            "¿Qué tarifa correspondía al servicio del sábado en esas facturas? ¿Qué precio unitario constaba al facturar y el lunes 2 de noviembre?",
            "その請求書にある土曜日の利用にはどの料金区分が適用されましたか？ 請求時点と11月2日月曜日の時点の単価を教えてください。",
            "Какой тариф действовал для субботних услуг по этим счетам? Какую цену за единицу мы знали на дату выставления и на понедельник, 2 ноября?",
            "Welche Tarifstufe galt für die Samstagsleistung auf diesen Rechnungen? Welche Stückpreise waren bei Rechnungsstellung und am Montag, dem 2. November, bekannt?",
            "Quel tarif s’appliquait aux prestations du samedi sur ces factures ? Quel prix unitaire connaissait-on lors de la facturation, puis lundi 2 novembre ?",
            "Golongan tarif apa yang berlaku untuk layanan Sabtu pada tagihan tersebut? Berapa harga satuan yang tercatat saat penagihan dan pada Senin, 2 November?"),
        StoryBeat::Resolution if retained => say!(l;
            "With the correction on file by Monday, how much should we credit back on those Saturday statements, in cents?",
            "按截至周一登记的更正，这几张周六的账单一共应退多少分？",
            "Con la corrección registrada hasta el lunes, ¿cuántos céntimos debemos abonar por esas facturas del sábado?",
            "月曜日までに記録された訂正を適用すると、その土曜日の請求書全体に対して何セントを返金すべきですか？",
            "Сколько центов нужно вернуть по этим субботним счетам с учётом исправления, внесённого к понедельнику?",
            "Wie viele Cent müssen wir für diese Samstagsrechnungen nach der bis Montag erfassten Korrektur gutschreiben?",
            "Avec la correction enregistrée au plus tard lundi, combien de centimes faut-il créditer sur ces factures du samedi ?",
            "Dengan koreksi yang tercatat hingga Senin, berapa sen yang harus dikreditkan untuk tagihan Sabtu tersebut?"),
        StoryBeat::Resolution => say!(l;
            "With the corrections on record by Monday, what would the credit on those Saturday statements be under each possible tier, in cents?",
            "按截至周一登记的更正，分别算出每种可能档位下这几张周六的账单应退多少分。",
            "Con las correcciones registradas hasta el lunes, ¿cuántos céntimos habría que abonar por esas facturas del sábado en cada tarifa posible?",
            "月曜日までに記録された訂正を適用すると、その土曜日の請求書の返金額は料金区分ごとに何セントになりますか？",
            "Сколько центов пришлось бы вернуть по этим субботним счетам при каждом возможном тарифе с учётом исправлений, внесённых к понедельнику?",
            "Wie viele Cent ergäbe die Gutschrift für diese Samstagsrechnungen je möglicher Tarifstufe nach den bis Montag erfassten Korrekturen?",
            "Avec les corrections enregistrées au plus tard lundi, quel serait l’avoir en centimes sur ces factures du samedi pour chaque tarif possible ?",
            "Dengan koreksi yang tercatat hingga Senin, berapa kredit dalam sen untuk tagihan Sabtu tersebut pada tiap kemungkinan golongan tarif?"),
    }
}

pub(super) fn english_request(model: &OperationalSqlWorld, beat: StoryBeat, ipc: bool) -> Option<String> {
    let DbProjectionOp::Billing { retained_history } = model.state.projection else { return None };
    if (model.seed >> 8).is_multiple_of(2) { return None }
    let b = domains::billing::names(model);
    let (name, unit, customer) = (b.focal, b.unit, b.customer);
    if domains::billing::posting_columns(model).is_some() {
        return Some(match (ipc, beat) {
            (true, StoryBeat::Opening) => format!("Reconcile {name}'s non-voided posted statements for Saturday, October 31. Give the total {unit}s billed and total charge in cents."),
            (true, StoryBeat::Complication) => format!("Identify the {customer}'s Saturday tier on those statements. Compare the unit price at invoice issue with the price on record by Monday, November 2."),
            (true, StoryBeat::Resolution) if retained_history => "Calculate the credit on those Saturday statements in cents using the correction on record by Monday.".into(),
            (true, StoryBeat::Resolution) => "Calculate the credit on those Saturday statements under each possible tier. Give the amount in cents using corrections recorded by Monday.".into(),
            (false, StoryBeat::Opening) => format!("I'm reconciling {name}'s non-voided posted statements for Saturday, October 31. How many {unit}s were billed and how many cents were charged in total?"),
            (false, StoryBeat::Complication) => format!("Which tier covered the {customer}'s Saturday service on those statements? I'd like to compare the unit price at invoicing with what we knew by Monday, November 2."),
            (false, StoryBeat::Resolution) if retained_history => "With the correction on file by Monday, how many cents should we credit back on those Saturday statements?".into(),
            (false, StoryBeat::Resolution) => "How much credit would be due on those Saturday statements under each possible tier? Give me the amounts in cents using the corrections on file by Monday.".into(),
        });
    }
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
