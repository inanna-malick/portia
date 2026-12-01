use super::*;

fn ipc(model: &OperationalSqlWorld, beat: StoryBeat) -> Vec<String> {
    let b = domains::billing::names(model);
    let name = b.focal;
    let posted = domains::billing::posting_columns(model).is_some();
    let retained = !matches!(
        model.state.projection,
        DbProjectionOp::Billing {
            retained_history: false
        }
    );
    match beat {
        StoryBeat::Opening => {
            let units = b.unit;
            let qty = if posted {
                format!("{units}s billed")
            } else if model.partition == WorldPartition::CalibrationTrain {
                "pallets shipped".into()
            } else {
                "metered blocks used".into()
            };
            let basis = if posted {
                " Include only posted statements that were not voided."
            } else {
                ""
            };
            directives![
                "Reconcile billing for {name} on Saturday, October 31. Return total {qty} and total charges in cents.{basis}",
                "Calculate the number of {qty} by {name} for Saturday, October 31, and the full billed amount in cents.{basis}",
                "Produce a Saturday billing summary for {name} on October 31, with the {qty} figure and aggregate charge in cents.{basis}",
                "Determine the total quantity of {qty} and the corresponding total bill in cents for {name} on Saturday, October 31.{basis}",
                "Report both October 31 totals for {name}: {qty} and cents charged for Saturday service.{basis}",
                "For {name}, aggregate the Saturday, October 31 billing in two measures: {qty} and total charge in cents.{basis}",
            ]
        }
        StoryBeat::Complication => {
            let subject = if posted {
                "the Saturday service on those statements"
            } else {
                "that customer's Saturday service"
            };
            directives![
                "Identify the tier for {subject}. Compare its unit price as known when invoiced and as of Monday, November 2.",
                "For {subject}, report the applicable tier and both unit prices: the one known on the invoice date and the one known on Monday, November 2.",
                "Reconcile pricing for {subject}. Return the effective tier with the unit price at invoice issue and the unit price on record by Monday, November 2.",
                "Determine which tier applied to {subject} and price it at both knowledge dates, invoice issuance and Monday, November 2.",
                "Provide the tier covering {subject} and the unit price recorded at each cutoff: billing time and Monday, November 2.",
                "Resolve the historical tier for {subject}. Report how its unit price appeared at invoicing alongside the price known on Monday, November 2.",
            ]
        }
        StoryBeat::Resolution => {
            let bills = if posted {
                "those Saturday statements"
            } else {
                "all of that customer's Saturday bills"
            };
            if retained {
                directives![
                "Calculate the credit in cents for {bills} using corrections on file by Monday.",
                "Report the amount due back on {bills}, expressed in cents, under the corrections recorded by Monday.",
                "Reprice {bills} on paper using the correction known by Monday. Return the total credit in cents.",
                "Determine the total credit applicable to {bills} as of the corrections recorded by Monday. Use cents.",
                "Provide the difference due as a credit in cents on {bills} based on corrections on record by Monday.",
                "Evaluate the correction on file by Monday against {bills} and report the resulting credit amount in cents.",
            ]
            } else {
                directives![
                "Calculate the credit on {bills} separately under each possible tier, in cents, using corrections recorded by Monday.",
                "Price {bills} under every possible tier using the corrections on file by Monday. Return one credit amount in cents per tier.",
                "Report the possible credits in cents for {bills}, keeping tiers separate and using the Monday correction cutoff.",
                "Determine how much credit would be due on {bills} in each tier case. Use cents and corrections recorded by Monday.",
                "Evaluate each possible tier for {bills} against corrections on record by Monday. Provide its credit in cents.",
                "Reconcile {bills} under alternative tier assignments. Give the amount due back in cents for each possible tier using corrections recorded by Monday.",
            ]
            }
        }
    }
}

pub(super) fn variants(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
    channel: InteractionChannel,
) -> Vec<String> {
    if channel.is_subagent() {
        return ipc(model, beat);
    }
    let name = domains::billing::names(model).focal;
    let posted = domains::billing::posting_columns(model).is_some();
    let retained = !matches!(
        model.state.projection,
        DbProjectionOp::Billing {
            retained_history: false
        }
    );
    match beat {
        StoryBeat::Opening => {
            let unit = if model.partition == WorldPartition::CalibrationTrain {
                say!(l; "pallets", "托盘", "palés", "パレット", "палет", "Paletten", "palettes", "palet")
            } else {
                say!(l; "metered blocks", "计费块", "bloques de cómputo", "従量課金ブロック", "расчётных блоков", "Abrechnungsblöcke", "blocs de calcul", "blok komputasi")
            };
            let policy = if posted {
                say!(l; "Only include posted statements that weren't voided.", "只算已入账且未作废的账单。", "Incluye solo las facturas contabilizadas y no anuladas.", "計上済みで取消されていない請求書だけを含めてください。", "Учитывайте только проведённые и не аннулированные счета.", "Berücksichtige nur gebuchte, nicht stornierte Rechnungen.", "Ne compte que les factures comptabilisées et non annulées.", "Hitung hanya tagihan yang sudah dibukukan dan tidak dibatalkan.")
            } else {
                String::new()
            };
            let scopes = [
                say!(l;
            "I’m reconciling the billing for {name} for Saturday, October 31. {policy}",
            "我在核对{name}星期六10月31日的账单。{policy}",
            "Estoy conciliando la facturación de {name} del sábado 31 de octubre. {policy}",
            "{name} の10月31日土曜日分の請求を照合しています。{policy}",
            "Сверяю начисления для {name} за субботу, 31 октября. {policy}",
            "Ich gleiche die Abrechnung für {name} für Samstag, den 31. Oktober, ab. {policy}",
            "Je rapproche la facturation de {name} pour samedi 31 octobre. {policy}",
            "Saya sedang merekonsiliasi tagihan {name} untuk Sabtu, 31 Oktober. {policy}"),
                say!(l;
            "Could you check the Saturday billing for {name}? I need the figures for October 31. {policy}",
            "帮我看看{name}的周六账单，就是10月31日那天的。{policy}",
            "¿Me compruebas la facturación de {name} del sábado, el 31 de octubre? {policy}",
            "{name} の土曜日、10月31日分の請求を確認してもらえますか。{policy}",
            "Проверьте субботние счета для {name}, за 31 октября. {policy}",
            "Kannst du die Samstagsabrechnung von {name} für den 31. Oktober prüfen? {policy}",
            "Peux-tu vérifier les factures de {name} pour le samedi 31 octobre ? {policy}",
            "Bisa cek penagihan hari Sabtu untuk {name}? Tanggalnya 31 Oktober. {policy}"),
            ];
            if !posted {
                let quantity = if model.partition == WorldPartition::CalibrationTrain {
                    say!(l; "pallets shipped", "发出的托盘数", "palés enviados", "発送パレット数", "отправленных палет", "versandte Paletten", "palettes expédiées", "palet yang dikirim")
                } else {
                    say!(l; "metered blocks used", "使用的计费块数", "bloques de cómputo consumidos", "使用した従量課金ブロック数", "использованных расчётных блоков", "genutzte Abrechnungsblöcke", "blocs de calcul consommés", "blok komputasi yang dipakai")
                };
                return bodies(
                    scopes,
                    [
                        say!(l; "What totals do we have for {quantity} and for charges in cents?", "请给我{quantity}的合计以及账单总额（分）。", "¿Qué totales tenemos de {quantity} y de importes facturados en céntimos?", "{quantity} の合計と請求総額（セント）を教えてください。", "Сколько всего {quantity} и сколько центов начислено?", "Welche Summen stehen für {quantity} und Rechnungsbetrag in Cent an?", "Quels sont les totaux des {quantity} et des frais facturés en centimes ?", "Berapa total {quantity} dan berapa total biaya dalam sen?"),
                        say!(l; "Could you give me the figures for {quantity} alongside the total amount charged in cents?", "能把{quantity}和收费总额（分）并排列给我吗？", "¿Me das la cifra de {quantity} junto al importe total facturado en céntimos?", "{quantity} と、合計で何セント請求されたかを並べてください。", "Покажите количество {quantity} и общую сумму начислений в центах.", "Kannst du die Anzahl für {quantity} neben dem gesamten Rechnungsbetrag in Cent nennen?", "Peux-tu me donner le nombre de {quantity} avec le montant total facturé en centimes ?", "Bisa berikan jumlah {quantity} bersama total tagihan dalam sen?"),
                        say!(l; "I need both the number of {quantity} and the amount of the bill in cents.", "我需要{quantity}，还有全部账单加起来多少分。", "Necesito el número de {quantity} y el importe de la factura en céntimos.", "{quantity} と、請求額合計が何セントだったかを知りたいです。", "Нужны число {quantity} и общий счёт в центах.", "Ich brauche die Anzahl für {quantity} und die Rechnungssumme in Cent.", "Il me faut le nombre de {quantity} et le montant de la facture en centimes.", "Saya perlu jumlah {quantity} serta jumlah tagihan dalam sen."),
                    ],
                );
            }
            bodies(
                scopes,
                [
                    say!(l;
            "How many {unit} were billed, and how many cents was the total charge?",
            "计了多少{unit}，合计收费多少分？",
            "¿Cuántos {unit} se facturaron y cuántos céntimos se cobraron en total?",
            "{unit} の請求数量と請求総額は何セントですか？",
            "Сколько {unit} вошло в счета и сколько центов начислили всего?",
            "Wie viele {unit} wurden berechnet und wie viele Cent kosteten sie insgesamt?",
            "Combien de {unit} ont été facturés et pour quel montant total en centimes ?",
            "Berapa {unit} yang ditagihkan dan berapa total biayanya dalam sen?"),
                    say!(l;
            "I need the total quantity of {unit} and the full amount billed in cents.",
            "我需要{unit}的数量合计，以及账单总额，金额按分算。",
            "Necesito el total de {unit} y el importe total facturado en céntimos.",
            "請求された {unit} の総数と、セント単位の総請求額が必要です。",
            "Нужны общее число {unit} и полная сумма счёта в центах.",
            "Ich brauche die Gesamtzahl der berechneten {unit} und den Rechnungsbetrag in Cent.",
            "Il me faut le total des {unit} facturés ainsi que la somme facturée en centimes.",
            "Saya perlu jumlah keseluruhan {unit} serta total tagihannya dalam sen."),
                    say!(l;
            "What should the two billing totals show for {unit} and for cents charged?",
            "对账时，{unit}总数和账单费用（分）这两项应填多少？",
            "¿Qué totales anoto en las casillas de {unit} y de céntimos cobrados?",
            "集計表の {unit} 数と請求額（セント）にそれぞれいくつと記入すればいいですか？",
            "Какие итоги внести в графы количества {unit} и суммы начислений в центах?",
            "Welche Summen trage ich für abgerechnete {unit} und Rechnungsbetrag in Cent ein?",
            "Quels totaux dois-je saisir pour les {unit} et pour les centimes facturés ?",
            "Berapa angka untuk kolom jumlah {unit} dan kolom total tagihan dalam sen?"),
                ],
            )
        }
        StoryBeat::Complication => bodies(
            [
                say!(l;
            "I’m checking the pricing for that customer’s Saturday service.",
            "我在查这位客户周六服务的定价。",
            "Estoy revisando el precio del servicio del sábado de ese cliente.",
            "その顧客の土曜日分の料金を確認しています。",
            "Сверяю тарифы для субботних услуг этого клиента.",
            "Ich prüfe die Preise für die Samstagsleistung dieses Kunden.",
            "Je vérifie la tarification du service de samedi pour ce client.",
            "Saya sedang memeriksa tarif layanan pelanggan itu pada Sabtu."),
                say!(l;
            "Let’s go back to the Saturday service on those bills.",
            "我们回到那几张账单上的周六服务。",
            "Volvamos al servicio del sábado que figura en esas facturas.",
            "その請求書の土曜日のサービスに戻ります。",
            "Вернёмся к субботним услугам по этим счетам.",
            "Schauen wir noch einmal auf die Samstagsleistung dieser Rechnungen.",
            "Revenons à la prestation du samedi sur ces factures.",
            "Kembali ke layanan hari Sabtu pada tagihan itu."),
            ],
            [
                say!(l;
            "Which tier applied? Compare the unit price known when invoiced with the one known on Monday, November 2.",
            "当时适用哪个档位？请比较开票时和11月2日周一已知的单价。",
            "¿Qué tarifa correspondía? Compara el precio unitario conocido al facturar con el conocido el lunes 2 de noviembre.",
            "適用区分と、請求時に分かっていた単価、11月2日月曜日時点で分かっていた単価を教えてください。",
            "Какой тариф действовал? Сравните цену за единицу, известную при выставлении счёта, с известной в понедельник, 2 ноября.",
            "Welche Tarifstufe galt? Vergleiche den bei Rechnungsstellung bekannten Stückpreis mit dem Stand am Montag, dem 2. November.",
            "Quel tarif s’appliquait ? Compare le prix unitaire connu à la facturation avec celui connu lundi 2 novembre.",
            "Golongan tarif apa yang berlaku? Bandingkan harga satuan yang diketahui saat penagihan dengan yang diketahui pada Senin, 2 November."),
                say!(l;
            "Show me its tier and the unit prices at two points: issue of the invoice and Monday, November 2.",
            "请列出当时的档位，以及开票时和11月2日周一记录的单价。",
            "Dame la tarifa aplicable y los precios unitarios según se conocían al emitir la factura y el lunes 2 de noviembre.",
            "料金区分と、請求書発行時点および11月2日月曜日時点で判明していた単価を並べてください。",
            "Покажите тариф и цену за единицу в двух срезах: что было известно при выставлении счёта и что в понедельник, 2 ноября.",
            "Nenne die Tarifstufe und die jeweils bekannten Stückpreise bei Ausstellung der Rechnung und am Montag, dem 2. November.",
            "Indique-moi le tarif applicable et les prix unitaires connus à l’émission de la facture, puis lundi 2 novembre.",
            "Tunjukkan golongan tarif serta harga satuan menurut informasi saat faktur diterbitkan dan pada Senin, 2 November."),
                say!(l;
            "What tier was the service on, and what did we know the unit price to be at invoicing and by Monday, November 2?",
            "服务按哪个档位计费？开票时我们掌握的单价是多少，到11月2日周一又是多少？",
            "¿En qué tarifa estaba el servicio? ¿Qué precio por unidad conocíamos al facturar y qué precio conocíamos el lunes 2 de noviembre?",
            "サービスはどの区分で、単価は請求時点と11月2日月曜日時点でそれぞれいくらと把握していましたか？",
            "Какая категория применялась к услуге и какая цена за единицу была нам известна при выставлении счёта и к понедельнику, 2 ноября?",
            "In welcher Tarifstufe lag die Leistung und welchen Einheitspreis kannten wir beim Fakturieren sowie am Montag, dem 2. November?",
            "À quel tarif relevait ce service, et quel prix unitaire connaissait-on lors de la facturation, puis lundi 2 novembre ?",
            "Layanan itu memakai golongan mana, dan berapa harga satuan yang kita ketahui saat penagihan dan pada Senin, 2 November?"),
            ],
        ),
        StoryBeat::Resolution => {
            let mut scopes = [
                say!(l;
            "Use the pricing corrections on file by Monday for all of that customer’s Saturday bills.",
            "请按截至周一登记的价格更正核算这位客户周六的全部账单。",
            "Aplica sobre el papel las correcciones registradas hasta el lunes a todas las facturas del sábado de ese cliente.",
            "月曜日までに記録された価格訂正に基づき、その顧客の土曜日分の全請求を対象にしてください。",
            "Для всех субботних счетов этого клиента возьмите исправления цен, внесённые по понедельник включительно.",
            "Rechne für sämtliche Samstagsrechnungen dieses Kunden mit den bis einschließlich Montag erfassten Preiskorrekturen.",
            "Prends les corrections de prix enregistrées au plus tard lundi pour toutes les factures du samedi de ce client.",
            "Gunakan koreksi harga yang tercatat hingga Senin untuk semua tagihan Sabtu pelanggan itu."),
                say!(l;
            "I’m working out the credit for the whole of that customer’s Saturday billing using the corrections recorded by Monday.",
            "我想根据截至周一记录的更正，算出这位客户周六所有账单的抵扣额。",
            "Quiero calcular el abono por toda la facturación del sábado de ese cliente con las correcciones registradas hasta el lunes.",
            "月曜日までの訂正を使って、その顧客の土曜日の請求全体への返金を計算したいです。",
            "Считаю возврат по всем субботним счетам этого клиента с учётом исправлений, внесённых к понедельнику.",
            "Ich ermittle die Gutschrift für die gesamte Samstagsabrechnung dieses Kunden mit den bis Montag dokumentierten Korrekturen.",
            "Je calcule l’avoir sur toute la facturation du samedi de ce client avec les corrections enregistrées au plus tard lundi.",
            "Saya menghitung kredit untuk seluruh tagihan Sabtu pelanggan itu memakai koreksi yang sudah tercatat hingga Senin."),
            ];
            if posted {
                // The prior turn selected posted, non-voided statements. The credit
                // belongs to those statements, not to unrelated bills from the same day.
                scopes = [
                    say!(l; "Use the corrections on record by Monday for those Saturday statements.", "只看刚才周六的那些账单，按截至周一登记的更正核算。", "Para esas facturas del sábado, usa las correcciones registradas hasta el lunes.", "先ほどの土曜日の請求書には、月曜日までに記録された訂正を使ってください。", "Для тех субботних счетов возьмите исправления, внесённые к понедельнику.", "Nimm für jene Samstagsrechnungen die bis Montag erfassten Korrekturen.", "Pour ces factures du samedi, utilise les corrections enregistrées au plus tard lundi.", "Untuk tagihan Sabtu yang tadi, gunakan koreksi yang tercatat hingga Senin."),
                    say!(l; "I’m calculating the credit on those Saturday statements based on the corrections we knew about by Monday.", "我想按截至周一记录的更正核算刚才那些周六账单的抵扣额。", "Calculo el abono de esas facturas del sábado con las correcciones que ya constaban el lunes.", "月曜日までに分かっていた訂正を使い、その土曜日の請求書分の返金を計算したいです。", "Рассчитываю возврат по тем субботним счетам с учётом исправлений, зарегистрированных к понедельнику.", "Ich berechne die Gutschrift für diese Samstagsrechnungen nach dem Korrekturstand vom Montag.", "Je calcule l’avoir sur ces factures du samedi à partir des corrections connues au plus tard lundi.", "Saya sedang menghitung kredit untuk tagihan Sabtu tersebut berdasarkan koreksi yang sudah tercatat hingga Senin."),
                ];
            }
            if retained {
                bodies(
                    scopes,
                    [
                        say!(l;
            "How much credit is due in cents?",
            "应抵扣多少分？",
            "¿Cuántos céntimos de abono corresponden?",
            "返金額は何セントですか？",
            "Сколько центов причитается к возврату?",
            "Wie viele Cent sind gutzuschreiben?",
            "Quel est le montant de l’avoir en centimes ?",
            "Berapa sen kredit yang menjadi hak pelanggan?"),
                        say!(l;
            "What amount should I put on the credit calculation, in cents?",
            "抵扣额那一栏按分该填多少？",
            "¿Qué importe en céntimos anoto en el cálculo del abono?",
            "返金見積りには何セントと記入すればいいですか？",
            "Какую сумму в центах указать в расчёте возврата?",
            "Welchen Betrag in Cent trage ich für die Gutschrift ein?",
            "Combien de centimes dois-je inscrire au calcul de l’avoir ?",
            "Berapa sen yang perlu saya isi sebagai jumlah kredit?"),
                        say!(l;
            "Could you total up the credit and give me the figure in cents?",
            "请把应抵扣的金额加总，按分告诉我。",
            "¿Me sumas el abono y me das la cifra en céntimos?",
            "返金の合計をセントで教えてください。",
            "Подсчитайте, пожалуйста, общую сумму возврата в центах.",
            "Kannst du die Gutschrift summieren und mir den Betrag in Cent nennen?",
            "Peux-tu me donner le total de l’avoir, en centimes ?",
            "Tolong jumlahkan kreditnya dan berikan angkanya dalam sen."),
                    ],
                )
            } else {
                bodies(
                    scopes,
                    [
                        say!(l;
            "How much would the credit be in cents under each possible tier?",
            "分别按每个可能的档位，应抵扣多少分？",
            "¿Cuántos céntimos corresponderían a cada tarifa posible?",
            "考えられる区分ごとの返金額は何セントですか？",
            "Сколько центов составил бы возврат при каждом возможном тарифе?",
            "Wie viele Cent wären es je möglicher Tarifstufe?",
            "Quel serait l’avoir en centimes pour chaque tarif possible ?",
            "Berapa sen kredit untuk tiap kemungkinan golongan tarif?"),
                        say!(l;
            "Could you break the amount down by possible tier so I have a credit in cents for each case?",
            "把各种可能档位的抵扣额分别列出来，每个都按分算。",
            "Desglosa por tarifa posible el abono en céntimos de cada caso.",
            "可能な料金区分をそれぞれ当てはめて、各場合の返金額をセントで示してください。",
            "Покажите отдельно для каждого возможного тарифа сумму возврата в центах.",
            "Bitte rechne jede mögliche Tarifstufe durch und nenne jeweils die Gutschrift in Cent.",
            "Peux-tu chiffrer séparément en centimes l’avoir correspondant à chacun des tarifs possibles ?",
            "Tolong hitungkan kredit dalam sen secara terpisah untuk setiap golongan tarif yang mungkin."),
                        say!(l;
            "I need a separate credit figure in cents for every tier that might have applied.",
            "每一种可能适用的档位，我都需要单独的抵扣金额，单位是分。",
            "Necesito un importe en céntimos por cada tarifa que pudo aplicarse.",
            "適用の可能性がある区分ごとに、セント単位の返金額が必要です。",
            "Нужна отдельная сумма возврата в центах для каждого тарифа, который мог действовать.",
            "Für jede Tarifstufe, die gegolten haben könnte, brauche ich einen eigenen Centbetrag.",
            "Il me faut un montant d’avoir distinct en centimes pour chaque tarif qui aurait pu s’appliquer.",
            "Saya perlu angka kredit tersendiri dalam sen untuk setiap golongan tarif yang mungkin berlaku."),
                    ],
                )
            }
        }
    }
}
