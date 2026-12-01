use super::*;
use crate::procedural_sql::ReceiptEvidence;

pub(super) fn ipc(model: &OperationalSqlWorld, beat: StoryBeat) -> Vec<String> {
    let DbProjectionOp::Receiving { evidence } = model.state.projection else {
        unreachable!("receiving commission")
    };
    let t = Tracer::from_world(model);
    let bay = format!("Bay {}", t.site);
    let sku = format!("PAL-{}", t.tag);
    let receipt = t.receipt_a();
    let movement = t.movement() + 1;
    match beat {
        StoryBeat::Opening => directives![
            "Report the shift 7 pallet receipt count and the total units received for {sku} at {bay}.",
            "Reconcile receiving at {bay} for {sku} on shift 7. Return the number of pallet receipts and the sum of units received.",
            "Count pallet receipts for {sku}, {bay}, shift 7, and provide the corresponding total received quantity.",
            "Produce the shift 7 receiving totals for {sku} at {bay}, giving both pallet receipt count and unit count.",
            "Calculate how many pallet receipts and how many units arrived for {sku} at {bay} in shift 7.",
            "Summarize shift 7 receipts for {sku} at {bay} as a pallet-receipt count alongside total units received.",
        ],
        StoryBeat::Complication => directives![
            "Receipt {receipt} lacks scanner acknowledgment. Before retry, determine whether the stock ledger establishes that its 12 units were posted.",
            "Check posting status for the 12 units on receipt {receipt} before any retry. Scanner confirmation is missing. Use the stock ledger as the source of evidence.",
            "Resolve what the stock ledger can establish about posting the 12 units for receipt {receipt}. The scanner acknowledgment is missing and a retry is pending.",
            "Assess the stock entries for receipt {receipt} before retrying. Report whether they establish posting of the 12 units despite the missing scanner confirmation.",
            "Reconcile receipt {receipt}, whose scanner acknowledgment was lost. Determine from the ledger whether its 12 units were already posted before any retry.",
            "Use the inventory ledger to check whether receipt {receipt} has already been posted for 12 units. Perform the check before retry given the missing scanner acknowledgment.",
        ],
        StoryBeat::Resolution if evidence == ReceiptEvidence::UnlinkedMovement => directives![
            "Leave the ledger unchanged. Return total units received and units posted for {sku} at {bay} on shift 7.",
            "Reconcile shift 7 for {sku} at {bay} without modifying entries. Supply received and posted unit totals.",
            "Report both stock figures for {sku} at {bay}, shift 7: units received and units posted. Make no changes.",
            "Produce a read-only shift 7 reconciliation for {bay}, {sku}. Include the quantities received and posted.",
            "Calculate the received and posted quantities for {sku} in shift 7 at {bay}, preserving all existing entries.",
            "Retain the current stock entries. For {sku} at {bay}, summarize shift 7 using the total receipt units and total posted units.",
        ],
        StoryBeat::Resolution => {
            let basis = if evidence == ReceiptEvidence::OffDatabase { "Use the scanner acknowledgment." } else { "Use the ledger link." };
            directives![
                "{basis} Post the missing {sku} pallet for {bay}, shift 7, to its unposted receipt with movement {movement}. Ensure a retry cannot duplicate it and verify the shift balances.",
                "{basis} Complete the shift 7 posting for the missing {sku} pallet at {bay}. Bind movement {movement} to the unposted receipt exactly once, including on retry, and reconcile the shift.",
                "{basis} Record movement {movement} once against the outstanding receipt for the missing {sku} pallet at {bay} in shift 7. Preserve that single posting on retry and verify the shift totals balance.",
                "{basis} Reconcile shift 7 at {bay} by posting the missing {sku} pallet against its unposted receipt using movement {movement}. Make the posting idempotent and verify the resulting balance.",
                "{basis} Apply a retry-safe posting for the missing {sku} pallet at {bay} on shift 7. Use its unposted receipt and movement {movement}, then check the shift balance.",
                "{basis} Assign movement {movement} to the unposted receipt for the missing shift 7 {sku} pallet at {bay}. Post exactly once across retries and confirm the shift balances.",
            ]
        }
    }
}

pub(super) fn variants(
    t: &Tracer,
    bay: &str,
    sku: &str,
    beat: StoryBeat,
    evidence: ReceiptEvidence,
    l: ScenarioLanguage,
) -> Vec<String> {
    match beat {
        StoryBeat::Opening => bodies(
            [
                say!(l;
            "Receiving at {bay} has closed for shift 7. I’m looking at {sku}.",
            "{bay}第7班收货已结束，我在核对{sku}。",
            "Ya cerró recepción en {bay} para el turno 7. Estoy revisando {sku}.",
            "{bay} の第7シフトは入荷を締めました。対象は {sku} です。",
            "Приёмка на участке {bay} за смену 7 закрыта. Сверяю {sku}.",
            "Der Wareneingang bei {bay} für Schicht 7 ist abgeschlossen. Es geht um {sku}.",
            "La réception du service 7 à {bay} est close. Je vérifie {sku}.",
            "Penerimaan sif 7 di {bay} sudah ditutup. Saya sedang memeriksa {sku}."),
                say!(l;
            "I need the receiving figures for {sku} at {bay} now that shift 7 has closed.",
            "第7班已结束，我需要{bay}的{sku}收货数据。",
            "Necesito el cierre de recepción de {sku} en {bay} para el turno 7.",
            "第7シフトの締めで、{bay} の {sku} の入荷実績が必要です。",
            "Нужны итоги приёмки {sku} на участке {bay} за закрытую смену 7.",
            "Ich brauche die Abschlusszahlen zum Wareneingang von {sku} bei {bay} in Schicht 7.",
            "Il me faut le bilan des réceptions de {sku} à {bay} pour le service 7 qui vient de se terminer.",
            "Saya perlu angka penutupan penerimaan {sku} di {bay} untuk sif 7."),
            ],
            [
                say!(l;
            "How many pallet receipts were there, and how many units came in altogether?",
            "一共有多少张托盘收货单、实收多少件？",
            "¿Cuántos comprobantes de palés hubo y cuántas unidades llegaron en total?",
            "パレットの受領票は何枚で、入荷は合計何個ですか？",
            "Сколько было квитанций о приёмке палет и сколько единиц товара поступило?",
            "Wie viele Palettenbelege gab es und wie viele Stück sind insgesamt eingegangen?",
            "Combien de bons de réception de palettes a-t-on et combien d’unités sont arrivées au total ?",
            "Ada berapa bukti penerimaan palet, dan berapa unit yang datang seluruhnya?"),
                say!(l;
            "Could you give me both the receipt count for pallets and the total quantity received?",
            "把托盘收货单的张数和到货总件数都告诉我吧。",
            "Dame tanto el número de comprobantes de palés como la cantidad total recibida.",
            "パレット受領票の枚数と受け取った総個数を両方教えてください。",
            "Дайте число квитанций на палеты и общее количество полученных единиц.",
            "Bitte nenne mir die Zahl der Palettenbelege und die gesamte eingegangene Stückzahl.",
            "Donne-moi le nombre de bons pour les palettes ainsi que la quantité totale reçue.",
            "Tolong berikan jumlah bukti penerimaan palet serta total unit yang diterima."),
                say!(l;
            "I have two figures to fill in: pallet receipts and units received. What are the totals?",
            "交班单上有两项：托盘收货单数和实收件数。分别是多少？",
            "En el cierre me faltan dos cifras: comprobantes de palés y unidades recibidas. ¿Qué totales pongo?",
            "締め表にパレット受領票の枚数と実際の入荷個数を記入したいです。それぞれいくつですか？",
            "В сводке нужны два итога: число квитанций на палеты и количество полученных единиц. Сколько указать?",
            "Für die Übergabe fehlen mir zwei Zahlen: Anzahl der Palettenbelege und Zahl der erhaltenen Stücke. Wie hoch sind sie?",
            "Il me manque deux chiffres pour la relève : le nombre de bons pour les palettes et le total des unités reçues. Tu les as ?",
            "Ada dua angka yang perlu saya isi: jumlah bukti palet dan unit yang diterima. Berapa total masing-masing?"),
            ],
        ),
        StoryBeat::Complication => {
            let id = t.receipt_a();
            bodies(
                [
                    say!(l;
            "We lost the scanner acknowledgment for receipt {id}. I want to check before anyone retries.",
            "收货单{id}的扫码回执丢了，现在要在重试前核实一下。",
            "Falta la confirmación del escáner para el comprobante {id}. Quiero comprobarlo antes de reintentar.",
            "受領票 {id} のスキャナー確認がありません。再処理の前に確認したいです。",
            "Пропало подтверждение сканера для квитанции {id}. Нужно разобраться до повтора.",
            "Bei Beleg {id} ist die Scannerquittung verloren gegangen. Ich möchte das vor dem nächsten Versuch klären.",
            "L’accusé du scanner manque pour le bon {id}. Je voudrais vérifier avant de relancer.",
            "Konfirmasi pemindai untuk bukti {id} hilang. Saya perlu memeriksanya sebelum mencoba lagi."),
                    say!(l;
            "Receipt {id} never got its scanner acknowledgment, so I’m checking before anyone retries.",
            "收货单{id}的扫码回执没收到，我想在重试前查清楚。",
            "El comprobante {id} quedó sin confirmación del escáner. Lo estoy revisando antes de que alguien reintente.",
            "受領票 {id} のスキャン確認が届かなかったので、やり直す前に調べています。",
            "По квитанции {id} не пришло подтверждение сканера. Хочу проверить до нового запуска.",
            "Zu Beleg {id} fehlt die Rückmeldung des Scanners, deshalb frage ich vor einer Wiederholung nach.",
            "Pour le bon {id}, le scanner n’a pas renvoyé d’accusé. Je vérifie avant toute nouvelle tentative.",
            "Bukti {id} tidak mendapat konfirmasi pemindai, jadi saya mengeceknya sebelum ada yang mengulangi proses."),
                ],
                [
                    say!(l;
            "Does the stock ledger establish whether those 12 units were posted?",
            "从库存账能确定这12件是否已经入账吗？",
            "¿Permite el registro de existencias saber si ya se contabilizaron esas 12 unidades?",
            "その12個が計上されたか、在庫台帳から分かりますか？",
            "Можно ли по складскому учёту установить, оприходованы ли эти 12 единиц?",
            "Lässt sich im Bestandsbuch feststellen, ob die 12 Stück bereits gebucht sind?",
            "Le registre de stock permet-il de savoir si ces 12 unités ont déjà été comptabilisées ?",
            "Dapatkah buku persediaan memastikan apakah 12 unit itu sudah dibukukan?"),
                    say!(l;
            "What can we tell from the stock ledger about whether its 12 units made it into stock?",
            "这12件到底有没有入账，库存账能说明什么？",
            "Sobre la contabilización de esas 12 unidades, ¿qué se puede determinar con el registro de existencias?",
            "その12個の在庫計上の有無について、台帳で確認できることは何ですか？",
            "Что можно установить по складскому регистру о том, были ли оприходованы эти 12 единиц?",
            "Was sagt das Bestandsbuch dazu, ob diese 12 Stück bereits eingebucht wurden?",
            "Que peut-on établir d’après le registre quant à la comptabilisation de ces 12 unités ?",
            "Dari buku persediaan, apa yang bisa dipastikan tentang pencatatan 12 unit itu?"),
                    say!(l;
            "Please check whether the stock entries settle the question of posting for those 12 units.",
            "帮我看看，库存记录能不能查清这12件是否已经过账。",
            "Comprueba si los asientos de existencias aclaran si esas 12 unidades ya se registraron.",
            "在庫記録を見て、その12個がすでに計上されたか判断できるか確認してください。",
            "Проверьте, позволяют ли складские записи понять, были ли уже проведены эти 12 единиц.",
            "Prüf bitte, ob die Bestandsbuchungen eindeutig zeigen, ob diese 12 Stück schon verbucht sind.",
            "Vérifie si les écritures de stock permettent de trancher la question de ces 12 unités déjà comptabilisées ou non.",
            "Tolong periksa apakah catatan stok cukup untuk menentukan apakah 12 unit itu sudah dibukukan."),
                ],
            )
        }
        StoryBeat::Resolution if evidence == ReceiptEvidence::UnlinkedMovement => bodies(
            [
                say!(l;
            "Leave the stock entries alone for {sku} at {bay}, shift 7.",
            "请保留{bay}第7班{sku}的库存分录，不做更改。",
            "Deja intactos los asientos de {sku} en {bay} para el turno 7.",
            "{bay} の第7シフトの {sku} の記録は変更しないでください。",
            "Не меняйте складские записи по {sku} на участке {bay} за смену 7.",
            "Lass die Buchungen für {sku} bei {bay} in Schicht 7 unverändert.",
            "Laisse les écritures de {sku} à {bay} pour le service 7 en l’état.",
            "Biarkan catatan stok {sku} di {bay} pada sif 7 apa adanya."),
                say!(l;
            "For {sku} at {bay} this is just a shift 7 reconciliation; please make no changes.",
            "现在只核对{bay}第7班的{sku}，请不要改账。",
            "Para {sku} en {bay} solo necesito conciliar el turno 7; no cambies nada.",
            "{bay} の {sku} については第7シフトの照合だけで、書き換えは不要です。",
            "По {sku} на участке {bay} нужна лишь сверка смены 7, без изменений.",
            "Für {sku} bei {bay} geht es nur um den Abgleich von Schicht 7, bitte nichts ändern.",
            "Pour {sku} à {bay}, je veux seulement rapprocher le service 7, sans aucune modification.",
            "Untuk {sku} di {bay}, saya hanya perlu rekonsiliasi sif 7, tanpa perubahan."),
            ],
            [
                say!(l;
            "How many units did we receive and how many did we post?",
            "实收多少件，已入账多少件？",
            "¿Cuántas unidades se recibieron y cuántas se contabilizaron?",
            "入荷した総個数と計上した総個数を教えてください。",
            "Сколько единиц мы получили и сколько оприходовали?",
            "Wie viele Stück gingen ein und wie viele wurden gebucht?",
            "Combien d’unités a-t-on reçues et combien ont été comptabilisées ?",
            "Berapa unit diterima dan berapa yang dibukukan?"),
                say!(l;
            "Give me the received quantity alongside the posted quantity.",
            "把实收总数和入账总数并排列给我。",
            "Dame el total recibido junto al total contabilizado.",
            "受領数の合計と計上数の合計を並べてください。",
            "Покажите рядом полученное и оприходованное количество.",
            "Stell die eingegangene Stückzahl der gebuchten Stückzahl gegenüber.",
            "Donne-moi côte à côte le total reçu et le total comptabilisé.",
            "Tampilkan total unit diterima berdampingan dengan total yang dibukukan."),
                say!(l;
            "What totals should go down for receipts and postings, in units?",
            "收货数和过账数这两栏各填多少件？",
            "¿Qué totales en unidades pongo bajo «recibido» y «contabilizado»?",
            "受領と計上の欄には、それぞれ合計何個と記入すればいいですか？",
            "Какие итоги в единицах указать по поступлению и по оприходованию?",
            "Welche Gesamtstückzahlen trage ich für Wareneingang und Buchung ein?",
            "Quels totaux en unités dois-je inscrire pour les réceptions et les écritures de stock ?",
            "Berapa total satuan untuk kolom diterima dan kolom dibukukan?"),
            ],
        ),
        StoryBeat::Resolution => {
            let movement = t.movement() + 1;
            let basis = if evidence == ReceiptEvidence::OffDatabase {
                say!(l; "Use the scanner acknowledgment.", "请以扫码回执为准。", "Usa la confirmación del escáner.", "スキャンの確認記録を使ってください。", "Используйте подтверждение сканера.", "Nimm die Scannerquittung als Grundlage.", "Appuie-toi sur l’accusé du scanner.", "Gunakan konfirmasi pemindai.")
            } else {
                say!(l; "Use the ledger link.", "请以库存账的关联为准。", "Usa el vínculo que figura en el registro.", "台帳の受領票との対応を使ってください。", "Используйте привязку в складском учёте.", "Nimm die Zuordnung im Bestandsbuch als Grundlage.", "Appuie-toi sur le lien du registre de stock.", "Gunakan kaitan yang tercatat di buku persediaan.")
            };
            bodies(
                [
                    say!(l;
            "{basis} The missing pallet is {sku}, {bay}, shift 7.",
            "{basis} 漏记的是{bay}第7班的那托{sku}。",
            "{basis} El palé que falta es de {sku} en {bay}, turno 7.",
            "{basis} 未計上なのは {bay} の第7シフトの {sku} の1パレットです。",
            "{basis} Речь о недостающей палете {sku} на участке {bay} за смену 7.",
            "{basis} Es geht um die fehlende Palette {sku} bei {bay} in Schicht 7.",
            "{basis} Il s’agit de la palette manquante de {sku} à {bay}, service 7.",
            "{basis} Palet yang belum dibukukan adalah {sku} di {bay}, sif 7."),
                    say!(l;
            "{basis} We need to finish the shift 7 posting for the missing {sku} pallet at {bay}.",
            "{basis} 得把{bay}第7班漏记的那托{sku}补入账。",
            "{basis} Hay que terminar de contabilizar el palé pendiente de {sku} en {bay} para el turno 7.",
            "{basis} {bay} の第7シフトで漏れている {sku} の1パレットを計上したいです。",
            "{basis} Надо завершить проводку недостающей палеты {sku} на участке {bay} за смену 7.",
            "{basis} Die fehlende Palette {sku} bei {bay} muss für Schicht 7 noch eingebucht werden.",
            "{basis} Il reste à comptabiliser la palette manquante de {sku} à {bay} pour le service 7.",
            "{basis} Kita perlu menyelesaikan pembukuan palet {sku} yang tertinggal di {bay} pada sif 7."),
                ],
                [
                    say!(l;
            "Post it against the unposted receipt using movement {movement}, exactly once even if retried, and check that the shift balances.",
            "用流水号{movement}记到尚未入账的收货单上，重试也只能记一次，再核对本班收支。",
            "Contabilízalo en el comprobante pendiente con el movimiento {movement}, una sola vez incluso si se reintenta, y verifica que el turno cuadre.",
            "未計上の受領票に移動番号 {movement} で計上し、再実行でも一回だけにしてシフトの収支を確認してください。",
            "Проведите её по ещё не проведённой квитанции движением {movement}, ровно один раз даже при повторе, и сверьте итоги смены.",
            "Buche sie mit Bewegung {movement} auf den noch offenen Beleg, auch beim Wiederholen genau einmal, und gleiche die Schichtsummen ab.",
            "Impute-la au bon non comptabilisé avec le mouvement {movement}, une seule fois même en cas de relance, puis vérifie l’équilibre du service.",
            "Bukukan pada bukti yang belum dibukukan dengan nomor pergerakan {movement}, tepat sekali meski diulang, lalu cocokkan total sif."),
                    say!(l;
            "Use {movement} for the movement on the unposted receipt. Make the posting safe to retry without duplicating it, then reconcile the shift totals.",
            "未入账的收货单用流水号{movement}。请补记一次，重试不能重复入账，最后核对班次总数。",
            "Usa {movement} como movimiento del comprobante sin contabilizar. Regístralo sin duplicarlo al reintentar y concilia los totales del turno.",
            "未計上の受領票には移動番号 {movement} を使い、再実行しても二重計上にならないように計上して、シフト合計を照合してください。",
            "Укажите {movement} как номер движения по открытой квитанции. Проведите без дублирования при повторе и сверьте итог смены.",
            "Verwende {movement} als Bewegungsnummer für den offenen Beleg. Buche wiederholungssicher und prüfe danach, ob die Schichtsummen stimmen.",
            "Utilise {movement} comme numéro de mouvement sur le bon en attente. Passe l’écriture sans doublon en cas de relance, puis rapproche les totaux du service.",
            "Pakai {movement} sebagai nomor pergerakan pada bukti yang masih terbuka. Bukukan tanpa duplikasi jika diulang, lalu rekonsiliasi total sif."),
                    say!(l;
            "Please enter movement {movement} once for its unposted receipt, keep retries from posting it again and verify the shift balance afterward.",
            "请为尚未过账的收货单补录流水{movement}，重试不得再次记账；录完核实本班是否平衡。",
            "Registra una vez el movimiento {movement} en su comprobante pendiente, evita que se duplique al reintentar y comprueba después el saldo del turno.",
            "未処理の受領票に移動 {movement} を一回計上し、再処理で重複しないようにしてください。その後、シフトの収支を確認してください。",
            "Оформите движение {movement} по непроведённой квитанции один раз, исключите дубли при повторе и затем проверьте баланс смены.",
            "Erfasse Bewegung {movement} einmal zum offenen Beleg, verhindere eine Doppelbuchung bei erneutem Versuch und prüfe anschließend die Schichtbilanz.",
            "Passe le mouvement {movement} une fois sur son bon en attente, évite un second enregistrement à la relance et vérifie ensuite le bilan du service.",
            "Catat pergerakan {movement} sekali pada bukti yang belum dibukukan, cegah pembukuan ulang saat dicoba lagi, lalu periksa keseimbangan sif."),
                ],
            )
        }
    }
}
