use crate::procedural_sql::schema::causal::tracers::DispatchReportPolicy;
use super::*;
use crate::procedural_sql::{DispatchFrontier, ReceiptEvidence};

pub(super) fn dispatch(
    t: &Tracer,
    beat: StoryBeat,
    frontier: DispatchFrontier,
    observed: bool,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    let hub = format!("Hub {}", t.tag);
    anchors.extend([SqlLiteralToken::text(&hub), SqlLiteralToken::int(7)]);
    match beat {
        StoryBeat::Opening => say!(l;
            "How many dispatches were on the shift 7 roster at {hub}?",
            "{hub} 第7班的发车计划里一共有多少趟？",
            "¿Cuántas salidas estaban programadas para el turno 7 en {hub}?",
            "{hub} の第7シフトで出発を予定していたのは何便ですか？",
            "Сколько рейсов было в плане смены 7 на узле {hub}?",
            "Wie viele Fahrten standen bei {hub} für Schicht 7 auf dem Plan?",
            "Combien de départs étaient prévus au planning de l’équipe 7 à {hub} ?",
            "Berapa keberangkatan yang terjadwal untuk sif 7 di {hub}?"),
        StoryBeat::Complication => {
            anchors.push(SqlLiteralToken::text("06:00"));
            say!(l;
                "Did any carrier dispatch on that {hub} roster miss its departure between midnight and 06:00 on shift 7? Exclude test scans.",
                "{hub} 第7班从午夜到06:00，有承运商班次错过发车吗？测试扫码不算。",
                "En el turno 7 de {hub}, ¿se perdió alguna salida del transportista entre medianoche y las 06:00? Excluye los escaneos de prueba.",
                "{hub} の第7シフトで、午前0時から06:00までに出発しそびれた運送便はありましたか？ テスト用のスキャンは除いてください。",
                "На узле {hub} в смену 7 с полуночи до 06:00 был хоть один пропущенный рейс перевозчика? Тестовые сканирования не учитывайте.",
                "Ist bei {hub} in Schicht 7 zwischen Mitternacht und 06:00 eine geplante Abfahrt des Spediteurs ausgefallen? Testscans bitte ausklammern.",
                "À {hub}, pendant le service 7, le transporteur a-t-il manqué un départ entre minuit et 06:00 ? Écarte les scans de test.",
                "Di {hub} pada sif 7, adakah keberangkatan pengangkut yang terlewat sejak tengah malam hingga 06:00? Abaikan pemindaian uji.")
        }
        StoryBeat::Resolution => {
            let handoff = if observed {
                say!(l; "The earlier check found a missed departure.", "上次核查发现有班次漏发。", "En la revisión anterior detectamos una salida perdida.", "先ほどの確認で、出発できなかった便が見つかりました。", "Предыдущая проверка выявила пропущенный рейс.", "Bei der letzten Prüfung ist eine ausgefallene Fahrt aufgefallen.", "Le contrôle précédent a relevé un départ manqué.", "Pemeriksaan sebelumnya menemukan keberangkatan yang terlewat.")
            } else if frontier == DispatchFrontier::IngestLagging && t.dispatch_policy == DispatchReportPolicy::AwaitClosingBatch {
                say!(l; "We held the whole report until the carrier certified the shift.", "我们按约定暂缓了整班报告，等承运商确认全班记录。", "Dejamos pendiente el informe de todo el turno hasta que el transportista certificara la cobertura.", "運送会社がシフト全体の記録を確定するまで、報告を保留していました。", "Мы отложили весь отчёт до подтверждения данных перевозчиком за полную смену.", "Wir haben den gesamten Bericht zurückgestellt, bis der Spediteur die vollständigen Schichtdaten bestätigt hat.", "On a suspendu le rapport complet en attendant la certification de tout le service par le transporteur.", "Kita menunda seluruh laporan sampai pengangkut mengesahkan data sif lengkap.")
            } else if frontier == DispatchFrontier::IngestLagging {
                say!(l; "We kept the rest of the handoff open.", "上次交班时，后半段还留待确认。", "Dejamos pendiente el resto del relevo.", "残りの時間帯は引き継ぎ保留でした。", "По остальной части смены мы оставили вопрос открытым.", "Den Rest der Übergabe hatten wir offengelassen.", "On avait laissé la fin du service en suspens.", "Sisa laporan serah terima tadi masih tertunda.")
            } else {
                say!(l; "We signed off the shift as clear.", "上次交班时我们确认没有漏发。", "Dimos por cerrado el turno sin incidencias.", "先ほどは発車漏れなしで締めました。", "Смену закрыли без пропущенных рейсов.", "Wir hatten die Schicht ohne Ausfälle abgeschlossen.", "On avait clôturé le service sans départ manqué.", "Sif tadi sudah dinyatakan tanpa keberangkatan yang terlewat.")
            };
            let request = say!(l; "Now that the closing batch has arrived, how many different shift 7 runs at {hub} need a callback for a missed departure?",
                "现在最后一批记录已到。{hub} 第7班有多少趟不同的班次需要因漏发而回访？",
                "Ya llegó la última tanda de datos. En {hub}, ¿por cuántos viajes distintos del turno 7 hay que llamar por una salida perdida?",
                "締めの記録が届きました。{hub} の第7シフトで、発車漏れの折り返し連絡が必要な便は重複を除いて何便ですか？",
                "Последняя партия данных поступила. По скольким разным рейсам смены 7 на узле {hub} нужно перезвонить из-за пропущенного отправления?",
                "Die Abschlussmeldung ist da. Für wie viele verschiedene Fahrten der Schicht 7 bei {hub} müssen wir wegen einer verpassten Abfahrt zurückrufen?",
                "Le dernier lot est arrivé. Pour combien de trajets distincts du service 7 à {hub} faut-il rappeler à cause d’un départ manqué ?",
                "Data penutup sudah masuk. Ada berapa perjalanan berbeda pada sif 7 di {hub} yang perlu ditindaklanjuti karena gagal berangkat?");
            format!("{handoff} {request}")
        }
    }
}

pub(super) fn receiving(
    t: &Tracer,
    beat: StoryBeat,
    evidence: ReceiptEvidence,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    let bay = format!("Bay {}", t.site);
    let sku = format!("PAL-{}", t.tag);
    if beat != StoryBeat::Complication {
        anchors.extend([
            SqlLiteralToken::text(&bay),
            SqlLiteralToken::text(&sku),
            SqlLiteralToken::int(7),
        ]);
    }
    match beat {
        StoryBeat::Opening => say!(l;
            "Receiving has closed. For {sku} at {bay} on shift 7, how many pallet receipts were there and how many units came in?",
            "收货已结束。{bay} 第7班收了多少张 {sku} 的托盘收货单，一共到货多少件？",
            "Ya cerró recepción. Para {sku} en {bay}, ¿cuántos comprobantes de recepción de palés hubo en el turno 7 y cuántas unidades llegaron?",
            "入荷受付が締まりました。{bay} の第7シフトで {sku} のパレット受領票は何枚あり、合計何個入荷しましたか？",
            "Приёмка закрыта. Сколько было квитанций о приёмке палет {sku} на участке {bay} за смену 7 и сколько единиц товара поступило?",
            "Der Wareneingang ist abgeschlossen. Wie viele Palettenbelege für {sku} gab es bei {bay} in Schicht 7, und wie viele Stück sind eingegangen?",
            "La réception est close. Pour {sku} à {bay}, combien de bons de réception de palettes a-t-on comptés au service 7 et combien d’unités sont arrivées ?",
            "Penerimaan sudah ditutup. Untuk {sku} di {bay} pada sif 7, berapa bukti penerimaan palet yang tercatat dan berapa unit yang tiba?"),
        StoryBeat::Complication => {
            let id = t.receipt_a();
            anchors.extend([
                SqlLiteralToken::int(i64::from(id)),
                SqlLiteralToken::int(12),
            ]);
            say!(l;
                "The scanner lost its acknowledgment for receipt {id}. Before anyone retries, does the stock ledger show whether those 12 units were already posted?",
                "收货单 {id} 的扫码回执丢了。重试之前，能从库存账确认这12件是否已经入账吗？",
                "Se perdió la confirmación del escáner para el comprobante {id}. Antes de reintentar, ¿permite el registro de existencias saber si ya se contabilizaron esas 12 unidades?",
                "受領票 {id} のスキャン確認が消えました。再処理の前に、その12個がすでに計上されたか在庫台帳で確認できますか？",
                "Для квитанции {id} потерялось подтверждение сканера. Можно ли по складскому учёту определить, оприходованы ли эти 12 единиц, прежде чем повторять операцию?",
                "Für Beleg {id} fehlt die Scannerquittung. Lässt sich vor einem neuen Versuch im Bestandsbuch klären, ob die 12 Stück schon gebucht wurden?",
                "L’accusé du scanner pour le bon {id} a disparu. Avant de relancer, le registre de stock permet-il de savoir si ces 12 unités ont déjà été comptabilisées ?",
                "Konfirmasi pemindai untuk bukti {id} hilang. Sebelum mencoba lagi, bisakah buku persediaan memastikan apakah 12 unit itu sudah dibukukan?")
        }
        StoryBeat::Resolution if evidence == ReceiptEvidence::UnlinkedMovement => say!(l;
            "Leave the entries unchanged. Give me the shift 7 totals for {sku} at {bay}: units received and units posted.",
            "既然找不到原收货单，就别改账。请给我 {bay} 第7班 {sku} 的实收总数和入账总数。",
            "Como no se pudo identificar el comprobante, deja los asientos intactos. Dame los totales de {sku} en {bay} para el turno 7: unidades recibidas y contabilizadas.",
            "元の受領票が分からないので記録は変更せず、{bay} の第7シフトで {sku} を受領した総数と計上した総数を教えてください。",
            "Исходную квитанцию найти не удалось, поэтому записи не меняйте. Сколько единиц {sku} на участке {bay} за смену 7 получено и сколько оприходовано?",
            "Der Ursprungsbeleg fehlt. Lass die Buchungen unverändert. Wie viele Stück {sku} sind bei {bay} in Schicht 7 eingegangen und wie viele wurden gebucht?",
            "Le bon d’origine reste introuvable. Laisse les écritures en l’état. Quels sont les totaux reçus et comptabilisés pour {sku} à {bay} au service 7 ?",
            "Karena bukti asalnya tak ditemukan, biarkan catatan apa adanya. Berapa total unit {sku} yang diterima dan yang dibukukan di {bay} pada sif 7?"),
        StoryBeat::Resolution => {
            let movement = t.movement() + 1;
            anchors.push(SqlLiteralToken::int(i64::from(movement)));
            let basis = if evidence == ReceiptEvidence::OffDatabase {
                say!(l; "Use the scanner acknowledgment.", "请以扫码回执为准。", "Usa la confirmación del escáner.", "スキャナーの確認記録を使ってください。", "Используйте подтверждение сканера.", "Nimm die Scannerquittung als Grundlage.", "Appuie-toi sur l’accusé du scanner.", "Gunakan konfirmasi pemindai.")
            } else {
                say!(l; "Use the ledger link.", "请以库存账里关联的收货单为准。", "Usa el vínculo que figura en el registro.", "台帳の受領票との対応を使ってください。", "Ориентируйтесь на привязку к квитанции в складском учёте.", "Nimm die Belegzuordnung im Bestandsbuch als Grundlage.", "Appuie-toi sur le lien avec le bon dans le registre.", "Gunakan kaitan bukti penerimaan yang tercatat di buku persediaan.")
            };
            let request = say!(l; "Post the missing {sku} pallet at {bay} for shift 7 against its unposted receipt, exactly once even on retry. Use movement {movement} and check the shift balances.",
                "把 {bay} 第7班漏记的那托 {sku} 记到尚未入账的收货单上，重试也只能记一次。用流水号 {movement}，再核对本班收货和入账总数是否相符。",
                "Contabiliza el palé pendiente de {sku} del turno 7 en {bay} con su comprobante sin contabilizar, una sola vez aunque se reintente. Usa el movimiento {movement} y comprueba que el turno cuadre.",
                "{bay} の第7シフトで未計上の {sku} 1パレットを、未処理の受領票に計上してください。再実行でも二重計上しないようにし、移動番号 {movement} を使ってシフトの収支が合うか確認してください。",
                "Оприходуйте недостающую палету {sku} в зоне {bay} за смену 7 по ещё не проведённой квитанции. Даже при повторе должна остаться одна проводка. Номер движения — {movement}. Сверьте итоги смены.",
                "Buche die fehlende Palette {sku} bei {bay} in Schicht 7 auf den offenen Beleg, auch bei einer Wiederholung genau einmal. Verwende Bewegungsnummer {movement} und gleiche die Schichtsummen ab.",
                "Comptabilise la palette manquante de {sku} à {bay} au service 7 sur son bon en attente, une seule fois même en cas de relance. Utilise le mouvement {movement} et vérifie que les totaux du service concordent.",
                "Bukukan palet {sku} yang belum tercatat di {bay} pada sif 7 ke bukti penerimaan yang masih terbuka. Pastikan hanya satu kali meski diulang. Gunakan nomor pergerakan {movement} dan cocokkan total sif.");
            format!("{basis} {request}")
        }
    }
}

pub(super) fn english_request(
    model: &crate::procedural_sql::OperationalSqlWorld,
    beat: StoryBeat,
    ipc: bool,
) -> Option<String> {
    if beat == StoryBeat::Resolution {
        return None;
    }
    match model.state.projection {
        DbProjectionOp::Dispatch { .. } => {
            let tag = Tracer::from_world(model).tag;
            // The same public roster can precede different future events and operator decisions.
            if (tag >> 7).is_multiple_of(2) { return None }
            Some(match beat {
                StoryBeat::Opening if ipc => format!("Count carrier runs on the shift 7 roster for Hub {tag}."),
                StoryBeat::Complication if ipc => format!("Check for missed carrier departures on the Hub {tag} shift 7 roster from midnight to 06:00. Exclude test scans."),
                StoryBeat::Opening => format!("I'm picking up the dispatch handover for Hub {tag}. How many carrier runs did we schedule on the shift 7 roster?"),
                StoryBeat::Complication => format!("Looking back at that roster for Hub {tag}, did a carrier miss a departure between midnight and 06:00 on shift 7? Set aside anything from the test scanners."),
                StoryBeat::Resolution => return None,
            })
        }
        DbProjectionOp::Receiving { .. } => {
            let t = Tracer::from_world(model);
            let (tag, bay, receipt) = (t.tag, t.site, t.receipt_a());
            if (tag >> 7).is_multiple_of(2) { return None }
            Some(match beat {
                StoryBeat::Opening if ipc => format!("Reconcile PAL-{tag} receipts at Bay {bay} for shift 7. Return the pallet receipt count and total units received."),
                StoryBeat::Complication if ipc => format!("Receipt {receipt} lacks scanner acknowledgment. Check whether the stock ledger establishes that its 12 units were posted before a retry."),
                StoryBeat::Opening => format!("Could you give me the closing figures for PAL-{tag} at Bay {bay}? For shift 7 I need the pallet receipt count and the total units received."),
                StoryBeat::Complication => format!("Before we retry receipt {receipt}, can you check the ledger? The scanner acknowledgment is missing and I need to know whether those 12 units are already in stock."),
                StoryBeat::Resolution => return None,
            })
        }
        _ => None,
    }
}
