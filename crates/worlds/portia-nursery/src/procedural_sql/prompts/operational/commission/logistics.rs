use super::*;
use crate::procedural_sql::schema::causal::tracers::DispatchReportPolicy;
use crate::procedural_sql::DispatchFrontier;

fn ipc(model: &OperationalSqlWorld, beat: StoryBeat) -> Vec<String> {
    let t = Tracer::from_world(model);
    let hub = format!("Hub {}", t.tag);
    let DbProjectionOp::Dispatch {
        frontier,
        observed_miss,
    } = model.state.projection
    else {
        return super::receiving::ipc(model, beat);
    };
    match beat {
        StoryBeat::Opening => directives![
            "Count the carrier runs rostered at {hub} for shift 7.",
            "Return the scheduled dispatch count for shift 7 at {hub}.",
            "Reconcile the shift 7 carrier roster at {hub}. Report its total number of planned runs.",
            "Determine how many dispatches appear on the {hub} shift 7 schedule.",
            "Provide the roster total for {hub}, shift 7, expressed as a count of scheduled carrier departures.",
            "Use the shift 7 schedule to report the number of carrier runs planned for {hub}.",
        ],
        StoryBeat::Complication => directives![
            "Determine whether any scheduled carrier departure at {hub} was missed between midnight and 06:00 on shift 7. Exclude test scans.",
            "Assess the {hub} shift 7 roster for a missed departure from midnight to 06:00, disregarding scanner tests.",
            "Check for at least one missed carrier departure on the shift 7 roster at {hub}. Restrict the check to midnight through 06:00 and omit test scans.",
            "For {hub}, report whether a carrier run scheduled between midnight and 06:00 on shift 7 failed to depart. Test scans are outside scope.",
            "Resolve the missed-departure question for the {hub} shift 7 roster, covering midnight to 06:00 and excluding test-scanner traffic.",
            "Review shift 7 at {hub} from midnight to 06:00. Identify whether a scheduled carrier dispatch was missed after excluding test scans.",
        ],
        StoryBeat::Resolution => {
            let prior = if observed_miss {
                "The previous check identified a missed departure."
            } else if frontier == DispatchFrontier::IngestLagging && t.dispatch_policy == DispatchReportPolicy::AwaitClosingBatch {
                "The previous directive held the whole report pending carrier certification."
            } else if frontier == DispatchFrontier::IngestLagging {
                "The previous report left the rest of the shift open."
            } else {
                "The shift was previously signed off as clear."
            };
            directives![
                "{prior} Recheck the closing batch and count distinct shift 7 runs at {hub} requiring missed-departure callbacks.",
                "{prior} Return the missed-departure callback count for shift 7 at {hub} using the closing batch. Count each run once.",
                "{prior} Reconcile the final dispatch batch for {hub}, shift 7. Report how many separate runs need a callback for a missed departure.",
                "{prior} Determine the size of the callback list for missed departures after the final batch at {hub}. Use distinct shift 7 runs as the unit.",
                "{prior} Based on the closing batch for {hub}, total the shift 7 runs needing missed-dispatch follow-up without duplicate runs.",
                "{prior} Review the final carrier records. Supply the number of distinct {hub} runs in shift 7 requiring a callback for a missed departure.",
            ]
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
    let t = Tracer::from_world(model);
    let hub = format!("Hub {}", t.tag);
    let bay = format!("Bay {}", t.site);
    let sku = format!("PAL-{}", t.tag);
    match (model.state.projection, beat) {
        (DbProjectionOp::Dispatch { .. }, StoryBeat::Opening) => bodies(
            [
                say!(l;
            "I’m handing over the shift 7 carrier desk at {hub}.",
            "我要交接{hub}第7班的发运工作。",
            "Entrego el puesto de despacho del turno 7 en {hub}.",
            "{hub} の第7シフトの配車を引き継ぎます。",
            "Я сдаю диспетчерскую смену 7 на узле {hub}.",
            "Ich übergebe den Versand für Schicht 7 bei {hub}.",
            "Je passe la main sur les expéditions du service 7 à {hub}.",
            "Saya menyerahkan urusan pemberangkatan sif 7 di {hub}."),
                say!(l;
            "I’ve got the carrier roster for {hub}, shift 7.",
            "我在看{hub}第7班的承运商排班表。",
            "Tengo el plan de salidas de {hub} para el turno 7.",
            "{hub} の第7シフトの運行予定を見ています。",
            "Передо мной график рейсов смены 7 на узле {hub}.",
            "Ich habe den Fahrplan für Schicht 7 bei {hub} vor mir.",
            "J’ai le planning des transporteurs du service 7 à {hub} sous les yeux.",
            "Saya sedang melihat daftar perjalanan pengangkut untuk sif 7 di {hub}."),
            ],
            [
                say!(l;
            "How many runs were we expecting on the roster?",
            "计划里一共排了多少趟车？",
            "¿Cuántos viajes figuraban en el plan?",
            "予定に入っていたのは何便ですか？",
            "Сколько рейсов значилось в плане?",
            "Wie viele Fahrten standen auf dem Plan?",
            "Combien de trajets étaient prévus au planning ?",
            "Ada berapa perjalanan yang dijadwalkan?"),
                say!(l;
            "What dispatch count should I put down as scheduled?",
            "交班时，计划发车数该填多少？",
            "¿Qué cifra anoto como número de salidas programadas?",
            "予定便数の欄にはいくつと書けばいいですか？",
            "Какое число указать в графе запланированных отправлений?",
            "Welche Zahl trage ich für die geplanten Abfahrten ein?",
            "Quel chiffre dois-je inscrire pour les départs programmés ?",
            "Berapa angka yang harus saya tulis untuk jumlah keberangkatan terjadwal?"),
                say!(l;
            "Could you total up the runs on the schedule for me?",
            "帮我数一下排班表里安排了多少趟。",
            "¿Me cuentas los viajes que aparecen en el horario?",
            "運行予定にある便を数えてもらえますか？",
            "Подсчитайте, пожалуйста, рейсы в расписании.",
            "Kannst du die angesetzten Fahrten für mich zählen?",
            "Tu peux me donner le nombre de trajets inscrits au planning ?",
            "Bisa hitungkan perjalanan yang tercantum di jadwal?"),
            ],
        ),
        (DbProjectionOp::Dispatch { .. }, StoryBeat::Complication) => bodies(
            [
                say!(l;
            "For the shift 7 roster at {hub}, leave test scans out of this check.",
            "核对{hub}第7班的排班时，不要算测试扫码。",
            "Al revisar el plan del turno 7 en {hub}, deja fuera los escaneos de prueba.",
            "{hub} の第7シフトの予定を確認する際、テストスキャンは除いてください。",
            "При сверке рейсов смены 7 на узле {hub} не учитывайте тестовые сканирования.",
            "Lass die Testscans bei der Prüfung des Fahrplans für Schicht 7 bei {hub} außen vor.",
            "Pour le planning du service 7 à {hub}, écarte les scans de test.",
            "Saat memeriksa jadwal sif 7 di {hub}, abaikan pemindaian uji."),
                say!(l;
            "I’m checking actual dispatches against that shift 7 roster at {hub}; test scans don’t count.",
            "我要核对{hub}第7班是否按计划发车，测试扫码不算。",
            "Estoy cotejando las salidas con el plan del turno 7 en {hub}; los escaneos de prueba no cuentan.",
            "{hub} の第7シフトで予定どおり出発したかを調べています。テストスキャンは対象外です。",
            "Сверяю отправления с планом смены 7 на узле {hub}. Тестовые сканирования не в счёт.",
            "Ich gleiche die Abfahrten für Schicht 7 bei {hub} mit dem Plan ab. Testscans zählen dabei nicht.",
            "Je rapproche les départs du planning du service 7 à {hub}. Les scans de test ne comptent pas.",
            "Saya mencocokkan keberangkatan dengan jadwal sif 7 di {hub}. Pemindaian uji tidak dihitung."),
            ],
            [
                say!(l;
            "Did any scheduled carrier run miss its departure between midnight and 06:00?",
            "从午夜到06:00，有没有计划内的承运商班次漏发？",
            "¿Faltó alguna salida programada del transportista entre medianoche y las 06:00?",
            "午前0時から06:00までに発車できなかった予定便はありますか？",
            "Было ли хоть одно пропущенное отправление перевозчика с полуночи до 06:00?",
            "Ist zwischen Mitternacht und 06:00 eine geplante Abfahrt des Spediteurs ausgefallen?",
            "Le transporteur a-t-il manqué un départ prévu entre minuit et 06:00 ?",
            "Adakah keberangkatan terjadwal pengangkut yang terlewat dari tengah malam hingga 06:00?"),
                say!(l;
            "I need to know whether a departure was missed in the window from midnight to 06:00.",
            "我想知道午夜到06:00这一段有没有漏发的班次。",
            "Necesito saber si se perdió alguna salida en la franja de medianoche a 06:00.",
            "午前0時から06:00の時間帯に出発漏れがあったか知りたいです。",
            "Хочу понять, пропустили ли какой-либо рейс в промежутке с полуночи до 06:00.",
            "Gab es im Zeitfenster von Mitternacht bis 06:00 mindestens einen verpassten Start?",
            "Je voudrais savoir si un départ a été manqué dans le créneau de minuit à 06:00.",
            "Saya perlu tahu apakah ada keberangkatan yang terlewat antara tengah malam dan 06:00."),
                say!(l;
            "Can we tell whether any of those carriers failed to leave between midnight and 06:00?",
            "能看出这些班次中有没有哪一趟在午夜到06:00之间没发车吗？",
            "¿Podemos saber si alguno de esos viajes no salió entre medianoche y las 06:00?",
            "午前0時から06:00までに出発を逃した便があるか分かりますか？",
            "Можно ли установить, не пропустил ли перевозчик отправление с полуночи до 06:00?",
            "Lässt sich feststellen, ob eine dieser Fahrten zwischen Mitternacht und 06:00 ausgefallen ist?",
            "Peut-on dire si l’un de ces trajets a raté son départ entre minuit et 06:00 ?",
            "Bisa dipastikan apakah salah satu perjalanan itu gagal berangkat dari tengah malam sampai 06:00?"),
            ],
        ),
        (
            DbProjectionOp::Dispatch {
                frontier,
                observed_miss,
            },
            StoryBeat::Resolution,
        ) => {
            let last = if observed_miss {
                say!(l; "We found a missed departure earlier.", "上次核对时发现有一班漏发。", "Antes detectamos una salida perdida.", "先ほど出発漏れが見つかりました。", "Ранее мы нашли пропущенный рейс.", "Zuvor haben wir einen Abfahrtsausfall festgestellt.", "On avait relevé un départ manqué.", "Sebelumnya kita menemukan keberangkatan yang terlewat.")
            } else if frontier == DispatchFrontier::IngestLagging
                && t.dispatch_policy == DispatchReportPolicy::AwaitClosingBatch
            {
                say!(l; "We held the whole report pending carrier certification.", "我们暂缓了整份报告，等承运商确认。", "Dejamos pendiente todo el informe hasta la certificación del transportista.", "運送会社の確定を待つため、報告全体を保留していました。", "Весь отчёт отложили до подтверждения перевозчика.", "Wir hatten den gesamten Bericht bis zur Bestätigung des Spediteurs zurückgestellt.", "On avait suspendu tout le rapport en attendant la certification du transporteur.", "Kita menunda seluruh laporan sampai ada pengesahan dari pengangkut.")
            } else if frontier == DispatchFrontier::IngestLagging {
                say!(l; "We left the rest of that shift open.", "该班剩余时段上次没有定论。", "Dejamos pendiente el resto del turno.", "残りの時間帯は保留でした。", "Остаток смены мы оставили открытым.", "Der Rest der Schicht war noch offen.", "On avait laissé la fin du service en suspens.", "Sisa sif itu masih belum disimpulkan.")
            } else {
                say!(l; "We signed the shift off as clear.", "我们之前确认这班没有漏发。", "Dimos por cerrado el turno sin salidas perdidas.", "先ほどは発車漏れなしとして締めました。", "Смену закрыли без пропущенных рейсов.", "Wir hatten die Schicht ohne Ausfälle abgeschlossen.", "On avait clôturé le service sans départ manqué.", "Kita sudah menutup sif tanpa keberangkatan yang terlewat.")
            };
            bodies(
                [
                    say!(l;
            "{last} The closing batch for shift 7 at {hub} has arrived.",
            "{last} {hub}第7班的最后一批记录到了。",
            "{last} Ya llegó la tanda de cierre del turno 7 de {hub}.",
            "{last} {hub} の第7シフトの締めデータが届きました。",
            "{last} Поступил последний пакет данных смены 7 на узле {hub}.",
            "{last} Die Abschlussdaten für Schicht 7 bei {hub} sind eingegangen.",
            "{last} Le dernier lot du service 7 à {hub} est arrivé.",
            "{last} Data penutup sif 7 di {hub} sudah masuk."),
                    say!(l;
            "{last} I now have the final carrier records for {hub}, shift 7.",
            "{last} 我现在拿到了{hub}第7班承运商的最终记录。",
            "{last} Ya tengo los registros finales del transportista para {hub}, turno 7.",
            "{last} {hub} の第7シフトについて、運送会社の最終記録がそろいました。",
            "{last} У меня теперь есть итоговые записи перевозчика для узла {hub} за смену 7.",
            "{last} Mir liegen jetzt die letzten Meldungen für {hub}, Schicht 7, vor.",
            "{last} J’ai maintenant les derniers relevés du transporteur pour {hub}, service 7.",
            "{last} Saya sudah menerima catatan akhir pengangkut untuk {hub}, sif 7."),
                ],
                [
                    say!(l;
            "How many distinct runs need a callback for a missed departure?",
            "有多少个不同的班次需要因漏发而回访？",
            "¿Por cuántos viajes distintos hay que llamar a causa de una salida perdida?",
            "出発漏れで折り返し連絡が必要な便は何便ですか？ 重複は除いてください。",
            "По скольким разным рейсам нужно перезвонить из-за пропущенного отправления?",
            "Für wie viele verschiedene Fahrten müssen wir wegen einer verpassten Abfahrt zurückrufen?",
            "Pour combien de trajets distincts faut-il rappeler après un départ manqué ?",
            "Berapa perjalanan berbeda yang perlu kita hubungi kembali karena gagal berangkat?"),
                    say!(l;
            "What is the size of our missed-departure callback list if each run appears just once?",
            "回访发车遗漏时，每趟只记一次，名单里有多少趟？",
            "Si incluimos cada viaje una sola vez, ¿cuántos hay en la lista de llamadas por salidas perdidas?",
            "出発漏れの折り返しリストに同じ便を一度だけ載せると何件ですか？",
            "Сколько рейсов в списке для обзвона по пропущенным отправлениям, если записать каждый только раз?",
            "Wie lang ist die Rückrufliste wegen ausgefallener Abfahrten, wenn jede Fahrt nur einmal darauf steht?",
            "Combien de trajets figurent sur notre liste de rappels pour départ manqué, une seule fois par trajet ?",
            "Berapa panjang daftar tindak lanjut keberangkatan yang terlewat jika tiap perjalanan hanya dicatat sekali?"),
                    say!(l;
            "Please count the runs we need to follow up for a missed departure, one per run.",
            "请按班次数一数，有多少趟漏发需要跟进，同一趟不要重复算。",
            "Cuenta los viajes que requieren una llamada por salida perdida, una vez cada viaje.",
            "出発漏れで連絡が必要な便を、同じ便は一度として数えてください。",
            "Подсчитайте рейсы для обратного звонка по пропущенному отправлению, каждый только один раз.",
            "Zähl die Fahrten mit Rückrufbedarf wegen einer verpassten Abfahrt, jede Fahrt nur einmal.",
            "Compte les trajets à rappeler pour un départ manqué, une seule fois par trajet.",
            "Hitung perjalanan yang perlu ditindaklanjuti karena gagal berangkat, masing-masing sekali."),
                ],
            )
        }
        (DbProjectionOp::Receiving { evidence }, beat) => {
            super::receiving::variants(&t, &bay, &sku, beat, evidence, l)
        }
        _ => unreachable!("logistics projection"),
    }
}
