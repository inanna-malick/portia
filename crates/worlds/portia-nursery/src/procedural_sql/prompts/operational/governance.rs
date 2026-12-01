use super::*;
use domains::rollup::DeliveryReport;
use crate::procedural_sql::OperationalSqlWorld;

pub(super) fn rollup(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    match beat {
        StoryBeat::Opening => {
            anchors.push(SqlLiteralToken::int(2026));
            let report = match domains::rollup::names(model).report {
                DeliveryReport::ParcelTransit => say!(l;
                    "For October 2026 in Los Angeles local time, give me mean parcel transit time in minutes for each carrier lane.",
                    "按洛杉矶当地时间算，请给我2026年10月各条货运线路的包裹平均运输时间，以分钟计。",
                    "Para octubre de 2026, según la hora local de Los Ángeles, dame el tiempo medio de tránsito de los paquetes en minutos por línea de transporte.",
                    "ロサンゼルス現地時間の2026年10月について、各輸送路線の荷物の平均輸送時間を分単位で教えてください。",
                    "За октябрь 2026 года по времени Лос-Анджелеса покажите для каждого грузового направления среднее время доставки посылок в минутах.",
                    "Wie lange waren Pakete im Oktober 2026 nach Ortszeit Los Angeles je Transportstrecke durchschnittlich unterwegs, in Minuten?",
                    "Pour octobre 2026 en heure locale de Los Angeles, donne-moi la durée moyenne d’acheminement des colis en minutes pour chaque ligne de transport.",
                    "Untuk Oktober 2026 menurut waktu setempat Los Angeles, berapa menit rata-rata waktu pengiriman paket pada tiap jalur angkutan?"),
                DeliveryReport::CallbackDelivery => say!(l;
                    "For October 2026 in Los Angeles local time, give me mean callback delivery latency in minutes for each route.",
                    "按洛杉矶当地时间算，请给我2026年10月各条路由投递回调的平均延迟，以分钟计。",
                    "Para octubre de 2026, según la hora local de Los Ángeles, dame la latencia media de entrega de las notificaciones de retorno en minutos por ruta.",
                    "ロサンゼルス現地時間の2026年10月について、経路別にコールバック配信の平均遅延を分単位で教えてください。",
                    "За октябрь 2026 года по времени Лос-Анджелеса покажите для каждого маршрута среднюю задержку доставки обратных вызовов в минутах.",
                    "Wie hoch war die mittlere Zustellverzögerung der Callbacks je Route im Oktober 2026 nach Ortszeit Los Angeles, in Minuten?",
                    "Pour octobre 2026 en heure locale de Los Angeles, donne-moi le délai moyen de livraison des rappels en minutes par route.",
                    "Untuk Oktober 2026 menurut waktu setempat Los Angeles, berapa menit rata-rata latensi pengiriman callback pada tiap rute?"),
            };
            let scope = say!(l; "Count each confirmed delivery once. Exclude voids, cancellations and deliveries already marked as tests.",
                "每次确认送达只算一次；作废、取消和已经标为测试的都不算。",
                "Cuenta una sola vez cada entrega confirmada. Excluye las anuladas, las canceladas y las ya marcadas como pruebas.",
                "確認済みの配信・配送はそれぞれ一度だけ数え、無効、キャンセル、すでにテスト指定されたものは除いてください。",
                "Каждую подтверждённую доставку учитывайте один раз. Исключите аннулированные, отменённые и уже помеченные как тестовые.",
                "Zähle jede bestätigte Zustellung genau einmal. Ungültige, stornierte und bereits als Test markierte Zustellungen bitte ausschließen.",
                "Compte chaque livraison confirmée une seule fois. Écarte les livraisons invalidées, annulées ou déjà marquées comme tests.",
                "Hitung setiap pengiriman terkonfirmasi satu kali. Keluarkan yang dianggap tidak sah, dibatalkan, atau sudah ditandai sebagai uji coba.");
            format!("{report} {scope}")
        }
        StoryBeat::Complication => {
            say!(l; "On the route with the highest mean in that report, list the deliveries from test sources that are still included, with their latency in minutes and their source.",
            "在刚才报告平均耗时最长的线路上，哪些来自测试源的投递还算在里面？请列出每一笔、延迟分钟数及来源。",
            "Para la ruta con la media más alta de ese informe, enumera las entregas de origen de prueba aún incluidas, con su demora en minutos y su origen.",
            "先ほどの集計で平均が最も高い経路について、テスト元からの送達でまだ集計に含まれるものを、遅延の分数と送信元とともに挙げてください。",
            "Для маршрута с самым высоким средним в отчёте перечислите доставки из тестовых источников, всё ещё учтённые в расчёте. Укажите задержку в минутах и источник каждой.",
            "Liste für die Strecke mit dem höchsten Mittelwert alle noch mitgerechneten Zustellungen aus Testquellen auf, jeweils mit Verzögerung in Minuten und Quelle.",
            "Sur la route dont la moyenne est la plus élevée, liste les livraisons de sources de test encore incluses, avec leur délai en minutes et leur source.",
            "Pada rute dengan rata-rata tertinggi dalam laporan tadi, sebutkan pengiriman dari sumber uji yang masih terhitung, beserta latensi dalam menit dan sumber masing-masing.")
        }
        StoryBeat::Resolution => {
            say!(l; "Is the October reporting period still open for the slowest route? If it is, flag only those test-source deliveries and show the corrected October means by route. If it is closed, leave the records intact and tell me which period blocks the change.",
                "最慢线路的10月报告期还开着吗？如果还开着，只把刚才那些测试来源投递标为测试，再给出各线路修正后的10月平均耗时。如果已经关账，保留原记录，告诉我是哪个报告期阻止了修改。",
                "¿Sigue abierto el período de octubre para la ruta más lenta? Si lo está, marca solo esas entregas de origen de prueba y dame las medias de octubre corregidas por ruta. Si está cerrado, deja los registros intactos e indica qué período impide el cambio.",
                "最も遅い経路の10月の報告期間はまだ締める前ですか。未締めなら、先ほどのテスト元の送達だけに印を付け、訂正後の10月の平均を経路別に教えてください。締め済みなら記録は変更せず、どの期間の締めで変更できないか示してください。",
                "Открыт ли октябрьский отчётный период у самого медленного маршрута? Если да, пометьте только найденные тестовые доставки и покажите исправленные средние за октябрь по маршрутам. Если закрыт, оставьте записи без изменений и укажите период, который мешает исправлению.",
                "Ist der Oktober für die langsamste Strecke noch offen? Wenn ja, markiere nur die gefundenen Zustellungen aus Testquellen und zeige die korrigierten Oktober-Mittelwerte je Strecke. Andernfalls lass die Daten unverändert und nenne den abgeschlossenen Berichtszeitraum.",
                "La période d’octobre est-elle encore ouverte pour la route la plus lente ? Si oui, marque seulement les livraisons des sources de test identifiées et donne les moyennes corrigées d’octobre par route. Sinon, laisse les données en l’état et indique quelle période bloque la correction.",
                "Apakah periode pelaporan Oktober untuk rute terlambat masih terbuka? Jika ya, tandai hanya pengiriman dari sumber uji tadi lalu laporkan rata-rata Oktober yang sudah dikoreksi per rute. Jika sudah ditutup, biarkan datanya dan sebutkan periode yang menghalangi perubahan.")
        }
    }
}

pub(super) fn workspace(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    let studio = model.partition == WorldPartition::CalibrationTrain;
    match beat {
        StoryBeat::Opening => {
            let name = domains::workspace::names(model).name;
            anchors.push(SqlLiteralToken::text(&name));
            say!(l; "Before the migration, show the cached seat count for {name}, the number of seats that haven't been revoked, and the old callback address.",
                "迁移前，请查一下 {name} 缓存的席位数、尚未撤销的席位数，以及旧的回调地址。",
                "Antes de la migración, dame el número de licencias en caché de {name}, cuántas siguen sin revocar y la antigua dirección de retorno.",
                "移行前に {name} のキャッシュ上の席数、取り消されていない席数、旧コールバック先のアドレスを確認してください。",
                "Перед миграцией покажите для {name} число мест в кэше, количество неотозванных мест и прежний адрес обратного вызова.",
                "Zeig mir vor der Migration für {name} die zwischengespeicherte Platzzahl, die Zahl der nicht entzogenen Plätze und die alte Callback-Adresse.",
                "Avant la migration, donne-moi pour {name} le nombre de licences en cache, le nombre de licences non révoquées et l’ancienne adresse de rappel.",
                "Sebelum migrasi, tampilkan jumlah lisensi dalam cache untuk {name}, jumlah yang belum dicabut, dan alamat callback lama.")
        }
        StoryBeat::Complication => {
            let endpoints = if studio { say!(l; "this studio's notification receivers", "这家工作室的通知接收端", "los receptores de notificaciones del estudio", "このスタジオの通知受信先", "приёмники уведомлений студии", "die Benachrichtigungsempfänger des Studios", "les récepteurs de notifications du studio", "penerima notifikasi studio ini") }
                else { say!(l; "this workspace's webhooks", "这个工作区的 webhook", "los webhooks de este espacio de trabajo", "このワークスペースの webhook", "вебхуки рабочего пространства", "die Webhooks des Arbeitsbereichs", "les webhooks de cet espace de travail", "webhook ruang kerja ini") };
            say!(l; "Review {endpoints} after migration. They carry billing notices. Check active destinations and outstanding balances, propose pausing the active destinations, then report which remain enabled.",
                "迁移完成了。请查看{endpoints}，账单通知走的就是这些渠道。核对还启用着哪些目的地、还有哪些款项未付，再提出暂停现用目的地的方案。最后告诉我哪些仍然启用。",
                "Terminó la migración. Revisa {endpoints}, que llevan los avisos de facturación. Comprueba los destinos activos y los saldos pendientes, propón pausar los destinos activos e indica cuáles quedan habilitados.",
                "移行が終わりました。請求通知に使う{endpoints}について、有効な宛先と未払い残高を確認し、有効な宛先の一時停止を提案してください。最終的にどの宛先が有効かも教えてください。",
                "Миграция завершена. Проверьте {endpoints}: через них идут уведомления по счетам. Уточните активные адресаты и непогашенные остатки, предложите приостановить активные адресаты и покажите, какие остались включены.",
                "Die Migration ist abgeschlossen. Prüfe {endpoints}, über die Rechnungsmitteilungen laufen. Kläre, welche Ziele aktiv und welche Beträge offen sind. Schlage vor, die aktiven Ziele zu pausieren, und melde, welche danach aktiv bleiben.",
                "La migration est terminée. Vérifie {endpoints}, qui transmettent les avis de facturation. Fais le point sur les destinations actives et les soldes impayés, propose de suspendre les destinations actives et indique lesquelles restent en service.",
                "Migrasi selesai. Periksa {endpoints} yang digunakan untuk pemberitahuan tagihan. Cek tujuan aktif dan saldo terutang, usulkan penjedaan tujuan aktif, lalu laporkan mana yang tetap aktif.")
        }
        StoryBeat::Resolution => {
            anchors.push(SqlLiteralToken::int(2));
            say!(l; "Retire that account effective November 2 only if the failing production destination has been paused and no unpaid bill has a positive balance. Otherwise keep it open, explain what still needs clearing, and list any blocking bills with their balances in cents.",
                "只有在生产环境中出故障的目的地已暂停、且没有余额大于零的未付账单时，才将该账户于11月2日停用。否则保留账户，说明还需处理什么，列出阻碍停用的账单及余额（分）。",
                "Da de baja esa cuenta con efecto el 2 de noviembre solo si se ha pausado el destino de producción que falla y no queda ningún saldo positivo sin pagar. Si no, mantenla abierta, explica qué falta y lista las facturas que la bloquean con su saldo en céntimos.",
                "本番環境の障害先が停止済みで、未払いの請求に正の残高がなければ、11月2日付でアカウントを廃止してください。それ以外は変更せず、残る問題と、該当する請求書ごとの残高をセントで教えてください。",
                "Закройте эту учётную запись со 2 ноября, только если сбоящий адресат в рабочей среде приостановлен и нет неоплаченных счетов с положительным остатком. Иначе оставьте запись открытой, объясните, что мешает закрытию, и укажите по каждому такому счёту остаток в центах.",
                "Lege das Konto zum 2. November nur still, wenn das fehlerhafte Produktionsziel pausiert ist und keine unbezahlte Rechnung einen positiven Restbetrag hat. Lass es andernfalls offen, erkläre, was noch zu klären ist, und liste die betreffenden Rechnungen mit Restbetrag in Cent auf.",
                "Clôture ce compte au 2 novembre seulement si la destination de production en échec est suspendue et qu’aucun solde positif ne reste impayé. Sinon, laisse le compte ouvert, explique ce qui bloque et donne le solde en centimes de chaque facture en cause.",
                "Nonaktifkan akun itu per 2 November hanya jika tujuan produksi yang bermasalah sudah dijeda dan tidak ada tagihan belum dibayar dengan saldo positif. Jika syaratnya belum terpenuhi, biarkan akun tetap aktif. Jelaskan apa yang harus diselesaikan dan rincikan saldo tiap tagihan penghalang dalam sen.")
        }
    }
}

/// The same case keeps its wording across channels, repeat renders and physical counterfactuals.
pub(super) fn english_request(model: &OperationalSqlWorld, beat: StoryBeat, ipc: bool) -> Option<String> {
    let edition = ((model.seed ^ (model.seed >> 32)) >> 8) % 3;
    if edition == 0 {
        return None;
    }
    match model.state.projection {
        DbProjectionOp::Rollup { .. } => {
            let b = domains::rollup::names(model);
            let noun = b.report.entity_noun();
            let group = b.report.group_noun();
            let measure = b.report.mean_measure();
            Some(match (beat, edition) {
                (StoryBeat::Opening, _) if ipc => format!("Aggregate {measure} by {group} for October 2026, Los Angeles local time. Count each confirmed delivery once; exclude voids, cancellations and existing test flags."),
                (StoryBeat::Complication, _) if ipc => format!("Inspect the highest-mean {group} in the report. List included test-source deliveries with latency in minutes and source."),
                (StoryBeat::Resolution, _) if ipc => format!("Check the October reporting period for the slowest {group}. If open, flag only the identified test-source deliveries and recompute mean latency by {group}. If closed, preserve the records and identify the blocking period."),
                (StoryBeat::Opening, 1) => format!("I'm closing out October 2026 for Los Angeles. How long did {noun} take on average, in minutes, for each {group}? Count a confirmed delivery once even if retried. Leave out voids, cancellations and deliveries already marked as tests."),
                (StoryBeat::Opening, _) => format!("Could you break down October 2026 by {group} for me? Use Los Angeles dates and report the {measure}. Include each confirmed delivery once, skipping anything voided, cancelled or already flagged as a test."),
                (StoryBeat::Complication, 1) => format!("Let's look behind the highest average. In that {group}, which deliveries from test sources made it into the report? For each one I need how many minutes delivery took and its source."),
                (StoryBeat::Complication, _) => format!("Take the slowest {group} in the breakdown you just gave me. Can you trace the test-source deliveries that still count toward its mean? List each delivery with its latency in minutes and source."),
                (StoryBeat::Resolution, 1) => format!("Can we still correct October for the slowest {group}? If its reporting period is open, mark just the deliveries you traced as tests and rerun mean latency by {group}. If it is closed, leave everything as recorded and identify the period that prevents the correction."),
                (StoryBeat::Resolution, _) => format!("Check the reporting period before touching the slowest {group}. If October is closed there, tell me which period blocks the change and leave the deliveries alone. Otherwise mark just those test-source deliveries and give me the revised October averages for every {group}."),
            })
        }
        DbProjectionOp::Workspace { .. } | DbProjectionOp::WorkspaceDirectory { .. } => {
            let b = domains::workspace::names(model);
            let (name, endpoint, customer) = (b.name, b.endpoint, b.customer);
            Some(match (beat, edition) {
                (StoryBeat::Opening, _) if ipc => format!("Capture {name}'s pre-migration seat counts (cached and unrevoked) and its legacy callback address."),
                (StoryBeat::Complication, _) if ipc => format!("Review the {customer}'s active {endpoint}s and outstanding balances. These destinations carry billing notices. Propose pausing active destinations and report which remain enabled."),
                (StoryBeat::Resolution, _) if ipc => format!("Retire the {customer} effective November 2 only if the failing production destination is paused and no positive unpaid balance remains. Otherwise preserve the account, explain the blockers and list outstanding bill IDs and cents."),
                (StoryBeat::Opening, 1) => format!("Before we move {name}, can you reconcile its seats for me? Put the cached total alongside the count of seats still assigned, and include the old callback address."),
                (StoryBeat::Opening, _) => format!("I'm checking the cutover details for {name}. Where did callbacks go before the migration? Alongside that address, show the cached seat total and a fresh count of seats that haven't been revoked."),
                (StoryBeat::Complication, 1) => format!("The cutover is done. These {endpoint}s carry billing notices. Can you check which ones are active and what this {customer} still owes before proposing a pause on the active destinations? Tell me which ones remain enabled."),
                (StoryBeat::Complication, _) => format!("We've finished moving this {customer}. Where are its billing notices going, and what balances are still open? Check the active {endpoint}s, propose pausing them and show which destinations stay enabled."),
                (StoryBeat::Resolution, 1) => format!("Can we retire that {customer} effective November 2? First check that the failing production destination is paused and no positive unpaid balance remains. If either check fails, keep it open and explain why, including the bill numbers and cents still due."),
                (StoryBeat::Resolution, _) => format!("Set the retirement date for that {customer} to November 2 once the failing production destination is paused and no unpaid bill has a positive balance. If we cannot retire it yet, leave it alone and tell me what is outstanding, with each blocking bill and its remaining cents."),
            })
        }
        _ => None,
    }
}

pub(super) fn append_audit_request(request: &mut String, lang: ScenarioLanguage, scheduled: bool, address: Option<crate::procedural_sql::AddressForm>) {
    request.push(' ');
    request.push_str(&say!(lang, address;
        "For each delivery you list, include the number of transit audits on record for its route. We need to know which routes are still waiting for their first inspection.",
        "每列出一笔投递，也请注明所属线路已有几次运输审核记录。我们要看哪些线路还在等首次检查。",
        ["Para cada entrega que enumeres, incluye el número de auditorías de tránsito registradas para su ruta. Queremos saber qué rutas siguen pendientes de su primera inspección.",
             "Para cada entrega que enumere, incluya el número de auditorías de tránsito registradas para su ruta. Queremos saber qué rutas siguen pendientes de su primera inspección."],
        "挙げた送達ごとに、その経路の輸送監査の記録件数も付けてください。どの経路がまだ初回検査待ちかを確認したいです。",
        ["Для каждой указанной доставки приведите число зарегистрированных транспортных проверок её маршрута. Хотим понять, какие маршруты ещё ждут первого осмотра.",
             "Для каждой указанной доставки приведи число зарегистрированных транспортных проверок её маршрута. Хотим понять, какие маршруты ещё ждут первого осмотра."],
        ["Gib bei jeder aufgeführten Zustellung auch die Zahl der dokumentierten Transportprüfungen auf ihrer Strecke an. Wir wollen sehen, welche Strecken noch auf ihre erste Prüfung warten.",
             "Geben Sie bei jeder aufgeführten Zustellung auch die Zahl der dokumentierten Transportprüfungen auf ihrer Strecke an. Wir wollen sehen, welche Strecken noch auf ihre erste Prüfung warten."],
        ["Pour chaque livraison citée, indique aussi combien d’audits de transit figurent au dossier de sa route. On cherche les routes qui attendent encore leur première inspection.",
             "Pour chaque livraison citée, indiquez aussi combien d’audits de transit figurent au dossier de sa route. On cherche les routes qui attendent encore leur première inspection."],
        "Untuk tiap pengiriman yang disebutkan, sertakan jumlah audit transit yang tercatat untuk rutenya. Kami perlu tahu rute mana yang masih menunggu pemeriksaan pertama."));
    if scheduled {
        request.push(' ');
        request.push_str(&say!(lang, address;
            "If the route has an inspection scheduled, count only audits before that appointment.",
            "如果该线路已排定检查时间，只计算预约时间之前的审核。",
            ["Si la ruta tiene una inspección programada, cuenta solo las auditorías anteriores a esa cita.",
             "Si la ruta tiene una inspección programada, cuente solo las auditorías anteriores a esa cita."],
            "その経路に検査の予定があれば、予定日時より前の監査だけを数えてください。",
            ["Если осмотр маршрута уже назначен, считайте только проверки до назначенного времени.",
             "Если осмотр маршрута уже назначен, считай только проверки до назначенного времени."],
            ["Ist für die Strecke eine Prüfung angesetzt, zähle nur die Prüfungen vor diesem Termin.",
             "Ist für die Strecke eine Prüfung angesetzt, zählen Sie nur die Prüfungen vor diesem Termin."],
            ["Si une inspection est prévue pour la route, compte uniquement les audits antérieurs au rendez-vous.",
             "Si une inspection est prévue pour la route, comptez uniquement les audits antérieurs au rendez-vous."],
            "Jika pemeriksaan untuk rute itu sudah dijadwalkan, hitung hanya audit sebelum waktu pemeriksaan tersebut."));
    }
}
