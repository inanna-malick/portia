use super::*;
use domains::rollup::DeliveryReport;

fn ipc(model: &OperationalSqlWorld, beat: StoryBeat) -> Vec<String> {
    if !matches!(model.state.projection, DbProjectionOp::Rollup { .. }) {
        return super::workspace::ipc(model, beat);
    }
    let report = domains::rollup::names(model).report;
    let (group, items, measure) = (
        report.group_noun(),
        report.entity_noun(),
        report.mean_measure(),
    );
    match beat {
        StoryBeat::Opening => directives![
            "Report {measure} by {group} for October 2026 in Los Angeles local time. Count each confirmed delivery once and exclude voids, cancellations and deliveries already flagged as tests.",
            "Reconcile October 2026 {items} using Los Angeles dates. Give {measure} for each {group}, counting only confirmed deliveries once and omitting voided, cancelled and already test-marked deliveries.",
            "Calculate {measure} separately for each {group} over October 2026 in Los Angeles. Deduplicate confirmed deliveries and omit voids, cancellations and deliveries flagged as tests.",
            "Prepare the October 2026 delivery report by {group} using Los Angeles local dates. Return {measure} with each confirmed delivery counted once after excluding voided, cancelled and already test-flagged deliveries.",
            "Aggregate October 2026 {items} by {group} on the Los Angeles calendar. Return {measure}, ignoring voids, cancellations and already-marked tests, with one contribution per confirmed delivery.",
            "For each {group}, determine {measure} during October 2026 local to Los Angeles. Include confirmed deliveries once even if retried, excluding voided, cancelled and previously test-marked deliveries.",
        ],
        StoryBeat::Complication => {
            let mut variants = directives![
                "Find the {group} with the highest mean in that report. List each included test-source delivery there, its latency in minutes and its source.",
                "Inspect the highest-mean {group} from the previous report. Return the test-source deliveries still counted, with minutes of latency and the source for each.",
                "Identify still-counted deliveries originating from test sources on the slowest {group}. Supply delivery identity, minutes of latency and source.",
                "Trace test-source contributions to the {group} with the greatest average delivery time. Return every such included delivery alongside its latency in minutes and source.",
                "From the report's highest-mean {group}, enumerate included deliveries with test origins. Give the delivery, duration in minutes and origin for every entry.",
                "Review the slowest {group}'s reported average. List which deliveries from test sources contributed, the latency in minutes of each, and where each originated.",
            ];
            if model.state.disturbances.linked_history {
                for request in &mut variants {
                    request.push_str(" For each listed delivery include the number of transit audits recorded for its route.");
                    if model.state.disturbances.nullable_facet {
                        request.push_str(" If its route has an inspection scheduled, count only audits before that appointment.");
                    }
                }
            }
            variants
        }
        StoryBeat::Resolution => directives![
            "Check the October reporting period for the slowest {group}. If open, flag only the identified test-source deliveries and report corrected October averages by {group}. If closed, preserve the records and identify the blocking period.",
            "Correct the slowest {group} only if the October period is open. Mark the traced test-source deliveries alone, then recompute October means by {group}. Otherwise return the blocking period without editing.",
            "Determine whether October is open for the highest-mean {group}. For an open period, apply test flags solely to the identified deliveries and recalculate October means by {group}. For a closed period, name it and leave the data unchanged.",
            "Gate the October correction on the reporting period for the slowest {group}. When open, mark just the identified test-source deliveries and return revised October means by {group}. When closed, withhold all edits and state the blocking period.",
            "If the slowest {group}'s October period is closed, keep the records intact and identify that period. If open, flag only its previously traced test-source deliveries and supply the corrected October averages by {group}.",
            "Reconcile the slowest {group} with its October reporting period. An open period permits flagging only the identified test-source deliveries and reporting corrected means by {group}. If closed, do not edit and return the period preventing correction.",
        ],
    }
}

pub(super) fn variants(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
    channel: InteractionChannel,
    address: Option<crate::procedural_sql::AddressForm>,
) -> Vec<String> {
    if channel.is_subagent() {
        return ipc(model, beat);
    }
    if !matches!(model.state.projection, DbProjectionOp::Rollup { .. }) {
        return super::workspace::variants(model, beat, l);
    }
    match beat {
        StoryBeat::Opening => {
            let scope = match domains::rollup::names(model).report {
                DeliveryReport::ParcelTransit => [
                    say!(l, address;
            "I’m checking October 2026 parcel transit by carrier lane, using Los Angeles local dates.",
            "我在按洛杉矶当地日期核对2026年10月各货运线路的包裹运输用时。",
            "Estoy revisando el tránsito de paquetes por línea de transporte en octubre de 2026, según la hora local de Los Ángeles.",
            "ロサンゼルス現地時間の2026年10月について、輸送路線別の荷物の輸送時間を見ています。",
            "Сверяю время доставки посылок по грузовым направлениям за октябрь 2026 года по времени Лос-Анджелеса.",
            "Ich prüfe die Paketlaufzeiten je Transportstrecke im Oktober 2026 nach Ortszeit Los Angeles.",
            ["Je vérifie le temps d’acheminement des colis par ligne pour octobre 2026, heure locale de Los Angeles.",
             "Je vérifiez le temps d’acheminement des colis par ligne pour octobre 2026, heure locale de Los Angeles."],
            "Saya memeriksa lama pengiriman paket per jalur angkutan pada Oktober 2026 menurut waktu setempat Los Angeles."),
                    say!(l, address;
            "For the parcel transit report, use a separate line per carrier lane and the October 2026 calendar in Los Angeles.",
            "包裹运输报告按货运线路分行，用洛杉矶当地的2026年10月。",
            ["En el informe de tránsito de paquetes, separa las líneas de transporte y usa el mes de octubre de 2026 de Los Ángeles.",
             "En el informe de tránsito de paquetes, separe las líneas de transporte y use el mes de octubre de 2026 de Los Ángeles."],
            "荷物の輸送時間の報告は輸送路線ごとに分け、ロサンゼルスの2026年10月として集計してください。",
            ["В отчёте о доставке посылок возьмите каждое грузовое направление отдельно и октябрь 2026 года по календарю Лос-Анджелеса.",
             "В отчёте о доставке посылок возьми каждое грузовое направление отдельно и октябрь 2026 года по календарю Лос-Анджелеса."],
            "Für den Paketlaufzeitbericht brauche ich jede Transportstrecke einzeln für den Oktober 2026 in Los Angeles.",
            ["Pour le bilan des transports de colis, distingue chaque ligne et prends le mois d’octobre 2026 selon le calendrier de Los Angeles.",
             "Pour le bilan des transports de colis, distinguez chaque ligne et prenez le mois d’octobre 2026 selon le calendrier de Los Angeles."],
            "Untuk laporan transit paket, pisahkan tiap jalur angkutan dan gunakan bulan Oktober 2026 menurut kalender Los Angeles."),
                ],
                DeliveryReport::CallbackDelivery => [
                    say!(l, address;
            "I’m checking callback delivery times by route for October 2026, using Los Angeles local dates.",
            "我在按洛杉矶当地日期核对2026年10月各路由的回调投递延迟。",
            "Estoy revisando la latencia de entrega de las notificaciones de retorno por ruta en octubre de 2026, según la hora local de Los Ángeles.",
            "ロサンゼルス現地時間の2026年10月について、経路別のコールバック配信遅延を見ています。",
            "Сверяю задержки доставки обратных вызовов по маршрутам за октябрь 2026 года по времени Лос-Анджелеса.",
            "Ich prüfe die Zustellzeiten der Callbacks je Route im Oktober 2026 nach Ortszeit Los Angeles.",
            ["Je vérifie les délais de livraison des rappels par route pour octobre 2026, heure locale de Los Angeles.",
             "Je vérifiez les délais de livraison des rappels par route pour octobre 2026, heure locale de Los Angeles."],
            "Saya memeriksa latensi pengiriman callback per rute pada Oktober 2026 menurut waktu setempat Los Angeles."),
                    say!(l, address;
            "For the callback delivery report I need each route separately and the October 2026 calendar in Los Angeles.",
            "回调投递报告需要分路由统计，用洛杉矶当地的2026年10月。",
            "Para el informe de entrega de notificaciones de retorno necesito cada ruta por separado y el mes de octubre de 2026 en Los Ángeles.",
            "コールバック配信の報告は経路ごとに分け、ロサンゼルスの2026年10月として集計してください。",
            "Для отчёта о доставке обратных вызовов нужны отдельные маршруты и октябрь 2026 года по календарю Лос-Анджелеса.",
            "Für den Callback-Zustellbericht brauche ich jede Route einzeln für den Oktober 2026 in Los Angeles.",
            ["Pour le bilan des livraisons de rappels, distingue chaque route et prends le mois d’octobre 2026 selon le calendrier de Los Angeles.",
             "Pour le bilan des livraisons de rappels, distinguez chaque route et prenez le mois d’octobre 2026 selon le calendrier de Los Angeles."],
            "Untuk laporan pengiriman callback, pisahkan tiap rute dan gunakan bulan Oktober 2026 menurut kalender Los Angeles."),
                ],
            };
            bodies(
                scope,
                [
                    say!(l, address;
            "How many minutes did delivery take on average? Count each confirmed delivery once, excluding voids, cancellations and deliveries already flagged as tests.",
            "平均用了多少分钟？每次确认投递只算一次，作废、取消和已标为测试的都不算。",
            ["¿Cuántos minutos tardó la entrega de media? Cuenta cada entrega confirmada una vez, excluyendo anuladas, canceladas y las ya marcadas como pruebas.",
             "¿Cuántos minutos tardó la entrega de media? Cuente cada entrega confirmada una vez, excluyendo anuladas, canceladas y las ya marcadas como pruebas."],
            "平均何分かかりましたか。確認済みの送達を一度だけ数え、無効・キャンセル・テスト指定済みは除いてください。",
            ["Сколько минут в среднем занимала доставка? Каждую подтверждённую доставку считайте один раз, исключив аннулированные, отменённые и уже помеченные тестовыми.",
             "Сколько минут в среднем занимала доставка? Каждую подтверждённую доставку считай один раз, исключив аннулированные, отменённые и уже помеченные тестовыми."],
            ["Wie viele Minuten dauerte die Zustellung im Mittel? Zähle jede bestätigte Zustellung einmal, ohne ungültige, stornierte oder bereits als Test markierte Zustellungen.",
             "Wie viele Minuten dauerte die Zustellung im Mittel? Zählen Sie jede bestätigte Zustellung einmal, ohne ungültige, stornierte oder bereits als Test markierte Zustellungen."],
            ["Combien de minutes la livraison a-t-elle pris en moyenne ? Compte chaque livraison confirmée une fois, hors livraisons invalidées, annulées ou déjà marquées comme tests.",
             "Combien de minutes la livraison a-t-elle pris en moyenne ? Comptez chaque livraison confirmée une fois, hors livraisons invalidées, annulées ou déjà marquées comme tests."],
            "Berapa menit rata-rata waktu pengiriman? Hitung sekali tiap pengiriman terkonfirmasi, kecuali yang tidak sah, dibatalkan atau sudah ditandai sebagai uji coba."),
                    say!(l, address;
            "Give me the mean in minutes for confirmed deliveries, one observation per delivery. Leave out voided, cancelled and already test-marked deliveries.",
            "给我已确认投递的平均分钟数，每次投递只记一次；排除作废、取消和已经标记为测试的投递。",
            ["Dame el promedio en minutos de las entregas confirmadas, una vez por entrega. Omite las invalidadas, canceladas o ya identificadas como pruebas.",
             "Deme el promedio en minutos de las entregas confirmadas, una vez por entrega. Omita las invalidadas, canceladas o ya identificadas como pruebas."],
            "確認済みの送達一件を一回として平均を分単位で教えてください。無効、取消、すでにテストと指定されている送達は対象外です。",
            ["Нужно среднее в минутах по подтверждённым доставкам, по одному наблюдению на доставку. Исключите аннулированные, отменённые и уже отмеченные как тестовые.",
             "Нужно среднее в минутах по подтверждённым доставкам, по одному наблюдению на доставку. Исключи аннулированные, отменённые и уже отмеченные как тестовые."],
            ["Gib mir den Mittelwert in Minuten für bestätigte Zustellungen, je Zustellung ein Wert. Ungültige, stornierte und schon als Test gekennzeichnete bitte weglassen.",
             "Geben Sie mir den Mittelwert in Minuten für bestätigte Zustellungen, je Zustellung ein Wert. Ungültige, stornierte und schon als Test gekennzeichnete bitte weglassen."],
            ["Donne-moi la moyenne en minutes pour les livraisons confirmées, une observation par livraison. Laisse de côté celles qui sont invalidées, annulées ou déjà marquées comme tests.",
             "Donnez-moi la moyenne en minutes pour les livraisons confirmées, une observation par livraison. Laissez de côté celles qui sont invalidées, annulées ou déjà marquées comme tests."],
            "Berikan rata-rata menit pengiriman terkonfirmasi, satu pengamatan per pengiriman. Kecualikan yang tidak sah, dibatalkan, atau sudah diberi tanda uji."),
                    say!(l, address;
            "What’s the average delivery time in minutes after excluding voids, cancellations and known test flags and counting a confirmed delivery just once even if retried?",
            "排除作废、取消和已标记的测试投递，每次确认投递即便重试也只算一次，平均耗时多少分钟？",
            "¿Qué tiempo medio en minutos resulta al quitar anulaciones, cancelaciones y entregas ya marcadas de prueba, contando una sola vez cada entrega confirmada aunque se reintentara?",
            "無効、取消、テスト指定済みを除き、再試行の有無にかかわらず確認済みの送達を一度だけ数えると、平均は何分ですか？",
            "Сколько минут составляет средняя доставка, если исключить аннулированные, отменённые и уже помеченные тестовыми, а подтверждённую доставку считать один раз даже при повторной попытке?",
            "Wie hoch ist die mittlere Zustellzeit in Minuten, wenn ungültige, stornierte und bereits als Test markierte entfallen und bestätigte Zustellungen auch bei Wiederholung nur einmal zählen?",
            ["Quel est le délai moyen en minutes si l’on exclut les livraisons invalidées, annulées et déjà marquées comme tests et que l’on compte chaque livraison confirmée une fois, même après relance ?",
             "Quel est le délai moyen en minutes si l’on exclut les livraisons invalidées, annulées et déjà marquées comme tests et que l’on comptez chaque livraison confirmée une fois, même après relance ?"],
            "Berapa rata-rata waktu pengiriman dalam menit setelah mengecualikan yang tidak sah, dibatalkan dan sudah ditandai uji, dengan tiap pengiriman terkonfirmasi dihitung sekali walau dicoba ulang?"),
                ],
            )
        }
        StoryBeat::Complication => {
            let mut result = bodies(
                [
                    say!(l, address;
            "Take the route with the highest mean delivery time in the report we just ran.",
            "请看刚才报告里平均投递用时最长的线路。",
            ["Toma la ruta con el mayor tiempo medio de entrega del informe anterior.",
             "Tome la ruta con el mayor tiempo medio de entrega del informe anterior."],
            "先ほどの報告で平均送達時間が最も長かった経路を見てください。",
            ["Возьмите маршрут с наибольшим средним временем доставки в предыдущем отчёте.",
             "Возьми маршрут с наибольшим средним временем доставки в предыдущем отчёте."],
            ["Nimm die Strecke mit der höchsten mittleren Zustellzeit aus dem letzten Bericht.",
             "Nehmen Sie die Strecke mit der höchsten mittleren Zustellzeit aus dem letzten Bericht."],
            ["Prends la route dont le temps de livraison moyen est le plus élevé dans le rapport précédent.",
             "Prenez la route dont le temps de livraison moyen est le plus élevé dans le rapport précédent."],
            "Ambil rute dengan rata-rata waktu pengiriman tertinggi pada laporan tadi."),
                    say!(l, address;
            "I want to check what went into the slowest route’s average.",
            "我想核对平均耗时最慢的线路到底计入了哪些投递。",
            "Quiero revisar qué entró en la media de la ruta más lenta.",
            "平均が最も遅い経路について、集計の中身を確認したいです。",
            "Хочу проверить, что вошло в среднее для самого медленного маршрута.",
            "Ich möchte prüfen, was in den Mittelwert der langsamsten Strecke eingegangen ist.",
            "Je veux vérifier ce qui est entré dans la moyenne de la route la plus lente.",
            "Saya ingin memeriksa apa yang masuk dalam perhitungan rata-rata rute paling lambat."),
                ],
                [
                    say!(l, address;
            "Which deliveries from test sources are still included? Show me each delivery, its time in minutes and its source.",
            "还有哪些来自测试源的投递算在里面？请逐笔列出投递、耗时分钟数和来源。",
            ["¿Qué entregas de fuentes de prueba siguen incluidas? Muéstrame cada entrega, su tiempo en minutos y su origen.",
             "¿Qué entregas de fuentes de prueba siguen incluidas? Muéstreme cada entrega, su tiempo en minutos y su origen."],
            "テスト元からの送達でまだ含まれているものを、各送達と所要分数、送信元とともに挙げてください。",
            ["Какие доставки из тестовых источников всё ещё учтены? Покажите каждую, её задержку в минутах и источник.",
             "Какие доставки из тестовых источников всё ещё учтены? Покажи каждую, её задержку в минутах и источник."],
            ["Welche Zustellungen aus Testquellen zählen noch mit? Zeig jede mit Zeit in Minuten und Quelle.",
             "Welche Zustellungen aus Testquellen zählen noch mit? Zeigen Sie jede mit Zeit in Minuten und Quelle."],
            ["Quelles livraisons de sources de test comptent encore ? Indique chacune, son délai en minutes et sa source.",
             "Quelles livraisons de sources de test comptent encore ? Indiquez chacune, son délai en minutes et sa source."],
            "Pengiriman dari sumber uji mana yang masih terhitung? Tampilkan masing-masing, latensinya dalam menit, dan sumbernya."),
                    say!(l, address;
            "List the test-origin deliveries that contributed to that result, with latency in minutes and origin for each.",
            "请列出参与计算的测试来源投递，并给出各笔的延迟分钟数和来源。",
            ["Enumera las entregas de origen de prueba que contribuyeron al resultado, con la demora en minutos y el origen de cada una.",
             "Enumere las entregas de origen de prueba que contribuyeron al resultado, con la demora en minutos y el origen de cada una."],
            "結果に含まれたテスト元の送達を列挙し、それぞれの遅延を分単位で、送信元とともに示してください。",
            ["Перечислите доставки из тестовых источников, попавшие в результат, с задержкой в минутах и источником каждой.",
             "Перечисли доставки из тестовых источников, попавшие в результат, с задержкой в минутах и источником каждой."],
            ["Liste die mitgerechneten Zustellungen aus Testquellen jeweils mit Verzögerung in Minuten und Herkunft auf.",
             "Listen Sie die mitgerechneten Zustellungen aus Testquellen jeweils mit Verzögerung in Minuten und Herkunft auf."],
            ["Liste les livraisons provenant de sources de test qui ont contribué au résultat, avec leur délai en minutes et leur origine.",
             "Listez les livraisons provenant de sources de test qui ont contribué au résultat, avec leur délai en minutes et leur origine."],
            "Daftarkan pengiriman dari sumber uji yang berkontribusi pada hasil itu, beserta latensi dalam menit dan asal masing-masing."),
                    say!(l, address;
            "I need one line per delivery still counted despite coming from a test source. Include its delivery details: which delivery, how many minutes, and where it came from.",
            "请把仍计入结果的测试源投递逐笔列出：哪笔投递、用了多少分钟、来自哪个来源。",
            "Necesito una línea por entrega de origen de prueba que aún se cuente: cuál fue, cuántos minutos tardó y de dónde vino.",
            "まだ数えられているテスト元の送達ごとに、どの送達か、何分かかったか、どこから来たかを一行にまとめてください。",
            "Для каждой всё ещё учтённой доставки из тестового источника нужна строка: какая это доставка, сколько минут заняла и откуда пришла.",
            "Ich brauche je mitgezählter Zustellung aus einer Testquelle eine Zeile: welche Zustellung, wie viele Minuten und woher.",
            "J’ai besoin d’une ligne par livraison de source de test encore comptée : laquelle, combien de minutes et de quelle source.",
            "Saya perlu satu baris per pengiriman dari sumber uji yang masih dihitung: pengiriman mana, berapa menit, dan dari mana asalnya."),
                ],
            );
            if model.state.disturbances.linked_history {
                for request in &mut result {
                    super::super::governance::append_audit_request(
                        request,
                        l,
                        model.state.disturbances.nullable_facet,
                        address,
                    );
                }
            }
            result
        }
        StoryBeat::Resolution => bodies(
            [
                say!(l, address;
            "Check whether the October reporting period for that slowest route is open before changing any delivery flags.",
            "改投递标记前，请查最慢线路的10月报告期是否还开放。",
            ["Antes de cambiar marcas, comprueba si sigue abierto el período de octubre de esa ruta más lenta.",
             "Antes de cambiar marcas, compruebe si sigue abierto el período de octubre de esa ruta más lenta."],
            "印を変更する前に、最も遅い経路の10月の報告期間が開いているか確認してください。",
            ["Прежде чем менять пометки, проверьте, открыт ли октябрьский период для самого медленного маршрута.",
             "Прежде чем менять пометки, проверь, открыт ли октябрьский период для самого медленного маршрута."],
            ["Prüfe vor einer Änderung der Markierungen, ob der Oktoberzeitraum der langsamsten Strecke offen ist.",
             "Prüfen Sie vor einer Änderung der Markierungen, ob der Oktoberzeitraum der langsamsten Strecke offen ist."],
            ["Avant de changer les marquages, vérifie si la période d’octobre de cette route la plus lente est ouverte.",
             "Avant de changer les marquages, vérifiez si la période d’octobre de cette route la plus lente est ouverte."],
            "Sebelum mengubah tanda, cek apakah periode laporan Oktober pada rute paling lambat masih terbuka."),
                say!(l, address;
            "We can correct that slowest route’s report only while its October period remains open.",
            "最慢线路的10月报告期仍开放的时候，我们才能更正报告。",
            "Solo podemos corregir el informe de esa ruta más lenta si su período de octubre sigue abierto.",
            "最も遅い経路の報告を訂正できるのは、その10月の報告期間が開いている場合だけです。",
            "Исправить отчёт самого медленного маршрута можно лишь при открытом октябрьском периоде.",
            "Wir dürfen den Bericht der langsamsten Strecke nur korrigieren, solange ihr Oktoberzeitraum offen ist.",
            "On peut corriger le rapport de la route la plus lente seulement si sa période d’octobre reste ouverte.",
            "Kita hanya boleh mengoreksi laporan rute paling lambat itu jika periode Oktober masih terbuka."),
            ],
            [
                say!(l, address;
            "If open, flag only the test-source deliveries we identified and give me the corrected October means by route. If closed, leave everything unchanged and name the blocking period.",
            "若开放，只标记刚查出的测试源投递，给我各线路修正后的10月平均耗时；若已关闭，原样保留并指出哪个期间阻止了更改。",
            ["Si está abierto, marca solo las entregas de prueba identificadas y dame las medias corregidas de octubre por ruta. Si está cerrado, no cambies nada e identifica el período que lo impide.",
             "Si está abierto, marque solo las entregas de prueba identificadas y deme las medias corregidas de octubre por ruta. Si está cerrado, no cambie nada e identifique el período que lo impide."],
            "未締めなら特定したテスト元の送達だけに印を付け、訂正後の10月平均を経路別に示してください。締め済みなら変更せず、どの期間が妨げか教えてください。",
            ["Если период открыт, пометьте только найденные доставки из тестовых источников и покажите исправленные октябрьские средние по маршрутам. Если закрыт, ничего не меняйте и назовите блокирующий период.",
             "Если период открыт, пометь только найденные доставки из тестовых источников и покажи исправленные октябрьские средние по маршрутам. Если закрыт, ничего не меняй и назови блокирующий период."],
            ["Ist er offen, markiere nur die ermittelten Zustellungen aus Testquellen und gib die korrigierten Oktobermittel je Strecke an. Ist er geschlossen, ändere nichts und nenne den sperrenden Zeitraum.",
             "Ist er offen, markieren Sie nur die ermittelten Zustellungen aus Testquellen und geben Sie die korrigierten Oktobermittel je Strecke an. Ist er geschlossen, ändern Sie nichts und nennen Sie den sperrenden Zeitraum."],
            ["Si elle est ouverte, marque uniquement les livraisons de test identifiées et donne les moyennes d’octobre corrigées par route. Si elle est close, ne modifie rien et indique la période bloquante.",
             "Si elle est ouverte, marquez uniquement les livraisons de test identifiées et donnez les moyennes d’octobre corrigées par route. Si elle est close, ne modifiez rien et indiquez la période bloquante."],
            "Jika terbuka, tandai hanya pengiriman dari sumber uji yang tadi ditemukan dan beri rata-rata Oktober terkoreksi per rute. Jika tertutup, jangan ubah apa pun dan sebutkan periode penghalang."),
                say!(l, address;
            "For an open period, mark those identified deliveries as tests and no others, then recalculate October’s average for each route. For a closed period, report which period prevents the correction and keep the records intact.",
            "期间开放则只把查出的那些投递标作测试，再重算每条线路的10月均值；期间已关闭则说明哪个期间阻止更正，不动原记录。",
            ["Con el período abierto, marca como pruebas solo esas entregas y vuelve a calcular la media de octubre por ruta. Con el período cerrado, conserva los registros e indica qué período impide la corrección.",
             "Con el período abierto, marque como pruebas solo esas entregas y vuelva a calcular la media de octubre por ruta. Con el período cerrado, conserve los registros e indique qué período impide la corrección."],
            "期間が開いていれば該当の送達のみをテストとしてマークし、経路ごとの10月平均を計算し直してください。閉じていれば記録を保ち、訂正を阻む期間を示してください。",
            ["При открытом периоде пометьте тестовыми только эти доставки и пересчитайте октябрьское среднее по каждому маршруту. При закрытом оставьте записи как есть и укажите, какой период препятствует исправлению.",
             "При открытом периоде пометь тестовыми только эти доставки и пересчитай октябрьское среднее по каждому маршруту. При закрытом оставь записи как есть и укажи, какой период препятствует исправлению."],
            ["Bei offenem Zeitraum markiere ausschließlich diese ermittelten Zustellungen als Tests und berechne die Oktobermittel je Strecke neu. Bei geschlossenem nenne die sperrende Periode und lass die Daten unberührt.",
             "Bei offenem Zeitraum markieren Sie ausschließlich diese ermittelten Zustellungen als Tests und berechnen Sie die Oktobermittel je Strecke neu. Bei geschlossenem nennen Sie die sperrende Periode und lassen Sie die Daten unberührt."],
            ["Pour une période ouverte, marque ces seules livraisons comme tests et recalcule la moyenne d’octobre de chaque route. Pour une période close, laisse les données intactes et indique quelle période empêche la correction.",
             "Pour une période ouverte, marquez ces seules livraisons comme tests et recalculez la moyenne d’octobre de chaque route. Pour une période close, laissez les données intactes et indiquez quelle période empêche la correction."],
            "Jika periodenya terbuka, tandai kiriman yang teridentifikasi itu saja sebagai uji lalu hitung ulang rata-rata Oktober setiap rute. Jika tertutup, pertahankan catatannya dan laporkan periode yang menghalangi koreksi."),
                say!(l, address;
            "A closed period means no edits; tell me which period blocks us. Otherwise apply the test flag only to the deliveries we traced and send the revised October mean delivery times for every route.",
            "如果已关账就不要改，告诉我是哪个期间阻挡了操作。否则只给追查出的投递加上测试标记，并发来每条线路修订后的10月平均用时。",
            ["Si el período está cerrado, no edites e indica cuál nos bloquea. De lo contrario, marca como pruebas solo las entregas rastreadas y envía los tiempos medios de octubre revisados para todas las rutas.",
             "Si el período está cerrado, no edite e indique cuál nos bloquea. De lo contrario, marque como pruebas solo las entregas rastreadas y envíe los tiempos medios de octubre revisados para todas las rutas."],
            "期間が閉じていれば編集せず、どの期間が妨げか知らせてください。そうでなければ追跡した送達だけをテストに指定し、全経路について改訂後の10月平均時間を示してください。",
            ["Если период закрыт, не вносите правок и назовите блокирующий период. В противном случае отметьте тестовыми лишь найденные доставки и верните обновлённые октябрьские средние по всем маршрутам.",
             "Если период закрыт, не вноси правок и назови блокирующий период. В противном случае отметь тестовыми лишь найденные доставки и верни обновлённые октябрьские средние по всем маршрутам."],
            ["Bei einem Abschluss keine Änderungen; sag mir, welcher Zeitraum sperrt. Sonst setze das Testkennzeichen nur für die ermittelten Zustellungen und schicke die neuen Oktobermittel für jede Strecke.",
             "Bei einem Abschluss keine Änderungen; sagen Sie mir, welcher Zeitraum sperrt. Sonst setzen Sie das Testkennzeichen nur für die ermittelten Zustellungen und schicken Sie die neuen Oktobermittel für jede Strecke."],
            ["Si la période est close, aucune modification : précise laquelle nous bloque. Sinon, marque comme tests les seules livraisons retrouvées et communique les délais moyens d’octobre révisés pour chaque route.",
             "Si la période est close, aucune modification : précisez laquelle nous bloque. Sinon, marquez comme tests les seules livraisons retrouvées et communiquez les délais moyens d’octobre révisés pour chaque route."],
            "Jika periode sudah ditutup, jangan menyunting dan beri tahu periode mana yang memblokir. Jika terbuka, beri tanda uji hanya pada kiriman yang ditelusuri lalu kirim rata-rata durasi Oktober terbaru bagi setiap rute."),
            ],
        ),
    }
}
