use super::*;
use crate::procedural_sql::{OperationalWorldPurpose, ScenarioControl};

fn ipc(model: &OperationalSqlWorld, beat: StoryBeat) -> Vec<String> {
    if matches!(model.state.projection, DbProjectionOp::CohortRollup { .. }) {
        let b = domains::audience::names(model);
        let (topic, scope, people) = (b.campaign, b.scope, b.noun);
        return match beat {
            StoryBeat::Opening => directives![
                "Return the distinct {people} count for {topic} {scope} separately on October 30 and 31.",
                "Report daily unique attendance for {topic} {scope} on October 30 and 31, using distinct {people} within each day.",
                "Count participating {people} on October 30 and 31 for {topic} {scope}. Deduplicate within each date and report the two counts.",
                "Produce separate October 30 and 31 reach totals for {topic} {scope} measured in distinct {people}.",
                "Calculate daily attendance for {topic} {scope}, counting each of the {people} only once per day on October 30 and 31.",
                "Summarize {topic} {scope} by day for October 30 and 31. Supply the number of different {people} who attended each day.",
            ],
            StoryBeat::Complication => directives![
                "Count distinct {people} across both days of that {topic} together.",
                "Report a single two-day reach figure for the {topic}, deduplicating {people} who appeared on both days.",
                "Calculate how many different {people} attended the {topic} on either day of the two-day interval.",
                "Determine the total reach of the {topic} across the two dates with one count per participant.",
                "Combine the two attendance days for that {topic}. Return the unique {people} count over the full interval.",
                "Reconcile overall attendance at the {topic} by counting distinct {people} over the two days as a whole.",
            ],
            StoryBeat::Resolution if model.purpose == OperationalWorldPurpose::Control(ScenarioControl::AudienceClaimSupport) => directives![
                "Assess whether the retained records establish at least 100 distinct {people} at the {topic} across the two days.",
                "Determine whether the surviving records substantiate a combined two-day reach of 100 or more distinct {people}.",
                "Evaluate the evidence for a two-day {topic} attendance claim of at least 100 different {people}.",
                "Report whether a minimum of 100 distinct {people} across both days is supported by the retained attendance data.",
                "Decide from the retained records whether the claim of at least 100 different {people} over the two days is justified.",
                "Verify whether the records establish that the combined {topic} reach met the threshold of 100 different {people}.",
            ],
            StoryBeat::Resolution => directives![
                "Determine whether at least 100 different {people} participated in the {topic} across both days.",
                "Report whether the combined two-day attendance reached 100 distinct {people}.",
                "Evaluate the actual reach of the {topic} against a minimum of 100 different {people} across the two dates.",
                "Count an attendee once across both days and determine whether attendance reached at least 100.",
                "Assess whether 100 or more unique {people} attended the {topic} on either of the two days combined.",
                "Resolve whether the combined two-day participation met the threshold of 100 distinct {people}.",
            ],
        };
    }
    let b = domains::jobs::names(model);
    let (scope, topic, job) = (b.scope, b.batch, b.noun);
    match beat {
        StoryBeat::Opening => directives![
            "Return the number of completed {job}s in {topic} {scope} and their mean runtime in seconds.",
            "Summarize completions for {topic} {scope}. Provide the completed {job} count together with average seconds per completed {job}.",
            "Count finished {job}s in {topic} {scope} and report the average runtime of those finished {job}s in seconds.",
            "For {topic} {scope}, calculate two figures over completed {job}s: count and mean elapsed seconds.",
            "Produce the completion report for {topic} {scope}, giving number finished and mean duration in seconds for that population.",
            "Measure completed work within {topic} {scope}. Return the count of finished {job}s and the arithmetic mean of their runtimes in seconds.",
        ],
        StoryBeat::Complication => directives![
            "Determine eventual mean runtime in seconds across all {job}s in the {topic}, including those still running.",
            "Report the final average duration in seconds for the entire {topic}. Include ongoing {job}s in the population.",
            "Calculate the mean runtime the {topic} will have once every {job} finishes, in seconds.",
            "Evaluate final seconds per {job} on average over all launches in the {topic}, whether already complete or still in progress.",
            "Provide the eventual average runtime in seconds across the full {topic}, covering finished and unfinished {job}s.",
            "Assess the final mean duration in seconds per launch using the whole {topic}, including launches that have not yet finished.",
        ],
        StoryBeat::Resolution => directives![
            "Determine whether the entire {topic} meets the mean runtime target of at most 120 seconds.",
            "Report whether mean runtime over all {job}s in the {topic} is 120 seconds or less.",
            "Evaluate whole-{topic} mean duration against the inclusive upper limit of 120 seconds.",
            "Check the full {topic} against its runtime objective. The final average must not exceed 120 seconds.",
            "Resolve whether average runtime for every launch taken together remains within the 120 second ceiling.",
            "Assess the entire {topic} for compliance with the runtime target, including equality at a mean of 120 seconds.",
        ],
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
    let train = model.partition == WorldPartition::CalibrationTrain;
    if matches!(model.state.projection, DbProjectionOp::CohortRollup { .. }) {
        return audience(model, beat, train, l);
    }
    match beat {
        StoryBeat::Opening => {
            let scope = domains::jobs::names(model).scope;
            let topic = if train {
                say!(l; "render batch {scope}", "渲染批次{scope}", "el lote de renderizado {scope}", "レンダリングバッチ {scope}", "партия рендеринга {scope}", "Renderstapel {scope}", "le lot de rendu {scope}", "batch render {scope}")
            } else {
                say!(l; "deployment {scope}", "部署{scope}", "el despliegue {scope}", "デプロイ {scope}", "развёртывание {scope}", "Deployment {scope}", "le déploiement {scope}", "deployment {scope}")
            };
            bodies(
                [
                    say!(l;
            "For {topic}, look at the jobs that have finished.",
            "对于{topic}，只看已经结束的任务。",
            "Para este informe sobre {topic}, toma las tareas que han terminado.",
            "{topic} のジョブのうち完了分を見てください。",
            "Объект отчёта — {topic}. Берём завершившиеся задания.",
            "Für diesen Bericht zu {topic} zählen die abgeschlossenen Jobs.",
            "Pour {topic}, regarde les tâches qui se sont terminées.",
            "Untuk {topic}, lihat tugas yang sudah selesai."),
                    say!(l;
            "I need the completed part of the runtime report for {topic}.",
            "我需要{topic}运行报告中已完成任务的那部分。",
            "Necesito la parte de duración de las tareas terminadas para {topic}.",
            "{topic} の実行時間について、完了済みのジョブだけで集計したいです。",
            "Нужна сводка по времени выполнения только завершившихся заданий. Объект — {topic}.",
            "Ich brauche die Laufzeitübersicht der schon beendeten Jobs für {topic}.",
            "Il me faut le bilan des durées pour les tâches terminées concernant {topic}.",
            "Saya perlu bagian laporan durasi untuk tugas yang telah selesai pada {topic}."),
                ],
                [
                    say!(l;
            "How many finished, and how many seconds did they take on average?",
            "完成了多少个，平均用了多少秒？",
            "¿Cuántas terminaron y cuántos segundos tardaron de media?",
            "完了件数と、平均で何秒かかったかを教えてください。",
            "Сколько их было и сколько секунд в среднем они выполнялись?",
            "Wie viele waren es und wie viele Sekunden haben sie im Mittel gebraucht?",
            "Combien sont terminées et combien de secondes ont-elles pris en moyenne ?",
            "Berapa yang selesai dan berapa detik durasi rata-ratanya?"),
                    say!(l;
            "Send me the finished job count alongside their mean runtime in seconds.",
            "把已完成的任务数和这些任务的平均用时（秒）一起给我。",
            "Dame el número de tareas terminadas junto con su duración media en segundos.",
            "完了したジョブ数と、それらの平均実行時間を秒単位で並べてください。",
            "Покажите число завершённых заданий и их среднюю длительность в секундах.",
            "Nenne mir die Zahl der fertigen Jobs zusammen mit ihrer durchschnittlichen Laufzeit in Sekunden.",
            "Donne-moi le nombre de tâches terminées ainsi que leur durée moyenne en secondes.",
            "Tampilkan jumlah tugas yang selesai serta rata-rata waktu kerjanya dalam detik."),
                    say!(l;
            "What goes in the report for completions and for average seconds per completed job?",
            "报告里的完成任务数和每个已完成任务的平均秒数分别是多少？",
            "¿Qué cifras pongo para las tareas terminadas y los segundos medios por tarea terminada?",
            "報告書の完了件数と完了したジョブ一件あたりの平均秒数はいくつですか？",
            "Что указать в графах «завершено» и «среднее число секунд на завершённое задание»?",
            "Was trage ich bei abgeschlossenen Jobs und durchschnittlichen Sekunden pro abgeschlossenem Job ein?",
            "Quels chiffres dois-je inscrire pour les tâches terminées et les secondes moyennes par tâche terminée ?",
            "Angka apa yang perlu diisi untuk tugas selesai serta rata-rata detik per tugas selesai?"),
                ],
            )
        }
        StoryBeat::Complication => bodies(
            [
                say!(l;
            "Now include every launch in that batch, even jobs still running.",
            "这次把这一批里的所有任务都算上，包括还在运行的。",
            "Incluye ahora todos los trabajos de esa tanda, incluso los que sigan en ejecución.",
            "今度はまだ実行中のジョブも含め、バッチ全体を対象にしてください。",
            "Теперь возьмём все запуски партии, даже те, что ещё работают.",
            "Nimm diesmal alle Starts dieses Durchlaufs, auch laufende Jobs.",
            "Cette fois, prends toutes les tâches du lot, même celles qui tournent encore.",
            "Sekarang sertakan seluruh tugas dalam kelompok itu, termasuk yang masih berjalan."),
                say!(l;
            "I want the figures for the whole batch this time, whether a job has finished yet or not.",
            "这次我要看整个批次，已完成和未完成的都要计入。",
            "Esta vez me interesa toda la tanda, tanto los trabajos terminados como los pendientes de terminar.",
            "今度知りたいのは、すでに終わったかどうかを問わないバッチ全体の数字です。",
            "На этот раз нужна вся партия независимо от того, завершилось задание или нет.",
            "Diesmal geht es mir um den gesamten Durchlauf, unabhängig davon, ob ein Job schon beendet ist.",
            "Je veux le chiffre pour tout le lot cette fois, qu’une tâche soit déjà terminée ou pas.",
            "Kali ini saya perlu angka untuk seluruh kelompok, baik tugas sudah selesai maupun belum."),
            ],
            [
                say!(l;
            "What will the mean runtime be in seconds once everything has finished?",
            "全部结束后，平均运行时间会是多少秒？",
            "¿Cuál será la duración media en segundos cuando todo haya terminado?",
            "すべてが終わったときの平均実行時間は何秒になりますか？",
            "Какой будет средняя длительность в секундах, когда все задания завершатся?",
            "Wie hoch ist die endgültige mittlere Laufzeit in Sekunden, wenn alles fertig ist?",
            "Quelle sera la durée moyenne en secondes une fois que tout sera fini ?",
            "Berapa detik rata-rata durasinya saat semuanya selesai?"),
                say!(l;
            "Could you give me the eventual average number of seconds per job?",
            "能给我整个批次最终每个任务平均用了多少秒吗？",
            "¿Me das el promedio final de segundos por tarea?",
            "ジョブ一件あたりの最終的な平均秒数を教えてください。",
            "Сколько секунд в среднем придётся на задание в конечном итоге?",
            "Wie viele Sekunden werden es am Ende durchschnittlich pro Job sein?",
            "Tu peux me donner la moyenne finale en secondes par tâche ?",
            "Bisa berikan rata-rata akhir dalam detik per tugas?"),
                say!(l;
            "I need the final mean duration, expressed in seconds.",
            "我需要最终的平均耗时，用秒表示。",
            "Necesito el tiempo medio definitivo expresado en segundos.",
            "最終的な平均所要時間を秒単位で知りたいです。",
            "Нужно итоговое среднее время выполнения в секундах.",
            "Mich interessiert die endgültige durchschnittliche Dauer in Sekunden.",
            "J’ai besoin de la durée moyenne finale, exprimée en secondes.",
            "Saya perlu rata-rata durasi akhir dalam detik."),
            ],
        ),
        StoryBeat::Resolution => bodies(
            [
                say!(l;
            "Our target applies to the mean runtime of the entire batch.",
            "目标考核的是整个批次的平均运行时间。",
            "El objetivo se aplica a la duración media de toda la tanda.",
            "目標の対象はバッチ全体の平均実行時間です。",
            "Целевой показатель относится к средней длительности всей партии.",
            "Unser Ziel gilt für die mittlere Laufzeit des gesamten Durchlaufs.",
            "L’objectif porte sur la durée moyenne de l’ensemble du lot.",
            "Target kita berlaku untuk rata-rata durasi seluruh kelompok."),
                say!(l;
            "Take all the jobs together for the runtime target.",
            "核对用时目标时，所有任务都要一起算。",
            "Para comprobar el objetivo de duración, cuenta todas las tareas juntas.",
            "実行時間の目標は全ジョブをまとめて判定してください。",
            "Для оценки целевого времени возьмите все задания вместе.",
            "Für das Laufzeitziel betrachten wir sämtliche Jobs zusammen.",
            "Pour évaluer l’objectif de durée, prends toutes les tâches ensemble.",
            "Untuk target durasi, perhitungkan semua tugas bersama-sama."),
            ],
            [
                say!(l;
            "Is the average at or below 120 seconds?",
            "平均用时不超过120秒吗？",
            "¿Es la media de 120 segundos o menos?",
            "平均は120秒以下ですか？",
            "Среднее укладывается в 120 секунд включительно?",
            "Liegt der Mittelwert bei höchstens 120 Sekunden?",
            "La moyenne est-elle inférieure ou égale à 120 secondes ?",
            "Apakah rata-ratanya paling lama 120 detik?"),
                say!(l;
            "Do we meet the ceiling of 120 seconds per job on average?",
            "从平均值看，每个任务是否达到最多120秒的要求？",
            "¿Cumplimos el máximo de 120 segundos por tarea en promedio?",
            "一件あたり平均120秒以内という上限を満たしますか？",
            "Соблюдается ли предел в 120 секунд в среднем на задание?",
            "Halten wir die Obergrenze von 120 Sekunden im Durchschnitt pro Job ein?",
            "Respecte-t-on le plafond de 120 secondes en moyenne par tâche ?",
            "Apakah kita memenuhi batas rata-rata 120 detik per tugas?"),
                say!(l;
            "Please check whether the final mean stays within our limit of 120 seconds, including exactly that value.",
            "请确认最终平均耗时是否在120秒以内，正好等于上限也算达标。",
            "Comprueba si la media final queda dentro del límite de 120 segundos, incluido el propio límite.",
            "最終的な平均が120秒以内か確認してください。ちょうど上限でも達成です。",
            "Проверьте, не превышает ли итоговое среднее предел в 120 секунд, включая равенство.",
            "Prüf, ob der endgültige Durchschnitt die Grenze von 120 Sekunden einhält. Der Grenzwert selbst zählt mit.",
            "Vérifie si la moyenne finale reste dans la limite de 120 secondes, borne comprise.",
            "Tolong cek apakah rata-rata akhir berada dalam batas 120 detik, termasuk jika persis di batas itu."),
            ],
        ),
    }
}

fn audience(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    train: bool,
    l: ScenarioLanguage,
) -> Vec<String> {
    let scope = domains::audience::names(model).scope;
    match beat {
        StoryBeat::Opening => {
            let topic = if train {
                say!(l; "screening {scope}", "放映活动{scope}", "la proyección {scope}", "上映会 {scope}", "кинопоказ {scope}", "Vorführung {scope}", "la projection {scope}", "pemutaran {scope}")
            } else {
                say!(l; "trial {scope}", "试验{scope}", "el ensayo {scope}", "試験 {scope}", "испытание {scope}", "Versuch {scope}", "l’essai {scope}", "uji coba {scope}")
            };
            bodies(
                [
                    say!(l;
            "I’m reviewing the daily attendance for {topic} on October 30 and 31.",
            "我在核对{topic}的10月30日和31日逐日参与情况。",
            "Estoy revisando la asistencia diaria a {topic} del 30 y 31 de octubre.",
            "{topic} の10月30日と31日の参加状況を日別に確認しています。",
            "Проверяю ежедневную посещаемость за 30 и 31 октября. Мероприятие — {topic}.",
            "Ich prüfe die Teilnahme pro Tag am 30. und 31. Oktober. Es geht um {topic}.",
            "Je vérifie la fréquentation quotidienne des 30 et 31 octobre pour {topic}.",
            "Saya memeriksa kehadiran harian pada 30 dan 31 Oktober untuk {topic}."),
                    say!(l;
            "For {topic} I need separate figures for October 30 and October 31.",
            "关于{topic}，我需要10月30日和31日各自的人数。",
            "Para {topic} necesito cifras separadas del 30 y del 31 de octubre.",
            "{topic} について10月30日と31日の数字を別々に知りたいです。",
            "Нужны отдельные цифры за 30 и 31 октября. Речь о мероприятии {topic}.",
            "Für {topic} brauche ich getrennte Zahlen für den 30. und 31. Oktober.",
            "Pour {topic}, il me faut deux chiffres séparés pour les 30 et 31 octobre.",
            "Untuk {topic}, saya perlu angka terpisah bagi tanggal 30 dan 31 Oktober."),
                ],
                [
                    say!(l;
            "How many distinct participants did we have each day?",
            "去重后，每天各有多少人参加？",
            "¿Cuántas personas distintas participaron cada día?",
            "重複を除くと、各日何人が参加しましたか？",
            "Сколько разных участников было в каждый из дней?",
            "Wie viele verschiedene Personen nahmen an jedem Tag teil?",
            "Combien de personnes différentes ont participé chaque jour ?",
            "Berapa peserta berbeda pada masing-masing hari?"),
                    say!(l;
            "List the daily totals, counting a person just once within each day.",
            "请按天列出人数，同一个人一天只算一次。",
            "Dame los totales diarios contando a cada persona una sola vez por día.",
            "同じ人を一日一回だけ数えて、日別の人数を教えてください。",
            "Покажите итоги по дням, считая каждого человека один раз в пределах дня.",
            "Nenne die Tageszahlen, wobei jede Person pro Tag nur einmal zählt.",
            "Donne-moi les totaux journaliers en comptant une personne une seule fois par jour.",
            "Tampilkan total harian dengan tiap orang dihitung sekali saja dalam satu hari."),
                    say!(l;
            "What should I put down as unique attendance on each of those days?",
            "两天的实际参与人数分别该填多少？",
            "¿Qué cifras anoto de asistencia única para cada fecha?",
            "それぞれの日の実人数はいくつと記入すればいいですか？",
            "Какие числа указать для уникальных посетителей отдельно по каждому дню?",
            "Welche Zahlen trage ich als Teilnehmendenzahl ohne Mehrfachzählung für jeden Tag ein?",
            "Quel effectif sans doublons dois-je inscrire pour chacune de ces dates ?",
            "Berapa angka peserta unik yang perlu saya isi untuk tiap tanggal?"),
                ],
            )
        }
        StoryBeat::Complication => bodies(
            [
                say!(l;
            "Now take those two days as one interval.",
            "现在把那两天合在一起看。",
            "Ahora toma esos dos días como un solo período.",
            "今度はその二日間をまとめて見てください。",
            "Теперь возьмём эти два дня вместе.",
            "Betrachte die beiden Tage jetzt als einen Zeitraum.",
            "Prends maintenant ces deux jours ensemble.",
            "Sekarang lihat kedua hari itu sebagai satu periode."),
                say!(l;
            "For the combined attendance figure, a returning participant counts only once.",
            "算两天的合计人数时，两天都来的人只算一次。",
            "Para la asistencia conjunta, quien haya vuelto el segundo día cuenta una sola vez.",
            "両日を通した人数では、二日とも来た人は一度だけ数えます。",
            "В общей посещаемости за два дня человек, который пришёл повторно, считается один раз.",
            "Für die Gesamtteilnahme zählt eine Person, die an beiden Tagen kam, nur einmal.",
            "Pour la fréquentation cumulée, une personne revenue le lendemain ne compte qu’une fois.",
            "Untuk kehadiran gabungan, orang yang hadir lagi pada hari kedua dihitung sekali saja."),
            ],
            [
                say!(l;
            "How many different people took part overall?",
            "合起来一共有多少位不同的参与者？",
            "¿Cuántas personas distintas participaron en total?",
            "全体で異なる人が何人参加しましたか？",
            "Сколько разных людей участвовало всего?",
            "Wie viele verschiedene Personen nahmen insgesamt teil?",
            "Combien de personnes différentes ont participé en tout ?",
            "Berapa orang berbeda yang ikut secara keseluruhan?"),
                say!(l;
            "Can you give me the total reach without counting anyone twice?",
            "能给我去重后的总参与人数吗？",
            "¿Me das el alcance total sin contar a nadie dos veces?",
            "同じ人を重複させない合計人数を教えてください。",
            "Покажите общий охват без двойного учёта людей.",
            "Wie groß ist die Gesamtreichweite, ohne jemanden doppelt zu zählen?",
            "Tu peux me donner le nombre total de personnes touchées sans doublons ?",
            "Bisa berikan total jangkauan tanpa menghitung orang yang sama dua kali?"),
                say!(l;
            "I need a single headcount of everyone who attended either day.",
            "我需要一个合计人数，只要这两天里参加过就算，同一人不重复。",
            "Necesito un solo recuento de personas que asistieron al menos uno de los días.",
            "どちらかの日に参加した人を一人一回として、合計人数を知りたいです。",
            "Нужно одно число: сколько людей побывало хотя бы в один из дней, без повторов.",
            "Ich brauche eine Gesamtzahl der Personen, die an mindestens einem der beiden Tage dabei waren.",
            "Il me faut le nombre de personnes venues au moins une des deux journées, chacune comptée une seule fois.",
            "Saya perlu satu angka untuk semua orang yang hadir pada salah satu atau kedua hari itu, tanpa hitungan ganda."),
            ],
        ),
        StoryBeat::Resolution => {
            let claim = model.purpose
                == OperationalWorldPurpose::Control(ScenarioControl::AudienceClaimSupport);
            let scopes = [
                say!(l;
            "This is about distinct participants across both days together.",
            "这里指两天合起来、去重后的参与人数。",
            "Se trata de personas distintas entre los dos días en conjunto.",
            "両日を通した参加者の実人数についてです。",
            "Речь о разных участниках за оба дня вместе.",
            "Es geht um die verschiedenen Teilnehmenden an beiden Tagen zusammengenommen.",
            "Il s’agit des participants distincts sur l’ensemble des deux jours.",
            "Yang dimaksud peserta berbeda selama kedua hari itu secara keseluruhan."),
                say!(l;
            "Count a person who attended on both days just once in the combined reach.",
            "计算两天的总人数时，两天都参加的只算一人。",
            "Para el alcance conjunto, quien participó ambos días cuenta una sola vez.",
            "両日の合計では、二日とも参加した人は一度だけ数えてください。",
            "При подсчёте общего охвата человека, пришедшего в оба дня, считайте один раз.",
            "Bei der Gesamtreichweite zählt eine Person an beiden Tagen nur einmal.",
            "Pour le total, une personne présente aux deux journées ne compte qu’une fois.",
            "Dalam total jangkauan, orang yang hadir pada kedua hari dihitung sekali saja."),
            ];
            if claim {
                bodies(
                    scopes,
                    [
                        say!(l;
            "Do the retained records establish that at least 100 people took part?",
            "现存记录能证明参与人数至少是100吗？",
            "¿Demuestran los registros conservados que participaron al menos 100 personas?",
            "残っている記録から参加者が少なくとも100人いたと確認できますか？",
            "Подтверждают ли сохранившиеся записи участие не менее 100 человек?",
            "Belegen die aufbewahrten Daten eine Teilnahme von mindestens 100 Personen?",
            "Les relevés conservés établissent-ils la participation d’au moins 100 personnes ?",
            "Apakah catatan yang disimpan membuktikan sedikitnya 100 orang ikut?"),
                        say!(l;
            "Can we substantiate a reach of 100 or more from the records we kept?",
            "仅凭保留下来的记录，能证实覆盖了100人或更多吗？",
            "¿Podemos justificar un alcance de 100 o más con los registros que conservamos?",
            "保管した記録を根拠に、100人以上に届いたと裏付けられますか？",
            "Можно ли обосновать охват в 100 человек или больше по сохранённым данным?",
            "Lässt sich eine Reichweite von 100 oder mehr mit den erhaltenen Aufzeichnungen belegen?",
            "Peut-on justifier un effectif de 100 ou plus à partir des relevés gardés ?",
            "Bisakah jangkauan 100 orang atau lebih dibuktikan dari catatan yang tersimpan?"),
                        say!(l;
            "Is a figure of at least 100 supported by the surviving attendance records?",
            "保留下来的参与记录足以支持“至少100人”这个说法吗？",
            "¿Respaldan los datos de asistencia que quedan la afirmación de que fueron al menos 100?",
            "残存する参加記録は、少なくとも100人という主張を裏付けますか？",
            "Подкрепляют ли уцелевшие данные о посещаемости утверждение «не менее 100»?",
            "Stützen die verbliebenen Teilnahmedaten die Aussage, dass es mindestens 100 waren?",
            "Les données de présence restantes permettent-elles d’affirmer qu’il y en avait au moins 100 ?",
            "Apakah data kehadiran yang tersisa mendukung pernyataan bahwa jumlahnya sedikitnya 100?"),
                    ],
                )
            } else {
                bodies(
                    scopes,
                    [
                        say!(l;
            "Did at least 100 people take part?",
            "实际参加的人数达到100了吗？",
            "¿Participaron al menos 100 personas?",
            "参加者は100人以上いましたか？",
            "Участвовало ли не менее 100 человек?",
            "Haben mindestens 100 Personen teilgenommen?",
            "Au moins 100 personnes ont-elles participé ?",
            "Apakah sedikitnya 100 orang ikut?"),
                        say!(l;
            "Was the total reach 100 or more?",
            "实际覆盖人数是100人或更多吗？",
            "¿Fue el alcance total de 100 personas o más?",
            "実際の参加人数は100人以上でしたか？",
            "Составил ли общий охват 100 человек или больше?",
            "Lag die tatsächliche Gesamtreichweite bei 100 Personen oder mehr?",
            "A-t-on effectivement touché 100 personnes ou plus ?",
            "Apakah total jangkauan mencapai 100 orang atau lebih?"),
                        say!(l;
            "I want to know whether attendance reached the mark of 100 people.",
            "我想知道实际参与人数是否达到100人。",
            "Quisiera saber si la asistencia alcanzó la cifra de 100 personas.",
            "実際の参加が100人のラインに届いたか知りたいです。",
            "Хочу понять, достигла ли посещаемость отметки в 100 человек.",
            "Ich möchte wissen, ob die Teilnahme die Marke von 100 Personen erreicht hat.",
            "Je voudrais savoir si la participation a atteint le seuil de 100 personnes.",
            "Saya ingin tahu apakah kehadiran mencapai angka 100 orang."),
                    ],
                )
            }
        }
    }
}
