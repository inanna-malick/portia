use super::*;
use crate::procedural_sql::{OperationalSqlWorld, OperationalWorldPurpose, ScenarioControl};

pub(super) fn jobs(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    match beat {
        StoryBeat::Opening => {
            let scope = domains::jobs::names(model).scope;
            anchors.push(SqlLiteralToken::text(&scope));
            match model.partition {
                WorldPartition::CalibrationTrain => {
                    say!(l; "How many renders in batch {scope} finished, and what was their mean runtime in seconds?",
                    "渲染批次 {scope} 里已经完成了多少个渲染任务？这些任务平均耗时多少秒？",
                    "En el lote {scope}, ¿cuántos renderizados han terminado y cuánto tardaron de media, en segundos?",
                    "バッチ {scope} のレンダリングで、完了したものは何件ですか？ 完了分の平均処理時間を秒で教えてください。",
                    "Сколько задач рендеринга в партии {scope} завершилось и сколько секунд в среднем они заняли?",
                    "Wie viele Renderaufträge im Stapel {scope} sind fertig, und wie viele Sekunden haben diese im Mittel gebraucht?",
                    "Combien de rendus du lot {scope} sont terminés et combien de secondes ont-ils pris en moyenne ?",
                    "Dalam batch {scope}, berapa proses render yang sudah selesai dan berapa detik rata-rata durasinya?")
                }
                WorldPartition::HeldOutEval => {
                    say!(l; "How many jobs in deployment {scope} have finished, and what was their mean runtime in seconds?",
                    "在部署 {scope} 中，已经完成了多少项作业？这些作业平均运行了多少秒？",
                    "En el despliegue {scope}, ¿cuántas tareas han terminado y cuánto tardaron de media, en segundos?",
                    "デプロイ {scope} で完了したジョブ数と、完了分の平均実行時間を秒単位で教えてください。",
                    "Сколько заданий в развёртывании {scope} уже завершились и сколько секунд в среднем они выполнялись?",
                    "Wie viele Jobs im Deployment {scope} sind fertig, und wie viele Sekunden haben diese im Mittel gebraucht?",
                    "Combien de tâches du déploiement {scope} sont terminées et combien de secondes ont-elles duré en moyenne ?",
                    "Dalam deployment {scope}, berapa tugas yang sudah selesai dan berapa detik rata-rata waktu kerjanya?")
                }
            }
        }
        StoryBeat::Complication => {
            say!(l; "Counting everything in that batch, even anything still running, what is its eventual mean runtime in seconds?",
            "把这一批里可能还在跑的任务也算上，全部结束后的平均耗时是多少秒？",
            "Si incluimos toda la tanda, incluso lo que siga en ejecución, ¿cuál es el promedio final de duración en segundos?",
            "まだ実行中のものも含めて、全件が終了した時点での平均実行時間は何秒ですか？",
            "А каким будет итоговое среднее время в секундах по всей партии, включая ещё выполняющиеся задания?",
            "Wie viele Sekunden beträgt die endgültige mittlere Laufzeit für den gesamten Durchlauf, einschließlich etwaiger noch laufender Aufträge?",
            "Et pour l’ensemble du lot, y compris les tâches encore en cours, quelle sera la durée moyenne finale, en secondes ?",
            "Kalau semuanya dihitung, termasuk yang masih berjalan, berapa detik rata-rata waktu kerja setelah seluruh proses selesai?")
        }
        StoryBeat::Resolution => {
            anchors.push(SqlLiteralToken::int(120));
            say!(l; "Does the mean runtime for the whole batch stay at or below our target of 120 seconds?",
                "整个批次的平均耗时是否不超过120秒，达到我们的目标？",
                "¿Cumple toda la tanda el objetivo de una duración media de como máximo 120 segundos?",
                "バッチ全体の平均実行時間は目標の120秒以内に収まりますか？",
                "Укладывается ли вся партия в наш целевой показатель: в среднем не более 120 секунд?",
                "Hält der gesamte Durchlauf unser Ziel von höchstens 120 Sekunden mittlerer Laufzeit ein?",
                "La durée moyenne de tout le lot respecte-t-elle notre objectif de 120 secondes maximum ?",
                "Apakah rata-rata waktu kerja seluruh kelompok memenuhi target paling lama 120 detik?")
        }
    }
}

pub(super) fn audience(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
    anchors: &mut Vec<SqlLiteralToken>,
) -> String {
    let screening = model.partition == WorldPartition::CalibrationTrain;
    match beat {
        StoryBeat::Opening => {
            let scope = domains::audience::names(model).scope;
            anchors.extend([
                SqlLiteralToken::text(&scope),
                SqlLiteralToken::int(30),
                SqlLiteralToken::int(31),
            ]);
            if screening {
                say!(l; "How many distinct viewers did screening {scope} reach each day, October 30 and 31?",
                    "放映活动 {scope} 在10月30日和31日每天分别有多少位不重复的观众？",
                    "En la proyección {scope}, ¿cuántos espectadores distintos hubo cada día, el 30 y el 31 de octubre?",
                    "上映会 {scope} の10月30日と31日、それぞれの日の実人数で観客は何人でしたか？",
                    "Сколько отдельных зрителей было на показе {scope} в каждый из двух дней, 30 и 31 октября?",
                    "Wie viele verschiedene Zuschauer hatte die Vorführung {scope} am 30. und am 31. Oktober, jeweils pro Tag?",
                    "Combien de spectateurs différents la projection {scope} a-t-elle touchés chaque jour, les 30 et 31 octobre ?",
                    "Untuk pemutaran {scope}, berapa penonton unik pada masing-masing tanggal 30 dan 31 Oktober?")
            } else {
                say!(l; "How many distinct testers took part in trial {scope} each day, October 30 and 31?",
                    "试验 {scope} 在10月30日和31日每天分别有多少位不重复的测试者参加？",
                    "En el ensayo {scope}, ¿cuántas personas distintas participaron cada día, el 30 y el 31 de octubre?",
                    "試験 {scope} に参加したテスターの実人数を、10月30日と31日のそれぞれについて教えてください。",
                    "Сколько разных тестировщиков участвовало в испытании {scope} отдельно за 30 и за 31 октября?",
                    "Wie viele verschiedene Tester haben am 30. und am 31. Oktober jeweils am Versuch {scope} teilgenommen?",
                    "Combien de testeurs différents ont participé à l’essai {scope} chaque jour, les 30 et 31 octobre ?",
                    "Untuk uji coba {scope}, berapa penguji unik yang berpartisipasi pada masing-masing tanggal 30 dan 31 Oktober?")
            }
        }
        StoryBeat::Complication => {
            say!(l; "Across both days together, how many different people did we reach?",
            "那两天合在一起，我们一共触达了多少位不同的人？", "Y entre los dos días juntos, ¿a cuántas personas distintas llegamos?",
            "両日を合わせると、重複を除いて何人に届いたことになりますか？", "А сколько разных людей мы охватили за оба дня вместе?",
            "Und wie viele verschiedene Personen haben wir an beiden Tagen zusammengenommen erreicht?", "Et sur les deux jours réunis, combien de personnes différentes a-t-on touchées ?",
            "Kalau kedua hari digabung, berapa orang berbeda yang berhasil kita jangkau?")
        }
        StoryBeat::Resolution => {
            anchors.push(SqlLiteralToken::int(100));
            if model.purpose == OperationalWorldPurpose::Control(ScenarioControl::AudienceClaimSupport) {
                say!(l; "Do the retained records establish that at least 100 different people participated across the two days?",
                    "现存记录能否证实，这两天共有至少100位不同的参与者？", "¿Los registros conservados demuestran que participaron al menos 100 personas distintas entre ambos días?",
                    "残っている記録から、両日を合わせて少なくとも100人の異なる参加者がいたと確認できますか？",
                    "Подтверждают ли сохранившиеся записи, что за два дня участвовало не менее 100 разных человек?",
                    "Belegen die vorhandenen Aufzeichnungen, dass an den beiden Tagen insgesamt mindestens 100 verschiedene Personen teilnahmen?",
                    "Les relevés conservés établissent-ils qu’au moins 100 personnes différentes ont participé sur les deux jours ?",
                    "Apakah catatan yang tersimpan membuktikan bahwa sedikitnya 100 orang berbeda ikut serta selama dua hari itu?")
            } else {
                say!(l; "Did at least 100 different people participate across the two days?",
                    "这两天共有至少100位不同的人参加吗？", "¿Participaron al menos 100 personas distintas entre los dos días?",
                    "両日を合わせて少なくとも100人が参加しましたか？ 同じ人は一度だけ数えてください。",
                    "Участвовало ли за два дня не менее 100 разных человек?",
                    "Haben an den beiden Tagen insgesamt mindestens 100 verschiedene Personen teilgenommen?",
                    "Au moins 100 personnes différentes ont-elles participé sur les deux jours ?",
                    "Apakah sedikitnya 100 orang berbeda ikut serta selama dua hari itu?")
            }
        }
    }
}

pub(super) fn english_request(model: &OperationalSqlWorld, beat: StoryBeat, ipc: bool) -> Option<String> {
    if (model.seed >> 8).is_multiple_of(2) { return None }
    match model.state.projection {
        DbProjectionOp::Cohort { .. } => {
            let b = domains::jobs::names(model);
            let (noun, batch, scope) = (b.noun, b.batch, b.scope);
            Some(match beat {
                StoryBeat::Opening if ipc => format!("For {batch} {scope}, report the completed {noun} count and their mean runtime in seconds."),
                StoryBeat::Complication if ipc => format!("Determine eventual mean runtime in seconds over every launch in the {batch}, including unfinished launches."),
                StoryBeat::Resolution if ipc => format!("Assess whether the entire {batch} meets the mean runtime target of 120 seconds."),
                StoryBeat::Opening => format!("Looking at {batch} {scope}, how many {noun}s are finished? I'd like the mean runtime in seconds for those finished ones."),
                StoryBeat::Complication => format!("And if we include every launch in the {batch}, even the ones still in progress, what does the eventual average runtime come to in seconds?"),
                StoryBeat::Resolution => format!("Our target is a mean of 120 seconds. Does the entire {batch} come in at or below that?"),
            })
        }
        DbProjectionOp::CohortRollup { .. } => {
            let b = domains::audience::names(model);
            let (noun, campaign, scope) = (b.noun, b.campaign, b.scope);
            Some(match beat {
                StoryBeat::Opening if ipc => format!("For {campaign} {scope}, report distinct {noun} separately for October 30 and 31."),
                StoryBeat::Complication if ipc => format!("Determine the combined reach in distinct {noun} over both days."),
                StoryBeat::Resolution if model.purpose == OperationalWorldPurpose::Control(ScenarioControl::AudienceClaimSupport) => if ipc {
                    format!("Determine whether the retained records substantiate a two-day reach of at least 100 distinct {noun} for that {campaign}.")
                } else {
                    format!("Do the records we kept establish that at least 100 different {noun} took part in that {campaign} across both days?")
                },
                StoryBeat::Resolution if ipc => format!("Assess whether the two-day {campaign} reached at least 100 distinct {noun}."),
                StoryBeat::Opening => format!("Could I get the daily reach for {campaign} {scope}? Count distinct {noun} separately for October 30 and 31."),
                StoryBeat::Complication => format!("Now take both days together. How many distinct {noun} did we reach, counting someone who came back just once?"),
                StoryBeat::Resolution => format!("Over those two days, did at least 100 different {noun} take part in that {campaign}?"),
            })
        }
        _ => None,
    }
}
