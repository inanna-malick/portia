use super::*;

pub(crate) fn audience_reporting_floor(lo: crate::procedural_sql::BoundValue, hi: crate::procedural_sql::BoundValue, l: ScenarioLanguage) -> String {
    say!(l; "The total is between {lo} and {hi} different people, so we cannot tell whether 100 people took part. What reporting floor should we use?", "两天的独立人数在{lo}到{hi}之间，无法确定是否达到100人。该用什么门槛来报告？", "El total está entre {lo} y {hi} personas distintas. No podemos confirmar que llegara a 100. ¿Qué mínimo usamos para el informe?", "実人数は{lo}人から{hi}人で、100人に達したかは分かりません。報告の下限を何人にしますか？", "Всего от {lo} до {hi} разных участников. Достигли ли мы 100, неизвестно. Какой минимум указать в отчёте?", "Es waren zwischen {lo} und {hi} verschiedene Personen. Ob wir 100 erreicht haben, ist offen. Welche Untergrenze sollen wir für den Bericht verwenden?", "Le total se situe entre {lo} et {hi} personnes différentes. Impossible de confirmer le seuil de 100. Quel minimum faut-il retenir pour le rapport ?", "Jumlahnya antara {lo} dan {hi} orang berbeda. Belum pasti apakah mencapai 100. Berapa ambang minimum untuk laporan?")
}

pub(super) fn render(
    model: &OperationalSqlWorld,
    turn: &CausalTurn,
    l: ScenarioLanguage,
) -> Result<Clarification> {
    let (question, paraphrase, retry) = match model.state.projection {
        DbProjectionOp::Dispatch { .. } => {
            let tracer = Tracer::from_world(model);
            let cutoff = tracer.partial_cutoff();
            let clock = tracer.partial_cutoff_clock();
            (
            say!(l; "The carrier's certified feed ends at minute {cutoff} ({clock}). Should I report only that slice or wait for the rest of shift 7?",
                "承运商确认的数据只到第{cutoff}分钟（{clock}）。只报这段时间，还是等第7班剩余的数据？",
                "El registro certificado del transportista llega hasta el minuto {cutoff} ({clock}). ¿Informo solo de ese tramo o espero al resto del turno 7?",
                "運送会社の確定記録は開始から{cutoff}分（{clock}）までです。その範囲だけを報告しますか、それとも第7シフトの残りを待ちますか？",
                "Перевозчик подтвердил данные по минуту {cutoff} ({clock}). Отчитаться за этот отрезок или подождать сведения за остаток смены 7?",
                "Die bestätigten Daten reichen bis Minute {cutoff} ({clock}). Soll ich nur diesen Zeitraum melden oder auf den Rest der Schicht 7 warten?",
                "Le flux certifié s’arrête à la minute {cutoff} ({clock}). Dois-je rendre compte de cette période ou attendre la fin du service 7 ?",
                "Data pengangkut baru tersertifikasi hingga menit {cutoff} ({clock}). Laporkan rentang itu saja atau tunggu sisa sif 7?"),
            say!(l; "Should I limit the report to the certified part of the shift?", "只报班次里已确认的时间段吗？", "¿Limito el informe a la parte certificada del turno?", "シフトの確定分だけを報告しますか？", "Ограничить отчёт подтверждённой частью смены?", "Soll ich nur den bestätigten Teil der Schicht melden?", "Dois-je limiter le rapport à la partie certifiée du service ?", "Apakah laporan dibatasi pada bagian sif yang sudah tersertifikasi?"),
            say!(l; "I need to know which part of the shift your question is about.", "你问的是这个班次的哪段时间？", "¿A qué tramo del turno se refiere tu pregunta?", "シフトのどの時間帯についての質問ですか？", "Какой отрезок смены вы имеете в виду?", "Auf welchen Teil der Schicht bezieht sich deine Frage?", "Sur quelle partie du service porte ta question ?", "Bagian sif mana yang ingin Anda pastikan?"),
            )
        }
        DbProjectionOp::Receiving { .. } => {
            let t = Tracer::from_world(model);
            let (a, b, m) = (t.receipt_a(), t.receipt_b(), t.movement());
            (
                say!(l; "I found receipts {a} and {b}. Movement {m} has no receipt link. Can the scanner acknowledgment tell us which receipt it came from?",
                    "我查到收货单 {a} 和 {b}，但流水 {m} 没有关联收货单。扫码回执能确定它来自哪一张吗？",
                    "Encontré los comprobantes {a} y {b}. El movimiento {m} no tiene comprobante asociado. ¿Permite la confirmación del escáner identificar cuál lo originó?",
                    "受領票 {a} と {b} があり、移動 {m} には受領票の紐付けがありません。スキャナーの確認記録で、どちらから生じたか分かりますか？",
                    "Я вижу квитанции {a} и {b}. Для движения {m} привязки к квитанции нет. По подтверждению сканера можно определить, к какой оно относится?",
                    "Ich sehe die Belege {a} und {b}. Bei Bewegung {m} fehlt die Belegzuordnung. Zeigt die Scannerquittung, welcher Beleg dazu gehört?",
                    "J’ai retrouvé les bons {a} et {b}. Le mouvement {m} n’est rattaché à aucun bon. L’accusé du scanner permet-il de savoir lequel l’a produit ?",
                    "Saya menemukan bukti penerimaan {a} dan {b}. Pergerakan {m} tidak terhubung ke bukti mana pun. Bisakah konfirmasi pemindai menunjukkan bukti asalnya?"),
                say!(l; "Which of receipts {a} and {b} produced movement {m}?", "流水 {m} 对应收货单 {a} 还是 {b}？", "¿Cuál de los comprobantes {a} y {b} originó el movimiento {m}?", "移動 {m} の元の受領票は {a} と {b} のどちらですか？", "Движение {m} относится к квитанции {a} или {b}?", "Gehört Bewegung {m} zu Beleg {a} oder {b}?", "Le mouvement {m} vient-il du bon {a} ou du bon {b} ?", "Apakah pergerakan {m} berasal dari bukti {a} atau {b}?"),
                say!(l; "Both pallets arrived with 12 units. Which movement are you trying to link to which receipts?", "两托货都到了，每托12件。你要核对哪笔流水和哪几张收货单？", "Llegaron ambos palés, con 12 unidades cada uno. ¿Qué movimiento y qué comprobantes quieres vincular?", "どちらのパレットも12個ずつ届いています。どの移動と受領票の対応を確認したいですか？", "Обе палеты получены, по 12 единиц. Какое движение и какие квитанции вы хотите сопоставить?", "Beide Paletten kamen mit je 12 Stück an. Welche Bewegung willst du welchen Belegen zuordnen?", "Les deux palettes de 12 unités sont arrivées. Quel mouvement cherches-tu à rattacher à quels bons ?", "Kedua palet tiba dengan masing-masing 12 unit. Pergerakan dan bukti penerimaan mana yang ingin Anda cocokkan?"),
            )
        }
        DbProjectionOp::Billing { .. } => (
            say!(l; "The retained assignment begins on 2026-11-04, after Saturday's service. Should I report that tier and its start date and leave Saturday's tier unresolved?", "保留的费率档位从2026-11-04才生效，在周六服务之后。要我只报告这个档位和起始日期，暂不确定周六的档位吗？", "La asignación conservada empieza el 2026-11-04, después del servicio del sábado. ¿Informo de esa tarifa y su fecha de inicio dejando pendiente la del sábado?", "残っている契約区分は土曜日の利用より後の2026-11-04からです。その区分と開始日を報告し、土曜日の区分は未確定としてよいですか？", "Сохранившееся назначение тарифа действует с 2026-11-04, позже субботней услуги. Указать этот тариф и дату начала, оставив субботний тариф неизвестным?", "Die erhaltene Tarifzuordnung beginnt am 2026-11-04, nach der Samstagsleistung. Soll ich diesen Tarif mit Startdatum melden und den Samstag offenlassen?", "Le tarif conservé commence le 2026-11-04, après la prestation du samedi. Dois-je donner ce tarif et sa date de début, sans conclure pour samedi ?", "Penetapan tarif yang tersimpan mulai 2026-11-04, setelah layanan Sabtu. Laporkan tarif itu dan tanggal mulainya, tanpa menyimpulkan tarif Sabtu?"),
            say!(l; "Should I report the current tier while leaving Saturday's tier unresolved?", "周六的档位查不到，先报当前档位可以吗？", "¿Informo de la tarifa actual y dejo sin resolver la del sábado?", "土曜日の区分は未確定として、現行区分を報告しますか？", "Указать текущий тариф, оставив субботний неизвестным?", "Soll ich den aktuellen Tarif nennen und den Samstag offenlassen?", "Dois-je indiquer le tarif actuel en laissant celui de samedi en suspens ?", "Apakah saya laporkan tarif saat ini dan biarkan tarif Sabtu belum diketahui?"),
            say!(l; "Which service date and tariff assignment are you trying to reconstruct?", "你想核对哪个服务日和费率档位？", "¿Qué fecha de servicio y qué asignación de tarifa intentas reconstruir?", "どの利用日と料金区分を確認したいですか？", "На какую дату услуги вы пытаетесь восстановить тариф?", "Für welchen Leistungstag willst du die Tarifzuordnung klären?", "Pour quelle date de prestation cherches-tu à retrouver le tarif ?", "Untuk tanggal layanan mana Anda ingin menentukan penetapan tarifnya?"),
        ),
        DbProjectionOp::Cohort { .. } => {
            let citations = &turn
                .ask_grounding
                .as_ref()
                .context("runtime clarification lacks grounding")?
                .required_citations;
            let Some(crate::procedural_sql::SharpBoundSpec::LowerBoundedRay { lo: floor, .. }) =
                &turn.bound
            else {
                anyhow::bail!("unfinished cohort requires its recorded elapsed-time floor");
            };
            let question = if let [portia_sql::SqlScalar::Int(running), recorded] =
                citations.as_slice()
            {
                ensure!(
                    floor.matches(recorded),
                    "recorded citation and elapsed-time floor disagree"
                );
                say!(l; "{running} tasks are still running. At this snapshot the mean is at least {floor} seconds. Shall I report that floor while the final mean is unknown?",
                    "还有{running}项任务在运行。按当前快照，平均用时至少{floor}秒。最终平均用时还不确定，要我先报这个下限吗？",
                    "Siguen en curso {running} tareas. En este corte la media es de al menos {floor} segundos. ¿Informo del límite inferior mientras no se conozca la media final?",
                    "{running}件がまだ実行中で、この観測時点の平均は少なくとも{floor}秒です。最終平均が決まるまでは、この下限を報告しますか？",
                    "Ещё выполняются задания: {running}. На момент наблюдения среднее не меньше {floor} секунд. Пока итог неизвестен, указать эту нижнюю границу?",
                    "Es laufen noch {running} Aufträge. Zum Beobachtungszeitpunkt beträgt der Mittelwert mindestens {floor} Sekunden. Soll ich diese Untergrenze melden, solange das endgültige Mittel offen ist?",
                    "{running} tâches sont encore en cours. À cet instant, la moyenne est d’au moins {floor} secondes. Dois-je donner cette borne en attendant de connaître la moyenne finale ?",
                    "Masih ada {running} tugas berjalan. Saat pengamatan ini, rata-ratanya sedikitnya {floor} detik. Laporkan batas bawah itu sementara rata-rata akhir belum diketahui?")
            } else if citations.is_empty() {
                say!(l; "Some tasks are still running. Should I report the current lower bound of {floor} seconds for the mean?", "还有任务在运行，要我先报告当前平均耗时的下限{floor}秒吗？", "Aún hay tareas en curso. ¿Informo del límite inferior actual de {floor} segundos para la media?", "実行中のジョブがあるので、現時点の平均の下限{floor}秒を報告しますか？", "Часть заданий ещё выполняется. Указать текущую нижнюю границу среднего времени — {floor} секунд?", "Einige Aufträge laufen noch. Soll ich die aktuelle Untergrenze von {floor} Sekunden für den Mittelwert melden?", "Des tâches sont encore en cours. Dois-je indiquer la borne inférieure actuelle de {floor} secondes pour la moyenne ?", "Beberapa tugas masih berjalan. Laporkan batas bawah rata-rata saat ini, yaitu {floor} detik?")
            } else {
                anyhow::bail!("runtime clarification requires a running count and elapsed floor");
            };
            (
                question,
                say!(l; "Should I return the lower bound while the tasks are still running?", "任务还在跑，要我先给出下限吗？", "¿Devuelvo el límite inferior mientras siguen en curso?", "まだ実行中なので下限を報告しますか？", "Пока задания выполняются, сообщить нижнюю границу?", "Soll ich die Untergrenze melden, solange die Aufträge noch laufen?", "Dois-je donner la borne inférieure tant que les tâches sont en cours ?", "Apakah saya laporkan batas bawah selagi tugas masih berjalan?"),
                say!(l; "Which runtime measure do you mean for the tasks still in progress?", "对仍在运行的任务，你想确认哪种耗时指标？", "¿Qué medida de duración quieres aclarar para las tareas aún en curso?", "実行中のジョブについて、どの実行時間の指標を確認したいですか？", "Какой показатель времени вы хотите уточнить для незавершённых заданий?", "Welchen Laufzeitwert meinst du bei den noch laufenden Aufträgen?", "Quelle mesure de durée veux-tu préciser pour les tâches en cours ?", "Ukuran durasi apa yang ingin Anda pastikan untuk tugas yang masih berjalan?"),
            )
        }
        DbProjectionOp::CohortRollup { .. } => {
            let Some(crate::procedural_sql::SharpBoundSpec::ClosedInterval { lo, hi, .. }) =
                &turn.bound
            else {
                anyhow::bail!("distinct audience clarification needs an identified interval")
            };
            let (question, paraphrase) = if turn.beat == StoryBeat::Resolution {
                (
                    audience_reporting_floor(*lo, *hi, l),
                    say!(l; "Which reporting floor should we use if we cannot confirm 100 distinct people?", "如果无法确认达到100名独立参与者，报告该用什么门槛？", "Si no podemos confirmar las 100 personas distintas, ¿qué mínimo usamos para el informe?", "実人数100人を確認できない場合、報告の下限を何人にしますか？", "Если 100 разных участников подтвердить нельзя, какой минимум взять для отчёта?", "Welche Untergrenze gilt für den Bericht, wenn sich 100 verschiedene Personen nicht bestätigen lassen?", "Quel minimum retenir pour le rapport si on ne peut pas confirmer 100 personnes différentes ?", "Berapa ambang pelaporan jika jumlah 100 orang berbeda belum bisa dipastikan?"),
                )
            } else {
                (
                    say!(l; "The daily counts allow anywhere from {lo} to {hi} different people over both days. Should I report only what this range supports?", "两天合起来，独立人数可能在{lo}到{hi}之间。要我只报告这个区间能支持的结论吗？", "Los recuentos diarios permiten entre {lo} y {hi} personas distintas en los dos días. ¿Informo solo de lo que respalda ese intervalo?", "両日を通した実人数は{lo}人から{hi}人の範囲です。この範囲から言えることだけ報告しますか？", "Число разных участников за два дня может быть от {lo} до {hi}. Указать только то, что подтверждает этот диапазон?", "Über beide Tage sind zwischen {lo} und {hi} verschiedene Personen möglich. Soll ich nur berichten, was diese Spanne belegt?", "Les comptes quotidiens permettent de conclure à un total de {lo} à {hi} personnes différentes. Dois-je m’en tenir à ce que cet intervalle autorise ?", "Jumlah orang berbeda selama dua hari bisa antara {lo} dan {hi}. Laporkan hanya yang didukung rentang itu?"),
                    say!(l; "Should I give a range since the overlap across days is unknown?", "两天的人数有重叠但不知道多少，要我报区间吗？", "¿Doy un intervalo porque no conocemos el solapamiento entre los dos días?", "両日の重複人数が分からないため、範囲で示しますか？", "Сообщить диапазон, раз пересечение по дням неизвестно?", "Soll ich eine Spanne nennen, weil die Überschneidung der beiden Tage unbekannt ist?", "Dois-je donner une fourchette puisque le recoupement entre les deux jours est inconnu ?", "Apakah saya berikan rentang karena jumlah orang yang hadir di kedua hari belum diketahui?"),
                )
            };
            (
                question,
                paraphrase,
                say!(l; "Which claim about the people counted across these two days are you asking me to settle?", "你想确认的是哪项关于两天独立人数的结论？", "¿Qué afirmación sobre las personas contadas en esos dos días quieres aclarar?", "両日の参加人数について、何を確認したいですか？", "Какой вывод о числе участников за эти два дня вы хотите уточнить?", "Welche Aussage zur Personenzahl über beide Tage möchtest du klären?", "Quelle affirmation sur les personnes comptées sur ces deux jours veux-tu éclaircir ?", "Pernyataan mana tentang orang yang terhitung selama dua hari itu yang ingin Anda pastikan?"),
            )
        }
        _ => anyhow::bail!("no operational clarification for this settled domain"),
    };
    Ok(Clarification {
        question,
        paraphrase,
        retry,
    })
}
