use super::*;

pub(super) fn ipc(model: &OperationalSqlWorld, beat: StoryBeat) -> Vec<String> {
    let b = domains::workspace::names(model);
    let (name, endpoint, customer) = (b.name, b.endpoint, b.customer);
    match beat {
        StoryBeat::Opening => directives![
            "Return the cached seat count, unrevoked seat count and legacy callback address for {name} before migration.",
            "Reconcile pre-cutover seats for {name}. Report cached seats and still-assigned seats alongside the old callback address.",
            "Capture the pre-migration state of {name} by reporting its stored seat total, a count of seats not revoked and its former callback address.",
            "For {name}, compare the cached membership-seat total against the count of unrevoked assignments and include the callback address in use before the cutover.",
            "Determine the previous callback address for {name} together with both pre-migration seat counts, cached and unrevoked.",
            "Summarize the seat and callback state before migrating {name}. Include the legacy address and separate totals for cached seats and non-revoked seats.",
        ],
        StoryBeat::Complication => directives![
            "Review active {endpoint}s and outstanding balances for the migrated {customer}. These destinations carry billing notices. Propose pausing the active destinations and report which remain enabled.",
            "After cutover, reconcile active {endpoint}s and unpaid balances for the {customer}. Billing notices use these destinations. Submit a proposal to pause the active ones, then identify the remaining enabled destinations.",
            "Determine which billing-notice {endpoint}s are enabled after migration and what the {customer} owes. Propose a pause of the active destinations and report final enabled status.",
            "Assess the post-migration billing-notice destinations and outstanding debt. For the {customer}'s active {endpoint}s, propose pausing them and list the destinations still enabled afterward.",
            "Inventory the {customer}'s active {endpoint}s carrying billing notices and its outstanding balances after cutover. Propose a pause for the active destinations. Return which remain on.",
            "Reconcile outstanding balances and live billing-notice {endpoint}s for the migrated {customer} before proposing a pause of active destinations. Report which destinations remain enabled.",
        ],
        StoryBeat::Resolution => directives![
            "Retire the {customer} effective November 2 only if the failing production destination is paused and no positive unpaid balance remains. Otherwise keep it open, explain all blockers and list blocking bill numbers and balances in cents.",
            "Verify suspension of the failing production destination and absence of positive unpaid bills. Retire the {customer} effective November 2 only when both hold. On failure, preserve it and return the blockers with each blocking bill number and remaining cents.",
            "Apply a November 2 retirement date to the {customer} conditional on a paused failing production destination and no positive outstanding bill balance. If blocked, keep the account open and report why, including bill IDs and cents due.",
            "Check retirement eligibility for the {customer}. Complete retirement effective November 2 only when the failing production destination is paused and no unpaid balance is positive. Otherwise retain the account and identify blockers, with bill numbers and balances in cents.",
            "If the failing production destination is paused and every bill has no positive unpaid balance, retire the {customer} effective November 2. Otherwise leave it open and enumerate the impediments and any blocking bills with their balances in cents.",
            "Gate the {customer}'s retirement effective November 2 on both the pause of the failing production destination and absence of any positive unpaid balance. If either fails, preserve the account and return the reasons, including each blocking bill and remaining cents.",
        ],
    }
}

pub(super) fn variants(
    model: &OperationalSqlWorld,
    beat: StoryBeat,
    l: ScenarioLanguage,
) -> Vec<String> {
    let name = domains::workspace::names(model).name;
    match beat {
        StoryBeat::Opening => bodies(
            [
                say!(l;
            "I need the pre-migration seat and callback figures for {name}.",
            "我需要{name}迁移前的席位和回调地址情况。",
            "Necesito los datos de licencias y dirección de retorno de {name} antes de la migración.",
            "{name} の移行前の席数とコールバック先を確認したいです。",
            "Нужны данные о местах и адресе обратного вызова для {name} до миграции.",
            "Ich brauche die Platz- und Callback-Daten vor der Migration für {name}.",
            "Il me faut les chiffres de licences et l’adresse de rappel de {name} avant migration.",
            "Saya perlu data lisensi dan alamat callback {name} sebelum migrasi."),
                say!(l;
            "Let’s get a picture of {name} before the cutover.",
            "先看看{name}切换前是什么情况。",
            "Veamos cómo estaba {name} antes del cambio.",
            "切り替え前の {name} の状況を確認してください。",
            "Посмотрим, что было у {name} до перехода.",
            "Schauen wir uns {name} vor der Umstellung an.",
            "Faisons le point sur {name} avant la bascule.",
            "Mari lihat keadaan {name} sebelum peralihan."),
            ],
            [
                say!(l;
            "What seat count is cached, how many seats haven’t been revoked, and where did callbacks go?",
            "缓存的席位数是多少、还有多少席位未撤销、回调原来发往哪个地址？",
            "¿Qué total de licencias figura en caché, cuántas siguen sin revocar y cuál era la dirección de retorno?",
            "キャッシュ上の席数、取り消されていない席数、旧コールバック先のアドレスを教えてください。",
            "Какое число мест в кэше, сколько мест не отозвано и какой был адрес обратного вызова?",
            "Welche Platzzahl steht im Cache, wie viele Plätze sind nicht entzogen und an welche Adresse gingen die Callbacks?",
            "Quel nombre de licences est en cache, combien ne sont pas révoquées et où partaient les rappels ?",
            "Berapa jumlah lisensi di cache, berapa yang belum dicabut, dan apa alamat callback lamanya?"),
                say!(l;
            "Show me the old callback address alongside both seat totals: cached and still assigned.",
            "请把旧回调地址和两个席位数放在一起：缓存总数和仍获分配的总数。",
            "Dame la antigua dirección de retorno junto a los dos totales de licencias: en caché y aún asignadas.",
            "旧コールバック先と、キャッシュ上および割り当てが有効な席数を並べてください。",
            "Покажите прежний адрес обратного вызова и оба числа мест — из кэша и ещё не отозванные.",
            "Zeig mir die alte Callback-Adresse zusammen mit beiden Platzzahlen: zwischengespeichert und noch zugewiesen.",
            "Donne-moi l’ancienne adresse de rappel ainsi que les deux nombres de licences, en cache et toujours attribuées.",
            "Tampilkan alamat callback lama bersama kedua jumlah lisensi: yang di cache dan yang masih dialokasikan."),
                say!(l;
            "Could you reconcile the cached seat count with a count of unrevoked seats and include the legacy callback address?",
            "能核对缓存席位数和未撤销席位数，并附上旧回调地址吗？",
            "¿Puedes cotejar el total de licencias en caché con el recuento de las no revocadas e incluir la dirección de retorno anterior?",
            "キャッシュ上の席数と未取消の席数を照合して、従来のコールバックアドレスも添えてください。",
            "Сверьте число мест в кэше с числом неотозванных мест и добавьте старый адрес обратного вызова.",
            "Gleich die zwischengespeicherte Platzzahl mit den nicht entzogenen Plätzen ab und nenne die bisherige Callback-Adresse.",
            "Peux-tu rapprocher le nombre de licences en cache du nombre de licences non révoquées et joindre l’ancienne adresse de rappel ?",
            "Tolong cocokkan jumlah lisensi di cache dengan hitungan yang belum dicabut serta sertakan alamat callback sebelumnya."),
            ],
        ),
        StoryBeat::Complication => {
            let endpoints = if model.partition == WorldPartition::CalibrationTrain {
                say!(l; "the studio’s notification receivers", "工作室的通知接收端", "los receptores de notificaciones del estudio", "スタジオの通知受信先", "приёмники уведомлений студии", "die Benachrichtigungsempfänger des Studios", "les récepteurs de notifications du studio", "penerima notifikasi studio")
            } else {
                say!(l; "the workspace webhooks", "工作区的 webhook", "los webhooks del espacio de trabajo", "ワークスペースの webhook", "вебхуки рабочего пространства", "die Webhooks des Arbeitsbereichs", "les webhooks de l’espace de travail", "webhook ruang kerja")
            };
            bodies(
                [
                    say!(l;
            "The migration is complete. We’re using {endpoints} for billing notices.",
            "迁移已完成，账单通知走{endpoints}。",
            "La migración ya terminó. Usamos {endpoints} para los avisos de facturación.",
            "移行が終わりました。請求通知には {endpoints} を使っています。",
            "Миграция закончилась. Для уведомлений о счетах используются {endpoints}.",
            "Die Migration ist fertig. Für Rechnungsmitteilungen verwenden wir {endpoints}.",
            "La migration est terminée. Nous utilisons {endpoints} pour les avis de facturation.",
            "Migrasi sudah selesai. Kita memakai {endpoints} untuk pemberitahuan tagihan."),
                    say!(l;
            "I’m following up on the cutover and the billing notices sent via {endpoints}.",
            "我在跟进切换后的账单通知，这些通知经由{endpoints}发送。",
            "Estoy revisando el cambio ya hecho y las notificaciones de facturación enviadas por {endpoints}.",
            "切り替えが終わったので、{endpoints} からの請求通知を確認したいです。",
            "После перехода проверяю, как доставляются уведомления о счетах. За них отвечают {endpoints}.",
            "Nach dem abgeschlossenen Wechsel prüfe ich die Rechnungsmitteilungen. Zuständig sind {endpoints}.",
            "Je reviens sur la bascule et sur les avis de facturation envoyés via {endpoints}.",
            "Saya sedang menindaklanjuti peralihan dan pemberitahuan tagihan yang dikirim lewat {endpoints}."),
                ],
                [
                    say!(l;
            "Check the active destinations and unpaid balances, propose pausing the active destinations and tell me which remain enabled afterward.",
            "先核对启用中的目的地和未付余额，再提出暂停现有目的地的方案，最后告诉我哪些仍启用。",
            "Comprueba los destinos activos y los saldos pendientes, propón pausar los activos e indica cuáles quedan habilitados.",
            "有効な宛先と未払い残高を確認し、有効な宛先の一時停止を提案して、最終的に有効な宛先を知らせてください。",
            "Проверьте активные адресаты и неоплаченные остатки, предложите приостановить активные адресаты и скажите, какие остались включены.",
            "Prüfe die aktiven Ziele und die offenen Beträge, schlage vor, die aktiven Ziele zu pausieren, und nenne die danach noch aktiven Ziele.",
            "Vérifie les destinations actives et les soldes impayés, propose de suspendre les destinations actives puis indique lesquelles restent en service.",
            "Periksa tujuan aktif serta saldo terutang, usulkan menjeda tujuan aktif lalu laporkan mana yang tetap aktif."),
                    say!(l;
            "Which destinations are live and what is still owed? Put forward a pause for the active ones, then show me the destinations still enabled.",
            "哪些目的地在用，还有多少款没付？请就启用中的那些提出暂停方案，再列出仍启用的目的地。",
            "¿Qué destinos están activos y qué importes siguen pendientes? Propón suspender los activos y luego muéstrame los que continúan habilitados.",
            "有効な宛先と未払いの金額はどうなっていますか。有効なものの一時停止を提案し、残った有効な宛先を示してください。",
            "Какие адресаты действуют и что ещё не оплачено? Предложите приостановить действующие и затем покажите оставшиеся включёнными.",
            "Welche Ziele sind aktiv und was ist noch offen? Schlage eine Pause für die aktiven vor und zeige danach, welche Ziele eingeschaltet bleiben.",
            "Quelles destinations sont actives et que doit-on encore ? Propose une suspension des actives, puis montre celles qui restent activées.",
            "Tujuan mana yang aktif dan berapa saldo yang masih terutang? Ajukan penjedaan tujuan aktif lalu tunjukkan mana yang tetap aktif."),
                    say!(l;
            "I need a review of enabled destinations and outstanding balances before a proposal to pause the enabled ones. Report what is left enabled at the end.",
            "我需要先看已启用目的地和未清余额，再提出暂停已启用目的地的方案，最终报告哪些还启用。",
            "Necesito revisar los destinos habilitados y saldos pendientes antes de una propuesta para pausar los habilitados. Informa de lo que queda activo al final.",
            "有効なものの停止案を出す前に、有効な宛先と未払い残高を確認してください。最後に有効のままの宛先を報告してください。",
            "До предложения о приостановке действующих адресатов нужна проверка активных адресатов и непогашенных остатков. В конце укажите, какие остались включены.",
            "Prüfe vor einem Vorschlag zur Pause der aktiven Ziele die eingeschalteten Ziele und offenen Salden. Melde am Ende, welche Ziele aktiv bleiben.",
            "Avant de proposer de suspendre les destinations actives, fais le point sur les destinations en service et les soldes ouverts. Signale celles qui restent activées à la fin.",
            "Sebelum mengusulkan penjedaan tujuan aktif, tinjau tujuan yang aktif serta saldo terutang. Laporkan yang tetap aktif pada akhirnya."),
                ],
            )
        }
        StoryBeat::Resolution => bodies(
            [
                say!(l;
            "We can only retire this account if its failing production destination is paused and it has no positive unpaid balance.",
            "只有故障的生产目的地已暂停、且没有正数未付余额，才可以停用该账户。",
            "Solo podemos dar de baja la cuenta si se ha pausado el destino de producción que falla y no queda ningún saldo positivo impagado.",
            "障害のある本番宛先が停止済みで、正の未払い残高がない場合だけ、このアカウントを廃止できます。",
            "Закрывать учётную запись можно, только если сбоящий рабочий адресат приостановлен и нет положительного неоплаченного остатка.",
            "Das Konto darf nur stillgelegt werden, wenn das fehlerhafte Produktionsziel pausiert und kein positiver unbezahlter Betrag offen ist.",
            "On ne peut clôturer le compte que si la destination de production en échec est suspendue et qu’il ne reste aucun solde impayé positif.",
            "Akun hanya boleh dinonaktifkan jika tujuan produksi yang bermasalah telah dijeda dan tidak ada saldo terutang positif."),
                say!(l;
            "Before retiring the account, check both conditions: the failing production destination must be paused and no unpaid bill can have a positive balance.",
            "停用前请检查两个条件：故障的生产目的地必须已暂停，任何未付账单都不能还有正数余额。",
            "Antes de retirar la cuenta, verifica ambas condiciones: el destino de producción que falla debe estar pausado y ninguna factura pendiente puede tener saldo positivo.",
            "廃止前に両方の条件を確認してください。障害のある本番宛先が一時停止済みであり、未払いの請求に正の残高がないことです。",
            "До закрытия проверьте оба условия: сбоящий адресат в рабочей среде приостановлен, и ни у одного неоплаченного счёта нет положительного остатка.",
            "Prüfe vor der Stilllegung beide Bedingungen: Das fehlerhafte Produktionsziel ist pausiert und keine unbezahlte Rechnung hat einen positiven Restbetrag.",
            "Avant la clôture, vérifie les deux conditions : la destination de production en échec doit être suspendue et aucune facture impayée ne doit avoir de reste positif.",
            "Sebelum menonaktifkan akun, cek kedua syarat: tujuan produksi yang bermasalah harus sudah dijeda dan tidak ada tagihan belum dibayar dengan saldo positif."),
            ],
            [
                say!(l;
            "If both hold, retire it effective November 2. Otherwise keep it open, explain what blocks retirement and list any blocking bill numbers and balances in cents.",
            "两项都满足就于11月2日停用。否则保留账户，说明阻碍停用的原因，并列出相关账单号和余额（分）。",
            "Si se cumplen ambas, retírala con efecto el 2 de noviembre. Si no, mantenla abierta, explica los obstáculos y enumera las facturas que la bloquean con su número y saldo en céntimos.",
            "両条件を満たせば11月2日付で廃止してください。そうでなければ維持し、理由と、妨げになっている請求番号および各残高をセントで示してください。",
            "Если оба условия выполнены, закройте запись со 2 ноября. Иначе оставьте её открытой, объясните препятствия и укажите номера блокирующих счетов и остатки в центах.",
            "Sind beide erfüllt, lege sie zum 2. November still. Andernfalls lass sie offen, erkläre die Hindernisse und liste etwaige sperrende Rechnungsnummern und Restbeträge in Cent auf.",
            "Si les deux conditions sont réunies, clôture-le au 2 novembre. Sinon, laisse-le ouvert, explique ce qui bloque et précise les numéros et soldes en centimes des factures en cause.",
            "Jika keduanya terpenuhi, nonaktifkan per 2 November. Jika tidak, biarkan aktif, jelaskan penghalangnya, dan cantumkan nomor tagihan penghalang beserta saldo dalam sen."),
                say!(l;
            "Make November 2 the retirement date only in that case. If either requirement fails, leave it open and give me the blockers, including each outstanding bill involved and its remaining cents.",
            "两个条件都满足，就于11月2日停用该账户。否则保持账户启用，说明阻碍原因，并列出每张相关账单的编号和欠款金额（单位：分）。",
            "Solo en ese caso fija el 2 de noviembre como fecha de baja. Si falla algún requisito, déjala abierta y señala los motivos, con cada factura pendiente que bloquee la baja y sus céntimos por pagar.",
            "その場合だけ廃止日を11月2日に設定してください。どちらかを満たさなければ維持し、障害の内容と該当する未払いの請求番号および残額をセントで教えてください。",
            "Только при выполнении условий укажите 2 ноября датой закрытия. Иначе оставьте запись открытой и перечислите препятствия, включая каждый мешающий счёт и остаток в центах.",
            "Nur dann gilt der 2. November als Stilllegungsdatum. Scheitert eine Bedingung, lass das Konto offen und nenne die Hindernisse einschließlich jeder betroffenen Rechnungsnummer und der noch offenen Centbeträge.",
            "Fixe au 2 novembre la date de clôture seulement dans ce cas. Si une condition échoue, garde le compte ouvert et détaille les obstacles, avec chaque facture bloquante et les centimes encore dus.",
            "Tetapkan 2 November sebagai tanggal penonaktifan hanya dalam keadaan itu. Jika ada syarat gagal, pertahankan akun dan rincikan penghalangnya termasuk nomor serta sisa sen tiap tagihan terkait."),
                say!(l;
            "Please carry out the retirement as of November 2 when those checks pass. If they don’t, preserve the account and tell me why, with the ID and balance in cents of every bill holding it up.",
            "检查通过就于11月2日办理停用。否则保留账户，说明原因，列出每张阻碍停用的账单编号和余额，单位为分。",
            "Ejecuta la baja a partir del 2 de noviembre si se cumplen las comprobaciones. Si no, conserva la cuenta y dime por qué, indicando el número y saldo en céntimos de cada factura bloqueante.",
            "確認が通れば11月2日付で廃止してください。通らなければアカウントを残し、理由と、妨げになる各請求の番号およびセント単位の残額を知らせてください。",
            "Если проверки пройдены, оформите закрытие со 2 ноября. В противном случае сохраните запись и объясните причину с номером и остатком в центах каждого блокирующего счёта.",
            "Führe die Stilllegung zum 2. November durch, wenn die Prüfungen erfolgreich sind. Sonst behalte das Konto bei und erkläre warum, mit Nummer und Cent-Restbetrag jeder blockierenden Rechnung.",
            "Si les vérifications passent, procède à la clôture au 2 novembre. Sinon, conserve le compte et explique pourquoi, avec le numéro et le reste en centimes de chaque facture bloquante.",
            "Laksanakan penonaktifan per 2 November jika pemeriksaan lolos. Jika tidak, pertahankan akun dan jelaskan alasannya, termasuk nomor dan saldo dalam sen setiap tagihan yang menghalangi."),
            ],
        ),
    }
}
