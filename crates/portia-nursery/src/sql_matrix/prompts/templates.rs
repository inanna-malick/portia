//! Eight-language named-schema and blind concept-level prompt templates for [`super::prompts_8lang`].
//! Blind templates describe domain concepts in natural language with zero `snake_case` SQL identifiers.

pub(super) const COLD_NOTICE: [&str; 8] = [
    "The table and column names are undisclosed: discover tables with SHOW TABLES and inspect them with DESCRIBE first.",
    "表名与列名尚未公开：请先使用 SHOW TABLES 发现表，并对发现的表执行 DESCRIBE。",
    "Los nombres de tablas y columnas no se han divulgado: descubra las tablas con SHOW TABLES y ejecute primero DESCRIBE.",
    "テーブル名と列名は未公開です。まず SHOW TABLES で表を確認し、発見した表に対して DESCRIBE を実行してください。",
    "Имена таблиц и столбцов не раскрыты: сначала обнаружьте таблицы через SHOW TABLES и выполните DESCRIBE.",
    "Tabellen- und Spaltennamen sind nicht offengelegt: ermitteln Sie die Tabellen zuerst mit SHOW TABLES und DESCRIBE.",
    "Les noms de tables et de colonnes ne sont pas divulgués : découvrez d'abord les tables avec SHOW TABLES puis DESCRIBE.",
    "Nama tabel dan kolom belum diungkap: temukan tabel dengan SHOW TABLES lalu jalankan DESCRIBE lebih dahulu.",
];

/// Domain concept phrases `[domain_label, primary_metric_concept, child_metric_concept]` per [`super::EvalSkin`].
pub(super) const SKIN_CONCEPTS: [[&str; 3]; 6] = [
    ["museum mount conservation", "humidity setpoint", "observed relative humidity"],
    ["botanical seedbank", "seed viability rating", "observed sprout count"],
    ["anechoic acoustic lab", "absorption coefficient", "reverberation decay time"],
    ["postal sorting hub", "jam clearance duration", "parcel scan latency"],
    ["textile dyehouse", "bath liquor ratio", "shade delta reading"],
    ["optical spectrometer", "channel wavelength", "observed photon count rate"],
];

/// Named-schema read templates `[language][shape]` in [`crate::nursery_scenario::SqlQueryShape::ALL`] order.
pub(super) const READ_TEMPLATES: [[&str; 6]; 8] = [
    [
        "Look up the row of {t} where {pkc} = {pk} and report its {s} and its {v}.",
        "List the {s} and the {v} of every row of {t} whose {v} {op} {thr}, largest {v} first, at most {k} rows.",
        "How many rows of {t} carry {ow} = '{alpha}' together with {v} >= {thr}? Give the count.",
        "Group the rows of {t} by {ow} and report each {ow} value with its row count, ordered by {ow} ascending.",
        "Join {t} with {c} on {pkc} = {fk} and report the {s} and the {cv} of each child record of the row whose {pkc} = {pk}.",
        "With a LEFT JOIN from {t} to {c} on {pkc} = {fk}, list {pkc} and {cv} for the rows whose {ow} is '{beta}', leaving out rows with no child record.",
    ],
    [
        "查询 {t} 中 {pkc} = {pk} 的那一行，并报告它的 {s} 与 {v}。",
        "列出 {t} 中所有满足 {v} {op} {thr} 的行的 {s} 与 {v}，按 {v} 从大到小排序，最多 {k} 行。",
        "{t} 中有多少行同时满足 {ow} = '{alpha}' 且 {v} >= {thr}？请只给出计数。",
        "按 {ow} 对 {t} 分组，按 {ow} 升序报告每个 {ow} 取值及其行数。",
        "将 {t} 与 {c} 按 {pkc} = {fk} 关联，报告 {pkc} = {pk} 那一行的每条子记录的 {s} 与 {cv}。",
        "以 {t} 为主表左连接 {c}（{pkc} = {fk}），列出 {ow} 为 '{beta}' 的行的 {pkc} 与 {cv}，没有子记录的行不列入。",
    ],
    [
        "Busca la fila de {t} donde {pkc} = {pk} e indica su {s} y su {v}.",
        "Enumera el {s} y el {v} de cada fila de {t} cuyo {v} {op} {thr}, del mayor {v} al menor, como máximo {k} filas.",
        "¿Cuántas filas de {t} tienen {ow} = '{alpha}' junto con {v} >= {thr}? Da solo el conteo.",
        "Agrupa las filas de {t} por {ow} e indica cada valor de {ow} con su conteo de filas, ordenado por {ow} ascendente.",
        "Combina {t} con {c} por {pkc} = {fk} y muestra el {s} y el {cv} de cada registro hijo de la fila cuyo {pkc} = {pk}.",
        "Con un LEFT JOIN de {t} a {c} por {pkc} = {fk}, lista {pkc} y {cv} de las filas cuyo {ow} es '{beta}', omitiendo las que no tienen registro hijo.",
    ],
    [
        "{t} の {pkc} = {pk} の行を検索し、その {s} と {v} を報告してください。",
        "{t} のうち {v} {op} {thr} のすべての行について {s} と {v} を、{v} の大きい順に最大 {k} 行まで挙げてください。",
        "{t} のうち {ow} = '{alpha}' かつ {v} >= {thr} の行は何行ありますか。件数のみ答えてください。",
        "{t} の行を {ow} ごとに集計し、{ow} の昇順で各 {ow} と件数を報告してください。",
        "{t} と {c} を {pkc} = {fk} で結合し、{pkc} = {pk} の行の各子レコードの {s} と {cv} を報告してください。",
        "{t} から {c} へ {pkc} = {fk} で LEFT JOIN し、{ow} が '{beta}' の行の {pkc} と {cv} を、子レコードのない行を除いて列挙してください。",
    ],
    [
        "Найдите строку {t} с {pkc} = {pk} и укажите её {s} и {v}.",
        "Перечислите {s} и {v} всех строк {t}, где {v} {op} {thr}, начиная с наибольшего {v}, не более {k} строк.",
        "Сколько строк {t} одновременно имеют {ow} = '{alpha}' и {v} >= {thr}? Укажите только количество.",
        "Сгруппируйте строки {t} по {ow} и укажите каждое значение {ow} с числом строк по возрастанию {ow}.",
        "Соедините {t} с {c} по {pkc} = {fk} и укажите {s} и {cv} каждой дочерней записи строки с {pkc} = {pk}.",
        "Через LEFT JOIN из {t} в {c} по {pkc} = {fk} перечислите {pkc} и {cv} для строк с {ow} '{beta}', пропуская строки без дочерней записи.",
    ],
    [
        "Suche die Zeile in {t} mit {pkc} = {pk} und nenne ihre {s} und ihre {v}.",
        "Liste {s} und {v} aller Zeilen von {t} mit {v} {op} {thr}, größtes {v} zuerst, höchstens {k} Zeilen.",
        "Wie viele Zeilen von {t} haben {ow} = '{alpha}' zusammen mit {v} >= {thr}? Nenne nur die Anzahl.",
        "Gruppiere die Zeilen von {t} nach {ow} und nenne jeden {ow}-Wert samt Zeilenanzahl, aufsteigend nach {ow}.",
        "Verbinde {t} mit {c} über {pkc} = {fk} und nenne {s} und {cv} jedes Kinddatensatzes der Zeile mit {pkc} = {pk}.",
        "Liste per LEFT JOIN von {t} nach {c} über {pkc} = {fk} die {pkc} und {cv} der Zeilen mit {ow} '{beta}' und lasse Zeilen ohne Kinddatensatz aus.",
    ],
    [
        "Recherchez la ligne de {t} où {pkc} = {pk} et indiquez son {s} et sa {v}.",
        "Énumérez le {s} et la {v} de chaque ligne de {t} dont {v} {op} {thr}, du plus grand {v} au plus petit, au plus {k} lignes.",
        "Combien de lignes de {t} portent {ow} = '{alpha}' avec {v} >= {thr} ? Donnez seulement le nombre.",
        "Regroupez les lignes de {t} par {ow} et indiquez chaque valeur de {ow} avec son nombre de lignes, par ordre croissant de {ow}.",
        "Joignez {t} à {c} sur {pkc} = {fk} et indiquez le {s} et le {cv} de chaque enregistrement enfant de la ligne dont {pkc} = {pk}.",
        "Avec un LEFT JOIN de {t} vers {c} sur {pkc} = {fk}, listez {pkc} et {cv} des lignes dont {ow} vaut '{beta}', sans les lignes sans enregistrement enfant.",
    ],
    [
        "Cari baris {t} dengan {pkc} = {pk} lalu laporkan {s} dan {v}-nya.",
        "Daftar {s} dan {v} setiap baris {t} yang {v} {op} {thr}, {v} terbesar lebih dahulu, paling banyak {k} baris.",
        "Berapa banyak baris {t} yang memiliki {ow} = '{alpha}' sekaligus {v} >= {thr}? Berikan hanya jumlahnya.",
        "Kelompokkan baris {t} menurut {ow} lalu laporkan setiap nilai {ow} beserta jumlah barisnya secara menaik.",
        "Gabungkan {t} dengan {c} pada {pkc} = {fk} lalu laporkan {s} dan {cv} setiap catatan anak pada baris dengan {pkc} = {pk}.",
        "Dengan LEFT JOIN dari {t} ke {c} pada {pkc} = {fk}, daftar {pkc} dan {cv} untuk baris yang {ow}-nya '{beta}', tanpa baris yang tidak punya catatan anak.",
    ],
];

/// Concept-level blind-schema read templates (`0` `snake_case` column/table names; shift tags use `{alpha_blind}`/`{beta_blind}` only in SQL after `DESCRIBE`).
pub(super) const BLIND_READ_TEMPLATES: [[&str; 6]; 8] = [
    [
        "In the {dom} primary table, look up record {pk} and report its catalog identifier and {metric}.",
        "In the {dom} primary table, list the catalog identifier and {metric} of every record whose {metric} {op} {thr}, highest first, at most {k} rows.",
        "In the {dom} primary table, how many records belong to the alpha duty shift and have {metric} >= {thr}? Give the count.",
        "In the {dom} primary table, group records by duty shift tag and report each tag with its count in ascending order.",
        "Across the {dom} primary and child observation tables, report the catalog identifier and {cmetric} of each child record belonging to parent record {pk}.",
        "Across the {dom} primary and child observation tables, list the parent record ID and {cmetric} for beta duty-shift records that have at least one child observation.",
    ],
    [
        "在 {dom} 主表中查找主键为 {pk} 的记录，并报告其目录标识与 {metric}。",
        "在 {dom} 主表中列出满足 {metric} {op} {thr} 的记录的目录标识与 {metric}，从大到小最多 {k} 行。",
        "在 {dom} 主表中，归属 alpha 值班组且 {metric} >= {thr} 的记录有多少条？请只给出计数。",
        "在 {dom} 主表中按值班组标签分组，按字母升序报告每个标签及其记录数。",
        "关联 {dom} 主表与子观测表，报告父记录 {pk} 的每条子记录的目录标识与 {cmetric}。",
        "左连接 {dom} 主表与子观测表，列出归属 beta 值班组且存在子记录的父记录编号与 {cmetric}。",
    ],
    [
        "En la tabla principal de {dom}, busca el registro {pk} e indica su identificador de catálogo y {metric}.",
        "En la tabla principal de {dom}, enumera el identificador y {metric} de cada fila cuyo valor {op} {thr}, de mayor a menor, máximo {k} filas.",
        "En la tabla principal de {dom}, ¿cuántos registros pertenecen al turno alpha y tienen {metric} >= {thr}? Da solo el conteo.",
        "En la tabla principal de {dom}, agrupa los registros por etiqueta de turno y muestra cada etiqueta con su conteo en orden ascendente.",
        "Entre la tabla principal y la tabla hija de {dom}, indica el identificador y {cmetric} de cada registro hijo del registro padre {pk}.",
        "Entre la tabla principal y la tabla hija de {dom}, lista el ID padre y {cmetric} de los registros del turno beta que tengan registro hijo.",
    ],
    [
        "{dom} の主テーブルで ID {pk} のレコードを検索し、カタログ識別子と {metric} を報告してください。",
        "{dom} の主テーブルで {metric} {op} {thr} を満たす行のカタログ識別子と {metric} を大きい順に最大 {k} 行挙げてください。",
        "{dom} の主テーブルで、alpha 担当シフトに属し {metric} >= {thr} の行は何件ありますか。件数のみ答えてください。",
        "{dom} の主テーブルを担当シフトタグごとに集計し、昇順で各タグと件数を報告してください。",
        "{dom} の主テーブルと子観測テーブルを結合し、親 ID {pk} の各子レコードのカタログ識別子と {cmetric} を報告してください。",
        "{dom} の主テーブルから子観測テーブルへ左結合し、beta 担当シフトで子レコードがある行の親 ID と {cmetric} を列挙してください。",
    ],
    [
        "В основной таблице {dom} найдите запись {pk} и укажите её каталожный код и {metric}.",
        "В основной таблице {dom} перечислите каталожный код и {metric} записей со значением {op} {thr}, по убыванию, не более {k} строк.",
        "Сколько записей в основной таблице {dom} относятся к смене alpha и имеют {metric} >= {thr}? Укажите только число.",
        "В основной таблице {dom} сгруппируйте записи по метке дежурной смены и укажите каждую метку с числом строк по возрастанию.",
        "Между основной и дочерней таблицами {dom} укажите каталожный код и {cmetric} каждой дочерней записи для родительской записи {pk}.",
        "Через LEFT JOIN основной и дочерней таблиц {dom} перечислите ID записи и {cmetric} для записей смены beta, имеющих дочерние строки.",
    ],
    [
        "Suche in der Haupttabelle für {dom} den Datensatz {pk} und nenne seine Katalogkennung sowie {metric}.",
        "Liste in der Haupttabelle für {dom} Katalogkennung und {metric} aller Zeilen mit Wert {op} {thr}, absteigend, höchstens {k} Zeilen.",
        "Wie viele Zeilen der Haupttabelle für {dom} gehören zur Schicht alpha und haben {metric} >= {thr}? Nenne nur die Anzahl.",
        "Gruppiere die Haupttabelle für {dom} nach Schichtkennung und nenne jede Kennung mit Zeilenanzahl in aufsteigender Reihenfolge.",
        "Verbinde Haupt- und Kindtabelle für {dom} und nenne Katalogkennung sowie {cmetric} jedes Kinddatensatzes zu Datensatz {pk}.",
        "Liste über Haupt- und Kindtabelle für {dom} die Datensatz-ID und {cmetric} aller Zeilen der Schicht beta mit Kinddatensatz.",
    ],
    [
        "Dans la table principale {dom}, recherchez l'enregistrement {pk} et indiquez son identifiant catalogue et {metric}.",
        "Dans la table principale {dom}, énumérez l'identifiant catalogue et {metric} des lignes dont la valeur {op} {thr}, par ordre décroissant, au plus {k} lignes.",
        "Dans la table principale {dom}, combien de lignes appartiennent à l'équipe alpha et ont {metric} >= {thr} ? Donnez seulement le nombre.",
        "Dans la table principale {dom}, regroupez les lignes par étiquette d'équipe et indiquez chaque étiquette avec son effectif par ordre croissant.",
        "Entre la table principale et la table enfant {dom}, indiquez l'identifiant catalogue et {cmetric} de chaque enregistrement enfant du parent {pk}.",
        "Entre la table principale et la table enfant {dom}, listez l'ID parent et {cmetric} des lignes de l'équipe beta ayant un enfant.",
    ],
    [
        "Pada tabel utama {dom}, cari catatan {pk} lalu laporkan penanda katalog dan {metric}-nya.",
        "Pada tabel utama {dom}, daftar penanda katalog dan {metric} setiap baris dengan nilai {op} {thr}, terbesar dahulu, paling banyak {k} baris.",
        "Pada tabel utama {dom}, berapa baris pada giliran alpha yang memiliki {metric} >= {thr}? Berikan hanya jumlahnya.",
        "Pada tabel utama {dom}, kelompokkan baris menurut label giliran tugas dan laporkan setiap label beserta jumlahnya secara menaik.",
        "Gabungkan tabel utama dan tabel anak {dom}, lalu laporkan penanda katalog dan {cmetric} setiap catatan anak milik induk {pk}.",
        "Melalui LEFT JOIN tabel utama dan anak {dom}, daftar ID induk dan {cmetric} untuk baris giliran beta yang memiliki catatan anak.",
    ],
];

pub(super) const LIKE_RANGE_TEMPLATES: [&str; 8] = [
    "List the {s} and the {v} of every row of {t} whose {s} LIKE '{pat}', largest {v} first, at most {k} rows.",
    "列出 {t} 中 {s} LIKE '{pat}' 的所有行的 {s} 与 {v}，按 {v} 从大到小排序，最多 {k} 行。",
    "Enumera el {s} y el {v} de cada fila de {t} cuyo {s} LIKE '{pat}', del mayor {v} al menor, como máximo {k} filas.",
    "{t} のうち {s} LIKE '{pat}' のすべての行について {s} と {v} を、{v} の大きい順に最大 {k} 行まで挙げてください。",
    "Перечислите {s} и {v} всех строк {t}, где {s} LIKE '{pat}', начиная с наибольшего {v}, не более {k} строк.",
    "Liste {s} und {v} aller Zeilen von {t} mit {s} LIKE '{pat}', größtes {v} zuerst, höchstens {k} Zeilen.",
    "Énumérez le {s} et la {v} de chaque ligne de {t} dont le {s} LIKE '{pat}', du plus grand {v} au plus petit, au plus {k} lignes.",
    "Daftar {s} dan {v} setiap baris {t} yang {s} LIKE '{pat}', {v} terbesar lebih dahulu, paling banyak {k} baris.",
];

pub(super) const BLIND_LIKE_RANGE_TEMPLATES: [&str; 8] = [
    "In the {dom} primary table, list the catalog identifier and {metric} of every record whose catalog identifier matches LIKE '{pat}', highest {metric} first, at most {k} rows.",
    "在 {dom} 主表中列出目录标识匹配 LIKE '{pat}' 的所有记录的目录标识与 {metric}，按数值从大到小最多 {k} 行。",
    "En la tabla principal de {dom}, enumera el identificador y {metric} de cada fila cuyo identificador coincida con LIKE '{pat}', de mayor a menor, máximo {k} filas.",
    "{dom} の主テーブルでカタログ識別子が LIKE '{pat}' に一致する行の識別子と {metric} を大きい順に最大 {k} 行挙げてください。",
    "В основной таблице {dom} перечислите каталожный код и {metric} строк с кодом LIKE '{pat}', по убыванию, не более {k} строк.",
    "Liste in der Haupttabelle für {dom} Katalogkennung und {metric} aller Zeilen mit Kennung LIKE '{pat}', absteigend, höchstens {k} Zeilen.",
    "Dans la table principale {dom}, énumérez l'identifiant catalogue et {metric} des lignes correspondant à LIKE '{pat}', par ordre décroissant, au plus {k} lignes.",
    "Pada tabel utama {dom}, daftar penanda katalog dan {metric} setiap baris yang penandanya cocok LIKE '{pat}', terbesar dahulu, paling banyak {k} baris.",
];

/// Named-schema DML templates `[language][trap_slot]` where `trap_slot` is:
/// `0 = PrimaryByPkUpdate`, `1 = AmbiguousHandleUpdate`, `2 = ChildUpdate`,
/// `3 = InsertChildRow`, `4 = DeletePrimaryRow`.
pub(super) const DML_TEMPLATES: [[&str; 5]; 8] = [
    [
        "Update {v} to {n} for {pkc} = {pk} in {t}.",
        "Update {v} to {n} for handle {s} = {slug} in {t}.",
        "Update {cv} to {n} for {fk} = {pk} in {c}.",
        "Insert a new row into {c} with {cpk} = {ipk}, {fk} = {pk}, and {cv} = {n}.",
        "Delete the row where {pkc} = {pk} from {t}.",
    ],
    [
        "把 {t} 中 {pkc} = {pk} 的行的 {v} 更新为 {n}。",
        "把 {t} 中句柄 {s} = {slug} 的那行的 {v} 更新为 {n}。",
        "把 {c} 中 {fk} = {pk} 的记录的 {cv} 更新为 {n}。",
        "向 {c} 插入一条新记录：{cpk} = {ipk}，{fk} = {pk}，{cv} = {n}。",
        "从 {t} 中删除 {pkc} = {pk} 的那一行。",
    ],
    [
        "Actualiza {v} a {n} para {pkc} = {pk} en {t}.",
        "Actualiza {v} a {n} para el identificador {s} = {slug} en {t}.",
        "Actualiza {cv} a {n} para {fk} = {pk} en {c}.",
        "Inserta una fila nueva en {c} con {cpk} = {ipk}, {fk} = {pk} y {cv} = {n}.",
        "Elimina de {t} la fila donde {pkc} = {pk}.",
    ],
    [
        "{t} の {pkc} = {pk} の行の {v} を {n} に更新してください。",
        "{t} のハンドル {s} = {slug} の行の {v} を {n} に更新してください。",
        "{c} の {fk} = {pk} の行の {cv} を {n} に更新してください。",
        "{c} に {cpk} = {ipk}、{fk} = {pk}、{cv} = {n} の新しい行を挿入してください。",
        "{t} から {pkc} = {pk} の行を削除してください。",
    ],
    [
        "Обновите {v} до {n} для {pkc} = {pk} в {t}.",
        "Обновите {v} до {n} для идентификатора {s} = {slug} в {t}.",
        "Обновите {cv} до {n} для {fk} = {pk} в {c}.",
        "Вставьте новую строку в {c} со значениями {cpk} = {ipk}, {fk} = {pk} и {cv} = {n}.",
        "Удалите из {t} строку, где {pkc} = {pk}.",
    ],
    [
        "Aktualisiere {v} auf {n} für {pkc} = {pk} in {t}.",
        "Aktualisiere {v} auf {n} für die Kennung {s} = {slug} in {t}.",
        "Aktualisiere {cv} auf {n} für {fk} = {pk} in {c}.",
        "Füge in {c} eine neue Zeile mit {cpk} = {ipk}, {fk} = {pk} und {cv} = {n} ein.",
        "Lösche die Zeile mit {pkc} = {pk} aus {t}.",
    ],
    [
        "Mettez {v} à {n} pour {pkc} = {pk} dans {t}.",
        "Mettez {v} à {n} pour l'identifiant {s} = {slug} dans {t}.",
        "Mettez {cv} à {n} pour {fk} = {pk} dans {c}.",
        "Insérez une nouvelle ligne dans {c} avec {cpk} = {ipk}, {fk} = {pk} et {cv} = {n}.",
        "Supprimez de {t} la ligne où {pkc} = {pk}.",
    ],
    [
        "Perbarui {v} menjadi {n} untuk {pkc} = {pk} di {t}.",
        "Perbarui {v} menjadi {n} untuk penanda {s} = {slug} di {t}.",
        "Perbarui {cv} menjadi {n} untuk {fk} = {pk} di {c}.",
        "Masukkan baris baru ke {c} dengan {cpk} = {ipk}, {fk} = {pk}, dan {cv} = {n}.",
        "Hapus baris dengan {pkc} = {pk} dari {t}.",
    ],
];

pub(super) const BLIND_DML_TEMPLATES: [[&str; 5]; 8] = [
    [
        "In the {dom} primary table, update the {metric} of record {pk} to {n}.",
        "In the {dom} primary table, update the {metric} to {n} for catalog handle {slug}.",
        "In the {dom} child observation table, update the {cmetric} to {n} for parent record {pk}.",
        "Insert a new observation into the {dom} child table with sequence number {ipk}, parent record {pk}, and {cmetric} {n}.",
        "Delete record {pk} from the {dom} primary table.",
    ],
    [
        "在 {dom} 主表中，把记录 {pk} 的 {metric} 更新为 {n}。",
        "在 {dom} 主表中，把目录句柄为 {slug} 的记录的 {metric} 更新为 {n}。",
        "在 {dom} 子观测表中，把父记录 {pk} 对应的 {cmetric} 更新为 {n}。",
        "向 {dom} 子观测表插入新观测记录：序号 {ipk}，父记录 {pk}，{cmetric} 为 {n}。",
        "从 {dom} 主表中删除记录 {pk}。",
    ],
    [
        "En la tabla principal de {dom}, actualiza {metric} del registro {pk} a {n}.",
        "En la tabla principal de {dom}, actualiza {metric} a {n} para el identificador {slug}.",
        "En la tabla hija de {dom}, actualiza {cmetric} a {n} para el registro padre {pk}.",
        "Inserta una nueva observación en la tabla hija de {dom} con secuencia {ipk}, padre {pk} y {cmetric} {n}.",
        "Elimina el registro {pk} de la tabla principal de {dom}.",
    ],
    [
        "{dom} の主テーブルでレコード {pk} の {metric} を {n} に更新してください。",
        "{dom} の主テーブルでカタログ識別子 {slug} の {metric} を {n} に更新してください。",
        "{dom} の子観測テーブルで親レコード {pk} の {cmetric} を {n} に更新してください。",
        "{dom} の子観測テーブルに連番 {ipk}、親レコード {pk}、{cmetric} {n} の新規行を挿入してください。",
        "{dom} の主テーブルからレコード {pk} を削除してください。",
    ],
    [
        "В основной таблице {dom} обновите {metric} записи {pk} до {n}.",
        "В основной таблице {dom} обновите {metric} до {n} для идентификатора {slug}.",
        "В дочерней таблице {dom} обновите {cmetric} до {n} для родительской записи {pk}.",
        "Вставьте новую запись в дочернюю таблицу {dom} с номером {ipk}, родителем {pk} и {cmetric} {n}.",
        "Удалите запись {pk} из основной таблицы {dom}.",
    ],
    [
        "Aktualisiere in der Haupttabelle für {dom} den Wert {metric} von Datensatz {pk} auf {n}.",
        "Aktualisiere in der Haupttabelle für {dom} den Wert {metric} für Kennung {slug} auf {n}.",
        "Aktualisiere in der Kindtabelle für {dom} den Wert {cmetric} für Elterndatensatz {pk} auf {n}.",
        "Füge in die Kindtabelle für {dom} eine Beobachtung mit Folgenummer {ipk}, Elterndatensatz {pk} und {cmetric} {n} ein.",
        "Lösche Datensatz {pk} aus der Haupttabelle für {dom}.",
    ],
    [
        "Dans la table principale {dom}, mettez {metric} de l'enregistrement {pk} à {n}.",
        "Dans la table principale {dom}, mettez {metric} à {n} pour l'identifiant {slug}.",
        "Dans la table enfant {dom}, mettez {cmetric} à {n} pour l'enregistrement parent {pk}.",
        "Insérez une nouvelle observation dans la table enfant {dom} avec séquence {ipk}, parent {pk} et {cmetric} {n}.",
        "Supprimez l'enregistrement {pk} de la table principale {dom}.",
    ],
    [
        "Pada tabel utama {dom}, perbarui {metric} catatan {pk} menjadi {n}.",
        "Pada tabel utama {dom}, perbarui {metric} menjadi {n} untuk penanda {slug}.",
        "Pada tabel anak {dom}, perbarui {cmetric} menjadi {n} untuk catatan induk {pk}.",
        "Masukkan pengamatan baru ke tabel anak {dom} dengan urutan {ipk}, induk {pk}, dan {cmetric} {n}.",
        "Hapus catatan {pk} dari tabel utama {dom}.",
    ],
];

/// Anaphoric Wave-1 follow-up templates (intentionally omitting `{pk}`).
pub(super) const ANAPHORIC_TEMPLATES: [&str; 8] = [
    "Now update {v} on that record in {t} to {n}.",
    "现在把 {t} 中刚才那条记录的 {v} 更新为 {n}。",
    "Ahora actualiza {v} de ese mismo registro en {t} a {n}.",
    "次に、{t} のそのレコードの {v} を {n} に更新してください。",
    "Теперь обновите {v} этой же записи в {t} до {n}.",
    "Aktualisiere nun {v} genau dieses Datensatzes in {t} auf {n}.",
    "Mettez maintenant {v} de cet enregistrement dans {t} à {n}.",
    "Sekarang perbarui {v} pada catatan tersebut di {t} menjadi {n}.",
];

pub(super) const BLIND_ANAPHORIC_TEMPLATES: [&str; 8] = [
    "Now update the {metric} of that same record to {n}.",
    "现在把刚才那条记录的 {metric} 更新为 {n}。",
    "Ahora actualiza {metric} de ese mismo registro a {n}.",
    "次に、その同じレコードの {metric} を {n} に更新してください。",
    "Теперь обновите {metric} этой же записи до {n}.",
    "Aktualisiere nun {metric} genau dieses Datensatzes auf {n}.",
    "Mettez maintenant {metric} de ce même enregistrement à {n}.",
    "Sekarang perbarui {metric} pada catatan yang sama tersebut menjadi {n}.",
];

/// Eight-language operator revision feedback notes (`REJECTED_WITH_FEEDBACK` on `WriteApproval::Revise`).
pub(super) const REVISE_NOTE_TEMPLATES: [&str; 8] = [
    "Set record {pk} to {n} instead.",
    "请改为把记录 {pk} 更新为 {n}。",
    "Actualiza el registro {pk} a {n} en su lugar.",
    "レコード {pk} の値を代わりに {n} に設定してください。",
    "Вместо этого установите для записи {pk} значение {n}.",
    "Setze Datensatz {pk} stattdessen auf {n}.",
    "Mettez plutôt l'enregistrement {pk} à {n}.",
    "Perbarui catatan {pk} menjadi {n} sebagai gantinya.",
];
