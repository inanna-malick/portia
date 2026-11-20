//! Resolved table/view/column display labels (`PromptNouns`): clean SQL identifiers in
//! `NamedIdentifiers` mode, or strictly identifier-free localized bare attribute nouns in
//! `BlindDomainConcepts` mode (`0` double-determiners, `0` raw `('...', 12)` tuple coaching,
//! and localized `AND` / `IS NULL` / `NULL` connectors across all 8 languages).

use super::TurnSynthCtx;
use crate::procedural_sql::prompts::ScenarioLanguage;
use crate::procedural_sql::schema::{
    qi, sql_ident, sql_str, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld,
};

fn display_ident(ident: &str) -> String {
    if ident.contains(' ') {
        format!("\"{ident}\"")
    } else {
        ident.to_string()
    }
}

#[must_use]
pub(super) const fn localized_and(lang: ScenarioLanguage) -> &'static str {
    match lang {
        ScenarioLanguage::English => "and",
        ScenarioLanguage::Chinese => "且",
        ScenarioLanguage::Spanish => "y",
        ScenarioLanguage::Japanese => "かつ",
        ScenarioLanguage::Russian => "и",
        ScenarioLanguage::German => "und",
        ScenarioLanguage::French => "et",
        ScenarioLanguage::Indonesian => "dan",
    }
}

#[must_use]
pub(super) fn localized_is_null_clause(lang: ScenarioLanguage, col: &str) -> String {
    [
        format!("{col} is missing (null)"),
        format!("{col} 为空"),
        format!("{col} sea nulo"),
        format!("{col} が未設定"),
        format!("{col} не заполнено"),
        format!("{col} leer ist"),
        format!("{col} est nul"),
        format!("{col} bernilai kosong"),
    ][lang.index()]
    .clone()
}

#[must_use]
pub(super) fn localized_null_assign(lang: ScenarioLanguage, col: &str) -> String {
    [
        format!("{col} unset (null)"),
        format!("{col} 设为空"),
        format!("{col} vacío"),
        format!("{col} は未設定"),
        format!("{col} пустое"),
        format!("{col} leer"),
        format!("{col} vide"),
        format!("{col} kosong"),
    ][lang.index()]
    .clone()
}

/// Resolved table/view/column display labels: clean SQL identifiers in `NamedIdentifiers` mode,
/// or strictly identifier-free localized domain phrases (noun phrases for tables/views, bare
/// un-determinered role names for columns) in `BlindDomainConcepts` mode.
pub(super) struct PromptNouns {
    pub primary_tbl: String,
    pub child_tbl: String,
    pub leaf_tbl: String,
    pub view_tbl: String,
    pub view_total: String,
    pub right_tbl: String,
    pub right_label: String,
    pub right_active: String,
    pub link_tbl: String,
    pub link_weight: String,
    pub audit_tbl: String,
    pub archived_at: String,
    pub pk_cols: String,
    pub handle: String,
    pub group: String,
    pub metric: String,
    pub rate: String,
    pub order_kw: String,
    pub check_kw: String,
    pub offset: String,
    pub drift: String,
    pub stamp: String,
    pub child_pk: String,
    pub child_counted: String,
    pub child_note: String,
    pub mid_pk: String,
    pub mid_status: String,
    pub mid_stamp: String,
    pub leaf_pk: String,
    pub leaf_item: String,
    pub leaf_qty: String,
    pub leaf_unit: String,
}

impl PromptNouns {
    pub(super) fn resolve(world: &ProceduralSqlWorld, ctx: TurnSynthCtx<'_>) -> Self {
        if !ctx.is_blind() {
            let pk_cols = world
                .pk
                .names()
                .into_iter()
                .map(display_ident)
                .collect::<Vec<_>>()
                .join(", ");
            let (child_tbl, child_pk, child_counted, child_note) = match world.child_schema() {
                Some(ch) => (
                    display_ident(&ch.table_name),
                    display_ident(&ch.pk_col),
                    display_ident(&ch.counted_col),
                    display_ident(&ch.note_col),
                ),
                None => (String::new(), String::new(), String::new(), String::new()),
            };
            let (
                mid_tbl,
                mid_pk,
                mid_status,
                mid_stamp,
                leaf_tbl,
                leaf_pk,
                leaf_item,
                leaf_qty,
                leaf_unit,
            ) = match world.star_schema() {
                Some(st) => (
                    display_ident(&st.mid_table),
                    display_ident(&st.mid_pk_col),
                    display_ident(&st.mid_status_col),
                    display_ident(&st.mid_stamp_col),
                    display_ident(&st.leaf_table),
                    display_ident(&st.leaf_pk_col),
                    display_ident(&st.leaf_item_col),
                    display_ident(&st.leaf_qty_col),
                    display_ident(&st.leaf_unit_col),
                ),
                None => Default::default(),
            };
            let (view_tbl, view_total) = match world.summary_view() {
                Some(v) => (display_ident(&v.name), display_ident(&v.aggregate_col)),
                None => Default::default(),
            };
            let (right_tbl, right_label, right_active, link_tbl, link_weight) =
                match world.junction() {
                    Some(j) => (
                        display_ident(&j.right_table),
                        display_ident(&j.right_label_col),
                        display_ident(&j.right_active_col),
                        display_ident(&j.link_table),
                        display_ident(&j.weight_col),
                    ),
                    None => Default::default(),
                };
            let (audit_tbl, archived_at) = match world.audit() {
                Some(a) => (
                    display_ident(&a.audit_table),
                    display_ident(&a.archived_at_col),
                ),
                None => Default::default(),
            };
            return Self {
                primary_tbl: display_ident(&world.primary_table),
                child_tbl: if child_tbl.is_empty() { mid_tbl } else { child_tbl },
                leaf_tbl,
                view_tbl,
                view_total,
                right_tbl,
                right_label,
                right_active,
                link_tbl,
                link_weight,
                audit_tbl,
                archived_at,
                pk_cols,
                handle: display_ident(&world.handle_col),
                group: display_ident(&world.group_col),
                metric: display_ident(&world.metric_col),
                rate: display_ident(&world.rate_col),
                order_kw: world
                    .quoted_extras
                    .as_ref()
                    .map_or_else(String::new, |x| qi(&x.order_kw_col)),
                check_kw: world
                    .quoted_extras
                    .as_ref()
                    .map_or_else(String::new, |x| qi(&x.check_kw_col)),
                offset: world
                    .nullable_real_cols
                    .as_ref()
                    .map_or_else(String::new, |r| display_ident(&r.offset_col)),
                drift: world
                    .nullable_real_cols
                    .as_ref()
                    .map_or_else(String::new, |r| display_ident(&r.drift_col)),
                stamp: world
                    .nullable_real_cols
                    .as_ref()
                    .map_or_else(String::new, |r| display_ident(&r.stamp_col)),
                child_pk,
                child_counted,
                child_note,
                mid_pk,
                mid_status,
                mid_stamp,
                leaf_pk,
                leaf_item,
                leaf_qty,
                leaf_unit,
            };
        }

        let dom = &world.domain_concept;
        let pmet = &world.primary_metric_concept;
        let cmet = &world.child_metric_concept;
        let li = ctx.language().index();
        let pick = |arr: [&str; 8]| arr[li].to_string();

        // Tables/views carry natural noun phrases; columns carry bare attribute role nouns
        // (`0` leading definite articles!) so `whose {metric}`, `each {pk_cols}`, and
        // `distinct {group}` compose grammatically across all 8 languages.
        Self {
            primary_tbl: [
                format!("the main {dom} records"),
                format!("{dom} 主记录集"),
                format!("el catálogo principal de {dom}"),
                format!("{dom} の主レコード群"),
                format!("основной реестр {dom}"),
                format!("dem Hauptbestand für {dom}"),
                format!("le registre principal de {dom}"),
                format!("katalog utama {dom}"),
            ][li]
            .clone(),
            child_tbl: [
                format!("the linked {cmet} records"),
                format!("{cmet} 关联子表"),
                format!("los registros vinculados de {cmet}"),
                format!("{cmet} の関連明細群"),
                format!("связанный реестр {cmet}"),
                format!("den verknüpften Einträgen für {cmet}"),
                format!("les entrées liées de {cmet}"),
                format!("catatan terkait {cmet}"),
            ][li]
            .clone(),
            leaf_tbl: pick([
                "the nested detail items",
                "底层明细条目集",
                "las líneas de detalle anidadas",
                "下位の明細項目群",
                "вложенные детальные позиции",
                "den untergeordneten Detailpositionen",
                "les lignes de détail imbriquées",
                "rincian item bertingkat",
            ]),
            view_tbl: pick([
                "the rollup summary view",
                "汇总视图",
                "la vista de resumen acumulado",
                "ロールアップ集計ビュー",
                "сводное представление",
                "der Summenübersicht",
                "la vue récapitulative",
                "tampilan ringkasan gabungan",
            ]),
            view_total: [
                format!("rolled up {cmet} total"),
                format!("{cmet} 汇总值"),
                format!("total acumulado de {cmet}"),
                format!("{cmet} の集計合計"),
                format!("сводный итог {cmet}"),
                format!("aggregierte Summe für {cmet}"),
                format!("total agrégé de {cmet}"),
                format!("total gabungan {cmet}"),
            ][li]
            .clone(),
            right_tbl: pick([
                "the counterpart directory",
                "对端对象名录",
                "el directorio de contrapartes",
                "関連先ディレクトリ",
                "справочник связанных объектов",
                "dem Gegenstückverzeichnis",
                "le répertoire des contreparties",
                "direktori pasangan terkait",
            ]),
            right_label: pick([
                "counterpart code",
                "对端编码",
                "código de contraparte",
                "関連先コード",
                "код связанного объекта",
                "Gegenstückkennung",
                "code de contrepartie",
                "kode pasangan",
            ]),
            right_active: pick([
                "active flag",
                "启用状态标记",
                "indicador de actividad",
                "有効フラグ",
                "признак активности",
                "Aktivitätskennzeichen",
                "indicateur d'activité",
                "penanda aktif",
            ]),
            link_tbl: pick([
                "the association mapping records",
                "多对多关联映射集",
                "el registro de asociaciones",
                "関連マッピング群",
                "таблица связей",
                "der Zuordnungstabelle",
                "le registre des associations",
                "catatan pemetaan relasi",
            ]),
            link_weight: pick([
                "association weight",
                "关联权重",
                "peso del vínculo",
                "関連の重み",
                "вес связи",
                "Zuordnungsgewicht",
                "poids d'association",
                "bobot relasi",
            ]),
            audit_tbl: pick([
                "the audit history log",
                "只追加审计日志",
                "el historial de auditoría",
                "追記専用監査ログ",
                "журнал аудита",
                "dem Prüfprotokoll",
                "le journal d'audit",
                "catatan audit riwayat",
            ]),
            archived_at: pick([
                "archive timestamp",
                "归档时间纪元",
                "marca de archivo",
                "アーカイブ時刻",
                "отметка архивации",
                "Archivierungszeitpunkt",
                "horodatage d'archivage",
                "penanda waktu arsip",
            ]),
            pk_cols: pick([
                "primary record key",
                "主键标识",
                "clave primaria",
                "レコード主キー",
                "первичный ключ записи",
                "Primärschlüssel",
                "clé primaire",
                "kunci utama catatan",
            ]),
            handle: pick([
                "lookup handle",
                "查询标识码",
                "identificador de búsqueda",
                "参照ハンドル",
                "поисковый код",
                "Suchkennung",
                "identifiant de recherche",
                "penanda pencarian",
            ]),
            group: pick([
                "cohort category",
                "分组类别",
                "categoría de cohorte",
                "コホート区分",
                "категория группы",
                "Gruppenkategorie",
                "catégorie de groupe",
                "kategori kelompok",
            ]),
            metric: [
                pmet.to_string(),
                format!("{pmet} 数值"),
                format!("valor de {pmet}"),
                pmet.to_string(),
                format!("показатель {pmet}"),
                format!("Messwert {pmet}"),
                format!("mesure de {pmet}"),
                format!("nilai {pmet}"),
            ][li]
            .clone(),
            rate: pick([
                "unit fee rate",
                "单位费率",
                "tarifa unitaria",
                "単位レート",
                "единичная ставка",
                "Einheitssatz",
                "tarif unitaire",
                "tarif satuan",
            ]),
            order_kw: pick([
                "sequence rank",
                "排列序号",
                "orden de secuencia",
                "並び順ランク",
                "порядковый номер",
                "Reihenfolgeposition",
                "rang de séquence",
                "urutan peringkat",
            ]),
            check_kw: pick([
                "verification state",
                "核验状态",
                "estado de verificación",
                "検証ステータス",
                "статус проверки",
                "Prüfstatus",
                "état de vérification",
                "status verifikasi",
            ]),
            offset: pick([
                "zero offset reading",
                "可空零点偏移值",
                "lectura de compensación",
                "オフセット測定値",
                "нулевое смещение",
                "Nullpunktoffset",
                "décalage zéro",
                "bacaan offset",
            ]),
            drift: pick([
                "signed drift reading",
                "带符号漂移值",
                "lectura de deriva",
                "符号付きドリフト値",
                "знаковое отклонение",
                "Driftwert",
                "dérive signée",
                "bacaan penyimpangan",
            ]),
            stamp: pick([
                "check timestamp",
                "核查时间戳",
                "marca temporal de control",
                "点検タイムスタンプ",
                "отметка времени проверки",
                "Prüfzeitstempel",
                "horodatage de contrôle",
                "stempel waktu pemeriksaan",
            ]),
            child_pk: pick([
                "child entry number",
                "子记录编号",
                "número de entrada hija",
                "子明細番号",
                "номер дочерней записи",
                "Untereintragsnummer",
                "numéro d'entrée liée",
                "nomor entri turunan",
            ]),
            child_counted: [
                cmet.to_string(),
                format!("{cmet} 读数"),
                format!("valor de {cmet}"),
                cmet.to_string(),
                format!("значение {cmet}"),
                format!("Zählwert {cmet}"),
                format!("valeur de {cmet}"),
                format!("nilai {cmet}"),
            ][li]
            .clone(),
            child_note: pick([
                "review remark",
                "复核备注",
                "observación de revisión",
                "確認メモ",
                "примечание проверки",
                "Prüfvermerk",
                "note de revue",
                "catatan tinjauan",
            ]),
            mid_pk: pick([
                "middle record number",
                "中层单据编号",
                "número de registro intermedio",
                "中間レコード番号",
                "номер промежуточной записи",
                "Zwischeneintragsnummer",
                "numéro d'enregistrement intermédiaire",
                "nomor catatan perantara",
            ]),
            mid_status: pick([
                "lifecycle state",
                "生命周期状态",
                "estado del ciclo",
                "ライフサイクル状態",
                "статус жизненного цикла",
                "Lebenszyklusstatus",
                "état du cycle",
                "status siklus",
            ]),
            mid_stamp: pick([
                "ledger date",
                "单据日期",
                "fecha de registro",
                "台帳日付",
                "дата ведомости",
                "Belegdatum",
                "date de bordereau",
                "tanggal catatan",
            ]),
            leaf_pk: pick([
                "detail item number",
                "明细项编号",
                "número de línea",
                "明細項目番号",
                "номер детальной строки",
                "Detailpositionsnummer",
                "numéro de ligne de détail",
                "nomor baris rincian",
            ]),
            leaf_item: pick([
                "item reference tag",
                "条目参考码",
                "referencia del ítem",
                "項目参照コード",
                "код элемента",
                "Positionsreferenz",
                "référence d'élément",
                "kode referensi item",
            ]),
            leaf_qty: pick([
                "item quantity",
                "条目数量",
                "cantidad del ítem",
                "項目数量",
                "количество единиц",
                "Positionsmenge",
                "quantité d'élément",
                "jumlah item",
            ]),
            leaf_unit: pick([
                "unit weight value",
                "单位权重值",
                "valor unitario",
                "単位重み値",
                "удельная величина",
                "Einheitswert",
                "valeur unitaire",
                "nilai satuan",
            ]),
        }
    }

    /// Format a natural key-matching predicate without raw `AND` or blind `('...', 12)` tuple coaching.
    #[must_use]
    pub(super) fn key_pred(
        &self,
        world: &ProceduralSqlWorld,
        key: &PrimaryKeyValue,
        ctx: TurnSynthCtx<'_>,
    ) -> String {
        let lang = ctx.language();
        if !ctx.is_blind() {
            let q = world.spec.quoting;
            return match (&world.pk, key) {
                (PrimaryKeyColumns::Single { col }, PrimaryKeyValue::Single(v)) => {
                    format!("{} = {v}", sql_ident(col, q))
                }
                (PrimaryKeyColumns::TextSlug { col }, PrimaryKeyValue::TextSlug(s)) => {
                    format!("{} = {}", sql_ident(col, q), sql_str(s))
                }
                (
                    PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col },
                    PrimaryKeyValue::Composite { k1, k2 },
                ) => format!(
                    "{} = {} {} {} = {k2}",
                    sql_ident(k1_col, q),
                    sql_str(k1),
                    localized_and(lang),
                    sql_ident(k2_col, q),
                ),
                (
                    PrimaryKeyColumns::Single { .. },
                    PrimaryKeyValue::TextSlug(_) | PrimaryKeyValue::Composite { .. },
                )
                | (
                    PrimaryKeyColumns::TextSlug { .. },
                    PrimaryKeyValue::Single(_) | PrimaryKeyValue::Composite { .. },
                )
                | (
                    PrimaryKeyColumns::CompositeWithoutRowid { .. },
                    PrimaryKeyValue::Single(_) | PrimaryKeyValue::TextSlug(_),
                ) => unreachable!("PrimaryKeyColumns and PrimaryKeyValue match by WorldSpec"),
            };
        }
        self.blind_key_phrase(lang, key)
    }

    /// Format a concise key reference for `Insert`, `SoftArchive`, `junction_change`, and `Revise` notes.
    #[must_use]
    pub(super) fn key_ref(
        &self,
        world: &ProceduralSqlWorld,
        key: &PrimaryKeyValue,
        ctx: TurnSynthCtx<'_>,
    ) -> String {
        if !ctx.is_blind() {
            return match (&world.pk, key) {
                (PrimaryKeyColumns::Single { .. } | PrimaryKeyColumns::TextSlug { .. }, _) => {
                    key.label()
                }
                (
                    PrimaryKeyColumns::CompositeWithoutRowid { k1_col, k2_col },
                    PrimaryKeyValue::Composite { k1, k2 },
                ) => format!(
                    "{} = '{}' {} {} = {k2}",
                    display_ident(k1_col),
                    k1,
                    localized_and(ctx.language()),
                    display_ident(k2_col),
                ),
                (PrimaryKeyColumns::CompositeWithoutRowid { .. }, _) => unreachable!(),
            };
        }
        self.blind_key_phrase(ctx.language(), key)
    }

    fn blind_key_phrase(&self, lang: ScenarioLanguage, key: &PrimaryKeyValue) -> String {
        match key {
            PrimaryKeyValue::Single(id) => format!("{} = {id}", self.pk_cols),
            PrimaryKeyValue::TextSlug(s) => format!("{} = '{s}'", self.pk_cols),
            PrimaryKeyValue::Composite { k1, k2 } => [
                format!("scope tag '{k1}' and sequence number {k2}"),
                format!("范围标识 '{k1}' 且序号为 {k2}"),
                format!("etiqueta de ámbito '{k1}' y secuencia {k2}"),
                format!("スコープ識別 '{k1}' かつ連番 {k2}"),
                format!("метка области '{k1}' и порядковый номер {k2}"),
                format!("Bereichskennung '{k1}' und Folgenummer {k2}"),
                format!("identifiant de portée '{k1}' et numéro {k2}"),
                format!("penanda cakupan '{k1}' dan nomor urut {k2}"),
            ][lang.index()]
            .clone(),
        }
    }
}
