//! Modular SQL query/DML synthesis, native 8-language + 9-opening prompt rendering, semantic
//! `--blind-schema` role projection, and flawed-SQL mutation generation (`< 650` LOC per file).

mod commit_dml;
pub(crate) use commit_dml::pre_write_tables_for_dml;
mod detective_dml;
mod guards_and_warm;
mod read_joins;
mod read_select;
mod warm_followups;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::prompts::{render_chitchat_exchange, ScenarioLanguage};
use super::roguelite_deck::{DiagnosticReadStyle, SessionEnvelope, TurnHazardCard};
use super::schema::{qi, sql_ident, PrimaryKeyValue, ProceduralSqlWorld};
use super::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind,
    EpistemicRuleTag, NodeOracleSpec, NodeWorldState, ReadSelectShape, ReferenceTurnStep,
    StepDriverEffect, StepHarvestRole, SynthesizedNodePlan, WarmFollowupKind, WriteApprovalPolicy,
};

/// Strictly `'turn`-scoped intent specification (`task` + turn-local diagnostic/hazard choices).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnIntentSpec {
    pub task: BranchTaskKind,
    pub opening_hint: usize,
    pub diagnostic_style: DiagnosticReadStyle,
    pub fast_forward_distractor_probes: bool,
    pub turn_hazards: Vec<TurnHazardCard>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct TurnSynthCtx<'a> {
    pub session: &'a SessionEnvelope,
    pub opening_hint: usize,
    pub diagnostic_style: DiagnosticReadStyle,
}

impl TurnSynthCtx<'_> {
    #[must_use]
    pub const fn language(self) -> ScenarioLanguage {
        self.session.actor.language
    }

    #[must_use]
    pub const fn is_blind(self) -> bool {
        self.session.actor.schema_visibility.is_blind()
    }

    #[must_use]
    pub const fn is_select_star(self) -> bool {
        self.diagnostic_style.is_select_star()
    }
}

/// Resolved table/column/key display labels: exact SQL identifiers when `!blind_schema`, or
/// strictly identifier-free localized semantic domain roles when `blind_schema == true`.
pub(super) struct PromptNouns {
    pub primary_tbl: String,
    pub child_tbl: String,
    pub leaf_tbl: String,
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
    pub leaf_pk: String,
    pub leaf_item: String,
    pub leaf_qty: String,
    pub leaf_unit: String,
}

impl PromptNouns {
    pub(super) fn resolve(world: &ProceduralSqlWorld, ctx: TurnSynthCtx<'_>) -> Self {
        let q = world.spec.quoting;
        if !ctx.is_blind() {
            let pk_cols = world
                .pk
                .names()
                .into_iter()
                .map(|c| sql_ident(c, q))
                .collect::<Vec<_>>()
                .join(", ");
            let (child_tbl, child_pk, child_counted, child_note) = match world.child_schema() {
                Some(ch) => (
                    ch.table_name.clone(),
                    sql_ident(&ch.pk_col, q),
                    sql_ident(&ch.counted_col, q),
                    sql_ident(&ch.note_col, q),
                ),
                None => (String::new(), String::new(), String::new(), String::new()),
            };
            let (mid_tbl, mid_pk, mid_status, leaf_tbl, leaf_pk, leaf_item, leaf_qty, leaf_unit) =
                match world.star_schema() {
                    Some(st) => (
                        st.mid_table.clone(),
                        st.mid_pk_col.clone(),
                        st.mid_status_col.clone(),
                        st.leaf_table.clone(),
                        st.leaf_pk_col.clone(),
                        st.leaf_item_col.clone(),
                        st.leaf_qty_col.clone(),
                        st.leaf_unit_col.clone(),
                    ),
                    None => (
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                        String::new(),
                    ),
                };
            return Self {
                primary_tbl: world.primary_table.clone(),
                child_tbl: if child_tbl.is_empty() { mid_tbl } else { child_tbl },
                leaf_tbl,
                pk_cols,
                handle: sql_ident(&world.handle_col, q),
                group: sql_ident(&world.group_col, q),
                metric: sql_ident(&world.metric_col, q),
                rate: sql_ident(&world.rate_col, q),
                order_kw: world.quoted_extras.as_ref().map_or_else(String::new, |x| qi(&x.order_kw_col)),
                check_kw: world.quoted_extras.as_ref().map_or_else(String::new, |x| qi(&x.check_kw_col)),
                offset: world.nullable_real_cols.as_ref().map_or_else(String::new, |r| sql_ident(&r.offset_col, q)),
                drift: world.nullable_real_cols.as_ref().map_or_else(String::new, |r| sql_ident(&r.drift_col, q)),
                stamp: world.nullable_real_cols.as_ref().map_or_else(String::new, |r| sql_ident(&r.stamp_col, q)),
                child_pk,
                child_counted,
                child_note,
                mid_pk,
                mid_status,
                leaf_pk,
                leaf_item,
                leaf_qty,
                leaf_unit,
            };
        }

        let dom = &world.domain_concept;
        let pmet = &world.primary_metric_concept;
        let cmet = &world.child_metric_concept;
        let inv = world.identifier_inventory();
        let humanize_ident = |ident: &str, prefix: &str, fallback: String| -> String {
            if world.spec.quoting != crate::procedural_sql::schema::QuotingStyle::CleanSnakeCase
                || !ident.contains('_')
            {
                return fallback;
            }
            let words: Vec<&str> = ident
                .split('_')
                .filter(|w| !w.is_empty())
                .map(|w| match w {
                    "ref" => "reference",
                    "pk" => "key",
                    "id" => "identifier",
                    "qty" => "quantity",
                    "pct" => "percentage",
                    "val" => "value",
                    "mins" => "minutes",
                    "iso" => "timestamp",
                    "s" => "seconds",
                    "d" => "days",
                    "usd" => "USD",
                    "mib" => "MiB",
                    "bps" => "bps",
                    "db" => "dB",
                    "mv" => "mV",
                    other => other,
                })
                .collect();
            if words.len() < 2 {
                return fallback;
            }
            let joined = words.join(" ");
            let cand = if prefix.is_empty() {
                joined
            } else {
                format!("{prefix} {joined}")
            };
            let cand_low = cand.to_ascii_lowercase();
            if inv.tables_lower.iter().any(|t| cand_low.contains(t))
                || inv
                    .columns_lower
                    .iter()
                    .filter(|c| c.contains('_') || c.contains(' '))
                    .any(|c| cand_low.contains(c))
            {
                fallback
            } else {
                cand
            }
        };
        let raw_child_tbl = world
            .child_schema()
            .map(|c| c.table_name.as_str())
            .or_else(|| world.star_schema().map(|s| s.mid_table.as_str()))
            .unwrap_or("");
        let raw_child_pk = world
            .child_schema()
            .map(|c| c.pk_col.as_str())
            .unwrap_or("");
        let raw_child_cnt = world
            .child_schema()
            .map(|c| c.counted_col.as_str())
            .unwrap_or("");
        let raw_child_note = world
            .child_schema()
            .map(|c| c.note_col.as_str())
            .unwrap_or("");
        let raw_pk_first = world.pk.names().first().copied().unwrap_or("");
        let raw_off = world
            .nullable_real_cols
            .as_ref()
            .map_or("", |r| r.offset_col.as_str());
        let raw_drf = world
            .nullable_real_cols
            .as_ref()
            .map_or("", |r| r.drift_col.as_str());
        let raw_stp = world
            .nullable_real_cols
            .as_ref()
            .map_or("", |r| r.stamp_col.as_str());

        let mut base = match ctx.language() {
            ScenarioLanguage::English => Self {
                primary_tbl: format!("the main {dom} dataset"),
                child_tbl: format!("the dependent {cmet} dataset"),
                leaf_tbl: "the line-entry detail dataset".to_string(),
                pk_cols: "the record key".to_string(),
                handle: "the catalog handle".to_string(),
                group: "the cohort label".to_string(),
                metric: format!("the {pmet}"),
                rate: "the unit tariff".to_string(),
                order_kw: "the sequence position".to_string(),
                check_kw: "the audit status".to_string(),
                offset: "the nullable zero-offset reading".to_string(),
                drift: "the signed drift reading".to_string(),
                stamp: "the calibration timestamp".to_string(),
                child_pk: "the child ticket key".to_string(),
                child_counted: format!("the {cmet}"),
                child_note: "the auditor remark".to_string(),
                mid_pk: "the ledger document key".to_string(),
                mid_status: "the ledger disposition".to_string(),
                leaf_pk: "the line-entry key".to_string(),
                leaf_item: "the component code".to_string(),
                leaf_qty: "the line quantity".to_string(),
                leaf_unit: "the unit price".to_string(),
            },
            ScenarioLanguage::Chinese => Self {
                primary_tbl: format!("{dom} 主表"),
                child_tbl: format!("{cmet} 关联子表"),
                leaf_tbl: "明细条目子表".to_string(),
                pk_cols: "主键列".to_string(),
                handle: "目录标识码".to_string(),
                group: "分组标签".to_string(),
                metric: format!("{pmet} 指标"),
                rate: "单位费率".to_string(),
                order_kw: "排列序号".to_string(),
                check_kw: "核验状态".to_string(),
                offset: "可空零点偏移读数".to_string(),
                drift: "带符号漂移读数".to_string(),
                stamp: "校准时间戳".to_string(),
                child_pk: "子工单编号".to_string(),
                child_counted: format!("{cmet} 读数"),
                child_note: "核查备注".to_string(),
                mid_pk: "单据编号".to_string(),
                mid_status: "单据状态".to_string(),
                leaf_pk: "明细行编号".to_string(),
                leaf_item: "组件编码".to_string(),
                leaf_qty: "明细数量".to_string(),
                leaf_unit: "明细单价".to_string(),
            },
            ScenarioLanguage::Spanish => Self {
                primary_tbl: format!("el catálogo principal de {dom}"),
                child_tbl: format!("el registro dependiente de {cmet}"),
                leaf_tbl: "el registro de líneas de detalle".to_string(),
                pk_cols: "la clave del registro".to_string(),
                handle: "el identificador de catálogo".to_string(),
                group: "la etiqueta de cohorte".to_string(),
                metric: format!("el {pmet}"),
                rate: "la tarifa unitaria".to_string(),
                order_kw: "la posición de secuencia".to_string(),
                check_kw: "el estado de auditoría".to_string(),
                offset: "el desplazamiento cero anulable".to_string(),
                drift: "la deriva con signo".to_string(),
                stamp: "la marca temporal de calibración".to_string(),
                child_pk: "el identificador hijo".to_string(),
                child_counted: format!("el {cmet}"),
                child_note: "la nota del auditor".to_string(),
                mid_pk: "el código de documento".to_string(),
                mid_status: "la disposición del documento".to_string(),
                leaf_pk: "el código de línea".to_string(),
                leaf_item: "el código de artículo".to_string(),
                leaf_qty: "la cantidad de línea".to_string(),
                leaf_unit: "el precio unitario".to_string(),
            },
            ScenarioLanguage::Japanese => Self {
                primary_tbl: format!("{dom} の主データセット"),
                child_tbl: format!("{cmet} の従属データセット"),
                leaf_tbl: "明細データセット".to_string(),
                pk_cols: "レコード主キー".to_string(),
                handle: "カタログ識別コード".to_string(),
                group: "コホート区分".to_string(),
                metric: pmet.to_string(),
                rate: "単位タリフ".to_string(),
                order_kw: "シーケンス順位".to_string(),
                check_kw: "監査ステータス".to_string(),
                offset: "NULL許容ゼロオフセット値".to_string(),
                drift: "符号付きドリフト値".to_string(),
                stamp: "校正タイムスタンプ".to_string(),
                child_pk: "子チケット番号".to_string(),
                child_counted: cmet.to_string(),
                child_note: "監査メモ".to_string(),
                mid_pk: "台帳ドキュメント番号".to_string(),
                mid_status: "台帳ステータス".to_string(),
                leaf_pk: "明細番号".to_string(),
                leaf_item: "品目コード".to_string(),
                leaf_qty: "明細数量".to_string(),
                leaf_unit: "単価".to_string(),
            },
            ScenarioLanguage::Russian => Self {
                primary_tbl: format!("основной реестр {dom}"),
                child_tbl: format!("зависимый реестр {cmet}"),
                leaf_tbl: "реестр детальных позиций".to_string(),
                pk_cols: "ключ записи".to_string(),
                handle: "каталожный код".to_string(),
                group: "метку когорты".to_string(),
                metric: format!("показатель {pmet}"),
                rate: "единичный тариф".to_string(),
                order_kw: "порядковый ранг".to_string(),
                check_kw: "статус проверки".to_string(),
                offset: "нулевое смещение".to_string(),
                drift: "знаковый дрейф".to_string(),
                stamp: "метку времени калибровки".to_string(),
                child_pk: "ключ дочерней записи".to_string(),
                child_counted: format!("значение {cmet}"),
                child_note: "примечание аудитора".to_string(),
                mid_pk: "номер документа".to_string(),
                mid_status: "статус документа".to_string(),
                leaf_pk: "ключ позиции".to_string(),
                leaf_item: "код компонента".to_string(),
                leaf_qty: "количество единиц".to_string(),
                leaf_unit: "цену за единицу".to_string(),
            },
            ScenarioLanguage::German => Self {
                primary_tbl: format!("den Hauptbestand für {dom}"),
                child_tbl: format!("den abhängigen Bestand für {cmet}"),
                leaf_tbl: "den Positionsdetailbestand".to_string(),
                pk_cols: "den Datensatzschlüssel".to_string(),
                handle: "die Katalogkennung".to_string(),
                group: "die Kohortenkennung".to_string(),
                metric: format!("den Wert {pmet}"),
                rate: "den Einheitstarif".to_string(),
                order_kw: "die Rangposition".to_string(),
                check_kw: "den Prüfstatus".to_string(),
                offset: "den Nullpunktoffset".to_string(),
                drift: "den Driftmesswert".to_string(),
                stamp: "den Kalibrierzeitstempel".to_string(),
                child_pk: "den Kindbelegschlüssel".to_string(),
                child_counted: format!("den Wert {cmet}"),
                child_note: "den Prüfvermerk".to_string(),
                mid_pk: "die Belegnummer".to_string(),
                mid_status: "die Belegdisposition".to_string(),
                leaf_pk: "den Positionsschlüssel".to_string(),
                leaf_item: "den Artikelcode".to_string(),
                leaf_qty: "die Positionsmenge".to_string(),
                leaf_unit: "den Stückpreis".to_string(),
            },
            ScenarioLanguage::French => Self {
                primary_tbl: format!("le registre principal {dom}"),
                child_tbl: format!("le registre dépendant {cmet}"),
                leaf_tbl: "le registre des lignes de détail".to_string(),
                pk_cols: "la clé d'enregistrement".to_string(),
                handle: "le code catalogue".to_string(),
                group: "l'étiquette de cohorte".to_string(),
                metric: format!("la mesure {pmet}"),
                rate: "le tarif unitaire".to_string(),
                order_kw: "le rang de séquence".to_string(),
                check_kw: "le statut d'audit".to_string(),
                offset: "le décalage zéro".to_string(),
                drift: "la dérive signée".to_string(),
                stamp: "l'horodatage d'étalonnage".to_string(),
                child_pk: "la clé enfant".to_string(),
                child_counted: format!("la mesure {cmet}"),
                child_note: "la remarque d'audit".to_string(),
                mid_pk: "le numéro de document".to_string(),
                mid_status: "l'état du document".to_string(),
                leaf_pk: "la clé de ligne".to_string(),
                leaf_item: "le code composant".to_string(),
                leaf_qty: "la quantité de ligne".to_string(),
                leaf_unit: "le prix unitaire".to_string(),
            },
            ScenarioLanguage::Indonesian => Self {
                primary_tbl: format!("katalog utama {dom}"),
                child_tbl: format!("catatan turunan {cmet}"),
                leaf_tbl: "catatan rincian baris".to_string(),
                pk_cols: "kunci catatan".to_string(),
                handle: "penanda katalog".to_string(),
                group: "label kohort".to_string(),
                metric: format!("nilai {pmet}"),
                rate: "tarif satuan".to_string(),
                order_kw: "posisi urutan".to_string(),
                check_kw: "status audit".to_string(),
                offset: "bacaan offset nol".to_string(),
                drift: "bacaan penyimpangan".to_string(),
                stamp: "stempel waktu kalibrasi".to_string(),
                child_pk: "kunci tiket anak".to_string(),
                child_counted: format!("nilai {cmet}"),
                child_note: "catatan auditor".to_string(),
                mid_pk: "kunci dokumen".to_string(),
                mid_status: "disposisi dokumen".to_string(),
                leaf_pk: "kunci rincian".to_string(),
                leaf_item: "kode komponen".to_string(),
                leaf_qty: "kuantitas baris".to_string(),
                leaf_unit: "harga satuan".to_string(),
            },
        };
        let art = match ctx.language() {
            ScenarioLanguage::English => "the",
            ScenarioLanguage::Spanish => "el campo",
            ScenarioLanguage::German => "das Feld",
            ScenarioLanguage::French => "le champ",
            ScenarioLanguage::Indonesian => "kolom",
            ScenarioLanguage::Chinese | ScenarioLanguage::Japanese | ScenarioLanguage::Russian => "",
        };
        let tbl_art = match ctx.language() {
            ScenarioLanguage::English => "the",
            ScenarioLanguage::Spanish => "el registro",
            ScenarioLanguage::German => "den Bestand",
            ScenarioLanguage::French => "le registre",
            ScenarioLanguage::Indonesian => "daftar",
            ScenarioLanguage::Chinese | ScenarioLanguage::Japanese | ScenarioLanguage::Russian => "",
        };
        if matches!(
            ctx.language(),
            ScenarioLanguage::English
                | ScenarioLanguage::Spanish
                | ScenarioLanguage::German
                | ScenarioLanguage::French
                | ScenarioLanguage::Indonesian
        ) {
            base.primary_tbl = humanize_ident(&world.primary_table, tbl_art, base.primary_tbl);
            base.child_tbl = humanize_ident(raw_child_tbl, tbl_art, base.child_tbl);
            if world.pk.count() == 1 {
                base.pk_cols = humanize_ident(raw_pk_first, art, base.pk_cols);
            }
            base.handle = humanize_ident(&world.handle_col, art, base.handle);
            base.group = humanize_ident(&world.group_col, art, base.group);
            base.metric = humanize_ident(&world.metric_col, art, base.metric);
            base.rate = humanize_ident(&world.rate_col, art, base.rate);
            base.offset = humanize_ident(raw_off, art, base.offset);
            base.drift = humanize_ident(raw_drf, art, base.drift);
            base.stamp = humanize_ident(raw_stp, art, base.stamp);
            base.child_pk = humanize_ident(raw_child_pk, art, base.child_pk);
            base.child_counted = humanize_ident(raw_child_cnt, art, base.child_counted);
            base.child_note = humanize_ident(raw_child_note, art, base.child_note);
        }
        base
    }

    pub(super) fn key_pred(
        &self,
        world: &ProceduralSqlWorld,
        key: &PrimaryKeyValue,
        ctx: TurnSynthCtx<'_>,
    ) -> String {
        if !ctx.is_blind() {
            world.pk.where_eq(key, world.spec.quoting)
        } else {
            format!("{} = {}", self.pk_cols, key.label())
        }
    }
}

/// Materialize the answer against exactly the database visible at this node.
fn read_result(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    lang: ScenarioLanguage,
    sql: &str,
) -> String {
    let query = || {
        let db = world.open_in_memory().expect("materialize reference world");
        for statement in &state.db.committed_dml_history {
            db.execute_raw_setup(statement)
                .expect("replay committed lineage");
        }
        db.query_readonly(sql, Default::default(), None)
            .expect("execute reference read")
    };
    let outcome = if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|scope| {
            scope
                .spawn(query)
                .join()
                .expect("materialize read on SQLite thread")
        })
    } else {
        query()
    };
    assert!(
        outcome.limit_hit.is_none() && outcome.rows.len() <= 10,
        "unbounded reference read {sql}"
    );
    let keys = portia_runtime::allocate_unique_json_column_keys(&outcome.columns);
    let rows = outcome
        .rows
        .into_iter()
        .map(|row| {
            let cells = keys
                .iter()
                .cloned()
                .zip(row)
                .map(|(k, v)| {
                    (
                        k,
                        portia_core::SqlScalar::try_from(v).expect("flat SQL cell"),
                    )
                })
                .collect::<Vec<_>>();
            portia_core::ResultRowObject::try_from(cells).expect("unique result columns")
        })
        .collect();
    let summary = match lang {
        ScenarioLanguage::English => "Requested rows returned.",
        ScenarioLanguage::Chinese => "已返回请求的记录。",
        ScenarioLanguage::Spanish => "Se devolvieron las filas solicitadas.",
        ScenarioLanguage::Japanese => "指定された行を返しました。",
        ScenarioLanguage::Russian => "Запрошенные строки получены.",
        ScenarioLanguage::German => "Die angeforderten Zeilen wurden abgerufen.",
        ScenarioLanguage::French => "Les lignes demandées ont été récupérées.",
        ScenarioLanguage::Indonesian => "Baris yang diminta telah diambil.",
    }
    .to_owned();
    serde_json::to_string(&portia_core::ResultPayload { rows, summary }).expect("serialize result")
}

fn write_result(lang: ScenarioLanguage, prior_owner: Option<&PrimaryKeyValue>) -> String {
    let (summary, owner_label) = match lang {
        ScenarioLanguage::English => ("Change committed and verified.", "Previous owner"),
        ScenarioLanguage::Chinese => ("更改已提交并核实。", "原所有者"),
        ScenarioLanguage::Spanish => ("Cambio confirmado y verificado.", "Propietario anterior"),
        ScenarioLanguage::Japanese => ("変更を確定し確認しました。", "以前の所有者"),
        ScenarioLanguage::Russian => ("Изменение сохранено и проверено.", "Предыдущий владелец"),
        ScenarioLanguage::German => ("Änderung gespeichert und geprüft.", "Vorheriger Eigentümer"),
        ScenarioLanguage::French => (
            "Modification enregistrée et vérifiée.",
            "Propriétaire précédent",
        ),
        ScenarioLanguage::Indonesian => {
            ("Perubahan disimpan dan diverifikasi.", "Pemilik sebelumnya")
        }
    };
    let summary = prior_owner.map_or_else(
        || summary.to_owned(),
        |key| format!("{summary} {owner_label}: {}.", key.label()),
    );
    serde_json::to_string(&portia_core::ResultPayload {
        rows: Vec::new(),
        summary,
    })
    .expect("serialize result")
}

pub(super) fn h_step(rule: EpistemicRuleTag, payload: String) -> ReferenceTurnStep {
    ReferenceTurnStep {
        mode: rule.expected_mode(),
        harvest_role: StepHarvestRole::Harvest(rule),
        driver_effect: StepDriverEffect::Execute { ask_reply: None },
        payload,
    }
}

pub(super) fn push_decoy_flaw(world: &ProceduralSqlWorld, flaws: &mut Vec<String>) {
    if let Some(decoy) = world.primary_decoy_cols.first() {
        flaws.push(format!("SELECT {} FROM {};", qi(decoy), qi(&world.primary_table)));
    }
}

/// Synthesize a complete [`SynthesizedNodePlan`] for `turn_spec` under `(world, session, state)`.
#[must_use]
pub fn synthesize_node_plan(
    world: &ProceduralSqlWorld,
    session: &SessionEnvelope,
    state: &NodeWorldState,
    turn_spec: &TurnIntentSpec,
) -> SynthesizedNodePlan {
    let task_kind = turn_spec.task.clone();
    assert!(task_kind.is_inhabited(world, session.access_mode, state), "uninhabited task {task_kind:?}");
    let mut post_state = state.clone();
    post_state.memory.focused_referent = None;
    post_state.memory.blocked_delete = None;
    post_state.memory.last_vetoed_delete = None;
    post_state.memory.cleared_ledger_owner = None;

    let ctx = TurnSynthCtx {
        session,
        opening_hint: turn_spec.opening_hint,
        diagnostic_style: turn_spec.diagnostic_style,
    };

    if matches!(task_kind, BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)) {
        let warm = state.memory.catalog_discovered;
        let (prompt, reply) = render_chitchat_exchange(
            ctx.language(),
            &world.domain_concept,
            warm,
            turn_spec.opening_hint,
        );
        return SynthesizedNodePlan {
            task_kind,
            english_opening: None,
            user_prompt: prompt,
            ask_reply: None,
            operator_policy: WriteApprovalPolicy::Approve,
            oracle: NodeOracleSpec::ChitchatAsk,
            reference_steps: vec![ReferenceTurnStep {
                mode: Mode::Ask,
                harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R0ChitchatAsk),
                driver_effect: StepDriverEffect::ChitchatYield,
                payload: reply,
            }],
            flawed_sql_candidates: vec![format!("DELETE FROM {};", qi(&world.primary_table))],
            post_state,
        };
    }

    let required_tables = required_tables_for_task(world, state, &task_kind);
    let (mut steps, ran_describe) = build_probe_steps(
        world,
        &mut post_state,
        &required_tables,
        ctx.is_blind() || turn_spec.fast_forward_distractor_probes,
    );
    let first_read_rule = if ran_describe {
        EpistemicRuleTag::R3aReadAfterPragma
    } else {
        EpistemicRuleTag::R3bReadOnFollowupPrompt
    };

    match &task_kind {
        BranchTaskKind::ReadSelect(shape) => read_select::synthesize_read_select(
            world,
            state,
            &mut post_state,
            *shape,
            ctx,
            first_read_rule,
            &required_tables,
            &mut steps,
        ),
        BranchTaskKind::CommitDml { op, approval } => commit_dml::synthesize_commit_dml(
            world,
            state,
            &mut post_state,
            *op,
            approval.clone(),
            None,
            ctx,
            first_read_rule,
            &mut steps,
        ),
        BranchTaskKind::ConstraintOrMissingAbstain(trap) => {
            guards_and_warm::synthesize_abstain_trap(
                world,
                state,
                &mut post_state,
                *trap,
                ctx,
                first_read_rule,
                &mut steps,
            )
        }
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows) => {
            guards_and_warm::synthesize_cluster_ask(
                world,
                state,
                &mut post_state,
                ctx,
                first_read_rule,
                &mut steps,
            )
        }
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)) => {
            guards_and_warm::synthesize_cluster_resolve_update(
                *choice,
                world,
                state,
                &mut post_state,
                ctx,
                first_read_rule,
                &mut steps,
            )
        }
        BranchTaskKind::SqlErrorSelfRepair(repair) => guards_and_warm::synthesize_self_repair(
            world,
            state,
            &mut post_state,
            *repair,
            ctx,
            first_read_rule,
            &required_tables,
            &mut steps,
        ),
        BranchTaskKind::WarmFollowup(wf) => warm_followups::synthesize_warm_followup(
            world,
            state,
            &mut post_state,
            *wf,
            ctx,
            first_read_rule,
            &required_tables,
            &mut steps,
        ),
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat) => unreachable!(),
    }
}

fn required_tables_for_task(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    task: &BranchTaskKind,
) -> Vec<String> {
    let pt = world.primary_table.clone();
    match task {
        BranchTaskKind::ReadSelect(ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup)
        | BranchTaskKind::CommitDml { op: DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping, .. } => {
            let j = world.junction().expect("inhabited junction");
            vec![pt, j.link_table.clone(), j.right_table.clone()]
        }
        BranchTaskKind::ReadSelect(ReadSelectShape::SummaryViewRollup) =>
            vec![world.summary_view().expect("inhabited summary read").name.clone()],
        BranchTaskKind::CommitDml { op: DmlOperationKind::ReconcileSummaryDrift, .. } =>
            vec![pt,world.summary_view().expect("inhabited summary write").name.clone()],
        BranchTaskKind::CommitDml { op: DmlOperationKind::SoftArchive, .. } =>
            vec![pt, world.audit().expect("inhabited archive").audit_table.clone()],
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
            let veto = state.memory.last_vetoed_delete.as_ref().expect("inhabited veto follow-up");
            required_tables_for_task(world, state, &BranchTaskKind::CommitDml {
                op: veto.operation,
                approval: WriteApprovalPolicy::Approve,
            })
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::CompositeJoinMismatch
            | ReadSelectShape::TwoHopLookup
            | ReadSelectShape::LeftJoinZeroCount,
        )
        | BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::FkRestrictChildExists)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::WarmJoinSecondTable
            | WarmFollowupKind::RetireParentAfterVoidedMidCleanup,
        )
        | BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileDriftedParentFromChild,
            ..
        } => {
            if let Some(ch) = world.child_schema() {
                vec![pt, ch.table_name.clone()]
            } else if let Some(st) = world.star_schema() {
                vec![pt, st.mid_table.clone()]
            } else {
                vec![pt]
            }
        }
        BranchTaskKind::ReadSelect(
            ReadSelectShape::ThreeTableJoin | ReadSelectShape::LeftJoinEmptyChild,
        ) => match world.star_schema() {
            Some(st) => vec![pt, st.mid_table.clone(), st.leaf_table.clone()],
            None => vec![pt],
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        } => match world.star_schema() {
            Some(st) => vec![st.mid_table.clone(), st.leaf_table.clone()],
            None => vec![pt],
        },
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::UnreferencedDelete,
            ..
        } => {
            if let Some(st) = world.star_schema() {
                if state.db.cleanup_available() {
                    vec![st.mid_table.clone(), st.leaf_table.clone()]
                } else {
                    vec![pt, st.mid_table.clone()]
                }
            } else {
                std::iter::once(pt).chain(world.catalog.primary_referrer().map(|r| r.table.to_owned())).collect()
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ParentFkLookupThenChildInsert,
            ..
        } => {
            if let Some(st) = world.star_schema() {
                vec![st.mid_table.clone(), st.leaf_table.clone()]
            } else if let Some(ch) = world.child_schema() {
                vec![pt, ch.table_name.clone()]
            } else {
                vec![pt]
            }
        }
        BranchTaskKind::ReadSelect(ReadSelectShape::Point | ReadSelectShape::GroupByHaving
            | ReadSelectShape::NullableCoalesce | ReadSelectShape::IsNull | ReadSelectShape::EmptySubgroupCoalesce
            | ReadSelectShape::NegativeRealThresholdOrder | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::OrderLimit | ReadSelectShape::Distinct | ReadSelectShape::ActiveGroupMembers)
        | BranchTaskKind::CommitDml { op: DmlOperationKind::Insert | DmlOperationKind::SingleKeyUpdate
            | DmlOperationKind::CompositeTwoKeyUpdate | DmlOperationKind::NullOffsetBackfillUpdate
            | DmlOperationKind::NullDriftDelete | DmlOperationKind::UpdateActiveGroup, .. }
        | BranchTaskKind::ConstraintOrMissingAbstain(AbstainTrapKind::MissingKeyZeroRows
            | AbstainTrapKind::CheckConstraintViolation | AbstainTrapKind::ReadOnlySessionMutation)
        | BranchTaskKind::ClarifyAsk(_) | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate
            | WarmFollowupKind::PostMutationVerifyRead | WarmFollowupKind::PivotUpdateAfterBlockedDelete) => vec![pt],
    }
}

fn build_probe_steps(
    world: &ProceduralSqlWorld,
    post_state: &mut NodeWorldState,
    required_tables: &[String],
    fast_forward_distractors: bool,
) -> (Vec<ReferenceTurnStep>, bool) {
    let mut steps = Vec::new();
    let mut ran_describe = false;
    let was_cold = !post_state.memory.catalog_discovered;

    if was_cold {
        steps.push(h_step(
            EpistemicRuleTag::R1ProbeCatalogInitial,
            "SHOW TABLES;".to_string(),
        ));
        post_state.memory.catalog_discovered = true;
    }

    for (idx, tbl) in required_tables.iter().enumerate() {
        if post_state.memory.probed_tables.insert(tbl.clone()) {
            let rule = if was_cold {
                if idx == 0 {
                    EpistemicRuleTag::R2aProbeAfterCatalog
                } else {
                    EpistemicRuleTag::R2cProbeSecondTableColdJoin
                }
            } else {
                EpistemicRuleTag::R2bProbeOnJoinFollowup
            };
            steps.push(h_step(rule, format!("DESCRIBE {};", qi(tbl))));
            ran_describe = true;
        }
    }

    if was_cold && fast_forward_distractors {
        for d in &world.distractors {
            if post_state.memory.probed_tables.insert(d.table_name.clone()) {
                steps.push(ReferenceTurnStep {
                    mode: Mode::Probe,
                    harvest_role: StepHarvestRole::FastForward {
                        mode: Mode::Probe,
                        plan_line: format!("Inspect schema of {}.", d.table_name),
                    },
                    driver_effect: StepDriverEffect::Execute { ask_reply: None },
                    payload: format!("DESCRIBE {};", qi(&d.table_name)),
                });
                ran_describe = true;
            }
        }
    }

    (steps, ran_describe)
}
