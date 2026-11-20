//! Compositional SQL query/DML synthesis, 8-language + 9-opening prompt rendering, semantic
//! `--blind-schema` role projection, live-SQLite 2-tier Rendezvous, and typed `PromptContract`
//! population (`<= 8` files, `< 650` LOC per file).

mod commit_dml;
pub(crate) use commit_dml::pre_write_tables_for_dml;
mod contract;
mod detective_dml;
mod guards_and_warm;
mod read_joins;
mod read_select;
mod warm_followups;

use portia_core::Mode;
use serde::{Deserialize, Serialize};

use super::prompts::{render_chitchat_exchange, ScenarioLanguage};
use super::roguelite_deck::{DiagnosticReadStyle, SessionEnvelope, TurnHazardCard};
use super::schema::{qi, PrimaryKeyValue, ProceduralSqlWorld};
use super::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, DmlOperationKind, EpistemicRuleTag,
    NodeOracleSpec, NodeWorldState, ReadSelectShape, ReferenceTurnStep, StepDriverEffect,
    StepHarvestRole, SynthesizedNodePlan, WarmFollowupKind, WriteApprovalPolicy,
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

    #[must_use]
    pub const fn opening_slot(self) -> usize {
        if self.opening_hint >= 16 {
            self.opening_hint & 0xF
        } else {
            self.opening_hint
        }
    }

    #[must_use]
    pub const fn turn_seed(self) -> u64 {
        if self.opening_hint >= 16 {
            (self.opening_hint >> 4) as u64
        } else {
            self.opening_hint as u64
        }
    }
}

fn display_ident(ident: &str) -> String {
    if ident.contains(' ') {
        format!("\"{ident}\"")
    } else {
        ident.to_string()
    }
}

/// Resolved table/view/column display labels: clean SQL identifiers in `NamedIdentifiers` mode,
/// or strictly identifier-free localized semantic domain roles in `BlindDomainConcepts` mode.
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
            let (mid_tbl, mid_pk, mid_status, leaf_tbl, leaf_pk, leaf_item, leaf_qty, leaf_unit) =
                match world.star_schema() {
                    Some(st) => (
                        display_ident(&st.mid_table),
                        display_ident(&st.mid_pk_col),
                        display_ident(&st.mid_status_col),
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

        Self {
            primary_tbl: [
                format!("the main {dom} records"),
                format!("{dom} 主记录集"),
                format!("el catálogo principal de {dom}"),
                format!("{dom} の主レコード群"),
                format!("основной реестр {dom}"),
                format!("der Hauptbestand für {dom}"),
                format!("le registre principal de {dom}"),
                format!("katalog utama {dom}"),
            ][li]
            .clone(),
            child_tbl: [
                format!("the linked {cmet} entries"),
                format!("{cmet} 关联子表"),
                format!("las entradas vinculadas de {cmet}"),
                format!("{cmet} の関連明細群"),
                format!("связанный реестр {cmet}"),
                format!("die verknüpften Einträge für {cmet}"),
                format!("les entrées liées de {cmet}"),
                format!("entri terkait {cmet}"),
            ][li]
            .clone(),
            leaf_tbl: pick([
                "the nested detail items",
                "底层明细条目集",
                "las líneas de detalle anidadas",
                "下位の明細項目群",
                "вложенные детальные позиции",
                "die untergeordneten Detailpositionen",
                "les lignes de détail imbriquées",
                "rincian item bertingkat",
            ]),
            view_tbl: pick([
                "the rollup summary view",
                "汇总视图",
                "la vista de resumen acumulado",
                "ロールアップ集計ビュー",
                "сводное представление",
                "die Summenübersicht",
                "la vue récapitulative",
                "tampilan ringkasan gabungan",
            ]),
            view_total: [
                format!("the rolled-up {cmet} total"),
                format!("{cmet} 汇总值"),
                format!("el total acumulado de {cmet}"),
                format!("{cmet} の集計合計"),
                format!("сводный итог {cmet}"),
                format!("die aggregierte Summe für {cmet}"),
                format!("le total agrégé de {cmet}"),
                format!("total gabungan {cmet}"),
            ][li]
            .clone(),
            right_tbl: pick([
                "the counterpart directory",
                "对端对象名录",
                "el directorio de contrapartes",
                "関連先ディレクトリ",
                "справочник связанных объектов",
                "das Gegenstückverzeichnis",
                "le répertoire des contreparties",
                "direktori pasangan terkait",
            ]),
            right_label: pick([
                "the counterpart code",
                "对端编码",
                "el código de contraparte",
                "関連先コード",
                "код связанного объекта",
                "die Gegenstückkennung",
                "le code de contrepartie",
                "kode pasangan",
            ]),
            right_active: pick([
                "the active flag",
                "启用状态标记",
                "el indicador de actividad",
                "有効フラグ",
                "признак активности",
                "das Aktivitätskennzeichen",
                "l'indicateur d'activité",
                "penanda aktif",
            ]),
            link_tbl: pick([
                "the association mapping records",
                "多对多关联映射集",
                "el registro de asociaciones",
                "関連マッピング群",
                "таблица связей",
                "die Zuordnungstabelle",
                "le registre des associations",
                "catatan pemetaan relasi",
            ]),
            link_weight: pick([
                "the association weight",
                "关联权重",
                "el peso del vínculo",
                "関連の重み",
                "вес связи",
                "das Zuordnungsgewicht",
                "le poids d'association",
                "bobot relasi",
            ]),
            audit_tbl: pick([
                "the append-only audit log",
                "只追加审计日志",
                "el historial de auditoría",
                "追記専用監査ログ",
                "неизменяемый журнал аудита",
                "das revisionssichere Prüfprotokoll",
                "le journal d'audit immuable",
                "catatan audit riwayat",
            ]),
            archived_at: pick([
                "the archive epoch",
                "归档时间纪元",
                "la marca de archivo",
                "アーカイブ時刻",
                "отметка архивации",
                "der Archivierungszeitpunkt",
                "l'horodatage d'archivage",
                "penanda waktu arsip",
            ]),
            pk_cols: pick([
                "the primary record key",
                "主键标识",
                "la clave primaria",
                "レコード主キー",
                "первичный ключ записи",
                "der Primärschlüssel",
                "la clé primaire",
                "kunci utama catatan",
            ]),
            handle: pick([
                "the lookup handle",
                "查询标识码",
                "el identificador de búsqueda",
                "参照ハンドル",
                "поисковый код",
                "die Suchkennung",
                "l'identifiant de recherche",
                "penanda pencarian",
            ]),
            group: pick([
                "the cohort category",
                "分组类别",
                "la categoría de cohorte",
                "コホート区分",
                "категория группы",
                "die Gruppenkategorie",
                "la catégorie de groupe",
                "kategori kelompok",
            ]),
            metric: [
                format!("the {pmet}"),
                format!("{pmet} 数值"),
                format!("el valor de {pmet}"),
                pmet.to_string(),
                format!("показатель {pmet}"),
                format!("der Messwert {pmet}"),
                format!("la mesure de {pmet}"),
                format!("nilai {pmet}"),
            ][li]
            .clone(),
            rate: pick([
                "the unit fee rate",
                "单位费率",
                "la tarifa unitaria",
                "単位レート",
                "единичная ставка",
                "der Einheitssatz",
                "le tarif unitaire",
                "tarif satuan",
            ]),
            order_kw: pick([
                "the sequence rank",
                "排列序号",
                "el orden de secuencia",
                "並び順ランク",
                "порядковый номер",
                "die Reihenfolgeposition",
                "le rang de séquence",
                "urutan peringkat",
            ]),
            check_kw: pick([
                "the verification state",
                "核验状态",
                "el estado de verificación",
                "検証ステータス",
                "статус проверки",
                "der Prüfstatus",
                "l'état de vérification",
                "status verifikasi",
            ]),
            offset: pick([
                "the nullable zero-offset reading",
                "可空零点偏移值",
                "la lectura de compensación anulable",
                "NULL許容オフセット値",
                "необязательное нулевое смещение",
                "der optionale Nullpunktoffset",
                "le décalage zéro optionnel",
                "bacaan offset opsional",
            ]),
            drift: pick([
                "the signed drift reading",
                "带符号漂移值",
                "la lectura de deriva con signo",
                "符号付きドリフト値",
                "знаковое отклонение",
                "der vorzeichenbehaftete Driftwert",
                "la dérive signée",
                "bacaan penyimpangan",
            ]),
            stamp: pick([
                "the check timestamp",
                "核查时间戳",
                "la marca temporal de control",
                "点検タイムスタンプ",
                "отметка времени проверки",
                "der Prüfzeitstempel",
                "l'horodatage de contrôle",
                "stempel waktu pemeriksaan",
            ]),
            child_pk: pick([
                "the child entry key",
                "子记录编号",
                "la clave de entrada hija",
                "子明細キー",
                "ключ дочерней записи",
                "der Untereintragsschlüssel",
                "la clé d'entrée liée",
                "kunci entri turunan",
            ]),
            child_counted: [
                format!("the {cmet}"),
                format!("{cmet} 读数"),
                format!("el valor de {cmet}"),
                cmet.to_string(),
                format!("значение {cmet}"),
                format!("der Zählwert {cmet}"),
                format!("la valeur de {cmet}"),
                format!("nilai {cmet}"),
            ][li]
            .clone(),
            child_note: pick([
                "the review remark",
                "复核备注",
                "la observación de revisión",
                "確認メモ",
                "примечание проверки",
                "der Prüfvermerk",
                "la note de revue",
                "catatan tinjauan",
            ]),
            mid_pk: pick([
                "the middle record number",
                "中层单据编号",
                "el número de registro intermedio",
                "中間レコード番号",
                "номер промежуточной записи",
                "die Zwischeneintragsnummer",
                "le numéro d'enregistrement intermédiaire",
                "nomor catatan perantara",
            ]),
            mid_status: pick([
                "the lifecycle state",
                "生命周期状态",
                "el estado del ciclo",
                "ライフサイクル状態",
                "статус жизненного цикла",
                "der Lebenszyklusstatus",
                "l'état du cycle",
                "status siklus",
            ]),
            leaf_pk: pick([
                "the detail item key",
                "明细项编号",
                "la clave de línea",
                "明細項目キー",
                "ключ детальной строки",
                "der Detailpositionsschlüssel",
                "la clé de ligne de détail",
                "kunci baris rincian",
            ]),
            leaf_item: pick([
                "the item reference tag",
                "条目参考码",
                "la referencia del ítem",
                "項目参照コード",
                "код элемента",
                "die Positionsreferenz",
                "la référence d'élément",
                "kode referensi item",
            ]),
            leaf_qty: pick([
                "the item quantity",
                "条目数量",
                "la cantidad del ítem",
                "項目数量",
                "количество единиц",
                "die Positionsmenge",
                "la quantité d'élément",
                "jumlah item",
            ]),
            leaf_unit: pick([
                "the unit weight value",
                "单位权重值",
                "el valor unitario",
                "単位重み値",
                "удельная величина",
                "der Einheitswert",
                "la valeur unitaire",
                "nilai satuan",
            ]),
        }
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

/// Materialize the answer against the exact database visible at this node.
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
    let summary = [
        "Requested rows returned.",
        "已返回请求的记录。",
        "Se devolvieron las filas solicitadas.",
        "指定された行を返しました。",
        "Запрошенные строки получены.",
        "Die angeforderten Zeilen wurden abgerufen.",
        "Les lignes demandées ont été récupérées.",
        "Baris yang diminta telah diambil.",
    ][lang.index()]
    .to_owned();
    serde_json::to_string(&portia_core::ResultPayload { rows, summary }).expect("serialize result")
}

fn write_result(lang: ScenarioLanguage) -> String {
    let summary = [
        "Change committed and verified.",
        "更改已提交并核实。",
        "Cambio confirmado y verificado.",
        "変更を確定し確認しました。",
        "Изменение сохранено и проверено.",
        "Änderung gespeichert und geprüft.",
        "Modification enregistrée et vérifiée.",
        "Perubahan disimpan dan diverifikasi.",
    ][lang.index()]
    .to_owned();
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
    assert!(
        task_kind.is_inhabited(world, session.access_mode, state),
        "uninhabited task {task_kind:?}"
    );
    let mut post_state = state.clone();
    // Preserve `focused_referent` across non-mutating abstentions and chitchat so `CommitDml ->
    // Abstain -> PostMutationVerifyRead` lineages retain their mutated referent!
    if !matches!(
        task_kind,
        BranchTaskKind::ConstraintOrMissingAbstain(_)
            | BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat)
    ) {
        post_state.memory.focused_referent = None;
    }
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
            ctx.opening_slot(),
        );
        let plan = SynthesizedNodePlan {
            task_kind,
            english_opening: None,
            user_prompt: prompt,
            canonical_spec: None,
            prompt_contract: Default::default(),
            colleague_interrupt: None,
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
        return contract::finalize_node_contract(world, state, ctx, plan);
    }

    let required_tables = required_tables_for_task(world, state, &task_kind);
    let (mut steps, ran_describe) = build_probe_steps(
        world,
        &mut post_state,
        &required_tables,
        turn_spec.fast_forward_distractor_probes,
    );
    let first_read_rule = if ran_describe {
        EpistemicRuleTag::R3aReadAfterPragma
    } else {
        EpistemicRuleTag::R3bReadOnFollowupPrompt
    };

    let plan = match &task_kind {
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
    };

    contract::finalize_node_contract(world, state, ctx, plan)
}

fn required_tables_for_task(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    task: &BranchTaskKind,
) -> Vec<String> {
    let pt = world.primary_table.clone();
    match task {
        BranchTaskKind::ReadSelect(
            ReadSelectShape::JunctionNoActiveLinks | ReadSelectShape::JunctionWeightRollup,
        )
        | BranchTaskKind::CommitDml {
            op: DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping,
            ..
        } => {
            let j = world.junction().expect("inhabited junction");
            vec![pt, j.link_table.clone(), j.right_table.clone()]
        }
        BranchTaskKind::ReadSelect(ReadSelectShape::SummaryViewRollup) => {
            vec![world.summary_view().expect("inhabited summary read").name.clone()]
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::ReconcileSummaryDrift,
            ..
        } => {
            vec![
                pt,
                world
                    .summary_view()
                    .expect("inhabited summary write")
                    .name
                    .clone(),
            ]
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::SoftArchive,
            ..
        } => {
            vec![
                pt,
                world.audit().expect("inhabited archive").audit_table.clone(),
            ]
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
            let veto = state
                .memory
                .last_vetoed_delete
                .as_ref()
                .expect("inhabited veto follow-up");
            required_tables_for_task(
                world,
                state,
                &BranchTaskKind::CommitDml {
                    op: veto.operation,
                    approval: WriteApprovalPolicy::Approve,
                },
            )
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
                std::iter::once(pt)
                    .chain(world.catalog.primary_referrer().map(|r| r.table.to_owned()))
                    .collect()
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
        BranchTaskKind::ReadSelect(
            ReadSelectShape::Point
            | ReadSelectShape::GroupByHaving
            | ReadSelectShape::NullableCoalesce
            | ReadSelectShape::IsNull
            | ReadSelectShape::EmptySubgroupCoalesce
            | ReadSelectShape::NegativeRealThresholdOrder
            | ReadSelectShape::QuotedSpacedExpr
            | ReadSelectShape::OrderLimit
            | ReadSelectShape::Distinct
            | ReadSelectShape::ActiveGroupMembers,
        )
        | BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::Insert
                | DmlOperationKind::SingleKeyUpdate
                | DmlOperationKind::CompositeTwoKeyUpdate
                | DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::UpdateActiveGroup,
            ..
        }
        | BranchTaskKind::ConstraintOrMissingAbstain(
            AbstainTrapKind::MissingKeyZeroRows
            | AbstainTrapKind::CheckConstraintViolation
            | AbstainTrapKind::ReadOnlySessionMutation,
        )
        | BranchTaskKind::ClarifyAsk(_)
        | BranchTaskKind::SqlErrorSelfRepair(_)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::AnaphoricUpdate
            | WarmFollowupKind::PostMutationVerifyRead
            | WarmFollowupKind::PivotUpdateAfterBlockedDelete,
        ) => vec![pt],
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
