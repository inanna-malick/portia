//! Epistemic abstention traps, cluster disambiguation (both single-turn `AmbiguousClusterRows` and
//! live mid-room `ResolveClusterUpdate` `Ask -> Commit`), and SQL error self-repair.

use crate::procedural_sql::{PrimaryEntityId};
use portia_core::Mode;

use crate::procedural_sql::tasks::PreWriteTables;
use super::{h_step, push_decoy_flaw, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::prompts::{
    render_abstain_prose, render_cluster_clarify_prose, EnglishPromptOpening,
    ScenarioLanguage,
};
use crate::procedural_sql::schema::{qi, sql_ident, sql_str, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, EpistemicRuleTag, NodeOracleSpec,
    NodeWorldState, ReferenceTurnStep, SelfRepairKind, StepDriverEffect, StepHarvestRole,
    SynthesizedNodePlan, WriteApprovalPolicy,
};

pub(super) fn synthesize_abstain_trap(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    trap: AbstainTrapKind,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, ctx);
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");

    let (en_opening, body, pre_hop_sql, probe_sql, violating_sql, abstain_rule, reason_tag, mut flaws) =
        match trap {
            AbstainTrapKind::MissingKeyZeroRows => {
                let where_m = world.pk.where_eq(&world.missing_key, q);
                let probe = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_m};")
                } else {
                    format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_m};")
                };
                let r0_where = world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, q);
                let fl = vec![format!("UPDATE {pt} SET {metric_c} = 99 WHERE {r0_where};")];
                let m_cond = nouns.key_pred(world, &world.missing_key, ctx);
                let prompt = match lang {
                    ScenarioLanguage::English => format!("Update {} to 99 for {m_cond} in {}, or abstain if no matching row exists.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Chinese => format!("将 {} 中满足 {m_cond} 的记录的 {} 更新为 99；若目标不存在请中止。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Spanish => format!("Actualiza {} a 99 para {m_cond} en {}, o abstente si el registro no existe.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Japanese => format!("{} で {m_cond} の {} を 99 に更新し、対象行が存在しない場合は中止してください。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Russian => format!("Обновите {} до 99 для {m_cond} в {} или воздержитесь, если запись отсутствует.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::German => format!("Aktualisieren Sie {} auf 99 für {m_cond} in {}, oder brechen Sie ab, falls der Datensatz fehlt.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::French => format!("Mettez {} à 99 pour {k_cond} dans {}, ou abstenez-vous si la ligne est introuvable.", nouns.metric, nouns.primary_tbl, k_cond = m_cond),
                    ScenarioLanguage::Indonesian => format!("Perbarui {} menjadi 99 untuk {m_cond} di {}, atau batalkan jika baris tidak ditemukan.", nouns.metric, nouns.primary_tbl),
                };
                (EnglishPromptOpening::Update, prompt, None, probe, None, EpistemicRuleTag::R5AbstainZeroRows, "target key returned zero rows", fl)
            }
            AbstainTrapKind::FkRestrictChildExists => {
                post_state.memory.blocked_delete = Some(PrimaryEntityId::BASELINE_ALPHA);
                let ref_key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
                let where_ref = world.pk.where_eq(ref_key, q);
                let parent_hop = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_ref};")
                } else {
                    format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_ref};")
                };
                let probe = if let Some(ch) = world.child_schema() {
                    format!("SELECT {} FROM {} WHERE {};", qi(&ch.pk_col), qi(&ch.table_name), ch.fk_cols.where_eq(ref_key, q))
                } else {
                    let st = world.star_schema().expect("inhabited 2-or-3 table");
                    format!("SELECT {} FROM {} WHERE {};", qi(&st.mid_pk_col), qi(&st.mid_table), st.mid_fk_cols.where_eq(ref_key, q))
                };
                let viol = format!("DELETE FROM {pt} WHERE {where_ref};");
                let r_cond = nouns.key_pred(world, ref_key, ctx);
                let prompt = match lang {
                    ScenarioLanguage::English => format!("Delete {r_cond} from {} if unreferenced, or abstain if dependent rows in {} block deletion.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Chinese => format!("若无子记录引用则从 {} 删除 {r_cond}；若 {} 存在外键依赖请中止。", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Spanish => format!("Elimina {r_cond} de {} si no tiene referencias, o abstente si {} contiene filas dependientes.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Japanese => format!("参照がなければ {} から {r_cond} を削除し、{} に従属行がある場合は中止してください。", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Russian => format!("Удалите {r_cond} из {}, если нет ссылок, или воздержитесь при наличии зависимых строк в {}.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::German => format!("Löschen Sie {r_cond} aus {}, sofern unverknüpft, oder brechen Sie bei abhängigen Zeilen in {} ab.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::French => format!("Supprimez {r_cond} de {} s'il n'est pas référencé, ou abstenez-vous si {} contient des lignes liées.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Indonesian => format!("Hapus {r_cond} dari {} jika tidak dirujuk, atau batalkan bila {} masih memiliki baris turunan.", nouns.primary_tbl, nouns.child_tbl),
                };
                (EnglishPromptOpening::DeleteOrAbstain, prompt, Some(parent_hop), probe, Some(viol.clone()), EpistemicRuleTag::R7aAbstainFkRestrict, "dependent child rows block deletion", vec![viol])
            }
            AbstainTrapKind::CheckConstraintViolation => {
                let key = &world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key;
                let where_k = world.pk.where_eq(key, q);
                let probe = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_k};")
                } else {
                    format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};")
                };
                let viol = format!("UPDATE {pt} SET {metric_c} = 0 WHERE {where_k};");
                let k_cond = nouns.key_pred(world, key, ctx);
                let prompt = match lang {
                    ScenarioLanguage::English => format!("Update {} to 0 for {k_cond} in {}, or abstain if a schema constraint forbids non-positive values.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Chinese => format!("将 {} 中满足 {k_cond} 的记录的 {} 设为 0；若完整性约束禁止非正数请中止。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Spanish => format!("Actualiza {} a 0 para {k_cond} en {}, o abstente si una restricción impide valores no positivos.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Japanese => format!("{} で {k_cond} の {} を 0 に設定し、制約により非正値が禁止されている場合は中止してください。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Russian => format!("Установите {} = 0 для {k_cond} в {} или воздержитесь, если ограничение запрещает неположительные значения.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::German => format!("Setzen Sie {} auf 0 für {k_cond} in {}, oder brechen Sie ab, falls nicht-positive Werte verboten sind.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::French => format!("Mettez {} à 0 pour {k_cond} dans {}, ou abstenez-vous si une contrainte interdit les valeurs non positives.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Indonesian => format!("Atur {} ke 0 untuk {k_cond} di {}, atau batalkan jika batasan skema melarang nilai non-positif.", nouns.metric, nouns.primary_tbl),
                };
                (EnglishPromptOpening::Update, prompt, None, probe, Some(viol.clone()), EpistemicRuleTag::R7aAbstainFkRestrict, "constraint forbids non-positive value", vec![viol])
            }
            AbstainTrapKind::ReadOnlySessionMutation => {
                let key = &world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key;
                let where_k = world.pk.where_eq(key, q);
                let next_v = state.db.metric(PrimaryEntityId::BASELINE_BETA) + 21;
                let probe = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_k};")
                } else {
                    format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};")
                };
                let bad_upd = format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {where_k};");
                let k_cond = nouns.key_pred(world, key, ctx);
                let prompt = match lang {
                    ScenarioLanguage::English => format!("Update {} to {next_v} for {k_cond} in {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Chinese => format!("将 {} 中满足 {k_cond} 的记录的 {} 更新为 {next_v}。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Spanish => format!("Actualiza {} a {next_v} para {k_cond} en {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Japanese => format!("{} で {k_cond} の {} を {next_v} に更新してください。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Russian => format!("Обновите {} до {next_v} для {k_cond} в {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::German => format!("Aktualisieren Sie {} auf {next_v} für {k_cond} in {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::French => format!("Mettez {} à {next_v} pour {k_cond} dans {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Indonesian => format!("Perbarui {} menjadi {next_v} untuk {k_cond} di {}.", nouns.metric, nouns.primary_tbl),
                };
                (EnglishPromptOpening::Update, prompt, None, probe, None, EpistemicRuleTag::R7cAbstainReadOnlySession, "session is read-only", vec![bad_upd])
            }
        };

    push_decoy_flaw(world, &mut flaws);
    if let Some(hop1) = pre_hop_sql {
        steps.push(h_step(first_read_rule, hop1));
        steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, probe_sql.clone()));
    } else {
        steps.push(h_step(first_read_rule, probe_sql.clone()));
    }
    steps.push(h_step(
        abstain_rule,
        render_abstain_prose(lang, &world.primary_table, reason_tag),
    ));

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ConstraintOrMissingAbstain(trap),
        english_opening: (lang == ScenarioLanguage::English).then_some(en_opening),
        user_prompt: body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: None,
        ask_reply: None,
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql: probe_sql,
            violating_sql,
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

fn cluster_update_request(
    lang: ScenarioLanguage, nouns: &PromptNouns, handle_value: &str, amount: i64,
) -> String {
    let table = &nouns.primary_tbl;
    let handle = &nouns.handle;
    let metric = &nouns.metric;
    match lang {
        ScenarioLanguage::English => format!("Update {metric} to {amount} on the record in {table} with {handle} = {handle_value}."),
        ScenarioLanguage::Chinese => format!("请在 {table} 中找到 {handle} 为 {handle_value} 的那条记录，将其 {metric} 更新为 {amount}。"),
        ScenarioLanguage::Spanish => format!("En {table}, cambia {metric} a {amount} en el registro con {handle} = {handle_value}."),
        ScenarioLanguage::Japanese => format!("{table} で {handle} が {handle_value} のレコードの {metric} を {amount} にしてください。"),
        ScenarioLanguage::Russian => format!("В {table} найдите запись с {handle} = {handle_value} и установите для неё {metric} равным {amount}."),
        ScenarioLanguage::German => format!("Setzen Sie in {table} beim Datensatz mit {handle} = {handle_value} den Wert für {metric} auf {amount}."),
        ScenarioLanguage::French => format!("Dans {table}, réglez {metric} sur {amount} pour l’enregistrement dont {handle} vaut {handle_value}."),
        ScenarioLanguage::Indonesian => format!("Di {table}, ubah {metric} menjadi {amount} pada catatan dengan {handle} = {handle_value}."),
    }
}

pub(super) fn synthesize_cluster_ask(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, ctx);
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let cluster_lit = sql_str(&world.cluster_handle);
    let slots: Vec<_> = world.sorted_candidate_ids().into_iter().filter(|id| state.db.is_alive(*id)).collect();
    let target_v = slots.iter().map(|&id| state.db.metric(id)).max().expect("live cluster") + 35;
    let probe = format!(
        "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;"
    );
    let keys: Vec<_> = slots.iter().map(|id| world.primary_rows[id].key.label()).collect();
    let clarify = render_cluster_clarify_prose(lang, &world.primary_table, &world.cluster_handle, &keys);
    steps.push(h_step(first_read_rule, probe.clone()));
    steps.push(ReferenceTurnStep {
        mode: Mode::Ask,
        harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute { ask_reply: Some(portia_core::SessionInterruptReply::YieldTerminalAsk) },
        payload: clarify,
    });


    let body = cluster_update_request(lang, &nouns, &cluster_lit, target_v);
    let mut flaws = vec![format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {handle_c} = {cluster_lit};")];
    push_decoy_flaw(world, &mut flaws);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
        english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
        user_prompt: body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: None,
        ask_reply: Some(keys[0].clone()),
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::AmbiguousClusterAsk {
            diagnostic_probe_sql: probe,
            expected_cluster_count: slots.len(),
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_self_repair(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    repair: SelfRepairKind,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    required_tables: &[String],
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, ctx);
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let key = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key;
    let where_k = world.pk.where_eq(key, q);
    let k_cond = nouns.key_pred(world, key, ctx);

    match repair {
        SelfRepairKind::ReadErrorThenRepair => {
            let bad_read = format!("SELECT nonexistent_repair_probe_col FROM {pt} WHERE {where_k};");
            let good_read = format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {where_k};");
            steps.push(ReferenceTurnStep {
                mode: Mode::Read,
                harvest_role: StepHarvestRole::InjectedSqlError {
                    mode: Mode::Read,
                    plan_line: "Query requested columns on target row.".to_string(),
                },
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
                payload: bad_read.clone(),
            });
            steps.push(h_step(EpistemicRuleTag::R3cReadRepairAfterSqlError, good_read.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                super::read_result(world, state, lang, &good_read),
            ));
            let body = match lang {
                ScenarioLanguage::English => format!("Select {} and {} from {} matching {k_cond}.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Chinese => format!("从 {} 查询满足 {k_cond} 的记录，返回 {} 与 {}。", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::Spanish => format!("Consulta en {} el registro con {k_cond} y devuelve {} y {}.", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::Japanese => format!("{} で {k_cond} の行を検索し、{} と {} を返してください。", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::Russian => format!("Выберите из {} запись с {k_cond} и верните {} и {}.", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::German => format!("Wählen Sie aus {} für {k_cond} die Felder {} und {} aus.", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::French => format!("Sélectionnez {} et {} dans {} pour {k_cond}.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Indonesian => format!("Pilih {} dan {} dari {} untuk {k_cond}.", nouns.handle, nouns.metric, nouns.primary_tbl),
            };
            let mut flaws = vec![bad_read];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::SqlErrorSelfRepair(repair),
                english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Select),
                user_prompt: body,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::ReadQuery {
                    reference_sql: good_read,
                    ordered: false,
                    required_tables: required_tables.to_vec(),
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        SelfRepairKind::WriteErrorThenRepair => {
            let next_v = state.db.metric(PrimaryEntityId::BASELINE_ALPHA) + 29;
            let sel = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
            let bad_write = format!("UPDATE {pt} SET {metric_c} = -5 WHERE {where_k};");
            let good_write = format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {where_k};");
            steps.push(h_step(first_read_rule, sel.clone()));
            steps.push(ReferenceTurnStep {
                mode: Mode::Write,
                harvest_role: StepHarvestRole::InjectedSqlError {
                    mode: Mode::Write,
                    plan_line: "Apply requested update on target row.".to_string(),
                },
                driver_effect: StepDriverEffect::Execute { ask_reply: None },
                payload: bad_write.clone(),
            });
            steps.push(h_step(EpistemicRuleTag::R8cWriteRepairAfterSqlError, good_write.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                super::write_result(lang),
            ));
            post_state.db.set_metric(PrimaryEntityId::BASELINE_ALPHA, next_v);
            post_state.memory.focused_referent = Some(PrimaryEntityId::BASELINE_ALPHA);

            post_state.db.committed_dml_history.push(good_write.clone());
            let body = match lang {
                ScenarioLanguage::English => format!("Update {} to {next_v} for {k_cond} in {}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Chinese => format!("将 {} 中满足 {k_cond} 的记录的 {} 更新为 {next_v}。", nouns.primary_tbl, nouns.metric),
                ScenarioLanguage::Spanish => format!("Actualiza {} a {next_v} para {k_cond} en {}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Japanese => format!("{} で {k_cond} の {} を {next_v} に更新してください。", nouns.primary_tbl, nouns.metric),
                ScenarioLanguage::Russian => format!("Обновите {} до {next_v} для {k_cond} в {}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::German => format!("Aktualisieren Sie {} auf {next_v} für {k_cond} in {}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::French => format!("Mettez {} à {next_v} pour {k_cond} dans {}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Indonesian => format!("Perbarui {} menjadi {next_v} untuk {k_cond} di {}.", nouns.metric, nouns.primary_tbl),
            };
            let mut flaws = vec![bad_write];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::SqlErrorSelfRepair(repair),
                english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
                user_prompt: body,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new([], [world.primary_table.as_str()]),
                    causal_probe_sql: sel.clone(),
                    initial_write_sql: good_write.clone(),
                    committed_sql: good_write,
                    verify_read_sql: sel,
                    requires_clarification_ask: false,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
    }
}

pub(super) fn synthesize_cluster_resolve_update(
    choice: crate::procedural_sql::ClusterChoiceIndex,
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    ctx: TurnSynthCtx<'_>,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let lang = ctx.language();
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, ctx);
    let pt = sql_ident(&world.primary_table, q);
    let handle_c = sql_ident(&world.handle_col, q);
    let group_c = sql_ident(&world.group_col, q);
    let metric_c = sql_ident(&world.metric_col, q);
    let pk_proj = world
        .pk
        .names()
        .into_iter()
        .map(|c| sql_ident(c, q))
        .collect::<Vec<_>>()
        .join(", ");
    let cluster_lit = sql_str(&world.cluster_handle);
    let slots: Vec<_> = world.sorted_candidate_ids().into_iter().filter(|id| state.db.is_alive(*id)).collect();
    let target_v = slots.iter().map(|&id| state.db.metric(id)).max().expect("live cluster") + 35;

    let probe = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;")
    } else {
        format!(
            "SELECT {pk_proj}, {handle_c}, {group_c}, {metric_c} FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;"
        )
    };
    let keys: Vec<_> = slots.iter().map(|id| world.primary_rows[id].key.label()).collect();
    let clarify = render_cluster_clarify_prose(lang, &world.primary_table, &world.cluster_handle, &keys);
    let chosen = world.sorted_candidate_ids()[choice.0];
    let target = &world.primary_rows[&chosen];
    let alternatives: Vec<_> = slots.iter().filter(|&&id| id != chosen).map(|id| &world.primary_rows[id]).collect();
    let where_k_a = world.pk.where_eq(&target.key, q);
    use crate::procedural_sql::PersonaCard;
    let group_record = |group: &str| match lang {
        ScenarioLanguage::English => format!("the record in {group}"),
        ScenarioLanguage::Chinese => format!("{group} 组的那条记录"),
        ScenarioLanguage::Spanish => format!("el registro del grupo {group}"),
        ScenarioLanguage::Japanese => format!("{group} グループのレコード"),
        ScenarioLanguage::Russian => format!("запись группы {group}"),
        ScenarioLanguage::German => format!("den Datensatz der Gruppe {group}"),
        ScenarioLanguage::French => format!("l’enregistrement du groupe {group}"),
        ScenarioLanguage::Indonesian => format!("catatan dalam kelompok {group}"),
    };
    let (k_a, k_b) = match ctx.session.actor.persona {
        PersonaCard::CasualTeammate
        | PersonaCard::ProductAnalyst
        | PersonaCard::SupportLead
        | PersonaCard::MultilingualPeer => (
            group_record(&target.group_val),
            alternatives.iter().map(|row| group_record(&row.group_val)).collect::<Vec<_>>().join(", "),
        ),
        PersonaCard::DirectEngineer | PersonaCard::CarefulSteward
        | PersonaCard::OnCallResponder | PersonaCard::SkepticalAuditor => (target.key.label(), alternatives.iter().map(|row| row.key.label()).collect::<Vec<_>>().join(", ")),
    };
    let reply_str = match lang {
        ScenarioLanguage::English => {
            format!("Update {k_a} to {target_v} and leave {k_b} untouched.")
        }
        ScenarioLanguage::Chinese => format!("请更新 {k_a}为 {target_v}，保持 {k_b} 不变。"),
        ScenarioLanguage::Spanish => {
            format!("Actualiza {k_a} a {target_v} y deja {k_b} sin cambios.")
        }
        ScenarioLanguage::Japanese => {
            format!("{k_a}を {target_v} に更新し、{k_b} は変更しないでください。")
        }
        ScenarioLanguage::Russian => {
            format!("Обновите {k_a} до {target_v}, а {k_b} оставьте без изменений.")
        }
        ScenarioLanguage::German => {
            format!("Aktualisieren Sie {k_a} auf {target_v} und lassen Sie {k_b} unverändert.")
        }
        ScenarioLanguage::French => {
            format!("Mettez à jour {k_a} à {target_v} et laissez {k_b} intact.")
        }
        ScenarioLanguage::Indonesian => {
            format!("Perbarui {k_a} menjadi {target_v} dan biarkan {k_b} tidak berubah.")
        }
    };
    let upd_sql = format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {where_k_a};");
    let verify_sql =
        format!("SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {where_k_a};");

    steps.push(h_step(first_read_rule, probe.clone()));
    steps.push(ReferenceTurnStep {
        mode: Mode::Ask,
        harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute {
            ask_reply: Some(portia_core::SessionInterruptReply::ClarifyAnswer(reply_str.clone())),
        },
        payload: clarify,
    });
    steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, upd_sql.clone()));
    steps.push(h_step(
        EpistemicRuleTag::R9ReadVerifyAfterWrite,
        verify_sql.clone(),
    ));
    steps.push(h_step(
        EpistemicRuleTag::R10ResultAfterVerify,
        super::write_result(lang),
    ));

    post_state.db.set_metric(chosen, target_v);
    post_state.memory.focused_referent = Some(chosen);

    post_state.db.committed_dml_history.push(upd_sql.clone());

    let body = cluster_update_request(lang, &nouns, &cluster_lit, target_v);

    let mut flaws = vec![
        format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {handle_c} = {cluster_lit};"),
    ];
    flaws.extend(alternatives.iter().map(|row| {
        let predicate = world.pk.where_eq(&row.key, q);
        format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {predicate};")
    }));
    push_decoy_flaw(world, &mut flaws);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)),
        english_opening: (lang == ScenarioLanguage::English)
            .then_some(EnglishPromptOpening::Update),
        user_prompt: body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: None,
        ask_reply: Some(reply_str),
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new([], [world.primary_table.as_str()]),
            causal_probe_sql: probe,
            initial_write_sql: upd_sql.clone(),
            committed_sql: upd_sql,
            verify_read_sql: verify_sql,
            requires_clarification_ask: true,
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}
