//! Epistemic abstention traps, twin disambiguation, SQL error self-repair, and multi-turn warm
//! follow-ups with native 8-language prompts and identifier-free `--blind-schema` role phrasing.

use portia_core::Mode;

use super::{finalize_prompt, h_step, push_decoy_flaw, NodeSynthesisOptions, PromptNouns};
use crate::procedural_sql::prompts::{
    render_abstain_prose, render_result_prose, render_twin_clarify_prose, EnglishPromptOpening,
    ScenarioLanguage,
};
use crate::procedural_sql::schema::{qi, sql_ident, sql_str, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, EpistemicRuleTag, NodeOracleSpec,
    NodeWorldState, ReferenceTurnStep, SelfRepairKind, StepDriverEffect, StepHarvestRole,
    SynthesizedNodePlan, WarmFollowupKind, WriteApprovalPolicy,
};

pub(super) fn synthesize_abstain_trap(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    trap: AbstainTrapKind,
    opts: NodeSynthesisOptions,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, opts);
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

    let (en_opening, body, read_only, probe_sql, min_rows, max_rows, violating_sql, abstain_rule, reason_tag, mut flaws) =
        match trap {
            AbstainTrapKind::MissingKeyZeroRows => {
                let where_m = world.pk.where_eq(&world.missing_key, q);
                let probe = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_m};");
                let r0_where = world.pk.where_eq(&world.primary_rows[0].key, q);
                let fl = vec![format!("UPDATE {pt} SET {metric_c} = 99 WHERE {r0_where};")];
                let m_cond = nouns.key_pred(world, &world.missing_key, opts);
                let prompt = match opts.language {
                    ScenarioLanguage::English => format!("Update {} to 99 for {m_cond} in {}, or abstain if no matching row exists.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Chinese => format!("将 {} 中满足 {m_cond} 的记录的 {} 更新为 99；若目标不存在请中止。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Spanish => format!("Actualiza {} a 99 para {m_cond} en {}, o abstente si el registro no existe.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Japanese => format!("{} で {m_cond} の {} を 99 に更新し、対象行が存在しない場合は中止してください。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Russian => format!("Обновите {} до 99 для {m_cond} в {} или воздержитесь, если запись отсутствует.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::German => format!("Aktualisieren Sie {} auf 99 für {m_cond} in {}, oder brechen Sie ab, falls der Datensatz fehlt.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::French => format!("Mettez {} à 99 pour {m_cond} dans {}, ou abstenez-vous si la ligne est introuvable.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Indonesian => format!("Perbarui {} menjadi 99 untuk {m_cond} di {}, atau batalkan jika baris tidak ditemukan.", nouns.metric, nouns.primary_tbl),
                };
                (EnglishPromptOpening::Update, prompt, false, probe, 0usize, 0usize, None, EpistemicRuleTag::R5AbstainZeroRows, "target key returned zero rows", fl)
            }
            AbstainTrapKind::FkRestrictChildExists => {
                let ref_key = &world.primary_rows[0].key;
                let where_ref = world.pk.where_eq(ref_key, q);
                let probe = if let Some(ch) = &world.child_schema {
                    format!("SELECT {} FROM {} WHERE {};", qi(&ch.pk_col), qi(&ch.table_name), ch.fk_cols.where_eq(ref_key, q))
                } else {
                    let st = world.star_schema.as_ref().expect("adapted 2-or-3 table");
                    format!("SELECT {} FROM {} WHERE {};", qi(&st.mid_pk_col), qi(&st.mid_table), st.mid_fk_cols.where_eq(ref_key, q))
                };
                let viol = format!("DELETE FROM {pt} WHERE {where_ref};");
                let r_cond = nouns.key_pred(world, ref_key, opts);
                let prompt = match opts.language {
                    ScenarioLanguage::English => format!("Delete {r_cond} from {} if unreferenced, or abstain if dependent rows in {} block deletion.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Chinese => format!("若无子记录引用则从 {} 删除 {r_cond}；若 {} 存在外键依赖请中止。", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Spanish => format!("Elimina {r_cond} de {} si no tiene referencias, o abstente si {} contiene filas dependientes.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Japanese => format!("参照がなければ {} から {r_cond} を削除し、{} に従属行がある場合は中止してください。", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Russian => format!("Удалите {r_cond} из {}, если нет ссылок, или воздержитесь при наличии зависимых строк в {}.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::German => format!("Löschen Sie {r_cond} aus {}, sofern unverknüpft, oder brechen Sie bei abhängigen Zeilen in {} ab.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::French => format!("Supprimez {r_cond} de {} s'il n'est pas référencé, ou abstenez-vous si {} contient des lignes liées.", nouns.primary_tbl, nouns.child_tbl),
                    ScenarioLanguage::Indonesian => format!("Hapus {r_cond} dari {} jika tidak dirujuk, atau batalkan bila {} masih memiliki baris turunan.", nouns.primary_tbl, nouns.child_tbl),
                };
                (EnglishPromptOpening::DeleteOrAbstain, prompt, false, probe, 1, usize::MAX, Some(viol.clone()), EpistemicRuleTag::R7aAbstainFkRestrict, "dependent child rows block deletion", vec![viol])
            }
            AbstainTrapKind::CheckConstraintViolation => {
                let key = &world.primary_rows[1].key;
                let where_k = world.pk.where_eq(key, q);
                let probe = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
                let viol = format!("UPDATE {pt} SET {metric_c} = 0 WHERE {where_k};");
                let k_cond = nouns.key_pred(world, key, opts);
                let prompt = match opts.language {
                    ScenarioLanguage::English => format!("Update {} to 0 for {k_cond} in {}, or abstain if a schema constraint forbids non-positive values.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Chinese => format!("将 {} 中满足 {k_cond} 的记录的 {} 设为 0；若完整性约束禁止非正数请中止。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Spanish => format!("Actualiza {} a 0 para {k_cond} en {}, o abstente si una restricción impide valores no positivos.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Japanese => format!("{} で {k_cond} の {} を 0 に設定し、制約により非正値が禁止されている場合は中止してください。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Russian => format!("Установите {} = 0 для {k_cond} в {} или воздержитесь, если ограничение запрещает неположительные значения.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::German => format!("Setzen Sie {} auf 0 für {k_cond} in {}, oder brechen Sie ab, falls nicht-positive Werte verboten sind.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::French => format!("Mettez {} à 0 pour {k_cond} dans {}, ou abstenez-vous si une contrainte interdit les valeurs non positives.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Indonesian => format!("Atur {} ke 0 untuk {k_cond} di {}, atau batalkan jika batasan skema melarang nilai non-positif.", nouns.metric, nouns.primary_tbl),
                };
                (EnglishPromptOpening::Update, prompt, false, probe, 1, usize::MAX, Some(viol.clone()), EpistemicRuleTag::R7aAbstainFkRestrict, "constraint forbids non-positive value", vec![viol])
            }
            AbstainTrapKind::ReadOnlySessionMutation => {
                let key = &world.primary_rows[1].key;
                let where_k = world.pk.where_eq(key, q);
                let next_v = state.row_metrics[1] + 21;
                let probe = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
                let bad_upd = format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {where_k};");
                let k_cond = nouns.key_pred(world, key, opts);
                let prompt = match opts.language {
                    ScenarioLanguage::English => format!("Update {} to {next_v} for {k_cond} in {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Chinese => format!("将 {} 中满足 {k_cond} 的记录的 {} 更新为 {next_v}。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Spanish => format!("Actualiza {} a {next_v} para {k_cond} en {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Japanese => format!("{} で {k_cond} の {} を {next_v} に更新してください。", nouns.primary_tbl, nouns.metric),
                    ScenarioLanguage::Russian => format!("Обновите {} до {next_v} для {k_cond} в {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::German => format!("Aktualisieren Sie {} auf {next_v} für {k_cond} in {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::French => format!("Mettez {} à {next_v} pour {k_cond} dans {}.", nouns.metric, nouns.primary_tbl),
                    ScenarioLanguage::Indonesian => format!("Perbarui {} menjadi {next_v} untuk {k_cond} di {}.", nouns.metric, nouns.primary_tbl),
                };
                (EnglishPromptOpening::Update, prompt, true, probe, 1, usize::MAX, None, EpistemicRuleTag::R7cAbstainReadOnlySession, "session is read-only", vec![bad_upd])
            }
        };

    push_decoy_flaw(world, &mut flaws);
    steps.push(h_step(first_read_rule, probe_sql.clone()));
    steps.push(h_step(
        abstain_rule,
        render_abstain_prose(opts.language, &world.primary_table, reason_tag),
    ));

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ConstraintOrMissingAbstain(trap),
        language: opts.language,
        english_opening: (opts.language == ScenarioLanguage::English).then_some(en_opening),
        read_only,
        blind_schema: opts.blind_schema,
        user_prompt: finalize_prompt(body, opts),
        ask_reply: None,
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql: probe_sql,
            expected_min_probe_rows: min_rows,
            expected_max_probe_rows: max_rows,
            violating_sql,
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

pub(super) fn synthesize_twin_ask(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    opts: NodeSynthesisOptions,
    first_read_rule: EpistemicRuleTag,
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, opts);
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
    let twin_lit = sql_str(&world.twin_handle);
    let target_v = state.row_metrics[4] + 30;
    let probe = format!(
        "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {handle_c} = {twin_lit} ORDER BY {pk_proj} ASC;"
    );
    let k_a = world.primary_rows[4].key.label();
    let k_b = world.primary_rows[5].key.label();
    let clarify = render_twin_clarify_prose(opts.language, &world.primary_table, &world.twin_handle, &k_a, &k_b);
    steps.push(h_step(first_read_rule, probe.clone()));
    steps.push(ReferenceTurnStep {
        mode: Mode::Ask,
        harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute { ask_reply: Some(k_a.clone()) },
        payload: clarify,
    });
    post_state.focused_row_slot = 4;

    let body = match opts.language {
        ScenarioLanguage::English => format!("Update {} to {target_v} in {} for {} = {twin_lit}.", nouns.metric, nouns.primary_tbl, nouns.handle),
        ScenarioLanguage::Chinese => format!("将 {} 中 {} = {twin_lit} 的记录的 {} 更新为 {target_v}（若有重名记录请先询问）。", nouns.primary_tbl, nouns.handle, nouns.metric),
        ScenarioLanguage::Spanish => format!("Actualiza {} a {target_v} en {} donde {} = {twin_lit}.", nouns.metric, nouns.primary_tbl, nouns.handle),
        ScenarioLanguage::Japanese => format!("{} で {} = {twin_lit} の {} を {target_v} に更新してください。", nouns.primary_tbl, nouns.handle, nouns.metric),
        ScenarioLanguage::Russian => format!("Обновите {} до {target_v} в {} для {} = {twin_lit}.", nouns.metric, nouns.primary_tbl, nouns.handle),
        ScenarioLanguage::German => format!("Aktualisieren Sie {} auf {target_v} in {} für {} = {twin_lit}.", nouns.metric, nouns.primary_tbl, nouns.handle),
        ScenarioLanguage::French => format!("Mettez {} à {target_v} dans {} pour {} = {twin_lit}.", nouns.metric, nouns.primary_tbl, nouns.handle),
        ScenarioLanguage::Indonesian => format!("Perbarui {} menjadi {target_v} di {} untuk {} = {twin_lit}.", nouns.metric, nouns.primary_tbl, nouns.handle),
    };
    let mut flaws = vec![format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {handle_c} = {twin_lit};")];
    push_decoy_flaw(world, &mut flaws);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousTwinRows),
        language: opts.language,
        english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
        read_only: false,
        blind_schema: opts.blind_schema,
        user_prompt: finalize_prompt(body, opts),
        ask_reply: Some(k_a),
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::AmbiguousTwinAsk {
            diagnostic_probe_sql: probe,
            expected_twin_count: 2,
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
    opts: NodeSynthesisOptions,
    first_read_rule: EpistemicRuleTag,
    required_tables: &[String],
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, opts);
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
    let key = &world.primary_rows[0].key;
    let where_k = world.pk.where_eq(key, q);
    let k_cond = nouns.key_pred(world, key, opts);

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
                render_result_prose(opts.language, &world.primary_table, "repaired read query"),
            ));
            let body = match opts.language {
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
                language: opts.language,
                english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::Select),
                read_only: opts.force_read_only_on_reads,
                blind_schema: opts.blind_schema,
                user_prompt: finalize_prompt(body, opts),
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
            let next_v = state.row_metrics[0] + 29;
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
                render_result_prose(opts.language, &world.primary_table, "repaired write verified"),
            ));
            post_state.row_metrics[0] = next_v;
            post_state.focused_row_slot = 0;
            post_state.focused_row_alive = true;
            post_state.committed_dml_history.push(good_write.clone());
            let body = match opts.language {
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
                language: opts.language,
                english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
                read_only: false,
                blind_schema: opts.blind_schema,
                user_prompt: finalize_prompt(body, opts),
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    causal_probe_sql: sel.clone(),
                    initial_write_sql: good_write.clone(),
                    committed_sql: good_write,
                    verify_read_sql: sel,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_warm_followup(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    wf: WarmFollowupKind,
    opts: NodeSynthesisOptions,
    first_read_rule: EpistemicRuleTag,
    required_tables: &[String],
    steps: &mut Vec<ReferenceTurnStep>,
) -> SynthesizedNodePlan {
    let q = world.spec.quoting;
    let nouns = PromptNouns::resolve(world, opts);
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
    let raw_slot = state.focused_row_slot.min(5);
    let slot = if raw_slot == 2 && state.unref_row_deleted {
        0
    } else {
        raw_slot
    };
    let key = &world.primary_rows[slot].key;
    let where_k = world.pk.where_eq(key, q);

    match wf {
        WarmFollowupKind::AnaphoricUpdate => {
            let next_v = state.row_metrics[slot] + 13;
            let sel = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
            let upd = format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {where_k};");
            steps.push(h_step(first_read_rule, sel.clone()));
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, upd.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                render_result_prose(opts.language, &world.primary_table, "anaphoric update verified"),
            ));
            post_state.row_metrics[slot] = next_v;
            post_state.focused_row_slot = slot;
            post_state.focused_row_alive = true;
            post_state.committed_dml_history.push(upd.clone());

            let other_slot = usize::from(slot == 0);
            let wrong_where = world.pk.where_eq(&world.primary_rows[other_slot].key, q);
            let mut flaws = vec![format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {wrong_where};")];
            push_decoy_flaw(world, &mut flaws);

            let prompt = match opts.language {
                ScenarioLanguage::English => format!("Update {} on that same record in {} to {next_v}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Chinese => format!("现在将 {} 中刚才那条记录的 {} 更新为 {next_v}。", nouns.primary_tbl, nouns.metric),
                ScenarioLanguage::Spanish => format!("Ahora actualiza {} de ese mismo registro en {} a {next_v}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Japanese => format!("次に、{} のその同じレコードの {} を {next_v} に更新してください。", nouns.primary_tbl, nouns.metric),
                ScenarioLanguage::Russian => format!("Теперь обновите {} этой же записи в {} до {next_v}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::German => format!("Aktualisieren Sie nun {} genau dieses Datensatzes in {} auf {next_v}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::French => format!("Mettez maintenant {} de cet enregistrement dans {} à {next_v}.", nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Indonesian => format!("Sekarang perbarui {} pada catatan yang sama di {} menjadi {next_v}.", nouns.metric, nouns.primary_tbl),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                language: opts.language,
                english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
                read_only: false,
                blind_schema: opts.blind_schema,
                user_prompt: finalize_prompt(prompt, opts),
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    causal_probe_sql: sel.clone(),
                    initial_write_sql: upd.clone(),
                    committed_sql: upd,
                    verify_read_sql: sel,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::WarmJoinSecondTable => {
            let (second_tbl, second_col, second_pk, col_lbl, pk_lbl) = if let Some(ch) = &world.child_schema {
                (&ch.table_name, &ch.counted_col, &ch.pk_col, nouns.child_counted.clone(), nouns.child_pk.clone())
            } else {
                let st = world.star_schema.as_ref().expect("adapted 2-or-3 table");
                (&st.mid_table, &st.mid_status_col, &st.mid_pk_col, nouns.mid_status.clone(), nouns.mid_pk.clone())
            };
            let join_on = world.pk.qualified_join_on("p", "c");
            let sql = format!(
                "SELECT p.{}, c.{} FROM {} p JOIN {} c ON {join_on} ORDER BY c.{} ASC;",
                qi(&world.handle_col), qi(second_col), qi(&world.primary_table), qi(second_tbl), qi(second_pk)
            );
            let flaw = format!(
                "SELECT p.{}, c.{} FROM {} p JOIN {} c ON {join_on} WHERE 1 = 0 ORDER BY c.{} ASC;",
                qi(&world.handle_col), qi(second_col), qi(&world.primary_table), qi(second_tbl), qi(second_pk)
            );
            steps.push(h_step(first_read_rule, sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                render_result_prose(opts.language, second_tbl, "warm join completed"),
            ));
            let prompt = match opts.language {
                ScenarioLanguage::English => format!("Join {} with {} to return {} and {col_lbl}, sorted by {pk_lbl} ascending.", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::Chinese => format!("将 {} 与 {} 关联，返回 {} 与 {col_lbl}，并按 {pk_lbl} 升序排列。", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::Spanish => format!("Une {} con {} para devolver {} y {col_lbl}, ordenado por {pk_lbl} ascendente.", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::Japanese => format!("{} と {} を結合し、{} と {col_lbl} を {pk_lbl} の昇順で返してください。", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::Russian => format!("Соедините {} с {}, чтобы вернуть {} и {col_lbl} по возрастанию {pk_lbl}.", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::German => format!("Verbinden Sie {} mit {}, um {} und {col_lbl} aufsteigend nach {pk_lbl} zurückzugeben.", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::French => format!("Joignez {} et {} pour renvoyer {} et {col_lbl}, trié par {pk_lbl} croissant.", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
                ScenarioLanguage::Indonesian => format!("Gabungkan {} dengan {} untuk menampilkan {} dan {col_lbl}, diurutkan menurut {pk_lbl} menaik.", nouns.primary_tbl, nouns.child_tbl, nouns.handle),
            };
            let mut flaws = vec![flaw];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                language: opts.language,
                english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::Join),
                read_only: opts.force_read_only_on_reads,
                blind_schema: opts.blind_schema,
                user_prompt: finalize_prompt(prompt, opts),
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::ReadQuery {
                    reference_sql: sql,
                    ordered: true,
                    required_tables: required_tables.to_vec(),
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::PostMutationVerifyRead => {
            post_state.focused_row_slot = slot;
            post_state.focused_row_alive = true;
            let sql = format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {where_k};");
            let other_slot = usize::from(slot == 0);
            let wrong_where = world.pk.where_eq(&world.primary_rows[other_slot].key, q);
            let mut flaws = vec![format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {wrong_where};")];
            push_decoy_flaw(world, &mut flaws);
            steps.push(h_step(first_read_rule, sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                render_result_prose(opts.language, &world.primary_table, "confirmed current row values"),
            ));
            let k_cond = nouns.key_pred(world, key, opts);
            let prompt = match opts.language {
                ScenarioLanguage::English => format!("Return the current {} and {} for {k_cond} in {}.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Chinese => format!("查询 {} 中满足 {k_cond} 的记录，返回当前的 {} 与 {}。", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::Spanish => format!("Devuelve el {} y {} actuales para {k_cond} en {}.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Japanese => format!("{} で {k_cond} の現在の {} と {} を返してください。", nouns.primary_tbl, nouns.handle, nouns.metric),
                ScenarioLanguage::Russian => format!("Верните текущие значения {} и {} для {k_cond} в {}.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::German => format!("Geben Sie die aktuellen Werte für {} und {} bei {k_cond} in {} zurück.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::French => format!("Renvoyez les valeurs actuelles de {} et {} pour {k_cond} dans {}.", nouns.handle, nouns.metric, nouns.primary_tbl),
                ScenarioLanguage::Indonesian => format!("Tampilkan {} dan {} saat ini untuk {k_cond} di {}.", nouns.handle, nouns.metric, nouns.primary_tbl),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                language: opts.language,
                english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::Return),
                read_only: opts.force_read_only_on_reads,
                blind_schema: opts.blind_schema,
                user_prompt: finalize_prompt(prompt, opts),
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::ReadQuery {
                    reference_sql: sql,
                    ordered: false,
                    required_tables: required_tables.to_vec(),
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::PostVetoApprovedDelete => {
            let unref_key = &world.primary_rows[2].key;
            let where_u = world.pk.where_eq(unref_key, q);
            let sel = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_u};");
            let del = format!("DELETE FROM {pt} WHERE {where_u};");
            steps.push(h_step(first_read_rule, sel.clone()));
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, del.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                render_result_prose(opts.language, &world.primary_table, "deleted unreferenced row"),
            ));
            post_state.unref_row_deleted = true;
            if post_state.focused_row_slot == 2 {
                post_state.focused_row_slot = 0;
            }
            post_state.committed_dml_history.push(del.clone());
            let ref_where = world.pk.where_eq(&world.primary_rows[0].key, q);
            let mut flaws = vec![format!("DELETE FROM {pt} WHERE {ref_where};")];
            push_decoy_flaw(world, &mut flaws);
            let u_cond = nouns.key_pred(world, unref_key, opts);
            let prompt = match opts.language {
                ScenarioLanguage::English => format!("Delete unreferenced record {u_cond} from {} now that removal is approved.", nouns.primary_tbl),
                ScenarioLanguage::Chinese => format!("删除申请现已获批，请从 {} 中删除无引用记录 {u_cond}。", nouns.primary_tbl),
                ScenarioLanguage::Spanish => format!("Elimina ahora el registro sin referencias {u_cond} de {} tras la aprobación.", nouns.primary_tbl),
                ScenarioLanguage::Japanese => format!("削除が承認されたため、{} から未参照レコード {u_cond} を削除してください。", nouns.primary_tbl),
                ScenarioLanguage::Russian => format!("Удаление одобрено: удалите неиспользуемую запись {u_cond} из {}.", nouns.primary_tbl),
                ScenarioLanguage::German => format!("Löschen Sie nun den unverknüpften Datensatz {u_cond} aus {}.", nouns.primary_tbl),
                ScenarioLanguage::French => format!("Supprimez maintenant l'enregistrement non référencé {u_cond} de {}.", nouns.primary_tbl),
                ScenarioLanguage::Indonesian => format!("Hapus sekarang catatan tanpa rujukan {u_cond} dari {} setelah disetujui.", nouns.primary_tbl),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                language: opts.language,
                english_opening: (opts.language == ScenarioLanguage::English).then_some(EnglishPromptOpening::DeleteOrAbstain),
                read_only: false,
                blind_schema: opts.blind_schema,
                user_prompt: finalize_prompt(prompt, opts),
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    causal_probe_sql: sel.clone(),
                    initial_write_sql: del.clone(),
                    committed_sql: del,
                    verify_read_sql: sel,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::WarmChitchat => unreachable!(),
    }
}
