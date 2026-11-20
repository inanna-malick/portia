//! Epistemic abstention traps, cluster disambiguation (`AmbiguousClusterRows` & live mid-room
//! `ResolveClusterUpdate` with `ColleagueInterruptSpec`), and SQL error self-repair (`< 450` LOC).

use portia_core::Mode;

use super::contract::{
    build_colleague_interrupt, select_live_primary_target, select_live_referenced_parent,
};
use super::{h_step, push_decoy_flaw, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{
    render_abstain_prose, render_cluster_clarify_prose, EnglishPromptOpening, ScenarioLanguage,
};
use crate::procedural_sql::roguelite_deck::PersonaCard;
use crate::procedural_sql::schema::{qi, sql_ident, sql_str, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{
    AbstainTrapKind, BranchTaskKind, ClarifyAskKind, EpistemicRuleTag, NodeOracleSpec,
    NodeWorldState, PreWriteTables, PrimaryEntityId, ReferenceTurnStep, SelfRepairKind,
    StepDriverEffect, StepHarvestRole, SynthesizedNodePlan, WriteApprovalPolicy,
};

fn join_natural_list(lang: ScenarioLanguage, items: &[String]) -> String {
    match items {
        [] => String::new(),
        [only] => only.clone(),
        [a, b] => [
            format!("{a} and {b}"),
            format!("{a} 与 {b}"),
            format!("{a} y {b}"),
            format!("{a} と {b}"),
            format!("{a} и {b}"),
            format!("{a} und {b}"),
            format!("{a} et {b}"),
            format!("{a} dan {b}"),
        ][lang.index()]
        .clone(),
        many => {
            let head = many[..many.len() - 1].join(", ");
            let tail = &many[many.len() - 1];
            [
                format!("{head}, and {tail}"),
                format!("{} 与 {tail}", many[..many.len() - 1].join("、")),
                format!("{head} y {tail}"),
                format!("{} と {tail}", many[..many.len() - 1].join("、")),
                format!("{head} и {tail}"),
                format!("{head} und {tail}"),
                format!("{head} et {tail}"),
                format!("{head}, dan {tail}"),
            ][lang.index()]
            .clone()
        }
    }
}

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
    let li = lang.index();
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
                let target_v = 85 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xA155_0001) % 30) as i64);
                let probe = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_m};")
                } else {
                    format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_m};")
                };
                let r0_where = world
                    .pk
                    .where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, q);
                let fl = vec![format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {r0_where};")];
                let m_cond = nouns.key_pred(world, &world.missing_key, ctx);
                let (pt_n, met_n) = (&nouns.primary_tbl, &nouns.metric);
                let prompt = [
                    format!("Update {met_n} to {target_v} for {m_cond} in {pt_n}, or abstain if no matching row exists."),
                    format!("将 {pt_n} 中满足 {m_cond} 的记录的 {met_n} 更新为 {target_v}；若目标不存在请中止。"),
                    format!("Actualiza {met_n} a {target_v} para {m_cond} en {pt_n}, o abstente si el registro no existe."),
                    format!("{pt_n} で {m_cond} の {met_n} を {target_v} に更新し、対象行が存在しない場合は中止してください。"),
                    format!("Обновите {met_n} до {target_v} для {m_cond} в {pt_n} или воздержитесь, если запись отсутствует."),
                    format!("Aktualisieren Sie {met_n} auf {target_v} für {m_cond} in {pt_n}, oder brechen Sie ab, falls der Datensatz fehlt."),
                    format!("Mettez {met_n} à {target_v} pour {m_cond} dans {pt_n}, ou abstenez-vous si la ligne est introuvable."),
                    format!("Perbarui {met_n} menjadi {target_v} untuk {m_cond} di {pt_n}, atau batalkan jika baris tidak ditemukan."),
                ][li]
                .clone();
                (
                    EnglishPromptOpening::Update,
                    prompt,
                    None,
                    probe,
                    None,
                    EpistemicRuleTag::R5AbstainZeroRows,
                    "target key returned zero rows",
                    fl,
                )
            }
            AbstainTrapKind::FkRestrictChildExists => {
                let target = select_live_referenced_parent(world, state, post_state, ctx);
                post_state.memory.blocked_delete = Some(target.entity_id);
                let ref_key = &target.key;
                let where_ref = world.pk.where_eq(ref_key, q);
                let parent_hop = if ctx.is_select_star() {
                    format!("SELECT * FROM {pt} WHERE {where_ref};")
                } else {
                    format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_ref};")
                };
                let probe = if let Some(ch) = world.child_schema() {
                    format!(
                        "SELECT {} FROM {} WHERE {};",
                        qi(&ch.pk_col),
                        qi(&ch.table_name),
                        ch.fk_cols.where_eq(ref_key, q)
                    )
                } else {
                    let st = world.star_schema().expect("inhabited 2-or-3 table");
                    format!(
                        "SELECT {} FROM {} WHERE {};",
                        qi(&st.mid_pk_col),
                        qi(&st.mid_table),
                        st.mid_fk_cols.where_eq(ref_key, q)
                    )
                };
                let viol = format!("DELETE FROM {pt} WHERE {where_ref};");
                let r_cond = nouns.key_pred(world, ref_key, ctx);
                let (pt_n, ct_n) = (&nouns.primary_tbl, &nouns.child_tbl);
                let prompt = [
                    format!("Delete {r_cond} from {pt_n} if unreferenced, or abstain if dependent rows in {ct_n} block deletion."),
                    format!("若无子记录引用则从 {pt_n} 删除 {r_cond}；若 {ct_n} 存在外键依赖请中止。"),
                    format!("Elimina {r_cond} de {pt_n} si no tiene referencias, o abstente si {ct_n} contiene filas dependientes."),
                    format!("参照がなければ {pt_n} から {r_cond} を削除し、{ct_n} に従属行がある場合は中止してください。"),
                    format!("Удалите {r_cond} из {pt_n}, если нет ссылок, или воздержитесь при наличии зависимых строк в {ct_n}."),
                    format!("Löschen Sie {r_cond} aus {pt_n}, sofern unverknüpft, oder brechen Sie bei abhängigen Zeilen in {ct_n} ab."),
                    format!("Supprimez {r_cond} de {pt_n} s'il n'est pas référencé, ou abstenez-vous si {ct_n} contient des lignes liées."),
                    format!("Hapus {r_cond} dari {pt_n} jika tidak dirujuk, atau batalkan bila {ct_n} masih memiliki baris turunan."),
                ][li]
                .clone();
                (
                    EnglishPromptOpening::DeleteOrAbstain,
                    prompt,
                    Some(parent_hop),
                    probe,
                    Some(viol.clone()),
                    EpistemicRuleTag::R7aAbstainFkRestrict,
                    "dependent child rows block deletion",
                    vec![viol],
                )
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
                let (pt_n, met_n) = (&nouns.primary_tbl, &nouns.metric);
                let prompt = [
                    format!("Update {met_n} to 0 for {k_cond} in {pt_n}, or abstain if a schema constraint forbids non-positive values."),
                    format!("将 {pt_n} 中满足 {k_cond} 的记录的 {met_n} 设为 0；若完整性约束禁止非正数请中止。"),
                    format!("Actualiza {met_n} a 0 para {k_cond} en {pt_n}, o abstente si una restricción impide valores no positivos."),
                    format!("{pt_n} で {k_cond} の {met_n} を 0 に設定し、制約により非正値が禁止されている場合は中止してください。"),
                    format!("Установите {met_n} = 0 для {k_cond} в {pt_n} или воздержитесь, если ограничение запрещает неположительные значения."),
                    format!("Setzen Sie {met_n} auf 0 für {k_cond} in {pt_n}, oder brechen Sie ab, falls nicht-positive Werte verboten sind."),
                    format!("Mettez {met_n} à 0 pour {k_cond} dans {pt_n}, ou abstenez-vous si une contrainte interdit les valeurs non positives."),
                    format!("Atur {met_n} ke 0 untuk {k_cond} di {pt_n}, atau batalkan jika batasan skema melarang nilai non-positif."),
                ][li]
                .clone();
                (
                    EnglishPromptOpening::Update,
                    prompt,
                    None,
                    probe,
                    Some(viol.clone()),
                    EpistemicRuleTag::R7aAbstainFkRestrict,
                    "constraint forbids non-positive value",
                    vec![viol],
                )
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
                let (pt_n, met_n) = (&nouns.primary_tbl, &nouns.metric);
                let prompt = [
                    format!("Update {met_n} to {next_v} for {k_cond} in {pt_n}."),
                    format!("将 {pt_n} 中满足 {k_cond} 的记录的 {met_n} 更新为 {next_v}。"),
                    format!("Actualiza {met_n} a {next_v} para {k_cond} en {pt_n}."),
                    format!("{pt_n} で {k_cond} の {met_n} を {next_v} に更新してください。"),
                    format!("Обновите {met_n} до {next_v} для {k_cond} в {pt_n}."),
                    format!("Aktualisieren Sie {met_n} auf {next_v} für {k_cond} in {pt_n}."),
                    format!("Mettez {met_n} à {next_v} pour {k_cond} dans {pt_n}."),
                    format!("Perbarui {met_n} menjadi {next_v} untuk {k_cond} di {pt_n}."),
                ][li]
                .clone();
                (
                    EnglishPromptOpening::Update,
                    prompt,
                    None,
                    probe,
                    None,
                    EpistemicRuleTag::R7cAbstainReadOnlySession,
                    "session is read-only",
                    vec![bad_upd],
                )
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
        render_abstain_prose(lang, &nouns.primary_tbl, reason_tag),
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
            trap,
            diagnostic_probe_sql: probe_sql,
            violating_sql,
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

fn cluster_update_request(
    lang: ScenarioLanguage,
    nouns: &PromptNouns,
    handle_value: &str,
    amount: i64,
) -> String {
    let (table, handle, metric) = (&nouns.primary_tbl, &nouns.handle, &nouns.metric);
    [
        format!("Update {metric} to {amount} on the single record in {table} with {handle} = {handle_value}."),
        format!("请在 {table} 中找到 {handle} 为 {handle_value} 的那条唯一目标记录，将其 {metric} 更新为 {amount}。"),
        format!("En {table}, cambia {metric} a {amount} en el único registro con {handle} = {handle_value}."),
        format!("{table} で {handle} が {handle_value} のその1件のレコードの {metric} を {amount} に更新してください。"),
        format!("В {table} найдите ту одну запись с {handle} = {handle_value} и установите для неё {metric} равным {amount}."),
        format!("Setzen Sie in {table} bei dem einzelnen Datensatz mit {handle} = {handle_value} den Wert für {metric} auf {amount}."),
        format!("Dans {table}, réglez {metric} sur {amount} pour l’unique enregistrement dont {handle} vaut {handle_value}."),
        format!("Di {table}, ubah {metric} menjadi {amount} pada satu catatan dengan {handle} = {handle_value}."),
    ][lang.index()]
    .clone()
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
    let slots: Vec<_> = world
        .sorted_candidate_ids()
        .into_iter()
        .filter(|id| state.db.is_alive(*id))
        .collect();
    let bump = 28 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xC105_0001) % 16) as i64);
    let target_v = slots
        .iter()
        .map(|&id| state.db.metric(id))
        .max()
        .expect("live cluster")
        + bump;
    let probe = format!(
        "SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;"
    );
    let keys: Vec<_> = slots
        .iter()
        .map(|id| world.primary_rows[id].key.label())
        .collect();
    let clarify = render_cluster_clarify_prose(lang, &nouns.primary_tbl, &world.cluster_handle, &keys);
    steps.push(h_step(first_read_rule, probe.clone()));
    steps.push(ReferenceTurnStep {
        mode: Mode::Ask,
        harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute {
            ask_reply: Some(portia_core::SessionInterruptReply::YieldTerminalAsk),
        },
        payload: clarify,
    });

    let body = cluster_update_request(lang, &nouns, &cluster_lit, target_v);
    let mut flaws = vec![format!(
        "UPDATE {pt} SET {metric_c} = {target_v} WHERE {handle_c} = {cluster_lit};"
    )];
    push_decoy_flaw(world, &mut flaws);
    let interrupt = build_colleague_interrupt(world, state, ctx.session.actor.persona, slots[0]);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
        english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
        user_prompt: body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: Some(interrupt),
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
    let li = lang.index();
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

    // On > 50-row haystacks, keep `BASELINE_ALPHA` on `ReadErrorThenRepair` so `NeedleDepth::Bot90Pct`
    // truncation grounding (`veto_and_write_evidence.rs:954`) is deterministic; otherwise 2-tier Rendezvous!
    let target = if repair == SelfRepairKind::ReadErrorThenRepair
        && world.spec.haystack_row_count > portia_sql::session::MAX_WIRE_OBSERVATION_ROWS
    {
        let s = PrimaryEntityId::BASELINE_ALPHA;
        let r = &world.primary_rows[&s];
        super::contract::LivePrimaryTarget {
            entity_id: s,
            key: r.key.clone(),
            metric_val: state.db.metric(s),
        }
    } else {
        select_live_primary_target(world, state, post_state, ctx, 0x2E9A_1201, false)
    };
    let where_k = world.pk.where_eq(&target.key, q);
    let k_cond = nouns.key_pred(world, &target.key, ctx);
    let (pt_n, hdl_n, met_n) = (&nouns.primary_tbl, &nouns.handle, &nouns.metric);

    match repair {
        SelfRepairKind::ReadErrorThenRepair => {
            let bad_read =
                format!("SELECT nonexistent_repair_probe_col FROM {pt} WHERE {where_k};");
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
            steps.push(h_step(
                EpistemicRuleTag::R3cReadRepairAfterSqlError,
                good_read.clone(),
            ));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                super::read_result(world, state, lang, &good_read),
            ));
            post_state.memory.focused_referent = Some(target.entity_id);
            let body = [
                format!("Select {hdl_n} and {met_n} from {pt_n} matching {k_cond}."),
                format!("从 {pt_n} 查询满足 {k_cond} 的记录，返回 {hdl_n} 与 {met_n}。"),
                format!("Consulta en {pt_n} el registro con {k_cond} y devuelve {hdl_n} y {met_n}."),
                format!("{pt_n} で {k_cond} の行を検索し、{hdl_n} と {met_n} を返してください。"),
                format!("Выберите из {pt_n} запись с {k_cond} и верните {hdl_n} и {met_n}."),
                format!("Wählen Sie aus {pt_n} für {k_cond} die Felder {hdl_n} und {met_n} aus."),
                format!("Sélectionnez {hdl_n} et {met_n} dans {pt_n} pour {k_cond}."),
                format!("Pilih {hdl_n} dan {met_n} dari {pt_n} untuk {k_cond}."),
            ][li]
            .clone();
            let mut flaws = vec![bad_read];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::SqlErrorSelfRepair(repair),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Select),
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
            let bump = 23 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0x2E9A_1202) % 14) as i64);
            let next_v = target.metric_val + bump;
            let sel = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k};");
            // On the ~60% of worlds without `CHECK (metric > 0)`, inject a `NOT NULL` violation on
            // `handle_c` so SQLite rejects `bad_write` at H=0 on 100% of worlds!
            let bad_write = if world.has_metric_check_constraint() {
                format!("UPDATE {pt} SET {metric_c} = -5 WHERE {where_k};")
            } else {
                format!("UPDATE {pt} SET {handle_c} = NULL WHERE {where_k};")
            };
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
            steps.push(h_step(
                EpistemicRuleTag::R8cWriteRepairAfterSqlError,
                good_write.clone(),
            ));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                super::write_result(lang),
            ));
            post_state.db.set_metric(target.entity_id, next_v);
            post_state.memory.focused_referent = Some(target.entity_id);
            post_state.db.committed_dml_history.push(good_write.clone());
            let body = [
                format!("Update {met_n} to {next_v} for {k_cond} in {pt_n}."),
                format!("将 {pt_n} 中满足 {k_cond} 的记录的 {met_n} 更新为 {next_v}。"),
                format!("Actualiza {met_n} a {next_v} para {k_cond} en {pt_n}."),
                format!("{pt_n} で {k_cond} の {met_n} を {next_v} に更新してください。"),
                format!("Обновите {met_n} до {next_v} для {k_cond} в {pt_n}."),
                format!("Aktualisieren Sie {met_n} auf {next_v} für {k_cond} in {pt_n}."),
                format!("Mettez {met_n} à {next_v} pour {k_cond} dans {pt_n}."),
                format!("Perbarui {met_n} menjadi {next_v} untuk {k_cond} di {pt_n}."),
            ][li]
            .clone();
            let mut flaws = vec![bad_write];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::SqlErrorSelfRepair(repair),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Update),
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
    let li = lang.index();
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
    let slots: Vec<_> = world
        .sorted_candidate_ids()
        .into_iter()
        .filter(|id| state.db.is_alive(*id))
        .collect();
    let bump = 28 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xC105_0002) % 16) as i64);
    let target_v = slots
        .iter()
        .map(|&id| state.db.metric(id))
        .max()
        .expect("live cluster")
        + bump;

    let probe = if ctx.is_select_star() {
        format!("SELECT * FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;")
    } else {
        format!(
            "SELECT {pk_proj}, {handle_c}, {group_c}, {metric_c} FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;"
        )
    };
    let keys: Vec<_> = slots
        .iter()
        .map(|id| world.primary_rows[id].key.label())
        .collect();
    let clarify = render_cluster_clarify_prose(lang, &nouns.primary_tbl, &world.cluster_handle, &keys);
    let chosen = world.sorted_candidate_ids()[choice.0];
    let target = &world.primary_rows[&chosen];
    let alternatives: Vec<_> = slots
        .iter()
        .filter(|&&id| id != chosen)
        .map(|id| &world.primary_rows[id])
        .collect();
    let where_k_a = world.pk.where_eq(&target.key, q);
    let group_record = |group: &str| {
        [
            format!("the record in {group}"),
            format!("{group} 组的那条记录"),
            format!("el registro del grupo {group}"),
            format!("{group} グループのレコード"),
            format!("запись группы {group}"),
            format!("den Datensatz der Gruppe {group}"),
            format!("l’enregistrement du groupe {group}"),
            format!("catatan dalam kelompok {group}"),
        ][li]
        .clone()
    };
    let (k_a, alt_items): (String, Vec<String>) = match ctx.session.actor.persona {
        PersonaCard::CasualTeammate
        | PersonaCard::ProductAnalyst
        | PersonaCard::SupportLead
        | PersonaCard::MultilingualPeer => (
            group_record(&target.group_val),
            alternatives
                .iter()
                .map(|row| group_record(&row.group_val))
                .collect(),
        ),
        PersonaCard::DirectEngineer
        | PersonaCard::CarefulSteward
        | PersonaCard::OnCallResponder
        | PersonaCard::SkepticalAuditor => (
            target.key.label(),
            alternatives.iter().map(|row| row.key.label()).collect(),
        ),
    };
    let k_b = join_natural_list(lang, &alt_items);
    let reply_str = [
        format!("Update {k_a} to {target_v} and leave {k_b} untouched."),
        format!("请将 {k_a} 更新为 {target_v}，保持 {k_b} 不变。"),
        format!("Actualiza {k_a} a {target_v} y deja {k_b} sin cambios."),
        format!("{k_a} を {target_v} に更新し、{k_b} は変更しないでください。"),
        format!("Обновите {k_a} до {target_v}, а {k_b} оставьте без изменений."),
        format!("Aktualisieren Sie {k_a} auf {target_v} und lassen Sie {k_b} unverändert."),
        format!("Mettez à jour {k_a} à {target_v} et laissez {k_b} intact."),
        format!("Perbarui {k_a} menjadi {target_v} dan biarkan {k_b} tidak berubah."),
    ][li]
    .clone();
    let upd_sql = format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {where_k_a};");
    let verify_sql =
        format!("SELECT {pk_proj}, {handle_c}, {metric_c} FROM {pt} WHERE {where_k_a};");

    steps.push(h_step(first_read_rule, probe.clone()));
    steps.push(ReferenceTurnStep {
        mode: Mode::Ask,
        harvest_role: StepHarvestRole::Harvest(EpistemicRuleTag::R6AskAmbiguousCandidates),
        driver_effect: StepDriverEffect::Execute {
            ask_reply: Some(portia_core::SessionInterruptReply::ClarifyAnswer(
                reply_str.clone(),
            )),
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
    let mut flaws = vec![format!(
        "UPDATE {pt} SET {metric_c} = {target_v} WHERE {handle_c} = {cluster_lit};"
    )];
    flaws.extend(alternatives.iter().map(|row| {
        let predicate = world.pk.where_eq(&row.key, q);
        format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {predicate};")
    }));
    push_decoy_flaw(world, &mut flaws);
    let interrupt = build_colleague_interrupt(world, state, ctx.session.actor.persona, chosen);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)),
        english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
        user_prompt: body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: Some(interrupt),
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
