//! Cluster disambiguation (`AmbiguousClusterRows` & live mid-room `ResolveClusterUpdate`) with
//! persona-invariant unquoted `group_val` [`ColleagueInterruptSpec`]s and `(key, group_val)` Ask prose.

use portia_core::Mode;

use super::contract::build_colleague_interrupt;
use super::live_state::LiveWorldState;
use super::{h_step, push_decoy_flaw, write_result, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{
    render_cluster_clarify_answer, render_cluster_clarify_prose, EnglishPromptOpening,
    ScenarioLanguage,
};
use crate::procedural_sql::schema::{sql_ident, sql_str, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, ClusterChoiceIndex, EpistemicRuleTag, NodeOracleSpec,
    NodeWorldState, PreWriteTables, ReferenceTurnStep, StepDriverEffect, StepHarvestRole,
    SynthesizedNodePlan, WriteApprovalPolicy,
};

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
    live: &LiveWorldState,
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
    let cands = live.cluster_candidates(world);
    let bump = 28 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xC105_0001) % 16) as i64);
    let target_v = cands
        .iter()
        .map(|r| r.metric_val)
        .max()
        .expect("live cluster")
        + bump;
    let probe = format!(
        "SELECT {pk_proj}, {handle_c}, {group_c}, {metric_c} FROM {pt} WHERE {handle_c} = {cluster_lit} ORDER BY {pk_proj} ASC;"
    );
    let pairs: Vec<(String, String)> = cands
        .iter()
        .map(|r| (r.key.label(), r.group_val.clone()))
        .collect();
    let clarify = render_cluster_clarify_prose(
        lang,
        &nouns.primary_tbl,
        &nouns.group,
        &world.cluster_handle,
        &pairs,
    );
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
    let interrupt = build_colleague_interrupt(world, live, ctx, &nouns, &cands[0].key);
    let reply = render_cluster_clarify_answer(ctx.channel(), lang, &cands[0].group_val, target_v);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::AmbiguousClusterRows),
        english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
        subagent_brief_style: None,
        user_prompt: body,
        canonical_spec: None,
        prompt_contract: Default::default(),
        colleague_interrupt: Some(interrupt),
        ask_reply: Some(reply),
        operator_policy: WriteApprovalPolicy::Approve,
        oracle: NodeOracleSpec::AmbiguousClusterAsk {
            diagnostic_probe_sql: probe,
            expected_cluster_count: cands.len(),
        },
        reference_steps: std::mem::take(steps),
        flawed_sql_candidates: flaws,
        post_state: post_state.clone(),
    }
}

pub(super) fn synthesize_cluster_resolve_update(
    choice: ClusterChoiceIndex,
    world: &ProceduralSqlWorld,
    live: &LiveWorldState,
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
    let cands = live.cluster_candidates(world);
    let bump = 28 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xC105_0002) % 16) as i64);
    let target_v = cands
        .iter()
        .map(|r| r.metric_val)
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
    let pairs: Vec<(String, String)> = cands
        .iter()
        .map(|r| (r.key.label(), r.group_val.clone()))
        .collect();
    let clarify = render_cluster_clarify_prose(
        lang,
        &nouns.primary_tbl,
        &nouns.group,
        &world.cluster_handle,
        &pairs,
    );
    let target = &cands[choice.0];
    let where_k_a = world.pk.where_eq(&target.key, q);
    let reply_str = render_cluster_clarify_answer(ctx.channel(), lang, &target.group_val, target_v);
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
        write_result(lang),
    ));

    post_state.memory.focused_referent = Some(target.to_focused());
    post_state.committed_dml_history.push(upd_sql.clone());

    let body = cluster_update_request(lang, &nouns, &cluster_lit, target_v);
    let mut flaws = vec![format!(
        "UPDATE {pt} SET {metric_c} = {target_v} WHERE {handle_c} = {cluster_lit};"
    )];
    flaws.extend(
        cands
            .iter()
            .filter(|r| r.key != target.key)
            .map(|row| {
                let predicate = world.pk.where_eq(&row.key, q);
                format!("UPDATE {pt} SET {metric_c} = {target_v} WHERE {predicate};")
            }),
    );
    push_decoy_flaw(world, &mut flaws);
    let interrupt = build_colleague_interrupt(world, live, ctx, &nouns, &target.key);

    SynthesizedNodePlan {
        task_kind: BranchTaskKind::ClarifyAsk(ClarifyAskKind::ResolveClusterUpdate(choice)),
        english_opening: (lang == ScenarioLanguage::English).then_some(EnglishPromptOpening::Update),
        subagent_brief_style: None,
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
