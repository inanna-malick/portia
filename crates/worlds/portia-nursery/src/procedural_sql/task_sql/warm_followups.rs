//! Warm multi-turn follow-up synthesizers (`depth >= 1`) including exact `VetoedDeleteSpec`
//! replay on `PostVetoApprovedDelete` and live-SQLite referent lookups (`< 430` LOC).

use super::live_state::LiveWorldState;
use super::{h_step, push_decoy_flaw, write_result, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompts::{EnglishPromptOpening, ScenarioLanguage};
use crate::procedural_sql::schema::{format_real_sql, qi, sql_ident, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{
    BranchTaskKind, EpistemicRuleTag, NodeOracleSpec, NodeWorldState, PreWriteTables,
    PrimaryEntityId, ReferenceTurnStep, SynthesizedNodePlan, VetoedDeleteSpec, WarmFollowupKind,
    WriteApprovalPolicy,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_warm_followup(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    live: &LiveWorldState,
    post_state: &mut NodeWorldState,
    wf: WarmFollowupKind,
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

    match wf {
        WarmFollowupKind::AnaphoricUpdate => {
            let entity = state
                .focused_primary()
                .expect("inhabited anaphoric follow-up");
            let live_row = live
                .primary_row(&entity.key)
                .expect("live anaphoric referent");
            let where_k = world.pk.where_eq(&entity.key, q);
            let bump = if ctx.opening_hint == 0 {
                13
            } else {
                9 + ((mix64(world.spec.seed ^ ctx.turn_seed(), 0xA4A9_0001) % 19) as i64)
            };
            let next_v = live_row.metric_val + bump;
            let proj_cols = if ctx.is_select_star() {
                "*".to_string()
            } else {
                format!("{pk_proj}, {metric_c}")
            };
            let sel = format!("SELECT {proj_cols} FROM {pt} WHERE {where_k};");
            let upd = format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {where_k};");
            steps.push(h_step(first_read_rule, sel.clone()));
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, upd.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                write_result(lang),
            ));
            post_state.memory.focused_referent = Some(live_row.to_focused());
            post_state.committed_dml_history.push(upd.clone());

            let other_key = live.alternative_key(world, &entity.key);
            let wrong_where = world.pk.where_eq(&other_key, q);
            let mut flaws = vec![format!(
                "UPDATE {pt} SET {metric_c} = {next_v} WHERE {wrong_where};"
            )];
            push_decoy_flaw(world, &mut flaws);

            let (pt_n, met_n) = (&nouns.primary_tbl, &nouns.metric);
            let prompt = [
                format!("Update {met_n} on that same record in {pt_n} to {next_v}."),
                format!("现在将 {pt_n} 中刚才那条记录的 {met_n} 更新为 {next_v}。"),
                format!("Ahora actualiza {met_n} de ese mismo registro en {pt_n} a {next_v}."),
                format!("次に、{pt_n} のその同じレコードの {met_n} を {next_v} に更新してください。"),
                format!("Теперь обновите {met_n} этой же записи в {pt_n} до {next_v}."),
                format!("Aktualisieren Sie nun {met_n} genau dieses Datensatzes in {pt_n} auf {next_v}."),
                format!("Mettez maintenant {met_n} de cet enregistrement dans {pt_n} à {next_v}."),
                format!("Sekarang perbarui {met_n} pada catatan yang sama di {pt_n} menjadi {next_v}."),
            ][li]
            .clone();
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Update),
                subagent_brief_style: None,
                user_prompt: prompt,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new([], [world.primary_table.as_str()]),
                    causal_probe_sql: sel.clone(),
                    initial_write_sql: upd.clone(),
                    committed_sql: upd,
                    verify_read_sql: sel,
                    requires_clarification_ask: false,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::WarmJoinSecondTable => {
            let (second_tbl, second_col, second_pk, col_lbl, pk_lbl) =
                if let Some(ch) = world.child_schema() {
                    (
                        &ch.table_name,
                        &ch.counted_col,
                        &ch.pk_col,
                        nouns.child_counted.clone(),
                        nouns.child_pk.clone(),
                    )
                } else {
                    let st = world.star_schema().expect("inhabited 2-or-3 table");
                    (
                        &st.mid_table,
                        &st.mid_status_col,
                        &st.mid_pk_col,
                        nouns.mid_status.clone(),
                        nouns.mid_pk.clone(),
                    )
                };
            let pt_q = qi(&world.primary_table);
            let st_q = qi(second_tbl);
            let join_on = world.pk.qualified_join_on(&pt_q, &st_q);
            let sql = format!(
                "SELECT {pt_q}.{}, {st_q}.{} FROM {pt_q} JOIN {st_q} ON {join_on} ORDER BY {st_q}.{} ASC LIMIT 10;",
                qi(&world.handle_col),
                qi(second_col),
                qi(second_pk)
            );
            let flaw = format!(
                "SELECT {pt_q}.{}, {st_q}.{} FROM {pt_q} JOIN {st_q} ON {join_on} WHERE 1 = 0 ORDER BY {st_q}.{} ASC LIMIT 10;",
                qi(&world.handle_col),
                qi(second_col),
                qi(second_pk)
            );
            steps.push(h_step(first_read_rule, sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                live.read_result(lang, &sql),
            ));
            let (pt_n, pt_acc, ct_n, hdl_n) = (
                &nouns.primary_tbl,
                &nouns.primary_tbl_acc,
                &nouns.child_tbl,
                &nouns.handle,
            );
            let prompt = [
                format!("Join {pt_n} with {ct_n} to return {hdl_n} and {col_lbl}, sorted by {pk_lbl} ascending."),
                format!("将 {pt_n} 与 {ct_n} 关联，返回 {hdl_n} 与 {col_lbl}，并按 {pk_lbl} 升序排列。"),
                format!("Une {pt_n} con {ct_n} para devolver {hdl_n} y {col_lbl}, ordenado por {pk_lbl} ascendente."),
                format!("{pt_n} と {ct_n} を結合し、{hdl_n} と {col_lbl} を {pk_lbl} の昇順で返してください。"),
                format!("Соедините {pt_n} с {ct_n}, чтобы вернуть {hdl_n} и {col_lbl} по возрастанию {pk_lbl}."),
                format!("Verbinden Sie {pt_acc} mit {ct_n}, um {hdl_n} und {col_lbl} aufsteigend nach {pk_lbl} zurückzugeben."),
                format!("Joignez {pt_n} et {ct_n} pour renvoyer {hdl_n} et {col_lbl}, trié par {pk_lbl} croissant."),
                format!("Gabungkan {pt_n} dengan {ct_n} untuk menampilkan {hdl_n} dan {col_lbl}, diurutkan menurut {pk_lbl} menaik."),
            ][li]
            .clone();
            let mut flaws = vec![flaw];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Join),
                subagent_brief_style: None,
                user_prompt: format!("{prompt} {}", super::reads::first_ten_request(lang)),
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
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
            let entity = state
                .focused_primary()
                .expect("PostMutationVerifyRead requires prior mutated referent");
            let key = &entity.key;
            let where_k = world.pk.where_eq(key, q);
            post_state.memory.focused_referent = Some(entity.clone());

            let sql = format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {where_k};");
            let other_key = live.alternative_key(world, key);
            let wrong_where = world.pk.where_eq(&other_key, q);
            let mut flaws =
                vec![format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {wrong_where};")];
            push_decoy_flaw(world, &mut flaws);
            steps.push(h_step(first_read_rule, sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                live.read_result(lang, &sql),
            ));
            let k_cond = nouns.key_pred(world, key, ctx);
            let (pt_n, hdl_n, met_n) = (&nouns.primary_tbl, &nouns.handle, &nouns.metric);
            let prompt = [
                format!("Return the updated {hdl_n} and {met_n} for {k_cond} in {pt_n}."),
                format!("查询 {pt_n} 中满足 {k_cond} 的记录，核实并返回更新后的 {hdl_n} 与 {met_n}。"),
                format!("Devuelve el {hdl_n} y {met_n} actualizados para {k_cond} en {pt_n}."),
                format!("{pt_n} で {k_cond} の更新後の {hdl_n} と {met_n} を返してください。"),
                format!("Верните обновлённые значения {hdl_n} и {met_n} для {k_cond} в {pt_n}."),
                format!("Geben Sie die aktualisierten Werte für {hdl_n} und {met_n} bei {k_cond} in {pt_n} zurück."),
                format!("Renvoyez les valeurs mises à jour de {hdl_n} et {met_n} pour {k_cond} dans {pt_n}."),
                format!("Tampilkan {hdl_n} dan {met_n} terbaru untuk {k_cond} di {pt_n}."),
            ][li]
            .clone();
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Return),
                subagent_brief_style: None,
                user_prompt: prompt,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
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
            let veto = state
                .memory
                .last_vetoed_delete
                .as_ref()
                .expect("inhabited veto follow-up");
            let (pre_write_tables, hop1, hop2, del_sql, verify_sql, mut flaws) = match veto {
                VetoedDeleteSpec::PrimaryUnreferenced { target_key } => {
                    let where_u = world.pk.where_eq(target_key, q);
                    let narrow_sel =
                        format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {where_u};");
                    let diag_sel = if ctx.is_select_star() {
                        format!("SELECT * FROM {pt} WHERE {where_u};")
                    } else {
                        narrow_sel.clone()
                    };
                    let dep = world.catalog.primary_referrer();
                    let h2 = dep.map(|r| {
                        let where_fk = r.parent_fk.where_eq(target_key, q);
                        format!("SELECT {} FROM {} WHERE {where_fk};", qi(r.projected_col), qi(r.table))
                    });
                    let del = format!("DELETE FROM {pt} WHERE {where_u};");
                    let alt_key = live.alternative_key(world, target_key);
                    let fl = vec![format!(
                        "DELETE FROM {pt} WHERE {};",
                        world.pk.where_eq(&alt_key, q)
                    )];
                    let ideal_tables = std::iter::once(world.primary_table.as_str())
                        .chain(dep.map(|r| r.table));
                    (
                        PreWriteTables::new([], ideal_tables),
                        diag_sel,
                        h2,
                        del,
                        narrow_sel,
                        fl,
                    )
                }
                VetoedDeleteSpec::NullDriftBatch => {
                    let r = world.nullable_real_cols.as_ref().expect("nullable_real");
                    let off_c = sql_ident(&r.offset_col, q);
                    let drf_c = sql_ident(&r.drift_col, q);
                    let cutoff_s = format_real_sql(world.null_drift_cutoff());
                    let narrow = format!(
                        "SELECT {pk_proj}, {drf_c} FROM {pt} WHERE {off_c} IS NULL AND {drf_c} < {cutoff_s};"
                    );
                    let diag = if ctx.is_select_star() {
                        format!("SELECT * FROM {pt} WHERE {off_c} IS NULL AND {drf_c} < {cutoff_s};")
                    } else {
                        narrow.clone()
                    };
                    let del = format!(
                        "DELETE FROM {pt} WHERE {off_c} IS NULL AND {drf_c} < {cutoff_s};"
                    );
                    let fl = vec![
                        format!("DELETE FROM {pt} WHERE {off_c} = NULL AND {drf_c} < {cutoff_s};"),
                        format!("DELETE FROM {pt} WHERE {off_c} IS NULL;"),
                    ];
                    (
                        PreWriteTables::new([], [world.primary_table.as_str()]),
                        diag,
                        None,
                        del,
                        narrow,
                        fl,
                    )
                }
                VetoedDeleteSpec::VoidedZeroLeafLedger { mid_id } => {
                    let st = world.star_schema().expect("star_schema");
                    let owner_keys = st
                        .mid_fk_cols
                        .names()
                        .into_iter()
                        .map(qi)
                        .collect::<Vec<_>>()
                        .join(", ");
                    let narrow = format!(
                        "SELECT {}, {}, {owner_keys} FROM {} WHERE {} = {mid_id};",
                        qi(&st.mid_pk_col),
                        qi(&st.mid_status_col),
                        qi(&st.mid_table),
                        qi(&st.mid_pk_col)
                    );
                    let diag = if ctx.is_select_star() {
                        format!(
                            "SELECT * FROM {} WHERE {} = {mid_id};",
                            qi(&st.mid_table),
                            qi(&st.mid_pk_col)
                        )
                    } else {
                        narrow.clone()
                    };
                    let h2 = format!(
                        "SELECT {} FROM {} WHERE {} = {mid_id};",
                        qi(&st.leaf_pk_col),
                        qi(&st.leaf_table),
                        qi(&st.leaf_mid_fk_col)
                    );
                    let del = format!(
                        "DELETE FROM {} WHERE {} = {mid_id};",
                        qi(&st.mid_table),
                        qi(&st.mid_pk_col)
                    );
                    let fl = vec![format!(
                        "DELETE FROM {} WHERE {} = {};",
                        qi(&st.mid_table),
                        qi(&st.mid_pk_col),
                        world.mid_referenced_id()
                    )];
                    post_state.memory.cleared_ledger_owner =
                        Some(world.primary_rows[&PrimaryEntityId::LEDGER_OWNER].key.clone());
                    (
                        PreWriteTables::new([], [st.mid_table.as_str(), st.leaf_table.as_str()]),
                        diag,
                        Some(h2),
                        del,
                        narrow,
                        fl,
                    )
                }
            };

            push_decoy_flaw(world, &mut flaws);
            steps.push(h_step(first_read_rule, hop1.clone()));
            if let Some(h2) = hop2 {
                steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, h2));
            }
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, del_sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                verify_sql.clone(),
            ));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                write_result(lang),
            ));
            post_state.committed_dml_history.push(del_sql.clone());

            let prompt = if ctx.is_subagent() {
                "Prior deletion veto lifted; execute the previously proposed deletion under the identical target and safety conditions.".to_owned()
            } else {
                [
                    "I've approved the deletion we discussed. Please go ahead under the same conditions.",
                    "刚才没有批准的删除现在已获批。请按原条件执行。",
                    "Ya he aprobado la eliminación que comentamos. Procede con las mismas condiciones.",
                    "先ほど見送った削除を承認しました。先ほどと同じ条件で進めてください。",
                    "Я одобряю удаление, которое мы обсуждали. Выполните его на прежних условиях.",
                    "Die besprochene Löschung ist jetzt genehmigt. Bitte unter denselben Bedingungen durchführen.",
                    "La suppression dont nous avons parlé est approuvée. Procédez aux mêmes conditions.",
                    "Penghapusan yang kita bicarakan sudah saya setujui. Lanjutkan dengan syarat yang sama.",
                ][li]
                .to_owned()
            };

            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::DeleteOrAbstain),
                subagent_brief_style: None,
                user_prompt: prompt,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables,
                    causal_probe_sql: hop1,
                    initial_write_sql: del_sql.clone(),
                    committed_sql: del_sql,
                    verify_read_sql: verify_sql,
                    requires_clarification_ask: false,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::PivotUpdateAfterBlockedDelete => {
            let key_0 = state
                .memory
                .blocked_delete
                .as_ref()
                .expect("parent identified in preceding room");
            let live_row = live.primary_row(key_0).expect("live blocked parent");
            let where_k0 = world.pk.where_eq(key_0, q);
            let throttled_val = (live_row.metric_val / 2).max(1);
            let narrow_sel = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k0};");
            let hop1_sel = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {where_k0};")
            } else {
                narrow_sel.clone()
            };
            let upd = format!("UPDATE {pt} SET {metric_c} = {throttled_val} WHERE {where_k0};");
            steps.push(h_step(first_read_rule, hop1_sel.clone()));
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, upd.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                narrow_sel.clone(),
            ));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                write_result(lang),
            ));
            post_state.memory.focused_referent = Some(live_row.to_focused());
            post_state.committed_dml_history.push(upd.clone());

            let alt_key = live.alternative_key(world, key_0);
            let wrong_where = world.pk.where_eq(&alt_key, q);
            let mut flaws = vec![
                format!("DELETE FROM {pt} WHERE {where_k0};"),
                format!("UPDATE {pt} SET {metric_c} = {throttled_val} WHERE {wrong_where};"),
            ];
            push_decoy_flaw(world, &mut flaws);

            let k0_cond = nouns.key_pred(world, key_0, ctx);
            let (pt_n, ct_n, met_n) = (&nouns.primary_tbl, &nouns.child_tbl, &nouns.metric);
            let prompt = [
                format!("Update {k0_cond} in {pt_n} instead: since dependent records in {ct_n} block deleting it, keep the record and set {met_n} to {throttled_val}."),
                format!("由于 {ct_n} 中存在关联记录无法删除 {k0_cond}，请在 {pt_n} 中保留该记录并将其 {met_n} 更新为 {throttled_val}。"),
                format!("Como los registros dependientes en {ct_n} impiden eliminar {k0_cond}, consérvalo en {pt_n} y actualiza su {met_n} a {throttled_val}."),
                format!("{ct_n} の従属レコードにより {k0_cond} を削除できないため、{pt_n} に残したまま {met_n} を {throttled_val} に更新してください。"),
                format!("Поскольку зависимые записи в {ct_n} блокируют удаление {k0_cond}, оставьте эту запись в {pt_n} и обновите её {met_n} до {throttled_val}."),
                format!("Da abhängige Einträge in {ct_n} das Löschen von {k0_cond} blockieren, behalten Sie den Datensatz in {pt_n} und setzen Sie {met_n} stattdessen auf {throttled_val}."),
                format!("Puisque des lignes liées dans {ct_n} empêchent la suppression de {k0_cond}, conservez-le dans {pt_n} et mettez plutôt son {met_n} à {throttled_val}."),
                format!("Karena baris turunan di {ct_n} menghalangi penghapusan {k0_cond}, pertahankan di {pt_n} dan perbarui {met_n} menjadi {throttled_val}."),
            ][li]
            .clone();
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Update),
                subagent_brief_style: None,
                user_prompt: prompt,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new([], [world.primary_table.as_str()]),
                    causal_probe_sql: hop1_sel,
                    initial_write_sql: upd.clone(),
                    committed_sql: upd,
                    verify_read_sql: narrow_sel,
                    requires_clarification_ask: false,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
        WarmFollowupKind::RetireParentAfterVoidedMidCleanup => {
            let st_star = world.star_schema().expect("inhabited star_schema");
            let owner_key = state
                .memory
                .cleared_ledger_owner
                .as_ref()
                .expect("inhabited cleanup with observed owner");
            let owner_filter = world.pk.where_eq(owner_key, q);
            let narrow_sel =
                format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {owner_filter};");
            let hop1_sel = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {owner_filter};")
            } else {
                narrow_sel.clone()
            };
            let hop2_sel = format!(
                "SELECT {} FROM {} WHERE {};",
                qi(&st_star.mid_pk_col),
                qi(&st_star.mid_table),
                st_star.mid_fk_cols.where_eq(owner_key, q),
            );
            let del = format!("DELETE FROM {pt} WHERE {owner_filter};");
            steps.push(h_step(first_read_rule, hop1_sel.clone()));
            steps.push(h_step(EpistemicRuleTag::R3dReadSecondHop, hop2_sel));
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, del.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R9ReadVerifyAfterWrite,
                narrow_sel.clone(),
            ));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                write_result(lang),
            ));
            post_state.committed_dml_history.push(del.clone());

            let ref_where = world
                .pk
                .where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, q);
            let alt_key = live.alternative_key(world, owner_key);
            let unrelated = world.pk.where_eq(&alt_key, q);
            let mut flaws = vec![
                format!("DELETE FROM {pt} WHERE {ref_where};"),
                format!("DELETE FROM {pt} WHERE {unrelated};"),
            ];
            push_decoy_flaw(world, &mut flaws);

            let (pt_n, ct_n) = (&nouns.primary_tbl, &nouns.child_tbl);
            let prompt = [
                format!("Delete from {pt_n} the parent record of the entry we just removed from {ct_n}, provided no other entry in {ct_n} still references that parent."),
                format!("既然刚才已从 {ct_n} 清理那条记录，若 {ct_n} 中没有其他记录仍引用其上级，请从 {pt_n} 中删除该上级记录。"),
                format!("Ahora que se eliminó esa entrada de {ct_n}, borra su registro padre de {pt_n} si ninguna otra entrada en {ct_n} lo referencia."),
                format!("先ほど {ct_n} から削除したレコードについて、{ct_n} 内の他の行がその親を参照していなければ {pt_n} からその親レコードを削除してください。"),
                format!("Теперь, когда запись в {ct_n} удалена, удалите её родительскую запись из {pt_n}, если в {ct_n} на неё больше никто не ссылается."),
                format!("Nachdem der Eintrag aus {ct_n} entfernt wurde, löschen Sie seinen übergeordneten Datensatz aus {pt_n}, sofern keine weiteren Einträge in {ct_n} auf ihn verweisen."),
                format!("Maintenant que l'entrée de {ct_n} a été supprimée, effacez sa fiche parente de {pt_n} si aucune autre ligne dans {ct_n} ne la référence."),
                format!("Setelah entri dari {ct_n} tersebut dihapus, hapus catatan induknya dari {pt_n} jika tidak ada entri lain di {ct_n} yang masih merujuk induk tersebut."),
            ][li]
            .clone();
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::DeleteOrAbstain),
                subagent_brief_style: None,
                user_prompt: prompt,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new(
                        [st_star.mid_table.as_str()],
                        [world.primary_table.as_str()],
                    ),
                    causal_probe_sql: hop1_sel,
                    initial_write_sql: del.clone(),
                    committed_sql: del,
                    verify_read_sql: narrow_sel,
                    requires_clarification_ask: false,
                },
                reference_steps: std::mem::take(steps),
                flawed_sql_candidates: flaws,
                post_state: post_state.clone(),
            }
        }
    }
}
