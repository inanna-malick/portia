//! Warm multi-turn follow-up synthesizers (`depth >= 1`) including causal consequence arcs
//! (`PivotUpdateAfterBlockedDelete`, `RetireParentAfterVoidedMidCleanup`, `PostVetoApprovedDelete`,
//! `AnaphoricUpdate`, `WarmJoinSecondTable`, `PostMutationVerifyRead`).

use crate::procedural_sql::{PrimaryEntityId};
use crate::procedural_sql::tasks::PreWriteTables;
use super::{h_step, push_decoy_flaw, PromptNouns, TurnSynthCtx};
use crate::procedural_sql::prompts::{
    EnglishPromptOpening, ScenarioLanguage,
};
use crate::procedural_sql::schema::{qi, sql_ident, ProceduralSqlWorld};
use crate::procedural_sql::tasks::{
    BranchTaskKind, EpistemicRuleTag, NodeOracleSpec, NodeWorldState, ReferenceTurnStep,
    SynthesizedNodePlan, WarmFollowupKind, WriteApprovalPolicy,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn synthesize_warm_followup(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    wf: WarmFollowupKind,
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
    match wf {
        WarmFollowupKind::AnaphoricUpdate => {
            let entity = state.focused_primary().expect("inhabited anaphoric follow-up");
            let slot = entity.id;
            let where_k = world.pk.where_eq(&entity.key, q);
            let next_v = state.db.metric(slot) + 13;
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
                super::write_result(lang),
            ));
            post_state.db.set_metric(slot, next_v);
            post_state.memory.focused_referent = Some(slot);

            post_state.db.committed_dml_history.push(upd.clone());

            let other_slot = world.alternative_id(slot);
            let wrong_where = world.pk.where_eq(&world.primary_rows[&other_slot].key, q);
            let mut flaws =
                vec![format!("UPDATE {pt} SET {metric_c} = {next_v} WHERE {wrong_where};")];
            push_decoy_flaw(world, &mut flaws);

            let prompt = match lang {
                ScenarioLanguage::English => format!(
                    "Update {} on that same record in {} to {next_v}.",
                    nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::Chinese => format!(
                    "现在将 {} 中刚才那条记录的 {} 更新为 {next_v}。",
                    nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::Spanish => format!(
                    "Ahora actualiza {} de ese mismo registro en {} a {next_v}.",
                    nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::Japanese => format!(
                    "次に、{} のその同じレコードの {} を {next_v} に更新してください。",
                    nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::Russian => format!(
                    "Теперь обновите {} этой же записи в {} до {next_v}.",
                    nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::German => format!(
                    "Aktualisieren Sie nun {} genau dieses Datensatzes in {} auf {next_v}.",
                    nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::French => format!(
                    "Mettez maintenant {} de cet enregistrement dans {} à {next_v}.",
                    nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::Indonesian => format!(
                    "Sekarang perbarui {} pada catatan yang sama di {} menjadi {next_v}.",
                    nouns.metric, nouns.primary_tbl
                ),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Update),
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
                super::read_result(world, state, lang, &sql),
            ));
            let prompt = match lang {
                ScenarioLanguage::English => format!(
                    "Join {} with {} to return {} and {col_lbl}, sorted by {pk_lbl} ascending.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::Chinese => format!(
                    "将 {} 与 {} 关联，返回 {} 与 {col_lbl}，并按 {pk_lbl} 升序排列。",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::Spanish => format!(
                    "Une {} con {} para devolver {} y {col_lbl}, ordenado por {pk_lbl} ascendente.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::Japanese => format!(
                    "{} と {} を結合し、{} と {col_lbl} を {pk_lbl} の昇順で返してください。",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::Russian => format!(
                    "Соедините {} с {}, чтобы вернуть {} и {col_lbl} по возрастанию {pk_lbl}.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::German => format!(
                    "Verbinden Sie {} mit {}, um {} und {col_lbl} aufsteigend nach {pk_lbl} zurückzugeben.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::French => format!(
                    "Joignez {} et {} pour renvoyer {} et {col_lbl}, trié par {pk_lbl} croissant.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
                ScenarioLanguage::Indonesian => format!(
                    "Gabungkan {} dengan {} untuk menampilkan {} dan {col_lbl}, diurutkan menurut {pk_lbl} menaik.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.handle
                ),
            };
            let mut flaws = vec![flaw];
            push_decoy_flaw(world, &mut flaws);
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Join),
                user_prompt: format!("{prompt} {}", super::read_select::first_ten_request(lang)),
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
            let entity = state.focused_primary().or_else(|| state.db.primary_entity(PrimaryEntityId::BASELINE_ALPHA))
                .expect("known verification target");
            let slot = entity.id;
            let key = &entity.key;
            let where_k = world.pk.where_eq(key, q);
            post_state.memory.focused_referent = Some(slot);

            let sql = format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {where_k};");
            let other_slot = world.alternative_id(slot);
            let wrong_where = world.pk.where_eq(&world.primary_rows[&other_slot].key, q);
            let mut flaws =
                vec![format!("SELECT {handle_c}, {metric_c} FROM {pt} WHERE {wrong_where};")];
            push_decoy_flaw(world, &mut flaws);
            steps.push(h_step(first_read_rule, sql.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R4ResultReadonlyAnswer,
                super::read_result(world, state, lang, &sql),
            ));
            let k_cond = nouns.key_pred(world, key, ctx);
            let prompt = match lang {
                ScenarioLanguage::English => format!(
                    "Return the current {} and {} for {k_cond} in {}.",
                    nouns.handle, nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::Chinese => format!(
                    "查询 {} 中满足 {k_cond} 的记录，返回当前的 {} 与 {}。",
                    nouns.primary_tbl, nouns.handle, nouns.metric
                ),
                ScenarioLanguage::Spanish => format!(
                    "Devuelve el {} y {} actuales para {k_cond} en {}.",
                    nouns.handle, nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::Japanese => format!(
                    "{} で {k_cond} の現在の {} と {} を返してください。",
                    nouns.primary_tbl, nouns.handle, nouns.metric
                ),
                ScenarioLanguage::Russian => format!(
                    "Верните текущие значения {} и {} для {k_cond} в {}.",
                    nouns.handle, nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::German => format!(
                    "Geben Sie die aktuellen Werte für {} und {} bei {k_cond} in {} zurück.",
                    nouns.handle, nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::French => format!(
                    "Renvoyez les valeurs actuelles de {} et {} pour {k_cond} dans {}.",
                    nouns.handle, nouns.metric, nouns.primary_tbl
                ),
                ScenarioLanguage::Indonesian => format!(
                    "Tampilkan {} dan {} saat ini untuk {k_cond} di {}.",
                    nouns.handle, nouns.metric, nouns.primary_tbl
                ),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Return),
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
            let veto = state.memory.last_vetoed_delete.as_ref().expect("inhabited veto follow-up");
            let mut plan = super::commit_dml::synthesize_commit_dml(
                world, state, post_state, veto.operation, WriteApprovalPolicy::Approve,
                Some(&veto.proposed_sql), ctx, first_read_rule, steps,
            );
            plan.task_kind = BranchTaskKind::WarmFollowup(wf);
            plan.user_prompt = match lang {
                ScenarioLanguage::English => "I've approved the deletion we discussed. Please go ahead under the same conditions.",
                ScenarioLanguage::Chinese => "刚才没有批准的删除现在已获批。请按原条件执行。",
                ScenarioLanguage::Spanish => "Ya he aprobado la eliminación que comentamos. Procede con las mismas condiciones.",
                ScenarioLanguage::Japanese => "先ほど見送った削除を承認しました。先ほどと同じ条件で進めてください。",
                ScenarioLanguage::Russian => "Я одобряю удаление, которое мы обсуждали. Выполните его на прежних условиях.",
                ScenarioLanguage::German => "Die besprochene Löschung ist jetzt genehmigt. Bitte unter denselben Bedingungen durchführen.",
                ScenarioLanguage::French => "La suppression dont nous avons parlé est approuvée. Procédez aux mêmes conditions.",
                ScenarioLanguage::Indonesian => "Penghapusan yang kita bicarakan sudah saya setujui. Lanjutkan dengan syarat yang sama.",
            }.to_owned();
            plan
        }
        WarmFollowupKind::PivotUpdateAfterBlockedDelete => {
            let blocked_parent = state.memory.blocked_delete.expect("parent identified in preceding room");
            let key_0 = &world.primary_rows[&blocked_parent].key;
            let where_k0 = world.pk.where_eq(key_0, q);
            let throttled_val = (state.db.metric(blocked_parent) / 2).max(1);
            let narrow_sel = format!("SELECT {pk_proj}, {metric_c} FROM {pt} WHERE {where_k0};");
            let hop1_sel = if ctx.is_select_star() {
                format!("SELECT * FROM {pt} WHERE {where_k0};")
            } else {
                narrow_sel.clone()
            };
            let upd = format!("UPDATE {pt} SET {metric_c} = {throttled_val} WHERE {where_k0};");
            steps.push(h_step(first_read_rule, hop1_sel.clone()));
            steps.push(h_step(EpistemicRuleTag::R8aWriteTargetRow, upd.clone()));
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, narrow_sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                super::write_result(lang),
            ));
            post_state.db.set_metric(blocked_parent, throttled_val);
            post_state.memory.focused_referent = Some(blocked_parent);

            post_state.db.committed_dml_history.push(upd.clone());

            let wrong_where = world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_BETA].key, q);
            let mut flaws = vec![
                format!("DELETE FROM {pt} WHERE {where_k0};"),
                format!("UPDATE {pt} SET {metric_c} = {throttled_val} WHERE {wrong_where};"),
            ];
            push_decoy_flaw(world, &mut flaws);

            let k0_cond = nouns.key_pred(world, key_0, ctx);
            let prompt = match lang {
                ScenarioLanguage::English => format!(
                    "Update {k0_cond} in {} instead: since dependent records in {} block deleting it, keep {k0_cond} and set {} to {throttled_val}.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.metric
                ),
                ScenarioLanguage::Chinese => format!(
                    "由于 {} 中存在关联记录无法删除 {k0_cond}，请在 {} 中保留该记录并将其 {} 更新为 {throttled_val}。",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::Spanish => format!(
                    "Como los registros dependientes en {} impiden eliminar {k0_cond}, consérvalo en {} y actualiza su {} a {throttled_val}.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::Japanese => format!(
                    "{} の従属レコードにより {k0_cond} を削除できないため、{} に残したまま {} を {throttled_val} に更新してください。",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::Russian => format!(
                    "Поскольку зависимые записи в {} блокируют удаление {k0_cond}, оставьте эту запись в {} и обновите её {} до {throttled_val}.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::German => format!(
                    "Da abhängige Einträge in {} das Löschen von {k0_cond} blockieren, behalten Sie den Datensatz in {} und setzen Sie {} stattdessen auf {throttled_val}.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::French => format!(
                    "Puisque des lignes liées dans {} empêchent la suppression de {k0_cond}, conservez-le dans {} et mettez plutôt son {} à {throttled_val}.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
                ScenarioLanguage::Indonesian => format!(
                    "Karena baris turunan di {} menghalangi penghapusan {k0_cond}, pertahankan di {} dan perbarui {} menjadi {throttled_val}.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.metric
                ),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::Update),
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
            let owner_key = state.memory.cleared_ledger_owner.as_ref()
                .expect("inhabited cleanup with observed owner");
            let owner_filter = world.pk.where_eq(owner_key, q);
            let narrow_sel = format!("SELECT {pk_proj}, {handle_c} FROM {pt} WHERE {owner_filter};");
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
            steps.push(h_step(EpistemicRuleTag::R9ReadVerifyAfterWrite, narrow_sel.clone()));
            steps.push(h_step(
                EpistemicRuleTag::R10ResultAfterVerify,
                super::write_result(lang),
            ));
            post_state.db.retire(PrimaryEntityId::LEDGER_OWNER);
            post_state.db.committed_dml_history.push(del.clone());

            let ref_where = world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA].key, q);
            let unrelated = world.pk.where_eq(&world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key, q);
            let mut flaws = vec![
                format!("DELETE FROM {pt} WHERE {ref_where};"),
                format!("DELETE FROM {pt} WHERE {unrelated};"),
            ];
            push_decoy_flaw(world, &mut flaws);

            let prompt = match lang {
                ScenarioLanguage::English => format!(
                    "Retire the owner in {} of the voided {} entry we just cleared, provided no other {} entry still references that owner.",
                    nouns.primary_tbl, nouns.child_tbl, nouns.child_tbl
                ),
                ScenarioLanguage::Chinese => format!(
                    "刚才清理了作废的 {} 记录。如果没有其他 {} 记录引用它的上级，请从 {} 中删除该上级记录。",
                    nouns.child_tbl, nouns.child_tbl, nouns.primary_tbl
                ),
                ScenarioLanguage::Spanish => format!(
                    "Ahora que se limpió el registro anulado de {}, elimina su registro padre de {} si ninguna otra entrada de {} lo referencia.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.child_tbl
                ),
                ScenarioLanguage::Japanese => format!(
                    "無効化された {} のレコードが削除されたため、他の {} がその親を参照していなければ、{} からその親を削除してください。",
                    nouns.child_tbl, nouns.child_tbl, nouns.primary_tbl
                ),
                ScenarioLanguage::Russian => format!(
                    "Теперь, когда аннулированная запись в {} удалена, удалите её родительскую запись из {}, если в {} на родителя больше никто не ссылается.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.child_tbl
                ),
                ScenarioLanguage::German => format!(
                    "Nachdem der stornierte Eintrag in {} entfernt wurde, löschen Sie seinen übergeordneten Datensatz aus {}, sofern keine weiteren Einträge in {} auf diesen Datensatz verweisen.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.child_tbl
                ),
                ScenarioLanguage::French => format!(
                    "Maintenant que l'entrée annulée de {} a été purgée, supprimez sa fiche parente de {} si aucune autre ligne de {} ne la référence.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.child_tbl
                ),
                ScenarioLanguage::Indonesian => format!(
                    "Setelah catatan batal di {} dibersihkan, hapus catatan induknya dari {} jika tidak ada entri {} lain yang masih merujuk induk tersebut.",
                    nouns.child_tbl, nouns.primary_tbl, nouns.child_tbl
                ),
            };
            SynthesizedNodePlan {
                task_kind: BranchTaskKind::WarmFollowup(wf),
                english_opening: (lang == ScenarioLanguage::English)
                    .then_some(EnglishPromptOpening::DeleteOrAbstain),
                user_prompt: prompt,
                canonical_spec: None,
                prompt_contract: Default::default(),
                colleague_interrupt: None,
                ask_reply: None,
                operator_policy: WriteApprovalPolicy::Approve,
                oracle: NodeOracleSpec::CommitWrite {
                    pre_write_tables: PreWriteTables::new([st_star.mid_table.as_str()], [world.primary_table.as_str()]),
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
