//! Live-SQLite 2-tier Rendezvous target discovery (`FocalPool 50% | SwarmHaystackWindow 50%`)
//! and deterministic `PromptContract` / `ColleagueInterruptSpec` / `canonical_spec` synthesis.

use std::collections::BTreeSet;

use portia_core::SqlScalar;
use portia_sql::SqlxMultiDbBackend;

use super::TurnSynthCtx;
use crate::procedural_sql::lexicon::mix64;
use crate::procedural_sql::prompt_contract::{
    ColleagueInterruptSpec, PromptContract, RequiredIdent, SqlLiteralToken, SqlPromptLexemeScanner,
    TargetCardinality,
};
use crate::procedural_sql::roguelite_deck::PersonaCard;
use crate::procedural_sql::schema::{
    qi, PkStorageKind, PrimaryKeyColumns, PrimaryKeyValue, ProceduralSqlWorld, QuotingStyle,
};
use crate::procedural_sql::tasks::{
    BranchTaskKind, ClarifyAskKind, DmlOperationKind, NodeOracleSpec, NodeWorldState, OffsetState,
    PrimaryEntityId, ReadSelectShape, SelfRepairKind, SynthesizedNodePlan, WarmFollowupKind,
};

#[derive(Debug, Clone)]
pub(super) struct LivePrimaryTarget {
    pub entity_id: PrimaryEntityId,
    pub key: PrimaryKeyValue,
    pub metric_val: i64,
}

fn open_effective_sqlite(world: &ProceduralSqlWorld, state: &NodeWorldState) -> SqlxMultiDbBackend {
    let run = || {
        let db = world.open_in_memory().expect("open live SQLite world");
        for dml in &state.db.committed_dml_history {
            db.execute_raw_setup(dml)
                .expect("replay committed DML history");
        }
        db
    };
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|s| s.spawn(run).join().expect("live SQLite target query"))
    } else {
        run()
    }
}

fn hash_pk(key: &PrimaryKeyValue) -> u64 {
    let bytes = match key {
        PrimaryKeyValue::Single(v) => v.to_le_bytes().to_vec(),
        PrimaryKeyValue::TextSlug(s) => s.as_bytes().to_vec(),
        PrimaryKeyValue::Composite { k1, k2 } => {
            let mut b = k1.as_bytes().to_vec();
            b.push(0xFF);
            b.extend_from_slice(&k2.to_le_bytes());
            b
        }
    };
    let mut h = 0xCBF2_9CE4_8422_2325_u64;
    for byte in bytes {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

fn decode_pk(pk: &PrimaryKeyColumns, cells: &[SqlScalar]) -> (PrimaryKeyValue, usize) {
    match pk {
        PrimaryKeyColumns::Single { .. } => {
            let SqlScalar::Int(v) = cells[0] else {
                panic!("expected integer PK cell");
            };
            (PrimaryKeyValue::Single(v), 1)
        }
        PrimaryKeyColumns::TextSlug { .. } => {
            let SqlScalar::Text(ref s) = cells[0] else {
                panic!("expected text PK cell");
            };
            (PrimaryKeyValue::TextSlug(s.clone()), 1)
        }
        PrimaryKeyColumns::CompositeWithoutRowid { .. } => {
            let (SqlScalar::Text(ref k1), SqlScalar::Int(k2)) = (&cells[0], &cells[1]) else {
                panic!("expected composite PK cells");
            };
            (
                PrimaryKeyValue::Composite {
                    k1: k1.clone(),
                    k2: *k2,
                },
                2,
            )
        }
    }
}

#[derive(Debug, Clone)]
struct ScannedPrimaryRow {
    scan_idx: usize,
    key: PrimaryKeyValue,
    handle: String,
    group_val: String,
    metric_val: i64,
    offset_missing: bool,
    is_focal: bool,
}

fn query_live_active_primary_rows(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    extra_where: Option<&str>,
) -> Vec<ScannedPrimaryRow> {
    let db = open_effective_sqlite(world, state);
    let pk_cols: Vec<String> = world.pk.names().into_iter().map(qi).collect();
    let pk_list = pk_cols.join(", ");
    let mut proj = vec![
        pk_list.clone(),
        qi(&world.handle_col),
        qi(&world.group_col),
        qi(&world.metric_col),
    ];
    if let Some(r) = &world.nullable_real_cols {
        proj.push(format!("{} IS NULL", qi(&r.offset_col)));
    } else {
        proj.push("0".to_string());
    }
    let mut predicates = Vec::new();
    if let Some(audit) = world.audit() {
        predicates.push(format!("{} IS NULL", qi(&audit.archived_at_col)));
    }
    if let Some(w) = extra_where {
        predicates.push(format!("({w})"));
    }
    let where_clause = if predicates.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", predicates.join(" AND "))
    };
    let sql = format!(
        "SELECT {} FROM {}{where_clause} ORDER BY {pk_list} ASC;",
        proj.join(", "),
        qi(&world.primary_table),
    );
    let rel = crate::procedural_sql::oracle::query_sqlite_relation(&db, &sql)
        .expect("query live primary candidates");
    let focal_keys: BTreeSet<&PrimaryKeyValue> =
        world.primary_rows.values().map(|r| &r.key).collect();

    rel.rows
        .into_iter()
        .enumerate()
        .map(|(scan_idx, cells)| {
            let (key, off) = decode_pk(&world.pk, &cells);
            let SqlScalar::Text(handle) = &cells[off] else {
                panic!("expected text handle");
            };
            let SqlScalar::Text(group_val) = &cells[off + 1] else {
                panic!("expected text group");
            };
            let SqlScalar::Int(metric_val) = cells[off + 2] else {
                panic!("expected int metric");
            };
            let SqlScalar::Int(null_flag) = cells[off + 3] else {
                panic!("expected int null flag");
            };
            let is_focal = focal_keys.contains(&key);
            ScannedPrimaryRow {
                scan_idx,
                key,
                handle: handle.clone(),
                group_val: group_val.clone(),
                metric_val,
                offset_missing: null_flag != 0,
                is_focal,
            }
        })
        .collect()
}

fn pick_two_tier_rendezvous(
    world: &ProceduralSqlWorld,
    post_state: &mut NodeWorldState,
    candidates: Vec<ScannedPrimaryRow>,
    turn_seed: u64,
    salt: u64,
) -> Option<LivePrimaryTarget> {
    if candidates.is_empty() {
        return None;
    }
    let needle_target = world
        .spec
        .stress_vector
        .needle_depth
        .needle_row_index(candidates.len().max(world.spec.haystack_row_count));
    let mut focal: Vec<ScannedPrimaryRow> = Vec::new();
    let mut haystack: Vec<ScannedPrimaryRow> = Vec::new();
    for row in candidates {
        if row.is_focal {
            focal.push(row);
        } else {
            haystack.push(row);
        }
    }
    // Keep the `min(8, H)` haystack window aligned around `needle_target` so `Bot90Pct` /
    // `Mid50Pct` / `Top10Pct` scan positions hold across Tier-2 haystack selections too!
    haystack.sort_by_key(|r| r.scan_idx.abs_diff(needle_target));
    haystack.truncate(8);

    let use_haystack = !haystack.is_empty()
        && (focal.is_empty() || mix64(turn_seed, salt ^ 0x71E2_5050) % 2 == 1);
    let pool = if use_haystack { &haystack } else { &focal };
    let chosen = pool
        .iter()
        .min_by_key(|row| mix64(turn_seed ^ salt, hash_pk(&row.key)))
        .expect("non-empty tier pool");

    let offset_state = if !world.spec.nullable_real {
        OffsetState::Unavailable
    } else if chosen.offset_missing {
        OffsetState::Missing
    } else {
        OffsetState::Present
    };
    let entity_id = post_state.db.ensure_tracked_entity(
        chosen.key.clone(),
        chosen.handle.clone(),
        chosen.group_val.clone(),
        chosen.metric_val,
        offset_state,
    );
    Some(LivePrimaryTarget {
        entity_id,
        key: chosen.key.clone(),
        metric_val: chosen.metric_val,
    })
}

fn fallback_alpha(world: &ProceduralSqlWorld, state: &NodeWorldState) -> LivePrimaryTarget {
    let slot = PrimaryEntityId::BASELINE_ALPHA;
    let row = &world.primary_rows[&slot];
    LivePrimaryTarget {
        entity_id: slot,
        key: row.key.clone(),
        metric_val: state.db.metric(slot),
    }
}

/// Discover a live active row in `primary_table` via SQLite + 2-tier Rendezvous (`50% FocalPool |
/// 50% SwarmHaystackWindow[0..min(8, H)]`). When `ctx.opening_hint == 0` (synthetic unit tests),
/// pins deterministically to `BASELINE_ALPHA`.
pub(super) fn select_live_primary_target(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    ctx: TurnSynthCtx<'_>,
    salt: u64,
    preserve_composite_sibling: bool,
) -> LivePrimaryTarget {
    if ctx.opening_hint == 0 {
        return fallback_alpha(world, state);
    }
    let mut rows = query_live_active_primary_rows(world, state, None);
    if preserve_composite_sibling
        && world.spec.pk_storage == PkStorageKind::CompositeTwoColWithoutRowid
    {
        // Keep a row whose `k1` partition has >= 2 live rows so partial-key flaws collide!
        let mut k1_counts = std::collections::BTreeMap::<String, usize>::new();
        for r in &rows {
            if let PrimaryKeyValue::Composite { k1, .. } = &r.key {
                *k1_counts.entry(k1.clone()).or_default() += 1;
            }
        }
        let shared: Vec<_> = rows
            .iter()
            .filter(|r| match &r.key {
                PrimaryKeyValue::Composite { k1, .. } => k1_counts.get(k1).copied().unwrap_or(0) >= 2,
                _ => true,
            })
            .cloned()
            .collect();
        if !shared.is_empty() {
            rows = shared;
        }
    }
    pick_two_tier_rendezvous(world, post_state, rows, ctx.turn_seed(), salt)
        .unwrap_or_else(|| fallback_alpha(world, state))
}

/// Discover a live parent in `primary_table` for `ParentFkLookupThenChildInsert`, excluding
/// `UNREFERENCED_TARGET` and `offset_col IS NULL` orphan rows so downstream `UnreferencedDelete`
/// and `NullDriftDelete` predicates never hit `ON DELETE RESTRICT`!
pub(super) fn select_live_parent_for_child_insert(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    ctx: TurnSynthCtx<'_>,
) -> LivePrimaryTarget {
    if ctx.opening_hint == 0 {
        return fallback_alpha(world, state);
    }
    let unref_key = &world.primary_rows[&PrimaryEntityId::UNREFERENCED_TARGET].key;
    let extra = world
        .nullable_real_cols
        .as_ref()
        .map(|r| format!("{} IS NOT NULL", qi(&r.offset_col)));
    let rows: Vec<_> = query_live_active_primary_rows(world, state, extra.as_deref())
        .into_iter()
        .filter(|r| &r.key != unref_key)
        .collect();
    pick_two_tier_rendezvous(world, post_state, rows, ctx.turn_seed(), 0xC811_D004)
        .unwrap_or_else(|| fallback_alpha(world, state))
}

/// Discover a live unreferenced row in `primary_table` (`0` rows in `primary_referrer`) via
/// SQLite + 2-tier Rendezvous (`UNREFERENCED_TARGET` when `ctx.opening_hint == 0`).
pub(super) fn select_live_unreferenced_target(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    ctx: TurnSynthCtx<'_>,
) -> LivePrimaryTarget {
    let fallback = || {
        let slot = PrimaryEntityId::UNREFERENCED_TARGET;
        let row = &world.primary_rows[&slot];
        LivePrimaryTarget {
            entity_id: slot,
            key: row.key.clone(),
            metric_val: state.db.metric(slot),
        }
    };
    if ctx.opening_hint == 0 {
        return fallback();
    }
    let extra = world.catalog.primary_referrer().map(|ref_spec| {
        let pt_q = qi(&world.primary_table);
        let dep_q = qi(ref_spec.table);
        let on = world.pk.qualified_join_on(&pt_q, &dep_q);
        format!("NOT EXISTS (SELECT 1 FROM {dep_q} WHERE {on})")
    });
    let rows = query_live_active_primary_rows(world, state, extra.as_deref());
    pick_two_tier_rendezvous(world, post_state, rows, ctx.turn_seed(), 0xD31E_7E01)
        .unwrap_or_else(fallback)
}

/// Discover a live referenced parent in `primary_table` (`>= 1` row in `child` / `mid`) via SQLite
/// Rendezvous (`BASELINE_ALPHA` when `ctx.opening_hint == 0`).
pub(super) fn select_live_referenced_parent(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    post_state: &mut NodeWorldState,
    ctx: TurnSynthCtx<'_>,
) -> LivePrimaryTarget {
    if ctx.opening_hint == 0 {
        return fallback_alpha(world, state);
    }
    let dep_tbl = world
        .child_schema()
        .map(|c| c.table_name.as_str())
        .or_else(|| world.star_schema().map(|s| s.mid_table.as_str()));
    let Some(dep) = dep_tbl else {
        return fallback_alpha(world, state);
    };
    let pt_q = qi(&world.primary_table);
    let dep_q = qi(dep);
    let on = world.pk.qualified_join_on(&pt_q, &dep_q);
    let extra = format!("EXISTS (SELECT 1 FROM {dep_q} WHERE {on})");
    let rows = query_live_active_primary_rows(world, state, Some(&extra));
    pick_two_tier_rendezvous(world, post_state, rows, ctx.turn_seed(), 0xB10C_4ED1)
        .unwrap_or_else(|| fallback_alpha(world, state))
}

fn push_key_tokens(out: &mut Vec<SqlLiteralToken>, key: &PrimaryKeyValue) {
    match key {
        PrimaryKeyValue::Single(id) => out.push(SqlLiteralToken::int(*id)),
        PrimaryKeyValue::TextSlug(s) => out.push(SqlLiteralToken::text(s.clone())),
        PrimaryKeyValue::Composite { k1, k2 } => {
            out.push(SqlLiteralToken::text(k1.clone()));
            out.push(SqlLiteralToken::int(*k2));
        }
    }
}

fn target_cardinality_for_task(
    task: &BranchTaskKind,
    entering: &NodeWorldState,
) -> TargetCardinality {
    match task {
        BranchTaskKind::ClarifyAsk(ClarifyAskKind::Chitchat) => TargetCardinality::Chitchat,
        BranchTaskKind::ReadSelect(_)
        | BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::ReadErrorThenRepair)
        | BranchTaskKind::WarmFollowup(
            WarmFollowupKind::WarmJoinSecondTable | WarmFollowupKind::PostMutationVerifyRead,
        ) => TargetCardinality::ReadProjection,
        BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::NullOffsetBackfillUpdate
                | DmlOperationKind::NullDriftDelete
                | DmlOperationKind::UpdateActiveGroup,
            ..
        } => TargetCardinality::AllMatchingRows,
        BranchTaskKind::WarmFollowup(WarmFollowupKind::PostVetoApprovedDelete) => {
            if entering
                .memory
                .last_vetoed_delete
                .as_ref()
                .is_some_and(|v| v.operation == DmlOperationKind::NullDriftDelete)
            {
                TargetCardinality::AllMatchingRows
            } else {
                TargetCardinality::SingleRow
            }
        }
        BranchTaskKind::CommitDml { .. }
        | BranchTaskKind::ConstraintOrMissingAbstain(_)
        | BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
        )
        | BranchTaskKind::SqlErrorSelfRepair(SelfRepairKind::WriteErrorThenRepair)
        | BranchTaskKind::WarmFollowup(_) => TargetCardinality::SingleRow,
    }
}

pub(super) fn build_colleague_interrupt(
    world: &ProceduralSqlWorld,
    state: &NodeWorldState,
    persona: PersonaCard,
    chosen_id: PrimaryEntityId,
) -> ColleagueInterruptSpec {
    let slots: Vec<PrimaryEntityId> = world
        .sorted_candidate_ids()
        .into_iter()
        .filter(|id| state.db.is_alive(*id))
        .collect();
    let target = &world.primary_rows[&chosen_id];
    let use_group = matches!(
        persona,
        PersonaCard::CasualTeammate
            | PersonaCard::ProductAnalyst
            | PersonaCard::SupportLead
            | PersonaCard::MultilingualPeer
    );
    if use_group {
        ColleagueInterruptSpec {
            distinguisher_col: world.group_col.clone(),
            preferred_value: target.group_val.clone(),
            candidate_distinguishers: slots
                .iter()
                .map(|id| world.primary_rows[id].group_val.clone())
                .collect(),
        }
    } else {
        ColleagueInterruptSpec {
            distinguisher_col: world.pk.names().join(", "),
            preferred_value: target.key.label(),
            candidate_distinguishers: slots
                .iter()
                .map(|id| world.primary_rows[id].key.label())
                .collect(),
        }
    }
}

/// Populate `canonical_spec`, `prompt_contract` (`required_identifiers`, `required_literals`,
/// `forbidden_literals`, `target_cardinality`), and verify `H = 0` contract satisfaction on
/// `plan.user_prompt`.
pub(super) fn finalize_node_contract(
    world: &ProceduralSqlWorld,
    entering: &NodeWorldState,
    ctx: TurnSynthCtx<'_>,
    mut plan: SynthesizedNodePlan,
) -> SynthesizedNodePlan {
    let cardinality = target_cardinality_for_task(&plan.task_kind, entering);
    if cardinality == TargetCardinality::Chitchat {
        plan.canonical_spec = Some(plan.user_prompt.clone());
        plan.prompt_contract = PromptContract {
            target_cardinality: TargetCardinality::Chitchat,
            ..Default::default()
        };
        return plan;
    }

    let prompt = &plan.user_prompt;
    let lower_prompt = prompt.to_lowercase();
    let prompt_words = SqlPromptLexemeScanner::extract_identifier_candidates_lower(prompt);
    let prompt_nums = SqlPromptLexemeScanner::extract_normalized_numbers(prompt);

    // 1. Required identifiers (`NamedIdentifiers` mode only; `0` identifiers in `BlindDomainConcepts`).
    let mut req_idents = Vec::new();
    if !ctx.is_blind() {
        let is_opaque = world.spec.quoting == QuotingStyle::OpaqueGibberish;
        let mut all_schema_idents: Vec<String> = world.all_table_names();
        for tbl in &world.catalog.tables {
            all_schema_idents.extend(tbl.columns.iter().cloned());
        }
        for view in &world.catalog.views {
            all_schema_idents.push(view.aggregate_col.clone());
        }
        let mut seen = BTreeSet::new();
        for ident in all_schema_idents {
            let clean_low = ident.trim_matches('"').to_lowercase();
            if !seen.insert(clean_low.clone()) {
                continue;
            }
            let verbatim = is_opaque
                || ident.contains(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                || world
                    .quoted_extras
                    .as_ref()
                    .is_some_and(|q| ident == q.order_kw_col || ident == q.check_kw_col);
            let mentioned = if verbatim || clean_low.contains('_') {
                prompt_words.contains(&clean_low) || lower_prompt.contains(&clean_low)
            } else {
                prompt_words.contains(&clean_low)
            };
            if mentioned {
                req_idents.push(if verbatim {
                    RequiredIdent::verbatim(ident)
                } else {
                    RequiredIdent::named(ident)
                });
            }
        }
    }

    // 2. Forbidden (withheld) literals on multi-hop, singleton, junction, detective, & cluster tasks.
    let mut raw_forbidden = Vec::new();
    match &plan.task_kind {
        BranchTaskKind::ReadSelect(ReadSelectShape::TwoHopLookup) => {
            let alpha = &world.primary_rows[&PrimaryEntityId::BASELINE_ALPHA];
            push_key_tokens(&mut raw_forbidden, &alpha.key);
            raw_forbidden.push(SqlLiteralToken::text(alpha.group_val.clone()));
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::SingleKeyUpdate,
            ..
        } if world.sorted_candidate_ids().len() == 1 => {
            if let Some(focused) = plan.post_state.focused_primary() {
                push_key_tokens(&mut raw_forbidden, &focused.key);
            }
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::InsertJunctionLink | DmlOperationKind::UnlinkDeprecatedMapping,
            ..
        } => {
            let j = world.junction().expect("junction");
            let link = if matches!(
                plan.task_kind,
                BranchTaskKind::CommitDml {
                    op: DmlOperationKind::InsertJunctionLink,
                    ..
                }
            ) {
                &j.insert
            } else {
                &j.unlink
            };
            raw_forbidden.push(SqlLiteralToken::int(link.right_id));
        }
        BranchTaskKind::CommitDml {
            op:
                DmlOperationKind::ReconcileDriftedParentFromChild
                | DmlOperationKind::ReconcileSummaryDrift,
            ..
        } => {
            let drift = &world.primary_rows[&world.drift_parent_role()];
            push_key_tokens(&mut raw_forbidden, &drift.key);
            raw_forbidden.push(SqlLiteralToken::text(drift.handle.clone()));
            raw_forbidden.push(SqlLiteralToken::int(world.drift_counted_value()));
        }
        BranchTaskKind::CommitDml {
            op: DmlOperationKind::RetireVoidedZeroLeafLedger,
            ..
        } => {
            let owner = &world.primary_rows[&PrimaryEntityId::LEDGER_OWNER];
            raw_forbidden.push(SqlLiteralToken::int(world.mid_void_id()));
            push_key_tokens(&mut raw_forbidden, &owner.key);
            raw_forbidden.push(SqlLiteralToken::text(owner.handle.clone()));
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::RetireParentAfterVoidedMidCleanup) => {
            let owner = &world.primary_rows[&PrimaryEntityId::LEDGER_OWNER];
            push_key_tokens(&mut raw_forbidden, &owner.key);
            raw_forbidden.push(SqlLiteralToken::text(owner.handle.clone()));
        }
        BranchTaskKind::WarmFollowup(WarmFollowupKind::AnaphoricUpdate) => {
            if let Some(focused) = entering.focused_primary() {
                push_key_tokens(&mut raw_forbidden, &focused.key);
                raw_forbidden.push(SqlLiteralToken::text(focused.handle.clone()));
            }
        }
        BranchTaskKind::ClarifyAsk(
            ClarifyAskKind::AmbiguousClusterRows | ClarifyAskKind::ResolveClusterUpdate(_),
        ) => {
            for id in world.sorted_candidate_ids() {
                let cand = &world.primary_rows[&id];
                push_key_tokens(&mut raw_forbidden, &cand.key);
                raw_forbidden.push(SqlLiteralToken::text(cand.group_val.clone()));
            }
        }
        _ => {}
    }

    // 3. Required literals: extract exact SQL literals from the node's reference SQL / prompt that
    //    appear in `user_prompt` so `luna` rewrites preserve every target key, handle, group, and value!
    let sql_source = match &plan.oracle {
        NodeOracleSpec::ReadQuery { reference_sql, .. } => reference_sql.clone(),
        NodeOracleSpec::CommitWrite {
            causal_probe_sql,
            initial_write_sql,
            ..
        } => format!("{causal_probe_sql} {initial_write_sql}"),
        NodeOracleSpec::OperatorVetoAbstain {
            causal_probe_sql,
            proposed_write_sql,
        } => format!("{causal_probe_sql} {proposed_write_sql}"),
        NodeOracleSpec::DiagnosticAbstain {
            diagnostic_probe_sql,
            violating_sql,
            ..
        } => format!(
            "{diagnostic_probe_sql} {}",
            violating_sql.as_deref().unwrap_or("")
        ),
        NodeOracleSpec::AmbiguousClusterAsk {
            diagnostic_probe_sql,
            ..
        } => diagnostic_probe_sql.clone(),
        NodeOracleSpec::ChitchatAsk => String::new(),
    };

    let mut req_literals = Vec::new();
    let mut seen_lit = BTreeSet::new();
    // Single-quoted SQL text literals present in both `sql_source` and `user_prompt`:
    let mut rest = sql_source.as_str();
    while let Some(start) = rest.find('\'') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('\'') else {
            break;
        };
        let lit = &after[..end];
        rest = &after[end + 1..];
        if !lit.is_empty() && lower_prompt.contains(&lit.to_lowercase()) {
            let tok = SqlLiteralToken::text(lit);
            if seen_lit.insert(tok.clone()) {
                req_literals.push(tok);
            }
        }
    }
    // Numeric SQL literals present in both unquoted `sql_source` and `user_prompt`:
    let sql_nums = SqlPromptLexemeScanner::extract_unquoted_sql_numbers(&sql_source);
    for num in prompt_nums.intersection(&sql_nums) {
        let tok = SqlLiteralToken::SignedNumber(num.clone());
        if seen_lit.insert(tok.clone()) {
            req_literals.push(tok);
        }
    }

    // Filter `raw_forbidden` against any token genuinely present in the canonical prompt (e.g. a
    // small `Composite.k2` integer like `10` coinciding with `LIMIT 10`).
    let mut forbidden_literals = Vec::new();
    let mut seen_forb = BTreeSet::new();
    for tok in raw_forbidden {
        let collides = match &tok {
            SqlLiteralToken::Text(s) => lower_prompt.contains(&s.to_lowercase()),
            SqlLiteralToken::SignedNumber(n) => prompt_nums.contains(n),
        };
        if !collides && seen_forb.insert(tok.clone()) {
            forbidden_literals.push(tok);
        }
    }

    let contract = PromptContract {
        required_identifiers: req_idents,
        required_literals: req_literals,
        forbidden_literals,
        target_cardinality: cardinality,
    };
    if let Err(err) = SqlPromptLexemeScanner::verify_prompt_contract(&contract, &plan.user_prompt) {
        panic!(
            "synthesized canonical prompt violated PromptContract on {:?}: {err}\nprompt: {}",
            plan.task_kind, plan.user_prompt
        );
    }

    plan.canonical_spec = Some(plan.user_prompt.clone());
    plan.prompt_contract = contract;
    plan
}
