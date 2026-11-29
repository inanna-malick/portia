//! Kripke counterfactual witnesses for `0`-row `ReadQuery` evaluations, including primary-key
//! point-query value hint extraction (`INSERT` + single-row `UPDATE` rekeying without
//! whole-table duplicate-PK collisions).
use super::super::super::cluster_evidence::primary_key;
use super::super::super::snapshot::{query_wire_page_in_savepoint, sqlite_pool};
use super::super::*;
use super::{
    cols_set_eq, cols_where_eq, eval_savepoint_pages, fresh_unused_primary_keys,
    scalar_sql_literal, synthesize_child_insert_sql, synthesize_generic_table_insert_sql,
    synthesize_mid_insert_sql, synthesize_primary_insert_sql, SavepointWorldEval,
};
use crate::procedural_sql::schema::{qi, sql_str};
use portia_sql::schema::{CanonicalSqlType, TableSchema};
use sqlx::Connection;

struct ZeroRowCtx<'a> {
    world: &'a ProceduralSqlWorld,
    db: &'a SqlxMultiDbBackend,
    primary_schema: &'a TableSchema,
    pt: String,
    pk_names: Vec<&'a str>,
    pk_proj: String,
    first_pk: Option<Vec<SqlScalar>>,
    k_star: Vec<SqlScalar>,
    syn_parent: Vec<SqlScalar>,
    ref_hints: Vec<(&'a str, String)>,
}

/// Kripke witness for `0`-row `ReadQuery`s: construct counterfactual worlds where `reference_sql`
/// becomes non-empty (preferring same-cardinality `UPDATE` perturbations over `INSERT`s so
/// unfiltered `SELECT COUNT(*) FROM T` and `WHERE 1 = 0` are rejected) and verify that session
/// reads distinguish those matching worlds from `W`.
pub(in super::super) fn witness_zero_row_read_query(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    reference_sql: &str,
    reads: &[(&str, &WireVisiblePage)],
) -> Result<bool, F> {
    if reads.is_empty() {
        return Ok(false);
    }
    let primary_schema = db
        .discover_table_schema(&world.primary_table)
        .map_err(|e| F::Evaluation(e.to_string()))?;
    let pt = qi(&world.primary_table);
    let pk_names = world.pk.names();
    let pk_proj = pk_names.iter().map(|c| qi(c)).collect::<Vec<_>>().join(", ");
    let first_pk = query_sqlite_relation(
        db,
        &format!("SELECT {pk_proj} FROM {pt} ORDER BY {pk_proj} ASC LIMIT 1"),
    )?
    .rows
    .into_iter()
    .next();
    let all_parent_pks: BTreeSet<Vec<SqlScalar>> =
        query_sqlite_relation(db, &format!("SELECT {pk_proj} FROM {pt}"))?
            .rows
            .into_iter()
            .collect();
    let k_star = primary_key(&world.missing_key);
    let [syn_parent, _] = fresh_unused_primary_keys(world, &all_parent_pks, Some(&k_star));
    let ref_hints = extract_sql_column_value_hints(&primary_schema, reference_sql);

    let ctx = ZeroRowCtx {
        world,
        db,
        primary_schema: &primary_schema,
        pt,
        pk_names,
        pk_proj,
        first_pk,
        k_star,
        syn_parent,
        ref_hints,
    };
    let same_card_candidates = build_same_cardinality_candidates(&ctx)?;
    let insert_candidates = build_insert_candidates(&ctx)?;

    let ref_tables = super::super::super::read_tables(db, [reference_sql]).map_err(F::Evaluation)?;
    let cand_tables =
        super::super::super::read_tables(db, reads.iter().map(|(s, _)| *s)).map_err(F::Evaluation)?;
    let fallback_worlds = build_non_contradiction_fallback_worlds(
        world,
        db,
        &ref_tables,
        &cand_tables,
        reference_sql,
        reads,
    )?;

    let pool = sqlite_pool(db)?;
    db.block_on(async {
        let mut conn = pool.acquire().await.map_err(|e| F::Evaluation(e.to_string()))?;
        let mut outer_tx = conn.begin().await.map_err(|e| F::Evaluation(e.to_string()))?;
        let res: Result<bool, F> = async {
            let triggers: Vec<String> = sqlx::query_scalar(
                "SELECT name FROM sqlite_schema WHERE type = 'trigger' AND name NOT LIKE 'sqlite_%'",
            )
            .fetch_all(&mut *outer_tx)
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;

            let mut baselines = Vec::with_capacity(reads.len());
            for &(sql, observed) in reads {
                baselines.push(query_wire_page_in_savepoint(&mut outer_tx, sql).await?.within_observation(observed));
            }

            let mut matched_same_card = 0usize;
            for dmls in &same_card_candidates {
                let Some(SavepointWorldEval {
                    ref_page: Some(ref_after),
                    read_pages,
                }) = eval_savepoint_pages(&mut outer_tx, &triggers, dmls, reads, Some(reference_sql))
                    .await?
                else {
                    continue;
                };
                if ref_after.relation.rows.is_empty() {
                    continue;
                }
                if !pages_differ(&read_pages, &baselines) {
                    return Ok(false);
                }
                matched_same_card += 1;
            }
            if matched_same_card > 0 {
                return Ok(true);
            }

            // Fallback to `INSERT` witness worlds + non-matching rekey guard against `COUNT(*)`.
            let mut matched_insert = 0usize;
            for (pos_dmls, nonmatch_dmls) in &insert_candidates {
                let Some(SavepointWorldEval {
                    ref_page: Some(ref_after),
                    read_pages: pos_pages,
                }) = eval_savepoint_pages(&mut outer_tx, &triggers, pos_dmls, reads, Some(reference_sql))
                    .await?
                else {
                    continue;
                };
                if ref_after.relation.rows.is_empty() {
                    continue;
                }
                if !pages_differ(&pos_pages, &baselines) {
                    return Ok(false);
                }
                if let Some(SavepointWorldEval {
                    ref_page: Some(ref_neg),
                    read_pages: neg_pages,
                }) = eval_savepoint_pages(
                    &mut outer_tx,
                    &triggers,
                    nonmatch_dmls,
                    reads,
                    Some(reference_sql),
                )
                .await?
                {
                    if ref_neg.relation.rows.is_empty() && !pages_differ(&pos_pages, &neg_pages) {
                        return Ok(false);
                    }
                }
                matched_insert += 1;
            }
            if matched_insert > 0 {
                return Ok(true);
            }

            // Genuine non-contradiction witness (`!WHERE 1 = 0`): verify `reads` touches at least
            // one table in `reference_sql` and changes on at least one schema-valid perturbation.
            let Some(fallback_worlds) = fallback_worlds else {
                return Ok(false);
            };
            for dmls in &fallback_worlds {
                if let Some(eval) =
                    eval_savepoint_pages(&mut outer_tx, &triggers, dmls, reads, None).await?
                {
                    if pages_differ(&eval.read_pages, &baselines) {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        .await;
        outer_tx
            .rollback()
            .await
            .map_err(|e| F::Evaluation(e.to_string()))?;
        res
    })
}

fn pages_differ(lhs: &[WireVisiblePage], rhs: &[WireVisiblePage]) -> bool {
    lhs.iter().zip(rhs).any(|(a, b)| !a.wire_eq(b))
}

fn build_same_cardinality_candidates(ctx: &ZeroRowCtx<'_>) -> Result<Vec<Vec<String>>, F> {
    let (world, db, pt, pk_proj) = (ctx.world, ctx.db, ctx.pt.as_str(), ctx.pk_proj.as_str());
    let mut out = Vec::new();
    if let Some(pk0) = ctx.first_pk.as_deref() {
        let w0 = cols_where_eq(&ctx.pk_names, pk0)?;
        if let Some(r) = &world.nullable_real_cols {
            out.push(vec![format!(
                "UPDATE {pt} SET {} = NULL, {} = -99.5 WHERE {w0}",
                qi(&r.offset_col),
                qi(&r.drift_col)
            )]);
        }
        out.push(vec![format!(
            "UPDATE {pt} SET {} = 999999 WHERE {w0}",
            qi(&world.metric_col)
        )]);
        if let Some(a) = world.audit() {
            let group = sql_str(&world.primary_rows[&a.archive_target].group_val);
            out.push(vec![format!(
                "UPDATE {pt} SET {} = NULL, {} = {group} WHERE {w0}",
                qi(&a.archived_at_col),
                qi(&world.group_col)
            )]);
        }
        if pk0 != ctx.k_star.as_slice() {
            out.push(vec![format!(
                "UPDATE {pt} SET {} WHERE {w0}",
                cols_set_eq(&ctx.pk_names, &ctx.k_star)?
            )]);
        }
        if !ctx.ref_hints.is_empty() {
            let all_set: Vec<String> = ctx
                .ref_hints
                .iter()
                .map(|(c, v)| format!("{} = {v}", qi(c)))
                .collect();
            out.push(vec![format!("UPDATE {pt} SET {} WHERE {w0}", all_set.join(", "))]);
            let non_pk_set: Vec<String> = ctx
                .ref_hints
                .iter()
                .filter(|(c, _)| !is_pk_column(ctx.primary_schema, c))
                .map(|(c, v)| format!("{} = {v}", qi(c)))
                .collect();
            if !non_pk_set.is_empty() && non_pk_set.len() != all_set.len() {
                out.push(vec![format!("UPDATE {pt} SET {} WHERE {w0}", non_pk_set.join(", "))]);
            }
        }
    }
    if let Some(ch) = world.child_schema() {
        let (ct, c_pk, fk_names) = (qi(&ch.table_name), qi(&ch.pk_col), ch.fk_cols.names());
        let first_c = query_sqlite_relation(db, &format!("SELECT {c_pk} FROM {ct} ORDER BY {c_pk} ASC LIMIT 1"))?
            .rows
            .into_iter()
            .next();
        if let Some(first_c) = first_c {
            let cid_lit = scalar_sql_literal(&first_c[0])?;
            let parents = query_sqlite_relation(db, &format!("SELECT {pk_proj} FROM {pt} ORDER BY {pk_proj} ASC LIMIT 8"))?.rows;
            for p_key in &parents {
                out.push(vec![format!(
                    "UPDATE {ct} SET {}, {} = 777 WHERE {c_pk} = {cid_lit}",
                    cols_set_eq(&fk_names, p_key)?,
                    qi(&ch.counted_col),
                )]);
            }
        }
    }
    if let Some(j) = world.junction() {
        for active in [0, 1] {
            out.push(vec![format!("UPDATE {} SET {} = {active}", qi(&j.right_table), qi(&j.right_active_col))]);
        }
    }
    if let Some(st) = world.star_schema() {
        let (mid_q, leaf_q, mid_pk, leaf_fk) = (qi(&st.mid_table), qi(&st.leaf_table), qi(&st.mid_pk_col), qi(&st.leaf_mid_fk_col));
        let mid_ids = query_sqlite_relation(db, &format!("SELECT {mid_pk} FROM {mid_q} ORDER BY {mid_pk} ASC LIMIT 2"))?.rows;
        if mid_ids.len() >= 2 {
            let (m0, m1) = (scalar_sql_literal(&mid_ids[0][0])?, scalar_sql_literal(&mid_ids[1][0])?);
            out.push(vec![format!("UPDATE {leaf_q} SET {leaf_fk} = {m1} WHERE {leaf_fk} = {m0}")]);
        }
        out.push(vec![format!("UPDATE {mid_q} SET {} = {}", qi(&st.mid_status_col), sql_str(&st.mid_open_val))]);
    }
    Ok(out)
}

type InsertCandidatePair = (Vec<String>, Vec<String>);

fn build_insert_candidates(ctx: &ZeroRowCtx<'_>) -> Result<Vec<InsertCandidatePair>, F> {
    let (world, db, pt, pk_proj) = (ctx.world, ctx.db, ctx.pt.as_str(), ctx.pk_proj.as_str());
    let syn_ins = synthesize_primary_insert_sql(world, ctx.primary_schema, &ctx.syn_parent, 1)?;
    let mut out = vec![(
        vec![synthesize_primary_insert_sql(world, ctx.primary_schema, &ctx.k_star, 0)?],
        vec![syn_ins.clone()],
    )];
    if !ctx.ref_hints.is_empty() {
        out.push((
            vec![synthesize_generic_table_insert_sql(world, ctx.primary_schema, 0, &ctx.ref_hints)],
            vec![syn_ins],
        ));
    }
    if let Some(ch) = world.child_schema() {
        let child_schema = db.discover_table_schema(&ch.table_name).map_err(|e| F::Evaluation(e.to_string()))?;
        let parents = query_sqlite_relation(db, &format!("SELECT {pk_proj} FROM {pt} ORDER BY {pk_proj} ASC LIMIT 8"))?.rows;
        for (idx, p_key) in parents.iter().enumerate() {
            let pos = synthesize_child_insert_sql(world, &child_schema, p_key, 90_000 + idx as i64, 777, 0);
            let neg = synthesize_child_insert_sql(world, &child_schema, &ctx.syn_parent, 91_000 + idx as i64, 0, 1);
            if let (Ok(ins_c), Ok(neg_c)) = (pos, neg) {
                out.push((vec![ins_c], vec![neg_c]));
            }
        }
    }
    if let (Some(st), Some(pk0)) = (world.star_schema(), ctx.first_pk.as_deref()) {
        let mid_schema = db.discover_table_schema(&st.mid_table).map_err(|e| F::Evaluation(e.to_string()))?;
        let pos = synthesize_mid_insert_sql(world, &mid_schema, pk0, 95_000, &st.mid_open_val, 0);
        let neg = synthesize_mid_insert_sql(world, &mid_schema, &ctx.syn_parent, 95_001, &st.mid_void_val, 1);
        if let (Ok(ins_m), Ok(neg_m)) = (pos, neg) {
            out.push((vec![ins_m], vec![neg_m]));
        }
    }
    Ok(out)
}

fn is_pk_column(schema: &TableSchema, col_name: &str) -> bool {
    schema
        .columns
        .iter()
        .any(|c| c.name.eq_ignore_ascii_case(col_name) && c.is_primary_key())
}

fn build_non_contradiction_fallback_worlds(
    world: &ProceduralSqlWorld,
    db: &SqlxMultiDbBackend,
    ref_tables: &BTreeSet<String>,
    cand_tables: &BTreeSet<String>,
    reference_sql: &str,
    reads: &[(&str, &WireVisiblePage)],
) -> Result<Option<Vec<Vec<String>>>, F> {
    let target_tables = if ref_tables.is_empty() {
        if cand_tables.is_empty() {
            return Ok(None);
        }
        cand_tables
    } else {
        if cand_tables.is_disjoint(ref_tables) {
            return Ok(None);
        }
        ref_tables
    };

    let mut worlds = Vec::new();
    for tbl_low in target_tables {
        let schema = db
            .discover_table_schema(tbl_low)
            .map_err(|e| F::Evaluation(e.to_string()))?;
        let tbl_q = qi(&schema.table_name);
        worlds.push(vec![format!("DELETE FROM {tbl_q}")]);
        for variant in [0usize, 1] {
            worlds.push(vec![synthesize_generic_table_insert_sql(world, &schema, variant, &[])]);
        }
        for sql in std::iter::once(reference_sql).chain(reads.iter().map(|(s, _)| *s)) {
            let hints = extract_sql_column_value_hints(&schema, sql);
            if !hints.is_empty() {
                // Filter out PK columns ONLY on the whole-table `UPDATE` witness so whole-table
                // `UPDATE` never creates duplicate-PK collisions; keep PK hints for `INSERT`.
                let non_pk_set_list: Vec<String> = hints
                    .iter()
                    .filter(|(col, _)| !is_pk_column(&schema, col))
                    .map(|(col, lit)| format!("{} = {lit}", qi(col)))
                    .collect();
                if !non_pk_set_list.is_empty() {
                    worlds.push(vec![format!("UPDATE {tbl_q} SET {}", non_pk_set_list.join(", "))]);
                }
                worlds.push(vec![synthesize_generic_table_insert_sql(world, &schema, 0, &hints)]);
            }
        }
    }
    Ok(Some(worlds))
}

fn is_ident_cont_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_sql_column_value_hints<'a>(
    schema: &'a TableSchema,
    sql: &str,
) -> Vec<(&'a str, String)> {
    let mut out = Vec::new();
    let lower_sql = sql.to_ascii_lowercase();
    for col in &schema.columns {
        let col_low = col.name.to_ascii_lowercase();
        for (quoted, pat) in [(true, format!("\"{col_low}\"")), (false, col_low.clone())] {
            let mut search_from = 0usize;
            while let Some(rel_pos) = lower_sql[search_from..].find(&pat) {
                let start_idx = search_from + rel_pos;
                let after_idx = start_idx + pat.len();
                let (before_ok, after_ok) = if quoted {
                    (true, true)
                } else {
                    (
                        start_idx == 0 || !is_ident_cont_byte(sql.as_bytes()[start_idx - 1]),
                        after_idx >= sql.len() || !is_ident_cont_byte(sql.as_bytes()[after_idx]),
                    )
                };
                search_from = after_idx;
                if !before_ok || !after_ok {
                    continue;
                }
                let rest = sql[after_idx..].trim_start();
                if let Some(lit) = parse_comparison_rhs_literal(rest, col.col_type) {
                    if !out.iter().any(|(c, _)| *c == col.name.as_str()) {
                        out.push((col.name.as_str(), lit));
                    }
                    break;
                }
            }
        }
    }
    out
}

fn parse_comparison_rhs_literal(rest: &str, col_type: CanonicalSqlType) -> Option<String> {
    let rest_up = rest.to_ascii_uppercase();
    if rest_up.starts_with("IS NULL") {
        return Some("NULL".to_string());
    }
    let (op, rhs) = ["<=", ">=", "=", ">", "<"]
        .into_iter()
        .find_map(|cand| rest.strip_prefix(cand).map(|r| (cand, r.trim_start())))?;
    if let Some(after_quote) = rhs.strip_prefix('\'') {
        let mut lit = String::new();
        let mut chars = after_quote.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    lit.push('\'');
                    chars.next();
                } else {
                    return (op == "=").then(|| sql_str(&lit));
                }
            } else {
                lit.push(ch);
            }
        }
        return None;
    }
    let num_len = rhs
        .chars()
        .enumerate()
        .take_while(|&(i, c)| c.is_ascii_digit() || c == '.' || (i == 0 && c == '-'))
        .map(|(_, c)| c.len_utf8())
        .sum::<usize>();
    if num_len == 0 {
        return None;
    }
    let raw_num = &rhs[..num_len];
    match col_type {
        CanonicalSqlType::Integer | CanonicalSqlType::Boolean => {
            let n = raw_num.parse::<i64>().ok()?;
            let target = match op {
                ">" => n.saturating_add(1),
                "<" => n.saturating_sub(1),
                _ => n,
            };
            Some(target.to_string())
        }
        CanonicalSqlType::Real => {
            let f = raw_num.parse::<f64>().ok()?;
            let target = match op {
                ">" => f + 1.0,
                "<" => f - 1.0,
                _ => f,
            };
            Some(format!("{target:?}"))
        }
        CanonicalSqlType::Text
        | CanonicalSqlType::Blob
        | CanonicalSqlType::Timestamp
        | CanonicalSqlType::Json => None,
    }
}
