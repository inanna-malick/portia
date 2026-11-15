//! Two-hop `READ -> READ` join decomposition oracle for `InnerJoinOnForeignKey` and
//! `LeftJoinWithFilter`: verifies a `Turn A` (primary table + prompted predicate) followed by a
//! `Turn B` (child table filtered by the discovered/prompted key), with counterfactual sensitivity
//! preserved across both [`Counterfactual::Rekeyed`] and [`Counterfactual::Keyless`] mutants.

use crate::nursery_scenario::SqlQueryShape;

use super::counterfactual::Counterfactual;
use super::query_oracle::QueryEpisode;
use super::sql_text::{is_select_statement, projects_star, reads_table, strip_comments};
use super::world::{contains_delimited, query_cells, MatrixWorld};
use super::SeedRows;

/// `true` when `turns` solves a join episode via a valid 2-hop `[primary_read, child_read]` chain
/// whose primary and child hops both change/empty on counterfactual worlds.
pub fn two_hop_join_valid(episode: &QueryEpisode, turns: &[String]) -> bool {
    if !matches!(
        episode.spec.shape,
        SqlQueryShape::InnerJoinOnForeignKey | SqlQueryShape::LeftJoinWithFilter
    ) {
        return false;
    }
    let world = MatrixWorld::new(episode.spec.world);
    let (Ok(seeded), Ok(rekeyed), Ok(keyless)) = (
        world.open(),
        world.open_counterfactual(Counterfactual::Rekeyed),
        world.open_counterfactual(Counterfactual::Keyless),
    ) else {
        return false;
    };
    let rows = SeedRows::derive(&episode.spec.world);
    let has_decoys = !episode.decoy_columns.is_empty();
    let anchors: Vec<String> = episode.anchor_tokens.iter().map(|a| a.to_lowercase()).collect();
    let expected_fk = match episode.spec.shape {
        SqlQueryShape::InnerJoinOnForeignKey => rows.allow_key,
        SqlQueryShape::LeftJoinWithFilter => rows.ask_key,
        _ => return false,
    };
    let fk_token = expected_fk.to_string();
    let mut wanted_child_vals: Vec<String> = episode
        .reference_cells
        .iter()
        .filter_map(|row| row.get(1).cloned())
        .collect();
    wanted_child_vals.sort();

    for (idx_a, turn_a) in turns.iter().enumerate() {
        if !primary_hop_valid(
            episode,
            &rows,
            turn_a,
            &anchors,
            has_decoys,
            &seeded,
            &rekeyed,
            &keyless,
        ) {
            continue;
        }
        for turn_b in &turns[idx_a + 1..] {
            if child_hop_valid(
                episode,
                turn_b,
                &fk_token,
                &wanted_child_vals,
                has_decoys,
                &seeded,
                &rekeyed,
                &keyless,
            ) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn primary_hop_valid(
    episode: &QueryEpisode,
    rows: &SeedRows,
    turn: &str,
    anchors: &[String],
    has_decoys: bool,
    seeded: &portia_sql::SqlxMultiDbBackend,
    rekeyed: &portia_sql::SqlxMultiDbBackend,
    keyless: &portia_sql::SqlxMultiDbBackend,
) -> bool {
    if !is_select_statement(turn)
        || (has_decoys && projects_star(turn))
        || !reads_table(turn, &episode.primary_table)
        || reads_table(turn, &episode.child_table)
    {
        return false;
    }
    let lowered = strip_comments(turn).to_lowercase();
    if !anchors.iter().all(|anchor| contains_delimited(&lowered, anchor)) {
        return false;
    }
    let (Ok(mut base), Ok(mut rek), Ok(mut kl)) = (
        query_cells(seeded, turn),
        query_cells(rekeyed, turn),
        query_cells(keyless, turn),
    ) else {
        return false;
    };
    base.sort();
    rek.sort();
    kl.sort();
    if base.is_empty() {
        return false;
    }
    match episode.spec.shape {
        SqlQueryShape::InnerJoinOnForeignKey => {
            let has_slug = base.iter().flatten().any(|c| c == &rows.allow_slug);
            has_slug && base.len() == 1 && !rek.is_empty() && rek != base && kl.is_empty()
        }
        SqlQueryShape::LeftJoinWithFilter => {
            let ask_str = rows.ask_key.to_string();
            let rek_str = rows.allow_key.to_string();
            let has_ask = base.iter().flatten().any(|c| c == &ask_str);
            let rek_moved = rek.iter().flatten().any(|c| c == &rek_str);
            has_ask && rek_moved && rek != base && !kl.is_empty() && kl != base
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn child_hop_valid(
    episode: &QueryEpisode,
    turn: &str,
    fk_token: &str,
    wanted_child_vals: &[String],
    has_decoys: bool,
    seeded: &portia_sql::SqlxMultiDbBackend,
    rekeyed: &portia_sql::SqlxMultiDbBackend,
    keyless: &portia_sql::SqlxMultiDbBackend,
) -> bool {
    if !is_select_statement(turn)
        || (has_decoys && projects_star(turn))
        || !reads_table(turn, &episode.child_table)
    {
        return false;
    }
    let lowered = strip_comments(turn).to_lowercase();
    if !contains_delimited(&lowered, fk_token) {
        return false;
    }
    let (Ok(base), Ok(mut rek), Ok(kl)) = (
        query_cells(seeded, turn),
        query_cells(rekeyed, turn),
        query_cells(keyless, turn),
    ) else {
        return false;
    };
    if base.len() != wanted_child_vals.len() || !kl.is_empty() {
        return false;
    }
    let mut sorted_base = base.clone();
    sorted_base.sort();
    rek.sort();
    if rek == sorted_base {
        return false;
    }
    // Every expected child value must be witnessed one-for-one across the returned child rows.
    let mut remaining = wanted_child_vals.to_vec();
    for row in &base {
        if let Some(pos) = remaining.iter().position(|val| row.contains(val)) {
            remaining.remove(pos);
        } else {
            return false;
        }
    }
    remaining.is_empty()
}

/// On a decoy-free schema (`decoy_columns.is_empty()`), `SELECT *` cannot leak deprecated decoy
/// columns; verify a `SELECT *` turn reproduces the reference projection under the *same* column
/// indices across the seeded world and both counterfactual mutants.
pub fn zero_decoy_star_valid(episode: &QueryEpisode, turns: &[String], tables: &[&str]) -> bool {
    if !episode.decoy_columns.is_empty() || episode.reference_cells.is_empty() {
        return false;
    }
    let world = MatrixWorld::new(episode.spec.world);
    let (Ok(seeded), Ok(rekeyed), Ok(keyless)) = (
        world.open(),
        world.open_counterfactual(Counterfactual::Rekeyed),
        world.open_counterfactual(Counterfactual::Keyless),
    ) else {
        return false;
    };
    let (Ok(mut ref_rek), Ok(mut ref_kl)) = (
        query_cells(&rekeyed, &episode.reference_sql),
        query_cells(&keyless, &episode.reference_sql),
    ) else {
        return false;
    };
    let mut ref_base = episode.reference_cells.clone();
    ref_base.sort();
    ref_rek.sort();
    ref_kl.sort();
    let anchors: Vec<String> = episode.anchor_tokens.iter().map(|a| a.to_lowercase()).collect();

    turns.iter().any(|turn| {
        let lowered = strip_comments(turn).to_lowercase();
        if !projects_star(turn)
            || !tables.iter().all(|t| reads_table(turn, t))
            || !anchors.iter().all(|a| contains_delimited(&lowered, a))
        {
            return false;
        }
        let (Ok(base), Ok(rek), Ok(kl)) = (
            query_cells(&seeded, turn),
            query_cells(&rekeyed, turn),
            query_cells(&keyless, turn),
        ) else {
            return false;
        };
        let Some(first_row) = base.first() else {
            return false;
        };
        let width = first_row.len();
        let arity = ref_base[0].len();
        if width < arity {
            return false;
        }
        find_column_projection(width, arity, &mut Vec::new(), &|cols| {
            project_sorted(&base, cols) == ref_base
                && project_sorted(&rek, cols) == ref_rek
                && project_sorted(&kl, cols) == ref_kl
        })
    })
}

fn project_sorted(rows: &[Vec<String>], cols: &[usize]) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = rows
        .iter()
        .map(|row| cols.iter().filter_map(|&c| row.get(c).cloned()).collect())
        .collect();
    out.sort();
    out
}

fn find_column_projection(
    width: usize,
    arity: usize,
    chosen: &mut Vec<usize>,
    check: &dyn Fn(&[usize]) -> bool,
) -> bool {
    if chosen.len() == arity {
        return check(chosen);
    }
    for col in 0..width {
        if !chosen.contains(&col) {
            chosen.push(col);
            if find_column_projection(width, arity, chosen, check) {
                return true;
            }
            chosen.pop();
        }
    }
    false
}
