//! A plain JOIN's physical source frame. Each source adds a distinct catalog
//! relation; ON sees only that prefix. USING keys that would already be
//! ambiguous on the left cannot become coalesced through another hop.
#[path = "projection.rs"]
mod projection;

use super::super::{
    expr_family::emit_full_scoped_select_exprs,
    mealy_heads::{emit_capped_projection, emit_from_tails_ord_and_core},
    AllSchemasUsing, CompiledReadRelationSpec, DiscoveredUsingPair, PhysicalScope,
    ScopedColumnTyping,
};
use crate::{schema::TableSchema, SqlDialectKind};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Frame {
    pub tables: u8,
    self_table: u8,
    pub merged: u32,
}

impl Frame {
    fn count(self) -> u32 {
        self.tables.count_ones() + u32::from(self.self_table != 0)
    }

    pub(super) fn suffix(self) -> String {
        format!("{}_{}_{}", self.tables, self.merged, self.self_table)
    }
}

struct UsingEdge<'a> {
    endpoints: u8,
    keys: u32,
    clause: &'a str,
}

pub(super) struct Sources<'a> {
    pub frames: BTreeMap<Frame, Vec<String>>,
    pub keys: BTreeMap<&'a str, u32>,
}

impl<'a> Sources<'a> {
    pub fn build(
        relations: &'a [CompiledReadRelationSpec],
        pairs: &'a [DiscoveredUsingPair],
        shared: Option<&'a AllSchemasUsing>,
        dialect: SqlDialectKind,
    ) -> Self {
        let mut keys = BTreeMap::new();
        fn register<'a>(keys: &mut BTreeMap<&'a str, u32>, cols: &'a BTreeSet<String>) -> u32 {
            cols.iter().fold(0, |set, col| {
                let bit = 1_u32 << keys.len();
                set | *keys.entry(col.as_str()).or_insert(bit)
            })
        }
        let mut edges = Vec::new();
        for pair in pairs {
            edges.push(UsingEdge {
                endpoints: (1 << pair.i) | (1 << pair.j),
                keys: register(&mut keys, &pair.col_keys),
                clause: &pair.using_clause,
            });
        }
        if let Some(AllSchemasUsing::TypedShared(all)) = shared {
            edges.push(UsingEdge {
                endpoints: (1 << relations.len()) - 1,
                keys: register(&mut keys, &all.col_keys),
                clause: &all.using_clause,
            });
        }
        let memberships: Vec<u32> = relations
            .iter()
            .map(|relation| {
                keys.iter().fold(0, |mask, (name, bit)| {
                    if relation.col_keys.contains(*name) {
                        mask | bit
                    } else {
                        mask
                    }
                })
            })
            .collect();
        let mut frames = BTreeMap::new();
        for (idx, rel) in relations.iter().enumerate() {
            frames.insert(
                Frame {
                    tables: 1 << idx,
                    merged: 0,
                    self_table: 0,
                },
                vec![rel.tbl_term_name.clone()],
            );
            if rel.has_self_fk {
                let frame = Frame {
                    tables: 1 << idx,
                    merged: 0,
                    self_table: 1 << idx,
                };
                let (a, b) = self_aliases(dialect);
                let t = &rel.tbl_term_name;
                frames.insert(
                    frame,
                    vec![format!(
                        "{t} K_AS {a} join_operator {t} K_AS {b} K_ON pn_pred_{}",
                        frame.suffix()
                    )],
                );
            }
        }
        // The existing plain SELECT accepts a base and up to three JOIN hops.
        for count in 1..4 {
            let prefixes: Vec<_> = frames
                .keys()
                .copied()
                .filter(|f| f.count() == count)
                .collect();
            for prev in prefixes {
                let mut seen = 0_u32;
                let mut ambiguous = 0_u32;
                for (idx, &columns) in memberships.iter().enumerate() {
                    if prev.tables & (1 << idx) != 0 {
                        ambiguous |= seen & columns;
                        seen |= columns;
                    }
                }
                if prev.self_table != 0 {
                    ambiguous |= memberships[prev.self_table.trailing_zeros() as usize];
                }
                ambiguous &= !prev.merged;
                for (idx, relation) in relations.iter().enumerate() {
                    let bit = 1 << idx;
                    if prev.tables & bit != 0 {
                        continue;
                    }
                    let next = Frame {
                        tables: prev.tables | bit,
                        merged: prev.merged & !memberships[idx],
                        ..prev
                    };
                    let prefix = format!(
                        "pn_src_{} join_operator {}",
                        prev.suffix(),
                        relation.tbl_term_name
                    );
                    let constraint = format!("{prefix} K_ON pn_pred_{}", next.suffix());
                    frames.entry(next).or_default().push(constraint);
                    if let Some(AllSchemasUsing::EmptySchemaFallback(clause)) = shared {
                        frames
                            .entry(next)
                            .or_default()
                            .push(format!("{prefix} {clause}"));
                    }
                    for edge in &edges {
                        if edge.endpoints & bit == 0
                            || edge.endpoints & prev.tables == 0
                            || edge.keys & ambiguous != 0
                        {
                            continue;
                        }
                        let target = Frame {
                            merged: next.merged | edge.keys,
                            ..next
                        };
                        let branch = format!("{prefix} {}", edge.clause);
                        let alternatives = frames.entry(target).or_default();
                        if !alternatives.contains(&branch) {
                            alternatives.push(branch);
                        }
                    }
                }
            }
        }
        Self { frames, keys }
    }

    pub fn emit(&self, out: &mut String, relations: &[CompiledReadRelationSpec]) {
        let mut by_mask = BTreeMap::<u8, Vec<String>>::new();
        for (frame, branches) in &self.frames {
            let symbol = format!("pn_src_{}", frame.suffix());
            let _ = writeln!(out, "{symbol}: {}", branches.join(" | "));
            if frame.self_table != 0 || frame.tables.count_ones() < 2 {
                continue;
            }
            if !relations.iter().any(|r| r.allowed_single)
                || relations
                    .iter()
                    .enumerate()
                    .any(|(i, r)| frame.tables & (1 << i) != 0 && r.allowed_single)
            {
                by_mask.entry(frame.tables).or_default().push(symbol);
            }
        }
        for (mask, branches) in by_mask {
            let _ = writeln!(out, "pn_from_{mask}: {}", branches.join(" | "));
        }
    }
}

fn self_aliases(dialect: SqlDialectKind) -> (&'static str, &'static str) {
    match dialect {
        SqlDialectKind::MySql => (r#""self_a""#, r#""self_b""#),
        SqlDialectKind::Sqlite | SqlDialectKind::Postgres => (r#""self_a"i"#, r#""self_b"i"#),
    }
}

impl Sources<'_> {
    pub fn emit_reads(
        &self,
        out: &mut String,
        terminals: &mut Vec<String>,
        schemas: &[&TableSchema],
        relations: &[CompiledReadRelationSpec],
        dialect: SqlDialectKind,
        analytical: bool,
    ) {
        self.emit(out, relations);
        let operands = projection::operands(self, schemas, relations, terminals, dialect);
        let shared_post = relations.len() > 2;
        let frames: Vec<_> = self
            .frames
            .keys()
            .copied()
            .filter(|f| f.count() >= 2)
            .collect();
        if shared_post {
            emit_post(out, &frames, &operands, dialect);
        }
        let scopes: Vec<_> = frames
            .into_iter()
            .map(|frame| {
                let field = |kind: usize| {
                    let arms: Vec<_> = operands
                        .iter()
                        .filter(|op| op.visible_in(frame))
                        .filter_map(|op| op.column(kind))
                        .collect();
                    (!arms.is_empty()).then(|| arms.join(" | "))
                };
                let typing = ScopedColumnTyping {
                    dialect,
                    physical_scope: (frame.tables != frame.self_table)
                        .then_some(PhysicalScope::Visible(frame.tables & !frame.self_table)),
                    num_col_ref_rhs: field(0),
                    non_num_col_ref_rhs: field(1),
                    text_col_ref_rhs: field(2),
                    bool_col_ref_rhs: field(3),
                };
                (frame, typing)
            })
            .collect();
        self.emit_heads(out, &scopes, relations, dialect, analytical, shared_post);
    }

    fn emit_heads(
        &self,
        out: &mut String,
        scopes: &[(Frame, ScopedColumnTyping)],
        relations: &[CompiledReadRelationSpec],
        dialect: SqlDialectKind,
        analytical: bool,
        shared_post: bool,
    ) {
        let mut starts = projection::first::Starts::default();
        let mut ordered = Vec::new();
        let mut core = Vec::new();
        let mut cte = Vec::new();
        for (frame, typing) in scopes {
            let begin = out.len();
            let suffix = frame.suffix();
            let prefix = format!("pn_{suffix}_");
            let scalar = format!("{prefix}sc_");
            let mut tables: Vec<_> = relations
                .iter()
                .enumerate()
                .filter(|(i, _)| frame.tables & !frame.self_table & (1 << i) != 0)
                .map(|(_, r)| r.tbl_term_name.as_str())
                .collect();
            if frame.self_table != 0 {
                let (a, b) = self_aliases(dialect);
                tables.extend([a, b]);
            }
            let wildcard = format!(r#"( {} ) "." "*""#, tables.join(" | "));
            if shared_post {
                projection::fields(out, &prefix, &scalar, typing, &wildcard);
            } else {
                emit_full_scoped_select_exprs(out, &prefix, &scalar, typing, &wildcard, false);
            }
            if !shared_post {
                let _ = writeln!(out, "pn_pred_{suffix}: {scalar}expr");
            }
            if !frame.eligible(relations) {
                continue;
            }
            if shared_post {
                for ending in ["core", "ord"] {
                    for kind in ["sc", "agg", "grp"] {
                        let after = format!("{prefix}after_{kind}_{ending}");
                        bind_constant(
                            out,
                            &after,
                            &format!("pne_f_{kind}_{ending}"),
                            frame.requirements(),
                        );
                        let _ = writeln!(
                            out,
                            "{prefix}f_{kind}_{ending}: K_FROM pn_src_{suffix} {after}"
                        );
                    }
                }
            } else {
                emit_from_tails_ord_and_core(
                    out,
                    &prefix,
                    Some(&format!("pn_src_{suffix}")),
                    &format!("{scalar}expr"),
                    &format!("{scalar}proj_expr"),
                    &format!("{prefix}having_expr"),
                    &format!("{prefix}agg_having_expr"),
                    &format!("{scalar}ordering_term"),
                    &format!("{prefix}agg_ordering_term"),
                    &format!("{prefix}ordering_term"),
                    false,
                );
            }
            let grouped_field = analytical.then(|| {
                let calc = format!("{prefix}group_calc");
                super::super::analytical::emit_grouped_field(out, &calc, &prefix);
                format!("{calc}_mark")
            });
            for (ending, heads) in [("core", &mut core), ("ord", &mut ordered)] {
                let head = format!("{prefix}{ending}");
                let fields = [
                    format!("{scalar}res_col"),
                    format!("{prefix}agg_res_col"),
                    format!("{prefix}res_col"),
                ];
                let tails = ["sc", "agg", "grp"].map(|kind| format!("{prefix}f_{kind}_{ending}"));
                emit_capped_projection(
                    out,
                    &head,
                    &format!("{head}_"),
                    super::super::MAX_SELECT_PROJECTION_COLS,
                    fields.each_ref().map(String::as_str),
                    tails.each_ref().map(String::as_str),
                    grouped_field.as_deref(),
                );
                heads.push(head);
            }
            if analytical {
                // Computed CTE fields need an exported name unless the WITH
                // declaration supplies its own column list. The scalar,
                // aggregate and mixed states retain their usual GROUP rules.
                let head = format!("{prefix}cte");
                let scalar_field = format!("{head}_scalar");
                let aggregate_field = format!("{head}_aggregate");
                let any_field = format!("{head}_any");
                let mut direct =
                    if typing.num_col_ref_rhs.is_some() || typing.non_num_col_ref_rhs.is_some() {
                        format!("{scalar}col_ref | ")
                    } else {
                        String::new()
                    };
                if typing.bool_col_ref_rhs.is_some() {
                    let _ = write!(direct, "{scalar}bool_col_ref | ");
                }
                let _ = writeln!(out, "{scalar_field}: {direct}{scalar}select_value OUTPUT_ALIAS\n{aggregate_field}: {prefix}agg_proj_expr OUTPUT_ALIAS\n{any_field}: {scalar_field} | {aggregate_field}");
                let group_field = format!("{prefix}group_calc_calc OUTPUT_ALIAS");
                let tails = ["sc", "agg", "grp"].map(|kind| format!("{prefix}f_{kind}_ord"));
                emit_capped_projection(
                    out,
                    &head,
                    &format!("{head}_"),
                    super::super::MAX_SELECT_PROJECTION_COLS,
                    [&scalar_field, &aggregate_field, &any_field],
                    tails.each_ref().map(String::as_str),
                    Some(&group_field),
                );
                cte.push(head);
            }
            if shared_post {
                let suspended = starts.include(&prefix, &out[begin..], analytical);
                out.push_str(&suspended);
            }
        }
        if shared_post {
            starts.emit(out);
            return;
        }
        for (name, heads) in [("pn_ordered", ordered), ("pn_core", core), ("pn_cte", cte)] {
            if heads.is_empty() {
                continue;
            }
            let _ = writeln!(out, "{name}: {}", heads.join(" | "));
        }
    }
}

impl Frame {
    fn eligible(self, relations: &[CompiledReadRelationSpec]) -> bool {
        !relations.iter().any(|r| r.allowed_single)
            || relations
                .iter()
                .enumerate()
                .any(|(i, r)| self.tables & (1 << i) != 0 && r.allowed_single)
    }

    fn requirements(self) -> u64 {
        u64::from(self.tables & !self.self_table)
            | (u64::from(self.self_table) << 6)
            | (u64::from(self.merged) << 12)
    }
}

/// At the ON/WHERE cursor the consumed source clause fixes the visible frame.
/// Native rule parameters are safe there. Before FROM the frames are ambiguous
/// and these expression symbols must not be shared between speculative callers.
fn bind_constant(out: &mut String, name: &str, target: &str, value: u64) {
    // Recursive Lark compilation installs an unconditional temporary alias.
    // A nontrivial argument on that alias cannot be inlined by llguidance.
    // Only the unparameterized entry can call its private parameter setter;
    // all edges to a recursively pending shared rule therefore forward '_'.
    let _ = writeln!(
        out,
        "{name}: {name}_bind::{value}\n{name}_bind::_: {target}::_ %if le(_, 0xffffffffffffffff)"
    );
}

fn emit_post(
    out: &mut String,
    scopes: &[Frame],
    operands: &[projection::Operand],
    dialect: SqlDialectKind,
) {
    use super::super::super::scoped_rules::atoms;
    let mut leaf = |kind: &str, slot: usize| {
        let arms: Vec<_> = operands.iter().filter_map(|op| op.post_arm(slot)).collect();
        if arms.is_empty() {
            return None;
        }
        let name = format!("pne_leaf_{kind}");
        let _ = writeln!(out, "{name}::_: {}", arms.join(" | "));
        Some(name)
    };
    let typing = ScopedColumnTyping {
        dialect,
        physical_scope: Some(PhysicalScope::JoinedFrame),
        num_col_ref_rhs: leaf("num", 0),
        non_num_col_ref_rhs: leaf("other", 1),
        text_col_ref_rhs: leaf("text", 2),
        bool_col_ref_rhs: leaf("bool", 3),
    };
    let visible: BTreeSet<_> = scopes
        .iter()
        .map(|f| f.tables & !f.self_table)
        .filter(|m| *m != 0)
        .collect();
    for kind in ["exists", "scalar"] {
        let arms: Vec<_> = visible
            .iter()
            .map(|mask| format!("nested_{kind}_{mask} %if eq([0:6], {mask})"))
            .collect();
        let _ = writeln!(out, "pne_nested_{kind}::_: {}", arms.join(" | "));
    }
    let mut template = String::new();
    emit_full_scoped_select_exprs(&mut template, "pne_", "pne_sc_", &typing, r#""*""#, false);
    emit_from_tails_ord_and_core(
        &mut template,
        "pne_",
        None,
        "pne_sc_expr",
        "pne_sc_proj_expr",
        "pne_having_expr",
        "pne_agg_having_expr",
        "pne_sc_ordering_term",
        "pne_agg_ordering_term",
        "pne_ordering_term",
        false,
    );
    // Native Lark rejects a parameter on schema-independent leaves. Propagate
    // it from guarded columns and nested-query terminals to their callers.
    let mut inputs = BTreeMap::<&str, Vec<&str>>::new();
    let mut rule = "";
    for line in template.lines() {
        let body = if let Some((name, rhs)) = line
            .split_once(':')
            .filter(|(name, _)| name.starts_with("pne_"))
        {
            rule = name.trim_end();
            rhs
        } else {
            line
        };
        atoms(body, |word, is_atom| {
            if is_atom && word.starts_with("pne_") {
                inputs.entry(rule).or_default().push(word);
            }
        });
    }
    let mut inherited: BTreeSet<_> = inputs
        .values()
        .flatten()
        .copied()
        .filter(|name| name.starts_with("pne_leaf_") || name.starts_with("pne_nested_"))
        .collect();
    loop {
        let previous = inherited.len();
        for (&name, deps) in &inputs {
            if deps.iter().any(|dep| inherited.contains(dep)) {
                inherited.insert(name);
            }
        }
        if inherited.len() == previous {
            break;
        }
    }
    for line in template.lines() {
        let (name, body) = line.split_once(':').unwrap_or(("", line));
        let name = name.trim_end();
        // llguidance's native one-use shortcut cannot inline a production
        // called with a constant parameter. Keep its actual frame entry points.
        let entry = name == "pne_sc_expr" || name.starts_with("pne_f_");
        if entry {
            let _ = write!(out, "{name}::_: ( ");
        }
        atoms(if entry { body } else { line }, |word, is_atom| {
            out.push_str(word);
            if is_atom && inherited.contains(word) {
                out.push_str("::_");
            }
        });
        if entry {
            out.push_str(" ) %if le(_, 0xffffffffffffffff)");
        }
        out.push('\n');
    }
    for frame in scopes {
        let id = frame.requirements();
        let suffix = frame.suffix();
        bind_constant(out, &format!("pn_pred_{suffix}"), "pne_sc_expr", id);
    }
}
