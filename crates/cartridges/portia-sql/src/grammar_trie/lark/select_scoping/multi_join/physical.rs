//! A plain JOIN's physical source frame. Each source adds a distinct catalog
//! relation; ON sees only that prefix. USING keys that would already be
//! ambiguous on the left cannot become coalesced through another hop.
#[path = "projection.rs"]
mod projection;

use super::super::{
    expr_family::emit_full_scoped_select_exprs,
    mealy_heads::{emit_capped_projection, emit_from_tails_ord_and_core, OrderedEnd},
    AllSchemasUsing, CompiledReadRelationSpec, DiscoveredUsingPair, PhysicalScope,
    ScopedColumnTyping, SubqueryBudget, MAX_SCOPED_QUALIFIER_RELATIONS,
};
use crate::{schema::TableSchema, SqlDialectKind};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

// Native Lark parameters reserve one bit per relation for physical qualifiers
// and one per relation for self-FK aliases. USING keys occupy the remaining bits.
const USING_OFFSET: usize = 2 * MAX_SCOPED_QUALIFIER_RELATIONS;
const MAX_USING_KEYS: usize = u64::BITS as usize - USING_OFFSET;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct TableIdx(u8);

impl TableIdx {
    fn new(index: usize) -> Self {
        assert!(
            index < MAX_SCOPED_QUALIFIER_RELATIONS,
            "physical JOIN table index {index} out of range"
        );
        Self(index as u8)
    }

    fn mask(self) -> u8 {
        1 << self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Frame {
    pub tables: u8,
    self_table: Option<TableIdx>,
    pub merged: u64,
}

impl Frame {
    pub(super) fn count(self) -> u32 {
        self.tables.count_ones() + u32::from(self.self_table.is_some())
    }

    fn self_mask(self) -> u8 {
        self.self_table.map_or(0, TableIdx::mask)
    }

    fn visible_tables(self) -> u8 {
        self.tables & !self.self_mask()
    }

    pub(super) fn suffix(self) -> String {
        format!("{}_{}_{}", self.tables, self.merged, self.self_mask())
    }
}

struct UsingEdge<'a> {
    endpoints: u8,
    keys: u64,
    clause: &'a str,
}

pub(super) struct Sources<'a> {
    pub frames: BTreeMap<Frame, Vec<String>>,
    on_frames: BTreeSet<Frame>,
    pub keys: BTreeMap<&'a str, u64>,
}

impl<'a> Sources<'a> {
    pub fn build(
        relations: &'a [CompiledReadRelationSpec],
        pairs: &'a [DiscoveredUsingPair],
        shared: Option<&'a AllSchemasUsing>,
        dialect: SqlDialectKind,
    ) -> Self {
        let mut keys = BTreeMap::new();
        // Discovery currently contributes at most eight two-key groups plus
        // two all-schema keys. If that grows beyond the native word, omit only
        // the entire unrepresentable USING clause. Never publish a partial key
        // set or spend slots on an omitted group.
        let mut edges = Vec::new();
        let mut register = |endpoints, cols: &'a BTreeSet<String>, clause: &'a str| {
            let new_keys = cols
                .iter()
                .filter(|col| !keys.contains_key(col.as_str()))
                .count();
            if new_keys > MAX_USING_KEYS - keys.len() {
                return;
            }
            let bits = cols.iter().fold(0, |set, col| {
                let index = keys.len();
                set | *keys.entry(col.as_str()).or_insert_with(|| 1_u64 << index)
            });
            edges.push(UsingEdge {
                endpoints,
                keys: bits,
                clause,
            });
        };
        for pair in pairs {
            register(
                (1 << pair.i) | (1 << pair.j),
                &pair.col_keys,
                &pair.using_clause,
            );
        }
        if let Some(AllSchemasUsing::TypedShared(all)) = shared {
            register((1 << relations.len()) - 1, &all.col_keys, &all.using_clause);
        }
        let memberships: Vec<u64> = relations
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
        let mut on_frames = BTreeSet::new();
        for (idx, rel) in relations.iter().enumerate() {
            let table = TableIdx::new(idx);
            frames.insert(
                Frame {
                    tables: table.mask(),
                    merged: 0,
                    self_table: None,
                },
                vec![rel.tbl_term_name.clone()],
            );
            if rel.has_self_fk {
                let frame = Frame {
                    tables: table.mask(),
                    merged: 0,
                    self_table: Some(table),
                };
                on_frames.insert(frame);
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
        for count in 1..=super::super::analytical::MAX_JOIN_HOPS as u32 {
            let prefixes: Vec<_> = frames
                .keys()
                .copied()
                .filter(|f| f.count() == count)
                .collect();
            for prev in prefixes {
                let mut seen = 0_u64;
                let mut ambiguous = 0_u64;
                for (idx, &columns) in memberships.iter().enumerate() {
                    if prev.tables & (1 << idx) != 0 {
                        ambiguous |= seen & columns;
                        seen |= columns;
                    }
                }
                if let Some(table) = prev.self_table {
                    ambiguous |= memberships[usize::from(table.0)];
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
                    on_frames.insert(next);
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
        Self { frames, on_frames, keys }
    }

    fn emit_sources(&self, out: &mut String, relations: &[CompiledReadRelationSpec], budget: SubqueryBudget) {
        let depth = budget.prefix();
        let mut by_mask = BTreeMap::<u8, Vec<String>>::new();
        for (frame, branches) in &self.frames {
            let symbol = format!("{depth}pn_src_{}", frame.suffix());
            let body = branches.join(" | ");
            let _ = write!(out, "{symbol}: ");
            super::super::super::scoped_rules::atoms(&body, |word, atom| {
                if atom && (word.starts_with("pn_src_") || word.starts_with("pn_pred_")) {
                    out.push_str(depth);
                }
                out.push_str(word);
            });
            out.push('\n');
            if frame.self_table.is_some() || frame.tables.count_ones() < 2 {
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
            let _ = writeln!(out, "{depth}pn_from_{mask}: {}", branches.join(" | "));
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
        for budget in SubqueryBudget::ALL {
            self.emit_sources(out, relations, budget);
        }
        let operands = projection::operands(self, schemas, relations, terminals, dialect);
        let shared_post = relations.len() > 2;
        let frames: Vec<_> = self
            .frames
            .keys()
            .copied()
            .filter(|f| f.count() >= 2 || analytical && f.eligible(relations))
            .collect();
        if shared_post {
            emit_post(out, &frames, &operands, dialect, analytical);
        }

        let scopes: Vec<_> = frames
            .into_iter()
            .map(|frame| {
                let allow_unique_bare = operands
                    .first()
                    .is_none_or(|op| (u64::from(frame.tables) & op.untyped_mask) == 0);
                let single_table = frame.count() == 1;
                let field = |kind: usize| {
                    let arms: Vec<_> = operands
                        .iter()
                        .filter(|op| op.visible_in(frame))
                        .filter_map(|op| {
                            op.column(
                                kind,
                                if op.is_untyped {
                                    single_table
                                } else {
                                    allow_unique_bare
                                },
                            )
                        })
                        .collect();
                    (!arms.is_empty()).then(|| arms.join(" | "))
                };
                let typing = ScopedColumnTyping {
                    dialect,
                    physical_scope: (frame.visible_tables() != 0)
                        .then_some(PhysicalScope::Visible(frame.visible_tables())),
                    num_col_ref_rhs: field(0),
                    non_num_col_ref_rhs: field(1),
                    text_col_ref_rhs: field(2),
                    bool_col_ref_rhs: field(3),
                };
                let generic = if shared_post {
                    projection::generic_column(&operands, frame)
                } else {
                    None
                };
                (frame, typing, generic)
            })
            .collect();
        self.emit_heads(out, &scopes, relations, dialect, analytical, shared_post);
    }

    fn emit_heads(
        &self,
        out: &mut String,
        scopes: &[(Frame, ScopedColumnTyping, Option<String>)],
        relations: &[CompiledReadRelationSpec],
        dialect: SqlDialectKind,
        analytical: bool,
        shared_post: bool,
    ) {
        let mut starts = projection::first::Starts::default();
        let mut ordered = Vec::new();
        let mut core = Vec::new();
        let mut cte = Vec::new();
        for (frame, typing, generic) in scopes {
            let begin = out.len();
            let suffix = frame.suffix();
            let prefix = format!("pn_{suffix}_");
            let scalar = format!("{prefix}sc_");
            let mut tables: Vec<_> = relations
                .iter()
                .enumerate()
                .filter(|(i, _)| frame.visible_tables() & (1 << i) != 0)
                .map(|(_, r)| r.tbl_term_name.as_str())
                .collect();
            if frame.self_table.is_some() {
                let (a, b) = self_aliases(dialect);
                tables.extend([a, b]);
            }
            let wildcard = format!("( {} ) QUALIFIED_STAR", tables.join(" | "));
            if shared_post {
                projection::fields(out, &prefix, &scalar, typing, &wildcard, generic.as_deref());
            } else {
                emit_full_scoped_select_exprs(out, &prefix, &scalar, typing, &wildcard, false);
            }
            if !shared_post && self.on_frames.contains(frame) {
                super::super::emit_bounded_predicates(out, &scalar, typing);
                for budget in SubqueryBudget::ALL {
                    let depth = budget.prefix();
                    let predicate = budget.predicate();
                    let _ = writeln!(out, "{depth}pn_pred_{suffix}: {scalar}{predicate}");
                }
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
                    &format!("{prefix}ordering_term"),
                    false,
                    if analytical {
                        OrderedEnd::OrderOnly
                    } else {
                        OrderedEnd::OrderOrCompound
                    },
                );
            }
            let grouped_field = analytical.then(|| {
                let calc = format!("{prefix}group_calc");
                super::super::analytical::emit_grouped_field(out, &calc, &prefix);
                format!("{calc}_mark")
            });
            for (ending, heads) in [("core", &mut core), ("ord", &mut ordered)] {
                // Single-source ordered/core SELECTs already have their own strict
                // families. Include this frame only at the inferred-column CTE entry.
                if frame.count() == 1 {
                    continue;
                }
                let head = format!("{prefix}{ending}");
                let fields = [
                    format!("{scalar}res_col"),
                    format!("{prefix}agg_res_col"),
                    format!("{prefix}res_col"),
                ];
                let tails = ["sc", "agg", "grp"].map(|kind| format!("{prefix}f_{kind}_{ending}"));
                let first_scalar = (ending == "ord" && shared_post && grouped_field.is_some())
                    .then(|| {
                        let value = format!("{scalar}select_value");
                        let unnamed = format!(r#"( "*" | {wildcard} | {value} )"#);
                        let after_comma = starts.after_scalar(&prefix, &out[begin..]);
                        (unnamed, value, after_comma)
                    });
                emit_capped_projection(
                    out,
                    &head,
                    &format!("{head}_"),
                    super::super::MAX_SELECT_PROJECTION_COLS,
                    fields.each_ref().map(String::as_str),
                    tails.each_ref().map(String::as_str),
                    grouped_field.as_deref(),
                    first_scalar.as_ref().map(|(unnamed, value, fields)| {
                        (unnamed.as_str(), value.as_str(), fields.as_str())
                    }),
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
                    None,
                );
                cte.push(head);
            }
            if shared_post {
                let suspended = starts.include(&prefix, &out[begin..], frame.count() >= 2, analytical);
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
        u64::from(self.visible_tables())
            | (u64::from(self.self_mask()) << MAX_SCOPED_QUALIFIER_RELATIONS)
            | (self.merged << USING_OFFSET)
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
        "{name}: {name}_bind::{value:#x}\n{name}_bind::_: {target}::_ %if le(_, 0xffffffffffffffff)"
    );
}

fn emit_post(
    out: &mut String,
    scopes: &[Frame],
    operands: &[projection::Operand],
    dialect: SqlDialectKind,
    analytical: bool,
) {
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
        physical_scope: Some(PhysicalScope::JoinedFrame { occupied: scopes.iter().fold(0, |bits, frame| bits | frame.requirements()) }),
        num_col_ref_rhs: leaf("num", 0),
        non_num_col_ref_rhs: leaf("other", 1),
        text_col_ref_rhs: leaf("text", 2),
        bool_col_ref_rhs: leaf("bool", 3),
    };
    let visible: BTreeSet<_> = scopes
        .iter()
        .map(|f| f.visible_tables())
        .filter(|m| *m != 0)
        .collect();
    for budget in SubqueryBudget::ALL {
        let depth = budget.prefix();
        for kind in ["exists", "scalar"] {
            let arms: Vec<_> = visible
                .iter()
                .map(|mask| format!("nested_{depth}{kind}_{mask} %if eq([0:6], {mask})"))
                .collect();
            let _ = writeln!(out, "pne_nested_{depth}{kind}::_: {}", arms.join(" | "));
        }
    }
    let ending = if analytical {
        OrderedEnd::OrderOnly
    } else {
        OrderedEnd::OrderOrCompound
    };
    emit_inherited_exprs(out, "pne_", &typing, false, ending);
    for frame in scopes {
        let id = frame.requirements();
        let suffix = frame.suffix();
        for budget in SubqueryBudget::ALL {
            let depth = budget.prefix();
            let predicate = budget.predicate();
            bind_constant(out, &format!("{depth}pn_pred_{suffix}"), &format!("pne_sc_{predicate}"), id);
        }
    }
}

pub(super) fn emit_inherited_exprs(
    out: &mut String,
    p: &str,
    typing: &ScopedColumnTyping,
    wildcard_seen: bool,
    ending: OrderedEnd,
) {
    let mut template = String::new();
    emit_full_scoped_select_exprs(&mut template, p, &format!("{p}sc_"), typing, r#""*""#, false);
    super::super::emit_bounded_predicates(&mut template, &format!("{p}sc_"), typing);
    emit_from_tails_ord_and_core(
        &mut template, p, None,
        &format!("{p}sc_expr"), &format!("{p}sc_proj_expr"), &format!("{p}having_expr"),
        &format!("{p}agg_having_expr"), &format!("{p}sc_ordering_term"),
        &format!("{p}ordering_term"), wildcard_seen, ending,
    );
    super::super::super::scoped_rules::inherit_parameter(
        out, &template, p,
        |name| name.starts_with("pne_leaf_") || name.starts_with("pne_nested_"),
        |name| name.strip_prefix(p).is_some_and(|suffix| matches!(suffix, "sc_expr" | "sc_d0_expr" | "sc_d1_expr") || suffix.starts_with("f_")),
    );
}

#[cfg(test)]
mod tests {
    use super::super::super::epoch_anti_replay::{compile_read_relation_specs, EpochReadScope};
    use super::*;
    use crate::schema::{ColumnConstraint, ColumnSchema};
    use lark_bpe_proptest::{GrammarUnderTest, GrammarVerifier, TokenizerHarness};

    #[test]
    fn physical_self_table_index_survives_the_first_and_last_catalog_slots() {
        let schemas: Vec<_> = (0..MAX_SCOPED_QUALIFIER_RELATIONS)
            .map(|i| TableSchema::new(format!("rel{i}"), vec![]))
            .collect();
        let refs: Vec<_> = schemas.iter().collect();
        let dialect = SqlDialectKind::Sqlite;
        let (mut relations, _) = compile_read_relation_specs(
            &mut String::new(),
            &mut Vec::new(),
            &refs,
            dialect,
            true,
            &EpochReadScope::default(),
        );
        let last = MAX_SCOPED_QUALIFIER_RELATIONS - 1;
        for i in [0, last] {
            relations[i].has_self_fk = true;
        }
        let sources = Sources::build(&relations, &[], None, dialect);
        for (i, other) in [(0, last), (last, 0)] {
            let self_table = Some(TableIdx::new(i));
            let self_only = Frame {
                tables: 1 << i,
                self_table,
                merged: 0,
            };
            let joined = Frame {
                tables: (1 << i) | (1 << other),
                ..self_only
            };
            let unaliased = Frame {
                self_table: None,
                ..joined
            };
            for frame in [self_only, joined, unaliased] {
                assert!(sources.frames.contains_key(&frame));
            }
            assert_eq!(self_only.count(), 2);
            assert_eq!(joined.count(), 3);
            assert_eq!(unaliased.count(), 2);
            assert_eq!(self_only.requirements(), 1 << (i + MAX_SCOPED_QUALIFIER_RELATIONS));
            assert_eq!(
                joined.requirements(),
                (1 << (i + MAX_SCOPED_QUALIFIER_RELATIONS)) | (1 << other)
            );
            assert_eq!(unaliased.requirements(), (1 << i) | (1 << other));
        }
    }

    #[test]
    fn physical_using_keys_keep_native_guards_distinct_at_capacity() {
        // Public discovery cannot fill the native parameter. Inject discovered
        // pairs at its output boundary and run the actual frame and operand
        // lowerers. Four reserved relation bits leave MAX_USING_KEYS free bits.
        let schemas = ["lhs", "rhs"].map(|name| {
            let columns = (0..MAX_USING_KEYS + 2)
                .map(|i| ColumnSchema::new(format!("k{i}"), "INTEGER", ColumnConstraint::NotNull))
                .collect();
            TableSchema::new(name, columns)
        });
        let refs = schemas.each_ref();
        let dialect = SqlDialectKind::Sqlite;
        let mut terminals = Vec::new();
        let (relations, _) = compile_read_relation_specs(
            &mut String::new(),
            &mut terminals,
            &refs,
            dialect,
            true,
            &EpochReadScope::default(),
        );
        let pair = |indices: &[usize]| {
            let names: Vec<_> = indices.iter().map(|index| format!("k{index}")).collect();
            DiscoveredUsingPair {
                i: 0,
                j: 1,
                group_idx: 0,
                cols: Vec::new(),
                col_keys: names.iter().cloned().collect(),
                using_clause: format!(r#""USING ({})""#, names.join(",")),
            }
        };
        let last = MAX_USING_KEYS - 1;
        let overflow = MAX_USING_KEYS;
        let mut pairs: Vec<_> = (0..MAX_USING_KEYS).map(|i| pair(&[i])).collect();
        pairs.push(pair(&[0])); // Known key when every bit is already taken.
        pairs.push(pair(&[0, last])); // Both known, even at capacity.
        pairs.push(pair(&[overflow])); // No free bit left for this key.
        pairs.push(pair(&[overflow, overflow + 1])); // Both must fit or neither.
        pairs.push(pair(&[0, overflow])); // Must not silently project as only k0.
        let sources = Sources::build(&relations, &pairs, None, dialect);
        let last_key = format!("k{last}");
        let overflow_key = format!("k{overflow}");
        let absent_key = format!("k{}", overflow + 1);
        assert_eq!(sources.keys.len(), MAX_USING_KEYS);
        assert!(!sources.keys.contains_key(overflow_key.as_str()));
        assert!(!sources.keys.contains_key(absent_key.as_str()));
        assert_eq!(sources.keys[last_key.as_str()] << USING_OFFSET, 1 << 63);

        let operands = projection::operands(&sources, &refs, &relations, &mut terminals, dialect);
        let arms: Vec<_> = operands.iter().filter_map(|op| op.post_arm(0)).collect();
        let mut grammar = String::new();
        sources.emit_sources(&mut grammar, &relations, SubqueryBudget::Full);
        let mut tails = Vec::new();
        for frame in sources.frames.keys().filter(|frame| frame.count() == 2) {
            let suffix = frame.suffix();
            let _ = writeln!(grammar, "pn_pred_{suffix}: \"1\"");
            bind_constant(
                &mut grammar,
                &format!("after_{suffix}"),
                "column",
                frame.requirements(),
            );
            tails.push(format!("pn_src_{suffix} \"WHERE\" after_{suffix}"));
        }
        let _ = writeln!(grammar, "start: \"SELECT\" \"*\" \"FROM\" ( {} )\njoin_operator: \"JOIN\"\nK_ON: \"ON\"\nQUALIFIER_DOT: \".\"\ncolumn::_: {}\n%ignore / +/", tails.join(" | "), arms.join(" | "));
        grammar.push_str(&terminals.join("\n"));
        let tokenizer = TokenizerHarness::synthetic_byte_bpe(&[], b"<eos>").unwrap();
        let verifier = GrammarVerifier::new(tokenizer, GrammarUnderTest::Lark(grammar)).unwrap();
        let last = format!("k{last}");
        let overflow = format!("k{overflow}");
        for (join, col, accepted) in [
            ("USING (k0)".to_string(), "k0".to_string(), true),
            ("USING (k1)".to_string(), "k1".to_string(), true),
            ("USING (k1)".to_string(), "k0".to_string(), false),
            (format!("USING ({last})"), last.clone(), true),
            (format!("USING ({last})"), "k0".to_string(), false),
            (format!("USING (k0,{last})"), last.clone(), true),
            // An unrepresentable clause is omitted whole, so it cannot parse.
            (format!("USING ({overflow})"), format!("lhs.{overflow}"), false),
            (format!("USING ({overflow})"), overflow.clone(), false),
            (format!("USING (k0,{overflow})"), "k0".to_string(), false),
            ("ON 1".to_string(), "k0".to_string(), false),
            ("ON 1".to_string(), format!("lhs.{overflow}"), true),
        ] {
            let sql = format!("SELECT * FROM lhs JOIN rhs {join} WHERE {col}");
            assert_eq!(
                verifier.verify_string_greedy(&sql).unwrap().is_accepted(),
                accepted,
                "{sql}"
            );
        }

    }
}
