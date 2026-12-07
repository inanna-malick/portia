//! A material JOIN tail inherits the names of bare physical sources.
//! An aliased source leaves its physical spelling available for another hop.
use super::CompiledReadRelationSpec;
use std::fmt::Write;

#[derive(Clone, Copy)]
pub(in super::super) struct Sources<'a> {
    pub bare: bool,
    pub aliased: bool,
    /// Derived relations or noncatalog CTE names.
    pub other: Option<&'a str>,
}

#[derive(Clone, Copy, PartialEq)]
pub(in super::super) enum RequiredAlias {
    None,
    /// The qualified projection branch requires at least one table alias.
    Anywhere,
    /// A bare first relation in a correlated inner source needs an aliased next relation.
    Second,
}

pub(in super::super) struct Chain<'a> {
    pub first: Sources<'a>,
    pub later: Sources<'a>,
    pub alias: RequiredAlias,
    pub constraint: &'a str,
    pub cross: bool,
    pub max: usize,
}

/// A source followed by a catalog-spelled correlation name contributes that
/// alias to the visible mask. Open aliases use the ordinary 'other' branch.
#[derive(Clone, Copy, Default)]
pub(in super::super) struct ScopedDeclarations<'a> {
    pub first: Option<&'a str>,
    pub later: Option<&'a str>,
    pub inherit_outer: bool,
    pub exhausted: Option<usize>,
    /// A wide inner frame keeps its own occurrence counters above the visible
    /// names, so an inherited outer name never blocks a local redeclaration.
    pub inner_occurrences: bool,
}

/// Highest bit the inner occurrence counters may reach: the frame Boolean
/// counts occupy 52..58 and shared USING grades occupy 60..64.
pub(in super::super) const INNER_OCCURRENCE_LIMIT: usize = 52;
const UNTYPED_WITNESS_BIT: u32 = 63;
const UNTYPED_WITNESS_MASK: u64 = 1u64 << UNTYPED_WITNESS_BIT;

impl ScopedDeclarations<'_> {
    fn tracks_occurrences(self, n: usize) -> bool {
        // Inherited USING sources reserve the high four bits for clause grades.
        3 * n <= if self.inherit_outer { 60 } else { 64 }
    }

    /// Bits `n..2*n` count locally declared names. They stay below the Boolean
    /// count and clause-grade fields, so an inner frame can redeclare an
    /// inherited name without clearing the enclosing bit first.
    fn separates_occurrences(self, n: usize) -> bool {
        self.inner_occurrences && n != 0 && 2 * n <= INNER_OCCURRENCE_LIMIT
    }
}

/// The first unread relation can appear after an initial run of read
/// relations. Positions count from the base source, at zero.
#[derive(Clone, Copy)]
pub(in super::super) struct Prefix<'a> {
    pub first_unread: Option<usize>,
    pub required: usize,
    pub leading: usize,
    pub constraint: &'a str,
}

impl Prefix<'_> {
    /// Catalogs wider than the native occurrence mask keep their existing
    /// binder-checked table-name language, including the unread partition.
    fn wide_table(self, position: usize) -> &'static str {
        match self.first_unread {
            Some(first) if first == position => "UNREAD_JOIN_TBL_IDENT",
            Some(first) if position < first => "READ_JOIN_TBL_IDENT",
            Some(_) | None => "table_name",
        }
    }

    fn permits(self, position: usize, relation: &CompiledReadRelationSpec) -> bool {
        match self.first_unread {
            Some(first) if position <= first => relation.allowed_single == (position == first),
            Some(_) | None => true,
        }
    }
}

impl Chain<'_> {
    pub(in super::super) fn emit(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
    ) {
        self.emit_with_prefix(out, name, relations, 1, self.constraint)
    }

    /// The legacy subquery source allows a leading run of shared-key USING
    /// clauses followed by ordinary ON clauses. Both share one occupancy mask.
    pub(in super::super) fn emit_with_prefix(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        required: usize,
        leading_constraint: &str,
    ) {
        self.emit_pattern(
            out,
            name,
            relations,
            Prefix {
                first_unread: None,
                required,
                leading: required,
                constraint: leading_constraint,
            },
        );
    }

    pub(in super::super) fn emit_pattern(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        prefix: Prefix<'_>,
    ) {
        self.emit_scoped(
            out,
            name,
            relations,
            prefix,
            None,
            ScopedDeclarations::default(),
        );
    }

    pub(in super::super) fn emit_untyped_witnessed(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
    ) {
        self.emit_scoped_with_witness(
            out,
            name,
            relations,
            Prefix {
                first_unread: None,
                required: 1,
                leading: 1,
                constraint: self.constraint,
            },
            None,
            ScopedDeclarations::default(),
            true,
        );
    }

    /// Native arguments are inherited only. Consume the final clauses inside
    /// the source continuation, while the names accumulated by FROM still live.
    pub(in super::super) fn emit_scoped(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        prefix: Prefix<'_>,
        ending: Option<&str>,
        declarations: ScopedDeclarations<'_>,
    ) {
        self.emit_scoped_with_witness(out, name, relations, prefix, ending, declarations, false);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_scoped_with_witness(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        prefix: Prefix<'_>,
        ending: Option<&str>,
        declarations: ScopedDeclarations<'_>,
        require_untyped: bool,
    ) {
        let tracked = self.later.aliased
            && if require_untyped {
                3 * relations.len() <= UNTYPED_WITNESS_BIT as usize
            } else {
                declarations.tracks_occurrences(relations.len())
            };
        let separate = declarations.separates_occurrences(relations.len());
        let first_word = |i: usize, bare: bool, untyped: bool| {
            let visible = if bare && i < u64::BITS as usize {
                1u64 << i
            } else {
                0
            };
            let once = if (tracked || (separate && bare)) && relations.len() + i < u64::BITS as usize {
                1u64 << (relations.len() + i)
            } else {
                0
            };
            let witness = if require_untyped && untyped {
                UNTYPED_WITNESS_MASK
            } else {
                0
            };
            let bits = visible | once | witness;
            if declarations.inherit_outer {
                if bits == 0 { "_".into() } else { format!("bit_or({bits:#x})") }
            } else { format!("{bits:#x}") }
        };
        let bounded = if require_untyped {
            relations.len() < UNTYPED_WITNESS_BIT as usize
        } else {
            relations.len() <= u64::BITS as usize
        };
        let mut initial = Vec::new();
        let bare_tag = if self.alias == RequiredAlias::None {
            ""
        } else {
            "_needs_alias"
        };
        let arg = if declarations.inherit_outer { "_" } else { "0" };
        let tail = |requires_alias: bool| {
            let tag = if requires_alias { bare_tag } else { "" };
            let mut next = Vec::new();
            if self.max != 0 {
                next.push(format!("{name}{tag}_1"));
            }
            if prefix.required == 0 && tag.is_empty() {
                next.extend(ending.map(str::to_owned));
            }
            next
        };
        for next in tail(false) {
            if self.first.aliased {
                let alias = if declarations.first.is_some() { "aw_alias" } else { "anal_alias" };
                for (i, rel) in relations.iter().enumerate().filter(|(_, rel)| prefix.permits(0, rel)) {
                    let word = if i < 64 || (require_untyped && rel.untyped_any) {
                        first_word(i, false, rel.untyped_any)
                    } else {
                        arg.to_owned()
                    };
                    initial.push(format!("{} {alias} {next}::{word}", rel.tbl_term_name));
                }
            }
            if let Some(other) = self.first.other {
                initial.push(format!("( {other} ) {next}::{arg}"));
            }
            if let Some(source) = declarations.first {
                let aliases: Vec<_> = (0..relations.len())
                    .map(|i| {
                        let mask = if declarations.inherit_outer {
                            format!("set_bit({i})")
                        } else {
                            format!("{:#x}", 1u64 << i)
                        };
                        format!("wide_alias_decl_{i} {next}::{mask}")
                    })
                    .collect();
                initial.push(format!("( {source} ) ( {} )", aliases.join(" | ")));
            }
        }
        if self.first.bare {
            for next in tail(true) {
                if bounded {
                    for (index, rel) in relations
                        .iter()
                        .enumerate()
                        .filter(|(_, rel)| prefix.permits(0, rel))
                    {
                        let mask = first_word(index, true, rel.untyped_any);
                        initial.push(format!("{} {next}::{mask}", rel.tbl_term_name));
                    }
                } else if require_untyped {
                    for (_, rel) in relations
                        .iter()
                        .enumerate()
                        .filter(|(_, rel)| prefix.permits(0, rel))
                    {
                        let mask = if rel.untyped_any {
                            format!("{UNTYPED_WITNESS_MASK:#x}")
                        } else {
                            "0".to_owned()
                        };
                        initial.push(format!("{} {next}::{mask}", rel.tbl_term_name));
                    }
                } else {
                    initial.push(format!("{} {next}::0", prefix.wide_table(0)));
                }
            }
        }
        let signature = if declarations.inherit_outer {
            "::_"
        } else {
            ""
        };
        let _ = writeln!(out, "{name}{signature}: {}", initial.join(" | "));
        for hop in 1..=self.max {
            let next = hop + 1;
            if hop < self.max {
                // llguidance requires a parameter-forwarding rule when an
                // optional tail is entered with a nonidentity argument.
                let next_rule = format!("{name}_{next}::_");
                let more = if hop < prefix.required {
                    next_rule.clone()
                } else if let Some(ending) = ending {
                    format!("( {next_rule} | {ending}::_ )")
                } else {
                    format!("{next_rule}?")
                };
                let _ = writeln!(
                    out,
                    "{name}_more_{hop}::_: {more} %if le(_, 0xffffffffffffffff)"
                );
                if require_untyped && hop >= prefix.required {
                    let _ = writeln!(
                        out,
                        "{name}_cont_{hop}::_: {name}_more_{hop}::_ %if bit_set({UNTYPED_WITNESS_BIT}) | {next_rule} %if bit_clear({UNTYPED_WITNESS_BIT})"
                    );
                }
            }
            self.emit_hop(
                out,
                name,
                relations,
                hop,
                false,
                prefix,
                ending,
                declarations,
                require_untyped,
            );
            if self.alias == RequiredAlias::Anywhere
                || (self.alias == RequiredAlias::Second && hop == 1)
            {
                self.emit_hop(
                    out,
                    name,
                    relations,
                    hop,
                    true,
                    prefix,
                    ending,
                    declarations,
                    require_untyped,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_hop(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        hop: usize,
        needs_alias: bool,
        prefix: Prefix<'_>,
        ending: Option<&str>,
        declarations: ScopedDeclarations<'_>,
        require_untyped: bool,
    ) {
        let tracked = self.later.aliased
            && if require_untyped {
                3 * relations.len() <= UNTYPED_WITNESS_BIT as usize
            } else {
                declarations.tracks_occurrences(relations.len())
            };
        let separate = declarations.separates_occurrences(relations.len());
        let step_more = if require_untyped && hop >= prefix.required {
            format!("{name}_cont_{hop}")
        } else {
            format!("{name}_more_{hop}")
        };
        let constraint = if hop <= prefix.leading {
            prefix.constraint
        } else {
            self.constraint
        };
        let tag = if needs_alias { "_needs_alias" } else { "" };
        let mut modes = Vec::new();
        for (mode, op, tail) in [("on", "JOIN_OP", constraint), ("cross", "CROSS_JOIN", "")] {
            if mode == "cross" && !self.cross {
                continue;
            }
            let body = format!("{name}{tag}_{mode}_{hop}");
            modes.push(format!("{op} {body}::_"));
            let mut arms = Vec::new();
            let later_other = if needs_alias && self.alias == RequiredAlias::Second {
                None
            } else { self.later.other };
            if self.later.aliased {
                let next = if hop < self.max { Some(step_more.clone()) } else { ending.map(str::to_owned) };
                let scoped = if ending.is_some() && tracked {
                    next.as_ref().map(|n| after_source(out, &format!("{body}_alias"), tail, n))
                } else { None };
                let alias = if declarations.later.is_some() { "aw_alias" } else { "anal_alias" };
                for (i, rel) in relations.iter().enumerate().filter(|(_, rel)| prefix.permits(hop, rel)) {
                    let source = format!("{} {alias}", rel.tbl_term_name);
                    let witness = if require_untyped && rel.untyped_any {
                        UNTYPED_WITNESS_MASK
                    } else {
                        0
                    };
                    if tracked && next.is_none() {
                        let twice = 2 * relations.len() + i;
                        let guard = if require_untyped && !rel.untyped_any {
                            format!("and(bit_set({UNTYPED_WITNESS_BIT}), bit_clear({twice}))")
                        } else {
                            format!("bit_clear({twice})")
                        };
                        arms.push(format!("( {source} {tail} ) %if {guard}"));
                    } else if tracked {
                        for (guard, update) in occurrence_updates_with_extra(relations.len(), i, false, witness) {
                            let after = if let Some(rule) = &scoped { format!("{rule}::{update}") } else {
                                let more = next.as_ref().map(|n| format!(" {n}::{update}")).unwrap_or_default();
                                format!("{tail}{more}")
                            };
                            arms.push(format!("( {source} {after} ) %if {guard}"));
                        }
                    } else {
                        let condition = constraint_arg(tail, "_", ending);
                        if let Some(ref n) = next {
                            let arg = if witness != 0 {
                                format!("set_bit({UNTYPED_WITNESS_BIT})")
                            } else {
                                "_".to_owned()
                            };
                            arms.push(format!("( {source} {condition} {n}::{arg} ) %if le(_, 0xffffffffffffffff)"));
                        } else {
                            let guard = if require_untyped && !rel.untyped_any {
                                format!("bit_set({UNTYPED_WITNESS_BIT})")
                            } else {
                                "le(_, 0xffffffffffffffff)".to_owned()
                            };
                            arms.push(format!("( {source} {condition} ) %if {guard}"));
                        }
                    }
                }
            }
            if let Some(other) = later_other {
                let more = if hop < self.max {
                    format!(" {step_more}::_")
                } else {
                    ending.map(|rule| format!(" {rule}::_")).unwrap_or_default()
                };
                let tail = constraint_arg(tail, "_", ending);
                arms.push(format!(
                    "( ( {other} ) {tail}{more} ) %if le(_, 0xffffffffffffffff)"
                ));
            }
            if let Some(source) = declarations.later {
                let next = if hop < self.max {
                    step_more.clone()
                } else {
                    ending.expect("scoped alias continuation").to_owned()
                };
                let alias_body = format!("{body}_decl");
                arms.push(format!(
                    "( ( {source} ) {alias_body}::_ ) %if le(_, 0xffffffffffffffff)"
                ));
                let after = after_source(out, &alias_body, tail, &next);
                let choices: Vec<_> = (0..relations.len())
                    .map(|i| format!("wide_alias_decl_{i} {after}::set_bit({i})"))
                    .collect();
                let _ = writeln!(out, "{alias_body}::_: {}", choices.join(" | "));
            }
            if self.later.bare
                && (!needs_alias || (self.alias == RequiredAlias::Anywhere && hop < self.max))
            {
                let successor = if hop == self.max {
                    ending.map(|rule| format!(" {rule}"))
                } else if needs_alias {
                    Some(format!(" {name}_needs_alias_{}", hop + 1))
                } else {
                    Some(format!(" {step_more}"))
                };
                let bare_bounded = if require_untyped {
                    relations.len() < UNTYPED_WITNESS_BIT as usize
                } else {
                    relations.len() <= u64::BITS as usize
                };
                if bare_bounded {
                    let scoped = ending
                        .and(successor.as_deref())
                        .map(|next| after_source(out, &body, tail, next.trim()));
                    for (index, rel) in relations
                        .iter()
                        .enumerate()
                        .filter(|(i, rel)| Some(*i) != declarations.exhausted && prefix.permits(hop, rel))
                    {
                        let tbl = &rel.tbl_term_name;
                        let witness = if require_untyped && rel.untyped_any {
                            UNTYPED_WITNESS_MASK
                        } else {
                            0
                        };
                        if tracked && successor.is_none() {
                            let twice = 2 * relations.len() + index;
                            let base_guard = format!("and(bit_clear({index}), bit_clear({twice}))");
                            let guard = if require_untyped && !rel.untyped_any {
                                format!("and(bit_set({UNTYPED_WITNESS_BIT}), {base_guard})")
                            } else {
                                base_guard
                            };
                            arms.push(format!("( {tbl} {tail} ) %if {guard}"));
                        } else if tracked {
                            for (guard, update) in occurrence_updates_with_extra(relations.len(), index, true, witness) {
                                let after = if let Some(rule) = &scoped { format!("{rule}::{update}") } else {
                                    let more = successor.as_ref().map(|n| format!("{n}::{update}")).unwrap_or_default();
                                    format!("{tail}{more}")
                                };
                                arms.push(format!("( {tbl} {after} ) %if {guard}"));
                            }
                        } else {
                            // A separated frame counts its own declarations in
                            // bits `n..2*n` while the visible bit stays
                            // idempotent, so inherited names never collide.
                            let (base_guard, update) = if separate {
                                let once = relations.len() + index;
                                (
                                    format!("bit_clear({once})"),
                                    format!("bit_or({:#x})", (1u64 << index) | (1u64 << once) | witness),
                                )
                            } else if witness != 0 {
                                (
                                    format!("bit_clear({index})"),
                                    format!("bit_or({:#x})", (1u64 << index) | witness),
                                )
                            } else {
                                (format!("bit_clear({index})"), format!("set_bit({index})"))
                            };
                            let guard = if successor.is_none() && require_untyped && !rel.untyped_any {
                                format!("and(bit_set({UNTYPED_WITNESS_BIT}), {base_guard})")
                            } else {
                                base_guard
                            };
                            if let Some(after) = &scoped {
                                arms.push(format!("( {tbl} {after}::{update} ) %if {guard}"));
                            } else {
                                let more = successor
                                    .as_ref()
                                    .map(|next| format!("{next}::{update}"))
                                    .unwrap_or_default();
                                arms.push(format!("( {tbl} {tail}{more} ) %if {guard}"));
                            }
                        }
                    }
                } else if require_untyped {
                    for (_, rel) in relations
                        .iter()
                        .enumerate()
                        .filter(|(i, rel)| Some(*i) != declarations.exhausted && prefix.permits(hop, rel))
                    {
                        let tbl = &rel.tbl_term_name;
                        if let Some(ref next) = successor {
                            let arg = if rel.untyped_any {
                                format!("set_bit({UNTYPED_WITNESS_BIT})")
                            } else {
                                "_".to_owned()
                            };
                            arms.push(format!(
                                "( {tbl} {tail}{next}::{arg} ) %if le(_, 0xffffffffffffffff)"
                            ));
                        } else {
                            let guard = if !rel.untyped_any {
                                format!("bit_set({UNTYPED_WITNESS_BIT})")
                            } else {
                                "le(_, 0xffffffffffffffff)".to_owned()
                            };
                            arms.push(format!("( {tbl} {tail} ) %if {guard}"));
                        }
                    }
                } else {
                    let more = successor
                        .map(|next| format!("{next}::_"))
                        .unwrap_or_default();
                    arms.push(format!(
                        "( {} {tail}{more} ) %if le(_, 0xffffffffffffffff)",
                        prefix.wide_table(hop)
                    ));
                }
            }
            let _ = writeln!(out, "{body}::_: {}", arms.join(" | "));
        }
        // Once every bare table has been used, even the next JOIN keyword is
        // impossible. Mask it here so the parser never reaches a dead row.
        let guard = if self.later.other.is_some()
            || (self.later.aliased && !tracked)
            || declarations.later.is_some()
            || relations.len() > u64::BITS as usize
        {
            "le(_, 0xffffffffffffffff)".to_owned()
        } else if separate {
            // Another JOIN stays possible while a local occurrence is open.
            let full = u64::MAX >> (u64::BITS as usize - relations.len());
            format!("ne([{}:{}], {full:#x})", relations.len(), 2 * relations.len())
        } else if tracked || declarations.exhausted.is_some() || prefix.first_unread.is_some_and(|first| hop <= first) {
            let alternatives: Vec<_> = relations
                .iter()
                .enumerate()
                .filter(|(i, rel)| Some(*i) != declarations.exhausted && prefix.permits(hop, rel))
                .map(|(i, _)| if tracked { format!("bit_clear({})", 2 * relations.len() + i) } else { format!("bit_clear({i})") })
                .collect();
            alternatives
                .into_iter()
                .reduce(|left, right| format!("or({left}, {right})"))
                .unwrap_or_else(|| "ne(_, _)".into())
        } else {
            let full = u64::MAX >> (u64::BITS as usize - relations.len());
            format!("ne(_, {full:#x})")
        };
        let _ = writeln!(
            out,
            "{name}{tag}_{hop}::_: ( {} ) %if {guard}",
            modes.join(" | ")
        );
    }
}

/// Visible qualifiers occupy the low bits. The next two fields record the
/// first and second physical occurrence independently of the exposed name.
pub(super) fn occurrence_updates(n: usize, i: usize, bare: bool) -> [(String, String); 2] {
    occurrence_updates_with_extra(n, i, bare, 0)
}

fn occurrence_updates_with_extra(
    n: usize,
    i: usize,
    bare: bool,
    extra_mask: u64,
) -> [(String, String); 2] {
    let once = n + i;
    let twice = 2 * n + i;
    [once, twice].map(|bit| {
        let mut guard = if bit == once { format!("bit_clear({once})") } else {
            format!("and(bit_set({once}), bit_clear({twice}))")
        };
        let mut mask = (1u64 << bit) | extra_mask;
        if bare {
            guard = format!("and(bit_clear({i}), {guard})");
            mask |= 1u64 << i;
        }
        (guard, format!("bit_or({mask:#x})"))
    })
}

/// Update the word once when the source is consumed. ON and the remaining
/// clauses see that same word. The private guarded rule also keeps a computed
/// argument off llguidance's unconditional recursive placeholder.
fn after_source(out: &mut String, owner: &str, condition: &str, next: &str) -> String {
    let after = format!("{owner}_after");
    let condition = constraint_arg(condition, "_", Some(next));
    let _ = writeln!(
        out,
        "{after}::_: ( {condition} {next}::_ ) %if le(_, 0xffffffffffffffff)"
    );
    after
}

fn constraint_arg(rule: &str, argument: &str, ending: Option<&str>) -> String {
    if ending.is_some() && rule.starts_with("wide_") {
        format!("{rule}::{argument}")
    } else {
        rule.to_owned()
    }
}

/// Source shapes of the catalog-only scopes. Repeat-read exhaustion allows
/// up to two already-read hops before the required unread relation and two
/// hops afterward. A composite USING group admits one coalescing hop.
pub(in super::super) enum CatalogHops<'a> {
    Ordinary(&'a str),
    Shared {
        using: &'a str,
        composite: bool,
    },
    Mixed {
        using: &'a str,
        ordinary: &'a str,
        composite: bool,
    },
}

/// A leading self-join binds both aliases and exhausts this physical relation.
pub(in super::super) struct ClosedSelfPair {
    pub(in super::super) source: String,
    pub(in super::super) relation_index: usize,
}

impl CatalogHops<'_> {
    pub(in super::super) fn emit(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        aliases: bool,
        closed: Option<&ClosedSelfPair>,
    ) -> Vec<String> {
        self.emit_with_ending(out, name, relations, aliases, closed, None)
    }

    pub(in super::super) fn emit_with_ending(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        aliases: bool,
        closed: Option<&ClosedSelfPair>,
        ending: Option<&str>,
    ) -> Vec<String> {
        self.emit_scoped(out, name, relations, aliases, closed, ending, ScopedDeclarations::default())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn emit_scoped(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        aliases: bool,
        closed: Option<&ClosedSelfPair>,
        ending: Option<&str>,
        declarations: ScopedDeclarations<'_>,
    ) -> Vec<String> {
        let require_unread = relations.iter().any(|r| r.allowed_single)
            && relations.iter().any(|r| !r.allowed_single);
        let read = relations.iter().filter(|r| !r.allowed_single).count();
        let later = Sources {
            bare: true,
            aliased: aliases,
            other: None,
        };
        let first = match closed {
            Some(pair) => Sources {
                bare: false,
                aliased: false,
                other: Some(&pair.source),
            },
            None => later,
        };
        let closed_unread = closed.map(|pair| relations[pair.relation_index].allowed_single);
        let mut names = Vec::new();
        let last = if require_unread { 3 } else { 0 };
        for pos in 0..=last {
            if require_unread
                && (closed_unread.is_some_and(|unread| unread != (pos == 0)) || read < pos)
            {
                continue;
            }
            let mut emit = |required: usize, max: usize, leading: usize, lead: &str, tail: &str| {
                let max = max.min(super::MAX_JOIN_HOPS - usize::from(closed.is_some()));
                let max = if !later.aliased && later.other.is_none() {
                    max.min(relations.len() - usize::from(first.bare || closed.is_some()))
                } else {
                    max
                };
                if required > max || pos > required {
                    return;
                }
                let rule = format!("{name}_{}", names.len());
                let chain = Chain {
                    first,
                    later,
                    alias: RequiredAlias::None,
                    constraint: tail,
                    cross: false,
                    max,
                };
                let prefix = Prefix {
                    first_unread: require_unread.then_some(pos),
                    required,
                    leading,
                    constraint: lead,
                };
                chain.emit_scoped(
                    out,
                    &rule,
                    relations,
                    prefix,
                    ending,
                    ScopedDeclarations {
                        exhausted: closed.map(|pair| pair.relation_index),
                        ..declarations
                    },
                );
                names.push(rule);
            };
            let max = match pos {
                0 => super::MAX_JOIN_HOPS,
                n => n + 2,
            };
            match *self {
                Self::Ordinary(on) => emit(pos.max(1), max, 0, on, on),
                Self::Shared { using, composite } => {
                    if composite {
                        emit(1, 1, 0, using, using);
                    } else {
                        emit(pos.max(1), max, 0, using, using);
                    }
                }
                Self::Mixed {
                    using,
                    ordinary,
                    composite,
                } => {
                    let max_leading = if composite { 1 } else { max - 1 };
                    for leading in 1..=max_leading {
                        emit(leading + 1, max, leading, using, ordinary);
                    }
                }
            }
        }
        names
    }
}
