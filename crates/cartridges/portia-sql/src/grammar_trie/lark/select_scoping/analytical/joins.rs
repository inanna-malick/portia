//! A material JOIN tail inherits the names of bare physical sources.
//! An aliased source leaves its physical spelling available for another hop.
use super::CompiledReadRelationSpec;
use std::fmt::Write;

#[derive(Clone, Copy)]
pub(in super::super) struct Sources<'a> {
    pub bare: bool,
    /// Derived relations, aliased physical tables or noncatalog CTE names.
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
            _ => "table_name",
        }
    }

    fn permits(self, position: usize, relation: &CompiledReadRelationSpec) -> bool {
        match self.first_unread {
            Some(first) if position <= first => relation.allowed_single == (position == first),
            _ => true,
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
        let bounded = relations.len() <= u64::BITS as usize;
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
                        let mask = if declarations.inherit_outer {
                            format!("set_bit({index})")
                        } else {
                            format!("{:#x}", 1u64 << index)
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
                    next_rule
                } else if let Some(ending) = ending {
                    format!("( {next_rule} | {ending}::_ )")
                } else {
                    format!("{next_rule}?")
                };
                let _ = writeln!(
                    out,
                    "{name}_more_{hop}::_: {more} %if le(_, 0xffffffffffffffff)"
                );
            }
            self.emit_hop(
                out,
                name,
                relations,
                hop,
                false,
                prefix,
                ending,
                declarations.later,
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
                    declarations.later,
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
        declared_alias: Option<&str>,
    ) {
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
            let other = if needs_alias && self.alias == RequiredAlias::Second && ending.is_none() {
                Some("anal_aliased_rel")
            } else {
                self.later.other
            };
            if let Some(other) = other {
                let more = if hop < self.max {
                    format!(" {name}_more_{hop}::_")
                } else {
                    ending.map(|rule| format!(" {rule}::_")).unwrap_or_default()
                };
                let tail = constraint_arg(tail, "_", ending);
                arms.push(format!(
                    "( ( {other} ) {tail}{more} ) %if le(_, 0xffffffffffffffff)"
                ));
            }
            if let Some(source) = declared_alias {
                let next = if hop < self.max {
                    format!("{name}_more_{hop}")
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
                    Some(format!(" {name}_more_{hop}"))
                };
                if relations.len() <= u64::BITS as usize {
                    let scoped = ending
                        .and_then(|_| successor.as_deref())
                        .map(|next| after_source(out, &body, tail, next.trim()));
                    for (index, rel) in relations
                        .iter()
                        .enumerate()
                        .filter(|(_, rel)| prefix.permits(hop, rel))
                    {
                        let tbl = &rel.tbl_term_name;
                        if let Some(after) = &scoped {
                            arms.push(format!(
                                "( {tbl} {after}::set_bit({index}) ) %if bit_clear({index})"
                            ));
                        } else {
                            let more = successor
                                .as_ref()
                                .map(|next| format!("{next}::set_bit({index})"))
                                .unwrap_or_default();
                            arms.push(format!("( {tbl} {tail}{more} ) %if bit_clear({index})"));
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
            || declared_alias.is_some()
            || relations.len() > u64::BITS as usize
        {
            "le(_, 0xffffffffffffffff)".to_owned()
        } else if prefix.first_unread.is_some_and(|first| hop <= first) {
            let alternatives: Vec<_> = relations
                .iter()
                .enumerate()
                .filter(|(_, rel)| prefix.permits(hop, rel))
                .map(|(i, _)| format!("bit_clear({i})"))
                .collect();
            alternatives
                .into_iter()
                .reduce(|left, right| format!("or({left}, {right})"))
                .expect("nonempty read partition")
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

impl CatalogHops<'_> {
    pub(in super::super) fn emit(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        aliases: bool,
        closed: Option<(&str, bool)>,
    ) -> Vec<String> {
        self.emit_with_ending(out, name, relations, aliases, closed, None)
    }

    pub(in super::super) fn emit_with_ending(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        aliases: bool,
        closed: Option<(&str, bool)>,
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
        closed: Option<(&str, bool)>,
        ending: Option<&str>,
        declarations: ScopedDeclarations<'_>,
    ) -> Vec<String> {
        let require_unread = relations.iter().any(|r| r.allowed_single)
            && relations.iter().any(|r| !r.allowed_single);
        let read = relations.iter().filter(|r| !r.allowed_single).count();
        let later = Sources {
            bare: true,
            other: aliases.then_some("anal_aliased_rel"),
        };
        let first = match closed {
            Some((source, _)) => Sources {
                bare: false,
                other: Some(source),
            },
            None => later,
        };
        let mut names = Vec::new();
        let last = if require_unread { 3 } else { 0 };
        for pos in 0..=last {
            if require_unread
                && (closed.is_some_and(|(_, unread)| unread != (pos == 0))
                    || read + usize::from(closed.is_some()) < pos)
            {
                continue;
            }
            let mut emit = |required: usize, max: usize, leading: usize, lead: &str, tail: &str| {
                let max = if later.other.is_none() {
                    max.min(relations.len() - usize::from(first.bare))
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
                chain.emit_scoped(out, &rule, relations, prefix, ending, declarations);
                names.push(rule);
            };
            let max = match pos {
                0 if closed.is_some() => 2,
                0 => 3,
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
                    emit(2, 3, 1, using, ordinary);
                    if !composite {
                        emit(3, 3, 2, using, ordinary);
                    }
                }
            }
        }
        names
    }
}
