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
        assert!(relations.len() <= u64::BITS as usize);
        let mut initial = Vec::new();
        if let Some(other) = self.first.other {
            initial.push(format!("( {other} ) {name}_1::0"));
        }
        if self.first.bare {
            let tag = if self.alias == RequiredAlias::None {
                ""
            } else {
                "_needs_alias"
            };
            for (index, rel) in relations.iter().enumerate() {
                initial.push(format!(
                    "{} {name}{tag}_1::{:#x}",
                    rel.tbl_term_name,
                    1_u64 << index
                ));
            }
        }
        let _ = writeln!(out, "{name}: {}", initial.join(" | "));
        for hop in 1..=self.max {
            let next = hop + 1;
            if hop < self.max {
                // llguidance requires a parameter-forwarding rule when an
                // optional tail is entered with a nonidentity argument.
                let optional = if hop < required { "" } else { "?" };
                let _ = writeln!(out, "{name}_more_{hop}::_: {name}_{next}::_{optional} %if le(_, 0xffffffffffffffff)");
            }
            let constraint = if hop <= required { leading_constraint } else { self.constraint };
            self.emit_hop(out, name, relations, hop, false, constraint);
            if self.alias == RequiredAlias::Anywhere
                || (self.alias == RequiredAlias::Second && hop == 1)
            {
                self.emit_hop(out, name, relations, hop, true, constraint);
            }
        }
    }

    fn emit_hop(
        &self,
        out: &mut String,
        name: &str,
        relations: &[CompiledReadRelationSpec],
        hop: usize,
        needs_alias: bool,
        constraint: &str,
    ) {
        let tag = if needs_alias { "_needs_alias" } else { "" };
        let mut modes = Vec::new();
        for (mode, op, tail) in [
            ("on", "JOIN_OP", constraint),
            ("cross", "CROSS_JOIN", ""),
        ] {
            if mode == "cross" && !self.cross {
                continue;
            }
            let body = format!("{name}{tag}_{mode}_{hop}");
            modes.push(format!("{op} {body}::_"));
            let mut arms = Vec::new();
            let other = if needs_alias && self.alias == RequiredAlias::Second {
                Some("anal_aliased_rel")
            } else {
                self.later.other
            };
            if let Some(other) = other {
                let more = if hop < self.max {
                    format!(" {name}_more_{hop}::_")
                } else {
                    String::new()
                };
                arms.push(format!(
                    "( ( {other} ) {tail}{more} ) %if le(_, 0xffffffffffffffff)"
                ));
            }
            if self.later.bare
                && (!needs_alias || (self.alias == RequiredAlias::Anywhere && hop < self.max))
            {
                for (index, rel) in relations.iter().enumerate() {
                    let more = if hop == self.max {
                        String::new()
                    } else if needs_alias {
                        format!(" {name}_needs_alias_{}::set_bit({index})", hop + 1)
                    } else {
                        format!(" {name}_more_{hop}::set_bit({index})")
                    };
                    arms.push(format!(
                        "( {} {tail}{more} ) %if bit_clear({index})",
                        rel.tbl_term_name
                    ));
                }
            }
            let _ = writeln!(out, "{body}::_: {}", arms.join(" | "));
        }
        // Once every bare table has been used, even the next JOIN keyword is
        // impossible. Mask it here so the parser never reaches a dead row.
        let guard = if self.later.other.is_none() {
            let full = u64::MAX >> (u64::BITS as usize - relations.len());
            format!("ne(_, {full:#x})")
        } else {
            "le(_, 0xffffffffffffffff)".to_owned()
        };
        let _ = writeln!(
            out,
            "{name}{tag}_{hop}::_: ( {} ) %if {guard}",
            modes.join(" | ")
        );
    }
}
