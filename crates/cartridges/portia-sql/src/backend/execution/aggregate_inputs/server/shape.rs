//! Eligible native scalar aggregates and their exact original operand span.
use super::ServerAggregate;
use crate::SqlDialectKind;
use sqlparser::ast::{BinaryOperator, ObjectName, TableFactor, UnaryOperator, Visit, Visitor};
use sqlparser::ast::{
    Expr, FunctionArg, FunctionArgExpr, FunctionArguments, SelectItem, SetExpr, Statement,
};
use sqlparser::dialect::{Dialect, MySqlDialect, PostgreSqlDialect};
use sqlparser::keywords::Keyword;
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Location, Token, Tokenizer, Whitespace};
use std::{cell::Cell, collections::BTreeSet, ops::ControlFlow};

impl ServerAggregate {
    pub(super) fn plan(sql: &str, kind: SqlDialectKind) -> Option<Self> {
        let dialect: &dyn Dialect = match kind {
            SqlDialectKind::Postgres => &PostgreSqlDialect {},
            SqlDialectKind::MySql => &MySqlDialect {},
            SqlDialectKind::Sqlite => return None,
        };
        let parsed = Parser::parse_sql(dialect, sql).ok()?;
        let [Statement::Query(q)] = parsed.as_slice() else {
            return None;
        };
        let SetExpr::Select(select) = q.body.as_ref() else {
            return None;
        };
        let [item] = select.projection.as_slice() else {
            return None;
        };
        let (SelectItem::UnnamedExpr(Expr::Function(f))
        | SelectItem::ExprWithAlias {
            expr: Expr::Function(f),
            ..
        }) = item
        else {
            return None;
        };
        let [name] = f.name.0.as_slice() else {
            return None;
        };
        let name = name.value.to_ascii_lowercase();
        let mut sources = InputSources::new(kind, &name);
        if q.visit(&mut sources).is_break() {
            return None;
        }
        let FunctionArguments::List(arguments) = &f.args else {
            return None;
        };
        if !matches!(name.as_str(), "avg" | "sum" | "count" | "min" | "max")
            || !matches!(
                arguments.args.as_slice(),
                [FunctionArg::Unnamed(FunctionArgExpr::Expr(_))]
            )
            || !arguments.clauses.is_empty()
            || !matches!(f.parameters, FunctionArguments::None)
            || f.filter.is_some()
            || f.over.is_some()
            || f.null_treatment.is_some()
            || !f.within_group.is_empty()
        {
            return None;
        }
        // Every clause outside these three changes the population or order the outer
        // SELECT can see. Full AST equality rejects them without an incomplete denylist.
        let mut shell = Parser::parse_sql(dialect, "SELECT 1").ok()?.pop()?;
        let Statement::Query(plain) = &mut shell else {
            return None;
        };
        let SetExpr::Select(body) = plain.body.as_mut() else {
            return None;
        };
        body.projection.clone_from(&select.projection);
        body.from.clone_from(&select.from);
        body.selection.clone_from(&select.selection);
        if plain != q {
            return None;
        }

        let mut tokens = Tokenizer::new(dialect, sql).tokenize_with_location().ok()?;
        if tokens.iter().any(|t| {
            matches!(
                t.token,
                Token::Whitespace(
                    Whitespace::SingleLineComment { .. } | Whitespace::MultiLineComment(_)
                )
            )
        }) {
            // Dialect comments can contain executable SQL or optimizer hints.
            return None;
        }
        tokens.retain(|t| !matches!(t.token, Token::Whitespace(_)));
        if tokens.last().is_some_and(|t| t.token == Token::SemiColon) {
            tokens.pop();
        }
        let [select_token, function, opening, ..] = tokens.as_slice() else {
            return None;
        };
        let keyword = |t: &Token, k: Keyword| matches!(t, Token::Word(w) if w.keyword == k && w.quote_style.is_none());
        if !keyword(&select_token.token, Keyword::SELECT)
            || !matches!(&function.token,Token::Word(w) if w.quote_style.is_none() && w.value.eq_ignore_ascii_case(&name))
            || opening.token != Token::LParen
            || tokens[1..]
                .iter()
                .any(|t| keyword(&t.token, Keyword::SELECT))
        {
            return None;
        }
        let offset = |location: Location| -> Option<usize> {
            let mut line_start = 0;
            for _ in 1..location.line {
                line_start += sql.get(line_start..)?.find('\n')? + 1;
            }
            let (column, _) = sql
                .get(line_start..)?
                .char_indices()
                .nth(usize::try_from(location.column.checked_sub(1)?).ok()?)?;
            Some(line_start + column)
        };
        let open = offset(opening.location)?;
        if kind == SqlDialectKind::MySql {
            // Without IGNORE_SPACE, whitespace before '(' can select a stored function.
            // Quoted or schema-qualified nested functions were already excluded by the AST.
            for pair in tokens.windows(2) {
                if let Token::Word(word) = &pair[0].token {
                    if sources.functions.contains(&word.value.to_ascii_lowercase())
                        && pair[1].token == Token::LParen
                        && offset(pair[1].location)? != offset(pair[0].location)? + word.value.len()
                    {
                        return None;
                    }
                }
            }
        }
        let mut depth = 1usize;
        let mut closing = None;
        for (i, t) in tokens.iter().enumerate().skip(3) {
            match t.token {
                Token::LParen => depth += 1,
                Token::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        closing = Some(i);
                        break;
                    }
                }
                _ => (),
            }
        }
        let closing = closing?;
        let has_modifier = arguments.duplicate_treatment.is_some();
        let start = if has_modifier {
            offset(tokens.get(4)?.location)?
        } else {
            open + 1
        };
        let operand = sql.get(start..offset(tokens[closing].location)?)?;
        let from = tokens[closing + 1..]
            .iter()
            .find(|t| keyword(&t.token, Keyword::FROM));
        let tail = match from {
            Some(t) => sql
                .get(offset(t.location)?..)?
                .trim_end()
                .trim_end_matches(';'),
            None if select.from.is_empty() && select.selection.is_none() => "",
            None => return None,
        };
        // A user relation can legitimately have any of these names. The derived name must
        // not capture the original query's references on either engine.
        let mut alias = String::from("portia_aggregate_input");
        while tokens
            .iter()
            .any(|t| matches!(&t.token, Token::Word(w) if w.value.eq_ignore_ascii_case(&alias)))
        {
            alias.push('_');
        }
        let value = "portia_aggregate_value";
        let input = format!("SELECT ({operand}) AS {value} {tail}");
        let modifier = arguments
            .duplicate_treatment
            .as_ref()
            .map(|d| format!("{d} "))
            .unwrap_or_default();
        let projected = match kind {
            SqlDialectKind::Postgres => format!("WITH {alias} AS MATERIALIZED ({input}) SELECT pg_catalog.{name}({modifier}{value}), (pg_catalog.count(*) > pg_catalog.count({value})) FROM {alias}"),
            SqlDialectKind::MySql => format!("SELECT {name}({modifier}{value}), CAST(COUNT(*) > COUNT({value}) AS SIGNED) FROM ({input} LIMIT 18446744073709551615) AS {alias}"),
            SqlDialectKind::Sqlite => return None,
        };
        Some(Self {
            sql: projected,
            functions: sources.functions.into_iter().collect(),
            operators: sources.operators.into_iter().collect(),
            relations: sources.relations.into_iter().collect(),
            observed: Cell::new(None),
        })
    }
}

/// Only expressions whose value is independent of inspecting the surrounding SQL are
/// eligible. A user function or view can be perfectly deterministic and still read
/// current_query(), ROW_COUNT(), or the server's statement history.
struct InputSources<'a> {
    kind: SqlDialectKind,
    aggregate: &'a str,
    root: bool,
    relations: BTreeSet<ObjectName>,
    functions: BTreeSet<String>,
    operators: BTreeSet<String>,
}

impl<'a> InputSources<'a> {
    fn new(kind: SqlDialectKind, aggregate: &'a str) -> Self {
        Self {
            kind,
            aggregate,
            root: true,
            relations: BTreeSet::new(),
            functions: BTreeSet::from([String::from("count"), aggregate.to_owned()]),
            operators: BTreeSet::from([String::from(">")]),
        }
    }
}

impl Visitor for InputSources<'_> {
    type Break = ();

    fn pre_visit_table_factor(&mut self, table: &TableFactor) -> ControlFlow<()> {
        let TableFactor::Table {
            name,
            args: None,
            with_hints,
            version: None,
            with_ordinality: false,
            partitions,
            ..
        } = table
        else {
            return ControlFlow::Break(());
        };
        if !with_hints.is_empty() || !partitions.is_empty() || name.0.len() > 2 {
            return ControlFlow::Break(());
        }
        self.relations.insert(name.clone());
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &Expr) -> ControlFlow<()> {
        if self.root {
            self.root = false;
            return if matches!(expr, Expr::Function(f) if f.name.0.len()==1 && f.name.0[0].value.eq_ignore_ascii_case(self.aggregate))
            {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            };
        }
        match expr {
            Expr::Value(_)
            | Expr::Nested(_)
            | Expr::Case { .. }
            | Expr::Between { .. }
            | Expr::InList { .. }
            | Expr::IsFalse(_)
            | Expr::IsNotFalse(_)
            | Expr::IsTrue(_)
            | Expr::IsNotTrue(_)
            | Expr::IsNull(_)
            | Expr::IsNotNull(_) => (),
            Expr::Identifier(id) if id.quote_style.is_some() || !id.value.starts_with('@') => (),
            Expr::CompoundIdentifier(ids)
                if ids
                    .iter()
                    .all(|id| id.quote_style.is_some() || !id.value.starts_with('@')) =>
            {}
            Expr::BinaryOp { op, .. }
                if matches!(
                    op,
                    BinaryOperator::And
                        | BinaryOperator::Or
                        | BinaryOperator::Eq
                        | BinaryOperator::NotEq
                        | BinaryOperator::Lt
                        | BinaryOperator::LtEq
                        | BinaryOperator::Gt
                        | BinaryOperator::GtEq
                        | BinaryOperator::Plus
                        | BinaryOperator::Minus
                        | BinaryOperator::Multiply
                        | BinaryOperator::Divide
                        | BinaryOperator::Modulo
                ) =>
            {
                self.operators.insert(op.to_string());
            }
            Expr::UnaryOp { op, .. }
                if matches!(
                    op,
                    UnaryOperator::Not | UnaryOperator::Plus | UnaryOperator::Minus
                ) =>
            {
                self.operators.insert(op.to_string());
            }
            Expr::Function(f) => {
                let [name] = &f.name.0[..] else {
                    return ControlFlow::Break(());
                };
                if name.quote_style.is_some() {
                    return ControlFlow::Break(());
                }
                let name = name.value.to_ascii_lowercase();
                let builtin = matches!(name.as_str(), "coalesce" | "nullif" | "abs" | "round")
                    || (self.kind == SqlDialectKind::Postgres
                        && matches!(name.as_str(), "nextval" | "random"))
                    || (self.kind == SqlDialectKind::MySql
                        && matches!(name.as_str(), "last_insert_id" | "rand"));
                if !builtin
                    || f.over.is_some()
                    || f.filter.is_some()
                    || f.null_treatment.is_some()
                    || !f.within_group.is_empty()
                    || !matches!(&f.parameters, FunctionArguments::None)
                    || !matches!(&f.args, FunctionArguments::List(args) if args.duplicate_treatment.is_none() && args.clauses.is_empty())
                {
                    return ControlFlow::Break(());
                }
                self.functions.insert(name);
            }
            _ => return ControlFlow::Break(()),
        }
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projects_only_the_original_scalar_inputs_and_keeps_relative_byte_offsets() {
        let sql = "SELECT COUNT(DISTINCT CASE WHEN id = 2 THEN NULL ELSE 'é' END) AS é\nFROM portia_aggregate_input WHERE id < 4;";
        for kind in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
            let plan = ServerAggregate::plan(sql, kind).unwrap();
            assert_eq!(
                plan.sql
                    .matches("CASE WHEN id = 2 THEN NULL ELSE 'é' END")
                    .count(),
                1
            );
            assert_eq!(
                plan.sql
                    .matches("FROM portia_aggregate_input WHERE id < 4")
                    .count(),
                1
            );
            assert!(plan.sql.contains("count(DISTINCT portia_aggregate_value)"));
            assert!(plan.sql.contains("portia_aggregate_input_"));
            assert_eq!(plan.relations.len(), 1);
        }
    }

    #[test]
    fn keeps_opaque_or_unobserved_shapes_on_the_original_statement() {
        for sql in [
            "SELECT COUNT(*) FROM t",
            "SELECT SUM(x), COUNT(x) FROM t",
            "SELECT SUM(x) OVER () FROM t",
            "SELECT SUM(x) FROM t GROUP BY x",
            "SELECT SUM(x) FROM t HAVING COUNT(*) > 1",
            "SELECT SUM((SELECT 1)) FROM t",
            "SELECT SUM(f(x)) FROM t",
            "SELECT SUM(x) FROM t WHERE opaque(x)",
            "SELECT SUM(x) FROM t(x)",
            "SELECT SUM(x) FROM t /* optimizer hint */",
            "SELECT SUM(x) FROM t LIMIT 1",
            "SELECT SUM(x) FROM t ORDER BY 1",
            "SELECT SUM(x) FROM t UNION SELECT 0",
            "SELECT SUM(ROW_COUNT())",
            "SELECT SUM(current_query())",
        ] {
            for kind in [SqlDialectKind::Postgres, SqlDialectKind::MySql] {
                assert!(ServerAggregate::plan(sql, kind).is_none(), "{kind:?} {sql}");
            }
        }
        assert!(ServerAggregate::plan("SELECT SUM (x) FROM t", SqlDialectKind::MySql).is_none());
        assert!(
            ServerAggregate::plan("SELECT SUM(RAND ()) FROM t", SqlDialectKind::MySql).is_none()
        );
    }
}
