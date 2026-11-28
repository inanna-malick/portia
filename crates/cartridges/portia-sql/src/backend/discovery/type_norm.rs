//! Multi-dialect column-type normalization, foreign-key delete-rule mapping, view-schema
//! merging, and SQLite `CREATE TABLE` `CHECK (...)` expression extraction.

use std::collections::BTreeMap;

use crate::schema::ForeignKeyDeleteRule;
pub use crate::schema::{normalize_sql_type_name, CanonicalSqlType};
use crate::schema::{ColumnConstraint, ColumnSchema, TableSchema};
use sea_schema::mysql::def::{ForeignKeyAction as MySqlFkAction, Type as MySqlType};
use sea_schema::postgres::def::{ForeignKeyAction as PgFkAction, Type as PgType};
use sea_schema::sea_query::ColumnType as SeaColumnType;

use crate::backend::SqlDialectKind;

pub(super) use super::sqlite_view_types::{
    extract_sqlite_view_referenced_relations, infer_sqlite_view_column_types_from_ddl,
};

#[must_use]
pub fn normalize_sea_sqlite_type(col_type: &SeaColumnType) -> CanonicalSqlType {
    use SeaColumnType as C;
    match col_type {
        C::TinyInteger
        | C::SmallInteger
        | C::Integer
        | C::BigInteger
        | C::TinyUnsigned
        | C::SmallUnsigned
        | C::Unsigned
        | C::BigUnsigned
        | C::Year => CanonicalSqlType::Integer,
        C::Float | C::Double | C::Decimal(_) | C::Money(_) => CanonicalSqlType::Real,
        C::Boolean => CanonicalSqlType::Boolean,
        C::Json | C::JsonBinary => CanonicalSqlType::Json,
        C::DateTime
        | C::Timestamp
        | C::TimestampWithTimeZone
        | C::Time
        | C::Date
        | C::Interval(_, _) => CanonicalSqlType::Timestamp,
        C::Blob | C::Binary(_) | C::VarBinary(_) | C::Bit(_) | C::VarBit(_) => {
            CanonicalSqlType::Blob
        }
        C::Char(_)
        | C::String(_)
        | C::Text
        | C::Uuid
        | C::Enum { .. }
        | C::Array(_)
        | C::Vector(_)
        | C::Cidr
        | C::Inet
        | C::MacAddr
        | C::LTree => CanonicalSqlType::Text,
        C::Custom(iden) => normalize_sql_type_name(&iden.to_string()),
        other => normalize_sql_type_name(&format!("{other:?}")),
    }
}

#[must_use]
pub fn normalize_sea_postgres_type(col_type: &PgType) -> CanonicalSqlType {
    use PgType as P;
    match col_type {
        P::SmallInt | P::Integer | P::BigInt | P::SmallSerial | P::Serial | P::BigSerial => {
            CanonicalSqlType::Integer
        }
        P::Decimal(_) | P::Numeric(_) | P::Real | P::DoublePrecision | P::Money => {
            CanonicalSqlType::Real
        }
        P::Boolean => CanonicalSqlType::Boolean,
        P::Json | P::JsonBinary => CanonicalSqlType::Json,
        P::Timestamp(_)
        | P::TimestampWithTimeZone(_)
        | P::Date
        | P::Time(_)
        | P::TimeWithTimeZone(_)
        | P::Interval(_) => CanonicalSqlType::Timestamp,
        P::Bytea | P::Bit(_) | P::VarBit(_) => CanonicalSqlType::Blob,
        P::Varchar(_)
        | P::Char(_)
        | P::Text
        | P::Point
        | P::Line
        | P::Lseg
        | P::Box
        | P::Path
        | P::Polygon
        | P::Circle
        | P::Cidr
        | P::Inet
        | P::MacAddr
        | P::MacAddr8
        | P::TsVector
        | P::TsQuery
        | P::Uuid
        | P::Xml
        | P::Array(_)
        | P::Int4Range
        | P::Int8Range
        | P::NumRange
        | P::TsRange
        | P::TsTzRange
        | P::DateRange
        | P::PgLsn
        | P::Enum(_) => CanonicalSqlType::Text,
        P::Unknown(raw) => normalize_sql_type_name(raw),
    }
}

#[must_use]
pub fn normalize_sea_mysql_type(col_type: &MySqlType) -> CanonicalSqlType {
    use MySqlType as M;
    match col_type {
        M::Serial
        | M::TinyInt(_)
        | M::SmallInt(_)
        | M::MediumInt(_)
        | M::Int(_)
        | M::BigInt(_)
        | M::Year => CanonicalSqlType::Integer,
        M::Decimal(_) | M::Float(_) | M::Double(_) => CanonicalSqlType::Real,
        M::Bool => CanonicalSqlType::Boolean,
        M::Json => CanonicalSqlType::Json,
        M::Date | M::Time(_) | M::DateTime(_) | M::Timestamp(_) => CanonicalSqlType::Timestamp,
        M::Bit(_)
        | M::Binary(_)
        | M::Varbinary(_)
        | M::Blob(_)
        | M::TinyBlob
        | M::MediumBlob
        | M::LongBlob => CanonicalSqlType::Blob,
        M::Char(_)
        | M::NChar(_)
        | M::Varchar(_)
        | M::NVarchar(_)
        | M::Text(_)
        | M::TinyText(_)
        | M::MediumText(_)
        | M::LongText(_)
        | M::Enum(_)
        | M::Set(_)
        | M::Geometry(_)
        | M::Point(_)
        | M::LineString(_)
        | M::Polygon(_)
        | M::MultiPoint(_)
        | M::MultiLineString(_)
        | M::MultiPolygon(_)
        | M::GeometryCollection(_) => CanonicalSqlType::Text,
        M::Unknown(raw) => normalize_sql_type_name(raw),
    }
}

pub(super) fn map_pg_fk_rule(action: Option<&PgFkAction>) -> ForeignKeyDeleteRule {
    match action {
        None | Some(PgFkAction::NoAction) => ForeignKeyDeleteRule::NoAction,
        Some(PgFkAction::Cascade) => ForeignKeyDeleteRule::Cascade,
        Some(PgFkAction::Restrict) => ForeignKeyDeleteRule::Restrict,
        Some(PgFkAction::SetNull) => ForeignKeyDeleteRule::SetNull,
        Some(PgFkAction::SetDefault) => ForeignKeyDeleteRule::SetDefault,
    }
}

pub(super) fn map_mysql_fk_rule(action: &MySqlFkAction) -> ForeignKeyDeleteRule {
    match action {
        MySqlFkAction::NoAction => ForeignKeyDeleteRule::NoAction,
        MySqlFkAction::Cascade => ForeignKeyDeleteRule::Cascade,
        MySqlFkAction::Restrict => ForeignKeyDeleteRule::Restrict,
        MySqlFkAction::SetNull => ForeignKeyDeleteRule::SetNull,
        MySqlFkAction::SetDefault => ForeignKeyDeleteRule::SetDefault,
    }
}

pub(crate) fn append_view_schemas(
    out: &mut Vec<TableSchema>,
    view_cols: Vec<(String, String, String, bool)>,
    dialect: SqlDialectKind,
) {
    let mut grouped: BTreeMap<String, Vec<ColumnSchema>> = BTreeMap::new();
    for (vname, cname, ctype, not_null) in view_cols {
        let slot = grouped.entry(vname).or_default();
        let cid = slot.len() as i64;
        slot.push(ColumnSchema::with_cid(
            cid,
            cname,
            normalize_sql_type_name(&ctype),
            ColumnConstraint::from_pk_and_notnull(false, not_null),
        ));
    }
    for (vname, cols) in grouped {
        let entry = out.iter_mut().find(|t| match dialect {
            SqlDialectKind::Sqlite => t.table_name.eq_ignore_ascii_case(&vname),
            SqlDialectKind::Postgres | SqlDialectKind::MySql => t.table_name == vname,
        });
        let view =
            TableSchema::new(vname, cols).with_relation_kind(crate::schema::RelationKind::View);
        if let Some(existing) = entry {
            *existing = view;
        } else {
            out.push(view);
        }
    }
}

/// Parse SQLite DDL for CHECK expressions and their column collations. When sqlparser
/// requires a column list for `REFERENCES parent`, supply a syntactic placeholder;
/// callers must obtain foreign keys from SQLite's catalog, not this AST.
pub(crate) fn parse_sqlite_ddl_for_checks(
    ddl: &str,
) -> Result<Vec<sqlparser::ast::Statement>, sqlparser::parser::ParserError> {
    use sqlparser::keywords::Keyword;
    use sqlparser::parser::Parser;
    use sqlparser::tokenizer::{Token, Tokenizer};

    let dialect = sqlparser::dialect::SQLiteDialect {};
    Parser::parse_sql(&dialect, ddl).or_else(|parse_error| {
        let tokens = Tokenizer::new(&dialect, ddl).tokenize()?;
        let mut tokens = tokens.into_iter()
            .filter(|token| !matches!(token, Token::Whitespace(_)))
            .peekable();
        let mut normalized = Vec::new();
        let mut changed = false;
        while let Some(token) = tokens.next() {
            let references = matches!(&token, Token::Word(word) if word.keyword == Keyword::REFERENCES && word.quote_style.is_none());
            normalized.push(token);
            if references
                && matches!(tokens.peek(), Some(Token::Word(_) | Token::SingleQuotedString(_)))
            {
                normalized.extend(tokens.next());
                if tokens.peek() != Some(&Token::LParen) {
                    normalized.extend([
                        Token::LParen,
                        Token::make_word("implicit_parent_key", None),
                        Token::RParen,
                    ]);
                    changed = true;
                }
            }
        }
        if changed {
            Parser::new(&dialect).with_tokens(normalized).parse_statements()
        } else {
            Err(parse_error)
        }
    })
}

/// Extract column-level and then table-level CHECK expressions from SQLite DDL.
#[must_use]
pub(crate) fn extract_sqlite_check_exprs_from_ddl(ddl: &str) -> Vec<String> {
    let Ok(stmts) = parse_sqlite_ddl_for_checks(ddl) else {
        return Vec::new();
    };
    let mut checks = Vec::new();
    for stmt in stmts {
        if let sqlparser::ast::Statement::CreateTable(create_tbl) = stmt {
            for col_def in &create_tbl.columns {
                for opt_def in &col_def.options {
                    if let sqlparser::ast::ColumnOption::Check(expr) = &opt_def.option {
                        checks.push(expr.to_string());
                    }
                }
            }
            for tc in &create_tbl.constraints {
                if let sqlparser::ast::TableConstraint::Check { expr, .. } = tc {
                    checks.push(expr.to_string());
                }
            }
        }
    }
    checks
}
