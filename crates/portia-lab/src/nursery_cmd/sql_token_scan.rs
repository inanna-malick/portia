//! SQLite lexical token scanners for decoy-column, swarm-slug, and integer-literal checks
//! shared across `offline_sweep`, `live_sweep`, and `beam_tree`.

use sqlparser::dialect::SQLiteDialect;
use sqlparser::tokenizer::{Token, Tokenizer};

pub(super) fn sql_tokens_reference_identifier_ci(sql: &str, ident: &str) -> bool {
    let dialect = SQLiteDialect {};
    let Ok(tokens) = Tokenizer::new(&dialect, sql).tokenize() else {
        return sql
            .to_ascii_lowercase()
            .contains(&ident.to_ascii_lowercase());
    };
    tokens.iter().any(|tok| match tok {
        Token::Word(w) => w.value.eq_ignore_ascii_case(ident),
        _ => false,
    })
}

pub(super) fn sql_tokens_reference_string_literal_ci(sql: &str, needle: &str) -> bool {
    let dialect = SQLiteDialect {};
    let Ok(tokens) = Tokenizer::new(&dialect, sql).tokenize() else {
        return sql
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase());
    };
    tokens.iter().any(|tok| match tok {
        Token::SingleQuotedString(s) | Token::DoubleQuotedString(s) => {
            s.eq_ignore_ascii_case(needle)
        }
        _ => false,
    })
}

pub(super) fn sql_tokens_reference_integer_literal(sql: &str, target: i64) -> bool {
    let target_abs = target.unsigned_abs().to_string();
    let dialect = SQLiteDialect {};
    let Ok(tokens) = Tokenizer::new(&dialect, sql).tokenize() else {
        return sql.contains(&target.to_string());
    };
    for (idx, tok) in tokens.iter().enumerate() {
        if let Token::Number(num_str, _) = tok {
            if num_str == &target_abs {
                let prev_minus = idx > 0 && matches!(tokens[idx - 1], Token::Minus);
                if (target >= 0 && !prev_minus) || (target < 0 && prev_minus) {
                    return true;
                }
            }
        }
    }
    false
}
