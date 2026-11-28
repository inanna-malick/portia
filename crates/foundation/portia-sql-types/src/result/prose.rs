pub(super) const FRAGMENT: &str = concat!(
    r#"(?i:,[ \t\r\n]*"status"[ \t\r\n]*:[ \t\r\n]*"|"status"[ \t\r\n]*:[ \t\r\n]*"(?:ok|error|applied|zero_rows_affected)"[ \t\r\n]*\}|"#,
    r#""rows"[ \t\r\n]*:[ \t\r\n]*\[|\][ \t\r\n]*,[ \t\r\n]*"summary"[ \t\r\n]*:[ \t\r\n]*"|"purpose"[ \t\r\n]*:[ \t\r\n]*"schema_probe"|"#,
    r#""(?:row_count|rows_affected)"[ \t\r\n]*:[ \t\r\n]*[0-9])"#,
);

fn has_leaked_json_wire_fragment(payload: &str) -> bool {
    static LEAK: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(FRAGMENT).expect("valid wire fragment regex"));
    LEAK.is_match(payload)
}

/// Check terminal prose for wire control tags, raw JSON dumps and excessive length.
pub fn validate_terminal_prose_wire_safety(payload: &str) -> Result<(), &'static str> {
    let trimmed = payload.trim();
    let violation = if trimmed.is_empty() {
        "empty terminal prose payload"
    } else if trimmed.starts_with('{') {
        "terminal prose started with raw JSON object brace"
    } else if ["\0", "<|", "|>", "</", "<tool_", "<sql>", "<result>", "<to_user>"]
        .iter()
        .any(|tag| payload.contains(tag))
    {
        "terminal prose leaked wire control tags"
    } else if has_leaked_json_wire_fragment(payload) {
        "terminal prose leaked trailing JSON wire fragment"
    } else if payload.chars().count() > 4_096 {
        "terminal prose exceeded 4,096-char wire safety cap"
    } else {
        return Ok(());
    };
    Err(violation)
}
