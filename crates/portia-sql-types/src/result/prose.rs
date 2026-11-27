fn has_leaked_json_wire_fragment(payload: &str) -> bool {
    let compact: String = payload
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect();
    [
        ",\"status\":\"",
        "\"status\":\"ok\"}",
        "\"status\":\"error\"}",
        "\"status\":\"applied\"}",
        "\"status\":\"zero_rows_affected\"}",
        "\"rows\":[",
        "\"row_count\":",
        "\"rows_affected\":",
        "],\"summary\":\"",
        "\"purpose\":\"schema_probe\"",
    ]
    .iter()
    .any(|frag| compact.contains(frag))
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
