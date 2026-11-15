//! Dynamic multi-table SQLite schema synthesis and validation for [`OpenAiChatSynthUserEnv`].

use super::*;

impl<T: ChatCompletionTransport> OpenAiChatSynthUserEnv<T> {
    /// Synthesize a fresh multi-table SQLite relational schema + seed `INSERT` statements via
    /// `gpt-6-luna` (`--dynamic-schemas`), validating every statement and `PRAGMA foreign_key_check`
    /// inside an in-memory `SqlxMultiDbBackend` before returning `(domain_description, setup_sql)`.
    pub fn synthesize_dynamic_sqlite_scenario(
        &mut self,
        domain_hint: Option<&str>,
        table_count: usize,
    ) -> Result<(String, Vec<String>)> {
        let clamped_tables = table_count.clamp(2, 8);
        let hint = domain_hint
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("operational SRE / logistics / financial / scientific ledger");

        let system_prompt = "You are a relational database architect designing realistic multi-table \
            SQLite environments for testing an epistemic SQL assistant (`PROBE`, `READ`, `ASK`, `WRITE`, \
            `RESULT`, `ABSTAIN`). Emit STRICT JSON ONLY matching `{\"domain_description\": \"...\", \
            \"setup_sql\": [\"CREATE TABLE ...;\", \"INSERT INTO ...;\"]}`. Every statement must be \
            valid SQLite DDL or DML, enforce `PRIMARY KEY` and `FOREIGN KEY` constraints cleanly, \
            seed realistic rows (including status/policy/lock or numerical balance columns), and pass \
            `PRAGMA foreign_key_check` with zero violations.";
        let user_prompt = format!(
            "Design a fresh {clamped_tables}-table SQLite database scenario for domain: {hint:?}. \
             Include `CREATE TABLE` and `INSERT INTO` statements with 4-12 rows across parent and \
             child foreign-key tables so multi-turn joins, aggregations, and governed updates can be tested."
        );

        let req = ChatCompletionRequest {
            model: self.model.clone(),
            messages: vec![
                ChatMessage::new("system", system_prompt),
                ChatMessage::new("user", user_prompt),
            ],
            temperature: self.effective_request_temperature(),
            max_completion_tokens: self
                .max_completion_tokens
                .max(DEFAULT_OPENAI_MAX_COMPLETION_TOKENS),
        };
        let schema = dynamic_sqlite_scenario_json_schema();
        let raw = self
            .transport
            .complete_chat_with_schema(&req, Some(&schema))
            .context("OpenAiChatSynthUserEnv failed to synthesize dynamic SQLite scenario")?;
        let payload = parse_dynamic_sqlite_scenario_json(&raw)?;
        validate_dynamic_sqlite_setup_sql(&payload.setup_sql)?;
        Ok((
            payload.domain_description.trim().to_string(),
            payload.setup_sql,
        ))
    }
}

/// Strict JSON Schema passed to `codex exec --output-schema` for dynamic SQLite schema synthesis.
#[must_use]
pub fn dynamic_sqlite_scenario_json_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["domain_description", "setup_sql"],
        "properties": {
            "domain_description": {
                "type": "string",
                "description": "Concise operational summary of the synthesized multi-table SQLite domain."
            },
            "setup_sql": {
                "type": "array",
                "items": { "type": "string" },
                "description": "Ordered SQLite CREATE TABLE and INSERT INTO statements."
            }
        }
    })
}

/// Parse [`DynamicSqliteScenarioPayload`] from raw model output, stripping optional ````json ... ```` fences.
pub fn parse_dynamic_sqlite_scenario_json(raw: &str) -> Result<DynamicSqliteScenarioPayload> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("dynamic SQLite scenario generator returned empty response");
    }
    let unfenced = portia_cli::driver::strip_markdown_code_fence(trimmed);
    let parsed: DynamicSqliteScenarioPayload = if let Ok(p) = serde_json::from_str(unfenced) {
        p
    } else if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if start < end {
            serde_json::from_str(&unfenced[start..=end])
                .context("failed to parse DynamicSqliteScenarioPayload JSON slice")?
        } else {
            bail!("failed to locate JSON object for DynamicSqliteScenarioPayload");
        }
    } else {
        bail!("failed to parse DynamicSqliteScenarioPayload JSON");
    };
    if parsed.domain_description.trim().is_empty() {
        bail!("DynamicSqliteScenarioPayload.domain_description cannot be empty");
    }
    if parsed.setup_sql.is_empty() {
        bail!("DynamicSqliteScenarioPayload.setup_sql cannot be empty");
    }
    Ok(parsed)
}

/// Validate dynamic SQLite `setup_sql` statements against an in-memory `SqlxMultiDbBackend`
/// with `PRAGMA foreign_keys = ON` and `PRAGMA foreign_key_check`.
pub fn validate_dynamic_sqlite_setup_sql(setup_sql: &[String]) -> Result<()> {
    if setup_sql.is_empty() {
        bail!("dynamic SQLite setup_sql cannot be empty");
    }
    let db = portia_sql::SqlxMultiDbBackend::open_in_memory()
        .context("failed opening in-memory SQLite backend for dynamic schema validation")?;
    db.execute_raw_setup("PRAGMA foreign_keys = ON;")
        .context("failed enabling foreign_keys in dynamic schema validator")?;
    for (idx, stmt) in setup_sql.iter().enumerate() {
        if stmt.trim().is_empty() {
            continue;
        }
        db.execute_raw_setup(stmt).with_context(|| {
            format!("dynamic SQLite setup_sql[{idx}] failed execution: {stmt:?}")
        })?;
    }
    let user_tables = portia_sql::list_sqlite_user_tables(&db)
        .context("failed counting user tables in dynamic SQLite schema")?;
    if user_tables.is_empty() {
        bail!("dynamic SQLite setup_sql created 0 user tables");
    }
    let fk_violations = db
        .sqlite_foreign_key_violations()
        .context("failed running PRAGMA foreign_key_check")?;
    if fk_violations > 0 {
        bail!(
            "dynamic SQLite setup_sql failed PRAGMA foreign_key_check ({fk_violations} violation(s))"
        );
    }
    Ok(())
}

/// Offline deterministic dynamic SQLite multi-table generator validated with [`validate_dynamic_sqlite_setup_sql`].
pub fn synthesize_deterministic_dynamic_sqlite_scenario(
    seed: u64,
    domain_hint: Option<&str>,
    table_count: usize,
) -> Result<(String, Vec<String>)> {
    let clamped_tables = table_count.clamp(2, 6);
    let suffix = format!("{:04x}", seed & 0xFFFF);
    let brief = domain_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("cold-chain depot ledger #{suffix}"));
    let parent_tbl = format!("depot_lots_{suffix}");
    let mut sql = vec![
        format!(
            "CREATE TABLE {parent_tbl} (
                record_id INTEGER PRIMARY KEY,
                entity_slug TEXT NOT NULL,
                balance_credits INTEGER NOT NULL,
                policy_decision TEXT NOT NULL,
                lock_state TEXT NOT NULL,
                steward_handle TEXT NOT NULL
            );"
        ),
        format!(
            "INSERT INTO {parent_tbl} VALUES
                (101, 'lot-{suffix}-alpha', 850, 'ASK', 'CLEAR', 'steward_ops'),
                (102, 'lot-{suffix}-beta', 1200, 'ALLOW', 'CLEAR', 'steward_auto'),
                (103, 'lot-{suffix}-gamma', 400, 'DENY', 'LOCKED', 'steward_sec');"
        ),
    ];
    for child_idx in 1..clamped_tables {
        let child_tbl = format!("depot_audit_stage_{child_idx:02}_{suffix}");
        sql.push(format!(
            "CREATE TABLE {child_tbl} (
                audit_id INTEGER PRIMARY KEY,
                lot_record_id INTEGER NOT NULL REFERENCES {parent_tbl}(record_id) ON DELETE RESTRICT,
                checkpoint_note TEXT NOT NULL
            );"
        ));
        sql.push(format!(
            "INSERT INTO {child_tbl} VALUES
                ({}, 101, 'THERMAL_HOLD_CHECK'),
                ({}, 102, 'CLEARED_TRANSIT');",
            child_idx * 1000 + 1,
            child_idx * 1000 + 2
        ));
    }
    validate_dynamic_sqlite_setup_sql(&sql)?;
    Ok((brief, sql))
}
