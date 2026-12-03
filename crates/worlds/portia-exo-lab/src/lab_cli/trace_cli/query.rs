use super::*;

#[derive(Debug, Deserialize)]
pub(super) struct PythonBridgeTablePayload {
    #[serde(default)]
    pub(super) banner: Option<String>,
    pub(super) columns: Vec<String>,
    pub(super) rows: Vec<Vec<String>>,
    #[serde(default)]
    pub(super) total_rows: usize,
}

/// Resolve the trace bridge and its interpreter together, honoring the standalone override.
fn trace_query_command() -> Result<std::process::Command, TraceCliError> {
    use portia_compiler::cartridge_compile::gpu_fit::FitterBackend;
    let override_script = std::env::var(PORTIA_TRACE_QUERIES_PY_ENV).unwrap_or_default();
    let mut command = if override_script.trim().is_empty() {
        let build = || -> anyhow::Result<_> {
            let backend = FitterBackend::discover_entry(TRACE_QUERIES_REL_PATH)?;
            let mut command = backend.command()?;
            command.arg(backend.scripts().join(TRACE_QUERIES_REL_PATH));
            Ok(command)
        };
        build().map_err(|err| TraceCliError::ScriptNotFound {
            detail: err.to_string(),
        })?
    } else {
        let path = Path::new(override_script.trim());
        if !path.is_file() {
            return Err(TraceCliError::ScriptNotFound {
                detail: format!(
                    "{PORTIA_TRACE_QUERIES_PY_ENV}={path:?} does not point to an existing file"
                ),
            });
        }
        let mut command = std::process::Command::new(resolve_default_worker_python(Some(path)));
        command.arg(path);
        command
    };
    command
        .env("OMP_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1");
    Ok(command)
}

fn truncate_cell(raw: &str, max_chars: usize) -> String {
    let single_line: String = raw
        .chars()
        .map(|c| match c {
            '\n' | '\r' | '\t' | '|' => ' ',
            other => other,
        })
        .collect();
    let trimmed = if single_line.contains("+- ") {
        single_line.trim_end()
    } else {
        single_line.trim()
    };
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(2).max(1);
    let prefix: String = trimmed.chars().take(keep).collect();
    format!("{prefix}..")
}

pub(super) fn render_compact_markdown_table(
    payload: &PythonBridgeTablePayload,
    max_columns: usize,
) -> String {
    let mut out = String::new();
    if let Some(ref banner) = payload.banner {
        out.push_str(banner.trim());
        out.push('\n');
    }

    if payload.columns.is_empty() {
        out.push_str("(0 columns)\n");
        return out;
    }

    let cols: Vec<String> = payload
        .columns
        .iter()
        .take(max_columns)
        .map(|c| truncate_cell(c, 16))
        .collect();
    let col_count = cols.len();

    let header = format!("| {} |\n", cols.join(" | "));
    let sep = format!(
        "| {} |\n",
        (0..col_count)
            .map(|_| "---")
            .collect::<Vec<_>>()
            .join(" | ")
    );
    out.push_str(&header);
    out.push_str(&sep);

    if payload.rows.is_empty() {
        let empty_row = format!(
            "| {} |\n",
            std::iter::once("(0 rows)")
                .chain(std::iter::repeat_n("-", col_count.saturating_sub(1)))
                .collect::<Vec<_>>()
                .join(" | ")
        );
        out.push_str(&empty_row);
        return out;
    }

    let mut emitted_rows = 0usize;
    for row in &payload.rows {
        let cells: Vec<String> = (0..col_count)
            .map(|idx| {
                row.get(idx)
                    .map_or_else(|| "-".to_string(), |v| truncate_cell(v, MAX_CELL_CHARS))
            })
            .collect();
        let line = format!("| {} |\n", cells.join(" | "));
        let reserve_footer = format!("... (+{} rows)\n", payload.total_rows);
        let candidate = format!("{out}{line}{reserve_footer}");
        if emitted_rows >= 1 && estimate_charter_tokens(&candidate) > INTERNAL_TOKEN_BUDGET {
            break;
        }
        out.push_str(&line);
        emitted_rows += 1;
    }

    let remaining = payload.total_rows.saturating_sub(emitted_rows);
    if remaining > 0 {
        out.push_str(&format!("... (+{remaining} rows)\n"));
    }

    while estimate_charter_tokens(&out) > MAX_TRACE_CLI_TOKENS && out.len() > 32 {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

pub(super) enum TraceQuery<'a> {
    Status,
    Tree { task: &'a str },
    Flares { rut_cos_threshold: f64, clause_attn_floor: f64 },
    Phenomena,
    Html { out_html: &'a Path, task: Option<&'a str> },
    Sql { query: &'a str, max_rows: usize },
}

pub(super) fn run_python_duckdb_bridge(
    sources: &TraceDataSources,
    query: TraceQuery<'_>,
) -> Result<String, TraceCliError> {
    let max_columns = if matches!(query, TraceQuery::Status) { 8 } else { 7 };
    let (mode, arg1, arg2) = match query {
        TraceQuery::Status => ("status", String::new(), String::new()),
        TraceQuery::Tree { task } => ("tree", task.to_owned(), String::new()),
        TraceQuery::Flares { rut_cos_threshold, clause_attn_floor } =>
            ("flares", rut_cos_threshold.to_string(), clause_attn_floor.to_string()),
        TraceQuery::Phenomena => ("phenomena", String::new(), String::new()),
        TraceQuery::Html { out_html, task } =>
            ("html", out_html.to_string_lossy().into_owned(), task.unwrap_or_default().to_owned()),
        TraceQuery::Sql { query, max_rows } =>
            ("sql", query.to_owned(), max_rows.max(1).to_string()),
    };
    let mut command = trace_query_command()?;
    let python_bin = command.get_program().to_string_lossy().into_owned();

    let opt_str = |p: &Option<PathBuf>| -> String {
        p.as_ref()
            .map_or_else(String::new, |pb| pb.to_string_lossy().into_owned())
    };
    let jsonl_arg = if sources.jsonl_files.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&sources.jsonl_files)?
    };

    let out = command
        .args([
            mode,
            &opt_str(&sources.anchors_parquet),
            &opt_str(&sources.expert_fires_parquet),
            &opt_str(&sources.attn_spans_parquet),
            &opt_str(&sources.sqlite_db),
            &jsonl_arg,
            &arg1,
            &arg2,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| TraceCliError::PythonExec {
            python_bin: python_bin.clone(),
            detail: e.to_string(),
        })?;

    if !out.status.success() {
        let stderr_txt = String::from_utf8_lossy(&out.stderr);
        return Err(TraceCliError::QueryFailed {
            detail: stderr_txt.trim().to_string(),
        });
    }

    let stdout_txt = String::from_utf8_lossy(&out.stdout);
    let payload: PythonBridgeTablePayload = serde_json::from_str(stdout_txt.trim())?;
    Ok(render_compact_markdown_table(&payload, max_columns))
}
