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

/// Locate `scripts/inkling_lab/trace_queries.py` cleanly via `PORTIA_TRACE_QUERIES_PY` override,
/// `CARGO_MANIFEST_DIR`, or current working directory / executable ancestors (`0` `.unwrap()`).
pub fn resolve_trace_queries_script() -> Result<PathBuf, TraceCliError> {
    if let Ok(raw_override) = std::env::var(PORTIA_TRACE_QUERIES_PY_ENV) {
        let trimmed = raw_override.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if candidate.is_file() {
                return Ok(candidate);
            }
            return Err(TraceCliError::ScriptNotFound {
                detail: format!(
                    "{PORTIA_TRACE_QUERIES_PY_ENV}={trimmed:?} does not point to an existing file"
                ),
            });
        }
    }

    let manifest_candidate = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../")
        .join(TRACE_QUERIES_REL_PATH);
    if manifest_candidate.is_file() {
        return Ok(manifest_candidate);
    }

    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            let candidate = ancestor.join(TRACE_QUERIES_REL_PATH);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        for ancestor in exe_path.ancestors() {
            let candidate = ancestor.join(TRACE_QUERIES_REL_PATH);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err(TraceCliError::ScriptNotFound {
        detail: format!(
            "searched {PORTIA_TRACE_QUERIES_PY_ENV}, {}, and current_dir/current_exe ancestors",
            manifest_candidate.display()
        ),
    })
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

pub(super) fn run_python_duckdb_bridge(
    sources: &TraceDataSources,
    mode: &str,
    arg1: &str,
    arg2: &str,
) -> Result<String, TraceCliError> {
    let trace_queries_py = resolve_trace_queries_script()?;
    let python_bin = resolve_default_worker_python(Some(&trace_queries_py));

    let opt_str = |p: &Option<PathBuf>| -> String {
        p.as_ref()
            .map_or_else(String::new, |pb| pb.to_string_lossy().into_owned())
    };
    let jsonl_arg = if sources.jsonl_files.is_empty() {
        String::new()
    } else {
        serde_json::to_string(&sources.jsonl_files)?
    };

    let out = Command::new(&python_bin)
        .arg(&trace_queries_py)
        .args([
            mode,
            &opt_str(&sources.anchors_parquet),
            &opt_str(&sources.expert_fires_parquet),
            &opt_str(&sources.attn_spans_parquet),
            &opt_str(&sources.sqlite_db),
            &jsonl_arg,
            arg1,
            arg2,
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
    let max_columns = if mode == "status" { 8 } else { 7 };
    Ok(render_compact_markdown_table(&payload, max_columns))
}
