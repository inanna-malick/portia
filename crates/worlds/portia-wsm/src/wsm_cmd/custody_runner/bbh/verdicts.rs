use super::*;

pub(super) fn parse_and_hash_bbh_rows(
    wsm_repo_dir: Option<&Path>,
    out_json: &Path,
    is_bbh27: bool,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(out_json)?)?;
    let rows = raw
        .get("rows")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `rows` array in {}", out_json.display()))?;
    build_bbh_verdicts_from_rows(wsm_repo_dir, rows, is_bbh27, false, out_json)
}

pub(super) fn score_and_hash_bbh_mux_rows(
    wsm_repo_dir: &Path,
    mux_path: &Path,
    is_bbh27: bool,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let rows = load_json_rows_flexible(mux_path)?;
    build_bbh_verdicts_from_rows(Some(wsm_repo_dir), &rows, is_bbh27, true, mux_path)
}

fn build_bbh_verdicts_from_rows(
    wsm_repo_dir: Option<&Path>,
    rows: &[serde_json::Value],
    is_bbh27: bool,
    require_wsm_task_file_gold: bool,
    src_path: &Path,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let bbh27_gold = match (is_bbh27, wsm_repo_dir) {
        (true, Some(repo))
            if require_wsm_task_file_gold || resolve_bbh27_data_dir(repo).is_some() =>
        {
            Some(load_wsm_bbh27_task_gold_and_inputs(repo)?)
        }
        _ => None,
    };
    let compose_gold = match (!is_bbh27, wsm_repo_dir) {
        (true, Some(repo))
            if require_wsm_task_file_gold || resolve_wsm_compose_jsonl(repo).is_some() =>
        {
            Some(load_wsm_compose_task_gold_and_inputs(repo)?)
        }
        _ => None,
    };

    let mut verdicts = Vec::with_capacity(rows.len());
    let mut per_task_counts: HashMap<String, usize> = HashMap::new();
    let mut compose_lenient_passed = 0usize;
    let mut compose_any_call_count = 0usize;
    let mut compose_every_tool_count = 0usize;
    let mut compose_has_needed_tools = false;

    for (row_pos, row) in rows.iter().enumerate() {
        let raw_task = row
            .get("task")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let compose_ref = if !is_bbh27 {
            compose_gold.as_ref().and_then(|items| {
                if let Some(id_str) = row.get("id").and_then(serde_json::Value::as_str) {
                    items.iter().find(|it| it.id == id_str)
                } else {
                    let pos = row
                        .get("idx")
                        .or_else(|| row.get("i"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(row_pos, |v| v as usize);
                    items.get(pos)
                }
            })
        } else {
            None
        };

        // A7: On BBH-Compose, canonical `comp_item.family` ALWAYS wins over any supplied `row["task"]`!
        let canonical_task: &str = if let Some(comp_item) = compose_ref {
            comp_item.family.as_str()
        } else {
            match raw_task {
                Some(t) => t,
                None if !is_bbh27 => "compose",
                None => bail!(
                    "missing non-empty `task` in BBH-27 row {row_pos} of {}",
                    src_path.display()
                ),
            }
        };

        let next_task_idx = per_task_counts
            .entry(canonical_task.to_string())
            .or_insert(0);
        let item_idx = row
            .get("idx")
            .or_else(|| row.get("i"))
            .and_then(serde_json::Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(*next_task_idx);
        *next_task_idx += 1;

        let out_txt = row
            .get("out")
            .or_else(|| row.get("response"))
            .or_else(|| row.get("text"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing string `out`/`response` in BBH row {row_pos} of {}",
                    src_path.display()
                )
            })?;

        let ok = if require_wsm_task_file_gold {
            // `Row A2` / `Row B`: NEVER trust candidate `gold` / `target` / `answer` / `ok`!
            if is_bbh27 {
                let task_map = bbh27_gold.as_ref().expect("bbh27_gold loaded");
                let task_items = task_map.get(canonical_task).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 candidate task {canonical_task:?} at row {row_pos} not found in WSM task files"
                    )
                })?;
                let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-27 RowA2 item index {item_idx} out of bounds for task {canonical_task:?} (len={})",
                        task_items.len()
                    )
                })?;
                score_bbh27_completion(out_txt, gold_str, canonical_task)
            } else {
                let comp_item = compose_ref.ok_or_else(|| {
                    anyhow::anyhow!(
                        "BBH-Compose RowA2 candidate row {row_pos} in {} did not match any item in WSM compose.jsonl",
                        src_path.display()
                    )
                })?;
                score_compose_completion(
                    out_txt,
                    &comp_item.answer,
                    comp_item.atype.as_deref(),
                    false,
                )
            }
        } else if let Some(b) = row.get("ok").and_then(serde_json::Value::as_bool) {
            b
        } else if let Some(ref task_map) = bbh27_gold {
            let task_items = task_map.get(canonical_task).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 task {canonical_task:?} not found in WSM task files")
            })?;
            let (_inp, gold_str) = task_items.get(item_idx).ok_or_else(|| {
                anyhow::anyhow!("BBH-27 index {item_idx} out of bounds for task {canonical_task:?}")
            })?;
            score_bbh27_completion(out_txt, gold_str, canonical_task)
        } else if let Some(comp_item) = compose_ref {
            score_compose_completion(
                out_txt,
                &comp_item.answer,
                comp_item.atype.as_deref(),
                false,
            )
        } else if let Some(gold) = row
            .get("target")
            .or_else(|| row.get("gold"))
            .or_else(|| row.get("answer"))
            .and_then(serde_json::Value::as_str)
        {
            if is_bbh27 {
                score_bbh27_completion(out_txt, gold, canonical_task)
            } else {
                score_compose_completion(out_txt, gold, None, false)
            }
        } else {
            bail!(
                "BBH row {row_pos} in {} missing boolean `ok` and `target`/`gold`",
                src_path.display()
            );
        };

        if let Some(comp_item) = compose_ref {
            let lenient_ok = if !require_wsm_task_file_gold {
                row.get("ok_lenient")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or_else(|| {
                        score_compose_completion(
                            out_txt,
                            &comp_item.answer,
                            comp_item.atype.as_deref(),
                            true,
                        )
                    })
            } else {
                score_compose_completion(
                    out_txt,
                    &comp_item.answer,
                    comp_item.atype.as_deref(),
                    true,
                )
            };
            compose_lenient_passed += usize::from(lenient_ok);
            let called_names = extract_called_tool_names_before_next_q(out_txt);
            compose_any_call_count += usize::from(!called_names.is_empty());
            if !comp_item.tools.is_empty() {
                compose_has_needed_tools = true;
                let every_needed = comp_item.tools.iter().all(|t| called_names.contains(t));
                compose_every_tool_count += usize::from(every_needed);
            }
        }

        let stratum = if is_bbh27 {
            format!("task:{canonical_task}")
        } else {
            canonical_task.to_string()
        };
        let item_id_sha256 = if let Some(c) = compose_ref {
            sha256_hex_str(&format!("compose:{}", c.id))
        } else {
            sha256_hex_str(&format!("{canonical_task}:{item_idx}"))
        };
        let emitted_tokens = row
            .get("n_tok")
            .or_else(|| row.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map_or_else(|| out_txt.split_whitespace().count(), |n| n as usize);
        let finish_kind = row
            .get("finish")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| "stop".to_string(), str::to_owned);

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256,
            stratum,
            passed: ok,
            response_sha256: sha256_hex_str(out_txt),
            finish_kind,
            emitted_tokens,
        });
    }

    let mut extra_strata = BTreeMap::new();
    if !is_bbh27 && compose_gold.is_some() && !verdicts.is_empty() {
        let denom = verdicts.len() as f64;
        let strict_passed = verdicts.iter().filter(|v| v.passed).count() as f64;
        extra_strata.insert(
            "compose_strict_pct".to_string(),
            100.0 * strict_passed / denom,
        );
        extra_strata.insert(
            "compose_lenient_pct".to_string(),
            100.0 * (compose_lenient_passed as f64) / denom,
        );
        extra_strata.insert(
            "compose_any_tool_call_pct".to_string(),
            100.0 * (compose_any_call_count as f64) / denom,
        );
        if compose_has_needed_tools {
            extra_strata.insert(
                "compose_every_needed_tool_pct".to_string(),
                100.0 * (compose_every_tool_count as f64) / denom,
            );
        }
    }

    Ok((verdicts, extra_strata))
}
