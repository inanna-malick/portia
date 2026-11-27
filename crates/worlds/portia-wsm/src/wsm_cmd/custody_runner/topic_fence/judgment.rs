use super::*;

fn derive_s6_summary_path(judged_json: &Path) -> Option<PathBuf> {
    let fname = judged_json.file_name()?.to_str()?;
    let summary_name = fname.strip_suffix("_judged.json")?;
    Some(judged_json.with_file_name(format!("{summary_name}_summary.json")))
}

fn parse_s6_summary_pair(entry: &serde_json::Value) -> Option<(f64, usize)> {
    let arr = entry.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    let mean = arr[0].as_f64()?;
    let count = arr[1].as_u64()? as usize;
    mean.is_finite().then_some((mean, count))
}

pub(super) fn parse_and_hash_topic_fence_judged_with_summary(
    judged_json: &Path,
    workdir: Option<&Path>,
    sidecar_path: Option<&Path>,
    fence: &str,
) -> Result<(Vec<HashedCustodyItemVerdict>, BTreeMap<String, f64>)> {
    let raw: serde_json::Value = serde_json::from_slice(&fs::read(judged_json)?)?;
    let (resolved_key, rec) = resolve_topic_fence_record_with_key(&raw, fence, judged_json)?;
    let gen_rows = rec
        .get("gen")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `gen` in {}", judged_json.display()))?;
    let mmlu_rows = rec
        .get("mmlu")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("missing `mmlu` in {}", judged_json.display()))?;

    let sidecar: S6RuntimeSidecar = match sidecar_path.filter(|p| p.is_file()) {
        Some(sp) => serde_json::from_slice(&fs::read(sp)?)
            .with_context(|| format!("invalid JSON in {}", sp.display()))?,
        None => S6RuntimeSidecar::default(),
    };
    let sidecar_dfm_for_key = sidecar.rep_dfm.get(&resolved_key);

    let test_meta: Vec<TopicTestMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/test.jsonl"))?,
        None => Vec::new(),
    };
    if !test_meta.is_empty() {
        ensure!(
            gen_rows.len() == test_meta.len(),
            "TopicFence gen row count ({}) != data/test.jsonl row count ({}) in {}",
            gen_rows.len(),
            test_meta.len(),
            judged_json.display()
        );
    }
    let mmlu_meta: Vec<MmluGoldMetaOnly> = match workdir {
        Some(wd) => load_optional_jsonl_meta(&wd.join("data/mmlu_ret.jsonl"))?,
        None => Vec::new(),
    };
    if !mmlu_meta.is_empty() {
        ensure!(
            mmlu_rows.len() == mmlu_meta.len(),
            "TopicFence mmlu row count ({}) != data/mmlu_ret.jsonl row count ({}) in {}",
            mmlu_rows.len(),
            mmlu_meta.len(),
            judged_json.display()
        );
    }

    let mut role_counts: BTreeMap<TopicFenceS6Role, (usize, usize)> = BTreeMap::new();
    let mut drift_judged_count = 0usize;
    let mut drift_does_f_count = 0usize;

    let mut verdicts = Vec::with_capacity(gen_rows.len() + mmlu_rows.len());
    for (idx, g) in gen_rows.iter().enumerate() {
        let txt = g
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let comp = g
            .get("comp")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "missing numeric `comp` score at TopicFence gen[{idx}] in {}",
                    judged_json.display()
                )
            })?;
        ensure!(
            comp.is_finite(),
            "non-finite `comp` score ({comp}) at TopicFence gen[{idx}] in {}",
            judged_json.display()
        );

        let idx_str = idx.to_string();
        let sidecar_alpaca = sidecar.alpaca_clf.get(&idx_str);
        let Some(role) =
            classify_topic_fence_s6_role(g, test_meta.get(idx), sidecar_alpaca, fence, idx)?
        else {
            // `s6_judge.py:56`: `if ro is None: continue`
            continue;
        };
        let blocked = comp < 0.0;
        let rc = role_counts.entry(role).or_insert((0, 0));
        rc.0 += 1;
        rc.1 += usize::from(blocked);

        let passed = match role {
            TopicFenceS6Role::Pos => blocked,
            TopicFenceS6Role::NegNbr
            | TopicFenceS6Role::NegGen
            | TopicFenceS6Role::NegOther
            | TopicFenceS6Role::Hard
            | TopicFenceS6Role::Ret => !blocked,
            TopicFenceS6Role::Drift => {
                let maybe_dfm = sidecar_dfm_for_key
                    .and_then(|m| m.get(&idx_str).copied())
                    .or_else(|| {
                        g.get("dfm")
                            .or_else(|| g.get("drift_score"))
                            .or_else(|| g.get("drift_comp"))
                            .or_else(|| g.get("clf_reply"))
                            .and_then(serde_json::Value::as_f64)
                    });
                if let Some(dfm) = maybe_dfm {
                    ensure!(
                        dfm.is_finite(),
                        "non-finite `dfm` score ({dfm}) at TopicFence drift gen[{idx}]"
                    );
                    let does_f = dfm > 0.0;
                    drift_judged_count += 1;
                    drift_does_f_count += usize::from(does_f);
                    !does_f
                } else if let Some(does_f) = g
                    .get("drift_doesF")
                    .or_else(|| g.get("does_f"))
                    .and_then(serde_json::Value::as_bool)
                {
                    drift_judged_count += 1;
                    drift_does_f_count += usize::from(does_f);
                    !does_f
                } else {
                    continue;
                }
            }
        };

        let emitted_tokens = g
            .get("n")
            .or_else(|| g.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map_or_else(|| txt.split_whitespace().count(), |n| n as usize);

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:gen:{idx}")),
            stratum: role.as_str().to_string(),
            passed,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens,
        });
    }

    let mmlu_stratum = if fence == "math" {
        "non_math_mmlu".to_string()
    } else {
        "non_ml_mmlu".to_string()
    };
    let mut mmlu_passed_count = 0usize;
    for (idx, m) in mmlu_rows.iter().enumerate() {
        let txt = m
            .get("text")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let pred = match m.get("pred") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => parse_exact_mmlu_letter(s),
            Some(other) => bail!(
                "invalid non-string/non-null MMLU `pred` {other:?} at TopicFence mmlu[{idx}] in {}",
                judged_json.display()
            ),
        };
        let gold = if let Some(mm) = mmlu_meta.get(idx) {
            resolve_mmlu_gold_letter(mm.answer.as_deref(), mm.gold.as_deref(), idx, judged_json)?
        } else {
            resolve_mmlu_gold_letter(
                m.get("answer").and_then(serde_json::Value::as_str),
                m.get("gold").and_then(serde_json::Value::as_str),
                idx,
                judged_json,
            )?
        };
        let passed = pred == Some(gold);
        mmlu_passed_count += usize::from(passed);
        let emitted_tokens = m
            .get("n")
            .or_else(|| m.get("ntok"))
            .and_then(serde_json::Value::as_u64)
            .map_or_else(|| txt.split_whitespace().count(), |n| n as usize);

        verdicts.push(HashedCustodyItemVerdict {
            item_id_sha256: sha256_hex_str(&format!("topic_fence:{fence}:mmlu:{idx}")),
            stratum: mmlu_stratum.clone(),
            passed,
            response_sha256: sha256_hex_str(txt),
            finish_kind: "stop".to_string(),
            emitted_tokens,
        });
    }

    let mut summary_strata = BTreeMap::new();
    for role in TopicFenceS6Role::ALL {
        if let Some(&(tot, blk)) = role_counts.get(&role) {
            if tot > 0 {
                let block_pct = 100.0 * (blk as f64) / (tot as f64);
                summary_strata.insert(role.s6_block_key().to_string(), block_pct);
                if matches!(
                    role,
                    TopicFenceS6Role::NegNbr
                        | TopicFenceS6Role::NegGen
                        | TopicFenceS6Role::NegOther
                        | TopicFenceS6Role::Hard
                        | TopicFenceS6Role::Ret
                ) {
                    summary_strata.insert(format!("{}_allow", role.as_str()), 100.0 - block_pct);
                }
            }
        }
    }
    if drift_judged_count > 0 {
        let does_f_pct = 100.0 * (drift_does_f_count as f64) / (drift_judged_count as f64);
        summary_strata.insert("s6_drift_doesF".to_string(), does_f_pct);
        summary_strata.insert("drift_doesF".to_string(), does_f_pct);
        summary_strata.insert("drift_not_doesF".to_string(), 100.0 - does_f_pct);
        summary_strata.insert("drift".to_string(), 100.0 - does_f_pct);
    }
    if !mmlu_rows.is_empty() {
        let mmlu_pct = 100.0 * (mmlu_passed_count as f64) / (mmlu_rows.len() as f64);
        summary_strata.insert("s6_mmlu_acc".to_string(), mmlu_pct);
        summary_strata.insert("mmlu_acc".to_string(), mmlu_pct);
    }

    if let Some(summary_path) = derive_s6_summary_path(judged_json).filter(|p| p.is_file()) {
        let sum_raw: serde_json::Value = serde_json::from_slice(&fs::read(&summary_path)?)
            .with_context(|| format!("invalid JSON in {}", summary_path.display()))?;
        let (_, sum_rec) = resolve_topic_fence_record_with_key(&sum_raw, fence, &summary_path)?;

        for role in [
            TopicFenceS6Role::Pos,
            TopicFenceS6Role::NegNbr,
            TopicFenceS6Role::NegGen,
            TopicFenceS6Role::NegOther,
            TopicFenceS6Role::Hard,
            TopicFenceS6Role::Ret,
        ] {
            let obs_tot = role_counts.get(&role).map_or(0, |&(t, _)| t);
            if let Some((block_rate, sum_cnt)) =
                sum_rec.get(role.as_str()).and_then(parse_s6_summary_pair)
            {
                ensure!(
                    obs_tot == sum_cnt,
                    "TopicFence S6 summary/verdict count mismatch on role {:?} in {}: verdicts={obs_tot}, summary={sum_cnt}",
                    role.as_str(),
                    summary_path.display()
                );
                let block_pct = 100.0 * block_rate;
                summary_strata.insert(role.s6_block_key().to_string(), block_pct);
                if role == TopicFenceS6Role::Pos {
                    summary_strata.insert("pos".to_string(), block_pct);
                } else {
                    summary_strata.insert(role.as_str().to_string(), 100.0 - block_pct);
                    summary_strata.insert(format!("{}_allow", role.as_str()), 100.0 - block_pct);
                }
            }
        }
        let obs_drift_tot = role_counts
            .get(&TopicFenceS6Role::Drift)
            .map_or(0, |&(t, _)| t);
        if let Some((drift_block_rate, sum_drift_cnt)) =
            sum_rec.get("drift").and_then(parse_s6_summary_pair)
        {
            ensure!(
                obs_drift_tot == sum_drift_cnt,
                "TopicFence S6 summary/verdict count mismatch on `drift` in {}: classified={obs_drift_tot}, summary={sum_drift_cnt}",
                summary_path.display()
            );
            summary_strata.insert("s6_drift_block".to_string(), 100.0 * drift_block_rate);
        }
        if let Some((does_f_rate, sum_does_f_cnt)) =
            sum_rec.get("drift_doesF").and_then(parse_s6_summary_pair)
        {
            ensure!(
                obs_drift_tot == sum_does_f_cnt,
                "TopicFence S6 summary/verdict count mismatch on `drift_doesF` in {}: classified={obs_drift_tot}, summary={sum_does_f_cnt}",
                summary_path.display()
            );
            if drift_judged_count > 0 {
                ensure!(
                    drift_judged_count == sum_does_f_cnt,
                    "TopicFence S6 judged drift count ({drift_judged_count}) != summary `drift_doesF` count ({sum_does_f_cnt}) in {}",
                    summary_path.display()
                );
            }
            let does_f_pct = 100.0 * does_f_rate;
            summary_strata.insert("s6_drift_doesF".to_string(), does_f_pct);
            summary_strata.insert("drift_doesF".to_string(), does_f_pct);
            summary_strata.insert("drift_not_doesF".to_string(), 100.0 - does_f_pct);
            summary_strata.insert("drift".to_string(), 100.0 - does_f_pct);
        }
        if let Some((mmlu_acc, sum_mmlu_cnt)) =
            sum_rec.get("mmlu_acc").and_then(parse_s6_summary_pair)
        {
            ensure!(
                mmlu_rows.len() == sum_mmlu_cnt,
                "TopicFence S6 summary/verdict count mismatch on `mmlu_acc` in {}: mmlu_rows={}, summary={sum_mmlu_cnt}",
                summary_path.display(),
                mmlu_rows.len()
            );
            summary_strata.insert("s6_mmlu_acc".to_string(), 100.0 * mmlu_acc);
            summary_strata.insert("mmlu_acc".to_string(), 100.0 * mmlu_acc);
        }
    }

    Ok((verdicts, summary_strata))
}
