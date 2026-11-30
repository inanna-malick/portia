use super::*;

fn discover_subdir_replay_archives(dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let mut seen_paths = std::collections::BTreeSet::new();

    for scan_root in [dir.join("gym_patches"), dir.to_path_buf()] {
        let Ok(entries) = std::fs::read_dir(&scan_root) else {
            continue;
        };
        let mut child_dirs: Vec<(String, PathBuf)> = entries
            .filter_map(Result::ok)
            .filter_map(|e| {
                let p = e.path();
                let name = e.file_name().to_str()?.to_owned();
                if name == "gym_patches" || name == "bundle" || name.starts_with('.') || !p.is_dir()
                {
                    return None;
                }
                Some((name, p))
            })
            .collect();
        child_dirs.sort_by(|a, b| a.0.cmp(&b.0));
        for (entry_name, entry_dir) in child_dirs {
            let cand = entry_dir.join(JJ_REPLAY_ARCHIVE_FILENAME);
            if cand.is_file() && seen_paths.insert(cand.clone()) {
                out.push((entry_name, cand));
            }
        }
    }
    out
}

fn resolve_replay_archive_path_for_attempt(
    explicit_archive: Option<&Path>,
    bundle_dir: Option<&Path>,
    raw_selector: Option<&str>,
    selected_attempt: Option<&ObservedBisectAttempt>,
    attempts: &attempts::BisectAttempts,
) -> Result<PathBuf, TraceCliError> {
    if let Some(arch) = explicit_archive {
        if arch.is_file() {
            return Ok(arch.to_path_buf());
        }
        return Err(TraceCliError::BisectFailed {
            detail: format!("--archive {} does not exist", arch.display()),
        });
    }

    let total_attempts_in_trace = attempts.len();
    let attempts_for_same_task = selected_attempt
        .and_then(ObservedBisectAttempt::effective_task_id)
        .map_or(0, |tid| {
            attempts
                .values()
                .filter(|a| a.attempt_id == tid || a.matches_task_selector(&tid))
                .count()
        });
    if let Some(att) = selected_attempt {
        if let Some(ref rec_arch) = att.recorded_archive_path {
            if rec_arch.is_file() {
                let parent_name = rec_arch
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str());
                let eff_tid = att.effective_task_id();
                let is_unkeyed_shared_task_dir = attempts_for_same_task > 1
                    && parent_name != Some(att.attempt_id.as_str())
                    && eff_tid
                        .as_deref()
                        .is_some_and(|tid| parent_name == Some(tid));
                if is_unkeyed_shared_task_dir {
                    return Err(TraceCliError::BisectFailed {
                        detail: format!(
                            "replay archive {} is keyed only by task_id across {} attempts; cannot verify archive ownership for attempt {:?} (pass --archive <PATH> explicitly)",
                            rec_arch.display(),
                            attempts_for_same_task,
                            att.attempt_id
                        ),
                    });
                }
                if attempts.values().any(|other| {
                    other.attempt_id == att.attempt_id
                        && other.task_id != att.task_id
                        && other.recorded_archive_path.as_ref() == Some(rec_arch)
                }) {
                    return Err(TraceCliError::BisectFailed {
                        detail: format!("replay archive {} is recorded for multiple attempts; pass --archive <PATH> explicitly", rec_arch.display()),
                    });
                }
                return Ok(rec_arch.clone());
            }
        }
    }

    if let Some(dir) = bundle_dir {
        let direct = dir.join(JJ_REPLAY_ARCHIVE_FILENAME);
        let sub_archives = discover_subdir_replay_archives(dir);

        if let Some(att) = selected_attempt {
            let aid = att.attempt_id.as_str();
            // A directory named only for a repeated attempt label cannot identify its task.
            let unique_aid = attempts.values().filter(|a| a.attempt_id == aid).count() == 1;
            let exact_aid: Vec<&(String, PathBuf)> = sub_archives
                .iter()
                .filter(|(n, _)| unique_aid && n == aid)
                .collect();
            if exact_aid.len() == 1 {
                return Ok(exact_aid[0].1.clone());
            }
            if exact_aid.len() > 1 {
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "multiple {JJ_REPLAY_ARCHIVE_FILENAME} archives matched attempt_id {aid:?} under {}; pass --archive <PATH> to disambiguate",
                        dir.display()
                    ),
                });
            }

            if let Some(tid) = att.effective_task_id() {
                if tid != aid {
                    let bare_task_archives: Vec<&(String, PathBuf)> =
                        sub_archives.iter().filter(|(n, _)| n == &tid).collect();
                    let sibling_attempt_archives: Vec<&str> = sub_archives
                        .iter()
                        .filter(|(n, _)| {
                            n != aid
                                && infer_task_id_from_attempt_id(n).as_deref() == Some(tid.as_str())
                        })
                        .map(|(n, _)| n.as_str())
                        .collect();

                    if bare_task_archives.len() == 1 {
                        let (_, matched_path) = bare_task_archives[0];
                        if attempts_for_same_task > 1 || !sibling_attempt_archives.is_empty() {
                            return Err(TraceCliError::BisectFailed {
                                detail: format!(
                                    "only task-keyed archive {} exists while {} attempts exist for task {tid:?}; refusing to pair attempt {aid:?} with a shared task archive (pass --archive <PATH>)",
                                    matched_path.display(),
                                    attempts_for_same_task.max(2)
                                ),
                            });
                        }
                        return Ok(matched_path.clone());
                    }
                    if bare_task_archives.len() > 1 {
                        return Err(TraceCliError::BisectFailed {
                            detail: format!(
                                "multiple task-keyed {JJ_REPLAY_ARCHIVE_FILENAME} archives matched {tid:?} for attempt {aid:?}; pass --archive <PATH>",
                            ),
                        });
                    }
                    if !sibling_attempt_archives.is_empty() {
                        return Err(TraceCliError::BisectFailed {
                            detail: format!(
                                "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} for attempt {aid:?} under {} (only sibling attempt archives exist: {}; refusing to fall back across attempts)",
                                dir.display(),
                                sibling_attempt_archives.join(", ")
                            ),
                        });
                    }
                }
            }

            if sub_archives.is_empty() && direct.is_file() {
                if total_attempts_in_trace <= 1 {
                    return Ok(direct);
                }
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "shared archive {} cannot be paired unambiguously when {total_attempts_in_trace} attempts exist in trace; pass --archive <PATH>",
                        direct.display()
                    ),
                });
            }

            return Err(TraceCliError::BisectFailed {
                detail: format!(
                    "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} for attempt {aid:?} under {} (refusing to fall back to other tasks/attempts)",
                    dir.display()
                ),
            });
        }

        // Archive-only directory (zero SQLite/JSONL attempt records):
        if let Some(sel) = raw_selector {
            let exact: Vec<&(String, PathBuf)> =
                sub_archives.iter().filter(|(n, _)| n == sel).collect();
            if exact.len() == 1 {
                return Ok(exact[0].1.clone());
            }
            if exact.len() > 1 {
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "multiple {JJ_REPLAY_ARCHIVE_FILENAME} archives matched {sel:?} under {}; pass --archive <PATH> to disambiguate",
                        dir.display()
                    ),
                });
            }

            let by_task: Vec<&(String, PathBuf)> = sub_archives
                .iter()
                .filter(|(n, _)| infer_task_id_from_attempt_id(n).as_deref() == Some(sel))
                .collect();
            if by_task.len() > 1 {
                let names: Vec<&str> = by_task.iter().map(|(n, _)| n.as_str()).collect();
                return Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous task_id {sel:?} matched {} replay archives ({}); pass --task <ATTEMPT_ID> or --archive <PATH> to disambiguate",
                        by_task.len(),
                        names.join(", ")
                    ),
                });
            }
            if by_task.len() == 1 {
                return Ok(by_task[0].1.clone());
            }
            if sub_archives.is_empty()
                && direct.is_file()
                && dir.file_name().and_then(|s| s.to_str()) == Some(sel)
            {
                return Ok(direct);
            }
            return Err(TraceCliError::BisectFailed {
                detail: format!(
                    "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} for selector {sel:?} under {}",
                    dir.display()
                ),
            });
        }

        let mut all_archives: Vec<(String, PathBuf)> = Vec::new();
        if direct.is_file() {
            all_archives.push((".".to_string(), direct));
        }
        all_archives.extend(sub_archives);

        return match all_archives.len() {
            0 => Err(TraceCliError::BisectFailed {
                detail: format!(
                    "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} under {} (pass --archive <PATH> or --dir <RUN_DIR>)",
                    dir.display()
                ),
            }),
            1 => Ok(all_archives.into_iter().next().expect("len == 1").1),
            n => {
                let labels: Vec<&str> = all_archives.iter().map(|(k, _)| k.as_str()).collect();
                Err(TraceCliError::BisectFailed {
                    detail: format!(
                        "ambiguous directory {} contains {n} {JJ_REPLAY_ARCHIVE_FILENAME} archives ({}); pass --task <ATTEMPT_ID> or --archive <PATH> to disambiguate",
                        dir.display(),
                        labels.join(", ")
                    ),
                })
            }
        };
    }

    Err(TraceCliError::BisectFailed {
        detail: format!(
            "could not locate {JJ_REPLAY_ARCHIVE_FILENAME} (pass --archive <PATH> or --dir <RUN_DIR>)"
        ),
    })
}

fn fallback_milestones_from_jj_op_log(ws_root: &Path) -> Vec<JjMilestoneNode> {
    list_local_jj_op_log_ids(ws_root)
        .into_iter()
        .enumerate()
        .map(|(idx, op_id)| {
            JjMilestoneNode {
                milestone_index: idx,
                global_step: u32::try_from(idx).unwrap_or(0),
                actor_id: ActorId::root(),
                turn_id: TurnId(u32::try_from(idx).unwrap_or(0)),
                jj_op_id: crate::gym_cmd::RecordedVcsCoordinate::Valid(op_id),
                jj_commit_id: crate::gym_cmd::RecordedVcsCoordinate::Missing,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_trace_bisect_subcommand(
    check_cmd: &str,
    archive: Option<&Path>,
    task: Option<&str>,
    bundle_dir: Option<&Path>,
    sqlite_db: Option<&Path>,
    jsonl: Option<&Path>,
    invert: bool,
) -> Result<String, TraceCliError> {
    if let Some(arch) = archive {
        if !arch.is_file() {
            return Err(TraceCliError::BisectFailed {
                detail: format!("--archive {} does not exist", arch.display()),
            });
        }
    }

    let eff_bundle_dir_owned =
        if bundle_dir.is_none() && sqlite_db.is_none() && jsonl.is_none() && archive.is_none() {
            std::env::current_dir().ok()
        } else {
            bundle_dir.map(Path::to_path_buf)
        };
    let eff_bundle_dir = eff_bundle_dir_owned.as_deref();

    let sources_opt = if eff_bundle_dir.is_some() || sqlite_db.is_some() || jsonl.is_some() {
        TraceDataSources::resolve(eff_bundle_dir, sqlite_db, jsonl).ok()
    } else {
        None
    };

    let selector_owned = task
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let explicit_arch_owned = archive.map(Path::to_path_buf);
    let dir_for_resolve = eff_bundle_dir.map(Path::to_path_buf);
    let check_owned = check_cmd.to_string();

    let payload = run_on_lab_runtime(async move {
        let mut attempts = attempts::BisectAttempts::new();
        let mut open_deck: Option<GymTraceDeck> = None;

        if let Some(ref src) = sources_opt {
            if let Some(ref db_p) = src.sqlite_db {
                let deck = GymTraceDeck::open(None, Some(db_p)).await?;
                if let Some(pool) = deck.sqlite_pool() {
                    let ep_rows = sqlx::query(
                        "SELECT episode_id, task_id FROM exo_episodes ORDER BY rowid ASC",
                    )
                    .fetch_all(pool)
                    .await?;
                    for row in ep_rows {
                        let ep_id: String = row.get(0);
                        let tid: String = row.get(1);
                        let trimmed_ep = ep_id.trim();
                        if trimmed_ep.is_empty() {
                            continue;
                        }
                        let trimmed_tid = tid.trim();
                        let owner = (!trimmed_tid.is_empty()).then(|| trimmed_tid.to_owned());
                        attempts::observe_attempt(&mut attempts, trimmed_ep.to_owned(), owner)
                            .has_sqlite = true;
                    }

                    let turn_ep_rows = sqlx::query(
                        "SELECT DISTINCT episode_id FROM exo_turns ORDER BY episode_id ASC",
                    )
                    .fetch_all(pool)
                    .await?;
                    for row in turn_ep_rows {
                        let ep_id: String = row.get(0);
                        let trimmed_ep = ep_id.trim();
                        if trimmed_ep.is_empty() {
                            continue;
                        }
                        if !attempts.values().any(|a| a.attempt_id == trimmed_ep) {
                            attempts::observe_attempt(&mut attempts, trimmed_ep.to_owned(), None)
                                .has_sqlite = true;
                        }
                    }
                }
                open_deck = Some(deck);
            }

            if !src.jsonl_files.is_empty() {
                collect_jsonl_bisect_attempts(&src.jsonl_files, &mut attempts)
                    .map_err(anyhow::Error::new)?;
            }
        }

        let selected_attempt = select_unique_bisect_attempt(
            &attempts,
            selector_owned.as_deref(),
            explicit_arch_owned.as_deref(),
        )
        .map_err(anyhow::Error::new)?;

        let archive_path = resolve_replay_archive_path_for_attempt(
            explicit_arch_owned.as_deref(),
            dir_for_resolve.as_deref(),
            selector_owned.as_deref(),
            selected_attempt.as_ref(),
            &attempts,
        )
        .map_err(anyhow::Error::new)?;

        let mut turns: Vec<ActorTurnStreamRecord> = Vec::new();
        if let Some(ref att) = selected_attempt {
            if att.has_sqlite {
                if let Some(ref deck) = open_deck {
                    turns = deck.load_episode_turns(&att.attempt_id).await?;
                }
            }
            if turns.is_empty() && !att.packet_turns.is_empty() {
                turns = att.packet_turns.clone();
            }
            if turns.is_empty() && !att.stream_turns.is_empty() {
                turns = att.stream_turns.clone();
            }
        }

        let scratch = tempfile::tempdir()?;
        let offline_ws = scratch.path().join("replay_ws");
        restore_jj_replay_archive(&archive_path, &offline_ws)?;

        let milestones = if turns.is_empty() {
            fallback_milestones_from_jj_op_log(&offline_ws)
        } else {
            extract_jj_milestones_from_turns(&turns)
        };

        let disposable_offline_ws = portia_exo::DisposableSandboxDir::open_existing(&offline_ws)
            .map_err(|detail| anyhow::anyhow!("{detail}"))?;
        let mut sandbox = JjSandbox::init_or_attach(
            InProcessGuestPort::new(disposable_offline_ws),
            WorkspaceLease::default(),
        )
        .await?;

        let outcome = bisect_jj_milestones(&mut sandbox, &milestones, async |sb, _node| {
            let reply = sb
                .exec_active_guest_op(GuestOp::BashCommand(GuestBashRequest {
                    cmd: check_owned.clone(),
                    cwd: ".".to_string(),
                    env: sb.active_wired_env(),
                    timeout_ms: 60_000,
                    turn_index: 0,
                    max_inline_lines: 16,
                    preview_edge_lines: 8,
                }))
                .await?;
            let ok = matches!(
                reply,
                GuestOpReply::CommandDone(out) if out.exit_code == Some(0) && !out.timed_out
            );
            Ok(if invert { !ok } else { ok })
        })
        .await?;

        let (fail_step, actor_s, turn_s, op_s) = match outcome.first_failing_milestone {
            Some(ref m) => (
                m.global_step.to_string(),
                m.actor_id.as_str().to_string(),
                m.turn_id.0.to_string(),
                m.jj_op_id.preview(12),
            ),
            None => (
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
                "-".to_string(),
            ),
        };
        let last_pass_s = outcome
            .last_passing_index
            .map_or_else(|| "-".to_string(), |i| i.to_string());

        Ok(PythonBridgeTablePayload {
            banner: Some(format!(
                "[trace bisect: milestones={} probes={}]",
                milestones.len(),
                outcome.probes_executed
            )),
            columns: vec![
                "milestones".to_string(),
                "probes".to_string(),
                "last_pass".to_string(),
                "fail_step".to_string(),
                "actor".to_string(),
                "turn".to_string(),
                "jj_op".to_string(),
            ],
            rows: vec![vec![
                milestones.len().to_string(),
                outcome.probes_executed.to_string(),
                last_pass_s,
                fail_step,
                actor_s,
                turn_s,
                op_s,
            ]],
            total_rows: 1,
        })
    })
    .map_err(|err| match err.downcast::<TraceCliError>() {
        Ok(typed) => typed,
        Err(other) => TraceCliError::BisectFailed {
            detail: format!("{other:#}"),
        },
    })?;

    Ok(render_compact_markdown_table(&payload, 7))
}
