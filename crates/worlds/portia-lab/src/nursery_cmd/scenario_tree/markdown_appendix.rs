//! Deterministic Markdown data-appendix renderer for [`super::ProceduralTreeSweepReport`]
//! (`portia-lab nursery --out-md <path>` / `--from-report-json <in.json> --out-md <path>`).

use super::{BucketStats, LineageContinuity, ProceduralTreeSweepReport};
use portia_nursery::procedural_sql::{ScenarioLanguage, SchemaArchetype, XHardFlavor};
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn canonicalize_display_model_id(raw: &str) -> String {
    if let Some((_, rest)) = raw.split_once("models--") {
        let head = rest.split('/').next().unwrap_or(rest);
        let replaced = head.replacen("--", "/", 1);
        if !replaced.is_empty() {
            return replaced;
        }
    }
    raw.to_string()
}

fn archived_failure_bucket(reason: &str) -> &'static str {
    if reason.contains("token_budget_exceeded:PlanBody") {
        "Token budget exceeded in PlanBody (2,048 tokens)"
    } else if reason.contains("token_budget_exceeded:ThinkingBody") {
        "Token budget exceeded in ThinkingBody (8,192 tokens)"
    } else if reason.contains("token_budget_exceeded:PayloadBody") {
        "Token budget exceeded in PayloadBody (2,048 tokens)"
    } else if reason.contains("RepeatedTurn") || reason.contains("repeated_turn") {
        "Repeated identical SQL turn without DB state change"
    } else if reason.contains("no diagnostic SELECT witnessed") {
        "Abstained before querying dependent child/target rows"
    } else if reason.contains("zero changed rows") || reason.contains("committed zero Mode::Write")
    {
        "Completed without committing a row-changing DML write"
    } else if reason.contains("post-DML snapshot mismatch") {
        "Committed DML mutated wrong rows/columns vs. shadow SQLite"
    } else if reason.contains("read result mismatch") {
        "SELECT returned wrong rows/columns vs. shadow SQLite"
    } else if reason.contains("did not read required table") {
        "SELECT omitted required joined table (SQLite authorizer)"
    } else if reason.contains("expected terminal mode") {
        "Wrong terminal mode (e.g. Result vs. Abstain/Ask)"
    } else if reason.contains("invalid terminal prose") {
        "Terminal user reply violated bounded wire contract"
    } else {
        "Other SQL / constraint error"
    }
}

fn format_tier_breakdown(stats: &BucketStats) -> String {
    if stats.perfect + stats.cleared != stats.passed {
        return "unrecorded".into();
    }
    format!("`{}` / `{}`", stats.perfect, stats.cleared)
}

fn format_rate(graded: usize, rate: f64) -> String {
    if graded == 0 {
        "unmeasured".into()
    } else {
        format!("`{:.1}%`", rate * 100.0)
    }
}

fn format_happy_colleague(stats: &BucketStats, colleague_recorded: bool) -> String {
    if !colleague_recorded {
        return "unrecorded".into();
    }
    format!(
        "`{} / {}` ({})",
        stats.colleague_satisfied,
        stats.graded_nodes(),
        format_rate(stats.graded_nodes(), stats.colleague_satisfied_rate)
    )
}

fn format_unbroken_survival(stats: &BucketStats, lineage_recorded: bool) -> String {
    if !lineage_recorded {
        return "unrecorded".into();
    }
    format!(
        "`{} / {}` ({})",
        stats.unbroken_passed,
        stats.graded_nodes(),
        format_rate(stats.graded_nodes(), stats.unbroken_pass_rate)
    )
}

fn write_bucket_row(
    out: &mut String,
    label: &str,
    stats: &BucketStats,
    colleague_recorded: bool,
    lineage_recorded: bool,
) {
    let _ = writeln!(
        out,
        "| `{label}` | `{} / {}` | {} | {} | {} | {} | `{}` |",
        stats.passed,
        stats.graded_nodes(),
        format_rate(stats.graded_nodes(), stats.pass_rate),
        format_happy_colleague(stats, colleague_recorded),
        format_tier_breakdown(stats),
        format_unbroken_survival(stats, lineage_recorded),
        stats.ungraded,
    );
}

fn format_flavor_display_label(flavor: XHardFlavor) -> &'static str {
    match flavor {
        XHardFlavor::CursedEnterprise => {
            "X-Hard: Cursed Enterprise (`xhard_cursed_enterprise`)"
        }
        XHardFlavor::MechanicalDungeon => {
            "X-Hard: Mechanical Dungeon (`xhard_mechanical_dungeon`)"
        }
    }
}

fn format_archetype_display_label(archetype: SchemaArchetype) -> &'static str {
    match archetype {
        SchemaArchetype::CanonicalApp => "CanonicalApp (`canonical_app`)",
        SchemaArchetype::NicheSoftwareOps => "NicheSoftwareOps (`niche_software_ops`)",
        SchemaArchetype::WildGuildAndPhysical => {
            "WildGuildAndPhysical (`wild_guild_and_physical`)"
        }
    }
}

fn write_display_bucket_row(
    out: &mut String,
    display_label: &str,
    stats: &BucketStats,
    colleague_recorded: bool,
    lineage_recorded: bool,
) {
    let _ = writeln!(
        out,
        "| {display_label} | `{} / {}` | {} | {} | {} | {} | `{}` |",
        stats.passed,
        stats.graded_nodes(),
        format_rate(stats.graded_nodes(), stats.pass_rate),
        format_happy_colleague(stats, colleague_recorded),
        format_tier_breakdown(stats),
        format_unbroken_survival(stats, lineage_recorded),
        stats.ungraded,
    );
}

#[derive(serde::Deserialize)]
struct ArchivedNode {
    passed: bool,
    unbroken_lineage: Option<bool>,
    failure_reason: Option<String>,
}

pub(crate) fn render_archived_appendix(raw: &str) -> anyhow::Result<String> {
    let report: ProceduralTreeSweepReport<ArchivedNode, serde::de::IgnoredAny> =
        serde_json::from_str(raw)?;
    Ok(report.render_appendix(
        false,
        &report.by_archetype,
        report
            .episodes
            .iter()
            .flat_map(|ep| &ep.nodes)
            .all(|node| node.unbroken_lineage.is_some()),
        None,
        |node| node.passed && node.unbroken_lineage == Some(true),
        |_| false,
        |node| {
            (!node.passed).then(|| {
                archived_failure_bucket(node.failure_reason.as_deref().unwrap_or_default())
                    .to_owned()
            })
        },
    ))
}

impl ProceduralTreeSweepReport {
    /// Render a self-contained GitHub-Flavored Markdown data appendix directly from this sweep report.
    #[must_use]
    pub fn render_markdown_appendix(&self) -> String {
        let mut unbroken_cnt = 0usize;
        let mut live_after_rescue_cnt = 0usize;
        let mut rescued_here_cnt = 0usize;
        let mut conditional_cnt = 0usize;
        // Older v3 reports counted a default archetype for operational rooms.
        // Compute the classic-only table from the typed receipts, including mixed sweeps.
        let mut archetypes = BTreeMap::<SchemaArchetype, BucketStats>::new();
        for node in self.episodes.iter().flat_map(|ep| &ep.nodes) {
            if let Some(archetype) = node.classic_archetype() {
                archetypes
                    .entry(archetype)
                    .or_default()
                    .record_receipt(node, node.is_colleague_satisfied());
            }
            match node.lineage {
                LineageContinuity::Unbroken => unbroken_cnt += 1,
                LineageContinuity::LiveAfterAncestorRescue | LineageContinuity::BrokenAncestor => {
                    live_after_rescue_cnt += 1;
                }
                LineageContinuity::CheckpointRescued => rescued_here_cnt += 1,
                LineageContinuity::ConditionalAfterRejectedAsk => conditional_cnt += 1,
            }
        }
        self.render_appendix(
            true,
            &archetypes,
            true,
            Some((unbroken_cnt, live_after_rescue_cnt, rescued_here_cnt, conditional_cnt)),
            |node| node.verdict.is_pass() && node.lineage.unbroken(),
            |node| node.is_colleague_satisfied(),
            |node| {
                use portia_nursery::procedural_sql::{NodeEvalVerdict, OracleFailure};
                match &node.verdict {
                    NodeEvalVerdict::Failed {
                        failure: OracleFailure::Aborted(_),
                    } => Some("Worker aborted during a turn".into()),
                    NodeEvalVerdict::Failed {
                        failure: OracleFailure::Evaluation(_),
                    } => Some("Oracle execution failed".into()),
                    NodeEvalVerdict::Failed {
                        failure: OracleFailure::WrongTerminalMode { .. },
                    } => Some("Unexpected terminal mode".into()),
                    NodeEvalVerdict::Failed { failure } => Some(failure.to_string()),
                    NodeEvalVerdict::Perfect
                    | NodeEvalVerdict::Cleared { .. }
                    | NodeEvalVerdict::NeedsReview | NodeEvalVerdict::Ungraded { .. } => None,
                }
            },
        )
    }
}

impl<N, F> ProceduralTreeSweepReport<N, F> {
    #[allow(clippy::too_many_arguments)]
    fn render_appendix(
        &self,
        colleague_recorded: bool,
        archetypes: &BTreeMap<SchemaArchetype, BucketStats>,
        lineage_recorded: bool,
        lineage_counts: Option<(usize, usize, usize, usize)>,
        passed_unbroken: impl Fn(&N) -> bool,
        colleague_happy: impl Fn(&N) -> bool,
        failure_bucket: impl Fn(&N) -> Option<String>,
    ) -> String {
        let model_display = canonicalize_display_model_id(&self.model_id);
        let mut out = String::with_capacity(8192);

        if self.self_check {
            let _ = writeln!(out, "# SQL nursery reference replay");
            let _ = writeln!(out, "\nThese results measure the authored SQL trajectories and their graders on SQLite. The reference supplied every action.");
        } else {
            let _ = writeln!(out, "# `{model_display}` — Procedural SQL Scenario-Tree Evaluation Data");
        }
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "> Machine-generated directly by `portia-lab nursery` (`WorldPartition::HeldOutEval`). Back to **[`README.md`](../../README.md)**."
        );
        let _ = writeln!(out);

        // 1. Run provenance & parameters
        let _ = writeln!(out, "## 1. Run Provenance & Configuration");
        let _ = writeln!(out);
        let _ = writeln!(out, "| Parameter | Value |");
        let _ = writeln!(out, "| :--- | :--- |");
        if !self.self_check {
            let _ = writeln!(out, "| **Model Checkpoint** | `{model_display}` |");
            if let Some(ref sha) = self.cartridge_sha256 {
                let _ = writeln!(out, "| **Cartridge SHA-256** | `{sha}` |");
            } else {
                let _ = writeln!(
                    out,
                    "| **Cartridge** | `{}` |",
                    self.cartridge_path.as_deref().unwrap_or("none (Base W_0)")
                );
            }
        }
        if let Some(identity) = &self.bank_identity {
            let _ = writeln!(out, "| **Bank SHA-256** | `{}` |", identity.bank_content_sha256);
            let shape = identity.source_tree_shape();
            let _ = writeln!(out, "| **Maximum children per parent in source bank** | `{}` |", shape.max_children_per_parent);
            let _ = writeln!(out, "| **Depth levels in source bank** | `{}` |", shape.depth_levels);
        }
        let happy_col_header = if self.self_check {
            "Reference responses accepted %"
        } else if self.channel.is_subagent() {
            "Fully Happy Parent Agent %"
        } else {
            "Fully Happy Colleague %"
        };
        if self.channel.is_subagent() {
            let _ = writeln!(
                out,
                "| **Interaction Channel (`--channel`)** | `{}` |",
                self.channel.cli_slug()
            );
        }
        if let Some(ref act) = self.act_filter {
            let _ = writeln!(out, "| **Roguelite Act Suite (`--act`)** | `{act}` |");
        }
        if let Some(ref rw) = self.rewriter_model {
            let _ = writeln!(out, "| **Intent Rewriter** | `{rw}` |");
        }
        let _ = writeln!(out, "| **Deterministic Eval Seed** | `{}` |", self.seed);
        let _ = writeln!(
            out,
            "| **Episodes evaluated** | `{}` |",
            self.total_episodes
        );
        let _ = writeln!(
            out,
            "| **Configured branch factor** | `{}` |",
            self.branch_factor
        );
        let _ = writeln!(out, "| **Configured maximum depth** | `{}` |", self.max_depth);
        let _ = writeln!(
            out,
            "| **Beam Width** | `{}` |",
            self.beam_width
                .map_or_else(|| "unbounded".to_string(), |bw| bw.to_string())
        );
        let _ = writeln!(out, "| **Worker Pool (`--jobs`)** | `{}` |", self.jobs);
        let _ = writeln!(out, "| **Wall-Clock Elapsed** | `{} s` |", self.elapsed_sec);
        let _ = writeln!(out);

        if self.overall.flagged_spec_defects > 0 || self.overall.needs_review > 0 {
            let _ = writeln!(out, "Confirmed spec defects in {} scored rooms. {} rooms await review.\n",
                self.overall.flagged_spec_defects, self.overall.needs_review);
        }
        // 2. Overall & by-depth summary
        let _ = writeln!(out, "## 2. Overall & By-Depth Pass Rate");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Tree Slice | Passed / explored rooms | Passed / graded | Graded pass % | {happy_col_header} | Perfect (S-Rank) / Cleared | Unbroken Run | Ungraded |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |");
        let _ = writeln!(
            out,
            "| **Overall (`HeldOutEval`)** | **{}** | **`{} / {}`** | **{}** | **{}** | {} | **{}** | `{}` |",
            self.overall.explored_completion().passed_of_available(),
            self.overall.passed,
            self.overall.graded_nodes(),
            format_rate(self.overall.graded_nodes(), self.overall.pass_rate),
            format_happy_colleague(&self.overall, colleague_recorded),
            format_tier_breakdown(&self.overall),
            format_unbroken_survival(&self.overall, lineage_recorded),
            self.overall.ungraded,
        );
        for (&depth, stats) in &self.by_depth {
            let role = if depth == 0 {
                "cold-start root tasks"
            } else {
                "warm multi-turn follow-up wave"
            };
            let _ = writeln!(
                out,
                "| `depth = {depth}` ({role}) | {} | `{} / {}` | {} | {} | {} | {} | `{}` |",
                stats.explored_completion().passed_of_available(),
                stats.passed,
                stats.graded_nodes(),
                format_rate(stats.graded_nodes(), stats.pass_rate),
                format_happy_colleague(stats, colleague_recorded),
                format_tier_breakdown(stats),
                format_unbroken_survival(stats, lineage_recorded),
                stats.ungraded,
            );
        }
        let _ = writeln!(out);

        if let Some((unbroken_cnt, live_after_rescue_cnt, rescued_here_cnt, conditional_cnt)) = lineage_counts {
            let _ = writeln!(out, "| Lineage Entry Continuity | Explored Rooms |");
            let _ = writeln!(out, "| :--- | :---: |");
            let continuity = if self.self_check { "reference history from root" } else { "live KV from root" };
            let _ = writeln!(out, "| `unbroken` ({continuity}) | `{unbroken_cnt}` |");
            if conditional_cnt > 0 { let _ = writeln!(out, "| `conditional_after_rejected_ask` (inherited the recorded answer) | `{conditional_cnt}` |"); }
            let _ = writeln!(out, "| `live_after_ancestor_rescue` (parent continued after rescue) | `{live_after_rescue_cnt}` |");
            let _ = writeln!(
                out,
                "| `checkpoint_rescued` (replayed ancestor reference history) | `{rescued_here_cnt}` |"
            );
            let _ = writeln!(out);
        }

        if let Some(scores) = &self.structural_scores {
            if let Some(portfolios) = &scores.operational {
                let _ = writeln!(out, "### Operational portfolios\n");
                let _ = writeln!(out, "| Portfolio | Family | Rooms passed / available | Rooms passed / graded | Complete unbroken worlds / available | Unbroken worlds passed / graded | Pending rooms |");
                let _ = writeln!(out, "| --- | --- | ---: | ---: | ---: | ---: | ---: |");
                let cohorts = [("Standard", &portfolios.standard), ("Development", &portfolios.development), ("Calibration", &portfolios.calibration), ("External transfer", &portfolios.transfer)];
                for (label, portfolio) in cohorts.into_iter().filter_map(|(k,v)| v.as_ref().map(|v| (k.to_owned(),v)))
                    .chain(portfolios.controls.iter().map(|(k,v)| (format!("Control ({k:?})"),v))) {
                    for (family, count) in std::iter::once(("All", &portfolio.total)).chain(portfolio.by_family.iter().map(|(k,v)| (k.slug(),v))) {
                        let worlds = &count.unbroken_worlds;
                        let rooms = &count.rooms;
                        let _ = writeln!(out, "| {label} | {family} | {} | {} / {} | {} | {} / {} | {} |",
                            rooms.passed_of_available(), rooms.passed, rooms.fully_observed, worlds.passed_of_available(), worlds.passed, worlds.fully_observed, count.needs_review);
                    }
                }
                let _ = writeln!(out);
            }

            let _ = writeln!(
                out,
                "| Unbroken paths | Passed / fully observed | Fully observed / available |"
            );
            let _ = writeln!(out, "| :--- | :---: | :---: |");
            for (label, score) in [
                (
                    "Root-to-Leaf Completed Runs",
                    &scores.root_to_leaf_completed_runs,
                ),
                (
                    "Matched Cluster Counterfactual Pairs Cleared",
                    &scores.matched_cluster_pairs_cleared,
                ),
            ] {
                let passed = if score.fully_observed == 0 {
                    "unmeasured".to_owned()
                } else {
                    format!("{} / {}", score.passed, score.fully_observed)
                };
                let _ = writeln!(
                    out,
                    "| {label} | {passed} | {} / {} |",
                    score.fully_observed, score.available
                );
            }
            let _ = writeln!(out);
        }

        // 3. By task kind (sorted descending by pass rate, then descending node count)
        let _ = writeln!(out, "## 3. Breakdown by Task Kind");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Task Kind | Passed / Graded | Graded pass % | {happy_col_header} | Perfect (S-Rank) / Cleared | Unbroken Run | Ungraded |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
        let mut tasks: Vec<(&String, &BucketStats)> = self.by_task_kind.iter().collect();
        tasks.sort_by(|a, b| {
            b.1.pass_rate
                .partial_cmp(&a.1.pass_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.nodes.cmp(&a.1.nodes))
                .then_with(|| a.0.cmp(b.0))
        });
        for (kind, stats) in tasks {
            write_bucket_row(&mut out, kind, stats, colleague_recorded, lineage_recorded);
        }
        let _ = writeln!(out);

        let mut next_sec = 4usize;

        // Optional: By Roguelite Act (`Early Game | Main Game | X-Hard`)
        if !self.by_act.is_empty() {
            let _ = writeln!(
                out,
                "## {next_sec}. By Roguelite Act (`Early Game | Main Game | X-Hard`)"
            );
            next_sec += 1;
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Roguelite Act | Passed / Graded | Graded pass % | {happy_col_header} | Perfect (S-Rank) / Cleared | Unbroken Run | Ungraded |"
            );
            let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
            for (&tier, stats) in &self.by_act {
                write_display_bucket_row(
                    &mut out,
                    tier.display_label(),
                    stats,
                    colleague_recorded,
                    lineage_recorded,
                );
            }
            for (&flavor, stats) in &self.by_act_flavor {
                write_display_bucket_row(
                    &mut out,
                    format_flavor_display_label(flavor),
                    stats,
                    colleague_recorded,
                    lineage_recorded,
                );
            }
            let _ = writeln!(out);
        }

        if !self.by_difficulty_tier.is_empty() {
            let _ = writeln!(out, "## {next_sec}. By Difficulty Tier (easy / medium / hard / xhard)\n");
            next_sec += 1;
            let _ = writeln!(out, "| Tier | Nodes | Passed | Graded pass % | {happy_col_header} | Unbroken | Ungraded |");
            let _ = writeln!(out, "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |");
            for tier in portia_nursery::EvalDifficultyTier::ALL {
                if let Some(stats) = self.by_difficulty_tier.get(tier.slug()) {
                    let _ = writeln!(out, "| {} | {} | {} | {} | {} | {} | {} |", tier.slug(),
                        stats.nodes, stats.passed, format_rate(stats.graded_nodes(), stats.pass_rate),
                        format_happy_colleague(stats, colleague_recorded),
                        format_unbroken_survival(stats, lineage_recorded), stats.ungraded);
                }
            }
            let _ = writeln!(out);
        }

        // Optional: By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)
        if !archetypes.is_empty() {
            let _ = writeln!(
                out,
                "## {next_sec}. By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)"
            );
            next_sec += 1;
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Schema Archetype | Passed / Graded | Graded pass % | {happy_col_header} | Perfect (S-Rank) / Cleared | Unbroken Run | Ungraded |"
            );
            let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
            for (&arch, stats) in archetypes {
                write_display_bucket_row(
                    &mut out,
                    format_archetype_display_label(arch),
                    stats,
                    colleague_recorded,
                    lineage_recorded,
                );
            }
            let _ = writeln!(out);
        }

        // By schema stress trait
        let _ = writeln!(
            out,
            "## {next_sec}. Breakdown by Physical Schema Trait"
        );
        next_sec += 1;
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Physical schema trait | Passed / Graded | Graded pass % | {happy_col_header} | Perfect (S-Rank) / Cleared | Unbroken Run | Ungraded |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
        let mut traits: Vec<(&String, &BucketStats)> = self.by_schema_trait.iter().collect();
        traits.sort_by(|a, b| {
            b.1.pass_rate
                .partial_cmp(&a.1.pass_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        for (trait_slug, stats) in traits {
            write_bucket_row(
                &mut out,
                trait_slug,
                stats,
                colleague_recorded,
                lineage_recorded,
            );
        }
        let _ = writeln!(out);

        // By language
        let _ = writeln!(out, "## {next_sec}. Breakdown by Prompt Language");
        next_sec += 1;
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Language | Passed / Graded | Graded pass % | {happy_col_header} | Perfect (S-Rank) / Cleared | Unbroken Run | Ungraded |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |");
        let mut langs: Vec<(&ScenarioLanguage, &BucketStats)> = self.by_language.iter().collect();
        langs.sort_by(|a, b| {
            b.1.pass_rate
                .partial_cmp(&a.1.pass_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.nodes.cmp(&a.1.nodes))
                .then_with(|| a.0.iso_code().cmp(b.0.iso_code()))
        });
        for (lang, stats) in langs {
            write_bucket_row(
                &mut out,
                lang.iso_code(),
                stats,
                colleague_recorded,
                lineage_recorded,
            );
        }
        let _ = writeln!(out);

        // Per-episode world breakdown
        let _ = writeln!(out, "## {next_sec}. Per-World Episode Breakdown");
        next_sec += 1;
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Episode | Domain | Tables × Cols | Passed / Graded | Graded pass % | {happy_col_header} | Unbroken Run | Ungraded |"
        );
        let _ = writeln!(
            out,
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
        );
        for ep in &self.episodes {
            let graded = ep.explored_nodes.saturating_sub(ep.ungraded_nodes);
            let denom = graded.max(1) as f64;
            let rate = format_rate(graded, ep.passed_nodes as f64 / denom);
            let ep_happy = ep.nodes.iter().filter(|node| colleague_happy(node)).count();
            let happy_col = if colleague_recorded {
                format!(
                    "`{ep_happy} / {graded}` ({})",
                    format_rate(graded, ep_happy as f64 / denom)
                )
            } else {
                "unrecorded".into()
            };
            let ep_unbroken = ep.nodes.iter().filter(|node| passed_unbroken(node)).count();
            let unbroken_rate = format_rate(graded, ep_unbroken as f64 / denom);
            let survival = if lineage_recorded {
                format!("`{ep_unbroken} / {graded}` ({unbroken_rate})")
            } else {
                "unrecorded".into()
            };
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{} × {}` | `{} / {}` | {rate} | {happy_col} | {survival} | `{}` |",
                ep.episode_index,
                ep.domain_slug,
                ep.table_count,
                ep.columns_per_table,
                ep.passed_nodes,
                graded,
                ep.ungraded_nodes,
            );
        }
        let _ = writeln!(out);

        // Failure mode summary across failed nodes
        let mut fail_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_failed = 0usize;
        for ep in &self.episodes {
            for node in &ep.nodes {
                if let Some(bucket) = failure_bucket(node) {
                    total_failed += 1;
                    *fail_counts.entry(bucket).or_insert(0) += 1;
                }
            }
        }
        let _ = writeln!(
            out,
            "## {next_sec}. Failure Mode Breakdown (`{total_failed}` Failed Nodes)"
        );
        let _ = writeln!(out);
        if total_failed == 0 {
            let _ = writeln!(out, "Zero failed nodes in this sweep.");
        } else {
            let _ = writeln!(out, "| Failure Category | Count | Share of Failures |");
            let _ = writeln!(out, "| :--- | :---: | :---: |");
            let mut sorted_fails: Vec<(String, usize)> = fail_counts.into_iter().collect();
            sorted_fails.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (cat, cnt) in sorted_fails {
                let pct = 100.0 * (cnt as f64) / (total_failed as f64);
                let _ = writeln!(out, "| {cat} | `{cnt}` | `{pct:.1}%` |");
            }
        }

        out
    }
}
