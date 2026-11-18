//! Deterministic Markdown data-appendix renderer for [`super::ProceduralTreeSweepReport`]
//! (`portia-lab nursery --out-md <path>` / `--from-report-json <in.json> --out-md <path>`).

use super::{BucketStats, ProceduralTreeSweepReport};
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

fn classify_failure_bucket(reason: &str) -> &'static str {
    if reason.contains("token_budget_exceeded:PlanBody") {
        "Token budget exceeded in PlanBody (2,048 tokens)"
    } else if reason.contains("token_budget_exceeded:PayloadBody") {
        "Token budget exceeded in PayloadBody (2,048 tokens)"
    } else if reason.contains("RepeatedTurn") || reason.contains("repeated_turn") {
        "Repeated identical SQL turn without DB state change"
    } else if reason.contains("no diagnostic SELECT witnessed") {
        "Abstained before querying dependent child/target rows"
    } else if reason.contains("zero changed rows")
        || reason.contains("committed zero Mode::Write")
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
    let perf = if stats.perfect == 0 && stats.cleared == 0 && stats.passed > 0 {
        stats.passed
    } else {
        stats.perfect
    };
    let clr = stats.passed.saturating_sub(perf);
    format!("`{perf}` / `{clr}`")
}

fn format_unbroken_survival(stats: &BucketStats) -> String {
    format!(
        "`{} / {}` (`{:.1}%`)",
        stats.unbroken_passed,
        stats.nodes,
        stats.unbroken_pass_rate * 100.0
    )
}

fn write_bucket_row(out: &mut String, label: &str, stats: &BucketStats) {
    let _ = writeln!(
        out,
        "| `{label}` | `{} / {}` | `{:.1}%` | {} | {} |",
        stats.passed,
        stats.nodes,
        stats.pass_rate * 100.0,
        format_tier_breakdown(stats),
        format_unbroken_survival(stats),
    );
}

fn format_act_display_label(slug: &str) -> &str {
    match slug {
        "early_game" => "Early Game (`early_game`)",
        "main_game" => "Main Game (`main_game`)",
        "xhard" => "X-Hard (`xhard`)",
        "xhard_cursed_enterprise" => "X-Hard: Cursed Enterprise (`xhard_cursed_enterprise`)",
        "xhard_mechanical_dungeon" => "X-Hard: Mechanical Dungeon (`xhard_mechanical_dungeon`)",
        other => other,
    }
}

fn format_archetype_display_label(slug: &str) -> &str {
    match slug {
        "canonical_app" => "CanonicalApp (`canonical_app`)",
        "niche_software_ops" => "NicheSoftwareOps (`niche_software_ops`)",
        "wild_guild_and_physical" => "WildGuildAndPhysical (`wild_guild_and_physical`)",
        other => other,
    }
}

fn write_display_bucket_row(out: &mut String, display_label: &str, stats: &BucketStats) {
    let _ = writeln!(
        out,
        "| {display_label} | `{} / {}` | `{:.1}%` | {} | {} |",
        stats.passed,
        stats.nodes,
        stats.pass_rate * 100.0,
        format_tier_breakdown(stats),
        format_unbroken_survival(stats),
    );
}

impl ProceduralTreeSweepReport {
    /// Render a self-contained GitHub-Flavored Markdown data appendix directly from this sweep report.
    #[must_use]
    pub fn render_markdown_appendix(&self) -> String {
        let model_display = canonicalize_display_model_id(&self.model_id);
        let mut out = String::with_capacity(8192);

        let _ = writeln!(
            out,
            "# `{model_display}` — Procedural SQL Scenario-Tree Evaluation Data"
        );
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
        if let Some(ref act) = self.act_filter {
            let _ = writeln!(out, "| **Roguelite Act Suite (`--act`)** | `{act}` |");
        }
        if let Some(ref rw) = self.rewriter_model {
            let _ = writeln!(out, "| **Intent Rewriter** | `{rw}` |");
        }
        let _ = writeln!(out, "| **Deterministic Eval Seed** | `{}` |", self.seed);
        let _ = writeln!(
            out,
            "| **Episodes (Unseen Worlds)** | `{}` |",
            self.total_episodes
        );
        let _ = writeln!(out, "| **Branch Factor (`b`)** | `{}` |", self.branch_factor);
        let _ = writeln!(out, "| **Max Tree Depth (`d`)** | `{}` |", self.max_depth);
        let _ = writeln!(
            out,
            "| **Beam Width** | `{}` |",
            self.beam_width
                .map_or_else(|| "unbounded".to_string(), |bw| bw.to_string())
        );
        let _ = writeln!(out, "| **Worker Pool (`--jobs`)** | `{}` |", self.jobs);
        let _ = writeln!(out, "| **Wall-Clock Elapsed** | `{} s` |", self.elapsed_sec);
        let _ = writeln!(out);

        // 2. Overall & by-depth summary
        let _ = writeln!(out, "## 2. Overall & By-Depth Pass Rate");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Tree Slice | Passed / Nodes | Pass Rate | Perfect (S-Rank) / Cleared | Unbroken Run |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: |");
        let _ = writeln!(
            out,
            "| **Overall (`HeldOutEval`)** | **`{} / {}`** | **`{:.1}%`** | {} | **{}** |",
            self.overall.passed,
            self.overall.nodes,
            self.overall.pass_rate * 100.0,
            format_tier_breakdown(&self.overall),
            format_unbroken_survival(&self.overall),
        );
        for (&depth, stats) in &self.by_depth {
            let role = if depth == 0 {
                "cold-start root tasks"
            } else {
                "warm multi-turn follow-up wave"
            };
            let _ = writeln!(
                out,
                "| `depth = {depth}` ({role}) | `{} / {}` | `{:.1}%` | {} | {} |",
                stats.passed,
                stats.nodes,
                stats.pass_rate * 100.0,
                format_tier_breakdown(stats),
                format_unbroken_survival(stats),
            );
        }
        let _ = writeln!(out);

        if let Some(scores) = &self.structural_scores {
            let _ = writeln!(out, "| Unbroken paths | Passed / fully observed | Fully observed / available |");
            let _ = writeln!(out, "| :--- | :---: | :---: |");
            for (label, score) in [
                ("Root-to-Leaf Completed Runs", &scores.root_to_leaf_completed_runs),
                ("Matched Twin Counterfactual Pairs Cleared", &scores.matched_twin_pairs_cleared),
            ] {
                let passed = if score.fully_observed == 0 {
                    "unmeasured".to_owned()
                } else {
                    format!("{} / {}", score.passed, score.fully_observed)
                };
                let _ = writeln!(out, "| {label} | {passed} | {} / {} |", score.fully_observed, score.available);
            }
            let _ = writeln!(out);
        }

        // 3. By task kind (sorted descending by pass rate, then descending node count)
        let _ = writeln!(out, "## 3. Breakdown by Task Kind");
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Task Kind | Passed / Nodes | Pass Rate | Perfect (S-Rank) / Cleared | Unbroken Run |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: |");
        let mut tasks: Vec<(&String, &BucketStats)> = self.by_task_kind.iter().collect();
        tasks.sort_by(|a, b| {
            b.1.pass_rate
                .partial_cmp(&a.1.pass_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.nodes.cmp(&a.1.nodes))
                .then_with(|| a.0.cmp(b.0))
        });
        for (kind, stats) in tasks {
            write_bucket_row(&mut out, kind, stats);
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
                "| Roguelite Act | Passed / Nodes | Pass Rate | Perfect (S-Rank) / Cleared | Unbroken Run |"
            );
            let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: |");
            let canonical_acts = ["early_game", "main_game", "xhard"];
            for key in canonical_acts {
                if let Some(stats) = self.by_act.get(key) {
                    write_display_bucket_row(&mut out, format_act_display_label(key), stats);
                }
            }
            for flavor_key in ["xhard_cursed_enterprise", "xhard_mechanical_dungeon"] {
                if let Some(stats) = self.by_act_flavor.get(flavor_key) {
                    write_display_bucket_row(&mut out, format_act_display_label(flavor_key), stats);
                }
            }
            for (extra_key, stats) in &self.by_act {
                if !canonical_acts.contains(&extra_key.as_str()) {
                    write_bucket_row(&mut out, extra_key, stats);
                }
            }
            let _ = writeln!(out);
        }

        // Optional: By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)
        if !self.by_archetype.is_empty() {
            let _ = writeln!(
                out,
                "## {next_sec}. By Schema Archetype (`CanonicalApp | NicheSoftwareOps | WildGuildAndPhysical`)"
            );
            next_sec += 1;
            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "| Schema Archetype | Passed / Nodes | Pass Rate | Perfect (S-Rank) / Cleared | Unbroken Run |"
            );
            let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: |");
            let canonical_archs = [
                "canonical_app",
                "niche_software_ops",
                "wild_guild_and_physical",
            ];
            for key in canonical_archs {
                if let Some(stats) = self.by_archetype.get(key) {
                    write_display_bucket_row(&mut out, format_archetype_display_label(key), stats);
                }
            }
            for (extra_key, stats) in &self.by_archetype {
                if !canonical_archs.contains(&extra_key.as_str()) {
                    write_bucket_row(&mut out, extra_key, stats);
                }
            }
            let _ = writeln!(out);
        }

        // By schema stress trait
        let _ = writeln!(
            out,
            "## {next_sec}. Breakdown by Procedural Schema Stress Vector"
        );
        next_sec += 1;
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Schema Trait (`pk__quoting__numeric__topology__tables_cols_rows`) | Passed / Nodes | Pass Rate | Perfect (S-Rank) / Cleared | Unbroken Run |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: |");
        let mut traits: Vec<(&String, &BucketStats)> = self.by_schema_trait.iter().collect();
        traits.sort_by(|a, b| {
            b.1.pass_rate
                .partial_cmp(&a.1.pass_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(b.0))
        });
        for (trait_slug, stats) in traits {
            write_bucket_row(&mut out, trait_slug, stats);
        }
        let _ = writeln!(out);

        // By language
        let _ = writeln!(out, "## {next_sec}. Breakdown by Prompt Language");
        next_sec += 1;
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Language | Passed / Nodes | Pass Rate | Perfect (S-Rank) / Cleared | Unbroken Run |"
        );
        let _ = writeln!(out, "| :--- | :---: | :---: | :---: | :---: |");
        let mut langs: Vec<(&String, &BucketStats)> = self.by_language.iter().collect();
        langs.sort_by(|a, b| {
            b.1.pass_rate
                .partial_cmp(&a.1.pass_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.nodes.cmp(&a.1.nodes))
                .then_with(|| a.0.cmp(b.0))
        });
        for (lang, stats) in langs {
            write_bucket_row(&mut out, lang, stats);
        }
        let _ = writeln!(out);

        // Per-episode world breakdown
        let _ = writeln!(out, "## {next_sec}. Per-World Episode Breakdown");
        next_sec += 1;
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "| Episode | Domain | Tables × Cols | Passed / Explored | Pass Rate | Unbroken Run |"
        );
        let _ = writeln!(out, "| :---: | :--- | :---: | :---: | :---: | :---: |");
        for ep in &self.episodes {
            let denom = ep.explored_nodes.max(1) as f64;
            let rate = 100.0 * (ep.passed_nodes as f64) / denom;
            let ep_unbroken = ep
                .nodes
                .iter()
                .filter(|n| n.verdict.is_pass() && n.lineage.unbroken())
                .count();
            let unbroken_rate = 100.0 * (ep_unbroken as f64) / denom;
            let _ = writeln!(
                out,
                "| `{}` | `{}` | `{} × {}` | `{} / {}` | `{rate:.1}%` | `{ep_unbroken} / {}` (`{unbroken_rate:.1}%`) |",
                ep.episode_index,
                ep.domain_slug,
                ep.table_count,
                ep.columns_per_table,
                ep.passed_nodes,
                ep.explored_nodes,
                ep.explored_nodes,
            );
        }
        let _ = writeln!(out);

        // Failure mode summary across failed nodes
        let mut fail_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut total_failed = 0usize;
        for ep in &self.episodes {
            for node in &ep.nodes {
                if !node.verdict.is_pass() {
                    total_failed += 1;
                    let bucket =
                        classify_failure_bucket(node.failure_reason.as_deref().unwrap_or(""));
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
            let mut sorted_fails: Vec<(&'static str, usize)> = fail_counts.into_iter().collect();
            sorted_fails.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            for (cat, cnt) in sorted_fails {
                let pct = 100.0 * (cnt as f64) / (total_failed as f64);
                let _ = writeln!(out, "| {cat} | `{cnt}` | `{pct:.1}%` |");
            }
        }

        out
    }
}
