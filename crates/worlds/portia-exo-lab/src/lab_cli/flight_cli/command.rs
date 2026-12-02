use super::*;

/// Subcommands under `portia-lab flight` (`Interactive Surgical Microscope`).
#[derive(Subcommand, Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FlightSubcommand {
    /// Launch a containerized `DeepSWE` or local-workspace surgical flight, streaming live `D1`
    /// bundle rows + `turns_stream.jsonl` and pausing warm when a breakpoint trips.
    Start {
        /// Flight session directory (`<DIR>/flight_state.json`, `bundle/`, `turns_stream.jsonl`, `flight_ekg.png`).
        #[arg(long)]
        run_dir: PathBuf,
        /// Optional custom flight identifier (defaults to `--run-dir` basename or `<task_id>`).
        #[arg(long)]
        flight_id: Option<String>,
        /// Pre-imported `DeepSweTaskManifest` JSON path (for containerized `DeepSWE` flights).
        #[arg(long)]
        manifest_json: Option<PathBuf>,
        /// Target `DeepSWE` task ID inside `--manifest-json`.
        #[arg(long)]
        task_id: Option<String>,
        /// Optional `DeepSWE` tasks directory for Episode-0 preflight & verifier images.
        #[arg(long)]
        deepswe_tasks_dir: Option<PathBuf>,
        /// Local `git` or `jj` source checkout/worktree cloned into an isolated standalone `<run_dir>/workspace` sandbox.
        #[arg(long)]
        workspace: Option<PathBuf>,
        /// Optional explicit Git base revision (`SHA` or ref) for resetting the isolated sandbox (`HEAD` when omitted).
        #[arg(long)]
        base_rev: Option<String>,
        /// Task prompt markdown when launching over `--workspace`.
        #[arg(long)]
        prompt: Option<String>,
        /// Optional workspace-local test command (`0` held-out `test.patch` peeking!) for `--workspace` / `deflate`.
        #[arg(long)]
        test_cmd: Option<String>,
        /// Optional explicit `D1` experiment arm (`stock`, `sham`, `patch`, `exomonad`).
        #[arg(long)]
        arm: Option<String>,
        /// Hardware resource preset (`h200`, `a100`, `workstation`, `test`).
        #[arg(long, default_value = "h200")]
        profile: String,
        /// Periodic checkpoint cadence (`0` disables periodic pause; default `1000` = anomaly-only).
        #[arg(long, default_value_t = 1000)]
        pause_every: u32,
        /// Comma-separated anomaly breakpoints (`rut`, `clause-drop`, `truncated`, `verified-diff`, `all`, `none`).
        #[arg(long, default_value = "rut,clause-drop,truncated")]
        break_on: String,
        /// Optional turn count cap for this initial slice (`0` boots and pauses immediately before Turn 0).
        #[arg(long)]
        steps: Option<u32>,
        /// Keep warm Docker container, `/tmp/exo_ctl` `jj` workspaces, and GPU `kv_slot`s intact on pause/completion.
        #[arg(long, default_value_t = true)]
        keep_warm: bool,
        /// Explicitly unseal `Blind-83` holdout tasks when launching a single-task `DeepSWE` flight.
        #[arg(long)]
        unseal_blind_83: bool,
        /// Catastrophic hard turn ceiling across actors.
        #[arg(long, default_value_t = 120)]
        max_turns: u32,
        /// Target model checkpoint identifier.
        #[arg(long, default_value = "thinkingmachines/Inkling-2-Mini")]
        model: String,
        /// Optional compiled cartridge path (`none` selects unpatched base).
        #[arg(long)]
        cartridge: Option<PathBuf>,
        /// Optional `inkling_skeleton.safetensors` path for exact `model.norm.weight` + `30 * tanh(z/30)` Coda/DLA lenses.
        #[arg(long)]
        skeleton: Option<PathBuf>,
        /// Resident HTTP GPU worker URL (e.g. `http://127.0.0.1:18880`).
        #[arg(long)]
        worker_url: Option<String>,
        /// Custom stdio worker launch command.
        #[arg(long)]
        worker_cmd: Option<String>,
        /// Explicit HuggingFace `tokenizer.json` path.
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
        /// `tml_v0` reasoning effort preset (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `[0.0, 1.0)`).
        #[arg(long, default_value = "xhigh")]
        effort: String,
        /// Select the declaration, grammar and payload codec for this run.
        #[arg(long, default_value = "legacy-json")]
        wire_profile: portia_core::exo::ExoWireProfile,
        /// Choose how deliberation ends when it uses its token budget.
        #[arg(long, default_value = "force-close-at-budget")]
        thinking_budget_policy: portia_core::ThinkingBudgetPolicy,
        /// Base deterministic RNG seed.
        #[arg(long, default_value_t = DEFAULT_VAULT_SPLIT_SEED)]
        seed: u64,
    },
    /// Resume a paused warm flight in `--run-dir` until the next breakpoint or `--steps` slice completes.
    Resume {
        #[arg(long)]
        run_dir: PathBuf,
        /// Optional number of turns to advance before pausing warm again.
        #[arg(long)]
        steps: Option<u32>,
        /// Optional override for `--pause-every`.
        #[arg(long)]
        pause_every: Option<u32>,
        /// Optional override for `--break-on` triggers (`rut,clause-drop,truncated,verified-diff`).
        #[arg(long)]
        break_on: Option<String>,
        /// Optional operator supervisor directive injected as a clean `<|message_user|>` node before resuming.
        #[arg(long)]
        directive: Option<String>,
        /// Keep container and `kv_slot`s warm on pause.
        #[arg(long)]
        keep_warm: Option<bool>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Print a `< 180`-token Flight Status card from `<run_dir>/flight_state.json`.
    Status {
        #[arg(long)]
        run_dir: PathBuf,
    },
    /// Print a `< 180`-token single-turn zoom card including top-5 competing `13`-opcode coda logits.
    Turn {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`3`, `t3`, or `<actor>:t<turn>`).
        turn: String,
    },
    /// Render `<run_dir>/flight_ekg.png` (`5`-panel Episode-Horizon Activation EKG) in `< 1s` from the live `D1` bundle.
    Ekg {
        #[arg(long)]
        run_dir: PathBuf,
        #[arg(long)]
        skeleton: Option<PathBuf>,
        #[arg(long)]
        out_png: Option<PathBuf>,
    },
    /// Clone `pre_tN` KV snapshot + `jj` commit into a non-destructive child flight branch in `< 200 ms`.
    Fork {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`3`, `t3`, or `<actor>:t<turn>`) whose `pre_tN` state is cloned.
        #[arg(long = "at")]
        at_turn: String,
        /// Optional child branch identifier.
        #[arg(long)]
        name: Option<String>,
        /// Create the child branch session at this new directory. Missing parents are created.
        #[arg(long)]
        branch_dir: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Run `O(log_2 M)` `jj` milestone bisect (`--at bisect`) or target `--at <selector>`, mine `k` whitened
    /// `Visit-41` siblings (`stem_tokens = 32`), compute `k_div`, and append `(Pass ⊥ Fail)` rows to Phenomenon Vault.
    Deflate {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`bisect`, `t3`, `3`, or `<actor>:t<turn>`).
        #[arg(long = "at", default_value = "bisect")]
        at_spec: String,
        /// Number of `Visit-41` QR-deflated siblings (`1..=8`).
        #[arg(long = "k", default_value_t = 4)]
        k_siblings: usize,
        /// Workspace test command (`0` held-out `verifier_image` `test.patch` peeking!).
        #[arg(long)]
        test_cmd: Option<String>,
        /// Target `D1` Phenomenon Vault directory (defaults to `<run_dir>/bundle`).
        #[arg(long)]
        vault_dir: Option<PathBuf>,
        /// Optional mechanistic phenomenon tag (e.g. `mech:copy_head_overwrite` or `mech:rut_loop`).
        #[arg(long)]
        phenomenon_tag: Option<String>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Capture a reset-clean single-turn `visit48` sidecar (`0` `[Episode]+[Episode]` `position_ids` duplication!)
    /// and render Cards 1..5 `.png` X-rays + `flight_ekg.png`.
    Xray {
        #[arg(long)]
        run_dir: PathBuf,
        /// Turn selector (`3`, `t3`, or `<actor>:t<turn>`).
        #[arg(long = "at")]
        at_turn: String,
        #[arg(long)]
        skeleton: Option<PathBuf>,
        /// Byte-identical copy of the recorded cartridge manifest.
        #[arg(long, conflicts_with = "counterfactual_cartridge")]
        cartridge: Option<PathBuf>,
        /// Replay this turn under a substitute manifest or stock (`none`).
        #[arg(long, value_name = "PATH|none")]
        counterfactual_cartridge: Option<PathBuf>,
        /// Also render `card5_gate1_diode_router_wake.png` stop-the-line audit plate.
        #[arg(long, default_value_t = true)]
        include_gate1: bool,
        #[arg(long)]
        out_dir: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
    /// Flush `D1` bundle files, finalize `@` to Git HEAD, export clean atomic `model.patch` +
    /// `vcs_replay.jj.tar.gz`, optionally run the held-out verifier + backfill `h0_pass`, and emit `GymEpisodeForensicPacket`.
    Stop {
        #[arg(long)]
        run_dir: PathBuf,
        /// Run held-out `verifier_image` (or workspace `test_cmd`) and backfill `h0_pass` in `anchors.parquet`.
        #[arg(long)]
        verify: bool,
        #[arg(long)]
        deepswe_tasks_dir: Option<PathBuf>,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        worker_url: Option<String>,
        #[arg(long)]
        worker_cmd: Option<String>,
    },
}
