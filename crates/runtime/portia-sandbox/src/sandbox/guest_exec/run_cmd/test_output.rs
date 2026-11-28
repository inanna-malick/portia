use super::{ExecOutput, StreamingPipeCapture};
use crate::sandbox::guest_exec::read_rg::truncate_utf8_prefix;
use crate::sandbox::VerifiedCheckKind;
use std::path::Path;

const LOG_NOTE: &str = "[full raw log saved to .exo_spill/last_cmd.log]";
const EVIDENCE_BUDGET: usize = ExecOutput::DISTILLED_BYTES - 400;
const FRAME_BUDGET: usize = EVIDENCE_BUDGET / 5;
const DISPLAY_LINE_BYTES: usize = 2048;
const VERIFICATION_RECORD_BYTES: usize = 64 * 1024;

#[derive(Default)]
struct Evidence {
    recognized: bool,
    pytest_banner: bool,
    pytest_progress: bool,
    pytest_counts: bool,
    cargo_suite: bool,
    cargo_ok: bool,
    external_frames: usize,
    repo_context: bool,
    headers: String,
    assertions: String,
    frames: String,
    summaries: String,
}

pub(super) struct StreamEvidence {
    runner: Option<VerifiedCheckKind>,
    executed: bool,
    record: Vec<u8>,
    oversized: bool,
    unparsed: bool,
    prefix: String,
    diagnostic: Evidence,
}

impl StreamEvidence {
    pub(super) fn new(runner: Option<VerifiedCheckKind>, workspace: &Path) -> Self {
        Self {
            runner,
            executed: runner.is_some_and(|kind| kind.has_execution_evidence("", "")),
            record: Vec::new(),
            oversized: false,
            unparsed: false,
            prefix: format!("{}/", workspace.display()),
            diagnostic: Evidence::default(),
        }
    }

    pub(super) fn ingest(&mut self, bytes: &[u8]) {
        for part in bytes.split_inclusive(|byte| *byte == b'\n') {
            let limit = if self.runner.is_some() && !self.executed {
                VERIFICATION_RECORD_BYTES
            } else {
                DISPLAY_LINE_BYTES + 2
            };
            if !self.oversized && part.len() <= limit - self.record.len() {
                self.record.extend_from_slice(part);
            } else {
                self.oversized = true;
            }
            if part.ends_with(b"\n") {
                self.finish_record();
            }
        }
    }

    pub(super) fn finish_record(&mut self) {
        if !self.oversized && !self.record.is_empty() {
            let raw = String::from_utf8_lossy(&self.record);
            self.executed |= self
                .runner
                .is_some_and(|runner| !self.executed && runner.has_execution_evidence(&raw, ""));
            let line = raw
                .strip_suffix("\r\n")
                .or_else(|| raw.strip_suffix('\n'))
                .unwrap_or(&raw);
            self.diagnostic
                .observe(line, &self.prefix, line.len() <= DISPLAY_LINE_BYTES);
        } else if self.oversized {
            self.unparsed = true;
            self.diagnostic.repo_context = false;
        }
        self.record.clear();
        self.oversized = false;
    }

    pub(super) fn executed(&self) -> Option<bool> {
        self.runner
            .and((self.executed || !self.unparsed).then_some(self.executed))
    }
}

fn keep(bucket: &mut String, line: &str, budget: usize) {
    let space = budget.saturating_sub(bucket.len() + 1);
    if space >= 24 {
        bucket.push_str(truncate_utf8_prefix(line, space.min(240)));
        bucket.push('\n');
    }
}

fn pytest_summary(line: &str, recognized: bool) -> bool {
    let counts = match line.rsplit_once(" in ") {
        Some((counts, duration))
            if duration
                .split_whitespace()
                .next()
                .and_then(|s| s.strip_suffix('s'))
                .is_some_and(|s| s.parse::<f64>().is_ok()) =>
        {
            counts
        }
        None if recognized => line,
        Some(_) | None => return false,
    };
    counts.split(", ").all(|part| {
        let Some((count, kind)) = part.split_once(' ') else {
            return false;
        };
        count.parse::<usize>().is_ok()
            && matches!(
                kind,
                "failed"
                    | "passed"
                    | "skipped"
                    | "error"
                    | "errors"
                    | "xfail"
                    | "xfailed"
                    | "xpassed"
                    | "deselected"
                    | "warning"
                    | "warnings"
            )
    })
}

impl Evidence {
    fn observe(&mut self, raw: &str, workspace_prefix: &str, complete: bool) {
        if !complete {
            self.repo_context = false;
            return;
        }
        let line = raw.trim();
        let bare = line.trim_matches('=').trim();
        let words: Vec<_> = bare.split_whitespace().take(5).collect();
        if bare == "test session starts" && line.starts_with("===") {
            self.pytest_banner = true;
        }
        if let Some((progress, percent)) = line.rsplit_once('[') {
            let dots = progress.split_whitespace().next_back().unwrap_or("");
            if percent
                .strip_suffix("%]")
                .and_then(|value| value.trim().parse::<u8>().ok())
                .is_some_and(|value| value <= 100)
                && dots.len() >= 8
                && dots.bytes().all(|ch| b".FEsxX".contains(&ch))
            {
                self.pytest_progress = true;
                return;
            }
        }
        if matches!(words.as_slice(), ["running", n, "test" | "tests"] if n.parse::<usize>().is_ok())
        {
            self.cargo_suite = true;
        }
        if line.starts_with("test ") && line.ends_with(" ... ok") {
            self.cargo_ok = true;
            self.recognized |= self.cargo_suite;
            return;
        }
        let cargo_summary = line.starts_with("test result: ")
            && line.contains(" passed;")
            && line.contains(" failed;");
        let unittest_summary = VerifiedCheckKind::unittest_count(line).is_some();
        self.pytest_counts |= pytest_summary(bare, true);
        if pytest_summary(bare, self.pytest_banner || self.pytest_progress)
            || cargo_summary
            || unittest_summary
        {
            self.recognized = true;
            self.remember_summary(bare);
        } else if line == "OK" || line.starts_with("FAILED (") || pytest_summary(bare, true) {
            self.remember_summary(bare);
        } else if bare == "FAILURES"
            || bare == "ERRORS"
            || line == "failures:"
            || line.starts_with("FAIL: ")
            || line.starts_with("ERROR: ")
            || line.starts_with("FAILED ")
            || (line.starts_with("____") && line.ends_with("____"))
            || (line.starts_with("test ") && line.ends_with(" ... FAILED"))
            || (line.starts_with("---- ") && line.ends_with(" stdout ----"))
        {
            keep(&mut self.headers, line, FRAME_BUDGET);
        } else if (line.contains("/site-packages/") || line.contains("/rustc/")) && is_frame(line) {
            self.external_frames += 1;
        } else if is_frame(line) {
            keep(&mut self.frames, &line.replace(workspace_prefix, ""), FRAME_BUDGET);
            self.repo_context = true;
            return;
        } else if line.starts_with(['>', '+', '-']) && !line.starts_with("---")
            || line.starts_with("E ")
            || line.starts_with("AssertionError")
            || line.starts_with("assert")
            || line.starts_with("left:")
            || line.starts_with("right:")
        {
            keep(&mut self.assertions, line, EVIDENCE_BUDGET * 3 / 10);
        } else if self.repo_context && raw.starts_with(char::is_whitespace) && !line.is_empty() {
            keep(&mut self.frames, line, FRAME_BUDGET);
        }
        self.repo_context = false;
    }

    fn remember_summary(&mut self, line: &str) {
        let line = truncate_utf8_prefix(line, 240);
        if self.summaries.lines().any(|seen| seen == line) {
            return;
        }
        while self.summaries.len() + line.len() + 1 > EVIDENCE_BUDGET * 3 / 10 {
            let Some(end) = self.summaries.find('\n') else {
                break;
            };
            self.summaries.drain(..=end);
        }
        self.summaries.push_str(line);
        self.summaries.push('\n');
    }

    fn append(&mut self, other: &Self) {
        self.recognized |= other.recognized
            || ((self.cargo_suite || other.cargo_suite) && (self.cargo_ok || other.cargo_ok))
            || ((self.pytest_banner
                || other.pytest_banner
                || self.pytest_progress
                || other.pytest_progress)
                && (self.pytest_counts || other.pytest_counts));
        self.external_frames += other.external_frames;
        for (bucket, incoming, budget) in [
            (&mut self.headers, &other.headers, FRAME_BUDGET),
            (&mut self.frames, &other.frames, FRAME_BUDGET),
            (
                &mut self.assertions,
                &other.assertions,
                EVIDENCE_BUDGET * 3 / 10,
            ),
        ] {
            for line in incoming.lines() {
                keep(bucket, line, budget);
            }
        }
        for line in other.summaries.lines() {
            self.remember_summary(line);
        }
    }

    fn render(self, saved: bool) -> String {
        let mut out = self.headers;
        out.push_str(&self.frames);
        if self.external_frames > 0 {
            out.push_str(&format!(
                "[... {} std/site-packages frames elided ...]\n",
                self.external_frames
            ));
        }
        out.push_str(&self.assertions);
        out.push_str(&self.summaries);
        out.push_str(if saved {
            LOG_NOTE
        } else {
            "[full raw log unavailable]"
        });
        out
    }
}

fn is_frame(line: &str) -> bool {
    line.starts_with("File \"")
        || line.contains(".py:")
        || line.contains(".rs:")
        || line.starts_with("at /rustc/")
}

pub(super) fn distill(
    ws: &Path,
    primary_repo: Option<&Path>,
    stdout: &mut StreamingPipeCapture,
    stderr: &StreamingPipeCapture,
) -> Option<(String, bool)> {
    let mut evidence = std::mem::take(&mut stdout.evidence.diagnostic);
    evidence.append(&stderr.evidence.diagnostic);
    evidence.recognized.then(|| {
        let saved = super::log::publish(ws, primary_repo, stdout, stderr).is_ok();
        (evidence.render(saved), saved)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn giant_record_does_not_grow_evidence_buffer_or_hide_next_summary() {
        let mut scanner = StreamEvidence::new(Some(VerifiedCheckKind::CargoTest), Path::new("."));
        let chunk = [0xff; 8192];
        for _ in 0..(200 * 1024 * 1024 / chunk.len()) {
            scanner.ingest(&chunk);
            assert!(scanner.record.capacity() <= VERIFICATION_RECORD_BYTES);
        }
        scanner.ingest(b"\ntest result: ok. 1 passed; 0 failed;\r\n");
        assert_eq!(scanner.executed(), Some(true));
    }
}
