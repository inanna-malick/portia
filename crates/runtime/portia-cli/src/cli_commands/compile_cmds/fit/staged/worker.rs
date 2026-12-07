//! Serial transport for one online traversal. Issued files and evidence stay with the Rust driver.
use super::FitterBackend;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Command, Stdio};

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Operation {
    StageForward,
    PlacementProbe,
    #[allow(dead_code)]
    MicroProbe,
    Fit,
}

#[derive(Serialize)]
struct Frame<'a> {
    op: Operation,
    request: &'a Path,
    response: &'a Path,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Acknowledgement {
    request_sha256: String,
}

struct Connection {
    child: Child,
    output: BufReader<ChildStdout>,
}

impl Drop for Connection {
    fn drop(&mut self) {
        // A failed verification stops the traversal. Reap the backend even if it
        // was still loading a model or waiting for its next request.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(super) struct StageWorker {
    command: Command,
    connection: Option<Connection>,
}

impl StageWorker {
    pub(super) fn new(backend: &FitterBackend, installed: &Path, device: &str) -> Result<Self> {
        let mut command = backend.command()?;
        command
            .args([
                "-m",
                "mech_interp.circuit_gpu_fitter",
                "--stdio",
                "--checkpoint",
            ])
            .arg(installed)
            .args(["--device", device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        Ok(Self {
            command,
            connection: None,
        })
    }

    pub(super) fn submit(
        &mut self,
        op: Operation,
        request: &Path,
        response: &Path,
        issued: &[u8],
    ) -> Result<()> {
        let result = self.exchange(
            Frame {
                op,
                request,
                response,
            },
            issued,
        );
        if result.is_err() {
            self.connection.take();
        }
        result.with_context(|| format!("resident fitter request {}", request.display()))
    }

    fn exchange(&mut self, frame: Frame<'_>, issued: &[u8]) -> Result<()> {
        if self.connection.is_none() {
            let mut child = self.command.spawn().context("starting resident fitter")?;
            let output = BufReader::new(child.stdout.take().context("missing fitter stdout")?);
            self.connection = Some(Connection { child, output });
        }
        let conn = self.connection.as_mut().context("missing fitter process")?;
        let input = conn.child.stdin.as_mut().context("closed fitter stdin")?;
        serde_json::to_writer(&mut *input, &frame)?;
        input.write_all(b"\n")?;
        input.flush()?;
        let mut ack = String::new();
        ensure!(
            conn.output.read_line(&mut ack)? > 0,
            "resident fitter exited before acknowledgement"
        );
        let ack: Acknowledgement = serde_json::from_str(&ack)?;
        ensure!(
            ack.request_sha256 == format!("{:x}", Sha256::digest(issued)),
            "fitter acknowledged a different request"
        );
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        if let Some(mut conn) = self.connection.take() {
            // Child::wait closes the input pipe, letting the server dispose of the model.
            ensure!(
                conn.child.wait()?.success(),
                "resident fitter failed before publication"
            );
        }
        Ok(())
    }
}
