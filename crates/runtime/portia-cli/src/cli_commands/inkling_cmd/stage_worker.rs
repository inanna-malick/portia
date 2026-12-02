//! Synchronous file-backed requests to the traversal's single authenticated Inkling engine.
use anyhow::{ensure, Context, Result};
use portia_compiler::cartridge_compile::gpu_fit::FitterBackend;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdout, Stdio};

pub(super) struct ResidentInklingWorker {
    child: Child,
    output: BufReader<ChildStdout>,
}

#[derive(Serialize)]
struct RequestFrame<'a> {
    request: &'a Path,
    response: &'a Path,
    request_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Acknowledgement {
    request_sha256: String,
    response_sha256: String,
}

impl ResidentInklingWorker {
    pub(super) fn new(checkpoint: &Path, device: &str) -> Result<Self> {
        let mut cmd = FitterBackend::discover_entry("inkling_lab/stage_worker.py")?.command()?;
        cmd.env(
            "PORTIA_DTYPE",
            if device == "cpu" {
                "float32"
            } else {
                "bfloat16"
            },
        );
        cmd.args(["-m", "inkling_lab.stage_worker", "--checkpoint"])
            .arg(checkpoint)
            .args(["--device", device])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped());
        let mut child = cmd.spawn().context("starting resident Inkling engine")?;
        let output = BufReader::new(
            child
                .stdout
                .take()
                .context("missing resident worker stdout")?,
        );
        Ok(Self { child, output })
    }

    pub(super) fn submit(&mut self, request: &Path, response: &Path, issued: &[u8]) -> Result<()> {
        let request_sha256 = format!("{:x}", Sha256::digest(issued));
        let frame = RequestFrame {
            request,
            response,
            request_sha256,
        };
        let input = self
            .child
            .stdin
            .as_mut()
            .context("closed resident worker input")?;
        serde_json::to_writer(&mut *input, &frame)?;
        input.write_all(b"\n")?;
        input.flush()?;
        let mut reply = String::new();
        ensure!(
            self.output.read_line(&mut reply)? > 0,
            "Inkling worker exited before acknowledging {}",
            request.display()
        );
        let ack: Acknowledgement = serde_json::from_str(&reply)?;
        ensure!(
            ack.request_sha256 == frame.request_sha256,
            "Inkling worker acknowledged another request"
        );
        ensure!(
            ack.response_sha256 == super::sha256_file_hex(response)?,
            "Inkling worker response digest differs"
        );
        Ok(())
    }

    pub(super) fn finish(mut self) -> Result<()> {
        drop(self.child.stdin.take());
        ensure!(
            self.child.wait()?.success(),
            "resident Inkling engine failed"
        );
        Ok(())
    }
}

impl Drop for ResidentInklingWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
