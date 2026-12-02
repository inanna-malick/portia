use portia_runtime::{connect_configured_http_worker, CartridgeRequestSpec, WorkerTransport};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

#[derive(serde::Deserialize)]
#[serde(tag = "status")]
enum DaemonBanner {
    #[serde(rename = "http_daemon_listening")]
    Listening { url: String },
}

pub(super) struct HttpDaemon(Child);

impl Drop for HttpDaemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn worker(
    ws: &Path,
    python: &Path,
    checkpoint: &Path,
    blob_dir: &Path,
) -> (impl WorkerTransport, HttpDaemon) {
    let mut daemon = HttpDaemon(
        Command::new(python)
            .arg(ws.join("scripts/portia_inkling_stdio_worker.py"))
            .args(["--http-host", "127.0.0.1", "--http-port", "0"])
            .args(["--device", "cpu", "--allow-unpatched-exo-isa"])
            .args(["--max-wall-secs", "600"])
            .arg("--model-path")
            .arg(checkpoint)
            .arg("--blob-dir")
            .arg(blob_dir)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("launch localhost Inkling HTTP worker"),
    );

    // The daemon binds port zero and announces its actual RPC URL on stderr.
    // Keep draining after the banner so later diagnostics cannot block generation.
    let stderr = daemon.0.stderr.take().expect("worker stderr");
    let (send_url, receive_url) = mpsc::channel();
    std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            match serde_json::from_str(&line) {
                Ok(DaemonBanner::Listening { url }) => {
                    let _ = send_url.send(url);
                }
                Err(_) => eprintln!("{line}"),
            }
        }
    });
    let url = receive_url
        .recv_timeout(Duration::from_secs(120))
        .expect("Inkling HTTP worker readiness banner within 120 s");
    let client = connect_configured_http_worker(
        checkpoint.to_str().expect("UTF-8 test checkpoint path"),
        &CartridgeRequestSpec::UnpatchedBase,
        &url,
        "stock",
        false,
        &Default::default(),
    )
    .expect("handshake with checkpoint-backed localhost HTTP worker");
    (client, daemon)
}
