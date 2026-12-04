//! SQL integration tests communicate with the CLI over its stdio RPC protocol.
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

pub struct SqlRpcClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl SqlRpcClient {
    pub fn spawn(worker_script: &Path, python: &str, env: &[(&str, &Path)]) -> Self {
        let cart_08b = Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors().nth(3)
            .unwrap()
            .join("artifacts/portia_v3_unified_cartridge_08b_base.json");
        let worker_cmd = format!("{python} {} {}", worker_script.display(), cart_08b.display());
        let mut child = Command::new(env!("CARGO_BIN_EXE_portia-cli"))
            .args([
                "rpc",
                "--stdio",
                "--default-model",
                "0.8b-base",
                "--default-cartridge",
                cart_08b.to_str().unwrap(),
                "--worker-cmd",
                &worker_cmd,
            ])
            .envs(env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn portia-cli rpc --stdio");
        Self {
            stdin: child.stdin.take().unwrap(),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
            next_id: 1,
        }
    }

    pub fn call(&mut self, method: &str, params: Value) -> Result<Value, (i64, String)> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }))
        .unwrap();
        writeln!(self.stdin, "{msg}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        assert!(self.stdout.read_line(&mut line).unwrap() > 0, "EOF on {method}");
        let parsed: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["id"], json!(id));
        match parsed.get("error") {
            Some(error) => Err((error["code"].as_i64().unwrap(), error["message"].as_str().unwrap().to_owned())),
            None => Ok(parsed["result"].clone()),
        }
    }

    pub fn call_ok(&mut self, method: &str, params: Value) -> Value {
        self.call(method, params).unwrap_or_else(|error| panic!("JSON-RPC error on {method}: {error:?}"))
    }
}

impl Drop for SqlRpcClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
