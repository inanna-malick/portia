//! Shared-trunk Python worker pool (`SharedWorkerPool`) for [`super::SessionFleetServer`].
//!
//! Multiplexes multiple isolated `kv_slot` sessions onto one warm `StdioQwenWorkerClient` per
//! canonical `(model, cartridge, worker_cmd)` tuple (`8 × 8.5 GB -> 1 × 8.5 GB` RAM), evicting
//! crashed/broken-pipe workers automatically (`G_Fault`) and reaping the OS subprocess as soon as
//! the last session sharing that pool key closes.

use crate::types::{CartridgeRequestSpec, RpcServerCliArgs, SessionId};
use anyhow::Result;
use portia_arch::model_identity::{
    compute_snapshot_compatibility_key, resolve_model_family, WorkerLaunchOptions,
};
use portia_core::provenance::{CheckpointCompatibilityKey, ComputeDtype};
use portia_core::{ModelFamily, ModelSourceSpec};
use portia_runtime::stdio_client::SharedStdioWorkerHandle;
use portia_runtime::{
    resolve_and_inspect_worker_cartridge, spawn_configured_worker_with_resolved,
    ResolvedWorkerCartridge, StdioQwenWorkerClient,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

fn canonicalize_optional_family(raw_family: &str) -> String {
    ModelFamily::parse_flexible(raw_family).map_or_else(
        |_| portia_arch::model_identity::normalize_model_identifier(raw_family),
        |fam| fam.canonical_id(),
    )
}

fn try_resolve_local_hf_snapshot_dir(repo_id: &str) -> Option<PathBuf> {
    let snapshot = portia_arch::hf_cache::resolve_cached_snapshot_with(repo_id, |dir| {
        portia_arch::hf_cache::has_checkpoint_weights(dir, true)
    })?;
    Some(std::fs::canonicalize(&snapshot).unwrap_or(snapshot))
}

fn is_remote_worker_cmd(worker_cmd: Option<&str>) -> bool {
    let Some(raw) = worker_cmd.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    raw.starts_with("http://")
        || raw.starts_with("https://")
        || raw.starts_with("ssh ")
        || raw.contains(" ssh ")
}

fn try_compute_local_checkpoint_key(
    model_source: &ModelSourceSpec,
    explicit_family: Option<&str>,
    worker_cmd: Option<&str>,
) -> Option<CheckpointCompatibilityKey> {
    if is_remote_worker_cmd(worker_cmd) {
        return None;
    }
    let resolved_dir: PathBuf = match model_source {
        ModelSourceSpec::LocalCheckpointDir { path, .. } => path.as_path().to_path_buf(),
        ModelSourceSpec::CatalogFamily(fam) => try_resolve_local_hf_snapshot_dir(&fam.canonical_id())?,
        ModelSourceSpec::HfRepo(repo) => try_resolve_local_hf_snapshot_dir(repo.as_str())?,
    };
    if !resolved_dir.is_dir() {
        return None;
    }
    let worker_model_id = model_source.worker_model_id();
    let fam_str = model_source
        .family()
        .map(ModelFamily::canonical_id)
        .or_else(|| resolve_model_family(&worker_model_id, explicit_family).ok().flatten());
    let env_dt = std::env::var("PORTIA_DTYPE")
        .ok()
        .and_then(|raw| ComputeDtype::parse_canonical(&raw).ok())
        .unwrap_or(ComputeDtype::Bfloat16);
    compute_snapshot_compatibility_key(&resolved_dir, fam_str.as_deref(), env_dt, None)
        .ok()
}

/// Canonical identity of a warm trunk + cartridge worker process, preserving local checkpoint
/// snapshot directories (`ModelSourceSpec::LocalCheckpointDir`) AND binding pre-lookup cartridge
/// SHA-256 + local checkpoint `CheckpointCompatibilityKey` digests so in-place checkpoint or
/// cartridge edits invalidate stale warm workers immediately.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkerPoolKey {
    pub normalized_model: String,
    pub cartridge_key: String,
    pub cartridge_sha256: Option<String>,
    pub checkpoint_compat_key: Option<CheckpointCompatibilityKey>,
    pub worker_cmd: Option<String>,
    pub model_family: Option<String>,
    pub allow_cartridge_model_mismatch: bool,
}

impl WorkerPoolKey {
    #[must_use]
    pub fn from_resolved(
        model_source: &ModelSourceSpec,
        resolved: &ResolvedWorkerCartridge,
        effective_defaults: &RpcServerCliArgs,
    ) -> Self {
        let normalized_model = model_source.worker_model_id();
        let model_family = effective_defaults
            .model_family
            .as_deref()
            .map(canonicalize_optional_family);
        let cartridge_key = match &resolved.inspected {
            portia_arch::model_identity::InspectedCartridge::UnpatchedBase { .. } => {
                "none".to_owned()
            }
            portia_arch::model_identity::InspectedCartridge::Layer { .. }
            | portia_arch::model_identity::InspectedCartridge::Site { .. } => {
                let path = std::fs::canonicalize(&resolved.resolved_path)
                    .unwrap_or_else(|_| resolved.resolved_path.clone());
                format!("manifest:{}", path.display())
            }
        };
        let cartridge_sha256 = resolved.expected_sha256.clone();
        let checkpoint_compat_key = try_compute_local_checkpoint_key(
            model_source,
            model_family.as_deref(),
            effective_defaults.worker_cmd.as_deref(),
        )
        .or_else(|| resolved.provenance().compatibility_key.as_deref().cloned());
        Self {
            normalized_model,
            cartridge_key,
            cartridge_sha256,
            checkpoint_compat_key,
            worker_cmd: effective_defaults.worker_cmd.clone(),
            model_family,
            allow_cartridge_model_mismatch: effective_defaults.allow_cartridge_model_mismatch,
        }
    }
}

struct KeyedWorkerSlot {
    in_flight_acquisitions: AtomicUsize,
    worker: Mutex<Option<Weak<Mutex<StdioQwenWorkerClient>>>>,
}

impl KeyedWorkerSlot {
    fn new() -> Self {
        Self {
            in_flight_acquisitions: AtomicUsize::new(0),
            worker: Mutex::new(None),
        }
    }

    fn is_live_or_reserved(&self) -> bool {
        if self.in_flight_acquisitions.load(Ordering::Acquire) > 0 {
            return true;
        }
        self.worker
            .try_lock()
            .map(|g| g.as_ref().is_some_and(|w| w.strong_count() > 0))
            .unwrap_or(true)
    }
}

struct SlotReservationGuard<'a> {
    slot: &'a KeyedWorkerSlot,
}

impl Drop for SlotReservationGuard<'_> {
    fn drop(&mut self) {
        self.slot
            .in_flight_acquisitions
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// Per-key weak pool of live `StdioQwenWorkerClient` processes.
#[derive(Default)]
pub struct SharedWorkerPool {
    slots: Mutex<BTreeMap<WorkerPoolKey, Arc<KeyedWorkerSlot>>>,
}

impl SharedWorkerPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reuse a healthy warm worker matching `key` (including pre-lookup cartridge & checkpoint
    /// digests) or spawn a fresh one outside the global map lock under an RAII slot reservation.
    pub fn acquire_session_worker(
        &self,
        session_id: &SessionId,
        model_source: &ModelSourceSpec,
        cartridge_spec: &CartridgeRequestSpec,
        read_only: bool,
        effective_defaults: &RpcServerCliArgs,
    ) -> Result<(SharedStdioWorkerHandle, String)> {
        let launch_opts = WorkerLaunchOptions {
            model_family: effective_defaults.model_family.clone(),
            allow_cartridge_model_mismatch: effective_defaults.allow_cartridge_model_mismatch,
            trace_jsonl: None,
        };
        let resolved_cartridge = resolve_and_inspect_worker_cartridge(
            &model_source.worker_model_id(),
            cartridge_spec,
            &launch_opts,
        )?;
        let key =
            WorkerPoolKey::from_resolved(model_source, &resolved_cartridge, effective_defaults);

        let key_slot = {
            let mut map = self
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map.retain(|_, slot| slot.is_live_or_reserved());
            let entry = Arc::clone(
                map.entry(key.clone())
                    .or_insert_with(|| Arc::new(KeyedWorkerSlot::new())),
            );
            entry.in_flight_acquisitions.fetch_add(1, Ordering::AcqRel);
            entry
        };
        let _reservation = SlotReservationGuard { slot: &key_slot };

        let mut slot_guard = key_slot
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing_weak) = slot_guard.as_ref() {
            if let Some(existing_arc) = existing_weak.upgrade() {
                let reusable = {
                    let mut guard = existing_arc
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let mut ok = guard.is_healthy();
                    if ok && guard.provenance.measured_hello.is_some() {
                        ok = guard
                            .handshake_runtime_metadata(&key.normalized_model)
                            .is_ok()
                            && guard.is_executable_ready()
                            && guard.is_healthy();
                    }
                    if ok && !effective_defaults.allow_cartridge_model_mismatch {
                        if let (Some(ref exp_ck), Some(act_ck)) = (
                            &key.checkpoint_compat_key,
                            guard.provenance.compatibility_key.as_deref(),
                        ) {
                            if exp_ck.verify_compatible_with(act_ck).is_err() {
                                ok = false;
                            }
                        }
                    }
                    ok
                };
                if reusable {
                    return Ok((
                        SharedStdioWorkerHandle::new(existing_arc, session_id.as_str()),
                        resolved_cartridge.display_label,
                    ));
                }
            }
            *slot_guard = None;
        }

        let worker = spawn_configured_worker_with_resolved(
            &key.normalized_model,
            &resolved_cartridge,
            effective_defaults.worker_cmd.as_deref(),
            &resolved_cartridge.display_label,
            read_only,
            &launch_opts,
        )?;
        if worker.provenance.measured_hello.is_some() && !worker.is_executable_ready() {
            anyhow::bail!("spawned worker reported executable_ready=false");
        }
        if !effective_defaults.allow_cartridge_model_mismatch {
            if let (Some(ref exp_ck), Some(act_ck)) = (
                &key.checkpoint_compat_key,
                worker.provenance.compatibility_key.as_deref(),
            ) {
                exp_ck.verify_compatible_with(act_ck).map_err(|err| {
                    anyhow::anyhow!("spawned worker compatibility_key mismatch: {err:#}")
                })?;
            }
        }

        let worker_arc = Arc::new(Mutex::new(worker));
        *slot_guard = Some(Arc::downgrade(&worker_arc));
        Ok((
            SharedStdioWorkerHandle::new(worker_arc, session_id.as_str()),
            resolved_cartridge.display_label,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use portia_core::provenance::{
        MeasuredWorkerHello, QueryLayout, QwenScaleBand, QwenTuningVariant, RmsNormWeightConvention,
    };
    use std::collections::BTreeSet;

    #[test]
    fn shared_worker_pool_evicts_poisoned_executable_unready_worker_and_rotates_hf_cache_key() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Verify HF cache `refs/main` snapshot rotation populates `checkpoint_compat_key` on `CatalogFamily`:
        let hf_cache = tmp.path().join("hf_hub");
        let repo_dir = hf_cache.join("models--Qwen--Qwen3-0.6B-Base");
        let snaps = repo_dir.join("snapshots");
        let rev_a = snaps.join("rev_a");
        let rev_b = snaps.join("rev_b");
        for (rev_dir, hidden_tag) in [(&rev_a, "1024"), (&rev_b, "1024  ")] {
            std::fs::create_dir_all(rev_dir).unwrap();
            std::fs::write(
                rev_dir.join("config.json"),
                format!(r#"{{"model_type":"qwen3","hidden_size":{hidden_tag}}}"#),
            )
            .unwrap();
            std::fs::write(rev_dir.join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
            // Minimal valid 0-tensor safetensors file (`8`-byte LE header length + `{}`):
            let hdr = b"{}";
            let mut st_bytes = (hdr.len() as u64).to_le_bytes().to_vec();
            st_bytes.extend_from_slice(hdr);
            std::fs::write(rev_dir.join("model.safetensors"), st_bytes).unwrap();
        }
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::write(repo_dir.join("refs/main"), "rev_a\n").unwrap();

        let prev_hf = std::env::var("HF_HUB_CACHE").ok();
        std::env::set_var("HF_HUB_CACHE", &hf_cache);
        let cat_spec = ModelSourceSpec::CatalogFamily(ModelFamily::Qwen3 {
            scale: QwenScaleBand::B0_6,
            variant: QwenTuningVariant::Base,
        });
        let ck_a = try_compute_local_checkpoint_key(&cat_spec, None, None)
            .expect("CatalogFamily should resolve local HF snapshot compatibility_key");
        std::fs::write(repo_dir.join("refs/main"), "rev_b\n").unwrap();
        let ck_b = try_compute_local_checkpoint_key(&cat_spec, None, None)
            .expect("CatalogFamily should resolve updated refs/main compatibility_key");
        assert_ne!(
            ck_a, ck_b,
            "updating refs/main must rotate checkpoint_compat_key"
        );
        std::fs::write(repo_dir.join("refs/main"), "rev_a").unwrap();
        std::fs::write(
            rev_a.join("model.safetensors.index.json"),
            br#"{"weight_map":{"missing":"missing.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(
            try_compute_local_checkpoint_key(&cat_spec, None, None),
            Some(ck_b)
        );
        std::fs::remove_file(rev_a.join("model.safetensors.index.json")).unwrap();
        std::fs::rename(
            rev_a.join("tokenizer.json"),
            rev_a.join("tokenizer_config.json"),
        )
        .unwrap();
        assert_eq!(
            try_resolve_local_hf_snapshot_dir("Qwen/Qwen3-0.6B-Base").as_ref(),
            Some(&rev_a)
        );
        if let Some(old) = prev_hf {
            std::env::set_var("HF_HUB_CACHE", old);
        } else {
            std::env::remove_var("HF_HUB_CACHE");
        }

        // 2. Verify poisoned R2-19 stdio worker (`executable_ready: false` while still alive on stdin) is evicted:
        let poison_flag = tmp.path().join("poison_first_worker.flag");
        let spawn_counter = tmp.path().join("spawn_count.txt");
        let worker_py = tmp.path().join("pool_poison_worker.py");
        let hello = MeasuredWorkerHello {
            canonical_model_family: "Qwen/Qwen3-0.6B-Base".to_string(),
            config_sha256: "11".repeat(32),
            tokenizer_sha256: "22".repeat(32),
            compute_dtype: ComputeDtype::Bfloat16,
            rmsnorm_convention: RmsNormWeightConvention::DirectWeight,
            rms_norm_eps: 1e-6,
            query_layout: QueryLayout::Plain,
            tie_word_embeddings: true,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            vocab_size: 151_936,
            mounted_banks_sha256: None,
            eos_token_ids: Vec::new(),
            capabilities: BTreeSet::new(),
        };
        let hello_json = serde_json::to_string(&hello).unwrap();
        std::fs::write(
            &worker_py,
            format!(
                concat!(
                    "import json, pathlib, sys\n",
                    "HELLO = json.loads({hello_json:?})\n",
                    "CNT = pathlib.Path({cnt:?})\n",
                    "FLAG = pathlib.Path({flag:?})\n",
                    "idx = int(CNT.read_text()) + 1 if CNT.exists() else 1\n",
                    "CNT.write_text(str(idx))\n",
                    "for raw in sys.stdin:\n",
                    "    req = json.loads(raw)\n",
                    "    op = req.get('op')\n",
                    "    poisoned = (idx == 1) and FLAG.exists()\n",
                    "    if op == 'runtime_metadata':\n",
                    "        print(json.dumps({{'status':'runtime_metadata','executable_ready':(not poisoned),'provenance':{{'requested_model':'Qwen/Qwen3-0.6B-Base','measured_hello':HELLO}}}}), flush=True)\n",
                    "    elif op == 'drop_kv_slot':\n",
                    "        print(json.dumps({{'status':'kv_slot_dropped','kv_slot':req.get('kv_slot','default'),'existed':True}}), flush=True)\n",
                    "    else:\n",
                    "        print(json.dumps({{'status':'prefilled','token_ids':[]}}), flush=True)\n",
                ),
                hello_json = hello_json,
                cnt = spawn_counter.display().to_string(),
                flag = poison_flag.display().to_string(),
            ),
        )
        .unwrap();

        let pool = SharedWorkerPool::new();
        let defaults = RpcServerCliArgs {
            default_model: "Qwen/Qwen3-0.6B-Base".into(),
            default_cartridge: None,
            worker_cmd: Some(format!("python3 -u {}", worker_py.display())),
            model_family: None,
            allow_cartridge_model_mismatch: false,
        };
        let s1 = SessionId::new("s-1");
        let s2 = SessionId::new("s-2");
        let s3 = SessionId::new("s-3");

        let h1 = pool
            .acquire_session_worker(
                &s1,
                &cat_spec,
                &CartridgeRequestSpec::UnpatchedBase,
                true,
                &defaults,
            )
            .expect("initial spawn");
        assert_eq!(std::fs::read_to_string(&spawn_counter).unwrap(), "1");

        // Healthy worker 1 is reused on s2:
        let h2 = pool
            .acquire_session_worker(
                &s2,
                &cat_spec,
                &CartridgeRequestSpec::UnpatchedBase,
                true,
                &defaults,
            )
            .expect("healthy reuse");
        assert_eq!(std::fs::read_to_string(&spawn_counter).unwrap(), "1");

        // Latch poison on worker 1 while keeping it alive on stdin -> s3 must evict worker 1 and spawn worker 2!
        std::fs::write(&poison_flag, "1").unwrap();
        let h3 = pool
            .acquire_session_worker(
                &s3,
                &cat_spec,
                &CartridgeRequestSpec::UnpatchedBase,
                true,
                &defaults,
            )
            .expect("poisoned worker must be evicted and replaced");
        assert_eq!(std::fs::read_to_string(&spawn_counter).unwrap(), "2");
        drop((h1, h2, h3));
    }
}
