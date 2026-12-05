//! One physical connection shared by scalar lanes and the frontier scheduler.
use super::*;
use crate::RuntimeError;
use crate::stdio_client::HttpInklingWorkerClient;
use portia_arch::wire::deployment::InstalledSubstrate;
use std::sync::{MutexGuard, PoisonError, RwLock, RwLockReadGuard, Weak};

#[derive(Clone)]
pub struct PhysicalQwenWorker(Backend);

#[derive(Clone)]
enum Backend {
    Stdio(Arc<Mutex<StdioQwenWorkerClient>>),
    Http {
        worker: Arc<RwLock<HttpInklingWorkerClient>>,
        namespace: uuid::Uuid,
    },
}

/// Non-owning session count for RPC fleet summaries.
#[derive(Clone)]
pub enum WeakPhysicalQwenWorker {
    Stdio(Weak<Mutex<StdioQwenWorkerClient>>),
    Http(Weak<RwLock<HttpInklingWorkerClient>>),
}

impl WeakPhysicalQwenWorker {
    pub fn strong_count(&self) -> usize {
        match self {
            Self::Stdio(w) => w.strong_count(),
            Self::Http(w) => w.strong_count(),
        }
    }
}

impl std::fmt::Debug for PhysicalQwenWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Backend::Stdio(_) => f.write_str("PhysicalQwenWorker::Stdio"),
            Backend::Http { namespace, .. } => f
                .debug_tuple("PhysicalQwenWorker::Http")
                .field(namespace)
                .finish(),
        }
    }
}

impl From<StdioQwenWorkerClient> for PhysicalQwenWorker {
    fn from(worker: StdioQwenWorkerClient) -> Self {
        Arc::new(Mutex::new(worker)).into()
    }
}
impl From<Arc<Mutex<StdioQwenWorkerClient>>> for PhysicalQwenWorker {
    fn from(worker: Arc<Mutex<StdioQwenWorkerClient>>) -> Self {
        Self(Backend::Stdio(worker))
    }
}
impl From<HttpInklingWorkerClient> for PhysicalQwenWorker {
    fn from(worker: HttpInklingWorkerClient) -> Self {
        Self(Backend::Http {
            worker: Arc::new(RwLock::new(worker)),
            namespace: uuid::Uuid::new_v4(),
        })
    }
}

pub(super) enum Connection<'a> {
    Stdio(MutexGuard<'a, StdioQwenWorkerClient>),
    Http(RwLockReadGuard<'a, HttpInklingWorkerClient>),
}

impl Connection<'_> {
    pub(super) fn query(
        &mut self,
        slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        match self {
            Self::Stdio(w) => w.query_stdio_worker_on_slot(slot, req),
            Self::Http(w) => w.query_http_worker_on_slot(slot, req),
        }
    }
    pub(super) fn send_raw_rpc_on_slot(
        &mut self,
        slot: Option<&str>,
        req: &WorkerRequest,
    ) -> Result<WorkerResponse> {
        match self {
            Self::Stdio(w) => w.send_raw_rpc_on_slot(slot, req),
            Self::Http(w) => w.send_raw_rpc_on_slot(slot, req),
        }
    }
    pub(super) fn is_remote(&self) -> bool {
        match self {
            Self::Stdio(w) => w.is_remote(),
            Self::Http(_) => true,
        }
    }
    pub(super) fn mark_unhealthy_poisoned(&mut self, frontier_transport_lost: bool) {
        match self {
            Self::Stdio(w) => w.mark_unhealthy_poisoned(),
            Self::Http(w) => w.mark_unhealthy_poisoned(frontier_transport_lost),
        }
    }
}

impl PhysicalQwenWorker {
    pub(super) fn connection(&self) -> Connection<'_> {
        match &self.0 {
            Backend::Stdio(w) => {
                Connection::Stdio(w.lock().unwrap_or_else(PoisonError::into_inner))
            }
            Backend::Http { worker, .. } => {
                Connection::Http(worker.read().unwrap_or_else(PoisonError::into_inner))
            }
        }
    }
    pub fn same_connection(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Backend::Stdio(a), Backend::Stdio(b)) => Arc::ptr_eq(a, b),
            (Backend::Http { worker: a, .. }, Backend::Http { worker: b, .. }) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
    pub fn is_remote(&self) -> bool {
        self.connection().is_remote()
    }
    pub fn is_http(&self) -> bool {
        matches!(&self.0, Backend::Http { .. })
    }
    pub(super) fn live_gather_transport(&self) -> super::frontier::LiveGatherTransport {
        match &self.0 {
            Backend::Stdio(_) => super::frontier::LiveGatherTransport::Stdio,
            Backend::Http { worker, .. } => {
                let w = worker.read().unwrap_or_else(PoisonError::into_inner);
                super::frontier::LiveGatherTransport::from_http_endpoint_url(&w.endpoint_url())
            }
        }
    }
    pub(super) fn qualify(&self, name: &str) -> String {
        match &self.0 {
            Backend::Http { namespace, .. } => format!("{namespace}.{name}"),
            Backend::Stdio(_) => name.to_owned(),
        }
    }
    pub(super) fn downgrade(&self) -> WeakPhysicalQwenWorker {
        match &self.0 {
            Backend::Stdio(w) => WeakPhysicalQwenWorker::Stdio(Arc::downgrade(w)),
            Backend::Http { worker, .. } => WeakPhysicalQwenWorker::Http(Arc::downgrade(worker)),
        }
    }
    pub fn launch_command(&self) -> Option<Vec<String>> {
        match self.connection() {
            Connection::Stdio(w) => w.launch_command().map(<[_]>::to_vec),
            Connection::Http(w) => Some(vec![w.endpoint_url()]),
        }
    }
    pub fn capture_provenance(&self, model: &str) -> Result<RuntimeProvenance> {
        match &self.0 {
            Backend::Stdio(w) => {
                let mut w = w.lock().unwrap_or_else(PoisonError::into_inner);
                if w.provenance.effective_tokenizer_sha256.is_none() {
                    w.handshake_runtime_metadata(model)?;
                }
                Ok(w.provenance.clone())
            }
            Backend::Http { worker, .. } => {
                let mut w = worker.write().unwrap_or_else(PoisonError::into_inner);
                if w.provenance.effective_tokenizer_sha256.is_none() {
                    w.handshake_runtime_metadata(model)?;
                }
                Ok(w.provenance.clone())
            }
        }
    }
    pub fn bind_requested_model(&self, model: &str) {
        match &self.0 {
            Backend::Stdio(w) => {
                w.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .provenance
                    .requested_model = model.to_owned()
            }
            Backend::Http { worker, .. } => {
                worker
                    .write()
                    .unwrap_or_else(PoisonError::into_inner)
                    .provenance
                    .requested_model = model.to_owned()
            }
        }
    }
    pub fn worker_pid(&self) -> Option<u32> {
        match self.connection() {
            Connection::Stdio(w) => Some(w.worker_pid()),
            Connection::Http(w) => w.worker_pid(),
        }
    }
    pub fn provenance(&self) -> RuntimeProvenance {
        match self.connection() {
            Connection::Stdio(w) => w.provenance.clone(),
            Connection::Http(w) => w.provenance.clone(),
        }
    }
    pub fn effective_tokenizer_json(&self) -> Result<Vec<u8>> {
        match self.connection() {
            Connection::Stdio(mut w) => w.effective_tokenizer_json(),
            Connection::Http(w) => w.effective_tokenizer_json(),
        }
    }
    pub fn measured_installed_substrate(&self) -> Result<InstalledSubstrate> {
        match self.connection() {
            Connection::Stdio(mut w) => w.measured_installed_substrate(),
            Connection::Http(w) => w.measured_installed_substrate(),
        }
    }
    pub(super) fn frontier_max_batch_size(&self) -> Option<usize> {
        match self.connection() {
            Connection::Stdio(w) => w.frontier_max_batch_size(),
            Connection::Http(w) => w.frontier_max_batch_size(),
        }
    }
    pub(super) fn is_healthy(&self) -> bool {
        match self.connection() {
            Connection::Stdio(mut w) => w.is_healthy(),
            Connection::Http(w) => w.is_healthy(),
        }
    }
    pub(super) fn mounted_cartridge(&self) -> MountedCartridgeState {
        match self.connection() {
            Connection::Stdio(w) => w.mounted_cartridge().clone(),
            Connection::Http(w) => w.mounted_cartridge().clone(),
        }
    }
    pub(super) fn manifest_mode_grammar(&self, mode: Mode) -> Option<GrammarCartridgeSpec> {
        match self.connection() {
            Connection::Stdio(w) => w.manifest_mode_grammar(mode),
            Connection::Http(w) => w.manifest_mode_grammar(mode),
        }
    }
    pub(super) fn bank_resolution_policy(&self) -> BankResolutionPolicy {
        match self.connection() {
            Connection::Stdio(w) => w.bank_resolution_policy(),
            Connection::Http(w) => w.bank_resolution_policy(),
        }
    }
    pub fn clone_kv_slot(&self, src: &str, dst: &str) -> Result<bool> {
        self.clone_kv_slot_with_role(src, dst, None, Vec::new())
            .map(|out| out.existed)
    }
    pub(super) fn clone_kv_slot_with_role(
        &self,
        src: &str,
        dst: &str,
        role: Option<CartridgeBank>,
        spans: Vec<ReplaySuffixSpan>,
    ) -> Result<ClonedKvSlotOutcome> {
        clone_slot(src, dst, role, spans, |req| {
            self.connection().send_raw_rpc_on_slot(None, req)
        })
    }
    pub fn drop_kv_slot(&self, slot: &str) -> Result<bool> {
        match self.connection() {
            Connection::Stdio(mut w) => w.drop_kv_slot(slot),
            // Peers share the mount epoch but own different UUID namespaces.
            Connection::Http(w) if w.can_cleanup_after_frontier_transport_loss(slot)
                && slot.starts_with(&self.qualify("")) => {
                w.unregister_active_slot(slot);
                w.drop_slot_after_frontier_transport_loss(slot)
            }
            Connection::Http(w) => {
                w.unregister_active_slot(slot);
                drop_slot(slot, |req| w.send_raw_rpc_on_slot(None, req))
            }
        }
    }
    pub(super) fn drop_kv_slots_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        match self.connection() {
            Connection::Stdio(mut w) => w.drop_kv_slots_prefix(prefix),
            Connection::Http(w) => {
                w.unregister_active_slots_prefix(prefix);
                drop_prefix(prefix, |req| w.send_raw_rpc_on_slot(None, req))
            }
        }
    }
}
pub(in crate::stdio_client) fn drop_slot(
    target: &str,
    send: impl FnOnce(&WorkerRequest) -> Result<WorkerResponse>,
) -> Result<bool> {
    let req = WorkerRequest::DropKvSlot {
        kv_slot: target.to_string(),
    };
    match send(&req)? {
        WorkerResponse::KvSlotDropped { existed, .. } => Ok(existed),
        WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(false),
        other => Err(WorkerFatalError::ProtocolMismatch(format!(
            "unexpected response to drop_kv_slot: {other:?}"
        ))
        .into()),
    }
}

pub(in crate::stdio_client) fn drop_prefix(
    prefix: &str,
    send: impl FnOnce(&WorkerRequest) -> Result<WorkerResponse>,
) -> Result<Vec<String>> {
    let req = WorkerRequest::DropKvSlotsPrefix {
        prefix: prefix.to_owned(),
    };
    match send(&req)? {
        WorkerResponse::DroppedKvSlots { dropped_slots } => Ok(dropped_slots),
        WorkerResponse::UnknownOp { .. } | WorkerResponse::Error { .. } => Ok(Vec::new()),
        other => Err(WorkerFatalError::ProtocolMismatch(format!(
            "unexpected response to drop_kv_slots_prefix: {other:?}"
        ))
        .into()),
    }
}

pub(in crate::stdio_client) fn clone_slot(
    src_slot: &str,
    dst_slot: &str,
    dst_role_bank: Option<CartridgeBank>,
    reprefill_spans: Vec<ReplaySuffixSpan>,
    send: impl FnOnce(&WorkerRequest) -> Result<WorkerResponse>,
) -> Result<ClonedKvSlotOutcome> {
    let src_trimmed = src_slot.trim();
    let dst_trimmed = dst_slot.trim();
    if dst_trimmed.is_empty() {
        return Err(RuntimeError::invalid_transition(
            "clone_kv_slot requires a non-empty dst_slot",
        ));
    }
    let resolved_src = if src_trimmed.is_empty() {
        "default".to_string()
    } else {
        src_trimmed.to_string()
    };
    let req = WorkerRequest::CloneKvSlot {
        src_kv_slot: resolved_src.clone(),
        dst_kv_slot: dst_trimmed.to_string(),
        dst_role_bank,
        reprefill_spans,
    };
    match send(&req)? {
        WorkerResponse::KvSlotCloned {
            src_kv_slot,
            dst_kv_slot,
            existed,
            reprefilled,
            seq_len,
            prefix_sha256,
        } => {
            if src_kv_slot.trim() != resolved_src || dst_kv_slot.trim() != dst_trimmed {
                return Err(WorkerFatalError::ProtocolMismatch(format!(
                        "clone_kv_slot echoed mismatched slot IDs: requested ({resolved_src:?} -> {dst_trimmed:?}), got ({src_kv_slot:?} -> {dst_kv_slot:?})"
                    ))
                    .into());
            }
            Ok(ClonedKvSlotOutcome {
                src_kv_slot,
                dst_kv_slot,
                existed,
                reprefilled,
                seq_len,
                prefix_sha256,
            })
        }
        WorkerResponse::UnknownOp { .. } => Ok(ClonedKvSlotOutcome {
            src_kv_slot: resolved_src,
            dst_kv_slot: dst_trimmed.to_string(),
            existed: false,
            reprefilled: false,
            seq_len: 0,
            prefix_sha256: None,
        }),
        WorkerResponse::Error { message, .. } => {
            Err(WorkerFatalError::RemoteWorkerError { message }.into())
        }
        other => Err(WorkerFatalError::ProtocolMismatch(format!(
            "unexpected response to clone_kv_slot: {other:?}"
        ))
        .into()),
    }
}
pub(in crate::stdio_client) fn accept_page(
    response: WorkerResponse,
) -> Result<InactiveSlotsPagedOutcome> {
    match response {
        WorkerResponse::InactiveSlotsPaged {
            paged_to_cpu_slots,
            resident_gpu_slots,
        } => Ok(InactiveSlotsPagedOutcome {
            paged_to_cpu_slots,
            resident_gpu_slots,
        }),
        WorkerResponse::UnknownOp { .. } => Ok(InactiveSlotsPagedOutcome::default()),
        WorkerResponse::Error { message, .. } => {
            Err(WorkerFatalError::RemoteWorkerError { message }.into())
        }
        other => Err(WorkerFatalError::ProtocolMismatch(format!(
            "unexpected response to page_inactive_slots: {other:?}"
        ))
        .into()),
    }
}
